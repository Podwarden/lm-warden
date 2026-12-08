//! The golden vectors of `tests/fixtures/load_progress/expected/follow/cases.json`
//! (recorded from the Python `app/runtime/load_progress/follow.py` and CPython's
//! `codecs.getincrementaldecoder("utf-8")(errors="replace")` by `generate.py`), run
//! against `lmw::engine::load::follow`.
//!
//! - `utf8_split_and_invalid_bytes` (Review Focus 2): every `utf8` case, chunk by chunk
//!   with `final=False`, then the flush the Python records as `pending_flush`.
//! - `follower_scripts`: every `follower` script (write, append, rotate, delete, close,
//!   reads), including the 4 MiB cap with a character cut at the boundary.
//! - `follower_in_random_chunks_equals_whole` (Review Focus 1, follower side): the five
//!   engine logs appended in random byte chunks, cut anywhere (also inside a character),
//!   with a read after each; the reads put together equal the whole log decoded at once.
//! - `held_partial_char_is_dropped_on_rotation`: a character cut at a read is held; after a
//!   rotation (new inode) the decoder is reset, so the new file's first bytes are not
//!   glued to it.

use std::fs::OpenOptions;
use std::io::Write;
use std::path::{Path, PathBuf};

use lmw::engine::load::follow::{LogFollower, Utf8Decoder, READ_CAP};
use serde_json::Value;

fn root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../tests/fixtures")
}

fn cases() -> Value {
    let path = root().join("load_progress/expected/follow/cases.json");
    let text = std::fs::read_to_string(&path).unwrap_or_else(|e| panic!("{path:?}: {e}"));
    serde_json::from_str(&text).unwrap()
}

fn byte_list(v: &Value) -> Vec<u8> {
    v.as_array()
        .unwrap()
        .iter()
        .map(|b| u8::try_from(b.as_u64().unwrap()).unwrap())
        .collect()
}

/// A byte spec: an int list, a UTF-8 string, `{repeat: spec, times: n}` or
/// `{concat: [spec, ...]}`.
fn spec_bytes(v: &Value) -> Vec<u8> {
    match v {
        Value::Array(_) => byte_list(v),
        Value::String(s) => s.as_bytes().to_vec(),
        Value::Object(o) if o.contains_key("repeat") => {
            spec_bytes(&o["repeat"]).repeat(o["times"].as_u64().unwrap() as usize)
        }
        Value::Object(o) if o.contains_key("concat") => o["concat"]
            .as_array()
            .unwrap()
            .iter()
            .flat_map(spec_bytes)
            .collect(),
        _ => panic!("bad byte spec {v}"),
    }
}

#[test]
fn read_cap_is_4_mib() {
    assert_eq!(cases()["read_cap_bytes"].as_u64(), Some(READ_CAP));
    assert_eq!(READ_CAP, 4 * 1024 * 1024);
}

/// Review Focus 2.
#[test]
fn utf8_split_and_invalid_bytes() {
    let all = cases();
    let utf8 = all["utf8"].as_array().unwrap();
    assert_eq!(utf8.len(), 22, "utf8 case count");
    for case in utf8 {
        let name = case["name"].as_str().unwrap();
        let chunks = case["chunks"].as_array().unwrap();
        let decoded = case["decoded"].as_array().unwrap();
        assert_eq!(chunks.len(), decoded.len(), "{name}");
        let mut d = Utf8Decoder::new();
        for (i, (chunk, want)) in chunks.iter().zip(decoded).enumerate() {
            let got = d.decode(&byte_list(chunk));
            assert_eq!(got, want.as_str().unwrap(), "{name}: chunk {i}");
        }
        assert_eq!(
            d.flush(),
            case["pending_flush"].as_str().unwrap(),
            "{name}: flush"
        );
    }
}

fn write_file(path: &Path, bytes: &[u8]) {
    // Create or truncate in place: the inode stays.
    std::fs::write(path, bytes).unwrap();
}

fn append_file(path: &Path, bytes: &[u8]) {
    let mut f = OpenOptions::new()
        .append(true)
        .create(true)
        .open(path)
        .unwrap();
    f.write_all(bytes).unwrap();
}

/// Writes a new file and renames it over `path`: a new inode at the same path.
fn rotate_file(path: &Path, bytes: &[u8]) {
    let tmp = path.with_extension("rotate-tmp");
    std::fs::write(&tmp, bytes).unwrap();
    std::fs::rename(&tmp, path).unwrap();
}

fn check_read(ctx: &str, got: &str, expect: &Value) {
    if let Some(text) = expect.get("text") {
        assert_eq!(got, text.as_str().unwrap(), "{ctx}");
        return;
    }
    let chars: Vec<char> = got.chars().collect();
    assert_eq!(
        chars.len() as u64,
        expect["len_chars"].as_u64().unwrap(),
        "{ctx}: len_chars"
    );
    let head = expect["head"].as_str().unwrap();
    let tail = expect["tail"].as_str().unwrap();
    let got_head: String = chars[..head.chars().count()].iter().collect();
    let got_tail: String = chars[chars.len() - tail.chars().count()..].iter().collect();
    assert_eq!(got_head, head, "{ctx}: head");
    assert_eq!(got_tail, tail, "{ctx}: tail");
    assert_eq!(
        sha256_hex(got.as_bytes()),
        expect["sha256_utf8"].as_str().unwrap(),
        "{ctx}: sha256"
    );
}

#[test]
fn follower_scripts() {
    let all = cases();
    let scripts = all["follower"].as_array().unwrap();
    assert_eq!(scripts.len(), 12, "follower case count");
    for script in scripts {
        let name = script["name"].as_str().unwrap();
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("engine.log");
        let mut follower: Option<LogFollower> = None;
        let mut reads = 0;
        for (i, op) in script["ops"].as_array().unwrap().iter().enumerate() {
            let ctx = format!("{name}: op {i}");
            let bytes = || spec_bytes(&op["bytes"]);
            match op["op"].as_str().unwrap() {
                "write" => write_file(&path, &bytes()),
                "append" => append_file(&path, &bytes()),
                "rotate" => rotate_file(&path, &bytes()),
                "delete" => std::fs::remove_file(&path).unwrap(),
                "new_follower" => follower = Some(LogFollower::new(&path)),
                "close" => follower.as_mut().expect("a follower").close(),
                "read" => {
                    let got = follower.as_mut().expect("a follower").read_new();
                    check_read(&ctx, &got, &op["expect"]);
                    reads += 1;
                }
                other => panic!("{ctx}: unknown op {other}"),
            }
        }
        assert!(reads > 0, "{name}: no reads");
    }
}

struct Rng(u64);

impl Rng {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 >> 12;
        self.0 ^= self.0 << 25;
        self.0 ^= self.0 >> 27;
        self.0.wrapping_mul(0x2545_f491_4f6c_dd1d)
    }
    fn below(&mut self, n: u64) -> u64 {
        self.next() % n
    }
}

const LOGS: [&str; 5] = [
    "llamacpp-b10731.synthetic.log",
    "vllm-0.26.0-dp3-tp2-fp8.log",
    "vllm-0.26.0-tp8-glm52-nvfp4-b300.log",
    "vllm-0.32.0-dp3-tp2-fp8.log",
    "vllm-0.32.0-tp8-glm52-nvfp4-b300.log",
];

/// Review Focus 1, follower side: a read may end in the middle of a line or of a
/// character; the reads put together are the whole log decoded at once (plus a stray
/// invalid byte and a 4-byte character, so both paths cross chunk edges).
#[test]
fn follower_in_random_chunks_equals_whole() {
    for (n, log) in LOGS.iter().enumerate() {
        let mut bytes = std::fs::read(root().join("engine_logs").join(log))
            .unwrap_or_else(|e| panic!("{log}: {e}"));
        bytes.extend_from_slice("tail \u{1F600} é".as_bytes());
        bytes.extend_from_slice(b"\xff\xe2\x82 end\n");
        // Ill-formed sequences whose first bytes look like a lead: overlong (E0 80),
        // surrogate (ED A0), past U+10FFFF (F4 90) and a never-valid byte (F5). Python's
        // decoder replaces each maximal ill-formed subpart, here every byte; so does
        // `from_utf8_lossy`, checked against the Python text below.
        let ill_formed: &[u8] = b"\xe0\x80\x80 \xed\xa0\x80 \xf4\x90\x80\x80 \xf5\x80 end\n";
        assert_eq!(
            String::from_utf8_lossy(ill_formed),
            "\u{FFFD}\u{FFFD}\u{FFFD} \u{FFFD}\u{FFFD}\u{FFFD} \u{FFFD}\u{FFFD}\u{FFFD}\u{FFFD} \u{FFFD}\u{FFFD} end\n"
        );
        bytes.extend_from_slice(ill_formed);
        let whole = String::from_utf8_lossy(&bytes).into_owned();
        for seed in 1..=3u64 {
            let mut rng = Rng(0x9e37_79b9_7f4a_7c15 ^ (seed * 1000 + n as u64));
            let dir = tempfile::tempdir().unwrap();
            let path = dir.path().join("engine.log");
            write_file(&path, b"stale tail of an earlier run\n");
            let mut f = LogFollower::new(&path);
            let mut got = f.read_new();
            let mut at = 0;
            while at < bytes.len() {
                let size = 1 + rng.below(4096) as usize;
                let end = (at + size).min(bytes.len());
                append_file(&path, &bytes[at..end]);
                got.push_str(&f.read_new());
                at = end;
            }
            got.push_str(&f.read_new());
            assert!(
                got == whole,
                "{log} seed {seed}: reads differ from the whole"
            );
        }
    }
}

/// Python's `follow.py` resets the incremental decoder on every reopen from offset 0: the
/// held `E2 82` of a `€` is dropped, and the new file's leading `82 AC` are two
/// replacement chars, not the rest of the `€` (CPython: `'\ufffd\ufffdb\n'`).
#[test]
fn held_partial_char_is_dropped_on_rotation() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("engine.log");
    write_file(&path, b"");
    let mut f = LogFollower::new(&path);
    append_file(&path, b"a\xe2\x82");
    assert_eq!(f.read_new(), "a");
    rotate_file(&path, b"\x82\xacb\n");
    assert_eq!(f.read_new(), "\u{FFFD}\u{FFFD}b\n");
    append_file(&path, "€\n".as_bytes());
    assert_eq!(f.read_new(), "€\n");
}

/// SHA-256 (FIPS 180-4), for the digests of the reads over 2000 chars; no hashing crate in
/// the lock file.
fn sha256_hex(data: &[u8]) -> String {
    const K: [u32; 64] = [
        0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4,
        0xab1c5ed5, 0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe,
        0x9bdc06a7, 0xc19bf174, 0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f,
        0x4a7484aa, 0x5cb0a9dc, 0x76f988da, 0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7,
        0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967, 0x27b70a85, 0x2e1b2138, 0x4d2c6dfc,
        0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85, 0xa2bfe8a1, 0xa81a664b,
        0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070, 0x19a4c116,
        0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3,
        0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7,
        0xc67178f2,
    ];
    let mut h: [u32; 8] = [
        0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a, 0x510e527f, 0x9b05688c, 0x1f83d9ab,
        0x5be0cd19,
    ];
    let mut msg = data.to_vec();
    msg.push(0x80);
    while msg.len() % 64 != 56 {
        msg.push(0);
    }
    msg.extend_from_slice(&((data.len() as u64) * 8).to_be_bytes());
    for block in msg.as_chunks::<64>().0 {
        let mut w = [0u32; 64];
        for (i, word) in block.as_chunks::<4>().0.iter().enumerate() {
            w[i] = u32::from_be_bytes(*word);
        }
        for i in 16..64 {
            let s0 = w[i - 15].rotate_right(7) ^ w[i - 15].rotate_right(18) ^ (w[i - 15] >> 3);
            let s1 = w[i - 2].rotate_right(17) ^ w[i - 2].rotate_right(19) ^ (w[i - 2] >> 10);
            w[i] = w[i - 16]
                .wrapping_add(s0)
                .wrapping_add(w[i - 7])
                .wrapping_add(s1);
        }
        let [mut a, mut b, mut c, mut d, mut e, mut f, mut g, mut hh] = h;
        for i in 0..64 {
            let s1 = e.rotate_right(6) ^ e.rotate_right(11) ^ e.rotate_right(25);
            let ch = (e & f) ^ (!e & g);
            let t1 = hh
                .wrapping_add(s1)
                .wrapping_add(ch)
                .wrapping_add(K[i])
                .wrapping_add(w[i]);
            let s0 = a.rotate_right(2) ^ a.rotate_right(13) ^ a.rotate_right(22);
            let maj = (a & b) ^ (a & c) ^ (b & c);
            let t2 = s0.wrapping_add(maj);
            hh = g;
            g = f;
            f = e;
            e = d.wrapping_add(t1);
            d = c;
            c = b;
            b = a;
            a = t1.wrapping_add(t2);
        }
        for (x, y) in h.iter_mut().zip([a, b, c, d, e, f, g, hh]) {
            *x = x.wrapping_add(y);
        }
    }
    h.iter().map(|x| format!("{x:08x}")).collect()
}

#[test]
fn sha256_known_answers() {
    assert_eq!(
        sha256_hex(b""),
        "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"
    );
    assert_eq!(
        sha256_hex(b"abc"),
        "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
    );
}
