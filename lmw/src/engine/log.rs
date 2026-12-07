//! The per-model engine log: the run sentinel and the two rotations, a port of
//! `app/runtime/engine/run_marker.py` and the file handling of
//! `app/runtime/engine/local_subprocess.py` (same names, sizes, bytes).

use std::fs::{self, File, OpenOptions};
use std::io::{self, Read, Seek, SeekFrom, Write};
use std::os::unix::fs::{MetadataExt, OpenOptionsExt};
use std::path::{Path, PathBuf};
use std::time::{SystemTime, UNIX_EPOCH};

use super::say;

const RUN_SENTINEL_PREFIX: &str = "===== vllm-warden run ";

/// A new run id: a uuid4 as 32 lowercase hex chars, like Python's `uuid4().hex` (16 random
/// bytes from `/dev/urandom`, with the version 4 and RFC 4122 variant bits set).
pub fn new_run_id() -> io::Result<String> {
    let mut bytes = [0u8; 16];
    File::open("/dev/urandom")?.read_exact(&mut bytes)?;
    bytes[6] = (bytes[6] & 0x0f) | 0x40;
    bytes[8] = (bytes[8] & 0x3f) | 0x80;
    Ok(bytes.iter().map(|b| format!("{b:02x}")).collect())
}

/// Days since 1970-01-01 to (year, month, day), proleptic Gregorian (Hinnant's civil_from_days).
fn civil_from_days(days: i64) -> (i64, u32, u32) {
    let z = days + 719_468;
    let era = z.div_euclid(146_097);
    let doe = z.rem_euclid(146_097);
    let yoe = (doe - doe / 1460 + doe / 36_524 - doe / 146_096) / 365;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = (doy - (153 * mp + 2) / 5 + 1) as u32;
    let m = if mp < 10 { mp + 3 } else { mp - 9 } as u32;
    let y = yoe + era * 400 + i64::from(m <= 2);
    (y, m, d)
}

/// The sentinel line, no newline: `===== vllm-warden run <id> started <ts> =====` with `<ts>`
/// as Python's `datetime.now(UTC).isoformat()` (no fraction when the microseconds are 0).
pub fn format_run_sentinel(run_id: &str, now: SystemTime) -> String {
    let (secs, micros) = match now.duration_since(UNIX_EPOCH) {
        Ok(d) => (d.as_secs() as i64, d.subsec_micros()),
        Err(e) => {
            // Before 1970: floor towards the past, as datetime does.
            let d = e.duration();
            let (s, n) = (d.as_secs() as i64, d.subsec_micros());
            if n == 0 {
                (-s, 0)
            } else {
                (-s - 1, 1_000_000 - n)
            }
        }
    };
    let (y, mo, d) = civil_from_days(secs.div_euclid(86_400));
    let tod = secs.rem_euclid(86_400);
    let frac = if micros == 0 {
        String::new()
    } else {
        format!(".{micros:06}")
    };
    format!(
        "{RUN_SENTINEL_PREFIX}{run_id} started {y:04}-{mo:02}-{d:02}T{:02}:{:02}:{:02}{frac}+00:00 =====",
        tod / 3600,
        tod % 3600 / 60,
        tod % 60
    )
}

pub fn log_path(log_dir: &Path, model_id: &str) -> PathBuf {
    log_dir.join(format!("{model_id}.log"))
}

fn rotated_path(path: &Path) -> PathBuf {
    let mut s = path.as_os_str().to_owned();
    s.push(".1");
    PathBuf::from(s)
}

/// Spawn-time rotation: rename to `<path>.1` when the size is `>= max_bytes` (`<= 0` disables).
/// A missing file is silent; other errors are logged, never fatal.
pub fn rotate_at_spawn(path: &Path, max_bytes: i64) {
    if max_bytes <= 0 {
        return;
    }
    let size = match fs::metadata(path) {
        Ok(m) => m.len(),
        Err(e) if e.kind() == io::ErrorKind::NotFound => return,
        Err(e) => {
            say(format!("could not stat {}: {e}", path.display()));
            return;
        }
    };
    if size < max_bytes as u64 {
        return;
    }
    if let Err(e) = fs::rename(path, rotated_path(path)) {
        say(format!("could not rotate {}: {e}", path.display()));
    }
}

/// Copy at most the last `max_bytes` of `src` into `dst`, headed by the truncation marker when
/// the head was dropped.
fn copy_tail_capped(src: &Path, dst: &Path, max_bytes: u64) -> io::Result<()> {
    let size = fs::metadata(src)?.len();
    let mut fh = File::open(src)?;
    let mut out = File::create(dst)?;
    if size > max_bytes {
        fh.seek(SeekFrom::Start(size - max_bytes))?;
        writeln!(
            out,
            "[truncated: copied the last {max_bytes} of {size} bytes]"
        )?;
    }
    io::copy(&mut fh, &mut out)?;
    Ok(())
}

/// In-run rotation for a log a live writer holds open (copy-truncate). True when rotated.
pub fn rotate_live(path: &Path, max_bytes: i64) -> bool {
    if max_bytes <= 0 {
        return false;
    }
    let size = match fs::metadata(path) {
        Ok(m) => m.len(),
        Err(e) if e.kind() == io::ErrorKind::NotFound => return false,
        Err(e) => {
            say(format!("could not stat {}: {e}", path.display()));
            return false;
        }
    };
    if size < max_bytes as u64 {
        return false;
    }
    let rotated = rotated_path(path);
    let done = copy_tail_capped(path, &rotated, max_bytes as u64).and_then(|()| {
        OpenOptions::new()
            .write(true)
            .open(path)
            .and_then(|f| f.set_len(0))
    });
    if let Err(e) = done {
        say(format!("could not rotate live log {}: {e}", path.display()));
        return false;
    }
    say(format!(
        "engine log {} rotated in-run: kept the last {max_bytes} of {size} bytes in {}",
        path.display(),
        rotated.display()
    ));
    true
}

/// Rotate the over-cap logs of the given (live) models, in sorted order; the number rotated.
pub fn sweep(log_dir: &Path, max_bytes: i64, model_ids: &[String]) -> usize {
    let mut ids: Vec<&String> = model_ids.iter().collect();
    ids.sort();
    ids.into_iter()
        .filter(|id| rotate_live(&log_path(log_dir, id), max_bytes))
        .count()
}

/// Why the log could not be made ready: the error and the path it is about (as Python's
/// `OSError.filename`: the directory when `os.makedirs` fails, else the log file).
#[derive(Debug)]
pub struct OpenError {
    pub source: io::Error,
    pub path: PathBuf,
}

/// Make the log ready for a spawn: mkdir -p, rotate, open `0600` for append, write the sentinel
/// (preceded by `\n` when the file is not empty). The sentinel is best-effort; the open is not.
pub fn open_for_run(
    log_dir: &Path,
    model_id: &str,
    max_bytes: i64,
    run_id: &str,
    now: SystemTime,
) -> Result<File, OpenError> {
    fs::create_dir_all(log_dir).map_err(|source| OpenError {
        source,
        path: log_dir.to_path_buf(),
    })?;
    let path = log_path(log_dir, model_id);
    rotate_at_spawn(&path, max_bytes);
    let mut file = OpenOptions::new()
        .append(true)
        .create(true)
        .mode(0o600)
        .open(&path)
        .map_err(|source| OpenError {
            source,
            path: path.clone(),
        })?;
    let line = (|| -> io::Result<()> {
        let prefix = if file.metadata()?.size() == 0 {
            ""
        } else {
            "\n"
        };
        file.write_all(format!("{prefix}{}\n", format_run_sentinel(run_id, now)).as_bytes())
    })();
    if let Err(e) = line {
        say(format!("could not write run sentinel to engine log: {e}"));
    }
    Ok(file)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::engine::capture;
    use std::os::unix::fs::PermissionsExt;
    use std::time::Duration;

    const CAP: i64 = 64 * 1024;

    fn line(i: usize) -> Vec<u8> {
        format!("line-{i:010}\n").into_bytes()
    }

    fn at(secs: u64, micros: u32) -> SystemTime {
        UNIX_EPOCH + Duration::new(secs, micros * 1000)
    }

    // 2026-12-07T10:02:09Z
    const T: u64 = 1_796_637_729;

    #[test]
    fn sentinel_matches_python_format() {
        assert_eq!(
            format_run_sentinel("abc", at(T, 123_456)),
            "===== vllm-warden run abc started 2026-12-07T10:02:09.123456+00:00 ====="
        );
    }

    #[test]
    fn sentinel_drops_zero_microseconds() {
        assert_eq!(
            format_run_sentinel("abc", at(T, 0)),
            "===== vllm-warden run abc started 2026-12-07T10:02:09+00:00 ====="
        );
        assert!(format_run_sentinel("i", at(951_782_400, 5)).contains("2000-02-29T00:00:00.000005"));
    }

    #[test]
    fn run_id_is_32_hex_and_new_each_time() {
        let (a, b) = (new_run_id().unwrap(), new_run_id().unwrap());
        for id in [&a, &b] {
            assert_eq!(id.len(), 32);
            assert!(id
                .bytes()
                .all(|c| c.is_ascii_digit() || (b'a'..=b'f').contains(&c)));
        }
        assert_ne!(a, b);
    }

    #[test]
    fn run_id_has_uuid4_version_and_variant() {
        for _ in 0..64 {
            let id = new_run_id().unwrap();
            assert_eq!(id.as_bytes()[12], b'4', "{id}");
            assert!(b"89ab".contains(&id.as_bytes()[16]), "{id}");
        }
    }

    #[test]
    #[ignore]
    fn print_sentinel_for_parity() {
        println!(
            "{}",
            format_run_sentinel(&new_run_id().unwrap(), SystemTime::now())
        );
    }

    #[test]
    fn open_for_run_creates_0600() {
        let d = tempfile::tempdir().unwrap();
        let dir = d.path().join("a/b");
        open_for_run(&dir, "m", 0, "id", at(T, 0)).unwrap();
        let mode = fs::metadata(dir.join("m.log"))
            .unwrap()
            .permissions()
            .mode();
        assert_eq!(mode & 0o777, 0o600);
    }

    #[test]
    fn sentinel_after_unterminated_tail_starts_a_new_line() {
        let d = tempfile::tempdir().unwrap();
        fs::write(d.path().join("m.log"), "no newline").unwrap();
        open_for_run(d.path(), "m", 0, "id", at(T, 0)).unwrap();
        let text = fs::read_to_string(d.path().join("m.log")).unwrap();
        assert_eq!(
            text,
            "no newline\n===== vllm-warden run id started 2026-12-07T10:02:09+00:00 =====\n"
        );
    }

    #[test]
    fn open_for_run_delimits_each_run_and_keeps_history() {
        let d = tempfile::tempdir().unwrap();
        for (i, marker) in ["run-one-output", "run-two-output"].iter().enumerate() {
            let mut f = open_for_run(d.path(), "m4", 0, &format!("id{i}"), at(T, 0)).unwrap();
            writeln!(f, "{marker}").unwrap();
        }
        let text = fs::read_to_string(d.path().join("m4.log")).unwrap();
        let lines: Vec<&str> = text.lines().collect();
        let s: Vec<usize> = (0..lines.len())
            .filter(|&i| lines[i].starts_with(RUN_SENTINEL_PREFIX))
            .collect();
        assert_eq!(s.len(), 2);
        assert!(lines[s[0]..s[1]].contains(&"run-one-output"));
        assert!(lines[s[1]..].contains(&"run-two-output"));
        assert!(!lines[s[1]..].contains(&"run-one-output"));
    }

    #[test]
    fn first_load_rotation_is_silent() {
        let d = tempfile::tempdir().unwrap();
        capture::take();
        open_for_run(d.path(), "fresh", 1024, "id", at(T, 0)).unwrap();
        assert!(d.path().join("fresh.log").exists());
        assert_eq!(capture::take(), Vec::<String>::new());
    }

    #[test]
    fn rotation_still_happens_once_the_log_is_big() {
        let d = tempfile::tempdir().unwrap();
        fs::write(d.path().join("big.log"), "x".repeat(200)).unwrap();
        open_for_run(d.path(), "big", 64, "id", at(T, 0)).unwrap();
        assert_eq!(
            fs::read_to_string(d.path().join("big.log.1")).unwrap(),
            "x".repeat(200)
        );
        assert!(!fs::read_to_string(d.path().join("big.log"))
            .unwrap()
            .contains(&"x".repeat(200)));
    }

    #[test]
    fn spawn_rotation_dotted_model_id_and_threshold() {
        let d = tempfile::tempdir().unwrap();
        let p = log_path(d.path(), "qwen2.5");
        fs::write(&p, "x".repeat(63)).unwrap();
        rotate_at_spawn(&p, 64);
        assert!(p.exists());
        fs::write(&p, "x".repeat(64)).unwrap();
        rotate_at_spawn(&p, 64);
        assert!(!p.exists());
        assert!(d.path().join("qwen2.5.log.1").exists());
    }

    #[test]
    fn in_run_sweep_copy_truncates_live_log() {
        let d = tempfile::tempdir().unwrap();
        let p = d.path().join("m1.log");
        let mut fd = OpenOptions::new()
            .append(true)
            .create(true)
            .open(&p)
            .unwrap();
        for start in (0..6000).step_by(500) {
            let chunk: Vec<u8> = (start..start + 500).flat_map(line).collect();
            fd.write_all(&chunk).unwrap();
        }
        assert_eq!(fs::metadata(&p).unwrap().len(), 6000 * 16);
        assert_eq!(sweep(d.path(), CAP, &["m1".to_string()]), 1);
        assert!(fs::metadata(&p).unwrap().len() <= CAP as u64);
        let rotated = fs::read(d.path().join("m1.log.1")).unwrap();
        assert!(rotated.ends_with(b"line-0000005999\n"));
        assert!(!rotated.windows(16).any(|w| w == b"line-0000000000\n"));
        assert!(rotated.starts_with(b"[truncated:"));
        assert!(rotated.starts_with(
            format!(
                "[truncated: copied the last {CAP} of {} bytes]\n",
                6000 * 16
            )
            .as_bytes()
        ));
        fd.write_all(b"post-rotation\n").unwrap();
        assert_eq!(fs::read(&p).unwrap(), b"post-rotation\n");
    }

    #[test]
    fn copy_tail_capped_under_cap_has_no_header() {
        let d = tempfile::tempdir().unwrap();
        let (s, t) = (d.path().join("s"), d.path().join("t"));
        fs::write(&s, "abc").unwrap();
        copy_tail_capped(&s, &t, 3).unwrap();
        assert_eq!(fs::read(&t).unwrap(), b"abc");
        copy_tail_capped(&s, &t, 2).unwrap();
        assert_eq!(
            fs::read(&t).unwrap(),
            b"[truncated: copied the last 2 of 3 bytes]\nbc"
        );
    }

    #[test]
    fn in_run_sweep_logs_the_fixed_line() {
        let d = tempfile::tempdir().unwrap();
        let p = d.path().join("m.log");
        fs::write(&p, "x".repeat(100)).unwrap();
        capture::take();
        assert!(rotate_live(&p, 16));
        assert_eq!(
            capture::take(),
            vec![format!(
                "engine log {} rotated in-run: kept the last 16 of 100 bytes in {}.1",
                p.display(),
                p.display()
            )]
        );
    }

    #[test]
    fn in_run_sweep_leaves_small_logs_alone() {
        let d = tempfile::tempdir().unwrap();
        let p = d.path().join("small.log");
        fs::write(&p, "a few lines\n").unwrap();
        assert_eq!(sweep(d.path(), CAP, &["small".to_string()]), 0);
        assert_eq!(fs::read(&p).unwrap(), b"a few lines\n");
        assert!(!d.path().join("small.log.1").exists());
    }

    #[test]
    fn in_run_sweep_disabled_without_a_cap() {
        let d = tempfile::tempdir().unwrap();
        fs::write(d.path().join("m.log"), "x".repeat(100)).unwrap();
        assert_eq!(sweep(d.path(), 0, &["m".to_string()]), 0);
        assert_eq!(sweep(d.path(), -1, &["m".to_string()]), 0);
        assert_eq!(
            fs::read_to_string(d.path().join("m.log")).unwrap(),
            "x".repeat(100)
        );
        assert!(!d.path().join("m.log.1").exists());
    }

    #[test]
    fn in_run_sweep_only_touches_live_models() {
        let d = tempfile::tempdir().unwrap();
        fs::write(d.path().join("dead.log"), "x".repeat(100)).unwrap();
        assert_eq!(sweep(d.path(), 16, &[]), 0);
        assert_eq!(
            fs::read_to_string(d.path().join("dead.log")).unwrap(),
            "x".repeat(100)
        );
        assert!(!d.path().join("dead.log.1").exists());
    }

    #[test]
    fn sweep_counts_each_rotated_log_and_skips_missing() {
        let d = tempfile::tempdir().unwrap();
        for id in ["a", "b"] {
            fs::write(d.path().join(format!("{id}.log")), "x".repeat(100)).unwrap();
        }
        let ids: Vec<String> = ["b", "gone", "a"].iter().map(|s| s.to_string()).collect();
        assert_eq!(sweep(d.path(), 16, &ids), 2);
    }
}
