//! HS256 JWT decoding, as `jwt.decode(token, secret, algorithms=["HS256"])` (PyJWT 2.9.0,
//! `app/auth/jwt.py::decode`) answers it: the claims, or a refusal.
//!
//! Every PyJWT refusal becomes the same 401 "invalid token" in `app/auth/deps.py`, so only
//! the yes/no has to match, not which error. What PyJWT checks, in its order:
//!
//! * three segments: `rsplit(".", 1)` then `split(".", 1)`;
//! * the header is base64url of a JSON object; `alg` is exactly `"HS256"` (anything else,
//!   `none` included, is refused); a `b64: false` header is refused (it needs a detached
//!   payload); a `kid` must be a string;
//! * the signature is HMAC-SHA256 of the first two segments, keyed with the secret's UTF-8
//!   bytes, compared in constant time;
//! * the payload is base64url of a JSON object;
//! * `iat`, `nbf`, `exp`, when present, read with Python's `int()`: `iat` and `nbf` must not
//!   be in the future, `exp` must be in the future (`exp <= now` is expired); a non-empty
//!   `aud` is refused (no audience is configured). There is no leeway.
//!
//! Stricter than PyJWT, on purpose and only for tokens nobody without the secret can sign:
//! a segment with characters outside the base64 alphabets (PyJWT's non-strict decoder
//! skips them), and an `iat`/`nbf`/`exp` that is `null`, a list or an object (a `TypeError`
//! inside PyJWT, so a 500 there) or `NaN`/`Infinity` (not JSON to serde), are refused here.

use hmac::{Hmac, Mac};
use serde_json::{Map, Value};
use sha2::Sha256;

/// The decoded claims.
pub type Claims = Map<String, Value>;

/// Why a token was refused. Only the fact matters to the caller (one answer for all).
#[derive(Debug, PartialEq, Eq)]
pub enum JwtError {
    Malformed,
    Algorithm,
    Signature,
    Claims,
}

/// The claims of `token`, signed with `secret`, at `now` (Unix seconds).
pub fn decode(token: &str, secret: &str, now: f64) -> Result<Claims, JwtError> {
    let (signing_input, crypto) = token.rsplit_once('.').ok_or(JwtError::Malformed)?;
    let (header_seg, payload_seg) = signing_input.split_once('.').ok_or(JwtError::Malformed)?;
    let header = object(&b64url_decode(header_seg)?)?;
    let payload_raw = b64url_decode(payload_seg)?;
    let signature = b64url_decode(crypto)?;

    if header.get("b64") == Some(&Value::Bool(false)) {
        return Err(JwtError::Malformed);
    }
    if header.get("alg") != Some(&Value::String("HS256".into())) {
        return Err(JwtError::Algorithm);
    }
    let mut mac =
        Hmac::<Sha256>::new_from_slice(secret.as_bytes()).map_err(|_| JwtError::Signature)?;
    mac.update(signing_input.as_bytes());
    mac.verify_slice(&signature)
        .map_err(|_| JwtError::Signature)?;
    if let Some(kid) = header.get("kid") {
        if !kid.is_string() {
            return Err(JwtError::Malformed);
        }
    }

    let claims = object(&payload_raw)?;
    if let Some(iat) = claims.get("iat") {
        if py_int(iat)? as f64 > now {
            return Err(JwtError::Claims);
        }
    }
    if let Some(nbf) = claims.get("nbf") {
        if py_int(nbf)? as f64 > now {
            return Err(JwtError::Claims);
        }
    }
    if let Some(exp) = claims.get("exp") {
        if py_int(exp)? as f64 <= now {
            return Err(JwtError::Claims);
        }
    }
    if let Some(aud) = claims.get("aud") {
        if truthy(aud) {
            return Err(JwtError::Claims);
        }
    }
    Ok(claims)
}

fn object(raw: &[u8]) -> Result<Claims, JwtError> {
    match serde_json::from_slice::<Value>(raw) {
        Ok(Value::Object(map)) => Ok(map),
        _ => Err(JwtError::Malformed),
    }
}

/// Python truthiness of a JSON value.
pub(crate) fn truthy(v: &Value) -> bool {
    match v {
        Value::Null => false,
        Value::Bool(b) => *b,
        Value::Number(n) => n.as_f64().is_some_and(|f| f != 0.0),
        Value::String(s) => !s.is_empty(),
        Value::Array(a) => !a.is_empty(),
        Value::Object(o) => !o.is_empty(),
    }
}

/// Python's `int(value)` for a JSON value: a number truncated toward zero, a bool as 0/1, a
/// string holding an integer literal. Anything else refuses.
fn py_int(v: &Value) -> Result<i128, JwtError> {
    match v {
        Value::Bool(b) => Ok(i128::from(*b)),
        Value::Number(n) => {
            if let Some(i) = n.as_i64() {
                Ok(i128::from(i))
            } else if let Some(u) = n.as_u64() {
                Ok(i128::from(u))
            } else {
                let f = n.as_f64().ok_or(JwtError::Claims)?;
                if f.is_finite() && f.abs() < 1e38 {
                    Ok(f.trunc() as i128)
                } else {
                    Err(JwtError::Claims)
                }
            }
        }
        Value::String(s) => parse_py_int(s).ok_or(JwtError::Claims),
        _ => Err(JwtError::Claims),
    }
}

/// `int(str)`: surrounding whitespace, an optional sign, decimal digits with single
/// underscores between them.
fn parse_py_int(s: &str) -> Option<i128> {
    let t = s.trim_matches(|c: char| c.is_whitespace());
    let (neg, digits) = match t.as_bytes().first()? {
        b'-' => (true, &t[1..]),
        b'+' => (false, &t[1..]),
        _ => (false, t),
    };
    let b = digits.as_bytes();
    if b.is_empty() || b[0] == b'_' || b[b.len() - 1] == b'_' || digits.contains("__") {
        return None;
    }
    let clean: String = digits.chars().filter(|&c| c != '_').collect();
    if !clean.bytes().all(|c| c.is_ascii_digit()) {
        return None;
    }
    let n: i128 = clean.parse().ok()?;
    Some(if neg { -n } else { n })
}

/// base64url (the standard alphabet's `+` and `/` accepted too, as PyJWT's decoder does),
/// with or without `=` padding. Any other character refuses.
pub(crate) fn b64url_decode(seg: &str) -> Result<Vec<u8>, JwtError> {
    let body = seg.trim_end_matches('=');
    if seg.len() - body.len() > 2 {
        return Err(JwtError::Malformed);
    }
    let mut out = Vec::with_capacity(body.len() * 3 / 4);
    let mut acc: u32 = 0;
    let mut bits = 0u32;
    for c in body.bytes() {
        let v = match c {
            b'A'..=b'Z' => c - b'A',
            b'a'..=b'z' => c - b'a' + 26,
            b'0'..=b'9' => c - b'0' + 52,
            b'-' | b'+' => 62,
            b'_' | b'/' => 63,
            _ => return Err(JwtError::Malformed),
        };
        acc = (acc << 6) | u32::from(v);
        bits += 6;
        if bits >= 8 {
            bits -= 8;
            out.push((acc >> bits) as u8);
            acc &= (1 << bits) - 1;
        }
    }
    if body.len() % 4 == 1 {
        return Err(JwtError::Malformed);
    }
    Ok(out)
}

#[cfg(test)]
pub(crate) fn encode_for_test(header: &Value, claims: &Value, secret: &str) -> String {
    fn b64(raw: &[u8]) -> String {
        const A: &[u8] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789-_";
        let mut out = String::new();
        for chunk in raw.chunks(3) {
            let n = chunk.len();
            let b = [
                chunk[0],
                *chunk.get(1).unwrap_or(&0),
                *chunk.get(2).unwrap_or(&0),
            ];
            let v = (u32::from(b[0]) << 16) | (u32::from(b[1]) << 8) | u32::from(b[2]);
            for i in 0..=n {
                out.push(A[((v >> (18 - 6 * i)) & 63) as usize] as char);
            }
        }
        out
    }
    let input = format!(
        "{}.{}",
        b64(header.to_string().as_bytes()),
        b64(claims.to_string().as_bytes())
    );
    let mut mac = Hmac::<Sha256>::new_from_slice(secret.as_bytes()).unwrap();
    mac.update(input.as_bytes());
    format!("{input}.{}", b64(&mac.finalize().into_bytes()))
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    const SECRET: &str = "s3cret-s3cret-s3cret-s3cret-s3cret";
    const NOW: f64 = 1_800_000_000.5;

    fn hs256() -> Value {
        json!({"alg": "HS256", "typ": "JWT"})
    }

    fn tok(claims: Value) -> String {
        encode_for_test(&hs256(), &claims, SECRET)
    }

    #[test]
    fn a_token_python_minted_decodes() {
        // PyJWT 2.9.0: jwt.encode({"sub": "admin", "typ": "access", "iat": 1700000000,
        // "exp": 1900000000}, "s3cret-s3cret-s3cret-s3cret-s3cret", algorithm="HS256")
        let t = "eyJhbGciOiJIUzI1NiIsInR5cCI6IkpXVCJ9.eyJzdWIiOiJhZG1pbiIsInR5cCI6ImFjY2VzcyIsImlhdCI6MTcwMDAwMDAwMCwiZXhwIjoxOTAwMDAwMDAwfQ.nJDheeUYVkxReX4xxcgmzpe39-jUhsPm05F_UxB4PWc";
        let claims = decode(t, SECRET, NOW).unwrap();
        assert_eq!(claims["sub"], "admin");
        assert_eq!(claims["typ"], "access");
    }

    #[test]
    fn expiry_is_exclusive_and_iat_nbf_must_not_be_future() {
        assert!(decode(&tok(json!({"exp": 1_800_000_001})), SECRET, NOW).is_ok());
        assert_eq!(
            decode(&tok(json!({"exp": 1_800_000_000})), SECRET, NOW),
            Err(JwtError::Claims)
        );
        assert!(
            decode(&tok(json!({})), SECRET, NOW).is_ok(),
            "exp is optional"
        );
        assert!(decode(&tok(json!({"iat": 1_800_000_000})), SECRET, NOW).is_ok());
        assert!(decode(&tok(json!({"iat": 1_800_000_001})), SECRET, NOW).is_err());
        assert!(decode(&tok(json!({"nbf": 1_800_000_001})), SECRET, NOW).is_err());
        // int(): floats truncate, numeric strings and bools count.
        assert!(decode(&tok(json!({"exp": 1_800_000_001.9})), SECRET, NOW).is_ok());
        assert!(decode(&tok(json!({"exp": " 1_800_000_001 "})), SECRET, NOW).is_ok());
        assert!(decode(&tok(json!({"exp": "1800000001.0"})), SECRET, NOW).is_err());
        assert!(decode(&tok(json!({"exp": true})), SECRET, NOW).is_err());
        assert!(decode(&tok(json!({"exp": null})), SECRET, NOW).is_err());
    }

    #[test]
    fn audience_is_refused_unless_empty() {
        assert!(decode(&tok(json!({"aud": "x"})), SECRET, NOW).is_err());
        assert!(decode(&tok(json!({"aud": ["x"]})), SECRET, NOW).is_err());
        assert!(decode(&tok(json!({"aud": ""})), SECRET, NOW).is_ok());
        assert!(decode(&tok(json!({"aud": []})), SECRET, NOW).is_ok());
    }

    #[test]
    fn only_hs256_with_the_right_key() {
        assert_eq!(
            decode(
                &encode_for_test(&json!({"alg": "HS512"}), &json!({}), SECRET),
                SECRET,
                NOW
            ),
            Err(JwtError::Algorithm)
        );
        assert_eq!(
            decode(
                &encode_for_test(&json!({"alg": "none"}), &json!({}), SECRET),
                SECRET,
                NOW
            ),
            Err(JwtError::Algorithm)
        );
        assert_eq!(
            decode(
                &encode_for_test(&json!({"typ": "JWT"}), &json!({}), SECRET),
                SECRET,
                NOW
            ),
            Err(JwtError::Algorithm)
        );
        assert_eq!(
            decode(&tok(json!({})), "another-secret", NOW),
            Err(JwtError::Signature)
        );
        assert!(decode(
            &encode_for_test(&json!({"alg": "HS256", "kid": 1}), &json!({}), SECRET),
            SECRET,
            NOW
        )
        .is_err());
        assert!(decode(
            &encode_for_test(&json!({"alg": "HS256", "b64": false}), &json!({}), SECRET),
            SECRET,
            NOW
        )
        .is_err());
    }

    #[test]
    fn malformed_tokens() {
        for t in ["", "a", "a.b", "not.a.jwt", "..", "eyJ9.e30.x!"] {
            assert!(decode(t, SECRET, NOW).is_err(), "{t}");
        }
        // A payload that is JSON but not an object.
        let t = encode_for_test(&hs256(), &json!([1]), SECRET);
        assert_eq!(decode(&t, SECRET, NOW), Err(JwtError::Malformed));
    }

    #[test]
    fn base64url_with_and_without_padding() {
        assert_eq!(b64url_decode("YQ").unwrap(), b"a");
        assert_eq!(b64url_decode("YQ==").unwrap(), b"a");
        assert_eq!(b64url_decode("_-8").unwrap(), [0xff, 0xef]);
        assert_eq!(b64url_decode("/+8").unwrap(), [0xff, 0xef]);
        assert!(b64url_decode("Y").is_err());
        assert!(b64url_decode("YQ===").is_err());
        assert!(b64url_decode("Y.Q").is_err());
    }
}
