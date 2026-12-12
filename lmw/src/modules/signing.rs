//! Module signature checking: Ed25519 over the ASCII string `lmw-module-v1`, one zero byte, then
//! the `engine.toml` bytes.

use aws_lc_rs::signature::{Ed25519KeyPair, KeyPair, UnparsedPublicKey, ED25519};
use std::fmt;

/// A signature block: the 8-byte key id, then the 64-byte Ed25519 signature.
pub const BLOCK_LEN: usize = 72;
/// Domain prefix of a module manifest signature.
pub const MODULE_DOMAIN: &[u8] = b"lmw-module-v1\0";
/// Domain prefix of a revocation list signature.
pub const REVOCATION_DOMAIN: &[u8] = b"lmw-revocation-v1\0";

/// Release (module) keys, as (name, raw public key). Empty until the offline key ceremony.
const RELEASE_KEYS: &[(&str, [u8; 32])] = &[];

/// The CI development key: compiled in only with the `dev-keys` feature.
#[cfg(feature = "dev-keys")]
const DEV_KEY: [u8; 32] = [
    0x16, 0x63, 0x40, 0x6c, 0xc8, 0x40, 0x82, 0x5e, 0x0e, 0xf4, 0x28, 0x39, 0xff, 0xca, 0x59, 0x5e,
    0x1c, 0xbb, 0x10, 0xbd, 0xef, 0x79, 0x5f, 0xa1, 0x2f, 0xeb, 0x2e, 0xd6, 0xa4, 0x1c, 0x34, 0xdc,
];

/// A public key lmw trusts for module signatures.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct TrustedKey {
    pub id: [u8; 8],
    pub public: [u8; 32],
    pub name: &'static str,
}

/// The 8-byte id of a public key: the first 8 bytes of the SHA-256 of its raw 32 bytes.
pub fn key_id(public: &[u8; 32]) -> [u8; 8] {
    use sha2::{Digest, Sha256};
    let digest = Sha256::digest(public);
    let mut id = [0u8; 8];
    id.copy_from_slice(&digest[..8]);
    id
}

/// The keys this build trusts: the release keys, plus the CI development key with `dev-keys`.
pub fn trusted_keys() -> Vec<TrustedKey> {
    #[cfg_attr(not(feature = "dev-keys"), allow(unused_mut))]
    let mut keys: Vec<TrustedKey> = RELEASE_KEYS
        .iter()
        .map(|(name, public)| TrustedKey {
            id: key_id(public),
            public: *public,
            name,
        })
        .collect();
    #[cfg(feature = "dev-keys")]
    keys.push(TrustedKey {
        id: key_id(&DEV_KEY),
        public: DEV_KEY,
        name: "ci-development",
    });
    keys
}

/// Why a signature block was refused.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SigError {
    /// The block is not exactly 72 bytes.
    Malformed,
    /// The block names a key id that is not in the list.
    UnknownKey([u8; 8]),
    /// The key is known but the signature does not match.
    Invalid([u8; 8]),
}

fn hex(id: &[u8; 8]) -> String {
    id.iter().map(|b| format!("{b:02x}")).collect()
}

impl fmt::Display for SigError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            SigError::Malformed => write!(f, "signature block must be {BLOCK_LEN} bytes"),
            SigError::UnknownKey(id) => write!(f, "signed by unknown key {}", hex(id)),
            SigError::Invalid(id) => write!(f, "signature does not match (key {})", hex(id)),
        }
    }
}

impl std::error::Error for SigError {}

fn message(domain: &[u8], body: &[u8]) -> Vec<u8> {
    let mut m = Vec::with_capacity(domain.len() + body.len());
    m.extend_from_slice(domain);
    m.extend_from_slice(body);
    m
}

/// Checks `block` (key id + signature) over `domain || body` against `keys`; returns the key id.
pub fn verify(
    domain: &[u8],
    body: &[u8],
    block: &[u8],
    keys: &[TrustedKey],
) -> Result<[u8; 8], SigError> {
    if block.len() != BLOCK_LEN {
        return Err(SigError::Malformed);
    }
    let mut id = [0u8; 8];
    id.copy_from_slice(&block[..8]);
    let key = keys
        .iter()
        .find(|k| k.id == id)
        .ok_or(SigError::UnknownKey(id))?;
    UnparsedPublicKey::new(&ED25519, key.public)
        .verify(&message(domain, body), &block[8..])
        .map_err(|_| SigError::Invalid(id))?;
    Ok(id)
}

/// Signs `domain || body` with a PKCS#8 (v1 or v2) Ed25519 private key; returns the 72-byte block,
/// after checking it with [`verify`] against the public key derived from the same private key.
pub fn sign(domain: &[u8], body: &[u8], pkcs8: &[u8]) -> Result<[u8; BLOCK_LEN], String> {
    let pair = Ed25519KeyPair::from_pkcs8_maybe_unchecked(pkcs8)
        .map_err(|e| format!("not an Ed25519 PKCS#8 private key: {e}"))?;
    let public: [u8; 32] = pair
        .public_key()
        .as_ref()
        .try_into()
        .map_err(|_| "unexpected public key length".to_string())?;
    let sig = pair.sign(&message(domain, body));
    let mut block = [0u8; BLOCK_LEN];
    block[..8].copy_from_slice(&key_id(&public));
    block[8..].copy_from_slice(sig.as_ref());
    // The key was parsed without the pair-consistency check, so never hand out a block the
    // verifier would refuse.
    self_check(domain, body, &block, public)?;
    Ok(block)
}

/// Verifies a freshly made block against `public`, the signer's own public key.
fn self_check(domain: &[u8], body: &[u8], block: &[u8], public: [u8; 32]) -> Result<(), String> {
    let key = TrustedKey {
        id: key_id(&public),
        public,
        name: "signer",
    };
    verify(domain, body, block, &[key])
        .map(|_| ())
        .map_err(|e| format!("the new signature does not verify: {e}"))
}

#[cfg(test)]
mod tests {
    use super::*;
    use aws_lc_rs::rand::SystemRandom;

    #[cfg(feature = "dev-keys")]
    #[test]
    fn dev_key_id_is_pinned() {
        // first 8 bytes of sha256 of the 32 public key bytes
        assert_eq!(
            key_id(&DEV_KEY),
            [0x70, 0x03, 0x76, 0x81, 0x44, 0x45, 0x12, 0xc2]
        );
    }

    #[cfg(feature = "dev-keys")]
    #[test]
    fn dev_key_matches_the_published_hex_file() {
        let hex = include_str!("../../keys/ci-development.pub");
        assert!(hex.ends_with('\n') && hex.trim_end().len() == 64);
        let decoded: Vec<u8> = (0..32)
            .map(|i| u8::from_str_radix(&hex[2 * i..2 * i + 2], 16).expect("hex"))
            .collect();
        assert_eq!(decoded, DEV_KEY.to_vec());
    }

    #[test]
    fn aws_lc_ed25519_round_trip() {
        let pkcs8 = Ed25519KeyPair::generate_pkcs8(&SystemRandom::new()).expect("generate");
        let pair = Ed25519KeyPair::from_pkcs8(pkcs8.as_ref()).expect("parse");
        let sig = pair.sign(b"x");
        let public: [u8; 32] = pair.public_key().as_ref().try_into().expect("32 bytes");
        UnparsedPublicKey::new(&ED25519, public)
            .verify(b"x", sig.as_ref())
            .expect("valid signature");
        assert!(UnparsedPublicKey::new(&ED25519, public)
            .verify(b"y", sig.as_ref())
            .is_err());
    }

    #[test]
    fn key_id_is_sha256_prefix() {
        assert_eq!(
            key_id(&[0u8; 32]),
            [0x66, 0x68, 0x7a, 0xad, 0xf8, 0x62, 0xbd, 0x77]
        );
    }

    /// The published RFC 8032 section 7.1 TEST 1 vector (a public test key, trusted by no
    /// build): its secret key (the seed) and its public key.
    const RFC8032_TEST1_SECRET_HEX: &str =
        "9d61b19deffd5a60ba844af492ec2cc44449c5697b326919703bac031cae7f60";
    const RFC8032_TEST1_PUBLIC_HEX: &str =
        "d75a980182b10ab7d54bfed3c964073a0ee172f3daa62325af021a68f707511a";
    /// The fixed prefix of a PKCS#8 v1 Ed25519 private key (what
    /// `openssl genpkey -algorithm ed25519 -outform DER` writes before the 32-byte seed).
    const PKCS8_V1_ED25519_PREFIX_HEX: &str = "302e020100300506032b657004220420";

    fn unhex(s: &str) -> Vec<u8> {
        (0..s.len())
            .step_by(2)
            .map(|i| u8::from_str_radix(&s[i..i + 2], 16).unwrap())
            .collect()
    }

    fn new_key() -> (Vec<u8>, TrustedKey) {
        let pkcs8 = Ed25519KeyPair::generate_pkcs8(&SystemRandom::new()).expect("generate");
        let pair = Ed25519KeyPair::from_pkcs8(pkcs8.as_ref()).expect("parse");
        let public: [u8; 32] = pair.public_key().as_ref().try_into().expect("32 bytes");
        let key = TrustedKey {
            id: key_id(&public),
            public,
            name: "test",
        };
        (pkcs8.as_ref().to_vec(), key)
    }

    #[test]
    fn verify_accepts_own_signature() {
        let (pkcs8, key) = new_key();
        let block = sign(MODULE_DOMAIN, b"body", &pkcs8).expect("sign");
        assert_eq!(block.len(), BLOCK_LEN);
        assert_eq!(&block[..8], &key.id);
        assert_eq!(
            verify(MODULE_DOMAIN, b"body", &block, &[key]),
            Ok(key_id(&key.public))
        );
    }

    #[test]
    fn verify_refuses_other_domain() {
        let (pkcs8, key) = new_key();
        let block = sign(MODULE_DOMAIN, b"body", &pkcs8).expect("sign");
        assert_eq!(
            verify(REVOCATION_DOMAIN, b"body", &block, &[key]),
            Err(SigError::Invalid(key.id))
        );
    }

    #[test]
    fn verify_refuses_unknown_key_id() {
        let (pkcs8, _) = new_key();
        let (_, other) = new_key();
        let block = sign(MODULE_DOMAIN, b"body", &pkcs8).expect("sign");
        let mut id = [0u8; 8];
        id.copy_from_slice(&block[..8]);
        assert_eq!(
            verify(MODULE_DOMAIN, b"body", &block, &[other]),
            Err(SigError::UnknownKey(id))
        );
    }

    #[test]
    fn verify_refuses_short_block() {
        let (pkcs8, key) = new_key();
        let block = sign(MODULE_DOMAIN, b"body", &pkcs8).expect("sign");
        assert_eq!(
            verify(MODULE_DOMAIN, b"body", &block[..71], &[key]),
            Err(SigError::Malformed)
        );
        let mut long = block.to_vec();
        long.push(0);
        assert_eq!(
            verify(MODULE_DOMAIN, b"body", &long, &[key]),
            Err(SigError::Malformed)
        );
    }

    #[test]
    fn verify_refuses_flipped_body_byte() {
        let (pkcs8, key) = new_key();
        let block = sign(MODULE_DOMAIN, b"body", &pkcs8).expect("sign");
        assert_eq!(
            verify(MODULE_DOMAIN, b"bodz", &block, &[key]),
            Err(SigError::Invalid(key.id))
        );
    }

    #[test]
    fn verify_refuses_flipped_signature_byte() {
        let (pkcs8, key) = new_key();
        let mut block = sign(MODULE_DOMAIN, b"body", &pkcs8).expect("sign");
        block[40] ^= 1;
        assert_eq!(
            verify(MODULE_DOMAIN, b"body", &block, &[key]),
            Err(SigError::Invalid(key.id))
        );
    }

    #[test]
    fn sign_accepts_openssl_pkcs8_der() {
        // A PKCS#8 v1 blob (48 bytes), built at test time from the published RFC 8032 test
        // vector: the same shape `openssl genpkey -algorithm ed25519 -outform DER` writes.
        let mut der = unhex(PKCS8_V1_ED25519_PREFIX_HEX);
        der.extend(unhex(RFC8032_TEST1_SECRET_HEX));
        assert_eq!(der.len(), 48);
        let pair = Ed25519KeyPair::from_pkcs8_maybe_unchecked(&der).expect("parse");
        let public: [u8; 32] = unhex(RFC8032_TEST1_PUBLIC_HEX).try_into().unwrap();
        assert_eq!(
            pair.public_key().as_ref(),
            public.as_slice(),
            "the derived public key is the RFC's"
        );
        let block = sign(MODULE_DOMAIN, b"body", &der).expect("sign");
        let key = TrustedKey {
            id: key_id(&public),
            public,
            name: "rfc8032-test1",
        };
        assert_eq!(verify(MODULE_DOMAIN, b"body", &block, &[key]), Ok(key.id));
    }

    #[test]
    fn self_check_refuses_a_block_that_does_not_verify() {
        let (pkcs8, key) = new_key();
        let mut block = sign(MODULE_DOMAIN, b"body", &pkcs8).expect("sign");
        assert_eq!(
            self_check(MODULE_DOMAIN, b"body", &block, key.public),
            Ok(())
        );
        block[40] ^= 1;
        let e = self_check(MODULE_DOMAIN, b"body", &block, key.public).unwrap_err();
        assert!(e.starts_with("the new signature does not verify"), "{e}");
        // Signed over another domain, or under another key.
        let (_, other) = new_key();
        let good = sign(MODULE_DOMAIN, b"body", &pkcs8).expect("sign");
        assert!(self_check(REVOCATION_DOMAIN, b"body", &good, key.public).is_err());
        assert!(self_check(MODULE_DOMAIN, b"body", &good, other.public).is_err());
    }

    #[test]
    fn sign_refuses_a_v2_key_whose_public_half_does_not_match() {
        // PKCS#8 v2: the RFC 8032 TEST 1 seed with the TEST 2 public key (both published).
        let mut der = unhex("3053020101300506032b657004220420");
        der.extend(unhex(RFC8032_TEST1_SECRET_HEX));
        der.extend(unhex("a123032100"));
        der.extend(unhex(
            "3d4017c3e843895a92b70aa74d1b7ebc9c982ccf2ec4968cc0cd55f12af4660c",
        ));
        // aws-lc refuses this at parse time today; the self-check in `sign` is the backstop
        // should a key ever get through with a public half that does not match.
        assert!(sign(MODULE_DOMAIN, b"body", &der).is_err());
    }

    #[test]
    fn sign_refuses_garbage_key() {
        assert!(sign(MODULE_DOMAIN, b"body", b"not a key").is_err());
    }

    #[test]
    fn error_messages() {
        assert_eq!(
            SigError::Malformed.to_string(),
            "signature block must be 72 bytes"
        );
        assert_eq!(
            SigError::UnknownKey([0x66, 0x68, 0x7a, 0xad, 0xf8, 0x62, 0xbd, 0x77]).to_string(),
            "signed by unknown key 66687aadf862bd77"
        );
        assert_eq!(
            SigError::Invalid([0, 1, 2, 3, 4, 5, 6, 7]).to_string(),
            "signature does not match (key 0001020304050607)"
        );
    }

    #[cfg(not(feature = "dev-keys"))]
    #[test]
    fn release_keys_exclude_dev_key_without_feature() {
        assert!(trusted_keys().iter().all(|k| k.name != "ci-development"));
    }

    #[cfg(feature = "dev-keys")]
    #[test]
    fn dev_key_present_with_feature() {
        let keys = trusted_keys();
        let dev = keys
            .iter()
            .find(|k| k.name == "ci-development")
            .expect("dev key");
        assert_eq!(dev.id, key_id(&dev.public));
    }
}
