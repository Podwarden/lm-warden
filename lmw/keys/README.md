# Signing keys

lmw trusts a compiled-in list of Ed25519 public keys (`src/modules/signing.rs`) when it checks
module signatures. Only the 32-byte public halves of trusted keys live in the repository. No
private key that any build trusts is in the repository; tests use keys generated at test time or
published RFC 8032 test vectors.

- **Release (module) keys** come from an offline key ceremony. That ceremony has not happened
  yet, so the release list is empty. A public key is added to `RELEASE_KEYS` only after the
  ceremony.
- **The CI development key** (`keys/ci-development.pub`, the 32 public bytes as hex) is reserved
  for signing modules in CI; no CI job signs with it yet. A `dev-keys` build trusts it: it is
  compiled in only with the `dev-keys` cargo feature, and never in
  release builds (`cargo build --release --locked --bins`, no features). CI checks the release
  binaries for its bytes.
- **Key id**: the first 8 bytes of the SHA-256 of the raw 32-byte public key. A signature block
  is that id followed by the 64-byte signature (72 bytes), so the verifier can pick the right
  key from the list and several keys can be trusted at once for rotation.
