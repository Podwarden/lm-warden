//! The shared TLS client: rustls with the ring provider, system roots plus webpki-roots.
//!
//! Used by the load health GET when the proxy is `https://` (`engine/health.rs`), by the Docker
//! engine client over a TCP+TLS `DOCKER_HOST` and by its `https://` proxy leg.
//!
//! Parity sources (httpx 0.28.1 / httpcore 1.0.9, what Python does for an `https` proxy):
//! - `httpx/_config.py:202-224` and `httpx/_transports/default.py:179`: the proxy's
//!   `ssl_context` stays `None` unless given, so httpcore's default applies.
//! - `httpcore/_async/connection.py:114-157`: TCP connect, then `start_tls` with ALPN
//!   `["http/1.1"]` and `server_hostname` = the proxy host (an IP literal is checked against
//!   the certificate's IP SANs).
//! - `httpcore/_ssl.py:6-9`: `default_ssl_context()` = `ssl.create_default_context()` (system
//!   store, hostname checking on, TLS 1.2 minimum) plus certifi's bundle; `webpki-roots` is
//!   the stand-in for certifi and is always added.
//!
//! The provider is passed explicitly (`builder_with_provider`), never the process default,
//! so another crate enabling aws-lc cannot change it or panic the builder. The root store is
//! built once per process (loading a macOS keychain per GET could eat the health check's 2 s
//! bound); a CA added to the system store while lmw runs needs a restart. On macOS the
//! keychain roots are trusted in addition to webpki-roots, which the app's Python (certifi
//! only) does not do: strictly more permissive.

use std::sync::{Arc, OnceLock};

use rustls::crypto::CryptoProvider;
use rustls::pki_types::ServerName;
use rustls::{ClientConfig, RootCertStore};
use tokio::io::{AsyncRead, AsyncWrite};
use tokio_rustls::client::TlsStream;
use tokio_rustls::TlsConnector;

#[cfg(feature = "test-support")]
use rustls::pki_types::CertificateDer;
#[cfg(feature = "test-support")]
use std::sync::Mutex;

/// CAs `trust_for_tests` added; additive, so parallel tests cannot remove each other's.
#[cfg(feature = "test-support")]
static TEST_ROOTS: Mutex<Vec<CertificateDer<'static>>> = Mutex::new(Vec::new());

/// The ring crypto provider, as a fresh `Arc` over rustls's own constructor.
// rustls 0.23.48 deprecates `ring::default_provider` only because ring has no post-quantum
// key exchange; that is the provider decided on (no aws-lc), so the lint is allowed here.
#[allow(deprecated)]
pub fn provider() -> Arc<CryptoProvider> {
    Arc::new(rustls::crypto::ring::default_provider())
}

/// The system roots (load errors ignored, as OpenSSL ignores a missing default path;
/// `SSL_CERT_FILE` and `SSL_CERT_DIR` are honoured) plus `webpki_roots::TLS_SERVER_ROOTS`.
/// Built once per process; under `test-support` the roots of `trust_for_tests` are added.
pub fn default_roots() -> RootCertStore {
    static BASE: OnceLock<RootCertStore> = OnceLock::new();
    #[allow(unused_mut)] // mutated only under `test-support`
    let mut roots = BASE
        .get_or_init(|| {
            let mut roots = RootCertStore::empty();
            roots.add_parsable_certificates(rustls_native_certs::load_native_certs().certs);
            roots.extend(webpki_roots::TLS_SERVER_ROOTS.iter().cloned());
            roots
        })
        .clone();
    #[cfg(feature = "test-support")]
    {
        let extra = TEST_ROOTS.lock().unwrap_or_else(|e| e.into_inner());
        roots.add_parsable_certificates(extra.iter().cloned());
    }
    roots
}

fn build_client_config() -> Arc<ClientConfig> {
    let mut config = ClientConfig::builder_with_provider(provider())
        .with_safe_default_protocol_versions()
        .expect("ring supports the safe default protocol versions")
        .with_root_certificates(default_roots())
        .with_no_client_auth();
    config.alpn_protocols = vec![b"http/1.1".to_vec()];
    Arc::new(config)
}

/// The default client configuration: ring, TLS 1.2 and 1.3, `default_roots()`, no client
/// certificate, ALPN `http/1.1`. Cached; rebuilt per call while `trust_for_tests` roots exist.
pub fn default_client_config() -> Arc<ClientConfig> {
    #[cfg(feature = "test-support")]
    if !TEST_ROOTS
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .is_empty()
    {
        return build_client_config();
    }
    static CONFIG: OnceLock<Arc<ClientConfig>> = OnceLock::new();
    CONFIG.get_or_init(build_client_config).clone()
}

/// The TLS server name for `host` (unbracketed): `IpAddress` for an IPv4 or IPv6 literal (no
/// SNI is sent, the IP SAN is checked), `DnsName` otherwise. The error is rustls's text.
pub fn server_name(host: &str) -> Result<ServerName<'static>, String> {
    ServerName::try_from(host.to_string()).map_err(|e| e.to_string())
}

/// Runs the TLS client handshake over `io` (a TCP stream, or another TLS stream) against
/// `host`. The error is rustls's text for a bad name, or the handshake error's.
pub async fn connect<S: AsyncRead + AsyncWrite + Unpin>(
    io: S,
    host: &str,
    config: Arc<ClientConfig>,
) -> Result<TlsStream<S>, String> {
    let name = server_name(host)?;
    TlsConnector::from(config)
        .connect(name, io)
        .await
        .map_err(|e| e.to_string())
}

/// Adds `ca` to the roots of every config `default_client_config()` returns from now on.
#[cfg(feature = "test-support")]
pub fn trust_for_tests(ca: CertificateDer<'static>) {
    TEST_ROOTS
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .push(ca);
}

#[cfg(test)]
mod tests {
    use super::*;
    use rcgen::{BasicConstraints, CertificateParams, IsCa, Issuer, KeyPair};
    use rustls::pki_types::{PrivateKeyDer, PrivatePkcs8KeyDer};
    use tokio::io::{AsyncBufReadExt, AsyncWriteExt, BufReader};
    use tokio::net::{TcpListener, TcpStream};
    use tokio_rustls::TlsAcceptor;

    struct Leaf {
        cert: CertificateDer<'static>,
        key: Vec<u8>,
    }

    fn params(sans: &[&str]) -> CertificateParams {
        CertificateParams::new(sans.iter().map(|s| s.to_string()).collect::<Vec<_>>()).unwrap()
    }

    /// A CA (its DER) and a leaf for 127.0.0.1 and localhost signed by it.
    fn ca_and_leaf() -> (CertificateDer<'static>, Leaf) {
        let ca_key = KeyPair::generate().unwrap();
        let mut ca_params = params(&[]);
        ca_params.is_ca = IsCa::Ca(BasicConstraints::Unconstrained);
        let ca_der = ca_params.self_signed(&ca_key).unwrap().der().clone();
        let issuer = Issuer::new(ca_params, ca_key);
        let key = KeyPair::generate().unwrap();
        let cert = params(&["127.0.0.1", "localhost"])
            .signed_by(&key, &issuer)
            .unwrap();
        let leaf = Leaf {
            cert: cert.der().clone(),
            key: key.serialize_der(),
        };
        (ca_der, leaf)
    }

    /// A self-signed leaf for 127.0.0.1, signed by no trusted CA.
    fn self_signed_leaf() -> Leaf {
        let key = KeyPair::generate().unwrap();
        let cert = params(&["127.0.0.1"]).self_signed(&key).unwrap();
        Leaf {
            cert: cert.der().clone(),
            key: key.serialize_der(),
        }
    }

    /// Serves one TLS connection with `leaf`: reads a line and echoes it. Returns the port.
    async fn echo_server(leaf: Leaf) -> u16 {
        let config = rustls::ServerConfig::builder_with_provider(provider())
            .with_safe_default_protocol_versions()
            .unwrap()
            .with_no_client_auth()
            .with_single_cert(
                vec![leaf.cert],
                PrivateKeyDer::Pkcs8(PrivatePkcs8KeyDer::from(leaf.key)),
            )
            .unwrap();
        let acceptor = TlsAcceptor::from(Arc::new(config));
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let port = listener.local_addr().unwrap().port();
        tokio::spawn(async move {
            let (tcp, _) = listener.accept().await.unwrap();
            // A client that refuses the certificate makes this fail; nothing to serve then.
            let Ok(tls) = acceptor.accept(tcp).await else {
                return;
            };
            let mut reader = BufReader::new(tls);
            let mut line = String::new();
            if reader.read_line(&mut line).await.is_ok() {
                let _ = reader.get_mut().write_all(line.as_bytes()).await;
                let _ = reader.get_mut().flush().await;
            }
        });
        port
    }

    #[test]
    fn server_name_ip_and_dns() {
        assert!(matches!(
            server_name("127.0.0.1"),
            Ok(ServerName::IpAddress(_))
        ));
        assert!(matches!(server_name("::1"), Ok(ServerName::IpAddress(_))));
        assert!(matches!(
            server_name("proxy.example"),
            Ok(ServerName::DnsName(_))
        ));
        assert!(server_name("bad host").is_err());
    }

    #[test]
    fn default_roots_are_not_empty() {
        assert!(default_roots().len() >= webpki_roots::TLS_SERVER_ROOTS.len());
    }

    #[test]
    fn default_config_speaks_http11() {
        assert_eq!(
            default_client_config().alpn_protocols,
            vec![b"http/1.1".to_vec()]
        );
    }

    #[tokio::test]
    async fn connect_trusts_an_injected_ca() {
        let (ca, leaf) = ca_and_leaf();
        trust_for_tests(ca);
        let port = echo_server(leaf).await;
        let tcp = TcpStream::connect(("127.0.0.1", port)).await.unwrap();
        let mut tls = connect(tcp, "127.0.0.1", default_client_config())
            .await
            .expect("the injected CA signs the leaf");
        tls.write_all(b"hello\n").await.unwrap();
        let mut line = String::new();
        BufReader::new(&mut tls).read_line(&mut line).await.unwrap();
        assert_eq!(line, "hello\n");
    }

    #[tokio::test]
    async fn connect_refuses_an_untrusted_certificate() {
        let port = echo_server(self_signed_leaf()).await;
        let tcp = TcpStream::connect(("127.0.0.1", port)).await.unwrap();
        let err = connect(tcp, "127.0.0.1", default_client_config())
            .await
            .expect_err("a self-signed certificate is not trusted");
        assert!(err.contains("invalid peer certificate"), "{err}");
    }
}
