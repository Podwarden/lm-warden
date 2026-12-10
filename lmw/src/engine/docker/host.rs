//! `DOCKER_HOST` and its TLS settings, read as docker-py 7.1.0's `docker.from_env()` does
//! (`app/main.py:151`): `parse_host` (`docker/utils/utils.py:233-312`), `kwargs_from_env`
//! (`:353-388`), `TLSConfig` (`docker/tls.py:21-67`), the refusals in `APIClient.__init__`
//! (`docker/api/client.py:115-200`) and what `requests` 2.32.3 adds for the CA bundle
//! (`sessions.py:766-776`, `adapters.py:325-331`) and URL credentials
//! (`models.py:593`, `utils.py:1018`).
//!
//! A value that maps to a unix socket today (unset, empty, `unix://`, `unix://<path>`) takes
//! today's branch first, before any TLS variable is read: `lmw` ignores TLS env for the local
//! socket and keeps doing so (Python would raise for missing files even there).
//!
//! The PEM files are read once, when the client is built. No key bytes or PEM contents are
//! put in an error text; a file's path may be.

use std::fmt;
use std::net::Ipv6Addr;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use rustls::client::danger::{HandshakeSignatureValid, ServerCertVerified, ServerCertVerifier};
use rustls::crypto::{verify_tls12_signature, verify_tls13_signature, CryptoProvider};
use rustls::pki_types::pem::PemObject;
use rustls::pki_types::{CertificateDer, PrivateKeyDer, ServerName, UnixTime};
use rustls::{ClientConfig, DigitallySignedStruct, RootCertStore, SignatureScheme};

use crate::engine::load::proxy::{base64, unquote};

/// The socket docker (and docker-py) use when `DOCKER_HOST` is unset.
const DEFAULT_SOCKET: &str = "/var/run/docker.sock";

/// docker-py's `DEFAULT_HTTP_HOST` (`docker/constants.py:13`).
const DEFAULT_HTTP_HOST: &str = "127.0.0.1";

/// `TLSParameterError`'s suffix (`docker/errors.py:120-128`).
const TLS_SUFFIX: &str = ". TLS configurations should map the Docker CLI client configurations. See https://docs.docker.com/engine/articles/https/ for API details.";

/// Where the daemon listens.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum DockerHost {
    Unix(PathBuf),
    Tcp(TcpDaemon),
}

/// A daemon on TCP: what `parse_host` turned `DOCKER_HOST` into.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TcpDaemon {
    /// Lowercased and unbracketed (urllib3 lowercases it).
    pub host: String,
    pub port: u16,
    /// `""` or `"/pre"`: the path of the URL, trailing `/` removed.
    pub prefix: String,
    /// `Basic …` from the URL's user name (only `tcp://u:@h:2375`, a user with an empty
    /// password present: `tcp://u@h:2375` sends none, as requests' `get_auth_from_url` fails
    /// on the missing password).
    pub authorization: Option<String>,
    /// `Some` for an `https` daemon.
    pub tls: Option<DaemonTls>,
}

impl TcpDaemon {
    /// `Host`, as `http.client` writes it: lowercased, IPv6 bracketed, the port left out when
    /// it is the scheme's default (80 for `http`, 443 for `https`).
    pub fn host_header(&self) -> String {
        let host = self.bracketed();
        let default = if self.tls.is_some() { 443 } else { 80 };
        if self.port == default {
            host
        } else {
            format!("{host}:{}", self.port)
        }
    }

    pub fn scheme(&self) -> &'static str {
        if self.tls.is_some() {
            "https"
        } else {
            "http"
        }
    }

    fn bracketed(&self) -> String {
        if self.host.contains(':') {
            format!("[{}]", self.host)
        } else {
            self.host.clone()
        }
    }
}

/// How the daemon's certificate is checked.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ServerCheck {
    /// Not checked (`verify=False`: `DOCKER_CERT_PATH` without `DOCKER_TLS_VERIFY`).
    Skip,
    /// System roots plus webpki-roots, the stand-in for certifi (`verify=True`).
    DefaultRoots,
    /// Only the certificates of this file (`ca.pem`, or `REQUESTS_CA_BUNDLE`).
    CaFile(PathBuf),
}

/// The TLS settings of an `https` daemon, with the client configuration built from them.
#[derive(Clone)]
pub struct DaemonTls {
    pub check: ServerCheck,
    /// `(cert.pem, key.pem)`.
    pub client_cert: Option<(PathBuf, PathBuf)>,
    config: Arc<ClientConfig>,
}

impl DaemonTls {
    pub fn config(&self) -> Arc<ClientConfig> {
        self.config.clone()
    }
}

impl PartialEq for DaemonTls {
    fn eq(&self, other: &Self) -> bool {
        self.check == other.check && self.client_cert == other.client_cert
    }
}

impl Eq for DaemonTls {}

impl fmt::Debug for DaemonTls {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("DaemonTls")
            .field("check", &self.check)
            .field("client_cert", &self.client_cert)
            .finish_non_exhaustive()
    }
}

/// What `parse_host` makes of a value, before the TLS files and the refusals.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ParsedHost {
    Unix(PathBuf),
    Tcp {
        https: bool,
        host: String,
        port: u16,
        path: String,
        user: Option<String>,
    },
    Ssh,
    Npipe,
}

impl DockerHost {
    /// From the value of `DOCKER_HOST` and the environment (`DOCKER_CERT_PATH`,
    /// `DOCKER_TLS_VERIFY`, `HOME`, `REQUESTS_CA_BUNDLE`, `CURL_CA_BUNDLE`): unset or empty
    /// (and a bare `unix://`) is `/var/run/docker.sock`, `unix://<path>` is that path; anything
    /// else is docker-py's: the TLS files, then `parse_host`, then the scheme's refusal.
    pub fn from_env(value: Option<&str>, env: &[(String, String)]) -> Result<DockerHost, String> {
        match value {
            None | Some("") | Some("unix://") => {
                return Ok(DockerHost::Unix(PathBuf::from(DEFAULT_SOCKET)))
            }
            Some(v) => {
                if let Some(path) = v.strip_prefix("unix://") {
                    return Ok(DockerHost::Unix(PathBuf::from(path)));
                }
            }
        }
        let addr = value.unwrap_or_default();
        let files = tls_files(env)?;
        match parse_host(addr, files.is_some())? {
            ParsedHost::Unix(path) => Ok(DockerHost::Unix(path)),
            ParsedHost::Ssh => Err("Install paramiko package to enable ssh:// support".to_string()),
            ParsedHost::Npipe => {
                Err("The npipe:// protocol is only supported on Windows".to_string())
            }
            ParsedHost::Tcp {
                https,
                host,
                port,
                path,
                user,
            } => {
                let tls = if https {
                    Some(daemon_tls(files, env)?)
                } else {
                    None
                };
                Ok(DockerHost::Tcp(TcpDaemon {
                    host,
                    port,
                    prefix: path,
                    authorization: user
                        .map(|u| format!("Basic {}", base64(format!("{u}:").as_bytes()))),
                    tls,
                }))
            }
        }
    }

    /// What the daemon is dialled at, for a connect error's `filename`: the socket path, or
    /// `host:port` (IPv6 bracketed).
    pub fn address(&self) -> String {
        match self {
            DockerHost::Unix(path) => path.display().to_string(),
            DockerHost::Tcp(d) => format!("{}:{}", d.bracketed(), d.port),
        }
    }
}

fn var<'a>(env: &'a [(String, String)], name: &str) -> Option<&'a str> {
    env.iter()
        .rev()
        .find(|(k, _)| k == name)
        .map(|(_, v)| v.as_str())
}

/// The TLS files `kwargs_from_env` and `TLSConfig` check; `None` when TLS is not enabled.
struct TlsFiles {
    cert: PathBuf,
    key: PathBuf,
    ca: PathBuf,
    verify: bool,
}

fn tls_files(env: &[(String, String)]) -> Result<Option<TlsFiles>, String> {
    let cert_path = var(env, "DOCKER_CERT_PATH").filter(|v| !v.is_empty());
    // Unset and empty are false, any other value (`"0"` included) is true.
    let verify = var(env, "DOCKER_TLS_VERIFY").is_some_and(|v| !v.is_empty());
    if cert_path.is_none() && !verify {
        return Ok(None);
    }
    let dir = match cert_path {
        Some(p) => PathBuf::from(p),
        None => expanduser(var(env, "HOME")).join(".docker"),
    };
    let files = TlsFiles {
        cert: dir.join("cert.pem"),
        key: dir.join("key.pem"),
        ca: dir.join("ca.pem"),
        verify,
    };
    if !files.cert.is_file() || !files.key.is_file() {
        return Err(format!(
            "Path to a certificate and key files must be provided through the client_cert param{TLS_SUFFIX}"
        ));
    }
    if verify && !files.ca.is_file() {
        return Err(format!(
            "Invalid CA certificate provided for `ca_cert`.{TLS_SUFFIX}"
        ));
    }
    Ok(Some(files))
}

/// `os.path.expanduser('~')` on Linux: `HOME` when set (trailing `/` removed, `/` when that
/// leaves nothing), else the password entry's home, else `~` unchanged.
fn expanduser(home: Option<&str>) -> PathBuf {
    if let Some(h) = home {
        let h = h.trim_end_matches('/');
        return PathBuf::from(if h.is_empty() { "/" } else { h });
    }
    passwd_home().unwrap_or_else(|| PathBuf::from("~"))
}

fn passwd_home() -> Option<PathBuf> {
    use std::os::unix::ffi::OsStringExt;
    let mut buf = vec![0 as libc::c_char; 4096];
    let mut pwd: libc::passwd = unsafe { std::mem::zeroed() };
    let mut out: *mut libc::passwd = std::ptr::null_mut();
    // SAFETY: `pwd`, `buf` and `out` outlive the call; the result is copied out before return.
    let rc = unsafe {
        libc::getpwuid_r(
            libc::getuid(),
            &mut pwd,
            buf.as_mut_ptr(),
            buf.len(),
            &mut out,
        )
    };
    if rc != 0 || out.is_null() || pwd.pw_dir.is_null() {
        return None;
    }
    // SAFETY: `pw_dir` points into `buf`, NUL-terminated, while `buf` is alive.
    let dir = unsafe { std::ffi::CStr::from_ptr(pwd.pw_dir) };
    let dir = std::ffi::OsString::from_vec(dir.to_bytes().to_vec());
    if dir.is_empty() {
        None
    } else {
        Some(PathBuf::from(dir))
    }
}

/// The settings and `ClientConfig` of an `https` daemon.
fn daemon_tls(files: Option<TlsFiles>, env: &[(String, String)]) -> Result<DaemonTls, String> {
    // `requests`: with `verify=None` (docker-py never passes one) a non-empty
    // `REQUESTS_CA_BUNDLE`, else `CURL_CA_BUNDLE`, overrides the session's `verify`.
    let bundle = ["REQUESTS_CA_BUNDLE", "CURL_CA_BUNDLE"]
        .iter()
        .find_map(|n| var(env, n).filter(|v| !v.is_empty()));
    let check = if let Some(path) = bundle {
        let p = Path::new(path);
        if !p.exists() {
            return Err(format!(
                "Could not find a suitable TLS CA certificate bundle, invalid path: {path}"
            ));
        }
        if p.is_dir() {
            return Err(format!(
                "lmw supports only a CA bundle file, not a directory: {path}"
            ));
        }
        ServerCheck::CaFile(p.to_path_buf())
    } else {
        match &files {
            Some(f) if f.verify => ServerCheck::CaFile(f.ca.clone()),
            Some(_) => ServerCheck::Skip,
            None => ServerCheck::DefaultRoots,
        }
    };
    let client_cert = files.map(|f| (f.cert, f.key));
    let config = build_config(&check, client_cert.as_ref())?;
    Ok(DaemonTls {
        check,
        client_cert,
        config,
    })
}

fn pem_error(path: &Path, e: rustls::pki_types::pem::Error) -> String {
    use rustls::pki_types::pem::Error;
    match e {
        Error::NoItemsFound => format!("{}: no certificate found", path.display()),
        Error::Io(e) => format!("{}: {e}", path.display()),
        // `IllegalSectionStart`, `MissingSectionEnd` and `Base64Decode` print bytes of the
        // file: fixed texts that name only the path.
        Error::IllegalSectionStart { .. } => {
            format!("{}: illegal PEM section start", path.display())
        }
        Error::MissingSectionEnd { .. } => format!("{}: missing PEM section end", path.display()),
        Error::Base64Decode(_) => format!("{}: invalid base64 in PEM", path.display()),
        Error::SectionTooLarge => format!("{}: PEM section too large", path.display()),
        _ => format!("{}: invalid PEM", path.display()),
    }
}

/// Every certificate of a PEM file; none is an error.
fn read_certs(path: &Path) -> Result<Vec<CertificateDer<'static>>, String> {
    let iter = CertificateDer::pem_file_iter(path).map_err(|e| pem_error(path, e))?;
    let certs = iter
        .collect::<Result<Vec<_>, _>>()
        .map_err(|e| pem_error(path, e))?;
    if certs.is_empty() {
        return Err(format!("{}: no certificate found", path.display()));
    }
    Ok(certs)
}

fn read_key(path: &Path) -> Result<PrivateKeyDer<'static>, String> {
    use rustls::pki_types::pem::Error;
    PrivateKeyDer::from_pem_file(path).map_err(|e| match e {
        Error::NoItemsFound => format!("{}: no private key found", path.display()),
        e => pem_error(path, e),
    })
}

fn build_config(
    check: &ServerCheck,
    client_cert: Option<&(PathBuf, PathBuf)>,
) -> Result<Arc<ClientConfig>, String> {
    let provider = crate::tls::provider();
    let builder = ClientConfig::builder_with_provider(provider.clone())
        .with_safe_default_protocol_versions()
        .map_err(|e| e.to_string())?;
    let wants_cert = match check {
        ServerCheck::Skip => builder
            .dangerous()
            .with_custom_certificate_verifier(Arc::new(NoServerVerification(provider))),
        ServerCheck::DefaultRoots => builder.with_root_certificates(crate::tls::default_roots()),
        ServerCheck::CaFile(path) => {
            let mut roots = RootCertStore::empty();
            for cert in read_certs(path)? {
                roots
                    .add(cert)
                    .map_err(|e| format!("{}: {e}", path.display()))?;
            }
            builder.with_root_certificates(roots)
        }
    };
    let mut config = match client_cert {
        Some((cert, key)) => {
            let chain = read_certs(cert)?;
            let key_der = read_key(key)?;
            wants_cert
                .with_client_auth_cert(chain, key_der)
                .map_err(|e| format!("{}: {e}", key.display()))?
        }
        None => wants_cert.with_no_client_auth(),
    };
    config.alpn_protocols = vec![b"http/1.1".to_vec()];
    Ok(Arc::new(config))
}

/// Accepts any server certificate chain and any name, but still checks the handshake
/// signatures with the provider's algorithms (OpenSSL with `CERT_NONE` still verifies the
/// handshake). This is `DOCKER_CERT_PATH` without `DOCKER_TLS_VERIFY`
/// (`docker/tls.py:61-64`: `client.verify = False`); the plan's "No server verification"
/// ruling. Nothing else may use it.
#[derive(Debug)]
struct NoServerVerification(Arc<CryptoProvider>);

impl ServerCertVerifier for NoServerVerification {
    fn verify_server_cert(
        &self,
        _end_entity: &CertificateDer<'_>,
        _intermediates: &[CertificateDer<'_>],
        _server_name: &ServerName<'_>,
        _ocsp_response: &[u8],
        _now: UnixTime,
    ) -> Result<ServerCertVerified, rustls::Error> {
        Ok(ServerCertVerified::assertion())
    }

    fn verify_tls12_signature(
        &self,
        message: &[u8],
        cert: &CertificateDer<'_>,
        dss: &DigitallySignedStruct,
    ) -> Result<HandshakeSignatureValid, rustls::Error> {
        verify_tls12_signature(
            message,
            cert,
            dss,
            &self.0.signature_verification_algorithms,
        )
    }

    fn verify_tls13_signature(
        &self,
        message: &[u8],
        cert: &CertificateDer<'_>,
        dss: &DigitallySignedStruct,
    ) -> Result<HandshakeSignatureValid, rustls::Error> {
        verify_tls13_signature(
            message,
            cert,
            dss,
            &self.0.signature_verification_algorithms,
        )
    }

    fn supported_verify_schemes(&self) -> Vec<SignatureScheme> {
        self.0.signature_verification_algorithms.supported_schemes()
    }
}

// ---- urlsplit / parse_host ------------------------------------------------------------

/// `urllib.parse.urlparse` result (`SplitResult` plus `params`).
struct Split {
    scheme: String,
    netloc: String,
    path: String,
    params: String,
    query: String,
    fragment: String,
}

/// The schemes whose last path segment may carry `;params` (`urllib/parse.py` `uses_params`).
const USES_PARAMS: &[&str] = &[
    "", "ftp", "hdl", "prospero", "http", "imap", "https", "shttp", "rtsp", "rtspu", "sip", "sips",
    "mms", "sftp", "tel",
];

/// `urlparse(url, default_scheme)` on CPython 3.12.13 (`urllib/parse.py` `urlsplit`). The
/// NFKC check of a non-ASCII netloc is not ported.
fn urlparse(url: &str, default_scheme: &str) -> Result<Split, String> {
    let url: String = url
        .chars()
        .filter(|c| !matches!(c, '\t' | '\r' | '\n'))
        .collect();
    let mut url = url.trim_start_matches(|c: char| c <= ' ').to_string();
    let mut scheme = default_scheme.to_string();
    if let Some(i) = url.find(':') {
        let head = &url[..i];
        if i > 0
            && head.starts_with(|c: char| c.is_ascii_alphabetic())
            && head
                .chars()
                .all(|c| c.is_ascii_alphanumeric() || matches!(c, '+' | '-' | '.'))
        {
            scheme = head.to_ascii_lowercase();
            url = url[i + 1..].to_string();
        }
    }
    let mut netloc = String::new();
    if url.starts_with("//") {
        let rest = &url[2..];
        let end = rest.find(['/', '?', '#']).unwrap_or(rest.len());
        netloc = rest[..end].to_string();
        url = rest[end..].to_string();
        let (open, close) = (netloc.contains('['), netloc.contains(']'));
        if open != close {
            return Err("Invalid IPv6 URL".to_string());
        }
        if open {
            check_bracketed_netloc(&netloc)?;
        }
    }
    let mut fragment = String::new();
    if let Some((a, b)) = url.split_once('#') {
        fragment = b.to_string();
        url = a.to_string();
    }
    let mut query = String::new();
    if let Some((a, b)) = url.split_once('?') {
        query = b.to_string();
        url = a.to_string();
    }
    let mut params = String::new();
    if USES_PARAMS.contains(&scheme.as_str()) && url.contains(';') {
        let from = url.rfind('/').unwrap_or(0);
        if let Some(i) = url[from..].find(';') {
            params = url[from + i + 1..].to_string();
            url.truncate(from + i);
        }
    }
    Ok(Split {
        scheme,
        netloc,
        path: url,
        params,
        query,
        fragment,
    })
}

/// `_check_bracketed_netloc` and `_check_bracketed_host`.
fn check_bracketed_netloc(netloc: &str) -> Result<(), String> {
    let hostinfo = netloc.rsplit_once('@').map_or(netloc, |(_, h)| h);
    let Some((before, bracketed)) = hostinfo.split_once('[') else {
        // Unreachable with a `[` in the netloc, which came from here.
        return Ok(());
    };
    if !before.is_empty() {
        return Err("Invalid IPv6 URL".to_string());
    }
    let (host, after) = bracketed.split_once(']').unwrap_or((bracketed, ""));
    if !after.is_empty() && !after.starts_with(':') {
        return Err("Invalid IPv6 URL".to_string());
    }
    if let Some(rest) = host.strip_prefix('v') {
        // `\Av[a-fA-F0-9]+\..+\Z`
        let digits = rest.chars().take_while(char::is_ascii_hexdigit).count();
        let tail = &rest[digits..];
        if digits == 0 || tail.len() < 2 || !tail.starts_with('.') {
            return Err("IPvFuture address is invalid".to_string());
        }
        return Ok(());
    }
    let ip = host.split('%').next().unwrap_or(host);
    if ip.parse::<Ipv6Addr>().is_ok() {
        Ok(())
    } else if ip.parse::<std::net::Ipv4Addr>().is_ok() {
        Err("An IPv4 address cannot be in brackets".to_string())
    } else {
        Err(format!(
            "'{host}' does not appear to be an IPv4 or IPv6 address"
        ))
    }
}

/// `SplitResult._hostinfo`: the host (brackets removed, not lowercased) and the port text.
fn hostinfo(netloc: &str) -> (&str, Option<&str>) {
    let info = netloc.rsplit_once('@').map_or(netloc, |(_, h)| h);
    let (host, port) = match info.split_once('[') {
        Some((_, bracketed)) => {
            let (host, after) = bracketed.split_once(']').unwrap_or((bracketed, ""));
            (host, after.split_once(':').map_or("", |(_, p)| p))
        }
        None => info.split_once(':').unwrap_or((info, "")),
    };
    (host, Some(port).filter(|p| !p.is_empty()))
}

/// `SplitResult.hostname`: `None` when empty, lowercased up to a `%zone`.
fn hostname(netloc: &str) -> Option<String> {
    let (host, _) = hostinfo(netloc);
    if host.is_empty() {
        return None;
    }
    Some(match host.split_once('%') {
        Some((h, zone)) => format!("{}%{zone}", h.to_lowercase()),
        None => host.to_lowercase(),
    })
}

/// `addr` with the password of its userinfo masked as `***`: scheme, user, host, port and path
/// stay. A password may hold `/`, `?`, `#` or `:`, so the userinfo is everything up to the last
/// `@` (after the `//`, when there is one) and the password everything after its first `:`.
/// A path that holds an `@` is masked too, which only errs on the safe side.
fn redact(addr: &str) -> String {
    // Skip a `//` only when what precedes it is a scheme (`u:pa//ss@h` has none).
    let start = addr
        .find("//")
        .filter(|&i| {
            let head = addr[..i].strip_suffix(':').unwrap_or("\0");
            head.starts_with(|c: char| c.is_ascii_alphabetic())
                && head
                    .chars()
                    .all(|c| c.is_ascii_alphanumeric() || matches!(c, '+' | '-' | '.'))
        })
        .map_or(0, |i| i + 2);
    let Some(at) = addr.rfind('@').filter(|&at| at >= start) else {
        return addr.to_string();
    };
    match addr[start..at].split_once(':') {
        Some((user, pw)) if !pw.is_empty() => {
            format!("{}{user}:***{}", &addr[..start], &addr[at..])
        }
        _ => addr.to_string(),
    }
}

/// `SplitResult.port`: `None` when absent, else `0..=65535` or `urlsplit`'s own error.
/// `masked`: the port text is a password's start (the `@` came after the netloc ended), so the
/// text must not show it.
fn port(netloc: &str, masked: bool) -> Result<Option<u16>, String> {
    let Some(p) = hostinfo(netloc).1 else {
        return Ok(None);
    };
    if !p.chars().all(|c| c.is_ascii_digit()) {
        let p = if masked { "***" } else { p };
        return Err(format!("Port could not be cast to integer value as '{p}'"));
    }
    match p.parse::<u16>() {
        Ok(n) => Ok(Some(n)),
        Err(_) => Err("Port out of range 0-65535".to_string()),
    }
}

/// `SplitResult._userinfo`: user name and password text (`None` without a `:`).
fn userinfo(netloc: &str) -> Option<(&str, Option<&str>)> {
    let (info, _) = netloc.rsplit_once('@')?;
    Some(match info.split_once(':') {
        Some((u, p)) => (u, Some(p)),
        None => (info, None),
    })
}

/// Port of `docker.utils.parse_host` (`utils.py:233-312`) for Linux: the URL it builds is
/// returned as its parts. `tls` is `bool(TLSConfig)`; `http://` and `https://` override it.
pub fn parse_host(addr: &str, tls: bool) -> Result<ParsedHost, String> {
    let unix_default = || ParsedHost::Unix(PathBuf::from(DEFAULT_SOCKET));
    if addr.is_empty() || addr.trim() == "unix://" {
        return Ok(unix_default());
    }
    let addr = addr.trim();
    // Deliberately not docker-py's text: its refusals echo the whole value, password included,
    // into a stored, UI-visible error.
    let shown = redact(addr);
    let mut tls = tls;

    let mut parsed = urlparse(addr, "")?;
    let mut proto = parsed.scheme.clone();
    if proto.is_empty()
        || proto
            .chars()
            .any(|c| !(c.is_ascii_alphabetic() || c == '+'))
    {
        parsed = urlparse(&format!("//{addr}"), "tcp")?;
        proto = "tcp".to_string();
    }
    if proto == "fd" {
        return Err("fd protocol is not implemented".to_string());
    }
    if proto == "http" || proto == "https" {
        tls = proto == "https";
        proto = "tcp".to_string();
    } else if proto == "http+unix" {
        proto = "unix".to_string();
    }
    if !matches!(proto.as_str(), "tcp" | "unix" | "npipe" | "ssh") {
        return Err(format!("Invalid bind address protocol: {shown}"));
    }
    let format_error = || format!("Invalid bind address format: {shown}");
    if proto == "tcp" && parsed.netloc.is_empty() {
        return Err(format_error());
    }
    let password = userinfo(&parsed.netloc).and_then(|(_, p)| p).unwrap_or("");
    if !parsed.params.is_empty()
        || !parsed.query.is_empty()
        || !parsed.fragment.is_empty()
        || !password.is_empty()
    {
        return Err(format_error());
    }
    if !parsed.path.is_empty() && proto == "ssh" {
        return Err(format!(
            "Invalid bind address format: no path allowed for this protocol: {shown}"
        ));
    }
    let mut path = parsed.path.clone();
    if proto == "unix" {
        if let Some(h) = hostname(&parsed.netloc) {
            path = format!("{h}/{path}");
        }
    }
    let mut port_number = 0;
    if proto == "tcp" || proto == "ssh" {
        port_number = port(
            &parsed.netloc,
            !parsed.netloc.contains('@') && addr.contains('@'),
        )?
        .unwrap_or(0);
        if port_number == 0 && proto != "ssh" {
            return Err(format!(
                "Invalid bind address format: port is required: {shown}"
            ));
        }
    }
    match proto.as_str() {
        "ssh" => Ok(ParsedHost::Ssh),
        "npipe" => Ok(ParsedHost::Npipe),
        "unix" => {
            // `UnixHTTPAdapter`: the URL without its scheme, a leading `/` added.
            let path = path.trim_end_matches('/');
            Ok(ParsedHost::Unix(PathBuf::from(if path.starts_with('/') {
                path.to_string()
            } else {
                format!("/{path}")
            })))
        }
        _ => {
            let host = hostname(&parsed.netloc);
            // No host drops the user name too (`netloc` is rebuilt as `127.0.0.1:<port>`).
            let user = host.as_ref().and_then(|_| {
                // Only a password that is present (`u:@h`) makes requests send a header.
                userinfo(&parsed.netloc)
                    .and_then(|(u, p)| p.map(|_| unquote(u)))
                    .filter(|u| !u.is_empty())
            });
            Ok(ParsedHost::Tcp {
                https: tls,
                host: host.unwrap_or_else(|| DEFAULT_HTTP_HOST.to_string()),
                port: port_number,
                path: path.trim_end_matches('/').to_string(),
                user,
            })
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::fs;
    use std::path::Path;

    const S: &str = ". TLS configurations should map the Docker CLI client configurations. See https://docs.docker.com/engine/articles/https/ for API details.";

    fn tcp(https: bool, host: &str, port: u16, path: &str, user: Option<&str>) -> ParsedHost {
        ParsedHost::Tcp {
            https,
            host: host.to_string(),
            port,
            path: path.to_string(),
            user: user.map(str::to_string),
        }
    }

    fn err(s: &str) -> Result<ParsedHost, String> {
        Err(s.to_string())
    }

    fn env(pairs: &[(&str, &str)]) -> Vec<(String, String)> {
        pairs
            .iter()
            .map(|(k, v)| (k.to_string(), v.to_string()))
            .collect()
    }

    fn pem_pair(names: &[&str]) -> (String, String) {
        let key = rcgen::KeyPair::generate().unwrap();
        let params =
            rcgen::CertificateParams::new(names.iter().map(|s| s.to_string()).collect::<Vec<_>>())
                .unwrap();
        let cert = params.self_signed(&key).unwrap();
        (cert.pem(), key.serialize_pem())
    }

    /// `ca.pem`, `cert.pem` and `key.pem` in `dir`.
    fn write_tls_files(dir: &Path) {
        fs::create_dir_all(dir).unwrap();
        fs::write(dir.join("ca.pem"), pem_pair(&["ca"]).0).unwrap();
        let (cert, key) = pem_pair(&["client"]);
        fs::write(dir.join("cert.pem"), cert).unwrap();
        fs::write(dir.join("key.pem"), key).unwrap();
    }

    fn tcp_of(host: &DockerHost) -> &TcpDaemon {
        match host {
            DockerHost::Tcp(d) => d,
            DockerHost::Unix(_) => panic!("not tcp"),
        }
    }

    fn tls_of(host: &DockerHost) -> Option<&DaemonTls> {
        tcp_of(host).tls.as_ref()
    }

    #[test]
    fn a_refused_docker_host_never_names_its_password() {
        for addr in [
            "foo://u:s3cret@h:1",
            "tcp://u:s3cret@h:x",
            "tcp://u:s3cret@h",
            "tcp://u:s3cret@h:0",
            "tcp://u:s3cret@h:2375?x=1",
            "tcp://u:s3c#ret@h:2375",
            "tcp://u:s3c/ret@h:2375",
            "tcp://u:s3c?ret@h:2375",
            "tcp://u:s3cret@h:2375",
            "ssh://u:s3cret@h:22/path",
            "u:s3cret@h:2375",
            "u:pa//ss@h:2375",
            "u:pa//ss@1.2.3.4:2375",
            "http://u:s3cret@h:99999",
        ] {
            let e = parse_host(addr, false).expect_err(addr);
            assert!(!e.contains("s3c") && !e.contains("pa//ss"), "{addr:?}: {e}");
        }
        assert_eq!(
            parse_host("tcp://u:s3cret@h:x", false),
            Err("Invalid bind address format: tcp://u:***@h:x".to_string())
        );
        // The "port" is the password's start here; the netloc is just `u:s3cret`.
        assert_eq!(
            parse_host("tcp://u:s3cret/x@h:2375", false),
            Err("Port could not be cast to integer value as '***'".to_string())
        );
        assert_eq!(
            port("u:s3cret", true),
            Err("Port could not be cast to integer value as '***'".to_string())
        );
        let e = DockerHost::from_env(Some("tcp://u:s3cret@h:2375"), &[]).expect_err("refused");
        assert!(!e.contains("s3cret"), "{e}");
    }

    #[test]
    fn docker_host_parses_like_docker_py() {
        let rows: Vec<(&str, Result<ParsedHost, String>)> =
            vec![
            ("tcp://h:2375", Ok(tcp(false, "h", 2375, "", None))),
            ("h:2375", err("Invalid bind address protocol: h:2375")),
            (
                "localhost:2375",
                err("Invalid bind address protocol: localhost:2375"),
            ),
            ("127.0.0.1:2375", Ok(tcp(false, "127.0.0.1", 2375, "", None))),
            ("my.host:2375", Ok(tcp(false, "my.host", 2375, "", None))),
            (
                "docker-host:2375",
                Ok(tcp(false, "docker-host", 2375, "", None)),
            ),
            (
                "tcp://h",
                err("Invalid bind address format: port is required: tcp://h"),
            ),
            (
                "http://h",
                err("Invalid bind address format: port is required: http://h"),
            ),
            (
                "tcp://h:0",
                err("Invalid bind address format: port is required: tcp://h:0"),
            ),
            (
                "tcp://h:",
                err("Invalid bind address format: port is required: tcp://h:"),
            ),
            (
                "tcp://[::1]",
                err("Invalid bind address format: port is required: tcp://[::1]"),
            ),
            ("tcp://:2375", Ok(tcp(false, "127.0.0.1", 2375, "", None))),
            ("tcp://u@:2375", Ok(tcp(false, "127.0.0.1", 2375, "", None))),
            ("tcp://", err("Invalid bind address format: tcp://")),
            ("tcp://h:2375/pre/", Ok(tcp(false, "h", 2375, "/pre", None))),
            ("tcp://h:2375/", Ok(tcp(false, "h", 2375, "", None))),
            ("tcp://u@h:2375", Ok(tcp(false, "h", 2375, "", None))),
            ("tcp://@h:1", Ok(tcp(false, "h", 1, "", None))),
            ("tcp://u:@h:2375", Ok(tcp(false, "h", 2375, "", Some("u")))),
            (
                "tcp://u:p@h:2375",
                err("Invalid bind address format: tcp://u:***@h:2375"),
            ),
            (
                "tcp://h:2375?x=1",
                err("Invalid bind address format: tcp://h:2375?x=1"),
            ),
            ("tcp://h:2375?", Ok(tcp(false, "h", 2375, "", None))),
            ("tcp://h:2375#", Ok(tcp(false, "h", 2375, "", None))),
            (
                "tcp://h:2375#f",
                err("Invalid bind address format: tcp://h:2375#f"),
            ),
            ("tcp://h:99999", err("Port out of range 0-65535")),
            (
                "tcp://h:abc",
                err("Port could not be cast to integer value as 'abc'"),
            ),
            (
                "tcp://h:1:2",
                err("Port could not be cast to integer value as '1:2'"),
            ),
            ("tcp://[::1:2375", err("Invalid IPv6 URL")),
            ("tcp://[::1]x:2375", err("Invalid IPv6 URL")),
            (
                "tcp://[1.2.3.4]:5",
                err("An IPv4 address cannot be in brackets"),
            ),
            (
                "tcp://[zz]:5",
                err("'zz' does not appear to be an IPv4 or IPv6 address"),
            ),
            ("tcp://[::1]:2375", Ok(tcp(false, "::1", 2375, "", None))),
            ("TCP://H:1", Ok(tcp(false, "h", 1, "", None))),
            (" tcp://h:1 ", Ok(tcp(false, "h", 1, "", None))),
            ("tcp://h:1/a;b", Ok(tcp(false, "h", 1, "/a;b", None))),
            (
                "http://h:1/a;b",
                err("Invalid bind address format: http://h:1/a;b"),
            ),
            (
                "ssh://u@h/p",
                err("Invalid bind address format: no path allowed for this protocol: ssh://u@h/p"),
            ),
            ("ssh://u@h", Ok(ParsedHost::Ssh)),
            (
                "ssh://h:abc",
                err("Port could not be cast to integer value as 'abc'"),
            ),
            ("foo://h:1", err("Invalid bind address protocol: foo://h:1")),
            ("fd://", err("fd protocol is not implemented")),
            ("fd://1", err("fd protocol is not implemented")),
            ("npipe:////./pipe/x", Ok(ParsedHost::Npipe)),
            ("http+unix:///x", Ok(ParsedHost::Unix(PathBuf::from("/x")))),
            (
                "http+unix://x/y",
                Ok(ParsedHost::Unix(PathBuf::from("/x//y"))),
            ),
            (
                "unix:// ",
                Ok(ParsedHost::Unix(PathBuf::from("/var/run/docker.sock"))),
            ),
            (" unix:///x", Ok(ParsedHost::Unix(PathBuf::from("/x")))),
            ("https://h:1", Ok(tcp(true, "h", 1, "", None))),
        ];
        for (addr, want) in rows {
            assert_eq!(parse_host(addr, false), want, "{addr:?}");
        }
        assert_eq!(
            parse_host("tcp://h:2375", true),
            Ok(tcp(true, "h", 2375, "", None))
        );
        assert_eq!(
            parse_host("h:2375", true),
            err("Invalid bind address protocol: h:2375")
        );
        assert_eq!(
            parse_host("http://h:1", true),
            Ok(tcp(false, "h", 1, "", None))
        );
        assert_eq!(
            parse_host("https://h:1", false),
            Ok(tcp(true, "h", 1, "", None))
        );
    }

    #[test]
    fn unix_values_are_unchanged() {
        let sock = |p: &str| Ok(DockerHost::Unix(PathBuf::from(p)));
        assert_eq!(
            DockerHost::from_env(None, &[]),
            sock("/var/run/docker.sock")
        );
        assert_eq!(
            DockerHost::from_env(Some(""), &[]),
            sock("/var/run/docker.sock")
        );
        assert_eq!(
            DockerHost::from_env(Some("unix://"), &[]),
            sock("/var/run/docker.sock")
        );
        assert_eq!(DockerHost::from_env(Some("unix:///x"), &[]), sock("/x"));
        assert_eq!(
            DockerHost::from_env(Some("unix:///run/user/1000/docker.sock"), &[]),
            sock("/run/user/1000/docker.sock")
        );
    }

    #[test]
    fn refusals_are_docker_pys() {
        for (value, text) in [
            (
                "ssh://user@h",
                "Install paramiko package to enable ssh:// support",
            ),
            (
                "npipe:////./pipe/docker_engine",
                "The npipe:// protocol is only supported on Windows",
            ),
            ("fd://", "fd protocol is not implemented"),
            ("foo://h:1", "Invalid bind address protocol: foo://h:1"),
        ] {
            let e = DockerHost::from_env(Some(value), &[]).unwrap_err();
            assert_eq!(e, text);
            assert!(!e.contains("VW_ENGINE_SPAWN"), "{e}");
        }
    }

    #[test]
    fn tls_switches_follow_kwargs_from_env() {
        let tmp = tempfile::tempdir().unwrap();
        let dir = tmp.path().join("certs");
        write_tls_files(&dir);
        let d = dir.to_str().unwrap();
        let from = |value: &str, pairs: &[(&str, &str)]| {
            DockerHost::from_env(Some(value), &env(pairs)).unwrap()
        };

        assert!(tls_of(&from("tcp://h:2375", &[])).is_none());

        let h = from("tcp://h:2375", &[("DOCKER_CERT_PATH", d)]);
        let t = tls_of(&h).unwrap();
        assert_eq!(t.check, ServerCheck::Skip);
        assert_eq!(
            t.client_cert,
            Some((dir.join("cert.pem"), dir.join("key.pem")))
        );
        assert_eq!(tcp_of(&h).scheme(), "https");

        let h = from(
            "tcp://h:2375",
            &[("DOCKER_CERT_PATH", d), ("DOCKER_TLS_VERIFY", "1")],
        );
        assert_eq!(
            tls_of(&h).unwrap().check,
            ServerCheck::CaFile(dir.join("ca.pem"))
        );

        // Any non-empty value, "0" included, turns verification on; HOME/.docker is the default.
        let home = tmp.path().join("home");
        write_tls_files(&home.join(".docker"));
        let h = from(
            "tcp://h:2375",
            &[("DOCKER_TLS_VERIFY", "0"), ("HOME", home.to_str().unwrap())],
        );
        let t = tls_of(&h).unwrap();
        assert_eq!(t.check, ServerCheck::CaFile(home.join(".docker/ca.pem")));
        assert_eq!(
            t.client_cert,
            Some((home.join(".docker/cert.pem"), home.join(".docker/key.pem")))
        );

        // Empty values are unset.
        let h = from(
            "tcp://h:2375",
            &[("DOCKER_TLS_VERIFY", ""), ("DOCKER_CERT_PATH", "")],
        );
        assert!(tls_of(&h).is_none());

        // http:// stays plain whatever the env says.
        let h = from(
            "http://h:2375",
            &[("DOCKER_TLS_VERIFY", "1"), ("DOCKER_CERT_PATH", d)],
        );
        assert!(tls_of(&h).is_none());
        assert_eq!(tcp_of(&h).scheme(), "http");

        // https:// with no TLS env: default roots, no client certificate.
        let h = from("https://h:2376", &[]);
        let t = tls_of(&h).unwrap();
        assert_eq!(t.check, ServerCheck::DefaultRoots);
        assert_eq!(t.client_cert, None);
        assert_eq!(t.config().alpn_protocols, vec![b"http/1.1".to_vec()]);
    }

    #[test]
    fn missing_tls_files_are_tls_parameter_errors() {
        let tmp = tempfile::tempdir().unwrap();
        let empty = tmp.path().join("empty");
        fs::create_dir(&empty).unwrap();
        let e = empty.to_str().unwrap();
        let client_text = format!(
            "Path to a certificate and key files must be provided through the client_cert param{S}"
        );
        let ca_text = format!("Invalid CA certificate provided for `ca_cert`.{S}");

        assert_eq!(
            DockerHost::from_env(Some("tcp://h:1"), &env(&[("DOCKER_CERT_PATH", e)])),
            Err(client_text.clone())
        );
        // The TLS files error wins over a bad host.
        assert_eq!(
            DockerHost::from_env(
                Some("ssh://u@h"),
                &env(&[("DOCKER_TLS_VERIFY", "1"), ("DOCKER_CERT_PATH", e)])
            ),
            Err(client_text)
        );

        let no_ca = tmp.path().join("no_ca");
        write_tls_files(&no_ca);
        fs::remove_file(no_ca.join("ca.pem")).unwrap();
        let n = no_ca.to_str().unwrap();
        assert_eq!(
            DockerHost::from_env(
                Some("tcp://h:1"),
                &env(&[("DOCKER_CERT_PATH", n), ("DOCKER_TLS_VERIFY", "1")])
            ),
            Err(ca_text)
        );
        // Without verification ca.pem is not needed.
        assert!(DockerHost::from_env(Some("tcp://h:1"), &env(&[("DOCKER_CERT_PATH", n)])).is_ok());
    }

    #[test]
    fn ca_bundle_env_overrides_like_requests() {
        let tmp = tempfile::tempdir().unwrap();
        let dir = tmp.path().join("certs");
        write_tls_files(&dir);
        let other = dir.join("other.pem");
        fs::write(&other, pem_pair(&["other"]).0).unwrap();
        let (d, o) = (dir.to_str().unwrap(), other.to_str().unwrap());

        let check = |value: &str, pairs: &[(&str, &str)]| {
            let h = DockerHost::from_env(Some(value), &env(pairs))?;
            Ok::<_, String>(tls_of(&h).unwrap().check.clone())
        };
        let want = ServerCheck::CaFile(other.clone());
        assert_eq!(
            check(
                "tcp://h:1",
                &[("DOCKER_CERT_PATH", d), ("REQUESTS_CA_BUNDLE", o)]
            ),
            Ok(want.clone())
        );
        assert_eq!(
            check(
                "tcp://h:1",
                &[("DOCKER_CERT_PATH", d), ("CURL_CA_BUNDLE", o)]
            ),
            Ok(want.clone())
        );
        assert_eq!(
            check(
                "tcp://h:1",
                &[
                    ("DOCKER_CERT_PATH", d),
                    ("REQUESTS_CA_BUNDLE", ""),
                    ("CURL_CA_BUNDLE", o)
                ]
            ),
            Ok(want.clone())
        );
        // REQUESTS_CA_BUNDLE wins over CURL_CA_BUNDLE when both are set.
        assert_eq!(
            check(
                "https://h:1",
                &[("REQUESTS_CA_BUNDLE", o), ("CURL_CA_BUNDLE", "/nope.pem")]
            ),
            Ok(want)
        );
        assert_eq!(
            check("https://h:1", &[("REQUESTS_CA_BUNDLE", "/nope.pem")]),
            Err(
                "Could not find a suitable TLS CA certificate bundle, invalid path: /nope.pem"
                    .to_string()
            )
        );
        assert_eq!(
            check("https://h:1", &[("REQUESTS_CA_BUNDLE", d)]),
            Err(format!(
                "lmw supports only a CA bundle file, not a directory: {d}"
            ))
        );
        // A plain daemon never reads the bundle.
        assert!(DockerHost::from_env(
            Some("http://h:1"),
            &env(&[("REQUESTS_CA_BUNDLE", "/nope.pem")])
        )
        .is_ok());
    }

    #[test]
    fn bad_pem_names_the_file_not_the_contents() {
        let tmp = tempfile::tempdir().unwrap();
        let dir = tmp.path().join("certs");
        write_tls_files(&dir);
        let d = dir.to_str().unwrap();
        // A key file holding a certificate only.
        let key = dir.join("key.pem");
        fs::write(&key, pem_pair(&["x"]).0).unwrap();
        let e =
            DockerHost::from_env(Some("tcp://h:1"), &env(&[("DOCKER_CERT_PATH", d)])).unwrap_err();
        assert_eq!(e, format!("{}: no private key found", key.display()));
        assert!(!e.contains("BEGIN"));

        // A certificate file holding no certificate.
        write_tls_files(&dir);
        let cert = dir.join("cert.pem");
        fs::write(&cert, "not a pem\n").unwrap();
        let e =
            DockerHost::from_env(Some("tcp://h:1"), &env(&[("DOCKER_CERT_PATH", d)])).unwrap_err();
        assert_eq!(e, format!("{}: no certificate found", cert.display()));

        // A single-line key whose base64 is not valid: the text never carries file bytes.
        write_tls_files(&dir);
        let secret = "c2VjcmV0LWtleS1ieXRlcw!!";
        fs::write(
            &key,
            format!("-----BEGIN PRIVATE KEY-----{secret}-----END PRIVATE KEY-----\n"),
        )
        .unwrap();
        let e =
            DockerHost::from_env(Some("tcp://h:1"), &env(&[("DOCKER_CERT_PATH", d)])).unwrap_err();
        assert!(e.starts_with(&key.display().to_string()), "{e}");
        assert!(!e.contains("c2VjcmV0") && !e.contains("PRIVATE"), "{e}");

        // A CA file with no certificate.
        write_tls_files(&dir);
        let ca = dir.join("ca.pem");
        fs::write(&ca, "").unwrap();
        let e = DockerHost::from_env(
            Some("tcp://h:1"),
            &env(&[("DOCKER_CERT_PATH", d), ("DOCKER_TLS_VERIFY", "1")]),
        )
        .unwrap_err();
        assert_eq!(e, format!("{}: no certificate found", ca.display()));
    }

    #[test]
    fn tls_env_is_ignored_for_a_unix_host() {
        let tmp = tempfile::tempdir().unwrap();
        let e = tmp.path().to_str().unwrap();
        let vars = env(&[("DOCKER_TLS_VERIFY", "1"), ("DOCKER_CERT_PATH", e)]);
        assert_eq!(
            DockerHost::from_env(None, &vars),
            Ok(DockerHost::Unix(PathBuf::from("/var/run/docker.sock")))
        );
        assert_eq!(
            DockerHost::from_env(Some("unix:///x"), &vars),
            Ok(DockerHost::Unix(PathBuf::from("/x")))
        );
    }

    #[test]
    fn host_header_and_address() {
        let host = |v: &str| DockerHost::from_env(Some(v), &[]).unwrap();
        for (v, header, addr) in [
            ("tcp://h:2375", "h:2375", "h:2375"),
            ("tcp://h:80", "h", "h:80"),
            ("https://h:443", "h", "h:443"),
            ("https://h:80", "h:80", "h:80"),
            ("tcp://[::1]:2375", "[::1]:2375", "[::1]:2375"),
            ("tcp://H:2375", "h:2375", "h:2375"),
        ] {
            assert_eq!(tcp_of(&host(v)).host_header(), header, "{v}");
            assert_eq!(host(v).address(), addr, "{v}");
        }
        // requests sends a header for `u:@h` (empty password) but none for `u@h`.
        assert_eq!(
            tcp_of(&host("tcp://u:@h:2375")).authorization.as_deref(),
            Some("Basic dTo=")
        );
        assert_eq!(tcp_of(&host("tcp://u@h:2375")).authorization, None);
        assert_eq!(tcp_of(&host("tcp://h:2375")).authorization, None);
        assert_eq!(tcp_of(&host("tcp://h:2375/pre/")).prefix, "/pre");
        assert_eq!(
            DockerHost::Unix(PathBuf::from("/x/docker.sock")).address(),
            "/x/docker.sock"
        );
    }
}
