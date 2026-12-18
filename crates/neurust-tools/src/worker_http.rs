//! HTTP requests over host-provided, per-call egress broker streams.
//!
//! This transport is built into neurust-tools rather than tied to one host or
//! product. A launcher supplies the private stream connector and the daemon
//! still decides whether each opened destination is within the active fence.

use std::sync::Arc;

#[derive(Clone)]
pub struct WorkerHttpEgress {
    pub(crate) connector: Arc<dyn crate::worker_runtime::WorkerBrokerConnector>,
    pub(crate) execution_id: String,
    pub(crate) fence_generation: u64,
}

impl WorkerHttpEgress {
    /// Bind broker streams to the worker execution and its current egress fence.
    #[must_use]
    pub fn new(
        connector: Arc<dyn crate::worker_runtime::WorkerBrokerConnector>,
        execution_id: impl Into<String>,
        fence_generation: u64,
    ) -> Self {
        Self { connector, execution_id: execution_id.into(), fence_generation }
    }
}

pub(crate) type WorkerFetchEgress = WorkerHttpEgress;

/// A bounded HTTP response transported over a daemon-authorized worker stream.
#[derive(Debug)]
pub struct BrokeredHttpResource {
    pub status: u16,
    pub headers: Vec<(String, String)>,
    pub body: Vec<u8>,
}

/// Send one bounded HTTP request over an execution-fenced egress stream.
///
/// The destination is opened by the daemon after checking the active tool and
/// call grant. Redirects are returned as ordinary responses; callers must
/// validate and request each redirect as a separate resource.
#[cfg(any(unix, windows))]
pub async fn worker_http_resource(
    egress: &WorkerHttpEgress,
    raw_url: &str,
    method: &str,
    headers: &[(String, String)],
    body: &[u8],
    timeout_ms: u64,
    response_limit: usize,
) -> Result<BrokeredHttpResource, String> {
    if method.is_empty()
        || method.len() > 32
        || !method
            .bytes()
            .all(|byte| byte.is_ascii_alphanumeric() || b"!#$%&'*+-.^_`|~".contains(&byte))
    {
        return Err("brokered HTTP method must be a valid token".into());
    }
    if body.len() > 1024 * 1024 {
        return Err("brokered HTTP request body exceeds 1048576 bytes".into());
    }
    if timeout_ms == 0
        || timeout_ms > 120_000
        || response_limit == 0
        || response_limit > 64 * 1024 * 1024
    {
        return Err("brokered HTTP bounds are outside supported limits".into());
    }
    if headers.len() > 64
        || headers.iter().any(|(name, value)| {
            name.is_empty()
                || name.len() > 256
                || value.len() > 16 * 1024
                || name.bytes().any(|byte| {
                    !(byte.is_ascii_alphanumeric() || b"!#$%&'*+-.^_`|~".contains(&byte))
                })
                || value.bytes().any(|byte| matches!(byte, b'\r' | b'\n' | 0))
        })
    {
        return Err("brokered HTTP request headers exceed supported limits".into());
    }
    tokio::time::timeout(
        std::time::Duration::from_millis(timeout_ms),
        worker_http_resource_inner(egress, raw_url, method, headers, body, response_limit),
    )
    .await
    .map_err(|_| "request timed out".to_owned())?
}

#[cfg(any(unix, windows))]
async fn worker_http_resource_inner(
    egress: &WorkerHttpEgress,
    raw_url: &str,
    method: &str,
    headers: &[(String, String)],
    body: &[u8],
    response_limit: usize,
) -> Result<BrokeredHttpResource, String> {
    use bytes::Bytes;
    use http_body_util::{BodyExt, Full};
    use hyper::{
        Request,
        client::conn::http1,
        header::{HeaderName, HeaderValue},
    };
    use hyper_util::rt::TokioIo;
    use neurust_core::tool::worker::{
        EgressOpenRequest, EgressOpenStatus, PROTOCOL_VERSION, read_egress_open_response,
        write_egress_open,
    };
    use std::convert::TryFrom;
    use std::pin::Pin;

    let current = reqwest::Url::parse(raw_url).map_err(|error| error.to_string())?;
    if !matches!(current.scheme(), "http" | "https")
        || !current.username().is_empty()
        || current.password().is_some()
        || current.host_str().is_none()
    {
        return Err("unsupported or credentialed URL".into());
    }
    let host = current.host_str().ok_or("URL has no host")?.to_owned();
    let port = current.port_or_known_default().ok_or("URL has no port")?;
    let mut stream = egress.connector.connect().await?;
    let open = EgressOpenRequest {
        protocol: PROTOCOL_VERSION,
        execution_id: egress.execution_id.clone(),
        fence_generation: egress.fence_generation,
        request_id: format!("browser_{}", neurust_core::id::ascending()),
        destination: neurust_core::tool::NetworkDestination { host: host.clone(), port },
    };
    write_egress_open(&mut stream, &open).await?;
    let decision = read_egress_open_response(&mut stream, &open).await?;
    if decision.status != EgressOpenStatus::Connected {
        return Err(format!("egress denied for {host}:{port}"));
    }

    let transport: Box<dyn BrokerHttpIo> = if current.scheme() == "https" {
        let roots =
            rustls::RootCertStore::from_iter(webpki_roots::TLS_SERVER_ROOTS.iter().cloned());
        let tls_config =
            rustls::ClientConfig::builder().with_root_certificates(roots).with_no_client_auth();
        let server_name = rustls::pki_types::ServerName::try_from(host.clone())
            .map_err(|error| format!("invalid TLS server name: {error}"))?;
        let tls = tokio_rustls::TlsConnector::from(Arc::new(tls_config))
            .connect(server_name, stream)
            .await
            .map_err(|error| format!("TLS handshake failed: {error}"))?;
        Box::new(tls)
    } else {
        Box::new(stream)
    };
    let io: Pin<Box<dyn BrokerHttpIo>> = Box::pin(transport);
    let (mut sender, connection) = http1::handshake(TokioIo::new(io))
        .await
        .map_err(|error| format!("HTTP connection failed: {error}"))?;
    tokio::spawn(async move {
        let _ = connection.await;
    });

    let authority = match current.port() {
        Some(port) => format!("{host}:{port}"),
        None => host.clone(),
    };
    let mut path = current.path().to_owned();
    if path.is_empty() {
        path.push('/');
    }
    if let Some(query) = current.query() {
        path.push('?');
        path.push_str(query);
    }
    let mut request = Request::builder()
        .method(method)
        .uri(path)
        .header("host", authority)
        .header("accept-encoding", "identity")
        .header("connection", "close");
    for (name, value) in headers {
        let name = HeaderName::from_bytes(name.as_bytes())
            .map_err(|_| "invalid brokered HTTP request header name".to_owned())?;
        let value = HeaderValue::from_str(value)
            .map_err(|_| "invalid brokered HTTP request header value".to_owned())?;
        if matches!(
            name.as_str(),
            "host"
                | "connection"
                | "content-length"
                | "transfer-encoding"
                | "proxy-authorization"
                | "proxy-connection"
                | "upgrade"
                | "accept-encoding"
        ) {
            continue;
        }
        request = request.header(name, value);
    }
    let request =
        request.body(Full::new(Bytes::copy_from_slice(body))).map_err(|error| error.to_string())?;
    let response = sender
        .send_request(request)
        .await
        .map_err(|error| format!("HTTP request failed: {error}"))?;
    let status = response.status().as_u16();
    let mut response_headers = Vec::new();
    for (name, value) in response.headers() {
        if matches!(
            name.as_str(),
            "connection"
                | "keep-alive"
                | "proxy-authenticate"
                | "proxy-authorization"
                | "proxy-connection"
                | "transfer-encoding"
                | "upgrade"
        ) {
            continue;
        }
        let value =
            value.to_str().map_err(|_| "server returned a non-text HTTP header".to_owned())?;
        if name.as_str().len() > 256 || value.len() > 16 * 1024 {
            return Err("server returned an oversized HTTP header".into());
        }
        response_headers.push((name.as_str().to_owned(), value.to_owned()));
        if response_headers.len() > 128 {
            return Err("server returned too many HTTP headers".into());
        }
    }
    let mut incoming = response.into_body();
    let mut body = Vec::new();
    while let Some(frame) = incoming.frame().await {
        let frame = frame.map_err(|error| format!("HTTP body failed: {error}"))?;
        if let Ok(data) = frame.into_data() {
            if body.len().saturating_add(data.len()) > response_limit {
                return Err("HTTP response exceeded its admitted byte limit".into());
            }
            body.extend_from_slice(&data);
        }
    }
    Ok(BrokeredHttpResource { status, headers: response_headers, body })
}

#[cfg(any(unix, windows))]
trait BrokerHttpIo: tokio::io::AsyncRead + tokio::io::AsyncWrite + Unpin + Send {}
#[cfg(any(unix, windows))]
impl<T> BrokerHttpIo for T where T: tokio::io::AsyncRead + tokio::io::AsyncWrite + Unpin + Send {}
#[cfg(any(unix, windows))]
trait FetchIo: tokio::io::AsyncRead + tokio::io::AsyncWrite + Unpin + Send {}
#[cfg(any(unix, windows))]
impl<T> FetchIo for T where T: tokio::io::AsyncRead + tokio::io::AsyncWrite + Unpin + Send {}

#[cfg(any(unix, windows))]
type BoxFetchIo = Box<dyn FetchIo>;

#[cfg(any(unix, windows))]
#[derive(Debug)]
pub(crate) struct BrokeredFetchResponse {
    pub(crate) status: u16,
    pub(crate) content_type: String,
    pub(crate) challenged: bool,
    pub(crate) final_url: String,
    pub(crate) redirect_url: Option<String>,
    pub(crate) retry_after: Option<String>,
    pub(crate) bytes: Vec<u8>,
    pub(crate) over_limit: bool,
}

impl BrokeredFetchResponse {
    pub(crate) fn into_tuple(self) -> (u16, String, bool, String, Option<String>, Vec<u8>, bool) {
        (
            self.status,
            self.content_type,
            self.challenged,
            self.final_url,
            self.redirect_url,
            self.bytes,
            self.over_limit,
        )
    }
}

/// Fetch through one daemon-authorized stream. Redirects are returned to the
/// host, which must authorize them as a separate tool call.
#[cfg(any(unix, windows))]
pub(crate) async fn worker_http_get(
    egress: &WorkerFetchEgress,
    raw_url: &str,
    timeout_ms: u64,
    user_agent: &str,
    accept: &str,
    response_limit: usize,
) -> std::result::Result<BrokeredFetchResponse, String> {
    let result = tokio::time::timeout(
        std::time::Duration::from_millis(timeout_ms),
        worker_http_get_inner(egress, raw_url, user_agent, accept, response_limit),
    )
    .await
    .map_err(|_| "request timed out".to_owned())??;
    Ok(result)
}

#[cfg(any(unix, windows))]
async fn worker_http_get_inner(
    egress: &WorkerFetchEgress,
    raw_url: &str,
    user_agent: &str,
    accept: &str,
    response_limit: usize,
) -> std::result::Result<BrokeredFetchResponse, String> {
    use bytes::Bytes;
    use http_body_util::{BodyExt, Full};
    use hyper::{Request, client::conn::http1};
    use hyper_util::rt::TokioIo;
    use neurust_core::tool::worker::{
        EgressOpenRequest, EgressOpenStatus, PROTOCOL_VERSION, read_egress_open_response,
        write_egress_open,
    };
    use std::convert::TryFrom;
    use std::pin::Pin;
    let current = reqwest::Url::parse(raw_url).map_err(|error| error.to_string())?;
    if !matches!(current.scheme(), "http" | "https")
        || !current.username().is_empty()
        || current.password().is_some()
        || current.host_str().is_none()
    {
        return Err("unsupported or credentialed URL".into());
    }
    let host = current.host_str().ok_or("URL has no host")?.to_owned();
    let port = current.port_or_known_default().ok_or("URL has no port")?;
    let mut stream = egress.connector.connect().await?;
    let open = EgressOpenRequest {
        protocol: PROTOCOL_VERSION,
        execution_id: egress.execution_id.clone(),
        fence_generation: egress.fence_generation,
        request_id: format!("fetch_{}", neurust_core::id::ascending()),
        destination: neurust_core::tool::NetworkDestination { host: host.clone(), port },
    };
    write_egress_open(&mut stream, &open).await?;
    let decision = read_egress_open_response(&mut stream, &open).await?;
    if decision.status != EgressOpenStatus::Connected {
        return Err(format!("egress denied for {host}:{port}"));
    }

    let transport: BoxFetchIo = if current.scheme() == "https" {
        let roots =
            rustls::RootCertStore::from_iter(webpki_roots::TLS_SERVER_ROOTS.iter().cloned());
        let tls_config =
            rustls::ClientConfig::builder().with_root_certificates(roots).with_no_client_auth();
        let server_name = rustls::pki_types::ServerName::try_from(host.clone())
            .map_err(|error| format!("invalid TLS server name: {error}"))?;
        let tls = tokio_rustls::TlsConnector::from(Arc::new(tls_config))
            .connect(server_name, stream)
            .await
            .map_err(|error| format!("TLS handshake failed: {error}"))?;
        Box::new(tls)
    } else {
        Box::new(stream)
    };
    let io: Pin<Box<dyn FetchIo>> = Box::pin(transport);
    let (mut sender, connection) = http1::handshake(TokioIo::new(io))
        .await
        .map_err(|error| format!("HTTP connection failed: {error}"))?;
    tokio::spawn(async move {
        let _ = connection.await;
    });
    let authority = current
        .host_str()
        .map(|host| match current.port() {
            Some(port) => format!("{host}:{port}"),
            None => host.to_owned(),
        })
        .ok_or("URL has no host")?;
    let mut path = current.path().to_owned();
    if path.is_empty() {
        path.push('/');
    }
    if let Some(query) = current.query() {
        path.push('?');
        path.push_str(query);
    }
    let request = Request::builder()
        .method("GET")
        .uri(path)
        .header("host", authority)
        .header("user-agent", user_agent)
        .header("accept", accept)
        .header("accept-language", "en-US,en;q=0.9")
        .header("accept-encoding", "identity")
        .header("connection", "close")
        .body(Full::new(Bytes::new()))
        .map_err(|error| error.to_string())?;
    let response = sender
        .send_request(request)
        .await
        .map_err(|error| format!("HTTP request failed: {error}"))?;
    let status = response.status().as_u16();
    let redirect_url = if matches!(status, 301 | 302 | 303 | 307 | 308) {
        response
            .headers()
            .get(hyper::header::LOCATION)
            .map(|location| {
                let location = location.to_str().map_err(|error| error.to_string())?;
                let next = current.join(location).map_err(|error| error.to_string())?;
                if !matches!(next.scheme(), "http" | "https")
                    || !next.username().is_empty()
                    || next.password().is_some()
                    || next.host_str().is_none()
                {
                    return Err("redirect used an unsupported or credentialed URL".to_owned());
                }
                Ok(next.to_string())
            })
            .transpose()?
    } else {
        None
    };
    let content_type = response
        .headers()
        .get(hyper::header::CONTENT_TYPE)
        .and_then(|value| value.to_str().ok())
        .unwrap_or("")
        .to_owned();
    let challenged = response
        .headers()
        .get("cf-mitigated")
        .and_then(|value| value.to_str().ok())
        .is_some_and(|value| value.eq_ignore_ascii_case("challenge"));
    let retry_after = response
        .headers()
        .get(hyper::header::RETRY_AFTER)
        .and_then(|value| value.to_str().ok())
        .map(str::to_owned);
    if response
        .headers()
        .get(hyper::header::CONTENT_ENCODING)
        .and_then(|value| value.to_str().ok())
        .is_some_and(|encoding| !encoding.eq_ignore_ascii_case("identity"))
    {
        return Err("server ignored the identity encoding request".into());
    }
    let mut body = response.into_body();
    let mut bytes = Vec::new();
    let mut over_limit = false;
    while let Some(frame) = body.frame().await {
        let frame = frame.map_err(|error| format!("HTTP body failed: {error}"))?;
        if let Ok(data) = frame.into_data() {
            if bytes.len().saturating_add(data.len()) > response_limit {
                let remaining = response_limit.saturating_sub(bytes.len());
                bytes.extend_from_slice(&data[..remaining]);
                over_limit = true;
                break;
            }
            bytes.extend_from_slice(&data);
        }
    }
    Ok(BrokeredFetchResponse {
        status,
        content_type,
        challenged,
        final_url: current.to_string(),
        redirect_url,
        retry_after,
        bytes,
        over_limit,
    })
}

#[cfg(all(test, any(unix, windows)))]
mod browser_resource_tests {
    use super::*;
    use crate::worker_runtime::{BoxedWorkerBrokerIo, WorkerBrokerConnector};
    use futures_util::future::BoxFuture;
    use neurust_core::tool::worker::{
        EgressOpenResponse, EgressOpenStatus, PROTOCOL_VERSION, read_egress_open,
        write_egress_open_response,
    };
    use std::sync::{Arc, Mutex};
    use tokio::io::{AsyncReadExt, AsyncWriteExt};
    use tokio::task::JoinHandle;

    struct FakeBroker {
        method: &'static str,
        request_body: Option<Vec<u8>>,
        server: Arc<Mutex<Option<JoinHandle<()>>>>,
    }

    impl WorkerBrokerConnector for FakeBroker {
        fn connect<'a>(&'a self) -> BoxFuture<'a, Result<BoxedWorkerBrokerIo, String>> {
            let method = self.method;
            let request_body = self.request_body.clone();
            let server = Arc::clone(&self.server);
            Box::pin(async move {
                let (worker, mut broker) = tokio::io::duplex(64 * 1024);
                let task = tokio::spawn(async move {
                    let open = read_egress_open(&mut broker).await.expect("valid egress open");
                    assert_eq!(open.destination.host, "example.test");
                    write_egress_open_response(
                        &mut broker,
                        &open,
                        &EgressOpenResponse {
                            protocol: PROTOCOL_VERSION,
                            execution_id: open.execution_id.clone(),
                            fence_generation: open.fence_generation,
                            request_id: open.request_id.clone(),
                            status: EgressOpenStatus::Connected,
                        },
                    )
                    .await
                    .expect("egress accepted");
                    let mut request = Vec::new();
                    let mut byte = [0_u8; 1];
                    while !request.ends_with(b"\r\n\r\n") {
                        broker.read_exact(&mut byte).await.expect("HTTP request bytes");
                        request.push(byte[0]);
                        assert!(request.len() < 16 * 1024);
                    }
                    assert!(
                        request.starts_with(format!("{method} /page?q=1 HTTP/1.1\r\n").as_bytes())
                    );
                    assert!(
                        request
                            .windows(b"accept: text/html".len())
                            .any(|window| { window.eq_ignore_ascii_case(b"accept: text/html") })
                    );
                    if let Some(expected) = request_body {
                        let mut body = vec![0; expected.len()];
                        broker.read_exact(&mut body).await.expect("HTTP request body");
                        assert_eq!(body, expected);
                    }
                    let body = if method == "HEAD" { b"".as_slice() } else { b"hello".as_slice() };
                    let response = "HTTP/1.1 200 OK\r\nContent-Length: 5\r\nContent-Type: text/html\r\nConnection: close\r\n\r\n";
                    broker.write_all(response.as_bytes()).await.expect("HTTP headers");
                    broker.write_all(body).await.expect("HTTP body");
                    broker.shutdown().await.expect("close response stream");
                });
                *server.lock().expect("server task mutex") = Some(task);
                Ok(Box::new(worker) as BoxedWorkerBrokerIo)
            })
        }
    }

    #[tokio::test]
    async fn inherited_http_resource_stream_supports_get_and_head() {
        for method in ["GET", "HEAD"] {
            let server = Arc::new(Mutex::new(None));
            let connector: Arc<dyn WorkerBrokerConnector> =
                Arc::new(FakeBroker { method, request_body: None, server: Arc::clone(&server) });
            let egress = WorkerHttpEgress::new(connector, "browser-execution", 7);
            let response = worker_http_resource(
                &egress,
                "http://example.test/page?q=1",
                method,
                &[("accept".into(), "text/html".into())],
                &[],
                5_000,
                1024,
            )
            .await
            .expect("brokered browser resource");
            assert_eq!(response.status, 200);
            assert_eq!(
                response.body.as_slice(),
                if method == "GET" { b"hello".as_slice() } else { b"".as_slice() }
            );
            assert!(
                response
                    .headers
                    .iter()
                    .any(|(name, value)| { name == "content-type" && value == "text/html" })
            );
            let task = server.lock().expect("server task mutex").take().expect("server task");
            task.await.expect("server task completed");
        }
    }

    #[tokio::test]
    async fn inherited_http_resource_stream_sends_method_and_body() {
        let server = Arc::new(Mutex::new(None));
        let body = br#"{"ready":true}"#.to_vec();
        let connector: Arc<dyn WorkerBrokerConnector> = Arc::new(FakeBroker {
            method: "PATCH",
            request_body: Some(body.clone()),
            server: Arc::clone(&server),
        });
        let egress = WorkerHttpEgress::new(connector, "browser-execution", 7);
        let response = worker_http_resource(
            &egress,
            "http://example.test/page?q=1",
            "PATCH",
            &[("accept".into(), "text/html".into())],
            &body,
            5_000,
            1024,
        )
        .await
        .expect("brokered raw request");
        assert_eq!(response.status, 200);
        let task = server.lock().expect("server task mutex").take().expect("server task");
        task.await.expect("server task completed");
    }

    #[tokio::test]
    async fn inherited_http_resource_rejects_invalid_method_before_opening_a_stream() {
        struct NoConnect;

        impl WorkerBrokerConnector for NoConnect {
            fn connect<'a>(&'a self) -> BoxFuture<'a, Result<BoxedWorkerBrokerIo, String>> {
                Box::pin(async { panic!("disallowed methods must not open an egress stream") })
            }
        }

        let egress = WorkerHttpEgress::new(Arc::new(NoConnect), "browser-execution", 7);
        let error = worker_http_resource(
            &egress,
            "https://example.test/page",
            "BAD METHOD",
            &[],
            &[],
            5_000,
            1024,
        )
        .await
        .expect_err("invalid method must be rejected");
        assert!(error.contains("valid token"));
    }
}
