//! HTTP requests over host-provided, per-call egress broker streams.
//!
//! This transport is built into neurust-tools rather than tied to one host or
//! product. A launcher supplies the private stream connector and the daemon
//! still decides whether each opened destination is within the active fence.

use std::sync::Arc;

#[derive(Clone)]
pub(crate) struct WorkerFetchEgress {
    pub(crate) connector: Arc<dyn crate::worker_runtime::WorkerBrokerConnector>,
    pub(crate) execution_id: String,
    pub(crate) fence_generation: u64,
}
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
    pub(crate) headers: Vec<(String, String)>,
    pub(crate) content_type: String,
    pub(crate) challenged: bool,
    pub(crate) final_url: String,
    pub(crate) retry_after: Option<String>,
    pub(crate) bytes: Vec<u8>,
    pub(crate) over_limit: bool,
}

pub(crate) struct WorkerHttpRequest<'a> {
    pub(crate) url: &'a str,
    pub(crate) method: &'a str,
    pub(crate) headers: &'a [(String, String)],
    pub(crate) body: &'a [u8],
    pub(crate) timeout_ms: u64,
    pub(crate) request_limit: usize,
    pub(crate) response_limit: usize,
}

impl BrokeredFetchResponse {
    pub(crate) fn into_tuple(self) -> (u16, String, bool, String, Vec<u8>, bool) {
        (
            self.status,
            self.content_type,
            self.challenged,
            self.final_url,
            self.bytes,
            self.over_limit,
        )
    }
}

/// Fetch through one daemon-authorized stream per destination. Redirects open
/// a new stream, so the daemon checks every destination against the call fence.
#[cfg(any(unix, windows))]
pub(crate) async fn worker_http_get(
    egress: &WorkerFetchEgress,
    raw_url: &str,
    timeout_ms: u64,
    user_agent: &str,
    accept: &str,
    response_limit: usize,
    follow_redirects: bool,
) -> std::result::Result<BrokeredFetchResponse, String> {
    let result = tokio::time::timeout(
        std::time::Duration::from_millis(timeout_ms),
        worker_http_get_inner(
            egress,
            raw_url,
            user_agent,
            accept,
            response_limit,
            follow_redirects,
        ),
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
    follow_redirects: bool,
) -> std::result::Result<BrokeredFetchResponse, String> {
    use bytes::Bytes;
    use http_body_util::{BodyExt, Full};
    use hyper::{Request, client::conn::http1};
    use hyper_util::rt::TokioIo;
    use neurust::tool::worker::{
        EgressOpenRequest, EgressOpenStatus, PROTOCOL_VERSION, read_egress_open_response,
        write_egress_open,
    };
    use std::convert::TryFrom;
    use std::pin::Pin;
    let mut current = reqwest::Url::parse(raw_url).map_err(|error| error.to_string())?;
    if !matches!(current.scheme(), "http" | "https")
        || !current.username().is_empty()
        || current.password().is_some()
        || current.host_str().is_none()
    {
        return Err("unsupported or credentialed URL".into());
    }
    for redirect in 0..=10 {
        let host = current.host_str().ok_or("URL has no host")?.to_owned();
        let port = current.port_or_known_default().ok_or("URL has no port")?;
        let mut stream = egress.connector.connect().await?;
        let open = EgressOpenRequest {
            protocol: PROTOCOL_VERSION,
            execution_id: egress.execution_id.clone(),
            fence_generation: egress.fence_generation,
            request_id: format!("fetch_{}", neurust::id::ascending()),
            destination: neurust::tool::NetworkDestination { host: host.clone(), port },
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
        if follow_redirects
            && matches!(status, 301 | 302 | 303 | 307 | 308)
            && let Some(location) = response.headers().get(hyper::header::LOCATION)
        {
            if redirect == 10 {
                return Err("too many redirects".into());
            }
            let location = location.to_str().map_err(|error| error.to_string())?;
            let next = current.join(location).map_err(|error| error.to_string())?;
            if !matches!(next.scheme(), "http" | "https")
                || !next.username().is_empty()
                || next.password().is_some()
            {
                return Err("redirect used an unsupported or credentialed URL".into());
            }
            current = next;
            continue;
        }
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
        let response_headers = response
            .headers()
            .iter()
            .filter_map(|(name, value)| {
                value.to_str().ok().map(|value| (name.as_str().to_owned(), value.to_owned()))
            })
            .collect();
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
        return Ok(BrokeredFetchResponse {
            status,
            headers: response_headers,
            content_type,
            challenged,
            final_url: current.to_string(),
            retry_after,
            bytes,
            over_limit,
        });
    }
    Err("too many redirects".into())
}

/// Send one bounded HTTP(S) request over a daemon-authorized stream. Redirects
/// are returned to the caller so browser interception can admit each next URL
/// as a separate request under the same call fence.
#[cfg(any(unix, windows))]
pub(crate) async fn worker_http_request(
    egress: &WorkerFetchEgress,
    request: WorkerHttpRequest<'_>,
) -> std::result::Result<BrokeredFetchResponse, String> {
    tokio::time::timeout(
        std::time::Duration::from_millis(request.timeout_ms),
        worker_http_request_inner(
            egress,
            request.url,
            request.method,
            request.headers,
            request.body,
            request.request_limit,
            request.response_limit,
        ),
    )
    .await
    .map_err(|_| "request timed out".to_owned())?
}

#[cfg(any(unix, windows))]
async fn worker_http_request_inner(
    egress: &WorkerFetchEgress,
    raw_url: &str,
    method: &str,
    headers: &[(String, String)],
    body: &[u8],
    request_limit: usize,
    response_limit: usize,
) -> std::result::Result<BrokeredFetchResponse, String> {
    use bytes::Bytes;
    use http_body_util::{BodyExt, Full};
    use hyper::{
        Method, Request,
        client::conn::http1,
        header::{HeaderName, HeaderValue},
    };
    use hyper_util::rt::TokioIo;
    use neurust::tool::worker::{
        EgressOpenRequest, EgressOpenStatus, PROTOCOL_VERSION, read_egress_open_response,
        write_egress_open,
    };
    use std::{convert::TryFrom, pin::Pin};

    if body.len() > request_limit {
        return Err(format!("request body exceeds {request_limit} bytes"));
    }
    let request_header_bytes =
        headers.iter().map(|(name, value)| name.len().saturating_add(value.len())).sum::<usize>();
    if headers.len() > 128 || request_header_bytes > 64 * 1024 {
        return Err("request headers exceed their limit".into());
    }
    let method = Method::from_bytes(method.as_bytes()).map_err(|error| error.to_string())?;
    if matches!(method, Method::CONNECT | Method::TRACE) || method.as_str() == "TRACK" {
        return Err("unsupported HTTP method".into());
    }
    let url = reqwest::Url::parse(raw_url).map_err(|error| error.to_string())?;
    if !matches!(url.scheme(), "http" | "https")
        || !url.username().is_empty()
        || url.password().is_some()
        || url.host_str().is_none()
    {
        return Err("unsupported or credentialed URL".into());
    }
    let host = url.host_str().ok_or("URL has no host")?.to_owned();
    let port = url.port_or_known_default().ok_or("URL has no port")?;
    let mut stream = egress.connector.connect().await?;
    let open = EgressOpenRequest {
        protocol: PROTOCOL_VERSION,
        execution_id: egress.execution_id.clone(),
        fence_generation: egress.fence_generation,
        request_id: format!("browser_http_{}", neurust::id::ascending()),
        destination: neurust::tool::NetworkDestination { host: host.clone(), port },
    };
    write_egress_open(&mut stream, &open).await?;
    let decision = read_egress_open_response(&mut stream, &open).await?;
    if decision.status != EgressOpenStatus::Connected {
        return Err(format!("egress denied for {host}:{port}"));
    }

    let transport: BoxFetchIo = if url.scheme() == "https" {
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

    let mut path = url.path().to_owned();
    if path.is_empty() {
        path.push('/');
    }
    if let Some(query) = url.query() {
        path.push('?');
        path.push_str(query);
    }
    let authority = match url.port() {
        Some(port) => format!("{host}:{port}"),
        None => host,
    };
    let mut request = Request::builder()
        .method(method)
        .uri(path)
        .body(Full::new(Bytes::copy_from_slice(body)))
        .map_err(|error| error.to_string())?;
    *request.headers_mut() = hyper::HeaderMap::new();
    request.headers_mut().insert(
        hyper::header::HOST,
        HeaderValue::from_str(&authority).map_err(|error| error.to_string())?,
    );
    request
        .headers_mut()
        .insert(hyper::header::ACCEPT_ENCODING, HeaderValue::from_static("identity"));
    request.headers_mut().insert(hyper::header::CONNECTION, HeaderValue::from_static("close"));
    let connection_tokens = headers
        .iter()
        .filter(|(name, _)| name.eq_ignore_ascii_case("connection"))
        .flat_map(|(_, value)| value.split(','))
        .map(|name| name.trim().to_ascii_lowercase())
        .collect::<std::collections::HashSet<_>>();
    for (name, value) in headers {
        let name = HeaderName::from_bytes(name.as_bytes()).map_err(|error| error.to_string())?;
        if matches!(
            name.as_str(),
            "host"
                | "connection"
                | "proxy-connection"
                | "proxy-authorization"
                | "proxy-authenticate"
                | "keep-alive"
                | "te"
                | "trailer"
                | "transfer-encoding"
                | "upgrade"
                | "content-length"
                | "accept-encoding"
        ) || connection_tokens.contains(name.as_str())
        {
            continue;
        }
        let value = HeaderValue::from_str(value).map_err(|error| error.to_string())?;
        request.headers_mut().append(name, value);
    }
    let response = sender
        .send_request(request)
        .await
        .map_err(|error| format!("HTTP request failed: {error}"))?;
    let status = response.status().as_u16();
    if response
        .headers()
        .get(hyper::header::CONTENT_ENCODING)
        .and_then(|value| value.to_str().ok())
        .is_some_and(|encoding| !encoding.eq_ignore_ascii_case("identity"))
    {
        return Err("server ignored the identity encoding request".into());
    }
    let response_connection_tokens = response
        .headers()
        .get_all(hyper::header::CONNECTION)
        .iter()
        .filter_map(|value| value.to_str().ok())
        .flat_map(|value| value.split(','))
        .map(|name| name.trim().to_ascii_lowercase())
        .collect::<std::collections::HashSet<_>>();
    let response_headers = response
        .headers()
        .iter()
        .filter_map(|(name, value)| {
            let name = name.as_str();
            if matches!(
                name,
                "connection"
                    | "keep-alive"
                    | "proxy-authenticate"
                    | "proxy-authorization"
                    | "te"
                    | "trailer"
                    | "transfer-encoding"
                    | "upgrade"
                    | "content-encoding"
                    | "content-length"
            ) || response_connection_tokens.contains(name)
            {
                return None;
            }
            value.to_str().ok().map(|value| (name.to_owned(), value.to_owned()))
        })
        .collect::<Vec<_>>();
    let content_type = response
        .headers()
        .get(hyper::header::CONTENT_TYPE)
        .and_then(|value| value.to_str().ok())
        .unwrap_or("")
        .to_owned();
    let mut response_body = response.into_body();
    let mut bytes = Vec::new();
    let mut over_limit = false;
    while let Some(frame) = response_body.frame().await {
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
        headers: response_headers,
        content_type,
        challenged: false,
        final_url: url.to_string(),
        retry_after: None,
        bytes,
        over_limit,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use futures_util::future::BoxFuture;

    struct UnusedBroker;

    impl crate::worker_runtime::WorkerBrokerConnector for UnusedBroker {
        fn connect<'a>(
            &'a self,
        ) -> BoxFuture<'a, Result<crate::worker_runtime::BoxedWorkerBrokerIo, String>> {
            Box::pin(async { Err("unexpected broker connection".into()) })
        }
    }

    fn egress() -> WorkerFetchEgress {
        WorkerFetchEgress {
            connector: Arc::new(UnusedBroker),
            execution_id: "exec_http_test".into(),
            fence_generation: 1,
        }
    }

    #[tokio::test]
    async fn browser_transport_rejects_non_http_schemes_before_broker_open() {
        let error = worker_http_request(
            &egress(),
            WorkerHttpRequest {
                url: "wss://example.com/socket",
                method: "GET",
                headers: &[],
                body: &[],
                timeout_ms: 1000,
                request_limit: 1024,
                response_limit: 1024,
            },
        )
        .await
        .unwrap_err();
        assert!(error.contains("unsupported or credentialed URL"));
    }

    #[tokio::test]
    async fn browser_transport_rejects_tunnel_methods_before_broker_open() {
        let error = worker_http_request(
            &egress(),
            WorkerHttpRequest {
                url: "https://example.com/",
                method: "CONNECT",
                headers: &[],
                body: &[],
                timeout_ms: 1000,
                request_limit: 1024,
                response_limit: 1024,
            },
        )
        .await
        .unwrap_err();
        assert!(error.contains("unsupported HTTP method"));
    }

    #[tokio::test]
    async fn browser_transport_bounds_request_bodies_before_broker_open() {
        let error = worker_http_request(
            &egress(),
            WorkerHttpRequest {
                url: "https://example.com/",
                method: "POST",
                headers: &[],
                body: b"too large",
                timeout_ms: 1000,
                request_limit: 4,
                response_limit: 1024,
            },
        )
        .await
        .unwrap_err();
        assert!(error.contains("request body exceeds 4 bytes"));
    }

    #[tokio::test]
    async fn browser_transport_sends_a_bounded_post_and_filters_connection_headers() {
        use neurust::tool::worker::{
            EgressOpenResponse, EgressOpenStatus, PROTOCOL_VERSION, read_egress_open,
            write_egress_open_response,
        };
        use tokio::io::{AsyncReadExt, AsyncWriteExt};

        struct HttpBroker {
            observed: Arc<std::sync::Mutex<Vec<u8>>>,
        }

        impl crate::worker_runtime::WorkerBrokerConnector for HttpBroker {
            fn connect<'a>(
                &'a self,
            ) -> BoxFuture<'a, Result<crate::worker_runtime::BoxedWorkerBrokerIo, String>>
            {
                let observed = Arc::clone(&self.observed);
                Box::pin(async move {
                    let (worker, mut broker) = tokio::io::duplex(64 * 1024);
                    tokio::spawn(async move {
                        let open = read_egress_open(&mut broker).await.expect("broker open");
                        assert_eq!(open.destination.host, "browser.example");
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
                        .expect("admit request stream");
                        let mut request = Vec::new();
                        let mut byte = [0; 1];
                        while !request.ends_with(b"\r\n\r\n") {
                            broker.read_exact(&mut byte).await.expect("request headers");
                            request.push(byte[0]);
                            assert!(request.len() < 16 * 1024);
                        }
                        let header_text = String::from_utf8_lossy(&request);
                        let content_length = header_text
                            .lines()
                            .find_map(|line| {
                                line.to_ascii_lowercase()
                                    .strip_prefix("content-length:")
                                    .and_then(|value| value.trim().parse::<usize>().ok())
                            })
                            .unwrap_or_default();
                        let body_start = request.len();
                        request.resize(body_start + content_length, 0);
                        broker.read_exact(&mut request[body_start..]).await.expect("request body");
                        *observed.lock().expect("observed request lock") = request;
                        broker
                            .write_all(
                                b"HTTP/1.1 201 Created\r\nContent-Length: 2\r\nX-Visible: yes\r\nConnection: x-hop\r\nX-Hop: secret\r\n\r\nok",
                            )
                            .await
                            .expect("response");
                    });
                    Ok(Box::new(worker) as crate::worker_runtime::BoxedWorkerBrokerIo)
                })
            }
        }

        let observed = Arc::new(std::sync::Mutex::new(Vec::new()));
        let egress = WorkerFetchEgress {
            connector: Arc::new(HttpBroker { observed: Arc::clone(&observed) }),
            execution_id: "exec_browser_test".into(),
            fence_generation: 3,
        };
        let response = worker_http_request(
            &egress,
            WorkerHttpRequest {
                url: "http://browser.example/submit",
                method: "POST",
                headers: &[
                    ("x-test".into(), "value".into()),
                    ("connection".into(), "x-ignored".into()),
                    ("x-ignored".into(), "secret".into()),
                ],
                body: b"hello",
                timeout_ms: 5000,
                request_limit: 1024,
                response_limit: 1024,
            },
        )
        .await
        .expect("brokered HTTP request");
        let observed_bytes = observed.lock().expect("request lock");
        let observed = String::from_utf8_lossy(&observed_bytes);
        assert!(observed.starts_with("POST /submit HTTP/1.1\r\n"));
        assert!(observed.to_ascii_lowercase().contains("x-test: value"));
        assert!(!observed.to_ascii_lowercase().contains("x-ignored"));
        assert!(observed.ends_with("hello"));
        assert_eq!(response.status, 201);
        assert_eq!(response.bytes, b"ok");
        assert!(response.headers.iter().any(|(name, value)| name == "x-visible" && value == "yes"));
        assert!(!response.headers.iter().any(|(name, _)| name == "x-hop"));
    }
}
