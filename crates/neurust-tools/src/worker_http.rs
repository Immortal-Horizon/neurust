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
    pub(crate) content_type: String,
    pub(crate) challenged: bool,
    pub(crate) final_url: String,
    pub(crate) retry_after: Option<String>,
    pub(crate) bytes: Vec<u8>,
    pub(crate) over_limit: bool,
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
