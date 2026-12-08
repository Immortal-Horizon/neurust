//! `webfetch`: fetch a URL and turn it into something a model can read.
//!
//! The conversion lives in [`html`]. What is here is the part that decides
//! whether there is anything to convert, which is where a fetch actually goes
//! wrong: a bot check, a binary file, a page far larger than a context window.

use super::{Tool, ToolContext, ToolOutput, object_schema};
use futures_util::future::BoxFuture;
use neurust::error::{Error, Result};
use serde_json::{Value, json};
use std::sync::Arc;

pub mod html;

/// Renders a document to markdown, resolving relative links against nothing.
///
/// Kept for callers that already have a DOM and no address. Prefer
/// [`render_for_model_at`] when the URL is known, unfollowable relative links
/// are the defect this tool had for its whole life.
#[must_use]
pub fn render_for_model(body: &str) -> (String, Option<String>) {
    render_for_model_at(body, None)
}

/// Renders a document to markdown, resolving relative links against `base`.
#[must_use]
pub fn render_for_model_at(body: &str, base: Option<&str>) -> (String, Option<String>) {
    (html::to_markdown(body, base), html::title_of(body))
}

/// Converts a document for the model, per the requested format.
///
/// `markdown` and `text` are separate renderers; a shared code path would
/// advertise an option that does not exist.
#[must_use]
pub fn render_document(body: &str, format: &str, base: Option<&str>) -> (String, Option<String>) {
    let title = html::title_of(body);
    match format {
        "html" => (body.to_string(), title),
        "text" => (html::to_text(body), title),
        // Anything unrecognised renders as markdown rather than as raw HTML,
        // because raw HTML in a tool result is unreadable to the thing reading.
        _ => (html::to_markdown(body, base), title),
    }
}

const MAX_RESPONSE_BYTES: usize = 5 * 1024 * 1024;
const DEFAULT_TIMEOUT_MS: u64 = 30_000;
const MAX_TEXT_BYTES: usize = 256 * 1024;

fn worker_output_prefix(rendered: &str) -> (String, bool) {
    let limit = MAX_TEXT_BYTES - 16 * 1024;
    let mut end = rendered.len().min(limit);
    while !rendered.is_char_boundary(end) {
        end -= 1;
    }
    (rendered[..end].to_string(), end < rendered.len())
}

/// Content types that cannot be read as text no matter what they claim.
///
/// The list is short on purpose. Rejecting `application/octet-stream` outright
/// breaks servers that serve perfectly good HTML under it, and a fetch that
/// fails on a readable page is worse than one that returns something odd.
fn is_binary(mime: &str) -> bool {
    let mime = mime.trim().to_ascii_lowercase();
    mime.starts_with("image/")
        || mime.starts_with("audio/")
        || mime.starts_with("video/")
        || mime.starts_with("font/")
        || matches!(
            mime.as_str(),
            "application/pdf"
                | "application/zip"
                | "application/gzip"
                | "application/x-tar"
                | "application/x-msdownload"
                | "application/msword"
                | "application/vnd.openxmlformats-officedocument"
        )
}

/// Content negotiation for the requested format.
///
/// Without this the server picks, and it picks HTML, so a caller asking for
/// text on a server that serves both gets HTML and is silently given markdown.
fn accept_header(format: &str) -> &'static str {
    match format {
        "text" => "text/plain;q=1.0, text/markdown;q=0.9, text/html;q=0.8, */*;q=0.1",
        "html" => {
            "text/html;q=1.0, application/xhtml+xml;q=0.9, text/plain;q=0.8, text/markdown;q=0.7, */*;q=0.1"
        }
        _ => {
            "text/markdown;q=1.0, text/x-markdown;q=0.9, text/plain;q=0.8, text/html;q=0.7, */*;q=0.1"
        }
    }
}

/// What to do with a response we just received.
///
/// A pure function so the decisions, which are the ones that turn a blocked
/// fetch into a wrong explanation, can be tested without a server.
#[derive(Debug, PartialEq, Eq)]
pub enum Verdict {
    /// Send it on to the converter.
    Accept,
    /// Refuse, with something the model can act on.
    Refuse(String),
}

/// Decides whether a response is readable.
#[must_use]
pub fn classify(status: u16, content_type: &str, cloudflare_challenge: bool) -> Verdict {
    if cloudflare_challenge {
        // Named rather than reported as "HTTP 403". A bot check and a missing
        // page are the same status code and completely different problems, and
        // the model cannot retry its way out of either one without knowing
        // which it hit.
        return Verdict::Refuse(
            "this page is behind a Cloudflare bot check, so the server would not serve it to \
             the assistant. It needs a browser, or a fetch that presents itself as one - which \
             this tool will not do on your behalf."
                .to_string(),
        );
    }
    if is_binary(content_type) {
        return Verdict::Refuse(format!(
            "{content_type} is not text. Read it with a tool that handles that format, or find a \
             page about it instead."
        ));
    }
    if !(200..300).contains(&status) {
        return Verdict::Refuse(format!("HTTP {status}"));
    }
    Verdict::Accept
}

#[derive(Clone, Default)]
pub struct WebFetchTool {
    timeout_ms: u64,
    /// The host's user agent, put on every request.
    user_agent: String,
    /// Present only in the isolated worker runtime. A configured proxy is
    /// mandatory for that client and system proxy environment variables are
    /// ignored.
    proxy: Option<String>,
    /// Present in workers whose only network path is a private stream to the
    /// daemon's destination-checking broker.
    worker_egress: Option<WorkerFetchEgress>,
}

#[derive(Clone)]
pub(crate) struct WorkerFetchEgress {
    pub(crate) connector: Arc<dyn crate::worker_runtime::WorkerBrokerConnector>,
    pub(crate) execution_id: String,
    pub(crate) fence_generation: u64,
}

impl WebFetchTool {
    /// The default wait when the model passes no `timeout`.
    #[must_use]
    pub fn new(timeout_ms: u64, user_agent: impl Into<String>) -> Self {
        WebFetchTool { timeout_ms, user_agent: user_agent.into(), proxy: None, worker_egress: None }
    }

    /// Build a worker-only fetcher whose requests must pass through a SOCKS
    /// proxy. This is not exposed through user configuration.
    #[must_use]
    pub fn with_worker_proxy(mut self, proxy: impl Into<String>) -> Self {
        self.proxy = Some(proxy.into());
        self
    }

    /// Build a worker fetcher that sends HTTP bytes over inherited broker
    /// streams and never opens a worker-local socket.
    #[must_use]
    pub fn with_worker_egress(
        mut self,
        connector: Arc<dyn crate::worker_runtime::WorkerBrokerConnector>,
        execution_id: impl Into<String>,
        fence_generation: u64,
    ) -> Self {
        self.worker_egress = Some(WorkerFetchEgress {
            connector,
            execution_id: execution_id.into(),
            fence_generation,
        });
        self
    }

    /// The wait this tool was built with.
    ///
    /// Public so that a configuration can be checked against what the tool
    /// actually holds: a setting that parses and is then discarded is a
    /// setting that looks like it works.
    #[must_use]
    pub fn timeout_ms(&self) -> u64 {
        self.timeout_ms
    }

    fn default_timeout_ms(&self) -> u64 {
        if self.timeout_ms == 0 {
            DEFAULT_TIMEOUT_MS
        } else {
            self.timeout_ms.clamp(1_000, 120_000)
        }
    }
}

impl Tool for WebFetchTool {
    fn name(&self) -> &'static str {
        "webfetch"
    }

    fn network_access(&self, _ctx: &ToolContext, input: &Value) -> neurust::tool::NetworkAccess {
        declared_destination(input)
    }

    fn worker_spec(&self) -> Option<neurust::tool::worker::WorkerSpec> {
        Some(crate::worker::spec(
            crate::worker::WEBFETCH,
            serde_json::json!({
                "default_timeout_ms": self.default_timeout_ms(),
                "user_agent": self.user_agent,
            }),
            neurust::tool::worker::WorkspaceAccess::None,
            256 * 1024 * 1024,
            1,
            256 * 1024,
            self.default_timeout_ms(),
            120_000,
        ))
    }

    fn description(&self) -> &'static str {
        "Fetch an HTTP(S) URL and return it as markdown, plain text or HTML."
    }

    fn guidance(&self) -> &'static str {
        "Fetch a public web page and return readable content, links included. Use it for docs \
         and references. For finding pages, use `websearch` first - a URL is only useful once \
         you know it."
    }

    fn schema(&self) -> Value {
        object_schema(
            json!({
                "url": {"type": "string", "description": "http(s) URL to fetch."},
                "format": {"type": "string", "enum": ["markdown", "text", "html"], "default": "markdown"},
                "timeout": {"type": "integer", "minimum": 1000, "maximum": 120000, "default": 30000}
            }),
            &["url"],
        )
    }

    fn permission_resources(&self, _ctx: &ToolContext, input: &Value) -> Vec<String> {
        input
            .get("url")
            .and_then(Value::as_str)
            .map(|url| vec![url.to_string()])
            .unwrap_or_default()
    }

    fn execute<'a>(
        &'a self,
        ctx: &'a ToolContext,
        input: Value,
    ) -> BoxFuture<'a, Result<ToolOutput>> {
        Box::pin(async move {
            let url = super::required_param("webfetch", &input, "url")?;
            if !url.starts_with("http://") && !url.starts_with("https://") {
                return Err(Error::tool("webfetch", format!("unsupported URL: {url}")));
            }
            let format =
                input.get("format").and_then(Value::as_str).unwrap_or("markdown").to_string();
            let timeout_ms = match input.get("timeout").and_then(Value::as_u64) {
                Some(requested) => requested.clamp(1_000, 120_000),
                None => self.default_timeout_ms(),
            };

            let client = match &self.proxy {
                Some(proxy) => reqwest::Client::builder()
                    .no_proxy()
                    .proxy(
                        reqwest::Proxy::all(proxy)
                            .map_err(|error| Error::tool("webfetch", error.to_string()))?,
                    )
                    .build()
                    .map_err(|error| Error::tool("webfetch", error.to_string()))?,
                None => reqwest::Client::new(),
            };
            let (status, content_type, challenged, base, bytes, over_limit) =
                if let Some(egress) = &self.worker_egress {
                    worker_http_get(
                        egress,
                        &url,
                        timeout_ms,
                        &self.user_agent,
                        accept_header(&format),
                        MAX_RESPONSE_BYTES,
                        true,
                    )
                    .await
                    .map_err(|err| Error::tool("webfetch", format!("{url}: {err}")))?
                    .into_tuple()
                } else {
                    let response = send(&client, &url, &format, timeout_ms, &self.user_agent)
                        .await
                        .map_err(|err| Error::tool("webfetch", format!("{url}: {err}")))?;
                    let status = response.status().as_u16();
                    let content_type = response
                        .headers()
                        .get("content-type")
                        .and_then(|value| value.to_str().ok())
                        .unwrap_or("")
                        .to_string();
                    let challenged = response
                        .headers()
                        .get("cf-mitigated")
                        .and_then(|value| value.to_str().ok())
                        .is_some_and(|value| value.eq_ignore_ascii_case("challenge"));
                    let base = response.url().to_string();
                    let (bytes, over_limit) = read_capped(response, MAX_RESPONSE_BYTES)
                        .await
                        .map_err(|err| Error::tool("webfetch", format!("{url}: {err}")))?;
                    (status, content_type, challenged, base, bytes, over_limit)
                };
            if let Verdict::Refuse(reason) = classify(status, &content_type, challenged) {
                return Err(Error::tool("webfetch", format!("{url}: {reason}")));
            }

            let body = String::from_utf8_lossy(&bytes).to_string();
            let (rendered, title) = render_document(&body, &format, Some(&base));
            // A sandbox worker cannot publish a host spill path: its private
            // scratch tree disappears with the process. Keep the interactive
            // spill behavior, but return an honest bounded prefix to the host.
            let worker_mode = self.proxy.is_some() || self.worker_egress.is_some();
            let (body_text, spilled_path, spilled_metadata, spill_note) = if worker_mode {
                let (prefix, truncated) = worker_output_prefix(&rendered);
                (
                    prefix,
                    truncated,
                    None,
                    truncated.then(|| {
                        format!(
                            "\n\n[Worker output truncated at {} bytes.]",
                            MAX_TEXT_BYTES - 16 * 1024
                        )
                    }),
                )
            } else {
                let spilled = neurust::spill::bounded(
                    &neurust::spill::root(&ctx.identity),
                    &rendered,
                    MAX_TEXT_BYTES,
                    &ctx.session_id,
                    &ctx.call_id,
                );
                (spilled.text.clone(), spilled.path.is_some(), spilled.metadata(), spilled.note())
            };
            let mut text = match &title {
                Some(title) => format!("# {title}\n\n{body_text}"),
                None => body_text,
            };
            if let Some(note) = spill_note {
                text.push_str(&note);
            }
            let mut metadata = json!({
                "url": url,
                "finalUrl": base,
                "contentType": content_type,
                "format": format,
                "bytes": bytes.len(),
                "overLimit": over_limit,
                "truncated": spilled_path,
                "title": title,
            });
            if let (Value::Object(map), Some(spilled)) =
                (&mut metadata, spilled_metadata.and_then(|value| value.as_object().cloned()))
            {
                for (key, value) in spilled {
                    map.insert(key, value);
                }
            }
            Ok(ToolOutput { text, attachments: Vec::new(), metadata })
        })
    }
}

async fn send(
    client: &reqwest::Client,
    url: &str,
    format: &str,
    timeout_ms: u64,
    user_agent: &str,
) -> std::result::Result<reqwest::Response, String> {
    client
        .get(url)
        .timeout(std::time::Duration::from_millis(timeout_ms))
        .header("user-agent", user_agent)
        .header("accept", accept_header(format))
        // A page in the wrong language is a page the model cannot use, and the
        // server has no way to guess.
        .header("accept-language", "en-US,en;q=0.9")
        .send()
        .await
        .map_err(|err| err.to_string())
}

/// Reads at most `limit` bytes, saying whether there was more.
///
/// The previous version called `response.bytes()`, which reads the entire body
/// into memory and *then* checked its length, so the limit rejected a large
/// page only after the whole of it had been downloaded. A page could take the
/// process out before the check that exists to stop that.
async fn read_capped(
    response: reqwest::Response,
    limit: usize,
) -> std::result::Result<(Vec<u8>, bool), String> {
    let mut out: Vec<u8> = Vec::new();
    let mut stream = response;
    loop {
        match stream.chunk().await {
            Ok(Some(chunk)) => {
                if out.len() + chunk.len() > limit {
                    out.extend_from_slice(&chunk[..limit.saturating_sub(out.len())]);
                    return Ok((out, true));
                }
                out.extend_from_slice(&chunk);
            }
            Ok(None) => return Ok((out, false)),
            Err(err) => return Err(err.to_string()),
        }
    }
}

#[cfg(any(unix, windows))]
trait FetchIo: tokio::io::AsyncRead + tokio::io::AsyncWrite + Unpin + Send {}
#[cfg(any(unix, windows))]
impl<T> FetchIo for T where T: tokio::io::AsyncRead + tokio::io::AsyncWrite + Unpin + Send {}

#[cfg(any(unix, windows))]
type BoxFetchIo = Box<dyn FetchIo>;

#[cfg(any(unix, windows))]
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
    fn into_tuple(self) -> (u16, String, bool, String, Vec<u8>, bool) {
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
        brokered_fetch_inner(egress, raw_url, user_agent, accept, response_limit, follow_redirects),
    )
    .await
    .map_err(|_| "request timed out".to_owned())??;
    Ok(result)
}

#[cfg(any(unix, windows))]
async fn brokered_fetch_inner(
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

fn declared_destination(input: &Value) -> neurust::tool::NetworkAccess {
    let Some(raw_url) = input.get("url").and_then(Value::as_str) else {
        return neurust::tool::NetworkAccess::Unrestricted;
    };
    let Ok(url) = reqwest::Url::parse(raw_url) else {
        return neurust::tool::NetworkAccess::Unrestricted;
    };
    if !matches!(url.scheme(), "http" | "https")
        || !url.username().is_empty()
        || url.password().is_some()
    {
        return neurust::tool::NetworkAccess::Unrestricted;
    }
    let (Some(host), Some(port)) = (url.host_str(), url.port_or_known_default()) else {
        return neurust::tool::NetworkAccess::Unrestricted;
    };
    neurust::tool::NetworkAccess::Destinations(vec![neurust::tool::NetworkDestination {
        host: host.to_owned(),
        port,
    }])
}

#[cfg(test)]
mod tests {
    use super::*;

    #[cfg(any(unix, windows))]
    #[tokio::test]
    async fn worker_fetch_uses_one_fenced_broker_stream_per_redirect() {
        use futures_util::future::BoxFuture;
        use neurust::tool::worker::{
            EgressOpenResponse, EgressOpenStatus, PROTOCOL_VERSION, read_egress_open,
            write_egress_open_response,
        };
        use std::sync::Mutex;
        use tokio::io::{AsyncReadExt, AsyncWriteExt};

        struct FakeBroker {
            destinations: Arc<Mutex<Vec<neurust::tool::NetworkDestination>>>,
        }

        impl crate::worker_runtime::WorkerBrokerConnector for FakeBroker {
            fn connect<'a>(
                &'a self,
            ) -> BoxFuture<
                'a,
                std::result::Result<crate::worker_runtime::BoxedWorkerBrokerIo, String>,
            > {
                let destinations = Arc::clone(&self.destinations);
                Box::pin(async move {
                    let (worker, mut broker) = tokio::io::duplex(64 * 1024);
                    tokio::spawn(async move {
                        let open = read_egress_open(&mut broker).await.expect("valid open");
                        destinations
                            .lock()
                            .expect("destination lock")
                            .push(open.destination.clone());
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
                        .expect("admit broker stream");
                        let mut request = Vec::new();
                        let mut byte = [0; 1];
                        while !request.ends_with(b"\r\n\r\n") {
                            broker.read_exact(&mut byte).await.expect("HTTP request bytes");
                            request.push(byte[0]);
                            assert!(request.len() < 16 * 1024, "HTTP headers are bounded");
                        }
                        let response = if open.destination.host == "start.example" {
                            b"HTTP/1.1 302 Found\r\nLocation: http://final.example/page\r\nContent-Length: 0\r\nConnection: close\r\n\r\n".as_slice()
                        } else {
                            b"HTTP/1.1 200 OK\r\nContent-Type: text/plain\r\nContent-Length: 5\r\nConnection: close\r\n\r\nhello".as_slice()
                        };
                        broker.write_all(response).await.expect("HTTP response bytes");
                    });
                    Ok(Box::new(worker) as crate::worker_runtime::BoxedWorkerBrokerIo)
                })
            }
        }

        let destinations = Arc::new(Mutex::new(Vec::new()));
        let egress = WorkerFetchEgress {
            connector: Arc::new(FakeBroker { destinations: Arc::clone(&destinations) }),
            execution_id: "exec_test".into(),
            fence_generation: 7,
        };
        let fetched = worker_http_get(
            &egress,
            "http://start.example/first",
            5_000,
            "test-agent/1",
            "text/plain",
            MAX_RESPONSE_BYTES,
            true,
        )
        .await
        .expect("brokered HTTP fetch");

        assert_eq!(fetched.status, 200);
        assert_eq!(fetched.content_type, "text/plain");
        assert_eq!(fetched.final_url, "http://final.example/page");
        assert_eq!(fetched.bytes, b"hello");
        assert!(!fetched.over_limit);
        assert_eq!(
            *destinations.lock().expect("destination lock"),
            vec![
                neurust::tool::NetworkDestination { host: "start.example".into(), port: 80 },
                neurust::tool::NetworkDestination { host: "final.example".into(), port: 80 },
            ]
        );
    }

    /// The defect that started this: two advertised formats, one behaviour.
    #[test]
    fn every_advertised_format_does_something_different() {
        let html = "<h1>T</h1><p>See <a href=\"/x\">this</a>.</p>";
        let markdown = render_document(html, "markdown", None).0;
        let text = render_document(html, "text", None).0;
        let raw = render_document(html, "html", None).0;
        assert_ne!(markdown, text);
        assert_ne!(markdown, raw);
        assert_eq!(raw, html);
    }

    #[test]
    fn worker_spec_contains_only_bounded_nonsecret_settings() {
        let tool = WebFetchTool::new(0, "test-agent/1");

        assert_eq!(
            tool.worker_spec(),
            Some(neurust::tool::worker::WorkerSpec::new(
                crate::worker::WEBFETCH,
                serde_json::json!({
                    "default_timeout_ms": DEFAULT_TIMEOUT_MS,
                    "user_agent": "test-agent/1",
                }),
                neurust::tool::worker::WorkspaceAccess::None,
                neurust::tool::worker::DefaultResourceLimits {
                    memory_bytes: 256 * 1024 * 1024,
                    process_count: 1,
                    output_bytes: 256 * 1024,
                },
                DEFAULT_TIMEOUT_MS,
                120_000,
            ))
        );
    }

    #[test]
    fn worker_output_prefix_is_bounded_and_keeps_utf8_whole() {
        let (prefix, truncated) = worker_output_prefix(&"🦀".repeat(MAX_TEXT_BYTES));
        assert!(truncated);
        assert!(prefix.len() <= MAX_TEXT_BYTES - 16 * 1024);
        assert!(prefix.is_char_boundary(prefix.len()));
        assert_eq!(worker_output_prefix("short"), ("short".into(), false));
    }

    #[test]
    fn network_access_declares_the_parsed_http_destination() {
        assert_eq!(
            declared_destination(&json!({ "url": "https://Docs.Example.com/path" })),
            neurust::tool::NetworkAccess::Destinations(vec![neurust::tool::NetworkDestination {
                host: "docs.example.com".into(),
                port: 443,
            }])
        );
        assert_eq!(
            declared_destination(&json!({ "url": "http://127.0.0.1/status" })),
            neurust::tool::NetworkAccess::Destinations(vec![neurust::tool::NetworkDestination {
                host: "127.0.0.1".into(),
                port: 80
            }])
        );
    }

    #[test]
    fn invalid_or_credentialed_urls_do_not_claim_bounded_egress() {
        for url in ["file:///etc/passwd", "https://user:secret@example.com/", "not a URL"] {
            assert_eq!(
                declared_destination(&json!({ "url": url })),
                neurust::tool::NetworkAccess::Unrestricted,
                "{url}"
            );
        }
    }

    #[test]
    fn markdown_keeps_links_and_resolves_them() {
        let (out, title) = render_document(
            "<title>Docs</title><p>See <a href=\"/x\">this</a>.</p>",
            "markdown",
            Some("https://example.com/base/"),
        );
        assert!(out.contains("[this](https://example.com/x)"), "{out}");
        assert_eq!(title.as_deref(), Some("Docs"));
    }

    #[test]
    fn a_readable_page_is_accepted() {
        assert_eq!(classify(200, "text/html; charset=utf-8", false), Verdict::Accept);
    }

    /// A bot check and a missing page share a status code and are different
    /// problems. Reporting the status alone sends the model off to retry a
    /// fetch that cannot succeed.
    #[test]
    fn a_bot_check_is_named_rather_than_reported_as_403() {
        let Verdict::Refuse(reason) = classify(403, "text/html", true) else {
            panic!("a bot check was not refused");
        };
        assert!(reason.contains("Cloudflare"), "{reason}");
        assert!(!reason.contains("HTTP 403"), "the raw status is what it fell back to: {reason}");
    }

    #[test]
    fn an_ordinary_403_is_reported_as_one() {
        let Verdict::Refuse(reason) = classify(403, "text/html", false) else {
            panic!("a 403 was accepted");
        };
        assert_eq!(reason, "HTTP 403");
    }

    /// Handing back lossy-decoded binary is a page of replacement characters
    /// that reads like content.
    #[test]
    fn binary_is_refused_and_named() {
        for mime in ["image/png", "application/pdf", "application/zip", "video/mp4"] {
            let Verdict::Refuse(reason) = classify(200, mime, false) else {
                panic!("{mime} was accepted");
            };
            assert!(reason.contains(mime), "the reason does not name the type: {reason}");
        }
    }

    /// Servers label good HTML as this, and refusing it breaks real fetches.
    #[test]
    fn octet_stream_and_missing_types_are_still_tried() {
        for mime in ["application/octet-stream", "text/html", ""] {
            assert_eq!(classify(200, mime, false), Verdict::Accept, "{mime} was refused");
        }
    }

    #[test]
    fn server_errors_are_reported_with_their_status() {
        for status in [404, 429, 500, 503] {
            let Verdict::Refuse(reason) = classify(status, "text/html", false) else {
                panic!("{status} was accepted");
            };
            assert_eq!(reason, format!("HTTP {status}"));
        }
    }

    /// Asking for a format has to reach the server, or it picks and picks HTML.
    #[test]
    fn the_requested_format_is_negotiated() {
        assert!(accept_header("markdown").starts_with("text/markdown"));
        assert!(accept_header("text").starts_with("text/plain"));
        assert!(accept_header("html").starts_with("text/html"));
        assert!(!accept_header("markdown").contains("*/*;q=1"), "the preference is meaningless");
    }
}
