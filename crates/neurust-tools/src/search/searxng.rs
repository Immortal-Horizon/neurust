//! The SearXNG provider.
//!
//! Self-hosted, keyless, and the reason this exists. See [`super`] for why the
//! machinery around it is thinner than the reference's.
//!
//! ## The envelope, taken from the source rather than guessed
//!
//! `searx/webutils.py::get_json_response` builds:
//!
//! ```text
//! { query, results[], answers[], corrections[], infoboxes[], suggestions[],
//!   unresponsive_engines: [[engine, message], ...] }
//! ```
//!
//! Two things in there are worth stating plainly, because both would have been
//! got wrong by assumption:
//!
//! **`unresponsive_engines` is a list of pairs, not objects.** It is
//! `sorted((engine, message))` tuples, so `[..., ["google", "timeout"]]`. A
//! parser written for `{"name": ..., "error": ...}` finds nothing and reports a
//! complete search.
//!
//! **Result snippets contain markup.** `highlight_content` wraps matched terms
//! in `<span class="highlight">`. The snippet is HTML, not text, and handing it
//! to the model raw puts tags in its context.

use std::collections::HashMap;
use std::fmt::Write;
use std::time::Duration;

use futures_util::future::BoxFuture;
use serde_json::Value;

use super::{Failure, Hit, Provider, Query, Results};
use neurust_core::config::SearchProviderConfig;

/// Seconds allowed before a query is abandoned. Generous by default: a
/// meta-search fans out to several engines and is legitimately slow, and a
/// timeout that fires at two seconds would discard answers that were on their
/// way.
pub const DEFAULT_TIMEOUT: Duration = Duration::from_secs(20);

/// Cap on how much of an answer is parsed, so a huge response cannot be used
/// to exhaust memory before anything is checked.
const MAX_RESPONSE_BYTES: usize = 8 * 1024 * 1024;

/// The base URL, or why there is nowhere to search.
///
/// # Errors
///
/// Returns [`crate::search::Failure`] if there is nowhere to search.
fn endpoint(config: &SearchProviderConfig) -> Result<String, Failure> {
    let raw = config.url.as_deref().map(str::trim).filter(|url| !url.is_empty());
    let Some(url) = raw else { return Err(Failure::NotConfigured) };
    if !url.starts_with("http://") && !url.starts_with("https://") {
        return Err(Failure::Malformed(format!("`{url}` is not an http(s) URL")));
    }
    // SearXNG serves the search on `/search`, and instances are commonly
    // behind a path prefix, so keep whatever path was given and join onto
    // it rather than assuming the root.
    Ok(url.trim_end_matches('/').to_string())
}

pub struct Searxng {
    /// The `websearch.providers` key this instance was configured under.
    id: String,
    config: SearchProviderConfig,
    /// The host's user agent, put on every request.
    user_agent: String,
    /// Set only by the isolated worker runtime. It replaces all environment
    /// proxy discovery with the daemon's per-call broker endpoint.
    proxy: Option<String>,
    worker_egress: Option<crate::worker_http::WorkerFetchEgress>,
}

impl Searxng {
    pub fn new(
        id: impl Into<String>,
        config: SearchProviderConfig,
        user_agent: impl Into<String>,
    ) -> Self {
        Searxng {
            id: id.into(),
            config,
            user_agent: user_agent.into(),
            proxy: None,
            worker_egress: None,
        }
    }

    fn with_worker_proxy(mut self, proxy: String) -> Self {
        self.proxy = Some(proxy);
        self
    }

    fn with_worker_egress(mut self, egress: crate::worker_http::WorkerFetchEgress) -> Self {
        self.worker_egress = Some(egress);
        self
    }
}

impl Provider for Searxng {
    fn id(&self) -> &str {
        &self.id
    }

    fn name(&self) -> &'static str {
        "SearXNG"
    }

    fn reaches_the_internet(&self) -> bool {
        let Some(endpoint) = self.config.url.as_deref() else { return false };
        let Ok(url) = reqwest::Url::parse(endpoint) else { return true };
        let Some(host) = url.host_str() else { return true };
        host.trim_start_matches('[')
            .trim_end_matches(']')
            .parse::<std::net::IpAddr>()
            .map(is_public_ip)
            .unwrap_or(true)
    }

    fn search<'a>(&'a self, query: &'a Query) -> BoxFuture<'a, Result<Results, Failure>> {
        Box::pin(async move {
            run(
                &self.config,
                query,
                &self.user_agent,
                self.proxy.as_deref(),
                self.worker_egress.as_ref(),
            )
            .await
        })
    }
}

fn is_public_ip(address: std::net::IpAddr) -> bool {
    match address {
        std::net::IpAddr::V4(address) => {
            !(address.is_private()
                || address.is_loopback()
                || address.is_link_local()
                || address.is_unspecified()
                || address.is_multicast())
        }
        std::net::IpAddr::V6(address) => {
            if address.is_loopback()
                || address.is_unique_local()
                || address.is_unicast_link_local()
                || address.is_unspecified()
                || address.is_multicast()
            {
                return false;
            }
            if let Some(mapped) = address.to_ipv4() {
                return is_public_ip(std::net::IpAddr::V4(mapped));
            }
            true
        }
    }
}

/// What a response's status means.
///
/// Pure, because this is the decision that must never be guessed at runtime,
/// a 403 here is a server misconfiguration with a one-line fix, and the whole
/// point is that it is reported as one.
/// Reads a `Retry-After` header off a response.
fn retry_after(headers: &reqwest::header::HeaderMap) -> Option<Duration> {
    headers.get("retry-after").and_then(|value| value.to_str().ok()).and_then(super::retry_after)
}

/// Decides whether a response from the search instance is a failure, and which kind.
///
/// # Errors
///
/// Returns [`crate::search::Failure`] if the response says the
/// instance cannot answer, naming why.
pub fn classify(status: u16, headers: &reqwest::header::HeaderMap) -> Result<(), Failure> {
    match status {
        200..=299 => Ok(()),
        // Asked for JSON and refused: SearXNG omits `json` from `search.formats`
        // and answers 403. Judge the status, not the body, which is SearXNG's own
        // HTML error page and cannot tell the two failures apart.
        403 => Err(Failure::JsonFormatRefused),
        // The instance's own bot-detection limiter.
        429 => Err(Failure::RateLimited { retry_after: retry_after(headers) }),
        other => Err(Failure::Status(other)),
    }
}

/// Reads the JSON envelope. Tolerant on purpose.
///
/// A field that is missing is a field this version of SearXNG did not send, and
/// refusing the whole search over it would make an engine upgrade look like an
/// outage.
///
/// # Errors
///
/// Returns [`crate::search::Failure`] if the body is not the JSON
/// envelope the results are read from.
pub fn parse(body: &str, max_results: usize) -> Result<Results, Failure> {
    let json: Value =
        serde_json::from_str(body).map_err(|err| Failure::Malformed(err.to_string()))?;
    let Some(list) = json.get("results").and_then(Value::as_array) else {
        return Err(Failure::Malformed(
            "no `results` array; this does not look like a SearXNG response".to_string(),
        ));
    };

    let mut hits = Vec::with_capacity(list.len().min(max_results));
    for entry in list.iter().take(max_results) {
        let Some(url) = entry.get("url").and_then(Value::as_str) else { continue };
        if url.trim().is_empty() {
            continue;
        }
        hits.push(Hit {
            url: url.to_string(),
            title: text(entry.get("title")),
            content: text(entry.get("content")).map(|content| strip_markup(&content)),
            published: text(entry.get("publishedDate")),
            engines: strings(entry.get("engines")),
        });
    }

    Ok(Results { provider: String::new(), hits, failed_engines: failed_engines(&json) })
}

/// The engines that did not answer.
///
/// Reads the pair form SearXNG actually emits, and tolerates the object form so
/// a future change to one shape does not silently turn every partial search
/// into a reported-complete one. See the module note: getting this wrong fails
/// in the direction of *over*-reporting, which is the direction that matters.
fn failed_engines(json: &Value) -> Vec<String> {
    let Some(list) = json.get("unresponsive_engines").and_then(Value::as_array) else {
        return Vec::new();
    };
    let mut out = Vec::new();
    for entry in list {
        let name = match entry {
            // `["google", "timeout"]`
            Value::Array(pair) => pair.first().and_then(Value::as_str),
            // `{"name": "google", "error": "timeout"}`
            Value::Object(map) => {
                map.get("name").or_else(|| map.get("engine")).and_then(Value::as_str)
            }
            _ => None,
        };
        if let Some(name) = name.map(str::trim).filter(|name| !name.is_empty()) {
            out.push(name.to_string());
        }
    }
    out.sort();
    out.dedup();
    out
}

/// Removes the `<span class="highlight">` markers SearXNG wraps matched terms
/// in, without pulling in a parser for the handful of tags involved.
fn strip_markup(text: &str) -> String {
    if !text.contains('<') {
        return text.trim().to_string();
    }
    crate::tool::webfetch::html::to_text(text).trim().to_string()
}

fn text(value: Option<&Value>) -> Option<String> {
    value
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|value| !value.is_empty())
        .map(str::to_string)
}

fn strings(value: Option<&Value>) -> Vec<String> {
    value
        .and_then(Value::as_array)
        .map(|list| list.iter().filter_map(Value::as_str).map(str::to_string).collect())
        .unwrap_or_default()
}

/// Assembles the query string.
///
/// Built by hand rather than with `reqwest`'s builder so the parameter set is
/// visible in one place and a test can assert on it exactly.
fn url_with_query(endpoint: &str, config: &SearchProviderConfig, query: &Query) -> String {
    let mut url = format!("{}/search?q={}", endpoint, encode(&query.text));
    url.push_str("&format=json");
    if !config.categories.trim().is_empty() {
        url.push_str("&categories=");
        url.push_str(&encode(config.categories.trim()));
    }
    if !config.language.trim().is_empty() {
        url.push_str("&language=");
        url.push_str(&encode(config.language.trim()));
    }
    write!(url, "&safesearch={}", config.safesearch.min(2)).ok();
    url
}

/// Percent-encodes a query parameter value.
///
/// `url::form_urlencoded` would do this, but the rule is two lines and the
/// project does not take a dependency to avoid two lines.
fn encode(value: &str) -> String {
    let mut out = String::with_capacity(value.len());
    for byte in value.bytes() {
        match byte {
            b'A'..=b'Z' | b'a'..=b'z' | b'0'..=b'9' | b'-' | b'_' | b'.' | b'~' => {
                out.push(byte as char)
            }
            b' ' => out.push_str("%20"),
            other => {
                write!(out, "%{other:02X}").ok();
            }
        }
    }
    out
}

async fn run(
    config: &SearchProviderConfig,
    query: &Query,
    user_agent: &str,
    proxy: Option<&str>,
    worker_egress: Option<&crate::worker_http::WorkerFetchEgress>,
) -> Result<Results, Failure> {
    let endpoint = endpoint(config)?;
    let url = url_with_query(&endpoint, config, query);

    let (status, response_headers, bytes) = if let Some(egress) = worker_egress {
        let response = crate::worker_http::worker_http_get(
            egress,
            &url,
            DEFAULT_TIMEOUT.as_millis() as u64,
            user_agent,
            "application/json",
            MAX_RESPONSE_BYTES,
        )
        .await
        .map_err(|error| {
            if error == "request timed out" {
                Failure::TimedOut
            } else {
                Failure::Unreachable(error)
            }
        })?;
        let mut headers = reqwest::header::HeaderMap::new();
        if let Some(value) = response.retry_after
            && let Ok(value) = reqwest::header::HeaderValue::from_str(&value)
        {
            headers.insert(reqwest::header::RETRY_AFTER, value);
        }
        (response.status, headers, response.bytes)
    } else {
        let mut client = reqwest::Client::builder().redirect(reqwest::redirect::Policy::none());
        if let Some(proxy) = proxy {
            let proxy = reqwest::Proxy::all(proxy)
                .map_err(|_| Failure::Malformed("worker proxy URL is invalid".to_owned()))?;
            client = client.no_proxy().proxy(proxy);
        }
        let response = client
            .build()
            .map_err(classify_transport)?
            .get(&url)
            .timeout(DEFAULT_TIMEOUT)
            .header("user-agent", user_agent)
            .header("accept", "application/json")
            .send()
            .await
            .map_err(classify_transport)?;
        let status = response.status().as_u16();
        let response_headers = response.headers().clone();
        // Read the body before classifying: a proxy in front of a misconfigured
        // instance answers 200 with an HTML error page, and that is a different
        // problem from a 403.
        let bytes = bounded(response).await.map_err(classify_transport)?;
        (status, response_headers, bytes)
    };
    let body = String::from_utf8_lossy(&bytes);

    classify(status, &response_headers)?;
    // A 2xx that is not JSON is a proxy's error page or a redirect to a login.
    // Parsing it would report "no results" for a server that never searched.
    if body.trim_start().starts_with('<') {
        return Err(Failure::NotJson(body.chars().take(200).collect()));
    }
    parse(&body, query.max_results)
}

/// Transport failures, which arrive as one error type and mean several things.
fn classify_transport(err: reqwest::Error) -> Failure {
    if err.is_timeout() {
        return Failure::TimedOut;
    }
    Failure::Unreachable(err.to_string())
}

async fn bounded(mut response: reqwest::Response) -> Result<Vec<u8>, reqwest::Error> {
    let mut out: Vec<u8> = Vec::new();
    loop {
        match response.chunk().await? {
            Some(chunk) => {
                if out.len() + chunk.len() > MAX_RESPONSE_BYTES {
                    out.extend_from_slice(&chunk[..MAX_RESPONSE_BYTES.saturating_sub(out.len())]);
                    return Ok(out);
                }
                out.extend_from_slice(&chunk);
            }
            None => return Ok(out),
        }
    }
}

/// Builds the registry this config asks for.
///
/// Separate from the provider so the wiring, which ids exist, which is
/// selected, whether the tool is offered at all, is testable without a
/// network.
#[must_use]
pub fn build(
    selection: Option<super::Selection>,
    configs: &HashMap<String, SearchProviderConfig>,
    user_agent: &str,
) -> super::Registry {
    build_with_worker_proxy(selection, configs, user_agent, None)
}

pub fn build_with_worker_proxy(
    selection: Option<super::Selection>,
    configs: &HashMap<String, SearchProviderConfig>,
    user_agent: &str,
    proxy: Option<String>,
) -> super::Registry {
    build_with_transports(selection, configs, user_agent, proxy, None)
}

pub(crate) fn build_with_worker_egress(
    selection: Option<super::Selection>,
    configs: &HashMap<String, SearchProviderConfig>,
    user_agent: &str,
    egress: crate::worker_http::WorkerFetchEgress,
) -> super::Registry {
    build_with_transports(selection, configs, user_agent, None, Some(egress))
}

fn build_with_transports(
    selection: Option<super::Selection>,
    configs: &HashMap<String, SearchProviderConfig>,
    user_agent: &str,
    proxy: Option<String>,
    egress: Option<crate::worker_http::WorkerFetchEgress>,
) -> super::Registry {
    let mut registry = super::Registry::new();
    let mut ceiling = 0usize;
    // Sorted, so the registry's failover order is the order the user wrote in
    // the file rather than `HashMap` order. `registry.add` replaces by id, so
    // an unsorted walk meant one instance silently won a race, differently on
    // every process, for a decision the user never made.
    let mut configs: Vec<(&String, &SearchProviderConfig)> = configs
        .iter()
        .filter(|(_, config)| config.url.as_deref().is_some_and(|url| !url.trim().is_empty()))
        .collect();
    configs.sort_by_key(|(id, _)| *id);
    for (id, config) in configs {
        ceiling = ceiling.max(config.max_results.max(1));
        let provider = Searxng::new(id.clone(), config.clone(), user_agent);
        let provider = match &proxy {
            Some(proxy) => provider.with_worker_proxy(proxy.clone()),
            None => provider,
        };
        let provider = match &egress {
            Some(egress) => provider.with_worker_egress(egress.clone()),
            None => provider,
        };
        registry.add(std::sync::Arc::new(provider));
    }
    if let Some(selection) = selection {
        registry.set_selection(selection);
    }
    registry.set_max_results(ceiling);
    registry
}

#[cfg(test)]
mod tests {
    use super::*;

    #[tokio::test]
    async fn worker_search_uses_the_scoped_broker_stream_without_redirecting() {
        use futures_util::future::BoxFuture;
        use neurust_core::tool::worker::{
            EgressOpenResponse, EgressOpenStatus, PROTOCOL_VERSION, read_egress_open,
            write_egress_open_response,
        };
        use std::sync::{Arc, Mutex};
        use tokio::io::{AsyncReadExt, AsyncWriteExt};

        struct FakeBroker {
            opened: Arc<Mutex<Vec<neurust_core::tool::NetworkDestination>>>,
        }

        impl crate::worker_runtime::WorkerBrokerConnector for FakeBroker {
            fn connect<'a>(
                &'a self,
            ) -> BoxFuture<
                'a,
                std::result::Result<crate::worker_runtime::BoxedWorkerBrokerIo, String>,
            > {
                let opened = Arc::clone(&self.opened);
                Box::pin(async move {
                    let (worker, mut broker) = tokio::io::duplex(64 * 1024);
                    tokio::spawn(async move {
                        let open = read_egress_open(&mut broker).await.expect("valid open");
                        opened.lock().expect("opened lock").push(open.destination.clone());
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
                        .expect("broker decision");
                        let mut request = Vec::new();
                        let mut byte = [0; 1];
                        while !request.ends_with(b"\r\n\r\n") {
                            broker.read_exact(&mut byte).await.expect("HTTP request");
                            request.push(byte[0]);
                            assert!(request.len() < 16 * 1024);
                        }
                        assert!(request.starts_with(b"GET /base/search?"));
                        assert!(request.windows(b"accept: application/json".len()).any(|window| {
                            window.eq_ignore_ascii_case(b"accept: application/json")
                        }));
                        let body =
                            br#"{"results":[{"url":"https://docs.example/page","title":"Docs"}]}"#;
                        let response = format!(
                            "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
                            body.len()
                        );
                        broker.write_all(response.as_bytes()).await.expect("HTTP headers");
                        broker.write_all(body).await.expect("HTTP body");
                    });
                    Ok(Box::new(worker) as crate::worker_runtime::BoxedWorkerBrokerIo)
                })
            }
        }

        let opened = Arc::new(Mutex::new(Vec::new()));
        let egress = crate::worker_http::WorkerFetchEgress {
            connector: Arc::new(FakeBroker { opened: Arc::clone(&opened) }),
            execution_id: "exec_search".into(),
            fence_generation: 12,
        };
        let config = SearchProviderConfig {
            url: Some("http://search.example/base/".into()),
            ..SearchProviderConfig::default()
        };
        let results = run(
            &config,
            &Query { text: "project docs".into(), max_results: 8 },
            "test-agent/1",
            None,
            Some(&egress),
        )
        .await
        .expect("brokered search");

        assert_eq!(results.hits.len(), 1);
        assert_eq!(results.hits[0].url, "https://docs.example/page");
        assert_eq!(
            *opened.lock().expect("opened lock"),
            vec![neurust_core::tool::NetworkDestination {
                host: "search.example".into(),
                port: 80
            }]
        );
    }

    fn config() -> SearchProviderConfig {
        SearchProviderConfig {
            url: Some("http://searx.local".into()),
            ..SearchProviderConfig::default()
        }
    }

    #[test]
    fn consent_classification_treats_only_private_ip_literals_as_local() {
        for endpoint in [
            "http://127.0.0.1:8080",
            "http://10.20.30.40",
            "http://169.254.1.2",
            "http://[::1]:8080",
            "http://[fd00::1]",
            "http://[::ffff:127.0.0.1]",
        ] {
            let provider = Searxng::new(
                "local",
                SearchProviderConfig { url: Some(endpoint.into()), ..Default::default() },
                "agent-test/1",
            );
            assert!(!provider.reaches_the_internet(), "{endpoint} should be treated as local");
        }

        for endpoint in [
            "https://search.example.test",
            "http://localhost:8080",
            "http://8.8.8.8",
            "http://[2001:4860:4860::8888]",
        ] {
            let provider = Searxng::new(
                "remote",
                SearchProviderConfig { url: Some(endpoint.into()), ..Default::default() },
                "agent-test/1",
            );
            assert!(provider.reaches_the_internet(), "{endpoint} should require consent");
        }
    }

    /// Two configured instances must both exist, under their own keys.
    ///
    /// `Provider::id` returned the constant `"searxng"`, so every instance
    /// collided in `Registry::add`, which replaces by id: one of the two the
    /// user wrote survived and the other was discarded. Which one survived was
    /// decided by `HashMap` iteration order, so it differed between processes.
    ///
    /// The module's own premise is that swapping providers silently changes the
    /// answer. Deciding *which* provider is in play by hash order breaks that
    /// premise at the point it is least visible, at startup, before any query.
    #[test]
    fn both_configured_providers_survive_under_their_own_ids() {
        let mut configs = HashMap::new();
        configs.insert(
            "alpha".to_string(),
            SearchProviderConfig {
                url: Some("http://alpha.local".into()),
                ..SearchProviderConfig::default()
            },
        );
        configs.insert(
            "bravo".to_string(),
            SearchProviderConfig {
                url: Some("http://bravo.local".into()),
                ..SearchProviderConfig::default()
            },
        );

        let registry = build(None, &configs, "host/1.0");
        let mut ids = registry.ids();
        ids.sort();
        assert_eq!(ids, vec!["alpha".to_string(), "bravo".to_string()], "an instance was dropped");
    }

    /// A key the user wrote must be the key that resolves.
    ///
    /// `websearch.providers` is a map and `search.provider` names a key in it.
    /// With a constant id, `"provider": "local"` could never resolve, the
    /// config was valid and the id was simply unreachable. Every existing test
    /// happened to name its key `"searxng"`, which is why this stayed green.
    #[test]
    fn the_config_key_is_the_id_that_resolves() {
        let mut configs = HashMap::new();
        configs.insert(
            "local".to_string(),
            SearchProviderConfig {
                url: Some("http://local.local".into()),
                ..SearchProviderConfig::default()
            },
        );
        let registry = build(None, &configs, "host/1.0");
        assert!(
            registry.ids().iter().any(|id| id == "local"),
            "the key the user wrote is not the id registered: {:?}",
            registry.ids()
        );
    }

    /// The order must not depend on hash iteration.
    ///
    /// Built twice from differently-ordered inputs, the registry has to come
    /// out the same both times; otherwise failover order, which decides which
    /// instance answers, and therefore what the model is told, moves per run.
    #[test]
    fn the_failover_order_is_deterministic() {
        let one: HashMap<String, SearchProviderConfig> = [(
            "alpha".to_string(),
            SearchProviderConfig {
                url: Some("http://alpha.local".into()),
                ..SearchProviderConfig::default()
            },
        )]
        .into_iter()
        .collect();
        let two: HashMap<String, SearchProviderConfig> = [(
            "bravo".to_string(),
            SearchProviderConfig {
                url: Some("http://bravo.local".into()),
                ..SearchProviderConfig::default()
            },
        )]
        .into_iter()
        .collect();

        let mut merged = one.clone();
        merged.extend(two);
        let first = build(None, &merged, "host/1.0").ids();
        // A second build from the same input must agree; a hash-order walk
        // would not be obliged to.
        for _ in 0..8 {
            assert_eq!(
                build(None, &merged, "host/1.0").ids(),
                first,
                "registration order is not stable"
            );
        }
        assert_eq!(
            first,
            vec!["alpha".to_string(), "bravo".to_string()],
            "ids must be sorted, not hashed"
        );
    }

    /// The one that must never be reported as "no results". The docs are
    /// explicit that an unset format returns 403, and that is a config fix on
    /// the server rather than a failed search.
    #[test]
    fn a_403_is_the_json_format_and_says_which_setting() {
        assert_eq!(
            classify(403, &reqwest::header::HeaderMap::new()),
            Err(Failure::JsonFormatRefused)
        );
        let reason = Failure::JsonFormatRefused.explain();
        assert!(reason.contains("search.formats") && reason.contains("json"), "{reason}");
    }

    /// SearXNG's own 403 is an HTML error page. An HTML body is not evidence of
    /// anything in front of the instance: reading it that way trades a one-line
    /// fix for a vague "check the URL". The body proves nothing here.
    #[test]
    fn a_403_stays_the_json_format_even_when_the_body_is_html() {
        assert_eq!(
            classify(403, &reqwest::header::HeaderMap::new()),
            Err(Failure::JsonFormatRefused)
        );
    }

    #[test]
    fn a_limiter_block_is_named_as_such() {
        assert_eq!(
            classify(429, &reqwest::header::HeaderMap::new()),
            Err(Failure::RateLimited { retry_after: None })
        );
        assert!(Failure::RateLimited { retry_after: None }.explain().contains("rate limiter"));
    }

    #[test]
    fn other_statuses_report_their_number() {
        assert_eq!(classify(500, &reqwest::header::HeaderMap::new()), Err(Failure::Status(500)));
    }

    #[test]
    fn the_query_carries_json_and_the_options() {
        let mut config = config();
        config.categories = "general,science".into();
        config.language = "en".into();
        let url = url_with_query(
            "http://searx.local",
            &config,
            &Query { text: "rust async".into(), max_results: 5 },
        );
        assert!(url.starts_with("http://searx.local/search?q=rust%20async"), "{url}");
        assert!(url.contains("&format=json"), "the format is what makes it a 403 or not: {url}");
        assert!(url.contains("&categories=general%2Cscience"), "{url}");
        assert!(url.contains("&language=en"), "{url}");
        assert!(url.contains("&safesearch=1"), "{url}");
    }

    /// A query is the model's own words and goes into a URL. An unescaped space
    /// or quote is a malformed request that looks like an instance fault.
    #[test]
    fn a_query_is_encoded() {
        let url = url_with_query(
            "http://searx.local",
            &config(),
            &Query { text: "a&b=c d/e?f \"g\" <h>".into(), max_results: 1 },
        );
        assert!(url.contains("q=a%26b%3Dc%20d%2Fe%3Ff%20%22g%22%20%3Ch%3E"), "{url}");
        assert!(!url[qpos(&url) + 2..].contains(' '), "an unescaped space survived: {url}");
    }

    fn qpos(url: &str) -> usize {
        url.find("q=").expect("a query")
    }

    /// A base behind a path prefix keeps it; assuming the root sends every
    /// request to the wrong place.
    #[test]
    fn a_base_path_is_preserved() {
        let mut config = config();
        config.url = Some("https://example.com/searxng/".into());
        assert_eq!(endpoint(&config).expect("endpoint"), "https://example.com/searxng");
        let url = url_with_query(
            "https://example.com/searxng",
            &config,
            &Query { text: "x".into(), max_results: 1 },
        );
        assert!(url.starts_with("https://example.com/searxng/search?"), "{url}");
    }

    #[test]
    fn an_unset_url_is_not_configured() {
        assert_eq!(endpoint(&SearchProviderConfig::default()).unwrap_err(), Failure::NotConfigured);
        assert_eq!(
            endpoint(&SearchProviderConfig {
                url: Some("  ".into()),
                ..SearchProviderConfig::default()
            })
            .unwrap_err(),
            Failure::NotConfigured
        );
    }

    #[test]
    fn a_non_http_url_is_refused_before_any_request() {
        let failure = endpoint(&SearchProviderConfig {
            url: Some("ftp://x".into()),
            ..SearchProviderConfig::default()
        })
        .unwrap_err();
        assert!(matches!(failure, Failure::Malformed(_)), "{failure:?}");
    }

    /// Taken from `get_json_response`. If this fixture drifts from the real
    /// shape, these tests stop meaning anything, which is why it was copied
    /// from the source rather than written from memory.
    const ANSWER: &str = r#"{
      "query": "rust",
      "results": [
        {"url": "https://a.example/1", "title": "One", "content": "<span class=\"highlight\">rust</span> is fast", "engines": ["google", "bing"], "publishedDate": "2026-01-02T03:04:05"},
        {"url": "https://b.example/2", "title": "Two", "content": "plain"},
        {"url": "https://c.example/3", "title": "Three", "content": "no engines"}
      ],
      "answers": [],
      "corrections": [],
      "infoboxes": [],
      "suggestions": [],
      "unresponsive_engines": [["google", "timeout"], ["yahoo", "Suspended: CAPTCHA"]]
    }"#;

    #[test]
    fn results_are_read_with_their_fields() {
        let results = parse(ANSWER, 8).expect("parse");
        assert_eq!(results.hits.len(), 3);
        assert_eq!(results.hits[0].url, "https://a.example/1");
        assert_eq!(results.hits[0].title.as_deref(), Some("One"));
        assert_eq!(results.hits[0].published.as_deref(), Some("2026-01-02T03:04:05"));
        assert_eq!(results.hits[0].engines, vec!["google", "bing"]);
        assert_eq!(results.hits[1].content.as_deref(), Some("plain"));
    }

    /// SearXNG wraps matched terms in a span. Raw, that is markup in the
    /// model's context, and it is worse than useless because it looks like the
    /// page's own formatting.
    #[test]
    fn highlight_markup_is_not_handed_to_the_model() {
        let results = parse(ANSWER, 8).expect("parse");
        let content = results.hits[0].content.as_deref().unwrap_or_default();
        assert!(!content.contains('<') && !content.contains('>'), "markup survived: {content}");
        assert!(content.contains("rust is fast"), "{content}");
    }

    /// `unresponsive_engines` is `[name, message]` pairs. A parser written for
    /// objects finds nothing here and reports a complete search that was not.
    #[test]
    fn unresponsive_engines_are_read_from_the_pair_form() {
        let results = parse(ANSWER, 8).expect("parse");
        assert_eq!(results.failed_engines, vec!["google", "yahoo"]);
        let note = results.partial_note().expect("a partial answer must say so");
        assert!(note.contains("google"), "{note}");
    }

    /// Tolerating the other shape is not free: if both appear, both count.
    #[test]
    fn the_object_form_is_also_understood() {
        let body =
            r#"{"results": [], "unresponsive_engines": [{"name": "brave", "error": "timeout"}]}"#;
        let results = parse(body, 8).expect("parse");
        assert_eq!(results.failed_engines, vec!["brave"]);
    }

    #[test]
    fn no_results_and_no_failures_is_a_complete_empty_answer() {
        let results = parse(r#"{"results": [], "unresponsive_engines": []}"#, 8).expect("parse");
        assert!(results.hits.is_empty());
        assert_eq!(results.partial_note(), None, "an empty but complete answer is not partial");
    }

    #[test]
    fn the_ceiling_is_respected() {
        let results = parse(ANSWER, 2).expect("parse");
        assert_eq!(results.hits.len(), 2);
        assert_eq!(results.hits[1].url, "https://b.example/2");
    }

    #[test]
    fn a_result_without_a_url_is_skipped_not_fatal() {
        let body =
            r#"{"results": [{"title": "no url"}, {"url": "https://ok.example/"}, {"url": ""}]}"#;
        let results = parse(body, 8).expect("parse");
        assert_eq!(results.hits.len(), 1);
        assert_eq!(results.hits[0].url, "https://ok.example/");
    }

    /// A field the instance stopped sending must not take the whole search down.
    #[test]
    fn a_minimal_response_still_parses() {
        let results = parse(r#"{"results": [{"url": "https://ok.example/"}]}"#, 8).expect("parse");
        assert_eq!(results.hits.len(), 1);
        assert!(results.hits[0].title.is_none());
    }

    /// An HTML error page with a 200 is not a search, and calling it one gives
    /// the model "no results" for a server that never ran its query.
    #[test]
    fn html_is_not_json() {
        let failure = parse("<html>nope</html>", 8).unwrap_err();
        assert!(matches!(failure, Failure::Malformed(_)), "{failure:?}");
    }

    #[test]
    fn json_without_results_is_a_shape_change_not_an_empty_search() {
        let failure = parse(r#"{"query": "x"}"#, 8).unwrap_err();
        assert!(matches!(failure, Failure::Malformed(_)), "{failure:?}");
        assert!(failure.explain().contains("SearXNG"), "{}", failure.explain());
    }
}
