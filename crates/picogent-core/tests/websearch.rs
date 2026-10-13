//! `websearch` against a mock instance.
//!
//! The unit tests cover the parser and the decisions in isolation. This is the
//! part that cannot be unit tested: that a real HTTP failure reaches the model
//! as itself, rather than as an empty result set.
//!
//! That distinction is the feature. A model told "no results" will rephrase its
//! query, twice, and conclude the topic is undocumented. A model told the
//! instance has `json` missing from `search.formats` fixes one line.

use picogent_core::config::{WebSearchConfig, WebSearchSelection};
use picogent_core::search::searxng::Config;
use picogent_core::search::{self, Query, Registry};
use picogent_core::tool::websearch::WebSearchTool;
use picogent_core::tool::{Tool, ToolContext};
use picogent_core::tool::ToolRegistry;
use std::sync::Arc;
use serde_json::{json, Value};
use std::path::PathBuf;
use tokio::io::{AsyncReadExt, AsyncWriteExt};

fn context() -> ToolContext {
    ToolContext {
        subagent: None,
        interaction: None,
        interrupt: None,
        shell: None,
        session_id: "ses_1".into(),
        message_id: "msg_1".into(),
        call_id: "call_1".into(),
        agent: picogent_core::agent::Agent::fallback(),
        cwd: PathBuf::from("."),
        workspace_root: PathBuf::from("."),
        bus: picogent_core::Bus::new(8),
        permissions: None,
    }
}

/// Serves one canned response, forever, and records what was asked for.
async fn serve(status: &str, content_type: &str, body: &str) -> (String, Arc<tokio::sync::Mutex<Vec<String>>>) {
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.expect("bind");
    let port = listener.local_addr().expect("addr").port();
    let seen: Arc<tokio::sync::Mutex<Vec<String>>> = Arc::new(tokio::sync::Mutex::new(Vec::new()));
    let recorder = Arc::clone(&seen);
    let (status, content_type, body) = (status.to_string(), content_type.to_string(), body.to_string());
    tokio::spawn(async move {
        while let Ok((mut stream, _)) = listener.accept().await {
            let mut sink = [0u8; 8192];
            // Read the request before replying: replying after the headers alone
            // causes an RST, which surfaces as a transport error and makes the
            // test fail for a reason unrelated to what it checks.
            let read = stream.read(&mut sink).await.unwrap_or(0);
            recorder
                .lock()
                .await
                .push(String::from_utf8_lossy(&sink[..read]).to_string());
            let response = format!(
                "HTTP/1.1 {status}\r\ncontent-type: {content_type}\r\ncontent-length: {}\r\nconnection: close\r\n\r\n{body}",
                body.len()
            );
            stream.write_all(response.as_bytes()).await.ok();
            stream.flush().await.ok();
        }
    });
    (format!("http://127.0.0.1:{port}"), seen)
}

fn registry_for(url: &str) -> Registry {
    let mut config = WebSearchConfig::default();
    config.providers.insert(
        "searxng".into(),
        Config { url: Some(url.into()), ..Config::default() },
    );
    search::from_config(&config)
}

async fn ask(registry: Registry, input: Value) -> Result<String, String> {
    let tool = WebSearchTool { registry: Arc::new(registry) };
    tool.execute(&context(), input)
        .await
        .map(|out| out.text)
        .map_err(|err| err.to_string())
}

const ANSWER: &str = r#"{"query":"rust","results":[
  {"url":"https://a.example/1","title":"One","content":"<span class=\"highlight\">rust</span> is fast","engines":["google"]},
  {"url":"https://b.example/2","title":"Two","content":"second"}],
  "answers":[],"corrections":[],"infoboxes":[],"suggestions":[],
  "unresponsive_engines":[["yahoo","timeout"]]}"#;

// ---------------------------------------------------------------------------
// Configuration
// ---------------------------------------------------------------------------

/// The config has to mean what it says. A block that parses into defaults is
/// worse than one that fails loudly, because search silently stays off.
#[test]
fn a_config_block_parses_into_the_settings_it_names() {
    let config: WebSearchConfig = serde_json::from_value(json!({
        "provider": "searxng",
        "providers": {
            "searxng": {
                "url": "http://searx.internal:8080",
                "categories": "general,science",
                "language": "en",
                "safesearch": 2,
                "maxResults": 12
            }
        }
    }))
    .expect("the config block should parse");

    assert_eq!(config.provider, Some(WebSearchSelection::Provider("searxng".into())));
    let searxng = config.providers.get("searxng").expect("the provider entry");
    assert_eq!(searxng.url.as_deref(), Some("http://searx.internal:8080"));
    assert_eq!(searxng.categories, "general,science");
    assert_eq!(searxng.safesearch, 2);
    assert_eq!(searxng.max_results, 12);

    // And it reaches the registry, ceiling included.
    let registry = search::from_config(&config);
    assert!(registry.enabled());
    assert_eq!(registry.max_results(), 12);
}

/// `provider: false` turns search off. Anything else that is not a string is a
/// mistake in the config, and must fail at load rather than at first use.
#[test]
fn nonsense_in_the_provider_field_is_refused_with_a_reason() {
    let number: Result<WebSearchConfig, _> =
        serde_json::from_value(json!({ "provider": 3 }));
    let error = number.expect_err("a number is not a provider id").to_string();
    assert!(error.contains("provider id"), "{error}");

    let yes: Result<WebSearchConfig, _> = serde_json::from_value(json!({ "provider": true }));
    assert!(
        yes.expect_err("`true` means nothing").to_string().contains("false"),
        "the error does not say what to write instead"
    );

    let off: WebSearchConfig = serde_json::from_value(json!({ "provider": false })).expect("false is valid");
    assert_eq!(off.provider, Some(WebSearchSelection::Off));
}

/// An empty config leaves search off rather than half-on.
#[test]
fn no_config_leaves_search_off() {
    let config: WebSearchConfig = serde_json::from_value(json!({})).expect("an empty block parses");
    assert!(config.provider.is_none());
    assert!(!search::from_config(&config).enabled());
}

/// The whole reason this exists. SearXNG's docs are explicit that a format not
/// listed in `settings.yml` returns 403, and that is a one-line server fix — not
/// a search that found nothing.
#[tokio::test]
async fn a_refused_json_format_is_never_reported_as_no_results() {
    let (url, _seen) = serve("403 Forbidden", "text/html", "<h1>Forbidden</h1>").await;

    let err = ask(registry_for(&url), json!({ "query": "rust" })).await.unwrap_err();

    assert!(
        !err.to_lowercase().contains("no results"),
        "a misconfigured instance was reported as an empty search: {err}"
    );
    assert!(err.contains("search.formats"), "the fix is not named: {err}");
    assert!(err.contains("never run"), "the model is not told the query did not happen: {err}");
}

/// Same failure, the shape a reverse proxy produces: 200 and an HTML error
/// page. A success status with a failure body is the harder one to spot.
#[tokio::test]
async fn an_error_page_behind_a_success_status_is_not_a_search() {
    let (url, _seen) = serve("200 OK", "text/html", "<html><body>502 Bad Gateway</body></html>").await;

    let err = ask(registry_for(&url), json!({ "query": "rust" })).await.unwrap_err();
    assert!(!err.to_lowercase().contains("no results"), "{err}");
    assert!(err.contains("SearXNG") || err.contains("format"), "{err}");
}

/// A limiter blocking us is not a failed search either, and the fix is on the
/// instance rather than in the query.
#[tokio::test]
async fn a_rate_limited_instance_says_the_limiter_blocked_it() {
    let (url, _seen) = serve("429 Too Many Requests", "text/html", "slow down").await;
    let err = ask(registry_for(&url), json!({ "query": "rust" })).await.unwrap_err();
    assert!(err.contains("limiter"), "{err}");
    assert!(!err.to_lowercase().contains("no results"), "{err}");
}

/// An instance that is not running must not read as a topic with no results.
#[tokio::test]
async fn an_unreachable_instance_says_so() {
    // Bound and then released, so the port is closed rather than filtered.
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.expect("bind");
    let port = listener.local_addr().expect("addr").port();
    drop(listener);

    let err = ask(registry_for(&format!("http://127.0.0.1:{port}")), json!({ "query": "rust" }))
        .await
        .unwrap_err();
    assert!(!err.to_lowercase().contains("no results"), "{err}");
}

// ---------------------------------------------------------------------------
// Actually searching
// ---------------------------------------------------------------------------

#[tokio::test]
async fn results_come_back_as_followable_links() {
    let (url, _seen) = serve("200 OK", "application/json", ANSWER).await;
    let text = ask(registry_for(&url), json!({ "query": "rust" })).await.expect("search");

    assert!(text.contains("[One](https://a.example/1)"), "{text}");
    assert!(text.contains("[Two](https://b.example/2)"), "{text}");
    // SearXNG wraps matched terms in a span; raw, that is markup in context.
    assert!(!text.contains("<span"), "highlight markup reached the model:\n{text}");
}

/// Nine of ten engines is not ten of ten, and the answer comes first.
#[tokio::test]
async fn a_partial_search_says_which_engines_failed_and_keeps_the_answer() {
    let (url, _seen) = serve("200 OK", "application/json", ANSWER).await;
    let text = ask(registry_for(&url), json!({ "query": "rust" })).await.expect("search");

    assert!(text.contains("yahoo"), "the failing engine is not named:\n{text}");
    assert!(text.contains("Partial"), "{text}");
    assert!(
        text.find("a.example").expect("the answer") < text.find("Partial").expect("the note"),
        "the caveat came before the answer:\n{text}"
    );
}

/// A genuinely empty result is an answer, and says so — otherwise a real "no
/// such thing" is indistinguishable from the failures above.
#[tokio::test]
async fn a_real_empty_result_says_the_query_was_run() {
    let (url, _seen) = serve("200 OK", "application/json", r#"{"results":[],"unresponsive_engines":[]}"#)
        .await;
    let text = ask(registry_for(&url), json!({ "query": "rust" })).await.expect("search");
    assert!(text.contains("No results"), "{text}");
    assert!(text.contains("answered"), "{text}");
}

// ---------------------------------------------------------------------------
// The request
// ---------------------------------------------------------------------------

/// Asking for JSON is what makes a misconfigured instance answer 403 at all, so
/// its absence turns every search into that error.
#[tokio::test]
async fn json_is_requested_and_the_query_is_escaped() {
    let (url, seen) = serve("200 OK", "application/json", ANSWER).await;
    ask(registry_for(&url), json!({ "query": "a&b=c d" })).await.expect("search");

    let requests = seen.lock().await.clone();
    let request = requests.first().map(String::as_str).unwrap_or_default().to_lowercase();
    assert!(request.contains("format=json"), "{request}");
    // Lowercased because the request above is, and because the URL crate
    // re-encodes the escape rather than preserving what we wrote. Only the case of
    // the hex digits changes; what matters is that `&`, `=` and the space are escaped.
    assert!(request.contains("q=a%26b%3dc%20d"), "the query was not escaped:\n{request}");
}

/// Config is a ceiling; a model asking for two gets two.
#[tokio::test]
async fn count_is_honoured_up_to_the_configured_ceiling() {
    let (url, _seen) = serve("200 OK", "application/json", ANSWER).await;
    let text = ask(registry_for(&url), json!({ "query": "rust", "count": 1 })).await.expect("search");
    assert!(text.contains("a.example"), "{text}");
    assert!(!text.contains("b.example"), "the ceiling was ignored:\n{text}");
}

// ---------------------------------------------------------------------------
// When it is not offered
// ---------------------------------------------------------------------------

/// Advertising a tool that can only refuse spends a turn to discover it.
#[tokio::test]
async fn an_unconfigured_search_is_not_offered_as_a_tool() {
    let tools = ToolRegistry::builtin_with_search(Registry::new());
    assert!(
        tools.get("websearch").is_none(),
        "websearch is advertised with nowhere to search"
    );
}

#[tokio::test]
async fn a_configured_search_is_offered() {
    let (url, _seen) = serve("200 OK", "application/json", ANSWER).await;
    let tools = ToolRegistry::builtin_with_search(registry_for(&url));
    assert!(tools.get("websearch").is_some(), "a working search is not offered");
}

/// Turning it off is different from not configuring it, and both are silent
/// rather than a tool that refuses.
#[tokio::test]
async fn turning_search_off_removes_the_tool() {
    let mut config = WebSearchConfig::default();
    config.providers.insert(
        "searxng".into(),
        Config { url: Some("http://127.0.0.1:1".into()), ..Config::default() },
    );
    config.provider = Some(WebSearchSelection::Off);
    let registry = search::from_config(&config);
    assert!(!registry.enabled());

    let tools = ToolRegistry::builtin_with_search(registry);
    assert!(tools.get("websearch").is_none(), "a disabled search is still advertised");
}

/// A typo in the config must fail by name rather than searching somewhere else,
/// or silently searching nowhere.
#[tokio::test]
async fn an_unknown_provider_id_fails_by_name() {
    let mut config = WebSearchConfig::default();
    config.providers.insert(
        "searxng".into(),
        Config { url: Some("http://127.0.0.1:1".into()), ..Config::default() },
    );
    config.provider = Some(WebSearchSelection::Provider("searxngg".into()));
    let registry = search::from_config(&config);

    let err = registry
        .query(Query { text: "rust".into(), max_results: 5 })
        .await
        .unwrap_err();
    assert!(err.explain().contains("searxngg"), "{}", err.explain());
}