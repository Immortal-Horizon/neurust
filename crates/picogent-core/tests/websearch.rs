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
use picogent_core::interaction::Outcome;
use picogent_core::search::consent::{Consent, ConsentGate};
use picogent_core::search::searxng::Config;
use picogent_core::search::{self, Query, Registry};
use picogent_core::tool::ToolRegistry;
use picogent_core::tool::websearch::WebSearchTool;
use picogent_core::tool::{Tool, ToolContext};
use serde_json::{Value, json};
use std::path::PathBuf;
use std::sync::Arc;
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
async fn serve(
    status: &str,
    content_type: &str,
    body: &str,
) -> (String, Arc<tokio::sync::Mutex<Vec<String>>>) {
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.expect("bind");
    let port = listener.local_addr().expect("addr").port();
    let seen: Arc<tokio::sync::Mutex<Vec<String>>> = Arc::new(tokio::sync::Mutex::new(Vec::new()));
    let recorder = Arc::clone(&seen);
    let (status, content_type, body) =
        (status.to_string(), content_type.to_string(), body.to_string());
    tokio::spawn(async move {
        while let Ok((mut stream, _)) = listener.accept().await {
            let mut sink = [0u8; 8192];
            // Read the request before replying: replying after the headers alone
            // causes an RST, which surfaces as a transport error and makes the
            // test fail for a reason unrelated to what it checks.
            let read = stream.read(&mut sink).await.unwrap_or(0);
            recorder.lock().await.push(String::from_utf8_lossy(&sink[..read]).to_string());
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
    config
        .providers
        .insert("searxng".into(), Config { url: Some(url.into()), ..Config::default() });
    search::from_config(&config)
}

async fn ask(registry: Registry, input: Value) -> Result<String, String> {
    let tool = WebSearchTool::new(registry);
    tool.execute(&context(), input).await.map(|out| out.text).map_err(|err| err.to_string())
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
    let number: Result<WebSearchConfig, _> = serde_json::from_value(json!({ "provider": 3 }));
    let error = number.expect_err("a number is not a provider id").to_string();
    assert!(error.contains("provider id"), "{error}");

    let yes: Result<WebSearchConfig, _> = serde_json::from_value(json!({ "provider": true }));
    assert!(
        yes.expect_err("`true` means nothing").to_string().contains("false"),
        "the error does not say what to write instead"
    );

    let off: WebSearchConfig =
        serde_json::from_value(json!({ "provider": false })).expect("false is valid");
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
    let (url, _seen) =
        serve("200 OK", "text/html", "<html><body>502 Bad Gateway</body></html>").await;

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
    // A fixed port below the ephemeral range, not `bind(0)`-then-drop. The
    // obvious trick has every other test in this file as a competitor: they all
    // ask the OS for port 0, and the window between dropping and connecting is
    // long enough for one of them to be handed the port this test just
    // released — which is how this test once passed by searching a live server
    // and failing for a reason that had nothing to do with the code under test.
    const CLOSED: u16 = 3939;
    let err = ask(registry_for(&format!("http://127.0.0.1:{CLOSED}")), json!({ "query": "rust" }))
        .await
        .unwrap_err();
    assert!(!err.to_lowercase().contains("no results"), "{err}");
    assert!(err.to_lowercase().contains("could not reach"), "{err}");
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
    let (url, _seen) =
        serve("200 OK", "application/json", r#"{"results":[],"unresponsive_engines":[]}"#).await;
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
    let text =
        ask(registry_for(&url), json!({ "query": "rust", "count": 1 })).await.expect("search");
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
    assert!(tools.get("websearch").is_none(), "websearch is advertised with nowhere to search");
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

    let err = registry.query(Query { text: "rust".into(), max_results: 5 }).await.unwrap_err();
    assert!(err.explain().contains("searxngg"), "{}", err.explain());
}

// ---------------------------------------------------------------------------
// Consent
// ---------------------------------------------------------------------------
//
// A self-hosted instance is the user's own server. A hosted one is somebody
// else's, on the user's credit card. Only the second one is worth a dialog, and
// the dialog has to come out before the query rather than after the bill.

/// A provider that counts its calls, so "was it asked" is checkable rather than
/// inferred from the absence of an error.
struct Counting {
    id: &'static str,
    online: bool,
    calls: Arc<std::sync::atomic::AtomicUsize>,
}

impl Counting {
    fn hosted(id: &'static str) -> Arc<Counting> {
        Arc::new(Counting {
            id,
            online: true,
            calls: Arc::new(std::sync::atomic::AtomicUsize::new(0)),
        })
    }

    fn calls(&self) -> usize {
        self.calls.load(std::sync::atomic::Ordering::SeqCst)
    }
}

impl search::Provider for Counting {
    fn id(&self) -> &'static str {
        self.id
    }

    fn name(&self) -> &'static str {
        "Counting"
    }

    fn reaches_the_internet(&self) -> bool {
        self.online
    }

    fn search<'a>(
        &'a self,
        _query: &'a Query,
    ) -> futures_util::future::BoxFuture<'a, Result<search::Results, search::Failure>> {
        self.calls.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
        Box::pin(async move {
            Ok(search::Results {
                provider: self.id.to_string(),
                hits: vec![search::Hit {
                    url: "https://hosted.example/1".into(),
                    title: Some("One".into()),
                    content: None,
                    published: None,
                    engines: Vec::new(),
                }],
                failed_engines: Vec::new(),
            })
        })
    }
}

fn hosted_registry(provider: Arc<Counting>) -> Registry {
    let mut registry = Registry::new();
    registry.add(provider);
    registry
}

/// A tool with a gate, and a context that can answer.
fn hosted_tool(provider: Arc<Counting>, gate: Arc<ConsentGate>) -> WebSearchTool {
    WebSearchTool::with_consent(hosted_registry(provider), gate)
}

/// A context with a front end attached, and one without.
fn answerable() -> (ToolContext, Arc<picogent_core::interaction::Interaction>) {
    let chat = Arc::new(picogent_core::interaction::Interaction::new(picogent_core::Bus::new(64)));
    chat.set_answerable(true);
    let mut ctx = context();
    ctx.interaction = Some(Arc::clone(&chat));
    (ctx, chat)
}

/// Answers the first question with `reply`, on a task of its own.
///
/// Polls for the question rather than sleeping a guess, and gives up rather
/// than hanging: a test that passes because the question never appeared is
/// worse than one that fails.
async fn answer_with(chat: Arc<picogent_core::interaction::Interaction>, reply: &'static str) {
    for _ in 0..400 {
        if let Some(first) = chat.list().await.first() {
            let _ = chat.answer(&first.id, Outcome::Answered(vec![reply.into()])).await;
            return;
        }
        tokio::time::sleep(std::time::Duration::from_millis(5)).await;
    }
}

/// The whole point of the feature. A query that would go to a third party is
/// not sent until somebody has said yes.
#[tokio::test]
async fn a_hosted_provider_is_asked_before_the_query_is_sent() {
    let provider = Counting::hosted("hosted");
    let gate = Arc::new(ConsentGate::new(None, false));
    let tool = hosted_tool(Arc::clone(&provider), Arc::clone(&gate));

    // A front end that never answers, so the only way this can pass is by
    // refusing to search at all.
    let ctx = context();
    let outcome = tokio::time::timeout(
        std::time::Duration::from_secs(5),
        tool.execute(&ctx, json!({ "query": "rust" })),
    )
    .await
    .expect("the search parked a turn with nobody to ask");

    assert_eq!(provider.calls(), 0, "the query left the machine before permission");
    let text = outcome.map(|out| out.text).unwrap_or_else(|err| err.to_string());
    assert!(text.contains("websearch.consent"), "the setting that changes it is not named: {text}");
}

/// A local instance is the user's own server, and a form nobody wants to
/// dismiss once a day is not a feature.
#[tokio::test]
async fn a_local_instance_is_never_asked_about() {
    let (url, _seen) = serve("200 OK", "application/json", ANSWER).await;
    let gate = Arc::new(ConsentGate::new(None, false));
    // Deliberately no interaction: if this asked, it would report that instead
    // of searching.
    let tool = WebSearchTool::with_consent(registry_for(&url), Arc::clone(&gate));

    let text = tool.execute(&context(), json!({ "query": "rust" })).await.expect("search").text;
    assert!(text.contains("a.example"), "{text}");
}

/// Yes, this time. The dialog is not repeated for the rest of the session.
#[tokio::test]
async fn saying_yes_lets_this_session_search() {
    let provider = Counting::hosted("hosted");
    let gate = Arc::new(ConsentGate::new(None, false));
    let tool = hosted_tool(Arc::clone(&provider), Arc::clone(&gate));
    let (ctx, chat) = answerable();
    let answering = tokio::spawn(answer_with(chat, "Yes, this time"));

    let first = tokio::time::timeout(
        std::time::Duration::from_secs(10),
        tool.execute(&ctx, json!({ "query": "rust" })),
    )
    .await
    .expect("the permission question never came back")
    .expect("search")
    .text;
    assert!(first.contains("hosted.example"), "{first}");
    assert_eq!(provider.calls(), 1);

    // Second call: no second dialog, straight through.
    let second = tool.execute(&ctx, json!({ "query": "rust" })).await.expect("search").text;
    assert!(second.contains("hosted.example"), "{second}");
    answering.await.expect("answer task");
}

/// No. And a refusal that is forgotten and asked again is nagging, not consent.
#[tokio::test]
async fn saying_no_stops_the_search_for_the_session() {
    let provider = Counting::hosted("hosted");
    let gate = Arc::new(ConsentGate::new(None, false));
    let tool = hosted_tool(Arc::clone(&provider), Arc::clone(&gate));
    let (ctx, chat) = answerable();
    let answering = tokio::spawn(answer_with(chat, "No"));

    let refused = tokio::time::timeout(
        std::time::Duration::from_secs(10),
        tool.execute(&ctx, json!({ "query": "rust" })),
    )
    .await
    .expect("the permission question never came back")
    .expect_err("a refusal was reported as a search");
    assert!(refused.to_string().contains("no"), "{refused}");

    let again =
        tool.execute(&ctx, json!({ "query": "rust" })).await.expect_err("a refusal was forgotten");
    assert!(again.to_string().contains("turned off"), "a refusal was asked about again: {again}");
    assert_eq!(provider.calls(), 0, "a refused search went out anyway");
    answering.await.expect("answer task");
}

/// "Yes, always" is the difference between writing a row and not.
#[tokio::test]
async fn yes_always_survives_a_new_process() {
    let store = Arc::new(picogent_store::Store::memory().expect("store"));
    let provider = Counting::hosted("hosted");
    let gate = Arc::new(ConsentGate::new(Some(Arc::clone(&store)), false));
    let (ctx, chat) = answerable();
    let answering = tokio::spawn(answer_with(chat, "Yes, always"));
    hosted_tool(Arc::clone(&provider), Arc::clone(&gate))
        .execute(&ctx, json!({ "query": "rust" }))
        .await
        .expect("search");
    answering.await.expect("answer task");

    // A different process would build a new gate over the same store.
    let next = Arc::new(ConsentGate::new(Some(store), false));
    assert_eq!(next.state("hosted"), Consent::Granted);
}

/// The dangerous default: `answerable` is false until a front end says otherwise,
/// so forgetting is a degraded search rather than a turn that hangs.
#[tokio::test]
async fn nobody_to_ask_reports_rather_than_waits() {
    let provider = Counting::hosted("hosted");
    let gate = Arc::new(ConsentGate::new(None, false));
    let tool = hosted_tool(Arc::clone(&provider), Arc::clone(&gate));
    // An `Interaction` with no front end attached: present, but deaf.
    let mut ctx = context();
    ctx.interaction =
        Some(Arc::new(picogent_core::interaction::Interaction::new(picogent_core::Bus::new(8))));

    let outcome = tokio::time::timeout(
        std::time::Duration::from_secs(5),
        tool.execute(&ctx, json!({ "query": "rust" })),
    )
    .await
    .expect("a headless run waited for an answer nobody could give")
    .expect("a headless run is told how to allow this");
    assert_eq!(provider.calls(), 0);
    assert!(outcome.metadata.get("consentUnasked").is_some(), "{:?}", outcome.metadata);
}

/// A closed dialog is not a "no", and reporting it as one tells the model the
/// user said something they did not. It has to leave the ask open.
#[tokio::test]
async fn closing_the_question_is_not_a_refusal() {
    let provider = Counting::hosted("hosted");
    let gate = Arc::new(ConsentGate::new(None, false));
    let tool = hosted_tool(Arc::clone(&provider), Arc::clone(&gate));
    let (ctx, chat) = answerable();
    tokio::spawn(async move {
        for _ in 0..400 {
            if let Some(first) = chat.list().await.first() {
                let _ = chat.answer(&first.id, Outcome::Cancelled).await;
                return;
            }
            tokio::time::sleep(std::time::Duration::from_millis(5)).await;
        }
    });

    let closed = tokio::time::timeout(
        std::time::Duration::from_secs(10),
        tool.execute(&ctx, json!({ "query": "rust" })),
    )
    .await
    .expect("the permission question never came back")
    .expect_err("a dismissed dialog was treated as consent");
    assert!(closed.to_string().contains("not a no"), "{closed}");
    assert_eq!(
        gate.state("hosted"),
        Consent::Unknown,
        "dismissing the question was recorded as an answer"
    );
}

/// Config is the "I have already decided" path, and the one a headless run needs.
#[tokio::test]
async fn the_config_setting_asks_nothing() {
    let provider = Counting::hosted("hosted");
    let gate = Arc::new(ConsentGate::new(None, true));
    let tool = hosted_tool(Arc::clone(&provider), Arc::clone(&gate));

    let text = tool.execute(&context(), json!({ "query": "rust" })).await.expect("search").text;
    assert!(text.contains("hosted.example"), "{text}");
}

// ---------------------------------------------------------------------------
// Provenance
// ---------------------------------------------------------------------------

/// Which index answered is the difference between two runs of the same question
/// being comparable and not.
#[tokio::test]
async fn the_answer_names_the_provider_that_produced_it() {
    let (url, _seen) = serve("200 OK", "application/json", ANSWER).await;
    let tool = WebSearchTool::new(registry_for(&url));
    let out = tool.execute(&context(), json!({ "query": "rust" })).await.expect("search");

    assert_eq!(
        out.metadata.get("provider").and_then(Value::as_str),
        Some("searxng"),
        "the caller cannot tell which instance answered: {:?}",
        out.metadata
    );
}
