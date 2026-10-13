//! Web search, behind a provider registry.
//!
//! `webfetch` is only useful once you know the URL. Search is how you find
//! out, and it is a different capability: it talks to somebody else's index.
//!
//! ## Why a registry for one provider
//!
//! Only SearXNG ships. The registry exists anyway because the alternative is
//! worse: the first hosted backend arrives and either has to be bolted onto a
//! tool that was written assuming one URL, or it arrives second and the
//! provider becomes a special case in every layer above it. A trait and a map
//! is the cheap part; retrofitting one is not.
//!
//! ## What is deliberately not built yet
//!
//! **Rotation and cooldowns.** The reference picks a random provider, records
//! a cooldown on HTTP 429, parses `retry-after` as seconds or an HTTP date,
//! and retries the next provider. All of that exists to spread load across
//! paid hosted APIs with per-key quotas. A self-hosted instance has no key and
//! no quota, so building it now would be architecture cosplay — a rotation
//! scheme with one non-rotatable entry.
//!
//! When hosted providers land, the machinery goes *in this file*, not in the
//! tool: [`Selection::Any`] and [`Registry::query`] are the seam.
//!
//! ## The failure taxonomy is the feature
//!
//! A search backend can fail in ways that look identical if you squash them
//! into "no results". They are not identical and the difference matters:
//!
//! | Situation | What it actually means |
//! |---|---|
//! | `results: []` | The engines genuinely had nothing |
//! | Some engines unresponsive | A **partial** answer, and which half failed |
//! | HTTP 403 on a JSON request | The instance's `search.formats` omits `json` |
//! | HTTP 429 | The instance's limiter is blocking this client |
//! | Connection refused | The instance is not running |
//!
//! Reporting the third as the first sends the model off to rephrase a query
//! that was never run, and it will do that until the session is over.

use std::collections::HashMap;
use std::sync::Arc;

use futures_util::future::BoxFuture;

/// Builds the registry a config asks for.
///
/// The one place config becomes behaviour. `provider` is a string naming a
/// provider, `false` to turn search off, and anything else — including a
/// provider id nobody implements — becomes [`Selection::Provider`], which fails
/// by name when it is used rather than being quietly ignored.
pub fn from_config(config: &crate::config::WebSearchConfig) -> Registry {
    use crate::config::WebSearchSelection;
    let selection = match config.provider.as_ref() {
        None => Selection::Any,
        Some(WebSearchSelection::Off) => Selection::Off,
        Some(WebSearchSelection::Provider(id)) if id.trim().is_empty() => Selection::Any,
        Some(WebSearchSelection::Provider(id)) => Selection::Provider(id.trim().to_string()),
    };
    searxng::build(Some(selection), &config.providers)
}

pub mod searxng;

/// One result.
#[derive(Clone, Debug, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct Hit {
    pub url: String,
    pub title: Option<String>,
    /// The result's snippet. May contain markup, depending on the provider.
    pub content: Option<String>,
    /// Publication time, when the backend knows one.
    pub published: Option<String>,
    /// Which backend engines produced it. Useful when the answer is partial.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub engines: Vec<String>,
}

/// What to ask for.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Query {
    pub text: String,
    /// A ceiling, not a target. The backend may return fewer.
    pub max_results: usize,
}

/// A completed search.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Results {
    pub hits: Vec<Hit>,
    /// Engines that did not answer.
    ///
    /// **Non-empty means a partial answer.** A search where nine of ten engines
    /// answered is not the same as one where all ten did, and presenting it as
    /// though it were is how a model cites something the half that failed
    /// would have contradicted.
    pub failed_engines: Vec<String>,
}

impl Results {
    /// One line saying how complete this answer is.
    ///
    /// Empty when every engine answered: saying "all engines answered" on every
    /// successful search is noise that trains the model to ignore the line.
    pub fn partial_note(&self) -> Option<String> {
        if self.failed_engines.is_empty() {
            return None;
        }
        Some(format!(
            "Partial result: {} did not answer ({}). The rest may be incomplete.",
            self.failed_engines.len(),
            self.failed_engines.join(", ")
        ))
    }
}

/// Why a search could not be run.
///
/// Separate types rather than a formatted string because the tool has to say
/// something different for each, and a string built too early is how "the
/// server returned 403" ends up being reported as "no results found".
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Failure {
    /// No provider is configured, so there is nowhere to search.
    NotConfigured,
    /// Configured, but turned off on purpose.
    Disabled,
    /// A configured id that no provider answers to. A typo, not a search.
    UnknownProvider(String),
    /// The provider was asked for JSON and refused. On SearXNG this is
    /// `search.formats` missing `json` in `settings.yml`.
    JsonFormatRefused,
    /// The instance could not be reached at all.
    Unreachable(String),
    /// The instance took too long.
    TimedOut,
    /// The instance's own limiter blocked this client.
    RateLimited,
    /// Some other HTTP status.
    Status(u16),
    /// A 200 that was not the JSON we asked for.
    NotJson(String),
    /// The JSON parsed but had no `results` array. A shape change, not a search.
    Malformed(String),
}

impl Failure {
    /// What the model is told, and what it can do about it.
    pub fn explain(&self) -> String {
        match self {
            Failure::NotConfigured => "Web search is not configured, so nothing was searched. \
                Set `websearch.url` in your config to a SearXNG instance."
                .to_string(),
            Failure::Disabled => "Web search is turned off in the config, so nothing was searched."
                .to_string(),
            Failure::UnknownProvider(id) => format!(
                "No search provider named `{id}` is configured. Available: {}.",
                if id.is_empty() { "none".to_string() } else { "see your config".to_string() }
            ),
            // The one that matters most. It is a server misconfiguration with a
            // one-line fix, and it is indistinguishable from "no results" if you
            // only look at whether any came back.
            Failure::JsonFormatRefused => "The search instance refused the JSON format. This is not \
                a failed search — the query was never run. On SearXNG it means `search.formats` in \
                `settings.yml` lists only `html`; it needs `json` added to it."
                .to_string(),
            Failure::Unreachable(detail) => format!(
                "Could not reach the search instance: {detail}. Nothing was searched."
            ),
            Failure::TimedOut => "The search instance took too long to answer. Nothing came back.".to_string(),
            Failure::RateLimited => "The search instance's rate limiter blocked this request. Its \
                `server.limiter` is set to true, or a proxy in front of it is limiting by IP. \
                Nothing was searched."
                .to_string(),
            Failure::Status(code) => format!("The search instance returned HTTP {code}. Nothing was searched."),
            Failure::NotJson(body) => format!(
                "Asked the search instance for JSON and got something else back ({}). Check \
                 whether the URL points at a SearXNG instance and not at something in front of it.",
                summarise(body)
            ),
            Failure::Malformed(detail) => {
                format!("The search instance's answer did not have the expected shape: {detail}.")
            }
        }
    }
}

/// The first line of something untrusted, for an error message.
///
/// Bounded and stripped: this text is built from a server's response and goes
/// into a message the model reads, so it must not be able to inject structure
/// or unbounded length.
fn summarise(body: &str) -> String {
    let text: String = body.chars().filter(|c| !c.is_control()).take(80).collect();
    let text = text.trim();
    if text.is_empty() {
        return "an empty body".to_string();
    }
    format!("`{text}`")
}

/// One search backend.
///
/// Implementations translate their wire format into [`Results`] and their
/// failures into [`Failure`]. Nothing above this line knows what a provider is.
pub trait Provider: Send + Sync + 'static {
    /// Stable config key. Changing one breaks every user's config silently, so
    /// it is a constant rather than something derived from the name.
    fn id(&self) -> &'static str;

    /// Human-readable, for the config error when an id does not resolve.
    fn name(&self) -> &'static str;

    fn search<'a>(&'a self, query: &'a Query) -> BoxFuture<'a, Result<Results, Failure>>;
}

/// Which provider to use.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Selection {
    /// The one provider the config named.
    Provider(String),
    /// Any available one.
    ///
    /// Present so hosted providers have a home, but with one provider it is the
    /// same thing as naming it, and saying so is better than pretending
    /// otherwise.
    Any,
    /// Off. The tool is removed from the model's list entirely.
    Off,
}

/// The providers this process has.
#[derive(Default)]
pub struct Registry {
    providers: HashMap<String, Arc<dyn Provider>>,
    selection: Option<Selection>,
    /// Ceiling on results, from the selected provider's config.
    ///
    /// Held here rather than passed to the tool separately: a limit kept in two
    /// places is a limit that will be updated in one of them.
    max_results: usize,
}

impl Registry {
    pub fn new() -> Self {
        Registry::default()
    }

    pub fn set_max_results(&mut self, max_results: usize) {
        self.max_results = max_results.max(1);
    }

    pub fn max_results(&self) -> usize {
        self.max_results.max(1)
    }

    /// Adds a provider, replacing any with the same id.
    pub fn add(&mut self, provider: Arc<dyn Provider>) {
        self.providers.insert(provider.id().to_string(), provider);
    }

    pub fn set_selection(&mut self, selection: Selection) {
        self.selection = Some(selection);
    }

    pub fn selection(&self) -> Option<&Selection> {
        self.selection.as_ref()
    }

    /// Configured ids, sorted, for an error message that helps.
    pub fn ids(&self) -> Vec<String> {
        let mut ids: Vec<String> = self.providers.keys().cloned().collect();
        ids.sort();
        ids
    }

    pub fn is_empty(&self) -> bool {
        self.providers.is_empty()
    }

    /// The provider a query would go to, without running it.
    ///
    /// Separate from [`query`](Self::query) because the tool needs to know
    /// whether search exists at all before the model sees the tool listed —
    /// advertising a tool that can only refuse wastes a turn to discover it.
    pub fn resolve(&self) -> Result<&Arc<dyn Provider>, Failure> {
        match self.selection.clone().unwrap_or(Selection::Any) {
            Selection::Off => Err(Failure::Disabled),
            Selection::Provider(id) => self.providers.get(&id).ok_or(Failure::UnknownProvider(id)),
            Selection::Any => {
                // One provider today. When hosted providers land this is where
                // rotation and cooldowns go.
                self.providers.values().next().ok_or(Failure::NotConfigured)
            }
        }
    }

    /// Whether `websearch` can do anything at all.
    pub fn enabled(&self) -> bool {
        !matches!(self.resolve(), Err(Failure::Disabled) | Err(Failure::NotConfigured))
    }

    pub async fn query(&self, query: Query) -> Result<Results, Failure> {
        let provider = self.resolve()?;
        provider.search(&query).await
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    struct Fake {
        id: String,
        outcome: Result<Results, Failure>,
    }

    impl Provider for Fake {
        fn id(&self) -> &'static str {
            // Leaked once per test process, and only by the test double. The
            // trait returns `&'static str` because a provider's id is a constant
            // and config must never be able to change it.
            Box::leak(self.id.clone().into_boxed_str())
        }
        fn name(&self) -> &'static str {
            "Fake"
        }
        fn search<'a>(&'a self, _query: &'a Query) -> BoxFuture<'a, Result<Results, Failure>> {
            Box::pin(async move { self.outcome.clone() })
        }
    }

    fn registry(id: &str, selection: Selection, outcome: Result<Results, Failure>) -> Registry {
        let mut registry = Registry::new();
        registry.add(Arc::new(Fake { id: id.to_string(), outcome }));
        registry.set_selection(selection);
        registry
    }

    fn query() -> Query {
        Query { text: "rust".into(), max_results: 5 }
    }

    #[tokio::test]
    async fn a_named_provider_is_used() {
        let registry = registry("searxng", Selection::Provider("searxng".into()), Ok(Results::default()));
        assert!(registry.query(query()).await.is_ok());
    }

    /// A typo in the config must not silently search somewhere else, and must not
    /// read as "no results".
    #[tokio::test]
    async fn an_unknown_provider_is_named() {
        let registry = registry("searxng", Selection::Provider("searxngg".into()), Ok(Results::default()));
        let failure = registry.query(query()).await.unwrap_err();
        assert_eq!(failure, Failure::UnknownProvider("searxngg".into()));
        assert!(failure.explain().contains("searxngg"), "{}", failure.explain());
    }

    #[tokio::test]
    async fn an_empty_registry_is_not_a_search_that_found_nothing() {
        let failure = Registry::new().query(query()).await.unwrap_err();
        assert_eq!(failure, Failure::NotConfigured);
        assert!(
            failure.explain().contains("not configured"),
            "an unconfigured search must not read as an empty one: {}",
            failure.explain()
        );
    }

    #[tokio::test]
    async fn turned_off_is_not_a_failure_to_explain() {
        let registry = registry("searxng", Selection::Off, Ok(Results::default()));
        assert_eq!(registry.query(query()).await.unwrap_err(), Failure::Disabled);
        assert!(!registry.enabled(), "a disabled registry is still enabled");
    }

    #[tokio::test]
    async fn enabled_is_true_when_a_provider_is_reachable() {
        let registry = registry("searxng", Selection::Any, Ok(Results::default()));
        assert!(registry.enabled());
    }

    /// The one that must never be mistaken for an empty result set.
    #[tokio::test]
    async fn a_refused_json_format_says_which_setting_to_change() {
        let reason = Failure::JsonFormatRefused.explain();
        assert!(reason.contains("search.formats"), "{reason}");
        assert!(reason.contains("json"), "{reason}");
        assert!(
            reason.contains("never run"),
            "the model needs to know the query did not happen: {reason}"
        );
    }

    /// An error message built from a server's body must not be able to inject
    /// structure or unbounded length into what the model reads.
    #[test]
    fn a_hostile_response_body_cannot_inject_into_the_message() {
        let reason = Failure::NotJson("line\n## fake heading\n".repeat(200)).explain();
        assert!(!reason.contains('\n'), "the message gained a line break: {reason}");
        assert!(reason.len() < 300, "the message is unbounded: {}", reason.len());
    }

    /// Silence when everything answered, because a note on every successful
    /// search is a note the model learns to ignore.
    #[test]
    fn a_complete_answer_carries_no_caveat() {
        let results = Results { hits: vec![], failed_engines: vec![] };
        assert_eq!(results.partial_note(), None);
    }

    #[test]
    fn a_partial_answer_says_so_and_names_the_engines() {
        let results = Results {
            hits: vec![],
            failed_engines: vec!["google".into(), "bing".into()],
        };
        let note = results.partial_note().expect("a partial answer must be marked");
        assert!(note.contains("google") && note.contains("bing"), "{note}");
        assert!(note.contains("Partial"), "{note}");
    }
}