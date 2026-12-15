//! Web search, behind a provider registry.
//!
//! `webfetch` is only useful once you know the URL. Search finds it, and talks
//! to somebody else's index.
//!
//! ## Fail over and wait, not random rotation
//!
//! Picking a random provider spreads load across paid keys and silently changes
//! the answer, because a different index ranks and covers differently. A model
//! comparing two answers has no way to know the ground moved.
//!
//! - A provider that cannot serve is skipped: wrong key, out of credit,
//!   misconfigured. Trying the next changes which index answered, and that is
//!   reported.
//! - A provider that is merely busy is waited on: 429 means honour
//!   `Retry-After` and retry the same index, so the answer stays the same answer.
//! - Only when the wait exceeds the user's patience does the query report busy
//!   providers rather than sit on the request.
//!
//! [`Selection::Any`] therefore means "fail over in a fixed order", not "random".
//!
//! ## Not built yet
//!
//! No hosted provider. They arrive through MCP config rather than a list here,
//! see [`crate::search::searxng`].

use std::collections::HashMap;
use std::fmt::Write;
use std::sync::Arc;
use std::time::{Duration, Instant};

use futures_util::future::BoxFuture;

pub mod consent;
pub mod searxng;

/// How long to wait on a busy provider before giving up on the whole query.
///
/// A search the user can wait for is worth waiting for; one they cannot is
/// better reported. This is the line.
pub const MAX_WAIT: Duration = Duration::from_secs(20);

/// How long a provider is parked after it says it cannot serve.
///
/// Long enough that a mistyped key is not retried on every query for the rest
/// of the session, and short enough that fixing the key and reloading works
/// without restarting.
pub const PARKED: Duration = Duration::from_secs(300);

/// Ceiling on what a `Retry-After` header is allowed to say.
///
/// A sanity bound on parsing, not a policy one: a server claiming two years is
/// either broken or trying to park the client, and neither is worth a second
/// of arithmetic overflow.
const MAX_HEADER_SECONDS: u64 = 3_600;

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
    /// Which provider answered.
    ///
    /// Set by the registry, never by a provider: a provider claiming to be
    /// something else is a bug, and the field exists so the model can tell that
    /// two answers came from different indexes. With one provider it is
    /// constant; it is here because retrofitting it is a breaking change.
    pub provider: String,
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
    #[must_use]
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
    /// HTTP 429. The provider is fine and busy; `retry_after` is what the
    /// server asked for, if it said.
    RateLimited { retry_after: Option<Duration> },
    /// HTTP 401. The key is wrong or missing. Retrying will not fix it.
    Unauthenticated,
    /// HTTP 432 or 433: the account is out of credit.
    ///
    /// **Not a rate limit.** Tavily and its peers use a separate status for
    /// "your plan is exhausted", and treating it as a busy signal retries a
    /// request that cannot succeed and spends another unit of whatever the
    /// limit was measuring. Waiting an hour does not help; only the user
    /// topping up does.
    QuotaExhausted,
    /// Some other HTTP status.
    Status(u16),
    /// A 200 that was not the JSON we asked for.
    NotJson(String),
    /// The JSON parsed but had no `results` array. A shape change, not a search.
    Malformed(String),
    /// No credential, and this provider does not work without one.
    NoCredential(String),
    /// Every candidate was tried and none served.
    ///
    /// Carries what each one said, so the report names the actual problem for
    /// each rather than "search failed".
    AllProvidersFailed(Vec<(String, String)>),
}

/// What the registry should do about a failure.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Disposition {
    /// Busy, not broken. Wait this long and use it again, same index, same
    /// answer.
    Busy(Duration),
    /// Cannot serve right now. Do not come back for this long.
    Parked(Duration),
}

impl Failure {
    #[must_use]
    pub fn explain(&self) -> String {
        match self {
            Failure::NotConfigured => "Web search is not configured, so nothing was searched. \
                Set `websearch.url` in your config to a SearXNG instance."
                .to_string(),
            Failure::Disabled => {
                "Web search is turned off in the config, so nothing was searched.".to_string()
            }
            Failure::UnknownProvider(id) => format!(
                "No search provider named `{id}` is configured. Configured: {}.",
                if id.is_empty() { "none".to_string() } else { "see your config".to_string() }
            ),
            Failure::NoCredential(id) => format!(
                "The `{id}` provider has no API key. Set one in its MCP server `headers` as \
                 `${{ENV_VAR}}`, or point at a self-hosted instance."
            ),
            // The one that matters most. It is a server misconfiguration with a
            // one-line fix, and it is indistinguishable from "no results" if you
            // only look at whether any came back.
            Failure::JsonFormatRefused => {
                "The search instance refused the JSON format. This is not \
                a failed search — the query was never run. On SearXNG it means `search.formats` in \
                `settings.yml` lists only `html`; it needs `json` added to it."
                    .to_string()
            }
            Failure::Unreachable(detail) => {
                format!("Could not reach the search instance: {detail}. Nothing was searched.")
            }
            Failure::TimedOut => {
                "The search instance took too long to answer. Nothing came back.".to_string()
            }
            Failure::RateLimited { retry_after: Some(wait) } => {
                let seconds = wait.as_secs().max(1);
                format!(
                    "The search provider's rate limiter blocked this client and asked us to wait \
                     {seconds}s. Nothing was searched. Waiting is the only thing that helps here — \
                     do not rephrase the query and try again."
                )
            }
            Failure::RateLimited { retry_after: None } => {
                "The search provider's rate limiter blocked this client and gave no wait time. \
                 Nothing was searched. The fix is on the instance or the account, not in the query."
                    .to_string()
            }
            Failure::Unauthenticated => "The search provider rejected the credential. Nothing was \
                searched. Check the key in the provider's MCP server `headers`, written as \
                `${ENV_VAR}` rather than the key itself."
                .to_string(),
            Failure::QuotaExhausted => "The search provider's account is out of credit. Nothing \
                was searched, and retrying will not help until the account is topped up."
                .to_string(),
            Failure::Status(code) => {
                format!("The search instance returned HTTP {code}. Nothing was searched.")
            }
            Failure::NotJson(body) => format!(
                "Asked the search instance for JSON and got something else back ({}). Check \
                 whether the URL points at a SearXNG instance and not at something in front of it.",
                summarise(body)
            ),
            Failure::Malformed(detail) => {
                format!("The search instance's answer did not have the expected shape: {detail}.")
            }
            Failure::AllProvidersFailed(reasons) => {
                let mut out =
                    String::from("No search provider could answer. Nothing was searched:");
                for (provider, reason) in reasons {
                    write!(out, "\n  {provider}: {reason}").ok();
                }
                out
            }
        }
    }

    /// What the registry should do about this.
    ///
    /// `None` means "nothing clever": move to the next provider and do not
    /// remember this one. Used for a transient fault where a retry in a moment
    /// would probably work but not waiting is fine.
    #[must_use]
    pub fn disposition(&self) -> Option<Disposition> {
        match self {
            // Busy is the one case worth waiting on, because the index stays
            // the same and the answer stays comparable.
            Failure::RateLimited { retry_after } => Some(Disposition::Busy(
                retry_after.unwrap_or(MAX_WAIT).clamp(Duration::from_secs(1), MAX_WAIT),
            )),
            // Wrong key, out of credit: retrying is not a shorter wait, it is
            // the same failure more expensively.
            Failure::Unauthenticated | Failure::QuotaExhausted => Some(Disposition::Parked(PARKED)),
            Failure::NoCredential(_) => Some(Disposition::Parked(PARKED)),
            _ => None,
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

/// Reads a `Retry-After` header.
///
/// Two forms, both in the wild: seconds, and an HTTP date. A provider that
/// sends a date 40 seconds out is busy for 40 seconds, and parsing it as the
/// number `40` would wait 40 *seconds*, accidentally right, which is worse.
///
/// **Parsing only.** The value is not clamped to [`MAX_WAIT`] here: that is
/// policy, and it belongs in [`Failure::disposition`], which decides what to
/// do with it. Clamping here would replace the server's "wait 30s" with a
/// silent 20 and then wait 20, which is the provider's rate limit being
/// exceeded again on the next request.
#[must_use]
pub fn retry_after(header: &str) -> Option<Duration> {
    let value = header.trim();
    if value.is_empty() {
        return None;
    }
    if let Ok(seconds) = value.parse::<u64>() {
        return Some(Duration::from_secs(seconds.min(MAX_HEADER_SECONDS)));
    }
    // An HTTP date. Parsed without a date library, which is why it is
    // recognised rather than computed: `IMF-fixdate` is
    // `Sun, 06 Nov 1994 08:49:37 GMT`, and the day/month/year fields are
    // enough to work out "how far away".
    let at = http_date_seconds(value)?;
    // `now_ms` is milliseconds; the header is seconds.
    let now = (neurust_core::time::now_ms() / 1000) as i64;
    Some(
        Duration::from_secs(at.saturating_sub(now).max(0) as u64)
            .min(Duration::from_secs(MAX_HEADER_SECONDS)),
    )
}

/// Seconds since the epoch for an `IMF-fixdate`.
///
/// Returns `None` for anything it does not recognise rather than guessing. A
/// header that cannot be read is a header to fall back to the default wait on,
/// not one to invent a date from.
fn http_date_seconds(value: &str) -> Option<i64> {
    const MONTHS: [&str; 12] =
        ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"];
    let (_, rest) = value.split_once(", ")?;
    let mut parts = rest.split_whitespace();
    let day: i64 = parts.next()?.parse().ok()?;
    let month_name = parts.next()?;
    let month = MONTHS.iter().position(|name| *name == month_name)? as i64 + 1;
    let year: i64 = parts.next()?.parse().ok()?;
    let time = parts.next()?;
    let mut clock = time.split(':');
    let hour: i64 = clock.next()?.parse().ok()?;
    let minute: i64 = clock.next()?.parse().ok()?;
    let second: i64 = clock.next()?.parse().ok()?;

    // Days from the civil calendar. No date library, and no leap-year special
    // case beyond the one the algorithm already carries.
    let shifted_month = month + if month > 2 { -3 } else { 9 };
    let year_adjusted = year - i64::from(month <= 2);
    let era = year_adjusted.div_euclid(400);
    let year_of_era = year_adjusted.rem_euclid(400);
    let day_of_year = (153 * shifted_month + 2) / 5 + day - 1;
    let day_of_era = year_of_era * 365 + year_of_era / 4 - year_of_era / 100 + day_of_year;
    // `719468` is the shift that moves the calendar's day zero to 1970-01-01.
    // Without it both the builder and the parser agree with each other and are
    // 1968 years out, which is a round-trip test that passes and a real header
    // that reads as "park this client until the heat death of the universe".
    let days = era * 146_097 + day_of_era - 719_468;
    Some(days * 86_400 + hour * 3_600 + minute * 60 + second)
}

/// One search backend.
///
/// Implementations translate their wire format into [`Results`] and their
/// failures into [`Failure`]. Nothing above this line knows what a provider is.
pub trait Provider: Send + Sync + 'static {
    /// Stable config key.
    ///
    /// Borrowed from the provider rather than `&'static str`, because `websearch.providers`
    /// is a *map*: two instances can be configured, and each is addressed by the
    /// key it was written under. A `&'static str` forces every instance to share
    /// one key, so `add`, which replaces by id, silently keeps only the last
    /// one, and with two configs `HashMap` iteration order decides which that is.
    /// The winner would then differ per process, for reasons the user never wrote.
    ///
    /// The trade is the usual one: an implementation must own its id for as long
    /// as it exists, which `Searxng` does as a field.
    fn id(&self) -> &str;

    /// Human-readable, for the config error when an id does not resolve.
    fn name(&self) -> &'static str;

    /// Whether using this provider sends the user's data to somebody else.
    ///
    /// A self-hosted instance on the user's own network does not, and asking
    /// before every query against it would be a form nobody wants to dismiss
    /// once a day.
    fn reaches_the_internet(&self) -> bool {
        false
    }

    fn search<'a>(&'a self, query: &'a Query) -> BoxFuture<'a, Result<Results, Failure>>;
}

/// Which provider to use.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Selection {
    /// Fail over in a fixed order, waiting on a busy one.
    Any,
    /// Exactly this one. An id that does not resolve fails by name.
    Provider(String),
    /// Off. The tool is removed from the model's list entirely.
    Off,
}

/// Why a provider is not being used right now.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Cooldown {
    until: Instant,
    busy: bool,
}

/// The providers this process has.
#[derive(Default)]
pub struct Registry {
    providers: HashMap<String, Arc<dyn Provider>>,
    /// Fixed order. `Any` walks this, so two runs with the same config try the
    /// providers in the same order.
    order: Vec<String>,
    selection: Option<Selection>,
    /// Ceiling on results, from the selected provider's config.
    ///
    /// Held here rather than passed to the tool separately: a limit kept in two
    /// places is a limit that will be updated in one of them.
    max_results: usize,
    cooldowns: std::sync::Mutex<HashMap<String, Cooldown>>,
    worker_config: Option<crate::worker::WebSearchWorkerConfig>,
}

impl Registry {
    #[must_use]
    pub fn new() -> Self {
        Registry::default()
    }

    /// Adds a provider, replacing any with the same id.
    pub fn add(&mut self, provider: Arc<dyn Provider>) {
        let id = provider.id().to_string();
        if !self.providers.contains_key(&id) {
            self.order.push(id.clone());
        }
        self.providers.insert(id, provider);
    }

    pub fn set_selection(&mut self, selection: Selection) {
        self.selection = Some(selection);
    }

    pub fn selection(&self) -> Option<&Selection> {
        self.selection.as_ref()
    }

    pub fn set_max_results(&mut self, max_results: usize) {
        self.max_results = max_results.max(1);
    }

    #[must_use]
    pub fn max_results(&self) -> usize {
        self.max_results.max(1)
    }

    /// Nonsecret settings needed to rebuild this configured registry inside an
    /// isolated worker. Manually assembled test registries have no such config.
    #[must_use]
    pub fn worker_config(&self) -> Option<&crate::worker::WebSearchWorkerConfig> {
        self.worker_config.as_ref()
    }

    pub fn set_worker_config(&mut self, config: crate::worker::WebSearchWorkerConfig) {
        self.worker_config = Some(config);
    }

    /// Configured ids, in failover order.
    pub fn ids(&self) -> Vec<String> {
        self.order.clone()
    }

    /// Providers a query may reach in its configured order, including failover.
    #[must_use]
    pub fn candidate_ids(&self) -> Vec<String> {
        match self.selection.as_ref() {
            Some(Selection::Off) => Vec::new(),
            Some(Selection::Provider(id)) => vec![id.clone()],
            Some(Selection::Any) | None => self.order.clone(),
        }
    }

    /// Whether a configured provider may send the query outside the local network.
    #[must_use]
    pub fn provider_reaches_the_internet(&self, id: &str) -> bool {
        self.providers.get(id).is_some_and(|provider| provider.reaches_the_internet())
    }

    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.providers.is_empty()
    }

    /// The provider a query would start with, without running it.
    ///
    /// Separate from [`query`](Self::query) because the tool needs to know
    /// whether search exists at all before the model sees the tool listed,
    /// advertising a tool that can only refuse wastes a turn to discover it.
    ///
    /// # Errors
    ///
    /// Returns [`crate::search::Failure`] if no provider can serve the query.
    pub fn resolve(&self) -> Result<&Arc<dyn Provider>, Failure> {
        match self.selection.clone().unwrap_or(Selection::Any) {
            Selection::Off => Err(Failure::Disabled),
            Selection::Provider(id) => self.providers.get(&id).ok_or(Failure::UnknownProvider(id)),
            Selection::Any => {
                // `order.first()`, not `order[0]`. An empty registry is the
                // normal case for a config with no search in it, and `enabled`
                // calls this on every startup.
                let first = self.order.first().ok_or(Failure::NotConfigured)?;
                self.providers.get(first).ok_or(Failure::NotConfigured)
            }
        }
    }

    /// Whether `websearch` can do anything at all.
    #[must_use]
    pub fn enabled(&self) -> bool {
        !matches!(self.resolve(), Err(Failure::Disabled) | Err(Failure::NotConfigured))
    }

    /// Whether any configured provider needs the user's permission first.
    ///
    /// Only checked for the provider that would actually run, so a
    /// self-hosted instance alongside a hosted one does not drag the hosted
    /// one's consent in.
    #[must_use]
    pub fn reaches_the_internet(&self) -> bool {
        self.resolve().map(|provider| provider.reaches_the_internet()).unwrap_or(false)
    }

    /// Searches, failing over and waiting.
    ///
    /// Walks the candidates in a fixed order. A provider that cannot serve is
    /// skipped and the next one tried; a provider that is merely busy is
    /// waited on *if the wait is short enough to be worth it*, because waiting
    /// keeps the answer coming from the same index.
    ///
    /// # Errors
    ///
    /// Returns [`crate::search::Failure`] if every candidate failed.
    pub async fn query(&self, query: Query) -> Result<Results, Failure> {
        let candidates: Vec<String> = match self.selection() {
            Some(Selection::Provider(id)) => vec![id.clone()],
            _ => self.order.clone(),
        };
        if candidates.is_empty() {
            return Err(Failure::NotConfigured);
        }

        // Two lists, because they mean different things. A provider that cannot
        // serve is still going to be unable to at the end; one that is only busy
        // may well be fine, so its reason is dropped if the wait turns into a
        // successful retry. Keeping them apart in data rather than by matching
        // on message text is what stops a reworded sentence from silently
        // changing which providers get re-tried.
        let mut reasons: Vec<(String, String)> = Vec::new();
        let mut busy: Vec<(String, String)> = Vec::new();
        let mut busy_until: Option<Instant> = None;
        let mut attempted: Vec<String> = Vec::new();
        // Total time spent waiting. The bound that stops a provider answering
        // 429 forever from turning one query into a hang.
        let mut waited = Duration::ZERO;

        loop {
            for id in &candidates {
                let Some(provider) = self.providers.get(id) else {
                    reasons.push((id.clone(), "not a configured provider".to_string()));
                    continue;
                };
                if attempted.iter().any(|seen| seen == id) {
                    continue;
                }
                if let Some(cooldown) = self.cooldown_for(id) {
                    if cooldown.busy {
                        busy_until = Some(
                            busy_until.map_or(cooldown.until, |at: Instant| at.min(cooldown.until)),
                        );
                    } else {
                        reasons.push((id.clone(), "unavailable until its cooldown expires".into()));
                    }
                    continue;
                }

                attempted.push(id.clone());
                match provider.search(&query).await {
                    Ok(mut results) => {
                        // The registry stamps this, not the provider: the answer's
                        // provenance is a fact about who ran the query.
                        results.provider = id.clone();
                        self.clear_cooldown(id);
                        return Ok(results);
                    }
                    Err(failure) => match failure.disposition() {
                        Some(Disposition::Busy(wait)) => {
                            // Busy is not "this provider cannot serve". It is "this
                            // provider will serve in a moment", and going elsewhere
                            // answers from a different index, which changes the
                            // answer without saying so. Stop looking and wait for the
                            // one that will answer.
                            let until = Instant::now() + wait;
                            self.park(id, until, true);
                            busy_until =
                                Some(busy_until.map_or(until, |at: Instant| at.min(until)));
                            busy.push((id.clone(), failure.explain()));
                            break;
                        }
                        Some(Disposition::Parked(how_long)) => {
                            self.park(id, Instant::now() + how_long, false);
                            reasons.push((id.clone(), failure.explain()));
                        }
                        None => reasons.push((id.clone(), failure.explain())),
                    },
                }
            }

            // Nothing served. If the only thing in the way is a provider being
            // busy, and waiting for it is short enough to be worth the user
            // sitting there, wait it out and start again. Waiting longer than
            // that is not a search, it is a hang, so it gets reported instead.
            let Some(until) = busy_until else { break };
            let more = until.saturating_duration_since(Instant::now());
            if waited + more > MAX_WAIT {
                // Out of patience. The busy provider's reason is the most
                // useful thing to have, because it is the one still in the way.
                reasons.append(&mut busy);
                break;
            }
            tokio::time::sleep(more).await;
            waited += more;
            busy_until = None;
            // A second bite is worth taking: the wait may have been the whole
            // problem, and the hard failures above are unchanged by it.
            busy.clear();
            attempted.clear();
        }

        Err(Failure::AllProvidersFailed(reasons))
    }

    fn cooldown_for(&self, id: &str) -> Option<Cooldown> {
        let map = self.cooldowns.lock().unwrap_or_else(|err| err.into_inner());
        map.get(id).copied().filter(|cooldown| cooldown.until > Instant::now())
    }

    fn park(&self, id: &str, until: Instant, busy: bool) {
        let mut map = self.cooldowns.lock().unwrap_or_else(|err| err.into_inner());
        map.insert(id.to_string(), Cooldown { until, busy });
    }

    fn clear_cooldown(&self, id: &str) {
        let mut map = self.cooldowns.lock().unwrap_or_else(|err| err.into_inner());
        map.remove(id);
    }
}

/// Builds the registry a config asks for.
///
/// The one place config becomes behaviour. `provider` is a string naming a
/// provider, `false` to turn search off, and anything else, including a
/// provider id nobody implements, becomes [`Selection::Provider`], which
/// fails by name when it is used rather than being quietly ignored.
#[must_use]
pub fn from_config(config: &neurust_core::config::WebSearchConfig, user_agent: &str) -> Registry {
    use neurust_core::config::WebSearchSelection;
    let selection = match config.provider.as_ref() {
        None => Selection::Any,
        Some(WebSearchSelection::Off) => Selection::Off,
        Some(WebSearchSelection::Provider(id)) if id.trim().is_empty() => Selection::Any,
        Some(WebSearchSelection::Provider(id)) => Selection::Provider(id.trim().to_string()),
    };
    let mut registry = searxng::build(Some(selection), &config.providers, user_agent);
    registry.set_worker_config(crate::worker::WebSearchWorkerConfig {
        provider: config.provider.clone(),
        providers: config.providers.clone(),
        user_agent: user_agent.to_owned(),
    });
    registry
}

/// Rebuilds only the nonsecret configured search providers inside a worker,
/// with their requests forced through its daemon-issued proxy.
pub fn from_worker_config(config: &crate::worker::WebSearchWorkerConfig, proxy: &str) -> Registry {
    use neurust_core::config::WebSearchSelection;
    let selection = match config.provider.as_ref() {
        None => Selection::Any,
        Some(WebSearchSelection::Off) => Selection::Off,
        Some(WebSearchSelection::Provider(id)) if id.trim().is_empty() => Selection::Any,
        Some(WebSearchSelection::Provider(id)) => Selection::Provider(id.trim().to_string()),
    };
    searxng::build_with_worker_proxy(
        Some(selection),
        &config.providers,
        &config.user_agent,
        Some(proxy.to_owned()),
    )
}

/// Rebuilds configured SearXNG providers to use per-call daemon broker streams
/// without opening worker-local sockets.
pub fn from_worker_config_with_egress(
    config: &crate::worker::WebSearchWorkerConfig,
    connector: std::sync::Arc<dyn crate::worker_runtime::WorkerBrokerConnector>,
    execution_id: impl Into<String>,
    fence_generation: u64,
) -> Registry {
    use neurust_core::config::WebSearchSelection;
    let selection = match config.provider.as_ref() {
        None => Selection::Any,
        Some(WebSearchSelection::Off) => Selection::Off,
        Some(WebSearchSelection::Provider(id)) if id.trim().is_empty() => Selection::Any,
        Some(WebSearchSelection::Provider(id)) => Selection::Provider(id.trim().to_string()),
    };
    searxng::build_with_worker_egress(
        Some(selection),
        &config.providers,
        &config.user_agent,
        crate::worker_http::WorkerFetchEgress {
            connector,
            execution_id: execution_id.into(),
            fence_generation,
        },
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    struct Fake {
        id: String,
        /// Outcomes in order; the last one repeats.
        ///
        /// A scripted list rather than one value, because "busy once, then
        /// answers" is the only way to test that waiting actually happened,
        /// a fake that is always busy waits forever, which is a slow test that
        /// proves nothing.
        outcomes: std::sync::Mutex<std::collections::VecDeque<Result<Results, Failure>>>,
        internet: bool,
        /// How many times it was called, so "was it retried" is checkable.
        calls: Arc<std::sync::atomic::AtomicUsize>,
    }

    impl Fake {
        fn new(id: &str, outcome: Result<Results, Failure>) -> Arc<Fake> {
            Self::scripted(id, vec![outcome], false)
        }

        fn online(id: &str, outcome: Result<Results, Failure>) -> Arc<Fake> {
            Self::scripted(id, vec![outcome], true)
        }

        fn scripted(
            id: &str,
            outcomes: Vec<Result<Results, Failure>>,
            internet: bool,
        ) -> Arc<Fake> {
            Arc::new(Fake {
                id: id.to_string(),
                outcomes: std::sync::Mutex::new(outcomes.into()),
                internet,
                calls: Arc::new(std::sync::atomic::AtomicUsize::new(0)),
            })
        }

        fn call_count(&self) -> usize {
            self.calls.load(std::sync::atomic::Ordering::SeqCst)
        }
    }

    impl Provider for Fake {
        fn id(&self) -> &str {
            // Borrowed, not leaked. It was `Box::leak(self.id.clone())`, whose
            // comment claimed the string was "leaked once per test process",
            // but `id()` is called by `add`, `query`, `park` and `cooldown_for`,
            // so every call leaked a fresh copy. `Provider::id` returns a
            // borrow now, so the whole dance goes away.
            &self.id
        }

        fn name(&self) -> &'static str {
            "Fake"
        }

        fn reaches_the_internet(&self) -> bool {
            self.internet
        }

        fn search<'a>(&'a self, _query: &'a Query) -> BoxFuture<'a, Result<Results, Failure>> {
            self.calls.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
            let outcome = {
                let mut outcomes = self.outcomes.lock().unwrap_or_else(|err| err.into_inner());
                match outcomes.len() {
                    0 => Ok(Results::default()),
                    1 => outcomes[0].clone(),
                    _ => outcomes.pop_front().unwrap_or_else(|| Ok(Results::default())),
                }
            };
            Box::pin(async move { outcome })
        }
    }

    fn registry(providers: Vec<Arc<Fake>>, selection: Selection) -> Registry {
        let mut registry = Registry::new();
        for provider in providers {
            registry.add(provider);
        }
        registry.set_selection(selection);
        registry
    }

    fn query() -> Query {
        Query { text: "rust".into(), max_results: 5 }
    }

    #[tokio::test]
    async fn a_working_provider_is_used_and_named() {
        let a = Fake::new("searxng", Ok(Results::default()));
        let registry = registry(vec![a], Selection::Any);
        let results = registry.query(query()).await.expect("search");
        assert_eq!(results.provider, "searxng", "the answer does not say where it came from");
    }

    /// A typo must not silently search somewhere else, and must not read as
    /// "no results".
    #[tokio::test]
    async fn an_unknown_provider_is_named() {
        let a = Fake::new("searxng", Ok(Results::default()));
        let registry = registry(vec![a], Selection::Provider("searxngg".into()));
        let failure = registry.query(query()).await.unwrap_err();
        let text = failure.explain();
        assert!(text.contains("searxngg"), "{text}");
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
        let a = Fake::new("searxng", Ok(Results::default()));
        let registry = registry(vec![a], Selection::Off);
        assert!(!registry.enabled());
        let failure = registry.resolve().err().expect("disabled should not resolve");
        assert_eq!(failure, Failure::Disabled);
    }

    /// A provider that cannot serve is skipped, and the next one answers.
    #[tokio::test]
    async fn a_broken_provider_fails_over_to_the_next() {
        let broken = Fake::new("broken", Err(Failure::QuotaExhausted));
        let good = Fake::new("good", Ok(Results::default()));
        let registry = registry(vec![broken, good], Selection::Any);

        let results = registry.query(query()).await.expect("failover");
        assert_eq!(results.provider, "good", "the answer does not say which index gave it");
    }

    /// A wrong key is not a busy signal. Retrying it wastes an attempt and
    /// finds the same answer.
    #[tokio::test]
    async fn a_provider_with_a_bad_key_is_parked_not_retried() {
        let bad = Fake::new("bad", Err(Failure::Unauthenticated));
        let registry = registry(vec![Arc::clone(&bad)], Selection::Any);

        registry.query(query()).await.expect_err("first");
        registry.query(query()).await.expect_err("second");
        assert_eq!(bad.call_count(), 1, "a provider with a wrong key was tried twice");
    }

    /// The opposite: a busy provider is the same index and the same answer, so it
    /// is waited on rather than replaced.
    #[tokio::test]
    async fn a_busy_provider_is_waited_on_rather_than_replaced() {
        let busy = Fake::scripted(
            "busy",
            vec![
                Err(Failure::RateLimited { retry_after: Some(Duration::from_millis(50)) }),
                Ok(Results::default()),
            ],
            false,
        );
        let other = Fake::new("other", Ok(Results::default()));
        let registry = registry(vec![busy, Arc::clone(&other)], Selection::Any);

        let results = registry.query(query()).await.expect("waited");
        assert_eq!(
            results.provider, "busy",
            "a rate limit sent the query to a different index, which silently changes the answer"
        );
        assert_eq!(other.call_count(), 0, "the second provider was used at all");
    }

    /// And it really did wait rather than retrying instantly.
    #[tokio::test]
    async fn waiting_for_a_busy_provider_takes_the_time_it_asked_for() {
        let busy = Fake::scripted(
            "busy",
            vec![
                Err(Failure::RateLimited { retry_after: Some(Duration::from_millis(150)) }),
                Ok(Results::default()),
            ],
            false,
        );
        let registry = registry(vec![busy], Selection::Any);

        let started = Instant::now();
        registry.query(query()).await.expect("waited");
        assert!(
            started.elapsed() >= Duration::from_millis(140),
            "asked to wait 150ms and returned in {:?}",
            started.elapsed()
        );
    }

    /// When the wait is longer than the user should sit there, it is reported
    /// rather than waited out. A search that hangs is worse than one that says.
    #[tokio::test]
    async fn a_long_wait_is_reported_rather_than_sat_on() {
        let busy = Fake::new("busy", Err(Failure::RateLimited { retry_after: None }));
        let registry = registry(vec![busy], Selection::Any);

        let failure = registry.query(query()).await.unwrap_err();
        assert!(
            failure.explain().contains("rate limit"),
            "a busy provider was not reported: {}",
            failure.explain()
        );
    }

    /// Out of credit is reported as itself. "The account is empty" and "try
    /// later" send the user to two different places.
    #[tokio::test]
    async fn an_exhausted_account_says_so() {
        let text = Failure::QuotaExhausted.explain();
        assert!(text.contains("credit"), "{text}");
        assert!(text.contains("retrying will not help"), "{text}");
    }

    /// A self-hosted instance does not send anything off the user's network, so
    /// it does not need asking about.
    #[tokio::test]
    async fn only_an_internet_provider_needs_consent() {
        let local = Fake::new("searxng", Ok(Results::default()));
        assert!(!registry(vec![local], Selection::Any).reaches_the_internet());

        let hosted = Fake::online("tavily", Ok(Results::default()));
        assert!(registry(vec![hosted], Selection::Any).reaches_the_internet());
    }

    #[test]
    fn consent_candidates_follow_failover_selection_order() {
        let local = Fake::new("local", Ok(Results::default()));
        let hosted = Fake::online("hosted", Ok(Results::default()));
        let any = registry(vec![local, hosted], Selection::Any);
        assert_eq!(any.candidate_ids(), ["local", "hosted"]);
        assert!(!any.provider_reaches_the_internet("local"));
        assert!(any.provider_reaches_the_internet("hosted"));

        let selected = registry(
            vec![
                Fake::new("local", Ok(Results::default())),
                Fake::online("hosted", Ok(Results::default())),
            ],
            Selection::Provider("hosted".into()),
        );
        assert_eq!(selected.candidate_ids(), ["hosted"]);
    }

    #[test]
    fn retry_after_reads_seconds() {
        assert_eq!(retry_after("30"), Some(Duration::from_secs(30)));
        assert_eq!(retry_after("  5  "), Some(Duration::from_secs(5)));
    }

    /// Parsing is not policy. The header says what the server asked for; what to
    /// do about it is [`Failure::disposition`].
    #[test]
    fn parsing_keeps_the_servers_number_and_policy_clamps_it() {
        assert_eq!(retry_after("30"), Some(Duration::from_secs(30)));
        // "Wait an hour" is read as an hour, not silently shortened to the
        // patience limit, clamping here would wait *less* than asked and then
        // eat the provider's rate limit again.
        assert_eq!(retry_after("3600"), Some(Duration::from_secs(3600)));
        // Policy: not willing to sit on a query that long.
        let disposition =
            Failure::RateLimited { retry_after: Some(Duration::from_secs(3600)) }.disposition();
        assert_eq!(disposition, Some(Disposition::Busy(MAX_WAIT)));
    }

    /// A zero is not "no wait at all". That is a hot loop against a provider
    /// that just said no.
    #[test]
    fn a_zero_wait_becomes_one_second_when_used() {
        assert_eq!(retry_after("0"), Some(Duration::ZERO));
        let disposition = Failure::RateLimited { retry_after: Some(Duration::ZERO) }.disposition();
        assert_eq!(disposition, Some(Disposition::Busy(Duration::from_secs(1))));
    }

    /// Unreadable headers fall back rather than guessing.
    #[test]
    fn an_unreadable_wait_is_absent() {
        assert_eq!(retry_after(""), None);
        assert_eq!(retry_after("   "), None);
        assert_eq!(retry_after("soon"), None);
        let disposition = Failure::RateLimited { retry_after: None }.disposition();
        assert_eq!(
            disposition,
            Some(Disposition::Busy(MAX_WAIT)),
            "no header should mean the default wait"
        );
    }

    /// A server must not be able to name a wait of centuries.
    #[test]
    fn an_absurd_header_is_bounded() {
        assert_eq!(retry_after("999999999"), Some(Duration::from_secs(MAX_HEADER_SECONDS)));
    }

    /// Both forms appear in the wild. Reading a date as a number of seconds
    /// would wait the right amount by accident, which is worse than not
    /// supporting it.
    #[test]
    fn retry_after_reads_an_http_date() {
        let now = (neurust_core::time::now_ms() / 1000) as i64;
        let parsed = retry_after(&http_date(now + 45)).expect("a date should parse");
        assert!(
            parsed.as_secs() >= 40 && parsed.as_secs() <= 46,
            "a date 45s out parsed as {parsed:?}"
        );
    }

    #[test]
    fn a_date_in_the_past_parses_to_zero_and_is_clamped_when_used() {
        let now = (neurust_core::time::now_ms() / 1000) as i64;
        assert_eq!(retry_after(&http_date(now - 600)), Some(Duration::ZERO));
        let disposition = Failure::RateLimited { retry_after: Some(Duration::ZERO) }.disposition();
        assert_eq!(disposition, Some(Disposition::Busy(Duration::from_secs(1))));
    }

    /// Builds an `IMF-fixdate` `offset` seconds from now.
    fn http_date(offset: i64) -> String {
        const DAYS: [&str; 7] = ["Thu", "Fri", "Sat", "Sun", "Mon", "Tue", "Wed"];
        const MONTHS: [&str; 12] =
            ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"];
        let total = offset;
        let days = total.div_euclid(86_400);
        let secs = total.rem_euclid(86_400);
        // 1970-01-01 was a Thursday.
        let weekday = DAYS[(days.rem_euclid(7)) as usize];

        // Civil from days, Howard Hinnant's algorithm. `719_468` moves the
        // calendar's day zero onto 1970-01-01; without it the date and the
        // parser agree with each other and are both 1968 years out, which is a
        // round-trip test that passes. The assertion below compares against the
        // real clock instead, so a shared error in both copies cannot pass it.
        let z = days + 719_468;
        let era = z.div_euclid(146_097);
        let doe = z.rem_euclid(146_097);
        let yoe = (doe - doe / 1_460 + doe / 36_524 - doe / 146_096) / 365;
        let y = yoe + era * 400;
        let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
        let mp = (5 * doy + 2) / 153;
        let d = doy - (153 * mp + 2) / 5 + 1;
        let m = if mp < 10 { mp + 3 } else { mp - 9 };
        let month_name = MONTHS[(m - 1) as usize];
        let y = if m <= 2 { y + 1 } else { y };

        format!(
            "{weekday}, {d:02} {month_name} {y} {:02}:{:02}:{:02} GMT",
            secs / 3_600,
            (secs / 60) % 60,
            secs % 60
        )
    }

    /// The one that must never be mistaken for an empty result set.
    #[test]
    fn a_refused_json_format_says_which_setting_to_change() {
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

    /// When every provider failed, the report names each one's actual problem.
    /// "Search failed" sends the user hunting.
    #[test]
    fn an_all_providers_failure_names_each_one() {
        let text = Failure::AllProvidersFailed(vec![
            ("tavily".into(), "out of credit".into()),
            ("exa".into(), "the API key was rejected".into()),
        ])
        .explain();
        assert!(text.contains("tavily") && text.contains("out of credit"), "{text}");
        assert!(text.contains("exa") && text.contains("rejected"), "{text}");
    }

    /// Silence when everything answered, because a note on every successful
    /// search is a note the model learns to ignore.
    #[test]
    fn a_complete_answer_carries_no_caveat() {
        let results = Results { provider: "searxng".into(), hits: vec![], failed_engines: vec![] };
        assert_eq!(results.partial_note(), None);
    }

    #[test]
    fn a_partial_answer_says_so_and_names_the_engines() {
        let results = Results {
            provider: "searxng".into(),
            hits: vec![],
            failed_engines: vec!["google".into(), "bing".into()],
        };
        let note = results.partial_note().expect("a partial answer must be marked");
        assert!(note.contains("google") && note.contains("bing"), "{note}");
        assert!(note.contains("Partial"), "{note}");
    }
}
