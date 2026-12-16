//! `websearch`: find pages, so `webfetch` has something to fetch.
//!
//! `webfetch` is only useful once you know the URL, and a model does not know
//! URLs. Search is the other half.
//!
//! ## What this tool is careful about
//!
//! It never reports a failure as an empty result. A backend can return nothing
//! because nothing matched, or because the query never ran: a SearXNG instance
//! whose `search.formats` omits `json` answers 403, and a proxy in front of a
//! broken one answers 200 with an error page. Squashed together, both reach the
//! model as "no results", and it rephrases the query twice and concludes the
//! topic has no documentation. See [`crate::search`].
//!
//! A partial answer says so. If some engines did not answer, that is reported
//! with their names. Nine of ten engines is not ten of ten.
//!
//! It does not follow the links. Results are titles, URLs and snippets; reading
//! one is `webfetch`, and fetching ten pages would bury the conversation.

use std::fmt::Write;
use std::sync::Arc;

use futures_util::future::BoxFuture;
use serde_json::{Value, json};

use super::{Tool, ToolContext, ToolOutput, object_schema};
use crate::search::consent::{Answer, Consent, ConsentGate};
use crate::search::{Failure, Query, Registry, Selection};
use neurust_core::error::{Error, Result};
use neurust_core::interaction::{Asked, Choice, Outcome, Prompt};

pub struct WebSearchTool {
    pub registry: Arc<Registry>,
    /// Where "may I send this to somebody?" is answered.
    ///
    /// `None` in tests and anywhere else with nowhere to remember a decision,
    /// which degrades to never asking rather than to always asking: a registry
    /// built outside a turn has no user attached, and a dialog to nobody is a
    /// turn that hangs.
    pub consent: Option<Arc<ConsentGate>>,
}

impl WebSearchTool {
    pub fn new(registry: Registry) -> Self {
        WebSearchTool { registry: Arc::new(registry), consent: None }
    }

    /// The shape a real process uses: search, and somebody to ask about sending
    /// it off the machine.
    pub fn with_consent(registry: Registry, gate: Arc<ConsentGate>) -> Self {
        WebSearchTool { registry: Arc::new(registry), consent: Some(gate) }
    }
}

impl Tool for WebSearchTool {
    fn name(&self) -> &'static str {
        "websearch"
    }

    fn worker_spec(&self) -> Option<neurust_core::tool::worker::WorkerSpec> {
        Some(crate::worker::spec(
            crate::worker::WEBSEARCH,
            serde_json::to_value(self.registry.worker_config()?).ok()?,
            neurust_core::tool::worker::WorkspaceAccess::None,
            256 * 1024 * 1024,
            1,
            512 * 1024,
            30_000,
            120_000,
        ))
    }

    fn network_access(
        &self,
        _ctx: &ToolContext,
        _input: &Value,
    ) -> neurust_core::tool::NetworkAccess {
        let Some(config) = self.registry.worker_config() else {
            return neurust_core::tool::NetworkAccess::Unrestricted;
        };
        let ids = match self.registry.selection().unwrap_or(&Selection::Any) {
            Selection::Any => self.registry.ids(),
            Selection::Provider(id) => vec![id.clone()],
            Selection::Off => Vec::new(),
        };
        let mut destinations = ids
            .iter()
            .filter_map(|id| config.providers.get(id))
            .filter_map(|provider| provider.url.as_deref())
            .filter_map(|endpoint| reqwest::Url::parse(endpoint).ok())
            .filter_map(|url| {
                Some(neurust_core::tool::NetworkDestination {
                    host: url.host_str()?.to_owned(),
                    port: url.port_or_known_default()?,
                })
            })
            .collect::<Vec<_>>();
        destinations.sort_by(|left, right| {
            left.host.cmp(&right.host).then_with(|| left.port.cmp(&right.port))
        });
        destinations.dedup();
        neurust_core::tool::NetworkAccess::Destinations(destinations)
    }

    fn prepare_worker<'a>(
        &'a self,
        ctx: &'a ToolContext,
        input: &'a Value,
        capabilities: &'a neurust_core::tool::ToolExecutionCapabilities,
    ) -> futures_util::future::BoxFuture<'a, Result<Option<ToolOutput>>> {
        Box::pin(async move {
            let query = super::required_param("websearch", input, "query")?;
            let query = query.trim();
            if query.is_empty() {
                return Err(Error::tool(
                    "websearch",
                    "the query is empty; there is nothing to search for",
                ));
            }
            if capabilities.task_policy.is_some() {
                // The enabled task's explicit per-tool destination grant is its
                // authorization. The worker's broker still enforces that scope.
                Ok(None)
            } else {
                self.check_candidate_consents(ctx).await
            }
        })
    }

    fn description(&self) -> &'static str {
        "Search the web and get back titles, URLs and snippets. Use it when you need \
         information you do not already have — recent releases, current versions, \
         anything after your training cut-off — or when you are asked about something \
         you cannot name a URL for. Then use `webfetch` to read a result in full."
    }

    fn guidance(&self) -> &'static str {
        "Search the web for current information. The current year is 2026; use it when \
         searching for recent releases or current events. Search first, then fetch the \
         one or two results worth reading — do not fetch all of them."
    }

    fn schema(&self) -> Value {
        object_schema(
            json!({
                "query": {"type": "string", "description": "What to search for."},
                "count": {"type": "integer", "description": "How many results to want. Fewer is fine and usually better.", "minimum": 1, "maximum": 25, "default": 8}
            }),
            &["query"],
        )
    }

    fn permission_resources(&self, _ctx: &ToolContext, input: &Value) -> Vec<String> {
        input
            .get("query")
            .and_then(Value::as_str)
            .map(|query| vec![query.to_string()])
            .unwrap_or_default()
    }

    fn execute<'a>(
        &'a self,
        ctx: &'a ToolContext,
        input: Value,
    ) -> BoxFuture<'a, Result<ToolOutput>> {
        Box::pin(async move {
            let query = super::required_param("websearch", &input, "query")?.trim().to_string();
            if query.is_empty() {
                return Err(Error::tool(
                    "websearch",
                    "the query is empty; there is nothing to search for",
                ));
            }

            // Asked before the query, not after. A provider that sends the query
            // to somebody else on the user's credit should not find out whether
            // that is acceptable by looking at a bill.
            if let Some(paused) = self.check_candidate_consents(ctx).await? {
                return Ok(paused);
            }

            // Config is a ceiling, not a target. A model that says "give me 2"
            // means it, and asking for more than the config allows is clamped
            // rather than refused - the query is the useful part of the call.
            let ceiling = self.registry.max_results();
            let wanted = input
                .get("count")
                .and_then(Value::as_u64)
                .map(|count| count.clamp(1, ceiling as u64) as usize)
                .unwrap_or(ceiling)
                .min(ceiling);

            let results = self
                .registry
                .query(Query { text: query.clone(), max_results: wanted })
                .await
                .map_err(|failure| Error::tool("websearch", failure.explain()))?;

            Ok(ToolOutput {
                text: render(&query, &results),
                attachments: Vec::new(),
                metadata: json!({
                    "query": query,
                    // Which index answered. Two runs of the same question are
                    // comparable or visibly not.
                    "provider": results.provider,
                    "results": results.hits.len(),
                    "failedEngines": results.failed_engines,
                    "partial": !results.failed_engines.is_empty(),
                }),
            })
        })
    }
}

impl WebSearchTool {
    async fn check_candidate_consents(&self, ctx: &ToolContext) -> Result<Option<ToolOutput>> {
        self.registry.resolve().map_err(|failure| Error::tool("websearch", failure.explain()))?;
        for id in self.registry.candidate_ids() {
            if self.registry.provider_reaches_the_internet(&id)
                && let Some(paused) = self.check_consent(ctx, &id).await?
            {
                return Ok(Some(paused));
            }
        }
        Ok(None)
    }

    /// Asks, if this has not been decided, and waits for the answer.
    ///
    /// Blocking is the point. A consent dialog that the search can race ahead of
    /// is a dialog that arrives after the bill does.
    ///
    /// `Ok(None)` means go ahead. `Ok(Some(_))` means the call is finished and
    /// nothing was searched: the user has already been asked this turn and there
    /// is no second answer to wait for. `Err` means the answer settled it.
    async fn check_consent(&self, ctx: &ToolContext, provider: &str) -> Result<Option<ToolOutput>> {
        let Some(gate) = self.consent.as_ref() else { return Ok(None) };
        match gate.state(provider) {
            Consent::Granted => return Ok(None),
            Consent::Denied => {
                return Err(Error::tool(
                    "websearch",
                    format!(
                        "Web search through {provider} was turned off and nothing was searched. \
                         Tell the user; do not try another provider, they have already answered."
                    ),
                ));
            }
            Consent::Unknown => {}
        }

        let Some(interaction) = ctx.interaction.as_ref() else {
            return Ok(Self::nobody_to_ask(provider));
        };
        // `Interaction::ask` already refuses to wait when nobody can answer, but
        // it would report that as a generic unanswered question. This names the
        // setting that changes it, which is what someone reading a headless
        // failure actually needs.
        if !interaction.is_answerable() {
            gate.clear_asked(provider);
            return Ok(Self::nobody_to_ask(provider));
        }

        // Asked this process and never answered: another call is holding the
        // question open, and a second form on top of it has nowhere to go.
        if gate.has_asked(provider) {
            return Ok(Some(ToolOutput {
                text: format!(
                    "Another part of this turn is already waiting for permission to use {provider}. \
                     Nothing has been searched; call again once that answer is in."
                ),
                attachments: Vec::new(),
                metadata: json!({ "consentPending": true, "provider": provider }),
            }));
        }
        gate.mark_asked_now(provider);

        let asked = Asked {
            id: neurust_core::id::question(),
            session_id: ctx.session_id.clone(),
            call_id: ctx.call_id.clone(),
            message_id: ctx.message_id.clone(),
            questions: vec![Prompt {
                question: format!(
                    "Web search will send your query to {provider}, a third party, on your account \
                     and possibly at your cost. Allow it?"
                ),
                header: Some("web search".into()),
                options: vec![
                    Choice {
                        label: "Yes, always".into(),
                        description: Some("do not ask again".into()),
                    },
                    Choice { label: "Yes, this time".into(), description: None },
                    Choice {
                        label: "No".into(),
                        description: Some("nothing will be searched".into()),
                    },
                ],
                multiple: false,
            }],
            metadata: Some(json!({ "consent": true, "provider": provider })),
        };

        match decide(interaction.ask(asked, ctx.interrupt.clone()).await) {
            Decision::Granted { remember } => {
                // A failed durable write still records the answer for this
                // process. Forgetting a "yes" costs one question; losing it
                // costs a search the user agreed to.
                let _ = gate.record(provider, Answer { granted: true, remember });
                Ok(None)
            }
            Decision::Refused => {
                // A failed durable write still holds for this process. Asking once more
                // next session is cheaper than losing the answer entirely.
                let _ = gate.record(provider, Answer::once(false));
                Err(Error::tool(
                    "websearch",
                    "They said no, so nothing was searched. Say so and stop; do not try another \
                     provider, because they have already answered about this one.",
                ))
            }
            Decision::Dismissed => {
                // Not a refusal, and not consent either. The ask is taken back
                // so a later turn can put it in plain text rather than
                // re-opening a form that was closed once already.
                gate.clear_asked(provider);
                Err(Error::tool(
                    "websearch",
                    "They closed the permission question without answering, so nothing was \
                     searched. That is not a no. Offer the search again in plain text instead of \
                     putting up another form.",
                ))
            }
            Decision::Unavailable { reason } => {
                gate.clear_asked(provider);
                Err(Error::tool(
                    "websearch",
                    format!(
                        "Nothing was searched, because the permission question was never answered: \
                         {reason}. Set `websearch.consent = true` in the config to allow web search \
                         without asking."
                    ),
                ))
            }
        }
    }

    /// What to say when there is nobody to ask. Named rather than refused,
    /// because the model has to explain the stop to somebody.
    fn nobody_to_ask(provider: &str) -> Option<ToolOutput> {
        Some(ToolOutput {
            text: format!(
                "Web search would send the query to {provider}, outside this machine, and this \
                 front end cannot ask permission, so nothing was searched. Set \
                 `websearch.consent = true` in the config, or run a front end that can ask, to \
                 allow it."
            ),
            attachments: Vec::new(),
            metadata: json!({ "consentUnasked": true, "provider": provider }),
        })
    }
}

/// What an answer to the permission question meant.
enum Decision {
    /// Go ahead. `remember` is whether they asked not to be asked again.
    Granted {
        remember: bool,
    },
    Refused,
    /// Closed without answering. Not a refusal, see `interaction`.
    Dismissed,
    Unavailable {
        reason: String,
    },
}

/// Reads the answer.
///
/// The options are advisory, so a user who types their own answer is obeyed
/// rather than told they picked from the wrong list. "always" is the difference
/// between writing a row to the store and not, and guessing it the wrong way
/// means either a dialog every session or one they cannot take back.
fn decide(outcome: Outcome) -> Decision {
    match outcome {
        Outcome::Answered(answers) => {
            let said = answers.join(" ");
            let lowered = said.trim().to_lowercase();
            // "no", "no thanks", "not right now". Anything else is read as a yes:
            // the options are advisory, so a user who wrote their own answer has
            // answered, and treating an unrecognised answer as a refusal would
            // silently stop a search they allowed.
            if lowered.is_empty() || lowered.starts_with("no") {
                return Decision::Refused;
            }
            Decision::Granted { remember: lowered.contains("always") }
        }
        Outcome::Cancelled => Decision::Dismissed,
        Outcome::Unanswered { reason } => Decision::Unavailable { reason },
        Outcome::Interrupted => Decision::Unavailable {
            reason: "the turn was stopped while the question was up".to_string(),
        },
    }
}

/// An empty result and a partial one are formatted differently on purpose: the
/// first means "look elsewhere", the second means "this may be incomplete".
/// An empty result and a partial one are formatted differently on purpose: the
/// first means "look elsewhere", the second means "this may be incomplete".
fn render(query: &str, results: &crate::search::Results) -> String {
    let mut out = String::new();
    for (index, hit) in results.hits.iter().enumerate() {
        if index > 0 {
            out.push_str("\n\n");
        }
        let title = hit.title.as_deref().filter(|t| !t.is_empty()).unwrap_or(hit.url.as_str());
        writeln!(out, "## [{title}]({})", hit.url).ok();
        if let Some(published) = hit.published.as_deref() {
            writeln!(out, "Published: {published}").ok();
        }
        if let Some(content) = hit.content.as_deref() {
            out.push('\n');
            out.push_str(content);
        }
    }

    if results.hits.is_empty() {
        write!(
            out,
            "No results for `{query}`.\n\nThe instance answered and had nothing. Try a different \
             phrasing, or `site:` for a specific domain."
        )
        .ok();
    }
    if let Some(note) = results.partial_note() {
        // Appended, never substituted: a partial answer is still an answer, and
        // leading with the caveat would bury it.
        out.push_str("\n\n");
        out.push_str(&note);
    }
    out
}

/// Why the tool should not be offered at all.
///
/// Kept beside the tool so the reason a tool is absent is written down next to
/// what it does, rather than inferred from a missing entry in a list.
pub fn absence_reason(registry: &Registry) -> Option<String> {
    match registry.resolve() {
        Ok(_) => None,
        Err(Failure::Disabled) => Some("web search is turned off in the config".to_string()),
        Err(Failure::NotConfigured) => Some("no search provider is configured".to_string()),
        Err(Failure::UnknownProvider(id)) => {
            Some(format!("no search provider named `{id}` is configured"))
        }
        Err(failure) => Some(failure.explain()),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::search::{Hit, Results};

    fn context() -> ToolContext {
        let cwd = std::env::temp_dir();
        ToolContext {
            workspace_fs: None,
            identity: Arc::new(neurust_core::identity::Identity::anonymous()),
            subagent: None,
            interaction: None,
            interrupt: None,
            shell: None,
            session_id: "ses_search_test".into(),
            message_id: "msg_search_test".into(),
            call_id: "call_search_test".into(),
            agent: neurust_core::agent::Agent::fallback(),
            cwd: cwd.clone(),
            workspace_root: cwd,
            bus: neurust_core::bus::Bus::new(8),
            permissions: None,
        }
    }

    #[test]
    fn configured_search_advertises_its_worker_contract_without_credentials() {
        let config = neurust_core::config::WebSearchConfig {
            provider: Some(neurust_core::config::WebSearchSelection::Provider("docs".into())),
            providers: [(
                "docs".to_owned(),
                neurust_core::config::SearchProviderConfig {
                    url: Some("https://search.example.test/searxng".into()),
                    ..Default::default()
                },
            )]
            .into_iter()
            .collect(),
            consent: false,
        };
        let tool = WebSearchTool::new(crate::search::from_config(&config, "agent-test/1"));
        let Some(spec) = tool.worker_spec() else {
            panic!("configured websearch must use its verified worker");
        };
        let config: crate::worker::WebSearchWorkerConfig =
            serde_json::from_value(spec.config).expect("websearch config round trips");
        assert_eq!(config.user_agent, "agent-test/1");
        assert_eq!(
            config.providers["docs"].url.as_deref(),
            Some("https://search.example.test/searxng")
        );
    }

    #[tokio::test]
    async fn scheduled_destination_policy_authorizes_search_without_interactive_consent() {
        let config = neurust_core::config::WebSearchConfig {
            provider: Some(neurust_core::config::WebSearchSelection::Provider("docs".into())),
            providers: [(
                "docs".to_owned(),
                neurust_core::config::SearchProviderConfig {
                    url: Some("https://search.example.test/searxng".into()),
                    ..Default::default()
                },
            )]
            .into_iter()
            .collect(),
            consent: false,
        };
        let tool = WebSearchTool::with_consent(
            crate::search::from_config(&config, "agent-test/1"),
            Arc::new(crate::search::consent::ConsentGate::new(None, false)),
        );
        let execution = neurust_core::tool::ToolExecutionCapabilities {
            task_policy: Some(Arc::new(neurust_core::permission::ToolAccessPolicy {
                tools: Vec::new(),
                egress: vec![neurust_core::permission::EgressGrant {
                    tool: "websearch".into(),
                    host: "search.example.test".into(),
                    ports: vec![443],
                }],
                allow_hardlink_writes: false,
                sandbox_modes: Default::default(),
            })),
            ..Default::default()
        };
        let output = tool
            .prepare_worker(&context(), &json!({"query": "rust"}), &execution)
            .await
            .expect("explicit task policy should authorize its scoped search destination");
        assert!(output.is_none(), "scheduled runs should not require an attached UI");
    }

    fn hit(url: &str, title: &str) -> Hit {
        Hit {
            url: url.into(),
            title: Some(title.into()),
            content: Some("a snippet".into()),
            published: None,
            engines: Vec::new(),
        }
    }

    /// The empty case has to invite a different query, and must not read as a
    /// failure, an instance that answered with nothing is a real answer.
    #[test]
    fn nothing_found_says_the_query_was_run() {
        let text = render("rust lts 2015", &Results::default());
        assert!(text.contains("No results"), "{text}");
        assert!(text.contains("answered"), "an empty result must not read as a failure: {text}");
    }

    #[test]
    fn results_are_links_the_model_can_follow() {
        let results = Results {
            provider: "searxng".into(),
            hits: vec![hit("https://a.example/1", "One"), hit("https://b.example/2", "Two")],
            failed_engines: vec![],
        };
        let text = render("q", &results);
        assert!(text.contains("[One](https://a.example/1)"), "{text}");
        assert!(text.contains("[Two](https://b.example/2)"), "{text}");
    }

    /// A result with no title falls back to its URL rather than rendering an
    /// empty link, which reads as a broken result rather than a missing one.
    #[test]
    fn an_untitled_result_still_shows_its_url() {
        let results = Results {
            provider: "searxng".into(),
            hits: vec![Hit {
                url: "https://a.example/1".into(),
                title: None,
                content: None,
                published: None,
                engines: vec![],
            }],
            failed_engines: vec![],
        };
        assert!(render("q", &results).contains("https://a.example/1"));
    }

    /// The caveat goes after the answer, not in place of it.
    #[test]
    fn a_partial_search_leads_with_its_results() {
        let results = Results {
            provider: "searxng".into(),
            hits: vec![hit("https://a.example/1", "One")],
            failed_engines: vec!["google".into()],
        };
        let text = render("q", &results);
        let result_at = text.find("[One]").expect("the result");
        let note_at = text.find("Partial").expect("the caveat");
        assert!(result_at < note_at, "the caveat came before the answer:\n{text}");
        assert!(text.contains("google"), "{text}");
    }

    /// A disabled or unconfigured search is not a tool the model should be told
    /// about; discovering it by calling it costs a turn.
    #[test]
    fn an_unusable_registry_explains_its_absence() {
        assert_eq!(
            absence_reason(&Registry::new()).as_deref(),
            Some("no search provider is configured")
        );

        let mut registry = Registry::new();
        registry.set_selection(crate::search::Selection::Off);
        assert!(absence_reason(&registry).expect("off").contains("turned off"));
    }
}
