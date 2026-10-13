//! `websearch` — find pages, so `webfetch` has something to fetch.
//!
//! `webfetch` is only useful once you know the URL, and a model does not know
//! URLs. Search is the other half.
//!
//! ## What this tool is careful about
//!
//! **It never reports a failure as an empty result.** A backend can return
//! nothing because nothing matched, and it can return nothing because the query
//! never ran — a SearXNG instance whose `search.formats` omits `json` answers
//! 403, and a proxy in front of a broken one answers 200 with an error page.
//! Both arrive at the model as "no results" if they are squashed together, and
//! the model will then rephrase its query, twice, and conclude the topic has no
//! documentation. See [`crate::search`].
//!
//! **A partial answer says so.** If some engines did not answer, that is
//! reported with their names. Nine of ten engines is not ten of ten.
//!
//! **It does not follow the links.** Results are titles, URLs and snippets.
//! Reading one is `webfetch`, and quietly fetching ten pages would bury the
//! conversation in content nobody asked for.

use std::sync::Arc;

use futures_util::future::BoxFuture;
use serde_json::{json, Value};

use super::{object_schema, Tool, ToolContext, ToolOutput};
use crate::error::{Error, Result};
use crate::search::{Failure, Query, Registry};

pub struct WebSearchTool {
    pub registry: Arc<Registry>,
}

impl Tool for WebSearchTool {
    fn name(&self) -> &'static str {
        "websearch"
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

    fn permission_resources(&self, input: &Value) -> Vec<String> {
        input
            .get("query")
            .and_then(Value::as_str)
            .map(|query| vec![query.to_string()])
            .unwrap_or_default()
    }

    fn execute<'a>(&'a self, _ctx: &'a ToolContext, input: Value) -> BoxFuture<'a, Result<ToolOutput>> {
        Box::pin(async move {
            let query = super::required_param("websearch", &input, "query")?.trim().to_string();
            if query.is_empty() {
                return Err(Error::tool("websearch", "the query is empty; there is nothing to search for"));
            }
            // Config is a ceiling, not a target. A model that says "give me 2"
            // means it, and asking for more than the config allows is clamped
            // rather than refused — the query is the useful part of the call.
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
                    "results": results.hits.len(),
                    "failedEngines": results.failed_engines,
                    "partial": !results.failed_engines.is_empty(),
                }),
            })
        })
    }
}

/// The model's view of a search.
///
/// An empty result and a partial one are formatted differently on purpose: the
/// first means "look elsewhere", the second means "this may be incomplete".
fn render(query: &str, results: &crate::search::Results) -> String {
    let mut out = String::new();
    for (index, hit) in results.hits.iter().enumerate() {
        if index > 0 {
            out.push_str("\n\n");
        }
        let title = hit.title.as_deref().filter(|t| !t.is_empty()).unwrap_or(hit.url.as_str());
        out.push_str(&format!("## [{title}]({})\n", hit.url));
        if let Some(published) = hit.published.as_deref() {
            out.push_str(&format!("Published: {published}\n"));
        }
        if let Some(content) = hit.content.as_deref() {
            out.push('\n');
            out.push_str(content);
        }
    }

    if results.hits.is_empty() {
        out.push_str(&format!(
            "No results for `{query}`.\n\nThe instance answered and had nothing. Try a different \
             phrasing, or `site:` for a specific domain."
        ));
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
    /// failure — an instance that answered with nothing is a real answer.
    #[test]
    fn nothing_found_says_the_query_was_run() {
        let text = render("rust lts 2015", &Results::default());
        assert!(text.contains("No results"), "{text}");
        assert!(text.contains("answered"), "an empty result must not read as a failure: {text}");
    }

    #[test]
    fn results_are_links_the_model_can_follow() {
        let results = Results {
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
        assert_eq!(absence_reason(&Registry::new()).as_deref(), Some("no search provider is configured"));

        let mut registry = Registry::new();
        registry.set_selection(crate::search::Selection::Off);
        assert!(absence_reason(&registry).expect("off").contains("turned off"));
    }
}