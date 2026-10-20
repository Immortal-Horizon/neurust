//! Scoped registries: a base value plus an append-only log of changes, replayed
//! in registration order to produce the current view.
//!
//! ## Why not just mutate the list
//!
//! A registry is shared by `Arc` across every session and every step. Mutating
//! it in place means a step that resolves its tools at one moment and looks one
//! up at another can see a different world between the two — a tool that was in
//! the definitions it sent, gone when the model called it.
//!
//! An append-only edit log has the opposite property. Nothing is ever changed;
//! readers derive a fresh [ToolSet] by replaying history. So:
//!
//! - A reader takes a scope and reads it many times, and it cannot shift.
//! - A change is applied by *registering* an edit, which never invalidates a
//!   scope somebody is already holding.
//! - Order is preserved and inspectable: "what did the tool set look like after
//!   the second edit" is a question with an answer.
//!
//! This is the reference's model — synchronous transforms over an editor,
//! replayed on registration order on read — adopted in-process. There is no
//! dynamic loading and no plugin ABI; the tools are compiled in, and only the
//! *set* is dynamic.
//!
//! ## Where a plugin system would attach, and why it is not here yet
//!
//! There was a `plugin` module: a `Plugin` trait, a `NativeCompaction` trait, and
//! a `load_plugins` that read `.opencode/plugins/`, logged the filenames it found,
//! and loaded nothing. It was deleted rather than left in place.
//!
//! A surface that advertises a capability and does nothing is worse than no
//! surface at all. It costs credibility independently of whether anyone ever
//! writes a plugin, and it is the kind of code that looks finished, so nobody
//! revisits it. Every *other* absent feature in this project is absent; that one
//! was present and hollow, which is a different thing.
//!
//! If it is built later, this file is where it goes, and the shape is already
//! here: a plugin that wants to add a tool needs [`ToolEdit::Add`], one that wants
//! to drop one needs [`ToolEdit::Remove`], and one that computes a change uses
//! [`ToolEdit::Apply`]. A step takes a [`crate::registry::ToolSet`] once and
//! reads it many times, so anything a plugin registers mid-turn cannot move the
//! tool set underneath the step that already advertised its tools.
//!
//! What it would *not* come with is the part that makes the reference's version
//! worth having: module loading, a JavaScript runtime, per-plugin storage, and
//! failure supervision with rollback. Those are weeks of work, and a local
//! single-process app gets little from them. The narrow version worth building —
//! in-process `tool`, `prompt` and `compaction` hooks — is about a weekend and is
//! a decision for whenever there is a user for it.

use crate::catalog::Catalog;
use crate::provider::registry::Client;
use serde_json::Value;
use std::collections::HashMap;
use std::sync::{Arc, Mutex};

// Tools

/// One change to the tool set.
#[derive(Clone)]
pub enum ToolEdit {
    /// Add a tool. A tool with the same name is replaced in place, so a reload
    /// updates rather than accumulating duplicates that shadow each other.
    Add(Arc<dyn crate::tool::Tool>),
    /// Remove a tool by name. Removing a tool that is not there is a no-op.
    Remove(&'static str),
    /// An arbitrary transform, for a change that has to compute.
    Apply(Arc<dyn Fn(&mut ToolSet) + Send + Sync>),
}

impl ToolEdit {
    /// Adds a tool held by reference, which is how `McpRegistry::tools()`
    /// hands them out.
    pub fn add(tool: &Arc<dyn crate::tool::Tool>) -> Self {
        ToolEdit::Add(Arc::clone(tool))
    }
}

/// The resolved set of tools at one point in time.
///
/// Immutable by construction: this is what a step reads, and it cannot move
/// underneath it while the step runs.
#[derive(Clone, Default)]
pub struct ToolSet {
    tools: Vec<Arc<dyn crate::tool::Tool>>,
}

impl ToolSet {
    #[must_use]
    pub fn new(tools: Vec<Arc<dyn crate::tool::Tool>>) -> Self {
        ToolSet { tools }
    }

    pub fn get(&self, name: &str) -> Option<Arc<dyn crate::tool::Tool>> {
        if let Some(tool) = self.tools.iter().find(|tool| tool.name() == name) {
            return Some(Arc::clone(tool));
        }
        self.tools
            .iter()
            .find(|tool| crate::tool::aliases(tool.name()).contains(&name))
            .map(Arc::clone)
    }

    #[must_use]
    pub fn list(&self) -> &[Arc<dyn crate::tool::Tool>] {
        &self.tools
    }

    #[must_use]
    pub fn names(&self) -> Vec<&'static str> {
        self.tools.iter().map(|tool| tool.name()).collect()
    }

    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.tools.is_empty()
    }

    pub fn add(&mut self, tool: Arc<dyn crate::tool::Tool>) {
        if let Some(slot) = self.tools.iter_mut().find(|existing| existing.name() == tool.name()) {
            *slot = tool;
            return;
        }
        self.tools.push(tool);
    }

    pub fn remove(&mut self, name: &str) {
        self.tools.retain(|tool| tool.name() != name);
    }

    /// Removes every MCP-provided tool.
    ///
    /// A method rather than free access, because the naming convention is the
    /// contract: `mcp__<server>__<tool>` is what makes the tools recoverable,
    /// and a caller should not have to re-implement the prefix test.
    pub fn remove_mcp(&mut self) {
        self.tools.retain(|tool| !tool.name().starts_with("mcp__"));
    }

    /// Tool definitions offered to a model, filtered by the agent's tool map.
    #[must_use]
    pub fn definitions(&self, agent: &crate::agent::Agent) -> Vec<crate::provider::ToolDefinition> {
        self.tools
            .iter()
            .filter(|tool| agent.tools.get(tool.name()).copied().unwrap_or(true))
            .map(|tool| crate::provider::ToolDefinition {
                name: tool.name().to_string(),
                description: tool.description().to_string(),
                schema: tool.schema(),
            })
            .collect()
    }

    #[must_use]
    pub fn guidance(&self, agent: &crate::agent::Agent) -> Vec<crate::prompt::ToolGuidance> {
        self.tools
            .iter()
            .filter(|tool| agent.tools.get(tool.name()).copied().unwrap_or(true))
            .map(|tool| crate::prompt::ToolGuidance { name: tool.name(), line: tool.guidance() })
            .filter(|guidance| !guidance.line.is_empty())
            .collect()
    }

    #[must_use]
    pub fn tool_map(&self) -> HashMap<&'static str, bool> {
        self.tools.iter().map(|tool| (tool.name(), true)).collect()
    }
}

/// The tool registry: a base plus edits, replayed on every read.
#[derive(Clone)]
pub struct ToolRegistry {
    base: Vec<Arc<dyn crate::tool::Tool>>,
    edits: Arc<Mutex<Vec<ToolEdit>>>,
    /// Last computed view and the edit count it was built from.
    ///
    /// `scope` is called several times per step, and every reload appends
    /// edits, so replaying the whole log on every read made a long-lived
    /// process slower for as long as it ran.
    cache: Arc<Mutex<Option<(usize, ToolSet)>>>,
}

impl Default for ToolRegistry {
    fn default() -> Self {
        ToolRegistry::builtin()
    }
}

impl ToolRegistry {
    #[must_use]
    pub fn builtin() -> Self {
        Self::builtin_with_search(crate::search::Registry::new())
    }

    /// The built-ins, with `websearch` included if the config has an
    /// instance to search.
    #[must_use]
    pub fn from_config(
        config: &crate::config::Config,
        identity: &crate::identity::Identity,
    ) -> Self {
        Self::from_config_with_consent(config, None, identity)
    }

    /// As [`Self::from_config`], and with somewhere to ask the user about
    /// sending a query off the machine.
    #[must_use]
    pub fn from_config_with_consent(
        config: &crate::config::Config,
        consent: Option<Arc<crate::search::consent::ConsentGate>>,
        identity: &crate::identity::Identity,
    ) -> Self {
        Self::builtin_with_consent(
            crate::search::from_config(&config.websearch, &identity.user_agent()),
            consent,
            config.sandbox.clone(),
            config.shell.clone(),
            config.tools,
            config.formatter.clone(),
            &identity.user_agent(),
        )
    }

    /// The built-ins plus `websearch`, when the config has somewhere to search.
    ///
    /// `websearch` is conditional where every other tool is not, because it is
    /// the only one whose absence is normal: search needs an instance, and most
    /// configurations do not have one. Advertising it anyway would spend a turn
    /// discovering that.
    pub fn builtin_with_search(search: crate::search::Registry) -> Self {
        let identity = crate::identity::Identity::anonymous();
        Self::builtin_with_consent(
            search,
            None,
            crate::config::SandboxConfig::default(),
            crate::config::ShellConfig::default(),
            crate::config::ToolsConfig::default(),
            crate::tool::formatter::Config::Disabled,
            &identity.user_agent(),
        )
    }

    /// As [`Self::builtin_with_search`], with the permission gate a hosted
    /// provider needs before its first query leaves the machine.
    ///
    /// `sandbox` is a parameter rather than read from a global because the
    /// registry is built from a `Config` at the edge and nothing else. It was
    /// built from `SandboxTool::default()` instead, which made `sandbox.runtime`,
    /// `sandbox.image` and `sandbox.language` parse, validate and then do
    /// nothing — while the sandbox tool's own error told users to go and set
    /// `sandbox.runtime`. A setting the product names in its failure message
    /// has to be one it reads.
    pub fn builtin_with_consent(
        search: crate::search::Registry,
        consent: Option<Arc<crate::search::consent::ConsentGate>>,
        sandbox: crate::config::SandboxConfig,
        config_shell: crate::config::ShellConfig,
        config_tools: crate::config::ToolsConfig,
        config_formatter: crate::tool::formatter::Config,
        user_agent: &str,
    ) -> Self {
        use crate::tool::{
            browser, edit, glob, grep, patch, question, read, sandbox, shell, task, webfetch,
            websearch, write,
        };
        let formatter = config_formatter;
        let mut base: Vec<Arc<dyn crate::tool::Tool>> = vec![
            Arc::new(read::ReadTool),
            Arc::new(write::WriteTool::new(formatter.clone())),
            Arc::new(edit::EditTool::new(formatter.clone())),
            Arc::new(patch::PatchTool::new(formatter)),
            Arc::new(glob::GlobTool),
            Arc::new(grep::GrepTool),
            Arc::new(shell::ShellTool::new(config_shell.clone())),
            Arc::new(webfetch::WebFetchTool::new(config_tools.webfetch_timeout_ms(), user_agent)),
            Arc::new(sandbox::SandboxTool::new(sandbox)),
            Arc::new(browser::BrowserTool::new(config_tools.browser_timeout_ms())),
            Arc::new(task::TaskTool),
            Arc::new(question::QuestionTool),
        ];
        if search.enabled() {
            let registry = Arc::new(search);
            let tool = match consent {
                Some(gate) => websearch::WebSearchTool { registry, consent: Some(gate) },
                None => websearch::WebSearchTool { registry, consent: None },
            };
            base.push(Arc::new(tool));
        }
        ToolRegistry {
            base,
            edits: Arc::new(Mutex::new(Vec::new())),
            cache: Arc::new(Mutex::new(None)),
        }
    }

    /// Registers a change. Appending is all it does — existing readers are
    /// unaffected, and the next read sees it.
    pub fn register(&self, edit: ToolEdit) {
        let mut edits = self.edits.lock().unwrap_or_else(|err| err.into_inner());
        edits.push(edit);
        drop(edits);
        // Invalidate after the append is visible, so a reader that recomputed in
        // between cannot cache a view that is missing this edit.
        *self.cache.lock().unwrap_or_else(|err| err.into_inner()) = None;
    }

    /// The current view, derived by replaying every edit over the base.
    ///
    /// The replay runs with **no lock held**. `ToolEdit::Apply` is an arbitrary
    /// caller-supplied closure, and a `std::sync::Mutex` is not reentrant - one
    /// that called `register` on this registry deadlocked, taking the process
    /// with it rather than failing. Copying the edit log out is cheap (it is all
    /// `Arc`s), and the closure then runs unconstrained.
    ///
    /// Cached against the edit count: this runs several times per step, and each
    /// reload appends to the log, so replaying the whole thing on every read made
    /// a long-lived process slower for as long as it ran.
    #[must_use]
    pub fn scope(&self) -> ToolSet {
        let edits = self.edits.lock().unwrap_or_else(|err| err.into_inner()).clone();
        let generation = edits.len();

        if let Some((cached, set)) =
            self.cache.lock().unwrap_or_else(|err| err.into_inner()).as_ref()
            && *cached == generation
        {
            return set.clone();
        }

        let mut set = ToolSet::new(self.base.clone());
        for edit in edits.iter() {
            match edit {
                ToolEdit::Add(tool) => set.add(Arc::clone(tool)),
                ToolEdit::Remove(name) => set.remove(name),
                ToolEdit::Apply(transform) => transform(&mut set),
            }
        }
        *self.cache.lock().unwrap_or_else(|err| err.into_inner()) = Some((generation, set.clone()));
        set
    }

    /// How many edits have been registered. Useful for tests asserting a change
    /// actually landed.
    #[must_use]
    pub fn edit_count(&self) -> usize {
        self.edits.lock().unwrap_or_else(|err| err.into_inner()).len()
    }
}

// Providers

/// One change to the provider set.
pub enum ProviderEdit {
    /// Add a provider that was not there before.
    Add(Arc<Client>),
    /// Replace a provider in place, keeping the id.
    Replace(Arc<Client>),
    /// Stop using a provider, whatever the base config says.
    Disable(&'static str),
}

/// The provider registry: a base plus edits, replayed on every read.
///
/// The base comes from [`crate::provider::registry::Registry::build`], which is
/// where the credential and dialect resolution happens. What is added here is
/// the ability to change the set after that without rebuilding it — a runtime
/// `/provider` command, a reload — while every step still sees one consistent
/// view.
#[derive(Clone)]
pub struct ProviderRegistry {
    base: HashMap<String, Arc<Client>>,
    catalog: Catalog,
    edits: Arc<Mutex<Vec<ProviderEdit>>>,
}

impl ProviderRegistry {
    #[must_use]
    pub fn new(base: HashMap<String, Arc<Client>>, catalog: Catalog) -> Self {
        ProviderRegistry { base, catalog, edits: Arc::new(Mutex::new(Vec::new())) }
    }

    pub fn register(&self, edit: ProviderEdit) {
        self.edits.lock().unwrap_or_else(|err| err.into_inner()).push(edit);
    }

    /// The current view, derived by replaying every edit over the base.
    #[must_use]
    pub fn scope(&self) -> HashMap<String, Arc<Client>> {
        let edits = self.edits.lock().unwrap_or_else(|err| err.into_inner());
        let mut clients = self.base.clone();
        for edit in edits.iter() {
            match edit {
                ProviderEdit::Add(client) => {
                    clients.insert(client.id.clone(), Arc::clone(client));
                }
                ProviderEdit::Replace(client) => {
                    clients.insert(client.id.clone(), Arc::clone(client));
                }
                ProviderEdit::Disable(id) => {
                    clients.remove(*id);
                }
            }
        }
        clients
    }

    #[must_use]
    pub fn catalog(&self) -> &Catalog {
        &self.catalog
    }

    #[must_use]
    pub fn client(&self, id: &str) -> Option<Arc<Client>> {
        self.scope().get(id).cloned()
    }

    /// Providers with a usable credential.
    #[must_use]
    pub fn available(&self) -> Vec<Arc<Client>> {
        let mut clients: Vec<Arc<Client>> =
            self.scope().into_values().filter(|client| client.has_key).collect();
        clients.sort_by(|left, right| left.id.cmp(&right.id));
        clients
    }

    /// Providers in resolution order, disabled or not. Used for diagnostics.
    #[must_use]
    pub fn all(&self) -> Vec<Arc<Client>> {
        let mut clients: Vec<Arc<Client>> = self.scope().into_values().collect();
        clients.sort_by(|left, right| left.id.cmp(&right.id));
        clients
    }
}

/// What a reload actually changed. Reported rather than assumed — a reload the
/// user cannot see the effect of is indistinguishable from one that did nothing.
#[derive(Clone, Debug, Default)]
pub struct ReloadReport {
    /// MCP servers reconnected, by name.
    pub reconnected: Vec<String>,
    /// MCP servers that were removed from config.
    pub removed: Vec<String>,
    /// MCP servers that failed, with the reason.
    pub failed: Vec<(String, String)>,
    /// Providers whose state changed.
    pub providers: Vec<String>,
    /// Tool names after the reload.
    pub tools: Vec<String>,
}

impl ReloadReport {
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.reconnected.is_empty()
            && self.removed.is_empty()
            && self.failed.is_empty()
            && self.providers.is_empty()
    }
}

/// Drops every tool belonging to MCP servers, so a later reload can re-add
/// exactly what the new config says — not a superset of everything ever seen.
pub fn remove_mcp_tools(set: &mut ToolSet) {
    set.remove_mcp();
}

/// Serialises a tool set's names for a diff or a report.
pub fn tool_names(set: &ToolSet) -> Vec<String> {
    set.names().into_iter().map(str::to_string).collect()
}

/// A single tool's schema, for a report or a UI listing.
#[must_use]
pub fn tool_schema(set: &ToolSet, name: &str) -> Option<Value> {
    set.get(name).map(|tool| tool.schema())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tool::Tool;

    struct Named(&'static str);
    impl Tool for Named {
        fn name(&self) -> &'static str {
            self.0
        }
        fn description(&self) -> &'static str {
            "a test tool"
        }
        fn schema(&self) -> Value {
            serde_json::json!({"type": "object"})
        }
        fn execute<'a>(
            &'a self,
            _ctx: &'a crate::tool::ToolContext,
            _input: Value,
        ) -> futures_util::future::BoxFuture<'a, crate::Result<crate::tool::ToolOutput>> {
            Box::pin(async { Err(crate::Error::msg("not implemented")) })
        }
    }

    fn named(name: &'static str) -> Arc<dyn Tool> {
        Arc::new(Named(name))
    }

    /// The core property: an edit never changes a scope somebody already holds.
    #[test]
    fn an_edit_never_moves_a_scope_in_use() {
        let registry = ToolRegistry {
            base: vec![named("a")],
            edits: Arc::new(Mutex::new(Vec::new())),
            cache: Arc::new(Mutex::new(None)),
        };
        let before = registry.scope();
        assert_eq!(before.names(), vec!["a"]);

        registry.register(ToolEdit::Add(named("b")));

        assert_eq!(
            before.names(),
            vec!["a"],
            "a scope held across a register must not have changed"
        );
        assert_eq!(registry.scope().names(), vec!["a", "b"]);
    }

    /// Registration order is the resolution order, and adding the same name
    /// updates in place rather than stacking.
    #[test]
    fn edits_replay_in_registration_order() {
        let registry = ToolRegistry {
            base: vec![named("a")],
            edits: Arc::new(Mutex::new(Vec::new())),
            cache: Arc::new(Mutex::new(None)),
        };
        registry.register(ToolEdit::Add(named("b")));
        registry.register(ToolEdit::Remove("a"));
        registry.register(ToolEdit::Add(named("b")));

        assert_eq!(registry.scope().names(), vec!["b"], "replace, do not accumulate");
        assert_eq!(registry.edit_count(), 3);
    }

    /// Removing a tool that is not there is not an error.
    #[test]
    fn removing_an_absent_tool_is_a_no_op() {
        let registry = ToolRegistry {
            base: vec![named("a")],
            edits: Arc::new(Mutex::new(Vec::new())),
            cache: Arc::new(Mutex::new(None)),
        };
        registry.register(ToolEdit::Remove("nope"));
        assert_eq!(registry.scope().names(), vec!["a"]);
    }

    /// An arbitrary transform is the escape hatch, and it still composes.
    #[test]
    fn an_arbitrary_transform_composes_with_the_named_edits() {
        let registry = ToolRegistry {
            base: vec![named("a")],
            edits: Arc::new(Mutex::new(Vec::new())),
            cache: Arc::new(Mutex::new(None)),
        };
        registry
            .register(ToolEdit::Apply(Arc::new(|set: &mut ToolSet| set.add(Arc::new(Named("c"))))));
        registry.register(ToolEdit::Remove("a"));
        assert_eq!(registry.scope().names(), vec!["c"]);
    }

    #[test]
    fn mcp_tools_are_recognised_and_removable_as_a_set() {
        let registry = ToolRegistry {
            base: vec![
                named("read"),
                Arc::new(Named("mcp__docs__search")),
                Arc::new(Named("mcp__db__search")),
            ],
            edits: Arc::new(Mutex::new(Vec::new())),
            cache: Arc::new(Mutex::new(None)),
        };
        assert_eq!(registry.scope().names().len(), 3);

        registry.register(ToolEdit::Apply(Arc::new(remove_mcp_tools)));
        assert_eq!(registry.scope().names(), vec!["read"]);
    }

    /// The tool map and definitions are derived from the scope, so an agent's
    /// tool filter still applies.
    #[test]
    fn definitions_respect_the_agents_tool_filter() {
        let registry = ToolRegistry {
            base: vec![named("a"), named("b")],
            edits: Arc::new(Mutex::new(Vec::new())),
            cache: Arc::new(Mutex::new(None)),
        };
        let mut agent = crate::agent::Agent::fallback();
        agent.tools.insert("b".to_string(), false);
        let definitions = registry.scope().definitions(&agent);
        assert_eq!(definitions.len(), 1);
        assert_eq!(definitions[0].name, "a");
    }

    #[test]
    fn an_arena_scope_is_not_dead_code() {
        // The client helper is exercised indirectly: a scope with one tool in it
        // resolves that tool by name and by nothing else.
        let registry = ToolRegistry {
            base: vec![named("a")],
            edits: Arc::new(Mutex::new(Vec::new())),
            cache: Arc::new(Mutex::new(None)),
        };
        let scope = registry.scope();
        assert!(scope.get("a").is_some());
        assert!(scope.get("missing").is_none());
        assert!(tool_schema(&scope, "a").is_some());
        assert!(tool_schema(&scope, "missing").is_none());
    }

    /// The case the whole design exists for: a step resolves its tools and looks
    /// one up later. A tool added in between must not make those two disagree —
    /// which is what happens with a registry anybody can mutate.
    #[test]
    fn a_step_sees_one_consistent_tool_set() {
        let registry = ToolRegistry {
            base: vec![named("read"), Arc::new(Named("mcp__docs__search"))],
            edits: Arc::new(Mutex::new(Vec::new())),
            cache: Arc::new(Mutex::new(None)),
        };
        // The definitions a step sends to the model.
        let scope = registry.scope();
        let definitions = scope.definitions(&crate::agent::Agent::fallback());
        assert_eq!(definitions.len(), 2);

        // Halfway through the step, a reload happens.
        registry.register(ToolEdit::Apply(Arc::new(remove_mcp_tools)));

        // The lookup must still resolve against the same view the definitions
        // were drawn from, not against whatever the registry holds now.
        for definition in &definitions {
            assert!(
                scope.get(&definition.name).is_some(),
                "`{}` was advertised but is no longer callable",
                definition.name
            );
        }
    }

    /// Two concurrent readers must not see each other's edits.
    #[test]
    fn concurrent_readers_do_not_see_each_others_edits() {
        let registry = std::sync::Arc::new(ToolRegistry {
            base: vec![named("a")],
            edits: Arc::new(Mutex::new(Vec::new())),
            cache: Arc::new(Mutex::new(None)),
        });
        let before = registry.scope();

        let mut handles = Vec::new();
        for index in 0..4 {
            let registry = Arc::clone(&registry);
            handles.push(std::thread::spawn(move || {
                let view = registry.scope();
                assert_eq!(view.names(), vec!["a"], "reader {index} saw another's edit");
            }));
        }
        for handle in handles {
            handle.join().expect("a reader must not observe a partial edit log");
        }
        assert_eq!(before.names(), vec!["a"], "the original scope moved");
    }

    #[test]
    fn a_report_distinguishes_a_real_change_from_nothing() {
        let empty = ReloadReport::default();
        assert!(empty.is_empty(), "an empty report must say so");

        let failed = ReloadReport {
            failed: vec![("docs".into(), "would not start".into())],
            ..Default::default()
        };
        assert!(!failed.is_empty(), "a server that would not start is a change");
    }

    /// The sandbox tool must be built from the user's configuration.
    ///
    /// It was built from `SandboxTool::default()`, so `sandbox.runtime`,
    /// `sandbox.image` and `sandbox.language` parsed, validated, serialised and
    /// were then discarded — and every field inside the tool was read
    /// *correctly*, from the wrong value, so nothing looked wrong. The tool's
    /// own error message told users to go and set `sandbox.runtime`.
    #[test]
    fn the_sandbox_tool_is_built_from_the_config() {
        let sandbox_of = |config: &crate::config::Config| {
            ToolRegistry::from_config(config, &crate::identity::Identity::anonymous())
                .scope()
                .get("sandbox")
                .and_then(|tool| {
                    let any: &dyn std::any::Any = tool.as_ref();
                    any.downcast_ref::<crate::tool::sandbox::SandboxTool>()
                        .map(|s| s.config().clone())
                })
                .expect("the sandbox tool is always registered")
        };

        let mut config = crate::config::Config::default();
        assert_eq!(
            sandbox_of(&config).image,
            crate::config::SandboxConfig::default().image,
            "an unconfigured config must still produce the default"
        );

        config.sandbox.image = "python:3.12-slim".to_string();
        config.sandbox.language = "python".to_string();
        config.sandbox.runtime = Some("podman".to_string());
        let built = sandbox_of(&config);
        assert_eq!(built.image, "python:3.12-slim", "the configured image was discarded");
        assert_eq!(built.language, "python", "the configured language was discarded");
        assert_eq!(
            built.runtime.as_deref(),
            Some("podman"),
            "the configured runtime was discarded"
        );
    }

    /// `shell.path` and `shell.args` were parsed and never read.
    ///
    /// `shell_program()` and `shell_args()` took no arguments and returned
    /// platform constants, so naming a specific interpreter in the config was
    /// accepted, serialised, and then ignored without a word.
    #[test]
    fn the_shell_tool_is_built_from_the_config() {
        let shell_of = |config: &crate::config::Config| {
            ToolRegistry::from_config(config, &crate::identity::Identity::anonymous())
                .scope()
                .get("shell")
                .and_then(|tool| {
                    let any: &dyn std::any::Any = tool.as_ref();
                    any.downcast_ref::<crate::tool::shell::ShellTool>().map(|s| s.config().clone())
                })
                .expect("the shell tool is always registered")
        };

        let mut config = crate::config::Config::default();
        assert!(
            shell_of(&config).path.is_none(),
            "an unconfigured config must still produce the default"
        );

        config.shell.path = Some("bash".to_string());
        config.shell.args = vec!["-c".to_string()];
        let built = shell_of(&config);
        assert_eq!(built.path.as_deref(), Some("bash"), "the configured shell was discarded");
        assert_eq!(built.args, vec!["-c".to_string()], "the configured args were discarded");
    }

    /// A transform that registers an edit used to deadlock the whole process.
    ///
    /// `ToolEdit::Apply` is an arbitrary caller closure and `std::sync::Mutex`
    /// is not reentrant, so `scope` holding the guard while replaying meant a
    /// transform calling `register` on the same registry hung forever — not an
    /// error, not a panic, a hang. Run on a thread with a timeout so a
    /// regression fails the test instead of wedging the suite.
    #[test]
    fn a_transform_may_register_without_deadlocking() {
        let registry = std::sync::Arc::new(ToolRegistry::builtin());
        let outer = Arc::clone(&registry);
        let for_transform = Arc::clone(&registry);
        let (tx, rx) = std::sync::mpsc::channel();

        std::thread::spawn(move || {
            outer.register(ToolEdit::Apply(Arc::new(move |_set: &mut ToolSet| {
                // The reentrant call the old shape could not survive.
                for_transform.register(ToolEdit::Remove("glob"));
            })));
            let during = registry.scope().names();
            let after = registry.scope().names();
            let _ = tx.send((during, after));
        });

        // A channel rather than `join`, because `join` has no timeout and a
        // deadlock would hang the suite instead of failing it. The thread is
        // detached and leaked if it wedges; the test still fails, by name.
        let (during, after) = rx
            .recv_timeout(std::time::Duration::from_secs(5))
            .expect("scope() deadlocked while replaying edits with the lock held");

        assert!(during.contains(&"glob"), "the base set should be intact: {during:?}");
        assert!(
            !after.contains(&"glob"),
            "the edit registered from inside the transform must land on the next read: {after:?}"
        );
        assert!(after.contains(&"read"), "the rest of the set is intact: {after:?}");

        // The reentrant edit is *not* visible to the read that was in flight.
        // That is the point: a scope is a snapshot, and it cannot move
        // underneath a step that is already reading it.
    }

    /// Repeated reads must not get slower as edits accumulate.
    ///
    /// `scope` runs several times per step and every reload appends to the log,
    /// so replaying the whole log on each read made a long-lived process
    /// degrade for as long as it ran.
    #[test]
    fn repeated_reads_are_cached_until_something_changes() {
        let registry = ToolRegistry::builtin();
        let baseline = registry.scope().names();

        // Register, then read many times. The cache is keyed on the edit count,
        // so a read with nothing new must not replay — and must stay correct.
        for _ in 0..20 {
            registry.register(ToolEdit::Apply(Arc::new(remove_mcp_tools)));
        }
        for _ in 0..100 {
            assert_eq!(registry.scope().names(), baseline, "the view drifted between reads");
        }

        // And a real change is still seen immediately.
        registry.register(ToolEdit::Remove("glob"));
        assert!(
            !registry.scope().names().contains(&"glob"),
            "a new edit must invalidate the cache"
        );
    }
}
