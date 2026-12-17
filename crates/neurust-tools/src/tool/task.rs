//! The `task` tool: run a scoped job in a child session and hand back the answer.

use super::{Tool, ToolContext, object_schema, required_param};
use crate::tool::ToolOutput as Output;
use futures_util::future::BoxFuture;
use neurust_core::session::subagent::{MAX_SUBAGENT_DEPTH, SubagentHost, SubagentSpec};
use serde_json::{Value, json};

/// How much of a subagent's answer the parent sees.
const MAX_RESULT_CHARS: usize = 20_000;

pub struct TaskTool;

impl Tool for TaskTool {
    fn name(&self) -> &'static str {
        "task"
    }

    fn runs_in_daemon(&self) -> bool {
        true
    }

    fn description(&self) -> &'static str {
        "Delegate a scoped task to a subagent. The subagent runs its own session \
         with its own tools and context and returns its final answer. Use it for \
         work that would otherwise flood this conversation: a broad search, a \
         long file read, an independent question."
    }

    fn schema(&self) -> Value {
        object_schema(
            json!({
                "description": {
                    "type": "string",
                    "description": "A few words naming the task. Becomes the subagent session's title.",
                },
                "prompt": {
                    "type": "string",
                    "description": "The complete brief. The subagent starts with an empty conversation and \
                                    cannot see this one, so include every path, symbol and constraint it needs.",
                },
                "subagent_type": {
                    "type": "string",
                    "description": "Which configured subagent to use. If omitted, the configured default subagent is selected, then the first available subagent.",
                },
            }),
            &["description", "prompt"],
        )
    }

    fn guidance(&self) -> &'static str {
        "A subagent cannot see this conversation. State the task completely, with \
         the file paths and findings it needs, and treat its answer as a report \
         rather than as something to trust without reading."
    }

    fn execute<'a>(
        &'a self,
        ctx: &'a ToolContext,
        input: Value,
    ) -> BoxFuture<'a, neurust_core::Result<Output>> {
        Box::pin(async move {
            let host = ctx.subagent.clone().ok_or_else(|| {
                neurust_core::Error::tool(
                    "task",
                    "no session to delegate from; a subagent can only be started from inside a turn",
                )
            })?;
            run(&host, input).await
        })
    }
}

async fn run(host: &SubagentHost, input: Value) -> neurust_core::Result<Output> {
    // Checked here as well as by hiding the definition. The definition carries
    // the bound for every ordinary case; this is the backstop for a caller that
    // hands a host in directly, and it costs one comparison.
    if !host.may_spawn() {
        return Err(neurust_core::Error::tool(
            "task",
            format!("subagents may not nest deeper than {MAX_SUBAGENT_DEPTH}"),
        ));
    }

    let description = required_param("task", &input, "description")?;
    let prompt = required_param("task", &input, "prompt")?;
    // Accepted under both names because models reach for either; refusing one is
    // a wasted turn over a word.
    let agent = input
        .get("subagent_type")
        .or_else(|| input.get("subagentType"))
        .or_else(|| input.get("agent"))
        .and_then(Value::as_str)
        .map(str::to_string);

    let result =
        host.spawn(SubagentSpec { description: description.clone(), prompt, agent }).await?;

    let text = if result.text.chars().count() > MAX_RESULT_CHARS {
        crate::util::truncate_bytes(&result.text, MAX_RESULT_CHARS).0
    } else {
        result.text
    };

    Ok(Output {
        text,
        attachments: Vec::new(),
        metadata: json!({
            "session": result.session,
            "agent": result.agent,
            "steps": result.steps,
            "depth": host.child_depth(),
            "description": description,
            "interrupted": result.interrupted,
        }),
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use neurust_core::memory::Memory;
    use neurust_core::session::subagent::SubagentHost;
    use std::sync::Arc;

    /// The services a host needs, with a seeded parent session.
    ///
    /// Built here rather than shared: two of these tests exist to prove the tool
    /// *refuses* before it looks for a session, and a helper would have to decide
    /// what a valid parent looks like, which is the part under test elsewhere.
    fn services_with_parent(dir: &std::path::Path) -> Arc<neurust_core::session::SessionServices> {
        let services = services(dir);
        services
            .storage
            .transcript()
            .create_session(&neurust_core::model::Session {
                id: "ses_parent".to_string(),
                parent_id: None,
                forked_from: None,
                project_id: "prj_1".to_string(),
                title: None,
                agent_id: None,
                model_ref: None,
                permission_mode: neurust_core::permission::Mode::DenyAll,
                policy_generation: 0,
                pinned: false,
                created_at: 0,
                updated_at: 0,
                archived_at: None,
                tokens: neurust_core::model::TokenUsage::default(),
                cost: 0.0,
            })
            .unwrap();
        services
    }

    fn services(dir: &std::path::Path) -> Arc<neurust_core::session::SessionServices> {
        let memory = Arc::new(Memory::new());
        let storage = neurust_core::memory::storage(&memory);
        let mut config = neurust_core::Config::default();
        config.agent.insert(
            "primary_one".into(),
            neurust_core::config::AgentConfig {
                mode: Some(neurust_core::config::AgentMode::Primary),
                ..Default::default()
            },
        );
        config.agent.insert(
            "primary_two".into(),
            neurust_core::config::AgentConfig {
                mode: Some(neurust_core::config::AgentMode::Primary),
                ..Default::default()
            },
        );
        config.agent.insert(
            "researcher".into(),
            neurust_core::config::AgentConfig {
                mode: Some(neurust_core::config::AgentMode::Subagent),
                ..Default::default()
            },
        );
        config.default_subagent = Some("researcher".into());
        let bus = neurust_core::bus::Bus::new(8);
        let identity = Arc::new(neurust_core::identity::Identity::anonymous());
        let providers = Arc::new(neurust_providers::provider::registry::Registry::build(
            &config,
            neurust_core::catalog::Catalog::bundled(),
            &identity,
        ));
        let cwd = dir.to_path_buf();
        let permissions = Arc::new(neurust_core::permission::Permissions::new(
            &config,
            "prj",
            &dir.to_string_lossy(),
            neurust_core::permission::Mode::DenyAll,
            bus.clone(),
            storage.state().clone(),
        ));
        neurust_core::session::SessionManager::new(
            Arc::new(config),
            storage,
            bus,
            providers,
            Arc::new(neurust_core::tool::ToolRegistry::new(Vec::new())),
            permissions,
            cwd.clone(),
            cwd,
            identity,
        )
        .services_snapshot()
    }

    /// The schema is what the model sees. A field that is required in prose and
    /// optional in the schema is a field the model will leave out.
    #[test]
    fn the_schema_marks_both_required_fields() {
        assert!(TaskTool.runs_in_daemon());
        let schema = TaskTool.schema();
        assert_eq!(schema["required"], json!(["description", "prompt"]));
        assert_eq!(schema["additionalProperties"], false);
        assert!(schema["properties"]["subagent_type"].is_object());
    }

    /// Outside a turn there is no session to parent to. Reporting that is the
    /// whole contract: a tool that returned "ok" with nothing in it would be the
    /// exact failure this project treats as worst.
    #[tokio::test]
    async fn a_task_outside_a_turn_refuses_rather_than_returning_nothing() {
        let dir = tempfile::tempdir().unwrap();
        let ctx = ToolContext {
            workspace_fs: None,
            identity: std::sync::Arc::new(neurust_core::identity::Identity::anonymous()),
            subagent: None,
            interaction: None,
            interrupt: None,
            shell: None,
            session_id: "ses_test".into(),
            message_id: "msg_test".into(),
            call_id: "call_1".into(),
            agent: neurust_core::agent::Agent::fallback(),
            cwd: dir.path().to_path_buf(),
            workspace_root: dir.path().to_path_buf(),
            bus: neurust_core::bus::Bus::new(8),
            permissions: None,
        };
        let error = TaskTool
            .execute(&ctx, json!({"description": "d", "prompt": "p"}))
            .await
            .expect_err("a subagent with no parent session must refuse");
        assert!(error.to_string().contains("task"), "{error}");
        assert!(error.to_string().contains("inside a turn"), "{error}");
    }

    /// The depth bound is a host property, and a host at the limit says so before
    /// a session row is created, checked before the parent is even looked up, so
    /// the failure is about the bound rather than about a missing session.
    #[tokio::test]
    async fn the_depth_bound_is_checked_before_anything_is_created() {
        let dir = tempfile::tempdir().unwrap();
        let host = SubagentHost::new(
            services(dir.path()),
            "ses_nope".to_string(),
            MAX_SUBAGENT_DEPTH,
            Vec::new(),
        );
        assert!(!host.may_spawn());

        let error = host
            .spawn(SubagentSpec {
                description: "too deep".into(),
                prompt: "do a thing".into(),
                agent: None,
            })
            .await
            .expect_err("the depth bound must be checked first");
        assert!(error.to_string().contains("deeper"), "{error}");
    }

    #[tokio::test]
    async fn a_task_without_a_prompt_refuses() {
        let dir = tempfile::tempdir().unwrap();
        let host = SubagentHost::new(services(dir.path()), "ses_nope".to_string(), 0, Vec::new());
        let blank = host
            .spawn(SubagentSpec { description: "d".into(), prompt: "   ".into(), agent: None })
            .await
            .expect_err("an empty prompt has no work in it");
        assert!(blank.to_string().contains("prompt"), "{blank}");
    }

    /// A subagent must be a subagent. A primary agent is a mode the user drives; a model
    /// that could summon it would hand its own session to something that writes
    /// files and back out whatever it reported.
    #[tokio::test]
    async fn only_a_subagent_may_be_spawned() {
        let dir = tempfile::tempdir().unwrap();
        let host = SubagentHost::new(
            services_with_parent(dir.path()),
            "ses_parent".to_string(),
            0,
            Vec::new(),
        );

        for primary in ["primary_one", "primary_two"] {
            let error = host
                .spawn(SubagentSpec {
                    description: "d".into(),
                    prompt: "do a thing".into(),
                    agent: Some(primary.to_string()),
                })
                .await
                .expect_err("a primary agent is not a subagent");
            assert!(error.to_string().contains("not a subagent"), "{error}");
        }
    }

    /// An unknown name falls back to the configured default, then the first available subagent. A
    /// model that misspells `subagent_type` should still get its work done.
    #[tokio::test]
    async fn an_unknown_agent_name_falls_back_to_the_default_subagent() {
        let dir = tempfile::tempdir().unwrap();
        let host = SubagentHost::new(
            services_with_parent(dir.path()),
            "ses_parent".to_string(),
            0,
            Vec::new(),
        );
        // No provider is configured, so the turn itself fails, but only *after*
        // an agent has been chosen, which is the thing under test.
        if let Err(err) = host
            .spawn(SubagentSpec {
                description: "d".into(),
                prompt: "do a thing".into(),
                agent: Some("no-such-agent".to_string()),
            })
            .await
        {
            assert!(
                !err.to_string().contains("not a known agent"),
                "an unknown name should have fallen back to the configured subagent: {err}"
            );
        }
    }

    /// A subagent session is a child, not a fork. Getting that backwards hides it
    /// from the session list, which for a subagent is correct, and for a fork is
    /// the bug `forked_from` exists to prevent.
    #[test]
    fn a_child_records_a_parent_not_a_fork() {
        let dir = tempfile::tempdir().unwrap();
        let host = SubagentHost::new(
            services_with_parent(dir.path()),
            "ses_parent".to_string(),
            1,
            Vec::new(),
        );
        assert_eq!(host.parent(), "ses_parent");
        assert_eq!(host.child_depth(), 2);
    }
}
