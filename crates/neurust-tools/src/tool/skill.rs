//! The `skill` tool: loads one skill's body on demand.
//!
//! The catalog in the system prompt names every skill and costs a line each;
//! this turns a line into instructions.
//!
//! ## Why it carries no permission gate
//!
//! It reads a markdown file the harness discovered at startup, from a directory
//! the user's configuration points at. There is no file the user did not put
//! there, and the read is not visible outside the turn. A prompt in front of
//! every skill load would be answered `a` without being read. Compare
//! [`crate::tool::question`], which opted out for the same reason.
//!
//! ## Why it declares no boundary path
//!
//! [`Tool::boundary_path`] returning `None` is a decision, not an omission. This
//! tool takes a skill id, not a path; the harness chooses the path from its own
//! discovery roots, never the model. There is nothing for a workspace boundary
//! to check.

use crate::tool::{Tool, ToolContext, ToolOutput, object_schema, required_param};
use futures_util::future::BoxFuture;
use neurust_core::error::{Error, Result};
use neurust_core::skill::Skill;
use serde_json::{Value, json};

pub struct SkillTool {
    /// A plain `Vec`, not an `Arc`: the registry already holds the tool itself
    /// behind an `Arc<dyn Tool>`, so a second one here is a refcount over a
    /// buffer nobody mutates.
    skills: Vec<Skill>,
}

impl SkillTool {
    #[must_use]
    pub fn new(skills: Vec<Skill>) -> Self {
        SkillTool { skills }
    }

    /// The skills this tool can load, for a listing or a picker.
    #[must_use]
    pub fn skills(&self) -> &[Skill] {
        &self.skills
    }

    fn find(&self, name: &str) -> Option<&Skill> {
        self.skills.iter().find(|skill| skill.name == name)
    }
}

impl Tool for SkillTool {
    fn name(&self) -> &'static str {
        "skill"
    }

    /// Skill bodies were loaded by the daemon at workspace startup. Resolving
    /// an id only selects that immutable in-memory value; it performs no file
    /// access or process launch during a tool call.
    fn runs_in_daemon(&self) -> bool {
        true
    }

    fn network_access(
        &self,
        _ctx: &ToolContext,
        _input: &Value,
    ) -> neurust_core::tool::NetworkAccess {
        neurust_core::tool::NetworkAccess::None
    }

    fn description(&self) -> &'static str {
        "Load a skill's full instructions. Skills are listed in the system prompt with \
         what they are for; call this when one matches the task, and call only that one. \
         Prefer your own judgement over loading several."
    }

    fn schema(&self) -> Value {
        object_schema(
            json!({
                "id": {
                    "type": "string",
                    "description": "The skill's name, exactly as listed in the system prompt."
                }
            }),
            &["id"],
        )
    }

    fn requires_permission(&self) -> bool {
        false
    }

    fn execute<'a>(
        &'a self,
        _ctx: &'a ToolContext,
        input: Value,
    ) -> BoxFuture<'a, Result<ToolOutput>> {
        Box::pin(async move {
            let name = required_param("skill", &input, "id")?;
            let Some(skill) = self.find(name.trim()) else {
                // Naming what *is* available turns a typo into a retry rather than
                // a dead end. An error that only says "no such skill" leaves the
                // model to guess between the catalog it can see and a list it
                // cannot.
                let available = self.catalog();
                return Err(Error::tool(
                    "skill",
                    format!("no skill named `{name}`.\nAvailable skills:\n{available}"),
                ));
            };
            Ok(ToolOutput {
                text: skill.content_block(),
                attachments: Vec::new(),
                metadata: json!({"skill": skill.name, "source": skill.source.display().to_string()}),
            })
        })
    }
}

impl SkillTool {
    /// The catalog, for an error message.
    fn catalog(&self) -> String {
        if self.skills.is_empty() {
            return "  (none discovered)".to_string();
        }
        self.skills.iter().map(Skill::catalog_line).collect::<Vec<_>>().join("")
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::Path;

    fn skill(dir: &Path, name: &str, description: &str, body: &str) -> Skill {
        Skill {
            name: name.to_string(),
            description: description.to_string(),
            instructions: body.to_string(),
            tools: Vec::new(),
            files: Vec::new(),
            source: dir.join(name).join("SKILL.md"),
            autoinvoke: None,
        }
    }

    fn context(dir: &Path) -> ToolContext {
        ToolContext {
            workspace_fs: None,
            identity: std::sync::Arc::new(neurust_core::identity::Identity::anonymous()),
            session_id: "ses_test".into(),
            message_id: "msg_test".into(),
            call_id: "call_1".into(),
            agent: neurust_core::agent::Agent::fallback(),
            cwd: dir.to_path_buf(),
            workspace_root: dir.to_path_buf(),
            bus: neurust_core::bus::Bus::new(4),
            permissions: None,
            subagent: None,
            interaction: None,
            interrupt: None,
            shell: None,
        }
    }

    #[tokio::test]
    async fn returns_the_body_named() {
        let dir = tempfile::tempdir().unwrap();
        let tool = SkillTool::new(vec![skill(
            dir.path(),
            "release",
            "Cut a release",
            "Bump the version, then tag.",
        )]);
        let output = tool
            .execute(&context(dir.path()), json!({"id": "release"}))
            .await
            .expect("the skill exists");
        assert!(output.text.contains("Bump the version, then tag."), "{}", output.text);
        assert!(output.text.contains("Cut a release"), "{}", output.text);
    }

    /// The whole point of the tool: an id nobody can guess must fail rather than
    /// return something plausible.
    #[tokio::test]
    async fn an_unknown_id_names_what_is_available() {
        let dir = tempfile::tempdir().unwrap();
        let tool = SkillTool::new(vec![skill(dir.path(), "release", "Cut a release", "Tag it.")]);
        let err = tool
            .execute(&context(dir.path()), json!({"id": "releas"}))
            .await
            .expect_err("`releas` is not a skill");
        let message = err.to_string();
        assert!(message.contains("releas"), "the error must name what was asked for: {message}");
        assert!(
            message.contains("release"),
            "a typo should be recoverable, so the error lists what exists: {message}"
        );
    }

    /// A missing `id` is a different failure from a wrong one, and must not be
    /// reported as "no skill named ``".
    #[tokio::test]
    async fn a_missing_id_is_named_as_such() {
        let dir = tempfile::tempdir().unwrap();
        let tool = SkillTool::new(vec![]);
        let err =
            tool.execute(&context(dir.path()), json!({})).await.expect_err("`id` is required");
        assert!(err.to_string().contains("id"), "{}", err);
    }

    /// Surrounding whitespace is a user being helpful, not a skill named "release ".
    #[tokio::test]
    async fn a_padded_id_still_resolves() {
        let tool =
            SkillTool::new(vec![skill(Path::new("/tmp"), "release", "Cut a release", "Tag it.")]);
        let dir = tempfile::tempdir().unwrap();
        let output = tool
            .execute(&context(dir.path()), json!({"id": "  release\n"}))
            .await
            .expect("whitespace around the name is not part of it");
        assert!(output.text.contains("Tag it."), "{}", output.text);
    }

    #[tokio::test]
    async fn an_empty_catalog_says_so_rather_than_printing_nothing() {
        let dir = tempfile::tempdir().unwrap();
        let tool = SkillTool::new(Vec::new());
        let err = tool
            .execute(&context(dir.path()), json!({"id": "anything"}))
            .await
            .expect_err("there are no skills");
        assert!(err.to_string().contains("none discovered"), "{}", err);
    }

    /// The tool reads a file the harness found; it never accepts a path.
    #[test]
    fn it_takes_an_id_and_not_a_path() {
        let tool = SkillTool::new(Vec::new());
        let schema = tool.schema();
        let properties = schema["properties"].as_object().expect("an object schema");
        assert_eq!(properties.len(), 1, "only the id: {:?}", properties.keys().collect::<Vec<_>>());
        assert!(properties.contains_key("id"));
    }

    #[test]
    fn it_asks_for_no_permission() {
        let tool = SkillTool::new(Vec::new());
        assert!(
            !tool.requires_permission(),
            "a prompt in front of every skill load is a prompt people stop reading"
        );
    }

    #[tokio::test]
    async fn every_catalogued_skill_is_loadable() {
        use crate::tool::Tool;
        let dir = tempfile::tempdir().unwrap();
        for name in ["alpha", "beta"] {
            std::fs::create_dir_all(dir.path().join(name)).unwrap();
            std::fs::write(
                dir.path().join(name).join("SKILL.md"),
                format!("+++\ndescription = 'Does {name}'\n+++\n\nBody of {name}.\n"),
            )
            .unwrap();
        }
        let skills = neurust_core::skill::load(dir.path());
        let tool = crate::tool::skill::SkillTool::new(skills.clone());
        let ctx = neurust_core::tool::ToolContext {
            workspace_fs: None,
            session_id: "ses_1".to_string(),
            message_id: "msg_1".to_string(),
            call_id: "call_1".to_string(),
            agent: neurust_core::agent::Agent::fallback(),
            cwd: dir.path().to_path_buf(),
            workspace_root: dir.path().to_path_buf(),
            bus: neurust_core::bus::Bus::new(8),
            permissions: None,
            subagent: None,
            interaction: None,
            interrupt: None,
            shell: None,
            identity: std::sync::Arc::new(neurust_core::Identity::anonymous()),
        };
        for skill in &skills {
            let output = tool
                .execute(&ctx, serde_json::json!({"id": skill.name}))
                .await
                .expect("a catalogued skill must load");
            assert!(
                output.text.contains(&format!("Body of {}.", skill.name)),
                "{} did not return its own body",
                skill.name
            );
        }
    }
}
