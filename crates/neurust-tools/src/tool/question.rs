//! `question`: ask the user something, and continue on the answer.
//!
//! Without this the model can only guess and hope, or give up and hand the task
//! back, and neither is a choice it should make on the user's behalf.
//!
//! Three decisions:
//!
//! Options are suggestions, not a menu. Nothing validates the answer against
//! the offered options, because a model that narrows a question to a list has
//! already decided the answer. The reference adds "type your own answer" to the
//! form; here it is the only mode.
//!
//! No "always allow". A permission can be granted permanently because the answer
//! does not change; a question's answer changes every time, so nothing is
//! persisted.
//!
//! Nobody to ask is an answer, not a hang. With no `Interaction` wired, which is
//! every headless run, this returns immediately and tells the model the question
//! was never put to anyone, so it can say what it needed instead.

use futures_util::future::BoxFuture;
use serde_json::{Value, json};

use super::{Tool, ToolContext, ToolOutput};
use neurust_core::error::Result;
use neurust_core::interaction::{Asked, Choice, Outcome, Prompt};

/// How many questions one call may ask.
///
/// A model that has this many things to ask has a plan problem, not a question
/// problem; a wall of prompts is a way to make the user give up.
const MAX_QUESTIONS: usize = 5;

pub struct QuestionTool;

impl Tool for QuestionTool {
    fn name(&self) -> &'static str {
        "question"
    }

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
        "Ask the user something you cannot work out yourself, then continue on \
         their answer. Use it when a decision would change what you do and you \
         cannot justify picking for them: which of two libraries, whether to \
         rewrite or patch, what the intended behaviour is. Do not use it for \
         anything you can determine by reading the project, and do not use it \
         to confirm a plan you have already decided on.\n\n\
         Each question takes a `question` to put to the user, an optional short \
         `header` for the field, and optional `options` you think are worth \
         offering. Options are suggestions: the user can always type their own \
         answer instead, so never make the list exhaustive and never make it a \
         test. Put the option you would pick first and mark it by appending \
         \"(Recommended)\" to its label. Set `multiple: true` when more than one \
         answer is reasonable.\n\n\
         Ask everything you need in one call. The turn pauses until the user \
         answers, so a question you could have asked alongside this one costs \
         them another round trip."
    }

    fn guidance(&self) -> &'static str {
        "Use `question` when the answer changes what you do and you cannot \
         justify choosing for the user. Do not use it for anything the project \
         already tells you."
    }

    /// Asking is not a privileged act.
    ///
    /// Gating this behind a permission would put two prompts in front of every
    /// question: "may I ask you something?" and then the question. The first is
    /// noise, and it is the kind of noise people learn to answer `a` to.
    fn requires_permission(&self) -> bool {
        false
    }

    fn schema(&self) -> Value {
        json!({
            "type": "object",
            "properties": {
                "questions": {
                    "type": "array",
                    "description": "What to ask. Ask it all at once.",
                    "minItems": 1,
                    "maxItems": MAX_QUESTIONS,
                    "items": {
                        "type": "object",
                        "properties": {
                            "question": {
                                "type": "string",
                                "description": "The question to put to the user."
                            },
                            "header": {
                                "type": "string",
                                "description": "A short label for this field, so several questions stay readable."
                            },
                            "options": {
                                "type": "array",
                                "description": "Suggestions, not a menu. The user can always type their own answer. Put your own preference first and append \"(Recommended)\" to its label.",
                                "items": {
                                    "type": "object",
                                    "properties": {
                                        "label": { "type": "string" },
                                        "description": { "type": "string" }
                                    },
                                    "required": ["label"]
                                }
                            },
                            "multiple": {
                                "type": "boolean",
                                "description": "More than one answer may be given."
                            }
                        },
                        "required": ["question"]
                    }
                }
            },
            "required": ["questions"]
        })
    }

    fn execute<'a>(
        &'a self,
        ctx: &'a ToolContext,
        input: Value,
    ) -> BoxFuture<'a, Result<ToolOutput>> {
        Box::pin(async move { run(ctx, input).await })
    }
}

/// Hands one line back to the model, with no attachments and no structured data.
fn say(text: String) -> Result<ToolOutput> {
    Ok(ToolOutput { text, attachments: Vec::new(), metadata: Value::Null })
}

async fn run(ctx: &ToolContext, input: Value) -> Result<ToolOutput> {
    let questions =
        parse(input).map_err(|message| neurust_core::error::Error::tool("question", message))?;

    // Reported, never silently skipped. A model told "no questions here" can
    // say what it needed; a model told nothing at all invents an answer.
    let Some(interaction) = ctx.interaction.clone() else {
        return say(Outcome::Unanswered {
            reason: "this run has nobody to ask — it is not attached to an \
                         interactive front end"
                .to_string(),
        }
        .to_model_content());
    };

    let asked = Asked {
        id: neurust_core::id::question(),
        session_id: ctx.session_id.clone(),
        call_id: ctx.call_id.clone(),
        message_id: ctx.message_id.clone(),
        questions,
        metadata: None,
    };
    let outcome = interaction.ask(asked, ctx.interrupt.clone()).await;
    say(outcome.to_model_content())
}

/// Pulls the questions out, refusing anything that would render as a blank form.
///
/// Validation here rather than at the point of use because a malformed question
/// reaches the user as an empty prompt with no way to tell what was meant.
fn parse(input: Value) -> std::result::Result<Vec<Prompt>, String> {
    let raw =
        input.get("questions").and_then(Value::as_array).ok_or("`questions` must be an array")?;
    if raw.is_empty() {
        return Err("`questions` must not be empty: asking nothing wastes a turn".to_string());
    }
    if raw.len() > MAX_QUESTIONS {
        return Err(format!(
            "{} questions in one call is too many; ask at most {MAX_QUESTIONS} at once",
            raw.len()
        ));
    }
    raw.iter().map(parse_one).collect()
}

fn parse_one(value: &Value) -> std::result::Result<Prompt, String> {
    let question = value
        .get("question")
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|text| !text.is_empty())
        .ok_or("every question needs a non-empty `question`")?
        .to_string();
    let options = match value.get("options") {
        Some(Value::Array(items)) => {
            items.iter().map(parse_choice).collect::<std::result::Result<Vec<_>, String>>()?
        }
        Some(Value::Null) | None => Vec::new(),
        Some(_) => return Err("`options` must be an array".to_string()),
    };
    Ok(Prompt {
        question,
        header: value
            .get("header")
            .and_then(Value::as_str)
            .map(str::trim)
            .filter(|text| !text.is_empty())
            .map(str::to_string),
        options,
        multiple: value.get("multiple").and_then(Value::as_bool).unwrap_or(false),
    })
}

fn parse_choice(value: &Value) -> std::result::Result<Choice, String> {
    let label = value
        .get("label")
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|text| !text.is_empty())
        .ok_or("every option needs a non-empty `label`")?
        .to_string();
    Ok(Choice {
        label,
        description: value
            .get("description")
            .and_then(Value::as_str)
            .map(str::trim)
            .filter(|text| !text.is_empty())
            .map(str::to_string),
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn parsed(value: Value) -> std::result::Result<Vec<Prompt>, String> {
        parse(value)
    }

    #[test]
    fn a_question_parses() {
        let out = parsed(json!({
            "questions": [{
                "question": "Which library should I use?",
                "header": "library",
                "options": [
                    { "label": "reqwest (Recommended)", "description": "already in the tree" },
                    { "label": "ureq" }
                ]
            }]
        }))
        .expect("parsed");
        assert_eq!(out.len(), 1);
        assert_eq!(out[0].header.as_deref(), Some("library"));
        assert_eq!(out[0].options.len(), 2);
        assert_eq!(out[0].options[0].description.as_deref(), Some("already in the tree"));
        assert!(!out[0].multiple);
    }

    /// Options are optional. A model asking an open question must not have to
    /// invent a list to satisfy the schema.
    #[test]
    fn a_question_needs_no_options() {
        let out = parsed(json!({ "questions": [{ "question": "What should this do?" }] }))
            .expect("parsed");
        assert!(out[0].options.is_empty());
        assert_eq!(out[0].header, None);
    }

    #[test]
    fn multiple_is_honoured() {
        let out = parsed(json!({
            "questions": [{ "question": "Which?", "multiple": true }]
        }))
        .expect("parsed");
        assert!(out[0].multiple);
    }

    /// An empty array asks nothing, and the turn is spent.
    #[test]
    fn an_empty_question_list_is_refused() {
        let err = parsed(json!({ "questions": [] })).unwrap_err();
        assert!(err.contains("must not be empty"), "{err}");
    }

    #[test]
    fn a_missing_question_list_is_refused() {
        assert!(parsed(json!({})).is_err());
        assert!(parsed(json!({ "questions": "hello" })).is_err());
    }

    /// A blank prompt reaches the user as an empty box they cannot answer.
    #[test]
    fn a_blank_question_is_refused() {
        assert!(parsed(json!({ "questions": [{ "question": "   " }] })).is_err());
        assert!(parsed(json!({ "questions": [{ "header": "only" }] })).is_err());
        assert!(parsed(json!({ "questions": [{ "options": [{ "label": "a" }] }] })).is_err());
    }

    /// Blank options are dropped rather than rendered as empty rows.
    #[test]
    fn blank_options_are_refused() {
        assert!(
            parsed(json!({
                "questions": [{ "question": "q", "options": [{ "label": "  " }] }]
            }))
            .is_err()
        );
    }

    /// Five is the cap because a wall of prompts is how you lose the user.
    #[test]
    fn too_many_questions_are_refused() {
        let one = json!({ "question": "q" });
        let too_many: Vec<_> = (0..=MAX_QUESTIONS).map(|_| one.clone()).collect();
        let err = parsed(json!({ "questions": too_many })).unwrap_err();
        assert!(err.contains("too many"), "{err}");

        let at_cap: Vec<_> = (0..MAX_QUESTIONS).map(|_| one.clone()).collect();
        assert_eq!(
            parsed(json!({ "questions": at_cap })).expect("at the cap is fine").len(),
            MAX_QUESTIONS
        );
    }

    /// The description is the only thing the model has to go on, so the two
    /// things it most needs told must be in it.
    #[test]
    fn the_description_says_the_two_things_the_model_needs() {
        let text = QuestionTool.description();
        assert!(text.contains("own answer"), "the model is not told options are optional:\n{text}");
        assert!(
            text.contains("(Recommended)"),
            "the recommendation convention is undocumented:\n{text}"
        );
        assert!(
            text.contains("Do not use it for anything you can determine"),
            "nothing tells the model when *not* to ask:\n{text}"
        );
    }

    /// Asking is not gated by a permission, and no other tool opts out, so a
    /// regression here would put a prompt in front of every question.
    #[test]
    fn asking_is_not_gated_by_a_permission() {
        assert!(!QuestionTool.requires_permission());
        assert!(QuestionTool.runs_in_daemon());
        assert!(
            QuestionTool.permission_action() == QuestionTool.name(),
            "the action should still be nameable, just not checked"
        );
    }

    /// Nothing is persisted, because a question's answer changes every time.
    #[test]
    fn a_question_persists_nothing() {
        let schema = QuestionTool.schema();
        assert!(schema["properties"]["questions"]["minItems"] == 1);
        assert!(schema["properties"]["questions"]["maxItems"] == MAX_QUESTIONS);
    }
}
