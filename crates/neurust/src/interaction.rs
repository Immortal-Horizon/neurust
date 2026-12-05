//! Asking the user something, and waiting.
//!
//! A permission prompt and a question look alike from here, both park a tool
//! call until a human answers, and they are deliberately not the same thing. A
//! permission has a safe default: if nobody answers, deny. A question has no
//! safe default, because there is no answer that is "refused"; refusing to give
//! information reads back as a decision.
//!
//! So the two live apart. [`crate::permission`] denies when the channel dies;
//! this module reports [`Outcome::Unanswered`] and says why.
//!
//! The other rule: a question with nobody to ask never waits. A headless run has
//! no TUI, and a tool that blocks forever on a prompt nobody can see is the
//! failure this project already paid for once, when `Mode::Prompt` hung an
//! unconfigured run on its first tool call.

use std::collections::HashMap;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};

use serde::{Deserialize, Serialize};
use tokio::sync::{Mutex, oneshot};

use crate::bus::{Bus, kind};

/// Resolves once the interrupt flag is set.
///
/// Short enough that `Esc` feels immediate, long enough not to spin the runtime
/// while a form sits on screen for a minute.
const INTERRUPT_POLL: std::time::Duration = std::time::Duration::from_millis(40);

async fn poll_interrupt(flag: Arc<AtomicBool>) {
    while !flag.load(Ordering::SeqCst) {
        tokio::time::sleep(INTERRUPT_POLL).await;
    }
}

/// One thing to ask, with the options the model thinks are worth offering.
///
/// `options` is advisory, never exclusive. A model that narrows a question to
/// a fixed list has already decided the answer, which is the opposite of asking.
#[derive(Clone, Debug, Deserialize, Serialize, PartialEq, Eq)]
pub struct Prompt {
    /// The question itself, asked to the user in full.
    pub question: String,
    /// A short label for the field, so a list of questions is readable.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub header: Option<String>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub options: Vec<Choice>,
    /// More than one answer may be given.
    #[serde(default)]
    pub multiple: bool,
}

#[derive(Clone, Debug, Deserialize, Serialize, PartialEq, Eq)]
pub struct Choice {
    pub label: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub description: Option<String>,
}

/// What came back.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Outcome {
    /// The user answered.
    Answered(Vec<String>),
    /// Dismissed without answering. Distinct from a denial: nothing was refused,
    /// the user just closed the prompt, and the model is told exactly that.
    Cancelled,
    /// Nobody was there. Either the channel died (the app exited mid-question)
    /// or nothing can answer in this process at all.
    Unanswered { reason: String },
    /// The turn was stopped while the question was up.
    ///
    /// Distinct from `Cancelled`: the user did not look at the question and
    /// dismiss it, they stopped the turn. The model should be told the turn
    /// ended, not that someone declined to answer.
    Interrupted,
}

impl Outcome {
    /// The text handed back to the model.
    ///
    /// Every branch names what happened. An empty result, a refusal message, or
    /// silence would each let the model invent a reason the user never gave.
    #[must_use]
    pub fn to_model_content(&self) -> String {
        match self {
            Outcome::Answered(answers) if answers.is_empty() => {
                "The user dismissed the question without answering. \
                 They may have answered elsewhere, or changed their mind. \
                 Continue only if you can proceed without this, otherwise ask \
                 again in plain text rather than repeating the form."
                    .to_string()
            }
            Outcome::Answered(answers) => {
                let joined = answers.join(", ");
                format!(
                    "The user answered: {joined}. You can now continue with the \
                     user's answers in mind."
                )
            }
            Outcome::Cancelled => "The user closed the question without answering. They did not \
                 refuse it. If you can continue without the answer, do so; \
                 otherwise ask again in plain text."
                .to_string(),
            Outcome::Interrupted => {
                "The turn was stopped before the user answered, so the question \
                 was never put to them. Treat every part of this turn as \
                 unfinished."
                    .to_string()
            }
            Outcome::Unanswered { reason } => {
                format!(
                    "Nobody answered: {reason}. Do not assume any particular \
                     answer, and do not retry this question — say what you \
                     needed and let the user decide how to proceed."
                )
            }
        }
    }

    /// Whether the model should be told to carry on.
    #[must_use]
    pub fn is_answered(&self) -> bool {
        matches!(self, Outcome::Answered(answers) if !answers.is_empty())
    }
}

/// A question in flight, waiting to be answered.
#[derive(Clone, Debug, Serialize)]
pub struct Asked {
    pub id: String,
    pub session_id: String,
    pub call_id: String,
    pub message_id: String,
    pub questions: Vec<Prompt>,
    pub metadata: Option<serde_json::Value>,
}

struct Pending {
    asked: Asked,
    reply: oneshot::Sender<Outcome>,
}

/// The question channel.
///
/// `None` answerers are the norm rather than the exception: a tool registry
/// built outside a turn, a headless run, a subagent whose parent is not
/// interactive.
#[derive(Clone)]
pub struct Interaction {
    inner: Arc<Inner>,
}

struct Inner {
    bus: Bus,
    pending: Mutex<HashMap<String, Pending>>,
    /// Whether anything in this process can answer.
    ///
    /// Defaults to false, so a front end has to opt in. The other default would
    /// be the dangerous one: a headless run that forgot to declare itself would
    /// park a turn forever on a prompt with nobody to read it. Getting it wrong
    /// this way costs a degraded answer the model can reason about; the other
    /// way hangs.
    answerable: AtomicBool,
}

impl Interaction {
    /// A channel with no answerer. `ask` returns immediately.
    #[must_use]
    pub fn new(bus: Bus) -> Self {
        Interaction {
            inner: Arc::new(Inner {
                bus,
                pending: Mutex::new(HashMap::new()),
                answerable: AtomicBool::new(false),
            }),
        }
    }

    /// Declares that a front end is attached and can answer questions.
    ///
    /// Called by the TUI. The CLI deliberately does not call it.
    pub fn set_answerable(&self, answerable: bool) {
        self.inner.answerable.store(answerable, Ordering::SeqCst);
    }

    /// Whether anything can answer.
    #[must_use]
    pub fn is_answerable(&self) -> bool {
        self.inner.answerable.load(Ordering::SeqCst)
    }

    /// Asks, and waits for an answer.
    ///
    /// Returns [`Outcome::Unanswered`] immediately if the channel dies rather
    /// than blocking forever: a dropped receiver means the process that would
    /// have answered is gone, and waiting on it would hang the turn.
    ///
    /// # Examples
    ///
    /// Nothing can answer unless a front end says it can, and the question
    /// says so rather than hanging for ever:
    ///
    /// ```
    /// # fn main() -> Result<(), Box<dyn std::error::Error>> {
    /// use neurust::interaction::{Asked, Interaction, Outcome, Prompt};
    ///
    /// let interaction = Interaction::new(neurust::Bus::new(8));
    ///
    /// let asked = Asked {
    ///     id: "q1".to_string(),
    ///     session_id: "ses_1".to_string(),
    ///     call_id: "call_1".to_string(),
    ///     message_id: "msg_1".to_string(),
    ///     questions: vec![Prompt {
    ///         question: "Which database?".to_string(),
    ///         header: None,
    ///         options: Vec::new(),
    ///         multiple: false,
    ///     }],
    ///     metadata: None,
    /// };
    ///
    /// let tokio = tokio::runtime::Runtime::new()?;
    /// let outcome = tokio.block_on(interaction.ask(asked, None));
    /// assert!(matches!(outcome, Outcome::Unanswered { .. }));
    /// # Ok(())
    /// # }
    /// ```
    ///
    /// `interrupt` is this turn's own stop flag, and it is not optional in
    /// practice. A question parks the turn indefinitely, so without it `Esc`
    /// would do nothing for as long as the form is up, the user presses stop
    /// and the agent keeps waiting for an answer to a prompt that is still on
    /// screen. Polled rather than selected because the flag is an `AtomicBool`
    /// shared with the rest of the turn, not a `CancellationToken`.
    #[must_use]
    pub async fn ask(&self, asked: Asked, interrupt: Option<Arc<AtomicBool>>) -> Outcome {
        // Checked before anything is published or registered, so a headless run
        // costs one map lookup rather than a publish and a channel.
        if !self.is_answerable() {
            return Outcome::Unanswered {
                reason: "nothing in this process can answer questions — no \
                         interactive front end is attached"
                    .to_string(),
            };
        }
        let id = asked.id.clone();
        let (tx, rx) = oneshot::channel();
        {
            let mut pending = self.inner.pending.lock().await;
            // A question id is unique per call, so a collision means the same
            // call is being asked twice; the new one wins and the old sender is
            // dropped, which resolves it as Unanswered rather than leaking.
            pending.insert(id.clone(), Pending { asked: asked.clone(), reply: tx });
        }
        self.inner.bus.publish(kind::QUESTION_ASKED, Some(&asked.session_id), &asked);

        let Some(flag) = interrupt else {
            return match rx.await {
                Ok(outcome) => {
                    self.remove(&id).await;
                    outcome
                }
                Err(_) => {
                    self.remove(&id).await;
                    Outcome::Unanswered {
                        reason: "the process that was going to answer closed first".to_string(),
                    }
                }
            };
        };

        // Fast path: already interrupted before the form was ever shown.
        if flag.load(Ordering::SeqCst) {
            self.remove(&id).await;
            return Outcome::Interrupted;
        }
        let outcome = tokio::select! {
            received = rx => match received {
                Ok(outcome) => outcome,
                Err(_) => Outcome::Unanswered {
                    reason: "the process that was going to answer closed first".to_string(),
                },
            },
            _ = poll_interrupt(Arc::clone(&flag)) => Outcome::Interrupted,
        };
        self.remove(&id).await;
        outcome
    }

    /// Answers a question in flight. `false` if the id is unknown or already
    /// answered.
    #[must_use]
    pub async fn answer(&self, id: &str, outcome: Outcome) -> bool {
        let Some(pending) = self.inner.pending.lock().await.remove(id) else {
            return false;
        };
        let _ = pending.reply.send(outcome);
        self.inner.bus.publish(
            kind::QUESTION_ANSWERED,
            Some(&pending.asked.session_id),
            serde_json::json!({ "id": id }),
        );
        true
    }

    /// The question waiting under `id`, if any. What a front renders.
    pub async fn get(&self, id: &str) -> Option<Asked> {
        self.inner.pending.lock().await.get(id).map(|p| p.asked.clone())
    }

    /// Every question in flight. A front with no subscription uses this.
    pub async fn list(&self) -> Vec<Asked> {
        let pending = self.inner.pending.lock().await;
        let mut asked: Vec<Asked> = pending.values().map(|p| p.asked.clone()).collect();
        asked.sort_by(|a, b| a.id.cmp(&b.id));
        asked
    }

    /// Drops a pending question without answering it, as a process exit does.
    ///
    /// Exists so the crash path is testable from inside the process: the sender
    /// lives behind an `Arc`, so dropping one handle does not model an exit and
    /// a test that assumed it did would pass for the wrong reason.
    #[must_use]
    pub async fn discard(&self, id: &str) -> bool {
        self.inner.pending.lock().await.remove(id).is_some()
    }

    async fn remove(&self, id: &str) {
        self.inner.pending.lock().await.remove(id);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::Arc;

    /// An interaction with a front end attached, which is what every question
    /// test needs. The unattached case has its own test, because it is the
    /// dangerous default.
    fn chat() -> Interaction {
        let chat = Interaction::new(Bus::new(64));
        chat.set_answerable(true);
        chat
    }

    fn asked(id: &str) -> Asked {
        Asked {
            id: id.to_string(),
            session_id: "ses_1".to_string(),
            call_id: "call_1".to_string(),
            message_id: "msg_1".to_string(),
            questions: vec![Prompt {
                question: "Which database?".to_string(),
                header: Some("database".to_string()),
                options: vec![
                    Choice { label: "postgres".to_string(), description: None },
                    Choice { label: "sqlite".to_string(), description: None },
                ],
                multiple: false,
            }],
            metadata: None,
        }
    }

    #[tokio::test]
    async fn an_answer_reaches_the_waiting_caller() {
        let chat = chat();
        let asker = {
            let chat = chat.clone();
            tokio::spawn(async move { chat.ask(asked("q1"), None).await })
        };
        // Wait for the question to be registered rather than sleeping a guess.
        let mut seen = None;
        for _ in 0..50 {
            if let Some(found) = chat.list().await.first() {
                seen = Some(found.id.clone());
                break;
            }
            tokio::time::sleep(std::time::Duration::from_millis(5)).await;
        }
        assert_eq!(seen.as_deref(), Some("q1"), "the question was never published");

        assert!(chat.answer("q1", Outcome::Answered(vec!["postgres".into()])).await);
        let outcome = asker.await.expect("ask task");
        assert_eq!(outcome, Outcome::Answered(vec!["postgres".into()]));
    }

    /// The answer must reach the model as an answer, with the reasoning OpenCode
    /// uses, so the model continues rather than re-asks.
    #[tokio::test]
    async fn an_answer_reads_as_an_answer_to_the_model() {
        let text = Outcome::Answered(vec!["postgres".into()]).to_model_content();
        assert!(text.contains("postgres"), "{text}");
        assert!(text.contains("continue"), "{text}");
        assert!(!text.contains("refus") && !text.contains("denied"), "{text}");
    }

    /// A dismissal is not a refusal. Reporting it as one tells the model the
    /// user said no, which is a decision they did not make.
    #[tokio::test]
    async fn cancellation_is_not_reported_as_a_refusal() {
        let text = Outcome::Cancelled.to_model_content();
        assert!(text.contains("without answering"), "{text}");
        assert!(text.contains("did not refuse"), "{text}");
        assert!(!Outcome::Cancelled.is_answered());
    }

    /// Pressing stop must end a turn that is waiting for an answer.
    ///
    /// This started as a test for "the process died mid-question", and it
    /// failed - because `Arc<Inner>` means dropping one handle does not drop
    /// the pending sender, so the waiter blocked. Dropping a handle is not a
    /// process dying, but chasing it found the real hole underneath: a question
    /// parked the turn indefinitely with nothing wired to `Esc`, so stopping the
    /// turn did nothing for as long as the form was up.
    #[tokio::test]
    async fn interrupting_resolves_the_question_instead_of_hanging() {
        let chat = chat();
        let stop = Arc::new(AtomicBool::new(false));
        let asker = {
            let chat = chat.clone();
            let stop = Arc::clone(&stop);
            tokio::spawn(async move { chat.ask(asked("q1"), Some(stop)).await })
        };
        for _ in 0..50 {
            if !chat.list().await.is_empty() {
                break;
            }
            tokio::time::sleep(std::time::Duration::from_millis(5)).await;
        }

        stop.store(true, Ordering::SeqCst);
        let outcome = tokio::time::timeout(std::time::Duration::from_secs(5), asker)
            .await
            .expect("an interrupted question still blocked the turn")
            .expect("ask task");

        assert_eq!(outcome, Outcome::Interrupted);
        // And the pending entry is gone, so a later question does not queue
        // behind a form nobody is looking at any more.
        assert!(chat.list().await.is_empty(), "the interrupted question was left pending");
    }

    /// Reported as unfinished work, not as a question the user declined.
    #[tokio::test]
    async fn interruption_does_not_read_as_a_refusal() {
        let text = Outcome::Interrupted.to_model_content();
        assert!(text.contains("stopped"), "{text}");
        assert!(text.contains("unfinished"), "{text}");
        assert!(!Outcome::Interrupted.is_answered());
    }

    /// The crash case. A dropped sender must resolve, not hang - this is the
    /// failure mode that once stopped an unconfigured run dead.
    #[tokio::test]
    async fn a_dropped_sender_resolves_as_unanswered() {
        let chat = chat();
        let asker = {
            let chat = chat.clone();
            tokio::spawn(async move { chat.ask(asked("q1"), None).await })
        };
        for _ in 0..50 {
            if !chat.list().await.is_empty() {
                break;
            }
            tokio::time::sleep(std::time::Duration::from_millis(5)).await;
        }
        // What a process exit looks like from inside: the sender goes away.
        let _ = chat.discard("q1").await;

        let outcome = tokio::time::timeout(std::time::Duration::from_secs(5), asker)
            .await
            .expect("a question with nobody to answer it blocked forever")
            .expect("ask task");
        assert!(matches!(outcome, Outcome::Unanswered { .. }), "{outcome:?}");
        assert!(!outcome.is_answered());
    }
    /// Nobody to ask is a first-class answer, and it must not be silent: the
    /// model needs to know the question was never put to anyone.
    #[tokio::test]
    async fn unanswered_says_that_nobody_was_there() {
        let text =
            Outcome::Unanswered { reason: "this is a headless run".into() }.to_model_content();
        assert!(text.contains("headless run"), "{text}");
        assert!(text.contains("Do not assume"), "{text}");
        assert!(text.contains("do not retry"), "{text}");
    }

    #[tokio::test]
    async fn answering_an_unknown_question_is_not_an_error() {
        let chat = chat();
        assert!(!chat.answer("nope", Outcome::Cancelled).await);
    }

    /// One answer closes one question. A second answer for the same id has
    /// nowhere to go and must not silently look like it worked.
    #[tokio::test]
    async fn a_question_is_answered_only_once() {
        let chat = chat();
        let asker = {
            let chat = chat.clone();
            tokio::spawn(async move { chat.ask(asked("q1"), None).await })
        };
        for _ in 0..50 {
            if !chat.list().await.is_empty() {
                break;
            }
            tokio::time::sleep(std::time::Duration::from_millis(5)).await;
        }
        assert!(chat.answer("q1", Outcome::Answered(vec!["a".into()])).await);
        assert!(!chat.answer("q1", Outcome::Answered(vec!["b".into()])).await);
        assert_eq!(asker.await.expect("ask task"), Outcome::Answered(vec!["a".into()]));
    }

    #[tokio::test]
    async fn concurrent_frontends_have_one_winning_answer() {
        let chat = chat();
        let asker = {
            let chat = chat.clone();
            tokio::spawn(async move { chat.ask(asked("q1"), None).await })
        };
        for _ in 0..50 {
            if !chat.list().await.is_empty() {
                break;
            }
            tokio::time::sleep(std::time::Duration::from_millis(5)).await;
        }
        assert_eq!(chat.list().await.len(), 1, "question should be visible to attached fronts");

        let barrier = Arc::new(tokio::sync::Barrier::new(3));
        let answers = ["first front", "second front"]
            .into_iter()
            .map(|answer| {
                let chat = chat.clone();
                let barrier = Arc::clone(&barrier);
                tokio::spawn(async move {
                    barrier.wait().await;
                    let accepted =
                        chat.answer("q1", Outcome::Answered(vec![answer.to_string()])).await;
                    (answer, accepted)
                })
            })
            .collect::<Vec<_>>();
        barrier.wait().await;

        let mut winner = None;
        for answer in answers {
            let (value, accepted) = answer.await.expect("front answer task");
            if accepted {
                assert!(winner.replace(value).is_none(), "only one front can win");
            }
        }
        let winner = winner.expect("one attached front should be accepted");
        assert_eq!(asker.await.expect("ask task"), Outcome::Answered(vec![winner.to_string()]),);
    }

    /// The bus event is what a TUI renders from; a question that never reaches
    /// it is a question nobody sees and a turn that hangs.
    #[tokio::test]
    async fn the_question_is_published_for_a_front_to_render() {
        let chat = chat();
        let mut events = chat.inner.bus.subscribe();
        let asker = {
            let chat = chat.clone();
            tokio::spawn(async move { chat.ask(asked("q1"), None).await })
        };
        let seen = tokio::time::timeout(std::time::Duration::from_secs(5), async {
            loop {
                if let Ok(event) = events.recv().await
                    && event.kind == kind::QUESTION_ASKED
                {
                    break event;
                }
            }
        })
        .await
        .expect("no question event was published");
        assert_eq!(seen.session_id.as_deref(), Some("ses_1"));
        let value = seen.data.get("questions").and_then(|v| v.as_array()).map(Vec::len);
        assert_eq!(value, Some(1), "{:?}", seen.data);
        let _ = chat.answer("q1", Outcome::Cancelled).await;
        let _ = asker.await;
    }

    /// Ordering matters when more than one is in flight, because a front
    /// renders them as a list and `HashMap` iteration order is not a promise.
    #[tokio::test]
    async fn several_questions_list_in_a_stable_order() {
        let chat = chat();
        let handles: Vec<_> = ["q3", "q1", "q2"]
            .into_iter()
            .map(|id| {
                let chat = chat.clone();
                tokio::spawn(async move { chat.ask(asked(id), None).await })
            })
            .collect();
        for _ in 0..50 {
            if chat.list().await.len() == 3 {
                break;
            }
            tokio::time::sleep(std::time::Duration::from_millis(5)).await;
        }
        let ids: Vec<String> = chat.list().await.into_iter().map(|a| a.id).collect();
        assert_eq!(ids, vec!["q1", "q2", "q3"]);
        for id in ["q1", "q2", "q3"] {
            let _ = chat.answer(id, Outcome::Cancelled).await;
        }
        for handle in handles {
            let _ = handle.await;
        }
    }
    /// A channel nobody can answer must say so rather than wait.
    ///
    /// The default is deliberately `false`. A front end opts in, so forgetting
    /// costs a degraded answer the model can reason about. The other default
    /// would park a headless run on a prompt nobody is there to read, the
    /// failure this project already paid for once, when `Mode::Prompt` hung an
    /// unconfigured run on its first tool call.
    #[tokio::test]
    async fn nobody_answers_by_default() {
        let chat = Interaction::new(Bus::new(64));
        assert!(!chat.is_answerable(), "a channel that nobody attached to claims a front end");

        let outcome =
            tokio::time::timeout(std::time::Duration::from_secs(5), chat.ask(asked("q1"), None))
                .await
                .expect("a headless run waited for an answer nobody could give");
        assert!(matches!(outcome, Outcome::Unanswered { .. }), "{outcome:?}");
        assert!(chat.list().await.is_empty(), "a question it could never answer was left pending");
    }

    /// Opting in is what makes the tool usable at all, so it has to be reachable
    /// from the thing that renders forms.
    #[tokio::test]
    async fn attaching_a_front_end_makes_questions_answerable() {
        let chat = Interaction::new(Bus::new(64));
        chat.set_answerable(true);
        assert!(chat.is_answerable());

        let asker = {
            let chat = chat.clone();
            tokio::spawn(async move { chat.ask(asked("q1"), None).await })
        };
        for _ in 0..50 {
            if !chat.list().await.is_empty() {
                break;
            }
            tokio::time::sleep(std::time::Duration::from_millis(5)).await;
        }
        assert_eq!(chat.list().await.len(), 1, "an attached front end still received nothing");
        let _ = chat.answer("q1", Outcome::Answered(vec!["yes".into()])).await;
        assert!(asker.await.expect("ask task").is_answered());
    }
}
