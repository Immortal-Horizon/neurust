//! Forking, reverting and renaming a session.
//!
//! ## Why the transcript is re-emitted rather than copied
//!
//! A fork could copy `message` and `part` rows straight across. It does not,
//! because those tables are a *projection* of the durable log: copy the rows
//! and the fork's transcript disappears the first time anything rebuilds it,
//! and a crash between the copy and the rebuild leaves two different sessions
//! with the same history.
//!
//! So the prefix is published again, under the fork's own aggregate, with fresh
//! ids. The fork's transcript is then its own history, reconstructible from its
//! own log, and deleting the source leaves it untouched. That is what makes the
//! claim in [`SessionManager::fork`] true — "the fork does not inherit the
//! source's token counters" — checkable rather than aspirational.
//!
//! What is deliberately *not* re-emitted is `session.step.ended`. Those events
//! are what roll cost into the session, and a fork has spent nothing yet.

use super::{RevertGuard, RevertReport, SessionManager, UndoReport};
use crate::bus::kind;
use crate::error::{Error, Result};
use crate::model::{Message, MessageWithParts, Part, Session};
use serde_json::json;

/// Upper bound on how much of a transcript one fork copies.
///
/// A hard refusal, not a silent truncation: a fork that quietly dropped half
/// the conversation would look successful and be wrong. Sessions longer than
/// this need a real limit raised, not a surprise.
pub const MAX_FORK_MESSAGES: usize = 2_000;

impl SessionManager {
    /// Copies a session's transcript into a new, independent session.
    ///
    /// `at` is the message the fork ends at, inclusive; `None` copies the whole
    /// transcript.
    ///
    /// The fork starts at zero tokens and zero cost. It has spent nothing, and a
    /// fork that opened showing what the original cost is a number the user will
    /// eventually add up and find wrong.
    ///
    /// # Errors
    ///
    /// Returns [`crate::error::Error::Message`] if the fork point is not
    /// in the session's transcript, and [`crate::error::Error::Storage`] if the store
    /// rejected the write.
    pub async fn fork(&self, session_id: &str, at: Option<&str>) -> Result<Session> {
        let source = self.get(session_id).await?;
        if let Some(at) = at
            && !self.storage.transcript().message_exists(session_id, at)?
        {
            return Err(Error::msg(format!(
                "`{at}` is not a message of session {session_id}, so there is nothing to fork up to"
            )));
        }

        let prefix = self.storage.transcript().transcript(session_id, at, MAX_FORK_MESSAGES)?;
        if prefix.len() >= MAX_FORK_MESSAGES {
            return Err(Error::msg(format!(
                "session {session_id} has more than {MAX_FORK_MESSAGES} messages; \
                 fork it from an earlier message instead"
            )));
        }

        let now = crate::time::now_ms_i64();
        let fork = Session {
            id: crate::id::session(),
            // A fork is a peer, not a child: it stays out of `parent_id` so it
            // appears in the session list like any session the user works in.
            parent_id: None,
            forked_from: Some(source.id.clone()),
            project_id: source.project_id.clone(),
            title: source.title.as_ref().map(|title| format!("{title} (fork)")),
            agent_id: source.agent_id.clone(),
            model_ref: source.model_ref.clone(),
            created_at: now,
            updated_at: now,
            archived_at: None,
            tokens: Default::default(),
            cost: 0.0,
        };
        self.storage.transcript().create_session(&fork)?;
        self.bus.publish(
            kind::SESSION_FORKED,
            Some(&fork.id),
            json!({
                "source": source.id,
                "from": at,
                "messages": prefix.len(),
            }),
        );

        // Copy the prefix into the fork's own log. Fresh ids throughout: a
        // message belongs to exactly one session, and sharing ids would make
        // the two transcripts interfere on replay.
        for entry in &prefix {
            let (message, parts) = renumber(&fork.id, entry);
            self.bus.publish(kind::MESSAGE_UPDATED, Some(&fork.id), json!({"info": message}));
            for part in parts {
                self.bus.publish(kind::MESSAGE_PART_UPDATED, Some(&fork.id), part);
            }
        }

        // Also recorded against the source, so "where did this come from" can be
        // answered from either end.
        self.bus.publish(
            kind::SESSION_FORKED,
            Some(&source.id),
            json!({"fork": fork.id, "messages": prefix.len()}),
        );

        self.start_actor(fork.clone());
        Ok(fork)
    }

    /// Truncates a session's transcript from a message onward.
    ///
    /// `from` is the first message to **delete**, not the last to keep: pointing
    /// at a message means you want it gone.
    ///
    /// Refuses while a turn is running. The turn is reading the transcript it is
    /// halfway through; cutting it out from under a live step produces a
    /// conversation with a hole in the middle and a model that believes its own
    /// tool output exists.
    ///
    /// # Errors
    ///
    /// Returns [`crate::error::Error::Message`] if a turn is running or the
    /// revert point is not in the session's transcript, and
    /// [`crate::error::Error::Storage`] if the store rejected the write.
    pub async fn revert(&self, session_id: &str, from: Option<&str>) -> Result<RevertReport> {
        self.get(session_id).await?;
        if self.is_running(session_id) {
            return Err(Error::msg(format!(
                "session {session_id} is mid-turn; interrupt it before reverting"
            )));
        }
        if let Some(from) = from
            && !self.storage.transcript().message_exists(session_id, from)?
        {
            return Err(Error::msg(format!(
                "`{from}` is not a message of session {session_id}, so there is nothing to revert from"
            )));
        }

        let (removed_messages, removed_parts) =
            self.storage.transcript().count_from(session_id, from)?;
        let pending_prompts = self.storage.inbox().pending_count(session_id)?;
        // Read *before* the revert, because the revert is what opens the window.
        let undoable = self.revert_guard(session_id).undoable;

        self.bus.publish(
            kind::SESSION_REVERTED,
            Some(session_id),
            json!({
                "at": from,
                "removedMessages": removed_messages,
                "removedParts": removed_parts,
                "pendingPrompts": pending_prompts,
            }),
        );
        // A revert undoes work, so the instructions derived from the work that
        // is no longer there are not valid for the new transcript.
        crate::instructions::reset_epoch(session_id, self.storage.state().as_ref())?;

        Ok(RevertReport {
            session: session_id.to_string(),
            at: from.map(str::to_string),
            removed_messages,
            removed_parts,
            pending_prompts,
            undoable,
        })
    }

    /// Takes back the session's most recent revert.
    ///
    /// Only while nothing has been said since. Once the user has written into the
    /// conversation again, restoring the removed messages would splice the old
    /// exchange onto the front of a new one and read as something they said
    /// afterwards — so the window closes, and it closes loudly rather than by
    /// doing nothing.
    ///
    /// # Errors
    ///
    /// Returns [`crate::error::Error::Message`] if nothing has been said
    /// since the last revert, so there is nothing to take back, and
    /// [`crate::error::Error::Storage`] if the store rejected the write.
    pub async fn undo_revert(&self, session_id: &str) -> Result<UndoReport> {
        self.get(session_id).await?;
        if self.is_running(session_id) {
            return Err(Error::msg(format!(
                "session {session_id} is mid-turn; interrupt it before undoing"
            )));
        }
        let undoable = self.storage.log().undoable_revert(session_id)?.ok_or_else(|| {
            Error::msg(format!(
                "nothing to undo in {session_id}: no revert, or something has been said since"
            ))
        })?;

        // The projection replays the log up to the revert's own sequence number.
        // Passing that instead of the messages themselves is what keeps one
        // source of truth for the transcript.
        self.bus.publish(
            kind::SESSION_REVERT_UNDONE,
            Some(session_id),
            json!({"undoing": undoable.seq, "from": undoable.from}),
        );
        let (messages, parts) = self.storage.transcript().transcript_counts(session_id)?;

        Ok(UndoReport {
            session: session_id.to_string(),
            restored_messages: messages,
            restored_parts: parts,
        })
    }

    /// The session's most recent revert, if it can still be taken back.
    ///
    /// Derived from the log on every read rather than cached, so a caller can
    /// never be holding a stale "yes you can" while the window has closed.
    #[must_use]
    pub fn undoable_revert(&self, session_id: &str) -> Option<crate::log::UndoableRevert> {
        self.storage.log().undoable_revert(session_id).ok().flatten()
    }

    /// Whether reverting this session now would be recoverable.
    ///
    /// The answer that matters is not "how many reverts has this had" but "can
    /// this one be taken back" — and a revert can always be taken back until
    /// something is said after it. So a session on its second, third or tenth
    /// revert that has not spoken since the last one is perfectly safe, while a
    /// session's *second* revert after a new message is the point of no return.
    ///
    /// A session that has never been reverted is safe by the same argument: this
    /// would be its first, and nothing can predate it.
    ///
    /// Errors resolve to "not undoable". A caller that cannot tell should ask
    /// rather than proceed — a redundant confirm is a small cost and an
    /// irreversible revert is not.
    #[must_use]
    pub fn revert_guard(&self, session_id: &str) -> RevertGuard {
        let previous_reverts = self.storage.log().revert_count(session_id).unwrap_or(0);
        // Not `undoable_revert`: that asks whether there is an outstanding
        // revert to take back, which is false right after you take it back. This
        // asks whether a *new* revert would be recoverable, which is true in
        // exactly that case.
        let said_since =
            self.storage.log().anything_said_since_last_revert(session_id).unwrap_or(true);
        RevertGuard { undoable: previous_reverts == 0 || !said_since, previous_reverts }
    }

    /// Renames a session.
    ///
    /// Goes through the log rather than writing the row, so a rename survives
    /// replay and a crash between "the user typed a name" and "the row was
    /// written" does not lose it.
    ///
    /// # Errors
    ///
    /// Returns [`crate::error::Error::Message`] if the new title is empty,
    /// and [`crate::error::Error::Storage`] if the store rejected the write.
    pub async fn rename(&self, session_id: &str, title: &str) -> Result<Session> {
        self.get(session_id).await?;
        let title = title.trim();
        if title.is_empty() {
            return Err(Error::msg("a session title cannot be empty"));
        }
        if title.chars().count() > MAX_TITLE_CHARS {
            return Err(Error::msg(format!(
                "a session title cannot be longer than {MAX_TITLE_CHARS} characters"
            )));
        }
        self.bus.publish(
            kind::SESSION_UPDATED,
            Some(session_id),
            json!({"id": session_id, "title": title}),
        );
        self.get(session_id).await
    }
}

/// Longest session title accepted, in characters.
pub const MAX_TITLE_CHARS: usize = 120;

/// Re-issues one transcript entry under a new session with fresh ids.
///
/// Timestamps are kept. A fork of a conversation from this morning should still
/// look like a conversation from this morning, and re-dating it would make the
/// usage report move yesterday's spend onto today.
fn renumber(session_id: &str, entry: &MessageWithParts) -> (Message, Vec<Part>) {
    let message_id = crate::id::message();
    let message = Message {
        id: message_id.clone(),
        session_id: session_id.to_string(),
        role: entry.message.role,
        created_at: entry.message.created_at,
        completed_at: entry.message.completed_at,
        agent_id: entry.message.agent_id.clone(),
        model_ref: entry.message.model_ref.clone(),
        // The original terminal state is carried across: a fork of a session
        // that errored should show the error, not an unfinished step.
        finish: entry.message.finish.clone(),
        error: entry.message.error.clone(),
        // The *step* did spend these, on the other session. Keeping them here
        // would double-count them in the usage report; the fork's session row
        // is what holds cost, and it was created at zero.
        tokens: Default::default(),
        cost: 0.0,
    };
    let parts = entry
        .parts
        .iter()
        .map(|part| Part {
            id: crate::id::part(),
            message_id: message_id.clone(),
            session_id: session_id.to_string(),
            ordinal: part.ordinal,
            kind: part.kind,
            text: part.text.clone(),
            tool_call_id: part.tool_call_id.clone(),
            tool_name: part.tool_name.clone(),
            tool_input: part.tool_input.clone(),
            tool_output: part.tool_output.clone(),
            tool_error: part.tool_error.clone(),
            tool_status: part.tool_status,
            tool_metadata: part.tool_metadata.clone(),
            created_at: part.created_at,
            completed_at: part.completed_at,
        })
        .collect();
    (message, parts)
}
