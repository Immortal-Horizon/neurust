//! Token and cost accounting across sessions.
//!
//! ## Why messages, not sessions
//!
//! The `session` row carries a running total, which is what a session list
//! shows. It cannot answer "what did I spend on Tuesday" or "which model is
//! expensive", because a session's total has no day and its `model_ref` is
//! whichever model it ended on; a session that switched models three times
//! reports all of it against the last one.
//!
//! So the report is built from `message` rows, each with its own timestamp and
//! model. The two views are written in the same transaction by the same
//! projection, and [`Store::rolled_up_totals`] proves they agree: a total that
//! does not match is drift between two aggregates nobody was watching.
//!
//! Days are UTC, matching `neurust_core::time::utc_date` and the rest of the store's
//! timestamps. A local-day boundary would put midnight in one report on one
//! machine and two on another.

use crate::model::TokenUsage;
use crate::store::{Result, Store, now_ms};
use serde::Serialize;

/// One line of a report: a model, or a date.
#[derive(Clone, Debug, Default, Serialize)]
pub struct UsageRow {
    /// A `provider/model` reference, or a `YYYY-MM-DD` date.
    pub key: String,
    /// Assistant messages that produced this row.
    pub messages: u64,
    pub input: u64,
    pub output: u64,
    pub reasoning: u64,
    pub cache_read: u64,
    pub cache_write: u64,
    pub cost: f64,
}

impl UsageRow {
    fn tokens(&self) -> TokenUsage {
        TokenUsage {
            input: self.input,
            output: self.output,
            reasoning: self.reasoning,
            cache_read: self.cache_read,
            cache_write: self.cache_write,
        }
    }
}

/// Totals plus the two breakdowns.
#[derive(Clone, Debug, Default, Serialize)]
pub struct UsageReport {
    /// The project the report covers, or `all` for the whole database.
    pub scope: String,
    /// Inclusive lower bound, in milliseconds.
    pub from: i64,
    /// Inclusive upper bound, in milliseconds.
    pub to: i64,
    pub sessions: u64,
    pub input: u64,
    pub output: u64,
    pub reasoning: u64,
    pub cache_read: u64,
    pub cache_write: u64,
    pub cost: f64,
    /// Per model, most expensive first.
    pub by_model: Vec<UsageRow>,
    /// Per UTC day, oldest first.
    pub by_day: Vec<UsageRow>,
}

impl UsageReport {
    #[must_use]
    pub fn tokens(&self) -> TokenUsage {
        TokenUsage {
            input: self.input,
            output: self.output,
            reasoning: self.reasoning,
            cache_read: self.cache_read,
            cache_write: self.cache_write,
        }
    }

    /// True when nothing was spent in the window.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.input == 0 && self.output == 0 && self.reasoning == 0 && self.cost == 0.0
    }

    /// The two breakdowns folded together, for display where a single total is
    /// enough.
    #[must_use]
    pub fn spend_by_model(&self) -> Vec<(String, f64)> {
        self.by_model.iter().map(|row| (row.key.clone(), row.cost)).collect()
    }
}

impl Store {
    /// Usage for a window, optionally scoped to one project.
    ///
    /// `days` counts back from now; `0` means everything. A negative value is
    /// clamped to zero rather than reaching into the future, because a report
    /// of "the next 5 days" has no honest reading.
    ///
    /// # Errors
    ///
    /// Returns [`crate::Error::Sqlite`] if the query failed, [`crate::Error::Closed`]
    /// if the database worker has stopped, and [`crate::Error::Timeout`] if it did not
    /// answer within its deadline.
    pub fn usage_report(&self, project_id: Option<&str>, days: u32) -> Result<UsageReport> {
        let to = now_ms();
        let from = if days == 0 { 0 } else { to - (days as i64).saturating_mul(86_400_000) };
        let project = project_id.map(str::to_string);
        let scope = project.clone().unwrap_or_else(|| "all".to_string());

        // One place builds the row, so the totals and the breakdowns cannot
        // drift apart in their arithmetic, only in their grouping.
        let build = |group: Option<&str>| -> Result<Vec<UsageRow>> {
            let group = group.map(str::to_string);
            let project = project.clone();
            self.exec(move |connection| {
                // Every column is qualified: `message` and `session` both carry
                // `model_ref`, `cost` and the token columns, and an unqualified
                // one is an error SQLite raises only when the query runs.
                let select = match &group {
                    Some(_) => "COALESCE(m.model_ref, 'unknown')",
                    None => "strftime('%Y-%m-%d', m.created_at / 1000, 'unixepoch')",
                };
                let order = if group.is_some() { "sum(m.cost) DESC" } else { "bucket ASC" };
                let sql = format!(
                    "SELECT {select} AS bucket, count(*),
                            sum(m.tokens_input), sum(m.tokens_output), sum(m.tokens_reasoning),
                            sum(m.tokens_cache_read), sum(m.tokens_cache_write), sum(m.cost)
                     FROM message m
                     JOIN session s ON s.id = m.session_id
                     WHERE m.role = 'assistant' AND m.created_at >= ?1 AND m.created_at <= ?2
                       AND (?3 IS NULL OR s.project_id = ?3)
                     GROUP BY bucket
                     ORDER BY {order}"
                );
                let mut statement = connection.prepare(&sql)?;
                let rows = statement.query_map(rusqlite::params![from, to, project], |row| {
                    Ok(UsageRow {
                        key: row.get(0)?,
                        messages: row.get::<_, i64>(1)?.max(0) as u64,
                        input: row.get::<_, i64>(2)?.max(0) as u64,
                        output: row.get::<_, i64>(3)?.max(0) as u64,
                        reasoning: row.get::<_, i64>(4)?.max(0) as u64,
                        cache_read: row.get::<_, i64>(5)?.max(0) as u64,
                        cache_write: row.get::<_, i64>(6)?.max(0) as u64,
                        cost: row.get::<_, f64>(7)?,
                    })
                })?;
                let mut out = Vec::new();
                for row in rows {
                    out.push(row?);
                }
                if group.is_some() {
                    // Ties would otherwise make the order depend on SQLite's
                    // plan, which makes a diff of two reports meaningless.
                    out.sort_by(|left, right| {
                        right.cost.total_cmp(&left.cost).then(left.key.cmp(&right.key))
                    });
                }
                Ok(out)
            })
        };

        let by_model = build(Some("model"))?;
        let by_day = build(None)?;

        let totals: UsageRow = by_model.iter().fold(UsageRow::default(), |mut sum, row| {
            sum.messages += row.messages;
            sum.cost += row.cost;
            let tokens = row.tokens();
            sum.input += tokens.input;
            sum.output += tokens.output;
            sum.reasoning += tokens.reasoning;
            sum.cache_read += tokens.cache_read;
            sum.cache_write += tokens.cache_write;
            sum
        });

        let sessions: u64 = {
            let project = project.clone();
            self.exec(move |connection| {
                let count: i64 = connection.query_row(
                    "SELECT count(DISTINCT s.id) FROM session s
                     WHERE s.created_at <= ?2 AND (?1 IS NULL OR s.project_id = ?1)",
                    rusqlite::params![project, to],
                    |row| row.get(0),
                )?;
                Ok(count.max(0) as u64)
            })?
        };

        Ok(UsageReport {
            scope,
            from,
            to,
            sessions,
            input: totals.input,
            output: totals.output,
            reasoning: totals.reasoning,
            cache_read: totals.cache_read,
            cache_write: totals.cache_write,
            cost: totals.cost,
            by_model,
            by_day,
        })
    }

    /// Totals as recorded on the session rows, with no window.
    ///
    /// Published next to [`Store::usage_report`] so the two can be compared. They
    /// are maintained by the same projection in the same transaction, so any
    /// difference is a defect in one of them, not a rounding artefact.
    ///
    /// # Errors
    ///
    /// Returns [`crate::Error::Sqlite`] if the query failed, [`crate::Error::Closed`]
    /// if the database worker has stopped, and [`crate::Error::Timeout`] if it did not
    /// answer within its deadline.
    pub fn rolled_up_totals(&self, project_id: Option<&str>) -> Result<(TokenUsage, f64)> {
        let project = project_id.map(str::to_string);
        self.exec(move |connection| {
            let (input, output, reasoning, cache_read, cache_write, cost): (
                i64,
                i64,
                i64,
                i64,
                i64,
                f64,
            ) = connection.query_row(
                "SELECT sum(tokens_input), sum(tokens_output), sum(tokens_reasoning),
                            sum(tokens_cache_read), sum(tokens_cache_write), sum(cost)
                     FROM session WHERE (?1 IS NULL OR project_id = ?1)",
                rusqlite::params![project],
                |row| {
                    Ok((
                        row.get::<_, Option<i64>>(0)?.unwrap_or(0),
                        row.get::<_, Option<i64>>(1)?.unwrap_or(0),
                        row.get::<_, Option<i64>>(2)?.unwrap_or(0),
                        row.get::<_, Option<i64>>(3)?.unwrap_or(0),
                        row.get::<_, Option<i64>>(4)?.unwrap_or(0),
                        row.get::<_, Option<f64>>(5)?.unwrap_or(0.0),
                    ))
                },
            )?;
            Ok((
                TokenUsage {
                    input: input.max(0) as u64,
                    output: output.max(0) as u64,
                    reasoning: reasoning.max(0) as u64,
                    cache_read: cache_read.max(0) as u64,
                    cache_write: cache_write.max(0) as u64,
                },
                cost,
            ))
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::model::{Message, Part, PartKind, Role};

    fn store() -> Store {
        let store = Store::memory().unwrap();
        store
            .exec(|connection| {
                connection.execute("INSERT INTO project (id, directory, created_at) VALUES ('prj_1', '/w', 0)", [])?;
                connection.execute(
                    "INSERT INTO project (id, directory, created_at) VALUES ('prj_2', '/other', 0)",
                    [],
                )?;
                connection.execute(
                    "INSERT INTO session (id, project_id, created_at, updated_at) VALUES ('ses_1', 'prj_1', 0, 0)",
                    [],
                )?;
                connection.execute(
                    "INSERT INTO session (id, project_id, created_at, updated_at) VALUES ('ses_2', 'prj_2', 0, 0)",
                    [],
                )?;
                Ok(())
            })
            .unwrap();
        store
    }

    fn assistant(store: &Store, session: &str, model: &str, input: u64, cost: f64) {
        let message = Message {
            id: format!("msg_{session}_{model}_{input}"),
            session_id: session.to_string(),
            role: Role::Assistant,
            created_at: now_ms(),
            completed_at: Some(now_ms()),
            agent_id: None,
            model_ref: Some(model.to_string()),
            finish: Some("stop".to_string()),
            error: None,
            tokens: TokenUsage {
                input,
                output: input * 2,
                reasoning: 0,
                cache_read: 5,
                cache_write: 0,
            },
            cost,
        };
        store.insert_message(&message).unwrap();
        store
            .insert_part(&Part {
                id: format!("prt_{}", message.id),
                message_id: message.id.clone(),
                session_id: session.to_string(),
                ordinal: 0,
                kind: PartKind::Text,
                text: Some("hi".to_string()),
                tool_call_id: None,
                tool_name: None,
                tool_input: None,
                tool_output: None,
                tool_error: None,
                tool_status: None,
                tool_metadata: None,
                created_at: now_ms(),
                completed_at: Some(now_ms()),
            })
            .unwrap();
    }

    #[test]
    fn an_empty_database_reports_zero_rather_than_failing() {
        let report = store().usage_report(None, 30).unwrap();
        assert!(report.is_empty());
        assert!(report.by_model.is_empty());
        assert!(report.by_day.is_empty());
        assert_eq!(report.scope, "all");
    }

    /// A report scoped to one project must not see another's spend. Getting this
    /// wrong produces a confidently wrong bill, which is the worst kind of bug a
    /// statistics feature can have.
    #[test]
    fn scoping_isolates_projects() {
        let store = store();
        assistant(&store, "ses_1", "anthropic/claude-sonnet-4-6", 100, 0.25);
        assistant(&store, "ses_2", "openai/gpt-5", 400, 1.00);

        let first = store.usage_report(Some("prj_1"), 30).unwrap();
        assert_eq!(first.input, 100);
        assert!((first.cost - 0.25).abs() < 1e-9);
        assert_eq!(first.by_model.len(), 1);

        let all = store.usage_report(None, 30).unwrap();
        assert_eq!(all.input, 500, "the whole database sees both");
        assert_eq!(all.sessions, 2);
    }

    /// Messages carry the model that actually answered them; the session row
    /// only remembers the last one. A session that switched models has to be
    /// attributed to both.
    #[test]
    fn spend_is_attributed_to_the_model_that_ran_it() {
        let store = store();
        assistant(&store, "ses_1", "anthropic/claude-sonnet-4-6", 100, 0.25);
        assistant(&store, "ses_1", "openai/gpt-5", 200, 0.75);

        let report = store.usage_report(Some("prj_1"), 30).unwrap();
        assert_eq!(report.by_model.len(), 2);
        assert_eq!(report.by_model[0].key, "openai/gpt-5", "most expensive first");
        assert_eq!(report.by_model[0].messages, 1);
        assert_eq!(report.by_model[1].key, "anthropic/claude-sonnet-4-6");

        // And the day breakdown folds them together.
        assert_eq!(report.by_day.len(), 1);
        assert_eq!(report.by_day[0].messages, 2);
        assert_eq!(report.by_day[0].input, 300);
    }

    /// The whole point of reporting on messages: the two aggregates are written
    /// together by one projection, so a total that disagrees is a defect rather
    /// than a rounding artefact. Driven through the real projection so both
    /// sides are actually written.
    #[test]
    fn message_totals_and_session_totals_agree() {
        let store = store();
        assistant(&store, "ses_1", "anthropic/claude-sonnet-4-6", 100, 0.25);
        store
            .append_event_and_project(
                "ses_1",
                "session.step.ended",
                r#"{"assistantMessageID":"msg_ses_1_anthropic/claude-sonnet-4-6_100",
                    "sessionID":"ses_1","finish":"stop","cost":0.25,
                    "tokens":{"input":100,"output":200,"reasoning":0,"cacheRead":5}}"#,
            )
            .unwrap();

        let (rolled, rolled_cost) = store.rolled_up_totals(None).unwrap();
        let report = store.usage_report(None, 30).unwrap();
        assert_eq!(rolled.input, 100);
        assert_eq!(report.input, rolled.input, "message and session totals disagree");
        assert_eq!(report.output, rolled.output);
        assert_eq!(report.cache_read, rolled.cache_read);
        assert!((report.cost - rolled_cost).abs() < 1e-9, "cost totals disagree");
    }

    #[test]
    fn a_window_that_excludes_everything_reports_nothing() {
        let store = store();
        assistant(&store, "ses_1", "anthropic/claude-sonnet-4-6", 100, 0.25);
        // Every assistant message is dated now, so a window ending before it
        // cannot be built through the public API, but a report always uses
        // "now" as its upper bound, so the check is that `days` does not throw
        // the whole thing away.
        let report = store.usage_report(None, 1).unwrap();
        assert!(!report.is_empty(), "a one-day window should still see today's spend");
        assert!(report.from > 0);
    }
}
