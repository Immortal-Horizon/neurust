//! Asking before a query leaves the machine.
//!
//! A self-hosted SearXNG instance is the user's own server, on their own
//! network, answering queries they wrote. Asking before each one would be a
//! dialog nobody wants to dismiss once a day.
//!
//! A hosted provider is different: the query is sent to somebody else, on the
//! user's credit card, on a timer the user did not set. Discovering that from
//! a bill is the failure mode, and a harness that causes it without asking is
//! one the user cannot reason about.
//!
//! So the question is asked once per provider, and the answer is remembered:
//!
//! - **`websearch.consent = true`** in config pre-grants it, for someone who
//!   has already decided and does not want to be asked on every session.
//! - Answering **yes, always** writes a decision to the store, so it survives
//!   restarts.
//! - Answering **yes, this time** is remembered for this process only.
//! - Answering **no** is remembered for this process only, and the provider is
//!   not asked again in it. A refusal that is forgotten and asked again is
//!   nagging, not consent.

use std::sync::Arc;

use picogent_engine::error::Result;
use picogent_engine::log::State;

/// Where a decision is remembered.
///
/// Three places, in order: the config file, this process, and the store. A
/// config `consent = true` wins outright so a user who has decided can say so
/// once; "yes, always" writes a row that outlives the process; "yes, this
/// time" lives in a map that dies with it.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub enum Consent {
    /// Not asked yet, or asked and not answered.
    #[default]
    Unknown,
    Granted,
    Denied,
}

impl Consent {
    #[must_use]
    pub fn decided(self) -> bool {
        self != Consent::Unknown
    }
}

/// The decision, for one provider.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Answer {
    pub granted: bool,
    pub remember: bool,
}

impl Answer {
    #[must_use]
    pub fn always(granted: bool) -> Self {
        Answer { granted, remember: true }
    }

    #[must_use]
    pub fn once(granted: bool) -> Self {
        Answer { granted, remember: false }
    }
}

/// Remembers what the user agreed to.
///
/// Cheap to clone and safe to share: it holds an `Arc` and a mutex, and both
/// are held only for a map lookup.
#[derive(Clone)]
pub struct ConsentGate {
    state: Option<Arc<dyn State>>,
    /// Pre-granted by config, so nothing is ever asked.
    pregranted: bool,
    /// This process's decisions. Keyed by provider id.
    session: Arc<std::sync::Mutex<std::collections::HashMap<String, Consent>>>,
    /// Providers already asked about this process.
    ///
    /// Separate from `session` because "asked and not yet answered" is not the
    /// same as "answered no", and re-asking mid-turn produces two dialogs.
    asked: Arc<std::sync::Mutex<std::collections::HashSet<String>>>,
}

impl ConsentGate {
    #[must_use]
    pub fn new(state: Option<Arc<dyn State>>, pregranted: bool) -> Self {
        ConsentGate {
            state,
            pregranted,
            session: Arc::new(std::sync::Mutex::new(std::collections::HashMap::new())),
            asked: Arc::new(std::sync::Mutex::new(std::collections::HashSet::new())),
        }
    }

    fn key(provider: &str) -> String {
        format!("websearch:consent:{provider}")
    }

    /// What is known about `provider` right now.
    #[must_use]
    pub fn state(&self, provider: &str) -> Consent {
        if self.pregranted {
            return Consent::Granted;
        }
        let session = self.session.lock().unwrap_or_else(|err| err.into_inner());
        if let Some(decided) = session.get(provider) {
            return *decided;
        }
        match self
            .state
            .as_ref()
            .and_then(|state| state.kv_get(&Self::key(provider)).ok().flatten())
        {
            Some(value) if value.as_bool() == Some(true) => Consent::Granted,
            Some(value) if value.as_bool() == Some(false) => Consent::Denied,
            _ => Consent::Unknown,
        }
    }

    /// Whether `provider` has already been put to the user this process.
    ///
    /// Used to tell "not asked yet, please ask" from "asked, waiting on an
    /// answer", which are the same to the user and very different to the model.
    #[must_use]
    pub fn has_asked(&self, provider: &str) -> bool {
        self.asked.lock().unwrap_or_else(|err| err.into_inner()).contains(provider)
    }

    /// Records an answer, for now or for good.
    ///
    /// A durable write that fails still records the session answer: forgetting
    /// that the user said yes is worse than asking once more next session.
    ///
    /// # Errors
    ///
    /// Returns [`picogent_engine::error::Error::Storage`] if the durable write
    /// failed. The session answer is recorded either way.
    pub fn record(&self, provider: &str, answer: Answer) -> Result<()> {
        let decided = if answer.granted { Consent::Granted } else { Consent::Denied };
        self.session
            .lock()
            .unwrap_or_else(|err| err.into_inner())
            .insert(provider.to_string(), decided);
        self.mark_asked(provider);
        if answer.remember
            && let Some(state) = self.state.as_ref()
        {
            state.kv_set(&Self::key(provider), &serde_json::Value::Bool(answer.granted))?;
        }
        Ok(())
    }

    fn mark_asked(&self, provider: &str) {
        self.asked.lock().unwrap_or_else(|err| err.into_inner()).insert(provider.to_string());
    }

    /// Notes that the user is being asked, without recording an answer.
    pub fn mark_asked_now(&self, provider: &str) {
        self.mark_asked(provider);
    }

    /// Takes back an undecided ask.
    ///
    /// For a question that was dismissed, interrupted, or never reached anybody.
    /// None of those is a decision, and the "asked" mark outliving them would
    /// mean the next turn quietly proceeds on a question nobody ever saw.
    pub fn clear_asked(&self, provider: &str) {
        self.asked.lock().unwrap_or_else(|err| err.into_inner()).remove(provider);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use picogent_engine::memory::Memory;

    fn gate(state: Option<Arc<dyn State>>, pregranted: bool) -> ConsentGate {
        ConsentGate::new(state, pregranted)
    }

    fn provider() -> &'static str {
        "tavily"
    }

    #[test]
    fn nothing_is_decided_until_asked() {
        let gate = gate(None, false);
        assert_eq!(gate.state(provider()), Consent::Unknown);
        assert!(!gate.has_asked(provider()));
    }

    /// A refusal that is forgotten and asked again is nagging.
    #[test]
    fn a_refusal_is_remembered_for_the_process() {
        let gate = gate(None, false);
        gate.record(provider(), Answer::once(false)).expect("record");
        assert_eq!(gate.state(provider()), Consent::Denied);
        assert!(gate.has_asked(provider()));
    }

    #[test]
    fn an_answer_is_scoped_to_its_provider() {
        let gate = gate(None, false);
        gate.record("tavily", Answer::once(true)).expect("record");
        assert_eq!(gate.state("tavily"), Consent::Granted);
        assert_eq!(gate.state("exa"), Consent::Unknown, "granting one provider granted another");
    }

    /// Config is the "I have already decided" path.
    #[test]
    fn config_pregrants_without_asking() {
        let gate = gate(None, true);
        assert_eq!(gate.state(provider()), Consent::Granted);
    }

    /// The point of "always": a decision that does not come back next session
    /// is not a decision.
    #[test]
    fn always_survives_a_new_process() {
        let memory = Arc::new(Memory::new());
        gate(Some(picogent_engine::memory::storage(&memory).state().clone()), false)
            .record(provider(), Answer::always(true))
            .expect("record");
        assert_eq!(gate(Some(memory), false).state(provider()), Consent::Granted);
    }

    #[test]
    fn a_refusal_can_also_be_made_durable() {
        let memory = Arc::new(Memory::new());
        gate(Some(picogent_engine::memory::storage(&memory).state().clone()), false)
            .record(provider(), Answer::always(false))
            .expect("record");
        assert_eq!(gate(Some(memory), false).state(provider()), Consent::Denied);
    }

    /// "Asked" and "answered no" are different, and conflating them either
    /// double-asks or forgets a refusal.
    #[test]
    fn asking_is_not_answering() {
        let gate = gate(None, false);
        gate.mark_asked_now(provider());
        assert!(gate.has_asked(provider()));
        assert_eq!(gate.state(provider()), Consent::Unknown, "being asked recorded as an answer");
    }
}
