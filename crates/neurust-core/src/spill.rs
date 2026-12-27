//! Bounds model-visible tool output without assuming that the host persists it.

/// Stable reference prefix understood by tools that opt into reading stored
/// output. The store-specific identifier remains opaque to the engine.
pub const REFERENCE_PREFIX: &str = "neurust-output://";

/// A bounded output and optional host-owned reference to its complete value.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Spilled {
    pub text: String,
    pub reference: Option<String>,
    total: usize,
}

impl Spilled {
    #[must_use]
    pub fn note(&self) -> Option<String> {
        self.reference.as_ref().map(|reference| {
            format!(
                "\n\nThe full output ({} bytes) is retained by the host output store under opaque reference {:?}. A host-provided tool or application operation may retrieve it if authorized.\n",
                self.total, reference
            )
        })
    }

    #[must_use]
    pub fn metadata(&self) -> Option<serde_json::Value> {
        self.reference.as_ref().map(|reference| {
            serde_json::json!({
                "outputReference": reference,
                "outputBytes": self.total,
            })
        })
    }
}

/// Bound output, optionally persisting the complete text through an explicit
/// host capability. Store failures degrade to truncation, never to implicit IO.
#[must_use]
pub fn bounded(
    store: Option<&dyn crate::tool::ToolOutputStore>,
    text: &str,
    limit: usize,
    session_id: &str,
    call_id: &str,
) -> Spilled {
    if text.len() <= limit {
        return Spilled { text: text.to_owned(), reference: None, total: text.len() };
    }
    let (bounded, _) = crate::util::truncate_bytes(text, limit);
    let reference = store.and_then(|store| {
        store
            .store(session_id, call_id, text)
            .ok()
            .filter(|reference| !reference.trim().is_empty())
            .map(|reference| format!("{REFERENCE_PREFIX}{reference}"))
    });
    Spilled { text: bounded, reference, total: text.len() }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tool::ToolOutputStore;
    use std::sync::Mutex;

    #[derive(Default)]
    struct MemoryStore(Mutex<Vec<(String, String, String)>>);

    impl crate::tool::ToolOutputStore for MemoryStore {
        fn store(&self, session: &str, call: &str, text: &str) -> Result<String, String> {
            self.0.lock().unwrap().push((session.to_owned(), call.to_owned(), text.to_owned()));
            Ok(call.to_owned())
        }

        fn read(&self, session: &str, reference: &str) -> Result<Option<String>, String> {
            Ok(self
                .0
                .lock()
                .unwrap()
                .iter()
                .find(|(owner, call, _)| owner == session && call == reference)
                .map(|(_, _, text)| text.clone()))
        }
    }

    #[test]
    fn default_overflow_only_truncates_and_has_no_side_effect() {
        let spilled = bounded(None, "0123456789", 4, "session", "call");
        assert!(spilled.text.starts_with("0123"));
        assert!(spilled.text.contains("[truncated]"));
        assert_eq!(spilled.reference, None);
        assert_eq!(spilled.metadata(), None);
    }

    #[test]
    fn explicit_store_produces_a_readable_opaque_reference() {
        let store = MemoryStore::default();
        let spilled = bounded(Some(&store), "0123456789", 4, "session", "call");
        let reference = spilled.reference.as_deref().unwrap();
        assert_eq!(reference, "neurust-output://call");
        assert_eq!(
            store
                .read("session", reference.trim_start_matches(REFERENCE_PREFIX))
                .unwrap()
                .as_deref(),
            Some("0123456789")
        );
        assert!(
            store
                .read("another-session", reference.trim_start_matches(REFERENCE_PREFIX))
                .unwrap()
                .is_none()
        );
        assert_eq!(spilled.metadata().unwrap()["outputBytes"], 10);
    }

    #[test]
    fn valid_utf8_truncation_stays_on_character_boundary() {
        let spilled = bounded(None, "λxy", 1, "session", "call");
        assert!(std::str::from_utf8(spilled.text.as_bytes()).is_ok());
        assert!(spilled.text.contains("[truncated]"));
    }
}
