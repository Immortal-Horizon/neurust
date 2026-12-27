//! Bounds model-visible tool output without assuming that the host persists it.

/// A bounded output and optional host-owned reference to its complete value.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Spilled {
    pub text: String,
    pub reference: Option<String>,
    total: usize,
    pub(crate) render_limit: usize,
}

impl Spilled {
    #[must_use]
    pub fn note(&self, max_bytes: usize) -> Option<String> {
        self.reference.as_ref().map(|reference| {
            let note = format!(
                "\n\nThe full output ({} bytes) is retained by the host output store under opaque reference {:?}. A host-provided tool or application operation may retrieve it if authorized.\n",
                self.total, reference
            );
            crate::util::truncate_bytes(&note, max_bytes).0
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
        return Spilled {
            text: text.to_owned(),
            reference: None,
            total: text.len(),
            render_limit: limit,
        };
    }
    let reference = store.and_then(|store| {
        store.store(session_id, call_id, text).ok().filter(|reference| !reference.trim().is_empty())
    });
    let mut spilled =
        Spilled { text: String::new(), reference, total: text.len(), render_limit: limit };
    // The runner appends `note()` after the preview. Reserve its full rendered
    // size here so truncating the preview cannot consume the bytes needed to
    // tell the model how to retrieve the host-retained output.
    let note_bytes = spilled.note(limit).map_or(0, |note| note.len());
    let preview_limit = limit.saturating_sub(note_bytes);
    spilled.text = crate::util::truncate_bytes(text, preview_limit).0;
    spilled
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
        assert_eq!(spilled.text, "0123");
        assert!(spilled.text.len() <= 4);
        assert_eq!(spilled.reference, None);
        assert_eq!(spilled.metadata(), None);
    }

    #[test]
    fn explicit_store_produces_a_readable_opaque_reference() {
        let store = MemoryStore::default();
        let body = "0123456789".repeat(64);
        let spilled = bounded(Some(&store), &body, 256, "session", "call");
        let reference = spilled.reference.as_deref().unwrap();
        assert_eq!(reference, "call");
        assert_eq!(store.read("session", reference).unwrap().as_deref(), Some(body.as_str()));
        assert!(store.read("another-session", reference).unwrap().is_none());
        assert_eq!(spilled.metadata().unwrap()["outputBytes"], body.len());
        assert_eq!(spilled.metadata().unwrap()["outputReference"], reference);
        let remaining = spilled.render_limit.saturating_sub(spilled.text.len());
        let note = spilled.note(remaining).unwrap();
        assert!(note.contains(reference));
        assert!(spilled.text.len() + note.len() <= spilled.render_limit);
    }

    #[test]
    fn valid_utf8_truncation_stays_on_character_boundary() {
        let spilled = bounded(None, "λxy", 1, "session", "call");
        assert!(std::str::from_utf8(spilled.text.as_bytes()).is_ok());
        assert!(spilled.text.is_empty());
    }

    #[test]
    fn final_render_with_oversized_opaque_reference_stays_within_limit() {
        struct LongReference;
        impl ToolOutputStore for LongReference {
            fn store(&self, _: &str, _: &str, _: &str) -> Result<String, String> {
                Ok("opaque".repeat(100))
            }
            fn read(&self, _: &str, _: &str) -> Result<Option<String>, String> {
                Ok(None)
            }
        }

        let store = LongReference;
        for limit in [0, 5, 16, 40, 128] {
            let spilled = bounded(Some(&store), &"λlarge output".repeat(100), limit, "s", "c");
            let mut rendered = spilled.text.clone();
            let remaining = limit.saturating_sub(rendered.len());
            if let Some(note) = spilled.note(remaining) {
                rendered.push_str(&note);
            }
            assert!(rendered.len() <= limit, "{} exceeds {limit}", rendered.len());
            assert!(std::str::from_utf8(rendered.as_bytes()).is_ok());
        }
    }
}
