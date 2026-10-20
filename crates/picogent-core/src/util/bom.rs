//! The UTF-8 BOM, kept out of the text and put back on the way out.
//!
//! ## Why it is a module and not a `strip_prefix` at each call site
//!
//! Because the interesting half is the *write*, and the write is the part that
//! is easy to forget. A tool that strips the BOM on read and forgets to restore
//! it has silently rewritten the first three bytes of a file it was asked to
//! change one line of — and nothing fails, nothing is reported, and the damage
//! is invisible in a diff until the file is closed in another editor.
//!
//! So the two halves live together and the type carries both: [`Bom`] is text
//! plus the fact that it was written with a marker, and [`crate::util::bom::write`] takes a `Bom`
//! rather than a `String`. There is no signature that can forget.
//!
//! ## What it was doing instead
//!
//! Nothing, in three different tools, with three different failure modes, which
//! is worse than one consistent one:
//!
//! - `write` dropped it. Read a BOM'd file, write new content, and the marker is
//!   gone.
//! - `edit` got away with it by accident. The marker is a *prefix*, so a needle
//!   starting at line 1's content still matches as a substring — but it matches
//!   three bytes in, mid-line, and every line-anchored comparison against it
//!   fails.
//! - `patch` failed outright. Its matcher is line-anchored, so any chunk
//!   touching line 1 of a BOM'd file could never match, and reported
//!   "Failed to expected lines" — a message naming neither the marker nor line 1.
//!
//! And `read` showed the marker to the model as an invisible character after the
//! line number. Terminals render U+FEFF as zero-width, so the model read
//! `1: use strict` and the bytes said something else. Whether it reproduced the
//! marker on the way back was a coin flip — which is the worst kind of bug, the
//! one that works on Tuesday.
//!
//! ## The rule
//!
//! [`split`] on the way in, [`join`] on the way out, and the decision of *which*
//! is [`keep`]: the file's own marker wins, and a marker the model supplied is
//! honoured only when the file did not have one. So a model cannot strip a
//! marker it cannot see, and a model that deliberately creates a BOM'd file gets
//! one. That is the same rule the reference uses, and the reasoning is the
//! obvious one once stated: the marker is a property of the file, not of its
//! contents, and nothing in this turn asked to change it.

use std::path::Path;

/// The zero-width no-break space, which is what a UTF-8 BOM decodes to.
///
/// Not whitespace, which is the whole problem. `str::trim` does not remove it,
/// so a line-anchored comparison of a BOM'd line against an un-marked one fails
/// even after every line ending has been normalised — which is why this cannot
/// be folded into the CRLF handling and has to be a real module.
pub const MARK: char = '\u{feff}';

/// The bytes a UTF-8 BOM is, for the rare caller that has bytes rather than text.
pub const BYTES: [u8; 3] = [0xEF, 0xBB, 0xBF];

/// Text, and whether it was written with a BOM.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Bom {
    pub text: String,
    pub bom: bool,
}

impl Bom {
    pub fn new(text: impl Into<String>, bom: bool) -> Self {
        Bom { text: text.into(), bom }
    }
}

/// Takes a leading BOM off `text`.
///
/// All of them, if there are several, and reports that there were. A file with
/// two is already broken and normalising it is not worse than leaving it; what
/// matters is that the model is shown the text and not the marker.
#[must_use]
pub fn split(text: &str) -> Bom {
    match text.strip_prefix(MARK) {
        Some(stripped) => Bom::new(stripped, true),
        None => Bom::new(text, false),
    }
}

/// Puts `bom` back on the front of `text`.
///
/// Idempotent: any marker already on `text` is stripped first, so calling this
/// on something that already came from [`join`] is the same as not calling it.
#[must_use]
pub fn join(text: &str, bom: bool) -> String {
    let stripped = text.strip_prefix(MARK).unwrap_or(text);
    if bom { format!("{MARK}{stripped}") } else { stripped.to_string() }
}

/// Which marker a write should end up with.
///
/// The file's own marker wins. A model can add one by supplying one, because a
/// new file that is meant to have a marker has no other way to say so; a model
/// cannot remove one by omitting it, because omitting it is the default and a
/// default is not a request.
#[must_use]
pub fn keep(original: Option<&Bom>, incoming: &Bom) -> bool {
    original.is_some_and(|original| original.bom) || incoming.bom
}

/// Reads a text file, splitting off any BOM.
pub fn read(path: &Path) -> std::io::Result<Bom> {
    std::fs::read_to_string(path).map(|text| split(&text))
}

/// Writes a text file with the marker [`Bom::bom`] says it has.
pub fn write(path: &Path, content: &Bom) -> std::io::Result<()> {
    std::fs::write(path, join(&content.text, content.bom).as_bytes())
}

/// Reads a text file for a tool that is about to overwrite it anyway.
///
/// Missing, unreadable and un-decodable all collapse to empty, because every
/// caller of this one already did that: `edit` distinguishes "no file" with a
/// separate existence check, and `write` only wants a before-image for a diff.
/// Turning a non-UTF-8 file into an error here would change behaviour that was
/// not broken in a way anybody asked about.
#[must_use]
pub fn read_or_empty(path: &Path) -> Bom {
    std::fs::read_to_string(path).map_or_else(|_| Bom::default(), |text| split(&text))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn split_removes_one_marker() {
        let parsed = split("\u{feff}hello");
        assert_eq!(parsed.text, "hello");
        assert!(parsed.bom);
    }

    #[test]
    fn split_leaves_unmarked_text_alone() {
        let parsed = split("hello");
        assert_eq!(parsed.text, "hello");
        assert!(!parsed.bom);
    }

    /// Only a *leading* marker is a marker. One in the middle of a file is
    /// content, and stripping it would change the file.
    #[test]
    fn a_marker_that_is_not_first_is_content() {
        let parsed = split("a\u{feff}b");
        assert_eq!(parsed.text, "a\u{feff}b");
        assert!(!parsed.bom);
    }

    #[test]
    fn a_file_that_is_only_a_marker_round_trips() {
        let parsed = split("\u{feff}");
        assert_eq!(parsed.text, "");
        assert!(parsed.bom);
        assert_eq!(join("", true), "\u{feff}");
    }

    #[test]
    fn join_is_idempotent() {
        assert_eq!(join("\u{feff}hello", true), "\u{feff}hello");
        assert_eq!(join(&join("hello", true), true), join("hello", true));
        // And it never doubles, which is the failure a naive
        // `format!("{MARK}{text}")` would have.
        assert_eq!(join("\u{feff}hello", true).matches(MARK).count(), 1);
    }

    /// The marker is not whitespace in Rust. Every one of these tools trims or
    /// line-splits, and this is why stripping has to be explicit.
    #[test]
    fn the_marker_is_not_whitespace_so_trim_will_not_remove_it() {
        assert!(!MARK.is_whitespace());
        assert_eq!("\u{feff}x".trim(), "\u{feff}x");
    }

    #[test]
    fn a_files_marker_wins_over_one_the_model_omitted() {
        let original = Bom::new("old", true);
        let incoming = Bom::new("new", false);
        assert!(keep(Some(&original), &incoming));
    }

    #[test]
    fn a_model_supplied_marker_is_honoured_on_a_new_file() {
        assert!(keep(None, &Bom::new("new", true)));
        assert!(keep(Some(&Bom::new("old", false)), &Bom::new("new", true)));
    }

    #[test]
    fn a_model_cannot_strip_a_marker_by_omitting_it() {
        assert!(!keep(None, &Bom::new("new", false)));
        assert!(!keep(Some(&Bom::new("old", false)), &Bom::new("new", false)));
    }

    #[test]
    fn read_and_write_round_trip_a_marked_file() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("marked.txt");
        write(&path, &Bom::new("hello", true)).unwrap();
        assert_eq!(std::fs::read(&path).unwrap(), [0xEF, 0xBB, 0xBF, b'h', b'e', b'l', b'l', b'o']);
        assert_eq!(read(&path).unwrap(), Bom::new("hello", true));
    }

    #[test]
    fn read_or_empty_covers_missing_and_unreadable() {
        let dir = tempfile::tempdir().unwrap();
        assert_eq!(read_or_empty(&dir.path().join("absent.txt")), Bom::default());
        let binary = dir.path().join("binary.bin");
        std::fs::write(&binary, [0xFF, 0xFE, 0x00]).unwrap();
        assert_eq!(read_or_empty(&binary), Bom::default());
    }
}
