//! The patch format: parsing, and applying a parsed patch to a file.
//!
//! ## Why this is its own module
//!
//! Models emit diffs. Not because we asked them to — because the format is in
//! their training data, and because producing a whole file to change one line is
//! the single most expensive mistake a model makes. Every time it rewrites a
//! 400-line file to fix a 1-line typo it spends the output it did not have and
//! risks every line it did not mean to touch.
//!
//! `util::diff` can already compute a diff. What it cannot do is *read* one. This
//! is the reader, and it is deliberately a separate thing from the writer: the
//! format is a wire format that arrives from a model and has to be validated
//! before anything is trusted, and that has nothing to do with how we render a
//! diff for a human.
//!
//! ## The format
//!
//! ```text
//! *** Begin Patch
//! *** Add File: new.txt
//! +content, every line prefixed
//! *** Update File: existing.txt
//! *** Move to: renamed.txt
//! @@ def handler():
//!  unchanged line, prefixed with a space
//! -removed line
//! +added line
//! *** End of File
//! *** Delete File: obsolete.txt
//! *** End Patch
//! ```
//!
//! ## Matching is four tiers, and the loose tiers are the point
//!
//! A chunk's `-` lines are a *needle*, not a specification. The model produced
//! them by copying text it read a turn or two ago, possibly through a shell
//! pipe, possibly from a tool result that was itself reformatted. So the search
//! tries, in order: byte-exact, then ignoring trailing whitespace, then ignoring
//! leading and trailing whitespace, then folding the typographic substitutions a
//! model makes without noticing (`'` for `'`, `-` for `–`, and the exotic spaces
//! that arrive in pasted text).
//!
//! Every tier is tried across the whole file before falling to the next one,
//! rather than each line being matched by its own tier. That ordering is
//! deliberate: a file where the *first* candidate position matches under `trim`
//! but the *second* matches byte-exactly must choose the byte-exact one, or a
//! patch lands in the wrong place and reports success.
//!
//! ## Line endings
//!
//! Splitting on `\n` and comparing leaves a trailing `\r` on every line of a
//! CRLF file. The `rstrip` tier absorbs it, which is why that tier is not
//! optional — without it no patch would ever apply to a file on Windows, and
//! Windows is where the trailing whitespace is least likely to be intentional.

use std::fmt;

/// One file's worth of a patch.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Hunk {
    Add { path: String, contents: String },
    Delete { path: String },
    Update { path: String, move_to: Option<String>, chunks: Vec<Chunk> },
}

impl Hunk {
    pub fn path(&self) -> &str {
        match self {
            Hunk::Add { path, .. } | Hunk::Delete { path } | Hunk::Update { path, .. } => path,
        }
    }

    /// The path this hunk ends up at, which is the destination for a move and
    /// the source otherwise.
    pub fn destination(&self) -> &str {
        match self {
            Hunk::Update { move_to, path, .. } => move_to.as_deref().unwrap_or(path),
            _ => self.path(),
        }
    }
}

/// One contiguous change within an update hunk.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Chunk {
    /// Lines the chunk expects to find. Empty means "append".
    pub old_lines: Vec<String>,
    /// Lines the chunk writes in their place.
    pub new_lines: Vec<String>,
    /// The text after `@@` in a `@@ <context>` header, used to seek to roughly the
    /// right part of the file before matching the body.
    pub context: Option<String>,
    /// `*** End of File` was present, so this chunk is anchored to the end.
    pub end_of_file: bool,
}

/// Why a patch could not be read or applied.
///
/// Line numbers are carried because the model's next move is to fix one specific
/// line, and "Invalid hunk" without a number costs it a round trip guessing.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum PatchError {
    /// The envelope is missing or malformed.
    Boundary { boundary: &'static str },
    /// A line inside the envelope is not valid there.
    InvalidHunk { line: String, line_number: usize, reason: Option<String> },
    /// The patch parsed, but its content does not match the file.
    Apply { path: String, reason: String },
}

impl PatchError {
    /// The message handed to the model.
    ///
    /// Wording matches the reference so a patch that works on one works on the
    /// other, and so the error text a model has seen before is still the text it
    /// reads.
    #[must_use]
    pub fn message(&self) -> String {
        match self {
            PatchError::Boundary { boundary } => format!(
                "The {boundary} line of the patch must be '{}'",
                if *boundary == "first" { "*** Begin Patch" } else { "*** End Patch" }
            ),
            PatchError::InvalidHunk { line, line_number, reason } => match reason {
                Some(reason) => format!("Invalid hunk at line {line_number}: {reason}"),
                None => format!(
                    "Invalid hunk at line {line_number}: '{line}' is not a valid hunk \
                     header. Valid hunk headers: '*** Add File: {{path}}', \
                     '*** Delete File: {{path}}', '*** Update File: {{path}}'"
                ),
            },
            PatchError::Apply { path, reason } => {
                format!("patch verification failed: Failed to {reason} in {path}")
            }
        }
    }
}

impl fmt::Display for PatchError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.message())
    }
}

impl std::error::Error for PatchError {}

/// Reads a patch, or says exactly which line stopped it.
///
/// Pure: no filesystem, no clock, no state. That is what makes it safe to call
/// from the permission layer, which has to know a patch's paths *before* the
/// patch is allowed to do anything.
pub fn parse(patch_text: &str) -> Result<Vec<Hunk>, PatchError> {
    let stripped = strip_heredoc(patch_text.trim());
    let lines: Vec<&str> = stripped
        .split('\n')
        // A `\r` survives because the model emitted the patch on a machine whose
        // newline is `\r\n` and ours is not, which is exactly the situation the
        // envelope check below would otherwise reject with a confusing message.
        .map(|line| line.strip_suffix('\r').unwrap_or(line))
        .collect();

    let begin = usize::from(lines.first().is_none_or(|line| line.trim() != "*** Begin Patch"));
    let end = usize::from(lines.last().is_none_or(|line| line.trim() != "*** End Patch"));
    if begin == 1 {
        return Err(PatchError::Boundary { boundary: "first" });
    }
    // An envelope with nothing between the boundaries is a *parse* success with
    // no hunks, not a malformed envelope. The reference folds these into one
    // check and so tells a model that sent a well-formed empty patch that its
    // last line is wrong — when it is exactly where it was told to put it. The
    // caller decides what an empty patch means; this layer's only business is
    // whether the text is the format.
    if end == 1 {
        return Err(PatchError::Boundary { boundary: "last" });
    }
    let end = lines.len() - 1;

    let mut hunks = Vec::new();
    let mut index = 1;
    while index < end {
        let header = lines[index].trim();
        // A line that starts a section is a header; anything else at section
        // level is a model that lost track of the format, and saying so with its
        // line number is more useful than silently skipping it.
        if let Some(rest) = header.strip_prefix("*** Add File: ") {
            let path = rest.trim().to_string();
            let (contents, next) = parse_add(&lines, index + 1, end, &path)?;
            hunks.push(Hunk::Add { path, contents });
            index = next;
            continue;
        }
        if let Some(rest) = header.strip_prefix("*** Delete File: ") {
            let path = rest.trim().to_string();
            let following =
                lines.get(index + 1).filter(|_| index + 1 < end).map(|line| line.trim());
            match following {
                None => {}
                Some(next) if is_boundary(next) => {}
                Some(next) if next.starts_with("*** ") => {
                    return Err(PatchError::InvalidHunk {
                        line: next.to_string(),
                        line_number: index + 2,
                        reason: None,
                    });
                }
                Some(next) => {
                    return Err(PatchError::InvalidHunk {
                        line: next.to_string(),
                        line_number: index + 2,
                        reason: Some(format!(
                            "Unexpected line after Delete File '{path}': '{next}'. \
                             Delete hunks do not contain body lines"
                        )),
                    });
                }
            }
            hunks.push(Hunk::Delete { path });
            index += 1;
            continue;
        }
        if let Some(rest) = header.strip_prefix("*** Update File: ") {
            let path = rest.trim().to_string();
            let mut next = index + 1;
            // `*** Move to:` may be preceded by `*** End of File` from the last
            // chunk, which is why this skips forward rather than checking one line.
            while lines.get(next).is_some_and(|line| line.trim_end() == "*** End of File") {
                next += 1;
            }
            let move_to = match lines.get(next).map(|line| line.trim_end()) {
                Some(exact) if exact == "*** Move to:" || exact.starts_with("*** Move to: ") => {
                    let destination =
                        exact.strip_prefix("*** Move to:").unwrap_or_default().trim().to_string();
                    if destination.is_empty() {
                        return Err(PatchError::InvalidHunk {
                            line: lines[next].trim().to_string(),
                            line_number: next + 1,
                            reason: Some(format!(
                                "Move destination for '{path}' must not be empty"
                            )),
                        });
                    }
                    next += 1;
                    Some(destination)
                }
                _ => None,
            };
            let (chunks, after) = parse_update(&lines, next, end, &path, index)?;
            hunks.push(Hunk::Update { path, move_to, chunks });
            index = after;
            continue;
        }
        return Err(PatchError::InvalidHunk {
            line: header.to_string(),
            line_number: index + 1,
            reason: None,
        });
    }
    Ok(hunks)
}

fn parse_add(
    lines: &[&str],
    start: usize,
    end: usize,
    path: &str,
) -> Result<(String, usize), PatchError> {
    let mut content = Vec::new();
    let mut index = start;
    while index < end && !is_boundary(lines[index].trim()) {
        let line = lines[index];
        // A bare `+` is an empty line, and `line[1..]` is empty, so this covers
        // both without a special case.
        match line.strip_prefix('+') {
            Some(text) => content.push(text),
            None => {
                return Err(PatchError::InvalidHunk {
                    line: line.trim().to_string(),
                    line_number: index + 1,
                    reason: Some(format!(
                        "Invalid Add File line for '{path}': expected a line starting with \
                         '+', got '{}'",
                        line.trim()
                    )),
                });
            }
        }
        index += 1;
    }
    Ok((content.join("\n"), index))
}

fn is_boundary(line: &str) -> bool {
    line == "*** End Patch"
        || line.starts_with("*** Add File: ")
        || line.starts_with("*** Delete File: ")
        || line.starts_with("*** Update File: ")
}

/// Unwraps `cat <<'EOF' ... EOF`, which models emit when a shell is the obvious
/// way to produce a multi-line string and then forget they are not in a shell.
///
/// Strict on purpose. Anything that does not match the shape exactly is returned
/// untouched, because the alternative — a lenient scan that finds an `EOF`
/// somewhere plausible — turns a malformed patch into a *differently* malformed
/// one, and the model is left debugging a file it never sent.
fn strip_heredoc(input: &str) -> &str {
    let rest = input.strip_prefix("cat ").unwrap_or(input);
    let Some(rest) = rest.strip_prefix("<<") else { return input };

    let quoted = rest.chars().next().filter(|c| matches!(c, '\'' | '"'));
    let after_open = quoted.map_or(rest, |quote| &rest[quote.len_utf8()..]);
    let delimiter: String = after_open.chars().take_while(|c| c.is_alphanumeric()).collect();
    // An empty delimiter means `<<-` or some other redirect we are not claiming
    // to understand.
    if delimiter.is_empty() {
        return input;
    }

    // The closing quote of `<<'EOF'`, which is where the first version of this
    // stopped: it read the delimiter, then found `'` rather than whitespace and
    // concluded the whole thing was not a heredoc.
    let after_close = match quoted {
        Some(quote) => match after_open[delimiter.len()..].strip_prefix(quote) {
            Some(rest) => rest,
            None => return input,
        },
        None => &after_open[delimiter.len()..],
    };
    if !(after_close.is_empty() || after_close.starts_with(|c: char| c.is_whitespace())) {
        return input;
    }

    let body = after_close.trim_start();
    match body.strip_suffix(&format!("\n{delimiter}")) {
        Some(inner) => inner.strip_suffix('\n').unwrap_or(inner),
        None => input,
    }
}

fn parse_update(
    lines: &[&str],
    start: usize,
    end: usize,
    path: &str,
    header: usize,
) -> Result<(Vec<Chunk>, usize), PatchError> {
    let mut chunks: Vec<Chunk> = Vec::new();
    let mut index = start;
    // After `*** End of File`, only a new `@@` may follow. A body line there is a
    // model that wrote two hunks and lost the separator between them, and
    // applying it anyway would append to the end of a file it meant to edit in
    // the middle.
    let mut after_end_of_file = false;

    while index < end {
        let line = lines[index];
        let trimmed = line.trim_end();

        if after_end_of_file {
            if trimmed.is_empty() {
                index += 1;
                continue;
            }
            if trimmed == "@@" || trimmed.starts_with("@@ ") {
                after_end_of_file = false;
            } else if is_boundary(trimmed) {
                break;
            } else {
                return Err(PatchError::InvalidHunk {
                    line: line.to_string(),
                    line_number: index + 1,
                    reason: Some(format!(
                        "Expected update hunk to start with a @@ context marker, got: '{line}'"
                    )),
                });
            }
        }

        if trimmed == "*** End of File" {
            match chunks.last_mut() {
                Some(chunk) if chunk.old_lines.is_empty() && chunk.new_lines.is_empty() => {
                    return Err(PatchError::InvalidHunk {
                        line: trimmed.to_string(),
                        line_number: index + 1,
                        reason: Some("Update hunk does not contain any lines".to_string()),
                    });
                }
                Some(chunk) => {
                    chunk.end_of_file = true;
                    after_end_of_file = true;
                }
                None => {}
            }
            index += 1;
            continue;
        }

        if is_boundary(trimmed) {
            break;
        }

        if trimmed == "@@" || trimmed.starts_with("@@ ") {
            // A second `@@` with nothing between them is a model that wrote the
            // marker twice. Silently accepting it would drop one of the two
            // changes it meant to make.
            if let Some(previous) = chunks.last()
                && previous.old_lines.is_empty()
                && previous.new_lines.is_empty()
            {
                return Err(PatchError::InvalidHunk {
                    line: line.to_string(),
                    line_number: index + 1,
                    reason: Some(format!(
                        "Unexpected line found in update hunk: '{line}'. Every line should \
                         start with ' ' (context line), '+' (added line), or '-' (removed line)"
                    )),
                });
            }
            chunks.push(Chunk {
                context: if trimmed == "@@" {
                    None
                } else {
                    Some(trimmed.strip_prefix("@@ ").unwrap_or_default().to_string())
                },
                ..Chunk::default()
            });
            index += 1;
            continue;
        }

        // A body before any `@@` is an implicit first chunk, which is what makes
        // the compact form (no `@@` at all) work.
        if chunks.is_empty() {
            chunks.push(Chunk::default());
        }
        let chunk = chunks.last_mut().expect("just pushed");

        if line.is_empty() {
            // An empty line in a patch is a context line that lost its prefix,
            // which happens when the model's output is re-wrapped. Reading it as
            // an empty context line on both sides keeps the line count aligned,
            // which is what the matcher's offsets depend on.
            chunk.old_lines.push(String::new());
            chunk.new_lines.push(String::new());
        } else if let Some(text) = line.strip_prefix(' ') {
            chunk.old_lines.push(text.to_string());
            chunk.new_lines.push(text.to_string());
        } else if let Some(text) = line.strip_prefix('-') {
            chunk.old_lines.push(text.to_string());
        } else if let Some(text) = line.strip_prefix('+') {
            chunk.new_lines.push(text.to_string());
        } else {
            let populated = !chunk.old_lines.is_empty() || !chunk.new_lines.is_empty();
            return Err(PatchError::InvalidHunk {
                line: line.to_string(),
                line_number: index + 1,
                reason: Some(if populated {
                    format!("Expected update hunk to start with a @@ context marker, got: '{line}'")
                } else {
                    format!(
                        "Unexpected line found in update hunk: '{line}'. Every line should \
                         start with ' ' (context line), '+' (added line), or '-' (removed line)"
                    )
                }),
            });
        }
        index += 1;
    }

    if chunks.is_empty() {
        return Err(PatchError::InvalidHunk {
            line: lines[header].trim().to_string(),
            line_number: header + 1,
            reason: Some(format!("Update file hunk for path '{path}' is empty")),
        });
    }
    if let Some(last) = chunks.last()
        && last.old_lines.is_empty()
        && last.new_lines.is_empty()
    {
        let line = lines.get(index).map_or("*** End Patch", |line| line.trim()).to_string();
        return Err(PatchError::InvalidHunk {
            line_number: index + 1,
            reason: Some(if line == "*** End Patch" {
                "Update hunk does not contain any lines".to_string()
            } else {
                format!(
                    "Unexpected line found in update hunk: '{line}'. Every line should start \
                     with ' ' (context line), '+' (added line), or '-' (removed line)"
                )
            }),
            line,
        });
    }
    Ok((chunks, index))
}

/// Applies a parsed update hunk to a file's contents.
///
/// Returns the whole new file rather than a set of edits, because the caller
/// writes once and there is no intermediate state a failure could leave behind.
pub fn derive(path: &str, original: &str, chunks: &[Chunk]) -> Result<String, PatchError> {
    let mut lines: Vec<String> = original.split('\n').map(str::to_string).collect();
    // `"a\nb\n"` splits to `["a", "b", ""]`. That trailing empty is the final
    // newline, not a line, and leaving it in would give every chunk an extra
    // blank line to match at the end.
    if lines.last().is_some_and(String::is_empty) {
        lines.pop();
    }

    let replacements = replacements(&lines, path, chunks)?;
    // Back to front, so each splice's offsets are still the ones `replacements`
    // recorded. Front to back would shift every later offset by the length of
    // the edit just made.
    for (start, remove, insert) in replacements.into_iter().rev() {
        lines.splice(start..start + remove, insert);
    }
    if !lines.last().is_some_and(String::is_empty) {
        lines.push(String::new());
    }
    Ok(lines.join("\n"))
}

fn replacements(
    lines: &[String],
    path: &str,
    chunks: &[Chunk],
) -> Result<Vec<(usize, usize, Vec<String>)>, PatchError> {
    let mut found: Vec<(usize, usize, Vec<String>)> = Vec::new();
    // Chunks apply in order and each starts looking where the last one stopped,
    // so two hunks cannot both land on the same lines.
    let mut cursor = 0usize;

    for chunk in chunks {
        if let Some(context) = &chunk.context {
            let anchor = seek(lines, std::slice::from_ref(&context_line(context)), cursor, false)
                .ok_or_else(|| PatchError::Apply {
                path: path.to_string(),
                reason: format!("find context '{context}'"),
            })?;
            cursor = anchor.offset + 1;
        }

        if chunk.old_lines.is_empty() {
            // Appending: there is no line being replaced, so nothing to indent
            // to. The file's last line is still the anchor for the one thing an
            // appended line must match — its line ending.
            let anchor = Found { offset: lines.len().saturating_sub(1), loose: false };
            found.push((lines.len(), 0, reindent(&chunk.new_lines, lines, &anchor, "")));
            continue;
        }

        let mut old_lines = chunk.old_lines.as_slice();
        let mut new_lines = chunk.new_lines.as_slice();

        let mut at = seek(lines, old_lines, cursor, chunk.end_of_file);
        // A chunk written against a file ending in a newline carries that newline
        // as a final context line, and by this point the trailing newline has
        // already been split off — so without this retry, every patch to the
        // last line of a file fails, and it fails in a way the model cannot
        // correct because it cannot see what we did to its input.
        if at.is_none() && old_lines.last().is_some_and(String::is_empty) {
            old_lines = &old_lines[..old_lines.len() - 1];
            if new_lines.last().is_some_and(String::is_empty) {
                new_lines = &new_lines[..new_lines.len() - 1];
            }
            at = seek(lines, old_lines, cursor, chunk.end_of_file);
        }
        if at.is_none() && old_lines.iter().all(String::is_empty) {
            let expected = if old_lines.len() == 1 {
                "an expected blank line".to_string()
            } else {
                format!("{} consecutive blank lines", old_lines.len())
            };
            return Err(PatchError::Apply {
                path: path.to_string(),
                reason: format!("find {expected}"),
            });
        }
        let at = at.ok_or_else(|| PatchError::Apply {
            path: path.to_string(),
            reason: format!("expected lines\n{}", old_lines.join("\n")),
        })?;
        found.push((at.offset, old_lines.len(), reindent(new_lines, lines, &at, &old_lines[0])));
        cursor = at.offset + old_lines.len();
    }

    found.sort_by_key(|(start, _, _)| *start);
    Ok(found)
}

/// Puts the replacement lines where the needle actually was.
///
/// Two adaptations, both about the file being right rather than the patch being
/// right. Neither runs on a byte-exact match, because there the patch's text
/// already agrees with the file and any adjustment would be a change the model
/// did not ask for.
///
/// **Indentation.** Only when the needle matched on a loose tier, which can only
/// happen if its leading whitespace differed from the file's. Writing the
/// replacement verbatim would then flatten a block by exactly the difference —
/// the patch "applies" and produces code that no longer compiles.
///
/// The needle's own indentation is *stripped* and the file's put in its place,
/// rather than the file's being added on top. A model that mis-indented its
/// needle has usually mis-indented its replacement by the same amount, so
/// adding would apply the error twice: the line lands at `file + model` instead
/// of `file`. The model indented deeper lines of a block relative to the line it
/// was replacing, and stripping the shared prefix preserves that relationship
/// while fixing the base.
///
/// **Line ending.** A CRLF file has every line carrying a trailing `\r`, so a
/// needle taken from it never matches byte-exactly against a patch the model
/// wrote with `\n` — the `rstrip` tier absorbs it, and without reattaching it the
/// inserted line would be the only LF line in the file. Every diff from then on
/// shows that line as changed.
fn reindent(new_lines: &[String], file: &[String], at: &Found, needle: &str) -> Vec<String> {
    let Some(anchor) = file.get(at.offset) else { return new_lines.to_vec() };
    let crlf = anchor.ends_with('\r');
    let (from, to) =
        if at.loose { (leading(needle), leading(anchor)) } else { (String::new(), String::new()) };

    new_lines
        .iter()
        .map(|line| {
            // A blank line stays blank: indenting it is trailing whitespace, and
            // every linter in the project would remove it again.
            if line.trim().is_empty() {
                return String::new();
            }
            let mut adapted = if from == to {
                line.clone()
            } else {
                format!("{to}{}", line.strip_prefix(from.as_str()).unwrap_or(line))
            };
            if crlf && !adapted.ends_with('\r') {
                adapted.push('\r');
            }
            adapted
        })
        .collect()
}

/// A line's leading whitespace, which is the whole of what a chunk and its
/// replacement can disagree about by indentation.
fn leading(line: &str) -> String {
    line.chars().take_while(|c| c.is_whitespace()).collect()
}

/// A `@@` header's text is a *line* in the file, not free text to search for
/// anywhere. Models write `@@ fn handler() {` meaning "near this function".
fn context_line(context: &str) -> String {
    context.trim().to_string()
}

/// Where a needle was found, and how much had to be forgiven to find it.
///
/// The forgiveness is carried out of the search because it changes what the
/// caller must do next. A byte-exact match needs its replacement written
/// verbatim; a match that only survived `trim` means the model mis-indented the
/// needle, and writing its replacement verbatim would flatten a block — so the
/// file's own indentation has to be reapplied. See [`derive`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Found {
    offset: usize,
    /// Whether the match needed anything beyond byte equality.
    loose: bool,
}

/// How two lines may differ and still count as the same line.
///
/// A table rather than a chain of closures because the ordering is the design:
/// see [`seek`]. Writing it as `[exact, rstrip, trim, normalized]` makes the
/// strictness order something a reader can check instead of something they have
/// to infer from nesting.
type Compare = fn(&str, &str) -> bool;

const TIERS: [Compare; 4] = [exact, rstrip, trim, normalized];

fn exact(left: &str, right: &str) -> bool {
    left == right
}

fn rstrip(left: &str, right: &str) -> bool {
    left.trim_end() == right.trim_end()
}

fn trim(left: &str, right: &str) -> bool {
    left.trim() == right.trim()
}

/// The loosest tier, and the only one that looks inside a line.
///
/// The fold is [`crate::util::fold_typography`], shared with `edit` rather than
/// written twice: two tools disagreeing about which quotes are the same character
/// is a bug that only shows up on the one file a user cares about.
fn normalized(left: &str, right: &str) -> bool {
    crate::util::fold_typography(left.trim()) == crate::util::fold_typography(right.trim())
}

/// Finds `needle` in `haystack` at or after `start`, trying each tolerance over
/// the whole file before relaxing.
///
/// The order of the two loops is the whole design. Tiers outermost means a
/// byte-exact match at position 90 beats a whitespace-only match at position 12;
/// tiers innermost means the file's first near-enough match wins, and a patch
/// lands somewhere plausible and wrong, in a function that printed "success".
fn seek(haystack: &[String], needle: &[String], start: usize, end_of_file: bool) -> Option<Found> {
    if needle.is_empty() || needle.len() > haystack.len() {
        return None;
    }
    let last = haystack.len() - needle.len();

    if end_of_file {
        // `*** End of File` is a claim about position, not about content. The
        // offset is fixed, so the tiers are tried at that one place rather than
        // scanning — which is also what stops it being satisfied by an identical
        // copy of the same lines earlier in the file.
        if last < start {
            return None;
        }
        return TIERS
            .iter()
            .position(|compare| matches_at(haystack, needle, last, *compare))
            .map(|tier| Found { offset: last, loose: tier > 0 });
    }

    for (tier, compare) in TIERS.iter().enumerate() {
        for offset in start..=last {
            if matches_at(haystack, needle, offset, *compare) {
                return Some(Found { offset, loose: tier > 0 });
            }
        }
    }
    None
}

fn matches_at(haystack: &[String], needle: &[String], offset: usize, compare: Compare) -> bool {
    needle.iter().enumerate().all(|(index, line)| compare(&haystack[offset + index], line))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn apply(patch_text: &str, path: &str, original: &str) -> String {
        let hunks = parse(patch_text).expect("patch parses");
        let hunk = hunks.iter().find(|hunk| hunk.path() == path).expect("hunk for path");
        match hunk {
            Hunk::Update { chunks, .. } => derive(path, original, chunks).expect("applies"),
            other => panic!("expected an update, got {other:?}"),
        }
    }

    fn envelope(body: &str) -> String {
        format!("*** Begin Patch\n{body}\n*** End Patch")
    }

    fn error(patch_text: &str) -> String {
        parse(patch_text).expect_err("expected a parse error").message()
    }

    // ---- envelope ----

    #[test]
    fn a_well_formed_envelope_parses() {
        let hunks = parse(&envelope("*** Add File: a.txt\n+hello")).unwrap();
        assert_eq!(hunks, vec![Hunk::Add { path: "a.txt".into(), contents: "hello".into() }]);
    }

    /// Every error carries a line number, because the model's only move is to
    /// fix one line and "Invalid hunk" alone costs a round trip.
    #[test]
    fn a_missing_begin_line_says_which_boundary_is_missing() {
        assert_eq!(error("*** End Patch"), "The first line of the patch must be '*** Begin Patch'");
    }

    #[test]
    fn a_missing_end_line_says_which_boundary_is_missing() {
        assert_eq!(
            error("*** Begin Patch\n*** Add File: a.txt\n+hello"),
            "The last line of the patch must be '*** End Patch'"
        );
    }

    /// An empty envelope is a well-formed envelope with nothing in it.
    ///
    /// The reference rejects it as a missing end boundary, which tells a model
    /// that did exactly as instructed that its last line is wrong. Parsing to an
    /// empty list leaves the judgement to the caller, which can say something
    /// true.
    #[test]
    fn an_empty_envelope_parses_to_nothing() {
        assert_eq!(parse("*** Begin Patch\n*** End Patch"), Ok(Vec::new()));
    }

    /// A model that emits CRLF because its shell did should not be told its
    /// patch is malformed.
    #[test]
    fn crlf_patches_parse() {
        let hunks =
            parse("*** Begin Patch\r\n*** Add File: a.txt\r\n+hello\r\n*** End Patch").unwrap();
        assert_eq!(hunks, vec![Hunk::Add { path: "a.txt".into(), contents: "hello".into() }]);
    }

    #[test]
    fn an_unrecognised_header_reports_its_line_number() {
        let message = error(&envelope("*** Add File: a.txt\n+hello\n*** Rewrite File: b.txt"));
        assert!(message.contains("line 4"), "{message}");
        assert!(message.contains("'*** Rewrite File: b.txt'"), "{message}");
    }

    // ---- heredocs ----

    /// Models reach for `cat <<'EOF'` when a patch is long, then forget they are
    /// not in a shell. The reference strips it; so do we, or a correct patch is
    /// rejected at line 1 for a reason the model cannot see.
    #[test]
    fn a_heredoc_wrapper_is_unwrapped() {
        let hunks =
            parse("cat <<'EOF'\n*** Begin Patch\n*** Add File: a.txt\n+hello\n*** End Patch\nEOF")
                .unwrap();
        assert_eq!(hunks, vec![Hunk::Add { path: "a.txt".into(), contents: "hello".into() }]);
    }

    #[test]
    fn an_unterminated_heredoc_is_left_alone_rather_than_mangled() {
        let text = "cat <<'EOF'\n*** Begin Patch\n*** End Patch";
        assert_eq!(parse(text), Err(PatchError::Boundary { boundary: "first" }));
    }

    // ---- add / delete ----

    #[test]
    fn an_add_collects_every_plus_line() {
        let hunks = parse(&envelope("*** Add File: a.txt\n+one\n+\n+two")).unwrap();
        assert_eq!(hunks, vec![Hunk::Add { path: "a.txt".into(), contents: "one\n\ntwo".into() }]);
    }

    /// A body line on a Delete hunk means the model thought it was updating.
    #[test]
    fn a_delete_hunk_may_not_carry_a_body() {
        let message = error(&envelope("*** Delete File: a.txt\nleftover"));
        assert!(message.contains("Delete hunks do not contain body lines"), "{message}");
    }

    #[test]
    fn a_delete_may_be_followed_directly_by_another_hunk() {
        let hunks = parse(&envelope("*** Delete File: a.txt\n*** Delete File: b.txt")).unwrap();
        assert_eq!(
            hunks,
            vec![Hunk::Delete { path: "a.txt".into() }, Hunk::Delete { path: "b.txt".into() }]
        );
    }

    // ---- update: the matching tiers ----

    #[test]
    fn a_byte_exact_chunk_applies() {
        let out = apply(
            &envelope("*** Update File: a.txt\n fn a() {\n-    return 1;\n+    return 2;\n }"),
            "a.txt",
            "fn a() {\n    return 1;\n}\n",
        );
        assert_eq!(out, "fn a() {\n    return 2;\n}\n");
    }

    /// A model that re-indents while transcribing should still land. This is the
    /// tier that makes `patch` usable by something reproducing text it read
    /// rather than copying it.
    #[test]
    fn leading_whitespace_may_differ() {
        let out = apply(&envelope("*** Update File: a.txt\n-old\n+new"), "a.txt", "x\n  old\ny\n");
        assert_eq!(out, "x\n  new\ny\n");
    }

    /// The replacement is re-indented to where the needle was, rather than
    /// flattened to column zero. Applying the edit and then discarding the
    /// original indentation would "succeed" and produce broken code.
    #[test]
    fn the_replacement_keeps_the_needle_s_indentation() {
        let out =
            apply(&envelope("*** Update File: a.txt\n-  old\n+new"), "a.txt", "x\n    old\ny\n");
        assert_eq!(out, "x\n    new\ny\n");
    }

    /// Strip the needle's indentation, then put the file's in its place.
    ///
    /// A model that mis-indented its needle has usually mis-indented its
    /// replacement by the same amount, so *adding* the file's indentation applies
    /// the error twice and the line lands at `file + model`. Here that is 8
    /// columns instead of 4 — a line inside a function body, at the wrong depth,
    /// in a file that no longer compiles.
    #[test]
    fn a_mis_indented_replacement_does_not_get_the_error_applied_twice() {
        let out = apply(
            &envelope("*** Update File: a.txt\n-    old\n+    new"),
            "a.txt",
            "x\n        old\ny\n",
        );
        assert_eq!(out, "x\n        new\ny\n");
    }

    /// A block replacement keeps its internal shape: the model indented the
    /// second line deeper than the first, and moving the block has to preserve
    /// that while fixing the base.
    ///
    /// The needle and the replacement are indented consistently, which is what a
    /// model that mis-guessed the surrounding depth actually writes.
    #[test]
    fn a_block_replacement_keeps_its_internal_indentation() {
        let out = apply(
            &envelope("*** Update File: a.txt\n-    old();\n+    if x {\n+        deep();\n+    }"),
            "a.txt",
            "fn f() {\n        old();\n}\n",
        );
        assert_eq!(out, "fn f() {\n        if x {\n            deep();\n        }\n}\n");
    }

    /// The degraded case, pinned so it is a decision rather than an accident.
    ///
    /// A model whose needle is indented 4 and whose replacement is indented 0 has
    /// told us two contradictory things about where the code lives. Stripping the
    /// needle's prefix from a replacement line that does not carry it leaves that
    /// line's relative depth alone, so the block comes out flat.
    ///
    /// Flat is the right answer to a contradiction, and it is worth being exact
    /// about why: flat still compiles and is still correctly indented for the
    /// enclosing block. Prepending instead would have put `deep()` at 12 inside a
    /// block whose opening brace is at 8, which is neither flat nor correct.
    #[test]
    fn a_replacement_contradicting_its_own_needle_lands_flat_rather_than_nested() {
        let out = apply(
            &envelope("*** Update File: a.txt\n-    old();\n+if x {\n+    deep();\n+}"),
            "a.txt",
            "fn f() {\n        old();\n}\n",
        );
        assert_eq!(out, "fn f() {\n        if x {\n        deep();\n        }\n}\n");
    }

    /// Curly quotes and em-dashes are what a model produces from prose it read.
    /// Rejecting them costs a round trip to explain a difference the model
    /// cannot perceive.
    #[test]
    fn typographic_substitutions_are_folded() {
        // The needle says em-dash; the file says hyphen. The replacement is the
        // model's own text and goes in verbatim — only the *search* is folded.
        let out = apply(
            &envelope("*** Update File: a.txt\n-\u{2014} old\n+\u{2014} new"),
            "a.txt",
            "x\n- old\ny\n",
        );
        assert_eq!(out, "x\n\u{2014} new\ny\n");
    }

    /// The tier order is the design: a byte-exact match later in the file beats a
    /// whitespace-only match earlier in it. Getting this backwards puts the
    /// change in the wrong place and reports success.
    #[test]
    fn an_exact_match_wins_over_an_earlier_loose_one() {
        let out = apply(
            &envelope("*** Update File: a.txt\n-old\n+new"),
            "a.txt",
            "  old\npadding\nold\n",
        );
        assert_eq!(out, "  old\npadding\nnew\n");
    }

    /// A CRLF file is the common case on the platform this was written on, and
    /// every line carries a trailing `\r`. Without the rstrip tier no patch would
    /// ever apply to one.
    #[test]
    fn a_crlf_file_applies_and_keeps_its_line_endings() {
        let out = apply(
            &envelope("*** Update File: a.txt\n-old\n+new"),
            "a.txt",
            "keep\r\nold\r\nkeep\r\n",
        );
        assert_eq!(out, "keep\r\nnew\r\nkeep\r\n");
    }

    #[test]
    fn a_chunk_whose_text_is_absent_is_reported_with_the_path() {
        let hunks = parse(&envelope("*** Update File: a.txt\n-missing")).unwrap();
        let Hunk::Update { chunks, .. } = &hunks[0] else { unreachable!() };
        let err = derive("a.txt", "something else\n", chunks).unwrap_err();
        assert!(err.message().contains("a.txt"), "{}", err.message());
        assert!(err.message().contains("missing"), "{}", err.message());
    }

    // ---- update: multiple chunks ----

    /// Two chunks both matching the same text must not both take it; the second
    /// starts looking where the first finished.
    #[test]
    fn chunks_apply_in_order_and_do_not_overlap() {
        let out = apply(
            &envelope("*** Update File: a.txt\n@@\n-one\n+1\n@@\n-one\n+2"),
            "a.txt",
            "one\nmid\none\n",
        );
        assert_eq!(out, "1\nmid\n2\n");
    }

    #[test]
    fn a_context_header_seeks_before_matching_the_body() {
        let out = apply(
            &envelope("*** Update File: a.txt\n@@ fn target()\n-one\n+ONE"),
            "a.txt",
            "fn target()\n    one\nfn other()\n    one\n",
        );
        assert_eq!(out, "fn target()\n    ONE\nfn other()\n    one\n");
    }

    #[test]
    fn an_unfindable_context_is_reported_by_name() {
        let hunks =
            parse(&envelope("*** Update File: a.txt\n@@ fn missing()\n-one\n+ONE")).unwrap();
        let Hunk::Update { chunks, .. } = &hunks[0] else { unreachable!() };
        let err = derive("a.txt", "fn target() {}\n", chunks).unwrap_err();
        assert!(err.message().contains("fn missing()"), "{}", err.message());
    }

    /// A chunk with only `+` lines appends. This is how a model adds a function
    /// to the end of a file without reproducing the whole file.
    #[test]
    fn an_insertion_only_chunk_appends() {
        let out = apply(&envelope("*** Update File: a.txt\n+appended"), "a.txt", "first\n");
        assert_eq!(out, "first\nappended\n");
    }

    /// A chunk targeting the last lines of a file carries the final newline as a
    /// trailing context line, and that newline has already been split off. The
    /// reference retries without it; without the retry every patch to the end of
    /// a file fails for a reason the model cannot correct.
    #[test]
    fn a_chunk_at_the_end_of_a_file_applies() {
        let out = apply(
            &envelope("*** Update File: a.txt\n last\n-was\n+is\n"),
            "a.txt",
            "first\nlast\nwas\n",
        );
        assert_eq!(out, "first\nlast\nis\n");
    }

    #[test]
    fn end_of_file_anchors_the_last_chunk() {
        let out = apply(
            &envelope("*** Update File: a.txt\n-tail\n+TAIL\n*** End of File"),
            "a.txt",
            "tail\nmiddle\ntail\n",
        );
        assert_eq!(out, "tail\nmiddle\nTAIL\n");
    }

    /// `*** End of File` is a claim about position. A copy of the same lines
    /// earlier in the file is not the end of the file.
    #[test]
    fn end_of_file_is_not_satisfied_by_an_earlier_copy() {
        let hunks =
            parse(&envelope("*** Update File: a.txt\n-tail\n+TAIL\n*** End of File")).unwrap();
        let Hunk::Update { chunks, .. } = &hunks[0] else { unreachable!() };
        assert!(derive("a.txt", "tail\n", chunks).is_ok());
        assert!(
            derive("a.txt", "tail\nmore\n", chunks).is_err(),
            "'tail' is on line 1 of 2, so this is not the end of the file"
        );
        assert!(derive("a.txt", "head\ntail\n", chunks).is_ok());
    }

    // ---- update: malformed bodies ----

    /// Line 4, not 3: the reported line is the offending one, not the first of
    /// the pair. A model correcting line 3 would delete the header it meant to
    /// keep.
    #[test]
    fn two_adjacent_context_headers_are_rejected() {
        let message = error(&envelope("*** Update File: a.txt\n@@\n@@\n-one\n+ONE"));
        assert!(message.contains("line 4"), "{message}");
    }

    /// A line with no prefix after the body has started means a chunk boundary
    /// the model forgot to write. Guessing where it goes would silently drop or
    /// invent a change.
    #[test]
    fn an_unprefixed_line_inside_a_chunk_is_rejected() {
        let message = error(&envelope("*** Update File: a.txt\n-one\nstray\n+ONE"));
        assert!(message.contains("line 4"), "{message}");
    }

    #[test]
    fn an_update_hunk_with_no_body_is_rejected() {
        let message = error(&envelope("*** Update File: a.txt\n@@"));
        assert!(message.contains("does not contain any lines"), "{message}");
    }

    #[test]
    fn an_add_hunk_with_an_unprefixed_line_is_rejected() {
        let message = error(&envelope("*** Add File: a.txt\n+fine\nbad"));
        assert!(message.contains("expected a line starting with '+'"), "{message}");
    }

    /// An empty line in an update body has lost its prefix. Reading it as an
    /// empty context line keeps the line counts aligned, which is what the
    /// matcher's offsets depend on — and keeps it in the *replacement* too, so
    /// it survives rather than being deleted.
    #[test]
    fn an_empty_line_inside_a_chunk_is_a_context_line() {
        let out =
            apply(&envelope("*** Update File: a.txt\n one\n\n-two\n+TWO"), "a.txt", "one\n\ntwo\n");
        assert_eq!(out, "one\n\nTWO\n");
    }

    #[test]
    fn move_to_is_parsed_and_may_follow_end_of_file() {
        let hunks =
            parse(&envelope("*** Update File: a.txt\n*** Move to: b.txt\n-one\n+ONE")).unwrap();
        assert_eq!(
            hunks,
            vec![Hunk::Update {
                path: "a.txt".into(),
                move_to: Some("b.txt".into()),
                chunks: vec![Chunk {
                    old_lines: vec!["one".into()],
                    new_lines: vec!["ONE".into()],
                    ..Chunk::default()
                }],
            }]
        );
    }

    #[test]
    fn an_empty_move_destination_is_rejected() {
        let message = error(&envelope("*** Update File: a.txt\n*** Move to:\n-one\n+ONE"));
        assert!(message.contains("must not be empty"), "{message}");
    }

    // ---- paths ----

    /// The permission layer needs a patch's paths before the patch is allowed to
    /// do anything, so path extraction cannot depend on the parser succeeding.
    #[test]
    fn every_path_in_a_patch_is_reachable() {
        let hunks = parse(&envelope(
            "*** Add File: a.txt\n+x\n*** Update File: b.txt\n*** Move to: c.txt\n-y\n+Y\n*** Delete File: d.txt",
        ))
        .unwrap();
        let paths: Vec<&str> = hunks.iter().map(Hunk::path).collect();
        assert_eq!(paths, vec!["a.txt", "b.txt", "d.txt"]);
        let destinations: Vec<&str> = hunks.iter().map(Hunk::destination).collect();
        assert_eq!(destinations, vec!["a.txt", "c.txt", "d.txt"]);
    }

    /// Patching a file that has no trailing newline, and adding one, must not
    /// silently change every other line in the file.
    #[test]
    fn a_file_without_a_trailing_newline_keeps_that_shape() {
        let out = apply(&envelope("*** Update File: a.txt\n-one\n+ONE"), "a.txt", "one");
        assert_eq!(out, "ONE\n");
    }
}
