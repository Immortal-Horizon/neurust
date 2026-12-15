//! User-defined commands: a prompt you write once and invoke by name.
//!
//! ## Why this exists
//!
//! There was a command palette and a test that it only offers commands that
//! exist, but no way for a user to add one. Someone who writes the same
//! four-line prompt every morning has nowhere to put it, so they retype it, and
//! the cost is paid in tokens and typos every day.
//!
//! ## The format
//!
//! A markdown file under `commands/`, `command/`, or the host's dot-directory
//! (`.<name>/commands/`):
//!
//! ```markdown
//! +++
//! description = "Review the current diff"
//! +++
//!
//! Review the changes since HEAD. Run `!`git diff --stat`` first so you know
//! what you are looking at, then report anything that looks wrong.
//! ```
//!
//! The name is the path under the directory, minus the `.md`. `commands/release.md`
//! is `/release`; `commands/deploy/prod.md` is `/deploy/prod`.
//!
//! ## Substitution
//!
//! * `$1` … `$9`, positional. The *highest* index used absorbs the rest of the
//!   line, so `$1` in a command invoked with three arguments keeps the other two
//!   attached rather than dropping them on the floor.
//! * `$ARGUMENTS`: everything after the name.
//! * Neither present, the arguments are appended after a blank line, because a
//!   template that ignores its input should still not silently discard it.
//! * `` !`command` ``: run in the shell, stdout substituted in.
//!
//! Quoted arguments stay together: `$1` given `"two words"` is one argument.

use crate::config::markdown;
use serde::{Deserialize, Serialize};
use std::path::{Path, PathBuf};

/// Frontmatter a command may set.
#[derive(Clone, Debug, Default, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct CommandMeta {
    /// Shown wherever commands are listed. The only field that changes behaviour
    /// of nothing, which is why it is the one worth requiring in practice.
    pub description: Option<String>,
    /// Switch the session to this agent before running.
    pub agent: Option<String>,
    /// Switch the session to this model before running.
    pub model: Option<String>,
    /// Run as a child session rather than on this one.
    pub subagent: Option<bool>,
}

/// A loaded command.
#[derive(Clone, Debug)]
pub struct Command {
    /// Without the leading slash.
    pub name: String,
    pub description: String,
    pub template: String,
    pub agent: Option<String>,
    pub model: Option<String>,
    pub subagent: bool,
    pub source: PathBuf,
}

impl Command {
    /// A one-line summary for a listing.
    #[must_use]
    pub fn summary(&self) -> String {
        if self.description.is_empty() {
            format!("/{}", self.name)
        } else {
            format!("/{} — {}", self.name, self.description)
        }
    }
}

/// Where commands are looked for, nearest first.
///
/// Mirrors `skill_directories`, deliberately: a user who found one convention
/// should not have to learn a second.
///
/// The project's own dot-directory is named by the identity, so a host called
/// `other` looks in `.other/commands` rather than in a directory named for
/// somebody else.
#[must_use]
pub fn directories(root: &Path, identity: &crate::identity::Identity) -> Vec<PathBuf> {
    ["commands", "command"]
        .iter()
        .map(|name| root.join(name))
        .chain(std::iter::once(root.join(identity.project_dir()).join("commands")))
        .collect()
}

/// Loads every command under `root`, nearest directory first.
///
/// Duplicates keep the first, which is the closest, the same rule skills use,
/// so a project command can shadow a global one on purpose rather than by
/// accident of ordering.
#[must_use]
pub fn load(root: &Path, identity: &crate::identity::Identity) -> Vec<Command> {
    let mut seen = std::collections::HashSet::new();
    let mut commands = Vec::new();
    for directory in directories(root, identity) {
        if !directory.is_dir() {
            continue;
        }
        for command in walk(&directory, &directory) {
            if seen.insert(command.name.clone()) {
                commands.push(command);
            }
        }
    }
    commands
}

/// Every `.md` under `base`, named by its path relative to it.
fn walk(base: &Path, directory: &Path) -> Vec<Command> {
    let Ok(entries) = std::fs::read_dir(directory) else { return Vec::new() };
    let mut found = Vec::new();
    for entry in entries.flatten() {
        let path = entry.path();
        if path.is_dir() {
            found.extend(walk(base, &path));
            continue;
        }
        if path.extension().and_then(std::ffi::OsStr::to_str) != Some("md") {
            continue;
        }
        let Some(name) = relative_name(base, &path) else { continue };
        if let Some(command) = load_one(&name, &path) {
            found.push(command);
        }
    }
    // Sorted so the listing is stable; a command list that reorders between runs
    // reads as a different set of commands.
    found.sort_by(|left, right| left.name.cmp(&right.name));
    found
}

/// `commands/deploy/prod.md` → `deploy/prod`.
fn relative_name(base: &Path, path: &Path) -> Option<String> {
    let relative = path.strip_prefix(base).ok()?;
    let with_suffix = relative.to_string_lossy().replace('\\', "/");
    // `strip_suffix` returns a new string; discarding it and using the original
    // would leave `.md` on every name and match nothing at the call site.
    let name = with_suffix.strip_suffix(".md")?;
    if name.is_empty() {
        return None;
    }
    Some(name.to_string())
}

/// Loads one command file.
#[must_use]
pub fn load_one(name: &str, path: &Path) -> Option<Command> {
    let text = match markdown::read_document(path) {
        Ok(text) => text,
        Err(error) => {
            tracing::warn!(path = %path.display(), %error, "ignoring unreadable command document");
            return None;
        }
    };
    let parsed = markdown::parse_toml(&text);
    let meta: CommandMeta = match parsed.data.deserialize() {
        Ok(meta) => meta,
        Err(error) => {
            tracing::warn!(path = %path.display(), %error, "ignoring command with invalid frontmatter");
            return None;
        }
    };
    let template = parsed.body.trim().to_string();
    if template.is_empty() {
        // A command with no body would expand to nothing, and the model would be
        // handed an empty turn as though the user had said something.
        return None;
    }
    Some(Command {
        name: name.to_string(),
        description: meta.description.unwrap_or_default(),
        template,
        agent: meta.agent,
        model: meta.model,
        subagent: meta.subagent.unwrap_or(false),
        source: path.to_path_buf(),
    })
}

/// What a `/name args…` line turned into.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct Expansion {
    /// The prompt to send.
    pub text: String,
    /// The command that produced it.
    pub command: String,
    pub agent: Option<String>,
    pub model: Option<String>,
    pub subagent: bool,
}

/// One piece of a command template before sandboxed shell steps are resolved.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum CommandSegment {
    Text(String),
    Shell(String),
}

/// A command expansion plan. Shell segments are data for the host to execute
/// through its admitted shell path; resolving a plan never starts a process.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ExpansionPlan {
    pub segments: Vec<CommandSegment>,
    pub command: String,
    pub agent: Option<String>,
    pub model: Option<String>,
    pub subagent: bool,
}

impl ExpansionPlan {
    /// Fill shell segments in order and produce the final prompt expansion.
    #[must_use]
    pub fn finish(self, shell_outputs: &[String]) -> Option<Expansion> {
        let expected = self
            .segments
            .iter()
            .filter(|segment| matches!(segment, CommandSegment::Shell(_)))
            .count();
        if expected != shell_outputs.len() {
            return None;
        }
        let mut outputs = shell_outputs.iter();
        let mut text = String::new();
        for segment in self.segments {
            match segment {
                CommandSegment::Text(part) => text.push_str(&part),
                CommandSegment::Shell(_) => text.push_str(outputs.next()?.trim()),
            }
        }
        Some(Expansion {
            text,
            command: self.command,
            agent: self.agent,
            model: self.model,
            subagent: self.subagent,
        })
    }
}

/// Expands a leading `/name` if it names a command.
///
/// `None` means "not a command", which is not an error. `/help` with no `help`
/// command is a message the user wants to send, not a typo to refuse.
pub fn resolve(input: &str, commands: &[Command]) -> Option<Expansion> {
    let plan = plan(input, commands)?;
    if plan.segments.iter().any(|segment| matches!(segment, CommandSegment::Shell(_))) {
        return None;
    }
    plan.finish(&[])
}

/// Builds a side-effect-free plan for a leading `/name` command.
#[must_use]
pub fn plan(input: &str, commands: &[Command]) -> Option<ExpansionPlan> {
    let trimmed = input.trim();
    let body = trimmed.strip_prefix('/')?;
    let (name, rest) = match body.find(char::is_whitespace) {
        Some(at) => (&body[..at], body[at..].trim()),
        None => (body, ""),
    };
    if name.is_empty() {
        return None;
    }
    let command = commands.iter().find(|command| command.name == name)?;
    Some(ExpansionPlan {
        segments: expand_segments(&command.template, rest)?,
        command: command.name.clone(),
        agent: command.agent.clone(),
        model: command.model.clone(),
        subagent: command.subagent,
    })
}

/// Reports why an expansion failed, if it did.
///
/// Separate from [`resolve`] because the two answer different questions.
/// `resolve` asks "is this a command"; this asks "the user clearly meant a
/// command and it could not be built". A shell interpolation that fails is the
/// second: `/deploy` producing a half-expanded prompt would send the model a
/// template with a raw `` !` `` in it and no way to know a step was skipped.
pub fn check_expansion(input: &str, commands: &[Command]) -> std::result::Result<(), String> {
    let trimmed = input.trim();
    let Some(body) = trimmed.strip_prefix('/') else { return Ok(()) };
    let name = body.split(char::is_whitespace).next().unwrap_or_default();
    if commands.iter().any(|command| command.name == name) {
        return Err(format!(
            "/{name} could not be expanded -- a shell step in it failed, so nothing was sent"
        ));
    }
    Ok(())
}

/// Substitutes a template.
///
/// Returns `None` only when a shell interpolation failed, because a command that
/// silently sends a half-expanded prompt is worse than one that says why.
pub fn expand(template: &str, arguments: &str) -> Option<String> {
    let segments = expand_segments(template, arguments)?;
    if segments.iter().any(|segment| matches!(segment, CommandSegment::Shell(_))) {
        return None;
    }
    let mut text = String::new();
    for segment in segments {
        if let CommandSegment::Text(part) = segment {
            text.push_str(&part);
        }
    }
    Some(text)
}

fn expand_segments(template: &str, arguments: &str) -> Option<Vec<CommandSegment>> {
    let catch_all = highest_index(template);
    let mut segments =
        vec![CommandSegment::Text(String::with_capacity(template.len() + arguments.len()))];

    let mut rest = template;
    while let Some(at) = rest.find(['$', '!']) {
        push_text(&mut segments, &rest[..at]);
        let tail = &rest[at..];

        if let Some(after) = tail.strip_prefix("$ARGUMENTS") {
            push_text(&mut segments, arguments);
            rest = after;
            continue;
        }

        if let Some(index) = tail.strip_prefix('$').and_then(take_index) {
            // The highest index used absorbs the rest of the line, so a trailing
            // catch-all is possible and `$1` in a command given three arguments
            // does not quietly drop two of them.
            let value = if catch_all == Some(index) {
                from_nth_word(arguments, index)
            } else {
                nth_word(arguments, index)
            };
            push_text(&mut segments, &value);
            rest = &tail[index.to_string().len() + 1..];
            continue;
        }

        if let Some(after) = tail.strip_prefix("!`") {
            let Some(end) = after.find('`') else {
                // An unterminated `` !` `` is a typo in a template, not a reason to
                // refuse the command; pass it through so the user sees it.
                push_text(&mut segments, "!");
                rest = &tail[1..];
                continue;
            };
            segments.push(CommandSegment::Shell(after[..end].to_string()));
            segments.push(CommandSegment::Text(String::new()));
            rest = &after[end + 1..];
            continue;
        }

        // A `$` or `!` that starts nothing we recognise is just a character.
        push_text(&mut segments, &tail[..1]);
        rest = &tail[1..];
    }
    push_text(&mut segments, rest);

    // A template with no placeholder at all still gets its arguments: dropping
    // them would mean `/review` looked like it worked and did nothing with the
    // branch name the user typed after it.
    let uses_arguments = template.contains("$ARGUMENTS") || catch_all.is_some();
    if !arguments.is_empty() && !uses_arguments {
        push_text(&mut segments, "\n\n");
        push_text(&mut segments, arguments);
    }
    Some(segments)
}

fn push_text(segments: &mut Vec<CommandSegment>, text: &str) {
    if let Some(CommandSegment::Text(current)) = segments.last_mut() {
        current.push_str(text);
    } else {
        segments.push(CommandSegment::Text(text.to_owned()));
    }
}

/// `$1` … `$9`. Returns the number and nothing else, so `$12` is `$1` then a `2`.
fn take_index(after_dollar: &str) -> Option<usize> {
    let first = after_dollar.chars().next()?;
    if !first.is_ascii_digit() || first == '0' {
        return None;
    }
    Some(first.to_digit(10).unwrap_or(0) as usize)
}

/// The largest `$N` a template uses, so the substitution rule knows which one
/// absorbs the remainder.
fn highest_index(template: &str) -> Option<usize> {
    let mut highest: Option<usize> = None;
    let mut rest = template;
    while let Some(at) = rest.find('$') {
        rest = &rest[at + 1..];
        if let Some(index) = take_index(rest) {
            highest = Some(highest.map_or(index, |seen: usize| seen.max(index)));
            rest = &rest[1..];
        }
    }
    highest
}

/// Every word with the byte offset it starts at.
///
/// Quoted runs stay together and the quotes are dropped, so `$1` given
/// `"two words"` is one argument. Offsets are into the *raw* input, which is
/// what lets the catch-all case hand back the user's own text rather than a
/// re-joined approximation of it.
fn words(input: &str) -> Vec<(String, usize)> {
    let mut found: Vec<(String, usize)> = Vec::new();
    let mut current = String::new();
    let mut start: Option<usize> = None;
    let mut quote: Option<char> = None;

    for (at, ch) in input.char_indices() {
        match quote {
            Some(open) if ch == open => quote = None,
            Some(_) => current.push(ch),
            None if ch == '"' || ch == '\'' => {
                quote = Some(ch);
                start.get_or_insert(at);
            }
            None if ch.is_whitespace() => {
                if start.take().is_some() {
                    found.push((std::mem::take(&mut current), start.unwrap_or(at)));
                }
                current.clear();
            }
            None => {
                start.get_or_insert(at);
                current.push(ch);
            }
        }
    }
    if start.is_some() {
        found.push((current, start.unwrap_or(0)));
    }
    found
}

/// The `N`th word, or empty. `/note` with no argument is a command the user
/// invoked, not a failure.
fn nth_word(input: &str, index: usize) -> String {
    words(input).get(index.saturating_sub(1)).map(|(word, _)| word.clone()).unwrap_or_default()
}

/// Everything from the `N`th word onward.
///
/// `$2` in a command given `a b c` is `b c`. Joined from `words` rather than
/// sliced from the raw input, which would carry a closing quote into the result.
fn from_nth_word(input: &str, index: usize) -> String {
    words(input)
        .into_iter()
        .skip(index.saturating_sub(1))
        .map(|(word, _)| word)
        .collect::<Vec<_>>()
        .join(" ")
}

#[cfg(test)]
mod tests {
    use super::*;

    fn command(name: &str, template: &str) -> Command {
        Command {
            name: name.to_string(),
            description: String::new(),
            template: template.to_string(),
            agent: None,
            model: None,
            subagent: false,
            source: PathBuf::from(format!("{name}.md")),
        }
    }

    #[test]
    fn a_command_with_no_arguments_expands_to_its_template() {
        let expanded = resolve("/review", &[command("review", "Review the diff.")])
            .expect("review is a command");
        assert_eq!(expanded.text, "Review the diff.");
        assert_eq!(expanded.command, "review");
    }

    /// A template that ignores its input must not look like it used it.
    #[test]
    fn arguments_are_appended_when_the_template_ignores_them() {
        let expanded = resolve("/review main", &[command("review", "Review the diff.")])
            .expect("review is a command");
        assert!(expanded.text.contains("Review the diff."));
        assert!(
            expanded.text.contains("main"),
            "the branch the user typed was dropped: {}",
            expanded.text
        );
    }

    #[test]
    fn positional_arguments_are_substituted() {
        let expanded = resolve("/merge release main", &[command("merge", "Merge $1 into $2.")])
            .expect("merge is a command");
        assert_eq!(expanded.text, "Merge release into main.");
    }

    /// The highest index absorbs the rest of the line, so a trailing catch-all is
    /// possible: `$1` is one word, `$2` is everything from the second onward.
    #[test]
    fn the_highest_index_absorbs_the_remainder() {
        let expanded =
            resolve("/note a b c", &[command("note", "$1 then $2")]).expect("note is a command");
        assert_eq!(expanded.text, "a then b c");
    }

    /// And it does not reach backwards. `$3` in a command given one argument is
    /// empty, because there is no third argument, expanding it to the last thing
    /// typed would be guessing.
    #[test]
    fn the_catch_all_does_not_reach_backwards() {
        let expanded =
            resolve("/note fix", &[command("note", "Note: $2 $3")]).expect("note is a command");
        assert_eq!(expanded.text, "Note:  ");
    }

    #[test]
    fn quoted_arguments_stay_together() {
        let expanded = resolve("/note \"two words\"", &[command("note", "Note: $1")])
            .expect("note is a command");
        assert_eq!(expanded.text, "Note: two words");
    }

    #[test]
    fn arguments_placeholder_takes_everything() {
        let expanded = resolve("/note a b c", &[command("note", "Args: $ARGUMENTS")])
            .expect("note is a command");
        assert_eq!(expanded.text, "Args: a b c");
    }

    /// `/help` with no `help` command is a message, not a typo to refuse.
    #[test]
    fn an_unknown_slash_command_is_not_a_command() {
        assert!(resolve("/help", &[command("review", "x")]).is_none());
        assert!(resolve("not a command", &[command("review", "x")]).is_none());
        assert!(resolve("/", &[command("review", "x")]).is_none());
    }

    #[test]
    fn a_dollar_that_starts_nothing_is_just_a_character() {
        // `$5` is a placeholder, so with no arguments it is empty; what has to
        // survive untouched is a `$` that is not a placeholder at all.
        let expanded =
            resolve("/c", &[command("c", "price $ and ${x} and $0")]).expect("c is a command");
        assert_eq!(expanded.text, "price $ and ${x} and $0");
    }

    /// A placeholder with no argument behind it is empty, not the literal text.
    #[test]
    fn a_placeholder_with_no_argument_expands_to_nothing() {
        let expanded = resolve("/c", &[command("c", "costs $5")]).expect("c is a command");
        assert_eq!(expanded.text, "costs ");
    }

    #[test]
    fn shell_interpolation_is_a_deferred_plan_segment() {
        let plan = plan("/review", &[command("review", "The diff is:\n!`git diff --stat`\n")])
            .expect("review is a command");
        assert_eq!(
            plan.segments,
            [
                CommandSegment::Text("The diff is:\n".into()),
                CommandSegment::Shell("git diff --stat".into()),
                CommandSegment::Text("\n".into()),
            ]
        );
        let expanded = plan.finish(&["hello\n".into()]).expect("one output per shell step");
        assert_eq!(expanded.text, "The diff is:\nhello\n");
        assert!(resolve("/review", &[command("review", "!`echo hello`")]).is_none());
    }

    /// A shell template is never executed by the pure string-expansion API.
    #[test]
    fn shell_interpolation_requires_the_host_admission_path() {
        assert!(expand("!`exit 3`", "").is_none());
    }

    fn write(root: &Path, name: &str, body: &str) {
        let path = root.join(name);
        if let Some(parent) = path.parent() {
            std::fs::create_dir_all(parent).unwrap();
        }
        std::fs::write(path, body).unwrap();
    }

    #[test]
    fn a_command_is_discovered_and_named_by_its_path() {
        let dir = tempfile::tempdir().unwrap();
        write(
            dir.path(),
            "commands/release.md",
            "+++\ndescription = 'Cut a release'\n+++\n\nBump and tag.\n",
        );
        write(dir.path(), "commands/deploy/prod.md", "Ship it.\n");

        let commands = load(dir.path(), &crate::identity::Identity::anonymous());
        let names: Vec<&str> = commands.iter().map(|c| c.name.as_str()).collect();
        assert_eq!(names, vec!["deploy/prod", "release"], "{names:?}");
        assert_eq!(commands[1].description, "Cut a release");
    }

    /// A command with no body expands to nothing, and the model would be handed
    /// an empty turn as though the user had said something.
    #[test]
    fn an_empty_command_is_not_loaded() {
        let dir = tempfile::tempdir().unwrap();
        write(dir.path(), "commands/blank.md", "+++\ndescription = 'Nothing'\n+++\n\n");
        assert!(load(dir.path(), &crate::identity::Identity::anonymous()).is_empty());
    }

    #[test]
    fn unknown_toml_command_metadata_is_rejected() {
        let dir = tempfile::tempdir().unwrap();
        write(
            dir.path(),
            "commands/release.md",
            "+++\ndescription = 'Cut a release'\nunknown_key = true\n+++\n\nTag it.\n",
        );

        assert!(load(dir.path(), &crate::identity::Identity::anonymous()).is_empty());
    }

    #[test]
    fn the_nearest_directory_wins() {
        let dir = tempfile::tempdir().unwrap();
        write(dir.path(), "commands/release.md", "Global.\n");
        let nested = dir.path().join("project");
        std::fs::create_dir_all(&nested).unwrap();
        write(&nested, "commands/release.md", "Project.\n");
        let commands = load(&nested, &crate::identity::Identity::anonymous());
        assert_eq!(commands.len(), 1);
        assert!(commands[0].template.contains("Project"), "{}", commands[0].template);
    }
}
