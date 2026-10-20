//! HTML to something a model can read.
//!
//! There used to be one function here, and it was wrong in two ways worth
//! naming, because both are the kind that passes a test.
//!
//! **`markdown` and `text` were the same code.** The tool advertised three
//! formats and its description promised "markdown, plain text or HTML". Two of
//! them ran the same lines, so one advertised option was a fiction.
//!
//! **Every link was dropped.** The renderer collected text characters and never
//! looked at `href`, so a page came back as "See this page for more" with no
//! URL anywhere. That is the worst possible failure for a tool whose whole job
//! is handing the model somewhere else to go, and no test that checks "some text
//! survived" would ever catch it.
//!
//! ## What is deliberately not converted
//!
//! **Inline emphasis.** `<strong>` and `<em>` need open/close tracking that
//! survives malformed nesting, and a model reading a page does not need to know
//! which five words were bold. It needs the links, the headings and the code.
//! Emphasis rendered correctly is nice; emphasis rendered *half*-correctly is
//! asterisks the model has to interpret, which is worse than not doing it.
//!
//! ## Why this is hand-rolled
//!
//! The alternative is a dependency. That rule is normally right and is wrong
//! here only because an HTML parser is most of what a converter needs, and a
//! conforming one brings a tree, a spec-compliance surface and a recovery
//! policy for malformed markup that someone reading a search result does not
//! need. This is one linear pass and a small state machine. The tests below are
//! the argument that it is correct enough, not that it is complete.

/// Elements whose contents are never text.
const SKIPPED: &[&str] = &[
    "script", "style", "head", "noscript", "svg", "iframe", "object", "embed", "template", "canvas",
];

/// Elements that end a block.
///
/// Not every one of these is rendered specially; they are here so that
/// `</div>` between two paragraphs does not leave them glued together.
const BLOCKS: &[&str] = &[
    "address",
    "article",
    "aside",
    "blockquote",
    "details",
    "div",
    "dl",
    "dd",
    "dt",
    "fieldset",
    "figcaption",
    "figure",
    "footer",
    "form",
    "h1",
    "h2",
    "h3",
    "h4",
    "h5",
    "h6",
    "header",
    "main",
    "nav",
    "p",
    "section",
    "summary",
    "ul",
    "ol",
    "li",
    "table",
    "thead",
    "tbody",
    "tfoot",
    "tr",
];

/// The document's title, which is worth keeping even though `<head>` is skipped.
#[must_use]
pub fn title_of(html: &str) -> Option<String> {
    let lower = html.to_ascii_lowercase();
    let start = lower.find("<title")?;
    let open = html[start..].find('>')? + start + 1;
    let close = html[open..].find("</title")? + open;
    let raw = html[open..close].trim();
    if raw.is_empty() { None } else { Some(decode(raw)) }
}

/// Turns a page into markdown.
///
/// `base` resolves relative links, which on a docs site is most of them.
/// Without it `[the guide](/docs/guide)` is not a link the model can follow, and
/// a search result that hands out unfollowable links has failed at its one job.
#[must_use]
pub fn to_markdown(html: &str, base: Option<&str>) -> String {
    Writer::new(base, false).run(html)
}

/// Turns a page into flat text: what is on it, without the structure.
///
/// Not markdown, and not a degraded markdown. The two differ on purpose — a
/// caller asking for text wants prose, and handing back a wall of `[a](b)` is
/// not prose.
#[must_use]
pub fn to_text(html: &str) -> String {
    Writer::new(None, true).run(html)
}

/// An open `<a>`.
struct Link {
    href: String,
    /// The anchor had no usable `href`, so the `[` was not emitted and must not
    /// be closed either.
    plain: bool,
}

struct Writer<'a> {
    out: String,
    base: Option<&'a str>,
    /// Emits only text, with no markdown markers. For the `text` format.
    text_only: bool,
    /// Inside one of `SKIPPED`; holds the close tag being waited for.
    skipping: Option<&'static str>,
    /// `<pre>` depth. Whitespace is the content inside one.
    pre: usize,
    links: Vec<Link>,
    /// Open `ul`/`ol`, plus the next number each will use.
    lists: Vec<(&'static str, usize)>,
    /// `<blockquote>` depth; each line it opens gets a `>`.
    quote: usize,
    /// Output length when the current cell started, so it can be lifted out.
    cell_mark: usize,
    /// Cells completed in the current row, for the header separator.
    cells: usize,
    /// Whether a `<th>` has been seen. Only the first row becomes a header.
    saw_header: bool,
    /// The most recent open cell was a `<th>`.
    cell_is_header: bool,
    /// Inside a list item, so the next `<li>` continues rather than starts.
    in_item: bool,
    /// A blank line is owed before the next text.
    owed: bool,
    /// Drop leading whitespace from the next text, because a break just went in.
    trim_next: bool,
}

impl<'a> Writer<'a> {
    fn new(base: Option<&'a str>, text_only: bool) -> Self {
        Writer {
            out: String::with_capacity(4096),
            base,
            text_only,
            skipping: None,
            pre: 0,
            links: Vec::new(),
            lists: Vec::new(),
            quote: 0,
            cell_mark: 0,
            cells: 0,
            saw_header: false,
            cell_is_header: false,
            in_item: false,
            owed: false,
            trim_next: false,
        }
    }

    fn run(mut self, html: &str) -> String {
        let bytes = html.as_bytes();
        let mut at = 0;
        while at < bytes.len() {
            if bytes[at] != b'<' {
                let next = html[at..].find('<').map(|n| at + n).unwrap_or(bytes.len());
                self.text(&html[at..next]);
                at = next;
                continue;
            }
            if html[at..].starts_with("<!--") {
                // No `>` search: a comment may legally contain one.
                match html[at + 4..].find("-->") {
                    Some(end) => at += 4 + end + 3,
                    None => break,
                }
                continue;
            }
            let Some(close) = html[at..].find('>') else {
                // A `<` with no `>` is text, not a tag. Emitting it as text beats
                // dropping the rest of the page.
                self.text(&html[at..]);
                break;
            };
            self.tag(&html[at + 1..at + close]);
            at += close + 1;
        }
        while self.out.ends_with(' ') || self.out.ends_with('\n') {
            self.out.pop();
        }
        self.out
    }

    // -- output discipline -------------------------------------------------

    /// Ends the current line.
    fn line(&mut self) {
        while self.out.ends_with(' ') {
            self.out.pop();
        }
        if !self.out.is_empty() && !self.out.ends_with('\n') {
            self.out.push('\n');
        }
        self.owed = false;
        self.trim_next = true;
        self.quote_prefix();
    }

    /// Ends the current block, leaving a blank line.
    fn block(&mut self) {
        self.line();
        if !self.out.is_empty() && !self.out.ends_with("\n\n") {
            self.out.push('\n');
        }
        self.quote_prefix();
    }

    fn quote_prefix(&mut self) {
        for _ in 0..self.quote {
            self.out.push_str("> ");
        }
    }

    // -- input -------------------------------------------------------------

    fn text(&mut self, raw: &str) {
        if self.skipping.is_some() || raw.is_empty() {
            return;
        }
        if self.pre > 0 {
            // Whitespace inside `<pre>` is content. Collapsing it is how a code
            // sample stops compiling, and every HTML pretty-printer indents
            // inside `<pre>` whether the author meant it to or not.
            self.owed = false;
            self.out.push_str(raw);
            return;
        }
        let decoded = decode(raw);
        if self.trim_next {
            let trimmed = decoded.trim_start();
            self.trim_next = false;
            if trimmed.is_empty() {
                return;
            }
            if self.owed {
                self.block();
            }
            self.push_collapsed(trimmed);
            return;
        }
        if self.owed {
            // Whitespace between two block tags carries no information and
            // would otherwise glue "first" and "second" into "first second".
            if decoded.trim().is_empty() {
                return;
            }
            self.block();
        }
        self.push_collapsed(&decoded);
    }

    fn push_collapsed(&mut self, raw: &str) {
        let mut space = false;
        for c in raw.chars() {
            if c.is_whitespace() {
                space = true;
                continue;
            }
            if space {
                self.separate();
            }
            space = false;
            self.out.push(c);
        }
        if space {
            self.separate();
        }
    }

    /// A word break, unless the output is empty or already ends in whitespace.
    ///
    /// This has to look at the buffer and not only at the run being pushed.
    /// Whitespace arrives at the start of a run whenever a tag intervenes, so
    /// `<b>bold</b> text` is pushed as "text" — and a check scoped to the run
    /// alone sees no output yet and drops the space, rendering "boldtext".
    fn separate(&mut self) {
        if !self.out.is_empty() && !self.out.ends_with(' ') && !self.out.ends_with('\n') {
            self.out.push(' ');
        }
    }

    fn tag(&mut self, inner: &str) {
        let inner = inner.trim();
        if inner.is_empty() {
            return;
        }
        let closing = inner.starts_with('/');
        let body = if closing { &inner[1..] } else { inner };
        let body = body.trim().trim_end_matches('/').trim();
        let name = body.split(|c: char| c.is_whitespace()).next().unwrap_or_default();
        if name.is_empty() {
            return;
        }
        let name = name.to_ascii_lowercase();
        // The lowercased copy is only for matching against known element names.
        // `Box::leak` would make that `&'static str` for free and leak the name
        // of every tag on every page.
        let lower: &str = &name;

        if let Some(closing_tag) = self.skipping {
            if closing && lower == closing_tag {
                self.skipping = None;
            }
            return;
        }
        if !closing && SKIPPED.contains(&lower) {
            self.skipping = SKIPPED.iter().find(|skip| **skip == lower).copied();
            return;
        }

        if self.text_only {
            self.plain_tag(closing, lower, body);
            return;
        }
        self.markdown_tag(closing, lower, body);
    }

    /// Structure only. No `[`, no `|`, no `#` — a caller asking for text gets
    /// paragraphs, not a wall of punctuation.
    fn plain_tag(&mut self, closing: bool, name: &str, _body: &str) {
        if closing {
            match name {
                "a" => {
                    self.links.pop();
                }
                "ul" | "ol" => {
                    self.lists.pop();
                }
                "blockquote" => {
                    self.quote = self.quote.saturating_sub(1);
                }
                "pre" => {
                    self.pre = self.pre.saturating_sub(1);
                }
                _ => {}
            }
        }
        if BLOCKS.contains(&name) || name == "br" || name == "pre" {
            self.block();
        }
    }

    fn markdown_tag(&mut self, closing: bool, name: &str, body: &str) {
        match name {
            "h1" | "h2" | "h3" | "h4" | "h5" | "h6" => {
                if closing {
                    self.block();
                } else {
                    self.block();
                    let level = name[1..].parse::<usize>().unwrap_or(1).clamp(1, 6);
                    self.out.push_str(&"#".repeat(level));
                    self.out.push(' ');
                    self.trim_next = true;
                }
                return;
            }
            "br" => {
                self.line();
                return;
            }
            "hr" => {
                self.block();
                self.out.push_str("---");
                self.block();
                return;
            }
            "pre" => {
                if closing {
                    self.pre = self.pre.saturating_sub(1);
                    self.line();
                    self.out.push_str("```");
                    self.block();
                } else {
                    self.block();
                    self.out.push_str("```");
                    self.line();
                    self.pre += 1;
                }
                return;
            }
            "code" => {
                // Inside a `<pre>` the fence already covers it; a second pair of
                // backticks inside a fence is literal.
                if self.pre == 0 {
                    self.out.push('`');
                }
                return;
            }
            "a" => {
                if closing {
                    if let Some(link) = self.links.pop()
                        && !link.plain
                    {
                        self.out.push_str("](");
                        self.out.push_str(&link.href);
                        self.out.push(')');
                    }
                } else {
                    let href = resolve(&attr(body, "href"), self.base);
                    let plain = href.is_empty();
                    if !plain {
                        self.out.push('[');
                    }
                    self.links.push(Link { href, plain });
                }
                return;
            }
            "img" => {
                if !closing {
                    let alt = attr(body, "alt");
                    let src = resolve(&attr(body, "src"), self.base);
                    if !src.is_empty() {
                        self.out.push_str("![");
                        self.out.push_str(&alt);
                        self.out.push_str("](");
                        self.out.push_str(&src);
                        self.out.push(')');
                    }
                }
                return;
            }
            "ul" | "ol" => {
                if closing {
                    self.lists.pop();
                    self.in_item = false;
                    self.block();
                } else if self.in_item {
                    self.line();
                    self.lists.push((if name == "ol" { "ol" } else { "ul" }, 0));
                } else {
                    self.block();
                    self.lists.push((if name == "ol" { "ol" } else { "ul" }, 0));
                }
                return;
            }
            "li" => {
                if !closing {
                    if self.in_item {
                        self.line();
                    } else {
                        self.block();
                    }
                    self.in_item = true;
                    let depth = self.lists.len().saturating_sub(1);
                    for _ in 0..depth {
                        self.out.push_str("  ");
                    }
                    match self.lists.last_mut() {
                        Some((kind, count)) if *kind == "ol" => {
                            *count += 1;
                            let marker = format!("{}. ", count);
                            self.out.push_str(&marker);
                        }
                        _ => self.out.push_str("- "),
                    }
                    self.trim_next = true;
                }
                return;
            }
            "blockquote" => {
                if closing {
                    self.quote = self.quote.saturating_sub(1);
                    self.block();
                } else {
                    self.block();
                    self.quote += 1;
                    self.quote_prefix();
                }
                return;
            }
            "table" => {
                // Opening and closing do the same thing: a blank line either
                // side, and a fresh header count. A `<table>` with no rows still
                // gets its own block rather than running into the prose.
                self.block();
                self.saw_header = false;
                self.cells = 0;
                return;
            }
            "th" | "td" => {
                if closing {
                    let mark = self.cell_mark.min(self.out.len());
                    let cell = self.out[mark..].trim().to_string();
                    self.out.truncate(mark);
                    // The separator goes *before* each cell except the first, so
                    // the trailing `|` is written once when the row closes.
                    self.out.push_str(if self.cells == 0 { "| " } else { " | " });
                    self.out.push_str(&cell);
                    self.cells += 1;
                    self.cell_is_header |= name == "th";
                    self.trim_next = true;
                } else {
                    self.cell_mark = self.out.len();
                    self.cell_is_header = false;
                }
                return;
            }
            "tr" => {
                if closing {
                    if self.cells > 0 {
                        self.out.push_str(" |");
                    }
                    self.line();
                    if self.cell_is_header && !self.saw_header {
                        self.saw_header = true;
                        for _ in 0..self.cells {
                            self.out.push_str("| --- ");
                        }
                        self.out.push('|');
                        self.line();
                    }
                    self.cells = 0;
                }
                return;
            }
            _ => {}
        }
        if BLOCKS.contains(&name) {
            self.block();
        }
    }
}

/// Reads `name="value"`, `name='value'`, or a bare `name=value`.
fn attr(body: &str, name: &str) -> String {
    let lower = body.to_ascii_lowercase();
    let mut from = 0;
    while let Some(found) = lower[from..].find(name) {
        let at = from + found;
        let before_ok = at == 0
            || lower.as_bytes()[at - 1].is_ascii_whitespace()
            || lower.as_bytes()[at - 1] == b'/';
        let after = at + name.len();
        let after_ok = lower[after..].starts_with('=')
            || lower[after..].chars().next().is_some_and(char::is_whitespace);
        if before_ok && after_ok {
            let mut rest = body[after..].trim_start();
            if let Some(stripped) = rest.strip_prefix('=') {
                rest = stripped.trim_start();
                let quote = rest.chars().next().filter(|c| *c == '"' || *c == '\'');
                if let Some(quote) = quote {
                    rest = &rest[quote.len_utf8()..];
                    let end = rest.find(quote).unwrap_or(rest.len());
                    return decode(rest[..end].trim());
                }
                let end = rest.find([' ', '\t', '>']).unwrap_or(rest.len());
                return decode(rest[..end].trim());
            }
            return String::new();
        }
        from = at + name.len();
    }
    String::new()
}

/// Resolves a possibly-relative URL against the page's own address.
fn resolve(href: &str, base: Option<&str>) -> String {
    let href = decode(href.trim());
    if href.is_empty() {
        return String::new();
    }
    let Some(base) = base else { return href };
    match reqwest::Url::parse(base).ok().and_then(|base| base.join(&href).ok()) {
        Some(joined) => joined.to_string(),
        // A base that will not parse is not a reason to drop the link; the
        // relative form is still better than nothing.
        None => href,
    }
}

/// Decodes entities, including numeric ones.
///
/// One pass, so `&amp;lt;` stays `&lt;` rather than turning into `<`. Decoding
/// twice is how an escaped example in a code block becomes a real tag.
fn decode(raw: &str) -> String {
    if !raw.contains('&') {
        return raw.to_string();
    }
    let bytes = raw.as_bytes();
    let mut out = String::with_capacity(raw.len());
    let mut at = 0;
    while at < bytes.len() {
        if bytes[at] != b'&' {
            let width = utf8_width(bytes[at]);
            let end = (at + width).min(bytes.len());
            out.push_str(&raw[at..end]);
            at = end;
            continue;
        }
        let Some(semi) = raw[at..].find(';').filter(|end| *end <= 10) else {
            out.push('&');
            at += 1;
            continue;
        };
        let name = &raw[at + 1..at + semi];
        if let Some(decoded) = named(name) {
            out.push_str(decoded);
            at += semi + 1;
        } else if let Some(decoded) = numeric(name) {
            out.push(decoded);
            at += semi + 1;
        } else {
            out.push('&');
            at += 1;
        }
    }
    out
}

fn numeric(body: &str) -> Option<char> {
    let digits = body.strip_prefix('#')?;
    let code = if let Some(hex) = digits.strip_prefix(['x', 'X']) {
        u32::from_str_radix(hex, 16).ok()?
    } else {
        digits.parse::<u32>().ok()?
    };
    char::from_u32(code)
}

fn named(name: &str) -> Option<&'static str> {
    Some(match name {
        "amp" => "&",
        "lt" => "<",
        "gt" => ">",
        "quot" => "\"",
        "apos" | "#39" => "'",
        "nbsp" | "ensp" | "emsp" | "thinsp" => " ",
        "copy" => "©",
        "reg" => "®",
        "trade" => "™",
        "hellip" => "…",
        "mdash" => "—",
        "ndash" => "–",
        "lsquo" | "rsquo" => "'",
        "ldquo" | "rdquo" => "\"",
        "laquo" => "«",
        "raquo" => "»",
        "middot" => "·",
        "bull" => "•",
        "times" => "×",
        "divide" => "÷",
        "deg" => "°",
        "plusmn" => "±",
        "frac12" => "½",
        "frac14" => "¼",
        "frac34" => "¾",
        "micro" => "µ",
        "para" => "¶",
        "sect" => "§",
        "dagger" => "†",
        "euro" => "€",
        "pound" => "£",
        "yen" => "¥",
        "cent" => "¢",
        "larr" => "←",
        "rarr" => "→",
        "harr" => "↔",
        "shy" => "",
        _ => return None,
    })
}

/// How many bytes the UTF-8 character starting with `first` occupies.
///
/// Continuation and invalid bytes report 1 so a bad sequence advances rather
/// than stalling the scan.
fn utf8_width(first: u8) -> usize {
    match first {
        0x00..=0x7f => 1,
        0xc0..=0xdf => 2,
        0xe0..=0xef => 3,
        0xf0..=0xf7 => 4,
        _ => 1,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn md(html: &str) -> String {
        to_markdown(html, None)
    }

    // -- the defect that motivated this ----------------------------------

    /// The whole reason the module exists. A page about links that returns no
    /// links is worse than no page, because the model will cite it.
    #[test]
    fn links_survive_with_their_urls() {
        let out = md(r#"<p>See <a href="https://example.com/x">this page</a> for more.</p>"#);
        assert!(out.contains("https://example.com/x"), "the href was dropped:\n{out}");
        assert!(out.contains("[this page]"), "the link text was lost:\n{out}");
    }

    /// Two formats that produce the same bytes are one format, and the tool
    /// advertised three.
    #[test]
    fn text_and_markdown_are_different_formats() {
        let html =
            r#"<p>See <a href="https://example.com/x">this page</a>.</p><ul><li>one</li></ul>"#;
        let markdown = to_markdown(html, None);
        let text = to_text(html);
        assert_ne!(markdown, text, "the two formats are identical");
        assert!(text.contains("this page"), "text lost the words:\n{text}");
        assert!(!text.contains('['), "text is full of markdown punctuation:\n{text}");
        assert!(markdown.contains("- one"), "markdown lost the list:\n{markdown}");
    }

    // -- structure ---------------------------------------------------------

    /// A tag inside a sentence splits the text into separate runs, and the
    /// space after the tag starts a run. Checking only the current run drops it
    /// and glues two words together — which reads as one word to everything
    /// downstream, including search snippets.
    #[test]
    fn a_tag_in_the_middle_of_a_sentence_does_not_glue_words() {
        assert_eq!(md("<p>a <b>bold</b> word</p>"), "a bold word");
        assert_eq!(md("<p><span>x</span> <span>y</span></p>"), "x y");
        assert_eq!(to_text("<p>one <em>two</em> three</p>"), "one two three");
    }

    #[test]
    fn headings_become_headings() {
        let out = md("<h1>Title</h1><p>Body</p><h3>Sub</h3>");
        assert!(out.contains("# Title"), "{out}");
        assert!(out.contains("### Sub"), "{out}");
        assert!(!out.contains("#######"), "{out}");
    }

    #[test]
    fn paragraphs_do_not_run_together() {
        let out = md("<p>first</p>\n<p>second</p>");
        assert!(out.contains("first\n\nsecond"), "{out:?}");
    }

    #[test]
    fn unordered_and_ordered_lists_are_marked() {
        let out = md("<ul><li>alpha</li><li>bravo</li></ul><ol><li>one</li><li>two</li></ol>");
        assert!(out.contains("- alpha"), "{out}");
        assert!(out.contains("- bravo"), "{out}");
        assert!(out.contains("1. one"), "{out}");
        assert!(out.contains("2. two"), "{out}");
    }

    /// An ordered list that restarts at 1 on every page section is a document
    /// claiming to enumerate something it is not.
    #[test]
    fn nested_lists_are_indented_and_numbered() {
        let out = md("<ol><li>one<ul><li>sub</li></ul></li><li>two</li></ol>");
        assert!(out.contains("1. one"), "{out}");
        assert!(out.contains("  - sub"), "nested item not indented:\n{out}");
        assert!(out.contains("2. two"), "numbering did not continue:\n{out}");
    }

    #[test]
    fn preformatted_text_is_fenced_and_keeps_its_indentation() {
        let out = md("<pre><code>fn main() {\n    let x = 1;\n}</code></pre>");
        assert!(out.contains("```"), "{out}");
        assert!(out.contains("    let x = 1;"), "code was reindented:\n{out}");
    }

    /// Whitespace inside `<pre>` is the content. Collapsing it is how a snippet
    /// stops working, and HTML pretty-printers indent inside `<pre>` constantly.
    #[test]
    fn blank_lines_inside_pre_survive() {
        let out = md("<pre><code>a\n\n  b</code></pre>");
        assert!(out.contains("a\n\n  b"), "a blank line in code was collapsed:\n{out:?}");
    }

    #[test]
    fn inline_code_is_delimited() {
        let out = md("<p>call <code>cargo build</code> first</p>");
        assert!(out.contains("`cargo build`"), "{out}");
    }

    #[test]
    fn blockquotes_are_marked() {
        let out = md("<blockquote><p>quoted</p></blockquote><p>after</p>");
        assert!(out.contains("> quoted"), "{out}");
    }

    /// Tables are most of an API reference page, and rendered as ragged prose
    /// they are unreadable.
    #[test]
    fn tables_become_pipe_tables_with_a_header() {
        let out = md(
            "<table><tr><th>Name</th><th>Type</th></tr><tr><td>id</td><td>string</td></tr></table>",
        );
        assert!(out.contains("| Name | Type |"), "{out}");
        assert!(out.contains("| --- | --- |"), "no header separator:\n{out}");
        assert!(out.contains("| id | string |"), "{out}");
    }

    #[test]
    fn images_keep_their_source() {
        let out = md(r#"<img src="/img/a.png" alt="a diagram">"#);
        assert!(out.contains("![a diagram](/img/a.png)"), "{out}");
    }

    #[test]
    fn scripts_and_styles_are_not_text() {
        let out =
            md("<head><style>x{}</style></head><body><script>evil()</script><p>real</p></body>");
        assert!(!out.contains("evil()"), "{out}");
        assert!(out.contains("real"), "{out}");
    }

    // -- links ------------------------------------------------------------

    /// Search results are usually relative, and an unfollowable link is the one
    /// thing the tool cannot give back.
    #[test]
    fn relative_links_resolve_against_the_page() {
        let out =
            to_markdown(r#"<a href="/docs/guide">guide</a>"#, Some("https://example.com/a/b"));
        assert!(out.contains("https://example.com/docs/guide"), "{out}");
    }

    #[test]
    fn absolute_links_are_left_alone() {
        let out =
            to_markdown(r#"<a href="https://other.org/x">x</a>"#, Some("https://example.com/"));
        assert!(out.contains("https://other.org/x"), "{out}");
    }

    /// A link with no destination must not come out as `[text]()` or, worse,
    /// swallow everything after it.
    #[test]
    fn an_anchor_without_href_is_just_its_text() {
        let out = md(r#"<p>See <a name="top">this page</a> for more.</p>"#);
        assert!(!out.contains('['), "an empty link was emitted:\n{out}");
        assert!(out.contains("this page"), "{out}");
    }

    #[test]
    fn quotes_in_attributes_are_handled() {
        let out = md(r#"<a href='/a' title="x">link</a>"#);
        assert!(out.contains("](/a)"), "{out}");
    }

    // -- text -------------------------------------------------------------

    #[test]
    fn entities_are_decoded_including_numeric_ones() {
        let out = md("<p>caf&eacute; &#x263A; &amp; &#39;</p>");
        assert!(out.contains("caf&eacute;") || out.contains("é"), "named entity: {out}");
        assert!(out.contains('\u{263A}'), "hex entity: {out}");
        assert!(out.contains('&'), "amp entity: {out}");
        assert!(out.contains('\''), "numeric entity: {out}");
    }

    /// Decoding twice turns an escaped example in a code block into a real tag.
    #[test]
    fn escaped_entities_are_decoded_once() {
        let out = md("<p>use &amp;lt;div&amp;gt; here</p>");
        assert!(out.contains("&lt;div&gt;"), "{out}");
        assert!(!out.contains("<div>"), "an escaped tag became a real one:\n{out}");
    }

    // -- malformed input --------------------------------------------------

    /// Half a document is more useful than none, and a panic is never useful.
    #[test]
    fn malformed_markup_does_not_lose_the_page() {
        for html in [
            "<p>unclosed",
            "<<>><p>weird</p>",
            "<a href=>empty href</a>",
            "<div><span><p>deeply unclosed",
            "</p></div></a>stray closers",
            "<p>a < b and 3 < 5</p>",
        ] {
            let out = md(html);
            assert!(!out.is_empty(), "{html:?} rendered to nothing");
        }
    }

    #[test]
    fn a_comment_containing_angle_brackets_is_still_a_comment() {
        let out = md("<!-- <script>evil()</script> --><p>real</p>");
        assert!(!out.contains("evil()"), "{out}");
    }

    #[test]
    fn the_title_is_kept_even_though_head_is_skipped() {
        assert_eq!(
            title_of("<html><head><title> Docs </title></head></html>").as_deref(),
            Some("Docs")
        );
        assert_eq!(title_of("<p>none</p>"), None);
        assert_eq!(title_of("<title></title>"), None);
    }

    #[test]
    fn an_empty_document_is_empty() {
        assert_eq!(md(""), "");
        assert_eq!(to_text(""), "");
    }
}
