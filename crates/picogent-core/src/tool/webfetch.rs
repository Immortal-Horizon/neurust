//! `webfetch` — fetch a URL and convert it to readable text.

use super::{object_schema, Tool, ToolContext, ToolOutput};
use crate::error::{Error, Result};
use futures_util::future::BoxFuture;
use serde_json::{json, Value};

/// Renders a document to readable markdown-ish text.
///
/// Shared with `browser`: both tools need the same "HTML in, readable text
/// out" step, and two implementations of it would drift.
pub fn render_for_model(body: &str) -> (String, Option<String>) {
    render_html(body, "markdown")
}

const MAX_RESPONSE_BYTES: usize = 5 * 1024 * 1024;
const DEFAULT_TIMEOUT_MS: u64 = 30_000;
const MAX_TEXT_BYTES: usize = 256 * 1024;

pub struct WebFetchTool;

impl Tool for WebFetchTool {
    fn name(&self) -> &'static str {
        "webfetch"
    }

    fn description(&self) -> &'static str {
        "Fetch a URL over HTTP(S) and return its contents as markdown, plain text or HTML."
    }

    fn guidance(&self) -> &'static str {
        "Fetch a public URL and return readable content. Use it for docs and references, not for the local filesystem."
    }

    fn schema(&self) -> Value {
        object_schema(
            json!({
                "url": {"type": "string", "description": "http(s) URL to fetch."},
                "format": {"type": "string", "enum": ["markdown", "text", "html"], "default": "markdown"},
                "timeout": {"type": "integer", "minimum": 1000, "maximum": 120000, "default": 30000}
            }),
            &["url"],
        )
    }

    fn permission_resources(&self, input: &Value) -> Vec<String> {
        input.get("url").and_then(Value::as_str).map(|url| vec![url.to_string()]).unwrap_or_default()
    }

    fn execute<'a>(&'a self, ctx: &'a ToolContext, input: Value) -> BoxFuture<'a, Result<ToolOutput>> {
        Box::pin(async move {
            let url = super::required_param("webfetch", &input, "url")?;
            if !url.starts_with("http://") && !url.starts_with("https://") {
                return Err(Error::tool("webfetch", format!("unsupported URL: {url}")));
            }
            let format = input
                .get("format")
                .and_then(Value::as_str)
                .unwrap_or("markdown")
                .to_string();
            let timeout_ms = input
                .get("timeout")
                .and_then(Value::as_u64)
                .unwrap_or(DEFAULT_TIMEOUT_MS)
                .clamp(1000, 120_000);

            let response = reqwest::Client::new()
                .get(&url)
                .timeout(std::time::Duration::from_millis(timeout_ms))
                .header("user-agent", crate::USER_AGENT)
                .send()
                .await
                .map_err(|err| Error::tool("webfetch", format!("{url}: {err}")))?;
            if !response.status().is_success() {
                return Err(Error::tool("webfetch", format!("{url}: HTTP {}", response.status())));
            }
            let content_type = response
                .headers()
                .get("content-type")
                .and_then(|value| value.to_str().ok())
                .unwrap_or("text/plain")
                .to_string();
            let bytes = response
                .bytes()
                .await
                .map_err(|err| Error::tool("webfetch", format!("{url}: {err}")))?;
            if bytes.len() > MAX_RESPONSE_BYTES {
                return Err(Error::tool("webfetch", format!("{url}: response exceeds {} bytes", MAX_RESPONSE_BYTES)));
            }
            let body = String::from_utf8_lossy(&bytes).to_string();
            let (rendered, title) = match content_type.as_str() {
                ct if ct.contains("html") => render_html(&body, &format),
                ct if ct.contains("json") => (body.clone(), None),
                _ => (body.clone(), None),
            };
            let (rendered, truncated) = crate::util::truncate_bytes(&rendered, MAX_TEXT_BYTES);
            let _ = ctx;
            Ok(ToolOutput {
                text: match &title {
                    Some(title) => format!("# {title}\n\n{rendered}"),
                    None => rendered,
                },
                attachments: Vec::new(),
                metadata: json!({
                    "url": url,
                    "contentType": content_type,
                    "bytes": bytes.len(),
                    "truncated": truncated,
                    "title": title,
                }),
            })
        })
    }
}


/// Strips tags, drops script/style/head content, decodes entities and collapses
/// whitespace. Block-level elements become blank lines so structure survives.
pub fn render_html(body: &str, format: &str) -> (String, Option<String>) {
    let title = find_title(body);
    if format == "html" {
        return (body.to_string(), title);
    }

    let mut raw = String::with_capacity(body.len() / 2);
    let mut chars = body.char_indices().peekable();
    let mut skip_until: Option<&'static str> = None;

    while let Some((index, current)) = chars.next() {
        if let Some(closing) = skip_until {
            if current == '<' && body[index..].to_ascii_lowercase().starts_with(closing) {
                skip_until = None;
                for _ in 0..closing.len() {
                    chars.next();
                }
            }
            continue;
        }
        if current != '<' {
            raw.push(current);
            continue;
        }

        let rest = &body[index..];
        if let Some(comment_end) = rest.find("-->") {
            for _ in 0..comment_end + 3 {
                chars.next();
            }
            continue;
        }
        let tag_end = match rest.find('>') {
            Some(end) => index + end,
            None => body.len(),
        };
        let tag = rest[1..(tag_end - index).min(rest.len())].trim().to_ascii_lowercase();
        let name = tag
            .split(|c: char| c.is_whitespace() || c == '/')
            .next()
            .unwrap_or_default();
        for _ in 0..(tag_end - index).min(rest.len()) {
            chars.next();
        }
        match name {
            "script" => skip_until = Some("</script"),
            "style" => skip_until = Some("</style"),
            "head" => skip_until = Some("</head"),
            "noscript" => skip_until = Some("</noscript"),
            "svg" => skip_until = Some("</svg"),
            "p" | "div" | "br" | "li" | "tr" | "h1" | "h2" | "h3" | "h4" | "h5" | "h6" | "section" | "article"
            | "header" | "footer" | "pre" | "blockquote" | "table" | "ul" | "ol" => raw.push_str("\n\n"),
            _ => {}
        }
    }

    let decoded = decode_entities(&raw);
    let mut out = String::new();
    let mut blank = false;
    for line in decoded.lines() {
        let line = line.trim();
        if line.is_empty() {
            blank = true;
            continue;
        }
        if blank && !out.is_empty() {
            out.push_str("\n\n");
        }
        blank = false;
        out.push_str(line);
        out.push('\n');
    }
    (out.trim().to_string(), title)
}

fn decode_entities(text: &str) -> String {
    text.replace("&amp;", "&")
        .replace("&lt;", "<")
        .replace("&gt;", ">")
        .replace("&quot;", "\"")
        .replace("&#39;", "'")
        .replace("&nbsp;", " ")
}

pub fn find_title(body: &str) -> Option<String> {
    let lower = body.to_ascii_lowercase();
    let start = lower.find("<title")?;
    let open = body[start..].find('>')? + start + 1;
    let close = body[open..].find("</title")? + open;
    Some(body[open..close].trim().to_string())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn strips_tags_and_scripts() {
        let html = "<html><head><title>Docs</title><style>x</style></head><body><p>Hello</p><script>evil()</script><p>World</p></body></html>";
        let (text, title) = render_html(html, "markdown");
        assert_eq!(title.as_deref(), Some("Docs"));
        assert!(text.contains("Hello"));
        assert!(text.contains("World"));
        assert!(!text.contains("evil()"));
        assert!(!text.contains("<p>"));
    }

    #[test]
    fn html_format_returns_the_raw_document() {
        let html = "<p>hi</p>";
        let (text, _) = render_html(html, "html");
        assert_eq!(text, html);
    }

    #[test]
    fn missing_title_returns_none() {
        let (_, title) = render_html("<p>no title</p>", "markdown");
        assert!(title.is_none());
    }
}