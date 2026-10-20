//! Markdown frontmatter parsing for agent, command and skill files.

use serde_json::Value;

pub struct Parsed {
    pub data: Value,
    pub body: String,
}

#[must_use]
pub fn parse(content: &str) -> Parsed {
    let normalized = content.strip_prefix('\u{feff}').unwrap_or(content);
    let without_leading = normalized.trim_start_matches(['\n', '\r']);
    let Some(rest) = without_leading.strip_prefix("---") else {
        return Parsed {
            data: Value::Object(Default::default()),
            body: normalized.trim().to_string(),
        };
    };
    let rest = rest.strip_prefix(['\n', '\r']).unwrap_or(rest);
    let Some(end) = find_fence(rest) else {
        return Parsed {
            data: Value::Object(Default::default()),
            body: normalized.trim().to_string(),
        };
    };
    let frontmatter = &rest[..end];
    let body = rest[end..].trim_start_matches('-').trim_start_matches(['\n', '\r']);
    Parsed { data: crate::yaml_lite::parse(frontmatter), body: body.trim().to_string() }
}

fn find_fence(text: &str) -> Option<usize> {
    let mut offset = 0;
    for line in text.split_inclusive('\n') {
        let trimmed = line.trim_end_matches(['\n', '\r']);
        if trimmed.trim_end() == "---" || trimmed.trim_end() == "..." {
            return Some(offset);
        }
        offset += line.len();
    }
    None
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn parses_frontmatter_and_body() {
        let parsed = parse(
            "---\nmodel: anthropic/claude-sonnet-4-6\nmode: subagent\n---\n\nYou are a reviewer.\n",
        );
        assert_eq!(
            parsed.data,
            json!({"model": "anthropic/claude-sonnet-4-6", "mode": "subagent"})
        );
        assert_eq!(parsed.body, "You are a reviewer.");
    }

    #[test]
    fn handles_multiline_system_prompts() {
        let parsed = parse("---\ndescription: Plan\n---\nLine one\n\nLine two\n");
        assert_eq!(parsed.data, json!({"description": "Plan"}));
        assert_eq!(parsed.body, "Line one\n\nLine two");
    }

    #[test]
    fn documents_without_frontmatter_are_pure_body() {
        let parsed = parse("# Title\n\nText");
        assert_eq!(parsed.data, json!({}));
        assert_eq!(parsed.body, "# Title\n\nText");
    }
}
