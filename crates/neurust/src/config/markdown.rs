//! Markdown frontmatter parsing for agent, command and skill files.
//!
//! Native agent and command files use TOML frontmatter fenced by `+++` lines.
//! Skill files also accept YAML frontmatter for third-party compatibility.

use serde_json::Value;

pub struct Parsed {
    pub data: Value,
    pub body: String,
}

/// Parse native TOML frontmatter, used by agent and command documents.
#[must_use]
pub fn parse_toml(content: &str) -> Parsed {
    parse_fenced(content, "+++", |source| {
        toml::from_str::<toml::Value>(source)
            .ok()
            .and_then(|value| serde_json::to_value(value).ok())
            .unwrap_or_else(|| Value::Object(Default::default()))
    })
}

/// Parse skill frontmatter, retaining YAML support for third-party skills.
#[must_use]
pub fn parse_skill(content: &str) -> Parsed {
    let normalized = content.strip_prefix('\u{feff}').unwrap_or(content);
    let without_leading = normalized.trim_start_matches(['\n', '\r']);
    if without_leading.starts_with("+++") {
        parse_toml(content)
    } else {
        parse_fenced(content, "---", crate::yaml_lite::parse)
    }
}

fn parse_fenced(
    content: &str,
    fence: &'static str,
    parse_data: impl FnOnce(&str) -> Value,
) -> Parsed {
    let normalized = content.strip_prefix('\u{feff}').unwrap_or(content);
    let without_leading = normalized.trim_start_matches(['\n', '\r']);
    let Some(rest) = without_leading.strip_prefix(fence) else {
        return empty(normalized);
    };
    let rest = rest.strip_prefix(['\n', '\r']).unwrap_or(rest);
    let Some(end) = find_fence(rest, fence) else {
        return empty(normalized);
    };
    let body = rest[end + fence.len()..].trim_start_matches(['\n', '\r']);
    Parsed { data: parse_data(&rest[..end]), body: body.trim().to_string() }
}

fn empty(content: &str) -> Parsed {
    Parsed { data: Value::Object(Default::default()), body: content.trim().to_string() }
}

fn find_fence(text: &str, fence: &str) -> Option<usize> {
    let mut offset = 0;
    for line in text.split_inclusive('\n') {
        let trimmed = line.trim_end_matches(['\n', '\r']);
        if trimmed.trim_end() == fence {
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
    fn parses_toml_frontmatter_and_body() {
        let parsed = parse_toml(
            "+++\nmodel = 'anthropic/claude-sonnet-4-6'\nmode = 'subagent'\n+++\n\nYou are a reviewer.\n",
        );
        assert_eq!(
            parsed.data,
            json!({"model": "anthropic/claude-sonnet-4-6", "mode": "subagent"})
        );
        assert_eq!(parsed.body, "You are a reviewer.");
    }

    #[test]
    fn parses_yaml_only_for_skills() {
        let yaml = parse_skill("---\nname: release\ndescription: Cut a release\n---\n\nBump it.\n");
        assert_eq!(yaml.data, json!({"name": "release", "description": "Cut a release"}));
        assert_eq!(yaml.body, "Bump it.");
        assert_eq!(parse_toml("---\nname: release\n---\nBody").data, json!({}));
    }

    #[test]
    fn documents_without_frontmatter_are_pure_body() {
        let parsed = parse_toml("# Title\n\nText");
        assert_eq!(parsed.data, json!({}));
        assert_eq!(parsed.body, "# Title\n\nText");
    }
}
