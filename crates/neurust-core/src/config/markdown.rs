//! Markdown frontmatter parsing for agent and command files.
//!
//! Native agent and command files use TOML frontmatter fenced by `+++` lines.
//! The optional workspace adapter owns third-party skill YAML parsing.

use serde::de::DeserializeOwned;
#[cfg(test)]
use serde::de::{IgnoredAny, MapAccess, Visitor};
#[cfg(test)]
use serde::{Deserialize, Deserializer};
#[cfg(test)]
use std::fmt;
use std::io::Read;
use std::path::Path;

const MAX_TOML_FRONTMATTER_BYTES: usize = 128 * 1024;
#[cfg(test)]
const MAX_SKILL_FRONTMATTER_BYTES: usize = 128 * 1024;
pub(crate) const MAX_MARKDOWN_DOCUMENT_BYTES: usize = 4 * 1024 * 1024;

/// Read an agent, command, or skill document with a bounded allocation.
pub(crate) fn read_document(path: &Path) -> Result<String, String> {
    let file = std::fs::File::open(path)
        .map_err(|error| format!("cannot open Markdown config {}: {error}", path.display()))?;
    let mut bytes = Vec::new();
    file.take((MAX_MARKDOWN_DOCUMENT_BYTES + 1) as u64)
        .read_to_end(&mut bytes)
        .map_err(|error| format!("cannot read Markdown config {}: {error}", path.display()))?;
    if bytes.len() > MAX_MARKDOWN_DOCUMENT_BYTES {
        return Err(format!(
            "Markdown config {} exceeds the {MAX_MARKDOWN_DOCUMENT_BYTES} byte limit",
            path.display()
        ));
    }
    String::from_utf8(bytes)
        .map_err(|error| format!("Markdown config {} is not UTF-8: {error}", path.display()))
}

/// Parsed frontmatter retains the source format so TOML metadata never needs
/// to pass through a JSON representation.
#[derive(Clone, Debug, PartialEq)]
pub enum FrontmatterData {
    Toml(toml::Value),
    /// Test coverage for parsing that lives in the optional workspace crate.
    #[cfg(test)]
    Yaml(SkillYamlFrontmatter),
    Invalid(String),
}

/// Bounded YAML frontmatter validated as a string-keyed mapping.
///
/// Its source stays private so callers can only obtain a value that passed the
/// skill parser's size, syntax, and root-shape checks.
#[cfg(test)]
#[derive(Clone, Debug, PartialEq)]
pub struct SkillYamlFrontmatter {
    source: String,
}

impl FrontmatterData {
    /// Whether the decoded metadata is a mapping/table.
    #[must_use]
    pub fn is_table(&self) -> bool {
        match self {
            Self::Toml(value) => value.is_table(),
            #[cfg(test)]
            Self::Yaml(_) => true,
            Self::Invalid(_) => false,
        }
    }

    /// Deserialize the parsed metadata into a host-defined type.
    pub fn deserialize<T: DeserializeOwned>(&self) -> Result<T, String> {
        match self {
            Self::Toml(value) => value.clone().try_into().map_err(|_: toml::de::Error| {
                "TOML frontmatter does not match the expected metadata schema".to_owned()
            }),
            #[cfg(test)]
            Self::Yaml(source) => {
                serde_saphyr::from_str_with_options(&source.source, skill_yaml_options()).map_err(
                    |_| "YAML frontmatter does not match the expected metadata schema".to_owned(),
                )
            }
            Self::Invalid(error) => Err(error.clone()),
        }
    }
}

pub struct Parsed {
    pub data: FrontmatterData,
    pub body: String,
}

/// Parse native TOML frontmatter, used by agent and command documents.
#[must_use]
pub fn parse_toml(content: &str) -> Parsed {
    parse_fenced(
        content,
        "+++",
        FrontmatterData::Toml(toml::Value::Table(Default::default())),
        |source| {
            if source.len() > MAX_TOML_FRONTMATTER_BYTES {
                return FrontmatterData::Invalid(format!(
                    "TOML frontmatter exceeds {MAX_TOML_FRONTMATTER_BYTES} bytes"
                ));
            }
            match toml::from_str::<toml::Value>(source) {
                Ok(value) => FrontmatterData::Toml(value),
                Err(error) => FrontmatterData::Invalid(toml_frontmatter_error(source, error)),
            }
        },
    )
}

fn toml_frontmatter_error(source: &str, error: toml::de::Error) -> String {
    match error.span().and_then(|span| source.get(..span.start)) {
        Some(prefix) => {
            let line = prefix.bytes().filter(|byte| *byte == b'\n').count() + 1;
            let column = prefix.rsplit('\n').next().unwrap_or("").chars().count() + 1;
            format!("invalid TOML frontmatter at line {line}, column {column}")
        }
        None => "invalid TOML frontmatter".into(),
    }
}

/// Parse skill frontmatter, retaining YAML support for third-party skills.
#[cfg(test)]
#[must_use]
pub fn parse_skill(content: &str) -> Parsed {
    let normalized = content.strip_prefix('\u{feff}').unwrap_or(content);
    let without_leading = normalized.trim_start_matches(['\n', '\r']);
    if without_leading.starts_with("+++") {
        parse_toml(content)
    } else {
        parse_fenced(
            content,
            "---",
            FrontmatterData::Yaml(SkillYamlFrontmatter { source: "{}".into() }),
            |source| {
                if source.len() > MAX_SKILL_FRONTMATTER_BYTES {
                    return FrontmatterData::Invalid(format!(
                        "skill YAML frontmatter exceeds {MAX_SKILL_FRONTMATTER_BYTES} bytes"
                    ));
                }

                match serde_saphyr::from_str_with_options::<MappingOnly>(
                    source,
                    skill_yaml_options(),
                ) {
                    Ok(_) => {
                        FrontmatterData::Yaml(SkillYamlFrontmatter { source: source.to_owned() })
                    }
                    Err(_) => FrontmatterData::Invalid("invalid YAML frontmatter".into()),
                }
            },
        )
    }
}

#[cfg(test)]
fn skill_yaml_options() -> serde_saphyr::Options {
    serde_saphyr::options! {
        reject_unsupported_tags: true,
        budget: serde_saphyr::budget! {
            max_events: 8_192,
            max_aliases: 64,
            max_anchors: 64,
            max_recorded_anchor_events: 8_192,
            max_recorded_anchor_bytes: 128 * 1024,
            max_depth: 32,
            max_documents: 1,
            max_nodes: 4_096,
            max_total_scalar_bytes: 128 * 1024,
            max_merge_keys: 256,
        },
    }
}

#[cfg(test)]
struct MappingOnly;

#[cfg(test)]
impl<'de> Deserialize<'de> for MappingOnly {
    fn deserialize<D>(deserializer: D) -> Result<Self, D::Error>
    where
        D: Deserializer<'de>,
    {
        deserializer.deserialize_map(MappingOnlyVisitor)
    }
}

#[cfg(test)]
struct MappingOnlyVisitor;

#[cfg(test)]
impl<'de> Visitor<'de> for MappingOnlyVisitor {
    type Value = MappingOnly;

    fn expecting(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str("a YAML mapping with string keys")
    }

    fn visit_map<M>(self, mut map: M) -> Result<Self::Value, M::Error>
    where
        M: MapAccess<'de>,
    {
        while map.next_entry::<String, IgnoredAny>()?.is_some() {}
        Ok(MappingOnly)
    }
}

fn parse_fenced(
    content: &str,
    fence: &'static str,
    empty_data: FrontmatterData,
    parse_data: impl FnOnce(&str) -> FrontmatterData,
) -> Parsed {
    if content.len() > MAX_MARKDOWN_DOCUMENT_BYTES {
        return Parsed {
            data: FrontmatterData::Invalid(format!(
                "Markdown config exceeds the {MAX_MARKDOWN_DOCUMENT_BYTES} byte limit"
            )),
            body: String::new(),
        };
    }
    let normalized = content.strip_prefix('\u{feff}').unwrap_or(content);
    let without_leading = normalized.trim_start_matches(['\n', '\r']);
    let (opening, rest) = without_leading.split_once('\n').unwrap_or((without_leading, ""));
    if opening.trim_end() != fence {
        return empty(normalized, empty_data);
    }
    let Some(end) = find_fence(rest, fence) else {
        return Parsed {
            data: FrontmatterData::Invalid(format!("missing closing {fence} frontmatter fence")),
            body: String::new(),
        };
    };
    let body = rest[end + fence.len()..].trim_start_matches(['\n', '\r']);
    Parsed { data: parse_data(&rest[..end]), body: body.trim().to_string() }
}

fn empty(content: &str, data: FrontmatterData) -> Parsed {
    Parsed { data, body: content.trim().to_string() }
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

    #[test]
    fn parses_toml_frontmatter_and_body() {
        let parsed = parse_toml(
            "+++\nmodel = 'anthropic/claude-sonnet-4-6'\nmode = 'subagent'\n+++\n\nYou are a reviewer.\n",
        );
        #[derive(Debug, serde::Deserialize, PartialEq)]
        struct Metadata {
            model: String,
            mode: String,
        }
        assert_eq!(
            parsed.data.deserialize::<Metadata>().unwrap(),
            Metadata { model: "anthropic/claude-sonnet-4-6".into(), mode: "subagent".into() }
        );
        assert_eq!(parsed.body, "You are a reviewer.");
    }

    #[test]
    fn parses_yaml_only_for_skills() {
        let yaml = parse_skill("---\nname: release\ndescription: Cut a release\n---\n\nBump it.\n");
        assert!(matches!(yaml.data, FrontmatterData::Yaml(_)));
        #[derive(Debug, PartialEq, serde::Deserialize)]
        struct SkillMetadata {
            name: String,
            description: String,
        }
        assert_eq!(
            yaml.data.deserialize::<SkillMetadata>().unwrap(),
            SkillMetadata { name: "release".into(), description: "Cut a release".into() }
        );
        assert_eq!(yaml.body, "Bump it.");
        assert_eq!(
            parse_toml("---\nname: release\n---\nBody").data,
            FrontmatterData::Toml(toml::Value::Table(Default::default()))
        );
    }

    #[test]
    fn parses_common_third_party_yaml_frontmatter_features() {
        let parsed = parse_skill(
            "---\nname: release\ndescription: >-\n  Cut a release\n  after review\nmetadata: {owner: \"tools: team\", labels: [stable, signed]}\n---\nRun it.\n",
        );
        assert!(matches!(parsed.data, FrontmatterData::Yaml(_)));
        assert_eq!(parsed.body, "Run it.");
    }

    #[test]
    fn rejects_yaml_frontmatter_over_budget() {
        let frontmatter = format!("---\nvalue: {}\n---\nBody", "x".repeat(128 * 1024));
        let parsed = parse_skill(&frontmatter);
        assert!(matches!(parsed.data, FrontmatterData::Invalid(_)));
        assert!(parsed.data.deserialize::<()>().is_err());
    }

    #[test]
    fn rejects_oversized_toml_markdown_documents() {
        let document =
            format!("+++\nname = 'large'\n+++\n{}", "x".repeat(MAX_MARKDOWN_DOCUMENT_BYTES));
        let parsed = parse_toml(&document);
        assert!(matches!(parsed.data, FrontmatterData::Invalid(_)));
        assert!(parsed.body.is_empty());
    }

    #[test]
    fn rejects_toml_frontmatter_over_budget() {
        let frontmatter = format!("+++\nvalue = '{}'\n+++\nBody", "x".repeat(128 * 1024));
        let parsed = parse_toml(&frontmatter);
        assert!(matches!(parsed.data, FrontmatterData::Invalid(_)));
        assert!(parsed.data.deserialize::<toml::Value>().is_err());
    }

    #[test]
    fn rejects_unsupported_yaml_tags() {
        let parsed = parse_skill("---\nvalue: !custom payload\n---\nBody");
        assert!(matches!(parsed.data, FrontmatterData::Invalid(_)));
    }

    #[test]
    fn rejects_non_mapping_skill_yaml_frontmatter() {
        let parsed = parse_skill("---\n42\n---\nBody");
        assert!(matches!(parsed.data, FrontmatterData::Invalid(_)));
        assert!(!parsed.data.is_table());
    }

    #[test]
    fn documents_without_frontmatter_are_pure_body() {
        let parsed = parse_toml("# Title\n\nText");
        assert_eq!(parsed.data, FrontmatterData::Toml(toml::Value::Table(Default::default())));
        assert_eq!(parsed.body, "# Title\n\nText");
    }

    #[test]
    fn invalid_toml_frontmatter_does_not_become_an_empty_config() {
        let parsed = parse_toml("+++\nmodel = [\n+++\nBody");
        assert!(matches!(parsed.data, FrontmatterData::Invalid(_)));
        assert!(parsed.data.deserialize::<toml::Value>().is_err());

        let json = parse_toml("+++\n{\"model\": \"provider/model\"}\n+++\nBody");
        assert!(matches!(json.data, FrontmatterData::Invalid(_)));
    }

    #[test]
    fn invalid_toml_frontmatter_does_not_echo_source_values() {
        const SECRET: &str = "frontmatter-secret-sentinel";
        let parsed = parse_toml(&format!("+++\napi_key = '{SECRET}' unexpected\n+++\nBody"));
        let FrontmatterData::Invalid(error) = parsed.data else {
            panic!("malformed TOML must be rejected");
        };
        assert!(error.contains("line"), "{error}");
        assert!(error.contains("column"), "{error}");
        assert!(!error.contains(SECRET), "diagnostic exposed source text: {error}");
    }

    #[test]
    fn toml_type_errors_do_not_echo_source_values() {
        const SECRET: &str = "frontmatter-secret-sentinel";
        let parsed = parse_toml(&format!("+++\nautoinvoke = '{SECRET}'\n+++\nBody"));
        let error = parsed.data.deserialize::<crate::skill::SkillMeta>().unwrap_err();
        assert!(error.contains("schema"), "{error}");
        assert!(!error.contains(SECRET), "diagnostic exposed source value: {error}");
    }

    #[test]
    fn yaml_frontmatter_errors_do_not_echo_source_values() {
        const SECRET: &str = "frontmatter-secret-sentinel";
        let malformed = parse_skill(&format!("---\nname: [{SECRET}\n---\nBody"));
        let FrontmatterData::Invalid(error) = malformed.data else {
            panic!("malformed YAML must be rejected");
        };
        assert!(!error.contains(SECRET), "diagnostic exposed source value: {error}");

        let wrong_type = parse_skill(&format!("---\nautoinvoke: '{SECRET}'\n---\nBody"));
        let error = wrong_type.data.deserialize::<crate::skill::SkillMeta>().unwrap_err();
        assert!(error.contains("schema"), "{error}");
        assert!(!error.contains(SECRET), "diagnostic exposed source value: {error}");
    }

    #[test]
    fn recognizes_only_complete_fence_lines() {
        let plain = parse_toml("+++ summary\nKeep this line.");
        assert_eq!(plain.body, "+++ summary\nKeep this line.");
        let broken = parse_toml("+++\r\ndisabled = true\r\n");
        assert!(broken.data.deserialize::<crate::config::AgentConfig>().is_err());
        assert!(broken.body.is_empty());
    }
}
