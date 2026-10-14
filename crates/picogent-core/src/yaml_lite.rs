//! A small YAML subset parser, enough for the frontmatter used by agent,
//! command and skill markdown files. Produces `serde_json::Value`.
//!
//! Supported: `key: value` maps with indentation, `- item` sequences (block
//! and inline `[a, b]`), quoted and unquoted scalars, numbers, booleans,
//! `null`, and `|`/`>` block scalars. Anything else yields `Value::String`.

use serde_json::{Map, Value};

pub fn parse(text: &str) -> Value {
    let lines: Vec<&str> = text.lines().collect();
    let (value, _) = parse_block(&lines, 0, min_indent(&lines));
    value
}

fn min_indent(lines: &[&str]) -> usize {
    lines
        .iter()
        .filter(|line| !line.trim().is_empty() && !line.trim_start().starts_with('#'))
        .map(|line| line.len() - line.trim_start().len())
        .min()
        .unwrap_or(0)
}

fn parse_block(lines: &[&str], start: usize, indent: usize) -> (Value, usize) {
    let mut index = start;
    // Skip comments and blank lines.
    while index < lines.len()
        && (lines[index].trim().is_empty() || lines[index].trim_start().starts_with('#'))
    {
        index += 1;
    }
    if index >= lines.len() {
        return (Value::Null, index);
    }
    let line = lines[index];
    let current = line.len() - line.trim_start().len();
    let trimmed = line.trim_start();
    if current < indent {
        return (Value::Null, index);
    }

    if trimmed.starts_with("- ") || trimmed == "-" {
        return parse_sequence(lines, index, current);
    }
    parse_mapping(lines, index, current.max(indent))
}

fn parse_sequence(lines: &[&str], start: usize, indent: usize) -> (Value, usize) {
    let mut items = Vec::new();
    let mut index = start;
    while index < lines.len() {
        let line = lines[index];
        if line.trim().is_empty() {
            index += 1;
            continue;
        }
        let current = line.len() - line.trim_start().len();
        let trimmed = line.trim_start();
        if current < indent || !(trimmed.starts_with("- ") || trimmed == "-") {
            break;
        }
        let rest = trimmed[1..].trim();
        index += 1;
        if rest.is_empty() {
            let (value, next) = parse_block(lines, index, indent + 1);
            items.push(value);
            index = next;
        } else if let Some((key, value)) = split_key(rest) {
            // `- key: value` starts a mapping whose first key is on this line.
            let mut map = Map::new();
            let inner_indent = current + 2;
            map.insert(key.to_string(), scalar(value));
            while index < lines.len() {
                let next_line = lines[index];
                if next_line.trim().is_empty() {
                    index += 1;
                    continue;
                }
                let next_current = next_line.len() - next_line.trim_start().len();
                if next_current < inner_indent || next_line.trim_start().starts_with("- ") {
                    break;
                }
                if let Some((k, v)) = split_key(next_line.trim_start()) {
                    if v.is_empty() {
                        let (value, next) = parse_block(lines, index + 1, inner_indent + 1);
                        map.insert(k.to_string(), value);
                        index = next;
                    } else {
                        map.insert(k.to_string(), scalar(v));
                        index += 1;
                    }
                } else {
                    break;
                }
            }
            items.push(Value::Object(map));
        } else {
            items.push(scalar(rest));
        }
    }
    (Value::Array(items), index)
}

fn parse_mapping(lines: &[&str], start: usize, indent: usize) -> (Value, usize) {
    let mut map = Map::new();
    let mut index = start;
    while index < lines.len() {
        let line = lines[index];
        if line.trim().is_empty() || line.trim_start().starts_with('#') {
            index += 1;
            continue;
        }
        let current = line.len() - line.trim_start().len();
        if current < indent {
            break;
        }
        if current > indent {
            // Unexpected deeper content: absorb it under the previous key.
            index += 1;
            continue;
        }
        let trimmed = line.trim_start();
        let Some((key, rest)) = split_key(trimmed) else {
            index += 1;
            continue;
        };
        index += 1;
        let rest = rest.trim();
        if rest == "|" || rest == ">" || rest == "|-" || rest == ">-" {
            let (text, next) = parse_block_scalar(lines, index, indent, rest.ends_with('-'));
            map.insert(key.to_string(), Value::String(text));
            index = next;
        } else if rest.is_empty() {
            let (value, next) = parse_block(lines, index, indent + 1);
            if matches!(value, Value::Null) {
                map.insert(key.to_string(), Value::Null);
            } else {
                map.insert(key.to_string(), value);
            }
            index = next;
        } else {
            map.insert(key.to_string(), scalar(rest));
        }
    }
    (Value::Object(map), index)
}

fn parse_block_scalar(lines: &[&str], start: usize, indent: usize, strip: bool) -> (String, usize) {
    let mut collected: Vec<String> = Vec::new();
    let mut index = start;
    while index < lines.len() {
        let line = lines[index];
        if line.trim().is_empty() {
            collected.push(String::new());
            index += 1;
            continue;
        }
        if indent_of(line) <= indent {
            break;
        }
        collected.push(line.to_string());
        index += 1;
    }
    while collected.last().is_some_and(|line| line.trim().is_empty()) {
        collected.pop();
    }

    let block_indent = collected
        .iter()
        .filter(|line| !line.trim().is_empty())
        .map(|line| indent_of(line))
        .min()
        .unwrap_or(indent + 1);
    let text: Vec<String> = collected
        .iter()
        .map(|line| {
            if line.len() >= block_indent {
                line[block_indent..].to_string()
            } else {
                line.trim_start().to_string()
            }
        })
        .collect();
    let joined = text.join("\n");
    (if strip { joined } else { format!("{joined}\n") }, index)
}

fn indent_of(line: &str) -> usize {
    line.len() - line.trim_start_matches(' ').len()
}

fn split_key(line: &str) -> Option<(&str, &str)> {
    // Quoted keys are not supported; agent frontmatter never needs them.
    let colon = line.find(':')?;
    let key = line[..colon].trim();
    if key.is_empty()
        || !key.chars().all(|c| c.is_ascii_alphanumeric() || c == '_' || c == '-' || c == '.')
    {
        return None;
    }
    let rest = line[colon + 1..].trim_start();
    // Avoid treating "http://x" as a key.
    if rest.starts_with("//") {
        return None;
    }
    Some((key, rest))
}

fn scalar(raw: &str) -> Value {
    let raw = raw.trim();
    if raw.is_empty() || raw == "~" || raw == "null" {
        return Value::Null;
    }
    if let Some(comment) = strip_trailing_comment(raw) {
        return scalar(comment.trim());
    }
    if (raw.starts_with('"') && raw.ends_with('"') && raw.len() >= 2)
        || (raw.starts_with('\'') && raw.ends_with('\'') && raw.len() >= 2)
    {
        return Value::String(raw[1..raw.len() - 1].to_string());
    }
    if raw.starts_with('[') && raw.ends_with(']') {
        let inner = &raw[1..raw.len() - 1];
        if inner.trim().is_empty() {
            return Value::Array(vec![]);
        }
        return Value::Array(inner.split(',').map(|item| scalar(item)).collect());
    }
    match raw {
        "true" | "True" | "yes" => return Value::Bool(true),
        "false" | "False" | "no" => return Value::Bool(false),
        _ => {}
    }
    if let Ok(int) = raw.parse::<i64>() {
        return Value::from(int);
    }
    if let Ok(float) = raw.parse::<f64>() {
        return Value::from(float);
    }
    Value::String(raw.to_string())
}

fn strip_trailing_comment(raw: &str) -> Option<&str> {
    raw.find(" #").map(|index| &raw[..index])
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn parses_flat_maps() {
        let value = parse("model: anthropic/claude-sonnet-4-6\nmode: primary\nsteps: 40\n");
        assert_eq!(
            value,
            json!({"model": "anthropic/claude-sonnet-4-6", "mode": "primary", "steps": 40})
        );
    }

    #[test]
    fn parses_nested_maps_and_sequences() {
        let value = parse(
            "limit:\n  context: 200000\n  output: 64000\ntags:\n  - a\n  - b\ninline: [1, 2]\n",
        );
        assert_eq!(
            value,
            json!({"limit": {"context": 200000, "output": 64000}, "tags": ["a", "b"], "inline": [1, 2]})
        );
    }

    #[test]
    fn parses_block_scalars_and_bools() {
        // `|` clips to a single trailing newline, `|-` strips it entirely.
        let value = parse(
            "description: Read only agent\nrules: |\n  line one\n  line two\ndisabled: false\n",
        );
        assert_eq!(
            value,
            json!({"description": "Read only agent", "rules": "line one\nline two\n", "disabled": false})
        );
        let stripped = parse("rules: |-\n  line one\n  line two\n");
        assert_eq!(stripped, json!({"rules": "line one\nline two"}));
    }

    #[test]
    fn parses_sequence_of_maps() {
        let value =
            parse("servers:\n  - name: a\n    command: node\n  - name: b\n    command: python\n");
        assert_eq!(
            value,
            json!({"servers": [{"name": "a", "command": "node"}, {"name": "b", "command": "python"}]})
        );
    }

    #[test]
    fn ignores_comments_and_blank_lines() {
        let value = parse("# comment\n\nkey: value\n\n# another\n");
        assert_eq!(value, json!({"key": "value"}));
    }
}
