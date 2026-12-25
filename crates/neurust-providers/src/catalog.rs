//! HTTP catalog refresh and cache support kept with provider infrastructure.

use neurust_protocol::provider::ProviderError;
use neurust_protocol::{Catalog, Cost, Limit, ModelEntry, ProviderEntry};
use serde::{Deserialize, Serialize};
use std::collections::HashMap;
use std::path::{Path, PathBuf};

pub const DEFAULT_SOURCE: &str = "https://models.dev/api.json";
pub const MAX_CATALOG_BYTES: usize = 16 * 1024 * 1024;

#[derive(Deserialize, Serialize)]
struct CachedCatalog {
    fetched_at: u64,
    catalog: Catalog,
}

#[must_use]
pub fn cache_path(cache_dir: &Path) -> PathBuf {
    cache_dir.join("catalog.json")
}

#[must_use]
pub fn load_cached(cache_dir: &Path, max_age_secs: u64) -> Catalog {
    let path = cache_path(cache_dir);
    if let Ok(text) = std::fs::read_to_string(path)
        && let Ok(cached) = serde_json::from_str::<CachedCatalog>(&text)
    {
        let now = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap_or_default()
            .as_secs();
        if now.saturating_sub(cached.fetched_at) < max_age_secs {
            return cached.catalog;
        }
    }
    Catalog::bundled().clone()
}

pub fn write_cache(catalog: &Catalog, cache_dir: &Path) -> std::io::Result<()> {
    std::fs::create_dir_all(cache_dir)?;
    let fetched_at = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .unwrap_or_default()
        .as_secs();
    let payload = CachedCatalog { fetched_at, catalog: catalog.clone() };
    std::fs::write(cache_path(cache_dir), serde_json::to_vec(&payload)?)
}

/// Downloads and normalizes the models.dev JSON catalog with a hard response
/// size limit. The engine does not own this network operation.
pub async fn fetch(url: &str) -> Result<Catalog, ProviderError> {
    let mut response = reqwest::Client::new()
        .get(url)
        .timeout(std::time::Duration::from_secs(20))
        .send()
        .await
        .map_err(|error| ProviderError::new("catalog", error.to_string()))?;
    if !response.status().is_success() {
        return Err(ProviderError::with_status(
            "catalog",
            response.status().as_u16(),
            format!("HTTP {}", response.status()),
            None,
        ));
    }
    if response.content_length().is_some_and(|length| length > MAX_CATALOG_BYTES as u64) {
        return Err(ProviderError::new(
            "catalog",
            format!("catalog response exceeds the {MAX_CATALOG_BYTES}-byte limit"),
        ));
    }
    let mut bytes = Vec::new();
    while let Some(chunk) =
        response.chunk().await.map_err(|error| ProviderError::new("catalog", error.to_string()))?
    {
        let Some(size) = bytes.len().checked_add(chunk.len()) else {
            return Err(ProviderError::new("catalog", "catalog response size overflow"));
        };
        if size > MAX_CATALOG_BYTES {
            return Err(ProviderError::new(
                "catalog",
                format!("catalog response exceeds the {MAX_CATALOG_BYTES}-byte limit"),
            ));
        }
        bytes.extend_from_slice(&chunk);
    }
    let body = String::from_utf8(bytes)
        .map_err(|error| ProviderError::new("catalog", format!("catalog is not UTF-8: {error}")))?;
    normalize(&body)
}

/// Converts models.dev's provider → model document to the compact SDK shape.
pub fn normalize(body: &str) -> Result<Catalog, ProviderError> {
    let raw: HashMap<String, RawProvider> = serde_json::from_str(body)
        .map_err(|error| ProviderError::new("catalog", error.to_string()))?;
    let mut providers = Vec::new();
    for (id, provider) in raw {
        if provider.models.is_empty() {
            continue;
        }
        let api = dialect_for(&provider);
        let mut models: Vec<ModelEntry> = provider
            .models
            .into_iter()
            .map(|(id, model)| ModelEntry {
                id,
                name: model.name.unwrap_or_default(),
                tools: model.tool_call.unwrap_or(false),
                reasoning: model.reasoning.unwrap_or(false),
                attachment: model.attachment.unwrap_or(false),
                no_temperature: model.temperature == Some(false),
                limit: model.limit.map(|limit| Limit { ctx: limit.context, out: limit.output }),
                cost: model.cost.map(|cost| Cost {
                    input: cost.input,
                    output: cost.output,
                    cache_read: cost.cache_read,
                    cache_write: cost.cache_write,
                }),
            })
            .collect();
        models.sort_by(|left, right| left.id.cmp(&right.id));
        providers.push(ProviderEntry {
            id,
            name: provider.name.unwrap_or_default(),
            api,
            env: provider.env.unwrap_or_default(),
            models,
        });
    }
    providers.sort_by(|left, right| left.id.cmp(&right.id));
    let generated = chrono_free_date();
    Ok(Catalog { generated, providers })
}

fn chrono_free_date() -> String {
    // Stable enough for an informational snapshot stamp; no date crate is
    // required in the provider API or model contract.
    let days = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .unwrap_or_default()
        .as_secs()
        .checked_div(86_400)
        .unwrap_or_default() as i64;
    let z = days + 719_468;
    let era = z.div_euclid(146_097);
    let day_of_era = z - era * 146_097;
    let year_of_era =
        (day_of_era - day_of_era / 1_460 + day_of_era / 36_524 - day_of_era / 146_096) / 365;
    let mut year = year_of_era + era * 400;
    let day_of_year = day_of_era - (365 * year_of_era + year_of_era / 4 - year_of_era / 100);
    let month_prime = (5 * day_of_year + 2) / 153;
    let day = day_of_year - (153 * month_prime + 2) / 5 + 1;
    let month = month_prime + if month_prime < 10 { 3 } else { -9 };
    year += i64::from(month <= 2);
    format!("{year:04}-{month:02}-{day:02}")
}

fn dialect_for(provider: &RawProvider) -> String {
    if let Some(api) = &provider.api {
        return api.clone();
    }
    let npm = provider.npm.as_deref().unwrap_or("");
    if npm.contains("anthropic") {
        "anthropic".into()
    } else if npm.contains("google") {
        "google".into()
    } else if npm.contains("openai-compatible") {
        "openai-compatible".into()
    } else if npm.contains("openai") {
        "openai".into()
    } else {
        "openai-compatible".into()
    }
}

#[derive(Deserialize)]
struct RawProvider {
    #[serde(default)]
    name: Option<String>,
    #[serde(default)]
    env: Option<Vec<String>>,
    #[serde(default)]
    npm: Option<String>,
    #[serde(default)]
    api: Option<String>,
    #[serde(default)]
    models: HashMap<String, RawModel>,
}

#[derive(Deserialize)]
struct RawModel {
    #[serde(default)]
    name: Option<String>,
    #[serde(default, rename = "tool_call")]
    tool_call: Option<bool>,
    #[serde(default)]
    reasoning: Option<bool>,
    #[serde(default)]
    attachment: Option<bool>,
    #[serde(default)]
    temperature: Option<bool>,
    #[serde(default)]
    limit: Option<RawLimit>,
    #[serde(default)]
    cost: Option<RawCost>,
}

#[derive(Deserialize)]
struct RawLimit {
    #[serde(default)]
    context: Option<u64>,
    #[serde(default)]
    output: Option<u64>,
}

#[derive(Deserialize)]
struct RawCost {
    #[serde(default)]
    input: Option<f64>,
    #[serde(default)]
    output: Option<f64>,
    #[serde(default, rename = "cache_read")]
    cache_read: Option<f64>,
    #[serde(default, rename = "cache_write")]
    cache_write: Option<f64>,
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn normalizes_a_models_dev_provider_and_model() {
        let catalog = normalize(
            r#"{"example":{"name":"Example","env":["EXAMPLE_KEY"],"npm":"@ai-sdk/openai-compatible","models":{"demo":{"name":"Demo","tool_call":true,"reasoning":false,"limit":{"context":8192,"output":1024}}}}}"#,
        )
        .unwrap();
        let provider = catalog.provider("example").unwrap();
        assert_eq!(provider.api, "openai-compatible");
        assert_eq!(provider.env, ["EXAMPLE_KEY"]);
        assert!(catalog.model("example", "demo").unwrap().tools);
        assert_eq!(catalog.context_limit("example", "demo"), Some(8192));
        assert!(catalog.generated.contains('-'));
    }

    #[test]
    fn catalog_cache_round_trips_and_corrupt_cache_falls_back() {
        let directory = tempfile::tempdir().unwrap();
        let catalog =
            normalize(r#"{"example":{"name":"Example","models":{"demo":{"tool_call":true}}}}"#)
                .unwrap();
        write_cache(&catalog, directory.path()).unwrap();
        assert_eq!(load_cached(directory.path(), 60).providers.len(), 1);
        std::fs::write(cache_path(directory.path()), "invalid").unwrap();
        assert_eq!(
            load_cached(directory.path(), 60).providers.len(),
            Catalog::bundled().providers.len()
        );
    }
}
