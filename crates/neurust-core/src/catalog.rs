//! Model catalog. A compact snapshot of models.dev is embedded so a host can
//! resolve models, context limits and pricing with no network access; the
//! snapshot can be refreshed from models.dev at runtime.

use crate::error::Result;
use serde::{Deserialize, Serialize};
use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::OnceLock;

const SNAPSHOT: &str = include_str!("catalog/snapshot.json");
pub const DEFAULT_SOURCE: &str = "https://models.dev/api.json";
pub const MAX_CATALOG_BYTES: usize = 16 * 1024 * 1024;

#[derive(Clone, Debug, Deserialize, Serialize)]
pub struct Catalog {
    #[serde(default)]
    pub generated: String,
    pub providers: Vec<ProviderEntry>,
}

#[derive(Clone, Debug, Deserialize, Serialize)]
pub struct ProviderEntry {
    pub id: String,
    #[serde(default, rename = "nm")]
    pub name: String,
    /// API dialect: anthropic | openai | openai-compatible | google | azure | bedrock.
    #[serde(default = "default_dialect")]
    pub api: String,
    #[serde(default)]
    pub env: Vec<String>,
    #[serde(default)]
    pub models: Vec<ModelEntry>,
}

fn default_dialect() -> String {
    "openai-compatible".to_string()
}

/// Keys are abbreviated to keep the embedded snapshot small; see
/// `scripts/gen-catalog.ps1` for the mapping.
#[derive(Clone, Debug, Default, Deserialize, Serialize)]
pub struct ModelEntry {
    pub id: String,
    #[serde(default, rename = "nm")]
    pub name: String,
    /// Tool calling is supported.
    #[serde(default, rename = "tl")]
    pub tools: bool,
    #[serde(default, rename = "rs")]
    pub reasoning: bool,
    #[serde(default, rename = "at")]
    pub attachment: bool,
    /// Temperature sampling is not supported.
    #[serde(default, rename = "nt")]
    pub no_temperature: bool,
    #[serde(default, rename = "lim")]
    pub limit: Option<Limit>,
    #[serde(default, rename = "cost")]
    pub cost: Option<Cost>,
}

#[derive(Clone, Copy, Debug, Default, Deserialize, Serialize)]
pub struct Limit {
    pub ctx: Option<u64>,
    pub out: Option<u64>,
}

#[derive(Clone, Copy, Debug, Default, Deserialize, Serialize)]
pub struct Cost {
    /// USD per million tokens.
    #[serde(rename = "in")]
    pub input: Option<f64>,
    #[serde(rename = "out")]
    pub output: Option<f64>,
    #[serde(rename = "ca")]
    pub cache_read: Option<f64>,
    #[serde(rename = "cw")]
    pub cache_write: Option<f64>,
}

static BUNDLED: OnceLock<Catalog> = OnceLock::new();

impl Catalog {
    /// The embedded snapshot, parsed once.
    #[must_use]
    pub fn bundled() -> &'static Catalog {
        BUNDLED.get_or_init(|| {
            serde_json::from_str(SNAPSHOT)
                .unwrap_or_else(|_| Catalog { generated: String::new(), providers: vec![] })
        })
    }

    #[must_use]
    pub fn provider(&self, id: &str) -> Option<&ProviderEntry> {
        self.providers.iter().find(|provider| provider.id == id)
    }

    #[must_use]
    pub fn model(&self, provider_id: &str, model_id: &str) -> Option<&ModelEntry> {
        let provider = self.provider(provider_id)?;
        provider.models.iter().find(|model| model.id == model_id)
    }

    #[must_use]
    pub fn context_limit(&self, provider_id: &str, model_id: &str) -> Option<u64> {
        self.model(provider_id, model_id).and_then(|model| model.limit).and_then(|limit| limit.ctx)
    }

    /// Every model across every provider, as `(provider, model)` pairs.
    #[must_use]
    pub fn all_models(&self) -> Vec<(&ProviderEntry, &ModelEntry)> {
        self.providers
            .iter()
            .flat_map(|provider| provider.models.iter().map(move |model| (provider, model)))
            .collect()
    }

    /// Loads the cached catalog when it is fresh, otherwise returns the bundled
    /// snapshot.
    #[must_use]
    pub fn load_cached(cache_dir: &Path, max_age_secs: u64) -> Catalog {
        let path = cache_path(cache_dir);
        if let Ok(text) = std::fs::read_to_string(&path)
            && let Ok(cached) = serde_json::from_str::<CachedCatalog>(&text)
        {
            let age = crate::time::now_secs().saturating_sub(cached.fetched_at);
            if age < max_age_secs {
                return cached.catalog;
            }
        }
        Self::bundled().clone()
    }

    pub fn write_cache(&self, cache_dir: &Path) -> std::io::Result<()> {
        std::fs::create_dir_all(cache_dir).ok();
        let payload = CachedCatalog { fetched_at: crate::time::now_secs(), catalog: self.clone() };
        std::fs::write(cache_path(cache_dir), serde_json::to_vec(&payload)?)
    }

    /// Fetches a models.dev catalog and normalizes it into the embedded shape.
    ///
    /// # Errors
    ///
    /// Returns [`crate::error::Error::Http`] if the catalog could not be
    /// fetched, and [`crate::error::Error::Json`] if the response was not the document
    /// the catalog is defined by.
    pub async fn fetch(url: &str) -> Result<Catalog> {
        let response = reqwest::Client::new()
            .get(url)
            .timeout(std::time::Duration::from_secs(20))
            .send()
            .await
            .map_err(|err| crate::Error::provider(url, err.to_string()))?;
        if !response.status().is_success() {
            return Err(crate::Error::provider(url, format!("HTTP {}", response.status())));
        }
        if response.content_length().is_some_and(|length| length > MAX_CATALOG_BYTES as u64) {
            return Err(crate::Error::provider(
                url,
                format!("catalog response exceeds the {MAX_CATALOG_BYTES}-byte limit"),
            ));
        }
        let mut response = response;
        let mut bytes = Vec::new();
        while let Some(chunk) =
            response.chunk().await.map_err(|err| crate::Error::provider(url, err.to_string()))?
        {
            append_catalog_chunk(&mut bytes, &chunk, MAX_CATALOG_BYTES)
                .map_err(|err| crate::Error::provider(url, err.to_string()))?;
        }
        let body = String::from_utf8(bytes)
            .map_err(|err| crate::Error::provider(url, format!("catalog is not UTF-8: {err}")))?;
        normalize(&body)
    }
}

fn append_catalog_chunk(body: &mut Vec<u8>, chunk: &[u8], limit: usize) -> Result<()> {
    let Some(new_len) = body.len().checked_add(chunk.len()) else {
        return Err(crate::Error::provider("catalog", "response size overflow"));
    };
    if new_len > limit {
        return Err(crate::Error::provider(
            "catalog",
            format!("catalog response exceeds the {limit}-byte limit"),
        ));
    }
    body.extend_from_slice(chunk);
    Ok(())
}

#[derive(Deserialize, Serialize)]
struct CachedCatalog {
    fetched_at: u64,
    catalog: Catalog,
}

#[must_use]
pub fn cache_path(cache_dir: &Path) -> PathBuf {
    cache_dir.join("catalog.json")
}

/// Converts a models.dev document (provider id → { name, env, npm, api, models })
/// into the compact catalog shape.
///
/// # Errors
///
/// Returns [`crate::error::Error::Json`] if a provider or model
/// entry does not have the shape the catalog expects.
pub fn normalize(body: &str) -> Result<Catalog> {
    let raw: HashMap<String, RawProvider> = serde_json::from_str(body)
        .map_err(|err| crate::Error::provider("catalog", err.to_string()))?;
    let mut providers = Vec::new();
    for (id, provider) in raw {
        if provider.models.is_empty() {
            continue;
        }
        let api = dialect_for(&provider);
        let mut models: Vec<ModelEntry> = provider
            .models
            .into_iter()
            .map(|(model_id, model)| ModelEntry {
                id: model_id,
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
        models.sort_by(|a, b| a.id.cmp(&b.id));
        providers.push(ProviderEntry {
            id,
            name: provider.name.unwrap_or_default(),
            api,
            env: provider.env.unwrap_or_default(),
            models,
        });
    }
    providers.sort_by(|a, b| a.id.cmp(&b.id));
    Ok(Catalog { generated: crate::time::utc_date(crate::time::now_ms()), providers })
}

fn dialect_for(provider: &RawProvider) -> String {
    if let Some(api) = &provider.api {
        return api.clone();
    }
    let npm = provider.npm.as_deref().unwrap_or("");
    if npm.contains("anthropic") {
        "anthropic".to_string()
    } else if npm.contains("google") {
        "google".to_string()
    } else if npm.contains("openai-compatible") {
        "openai-compatible".to_string()
    } else if npm.contains("openai") {
        "openai".to_string()
    } else {
        "openai-compatible".to_string()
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

/// `provider/model#variant` reference plus the bits the runner needs.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct ModelRef {
    pub provider: String,
    pub model: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub variant: Option<String>,
}

impl ModelRef {
    #[must_use]
    pub fn parse(text: &str) -> Option<ModelRef> {
        let (text, variant) = match text.split_once('#') {
            Some((text, variant)) => (text, Some(variant.to_string())),
            None => (text, None),
        };
        let (provider, model) = text.split_once('/')?;
        if provider.is_empty() || model.is_empty() {
            return None;
        }
        Some(ModelRef { provider: provider.to_string(), model: model.to_string(), variant })
    }

    #[must_use]
    pub fn to_string_ref(&self) -> String {
        match &self.variant {
            Some(variant) => format!("{}/{}#{}", self.provider, self.model, variant),
            None => format!("{}/{}", self.provider, self.model),
        }
    }

    #[must_use]
    pub fn label(&self) -> String {
        self.model.clone()
    }
}

impl std::fmt::Display for ModelRef {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.to_string_ref())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bundled_catalog_parses_and_covers_the_major_providers() {
        let catalog = Catalog::bundled();
        assert!(!catalog.providers.is_empty());
        for id in ["anthropic", "openai", "google", "openrouter"] {
            let provider = catalog.provider(id).unwrap_or_else(|| panic!("missing provider {id}"));
            assert!(!provider.models.is_empty(), "{id} has no models");
        }
        let anthropic = catalog.provider("anthropic").unwrap();
        assert_eq!(anthropic.api, "anthropic");
        assert!(anthropic.env.contains(&"ANTHROPIC_API_KEY".to_string()));
        assert!(anthropic.models.iter().any(|model| model.id == "claude-sonnet-4-6"));
    }

    #[test]
    fn context_limits_are_available() {
        let catalog = Catalog::bundled();
        let context = catalog.context_limit("anthropic", "claude-sonnet-4-6");
        assert_eq!(context, Some(1_000_000));
    }

    #[test]
    fn parses_model_refs() {
        assert_eq!(
            ModelRef::parse("anthropic/claude-sonnet-4-6"),
            Some(ModelRef {
                provider: "anthropic".to_string(),
                model: "claude-sonnet-4-6".to_string(),
                variant: None
            })
        );
        let with_variant = ModelRef::parse("openai/gpt-5#high").unwrap();
        assert_eq!(with_variant.variant.as_deref(), Some("high"));
        assert_eq!(with_variant.to_string_ref(), "openai/gpt-5#high");
        assert!(ModelRef::parse("nonsense").is_none());
    }

    #[test]
    fn normalizes_models_dev_documents() {
        let body = r#"{
            "test-provider": {
                "name": "Test",
                "env": ["TEST_API_KEY"],
                "npm": "@ai-sdk/anthropic",
                "models": {
                    "model-a": {
                        "name": "Model A",
                        "tool_call": true,
                        "reasoning": true,
                        "temperature": false,
                        "limit": { "context": 100000, "output": 4096 },
                        "cost": { "input": 1, "output": 2, "cache_read": 0.1 },
                        "modalities": { "input": ["text"], "output": ["text"] },
                        "release_date": "2026-01-01"
                    }
                }
            }
        }"#;
        let catalog = normalize(body).unwrap();
        let provider = catalog.provider("test-provider").unwrap();
        assert_eq!(provider.api, "anthropic");
        assert_eq!(provider.env, vec!["TEST_API_KEY".to_string()]);
        let model = catalog.model("test-provider", "model-a").unwrap();
        assert!(model.tools);
        assert!(model.reasoning);
        assert!(model.no_temperature);
        assert_eq!(model.limit.unwrap().ctx, Some(100_000));
        assert_eq!(model.cost.unwrap().cache_read, Some(0.1));
    }

    #[test]
    fn cache_round_trips() {
        let dir = tempfile::tempdir().unwrap();
        let catalog = Catalog::bundled();
        catalog.write_cache(dir.path()).unwrap();
        let loaded = Catalog::load_cached(dir.path(), 3600);
        assert_eq!(loaded.providers.len(), catalog.providers.len());
    }

    #[test]
    fn catalog_response_chunks_are_bounded_before_append() {
        let mut body = b"123".to_vec();
        append_catalog_chunk(&mut body, b"4", 4).unwrap();
        let error = append_catalog_chunk(&mut body, b"5", 4).unwrap_err();
        assert!(error.to_string().contains("4-byte limit"));
        assert_eq!(body, b"1234");
    }

    #[test]
    fn stale_cache_falls_back_to_bundled() {
        let dir = tempfile::tempdir().unwrap();
        std::fs::write(
            cache_path(dir.path()),
            br#"{"fetched_at":0,"catalog":{"generated":"old","providers":[]}}"#,
        )
        .unwrap();
        let loaded = Catalog::load_cached(dir.path(), 60);
        assert_eq!(loaded.providers.len(), Catalog::bundled().providers.len());
    }
}
