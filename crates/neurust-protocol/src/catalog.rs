//! Model metadata shared by engines and provider implementations.

use serde::{Deserialize, Serialize};
use std::sync::OnceLock;

const SNAPSHOT: &str = include_str!("catalog/snapshot.json");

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
    #[serde(default = "default_dialect")]
    pub api: String,
    #[serde(default)]
    pub env: Vec<String>,
    #[serde(default)]
    pub models: Vec<ModelEntry>,
}

fn default_dialect() -> String {
    "openai-compatible".to_owned()
}

#[derive(Clone, Debug, Default, Deserialize, Serialize)]
pub struct ModelEntry {
    pub id: String,
    #[serde(default, rename = "nm")]
    pub name: String,
    #[serde(default, rename = "tl")]
    pub tools: bool,
    #[serde(default, rename = "rs")]
    pub reasoning: bool,
    #[serde(default, rename = "at")]
    pub attachment: bool,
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
    /// Returns the compact embedded model metadata snapshot.
    #[must_use]
    pub fn bundled() -> &'static Catalog {
        BUNDLED.get_or_init(|| {
            serde_json::from_str(SNAPSHOT)
                .unwrap_or_else(|_| Catalog { generated: String::new(), providers: Vec::new() })
        })
    }

    #[must_use]
    pub fn provider(&self, id: &str) -> Option<&ProviderEntry> {
        self.providers.iter().find(|provider| provider.id == id)
    }

    #[must_use]
    pub fn model(&self, provider_id: &str, model_id: &str) -> Option<&ModelEntry> {
        self.provider(provider_id)?.models.iter().find(|model| model.id == model_id)
    }

    #[must_use]
    pub fn context_limit(&self, provider_id: &str, model_id: &str) -> Option<u64> {
        self.model(provider_id, model_id).and_then(|model| model.limit).and_then(|limit| limit.ctx)
    }

    #[must_use]
    pub fn all_models(&self) -> Vec<(&ProviderEntry, &ModelEntry)> {
        self.providers
            .iter()
            .flat_map(|provider| provider.models.iter().map(move |model| (provider, model)))
            .collect()
    }
}

/// `provider/model#variant` reference.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct ModelRef {
    pub provider: String,
    pub model: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub variant: Option<String>,
}

impl ModelRef {
    #[must_use]
    pub fn parse(text: &str) -> Option<Self> {
        let (text, variant) = match text.split_once('#') {
            Some((text, variant)) => (text, Some(variant.to_owned())),
            None => (text, None),
        };
        let (provider, model) = text.split_once('/')?;
        if provider.is_empty() || model.is_empty() {
            return None;
        }
        Some(Self { provider: provider.to_owned(), model: model.to_owned(), variant })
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
    fn embedded_catalog_contains_headline_providers() {
        let catalog = Catalog::bundled();
        assert!(!catalog.providers.is_empty());
        for provider in ["anthropic", "openai", "google", "openrouter"] {
            assert!(catalog.provider(provider).is_some(), "missing {provider}");
        }
    }

    #[test]
    fn model_reference_preserves_variants_and_slashes() {
        let reference = ModelRef::parse("gateway/vendor/model#high").unwrap();
        assert_eq!(reference.provider, "gateway");
        assert_eq!(reference.model, "vendor/model");
        assert_eq!(reference.variant.as_deref(), Some("high"));
        assert_eq!(reference.to_string_ref(), "gateway/vendor/model#high");
    }
}
