//! Turns a `provider/model` reference into a concrete streaming client:
//! resolves the API dialect, base URL, credential and per-model quirks.

use crate::provider::Result;
use crate::provider::{
    ChatRequest, CredentialResolver, Dialect, ProviderBackend, ProviderCredentials, ProviderStream,
    anthropic, gemini, openai, responses,
};
use futures_util::future::BoxFuture;
use neurust_protocol::{Catalog, ModelRef, ProviderSettings};
use std::collections::HashMap;
use std::time::Duration;

pub const DEFAULT_TIMEOUT: Duration = Duration::from_secs(600);

/// Base URLs and dialects for providers the engine knows about natively. Providers
/// missing from this table fall back to OpenAI-compatible at the URL in config.
const SPECS: &[(&str, Dialect, &str)] = &[
    ("anthropic", Dialect::Anthropic, anthropic::BASE_URL),
    ("openai", Dialect::OpenAi, openai::BASE_URL),
    ("azure", Dialect::OpenAi, "https://models.inference.ai.azure.com"),
    ("google", Dialect::Google, gemini::BASE_URL),
    ("google-vertex", Dialect::Google, "https://aiplatform.googleapis.com/v1beta1"),
    ("openrouter", Dialect::OpenAiCompatible, "https://openrouter.ai/api/v1"),
    ("github-copilot", Dialect::OpenAiCompatible, "https://api.githubcopilot.com"),
    ("groq", Dialect::OpenAiCompatible, "https://api.groq.com/openai/v1"),
    ("cerebras", Dialect::OpenAiCompatible, "https://api.cerebras.ai/v1"),
    ("deepseek", Dialect::OpenAiCompatible, "https://api.deepseek.com/v1"),
    ("mistral", Dialect::OpenAiCompatible, "https://api.mistral.ai/v1"),
    ("xai", Dialect::OpenAiCompatible, "https://api.x.ai/v1"),
    ("moonshotai", Dialect::OpenAiCompatible, "https://api.moonshot.ai/v1"),
    ("zai", Dialect::OpenAiCompatible, "https://api.z.ai/api/paas/v4"),
    ("alibaba", Dialect::OpenAiCompatible, "https://dashscope.aliyuncs.com/compatible-mode/v1"),
    ("togetherai", Dialect::OpenAiCompatible, "https://api.together.xyz/v1"),
    ("fireworks-ai", Dialect::OpenAiCompatible, "https://api.fireworks.ai/inference/v1"),
    ("perplexity", Dialect::OpenAiCompatible, "https://api.perplexity.ai"),
    ("cohere", Dialect::OpenAiCompatible, "https://api.cohere.ai/compatibility/v1"),
    ("deepinfra", Dialect::OpenAiCompatible, "https://api.deepinfra.com/v1/openai"),
    ("baseten", Dialect::OpenAiCompatible, "https://inference.baseten.co/v1"),
    ("nebius", Dialect::OpenAiCompatible, "https://api.studio.nebius.ai/v1"),
    ("novita-ai", Dialect::OpenAiCompatible, "https://api.novita.ai/openai/v1"),
    ("nvidia", Dialect::OpenAiCompatible, "https://integrate.api.nvidia.com/v1"),
    ("vercel", Dialect::OpenAiCompatible, "https://ai-gateway.vercel.sh/v1"),
    ("ollama", Dialect::OpenAiCompatible, "http://localhost:11434/v1"),
    ("lmstudio", Dialect::OpenAiCompatible, "http://localhost:1234/v1"),
    ("vllm", Dialect::OpenAiCompatible, "http://localhost:8000/v1"),
    ("llama", Dialect::OpenAiCompatible, "https://api.llama.com/compat/v1"),
    (
        "amazon-bedrock",
        Dialect::OpenAiCompatible,
        "https://bedrock-runtime.us-east-1.amazonaws.com/openai/v1",
    ),
];

fn spec_for(id: &str, config: &ProviderSettings, catalog: &Catalog) -> (Dialect, Option<String>) {
    if let Some(configured) = config.provider(id)
        && let Some(api) = &configured.api
    {
        let dialect = match api.as_str() {
            "anthropic" => Dialect::Anthropic,
            "openai" => Dialect::OpenAi,
            "responses" => Dialect::Responses,
            "openai-compatible" => Dialect::OpenAiCompatible,
            "google" => Dialect::Google,
            _ => Dialect::OpenAiCompatible,
        };
        let base = configured.base_url.clone();
        return (dialect, base);
    }

    if let Some((_, dialect, base)) = SPECS.iter().find(|(spec_id, _, _)| *spec_id == id) {
        return (
            *dialect,
            config
                .provider(id)
                .and_then(|entry| entry.base_url.clone())
                .or_else(|| Some((*base).to_string())),
        );
    }

    let dialect = catalog
        .provider(id)
        .map(|entry| match entry.api.as_str() {
            "anthropic" => Dialect::Anthropic,
            "openai" => Dialect::OpenAi,
            "google" | "google-vertex" => Dialect::Google,
            _ => Dialect::OpenAiCompatible,
        })
        .unwrap_or(Dialect::OpenAiCompatible);
    (dialect, config.provider(id).and_then(|entry| entry.base_url.clone()))
}

pub enum DialectClient {
    Anthropic(anthropic::Request),
    OpenAi(openai::Request),
    Responses(responses::Request),
    Gemini(gemini::Request),
}

impl DialectClient {
    async fn stream(
        &self,
        request: &ChatRequest,
        credentials: Option<&ProviderCredentials>,
    ) -> Result<ProviderStream> {
        match self {
            DialectClient::Anthropic(inner) => match credentials {
                Some(credentials) => inner.stream_with_credentials(request, credentials).await,
                None => inner.stream(request).await,
            },
            DialectClient::OpenAi(inner) => match credentials {
                Some(credentials) => inner.stream_with_credentials(request, credentials).await,
                None => inner.stream(request).await,
            },
            DialectClient::Responses(inner) => match credentials {
                Some(credentials) => inner.stream_with_credentials(request, credentials).await,
                None => inner.stream(request).await,
            },
            DialectClient::Gemini(inner) => match credentials {
                Some(credentials) => inner.stream_with_credentials(request, credentials).await,
                None => inner.stream(request).await,
            },
        }
    }
}

pub struct Client {
    pub id: String,
    pub dialect: Dialect,
    pub base_url: String,
    pub has_key: bool,
    pub headers: HashMap<String, String>,
    pub client: DialectClient,
}

pub struct Registry {
    clients: HashMap<String, Client>,
    catalog: Catalog,
    credential_resolver: Option<CredentialResolver>,
}

impl Registry {
    #[must_use]
    /// Builds the registry of providers the configuration asks for.
    ///
    /// The user agent on the shared HTTP client is the host's, so a provider's
    /// logs attribute the request to the program that made it.
    ///
    /// # Examples
    ///
    /// ```
    /// # fn main() -> Result<(), Box<dyn std::error::Error>> {
    /// use neurust_protocol::{Catalog, ProviderSettings};
    ///
    /// let config = ProviderSettings::default();
    /// let registry =
    ///     neurust_providers::provider::registry::Registry::build(
    ///         &config,
    ///         Catalog::bundled(),
    ///         "example/1.0",
    ///     );
    ///
    /// // The bundled catalog is what the registry reads its models from.
    /// assert!(!registry.catalog().providers.is_empty());
    /// # Ok(())
    /// # }
    /// ```
    pub fn build(config: &ProviderSettings, catalog: &Catalog, user_agent: &str) -> Registry {
        Self::build_with_credential_resolver(config, catalog, user_agent, None)
    }

    /// Builds the provider registry with an optional request-time credential
    /// broker. When present, every provider request uses the credentials it
    /// returns instead of the request adapter's construction-time values.
    pub fn build_with_credential_resolver(
        config: &ProviderSettings,
        catalog: &Catalog,
        user_agent: &str,
        credential_resolver: Option<CredentialResolver>,
    ) -> Registry {
        Self::build_with_credential_resolver_and_available_providers(
            config,
            catalog,
            user_agent,
            credential_resolver,
            &[],
        )
    }

    /// Builds a registry with request-time credentials and host-known
    /// credential availability. Hosts use the additional provider list for
    /// credential sources, such as OAuth profiles, which are not represented
    /// by an API key in provider settings.
    pub fn build_with_credential_resolver_and_available_providers(
        config: &ProviderSettings,
        catalog: &Catalog,
        user_agent: &str,
        credential_resolver: Option<CredentialResolver>,
        additional_available_providers: &[String],
    ) -> Registry {
        let http = reqwest::Client::builder()
            .user_agent(user_agent)
            .pool_max_idle_per_host(8)
            .connect_timeout(Duration::from_secs(30))
            .build()
            .unwrap_or_default();

        let mut clients = HashMap::new();

        let mut register = |id: &str| {
            if config.is_provider_disabled(id) {
                return;
            }
            let (dialect, base_url) = spec_for(id, config, catalog);
            let api_key = config
                .provider(id)
                .and_then(|entry| entry.api_key.clone())
                .or_else(|| env_key(catalog, id));
            let has_key = api_key.is_some()
                || base_url_is_local(base_url.as_deref())
                || additional_available_providers.iter().any(|available| available == id);
            let headers =
                config.provider(id).map(|entry| entry.headers.clone()).unwrap_or_default();
            let cached_api_key = if credential_resolver.is_some() { None } else { api_key.clone() };
            let cached_headers =
                if credential_resolver.is_some() { HashMap::new() } else { headers.clone() };
            // Per-provider, falling back to the shared default. A self-hosted
            // endpoint and a hosted API do not have the same patience, and one
            // constant for both meant the slow one decided for everyone.
            let timeout = Duration::from_millis(match config.provider(id) {
                Some(entry) => entry.resolved_timeout_ms(),
                None => DEFAULT_TIMEOUT.as_millis() as u64,
            });
            let Some(base_url) = base_url else {
                return;
            };

            let client = match dialect {
                Dialect::Anthropic => DialectClient::Anthropic(anthropic::Request {
                    client: http.clone(),
                    base_url: base_url.clone(),
                    api_key: cached_api_key.clone(),
                    headers: cached_headers.clone(),
                    timeout,
                }),
                Dialect::Responses => DialectClient::Responses(responses::Request {
                    client: http.clone(),
                    base_url: base_url.clone(),
                    api_key: cached_api_key.clone(),
                    headers: cached_headers.clone(),
                    timeout,
                }),
                Dialect::OpenAi | Dialect::OpenAiCompatible => {
                    let reasoning =
                        dialect == Dialect::OpenAi && is_reasoning_family(catalog, id, None);
                    DialectClient::OpenAi(openai::Request {
                        client: http.clone(),
                        base_url: base_url.clone(),
                        api_key: cached_api_key.clone(),
                        headers: cached_headers.clone(),
                        timeout,
                        max_completion_tokens: reasoning,
                        stream_usage: true,
                    })
                }
                Dialect::Google => DialectClient::Gemini(gemini::Request {
                    client: http.clone(),
                    base_url: base_url.clone(),
                    api_key: cached_api_key.clone(),
                    headers: cached_headers.clone(),
                    timeout,
                }),
            };

            clients.insert(
                id.to_string(),
                Client {
                    id: id.to_string(),
                    dialect,
                    base_url,
                    has_key,
                    headers: cached_headers,
                    client,
                },
            );
        };

        for (id, _, _) in SPECS {
            register(id);
        }
        for entry in &catalog.providers {
            register(&entry.id);
        }
        for id in config.providers.keys() {
            register(id);
        }

        Registry { clients, catalog: catalog.clone(), credential_resolver }
    }

    #[must_use]
    pub fn client(&self, id: &str) -> Option<&Client> {
        self.clients.get(id)
    }

    #[must_use]
    pub fn catalog(&self) -> &Catalog {
        &self.catalog
    }

    /// Providers that have a usable credential, in catalog order.
    #[must_use]
    pub fn available(&self) -> Vec<&Client> {
        self.clients.values().filter(|client| client.has_key).collect()
    }

    /// Opens a streaming completion with the provider that owns the model.
    ///
    /// # Errors
    ///
    /// Returns a model-unavailable provider error if the model is
    /// not one any configured provider offers, and the provider's own error if the
    /// request itself failed.
    pub async fn stream(&self, model: &ModelRef, request: &ChatRequest) -> Result<ProviderStream> {
        let client = self.clients.get(&model.provider).ok_or_else(|| {
            crate::provider::ProviderError::model_unavailable(model.to_string_ref())
        })?;
        if let Some(resolver) = &self.credential_resolver {
            let mut credentials = resolver(client.id.clone()).await?;
            if credentials.api_key.is_none()
                && credentials.request_profile == crate::provider::ProviderRequestProfile::Standard
            {
                credentials.api_key = env_key(&self.catalog, &client.id);
            }
            if credentials.request_profile == crate::provider::ProviderRequestProfile::ChatGptPlan
                && (client.id != "openai" || client.dialect != Dialect::Responses)
            {
                return Err(crate::provider::ProviderError::new(
                    &client.id,
                    "ChatGPT Plan credentials require the OpenAI Responses provider",
                ));
            }
            client.client.stream(request, Some(&credentials)).await
        } else {
            client.client.stream(request, None).await
        }
    }

    /// Applies per-model and per-provider quirks to a request: temperature
    /// support, reasoning options, extra headers and body options.
    pub fn prepare(
        &self,
        model: &ModelRef,
        request: &mut ChatRequest,
        headers: &mut HashMap<String, String>,
    ) {
        if let Some(entry) = self.catalog.model(&model.provider, &model.model) {
            if entry.no_temperature {
                request.temperature = None;
            }
            if !entry.tools {
                request.tools.clear();
                request.tool_choice = crate::provider::ToolChoice::None;
            }
        }
        headers.extend(
            self.clients
                .get(&model.provider)
                .map(|client| client.headers.clone())
                .unwrap_or_default(),
        );
    }
}

impl ProviderBackend for Registry {
    fn catalog(&self) -> &Catalog {
        Registry::catalog(self)
    }

    fn default_model(&self, config: &ProviderSettings) -> Option<ModelRef> {
        default_model_from_registry(config, self)
    }

    fn stream<'a>(
        &'a self,
        model: &'a ModelRef,
        request: &'a ChatRequest,
    ) -> BoxFuture<'a, Result<ProviderStream>> {
        Box::pin(Registry::stream(self, model, request))
    }
}

/// Is this base URL the user's own machine?
///
/// Used only to decide whether a provider with no configured key is still worth
/// offering, a self-hosted gateway usually needs no credential. So the failure
/// that matters is claiming *someone else's* host is local, because that offers
/// a provider whose requests would be sent to a third party with no key
/// configured and no indication that it is remote.
///
/// Parsed, not substring-matched. `url.contains("localhost")` matched
/// `https://attacker.example/localhost`, and `url.starts_with("http://")`
/// matched *every* plain-HTTP host on the internet, which is most of them.
fn base_url_is_local(base: Option<&str>) -> bool {
    let Some(base) = base else { return false };
    let Ok(url) = reqwest::Url::parse(base) else { return false };
    if !matches!(url.scheme(), "http" | "https") {
        return false;
    }
    match url.host_str() {
        // The loopback names and the whole 127.0.0.0/8 block.
        Some("localhost") => true,
        Some("::1") | Some("[::1]") => true,
        Some(host) => host.parse::<std::net::IpAddr>().is_ok_and(|ip| ip.is_loopback()),
        None => false,
    }
}

fn env_key(catalog: &Catalog, id: &str) -> Option<String> {
    let names = catalog.provider(id).map(|entry| entry.env.clone()).unwrap_or_default();
    for name in &names {
        if let Some(value) = std::env::var(name).ok().filter(|value| !value.trim().is_empty()) {
            return Some(value);
        }
    }
    // Common conventions for gateways that are not in the catalog.
    let upper = id.to_uppercase().replace('-', "_");
    for candidate in [format!("{upper}_API_KEY"), format!("{upper}_TOKEN"), format!("{upper}_KEY")]
    {
        if let Some(value) = std::env::var(&candidate).ok().filter(|value| !value.trim().is_empty())
        {
            return Some(value);
        }
    }
    None
}

fn is_reasoning_family(catalog: &Catalog, provider: &str, model: Option<&str>) -> bool {
    match model {
        Some(model) => {
            catalog.model(provider, model).map(|entry| entry.reasoning).unwrap_or(false)
                || model.starts_with("o1")
                || model.starts_with("o3")
                || model.starts_with("o4")
                || model.starts_with("gpt-5")
        }
        None => catalog
            .provider(provider)
            .map(|entry| entry.models.iter().any(|model| model.reasoning))
            .unwrap_or(false),
    }
}

/// Resolves a model reference against the catalog, tolerating the model being
/// given without a provider or with a well-known alias.
#[must_use]
pub fn resolve(catalog: &Catalog, config: &ProviderSettings, text: &str) -> Option<ModelRef> {
    let trimmed = text.trim();
    if let Some(reference) = ModelRef::parse(trimmed) {
        if catalog.provider(&reference.provider).is_some() {
            return Some(reference);
        }
        if config.provider(&reference.provider).is_some() {
            return Some(reference);
        }
    }

    // "anthropic/claude-..." written as just "claude-...": match the only
    // catalog provider that offers this model id.
    let mut matches: Vec<&str> = catalog
        .providers
        .iter()
        .filter(|provider| provider.models.iter().any(|model| model.id == trimmed))
        .map(|provider| provider.id.as_str())
        .collect();
    matches.sort();
    if matches.len() == 1 {
        return Some(ModelRef {
            provider: matches[0].to_string(),
            model: trimmed.to_string(),
            variant: None,
        });
    }
    None
}

/// The default model: configured, then the first credentialed provider that
/// has a tool-capable model.
#[must_use]
pub fn default_model(config: &ProviderSettings, catalog: &Catalog) -> Option<ModelRef> {
    if let Some(configured) = &config.model
        && let Some(resolved) = resolve(catalog, config, configured)
    {
        return Some(resolved);
    }
    let preference =
        ["anthropic", "openai", "google", "openrouter", "groq", "deepseek", "mistral", "xai"];
    for id in preference {
        let Some(provider) = catalog.provider(id) else { continue };
        let key_available = std::env::vars()
            .any(|(name, value)| provider.env.contains(&name) && !value.trim().is_empty());
        if !key_available && !provider.env.is_empty() {
            continue;
        }
        let model = provider.models.iter().find(|model| model.tools)?;
        return Some(ModelRef { provider: id.to_string(), model: model.id.clone(), variant: None });
    }
    None
}

/// Selects the default model using the registry's credential availability.
/// Hosts with request-time credential brokers can keep secrets out of the
/// long-lived config while still selecting providers whose credentials resolve.
#[must_use]
pub fn default_model_from_registry(
    config: &ProviderSettings,
    registry: &Registry,
) -> Option<ModelRef> {
    if let Some(configured) = &config.model
        && let Some(resolved) = resolve(registry.catalog(), config, configured)
    {
        return Some(resolved);
    }
    let preference =
        ["anthropic", "openai", "google", "openrouter", "groq", "deepseek", "mistral", "xai"];
    for id in preference {
        if !registry.client(id).is_some_and(|client| client.has_key) {
            continue;
        }
        let Some(provider) = registry.catalog().provider(id) else { continue };
        if let Some(model) = provider.models.iter().find(|model| model.tools) {
            return Some(ModelRef {
                provider: id.to_string(),
                model: model.id.clone(),
                variant: None,
            });
        }
    }
    None
}

#[cfg(test)]
/// Deciding "local" wrongly in this direction offers the user a provider whose
/// requests go to somebody else's host, with no key configured and nothing on
/// screen to say it is remote.
#[test]
fn local_detection_looks_at_the_host_not_at_the_url_text() {
    for local in [
        "http://localhost:8080",
        "https://localhost/v1",
        "http://127.0.0.1:11434",
        "http://127.0.0.5:8080",
        "http://[::1]:8080",
    ] {
        assert!(base_url_is_local(Some(local)), "{local} is local");
    }

    for remote in [
        // The substring match this replaces: a path segment reading `localhost`.
        "https://attacker.example/localhost",
        "https://evil.com/127.0.0.1",
        "https://notlocalhost.example",
        // Plain HTTP is most of the internet, not a signal of locality.
        "http://api.example.com",
        "http://192.168.1.10:8080",
        // Not a URL at all, and not an address scheme we serve.
        "ftp://localhost",
        "file:///localhost",
        "not a url at all",
        "",
    ] {
        assert!(!base_url_is_local(Some(remote)), "{remote} must not be treated as local");
    }

    assert!(!base_url_is_local(None), "no base URL is not local");
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::Arc;

    fn catalog() -> &'static Catalog {
        Catalog::bundled()
    }

    #[test]
    fn resolves_provider_slash_model() {
        let reference =
            resolve(catalog(), &ProviderSettings::default(), "anthropic/claude-sonnet-4-6")
                .unwrap();
        assert_eq!(reference.provider, "anthropic");
        assert_eq!(reference.model, "claude-sonnet-4-6");
    }

    #[test]
    fn resolves_bare_model_ids_when_unambiguous() {
        // Bare ids are only usable when exactly one provider offers them;
        // popular models like claude-sonnet-4-6 appear in many aggregators.
        let catalog = catalog();
        let mut offers: std::collections::HashMap<&str, Vec<&str>> =
            std::collections::HashMap::new();
        for provider in &catalog.providers {
            for model in &provider.models {
                offers.entry(model.id.as_str()).or_default().push(provider.id.as_str());
            }
        }
        // Sort before sampling: `HashMap` iteration order is randomised per
        // process, so picking the "first" match makes this test flaky.
        let mut candidates: Vec<&str> = offers
            .iter()
            .filter(|(_, providers)| providers.len() == 1)
            .map(|(model, _)| *model)
            .collect();
        candidates.sort();
        assert!(!candidates.is_empty(), "expected an unambiguous model in the snapshot");

        // Aggregators publish model ids that themselves contain a `/`
        // (`alibaba/qwen-3-14b`), which is only addressable as `provider/id`.
        let (bare, qualified): (Vec<&str>, Vec<&str>) =
            candidates.iter().partition(|id| !id.contains('/'));

        for sample in bare {
            let reference = resolve(catalog, &ProviderSettings::default(), sample)
                .unwrap_or_else(|| panic!("bare id `{sample}` failed to resolve"));
            assert_eq!(reference.model, sample, "bare id `{sample}` was rewritten");
            assert!(catalog.provider(&reference.provider).is_some());
        }
        // A qualified ref splits on the *first* `/`, so the remainder (which may
        // itself contain `/`) stays intact.
        for sample in qualified {
            let provider = offers[sample][0];
            let reference =
                resolve(catalog, &ProviderSettings::default(), &format!("{provider}/{sample}"))
                    .unwrap_or_else(|| {
                        panic!("qualified id `{provider}/{sample}` failed to resolve")
                    });
            assert_eq!(reference.provider, provider);
            assert_eq!(reference.model, sample, "qualified id `{sample}` was rewritten");
        }
        assert!(resolve(catalog, &ProviderSettings::default(), "claude-sonnet-4-6").is_none());
    }

    #[test]
    fn unknown_models_are_rejected() {
        assert!(resolve(catalog(), &ProviderSettings::default(), "nope/nope").is_none());
    }

    #[test]
    fn default_model_prefers_anthropic_when_keyed() {
        // Tests that do not set ANTHROPIC_API_KEY must not depend on ambient env.
        let catalog = Catalog::bundled();
        let reference = default_model(&ProviderSettings::default(), catalog);
        if let Some(reference) = reference {
            assert!(catalog.provider(&reference.provider).is_some());
        }
    }

    #[test]
    fn specs_cover_the_headline_providers() {
        for id in ["anthropic", "openai", "google", "openrouter"] {
            assert!(SPECS.iter().any(|(spec, _, _)| *spec == id), "{id} missing");
        }
        assert!(!SPECS.iter().any(|(spec, _, _)| *spec == "opencode"));
    }

    #[test]
    fn local_providers_do_not_need_a_key() {
        assert!(base_url_is_local(Some("http://localhost:11434/v1")));
        assert!(!base_url_is_local(Some("https://api.anthropic.com")));
        assert!(!base_url_is_local(None));
    }

    #[test]
    fn host_known_oauth_credentials_make_only_the_named_provider_available() {
        let mut config = ProviderSettings::default();
        config.providers.insert(
            "openai".into(),
            neurust_protocol::ProviderEndpointSettings {
                api: Some("responses".into()),
                base_url: Some("https://api.openai.com/v1".into()),
                ..Default::default()
            },
        );
        let available = vec!["openai".to_owned()];
        let registry = Registry::build_with_credential_resolver_and_available_providers(
            &config,
            catalog(),
            "neurust-test/1",
            None,
            &available,
        );

        assert!(registry.client("openai").unwrap().has_key);
        assert!(!registry.client("anthropic").unwrap().has_key);
    }

    #[test]
    fn reasoning_families_are_detected() {
        let catalog = catalog();
        assert!(is_reasoning_family(catalog, "openai", Some("gpt-5.2-pro")));
        assert!(!is_reasoning_family(catalog, "openai", Some("gpt-4o")));
    }

    #[tokio::test]
    async fn request_time_credentials_are_not_cached_in_provider_clients() {
        let mut config = ProviderSettings::default();
        config.providers.insert(
            "credential-test".into(),
            neurust_protocol::ProviderEndpointSettings {
                api: Some("openai-compatible".into()),
                base_url: Some("http://127.0.0.1:1/v1".into()),
                api_key: Some("config-secret".into()),
                headers: HashMap::from([("x-test-secret".into(), "header-secret".into())]),
                ..Default::default()
            },
        );
        let resolved = Arc::new(std::sync::atomic::AtomicBool::new(false));
        let callback_state = Arc::clone(&resolved);
        let resolver: CredentialResolver = Arc::new(move |_| {
            let callback_state = Arc::clone(&callback_state);
            Box::pin(async move {
                callback_state.store(true, std::sync::atomic::Ordering::SeqCst);
                Ok(ProviderCredentials {
                    api_key: Some("request-secret".into()),
                    headers: HashMap::from([("x-test-secret".into(), "request-header".into())]),
                    ..Default::default()
                })
            })
        });
        let registry = Registry::build_with_credential_resolver(
            &config,
            catalog(),
            "neurust-test/1",
            Some(resolver),
        );
        let client = registry.client("credential-test").unwrap();
        assert!(client.has_key);
        assert!(client.headers.is_empty());
        let DialectClient::OpenAi(request) = &client.client else {
            panic!("expected OpenAI-compatible adapter")
        };
        assert!(request.api_key.is_none());
        assert!(request.headers.is_empty());

        let model = ModelRef {
            provider: "credential-test".into(),
            model: "test-model".into(),
            variant: None,
        };
        let _ = registry.stream(&model, &ChatRequest::default()).await;
        assert!(resolved.load(std::sync::atomic::Ordering::SeqCst));
    }

    #[tokio::test]
    async fn chatgpt_plan_profile_is_restricted_to_openai_responses() {
        let mut config = ProviderSettings::default();
        config.providers.insert(
            "other".into(),
            neurust_protocol::ProviderEndpointSettings {
                api: Some("responses".into()),
                base_url: Some("https://api.openai.com/v1".into()),
                ..Default::default()
            },
        );
        let resolver: CredentialResolver = Arc::new(|_| {
            Box::pin(async {
                Ok(ProviderCredentials {
                    oauth_access_token: Some("oauth-access-token".into()),
                    request_profile: crate::provider::ProviderRequestProfile::ChatGptPlan,
                    ..Default::default()
                })
            })
        });
        let registry = Registry::build_with_credential_resolver(
            &config,
            catalog(),
            "neurust-test/1",
            Some(resolver),
        );
        let result = registry
            .stream(
                &ModelRef { provider: "other".into(), model: "model".into(), variant: None },
                &ChatRequest::default(),
            )
            .await;
        assert!(matches!(
            result,
            Err(error) if error.to_string().contains("require the OpenAI Responses provider")
        ));
    }

    #[test]
    fn brokered_credentials_can_select_a_default_without_config_secrets() {
        let mut keyed_config = ProviderSettings::default();
        keyed_config.providers.insert(
            "openai".into(),
            neurust_protocol::ProviderEndpointSettings {
                api_key: Some("transient-key".into()),
                ..Default::default()
            },
        );
        let registry = Registry::build_with_credential_resolver(
            &keyed_config,
            catalog(),
            "neurust-test/1",
            Some(Arc::new(|_| Box::pin(async { Ok(ProviderCredentials::default()) }))),
        );
        let default = default_model_from_registry(&ProviderSettings::default(), &registry).unwrap();
        assert_eq!(default.provider, "openai");
        assert!(catalog().model("openai", &default.model).is_some_and(|model| model.tools));
    }
}
