use futures_util::future::BoxFuture;
use neurust_protocol::{Catalog, ChatRequest, ModelRef, ProviderBackend, ProviderError, ProviderSettings, ProviderStream};

struct LocalBackend { catalog: Catalog }

impl ProviderBackend for LocalBackend {
    fn catalog(&self) -> &Catalog { &self.catalog }

    fn default_model(&self, _settings: &ProviderSettings) -> Option<ModelRef> {
        Some(ModelRef { provider: "local".into(), model: "demo".into(), variant: None })
    }

    fn stream<'a>(&'a self, _model: &'a ModelRef, _request: &'a ChatRequest) -> BoxFuture<'a, Result<ProviderStream, ProviderError>> {
        Box::pin(async { Ok(Box::pin(futures_util::stream::empty()) as ProviderStream) })
    }
}

fn main() {
    let backend = LocalBackend {
        catalog: Catalog { generated: String::new(), providers: Vec::new() },
    };
    assert_eq!(backend.default_model(&ProviderSettings::default()).unwrap().model, "demo");
}
