use futures_util::future::BoxFuture;
use neurust::{AgentBuilder, ModelRef};
use neurust_protocol::{
    Catalog, ChatRequest, FinishReason, ProviderBackend, ProviderError, ProviderSettings,
    ProviderStream, StreamEvent,
};
use std::sync::Arc;

struct LocalBackend;

impl ProviderBackend for LocalBackend {
    fn catalog(&self) -> &Catalog {
        Catalog::bundled()
    }

    fn default_model(&self, _settings: &ProviderSettings) -> Option<ModelRef> {
        ModelRef::parse("local/demo")
    }

    fn stream<'a>(
        &'a self,
        _model: &'a ModelRef,
        _request: &'a ChatRequest,
    ) -> BoxFuture<'a, Result<ProviderStream, ProviderError>> {
        Box::pin(async {
            Ok(Box::pin(futures_util::stream::iter([
                Ok(StreamEvent::TextDelta("This agent uses a host-provided local backend.".into())),
                Ok(StreamEvent::StepFinish {
                    usage: None,
                    finish: Some(FinishReason::Stop),
                }),
            ])) as ProviderStream)
        })
    }
}

#[tokio::main]
async fn main() -> Result<(), Box<dyn std::error::Error>> {
    let model = ModelRef::parse("local/demo").ok_or("invalid model reference")?;
    let agent = AgentBuilder::new(Arc::new(LocalBackend), model).build();
    println!("{}", agent.run("Say what provider you use.").await?);
    Ok(())
}
