//! Small text-in/text-out client for applications that do not need sessions.

use futures_util::StreamExt;
use neurust_protocol::{
    ModelRef,
    provider::{
        ChatRequest, ProviderBackend, ProviderError, ProviderStream, Result, Role, StreamEvent,
        ToolChoice, WireMessage,
    },
};
use std::sync::Arc;

/// A one-shot completion client over any provider backend.
///
/// This API does not construct a session manager, workspace, tool registry, or
/// persistence layer. Use `neurust-core::session::SessionManager` when those
/// agent capabilities are needed.
pub struct CompletionClient {
    backend: Arc<dyn ProviderBackend>,
    model: ModelRef,
    max_tokens: u32,
}

impl CompletionClient {
    #[must_use]
    pub fn new(backend: Arc<dyn ProviderBackend>, model: ModelRef) -> Self {
        Self { backend, model, max_tokens: 4096 }
    }

    #[must_use]
    pub fn with_max_tokens(mut self, max_tokens: u32) -> Self {
        self.max_tokens = max_tokens.max(1);
        self
    }

    /// Sends one prompt and returns its text response.
    ///
    /// # Errors
    ///
    /// Returns provider errors directly. A provider response that requests a
    /// tool call is rejected because this client has no tool execution loop.
    pub async fn complete(&self, prompt: impl Into<String>) -> Result<String> {
        let request = ChatRequest {
            model: self.model.model.clone(),
            messages: vec![WireMessage {
                role: Role::User,
                content: vec![neurust_protocol::provider::WireContent::Text(prompt.into())],
                cache_last: false,
            }],
            max_tokens: self.max_tokens,
            tool_choice: ToolChoice::None,
            stream: true,
            ..ChatRequest::default()
        };
        collect_text(self.backend.stream(&self.model, &request).await?).await
    }
}

async fn collect_text(mut stream: ProviderStream) -> Result<String> {
    let mut text = String::new();
    let mut saw_finish = false;
    while let Some(event) = stream.next().await {
        match event? {
            StreamEvent::TextDelta(delta) => text.push_str(&delta),
            StreamEvent::ToolCallStart { .. }
            | StreamEvent::ToolCallDelta { .. }
            | StreamEvent::ToolCallEnd { .. } => {
                return Err(ProviderError::new(
                    "completion",
                    "the completion client does not execute tool calls",
                ));
            }
            StreamEvent::StepStart | StreamEvent::ReasoningDelta(_) => {}
            StreamEvent::StepFinish { finish, .. } => match finish {
                Some(neurust_protocol::FinishReason::Stop) => saw_finish = true,
                Some(neurust_protocol::FinishReason::ToolCalls) => {
                    return Err(ProviderError::new(
                        "completion",
                        "the completion client does not execute tool calls",
                    ));
                }
                Some(neurust_protocol::FinishReason::Length) => {
                    return Err(ProviderError::new(
                        "completion",
                        "provider response was truncated",
                    ));
                }
                Some(neurust_protocol::FinishReason::ContentFilter) => {
                    return Err(ProviderError::new("completion", "provider filtered the response"));
                }
                Some(neurust_protocol::FinishReason::Error) => {
                    return Err(ProviderError::new(
                        "completion",
                        "provider reported a failed response",
                    ));
                }
                Some(neurust_protocol::FinishReason::Other) | None => {
                    return Err(ProviderError::new(
                        "completion",
                        "provider returned no usable terminal finish reason",
                    ));
                }
            },
        }
    }
    if !saw_finish {
        return Err(ProviderError::new(
            "completion",
            "provider stream ended without a terminal finish reason",
        ));
    }
    Ok(text)
}

#[cfg(test)]
mod tests {
    use super::*;
    use neurust_protocol::{Catalog, ProviderSettings, provider::Usage};

    struct FixedBackend;

    impl ProviderBackend for FixedBackend {
        fn catalog(&self) -> &Catalog {
            Catalog::bundled()
        }

        fn default_model(&self, _settings: &ProviderSettings) -> Option<ModelRef> {
            None
        }

        fn stream<'a>(
            &'a self,
            model: &'a ModelRef,
            request: &'a ChatRequest,
        ) -> futures_util::future::BoxFuture<'a, Result<ProviderStream>> {
            Box::pin(async move {
                assert_eq!(request.messages.len(), 1);
                assert_eq!(request.model, "vendor/model");
                assert_eq!(model.provider, "gateway");
                assert_eq!(request.max_tokens, 17);
                let events = futures_util::stream::iter([
                    Ok(StreamEvent::TextDelta("hello ".into())),
                    Ok(StreamEvent::TextDelta("there".into())),
                    Ok(StreamEvent::StepFinish {
                        usage: Some(Usage::default()),
                        finish: Some(neurust_protocol::FinishReason::Stop),
                    }),
                ]);
                Ok(Box::pin(events) as ProviderStream)
            })
        }
    }

    #[tokio::test]
    async fn one_shot_client_collects_text_without_session_infrastructure() {
        let model = ModelRef::parse("gateway/vendor/model#high").unwrap();
        let client = CompletionClient::new(Arc::new(FixedBackend), model).with_max_tokens(17);
        assert_eq!(client.complete("hi").await.unwrap(), "hello there");
    }

    #[tokio::test]
    async fn one_shot_client_rejects_incomplete_and_truncated_responses() {
        for events in [
            vec![Ok(StreamEvent::TextDelta("partial".into()))],
            vec![
                Ok(StreamEvent::TextDelta("partial".into())),
                Ok(StreamEvent::StepFinish {
                    usage: None,
                    finish: Some(neurust_protocol::FinishReason::Length),
                }),
            ],
        ] {
            let error =
                collect_text(Box::pin(futures_util::stream::iter(events))).await.unwrap_err();
            assert!(
                error.to_string().contains("terminal") || error.to_string().contains("truncated")
            );
        }
    }
}
