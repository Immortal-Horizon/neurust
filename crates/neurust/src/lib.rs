//! Convenience facade combining the provider-neutral engine with the default
//! HTTP provider implementations. Hosts that want their own transports can
//! depend on `neurust-core` directly and implement `ProviderBackend`.

pub use neurust_core::*;

pub mod registry {
    pub use neurust_core::registry::*;
    pub use neurust_providers::registry::*;
}

pub mod provider {
    pub use neurust_core::provider::*;
    pub use neurust_providers::provider::{
        build_request, error_body, error_from_status, parse_retry_after, sse_events,
    };

    pub mod anthropic {
        pub use neurust_providers::provider::anthropic::*;
    }
    pub mod compat {
        pub use neurust_providers::provider::compat::*;
    }
    pub mod gemini {
        pub use neurust_providers::provider::gemini::*;
    }
    pub mod openai {
        pub use neurust_providers::provider::openai::*;
    }
    pub mod registry {
        pub use neurust_providers::provider::registry::*;
    }
    pub mod responses {
        pub use neurust_providers::provider::responses::*;
    }
}
