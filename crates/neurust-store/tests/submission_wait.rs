use neurust_core::{
    Config,
    bus::Bus,
    catalog::Catalog,
    identity::Identity,
    log::{Delivery, Storage},
    permission::{Mode, Permissions},
    provider::{ChatRequest, ProviderBackend, ProviderStream},
    session::{CreateOptions, SessionManager},
    tool::ToolRegistry,
};
use std::sync::Arc;

struct OfflineProvider {
    catalog: Catalog,
}

impl ProviderBackend for OfflineProvider {
    fn catalog(&self) -> &Catalog {
        &self.catalog
    }

    fn default_model(
        &self,
        _settings: &neurust_core::provider::ProviderSettings,
    ) -> Option<neurust_core::ModelRef> {
        None
    }

    fn stream<'a>(
        &'a self,
        _model: &'a neurust_core::ModelRef,
        _request: &'a ChatRequest,
    ) -> futures_util::future::BoxFuture<'a, neurust_core::provider::Result<ProviderStream>> {
        Box::pin(async {
            Err(neurust_core::provider::ProviderError::new(
                "test",
                "the provider is not called by this inbox lifecycle test",
            ))
        })
    }
}

fn provider() -> Arc<dyn ProviderBackend> {
    Arc::new(OfflineProvider { catalog: Catalog::bundled().clone() })
}

async fn released_submission_follows_current_execution(storage: Arc<Storage>) {
    let config = Arc::new(Config::default());
    let bus = Bus::with_log(16, Arc::clone(storage.log()));
    let permissions = Arc::new(Permissions::new(
        &config,
        "project",
        "",
        Mode::DenyAll,
        bus.clone(),
        storage.permissions().clone(),
    ));
    let manager = Arc::new(SessionManager::new_without_workspace(
        config,
        Arc::clone(&storage),
        bus.clone(),
        provider(),
        Arc::new(ToolRegistry::new(Vec::new())),
        permissions,
        Arc::new(Identity::anonymous()),
    ));
    let session = manager.create(CreateOptions::default()).await.unwrap();
    let submission_id = "submission_redelivered";
    storage
        .inbox()
        .admit(
            submission_id,
            &session.id,
            "prompt",
            r#"{"text":"only consume after redelivery"}"#,
            None,
            Delivery::Queue,
            1,
        )
        .unwrap();
    let admission_failure_sequence = bus.persistence_failure_sequence();

    let first = bus
        .publish_checked(
            neurust_core::bus::kind::SESSION_EXECUTION_STARTED,
            &session.id,
            serde_json::json!({}),
        )
        .unwrap();
    assert!(storage.inbox().deliver_for_execution(submission_id, &session.id, first, 2).unwrap());
    bus.publish(
        neurust_core::bus::kind::SESSION_INBOX_DELIVERED,
        Some(&session.id),
        serde_json::json!({"inbox_id": submission_id, "execution_id": first}),
    );
    let waiting_manager = Arc::clone(&manager);
    let waiting_session = session.id.clone();
    let mut waiter = tokio::spawn(async move {
        waiting_manager
            .wait_for_submission(&waiting_session, submission_id, admission_failure_sequence, None)
            .await
    });
    tokio::task::yield_now().await;

    assert!(storage.inbox().release_for_execution(submission_id, &session.id, first).unwrap());
    bus.publish_checked(
        neurust_core::bus::kind::SESSION_EXECUTION_FAILED,
        &session.id,
        serde_json::json!({
            "execution_id": first,
            "outcome": "failed",
            "error": "failed before prompt consumption",
        }),
    )
    .unwrap();

    let unrelated = bus
        .publish_checked(
            neurust_core::bus::kind::SESSION_EXECUTION_STARTED,
            &session.id,
            serde_json::json!({}),
        )
        .unwrap();
    bus.publish_checked(
        neurust_core::bus::kind::SESSION_EXECUTION_SUCCEEDED,
        &session.id,
        serde_json::json!({"execution_id": unrelated, "outcome": "succeeded"}),
    )
    .unwrap();
    assert!(
        tokio::time::timeout(std::time::Duration::from_millis(20), &mut waiter).await.is_err(),
        "a released or unrelated execution must not satisfy the submission"
    );

    let replacement = bus
        .publish_checked(
            neurust_core::bus::kind::SESSION_EXECUTION_STARTED,
            &session.id,
            serde_json::json!({}),
        )
        .unwrap();
    assert!(
        storage.inbox().deliver_for_execution(submission_id, &session.id, replacement, 3).unwrap()
    );
    assert!(
        !storage.inbox().deliver_for_execution(submission_id, &session.id, replacement, 4).unwrap()
    );
    bus.publish(
        neurust_core::bus::kind::SESSION_INBOX_DELIVERED,
        Some(&session.id),
        serde_json::json!({"inbox_id": submission_id, "execution_id": replacement}),
    );
    bus.publish_checked(
        neurust_core::bus::kind::SESSION_EXECUTION_SUCCEEDED,
        &session.id,
        serde_json::json!({"execution_id": replacement, "outcome": "succeeded"}),
    )
    .unwrap();

    assert_eq!(
        tokio::time::timeout(std::time::Duration::from_secs(1), &mut waiter)
            .await
            .unwrap()
            .unwrap()
            .unwrap(),
        Some(neurust_core::session::ExecutionOutcome::Succeeded)
    );
    assert_eq!(
        manager.submission_execution_id(&session.id, submission_id).unwrap(),
        Some(replacement)
    );
    let delivery_events = storage
        .log()
        .read_after(&session.id, 0, 100)
        .unwrap()
        .events
        .into_iter()
        .filter(|event| event.kind == neurust_core::bus::kind::SESSION_INBOX_DELIVERED)
        .filter(|event| {
            serde_json::from_str::<serde_json::Value>(&event.payload)
                .ok()
                .and_then(|payload| {
                    payload.get("inbox_id").and_then(serde_json::Value::as_str).map(str::to_owned)
                })
                .as_deref()
                == Some(submission_id)
        })
        .count();
    assert_eq!(delivery_events, 2, "the one submission has only its two fenced deliveries");
    manager.shutdown().await;
}

#[tokio::test]
async fn released_submission_wait_tracks_memory_and_sqlite_redelivery() {
    let memory = Arc::new(neurust_core::memory::Memory::new());
    released_submission_follows_current_execution(neurust_core::memory::storage(&memory)).await;

    let sqlite = Arc::new(neurust_store::Store::memory().unwrap());
    released_submission_follows_current_execution(neurust_store::ports::storage(&sqlite)).await;
}
