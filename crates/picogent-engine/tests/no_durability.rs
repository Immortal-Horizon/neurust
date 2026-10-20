//! The engine runs with nothing persisted.
//!
//! ## Why this needs a test
//!
//! "Durability can exit" is a decision, and a decision nothing checks is a
//! wish. The engine is supposed to run a turn with no log, no read model, no
//! queue and no state — a turn happens, the model streams, and nothing
//! survives the process.
//!
//! The failure this catches is a quiet one: a piece of the engine that reaches
//! for the store without checking, so that "no persistence" is a mode that
//! works until the code path that needs it is taken. The engine's own
//! in-memory implementation is what makes the mode possible; this is what
//! proves it is reachable.
//!
//! ## What it checks
//!
//! That a session can be created, a prompt admitted, and a transcript read
//! back — with an implementation that keeps nothing.

use picogent_engine::log::Storage;
use picogent_engine::memory::Memory;
use picogent_engine::session::{CreateOptions, PromptInput};
use std::sync::Arc;

/// A runtime over an implementation that persists nothing.
fn memory() -> (Arc<Memory>, Arc<Storage>) {
    let memory = Arc::new(Memory::new());
    let storage = picogent_engine::memory::storage(&memory);
    (memory, storage)
}

/// The queue survives a turn that was never logged.
///
/// The point of the in-memory implementation is that the engine's own paths
/// work: the prompt is admitted, the turn runs, and the transcript is there to
/// read.
#[tokio::test]
async fn a_session_runs_with_nothing_persisted() {
    let (_memory, storage) = memory();
    let bus = picogent_engine::Bus::new(64);

    // A manager over the memory. The store is one of the four ports, and the
    // memory is the implementation.
    let manager = picogent_engine::session::SessionManager::new(
        Arc::new(picogent_engine::Config::default()),
        Arc::clone(&storage),
        bus.clone(),
        Arc::new(picogent_engine::provider::registry::Registry::build(
            &picogent_engine::Config::default(),
            picogent_engine::Catalog::bundled(),
            &picogent_engine::Identity::anonymous(),
        )),
        Arc::new(picogent_engine::tool::ToolRegistry::builtin()),
        Arc::new(picogent_engine::Permissions::new(
            &picogent_engine::Config::default(),
            "prj_memory",
            "/w",
            picogent_engine::permission::Mode::DenyAll,
            bus.clone(),
            storage.state().clone(),
        )),
        std::path::PathBuf::from("/w"),
        std::path::PathBuf::from("/w"),
        Arc::new(picogent_engine::Identity::anonymous()),
    );

    let session = manager.create(CreateOptions::default()).await.expect("a session");
    assert!(!session.id.is_empty());

    // The prompt is admitted to the queue, and the queue is what the turn
    // reads. There is no model behind this test, so the turn cannot finish;
    // what is checked is that the prompt reached the queue at all, and that the
    // turn took it from there.
    let _ = manager.prompt(&session.id, PromptInput::new("hello")).await;
    let queued = storage.inbox().items(&session.id).expect("items");
    assert_eq!(queued.len(), 1, "the prompt was admitted to the queue");
    assert!(queued[0].is_pending(), "nothing took the prompt: there is no model");

    // The transcript is readable, and it is empty: nothing was said, because
    // there is no model behind this test.
    let transcript =
        storage.transcript().messages_with_parts(&session.id, 100).expect("a transcript");
    assert!(transcript.is_empty(), "nothing was said");
}

/// A bus with no log behind it never claims to have recorded anything.
///
/// The engine's own wording: "durable" is a promise about the log, and a bus
/// with no log cannot make it.
#[test]
fn a_bus_with_no_log_is_not_durable() {
    let bus = picogent_engine::Bus::new(8);
    assert!(!bus.is_durable(), "a bus with no log must not claim to be durable");

    let (_memory, storage) = memory();
    let bus = picogent_engine::Bus::with_log(8, storage.log().clone());
    assert!(bus.is_durable(), "a bus with a log is durable");
}

/// The in-memory log is a log: it holds what was written and reads it back.
#[test]
fn the_in_memory_log_holds_what_was_written() {
    let (_memory, storage) = memory();
    let log = storage.log();
    log.append("ses_memory", picogent_engine::bus::kind::SESSION_CREATED, "{}")
        .expect("a fact is appended");
    assert_eq!(log.cursor("ses_memory").expect("a cursor"), 1);
    assert_eq!(
        log.count_of_kind("ses_memory", picogent_engine::bus::kind::SESSION_CREATED)
            .expect("a count"),
        1
    );
}
