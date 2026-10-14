//! Background commands, end to end.
//!
//! The unit tests in `shell.rs` prove the process handling. This proves the
//! thing a model actually needs: that it can start a long job, carry on, and be
//! told the outcome — and that the outcome is *durable*, arriving in the inbox
//! rather than evaporating when the turn ends.

use std::sync::Arc;
use std::time::Duration;

use picogent_core::bus::Bus;
use picogent_core::permission::{Mode, Permissions};
use picogent_core::provider::registry::Registry;
use picogent_core::session::{CreateOptions, PromptInput, SessionManager};
use picogent_core::tool::{ToolContext, ToolOutput, ToolRegistry};
use picogent_core::{Catalog, Config};
use picogent_store::Store;
use serde_json::{Value, json};

struct Harness {
    manager: SessionManager,
    /// Kept alive so the working directory outlasts the commands run in it.
    _dir: tempfile::TempDir,
    bus: Bus,
    shell: Arc<picogent_core::shell::Shell>,
    /// Where commands actually run.
    cwd: std::path::PathBuf,
    /// A real session, so a completion notice has somewhere to land.
    ///
    /// Driving the tool under a made-up `ses_1` while interrupting a created
    /// session is a mismatch that makes every "did it reach the session" test
    /// fail for the wrong reason: the notice was addressed to a session that
    /// does not exist.
    session: String,
}

async fn harness() -> Harness {
    // A real directory: the tool spawns with this as its cwd, and `/w` does not
    // exist on Windows, so the first version failed there and passed on unix.
    let dir = tempfile::tempdir().expect("tempdir");
    let cwd = dir.path().to_path_buf();
    let config = Arc::new(Config::default());
    let store = Arc::new(Store::memory().expect("store"));
    let bus = Bus::with_store(1024, Arc::clone(&store));
    let permissions = Arc::new(Permissions::new(
        &config,
        "prj_s",
        &cwd.to_string_lossy(),
        Mode::AutoAccept,
        bus.clone(),
        Arc::clone(&store),
    ));
    let manager = SessionManager::new(
        Arc::clone(&config),
        Arc::clone(&store),
        bus.clone(),
        Arc::new(Registry::build(&config, &Catalog::bundled())),
        Arc::new(ToolRegistry::builtin()),
        permissions,
        cwd.clone(),
        cwd.clone(),
    );
    let shell = Arc::clone(&manager.shell);
    // Creating the session starts its actor, which is what registers the
    // completion notifier. A notifier that was never registered is indistinguishable
    // from one that dropped the notice on the floor.
    let session =
        manager.create(CreateOptions::default()).await.expect("a session should be creatable").id;
    Harness { manager, bus, shell, _dir: dir, cwd, session }
}

/// Drives the shell tool directly, which is how a turn reaches it.
async fn call(harness: &Harness, input: Value) -> Result<ToolOutput, String> {
    let context = ToolContext {
        session_id: harness.session.clone(),
        message_id: "msg_1".to_string(),
        call_id: "call_1".to_string(),
        agent: picogent_core::agent::Agent::fallback(),
        cwd: harness.cwd.clone(),
        workspace_root: harness.cwd.clone(),
        bus: harness.bus.clone(),
        permissions: None,
        subagent: None,
        interaction: None,
        interrupt: None,
        shell: Some(Arc::clone(&harness.shell)),
    };
    let tool = harness.manager.tools.get("shell").ok_or("no shell tool")?;
    tool.execute(&context, input).await.map_err(|err| err.to_string())
}

async fn settle(harness: &Harness, id: &str) -> picogent_core::shell::Job {
    for _ in 0..400 {
        let job = harness.shell.get(id).await.expect("the job should be known");
        if !job.running() {
            return job;
        }
        tokio::time::sleep(Duration::from_millis(25)).await;
    }
    panic!("job {id} never finished");
}

/// The text of any inbox item whose body mentions `needle`.
///
/// The payload is a serialised `PromptInput`, so the body is pulled back out
/// rather than pattern-matched against the encoded JSON — matching the encoded
/// form would break the day the serialisation changes, and pass for the wrong
/// reason until it did.
fn inbox_text(harness: &Harness, session: &str, needle: &str) -> Vec<String> {
    harness
        .manager
        .inbox(session)
        .expect("the inbox should read")
        .into_iter()
        .filter_map(|item| serde_json::from_str::<PromptInput>(&item.payload).ok())
        .filter(|input| input.text.contains(needle))
        .map(|input| input.text)
        .collect()
}

/// Waits for `count` inbox items matching `needle`.
async fn await_inbox(harness: &Harness, session: &str, needle: &str, count: usize) -> Vec<String> {
    for _ in 0..200 {
        let found = inbox_text(harness, session, needle);
        if found.len() >= count {
            return found;
        }
        tokio::time::sleep(Duration::from_millis(25)).await;
    }
    inbox_text(harness, session, needle)
}

// ---------------------------------------------------------------------------
// Starting one
// ---------------------------------------------------------------------------

/// The call must return while the work is still going, and say so.
///
/// A model that reads "started successfully" as "finished" will go and build on
/// a result that does not exist yet. The text has to say the job has NOT
/// finished and how to read it later.
#[tokio::test]
async fn a_background_call_returns_before_the_work_finishes() {
    let harness = harness().await;
    let output = call(
        &harness,
        json!({ "command": if cfg!(windows) { "Start-Sleep -Seconds 2; echo finished" } else { "sleep 2; echo finished" }, "background": true }),
    )
    .await
    .expect("the background call should succeed");

    assert!(
        output.text.contains("NOT finished"),
        "the result implies it finished:\n{}",
        output.text
    );
    assert!(output.text.contains("background"), "{}", output.text);
    let id = output.metadata["shellId"].as_str().expect("no id in the result").to_string();
    assert!(
        output.metadata["running"].as_bool().unwrap_or(false),
        "the metadata does not say it is running"
    );
    assert!(
        harness.shell.get(&id).await.expect("job").running(),
        "the job finished before the call returned"
    );
}

/// Reading a job's output has to work while it is still running, and has to say
/// so rather than reporting an empty result as though that were the answer.
#[tokio::test]
async fn a_running_job_reads_as_running() {
    let harness = harness().await;
    let output = call(
        &harness,
        json!({ "command": if cfg!(windows) { "Start-Sleep -Seconds 2; echo later" } else { "sleep 2; echo later" }, "background": true }),
    )
    .await
    .expect("start");
    let id = output.metadata["shellId"].as_str().expect("id").to_string();

    let read = call(&harness, json!({ "id": id })).await.expect("read");
    assert!(read.text.contains("still running"), "{}", read.text);
    assert!(read.text.contains("cursor"), "the cursor is not offered:\n{}", read.text);
    assert_eq!(read.metadata["running"], json!(true));

    settle(&harness, &id).await;
    let after = call(&harness, json!({ "id": id, "cursor": 0 })).await.expect("read again");
    assert!(
        after.text.contains("later"),
        "output written after the first read was lost:\n{}",
        after.text
    );
    assert_eq!(after.metadata["running"], json!(false));
}

/// A failure has to be reported as a failure. A background job that hides its
/// exit code is worse than no background job.
#[tokio::test]
async fn a_failing_background_job_says_so() {
    let harness = harness().await;
    let output =
        call(&harness, json!({ "command": "exit 4", "background": true })).await.expect("start");
    let id = output.metadata["shellId"].as_str().expect("id").to_string();

    let job = settle(&harness, &id).await;
    assert_eq!(job.outcome, picogent_core::shell::Outcome::Exited(4));
    let read = call(&harness, json!({ "id": id })).await.expect("read");
    assert!(read.text.contains("exit code 4"), "{}", read.text);
}

/// A read needs a cursor, and the cursor has to keep its place.
#[tokio::test]
async fn reading_by_cursor_keeps_its_place() {
    let harness = harness().await;
    let chain = if cfg!(windows) {
        "echo one; echo two; echo three"
    } else {
        "echo one && echo two && echo three"
    };
    let output =
        call(&harness, json!({ "command": chain, "background": true })).await.expect("start");
    let id = output.metadata["shellId"].as_str().expect("id").to_string();
    settle(&harness, &id).await;

    let first = call(&harness, json!({ "id": id, "limit": 8 })).await.expect("first");
    let cursor = first.metadata["cursor"].as_u64().expect("cursor");
    let second =
        call(&harness, json!({ "id": id, "cursor": cursor, "limit": 4096 })).await.expect("second");

    for word in ["one", "two", "three"] {
        assert!(
            format!("{}{}", first.text, second.text).contains(word),
            "{word} was lost across the reads"
        );
    }
}

/// An unknown id must say so, rather than returning empty output that reads
/// like "the command produced nothing".
#[tokio::test]
async fn reading_an_unknown_job_is_an_error() {
    let harness = harness().await;
    let err = call(&harness, json!({ "id": "sh_nope" })).await.unwrap_err();
    assert!(err.contains("no background job"), "{err}");
}

/// Neither id nor command is a usage error the model can act on.
#[tokio::test]
async fn neither_a_command_nor_an_id_is_refused() {
    let harness = harness().await;
    let err = call(&harness, json!({})).await.unwrap_err();
    assert!(err.contains("give an `id`"), "{err}");
    assert!(err.contains("background: true"), "the error does not say where ids come from: {err}");
}

// ---------------------------------------------------------------------------
// Finishing one
// ---------------------------------------------------------------------------

/// The completion notice is the whole point.
///
/// It has to say the work ended, say whether it worked, and say how to read
/// more — and it has to arrive through the inbox, because the turn that started
/// the work has almost certainly ended by now and a notice that only lived in
/// the process would be a result nobody is told about.
#[tokio::test]
async fn finishing_is_announced_and_lands_in_the_inbox() {
    let harness = harness().await;

    let output = call(&harness, json!({ "command": "echo built", "background": true }))
        .await
        .expect("start");
    let id = output.metadata["shellId"].as_str().expect("id").to_string();
    settle(&harness, &id).await;

    // The notice has to be waiting in the inbox, not floating in memory.
    let notices = await_inbox(&harness, &harness.session, "background command", 1).await;
    assert_eq!(notices.len(), 1, "no completion notice reached the inbox: {notices:#?}");
    let admitted = &notices[0];
    assert!(admitted.contains("echo built"), "the notice does not say what finished:\n{admitted}");
    assert!(admitted.contains(&id), "the notice does not say how to read more:\n{admitted}");
}

/// Two jobs finishing at once must produce two notices, not one overwriting the
/// other. A build and its test suite run together is the ordinary case.
#[tokio::test]
async fn two_finishing_jobs_produce_two_notices() {
    let harness = harness().await;

    let first = call(&harness, json!({ "command": "echo alpha-done", "background": true }))
        .await
        .expect("a");
    let second = call(&harness, json!({ "command": "echo bravo-done", "background": true }))
        .await
        .expect("b");
    settle(&harness, first.metadata["shellId"].as_str().expect("id")).await;
    settle(&harness, second.metadata["shellId"].as_str().expect("id")).await;

    let notices = await_inbox(&harness, &harness.session, "background command", 2).await;
    assert_eq!(notices.len(), 2, "expected a notice for each job, saw {notices:#?}");
}

// ---------------------------------------------------------------------------
// Stopping one
// ---------------------------------------------------------------------------

/// Interrupting a turn has to reach the processes it started.
///
/// Otherwise `/interrupt` reports that it stopped the turn while the build
/// carries on — which is the specific lie this wiring exists to prevent.
#[tokio::test]
async fn interrupting_stops_the_session_s_background_jobs() {
    let harness = harness().await;

    let output = call(&harness, json!({ "command": if cfg!(windows) { "Start-Sleep -Seconds 30" } else { "sleep 30" }, "background": true }))
        .await
        .expect("start");
    let id = output.metadata["shellId"].as_str().expect("id").to_string();

    harness.manager.interrupt(&harness.session).await.expect("interrupt");
    let job = settle(&harness, &id).await;
    assert_eq!(job.outcome, picogent_core::shell::Outcome::Killed, "{}", job.describe());
}

/// One session's jobs are not another's.
#[tokio::test]
async fn one_session_cannot_read_another_sessions_job_list() {
    let harness = harness().await;
    let mine =
        call(&harness, json!({ "command": "echo mine", "background": true })).await.expect("start");
    let id = mine.metadata["shellId"].as_str().expect("id").to_string();
    settle(&harness, &id).await;

    let jobs = harness.shell.list(Some("ses_other")).await;
    assert!(jobs.is_empty(), "another session's jobs were listed: {jobs:#?}");
    assert_eq!(harness.shell.list(Some(&harness.session)).await.len(), 1);
}
