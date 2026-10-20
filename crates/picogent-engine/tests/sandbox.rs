//! The `sandbox` tool against whatever the machine actually has.
//!
//! These tests do not mock the runtime. A sandbox whose containment is only
//! asserted against a hand-written argv list has been checked in the one place
//! that matters least. Where a runtime is present they verify the *behaviour* —
//! no network, no writable workspace — because those are the properties the
//! name is promising.
//!
//! Where no runtime is present the tool must refuse, and that refusal is itself
//! the test: unconfined execution wearing the name of a sandbox is the failure
//! mode this tool exists to avoid.

use picogent_engine::config::SandboxConfig;
use picogent_engine::tool::{Tool, ToolContext, sandbox::Limits, sandbox::SandboxTool};
use serde_json::json;
use std::path::{Path, PathBuf};

fn context(dir: &Path) -> ToolContext {
    ToolContext {
        identity: std::sync::Arc::new(picogent_engine::identity::Identity::anonymous()),
        subagent: None,
        interaction: None,
        interrupt: None,
        shell: None,
        session_id: "ses_1".into(),
        message_id: "msg_1".into(),
        call_id: "call_1".into(),
        agent: picogent_engine::agent::Agent::fallback(),
        cwd: dir.to_path_buf(),
        workspace_root: dir.to_path_buf(),
        bus: picogent_engine::Bus::new(8),
        permissions: None,
    }
}

fn tool() -> SandboxTool {
    SandboxTool::new(SandboxConfig::default())
}

/// The container runtime on this machine, if any.
fn runtime_on_path() -> Option<&'static str> {
    ["docker", "podman"].into_iter().find(|name| {
        std::env::var_os("PATH")
            .is_some_and(|path| std::env::split_paths(&path).any(|dir| dir.join(name).is_file()))
    })
}

/// Runs `code`, returning the tool's text or the message it refused with.
async fn run(dir: &Path, code: &str) -> std::result::Result<String, String> {
    match tool().execute(&context(dir), json!({"code": code, "timeout": 45_000})).await {
        Ok(output) => Ok(output.text),
        Err(err) => Err(err.to_string()),
    }
}

/// The defining property, checked against a real runtime.
///
/// Three things must hold, and each would be silently false for a local
/// `sh -c`: the code runs, it cannot reach the network, and it cannot write to
/// the workspace.
#[tokio::test]
async fn a_real_sandbox_run_is_contained() {
    let Some(runtime) = runtime_on_path() else {
        eprintln!("skipping: no container runtime on PATH");
        return;
    };
    let dir = tempfile::tempdir().unwrap();
    std::fs::write(dir.path().join("host.txt"), "original").unwrap();

    match run(dir.path(), "echo sandbox-ran").await {
        Err(err) => {
            // A runtime that is installed but not running is a real state, and
            // the tool has to distinguish it from a failure of the code.
            assert!(
                err.contains("not running") || err.contains("could not"),
                "the refusal must say what is wrong, not just fail: {err}"
            );
            assert!(
                err.contains("will not run code on the host"),
                "a refusal must never imply the code ran locally: {err}"
            );
            eprintln!("skipping containment checks: {runtime} is {err}");
        }
        Ok(text) => {
            assert!(text.contains("sandbox-ran"), "{text}");

            // The workspace mount is read-only by default.
            let write = run(dir.path(), "echo tampered > /workspace/host.txt").await;
            assert!(
                write.is_err() || write.as_ref().unwrap().contains("exit code"),
                "writing to the workspace should not succeed: {write:?}"
            );
            assert_eq!(
                std::fs::read_to_string(dir.path().join("host.txt")).unwrap(),
                "original",
                "the host workspace was modified by sandboxed code"
            );

            // No network unless asked for.
            let net =
                match run(dir.path(), "wget -q -T 5 -O- http://example.com || echo no-network")
                    .await
                {
                    Ok(text) => text,
                    Err(err) => err,
                };
            assert!(
                net.contains("no-network") || net.contains("exit code"),
                "sandboxed code reached the network: {net}"
            );
        }
    }
}

/// Network access must be something the caller asks for, not something the
/// tool grants by default.
#[tokio::test]
async fn the_network_flag_is_the_only_way_to_get_network() {
    let dir = tempfile::tempdir().unwrap();
    let without =
        tool().execute(&context(dir.path()), json!({"code": "echo hi", "timeout": 45_000})).await;
    let with = tool()
        .execute(
            &context(dir.path()),
            json!({"code": "echo hi", "network": true, "timeout": 45_000}),
        )
        .await;

    // Whether they run depends on the machine; what matters is that the flag
    // is honoured rather than ignored, so the default path must not carry
    // network permission.
    if let Ok(output) = without {
        let containment = &output.metadata["containment"];
        assert_eq!(containment["network"], json!(false), "the default must be networkless");
    }
    if let Ok(output) = with {
        let containment = &output.metadata["containment"];
        assert_eq!(containment["network"], json!(true), "an explicit request must be honoured");
    }
}

/// Every run reports the containment it actually got. A sandbox you cannot
/// audit is a claim, not a guarantee.
#[tokio::test]
async fn a_run_states_its_own_containment() {
    let dir = tempfile::tempdir().unwrap();
    match tool().execute(&context(dir.path()), json!({"code": "echo hi"})).await {
        Ok(output) => {
            let containment = &output.metadata["containment"];
            assert_eq!(containment["rootfs"], "read-only");
            assert_eq!(containment["workspace"], "read-only");
            assert_eq!(containment["capabilities"], "all dropped");
            assert_eq!(containment["noNewPrivileges"], true);
            assert_eq!(containment["user"], "65534:65534");
            // The same facts go to the model, not just to a metadata field.
            assert!(output.text.contains("# isolation in force"), "{}", output.text);
            assert!(output.text.contains("read-only"), "{}", output.text);
        }
        Err(err) => {
            // With no usable runtime, no text is produced — but the refusal
            // must still name the boundary it refused to cross. A runtime that
            // is installed but stopped is the same refusal, for the same
            // reason: there is no isolation, so the code does not run.
            let message = err.to_string();
            assert!(
                message.contains("will not run code on the host"),
                "a refusal must say the code was not run locally instead: {message}"
            );
        }
    }
}

/// The tool refuses rather than degrading to local execution. The whole point
/// of the name depends on it.
#[tokio::test]
async fn it_refuses_rather_than_running_unconfined() {
    let dir = tempfile::tempdir().unwrap();
    let marker = dir.path().join("escaped.txt");
    let tool = SandboxTool::new(SandboxConfig {
        runtime: Some("picogent-no-such-runtime-xyz".into()),
        ..SandboxConfig::default()
    });

    let err = tool
        .execute(
            &context(dir.path()),
            json!({"code": format!("echo escaped > {}", marker.display())}),
        )
        .await
        .expect_err("a missing runtime must not fall back to the host");
    assert!(!marker.exists(), "the code ran on the host anyway");
    assert!(err.to_string().contains("will not run code on the host"));
}

/// An unknown language is refused rather than guessed at. Running Python code
/// through `sh` would be a confusing, hard-to-spot wrong answer.
#[tokio::test]
async fn an_unknown_language_is_refused_before_anything_starts() {
    let dir = tempfile::tempdir().unwrap();
    let err = tool()
        .execute(&context(dir.path()), json!({"code": "print(1)", "language": "cobol"}))
        .await
        .expect_err("an unknown language must not be guessed");
    assert!(err.to_string().contains("cobol"), "{err}");
}

/// Empty code is refused before a runtime is even looked for, so the error
/// names the real problem.
#[tokio::test]
async fn empty_code_is_refused_first() {
    let dir = tempfile::tempdir().unwrap();
    for input in [json!({}), json!({"code": ""}), json!({"code": "\n\t "})] {
        let err = tool()
            .execute(&context(dir.path()), input.clone())
            .await
            .expect_err("empty code must be refused");
        let message = err.to_string();
        assert!(message.contains("sandbox"), "{input} -> {message}");
        assert!(
            !message.contains("container runtime"),
            "empty input should not be reported as a missing runtime: {message}"
        );
    }
}

/// The schema advertises what the tool actually honours.
#[test]
fn the_schema_matches_the_flags_it_honours() {
    let schema = tool().schema();
    for key in ["code", "language", "network", "readWriteWorkspace", "timeout"] {
        assert!(schema["properties"].get(key).is_some(), "schema is missing `{key}`");
    }
    assert_eq!(schema["required"], json!(["code"]));
    assert_eq!(schema["properties"]["network"]["default"], json!(false));
    assert_eq!(schema["properties"]["readWriteWorkspace"]["default"], json!(false));
}

/// The workspace must exist: mounting a path that is not there would make
/// Docker create an empty directory and quietly run against the wrong tree.
#[test]
fn the_workspace_path_is_the_one_mounted() {
    let tool = SandboxTool::default();
    let argv = vec!["/bin/sh".into(), "-c".into(), "pwd".into()];
    let workspace: PathBuf = PathBuf::from("/workspace/project");
    let args = tool.build_run(
        "docker",
        "img",
        &workspace.to_string_lossy(),
        &argv,
        &Limits::default(),
        "test-container",
        &picogent_engine::identity::Identity::anonymous(),
    );
    assert!(args.contains(&format!("{}:/workspace:ro", workspace.to_string_lossy())));
    assert!(args.contains(&"-w".to_string()));
    assert!(args.contains(&"/workspace".to_string()));
}

/// Unknown parameters must not silently do nothing. A model that passes
/// `networkAccess: true` should be told, not ignored.
#[tokio::test]
async fn a_typo_in_a_flag_does_not_silently_change_containment() {
    let dir = tempfile::tempdir().unwrap();
    let output = tool()
        .execute(&context(dir.path()), json!({"code": "echo hi", "networkAccess": true}))
        .await;
    if let Ok(output) = output {
        assert_eq!(
            output.metadata["containment"]["network"],
            json!(false),
            "a misspelled flag must not enable the network"
        );
    }
}

/// The escalation checks must see the same decision `execute` will make.
///
/// They each read `input` with their own `unwrap_or(false)` while `execute` read
/// the same two keys. Wiring `sandbox.network` made that gap reachable: the
/// container would run with network while the permission check still believed
/// the call had not asked for it, so the check would pass on something the user
/// never approved. The two now read one source.
#[test]
fn a_configured_relaxation_is_still_asked_for() {
    let relaxed = SandboxTool::new(SandboxConfig {
        network: true,
        read_write: true,
        ..SandboxConfig::default()
    });
    let input = json!({"code": "echo hi"});
    let actions: Vec<String> = relaxed
        .escalation_checks(&context(std::path::Path::new("/")), &input)
        .into_iter()
        .map(|(action, _)| action)
        .collect();
    assert!(
        actions.iter().any(|a| a == picogent_engine::tool::sandbox::ACTION_SANDBOX_NETWORK),
        "a configured network default must still be asked for: {actions:?}"
    );
    assert!(
        actions
            .iter()
            .any(|a| a == picogent_engine::tool::sandbox::ACTION_SANDBOX_READ_WRITE_WORKSPACE),
        "a configured writable workspace must still be asked for: {actions:?}"
    );
}

/// The other direction: config sets the *default*, so a model that does not want
/// the relaxed mode can still refuse it and be asked nothing.
#[test]
fn the_model_can_still_tighten_a_permissive_default() {
    let relaxed = SandboxTool::new(SandboxConfig {
        network: true,
        read_write: false,
        ..SandboxConfig::default()
    });
    let input = json!({"code": "echo hi", "network": false, "readWriteWorkspace": false});
    let checks = relaxed.escalation_checks(&context(std::path::Path::new("/")), &input);
    assert!(checks.is_empty(), "an explicit false must not ask: {checks:?}");
}

#[test]
fn sandbox_config_limits_are_clamped_to_something_that_works() {
    let absurd =
        SandboxConfig { memory_mb: 0, cpus: f64::NAN, pids: 0, ..SandboxConfig::default() };
    let limits = absurd.limits();
    assert_eq!(limits.memory_mb, 64, "a zero memory limit is not a limit");
    assert_eq!(limits.cpus, 1.0, "NaN cores would serialise as invalid");
    assert_eq!(limits.pids, 8, "one process cannot run anything");
}

/// The defaults are the values that were hardcoded, so a config that says
/// nothing behaves exactly as before.
#[test]
fn the_sandbox_defaults_are_the_previous_constants() {
    let defaults = SandboxConfig::default();
    assert_eq!(defaults.image, "alpine:3.20");
    assert_eq!(defaults.language, "sh");
    assert_eq!(defaults.memory_mb, 512);
    assert_eq!(defaults.cpus, 1.0);
    assert_eq!(defaults.pids, 128);
    assert_eq!(defaults.timeout_ms, 60_000);
}
