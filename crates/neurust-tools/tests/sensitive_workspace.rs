use neurust_core::tool::{Tool, ToolContext};
use neurust_tools::tool::{glob::GlobTool, grep::GrepTool, read::ReadTool};
use serde_json::json;
use std::fs;

fn context(root: &std::path::Path) -> ToolContext {
    ToolContext {
        workspace_fs: None,
        identity: std::sync::Arc::new(neurust_core::identity::Identity::anonymous()),
        subagent: None,
        interaction: None,
        interrupt: None,
        shell: None,
        session_id: "ses_secret_test".into(),
        message_id: "msg_secret_test".into(),
        call_id: "call_secret_test".into(),
        agent: neurust_core::agent::Agent::fallback(),
        cwd: root.to_path_buf(),
        workspace_root: root.to_path_buf(),
        bus: neurust_core::bus::Bus::new(8),
        permissions: None,
    }
}

#[tokio::test]
async fn directory_listing_and_glob_hide_common_secret_files() {
    let dir = tempfile::tempdir().unwrap();
    fs::write(dir.path().join(".env"), "TOKEN=secret").unwrap();
    fs::write(dir.path().join("server.pem"), "private key").unwrap();
    fs::write(dir.path().join(".env.example"), "TOKEN=").unwrap();
    let ctx = context(dir.path());

    let listing = ReadTool.execute(&ctx, json!({"path": "."})).await.unwrap();
    assert!(!listing.text.contains(".env ("));
    assert!(!listing.text.contains("server.pem"));
    assert!(listing.text.contains(".env.example"));

    let glob = GlobTool.execute(&ctx, json!({"pattern": "**/*", "hidden": true})).await.unwrap();
    assert!(!glob.text.contains(".env\n"));
    assert!(!glob.text.contains("server.pem"));
    assert!(glob.text.contains(".env.example"));
}

#[tokio::test]
async fn grep_skips_common_secret_files() {
    let dir = tempfile::tempdir().unwrap();
    fs::write(dir.path().join(".env"), "needle=secret\n").unwrap();
    fs::write(dir.path().join("visible.txt"), "needle=public\n").unwrap();
    let ctx = context(dir.path());

    let output = GrepTool.execute(&ctx, json!({"pattern": "needle"})).await.unwrap();
    assert_eq!(output.metadata["count"], 1);
    assert!(!output.text.contains("secret"));
    assert!(output.text.contains("visible.txt"));
}
