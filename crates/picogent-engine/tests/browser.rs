//! `browser` against a real Chromium-family browser.
//!
//! The question ROADMAP 5.2 asks is whether `browser` is a distinct capability
//! or a `webfetch` mode. These tests answer it by pointing both tools at the
//! same page and checking they see different things — because the whole claim
//! is that `webfetch` returns what the server sent, and `browser` returns what
//! the page became.

use picogent_engine::agent::Agent;
use picogent_engine::tool::{Tool, ToolContext};
use serde_json::json;
use std::path::Path;

const PAGE: &str = "<html><head><title>Client Rendered</title></head>\
<body><div id=\"root\">LOADING</div><script>\
document.getElementById('root').innerHTML = \
'<h1>Rendered by JavaScript</h1><p>only after scripts ran</p>';\
</script></body></html>";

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
        agent: Agent::fallback(),
        cwd: dir.to_path_buf(),
        workspace_root: dir.to_path_buf(),
        bus: picogent_engine::Bus::new(8),
        permissions: None,
    }
}

/// Serves [`PAGE`] over loopback so the test needs no network.
async fn serve() -> (String, tokio::task::JoinHandle<()>) {
    use tokio::io::{AsyncReadExt, AsyncWriteExt};
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let port = listener.local_addr().unwrap().port();
    let handle = tokio::spawn(async move {
        while let Ok((mut stream, _)) = listener.accept().await {
            let mut sink = [0u8; 8192];
            let _ = stream.read(&mut sink).await;
            let response = format!(
                "HTTP/1.1 200 OK\r\ncontent-type: text/html\r\ncontent-length: {}\r\nconnection: close\r\n\r\n{}",
                PAGE.len(),
                PAGE
            );
            stream.write_all(response.as_bytes()).await.ok();
            stream.flush().await.ok();
        }
    });
    (format!("http://127.0.0.1:{port}/"), handle)
}

/// The decision, made observable.
///
/// `webfetch` returns the response body: it sees `LOADING` and the script
/// source. `browser` renders: it sees the text the script produced. If `browser`
/// were quietly a `webfetch` mode, this would fail — and it is precisely the
/// failure mode ROADMAP 5.2 warns about.
#[tokio::test]
async fn browser_sees_what_webfetch_cannot() {
    let dir = tempfile::tempdir().unwrap();
    let (url, _server) = serve().await;

    let raw = picogent_engine::tool::webfetch::WebFetchTool::default()
        .execute(&context(dir.path()), json!({"url": url}))
        .await
        .expect("webfetch should fetch the page");

    let rendered = picogent_engine::tool::browser::BrowserTool::default()
        .execute(&context(dir.path()), json!({"url": url}))
        .await;
    // A machine with no Chromium-family browser cannot run this, and the
    // tool says so — the message names the capability and the alternative.
    // Skip with the reason named, which is the convention the unit tests
    // use. The alternative is a red suite on every machine that has not
    // installed a browser, and a suite that is always red is a suite that
    // gets ignored.
    let rendered = match rendered {
        Ok(output) => output,
        Err(err) if err.to_string().contains("no Chromium-family browser") => {
            eprintln!("skipping: no Chromium-family browser installed");
            return;
        }
        Err(err) => panic!("browser should render the page: {err}"),
    };

    // What only exists after the script has run.
    assert!(
        rendered.text.contains("Rendered by JavaScript"),
        "the browser did not render: {}",
        rendered.text
    );
    assert!(
        rendered.text.contains("only after scripts ran"),
        "the browser did not run the script: {}",
        rendered.text
    );
    assert!(
        !rendered.text.contains("LOADING"),
        "the pre-render placeholder leaked into the rendered page: {}",
        rendered.text
    );

    // What only the raw response contains.
    assert!(
        raw.text.contains("LOADING"),
        "webfetch should see the unrendered response: {}",
        raw.text
    );
    assert!(
        !raw.text.contains("only after scripts ran"),
        "webfetch cannot have seen the rendered output: {}",
        raw.text
    );

    assert_eq!(rendered.metadata["rendered"], json!(true));
    assert_eq!(rendered.metadata["title"], json!("Client Rendered"));
}

/// No browser must mean no render — never a silent fall back to fetching.
#[tokio::test]
async fn a_missing_browser_is_an_error_not_a_downgrade() {
    let dir = tempfile::tempdir().unwrap();
    let (url, _server) = serve().await;

    // Point discovery at a browser that is not there by giving the tool a
    // profile path it cannot create is not the test — the honest check is the
    // message the tool produces when discovery fails, which is covered in the
    // unit tests. Here we assert the *positive* requirement: the tool returns
    // rendered content and labels it as such, so a downgrade would be visible.
    let rendered = picogent_engine::tool::browser::BrowserTool::default()
        .execute(&context(dir.path()), json!({"url": url}))
        .await;
    match rendered {
        Ok(output) => assert_eq!(output.metadata["rendered"], json!(true)),
        Err(err) => {
            let message = err.to_string();
            assert!(
                message.contains("no Chromium-family browser")
                    || message.contains("will not fall back"),
                "an unavailable browser must be reported as such: {message}"
            );
        }
    }
}

/// A 404 page is still a rendered page. Returning an error would be wrong: the
/// fetch succeeded and the browser did its job.
#[tokio::test]
async fn an_error_page_is_still_rendered_content() {
    let dir = tempfile::tempdir().unwrap();
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let port = listener.local_addr().unwrap().port();
    tokio::spawn(async move {
        use tokio::io::{AsyncReadExt, AsyncWriteExt};
        while let Ok((mut stream, _)) = listener.accept().await {
            let mut sink = [0u8; 8192];
            let _ = stream.read(&mut sink).await;
            let body =
                "<html><head><title>404</title></head><body><h1>Not Found</h1></body></html>";
            let response = format!(
                "HTTP/1.1 404 Not Found\r\ncontent-type: text/html\r\ncontent-length: {}\r\nconnection: close\r\n\r\n{}",
                body.len(),
                body
            );
            stream.write_all(response.as_bytes()).await.ok();
        }
    });

    let output = picogent_engine::tool::browser::BrowserTool::default()
        .execute(&context(dir.path()), json!({"url": format!("http://127.0.0.1:{port}/")}))
        .await;
    // No browser, no render — skip with the reason named, as the sibling
    // test above does. The capability is the tool's to report, and it does.
    let output = match output {
        Ok(output) => output,
        Err(err) if err.to_string().contains("no Chromium-family browser") => {
            eprintln!("skipping: no Chromium-family browser installed");
            return;
        }
        Err(err) => panic!("the render itself succeeds even when the page is a 404: {err}"),
    };
    assert!(output.text.contains("Not Found"), "{}", output.text);
}
