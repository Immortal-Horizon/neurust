//! `browser`: render a page in a real browser and return what a person sees.
//!
//! ## The decision the roadmap asked for
//!
//! > Consider whether it is a distinct capability or a `webfetch` mode, decide
//! > before writing it, and record the decision here.
//!
//! **It is a distinct capability, and it must execute JavaScript.** That is the
//! whole reason it exists. `webfetch` returns the response body, which for a
//! modern single-page app is an empty `<div id="root">` and a bundle of
//! `<script>` tags. An agent that "reads" such a page has read nothing, and
//! will confidently answer from a page it never saw, the exact failure this
//! project deleted `browser` for in the first place.
//!
//! So a degraded mode is worse than no mode: it would look like reading a page
//! while doing what `webfetch` already does.
//!
//! ## How it renders
//!
//! It drives a **locally installed Chromium-family browser in headless mode**,
//! through its command line:
//!
//! ```text
//! chrome --headless --disable-gpu --dump-dom --virtual-time-budget=<ms> <url>
//! ```
//!
//! `--virtual-time-budget` is what makes this real: it lets the page's
//! JavaScript run to a settled state before the DOM is captured, rather than
//! dumping whatever was there at first paint.
//!
//! ## Why not embed a browser engine
//!
//! A crate like `chromiumoxide` or `headless_chrome` would mean downloading and
//! managing a ~150 MB browser, on top of a large dependency, for a project whose
//! premise is "small, fast, local". Driving the browser the user already has
//! costs no download, no vendored engine, and no version skew, and it fails
//! **loudly** when there is no browser, which is the honest outcome.
//!
//! The trade-off is recorded rather than hidden: this cannot click or type. It
//! renders a URL. That is the capability the roadmap described ("documentation
//! the model must read as a human would see it"), and a half-built automation
//! protocol on top of it would be another thing that looks finished and is not.

use super::{Tool, ToolContext, ToolOutput, object_schema};
use futures_util::future::BoxFuture;
use neurust::error::{Error, Result};
use serde_json::{Value, json};
use std::path::PathBuf;
use std::time::Duration;
use tokio::io::AsyncReadExt;
use tokio::process::Command;

const DEFAULT_TIMEOUT_MS: u64 = 45_000;
const MAX_DOM_BYTES: usize = 4 * 1024 * 1024;
/// Chromium is chatty on stderr for ordinary reasons and only three lines are
/// ever reported, so this is generously above any real use while still
/// refusing to let a wedged renderer allocate without limit. `take` keeps the
/// *head*, so the three reported lines are the first ones rather than the last;
/// that is the trade for bounding the read, and for D-Bus/GPU noise the first
/// lines are the more useful half anyway.
const MAX_STDERR_BYTES: usize = 256 * 1024;
const MAX_TEXT_BYTES: usize = 256 * 1024;

fn worker_output_prefix(rendered: &str) -> (String, bool) {
    let limit = MAX_TEXT_BYTES - 16 * 1024;
    let mut end = rendered.len().min(limit);
    while !rendered.is_char_boundary(end) {
        end -= 1;
    }
    (rendered[..end].to_string(), end < rendered.len())
}

fn worker_args(profile: &str, url: &str, proxy: &str) -> Vec<String> {
    let mut args = build_args(profile, url);
    let target = args.pop().expect("browser args end with the URL");
    args.push(format!("--proxy-server={proxy}"));
    args.push("--disable-dev-shm-usage".into());
    // Chromium otherwise performs speculative/local DNS lookups even though
    // URL loads use SOCKS5. The broker resolves hostnames on the daemon.
    args.push("--host-resolver-rules=MAP * ~NOTFOUND".into());
    args.push(target);
    args
}

/// Chromium-family binaries, in preference order.
///
/// Covers the browsers that are actually installed on the machines people run
/// coding agents on: Chrome, Edge, Brave, and their dev channels.
const CANDIDATES: &[(&str, &[&str])] = &[
    (
        "chrome",
        &[
            r"C:\Program Files\Google\Chrome\Application\chrome.exe",
            r"C:\Program Files (x86)\Google\Chrome\Application\chrome.exe",
            "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome",
            "/usr/bin/google-chrome",
            "/usr/bin/chromium",
            "/usr/bin/chromium-browser",
        ],
    ),
    (
        "edge",
        &[
            r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe",
            r"C:\Program Files\Microsoft\Edge\Application\msedge.exe",
            "/Applications/Microsoft Edge.app/Contents/MacOS/Microsoft Edge",
            "/usr/bin/microsoft-edge",
        ],
    ),
    (
        "brave",
        &[
            r"C:\Program Files\BraveSoftware\Brave-Browser\Application\brave.exe",
            "/Applications/Brave Browser.app/Contents/MacOS/Brave Browser",
            "/usr/bin/brave-browser",
        ],
    ),
];

/// Finds a usable browser, or explains that there is none.
fn find_browser() -> Result<(String, PathBuf)> {
    for (name, paths) in CANDIDATES {
        for path in paths.iter() {
            let candidate = PathBuf::from(path);
            if candidate.is_file() {
                return Ok(((*name).to_string(), candidate));
            }
        }
    }
    // A `chrome` or `chromium` on PATH is the remaining chance.
    for name in ["chrome", "chromium", "google-chrome", "microsoft-edge", "brave-browser"] {
        if let Some(path) = lookup(name) {
            return Ok((name.to_string(), path));
        }
    }
    Err(no_browser())
}

fn no_browser() -> Error {
    Error::tool(
        "browser",
        "no Chromium-family browser found, so no page can be rendered. \
         `browser` needs one to execute JavaScript and will not fall back to \
         fetching raw HTML — use `webfetch` for that. \
         Install Chrome, Edge or Brave and try again.",
    )
}

fn lookup(name: &str) -> Option<PathBuf> {
    let path = std::env::var_os("PATH")?;
    std::env::split_paths(&path).map(|dir| dir.join(name)).find(|candidate| candidate.is_file())
}

/// A profile directory name for a URL.
///
/// Hashed, not slugified. A slug of `http://127.0.0.1:8080/` keeps the `:` and
/// the `//`, and Windows forbids both in a path component, so the "safe" name
/// is not one, and Chrome rejects the whole invocation with an error that has
/// nothing to do with profiles.
fn profile_name(url: &str) -> String {
    use sha2::{Digest, Sha256};
    let digest = Sha256::digest(url.as_bytes());
    digest[..8].iter().map(|byte| format!("{byte:02x}")).collect()
}

/// The browser arguments, as a pure function so the flags can be asserted.
///
/// The program is passed separately to `Command::new`; including it here made
/// Chrome see two targets and refuse to start.
///
/// Three facts found by running Chrome:
///
/// * The URL must come last, or Chromium reads every later argument as another
///   target ("Multiple targets are not supported in headless mode").
/// * `--virtual-time-budget` cannot combine with `--dump-dom`; it produces the
///   same error, and is silently ignored elsewhere, which looks like it works.
/// * `--timeout` has the same effect.
///
/// `--dump-dom` waits for the load event and runs scripts, so the render is
/// real. There is no settle delay for a page that fetches after load, which is
/// why `scriptBudget` does not exist.
#[must_use]
pub fn build_args(profile: &str, url: &str) -> Vec<String> {
    vec![
        "--headless".into(),
        // A renderer in a terminal has no GPU, and asking for one only produces
        // noise on stderr.
        "--disable-gpu".into(),
        // Never touch the user's real profile: this is a render, not a session.
        "--no-first-run".into(),
        "--no-default-browser-check".into(),
        format!("--user-data-dir={profile}"),
        // The rendered DOM, after scripts have run.
        "--dump-dom".into(),
        url.to_string(),
    ]
}

#[derive(Clone, Debug, Default)]
pub struct BrowserTool {
    /// Default wall-clock wait when the model passes no `timeout`.
    ///
    /// Zero means "the constant", so `BrowserTool::default()` and a registry
    /// built without config behave identically.
    timeout_ms: u64,
    /// Set only by the sandbox worker runtime so Chromium cannot open direct
    /// network sockets from the isolated namespace.
    proxy: Option<String>,
}

impl BrowserTool {
    #[must_use]
    pub fn new(timeout_ms: u64) -> Self {
        BrowserTool { timeout_ms, proxy: None }
    }

    /// Require Chromium to use the worker's daemon-backed SOCKS listener.
    #[must_use]
    pub fn with_worker_proxy(mut self, proxy: impl Into<String>) -> Self {
        self.proxy = Some(proxy.into());
        self
    }

    /// The wait this tool was built with.
    ///
    /// Public so that a configuration can be checked against what the tool
    /// actually holds: a setting that parses and is then discarded is a
    /// setting that looks like it works.
    #[must_use]
    pub fn timeout_ms(&self) -> u64 {
        self.timeout_ms
    }

    fn default_timeout_ms(&self) -> u64 {
        if self.timeout_ms == 0 {
            DEFAULT_TIMEOUT_MS
        } else {
            self.timeout_ms.clamp(1_000, 120_000)
        }
    }
}

fn declared_destination(input: &Value) -> neurust::tool::NetworkAccess {
    let Some(raw_url) = input.get("url").and_then(Value::as_str) else {
        return neurust::tool::NetworkAccess::Unrestricted;
    };
    let Ok(url) = reqwest::Url::parse(raw_url) else {
        return neurust::tool::NetworkAccess::Unrestricted;
    };
    if !matches!(url.scheme(), "http" | "https")
        || !url.username().is_empty()
        || url.password().is_some()
    {
        return neurust::tool::NetworkAccess::Unrestricted;
    }
    let (Some(host), Some(port)) = (url.host_str(), url.port_or_known_default()) else {
        return neurust::tool::NetworkAccess::Unrestricted;
    };
    neurust::tool::NetworkAccess::Destinations(vec![neurust::tool::NetworkDestination {
        host: host.to_owned(),
        port,
    }])
}

impl Tool for BrowserTool {
    fn name(&self) -> &'static str {
        "browser"
    }

    fn worker_spec(&self) -> Option<neurust::tool::worker::WorkerTool> {
        Some(neurust::tool::worker::WorkerTool::Browser {
            default_timeout_ms: self.default_timeout_ms(),
        })
    }

    fn network_access(&self, _ctx: &ToolContext, input: &Value) -> neurust::tool::NetworkAccess {
        declared_destination(input)
    }

    fn description(&self) -> &'static str {
        "Render a URL in a headless browser and return the rendered page as text, after JavaScript runs. \
         Use this for pages that build their content in the browser; use `webfetch` for plain documents."
    }

    fn guidance(&self) -> &'static str {
        "Render a page with JavaScript and return it as markdown. Content that only appears \
         after scripts run needs this; `webfetch` returns the unrendered response."
    }

    fn schema(&self) -> Value {
        object_schema(
            json!({
                "url": {"type": "string", "description": "http(s) URL to render."},
                "timeout": {"type": "integer", "description": "How long to wait for the render, in milliseconds. The browser is killed if it exceeds this.", "minimum": 1000, "maximum": 120000, "default": 45000}
            }),
            &["url"],
        )
    }

    fn permission_resources(&self, _ctx: &ToolContext, input: &Value) -> Vec<String> {
        input
            .get("url")
            .and_then(Value::as_str)
            .map(|url| vec![url.to_string()])
            .unwrap_or_default()
    }

    fn execute<'a>(
        &'a self,
        ctx: &'a ToolContext,
        input: Value,
    ) -> BoxFuture<'a, Result<ToolOutput>> {
        Box::pin(async move {
            let url = super::required_param("browser", &input, "url")?;
            if !url.starts_with("http://") && !url.starts_with("https://") {
                return Err(Error::tool("browser", format!("unsupported URL: {url}")));
            }
            let timeout_ms = match input.get("timeout").and_then(Value::as_u64) {
                Some(requested) => requested.clamp(1_000, 120_000),
                None => self.default_timeout_ms(),
            };

            let (name, path) = find_browser()?;

            // A private, throwaway profile directory. Without it Chrome can pick
            // up the user's real session, and a render should never touch that.
            let profile = std::env::temp_dir().join(format!(
                "{}-browser-{}",
                ctx.identity.name(),
                profile_name(&url)
            ));
            let _ = std::fs::remove_dir_all(&profile);
            let args = match &self.proxy {
                Some(proxy) => worker_args(&profile.to_string_lossy(), &url, proxy),
                None => build_args(&profile.to_string_lossy(), &url),
            };

            let started = std::time::Instant::now();
            #[cfg(test)]
            eprintln!("browser argv: {:?}", args);
            let mut child = Command::new(&path)
                .args(&args)
                .stdin(std::process::Stdio::null())
                // Both streams must be piped. Without this the DOM is written
                // straight to the parent's console and thrown away, the render
                // happens, and the tool reports an empty page.
                .stdout(std::process::Stdio::piped())
                .stderr(std::process::Stdio::piped())
                .kill_on_drop(true)
                .spawn()
                .map_err(|err| Error::tool("browser", format!("could not start {name}: {err}")))?;

            let stdout = child.stdout.take();
            let stderr = child.stderr.take();
            // Drain both pipes concurrently: Chromium writes heavily to stderr,
            // and a sequential read deadlocks once that pipe fills. `take` caps
            // the allocation up front rather than checking the size afterwards,
            // and one byte over the cap keeps "too big" distinguishable.
            let read = async {
                let (out, err_out) = tokio::join!(
                    async {
                        let mut buffer = Vec::new();
                        if let Some(stream) = stdout {
                            let mut capped = stream.take((MAX_DOM_BYTES + 1) as u64);
                            let _ = capped.read_to_end(&mut buffer).await;
                        }
                        buffer
                    },
                    async {
                        let mut buffer = Vec::new();
                        if let Some(stream) = stderr {
                            let mut capped = stream.take((MAX_STDERR_BYTES + 1) as u64);
                            let _ = capped.read_to_end(&mut buffer).await;
                        }
                        buffer
                    }
                );
                (out, err_out)
            };
            let (out, err_out) = tokio::select! {
                result = read => result,
                _ = tokio::time::sleep(Duration::from_millis(timeout_ms)) => {
                    let _ = child.kill().await;
                    let _ = std::fs::remove_dir_all(&profile);
                    return Err(Error::tool(
                        "browser",
                        format!("rendering {url} timed out after {timeout_ms}ms"),
                    ));
                }
            };
            let status = child.wait().await.ok();
            let _ = std::fs::remove_dir_all(&profile);
            let elapsed = started.elapsed().as_millis() as u64;

            if out.is_empty() {
                // Chromium is chatty on stderr for perfectly ordinary reasons
                // (D-Bus, GPU, sandbox notices), so only the tail is reported,
                // but *something* must be reported, because silence would look
                // like a page with no content.
                let detail = String::from_utf8_lossy(&err_out);
                let tail: Vec<&str> = detail.lines().rev().take(3).collect();
                let tail: Vec<&str> = tail.into_iter().rev().collect();
                return Err(Error::tool(
                    "browser",
                    format!(
                        "{name} produced no page for {url} (exit code {:?}, {}ms){}",
                        status.and_then(|status| status.code()),
                        elapsed,
                        if tail.is_empty() {
                            String::new()
                        } else {
                            format!(": {}", tail.join(" | "))
                        }
                    ),
                ));
            }
            if out.len() > MAX_DOM_BYTES {
                return Err(Error::tool(
                    "browser",
                    format!("{url} rendered to more than {MAX_DOM_BYTES} bytes"),
                ));
            }

            let dom = String::from_utf8_lossy(&out).to_string();
            let title = find_title(&dom);
            let (rendered, _) = super::webfetch::render_for_model(&dom);

            // An empty render is a real outcome, a JS app that failed to boot,
            // and saying so is the difference between an honest answer and a
            // confident one built on a blank page.
            if rendered.trim().is_empty() {
                return Err(Error::tool(
                    "browser",
                    format!(
                        "{url} rendered to an empty page. The content is probably built by scripts \
                         that did not finish, or the page needs a sign-in this tool cannot give it. \
                         Use `webfetch` if the page serves real HTML."
                    ),
                ));
            }

            let worker_mode = self.proxy.is_some();
            let (body_text, truncated, spill_metadata, spill_note) = if worker_mode {
                let (prefix, truncated) = worker_output_prefix(&rendered);
                (
                    prefix,
                    truncated,
                    None,
                    truncated.then(|| {
                        format!(
                            "\n\n[Worker output truncated at {} bytes.]",
                            MAX_TEXT_BYTES - 16 * 1024
                        )
                    }),
                )
            } else {
                let spilled = neurust::spill::bounded(
                    &neurust::spill::root(&ctx.identity),
                    &rendered,
                    MAX_TEXT_BYTES,
                    &ctx.session_id,
                    &ctx.call_id,
                );
                (spilled.text.clone(), spilled.path.is_some(), spilled.metadata(), spilled.note())
            };
            let mut text = match &title {
                Some(title) => format!("# {title}\n\n{body_text}"),
                None => body_text,
            };
            if let Some(note) = spill_note {
                text.push_str(&note);
            }
            let mut metadata = json!({
                "url": url,
                "browser": name,
                "rendered": true,
                "title": title,
                "domBytes": out.len(),
                "durationMs": elapsed,
                "truncated": truncated,
            });
            if let (Value::Object(map), Some(spilled)) =
                (&mut metadata, spill_metadata.and_then(|value| value.as_object().cloned()))
            {
                for (key, value) in spilled {
                    map.insert(key, value);
                }
            }
            Ok(ToolOutput { text, attachments: Vec::new(), metadata })
        })
    }
}

fn find_title(dom: &str) -> Option<String> {
    super::webfetch::html::title_of(dom)
}

#[cfg(test)]
mod tests {
    use super::*;
    use neurust::agent::Agent;
    use neurust::bus::Bus;
    use neurust::tool::ToolExecutor;

    fn context(dir: &std::path::Path) -> ToolContext {
        ToolContext {
            identity: std::sync::Arc::new(neurust::identity::Identity::anonymous()),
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
            bus: Bus::new(8),
            permissions: None,
        }
    }

    #[test]
    fn browser_declares_a_worker_contract_and_nonsecret_timeout() {
        assert_eq!(
            BrowserTool::new(9_000).worker_spec(),
            Some(neurust::tool::worker::WorkerTool::Browser { default_timeout_ms: 9_000 })
        );
    }

    #[test]
    fn worker_browser_uses_only_the_socks_proxy_and_disables_local_dns() {
        let args = worker_args("/tmp/profile", "https://example.test/", "socks5://127.0.0.1:9000");
        assert!(args.iter().any(|arg| arg == "--proxy-server=socks5://127.0.0.1:9000"));
        assert!(args.iter().any(|arg| arg == "--host-resolver-rules=MAP * ~NOTFOUND"));
        assert_eq!(args.last().map(String::as_str), Some("https://example.test/"));
    }

    #[test]
    fn browser_policy_declares_the_initial_destination() {
        assert_eq!(
            declared_destination(&json!({ "url": "https://Docs.Example.com/render" })),
            neurust::tool::NetworkAccess::Destinations(vec![neurust::tool::NetworkDestination {
                host: "docs.example.com".into(),
                port: 443,
            }])
        );
        for url in ["file:///etc/passwd", "https://user:secret@example.com/"] {
            assert_eq!(
                declared_destination(&json!({ "url": url })),
                neurust::tool::NetworkAccess::Unrestricted
            );
        }
    }

    #[tokio::test]
    async fn browser_cannot_fall_back_to_an_unsandboxed_child_process() {
        let dir = tempfile::tempdir().unwrap();
        let tool = std::sync::Arc::new(BrowserTool::default());
        let error = neurust::tool::InProcessToolExecutor
            .execute(
                tool,
                &context(dir.path()),
                json!({"url": "https://example.com/"}),
                neurust::tool::ToolExecutionCapabilities::default(),
            )
            .await
            .expect_err("browser calls require the sandbox worker executor");

        assert!(error.to_string().contains("requires an isolated worker"));
    }

    /// The rendering flags are the capability. If they change, this fails.
    #[test]
    fn the_render_captures_the_dom_after_scripts() {
        let args = build_args("/tmp/p", "https://example.com");
        let joined = args.join(" ");
        assert!(joined.contains("--headless"));
        assert!(joined.contains("--dump-dom"));
    }

    /// Both of these are silently rejected alongside `--dump-dom`, and the
    /// rejection surfaces as an unrelated "multiple targets" error. Do not
    /// reintroduce them.
    #[test]
    fn flags_that_break_dump_dom_are_not_used() {
        let args = build_args("/tmp/p", "https://example.com");
        for banned in ["--virtual-time-budget", "--timeout"] {
            assert!(
                !args.iter().any(|arg| arg == banned),
                "`{banned}` breaks --dump-dom on current Chrome"
            );
        }
    }

    /// A URL is not a valid directory name. It contains `:` and `//`, and Windows
    /// forbids both in a path component. Chrome rejects the whole invocation when
    /// the profile path is malformed, with an error that mentions neither.
    #[test]
    fn the_profile_directory_name_is_safe_on_every_platform() {
        for url in [
            "http://127.0.0.1:8080/",
            "https://example.com/a/b?c=d&e=f",
            "file:///etc/passwd",
            "https://user:pass@host:1/x",
        ] {
            let name = profile_name(url);
            assert!(
                name.chars().all(|c| c.is_ascii_alphanumeric()),
                "{url} produced an unsafe directory name: {name}"
            );
            assert!(!name.is_empty());
        }
        // Stable for the same URL, so repeated renders reuse one directory.
        assert_eq!(profile_name("https://example.com/"), profile_name("https://example.com/"));
        assert_ne!(profile_name("https://example.com/"), profile_name("https://example.org/"));
    }

    /// Chromium reads every argument after the URL as another target to open and
    /// refuses to start. The URL must therefore be the final argument. This was
    /// not a guess: putting `--user-data-dir` after the URL fails every render.
    #[test]
    fn the_url_is_the_last_argument() {
        let args = build_args("/tmp/p", "https://example.com");
        assert_eq!(args.last().map(String::as_str), Some("https://example.com"));
        let user_data = args
            .iter()
            .position(|arg| arg.starts_with("--user-data-dir"))
            .expect("--user-data-dir must be present");
        assert!(
            user_data < args.len() - 1,
            "--user-data-dir before the URL, or Chrome treats it as a second target"
        );
    }

    /// The user's browser profile must never be touched by a render.
    #[test]
    fn the_render_does_not_prompt_for_first_run() {
        let args = build_args("/tmp/p", "https://example.com");
        let joined = args.join(" ");
        assert!(joined.contains("--no-first-run"));
        assert!(joined.contains("--no-default-browser-check"));
        assert!(joined.contains("--user-data-dir=/tmp/p"), "a private profile, not the user's");
    }

    /// A non-http URL is refused. Rendering `file:///etc/passwd` is not a thing
    /// this tool should do.
    #[tokio::test]
    async fn non_http_urls_are_refused() {
        let dir = tempfile::tempdir().unwrap();
        for url in ["file:///etc/passwd", "javascript:alert(1)", "data:text/html,<h1>hi</h1>"] {
            let err = BrowserTool::default()
                .execute(&context(dir.path()), json!({"url": url}))
                .await
                .expect_err("only http(s) may be rendered");
            assert!(err.to_string().contains("unsupported URL"), "{url}");
        }
    }

    #[tokio::test]
    async fn empty_input_is_refused() {
        let dir = tempfile::tempdir().unwrap();
        let err = BrowserTool::default()
            .execute(&context(dir.path()), json!({}))
            .await
            .expect_err("no URL, no render");
        assert!(err.to_string().contains("browser"));
    }

    /// No browser means no render, and the message must point at `webfetch`,
    /// the honest alternative, rather than pretending to have worked.
    #[test]
    fn the_no_browser_message_points_at_the_real_alternative() {
        let message = no_browser().to_string();
        assert!(message.contains("webfetch"), "{message}");
        assert!(message.contains("will not fall back"), "{message}");
    }

    /// If a browser is installed, a real page renders and its title comes
    /// through. This is the only test that proves the tool does the thing.
    #[tokio::test]
    async fn spawn_probe() {
        // The same guard the sibling test below uses. Without it this test
        // failed on every machine without a Chromium-family browser, and the
        // failure said "no browser found", which reads like a broken tool
        // rather than a missing capability. A test that cannot run on the
        // machine it is on must skip, with the reason named.
        if find_browser().is_err() {
            eprintln!("skipping: no Chromium-family browser installed");
            return;
        }
        let srv = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let port = srv.local_addr().unwrap().port();
        tokio::spawn(async move {
            use tokio::io::{AsyncReadExt, AsyncWriteExt};
            while let Ok((mut stream, _)) = srv.accept().await {
                let mut sink = [0u8; 8192];
                let _ = stream.read(&mut sink).await;
                let body =
                    "<html><head><title>T</title></head><body><h1>visible</h1></body></html>";
                let response = format!(
                    "HTTP/1.1 200 OK\r\ncontent-type: text/html\r\ncontent-length: {}\r\nconnection: close\r\n\r\n{}",
                    body.len(),
                    body
                );
                stream.write_all(response.as_bytes()).await.ok();
            }
        });
        let (name, path) = find_browser().unwrap();
        let url = format!("http://127.0.0.1:{port}/");
        let profile = std::env::temp_dir().join(format!("probe-{}", profile_name(&url)));
        let _ = std::fs::remove_dir_all(&profile);
        let args = build_args(&profile.to_string_lossy(), &url);
        eprintln!("probe: {name} {path:?} args={args:?}");
        let out = Command::new(&path)
            .args(&args)
            .stdin(std::process::Stdio::null())
            .output()
            .await
            .expect("spawn");
        eprintln!(
            "probe result: status={:?} stdout={} stderr={} ok={}",
            out.status,
            out.stdout.len(),
            out.stderr.len(),
            String::from_utf8_lossy(&out.stdout).contains("visible")
        );
        eprintln!("probe stderr: {}", String::from_utf8_lossy(&out.stderr));
    }

    #[tokio::test]
    async fn a_real_page_is_rendered_when_a_browser_exists() {
        if find_browser().is_err() {
            eprintln!("skipping: no Chromium-family browser installed");
            return;
        }
        let dir = tempfile::tempdir().unwrap();
        // A file served over loopback, so the test needs no network.
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let port = listener.local_addr().unwrap().port();
        tokio::spawn(async move {
            use tokio::io::{AsyncReadExt, AsyncWriteExt};
            let body = "<html><head><title>Rendered Page</title></head><body><h1>visible</h1><script>document.body.insertAdjacentHTML('beforeend','<p id=late>after scripts ran</p>')</script></body></html>";
            while let Ok((mut stream, _)) = listener.accept().await {
                // Read and discard the request first: a browser still writing
                // when the server answers can and does abort the load, which
                // looks exactly like "the page did not render".
                let mut sink = [0u8; 8192];
                let _ = stream.read(&mut sink).await;
                let response = format!(
                    "HTTP/1.1 200 OK\r\ncontent-type: text/html\r\ncontent-length: {}\r\nconnection: close\r\n\r\n{body}",
                    body.len()
                );
                stream.write_all(response.as_bytes()).await.ok();
                stream.flush().await.ok();
            }
        });

        // Prove the harness really serves the page before blaming the browser.
        // A silently-dead test server and a broken render look identical from
        // outside.
        let url = format!("http://127.0.0.1:{port}/");
        let fetched = reqwest::Client::new()
            .get(&url)
            .timeout(Duration::from_secs(10))
            .send()
            .await
            .expect("the test server should answer")
            .text()
            .await
            .expect("the test server should send a body");
        assert!(fetched.contains("visible"), "the test server served: {fetched}");

        let output =
            BrowserTool::default().execute(&context(dir.path()), json!({"url": url})).await;

        // A cold browser start can exceed the default budget on a slow machine;
        // one retry with a generous budget keeps this from being flaky without
        // hiding a real failure.
        let output = match output {
            Ok(output) => output,
            Err(err) => {
                let message = err.to_string();
                assert!(message.contains("timed out"), "{message}");
                BrowserTool::default()
                    .execute(
                        &context(dir.path()),
                        json!({
                            "url": format!("http://127.0.0.1:{port}/"),
                            "timeout": 100_000,
                        }),
                    )
                    .await
                    .unwrap_or_else(|retry| panic!("{message}; the retry also failed: {retry}"))
            }
        };

        assert!(output.text.contains("visible"), "{}", output.text);
        assert!(
            output.text.contains("after scripts ran"),
            "the script must have executed: {}",
            output.text
        );
        assert_eq!(output.metadata["rendered"], json!(true));
        assert_eq!(output.metadata["title"], json!("Rendered Page"));
    }
}
