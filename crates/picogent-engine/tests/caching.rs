//! Prompt caching, end to end.
//!
//! The discount is large and invisible: a cached prefix is billed at roughly a
//! tenth of the input rate, and a miss looks exactly like a hit in the logs. So
//! these assert on the *request body* — what actually went to the provider — and
//! not on any internal flag, because a flag nobody reads is the thing this whole
//! change is about.

use picogent_engine::prompt::{self, Environment};
use picogent_engine::provider::{
    ChatRequest, Role, SystemBlock, WireContent, WireMessage, anthropic,
};

fn http() -> anthropic::Request {
    anthropic::Request {
        client: reqwest::Client::new(),
        base_url: anthropic::BASE_URL.to_string(),
        api_key: Some("key".to_string()),
        headers: Default::default(),
        timeout: std::time::Duration::from_secs(10),
    }
}

fn sections(git: &picogent_engine::vcs::RepoState) -> prompt::PromptSections {
    let env = Environment {
        cwd: std::path::Path::new("/x"),
        workspace_root: std::path::Path::new("/x"),
        platform: "linux",
        date: "2026-10-11".to_string(),
        username: None,
        git: Some(git),
        instructions: &[],
        agents: &[],
    };
    prompt::system(
        &picogent_engine::agent::Agent::fallback(),
        &[],
        &env,
        &[],
        &picogent_engine::identity::Identity::anonymous(),
    )
}

fn repo(branch: &str) -> picogent_engine::vcs::RepoState {
    picogent_engine::vcs::RepoState {
        is_repo: true,
        branch: Some(branch.to_string()),
        cleanliness: picogent_engine::vcs::Cleanliness::Dirty { truncated: false },
        ..Default::default()
    }
}

/// Assembles the request the way the runner does.
fn request(parts: prompt::PromptSections, messages: Vec<WireMessage>, budget: u32) -> ChatRequest {
    let budget = budget.min(4);
    let mut request = ChatRequest {
        model: "claude-sonnet-4-6".into(),
        system: vec![SystemBlock { text: parts.stable, cache: budget > 0 }],
        messages,
        max_tokens: 4096,
        ..Default::default()
    };
    if !parts.volatile.is_empty() {
        request.system.push(SystemBlock { text: parts.volatile, cache: false });
    }
    let left = budget.saturating_sub(u32::from(request.system.iter().any(|block| block.cache)));
    picogent_engine::session::history::apply_cache_breakpoints(
        &mut request.messages,
        left,
        100_000,
    );
    request
}

fn tool_result(id: &str) -> WireMessage {
    WireMessage {
        role: Role::User,
        content: vec![WireContent::ToolResult {
            tool_use_id: id.to_string(),
            content: "a lot of output".to_string(),
            is_error: false,
        }],
        cache_last: false,
    }
}

/// The breakpoint must land on the *stable* half and the environment must be
/// after it.
///
/// This is the change with money attached. Undivided, the prompt's git summary
/// names whatever the agent just wrote, so a breakpoint at the end of it would
/// miss on most turns of exactly the sessions that are worth caching.
#[test]
fn the_breakpoint_covers_the_stable_half_and_not_the_environment() {
    let repo = repo("main");
    let body = http().body(&request(sections(&repo), vec![WireMessage::user("hi")], 3));

    let system = body["system"].as_array().expect("two system blocks");
    assert_eq!(system.len(), 2, "the prompt must be split: {body}");
    assert_eq!(
        system[0]["cache_control"]["type"], "ephemeral",
        "the stable half carries the marker: {body}"
    );
    assert!(
        system[1].get("cache_control").is_none(),
        "the environment is inside the cached prefix, so a branch change throws it away: {body}"
    );
    assert!(
        system[1]["text"].as_str().unwrap_or_default().contains("# Environment"),
        "the environment is the second half: {body}"
    );
}

/// The provider's own accounting is the only proof the discount is real. A
/// request that parses a cache read but never gets one means every breakpoint we
/// place is being wasted.
#[test]
fn a_cache_read_is_counted_when_the_provider_reports_one() {
    let usage = picogent_engine::provider::anthropic::usage_from(Some(&serde_json::json!({
        "input_tokens": 100,
        "cache_creation_input_tokens": 4000,
        "cache_read_input_tokens": 12000,
        "output_tokens": 50,
    })))
    .expect("a usage block");
    assert_eq!(usage.cache_read, 12_000);
    assert_eq!(usage.cache_write, 4000);
    assert_eq!(usage.input, 100);
}

/// A conversation below the provider's minimum gets no markers at all. One spent
/// there is an allowance not spent on a marker that would have been read.
#[test]
fn a_short_conversation_is_not_worth_marking() {
    let mut request = ChatRequest {
        model: "claude-sonnet-4-6".into(),
        system: vec![SystemBlock { text: "stable".into(), cache: true }],
        messages: vec![WireMessage::user("hi"), tool_result("call_1")],
        max_tokens: 4096,
        ..Default::default()
    };
    picogent_engine::session::history::apply_cache_breakpoints(&mut request.messages, 3, 10);
    let body = http().body(&request);
    let marked = body["messages"]
        .as_array()
        .expect("messages")
        .iter()
        .filter(|message| {
            message["content"].as_array().is_some_and(|blocks| {
                blocks.iter().any(|block| block.get("cache_control").is_some())
            })
        })
        .count();
    assert_eq!(marked, 0, "a ten-token conversation cannot be cached: {body}");
}

/// The whole request carries at most what the allowance says, because Anthropic
/// rejects a request with more than four and an agent that cannot talk to
/// Anthropic at all is worse than one that pays full price.
#[test]
fn the_request_never_exceeds_the_provider_allowance() {
    let repo = repo("main");
    let mut messages = vec![WireMessage::user("go")];
    for index in 0..6 {
        messages.push(WireMessage::assistant(format!("step {index}")));
        messages.push(tool_result(&format!("call_{index}")));
    }
    messages.push(WireMessage::user("again"));

    for budget in 1..=8u32 {
        let body = http().body(&request(sections(&repo), messages.clone(), budget));
        let mut markers = 0;
        for block in body["system"].as_array().expect("system") {
            markers += usize::from(block.get("cache_control").is_some());
        }
        for message in body["messages"].as_array().expect("messages") {
            for block in message["content"].as_array().expect("content") {
                markers += usize::from(block.get("cache_control").is_some());
            }
        }
        assert!(markers <= 4, "budget {budget} produced {markers} markers: {body}");
    }
}

/// The escape hatch has to mean what it says. `cacheBreakpoints = 0` is for a
/// provider that rejects `cache_control`, and a partial job would be worse than
/// either state.
#[test]
fn zero_breakpoints_means_none_at_all() {
    let repo = repo("main");
    let mut messages = vec![WireMessage::user("go"), tool_result("call_1")];
    picogent_engine::session::history::apply_cache_breakpoints(&mut messages, 0, 100_000);
    let body = http().body(&request(sections(&repo), messages, 0));
    let markers = body["system"]
        .as_array()
        .expect("system")
        .iter()
        .filter(|block| block.get("cache_control").is_some())
        .count()
        + body["messages"]
            .as_array()
            .expect("messages")
            .iter()
            .flat_map(|message| message["content"].as_array().into_iter().flatten())
            .filter(|block| block.get("cache_control").is_some())
            .count();
    assert_eq!(markers, 0, "turning caching off left {markers} markers behind: {body}");
}

/// The configuration clamps rather than trusts. A larger number is not a bigger
/// cache; it is a request the provider refuses.
#[test]
fn the_allowance_is_clamped_to_the_provider_ceiling() {
    let mut config = picogent_engine::config::LimitsConfig::default();
    assert_eq!(config.cache_breakpoints, 4, "the default should use the whole allowance");

    config.cache_breakpoints = 99;
    assert_eq!(config.resolved().cache_breakpoints, 4);

    config.cache_breakpoints = 0;
    assert_eq!(config.resolved().cache_breakpoints, 0, "0 must survive to mean off");
}
