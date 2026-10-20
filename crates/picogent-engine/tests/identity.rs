//! Two hosts in one process have two identities.
//!
//! ## Why this needs a test
//!
//! The brand test proves the engine does not name *a* product. This proves
//! something harder: that the name, the paths and the temporary directories
//! belong to a *host*, and that two hosts in the same process get different
//! ones.
//!
//! That matters because a global would be easier. A `static IDENTITY`, a
//! `OnceLock`, a module-level constant — any of those would make the engine
//! carry one name and one set of paths, and the brand test would still pass.
//! The brand test would pass because the constant would be generic; the
//! second host would still get the first host's name.
//!
//! So the check is not "the engine has no name". It is "the name is carried,
//! and two carriers can differ".

use picogent_engine::identity::{Identity, Paths};
use std::path::{Path, PathBuf};

/// A host with a name and a root of its own.
fn host(name: &str, root: &Path) -> Identity {
    Identity::new(
        name,
        "1.0.0",
        Paths {
            home: root.join("home"),
            config_dir: root.join("config"),
            data_dir: root.join("data"),
            state_dir: root.join("state"),
            cache_dir: root.join("cache"),
            database: root.join("data").join("state.db"),
        },
    )
}

/// Two hosts, each with a directory of its own.
fn two_hosts() -> (tempfile::TempDir, tempfile::TempDir, Identity, Identity) {
    let first_dir = tempfile::tempdir().expect("tempdir");
    let second_dir = tempfile::tempdir().expect("tempdir");
    let first = host("first", first_dir.path());
    let second = host("second", second_dir.path());
    (first_dir, second_dir, first, second)
}

/// Two hosts have two user agents.
///
/// The user agent is on the wire: a provider's logs attribute a request to the
/// version that made it. Two hosts in one process that share a user agent
/// cannot be told apart in those logs.
#[test]
fn two_hosts_have_two_user_agents() {
    let (_first, _second, first, second) = two_hosts();
    assert_eq!(first.user_agent(), "first/1.0.0");
    assert_eq!(second.user_agent(), "second/1.0.0");
    assert_ne!(first.user_agent(), second.user_agent());
}

/// Two hosts have two sets of paths.
///
/// The paths are where files go. Two hosts sharing one set of paths are two
/// users writing into one directory, and neither can account for what the
/// other left there.
#[test]
fn two_hosts_have_two_sets_of_paths() {
    let (_first, _second, first, second) = two_hosts();
    assert_ne!(first.paths().home, second.paths().home);
    assert_ne!(first.paths().config_dir, second.paths().config_dir);
    assert_ne!(first.paths().data_dir, second.paths().data_dir);
    assert_ne!(first.paths().state_dir, second.paths().state_dir);
    assert_ne!(first.paths().cache_dir, second.paths().cache_dir);
    assert_ne!(first.paths().database, second.paths().database);
}

/// Two hosts have two project directories.
///
/// A host called `other` looks in `.other/skills`, not in a directory named
/// for somebody else.
#[test]
fn two_hosts_have_two_project_directories() {
    let (_first, _second, first, second) = two_hosts();
    assert_eq!(first.project_dir(), ".first");
    assert_eq!(second.project_dir(), ".second");
    assert_ne!(first.project_dir(), second.project_dir());
}

/// The identity travels with the tool context.
///
/// A tool that has to name something — a browser profile, a container, a
/// temporary directory — asks the host it is running under. If the context did
/// not carry one, the tool would have to reach for a global, and everything
/// above would be a promise rather than a fact.
#[test]
fn the_tool_context_carries_the_identity() {
    let (_first, _second, first, second) = two_hosts();
    let first = std::sync::Arc::new(first);
    let second = std::sync::Arc::new(second);

    let context = |identity: std::sync::Arc<Identity>| picogent_engine::tool::ToolContext {
        session_id: "ses_1".to_string(),
        message_id: "msg_1".to_string(),
        call_id: "call_1".to_string(),
        agent: picogent_engine::agent::Agent::fallback(),
        cwd: PathBuf::from("/w"),
        workspace_root: PathBuf::from("/w"),
        bus: picogent_engine::Bus::new(8),
        permissions: None,
        subagent: None,
        interaction: None,
        interrupt: None,
        shell: None,
        identity,
    };

    let one = context(std::sync::Arc::clone(&first));
    let two = context(std::sync::Arc::clone(&second));
    assert_eq!(one.identity.name(), "first");
    assert_eq!(two.identity.name(), "second");
}

/// The identity is carried, not looked up.
///
/// This is the shape of the guarantee: the value is in the thing that uses it.
/// A test that only checked `Identity::user_agent()` would pass even if every
/// caller read a global instead of the one they were given.
#[test]
fn the_identity_is_a_value_not_a_lookup() {
    let (_first, _second, first, second) = two_hosts();
    // Two copies of one identity are equal, and one identity is not equal to
    // another: there is no global to accidentally share.
    assert_eq!(first.clone(), first);
    assert_ne!(first, second);
}
