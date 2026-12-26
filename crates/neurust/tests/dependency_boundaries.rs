use serde_json::Value;
use std::collections::BTreeSet;
use std::path::PathBuf;
use std::process::Command;

fn workspace_root() -> PathBuf {
    let manifest_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    let mut current = manifest_dir.as_path();
    loop {
        if current.join("Cargo.toml").is_file()
            && current.join("crates/neurust-core/Cargo.toml").is_file()
        {
            return current.to_path_buf();
        }
        current = current
            .parent()
            .unwrap_or_else(|| panic!("no Neurust workspace above {}", manifest_dir.display()));
    }
}

fn workspace_dependencies() -> Value {
    let output = Command::new(env!("CARGO"))
        .current_dir(workspace_root())
        .args(["metadata", "--format-version", "1", "--no-deps"])
        .output()
        .expect("cargo metadata runs");
    assert!(
        output.status.success(),
        "cargo metadata failed: {}",
        String::from_utf8_lossy(&output.stderr)
    );
    serde_json::from_slice(&output.stdout).expect("cargo metadata is JSON")
}

fn resolved_workspace() -> Value {
    let output = Command::new(env!("CARGO"))
        .current_dir(workspace_root())
        .args(["metadata", "--format-version", "1", "--locked"])
        .output()
        .expect("resolved cargo metadata runs");
    assert!(
        output.status.success(),
        "resolved cargo metadata failed: {}",
        String::from_utf8_lossy(&output.stderr)
    );
    serde_json::from_slice(&output.stdout).expect("resolved cargo metadata is JSON")
}

fn transitive_dependencies(metadata: &Value, root_name: &str) -> BTreeSet<String> {
    let packages = metadata["packages"].as_array().expect("packages are present");
    let names: std::collections::HashMap<String, String> = packages
        .iter()
        .map(|package| {
            (
                package["id"].as_str().expect("package id is a string").to_owned(),
                package["name"].as_str().expect("package name is a string").to_owned(),
            )
        })
        .collect();
    let root = packages
        .iter()
        .find(|package| package["name"] == root_name)
        .unwrap_or_else(|| panic!("workspace has no {root_name} package"))["id"]
        .as_str()
        .expect("root package id is a string")
        .to_owned();
    let nodes: std::collections::HashMap<String, Vec<String>> = metadata["resolve"]["nodes"]
        .as_array()
        .expect("resolved dependency nodes are present")
        .iter()
        .map(|node| {
            let id = node["id"].as_str().expect("node id is a string").to_owned();
            let dependencies = node["deps"]
                .as_array()
                .expect("node dependencies are present")
                .iter()
                .map(|dependency| {
                    dependency["pkg"].as_str().expect("dependency id is a string").to_owned()
                })
                .collect();
            (id, dependencies)
        })
        .collect();

    let mut pending = vec![root];
    let mut visited = BTreeSet::new();
    let mut result = BTreeSet::new();
    while let Some(id) = pending.pop() {
        if !visited.insert(id.clone()) {
            continue;
        }
        if let Some(name) = names.get(&id) {
            result.insert(name.clone());
        }
        pending.extend(nodes.get(&id).into_iter().flatten().cloned());
    }
    result.remove(root_name);
    result
}

fn dependencies(metadata: &Value, package_name: &str) -> BTreeSet<String> {
    metadata["packages"]
        .as_array()
        .unwrap()
        .iter()
        .find(|package| package["name"] == package_name)
        .unwrap_or_else(|| panic!("workspace has no {package_name} package"))["dependencies"]
        .as_array()
        .unwrap()
        .iter()
        .filter(|dependency| dependency["kind"].is_null())
        .map(|dependency| dependency["name"].as_str().unwrap().to_owned())
        .collect()
}

#[test]
fn engine_does_not_depend_on_storage_tools_or_provider_adapters() {
    let metadata = workspace_dependencies();
    let dependencies = dependencies(&metadata, "neurust-core");
    for forbidden in [
        "neurust-store",
        "neurust-tools",
        "neurust-providers",
        "neurust-mcp",
        "neurust-shell",
        "globset",
        "ignore",
        "reqwest",
    ] {
        assert!(!dependencies.contains(forbidden), "neurust-core depends on {forbidden}");
    }
    let tokio = metadata["packages"]
        .as_array()
        .unwrap()
        .iter()
        .find(|package| package["name"] == "neurust-core")
        .unwrap()["dependencies"]
        .as_array()
        .unwrap()
        .iter()
        .find(|dependency| dependency["name"] == "tokio")
        .expect("core uses Tokio");
    assert!(
        !tokio["features"].as_array().unwrap().iter().any(|feature| feature == "process"),
        "process support belongs to the optional shell crate"
    );
    let core_source =
        std::fs::read_to_string(workspace_root().join("crates/neurust-core/src/lib.rs"))
            .expect("core crate root is readable");
    for internal in ["retry", "spill", "util"] {
        assert!(
            core_source.contains(&format!("mod {internal};")),
            "{internal} should remain an implementation detail"
        );
        assert!(
            !core_source.contains(&format!("pub mod {internal};")),
            "{internal} must not be exposed as a public module"
        );
    }
}

#[test]
fn protocol_is_independent_and_providers_do_not_pull_in_the_engine() {
    let metadata = workspace_dependencies();
    let protocol = dependencies(&metadata, "neurust-protocol");
    for forbidden in ["neurust-core", "reqwest", "neurust-store"] {
        assert!(!protocol.contains(forbidden), "neurust-protocol depends on {forbidden}");
    }
    let providers = dependencies(&metadata, "neurust-providers");
    assert!(!providers.contains("neurust-core"), "neurust-providers depends on the agent engine");
    assert!(providers.contains("neurust-protocol"));
    let mcp = dependencies(&metadata, "neurust-mcp");
    assert!(mcp.contains("neurust-core"));
}

#[test]
fn instruction_file_io_is_owned_by_the_optional_workspace_adapter() {
    let core_instructions =
        std::fs::read_to_string(workspace_root().join("crates/neurust-core/src/instructions.rs"))
            .expect("core instruction module is readable");
    for host_io in ["std::fs::", "std::io::Read", "canonicalize(", "WalkBuilder"] {
        assert!(
            !core_instructions.contains(host_io),
            "core instruction values must not perform filesystem discovery: {host_io}"
        );
    }
    let adapter =
        std::fs::read_to_string(workspace_root().join("crates/neurust-workspace/src/lib.rs"))
            .expect("workspace adapter is readable");
    assert!(adapter.contains("discover_configured_instructions"));
    assert!(adapter.contains("expand_instruction_imports"));
}

#[test]
fn facade_optional_features_do_not_make_storage_or_tools_mandatory() {
    let metadata = workspace_dependencies();
    let facade = metadata["packages"]
        .as_array()
        .unwrap()
        .iter()
        .find(|package| package["name"] == "neurust")
        .unwrap();
    for optional in [
        "neurust-store",
        "neurust-tools",
        "neurust-mcp",
        "neurust-providers",
        "neurust-shell",
        "neurust-worker",
    ] {
        let dependency = facade["dependencies"]
            .as_array()
            .unwrap()
            .iter()
            .find(|dependency| dependency["name"] == optional)
            .unwrap_or_else(|| panic!("neurust facade has no {optional} feature"));
        assert_eq!(dependency["optional"], true, "{optional} must be optional");
    }
}

#[test]
fn resolved_graph_keeps_worker_networking_out_of_core() {
    let metadata = resolved_workspace();
    let core = transitive_dependencies(&metadata, "neurust-core");
    for forbidden in ["neurust-worker", "neurust-providers", "neurust-store", "reqwest"] {
        assert!(!core.contains(forbidden), "resolved neurust-core graph includes {forbidden}");
    }
    let worker = transitive_dependencies(&metadata, "neurust-worker");
    assert!(worker.contains("neurust-core"), "worker adapter consumes the core contracts");
    let protocol = transitive_dependencies(&metadata, "neurust-protocol");
    assert!(!protocol.contains("neurust-core"), "protocol stays below core in the graph");
}

#[test]
fn standalone_consumer_examples_cover_the_feature_compositions() {
    let root = workspace_root().join("examples/consumers");
    for name in [
        "provider-only",
        "protocol-only",
        "agent-no-providers",
        "agent-no-sqlite",
        "agent-no-workspace",
        "sqlite-no-shell-jobs",
        "mcp-no-providers",
        "complete",
    ] {
        assert!(root.join(name).join("Cargo.toml").is_file(), "missing consumer {name}");
        assert!(root.join(name).join("src/main.rs").is_file(), "missing entry point for {name}");
    }
}
