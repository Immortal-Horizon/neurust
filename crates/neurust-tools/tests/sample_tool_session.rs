use neurust_core::bus::Bus;
use neurust_core::catalog::Catalog;
use neurust_core::config::Config;
use neurust_core::identity::Identity;
use neurust_core::memory::{Memory, storage};
use neurust_core::permission::{Mode, Permissions};
use neurust_core::session::{CreateOptions, SessionManager};
use neurust_core::tool::{
    WorkspaceDirEntry, WorkspaceEntryKind, WorkspaceFs, WorkspaceFsAccess, WorkspaceFsProvider,
    WorkspaceMetadata, WorkspacePath,
};
use std::io;
use std::path::{Path, PathBuf};
use std::sync::Arc;

struct TempWorkspaceFs(PathBuf);

impl TempWorkspaceFs {
    fn resolve(&self, path: &WorkspacePath) -> PathBuf {
        self.0.join(path.as_path())
    }
}

impl WorkspaceFs for TempWorkspaceFs {
    fn metadata(&self, path: &WorkspacePath) -> io::Result<WorkspaceMetadata> {
        let metadata = std::fs::symlink_metadata(self.resolve(path))?;
        let kind = if metadata.file_type().is_symlink() {
            WorkspaceEntryKind::Symlink
        } else if metadata.is_dir() {
            WorkspaceEntryKind::Directory
        } else if metadata.is_file() {
            WorkspaceEntryKind::File
        } else {
            WorkspaceEntryKind::Other
        };
        Ok(WorkspaceMetadata { kind, len: metadata.len() })
    }

    fn read_file(&self, path: &WorkspacePath) -> io::Result<Vec<u8>> {
        std::fs::read(self.resolve(path))
    }

    fn read_dir(&self, path: &WorkspacePath) -> io::Result<Vec<WorkspaceDirEntry>> {
        std::fs::read_dir(self.resolve(path))?
            .map(|entry| {
                let entry = entry?;
                let name = entry.file_name();
                let relative = path.as_path().join(&name);
                let relative = WorkspacePath::new(relative)?;
                Ok(WorkspaceDirEntry { name, metadata: self.metadata(&relative)? })
            })
            .collect()
    }

    fn create_dir_all(&self, path: &WorkspacePath) -> io::Result<()> {
        std::fs::create_dir_all(self.resolve(path))
    }

    fn write_atomic(&self, path: &WorkspacePath, bytes: &[u8]) -> io::Result<()> {
        let destination = self.resolve(path);
        if let Some(parent) = destination.parent() {
            std::fs::create_dir_all(parent)?;
        }
        std::fs::write(destination, bytes)
    }

    fn remove_file(&self, path: &WorkspacePath) -> io::Result<()> {
        std::fs::remove_file(self.resolve(path))
    }

    fn rename(&self, from: &WorkspacePath, to: &WorkspacePath) -> io::Result<()> {
        std::fs::rename(self.resolve(from), self.resolve(to))
    }
}

impl WorkspaceFsProvider for TempWorkspaceFs {
    fn grant(
        &self,
        _session_id: &str,
        tool_name: &str,
        _input: &serde_json::Value,
        access: WorkspaceFsAccess,
    ) -> Result<Option<Arc<dyn WorkspaceFs>>, String> {
        let expected = match tool_name {
            "read" => WorkspaceFsAccess::Read,
            "write" => WorkspaceFsAccess::Write,
            _ => return Ok(None),
        };
        if access != expected {
            return Err(format!("unexpected workspace access for {tool_name}"));
        }
        Ok(Some(Arc::new(Self(self.0.clone()))))
    }
}

#[tokio::test]
async fn sample_write_tool_uses_the_session_manager_workspace_capability() {
    let workspace = tempfile::tempdir().unwrap();
    let config = Config::default();
    let memory = Arc::new(Memory::new());
    let storage = storage(&memory);
    let bus = Bus::with_log(32, Arc::clone(storage.log()));
    let permissions = Arc::new(Permissions::new(
        &config,
        "project",
        &workspace.path().to_string_lossy(),
        Mode::Bypass,
        bus.clone(),
        storage.permissions().clone(),
    ));
    let provider = neurust_providers::provider::registry::Registry::build(
        &config.provider_settings(),
        Catalog::bundled(),
        "neurust-test/1",
    );
    let manager = SessionManager::new(
        Arc::new(config),
        Arc::clone(&storage),
        bus,
        Arc::new(provider),
        Arc::new(neurust_tools::sample::builtin()),
        permissions,
        workspace.path().to_path_buf(),
        workspace.path().to_path_buf(),
        Arc::new(Identity::anonymous()),
    )
    .with_tool_workspace_fs_provider(Arc::new(TempWorkspaceFs(workspace.path().to_path_buf())));

    let session = manager
        .create(CreateOptions { id: Some("ses_sample_tools".into()), ..Default::default() })
        .await
        .unwrap();
    let result = manager
        .preflight_tool(
            &session.id,
            "write",
            serde_json::json!({"path":"generated.txt", "content":"written through session"}),
        )
        .await
        .unwrap();
    assert_eq!(result.tool_output.as_deref(), Some("Wrote 23 bytes to generated.txt"));

    assert_eq!(
        std::fs::read_to_string(Path::new(workspace.path()).join("generated.txt")).unwrap(),
        "written through session"
    );
    manager.shutdown().await;
}
