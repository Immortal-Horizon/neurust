//! Workspace filesystem operations for a Windows worker.
//!
//! The host must restrict this process to the admitted workspace roots using
//! its selected operating-system sandbox. The path checks here preserve the
//! same tool-level rules as the Unix descriptor implementation; they are not a
//! substitute for the host's OS sandbox boundary.

use neurust_core::tool::worker::ExternalWorkspaceRoot;
use neurust_core::tool::{
    WorkspaceDirEntry, WorkspaceEntryKind, WorkspaceFs, WorkspaceMetadata, WorkspacePath,
};
use std::fs::{self, File, OpenOptions};
use std::io::{self, Seek, SeekFrom, Write};
use std::path::{Component, Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};
use windows_sys::Win32::Foundation::HANDLE;
use windows_sys::Win32::Storage::FileSystem::{
    BY_HANDLE_FILE_INFORMATION, GetFileInformationByHandle,
};

static TEMP_SEQUENCE: AtomicU64 = AtomicU64::new(0);

#[derive(Clone, Debug)]
pub(crate) enum Rights {
    ReadOnly,
    ReadWrite,
    TargetWrite(WorkspacePath),
}

struct DirectoryWorkspaceFs {
    root: PathBuf,
    rights: Rights,
    sensitive_read_paths: Vec<WorkspacePath>,
    allow_hardlink_writes: bool,
}

impl DirectoryWorkspaceFs {
    fn open(
        root: &Path,
        workspace_origin: &Path,
        rights: Rights,
        sensitive_read_paths: Vec<WorkspacePath>,
        external_roots: &[ExternalWorkspaceRoot],
        allow_hardlink_writes: bool,
    ) -> io::Result<Self> {
        if !external_roots.is_empty() {
            return Err(io::Error::new(
                io::ErrorKind::Unsupported,
                "external workspace roots are not available in the Windows worker filesystem",
            ));
        }
        if !workspace_origin.is_absolute()
            || workspace_origin.components().any(|component| {
                !matches!(
                    component,
                    Component::Prefix(_) | Component::RootDir | Component::Normal(_)
                )
            })
        {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "workspace origin must be an absolute normalized path",
            ));
        }
        let root = root.canonicalize()?;
        if !root.is_dir() {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "workspace root is not a directory",
            ));
        }
        Ok(Self { root, rights, sensitive_read_paths, allow_hardlink_writes })
    }

    fn resolve_existing(&self, path: &WorkspacePath) -> io::Result<PathBuf> {
        let candidate = self.root.join(path.as_path());
        let resolved = candidate.canonicalize()?;
        if !resolved.starts_with(&self.root) {
            return Err(outside_workspace());
        }
        Ok(resolved)
    }

    fn resolve_for_create(&self, path: &WorkspacePath) -> io::Result<PathBuf> {
        let candidate = self.root.join(path.as_path());
        let parent = candidate
            .parent()
            .ok_or_else(|| {
                io::Error::new(io::ErrorKind::InvalidInput, "workspace path has no parent")
            })?
            .canonicalize()?;
        if !parent.starts_with(&self.root) {
            return Err(outside_workspace());
        }
        let name = candidate.file_name().ok_or_else(|| {
            io::Error::new(io::ErrorKind::InvalidInput, "workspace path has no file name")
        })?;
        let resolved = parent.join(name);
        match fs::symlink_metadata(&resolved) {
            Ok(_) => {
                let target = resolved.canonicalize()?;
                if !target.starts_with(&self.root) {
                    return Err(outside_workspace());
                }
                Ok(target)
            }
            Err(error) if error.kind() == io::ErrorKind::NotFound => Ok(resolved),
            Err(error) => Err(error),
        }
    }

    fn check_read(&self, requested: &WorkspacePath, resolved: &Path) -> io::Result<()> {
        let actual = resolved.strip_prefix(&self.root).map_err(|_| outside_workspace())?;
        let sensitive = neurust_core::tool::worker::sensitive_workspace_path(requested.as_path())
            || neurust_core::tool::worker::sensitive_workspace_path(actual);
        if sensitive && !self.sensitive_read_paths.iter().any(|approved| approved == requested) {
            return Err(io::Error::new(
                io::ErrorKind::PermissionDenied,
                "workspace capability hides common secret files",
            ));
        }
        Ok(())
    }

    fn check_not_sensitive_write(&self, path: &WorkspacePath, resolved: &Path) -> io::Result<()> {
        let sensitive = neurust_core::tool::worker::sensitive_workspace_path(path.as_path())
            || resolved
                .strip_prefix(&self.root)
                .is_ok_and(neurust_core::tool::worker::sensitive_workspace_path);
        if sensitive {
            return Err(io::Error::new(
                io::ErrorKind::PermissionDenied,
                "workspace capability does not permit writes to common secret files",
            ));
        }
        Ok(())
    }

    fn check_write(&self, path: &WorkspacePath) -> io::Result<()> {
        match &self.rights {
            Rights::ReadOnly => Err(io::Error::new(
                io::ErrorKind::PermissionDenied,
                "workspace capability is read-only",
            )),
            Rights::ReadWrite => Ok(()),
            Rights::TargetWrite(target) if target == path => Ok(()),
            Rights::TargetWrite(_) => Err(io::Error::new(
                io::ErrorKind::PermissionDenied,
                "workspace capability permits writes only to its admitted target",
            )),
        }
    }

    // `MetadataExt::number_of_links` is still nightly-only, so this function
    // uses the narrow Win32 handle query instead of depending on nightly Rust.
    #[allow(unsafe_code)]
    fn hard_link_count(file: &File) -> io::Result<u32> {
        use std::os::windows::io::AsRawHandle;

        let mut information = std::mem::MaybeUninit::<BY_HANDLE_FILE_INFORMATION>::uninit();
        // SAFETY: `file` owns a valid handle and the output pointer addresses
        // writable storage for the complete Windows file-information struct.
        if unsafe {
            GetFileInformationByHandle(file.as_raw_handle() as HANDLE, information.as_mut_ptr())
        } == 0
        {
            return Err(io::Error::last_os_error());
        }
        // SAFETY: GetFileInformationByHandle returned success and initialized
        // every field in the output structure.
        let information = unsafe { information.assume_init() };
        Ok(information.nNumberOfLinks)
    }

    fn check_hardlink_write(&self, path: &Path) -> io::Result<()> {
        if self.allow_hardlink_writes {
            return Ok(());
        }
        let file = File::open(path)?;
        if Self::hard_link_count(&file)? > 1 {
            return Err(io::Error::new(
                io::ErrorKind::PermissionDenied,
                "workspace capability blocks writes to hard-linked files",
            ));
        }
        Ok(())
    }

    fn check_link_target_inside(&self, path: &Path) -> io::Result<()> {
        match path.canonicalize() {
            Ok(resolved) if resolved.starts_with(&self.root) => Ok(()),
            Ok(_) => Err(outside_workspace()),
            Err(error) if error.kind() == io::ErrorKind::NotFound => Ok(()),
            Err(error) => Err(error),
        }
    }

    fn resolve_link_operation(&self, path: &WorkspacePath) -> io::Result<PathBuf> {
        let candidate = self.root.join(path.as_path());
        let parent = candidate
            .parent()
            .ok_or_else(|| {
                io::Error::new(io::ErrorKind::InvalidInput, "workspace path has no parent")
            })?
            .canonicalize()?;
        if !parent.starts_with(&self.root) {
            return Err(outside_workspace());
        }
        let name = candidate.file_name().ok_or_else(|| {
            io::Error::new(io::ErrorKind::InvalidInput, "workspace path has no file name")
        })?;
        let leaf = parent.join(name);
        let metadata = fs::symlink_metadata(&leaf)?;
        if metadata.file_type().is_symlink() {
            self.check_link_target_inside(&leaf)?;
        }
        Ok(leaf)
    }
}

impl WorkspaceFs for DirectoryWorkspaceFs {
    fn metadata(&self, path: &WorkspacePath) -> io::Result<WorkspaceMetadata> {
        let resolved = self.resolve_existing(path)?;
        self.check_read(path, &resolved)?;
        let metadata = fs::metadata(resolved)?;
        Ok(metadata_from(&metadata))
    }

    fn read_file(&self, path: &WorkspacePath) -> io::Result<Vec<u8>> {
        let resolved = self.resolve_existing(path)?;
        self.check_read(path, &resolved)?;
        let metadata = fs::metadata(&resolved)?;
        if !metadata.is_file() {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "workspace path is not a file",
            ));
        }
        fs::read(resolved)
    }

    fn read_dir(&self, path: &WorkspacePath) -> io::Result<Vec<WorkspaceDirEntry>> {
        let resolved = self.resolve_existing(path)?;
        self.check_read(path, &resolved)?;
        let mut entries = Vec::new();
        for entry in fs::read_dir(resolved)? {
            let entry = entry?;
            let name = entry.file_name();
            let relative = path.as_path().join(&name);
            let relative = WorkspacePath::new(relative)?;
            if neurust_core::tool::worker::sensitive_workspace_path(relative.as_path()) {
                continue;
            }
            let metadata = fs::symlink_metadata(entry.path())?;
            let kind = if metadata.file_type().is_symlink() {
                WorkspaceEntryKind::Symlink
            } else if metadata.is_dir() {
                WorkspaceEntryKind::Directory
            } else if metadata.is_file() {
                let target = entry.path().canonicalize()?;
                if !target.starts_with(&self.root) {
                    continue;
                }
                WorkspaceEntryKind::File
            } else {
                WorkspaceEntryKind::Other
            };
            entries.push(WorkspaceDirEntry {
                name,
                metadata: WorkspaceMetadata { kind, len: metadata.len() },
            });
        }
        entries.sort_by(|left, right| left.name.cmp(&right.name));
        Ok(entries)
    }

    fn create_dir_all(&self, path: &WorkspacePath) -> io::Result<()> {
        self.check_write(path)?;
        let mut current = self.root.clone();
        for component in path.as_path().components() {
            let Component::Normal(name) = component else {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidInput,
                    "invalid workspace path component",
                ));
            };
            let next = current.join(name);
            let relative = WorkspacePath::new(
                next.strip_prefix(&self.root).map_err(|_| outside_workspace())?,
            )?;
            let resolved = match next.canonicalize() {
                Ok(resolved) => resolved,
                Err(error) if error.kind() == io::ErrorKind::NotFound => {
                    self.check_not_sensitive_write(&relative, &next)?;
                    fs::create_dir(&next)?;
                    next.canonicalize()?
                }
                Err(error) => return Err(error),
            };
            if !resolved.starts_with(&self.root) || !resolved.is_dir() {
                return Err(outside_workspace());
            }
            self.check_not_sensitive_write(&relative, &resolved)?;
            current = resolved;
        }
        Ok(())
    }

    fn write_atomic(&self, path: &WorkspacePath, bytes: &[u8]) -> io::Result<()> {
        self.check_write(path)?;
        let resolved = self.resolve_for_create(path)?;
        self.check_not_sensitive_write(path, &resolved)?;
        if resolved.exists() {
            if !resolved.is_file() {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidInput,
                    "workspace target is not a file",
                ));
            }
            let mut existing = OpenOptions::new().read(true).write(true).open(&resolved)?;
            let link_count = Self::hard_link_count(&existing)?;
            if link_count > 1 {
                if !self.allow_hardlink_writes {
                    return Err(io::Error::new(
                        io::ErrorKind::PermissionDenied,
                        "workspace capability blocks writes to hard-linked files",
                    ));
                }
                existing.set_len(0)?;
                existing.seek(SeekFrom::Start(0))?;
                existing.write_all(bytes)?;
                existing.sync_all()?;
                return Ok(());
            }
        }
        let parent = resolved.parent().ok_or_else(|| {
            io::Error::new(io::ErrorKind::InvalidInput, "workspace target has no parent")
        })?;
        let mut temporary = None;
        for _ in 0..32 {
            let sequence = TEMP_SEQUENCE.fetch_add(1, Ordering::Relaxed);
            let candidate = parent.join(format!(".neurust-tmp-{}-{sequence}", std::process::id()));
            match OpenOptions::new().write(true).create_new(true).open(&candidate) {
                Ok(file) => {
                    temporary = Some((candidate, file));
                    break;
                }
                Err(error) if error.kind() == io::ErrorKind::AlreadyExists => continue,
                Err(error) => return Err(error),
            }
        }
        let Some((temporary_path, mut file)) = temporary else {
            return Err(io::Error::new(
                io::ErrorKind::AlreadyExists,
                "could not allocate a unique workspace temporary file",
            ));
        };
        let write_result = file.write_all(bytes).and_then(|()| file.sync_all());
        drop(file);
        if let Err(error) = write_result {
            let _ = fs::remove_file(&temporary_path);
            return Err(error);
        }
        if let Err(error) = fs::rename(&temporary_path, &resolved) {
            let _ = fs::remove_file(&temporary_path);
            return Err(error);
        }
        Ok(())
    }

    fn remove_file(&self, path: &WorkspacePath) -> io::Result<()> {
        self.check_write(path)?;
        let resolved = self.resolve_link_operation(path)?;
        let target = resolved.canonicalize()?;
        self.check_not_sensitive_write(path, &target)?;
        self.check_hardlink_write(&resolved)?;
        fs::remove_file(resolved)
    }

    fn rename(&self, from: &WorkspacePath, to: &WorkspacePath) -> io::Result<()> {
        self.check_write(from)?;
        self.check_write(to)?;
        let source = self.resolve_link_operation(from)?;
        let destination = self.resolve_link_operation(to).or_else(|error| {
            if error.kind() == io::ErrorKind::NotFound {
                self.resolve_for_create(to)
            } else {
                Err(error)
            }
        })?;
        self.check_not_sensitive_write(from, &source.canonicalize()?)?;
        let destination_target = match destination.canonicalize() {
            Ok(target) => target,
            Err(error) if error.kind() == io::ErrorKind::NotFound => destination.clone(),
            Err(error) => return Err(error),
        };
        self.check_not_sensitive_write(to, &destination_target)?;
        self.check_hardlink_write(&source)?;
        if destination.exists() {
            self.check_hardlink_write(&destination)?;
        }
        fs::rename(source, destination)
    }
}

fn metadata_from(metadata: &fs::Metadata) -> WorkspaceMetadata {
    let kind = if metadata.is_dir() {
        WorkspaceEntryKind::Directory
    } else if metadata.is_file() {
        WorkspaceEntryKind::File
    } else {
        WorkspaceEntryKind::Other
    };
    WorkspaceMetadata { kind, len: metadata.len() }
}

fn outside_workspace() -> io::Error {
    io::Error::new(
        io::ErrorKind::PermissionDenied,
        "workspace path resolves outside its capability root",
    )
}

pub(crate) fn open_with_roots(
    root: &Path,
    workspace_origin: &Path,
    rights: Rights,
    sensitive_read_paths: Vec<WorkspacePath>,
    external_roots: Vec<ExternalWorkspaceRoot>,
    allow_hardlink_writes: bool,
) -> io::Result<Arc<dyn WorkspaceFs>> {
    Ok(Arc::new(DirectoryWorkspaceFs::open(
        root,
        workspace_origin,
        rights,
        sensitive_read_paths,
        &external_roots,
        allow_hardlink_writes,
    )?))
}

pub fn open_read_only_workspace_fs(root: &Path) -> io::Result<Arc<dyn WorkspaceFs>> {
    let origin = root.canonicalize()?;
    open_with_roots(&origin, &origin, Rights::ReadOnly, Vec::new(), Vec::new(), false)
}

pub fn open_workspace_fs(
    root: &Path,
    workspace_origin: &Path,
    access: neurust_core::tool::worker::WorkspaceAccess,
    target: Option<WorkspacePath>,
    sensitive_read_paths: Vec<WorkspacePath>,
    external_roots: Vec<ExternalWorkspaceRoot>,
    allow_hardlink_writes: bool,
) -> io::Result<Arc<dyn WorkspaceFs>> {
    let rights = match (access, target) {
        (neurust_core::tool::worker::WorkspaceAccess::None, _) => {
            return Err(io::Error::new(
                io::ErrorKind::PermissionDenied,
                "workspace access is disabled",
            ));
        }
        (neurust_core::tool::worker::WorkspaceAccess::ReadOnly, None) => Rights::ReadOnly,
        (neurust_core::tool::worker::WorkspaceAccess::ReadWrite, None) => Rights::ReadWrite,
        (neurust_core::tool::worker::WorkspaceAccess::TargetWrite, Some(target)) => {
            Rights::TargetWrite(target)
        }
        (neurust_core::tool::worker::WorkspaceAccess::TargetWrite, None) => {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "target-write access requires a target path",
            ));
        }
        (_, Some(_)) => {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "a target path is valid only for target-write access",
            ));
        }
    };

    open_with_roots(
        root,
        workspace_origin,
        rights,
        sensitive_read_paths,
        external_roots,
        allow_hardlink_writes,
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    fn path(value: &str) -> WorkspacePath {
        WorkspacePath::new(value).expect("normalized workspace path")
    }

    #[test]
    fn read_only_workspace_hides_secret_files_and_outside_paths() {
        let parent = tempfile::tempdir().expect("parent");
        let workspace = parent.path().join("workspace");
        fs::create_dir(&workspace).expect("workspace");
        fs::write(workspace.join("visible.txt"), b"visible").expect("visible file");
        fs::write(workspace.join(".env"), b"token=secret").expect("secret file");
        fs::create_dir_all(workspace.join(".gnupg/private-keys-v1.d"))
            .expect("private key directory");
        fs::write(workspace.join(".gnupg/private-keys-v1.d/key"), b"private key")
            .expect("GnuPG private key");
        fs::create_dir(workspace.join(".azure")).expect("Azure credential directory");
        fs::write(workspace.join(".azure/accessTokens.json"), b"access token")
            .expect("Azure access token cache");
        fs::create_dir_all(workspace.join(".aws/sso/cache")).expect("AWS SSO cache directory");
        fs::write(workspace.join(".aws/sso/cache/token.json"), b"refresh token")
            .expect("AWS SSO token cache");
        fs::write(parent.path().join("outside.txt"), b"outside").expect("outside file");
        let capability = open_read_only_workspace_fs(&workspace).expect("workspace capability");

        assert_eq!(capability.read_file(&path("visible.txt")).unwrap(), b"visible");
        assert_eq!(
            capability.read_file(&path(".env")).unwrap_err().kind(),
            io::ErrorKind::PermissionDenied
        );
        for secret in [
            ".gnupg/private-keys-v1.d/key",
            ".azure/accessTokens.json",
            ".aws/sso/cache/token.json",
        ] {
            assert_eq!(
                capability.read_file(&path(secret)).unwrap_err().kind(),
                io::ErrorKind::PermissionDenied,
                "secret path {secret} remains hidden",
            );
        }
        let entries = capability.read_dir(&path(".")).unwrap();
        assert!(entries.iter().any(|entry| entry.name == ".azure"));
        assert!(!entries.iter().any(|entry| entry.name == ".gnupg"));
        assert!(capability.read_dir(&path(".azure")).unwrap().is_empty());
        assert!(WorkspacePath::new("../outside.txt").is_err());
    }

    #[test]
    fn writes_are_atomic_scoped_and_reject_hard_links() {
        let fixture = tempfile::tempdir().expect("fixture");
        let workspace = fixture.path().join("workspace");
        fs::create_dir(&workspace).expect("workspace");
        fs::write(workspace.join("file.txt"), b"before").expect("file");
        fs::write(workspace.join("ordinary.txt"), b"old").expect("ordinary file");
        let outside = fixture.path().join("outside-hardlink.txt");
        fs::hard_link(workspace.join("file.txt"), &outside).expect("hard link");
        let capability = open_with_roots(
            &workspace,
            &workspace,
            Rights::ReadWrite,
            Vec::new(),
            Vec::new(),
            false,
        )
        .expect("workspace capability");

        assert_eq!(
            capability.write_atomic(&path("file.txt"), b"after").unwrap_err().kind(),
            io::ErrorKind::PermissionDenied
        );
        assert_eq!(fs::read(&outside).unwrap(), b"before");
        capability.write_atomic(&path("ordinary.txt"), b"new").unwrap();
        assert_eq!(fs::read(workspace.join("ordinary.txt")).unwrap(), b"new");
        assert!(capability.create_dir_all(&path("nested")).is_ok());
        capability.write_atomic(&path("nested/new.txt"), b"created").unwrap();
        assert_eq!(fs::read(workspace.join("nested/new.txt")).unwrap(), b"created");

        let override_capability = open_with_roots(
            &workspace,
            &workspace,
            Rights::ReadWrite,
            Vec::new(),
            Vec::new(),
            true,
        )
        .expect("explicit hard-link override");
        override_capability.write_atomic(&path("file.txt"), b"approved").unwrap();
        assert_eq!(fs::read(&outside).unwrap(), b"approved");
    }

    #[test]
    fn exact_sensitive_read_grant_does_not_grant_other_secrets() {
        let workspace = tempfile::tempdir().expect("workspace");
        fs::write(workspace.path().join(".env"), b"token=secret").expect("secret file");
        fs::create_dir(workspace.path().join(".ssh")).expect("secret directory");
        fs::write(workspace.path().join(".ssh/id_ed25519"), b"private key").expect("key");
        let origin = workspace.path().canonicalize().unwrap();
        let capability = open_with_roots(
            &origin,
            &origin,
            Rights::ReadOnly,
            vec![path(".env")],
            Vec::new(),
            false,
        )
        .expect("workspace capability");

        assert_eq!(capability.read_file(&path(".env")).unwrap(), b"token=secret");
        assert_eq!(
            capability.read_file(&path(".ssh/id_ed25519")).unwrap_err().kind(),
            io::ErrorKind::PermissionDenied
        );
    }

    #[test]
    fn external_symlink_targets_are_denied_when_the_platform_allows_symlink_creation() {
        let parent = tempfile::tempdir().expect("parent");
        let workspace = parent.path().join("workspace");
        fs::create_dir(&workspace).expect("workspace");
        let outside = parent.path().join("outside.txt");
        fs::write(&outside, b"outside").expect("outside file");
        let link = workspace.join("outside-link.txt");
        if let Err(error) = std::os::windows::fs::symlink_file(&outside, &link) {
            if matches!(error.kind(), io::ErrorKind::PermissionDenied | io::ErrorKind::Unsupported)
                || error.raw_os_error() == Some(1314)
            {
                return;
            }
            panic!("cannot create symlink fixture: {error}");
        }
        let capability = open_read_only_workspace_fs(&workspace).expect("workspace capability");
        assert_eq!(
            capability.read_file(&path("outside-link.txt")).unwrap_err().kind(),
            io::ErrorKind::PermissionDenied
        );
    }
}
