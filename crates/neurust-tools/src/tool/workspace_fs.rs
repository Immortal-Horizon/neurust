#[cfg(unix)]
use neurust::tool::{
    WorkspaceDirEntry, WorkspaceEntryKind, WorkspaceFs, WorkspaceMetadata, WorkspacePath,
};
#[cfg(unix)]
use std::io;
#[cfg(unix)]
use std::path::Path;
#[cfg(unix)]
use std::sync::Arc;

#[cfg(unix)]
#[derive(Clone, Debug)]
pub(crate) enum Rights {
    ReadOnly,
    ReadWrite,
    TargetWrite(WorkspacePath),
}

#[cfg(unix)]
mod unix {
    use super::*;
    use std::ffi::{CStr, CString, OsStr};
    use std::fs::File;
    use std::io::{Read, Write};
    use std::os::fd::{AsRawFd, FromRawFd};
    use std::os::unix::ffi::{OsStrExt, OsStringExt};
    use std::path::Component;
    use std::sync::atomic::{AtomicU64, Ordering};
    use std::{collections::VecDeque, ffi::OsString};

    static TEMP_SEQUENCE: AtomicU64 = AtomicU64::new(0);

    pub(crate) struct DirectoryWorkspaceFs {
        root: File,
        visible_root: std::path::PathBuf,
        workspace_origin: std::path::PathBuf,
        rights: Rights,
        sensitive_read_paths: Vec<WorkspacePath>,
        external_roots: Vec<neurust::tool::worker::ExternalWorkspaceRoot>,
    }

    impl DirectoryWorkspaceFs {
        pub(crate) fn open(
            root: &Path,
            workspace_origin: &Path,
            rights: Rights,
            sensitive_read_paths: Vec<WorkspacePath>,
            external_roots: Vec<neurust::tool::worker::ExternalWorkspaceRoot>,
        ) -> io::Result<Self> {
            use std::os::unix::fs::OpenOptionsExt;

            let visible_root = root.to_path_buf();
            let root = std::fs::OpenOptions::new()
                .read(true)
                .custom_flags(libc::O_CLOEXEC | libc::O_DIRECTORY | libc::O_NOFOLLOW)
                .open(root)?;
            if !root.metadata()?.is_dir() {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidInput,
                    "workspace root is not a directory",
                ));
            }
            if !workspace_origin.is_absolute()
                || workspace_origin.components().any(|component| {
                    !matches!(component, Component::RootDir | Component::Normal(_))
                })
            {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidInput,
                    "workspace origin must be an absolute normalized path",
                ));
            }
            Ok(Self {
                root,
                visible_root,
                workspace_origin: workspace_origin.to_path_buf(),
                rights,
                sensitive_read_paths,
                external_roots,
            })
        }

        fn check_read(&self, path: &WorkspacePath) -> io::Result<()> {
            if neurust::tool::worker::sensitive_workspace_path(path.as_path())
                && !self.sensitive_read_paths.iter().any(|approved| approved == path)
            {
                return Err(io::Error::new(
                    io::ErrorKind::PermissionDenied,
                    "workspace capability hides common secret files",
                ));
            }
            Ok(())
        }

        fn check_not_sensitive_write(&self, path: &WorkspacePath) -> io::Result<()> {
            if neurust::tool::worker::sensitive_workspace_path(path.as_path()) {
                return Err(io::Error::new(
                    io::ErrorKind::PermissionDenied,
                    "workspace capability does not permit writes to common secret files",
                ));
            }
            Ok(())
        }

        fn is_exact_external_file(&self, path: &WorkspacePath) -> bool {
            self.external_roots.iter().any(|root| root.exact_file && root.alias == path.as_path())
        }

        fn resolves_to_exact_external_file(&self, path: &WorkspacePath) -> io::Result<bool> {
            if self.is_exact_external_file(path) {
                return Ok(true);
            }
            match self.resolve_internal_path(path, true) {
                Ok(resolved) => Ok(self.is_exact_external_file(&resolved)),
                Err(error) if error.kind() == io::ErrorKind::NotFound => Ok(false),
                Err(error) => Err(error),
            }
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

        fn open_directory_physical(&self, path: &WorkspacePath) -> io::Result<File> {
            let dot = c_name(OsStr::new("."))?;
            let root_fd = unsafe {
                libc::openat(
                    self.root.as_raw_fd(),
                    dot.as_ptr(),
                    libc::O_RDONLY | libc::O_CLOEXEC | libc::O_DIRECTORY | libc::O_NOFOLLOW,
                )
            };
            if root_fd < 0 {
                return Err(io::Error::last_os_error());
            }
            let mut current = unsafe { File::from_raw_fd(root_fd) };
            for component in path.as_path().components() {
                let Component::Normal(name) = component else {
                    return Err(io::Error::new(
                        io::ErrorKind::InvalidInput,
                        "invalid workspace path component",
                    ));
                };
                let name = c_name(name)?;
                let fd = unsafe {
                    libc::openat(
                        current.as_raw_fd(),
                        name.as_ptr(),
                        libc::O_RDONLY | libc::O_CLOEXEC | libc::O_DIRECTORY | libc::O_NOFOLLOW,
                    )
                };
                if fd < 0 {
                    return Err(io::Error::last_os_error());
                }
                current = unsafe { File::from_raw_fd(fd) };
            }
            Ok(current)
        }

        fn resolve_internal_path(
            &self,
            path: &WorkspacePath,
            follow_final: bool,
        ) -> io::Result<WorkspacePath> {
            const MAX_SYMLINKS: usize = 40;

            let mut pending = VecDeque::new();
            for component in path.as_path().components() {
                let Component::Normal(name) = component else {
                    return Err(io::Error::new(
                        io::ErrorKind::InvalidInput,
                        "invalid workspace path component",
                    ));
                };
                pending.push_back(name.to_os_string());
            }

            let mut resolved = std::path::PathBuf::new();
            let mut followed_symlinks = 0;
            while let Some(component) = pending.pop_front() {
                if component == OsStr::new(".") {
                    continue;
                }
                if component == OsStr::new("..") {
                    if !resolved.pop() {
                        return Err(io::Error::new(
                            io::ErrorKind::PermissionDenied,
                            "workspace symlink escapes its granted root",
                        ));
                    }
                    continue;
                }

                let parent_path = WorkspacePath::new(&resolved)?;
                let parent = self.open_directory_physical(&parent_path)?;
                let name = c_name(&component)?;
                let entry = Self::metadata_at(&parent, &name)?;
                if entry.kind == WorkspaceEntryKind::Symlink
                    && (follow_final || !pending.is_empty())
                {
                    followed_symlinks += 1;
                    if followed_symlinks > MAX_SYMLINKS {
                        return Err(io::Error::new(
                            io::ErrorKind::InvalidInput,
                            "workspace symlink resolution exceeded its limit",
                        ));
                    }
                    let link_target = Self::read_symlink_at(&parent, &name)?;
                    let absolute_target = if link_target.is_absolute() {
                        Self::normalize_absolute_path(&link_target)?
                    } else {
                        Self::normalize_absolute_path(
                            &self.workspace_origin.join(&resolved).join(link_target),
                        )?
                    };
                    let (root, relative) = if let Ok(relative) =
                        absolute_target.strip_prefix(&self.workspace_origin)
                    {
                        (Path::new(""), relative.to_path_buf())
                    } else if let Ok(relative) = absolute_target.strip_prefix(&self.visible_root) {
                        (Path::new(""), relative.to_path_buf())
                    } else if let Some((root, relative)) =
                        self.external_roots.iter().find_map(|root| {
                            let relative = absolute_target.strip_prefix(&root.origin).ok()?;
                            if root.exact_file && !relative.as_os_str().is_empty() {
                                return None;
                            }
                            Some((root.alias.as_path(), relative.to_path_buf()))
                        })
                    {
                        (root, relative)
                    } else {
                        return Err(io::Error::new(
                            io::ErrorKind::PermissionDenied,
                            "workspace symlink target requires a separate approved root",
                        ));
                    };
                    resolved.clear();
                    resolved.push(root);
                    let target = relative;
                    let mut target_components = Vec::new();
                    for target_component in target.components() {
                        match target_component {
                            Component::CurDir => target_components.push(OsString::from(".")),
                            Component::ParentDir => target_components.push(OsString::from("..")),
                            Component::Normal(name) => target_components.push(name.to_os_string()),
                            Component::RootDir | Component::Prefix(_) => {
                                return Err(io::Error::new(
                                    io::ErrorKind::PermissionDenied,
                                    "workspace symlink target requires a separate approved root",
                                ));
                            }
                        }
                    }
                    for target_component in target_components.into_iter().rev() {
                        pending.push_front(target_component);
                    }
                    continue;
                }

                if !pending.is_empty() && entry.kind != WorkspaceEntryKind::Directory {
                    return Err(io::Error::from(io::ErrorKind::NotADirectory));
                }
                resolved.push(component);
            }
            WorkspacePath::new(resolved)
        }

        fn parent_and_name(&self, path: &WorkspacePath) -> io::Result<(File, CString)> {
            let parent = path
                .as_path()
                .parent()
                .filter(|parent| !parent.as_os_str().is_empty())
                .unwrap_or_else(|| Path::new("."));
            let name = path.as_path().file_name().ok_or_else(|| {
                io::Error::new(
                    io::ErrorKind::InvalidInput,
                    "workspace operation requires a file path",
                )
            })?;
            let parent = WorkspacePath::new(parent)?;
            let resolved_parent = self.resolve_internal_path(&parent, true)?;
            Ok((self.open_directory_physical(&resolved_parent)?, c_name(name)?))
        }

        fn metadata_at(parent: &File, name: &CStr) -> io::Result<WorkspaceMetadata> {
            let mut stat = std::mem::MaybeUninit::<libc::stat>::uninit();
            let result = unsafe {
                libc::fstatat(
                    parent.as_raw_fd(),
                    name.as_ptr(),
                    stat.as_mut_ptr(),
                    libc::AT_SYMLINK_NOFOLLOW,
                )
            };
            if result != 0 {
                return Err(io::Error::last_os_error());
            }
            metadata(unsafe { stat.assume_init() })
        }

        fn read_symlink_at(parent: &File, name: &CStr) -> io::Result<std::path::PathBuf> {
            const MAX_LINK_BYTES: usize = 64 * 1024;
            let mut capacity = 256;
            loop {
                let mut buffer = vec![0_u8; capacity];
                let length = unsafe {
                    libc::readlinkat(
                        parent.as_raw_fd(),
                        name.as_ptr(),
                        buffer.as_mut_ptr().cast(),
                        buffer.len(),
                    )
                };
                if length < 0 {
                    return Err(io::Error::last_os_error());
                }
                let length = length as usize;
                if length < buffer.len() {
                    buffer.truncate(length);
                    return Ok(std::path::PathBuf::from(OsString::from_vec(buffer)));
                }
                if capacity >= MAX_LINK_BYTES {
                    return Err(io::Error::new(
                        io::ErrorKind::InvalidData,
                        "workspace symlink target exceeds the supported size",
                    ));
                }
                capacity = (capacity * 2).min(MAX_LINK_BYTES);
            }
        }

        fn normalize_absolute_path(path: &Path) -> io::Result<std::path::PathBuf> {
            let mut normalized = std::path::PathBuf::new();
            for component in path.components() {
                match component {
                    Component::RootDir => normalized.push(component.as_os_str()),
                    Component::Normal(name) => normalized.push(name),
                    Component::CurDir => {}
                    Component::ParentDir if normalized.pop() => {}
                    Component::ParentDir | Component::Prefix(_) => {
                        return Err(io::Error::new(
                            io::ErrorKind::PermissionDenied,
                            "workspace symlink target escapes the filesystem root",
                        ));
                    }
                }
            }
            if !normalized.is_absolute() {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidInput,
                    "absolute workspace symlink target is malformed",
                ));
            }
            Ok(normalized)
        }

        fn open_file(&self, path: &WorkspacePath) -> io::Result<File> {
            let resolved = self.resolve_internal_path(path, true)?;
            let (parent, name) = self.parent_and_name(&resolved)?;
            let fd = unsafe {
                libc::openat(
                    parent.as_raw_fd(),
                    name.as_ptr(),
                    libc::O_RDONLY | libc::O_CLOEXEC | libc::O_NOFOLLOW | libc::O_NONBLOCK,
                )
            };
            if fd < 0 {
                return Err(io::Error::last_os_error());
            }
            let file = unsafe { File::from_raw_fd(fd) };
            if !file.metadata()?.is_file() {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidInput,
                    "workspace entry is not a regular file",
                ));
            }
            Ok(file)
        }

        fn create_directory(parent: &File, name: &CStr) -> io::Result<()> {
            let result = unsafe { libc::mkdirat(parent.as_raw_fd(), name.as_ptr(), 0o700) };
            if result == 0 {
                Ok(())
            } else {
                let error = io::Error::last_os_error();
                if error.kind() == io::ErrorKind::AlreadyExists { Ok(()) } else { Err(error) }
            }
        }

        fn open_or_create_directory(parent: &File, name: &CStr) -> io::Result<File> {
            let open = || unsafe {
                libc::openat(
                    parent.as_raw_fd(),
                    name.as_ptr(),
                    libc::O_RDONLY | libc::O_CLOEXEC | libc::O_DIRECTORY | libc::O_NOFOLLOW,
                )
            };
            let mut fd = open();
            if fd < 0 && io::Error::last_os_error().kind() == io::ErrorKind::NotFound {
                Self::create_directory(parent, name)?;
                fd = open();
            }
            if fd < 0 {
                return Err(io::Error::last_os_error());
            }
            Ok(unsafe { File::from_raw_fd(fd) })
        }
    }

    impl WorkspaceFs for DirectoryWorkspaceFs {
        fn metadata(&self, path: &WorkspacePath) -> io::Result<WorkspaceMetadata> {
            self.check_read(path)?;
            let resolved = self.resolve_internal_path(path, false)?;
            self.check_read(&resolved)?;
            if path.as_path().as_os_str().is_empty() {
                let mut stat = std::mem::MaybeUninit::<libc::stat>::uninit();
                if unsafe { libc::fstat(self.root.as_raw_fd(), stat.as_mut_ptr()) } != 0 {
                    return Err(io::Error::last_os_error());
                }
                return metadata(unsafe { stat.assume_init() });
            }
            let (parent, name) = self.parent_and_name(&resolved)?;
            Self::metadata_at(&parent, &name)
        }

        fn read_file(&self, path: &WorkspacePath) -> io::Result<Vec<u8>> {
            self.check_read(path)?;
            let resolved = self.resolve_internal_path(path, true)?;
            self.check_read(&resolved)?;
            let mut file = self.open_file(&resolved)?;
            let mut bytes = Vec::new();
            file.read_to_end(&mut bytes)?;
            Ok(bytes)
        }

        fn read_dir(&self, path: &WorkspacePath) -> io::Result<Vec<WorkspaceDirEntry>> {
            self.check_read(path)?;
            let resolved = self.resolve_internal_path(path, true)?;
            self.check_read(&resolved)?;
            let directory = self.open_directory_physical(&resolved)?;
            let fd = unsafe { libc::dup(directory.as_raw_fd()) };
            if fd < 0 {
                return Err(io::Error::last_os_error());
            }
            let stream = unsafe { libc::fdopendir(fd) };
            if stream.is_null() {
                let error = io::Error::last_os_error();
                unsafe { libc::close(fd) };
                return Err(error);
            }
            let guard = DirectoryStream(stream);
            let mut entries = Vec::new();
            loop {
                let entry = unsafe { libc::readdir(guard.0) };
                if entry.is_null() {
                    break;
                }
                let name = unsafe { CStr::from_ptr((*entry).d_name.as_ptr()) };
                if name.to_bytes() == b"." || name.to_bytes() == b".." {
                    continue;
                }
                let os_name = std::ffi::OsString::from_vec(name.to_bytes().to_vec());
                let child_path = WorkspacePath::new(resolved.as_path().join(&os_name))?;
                if neurust::tool::worker::sensitive_workspace_path(child_path.as_path()) {
                    continue;
                }
                let metadata = Self::metadata_at(&directory, name)?;
                entries.push(WorkspaceDirEntry { name: os_name, metadata });
            }
            Ok(entries)
        }

        fn create_dir_all(&self, path: &WorkspacePath) -> io::Result<()> {
            self.check_write(path)?;
            self.check_not_sensitive_write(path)?;
            let mut prefix = std::path::PathBuf::new();
            for component in path.as_path().components() {
                let Component::Normal(name) = component else {
                    return Err(io::Error::new(
                        io::ErrorKind::InvalidInput,
                        "invalid workspace path component",
                    ));
                };
                prefix.push(name);
                let prefix_path = WorkspacePath::new(&prefix)?;
                match self.resolve_internal_path(&prefix_path, true) {
                    Ok(resolved) => {
                        self.open_directory_physical(&resolved)?;
                    }
                    Err(error) if error.kind() == io::ErrorKind::NotFound => {
                        let parent_path =
                            WorkspacePath::new(prefix.parent().unwrap_or_else(|| Path::new(".")))?;
                        let resolved_parent = self.resolve_internal_path(&parent_path, true)?;
                        let parent = self.open_directory_physical(&resolved_parent)?;
                        Self::open_or_create_directory(&parent, &c_name(name)?)?;
                    }
                    Err(error) => return Err(error),
                }
            }
            Ok(())
        }

        fn write_atomic(&self, path: &WorkspacePath, bytes: &[u8]) -> io::Result<()> {
            self.check_write(path)?;
            self.check_not_sensitive_write(path)?;
            let resolved = self.resolve_internal_path(path, true)?;
            self.check_not_sensitive_write(&resolved)?;
            let (parent, name) = self.parent_and_name(&resolved)?;
            if self.is_exact_external_file(&resolved) {
                let fd = unsafe {
                    libc::openat(
                        parent.as_raw_fd(),
                        name.as_ptr(),
                        libc::O_WRONLY | libc::O_CLOEXEC | libc::O_NOFOLLOW,
                    )
                };
                if fd < 0 {
                    return Err(io::Error::last_os_error());
                }
                let mut file = unsafe { File::from_raw_fd(fd) };
                if !file.metadata()?.is_file() {
                    return Err(io::Error::new(
                        io::ErrorKind::InvalidInput,
                        "external target is not a regular file",
                    ));
                }
                file.set_len(0)?;
                file.write_all(bytes)?;
                return file.sync_all();
            }
            if let Ok(existing) = Self::metadata_at(&parent, &name)
                && existing.kind != WorkspaceEntryKind::File
            {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidInput,
                    "workspace target is not a regular file",
                ));
            }
            let sequence = TEMP_SEQUENCE.fetch_add(1, Ordering::Relaxed);
            let temporary =
                CString::new(format!(".picogent-tmp-{}-{sequence}", std::process::id()))
                    .expect("generated temporary name contains no nul byte");
            let fd = unsafe {
                libc::openat(
                    parent.as_raw_fd(),
                    temporary.as_ptr(),
                    libc::O_WRONLY
                        | libc::O_CREAT
                        | libc::O_EXCL
                        | libc::O_CLOEXEC
                        | libc::O_NOFOLLOW,
                    0o600,
                )
            };
            if fd < 0 {
                return Err(io::Error::last_os_error());
            }
            let mut file = unsafe { File::from_raw_fd(fd) };
            let write_result = file.write_all(bytes).and_then(|()| file.sync_all());
            drop(file);
            if let Err(error) = write_result {
                unsafe { libc::unlinkat(parent.as_raw_fd(), temporary.as_ptr(), 0) };
                return Err(error);
            }
            if unsafe {
                libc::renameat(
                    parent.as_raw_fd(),
                    temporary.as_ptr(),
                    parent.as_raw_fd(),
                    name.as_ptr(),
                )
            } != 0
            {
                let error = io::Error::last_os_error();
                unsafe { libc::unlinkat(parent.as_raw_fd(), temporary.as_ptr(), 0) };
                return Err(error);
            }
            Ok(())
        }

        fn remove_file(&self, path: &WorkspacePath) -> io::Result<()> {
            self.check_write(path)?;
            self.check_not_sensitive_write(path)?;
            if self.resolves_to_exact_external_file(path)? {
                return Err(io::Error::new(
                    io::ErrorKind::PermissionDenied,
                    "exact external-file capabilities do not permit unlink",
                ));
            }
            let (parent, name) = self.parent_and_name(path)?;
            if unsafe { libc::unlinkat(parent.as_raw_fd(), name.as_ptr(), 0) } != 0 {
                return Err(io::Error::last_os_error());
            }
            Ok(())
        }

        fn rename(&self, from: &WorkspacePath, to: &WorkspacePath) -> io::Result<()> {
            self.check_write(from)?;
            self.check_write(to)?;
            self.check_not_sensitive_write(from)?;
            self.check_not_sensitive_write(to)?;
            if self.resolves_to_exact_external_file(from)?
                || self.resolves_to_exact_external_file(to)?
            {
                return Err(io::Error::new(
                    io::ErrorKind::PermissionDenied,
                    "exact external-file capabilities do not permit rename",
                ));
            }
            let (source_parent, source_name) = self.parent_and_name(from)?;
            let (target_parent, target_name) = self.parent_and_name(to)?;
            if unsafe {
                libc::renameat(
                    source_parent.as_raw_fd(),
                    source_name.as_ptr(),
                    target_parent.as_raw_fd(),
                    target_name.as_ptr(),
                )
            } != 0
            {
                return Err(io::Error::last_os_error());
            }
            Ok(())
        }
    }

    struct DirectoryStream(*mut libc::DIR);

    impl Drop for DirectoryStream {
        fn drop(&mut self) {
            unsafe { libc::closedir(self.0) };
        }
    }

    fn c_name(name: &OsStr) -> io::Result<CString> {
        CString::new(name.as_bytes()).map_err(|_| {
            io::Error::new(io::ErrorKind::InvalidInput, "workspace name contains nul byte")
        })
    }

    fn metadata(stat: libc::stat) -> io::Result<WorkspaceMetadata> {
        let kind = match stat.st_mode as libc::mode_t & libc::S_IFMT {
            libc::S_IFREG => WorkspaceEntryKind::File,
            libc::S_IFDIR => WorkspaceEntryKind::Directory,
            libc::S_IFLNK => WorkspaceEntryKind::Symlink,
            _ => WorkspaceEntryKind::Other,
        };
        Ok(WorkspaceMetadata { kind, len: stat.st_size.max(0) as u64 })
    }

    pub(crate) fn open(
        root: &Path,
        workspace_origin: &Path,
        rights: Rights,
        sensitive_read_paths: Vec<WorkspacePath>,
    ) -> io::Result<Arc<dyn WorkspaceFs>> {
        open_with_roots(root, workspace_origin, rights, sensitive_read_paths, Vec::new())
    }

    pub(crate) fn open_with_roots(
        root: &Path,
        workspace_origin: &Path,
        rights: Rights,
        sensitive_read_paths: Vec<WorkspacePath>,
        external_roots: Vec<neurust::tool::worker::ExternalWorkspaceRoot>,
    ) -> io::Result<Arc<dyn WorkspaceFs>> {
        Ok(Arc::new(DirectoryWorkspaceFs::open(
            root,
            workspace_origin,
            rights,
            sensitive_read_paths,
            external_roots,
        )?))
    }
}

/// Opens a read-only filesystem capability for project instruction discovery.
///
/// Only workspace-relative reads are available. Symlinks inside the workspace
/// are resolved by the descriptor-backed implementation; external targets are
/// denied because this capability carries no separately approved roots.
#[cfg(unix)]
pub fn open_read_only_workspace_fs(root: &Path) -> io::Result<Arc<dyn WorkspaceFs>> {
    let origin = root.canonicalize()?;
    let filesystem = unix::DirectoryWorkspaceFs::open(
        &origin,
        &origin,
        Rights::ReadOnly,
        Vec::new(),
        Vec::new(),
    )?;
    Ok(Arc::new(filesystem))
}

#[cfg(unix)]
pub(crate) use unix::open;

#[cfg(all(test, unix))]
mod tests {
    use super::*;

    fn path(path: &str) -> WorkspacePath {
        WorkspacePath::new(path).expect("normalized workspace path")
    }

    #[test]
    fn instruction_discovery_uses_only_the_workspace_capability() {
        let parent = tempfile::tempdir().expect("parent");
        let workspace = parent.path().join("workspace");
        std::fs::create_dir(&workspace).expect("workspace");
        std::fs::create_dir(workspace.join("docs")).expect("docs");
        std::fs::write(parent.path().join("AGENTS.md"), "parent rules")
            .expect("parent instructions");
        std::fs::write(workspace.join("docs/AGENTS.md"), "workspace rules")
            .expect("workspace instructions");
        std::os::unix::fs::symlink("docs/AGENTS.md", workspace.join("AGENTS.md"))
            .expect("internal instruction link");
        let fs = open_read_only_workspace_fs(&workspace).expect("workspace capability");
        let identity = neurust::identity::Identity::anonymous();

        let found =
            neurust::instructions::discover_in_workspace(fs.as_ref(), &workspace, &identity);
        assert_eq!(found.len(), 1);
        assert_eq!(found[0].content, "workspace rules");

        std::fs::remove_file(workspace.join("AGENTS.md")).expect("remove internal link");
        std::os::unix::fs::symlink("../AGENTS.md", workspace.join("AGENTS.md"))
            .expect("external instruction link");
        let found =
            neurust::instructions::discover_in_workspace(fs.as_ref(), &workspace, &identity);
        assert!(found.is_empty(), "parent instructions are outside the workspace capability");
    }

    #[test]
    fn descriptor_operations_stay_under_the_pinned_root() {
        let workspace = tempfile::tempdir().expect("workspace");
        let outside = tempfile::tempdir().expect("outside directory");
        std::fs::write(outside.path().join("secret.txt"), b"outside").expect("outside file");
        let fs = open(workspace.path(), workspace.path(), Rights::ReadWrite, Vec::new())
            .expect("workspace capability");

        fs.create_dir_all(&path("src/nested")).expect("create nested directory");
        fs.write_atomic(&path("src/nested/main.rs"), b"fn main() {}\n")
            .expect("write target atomically");
        assert_eq!(fs.read_file(&path("src/nested/main.rs")).unwrap(), b"fn main() {}\n");
        assert_eq!(
            fs.metadata(&path("src/nested/main.rs")).unwrap().kind,
            WorkspaceEntryKind::File
        );
        assert_eq!(fs.read_dir(&path("src/nested")).unwrap()[0].name, "main.rs");
        fs.rename(&path("src/nested/main.rs"), &path("src/nested/lib.rs"))
            .expect("rename inside workspace");
        assert!(fs.read_file(&path("src/nested/main.rs")).is_err());
        fs.remove_file(&path("src/nested/lib.rs")).expect("remove inside workspace");

        #[cfg(unix)]
        std::os::unix::fs::symlink(outside.path(), workspace.path().join("escape"))
            .expect("outside symlink");
        assert!(fs.read_file(&path("escape/secret.txt")).is_err());
        assert_eq!(fs.metadata(&path("escape")).unwrap().kind, WorkspaceEntryKind::Symlink);
    }

    #[test]
    fn workspace_internal_symlinks_resolve_without_leaving_the_pinned_root() {
        let workspace = tempfile::tempdir().expect("workspace");
        std::fs::create_dir(workspace.path().join("real")).expect("target directory");
        std::fs::write(workspace.path().join("real/file.txt"), b"inside").expect("target file");
        #[cfg(unix)]
        {
            std::os::unix::fs::symlink("real", workspace.path().join("relative-dir"))
                .expect("relative directory symlink");
            std::os::unix::fs::symlink(
                workspace.path().join("real/file.txt"),
                workspace.path().join("absolute-file"),
            )
            .expect("absolute file symlink");
        }
        let fs = open(workspace.path(), workspace.path(), Rights::ReadWrite, Vec::new())
            .expect("workspace capability");

        assert_eq!(fs.read_file(&path("relative-dir/file.txt")).unwrap(), b"inside");
        assert_eq!(fs.read_file(&path("absolute-file")).unwrap(), b"inside");
        assert_eq!(fs.read_dir(&path("relative-dir")).unwrap()[0].name, "file.txt");
        fs.create_dir_all(&path("relative-dir/new/nested")).unwrap();
        fs.write_atomic(&path("relative-dir/new/nested/data.txt"), b"linked write").unwrap();
        assert_eq!(
            std::fs::read(workspace.path().join("real/new/nested/data.txt")).unwrap(),
            b"linked write"
        );
        fs.write_atomic(&path("absolute-file"), b"updated through link").unwrap();
        assert_eq!(
            std::fs::read(workspace.path().join("real/file.txt")).unwrap(),
            b"updated through link"
        );

        #[cfg(unix)]
        std::os::unix::fs::symlink("../../outside", workspace.path().join("escape-up"))
            .expect("escaping relative symlink");
        assert_eq!(
            fs.read_file(&path("escape-up/file.txt")).unwrap_err().kind(),
            io::ErrorKind::PermissionDenied
        );
        let outside = tempfile::tempdir().expect("outside directory");
        std::fs::write(outside.path().join("file.txt"), b"outside").expect("outside file");
        #[cfg(unix)]
        std::os::unix::fs::symlink(outside.path(), workspace.path().join("escape-absolute"))
            .expect("escaping absolute symlink");
        assert_eq!(
            fs.read_file(&path("escape-absolute/file.txt")).unwrap_err().kind(),
            io::ErrorKind::PermissionDenied
        );
    }

    #[test]
    fn absolute_symlink_to_another_host_path_is_mapped_to_the_worker_mount() {
        let workspace = tempfile::tempdir().expect("workspace");
        std::fs::create_dir(workspace.path().join("target")).expect("target directory");
        std::fs::write(workspace.path().join("target/file.txt"), b"mounted").expect("target file");
        #[cfg(unix)]
        std::os::unix::fs::symlink(
            workspace.path().join("target/file.txt"),
            workspace.path().join("absolute-file"),
        )
        .expect("absolute file symlink");

        let fs = open(
            workspace.path(),
            Path::new("/host/original/workspace"),
            Rights::ReadOnly,
            Vec::new(),
        )
        .expect("workspace capability");
        // Replace the host-style test link with the value it would contain if
        // the workspace were mounted at /workspace in the worker.
        #[cfg(unix)]
        {
            std::fs::remove_file(workspace.path().join("absolute-file")).expect("remove link");
            std::os::unix::fs::symlink(
                "/host/original/workspace/target/file.txt",
                workspace.path().join("absolute-file"),
            )
            .expect("host-root absolute link");
            std::os::unix::fs::symlink(
                "/host/original/workspace/../workspace/target/file.txt",
                workspace.path().join("absolute-normalized-file"),
            )
            .expect("absolute link with an internal parent component");
        }
        assert_eq!(fs.read_file(&path("absolute-file")).unwrap(), b"mounted");
        assert_eq!(fs.read_file(&path("absolute-normalized-file")).unwrap(), b"mounted");
    }

    #[test]
    fn approved_external_file_symlink_is_exact_and_inherits_workspace_rights() {
        let base = tempfile::tempdir().expect("capability base");
        let workspace_path = base.path().join("workspace");
        let external_path = base.path().join("external-root");
        std::fs::create_dir(&workspace_path).expect("workspace");
        std::fs::create_dir(&external_path).expect("external root");
        let origin = external_path.join("approved.txt");
        std::fs::write(&origin, b"before").expect("external file");
        std::fs::write(workspace_path.join("external-alias.txt"), b"before")
            .expect("worker-mounted alias");
        std::fs::write(external_path.join("sibling.txt"), b"sibling").expect("unapproved sibling");
        #[cfg(unix)]
        std::os::unix::fs::symlink(&origin, workspace_path.join("approved-link"))
            .expect("external absolute symlink");
        #[cfg(unix)]
        std::os::unix::fs::symlink(
            "../external-root/approved.txt",
            workspace_path.join("relative-approved-link"),
        )
        .expect("external relative symlink");
        #[cfg(unix)]
        std::os::unix::fs::symlink(
            external_path.join("sibling.txt"),
            workspace_path.join("sibling-link"),
        )
        .expect("unapproved sibling symlink");

        let grant = neurust::tool::worker::ExternalWorkspaceRoot {
            origin: origin.clone(),
            alias: Path::new("external-alias.txt").to_path_buf(),
            exact_file: true,
        };
        let fs = open_with_roots(
            &workspace_path,
            &workspace_path,
            Rights::ReadWrite,
            Vec::new(),
            vec![grant],
        )
        .expect("workspace with exact external file root");

        assert_eq!(fs.read_file(&path("approved-link")).unwrap(), b"before");
        assert_eq!(fs.read_file(&path("relative-approved-link")).unwrap(), b"before");
        assert_eq!(
            fs.read_file(&path("sibling-link")).unwrap_err().kind(),
            io::ErrorKind::PermissionDenied
        );
        fs.write_atomic(&path("approved-link"), b"after")
            .expect("in-place write with inherited workspace rights");
        assert_eq!(std::fs::read(&origin).unwrap(), b"after");
        assert!(fs.read_file(&path("../sibling.txt")).is_err());
        assert_eq!(
            fs.remove_file(&path("approved-link")).unwrap_err().kind(),
            io::ErrorKind::PermissionDenied
        );
        assert_eq!(
            fs.rename(&path("approved-link"), &path("renamed.txt")).unwrap_err().kind(),
            io::ErrorKind::PermissionDenied
        );
        let read_only = open_with_roots(
            &workspace_path,
            &workspace_path,
            Rights::ReadOnly,
            Vec::new(),
            vec![neurust::tool::worker::ExternalWorkspaceRoot {
                origin,
                alias: Path::new("external-alias.txt").to_path_buf(),
                exact_file: true,
            }],
        )
        .expect("read-only external root");
        assert_eq!(
            read_only.write_atomic(&path("approved-link"), b"denied").unwrap_err().kind(),
            io::ErrorKind::PermissionDenied
        );
    }

    #[test]
    fn internal_symlink_aliases_do_not_bypass_secret_path_masks() {
        let workspace = tempfile::tempdir().expect("workspace");
        std::fs::write(workspace.path().join(".env"), b"token=secret").expect("secret file");
        #[cfg(unix)]
        {
            std::os::unix::fs::symlink(".env", workspace.path().join("relative-secret"))
                .expect("relative secret alias");
            std::os::unix::fs::symlink(
                workspace.path().join(".env"),
                workspace.path().join("absolute-secret"),
            )
            .expect("absolute secret alias");
        }

        let fs = open(workspace.path(), workspace.path(), Rights::ReadOnly, Vec::new())
            .expect("workspace capability");
        for alias in [".env", "relative-secret", "absolute-secret"] {
            assert_eq!(
                fs.read_file(&path(alias)).unwrap_err().kind(),
                io::ErrorKind::PermissionDenied,
                "secret alias {alias} was readable"
            );
        }

        let approved =
            open(workspace.path(), workspace.path(), Rights::ReadOnly, vec![path(".env")])
                .expect("exact secret-read capability");
        assert_eq!(approved.read_file(&path("relative-secret")).unwrap(), b"token=secret");
        assert_eq!(approved.read_file(&path("absolute-secret")).unwrap(), b"token=secret");
    }

    #[test]
    fn listing_the_workspace_root_does_not_consume_its_pinned_descriptor_offset() {
        let workspace = tempfile::tempdir().expect("workspace");
        std::fs::write(workspace.path().join("one.txt"), b"one").expect("first file");
        std::fs::write(workspace.path().join("two.txt"), b"two").expect("second file");
        let fs = open(workspace.path(), workspace.path(), Rights::ReadOnly, Vec::new())
            .expect("workspace capability");

        let mut first = fs.read_dir(&path(".")).expect("first root listing");
        let mut second = fs.read_dir(&path(".")).expect("second root listing");
        first.sort_unstable_by(|left, right| left.name.cmp(&right.name));
        second.sort_unstable_by(|left, right| left.name.cmp(&right.name));
        assert_eq!(first, second);
        assert_eq!(first.len(), 2);
    }

    #[test]
    fn read_only_and_target_write_rights_are_enforced_by_the_filesystem() {
        let workspace = tempfile::tempdir().expect("workspace");
        std::fs::write(workspace.path().join("one.txt"), b"one").expect("first file");
        std::fs::write(workspace.path().join("two.txt"), b"two").expect("second file");
        let read_only = open(workspace.path(), workspace.path(), Rights::ReadOnly, Vec::new())
            .expect("read-only capability");
        assert_eq!(read_only.read_file(&path("one.txt")).unwrap(), b"one");
        assert_eq!(
            read_only.write_atomic(&path("one.txt"), b"changed").unwrap_err().kind(),
            io::ErrorKind::PermissionDenied
        );

        let target = path("one.txt");
        let target_write = open(
            workspace.path(),
            workspace.path(),
            Rights::TargetWrite(target.clone()),
            Vec::new(),
        )
        .expect("target-write capability");
        target_write.write_atomic(&target, b"changed").expect("write admitted target");
        assert_eq!(
            target_write.write_atomic(&path("two.txt"), b"not admitted").unwrap_err().kind(),
            io::ErrorKind::PermissionDenied
        );
        assert_eq!(std::fs::read(workspace.path().join("two.txt")).unwrap(), b"two");
    }

    #[test]
    fn common_secret_paths_are_hidden_except_for_an_exact_read_grant() {
        let workspace = tempfile::tempdir().expect("workspace");
        std::fs::create_dir(workspace.path().join(".ssh")).expect("secret directory");
        std::fs::write(workspace.path().join(".env"), b"token=secret").expect("secret file");
        std::fs::write(workspace.path().join(".ssh/id_ed25519"), b"private key")
            .expect("private key");

        let denied = open(workspace.path(), workspace.path(), Rights::ReadWrite, Vec::new())
            .expect("workspace capability");
        assert_eq!(
            denied.read_file(&path(".env")).unwrap_err().kind(),
            io::ErrorKind::PermissionDenied
        );
        assert_eq!(
            denied.metadata(&path(".env")).unwrap_err().kind(),
            io::ErrorKind::PermissionDenied
        );
        assert!(denied.read_dir(&path(".")).unwrap().is_empty());
        assert_eq!(
            denied.write_atomic(&path(".env"), b"overwritten").unwrap_err().kind(),
            io::ErrorKind::PermissionDenied
        );
        assert_eq!(
            denied.read_file(&path(".ssh/id_ed25519")).unwrap_err().kind(),
            io::ErrorKind::PermissionDenied
        );

        let approved =
            open(workspace.path(), workspace.path(), Rights::ReadOnly, vec![path(".env")])
                .expect("exact read capability");
        assert_eq!(approved.read_file(&path(".env")).unwrap(), b"token=secret");
        assert_eq!(
            approved.read_file(&path(".ssh/id_ed25519")).unwrap_err().kind(),
            io::ErrorKind::PermissionDenied
        );
    }
}
