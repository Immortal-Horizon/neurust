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

    static TEMP_SEQUENCE: AtomicU64 = AtomicU64::new(0);

    pub(crate) struct DirectoryWorkspaceFs {
        root: File,
        rights: Rights,
        sensitive_read_paths: Vec<WorkspacePath>,
    }

    impl DirectoryWorkspaceFs {
        pub(crate) fn open(
            root: &Path,
            rights: Rights,
            sensitive_read_paths: Vec<WorkspacePath>,
        ) -> io::Result<Self> {
            use std::os::unix::fs::OpenOptionsExt;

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
            Ok(Self { root, rights, sensitive_read_paths })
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

        fn open_directory(&self, path: &WorkspacePath) -> io::Result<File> {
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
            Ok((self.open_directory(&parent)?, c_name(name)?))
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

        fn open_file(&self, path: &WorkspacePath) -> io::Result<File> {
            let (parent, name) = self.parent_and_name(path)?;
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
            if path.as_path().as_os_str().is_empty() {
                let mut stat = std::mem::MaybeUninit::<libc::stat>::uninit();
                if unsafe { libc::fstat(self.root.as_raw_fd(), stat.as_mut_ptr()) } != 0 {
                    return Err(io::Error::last_os_error());
                }
                return metadata(unsafe { stat.assume_init() });
            }
            let (parent, name) = self.parent_and_name(path)?;
            Self::metadata_at(&parent, &name)
        }

        fn read_file(&self, path: &WorkspacePath) -> io::Result<Vec<u8>> {
            self.check_read(path)?;
            let mut file = self.open_file(path)?;
            let mut bytes = Vec::new();
            file.read_to_end(&mut bytes)?;
            Ok(bytes)
        }

        fn read_dir(&self, path: &WorkspacePath) -> io::Result<Vec<WorkspaceDirEntry>> {
            self.check_read(path)?;
            let directory = self.open_directory(path)?;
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
                let child_path = WorkspacePath::new(path.as_path().join(&os_name))?;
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
            let mut current = self.root.try_clone()?;
            for component in path.as_path().components() {
                let Component::Normal(name) = component else {
                    return Err(io::Error::new(
                        io::ErrorKind::InvalidInput,
                        "invalid workspace path component",
                    ));
                };
                current = Self::open_or_create_directory(&current, &c_name(name)?)?;
            }
            Ok(())
        }

        fn write_atomic(&self, path: &WorkspacePath, bytes: &[u8]) -> io::Result<()> {
            self.check_write(path)?;
            self.check_not_sensitive_write(path)?;
            let (parent, name) = self.parent_and_name(path)?;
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
        rights: Rights,
        sensitive_read_paths: Vec<WorkspacePath>,
    ) -> io::Result<Arc<dyn WorkspaceFs>> {
        Ok(Arc::new(DirectoryWorkspaceFs::open(root, rights, sensitive_read_paths)?))
    }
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
    fn descriptor_operations_stay_under_the_pinned_root() {
        let workspace = tempfile::tempdir().expect("workspace");
        let outside = tempfile::tempdir().expect("outside directory");
        std::fs::write(outside.path().join("secret.txt"), b"outside").expect("outside file");
        let fs =
            open(workspace.path(), Rights::ReadWrite, Vec::new()).expect("workspace capability");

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
    fn listing_the_workspace_root_does_not_consume_its_pinned_descriptor_offset() {
        let workspace = tempfile::tempdir().expect("workspace");
        std::fs::write(workspace.path().join("one.txt"), b"one").expect("first file");
        std::fs::write(workspace.path().join("two.txt"), b"two").expect("second file");
        let fs =
            open(workspace.path(), Rights::ReadOnly, Vec::new()).expect("workspace capability");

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
        let read_only =
            open(workspace.path(), Rights::ReadOnly, Vec::new()).expect("read-only capability");
        assert_eq!(read_only.read_file(&path("one.txt")).unwrap(), b"one");
        assert_eq!(
            read_only.write_atomic(&path("one.txt"), b"changed").unwrap_err().kind(),
            io::ErrorKind::PermissionDenied
        );

        let target = path("one.txt");
        let target_write = open(workspace.path(), Rights::TargetWrite(target.clone()), Vec::new())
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

        let denied =
            open(workspace.path(), Rights::ReadWrite, Vec::new()).expect("workspace capability");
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

        let approved = open(workspace.path(), Rights::ReadOnly, vec![path(".env")])
            .expect("exact read capability");
        assert_eq!(approved.read_file(&path(".env")).unwrap(), b"token=secret");
        assert_eq!(
            approved.read_file(&path(".ssh/id_ed25519")).unwrap_err().kind(),
            io::ErrorKind::PermissionDenied
        );
    }
}
