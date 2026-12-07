//! Small audited boundary for inherited descriptors and platform syscalls.

#[cfg(unix)]
use std::sync::OnceLock;

#[cfg(target_os = "linux")]
/// Bubblewrap leaves loopback down in its isolated network namespace. Bring it
/// up only so sandboxed tools can reach the local broker proxy.
#[allow(unsafe_code)]
pub(super) fn bring_loopback_up() -> Result<(), String> {
    // SAFETY: socket is called with a supported address family and datagram type;
    // the returned descriptor is checked before use and closed on every path.
    let fd = unsafe { libc::socket(libc::AF_INET, libc::SOCK_DGRAM | libc::SOCK_CLOEXEC, 0) };
    if fd < 0 {
        return Err("cannot open a socket to configure sandbox loopback".into());
    }
    let result = (|| {
        // SAFETY: an all-zero `ifreq` is a valid starting value before the
        // interface name is copied into its fixed-size name field.
        let mut request: libc::ifreq = unsafe { std::mem::zeroed() };
        let interface = c"lo";
        // SAFETY: `ifr_name` is a fixed-size array larger than this static
        // NUL-terminated interface name, and the ranges do not overlap.
        unsafe {
            std::ptr::copy_nonoverlapping(
                interface.as_ptr(),
                request.ifr_name.as_mut_ptr(),
                interface.to_bytes_with_nul().len(),
            );
        }
        // SAFETY: `request` points to a live, writable `ifreq`; the ioctl fills
        // the flags union field before it is read below.
        if unsafe { libc::ioctl(fd, libc::SIOCGIFFLAGS, &mut request) } < 0 {
            return Err("cannot inspect sandbox loopback interface".into());
        }
        // SAFETY: successful SIOCGIFFLAGS initialized the flags member of the
        // ifreq union, and we write that same member back to the ioctl.
        unsafe {
            request.ifr_ifru.ifru_flags |= (libc::IFF_UP | libc::IFF_RUNNING) as libc::c_short;
        }
        // SAFETY: `request` contains the interface name and initialized flags
        // read from SIOCGIFFLAGS, and remains valid for the duration of ioctl.
        if unsafe { libc::ioctl(fd, libc::SIOCSIFFLAGS, &request) } < 0 {
            return Err("cannot enable sandbox loopback interface".into());
        }
        Ok(())
    })();
    // SAFETY: `fd` is the live descriptor returned by socket above; this is its
    // single close site, reached regardless of the ioctl result.
    unsafe { libc::close(fd) };
    result
}

#[cfg(unix)]
struct InheritedWorkspaceRoot {
    file: std::fs::File,
    origin: std::path::PathBuf,
}

#[cfg(unix)]
static INHERITED_WORKSPACE_ROOT: OnceLock<Result<InheritedWorkspaceRoot, String>> = OnceLock::new();

/// Adopts the directory descriptor supplied by a trusted process launcher.
/// The descriptor stays owned for the worker lifetime and is duplicated for
/// each request, while each request gets its own narrower `WorkspaceFs` view.
#[cfg(unix)]
#[allow(unsafe_code)]
pub(super) fn inherited_workspace_root(
    origin: &std::path::Path,
) -> Result<Option<std::fs::File>, String> {
    use std::os::fd::FromRawFd;

    fn initialize(origin: &std::path::Path) -> Result<InheritedWorkspaceRoot, String> {
        let raw_fd = std::env::var("NEURUST_WORKSPACE_FD")
            .map_err(|_| "preopened workspace descriptor is unavailable".to_owned())?
            .parse::<std::os::fd::RawFd>()
            .map_err(|_| "preopened workspace descriptor number is invalid".to_owned())?;
        if raw_fd < 3 {
            return Err("preopened workspace descriptor overlaps standard I/O".into());
        }
        // SAFETY: only the trusted sandbox launcher sets this variable, and it
        // transfers ownership of a dedicated directory descriptor to the worker.
        let file = unsafe { std::fs::File::from_raw_fd(raw_fd) };
        if !file
            .metadata()
            .map_err(|error| format!("cannot inspect preopened workspace descriptor: {error}"))?
            .is_dir()
        {
            return Err("preopened workspace descriptor is not a directory".into());
        }
        Ok(InheritedWorkspaceRoot { file, origin: origin.to_path_buf() })
    }

    fn duplicate_root(
        root: &Result<InheritedWorkspaceRoot, String>,
        expected_origin: &std::path::Path,
    ) -> Result<Option<std::fs::File>, String> {
        match root {
            Ok(root) if root.origin == expected_origin => {
                root.file.try_clone().map(Some).map_err(|error| {
                    format!("cannot duplicate preopened workspace descriptor: {error}")
                })
            }
            Ok(_) => Err("worker lease cannot change its preopened workspace identity".into()),
            Err(error) => Err(error.clone()),
        }
    }

    if let Some(root) = INHERITED_WORKSPACE_ROOT.get() {
        return duplicate_root(root, origin);
    }
    if std::env::var_os("NEURUST_WORKSPACE_FD").is_none() {
        return Ok(None);
    }

    duplicate_root(INHERITED_WORKSPACE_ROOT.get_or_init(|| initialize(origin)), origin)
}
