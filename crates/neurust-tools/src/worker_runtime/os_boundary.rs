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
    external_roots: Vec<InheritedExternalRoot>,
    external_specs: Vec<neurust::tool::worker::ExternalWorkspaceRoot>,
}

#[cfg(unix)]
struct InheritedExternalRoot {
    file: std::fs::File,
    spec: neurust::tool::worker::ExternalWorkspaceRoot,
}

#[cfg(unix)]
static INHERITED_WORKSPACE_ROOT: OnceLock<Result<InheritedWorkspaceRoot, String>> = OnceLock::new();

/// Adopts the directory descriptor supplied by a trusted process launcher.
/// The descriptors stay owned for the worker lease and are duplicated for each
/// request, while each request gets its own narrower `WorkspaceFs` view.
#[cfg(unix)]
#[allow(unsafe_code)]
pub(super) fn inherited_workspace_roots(
    origin: &std::path::Path,
    external_specs: &[neurust::tool::worker::ExternalWorkspaceRoot],
) -> Result<Option<(std::fs::File, Vec<crate::tool::OpenedWorkspaceRoot>)>, String> {
    use std::os::fd::FromRawFd;

    fn parse_fd_list(raw: &str) -> Result<Vec<std::os::fd::RawFd>, String> {
        if raw.is_empty() {
            return Err("preopened external workspace descriptor list is empty".into());
        }
        let descriptors = raw
            .split(',')
            .map(|value| {
                let fd = value
                    .parse::<std::os::fd::RawFd>()
                    .map_err(|_| "preopened external workspace descriptor number is invalid")?;
                if fd < 3 {
                    return Err("preopened external descriptor overlaps standard I/O".to_owned());
                }
                Ok(fd)
            })
            .collect::<Result<Vec<_>, _>>()?;
        if descriptors.len() > 32 {
            return Err("preopened external workspace descriptor list is too large".into());
        }
        for (index, descriptor) in descriptors.iter().enumerate() {
            if descriptors[..index].contains(descriptor) {
                return Err("preopened external workspace descriptors must be unique".into());
            }
        }
        Ok(descriptors)
    }

    fn initialize(
        origin: &std::path::Path,
        external_specs: &[neurust::tool::worker::ExternalWorkspaceRoot],
    ) -> Result<InheritedWorkspaceRoot, String> {
        let raw_fd = std::env::var("NEURUST_WORKSPACE_FD")
            .map_err(|_| "preopened workspace descriptor is unavailable".to_owned())?
            .parse::<std::os::fd::RawFd>()
            .map_err(|_| "preopened workspace descriptor number is invalid".to_owned())?;
        if raw_fd < 3 {
            return Err("preopened workspace descriptor overlaps standard I/O".into());
        }
        let external_fds = match std::env::var("NEURUST_EXTERNAL_WORKSPACE_FDS") {
            Ok(value) => parse_fd_list(&value)?,
            Err(std::env::VarError::NotPresent) if external_specs.is_empty() => Vec::new(),
            Err(std::env::VarError::NotPresent) => {
                return Err("preopened external workspace descriptors are unavailable".into());
            }
            Err(std::env::VarError::NotUnicode(_)) => {
                return Err("preopened external workspace descriptor list is invalid".into());
            }
        };
        if external_fds.len() != external_specs.len() {
            return Err(
                "preopened external descriptor count does not match the admitted roots".into()
            );
        }
        if external_fds.contains(&raw_fd) {
            return Err("preopened workspace descriptors must be unique".into());
        }
        // SAFETY: only the trusted sandbox launcher sets this variable, and it
        // transfers ownership of a dedicated directory descriptor to the worker.
        let file = unsafe { std::fs::File::from_raw_fd(raw_fd) };
        let external_roots = external_fds
            .into_iter()
            .zip(external_specs.iter().cloned())
            .map(|(fd, spec)| {
                // SAFETY: the trusted launcher transfers each distinct descriptor in the
                // ordered list, and the list is checked against the admitted roots below.
                let file = unsafe { std::fs::File::from_raw_fd(fd) };
                Ok(InheritedExternalRoot { file, spec })
            })
            .collect::<Result<Vec<_>, String>>()?;
        if !file
            .metadata()
            .map_err(|error| format!("cannot inspect preopened workspace descriptor: {error}"))?
            .is_dir()
        {
            return Err("preopened workspace descriptor is not a directory".into());
        }
        for root in &external_roots {
            let metadata = root
                .file
                .metadata()
                .map_err(|error| format!("cannot inspect preopened external root: {error}"))?;
            if (root.spec.exact_file && !metadata.is_file())
                || (!root.spec.exact_file && !metadata.is_dir())
            {
                return Err(
                    "preopened external descriptor type does not match its admitted root".into()
                );
            }
        }
        Ok(InheritedWorkspaceRoot {
            file,
            origin: origin.to_path_buf(),
            external_roots,
            external_specs: external_specs.to_vec(),
        })
    }

    fn duplicate_root(
        root: &Result<InheritedWorkspaceRoot, String>,
        expected_origin: &std::path::Path,
        expected_external_specs: &[neurust::tool::worker::ExternalWorkspaceRoot],
    ) -> Result<Option<(std::fs::File, Vec<crate::tool::OpenedWorkspaceRoot>)>, String> {
        match root {
            Ok(root)
                if root.origin == expected_origin
                    && root.external_specs == expected_external_specs =>
            {
                let workspace = root.file.try_clone().map_err(|error| {
                    format!("cannot duplicate preopened workspace descriptor: {error}")
                })?;
                let external = root
                    .external_roots
                    .iter()
                    .map(|root| {
                        Ok(crate::tool::OpenedWorkspaceRoot {
                            descriptor: root.file.try_clone().map_err(|error| {
                                format!("cannot duplicate preopened external root: {error}")
                            })?,
                            root: root.spec.clone(),
                        })
                    })
                    .collect::<Result<Vec<_>, String>>()?;
                Ok(Some((workspace, external)))
            }
            Ok(_) => Err("worker lease cannot change its preopened workspace identity".into()),
            Err(error) => Err(error.clone()),
        }
    }

    let workspace_fd = std::env::var_os("NEURUST_WORKSPACE_FD");
    let external_fds = std::env::var_os("NEURUST_EXTERNAL_WORKSPACE_FDS");
    if workspace_fd.is_none() && external_fds.is_none() {
        return Ok(None);
    }
    if workspace_fd.is_none() {
        return Err("external workspace descriptors require the workspace descriptor".into());
    }

    duplicate_root(
        INHERITED_WORKSPACE_ROOT.get_or_init(|| initialize(origin, external_specs)),
        origin,
        external_specs,
    )
}
