//! Who this is.
//!
//! The engine does not know its own name. A host tells it — the name, the
//! version, and where its files go — and every part of the engine that would
//! otherwise have said "picogent" says what it was told instead.
//!
//! Two hosts in one process have two identities and share nothing: two user
//! agents, two sets of paths, two temporary directories. That is the property
//! this module exists to make possible, and it is why the identity is carried
//! rather than read from a global.
//!
//! The layout — *which* directories, under *which* names — is the host's
//! business. This module says what a host has to say, and the product crate
//! says it.

use std::path::{Path, PathBuf};

/// Who one user of the engine is.
///
/// A host builds one and hands it to everything that needs to know who it is.
/// The name reaches the user agent, the container names, the temporary
/// directories, the MCP handshake and the project's dot-directory; the paths
/// reach everything that reads or writes a file.
///
/// # Examples
///
/// The whole of what a host has to say:
///
/// ```
/// use picogent_engine::identity::{Identity, Paths};
/// use std::path::PathBuf;
///
/// let identity = Identity::new(
///     "acme",
///     "2.1.0",
///     Paths {
///         home: PathBuf::from("/home/ada"),
///         config_dir: PathBuf::from("/home/ada/.config/acme"),
///         data_dir: PathBuf::from("/home/ada/.local/share/acme"),
///         state_dir: PathBuf::from("/home/ada/.local/state/acme"),
///         cache_dir: PathBuf::from("/home/ada/.cache/acme"),
///         database: PathBuf::from("/home/ada/.local/share/acme/state.db"),
///     },
/// );
///
/// assert_eq!(identity.user_agent(), "acme/2.1.0");
/// assert_eq!(identity.project_dir(), ".acme");
/// assert_eq!(identity.paths().database, PathBuf::from("/home/ada/.local/share/acme/state.db"));
/// ```
///
/// A host that keeps everything under one directory says less:
///
/// ```
/// use picogent_engine::identity::Identity;
///
/// let identity = Identity::under("acme", "2.1.0", "/var/lib/acme", "/home/ada");
///
/// assert_eq!(identity.paths().config_dir, std::path::PathBuf::from("/var/lib/acme/config"));
/// assert_eq!(identity.paths().data_dir, std::path::PathBuf::from("/var/lib/acme/data"));
/// ```
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Identity {
    /// The name this host is known by.
    ///
    /// It appears in the user agent, in the names of containers and temporary
    /// directories, and in the project's dot-directory where commands and
    /// skills live.
    name: String,
    /// The version this host is at.
    version: String,
    /// Where this host's files go.
    paths: Paths,
    /// The configuration file names to look for, most preferred first.
    ///
    /// The names are the host's. An engine that looked for one product's files
    /// would not be branding-agnostic, and a host that wants to read another
    /// product's files — for compatibility — names them here.
    config_files: Vec<String>,
    /// The directories inside a project that hold configuration, most preferred
    /// first.
    ///
    /// The host's own dot-directory is not in this list: it is derived from the
    /// name, and the engine adds it.
    config_dirs: Vec<String>,
}

/// Where one user's files go.
///
/// Every path is absolute and decided by the host. The engine never guesses
/// one and never falls back to a shared default, because two hosts in one
/// process that fell back to the same default would be two users writing into
/// one directory.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Paths {
    /// The user's home directory, for `~` expansion.
    pub home: PathBuf,
    /// Where the configuration file lives.
    pub config_dir: PathBuf,
    /// Where data that outlives a run lives.
    pub data_dir: PathBuf,
    /// Where state that changes from run to run lives.
    pub state_dir: PathBuf,
    /// Where things that can be thrown away live.
    pub cache_dir: PathBuf,
    /// The database file.
    pub database: PathBuf,
}

impl Identity {
    /// An identity for a host.
    pub fn new(name: impl Into<String>, version: impl Into<String>, paths: Paths) -> Self {
        let name = name.into();
        Identity {
            config_files: vec![format!("{name}.json"), format!("{name}.jsonc")],
            config_dirs: Vec::new(),
            name,
            version: version.into(),
            paths,
        }
    }

    /// The configuration file names to look for, most preferred first.
    #[must_use]
    pub fn config_files(&self) -> &[String] {
        &self.config_files
    }

    /// The directories inside a project that hold configuration.
    #[must_use]
    pub fn config_dirs(&self) -> &[String] {
        &self.config_dirs
    }

    /// Names additional configuration files to look for.
    ///
    /// Most preferred first, and the host's own files stay where they are: this
    /// adds to the list rather than replacing it.
    #[must_use]
    pub fn with_config_files<I, S>(mut self, files: I) -> Self
    where
        I: IntoIterator<Item = S>,
        S: Into<String>,
    {
        self.config_files.extend(files.into_iter().map(Into::into));
        self
    }

    /// Names additional directories inside a project that hold configuration.
    #[must_use]
    pub fn with_config_dirs<I, S>(mut self, dirs: I) -> Self
    where
        I: IntoIterator<Item = S>,
        S: Into<String>,
    {
        self.config_dirs.extend(dirs.into_iter().map(Into::into));
        self
    }

    /// The name this host is known by.
    #[must_use]
    pub fn name(&self) -> &str {
        &self.name
    }

    /// The version this host is at.
    #[must_use]
    pub fn version(&self) -> &str {
        &self.version
    }

    /// Where this host's files go.
    #[must_use]
    pub fn paths(&self) -> &Paths {
        &self.paths
    }

    /// The user agent sent on every outbound request.
    ///
    /// A provider's logs attribute a request to the version that made it, so
    /// this has to name the host rather than the crate the host happens to be
    /// built from.
    #[must_use]
    pub fn user_agent(&self) -> String {
        format!("{}/{}", self.name, self.version)
    }

    /// The project's dot-directory, where commands and skills live.
    ///
    /// Derived from the name, so a host called `other` looks in `.other` and a
    /// host called `picogent` looks in `.picogent`.
    #[must_use]
    pub fn project_dir(&self) -> String {
        format!(".{}", self.name)
    }
}

impl Paths {
    /// The user's home directory.
    #[must_use]
    pub fn home(&self) -> &Path {
        &self.home
    }
}

impl Identity {
    /// An identity for a host that keeps everything under one directory.
    ///
    /// The name is a parameter because it is not the engine's to choose: the
    /// user agent, the container names and the project's dot-directory all come
    /// from it.
    #[must_use]
    pub fn under(
        name: impl Into<String>,
        version: impl Into<String>,
        root: impl Into<PathBuf>,
        home: impl Into<PathBuf>,
    ) -> Self {
        let root = root.into();
        Identity::new(
            name,
            version,
            Paths {
                home: home.into(),
                config_dir: root.join("config"),
                data_dir: root.join("data"),
                state_dir: root.join("state"),
                cache_dir: root.join("cache"),
                database: root.join("data").join("state.db"),
            },
        )
    }

    /// An identity for a host that has not chosen one.
    ///
    /// The name is deliberately not any product's: an engine that defaults to a
    /// particular brand is not branding-agnostic. Two hosts that both take this
    /// share a name and a directory, so it is for one host per process — which
    /// is what a test is, and what a host that has not finished choosing is
    /// not.
    #[must_use]
    pub fn anonymous() -> Self {
        Identity::under("engine", "0.0.0", std::env::temp_dir(), std::env::temp_dir())
    }
}
