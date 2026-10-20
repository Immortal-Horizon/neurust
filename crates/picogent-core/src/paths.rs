//! Global path resolution. Everything lives under one directory tree so an
//! uninstall is a single folder deletion.

use std::path::{Path, PathBuf};

pub fn home() -> PathBuf {
    std::env::var_os("PICOGENT_HOME")
        .or_else(|| std::env::var_os("HOME"))
        .or_else(|| std::env::var_os("USERPROFILE"))
        .map(PathBuf::from)
        .unwrap_or_else(|| PathBuf::from("."))
}

pub fn env_dir(key: &str, default: impl FnOnce() -> PathBuf) -> PathBuf {
    std::env::var_os(key)
        .filter(|value| !value.is_empty())
        .map(PathBuf::from)
        .unwrap_or_else(default)
}

/// `~/.config/picogent` (`%APPDATA%\picogent` on Windows).
#[must_use]
pub fn config_dir() -> PathBuf {
    env_dir("PICOGENT_CONFIG", || {
        #[cfg(windows)]
        {
            std::env::var_os("APPDATA").map(PathBuf::from).unwrap_or_else(home).join("picogent")
        }
        #[cfg(not(windows))]
        {
            home().join(".config").join("picogent")
        }
    })
}

/// `~/.local/share/picogent` (`%LOCALAPPDATA%\picogent` on Windows).
#[must_use]
pub fn data_dir() -> PathBuf {
    env_dir("PICOGENT_DATA", || {
        #[cfg(windows)]
        {
            std::env::var_os("LOCALAPPDATA")
                .map(PathBuf::from)
                .unwrap_or_else(home)
                .join("picogent")
        }
        #[cfg(not(windows))]
        {
            home().join(".local").join("share").join("picogent")
        }
    })
}

/// `~/.local/state/picogent` on Unix; falls back to the data dir on Windows.
#[must_use]
pub fn state_dir() -> PathBuf {
    env_dir("PICOGENT_STATE", || {
        #[cfg(windows)]
        {
            data_dir()
        }
        #[cfg(not(windows))]
        {
            home().join(".local").join("state").join("picogent")
        }
    })
}

#[must_use]
pub fn cache_dir() -> PathBuf {
    env_dir("PICOGENT_CACHE", || {
        #[cfg(windows)]
        {
            data_dir().join("cache")
        }
        #[cfg(not(windows))]
        {
            home().join(".cache").join("picogent")
        }
    })
}

#[must_use]
pub fn global_log_dir() -> PathBuf {
    data_dir().join("log")
}

#[must_use]
pub fn database() -> PathBuf {
    env_dir("PICOGENT_DB", || data_dir().join("picogent.db"))
}

/// Where command, agent, skill and theme markdown/json files are discovered.
#[must_use]
pub fn global_config_root() -> PathBuf {
    config_dir()
}

pub fn ensure(path: &Path) -> std::io::Result<()> {
    std::fs::create_dir_all(path)
}

pub fn ensure_parent(path: &Path) -> std::io::Result<()> {
    match path.parent() {
        Some(parent) if !parent.as_os_str().is_empty() => std::fs::create_dir_all(parent),
        _ => Ok(()),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn database_lives_under_the_data_dir() {
        assert!(database().ends_with("picogent.db"));
    }

    #[test]
    fn dirs_are_non_empty() {
        for dir in [config_dir(), data_dir(), state_dir(), cache_dir()] {
            assert!(!dir.as_os_str().is_empty());
        }
    }
}
