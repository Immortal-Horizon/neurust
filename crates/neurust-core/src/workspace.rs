//! Optional host-supplied project context discovery.

use crate::config::Config;
use crate::identity::Identity;
use crate::instructions::Instruction;
use crate::skill::Skill;
use crate::tool::WorkspaceFs;
use std::path::{Path, PathBuf};

/// Supplies project-derived prompt context to sessions that have a workspace.
///
/// Core does not discover files on its own. Hosts can install an adapter that
/// applies their path, parsing, and trust rules, or omit this capability for
/// applications that do not use project instructions and skills.
pub trait WorkspaceContextProvider: Send + Sync {
    /// Load instruction files named by `config` from host-approved asset roots.
    ///
    /// This method is the only route by which configured instruction files
    /// enter the engine. The default implementation keeps file access optional
    /// for hosts that do not install a filesystem adapter.
    fn discover_configured_instructions(
        &self,
        _config: &Config,
        _asset_roots: &[PathBuf],
        _workspace_root: Option<&Path>,
        _workspace_fs: Option<&dyn WorkspaceFs>,
    ) -> Vec<Instruction> {
        Vec::new()
    }

    /// Return exact absolute instruction paths outside `asset_roots` that need
    /// session approval before their contents can be sent to a model.
    fn external_instruction_paths(
        &self,
        _config: &Config,
        _asset_roots: &[PathBuf],
    ) -> Vec<PathBuf> {
        Vec::new()
    }

    /// Read a previously discovered and approved exact external instruction.
    fn read_external_instruction(&self, _path: &Path) -> Option<Instruction> {
        None
    }

    /// Expand bounded, root-confined imports through this host's filesystem
    /// adapter. Hosts without an instruction filesystem leave values intact.
    fn expand_instruction_imports(
        &self,
        instructions: Vec<Instruction>,
        _asset_roots: &[PathBuf],
        _workspace_root: Option<&Path>,
        _workspace_fs: Option<&dyn WorkspaceFs>,
    ) -> Vec<Instruction> {
        instructions
    }

    /// Discover skill directories from the current directory, workspace root,
    /// and host-selected asset roots. When `workspace_fs` is present, workspace
    /// skill files must be read through it rather than by opening host paths.
    fn discover_skills(
        &self,
        cwd: &Path,
        workspace_root: &Path,
        identity: &Identity,
        asset_roots: &[PathBuf],
        workspace_fs: Option<&dyn WorkspaceFs>,
    ) -> Vec<Skill>;

    /// Discover convention-based project instructions. When `workspace_fs` is
    /// present, implementations must use it for workspace files rather than
    /// opening host paths directly.
    fn discover_project_instructions(
        &self,
        cwd: &Path,
        workspace_root: &Path,
        identity: &Identity,
        workspace_fs: Option<&dyn WorkspaceFs>,
    ) -> Vec<Instruction>;
}
