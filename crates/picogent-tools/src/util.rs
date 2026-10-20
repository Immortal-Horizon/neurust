//! The utilities the tools share.
//!
//! The text helpers are the engine's: the runner and the MCP transport use
//! them as much as the tools do, so they stayed where they were and are
//! re-exported here. The patch format is the toolbox's, because only the patch
//! tool reads one.

pub mod patch;

pub use picogent_engine::util::bom;
pub use picogent_engine::util::glob;
pub use picogent_engine::util::{
    Bom, DiffLine, DiffOp, GlobOptions, LineDiff, collapse_middle, estimate_tokens,
    fold_typography, format_line_numbers, glob_files, glob_paths, preview, render_diff_text,
    truncate_bytes, truncate_lines, unified_diff, wildcard_match,
};
