//! The read exemption that makes spilled tool output usable.
//!
//! A spilled file lands outside the workspace, so without an exemption `read`
//! would prompt for `external_directory` on every one — and a prompt per
//! truncated tool result is a prompt people answer `a` without reading, which
//! makes the exemption pointless and the feature noise.
//!
//! So the exemption exists, and these tests are about its *edges*, because the
//! failure it must not become is "the model may read anywhere the harness keeps
//! files". Everything here is a policy assertion against the real root; nothing
//! is written, so the suite does not need to redirect `PICOGENT_DATA` — which it
//! could not anyway, `set_var` being `unsafe` in edition 2024.

use picogent_engine::tool::{Tool, spill};

/// The exemption is keyed on the read action.
///
/// `is_readable_spill` asks the tool what action it is gated by. If a writing
/// tool ever reported `read`, the exemption would silently extend to it, and this
/// is the assertion that says so before that happens.
#[test]
fn the_exemption_is_keyed_on_the_read_action() {
    assert_eq!(picogent_engine::tool::read::ReadTool.permission_action(), "read");
    assert_ne!(
        picogent_engine::tool::write::WriteTool::new(Default::default()).permission_action(),
        "read",
        "if writes claimed the read action, `is_readable_spill` would exempt them too"
    );
}

/// Only the one directory is exempt.
///
/// The siblings are the interesting cases: `tool-output.txt` and `tool-output-old`
/// sit beside it and a prefix check would call both a match. `root()` itself is
/// also not a match, or the whole directory would be readable as if it were a
/// file.
#[test]
fn only_the_spill_directory_is_exempt() {
    let root = spill::root(&picogent_engine::identity::Identity::anonymous());

    assert!(
        spill::contains(&root, &root.join("ses_1").join("call_1.txt")),
        "a real spill is exempt"
    );
    assert!(!spill::contains(&root, &root), "the root itself must not be a match");

    let parent = root.parent().expect("the spill root has a parent");
    for outside in [
        root.parent().unwrap().join("picogent.db"),
        root.parent().unwrap().join("sessions"),
        parent.join("tool-output.txt"),
        parent.join("tool-output-old").join("x.txt"),
        parent.join("tooloutput").join("x.txt"),
    ] {
        assert!(!spill::contains(&root, &outside), "{outside:?} was called a match");
    }
}

/// A path spelled as an escape still resolves to a real decision.
///
/// `tool-output/ses_1/../../tool-output/ses_1/call_1.txt` names the same file as
/// the plain spelling. Containment is computed on the normalised path, so both
/// agree — and a `..` that climbs above the root does not come back in.
#[test]
fn containment_is_decided_on_the_resolved_path() {
    let root = spill::root(&picogent_engine::identity::Identity::anonymous());
    let inside = root.join("ses_1").join("call_1.txt");
    let roundabout = root.join("ses_1").join("..").join("ses_1").join("call_1.txt");
    assert!(spill::contains(&root, &inside));
    assert!(spill::contains(&root, &roundabout), "{roundabout:?} should resolve to {inside:?}");

    let above = root.join("..").join("elsewhere.txt");
    assert!(!spill::contains(&root, &above), "{above:?} climbed out and came back");
}
