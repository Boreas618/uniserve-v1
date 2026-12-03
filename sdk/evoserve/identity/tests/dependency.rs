//! The identity covers the items of a path dependency the crate reaches, and only those: an edit
//! of a reached item's layout changes it, an edit of an item nothing reaches keeps it.

use evoserve_identity::{Dependency, identity};

/// A dependency in the shape of `evoserve-core`: items inside `verus! { .. }`, a root that
/// re-exports a module's items, a glob re-export, an implementation in another module than its
/// type's, and items the crate does not reach.
const CORE: &[(&str, &str)] = &[
    (
        "src/lib.rs",
        "pub mod decision;
         pub mod handles;
         pub mod ledger;
         pub mod storage;

         pub use handles::{Access, Extent};",
    ),
    (
        "src/decision.rs",
        "pub struct Pick {
             pub position: u32,
         }",
    ),
    (
        "src/handles.rs",
        "use crate::ledger::Generation;

         verus! {

         /// What the holder of a handle may do with its object.
         #[derive(Clone, Copy)]
         pub enum Access {
             Read,
             Write,
         }

         impl Access {
             pub fn writes(self) -> bool {
                 matches!(self, Access::Write)
             }
         }

         pub open spec fn spec_writes(access: Access) -> bool
             recommends
                 match access {
                     Access::Read => true,
                     Access::Write => true,
                 },
         {
             access == Access::Write
         }

         pub struct Extent {
             pub offset: u64,
             pub length: u64,
         }

         pub struct Handle {
             pub generation: Generation,
         }

         } // verus!

         #[cfg(test)]
         mod tests;",
    ),
    (
        "src/ledger.rs",
        "pub struct Generation(pub u32);

         pub struct Ledger {
             pub entries: Vec<u64>,
         }",
    ),
    (
        "src/storage.rs",
        "mod encoding;

         pub use encoding::*;

         verus! {

         #[cfg_attr(feature = \"serde\", derive(serde::Serialize, serde::Deserialize))]
         pub enum Medium {
             Device,
             Host,
         }

         pub open spec fn unrelated() -> u32 {
             1
         }

         } // verus!",
    ),
    (
        "src/storage/encoding.rs",
        "pub const MEDIA: usize = 2;

         impl crate::storage::Medium {
             pub const fn count() -> usize {
                 MEDIA
             }
         }",
    ),
];

/// A crate that reaches the dependency as the interface crate does: a module re-exported whole,
/// an item re-exported from the dependency's root and an item of one of its modules.
const SDK: &str = "pub use evoserve_core::decision;
                   pub use evoserve_core::{Access, storage::Medium};";

fn identity_with(sdk: &str, core: &[(&str, &str)]) -> Result<String, evoserve_identity::Error> {
    identity(
        [("src/lib.rs", sdk)],
        &[Dependency {
            name: "evoserve_core",
            sources: core.to_vec(),
        }],
    )
}

/// The identity with the dependency's source `path` edited from `from` to `to`.
fn edited(path: &str, from: &str, to: &str) -> String {
    let core: Vec<(&str, String)> = CORE
        .iter()
        .map(|&(source, text)| {
            assert!(
                source != path || text.contains(from),
                "{path} holds `{from}`"
            );
            let text = match source == path {
                true => text.replacen(from, to, 1),
                false => text.to_owned(),
            };
            (source, text)
        })
        .collect();
    let core: Vec<(&str, &str)> = core
        .iter()
        .map(|(path, text)| (*path, text.as_str()))
        .collect();
    identity_with(SDK, &core).unwrap_or_else(|error| panic!("{error}"))
}

fn original() -> String {
    identity_with(SDK, CORE).unwrap_or_else(|error| panic!("{error}"))
}

#[test]
fn every_edit_of_a_reached_item_changes_the_identity() {
    let edits = [
        // A variant of an enumeration re-exported from the root, in a `verus!` body.
        (
            "src/handles.rs",
            "Read,\n             Write,",
            "Write,\n             Read,",
        ),
        // A method of its implementation.
        (
            "src/handles.rs",
            "matches!(self, Access::Write)",
            "matches!(self, Access::Read)",
        ),
        // A variant and the encoding attributes of an enumeration of a module.
        ("src/storage.rs", "Host,", "Host,\n             Disk,"),
        ("src/storage.rs", "serde::Deserialize", "serde::Serialize"),
        // A constant an implementation in another module reaches.
        (
            "src/storage/encoding.rs",
            "MEDIA: usize = 2",
            "MEDIA: usize = 3",
        ),
        // A field of a module re-exported whole.
        ("src/decision.rs", "pub position: u32", "pub position: u64"),
    ];

    let original = original();
    for (path, from, to) in edits {
        assert_ne!(
            edited(path, from, to),
            original,
            "`{from}` to `{to}` in {path}"
        );
    }
}

#[test]
fn edits_of_items_nothing_reaches_and_of_comments_keep_the_identity() {
    let edits = [
        // Items of a reached module's `verus!` body that the crate does not name.
        ("src/handles.rs", "pub length: u64", "pub length: u32"),
        (
            "src/handles.rs",
            "pub generation: Generation",
            "pub generation: u64",
        ),
        // The body of a function after a clause that holds braces of its own.
        (
            "src/handles.rs",
            "access == Access::Write",
            "access != Access::Read",
        ),
        ("src/storage.rs", "1\n", "2\n"),
        // A module nothing reaches.
        ("src/ledger.rs", "Vec<u64>", "Vec<u32>"),
        // Documentation and comments of a reached item.
        (
            "src/handles.rs",
            "/// What the holder",
            "/// Whatever the holder",
        ),
        ("src/handles.rs", "} // verus!", "} // The end of `verus!`."),
    ];

    let original = original();
    for (path, from, to) in edits {
        assert_eq!(
            edited(path, from, to),
            original,
            "`{from}` to `{to}` in {path}"
        );
    }
}

#[test]
fn a_reference_the_dependency_lacks_is_refused() {
    let error = identity_with("pub use evoserve_core::Missing;", CORE).unwrap_err();
    assert_eq!(error.path, "evoserve_core::Missing");
}
