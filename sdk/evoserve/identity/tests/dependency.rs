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

/// The identity of the crate `sdk` reaching the dependency `core`, with the source `path` of
/// `core` edited from `from` to `to` when an edit is given.
fn identity_of(
    sdk: &str,
    core: &[(&str, &str)],
    edit: Option<(&str, &str, &str)>,
) -> Result<String, evoserve_identity::Error> {
    let core: Vec<(&str, String)> = core
        .iter()
        .map(|&(source, text)| match edit {
            Some((path, from, to)) if path == source => {
                assert!(text.contains(from), "{path} holds `{from}`");
                (source, text.replacen(from, to, 1))
            }
            _ => (source, text.to_owned()),
        })
        .collect();
    let core: Vec<(&str, &str)> = core
        .iter()
        .map(|(path, text)| (*path, text.as_str()))
        .collect();
    identity_with(sdk, &core)
}

/// Asserts that each edit of `core` changes the identity of `sdk` reaching it.
fn assert_each_edit_changes(sdk: &str, core: &[(&str, &str)], edits: &[(&str, &str, &str)]) {
    let original = identity_of(sdk, core, None).unwrap_or_else(|error| panic!("{error}"));
    for &edit in edits {
        let edited = identity_of(sdk, core, Some(edit)).unwrap_or_else(|error| panic!("{error}"));
        assert_ne!(edited, original, "{edit:?} changes the identity");
    }
}

#[test]
fn items_reached_through_glob_imports_are_covered() {
    let core = [
        (
            "src/lib.rs",
            "pub mod storage;
             mod units;
             mod wire;

             pub use wire::*;",
        ),
        ("src/wire.rs", "mod layout;\n\npub use layout::*;"),
        (
            "src/wire/layout.rs",
            "pub struct Header {\n    pub length: u32,\n}",
        ),
        (
            "src/storage.rs",
            "use crate::units::*;

             pub struct Block {
                 pub size: Bytes,
             }",
        ),
        ("src/units.rs", "pub struct Bytes(pub u32);"),
    ];
    let sdk = "pub use evoserve_core::Header;\npub use evoserve_core::storage::Block;";

    assert_each_edit_changes(
        sdk,
        &core,
        &[
            // An item the crate names through two glob re-exports.
            ("src/wire/layout.rs", "pub length: u32", "pub length: u64"),
            // An item a reached item names through a glob import.
            ("src/units.rs", "pub u32", "pub u64"),
        ],
    );
}

#[test]
fn items_macros_expand_to_are_covered() {
    let core = [
        (
            "src/lib.rs",
            "pub mod handles;

             macro_rules! numbered {
                 ($name:ident) => {
                     pub struct $name(pub u32);
                 };
             }

             macro_rules! generated {
                 () => {
                     pub struct Generated {
                         pub width: u8,
                     }
                 };
             }

             numbered!(RequestId);
             generated!();

             pub struct Request {
                 pub id: RequestId,
                 pub generated: Generated,
             }",
        ),
        (
            "src/handles.rs",
            "verus! {

             pub struct Page {
                 pub offset: u64,
             }

             } // verus!",
        ),
    ];
    let sdk = "pub use evoserve_core::Request;\npub use evoserve_core::handles::Page;";

    assert_each_edit_changes(
        sdk,
        &core,
        &[
            // An item defined inside `verus! { .. }`.
            ("src/handles.rs", "pub offset: u64", "pub offset: u32"),
            // A macro that expands to the item a reached item names, given the name.
            (
                "src/lib.rs",
                "pub struct $name(pub u32);",
                "pub struct $name(pub u64);",
            ),
            (
                "src/lib.rs",
                "numbered!(RequestId);",
                "numbered!(RequestId);\nnumbered!(Other);",
            ),
            // A macro whose expansion declares the name itself.
            ("src/lib.rs", "pub width: u8", "pub width: u16"),
        ],
    );
}

#[test]
fn traits_of_bounds_and_where_clauses_are_covered() {
    let core = [(
        "src/lib.rs",
        "pub trait Encode {
             fn width() -> usize;
         }

         pub trait Measure {
             fn measure(&self) -> usize;
         }

         impl<T: Encode> Measure for T {
             fn measure(&self) -> usize {
                 T::width()
             }
         }

         pub struct Frame<T: Encode> {
             pub items: Vec<T>,
         }

         pub fn encoded<T>(value: &T) -> usize
         where
             T: Measure,
         {
             value.measure()
         }",
    )];
    let sdk = "pub use evoserve_core::{Frame, encoded};";

    assert_each_edit_changes(
        sdk,
        &core,
        &[
            // The trait of a generic parameter's bound.
            ("src/lib.rs", "fn width() -> usize;", "fn width() -> u32;"),
            // The trait of a `where` clause.
            (
                "src/lib.rs",
                "fn measure(&self) -> usize;",
                "fn measure(&self) -> u64;",
            ),
            // A blanket implementation of it for every type that meets a bound.
            (
                "src/lib.rs",
                "                 T::width()",
                "                 T::width() * 2",
            ),
        ],
    );
}

#[test]
fn re_exports_and_type_aliases_are_covered() {
    let core = [
        (
            "src/lib.rs",
            "pub mod a;

             pub use a::inner::Kind as WireKind;
             pub use a::inner as kinds;

             pub type Slot = Entry<u16>;

             pub struct Entry<T> {
                 pub value: T,
             }",
        ),
        ("src/a.rs", "pub mod inner;"),
        (
            "src/a/inner.rs",
            "pub enum Kind {
                 One,
                 Two,
             }

             pub struct Tag(pub u8);",
        ),
    ];
    let sdk = "pub use evoserve_core::{Slot, WireKind};\npub use evoserve_core::kinds::Tag;";

    assert_each_edit_changes(
        sdk,
        &core,
        &[
            // An item re-exported under another name, and through a renamed module.
            (
                "src/a/inner.rs",
                "One,\n                 Two,",
                "Two,\n                 One,",
            ),
            ("src/a/inner.rs", "pub u8", "pub u16"),
            // A type alias and the type it names.
            ("src/lib.rs", "Entry<u16>", "Entry<u32>"),
            ("src/lib.rs", "pub value: T,", "pub value: Option<T>,"),
        ],
    );
}

#[test]
fn a_path_within_the_dependency_that_names_nothing_fails() {
    // From the crate's root, from the parent module, and from a module the item's scope imports.
    for path in ["crate::missing::Thing", "super::Gone", "storage::Gone"] {
        let reached =
            format!("use crate::storage;\n\npub struct Reached {{\n    pub field: {path},\n}}");
        let core = [
            ("src/lib.rs", "pub mod reached;\npub mod storage;"),
            ("src/storage.rs", "pub struct Kept;"),
            ("src/reached.rs", reached.as_str()),
        ];

        let error = identity_with("pub use evoserve_core::reached::Reached;", &core).unwrap_err();
        assert_eq!(error.path, "src/reached.rs", "{path}");
    }
}
