//! The ABI identity follows what the sources compile to: an edit of comments, documentation,
//! formatting, lint settings or tests keeps it, and an edit of the boundary changes it.

use evoserve_identity::identity;

/// A boundary in the shape of the interface crate's: an argument entry of fixed layout, the
/// kinds it states, its size, an interface and an import's caller.
const BOUNDARY: &str = r#"
//! The byte layout at the module boundary.

use serde::{Deserialize, Serialize};

/// The kind of an argument.
#[repr(u32)]
pub enum ArgKind {
    Read = 0,
    Write = 1,
}

/// One argument of an operator call: 24 bytes, little-endian.
#[derive(Clone, Copy, Debug)]
#[repr(C)]
pub struct ArgEntry {
    pub kind: u32,
    pub reserved: u32,
    pub value: [u64; 2],
}

/// The bytes of one [`ArgEntry`].
pub const ARG_ENTRY: usize = 24;

#[derive(Serialize, Deserialize)]
pub struct Page {
    pub offset: u64,
    pub length: u64,
}

#[interface(name = "AllocatorHost")]
pub trait AllocatorHostObject: Send {
    /// The pages the base holds in arena `arena`.
    fn held(&self, arena: u32, from: u64) -> Vec<Page>;
}

/// Calls the base's `call` import on `entries`.
pub fn call(entries: &[ArgEntry]) -> u64 {
    let pointer = entries.as_ptr() as u64;
    (pointer << 32) | entries.len() as u64
}
"#;

/// [`BOUNDARY`] with other comments and documentation, another formatting, lint settings and a
/// test module, none of which reaches compiled code.
const BOUNDARY_RESTATED: &str = r#"
//! The byte layout at the module boundary: how the base and a module call each other.
//!
//! Every value below crosses linear memory.

#![allow(clippy::module_name_repetitions)]

use serde::{Deserialize, Serialize};

/** The kind of an argument, as the base reads it. */
#[repr(u32)]
pub enum ArgKind { Read = 0, Write = 1 }

// The layout the kernels' C header repeats.
#[derive(Clone, Copy, Debug)]
#[repr(C)]
#[must_use]
pub struct ArgEntry
{
    pub kind: u32, // An `ArgKind`.
    pub reserved: u32,
    /* The argument, as its kind states. */ pub value: [u64; 2],
}

#[doc = "The bytes of one entry."]
pub const ARG_ENTRY: usize = 24;

#[derive(Serialize, Deserialize)]
pub struct Page { pub offset: u64, pub length: u64 }

#[interface(name = "AllocatorHost")]
pub trait AllocatorHostObject: Send {
    /// The pages the base holds in arena `arena` that start at byte `from` or later, by offset.
    fn held(&self, arena: u32, from: u64) -> Vec<Page>;
}

#[expect(clippy::cast_possible_truncation, reason = "a wasm32 pointer fits 32 bits")]
pub fn call(entries: &[ArgEntry]) -> u64 {
    let pointer = entries.as_ptr() as u64;

    // The pointer in the high word, the length in the low one.
    (pointer << 32)
        | entries.len() as u64
}

#[cfg(test)]
mod tests {
    #[test]
    fn packs() {
        assert_eq!(super::call(&[]) & 0xffff_ffff, 0);
    }
}
"#;

fn identity_of(text: &str) -> String {
    identity([("src/abi.rs", text)], &[]).unwrap_or_else(|error| panic!("{error}"))
}

#[test]
fn comments_documentation_formatting_lints_and_tests_keep_the_identity() {
    assert_eq!(identity_of(BOUNDARY), identity_of(BOUNDARY_RESTATED));
}

#[test]
fn every_edit_of_the_boundary_changes_the_identity() {
    let edits = [
        // A type's layout: an array's length, a field's type, the order of fields.
        ("pub value: [u64; 2],", "pub value: [u64; 3],"),
        ("pub reserved: u32,", "pub reserved: u64,"),
        (
            "pub kind: u32,\n    pub reserved: u32,",
            "pub reserved: u32,\n    pub kind: u32,",
        ),
        ("#[repr(C)]", "#[repr(C, packed)]"),
        // An enumeration's discriminant and a constant's value.
        ("Write = 1,", "Write = 2,"),
        (
            "pub const ARG_ENTRY: usize = 24;",
            "pub const ARG_ENTRY: usize = 32;",
        ),
        // A serialized type's fields, which its encoding follows.
        ("pub length: u64,", "pub length: u32,"),
        // An interface method's signature and the interface's name.
        (
            "fn held(&self, arena: u32, from: u64)",
            "fn held(&self, from: u64, arena: u32)",
        ),
        (r#"name = "AllocatorHost""#, r#"name = "Allocator""#),
        // How an import's caller packs its arguments.
        ("(pointer << 32)", "(pointer << 16)"),
    ];

    let original = identity_of(BOUNDARY);
    for (from, to) in edits {
        assert!(BOUNDARY.contains(from), "the boundary holds `{from}`");
        let edited = BOUNDARY.replacen(from, to, 1);
        assert_ne!(
            identity_of(&edited),
            original,
            "`{from}` to `{to}` changes the identity"
        );
    }
}

#[test]
fn spacing_and_commas_that_change_the_syntax_are_told_apart() {
    // `a && b` and `a & &b` are both Rust and compute differently.
    let and = "pub fn f(a: bool, b: bool) -> bool { a && b }";
    let bitand = "pub fn f(a: bool, b: bool) -> bool { a & &b }";
    assert_ne!(identity_of(and), identity_of(bitand));

    // `(u32,)` is a tuple of one element and `(u32)` the element's type itself.
    let tuple = "pub fn f(value: (u32,)) {}";
    let scalar = "pub fn f(value: (u32)) {}";
    assert_ne!(identity_of(tuple), identity_of(scalar));
}

#[test]
fn identity_covers_every_source_by_its_path() {
    let one = identity(
        [("src/a.rs", "pub struct A;"), ("src/b.rs", "pub struct B;")],
        &[],
    )
    .unwrap();
    let reordered = identity(
        [("src/b.rs", "pub struct B;"), ("src/a.rs", "pub struct A;")],
        &[],
    )
    .unwrap();
    let moved = identity(
        [
            ("src/a.rs", "pub struct A; pub struct B;"),
            ("src/b.rs", ""),
        ],
        &[],
    )
    .unwrap();
    let without = identity([("src/a.rs", "pub struct A;")], &[]).unwrap();

    assert_eq!(one, reordered);
    assert_ne!(one, moved);
    assert_ne!(one, without);
}

#[test]
fn a_source_that_does_not_parse_is_refused_by_path() {
    let error = identity([("src/broken.rs", "pub struct {")], &[]).unwrap_err();
    assert_eq!(error.path, "src/broken.rs");
}
