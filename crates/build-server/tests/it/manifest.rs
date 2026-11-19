//! The package manifest, `package.toml` (design section 5.2): what it says, and
//! the manifests it refuses.

use std::fs;

use build_server::manifest::Manifest;

use crate::support::write;

/// Loads the manifest `text` from a package of no other file.
fn load(text: &str) -> Result<Manifest, String> {
    let root = tempfile::tempdir().unwrap();
    write(root.path(), &[(Manifest::FILE, text.as_bytes())]);
    Manifest::load(root.path()).map_err(|error| error.to_string())
}

/// A program package's manifest names its interface and implementation and its own parameters
/// with their defaults; a package without parameters states none.
#[test]
fn a_manifest_names_the_interface_the_implementation_and_its_parameters() {
    let manifest =
        load("op = \"program\"\nbackend = \"fcfs\"\n\n[parameters]\nbucket = 256\n").unwrap();
    assert_eq!(manifest.op, "program");
    assert_eq!(manifest.backend, "fcfs");
    assert_eq!(
        manifest.parameters.get("bucket"),
        Some(&toml::Value::Integer(256))
    );
    assert!(
        load("op = \"program\"\nbackend = \"fcfs\"\n")
            .unwrap()
            .parameters
            .is_empty()
    );
}

/// A manifest that states anything else, or names no interface or implementation, is refused.
#[test]
fn a_manifest_of_anything_else_is_refused() {
    for refused in [
        "op = \"program\"\nbackend = \"fcfs\"\ninterface_version = 6\n",
        "op = \"program\"\nbackend = \"fcfs\"\n\n[toolchain]\nversion = \"1.99.1\"\n",
        "op = \"program\"\n",
        "op = \"\"\nbackend = \"fcfs\"\n",
    ] {
        assert!(load(refused).is_err(), "{refused}");
    }
}

#[test]
fn a_package_missing_its_manifest_is_refused() {
    let root = tempfile::tempdir().unwrap();
    fs::write(root.path().join("lib.rs"), b"// a source\n").unwrap();
    assert!(Manifest::load(root.path()).is_err());
}
