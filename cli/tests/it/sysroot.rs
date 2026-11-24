//! `evoserve sysroot`: the directory of the sources the executable serves with, which
//! `EVOSERVE_SYSROOT` names over the executable's own (`compile::sysroot`).

use std::path::Path;
use std::process::{Command, Output};

/// `evoserve sysroot` run with `EVOSERVE_SYSROOT` set to `named`.
fn sysroot(named: &Path) -> Output {
    Command::new(env!("CARGO_BIN_EXE_evoserve"))
        .arg("sysroot")
        .env("EVOSERVE_SYSROOT", named)
        .output()
        .unwrap()
}

/// A directory `EVOSERVE_SYSROOT` names that holds the built-in packages is the sysroot, printed
/// alone on standard output, whatever the executable's own would be.
#[test]
fn the_variable_names_the_sysroot() {
    let named = tempfile::tempdir().unwrap();
    let builtins = named.path().join("packages/builtins");
    std::fs::create_dir_all(&builtins).unwrap();
    std::fs::write(builtins.join("Cargo.toml"), "").unwrap();

    let printed = sysroot(named.path());
    assert!(printed.status.success(), "{printed:?}");
    assert_eq!(
        String::from_utf8(printed.stdout).unwrap(),
        format!("{}\n", named.path().display())
    );
}

/// A directory `EVOSERVE_SYSROOT` names that holds no built-in packages is refused, naming the
/// variable and the file it lacks, rather than passed over for another sysroot.
#[test]
fn a_named_directory_without_built_in_packages_is_refused() {
    let named = tempfile::tempdir().unwrap();

    let refused = sysroot(named.path());
    assert!(!refused.status.success());
    let message = String::from_utf8_lossy(&refused.stderr);
    assert!(message.contains("EVOSERVE_SYSROOT"), "{message}");
    assert!(message.contains("packages/builtins/Cargo.toml"), "{message}");
}
