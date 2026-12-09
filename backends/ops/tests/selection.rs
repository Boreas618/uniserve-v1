//! Kernel selections kept in a root (`ops::selection`): a choice another process recorded is the
//! one this process is answered with, and the choice this process records is a file another
//! process reads.
//!
//! The roots are set once per process, so this suite runs in a process of its own.

use std::path::PathBuf;

/// The file a root keeps the choice of `problem` of `module` in: `<root>/<module>/<hex>`.
fn record(root: &std::path::Path, module: &str, problem: &[u8]) -> PathBuf {
    let name: String = problem.iter().map(|byte| format!("{byte:02x}")).collect();
    root.join(module).join(name)
}

#[test]
#[expect(
    clippy::disallowed_methods,
    reason = "integration test creates and reads temporary kernel-selection root files"
)]
fn a_root_carries_choices_between_processes() {
    let base = std::env::temp_dir().join(format!("hlse-selections-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&base);
    let (shipped, writable) = (base.join("shipped"), base.join("writable"));

    // Another process recorded the choice of one problem: in a read-only root a release shipped,
    // and of another in the writable root.
    let release = record(&shipped, "module", b"shipped");
    std::fs::create_dir_all(release.parent().unwrap()).unwrap();
    std::fs::write(&release, b"measured").unwrap();
    let earlier = record(&writable, "module", b"earlier");
    std::fs::create_dir_all(earlier.parent().unwrap()).unwrap();
    std::fs::write(&earlier, b"before").unwrap();

    ops::selection::set_roots((vec![shipped.clone()], writable.clone())).unwrap();

    // Each is what this process finds and is answered with, whatever it proposes.
    assert_eq!(
        ops::selection::find("module", b"shipped").unwrap(),
        Some(b"measured".to_vec())
    );
    assert_eq!(
        ops::selection::agree("module", b"earlier", b"mine").unwrap(),
        b"before"
    );

    // A problem no root records takes this process's proposal, which is recorded whole for the
    // next process, beside nothing else, and kept against a later proposal.
    assert_eq!(
        ops::selection::agree("module", b"new", b"mine").unwrap(),
        b"mine"
    );
    assert_eq!(
        std::fs::read(record(&writable, "module", b"new")).unwrap(),
        b"mine"
    );
    assert_eq!(
        ops::selection::agree("module", b"new", b"later").unwrap(),
        b"mine"
    );
    let files = std::fs::read_dir(writable.join("module")).unwrap().count();
    assert_eq!(files, 2);

    std::fs::remove_dir_all(&base).unwrap();
}
