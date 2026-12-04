//! The paths of the base's own accounts (`hlse::kernel::RESERVED`): the kernels the base
//! lends every request slot's progress and the whole arena writable are the built-in packages'
//! alone. A deployment's module that registers a kernel at such a path, or below it, does not
//! load; neither does a built-in module that registers one twice.
//!
//! The modules are written in WebAssembly text against the module boundary itself, each `main`
//! registering kernels at the paths a case names.

#![cfg(test)]

use registry::{Budget, Error, Module, Objects, Registry};

/// A module of this base's ABI whose `main` registers a kernel at each of `paths`, its entries
/// numbered from one; a kernel it is asked to compute answers nothing.
fn module(paths: &[&str]) -> Module {
    // The interface's name at 0, each path at 16 · (index + 1).
    let data: String = paths
        .iter()
        .enumerate()
        .map(|(index, path)| format!("(data (i32.const {}) \"{path}\")\n", 16 * (index + 1)))
        .collect();
    let main: String = paths
        .iter()
        .enumerate()
        .map(|(index, path)| {
            format!(
                "(drop (call $register (i32.const 0) (i32.const 6) (i32.const {}) \
                 (i32.const {}) (i32.const {}) (i32.const 0)))\n",
                16 * (index + 1),
                path.len(),
                index + 1
            )
        })
        .collect();
    let text = format!(
        r#"(module
            (@custom "hlse_abi" "{identity}")
            (import "hlse" "register"
                (func $register (param i32 i32 i32 i32 i32 i32) (result i32)))
            (memory (export "memory") 1)
            (data (i32.const 0) "Kernel")
            {data}
            (func (export "hlse_alloc") (param i32) (result i32) i32.const 1024)
            (func (export "hlse_free") (param i32 i32))
            (func (export "hlse_invoke")
                (param i32 i32 i32 i32 i32) (result i64)
                unreachable)
            (func (export "main") (param i32 i32) (result i32)
                {main}
                i32.const 0))"#,
        identity = hlse::abi::IDENTITY
    );
    Module::new(&wat::parse_str(text).expect("the module parses")).expect("the module compiles")
}

/// The registry of the built-in module registering `builtins` and a deployment's registering
/// `deployment`.
fn load(builtins: &[&str], deployment: &[&str]) -> registry::Result<Registry> {
    Registry::new(
        Some(&module(builtins)),
        Some(&module(deployment)),
        Objects::new(
            std::sync::Arc::new(registry::Unread),
            std::sync::Arc::new(registry::Discard),
            std::sync::Arc::new(registry::Unreachable),
        ),
        Budget::MODEL,
    )
}

/// The reason a load was refused for.
fn refused(loaded: registry::Result<Registry>) -> String {
    match loaded {
        Err(Error::Load(reason)) => reason,
        Err(other) => panic!("expected a refused load, not {other:?}"),
        Ok(_) => panic!("expected a refused load, and both modules loaded"),
    }
}

/// A deployment's kernel at a path of the base's step commit, at the operator's own path or a
/// path below it, would decide every request's length on the device: its module does not load,
/// and the reason names the path.
#[test]
fn a_deployment_registers_no_kernel_at_a_path_of_the_base_accounts() {
    let builtins = [
        "prepare_inputs",
        "commit",
        "compact_entries",
        "commit_entries",
        "copy_pages",
    ];
    for path in ["commit", "commit/fast", "prepare_inputs", "copy_pages/bf16"] {
        let reason = refused(load(&builtins, &[path]));
        assert!(reason.contains(&format!("`{path}`")), "{reason}");
    }
}

/// A built-in package registers each of the base's accounts once: a second registration at or
/// below the path, which would cover the base's kernel library's, does not load.
#[test]
fn the_built_in_module_registers_an_account_kernel_once() {
    let reason = refused(load(&["commit", "attention", "commit/fast"], &[]));
    assert!(reason.contains("`commit/fast`"), "{reason}");
}

/// A path that only begins with an account's name is another operator's: the deployment covers
/// it as any other kernel, and the base's own kernel stays the built-in one.
#[test]
fn a_deployment_covers_every_other_kernel() {
    let registry = load(
        &["commit", "attention"],
        &["commits", "attention", "commit_window"],
    )
    .expect("both modules load");
    assert!(registry.resolves_in_deployment("Kernel", "attention"));
    assert!(registry.resolves_in_deployment("Kernel", "commits"));
    assert!(!registry.resolves_in_deployment("Kernel", "commit"));
}
