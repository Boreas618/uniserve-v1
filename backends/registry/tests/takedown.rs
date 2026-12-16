//! A fault of the deployment's module after commit: the registration at
//! fault is taken down, and the key resolves to what it covered; a registration that covered
//! nothing is served again by a fresh instance of the module, under the same table.
//!
//! The two modules are written in WebAssembly text against the module boundary itself: the
//! built-in packages' module registers a model `m`, whose call launches the kernel `k`, and the
//! kernel `k` itself; the deployment's module registers its own `k` over the built-in one and a
//! kernel `trap` that covers nothing, and both of its kernels trap.

#![cfg(test)]

use registry::{Argument, Budget, Error, Module, Objects, Registry};

/// The data both modules hold: the names they register at, and the replies they give.
const DATA: &str = r#"
    (data (i32.const 0) "Model")
    (data (i32.const 8) "m")
    (data (i32.const 16) "Kernel")
    (data (i32.const 24) "k")
    (data (i32.const 32) "trap")
    ;; `Ok(())`, and `Ok` of no tensors.
    (data (i32.const 48) "\00")
    (data (i32.const 56) "\00\00")
"#;

/// A module of this base's ABI whose `main` is `main` and whose `hlse_invoke` is `invoke`.
fn module(main: &str, invoke: &str) -> Module {
    let text = format!(
        r#"(module
            (@custom "hlse_abi" "{identity}")
            (import "hlse" "register"
                (func $register (param i32 i32 i32 i32 i32 i32) (result i32)))
            (import "hlse" "call"
                (func $call (param i32 i32 i32 i32 i32) (result i32)))
            (memory (export "memory") 1)
            {DATA}
            (func (export "hlse_alloc") (param i32) (result i32) i32.const 1024)
            (func (export "hlse_free") (param i32 i32))
            (func (export "hlse_invoke")
                (param $dispatch i32) (param $entry i32) (param $method i32)
                (param $input i32) (param $len i32) (result i64)
                {invoke})
            (func (export "main") (param i32 i32) (result i32)
                {main}
                i32.const 0))"#,
        identity = hlse::abi::IDENTITY
    );
    Module::new(&wat::parse_str(text).expect("the module parses")).expect("the module compiles")
}

/// The reply at `pointer` of `len` bytes, packed as `hlse_invoke` returns it.
fn reply(pointer: u32, len: u32) -> String {
    format!("i64.const {}", hlse::abi::pack(pointer, len))
}

/// The built-in packages' module: the model `m` (entry 1), which launches `k`, and the kernel `k`
/// (entry 2).
fn builtins() -> Module {
    let main = "(drop (call $register (i32.const 0) (i32.const 5) (i32.const 8) (i32.const 1) \
                    (i32.const 1) (i32.const 0)))
                (drop (call $register (i32.const 16) (i32.const 6) (i32.const 24) (i32.const 1) \
                    (i32.const 2) (i32.const 0)))";
    let invoke = format!(
        "(if (i32.eq (local.get $entry) (i32.const 1))
            (then
                (drop (call $call (i32.const 24) (i32.const 1) (i32.const 0) (i32.const 0) \
                    (i32.const 0)))
                (return ({ok}))))
         (if (i32.eq (local.get $method) (i32.const 1)) (then (return ({none}))))
         {ok}",
        ok = reply(48, 1),
        none = reply(56, 2),
    );
    module(main, &invoke)
}

/// The deployment's module: the kernel `k` (entry 1) over the built-in one, and the kernel
/// `trap` (entry 2), which covers nothing; both trap.
fn deployment() -> Module {
    let main = "(drop (call $register (i32.const 16) (i32.const 6) (i32.const 24) (i32.const 1) \
                    (i32.const 1) (i32.const 0)))
                (drop (call $register (i32.const 16) (i32.const 6) (i32.const 32) (i32.const 4) \
                    (i32.const 2) (i32.const 0)))";
    module(main, "unreachable")
}

fn registry() -> Registry {
    Registry::new(
        Some(&builtins()),
        Some(&deployment()),
        Objects::new(
            std::sync::Arc::new(registry::Unread),
            std::sync::Arc::new(registry::Discard),
            std::sync::Arc::new(registry::Unreachable),
        ),
        Budget::MODEL,
    )
    .expect("both modules load")
}

/// Launches the kernel at `key` from the base, over no arguments.
fn launch(registry: &mut Registry, key: &str) -> registry::Result<Vec<u32>> {
    registry.call("Kernel", key, 1, &Vec::<Argument>::new())
}

/// A kernel of the deployment's module that traps inside a built-in model's call is the
/// registration at fault: it is taken down, and the model's next call runs the built-in kernel it
/// covered.
#[test]
fn a_deployment_kernel_that_faults_in_a_built_in_models_call_is_taken_down() {
    let mut registry = registry();
    assert!(registry.resolves_in_deployment("Kernel", "k"));

    let faulted = registry
        .invoke("Model", "m", 0, &[])
        .expect_err("the deployment's kernel traps in the model's call");
    assert!(matches!(faulted, Error::Ended(_)), "{faulted:?}");
    assert!(registry.resolves("Kernel", "k"));
    assert!(!registry.resolves_in_deployment("Kernel", "k"));
    assert_eq!(
        registry.taken_down(),
        [("Kernel".to_owned(), "k".to_owned())]
    );

    registry
        .invoke("Model", "m", 0, &[])
        .expect("the built-in kernel serves the model's call");
}

/// A kernel of the deployment's module that the base launches and that traps is taken down; it
/// stays down when the module's instance is loaded again.
#[test]
fn a_faulted_deployment_kernel_stays_down_when_its_instance_is_loaded_again() {
    let mut registry = registry();
    launch(&mut registry, "k").expect_err("the deployment's kernel traps");
    assert!(!registry.resolves_in_deployment("Kernel", "k"));
    assert!(registry.deployment_ended().is_some());

    registry
        .reinstantiate_deployment()
        .expect("the module loads again");
    assert!(registry.deployment_ended().is_none());
    assert!(registry.resolves("Kernel", "k"));
    assert!(!registry.resolves_in_deployment("Kernel", "k"));
    assert_eq!(launch(&mut registry, "k"), Ok(Vec::new()));
}

/// A kernel that covered nothing stays registered when it faults, and the module's instance
/// loaded again serves it; the built-in registration the deployment's `k` covers is still beneath
/// it, so unregistering `k` falls back to the built-in kernel.
#[test]
fn a_reloaded_deployment_keeps_every_registration_it_covers() {
    let mut registry = registry();
    launch(&mut registry, "trap").expect_err("the kernel traps");
    assert!(registry.resolves_in_deployment("Kernel", "trap"));
    assert!(registry.taken_down().is_empty());

    registry
        .reinstantiate_deployment()
        .expect("the module loads again");
    assert!(registry.resolves_in_deployment("Kernel", "trap"));
    assert!(registry.resolves_in_deployment("Kernel", "k"));

    assert!(registry.unregister("Kernel", "k"));
    assert!(!registry.resolves_in_deployment("Kernel", "k"));
    assert_eq!(launch(&mut registry, "k"), Ok(Vec::new()));
}

/// Taking down a prefix registration via a subkey unregisters the covering path (not the subkey)
/// and records the registered path in `taken_down`.
#[test]
fn take_down_via_prefix_subkey_unregisters_covering_path() {
    let mut registry = registry();
    assert!(registry.resolves_in_deployment("Kernel", "k/sub/variant"));
    assert!(registry.take_down("Kernel", "k/sub/variant"));
    assert!(!registry.resolves_in_deployment("Kernel", "k"));
    assert!(!registry.resolves_in_deployment("Kernel", "k/sub/variant"));
    assert_eq!(
        registry.taken_down(),
        [("Kernel".to_owned(), "k".to_owned())]
    );
}

/// Repeated `reinstantiate_deployment` rebuilds the wasmtime `Store` and reclaims old instances
/// and memories, succeeding far past `StoreLimits::instances(16)`.
#[test]
fn twenty_reinstantiations_do_not_exhaust_store_limits() {
    let mut registry = registry();
    for _ in 0..20 {
        launch(&mut registry, "trap").expect_err("deployment kernel traps");
        assert!(registry.deployment_ended().is_some());
        registry
            .reinstantiate_deployment()
            .expect("reinstantiation succeeds cleanly");
        assert!(registry.deployment_ended().is_none());
    }
}

/// `Argument::Borrow` on a tensor participates in joint borrow checking with `Argument::Write`
/// and triggers `Fault::Aliased`, and `Objects::inherit` is atomic on an invalid caller handle.
#[test]
fn borrow_argument_aliases_write_and_inherit_is_atomic() {
    use registry::{Access, Extent, Fault, Lifetime, check_operator_arguments};

    let mut objects = Objects::empty();
    let caller = objects.instantiate().unwrap();
    let callee = objects.instantiate().unwrap();
    objects.enter(caller);
    let h = objects
        .lend_payload(
            Objects::TENSOR_INTERFACE,
            1_u64,
            Extent::whole(),
            Access::Write,
            Lifetime::Mount,
        )
        .unwrap();

    // Borrow + Write on the same tensor must be refused as `Fault::Aliased`.
    let err = check_operator_arguments(
        objects.handles(),
        &[Argument::Borrow(h), Argument::Write(h)],
    )
    .expect_err("Borrow + Write on same tensor must alias");
    assert!(
        matches!(err, Fault::Aliased(handle) if handle == h),
        "{err:?}"
    );

    // `inherit` onto a bogus caller handle must leave the callee's handle intact.
    let there = objects.reborrow(caller, callee, h, Access::Read).unwrap();
    assert!(objects.inherit(callee, caller, there, 999_999).is_err());
    objects.enter(callee);
    assert!(objects.handles().info(there).is_ok());
    objects.inherit(callee, caller, there, h).unwrap();
}

/// A deployment kernel mounted at prefix `"k"` that traps when invoked via a subkey
/// (`"k/sub/variant"`) — whether called from the host (`Registry::call`) or from a built-in
/// model (`hlse::call`) — settles through `hlse_core::Registry::end_call`, takes down the
/// covering path `"k"`, leaves zero leaked active calls, and falls back to the built-in kernel.
#[test]
fn prefix_subkey_kernel_fault_settles_covering_path_via_end_call() {
    // 1. Direct host call via subkey.
    let mut reg = registry();
    launch(&mut reg, "k/sub/variant").expect_err("deployment prefix kernel traps");
    assert!(!reg.resolves_in_deployment("Kernel", "k"));
    assert!(reg.resolves("Kernel", "k/sub/variant"));
    assert_eq!(reg.table().active_calls("Kernel", "k"), 0);
    assert_eq!(reg.taken_down(), [("Kernel".to_owned(), "k".to_owned())]);

    // 2. Wasm-to-Wasm `hlse::call` from a built-in model via subkey `"k/sub"`.
    let builtins_sub = {
        let data = r#"
            (data (i32.const 0) "Model")
            (data (i32.const 8) "m")
            (data (i32.const 16) "Kernel")
            (data (i32.const 24) "k")
            (data (i32.const 32) "k/sub")
            (data (i32.const 48) "\00")
            (data (i32.const 56) "\00\00")
        "#;
        let text = format!(
            r#"(module
                (@custom "hlse_abi" "{identity}")
                (import "hlse" "register"
                    (func $register (param i32 i32 i32 i32 i32 i32) (result i32)))
                (import "hlse" "call"
                    (func $call (param i32 i32 i32 i32 i32) (result i32)))
                (memory (export "memory") 1)
                {data}
                (func (export "hlse_alloc") (param i32) (result i32) i32.const 1024)
                (func (export "hlse_free") (param i32 i32))
                (func (export "hlse_invoke")
                    (param $dispatch i32) (param $entry i32) (param $method i32)
                    (param $input i32) (param $len i32) (result i64)
                    (if (i32.eq (local.get $entry) (i32.const 1))
                        (then
                            (drop (call $call (i32.const 32) (i32.const 5) (i32.const 0) (i32.const 0)
                                (i32.const 0)))
                            (return ({ok}))))
                    (if (i32.eq (local.get $method) (i32.const 1)) (then (return ({none}))))
                    {ok})
                (func (export "main") (param i32 i32) (result i32)
                    (drop (call $register (i32.const 0) (i32.const 5) (i32.const 8) (i32.const 1)
                        (i32.const 1) (i32.const 0)))
                    (drop (call $register (i32.const 16) (i32.const 6) (i32.const 24) (i32.const 1)
                        (i32.const 2) (i32.const 0)))
                    i32.const 0))"#,
            identity = hlse::abi::IDENTITY,
            ok = reply(48, 1),
            none = reply(56, 2),
        );
        Module::new(&wat::parse_str(text).expect("wat parses")).expect("module compiles")
    };
    let mut reg2 = Registry::new(
        Some(&builtins_sub),
        Some(&deployment()),
        Objects::new(
            std::sync::Arc::new(registry::Unread),
            std::sync::Arc::new(registry::Discard),
            std::sync::Arc::new(registry::Unreachable),
        ),
        Budget::MODEL,
    )
    .expect("both modules load");
    reg2.invoke("Model", "m", 0, &[])
        .expect_err("deployment kernel traps via subkey inside model call");
    assert!(!reg2.resolves_in_deployment("Kernel", "k"));
    assert_eq!(reg2.table().active_calls("Model", "m"), 0);
    assert_eq!(reg2.table().active_calls("Kernel", "k"), 0);
    assert_eq!(reg2.taken_down(), [("Kernel".to_owned(), "k".to_owned())]);
    reg2.invoke("Model", "m", 0, &[])
        .expect("built-in kernel serves subsequent subkey call");
}

/// Calling a covered deployment kernel after `deployment_ended` is already set returns
/// `Error::Ended` without spuriously taking down the kernel that never ran.
#[test]
fn ended_deployment_refuses_other_kernels_without_taking_them_down() {
    let mut reg = registry();
    launch(&mut reg, "trap").expect_err("uncovered kernel traps and ends deployment");
    assert!(reg.deployment_ended().is_some());
    assert!(reg.resolves_in_deployment("Kernel", "k"));

    let err = launch(&mut reg, "k").expect_err("ended deployment refuses call to k");
    assert!(matches!(err, Error::Ended(_)), "{err:?}");
    assert!(
        reg.resolves_in_deployment("Kernel", "k"),
        "k never ran and must stay registered until reinstantiation"
    );
    assert!(reg.taken_down().is_empty());
    assert_eq!(reg.table().active_calls("Kernel", "k"), 0);
}

/// When a deployment kernel `outer` launches a nested deployment kernel `inner` that traps, only
/// the innermost faulted kernel `inner` is taken down through `end_call`; `outer` remains mounted
/// after `reinstantiate_deployment` and both mount points balance back to zero active calls.
#[test]
fn nested_deployment_kernel_fault_takes_down_only_innermost_kernel() {
    let make_module = |main: &str, invoke: &str| {
        let data = r#"
            (data (i32.const 0) "Kernel")
            (data (i32.const 8) "outer")
            (data (i32.const 16) "inner")
            (data (i32.const 48) "\00")
            (data (i32.const 56) "\00\00")
        "#;
        let text = format!(
            r#"(module
                (@custom "hlse_abi" "{identity}")
                (import "hlse" "register"
                    (func $register (param i32 i32 i32 i32 i32 i32) (result i32)))
                (import "hlse" "call"
                    (func $call (param i32 i32 i32 i32 i32) (result i32)))
                (memory (export "memory") 1)
                {data}
                (func (export "hlse_alloc") (param i32) (result i32) i32.const 1024)
                (func (export "hlse_free") (param i32 i32))
                (func (export "hlse_invoke")
                    (param $dispatch i32) (param $entry i32) (param $method i32)
                    (param $input i32) (param $len i32) (result i64)
                    {invoke})
                (func (export "main") (param i32 i32) (result i32)
                    {main}
                    i32.const 0))"#,
            identity = hlse::abi::IDENTITY,
        );
        Module::new(&wat::parse_str(text).expect("wat parses")).expect("module compiles")
    };

    let main_both = "(drop (call $register (i32.const 0) (i32.const 6) (i32.const 8) (i32.const 5) \
                        (i32.const 1) (i32.const 0)))
                     (drop (call $register (i32.const 0) (i32.const 6) (i32.const 16) (i32.const 5) \
                        (i32.const 2) (i32.const 0)))";
    let builtins_mod = make_module(
        main_both,
        &format!(
            "(if (i32.eq (local.get $method) (i32.const 1)) (then (return ({none})))) {ok}",
            ok = reply(48, 1),
            none = reply(56, 2),
        ),
    );
    let deploy_mod = make_module(
        main_both,
        &format!(
            "(if (i32.eq (local.get $entry) (i32.const 1))
                (then
                    (drop (call $call (i32.const 16) (i32.const 5) (i32.const 0) (i32.const 0)
                        (i32.const 0)))
                    (return ({none}))))
             unreachable",
            none = reply(56, 2),
        ),
    );

    let mut reg = Registry::new(
        Some(&builtins_mod),
        Some(&deploy_mod),
        Objects::new(
            std::sync::Arc::new(registry::Unread),
            std::sync::Arc::new(registry::Discard),
            std::sync::Arc::new(registry::Unreachable),
        ),
        Budget::MODEL,
    )
    .expect("both modules load");

    launch(&mut reg, "outer").expect_err("inner deployment kernel traps");
    assert_eq!(reg.table().active_calls("Kernel", "outer"), 0);
    assert_eq!(reg.table().active_calls("Kernel", "inner"), 0);
    assert!(
        reg.resolves_in_deployment("Kernel", "outer"),
        "outer kernel did not trap itself and must stay registered"
    );
    assert!(
        !reg.resolves_in_deployment("Kernel", "inner"),
        "innermost faulted kernel must be taken down via end_call"
    );
    assert_eq!(
        reg.taken_down(),
        [("Kernel".to_owned(), "inner".to_owned())]
    );

    reg.reinstantiate_deployment()
        .expect("reinstantiation restores outer while inner stays fallen back");
    assert!(reg.resolves_in_deployment("Kernel", "outer"));
    assert!(!reg.resolves_in_deployment("Kernel", "inner"));
    assert_eq!(launch(&mut reg, "outer"), Ok(Vec::new()));
}
