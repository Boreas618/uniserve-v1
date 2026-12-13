//! Composition of decisions through the registry: a schedule mounted at `schedule` divides each
//! decision it is lent between the schedules mounted at its child paths, which it calls through
//! the base (`hlse::interface::mounted`), each call holding a share of its mount point on the
//! permission map until it returns. The test deployment (`tests/composition`) mounts a
//! hierarchical schedule by role with `Arrival` children, the decode child trapping on a marked
//! request, and one by tenant with a child path nothing is mounted at.

#![cfg(test)]

mod common;

use std::sync::OnceLock;

use common::build_package_wasm;

use hlse::decision::Brand;
use hlse::interface::Stub;
use hlse::objects::Scheduler;
use hlse::request::{Request, RequestId};
use hlse::schedule::{Budget as StepBudget, Group, Schedule as _};
use registry::{Access, Budget, Error, Module, Objects, Registry};

const INTERFACE: &str = "Schedule";

const BUDGET: Budget = Budget {
    fuel: 100_000_000,
    memory: 128 << 20,
    deadline_ms: 5_000,
};

/// The test deployment's module, built once for wasm32 with the cargo that runs the test.
fn module() -> Module {
    static BYTES: OnceLock<Vec<u8>> = OnceLock::new();
    let bytes = BYTES
        .get_or_init(|| build_package_wasm(None, "registry-composition", "registry-composition"));
    Module::new(bytes).expect("the module compiles")
}

/// The base's records: every request has three tokens pending; a request from 100 on has
/// generated a token; the requests from 200 to 299 are of the tenant whose isolation key is 7.
struct Records;

impl Scheduler for Records {
    fn options(&self) -> Vec<u8> {
        hlse::abi::encode(&hlse::options::Options {
            model: "toy".to_owned(),
            max_model_len: 4096,
            max_num_batched_tokens: 8192,
            max_running_requests: 64,
            chunked_prefill_size: 8192,
            tensor_parallel_size: 1,
            data_parallel_size: 1,
            balance_abs_threshold: hlse::options::DEFAULT_BALANCE_ABS_THRESHOLD,
            balance_rel_threshold: hlse::options::DEFAULT_BALANCE_REL_THRESHOLD,
            extra: std::collections::BTreeMap::new(),
        })
        .expect("options encode")
    }

    fn request_field(&self, request: u64, field: u32) -> u64 {
        match field {
            3 => u64::from(request >= 100),
            4 => 3,
            _ => 0,
        }
    }

    fn request_extra(&self, request: u64, name: &str) -> Option<String> {
        (name == "isolation_key" && (200..300).contains(&request)).then(|| "7".into())
    }
}

/// A step's answer: each batch's group with its work as (request, tokens).
type Answer = Vec<(usize, Vec<(u64, u32)>)>;

fn registry() -> Registry {
    let mut objects = Objects::new(
        std::sync::Arc::new(registry::Unread),
        std::sync::Arc::new(registry::Discard),
        std::sync::Arc::new(registry::Unreachable),
    );
    objects.register_service::<dyn Scheduler>(Box::new(Records), Access::Read);
    Registry::new(None, Some(&module()), objects, BUDGET).expect("the registry loads")
}

/// The step decision of `requests` (each its id and the group that holds it) over `groups`
/// groups, lent under a lease of the schedule mounted at `key`, as the engine lends it: each
/// batch's group with its work as (request, tokens).
fn pick(
    registry: &mut Registry,
    key: &str,
    requests: &[(u64, Option<usize>)],
    groups: usize,
) -> Result<Answer, Error> {
    let views: Vec<Request> = requests
        .iter()
        .map(|&(id, group)| Request::new(RequestId(id), group))
        .collect();
    let groups: Vec<Group> = (0..groups)
        .map(|id| Group::new(id, 1024, Vec::new()))
        .collect();
    let budget = StepBudget {
        tokens: 8192,
        requests: 64,
        buckets: Vec::new(),
    };

    let mut call = |method: u32, input: &[u8]| {
        registry
            .lease(INTERFACE, key, method, input)
            .map_err(|error| hlse::Error::new(format!("{error:?}")))
    };
    let mut schedule = Stub::<dyn hlse::schedule::Schedule, hlse::Error>::new(&mut call);
    let batches = Brand::new(|brand| {
        let batches = schedule.pick(brand.candidates(views), brand.candidates(groups), budget);
        batches
            .into_iter()
            .map(|batch| {
                let work = batch
                    .work
                    .into_iter()
                    .map(|work| (requests[brand.integer(work.request)].0, work.tokens.get()))
                    .collect();
                (brand.integer(batch.group), work)
            })
            .collect()
    });
    match schedule.failure() {
        Some(failure) => Err(Error::Call(failure.to_string())),
        None => Ok(batches),
    }
}

#[test]
fn a_step_is_divided_by_role_between_the_schedules_at_the_child_paths() {
    let mut registry = registry();

    // Of two groups, group 0 prefills and group 1 decodes. Request 1 waits with its prompt;
    // request 101 decodes on group 1; request 102 generated its first token on group 0.
    let answer = pick(
        &mut registry,
        "schedule",
        &[(101, Some(1)), (102, Some(0)), (1, None)],
        2,
    )
    .unwrap();

    // The prefill child admits the prompt to its group; the decode child decodes on its group,
    // and the handoff joins its batch with one token.
    assert_eq!(answer, [(0, vec![(1, 3)]), (1, vec![(101, 3), (102, 1)])]);

    // Every call returned: each mount point is whole and replaceable via the public API.
    for path in ["schedule/decode", "schedule/prefill", "schedule"] {
        assert_eq!(registry.covering(INTERFACE, path).as_deref(), Some(path));
        assert_eq!(registry.table().active_calls(INTERFACE, path), 0, "{path}");
    }
    assert!(registry.unregister(INTERFACE, "schedule/decode"));
    assert!(registry.unregister(INTERFACE, "schedule/prefill"));
    assert!(!registry.unregister(INTERFACE, "schedule"));
}

#[test]
fn a_child_that_ends_without_an_answer_falls_back_and_its_parent_with_it() {
    let mut registry = registry();
    assert_eq!(
        registry.covering(INTERFACE, "schedule/prefill").as_deref(),
        Some("schedule/prefill")
    );

    // The decode child traps: its call and its parent's end without an answer.
    let failed = pick(&mut registry, "schedule", &[(999, Some(1)), (1, None)], 2);
    assert!(matches!(failed, Err(Error::Call(_))), "{failed:?}");

    // Both mount points fell back to what they covered (nothing), inner before outer;
    // the prefill child returned before the trap and stays mounted.
    assert!(!registry.resolves(INTERFACE, "schedule/decode"));
    assert!(!registry.resolves(INTERFACE, "schedule"));
    assert_eq!(
        registry.covering(INTERFACE, "schedule/prefill").as_deref(),
        Some("schedule/prefill")
    );
    assert_eq!(
        registry.taken_down(),
        [
            (INTERFACE.to_owned(), "schedule/decode".to_owned()),
            (INTERFACE.to_owned(), "schedule".to_owned()),
        ]
    );
}

#[test]
fn a_child_path_nothing_is_mounted_at_answers_nothing_and_the_others_go_on() {
    let mut registry = registry();

    // One group, two tenants: the step goes to each tenant's child in turn. Tenant 7's child path
    // resolves to the tenants' schedule itself, whose call is in progress: the call is refused,
    // and its part answers nothing.
    let first = pick(&mut registry, "tenants", &[(201, None), (1, None)], 1).unwrap();
    let second = pick(&mut registry, "tenants", &[(201, None), (1, None)], 1).unwrap();

    assert!(first.iter().all(|(_, work)| work.is_empty()), "{first:?}");
    assert_eq!(second, [(0, vec![(1, 3)])]);
    // A refused call is no fault: the schedule stays mounted and whole.
    assert_eq!(
        registry.covering(INTERFACE, "tenants").as_deref(),
        Some("tenants")
    );
    assert_eq!(registry.table().active_calls(INTERFACE, "tenants"), 0);
    assert!(registry.taken_down().is_empty());
}

#[test]
fn a_covered_outer_implementation_falls_back_only_after_outer_returns_when_inner_faults() {
    let mut registry = registry();
    let observed = std::sync::Arc::new(std::sync::Mutex::new(Vec::<(String, String)>::new()));
    let sink = std::sync::Arc::clone(&observed);
    registry.observe(move |span| {
        sink.lock()
            .unwrap()
            .push((span.interface.clone(), span.key.clone()));
    });

    // Normal call with 2 groups exercises `covered` -> (`covered/seven`, `covered/others`).
    let answer = pick(&mut registry, "covered", &[(201, None), (1, None)], 2).unwrap();
    assert_eq!(answer, [(0, vec![(201, 3)]), (1, vec![(1, 3)])]);
    assert!(registry.taken_down().is_empty());
    assert_eq!(
        *observed.lock().unwrap(),
        vec![(INTERFACE.to_owned(), "covered".to_owned())]
    );
    observed.lock().unwrap().clear();

    // Inner `covered/others` traps on request 999 while outer `covered` is running.
    // `covered/others` falls back immediately when its inner call unwinds; `covered` remains
    // active through its own unwinding and falls back to its covered `Arrival` only after the
    // outer call returns.
    let failed = pick(&mut registry, "covered", &[(201, None), (999, None)], 2);
    assert!(matches!(failed, Err(Error::Call(_))), "{failed:?}");
    assert_eq!(
        registry.taken_down(),
        [
            (INTERFACE.to_owned(), "covered/others".to_owned()),
            (INTERFACE.to_owned(), "covered".to_owned()),
        ]
    );
    assert_eq!(
        registry.covering(INTERFACE, "covered").as_deref(),
        Some("covered")
    );
    assert_eq!(
        registry.covering(INTERFACE, "covered/others").as_deref(),
        Some("covered")
    );
    assert_eq!(
        registry.covering(INTERFACE, "covered/seven").as_deref(),
        Some("covered/seven")
    );
    assert_eq!(registry.table().active_calls(INTERFACE, "covered"), 0);

    // After reinstantiating the trapped deployment module under the fallen-back table, `covered`
    // serves the covered `Arrival` directly and completes request 999 without trapping.
    registry.reinstantiate_deployment().unwrap();
    let recovered = pick(&mut registry, "covered", &[(201, None), (999, None)], 1).unwrap();
    assert_eq!(recovered, [(0, vec![(201, 3), (999, 3)])]);
}

#[test]
fn inner_fault_in_deployment_falls_back_to_builtin_while_outer_keeps_running() {
    // WAT modules exercising a built-in outer implementation calling a deployment child whose
    // malformed reply expires the child's mount point without trapping the outer call, and
    // verifying the outer implementation sees the covered built-in child on its next call in the
    // same outer frame while the outer mount point itself is not replaced.
    const DATA: &str = r#"
        (data (i32.const 0) "Plugin")
        (data (i32.const 8) "outer")
        (data (i32.const 16) "outer/inner")
        ;; `Ok(1u8)` (builtin fallback reply): tag 0, payload 1.
        (data (i32.const 48) "\00\01")
        ;; Malformed reply (tag 2) that ends the inner call with `Error::Ended` without trapping.
        (data (i32.const 56) "\02")
    "#;
    let pack = |ptr: u32, len: u32| format!("i64.const {}", hlse::abi::pack(ptr, len));
    let build = |main: &str, invoke: &str| {
        let text = format!(
            r#"(module
                (@custom "hlse_abi" "{identity}")
                (import "hlse" "register"
                    (func $register (param i32 i32 i32 i32 i32 i32) (result i32)))
                (import "hlse" "invoke_mounted"
                    (func $invoke_mounted (param i32 i32 i32 i32 i32 i32 i32) (result i64)))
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
            identity = hlse::abi::IDENTITY,
        );
        Module::new(&wat::parse_str(text).expect("wat parses")).expect("wat compiles")
    };

    // Builtin registers `outer` (entry 1) and fallback `outer/inner` (entry 2).
    // Calling `outer` invokes `outer/inner` twice: first call hits the faulting deployment child
    // (returns FAILED = -1 and falls back to builtin `outer/inner`), second call invokes builtin
    // `outer/inner` and returns `Ok(1u8)`.
    let builtins = build(
        "(drop (call $register (i32.const 0) (i32.const 6) (i32.const 8) (i32.const 5) \
            (i32.const 1) (i32.const 0)))
         (drop (call $register (i32.const 0) (i32.const 6) (i32.const 16) (i32.const 11) \
            (i32.const 2) (i32.const 0)))",
        &format!(
            "(if (i32.eq (local.get $entry) (i32.const 1))
                (then
                    ;; First call to outer/inner: deployment returns malformed reply -> FAILED (-1).
                    (if (i64.ne (call $invoke_mounted
                            (i32.const 0) (i32.const 6)
                            (i32.const 16) (i32.const 11)
                            (i32.const 0) (i32.const 0) (i32.const 0))
                        (i64.const -1))
                        (then (unreachable)))
                    ;; Second call to outer/inner inside the same outer frame: now hits builtin fallback.
                    (if (i64.eq (call $invoke_mounted
                            (i32.const 0) (i32.const 6)
                            (i32.const 16) (i32.const 11)
                            (i32.const 0) (i32.const 0) (i32.const 0))
                        (i64.const -1))
                        (then (unreachable)))
                    (return ({ok}))))
             {ok}",
            ok = pack(48, 2),
        ),
    );
    // Deployment covers `outer/inner` with entry 1 that returns a malformed reply.
    let deployment = build(
        "(drop (call $register (i32.const 0) (i32.const 6) (i32.const 16) (i32.const 11) \
            (i32.const 1) (i32.const 0)))",
        &pack(56, 1),
    );

    let mut reg = Registry::new(
        Some(&builtins),
        Some(&deployment),
        Objects::new(
            std::sync::Arc::new(registry::Unread),
            std::sync::Arc::new(registry::Discard),
            std::sync::Arc::new(registry::Unreachable),
        ),
        BUDGET,
    )
    .expect("both modules load");
    assert!(reg.resolves_in_deployment("Plugin", "outer/inner"));

    let out = reg
        .lease("Plugin", "outer", 0, &[])
        .expect("outer completes after inner falls back");
    assert_eq!(out, vec![1]);
    assert!(!reg.resolves_in_deployment("Plugin", "outer/inner"));
    assert!(reg.resolves("Plugin", "outer/inner"));
    assert!(reg.resolves("Plugin", "outer"));
    assert_eq!(
        reg.taken_down(),
        [("Plugin".to_owned(), "outer/inner".to_owned())]
    );
    assert_eq!(reg.table().active_calls("Plugin", "outer"), 0);
    assert_eq!(reg.table().active_calls("Plugin", "outer/inner"), 0);
}
