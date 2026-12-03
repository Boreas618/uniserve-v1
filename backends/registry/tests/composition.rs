//! Composition of decisions through the registry: a schedule mounted at `schedule` divides each
//! decision it is lent between the schedules mounted at its child paths, which it calls through
//! the base (`evoserve::interface::mounted`), each call holding a share of its mount point on the
//! permission map until it returns. The test deployment (`tests/composition`) mounts a
//! hierarchical schedule by role with `Arrival` children, the decode child trapping on a marked
//! request, and one by tenant with a child path nothing is mounted at.

#![cfg(test)]

use std::path::PathBuf;
use std::process::Command;
use std::sync::OnceLock;

use evoserve::decision::Brand;
use evoserve::interface::Stub;
use evoserve::objects::{QueueObject, RequestStoreObject};
use evoserve::request::{Request, RequestId};
use evoserve::schedule::{Budget as StepBudget, Group, Schedule as _};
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
    let bytes = BYTES.get_or_init(|| {
        let target = PathBuf::from(env!("CARGO_TARGET_TMPDIR")).join("packages");
        let build = Command::new(env!("CARGO"))
            .args(["build", "--release", "--offline", "--quiet"])
            .args(["--target", "wasm32-unknown-unknown"])
            .args([
                "--config",
                r#"target.wasm32-unknown-unknown.rustflags=["--cfg", "getrandom_backend=\"custom\""]"#,
            ])
            .args(["--package", "registry-composition", "--target-dir"])
            .arg(&target)
            .output()
            .expect("cargo runs");
        assert!(
            build.status.success(),
            "building the composition deployment: {}",
            String::from_utf8_lossy(&build.stderr)
        );
        std::fs::read(target.join("wasm32-unknown-unknown/release/registry-composition.wasm"))
            .expect("the build wrote the module")
    });
    Module::new(bytes).expect("the module compiles")
}

/// The base's records: every request has three tokens pending; a request from 100 on has
/// generated a token; the requests from 200 to 299 are of the tenant whose isolation key is 7.
struct Records;

impl RequestStoreObject for Records {
    fn field(&self, request: u64, field: u32) -> u64 {
        match field {
            3 => u64::from(request >= 100),
            4 => 3,
            _ => 0,
        }
    }

    fn output(&self, _request: u64, _name: &str) -> Vec<f32> {
        Vec::new()
    }

    fn extra(&self, request: u64, name: &str) -> Option<String> {
        (name == "isolation_key" && (200..300).contains(&request)).then(|| "7".into())
    }
}

impl QueueObject for Records {
    fn options(&self) -> Vec<u8> {
        evoserve::abi::encode(&evoserve::options::Options {
            model: "toy".to_owned(),
            max_model_len: 4096,
            max_num_batched_tokens: 8192,
            max_running_requests: 64,
            chunked_prefill_size: 8192,
            tensor_parallel_size: 1,
            data_parallel_size: 1,
            extra: std::collections::BTreeMap::new(),
        })
        .expect("options encode")
    }

    fn group_hit(&self, _group: u32, _request: u64) -> u32 {
        0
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
    objects.register_service::<dyn QueueObject>(Box::new(Records), Access::Read);
    objects.register_service::<dyn RequestStoreObject>(Box::new(Records), Access::Read);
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
            .map_err(|error| evoserve::Error::new(format!("{error:?}")))
    };
    let mut schedule = Stub::<dyn evoserve::schedule::Schedule, evoserve::Error>::new(&mut call);
    let batches = Brand::new(|brand| {
        let batches = schedule.pick(brand.lease(views), brand.lease(groups), budget);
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

    // Every lease returned: each mount point is whole, so each implementation could be replaced.
    let table = registry.mount_table();
    for path in ["schedule", "schedule/prefill", "schedule/decode"] {
        let mounted = table.mounted(INTERFACE, path).expect("mounted");
        assert_eq!(table.outstanding(mounted), 0, "{path}");
    }
}

#[test]
fn a_child_that_ends_without_an_answer_falls_back_and_its_parent_with_it() {
    let mut registry = registry();
    let mounted = |registry: &Registry, path| registry.mount_table().mounted(INTERFACE, path);
    let prefill = mounted(&registry, "schedule/prefill");

    // The decode child traps: its call and its parent's end without an answer.
    let failed = pick(&mut registry, "schedule", &[(999, Some(1)), (1, None)], 2);
    assert!(matches!(failed, Err(Error::Call(_))), "{failed:?}");

    // Both mount points fell back to what they covered, which is nothing; the prefill child's
    // call returned, and it stays mounted.
    assert_eq!(mounted(&registry, "schedule/decode"), None);
    assert_eq!(mounted(&registry, "schedule"), None);
    assert!(!registry.resolves(INTERFACE, "schedule"));
    assert_eq!(mounted(&registry, "schedule/prefill"), prefill);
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
    // A refused call is no fault: the schedule stays mounted.
    assert!(
        registry
            .mount_table()
            .mounted(INTERFACE, "tenants")
            .is_some()
    );
}
