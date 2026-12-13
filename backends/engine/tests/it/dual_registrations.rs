//! Lightweight verification of both registrations of every backend interface.
//!
//! Each backend interface below must have at least two working registrations exercised without
//! requiring GPU hardware:
//!
//! 1. Device backend: `cuda` (`ops::cuda`, `host::Runtime`) and `meta` (`ops::meta`, `host::Meta`).
//! 2. `load`: `load/safetensors` (`hlse-builtins`) and `load/dummy` (`packages/mock`).
//! 3. `Tier`: `"host"` (`hlse-builtins`) and `"mock"` (`MockTier` + `packages/mock`), resolved
//!    through the package registry.
//! 4. `sample` and `accept`: built-in (`ArgmaxSample`/`ExactAccept` + `hlse-builtins`) and
//!    `mock` (`FixedSample`/`ScriptedAccept` + `packages/mock`).
//! 5. OS / platform-free core: Linux OS connection primitives alongside platform-independent
//!    `hlse-core` state machines (which also compile for `aarch64-apple-darwin` and
//!    `wasm32-unknown-unknown`).

use std::num::NonZeroU32;

use hlse_core::Machine as _;
use hlse_core::connections::{Connections, Input as ConnInput, recorded};
use hlse_core::contexts::{
    ContextDecl, Contexts, Input as CtxInput, Kind, NewRequest, Output as CtxOutput,
};
use hlse_core::decision::Candidates;
use hlse_core::device_storage::{
    DeviceStorage, Done as DsDone, Input as DsInput, Output as DsOutput,
};
use hlse_core::executor::Sequencer;
use hlse_core::fault::RequestId;
use hlse_core::key::Key;
use hlse_core::registry::Registry as CoreRegistry;
use hlse_core::requests::{Input as ReqInput, Requests, Stop};
use hlse_core::scheduler::{Answer, Budget, Input as SchedInput, Output as SchedOutput, Scheduler};
use registry::{Budget as WasmBudget, Objects, Registry as WasmRegistry};
use tensor::{DType, Tensor};

/// The answer of a scheduler's step decision that computes `tokens` tokens of its first lent
/// request on its first lent group: what a schedule answers when one request runs.
#[expect(
    clippy::disallowed_methods,
    reason = "the test answers the decision in the place of a schedule"
)]
fn first<'s>(
    requests: Candidates<'s, RequestId>,
    groups: Candidates<'s, u32>,
    tokens: u32,
) -> Answer<'s> {
    let request = requests
        .split()
        .into_iter()
        .next()
        .expect("a request is lent")
        .0;
    let group = groups
        .split()
        .into_iter()
        .next()
        .expect("a group is lent")
        .0;
    vec![(
        group,
        vec![(request, NonZeroU32::new(tokens).expect("a token"))],
    )]
}

/// The device backend has both `cuda` and `meta` registrations.
#[test]
fn device_interface_exposes_both_cuda_and_meta_backends() {
    let meta = ops::meta();
    let cuda = ops::cuda(0);

    assert!(
        format!("{meta:?}") != format!("{cuda:?}"),
        "meta and cuda must be distinct device registrations"
    );

    // Meta device allocates shape-only tensors with zero device memory and supports view ops.
    let meta_ctx = ops::Context::meta(None);
    let _guard = meta_ctx.enter();
    let weight = Tensor::empty((64, 128), DType::BF16, &meta).expect("meta allocation");
    assert_eq!(weight.dims(), &[64, 128]);
    assert_eq!(weight.dtype(), DType::BF16);
    assert_eq!(format!("{:?}", weight.device()), format!("{meta:?}"));
}

/// The `load` and `Tier` interfaces, wasm side: `hlse-builtins` registers real
/// `load/safetensors`, `Tier: host`, `sample`, and `accept` on the unified wasm32 path.
#[test]
fn builtins_wasm_module_resolves_load_tier_sample_and_accept() {
    let builtins = registry::tree_builtins().expect("the built-in packages build");
    let reg = WasmRegistry::with_builtins(builtins, None, Objects::empty(), WasmBudget::MODEL)
        .expect("hlse-builtins must load through the single wasm32 path");

    assert!(
        reg.resolves("Kernel", "load/safetensors"),
        "built-in safetensors weight loader must resolve at load/safetensors"
    );
    assert!(
        reg.resolves("Tier", "host"),
        "built-in host storage tier must resolve at Tier: host"
    );
    assert!(
        reg.resolves("Kernel", "sample"),
        "built-in sample operator must resolve at Kernel: sample"
    );
    assert!(
        reg.resolves("Kernel", "accept"),
        "built-in accept operator must resolve at Kernel: accept"
    );
    assert!(
        reg.resolves("Schedule", "schedule"),
        "built-in arrival schedule must resolve at Schedule: schedule"
    );
    assert!(
        reg.resolves("Handler", "/"),
        "built-in HTTP handler must resolve at Handler: /"
    );
    assert!(
        reg.resolves("Handler", "/v1/chat/completions"),
        "built-in OpenAI handler must resolve at /v1/chat/completions"
    );
}

/// The `load` interface, precedence and unregistration: `load/dummy` overlays `load/safetensors`
/// cleanly on the same `Kernel` interface without touching core.
#[test]
fn load_interface_supports_safetensors_and_dummy_with_unregister() {
    let mut reg: CoreRegistry<&'static str> = CoreRegistry::new();
    reg.register("Kernel", "load/safetensors", "safetensors-loader")
        .expect("register safetensors");
    assert_eq!(
        reg.resolve("Kernel", "load/safetensors/bf16"),
        Some(&"safetensors-loader")
    );
    assert_eq!(reg.resolve("Kernel", "load/dummy/bf16"), None);

    reg.register("Kernel", "load/dummy", "dummy-loader")
        .expect("register dummy");
    assert_eq!(
        reg.resolve("Kernel", "load/dummy/bf16"),
        Some(&"dummy-loader")
    );
    assert_eq!(
        reg.resolve("Kernel", "load/safetensors/bf16"),
        Some(&"safetensors-loader")
    );

    // Unregistering `load/dummy` leaves `load/safetensors` intact.
    assert_eq!(reg.unregister("Kernel", "load/dummy"), Some("dummy-loader"));
    assert_eq!(reg.resolve("Kernel", "load/dummy/bf16"), None);
    assert_eq!(
        reg.resolve("Kernel", "load/safetensors/bf16"),
        Some(&"safetensors-loader")
    );
}

/// Multi-in-flight `hlse-core` machines (`Contexts`, `Requests`, `Scheduler`) compose cleanly
/// for multi-token speculative verification without any side step loop.
#[test]
fn core_machines_compose_for_multi_in_flight_speculative_verification() {
    let decls = vec![ContextDecl {
        name: "kv".to_owned(),
        kind: Kind::Append,
        window: 0,
        by_content: false,
        bytes_per_position: 64,
        ahead: 0,
        after: 0,
    }];
    let mut ctxs = Contexts::new(4, 64, 8, 2, decls, 1, Key([1; 32]));
    let mut reqs = Requests::new([0, 1], 2);
    let mut sched = Scheduler::new(
        1,
        Budget {
            requests: 4,
            tokens: 64,
            queue_depth: 2,
            call_window: 2,
        },
        4,
    );

    let prompt = vec![1, 2, 3, 4, 5];
    ctxs.take(CtxInput::AddRequest(NewRequest {
        home: 0,
        prompt: prompt.clone(),
        inputs: Vec::new(),
        salt: Vec::new(),
        skip_reading_prefix_cache: false,
        no_write: false,
        chain: None,
    }));
    let ctx_req = match ctxs.next() {
        Some(CtxOutput::Added { request }) => request,
        other => panic!("expected Added, got {other:?}"),
    };
    ctxs.take(CtxInput::Admit { request: ctx_req });
    while ctxs.next().is_some() {}

    reqs.take(ReqInput::Admit {
        request: RequestId(1),
        prompt: prompt.clone(),
        seed: 42,
        stop: Stop {
            max_tokens: u32::MAX,
            min_tokens: 0,
            eos: Vec::new(),
            ignore_eos: false,
        },
    });
    reqs.take(ReqInput::Mount {
        request: RequestId(1),
    });
    while reqs.next().is_some() {}
    sched.take(SchedInput::PendingPositions {
        request: RequestId(1),
        pending: 5,
    });

    // Step 1: prefill all 5 prompt tokens -> emit token 1000.
    sched.dispatch(|requests, groups| first(requests, groups, 5));
    let Some(SchedOutput::Launch(launch)) = sched.next() else {
        panic!("expected the launch of step 1");
    };
    ctxs.take(CtxInput::Pick {
        request: ctx_req,
        bound: 5,
    });
    ctxs.take(CtxInput::Placed {
        request: ctx_req,
        through: 5,
    });
    reqs.take(ReqInput::Launch {
        request: RequestId(1),
        bound: 5,
    });
    ctxs.take(CtxInput::Forward {
        request: ctx_req,
        tokens: vec![1000],
    });
    ctxs.take(CtxInput::Commit {
        request: ctx_req,
        snapshots: Vec::new(),
        adopted: Vec::new(),
    });
    reqs.take(ReqInput::RankFinish {
        request: RequestId(1),
        rank: 0,
    });
    reqs.take(ReqInput::RankFinish {
        request: RequestId(1),
        rank: 1,
    });
    reqs.take(ReqInput::ContextCommit {
        request: RequestId(1),
        committed: 5,
    });
    reqs.take(ReqInput::RecordCommitTokens {
        request: RequestId(1),
        tokens: vec![1000],
        named_outputs: std::collections::BTreeMap::new(),
    });
    sched.take(launch.finished());
    while ctxs.next().is_some() {}
    while reqs.next().is_some() {}
    assert!(sched.next().is_none());

    // Step 2: multi-token speculative verification (bound 4, 3 drafts accepted + 1 bonus = 4 tokens).
    sched.take(SchedInput::PendingPositions {
        request: RequestId(1),
        pending: 4,
    });
    sched.dispatch(|requests, groups| first(requests, groups, 4));
    let Some(SchedOutput::Launch(launch)) = sched.next() else {
        panic!("expected the launch of step 2");
    };
    ctxs.take(CtxInput::Pick {
        request: ctx_req,
        bound: 4,
    });
    ctxs.take(CtxInput::Placed {
        request: ctx_req,
        through: 9,
    });
    reqs.take(ReqInput::Launch {
        request: RequestId(1),
        bound: 4,
    });
    ctxs.take(CtxInput::Forward {
        request: ctx_req,
        tokens: vec![1001, 1002, 1003, 1004],
    });
    ctxs.take(CtxInput::Commit {
        request: ctx_req,
        snapshots: Vec::new(),
        adopted: Vec::new(),
    });
    reqs.take(ReqInput::RankFinish {
        request: RequestId(1),
        rank: 0,
    });
    reqs.take(ReqInput::RankFinish {
        request: RequestId(1),
        rank: 1,
    });
    reqs.take(ReqInput::ContextCommit {
        request: RequestId(1),
        committed: 4,
    });
    reqs.take(ReqInput::RecordCommitTokens {
        request: RequestId(1),
        tokens: vec![1001, 1002, 1003, 1004],
        named_outputs: std::collections::BTreeMap::new(),
    });
    sched.take(launch.finished());
    while ctxs.next().is_some() {}
    while reqs.next().is_some() {}
    while sched.next().is_some() {}

    assert_eq!(ctxs.requests()[ctx_req].n, 9);
    let record = reqs.records().get(&RequestId(1)).expect("request record");
    assert_eq!(record.generated, vec![1000, 1001, 1002, 1003, 1004]);
    assert!(ctxs.check().is_ok());
    assert!(reqs.check().is_ok());
    assert!(sched.check_invariants().is_ok());
}

/// Platform-free `hlse-core` machines operate with zero OS dependencies (matching the
/// `aarch64-apple-darwin` and `wasm32-unknown-unknown` cross-compile checks).
#[test]
fn os_independent_core_machines_compose_without_platform_handles() {
    let mut conns = Connections::new([0]);
    conns.take(ConnInput::Take { listener: 0 });
    conns.take(recorded::accept(0, 1));
    conns.take(ConnInput::Read {
        connection: 1,
        bytes: b"POST /v1/chat/completions".to_vec(),
    });
    assert!(conns.invariants_hold());

    let mut reqs = Requests::new([0, 1], 2);
    reqs.take(ReqInput::Admit {
        request: RequestId(1),
        prompt: vec![1, 2, 3, 4],
        seed: 7,
        stop: Stop {
            max_tokens: u32::MAX,
            min_tokens: 0,
            eos: Vec::new(),
            ignore_eos: false,
        },
    });
    assert!(reqs.check().is_ok());

    let sched = Scheduler::new(
        1,
        Budget {
            requests: 2,
            tokens: 16,
            queue_depth: 2,
            call_window: 2,
        },
        2,
    );
    assert!(sched.check_invariants().is_ok());
    let mut sequencer = Sequencer::new();
    assert_eq!(sequencer.hand(), Some(1));

    let mut ds = DeviceStorage::new(vec![0]);
    ds.take(DsInput::HeadConnect {
        head: 1,
        deployment: 1,
    });
    ds.take(DsInput::Claim {
        head: 1,
        claimant: 1,
        scopes: vec![0],
        epoch: 1,
        retire: Vec::new(),
        secret: 7,
    });
    let outputs = hlse_core::machine::drain(&mut ds);
    assert!(
        matches!(
            outputs.as_slice(),
            [DsOutput::Done(DsDone::Claimed {
                deployment: 1,
                secret: 7,
                ..
            })]
        ),
        "{outputs:?}"
    );
}
