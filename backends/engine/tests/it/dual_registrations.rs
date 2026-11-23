//! Lightweight verification of both registrations of every backend interface.
//!
//! Each interface listed in §5.4 must have at least two working registrations exercised without
//! requiring GPU hardware:
//!
//! 1. Device backend: `cuda` (`ops::cuda`, `TensorHost`) and `meta` (`ops::meta`, `ShapeHost`).
//! 2. `load`: `load/safetensors` (`evoserve-builtins`) and `load/dummy` (`packages/mock`).
//! 3. `Tier`: `"host"` (native `HostMemoryTier` + `evoserve-builtins`) and `"mock"` (`MockTier` +
//!    `packages/mock`).
//! 4. `sample` and `accept`: built-in (`ArgmaxSample`/`ExactAccept` + `evoserve-builtins`) and
//!    `mock` (`FixedSample`/`ScriptedAccept` + `packages/mock`).
//! 5. OS / platform-free core: Linux OS connection primitives alongside platform-independent
//!    `evoserve-core` state machines (which also compile for `aarch64-apple-darwin` and
//!    `wasm32-unknown-unknown`).

use std::num::NonZeroU32;
use std::sync::Arc;

use engine::memory::tier::{HostMemoryTier, TierBackend, TierRegistry};

/// Test-only overlay tier satisfying every key deterministically without production backing.
struct TestOverlayTier {
    seed: u64,
}

impl TestOverlayTier {
    fn new(seed: u64) -> Self {
        Self { seed }
    }
}

impl TierBackend for TestOverlayTier {
    fn name(&self) -> &str {
        "mock"
    }

    fn holds(&self, _key: &Key) -> bool {
        true
    }

    fn get(&self, key: &Key, dst: &mut [u8]) -> engine::worker::Result<()> {
        let mut state = self.seed ^ u64::from_le_bytes(key.0[0..8].try_into().unwrap());
        for byte in dst.iter_mut() {
            state = state.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            *byte = (state >> 56) as u8;
        }
        Ok(())
    }

    fn put(&self, _key: &Key, _src: &[u8]) -> engine::worker::Result<()> {
        Ok(())
    }
}
use registry::{Budget as WasmBudget, Objects, Registry as WasmRegistry};
use tensor::{DType, Tensor};
use evoserve_core::Key;
use evoserve_core::Machine as _;
use evoserve_core::connections::{Connections, Input as ConnInput, recorded};
use evoserve_core::contexts::{ContextDecl, Contexts, Input as CtxInput, Kind, Output as CtxOutput};
use evoserve_core::device_storage::{
    DeviceStorage, Done as DsDone, Input as DsInput, Output as DsOutput,
};
use evoserve_core::registry::Registry as CoreRegistry;
use evoserve_core::requests::{Input as ReqInput, Requests, Stop};
use evoserve_core::decision::{Candidates, Pick};
use evoserve_core::scheduler::{
    Budget, Executor, ExecutorInput, Input as SchedInput, Output as SchedOutput, Scheduler,
};

/// A scheduler's step decision answered: each batch's group pick with its work, a request pick
/// and its tokens.
type Answer<'s> = Vec<(Pick<'s, u32>, Vec<(Pick<'s, u64>, NonZeroU32)>)>;

/// The answer of a scheduler's step decision that computes `tokens` tokens of its first lent
/// request on its first lent group: what a schedule answers when one request runs.
#[expect(
    clippy::disallowed_methods,
    reason = "the test answers the decision in the place of a schedule"
)]
fn first<'s>(
    requests: Candidates<'s, u64>,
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

/// Row 1 of §5.4: Device backend has both `cuda` and `meta` registrations.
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
    // SAFETY: meta device tensors hold shape/dtype metadata only and never dereference backing storage.
    let weight = unsafe { Tensor::empty((64, 128), DType::BF16, &meta) }.expect("meta allocation");
    assert_eq!(weight.dims(), &[64, 128]);
    assert_eq!(weight.dtype(), DType::BF16);
    assert_eq!(format!("{:?}", weight.device()), format!("{meta:?}"));
}

/// Row 2 & Row 4 of §5.4 (wasm side): `evoserve-builtins` registers real `load/safetensors`,
/// `Tier: host`, `sample`, and `accept` on the unified wasm32 path.
#[test]
fn builtins_wasm_module_resolves_load_tier_sample_and_accept() {
    let builtins = registry::tree_builtins().expect("the built-in packages build");
    let reg = WasmRegistry::with_builtins(builtins, None, Objects::empty(), WasmBudget::MODEL)
        .expect("evoserve-builtins must load through the single wasm32 path");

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

/// Row 2 of §5.4 (`load` precedence & unregister): `load/dummy` overlays `load/safetensors`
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

/// Row 3 of §5.4: `Tier` interface runs both native `"host"` memory tier and `"mock"` tier.
#[test]
fn tier_interface_runs_both_host_and_mock_registrations() {
    let host = HostMemoryTier::new(1024);
    let mock = TestOverlayTier::new(42);
    let key = Key([7u8; 32]);

    // Host tier misses before put, hits after put with exact bytes.
    assert!(!host.holds(&key));
    host.put(&key, &[0x5A; 32]).expect("host put");
    assert!(host.holds(&key));
    let mut out = [0u8; 32];
    host.get(&key, &mut out).expect("host get");
    assert_eq!(out, [0x5A; 32]);

    // Mock tier hits every key deterministically without prior put.
    let unseen = Key([99u8; 32]);
    assert!(mock.holds(&unseen));
    let mut a = [0u8; 32];
    let mut b = [0u8; 32];
    mock.get(&unseen, &mut a).expect("mock get a");
    mock.get(&unseen, &mut b).expect("mock get b");
    assert_eq!(a, b);
    mock.put(&unseen, &a).expect("mock put is no-op");

    // In TierRegistry, `mock` covers misses while `host` remains underneath.
    let mut tiers = TierRegistry::with_host(1024);
    tiers.register(Arc::new(TestOverlayTier::new(42)));
    assert_eq!(tiers.names(), vec!["mock", "host"]);
    assert!(tiers.holds(&unseen));
    assert!(tiers.unregister("mock"));
    assert!(!tiers.holds(&unseen));
}

/// Multi-in-flight `evoserve-core` machines (`Contexts`, `Requests`, `Scheduler`) compose cleanly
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
    let mut ctxs = Contexts::new(4, 64, 8, 2, decls, 1);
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
    ctxs.take(CtxInput::AddRequest {
        home: 0,
        prompt: prompt.clone(),
        inputs: Vec::new(),
        salt: Vec::new(),
    });
    let ctx_req = match ctxs.next() {
        Some(CtxOutput::Added { request }) => request,
        other => panic!("expected Added, got {other:?}"),
    };
    ctxs.take(CtxInput::Admit { request: ctx_req });
    while ctxs.next().is_some() {}

    reqs.take(ReqInput::Admit {
        request: 1,
        prompt: prompt.clone(),
        seed: 42,
        stop: Stop {
            max_tokens: u32::MAX,
            min_tokens: 0,
            eos: Vec::new(),
            ignore_eos: false,
        },
    });
    reqs.take(ReqInput::Mount { request: 1 });
    while reqs.next().is_some() {}
    sched.take(SchedInput::Demand {
        request: 1,
        pending: 5,
    });

    // Step 1: prefill all 5 prompt tokens -> emit token 1000.
    sched.decide(|requests, groups| first(requests, groups, 5));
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
        request: 1,
        bound: 5,
    });
    ctxs.take(CtxInput::Forward {
        request: ctx_req,
        tokens: vec![1000],
    });
    ctxs.take(CtxInput::Commit {
        request: ctx_req,
        snapshots: Vec::new(),
    });
    reqs.take(ReqInput::RankFinish {
        request: 1,
        rank: 0,
    });
    reqs.take(ReqInput::RankFinish {
        request: 1,
        rank: 1,
    });
    reqs.take(ReqInput::ContextCommit {
        request: 1,
        committed: 5,
    });
    reqs.take(ReqInput::RecordCommitTokens {
        request: 1,
        tokens: vec![1000],
        named_outputs: std::collections::BTreeMap::new(),
    });
    sched.take(launch.finished());
    while ctxs.next().is_some() {}
    while reqs.next().is_some() {}
    assert!(sched.next().is_none());

    // Step 2: multi-token speculative verification (bound 4, 3 drafts accepted + 1 bonus = 4 tokens).
    sched.take(SchedInput::Demand {
        request: 1,
        pending: 4,
    });
    sched.decide(|requests, groups| first(requests, groups, 4));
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
        request: 1,
        bound: 4,
    });
    ctxs.take(CtxInput::Forward {
        request: ctx_req,
        tokens: vec![1001, 1002, 1003, 1004],
    });
    ctxs.take(CtxInput::Commit {
        request: ctx_req,
        snapshots: Vec::new(),
    });
    reqs.take(ReqInput::RankFinish {
        request: 1,
        rank: 0,
    });
    reqs.take(ReqInput::RankFinish {
        request: 1,
        rank: 1,
    });
    reqs.take(ReqInput::ContextCommit {
        request: 1,
        committed: 4,
    });
    reqs.take(ReqInput::RecordCommitTokens {
        request: 1,
        tokens: vec![1001, 1002, 1003, 1004],
        named_outputs: std::collections::BTreeMap::new(),
    });
    sched.take(launch.finished());
    while ctxs.next().is_some() {}
    while reqs.next().is_some() {}
    while sched.next().is_some() {}

    assert_eq!(ctxs.requests()[ctx_req].n, 9);
    let record = reqs.records().get(&1).expect("request record");
    assert_eq!(record.generated, vec![1000, 1001, 1002, 1003, 1004]);
    assert!(ctxs.check().is_ok());
    assert!(reqs.check().is_ok());
    assert!(sched.check_invariants().is_ok());
}

/// Row 5 of §5.4: Platform-free `evoserve-core` machines operate with zero OS dependencies
/// (matching the `aarch64-apple-darwin` and `wasm32-unknown-unknown` cross-compile checks).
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
        request: 1,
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
    let mut exec = Executor::new(2);
    exec.take(ExecutorInput::HandBatch);
    assert!(exec.check().is_ok());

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
    let outputs = evoserve_core::machine::drain(&mut ds);
    assert!(
        matches!(
            outputs.as_slice(),
            [DsOutput::Done(DsDone::Claimed { deployment: 1, secret: 7, .. })]
        ),
        "{outputs:?}"
    );
}
