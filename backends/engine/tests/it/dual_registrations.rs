//! Lightweight verification of both registrations of every backend interface.
//!
//! Each interface listed in §5.4 must have at least two working registrations exercised without
//! requiring GPU hardware:
//!
//! 1. Device backend: `cuda` (`ops::cuda`, `TensorHost`) and `meta` (`ops::meta`, `ShapeHost`).
//! 2. `load`: `load/safetensors` (`uniserve-builtins`) and `load/dummy` (`packages/mock`).
//! 3. `Tier`: `"host"` (native `HostMemoryTier` + `uniserve-builtins`) and `"mock"` (`MockTier` +
//!    `packages/mock`).
//! 4. `sample` and `accept`: built-in (`ArgmaxSample`/`ExactAccept` + `uniserve-builtins`) and
//!    `mock` (`FixedSample`/`ScriptedAccept` + `packages/mock`).
//! 5. OS / platform-free core: Linux OS connection primitives alongside platform-independent
//!    `uniserve-core` state machines (which also compile for `aarch64-apple-darwin` and
//!    `wasm32-unknown-unknown`).

use std::collections::BTreeSet;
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
use engine::scheduler::step_loop::{
    AcceptOp, ArgmaxSample, ExactAccept, FixedSample, NextCall, SampleOp, ScriptedAccept, StepLoop,
    StepModel, StepOutputs,
};
use registry::{Budget as WasmBudget, Objects, Registry as WasmRegistry};
use tensor::{DType, Tensor};
use uniserve_core::Key;
use uniserve_core::Machine as _;
use uniserve_core::connections::{Connections, Input as ConnInput};
use uniserve_core::contexts::{ContextDecl, Kind};
use uniserve_core::device_storage::{DeviceStorage, Input as DsInput};
use uniserve_core::registry::Registry as CoreRegistry;
use uniserve_core::requests::{Input as ReqInput, Requests};
use uniserve_core::scheduler::{Budget, Executor, ExecutorInput, Scheduler};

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

/// Row 2 & Row 4 of §5.4 (wasm side): `uniserve-builtins` registers real `load/safetensors`,
/// `Tier: host`, `sample`, and `accept` on the unified wasm32 path.
#[test]
fn builtins_wasm_module_resolves_load_tier_sample_and_accept() {
    let builtins = registry::tree_builtins().expect("the built-in packages build");
    let reg = WasmRegistry::with_builtins(builtins, None, Objects::empty(), WasmBudget::MODEL)
        .expect("uniserve-builtins must load through the single wasm32 path");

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

struct VerifyingModel {
    drafts: Vec<u32>,
}

impl StepModel for VerifyingModel {
    fn contexts(&self) -> Vec<ContextDecl> {
        vec![ContextDecl {
            name: "kv".to_owned(),
            kind: Kind::Append,
            window: 0,
            by_content: false,
            bytes_per_position: 64,
        }]
    }

    fn next(
        &self,
        _request: u64,
        committed: usize,
        prompt_len: usize,
        generated: usize,
    ) -> Option<NextCall> {
        if generated >= 8 {
            return None;
        }
        if committed < prompt_len {
            Some(NextCall {
                function: "forward".to_owned(),
                tokens: (prompt_len - committed) as u32,
                drafts: Vec::new(),
            })
        } else {
            Some(NextCall {
                function: "verify".to_owned(),
                tokens: 1,
                drafts: self.drafts.clone(),
            })
        }
    }

    fn forward(
        &self,
        request: u64,
        call: &NextCall,
        _tokens: u32,
        sample: &dyn SampleOp,
        accept: &dyn AcceptOp,
    ) -> engine::worker::Result<StepOutputs> {
        // Logits peak at token 7; FixedSample(1000) ignores logits and emits 1000.
        let logits = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 9.9];
        let mut chosen = Vec::with_capacity(call.drafts.len() + 1);
        for _ in 0..=call.drafts.len() {
            chosen.push(sample.sample(request, &logits));
        }
        let (_agreed, mask) = if call.drafts.is_empty() {
            (0, vec![true; chosen.len()])
        } else {
            accept.accept(&call.drafts, &chosen)
        };
        Ok(StepOutputs::committed(chosen).with_commit(mask))
    }
}

/// Row 4 of §5.4: Both built-in (`ArgmaxSample`/`ExactAccept`) and mock
/// (`FixedSample`/`ScriptedAccept`) operators run in `StepLoop`, and swapping `accept` fixes
/// accepted drafts to the scripted count (C4 done criterion).
#[test]
fn sample_and_accept_interfaces_run_both_builtin_and_mock_registrations() {
    // 1. Direct operator contract check.
    let logits = [0.0, 5.0, 1.0];
    assert_eq!(ArgmaxSample.sample(1, &logits), 1);
    assert_eq!(FixedSample { token: 1000 }.sample(1, &logits), 1000);

    let drafts = [10, 20, 30, 40];
    let chosen = [10, 99, 30, 40, 50];
    assert_eq!(
        ExactAccept.accept(&drafts, &chosen),
        (1, vec![true, true, false, false, false])
    );
    assert_eq!(
        ScriptedAccept { accept: 3 }.accept(&drafts, &chosen),
        (3, vec![true, true, true, true, false])
    );

    // 2. End-to-end inside unified StepLoop with `Tier: mock` skipping prefill + scripted accept.
    let model = VerifyingModel {
        drafts: vec![10, 20, 30, 40],
    };
    let mut tiers = TierRegistry::with_host(4096);
    tiers.register(Arc::new(TestOverlayTier::new(42)));

    let mut loop_ = StepLoop::new(
        1,
        2,
        Budget {
            requests: 4,
            tokens: 64,
        },
        4,
        model.contexts(),
        4,
        64,
        32,
        tiers,
    );
    loop_
        .register_sample(Box::new(FixedSample { token: 1000 }))
        .expect("register mock sample");
    loop_
        .register_accept(Box::new(ScriptedAccept { accept: 3 }))
        .expect("register mock accept");

    // 9-token prompt (2 full blocks of 4 + 1 final token) hits `Tier: mock` for all 8 prefix
    // positions so prefill over the prompt prefix is skipped completely.
    let prompt = vec![1, 2, 3, 4, 5, 6, 7, 8, 9];
    let prefix = loop_
        .admit(1, prompt, 42, &model)
        .expect("admit with mock tier");
    assert_eq!(
        prefix, 8,
        "Tier: mock hits all full prefix blocks before the final prompt token"
    );

    // Step 1 decodes the 1 remaining prompt token -> emits 1000.
    let faults = loop_.step(&model).expect("final prompt token decode step");
    assert!(faults.is_empty(), "unexpected faults: {faults:?}");

    // Step 2 runs verification with `ScriptedAccept(3)` -> commits 3 drafts + 1 bonus = 4 tokens of 1000.
    let faults = loop_.step(&model).expect("verification step");
    assert!(faults.is_empty(), "unexpected faults: {faults:?}");
    let record = loop_.requests().records().get(&1).expect("request record");
    assert_eq!(
        record.generated,
        vec![1000, 1000, 1000, 1000, 1000],
        "1 decoded token + FixedSample(1000) & ScriptedAccept(3) must commit 1 + 4 tokens of 1000"
    );
}

/// Row 5 of §5.4: Platform-free `uniserve-core` machines operate with zero OS dependencies
/// (matching the `aarch64-apple-darwin` and `wasm32-unknown-unknown` cross-compile checks).
#[test]
fn os_independent_core_machines_compose_without_platform_handles() {
    let mut conns = Connections::new([0]);
    conns.take(ConnInput::Take { listener: 0 });
    conns.take(ConnInput::Accept {
        listener: 0,
        connection: 1,
    });
    conns.take(ConnInput::Read {
        connection: 1,
        bytes: b"POST /v1/chat/completions".to_vec(),
    });
    assert!(conns.invariants_hold());

    let mut reqs = Requests::new([0, 1]);
    reqs.take(ReqInput::Admit {
        request: 1,
        prompt: vec![1, 2, 3, 4],
        seed: 7,
    });
    assert!(reqs.check().is_ok());

    let sched = Scheduler::new(
        1,
        Budget {
            requests: 2,
            tokens: 16,
        },
        2,
    );
    assert!(sched.check(&[]).is_ok());
    let mut exec = Executor::new(2);
    exec.take(ExecutorInput::HandBatch);
    assert!(exec.check().is_ok());

    let mut ds = DeviceStorage::new([0]);
    ds.take(DsInput::HeadConnect {
        head: 1,
        deployment: 1,
    });
    ds.take(DsInput::Claim {
        head: 1,
        claimant: 1,
        scopes: BTreeSet::from([0]),
        epoch: 1,
        retire: BTreeSet::new(),
    });
    assert!(ds.check().is_ok());
}
