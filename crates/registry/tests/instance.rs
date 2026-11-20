//! End-to-end boundary tests for `registry`:
//! - longest-prefix resolution, sealing after `main` (`Fault::Sealed`), and `unregister`
//!   falling back to `uniserve-builtins`;
//! - handle-table enforcement (`NoHandle`, `WrongInterface`, `ReadOnly`, `Aliased`) on weights,
//!   `past`, and forbidden `launch` inside `Schedule::pick`;
//! - W1 guarantees: WASI import rejection, fuel exhaustion (`Fault::OutOfFuel`), and wall-clock
//!   epoch deadline (`Fault::EpochTimeout`);
//! - probes, bytecode-rewritten function bracketing, and call spans.

#![cfg(test)]

use std::path::PathBuf;
use std::process::Command;
use std::sync::{Arc, Mutex, OnceLock};

use registry::{
    Access, Argument, Budget, Error, Fault, Handle, Handles, Instance, InterfaceBackend, Module,
    ObjectEntry, Objects, OperatorBackend, Registry, Span, ok_reply, tensor_extra_borrows,
};
use uniserve::abi::dtype_code;
use uniserve::context::Context;
use uniserve::interface::Interface;
use uniserve::mesh::{DeviceMesh, Split};
use uniserve::model::Call;
use uniserve::objects::{
    CheckpointObject, DeviceObject, QueueObject, RequestStoreObject, SpanStoreObject, StatsObject,
    TensorObject,
};
use uniserve::request::{Request, RequestId};
use uniserve::schedule::{Batch, Budget as StepBudget, Group, Queue};
use uniserve::tensor::DType;
use uniserve::time::Instant;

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
            .args(["--package", "registry-deployment"])
            .arg("--target-dir")
            .arg(&target)
            .output()
            .expect("cargo runs");
        assert!(
            build.status.success(),
            "building the deployment: {}",
            String::from_utf8_lossy(&build.stderr)
        );

        std::fs::read(target.join("wasm32-unknown-unknown/release/registry-deployment.wasm"))
            .expect("the build wrote the module")
    });
    Module::new(bytes).expect("the module compiles")
}

/// A tensor of the test's base: its shape and element type.
type Shaped = (Vec<u64>, u32);

struct TestCheckpoint;

impl InterfaceBackend for TestCheckpoint {
    fn interface(&self) -> &'static str {
        <dyn CheckpointObject as Interface>::NAME
    }

    fn access(&self, method: u32) -> Access {
        <dyn CheckpointObject as Interface>::ACCESS[method as usize]
    }

    fn call(
        &mut self,
        handles: &mut Handles<ObjectEntry>,
        _handle: Handle,
        method: u32,
        input: &[u8],
    ) -> uniserve::Result<Vec<u8>> {
        match method {
            // file(&self, name: &str) -> Result<Vec<u8>>
            0 => {
                let (name,): (String,) = uniserve::abi::decode(input)?;
                match name.as_str() {
                    "config.json" => ok_reply(&br#"{"hidden_size": 8}"#.to_vec()),
                    other => Err(uniserve::Error::new(format!("no {other}"))),
                }
            }
            // tensor(&self, name: &str, axis: u32, split: Split) -> Result<u32>
            2 => {
                let (_name, _axis, _split): (String, u32, Split) = uniserve::abi::decode(input)?;
                // Weights are adopted READ-ONLY!
                let handle = handles.adopt(
                    Objects::TENSOR_INTERFACE,
                    ObjectEntry::Payload(Box::new((vec![8u64, 8], dtype_code(DType::F32)))),
                    Access::Read,
                );
                ok_reply(&handle)
            }
            other => Err(uniserve::interface::unknown(self.interface(), other)),
        }
    }
}

struct TestTensor;

impl InterfaceBackend for TestTensor {
    fn interface(&self) -> &'static str {
        <dyn TensorObject as Interface>::NAME
    }

    fn access(&self, method: u32) -> Access {
        <dyn TensorObject as Interface>::ACCESS[method as usize]
    }

    fn extra_borrows(
        &self,
        handle: Handle,
        method: u32,
        input: &[u8],
    ) -> Result<Vec<(&'static str, Vec<(Handle, Access)>)>, Fault> {
        tensor_extra_borrows(handle, method, input)
    }

    fn call(
        &mut self,
        handles: &mut Handles<ObjectEntry>,
        handle: Handle,
        method: u32,
        _input: &[u8],
    ) -> uniserve::Result<Vec<u8>> {
        match method {
            // shape
            0 => {
                let (shape, _) = handles
                    .check(handle, self.interface(), Access::Read)
                    .ok()
                    .and_then(ObjectEntry::downcast_ref::<Shaped>)
                    .ok_or_else(|| uniserve::Error::new("no tensor"))?;
                ok_reply(shape)
            }
            // dtype
            1 => {
                let (_, dtype) = handles
                    .check(handle, self.interface(), Access::Read)
                    .ok()
                    .and_then(ObjectEntry::downcast_ref::<Shaped>)
                    .ok_or_else(|| uniserve::Error::new("no tensor"))?;
                ok_reply(dtype)
            }
            // release
            4 => {
                handles.release(handle);
                ok_reply(&())
            }
            // copy_from, all_reduce
            5 | 6 => ok_reply(&()),
            other => Err(uniserve::interface::unknown(self.interface(), other)),
        }
    }
}

struct TestDevice;

impl InterfaceBackend for TestDevice {
    fn interface(&self) -> &'static str {
        <dyn DeviceObject as Interface>::NAME
    }

    fn access(&self, method: u32) -> Access {
        <dyn DeviceObject as Interface>::ACCESS[method as usize]
    }

    fn call(
        &mut self,
        handles: &mut Handles<ObjectEntry>,
        _handle: Handle,
        method: u32,
        input: &[u8],
    ) -> uniserve::Result<Vec<u8>> {
        match method {
            // tensor_temporary / tensor_new
            0 | 1 => {
                let (shape, dtype): (Vec<u64>, u32) = uniserve::abi::decode(input)?;
                let handle = handles.adopt(
                    Objects::TENSOR_INTERFACE,
                    ObjectEntry::Payload(Box::new((shape, dtype))),
                    Access::Write,
                );
                ok_reply(&handle)
            }
            other => Err(uniserve::interface::unknown(self.interface(), other)),
        }
    }
}

struct TestRequests;

impl RequestStoreObject for TestRequests {
    fn field(&self, _request: u64, field: u32) -> u64 {
        match field {
            4 => 3, // pending = 3
            _ => 0,
        }
    }

    fn output(&self, _request: u64, _name: &str) -> Vec<f32> {
        Vec::new()
    }

    fn extra(&self, _request: u64, _name: &str) -> Option<String> {
        None
    }
}

struct TestQueue;

impl QueueObject for TestQueue {
    fn options(&self) -> Vec<u8> {
        uniserve::abi::encode(&uniserve::options::Options {
            model: "toy".to_owned(),
            max_model_len: 4096,
            max_num_batched_tokens: 8192,
            max_running_requests: 64,
            chunked_prefill_size: 8192,
            tensor_parallel_size: 1,
            data_parallel_size: 1,
        })
        .expect("options encode")
    }

    fn group_hit(&self, _group: u32, _request: u64) -> u32 {
        0
    }
}

struct TestOperators(Arc<Mutex<Vec<String>>>);

impl OperatorBackend for TestOperators {
    fn call(
        &mut self,
        handles: &mut Handles<ObjectEntry>,
        key: &str,
        arguments: &[Argument],
    ) -> Result<Vec<u32>, String> {
        let outputs: Vec<u32> = arguments
            .iter()
            .filter(|arg| matches!(arg, Argument::Output))
            .map(|_| {
                let access = if key.starts_with("load") {
                    Access::Read
                } else {
                    Access::Write
                };
                handles.adopt(
                    Objects::TENSOR_INTERFACE,
                    ObjectEntry::Payload(Box::new((vec![8u64, 8], dtype_code(DType::F32)))),
                    access,
                )
            })
            .collect();
        if !key.starts_with("load") {
            self.0.lock().expect("log").push(key.to_owned());
        }
        Ok(outputs)
    }
}

fn model_objects(launched: Arc<Mutex<Vec<String>>>) -> (Objects, Handle) {
    let mut objects = Objects::new();
    objects.register_backend(TestCheckpoint);
    objects.register_backend(TestTensor);
    objects.register_backend_service(TestDevice, Access::Write);
    objects.register_service::<dyn RequestStoreObject>(Box::new(TestRequests), Access::Read);
    objects.set_operators(TestOperators(launched));
    let checkpoint = objects.adopt_payload(
        <dyn CheckpointObject as Interface>::NAME,
        (),
        Access::Read,
    );
    (objects, checkpoint)
}

fn schedule_objects() -> Objects {
    let mut objects = Objects::new();
    objects.register_service::<dyn QueueObject>(Box::new(TestQueue), Access::Read);
    objects.register_service::<dyn RequestStoreObject>(Box::new(TestRequests), Access::Read);
    objects
}

const BUDGET: Budget = Budget {
    fuel: 50_000_000,
    memory: 64 << 20,
    deadline_ms: 5_000,
};

const WHOLE: DeviceMesh = DeviceMesh::WHOLE;

fn open(instance: &mut Instance, checkpoint: Handle) -> u64 {
    let model = instance
        .call("Model", "ToyForCausalLM", 0, &(checkpoint, WHOLE))
        .expect("the model opens");
    instance
        .objects_mut()
        .downgrade_owned(Objects::TENSOR_INTERFACE);
    model
}

fn forward(
    instance: &mut Instance,
    launched: &Arc<Mutex<Vec<String>>>,
    model: u64,
    function: &str,
) -> Result<Vec<String>, Error> {
    let f32 = dtype_code(DType::F32);
    // Inputs + past are lent Read; present is lent Write!
    let mut lent = Vec::new();
    for _ in 0..6 {
        lent.push(instance.objects_mut().lend_payload(
            Objects::TENSOR_INTERFACE,
            (vec![4u64, 8], f32),
            Access::Read,
        ));
    }
    let present = instance.objects_mut().lend_payload(
        Objects::TENSOR_INTERFACE,
        (vec![4u64, 8], f32),
        Access::Write,
    );
    launched.lock().expect("the log").clear();

    type Output = (Option<u32>, Option<u32>, Option<u32>, Vec<(String, u32)>);
    let result: Result<Output, Error> = instance.call(
        "Model",
        "ToyForCausalLM",
        3,
        &(
            model,
            function,
            0u32,
            [lent[0], lent[1], lent[2], lent[3], lent[4]],
            vec![("kv".to_owned(), lent[5], present)],
            Vec::<uniserve::request::Request>::new(),
        ),
    );
    instance.objects_mut().end_call();

    let (tokens, _, _, named) = result?;
    assert!(tokens.is_some(), "the forward chose tokens");
    assert_eq!(named.len(), 1);
    assert_eq!(named[0].0, "doubled");

    Ok(launched.lock().expect("the log").clone())
}

#[test]
fn main_registers_every_implementation_at_its_key() {
    let (objects, _) = model_objects(Arc::default());
    let instance = Instance::new(&module(), objects, BUDGET).expect("instantiates");
    let table = instance.table();

    assert!(table.resolve("Model", "ToyForCausalLM").is_some());
    assert_eq!(
        table
            .resolve_with_path("Kernel", "double/fast")
            .map(|(path, _)| path),
        Some("double/fast")
    );
    assert_eq!(
        table
            .resolve_with_path("Kernel", "double/slow")
            .map(|(path, _)| path),
        Some("double")
    );
    assert!(table.resolve("Schedule", "schedule").is_some());
    assert!(table.resolve("Model", "OtherForCausalLM").is_none());
}

#[test]
fn a_model_opens_declares_its_contexts_and_says_what_runs_next() {
    let (objects, checkpoint) = model_objects(Arc::default());
    let mut instance = Instance::new(&module(), objects, BUDGET).expect("instantiates");
    let model = open(&mut instance, checkpoint);

    let contexts: Vec<(String, Context)> = instance
        .call("Model", "ToyForCausalLM", 1, &model)
        .expect("the model declares its state");
    assert_eq!(contexts.len(), 1);
    assert_eq!(contexts[0].0, "kv");
    assert!(contexts[0].1.appends());
    assert_eq!(contexts[0].1.bytes(), 8 * 4);

    let next: Option<Call> = instance
        .call(
            "Model",
            "ToyForCausalLM",
            2,
            &(model, Request::new(RequestId(7), None)),
        )
        .expect("the model responds next");
    assert_eq!(next, Some(Call::new("forward", 3)));
}

#[test]
fn an_operator_call_resolves_its_kernel_by_the_longest_prefix() {
    let launched = Arc::default();
    let (objects, checkpoint) = model_objects(Arc::clone(&launched));
    let mut instance = Instance::new(&module(), objects, BUDGET).expect("instantiates");
    let model = open(&mut instance, checkpoint);

    assert_eq!(
        forward(&mut instance, &launched, model, "forward").expect("the forward runs"),
        ["scaled_add", "scaled_add", "scaled_add", "sample"]
    );
    assert_eq!(
        forward(&mut instance, &launched, model, "fast").expect("the forward runs"),
        ["cat", "scaled_add", "sample"]
    );
}

#[test]
fn a_kernel_computes_a_call_from_its_argument_list() {
    let launched = Arc::default();
    let (objects, _) = model_objects(Arc::clone(&launched));
    let mut instance = Instance::new(&module(), objects, BUDGET).expect("instantiates");
    let f32 = dtype_code(DType::F32);

    for (key, expected) in [
        ("double", &["scaled_add", "scaled_add"][..]),
        ("double/fast", &["cat"][..]),
    ] {
        launched.lock().expect("the log").clear();
        let x = instance.objects_mut().lend_payload(
            Objects::TENSOR_INTERFACE,
            (vec![4u64, 8], f32),
            Access::Read,
        );
        let out = instance.objects_mut().lend_payload(
            Objects::TENSOR_INTERFACE,
            (vec![4u64, 8], f32),
            Access::Write,
        );

        let made: Vec<u32> = instance
            .call(
                "Kernel",
                key,
                1,
                &vec![Argument::Read(x), Argument::Write(out)],
            )
            .expect("the kernel computes the call");
        instance.objects_mut().end_call();

        assert!(made.is_empty(), "{key} makes no tensor");
        assert_eq!(*launched.lock().expect("the log"), expected, "{key}");
    }
}

#[test]
fn writing_a_weight_or_past_produces_fault_read_only() {
    for fn_name in ["write_weight", "write_past"] {
        let launched = Arc::default();
        let (objects, checkpoint) = model_objects(Arc::clone(&launched));
        let mut instance = Instance::new(&module(), objects, BUDGET).expect("instantiates");
        let model = open(&mut instance, checkpoint);

        let err = forward(&mut instance, &launched, model, fn_name)
            .expect_err("read-only write must fault");
        assert!(
            matches!(err, Error::Fault(Fault::ReadOnly(_))),
            "{fn_name}: expected Fault::ReadOnly, got {err:?}"
        );
    }
}

#[test]
fn registering_after_main_produces_fault_sealed() {
    let launched = Arc::default();
    let (objects, checkpoint) = model_objects(Arc::clone(&launched));
    let mut instance = Instance::new(&module(), objects, BUDGET).expect("instantiates");
    let model = open(&mut instance, checkpoint);

    let err = forward(&mut instance, &launched, model, "register_late")
        .expect_err("late register must fault");
    assert!(
        matches!(err, Error::Fault(Fault::Sealed { .. })),
        "expected Fault::Sealed, got {err:?}"
    );
}

#[test]
fn launch_inside_schedule_pick_faults_with_wrong_interface_or_no_handle() {
    let mut registry =
        Registry::with_builtins(Some(&module()), schedule_objects(), BUDGET).expect("registers");
    let queue = Queue::new(
        Vec::new(),
        vec![Request::new(RequestId(999), None)],
        vec![Group::new(0, 1024, Vec::new())],
        Instant::from_nanos(0),
    );
    let budget = StepBudget {
        tokens: 8192,
        requests: 256,
        buckets: Vec::new(),
    };

    let err = registry
        .call::<_, Vec<Batch>>("Schedule", "schedule", 0, &(queue, budget.clone()))
        .expect_err("launch inside Schedule::pick must fault");
    assert!(
        matches!(
            err,
            Error::Fault(Fault::WrongInterface { .. } | Fault::NoHandle(_))
        ),
        "expected handle fault, got {err:?}"
    );

    // Unregistering the faulted deployment schedule immediately falls back to built-in `arrival`,
    // and serving continues cleanly with zero failed requests!
    assert!(registry.unregister("Schedule", "schedule"));
    let normal_queue = Queue::new(
        Vec::new(),
        vec![Request::new(RequestId(1), None)],
        vec![Group::new(0, 1024, Vec::new())],
        Instant::from_nanos(0),
    );
    let batches: Vec<Batch> = registry
        .call("Schedule", "schedule", 0, &(normal_queue, budget))
        .expect("built-in arrival takes over seamlessly");
    assert_eq!(batches[0].work[0].request.0, 1);
    assert_eq!(batches[0].work[0].tokens, 3);
}

#[test]
fn a_trap_ends_the_instance_with_the_packages_panic() {
    let launched = Arc::default();
    let (objects, checkpoint) = model_objects(Arc::clone(&launched));
    let mut instance = Instance::new(&module(), objects, BUDGET).expect("instantiates");
    let model = open(&mut instance, checkpoint);

    let error = forward(&mut instance, &launched, model, "trap").expect_err("the forward traps");
    let Error::Ended(reason) = &error else {
        panic!("a trap ends the instance: {error}");
    };
    assert!(reason.contains("traps on purpose"), "{reason}");
    assert!(matches!(
        instance.call::<_, u64>("Model", "ToyForCausalLM", 0, &(checkpoint, WHOLE)),
        Err(Error::Ended(_))
    ));
}

#[test]
fn a_call_past_its_fuel_faults_with_out_of_fuel() {
    let launched = Arc::default();
    let (objects, checkpoint) = model_objects(Arc::clone(&launched));
    let mut instance = Instance::new(&module(), objects, BUDGET).expect("instantiates");
    let model = open(&mut instance, checkpoint);

    let error = forward(&mut instance, &launched, model, "spin").expect_err("spins past fuel");
    assert_eq!(error, Error::Fault(Fault::OutOfFuel));
}

#[test]
fn w1_infinite_loop_traps_within_epoch_deadline_and_wasi_import_is_rejected() {
    // 1. WASI import rejection (W1)
    let wasi_wat = r#"
        (module
            (import "wasi_snapshot_preview1" "fd_write" (func (param i32 i32 i32 i32) (result i32)))
        )
    "#;
    let wasi_bytes = wat::parse_str(wasi_wat).expect("valid wat");
    let load_err = Module::new(&wasi_bytes).expect_err("WASI import must be rejected");
    assert!(
        matches!(load_err, Error::Load(ref msg) if msg.contains("wasi_snapshot_preview1")),
        "expected WASI load rejection, got {load_err:?}"
    );

    // 2. Wall-clock epoch deadline triggers even when fuel is huge (W1)
    let launched = Arc::default();
    let (objects, checkpoint) = model_objects(Arc::clone(&launched));
    let epoch_budget = Budget {
        fuel: u64::MAX / 2,
        memory: 64 << 20,
        deadline_ms: 80,
    };
    let mut instance = Instance::new(&module(), objects, epoch_budget).expect("instantiates");
    let model = open(&mut instance, checkpoint);
    let started = std::time::Instant::now();
    let error = forward(&mut instance, &launched, model, "spin").expect_err("epoch timeout");
    let elapsed = started.elapsed();
    assert_eq!(error, Error::Fault(Fault::EpochTimeout));
    assert!(
        elapsed < std::time::Duration::from_secs(2),
        "epoch timeout took too long: {elapsed:?}"
    );
}

#[test]
fn deployment_covers_uniserve_builtins_and_unregister_restores_arrival() {
    let two_waiting = || {
        let waiting = vec![
            Request::new(RequestId(1), None),
            Request::new(RequestId(2), None),
        ];
        let queue = Queue::new(
            Vec::new(),
            waiting,
            vec![Group::new(0, 1024, Vec::new())],
            Instant::from_nanos(0),
        );
        let budget = StepBudget {
            tokens: 8192,
            requests: 256,
            buckets: Vec::new(),
        };
        (queue, budget)
    };

    // Builtins alone serve `arrival` (reads pending = 3 from RequestStore).
    let mut builtins_only =
        Registry::with_builtins(None, schedule_objects(), BUDGET).expect("builtins");
    let batches: Vec<Batch> = builtins_only
        .call("Schedule", "schedule", 0, &two_waiting())
        .expect("built-in arrival picks");
    let work: Vec<(u64, u32)> = batches[0]
        .work
        .iter()
        .map(|w| (w.request.0, w.tokens))
        .collect();
    assert_eq!(work, [(1, 3), (2, 3)]);

    // Deployment covers `arrival` with `Fifo` (1 token each).
    let mut combined =
        Registry::with_builtins(Some(&module()), schedule_objects(), BUDGET).expect("combined");
    let batches: Vec<Batch> = combined
        .call("Schedule", "schedule", 0, &two_waiting())
        .expect("deployment schedule picks");
    let work: Vec<(u64, u32)> = batches[0]
        .work
        .iter()
        .map(|w| (w.request.0, w.tokens))
        .collect();
    assert_eq!(work, [(1, 1), (2, 1)]);

    // `unregister` pops deployment's `Fifo`, falling back to `uniserve-builtins` `arrival`!
    assert!(combined.unregister("Schedule", "schedule"));
    let batches: Vec<Batch> = combined
        .call("Schedule", "schedule", 0, &two_waiting())
        .expect("restored arrival picks");
    let work: Vec<(u64, u32)> = batches[0]
        .work
        .iter()
        .map(|w| (w.request.0, w.tokens))
        .collect();
    assert_eq!(work, [(1, 3), (2, 3)]);
}

#[test]
fn every_call_through_the_core_closes_a_span() {
    let launched = Arc::default();
    let (objects, checkpoint) = model_objects(Arc::clone(&launched));
    let mut instance = Instance::new(&module(), objects, BUDGET).expect("instantiates");
    let spans: Arc<Mutex<Vec<Span>>> = Arc::default();
    let observed = Arc::clone(&spans);
    instance.observe(move |span| observed.lock().expect("spans").push(span.clone()));

    let model = open(&mut instance, checkpoint);
    forward(&mut instance, &launched, model, "fast").expect("the forward runs");

    let spans = spans.lock().expect("spans");
    let named: Vec<(&str, &str, bool)> = spans
        .iter()
        .map(|span| (span.interface.as_str(), span.key.as_str(), span.module))
        .collect();
    assert_eq!(
        named,
        [
            ("Kernel", "load/f32", false),
            ("Model", "ToyForCausalLM", true),
            ("Kernel", "cat", false),
            ("Kernel", "double/fast", true),
            ("Kernel", "scaled_add", false),
            ("Kernel", "sample", false),
            ("Model", "ToyForCausalLM", true),
        ]
    );
    assert!(spans.iter().all(|span| span.end >= span.start));
}

#[derive(Default, Clone)]
struct ProbeState {
    function: Arc<Mutex<Option<uniserve::probe::Function>>>,
    queue: Arc<Mutex<Option<Queue>>>,
    metrics: Arc<Mutex<Vec<(u32, String, f64)>>>,
}

impl SpanStoreObject for ProbeState {
    fn field(&self, _span: u64, field: u32) -> Vec<u8> {
        match field {
            0 => self
                .function
                .lock()
                .expect("fn")
                .as_ref()
                .and_then(|f| uniserve::abi::encode(f).ok())
                .unwrap_or_default(),
            5 => self
                .queue
                .lock()
                .expect("queue")
                .as_ref()
                .and_then(|q| uniserve::abi::encode(q).ok())
                .unwrap_or_default(),
            _ => Vec::new(),
        }
    }
}

impl StatsObject for ProbeState {
    fn series(&mut self, _name: &str) -> u32 {
        0
    }

    fn metric(&mut self, kind: u32, message: &[u8], value: f64) {
        let (name, labels): (String, Vec<(String, String)>) =
            uniserve::abi::decode(message).expect("metric message");
        let labelled = labels.iter().fold(name, |name, (key, value)| {
            format!("{name}{{{key}={value}}}")
        });
        self.metrics
            .lock()
            .expect("metrics")
            .push((kind, labelled, value));
    }
}

const WAITING_FIRST: &str = "registry_deployment::waiting_first";

#[test]
fn probes_attach_rewrite_and_close_spans_without_host_trait() {
    let module = module();
    let functions = module.functions().expect("the module's functions");
    assert!(functions.iter().any(|name| name == WAITING_FIRST));

    let state = ProbeState::default();
    let mut objects = Objects::new();
    objects.register_service::<dyn SpanStoreObject>(Box::new(state.clone()), Access::Read);
    objects.register_service::<dyn StatsObject>(Box::new(state.clone()), Access::Write);
    let mut registry = Registry::new(None, Some(&module), objects, BUDGET).expect("registers");

    let mut known: Vec<uniserve::probe::Function> =
        registry::interface_functions::<dyn uniserve::schedule::Schedule>().collect();
    known.push(uniserve::probe::Function::new(WAITING_FIRST, false));
    known.push(registry::kernel_function("double"));
    let mut probes = registry::Probes::attach(&mut registry, &known).expect("probes attach");
    assert_eq!(
        probes.functions().collect::<Vec<_>>(),
        ["Schedule::pick", WAITING_FIRST]
    );
    assert_eq!(probes.probes(), ["picks"]);

    // Close a span of `Schedule::pick`
    let make_queue = || {
        Queue::new(
            Vec::new(),
            vec![
                Request::new(RequestId(1), None),
                Request::new(RequestId(2), None),
            ],
            vec![Group::new(0, 1024, Vec::new())],
            Instant::from_nanos(0),
        )
    };
    *state.function.lock().expect("fn") =
        Some(uniserve::probe::Function::new("Schedule::pick", false));
    *state.queue.lock().expect("q") = Some(make_queue());
    let span = uniserve::probe::Span::new(
        1,
        Instant::from_nanos(1_000_000),
        Instant::from_nanos(2_500_000),
        7,
    );
    probes
        .close(&mut registry, "Schedule::pick", &span)
        .expect("probe closes span");
    assert_eq!(
        *state.metrics.lock().expect("metrics"),
        [
            (1, "waiting".to_owned(), 2.0),
            (
                2,
                "call_seconds{function=Schedule::pick}".to_owned(),
                0.0015
            ),
        ]
    );

    // Bytecode-rewritten probed copy reports entry and exit brackets.
    let probed = module
        .probed(&[WAITING_FIRST.to_owned()])
        .expect("probed copy");
    let points: Arc<Mutex<Vec<(u32, bool)>>> = Arc::default();
    let observed = Arc::clone(&points);
    let mut probe_objects = schedule_objects();
    probe_objects.set_probe(move |function, exit| {
        observed.lock().expect("points").push((function, exit));
    });
    let mut instance = Instance::new(&probed, probe_objects, BUDGET).expect("instantiates");
    let budget = StepBudget {
        tokens: 8192,
        requests: 256,
        buckets: Vec::new(),
    };
    let batches: Vec<Batch> = instance
        .call("Schedule", "schedule", 0, &(make_queue(), budget))
        .expect("probed schedule picks");
    assert_eq!(batches[0].work.len(), 2);
    assert_eq!(*points.lock().expect("points"), [(0, false), (0, true)]);
}
