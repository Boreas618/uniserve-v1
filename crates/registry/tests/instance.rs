//! The core's five things on a deployment built into a module: resolution by longest prefix,
//! isolation under fuel, lent handles, the calls of a model and of a schedule, and spans.

#![cfg(test)]

use std::path::PathBuf;
use std::process::Command;
use std::sync::{Arc, Mutex, OnceLock};

use registry::{Argument, Budget, Error, Handles, Host, Instance, Module, Span};
use uniserve::abi::dtype_code;
use uniserve::context::Context;
use uniserve::mesh::{DeviceMesh, Split};
use uniserve::model::Call;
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

/// The base's side of the test: tensors that are shapes alone, and a log of the base's kernels
/// the module launched.
#[derive(Default)]
struct Base {
    tensors: Handles<Shaped>,
    launched: Arc<Mutex<Vec<String>>>,
}

impl Host for Base {
    fn checkpoint_file(&mut self, _checkpoint: u32, name: &str) -> Result<Vec<u8>, String> {
        match name {
            "config.json" => Ok(br#"{"hidden_size": 8}"#.to_vec()),
            other => Err(format!("no {other}")),
        }
    }

    fn tensor_shape(&mut self, tensor: u32) -> Result<Vec<u64>, String> {
        let (shape, _) = self.tensors.get(tensor).ok_or("no tensor")?;
        Ok(shape.clone())
    }

    fn tensor_dtype(&mut self, tensor: u32) -> Result<u32, String> {
        let (_, dtype) = self.tensors.get(tensor).ok_or("no tensor")?;
        Ok(*dtype)
    }

    fn tensor_temporary(&mut self, shape: &[u64], dtype: u32) -> Result<u32, String> {
        Ok(self.tensors.adopt((shape.to_vec(), dtype)))
    }

    fn tensor_release(&mut self, tensor: u32) {
        self.tensors.release(tensor);
    }

    fn call(&mut self, key: &str, arguments: &[Argument]) -> Result<Vec<u32>, String> {
        for argument in arguments {
            if let Argument::Read(tensor) | Argument::Write(tensor) = argument
                && self.tensors.get(*tensor).is_none()
            {
                return Err(format!("{key} was passed a tensor the base does not hold"));
            }
        }
        self.launched.lock().expect("the log").push(key.to_owned());
        Ok(Vec::new())
    }

    fn request_field(&mut self, _request: u64, field: u32) -> u64 {
        // `pending`: three tokens wait.
        match field {
            4 => 3,
            _ => 0,
        }
    }
}

const BUDGET: Budget = Budget {
    fuel: 50_000_000,
    memory: 64 << 20,
};

const WHOLE: DeviceMesh = DeviceMesh {
    tensor: Split::WHOLE,
    pipeline: Split::WHOLE,
    sequence: Split::WHOLE,
    experts: Split::WHOLE,
};

/// The model the deployment registered for `ToyForCausalLM`, opened in `instance`.
fn open(instance: &mut Instance<Base>) -> u64 {
    instance
        .call("Model", "ToyForCausalLM", 0, &(1u32, WHOLE))
        .expect("the model opens")
}

/// A forward of `function` over a lent batch of one context: the kernels of the base it
/// launched, in order.
fn forward(
    instance: &mut Instance<Base>,
    model: u64,
    function: &str,
) -> Result<Vec<String>, Error> {
    let f32 = dtype_code(DType::F32);
    let lent: Vec<u32> = (0..7)
        .map(|_| instance.host_mut().tensors.lend((vec![4, 8], f32)))
        .collect();
    let launched = Arc::clone(&instance.host().launched);
    launched.lock().expect("the log").clear();

    type Handed = (Option<u32>, Option<u32>, Option<u32>, Vec<(String, u32)>);
    let result: Result<Handed, Error> = instance.call(
        "Model",
        "ToyForCausalLM",
        3,
        &(
            model,
            function,
            0u32,
            [lent[0], lent[1], lent[2], lent[3], lent[4]],
            vec![("kv".to_owned(), lent[5], lent[6])],
            Vec::<uniserve::request::Request>::new(),
        ),
    );
    instance.host_mut().tensors.end_call();

    let (tokens, _, _, named) = result?;
    assert!(tokens.is_some(), "the forward chose tokens");
    assert_eq!(named.len(), 1);
    assert_eq!(named[0].0, "doubled");

    let log = launched.lock().expect("the log").clone();
    Ok(log)
}

#[test]
fn main_registers_every_implementation_at_its_key() {
    let instance = Instance::new(&module(), Base::default(), BUDGET).expect("instantiates");
    let table = instance.table();

    assert!(table.resolve("Model", "ToyForCausalLM").is_some());
    assert_eq!(
        table.resolve("Kernel", "double/fast").map(|(path, _)| path),
        Some("double/fast")
    );
    assert_eq!(
        table.resolve("Kernel", "double/slow").map(|(path, _)| path),
        Some("double")
    );
    assert!(table.resolve("Schedule", "schedule").is_some());
    assert!(table.resolve("Model", "OtherForCausalLM").is_none());
}

#[test]
fn a_model_opens_declares_its_contexts_and_says_what_runs_next() {
    let mut instance = Instance::new(&module(), Base::default(), BUDGET).expect("instantiates");
    let model = open(&mut instance);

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
        .expect("the model answers next");
    assert_eq!(next, Some(Call::new("forward", 3)));
}

#[test]
fn an_operator_call_resolves_its_kernel_by_the_longest_prefix() {
    let mut instance = Instance::new(&module(), Base::default(), BUDGET).expect("instantiates");
    let model = open(&mut instance);

    // `double` resolves to the module's kernel at `double`, which adds twice; the forward then
    // adds into the present half and samples.
    assert_eq!(
        forward(&mut instance, model, "forward").expect("the forward runs"),
        ["scaled_add", "scaled_add", "scaled_add", "sample"]
    );
    // `double/fast` resolves to the kernel registered at the narrower key.
    assert_eq!(
        forward(&mut instance, model, "fast").expect("the forward runs"),
        ["cat", "scaled_add", "sample"]
    );
}

/// The base hands a call to the module's kernel at the longest path covering its key as the
/// call's argument list, over tensors it lent: what an update's comparison computes its reference
/// with when the module it replaces registers a kernel at the key.
#[test]
fn a_kernel_computes_a_call_from_its_argument_list() {
    let mut instance = Instance::new(&module(), Base::default(), BUDGET).expect("instantiates");
    let launched = Arc::clone(&instance.host().launched);
    let f32 = dtype_code(DType::F32);

    for (key, expected) in [
        ("double", &["scaled_add", "scaled_add"][..]),
        ("double/fast", &["cat"][..]),
    ] {
        launched.lock().expect("the log").clear();
        let x = instance.host_mut().tensors.lend((vec![4, 8], f32));
        let out = instance.host_mut().tensors.lend((vec![4, 8], f32));

        let made: Vec<u32> = instance
            .call(
                "Kernel",
                key,
                1,
                &vec![Argument::Read(x), Argument::Write(out)],
            )
            .expect("the kernel computes the call");
        instance.host_mut().tensors.end_call();

        assert!(made.is_empty(), "{key} makes no tensor");
        assert_eq!(*launched.lock().expect("the log"), expected, "{key}");
    }
}

#[test]
fn every_lent_handle_ends_with_its_call() {
    let mut instance = Instance::new(&module(), Base::default(), BUDGET).expect("instantiates");
    let model = open(&mut instance);
    forward(&mut instance, model, "forward").expect("the forward runs");

    // The forward's temporaries were released by the package or handed to the base as outputs
    // (the chosen tokens and the named output, which the test leaves held), and every lent
    // handle ended with the call.
    assert_eq!(instance.host().tensors.held(), 2);
}

#[test]
fn a_schedule_is_called_through_its_interface() {
    let mut instance = Instance::new(&module(), Base::default(), BUDGET).expect("instantiates");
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

    let batches: Vec<Batch> = instance
        .call("Schedule", "schedule", 0, &(queue, budget))
        .expect("the schedule picks");
    assert_eq!(batches.len(), 1);
    assert_eq!(batches[0].group, 0);
    let requests: Vec<u64> = batches[0].work.iter().map(|work| work.request.0).collect();
    assert_eq!(requests, [1, 2]);
}

#[test]
fn a_trap_ends_the_instance_with_the_package_s_panic() {
    let mut instance = Instance::new(&module(), Base::default(), BUDGET).expect("instantiates");
    let model = open(&mut instance);

    let error = forward(&mut instance, model, "trap").expect_err("the forward traps");
    let Error::Ended(reason) = &error else {
        panic!("a trap ends the instance: {error}");
    };
    assert!(reason.contains("traps on purpose"), "{reason}");

    // The instance answers nothing more; another instance of the module serves.
    assert!(matches!(
        instance.call::<_, u64>("Model", "ToyForCausalLM", 0, &(1u32, WHOLE)),
        Err(Error::Ended(_))
    ));
    let mut fresh = Instance::new(&module(), Base::default(), BUDGET).expect("instantiates");
    let model = open(&mut fresh);
    forward(&mut fresh, model, "forward").expect("a new instance runs");
}

#[test]
fn a_call_past_its_fuel_ends_the_instance() {
    let mut instance = Instance::new(&module(), Base::default(), BUDGET).expect("instantiates");
    let model = open(&mut instance);

    let error = forward(&mut instance, model, "spin").expect_err("the forward never returns");
    assert_eq!(error, Error::Ended("it ran past its fuel".to_owned()));
}

#[test]
fn an_unregistered_key_is_unresolved() {
    let mut instance = Instance::new(&module(), Base::default(), BUDGET).expect("instantiates");

    assert_eq!(
        instance.call::<_, u64>("Model", "OtherForCausalLM", 0, &(1u32, WHOLE)),
        Err(Error::Unresolved {
            interface: "Model".to_owned(),
            key: "OtherForCausalLM".to_owned(),
        })
    );
}

#[test]
fn every_call_through_the_core_closes_a_span() {
    let mut instance = Instance::new(&module(), Base::default(), BUDGET).expect("instantiates");
    let spans: Arc<Mutex<Vec<Span>>> = Arc::default();
    let observed = Arc::clone(&spans);
    instance.observe(move |span| observed.lock().expect("spans").push(span.clone()));

    let model = open(&mut instance);
    forward(&mut instance, model, "fast").expect("the forward runs");

    let spans = spans.lock().expect("spans");
    let named: Vec<(&str, &str, bool)> = spans
        .iter()
        .map(|span| (span.interface.as_str(), span.key.as_str(), span.module))
        .collect();
    assert_eq!(
        named,
        [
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

/// A built-in schedule: every waiting request whose record states pending tokens, each with
/// all of them, into group 0, newest first.
struct Newest;

impl uniserve::schedule::Schedule for Newest {
    fn pick(&mut self, queue: &Queue, _budget: &StepBudget) -> Vec<Batch> {
        let Some(group) = queue.groups().first() else {
            return Vec::new();
        };
        let mut batch = Batch::new(group);
        let mut waiting: Vec<&Request> = queue.waiting().collect();
        waiting.reverse();
        for request in waiting {
            batch.work.push(uniserve::schedule::Work {
                request: request.id(),
                tokens: request.pending(),
            });
        }
        vec![batch]
    }

    fn preempt(
        &mut self,
        _queue: &Queue,
        _shortage: &uniserve::schedule::Shortage,
    ) -> Vec<uniserve::schedule::Victim> {
        Vec::new()
    }
}

fn newest() {
    uniserve::register::schedule(Newest);
}

/// A queue of two waiting requests over one group.
fn two_waiting() -> (Queue, StepBudget) {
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
}

#[test]
fn a_built_in_package_runs_natively_with_the_base_answering_it() {
    let mut registry =
        registry::Registry::new(&[newest], None, Base::default, BUDGET).expect("registers");
    let batches: Vec<Batch> = registry
        .call("Schedule", "schedule", 0, &two_waiting())
        .expect("the built-in schedule picks");

    // The built-in reads each request's pending tokens from the base: three.
    let work: Vec<(u64, u32)> = batches[0]
        .work
        .iter()
        .map(|work| (work.request.0, work.tokens))
        .collect();
    assert_eq!(work, [(2, 3), (1, 3)]);
}

#[test]
fn the_deployment_covers_a_built_in_package_at_its_key() {
    let mut registry = registry::Registry::new(&[newest], Some(&module()), Base::default, BUDGET)
        .expect("registers");
    let batches: Vec<Batch> = registry
        .call("Schedule", "schedule", 0, &two_waiting())
        .expect("the deployment's schedule picks");

    // The deployment's schedule takes each waiting request in arrival order, one token each.
    let work: Vec<(u64, u32)> = batches[0]
        .work
        .iter()
        .map(|work| (work.request.0, work.tokens))
        .collect();
    assert_eq!(work, [(1, 1), (2, 1)]);
    assert_eq!(registry.keys("Schedule"), ["schedule"]);
}

/// The base's side of the probe tests: the span it closes, the probe points a probed copy
/// reported, and the metrics the probes wrote.
#[derive(Default)]
struct Observer {
    /// The function and the queue of the span being closed.
    function: Option<uniserve::probe::Function>,
    queue: Option<Queue>,
    points: Arc<Mutex<Vec<(u32, bool)>>>,
    metrics: Arc<Mutex<Vec<(u32, String, f64)>>>,
}

impl Host for Observer {
    fn span_field(&mut self, _span: u64, field: u32) -> Vec<u8> {
        match field {
            0 => self
                .function
                .as_ref()
                .and_then(|function| uniserve::abi::encode(function).ok())
                .unwrap_or_default(),
            5 => self
                .queue
                .as_ref()
                .and_then(|queue| uniserve::abi::encode(queue).ok())
                .unwrap_or_default(),
            _ => Vec::new(),
        }
    }

    fn probe(&mut self, function: u32, exit: bool) {
        self.points.lock().expect("points").push((function, exit));
    }

    fn metric(&mut self, kind: u32, message: &[u8], value: f64) {
        let (name, labels): (String, Vec<(String, String)>) =
            uniserve::abi::decode(message).expect("a metric's message");
        let labelled = labels.iter().fold(name, |name, (key, value)| {
            format!("{name}{{{key}={value}}}")
        });
        self.metrics
            .lock()
            .expect("metrics")
            .push((kind, labelled, value));
    }
}

/// The function `registry_deployment::waiting_first`, which `Fifo::pick` calls.
const WAITING_FIRST: &str = "registry_deployment::waiting_first";

#[test]
fn a_probe_attaches_to_the_functions_it_enables() {
    let module = module();
    let functions = module.functions().expect("the module's functions");
    assert!(
        functions.iter().any(|name| name == WAITING_FIRST),
        "the module names its functions: {functions:?}"
    );

    let mut registry =
        registry::Registry::new(&[], Some(&module), Observer::default, BUDGET).expect("registers");
    let mut known: Vec<uniserve::probe::Function> =
        registry::interface_functions::<dyn uniserve::schedule::Schedule>().collect();
    known.push(uniserve::probe::Function::new(WAITING_FIRST, false));
    known.push(registry::kernel_function("double"));
    let probes = registry::Probes::attach(&mut registry, &known).expect("probes attach");

    // The probe attached to the schedule's pick and to the package's function, not to the
    // schedule's preempt or the kernel.
    assert_eq!(
        probes.functions().collect::<Vec<_>>(),
        ["Schedule::pick", WAITING_FIRST]
    );
    assert_eq!(probes.probes(), ["picks"]);
}

#[test]
fn a_probed_copy_reports_the_entry_and_exit_of_each_chosen_function() {
    let probed = module()
        .probed(&[WAITING_FIRST.to_owned()])
        .expect("the copy compiles");
    let observer = Observer::default();
    let points = Arc::clone(&observer.points);
    let mut instance = Instance::new(&probed, observer, BUDGET).expect("instantiates");

    let batches: Vec<Batch> = instance
        .call("Schedule", "schedule", 0, &two_waiting())
        .expect("the copy's schedule picks");

    // The copy computes what the module computes, and its function passed both points once.
    assert_eq!(batches[0].work.len(), 2);
    assert_eq!(*points.lock().expect("points"), [(0, false), (0, true)]);
}

#[test]
fn a_closed_span_reaches_every_probe_attached_to_its_function() {
    let module = module();
    let observer = Observer::default();
    let metrics = Arc::clone(&observer.metrics);
    let mut registry = registry::Registry::new(
        &[],
        Some(&module),
        move || Observer {
            metrics: Arc::clone(&metrics),
            ..Observer::default()
        },
        BUDGET,
    )
    .expect("registers");
    let metrics = Arc::clone(&observer.metrics);
    let known: Vec<uniserve::probe::Function> =
        registry::interface_functions::<dyn uniserve::schedule::Schedule>().collect();
    let probes = registry::Probes::attach(&mut registry, &known).expect("probes attach");

    // The base closes a pick of two waiting requests that took 1.5 ms.
    let (queue, _) = two_waiting();
    if let Some(module) = registry.module() {
        let host = module.host_mut();
        host.function = Some(uniserve::probe::Function::new("Schedule::pick", false));
        host.queue = Some(queue);
    }
    let span = uniserve::probe::Span::new(
        1,
        Instant::from_nanos(1_000_000),
        Instant::from_nanos(2_500_000),
        7,
    );
    probes
        .close(&mut registry, "Schedule::pick", &span)
        .expect("the probe closes the span");
    probes
        .close(&mut registry, "Schedule::preempt", &span)
        .expect("no probe is attached");

    // A gauge (kind 1) of the queue's two waiting requests, and a histogram (kind 2) of the
    // call's 1.5 ms.
    assert_eq!(
        *metrics.lock().expect("metrics"),
        [
            (1, "waiting".to_owned(), 2.0),
            (
                2,
                "call_seconds{function=Schedule::pick}".to_owned(),
                0.0015
            ),
        ]
    );
}
