//! End-to-end boundary tests for `registry`:
//! - longest-prefix resolution, sealing after `main` (`Fault::Sealed`), and `unregister`
//!   falling back to `evoserve-builtins`;
//! - handle-table enforcement (`NoHandle`, `WrongInterface`, `ReadOnly`, `Aliased`) on weights,
//!   `past`, and forbidden `launch` inside `Schedule::pick`;
//! - custom operator execution, with no host operator to fall back on;
//! - two registrations of one interface (`Tier` host vs mock, `Load` safetensors vs dummy,
//!   `Sample`, `Accept`);
//! - the sandbox's guarantees: WASI import rejection, fuel exhaustion (`Fault::OutOfFuel`), and
//!   wall-clock epoch deadline (`Fault::EpochTimeout`);
//! - probes, bytecode-rewritten function bracketing, and call spans.

#![cfg(test)]

use std::path::PathBuf;
use std::process::Command;
use std::sync::{Arc, Mutex, OnceLock};

use evoserve::abi::{dtype_code, dtype_of};
use evoserve::context::Context;
use evoserve::interface::Interface;
use evoserve::mesh::{DeviceMesh, Split};
use evoserve::model::Forward;
use evoserve::objects::{
    CheckpointObject, DeviceObject, MediaObject, ModuleObject, QueueObject, RequestStoreObject,
    SpanStoreObject, StatsObject, TensorObject,
};
use evoserve::request::{Request, RequestId};
use evoserve::decision::Brand;
use evoserve::interface::Stub;
use evoserve::schedule::{Budget as StepBudget, Group, Queue, Schedule as _};
use evoserve::tensor::DType;
use evoserve::tier::Key;
use evoserve::time::Instant;
use registry::{
    Access, Argument, Budget, Error, Extent, Fault, Handle, Handles, Instance, InterfaceBackend,
    Module, ObjectEntry, Objects, Registry, Span, Term, module_extra_borrows, ok_reply,
    tensor_extra_borrows,
};
use serde::Deserialize;

fn build_package_wasm(manifest_path: Option<&str>, package: &str, bin_name: &str) -> Vec<u8> {
    let target = PathBuf::from(env!("CARGO_TARGET_TMPDIR")).join("packages");
    let mut cmd = Command::new(env!("CARGO"));
    cmd.args(["build", "--release", "--offline", "--quiet"])
        .args(["--target", "wasm32-unknown-unknown"])
        .args([
            "--config",
            r#"target.wasm32-unknown-unknown.rustflags=["--cfg", "getrandom_backend=\"custom\""]"#,
        ]);
    if let Some(manifest) = manifest_path {
        let workspace_root = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("../..")
            .join(manifest);
        cmd.arg("--manifest-path").arg(workspace_root);
    }
    let build = cmd
        .args(["--package", package])
        .arg("--target-dir")
        .arg(&target)
        .output()
        .expect("cargo runs");
    assert!(
        build.status.success(),
        "building {package}: {}",
        String::from_utf8_lossy(&build.stderr)
    );
    std::fs::read(target.join(format!("wasm32-unknown-unknown/release/{bin_name}.wasm")))
        .expect("the build wrote the module")
}

/// The test deployment's module, built once for wasm32 with the cargo that runs the test.
fn module() -> Module {
    static BYTES: OnceLock<Vec<u8>> = OnceLock::new();
    let bytes = BYTES
        .get_or_init(|| build_package_wasm(None, "registry-deployment", "registry-deployment"));
    Module::new(bytes).expect("the module compiles")
}

/// The mock Qwen3 deployment module (`tests/packages/mock` + `packages/models/qwen3`), built once for wasm32.
fn mock_module() -> Module {
    static BYTES: OnceLock<Vec<u8>> = OnceLock::new();
    let bytes = BYTES.get_or_init(|| {
        build_package_wasm(
            Some("tests/deployments/Cargo.toml"),
            "deployment-qwen3-mock",
            "deployment-qwen3-mock",
        )
    });
    Module::new(bytes).expect("the mock module compiles")
}

#[derive(Deserialize)]
enum EncodedSource {
    Triton {
        #[expect(dead_code)]
        files: Vec<EncodedFile>,
        module: String,
        kernel: String,
    },
    CuteDsl {
        #[expect(dead_code)]
        files: Vec<EncodedFile>,
        module: String,
    },
    Cuda {
        #[expect(dead_code)]
        files: Vec<EncodedFile>,
        module: String,
    },
}

#[derive(Deserialize)]
struct EncodedFile {
    #[expect(dead_code)]
    path: String,
    #[expect(dead_code)]
    package: String,
    #[expect(dead_code)]
    file: String,
}

#[derive(Deserialize)]
#[expect(dead_code)]
enum EncodedConst {
    Integer(i64),
    Float(f64),
    Bool(bool),
    Text(String),
    Type { name: String, aligned: bool },
    List(Vec<i64>),
}

#[derive(Clone, Debug)]
struct Shaped {
    shape: Vec<u64>,
    strides: Vec<u64>,
    offset: u64,
    dtype: u32,
    bytes: Vec<u8>,
}

impl Shaped {
    fn contiguous(shape: Vec<u64>, dtype_val: u32) -> Self {
        let mut strides = vec![1u64; shape.len()];
        let mut stride = 1u64;
        for i in (0..shape.len()).rev() {
            strides[i] = stride;
            stride = stride.saturating_mul(shape[i]);
        }
        let elem_bytes = dtype_of(dtype_val).map(DType::size).unwrap_or(4);
        let nbytes = shape.iter().product::<u64>() as usize * elem_bytes;
        Self {
            shape,
            strides,
            offset: 0,
            dtype: dtype_val,
            bytes: vec![0u8; nbytes],
        }
    }
}

struct TestCheckpoint {
    format: String,
    config_json: Vec<u8>,
}

impl Default for TestCheckpoint {
    fn default() -> Self {
        Self {
            format: "safetensors".to_owned(),
            config_json: br#"{"hidden_size": 8}"#.to_vec(),
        }
    }
}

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
    ) -> evoserve::Result<Vec<u8>> {
        match method {
            // file(&self, name: &str) -> Result<Vec<u8>>
            0 => {
                let (name,): (String,) = evoserve::abi::decode(input)?;
                match name.as_str() {
                    "config.json" => ok_reply(&self.config_json),
                    other => Err(evoserve::Error::new(format!("no {other}"))),
                }
            }
            // has(&self, name: &str) -> bool
            1 => ok_reply(&true),
            // tensor(&self, name: &str, axis: u32, split: Split) -> Result<u32>
            2 => {
                let (_name, _axis, _split): (String, u32, Split) = evoserve::abi::decode(input)?;
                // Weights are adopted READ-ONLY and match Toy's declared shape `[8]` Bf16!
                let handle = handles
                    .lend(
                        Objects::TENSOR_INTERFACE,
                        ObjectEntry::Payload(Box::new(Shaped::contiguous(
                            vec![8u64],
                            dtype_code(DType::Bf16),
                        ))),
                        Extent::whole(),
                        Access::Read,
                        Term::Mount,
                    )
                    .map_err(|fault| evoserve::Error::new(fault.to_string()))?;
                ok_reply(&handle)
            }
            // shape(&self, name: &str) -> Option<Vec<u64>>
            3 => ok_reply(&Some(vec![8u64])),
            // format(&self) -> String
            5 => ok_reply(&self.format),
            other => Err(evoserve::interface::unknown(self.interface(), other)),
        }
    }
}

struct TestTensor {
    launched: Arc<Mutex<Vec<String>>>,
}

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
        input: &[u8],
    ) -> evoserve::Result<Vec<u8>> {
        let get = |handles: &Handles<ObjectEntry>, h: Handle| -> evoserve::Result<Shaped> {
            handles
                .check(h, self.interface(), Access::Read)
                .ok()
                .and_then(ObjectEntry::downcast_ref::<Shaped>)
                .cloned()
                .ok_or_else(|| evoserve::Error::new("no tensor"))
        };
        match method {
            // shape
            0 => ok_reply(&get(handles, handle)?.shape),
            // dtype
            1 => ok_reply(&get(handles, handle)?.dtype),
            // reshape
            2 => {
                let (shape,): (Vec<u64>,) = evoserve::abi::decode(input)?;
                let old = get(handles, handle)?;
                let mut t = Shaped::contiguous(shape, old.dtype);
                t.offset = old.offset;
                t.bytes = old.bytes;
                let derived = handles
                    .info(handle)
                    .and_then(|info| {
                        handles.derive(
                            handle,
                            ObjectEntry::Payload(Box::new(t)),
                            info.extent,
                            info.access,
                        )
                    })
                    .map_err(|f| evoserve::Error::new(format!("{f:?}")))?;
                ok_reply(&derived)
            }
            // narrow(axis, start, len)
            3 => {
                let (axis, start, len): (u32, u64, u64) = evoserve::abi::decode(input)?;
                let mut t = get(handles, handle)?;
                let axis = axis as usize;
                t.offset = t
                    .offset
                    .saturating_add(start.saturating_mul(t.strides[axis]));
                t.shape[axis] = len;
                let derived = handles
                    .info(handle)
                    .and_then(|info| {
                        handles.derive(
                            handle,
                            ObjectEntry::Payload(Box::new(t)),
                            info.extent,
                            info.access,
                        )
                    })
                    .map_err(|f| evoserve::Error::new(format!("{f:?}")))?;
                ok_reply(&derived)
            }
            // release
            4 => {
                handles.release(handle);
                ok_reply(&())
            }
            // copy_from(src)
            5 => {
                let (src,): (u32,) = evoserve::abi::decode(input)?;
                let src_bytes = get(handles, src)?.bytes;
                let dst = handles
                    .check_mut(handle, self.interface(), Access::Write)
                    .ok()
                    .and_then(ObjectEntry::downcast_mut::<Shaped>)
                    .ok_or_else(|| evoserve::Error::new("no dst tensor"))?;
                dst.bytes = src_bytes;
                self.launched
                    .lock()
                    .expect("log")
                    .push("copy_from".to_owned());
                ok_reply(&())
            }
            // all_reduce
            6 => ok_reply(&()),
            // strides
            13 => ok_reply(&get(handles, handle)?.strides),
            // offset
            14 => ok_reply(&get(handles, handle)?.offset),
            // transpose(dim0, dim1)
            15 => {
                let (d0, d1): (u32, u32) = evoserve::abi::decode(input)?;
                let mut t = get(handles, handle)?;
                t.shape.swap(d0 as usize, d1 as usize);
                t.strides.swap(d0 as usize, d1 as usize);
                let derived = handles
                    .info(handle)
                    .and_then(|info| {
                        handles.derive(
                            handle,
                            ObjectEntry::Payload(Box::new(t)),
                            info.extent,
                            info.access,
                        )
                    })
                    .map_err(|f| evoserve::Error::new(format!("{f:?}")))?;
                ok_reply(&derived)
            }
            // permute
            16 => {
                let (order,): (Vec<u32>,) = evoserve::abi::decode(input)?;
                let old = get(handles, handle)?;
                let shape = order.iter().map(|&i| old.shape[i as usize]).collect();
                let strides = order.iter().map(|&i| old.strides[i as usize]).collect();
                let t = Shaped {
                    shape,
                    strides,
                    offset: old.offset,
                    dtype: old.dtype,
                    bytes: old.bytes,
                };
                let derived = handles
                    .info(handle)
                    .and_then(|info| {
                        handles.derive(
                            handle,
                            ObjectEntry::Payload(Box::new(t)),
                            info.extent,
                            info.access,
                        )
                    })
                    .map_err(|f| evoserve::Error::new(format!("{f:?}")))?;
                ok_reply(&derived)
            }
            // broadcast_as
            17 => {
                let (target,): (Vec<u64>,) = evoserve::abi::decode(input)?;
                let old = get(handles, handle)?;
                let mut strides = vec![0u64; target.len()];
                let pad = target.len().saturating_sub(old.shape.len());
                for (i, &dim) in old.shape.iter().enumerate() {
                    if dim == target[pad + i] {
                        strides[pad + i] = old.strides[i];
                    }
                }
                let t = Shaped {
                    shape: target,
                    strides,
                    offset: old.offset,
                    dtype: old.dtype,
                    bytes: old.bytes,
                };
                let derived = handles
                    .info(handle)
                    .and_then(|info| {
                        handles.derive(
                            handle,
                            ObjectEntry::Payload(Box::new(t)),
                            info.extent,
                            info.access,
                        )
                    })
                    .map_err(|f| evoserve::Error::new(format!("{f:?}")))?;
                ok_reply(&derived)
            }
            // view_as(dtype)
            18 => {
                let (new_dtype,): (u32,) = evoserve::abi::decode(input)?;
                let mut t = get(handles, handle)?;
                t.dtype = new_dtype;
                let derived = handles
                    .info(handle)
                    .and_then(|info| {
                        handles.derive(
                            handle,
                            ObjectEntry::Payload(Box::new(t)),
                            info.extent,
                            info.access,
                        )
                    })
                    .map_err(|f| evoserve::Error::new(format!("{f:?}")))?;
                ok_reply(&derived)
            }
            // read_bytes
            19 => ok_reply(&get(handles, handle)?.bytes),
            other => Err(evoserve::interface::unknown(self.interface(), other)),
        }
    }
}

/// A device of the test's packages, which states the properties of a data-center Blackwell GPU.
#[derive(Default)]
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
    ) -> evoserve::Result<Vec<u8>> {
        match method {
            // tensor_temporary / tensor_new
            0 | 1 => {
                let (shape, dtype): (Vec<u64>, u32) = evoserve::abi::decode(input)?;
                let handle = handles
                    .lend(
                        Objects::TENSOR_INTERFACE,
                        ObjectEntry::Payload(Box::new(Shaped::contiguous(shape, dtype))),
                        Extent::whole(),
                        Access::Write,
                        Term::Mount,
                    )
                    .map_err(|fault| evoserve::Error::new(fault.to_string()))?;
                ok_reply(&handle)
            }
            // tensor_host(shape, dtype, bytes)
            2 => {
                let (shape, dtype_val, bytes): (Vec<u64>, u32, Vec<u8>) =
                    evoserve::abi::decode(input)?;
                let mut t = Shaped::contiguous(shape, dtype_val);
                t.bytes = bytes;
                let handle = handles
                    .lend(
                        Objects::TENSOR_INTERFACE,
                        ObjectEntry::Payload(Box::new(t)),
                        Extent::whole(),
                        Access::Write,
                        Term::Mount,
                    )
                    .map_err(|fault| evoserve::Error::new(fault.to_string()))?;
                ok_reply(&handle)
            }
            // compile_module(source: &[u8]) -> Result<u32>
            3 => {
                let (bytes,): (Vec<u8>,) = evoserve::abi::decode(input)?;
                let (source, _constants): (EncodedSource, Vec<(String, EncodedConst)>) =
                    evoserve::abi::decode(&bytes)?;
                let label = match source {
                    EncodedSource::Triton { module, kernel, .. } => format!("{module}:{kernel}"),
                    EncodedSource::CuteDsl { module, .. } | EncodedSource::Cuda { module, .. } => {
                        module
                    }
                };
                let compiled = handles
                    .lend(
                        <dyn ModuleObject as Interface>::NAME,
                        ObjectEntry::Payload(Box::new(label)),
                        Extent::whole(),
                        Access::Read,
                        Term::Mount,
                    )
                    .map_err(|fault| evoserve::Error::new(fault.to_string()))?;
                ok_reply(&compiled)
            }
            // expert_order
            4 => ok_reply(&Vec::<u32>::new()),
            // wait
            5 => ok_reply(&()),
            // properties
            6 => ok_reply(&evoserve::compute::Properties {
                capability: (10, 0),
                multiprocessors: 148,
            }),
            // live_rows / expert_load / token_history
            7 | 8 | 11 => ok_reply(&0u32),
            // symmetric
            9 => ok_reply(&Option::<(Vec<u32>, u64, u64)>::None),
            // sampling
            10 => ok_reply(&Option::<Vec<u32>>::None),
            other => Err(evoserve::interface::unknown(self.interface(), other)),
        }
    }
}

struct TestModule {
    launched: Arc<Mutex<Vec<String>>>,
}

impl InterfaceBackend for TestModule {
    fn interface(&self) -> &'static str {
        <dyn ModuleObject as Interface>::NAME
    }

    fn access(&self, method: u32) -> Access {
        <dyn ModuleObject as Interface>::ACCESS[method as usize]
    }

    fn extra_borrows(
        &self,
        handle: Handle,
        method: u32,
        input: &[u8],
    ) -> Result<Vec<(&'static str, Vec<(Handle, Access)>)>, Fault> {
        module_extra_borrows(handle, method, input)
    }

    fn call(
        &mut self,
        handles: &mut Handles<ObjectEntry>,
        handle: Handle,
        method: u32,
        _input: &[u8],
    ) -> evoserve::Result<Vec<u8>> {
        match method {
            // launch(grid, arguments) -> Result<()>
            0 => {
                let label = handles
                    .check(handle, self.interface(), Access::Read)
                    .ok()
                    .and_then(ObjectEntry::downcast_ref::<String>)
                    .cloned()
                    .unwrap_or_else(|| "unknown".to_owned());
                self.launched.lock().expect("log").push(label);
                ok_reply(&())
            }
            other => Err(evoserve::interface::unknown(self.interface(), other)),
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

fn model_objects(launched: Arc<Mutex<Vec<String>>>) -> Objects {
    model_objects_with(launched, TestCheckpoint::default())
}

/// The objects of a model's store: the checkpoint, lent to the model for the call that opens it
/// ([`lend_checkpoint`]); tensors and modules; the device and the request records, which every
/// instance is lent when it starts.
fn model_objects_with(
    launched: Arc<Mutex<Vec<String>>>,
    checkpoint_backend: TestCheckpoint,
) -> Objects {
    let mut objects = Objects::new(
        std::sync::Arc::new(registry::Unread),
        std::sync::Arc::new(registry::Discard),
        std::sync::Arc::new(registry::Unreachable),
    );
    objects.register_backend(checkpoint_backend);
    objects.register_backend(TestTensor {
        launched: Arc::clone(&launched),
    });
    objects.register_backend_service(TestDevice, Access::Write);
    objects.register_backend(TestModule { launched });
    objects.register_service::<dyn RequestStoreObject>(Box::new(TestRequests), Access::Read);
    objects
}

/// Lends the toy model's instance the checkpoint for the call that opens it.
fn lend_checkpoint(registry: &mut Registry) -> Handle {
    registry
        .objects_for("Model", "ToyForCausalLM")
        .lend_payload(
            <dyn CheckpointObject as Interface>::NAME,
            (),
            Extent::whole(),
            Access::Read,
            Term::Call,
        )
        .expect("the model's table has room")
}

/// A failed call of a schedule through its stub: the registry's error, or the stub's refusal of
/// the reply.
#[derive(Debug)]
enum Failure {
    Registry(Error),
    Refused(
        #[expect(dead_code, reason = "the refusal is read in an assertion's message")]
        evoserve::Error,
    ),
}

impl From<evoserve::Error> for Failure {
    fn from(error: evoserve::Error) -> Self {
        Self::Refused(error)
    }
}

/// A call of a method of an instance's implementation: its index and encoded arguments, to the
/// encoded value returned.
type Invoke<'a> = dyn FnMut(u32, &[u8]) -> std::result::Result<Vec<u8>, Error> + 'a;

/// The step decision of `waiting` (waiting requests, by id) over one group of 1024 free positions,
/// lent through `invoke` to the schedule at `"schedule"` as the engine lends it: each batch's
/// work as (request, tokens).
fn pick(
    invoke: &mut Invoke<'_>,
    waiting: &[u64],
) -> std::result::Result<Vec<Vec<(u64, u32)>>, Failure> {
    let requests: Vec<Request> = waiting
        .iter()
        .map(|&id| Request::new(RequestId(id), None))
        .collect();
    let budget = StepBudget {
        tokens: 8192,
        requests: 256,
        buckets: Vec::new(),
    };
    let mut call = |method: u32, input: &[u8]| invoke(method, input).map_err(Failure::Registry);
    let mut schedule = Stub::<dyn evoserve::schedule::Schedule, Failure>::new(&mut call);
    let batches = Brand::new(|brand| {
        let groups = vec![Group::new(0, 1024, Vec::new())];
        let batches = schedule.pick(brand.lend(requests), brand.lend(groups), budget);
        batches
            .into_iter()
            .map(|batch| {
                batch
                    .work
                    .into_iter()
                    .map(|work| (waiting[brand.index(work.request)], work.tokens.get()))
                    .collect()
            })
            .collect()
    });
    match schedule.failure() {
        Some(failure) => Err(failure),
        None => Ok(batches),
    }
}

fn schedule_objects() -> Objects {
    let mut objects = Objects::new(
        std::sync::Arc::new(registry::Unread),
        std::sync::Arc::new(registry::Discard),
        std::sync::Arc::new(registry::Unreachable),
    );
    objects.register_service::<dyn QueueObject>(Box::new(TestQueue), Access::Read);
    objects.register_service::<dyn RequestStoreObject>(Box::new(TestRequests), Access::Read);
    objects
}

const BUDGET: Budget = Budget {
    fuel: 100_000_000,
    memory: 128 << 20,
    deadline_ms: 5_000,
};

const WHOLE: DeviceMesh = DeviceMesh::WHOLE;

fn open(registry: &mut Registry) -> u64 {
    let checkpoint = lend_checkpoint(registry);
    let model = registry
        .call("Model", "ToyForCausalLM", 0, &(checkpoint, WHOLE))
        .expect("the model opens");
    registry
        .objects_mut()
        .downgrade_owned(Objects::TENSOR_INTERFACE);
    model
}

fn forward(
    registry: &mut Registry,
    launched: &Arc<Mutex<Vec<String>>>,
    model: u64,
    function: &str,
) -> Result<Vec<String>, Error> {
    let f32 = dtype_code(DType::F32);
    // The eight inputs `Model::forward` takes (ids, parents, positions, offsets, logits, draws,
    // sampling, and each row's next prompt token) and the past are lent Read to the model's
    // instance; the present is lent Write.
    let mut lent = Vec::new();
    for _ in 0..9 {
        lent.push(
            registry
                .objects_for("Model", "ToyForCausalLM")
                .lend_payload(
                    Objects::TENSOR_INTERFACE,
                    Shaped::contiguous(vec![4u64, 8], f32),
                    Extent::whole(),
                    Access::Read,
                    Term::Call,
                )
                .expect("the instance's table has room"),
        );
    }
    let present = registry
        .objects_for("Model", "ToyForCausalLM")
        .lend_payload(
            Objects::TENSOR_INTERFACE,
            Shaped::contiguous(vec![4u64, 8], f32),
            Extent::whole(),
            Access::Write,
            Term::Call,
        )
        .expect("the instance's table has room");
    launched.lock().expect("the log").clear();

    type Output = (
        Option<u32>,
        Option<u32>,
        Option<(u32, u32)>,
        Option<u32>,
        Vec<(String, u32)>,
        Vec<(String, u32, u32)>,
    );
    let result: Result<Output, Error> = registry.call(
        "Model",
        "ToyForCausalLM",
        3,
        &(
            model,
            function,
            0u32,
            [
                lent[0], lent[1], lent[2], lent[3], lent[4], lent[5], lent[6], lent[7],
            ],
            vec![("kv".to_owned(), lent[8], present)],
            Vec::<evoserve::request::Request>::new(),
            // No media request's buffers.
            Vec::<(String, u32)>::new(),
        ),
    );
    registry.objects_mut().end_call();

    let (tokens, _, _, _, named, _) = result?;
    assert!(tokens.is_some(), "the forward chose tokens");
    assert_eq!(named.len(), 1);
    assert_eq!(named[0].0, "doubled");

    Ok(launched.lock().expect("the log").clone())
}

#[test]
fn main_registers_every_implementation_at_its_key() {
    let objects = model_objects(Arc::default());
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
    let objects = model_objects(Arc::default());
    let mut registry = Registry::with_builtins(
        registry::tree_builtins().expect("the built-in packages build"),
        Some(&module()),
        objects,
        BUDGET,
    )
    .expect("instantiates");
    let model = open(&mut registry);

    let contexts: Vec<(String, Context)> = registry
        .call("Model", "ToyForCausalLM", 1, &model)
        .expect("the model declares its state");
    assert_eq!(contexts.len(), 1);
    assert_eq!(contexts[0].0, "kv");
    assert!(contexts[0].1.appends());
    assert_eq!(contexts[0].1.bytes(), 8 * 4);

    let next: Option<Forward> = registry
        .call(
            "Model",
            "ToyForCausalLM",
            2,
            &(model, Request::new(RequestId(7), None)),
        )
        .expect("the model responds next");
    assert_eq!(next, Some(Forward::new("forward", 3)));
}

#[test]
fn an_operator_call_resolves_its_kernel_by_the_longest_prefix_without_host_operator_dispatch() {
    let launched = Arc::default();
    let objects = model_objects(Arc::clone(&launched));
    let mut registry = Registry::with_builtins(
        registry::tree_builtins().expect("the built-in packages build"),
        Some(&module()),
        objects,
        BUDGET,
    )
    .expect("instantiates");
    let model = open(&mut registry);

    // `Double` is defined strictly inside `registry-deployment` (zero lines in `backends/`),
    // and `Add`, `Cat`, `Sample`, and `Load` all execute via `evoserve-builtins` wasm kernels!
    assert_eq!(
        forward(&mut registry, &launched, model, "forward").expect("the forward runs"),
        [
            "scaled_add:_scaled_add_kernel",
            "scaled_add:_scaled_add_kernel",
            "scaled_add:_scaled_add_kernel",
            "argmax:_argmax_kernel",
        ]
    );
    assert_eq!(
        forward(&mut registry, &launched, model, "fast").expect("the forward runs"),
        [
            "copy_from",
            "copy_from",
            "scaled_add:_scaled_add_kernel",
            "argmax:_argmax_kernel",
        ]
    );
}

#[test]
fn a_kernel_computes_a_call_from_its_argument_list() {
    let launched = Arc::default();
    let objects = model_objects(Arc::clone(&launched));
    let mut registry = Registry::with_builtins(
        registry::tree_builtins().expect("the built-in packages build"),
        Some(&module()),
        objects,
        BUDGET,
    )
    .expect("instantiates");
    let f32 = dtype_code(DType::F32);

    for (key, expected) in [
        (
            "double",
            &[
                "scaled_add:_scaled_add_kernel",
                "scaled_add:_scaled_add_kernel",
            ][..],
        ),
        ("double/fast", &["copy_from", "copy_from"][..]),
    ] {
        launched.lock().expect("the log").clear();
        let x = registry
            .objects_for("Kernel", key)
            .lend_payload(
                Objects::TENSOR_INTERFACE,
                Shaped::contiguous(vec![4u64, 8], f32),
                Extent::whole(),
                Access::Read,
                Term::Call,
            )
            .expect("the instance's table has room");
        let out = registry
            .objects_for("Kernel", key)
            .lend_payload(
                Objects::TENSOR_INTERFACE,
                Shaped::contiguous(vec![4u64, 8], f32),
                Extent::whole(),
                Access::Write,
                Term::Call,
            )
            .expect("the instance's table has room");

        let made: Vec<u32> = registry
            .call(
                "Kernel",
                key,
                1,
                &vec![Argument::Read(x), Argument::Write(out)],
            )
            .expect("the kernel computes the call");
        registry.objects_mut().end_call();

        assert!(made.is_empty(), "{key} makes no tensor");
        assert_eq!(*launched.lock().expect("the log"), expected, "{key}");
    }
}

/// Each module instance has a handle table of its own. Lent to the deployment's model, a
/// forward's tensors compute it, the built-in packages' kernel its `double` calls included, over
/// the arguments passed to it; lent to the built-in packages' instance instead, under numbers
/// the model's table does not name, the same tensors are nothing the model reaches, and its
/// forward faults naming them.
#[test]
fn a_handle_lent_to_another_module_instance_names_nothing_for_this_one() {
    let launched = Arc::default();
    let objects = model_objects(Arc::clone(&launched));
    let mut registry = Registry::with_builtins(
        registry::tree_builtins().expect("the built-in packages build"),
        Some(&module()),
        objects,
        BUDGET,
    )
    .expect("instantiates");
    let model = open(&mut registry);

    let computed = forward(&mut registry, &launched, model, "forward")
        .expect("the tensors lent to the model's instance compute its forward");
    assert!(
        computed
            .iter()
            .any(|kernel| kernel == "scaled_add:_scaled_add_kernel"),
        "{computed:?}"
    );

    let f32 = dtype_code(DType::F32);
    let mut lend = |access| {
        registry
            .objects_for("Kernel", "scaled_add")
            .lend_payload(
                Objects::TENSOR_INTERFACE,
                Shaped::contiguous(vec![4u64, 8], f32),
                Extent::whole(),
                access,
                Term::Call,
            )
            .expect("the instance's table has room")
    };
    let reads: Vec<Handle> = (0..64).map(|_| lend(Access::Read)).collect();
    let writes: Vec<Handle> = (0..64).map(|_| lend(Access::Write)).collect();

    // A number means what the table of the instance that uses it names, so the same number may
    // name an object of the model's own; the case passes the model numbers its table does not
    // name, which past the model's own handles every number is.
    let model_table = registry.objects_for("Model", "ToyForCausalLM").handles();
    let unnamed = |handles: &[Handle]| -> Vec<Handle> {
        handles
            .iter()
            .copied()
            .filter(|handle| model_table.info(*handle).is_err())
            .collect()
    };
    let elsewhere = unnamed(&reads);
    let present = unnamed(&writes)[0];
    assert!(elsewhere.len() >= 9, "{elsewhere:?}");
    type Output = (
        Option<u32>,
        Option<u32>,
        Option<(u32, u32)>,
        Option<u32>,
        Vec<(String, u32)>,
        Vec<(String, u32, u32)>,
    );
    let refused: Result<Output, Error> = registry.call(
        "Model",
        "ToyForCausalLM",
        3,
        &(
            model,
            "forward",
            0u32,
            [
                elsewhere[0],
                elsewhere[1],
                elsewhere[2],
                elsewhere[3],
                elsewhere[4],
                elsewhere[5],
                elsewhere[6],
                elsewhere[7],
            ],
            vec![("kv".to_owned(), elsewhere[8], present)],
            Vec::<evoserve::request::Request>::new(),
            // No media request's buffers.
            Vec::<(String, u32)>::new(),
        ),
    );
    registry.objects_mut().end_call();
    match refused {
        Err(Error::Fault(Fault::NoHandle(handle) | Fault::Stale(handle))) => {
            assert!(elsewhere.contains(&handle) || handle == present, "{handle}");
        }
        other => panic!("expected Fault::NoHandle or Fault::Stale, got {other:?}"),
    }
}

#[test]
fn writing_a_weight_or_past_produces_fault_read_only() {
    for fn_name in ["write_weight", "write_past"] {
        let launched = Arc::default();
        let objects = model_objects(Arc::clone(&launched));
        let mut registry = Registry::with_builtins(
            registry::tree_builtins().expect("the built-in packages build"),
            Some(&module()),
            objects,
            BUDGET,
        )
        .expect("instantiates");
        let model = open(&mut registry);

        let err = forward(&mut registry, &launched, model, fn_name)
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
    let objects = model_objects(Arc::clone(&launched));
    let mut registry = Registry::with_builtins(
        registry::tree_builtins().expect("the built-in packages build"),
        Some(&module()),
        objects,
        BUDGET,
    )
    .expect("instantiates");
    let model = open(&mut registry);

    let err = forward(&mut registry, &launched, model, "register_late")
        .expect_err("late register must fault");
    assert!(
        matches!(err, Error::Fault(Fault::Sealed { .. })),
        "expected Fault::Sealed, got {err:?}"
    );
}

#[test]
fn launch_inside_schedule_pick_faults_with_wrong_interface_or_no_handle() {
    let mut registry = Registry::with_builtins(
        registry::tree_builtins().expect("the built-in packages build"),
        Some(&module()),
        schedule_objects(),
        BUDGET,
    )
    .expect("registers");
    let err = pick(
        &mut |method, input| registry.invoke("Schedule", "schedule", method, input),
        &[999],
    )
    .expect_err("launch inside Schedule::pick must fault");
    assert!(
        matches!(
            err,
            Failure::Registry(Error::Fault(
                Fault::WrongInterface { .. } | Fault::NoHandle(_)
            ))
        ),
        "expected handle fault, got {err:?}"
    );

    // Unregistering the faulted deployment schedule immediately falls back to built-in `arrival`,
    // and serving continues cleanly with zero failed requests!
    assert!(registry.unregister("Schedule", "schedule"));
    let batches = pick(
        &mut |method, input| registry.invoke("Schedule", "schedule", method, input),
        &[1],
    )
    .expect("built-in arrival takes over seamlessly");
    assert_eq!(batches[0], [(1, 3)]);
}

#[test]
fn a_trap_ends_the_instance_with_the_packages_panic() {
    let launched = Arc::default();
    let objects = model_objects(Arc::clone(&launched));
    let mut registry = Registry::with_builtins(
        registry::tree_builtins().expect("the built-in packages build"),
        Some(&module()),
        objects,
        BUDGET,
    )
    .expect("instantiates");
    let model = open(&mut registry);

    let error = forward(&mut registry, &launched, model, "trap").expect_err("the forward traps");
    let Error::Ended(reason) = &error else {
        panic!("a trap ends the instance: {error}");
    };
    assert!(reason.contains("traps on purpose"), "{reason}");
    let checkpoint = lend_checkpoint(&mut registry);
    assert!(matches!(
        registry.call::<_, u64>("Model", "ToyForCausalLM", 0, &(checkpoint, WHOLE)),
        Err(Error::Ended(_))
    ));
}

#[test]
fn a_call_past_its_fuel_faults_with_out_of_fuel() {
    let launched = Arc::default();
    let objects = model_objects(Arc::clone(&launched));
    let mut registry = Registry::with_builtins(
        registry::tree_builtins().expect("the built-in packages build"),
        Some(&module()),
        objects,
        BUDGET,
    )
    .expect("instantiates");
    let model = open(&mut registry);

    let error = forward(&mut registry, &launched, model, "spin").expect_err("spins past fuel");
    assert_eq!(error, Error::Fault(Fault::OutOfFuel));
}

#[test]
fn infinite_loop_traps_within_epoch_deadline_and_wasi_import_is_rejected() {
    // 1. WASI import rejection
    let wasi_wat = format!(
        r#"
        (module
            (@custom "evoserve_abi" "{}")
            (import "wasi_snapshot_preview1" "fd_write" (func (param i32 i32 i32 i32) (result i32)))
        )
    "#,
        evoserve::abi::IDENTITY
    );
    let wasi_bytes = wat::parse_str(&wasi_wat).expect("valid wat");
    let load_err = Module::new(&wasi_bytes).expect_err("WASI import must be rejected");
    assert!(
        matches!(load_err, Error::Load(ref msg) if msg.contains("wasi_snapshot_preview1")),
        "expected WASI load rejection, got {load_err:?}"
    );

    // 2. Wall-clock epoch deadline triggers even when fuel is huge
    let launched = Arc::default();
    let objects = model_objects(Arc::clone(&launched));
    let epoch_budget = Budget {
        fuel: u64::MAX / 2,
        memory: 128 << 20,
        deadline_ms: 80,
    };
    let mut registry = Registry::with_builtins(
        registry::tree_builtins().expect("the built-in packages build"),
        Some(&module()),
        objects,
        epoch_budget,
    )
    .expect("instantiates");
    let model = open(&mut registry);
    let started = std::time::Instant::now();
    let error = forward(&mut registry, &launched, model, "spin").expect_err("epoch timeout");
    let elapsed = started.elapsed();
    assert_eq!(error, Error::Fault(Fault::EpochTimeout));
    assert!(
        elapsed < std::time::Duration::from_secs(2),
        "epoch timeout took too long: {elapsed:?}"
    );
}

/// A media service each of whose calls holds the host for `hold`, as a decode an instance asked
/// for does; every call but `probe` is refused.
struct HeldMedia {
    hold: std::time::Duration,
}

impl HeldMedia {
    fn refused<T>(&self) -> evoserve::Result<T> {
        std::thread::sleep(self.hold);
        Err(evoserve::Error::new("the test's media serves probes only"))
    }
}

impl MediaObject for HeldMedia {
    fn decode_image(&self, _: &[u8]) -> evoserve::Result<(u32, u32, Vec<u8>)> {
        self.refused()
    }

    fn probe(&self, _: &str, _: &[u8]) -> evoserve::Result<Vec<u8>> {
        std::thread::sleep(self.hold);
        Ok(Vec::new())
    }

    fn resize_image(
        &self,
        _: &[u8],
        _: (u32, u32),
        _: (u32, u32),
        _: (u32, u32, u32, u32),
    ) -> evoserve::Result<Vec<u8>> {
        self.refused()
    }

    fn decode_video(
        &self,
        _: &[u8],
        _: u32,
        _: u32,
        _: u32,
        _: u32,
        _: u32,
    ) -> evoserve::Result<Vec<u8>> {
        self.refused()
    }

    fn decode_audio(
        &self,
        _: &[u8],
        _: u32,
        _: u32,
        _: u64,
        _: u64,
        _: u64,
    ) -> evoserve::Result<Vec<u8>> {
        self.refused()
    }

    fn encode_video(&self, _: &[u8], _: u32, _: u32, _: u32, _: u32) -> evoserve::Result<Vec<u8>> {
        self.refused()
    }

    fn encode_audio(&self, _: &[u8], _: u32) -> evoserve::Result<Vec<u8>> {
        self.refused()
    }

    fn mux_mp4(&self, _: &[Vec<u8>], _: &[u8], _: u32, _: u32) -> evoserve::Result<Vec<u8>> {
        self.refused()
    }
}

/// What the epoch deadline interrupts: an instance's own code, never a native call in progress,
/// which runs to its end however long it takes. The time of an ordinary service's call is not
/// counted against the deadline. A charged service's is: a call of it that outlasts the deadline
/// ends the instance's call with `EpochTimeout` when it returns, and an instance calling it
/// without end is ended once its calls spent the deadline, however little fuel they use.
#[test]
fn a_charged_service_spends_the_deadline_of_the_call_that_uses_it() {
    use std::time::{Duration, Instant};

    let budget = Budget {
        fuel: u64::MAX / 2,
        memory: 128 << 20,
        deadline_ms: 100,
    };
    let run = |charged: bool, hold: Duration, function: &str| {
        let launched = Arc::default();
        let mut objects = model_objects(Arc::clone(&launched));
        let media = Box::new(HeldMedia { hold });
        if charged {
            objects.register_charged_service::<dyn MediaObject>(media, Access::Read);
        } else {
            objects.register_service::<dyn MediaObject>(media, Access::Read);
        }
        let mut registry = Registry::with_builtins(
            registry::tree_builtins().expect("the built-in packages build"),
            Some(&module()),
            objects,
            budget,
        )
        .expect("instantiates");
        let model = open(&mut registry);
        let started = Instant::now();
        let outcome = forward(&mut registry, &launched, model, function);
        (outcome, started.elapsed())
    };
    let held = Duration::from_millis(300);

    // An ordinary service's call three times the deadline long is not counted: the forward ends.
    let (outcome, elapsed) = run(false, held, "media_once");
    assert!(outcome.is_ok(), "{outcome:?}");
    assert!(elapsed >= held, "{elapsed:?}");

    // The same call of a charged service runs to its end, uninterrupted, and spends the deadline.
    let (outcome, elapsed) = run(true, held, "media_once");
    assert_eq!(outcome, Err(Error::Fault(Fault::EpochTimeout)));
    assert!(
        elapsed >= held,
        "the native call ran to its end: {elapsed:?}"
    );

    // Short charged calls without end are ended once together they spent the deadline.
    let (outcome, elapsed) = run(true, Duration::from_millis(20), "media_spin");
    assert_eq!(outcome, Err(Error::Fault(Fault::EpochTimeout)));
    assert!(elapsed < Duration::from_secs(2), "{elapsed:?}");
}

#[test]
fn deployment_covers_evoserve_builtins_and_unregister_restores_arrival() {
    // Builtins alone serve `arrival` (reads pending = 3 from RequestStore).
    let mut builtins_only = Registry::with_builtins(
        registry::tree_builtins().expect("the built-in packages build"),
        None,
        schedule_objects(),
        BUDGET,
    )
    .expect("builtins");
    let batches = pick(
        &mut |method, input| builtins_only.invoke("Schedule", "schedule", method, input),
        &[1, 2],
    )
    .expect("built-in arrival picks");
    assert_eq!(batches[0], [(1, 3), (2, 3)]);

    // Deployment covers `arrival` with `Fifo` (1 token each).
    let mut combined = Registry::with_builtins(
        registry::tree_builtins().expect("the built-in packages build"),
        Some(&module()),
        schedule_objects(),
        BUDGET,
    )
    .expect("combined");
    let batches = pick(
        &mut |method, input| combined.invoke("Schedule", "schedule", method, input),
        &[1, 2],
    )
    .expect("deployment schedule picks");
    assert_eq!(batches[0], [(1, 1), (2, 1)]);

    // `unregister` pops deployment's `Fifo`, falling back to `evoserve-builtins` `arrival`!
    assert!(combined.unregister("Schedule", "schedule"));
    let batches = pick(
        &mut |method, input| combined.invoke("Schedule", "schedule", method, input),
        &[1, 2],
    )
    .expect("restored arrival picks");
    assert_eq!(batches[0], [(1, 3), (2, 3)]);
}

#[test]
fn dual_registrations_tier_load_sample_accept_builtins_vs_mock() {
    let launched = Arc::default();
    let objects = model_objects(Arc::clone(&launched));
    let mut registry = Registry::with_builtins(
        registry::tree_builtins().expect("the built-in packages build"),
        Some(&mock_module()),
        objects,
        BUDGET,
    )
    .expect("mock+builtins");

    // 1. Tier dual registration: built-in `host` vs `mock`
    let key = Key([0xAB; 32]);
    let holds_host_before: bool = registry
        .call("Tier", "host", 0, &key)
        .expect("Tier::host holds");
    assert!(!holds_host_before);

    let block_in = registry
        .objects_for("Tier", "host")
        .lend_payload(
            Objects::TENSOR_INTERFACE,
            Shaped {
                shape: vec![4],
                strides: vec![1],
                offset: 0,
                dtype: dtype_code(DType::U8),
                bytes: vec![1, 2, 3, 4],
            },
            Extent::whole(),
            Access::Read,
            Term::Call,
        )
        .expect("the instance's table has room");
    let (): () = registry
        .call("Tier", "host", 2, &(key, block_in))
        .expect("Tier::host put");
    let holds_host_after: bool = registry
        .call("Tier", "host", 0, &key)
        .expect("Tier::host holds after put");
    assert!(holds_host_after);

    let block_out = registry
        .objects_for("Tier", "host")
        .lend_payload(
            Objects::TENSOR_INTERFACE,
            Shaped::contiguous(vec![4], dtype_code(DType::U8)),
            Extent::whole(),
            Access::Write,
            Term::Call,
        )
        .expect("the instance's table has room");
    let (): () = registry
        .call("Tier", "host", 1, &(key, block_out))
        .expect("Tier::host get");
    registry.objects_mut().end_call();

    // `Tier: mock` always holds every key and fills the target block via its fill kernel.
    let holds_mock: bool = registry
        .call("Tier", "mock", 0, &Key([0xCD; 32]))
        .expect("Tier::mock holds");
    assert!(holds_mock);
    launched.lock().expect("log").clear();
    let mock_block = registry
        .objects_for("Tier", "mock")
        .lend_payload(
            Objects::TENSOR_INTERFACE,
            Shaped::contiguous(vec![4], dtype_code(DType::F32)),
            Extent::whole(),
            Access::Write,
            Term::Call,
        )
        .expect("the instance's table has room");
    let (): () = registry
        .call("Tier", "mock", 1, &(Key([0xCD; 32]), mock_block))
        .expect("Tier::mock get");
    let (): () = registry
        .call("Tier", "mock", 2, &(Key([0xCD; 32]), mock_block))
        .expect("Tier::mock put");
    registry.objects_mut().end_call();
    assert_eq!(*launched.lock().expect("log"), ["fill:fill"]);

    // 2. Sample dual registration: `mock` overrides built-in `sample` -> constant kernel;
    //    unregistering falls back to built-in `argmax`.
    launched.lock().expect("log").clear();
    // The base lends a call's tensors to the module instance whose kernel serves it.
    let sample_arguments = |registry: &mut Registry| {
        let objects = registry.objects_for("Kernel", "sample");
        let logits = objects
            .lend_payload(
                Objects::TENSOR_INTERFACE,
                Shaped::contiguous(vec![2, 16], dtype_code(DType::F32)),
                Extent::whole(),
                Access::Read,
                Term::Call,
            )
            .expect("the instance's table has room");
        let params = objects
            .lend_payload(
                Objects::TENSOR_INTERFACE,
                Shaped::contiguous(vec![2, 8], dtype_code(DType::F32)),
                Extent::whole(),
                Access::Read,
                Term::Call,
            )
            .expect("the instance's table has room");
        let tokens_out = objects
            .lend_payload(
                Objects::TENSOR_INTERFACE,
                Shaped::contiguous(vec![2], dtype_code(DType::U32)),
                Extent::whole(),
                Access::Write,
                Term::Call,
            )
            .expect("the instance's table has room");
        vec![
            Argument::Read(logits),
            Argument::Read(params),
            Argument::Write(tokens_out),
        ]
    };
    let arguments = sample_arguments(&mut registry);
    let made: Vec<u32> = registry
        .call("Kernel", "sample", 1, &arguments)
        .expect("mock sample runs");
    assert!(made.is_empty());
    assert_eq!(*launched.lock().expect("log"), ["constant:constant"]);
    registry.objects_mut().end_call();

    // The key resolves to the built-in kernel now: the deployment's instance was lent the
    // tensors of the call before, for that call, and the built-in packages' instance reaches
    // nothing by their numbers.
    assert!(registry.unregister("Kernel", "sample"));
    launched.lock().expect("log").clear();
    let refused = registry.call::<_, Vec<u32>>("Kernel", "sample", 1, &arguments);
    assert!(
        matches!(
            refused,
            Err(Error::Fault(Fault::NoHandle(_) | Fault::Stale(_)))
        ),
        "{refused:?}"
    );
    registry.objects_mut().end_call();
    let arguments = sample_arguments(&mut registry);
    let made: Vec<u32> = registry
        .call("Kernel", "sample", 1, &arguments)
        .expect("builtin sample runs after unregister");
    registry.objects_mut().end_call();
    assert!(made.is_empty());
    assert_eq!(*launched.lock().expect("log"), ["argmax:_argmax_kernel"]);

    // 3. Accept dual registration: `mock` overrides built-in `accept` -> prefix kernel;
    //    unregistering falls back to built-in `accept`.
    launched.lock().expect("log").clear();
    // A step of two rows of four tokens each: `evoserve::progress::Accept`'s arguments, lent to
    // the module instance whose kernel serves the call.
    let accept_arguments = |registry: &mut Registry| {
        let objects = registry.objects_for("Kernel", "accept");
        let mut lend = |shape: Vec<u64>, dtype: DType, access: Access| {
            objects
                .lend_payload(
                    Objects::TENSOR_INTERFACE,
                    Shaped::contiguous(shape, dtype_code(dtype)),
                    Extent::whole(),
                    access,
                    Term::Call,
                )
                .expect("the instance's table has room")
        };
        vec![
            Argument::Read(lend(vec![8], DType::U32, Access::Read)),
            Argument::Read(lend(vec![8], DType::U32, Access::Read)),
            Argument::Read(lend(vec![8], DType::I32, Access::Read)),
            Argument::Read(lend(vec![3], DType::U32, Access::Read)),
            Argument::Read(lend(vec![3], DType::F32, Access::Read)),
            Argument::Read(lend(vec![2, 8], DType::F32, Access::Read)),
            Argument::Write(lend(vec![8], DType::U32, Access::Write)),
            Argument::Write(lend(vec![8], DType::U32, Access::Write)),
        ]
    };
    let accept_args = accept_arguments(&mut registry);
    let made: Vec<u32> = registry
        .call("Kernel", "accept", 1, &accept_args)
        .expect("mock accept runs");
    assert!(made.is_empty());
    assert_eq!(*launched.lock().expect("log"), ["prefix:prefix"]);

    registry.objects_mut().end_call();
    assert!(registry.unregister("Kernel", "accept"));
    launched.lock().expect("log").clear();
    let accept_args = accept_arguments(&mut registry);
    let made: Vec<u32> = registry
        .call("Kernel", "accept", 1, &accept_args)
        .expect("builtin accept runs after unregister");
    registry.objects_mut().end_call();
    assert!(made.is_empty());
    assert_eq!(*launched.lock().expect("log"), ["accept:accept"]);

    // 4. Load dual registration: `load/dummy` (mock) vs `load/safetensors` (builtins)
    assert!(
        registry
            .table()
            .resolve("Kernel", "load/dummy/bf16")
            .is_some()
    );
    assert!(
        registry
            .table()
            .resolve("Kernel", "load/safetensors/bf16")
            .is_some()
    );
}

#[test]
fn every_call_through_the_core_closes_a_span() {
    let launched = Arc::default();
    let objects = model_objects(Arc::clone(&launched));
    let mut registry = Registry::with_builtins(
        registry::tree_builtins().expect("the built-in packages build"),
        Some(&module()),
        objects,
        BUDGET,
    )
    .expect("instantiates");
    let spans: Arc<Mutex<Vec<Span>>> = Arc::default();
    let observed = Arc::clone(&spans);
    registry.observe(move |span| observed.lock().expect("spans").push(span.clone()));

    let model = open(&mut registry);
    forward(&mut registry, &launched, model, "fast").expect("the forward runs");

    let spans = spans.lock().expect("spans");
    let named: Vec<(&str, &str, bool)> = spans
        .iter()
        .map(|span| (span.interface.as_str(), span.key.as_str(), span.module))
        .collect();
    assert_eq!(
        named,
        [
            ("Kernel", "load/safetensors", false),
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
    function: Arc<Mutex<Option<evoserve::probe::Function>>>,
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
                .and_then(|f| evoserve::abi::encode(f).ok())
                .unwrap_or_default(),
            5 => self
                .queue
                .lock()
                .expect("queue")
                .as_ref()
                .and_then(|q| evoserve::abi::encode(q).ok())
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
            evoserve::abi::decode(message).expect("metric message");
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
    let mut objects = Objects::new(
        std::sync::Arc::new(registry::Unread),
        std::sync::Arc::new(registry::Discard),
        std::sync::Arc::new(registry::Unreachable),
    );
    objects.register_service::<dyn SpanStoreObject>(Box::new(state.clone()), Access::Read);
    objects.register_service::<dyn StatsObject>(Box::new(state.clone()), Access::Write);
    let mut registry = Registry::new(None, Some(&module), objects, BUDGET).expect("registers");

    let mut known: Vec<evoserve::probe::Function> =
        registry::interface_functions::<dyn evoserve::schedule::Schedule>().collect();
    known.push(evoserve::probe::Function::new(WAITING_FIRST, false));
    known.push(registry::kernel_function("double"));
    let mut probes = registry::Probes::attach(&mut registry, &known);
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
        Some(evoserve::probe::Function::new("Schedule::pick", false));
    *state.queue.lock().expect("q") = Some(make_queue());
    let span = evoserve::probe::Span::new(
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
    let batches = pick(
        &mut |method, input| instance.invoke("Schedule", "schedule", method, input),
        &[1, 2],
    )
    .expect("probed schedule picks");
    assert_eq!(batches[0].len(), 2);
    assert_eq!(*points.lock().expect("points"), [(0, false), (0, true)]);
}

/// A probe that traps stating what it attaches to attaches to nothing, and the other probes
/// attach as they answer: beside a deployment whose probe faults, the built-in request probes
/// still observe `Handler::respond`.
#[test]
fn a_probe_that_faults_attaching_leaves_the_others_attached() {
    let builtins = registry::tree_builtins().expect("the built-in packages build");
    let mut functions: Vec<evoserve::probe::Function> =
        registry::interface_functions::<dyn evoserve::handler::Handler>().collect();
    functions.push(evoserve::probe::Function::new(
        "registry_deployment::faults",
        false,
    ));

    let runtime = registry::Runtime::new(
        builtins,
        Some(&module()),
        &functions,
        std::sync::Arc::new(registry::Unread),
        std::sync::Arc::new(registry::Unreachable),
        Budget::MODEL,
    )
    .expect("the modules load");

    let probes = runtime.probes();
    assert!(probes.attached("Handler::respond"));
    assert!(!probes.attached("registry_deployment::faults"));
    assert!(
        !probes.probes().contains(&"faulty"),
        "{:?}",
        probes.probes()
    );
}

/// A kernel of the built-in packages called from another instance takes its arguments as its
/// operator lists them: `all_reduce` the tensor it reduces in place as written, and
/// `all_reduce_add_rms_norm` the partial sum it consumes as clobbered, beside the residual and
/// the output it writes.
#[test]
fn the_built_in_reductions_take_their_arguments_as_their_operators_list_them() {
    let launched = Arc::default();
    let objects = model_objects(Arc::clone(&launched));
    let mut registry = Registry::with_builtins(
        registry::tree_builtins().expect("the built-in packages build"),
        Some(&module()),
        objects,
        BUDGET,
    )
    .expect("instantiates");
    let lend = |registry: &mut Registry, key: &str, access| {
        registry
            .objects_for("Kernel", key)
            .lend_payload(
                Objects::TENSOR_INTERFACE,
                Shaped::contiguous(vec![4u64, 8], dtype_code(DType::Bf16)),
                Extent::whole(),
                access,
                Term::Call,
            )
            .expect("the instance's table has room")
    };

    let fused = "all_reduce_add_rms_norm";
    let (x, residual) = (
        lend(&mut registry, fused, Access::Write),
        lend(&mut registry, fused, Access::Write),
    );
    let (weight, out) = (
        lend(&mut registry, fused, Access::Read),
        lend(&mut registry, fused, Access::Write),
    );
    let made: Vec<u32> = registry
        .call(
            "Kernel",
            fused,
            1,
            &vec![
                Argument::Integer(1),
                Argument::Clobber(x),
                Argument::Write(residual),
                Argument::Read(weight),
                Argument::Float(1e-6),
                Argument::Integer(0),
                Argument::Write(out),
            ],
        )
        .expect("the fused norm takes its consumed input clobbered");
    assert!(made.is_empty());
    registry.objects_mut().end_call();

    let reduced = lend(&mut registry, "all_reduce", Access::Write);
    let made: Vec<u32> = registry
        .call(
            "Kernel",
            "all_reduce",
            1,
            &vec![Argument::Integer(1), Argument::Write(reduced)],
        )
        .expect("the reduction takes its tensor written");
    assert!(made.is_empty());
}
