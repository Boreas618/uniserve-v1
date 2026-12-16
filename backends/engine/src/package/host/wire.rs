//! Single flat WASM wire-protocol [`HostObject`] dispatcher for both [`Runtime`] (`cuda`) and
//! [`Meta`] (`meta`), plus independent [`RequestStore`] (`Scheduler`) and [`ProbeStack`] domains.

use std::sync::{Arc, Mutex};

use hlse::checkpoint::Layout;
use hlse::interface::Interface;
use hlse::mesh::Split;
use hlse::objects::{Checkpoint, Device, Module, Runner, Scheduler, Tensor};
use ops::family::ExpertShape;
use registry::{
    Access, Argument, Extent, Fault, Handle, Handles, HostObject, Lifetime, ObjectEntry, Objects,
    Tracer, check_operator_arguments, decode_borrowed, module_extra_borrows, ok_reply, reply,
    tensor_extra_borrows,
};
use service::lock;

use super::super::compute::{Issue, Reach};
use super::compare::SanitizerCompare;
use super::cuda::axis_of;
use super::derived::ViewOp;
use super::meta::{Meta, meta_ref};
use super::{Record, Runtime, block_mesh, code, dtype, record_field};

const CHECKPOINT: &str = <dyn Checkpoint as Interface>::NAME;
const TENSOR: &str = <dyn Tensor as Interface>::NAME;
const DEVICE: &str = <dyn Device as Interface>::NAME;
const MODULE: &str = <dyn Module as Interface>::NAME;
const RUNNER: &str = <dyn Runner as Interface>::NAME;

/// Independent lock domain serving `hlse::objects::Scheduler` request-record queries.
#[derive(Clone, Default)]
pub(crate) struct RequestStore(Arc<Mutex<Vec<Record>>>);

impl RequestStore {
    pub(crate) fn new() -> Self {
        Self::default()
    }

    pub(crate) fn begin(&self, records: Vec<Record>) -> Vec<hlse::request::Request> {
        let count = records.len();
        *lock(&self.0) = records;
        (0..count)
            .map(|index| hlse::request::Request::new(hlse::request::RequestId(index as u64), None))
            .collect()
    }

    pub(crate) fn begin_one(&self, record: Record) -> [hlse::request::Request; 1] {
        *lock(&self.0) = vec![record];
        [hlse::request::Request::new(
            hlse::request::RequestId(0),
            None,
        )]
    }

    pub(crate) fn clear(&self) {
        lock(&self.0).clear();
    }
}

impl Scheduler for RequestStore {
    fn request_field(&self, request: u64, field: u32) -> u64 {
        let records = lock(&self.0);
        record_field(records.get(request as usize), field)
    }

    fn request_extra(&self, request: u64, name: &str) -> Option<String> {
        let records = lock(&self.0);
        records.get(request as usize)?.extra.get(name).cloned()
    }

    fn request_media(&self, request: u64) -> Option<hlse::request::Media> {
        let records = lock(&self.0);
        records.get(request as usize)?.media.as_deref().cloned()
    }
}

/// Independent lock domain for NVTX / profiler function probe bracketing.
pub(crate) struct ProbeStack {
    bracketed: Vec<String>,
    entered: Vec<(u32, ::ops::profiler::Range)>,
}

impl ProbeStack {
    pub(crate) fn new(bracketed: Vec<String>) -> Self {
        Self {
            bracketed,
            entered: Vec::new(),
        }
    }

    pub(crate) fn bracket(&mut self, function: u32, exit: bool) {
        if !exit {
            let Some(name) = self.bracketed.get(function as usize) else {
                return;
            };
            match ::ops::profiler::enter(name) {
                Ok(Some(entered)) => self.entered.push((function, entered)),
                Ok(None) => {}
                Err(error) => tracing::warn!(function = %name, %error, "a probe point failed"),
            }
            return;
        }
        let Some(position) = self
            .entered
            .iter()
            .rposition(|(entered, _)| *entered == function)
        else {
            return;
        };
        let (_, entered) = self.entered.remove(position);
        if let Err(error) = entered.exit() {
            tracing::warn!(%error, "a probe point failed");
        }
    }

    pub(crate) fn clear(&mut self) {
        self.entered.clear();
    }

    #[cfg(test)]
    pub(crate) fn is_empty(&self) -> bool {
        self.entered.is_empty()
    }
}

#[derive(Clone)]
enum Target {
    Runtime(Arc<Mutex<Runtime>>),
    Meta(Arc<Mutex<Meta>>),
}

/// Single flat [`HostObject`] implementation serving all five WASM interfaces (`Checkpoint`,
/// `Tensor`, `Device`, `Module`, `Runner`) directly against [`Runtime`] or [`Meta`].
struct ObjectWire {
    interface: &'static str,
    target: Target,
}

fn register_target(
    target: Target,
    requests: RequestStore,
    store: &Arc<crate::stats::Store>,
    egress: Arc<dyn registry::Egress>,
) -> Objects {
    let mut objects = store.objects(egress);
    for interface in [CHECKPOINT, TENSOR, MODULE, RUNNER] {
        objects.register_backend(ObjectWire {
            interface,
            target: target.clone(),
        });
    }
    objects.register_backend_service(
        ObjectWire {
            interface: DEVICE,
            target,
        },
        Access::Write,
    );
    objects.register_service::<dyn Scheduler>(Box::new(requests), Access::Read);
    objects
}

pub(crate) fn runtime_objects(
    runtime: Runtime,
    store: &Arc<crate::stats::Store>,
    egress: Arc<dyn registry::Egress>,
) -> (Objects, Arc<Mutex<Runtime>>) {
    let requests = runtime.requests_store();
    let compare = runtime.compare();
    let probe = runtime.probe_stack();
    let runtime = Arc::new(Mutex::new(runtime));
    let mut objects = register_target(
        Target::Runtime(Arc::clone(&runtime)),
        requests,
        store,
        egress,
    );
    objects.set_tracer(CallTracer);
    objects.set_sanitizer_compare(SanitizerCompare {
        runtime: Arc::clone(&runtime),
        compare,
    });
    if let Some(probe) = probe {
        objects.set_probe(move |function, exit| {
            lock(&probe).bracket(function, exit);
        });
    }
    (objects, runtime)
}

pub(crate) fn meta_objects(
    meta: Meta,
    store: &Arc<crate::stats::Store>,
    egress: Arc<dyn registry::Egress>,
) -> (Objects, Arc<Mutex<Meta>>) {
    let requests = meta.requests_store();
    let meta = Arc::new(Mutex::new(meta));
    let objects = register_target(Target::Meta(Arc::clone(&meta)), requests, store, egress);
    (objects, meta)
}

fn interface_access<I: Interface + ?Sized>(method: u32, default: Access) -> Access {
    I::ACCESS.get(method as usize).copied().unwrap_or(default)
}

impl HostObject for ObjectWire {
    fn interface(&self) -> &'static str {
        self.interface
    }

    fn access(&self, method: u32) -> Access {
        match self.interface {
            CHECKPOINT => interface_access::<dyn Checkpoint>(method, Access::Read),
            TENSOR => interface_access::<dyn Tensor>(method, Access::Write),
            DEVICE => interface_access::<dyn Device>(method, Access::Write),
            MODULE => interface_access::<dyn Module>(method, Access::Read),
            RUNNER => interface_access::<dyn Runner>(method, Access::Read),
            _ => Access::Read,
        }
    }

    fn extra_borrows(
        &self,
        handle: Handle,
        method: u32,
        input: &[u8],
    ) -> std::result::Result<Vec<(&'static str, Vec<(Handle, Access)>)>, Fault> {
        match self.interface {
            TENSOR => tensor_extra_borrows(handle, method, input),
            MODULE => module_extra_borrows(handle, method, input),
            _ => Ok(Vec::new()),
        }
    }

    fn dispatch(
        &mut self,
        handles: &mut Handles<ObjectEntry>,
        handle: Handle,
        method: u32,
        input: &[u8],
    ) -> std::result::Result<hlse::Result<Vec<u8>>, Fault> {
        match self.interface {
            TENSOR => self.dispatch_tensor(handles, handle, method, input),
            MODULE => self.dispatch_module(handles, handle, method, input),
            _ => Ok(self.call(handles, handle, method, input)),
        }
    }

    fn call(
        &mut self,
        handles: &mut Handles<ObjectEntry>,
        handle: Handle,
        method: u32,
        input: &[u8],
    ) -> hlse::Result<Vec<u8>> {
        match self.interface {
            CHECKPOINT => self.call_checkpoint(handles, method, input),
            TENSOR => self.call_tensor(handles, handle, method, input),
            DEVICE => self.call_device(handles, method, input),
            RUNNER => match method {
                <dyn Runner>::REPLAY => ok_reply(&()),
                other => Err(hlse::interface::unknown(self.interface, other)),
            },
            _ => Err(hlse::interface::unknown(self.interface, method)),
        }
    }
}

impl ObjectWire {
    fn call_checkpoint(
        &self,
        handles: &mut Handles<ObjectEntry>,
        method: u32,
        input: &[u8],
    ) -> hlse::Result<Vec<u8>> {
        match method {
            <dyn Checkpoint>::FILE => {
                let (name,): (&str,) = decode_borrowed(input)?;
                match &self.target {
                    Target::Runtime(r) => reply(lock(r).files.read(name)),
                    Target::Meta(m) => {
                        let meta = lock(m);
                        let res = meta.files.read_path(name).map(|(path, bytes)| {
                            meta.checkpoint.record_file_read(path);
                            bytes
                        });
                        reply(res)
                    }
                }
            }
            <dyn Checkpoint>::HOLDS => {
                let (name,): (&str,) = decode_borrowed(input)?;
                match &self.target {
                    Target::Runtime(r) => reply(lock(r).checkpoint_holds(name)),
                    Target::Meta(m) => reply::<bool>(Ok(lock(m).checkpoint_holds(name))),
                }
            }
            <dyn Checkpoint>::TENSOR | <dyn Checkpoint>::TENSOR_HOST_MAPPED => {
                let host_mapped = method == <dyn Checkpoint>::TENSOR_HOST_MAPPED;
                let (name, axis, split, element, layout): (&str, u32, Split, u32, Layout) =
                    decode_borrowed(input)?;
                reply(dtype(element).and_then(|dtype| match &self.target {
                    Target::Runtime(r) => lock(r).checkpoint_tensor(
                        handles,
                        name,
                        (axis, split),
                        dtype,
                        layout,
                        host_mapped,
                    ),
                    Target::Meta(m) => {
                        lock(m).checkpoint_tensor(handles, name, (axis, split), dtype, layout)
                    }
                }))
            }
            <dyn Checkpoint>::SELECT | <dyn Checkpoint>::SELECT_HOST_MAPPED => {
                let host_mapped = method == <dyn Checkpoint>::SELECT_HOST_MAPPED;
                let (parts, shape, element, layout): (
                    Vec<hlse::base::Part>,
                    Vec<u64>,
                    u32,
                    Layout,
                ) = hlse::abi::decode(input)?;
                let shape: Vec<usize> = shape.into_iter().map(|extent| extent as usize).collect();
                reply(dtype(element).and_then(|dtype| match &self.target {
                    Target::Runtime(r) => lock(r).checkpoint_select(
                        handles,
                        &parts,
                        (&shape, dtype),
                        layout,
                        host_mapped,
                    ),
                    Target::Meta(m) => {
                        lock(m).checkpoint_select(handles, &parts, (&shape, dtype), layout)
                    }
                }))
            }
            <dyn Checkpoint>::MESH => {
                let (component,): (&str,) = decode_borrowed(input)?;
                match &self.target {
                    Target::Runtime(r) => reply(block_mesh(lock(r).blocks.as_ref(), component)),
                    Target::Meta(m) => reply(block_mesh(lock(m).blocks.as_ref(), component)),
                }
            }
            <dyn Checkpoint>::FORMAT => match &self.target {
                Target::Runtime(r) => ok_reply(&lock(r).files.load_format()),
                Target::Meta(m) => ok_reply(&lock(m).files.load_format()),
            },
            <dyn Checkpoint>::DRAFTS => match &self.target {
                Target::Runtime(r) => ok_reply(&lock(r).weights.drafts),
                Target::Meta(m) => ok_reply(&lock(m).drafts),
            },
            <dyn Checkpoint>::ACCEPTANCE => match &self.target {
                Target::Runtime(r) => ok_reply(&lock(r).weights.acceptance),
                Target::Meta(m) => ok_reply(&lock(m).acceptance),
            },
            other => Err(hlse::interface::unknown(self.interface, other)),
        }
    }

    fn dispatch_tensor(
        &mut self,
        handles: &mut Handles<ObjectEntry>,
        handle: Handle,
        method: u32,
        input: &[u8],
    ) -> std::result::Result<hlse::Result<Vec<u8>>, Fault> {
        match method {
            <dyn Tensor>::COPY_FROM => {
                let (from,): (u32,) =
                    decode_borrowed(input).map_err(|e| Fault::Trapped(e.to_string()))?;
                handles.borrow(
                    Objects::TENSOR_INTERFACE,
                    &[(handle, Access::Write), (from, Access::Read)],
                )?;
                Ok(reply(match &self.target {
                    Target::Runtime(r) => lock(r).copy(handles, handle, from),
                    Target::Meta(m) => lock(m).tensor_copy(handles, handle, from),
                }))
            }
            <dyn Tensor>::ALL_GATHER_INTO
            | <dyn Tensor>::ALL_TO_ALL_INTO
            | <dyn Tensor>::START_ALL_TO_ALL_INTO => {
                let (axis, send): (u32, u32) =
                    decode_borrowed(input).map_err(|e| Fault::Trapped(e.to_string()))?;
                handles.borrow(
                    Objects::TENSOR_INTERFACE,
                    &[(handle, Access::Write), (send, Access::Read)],
                )?;
                let outcome = match (&self.target, method) {
                    (Target::Runtime(r), <dyn Tensor>::ALL_GATHER_INTO) => {
                        reply(axis_of(axis).and_then(|axis| {
                            lock(r).tensor_all_gather(handles, axis, send, handle)
                        }))
                    }
                    (Target::Runtime(r), <dyn Tensor>::ALL_TO_ALL_INTO) => {
                        reply(axis_of(axis).and_then(|axis| {
                            lock(r).tensor_all_to_all(handles, axis, send, handle)
                        }))
                    }
                    (Target::Runtime(r), _) => reply(axis_of(axis).and_then(|axis| {
                        lock(r).tensor_start_all_to_all(handles, axis, send, handle)
                    })),
                    (Target::Meta(_), <dyn Tensor>::START_ALL_TO_ALL_INTO) => {
                        reply(axis_of(axis).and_then(|_| {
                            meta_ref(handles, send)
                                .and_then(|_| meta_ref(handles, handle).map(|_| 0u32))
                        }))
                    }
                    (Target::Meta(_), _) => reply(axis_of(axis).and_then(|_| {
                        meta_ref(handles, send).and_then(|_| meta_ref(handles, handle).map(drop))
                    })),
                };
                Ok(outcome)
            }
            <dyn Tensor>::DISPATCH => {
                let (axis, ids, weights): (u32, u32, u32) =
                    decode_borrowed(input).map_err(|e| Fault::Trapped(e.to_string()))?;
                handles.borrow(
                    Objects::TENSOR_INTERFACE,
                    &[
                        (handle, Access::Read),
                        (ids, Access::Read),
                        (weights, Access::Read),
                    ],
                )?;
                Ok(reply(axis_of(axis).and_then(|axis| match &self.target {
                    Target::Runtime(r) => lock(r).dispatch(handles, axis, (handle, ids, weights)),
                    Target::Meta(m) => lock(m).tensor_dispatch(handles, (handle, ids)),
                })))
            }
            <dyn Tensor>::DISPATCH_QUANTIZED => {
                let (axis, scales, ids, weights, sum_dtype): (u32, u32, u32, u32, u32) =
                    decode_borrowed(input).map_err(|e| Fault::Trapped(e.to_string()))?;
                handles.borrow(
                    Objects::TENSOR_INTERFACE,
                    &[
                        (handle, Access::Read),
                        (scales, Access::Read),
                        (ids, Access::Read),
                        (weights, Access::Read),
                    ],
                )?;
                Ok(reply(axis_of(axis).and_then(|axis| {
                    dtype(sum_dtype).and_then(|sum_dtype| match &self.target {
                        Target::Runtime(r) => lock(r).dispatch_quantized(
                            handles,
                            axis,
                            (handle, scales, ids, weights),
                            sum_dtype,
                        ),
                        Target::Meta(m) => lock(m).tensor_dispatch_quantized(
                            handles,
                            (handle, scales, ids),
                            sum_dtype,
                        ),
                    })
                })))
            }
            <dyn Tensor>::COMBINE_INTO => {
                let (axis, sums): (u32, u32) =
                    decode_borrowed(input).map_err(|e| Fault::Trapped(e.to_string()))?;
                handles.borrow(
                    Objects::TENSOR_INTERFACE,
                    &[(handle, Access::Write), (sums, Access::Read)],
                )?;
                Ok(reply(axis_of(axis).and_then(|axis| match &self.target {
                    Target::Runtime(r) => lock(r).combine(handles, axis, (sums, handle)),
                    Target::Meta(_) => {
                        meta_ref(handles, sums).and_then(|_| meta_ref(handles, handle).map(drop))
                    }
                })))
            }
            _ => Ok(self.call_tensor(handles, handle, method, input)),
        }
    }

    fn tensor_meta(
        &self,
        handles: &Handles<ObjectEntry>,
        handle: Handle,
    ) -> Result<(Vec<usize>, Vec<usize>, usize, tensor::DType), String> {
        match &self.target {
            Target::Runtime(r) => lock(r).tensor_meta(handles, handle),
            Target::Meta(_) => {
                let meta = meta_ref(handles, handle)?;
                Ok((
                    meta.shape.clone(),
                    meta.strides.clone(),
                    meta.offset,
                    meta.dtype,
                ))
            }
        }
    }

    fn tensor_view(
        &self,
        handles: &mut Handles<ObjectEntry>,
        handle: Handle,
        op: ViewOp,
    ) -> Result<u32, String> {
        match &self.target {
            Target::Runtime(r) => lock(r).tensor_view(handles, handle, op),
            Target::Meta(m) => lock(m).tensor_view(handles, handle, op),
        }
    }

    fn call_tensor(
        &self,
        handles: &mut Handles<ObjectEntry>,
        handle: Handle,
        method: u32,
        input: &[u8],
    ) -> hlse::Result<Vec<u8>> {
        match method {
            <dyn Tensor>::SHAPE => reply(
                self.tensor_meta(handles, handle)
                    .map(|(shape, ..)| shape.into_iter().map(|e| e as u64).collect::<Vec<_>>()),
            ),
            <dyn Tensor>::DTYPE => reply(
                self.tensor_meta(handles, handle)
                    .and_then(|(.., dtype)| code(dtype)),
            ),
            <dyn Tensor>::STRIDES => {
                reply(self.tensor_meta(handles, handle).map(|(_, strides, ..)| {
                    strides.into_iter().map(|s| s as u64).collect::<Vec<_>>()
                }))
            }
            <dyn Tensor>::OFFSET => reply(
                self.tensor_meta(handles, handle)
                    .map(|(_, _, offset, _)| offset as u64),
            ),
            <dyn Tensor>::RESHAPE => {
                let (shape,): (Vec<u64>,) = hlse::abi::decode(input)?;
                let shape = shape.into_iter().map(|e| e as usize).collect();
                reply(self.tensor_view(handles, handle, ViewOp::Reshape(shape)))
            }
            <dyn Tensor>::NARROW => {
                let (axis, start, len): (u32, u64, u64) = hlse::abi::decode(input)?;
                reply(self.tensor_view(
                    handles,
                    handle,
                    ViewOp::Narrow {
                        axis: axis as usize,
                        start: start as usize,
                        len: len as usize,
                    },
                ))
            }
            <dyn Tensor>::TRANSPOSE => {
                let (first, second): (u32, u32) = hlse::abi::decode(input)?;
                reply(self.tensor_view(
                    handles,
                    handle,
                    ViewOp::Transpose(first as usize, second as usize),
                ))
            }
            <dyn Tensor>::PERMUTE => {
                let (dims,): (Vec<u32>,) = hlse::abi::decode(input)?;
                let dims = dims.into_iter().map(|d| d as usize).collect();
                reply(self.tensor_view(handles, handle, ViewOp::Permute(dims)))
            }
            <dyn Tensor>::BROADCAST_AS => {
                let (shape,): (Vec<u64>,) = hlse::abi::decode(input)?;
                let shape = shape.into_iter().map(|e| e as usize).collect();
                reply(self.tensor_view(handles, handle, ViewOp::BroadcastAs(shape)))
            }
            <dyn Tensor>::VIEW_AS => {
                let (element,): (u32,) = hlse::abi::decode(input)?;
                reply(
                    dtype(element).and_then(|target| {
                        self.tensor_view(handles, handle, ViewOp::ViewAs(target))
                    }),
                )
            }
            <dyn Tensor>::RELEASE => {
                handles.release(handle);
                ok_reply(&())
            }
            <dyn Tensor>::ALL_REDUCE => {
                let (axis,): (u32,) = hlse::abi::decode(input)?;
                reply(axis_of(axis).and_then(|axis| match &self.target {
                    Target::Runtime(r) => lock(r).tensor_all_reduce(handles, axis, handle),
                    Target::Meta(_) => meta_ref(handles, handle).map(drop),
                }))
            }
            <dyn Tensor>::START_GATHER_ROWS => {
                let (axis, own, first, count): (u32, u64, u64, u64) = hlse::abi::decode(input)?;
                reply(axis_of(axis).and_then(|axis| match &self.target {
                    Target::Runtime(r) => {
                        lock(r).tensor_start_gather_rows(handles, axis, handle, own, (first, count))
                    }
                    Target::Meta(_) => meta_ref(handles, handle).map(|_| 0),
                }))
            }
            <dyn Tensor>::BROADCAST => {
                let (axis, root): (u32, u32) = hlse::abi::decode(input)?;
                reply(axis_of(axis).and_then(|axis| match &self.target {
                    Target::Runtime(r) => lock(r).tensor_broadcast(handles, axis, handle, root),
                    Target::Meta(m) => lock(m).tensor_broadcast(handles, handle),
                }))
            }
            <dyn Tensor>::CONTEXT_FIELD => {
                let (layer, name): (u64, &str) = decode_borrowed(input)?;
                reply(match &self.target {
                    Target::Runtime(r) => lock(r).context_field(handles, handle, layer, name),
                    Target::Meta(m) => lock(m).context_field(handles, handle, name),
                })
            }
            <dyn Tensor>::READ_BYTES => reply(match &self.target {
                Target::Runtime(r) => lock(r).tensor_read_bytes(handles, handle),
                Target::Meta(_) => meta_ref(handles, handle).map(|m| {
                    m.host_bytes.clone().unwrap_or_else(|| {
                        let count: usize = m.shape.iter().product();
                        vec![0u8; count * m.dtype.size_in_bytes().unwrap_or(1)]
                    })
                }),
            }),
            <dyn Tensor>::CONTEXT_PAGES => {
                let (layer, name): (u64, &str) = decode_borrowed(input)?;
                reply(match &self.target {
                    Target::Runtime(r) => lock(r).context_pages(handles, handle, layer, name),
                    Target::Meta(m) => lock(m).context_pages(handles, handle, name),
                })
            }
            <dyn Tensor>::CONTEXT_CONTENT => reply(match &self.target {
                Target::Runtime(r) => lock(r).tensor_context_content(handles, handle),
                Target::Meta(_) => Ok(Vec::new()),
            }),
            other => Err(hlse::interface::unknown(self.interface, other)),
        }
    }

    fn call_device(
        &self,
        handles: &mut Handles<ObjectEntry>,
        method: u32,
        input: &[u8],
    ) -> hlse::Result<Vec<u8>> {
        match method {
            <dyn Device>::TENSOR_TEMPORARY | <dyn Device>::TENSOR_NEW => {
                let (shape, element): (Vec<u64>, u32) = hlse::abi::decode(input)?;
                reply(dtype(element).and_then(|target| match &self.target {
                    Target::Runtime(r) => lock(r).device_temporary(handles, &shape, target),
                    Target::Meta(m) => Ok(lock(m).device_temporary(handles, &shape, target)),
                }))
            }
            <dyn Device>::TENSOR_HOST => {
                let (shape, element, bytes): (Vec<u64>, u32, &[u8]) = decode_borrowed(input)?;
                reply(dtype(element).and_then(|target| match &self.target {
                    Target::Runtime(r) => lock(r).device_host(handles, &shape, target, bytes),
                    Target::Meta(m) => Ok(lock(m).device_host(handles, &shape, target, bytes)),
                }))
            }
            <dyn Device>::COMPILE_MODULE => {
                let (source,): (&[u8],) = decode_borrowed(input)?;
                reply(match &self.target {
                    Target::Runtime(r) => lock(r).compile_module(handles, source),
                    Target::Meta(_) => handles
                        .lend(
                            Objects::MODULE_INTERFACE,
                            ObjectEntry::payload(()),
                            Extent::whole(),
                            Access::Read,
                            Lifetime::Mount,
                        )
                        .map_err(|fault| fault.to_string()),
                })
            }
            <dyn Device>::ROUTED => {
                let (block, experts, top, intermediate, hidden): (&str, u32, u32, u32, u32) =
                    decode_borrowed(input)?;
                let shape = ExpertShape {
                    experts,
                    intermediate,
                    top,
                    hidden,
                };
                let resolved = |order: &ops::family::ExpertOrder, redundant: u32| -> Vec<u32> {
                    if let Some(stated) = order.get(block) {
                        return stated.clone();
                    }
                    if redundant == 0 || experts == 0 {
                        return Vec::new();
                    }
                    let mut initial = Vec::with_capacity(experts as usize + redundant as usize);
                    initial.extend(0..experts);
                    for r in 0..redundant {
                        initial.push(r % experts);
                    }
                    initial
                };
                match &self.target {
                    Target::Runtime(r) => {
                        let runtime = lock(r);
                        ok_reply(&resolved(&runtime.order, runtime.redundant_experts))
                    }
                    Target::Meta(m) => {
                        let mut meta = lock(m);
                        if !block.is_empty() {
                            meta.routed_blocks.insert(block.to_owned(), shape.experts);
                        }
                        meta.routed = Some(shape);
                        ok_reply(&resolved(&meta.order, meta.redundant_experts))
                    }
                }
            }
            <dyn Device>::WAIT => {
                let (axis, work): (u32, u32) = hlse::abi::decode(input)?;
                reply(axis_of(axis).and_then(|axis| {
                    match &self.target {
                        Target::Runtime(r) => lock(r)
                            .along(axis, || ::ops::collective::finish(work as usize))
                            .map_err(|error| format!("wait: {error}")),
                        Target::Meta(_) => Ok(()),
                    }
                }))
            }
            <dyn Device>::PROPERTIES => reply(crate::modules::kernels::properties()),
            <dyn Device>::LIVE_ROWS => match &self.target {
                Target::Runtime(r) => ok_reply(&lock(r).device_live_rows(handles)),
                Target::Meta(_) => ok_reply(&0u32),
            },
            <dyn Device>::EXPERT_LOAD => {
                let (block,): (&str,) = decode_borrowed(input)?;
                match &self.target {
                    Target::Runtime(_) => {
                        let handle = match ::ops::moe::layer_load(block) {
                            Some(load) => {
                                super::lend_slot(handles, super::Slot::Bound(load), Access::Write)
                            }
                            None => 0,
                        };
                        ok_reply(&handle)
                    }
                    Target::Meta(_) => ok_reply(&0u32),
                }
            }
            <dyn Device>::SYMMETRIC => {
                let (axis, name, bytes, local_bytes, fill, pattern): (
                    u32,
                    &str,
                    u64,
                    u64,
                    u32,
                    u32,
                ) = decode_borrowed(input)?;
                reply(axis_of(axis).and_then(|axis| match &self.target {
                    Target::Runtime(r) => lock(r).symmetric(
                        handles,
                        axis,
                        name,
                        (bytes, local_bytes, (fill, pattern)),
                    ),
                    Target::Meta(_) => Ok(None),
                }))
            }
            <dyn Device>::SAMPLING => match &self.target {
                Target::Runtime(r) => ok_reply(&lock(r).device_sampling(handles)),
                Target::Meta(_) => ok_reply(&Option::<Vec<u32>>::None),
            },
            <dyn Device>::TOKEN_HISTORY => {
                let (width, fill): (u32, u32) = hlse::abi::decode(input)?;
                reply(match &self.target {
                    Target::Runtime(r) => lock(r).device_token_history(handles),
                    Target::Meta(m) => Ok(lock(m).device_token_history(handles, width, fill)),
                })
            }
            <dyn Device>::TENSOR_NORMAL => {
                let (shapes, seed): (Vec<Vec<u64>>, u64) = hlse::abi::decode(input)?;
                reply(match &self.target {
                    Target::Runtime(r) => lock(r).tensor_normal(handles, &shapes, seed),
                    Target::Meta(m) => Ok(lock(m).device_normal(handles, &shapes)),
                })
            }
            <dyn Device>::FINISH => {
                let (started,): (u32,) = hlse::abi::decode(input)?;
                reply(match &self.target {
                    Target::Runtime(_) => {
                        ::ops::compute::finish(started as usize).map_err(|error| {
                            super::record_ops_error_ctx("finishing a started launch", error)
                        })
                    }
                    Target::Meta(_) => Ok(()),
                })
            }
            <dyn Device>::SYMMETRIC_RANKS => {
                let (axis,): (u32,) = hlse::abi::decode(input)?;
                reply(axis_of(axis).and_then(|axis| match &self.target {
                    Target::Runtime(r) => lock(r).device_symmetric_ranks(axis),
                    Target::Meta(_) => Ok(None),
                }))
            }
            <dyn Device>::LOADS_MODULES => reply(match &self.target {
                Target::Runtime(_) => {
                    ::ops::compute::loads_modules().map_err(super::record_ops_error)
                }
                Target::Meta(_) => Ok(false),
            }),
            <dyn Device>::EXPERT_CAPACITY => reply(match &self.target {
                Target::Runtime(r) => Ok(lock(r).device_expert_capacity()),
                Target::Meta(_) => Ok(None),
            }),
            other => Err(hlse::interface::unknown(self.interface, other)),
        }
    }

    fn dispatch_module(
        &self,
        handles: &mut Handles<ObjectEntry>,
        handle: Handle,
        method: u32,
        input: &[u8],
    ) -> std::result::Result<hlse::Result<Vec<u8>>, Fault> {
        match method {
            <dyn Module>::LAUNCH | <dyn Module>::START => {
                let (grid, arguments): ([u64; 3], Vec<Argument>) =
                    hlse::abi::decode(input).map_err(|e| Fault::Trapped(e.to_string()))?;
                check_operator_arguments(handles, &arguments)?;
                let issue = if method == <dyn Module>::LAUNCH {
                    Issue::Launch
                } else {
                    Issue::Start
                };
                match (&self.target, issue) {
                    (Target::Runtime(r), Issue::Launch) => Ok(reply(
                        lock(r)
                            .issue_module(handles, handle, grid, &arguments, (issue, Reach::Rank))
                            .map(drop),
                    )),
                    (Target::Runtime(r), Issue::Start) => Ok(reply(
                        lock(r)
                            .issue_module(handles, handle, grid, &arguments, (issue, Reach::Rank))
                            .and_then(|v| {
                                u32::try_from(v)
                                    .map_err(|_| format!("started launch {v} has no handle"))
                            }),
                    )),
                    (Target::Meta(_), Issue::Launch) => Ok(ok_reply(&())),
                    (Target::Meta(_), Issue::Start) => Ok(ok_reply(&0u32)),
                }
            }
            <dyn Module>::LAUNCH_ALONG | <dyn Module>::START_ALONG => {
                let (axis, grid, arguments): (u32, [u64; 3], Vec<Argument>) =
                    hlse::abi::decode(input).map_err(|e| Fault::Trapped(e.to_string()))?;
                check_operator_arguments(handles, &arguments)?;
                let issue = if method == <dyn Module>::LAUNCH_ALONG {
                    Issue::Launch
                } else {
                    Issue::Start
                };
                match (&self.target, issue) {
                    (Target::Runtime(r), Issue::Launch) => {
                        Ok(reply(axis_of(axis).and_then(|axis| {
                            lock(r)
                                .issue_along(handles, (handle, axis), grid, &arguments, issue)
                                .map(drop)
                        })))
                    }
                    (Target::Runtime(r), Issue::Start) => {
                        Ok(reply(axis_of(axis).and_then(|axis| {
                            lock(r)
                                .issue_along(handles, (handle, axis), grid, &arguments, issue)
                                .and_then(|v| {
                                    u32::try_from(v)
                                        .map_err(|_| format!("started launch {v} has no handle"))
                                })
                        })))
                    }
                    (Target::Meta(_), Issue::Launch) => Ok(reply(axis_of(axis).map(drop))),
                    (Target::Meta(_), Issue::Start) => Ok(reply(axis_of(axis).map(|_| 0u32))),
                }
            }
            <dyn Module>::PLAN => {
                let (arguments,): (Vec<Argument>,) =
                    hlse::abi::decode(input).map_err(|e| Fault::Trapped(e.to_string()))?;
                check_operator_arguments(handles, &arguments)?;
                Ok(reply(match &self.target {
                    Target::Runtime(r) => lock(r).plan_module(handles, handle, &arguments),
                    Target::Meta(_) => Err(
                        "a meta model loads no module, so no plan entry sizes a call's workspace"
                            .to_owned(),
                    ),
                }))
            }
            // A meta model launches nothing, so its calls keep no state: the unbound handle.
            <dyn Module>::STATE => Ok(reply(match &self.target {
                Target::Runtime(r) => lock(r).module_state(handles, handle),
                Target::Meta(_) => Ok(0u32),
            })),
            other => Ok(Err(hlse::interface::unknown(self.interface, other))),
        }
    }
}

struct CallTracer;

impl Tracer for CallTracer {
    fn begin_call(&mut self, key: &str, _path: &str) -> Result<(), String> {
        ::ops::begin_call(key).map_err(super::record_ops_error)
    }

    fn end_call(&mut self, _key: &str, path: &str) -> Result<(), String> {
        // A call no comparison hook records is compared by none, so its comparison takes nothing.
        ::ops::end_call(path, ::ops::PACKAGE, (0, 0)).map_err(super::record_ops_error)
    }
}
