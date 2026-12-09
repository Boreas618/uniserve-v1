//! Shared WASM wire-protocol [`HostObject`] adapters (`Checkpoint`, `Tensor`, `Device`,
//! `Module`, `Graph`), independent [`RequestStore`] (`Scheduler`), independent [`ProbeStack`]
//! (NVTX/probe bracketing), [`TensorTracer`], and [`TensorCompare`] (`sanitizer::CompareHook`).
//!
//! Both CUDA ([`TensorHost`]) and Meta ([`ShapeHost`]) hosts execute through this single wire
//! decoding, argument-validation, and joint borrow-checking layer, diverging solely at the leaf
//! tensor representation ([`HostOps`]).

use std::sync::{Arc, Mutex};

use hlse::checkpoint::Layout;
use hlse::interface::Interface;
use hlse::mesh::{Axis, DeviceMesh, Split};
use hlse::objects::{Checkpoint, Device, Module, Runner, Scheduler, Tensor};
use hlse::progress::Acceptance;
use ops::family::ExpertShape;
use registry::{
    Access, Argument, Fault, Handle, Handles, HostObject, ObjectEntry, Objects, Tracer,
    check_operator_arguments, decode_borrowed, module_extra_borrows, ok_reply, reply, sanitizer,
    tensor_extra_borrows,
};
use service::lock;
use tensor::DType;

use super::derived::ViewOp;
use super::launch::axis_of;
use super::launch::compare::{CompareState, shadow_bytes};
use super::{Record, ShapeHost, TensorHost, code, dtype, record_field};

/// Looks up the receiver access right for `method` on `I`, falling back to `default` for
/// out-of-range method ids (which [`HostObject::call`] rejects as unknown).
fn interface_access<I: Interface + ?Sized>(method: u32, default: Access) -> Access {
    I::ACCESS.get(method as usize).copied().unwrap_or(default)
}

/// Tensor layout metadata returned by [`HostOps::tensor_meta`] for `SHAPE`, `DTYPE`, `STRIDES`,
/// and `OFFSET` wire queries.
pub(super) struct TensorMeta {
    pub(super) shape: Vec<usize>,
    pub(super) strides: Vec<usize>,
    pub(super) offset: usize,
    pub(super) dtype: DType,
}

/// Execution mode for a compiled device [`Module`] invocation.
#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum ModuleOp {
    Launch,
    Start,
    Plan,
}

/// Independent lock domain serving `hlse::objects::Scheduler` request-record queries (`extra`,
/// `media`, progress counters) across both CUDA and Meta hosts without contending on tensor or
/// weight locks.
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

/// Independent lock domain for NVTX / profiler function probe bracketing, wired directly into
/// [`Objects::set_probe`] only when probes are configured so normal forwards pay zero lock
/// overhead and probed calls never contend with tensor or weight locks.
pub(crate) struct ProbeStack {
    bracketed: Vec<String>,
    entered: Vec<(u32, ops::profiler::Range)>,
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
            match ops::profiler::enter(name) {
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

/// Leaf tensor/device/module/checkpoint backend operations implemented by CUDA ([`TensorHost`])
/// and Meta ([`ShapeHost`]), driven by the single shared wire-protocol adapters in this module.
///
/// Default implementations represent the pure-meta semantics (no live device step, no collectives
/// synchronization, no symmetric buffers, no compiled device modules).
pub(super) trait HostOps: Send + 'static {
    // --- Checkpoint ---
    fn checkpoint_file(&self, name: &str) -> Result<Vec<u8>, String>;
    fn checkpoint_holds(&mut self, name: &str) -> Result<bool, String>;
    fn checkpoint_tensor(
        &mut self,
        handles: &mut Handles<ObjectEntry>,
        name: &str,
        split: (u32, Split),
        dtype: DType,
        layout: Layout,
    ) -> Result<u32, String>;
    fn checkpoint_select(
        &mut self,
        handles: &mut Handles<ObjectEntry>,
        parts: &[hlse::base::Part],
        target: (&[usize], DType),
        layout: Layout,
    ) -> Result<u32, String>;
    fn checkpoint_mesh(&self, block: &str) -> Result<DeviceMesh, String>;
    fn checkpoint_format(&self) -> &str;
    fn checkpoint_drafts(&self) -> u32;
    fn checkpoint_acceptance(&self) -> &Acceptance;

    // --- Tensor metadata, views, copy & contexts ---
    fn tensor_meta(
        &self,
        handles: &Handles<ObjectEntry>,
        handle: u32,
    ) -> Result<TensorMeta, String>;
    fn tensor_view(
        &mut self,
        handles: &mut Handles<ObjectEntry>,
        handle: u32,
        op: ViewOp,
    ) -> Result<u32, String>;
    fn tensor_read_bytes(
        &mut self,
        handles: &mut Handles<ObjectEntry>,
        handle: u32,
    ) -> Result<Vec<u8>, String>;
    fn tensor_copy(
        &mut self,
        handles: &mut Handles<ObjectEntry>,
        to: u32,
        from: u32,
    ) -> Result<(), String>;
    fn tensor_all_reduce(
        &mut self,
        handles: &mut Handles<ObjectEntry>,
        axis: Axis,
        handle: u32,
    ) -> Result<(), String>;
    fn tensor_all_gather(
        &mut self,
        handles: &mut Handles<ObjectEntry>,
        axis: Axis,
        send: u32,
        receive: u32,
    ) -> Result<(), String>;
    fn tensor_all_to_all(
        &mut self,
        handles: &mut Handles<ObjectEntry>,
        axis: Axis,
        send: u32,
        receive: u32,
    ) -> Result<(), String>;
    fn tensor_start_all_to_all(
        &mut self,
        handles: &mut Handles<ObjectEntry>,
        axis: Axis,
        send: u32,
        receive: u32,
    ) -> Result<u32, String>;
    fn tensor_start_gather_rows(
        &mut self,
        handles: &mut Handles<ObjectEntry>,
        axis: Axis,
        handle: u32,
        own: u64,
        range: (u64, u64),
    ) -> Result<u32, String>;
    fn tensor_broadcast(
        &mut self,
        handles: &mut Handles<ObjectEntry>,
        axis: Axis,
        handle: u32,
        root: u32,
    ) -> Result<u32, String>;
    fn tensor_dispatch(
        &mut self,
        handles: &mut Handles<ObjectEntry>,
        axis: Axis,
        tensors: (u32, u32, u32),
    ) -> Result<Vec<u32>, String>;
    fn tensor_combine(
        &mut self,
        handles: &mut Handles<ObjectEntry>,
        axis: Axis,
        tensors: (u32, u32),
    ) -> Result<(), String>;
    fn tensor_context_field(
        &mut self,
        handles: &mut Handles<ObjectEntry>,
        handle: u32,
        layer: u64,
        name: &str,
    ) -> Result<(Vec<u32>, Vec<u64>), String>;
    fn tensor_context_pages(
        &mut self,
        handles: &mut Handles<ObjectEntry>,
        handle: u32,
        layer: u64,
        name: &str,
    ) -> Result<(Vec<u32>, Vec<u64>), String>;
    fn tensor_context_content(
        &mut self,
        _handles: &mut Handles<ObjectEntry>,
        _handle: u32,
    ) -> Result<Vec<(String, u32)>, String> {
        Ok(Vec::new())
    }

    // --- Device ---
    fn device_temporary(
        &mut self,
        handles: &mut Handles<ObjectEntry>,
        shape: &[u64],
        dtype: DType,
    ) -> Result<u32, String>;
    fn device_host(
        &mut self,
        handles: &mut Handles<ObjectEntry>,
        shape: &[u64],
        dtype: DType,
        bytes: &[u8],
    ) -> Result<u32, String>;
    fn device_normal(
        &mut self,
        handles: &mut Handles<ObjectEntry>,
        shapes: &[Vec<u64>],
        seed: u64,
    ) -> Result<Vec<u32>, String>;
    fn device_compile_module(
        &mut self,
        handles: &mut Handles<ObjectEntry>,
        source: &[u8],
    ) -> Result<u32, String>;
    fn device_routed(&mut self, block: &str, shape: ExpertShape) -> Vec<u32>;
    fn device_token_history(
        &mut self,
        handles: &mut Handles<ObjectEntry>,
        width: u32,
        fill: u32,
    ) -> Result<u32, String>;
    fn device_wait(&self, _axis: Axis, _work: u32) -> Result<(), String> {
        Ok(())
    }
    fn device_live_rows(&mut self, _handles: &mut Handles<ObjectEntry>) -> u32 {
        0
    }
    fn device_expert_load(&mut self, _handles: &mut Handles<ObjectEntry>, _block: &str) -> u32 {
        0
    }
    fn device_symmetric(
        &mut self,
        _handles: &mut Handles<ObjectEntry>,
        _axis: Axis,
        _name: &str,
        _spec: (u64, u64, (u32, u32)),
    ) -> Result<Option<(Vec<u32>, u64, u64)>, String> {
        Ok(None)
    }
    fn device_sampling(&mut self, _handles: &mut Handles<ObjectEntry>) -> Option<Vec<u32>> {
        None
    }
    fn device_finish(&self, _started: u32) -> Result<(), String> {
        Ok(())
    }
    fn device_symmetric_ranks(&self, _axis: Axis) -> Result<Option<u64>, String> {
        Ok(None)
    }
    fn device_loads_modules(&self) -> Result<bool, String> {
        Ok(false)
    }

    // --- Module ---
    fn module_call(
        &mut self,
        _handles: &mut Handles<ObjectEntry>,
        _module: u32,
        _axis: Option<Axis>,
        _grid: [u64; 3],
        _arguments: &[Argument],
        mode: ModuleOp,
    ) -> Result<u64, String> {
        match mode {
            ModuleOp::Launch | ModuleOp::Start => Ok(0),
            ModuleOp::Plan => Err(
                "a meta model loads no module, so no plan entry sizes a call's workspace"
                    .to_owned(),
            ),
        }
    }
}

/// Shared [`Objects`] registration for the core object backends (`Checkpoint`, `Tensor`,
/// `Device`, `Module`, `Graph`, and independent `RequestStore`).
fn register_host_objects<H: HostOps>(
    host: H,
    requests: RequestStore,
    store: &Arc<crate::stats::Store>,
    egress: Arc<dyn registry::Egress>,
) -> (Objects, Arc<Mutex<H>>) {
    let host = Arc::new(Mutex::new(host));
    let mut objects = store.objects(egress);
    objects.register_backend(CheckpointBackend(Arc::clone(&host)));
    objects.register_backend(TensorBackend(Arc::clone(&host)));
    objects.register_backend_service(DeviceBackend(Arc::clone(&host)), Access::Write);
    objects.register_backend(ModuleBackend(Arc::clone(&host)));
    objects.register_backend(GraphBackend);
    objects.register_service::<dyn Scheduler>(Box::new(requests), Access::Read);
    (objects, host)
}

/// Registers CUDA device object backends (`Checkpoint`, `Tensor`, `Device`, `Module`, `Graph`,
/// independent `RequestStore`), profiler tracer, independent [`CompareState`] comparison hook,
/// and independent [`ProbeStack`] probe hook (only when probes are configured) into [`Objects`].
pub(crate) fn tensor_objects(
    host: TensorHost,
    store: &Arc<crate::stats::Store>,
    egress: Arc<dyn registry::Egress>,
) -> (Objects, Arc<Mutex<TensorHost>>) {
    let requests = host.requests_store();
    let compare = host.compare_state();
    let probe = host.probe_stack();
    let (mut objects, host) = register_host_objects(host, requests, store, egress);
    objects.set_tracer(TensorTracer);
    objects.set_sanitizer_compare(TensorCompare {
        host: Arc::clone(&host),
        compare,
    });
    if let Some(probe) = probe {
        objects.set_probe(move |function, exit| {
            lock(&probe).bracket(function, exit);
        });
    }
    (objects, host)
}

/// Registers Meta device object backends (`Checkpoint`, `Tensor`, `Device`, `Module`, `Graph`,
/// and independent `RequestStore`) into [`Objects`] with zero tracer, comparison, or probe hooks.
pub(crate) fn shape_objects(
    host: ShapeHost,
    store: &Arc<crate::stats::Store>,
    egress: Arc<dyn registry::Egress>,
) -> (Objects, Arc<Mutex<ShapeHost>>) {
    let requests = host.requests_store();
    register_host_objects(host, requests, store, egress)
}

struct CheckpointBackend<H>(Arc<Mutex<H>>);

impl<H: HostOps> HostObject for CheckpointBackend<H> {
    fn interface(&self) -> &'static str {
        <dyn Checkpoint as Interface>::NAME
    }

    fn access(&self, method: u32) -> Access {
        interface_access::<dyn Checkpoint>(method, Access::Read)
    }

    fn call(
        &mut self,
        handles: &mut Handles<ObjectEntry>,
        _handle: Handle,
        method: u32,
        input: &[u8],
    ) -> hlse::Result<Vec<u8>> {
        let mut host = lock(&self.0);
        match method {
            <dyn Checkpoint>::FILE => {
                let (name,): (&str,) = decode_borrowed(input)?;
                reply(host.checkpoint_file(name))
            }
            <dyn Checkpoint>::HOLDS => {
                let (name,): (&str,) = decode_borrowed(input)?;
                reply(host.checkpoint_holds(name))
            }
            <dyn Checkpoint>::TENSOR => {
                let (name, axis, split, element, layout): (&str, u32, Split, u32, Layout) =
                    decode_borrowed(input)?;
                reply(dtype(element).and_then(|dtype| {
                    host.checkpoint_tensor(handles, name, (axis, split), dtype, layout)
                }))
            }
            <dyn Checkpoint>::SELECT => {
                let (parts, shape, element, layout): (
                    Vec<hlse::base::Part>,
                    Vec<u64>,
                    u32,
                    Layout,
                ) = hlse::abi::decode(input)?;
                let shape: Vec<usize> = shape.into_iter().map(|extent| extent as usize).collect();
                reply(dtype(element).and_then(|dtype| {
                    host.checkpoint_select(handles, &parts, (&shape, dtype), layout)
                }))
            }
            <dyn Checkpoint>::MESH => {
                let (component,): (&str,) = decode_borrowed(input)?;
                reply(host.checkpoint_mesh(component))
            }
            <dyn Checkpoint>::FORMAT => ok_reply(&host.checkpoint_format()),
            <dyn Checkpoint>::DRAFTS => ok_reply(&host.checkpoint_drafts()),
            <dyn Checkpoint>::ACCEPTANCE => ok_reply(host.checkpoint_acceptance()),
            other => Err(hlse::interface::unknown(self.interface(), other)),
        }
    }
}

struct GraphBackend;

impl HostObject for GraphBackend {
    fn interface(&self) -> &'static str {
        <dyn Runner as Interface>::NAME
    }

    fn access(&self, method: u32) -> Access {
        interface_access::<dyn Runner>(method, Access::Read)
    }

    fn call(
        &mut self,
        _handles: &mut Handles<ObjectEntry>,
        _handle: Handle,
        method: u32,
        _input: &[u8],
    ) -> hlse::Result<Vec<u8>> {
        match method {
            <dyn Runner>::REPLAY => ok_reply(&()),
            other => Err(hlse::interface::unknown(self.interface(), other)),
        }
    }
}

struct TensorBackend<H>(Arc<Mutex<H>>);

impl<H: HostOps> HostObject for TensorBackend<H> {
    fn interface(&self) -> &'static str {
        <dyn Tensor as Interface>::NAME
    }

    fn access(&self, method: u32) -> Access {
        interface_access::<dyn Tensor>(method, Access::Write)
    }

    fn extra_borrows(
        &self,
        handle: Handle,
        method: u32,
        input: &[u8],
    ) -> std::result::Result<Vec<(&'static str, Vec<(Handle, Access)>)>, Fault> {
        tensor_extra_borrows(handle, method, input)
    }

    fn dispatch(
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
                let mut host = lock(&self.0);
                Ok(reply(host.tensor_copy(handles, handle, from)))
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
                let mut host = lock(&self.0);
                let outcome = match method {
                    <dyn Tensor>::ALL_GATHER_INTO => reply(
                        axis_of(axis)
                            .and_then(|axis| host.tensor_all_gather(handles, axis, send, handle)),
                    ),
                    <dyn Tensor>::ALL_TO_ALL_INTO => reply(
                        axis_of(axis)
                            .and_then(|axis| host.tensor_all_to_all(handles, axis, send, handle)),
                    ),
                    _ => reply(axis_of(axis).and_then(|axis| {
                        host.tensor_start_all_to_all(handles, axis, send, handle)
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
                let mut host = lock(&self.0);
                Ok(reply(axis_of(axis).and_then(|axis| {
                    host.tensor_dispatch(handles, axis, (handle, ids, weights))
                })))
            }
            <dyn Tensor>::COMBINE_INTO => {
                let (axis, sums): (u32, u32) =
                    decode_borrowed(input).map_err(|e| Fault::Trapped(e.to_string()))?;
                handles.borrow(
                    Objects::TENSOR_INTERFACE,
                    &[(handle, Access::Write), (sums, Access::Read)],
                )?;
                let mut host = lock(&self.0);
                Ok(reply(axis_of(axis).and_then(|axis| {
                    host.tensor_combine(handles, axis, (sums, handle))
                })))
            }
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
        let mut host = lock(&self.0);
        match method {
            <dyn Tensor>::SHAPE => reply(
                host.tensor_meta(handles, handle)
                    .map(|m| m.shape.into_iter().map(|e| e as u64).collect::<Vec<_>>()),
            ),
            <dyn Tensor>::DTYPE => reply(
                host.tensor_meta(handles, handle)
                    .and_then(|m| code(m.dtype)),
            ),
            <dyn Tensor>::STRIDES => reply(
                host.tensor_meta(handles, handle)
                    .map(|m| m.strides.into_iter().map(|s| s as u64).collect::<Vec<_>>()),
            ),
            <dyn Tensor>::OFFSET => {
                reply(host.tensor_meta(handles, handle).map(|m| m.offset as u64))
            }
            <dyn Tensor>::RESHAPE => {
                let (shape,): (Vec<u64>,) = hlse::abi::decode(input)?;
                let shape = shape.into_iter().map(|e| e as usize).collect();
                reply(host.tensor_view(handles, handle, ViewOp::Reshape(shape)))
            }
            <dyn Tensor>::NARROW => {
                let (axis, start, len): (u32, u64, u64) = hlse::abi::decode(input)?;
                reply(host.tensor_view(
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
                reply(host.tensor_view(
                    handles,
                    handle,
                    ViewOp::Transpose(first as usize, second as usize),
                ))
            }
            <dyn Tensor>::PERMUTE => {
                let (dims,): (Vec<u32>,) = hlse::abi::decode(input)?;
                let dims = dims.into_iter().map(|d| d as usize).collect();
                reply(host.tensor_view(handles, handle, ViewOp::Permute(dims)))
            }
            <dyn Tensor>::BROADCAST_AS => {
                let (shape,): (Vec<u64>,) = hlse::abi::decode(input)?;
                let shape = shape.into_iter().map(|e| e as usize).collect();
                reply(host.tensor_view(handles, handle, ViewOp::BroadcastAs(shape)))
            }
            <dyn Tensor>::VIEW_AS => {
                let (element,): (u32,) = hlse::abi::decode(input)?;
                reply(
                    dtype(element).and_then(|target| {
                        host.tensor_view(handles, handle, ViewOp::ViewAs(target))
                    }),
                )
            }
            <dyn Tensor>::RELEASE => {
                handles.release(handle);
                ok_reply(&())
            }
            <dyn Tensor>::ALL_REDUCE => {
                let (axis,): (u32,) = hlse::abi::decode(input)?;
                reply(axis_of(axis).and_then(|axis| host.tensor_all_reduce(handles, axis, handle)))
            }
            <dyn Tensor>::START_GATHER_ROWS => {
                let (axis, own, first, count): (u32, u64, u64, u64) = hlse::abi::decode(input)?;
                reply(axis_of(axis).and_then(|axis| {
                    host.tensor_start_gather_rows(handles, axis, handle, own, (first, count))
                }))
            }
            <dyn Tensor>::BROADCAST => {
                let (axis, root): (u32, u32) = hlse::abi::decode(input)?;
                reply(
                    axis_of(axis)
                        .and_then(|axis| host.tensor_broadcast(handles, axis, handle, root)),
                )
            }
            <dyn Tensor>::CONTEXT_FIELD => {
                let (layer, name): (u64, &str) = decode_borrowed(input)?;
                reply(host.tensor_context_field(handles, handle, layer, name))
            }
            <dyn Tensor>::READ_BYTES => reply(host.tensor_read_bytes(handles, handle)),
            <dyn Tensor>::CONTEXT_PAGES => {
                let (layer, name): (u64, &str) = decode_borrowed(input)?;
                reply(host.tensor_context_pages(handles, handle, layer, name))
            }
            <dyn Tensor>::CONTEXT_CONTENT => reply(host.tensor_context_content(handles, handle)),
            other => Err(hlse::interface::unknown(self.interface(), other)),
        }
    }
}

struct DeviceBackend<H>(Arc<Mutex<H>>);

impl<H: HostOps> HostObject for DeviceBackend<H> {
    fn interface(&self) -> &'static str {
        <dyn Device as Interface>::NAME
    }

    fn access(&self, method: u32) -> Access {
        interface_access::<dyn Device>(method, Access::Write)
    }

    fn call(
        &mut self,
        handles: &mut Handles<ObjectEntry>,
        _handle: Handle,
        method: u32,
        input: &[u8],
    ) -> hlse::Result<Vec<u8>> {
        let mut host = lock(&self.0);
        match method {
            <dyn Device>::TENSOR_TEMPORARY | <dyn Device>::TENSOR_NEW => {
                let (shape, element): (Vec<u64>, u32) = hlse::abi::decode(input)?;
                reply(
                    dtype(element)
                        .and_then(|target| host.device_temporary(handles, &shape, target)),
                )
            }
            <dyn Device>::TENSOR_HOST => {
                let (shape, element, bytes): (Vec<u64>, u32, &[u8]) = decode_borrowed(input)?;
                reply(
                    dtype(element)
                        .and_then(|target| host.device_host(handles, &shape, target, bytes)),
                )
            }
            <dyn Device>::COMPILE_MODULE => {
                let (source,): (&[u8],) = decode_borrowed(input)?;
                reply(host.device_compile_module(handles, source))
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
                ok_reply(&host.device_routed(block, shape))
            }
            <dyn Device>::WAIT => {
                let (axis, work): (u32, u32) = hlse::abi::decode(input)?;
                reply(axis_of(axis).and_then(|axis| host.device_wait(axis, work)))
            }
            <dyn Device>::PROPERTIES => reply(crate::modules::kernels::properties()),
            <dyn Device>::LIVE_ROWS => ok_reply(&host.device_live_rows(handles)),
            <dyn Device>::EXPERT_LOAD => {
                let (block,): (&str,) = decode_borrowed(input)?;
                ok_reply(&host.device_expert_load(handles, block))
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
                reply(axis_of(axis).and_then(|axis| {
                    host.device_symmetric(
                        handles,
                        axis,
                        name,
                        (bytes, local_bytes, (fill, pattern)),
                    )
                }))
            }
            <dyn Device>::SAMPLING => ok_reply(&host.device_sampling(handles)),
            <dyn Device>::TOKEN_HISTORY => {
                let (width, fill): (u32, u32) = hlse::abi::decode(input)?;
                reply(host.device_token_history(handles, width, fill))
            }
            <dyn Device>::TENSOR_NORMAL => {
                let (shapes, seed): (Vec<Vec<u64>>, u64) = hlse::abi::decode(input)?;
                reply(host.device_normal(handles, &shapes, seed))
            }
            <dyn Device>::FINISH => {
                let (started,): (u32,) = hlse::abi::decode(input)?;
                reply(host.device_finish(started))
            }
            <dyn Device>::SYMMETRIC_RANKS => {
                let (axis,): (u32,) = hlse::abi::decode(input)?;
                reply(axis_of(axis).and_then(|axis| host.device_symmetric_ranks(axis)))
            }
            <dyn Device>::LOADS_MODULES => reply(host.device_loads_modules()),
            other => Err(hlse::interface::unknown(self.interface(), other)),
        }
    }
}

struct ModuleBackend<H>(Arc<Mutex<H>>);

impl<H: HostOps> HostObject for ModuleBackend<H> {
    fn interface(&self) -> &'static str {
        <dyn Module as Interface>::NAME
    }

    fn access(&self, method: u32) -> Access {
        interface_access::<dyn Module>(method, Access::Read)
    }

    fn extra_borrows(
        &self,
        handle: Handle,
        method: u32,
        input: &[u8],
    ) -> std::result::Result<Vec<(&'static str, Vec<(Handle, Access)>)>, Fault> {
        module_extra_borrows(handle, method, input)
    }

    fn dispatch(
        &mut self,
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
                let mut host = lock(&self.0);
                if method == <dyn Module>::LAUNCH {
                    Ok(reply(
                        host.module_call(handles, handle, None, grid, &arguments, ModuleOp::Launch)
                            .map(drop),
                    ))
                } else {
                    Ok(reply(
                        host.module_call(handles, handle, None, grid, &arguments, ModuleOp::Start)
                            .and_then(|v| {
                                u32::try_from(v)
                                    .map_err(|_| format!("started launch {v} has no handle"))
                            }),
                    ))
                }
            }
            <dyn Module>::LAUNCH_ALONG | <dyn Module>::START_ALONG => {
                let (axis, grid, arguments): (u32, [u64; 3], Vec<Argument>) =
                    hlse::abi::decode(input).map_err(|e| Fault::Trapped(e.to_string()))?;
                check_operator_arguments(handles, &arguments)?;
                let mut host = lock(&self.0);
                if method == <dyn Module>::LAUNCH_ALONG {
                    Ok(reply(axis_of(axis).and_then(|axis| {
                        host.module_call(
                            handles,
                            handle,
                            Some(axis),
                            grid,
                            &arguments,
                            ModuleOp::Launch,
                        )
                        .map(drop)
                    })))
                } else {
                    Ok(reply(axis_of(axis).and_then(|axis| {
                        host.module_call(
                            handles,
                            handle,
                            Some(axis),
                            grid,
                            &arguments,
                            ModuleOp::Start,
                        )
                        .and_then(|v| {
                            u32::try_from(v)
                                .map_err(|_| format!("started launch {v} has no handle"))
                        })
                    })))
                }
            }
            <dyn Module>::PLAN => {
                let (arguments,): (Vec<Argument>,) =
                    hlse::abi::decode(input).map_err(|e| Fault::Trapped(e.to_string()))?;
                check_operator_arguments(handles, &arguments)?;
                let mut host = lock(&self.0);
                Ok(reply(host.module_call(
                    handles,
                    handle,
                    None,
                    [0; 3],
                    &arguments,
                    ModuleOp::Plan,
                )))
            }
            _ => Ok(self.call(handles, handle, method, input)),
        }
    }

    fn call(
        &mut self,
        _handles: &mut Handles<ObjectEntry>,
        _handle: Handle,
        method: u32,
        _input: &[u8],
    ) -> hlse::Result<Vec<u8>> {
        Err(hlse::interface::unknown(self.interface(), method))
    }
}

/// Pure performance-tracing adapter installed on [`Objects::set_tracer`].
struct TensorTracer;

impl Tracer for TensorTracer {
    fn begin_call(&mut self, key: &str, _path: &str) -> Result<(), String> {
        ops::begin_call(key).map_err(|error| error.to_string())
    }

    fn end_call(&mut self, _key: &str, path: &str) -> Result<(), String> {
        ops::end_call(path, ops::PACKAGE, 0).map_err(|error| error.to_string())
    }
}

/// Isolated operator-level comparison hook installed via [`Objects::set_sanitizer_compare`],
/// reading [`CompareState`] without locking [`TensorHost`] on `compares()` / `reruns()` and
/// locking strictly in order `host` -> `compare` during active comparison calls.
struct TensorCompare {
    host: Arc<Mutex<TensorHost>>,
    compare: Arc<CompareState>,
}

impl sanitizer::CompareHook for TensorCompare {
    fn records(&mut self) -> bool {
        ops::recording()
    }

    fn shadow_bytes(
        &mut self,
        handles: &Handles<ObjectEntry>,
        key: &str,
        arguments: &[Argument],
        written: &[u32],
    ) -> u64 {
        let host = lock(&self.host);
        shadow_bytes(&host, handles, (key, arguments), written)
    }

    fn end_recorded(&mut self, _key: &str, path: &str, shadow: u64) -> Result<(), String> {
        ops::end_call(path, ops::PACKAGE, shadow).map_err(|error| error.to_string())
    }

    fn compares(&mut self, key: &str) -> bool {
        self.compare.compares(key)
    }

    fn lend(
        &mut self,
        handles: &mut Handles<ObjectEntry>,
        call: (&str, &[Argument]),
        (written, clobbered): (&[u32], &[u32]),
    ) -> Result<(), String> {
        let mut host = lock(&self.host);
        self.compare
            .lend_module(&mut host, handles, call, (written, clobbered))
    }

    fn restore(
        &mut self,
        handles: &mut Handles<ObjectEntry>,
        written: &[u32],
    ) -> Result<(), String> {
        let host = lock(&self.host);
        self.compare.restore_compare(&host, handles, written)
    }

    fn compare(
        &mut self,
        handles: &mut Handles<ObjectEntry>,
        key: &str,
        arguments: &[Argument],
        written: &[u32],
    ) -> Result<(), String> {
        let mut host = lock(&self.host);
        self.compare
            .compare_call(&mut host, handles, key, arguments, written)
    }

    fn reruns(&mut self, _key: &str) -> bool {
        self.compare.reruns()
    }

    fn keep(&mut self, kept: bool) -> Result<(), String> {
        ops::comparison::keep(kept).map_err(|error| error.to_string())
    }

    fn rerun(
        &mut self,
        handles: &mut Handles<ObjectEntry>,
        key: &str,
        written: &[u32],
        sides: (Result<(), String>, Result<(), String>),
    ) -> Result<(), String> {
        let host = lock(&self.host);
        self.compare.rerun_call(&host, handles, key, written, sides)
    }

    fn refuse(
        &mut self,
        handles: &mut Handles<ObjectEntry>,
        key: &str,
        arguments: &[Argument],
        reason: &str,
    ) -> Result<(), String> {
        let mut host = lock(&self.host);
        self.compare
            .refuse_call(&mut host, handles, key, arguments, reason)
    }
}
