//! Wire-protocol [`HostObject`], [`Scheduler`], [`Tracer`], and [`sanitizer::CompareHook`]
//! adapters shared across [`TensorHost`] and [`super::ShapeHost`], plus [`tensor_objects`].

use std::sync::{Arc, Mutex};

use hlse::checkpoint::Layout;
use hlse::interface::Interface;
use hlse::mesh::{DeviceMesh, Split};
use hlse::objects::{Checkpoint, Device, Module, Runner, Scheduler, Tensor};
use hlse::progress::Acceptance;
use registry::{
    Access, Argument, Fault, Handle, Handles, HostObject, ObjectEntry, Objects, Tracer,
    check_operator_arguments, decode_borrowed, module_extra_borrows, ok_reply, reply, sanitizer,
    tensor_extra_borrows,
};
use service::lock;
use tensor::DType;

use super::launch::axis_of;
use super::{Record, TensorHost, dtype, record_field};

/// Looks up the receiver access right for `method` on `I`, falling back to `default` for
/// out-of-range method ids (which [`HostObject::call`] rejects as unknown).
pub(super) fn interface_access<I: Interface + ?Sized>(method: u32, default: Access) -> Access {
    I::ACCESS.get(method as usize).copied().unwrap_or(default)
}

/// Host implementation backing [`CheckpointBackend`], shared by CUDA [`TensorHost`] and meta
/// [`super::ShapeHost`].
pub(super) trait CheckpointHost: Send + 'static {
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
}

/// Generic [`Checkpoint`] wire adapter shared by CUDA and meta device hosts.
pub(super) struct CheckpointBackend<H>(pub(super) Arc<Mutex<H>>);

impl<H: CheckpointHost> HostObject for CheckpointBackend<H> {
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
            0 => {
                let (name,): (&str,) = decode_borrowed(input)?;
                reply(host.checkpoint_file(name))
            }
            1 => {
                let (name,): (&str,) = decode_borrowed(input)?;
                reply(host.checkpoint_holds(name))
            }
            2 => {
                let (name, axis, split, element, layout): (&str, u32, Split, u32, Layout) =
                    decode_borrowed(input)?;
                reply(dtype(element).and_then(|dtype| {
                    host.checkpoint_tensor(handles, name, (axis, split), dtype, layout)
                }))
            }
            3 => {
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
            4 => {
                let (component,): (&str,) = decode_borrowed(input)?;
                reply(host.checkpoint_mesh(component))
            }
            5 => ok_reply(&host.checkpoint_format()),
            6 => ok_reply(&host.checkpoint_drafts()),
            7 => ok_reply(host.checkpoint_acceptance()),
            other => Err(hlse::interface::unknown(self.interface(), other)),
        }
    }
}

/// No-op [`Runner`] graph replay adapter shared by CUDA and meta device hosts.
pub(super) struct GraphBackend;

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
            // Runner::replay
            3 => ok_reply(&()),
            other => Err(hlse::interface::unknown(self.interface(), other)),
        }
    }
}

/// Host lookup backing [`RequestStoreBackend`], shared by CUDA [`TensorHost`] and meta
/// [`super::ShapeHost`].
pub(super) trait RequestRecords: Send + 'static {
    fn request_record(&self, request: u64) -> Option<&Record>;
}

/// Generic [`Scheduler`] request-record service adapter shared by CUDA and meta device hosts.
pub(super) struct RequestStoreBackend<H>(pub(super) Arc<Mutex<H>>);

impl<H: RequestRecords> Scheduler for RequestStoreBackend<H> {
    fn request_field(&self, request: u64, field: u32) -> u64 {
        let host = lock(&self.0);
        record_field(host.request_record(request), field)
    }

    fn request_extra(&self, request: u64, name: &str) -> Option<String> {
        let host = lock(&self.0);
        host.request_record(request)?.extra.get(name).cloned()
    }

    fn request_media(&self, request: u64) -> Option<hlse::request::Media> {
        let host = lock(&self.0);
        host.request_record(request)?.media.as_deref().cloned()
    }
}

impl CheckpointHost for TensorHost {
    fn checkpoint_file(&self, name: &str) -> Result<Vec<u8>, String> {
        TensorHost::checkpoint_file(self, name)
    }

    fn checkpoint_holds(&mut self, name: &str) -> Result<bool, String> {
        TensorHost::checkpoint_holds(self, name)
    }

    fn checkpoint_tensor(
        &mut self,
        handles: &mut Handles<ObjectEntry>,
        name: &str,
        split: (u32, Split),
        dtype: DType,
        layout: Layout,
    ) -> Result<u32, String> {
        TensorHost::checkpoint_tensor(self, handles, name, split, dtype, layout)
    }

    fn checkpoint_select(
        &mut self,
        handles: &mut Handles<ObjectEntry>,
        parts: &[hlse::base::Part],
        target: (&[usize], DType),
        layout: Layout,
    ) -> Result<u32, String> {
        TensorHost::checkpoint_select(self, handles, parts, target, layout)
    }

    fn checkpoint_mesh(&self, block: &str) -> Result<DeviceMesh, String> {
        TensorHost::checkpoint_mesh(self, block)
    }

    fn checkpoint_format(&self) -> &str {
        self.files.load_format()
    }

    fn checkpoint_drafts(&self) -> u32 {
        self.drafts
    }

    fn checkpoint_acceptance(&self) -> &Acceptance {
        &self.acceptance
    }
}

impl RequestRecords for TensorHost {
    fn request_record(&self, request: u64) -> Option<&Record> {
        self.requests.get(request as usize)
    }
}

/// Registers CUDA device object backends (`Checkpoint`, `Tensor`, `Device`, `Module`,
/// `Graph`, `RequestStore`), profiler/comparison hooks, and probe brackets into [`Objects`].
///
/// The device is a service every module instance of the store is lent when it starts. The
/// checkpoint is lent to a model for the call that opens it, and lent on to a kernel of the
/// other module that a load in that call resolves to.
pub(crate) fn tensor_objects(host: TensorHost) -> (Objects, Arc<Mutex<TensorHost>>) {
    let host = Arc::new(Mutex::new(host));
    let mut objects = crate::stats::objects();
    objects.register_backend(CheckpointBackend(Arc::clone(&host)));
    objects.register_backend(TensorBackend(Arc::clone(&host)));
    objects.register_backend_service(DeviceBackend(Arc::clone(&host)), Access::Write);
    objects.register_backend(ModuleBackend(Arc::clone(&host)));
    objects.register_backend(GraphBackend);
    objects.register_service::<dyn Scheduler>(
        Box::new(RequestStoreBackend(Arc::clone(&host))),
        Access::Read,
    );
    objects.set_tracer(TensorTracer);
    objects.set_sanitizer_compare(TensorCompare(Arc::clone(&host)));
    let probe_host = Arc::clone(&host);
    objects.set_probe(move |function, exit| {
        lock(&probe_host).bracket(function, exit);
    });
    (objects, host)
}

struct TensorBackend(Arc<Mutex<TensorHost>>);

impl HostObject for TensorBackend {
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
            5 => {
                let (from,): (u32,) =
                    decode_borrowed(input).map_err(|e| Fault::Trapped(e.to_string()))?;
                handles.borrow(
                    Objects::TENSOR_INTERFACE,
                    &[(handle, Access::Write), (from, Access::Read)],
                )?;
                let mut host = lock(&self.0);
                Ok(reply(host.copy(handles, handle, from)))
            }
            7..=9 => {
                let (axis, send): (u32, u32) =
                    decode_borrowed(input).map_err(|e| Fault::Trapped(e.to_string()))?;
                handles.borrow(
                    Objects::TENSOR_INTERFACE,
                    &[(handle, Access::Write), (send, Access::Read)],
                )?;
                let mut host = lock(&self.0);
                let outcome = match method {
                    7 => reply(
                        axis_of(axis).and_then(|axis| host.all_gather(handles, axis, send, handle)),
                    ),
                    8 => reply(
                        axis_of(axis).and_then(|axis| host.all_to_all(handles, axis, send, handle)),
                    ),
                    _ => reply(
                        axis_of(axis)
                            .and_then(|axis| host.start_all_to_all(handles, axis, send, handle)),
                    ),
                };
                Ok(outcome)
            }
            21 => {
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
                    host.dispatch(handles, axis, (handle, ids, weights))
                })))
            }
            22 => {
                let (axis, sums): (u32, u32) =
                    decode_borrowed(input).map_err(|e| Fault::Trapped(e.to_string()))?;
                handles.borrow(
                    Objects::TENSOR_INTERFACE,
                    &[(handle, Access::Write), (sums, Access::Read)],
                )?;
                let mut host = lock(&self.0);
                Ok(reply(axis_of(axis).and_then(|axis| {
                    host.combine(handles, axis, (sums, handle))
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
            0 => reply(host.tensor_shape(handles, handle)),
            1 => reply(host.tensor_dtype(handles, handle)),
            2 => {
                let (shape,): (Vec<u64>,) = hlse::abi::decode(input)?;
                reply(host.tensor_reshape(handles, handle, &shape))
            }
            3 => {
                let (axis, start, len): (u32, u64, u64) = hlse::abi::decode(input)?;
                reply(host.tensor_narrow(handles, handle, axis, start, len))
            }
            4 => {
                handles.release(handle);
                ok_reply(&())
            }
            5 => {
                let (from,): (u32,) = hlse::abi::decode(input)?;
                reply(host.copy(handles, handle, from))
            }
            6 => {
                let (axis,): (u32,) = hlse::abi::decode(input)?;
                reply(axis_of(axis).and_then(|axis| host.all_reduce(handles, axis, handle)))
            }
            7 => {
                let (axis, send): (u32, u32) = hlse::abi::decode(input)?;
                reply(axis_of(axis).and_then(|axis| host.all_gather(handles, axis, send, handle)))
            }
            8 => {
                let (axis, send): (u32, u32) = hlse::abi::decode(input)?;
                reply(axis_of(axis).and_then(|axis| host.all_to_all(handles, axis, send, handle)))
            }
            9 => {
                let (axis, send): (u32, u32) = hlse::abi::decode(input)?;
                reply(
                    axis_of(axis)
                        .and_then(|axis| host.start_all_to_all(handles, axis, send, handle)),
                )
            }
            10 => {
                let (axis, own, first, count): (u32, u64, u64, u64) = hlse::abi::decode(input)?;
                reply(axis_of(axis).and_then(|axis| {
                    host.start_gather_rows(handles, axis, handle, own, (first, count))
                }))
            }
            11 => {
                let (axis, root): (u32, u32) = hlse::abi::decode(input)?;
                reply(axis_of(axis).and_then(|axis| host.broadcast(handles, axis, handle, root)))
            }
            12 => {
                let (layer, name): (u64, &str) = decode_borrowed(input)?;
                reply(host.context_field(handles, handle, layer, name))
            }
            13 => reply(host.tensor_strides(handles, handle)),
            14 => reply(host.tensor_offset(handles, handle)),
            15 => {
                let (first, second): (u32, u32) = hlse::abi::decode(input)?;
                reply(host.tensor_transpose(handles, handle, first, second))
            }
            16 => {
                let (dims,): (Vec<u32>,) = hlse::abi::decode(input)?;
                reply(host.tensor_permute(handles, handle, &dims))
            }
            17 => {
                let (shape,): (Vec<u64>,) = hlse::abi::decode(input)?;
                reply(host.tensor_broadcast_as(handles, handle, &shape))
            }
            18 => {
                let (element,): (u32,) = hlse::abi::decode(input)?;
                reply(host.tensor_view_as(handles, handle, element))
            }
            19 => reply(host.tensor_read_bytes(handles, handle)),
            20 => {
                let (layer, name): (u64, &str) = decode_borrowed(input)?;
                reply(host.context_pages(handles, handle, layer, name))
            }
            21 => {
                let (axis, ids, weights): (u32, u32, u32) = hlse::abi::decode(input)?;
                reply(
                    axis_of(axis)
                        .and_then(|axis| host.dispatch(handles, axis, (handle, ids, weights))),
                )
            }
            22 => {
                let (axis, sums): (u32, u32) = hlse::abi::decode(input)?;
                reply(axis_of(axis).and_then(|axis| host.combine(handles, axis, (sums, handle))))
            }
            23 => reply(host.content_fields(handles, handle)),
            other => Err(hlse::interface::unknown(self.interface(), other)),
        }
    }
}

struct DeviceBackend(Arc<Mutex<TensorHost>>);

impl HostObject for DeviceBackend {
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
            0 | 1 => {
                let (shape, element): (Vec<u64>, u32) = hlse::abi::decode(input)?;
                reply(host.tensor_temporary(handles, &shape, element))
            }
            2 => {
                let (shape, element, bytes): (Vec<u64>, u32, &[u8]) = decode_borrowed(input)?;
                reply(host.tensor_host(handles, &shape, element, bytes))
            }
            3 => {
                let (source,): (&[u8],) = decode_borrowed(input)?;
                reply(host.compile_module(handles, source))
            }
            4 => {
                let (block, _experts, _top, _intermediate, _hidden): (&str, u32, u32, u32, u32) =
                    decode_borrowed(input)?;
                ok_reply(&host.routed(block))
            }
            5 => {
                let (axis, work): (u32, u32) = hlse::abi::decode(input)?;
                reply(axis_of(axis).and_then(|axis| host.wait(axis, work)))
            }
            6 => reply(crate::modules::kernels::properties()),
            7 => ok_reply(&host.live_rows(handles)),
            8 => {
                let (block,): (&str,) = decode_borrowed(input)?;
                ok_reply(&host.expert_load(handles, block))
            }
            9 => {
                let (axis, name, bytes, local_bytes, fill, pattern): (
                    u32,
                    &str,
                    u64,
                    u64,
                    u32,
                    u32,
                ) = decode_borrowed(input)?;
                reply(host.symmetric(handles, axis, name, (bytes, local_bytes, (fill, pattern))))
            }
            10 => ok_reply(&host.sampling(handles)),
            11 => reply(host.token_history(handles)),
            12 => {
                let (shapes, seed): (Vec<Vec<u64>>, u64) = hlse::abi::decode(input)?;
                reply(host.tensor_normal(handles, &shapes, seed))
            }
            13 => {
                let (started,): (u32,) = hlse::abi::decode(input)?;
                reply(host.finish(started))
            }
            14 => {
                let (axis,): (u32,) = hlse::abi::decode(input)?;
                reply(host.symmetric_ranks(axis))
            }
            15 => reply(ops::compute::loads_modules().map_err(|error| error.to_string())),
            other => Err(hlse::interface::unknown(self.interface(), other)),
        }
    }
}

struct ModuleBackend(Arc<Mutex<TensorHost>>);

impl HostObject for ModuleBackend {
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
            0 => {
                let (grid, arguments): ([u64; 3], Vec<Argument>) =
                    hlse::abi::decode(input).map_err(|e| Fault::Trapped(e.to_string()))?;
                check_operator_arguments(handles, &arguments)?;
                let mut host = lock(&self.0);
                Ok(reply(host.launch_module(handles, handle, grid, &arguments)))
            }
            1 => {
                let (axis, grid, arguments): (u32, [u64; 3], Vec<Argument>) =
                    hlse::abi::decode(input).map_err(|e| Fault::Trapped(e.to_string()))?;
                check_operator_arguments(handles, &arguments)?;
                let mut host = lock(&self.0);
                Ok(reply(host.launch_along(
                    handles,
                    (handle, axis),
                    grid,
                    &arguments,
                )))
            }
            2 => {
                let (grid, arguments): ([u64; 3], Vec<Argument>) =
                    hlse::abi::decode(input).map_err(|e| Fault::Trapped(e.to_string()))?;
                check_operator_arguments(handles, &arguments)?;
                let mut host = lock(&self.0);
                Ok(reply(host.start_module(handles, handle, grid, &arguments)))
            }
            3 => {
                let (axis, grid, arguments): (u32, [u64; 3], Vec<Argument>) =
                    hlse::abi::decode(input).map_err(|e| Fault::Trapped(e.to_string()))?;
                check_operator_arguments(handles, &arguments)?;
                let mut host = lock(&self.0);
                Ok(reply(host.start_along(
                    handles,
                    (handle, axis),
                    grid,
                    &arguments,
                )))
            }
            4 => {
                let (arguments,): (Vec<Argument>,) =
                    hlse::abi::decode(input).map_err(|e| Fault::Trapped(e.to_string()))?;
                check_operator_arguments(handles, &arguments)?;
                let mut host = lock(&self.0);
                Ok(reply(host.plan_module(handles, handle, &arguments)))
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
            0 => {
                let (grid, arguments): ([u64; 3], Vec<Argument>) = hlse::abi::decode(input)?;
                reply(host.launch_module(handles, handle, grid, &arguments))
            }
            1 => {
                let (axis, grid, arguments): (u32, [u64; 3], Vec<Argument>) =
                    hlse::abi::decode(input)?;
                reply(host.launch_along(handles, (handle, axis), grid, &arguments))
            }
            2 => {
                let (grid, arguments): ([u64; 3], Vec<Argument>) = hlse::abi::decode(input)?;
                reply(host.start_module(handles, handle, grid, &arguments))
            }
            3 => {
                let (axis, grid, arguments): (u32, [u64; 3], Vec<Argument>) =
                    hlse::abi::decode(input)?;
                reply(host.start_along(handles, (handle, axis), grid, &arguments))
            }
            4 => {
                let (arguments,): (Vec<Argument>,) = hlse::abi::decode(input)?;
                reply(host.plan_module(handles, handle, &arguments))
            }
            other => Err(hlse::interface::unknown(self.interface(), other)),
        }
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

/// Isolated offline operator-level comparison hook installed via
/// [`Objects::set_sanitizer_compare`], invoked only during diagnostic comparisons or profiling.
struct TensorCompare(Arc<Mutex<TensorHost>>);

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
        lock(&self.0).shadow_bytes(handles, (key, arguments), written)
    }

    fn end_recorded(&mut self, _key: &str, path: &str, shadow: u64) -> Result<(), String> {
        ops::end_call(path, ops::PACKAGE, shadow).map_err(|error| error.to_string())
    }

    fn compares(&mut self, key: &str) -> bool {
        lock(&self.0).compares(key)
    }

    fn lend(
        &mut self,
        handles: &mut Handles<ObjectEntry>,
        call: (&str, &[Argument]),
        (written, clobbered): (&[u32], &[u32]),
    ) -> Result<(), String> {
        lock(&self.0).lend_module(handles, call, (written, clobbered))
    }

    fn restore(
        &mut self,
        handles: &mut Handles<ObjectEntry>,
        written: &[u32],
    ) -> Result<(), String> {
        lock(&self.0).restore_compare(handles, written)
    }

    fn compare(
        &mut self,
        handles: &mut Handles<ObjectEntry>,
        key: &str,
        arguments: &[Argument],
        written: &[u32],
    ) -> Result<(), String> {
        lock(&self.0).compare_call(handles, key, arguments, written)
    }

    fn reruns(&mut self, _key: &str) -> bool {
        lock(&self.0).reruns()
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
        lock(&self.0).rerun_call(handles, key, written, sides)
    }

    fn refuse(
        &mut self,
        handles: &mut Handles<ObjectEntry>,
        key: &str,
        arguments: &[Argument],
        reason: &str,
    ) -> Result<(), String> {
        lock(&self.0).refuse_call(handles, key, arguments, reason)
    }
}
