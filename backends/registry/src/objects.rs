//! Native base objects, and the handle tables of the module instances that name them.
//!
//! Every base call a package makes (`hlse::objects::*`) crosses the single `hlse::object`
//! import with `(handle, interface, method, input)`. [`Objects`] verifies the handle in the
//! calling instance's own `hlse_core::Handles` table (`NoHandle`, `Expired`, `WrongInterface`,
//! `ReadOnly`, `Aliased`) before dispatching to the native [`HostObject`] registered for that
//! handle or interface.

use std::any::Any;
use std::sync::atomic::{AtomicU64, Ordering};

use hlse::abi::Argument;
use hlse::interface::Interface;
use hlse::objects::{Metrics, Module, Tensor};
use hlse::{Error as PackageError, Result as PackageResult};
use hlse_core::{Access, Extent, Fault, Handle, Handles, Lifetime};

/// The identity of an object a handle names, apart from the name (Zircon's kernel object id, the
/// `koid` of `zx_info_handle_basic_t`): every handle that names the object, in the table of any
/// instance, has the same monotonic 64-bit identity while the object lives, and no other object
/// ever receives it (even after this object drops). A handle number means something only in its
/// own instance's table, so what a base keeps of an object it lent (the context a present half
/// names, say) is kept by the object's identity: the handle a call of another instance is lent
/// for the object ([`Objects::reborrow`]) has another number and the same identity.
pub type Koid = u64;

/// Process-wide monotonic non-zero [`Koid`] counter; starts at 1 so `0` is never assigned.
static NEXT_KOID: AtomicU64 = AtomicU64::new(1);

fn next_koid() -> Koid {
    let id = NEXT_KOID.fetch_add(1, Ordering::Relaxed);
    assert_ne!(id, 0, "64-bit Koid counter wrapped");
    id
}

/// One entry held in an instance's [`Handles`] table: an opaque typed payload served by a
/// [`HostObject`], a startup service index into [`Objects`], or a temporarily reborrowed slot.
pub enum ObjectEntry {
    /// A handle-table payload managed by a registered [`HostObject`] (for example `Tensor`,
    /// `Module`, `Runner` graph, `Checkpoint`, `Metrics` series, `Io` connection), paired with
    /// its never-reused monotonic [`Koid`]. Construct via [`ObjectEntry::payload`].
    Payload {
        koid: Koid,
        value: Box<dyn Any + Send>,
    },
    /// The service of the [`Objects`] at this index ([`Objects::register_service`],
    /// [`Objects::register_backend_service`]), which the base lent the instance when it started.
    Service(usize),
    /// What stands in an entry whose object is lent on to another instance's call
    /// ([`Handles::reborrow`]): it names nothing until the object comes back.
    Reborrowed,
}

impl ObjectEntry {
    /// Wraps `value` in a [`Self::Payload`] entry assigned a fresh monotonic [`Koid`].
    pub fn payload<T: Any + Send + 'static>(value: T) -> Self {
        Self::Payload {
            koid: next_koid(),
            value: Box::new(value),
        }
    }

    /// Downcasts a payload entry to `&T`.
    pub fn downcast_ref<T: 'static>(&self) -> Option<&T> {
        match self {
            Self::Payload { value, .. } => value.downcast_ref::<T>(),
            Self::Service(_) | Self::Reborrowed => None,
        }
    }

    /// Downcasts a payload entry to `&mut T`.
    pub fn downcast_mut<T: 'static>(&mut self) -> Option<&mut T> {
        match self {
            Self::Payload { value, .. } => value.downcast_mut::<T>(),
            Self::Service(_) | Self::Reborrowed => None,
        }
    }

    /// Consumes a payload entry and downcasts it to `T`.
    pub fn into_payload<T: 'static>(self) -> Option<T> {
        match self {
            Self::Payload { value, .. } => value.downcast::<T>().ok().map(|boxed| *boxed),
            Self::Service(_) | Self::Reborrowed => None,
        }
    }

    /// The monotonic identity of the object the entry holds, which moves with the entry when the
    /// object is lent on, given back, or transferred to another instance, and is never reused
    /// after drop. `None` for a service or a reborrowed slot.
    pub fn koid(&self) -> Option<Koid> {
        match self {
            Self::Payload { koid, .. } => Some(*koid),
            Self::Service(_) | Self::Reborrowed => None,
        }
    }
}

/// The identity of the object `handle` names in `handles` ([`Koid`]); `None` when it names none
/// the table's instance reaches, or one with no identity ([`ObjectEntry::koid`]).
pub fn koid(handles: &Handles<ObjectEntry>, handle: Handle) -> Option<Koid> {
    let interface = handles.interface_of(handle).ok()?;
    handles.check(handle, interface, Access::Read).ok()?.koid()
}

/// Grouped per-interface handle borrows verified by `hlse_core::Handles::borrow` before a
/// [`HostObject::call`] runs.
pub type HandleBorrows = Vec<(&'static str, Vec<(Handle, Access)>)>;

/// Single native host-object trait serving all nine `hlse::objects` Host APIs, whether as a
/// handle-backed backend or as a standalone `Box<dyn Interface>` service via the blanket
/// implementation below.
pub trait HostObject: Send + 'static {
    /// The interface name (`Interface::NAME`).
    fn interface(&self) -> &'static str;

    /// Receiver access right required for `method` (`Interface::ACCESS`).
    fn access(&self, method: u32) -> Access;

    /// Additional handle borrows that `hlse_core::Handles::borrow` must verify before
    /// invoking [`Self::call`] (e.g. `from`/`send` read handles on `Tensor`, tensor arguments on
    /// `Module::launch`).
    fn extra_borrows(
        &self,
        _handle: Handle,
        _method: u32,
        _input: &[u8],
    ) -> std::result::Result<HandleBorrows, Fault> {
        Ok(Vec::new())
    }

    /// Whether this object's calls do work on the calling instance's behalf, so the wall-clock
    /// time each takes is charged to the deadline of the base's call into the instance, as a
    /// charged service's is ([`Objects::register_charged_service`]).
    fn charged(&self) -> bool {
        false
    }

    /// Executes `method` on `handle` after every handle and access check has passed.
    fn call(
        &mut self,
        handles: &mut Handles<ObjectEntry>,
        handle: Handle,
        method: u32,
        input: &[u8],
    ) -> PackageResult<Vec<u8>>;

    /// Combined borrow-check and dispatch entry point invoked by [`Objects::dispatch_object`]
    /// after receiver existence, interface identity, and receiver access have passed.
    ///
    /// Hot backends (`Tensor`, `Module`, `Device`) override this to decode `input` once, verify
    /// all referenced handles directly against `handles` without heap-allocating [`HandleBorrows`],
    /// and execute in a single pass. The default preserves the two-step `extra_borrows` + `call`
    /// contract for all other host objects.
    fn dispatch(
        &mut self,
        handles: &mut Handles<ObjectEntry>,
        handle: Handle,
        method: u32,
        input: &[u8],
    ) -> std::result::Result<PackageResult<Vec<u8>>, Fault> {
        let extra = self.extra_borrows(handle, method, input)?;
        for (arg_interface, borrows) in extra {
            handles.borrow(arg_interface, &borrows)?;
        }
        Ok(self.call(handles, handle, method, input))
    }
}

impl<I: Interface + ?Sized + Send + 'static> HostObject for Box<I> {
    fn interface(&self) -> &'static str {
        I::NAME
    }

    fn access(&self, method: u32) -> Access {
        I::ACCESS
            .get(method as usize)
            .copied()
            .unwrap_or(Access::Write)
    }

    fn call(
        &mut self,
        _handles: &mut Handles<ObjectEntry>,
        _handle: Handle,
        method: u32,
        input: &[u8],
    ) -> PackageResult<Vec<u8>> {
        I::dispatch(&mut **self, method, input)
    }

    fn dispatch(
        &mut self,
        _handles: &mut Handles<ObjectEntry>,
        _handle: Handle,
        method: u32,
        input: &[u8],
    ) -> std::result::Result<PackageResult<Vec<u8>>, Fault> {
        Ok(I::dispatch(&mut **self, method, input))
    }
}

/// Pure performance-tracing hooks for `hlse::call` kernel dispatches.
///
/// Every operator call resolves solely through registered wasm `Kernel` implementations
/// (`hlse-builtins` or deployment modules); the base never executes operators directly.
pub trait Tracer: Send + 'static {
    /// Marks the start of a registered module kernel call at `key` (`path`).
    fn begin_call(&mut self, _key: &str, _path: &str) -> std::result::Result<(), String> {
        Ok(())
    }

    /// Marks the end of a registered module kernel call at `key` (`path`).
    fn end_call(&mut self, _key: &str, _path: &str) -> std::result::Result<(), String> {
        Ok(())
    }
}

/// Isolated offline operator-level comparison hooks used only by `Sanitizer` / diagnostic
/// forwards, stripped out of the general [`Tracer`] hot path.
pub mod sanitizer {
    use super::{Argument, Handles, ObjectEntry};

    /// Offline operator-level comparison hook for diagnostic forwards and region sizing.
    pub trait CompareHook: Send + 'static {
        /// Whether calls made now are recorded with their comparison output sizing.
        fn records(&mut self) -> bool {
            false
        }

        /// Begins recording the call at `key` over `arguments` writing `written`, before it
        /// runs: the host measures what its comparison of the call would take, and adds what the
        /// call asks of the host while it runs, until [`Self::end_recorded`]. Recorded calls
        /// nest as the calls do.
        fn begin_recorded(
            &mut self,
            _handles: &Handles<ObjectEntry>,
            _key: &str,
            _arguments: &[Argument],
            _written: &[u32],
        ) {
        }

        /// Ends the innermost call [`Self::begin_recorded`] began, resolved at `path`, once it
        /// ran, stating what its comparison would take.
        fn end_recorded(&mut self, _key: &str, _path: &str) -> std::result::Result<(), String> {
            Ok(())
        }

        /// Whether calls at `key` run offline operator-level comparison during diagnostics.
        fn compares(&mut self, _key: &str) -> bool {
            false
        }

        /// Binds comparison shadow outputs in place of `written` before the candidate kernel runs;
        /// `clobbered` tensors are scratch and are not compared.
        fn lend(
            &mut self,
            _handles: &mut Handles<ObjectEntry>,
            (_key, _arguments): (&str, &[Argument]),
            (_written, _clobbered): (&[u32], &[u32]),
        ) -> std::result::Result<(), String> {
            Err("this host does not compare updates".to_owned())
        }

        /// Restores the real tensors at `written` after the candidate kernel finishes.
        fn restore(
            &mut self,
            _handles: &mut Handles<ObjectEntry>,
            _written: &[u32],
        ) -> std::result::Result<(), String> {
            Err("this host does not compare updates".to_owned())
        }

        /// Runs the reference kernel for `key` and compares against the candidate outputs.
        fn compare(
            &mut self,
            _handles: &mut Handles<ObjectEntry>,
            _key: &str,
            _arguments: &[Argument],
            _written: &[u32],
        ) -> std::result::Result<(), String> {
            Err("this host does not compare updates".to_owned())
        }

        /// Whether the reference of a compared call at `key` is the call's own kernel launched
        /// again under the kept generation ([`Self::keep`]).
        fn reruns(&mut self, _key: &str) -> bool {
            false
        }

        /// Switches subsequent module launches between the kept generation (`true`) and the
        /// compared generation (`false`).
        fn keep(&mut self, _kept: bool) -> std::result::Result<(), String> {
            Err("this host does not compare updates".to_owned())
        }

        /// Ends a rerun compared call at `key`, recording a candidate failure or comparing against
        /// the reference outputs at `written`.
        fn rerun(
            &mut self,
            _handles: &mut Handles<ObjectEntry>,
            _key: &str,
            _written: &[u32],
            _sides: (
                std::result::Result<(), String>,
                std::result::Result<(), String>,
            ),
        ) -> std::result::Result<(), String> {
            Err("this host does not compare updates".to_owned())
        }

        /// Runs the reference side for `key` after its candidate failed with `reason`, recording
        /// the refusal so every rank proceeds through the same launches.
        fn refuse(
            &mut self,
            _handles: &mut Handles<ObjectEntry>,
            _key: &str,
            _arguments: &[Argument],
            _reason: &str,
        ) -> std::result::Result<(), String> {
            Err("this host does not compare updates".to_owned())
        }
    }
}

/// Computes the extra tensor handle borrows for `Tensor` multi-handle methods.
pub fn tensor_extra_borrows(
    handle: Handle,
    method: u32,
    input: &[u8],
) -> std::result::Result<HandleBorrows, Fault> {
    match method {
        <dyn Tensor>::COPY_FROM => {
            let (from,): (u32,) =
                hlse::abi::decode(input).map_err(|e| Fault::Trapped(e.to_string()))?;
            Ok(vec![(
                <dyn Tensor as Interface>::NAME,
                vec![(handle, Access::Write), (from, Access::Read)],
            )])
        }
        <dyn Tensor>::ALL_GATHER_INTO
        | <dyn Tensor>::ALL_TO_ALL_INTO
        | <dyn Tensor>::START_ALL_TO_ALL_INTO => {
            let (_axis, send): (u32, u32) =
                hlse::abi::decode(input).map_err(|e| Fault::Trapped(e.to_string()))?;
            Ok(vec![(
                <dyn Tensor as Interface>::NAME,
                vec![(handle, Access::Write), (send, Access::Read)],
            )])
        }
        <dyn Tensor>::DISPATCH => {
            let (_axis, ids, weights): (u32, u32, u32) =
                hlse::abi::decode(input).map_err(|e| Fault::Trapped(e.to_string()))?;
            Ok(vec![(
                <dyn Tensor as Interface>::NAME,
                vec![
                    (handle, Access::Read),
                    (ids, Access::Read),
                    (weights, Access::Read),
                ],
            )])
        }
        <dyn Tensor>::COMBINE_INTO => {
            let (_axis, sums): (u32, u32) =
                hlse::abi::decode(input).map_err(|e| Fault::Trapped(e.to_string()))?;
            Ok(vec![(
                <dyn Tensor as Interface>::NAME,
                vec![(handle, Access::Write), (sums, Access::Read)],
            )])
        }
        _ => Ok(Vec::new()),
    }
}

/// Computes the tensor handle borrows for `Module::launch(grid, arguments)` and its kin.
pub fn module_extra_borrows(
    _handle: Handle,
    method: u32,
    input: &[u8],
) -> std::result::Result<HandleBorrows, Fault> {
    // `launch` and `start` take `(grid, arguments)`, `launch_along` and `start_along` take
    // `(axis, grid, arguments)`, and `plan` takes `(arguments,)`: a plan resolves the tensors its
    // call names as the launch it precedes does.
    let arguments: Vec<Argument> = match method {
        <dyn Module>::LAUNCH | <dyn Module>::START => {
            let (_grid, arguments): ([u64; 3], Vec<Argument>) =
                hlse::abi::decode(input).map_err(|e| Fault::Trapped(e.to_string()))?;
            arguments
        }
        <dyn Module>::LAUNCH_ALONG | <dyn Module>::START_ALONG => {
            let (_axis, _grid, arguments): (u32, [u64; 3], Vec<Argument>) =
                hlse::abi::decode(input).map_err(|e| Fault::Trapped(e.to_string()))?;
            arguments
        }
        <dyn Module>::PLAN => {
            let (arguments,): (Vec<Argument>,) =
                hlse::abi::decode(input).map_err(|e| Fault::Trapped(e.to_string()))?;
            arguments
        }
        _ => return Ok(Vec::new()),
    };
    let borrows: Vec<(Handle, Access)> = arguments
        .iter()
        .filter_map(|arg| match arg {
            Argument::Read(h) => Some((*h, Access::Read)),
            Argument::Write(h) | Argument::Clobber(h) => Some((*h, Access::Write)),
            _ => None,
        })
        .collect();
    if borrows.is_empty() {
        return Ok(Vec::new());
    }
    Ok(vec![(<dyn Tensor as Interface>::NAME, borrows)])
}

/// Stack capacity for the common case of operator calls with at most 16 tensor handles.
pub(crate) const INLINE_BORROWS: usize = 16;

/// Fast interface-name equality that short-circuits on identical `&'static str` constants before
/// falling back to byte comparison.
#[inline]
fn interface_eq(registered: &'static str, candidate: &str) -> bool {
    (std::ptr::eq(registered.as_ptr(), candidate.as_ptr()) && registered.len() == candidate.len())
        || registered == candidate
}

/// Verifies every handle referenced by an operator call `arguments`: tensor reads/writes/clobbers
/// and tensor `Borrow` handles are checked jointly against `TENSOR_INTERFACE` (enforcing
/// `Fault::Aliased` between `Borrow` and `Write`/`Clobber`), and non-tensor `Borrow` handles are
/// checked jointly per interface.
pub fn check_operator_arguments(
    handles: &Handles<ObjectEntry>,
    arguments: &[Argument],
) -> std::result::Result<(), Fault> {
    let mut inline = [(0 as Handle, Access::Read); INLINE_BORROWS];
    let mut count = 0usize;
    let mut overflow: Option<Vec<(Handle, Access)>> = None;
    let mut non_tensor: Vec<(&'static str, Vec<(Handle, Access)>)> = Vec::new();

    for arg in arguments {
        let borrow = match arg {
            Argument::Read(h) => (*h, Access::Read),
            Argument::Write(h) | Argument::Clobber(h) => (*h, Access::Write),
            Argument::Borrow(h) => {
                let iface = handles.interface_of(*h)?;
                if interface_eq(iface, Objects::TENSOR_INTERFACE) {
                    (*h, Access::Read)
                } else {
                    if let Some((_, list)) = non_tensor
                        .iter_mut()
                        .find(|(existing, _)| interface_eq(existing, iface))
                    {
                        list.push((*h, Access::Read));
                    } else {
                        non_tensor.push((iface, vec![(*h, Access::Read)]));
                    }
                    continue;
                }
            }
            _ => continue,
        };
        if let Some(vec) = overflow.as_mut() {
            vec.push(borrow);
        } else if count < INLINE_BORROWS {
            inline[count] = borrow;
            count += 1;
        } else {
            let mut vec = Vec::with_capacity(arguments.len());
            vec.extend_from_slice(&inline);
            vec.push(borrow);
            overflow = Some(vec);
        }
    }

    if let Some(vec) = overflow {
        handles.borrow(<dyn Tensor as Interface>::NAME, &vec)?;
    } else if count > 0 {
        handles.borrow(<dyn Tensor as Interface>::NAME, &inline[..count])?;
    }
    for (iface, borrows) in non_tensor {
        handles.borrow(iface, &borrows)?;
    }
    Ok(())
}

/// A service of the base (the rank's device, the scheduler, metrics, I/O): an object the base
/// lends every module instance of the store when the instance starts, until it ends
/// ([`Lifetime::Mount`]), each in its own table and under a handle of its own.
enum Service {
    /// A standalone [`HostObject`] (including any `Box<dyn Interface>` via the blanket impl).
    Object(Box<dyn HostObject>),
    /// A standalone [`HostObject`] whose wall-clock execution time is charged to the call deadline
    /// ([`Objects::take_charged`]).
    Charged(Box<dyn HostObject>),
    /// The object served by the backend registered in [`Objects::backends`].
    Backend,
}

/// One module instance's handle table, and the handles of the services the base lent it when it
/// started.
#[derive(Default)]
struct CSpace {
    handles: Handles<ObjectEntry>,
    services: Vec<(&'static str, Handle)>,
}

/// The base objects and native [`HostObject`] backends held by one [`crate::Registry`],
/// and the handle table of every module instance of the store.
///
/// Each role registers only the base objects it actually provides, and every call from a package
/// is checked against the handle table of the instance whose code runs: an instance names only
/// what the base lent it, what it made, and the arguments another instance's call lends it, and a
/// number means nothing outside the table of the instance that holds it.
pub struct Objects {
    /// The handle table of every module instance, by the instance's number. Number 0 is the
    /// base's own table, which no module instance reaches; exited slots are reclaimed via
    /// `free_instances` so repeated reinstantiations do not grow `tables` unboundedly.
    tables: Vec<CSpace>,
    /// Freed instance slots (all `> 0`) available for reuse by [`Self::instantiate`].
    free_instances: Vec<usize>,
    /// The number of the instance whose code runs.
    current: usize,
    /// The services, each with the access every instance is lent it with, stored inline in a
    /// compact slice because an instance typically registers only 1–6.
    services: Vec<(&'static str, Access, Service)>,
    /// Built-in [`MetricsBackend`], kept directly on [`Objects`] for zero-indirection clock,
    /// span, observation, and per-instance handle cache updates.
    metrics: Option<crate::stats::MetricsBackend>,
    /// Custom handle-backed host objects, stored in a compact slice so `dispatch_object` can
    /// split-borrow `&mut self.backends` and the current table without removing and reinserting.
    backends: Vec<(&'static str, Box<dyn HostObject>)>,
    tracer: Option<Box<dyn Tracer>>,
    sanitizer_compare: Option<Box<dyn sanitizer::CompareHook>>,
    probe: Option<Box<dyn FnMut(u32, bool) + Send>>,
    /// Epoch ticks the calls of charged services/backends took since the last
    /// [`Objects::take_charged`].
    charged: u64,
}

impl Objects {
    /// An object table seeded with the default `Metrics` service (clock, log, empty series,
    /// discard sink).
    pub(crate) fn with_metrics(metrics: crate::stats::MetricsBackend) -> Self {
        let mut objects = Self::empty();
        let interface = <dyn Metrics as Interface>::NAME;
        objects.metrics = Some(metrics);
        objects.set_service(interface, Access::Write, Service::Backend);
        objects
    }

    /// A completely empty object table with zero capabilities (e.g. for inspecting a module's
    /// registration table).
    pub fn empty() -> Self {
        Self {
            tables: vec![CSpace::default()],
            free_instances: Vec::new(),
            current: 0,
            services: Vec::new(),
            metrics: None,
            backends: Vec::new(),
            tracer: None,
            sanitizer_compare: None,
            probe: None,
            charged: 0,
        }
    }

    /// Opens the handle table of a module instance about to start, lending it every service
    /// until it ends, and returns the instance's number. Services registered after an instance
    /// opened are not lent to it.
    ///
    /// # Errors
    ///
    /// [`Fault::Full`] when the new table cannot name every service.
    pub fn instantiate(&mut self) -> Result<usize, Fault> {
        let mut table = CSpace::default();
        for (index, (interface, access, _)) in self.services.iter().enumerate() {
            let handle = table.handles.lend(
                interface,
                ObjectEntry::Service(index),
                Extent::whole(),
                *access,
                Lifetime::Mount,
            )?;
            table.services.push((interface, handle));
        }
        if let Some(reused) = self.free_instances.pop() {
            self.tables[reused] = table;
            Ok(reused)
        } else {
            self.tables.push(table);
            Ok(self.tables.len() - 1)
        }
    }

    /// Ends the instance `instance`: every handle its table holds ends with it, the services
    /// lent to it among them, and its slot is returned for reuse by subsequent instantiations.
    pub fn exit(&mut self, instance: usize) {
        if instance != 0
            && let Some(table) = self.tables.get_mut(instance)
        {
            *table = CSpace::default();
            if let Some(metrics) = &mut self.metrics {
                metrics.clear_instance(instance);
            }
            if !self.free_instances.contains(&instance) {
                self.free_instances.push(instance);
            }
        }
    }

    /// Makes `instance` the module instance whose code runs: its table is the one every call
    /// from here on is checked against, and what the base lends from here on is lent to it.
    pub fn enter(&mut self, instance: usize) {
        debug_assert!(
            instance < self.tables.len(),
            "no instance {instance} was opened"
        );
        if instance < self.tables.len() {
            self.current = instance;
        }
    }

    /// The number of the instance whose code runs.
    pub fn current(&self) -> usize {
        self.current
    }

    /// The handle under which the base lent the current instance the service of `interface`
    /// when the instance started.
    pub fn startup(&self, interface: &str) -> Option<Handle> {
        self.tables[self.current]
            .services
            .iter()
            .find(|(name, _)| interface_eq(name, interface))
            .map(|(_, handle)| *handle)
    }

    /// Inserts or replaces the service for `interface`. A service that is no backend's replaces
    /// the backend of `interface` too, which would otherwise answer every call of the interface
    /// first ([`Self::dispatch_object`]): a host replaces a service of the table every host
    /// builds on ([`Self::new`]) with its own.
    fn set_service(&mut self, interface: &'static str, access: Access, service: Service) {
        if !matches!(service, Service::Backend) {
            if interface_eq(<dyn Metrics as Interface>::NAME, interface) {
                self.metrics = None;
            }
            self.backends
                .retain(|(name, _)| !interface_eq(name, interface));
        }
        if let Some((_, held, existing)) = self
            .services
            .iter_mut()
            .find(|(name, ..)| interface_eq(name, interface))
        {
            *held = access;
            *existing = service;
        } else {
            self.services.push((interface, access, service));
        }
    }

    /// Inserts or replaces a custom backend for `interface`.
    fn set_backend(&mut self, interface: &'static str, backend: Box<dyn HostObject>) {
        if interface_eq(<dyn Metrics as Interface>::NAME, interface) {
            self.metrics = None;
        }
        if let Some((_, existing)) = self
            .backends
            .iter_mut()
            .find(|(name, _)| interface_eq(name, interface))
        {
            *existing = backend;
        } else {
            self.backends.push((interface, backend));
        }
    }

    /// Overrides the clock source on the built-in `Metrics` service (for example a scheduler step's
    /// frozen instant) while keeping series, sink, log, spans, and observations intact.
    pub fn set_clock(&mut self, clock: impl Fn() -> u64 + Send + 'static) {
        if let Some(metrics) = &mut self.metrics {
            metrics.set_clock(Box::new(clock));
        }
    }

    /// Attaches a closing-span reader (`Metrics::span_field`) to the built-in `Metrics` service.
    pub(crate) fn set_spans(&mut self, spans: Box<dyn Metrics>) {
        if let Some(metrics) = &mut self.metrics {
            metrics.set_spans(spans);
        }
    }

    /// Attaches daemon observation tables (`stats_snapshot`, `fetch_stats`, `fetch_events`,
    /// `events_snapshot`) to the built-in `Metrics` service.
    pub fn set_observation(&mut self, observation: Box<dyn Metrics>) {
        if let Some(metrics) = &mut self.metrics {
            metrics.set_observation(observation);
        }
    }

    /// Registers a standalone native `#[interface]` object as the service of `I::NAME`, which
    /// every module instance of the store opened from now on is lent with `access` until it ends.
    pub fn register_service<I: Interface + ?Sized + Send + 'static>(
        &mut self,
        implementation: Box<I>,
        access: Access,
    ) {
        self.set_service(I::NAME, access, Service::Object(Box::new(implementation)));
    }

    /// Registers a standalone native `#[interface]` object as the service of `I::NAME`, as
    /// [`Self::register_service`] does, whose wall-clock execution time counts against the
    /// deadline of the base's call into the instance ([`crate::Budget::deadline_ms`]).
    pub fn register_charged_service<I: Interface + ?Sized + Send + 'static>(
        &mut self,
        implementation: Box<I>,
        access: Access,
    ) {
        self.set_service(I::NAME, access, Service::Charged(Box::new(implementation)));
    }

    /// The epoch ticks ([`crate::EPOCH_TICK_MS`] each) that calls of charged services
    /// ([`Self::register_charged_service`]) took since the last take, which the caller charges
    /// to the running call's deadline.
    pub(crate) fn take_charged(&mut self) -> u64 {
        std::mem::take(&mut self.charged)
    }

    /// Registers a handle-backed [`HostObject`] for `backend.interface()`.
    pub fn register_backend<B: HostObject>(&mut self, backend: B) {
        let interface = backend.interface();
        self.set_backend(interface, Box::new(backend));
    }

    /// Registers `backend` and its object as the service of its interface, which every module
    /// instance of the store opened from now on is lent with `access` until it ends.
    pub fn register_backend_service<B: HostObject>(&mut self, backend: B, access: Access) {
        let interface = backend.interface();
        self.set_backend(interface, Box::new(backend));
        self.set_service(interface, access, Service::Backend);
    }

    /// Lends the current instance a typed payload under `interface`, the bytes `extent` of it,
    /// with `access` until `term` ends.
    ///
    /// # Errors
    ///
    /// [`Fault::Full`] when the current instance's table is full.
    pub fn lend_payload<T: Send + 'static>(
        &mut self,
        interface: &'static str,
        value: T,
        extent: Extent,
        access: Access,
        term: Lifetime,
    ) -> std::result::Result<Handle, Fault> {
        self.handles_mut()
            .lend(interface, ObjectEntry::payload(value), extent, access, term)
    }

    /// Ends the current instance's right to write `handle`'s object.
    pub fn downgrade(&mut self, handle: Handle) -> std::result::Result<(), Fault> {
        self.handles_mut().downgrade(handle)
    }

    /// Ends every instance's right to write each handle of `interface` it holds until it ends.
    pub fn downgrade_owned(&mut self, interface: &'static str) {
        for table in &mut self.tables {
            table.handles.downgrade_owned(interface);
        }
    }

    /// Ends every handle lent for the completed call, whichever instance it was lent to.
    pub fn end_call(&mut self) {
        for table in &mut self.tables {
            table.handles.end_call();
        }
    }

    /// The tables of the instances `from` and `to`, apart.
    fn cspaces(&mut self, from: usize, to: usize) -> Option<(&mut CSpace, &mut CSpace)> {
        if from == to || from >= self.tables.len() || to >= self.tables.len() {
            return None;
        }
        if from < to {
            let (low, high) = self.tables.split_at_mut(to);
            Some((&mut low[from], &mut high[0]))
        } else {
            let (low, high) = self.tables.split_at_mut(from);
            Some((&mut high[0], &mut low[to]))
        }
    }

    /// Lends on, for a call of the instance `to` that the instance `from` makes, the object
    /// `handle` names in `from`'s table: `from`'s handle stays named and reaches nothing until
    /// [`Objects::inherit`], and `to` is lent the same bytes with `access` for its innermost
    /// call ([`Handles::nest`]). Returns `to`'s handle.
    ///
    /// # Errors
    ///
    /// What [`Handles::reborrow`] refuses of `from`'s handle, or [`Fault::Full`] when `to`'s
    /// table is full, in which case `from`'s handle is as it was.
    pub fn reborrow(
        &mut self,
        from: usize,
        to: usize,
        handle: Handle,
        access: Access,
    ) -> std::result::Result<Handle, Fault> {
        let (caller, callee) = self.cspaces(from, to).ok_or(Fault::NoHandle(handle))?;
        if !callee.handles.can_lend() {
            return Err(Fault::Full);
        }
        let (object, info) = caller
            .handles
            .reborrow(handle, access, ObjectEntry::Reborrowed)?;
        callee
            .handles
            .lend(info.interface, object, info.extent, access, Lifetime::Call)
    }

    /// Gives back to `handle` of the instance `to` the object [`Objects::reborrow`] lent on to
    /// the instance `from` as `there`, taking `there` out of `from`'s table.
    ///
    /// # Errors
    ///
    /// [`Fault::NoHandle`] when `there` names nothing in `from`'s table or `handle` is not lent
    /// on in `to`'s.
    pub fn inherit(
        &mut self,
        from: usize,
        to: usize,
        there: Handle,
        handle: Handle,
    ) -> std::result::Result<(), Fault> {
        let (callee, caller) = self.cspaces(from, to).ok_or(Fault::NoHandle(there))?;
        let info = callee.handles.info(there)?;
        // Validate and reclaim `caller`'s reborrowed slot BEFORE removing `there` from `callee`,
        // so an invalid `handle` leaves `callee` untouched instead of losing the object.
        caller.handles.inherit(handle, ObjectEntry::Reborrowed)?;
        let object = callee.handles.take(there, info.interface)?;
        caller.handles.replace_object(handle, object).map(drop)
    }

    /// Gives the tensor `handle` the instance `from` made (one it holds until it ends) to the
    /// instance `to`, as `to`'s own: the output of a kernel `from` computed for `to`'s call.
    /// Returns `to`'s handle.
    ///
    /// # Errors
    ///
    /// [`Fault::NoHandle`] or [`Fault::Stale`] when `handle` names no tensor `from` made;
    /// [`Fault::Full`] when `to`'s table is full (leaving `from`'s handle intact).
    pub fn transfer(
        &mut self,
        from: usize,
        to: usize,
        handle: Handle,
    ) -> std::result::Result<Handle, Fault> {
        let (callee, caller) = self.cspaces(from, to).ok_or(Fault::NoHandle(handle))?;
        let info = callee.handles.info(handle)?;
        if info.term != Lifetime::Mount || !interface_eq(info.interface, Self::TENSOR_INTERFACE) {
            return Err(Fault::NoHandle(handle));
        }
        if !caller.handles.can_lend() {
            return Err(Fault::Full);
        }
        let object = callee.handles.take(handle, info.interface)?;
        caller.handles.lend(
            info.interface,
            object,
            info.extent,
            info.access,
            Lifetime::Mount,
        )
    }

    /// Installs the performance [`Tracer`] used by `hlse::call`.
    pub fn set_tracer<T: Tracer>(&mut self, tracer: T) {
        self.tracer = Some(Box::new(tracer));
    }

    /// Installs the isolated offline [`sanitizer::CompareHook`] used only during diagnostic
    /// operator comparisons and profile sizing.
    pub fn set_sanitizer_compare<C: sanitizer::CompareHook>(&mut self, compare: C) {
        self.sanitizer_compare = Some(Box::new(compare));
    }

    /// Installs the probe callback invoked by bytecode-instrumented functions (`Module::probed`).
    pub fn set_probe(&mut self, probe: impl FnMut(u32, bool) + Send + 'static) {
        self.probe = Some(Box::new(probe));
    }

    /// The handle table of the instance whose code runs.
    pub fn handles(&self) -> &Handles<ObjectEntry> {
        &self.tables[self.current].handles
    }

    /// Mutable access to the handle table of the instance whose code runs.
    pub fn handles_mut(&mut self) -> &mut Handles<ObjectEntry> {
        &mut self.tables[self.current].handles
    }

    /// Whether a performance [`Tracer`] is installed.
    pub(crate) fn has_tracer(&self) -> bool {
        self.tracer.is_some()
    }

    /// Mutable access to the [`Tracer`], if installed.
    pub(crate) fn tracer_mut(&mut self) -> Option<&mut (dyn Tracer + 'static)> {
        self.tracer.as_deref_mut()
    }

    /// Whether an offline [`sanitizer::CompareHook`] is installed.
    pub(crate) fn has_sanitizer_compare(&self) -> bool {
        self.sanitizer_compare.is_some()
    }

    /// Mutable access to the offline [`sanitizer::CompareHook`], if installed.
    pub(crate) fn sanitizer_compare_mut(
        &mut self,
    ) -> Option<&mut (dyn sanitizer::CompareHook + 'static)> {
        self.sanitizer_compare.as_deref_mut()
    }

    /// Splits borrow of `handles` and `sanitizer_compare` for offline operator comparison.
    pub(crate) fn handles_and_sanitizer_compare(
        &mut self,
    ) -> (
        &mut Handles<ObjectEntry>,
        Option<&mut (dyn sanitizer::CompareHook + 'static)>,
    ) {
        (
            &mut self.tables[self.current].handles,
            self.sanitizer_compare.as_deref_mut(),
        )
    }

    /// Invokes the probe bracket callback if installed.
    pub(crate) fn notify_probe(&mut self, function: u32, exit: bool) {
        if let Some(probe) = self.probe.as_mut() {
            probe(function, exit);
        }
    }

    /// Checks handle existence, interface identity, receiver access, and multi-handle borrows in
    /// the current instance's table, then dispatches `method` on `handle` to the registered
    /// [`HostObject`].
    ///
    /// Returns `Err(Fault)` for any boundary violation (before invoking the host object), or
    /// `Ok(PackageResult<Vec<u8>>)` for the native implementation's reply.
    pub fn dispatch_object(
        &mut self,
        handle: Handle,
        interface: &str,
        method: u32,
        input: &[u8],
    ) -> std::result::Result<PackageResult<Vec<u8>>, Fault> {
        let resolved = handle;
        let handles = &mut self.tables[self.current].handles;

        let found_interface = handles.interface_of(resolved)?;
        if !interface_eq(found_interface, interface) {
            return Err(Fault::WrongInterface {
                handle: resolved,
                expected: interface.to_owned(),
                found: found_interface.to_owned(),
            });
        }

        // Built-in `Metrics` backend path (zero indirection for per-instance handle cache).
        let current = self.current;
        if interface_eq(<dyn Metrics as Interface>::NAME, found_interface)
            && let Some(metrics) = &mut self.metrics
        {
            let required = metrics.access(method);
            let charged = metrics.charged();
            handles.check(resolved, found_interface, required)?;
            if charged {
                let entered = crate::current_epoch_acquire();
                let reply =
                    Ok(metrics.call_for_instance(current, handles, resolved, method, input));
                self.charged += crate::current_epoch_acquire().saturating_sub(entered);
                return reply;
            }
            return Ok(metrics.call_for_instance(current, handles, resolved, method, input));
        }

        // Custom handle-backed host-object path: `found_interface` is `'static`, so `self.backends`
        // and `self.handles` split-borrow disjointly with zero remove/reinsert churn.
        if let Some((_, backend)) = self
            .backends
            .iter_mut()
            .find(|(name, _)| interface_eq(name, found_interface))
        {
            let required = backend.access(method);
            let charged = backend.charged();
            handles.check(resolved, found_interface, required)?;
            if charged {
                let entered = crate::current_epoch_acquire();
                let reply = backend.dispatch(handles, resolved, method, input);
                self.charged += crate::current_epoch_acquire().saturating_sub(entered);
                return reply;
            }
            return backend.dispatch(handles, resolved, method, input);
        }

        // Standalone service path (`Box<dyn Interface>` via blanket `HostObject` impl).
        let index = match handles.check(resolved, found_interface, Access::Read)? {
            ObjectEntry::Service(index) => *index,
            ObjectEntry::Payload { .. } | ObjectEntry::Reborrowed => {
                return Err(Fault::WrongInterface {
                    handle: resolved,
                    expected: interface.to_owned(),
                    found: found_interface.to_owned(),
                });
            }
        };
        let (required, charged) = match self.services.get(index) {
            Some((_, _, Service::Object(object))) => (object.access(method), object.charged()),
            Some((_, _, Service::Charged(object))) => (object.access(method), true),
            _ => return Err(Fault::NoHandle(resolved)),
        };
        if required != Access::Read {
            handles.check(resolved, found_interface, required)?;
        }
        let object = match self.services.get_mut(index) {
            Some((_, _, Service::Object(object) | Service::Charged(object))) => &mut **object,
            _ => return Err(Fault::NoHandle(resolved)),
        };
        if charged {
            let entered = crate::current_epoch_acquire();
            let reply = object.dispatch(handles, resolved, method, input);
            self.charged += crate::current_epoch_acquire().saturating_sub(entered);
            reply
        } else {
            object.dispatch(handles, resolved, method, input)
        }
    }

    /// Reference to the `Module` interface name, for embedders checking module handles.
    pub const MODULE_INTERFACE: &'static str = <dyn Module as Interface>::NAME;

    /// Reference to the `Tensor` interface name.
    pub const TENSOR_INTERFACE: &'static str = <dyn Tensor as Interface>::NAME;
}

/// Decodes a postcard boundary payload borrowing `&'de str` / `&'de [u8]` directly from `bytes`
/// without heap-allocating owned copies.
pub fn decode_borrowed<'de, T: serde::Deserialize<'de>>(bytes: &'de [u8]) -> PackageResult<T> {
    postcard::from_bytes(bytes)
        .map_err(|error| PackageError::new(format!("decoding a message: {error}")))
}

/// Helper to wrap a `PackageResult<T>` reply using `hlse::interface::output`.
pub fn ok_reply<T: serde::Serialize>(value: &T) -> PackageResult<Vec<u8>> {
    hlse::interface::output(value)
}

/// Helper to convert a `Result<T, String>` into `PackageResult<Vec<u8>>`.
pub fn reply<T: serde::Serialize>(value: std::result::Result<T, String>) -> PackageResult<Vec<u8>> {
    let value = value.map_err(PackageError::new)?;
    hlse::interface::output(&value)
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use super::*;
    use crate::stats::{Discard, MetricsBackend, Unread};
    use hlse_core::handles;

    struct CounterBackend {
        calls: u32,
    }

    impl HostObject for CounterBackend {
        fn interface(&self) -> &'static str {
            Objects::TENSOR_INTERFACE
        }

        fn access(&self, method: u32) -> Access {
            if method == 0 {
                Access::Read
            } else {
                Access::Write
            }
        }

        fn call(
            &mut self,
            handles: &mut Handles<ObjectEntry>,
            handle: Handle,
            method: u32,
            _input: &[u8],
        ) -> PackageResult<Vec<u8>> {
            self.calls += 1;
            let value = handles
                .check(handle, self.interface(), Access::Read)
                .ok()
                .and_then(ObjectEntry::downcast_ref::<u32>)
                .copied()
                .unwrap_or(0);
            if method == 1
                && let Ok(entry) = handles.check_mut(handle, self.interface(), Access::Write)
                && let Some(slot) = entry.downcast_mut::<u32>()
            {
                *slot = value + self.calls;
            }
            ok_reply(&(value, self.calls))
        }
    }

    #[test]
    fn backend_dispatch_reuses_registered_backend_without_removal() {
        let mut objects = Objects::empty();
        objects.register_backend(CounterBackend { calls: 0 });
        let handle = objects
            .lend_payload(
                Objects::TENSOR_INTERFACE,
                10u32,
                Extent::whole(),
                Access::Write,
                Lifetime::Mount,
            )
            .unwrap();

        let first = objects
            .dispatch_object(handle, Objects::TENSOR_INTERFACE, 1, &[])
            .unwrap()
            .unwrap();
        let second = objects
            .dispatch_object(handle, Objects::TENSOR_INTERFACE, 0, &[])
            .unwrap()
            .unwrap();

        let (v1, c1): (u32, u32) = hlse::abi::decode(&first[1..]).unwrap();
        let (v2, c2): (u32, u32) = hlse::abi::decode(&second[1..]).unwrap();
        assert_eq!((v1, c1), (10, 1));
        assert_eq!((v2, c2), (11, 2));

        // Replacing an existing backend preserves single-entry overwrite semantics.
        objects.register_backend(CounterBackend { calls: 100 });
        let third = objects
            .dispatch_object(handle, Objects::TENSOR_INTERFACE, 0, &[])
            .unwrap()
            .unwrap();
        let (v3, c3): (u32, u32) = hlse::abi::decode(&third[1..]).unwrap();
        assert_eq!((v3, c3), (11, 101));
    }

    /// The value the payload `handle` names in the current instance's table, read through the
    /// boundary's dispatch.
    fn read(objects: &mut Objects, handle: Handle) -> std::result::Result<u32, Fault> {
        let reply = objects.dispatch_object(handle, Objects::TENSOR_INTERFACE, 0, &[])?;
        let (value, _calls): (u32, u32) = hlse::abi::decode(&reply.unwrap()[1..]).unwrap();
        Ok(value)
    }

    /// Lends the current instance `value` as a tensor of `bytes` with `access` until `term` ends.
    fn lend(
        objects: &mut Objects,
        value: u32,
        bytes: Extent,
        access: Access,
        term: Lifetime,
    ) -> Handle {
        objects
            .lend_payload(Objects::TENSOR_INTERFACE, value, bytes, access, term)
            .expect("the table has room")
    }

    #[test]
    fn an_instance_reaches_only_what_its_own_table_names() {
        let mut objects = Objects::empty();
        objects.register_backend(CounterBackend { calls: 0 });
        let first = objects.instantiate().unwrap();
        let second = objects.instantiate().unwrap();

        objects.enter(first);
        let lent = lend(
            &mut objects,
            10,
            Extent::whole(),
            Access::Write,
            Lifetime::Mount,
        );

        // The number names nothing in the other instance's table ...
        objects.enter(second);
        assert_eq!(read(&mut objects, lent), Err(Fault::NoHandle(lent)));

        // ... until that table names an object of its own by it, which is all it reaches there.
        let own = lend(
            &mut objects,
            20,
            Extent::whole(),
            Access::Write,
            Lifetime::Mount,
        );
        assert_eq!(own, lent);
        assert_eq!(read(&mut objects, own), Ok(20));

        objects.enter(first);
        assert_eq!(read(&mut objects, lent), Ok(10));
    }

    #[test]
    fn an_object_lent_on_to_another_instance_keeps_its_identity() {
        let mut objects = Objects::empty();
        objects.register_backend(CounterBackend { calls: 0 });
        let caller = objects.instantiate().unwrap();
        let callee = objects.instantiate().unwrap();

        objects.enter(caller);
        let lent = lend(
            &mut objects,
            10,
            Extent::whole(),
            Access::Write,
            Lifetime::Mount,
        );
        let other = lend(
            &mut objects,
            20,
            Extent::whole(),
            Access::Write,
            Lifetime::Mount,
        );
        let identity = koid(objects.handles(), lent).expect("a payload has an identity");
        assert_ne!(koid(objects.handles(), other), Some(identity));

        // The callee's handle, in the callee's own table, names the same object.
        objects.enter(callee);
        let there = objects
            .reborrow(caller, callee, lent, Access::Write)
            .unwrap();
        assert_eq!(koid(objects.handles(), there), Some(identity));
        objects.enter(caller);
        assert_eq!(koid(objects.handles(), lent), None);

        objects.inherit(callee, caller, there, lent).unwrap();
        assert_eq!(koid(objects.handles(), lent), Some(identity));
    }

    #[test]
    fn koid_is_monotonic_never_reused_after_drop_and_supports_zst_payloads() {
        let mut seen = std::collections::HashSet::new();
        let mut prev: Koid = 0;
        for i in 0..64_u64 {
            let entry = ObjectEntry::payload(i);
            let id = entry.koid().expect("non-ZST payload has koid");
            assert!(id > prev, "koid must strictly increase: {id} <= {prev}");
            assert!(seen.insert(id), "koid reused: {id}");
            prev = id;
            drop(entry);
        }

        let zst_a = ObjectEntry::payload(());
        let zst_b = ObjectEntry::payload(());
        let id_a = zst_a.koid().expect("ZST payload receives a distinct koid");
        let id_b = zst_b.koid().expect("ZST payload receives a distinct koid");
        assert!(id_a > prev);
        assert!(id_b > id_a);
        assert_eq!(ObjectEntry::Service(0).koid(), None);
        assert_eq!(ObjectEntry::Reborrowed.koid(), None);
    }

    #[test]
    fn a_handle_whose_term_ended_is_refused_as_stale() {
        let mut objects = Objects::empty();
        objects.register_backend(CounterBackend { calls: 0 });
        let instance = objects.instantiate().unwrap();
        objects.enter(instance);

        let lent = lend(
            &mut objects,
            10,
            Extent::whole(),
            Access::Read,
            Lifetime::Call,
        );
        assert_eq!(read(&mut objects, lent), Ok(10));
        objects.end_call();
        assert_eq!(read(&mut objects, lent), Err(Fault::Stale(lent)));

        // The slot names the next object under another generation, and the ended handle stays
        // refused as stale rather than reaching it.
        let next = lend(
            &mut objects,
            20,
            Extent::whole(),
            Access::Read,
            Lifetime::Call,
        );
        assert_ne!(next, lent);
        assert_eq!(next & handles::MAX_NUMBER, lent & handles::MAX_NUMBER);
        assert_eq!(read(&mut objects, next), Ok(20));
        assert_eq!(read(&mut objects, lent), Err(Fault::Stale(lent)));
    }

    #[test]
    fn no_handle_is_0_and_services_are_lent_when_an_instance_starts() {
        const METRICS: &str = <dyn Metrics as Interface>::NAME;
        let mut objects =
            Objects::with_metrics(MetricsBackend::new(Arc::new(Unread), Arc::new(Discard)));
        objects.register_backend(CounterBackend { calls: 0 });
        let first = objects.instantiate().unwrap();
        let second = objects.instantiate().unwrap();

        for instance in [first, second] {
            objects.enter(instance);
            let metrics = objects
                .startup(METRICS)
                .expect("metrics is lent to every instance when it starts");
            assert_ne!(metrics, 0);
            let lent: Vec<Handle> = (0..64)
                .map(|value| {
                    lend(
                        &mut objects,
                        value,
                        Extent::whole(),
                        Access::Read,
                        Lifetime::Call,
                    )
                })
                .collect();
            assert!(!lent.contains(&0));
            assert_eq!(read(&mut objects, 0), Err(Fault::NoHandle(0)));
            objects.end_call();
        }

        // The services lent to an instance end with it.
        objects.enter(first);
        let metrics = objects.startup(METRICS).unwrap();
        objects.exit(first);
        assert_eq!(objects.startup(METRICS), None);
        assert!(objects.handles().info(metrics).is_err());
    }

    #[test]
    fn check_operator_arguments_handles_inline_and_overflow_counts() {
        let mut objects = Objects::empty();
        let mut args = Vec::new();
        for i in 0..20u32 {
            let h = objects
                .lend_payload(
                    Objects::TENSOR_INTERFACE,
                    i,
                    Extent::whole(),
                    Access::Read,
                    Lifetime::Mount,
                )
                .unwrap();
            args.push(Argument::Read(h));
        }
        assert_eq!(
            check_operator_arguments(objects.handles(), &args[..4]),
            Ok(())
        );
        assert_eq!(check_operator_arguments(objects.handles(), &args), Ok(()));

        // Write-aliasing a read-only handle faults past the inline stack threshold too.
        args[18] = Argument::Write(match args[0] {
            Argument::Read(h) => h,
            _ => unreachable!(),
        });
        assert!(matches!(
            check_operator_arguments(objects.handles(), &args),
            Err(Fault::ReadOnly(_))
        ));
    }

    #[test]
    fn decode_borrowed_reads_str_and_byte_slices_without_copying() {
        let payload = [1u8, 2, 3, 4, 5];
        let encoded =
            hlse::abi::encode(&(42u32, "metric_name", &payload[..], 3.5f64)).expect("encode tuple");
        let (id, name, bytes, val): (u32, &str, &[u8], f64) =
            decode_borrowed(&encoded).expect("zero-copy decode");
        assert_eq!(id, 42);
        assert_eq!(name, "metric_name");
        assert_eq!(bytes, &payload);
        assert_eq!(val, 3.5);
    }

    #[test]
    fn single_pass_dispatch_enforces_receiver_and_extra_borrows() {
        struct SinglePassCopy {
            decodes: u32,
        }

        impl HostObject for SinglePassCopy {
            fn interface(&self) -> &'static str {
                Objects::TENSOR_INTERFACE
            }

            fn access(&self, _method: u32) -> Access {
                Access::Write
            }

            fn call(
                &mut self,
                _handles: &mut Handles<ObjectEntry>,
                _handle: Handle,
                _method: u32,
                _input: &[u8],
            ) -> PackageResult<Vec<u8>> {
                unreachable!("single-pass dispatch overrides call")
            }

            fn dispatch(
                &mut self,
                handles: &mut Handles<ObjectEntry>,
                handle: Handle,
                _method: u32,
                input: &[u8],
            ) -> std::result::Result<PackageResult<Vec<u8>>, Fault> {
                let (src,): (u32,) =
                    decode_borrowed(input).map_err(|e| Fault::Trapped(e.to_string()))?;
                self.decodes += 1;
                handles.borrow(
                    Objects::TENSOR_INTERFACE,
                    &[(handle, Access::Write), (src, Access::Read)],
                )?;
                Ok(ok_reply(&self.decodes))
            }
        }

        let mut objects = Objects::empty();
        objects.register_backend(SinglePassCopy { decodes: 0 });
        let dst = objects
            .lend_payload(
                Objects::TENSOR_INTERFACE,
                1u32,
                Extent::whole(),
                Access::Write,
                Lifetime::Mount,
            )
            .unwrap();
        let src = objects
            .lend_payload(
                Objects::TENSOR_INTERFACE,
                2u32,
                Extent::whole(),
                Access::Read,
                Lifetime::Mount,
            )
            .unwrap();

        // Read-only receiver is rejected before dispatch runs.
        let ro = objects
            .dispatch_object(
                src,
                Objects::TENSOR_INTERFACE,
                5,
                &hlse::abi::encode(&(dst,)).unwrap(),
            )
            .expect_err("read-only receiver must fault");
        assert!(matches!(ro, Fault::ReadOnly(_)), "{ro:?}");

        // Aliasing dst as src is rejected inside single-pass dispatch.
        let aliased = objects
            .dispatch_object(
                dst,
                Objects::TENSOR_INTERFACE,
                5,
                &hlse::abi::encode(&(dst,)).unwrap(),
            )
            .expect_err("aliased copy must fault");
        assert!(matches!(aliased, Fault::Aliased(_)), "{aliased:?}");

        // Valid copy decodes once and succeeds.
        let reply = objects
            .dispatch_object(
                dst,
                Objects::TENSOR_INTERFACE,
                5,
                &hlse::abi::encode(&(src,)).unwrap(),
            )
            .expect("valid copy")
            .expect("ok reply");
        let decodes: u32 = hlse::abi::decode(&reply[1..]).unwrap();
        assert_eq!(decodes, 2); // 1 from aliased check + 1 from valid call; 0 from ro receiver
    }
}
