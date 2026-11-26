//! Native base objects, and the handle tables of the module instances that name them.
//!
//! Every base call a package makes (`evoserve::objects::*`) crosses the single `evoserve::object`
//! import with `(handle, interface, method, input)`. [`Objects`] verifies the handle in the
//! calling instance's own `evoserve_core::Handles` table (`NoHandle`, `Expired`,
//! `WrongInterface`, `ReadOnly`, `Aliased`) before dispatching to the native implementation
//! registered for that handle or interface.

use std::any::Any;
use std::sync::Arc;

use evoserve::abi::Argument;
use evoserve::interface::Interface;
use evoserve::objects::{ClockObject, LogObject, ModuleObject, TensorObject};
use evoserve::{Error as PackageError, Result as PackageResult};
use evoserve_core::{Access, Extent, Fault, Handle, Handles, Term};

/// A native implementation of one `#[interface]` trait stored directly in `Handles`.
pub trait NativeObject: Send + 'static {
    /// The interface name (`Interface::NAME`).
    fn interface(&self) -> &'static str;

    /// The access right required on the receiver handle for `method` (`Interface::ACCESS`).
    fn access(&self, method: u32) -> Access;

    /// Dispatches `method` on `input` after handle checks have passed.
    fn dispatch(&mut self, method: u32, input: &[u8]) -> PackageResult<Vec<u8>>;
}

/// Adapts any `Box<dyn I>` where `I: Interface` into a [`NativeObject`].
pub struct RegisteredObject<I: Interface + ?Sized + Send + 'static>(Box<I>);

impl<I: Interface + ?Sized + Send + 'static> RegisteredObject<I> {
    /// Wraps `implementation` for registration in [`Objects`].
    pub fn new(implementation: Box<I>) -> Self {
        Self(implementation)
    }
}

impl<I: Interface + ?Sized + Send + 'static> NativeObject for RegisteredObject<I> {
    fn interface(&self) -> &'static str {
        I::NAME
    }

    fn access(&self, method: u32) -> Access {
        I::ACCESS
            .get(method as usize)
            .copied()
            .unwrap_or(Access::Write)
    }

    fn dispatch(&mut self, method: u32, input: &[u8]) -> PackageResult<Vec<u8>> {
        I::dispatch(&mut *self.0, method, input)
    }
}

// NAME-PENDING: Koid
/// The identity of an object a handle names, apart from the name (Zircon's kernel object id, the
/// `koid` of `zx_info_handle_basic_t`): every handle that names the object, in the table of any
/// instance, has the same while the object lives, and no other live object has it. A number
/// means something only in its own instance's table, so what a base keeps of an object it lent
/// (the context a present half names, say) is kept by the object's identity: the handle a call
/// of another instance is lent for the object ([`Objects::reborrow`]) has another number and
/// the same identity.
pub type Koid = usize;

/// One entry held in an instance's [`Handles`] table: a standalone [`NativeObject`], an opaque
/// typed payload served by an [`InterfaceBackend`], or a service of the [`Objects`].
pub enum ObjectEntry {
    /// A standalone native `#[interface]` object (e.g. `Queue`, `RequestStore`, `Log`, `Clock`).
    Object(Box<dyn NativeObject>),
    /// A handle-table payload managed by a registered [`InterfaceBackend`] (e.g. `Tensor`,
    /// `Module`, `Graph`, `Checkpoint`, `Series`).
    Payload(Box<dyn Any + Send>),
    /// The service of the [`Objects`] at this index ([`Objects::register_service`],
    /// [`Objects::register_backend_service`]), which the base lent the instance when it started.
    Service(usize),
    /// What stands in an entry whose object is lent on to another instance's call
    /// ([`Handles::reborrow`]): it names nothing until the object comes back.
    Reborrowed,
}

impl ObjectEntry {
    /// Downcasts a payload entry to `&T`.
    pub fn downcast_ref<T: 'static>(&self) -> Option<&T> {
        match self {
            Self::Payload(payload) => payload.downcast_ref::<T>(),
            Self::Object(_) | Self::Service(_) | Self::Reborrowed => None,
        }
    }

    /// Downcasts a payload entry to `&mut T`.
    pub fn downcast_mut<T: 'static>(&mut self) -> Option<&mut T> {
        match self {
            Self::Payload(payload) => payload.downcast_mut::<T>(),
            Self::Object(_) | Self::Service(_) | Self::Reborrowed => None,
        }
    }

    /// Consumes a payload entry and downcasts it to `T`.
    pub fn into_payload<T: 'static>(self) -> Option<T> {
        match self {
            Self::Payload(payload) => payload.downcast::<T>().ok().map(|boxed| *boxed),
            Self::Object(_) | Self::Service(_) | Self::Reborrowed => None,
        }
    }

    /// The identity of the object the entry holds: the address of its boxed object or payload,
    /// which moves with the box when the object is lent on, given back or given to another
    /// instance, and which no other live allocation has. `None` for a service, an entry whose
    /// object is lent on, and an object of no bytes, whose box has no address of its own.
    pub fn koid(&self) -> Option<Koid> {
        match self {
            Self::Payload(payload) => address(&**payload),
            Self::Object(object) => address(&**object),
            Self::Service(_) | Self::Reborrowed => None,
        }
    }
}

/// The address of a boxed object of at least one byte.
fn address<T: ?Sized>(object: &T) -> Option<Koid> {
    (std::mem::size_of_val(object) != 0).then(|| std::ptr::from_ref(object).cast::<()>() as Koid)
}

/// The identity of the object `handle` names in `handles` ([`Koid`]); `None` when it names none
/// the table's instance reaches, or one with no identity ([`ObjectEntry::koid`]).
pub fn koid(handles: &Handles<ObjectEntry>, handle: Handle) -> Option<Koid> {
    let interface = handles.interface_of(handle).ok()?;
    handles.check(handle, interface, Access::Read).ok()?.koid()
}

/// Grouped per-interface handle borrows verified by `evoserve_core::Handles::borrow` before an
/// [`InterfaceBackend::call`] runs.
pub type HandleBorrows = Vec<(&'static str, Vec<(Handle, Access)>)>;

/// A native backend serving a handle-backed base-object interface (e.g. `"Tensor"`, `"Module"`,
/// `"Device"`, `"Checkpoint"`, `"Graph"`, `"Series"`, `"RunnerHost"`).
pub trait InterfaceBackend: Send + 'static {
    /// The interface name (`Interface::NAME`).
    fn interface(&self) -> &'static str;

    /// Receiver access right for `method` (`Interface::ACCESS`).
    fn access(&self, method: u32) -> Access;

    /// Additional handle borrows that `evoserve_core::Handles::borrow` must verify before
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

    /// Whether the backend's calls do work on the calling instance's behalf, so the wall-clock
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
    /// contract for all other backends.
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

/// Profiler and paired update shadow-comparison hooks for `evoserve::call`.
///
/// Every operator call resolves solely through registered wasm `Kernel` implementations
/// (`evoserve-builtins` or deployment modules); the base never executes operators directly.
pub trait OperatorBackend: Send + 'static {
    /// Marks the start of a registered module kernel call at `key` (`path`).
    fn begin_call(&mut self, _key: &str, _path: &str) -> std::result::Result<(), String> {
        Ok(())
    }

    /// Marks the end of a registered module kernel call at `key` (`path`).
    fn end_call(&mut self, _key: &str, _path: &str) -> std::result::Result<(), String> {
        Ok(())
    }

    /// Whether calls at `key` run paired shadow comparison during an update.
    fn compares(&mut self, _key: &str) -> bool {
        false
    }

    /// Binds shadow outputs in place of `written`, every tensor the call may write, before the
    /// candidate side runs; `clobbered`, those among them the call overwrites as scratch, are
    /// no part of its result and are not compared.
    fn lend(
        &mut self,
        _handles: &mut Handles<ObjectEntry>,
        (_written, _clobbered): (&[u32], &[u32]),
    ) -> std::result::Result<(), String> {
        Err("this host does not compare updates".to_owned())
    }

    /// Restores the real tensors at `written` after the candidate side finishes.
    fn restore(
        &mut self,
        _handles: &mut Handles<ObjectEntry>,
        _written: &[u32],
    ) -> std::result::Result<(), String> {
        Err("this host does not compare updates".to_owned())
    }

    /// Runs the reference side for `key` and compares against the candidate shadow outputs.
    fn compare(
        &mut self,
        _handles: &mut Handles<ObjectEntry>,
        _key: &str,
        _arguments: &[Argument],
        _written: &[u32],
    ) -> std::result::Result<(), String> {
        Err("this host does not compare updates".to_owned())
    }

    /// Whether the reference of a compared call at `key` is the call's own kernel launched again
    /// over the real tensors under the kept generation ([`OperatorBackend::keep`]): the compared
    /// generation keeps the model and replaces the modules its kernels compile. Otherwise the
    /// reference is the replaced model's kernel, which [`OperatorBackend::compare`] runs.
    fn reruns(&mut self, _key: &str) -> bool {
        false
    }

    /// Makes the launches from now on compute under the kept generation (`true`), or under the
    /// compared generation again (`false`): what a reference the instance runs again is
    /// launched within.
    fn keep(&mut self, _kept: bool) -> std::result::Result<(), String> {
        Err("this host does not compare updates".to_owned())
    }

    /// Ends the compared call at `key` whose reference the instance ran again
    /// ([`OperatorBackend::reruns`]): `sides` are what its candidate and its reference returned.
    /// A candidate that failed is recorded as the diagnostic forward's refusal, and one that ran is
    /// compared with what the reference wrote at `written`.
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

    /// Runs the reference side for `key` after its candidate failed with `reason` (its lend, its
    /// launch or the restore of the tensors lent to it), and records the failure as the paired
    /// forward's refusal: the forward goes on with the reference's tensors, so it makes the same
    /// launches on every rank and the update is refused once it ended.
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

/// The base's clock ([`crate::clock`]), which every host lends.
struct BaseClock;

impl ClockObject for BaseClock {
    fn now(&self) -> u64 {
        crate::clock::now()
    }
}

/// The log every host lends: a package's records go to the process's log under the target
/// `evoserve::package`, at the level the package stated (`evoserve::abi::Level`).
struct PackageLog;

impl LogObject for PackageLog {
    fn log(&mut self, level: u32, message: &str) {
        match level {
            0 => tracing::error!(target: "evoserve::package", "{message}"),
            1 => tracing::warn!(target: "evoserve::package", "{message}"),
            2 => tracing::info!(target: "evoserve::package", "{message}"),
            _ => tracing::debug!(target: "evoserve::package", "{message}"),
        }
    }
}

/// Computes the extra tensor handle borrows for `TensorObject` multi-handle methods.
pub fn tensor_extra_borrows(
    handle: Handle,
    method: u32,
    input: &[u8],
) -> std::result::Result<HandleBorrows, Fault> {
    match method {
        // copy_from(&mut self, from: u32)
        5 => {
            let (from,): (u32,) =
                evoserve::abi::decode(input).map_err(|e| Fault::Trapped(e.to_string()))?;
            Ok(vec![(
                <dyn TensorObject as Interface>::NAME,
                vec![(handle, Access::Write), (from, Access::Read)],
            )])
        }
        // all_gather_into(&mut self, axis: u32, send: u32)
        // all_to_all_into(&mut self, axis: u32, send: u32)
        // start_all_to_all_into(&mut self, axis: u32, send: u32)
        7..=9 => {
            let (_axis, send): (u32, u32) =
                evoserve::abi::decode(input).map_err(|e| Fault::Trapped(e.to_string()))?;
            Ok(vec![(
                <dyn TensorObject as Interface>::NAME,
                vec![(handle, Access::Write), (send, Access::Read)],
            )])
        }
        // dispatch(&self, axis: u32, ids: u32, weights: u32)
        21 => {
            let (_axis, ids, weights): (u32, u32, u32) =
                evoserve::abi::decode(input).map_err(|e| Fault::Trapped(e.to_string()))?;
            Ok(vec![(
                <dyn TensorObject as Interface>::NAME,
                vec![
                    (handle, Access::Read),
                    (ids, Access::Read),
                    (weights, Access::Read),
                ],
            )])
        }
        // combine_into(&mut self, axis: u32, sums: u32)
        22 => {
            let (_axis, sums): (u32, u32) =
                evoserve::abi::decode(input).map_err(|e| Fault::Trapped(e.to_string()))?;
            Ok(vec![(
                <dyn TensorObject as Interface>::NAME,
                vec![(handle, Access::Write), (sums, Access::Read)],
            )])
        }
        _ => Ok(Vec::new()),
    }
}

/// Computes the tensor handle borrows for `ModuleObject::launch(grid, arguments)` and its kin.
pub fn module_extra_borrows(
    _handle: Handle,
    method: u32,
    input: &[u8],
) -> std::result::Result<HandleBorrows, Fault> {
    // `launch` (0) and `start` (2) take `(grid, arguments)`, `launch_along` (1)
    // `(axis, grid, arguments)`.
    let arguments: Vec<Argument> = match method {
        0 | 2 => {
            let (_grid, arguments): ([u64; 3], Vec<Argument>) =
                evoserve::abi::decode(input).map_err(|e| Fault::Trapped(e.to_string()))?;
            arguments
        }
        1 => {
            let (_axis, _grid, arguments): (u32, [u64; 3], Vec<Argument>) =
                evoserve::abi::decode(input).map_err(|e| Fault::Trapped(e.to_string()))?;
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
    Ok(vec![(<dyn TensorObject as Interface>::NAME, borrows)])
}

/// Stack capacity for the common case of operator calls with at most 16 tensor handles.
const INLINE_BORROWS: usize = 16;

/// Fast interface-name equality that short-circuits on identical `&'static str` constants before
/// falling back to byte comparison.
#[inline]
fn interface_eq(registered: &'static str, candidate: &str) -> bool {
    (std::ptr::eq(registered.as_ptr(), candidate.as_ptr()) && registered.len() == candidate.len())
        || registered == candidate
}

/// Verifies every tensor handle referenced by an operator call `arguments`.
pub fn check_operator_arguments(
    handles: &Handles<ObjectEntry>,
    arguments: &[Argument],
) -> std::result::Result<(), Fault> {
    let mut inline = [(0 as Handle, Access::Read); INLINE_BORROWS];
    let mut count = 0usize;
    let mut overflow: Option<Vec<(Handle, Access)>> = None;

    for arg in arguments {
        let borrow = match arg {
            Argument::Read(h) => (*h, Access::Read),
            Argument::Write(h) | Argument::Clobber(h) => (*h, Access::Write),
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
        handles.borrow(<dyn TensorObject as Interface>::NAME, &vec)
    } else if count == 0 {
        Ok(())
    } else {
        handles.borrow(<dyn TensorObject as Interface>::NAME, &inline[..count])
    }
}

/// A service of the base (the rank's device, the scheduler's queue, the clock): an object the base
/// lends every module instance of the store when the instance starts, until it ends
/// ([`Term::Mount`]), each in its own table and under a handle of its own.
enum Service {
    /// A standalone native `#[interface]` object.
    Object(Box<dyn NativeObject>),
    /// A standalone native `#[interface]` object whose calls do work on the calling instance's
    /// behalf (decoding and resampling media, say): the wall-clock time each call takes is
    /// charged to the deadline of the base's call into the instance ([`Objects::take_charged`]),
    /// as the time of the instance's own code is.
    Charged(Box<dyn NativeObject>),
    /// The object of the [`InterfaceBackend`] registered for the interface.
    Backend,
}

/// One module instance's handle table, and the handles of the services the base lent it when it
/// started.
#[derive(Default)]
struct CSpace {
    handles: Handles<ObjectEntry>,
    services: Vec<(&'static str, Handle)>,
}

/// The base objects and native interface backends held by one [`crate::Registry`] or
/// [`crate::Instance`], and the handle table of every module instance of the store.
///
/// Each role registers only the base objects it actually provides, and every call from a package
/// is checked against the handle table of the instance whose code runs: an instance names only
/// what the base lent it, what it made, and the arguments another instance's call lends it, and a
/// number means nothing outside the table of the instance that holds it.
pub struct Objects {
    /// The handle table of every module instance, by the instance's number. Number 0 is the
    /// base's own table, which no module instance reaches; the table of an instance that ended
    /// is empty.
    tables: Vec<CSpace>,
    /// The number of the instance whose code runs.
    current: usize,
    /// The services, each with the access every instance is lent it with, stored inline in a
    /// compact slice because an instance typically registers only 1–6.
    services: Vec<(&'static str, Access, Service)>,
    /// Handle-backed interface backends, stored in a compact slice so `dispatch_object` can
    /// split-borrow `&mut self.backends` and the current table without removing and
    /// reinserting.
    backends: Vec<(&'static str, Box<dyn InterfaceBackend>)>,
    operators: Option<Box<dyn OperatorBackend>>,
    probe: Option<Box<dyn FnMut(u32, bool) + Send>>,
    /// Epoch ticks the calls of [`Service::Charged`] services took since the last
    /// [`Objects::take_charged`].
    charged: u64,
}

impl Objects {
    /// The object table every host builds on: the services every module instance is lent
    /// whatever interface it implements — the base's clock (`Clock`, [`crate::clock`]), the log
    /// (`Log`), the metrics it writes, which go to `sink`, the time series it reads, read
    /// from `series` (`Stats`, and the `Series` handles `Stats` lends), and the outbound
    /// connections it dials, carried by `egress` (`Connection`, [`crate::egress`]). A host adds
    /// the services of its interface to it ([`Self::register_service`]).
    pub fn new(
        series: Arc<dyn crate::Series>,
        sink: Arc<dyn crate::Sink>,
        egress: Arc<dyn crate::Egress>,
    ) -> Self {
        let mut objects = Self::empty();
        objects.register_service::<dyn ClockObject>(Box::new(BaseClock), Access::Read);
        objects.register_service::<dyn LogObject>(Box::new(PackageLog), Access::Write);
        objects.register_backend_service(crate::stats::StatsBackend(sink), Access::Write);
        objects.register_backend(crate::stats::SeriesBackend(series));
        objects.register_backend_service(crate::egress::ConnectionBackend(egress), Access::Write);
        objects
    }

    /// A completely empty object table with zero capabilities (e.g. for inspecting a module's
    /// registration table).
    pub fn empty() -> Self {
        Self {
            tables: vec![CSpace::default()],
            current: 0,
            services: Vec::new(),
            backends: Vec::new(),
            operators: None,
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
                Term::Mount,
            )?;
            table.services.push((interface, handle));
        }
        self.tables.push(table);
        Ok(self.tables.len() - 1)
    }

    /// Ends the instance `instance`: every handle its table holds ends with it, the services
    /// lent to it among them.
    pub fn exit(&mut self, instance: usize) {
        if instance != 0
            && let Some(table) = self.tables.get_mut(instance)
        {
            *table = CSpace::default();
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

    /// Inserts or replaces the interface backend for `interface`.
    fn set_backend(&mut self, interface: &'static str, backend: Box<dyn InterfaceBackend>) {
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

    /// Registers a standalone native `#[interface]` object as the service of `I::NAME`, which
    /// every module instance of the store opened from now on is lent with `access` until it ends.
    pub fn register_service<I: Interface + ?Sized + Send + 'static>(
        &mut self,
        implementation: Box<I>,
        access: Access,
    ) {
        let object = Box::new(RegisteredObject::new(implementation));
        self.set_service(I::NAME, access, Service::Object(object));
    }

    /// Registers a standalone native `#[interface]` object as the service of `I::NAME`, as
    /// [`Self::register_service`] does, whose calls are charged to the calling instance: the
    /// wall-clock time each call takes counts against the deadline of the base's call into the
    /// instance ([`crate::Budget::deadline_ms`]). The epoch deadline interrupts only the
    /// instance's own code, never a native call in progress, and the time of other native calls
    /// is not counted, so a service doing work an instance asks for in amounts of its choosing is
    /// registered charged: the instance's calls then end within its deadline plus one call of
    /// the service.
    pub fn register_charged_service<I: Interface + ?Sized + Send + 'static>(
        &mut self,
        implementation: Box<I>,
        access: Access,
    ) {
        let object = Box::new(RegisteredObject::new(implementation));
        self.set_service(I::NAME, access, Service::Charged(object));
    }

    /// The epoch ticks ([`crate::EPOCH_TICK_MS`] each) that calls of charged services
    /// ([`Self::register_charged_service`]) took since the last take, which the caller charges
    /// to the running call's deadline.
    pub(crate) fn take_charged(&mut self) -> u64 {
        std::mem::take(&mut self.charged)
    }

    /// Registers a handle-backed [`InterfaceBackend`] for `backend.interface()`.
    pub fn register_backend<B: InterfaceBackend>(&mut self, backend: B) {
        let interface = backend.interface();
        self.set_backend(interface, Box::new(backend));
    }

    /// Registers `backend` and its object as the service of its interface, which every module
    /// instance of the store opened from now on is lent with `access` until it ends.
    pub fn register_backend_service<B: InterfaceBackend>(&mut self, backend: B, access: Access) {
        let interface = backend.interface();
        self.set_backend(interface, Box::new(backend));
        self.set_service(interface, access, Service::Backend);
    }

    /// Lends the current instance a standalone native `#[interface]` object with `access` until
    /// `term` ends.
    ///
    /// # Errors
    ///
    /// [`Fault::Full`] when the current instance's table is full.
    pub fn lend_object<I: Interface + ?Sized + Send + 'static>(
        &mut self,
        implementation: Box<I>,
        access: Access,
        term: Term,
    ) -> std::result::Result<Handle, Fault> {
        self.handles_mut().lend(
            I::NAME,
            ObjectEntry::Object(Box::new(RegisteredObject::new(implementation))),
            Extent::whole(),
            access,
            term,
        )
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
        term: Term,
    ) -> std::result::Result<Handle, Fault> {
        self.handles_mut().lend(
            interface,
            ObjectEntry::Payload(Box::new(value)),
            extent,
            access,
            term,
        )
    }

    /// Derives for the current instance a view of `source` holding `value`, the bytes `extent`
    /// of `source`'s object with `access`: within `source`'s bytes and access, of its interface
    /// and term.
    ///
    /// # Errors
    ///
    /// As [`Handles::derive`].
    pub fn derive_payload<T: Send + 'static>(
        &mut self,
        source: Handle,
        value: T,
        extent: Extent,
        access: Access,
    ) -> std::result::Result<Handle, Fault> {
        self.handles_mut().derive(
            source,
            ObjectEntry::Payload(Box::new(value)),
            extent,
            access,
        )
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
            .lend(info.interface, object, info.extent, access, Term::Call)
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
        let interface = callee.handles.interface_of(there)?;
        let object = callee.handles.take(there, interface)?;
        caller.handles.inherit(handle, object).map(drop)
    }

    /// Gives the tensor `handle` the instance `from` made (one it holds until it ends) to the
    /// instance `to`, as `to`'s own: the output of a kernel `from` computed for `to`'s call.
    /// Returns `to`'s handle.
    ///
    /// # Errors
    ///
    /// [`Fault::NoHandle`] or [`Fault::Stale`] when `handle` names no tensor `from` made;
    /// [`Fault::Full`] when `to`'s table is full.
    pub fn transfer(
        &mut self,
        from: usize,
        to: usize,
        handle: Handle,
    ) -> std::result::Result<Handle, Fault> {
        let (callee, caller) = self.cspaces(from, to).ok_or(Fault::NoHandle(handle))?;
        let info = callee.handles.info(handle)?;
        if info.term != Term::Mount || !interface_eq(info.interface, Self::TENSOR_INTERFACE) {
            return Err(Fault::NoHandle(handle));
        }
        let object = callee.handles.take(handle, info.interface)?;
        caller.handles.lend(
            info.interface,
            object,
            info.extent,
            info.access,
            Term::Mount,
        )
    }

    /// Installs the base operator backend used by `evoserve::call`.
    pub fn set_operators<O: OperatorBackend>(&mut self, operators: O) {
        self.operators = Some(Box::new(operators));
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

    /// Whether an operator profiler/comparison backend is installed.
    pub(crate) fn has_operators(&self) -> bool {
        self.operators.is_some()
    }

    /// Mutable access to the operator backend, if registered.
    pub(crate) fn operators_mut(&mut self) -> Option<&mut (dyn OperatorBackend + 'static)> {
        self.operators.as_deref_mut()
    }

    /// Splits borrow of `handles` and `operators` for operator dispatch.
    pub(crate) fn handles_and_operators(
        &mut self,
    ) -> (
        &mut Handles<ObjectEntry>,
        Option<&mut (dyn OperatorBackend + 'static)>,
    ) {
        (
            &mut self.tables[self.current].handles,
            self.operators.as_deref_mut(),
        )
    }

    /// Invokes the probe bracket callback if installed.
    pub(crate) fn notify_probe(&mut self, function: u32, exit: bool) {
        if let Some(probe) = self.probe.as_mut() {
            probe(function, exit);
        }
    }

    /// Checks handle existence, interface identity, receiver access, and multi-handle borrows in
    /// the current instance's table, then dispatches `method` on `handle` to the native object,
    /// the service, or the interface backend.
    ///
    /// Returns `Err(Fault)` for any boundary violation (before invoking the backend), or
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

        // Handle-backed interface backend path: `found_interface` is `'static`, so `self.backends`
        // and `self.handles` split-borrow disjointly with zero remove/reinsert churn. Receiver
        // access is verified here before delegating to `backend.dispatch`, which verifies any
        // additional handle borrows and executes in a single decode pass.
        if let Some((_, backend)) = self
            .backends
            .iter_mut()
            .find(|(name, _)| interface_eq(name, found_interface))
        {
            let required = backend.access(method);
            handles.check(resolved, found_interface, required)?;
            if backend.charged() {
                let entered = crate::current_epoch_acquire();
                let reply = backend.dispatch(handles, resolved, method, input);
                self.charged += crate::current_epoch_acquire().saturating_sub(entered);
                return reply;
            }
            return backend.dispatch(handles, resolved, method, input);
        }

        // Standalone `NativeObject` path, the object in the entry or a service of the store.
        let required = match handles.check(resolved, found_interface, Access::Read)? {
            ObjectEntry::Object(object) => object.access(method),
            ObjectEntry::Service(index) => match self.services.get(*index) {
                Some((_, _, Service::Object(object) | Service::Charged(object))) => {
                    object.access(method)
                }
                _ => return Err(Fault::NoHandle(resolved)),
            },
            ObjectEntry::Payload(_) | ObjectEntry::Reborrowed => {
                return Err(Fault::WrongInterface {
                    handle: resolved,
                    expected: interface.to_owned(),
                    found: found_interface.to_owned(),
                });
            }
        };
        match handles.check_mut(resolved, found_interface, required)? {
            ObjectEntry::Object(object) => Ok(object.dispatch(method, input)),
            ObjectEntry::Service(index) => match self.services.get_mut(*index) {
                Some((_, _, Service::Object(object))) => Ok(object.dispatch(method, input)),
                Some((_, _, Service::Charged(object))) => {
                    let entered = crate::current_epoch_acquire();
                    let reply = object.dispatch(method, input);
                    self.charged += crate::current_epoch_acquire().saturating_sub(entered);
                    Ok(reply)
                }
                _ => Err(Fault::NoHandle(resolved)),
            },
            ObjectEntry::Payload(_) | ObjectEntry::Reborrowed => Err(Fault::NoHandle(resolved)),
        }
    }

    /// Reference to the `ModuleObject` interface name, for embedders checking module handles.
    pub const MODULE_INTERFACE: &'static str = <dyn ModuleObject as Interface>::NAME;

    /// Reference to the `TensorObject` interface name.
    pub const TENSOR_INTERFACE: &'static str = <dyn TensorObject as Interface>::NAME;
}

/// Decodes a postcard boundary payload borrowing `&'de str` / `&'de [u8]` directly from `bytes`
/// without heap-allocating owned copies.
pub fn decode_borrowed<'de, T: serde::Deserialize<'de>>(bytes: &'de [u8]) -> PackageResult<T> {
    postcard::from_bytes(bytes)
        .map_err(|error| PackageError::new(format!("decoding a message: {error}")))
}

/// Helper to wrap a `PackageResult<T>` reply using `evoserve::interface::output`.
pub fn ok_reply<T: serde::Serialize>(value: &T) -> PackageResult<Vec<u8>> {
    evoserve::interface::output(value)
}

/// Helper to convert a `Result<T, String>` into `PackageResult<Vec<u8>>`.
pub fn reply<T: serde::Serialize>(value: std::result::Result<T, String>) -> PackageResult<Vec<u8>> {
    let value = value.map_err(PackageError::new)?;
    evoserve::interface::output(&value)
}

#[cfg(test)]
mod tests {
    use super::*;
    use evoserve_core::handles;

    struct CounterBackend {
        calls: u32,
    }

    impl InterfaceBackend for CounterBackend {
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
                Term::Mount,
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

        let (v1, c1): (u32, u32) = evoserve::abi::decode(&first[1..]).unwrap();
        let (v2, c2): (u32, u32) = evoserve::abi::decode(&second[1..]).unwrap();
        assert_eq!((v1, c1), (10, 1));
        assert_eq!((v2, c2), (11, 2));

        // Replacing an existing backend preserves single-entry overwrite semantics.
        objects.register_backend(CounterBackend { calls: 100 });
        let third = objects
            .dispatch_object(handle, Objects::TENSOR_INTERFACE, 0, &[])
            .unwrap()
            .unwrap();
        let (v3, c3): (u32, u32) = evoserve::abi::decode(&third[1..]).unwrap();
        assert_eq!((v3, c3), (11, 101));
    }

    /// The value the payload `handle` names in the current instance's table, read through the
    /// boundary's dispatch.
    fn read(objects: &mut Objects, handle: Handle) -> std::result::Result<u32, Fault> {
        let reply = objects.dispatch_object(handle, Objects::TENSOR_INTERFACE, 0, &[])?;
        let (value, _calls): (u32, u32) = evoserve::abi::decode(&reply.unwrap()[1..]).unwrap();
        Ok(value)
    }

    /// Lends the current instance `value` as a tensor of `bytes` with `access` until `term` ends.
    fn lend(
        objects: &mut Objects,
        value: u32,
        bytes: Extent,
        access: Access,
        term: Term,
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
            Term::Mount,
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
            Term::Mount,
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
            Term::Mount,
        );
        let other = lend(
            &mut objects,
            20,
            Extent::whole(),
            Access::Write,
            Term::Mount,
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
    fn a_handle_whose_term_ended_is_refused_as_stale() {
        let mut objects = Objects::empty();
        objects.register_backend(CounterBackend { calls: 0 });
        let instance = objects.instantiate().unwrap();
        objects.enter(instance);

        let lent = lend(&mut objects, 10, Extent::whole(), Access::Read, Term::Call);
        assert_eq!(read(&mut objects, lent), Ok(10));
        objects.end_call();
        assert_eq!(read(&mut objects, lent), Err(Fault::Stale(lent)));

        // The slot names the next object under another generation, and the ended handle stays
        // refused as stale rather than reaching it.
        let next = lend(&mut objects, 20, Extent::whole(), Access::Read, Term::Call);
        assert_ne!(next, lent);
        assert_eq!(next & handles::MAX_NUMBER, lent & handles::MAX_NUMBER);
        assert_eq!(read(&mut objects, next), Ok(20));
        assert_eq!(read(&mut objects, lent), Err(Fault::Stale(lent)));
    }

    #[test]
    fn a_view_outside_its_source_or_with_more_access_is_refused() {
        let mut objects = Objects::empty();
        objects.register_backend(CounterBackend { calls: 0 });
        let instance = objects.instantiate().unwrap();
        objects.enter(instance);
        let bytes = Extent {
            offset: 64,
            length: 16,
        };
        let source = lend(&mut objects, 10, bytes, Access::Read, Term::Call);

        let past = Extent {
            offset: 72,
            length: 16,
        };
        let before = Extent {
            offset: 0,
            length: 8,
        };
        for outside in [past, before, Extent::whole()] {
            assert_eq!(
                objects.derive_payload(source, 11u32, outside, Access::Read),
                Err(Fault::OutOfRange(source))
            );
        }
        let head = Extent {
            offset: 64,
            length: 8,
        };
        assert_eq!(
            objects.derive_payload(source, 11u32, head, Access::Write),
            Err(Fault::ReadOnly(source))
        );

        // A view within the source's bytes and access names them for the source's term.
        let view = objects
            .derive_payload(source, 11u32, head, Access::Read)
            .unwrap();
        let info = objects.handles().info(view).unwrap();
        assert_eq!(
            (info.extent, info.access, info.term),
            (head, Access::Read, Term::Call)
        );
        assert_eq!(read(&mut objects, view), Ok(11));
        objects.end_call();
        assert_eq!(read(&mut objects, view), Err(Fault::Stale(view)));
    }

    #[test]
    fn no_handle_is_0_and_services_are_lent_when_an_instance_starts() {
        const CLOCK: &str = <dyn ClockObject as Interface>::NAME;
        let mut objects = Objects::new(
                Arc::new(crate::Unread),
                Arc::new(crate::Discard),
                Arc::new(crate::Unreachable),
            );
        objects.register_backend(CounterBackend { calls: 0 });
        let first = objects.instantiate().unwrap();
        let second = objects.instantiate().unwrap();

        for instance in [first, second] {
            objects.enter(instance);
            let clock = objects
                .startup(CLOCK)
                .expect("the clock is lent to every instance when it starts");
            assert_ne!(clock, 0);
            let lent: Vec<Handle> = (0..64)
                .map(|value| {
                    lend(
                        &mut objects,
                        value,
                        Extent::whole(),
                        Access::Read,
                        Term::Call,
                    )
                })
                .collect();
            assert!(!lent.contains(&0));
            assert_eq!(read(&mut objects, 0), Err(Fault::NoHandle(0)));
            objects.end_call();
        }

        // The services lent to an instance end with it.
        objects.enter(first);
        let clock = objects.startup(CLOCK).unwrap();
        objects.exit(first);
        assert_eq!(objects.startup(CLOCK), None);
        assert!(objects.handles().info(clock).is_err());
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
                    Term::Mount,
                )
                .unwrap();
            args.push(Argument::Read(h));
        }
        assert_eq!(check_operator_arguments(objects.handles(), &args[..4]), Ok(()));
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
        let encoded = evoserve::abi::encode(&(42u32, "metric_name", &payload[..], 3.5f64))
            .expect("encode tuple");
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

        impl InterfaceBackend for SinglePassCopy {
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
                Term::Mount,
            )
            .unwrap();
        let src = objects
            .lend_payload(
                Objects::TENSOR_INTERFACE,
                2u32,
                Extent::whole(),
                Access::Read,
                Term::Mount,
            )
            .unwrap();

        // Read-only receiver is rejected before dispatch runs.
        let ro = objects
            .dispatch_object(
                src,
                Objects::TENSOR_INTERFACE,
                5,
                &evoserve::abi::encode(&(dst,)).unwrap(),
            )
            .expect_err("read-only receiver must fault");
        assert!(matches!(ro, Fault::ReadOnly(_)), "{ro:?}");

        // Aliasing dst as src is rejected inside single-pass dispatch.
        let aliased = objects
            .dispatch_object(
                dst,
                Objects::TENSOR_INTERFACE,
                5,
                &evoserve::abi::encode(&(dst,)).unwrap(),
            )
            .expect_err("aliased copy must fault");
        assert!(matches!(aliased, Fault::Aliased(_)), "{aliased:?}");

        // Valid copy decodes once and succeeds.
        let reply = objects
            .dispatch_object(
                dst,
                Objects::TENSOR_INTERFACE,
                5,
                &evoserve::abi::encode(&(src,)).unwrap(),
            )
            .expect("valid copy")
            .expect("ok reply");
        let decodes: u32 = evoserve::abi::decode(&reply[1..]).unwrap();
        assert_eq!(decodes, 2); // 1 from aliased check + 1 from valid call; 0 from ro receiver
    }
}
