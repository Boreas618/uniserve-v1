//! Native base objects registered in a [`crate::Registry`]'s handle table.
//!
//! Every base call a package makes (`evoserve::objects::*`) crosses the single `evoserve::object`
//! import with `(handle, interface, method, input)`. [`Objects`] verifies the handle in
//! `evoserve_core::Handles` (`NoHandle`, `WrongInterface`, `ReadOnly`, `Aliased`) before
//! dispatching to the native implementation registered for that handle or interface.

use std::any::Any;
use std::time::{SystemTime, UNIX_EPOCH};

use evoserve::abi::Argument;
use evoserve::interface::Interface;
use evoserve::objects::{ClockObject, ModuleObject, TensorObject};
use evoserve::{Error as PackageError, Result as PackageResult};
use evoserve_core::{Access, Fault, Handle, Handles};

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

/// One entry held in an instance's [`Handles`] table: either a standalone [`NativeObject`] or an
/// opaque typed payload served by an [`InterfaceBackend`].
pub enum ObjectEntry {
    /// A standalone native `#[interface]` object (e.g. `Queue`, `RequestStore`, `Log`, `Clock`).
    Object(Box<dyn NativeObject>),
    /// A handle-table payload managed by a registered [`InterfaceBackend`] (e.g. `Tensor`,
    /// `Module`, `Graph`, `Checkpoint`, `Series`).
    Payload(Box<dyn Any + Send>),
}

impl ObjectEntry {
    /// Downcasts a payload entry to `&T`.
    pub fn downcast_ref<T: 'static>(&self) -> Option<&T> {
        match self {
            Self::Payload(payload) => payload.downcast_ref::<T>(),
            Self::Object(_) => None,
        }
    }

    /// Downcasts a payload entry to `&mut T`.
    pub fn downcast_mut<T: 'static>(&mut self) -> Option<&mut T> {
        match self {
            Self::Payload(payload) => payload.downcast_mut::<T>(),
            Self::Object(_) => None,
        }
    }

    /// Consumes a payload entry and downcasts it to `T`.
    pub fn into_payload<T: 'static>(self) -> Option<T> {
        match self {
            Self::Payload(payload) => payload.downcast::<T>().ok().map(|boxed| *boxed),
            Self::Object(_) => None,
        }
    }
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

    /// Binds shadow outputs in place of `written` before running the candidate side.
    fn lend(
        &mut self,
        _handles: &mut Handles<ObjectEntry>,
        _written: &[u32],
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
    /// A candidate that failed is recorded as the paired forward's refusal, and one that ran is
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

/// Default wall-clock implementation of `ClockObject`.
struct SystemClock;

impl ClockObject for SystemClock {
    fn now(&self) -> u64 {
        SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map_or(0, |since| u64::try_from(since.as_nanos()).unwrap_or(u64::MAX))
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

/// Computes the tensor handle borrows for `ModuleObject::launch(grid, arguments)`.
pub fn module_extra_borrows(
    _handle: Handle,
    method: u32,
    input: &[u8],
) -> std::result::Result<HandleBorrows, Fault> {
    // `launch` (0) takes `(grid, arguments)`, `launch_along` (1) `(axis, grid, arguments)`.
    let arguments: Vec<Argument> = match method {
        0 => {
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
            Argument::Write(h) => Some((*h, Access::Write)),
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
            Argument::Write(h) => (*h, Access::Write),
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

/// An ambient capability of the store: what handle `0` names for its interface, to every module
/// instance of the store alike (the rank's device, its checkpoint, the scheduler's queue).
///
/// A service is no entry of the handle table: no module holds it, so no module can pass it to
/// another, release it, or name it by a number another module was given.
enum Service {
    /// A standalone native `#[interface]` object.
    Object(Box<dyn NativeObject>),
    /// The ambient object of the [`InterfaceBackend`] registered for the interface.
    Backend,
}

/// The base objects and native interface backends held by one [`crate::Registry`] or
/// [`crate::Instance`].
///
/// Replaces the monolithic 52-method `Host` trait: each role registers only the base objects it
/// actually provides, and every call from a package is checked against `evoserve_core::Handles`.
/// The table holds the handles of every module instance of the store, each reaching only its
/// own (`Handles::enter` names the instance whose code runs); the ambient services are outside
/// it, every instance's.
pub struct Objects {
    handles: Handles<ObjectEntry>,
    /// Ambient services (what a package names by `handle == 0`) with the access their holder
    /// has, stored inline in a compact slice because an instance typically registers only 1–6.
    services: Vec<(&'static str, Access, Service)>,
    /// Handle-backed interface backends, stored in a compact slice so `dispatch_object` can
    /// split-borrow `&mut self.backends` and `&mut self.handles` without removing and reinserting.
    backends: Vec<(&'static str, Box<dyn InterfaceBackend>)>,
    operators: Option<Box<dyn OperatorBackend>>,
    probe: Option<Box<dyn FnMut(u32, bool) + Send>>,
}

impl Default for Objects {
    fn default() -> Self {
        Self::new()
    }
}

impl Objects {
    /// An object table holding only the default wall clock (`"Clock"`).
    pub fn new() -> Self {
        let mut objects = Self::empty();
        objects.register_service::<dyn ClockObject>(Box::new(SystemClock), Access::Read);
        objects
    }

    /// A completely empty object table with zero capabilities (e.g. for inspecting a module's
    /// registration table).
    pub fn empty() -> Self {
        Self {
            handles: Handles::new(),
            services: Vec::new(),
            backends: Vec::new(),
            operators: None,
            probe: None,
        }
    }

    /// Inserts or replaces the ambient service for `interface`.
    fn set_service(&mut self, interface: &'static str, access: Access, service: Service) {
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

    /// Registers a standalone native `#[interface]` object as the ambient capability (handle `0`)
    /// for `I::NAME`, every module instance of the store reaching it with `access`.
    pub fn register_service<I: Interface + ?Sized + Send + 'static>(
        &mut self,
        implementation: Box<I>,
        access: Access,
    ) {
        let object = Box::new(RegisteredObject::new(implementation));
        self.set_service(I::NAME, access, Service::Object(object));
    }

    /// Registers a handle-backed [`InterfaceBackend`] for `backend.interface()`.
    pub fn register_backend<B: InterfaceBackend>(&mut self, backend: B) {
        let interface = backend.interface();
        self.set_backend(interface, Box::new(backend));
    }

    /// Registers `backend` and its ambient object (what a package names by `handle == 0` for its
    /// interface), every module instance of the store reaching it with `access`.
    pub fn register_backend_service<B: InterfaceBackend>(&mut self, backend: B, access: Access) {
        let interface = backend.interface();
        self.set_backend(interface, Box::new(backend));
        self.set_service(interface, access, Service::Backend);
    }

    /// Adopts a standalone native `#[interface]` object into `Handles`, returning its handle.
    pub fn adopt_object<I: Interface + ?Sized + Send + 'static>(
        &mut self,
        implementation: Box<I>,
        access: Access,
    ) -> Handle {
        self.handles.adopt(
            I::NAME,
            ObjectEntry::Object(Box::new(RegisteredObject::new(implementation))),
            access,
        )
    }

    /// Lends a standalone native `#[interface]` object for the call in progress.
    pub fn lend_object<I: Interface + ?Sized + Send + 'static>(
        &mut self,
        implementation: Box<I>,
        access: Access,
    ) -> Handle {
        self.handles.lend(
            I::NAME,
            ObjectEntry::Object(Box::new(RegisteredObject::new(implementation))),
            access,
        )
    }

    /// Adopts a typed payload under `interface` with `access`.
    pub fn adopt_payload<T: Send + 'static>(
        &mut self,
        interface: &'static str,
        value: T,
        access: Access,
    ) -> Handle {
        self.handles
            .adopt(interface, ObjectEntry::Payload(Box::new(value)), access)
    }

    /// Lends a typed payload under `interface` with `access` for the call in progress.
    pub fn lend_payload<T: Send + 'static>(
        &mut self,
        interface: &'static str,
        value: T,
        access: Access,
    ) -> Handle {
        self.handles
            .lend(interface, ObjectEntry::Payload(Box::new(value)), access)
    }

    /// Derives a new payload handle from `source`, inheriting its interface, access, and hold.
    pub fn derive_payload<T: Send + 'static>(
        &mut self,
        source: Handle,
        value: T,
    ) -> std::result::Result<Handle, Fault> {
        self.handles
            .derive(source, ObjectEntry::Payload(Box::new(value)))
    }

    /// Downgrades `handle` to `Access::Read`.
    pub fn downgrade(&mut self, handle: Handle) -> std::result::Result<(), Fault> {
        self.handles.downgrade(handle)
    }

    /// Downgrades every owned handle of `interface` to `Access::Read`.
    pub fn downgrade_owned(&mut self, interface: &'static str) {
        self.handles.downgrade_owned(interface);
    }

    /// Ends every lent handle (and views derived from lent handles) from the completed call.
    pub fn end_call(&mut self) {
        self.handles.end_call();
    }

    /// Installs the base operator backend used by `evoserve::call`.
    pub fn set_operators<O: OperatorBackend>(&mut self, operators: O) {
        self.operators = Some(Box::new(operators));
    }

    /// Installs the probe callback invoked by bytecode-instrumented functions (`Module::probed`).
    pub fn set_probe(&mut self, probe: impl FnMut(u32, bool) + Send + 'static) {
        self.probe = Some(Box::new(probe));
    }

    /// Read access to the underlying verified handle table.
    pub fn handles(&self) -> &Handles<ObjectEntry> {
        &self.handles
    }

    /// Mutable access to the underlying verified handle table.
    pub fn handles_mut(&mut self) -> &mut Handles<ObjectEntry> {
        &mut self.handles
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
        (&mut self.handles, self.operators.as_deref_mut())
    }

    /// Invokes the probe bracket callback if installed.
    pub(crate) fn notify_probe(&mut self, function: u32, exit: bool) {
        if let Some(probe) = self.probe.as_mut() {
            probe(function, exit);
        }
    }

    /// Checks handle existence, interface identity, receiver access, and multi-handle borrows in
    /// `evoserve_core::Handles`, then dispatches `method` on `handle` to the native object or
    /// interface backend.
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
        if handle == 0 {
            return self.dispatch_service(interface, method, input);
        }
        let resolved = handle;

        let found_interface = self
            .handles
            .interface_of(resolved)
            .ok_or(Fault::NoHandle(resolved))?;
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
            self.handles.check(resolved, found_interface, required)?;
            return backend.dispatch(&mut self.handles, resolved, method, input);
        }

        // Standalone `NativeObject` path.
        let required = match self.handles.check(resolved, found_interface, Access::Read)? {
            ObjectEntry::Object(object) => object.access(method),
            ObjectEntry::Payload(_) => {
                return Err(Fault::WrongInterface {
                    handle: resolved,
                    expected: interface.to_owned(),
                    found: found_interface.to_owned(),
                });
            }
        };
        let entry = self
            .handles
            .check_mut(resolved, found_interface, required)?;
        match entry {
            ObjectEntry::Object(object) => Ok(object.dispatch(method, input)),
            ObjectEntry::Payload(_) => Err(Fault::NoHandle(resolved)),
        }
    }

    /// Dispatches `method` on the ambient service of `interface` (handle `0`), after checking
    /// that the access the service was registered with covers the method's receiver.
    fn dispatch_service(
        &mut self,
        interface: &str,
        method: u32,
        input: &[u8],
    ) -> std::result::Result<PackageResult<Vec<u8>>, Fault> {
        let (name, held, service) = self
            .services
            .iter_mut()
            .find(|(name, ..)| interface_eq(name, interface))
            .ok_or(Fault::NoHandle(0))?;
        let allowed = |required: Access| match (*held, required) {
            (Access::Read, Access::Write) => Err(Fault::ReadOnly(0)),
            _ => Ok(()),
        };
        match service {
            Service::Object(object) => {
                allowed(object.access(method))?;
                Ok(object.dispatch(method, input))
            }
            Service::Backend => {
                let (_, backend) = self
                    .backends
                    .iter_mut()
                    .find(|(registered, _)| interface_eq(registered, name))
                    .ok_or(Fault::NoHandle(0))?;
                allowed(backend.access(method))?;
                backend.dispatch(&mut self.handles, 0, method, input)
            }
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
        let handle = objects.adopt_payload(Objects::TENSOR_INTERFACE, 10u32, Access::Write);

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

    #[test]
    fn check_operator_arguments_handles_inline_and_overflow_counts() {
        let mut objects = Objects::empty();
        let mut args = Vec::new();
        for i in 0..20u32 {
            let h = objects.adopt_payload(Objects::TENSOR_INTERFACE, i, Access::Read);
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
        let dst = objects.adopt_payload(Objects::TENSOR_INTERFACE, 1u32, Access::Write);
        let src = objects.adopt_payload(Objects::TENSOR_INTERFACE, 2u32, Access::Read);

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
