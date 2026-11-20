//! Native base objects registered in a [`crate::Registry`]'s handle table (`specs/core.md` §3).
//!
//! Every base call a package makes (`uniserve::objects::*`) crosses the single `uniserve::object`
//! import with `(handle, interface, method, input)`. [`Objects`] verifies the handle in
//! `uniserve_core::Handles` (`NoHandle`, `WrongInterface`, `ReadOnly`, `Aliased`) before
//! dispatching to the native implementation registered for that handle or interface.

use std::any::Any;
use std::collections::BTreeMap;
use std::time::{SystemTime, UNIX_EPOCH};

use uniserve::abi::Argument;
use uniserve::interface::Interface;
use uniserve::objects::{ClockObject, ModuleObject, TensorObject};
use uniserve::{Error as PackageError, Result as PackageResult};
use uniserve_core::{Access, Fault, Handle, Handles};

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

/// Grouped per-interface handle borrows verified by `uniserve_core::Handles::borrow` before an
/// [`InterfaceBackend::call`] runs.
pub type HandleBorrows = Vec<(&'static str, Vec<(Handle, Access)>)>;

/// A native backend serving a handle-backed base-object interface (e.g. `"Tensor"`, `"Module"`,
/// `"Device"`, `"Checkpoint"`, `"Graph"`, `"Series"`, `"RunnerHost"`).
pub trait InterfaceBackend: Send + 'static {
    /// The interface name (`Interface::NAME`).
    fn interface(&self) -> &'static str;

    /// Receiver access right for `method` (`Interface::ACCESS`).
    fn access(&self, method: u32) -> Access;

    /// Additional handle borrows that `uniserve_core::Handles::borrow` must verify before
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
}

/// Base operator execution and shadow-comparison hooks for `uniserve::call` (used during C1–C4
/// before C5 moves built-in operators into wasm modules).
pub trait OperatorBackend: Send + 'static {
    /// Launches the base's operator at `key` on `arguments`, returning new output handles.
    fn call(
        &mut self,
        handles: &mut Handles<ObjectEntry>,
        key: &str,
        arguments: &[Argument],
    ) -> std::result::Result<Vec<u32>, String>;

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
                uniserve::abi::decode(input).map_err(|e| Fault::Trapped(e.to_string()))?;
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
                uniserve::abi::decode(input).map_err(|e| Fault::Trapped(e.to_string()))?;
            Ok(vec![(
                <dyn TensorObject as Interface>::NAME,
                vec![(handle, Access::Write), (send, Access::Read)],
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
    if method != 0 {
        return Ok(Vec::new());
    }
    let (_grid, arguments): ([u64; 3], Vec<Argument>) =
        uniserve::abi::decode(input).map_err(|e| Fault::Trapped(e.to_string()))?;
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

/// Verifies every tensor handle referenced by an operator call `arguments`.
pub fn check_operator_arguments(
    handles: &Handles<ObjectEntry>,
    arguments: &[Argument],
) -> std::result::Result<(), Fault> {
    let borrows: Vec<(Handle, Access)> = arguments
        .iter()
        .filter_map(|arg| match arg {
            Argument::Read(h) => Some((*h, Access::Read)),
            Argument::Write(h) => Some((*h, Access::Write)),
            _ => None,
        })
        .collect();
    if borrows.is_empty() {
        return Ok(());
    }
    handles.borrow(<dyn TensorObject as Interface>::NAME, &borrows)
}

/// The base objects and native interface backends held by one [`crate::Registry`] or
/// [`crate::Instance`].
///
/// Replaces the monolithic 52-method `Host` trait: each role registers only the base objects it
/// actually provides, and every call from a package is checked against `uniserve_core::Handles`.
pub struct Objects {
    handles: Handles<ObjectEntry>,
    services: BTreeMap<&'static str, Handle>,
    backends: BTreeMap<&'static str, Box<dyn InterfaceBackend>>,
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
            services: BTreeMap::new(),
            backends: BTreeMap::new(),
            operators: None,
            probe: None,
        }
    }

    /// Registers a standalone native `#[interface]` object as the ambient capability (handle `0`)
    /// for `I::NAME`, adopting it into `Handles` with `access`.
    pub fn register_service<I: Interface + ?Sized + Send + 'static>(
        &mut self,
        implementation: Box<I>,
        access: Access,
    ) -> Handle {
        let handle = self.adopt_object::<I>(implementation, access);
        self.services.insert(I::NAME, handle);
        handle
    }

    /// Registers a handle-backed [`InterfaceBackend`] for `backend.interface()`.
    pub fn register_backend<B: InterfaceBackend>(&mut self, backend: B) {
        self.backends.insert(backend.interface(), Box::new(backend));
    }

    /// Registers an ambient service handle (used when a package passes `handle == 0` for
    /// `interface`) backed by a registered [`InterfaceBackend`].
    pub fn register_backend_service<B: InterfaceBackend>(
        &mut self,
        backend: B,
        access: Access,
    ) -> Handle {
        let interface = backend.interface();
        self.backends.insert(interface, Box::new(backend));
        let handle = self.handles.adopt(interface, ObjectEntry::Payload(Box::new(())), access);
        self.services.insert(interface, handle);
        handle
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

    /// Installs the base operator backend used by `uniserve::call`.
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
    /// `uniserve_core::Handles`, then dispatches `method` on `handle` to the native object or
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
        let resolved = if handle == 0 {
            self.services
                .get(interface)
                .copied()
                .ok_or(Fault::NoHandle(0))?
        } else {
            handle
        };

        let found_interface = self
            .handles
            .interface_of(resolved)
            .ok_or(Fault::NoHandle(resolved))?;
        if found_interface != interface {
            return Err(Fault::WrongInterface {
                handle: resolved,
                expected: interface.to_owned(),
                found: found_interface.to_owned(),
            });
        }

        // Handle-backed interface backend path.
        if self.backends.contains_key(found_interface) {
            let (required, extra) = {
                let backend = &self.backends[found_interface];
                (
                    backend.access(method),
                    backend.extra_borrows(resolved, method, input)?,
                )
            };
            self.handles.check(resolved, found_interface, required)?;
            for (arg_interface, borrows) in extra {
                self.handles.borrow(arg_interface, &borrows)?;
            }

            let Some(mut backend) = self.backends.remove(found_interface) else {
                return Err(Fault::NoHandle(resolved));
            };
            let reply = backend.call(&mut self.handles, resolved, method, input);
            self.backends.insert(found_interface, backend);
            return Ok(reply);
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

    /// Reference to the `ModuleObject` interface name, for embedders checking module handles.
    pub const MODULE_INTERFACE: &'static str = <dyn ModuleObject as Interface>::NAME;

    /// Reference to the `TensorObject` interface name.
    pub const TENSOR_INTERFACE: &'static str = <dyn TensorObject as Interface>::NAME;
}

/// Helper to wrap a `PackageResult<T>` reply using `uniserve::interface::output`.
pub fn ok_reply<T: serde::Serialize>(value: &T) -> PackageResult<Vec<u8>> {
    uniserve::interface::output(value)
}

/// Helper to convert a `Result<T, String>` into `PackageResult<Vec<u8>>`.
pub fn reply<T: serde::Serialize>(value: std::result::Result<T, String>) -> PackageResult<Vec<u8>> {
    let value = value.map_err(PackageError::new)?;
    uniserve::interface::output(&value)
}
