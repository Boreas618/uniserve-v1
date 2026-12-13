//! The one mechanism of the core: interfaces.
//!
//! An interface is a trait marked `#[interface]`, declared in any crate. The core knows none of
//! them by name. Both directions use the same mechanism:
//!
//! - **Package implementations** register via [`register`] and are called by the base through
//!   [`Interface::dispatch`].
//! - **Base objects** are registered natively by core machines and backends under their
//!   `#[interface]` trait and are called by packages through [`Proxy<dyn Trait>`], which crosses
//!   the single handle-checked `object` import (`crate::base::object_call`).

use std::marker::PhantomData;

pub use hlse_core::Access;
use serde::Serialize;
use serde::de::DeserializeOwned;

use crate::decision::{Brand, Pick};
use crate::{Error, Result, abi, base};

/// A trait implemented on either side of the module boundary (`#[interface]`).
pub trait Interface {
    /// The interface's name, which with a key (or handle) identifies a registration.
    const NAME: &'static str;

    /// The interface's methods in declaration order: method `i` is `NAME::METHODS[i]`.
    const METHODS: &'static [&'static str];

    /// The receiver access right each method requires, in declaration order:
    /// `&self` → [`Access::Read`], `&mut self` → [`Access::Write`].
    const ACCESS: &'static [Access];

    /// Calls method `method` of `implementation` on the arguments `input` and returns the
    /// encoded reply (`Result<T, String>`).
    ///
    /// # Errors
    ///
    /// A method the interface does not declare, or an input that does not decode as its
    /// arguments.
    fn dispatch(implementation: &mut Self, method: u32, input: &[u8]) -> Result<Vec<u8>>;
}

/// A typed client handle to a registered object implementing interface `I`.
///
/// `#[interface]` implements `Trait` for `Proxy<dyn Trait>`, generating the caller side of the
/// boundary directly from the trait signature.
///
/// A package reaches a base object only through a handle the base lent its instance: a service
/// through [`Proxy::startup`], every other object through the handles the base's calls return
/// and lend. It cannot make a proxy of a number it was not lent:
///
/// ```compile_fail,E0624
/// use hlse::interface::Proxy;
/// use hlse::objects::Metrics;
///
/// let metrics = Proxy::<dyn Metrics>::new(0);
/// ```
#[derive(Debug)]
pub struct Proxy<I: ?Sized> {
    handle: u32,
    marker: PhantomData<fn() -> I>,
}

impl<I: ?Sized> Proxy<I> {
    /// A proxy naming handle `handle` of the instance's table.
    pub(crate) const fn new(handle: u32) -> Self {
        Self {
            handle,
            marker: PhantomData,
        }
    }

    /// The underlying handle passed to the base's `object` boundary import.
    pub const fn handle(&self) -> u32 {
        self.handle
    }
}

impl<I: Interface + ?Sized> Proxy<I> {
    /// A proxy of the service of `I` the base lent this instance when it started, which the
    /// instance holds until it ends ([`base::startup`]).
    ///
    /// ```no_run
    /// use hlse::interface::Proxy;
    /// use hlse::objects::Metrics;
    ///
    /// let metrics = Proxy::<dyn Metrics>::startup()?;
    /// let now = metrics.now();
    /// # Ok::<(), hlse::Error>(())
    /// ```
    ///
    /// # Errors
    ///
    /// The base lent this instance no `I`.
    pub fn startup() -> Result<Self> {
        base::startup(I::NAME).map(Self::new)
    }
}

/// Calls method `method` of interface `I` on `handle` for a method returning `()`.
pub fn proxy_unit<I: Interface + ?Sized, A: Serialize>(handle: u32, method: u32, args: &A) {
    let Ok(input) = abi::encode(args) else {
        return;
    };
    let _ = base::object_call(handle, I::NAME, method, &input);
}

/// Calls method `method` of interface `I` on `handle` for a method returning `Result<R>`.
pub fn proxy_result<I: Interface + ?Sized, A: Serialize, R: DeserializeOwned>(
    handle: u32,
    method: u32,
    args: &A,
) -> Result<R> {
    let input = abi::encode(args)?;
    let reply = base::object_call(handle, I::NAME, method, &input)?;
    decode_reply(&reply)
}

/// Calls method `method` of interface `I` on `handle` for an infallible method returning `R`.
pub fn proxy_value<I: Interface + ?Sized, A: Serialize, R: DeserializeOwned>(
    handle: u32,
    method: u32,
    args: &A,
) -> R {
    let input = match abi::encode(args) {
        Ok(bytes) => bytes,
        Err(error) => panic!("encoding {}::{method}: {error}", I::NAME),
    };
    let reply = match base::object_call(handle, I::NAME, method, &input) {
        Ok(bytes) => bytes,
        Err(error) => panic!("calling {}::{method}: {error}", I::NAME),
    };
    match decode_reply(&reply) {
        Ok(value) => value,
        Err(error) => panic!("decoding {}::{method}: {error}", I::NAME),
    }
}

/// Decodes a boundary reply encoded as `Result<R, String>` by [`output`].
fn decode_reply<R: DeserializeOwned>(reply: &[u8]) -> Result<R> {
    match reply.split_first() {
        Some((0, value)) => abi::decode(value),
        Some((1, error)) => Err(Error::new(
            abi::decode::<String>(error).unwrap_or_else(|e| e.to_string()),
        )),
        _ => Err(Error::new("a reply that is no result")),
    }
}

/// Per-instance registration table backing wasm32 interface dispatch with bounded integer indices
/// instead of raw pointers crossing the Wasm ABI.
///
/// Each entry lives in its own heap-allocated `Pin<Box<UnsafeCell<Handler>>>` so growing the table
/// never moves an active entry, and the table's `RefCell` borrow is released before invoking the
/// handler. Under wasm32 `panic = "abort"`, a Wasm trap (such as a refused `base::tensor_dtype`
/// panic) unwinds straight to the host without running guest stack `Drop`s or post-call restore
/// code — so neither holding a `RefCell` guard nor `Option::take`-removing the slot can survive a
/// trap in a reused built-in instance. Non-reentrancy for the same `(origin, entry)` is enforced
/// on the host call stack in `backends/registry`, which always unwinds on traps.
#[cfg(target_arch = "wasm32")]
mod table {
    use std::cell::{RefCell, UnsafeCell};
    use std::pin::Pin;

    use super::Interface;
    use crate::{abi, base};

    type Handler = Box<dyn FnMut(u32, &[u8]) -> Vec<u8>>;

    thread_local! {
        static REGISTRATIONS: RefCell<Vec<Pin<Box<UnsafeCell<Handler>>>>> =
            const { RefCell::new(Vec::new()) };
    }

    pub(super) fn register<I: Interface + ?Sized + 'static>(key: &str, mut implementation: Box<I>) {
        let handler: Handler = Box::new(move |method, input| {
            match I::dispatch(implementation.as_mut(), method, input) {
                Ok(output) => output,
                Err(error) => {
                    abi::encode(&Err::<(), String>(error.to_string())).unwrap_or_default()
                }
            }
        });
        let entry = REGISTRATIONS.with(|table| {
            let mut slots = table.borrow_mut();
            let index = slots.len();
            slots.push(Box::pin(UnsafeCell::new(handler)));
            index
        });
        base::register(I::NAME, key, entry, trampoline);
    }

    extern "C" fn trampoline(entry: usize, method: u32, input: usize, len: usize) -> u64 {
        let input = abi::guest::input(input, len);
        let reply = dispatch(entry, method, &input);
        abi::guest::give(&reply)
    }

    fn dispatch(entry: usize, method: u32, input: &[u8]) -> Vec<u8> {
        let ptr = REGISTRATIONS.with(|table| table.borrow().get(entry).map(|slot| slot.get()));
        let Some(ptr) = ptr else {
            return abi::encode(&Err::<(), String>(format!(
                "unknown interface registration {entry}"
            )))
            .unwrap_or_default();
        };
        // SAFETY: `entry` was bounds-checked against `REGISTRATIONS`, each slot is heap-pinned in
        // its own `Pin<Box<UnsafeCell<Handler>>>` for the lifetime of the Wasm instance (so table
        // growth never moves it and traps never delete or poison it), the Wasm instance runs
        // single-threaded, and the host call stack rejects same-entry re-entrancy.
        let handler = unsafe { &mut *ptr };
        handler(method, input)
    }
}

/// Registers `implementation` of the interface `I` at the path `key`.
#[cfg(target_arch = "wasm32")]
pub fn register<I: Interface + ?Sized + 'static>(key: &str, implementation: Box<I>) {
    table::register(key, implementation);
}

/// Outside wasm32, packages do not register into a native transport: every package runs in
/// WebAssembly (`hlse-builtins` or the deployment's module).
#[cfg(not(target_arch = "wasm32"))]
#[expect(
    clippy::boxed_local,
    reason = "matches the wasm32 signature that takes a trait-object Box<I>"
)]
pub fn register<I: Interface + ?Sized + 'static>(_key: &str, _implementation: Box<I>) {}

/// The message of a dispatched method's result: `Ok(value)` as `Result<T, String>`.
///
/// # Errors
///
/// A value the encoding refuses.
pub fn output<T: Serialize>(value: &T) -> Result<Vec<u8>> {
    abi::encode(&Ok::<&T, String>(value))
}

/// The error of a method index an interface does not declare.
pub fn unknown(interface: &str, method: u32) -> Error {
    Error::new(format!("{interface} declares no method {method}"))
}

/// Declares the wire interface name, ordered method name table, receiver access table, and
/// compile-time `u32` method ordinal constants of a manually dispatched [`Interface`] from a
/// single ordered declaration list.
///
/// Both guest `Interface::dispatch` match arms and host-side `Registry::call` / `invoke` call
/// sites read the same generated constants, making index drift between host and guest impossible.
macro_rules! define_interface_methods {
    (
        $(#[$meta:meta])*
        $vis:vis mod $mod_name:ident {
            name = $iface_name:literal;
            $(
                $const_name:ident => $method_name:literal ($access:expr)
            ),+ $(,)?
        }
    ) => {
        $(#[$meta])*
        $vis mod $mod_name {
            use crate::interface::Access;

            /// The interface's wire name registered in the module registry.
            pub const NAME: &str = $iface_name;

            /// The interface's methods in declaration order: method `i` is `METHODS[i]`.
            pub const METHODS: &[&str] = &[$($method_name),+];

            /// The receiver access right each method requires, matching [`METHODS`].
            pub const ACCESS: &[Access] = &[$($access),+];

            crate::interface::define_interface_methods!(@ordinals 0u32; $($const_name),+);
        }
    };
    (@ordinals $idx:expr; $head:ident) => {
        pub const $head: u32 = $idx;
    };
    (@ordinals $idx:expr; $head:ident, $($tail:ident),+) => {
        pub const $head: u32 = $idx;
        crate::interface::define_interface_methods!(@ordinals $idx + 1u32; $($tail),+);
    };
}
pub(crate) use define_interface_methods;

// ---------------------------------------------------------------------------------------------
// Decision interfaces
// ---------------------------------------------------------------------------------------------
//
// A decision interface is an interface with a method that takes `Candidates`: the base lends a
// decision to a package through it (`crate::decision`). For every such interface
// `#[interface]` generates both sides of the module boundary:
//
// - In a package's module, `Interface::dispatch` decodes the candidates' views, opens a decision
//   of its own (`Brand::new`), lends the views as `Candidates` to the implementation and encodes
//   the picks it returns as positions (`Answer::encode`): the implementation is given candidates
//   and returns picks of the same types as on the host.
// - On the host, `impl Trait for Stub<'_, dyn Trait, E>`: the stub splits the candidates it is
//   lent, encodes their views in the order lent, calls the implementation in the instance and
//   turns the positions it answers back into the picks it split (`Answer::decode`), refusing a
//   position out of range or named twice. The stub is the base's one implementation of a decision
//   interface.
//
// How the stub stays the only one. Rust has no visibility between two particular crates, and a
// package's crate is compiled natively for its own tests, so neither the trait nor
// `Candidates::split` can be closed to host code by the type system without closing it to
// packages. Three facts close it instead:
//
// 1. A pick is obtained only by splitting candidates (`Candidates::split`), and candidates only
//    from the brand of a decision; the base's decisions are opened by the core and the brand
//    stays there.
// 2. Every backend crate's `clippy.toml` (`backends/clippy.toml`) disallows `Candidates::split`
//    and `Candidates::partition`, the only ways to choose among or divide candidates, so host code
//    can lend candidates and read back picks of its own decision but cannot choose among them; an
//    `impl` of a decision interface in a backend can answer nothing. This crate's generated stub,
//    expanded here, is the one host code that splits, and it splits only to turn the positions
//    a package's instance answered into picks.
// 3. No base object implements a decision interface: `#[interface]` generates no `Proxy`
//    implementation for one, so a package cannot route a decision of its own to the base either.

/// A decision's answer as it crosses the module boundary: each pick crosses as the position of
/// its candidate in the order the candidates were lent across it.
pub trait Answer<'s>: Sized {
    /// The picks a stub turns positions back into, one table per kind of candidate the decision
    /// lends, in the order of the method's parameters: each entry is a candidate's pick until an
    /// answer names it.
    type Candidates;

    /// The answer as positions.
    type Wire: Serialize + DeserializeOwned;

    /// The answer as positions, read with `brand`, the brand of the decision a package's instance
    /// opened for the views it was lent: a pick's index there is its candidate's position.
    fn encode(self, brand: &Brand<'s>) -> Self::Wire;

    /// The answer the positions `wire` name, each taken from `lent`.
    ///
    /// # Errors
    ///
    /// A position of no candidate, or of one an earlier position of the answer took.
    fn decode(wire: Self::Wire, candidates: &mut Self::Candidates) -> Result<Self>;
}

/// The position `pick` names in the decision of `brand`, as it crosses the boundary.
pub fn position<'s, T>(brand: &Brand<'s>, pick: Pick<'s, T>) -> u32 {
    u32::try_from(brand.integer(pick)).unwrap_or(u32::MAX)
}

/// The pick of the candidate at `position` of `lent`, taken from it: the stub's check of an
/// answer's range and uniqueness.
///
/// # Errors
///
/// `position` names no candidate of `lent`, or one an earlier position took.
pub fn picked<'s, T>(lent: &mut [Option<Pick<'s, T>>], position: u32) -> Result<Pick<'s, T>> {
    let candidates = lent.len();
    let slot = usize::try_from(position)
        .ok()
        .and_then(|position| lent.get_mut(position))
        .ok_or_else(|| {
            Error::new(format!(
                "the answer names candidate {position} of {candidates} lent"
            ))
        })?;
    slot.take()
        .ok_or_else(|| Error::new(format!("the answer names candidate {position} twice")))
}

/// Lends a decision on to the implementation of `I` mounted at the path that covers `key`: the
/// composition of decisions. `decide` is handed that implementation's
/// stub, the same one the base calls a package's implementation through, so the candidates it
/// passes cross to the implementation as their views and the positions it answers come back as
/// the picks of the candidates passed: a composing package divides its candidates with
/// [`Candidates::partition`](crate::decision::Candidates::partition) and its budget with
/// [`Budget::split_off`](crate::schedule::Budget::split_off), lends each part on to the
/// implementation mounted at a child path, and answers with the union of their picks.
///
/// The base resolves `key` as it resolves a kernel's call, by the longest path that covers it,
/// and lends the call a share of the mount point until it returns, so the implementation
/// mounted there is replaced only between decisions. A child path nothing is mounted at
/// resolves to a path above it; one that resolves to the implementation whose call is in
/// progress is refused.
///
/// # Errors
///
/// The call's failure: nothing is mounted at a path that covers `key`, the call is refused, or
/// its reply names no candidate it was lent or one twice. The answer `decide` returned is then
/// what the stub answers a failed call with: nothing.
pub fn mounted<I: Interface + ?Sized, R>(
    key: &str,
    decide: impl for<'a> FnOnce(&mut Stub<'a, I, Error>) -> R,
) -> Result<R> {
    let mut call = |method: u32, input: &[u8]| base::invoke_mounted(I::NAME, key, method, input);
    let mut stub = Stub::new(&mut call);
    let answer = decide(&mut stub);
    match stub.failure() {
        Some(failure) => Err(failure),
        None => Ok(answer),
    }
}

/// How a [`Stub`] reaches the implementation: the method's index and its encoded arguments, to
/// the encoded value returned or the call's failure.
type Call<'a, E> = dyn FnMut(u32, &[u8]) -> std::result::Result<Vec<u8>, E> + 'a;

/// The host's implementation of a decision interface `I`: a package's implementation in its
/// instance, called through `call` (the method's index and its encoded arguments, to the
/// encoded value the implementation returned, or the call's failure, which includes the
/// implementation's own error: what the registry's `invoke` returns). `#[interface]` implements
/// `I` for `Stub<'_, dyn I, E>`.
///
/// A decision method returns its answer, not a result, so a failure of the call (`call`'s
/// error, a reply that does not decode, a position out of range or named twice) leaves the stub
/// answering nothing and is kept: [`Stub::failure`] takes it. Code that lends a decision through
/// a stub reads it before it uses the answer.
pub struct Stub<'a, I: ?Sized, E> {
    call: &'a mut Call<'a, E>,
    failure: Option<E>,
    interface: PhantomData<fn() -> Box<I>>,
}

impl<'a, I: ?Sized, E: From<Error>> Stub<'a, I, E> {
    /// The stub of the implementation `call` reaches.
    pub fn new(call: &'a mut Call<'a, E>) -> Self {
        Self {
            call,
            failure: None,
            interface: PhantomData,
        }
    }

    /// The first failure of the calls made through the stub since it was last taken.
    pub fn failure(&mut self) -> Option<E> {
        self.failure.take()
    }

    /// Calls method `method` on `arguments` and decodes the reply as `R`; `None`, with the
    /// failure kept, when the call fails.
    #[doc(hidden)]
    pub fn invoke<A: Serialize, R: DeserializeOwned>(
        &mut self,
        method: u32,
        arguments: &A,
    ) -> Option<R> {
        let reply = abi::encode(arguments)
            .map_err(E::from)
            .and_then(|input| (self.call)(method, &input))
            .and_then(|value| abi::decode(&value).map_err(E::from));
        match reply {
            Ok(reply) => Some(reply),
            Err(failure) => {
                self.fail(failure);
                None
            }
        }
    }

    /// Keeps `failure` unless an earlier one is kept.
    #[doc(hidden)]
    pub fn fail(&mut self, failure: E) {
        self.failure.get_or_insert(failure);
    }
}
