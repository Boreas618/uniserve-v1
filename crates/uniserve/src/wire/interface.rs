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

use serde::Serialize;
use serde::de::DeserializeOwned;
pub use uniserve_core::Access;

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
#[derive(Debug)]
pub struct Proxy<I: ?Sized> {
    handle: u32,
    marker: PhantomData<fn() -> I>,
}

impl<I: ?Sized> Proxy<I> {
    /// A proxy naming handle `handle` (`0` for an instance's ambient capability of `I`).
    pub const fn new(handle: u32) -> Self {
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

/// Registers `implementation` of the interface `I` at the path `key`.
#[cfg(target_arch = "wasm32")]
pub fn register<I: Interface + ?Sized + 'static>(key: &str, implementation: Box<I>) {
    // The table holds the implementation behind a thin pointer, which the base hands back to
    // `trampoline::<I>` on every call. A registration lives as long as the instance.
    let entry = Box::into_raw(Box::new(implementation));

    base::register(I::NAME, key, entry as usize, trampoline::<I>);
}

/// Outside wasm32, packages do not register into a native transport: every package runs in
/// WebAssembly (`uniserve-builtins` or the deployment's module).
#[cfg(not(target_arch = "wasm32"))]
#[expect(
    clippy::boxed_local,
    reason = "matches the wasm32 signature that takes a trait-object Box<I>"
)]
pub fn register<I: Interface + ?Sized + 'static>(_key: &str, _implementation: Box<I>) {}

/// The [`abi::Dispatch`] of the interface `I`: the function the base calls a registration of
/// `I` through.
#[cfg(target_arch = "wasm32")]
extern "C" fn trampoline<I: Interface + ?Sized + 'static>(
    entry: usize,
    method: u32,
    input: usize,
    len: usize,
) -> u64 {
    let input = abi::guest::input(input, len);
    abi::guest::give(&dispatched::<I>(entry, method, &input))
}

/// The message of method `method` of the registration `entry` of `I` called on `input`: its
/// result, or its error.
#[cfg(target_arch = "wasm32")]
fn dispatched<I: Interface + ?Sized + 'static>(entry: usize, method: u32, input: &[u8]) -> Vec<u8> {
    // SAFETY: the base passes back the `entry` that `register::<I>` made of a `Box<Box<I>>`,
    // which no other call borrows: an instance runs one call at a time.
    let implementation = unsafe { &mut **(entry as *mut Box<I>) };

    match I::dispatch(implementation, method, input) {
        Ok(output) => output,
        Err(error) => abi::encode(&Err::<(), String>(error.to_string())).unwrap_or_default(),
    }
}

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
