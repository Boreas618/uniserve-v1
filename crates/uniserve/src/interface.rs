//! The one mechanism of the core: interfaces.
//!
//! An interface is a trait marked `#[interface]`, declared in any crate. The core knows none of
//! them by name. To every function of every interface it does the same five things: it resolves
//! the key to one implementation, runs the call in the instance of the package that implements
//! it, lends the arguments for the call's duration, repoints the key at a step boundary when the
//! deployment is updated, and offers the call's entry and exit to probes.
//!
//! # Keys and priority
//!
//! A key is a path (`"gated_delta_rule"`, `"gated_delta_rule/prefill"`, `"/v1/chat/completions"`).
//! An implementation registered at a path covers every key under it, and a lookup takes the
//! implementation with the longest matching path.
//!
//! At one path, a registration replaces the one before it, as `HashMap::insert` does. The order
//! is the order of the calls a deployment's `main` makes: a package registers the packages it
//! builds on before it registers what it adds, so it covers them, and the deployment covers
//! every package. The table is therefore a function of the deployment's source and of nothing
//! else.
//!
//! # Calls across the module boundary
//!
//! The base calls an implementation through its interface's [`Interface::dispatch`]: the
//! method's index in the trait's declaration order and the message of its arguments
//! ([`crate::abi`]). `#[interface]` writes it for a trait whose arguments and results are
//! messages (`serde` types, borrowed or owned); an interface whose calls lend tensors writes
//! it by hand beside the trait ([`crate::register::Architecture`], [`crate::ops::Kernel`]).

use crate::{Result, abi, base};

/// A trait packages implement and register.
pub trait Interface {
    /// The interface's name, which with a key names one entry of the core's table.
    const NAME: &'static str;

    /// The interface's methods in their declaration order: method `i` is the function
    /// `NAME::METHODS[i]` (`Schedule::pick`), the name a probe attaches to it by.
    const METHODS: &'static [&'static str];

    /// Calls the method `method` of `implementation` on the arguments `input` and returns the
    /// message of its result.
    ///
    /// # Errors
    ///
    /// A method the interface does not declare, or an input that is not its arguments'
    /// message.
    fn dispatch(implementation: &mut Self, method: u32, input: &[u8]) -> Result<Vec<u8>>;
}

/// Registers `implementation` of the interface `I` at the path `key`.
pub fn register<I: Interface + ?Sized + 'static>(key: &str, implementation: Box<I>) {
    // The table holds the implementation behind a thin pointer, which the base hands back to
    // `trampoline::<I>` on every call. A registration lives as long as the instance.
    let entry = Box::into_raw(Box::new(implementation));

    base::register(I::NAME, key, entry as usize, trampoline::<I>);
}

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

/// The [`abi::Dispatch`] of the interface `I` for a built-in package, natively.
#[cfg(not(target_arch = "wasm32"))]
fn trampoline<I: Interface + ?Sized + 'static>(entry: usize, method: u32, input: &[u8]) -> Vec<u8> {
    dispatched::<I>(entry, method, input)
}

/// The message of method `method` of the registration `entry` of `I` called on `input`: its
/// result, or its error.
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
pub fn output<T: serde::Serialize>(value: &T) -> Result<Vec<u8>> {
    abi::encode(&Ok::<&T, String>(value))
}

/// The error of a method index an interface does not declare.
pub fn unknown(interface: &str, method: u32) -> crate::Error {
    crate::Error::new(format!("{interface} declares no method {method}"))
}
