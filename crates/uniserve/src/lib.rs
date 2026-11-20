//! The interface crate of UniServe packages.
//!
//! A package is a library crate that implements interfaces and registers its implementations in
//! one `register` function. A deployment is a program: its `main` calls the `register` of the
//! packages it is composed of. The base builds the deployment into one WebAssembly module and
//! runs `main` once in each instance of it.
//!
//! This crate holds what every package is written against:
//!
//! - the one mechanism of the core, [`interface`]: a trait is an interface, an implementation is
//!   registered under a key, and every call to it goes through the base;
//! - the standard interfaces: [`model::Model`], [`schedule::Schedule`], [`runner::Runner`] and
//!   [`handler::Handler`], which the base's loop calls, and [`video::Video`], which a video
//!   model states its pipeline and the rules of its requests through; [`probe::Probe`] and
//!   [`controller::Controller`], which the core's two actions on packages call; and
//!   [`ops::Kernel`] and [`handler::Processor`], which packages call;
//! - the calls a package makes to the base: [`compute`] and [`stats`];
//! - the layer library models are written with: [`tensor`], [`ops`] and [`nn`].
//!
//! Everything the base provides is reached through [`base`], whose functions are the imports of
//! a package's module; [`abi`] states their byte layout and the exports the base calls a
//! package through. Natively (outside a module) this crate holds the types the base and its
//! packages share, and a call to the base fails with [`Error`].

// The handles of base objects (a checkpoint, a compiled module, a graph, a series) are read by
// the base functions, which exist inside a module only.
#![cfg_attr(not(target_arch = "wasm32"), allow(dead_code))]

extern crate self as uniserve;

pub mod abi;
pub mod base;
pub mod mesh;
pub mod nn;
pub mod objects;
pub mod ops;
pub mod prelude;
pub mod register;
pub mod request;
mod runtime;
pub mod schedule;
pub mod stats;
pub mod tensor;
mod wire;

pub mod error {
    //! The error of a package's call.

    use std::fmt;

    use serde::{Deserialize, Serialize};

    /// Why a call of a package, or a call it made to the base, failed. It crosses the module
    /// boundary as its message.
    #[derive(Debug, Serialize, Deserialize)]
    #[serde(transparent)]
    pub struct Error {
        message: String,
    }

    impl Error {
        /// An error that states `message`.
        pub fn new(message: impl Into<String>) -> Self {
            Self {
                message: message.into(),
            }
        }
    }

    impl fmt::Display for Error {
        fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
            formatter.write_str(&self.message)
        }
    }

    impl std::error::Error for Error {}

    /// The result of a package's call.
    pub type Result<T> = std::result::Result<T, Error>;

    impl From<serde_json::Error> for Error {
        fn from(error: serde_json::Error) -> Self {
            Error::new(error.to_string())
        }
    }
}

pub mod time {
    //! The base's clock.

    use std::ops::Sub;

    use serde::{Deserialize, Serialize};

    pub use std::time::Duration;

    /// An instant of the base's clock: nanoseconds since the UNIX epoch, the one clock of every
    /// process and host of a deployment, so an instant one process states and one another states
    /// compare.
    #[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
    pub struct Instant(pub(crate) u64);

    impl Instant {
        /// The instant `nanos` nanoseconds after the UNIX epoch.
        pub const fn from_nanos(nanos: u64) -> Self {
            Self(nanos)
        }

        /// Nanoseconds since the UNIX epoch.
        pub const fn as_nanos(self) -> u64 {
            self.0
        }

        /// The base's clock now.
        pub fn now() -> Self {
            Self(crate::base::now())
        }
    }

    impl Sub for Instant {
        type Output = Duration;

        fn sub(self, earlier: Self) -> Duration {
            Duration::from_nanos(self.0.saturating_sub(earlier.0))
        }
    }

    /// `seconds` whole seconds.
    pub const fn secs(seconds: u64) -> Duration {
        Duration::from_secs(seconds)
    }
}

pub use runtime::{
    checkpoint, compute, context, controller, handler, kv, model, probe, runner, speculative, video,
};
pub use wire::{interface, options, phase};

pub use error::{Error, Result};
pub use uniserve_macros::{State, interface};
