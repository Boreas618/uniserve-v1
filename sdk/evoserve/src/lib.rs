//! The interface crate of EvoServe packages.
//!
//! A package is a library crate that implements interfaces and registers its implementations in
//! one `register` function. A deployment is a program: its `main` calls the `register` of the
//! packages it is composed of. The base builds the deployment into one WebAssembly module and
//! runs `main` once in each instance of it.
//!
//! This crate holds only mechanism, standard interfaces, and the boundary ABI
//! ([The numerical library](../../docs/architecture.md#the-numerical-library)):
//!
//! - the one mechanism of the core, [`interface`], and operator/kernel dispatch, [`kernel`];
//! - the standard interfaces: [`tier::Tier`], [`model::Model`], [`handler::Handler`],
//!   [`schedule::Schedule`], [`runner::Runner`], [`controller::Controller`], [`probe::Probe`],
//!   [`kv::KvPolicy`], and [`progress::Accept`];
//! - the placement of pages in the arenas of a host: [`allocator::Allocator`];
//! - the calls a package makes to the base: [`checkpoint`], [`compute`], [`stats`], [`tensor`],
//!   and [`mesh`];
//! - the operators the base calls a package's kernels for: the tensor primitives its tensor
//!   library computes with, [`primitives`].
//!
//! Numerical operators and neural network layers live in the independent `layers` crate.

// The handles of base objects (a checkpoint, a compiled module, a graph, a series) are read by
// the base functions, which exist inside a module only.
#![cfg_attr(not(target_arch = "wasm32"), allow(dead_code))]

extern crate self as evoserve;

pub mod abi;
pub mod base;
#[cfg(target_arch = "wasm32")]
mod entropy;
pub mod kernel;
pub mod mesh;
pub mod noise;
pub mod objects;
pub mod observation;
pub mod prelude;
pub mod primitives;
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
    checkpoint, compute, context, controller, handler, kv, media, model, probe, processor,
    progress, runner, sampling, tier,
};
pub use runtime::allocator;
pub use wire::{interface, options};

pub use error::{Error, Result};
/// Decisions the base lends a package: [`decision::Candidates`] in, [`decision::Pick`]s out.
pub use evoserve_core::decision;
pub use evoserve_macros::{Contexts, interface};
