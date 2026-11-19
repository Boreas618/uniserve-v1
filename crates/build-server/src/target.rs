//! What a module is compiled for.
//!
//! A module's directory in the store has one more name after the revision, the
//! target (design section 5.3): `wasm32-unknown-unknown` for a program's
//! module, which its host's wasmtime compiles for the host's own target
//! ([`Target::host`]) when it loads it.

use std::fmt;

use serde::{Deserialize, Serialize};

/// The target a program's module is built for.
pub const WASM: &str = "wasm32-unknown-unknown";

/// A target a module is built and stored for, such as [`WASM`].
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub struct Target(String);

impl Target {
    pub fn new(name: impl Into<String>) -> Self {
        Self(name.into())
    }

    pub fn as_str(&self) -> &str {
        &self.0
    }

    /// This host's Rust target triple, such as `aarch64-unknown-linux-gnu`: the
    /// target the host's own code runs on, which a wasm32 module is compiled
    /// for when its runtime loads it. It is the triple this crate was compiled
    /// for, which its build script records.
    pub fn host() -> Self {
        Self(env!("BUILD_SERVER_HOST_TARGET").to_owned())
    }

    /// The target a program's module is built for, [`WASM`].
    pub fn wasm() -> Self {
        Self(WASM.to_owned())
    }
}

impl fmt::Display for Target {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(&self.0)
    }
}
