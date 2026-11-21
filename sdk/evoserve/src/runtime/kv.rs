//! KV handoff policy interface: the path of a prefill-to-decode handoff.
//!
//! A deployment's KV policy implements [`KvPolicy`] and registers it via
//! [`crate::register::kv`]. The decode side's Storage Server hosts the deployment's module
//! through the unified `registry` runtime and asks it, for each prefill-to-decode handoff,
//! whether the full pages are pushed, read from the prefill replica, or pulled by key from a tier
//! ([`Path`]), and over which [`Transport`]. Where a page lies within the arenas of one host, and
//! which pages move between them, is the allocator's ([`crate::allocator`]).
//!
//! A policy's state is persisted across restarts and module replacements via [`KvPolicy::save`]
//! and [`KvPolicy::restore`] as JSON bytes.

use serde::{Deserialize, Serialize};
pub use evoserve_core::storage::Medium;

pub use crate::abi::Level;
pub use crate::base::log;
use crate::interface;

mod serde_medium {
    use serde::{Deserialize, Deserializer, Serialize, Serializer};
    use evoserve_core::storage::Medium;

    #[derive(Serialize, Deserialize)]
    #[serde(remote = "Medium", rename = "Medium", rename_all = "snake_case")]
    enum Wire {
        Device,
        Host,
        #[serde(alias = "store")]
        Remote,
    }

    pub(super) fn serialize<S: Serializer>(value: &Medium, serializer: S) -> Result<S::Ok, S::Error> {
        Wire::serialize(value, serializer)
    }

    pub(super) fn deserialize<'de, D: Deserializer<'de>>(
        deserializer: D,
    ) -> Result<Medium, D::Error> {
        Wire::deserialize(deserializer)
    }
}

/// A transfer implementation.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Transport {
    /// NIXL.
    Nixl,
    /// Mooncake Transfer Engine.
    Mooncake,
}

/// A handoff, as the decode side's Storage Server sees it when the prefill has computed the
/// prompt: the input of [`KvPolicy::handoff`].
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct Handoff {
    /// The prompt's full pages, which have keys.
    pub pages: u32,
    /// The prompt's tokens after its last full page, which have no key: they and any recurrent
    /// state are pushed or read, never pulled.
    pub tail: u32,
    /// The leading full pages each tier already holds for the decode side.
    pub found: Vec<Found>,
    /// Whether the prefill replica runs on the decode side's node.
    pub local: bool,
    /// The transports both sides have, as the decode side's Storage Server states them (its
    /// `storage_config.handoff_transports`, which every node of the deployment shares).
    pub transports: Vec<Transport>,
}

/// The leading full pages of a handoff one tier holds.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct Found {
    #[serde(with = "serde_medium")]
    pub tier: Medium,
    pub pages: u32,
}

/// How a handoff's full pages reach the decode replica: the output of [`KvPolicy::handoff`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Path {
    /// The prefill writes into pages the decode reserved, overlapping its compute.
    Push(Transport),
    /// The decode reads the pages from the prefill's device memory, under a lease.
    Read(Transport),
    /// The decode pulls the pages by key from the node's host memory or from Mooncake Store.
    Pull(#[serde(with = "serde_medium")] Medium),
}

/// The KV handoff policy interface hosted by every Storage Server through the unified registry.
///
/// Method declaration order defines the ABI dispatch indices (`0..=3`).
#[interface]
pub trait KvPolicy {
    /// Initializes the policy from the deployment's JSON arguments bytes.
    ///
    /// # Errors
    ///
    /// Returns a reason string when `args` does not decode as the policy's configuration.
    fn configure(&mut self, args: &[u8]) -> std::result::Result<(), String>;

    /// Chooses how the full pages of `handoff` reach the decode replica.
    fn handoff(&mut self, handoff: &Handoff) -> Path;

    /// Serializes the policy's state as JSON bytes for persistence across restarts and module
    /// replacements.
    ///
    /// # Errors
    ///
    /// Returns a reason string if serialization fails.
    fn save(&self) -> std::result::Result<Vec<u8>, String>;

    /// Restores the policy's state from JSON bytes produced by [`Self::save`].
    ///
    /// # Errors
    ///
    /// Returns a reason string when `state` does not decode as this policy's state type; the
    /// host then initializes the policy anew via [`Self::configure`].
    fn restore(&mut self, state: &[u8]) -> std::result::Result<(), String>;
}
