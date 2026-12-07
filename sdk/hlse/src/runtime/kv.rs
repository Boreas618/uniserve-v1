//! KV connector interface: choosing the transfer path of a prefill-to-decode KV transfer.
//!
//! A deployment's KV connector implements [`KvConnector`] and registers it via
//! [`crate::register::policy::kv`]. The decode side's Storage Server hosts the deployment's
//! module through the `registry` runtime and asks it, for each prefill-to-decode transfer,
//! whether the full pages are pushed, read from the prefill replica, or pulled by key from a tier
//! ([`Path`]), and over which [`Transport`]. Where a page lies within the arenas of one host, and
//! which pages move between them, is the allocator's ([`crate::allocator`]).
//!
//! Soft state persists across restarts and module replacements through
//! [`Checkpointable`](crate::Checkpointable).

pub use hlse_core::storage::Medium;
use serde::{Deserialize, Serialize};

pub use crate::abi::Level;
pub use crate::base::log;
use crate::interface;

mod serde_medium {
    use hlse_core::storage::Medium;
    use serde::{Deserialize, Deserializer, Serialize, Serializer};

    #[derive(Serialize, Deserialize)]
    #[serde(remote = "Medium", rename = "Medium", rename_all = "snake_case")]
    enum Wire {
        Device,
        Host,
        Remote,
    }

    pub(super) fn serialize<S: Serializer>(
        value: &Medium,
        serializer: S,
    ) -> Result<S::Ok, S::Error> {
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

/// A prefill-to-decode KV transfer as the decode side's Storage Server sees it once prefill
/// completes: the input of [`KvConnector::route`].
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct Transfer {
    /// The prompt's full pages, which have keys.
    pub pages: u32,
    /// The prompt's tokens after its last full page, which have no key: they and any recurrent
    /// state are pushed or read, never pulled.
    pub tail: u32,
    /// The leading full pages each tier already holds for the decode side.
    pub found: Vec<Found>,
    /// Whether the prefill replica runs on the decode side's node.
    pub local: bool,
    /// The transports both sides share, as the decode side's Storage Server states them.
    pub transports: Vec<Transport>,
}

/// The leading full pages of a transfer one tier holds.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct Found {
    #[serde(with = "serde_medium")]
    pub tier: Medium,
    pub pages: u32,
}

/// How a transfer's full pages reach the decode replica: the output of [`KvConnector::route`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Path {
    /// The prefill writes into pages the decode reserved, overlapping its compute.
    Push(Transport),
    /// The decode reads the pages from the prefill's device memory, under a lease.
    Read(Transport),
    /// The decode pulls the pages by key from the node's host storage or from Mooncake Store.
    Pull(#[serde(with = "serde_medium")] Medium),
}

/// The KV connector interface hosted by Storage Server through the registry.
///
/// Method declaration order defines the ABI dispatch indices (`0..=1`, followed by
/// `Checkpointable` `save`/`restore` at `2..=3`).
#[interface]
pub trait KvConnector: crate::Checkpointable {
    /// Initializes the connector from the deployment's JSON arguments bytes.
    ///
    /// # Errors
    ///
    /// Returns a reason string when `args` does not decode as the connector's configuration.
    fn configure(&mut self, args: &[u8]) -> std::result::Result<(), String>;

    /// Chooses how the full pages of `transfer` reach the decode replica.
    fn route(&mut self, transfer: &Transfer) -> Path;
}
