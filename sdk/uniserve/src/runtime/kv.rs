//! KV movement policy interface: handoff path selection and periodic
//! cluster tiering.
//!
//! A deployment's KV policy implements [`KvPolicy`] and registers it via
//! [`crate::register::kv`]. Every Storage Server hosts the deployment's module through the
//! unified `registry` runtime and invokes it at two hooks:
//!
//! - **handoff**, on the decode side's Storage Server for each prefill-to-decode handoff:
//!   whether full pages are pushed, read from the prefill replica, or pulled by key from a tier
//!   ([`Path`]), and over which [`Transport`];
//! - **tiering**, every period on the leader node's Storage Server over the cluster
//!   [`Directory`]: which pages to move, copy, prefetch, or demote ([`Move`]).
//!
//! A policy's state is persisted across restarts and module replacements via [`KvPolicy::save`]
//! and [`KvPolicy::restore`] as JSON bytes.

use std::fmt;
use std::hash::{Hash, Hasher};

use serde::{Deserialize, Serialize};
pub use uniserve_core::storage::Medium;

pub use crate::abi::Level;
pub use crate::base::log;
use crate::interface;
use crate::time::Instant;

mod serde_medium {
    use serde::{Deserialize, Deserializer, Serialize, Serializer};
    use uniserve_core::storage::Medium;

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

/// A page's content key: the digest of the chain of pages before it, its cache group, its
/// modality and its tokens, rooted at the group's seed and the request's isolation key. Two
/// pages with one key hold the same KV.
#[derive(Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
pub struct Key(pub [u8; 32]);

impl fmt::Debug for Key {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        for byte in &self.0[..6] {
            write!(formatter, "{byte:02x}")?;
        }
        Ok(())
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

/// The input of [`KvPolicy::tiering`]: the step's instant and the cluster directory.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct Tiering {
    pub time: Instant,
    pub directory: Directory,
}

/// The cluster directory: which pages each node of the deployment holds on each of its tiers, as
/// the nodes last reported them, and which pages Mooncake Store holds, as its master's object
/// events stated them. It may lag the pages' authoritative state on their nodes and in the
/// store, which costs only reuse: a page a move names that is gone is skipped.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct Directory {
    /// Every node that reported, the node of the Storage Server that steps the hook first.
    pub nodes: Vec<Node>,
    /// The pages Mooncake Store holds; empty when the directory subscribes to no master's
    /// events (`kv_cache_config.mooncake.events`).
    #[serde(default)]
    pub store: Vec<Key>,
}

/// One node of the directory.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct Node {
    /// The node's host name.
    pub name: String,
    /// What it holds on its device and host tiers.
    pub tiers: Vec<Holding>,
}

/// The pages one tier of a node holds.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct Holding {
    #[serde(with = "serde_medium")]
    pub tier: Medium,
    /// The keys it holds, least recently used first.
    pub keys: Vec<Key>,
    /// The pages it can hold.
    pub capacity: u64,
}

/// One KV action of [`KvPolicy::tiering`]: the page `key` goes from one place to another, and
/// stays at its source when `copy`. A move to a lower tier of the same node is a demotion; a
/// copy toward the replica a waiting request will run on is a prefetch.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct Move {
    pub key: Key,
    pub from: Location,
    pub to: Location,
    pub copy: bool,
}

/// A place a page is held: a node, by its index in [`Directory::nodes`], and a tier.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct Location {
    pub node: usize,
    #[serde(with = "serde_medium")]
    pub tier: Medium,
}

impl Hash for Location {
    fn hash<H: Hasher>(&self, state: &mut H) {
        self.node.hash(state);
        let tag: u8 = match self.tier {
            Medium::Device => 0,
            Medium::Host => 1,
            Medium::Remote => 2,
        };
        tag.hash(state);
    }
}

/// The KV movement policy interface hosted by every Storage Server through the unified registry.
///
/// Method declaration order defines the ABI dispatch indices (`0..=4`).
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

    /// Chooses page movements across the cluster directory for one tiering period.
    fn tiering(&mut self, tiering: &Tiering) -> Vec<Move>;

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
