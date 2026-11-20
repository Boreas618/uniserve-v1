//! Tiers: where the base keeps blocks that are not on a device (`specs/core.md` §5.2–§5.4).
//!
//! A shared block is named by its [`Key`]. When a request maps a key no device holds, the base
//! asks the registered tiers for it, and when it needs room it moves a shared block to one. A
//! tier is a registration under `Tier` like any other: host memory and remote stores are
//! registrations, and a package such as `mock` registers one the same way.

use serde::{Deserialize, Serialize};

use crate::Result;
use crate::interface;
use crate::tensor::Tensor;

/// The key of a shared block: the digest of what its content is a function of.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub struct Key(pub [u8; 32]);

/// One place blocks are kept outside the devices.
#[interface]
pub trait Tier: Send {
    /// Whether the tier holds the block `key` names.
    fn holds(&self, key: &Key) -> bool;

    /// Writes the content `key` names into `block`, a private block the base allocated for it.
    fn get(&self, key: &Key, block: &mut Tensor) -> Result<()>;

    /// Keeps the content of `block` under `key`.
    fn put(&self, key: &Key, block: &Tensor) -> Result<()>;
}
