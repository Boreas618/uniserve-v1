//! Built-in weight loader (`load/safetensors`) and host memory storage tier (`Tier: host`).

use std::collections::BTreeMap;
use std::sync::Mutex;

use uniserve::checkpoint::{Load, LoadArgs};
use uniserve::kernel::Kernel;
use uniserve::tensor::Tensor;
use uniserve::tier::{Key, Tier};
use uniserve::{Error, Result, base, register};

/// Default safetensors weight loader registered at `load/safetensors`.
///
/// Reads the checkpoint shard via [`uniserve::checkpoint::Weights::stored`] and verifies that its
/// shape matches the model constructor's declared shard shape when the stored element type matches
/// the requested compute dtype.
pub(crate) struct SafetensorsLoad;

impl Kernel<Load> for SafetensorsLoad {
    fn launch(&self, a: LoadArgs<'_>) -> Result<()> {
        let stored = a.weights.stored(a.parallel)?;
        if !a.shape.is_empty() && stored.dtype() == a.dtype && stored.shape() != a.shape {
            return Err(Error::new(format!(
                "load/safetensors `{}`: expected shape {:?}, checkpoint holds {:?}",
                a.weights.path(),
                a.shape,
                stored.shape(),
            )));
        }
        *a.loaded = Some(stored);
        Ok(())
    }
}

/// Built-in in-memory storage tier registered at `"host"` (`specs/core.md` §5.4).
///
/// Stores block payloads keyed by 32-byte content digest in host memory, providing the real
/// counterpart to `packages/mock`'s `"mock"` tier.
pub(crate) struct HostTier {
    blocks: Mutex<BTreeMap<Key, Vec<u8>>>,
}

impl HostTier {
    pub(crate) fn new() -> Self {
        Self {
            blocks: Mutex::new(BTreeMap::new()),
        }
    }
}

impl Default for HostTier {
    fn default() -> Self {
        Self::new()
    }
}

impl Tier for HostTier {
    fn holds(&self, key: &Key) -> bool {
        self.blocks
            .lock()
            .map(|guard| guard.contains_key(key))
            .unwrap_or(false)
    }

    fn get(&self, key: &Key, block: &mut Tensor) -> Result<()> {
        let bytes = {
            let guard = self
                .blocks
                .lock()
                .map_err(|_| Error::new("host tier lock poisoned"))?;
            guard
                .get(key)
                .cloned()
                .ok_or_else(|| Error::new("host tier does not hold key"))?
        };
        let shape = block.shape();
        let dtype = block.dtype();
        let host = Tensor::from_bytes(&bytes, &shape, dtype)?;
        base::copy(block.handle(), host.handle())
    }

    fn put(&self, key: &Key, block: &Tensor) -> Result<()> {
        let bytes = block.read_bytes()?;
        let mut guard = self
            .blocks
            .lock()
            .map_err(|_| Error::new("host tier lock poisoned"))?;
        guard.insert(*key, bytes);
        Ok(())
    }
}

pub(crate) fn register() {
    register::kernel::<Load>("safetensors", SafetensorsLoad);
    register::tier("host", HostTier::new());
}
