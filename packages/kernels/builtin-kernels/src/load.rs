//! Built-in weight loader (`load/safetensors`) and host memory storage tier (`Tier: host`).

use std::collections::BTreeMap;
use std::sync::Mutex;

use evoserve::checkpoint::{Load, LoadArgs};
use evoserve::kernel::Kernel;
use evoserve::tensor::{DType, Tensor};
use evoserve::tier::{Key, Tier};
use evoserve::{Error, Result, base, register};

/// Default safetensors weight loader registered at `load/safetensors`.
///
/// Reads the checkpoint shard via [`evoserve::checkpoint::Weights::stored`] and delivers it in the
/// element type the model computes with ([`LoadArgs::dtype`]), as `load/dummy` makes it:
///
/// - a floating-point tensor stored in another floating-point type (BF16, F16, F32) is read
///   converted by the base, each element rounded to nearest even, so the stored type is never
///   held beside it;
/// - bytes stored as another byte type (U8, FP8) and 32-bit integers stored as the other 32-bit
///   integer type are the same bits, viewed as the type the model reads them as;
/// - any other pair is refused, naming both types, so a model never computes on a type it did not
///   ask for.
///
/// A tensor stored in the requested type is checked against the model's declared shard shape.
pub(crate) struct SafetensorsLoad;

impl Kernel<Load> for SafetensorsLoad {
    fn launch(&self, a: LoadArgs<'_>) -> Result<()> {
        // The base reads a floating tensor in the requested floating type, converted as it
        // reads it; any other comes in its stored type, which is viewed or refused below.
        let stored = a.weights.stored(a.parallel, a.shape, a.dtype)?;
        let held = stored.dtype();
        let expected = a.weights.extents(a.shape);
        if !a.shape.is_empty() && stored.shape() != expected {
            return Err(Error::new(format!(
                "load/safetensors `{}`: expected shape {:?}, checkpoint holds {:?}",
                a.weights.path(),
                expected,
                stored.shape(),
            )));
        }
        if held == a.dtype {
            *a.loaded = Some(stored);
            return Ok(());
        }

        let bytes = |dtype: DType| matches!(dtype, DType::U8 | DType::Fp8);
        let integers = |dtype: DType| matches!(dtype, DType::I32 | DType::U32);
        if (bytes(held) && bytes(a.dtype)) || (integers(held) && integers(a.dtype)) {
            *a.loaded = Some(stored.view_as(a.dtype)?);
            return Ok(());
        }
        Err(Error::new(format!(
            "load/safetensors `{}`: the model computes with {:?}, and the checkpoint holds \
             {held:?}, which no conversion or view of the same bits turns into it",
            a.weights.path(),
            a.dtype,
        )))
    }
}

/// Built-in in-memory storage tier registered at `"host"`.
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
