//! The storage tier of host memory (`Tier` at `"host"`): the shared blocks the base moves off
//! the devices, kept by their key in the memory of the instance that registered it, and copied
//! back into a block the base allocates when a request maps their key again.

use std::cell::RefCell;
use std::collections::BTreeMap;

use hlse::tensor::Tensor;
use hlse::tier::{Key, Tier};
use hlse::{Error, Result, base, register};

/// The blocks the host cache holds, by key. A module's instance runs one call at a time, so the
/// map is borrowed by one call at a time.
#[derive(Default)]
pub struct HostCache {
    blocks: RefCell<BTreeMap<Key, Vec<u8>>>,
}

impl Tier for HostCache {
    fn holds(&self, key: &Key) -> bool {
        self.blocks.borrow().contains_key(key)
    }

    fn get(&self, key: &Key, block: &mut Tensor) -> Result<()> {
        let bytes = self
            .blocks
            .borrow()
            .get(key)
            .cloned()
            .ok_or_else(|| Error::new("the host tier holds no block of this key"))?;
        let host = Tensor::from_bytes(&bytes, &block.shape(), block.dtype())?;
        base::copy(block.handle(), host.handle())
    }

    fn put(&self, key: &Key, block: &Tensor) -> Result<()> {
        let bytes = block.read_bytes()?;
        self.blocks.borrow_mut().insert(*key, bytes);
        Ok(())
    }
}

/// Registers the host cache tier at `"host"`.
pub fn register() {
    register::tier("host", HostCache::default());
}
