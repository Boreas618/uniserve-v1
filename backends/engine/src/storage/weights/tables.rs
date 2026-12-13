//! Writable post-load model-table staging lifecycle (`TableStaging`).
//!
//! Tracks writable device tables allocated during a load (`loading`), promoted to serving
//! (`serving`), or staged for replacement commit/rollback (`staged`), ensuring every replacement
//! table is byte-verified against its serving counterpart before commit.

use platform::Background;
use std::sync::Arc;

use service::lock;
use weights::{Shape, Tensor, WeightKey};

use super::WeightStore;
use super::layout::byte_length;
use crate::error::{Error, Result};
use crate::storage::allocation::Storage;

/// A table a model writes after its load ([`weights::RetainedWeights::writable`]): device storage of
/// this process alone, under the key the load asked it by.
#[derive(Clone)]
pub(super) struct Written {
    pub(super) key: WeightKey,
    pub(super) storage: Arc<Storage>,
    /// The table's bytes, from the storage's first: the storage is rounded up to the allocation
    /// granularity.
    pub(super) length: usize,
}

/// Lifecycle state for writable tables allocated during weight loads.
#[derive(Default)]
pub(super) struct TableStaging {
    /// The tables the serving model writes after its load, released when a replacement commits.
    pub(super) serving: Option<Vec<Written>>,
    /// Writable tables allocated during the load currently in progress.
    pub(super) loading: Vec<Written>,
    /// Writable tables from a completed replacement load awaiting commit or rollback.
    pub(super) staged: Option<Vec<Written>>,
}

impl WeightStore {
    /// States the address ranges of `loaded`, the tables a load just wrote, to the launch
    /// fingerprints (`ops::fingerprint::equate`): a table of a replacement load whose key, length
    /// and bytes are a serving table's folds as that table, so a graph captured over the serving
    /// table fingerprints as one the replacement model would capture; any other table folds as
    /// itself. Each range is kept by its storage: once a commit or a rollback released a table
    /// and no graph holds it (`ops::Context::take_referenced`), its addresses fold as plain
    /// addresses again.
    ///
    /// The load's writes have completed: what fills a table is issued on this store's stream or
    /// copied synchronously while `Model::open` runs, and the stream is waited for first.
    ///
    /// # Errors
    ///
    /// When the stream cannot be waited for or a table cannot be read.
    pub(super) fn equate(
        &self,
        background: &Background,
        loaded: &[Written],
        serving: Option<&[Written]>,
    ) -> Result<()> {
        if !loaded.is_empty() && serving.is_some() {
            self.stream.synchronize()?;
        }
        for table in loaded {
            let address = table.storage.address();
            let earlier = serving
                .into_iter()
                .flatten()
                .find(|held| held.key == table.key && held.length == table.length);
            let canonical = match earlier {
                Some(held) if self.read(background, held)? == self.read(background, table)? => {
                    ops::fingerprint::canonical(held.storage.address())
                }
                _ => address,
            };
            let table_lease = table.storage.lease().narrow(address, table.length as u64)?;
            ops::fingerprint::equate(&table_lease, canonical);
        }
        Ok(())
    }

    /// The bytes of `table`, read to the host on this store's stream.
    fn read(&self, background: &Background, table: &Written) -> Result<Vec<u8>> {
        let mut bytes = vec![0_u8; table.length];
        let from = table.storage.lease().slice(0, table.length as u64)?;
        platform::copy_to_host(background, &mut bytes, &from, &self.stream)?;
        Ok(bytes)
    }

    /// Promotes the staged writable tables of a committed replacement model, dropping the
    /// superseded serving model's writable device allocations.
    pub(crate) fn commit_tables(&self) {
        let replaced = {
            let mut state = lock(&self.state);
            state
                .tables
                .staged
                .take()
                .and_then(|staged| state.tables.serving.replace(staged))
        };
        drop(replaced);
    }

    /// Releases the staged writable tables of a rolled-back or discarded replacement model.
    pub(crate) fn release_tables(&self) {
        let released = lock(&self.state).tables.staged.take();
        drop(released);
    }

    /// A table of `shape` elements, all zero, in device storage of this process that kernels
    /// may write: the device zeroes it, so no host bytes are produced or copied for it.
    pub(super) fn table(
        &self,
        background: &Background,
        key: &WeightKey,
        shape: &Shape,
    ) -> Result<Tensor> {
        let length = usize::try_from(byte_length(key, shape)?).map_err(|_| {
            Error::Invalid(format!("{:?} elements overflow a length", shape.dims()))
        })?;

        let storage = Storage::linear(background, self.device, length)?;
        let zeroed = storage.lease().slice(0, length as u64)?;
        platform::fill_u8(&zeroed, 0, &self.stream)?.wait()?;

        let tensor = ops::retained(
            &storage.lease(),
            shape.clone(),
            key.dtype,
            &ops::cuda(self.device.0 as usize),
        )?;

        let mut state = lock(&self.state);
        state.order.push((key.clone(), true));
        state.tables.loading.push(Written {
            key: key.clone(),
            storage,
            length,
        });
        Ok(tensor)
    }
}
