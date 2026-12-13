//! Who holds the storage of each KV cache segment, as the server's ledger records it: what
//! decides whether an entry of a buffer pool's segment table is held by anything live
//! (`Deployment::orphaned`), when a grant meets it in its way or a closed session's entries are
//! reclaimed.
//!
//! An epoch holds a segment's storage on this host when it retains a tensor of a storage created
//! for the segment, or when a process of it allocated such a storage and has not put it yet. The
//! index keeps that per deployment and segment as the ledger's storages change: the server
//! recounts each storage an input touched ([`super::quota::Tally`]), and the storage's
//! contribution here moves with it. A question costs a lookup, not a walk over every storage and
//! tensor of the ledger, which on a loaded host made every grant cost milliseconds of the main
//! loop.
//!
//! The index lives on the main loop's side and the buffer pools' thread reads it while the main
//! loop waits on the thread's answer (`polling::Thread::call`), so the two never contend.

use std::collections::{BTreeMap, BTreeSet};
use std::sync::{Arc, Mutex, MutexGuard};

use ::storage::protocol::Segment;
use hlse_core::device_storage::DeploymentId;

/// The storages of each KV cache segment of each deployment on this host, and the epochs that
/// hold them, as the ledger stands: equal to a walk over every storage the ledger holds whose
/// backing names a segment, counting the epochs that retain its tensors and the epoch of a
/// process whose allocation it is.
#[derive(Debug, Default)]
pub(super) struct SegmentIndex {
    segments: BTreeMap<(DeploymentId, Segment), SegmentRefs>,
}

/// The storages of one segment: how many the ledger holds, and for each epoch how many of them
/// it holds. Counts rather than sets, so that one storage's contribution leaves without
/// disturbing another's.
#[derive(Debug, Default)]
struct SegmentRefs {
    storages: usize,
    epochs: BTreeMap<u64, usize>,
}

impl SegmentIndex {
    /// Counts a storage of `segment` that `owner` owns, held by `epochs` (each once).
    pub(super) fn add(&mut self, owner: DeploymentId, segment: Segment, epochs: &[u64]) {
        let held = self.segments.entry((owner, segment)).or_default();
        held.storages += 1;
        for epoch in epochs {
            *held.epochs.entry(*epoch).or_default() += 1;
        }
    }

    /// Stops counting a storage that [`Self::add`] counted with the same arguments.
    pub(super) fn remove(&mut self, owner: DeploymentId, segment: Segment, epochs: &[u64]) {
        let Some(held) = self.segments.get_mut(&(owner, segment)) else {
            return;
        };
        held.storages -= 1;
        for epoch in epochs {
            if let Some(count) = held.epochs.get_mut(epoch) {
                *count -= 1;
                if *count == 0 {
                    held.epochs.remove(epoch);
                }
            }
        }
        if held.storages == 0 {
            self.segments.remove(&(owner, segment));
        }
    }
}

/// What a request of `deployment`'s pool reads of who holds its tables' memory: the live epochs,
/// as the server knows them when it hands the request to the buffer pools' thread, and the
/// index ([`SegmentIndex`]), read while the main loop waits for the thread.
#[derive(Clone, Debug)]
pub(in crate::server) struct SegmentHolders {
    /// The live epochs: those the deployment's claim names, and those with a session of the
    /// pool open or waiting for its engine's processes.
    live: BTreeSet<u64>,
    deployment: DeploymentId,
    index: Arc<Mutex<SegmentIndex>>,
}

impl SegmentHolders {
    /// The holders of `deployment`'s segments: `live` epochs, and who holds each segment's
    /// storage as `index` states it.
    pub(super) fn new(
        live: BTreeSet<u64>,
        deployment: DeploymentId,
        index: Arc<Mutex<SegmentIndex>>,
    ) -> Self {
        Self {
            live,
            deployment,
            index,
        }
    }

    /// Reads the holders, the index locked until the view is dropped.
    pub(in crate::server) fn read(&self) -> Holders<'_> {
        Holders {
            live: &self.live,
            deployment: self.deployment,
            index: ::service::lock(&self.index),
        }
    }
}

/// A read of [`SegmentHolders`].
pub(in crate::server) struct Holders<'a> {
    live: &'a BTreeSet<u64>,
    deployment: DeploymentId,
    index: MutexGuard<'a, SegmentIndex>,
}

impl Holders<'_> {
    /// The epochs that hold storage of `segment` on this host; `None` when the ledger holds none
    /// of its storage.
    fn epochs(&self, segment: Segment) -> Option<impl Iterator<Item = u64> + '_> {
        self.index
            .segments
            .get(&(self.deployment, segment))
            .map(|held| held.epochs.keys().copied())
    }

    /// Whether this host's ledger holds storage of `segment`, whoever holds it.
    pub(in crate::server) fn stored(&self, segment: Segment) -> bool {
        self.epochs(segment).is_some()
    }

    /// Whether `epoch` holds storage of `segment` on this host.
    pub(in crate::server) fn holds(&self, segment: Segment, epoch: u64) -> bool {
        self.epochs(segment)
            .is_some_and(|mut epochs| epochs.any(|held| held == epoch))
    }

    /// Whether a live epoch other than `except` holds storage of `segment` on this host.
    pub(in crate::server) fn held_live(&self, segment: Segment, except: Option<u64>) -> bool {
        self.epochs(segment).is_some_and(|mut epochs| {
            epochs.any(|epoch| self.live.contains(&epoch) && Some(epoch) != except)
        })
    }

    /// Whether `epoch` is live.
    pub(in crate::server) fn live(&self, epoch: u64) -> bool {
        self.live.contains(&epoch)
    }
}
