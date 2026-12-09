//! Active GPU reclaim pressure and temporary switch-time host region accounting.

use std::collections::{BTreeMap, BTreeSet};

/// One temporary switch-time host region attached via Interface v19 `AttachHost`.
#[derive(Clone, Debug)]
pub(super) struct TemporaryHost {
    pub(super) class: u8,
    pub(super) name: String,
    pub(super) region_number: u8,
    pub(super) limit_units: u32,
    pub(super) active_units: u32,
    pub(super) limit_bytes: u64,
}

/// State of active switch-time reclaim and temporary host regions for one engine process.
#[derive(Default)]
pub(crate) struct SwitchHostState {
    /// GPUs currently under an active Storage Server reclaim request.
    pub(super) active_gpus: BTreeSet<[u8; 16]>,
    /// Latest coalesced reclaim byte demand per GPU awaiting execution on the serial loop.
    pub(super) pending_reclaim: BTreeMap<[u8; 16], u64>,
    /// GPUs that already have a serial-loop reclaim task queued.
    serial_queued: BTreeSet<[u8; 16]>,
    /// Monotonic per-GPU generation incremented on every `Event::Reclaim` and `Event::LiftReclaim`
    /// so a stale `LiftReclaim` queued before a newer `Event::Reclaim` never triggers `grow` or
    /// detaches temporary host regions.
    gpu_gen: BTreeMap<[u8; 16], u64>,
    /// Temporary switch-time host regions attached because the deployment runs with
    /// `host_tier = false`.
    pub(super) attached: Vec<TemporaryHost>,
}

impl SwitchHostState {
    /// Records the latest Storage Server reclaim demand for `gpu`, returning `true` when the
    /// caller should enqueue a new serial-loop reclaim job for `gpu`.
    ///
    /// Replaces any queued demand with the server's latest authoritative remaining shortfall so a
    /// smaller post-release residual shortfall (`Event::Reclaim`) supersedes a stale larger
    /// pre-release demand instead of over-shrinking.
    pub(crate) fn enqueue_reclaim(&mut self, gpu: [u8; 16], bytes: u64) -> bool {
        let generation = self.gpu_gen.entry(gpu).or_insert(0);
        *generation = generation.wrapping_add(1);
        self.active_gpus.insert(gpu);
        self.pending_reclaim.insert(gpu, bytes);
        self.serial_queued.insert(gpu)
    }

    /// Cancels any queued-not-yet-started reclaim demand for `gpu`, clears `gpu` from
    /// `active_gpus` and `serial_queued`, and returns the monotonic lift generation so the serial
    /// task can skip stale lifts superseded by a newer `Event::Reclaim`.
    pub(crate) fn clear_pending(&mut self, gpu: [u8; 16]) -> u64 {
        let generation = self.gpu_gen.entry(gpu).or_insert(0);
        *generation = generation.wrapping_add(1);
        self.pending_reclaim.remove(&gpu);
        self.active_gpus.remove(&gpu);
        self.serial_queued.remove(&gpu);
        *generation
    }

    /// Whether any GPU of this engine is currently under an active Storage Server reclaim window.
    pub(crate) fn has_active_reclaim(&self) -> bool {
        !self.active_gpus.is_empty()
    }

    /// Current monotonic signal generation for `gpu` (`0` if never signaled).
    fn current_gen(&self, gpu: [u8; 16]) -> u64 {
        self.gpu_gen.get(&gpu).copied().unwrap_or(0)
    }

    /// Whether `lift_gen` is still the latest signal for `gpu` (no newer `Event::Reclaim` or
    /// `Event::LiftReclaim` superseded it).
    pub(super) fn is_current_lift(&self, gpu: [u8; 16], lift_gen: u64) -> bool {
        self.current_gen(gpu) == lift_gen
    }

    /// Per attached class: `(active_units, limit_units)` currently pinned in the temporary switch
    /// host regions.
    pub(super) fn attached_units(&self) -> BTreeMap<u8, (u32, u32)> {
        self.attached
            .iter()
            .map(|entry| (entry.class, (entry.active_units, entry.limit_units)))
            .collect()
    }

    /// Per attached class: Storage Server region number assigned on initial attach/adopt.
    pub(super) fn attached_region_numbers(&self) -> BTreeMap<u8, u8> {
        self.attached
            .iter()
            .map(|entry| (entry.class, entry.region_number))
            .collect()
    }

    /// Combined sparse `limit` byte footprint of all currently attached temporary switch-time host
    /// regions.
    pub(super) fn attached_bytes(&self) -> u64 {
        self.attached
            .iter()
            .fold(0u64, |acc, entry| acc.saturating_add(entry.limit_bytes))
    }

    /// Pops the queued reclaim demand for `gpu` when its serial task starts.
    pub(super) fn take_queued(&mut self, gpu: [u8; 16]) -> Option<u64> {
        self.serial_queued.remove(&gpu);
        self.pending_reclaim.remove(&gpu)
    }

    /// Snapshots each touched GPU's current signal generation before a multi-GPU segment release
    /// starts, so [`Self::credit_freed`] only credits demands that existed *before* the release
    /// and never double-credits a residual `Event::Reclaim` emitted by the Storage Server after
    /// already accounting for that release.
    pub(super) fn snapshot_gens(&self, gpus: &[[u8; 16]]) -> BTreeMap<[u8; 16], u64> {
        gpus.iter()
            .map(|&gpu| (gpu, self.gpu_gen.get(&gpu).copied().unwrap_or(0)))
            .collect()
    }

    /// Credits `freed_bytes` released across shared multi-GPU segments against pre-release queued
    /// reclaim demands on peer GPUs whose signal generation has not advanced since
    /// `pre_release_gens`, returning every GPU whose queued demand was cleared so the caller still
    /// reports `Reclaimed(peer_gpu, false)` and never drops a residual server shortfall.
    pub(super) fn credit_freed(
        &mut self,
        pre_release_gens: &BTreeMap<[u8; 16], u64>,
        freed_bytes: u64,
    ) -> Vec<[u8; 16]> {
        let mut cleared = Vec::new();
        if freed_bytes == 0 {
            return cleared;
        }
        for (&gpu, &before_gen) in pre_release_gens {
            let current_gen = self.gpu_gen.get(&gpu).copied().unwrap_or(0);
            if current_gen != before_gen {
                // A newer `Event::Reclaim` arrived during or after `release_segments`; the
                // Storage Server already accounted for our release when computing it.
                continue;
            }
            if let Some(remaining) = self.pending_reclaim.get_mut(&gpu) {
                if *remaining <= freed_bytes {
                    self.pending_reclaim.remove(&gpu);
                    cleared.push(gpu);
                } else {
                    *remaining -= freed_bytes;
                }
            }
        }
        cleared
    }

    /// Whether no GPU reclaim remains active and temporary host regions can be detached.
    pub(crate) fn ready_to_detach(&self) -> bool {
        self.active_gpus.is_empty() && !self.attached.is_empty()
    }
}
