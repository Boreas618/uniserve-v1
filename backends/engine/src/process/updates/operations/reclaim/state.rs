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
    /// Monotonic per-GPU lift epoch incremented ONLY when a reclaim is lifted or cancelled
    /// (`clear_pending` / `clear_all_pending`), never by a follow-up `Event::Reclaim`. An active
    /// `reclaim_gpu` captures this epoch at start and aborts immediately between phases whenever
    /// `active_gpus` drops `gpu` or `lift_epoch[gpu]` advances (even if a brand-new reclaim starts
    /// right after the lift).
    lift_epoch: BTreeMap<[u8; 16], u64>,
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
    /// `active_gpus` and `serial_queued`, advances `lift_epoch[gpu]` so any in-flight `reclaim_gpu`
    /// aborts immediately between phases, and returns the monotonic lift generation so the serial
    /// task can skip stale lifts superseded by a newer `Event::Reclaim`.
    pub(crate) fn clear_pending(&mut self, gpu: [u8; 16]) -> u64 {
        let generation = self.gpu_gen.entry(gpu).or_insert(0);
        *generation = generation.wrapping_add(1);
        let lift = self.lift_epoch.entry(gpu).or_insert(0);
        *lift = lift.wrapping_add(1);
        self.pending_reclaim.remove(&gpu);
        self.active_gpus.remove(&gpu);
        self.serial_queued.remove(&gpu);
        *generation
    }

    /// Cancels every active or queued reclaim across all GPUs (for example when `Command::Grow`
    /// arrives after a failed target epoch rolls back), advancing `gpu_gen` and `lift_epoch` for
    /// every affected GPU so in-flight `reclaim_gpu` runs abort before host attach, offload,
    /// wait, or segment release and never leave `active_gpus` stuck non-empty.
    ///
    /// Returns `true` if any GPU had an active or queued reclaim.
    pub(crate) fn clear_all_pending(&mut self) -> bool {
        let affected: BTreeSet<[u8; 16]> = self
            .active_gpus
            .iter()
            .copied()
            .chain(self.pending_reclaim.keys().copied())
            .chain(self.serial_queued.iter().copied())
            .collect();
        if affected.is_empty() {
            return false;
        }
        for gpu in affected {
            let generation = self.gpu_gen.entry(gpu).or_insert(0);
            *generation = generation.wrapping_add(1);
            let lift = self.lift_epoch.entry(gpu).or_insert(0);
            *lift = lift.wrapping_add(1);
        }
        self.pending_reclaim.clear();
        self.active_gpus.clear();
        self.serial_queued.clear();
        true
    }

    /// Current monotonic lift epoch for `gpu` (`0` if never lifted).
    fn lift_epoch(&self, gpu: [u8; 16]) -> u64 {
        self.lift_epoch.get(&gpu).copied().unwrap_or(0)
    }

    /// Marks `gpu` active for a direct (non-queued) `reclaim_gpu` invocation in tests and returns
    /// the starting `lift_epoch` used to detect concurrent lifts or rollbacks.
    #[cfg(test)]
    pub(super) fn enter_direct_reclaim(&mut self, gpu: [u8; 16]) -> u64 {
        self.active_gpus.insert(gpu);
        self.lift_epoch(gpu)
    }

    /// Whether an in-flight reclaim for `gpu` that began at `start_lift_epoch` has been lifted or
    /// cancelled (including when lifted and followed by a brand-new reclaim).
    pub(super) fn is_reclaim_cancelled(&self, gpu: [u8; 16], start_lift_epoch: u64) -> bool {
        !self.active_gpus.contains(&gpu) || self.lift_epoch(gpu) != start_lift_epoch
    }

    /// Clears `active_gpus` for a GPU that this engine does not serve so a foreign
    /// `Event::Reclaim` cannot keep `has_active_reclaim()` permanently true and block temporary
    /// host detachment.
    pub(super) fn clear_foreign_gpu(&mut self, gpu: [u8; 16], start_lift_epoch: u64) {
        if self.lift_epoch(gpu) == start_lift_epoch && !self.pending_reclaim.contains_key(&gpu) {
            self.active_gpus.remove(&gpu);
        }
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

    /// Pops the queued reclaim demand and starting `lift_epoch` for `gpu` when its serial task
    /// starts, returning `None` if `gpu` was already lifted/cancelled before execution began.
    pub(super) fn take_queued(&mut self, gpu: [u8; 16]) -> Option<(u64, u64)> {
        self.serial_queued.remove(&gpu);
        let bytes = self.pending_reclaim.remove(&gpu)?;
        if !self.active_gpus.contains(&gpu) {
            return None;
        }
        Some((bytes, self.lift_epoch(gpu)))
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
