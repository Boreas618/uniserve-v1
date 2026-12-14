//! The demands for device memory of an epoch that takes requests over from a leaving epoch.
//!
//! Device memory is unified and used up in the steady state, so during an update every byte the
//! taking epoch lacks for a continuation's import or for a growing step is held by the leaving
//! epoch. The scheduler asks for exactly the bytes an arena lacks (`Output::Demand`): what is
//! needed past the arena's capacity, what it holds and what the imports in flight reserve. The
//! engine head creates the region's next segments, which the Storage Server grants from the
//! leaving epoch's release plan (giving bytes that release now, or having a request handed over
//! first), and answers once the region was resized (`Message::Answered`).
//!
//! The scheduler waits only for that answer: it gives up no pre-copy holder, which holds the very
//! data a continuation imports, and sets no deadline. A refusal states the exact shortfall and
//! fails the update, which rolls back with every request still served.

use std::collections::{BTreeMap, HashMap};

use super::super::Scheduler;
use super::super::types::{Output, Refusal};

impl Scheduler {
    /// Whether this scheduler's epoch takes requests over from a leaving epoch now: a pre-copy
    /// holder follows a request of the leaving epoch, or a continuation of one waits to import.
    pub(super) fn succeeding(&self) -> bool {
        self.handoff.imports.values().any(|pending| {
            pending.is_precopy()
                || pending
                    .transfer_request_id()
                    .is_some_and(|request| self.is_cross_epoch_request(request))
        })
    }

    /// Whether `arena`, or the read-only partner a dual arena's writable half takes its bytes
    /// from, currently has an unanswered cross-epoch [`Output::Demand`].
    ///
    /// Checks both `arena` itself and `demand_arena(arena)` so an in-flight demand emitted
    /// directly on `kv_rw` while `kv_ro` was shared remains recognized even if `RegionSessions`
    /// drops back to single-session before `Message::Answered` arrives.
    pub(in crate::scheduler) fn arena_demanding(&self, arena: u32) -> bool {
        self.arenas.demands.contains_key(&arena)
            || self.arenas.demands.contains_key(&self.demand_arena(arena))
    }

    /// Whether an arena of `needs` (bytes by arena number), or the read-only partner a dual
    /// arena's writable half takes its bytes from, has a demand without an answer.
    pub(super) fn demanding(&self, needs: &HashMap<u32, u64>) -> bool {
        needs.keys().any(|&arena| self.arena_demanding(arena))
    }

    /// The arena a demand for bytes of `arena` asks for.
    ///
    /// When a dual arena's read-only partner (`ro`) is unshared (`region_sessions(ro) <= 1`),
    /// demands for the writable half (`rw`) target `ro` so dual expansion shifts newly granted
    /// segments across the frontier. When `ro` is shared across epochs (`region_sessions(ro) > 1`),
    /// `DualExpandPolicy` forbids `RoToRw` migration across the shared partner, so `rw` demands
    /// its own epoch-private `DualPool(Mutable)` segments directly.
    fn demand_arena(&self, arena: u32) -> u32 {
        match self.dual_pair(arena) {
            Some((rw, ro)) if arena == rw && self.region_sessions(ro) <= 1 => ro,
            _ => arena,
        }
    }

    /// Asks the engine head for the bytes each arena of `needs` lacks: an arena's need less its
    /// capacity, what it holds and what the imports in `in_flight` reserve of it, or the exact
    /// slab-aware `shortage` bytes when raw free capacity sits in incompatible slab sizes, summed
    /// per arena asked ([`Self::demand_arena`]). An arena with a demand already unanswered asks
    /// nothing more until the answer, and one refused asks nothing before its next resize.
    ///
    /// Returns whether a demand for an arena that lacks room waits for its answer, which judges
    /// the need again ([`Self::answered`]).
    pub(in crate::scheduler) fn demand_room(
        &mut self,
        needs: &HashMap<u32, u64>,
        in_flight: &HashMap<u32, u64>,
        shortage: Option<&HashMap<u32, u64>>,
    ) -> bool {
        let mut gaps: BTreeMap<u32, u64> = BTreeMap::new();
        for (&arena, &need) in needs {
            let (held, capacity) = self.allocator.usage(arena);
            let reserved = in_flight.get(&arena).copied().unwrap_or(0);
            let room = capacity.saturating_sub(held).saturating_sub(reserved);
            let short_bytes = shortage
                .and_then(|map| map.get(&arena).copied())
                .unwrap_or(0);
            let gap = need.saturating_sub(room).max(short_bytes);
            if gap == 0 {
                continue;
            }
            let gaps = gaps.entry(self.demand_arena(arena)).or_default();
            *gaps = gaps.saturating_add(gap);
        }
        if let Some(short) = shortage {
            for (&arena, &short_bytes) in short {
                if short_bytes == 0 || needs.contains_key(&arena) {
                    continue;
                }
                let gaps = gaps.entry(self.demand_arena(arena)).or_default();
                *gaps = gaps.saturating_add(short_bytes);
            }
        }

        let mut waiting = false;
        for (arena, bytes) in gaps {
            if self.arenas.demands.contains_key(&arena) {
                waiting = true;
                continue;
            }
            if self.arenas.refused.contains_key(&arena) {
                continue;
            }
            let Ok(region) = u8::try_from(arena) else {
                continue;
            };
            let baseline = match self.dual_pair(arena) {
                Some((rw, ro)) if arena == ro => self
                    .allocator
                    .bytes(rw)
                    .saturating_add(self.allocator.bytes(ro)),
                _ => self.allocator.bytes(arena),
            };
            tracing::info!(
                region,
                bytes,
                baseline,
                "the taking epoch demands the bytes its region lacks from the leaving epoch"
            );
            self.arenas.demands.insert(arena, bytes);
            self.emit(Output::Demand {
                region,
                bytes,
                baseline,
            });
            waiting = true;
        }
        waiting
    }

    /// `Message::Answered`: the engine head answered the demand of region `region` (by number).
    /// A given demand was resized into the region before this answer, so the waiting imports and
    /// steps are judged again against the room it holds now. A refusal keeps every pre-copy
    /// holder, records the shortfall so the region asks nothing more before its next resize, and
    /// fails the update with the exact shortfall (`Output::DrainFailed`), which rolls it back;
    /// the waiting imports and steps are then judged again under the relief that asks no demand.
    pub(in crate::scheduler) fn answered(&mut self, region: u8, refusal: Option<Refusal>) {
        let arena = u32::from(region);
        let Some(asked) = self.arenas.demands.remove(&arena) else {
            return;
        };
        if let Some(Refusal { shortfall, cause }) = refusal {
            self.arenas.refused.insert(arena, shortfall);
            let reason = format!(
                "region {region} still lacks {shortfall} of the {asked} bytes the taking epoch \
                 demanded from the leaving epoch: {cause}"
            );
            tracing::warn!(
                region,
                asked,
                shortfall,
                %cause,
                "a demand of the taking epoch was refused"
            );
            self.emit(Output::DrainFailed(reason));
        }
        // Wakes the imports parked short of room and the steps deferred on a shortage.
        self.wake_short_imports();
        self.submit_roomed_imports();
    }
}
