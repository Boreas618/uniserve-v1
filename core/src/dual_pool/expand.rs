//! `DualExpandPolicy`: deterministic verified state machine governing dual-arena pool expansion
//! (`[MutableArena, ImmutableArena]`), single-session frontier shifts, drain suppression,
//! event-driven pinned-donor backoff (zero wall-clock timers), and hysteresis.
//!
//! Replaces the four shadow maps (`pool_bytes`, `expanding`, `expand_backoff`,
//! `last_frontier_shift`), the `2s` wall-clock backoff/cooldown timers, and imperative
//! `sessions <= 1` checks previously scattered in `backends/engine/`.

use vstd::prelude::*;

use super::Subregion;
use crate::collections::FifoQueue;
use crate::machine::Machine;

verus! {

/// Rounds `units` up to the next multiple of the physical VMM segment `quantum_units` (`>= 1`),
/// saturating at `u32::MAX`. Returns `0` when `units == 0`.
pub open spec fn spec_round_up_to_quantum(units: u32, quantum_units: u32) -> u32 {
    if units == 0 || quantum_units == 0 {
        0u32
    } else {
        let q = quantum_units as int;
        let rounded = (((units as int) + q - 1) / q) * q;
        if rounded > (u32::MAX as int) {
            u32::MAX
        } else {
            rounded as u32
        }
    }
}

/// Executable counterpart of [`spec_round_up_to_quantum`].
pub fn round_up_to_quantum(units: u32, quantum_units: u32) -> (u: u32)
    requires
        quantum_units >= 1,
    ensures
        u == spec_round_up_to_quantum(units, quantum_units),
        units > 0 ==> u >= units && u >= quantum_units,
{
    if units == 0 {
        return 0;
    }
    let q = quantum_units as u64;
    let sum = (units as u64) + (q - 1);
    let chunks = sum / q;
    proof {
        assert(chunks * q <= sum) by (nonlinear_arith)
            requires
                q >= 1,
                chunks == sum / q;
        assert(chunks * q >= (units as u64)) by (nonlinear_arith)
            requires
                q >= 1,
                units >= 1,
                sum == (units as u64) + (q - 1),
                chunks == sum / q;
        assert(chunks >= 1) by (nonlinear_arith)
            requires
                q >= 1,
                units >= 1,
                sum == (units as u64) + (q - 1),
                chunks == sum / q;
        assert(chunks * q >= q) by (nonlinear_arith)
            requires
                q >= 1,
                chunks >= 1;
    }
    let prod = chunks * q;
    if prod > (u32::MAX as u64) {
        u32::MAX
    } else {
        prod as u32
    }
}

/// Proactive lookahead watermark (in segments) derived strictly from one step's demand aligned to
/// the physical VMM segment `quantum_units` (floored at one quantum).
pub open spec fn spec_lookahead_watermark_units(step_demand_units: u32, quantum_units: u32) -> u32 {
    if quantum_units == 0 {
        0u32
    } else if step_demand_units == 0 {
        quantum_units
    } else {
        spec_round_up_to_quantum(step_demand_units, quantum_units)
    }
}

/// Executable counterpart of [`spec_lookahead_watermark_units`].
pub fn lookahead_watermark_units(step_demand_units: u32, quantum_units: u32) -> (u: u32)
    requires
        quantum_units >= 1,
    ensures
        u == spec_lookahead_watermark_units(step_demand_units, quantum_units),
        u >= quantum_units,
        u >= step_demand_units,
{
    if step_demand_units == 0 {
        quantum_units
    } else {
        round_up_to_quantum(step_demand_units, quantum_units)
    }
}

/// Steady-state `kv_rw` headroom cushion (in segments) derived strictly from `rw_reserve_units`
/// aligned to the physical VMM segment `quantum_units` (floored at one quantum).
pub open spec fn spec_rw_headroom_units(rw_reserve_units: u32, quantum_units: u32) -> u32 {
    spec_lookahead_watermark_units(rw_reserve_units, quantum_units)
}

/// Executable counterpart of [`spec_rw_headroom_units`].
pub fn rw_headroom_units(rw_reserve_units: u32, quantum_units: u32) -> (u: u32)
    requires
        quantum_units >= 1,
    ensures
        u == spec_rw_headroom_units(rw_reserve_units, quantum_units),
        u >= quantum_units,
        u >= rw_reserve_units,
{
    lookahead_watermark_units(rw_reserve_units, quantum_units)
}

/// High-water threshold (in segments) above which `kv_rw` retains surplus segments beyond its
/// held units, its step reserve headroom, and a two-quantum hysteresis band so `RwToRo` and
/// `RoToRw` shifts never overlap across integer-unit rounding boundaries.
pub open spec fn spec_rw_high_units(
    rw_held_units: u32,
    rw_reserve_units: u32,
    quantum_units: u32,
) -> int {
    (rw_held_units as int)
        + (spec_rw_headroom_units(rw_reserve_units, quantum_units) as int)
        + 2 * (quantum_units as int)
}

/// Active in-flight expansion emitted by [`DualExpandPolicy`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ExpandFlight {
    /// Monotonic per-pair flight sequence allocated by [`DualExpandPolicy`] (`>= 1`).
    pub id: u64,
    pub target: Subregion,
    pub donor: Subregion,
    pub units: u32,
    /// `true` when expansion draws from unmapped `free_pool`, `false` for cross-frontier shift or
    /// epoch-private quota allocation.
    pub from_free: bool,
    /// `true` when expansion allocates new epoch-private `MutableArena` (`kv_rw`) segments from
    /// GPU quota while sibling `kv_ro` is shared across coexisting sessions (`ro_sessions > 1`).
    pub private_quota: bool,
}

/// Rule violated by a refused [`ExpandInput`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ExpandRule {
    /// Pair registration rejected (`rw == ro`, duplicate arena, or mapped > pool).
    InvalidPair,
    /// Target arena is not part of any registered dual-arena pair.
    UnknownPair,
    /// Expansion requested while the scheduler is draining (`NoExpandDuringDrain`).
    Draining,
    /// An expansion is already in flight for this dual-arena pair.
    InFlight,
    /// Either side of the dual-arena pair has a `Resize` in flight.
    Resizing,
    /// Either side of the dual-arena pair has an active `Bound`.
    Bounded,
    /// Cross-frontier migration attempted while multiple sessions share `kv_ro` or `kv_rw`
    /// (`ExpandSingleSession`).
    SharedSession,
    /// Epoch-private `kv_rw` quota growth under shared `kv_ro` hit GPU quota exhaustion
    /// (`NoQuotaExhaustedSpin`); waits for real capacity growth or `ro_sessions <= 1`.
    QuotaExhausted,
    /// Neither free pool nor donor has units available.
    NoRoom,
    /// Cross-frontier donor's tail was pinned by running requests (`NoPinnedDonorSpin`); waits for
    /// a deterministic [`ExpandInput::DonorFreed`] or pool growth event rather than spinning.
    DonorPinned,
    /// `RwToRo` attempted when `rw` does not exceed its `rw_high` hysteresis headroom.
    InsufficientRwHeadroom,
    /// Zero expansion units requested.
    ZeroUnits,
    /// Out-of-order, duplicate, or unversioned mirror update (`version <= current` or mismatched
    /// `flight_id`).
    StaleVersion,
}

/// Authoritative per-pair state held by [`DualExpandPolicy`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DualPairState {
    pub rw_arena: u32,
    pub ro_arena: u32,
    /// Physical VMM allocation/migration quantum (in segments, `>= 1`).
    pub quantum_units: u32,
    /// Total physical segments (`ro + rw + free`) backing this dual-arena pool.
    pub pool_units: u32,
    /// Per-region VA numbering ceiling (in segments) up to which epoch-private `kv_rw` may grow
    /// from GPU quota while sibling `kv_ro` is shared (`ro_sessions > 1`).
    pub pool_ceiling_units: u32,
    /// Highest monotonic mirror version applied to `pool_units` (`0` before any update).
    pub pool_version: u64,
    /// Currently mapped segments in `MutableArena` (`kv_rw`).
    pub rw_mapped: u32,
    /// Currently mapped segments in `ImmutableArena` (`kv_ro`).
    pub ro_mapped: u32,
    /// Authoritative open session count naming `kv_rw`.
    pub rw_sessions: u32,
    /// Highest monotonic mirror version applied to `rw_sessions` (`0` before any update).
    pub rw_sessions_version: u64,
    /// Authoritative open session count naming `kv_ro`.
    pub ro_sessions: u32,
    /// Highest monotonic mirror version applied to `ro_sessions` (`0` before any update).
    pub ro_sessions_version: u64,
    pub rw_resizing: bool,
    pub ro_resizing: bool,
    pub rw_bounded: bool,
    pub ro_bounded: bool,
    /// Event-driven pinned-donor bit for `MutableArena` as donor (`RwToRo` returned unchanged).
    pub rw_donor_pinned: bool,
    /// Event-driven pinned-donor bit for `ImmutableArena` as donor (`RoToRw` returned unchanged).
    pub ro_donor_pinned: bool,
    /// Event-driven quota-exhausted bit for epoch-private `kv_rw` quota growth under shared
    /// `kv_ro` (`NoQuotaExhaustedSpin`): never cleared by `DonorFreed`, unchanged capacity
    /// snapshots, or redundant `SetSessions(rw, 1)` while `ro_sessions > 1`.
    pub rw_quota_exhausted: bool,
    /// Highest monotonic expansion flight sequence issued for this pair (`0` before first flight).
    pub flight_seq: u64,
    pub in_flight: Option<ExpandFlight>,
}

impl DualPairState {
    pub open spec fn wf(self) -> bool {
        &&& self.rw_arena != self.ro_arena
        &&& self.quantum_units >= 1
        &&& (self.rw_mapped as int) + (self.ro_mapped as int) <= (self.pool_units as int)
        &&& self.rw_mapped <= self.pool_ceiling_units
        &&& self.ro_mapped <= self.pool_ceiling_units
        &&& match self.in_flight {
            None => true,
            Some(f) => {
                &&& f.id >= 1
                &&& f.id <= self.flight_seq
                &&& f.units > 0
                &&& f.target != f.donor
                &&& !(f.from_free && f.private_quota)
                &&& ((!f.from_free && !f.private_quota) ==> (self.rw_sessions <= 1 && self.ro_sessions <= 1))
                &&& (f.private_quota ==> (matches!(f.target, Subregion::Mutable) && self.rw_sessions <= 1))
            }
        }
    }

    pub open spec fn free_units_spec(self) -> u32 {
        (self.pool_units - self.rw_mapped - self.ro_mapped) as u32
    }

    pub fn free_units(&self) -> (u: u32)
        requires
            self.wf(),
        ensures
            u == self.free_units_spec(),
    {
        self.pool_units - self.rw_mapped - self.ro_mapped
    }
}

/// Input accepted by [`DualExpandPolicy`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ExpandInput {
    /// Register a dual-arena pair `(rw_arena, ro_arena)` with initial mapped, total pool units,
    /// and physical VMM segment quantum (`quantum_units >= 1`).
    RegisterPair {
        rw_arena: u32,
        ro_arena: u32,
        rw_mapped: u32,
        ro_mapped: u32,
        pool_units: u32,
        pool_ceiling_units: u32,
        quantum_units: u32,
    },
    /// Update total physical pool capacity (`Message::PoolCapacity` / `Message::PoolFree`).
    /// Rejected with [`ExpandRule::StaleVersion`] whenever `version <= pool_version`.
    SetPoolCapacity { rw_arena: u32, pool_units: u32, version: u64 },
    /// Update authoritative session count naming `arena` (`kv_rw` or `kv_ro`).
    /// Rejected with [`ExpandRule::StaleVersion`] whenever `version` is not strictly newer.
    SetSessions { arena: u32, sessions: u32, version: u64 },
    /// Enter or leave scheduler drain mode (`Message::Drain` / `Message::Resume`).
    SetDraining { draining: bool },
    /// Record whether `arena` has an in-flight `Resize`.
    SetResizing { arena: u32, resizing: bool },
    /// Record whether `arena` has an active `Bound`.
    SetBounded { arena: u32, bounded: bool },
    /// Observe a `Resized` completion on `arena` (`units` new capacity vs `given_units` prior).
    Resized { arena: u32, units: u32, given_units: u32 },
    /// Deterministic wake event: pages/blocks were freed or unheld in `arena`, clearing its
    /// `donor_pinned` bit so future cross-frontier shifts may retry without a wall-clock timer.
    DonorFreed { arena: u32 },
    /// Cancel the in-flight expansion matching `flight_id` (e.g., when the operations thread
    /// aborts an expansion or finds the donor pinned without performing a `Resize`).
    ///
    /// Rejected with [`ExpandRule::StaleVersion`] when no expansion is in flight or its sequence
    /// differs from `flight_id`. When `donor_pinned` is `true` for a cross-frontier flight, marks
    /// that flight's donor pinned directly without fabricating a synthetic `Resized` event.
    CancelInFlight { arena: u32, flight_id: u64, donor_pinned: bool },
    /// Request an expansion of `target_arena` by at least `missing_units`.
    RequestExpand {
        target_arena: u32,
        missing_units: u32,
        /// Currently held units in `rw`.
        rw_held_units: u32,
        /// Step reserve headroom (in units) required in `rw`.
        rw_reserve_units: u32,
    },
}

/// Output emitted by [`DualExpandPolicy`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ExpandOutput {
    /// Emit `Output::ExpandArena { target: target_arena, donor: donor_arena, units, flight_id }`.
    Expand {
        flight_id: u64,
        target_arena: u32,
        donor_arena: u32,
        units: u32,
        from_free: bool,
        private_quota: bool,
    },
    /// Input refused without emitting an expansion.
    Refused { rule: ExpandRule },
}

/// Whether two pairs share any arena number.
pub open spec fn pairs_disjoint(a: DualPairState, b: DualPairState) -> bool {
    a.rw_arena != b.rw_arena
        && a.rw_arena != b.ro_arena
        && a.ro_arena != b.rw_arena
        && a.ro_arena != b.ro_arena
}

/// Whether `pairs` contains a registered pair owning `arena`.
pub open spec fn has_arena(pairs: Seq<DualPairState>, arena: u32) -> bool {
    exists|i: int|
        0 <= i < pairs.len()
            && ((#[trigger] pairs[i]).rw_arena == arena || pairs[i].ro_arena == arena)
}

/// Deterministic verified machine governing dual-arena expansion admission and hysteresis.
#[derive(Clone)]
pub struct DualExpandPolicy {
    pairs: Vec<DualPairState>,
    draining: bool,
    outputs: FifoQueue<ExpandOutput>,
}

impl DualExpandPolicy {
    pub closed spec fn spec_inv(&self) -> bool {
        &&& self.outputs.wf()
        &&& forall|i: int| 0 <= i < self.pairs@.len() ==> (#[trigger] self.pairs@[i]).wf()
        &&& forall|i: int, j: int|
            0 <= i < self.pairs@.len() && 0 <= j < self.pairs@.len() && i != j ==> pairs_disjoint(
                #[trigger] self.pairs@[i],
                #[trigger] self.pairs@[j],
            )
    }

    pub closed spec fn spec_draining(&self) -> bool {
        self.draining
    }

    pub closed spec fn spec_pairs(&self) -> Seq<DualPairState> {
        self.pairs@
    }

    pub closed spec fn spec_outputs(&self) -> Seq<ExpandOutput> {
        self.outputs.view()
    }

    pub fn new() -> (p: Self)
        ensures
            p.inv(),
            !p.spec_draining(),
            p.spec_pairs().len() == 0,
    {
        DualExpandPolicy {
            pairs: Vec::new(),
            draining: false,
            outputs: FifoQueue::new(),
        }
    }

    fn find_pair(&self, arena: u32) -> (idx: Option<usize>)
        requires
            self.inv(),
        ensures
            match idx {
                Some(i) => i < self.spec_pairs().len()
                    && (self.spec_pairs()[i as int].rw_arena == arena
                        || self.spec_pairs()[i as int].ro_arena == arena),
                None => forall|k: int|
                    0 <= k < self.spec_pairs().len() ==> (#[trigger] self.spec_pairs()[k]).rw_arena
                        != arena && self.spec_pairs()[k].ro_arena != arena,
            },
    {
        let mut i: usize = 0;
        while i < self.pairs.len()
            invariant
                0 <= i <= self.pairs@.len(),
                forall|k: int|
                    0 <= k < i ==> (#[trigger] self.pairs@[k]).rw_arena != arena
                        && self.pairs@[k].ro_arena != arena,
            decreases self.pairs@.len() - i,
        {
            if self.pairs[i].rw_arena == arena || self.pairs[i].ro_arena == arena {
                return Some(i);
            }
            i = i + 1;
        }
        None
    }

    /// Returns `(rw_arena, ro_arena)` if `arena` belongs to a registered dual-arena pair.
    pub fn dual_pair(&self, arena: u32) -> (pair: Option<(u32, u32)>)
        requires
            self.inv(),
    {
        match self.find_pair(arena) {
            Some(i) => Some((self.pairs[i].rw_arena, self.pairs[i].ro_arena)),
            None => None,
        }
    }

    /// Whether an expansion targeting `arena` is currently in flight.
    pub fn is_expanding(&self, arena: u32) -> (active: bool)
        requires
            self.inv(),
    {
        match self.find_pair(arena) {
            Some(i) => {
                let p = self.pairs[i];
                match p.in_flight {
                    Some(f) => match f.target {
                        Subregion::Mutable => p.rw_arena == arena,
                        Subregion::Immutable => p.ro_arena == arena,
                    },
                    None => false,
                }
            }
            None => false,
        }
    }

    /// Active flight sequence number for `arena`'s pair, or `None` when idle or unregistered.
    pub fn active_flight_id(&self, arena: u32) -> (id: Option<u64>)
        requires
            self.inv(),
    {
        match self.find_pair(arena) {
            Some(i) => match self.pairs[i].in_flight {
                Some(f) => Some(f.id),
                None => None,
            },
            None => None,
        }
    }

    /// The expansion in flight on `arena`'s pair, or `None` when idle or unregistered: its target
    /// and donor sides, its units and whether it draws from the free pool.
    pub fn active_flight(&self, arena: u32) -> (flight: Option<ExpandFlight>)
        requires
            self.inv(),
    {
        match self.find_pair(arena) {
            Some(i) => self.pairs[i].in_flight,
            None => None,
        }
    }

    /// Unmapped free pool units remaining for the pair containing `arena`, or `None` when
    /// unregistered.
    pub fn free_units(&self, arena: u32) -> (u: Option<u32>)
        requires
            self.inv(),
    {
        match self.find_pair(arena) {
            Some(i) => Some(self.pairs[i].free_units()),
            None => None,
        }
    }

    /// Highest monotonic mirror version applied to `pool_units` for `arena`'s pair.
    pub fn pool_version(&self, arena: u32) -> (v: Option<u64>)
        requires
            self.inv(),
    {
        match self.find_pair(arena) {
            Some(i) => Some(self.pairs[i].pool_version),
            None => None,
        }
    }

    /// Highest monotonic mirror version applied to `arena`'s session count.
    pub fn sessions_version(&self, arena: u32) -> (v: Option<u64>)
        requires
            self.inv(),
    {
        match self.find_pair(arena) {
            Some(i) => {
                let p = self.pairs[i];
                if p.rw_arena == arena {
                    Some(p.rw_sessions_version)
                } else {
                    Some(p.ro_sessions_version)
                }
            }
            None => None,
        }
    }

    /// Total physical pool capacity (in segments) for the pair containing `arena`.
    pub fn pool_units(&self, arena: u32) -> (u: Option<u32>)
        requires
            self.inv(),
    {
        match self.find_pair(arena) {
            Some(i) => Some(self.pairs[i].pool_units),
            None => None,
        }
    }

    /// Physical VMM segment quantum (in segments) for the pair containing `arena`.
    pub fn quantum_units(&self, arena: u32) -> (u: Option<u32>)
        requires
            self.inv(),
    {
        match self.find_pair(arena) {
            Some(i) => Some(self.pairs[i].quantum_units),
            None => None,
        }
    }

    /// Whether `arena` is currently marked as a pinned donor.
    pub fn donor_pinned(&self, arena: u32) -> (pinned: bool)
        requires
            self.inv(),
    {
        match self.find_pair(arena) {
            Some(i) => {
                let p = self.pairs[i];
                if p.rw_arena == arena {
                    p.rw_donor_pinned
                } else {
                    p.ro_donor_pinned
                }
            }
            None => false,
        }
    }

    /// Whether epoch-private `kv_rw` quota growth under shared `kv_ro` is currently marked
    /// exhausted for `arena`'s pair.
    pub fn rw_quota_exhausted(&self, arena: u32) -> (exhausted: bool)
        requires
            self.inv(),
    {
        match self.find_pair(arena) {
            Some(i) => self.pairs[i].rw_quota_exhausted,
            None => false,
        }
    }

    /// Whether writable dual-arena `arena` (`kv_rw`) can currently request epoch-private
    /// quota-backed segment creation while sibling `kv_ro` is shared (`ro_sessions > 1`).
    pub fn can_grow_private_quota(&self, arena: u32) -> (ok: bool)
        requires
            self.inv(),
    {
        if self.draining {
            return false;
        }
        match self.find_pair(arena) {
            Some(i) => {
                let p = self.pairs[i];
                p.rw_arena == arena
                    && p.rw_sessions <= 1
                    && p.ro_sessions > 1
                    && p.in_flight.is_none()
                    && !p.rw_resizing
                    && !p.ro_resizing
                    && !p.rw_bounded
                    && !p.ro_bounded
                    && !p.rw_quota_exhausted
                    && p.rw_mapped < p.pool_ceiling_units
            }
            None => false,
        }
    }

    /// Spec counterpart of [`Self::should_defer_ro_eviction`].
    pub open spec fn spec_should_defer_ro_eviction(
        &self,
        ro_arena: u32,
        rw_held_units: u32,
        rw_reserve_units: u32,
    ) -> bool {
        exists|i: int| 0 <= i < self.spec_pairs().len() && {
            let p = #[trigger] self.spec_pairs()[i];
            &&& p.ro_arena == ro_arena
            &&& !p.ro_bounded
            &&& !p.rw_donor_pinned
            &&& (self.spec_draining()
                || p.ro_sessions > 1
                || p.rw_sessions > 1
                || p.rw_resizing
                || p.ro_resizing)
            &&& (p.rw_mapped as int)
                >= spec_rw_high_units(rw_held_units, rw_reserve_units, p.quantum_units)
        }
    }

    /// Whether an immutable dual-arena (`ro_arena`) should defer in-place LRU eviction rather than
    /// recycling cold cached blocks when `RwToRo` expansion is only temporarily suppressed by a
    /// coexisting session (`ro_sessions > 1` or `rw_sessions > 1`), an active non-bounded drain,
    /// or a transient resize, while `kv_rw` still retains surplus segments above
    /// [`spec_rw_high_units`] and is not pinned or bounded.
    ///
    /// Unified-memory law: newly committed blocks stay parked in `kv_rw` (zero spin via verified
    /// publish backpressure) instead of evicting shared prefix blocks from `kv_ro` during a brief
    /// epoch handover; the instant `rw_mapped < rw_high`, this returns `false` and `kv_ro`
    /// recycles cold unheld blocks normally.
    pub fn should_defer_ro_eviction(
        &self,
        ro_arena: u32,
        rw_held_units: u32,
        rw_reserve_units: u32,
    ) -> (defer: bool)
        requires
            self.inv(),
        ensures
            defer == self.spec_should_defer_ro_eviction(ro_arena, rw_held_units, rw_reserve_units),
    {
        match self.find_pair(ro_arena) {
            Some(i) => {
                let p = self.pairs[i];
                if p.ro_arena != ro_arena || p.ro_bounded || p.rw_donor_pinned {
                    return false;
                }
                let temporary_hold = self.draining
                    || p.ro_sessions > 1
                    || p.rw_sessions > 1
                    || p.rw_resizing
                    || p.ro_resizing;
                if !temporary_hold {
                    return false;
                }
                let headroom = rw_headroom_units(rw_reserve_units, p.quantum_units);
                let rw_keep: u64 =
                    (rw_held_units as u64) + (headroom as u64) + (p.quantum_units as u64);
                let rw_high: u64 = rw_keep + (p.quantum_units as u64);
                (p.rw_mapped as u64) >= rw_high
            }
            None => false,
        }
    }

    pub fn is_draining(&self) -> (d: bool)
        requires
            self.inv(),
        ensures
            d == self.spec_draining(),
    {
        self.draining
    }

    fn refuse(&mut self, rule: ExpandRule)
        requires
            old(self).inv(),
        ensures
            final(self).inv(),
            final(self).spec_pairs() == old(self).spec_pairs(),
            final(self).spec_draining() == old(self).spec_draining(),
            final(self).spec_outputs() == old(self).spec_outputs().push(ExpandOutput::Refused { rule }),
    {
        self.outputs.push_back(ExpandOutput::Refused { rule });
    }

    #[allow(clippy::too_many_arguments)]
    fn register_pair(
        &mut self,
        rw_arena: u32,
        ro_arena: u32,
        rw_mapped: u32,
        ro_mapped: u32,
        pool_units: u32,
        pool_ceiling_units: u32,
        quantum_units: u32,
    )
        requires
            old(self).inv(),
        ensures
            final(self).inv(),
            final(self).spec_draining() == old(self).spec_draining(),
            if rw_arena == ro_arena
                || quantum_units == 0
                || (rw_mapped as int) + (ro_mapped as int) > (pool_units as int)
                || has_arena(old(self).spec_pairs(), rw_arena)
                || has_arena(old(self).spec_pairs(), ro_arena)
            {
                &&& final(self).spec_pairs() == old(self).spec_pairs()
                &&& final(self).spec_outputs()
                    == old(self).spec_outputs().push(ExpandOutput::Refused {
                        rule: ExpandRule::InvalidPair,
                    })
            } else {
                &&& final(self).spec_pairs().len() == old(self).spec_pairs().len() + 1
                &&& final(self).spec_pairs().last().rw_arena == rw_arena
                &&& final(self).spec_pairs().last().ro_arena == ro_arena
                &&& final(self).spec_pairs().last().pool_units == pool_units
                &&& final(self).spec_pairs().last().quantum_units == quantum_units
                &&& final(self).spec_outputs() == old(self).spec_outputs()
            },
    {
        if rw_arena == ro_arena || quantum_units == 0 {
            return self.refuse(ExpandRule::InvalidPair);
        }
        if (rw_mapped as u64) + (ro_mapped as u64) > (pool_units as u64) {
            return self.refuse(ExpandRule::InvalidPair);
        }
        if self.find_pair(rw_arena).is_some() || self.find_pair(ro_arena).is_some() {
            return self.refuse(ExpandRule::InvalidPair);
        }
        let max_mapped = if rw_mapped > ro_mapped { rw_mapped } else { ro_mapped };
        let eff_ceiling = if pool_ceiling_units < max_mapped {
            max_mapped
        } else {
            pool_ceiling_units
        };
        self.pairs.push(DualPairState {
            rw_arena,
            ro_arena,
            quantum_units,
            pool_units,
            pool_ceiling_units: eff_ceiling,
            pool_version: 0,
            rw_mapped,
            ro_mapped,
            rw_sessions: 1,
            rw_sessions_version: 0,
            ro_sessions: 1,
            ro_sessions_version: 0,
            rw_resizing: false,
            ro_resizing: false,
            rw_bounded: false,
            ro_bounded: false,
            rw_donor_pinned: false,
            ro_donor_pinned: false,
            rw_quota_exhausted: false,
            flight_seq: 0,
            in_flight: None,
        });
    }

    fn set_pool_capacity(&mut self, rw_arena: u32, pool_units: u32, version: u64)
        requires
            old(self).inv(),
        ensures
            final(self).inv(),
            final(self).spec_draining() == old(self).spec_draining(),
            final(self).spec_pairs().len() == old(self).spec_pairs().len(),
            if !has_arena(old(self).spec_pairs(), rw_arena) {
                &&& final(self).spec_pairs() == old(self).spec_pairs()
                &&& final(self).spec_outputs()
                    == old(self).spec_outputs().push(ExpandOutput::Refused {
                        rule: ExpandRule::UnknownPair,
                    })
            } else {
                &&& old(self).spec_outputs().len() <= final(self).spec_outputs().len()
                &&& final(self).spec_outputs().subrange(0, old(self).spec_outputs().len() as int)
                    == old(self).spec_outputs()
                &&& forall|k: int|
                    0 <= k < final(self).spec_pairs().len() ==> {
                        let pre_p = #[trigger] old(self).spec_pairs()[k];
                        let post_p = final(self).spec_pairs()[k];
                        if pre_p.rw_arena == rw_arena || pre_p.ro_arena == rw_arena {
                            &&& post_p.pool_version >= pre_p.pool_version
                            &&& (version <= pre_p.pool_version ==> post_p == pre_p)
                        } else {
                            post_p == pre_p
                        }
                    }
            },
    {
        let idx = match self.find_pair(rw_arena) {
            Some(i) => i,
            None => return self.refuse(ExpandRule::UnknownPair),
        };
        let mut p = self.pairs[idx];
        if version <= p.pool_version {
            return self.refuse(ExpandRule::StaleVersion);
        }
        let mapped_sum = (p.rw_mapped as u64) + (p.ro_mapped as u64);
        let eff_pool = if (pool_units as u64) < mapped_sum {
            if mapped_sum > (u32::MAX as u64) {
                return self.refuse(ExpandRule::InvalidPair);
            }
            mapped_sum as u32
        } else {
            pool_units
        };
        let prev_pool = p.pool_units;
        p.pool_version = version;
        p.pool_units = eff_pool;
        if eff_pool > prev_pool {
            p.rw_quota_exhausted = false;
        }
        if eff_pool > p.rw_mapped + p.ro_mapped {
            p.rw_donor_pinned = false;
            p.ro_donor_pinned = false;
        }
        self.pairs.set(idx, p);
    }

    fn set_sessions(&mut self, arena: u32, sessions: u32, version: u64)
        requires
            old(self).inv(),
        ensures
            final(self).inv(),
            final(self).spec_draining() == old(self).spec_draining(),
            final(self).spec_pairs().len() == old(self).spec_pairs().len(),
            if !has_arena(old(self).spec_pairs(), arena) {
                &&& final(self).spec_pairs() == old(self).spec_pairs()
                &&& final(self).spec_outputs()
                    == old(self).spec_outputs().push(ExpandOutput::Refused {
                        rule: ExpandRule::UnknownPair,
                    })
            } else {
                &&& old(self).spec_outputs().len() <= final(self).spec_outputs().len()
                &&& final(self).spec_outputs().subrange(0, old(self).spec_outputs().len() as int)
                    == old(self).spec_outputs()
                &&& forall|k: int|
                    0 <= k < final(self).spec_pairs().len() ==> {
                        let pre_p = #[trigger] old(self).spec_pairs()[k];
                        let post_p = final(self).spec_pairs()[k];
                        if pre_p.rw_arena == arena {
                            if version <= pre_p.rw_sessions_version {
                                post_p == pre_p
                            } else {
                                post_p.rw_sessions == sessions
                                    && post_p.rw_sessions_version == version
                                    && post_p.ro_sessions == pre_p.ro_sessions
                                    && post_p.ro_sessions_version == pre_p.ro_sessions_version
                            }
                        } else if pre_p.ro_arena == arena {
                            if version <= pre_p.ro_sessions_version {
                                post_p == pre_p
                            } else {
                                post_p.ro_sessions == sessions
                                    && post_p.ro_sessions_version == version
                                    && post_p.rw_sessions == pre_p.rw_sessions
                                    && post_p.rw_sessions_version == pre_p.rw_sessions_version
                            }
                        } else {
                            post_p == pre_p
                        }
                    }
            },
    {
        let idx = match self.find_pair(arena) {
            Some(i) => i,
            None => return self.refuse(ExpandRule::UnknownPair),
        };
        let mut p = self.pairs[idx];
        let is_rw_arena = p.rw_arena == arena;
        if is_rw_arena {
            if version <= p.rw_sessions_version {
                return self.refuse(ExpandRule::StaleVersion);
            }
            p.rw_sessions_version = version;
            p.rw_sessions = sessions;
        } else {
            if version <= p.ro_sessions_version {
                return self.refuse(ExpandRule::StaleVersion);
            }
            let prev_ro_sessions = p.ro_sessions;
            p.ro_sessions_version = version;
            p.ro_sessions = sessions;
            if prev_ro_sessions > 1 && sessions <= 1 {
                p.rw_quota_exhausted = false;
            }
        }
        // If session count rose above 1, cancel any incompatible in-flight record to keep `wf`.
        if sessions > 1 {
            if let Some(f) = p.in_flight {
                if !f.from_free && (is_rw_arena || !f.private_quota) {
                    p.in_flight = None;
                }
            }
        }
        self.pairs.set(idx, p);
    }

    fn set_resizing(&mut self, arena: u32, resizing: bool)
        requires
            old(self).inv(),
        ensures
            final(self).inv(),
            final(self).spec_draining() == old(self).spec_draining(),
            final(self).spec_pairs().len() == old(self).spec_pairs().len(),
            if !has_arena(old(self).spec_pairs(), arena) {
                &&& final(self).spec_pairs() == old(self).spec_pairs()
                &&& final(self).spec_outputs()
                    == old(self).spec_outputs().push(ExpandOutput::Refused {
                        rule: ExpandRule::UnknownPair,
                    })
            } else {
                &&& final(self).spec_outputs() == old(self).spec_outputs()
                &&& forall|k: int|
                    0 <= k < final(self).spec_pairs().len() ==> {
                        let pre_p = #[trigger] old(self).spec_pairs()[k];
                        let post_p = final(self).spec_pairs()[k];
                        if pre_p.rw_arena == arena {
                            post_p.rw_resizing == resizing && post_p.ro_resizing == pre_p.ro_resizing
                        } else if pre_p.ro_arena == arena {
                            post_p.ro_resizing == resizing && post_p.rw_resizing == pre_p.rw_resizing
                        } else {
                            post_p == pre_p
                        }
                    }
            },
    {
        let idx = match self.find_pair(arena) {
            Some(i) => i,
            None => return self.refuse(ExpandRule::UnknownPair),
        };
        let mut p = self.pairs[idx];
        if p.rw_arena == arena {
            p.rw_resizing = resizing;
        } else {
            p.ro_resizing = resizing;
        }
        self.pairs.set(idx, p);
    }

    fn set_bounded(&mut self, arena: u32, bounded: bool)
        requires
            old(self).inv(),
        ensures
            final(self).inv(),
            final(self).spec_draining() == old(self).spec_draining(),
            final(self).spec_pairs().len() == old(self).spec_pairs().len(),
            if !has_arena(old(self).spec_pairs(), arena) {
                &&& final(self).spec_pairs() == old(self).spec_pairs()
                &&& final(self).spec_outputs()
                    == old(self).spec_outputs().push(ExpandOutput::Refused {
                        rule: ExpandRule::UnknownPair,
                    })
            } else {
                &&& final(self).spec_outputs() == old(self).spec_outputs()
                &&& forall|k: int|
                    0 <= k < final(self).spec_pairs().len() ==> {
                        let pre_p = #[trigger] old(self).spec_pairs()[k];
                        let post_p = final(self).spec_pairs()[k];
                        if pre_p.rw_arena == arena {
                            post_p.rw_bounded == bounded && post_p.ro_bounded == pre_p.ro_bounded
                        } else if pre_p.ro_arena == arena {
                            post_p.ro_bounded == bounded && post_p.rw_bounded == pre_p.rw_bounded
                        } else {
                            post_p == pre_p
                        }
                    }
            },
    {
        let idx = match self.find_pair(arena) {
            Some(i) => i,
            None => return self.refuse(ExpandRule::UnknownPair),
        };
        let mut p = self.pairs[idx];
        if p.rw_arena == arena {
            p.rw_bounded = bounded;
        } else {
            p.ro_bounded = bounded;
        }
        self.pairs.set(idx, p);
    }

    fn apply_resized_pair(
        mut p: DualPairState,
        is_rw: bool,
        units: u32,
        given_units: u32,
    ) -> (out: DualPairState)
        requires
            p.wf(),
        ensures
            out.wf(),
            out.rw_arena == p.rw_arena,
            out.ro_arena == p.ro_arena,
            if is_rw { out.rw_mapped == units } else { out.ro_mapped == units },
    {
        if is_rw {
            p.rw_mapped = units;
        } else {
            p.ro_mapped = units;
        }
        // Maintain conservation if pool_units has not yet received a matching PoolCapacity update.
        let sum = (p.rw_mapped as u64) + (p.ro_mapped as u64);
        if sum > (p.pool_units as u64) {
            if sum <= (u32::MAX as u64) {
                p.pool_units = sum as u32;
            } else {
                // Clamp the peer's tracked view to prevent u32 overflow while preserving `wf`.
                if is_rw {
                    p.ro_mapped = u32::MAX - p.rw_mapped;
                } else {
                    p.rw_mapped = u32::MAX - p.ro_mapped;
                }
                p.pool_units = u32::MAX;
            }
        }
        if p.rw_mapped > p.pool_ceiling_units {
            p.pool_ceiling_units = p.rw_mapped;
        }
        if p.ro_mapped > p.pool_ceiling_units {
            p.pool_ceiling_units = p.ro_mapped;
        }
        if let Some(f) = p.in_flight {
            let matches_target = match f.target {
                Subregion::Mutable => is_rw,
                Subregion::Immutable => !is_rw,
            };
            if matches_target {
                p.in_flight = None;
                if f.private_quota {
                    p.rw_quota_exhausted = units <= given_units;
                } else if !f.from_free {
                    if units <= given_units {
                        // Donor tail remained pinned: mark donor pinned so shortage relief falls
                        // back to preemption deterministically without spinning.
                        match f.donor {
                            Subregion::Mutable => p.rw_donor_pinned = true,
                            Subregion::Immutable => p.ro_donor_pinned = true,
                        }
                    } else {
                        match f.donor {
                            Subregion::Mutable => p.rw_donor_pinned = false,
                            Subregion::Immutable => p.ro_donor_pinned = false,
                        }
                    }
                }
            }
        }
        // If `arena` itself grew, it is no longer pinned as a future donor, and `rw` growth clears
        // `rw_quota_exhausted`.
        if units > given_units {
            if is_rw {
                p.rw_donor_pinned = false;
                p.rw_quota_exhausted = false;
            } else {
                p.ro_donor_pinned = false;
            }
        }
        p
    }

    fn resized(&mut self, arena: u32, units: u32, given_units: u32)
        requires
            old(self).inv(),
        ensures
            final(self).inv(),
            final(self).spec_draining() == old(self).spec_draining(),
            final(self).spec_pairs().len() == old(self).spec_pairs().len(),
            if !has_arena(old(self).spec_pairs(), arena) {
                &&& final(self).spec_pairs() == old(self).spec_pairs()
                &&& final(self).spec_outputs()
                    == old(self).spec_outputs().push(ExpandOutput::Refused {
                        rule: ExpandRule::UnknownPair,
                    })
            } else {
                &&& final(self).spec_outputs() == old(self).spec_outputs()
                &&& forall|k: int|
                    0 <= k < final(self).spec_pairs().len() ==> {
                        let pre_p = #[trigger] old(self).spec_pairs()[k];
                        let post_p = final(self).spec_pairs()[k];
                        if pre_p.rw_arena == arena {
                            post_p.rw_mapped == units
                        } else if pre_p.ro_arena == arena {
                            post_p.ro_mapped == units
                        } else {
                            post_p == pre_p
                        }
                    }
            },
    {
        let idx = match self.find_pair(arena) {
            Some(i) => i,
            None => return self.refuse(ExpandRule::UnknownPair),
        };
        let p = self.pairs[idx];
        let is_rw = p.rw_arena == arena;
        let updated = Self::apply_resized_pair(p, is_rw, units, given_units);
        self.pairs.set(idx, updated);
    }

    fn donor_freed(&mut self, arena: u32)
        requires
            old(self).inv(),
        ensures
            final(self).inv(),
            final(self).spec_draining() == old(self).spec_draining(),
            final(self).spec_pairs().len() == old(self).spec_pairs().len(),
            if !has_arena(old(self).spec_pairs(), arena) {
                &&& final(self).spec_pairs() == old(self).spec_pairs()
                &&& final(self).spec_outputs()
                    == old(self).spec_outputs().push(ExpandOutput::Refused {
                        rule: ExpandRule::UnknownPair,
                    })
            } else {
                &&& final(self).spec_outputs() == old(self).spec_outputs()
                &&& forall|k: int|
                    0 <= k < final(self).spec_pairs().len() ==> {
                        let pre_p = #[trigger] old(self).spec_pairs()[k];
                        let post_p = final(self).spec_pairs()[k];
                        if pre_p.rw_arena == arena {
                            !post_p.rw_donor_pinned
                                && post_p.ro_donor_pinned == pre_p.ro_donor_pinned
                                && post_p.rw_quota_exhausted == pre_p.rw_quota_exhausted
                        } else if pre_p.ro_arena == arena {
                            !post_p.ro_donor_pinned
                                && post_p.rw_donor_pinned == pre_p.rw_donor_pinned
                                && post_p.rw_quota_exhausted == pre_p.rw_quota_exhausted
                        } else {
                            post_p == pre_p
                        }
                    }
            },
    {
        let idx = match self.find_pair(arena) {
            Some(i) => i,
            None => return self.refuse(ExpandRule::UnknownPair),
        };
        let mut p = self.pairs[idx];
        if p.rw_arena == arena {
            p.rw_donor_pinned = false;
        } else {
            p.ro_donor_pinned = false;
        }
        self.pairs.set(idx, p);
    }

    fn cancel_in_flight(&mut self, arena: u32, flight_id: u64, donor_pinned: bool)
        requires
            old(self).inv(),
        ensures
            final(self).inv(),
            final(self).spec_draining() == old(self).spec_draining(),
            final(self).spec_pairs().len() == old(self).spec_pairs().len(),
            if !has_arena(old(self).spec_pairs(), arena) {
                &&& final(self).spec_pairs() == old(self).spec_pairs()
                &&& final(self).spec_outputs()
                    == old(self).spec_outputs().push(ExpandOutput::Refused {
                        rule: ExpandRule::UnknownPair,
                    })
            } else {
                &&& old(self).spec_outputs().len() <= final(self).spec_outputs().len()
                &&& final(self).spec_outputs().subrange(0, old(self).spec_outputs().len() as int)
                    == old(self).spec_outputs()
                &&& forall|k: int|
                    0 <= k < final(self).spec_pairs().len() ==> {
                        let pre_p = #[trigger] old(self).spec_pairs()[k];
                        let post_p = final(self).spec_pairs()[k];
                        if pre_p.rw_arena == arena || pre_p.ro_arena == arena {
                            match pre_p.in_flight {
                                Some(f) if f.id == flight_id => post_p.in_flight is None,
                                _ => post_p == pre_p,
                            }
                        } else {
                            post_p == pre_p
                        }
                    }
            },
    {
        let idx = match self.find_pair(arena) {
            Some(i) => i,
            None => return self.refuse(ExpandRule::UnknownPair),
        };
        let mut p = self.pairs[idx];
        let matched = match p.in_flight {
            Some(f) if f.id == flight_id => Some(f),
            _ => None,
        };
        let Some(f) = matched else {
            return self.refuse(ExpandRule::StaleVersion);
        };
        p.in_flight = None;
        if f.private_quota {
            p.rw_quota_exhausted = true;
        } else if donor_pinned {
            match f.donor {
                Subregion::Mutable => p.rw_donor_pinned = true,
                Subregion::Immutable => p.ro_donor_pinned = true,
            }
        }
        self.pairs.set(idx, p);
    }

    fn request_expand(
        &mut self,
        target_arena: u32,
        missing_units: u32,
        rw_held_units: u32,
        rw_reserve_units: u32,
    )
        requires
            old(self).inv(),
        ensures
            final(self).inv(),
            // NoExpandDuringDrain: never emits Expand while draining.
            old(self).spec_draining() ==> final(self).spec_outputs()
                == old(self).spec_outputs().push(ExpandOutput::Refused {
                    rule: ExpandRule::Draining,
                }),
            // Every emitted Expand satisfies single-session, non-draining, and hysteresis safety.
            final(self).spec_outputs().len() == old(self).spec_outputs().len() + 1,
            match final(self).spec_outputs().last() {
                ExpandOutput::Expand {
                    flight_id,
                    target_arena: t,
                    donor_arena: d,
                    units: u,
                    from_free,
                    private_quota,
                } => {
                    &&& !old(self).spec_draining()
                    &&& flight_id >= 1
                    &&& t == target_arena
                    &&& t != d
                    &&& u >= 1
                    &&& !(from_free && private_quota)
                    &&& exists|i: int| 0 <= i < old(self).spec_pairs().len() && {
                        let p = #[trigger] old(self).spec_pairs()[i];
                        &&& (p.rw_arena == t || p.ro_arena == t)
                        &&& p.in_flight is None
                        &&& flight_id == p.flight_seq + 1
                        &&& !p.rw_resizing && !p.ro_resizing
                        &&& !p.rw_bounded && !p.ro_bounded
                        &&& ((!from_free && !private_quota) ==> (p.rw_sessions <= 1 && p.ro_sessions <= 1))
                        &&& (private_quota ==> (t == p.rw_arena && p.rw_sessions <= 1 && p.ro_sessions > 1 && !p.rw_quota_exhausted && p.rw_mapped < p.pool_ceiling_units))
                        &&& (!from_free && !private_quota && t == p.rw_arena ==> !p.ro_donor_pinned)
                        &&& (!from_free && !private_quota && t == p.ro_arena ==> !p.rw_donor_pinned)
                    }
                }
                ExpandOutput::Refused { .. } => true,
            },
    {
        if self.draining {
            return self.refuse(ExpandRule::Draining);
        }
        if missing_units == 0 {
            return self.refuse(ExpandRule::ZeroUnits);
        }
        let idx = match self.find_pair(target_arena) {
            Some(i) => i,
            None => return self.refuse(ExpandRule::UnknownPair),
        };
        let mut p = self.pairs[idx];
        if p.in_flight.is_some() {
            return self.refuse(ExpandRule::InFlight);
        }
        if p.rw_resizing || p.ro_resizing {
            return self.refuse(ExpandRule::Resizing);
        }
        if p.rw_bounded || p.ro_bounded {
            return self.refuse(ExpandRule::Bounded);
        }
        let is_rw = p.rw_arena == target_arena;
        let (target_side, donor_side, donor_arena, donor_units, donor_pinned) = if is_rw {
            (Subregion::Mutable, Subregion::Immutable, p.ro_arena, p.ro_mapped, p.ro_donor_pinned)
        } else {
            (Subregion::Immutable, Subregion::Mutable, p.rw_arena, p.rw_mapped, p.rw_donor_pinned)
        };
        let free = p.free_units();
        let from_free = free > 0;
        let mut private_quota = false;
        let mut cap: u32 = free;
        if !from_free {
            if p.rw_sessions > 1 || p.ro_sessions > 1 {
                // Under shared `kv_ro` (`ro_sessions > 1`), cross-frontier migration is strictly
                // forbidden by `ExpandSingleSession`, while epoch-private `kv_rw` (`rw_sessions <= 1`)
                // may allocate unallocated numbering up to its per-region VA ceiling
                // `pool_ceiling_units` from GPU quota until `rw_quota_exhausted`
                // (`NoQuotaExhaustedSpin`), even when `ro_mapped + rw_mapped >= pool_ceiling_units`.
                if is_rw && p.rw_sessions <= 1 && p.ro_sessions > 1 {
                    if p.rw_quota_exhausted {
                        return self.refuse(ExpandRule::QuotaExhausted);
                    }
                    if p.rw_mapped < p.pool_ceiling_units {
                        private_quota = true;
                        cap = p.pool_ceiling_units - p.rw_mapped;
                    } else {
                        return self.refuse(ExpandRule::SharedSession);
                    }
                } else {
                    return self.refuse(ExpandRule::SharedSession);
                }
            } else {
                if donor_units == 0 {
                    return self.refuse(ExpandRule::NoRoom);
                }
                // NoPinnedDonorSpin: donor tail is pinned until a concrete DonorFreed / capacity event.
                if donor_pinned {
                    return self.refuse(ExpandRule::DonorPinned);
                }
                // Unified memory: `ro` takes `rw`'s surplus before it evicts a cached block, the
                // surplus being what `rw` maps beyond its held units, its step reserve and a one-quantum
                // hysteresis band retained after shrinking (so `RwToRo` and `RoToRw` shifts never chase
                // each other across integer-unit rounding boundaries).
                if !is_rw {
                    let headroom = rw_headroom_units(rw_reserve_units, p.quantum_units);
                    let rw_keep: u64 =
                        (rw_held_units as u64) + (headroom as u64) + (p.quantum_units as u64);
                    let rw_high: u64 = rw_keep + (p.quantum_units as u64);
                    if (p.rw_mapped as u64) < rw_high {
                        return self.refuse(ExpandRule::InsufficientRwHeadroom);
                    }
                    // Clamp the shift to `rw_mapped - rw_keep` so `kv_rw` always retains
                    // `rw_held_units + headroom + quantum_units` after shrinking, leaving a full
                    // one-quantum non-overlapping hysteresis band above `RoToRw`'s `headroom` trigger.
                    let avail: u64 = (p.rw_mapped as u64) - rw_keep;
                    let rw_max_shift = if avail > (donor_units as u64) {
                        donor_units
                    } else {
                        avail as u32
                    };
                    if rw_max_shift == 0 {
                        return self.refuse(ExpandRule::InsufficientRwHeadroom);
                    }
                    cap = rw_max_shift;
                } else {
                    // Under single-session ownership, `kv_rw` may grow directly from unallocated
                    // GPU quota (`pool_ceiling_units - pool_units`) before shifting segments out
                    // of `kv_ro`. Do not clamp `cap` to `donor_units` (`ro_mapped`) when more
                    // unallocated quota headroom exists, so multi-segment post-promote shortages
                    // coalesce into one expansion flight instead of 1-segment trickles.
                    let unalloc = if p.pool_ceiling_units > p.pool_units {
                        p.pool_ceiling_units - p.pool_units
                    } else {
                        0
                    };
                    cap = if unalloc > donor_units { unalloc } else { donor_units };
                }
            }
        }

        let aligned = round_up_to_quantum(missing_units, p.quantum_units);
        if p.flight_seq == u64::MAX {
            return self.refuse(ExpandRule::StaleVersion);
        }
        let flight_id = p.flight_seq + 1;
        let units = if aligned < cap { aligned } else { cap };
        p.flight_seq = flight_id;
        p.in_flight = Some(ExpandFlight {
            id: flight_id,
            target: target_side,
            donor: donor_side,
            units,
            from_free,
            private_quota,
        });
        self.pairs.set(idx, p);
        self.outputs.push_back(ExpandOutput::Expand {
            flight_id,
            target_arena,
            donor_arena,
            units,
            from_free,
            private_quota,
        });
    }
}

impl Default for DualExpandPolicy {
    fn default() -> Self {
        Self::new()
    }
}

impl Machine for DualExpandPolicy {
    type Input = ExpandInput;
    type Output = ExpandOutput;

    closed spec fn inv(&self) -> bool {
        self.spec_inv()
    }

    open spec fn spec_step(pre: Self, post: Self, input: Self::Input) -> bool {
        match input {
            ExpandInput::RequestExpand { target_arena, .. } => {
                &&& (pre.spec_draining() ==> post.spec_outputs()
                    == pre.spec_outputs().push(ExpandOutput::Refused {
                        rule: ExpandRule::Draining,
                    }))
                &&& post.spec_outputs().len() == pre.spec_outputs().len() + 1
                &&& match post.spec_outputs().last() {
                    ExpandOutput::Expand {
                        flight_id,
                        target_arena: t,
                        donor_arena: d,
                        units: u,
                        from_free,
                        private_quota,
                    } => {
                        &&& !pre.spec_draining()
                        &&& flight_id >= 1
                        &&& t == target_arena
                        &&& t != d
                        &&& u >= 1
                        &&& !(from_free && private_quota)
                        &&& exists|i: int| 0 <= i < pre.spec_pairs().len() && {
                            let p = #[trigger] pre.spec_pairs()[i];
                            &&& (p.rw_arena == t || p.ro_arena == t)
                            &&& p.in_flight is None
                            &&& flight_id == p.flight_seq + 1
                            &&& !p.rw_resizing && !p.ro_resizing
                            &&& !p.rw_bounded && !p.ro_bounded
                            &&& ((!from_free && !private_quota) ==> (p.rw_sessions <= 1 && p.ro_sessions <= 1))
                            &&& (private_quota ==> (t == p.rw_arena && p.rw_sessions <= 1 && p.ro_sessions > 1 && !p.rw_quota_exhausted && p.rw_mapped < p.pool_ceiling_units))
                            &&& (!from_free && !private_quota && t == p.rw_arena ==> !p.ro_donor_pinned)
                            &&& (!from_free && !private_quota && t == p.ro_arena ==> !p.rw_donor_pinned)
                        }
                    }
                    ExpandOutput::Refused { .. } => true,
                }
            }
            ExpandInput::SetDraining { draining } => {
                &&& post.spec_draining() == draining
                &&& post.spec_pairs() == pre.spec_pairs()
                &&& post.spec_outputs() == pre.spec_outputs()
            }
            ExpandInput::RegisterPair {
                rw_arena,
                ro_arena,
                rw_mapped,
                ro_mapped,
                pool_units,
                pool_ceiling_units: _,
                quantum_units,
            } => {
                &&& post.spec_draining() == pre.spec_draining()
                &&& if rw_arena == ro_arena
                    || quantum_units == 0
                    || (rw_mapped as int) + (ro_mapped as int) > (pool_units as int)
                    || has_arena(pre.spec_pairs(), rw_arena)
                    || has_arena(pre.spec_pairs(), ro_arena)
                {
                    &&& post.spec_pairs() == pre.spec_pairs()
                    &&& post.spec_outputs()
                        == pre.spec_outputs().push(ExpandOutput::Refused {
                            rule: ExpandRule::InvalidPair,
                        })
                } else {
                    &&& post.spec_pairs().len() == pre.spec_pairs().len() + 1
                    &&& post.spec_pairs().last().rw_arena == rw_arena
                    &&& post.spec_pairs().last().ro_arena == ro_arena
                    &&& post.spec_pairs().last().pool_units == pool_units
                    &&& post.spec_pairs().last().quantum_units == quantum_units
                    &&& post.spec_outputs() == pre.spec_outputs()
                }
            }
            ExpandInput::SetPoolCapacity { rw_arena, version, .. } => {
                &&& post.spec_draining() == pre.spec_draining()
                &&& post.spec_pairs().len() == pre.spec_pairs().len()
                &&& if !has_arena(pre.spec_pairs(), rw_arena) {
                    &&& post.spec_pairs() == pre.spec_pairs()
                    &&& post.spec_outputs()
                        == pre.spec_outputs().push(ExpandOutput::Refused {
                            rule: ExpandRule::UnknownPair,
                        })
                } else {
                    &&& pre.spec_outputs().len() <= post.spec_outputs().len()
                    &&& post.spec_outputs().subrange(0, pre.spec_outputs().len() as int)
                        == pre.spec_outputs()
                    &&& forall|k: int|
                        0 <= k < post.spec_pairs().len() ==> {
                            let pre_p = #[trigger] pre.spec_pairs()[k];
                            let post_p = post.spec_pairs()[k];
                            if pre_p.rw_arena == rw_arena || pre_p.ro_arena == rw_arena {
                                &&& post_p.pool_version >= pre_p.pool_version
                                &&& (version <= pre_p.pool_version ==> post_p == pre_p)
                            } else {
                                post_p == pre_p
                            }
                        }
                }
            }
            ExpandInput::SetSessions { arena, sessions, version } => {
                &&& post.spec_draining() == pre.spec_draining()
                &&& post.spec_pairs().len() == pre.spec_pairs().len()
                &&& if !has_arena(pre.spec_pairs(), arena) {
                    &&& post.spec_pairs() == pre.spec_pairs()
                    &&& post.spec_outputs()
                        == pre.spec_outputs().push(ExpandOutput::Refused {
                            rule: ExpandRule::UnknownPair,
                        })
                } else {
                    &&& pre.spec_outputs().len() <= post.spec_outputs().len()
                    &&& post.spec_outputs().subrange(0, pre.spec_outputs().len() as int)
                        == pre.spec_outputs()
                    &&& forall|k: int|
                        0 <= k < post.spec_pairs().len() ==> {
                            let pre_p = #[trigger] pre.spec_pairs()[k];
                            let post_p = post.spec_pairs()[k];
                            if pre_p.rw_arena == arena {
                                if version <= pre_p.rw_sessions_version {
                                    post_p == pre_p
                                } else {
                                    post_p.rw_sessions == sessions
                                        && post_p.rw_sessions_version == version
                                        && post_p.ro_sessions == pre_p.ro_sessions
                                        && post_p.ro_sessions_version == pre_p.ro_sessions_version
                                }
                            } else if pre_p.ro_arena == arena {
                                if version <= pre_p.ro_sessions_version {
                                    post_p == pre_p
                                } else {
                                    post_p.ro_sessions == sessions
                                        && post_p.ro_sessions_version == version
                                        && post_p.rw_sessions == pre_p.rw_sessions
                                        && post_p.rw_sessions_version == pre_p.rw_sessions_version
                                }
                            } else {
                                post_p == pre_p
                            }
                        }
                }
            }
            ExpandInput::SetResizing { arena, resizing } => {
                &&& post.spec_draining() == pre.spec_draining()
                &&& post.spec_pairs().len() == pre.spec_pairs().len()
                &&& if !has_arena(pre.spec_pairs(), arena) {
                    &&& post.spec_pairs() == pre.spec_pairs()
                    &&& post.spec_outputs()
                        == pre.spec_outputs().push(ExpandOutput::Refused {
                            rule: ExpandRule::UnknownPair,
                        })
                } else {
                    &&& post.spec_outputs() == pre.spec_outputs()
                    &&& forall|k: int|
                        0 <= k < post.spec_pairs().len() ==> {
                            let pre_p = #[trigger] pre.spec_pairs()[k];
                            let post_p = post.spec_pairs()[k];
                            if pre_p.rw_arena == arena {
                                post_p.rw_resizing == resizing && post_p.ro_resizing == pre_p.ro_resizing
                            } else if pre_p.ro_arena == arena {
                                post_p.ro_resizing == resizing && post_p.rw_resizing == pre_p.rw_resizing
                            } else {
                                post_p == pre_p
                            }
                        }
                }
            }
            ExpandInput::SetBounded { arena, bounded } => {
                &&& post.spec_draining() == pre.spec_draining()
                &&& post.spec_pairs().len() == pre.spec_pairs().len()
                &&& if !has_arena(pre.spec_pairs(), arena) {
                    &&& post.spec_pairs() == pre.spec_pairs()
                    &&& post.spec_outputs()
                        == pre.spec_outputs().push(ExpandOutput::Refused {
                            rule: ExpandRule::UnknownPair,
                        })
                } else {
                    &&& post.spec_outputs() == pre.spec_outputs()
                    &&& forall|k: int|
                        0 <= k < post.spec_pairs().len() ==> {
                            let pre_p = #[trigger] pre.spec_pairs()[k];
                            let post_p = post.spec_pairs()[k];
                            if pre_p.rw_arena == arena {
                                post_p.rw_bounded == bounded && post_p.ro_bounded == pre_p.ro_bounded
                            } else if pre_p.ro_arena == arena {
                                post_p.ro_bounded == bounded && post_p.rw_bounded == pre_p.rw_bounded
                            } else {
                                post_p == pre_p
                            }
                        }
                }
            }
            ExpandInput::Resized { arena, units, .. } => {
                &&& post.spec_draining() == pre.spec_draining()
                &&& post.spec_pairs().len() == pre.spec_pairs().len()
                &&& if !has_arena(pre.spec_pairs(), arena) {
                    &&& post.spec_pairs() == pre.spec_pairs()
                    &&& post.spec_outputs()
                        == pre.spec_outputs().push(ExpandOutput::Refused {
                            rule: ExpandRule::UnknownPair,
                        })
                } else {
                    &&& post.spec_outputs() == pre.spec_outputs()
                    &&& forall|k: int|
                        0 <= k < post.spec_pairs().len() ==> {
                            let pre_p = #[trigger] pre.spec_pairs()[k];
                            let post_p = post.spec_pairs()[k];
                            if pre_p.rw_arena == arena {
                                post_p.rw_mapped == units
                            } else if pre_p.ro_arena == arena {
                                post_p.ro_mapped == units
                            } else {
                                post_p == pre_p
                            }
                        }
                }
            }
            ExpandInput::DonorFreed { arena } => {
                &&& post.spec_draining() == pre.spec_draining()
                &&& post.spec_pairs().len() == pre.spec_pairs().len()
                &&& if !has_arena(pre.spec_pairs(), arena) {
                    &&& post.spec_pairs() == pre.spec_pairs()
                    &&& post.spec_outputs()
                        == pre.spec_outputs().push(ExpandOutput::Refused {
                            rule: ExpandRule::UnknownPair,
                        })
                } else {
                    &&& post.spec_outputs() == pre.spec_outputs()
                    &&& forall|k: int|
                        0 <= k < post.spec_pairs().len() ==> {
                            let pre_p = #[trigger] pre.spec_pairs()[k];
                            let post_p = post.spec_pairs()[k];
                            if pre_p.rw_arena == arena {
                                !post_p.rw_donor_pinned
                                    && post_p.ro_donor_pinned == pre_p.ro_donor_pinned
                                    && post_p.rw_quota_exhausted == pre_p.rw_quota_exhausted
                            } else if pre_p.ro_arena == arena {
                                !post_p.ro_donor_pinned
                                    && post_p.rw_donor_pinned == pre_p.rw_donor_pinned
                                    && post_p.rw_quota_exhausted == pre_p.rw_quota_exhausted
                            } else {
                                post_p == pre_p
                            }
                        }
                }
            }
            ExpandInput::CancelInFlight { arena, flight_id, .. } => {
                &&& post.spec_draining() == pre.spec_draining()
                &&& post.spec_pairs().len() == pre.spec_pairs().len()
                &&& if !has_arena(pre.spec_pairs(), arena) {
                    &&& post.spec_pairs() == pre.spec_pairs()
                    &&& post.spec_outputs()
                        == pre.spec_outputs().push(ExpandOutput::Refused {
                            rule: ExpandRule::UnknownPair,
                        })
                } else {
                    &&& pre.spec_outputs().len() <= post.spec_outputs().len()
                    &&& post.spec_outputs().subrange(0, pre.spec_outputs().len() as int)
                        == pre.spec_outputs()
                    &&& forall|k: int|
                        0 <= k < post.spec_pairs().len() ==> {
                            let pre_p = #[trigger] pre.spec_pairs()[k];
                            let post_p = post.spec_pairs()[k];
                            if pre_p.rw_arena == arena || pre_p.ro_arena == arena {
                                match pre_p.in_flight {
                                    Some(f) if f.id == flight_id => post_p.in_flight is None,
                                    _ => post_p == pre_p,
                                }
                            } else {
                                post_p == pre_p
                            }
                        }
                }
            }
        }
    }

    fn take(&mut self, input: Self::Input) {
        match input {
            ExpandInput::RegisterPair {
                rw_arena,
                ro_arena,
                rw_mapped,
                ro_mapped,
                pool_units,
                pool_ceiling_units,
                quantum_units,
            } => self.register_pair(
                rw_arena,
                ro_arena,
                rw_mapped,
                ro_mapped,
                pool_units,
                pool_ceiling_units,
                quantum_units,
            ),
            ExpandInput::SetPoolCapacity { rw_arena, pool_units, version } => {
                self.set_pool_capacity(rw_arena, pool_units, version)
            }
            ExpandInput::SetSessions { arena, sessions, version } => {
                self.set_sessions(arena, sessions, version)
            }
            ExpandInput::SetDraining { draining } => {
                self.draining = draining;
            }
            ExpandInput::SetResizing { arena, resizing } => self.set_resizing(arena, resizing),
            ExpandInput::SetBounded { arena, bounded } => self.set_bounded(arena, bounded),
            ExpandInput::Resized { arena, units, given_units } => {
                self.resized(arena, units, given_units)
            }
            ExpandInput::DonorFreed { arena } => self.donor_freed(arena),
            ExpandInput::CancelInFlight { arena, flight_id, donor_pinned } => {
                self.cancel_in_flight(arena, flight_id, donor_pinned)
            }
            ExpandInput::RequestExpand {
                target_arena,
                missing_units,
                rw_held_units,
                rw_reserve_units,
            } => self.request_expand(target_arena, missing_units, rw_held_units, rw_reserve_units),
        }
    }

    fn next(&mut self) -> Option<Self::Output> {
        self.outputs.pop_front()
    }
}

} // verus!

#[cfg(test)]
mod tests {
    use super::*;
    use crate::machine::drain;

    #[test]
    fn expand_policy_enforces_single_session_drain_and_event_driven_pin() {
        let mut pol = DualExpandPolicy::new();
        pol.take(ExpandInput::RegisterPair {
            rw_arena: 0,
            ro_arena: 1,
            rw_mapped: 16,
            ro_mapped: 48,
            pool_units: 64,
            pool_ceiling_units: 64,
            quantum_units: 16,
        });
        assert!(drain(&mut pol).is_empty());

        // 1. ExpandDuringDrain rejected deterministically.
        pol.take(ExpandInput::SetDraining { draining: true });
        pol.take(ExpandInput::RequestExpand {
            target_arena: 0,
            missing_units: 4,
            rw_held_units: 14,
            rw_reserve_units: 2,
        });
        assert_eq!(
            drain(&mut pol),
            vec![ExpandOutput::Refused {
                rule: ExpandRule::Draining
            }]
        );
        pol.take(ExpandInput::SetDraining { draining: false });

        // 2. Cross-frontier migration while shared (`ExpandWhileShared`) is rejected whenever
        // `target == ro` under `ro_sessions > 1` or `rw_sessions > 1` (while `target == rw` with
        // unshared `rw_sessions <= 1` and `rw_mapped < pool_ceiling_units` is tested for
        // epoch-private quota growth separately).
        pol.take(ExpandInput::SetSessions {
            arena: 1,
            sessions: 2,
            version: 1,
        });
        pol.take(ExpandInput::RequestExpand {
            target_arena: 1,
            missing_units: 4,
            rw_held_units: 14,
            rw_reserve_units: 2,
        });
        assert_eq!(
            drain(&mut pol),
            vec![ExpandOutput::Refused {
                rule: ExpandRule::SharedSession
            }]
        );
        pol.take(ExpandInput::SetSessions {
            arena: 0,
            sessions: 2,
            version: 1,
        });
        pol.take(ExpandInput::RequestExpand {
            target_arena: 0,
            missing_units: 4,
            rw_held_units: 14,
            rw_reserve_units: 2,
        });
        assert_eq!(
            drain(&mut pol),
            vec![ExpandOutput::Refused {
                rule: ExpandRule::SharedSession
            }]
        );
        pol.take(ExpandInput::SetSessions {
            arena: 0,
            sessions: 1,
            version: 2,
        });
        pol.take(ExpandInput::SetSessions {
            arena: 1,
            sessions: 1,
            version: 2,
        });

        // 3. Event-driven donor_pinned: unchanged Resized marks donor pinned; next RequestExpand
        // refuses with DonorPinned (zero spin, zero 2s timer); DonorFreed wakes deterministically.
        pol.take(ExpandInput::RequestExpand {
            target_arena: 0,
            missing_units: 4,
            rw_held_units: 16,
            rw_reserve_units: 2,
        });
        assert_eq!(
            drain(&mut pol),
            vec![ExpandOutput::Expand {
                flight_id: 1,
                target_arena: 0,
                donor_arena: 1,
                units: 16,
                from_free: false,
                private_quota: false,
            }]
        );
        pol.take(ExpandInput::Resized {
            arena: 0,
            units: 16,
            given_units: 16,
        });
        assert!(pol.donor_pinned(1));
        pol.take(ExpandInput::RequestExpand {
            target_arena: 0,
            missing_units: 4,
            rw_held_units: 16,
            rw_reserve_units: 2,
        });
        assert_eq!(
            drain(&mut pol),
            vec![ExpandOutput::Refused {
                rule: ExpandRule::DonorPinned
            }]
        );
        pol.take(ExpandInput::DonorFreed { arena: 1 });
        assert!(!pol.donor_pinned(1));
        pol.take(ExpandInput::RequestExpand {
            target_arena: 0,
            missing_units: 4,
            rw_held_units: 16,
            rw_reserve_units: 2,
        });
        assert_eq!(
            drain(&mut pol),
            vec![ExpandOutput::Expand {
                flight_id: 2,
                target_arena: 0,
                donor_arena: 1,
                units: 16,
                from_free: false,
                private_quota: false,
            }]
        );
    }

    #[test]
    fn unknown_arena_handlers_uniformly_refuse_with_unknown_pair() {
        let mut pol = DualExpandPolicy::new();
        let unknown = 99u32;
        assert_eq!(pol.free_units(unknown), None);
        assert_eq!(pol.pool_units(unknown), None);
        assert_eq!(pol.pool_version(unknown), None);
        assert_eq!(pol.sessions_version(unknown), None);
        assert_eq!(pol.active_flight_id(unknown), None);
        let inputs = [
            ExpandInput::SetPoolCapacity {
                rw_arena: unknown,
                pool_units: 64,
                version: 1,
            },
            ExpandInput::SetSessions {
                arena: unknown,
                sessions: 2,
                version: 1,
            },
            ExpandInput::SetResizing {
                arena: unknown,
                resizing: true,
            },
            ExpandInput::SetBounded {
                arena: unknown,
                bounded: true,
            },
            ExpandInput::Resized {
                arena: unknown,
                units: 32,
                given_units: 16,
            },
            ExpandInput::DonorFreed { arena: unknown },
            ExpandInput::CancelInFlight {
                arena: unknown,
                flight_id: 1,
                donor_pinned: false,
            },
            ExpandInput::RequestExpand {
                target_arena: unknown,
                missing_units: 4,
                rw_held_units: 0,
                rw_reserve_units: 0,
            },
        ];
        for input in inputs {
            pol.take(input);
            assert_eq!(
                drain(&mut pol),
                vec![ExpandOutput::Refused {
                    rule: ExpandRule::UnknownPair
                }],
                "input {input:?} must uniformly refuse unknown arena"
            );
        }
    }

    #[test]
    fn stale_versions_and_mismatched_flight_cancellations_are_rejected_without_corrupting_mirror() {
        let mut pol = DualExpandPolicy::new();
        pol.take(ExpandInput::RegisterPair {
            rw_arena: 0,
            ro_arena: 1,
            rw_mapped: 16,
            ro_mapped: 48,
            pool_units: 64,
            pool_ceiling_units: 64,
            quantum_units: 16,
        });
        assert!(drain(&mut pol).is_empty());

        // Version 0 (unversioned) is rejected as stale.
        pol.take(ExpandInput::SetPoolCapacity {
            rw_arena: 0,
            pool_units: 96,
            version: 0,
        });
        assert_eq!(
            drain(&mut pol),
            vec![ExpandOutput::Refused {
                rule: ExpandRule::StaleVersion
            }]
        );
        assert_eq!(pol.pool_units(0), Some(64));
        assert_eq!(pol.pool_version(0), Some(0));

        // Newer version 10 advances pool_units; out-of-order version 5 and duplicate 10 are ignored.
        pol.take(ExpandInput::SetPoolCapacity {
            rw_arena: 0,
            pool_units: 96,
            version: 10,
        });
        assert!(drain(&mut pol).is_empty());
        assert_eq!(pol.pool_units(0), Some(96));
        assert_eq!(pol.free_units(0), Some(32));
        assert_eq!(pol.pool_version(0), Some(10));

        for stale in [5u64, 10u64] {
            pol.take(ExpandInput::SetPoolCapacity {
                rw_arena: 0,
                pool_units: 64,
                version: stale,
            });
            assert_eq!(
                drain(&mut pol),
                vec![ExpandOutput::Refused {
                    rule: ExpandRule::StaleVersion
                }]
            );
            assert_eq!(pol.pool_units(0), Some(96));
            assert_eq!(pol.pool_version(0), Some(10));
        }

        // Newer session version 7 applies; older session version 4 cannot re-enable cross-frontier.
        pol.take(ExpandInput::SetSessions {
            arena: 1,
            sessions: 2,
            version: 7,
        });
        assert!(drain(&mut pol).is_empty());
        assert_eq!(pol.sessions_version(1), Some(7));
        pol.take(ExpandInput::SetSessions {
            arena: 1,
            sessions: 1,
            version: 4,
        });
        assert_eq!(
            drain(&mut pol),
            vec![ExpandOutput::Refused {
                rule: ExpandRule::StaleVersion
            }]
        );
        assert_eq!(pol.sessions_version(1), Some(7));

        // Return to single session with version 8 and exhaust free pool to test cross-frontier flights.
        pol.take(ExpandInput::SetSessions {
            arena: 1,
            sessions: 1,
            version: 8,
        });
        pol.take(ExpandInput::SetPoolCapacity {
            rw_arena: 0,
            pool_units: 64,
            version: 11,
        });
        assert!(drain(&mut pol).is_empty());

        // Start flight 1, cancel with wrong flight_id 99 (rejected), then cancel flight 1 with
        // donor_pinned = true (sets ro_donor_pinned without synthesizing Resized).
        pol.take(ExpandInput::RequestExpand {
            target_arena: 0,
            missing_units: 16,
            rw_held_units: 16,
            rw_reserve_units: 2,
        });
        assert_eq!(
            drain(&mut pol),
            vec![ExpandOutput::Expand {
                flight_id: 1,
                target_arena: 0,
                donor_arena: 1,
                units: 16,
                from_free: false,
                private_quota: false,
            }]
        );
        assert_eq!(pol.active_flight_id(0), Some(1));

        pol.take(ExpandInput::CancelInFlight {
            arena: 0,
            flight_id: 99,
            donor_pinned: true,
        });
        assert_eq!(
            drain(&mut pol),
            vec![ExpandOutput::Refused {
                rule: ExpandRule::StaleVersion
            }]
        );
        assert_eq!(pol.active_flight_id(0), Some(1));
        assert!(!pol.donor_pinned(1));

        pol.take(ExpandInput::CancelInFlight {
            arena: 0,
            flight_id: 1,
            donor_pinned: true,
        });
        assert!(drain(&mut pol).is_empty());
        assert_eq!(pol.active_flight_id(0), None);
        assert!(pol.donor_pinned(1));

        // Duplicate late cancel for flight 1 after flight 2 started must not touch flight 2.
        pol.take(ExpandInput::DonorFreed { arena: 1 });
        pol.take(ExpandInput::RequestExpand {
            target_arena: 0,
            missing_units: 16,
            rw_held_units: 16,
            rw_reserve_units: 2,
        });
        assert_eq!(
            drain(&mut pol),
            vec![ExpandOutput::Expand {
                flight_id: 2,
                target_arena: 0,
                donor_arena: 1,
                units: 16,
                from_free: false,
                private_quota: false,
            }]
        );
        pol.take(ExpandInput::CancelInFlight {
            arena: 0,
            flight_id: 1,
            donor_pinned: true,
        });
        assert_eq!(
            drain(&mut pol),
            vec![ExpandOutput::Refused {
                rule: ExpandRule::StaleVersion
            }]
        );
        assert_eq!(pol.active_flight_id(0), Some(2));
        assert!(!pol.donor_pinned(1));
    }

    #[test]
    fn quantum_aligned_headroom_and_rw_to_ro_clamp_preserve_keep_floor() {
        assert_eq!(round_up_to_quantum(0, 16), 0);
        assert_eq!(round_up_to_quantum(1, 16), 16);
        assert_eq!(round_up_to_quantum(16, 16), 16);
        assert_eq!(round_up_to_quantum(17, 16), 32);
        assert_eq!(lookahead_watermark_units(0, 8), 8);
        assert_eq!(lookahead_watermark_units(10, 8), 16);
        assert_eq!(rw_headroom_units(0, 16), 16);
        assert_eq!(rw_headroom_units(20, 16), 32);

        // Zero quantum_units must be refused as InvalidPair.
        let mut bad = DualExpandPolicy::new();
        bad.take(ExpandInput::RegisterPair {
            rw_arena: 0,
            ro_arena: 1,
            rw_mapped: 8,
            ro_mapped: 8,
            pool_units: 16,
            pool_ceiling_units: 16,
            quantum_units: 0,
        });
        assert_eq!(
            drain(&mut bad),
            vec![ExpandOutput::Refused {
                rule: ExpandRule::InvalidPair
            }]
        );

        // With `quantum_units = 16`, `rw_held = 30`, `rw_reserve = 20`:
        // `headroom = round_up_to_quantum(20, 16) = 32`,
        // `rw_keep = 30 + 32 + 16 = 78`, `rw_high = 78 + 16 = 94`.
        // `kv_ro` expands in quantum-aligned batches (64 when `missing_units = 50`) and clamps
        // the final shift to `rw_mapped - rw_keep` without dropping `kv_rw` below `rw_keep`.
        let mut pol = DualExpandPolicy::new();
        pol.take(ExpandInput::RegisterPair {
            rw_arena: 0,
            ro_arena: 1,
            rw_mapped: 200,
            ro_mapped: 800,
            pool_units: 1000,
            pool_ceiling_units: 1000,
            quantum_units: 16,
        });
        let mut rw_mapped = 200u32;
        let mut ro_mapped = 800u32;
        let mut shifts = Vec::new();
        loop {
            pol.take(ExpandInput::RequestExpand {
                target_arena: 1,
                missing_units: 50,
                rw_held_units: 30,
                rw_reserve_units: 20,
            });
            match drain(&mut pol).as_slice() {
                [
                    ExpandOutput::Expand {
                        target_arena: 1,
                        donor_arena: 0,
                        units,
                        from_free: false,
                        ..
                    },
                ] => {
                    shifts.push(*units);
                    let prev_rw = rw_mapped;
                    let prev_ro = ro_mapped;
                    rw_mapped -= *units;
                    ro_mapped += *units;
                    pol.take(ExpandInput::Resized {
                        arena: 0,
                        units: rw_mapped,
                        given_units: prev_rw,
                    });
                    pol.take(ExpandInput::Resized {
                        arena: 1,
                        units: ro_mapped,
                        given_units: prev_ro,
                    });
                    assert!(drain(&mut pol).is_empty());
                }
                [
                    ExpandOutput::Refused {
                        rule: ExpandRule::InsufficientRwHeadroom,
                    },
                ] => break,
                other => panic!("unexpected RwToRo output: {other:?}"),
            }
        }
        // `round_up_to_quantum(50, 16) = 64`; 200 - 64 = 136 >= 94 -> clamped to 136 - 78 = 58 (< 94 -> stop).
        assert_eq!(shifts, vec![64, 58]);
        assert_eq!(rw_mapped, 78);
        assert_eq!(ro_mapped, 922);

        // Even a huge `missing_units` request must clamp strictly to `rw_mapped - rw_keep`
        // instead of draining `kv_rw` below `rw_keep`.
        let mut clamped = DualExpandPolicy::new();
        clamped.take(ExpandInput::RegisterPair {
            rw_arena: 0,
            ro_arena: 1,
            rw_mapped: 100,
            ro_mapped: 900,
            pool_units: 1000,
            pool_ceiling_units: 1000,
            quantum_units: 16,
        });
        clamped.take(ExpandInput::RequestExpand {
            target_arena: 1,
            missing_units: 500,
            rw_held_units: 30,
            rw_reserve_units: 20,
        });
        assert_eq!(
            drain(&mut clamped),
            vec![ExpandOutput::Expand {
                flight_id: 1,
                target_arena: 1,
                donor_arena: 0,
                units: 22,
                from_free: false,
                private_quota: false,
            }]
        );

        // Anti-oscillation across integer-unit rounding boundaries (`quantum = 1`, `headroom = 1`):
        // if `RoToRw` just grew `rw_mapped: 5 -> 6` when `rw_held` was `4.01` (`rw_held_units = 5`),
        // a sub-quantum drop to `rw_held = 3.99` (`rw_held_units = 4`) must NOT trigger `RwToRo`
        // (requires `rw_held_units <= 3`, i.e., a full quantum drop, and shrinking `6 -> 5` still
        // leaves `>= headroom + quantum = 2` free units above `RoToRw`'s `headroom = 1` trigger).
        let mut hyst = DualExpandPolicy::new();
        hyst.take(ExpandInput::RegisterPair {
            rw_arena: 0,
            ro_arena: 1,
            rw_mapped: 6,
            ro_mapped: 138,
            pool_units: 144,
            pool_ceiling_units: 144,
            quantum_units: 1,
        });
        hyst.take(ExpandInput::RequestExpand {
            target_arena: 1,
            missing_units: 1,
            rw_held_units: 4,
            rw_reserve_units: 1,
        });
        assert_eq!(
            drain(&mut hyst),
            vec![ExpandOutput::Refused {
                rule: ExpandRule::InsufficientRwHeadroom,
            }]
        );
        hyst.take(ExpandInput::RequestExpand {
            target_arena: 1,
            missing_units: 1,
            rw_held_units: 3,
            rw_reserve_units: 1,
        });
        assert_eq!(
            drain(&mut hyst),
            vec![ExpandOutput::Expand {
                flight_id: 1,
                target_arena: 1,
                donor_arena: 0,
                units: 1,
                from_free: false,
                private_quota: false,
            }]
        );
    }

    #[test]
    fn private_quota_under_shared_ro_never_spins_on_donor_freed_or_redundant_mirrors() {
        let mut pol = DualExpandPolicy::new();
        pol.take(ExpandInput::RegisterPair {
            rw_arena: 0,
            ro_arena: 1,
            rw_mapped: 5,
            ro_mapped: 376,
            pool_units: 381,
            pool_ceiling_units: 429,
            quantum_units: 1,
        });
        pol.take(ExpandInput::SetSessions {
            arena: 1,
            sessions: 2,
            version: 1,
        });
        assert!(drain(&mut pol).is_empty());
        assert!(pol.can_grow_private_quota(0));

        // 1. Shared `kv_ro` expansion remains strictly refused by `SharedSession`.
        pol.take(ExpandInput::RequestExpand {
            target_arena: 1,
            missing_units: 1,
            rw_held_units: 0,
            rw_reserve_units: 0,
        });
        assert_eq!(
            drain(&mut pol),
            vec![ExpandOutput::Refused {
                rule: ExpandRule::SharedSession
            }]
        );

        // 2. Epoch-private `kv_rw` emits ONE `private_quota: true` flight below ceiling.
        pol.take(ExpandInput::RequestExpand {
            target_arena: 0,
            missing_units: 1,
            rw_held_units: 5,
            rw_reserve_units: 1,
        });
        assert_eq!(
            drain(&mut pol),
            vec![ExpandOutput::Expand {
                flight_id: 1,
                target_arena: 0,
                donor_arena: 1,
                units: 1,
                from_free: false,
                private_quota: true,
            }]
        );

        // 3. Cancellation on GPU quota exhaustion marks `rw_quota_exhausted`.
        pol.take(ExpandInput::CancelInFlight {
            arena: 0,
            flight_id: 1,
            donor_pinned: false,
        });
        assert!(drain(&mut pol).is_empty());
        assert!(pol.rw_quota_exhausted(0));
        assert!(!pol.can_grow_private_quota(0));

        // 4. `DonorFreed`, unchanged `SetPoolCapacity`, and redundant `SetSessions(rw, 1)` while
        // `ro_sessions == 2` must NEVER clear `rw_quota_exhausted` (eliminating 1500/s spin).
        pol.take(ExpandInput::DonorFreed { arena: 0 });
        pol.take(ExpandInput::DonorFreed { arena: 1 });
        pol.take(ExpandInput::SetPoolCapacity {
            rw_arena: 0,
            pool_units: 381,
            version: 2,
        });
        pol.take(ExpandInput::SetSessions {
            arena: 0,
            sessions: 1,
            version: 2,
        });
        assert!(drain(&mut pol).is_empty());
        assert!(pol.rw_quota_exhausted(0));
        pol.take(ExpandInput::RequestExpand {
            target_arena: 0,
            missing_units: 1,
            rw_held_units: 5,
            rw_reserve_units: 1,
        });
        assert_eq!(
            drain(&mut pol),
            vec![ExpandOutput::Refused {
                rule: ExpandRule::QuotaExhausted
            }]
        );

        // 5. Real pool capacity increase OR `ro_sessions` dropping to 1 clears exhaustion.
        pol.take(ExpandInput::SetPoolCapacity {
            rw_arena: 0,
            pool_units: 382,
            version: 3,
        });
        assert!(!pol.rw_quota_exhausted(0));
        pol.take(ExpandInput::SetPoolCapacity {
            rw_arena: 0,
            pool_units: 381,
            version: 4,
        });
        pol.take(ExpandInput::RequestExpand {
            target_arena: 0,
            missing_units: 1,
            rw_held_units: 5,
            rw_reserve_units: 1,
        });
        let _ = drain(&mut pol);
        pol.take(ExpandInput::CancelInFlight {
            arena: 0,
            flight_id: 2,
            donor_pinned: false,
        });
        assert!(pol.rw_quota_exhausted(0));
        pol.take(ExpandInput::SetSessions {
            arena: 1,
            sessions: 1,
            version: 5,
        });
        assert!(!pol.rw_quota_exhausted(0));
    }

    /// Regression for `#440`: under shared `kv_ro` (`ro_sessions == 2`), epoch-private `kv_rw`
    /// may still expand from GPU quota up to its per-region VA ceiling `pool_ceiling_units` even
    /// when `ro_mapped + rw_mapped == pool_ceiling_units` (`ro=7, rw=5, ceiling=12`), without
    /// bumping `pool_ceiling_units` when `PoolCapacity` reflects `ro + rw > ceiling` (`14`), and
    /// stops cleanly once `rw_mapped == pool_ceiling_units`.
    #[test]
    fn shared_ro_allows_private_rw_growth_to_region_ceiling_even_when_sum_reaches_ceiling() {
        let mut pol = DualExpandPolicy::new();
        pol.take(ExpandInput::RegisterPair {
            rw_arena: 1,
            ro_arena: 2,
            rw_mapped: 5,
            ro_mapped: 7,
            pool_units: 12,
            pool_ceiling_units: 12,
            quantum_units: 1,
        });
        assert!(drain(&mut pol).is_empty());
        pol.take(ExpandInput::SetSessions {
            arena: 2,
            sessions: 2,
            version: 1,
        });
        assert!(drain(&mut pol).is_empty());
        assert!(pol.can_grow_private_quota(1));

        // Request 2 units for `kv_rw`: emits `private_quota: true` even though `ro + rw == 12`.
        pol.take(ExpandInput::RequestExpand {
            target_arena: 1,
            missing_units: 2,
            rw_held_units: 5,
            rw_reserve_units: 1,
        });
        assert_eq!(
            drain(&mut pol),
            vec![ExpandOutput::Expand {
                flight_id: 1,
                target_arena: 1,
                donor_arena: 2,
                units: 2,
                from_free: false,
                private_quota: true,
            }]
        );

        // `kv_rw` grows from 5 -> 7 while `kv_ro` stays 7 (`pool_units = 14`); `pool_ceiling_units`
        // remains 12 (never inflated by `ro + rw`).
        pol.take(ExpandInput::SetPoolCapacity {
            rw_arena: 1,
            pool_units: 14,
            version: 2,
        });
        pol.take(ExpandInput::Resized {
            arena: 1,
            units: 7,
            given_units: 5,
        });
        assert!(drain(&mut pol).is_empty());
        assert!(pol.can_grow_private_quota(1));

        // Grow all the way to `rw_mapped == 12` (`pool_ceiling_units`): capped at `12 - 7 = 5`.
        pol.take(ExpandInput::RequestExpand {
            target_arena: 1,
            missing_units: 10,
            rw_held_units: 7,
            rw_reserve_units: 1,
        });
        assert_eq!(
            drain(&mut pol),
            vec![ExpandOutput::Expand {
                flight_id: 2,
                target_arena: 1,
                donor_arena: 2,
                units: 5,
                from_free: false,
                private_quota: true,
            }]
        );
        pol.take(ExpandInput::SetPoolCapacity {
            rw_arena: 1,
            pool_units: 19,
            version: 3,
        });
        pol.take(ExpandInput::Resized {
            arena: 1,
            units: 12,
            given_units: 7,
        });
        assert!(drain(&mut pol).is_empty());
        assert!(!pol.can_grow_private_quota(1));

        // Past `rw_mapped == pool_ceiling_units`, further growth is refused cleanly.
        pol.take(ExpandInput::RequestExpand {
            target_arena: 1,
            missing_units: 1,
            rw_held_units: 12,
            rw_reserve_units: 1,
        });
        assert_eq!(
            drain(&mut pol),
            vec![ExpandOutput::Refused {
                rule: ExpandRule::SharedSession,
            }]
        );
    }

    #[test]
    fn should_defer_ro_eviction_protects_shared_ro_while_rw_has_surplus_and_resumes_when_tight() {
        let mut pol = DualExpandPolicy::new();
        pol.take(ExpandInput::RegisterPair {
            rw_arena: 0,
            ro_arena: 1,
            rw_mapped: 7,
            ro_mapped: 5,
            pool_units: 12,
            pool_ceiling_units: 12,
            quantum_units: 1,
        });
        assert!(drain(&mut pol).is_empty());

        // Single-session steady state (`ro_sessions == 1`, not draining): never defer.
        assert!(!pol.should_defer_ro_eviction(1, 1, 1));

        // Coexisting epoch (`ro_sessions == 2`) with `rw_mapped = 7 >= rw_high = 1 + 1 + 2 = 4`:
        // defer LRU eviction in `kv_ro` so newly committed blocks park in surplus `kv_rw`.
        pol.take(ExpandInput::SetSessions {
            arena: 1,
            sessions: 2,
            version: 1,
        });
        assert!(pol.should_defer_ro_eviction(1, 1, 1));
        assert!(pol.should_defer_ro_eviction(1, 4, 1));

        // Once `kv_rw` fills past `rw_high` (`rw_held = 5`, `rw_high = 8 > 7`), stop deferring so
        // `kv_ro` recycles cold unheld blocks and prevents `kv_rw` starvation.
        assert!(!pol.should_defer_ro_eviction(1, 5, 1));

        // Active shrinking bound on `kv_ro` or pinned `kv_rw` donor overrides deferral.
        pol.take(ExpandInput::SetBounded {
            arena: 1,
            bounded: true,
        });
        assert!(!pol.should_defer_ro_eviction(1, 1, 1));
        pol.take(ExpandInput::SetBounded {
            arena: 1,
            bounded: false,
        });
        assert!(pol.should_defer_ro_eviction(1, 1, 1));

        // Peer closes (`ro_sessions == 1`): deferral ends so `RwToRo` can expand immediately.
        pol.take(ExpandInput::SetSessions {
            arena: 1,
            sessions: 1,
            version: 2,
        });
        assert!(!pol.should_defer_ro_eviction(1, 1, 1));

        // Lending/shrinking drain with surplus `kv_rw` also avoids evicting shared `kv_ro`.
        pol.take(ExpandInput::SetDraining { draining: true });
        assert!(pol.should_defer_ro_eviction(1, 1, 1));
        assert!(!pol.should_defer_ro_eviction(1, 5, 1));
    }

    #[test]
    fn single_session_rw_expand_uses_unallocated_quota_headroom_beyond_ro_mapped() {
        let mut pol = DualExpandPolicy::new();
        // Post-promote single-session pair where `ro_mapped == 1` but unallocated GPU quota
        // headroom below `pool_ceiling_units` is `100 - 17 = 83` segments.
        pol.take(ExpandInput::RegisterPair {
            rw_arena: 21,
            ro_arena: 22,
            rw_mapped: 16,
            ro_mapped: 1,
            pool_units: 17,
            pool_ceiling_units: 100,
            quantum_units: 1,
        });
        assert!(drain(&mut pol).is_empty());

        pol.take(ExpandInput::RequestExpand {
            target_arena: 21,
            missing_units: 6,
            rw_held_units: 16,
            rw_reserve_units: 1,
        });
        assert_eq!(
            drain(&mut pol),
            vec![ExpandOutput::Expand {
                flight_id: 1,
                target_arena: 21,
                donor_arena: 22,
                units: 6,
                from_free: false,
                private_quota: false,
            }],
            "single-session kv_rw expansion must not clamp to ro_mapped=1 when unallocated quota \
             headroom covers the full 6-segment demand"
        );
    }
}
