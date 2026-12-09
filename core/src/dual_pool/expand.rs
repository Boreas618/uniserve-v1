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

/// Lookahead low-watermark floor (in segments) for dual-arena proactive expansion.
pub const DUAL_LOW_WATERMARK_MIN_UNITS: u32 = 8;

/// Coarse expansion batch floor (in segments) so each VMM round-trip amortizes across segments.
pub const DUAL_EXPAND_BATCH_MIN_UNITS: u32 = 16;

/// Upper cap (in segments) on proactive lookahead watermark and coarse expansion batch.
pub const DUAL_EXPAND_CAP_UNITS: u32 = 256;

/// Target fraction divisor (`pool_units / 25`, i.e. 4%) for lookahead watermark and expand batch.
pub const DUAL_EXPAND_FRACTION_DIVISOR: u32 = 25;

/// Tiny-pool scale-down divisor (`pool_units / 6`) bounding proactive lookahead watermark.
pub const DUAL_LOW_WATERMARK_TINY_POOL_DIVISOR: u32 = 6;

/// Tiny-pool scale-down divisor (`pool_units / 4`) bounding coarse expansion batch size.
pub const DUAL_EXPAND_BATCH_TINY_POOL_DIVISOR: u32 = 4;

/// Minimum steady-state `kv_rw` headroom cushion (in segments) kept when `free_pool == 0`.
pub const DUAL_STEADY_RW_HEADROOM_MIN_UNITS: u32 = 2;

/// Upper cap (in segments) on steady-state `kv_rw` headroom cushion when `free_pool == 0`, so
/// large pools (`2000+` segments) never trap a percentage of VRAM in `kv_rw`.
pub const DUAL_STEADY_RW_HEADROOM_CAP_UNITS: u32 = 16;

/// Target fraction divisor (`pool_units / 64`) for steady-state `kv_rw` headroom cushion.
pub const DUAL_STEADY_RW_HEADROOM_FRACTION_DIVISOR: u32 = 64;

/// Tiny-pool scale-down divisor (`pool_units / 8`) bounding steady-state `kv_rw` headroom cushion.
pub const DUAL_STEADY_RW_HEADROOM_TINY_POOL_DIVISOR: u32 = 8;

/// Active in-flight expansion emitted by [`DualExpandPolicy`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ExpandFlight {
    pub target: Subregion,
    pub donor: Subregion,
    pub units: u32,
    /// `true` when expansion draws from unmapped `free_pool`, `false` for cross-frontier shift.
    pub from_free: bool,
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
    /// Neither free pool nor donor has units available.
    NoRoom,
    /// Cross-frontier donor's tail was pinned by running requests (`NoPinnedDonorSpin`); waits for
    /// a deterministic [`ExpandInput::DonorFreed`] or pool growth event rather than spinning.
    DonorPinned,
    /// `RwToRo` attempted while `ro` still holds unheld cached blocks or returning evictions
    /// (`NoRwToRoStealWhileRoReclaimable`).
    RoReclaimable,
    /// `RwToRo` attempted when `rw` does not exceed its `rw_high` hysteresis headroom.
    InsufficientRwHeadroom,
    /// Zero expansion units requested.
    ZeroUnits,
}

/// Authoritative per-pair state held by [`DualExpandPolicy`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DualPairState {
    pub rw_arena: u32,
    pub ro_arena: u32,
    /// Total physical segments (`ro + rw + free`) backing this dual-arena pool.
    pub pool_units: u32,
    /// Currently mapped segments in `MutableArena` (`kv_rw`).
    pub rw_mapped: u32,
    /// Currently mapped segments in `ImmutableArena` (`kv_ro`).
    pub ro_mapped: u32,
    /// Authoritative open session count naming `kv_rw`.
    pub rw_sessions: u32,
    /// Authoritative open session count naming `kv_ro`.
    pub ro_sessions: u32,
    pub rw_resizing: bool,
    pub ro_resizing: bool,
    pub rw_bounded: bool,
    pub ro_bounded: bool,
    /// Event-driven pinned-donor bit for `MutableArena` as donor (`RwToRo` returned unchanged).
    pub rw_donor_pinned: bool,
    /// Event-driven pinned-donor bit for `ImmutableArena` as donor (`RoToRw` returned unchanged).
    pub ro_donor_pinned: bool,
    pub in_flight: Option<ExpandFlight>,
}

impl DualPairState {
    pub open spec fn wf(self) -> bool {
        &&& self.rw_arena != self.ro_arena
        &&& (self.rw_mapped as int) + (self.ro_mapped as int) <= (self.pool_units as int)
        &&& match self.in_flight {
            None => true,
            Some(f) => {
                &&& f.units > 0
                &&& f.target != f.donor
                &&& (!f.from_free ==> (self.rw_sessions <= 1 && self.ro_sessions <= 1))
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

/// Proactive lookahead low-watermark (in segments) for a dual-arena pool of `pool_units` segments:
/// `4%` clamped to `8..=256`, scaled down for tiny pools (`<= (pool_units / 6).max(1)`).
pub open spec fn spec_low_watermark_units(pool_units: u32) -> u32 {
    if pool_units == 0 {
        0u32
    } else {
        let frac = pool_units / DUAL_EXPAND_FRACTION_DIVISOR;
        let clamped = if frac < DUAL_LOW_WATERMARK_MIN_UNITS {
            DUAL_LOW_WATERMARK_MIN_UNITS
        } else if frac > DUAL_EXPAND_CAP_UNITS {
            DUAL_EXPAND_CAP_UNITS
        } else {
            frac
        };
        let cap = if pool_units / DUAL_LOW_WATERMARK_TINY_POOL_DIVISOR == 0 {
            1u32
        } else {
            pool_units / DUAL_LOW_WATERMARK_TINY_POOL_DIVISOR
        };
        if clamped < cap { clamped } else { cap }
    }
}

/// Executable counterpart of [`spec_low_watermark_units`].
pub fn low_watermark_units(pool_units: u32) -> (u: u32)
    ensures
        u == spec_low_watermark_units(pool_units),
{
    if pool_units == 0 {
        return 0;
    }
    let frac = pool_units / DUAL_EXPAND_FRACTION_DIVISOR;
    let floored = if frac < DUAL_LOW_WATERMARK_MIN_UNITS {
        DUAL_LOW_WATERMARK_MIN_UNITS
    } else {
        frac
    };
    let clamped = if floored > DUAL_EXPAND_CAP_UNITS {
        DUAL_EXPAND_CAP_UNITS
    } else {
        floored
    };
    let cap = if pool_units / DUAL_LOW_WATERMARK_TINY_POOL_DIVISOR == 0 {
        1
    } else {
        pool_units / DUAL_LOW_WATERMARK_TINY_POOL_DIVISOR
    };
    if clamped < cap { clamped } else { cap }
}

/// Coarse expansion batch size (in segments) for a dual-arena pool of `pool_units` segments:
/// `4%` clamped to `16..=256`, scaled down for tiny pools (`<= (pool_units / 4).max(1)`).
pub open spec fn spec_expand_batch_units(pool_units: u32) -> u32 {
    if pool_units == 0 {
        1u32
    } else {
        let frac = pool_units / DUAL_EXPAND_FRACTION_DIVISOR;
        let clamped = if frac < DUAL_EXPAND_BATCH_MIN_UNITS {
            DUAL_EXPAND_BATCH_MIN_UNITS
        } else if frac > DUAL_EXPAND_CAP_UNITS {
            DUAL_EXPAND_CAP_UNITS
        } else {
            frac
        };
        let cap = if pool_units / DUAL_EXPAND_BATCH_TINY_POOL_DIVISOR == 0 {
            1u32
        } else {
            pool_units / DUAL_EXPAND_BATCH_TINY_POOL_DIVISOR
        };
        if clamped < cap { clamped } else { cap }
    }
}

/// Executable counterpart of [`spec_expand_batch_units`].
pub fn expand_batch_units(pool_units: u32) -> (u: u32)
    ensures
        u == spec_expand_batch_units(pool_units),
        u >= 1,
{
    if pool_units == 0 {
        return 1;
    }
    let frac = pool_units / DUAL_EXPAND_FRACTION_DIVISOR;
    let floored = if frac < DUAL_EXPAND_BATCH_MIN_UNITS {
        DUAL_EXPAND_BATCH_MIN_UNITS
    } else {
        frac
    };
    let clamped = if floored > DUAL_EXPAND_CAP_UNITS {
        DUAL_EXPAND_CAP_UNITS
    } else {
        floored
    };
    let cap = if pool_units / DUAL_EXPAND_BATCH_TINY_POOL_DIVISOR == 0 {
        1
    } else {
        pool_units / DUAL_EXPAND_BATCH_TINY_POOL_DIVISOR
    };
    if clamped < cap { clamped } else { cap }
}

/// Steady-state `kv_rw` headroom cushion (in segments) when `free_pool == 0`:
/// `pool_units / 64` clamped to `2..=16`, scaled down for tiny pools (`<= (pool_units / 8).max(1)`).
///
/// Establishes a compact, non-overlapping hysteresis band between proactive `RoToRw` lookahead
/// (`rw_free < headroom`) and `RwToRo` donor shifts (`rw_mapped >= rw_keep + headroom`, where
/// `rw_keep = rw_held + rw_reserve + headroom`), avoiding both ping-pong and multi-GiB static
/// capacity loss in `kv_rw`.
pub open spec fn spec_steady_rw_headroom_units(pool_units: u32) -> u32 {
    if pool_units == 0 {
        0u32
    } else {
        let frac = pool_units / DUAL_STEADY_RW_HEADROOM_FRACTION_DIVISOR;
        let clamped = if frac < DUAL_STEADY_RW_HEADROOM_MIN_UNITS {
            DUAL_STEADY_RW_HEADROOM_MIN_UNITS
        } else if frac > DUAL_STEADY_RW_HEADROOM_CAP_UNITS {
            DUAL_STEADY_RW_HEADROOM_CAP_UNITS
        } else {
            frac
        };
        let cap = if pool_units / DUAL_STEADY_RW_HEADROOM_TINY_POOL_DIVISOR == 0 {
            1u32
        } else {
            pool_units / DUAL_STEADY_RW_HEADROOM_TINY_POOL_DIVISOR
        };
        if clamped < cap { clamped } else { cap }
    }
}

/// Executable counterpart of [`spec_steady_rw_headroom_units`].
pub fn steady_rw_headroom_units(pool_units: u32) -> (u: u32)
    ensures
        u == spec_steady_rw_headroom_units(pool_units),
{
    if pool_units == 0 {
        return 0;
    }
    let frac = pool_units / DUAL_STEADY_RW_HEADROOM_FRACTION_DIVISOR;
    let floored = if frac < DUAL_STEADY_RW_HEADROOM_MIN_UNITS {
        DUAL_STEADY_RW_HEADROOM_MIN_UNITS
    } else {
        frac
    };
    let clamped = if floored > DUAL_STEADY_RW_HEADROOM_CAP_UNITS {
        DUAL_STEADY_RW_HEADROOM_CAP_UNITS
    } else {
        floored
    };
    let cap = if pool_units / DUAL_STEADY_RW_HEADROOM_TINY_POOL_DIVISOR == 0 {
        1
    } else {
        pool_units / DUAL_STEADY_RW_HEADROOM_TINY_POOL_DIVISOR
    };
    if clamped < cap { clamped } else { cap }
}

/// Input accepted by [`DualExpandPolicy`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ExpandInput {
    /// Register a dual-arena pair `(rw_arena, ro_arena)` with initial mapped & total pool units.
    RegisterPair {
        rw_arena: u32,
        ro_arena: u32,
        rw_mapped: u32,
        ro_mapped: u32,
        pool_units: u32,
    },
    /// Update total physical pool capacity (`Message::PoolCapacity`).
    SetPoolCapacity { rw_arena: u32, pool_units: u32 },
    /// Update authoritative session count naming `arena` (`kv_rw` or `kv_ro`).
    SetSessions { arena: u32, sessions: u32 },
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
    /// Cancel an in-flight expansion (e.g., if engine aborted or timed out a control-plane round-trip).
    CancelInFlight { arena: u32 },
    /// Request an expansion of `target_arena` by at least `missing_units`.
    RequestExpand {
        target_arena: u32,
        missing_units: u32,
        /// Whether `ro` still holds unheld cached blocks or in-flight returning evictions.
        ro_has_reclaimable: bool,
        /// Currently held units in `rw`.
        rw_held_units: u32,
        /// Step reserve headroom (in units) required in `rw`.
        rw_reserve_units: u32,
    },
}

/// Output emitted by [`DualExpandPolicy`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ExpandOutput {
    /// Emit `Output::ExpandArena { target: target_arena, donor: donor_arena, units }`.
    Expand {
        target_arena: u32,
        donor_arena: u32,
        units: u32,
        from_free: bool,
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

    /// Unmapped free pool units remaining for the pair containing `arena`.
    pub fn free_units(&self, arena: u32) -> (u: u32)
        requires
            self.inv(),
    {
        match self.find_pair(arena) {
            Some(i) => self.pairs[i].free_units(),
            None => 0,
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

    fn register_pair(
        &mut self,
        rw_arena: u32,
        ro_arena: u32,
        rw_mapped: u32,
        ro_mapped: u32,
        pool_units: u32,
    )
        requires
            old(self).inv(),
        ensures
            final(self).inv(),
            final(self).spec_draining() == old(self).spec_draining(),
            if rw_arena == ro_arena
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
                &&& final(self).spec_outputs() == old(self).spec_outputs()
            },
    {
        if rw_arena == ro_arena {
            return self.refuse(ExpandRule::InvalidPair);
        }
        if (rw_mapped as u64) + (ro_mapped as u64) > (pool_units as u64) {
            return self.refuse(ExpandRule::InvalidPair);
        }
        if self.find_pair(rw_arena).is_some() || self.find_pair(ro_arena).is_some() {
            return self.refuse(ExpandRule::InvalidPair);
        }
        self.pairs.push(DualPairState {
            rw_arena,
            ro_arena,
            pool_units,
            rw_mapped,
            ro_mapped,
            rw_sessions: 1,
            ro_sessions: 1,
            rw_resizing: false,
            ro_resizing: false,
            rw_bounded: false,
            ro_bounded: false,
            rw_donor_pinned: false,
            ro_donor_pinned: false,
            in_flight: None,
        });
    }

    fn set_pool_capacity(&mut self, rw_arena: u32, pool_units: u32)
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
            },
    {
        let idx = match self.find_pair(rw_arena) {
            Some(i) => i,
            None => return self.refuse(ExpandRule::UnknownPair),
        };
        let mut p = self.pairs[idx];
        let mapped_sum = (p.rw_mapped as u64) + (p.ro_mapped as u64);
        let eff_pool = if (pool_units as u64) < mapped_sum {
            if mapped_sum > (u32::MAX as u64) {
                return self.refuse(ExpandRule::InvalidPair);
            }
            mapped_sum as u32
        } else {
            pool_units
        };
        p.pool_units = eff_pool;
        if eff_pool > p.rw_mapped + p.ro_mapped {
            p.rw_donor_pinned = false;
            p.ro_donor_pinned = false;
        }
        self.pairs.set(idx, p);
    }

    fn set_sessions(&mut self, arena: u32, sessions: u32)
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
                            post_p.rw_sessions == sessions && post_p.ro_sessions == pre_p.ro_sessions
                        } else if pre_p.ro_arena == arena {
                            post_p.ro_sessions == sessions && post_p.rw_sessions == pre_p.rw_sessions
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
            p.rw_sessions = sessions;
        } else {
            p.ro_sessions = sessions;
        }
        // If session count rose above 1, cancel any cross-frontier in-flight record to keep `wf`.
        if sessions > 1 {
            if let Some(f) = p.in_flight {
                if !f.from_free {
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
        let mut p = self.pairs[idx];
        let is_rw = p.rw_arena == arena;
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
        if let Some(f) = p.in_flight {
            let matches_target = match f.target {
                Subregion::Mutable => is_rw,
                Subregion::Immutable => !is_rw,
            };
            if matches_target {
                p.in_flight = None;
                if !f.from_free {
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
        // If `arena` itself grew, it is no longer pinned as a future donor.
        if units > given_units {
            if is_rw {
                p.rw_donor_pinned = false;
            } else {
                p.ro_donor_pinned = false;
            }
        }
        self.pairs.set(idx, p);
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
                            !post_p.rw_donor_pinned && post_p.ro_donor_pinned == pre_p.ro_donor_pinned
                        } else if pre_p.ro_arena == arena {
                            !post_p.ro_donor_pinned && post_p.rw_donor_pinned == pre_p.rw_donor_pinned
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

    fn cancel_in_flight(&mut self, arena: u32)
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
                        if pre_p.rw_arena == arena || pre_p.ro_arena == arena {
                            post_p.in_flight is None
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
        p.in_flight = None;
        self.pairs.set(idx, p);
    }

    fn request_expand(
        &mut self,
        target_arena: u32,
        missing_units: u32,
        ro_has_reclaimable: bool,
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
                ExpandOutput::Expand { target_arena: t, donor_arena: d, units: u, from_free } => {
                    &&& !old(self).spec_draining()
                    &&& t == target_arena
                    &&& t != d
                    &&& u >= 1
                    &&& exists|i: int| 0 <= i < old(self).spec_pairs().len() && {
                        let p = #[trigger] old(self).spec_pairs()[i];
                        &&& (p.rw_arena == t || p.ro_arena == t)
                        &&& p.in_flight is None
                        &&& !p.rw_resizing && !p.ro_resizing
                        &&& !p.rw_bounded && !p.ro_bounded
                        &&& (!from_free ==> (p.rw_sessions <= 1 && p.ro_sessions <= 1))
                        &&& (!from_free && t == p.ro_arena ==> !ro_has_reclaimable)
                        &&& (!from_free && t == p.rw_arena ==> !p.ro_donor_pinned)
                        &&& (!from_free && t == p.ro_arena ==> !p.rw_donor_pinned)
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
        if free == 0 && donor_units == 0 {
            return self.refuse(ExpandRule::NoRoom);
        }
        let from_free = free > 0;
        let mut rw_max_shift: u32 = donor_units;
        if !from_free {
            // ExpandSingleSession: cross-frontier shift strictly forbidden while shared across
            // multiple open sessions.
            if p.rw_sessions > 1 || p.ro_sessions > 1 {
                return self.refuse(ExpandRule::SharedSession);
            }
            // NoPinnedDonorSpin: donor tail is pinned until a concrete DonorFreed / capacity event.
            if donor_pinned {
                return self.refuse(ExpandRule::DonorPinned);
            }
            // NoRwToRoStealWhileRoReclaimable + bounded steady-state hysteresis on RwToRo shifts.
            if !is_rw {
                if ro_has_reclaimable {
                    return self.refuse(ExpandRule::RoReclaimable);
                }
                let headroom = steady_rw_headroom_units(p.pool_units);
                let rw_keep: u64 = (rw_held_units as u64)
                    + (rw_reserve_units as u64)
                    + (headroom as u64);
                let rw_high: u64 = rw_keep + (headroom as u64);
                if (p.rw_mapped as u64) < rw_high {
                    return self.refuse(ExpandRule::InsufficientRwHeadroom);
                }
                // Clamp the shift to `rw_mapped - rw_keep` so `kv_rw` always retains
                // `rw_held + rw_reserve + headroom` (strictly above `RoToRw`'s `headroom`
                // lookahead trigger) and never drops below `MIN_DONOR_SEGS >= 1`.
                let avail: u64 = (p.rw_mapped as u64) - rw_keep;
                rw_max_shift = if avail > (donor_units as u64) {
                    donor_units
                } else {
                    avail as u32
                };
                if rw_max_shift == 0 {
                    return self.refuse(ExpandRule::InsufficientRwHeadroom);
                }
            }
        }

        let batch = expand_batch_units(p.pool_units);
        let units = if from_free {
            let b = if batch < free { batch } else { free };
            let want = if missing_units > b { missing_units } else { b };
            if want < free { want } else { free }
        } else {
            let cap = if is_rw { donor_units } else { rw_max_shift };
            let b = if batch < cap { batch } else { cap };
            let want = if missing_units > b { missing_units } else { b };
            if want < cap { want } else { cap }
        };
        p.in_flight = Some(ExpandFlight {
            target: target_side,
            donor: donor_side,
            units,
            from_free,
        });
        self.pairs.set(idx, p);
        self.outputs.push_back(ExpandOutput::Expand {
            target_arena,
            donor_arena,
            units,
            from_free,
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
            ExpandInput::RequestExpand { target_arena, ro_has_reclaimable, .. } => {
                &&& (pre.spec_draining() ==> post.spec_outputs()
                    == pre.spec_outputs().push(ExpandOutput::Refused {
                        rule: ExpandRule::Draining,
                    }))
                &&& post.spec_outputs().len() == pre.spec_outputs().len() + 1
                &&& match post.spec_outputs().last() {
                    ExpandOutput::Expand { target_arena: t, donor_arena: d, units: u, from_free } => {
                        &&& !pre.spec_draining()
                        &&& t == target_arena
                        &&& t != d
                        &&& u >= 1
                        &&& exists|i: int| 0 <= i < pre.spec_pairs().len() && {
                            let p = #[trigger] pre.spec_pairs()[i];
                            &&& (p.rw_arena == t || p.ro_arena == t)
                            &&& p.in_flight is None
                            &&& !p.rw_resizing && !p.ro_resizing
                            &&& !p.rw_bounded && !p.ro_bounded
                            &&& (!from_free ==> (p.rw_sessions <= 1 && p.ro_sessions <= 1))
                            &&& (!from_free && t == p.ro_arena ==> !ro_has_reclaimable)
                            &&& (!from_free && t == p.rw_arena ==> !p.ro_donor_pinned)
                            &&& (!from_free && t == p.ro_arena ==> !p.rw_donor_pinned)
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
            } => {
                &&& post.spec_draining() == pre.spec_draining()
                &&& if rw_arena == ro_arena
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
                    &&& post.spec_outputs() == pre.spec_outputs()
                }
            }
            ExpandInput::SetPoolCapacity { rw_arena, .. } => {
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
                }
            }
            ExpandInput::SetSessions { arena, sessions } => {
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
                                post_p.rw_sessions == sessions && post_p.ro_sessions == pre_p.ro_sessions
                            } else if pre_p.ro_arena == arena {
                                post_p.ro_sessions == sessions && post_p.rw_sessions == pre_p.rw_sessions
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
                                !post_p.rw_donor_pinned && post_p.ro_donor_pinned == pre_p.ro_donor_pinned
                            } else if pre_p.ro_arena == arena {
                                !post_p.ro_donor_pinned && post_p.rw_donor_pinned == pre_p.rw_donor_pinned
                            } else {
                                post_p == pre_p
                            }
                        }
                }
            }
            ExpandInput::CancelInFlight { arena } => {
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
                            if pre_p.rw_arena == arena || pre_p.ro_arena == arena {
                                post_p.in_flight is None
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
            } => self.register_pair(rw_arena, ro_arena, rw_mapped, ro_mapped, pool_units),
            ExpandInput::SetPoolCapacity { rw_arena, pool_units } => {
                self.set_pool_capacity(rw_arena, pool_units)
            }
            ExpandInput::SetSessions { arena, sessions } => self.set_sessions(arena, sessions),
            ExpandInput::SetDraining { draining } => {
                self.draining = draining;
            }
            ExpandInput::SetResizing { arena, resizing } => self.set_resizing(arena, resizing),
            ExpandInput::SetBounded { arena, bounded } => self.set_bounded(arena, bounded),
            ExpandInput::Resized { arena, units, given_units } => {
                self.resized(arena, units, given_units)
            }
            ExpandInput::DonorFreed { arena } => self.donor_freed(arena),
            ExpandInput::CancelInFlight { arena } => self.cancel_in_flight(arena),
            ExpandInput::RequestExpand {
                target_arena,
                missing_units,
                ro_has_reclaimable,
                rw_held_units,
                rw_reserve_units,
            } => self.request_expand(
                target_arena,
                missing_units,
                ro_has_reclaimable,
                rw_held_units,
                rw_reserve_units,
            ),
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
    fn expand_policy_enforces_single_session_drain_reclaimable_and_event_driven_pin() {
        let mut pol = DualExpandPolicy::new();
        pol.take(ExpandInput::RegisterPair {
            rw_arena: 0,
            ro_arena: 1,
            rw_mapped: 16,
            ro_mapped: 48,
            pool_units: 64,
        });
        assert!(drain(&mut pol).is_empty());

        // 1. ExpandDuringDrain rejected deterministically.
        pol.take(ExpandInput::SetDraining { draining: true });
        pol.take(ExpandInput::RequestExpand {
            target_arena: 0,
            missing_units: 4,
            ro_has_reclaimable: false,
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

        // 2. ExpandWhileShared rejected when sessions > 1 on either kv_ro or kv_rw.
        pol.take(ExpandInput::SetSessions {
            arena: 1,
            sessions: 2,
        });
        pol.take(ExpandInput::RequestExpand {
            target_arena: 0,
            missing_units: 4,
            ro_has_reclaimable: false,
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
            arena: 1,
            sessions: 1,
        });

        // 3. RwToRoStealWhileRoReclaimable rejected when ro_has_reclaimable is true.
        pol.take(ExpandInput::RequestExpand {
            target_arena: 1,
            missing_units: 2,
            ro_has_reclaimable: true,
            rw_held_units: 0,
            rw_reserve_units: 0,
        });
        assert_eq!(
            drain(&mut pol),
            vec![ExpandOutput::Refused {
                rule: ExpandRule::RoReclaimable
            }]
        );

        // 4. Event-driven donor_pinned: unchanged Resized marks donor pinned; next RequestExpand
        // refuses with DonorPinned (zero spin, zero 2s timer); DonorFreed wakes deterministically.
        pol.take(ExpandInput::RequestExpand {
            target_arena: 0,
            missing_units: 4,
            ro_has_reclaimable: false,
            rw_held_units: 16,
            rw_reserve_units: 2,
        });
        assert_eq!(
            drain(&mut pol),
            vec![ExpandOutput::Expand {
                target_arena: 0,
                donor_arena: 1,
                units: 16,
                from_free: false,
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
            ro_has_reclaimable: false,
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
            ro_has_reclaimable: false,
            rw_held_units: 16,
            rw_reserve_units: 2,
        });
        assert_eq!(
            drain(&mut pol),
            vec![ExpandOutput::Expand {
                target_arena: 0,
                donor_arena: 1,
                units: 16,
                from_free: false,
            }]
        );
    }

    #[test]
    fn unknown_arena_handlers_uniformly_refuse_with_unknown_pair() {
        let mut pol = DualExpandPolicy::new();
        let unknown = 99u32;
        let inputs = [
            ExpandInput::SetPoolCapacity {
                rw_arena: unknown,
                pool_units: 64,
            },
            ExpandInput::SetSessions {
                arena: unknown,
                sessions: 2,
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
            ExpandInput::CancelInFlight { arena: unknown },
            ExpandInput::RequestExpand {
                target_arena: unknown,
                missing_units: 4,
                ro_has_reclaimable: false,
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
    fn steady_rw_headroom_and_rw_to_ro_clamp_preserve_keep_floor() {
        assert_eq!(steady_rw_headroom_units(0), 0);
        assert_eq!(steady_rw_headroom_units(4), 1);
        assert_eq!(steady_rw_headroom_units(8), 1);
        assert_eq!(steady_rw_headroom_units(16), 2);
        assert_eq!(steady_rw_headroom_units(64), 2);
        assert_eq!(steady_rw_headroom_units(256), 4);
        assert_eq!(steady_rw_headroom_units(2281), 16);
        assert_eq!(steady_rw_headroom_units(6024), 16);

        // Model the steady-state 2281-segment dual pool (`rw_held = 30`, `rw_reserve = 20`,
        // `headroom = 16`, `rw_keep = 66`, `rw_high = 82`, `batch = 91`): `kv_ro` must expand in
        // coarse 91-unit batches and clamp the final shift to `rw_mapped - rw_keep` so `kv_ro`
        // reaches 2215/2281 (97.1%) without ever dropping `kv_rw` below `rw_keep`.
        let mut pol = DualExpandPolicy::new();
        pol.take(ExpandInput::RegisterPair {
            rw_arena: 0,
            ro_arena: 1,
            rw_mapped: 582,
            ro_mapped: 1699,
            pool_units: 2281,
        });
        let mut rw_mapped = 582u32;
        let mut ro_mapped = 1699u32;
        let mut shifts = Vec::new();
        loop {
            pol.take(ExpandInput::RequestExpand {
                target_arena: 1,
                missing_units: 1,
                ro_has_reclaimable: false,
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
        assert_eq!(shifts, vec![91, 91, 91, 91, 91, 61]);
        assert_eq!(rw_mapped, 66);
        assert_eq!(ro_mapped, 2215);

        // Even a huge `missing_units` request must clamp strictly to `rw_mapped - rw_keep`
        // instead of draining `kv_rw` below `rw_keep`.
        let mut clamped = DualExpandPolicy::new();
        clamped.take(ExpandInput::RegisterPair {
            rw_arena: 0,
            ro_arena: 1,
            rw_mapped: 90,
            ro_mapped: 2191,
            pool_units: 2281,
        });
        clamped.take(ExpandInput::RequestExpand {
            target_arena: 1,
            missing_units: 500,
            ro_has_reclaimable: false,
            rw_held_units: 30,
            rw_reserve_units: 20,
        });
        assert_eq!(
            drain(&mut clamped),
            vec![ExpandOutput::Expand {
                target_arena: 1,
                donor_arena: 0,
                units: 24,
                from_free: false,
            }]
        );
    }
}
