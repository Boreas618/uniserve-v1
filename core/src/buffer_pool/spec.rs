//! Abstract state model and state safety invariants for `KvCore.tla` / `MC_Pool.tla`.
//!
//! Defines [`SpecPoolState`], the inductive state invariant [`spec_inv`], [`spec_init`], and all
//! state safety properties P1, P2, P3, P5, P6, P7, and P8 from
//! `tools/verification/buffer-pool/README.md`, together with zero-escape Verus proofs of:
//! - `spec_init(s) ==> spec_inv(s)` ([`lemma_spec_init_implies_inv`])
//! - `spec_inv(s) ==> P1(s) && P2(s) && P3(s) && P5(s) && P6(s) && P7(s) && P8(s)`
//!   ([`lemma_spec_inv_implies_safety`]).
//!
//! Concrete-to-abstract safety projection theorems for [`super::BufferPool`] live in
//! [`super::bridge`]; step-level equivalence against `KvCore.tla` is checked by TLC trace
//! conformance (`tools/verification/buffer-pool/scripts/driver.rs`).

use vstd::prelude::*;

use crate::key::Key;
use crate::storage::{GroupId, OwnerId};

use super::ClientId;

verus! {

/// Unit identifier in the TLA+ model: `(region_id, unit_index)`.
pub type SpecUnit = (u8, u32);

/// Owner identifier scoped by session: `(client_id, owner_id)`.
pub type SpecOwner = (ClientId, OwnerId);

/// Worker group identifier scoped by session: `(client_id, group_id)`.
pub type SpecGroup = (ClientId, GroupId);

/// Lifecycle state of an owner (`ostate` in `KvCore.tla`).
#[derive(Clone, Copy, PartialEq, Eq)]
pub enum SpecOwnerState {
    New,
    Live,
    Gone,
}

/// Trial status of an engine epoch (`trial` in `KvCore.tla`).
#[derive(Clone, Copy, PartialEq, Eq)]
pub enum SpecTrial {
    No,
    Yes,
    Rolled,
}

/// Entry in an owner's block table (`table[o][p]` in `KvCore.tla`).
#[derive(Clone, Copy, PartialEq, Eq)]
pub enum SpecTableEntry {
    Empty,
    Private(SpecUnit),
    Shared(SpecUnit),
}

/// Exclusive role witness for each unit (`alloc` + holder classification in `KvInductive.tla`).
#[derive(Clone, Copy, PartialEq, Eq)]
pub enum SpecRole {
    Outside,
    Free,
    Slot(SpecOwner),
    Private(SpecOwner, u8, u32),
    CopyTarget(nat),
    TaskTarget(nat),
    Shared(Key),
    Retired,
}

/// Kind of worker copy in flight (`KvCore.tla` `copies`).
#[derive(Clone, Copy, PartialEq, Eq)]
pub enum SpecCopyKind {
    Clone,
    Load,
    Store,
    Save,
    Restore,
}

/// One in-flight copy (`copies` element in `KvCore.tla`).
pub struct SpecCopy {
    pub id: nat,
    pub kind: SpecCopyKind,
    pub epoch: u64,
    pub owner: Option<SpecOwner>,
    pub pos: Option<(u8, u32)>,
    pub key: Option<Key>,
    pub group: SpecGroup,
    pub read: SpecUnit,
    pub write: SpecUnit,
    pub fill: bool,
    pub parts: Set<u8>,
}

/// Kind of deferred work waiting for stamps (`KvCore.tla` `deferred`).
#[derive(Clone, Copy, PartialEq, Eq)]
pub enum SpecDeferredKind {
    Release,
    Commit,
    Finish,
    Lend,
    Replicate,
}

/// One deferred work item (`deferred` element in `KvCore.tla`).
pub struct SpecDeferred {
    pub id: nat,
    pub kind: SpecDeferredKind,
    pub units: Set<SpecUnit>,
    pub after: Map<SpecGroup, u64>,
    pub owner: Option<SpecOwner>,
    pub pos: Option<(u8, u32)>,
    pub key: Option<Key>,
    pub copy_id: nat,
    pub ok: bool,
    pub group: Option<SpecGroup>,
    pub to: Option<SpecGroup>,
}

/// Kind of background task / handoff record (`KvCore.tla` `tasks`).
#[derive(Clone, Copy, PartialEq, Eq)]
pub enum SpecTaskKind {
    Import,
    Lend,
    Borrow,
    Prefetch,
    Put,
    Replicate,
}

/// One task, lend, or borrow (`tasks` element in `KvCore.tla`).
pub struct SpecTask {
    pub id: nat,
    pub kind: SpecTaskKind,
    pub key: Option<Key>,
    pub host: Option<SpecUnit>,
    pub expired: bool,
    pub owner: Option<SpecOwner>,
    pub pos: Option<(u8, u32)>,
    pub to: Option<SpecGroup>,
    pub units: Set<SpecUnit>,
    pub writes: Set<SpecUnit>,
    pub deadline: u64,
}

/// Complete 1-to-1 TLA+ abstract state of `KvCore.tla` / `MC_Pool.tla`.
pub struct SpecPoolState {
    /// Units belonging to their region (`member` in `KvCore.tla`).
    pub member: Set<SpecUnit>,
    /// Free units (`free` in `KvCore.tla`).
    pub free: Set<SpecUnit>,
    /// Units currently held by at least one live holder (`Held(u)`).
    pub held: Set<SpecUnit>,
    /// Exclusive role witness per unit (captures `alloc` + `sharedKey` + private isolation).
    pub role: Map<SpecUnit, SpecRole>,
    /// Owner lifecycle (`ostate`).
    pub ostate: Map<SpecOwner, SpecOwnerState>,
    /// Group each live owner is attached to (`ogroup`).
    pub ogroup: Map<SpecOwner, SpecGroup>,
    /// Slot row held by each live owner (`oslot`).
    pub oslot: Map<SpecOwner, SpecUnit>,
    /// Owner block tables (`table[o][class][pos]`).
    pub table: Map<(SpecOwner, u8, u32), SpecTableEntry>,
    /// Device cache (`cache[key, region] -> unit`).
    pub cache: Map<(Key, u8), SpecUnit>,
    /// Session-scoped cross-layout import deduplication (`unit -> owning destination session`).
    pub imported: Map<SpecUnit, ClientId>,
    /// Host cache (`hcache[key] -> unit`).
    pub hcache: Map<Key, SpecUnit>,
    /// Valid memories / host parts per unit (`valid[u]`).
    pub valid: Map<SpecUnit, Set<u8>>,
    /// Trial epoch visibility for device copies (`vis[k].d`).
    pub vis_d: Map<(Key, u8), Option<u64>>,
    /// Trial epoch visibility for host copies (`vis[k].h`).
    pub vis_h: Map<Key, Option<u64>>,
    /// Trial state per epoch (`trial[e]`).
    pub trial: Map<u64, SpecTrial>,
    /// Completed batch sequence per group (`completed` / `launched` in `MC_Pool.tla`).
    pub completed: Map<SpecGroup, u64>,
    /// Deferred work waiting for stamps (`deferred`).
    pub deferred: Set<SpecDeferred>,
    /// Copies in flight (`copies`).
    pub copies: Set<SpecCopy>,
    /// Counter of copies issued (`ncopy`).
    pub ncopy: nat,
    /// Tasks, lends, and borrows (`tasks`).
    pub tasks: Set<SpecTask>,
    /// Counter of tasks/deferred ids.
    pub next_id: nat,
    /// Keys acknowledged by remote store (`remote`).
    pub remote: Set<Key>,
    /// Epochs whose engine exited (`lost`).
    pub lost: Set<u64>,
    /// Group -> epoch mapping (`GroupEpoch`).
    pub group_epoch: Map<SpecGroup, u64>,
    /// Group -> device memory bit (`GroupMemory`).
    pub group_memory: Map<SpecGroup, u8>,
    /// Region -> the one memory bit its units lie in, for the regions whose units exist once
    /// (`Region::memory`). A run of any other region lies in the memory of the group that holds
    /// it ([`spec_lies_in`]).
    pub region_memory: Map<u8, u8>,
    /// Unit -> the region the block it names lies in. A block lies in the region of the unit that
    /// names it, except a paged block: its pages lie in its arena and are not units, so it is
    /// named by a unit of a run a crossing gave it, and lies in its arena. A block's device-cache
    /// pair and the memory a pin of it must be valid in are by this region.
    pub unit_region: Map<SpecUnit, u8>,
    /// Group -> host parts (`GroupParts`).
    pub group_parts: Map<SpecGroup, Set<u8>>,
    /// Owner -> epoch mapping (`OwnerEpoch`).
    pub owner_epoch: Map<SpecOwner, u64>,
    /// Capacity words per region: total capacity, free, evictable, retiring (`P6`, `P7`).
    pub region_cap: Map<u8, nat>,
    pub cap_free: Map<u8, nat>,
    pub cap_evictable: Map<u8, nat>,
    pub cap_retiring: Map<u8, nat>,
    /// Monotonic clock (`now`).
    pub now: u64,
}

/// Whether all stamps in `after` are reached by `completed` (`Reached(after)` in `KvCore.tla`).
pub open spec fn spec_reached(completed: Map<SpecGroup, u64>, after: Map<SpecGroup, u64>) -> bool {
    forall|g: SpecGroup|
        after.dom().contains(g) ==> completed.dom().contains(g) && after[g] <= completed[g]
}

/// Visibility of a copy made by `epoch` (`MadeBy(e)` in `KvCore.tla`).
pub open spec fn spec_made_by(trial: Map<u64, SpecTrial>, epoch: u64) -> Option<u64> {
    if trial.dom().contains(epoch) && trial[epoch] == SpecTrial::Yes {
        Some(epoch)
    } else {
        None
    }
}

/// Whether a copy with visibility `vis` is visible to `epoch` (R8).
pub open spec fn spec_visible(vis: Option<u64>, epoch: u64) -> bool {
    match vis {
        None => true,
        Some(e) => e == epoch,
    }
}

/// Region units belonging to `r`.
pub open spec fn spec_region_units(s: Set<SpecUnit>, r: u8) -> Set<SpecUnit> {
    s.filter(|u: SpecUnit| u.0 == r)
}

/// The memory in which a run in `region` lies for a group whose memory is `own`
/// (`BufferPool::lies_in`): the region's own memory when its units exist once, the group's
/// memory otherwise. A block's content is valid and read where its run lies.
pub open spec fn spec_lies_in(s: SpecPoolState, region: u8, own: u8) -> u8 {
    if s.region_memory.dom().contains(region) {
        s.region_memory[region]
    } else {
        own
    }
}

/// Whether a unit is cached (device or host).
pub open spec fn spec_is_cached(s: SpecPoolState, u: SpecUnit) -> bool {
    (exists|k: Key, r: u8| #[trigger] s.cache.dom().contains((k, r)) && s.cache[(k, r)] == u)
    || (exists|k: Key| #[trigger] s.hcache.dom().contains(k) && s.hcache[k] == u)
}

/// Whether a unit is pinned by some owner table entry.
pub open spec fn spec_is_pinned(s: SpecPoolState, u: SpecUnit) -> bool {
    exists|o: SpecOwner, c: u8, p: u32|
        #[trigger] s.table.dom().contains((o, c, p)) && s.table[(o, c, p)] == SpecTableEntry::Shared(u)
}

/// Whether a unit is held by a private table entry or slot.
pub open spec fn spec_is_private_table(s: SpecPoolState, u: SpecUnit) -> bool {
    (exists|o: SpecOwner| #[trigger] s.oslot.dom().contains(o) && s.oslot[o] == u)
    || (exists|o: SpecOwner, c: u8, p: u32|
        #[trigger] s.table.dom().contains((o, c, p)) && s.table[(o, c, p)] == SpecTableEntry::Private(u))
}

/// Whether a unit is a non-fill copy target.
pub open spec fn spec_is_copy_target(s: SpecPoolState, u: SpecUnit) -> bool {
    exists|c: SpecCopy| #[trigger] s.copies.contains(c) && !c.fill && c.write == u
}

/// Whether a unit is evictable (cached, not pinned, not held by copy/deferred/task).
pub open spec fn spec_is_evictable(s: SpecPoolState, u: SpecUnit) -> bool {
    &&& spec_is_cached(s, u)
    &&& !spec_is_pinned(s, u)
    &&& forall|d: SpecDeferred| #[trigger] s.deferred.contains(d) ==> !d.units.contains(u)
    &&& forall|c: SpecCopy| #[trigger] s.copies.contains(c) ==> c.read != u && c.write != u
    &&& forall|t: SpecTask| #[trigger] s.tasks.contains(t) ==> !t.units.contains(u) && t.host != Some(u)
}

/// Whether a unit is retired (held, neither cached nor privately owned).
pub open spec fn spec_is_retired(s: SpecPoolState, u: SpecUnit) -> bool {
    &&& s.held.contains(u)
    &&& s.role.dom().contains(u)
    &&& s.role[u] == SpecRole::Retired
}

/// Whether unit `u` still has any holder in `s`.
pub open spec fn spec_is_held_by_any(s: SpecPoolState, u: SpecUnit) -> bool {
    ||| spec_is_cached(s, u)
    ||| spec_is_pinned(s, u)
    ||| spec_is_private_table(s, u)
    ||| (exists|d: SpecDeferred| #[trigger] s.deferred.contains(d) && d.units.contains(u))
    ||| (exists|c: SpecCopy| #[trigger] s.copies.contains(c) && (c.read == u || c.write == u))
    ||| (exists|t: SpecTask| #[trigger] s.tasks.contains(t) && (t.units.contains(u) || t.host == Some(u)))
}

/// Evictable units in region `r`.
pub open spec fn spec_evictable_in(s: SpecPoolState, r: u8) -> Set<SpecUnit> {
    s.member.filter(|u: SpecUnit| u.0 == r && spec_is_evictable(s, u))
}

/// Retired units in region `r`.
pub open spec fn spec_retired_in(s: SpecPoolState, r: u8) -> Set<SpecUnit> {
    s.member.filter(|u: SpecUnit| u.0 == r && spec_is_retired(s, u))
}

/// Free units in region `r`.
pub open spec fn spec_free_in(s: SpecPoolState, r: u8) -> Set<SpecUnit> {
    s.free.filter(|u: SpecUnit| u.0 == r)
}

/// Held units in region `r`.
pub open spec fn spec_held_in(s: SpecPoolState, r: u8) -> Set<SpecUnit> {
    s.held.filter(|u: SpecUnit| u.0 == r)
}

/// Recomputes exact capacity word maps for `post` from its sets (matching `settle_counts`).
pub open spec fn spec_capacities_match(s: SpecPoolState) -> bool {
    forall|r: u8|
        #[trigger] s.region_cap.dom().contains(r) ==> {
            &&& s.cap_free.dom().contains(r)
            &&& s.cap_evictable.dom().contains(r)
            &&& s.cap_retiring.dom().contains(r)
            &&& s.cap_free[r] == spec_free_in(s, r).len()
            &&& s.cap_evictable[r] == spec_evictable_in(s, r).len()
            &&& s.cap_retiring[r] == spec_retired_in(s, r).len()
        }
}

// ============================================================================
// Safety Properties (P1, P2, P3, P5, P6, P7, P8 from README.md)
// ============================================================================

/// P1 (Isolation): A private block has at most one holder (and is neither pinned nor cached);
/// free units are unheld.
pub open spec fn spec_p1_isolation(s: SpecPoolState) -> bool {
    &&& s.free.disjoint(s.held)
    &&& forall|u: SpecUnit| #[trigger] s.free.contains(u) ==> {
        &&& !spec_is_private_table(s, u)
        &&& !spec_is_pinned(s, u)
        &&& !spec_is_cached(s, u)
        &&& !spec_is_copy_target(s, u)
    }
    &&& forall|o1: SpecOwner, c1: u8, p1: u32, o2: SpecOwner, c2: u8, p2: u32|
        #![trigger s.table[(o1, c1, p1)], s.table[(o2, c2, p2)]]
        s.table.dom().contains((o1, c1, p1)) && s.table.dom().contains((o2, c2, p2))
            ==> match (s.table[(o1, c1, p1)], s.table[(o2, c2, p2)]) {
                (SpecTableEntry::Private(u1), SpecTableEntry::Private(u2)) =>
                    u1 == u2 ==> (o1 == o2 && c1 == c2 && p1 == p2),
                (SpecTableEntry::Private(u1), SpecTableEntry::Shared(u2)) => u1 != u2,
                _ => true,
            }
    &&& forall|o1: SpecOwner, o2: SpecOwner|
        #![trigger s.oslot[o1], s.oslot[o2]]
        s.oslot.dom().contains(o1) && s.oslot.dom().contains(o2) && s.oslot[o1] == s.oslot[o2]
            ==> o1 == o2
    &&& forall|u: SpecUnit|
        (spec_is_private_table(s, u) || spec_is_copy_target(s, u))
            ==> !spec_is_cached(s, u) && !spec_is_pinned(s, u)
    &&& forall|c1: SpecCopy, c2: SpecCopy|
        #![trigger s.copies.contains(c1), s.copies.contains(c2)]
        s.copies.contains(c1) && s.copies.contains(c2) && !c1.fill && !c2.fill && c1.write == c2.write
            ==> c1.id == c2.id
}

/// P2 (Integrity): A committed/cached block is valid & immutable (never private, unique key,
/// pins always point to cached blocks valid in the memory the pinned block lies in); deferred
/// work holds its units until due.
pub open spec fn spec_p2_integrity(s: SpecPoolState) -> bool {
    &&& forall|k1: Key, r1: u8, k2: Key, r2: u8|
        #![trigger s.cache[(k1, r1)], s.cache[(k2, r2)]]
        s.cache.dom().contains((k1, r1)) && s.cache.dom().contains((k2, r2))
            && s.cache[(k1, r1)] == s.cache[(k2, r2)]
            ==> k1 == k2 && r1 == r2
    &&& forall|k1: Key, k2: Key|
        #![trigger s.hcache[k1], s.hcache[k2]]
        s.hcache.dom().contains(k1) && s.hcache.dom().contains(k2)
            && s.hcache[k1] == s.hcache[k2]
            ==> k1 == k2
    &&& forall|k: Key, r: u8|
        #[trigger] s.cache.dom().contains((k, r)) ==> {
            let u = s.cache[(k, r)];
            &&& s.unit_region.dom().contains(u) && s.unit_region[u] == r
            &&& s.held.contains(u)
            &&& !s.free.contains(u)
            &&& !spec_is_private_table(s, u)
            &&& !spec_is_copy_target(s, u)
            &&& s.valid.dom().contains(u) && !s.valid[u].is_empty()
        }
    &&& forall|k: Key|
        #[trigger] s.hcache.dom().contains(k) ==> {
            let u = s.hcache[k];
            &&& s.held.contains(u)
            &&& !s.free.contains(u)
            &&& !spec_is_private_table(s, u)
            &&& !spec_is_copy_target(s, u)
            &&& s.valid.dom().contains(u)
        }
    &&& forall|o: SpecOwner, c: u8, p: u32|
        #[trigger] s.table.dom().contains((o, c, p)) ==> match s.table[(o, c, p)] {
            SpecTableEntry::Shared(u) => {
                &&& spec_is_cached(s, u)
                &&& s.ogroup.dom().contains(o)
                &&& s.group_memory.dom().contains(s.ogroup[o])
                // The pinned block lies in `unit_region[u]`: a block of a region that lies in one
                // memory is valid there, whichever group pins it.
                &&& s.valid.dom().contains(u)
                &&& s.valid[u].contains(spec_lies_in(s, s.unit_region[u], s.group_memory[s.ogroup[o]]))
            }
            _ => true,
        }
    &&& forall|d: SpecDeferred|
        #[trigger] s.deferred.contains(d) ==> {
            forall|u: SpecUnit| #[trigger] d.units.contains(u) ==> s.held.contains(u) && !s.free.contains(u)
        }
}

/// P3 (Conservation): Every unit in a region is in exactly one place — free or held by a live block;
/// units outside a region are neither free nor held.
pub open spec fn spec_p3_conservation(s: SpecPoolState) -> bool {
    &&& s.free.subset_of(s.member)
    &&& s.held.subset_of(s.member)
    &&& s.free.disjoint(s.held)
    &&& s.free.union(s.held) =~= s.member
}

/// P5 (Trial visibility): A trial epoch's keys are visible only to that epoch until commit;
/// an epoch on trial fills no memory of a block another epoch may use.
pub open spec fn spec_p5_trial_visibility(s: SpecPoolState) -> bool {
    &&& forall|k: Key, r: u8|
        #[trigger] s.cache.dom().contains((k, r))
            && s.vis_d.dom().contains((k, r))
            && s.vis_d[(k, r)].is_some()
            ==> {
                let u = s.cache[(k, r)];
                let maker = s.vis_d[(k, r)].unwrap();
                &&& forall|o: SpecOwner, cls: u8, pos: u32|
                    #[trigger] s.table.dom().contains((o, cls, pos))
                        && s.table[(o, cls, pos)] == SpecTableEntry::Shared(u)
                        ==> s.owner_epoch.dom().contains(o) && s.owner_epoch[o] == maker
                &&& forall|cp: SpecCopy|
                    #[trigger] s.copies.contains(cp) && cp.read == u ==> cp.epoch == maker
            }
    &&& forall|k: Key|
        #[trigger] s.hcache.dom().contains(k)
            && s.vis_h.dom().contains(k)
            && s.vis_h[k].is_some()
            ==> {
                let u = s.hcache[k];
                let maker = s.vis_h[k].unwrap();
                &&& forall|cp: SpecCopy|
                    #[trigger] s.copies.contains(cp) && cp.read == u ==> cp.epoch == maker
                &&& forall|t: SpecTask|
                    #[trigger] s.tasks.contains(t) && t.kind == SpecTaskKind::Put ==> t.host != Some(u)
            }
    &&& forall|cp: SpecCopy|
        #[trigger] s.copies.contains(cp) && cp.fill && cp.kind == SpecCopyKind::Load && cp.key.is_some()
            ==> s.vis_d.dom().contains((cp.key.unwrap(), cp.write.0))
                && s.vis_d[(cp.key.unwrap(), cp.write.0)] == spec_made_by(s.trial, cp.epoch)
    &&& forall|cp: SpecCopy|
        #[trigger] s.copies.contains(cp) && cp.fill && cp.kind == SpecCopyKind::Store && cp.key.is_some()
            ==> s.vis_h.dom().contains(cp.key.unwrap())
                && s.vis_h[cp.key.unwrap()] == spec_made_by(s.trial, cp.epoch)
}

/// P6 (Exactness): Capacity word counts match actual free, evictable, and retiring units.
pub open spec fn spec_p6_exactness(s: SpecPoolState) -> bool {
    spec_capacities_match(s)
}

/// P7 (Capacity identity): Per region, `free + held == region capacity`.
pub open spec fn spec_p7_capacity_identity(s: SpecPoolState) -> bool {
    forall|r: u8|
        #[trigger] s.region_cap.dom().contains(r) ==> {
            &&& spec_free_in(s, r).len() + spec_held_in(s, r).len() == s.region_cap[r]
            &&& spec_region_units(s.member, r).len() == s.region_cap[r]
        }
}

/// P8 (Copy validity / Location): Every copy/crossing/import reads a block valid in the
/// source memory (or host parts) and writes an isolated private target (or unvalid fill memory).
pub open spec fn spec_p8_copy_validity(s: SpecPoolState) -> bool {
    &&& forall|cp: SpecCopy| #[trigger] s.copies.contains(cp) ==> {
        &&& s.held.contains(cp.read) && !s.free.contains(cp.read)
        &&& s.held.contains(cp.write) && !s.free.contains(cp.write)
        &&& s.group_memory.dom().contains(cp.group)
        &&& s.group_parts.dom().contains(cp.group)
        &&& match cp.kind {
            SpecCopyKind::Clone | SpecCopyKind::Store => {
                &&& s.valid.dom().contains(cp.read)
                &&& s.valid[cp.read].contains(s.group_memory[cp.group])
            }
            SpecCopyKind::Load | SpecCopyKind::Restore => {
                &&& s.valid.dom().contains(cp.read)
                &&& s.group_parts[cp.group].subset_of(s.valid[cp.read])
            }
            SpecCopyKind::Save => true,
        }
        &&& if cp.fill {
            match cp.kind {
                SpecCopyKind::Load =>
                    s.valid.dom().contains(cp.write)
                        && !s.valid[cp.write].contains(s.group_memory[cp.group]),
                SpecCopyKind::Store =>
                    s.valid.dom().contains(cp.write)
                        && cp.parts.disjoint(s.valid[cp.write]),
                _ => true,
            }
        } else {
            s.role.dom().contains(cp.write) && s.role[cp.write] == SpecRole::CopyTarget(cp.id)
        }
    }
    &&& forall|t: SpecTask| #[trigger] s.tasks.contains(t) ==> {
        &&& forall|u: SpecUnit| #[trigger] t.units.contains(u) ==> s.held.contains(u) && !s.free.contains(u)
        &&& match t.kind {
            SpecTaskKind::Import => forall|u: SpecUnit| #[trigger] t.writes.contains(u) ==> {
                &&& t.units.contains(u)
                &&& s.role.dom().contains(u)
                &&& s.role[u] == SpecRole::TaskTarget(t.id)
            },
            SpecTaskKind::Prefetch => match t.host {
                Some(h) => s.held.contains(h) && !s.free.contains(h)
                    && s.role.dom().contains(h) && s.role[h] == SpecRole::TaskTarget(t.id),
                None => false,
            },
            SpecTaskKind::Put => match t.host {
                Some(h) => s.held.contains(h) && !s.free.contains(h),
                None => false,
            },
            SpecTaskKind::Replicate => {
                &&& t.owner.is_some()
                &&& t.to.is_some()
                &&& s.ogroup.dom().contains(t.owner.unwrap())
                &&& s.group_memory.dom().contains(s.ogroup[t.owner.unwrap()])
                &&& s.group_memory.dom().contains(t.to.unwrap())
                &&& forall|u: SpecUnit| #[trigger] t.writes.contains(u) ==> {
                    &&& t.units.contains(u)
                    &&& s.valid.dom().contains(u)
                    &&& s.valid[u].contains(s.group_memory[s.ogroup[t.owner.unwrap()]])
                    &&& !s.valid[u].contains(s.group_memory[t.to.unwrap()])
                }
            },
            _ => true,
        }
    }
}

/// Complete inductive invariant (`IndInv` of `KvInductive.tla`).
pub open spec fn spec_inv(s: SpecPoolState) -> bool {
    // Conservation & membership (P3)
    &&& s.free.subset_of(s.member)
    &&& s.held.subset_of(s.member)
    &&& s.free.disjoint(s.held)
    &&& s.free.union(s.held) =~= s.member
    // Exclusive role assignment per unit (yields P1 & P2 directly!)
    &&& forall|u: SpecUnit| #[trigger] s.free.contains(u) ==>
        s.role.dom().contains(u) && s.role[u] == SpecRole::Free
    &&& forall|u: SpecUnit| #[trigger] s.held.contains(u) ==>
        s.role.dom().contains(u) && s.role[u] != SpecRole::Free && s.role[u] != SpecRole::Outside
    &&& forall|u: SpecUnit| !s.member.contains(u) ==>
        !s.role.dom().contains(u) || s.role[u] == SpecRole::Outside
    // Freshness and uniqueness of copy/task/deferred ids
    &&& forall|cp: SpecCopy| #[trigger] s.copies.contains(cp) ==> cp.id < s.ncopy
    &&& forall|c1: SpecCopy, c2: SpecCopy|
        #[trigger] s.copies.contains(c1) && #[trigger] s.copies.contains(c2) && c1.id == c2.id ==> c1 == c2
    &&& forall|t: SpecTask| #[trigger] s.tasks.contains(t) ==> t.id < s.next_id
    &&& forall|t1: SpecTask, t2: SpecTask|
        #[trigger] s.tasks.contains(t1) && #[trigger] s.tasks.contains(t2) && t1.id == t2.id ==> t1 == t2
    &&& forall|d: SpecDeferred| #[trigger] s.deferred.contains(d) ==> d.id < s.next_id
    // Unattached owners have no group mapping yet
    &&& forall|o: SpecOwner| #[trigger] s.ogroup.dom().contains(o) ==>
        s.ostate.dom().contains(o) && s.ostate[o] != SpecOwnerState::New
    // Slots match role
    &&& forall|o: SpecOwner| #[trigger] s.oslot.dom().contains(o) ==> {
        let u = s.oslot[o];
        &&& s.ostate.dom().contains(o) && s.ostate[o] == SpecOwnerState::Live
        &&& s.held.contains(u)
        &&& s.role.dom().contains(u) && s.role[u] == SpecRole::Slot(o)
    }
    // Table entries match role and validity
    &&& forall|o: SpecOwner, c: u8, p: u32| #[trigger] s.table.dom().contains((o, c, p)) ==> {
        match s.table[(o, c, p)] {
            SpecTableEntry::Empty => true,
            SpecTableEntry::Private(u) => {
                &&& s.ostate.dom().contains(o) && s.ostate[o] == SpecOwnerState::Live
                &&& s.held.contains(u)
                &&& s.role.dom().contains(u) && s.role[u] == SpecRole::Private(o, c, p)
            }
            SpecTableEntry::Shared(u) => {
                &&& s.ostate.dom().contains(o) && s.ostate[o] == SpecOwnerState::Live
                &&& s.held.contains(u)
                &&& s.ogroup.dom().contains(o)
                &&& s.group_memory.dom().contains(s.ogroup[o])
                &&& s.valid.dom().contains(u)
                &&& s.valid[u].contains(spec_lies_in(s, s.unit_region[u], s.group_memory[s.ogroup[o]]))
                &&& exists|k: Key, r: u8|
                    #[trigger] s.cache.dom().contains((k, r)) && s.cache[(k, r)] == u
                    && s.role.dom().contains(u) && s.role[u] == SpecRole::Shared(k)
            }
        }
    }
    // Cache entries match role, region, and validity
    &&& forall|k: Key, r: u8| #[trigger] s.cache.dom().contains((k, r)) ==> {
        let u = s.cache[(k, r)];
        &&& s.unit_region.dom().contains(u) && s.unit_region[u] == r
        &&& s.held.contains(u)
        &&& s.role.dom().contains(u) && s.role[u] == SpecRole::Shared(k)
        &&& s.valid.dom().contains(u) && !s.valid[u].is_empty()
    }
    &&& forall|k: Key| #[trigger] s.hcache.dom().contains(k) ==> {
        let u = s.hcache[k];
        &&& s.held.contains(u)
        &&& s.role.dom().contains(u) && s.role[u] == SpecRole::Shared(k)
        &&& s.valid.dom().contains(u)
        &&& forall|kk: Key, rr: u8| #[trigger] s.cache.dom().contains((kk, rr)) ==> s.cache[(kk, rr)] != u
    }
    // Task host handles are always held, and task write units are a subset of held task units
    &&& forall|t: SpecTask| #[trigger] s.tasks.contains(t) && t.host.is_some() ==> s.held.contains(t.host.unwrap())
    &&& forall|t: SpecTask| #[trigger] s.tasks.contains(t) ==> t.writes.subset_of(t.units)
    // Deferred work holds units
    &&& forall|d: SpecDeferred| #[trigger] s.deferred.contains(d) ==> {
        forall|u: SpecUnit| #[trigger] d.units.contains(u) ==> s.held.contains(u)
    }
    // Trial visibility (P5)
    &&& spec_p5_trial_visibility(s)
    // Capacity words exactness (P6) and identity (P7)
    &&& spec_p6_exactness(s)
    &&& spec_p7_capacity_identity(s)
    // Copy & task location/isolation (P8)
    &&& spec_p8_copy_validity(s)
}

/// Initial state (`Init` of `KvCore.tla`): all initial region units are free, nothing held/cached.
/// Group and region memories are constants of the configuration.
pub open spec fn spec_init(s: SpecPoolState) -> bool {
    &&& s.free =~= s.member
    &&& s.held =~= Set::empty()
    &&& forall|u: SpecUnit| #[trigger] s.member.contains(u) ==>
        s.role.dom().contains(u) && s.role[u] == SpecRole::Free
    &&& forall|u: SpecUnit| !s.member.contains(u) ==>
        !s.role.dom().contains(u) || s.role[u] == SpecRole::Outside
    &&& s.ogroup.dom() =~= Set::empty()
    &&& s.oslot.dom() =~= Set::empty()
    &&& s.table.dom() =~= Set::empty()
    &&& s.cache.dom() =~= Set::empty()
    &&& s.hcache.dom() =~= Set::empty()
    &&& s.deferred =~= Set::empty()
    &&& s.copies =~= Set::empty()
    &&& s.ncopy == 0
    &&& s.tasks =~= Set::empty()
    &&& s.next_id == 0
    &&& s.remote =~= Set::empty()
    &&& s.lost =~= Set::empty()
    &&& forall|r: u8| #[trigger] s.region_cap.dom().contains(r) ==> {
        &&& s.region_cap[r] == spec_region_units(s.member, r).len()
        &&& s.cap_free.dom().contains(r) && s.cap_free[r] == s.region_cap[r]
        &&& s.cap_evictable.dom().contains(r) && s.cap_evictable[r] == 0
        &&& s.cap_retiring.dom().contains(r) && s.cap_retiring[r] == 0
    }
}

// ============================================================================
// Proofs: Init => Inv and Inv => Safety (P1..P8)
// ============================================================================

/// Theorem 1: `spec_init(s) ==> spec_inv(s)`.
pub proof fn lemma_spec_init_implies_inv(s: SpecPoolState)
    requires
        spec_init(s),
    ensures
        spec_inv(s),
{
    assert forall|r: u8| #[trigger] s.region_cap.dom().contains(r) implies {
        &&& s.cap_free[r] == spec_free_in(s, r).len()
        &&& s.cap_evictable[r] == spec_evictable_in(s, r).len()
        &&& s.cap_retiring[r] == spec_retired_in(s, r).len()
        &&& spec_free_in(s, r).len() + spec_held_in(s, r).len() == s.region_cap[r]
    } by {
        assert(spec_free_in(s, r) =~= spec_region_units(s.member, r));
        assert(spec_held_in(s, r) =~= Set::empty());
        assert(spec_evictable_in(s, r) =~= Set::empty());
        assert(spec_retired_in(s, r) =~= Set::empty());
    };
}

/// Theorem 2: `spec_inv(s) ==> P1 /\ P2 /\ P3 /\ P5 /\ P6 /\ P7 /\ P8`.
pub proof fn lemma_spec_inv_implies_safety(s: SpecPoolState)
    requires
        spec_inv(s),
    ensures
        spec_p1_isolation(s),
        spec_p2_integrity(s),
        spec_p3_conservation(s),
        spec_p5_trial_visibility(s),
        spec_p6_exactness(s),
        spec_p7_capacity_identity(s),
        spec_p8_copy_validity(s),
{
    assert(spec_p1_isolation(s)) by {
        assert forall|u: SpecUnit| #[trigger] s.free.contains(u) implies {
            &&& !spec_is_private_table(s, u)
            &&& !spec_is_pinned(s, u)
            &&& !spec_is_cached(s, u)
            &&& !spec_is_copy_target(s, u)
        } by {
            assert(s.role[u] == SpecRole::Free);
            assert(!s.held.contains(u));
        };
        assert forall|u: SpecUnit|
            (spec_is_private_table(s, u) || spec_is_copy_target(s, u))
                implies !spec_is_cached(s, u) && !spec_is_pinned(s, u)
        by {
            if spec_is_cached(s, u) {
                assert(exists|k: Key| s.role[u] == SpecRole::Shared(k));
            }
            if spec_is_pinned(s, u) {
                let (o, c, p) = choose|o: SpecOwner, c: u8, p: u32|
                    s.table.dom().contains((o, c, p)) && s.table[(o, c, p)] == SpecTableEntry::Shared(u);
                assert(exists|k: Key| s.role[u] == SpecRole::Shared(k));
            }
        };
    };

    assert(spec_p2_integrity(s)) by {
        assert forall|k: Key, r: u8| #[trigger] s.cache.dom().contains((k, r)) implies {
            let u = s.cache[(k, r)];
            &&& s.unit_region.dom().contains(u) && s.unit_region[u] == r
            &&& s.held.contains(u)
            &&& !s.free.contains(u)
            &&& !spec_is_private_table(s, u)
            &&& !spec_is_copy_target(s, u)
            &&& s.valid.dom().contains(u) && !s.valid[u].is_empty()
        } by {
            let u = s.cache[(k, r)];
            assert(s.role[u] == SpecRole::Shared(k));
        };
        assert forall|k: Key| #[trigger] s.hcache.dom().contains(k) implies {
            let u = s.hcache[k];
            &&& s.held.contains(u)
            &&& !s.free.contains(u)
            &&& !spec_is_private_table(s, u)
            &&& !spec_is_copy_target(s, u)
            &&& s.valid.dom().contains(u)
        } by {
            let u = s.hcache[k];
            assert(s.role[u] == SpecRole::Shared(k));
        };
    };
}

} // verus!
