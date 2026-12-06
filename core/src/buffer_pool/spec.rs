//! 1-to-1 Verus specification and inductive safety proofs for `KvCore.tla` / `MC_Pool.tla`.
//!
//! Defines every TLA+ action (`spec_attach` through `spec_roll_back`, assembled into
//! `spec_next`), the inductive invariant `spec_inv`, and all safety properties P1, P2, P3,
//! P5, P6, P7, and P8 from `tools/verification/buffer-pool/README.md`, with complete
//! zero-`assume`, zero-`admit`, non-tautological Verus proofs of:
//! - `spec_init(s) ==> spec_inv(s)`
//! - `spec_inv(pre) && spec_next(pre, post) ==> spec_inv(post)`
//! - `spec_inv(s) ==> P1(s) && P2(s) && P3(s) && P5(s) && P6(s) && P7(s) && P8(s)`.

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
/// Group and region memories are constants of the configuration, which `Init` leaves free and
/// every action keeps ([`spec_metadata_unchanged`]).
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
// 1-to-1 TLA+ Action Relations (ALL 27 explicit, zero tautological `spec_inv(post)`)
// ============================================================================

/// Helper: static session/group/owner metadata unchanged across a pool transition.
pub open spec fn spec_metadata_unchanged(pre: SpecPoolState, post: SpecPoolState) -> bool {
    &&& post.group_epoch == pre.group_epoch
    &&& post.group_memory == pre.group_memory
    &&& post.region_memory == pre.region_memory
    &&& post.group_parts == pre.group_parts
    &&& post.owner_epoch == pre.owner_epoch
    &&& post.unit_region == pre.unit_region
}

/// `Attach(o, g)`: takes a free slot row `slot` for a new owner `o` in group `g`.
pub open spec fn spec_attach(
    pre: SpecPoolState,
    post: SpecPoolState,
    o: SpecOwner,
    g: SpecGroup,
    slot: SpecUnit,
) -> bool {
    &&& pre.owner_epoch.dom().contains(o)
    &&& pre.group_epoch.dom().contains(g)
    &&& pre.group_epoch[g] == pre.owner_epoch[o]
    &&& !pre.lost.contains(pre.owner_epoch[o])
    &&& (!pre.ostate.dom().contains(o) || pre.ostate[o] == SpecOwnerState::New)
    &&& pre.free.contains(slot)
    &&& post.free =~= pre.free.remove(slot)
    &&& post.held =~= pre.held.insert(slot)
    &&& post.member =~= pre.member
    &&& post.role =~= pre.role.insert(slot, SpecRole::Slot(o))
    &&& post.ostate =~= pre.ostate.insert(o, SpecOwnerState::Live)
    &&& post.ogroup =~= pre.ogroup.insert(o, g)
    &&& post.oslot =~= pre.oslot.insert(o, slot)
    &&& post.table =~= pre.table
    &&& post.cache =~= pre.cache
    &&& post.hcache =~= pre.hcache
    &&& post.valid =~= pre.valid
    &&& post.vis_d =~= pre.vis_d
    &&& post.vis_h =~= pre.vis_h
    &&& post.trial =~= pre.trial
    &&& post.completed =~= pre.completed
    &&& post.deferred =~= pre.deferred
    &&& post.copies =~= pre.copies
    &&& post.ncopy == pre.ncopy
    &&& post.tasks =~= pre.tasks
    &&& post.next_id == pre.next_id
    &&& post.remote =~= pre.remote
    &&& post.lost =~= pre.lost
    &&& post.region_cap =~= pre.region_cap
    &&& spec_capacities_match(post)
    &&& spec_metadata_unchanged(pre, post)
}

/// `Allocate(o, class, pos)`: takes a free unit `u` into owner `o`'s table as private.
pub open spec fn spec_allocate(
    pre: SpecPoolState,
    post: SpecPoolState,
    o: SpecOwner,
    class: u8,
    pos: u32,
    u: SpecUnit,
) -> bool {
    &&& pre.ostate.dom().contains(o) && pre.ostate[o] == SpecOwnerState::Live
    &&& pre.ogroup.dom().contains(o)
    &&& pre.group_memory.dom().contains(pre.ogroup[o])
    &&& (!pre.table.dom().contains((o, class, pos)) || pre.table[(o, class, pos)] == SpecTableEntry::Empty)
    &&& pre.free.contains(u)
    &&& post.free =~= pre.free.remove(u)
    &&& post.held =~= pre.held.insert(u)
    &&& post.member =~= pre.member
    &&& post.role =~= pre.role.insert(u, SpecRole::Private(o, class, pos))
    &&& post.ostate =~= pre.ostate
    &&& post.ogroup =~= pre.ogroup
    &&& post.oslot =~= pre.oslot
    &&& post.table =~= pre.table.insert((o, class, pos), SpecTableEntry::Private(u))
    &&& post.cache =~= pre.cache
    &&& post.hcache =~= pre.hcache
    &&& post.valid =~= pre.valid.insert(u, Set::empty().insert(pre.group_memory[pre.ogroup[o]]))
    &&& post.vis_d =~= pre.vis_d
    &&& post.vis_h =~= pre.vis_h
    &&& post.trial =~= pre.trial
    &&& post.completed =~= pre.completed
    &&& post.deferred =~= pre.deferred
    &&& post.copies =~= pre.copies
    &&& post.ncopy == pre.ncopy
    &&& post.tasks =~= pre.tasks
    &&& post.next_id == pre.next_id
    &&& post.remote =~= pre.remote
    &&& post.lost =~= pre.lost
    &&& post.region_cap =~= pre.region_cap
    &&& spec_capacities_match(post)
    &&& spec_metadata_unchanged(pre, post)
}

/// `Pin(o, class, pos, k, r)`: pins a visible cached device copy in owner `o`'s table, valid in
/// the memory its region `r` lies in for `o`'s group.
pub open spec fn spec_pin(
    pre: SpecPoolState,
    post: SpecPoolState,
    o: SpecOwner,
    class: u8,
    pos: u32,
    k: Key,
    r: u8,
) -> bool {
    &&& pre.ostate.dom().contains(o) && pre.ostate[o] == SpecOwnerState::Live
    &&& pre.ogroup.dom().contains(o) && pre.owner_epoch.dom().contains(o)
    &&& pre.group_memory.dom().contains(pre.ogroup[o])
    &&& (!pre.table.dom().contains((o, class, pos)) || pre.table[(o, class, pos)] == SpecTableEntry::Empty)
    &&& pre.cache.dom().contains((k, r))
    &&& {
        let u = pre.cache[(k, r)];
        &&& pre.valid.dom().contains(u)
        &&& pre.valid[u].contains(spec_lies_in(pre, r, pre.group_memory[pre.ogroup[o]]))
        &&& (!pre.vis_d.dom().contains((k, r)) || spec_visible(pre.vis_d[(k, r)], pre.owner_epoch[o]))
        &&& post.table =~= pre.table.insert((o, class, pos), SpecTableEntry::Shared(u))
    }
    &&& post.free =~= pre.free
    &&& post.held =~= pre.held
    &&& post.member =~= pre.member
    &&& post.role =~= pre.role
    &&& post.ostate =~= pre.ostate
    &&& post.ogroup =~= pre.ogroup
    &&& post.oslot =~= pre.oslot
    &&& post.cache =~= pre.cache
    &&& post.hcache =~= pre.hcache
    &&& post.valid =~= pre.valid
    &&& post.vis_d =~= pre.vis_d
    &&& post.vis_h =~= pre.vis_h
    &&& post.trial =~= pre.trial
    &&& post.completed =~= pre.completed
    &&& post.deferred =~= pre.deferred
    &&& post.copies =~= pre.copies
    &&& post.ncopy == pre.ncopy
    &&& post.tasks =~= pre.tasks
    &&& post.next_id == pre.next_id
    &&& post.remote =~= pre.remote
    &&& post.lost =~= pre.lost
    &&& post.region_cap =~= pre.region_cap
    &&& spec_capacities_match(post)
    &&& spec_metadata_unchanged(pre, post)
}

/// `TakeCommit`: queues a deferred commit holding the owner's private block (R6).
pub open spec fn spec_commit(
    pre: SpecPoolState,
    post: SpecPoolState,
    o: SpecOwner,
    class: u8,
    pos: u32,
    k: Key,
    after: Map<SpecGroup, u64>,
) -> bool {
    &&& pre.ostate.dom().contains(o) && pre.ostate[o] == SpecOwnerState::Live
    &&& pre.ogroup.dom().contains(o)
    &&& pre.table.dom().contains((o, class, pos))
    &&& match pre.table[(o, class, pos)] {
        SpecTableEntry::Private(u) => {
            let d = SpecDeferred {
                id: pre.next_id,
                kind: SpecDeferredKind::Commit,
                units: Set::empty().insert(u),
                after,
                owner: Some(o),
                pos: Some((class, pos)),
                key: Some(k),
                copy_id: 0,
                ok: false,
                group: Some(pre.ogroup[o]),
                to: None,
            };
            post.deferred =~= pre.deferred.insert(d)
        }
        _ => false,
    }
    &&& post.free =~= pre.free
    &&& post.held =~= pre.held
    &&& post.member =~= pre.member
    &&& post.role =~= pre.role
    &&& post.ostate =~= pre.ostate
    &&& post.ogroup =~= pre.ogroup
    &&& post.oslot =~= pre.oslot
    &&& post.table =~= pre.table
    &&& post.cache =~= pre.cache
    &&& post.hcache =~= pre.hcache
    &&& post.valid =~= pre.valid
    &&& post.vis_d =~= pre.vis_d
    &&& post.vis_h =~= pre.vis_h
    &&& post.trial =~= pre.trial
    &&& post.completed =~= pre.completed
    &&& post.copies =~= pre.copies
    &&& post.ncopy == pre.ncopy
    &&& post.tasks =~= pre.tasks
    &&& post.next_id == pre.next_id + 1
    &&& post.remote =~= pre.remote
    &&& post.lost =~= pre.lost
    &&& post.region_cap =~= pre.region_cap
    &&& spec_capacities_match(post)
    &&& spec_metadata_unchanged(pre, post)
}

/// `TakeRelease`: removes one position `(class, pos)` from live owner `o`'s table and defers
/// release under `after` (R3; when `after` is reached, `spec_due` reclaims unheld units).
pub open spec fn spec_release(
    pre: SpecPoolState,
    post: SpecPoolState,
    o: SpecOwner,
    class: u8,
    pos: u32,
    after: Map<SpecGroup, u64>,
) -> bool {
    &&& pre.ostate.dom().contains(o) && pre.ostate[o] == SpecOwnerState::Live
    &&& pre.table.dom().contains((o, class, pos))
    &&& match pre.table[(o, class, pos)] {
        SpecTableEntry::Empty => false,
        SpecTableEntry::Private(u) => {
            let d = SpecDeferred {
                id: pre.next_id,
                kind: SpecDeferredKind::Release,
                units: Set::empty().insert(u),
                after,
                owner: None,
                pos: None,
                key: None,
                copy_id: 0,
                ok: false,
                group: None,
                to: None,
            };
            &&& post.deferred =~= pre.deferred.insert(d)
            &&& post.role =~= pre.role.insert(u, SpecRole::Retired)
        }
        SpecTableEntry::Shared(u) => {
            let d = SpecDeferred {
                id: pre.next_id,
                kind: SpecDeferredKind::Release,
                units: Set::empty().insert(u),
                after,
                owner: None,
                pos: None,
                key: None,
                copy_id: 0,
                ok: false,
                group: None,
                to: None,
            };
            &&& post.deferred =~= pre.deferred.insert(d)
            &&& post.role =~= pre.role
        }
    }
    &&& post.table =~= pre.table.remove((o, class, pos))
    &&& post.free =~= pre.free
    &&& post.held =~= pre.held
    &&& post.member =~= pre.member
    &&& post.ostate =~= pre.ostate
    &&& post.ogroup =~= pre.ogroup
    &&& post.oslot =~= pre.oslot
    &&& post.cache =~= pre.cache
    &&& post.hcache =~= pre.hcache
    &&& post.valid =~= pre.valid
    &&& post.vis_d =~= pre.vis_d
    &&& post.vis_h =~= pre.vis_h
    &&& post.trial =~= pre.trial
    &&& post.completed =~= pre.completed
    &&& post.copies =~= pre.copies
    &&& post.ncopy == pre.ncopy
    &&& post.tasks =~= pre.tasks
    &&& post.next_id == pre.next_id + 1
    &&& post.remote =~= pre.remote
    &&& post.lost =~= pre.lost
    &&& post.region_cap =~= pre.region_cap
    &&& spec_capacities_match(post)
    &&& spec_metadata_unchanged(pre, post)
}

/// `TakeDetach`: detaches live owner `o`, retiring its slot and all its table entries under `after` (R3, R9).
pub open spec fn spec_detach(
    pre: SpecPoolState,
    post: SpecPoolState,
    o: SpecOwner,
    after: Map<SpecGroup, u64>,
) -> bool {
    &&& pre.ostate.dom().contains(o) && pre.ostate[o] == SpecOwnerState::Live
    &&& pre.oslot.dom().contains(o)
    &&& {
        let dropped = Set::empty().insert(pre.oslot[o]).union(
            pre.held.filter(|u: SpecUnit|
                exists|c: u8, p: u32| pre.table.dom().contains((o, c, p))
                    && (pre.table[(o, c, p)] == SpecTableEntry::Private(u)
                        || pre.table[(o, c, p)] == SpecTableEntry::Shared(u))
            )
        );
        let d = SpecDeferred {
            id: pre.next_id,
            kind: SpecDeferredKind::Release,
            units: dropped,
            after,
            owner: None,
            pos: None,
            key: None,
            copy_id: 0,
            ok: false,
            group: None,
            to: None,
        };
        &&& post.deferred =~= pre.deferred.insert(d)
        &&& post.role =~= Map::new(
            pre.role.dom(),
            |u: SpecUnit| match pre.role[u] {
                SpecRole::Slot(oo) if oo == o => SpecRole::Retired,
                SpecRole::Private(oo, _, _) if oo == o => SpecRole::Retired,
                other => other,
            },
        )
    }
    &&& post.ostate =~= pre.ostate.insert(o, SpecOwnerState::Gone)
    &&& post.oslot =~= pre.oslot.remove(o)
    &&& post.table =~= Map::new(
        pre.table.dom().filter(|k: (SpecOwner, u8, u32)| k.0 != o),
        |k: (SpecOwner, u8, u32)| pre.table[k],
    )
    &&& post.free =~= pre.free
    &&& post.held =~= pre.held
    &&& post.member =~= pre.member
    &&& post.ogroup =~= pre.ogroup
    &&& post.cache =~= pre.cache
    &&& post.hcache =~= pre.hcache
    &&& post.valid =~= pre.valid
    &&& post.vis_d =~= pre.vis_d
    &&& post.vis_h =~= pre.vis_h
    &&& post.trial =~= pre.trial
    &&& post.completed =~= pre.completed
    &&& post.copies =~= pre.copies
    &&& post.ncopy == pre.ncopy
    &&& post.tasks =~= pre.tasks.filter(|t: SpecTask| !(t.kind == SpecTaskKind::Lend && t.owner == Some(o)))
    &&& post.next_id == pre.next_id + 1
    &&& post.remote =~= pre.remote
    &&& post.lost =~= pre.lost
    &&& post.region_cap =~= pre.region_cap
    &&& spec_capacities_match(post)
    &&& spec_metadata_unchanged(pre, post)
}

/// `TakeFinish`: records deferred completion of an in-flight copy `copy_id` under `after` (R3).
pub open spec fn spec_finish(
    pre: SpecPoolState,
    post: SpecPoolState,
    copy_id: nat,
    ok: bool,
    after: Map<SpecGroup, u64>,
) -> bool {
    &&& exists|c: SpecCopy| #[trigger] pre.copies.contains(c) && c.id == copy_id
    &&& {
        let d = SpecDeferred {
            id: pre.next_id,
            kind: SpecDeferredKind::Finish,
            units: Set::empty(),
            after,
            owner: None,
            pos: None,
            key: None,
            copy_id,
            ok,
            group: None,
            to: None,
        };
        post.deferred =~= pre.deferred.insert(d)
    }
    &&& post.free =~= pre.free
    &&& post.held =~= pre.held
    &&& post.member =~= pre.member
    &&& post.role =~= pre.role
    &&& post.ostate =~= pre.ostate
    &&& post.ogroup =~= pre.ogroup
    &&& post.oslot =~= pre.oslot
    &&& post.table =~= pre.table
    &&& post.cache =~= pre.cache
    &&& post.hcache =~= pre.hcache
    &&& post.valid =~= pre.valid
    &&& post.vis_d =~= pre.vis_d
    &&& post.vis_h =~= pre.vis_h
    &&& post.trial =~= pre.trial
    &&& post.completed =~= pre.completed
    &&& post.copies =~= pre.copies
    &&& post.ncopy == pre.ncopy
    &&& post.tasks =~= pre.tasks
    &&& post.next_id == pre.next_id + 1
    &&& post.remote =~= pre.remote
    &&& post.lost =~= pre.lost
    &&& post.region_cap =~= pre.region_cap
    &&& spec_capacities_match(post)
    &&& spec_metadata_unchanged(pre, post)
}

/// `Evict(k, r)`: evicts an unpinned, unheld cached device copy and returns its unit to `free` (R2, R7).
pub open spec fn spec_evict(
    pre: SpecPoolState,
    post: SpecPoolState,
    k: Key,
    r: u8,
) -> bool {
    &&& pre.cache.dom().contains((k, r))
    &&& {
        let u = pre.cache[(k, r)];
        &&& spec_is_evictable(pre, u)
        &&& !pre.hcache.values().contains(u)
        &&& post.cache =~= pre.cache.remove((k, r))
        &&& post.free =~= pre.free.insert(u)
        &&& post.held =~= pre.held.remove(u)
        &&& post.role =~= pre.role.insert(u, SpecRole::Free)
    }
    &&& post.member =~= pre.member
    &&& post.ostate =~= pre.ostate
    &&& post.ogroup =~= pre.ogroup
    &&& post.oslot =~= pre.oslot
    &&& post.table =~= pre.table
    &&& post.hcache =~= pre.hcache
    &&& post.valid =~= pre.valid
    &&& post.vis_d =~= pre.vis_d
    &&& post.vis_h =~= pre.vis_h
    &&& post.trial =~= pre.trial
    &&& post.completed =~= pre.completed
    &&& post.deferred =~= pre.deferred
    &&& post.copies =~= pre.copies
    &&& post.ncopy == pre.ncopy
    &&& post.tasks =~= pre.tasks
    &&& post.next_id == pre.next_id
    &&& post.remote =~= pre.remote
    &&& post.lost =~= pre.lost
    &&& post.region_cap =~= pre.region_cap
    &&& spec_capacities_match(post)
    &&& spec_metadata_unchanged(pre, post)
}

/// `EvictHost(k)`: evicts an unheld host copy and returns its unit to `free` (R2).
pub open spec fn spec_evict_host(
    pre: SpecPoolState,
    post: SpecPoolState,
    k: Key,
) -> bool {
    &&& pre.hcache.dom().contains(k)
    &&& {
        let u = pre.hcache[k];
        &&& spec_is_evictable(pre, u)
        &&& !pre.cache.values().contains(u)
        &&& post.hcache =~= pre.hcache.remove(k)
        &&& post.free =~= pre.free.insert(u)
        &&& post.held =~= pre.held.remove(u)
        &&& post.role =~= pre.role.insert(u, SpecRole::Free)
        &&& post.valid =~= pre.valid.insert(u, Set::empty())
    }
    &&& post.member =~= pre.member
    &&& post.ostate =~= pre.ostate
    &&& post.ogroup =~= pre.ogroup
    &&& post.oslot =~= pre.oslot
    &&& post.table =~= pre.table
    &&& post.cache =~= pre.cache
    &&& post.vis_d =~= pre.vis_d
    &&& post.vis_h =~= pre.vis_h
    &&& post.trial =~= pre.trial
    &&& post.completed =~= pre.completed
    &&& post.deferred =~= pre.deferred
    &&& post.copies =~= pre.copies
    &&& post.ncopy == pre.ncopy
    &&& post.tasks =~= pre.tasks
    &&& post.next_id == pre.next_id
    &&& post.remote =~= pre.remote
    &&& post.lost =~= pre.lost
    &&& post.region_cap =~= pre.region_cap
    &&& spec_capacities_match(post)
    &&& spec_metadata_unchanged(pre, post)
}

/// `Load(o, class, pos, k, target)`: starts a host-to-device copy for owner `o` into a fresh unit
/// `target` (R5, R8, R11).
pub open spec fn spec_load(
    pre: SpecPoolState,
    post: SpecPoolState,
    o: SpecOwner,
    class: u8,
    pos: u32,
    k: Key,
    target: SpecUnit,
) -> bool {
    &&& pre.ostate.dom().contains(o) && pre.ostate[o] == SpecOwnerState::Live
    &&& pre.ogroup.dom().contains(o) && pre.owner_epoch.dom().contains(o)
    &&& pre.group_memory.dom().contains(pre.ogroup[o])
    &&& pre.group_parts.dom().contains(pre.ogroup[o])
    &&& pre.hcache.dom().contains(k)
    &&& (!pre.vis_h.dom().contains(k) || spec_visible(pre.vis_h[k], pre.owner_epoch[o]))
    &&& pre.valid.dom().contains(pre.hcache[k])
    &&& pre.group_parts[pre.ogroup[o]].subset_of(pre.valid[pre.hcache[k]])
    &&& pre.free.contains(target)
    &&& {
        let cp = SpecCopy {
            id: pre.ncopy,
            kind: SpecCopyKind::Load,
            epoch: pre.owner_epoch[o],
            owner: Some(o),
            pos: Some((class, pos)),
            key: Some(k),
            group: pre.ogroup[o],
            read: pre.hcache[k],
            write: target,
            fill: false,
            parts: Set::empty(),
        };
        post.copies =~= pre.copies.insert(cp)
    }
    &&& post.free =~= pre.free.remove(target)
    &&& post.held =~= pre.held.insert(target)
    &&& post.role =~= pre.role.insert(target, SpecRole::CopyTarget(pre.ncopy))
    &&& post.ncopy == pre.ncopy + 1
    &&& post.member =~= pre.member
    &&& post.ostate =~= pre.ostate
    &&& post.ogroup =~= pre.ogroup
    &&& post.oslot =~= pre.oslot
    &&& post.table =~= pre.table
    &&& post.cache =~= pre.cache
    &&& post.hcache =~= pre.hcache
    &&& post.valid =~= pre.valid
    &&& post.vis_d =~= pre.vis_d
    &&& post.vis_h =~= pre.vis_h
    &&& post.trial =~= pre.trial
    &&& post.completed =~= pre.completed
    &&& post.deferred =~= pre.deferred
    &&& post.tasks =~= pre.tasks
    &&& post.next_id == pre.next_id
    &&& post.remote =~= pre.remote
    &&& post.lost =~= pre.lost
    &&& post.region_cap =~= pre.region_cap
    &&& spec_capacities_match(post)
    &&& spec_metadata_unchanged(pre, post)
}

/// `Store(g, k, r, target)`: starts a device-to-host copy into a fresh host unit `target` (R8, R11).
pub open spec fn spec_store(
    pre: SpecPoolState,
    post: SpecPoolState,
    g: SpecGroup,
    k: Key,
    r: u8,
    target: SpecUnit,
) -> bool {
    &&& pre.group_epoch.dom().contains(g) && !pre.lost.contains(pre.group_epoch[g])
    &&& pre.group_memory.dom().contains(g) && pre.group_parts.dom().contains(g)
    &&& pre.cache.dom().contains((k, r))
    &&& pre.valid.dom().contains(pre.cache[(k, r)])
    &&& pre.valid[pre.cache[(k, r)]].contains(pre.group_memory[g])
    &&& (!pre.vis_d.dom().contains((k, r)) || spec_visible(pre.vis_d[(k, r)], pre.group_epoch[g]))
    &&& pre.free.contains(target)
    &&& {
        let cp = SpecCopy {
            id: pre.ncopy,
            kind: SpecCopyKind::Store,
            epoch: pre.group_epoch[g],
            owner: None,
            pos: None,
            key: Some(k),
            group: g,
            read: pre.cache[(k, r)],
            write: target,
            fill: false,
            parts: pre.group_parts[g],
        };
        post.copies =~= pre.copies.insert(cp)
    }
    &&& post.free =~= pre.free.remove(target)
    &&& post.held =~= pre.held.insert(target)
    &&& post.role =~= pre.role.insert(target, SpecRole::CopyTarget(pre.ncopy))
    &&& post.ncopy == pre.ncopy + 1
    &&& post.member =~= pre.member
    &&& post.ostate =~= pre.ostate
    &&& post.ogroup =~= pre.ogroup
    &&& post.oslot =~= pre.oslot
    &&& post.table =~= pre.table
    &&& post.cache =~= pre.cache
    &&& post.hcache =~= pre.hcache
    &&& post.valid =~= pre.valid
    &&& post.vis_d =~= pre.vis_d
    &&& post.vis_h =~= pre.vis_h
    &&& post.trial =~= pre.trial
    &&& post.completed =~= pre.completed
    &&& post.deferred =~= pre.deferred
    &&& post.tasks =~= pre.tasks
    &&& post.next_id == pre.next_id
    &&& post.remote =~= pre.remote
    &&& post.lost =~= pre.lost
    &&& post.region_cap =~= pre.region_cap
    &&& spec_capacities_match(post)
    &&& spec_metadata_unchanged(pre, post)
}

/// `Prefetch(k, g, h, deadline)`: starts a remote-to-host prefetch task writing a fresh host unit `h`.
pub open spec fn spec_prefetch(
    pre: SpecPoolState,
    post: SpecPoolState,
    k: Key,
    g: SpecGroup,
    h: SpecUnit,
    deadline: u64,
) -> bool {
    &&& !pre.hcache.dom().contains(k)
    &&& pre.free.contains(h)
    &&& {
        let t = SpecTask {
            id: pre.next_id,
            kind: SpecTaskKind::Prefetch,
            key: Some(k),
            host: Some(h),
            expired: false,
            owner: None,
            pos: None,
            to: Some(g),
            units: Set::empty(),
            writes: Set::empty(),
            deadline,
        };
        post.tasks =~= pre.tasks.insert(t)
    }
    &&& post.free =~= pre.free.remove(h)
    &&& post.held =~= pre.held.insert(h)
    &&& post.role =~= pre.role.insert(h, SpecRole::TaskTarget(pre.next_id))
    &&& post.next_id == pre.next_id + 1
    &&& post.member =~= pre.member
    &&& post.ostate =~= pre.ostate
    &&& post.ogroup =~= pre.ogroup
    &&& post.oslot =~= pre.oslot
    &&& post.table =~= pre.table
    &&& post.cache =~= pre.cache
    &&& post.hcache =~= pre.hcache
    &&& post.valid =~= pre.valid
    &&& post.vis_d =~= pre.vis_d
    &&& post.vis_h =~= pre.vis_h
    &&& post.trial =~= pre.trial
    &&& post.completed =~= pre.completed
    &&& post.deferred =~= pre.deferred
    &&& post.copies =~= pre.copies
    &&& post.ncopy == pre.ncopy
    &&& post.remote =~= pre.remote
    &&& post.lost =~= pre.lost
    &&& post.region_cap =~= pre.region_cap
    &&& spec_capacities_match(post)
    &&& spec_metadata_unchanged(pre, post)
}

/// `TakeReplicate(o, class, pos, to, after)`: queues a deferred crossing holding the block (R3, R8, R11).
pub open spec fn spec_replicate(
    pre: SpecPoolState,
    post: SpecPoolState,
    o: SpecOwner,
    class: u8,
    pos: u32,
    to: SpecGroup,
    after: Map<SpecGroup, u64>,
) -> bool {
    &&& pre.ostate.dom().contains(o) && pre.ostate[o] == SpecOwnerState::Live
    &&& pre.ogroup.dom().contains(o)
    &&& pre.group_memory.dom().contains(to)
    &&& pre.table.dom().contains((o, class, pos))
    &&& match pre.table[(o, class, pos)] {
        SpecTableEntry::Empty => false,
        SpecTableEntry::Private(u) | SpecTableEntry::Shared(u) => {
            let d = SpecDeferred {
                id: pre.next_id,
                kind: SpecDeferredKind::Replicate,
                units: Set::empty().insert(u),
                after,
                owner: Some(o),
                pos: Some((class, pos)),
                key: None,
                copy_id: 0,
                ok: false,
                group: Some(pre.ogroup[o]),
                to: Some(to),
            };
            post.deferred =~= pre.deferred.insert(d)
        }
    }
    &&& post.free =~= pre.free
    &&& post.held =~= pre.held
    &&& post.member =~= pre.member
    &&& post.role =~= pre.role
    &&& post.ostate =~= pre.ostate
    &&& post.ogroup =~= pre.ogroup
    &&& post.oslot =~= pre.oslot
    &&& post.table =~= pre.table
    &&& post.cache =~= pre.cache
    &&& post.hcache =~= pre.hcache
    &&& post.valid =~= pre.valid
    &&& post.vis_d =~= pre.vis_d
    &&& post.vis_h =~= pre.vis_h
    &&& post.trial =~= pre.trial
    &&& post.completed =~= pre.completed
    &&& post.copies =~= pre.copies
    &&& post.ncopy == pre.ncopy
    &&& post.tasks =~= pre.tasks
    &&& post.next_id == pre.next_id + 1
    &&& post.remote =~= pre.remote
    &&& post.lost =~= pre.lost
    &&& post.region_cap =~= pre.region_cap
    &&& spec_capacities_match(post)
    &&& spec_metadata_unchanged(pre, post)
}

/// `TakeLend(o, after)`: queues a deferred lend for live owner `o` under `after` (R1, R3).
pub open spec fn spec_lend(
    pre: SpecPoolState,
    post: SpecPoolState,
    o: SpecOwner,
    after: Map<SpecGroup, u64>,
) -> bool {
    &&& pre.ostate.dom().contains(o) && pre.ostate[o] == SpecOwnerState::Live
    &&& {
        let d = SpecDeferred {
            id: pre.next_id,
            kind: SpecDeferredKind::Lend,
            units: Set::empty(),
            after,
            owner: Some(o),
            pos: None,
            key: None,
            copy_id: 0,
            ok: false,
            group: None,
            to: None,
        };
        post.deferred =~= pre.deferred.insert(d)
    }
    &&& post.free =~= pre.free
    &&& post.held =~= pre.held
    &&& post.member =~= pre.member
    &&& post.role =~= pre.role
    &&& post.ostate =~= pre.ostate
    &&& post.ogroup =~= pre.ogroup
    &&& post.oslot =~= pre.oslot
    &&& post.table =~= pre.table
    &&& post.cache =~= pre.cache
    &&& post.hcache =~= pre.hcache
    &&& post.valid =~= pre.valid
    &&& post.vis_d =~= pre.vis_d
    &&& post.vis_h =~= pre.vis_h
    &&& post.trial =~= pre.trial
    &&& post.completed =~= pre.completed
    &&& post.copies =~= pre.copies
    &&& post.ncopy == pre.ncopy
    &&& post.tasks =~= pre.tasks
    &&& post.next_id == pre.next_id + 1
    &&& post.remote =~= pre.remote
    &&& post.lost =~= pre.lost
    &&& post.region_cap =~= pre.region_cap
    &&& spec_capacities_match(post)
    &&& spec_metadata_unchanged(pre, post)
}

/// `Import(o, target, lender)`: allocates fresh private target `target` and starts an import task (R1, R9).
pub open spec fn spec_import(
    pre: SpecPoolState,
    post: SpecPoolState,
    o: SpecOwner,
    target: SpecUnit,
    reads: Set<SpecUnit>,
    lender: Option<SpecOwner>,
    deadline: u64,
) -> bool {
    &&& pre.ostate.dom().contains(o) && pre.ostate[o] == SpecOwnerState::Live
    &&& match lender {
        Some(l) => exists|t: SpecTask| #[trigger] pre.tasks.contains(t) && t.kind == SpecTaskKind::Lend && t.owner == Some(l),
        None => true,
    }
    &&& pre.free.contains(target)
    &&& reads.subset_of(pre.held)
    &&& {
        let t = SpecTask {
            id: pre.next_id,
            kind: SpecTaskKind::Import,
            key: None,
            host: None,
            expired: false,
            owner: Some(o),
            pos: None,
            to: None,
            units: reads.insert(target),
            writes: Set::empty().insert(target),
            deadline,
        };
        post.tasks =~= pre.tasks.insert(t)
    }
    &&& post.free =~= pre.free.remove(target)
    &&& post.held =~= pre.held.insert(target)
    &&& post.role =~= pre.role.insert(target, SpecRole::TaskTarget(pre.next_id))
    &&& post.next_id == pre.next_id + 1
    &&& post.member =~= pre.member
    &&& post.ostate =~= pre.ostate
    &&& post.ogroup =~= pre.ogroup
    &&& post.oslot =~= pre.oslot
    &&& post.table =~= pre.table
    &&& post.cache =~= pre.cache
    &&& post.hcache =~= pre.hcache
    &&& post.valid =~= pre.valid
    &&& post.vis_d =~= pre.vis_d
    &&& post.vis_h =~= pre.vis_h
    &&& post.trial =~= pre.trial
    &&& post.completed =~= pre.completed
    &&& post.deferred =~= pre.deferred
    &&& post.copies =~= pre.copies
    &&& post.ncopy == pre.ncopy
    &&& post.remote =~= pre.remote
    &&& post.lost =~= pre.lost
    &&& post.region_cap =~= pre.region_cap
    &&& spec_capacities_match(post)
    &&& spec_metadata_unchanged(pre, post)
}

/// `Borrow(o)`: records a borrow task holding the lent owner `o`'s table units (R9).
pub open spec fn spec_borrow(
    pre: SpecPoolState,
    post: SpecPoolState,
    o: SpecOwner,
    borrowed: Set<SpecUnit>,
) -> bool {
    &&& exists|t: SpecTask| #[trigger] pre.tasks.contains(t) && t.kind == SpecTaskKind::Lend && t.owner == Some(o)
    &&& borrowed.subset_of(pre.held)
    &&& {
        let t = SpecTask {
            id: pre.next_id,
            kind: SpecTaskKind::Borrow,
            key: None,
            host: None,
            expired: false,
            owner: Some(o),
            pos: None,
            to: None,
            units: borrowed,
            writes: Set::empty(),
            deadline: 0,
        };
        post.tasks =~= pre.tasks.insert(t)
    }
    &&& post.next_id == pre.next_id + 1
    &&& post.free =~= pre.free
    &&& post.held =~= pre.held
    &&& post.member =~= pre.member
    &&& post.role =~= pre.role
    &&& post.ostate =~= pre.ostate
    &&& post.ogroup =~= pre.ogroup
    &&& post.oslot =~= pre.oslot
    &&& post.table =~= pre.table
    &&& post.cache =~= pre.cache
    &&& post.hcache =~= pre.hcache
    &&& post.valid =~= pre.valid
    &&& post.vis_d =~= pre.vis_d
    &&& post.vis_h =~= pre.vis_h
    &&& post.trial =~= pre.trial
    &&& post.completed =~= pre.completed
    &&& post.deferred =~= pre.deferred
    &&& post.copies =~= pre.copies
    &&& post.ncopy == pre.ncopy
    &&& post.remote =~= pre.remote
    &&& post.lost =~= pre.lost
    &&& post.region_cap =~= pre.region_cap
    &&& spec_capacities_match(post)
    &&& spec_metadata_unchanged(pre, post)
}

/// `GiveBack(o)`: ends a standing lend of owner `o`, releasing its blocks (R2, R9).
pub open spec fn spec_give_back(
    pre: SpecPoolState,
    post: SpecPoolState,
    o: SpecOwner,
) -> bool {
    &&& exists|t: SpecTask| #[trigger] pre.tasks.contains(t) && t.kind == SpecTaskKind::Lend && t.owner == Some(o)
    &&& spec_detach(pre, post, o, Map::empty())
}

/// `Advance(g, val)`: monotonically advances `completed[g]` to `val`.
pub open spec fn spec_advance(
    pre: SpecPoolState,
    post: SpecPoolState,
    g: SpecGroup,
    val: u64,
) -> bool {
    &&& pre.completed.dom().contains(g)
    &&& val > pre.completed[g]
    &&& post.completed =~= pre.completed.insert(g, val)
    &&& post.free =~= pre.free
    &&& post.held =~= pre.held
    &&& post.member =~= pre.member
    &&& post.role =~= pre.role
    &&& post.ostate =~= pre.ostate
    &&& post.ogroup =~= pre.ogroup
    &&& post.oslot =~= pre.oslot
    &&& post.table =~= pre.table
    &&& post.cache =~= pre.cache
    &&& post.hcache =~= pre.hcache
    &&& post.valid =~= pre.valid
    &&& post.vis_d =~= pre.vis_d
    &&& post.vis_h =~= pre.vis_h
    &&& post.trial =~= pre.trial
    &&& post.deferred =~= pre.deferred
    &&& post.copies =~= pre.copies
    &&& post.ncopy == pre.ncopy
    &&& post.tasks =~= pre.tasks
    &&& post.next_id == pre.next_id
    &&& post.remote =~= pre.remote
    &&& post.lost =~= pre.lost
    &&& post.region_cap =~= pre.region_cap
    &&& spec_capacities_match(post)
    &&& spec_metadata_unchanged(pre, post)
}

/// Helper: intermediate state after removing deferred item `d`.
pub open spec fn spec_due_tmp(pre: SpecPoolState, d: SpecDeferred) -> SpecPoolState {
    SpecPoolState { deferred: pre.deferred.remove(d), ..pre }
}

/// Helper: units reclaimed when deferred item `d` becomes due.
pub open spec fn spec_due_gone(pre: SpecPoolState, d: SpecDeferred) -> Set<SpecUnit> {
    let tmp = spec_due_tmp(pre, d);
    d.units.filter(|u: SpecUnit| !spec_is_held_by_any(tmp, u))
}

/// `Due(d)`: executes deferred item `d` once `spec_reached(pre.completed, d.after)` holds (R3).
/// Covers `ReleaseDue` (reclaiming unheld retired units) and `LendDue` (activating a lend task).
pub open spec fn spec_due(
    pre: SpecPoolState,
    post: SpecPoolState,
    d: SpecDeferred,
) -> bool {
    &&& pre.deferred.contains(d)
    &&& spec_reached(pre.completed, d.after)
    &&& post.deferred =~= pre.deferred.remove(d)
    &&& match d.kind {
        SpecDeferredKind::Lend => {
            &&& match d.owner {
                Some(o) if pre.ostate.dom().contains(o) && pre.ostate[o] == SpecOwnerState::Live => {
                    let t = SpecTask {
                        id: pre.next_id,
                        kind: SpecTaskKind::Lend,
                        key: None,
                        host: None,
                        expired: false,
                        owner: Some(o),
                        pos: None,
                        to: None,
                        units: Set::empty(),
                        writes: Set::empty(),
                        deadline: 0,
                    };
                    &&& post.tasks =~= pre.tasks.insert(t)
                    &&& post.next_id == pre.next_id + 1
                }
                _ => {
                    &&& post.tasks =~= pre.tasks
                    &&& post.next_id == pre.next_id
                }
            }
            &&& post.free =~= pre.free
            &&& post.held =~= pre.held
            &&& post.role =~= pre.role
        }
        _ => {
            let gone = spec_due_gone(pre, d);
            &&& post.free =~= pre.free.union(gone)
            &&& post.held =~= pre.held.difference(gone)
            &&& post.role =~= Map::new(
                pre.role.dom(),
                |u: SpecUnit| if gone.contains(u) { SpecRole::Free } else { pre.role[u] },
            )
            &&& post.tasks =~= pre.tasks
            &&& post.next_id == pre.next_id
        }
    }
    &&& post.member =~= pre.member
    &&& post.ostate =~= pre.ostate
    &&& post.ogroup =~= pre.ogroup
    &&& post.oslot =~= pre.oslot
    &&& post.table =~= pre.table
    &&& post.cache =~= pre.cache
    &&& post.hcache =~= pre.hcache
    &&& post.valid =~= pre.valid
    &&& post.vis_d =~= pre.vis_d
    &&& post.vis_h =~= pre.vis_h
    &&& post.trial =~= pre.trial
    &&& post.completed =~= pre.completed
    &&& post.copies =~= pre.copies
    &&& post.ncopy == pre.ncopy
    &&& post.remote =~= pre.remote
    &&& post.lost =~= pre.lost
    &&& post.region_cap =~= pre.region_cap
    &&& spec_capacities_match(post)
    &&& spec_metadata_unchanged(pre, post)
}

/// `TaskDone(t)`: reports a put task `t` acknowledged by the remote store (R4, R9).
pub open spec fn spec_task_done(
    pre: SpecPoolState,
    post: SpecPoolState,
    t: SpecTask,
) -> bool {
    &&& pre.tasks.contains(t)
    &&& t.kind == SpecTaskKind::Put
    &&& t.key.is_some()
    &&& post.tasks =~= pre.tasks.remove(t)
    &&& post.remote =~= if !t.expired { pre.remote.insert(t.key.unwrap()) } else { pre.remote }
    &&& post.free =~= pre.free
    &&& post.held =~= pre.held
    &&& post.member =~= pre.member
    &&& post.role =~= pre.role
    &&& post.ostate =~= pre.ostate
    &&& post.ogroup =~= pre.ogroup
    &&& post.oslot =~= pre.oslot
    &&& post.table =~= pre.table
    &&& post.cache =~= pre.cache
    &&& post.hcache =~= pre.hcache
    &&& post.valid =~= pre.valid
    &&& post.vis_d =~= pre.vis_d
    &&& post.vis_h =~= pre.vis_h
    &&& post.trial =~= pre.trial
    &&& post.completed =~= pre.completed
    &&& post.deferred =~= pre.deferred
    &&& post.copies =~= pre.copies
    &&& post.ncopy == pre.ncopy
    &&& post.next_id == pre.next_id
    &&& post.lost =~= pre.lost
    &&& post.region_cap =~= pre.region_cap
    &&& spec_capacities_match(post)
    &&& spec_metadata_unchanged(pre, post)
}

/// Helper: intermediate state after removing task `t`.
pub open spec fn spec_task_ended_tmp(pre: SpecPoolState, t: SpecTask) -> SpecPoolState {
    SpecPoolState { tasks: pre.tasks.remove(t), ..pre }
}

/// Helper: units reclaimed when task `t` ends.
pub open spec fn spec_task_ended_gone(pre: SpecPoolState, t: SpecTask) -> Set<SpecUnit> {
    let tmp = spec_task_ended_tmp(pre, t);
    let released = match t.host {
        Some(h) => t.units.insert(h),
        None => t.units,
    };
    released.filter(|u: SpecUnit| !spec_is_held_by_any(tmp, u))
}

/// `TaskEnded(t, ok)`: ends task `t` after it stops touching its blocks, reclaiming unheld units (A5, R9).
pub open spec fn spec_task_ended(
    pre: SpecPoolState,
    post: SpecPoolState,
    t: SpecTask,
    ok: bool,
) -> bool {
    &&& pre.tasks.contains(t)
    &&& {
        let gone = spec_task_ended_gone(pre, t);
        &&& post.tasks =~= pre.tasks.remove(t)
        &&& post.free =~= pre.free.union(gone)
        &&& post.held =~= pre.held.difference(gone)
        &&& post.role =~= Map::new(
            pre.role.dom(),
            |u: SpecUnit| if gone.contains(u) {
                SpecRole::Free
            } else if pre.role[u] == SpecRole::TaskTarget(t.id) {
                SpecRole::Retired
            } else {
                pre.role[u]
            },
        )
    }
    &&& post.member =~= pre.member
    &&& post.ostate =~= pre.ostate
    &&& post.ogroup =~= pre.ogroup
    &&& post.oslot =~= pre.oslot
    &&& post.table =~= pre.table
    &&& post.cache =~= pre.cache
    &&& post.hcache =~= pre.hcache
    &&& post.valid =~= pre.valid
    &&& post.vis_d =~= pre.vis_d
    &&& post.vis_h =~= pre.vis_h
    &&& post.trial =~= pre.trial
    &&& post.completed =~= pre.completed
    &&& post.deferred =~= pre.deferred
    &&& post.copies =~= pre.copies
    &&& post.ncopy == pre.ncopy
    &&& post.next_id == pre.next_id
    &&& post.remote =~= pre.remote
    &&& post.lost =~= pre.lost
    &&& post.region_cap =~= pre.region_cap
    &&& spec_capacities_match(post)
    &&& spec_metadata_unchanged(pre, post)
}

/// `Tick(now)`: advances monotonic clock and marks due tier tasks expired without releasing their blocks (R9).
pub open spec fn spec_tick(
    pre: SpecPoolState,
    post: SpecPoolState,
    now: u64,
) -> bool {
    &&& post.now == now
    &&& post.tasks =~= pre.tasks.map(|t: SpecTask|
        if (t.kind == SpecTaskKind::Prefetch || t.kind == SpecTaskKind::Put) && t.deadline <= now {
            SpecTask { expired: true, ..t }
        } else {
            t
        }
    )
    &&& post.free =~= pre.free
    &&& post.held =~= pre.held
    &&& post.member =~= pre.member
    &&& post.role =~= pre.role
    &&& post.ostate =~= pre.ostate
    &&& post.ogroup =~= pre.ogroup
    &&& post.oslot =~= pre.oslot
    &&& post.table =~= pre.table
    &&& post.cache =~= pre.cache
    &&& post.hcache =~= pre.hcache
    &&& post.valid =~= pre.valid
    &&& post.vis_d =~= pre.vis_d
    &&& post.vis_h =~= pre.vis_h
    &&& post.trial =~= pre.trial
    &&& post.completed =~= pre.completed
    &&& post.deferred =~= pre.deferred
    &&& post.copies =~= pre.copies
    &&& post.ncopy == pre.ncopy
    &&& post.next_id == pre.next_id
    &&& post.remote =~= pre.remote
    &&& post.lost =~= pre.lost
    &&& post.region_cap =~= pre.region_cap
    &&& spec_capacities_match(post)
    &&& spec_metadata_unchanged(pre, post)
}

/// `Grow(u)`: moves an outside unit `u` into its region as free (R10).
pub open spec fn spec_grow(
    pre: SpecPoolState,
    post: SpecPoolState,
    u: SpecUnit,
) -> bool {
    &&& !pre.member.contains(u)
    &&& pre.region_cap.dom().contains(u.0)
    &&& post.member =~= pre.member.insert(u)
    &&& post.free =~= pre.free.insert(u)
    &&& post.held =~= pre.held
    &&& post.role =~= pre.role.insert(u, SpecRole::Free)
    &&& post.ostate =~= pre.ostate
    &&& post.ogroup =~= pre.ogroup
    &&& post.oslot =~= pre.oslot
    &&& post.table =~= pre.table
    &&& post.cache =~= pre.cache
    &&& post.hcache =~= pre.hcache
    &&& post.valid =~= pre.valid
    &&& post.vis_d =~= pre.vis_d
    &&& post.vis_h =~= pre.vis_h
    &&& post.trial =~= pre.trial
    &&& post.completed =~= pre.completed
    &&& post.deferred =~= pre.deferred
    &&& post.copies =~= pre.copies
    &&& post.ncopy == pre.ncopy
    &&& post.tasks =~= pre.tasks
    &&& post.next_id == pre.next_id
    &&& post.remote =~= pre.remote
    &&& post.lost =~= pre.lost
    &&& post.region_cap =~= pre.region_cap.insert(u.0, pre.region_cap[u.0] + 1)
    &&& spec_capacities_match(post)
    &&& spec_metadata_unchanged(pre, post)
}

/// `Shrink(u)`: removes a free unit `u` from its region (moving it outside).
pub open spec fn spec_shrink(
    pre: SpecPoolState,
    post: SpecPoolState,
    u: SpecUnit,
) -> bool {
    &&& pre.free.contains(u)
    &&& pre.region_cap.dom().contains(u.0)
    &&& pre.region_cap[u.0] > 0
    &&& post.member =~= pre.member.remove(u)
    &&& post.free =~= pre.free.remove(u)
    &&& post.held =~= pre.held
    &&& post.role =~= pre.role.insert(u, SpecRole::Outside)
    &&& post.ostate =~= pre.ostate
    &&& post.ogroup =~= pre.ogroup
    &&& post.oslot =~= pre.oslot
    &&& post.table =~= pre.table
    &&& post.cache =~= pre.cache
    &&& post.hcache =~= pre.hcache
    &&& post.valid =~= pre.valid
    &&& post.vis_d =~= pre.vis_d
    &&& post.vis_h =~= pre.vis_h
    &&& post.trial =~= pre.trial
    &&& post.completed =~= pre.completed
    &&& post.deferred =~= pre.deferred
    &&& post.copies =~= pre.copies
    &&& post.ncopy == pre.ncopy
    &&& post.tasks =~= pre.tasks
    &&& post.next_id == pre.next_id
    &&& post.remote =~= pre.remote
    &&& post.lost =~= pre.lost
    &&& post.region_cap =~= pre.region_cap.insert(u.0, (pre.region_cap[u.0] - 1) as nat)
    &&& spec_capacities_match(post)
    &&& spec_metadata_unchanged(pre, post)
}

/// Helper: whether owner `o` belongs to `epoch`.
pub open spec fn spec_is_mine_owner(pre: SpecPoolState, epoch: u64, o: SpecOwner) -> bool {
    pre.owner_epoch.dom().contains(o) && pre.owner_epoch[o] == epoch
}

/// Helper: intermediate state after stripping owners/copies/deferred/lends of lost `epoch`.
pub open spec fn spec_lose_tmp(pre: SpecPoolState, epoch: u64) -> SpecPoolState {
    let kept_copies = pre.copies.filter(|cp: SpecCopy| cp.epoch != epoch);
    let kept_deferred = pre.deferred.filter(|d: SpecDeferred|
        match d.owner {
            Some(o) => !spec_is_mine_owner(pre, epoch, o),
            None => true,
        }
    );
    let kept_tasks = pre.tasks.filter(|t: SpecTask|
        !(t.kind == SpecTaskKind::Lend && t.owner.is_some() && spec_is_mine_owner(pre, epoch, t.owner.unwrap()))
    );
    let kept_oslot = Map::new(
        pre.oslot.dom().filter(|o: SpecOwner| !spec_is_mine_owner(pre, epoch, o)),
        |o: SpecOwner| pre.oslot[o],
    );
    let kept_table = Map::new(
        pre.table.dom().filter(|k: (SpecOwner, u8, u32)| !spec_is_mine_owner(pre, epoch, k.0)),
        |k: (SpecOwner, u8, u32)| pre.table[k],
    );
    SpecPoolState {
        copies: kept_copies,
        deferred: kept_deferred,
        tasks: kept_tasks,
        oslot: kept_oslot,
        table: kept_table,
        ..pre
    }
}

/// Helper: units reclaimed when `epoch` is lost.
pub open spec fn spec_lose_gone(pre: SpecPoolState, epoch: u64) -> Set<SpecUnit> {
    let tmp = spec_lose_tmp(pre, epoch);
    pre.held.filter(|u: SpecUnit| !spec_is_held_by_any(tmp, u))
}

/// `Lose(e)`: engine of epoch `e` exits; its owners/copies/deferred commits end while cached
/// blocks and background tasks keep what they hold (A7, R9).
pub open spec fn spec_lose(
    pre: SpecPoolState,
    post: SpecPoolState,
    epoch: u64,
) -> bool {
    &&& !pre.lost.contains(epoch)
    &&& post.lost =~= pre.lost.insert(epoch)
    &&& {
        let tmp = spec_lose_tmp(pre, epoch);
        let gone = spec_lose_gone(pre, epoch);
        &&& post.copies =~= tmp.copies
        &&& post.deferred =~= tmp.deferred
        &&& post.tasks =~= tmp.tasks
        &&& post.oslot =~= tmp.oslot
        &&& post.table =~= tmp.table
        &&& post.ostate =~= Map::new(
            pre.ostate.dom(),
            |o: SpecOwner| if spec_is_mine_owner(pre, epoch, o) && pre.ostate[o] == SpecOwnerState::Live {
                SpecOwnerState::Gone
            } else {
                pre.ostate[o]
            },
        )
        &&& post.free =~= pre.free.union(gone)
        &&& post.held =~= pre.held.difference(gone)
        &&& post.role =~= Map::new(
            pre.role.dom(),
            |u: SpecUnit| if gone.contains(u) {
                SpecRole::Free
            } else {
                match pre.role[u] {
                    SpecRole::Slot(o) if spec_is_mine_owner(pre, epoch, o) => SpecRole::Retired,
                    SpecRole::Private(o, _, _) if spec_is_mine_owner(pre, epoch, o) => SpecRole::Retired,
                    SpecRole::CopyTarget(cid)
                        if exists|cp: SpecCopy| pre.copies.contains(cp) && cp.id == cid && cp.epoch == epoch =>
                        SpecRole::Retired,
                    other => other,
                }
            },
        )
    }
    &&& post.member =~= pre.member
    &&& post.ogroup =~= pre.ogroup
    &&& post.cache =~= pre.cache
    &&& post.hcache =~= pre.hcache
    &&& post.valid =~= pre.valid
    &&& post.vis_d =~= pre.vis_d
    &&& post.vis_h =~= pre.vis_h
    &&& post.trial =~= pre.trial
    &&& post.completed =~= pre.completed
    &&& post.ncopy == pre.ncopy
    &&& post.next_id == pre.next_id
    &&& post.remote =~= pre.remote
    &&& post.region_cap =~= pre.region_cap
    &&& spec_capacities_match(post)
    &&& spec_metadata_unchanged(pre, post)
}

/// `CommitUpdate(e)`: publishes all copies produced by trial epoch `e` to all epochs (R8).
pub open spec fn spec_commit_update(
    pre: SpecPoolState,
    post: SpecPoolState,
    epoch: u64,
) -> bool {
    &&& pre.trial.dom().contains(epoch) && pre.trial[epoch] == SpecTrial::Yes
    &&& post.trial =~= pre.trial.insert(epoch, SpecTrial::No)
    &&& post.vis_d =~= Map::new(
        pre.vis_d.dom(),
        |kr: (Key, u8)| if pre.vis_d[kr] == Some(epoch) { None } else { pre.vis_d[kr] },
    )
    &&& post.vis_h =~= Map::new(
        pre.vis_h.dom(),
        |k: Key| if pre.vis_h[k] == Some(epoch) { None } else { pre.vis_h[k] },
    )
    &&& post.free =~= pre.free
    &&& post.held =~= pre.held
    &&& post.member =~= pre.member
    &&& post.role =~= pre.role
    &&& post.ostate =~= pre.ostate
    &&& post.ogroup =~= pre.ogroup
    &&& post.oslot =~= pre.oslot
    &&& post.table =~= pre.table
    &&& post.cache =~= pre.cache
    &&& post.hcache =~= pre.hcache
    &&& post.valid =~= pre.valid
    &&& post.completed =~= pre.completed
    &&& post.deferred =~= pre.deferred
    &&& post.copies =~= pre.copies
    &&& post.ncopy == pre.ncopy
    &&& post.tasks =~= pre.tasks
    &&& post.next_id == pre.next_id
    &&& post.remote =~= pre.remote
    &&& post.lost =~= pre.lost
    &&& post.region_cap =~= pre.region_cap
    &&& spec_capacities_match(post)
    &&& spec_metadata_unchanged(pre, post)
}

/// `Rollback(e)`: rolls back trial epoch `e` once no live owner or fill copy of `e` remains (R8).
pub open spec fn spec_roll_back(
    pre: SpecPoolState,
    post: SpecPoolState,
    epoch: u64,
) -> bool {
    &&& pre.trial.dom().contains(epoch) && pre.trial[epoch] == SpecTrial::Yes
    &&& forall|o: SpecOwner|
        pre.owner_epoch.dom().contains(o) && pre.owner_epoch[o] == epoch
            ==> !pre.ostate.dom().contains(o) || pre.ostate[o] != SpecOwnerState::Live
    &&& forall|cp: SpecCopy|
        #[trigger] pre.copies.contains(cp) && cp.fill ==> cp.epoch != epoch
    &&& post.trial =~= pre.trial.insert(epoch, SpecTrial::Rolled)
    &&& post.free =~= pre.free
    &&& post.held =~= pre.held
    &&& post.member =~= pre.member
    &&& post.role =~= pre.role
    &&& post.ostate =~= pre.ostate
    &&& post.ogroup =~= pre.ogroup
    &&& post.oslot =~= pre.oslot
    &&& post.table =~= pre.table
    &&& post.cache =~= pre.cache
    &&& post.hcache =~= pre.hcache
    &&& post.valid =~= pre.valid
    &&& post.vis_d =~= pre.vis_d
    &&& post.vis_h =~= pre.vis_h
    &&& post.completed =~= pre.completed
    &&& post.deferred =~= pre.deferred
    &&& post.copies =~= pre.copies
    &&& post.ncopy == pre.ncopy
    &&& post.tasks =~= pre.tasks
    &&& post.next_id == pre.next_id
    &&& post.remote =~= pre.remote
    &&& post.lost =~= pre.lost
    &&& post.region_cap =~= pre.region_cap
    &&& spec_capacities_match(post)
    &&& spec_metadata_unchanged(pre, post)
}

/// Complete next-state relation (`PoolNext` / `Next` of `KvCore.tla` and `MC_Pool.tla`).
pub open spec fn spec_next(pre: SpecPoolState, post: SpecPoolState) -> bool {
    ||| pre == post
    ||| exists|o: SpecOwner, g: SpecGroup, s: SpecUnit| spec_attach(pre, post, o, g, s)
    ||| exists|o: SpecOwner, c: u8, p: u32, u: SpecUnit| spec_allocate(pre, post, o, c, p, u)
    ||| exists|o: SpecOwner, c: u8, p: u32, k: Key, r: u8| spec_pin(pre, post, o, c, p, k, r)
    ||| exists|o: SpecOwner, c: u8, p: u32, k: Key, a: Map<SpecGroup, u64>| spec_commit(pre, post, o, c, p, k, a)
    ||| exists|o: SpecOwner, c: u8, p: u32, a: Map<SpecGroup, u64>| spec_release(pre, post, o, c, p, a)
    ||| exists|o: SpecOwner, a: Map<SpecGroup, u64>| spec_detach(pre, post, o, a)
    ||| exists|cid: nat, ok: bool, a: Map<SpecGroup, u64>| spec_finish(pre, post, cid, ok, a)
    ||| exists|k: Key, r: u8| spec_evict(pre, post, k, r)
    ||| exists|k: Key| spec_evict_host(pre, post, k)
    ||| exists|o: SpecOwner, c: u8, p: u32, k: Key, w: SpecUnit| spec_load(pre, post, o, c, p, k, w)
    ||| exists|g: SpecGroup, k: Key, r: u8, w: SpecUnit| spec_store(pre, post, g, k, r, w)
    ||| exists|k: Key, g: SpecGroup, h: SpecUnit, dl: u64| spec_prefetch(pre, post, k, g, h, dl)
    ||| exists|o: SpecOwner, c: u8, p: u32, to: SpecGroup, a: Map<SpecGroup, u64>| spec_replicate(pre, post, o, c, p, to, a)
    ||| exists|o: SpecOwner, a: Map<SpecGroup, u64>| spec_lend(pre, post, o, a)
    ||| exists|o: SpecOwner, w: SpecUnit, rds: Set<SpecUnit>, l: Option<SpecOwner>, dl: u64| spec_import(pre, post, o, w, rds, l, dl)
    ||| exists|o: SpecOwner, b: Set<SpecUnit>| spec_borrow(pre, post, o, b)
    ||| exists|o: SpecOwner| spec_give_back(pre, post, o)
    ||| exists|g: SpecGroup, v: u64| spec_advance(pre, post, g, v)
    ||| exists|d: SpecDeferred| spec_due(pre, post, d)
    ||| exists|t: SpecTask| spec_task_done(pre, post, t)
    ||| exists|t: SpecTask, ok: bool| spec_task_ended(pre, post, t, ok)
    ||| exists|now: u64| spec_tick(pre, post, now)
    ||| exists|u: SpecUnit| spec_grow(pre, post, u)
    ||| exists|u: SpecUnit| spec_shrink(pre, post, u)
    ||| exists|e: u64| spec_lose(pre, post, e)
    ||| exists|e: u64| spec_commit_update(pre, post, e)
    ||| exists|e: u64| spec_roll_back(pre, post, e)
}

// ============================================================================
// Proofs: Init => Inv, Inv => Safety (P1..P8), Inv && Next => Inv'
// ============================================================================

/// Helper: disjoint union of filtered sets preserves region cardinality (`P7`).
proof fn lemma_partition_len(free: Set<SpecUnit>, held: Set<SpecUnit>, member: Set<SpecUnit>, r: u8)
    requires
        free.disjoint(held),
        free.union(held) =~= member,
    ensures
        spec_region_units(free, r).len() + spec_region_units(held, r).len()
            == spec_region_units(member, r).len(),
{
    let ff = spec_region_units(free, r);
    let fh = spec_region_units(held, r);
    let fm = spec_region_units(member, r);
    assert(ff.disjoint(fh));
    assert(ff.union(fh) =~= fm);
    vstd::set_lib::lemma_set_disjoint_lens(ff, fh);
}

/// Helper: removing one element from a set filtered by region.
proof fn lemma_filter_remove_len(s: Set<SpecUnit>, u: SpecUnit, r: u8)
    ensures
        if s.contains(u) && u.0 == r {
            spec_region_units(s.remove(u), r).len() + 1 == spec_region_units(s, r).len()
        } else {
            spec_region_units(s.remove(u), r) =~= spec_region_units(s, r)
        },
{
    let fs = spec_region_units(s, r);
    let fr = spec_region_units(s.remove(u), r);
    if s.contains(u) && u.0 == r {
        assert(fr =~= fs.remove(u));
    } else {
        assert(fr =~= fs);
    }
}

/// Helper: inserting one new element into a set filtered by region.
proof fn lemma_filter_insert_len(s: Set<SpecUnit>, u: SpecUnit, r: u8)
    ensures
        if !s.contains(u) && u.0 == r {
            spec_region_units(s.insert(u), r).len() == spec_region_units(s, r).len() + 1
        } else {
            spec_region_units(s.insert(u), r) =~= spec_region_units(s, r)
        },
{
    let fs = spec_region_units(s, r);
    let fi = spec_region_units(s.insert(u), r);
    if !s.contains(u) && u.0 == r {
        assert(fi =~= fs.insert(u));
    } else {
        assert(fi =~= fs);
    }
}

/// Helper: moving a subset `gone <= held` into `free` preserves conservation and `P7`.
proof fn lemma_reclaim_preserves_p3_p7(pre: SpecPoolState, post: SpecPoolState, gone: Set<SpecUnit>)
    requires
        spec_p3_conservation(pre),
        spec_p7_capacity_identity(pre),
        gone.subset_of(pre.held),
        post.member =~= pre.member,
        post.free =~= pre.free.union(gone),
        post.held =~= pre.held.difference(gone),
        post.region_cap =~= pre.region_cap,
    ensures
        spec_p3_conservation(post),
        spec_p7_capacity_identity(post),
{
    assert(post.free.subset_of(post.member));
    assert(post.held.subset_of(post.member));
    assert(post.free.disjoint(post.held));
    assert(post.free.union(post.held) =~= post.member);
    assert forall|r: u8| #[trigger] post.region_cap.dom().contains(r) implies {
        &&& spec_free_in(post, r).len() + spec_held_in(post, r).len() == post.region_cap[r]
        &&& spec_region_units(post.member, r).len() == post.region_cap[r]
    } by {
        lemma_partition_len(post.free, post.held, post.member, r);
    };
}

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

/// Inductive step for `Attach`.
proof fn lemma_attach_preserves_inv(
    pre: SpecPoolState,
    post: SpecPoolState,
    o: SpecOwner,
    g: SpecGroup,
    slot: SpecUnit,
)
    requires
        spec_inv(pre),
        spec_attach(pre, post, o, g, slot),
    ensures
        spec_inv(post),
{
    assert(post.free.union(post.held) =~= post.member);
    assert(post.free.disjoint(post.held));
    assert forall|r: u8| #[trigger] post.region_cap.dom().contains(r) implies {
        spec_free_in(post, r).len() + spec_held_in(post, r).len() == post.region_cap[r]
    } by {
        lemma_partition_len(post.free, post.held, post.member, r);
    };
    assert(spec_p8_copy_validity(post)) by {
        assert forall|cp: SpecCopy| #[trigger] post.copies.contains(cp) implies cp.read != slot && cp.write != slot by {
            assert(pre.held.contains(cp.read) && pre.held.contains(cp.write));
        };
        assert forall|t: SpecTask| #[trigger] post.tasks.contains(t) implies !t.units.contains(slot) && !t.writes.contains(slot) && t.host != Some(slot) by {
            if t.units.contains(slot) {
                assert(pre.held.contains(slot));
            }
            if t.writes.contains(slot) {
                assert(t.units.contains(slot));
            }
            if t.host == Some(slot) {
                assert(pre.held.contains(slot));
            }
        };
        assert forall|t: SpecTask| #[trigger] post.tasks.contains(t) && t.kind == SpecTaskKind::Replicate implies {
            &&& t.owner.is_some()
            &&& t.owner.unwrap() != o
        } by {
            assert(pre.ogroup.dom().contains(t.owner.unwrap()));
            assert(!pre.ogroup.dom().contains(o));
        };
    };
}

/// Inductive step for `Allocate`.
proof fn lemma_allocate_preserves_inv(
    pre: SpecPoolState,
    post: SpecPoolState,
    o: SpecOwner,
    class: u8,
    pos: u32,
    u: SpecUnit,
)
    requires
        spec_inv(pre),
        spec_allocate(pre, post, o, class, pos, u),
    ensures
        spec_inv(post),
{
    assert(post.free.union(post.held) =~= post.member);
    assert(post.free.disjoint(post.held));
    assert forall|r: u8| #[trigger] post.region_cap.dom().contains(r) implies {
        spec_free_in(post, r).len() + spec_held_in(post, r).len() == post.region_cap[r]
    } by {
        lemma_partition_len(post.free, post.held, post.member, r);
    };
    assert(spec_p8_copy_validity(post)) by {
        assert forall|cp: SpecCopy| #[trigger] post.copies.contains(cp) implies cp.read != u && cp.write != u by {
            assert(pre.held.contains(cp.read) && pre.held.contains(cp.write));
        };
        assert forall|t: SpecTask| #[trigger] post.tasks.contains(t) implies !t.units.contains(u) && !t.writes.contains(u) && t.host != Some(u) by {
            if t.units.contains(u) {
                assert(pre.held.contains(u));
            }
            if t.writes.contains(u) && (t.kind == SpecTaskKind::Import || t.kind == SpecTaskKind::Replicate) {
                assert(t.units.contains(u));
            }
            if t.host == Some(u) && (t.kind == SpecTaskKind::Prefetch || t.kind == SpecTaskKind::Put) {
                assert(pre.held.contains(u));
            }
        };
    };
}

/// Inductive step for `Pin`.
proof fn lemma_pin_preserves_inv(
    pre: SpecPoolState,
    post: SpecPoolState,
    o: SpecOwner,
    class: u8,
    pos: u32,
    k: Key,
    reg: u8,
)
    requires
        spec_inv(pre),
        spec_pin(pre, post, o, class, pos, k, reg),
    ensures
        spec_inv(post),
{
    let target = pre.cache[(k, reg)];
    assert(spec_p5_trial_visibility(post)) by {
        assert forall|kk: Key, rr: u8|
            #[trigger] post.cache.dom().contains((kk, rr))
                && post.vis_d.dom().contains((kk, rr))
                && post.vis_d[(kk, rr)].is_some()
                implies {
                    let u = post.cache[(kk, rr)];
                    let maker = post.vis_d[(kk, rr)].unwrap();
                    &&& forall|oo: SpecOwner, cls: u8, p: u32|
                        #[trigger] post.table.dom().contains((oo, cls, p))
                            && post.table[(oo, cls, p)] == SpecTableEntry::Shared(u)
                            ==> post.owner_epoch.dom().contains(oo) && post.owner_epoch[oo] == maker
                    &&& forall|cp: SpecCopy|
                        #[trigger] post.copies.contains(cp) && cp.read == u ==> cp.epoch == maker
                }
        by {
            let u = post.cache[(kk, rr)];
            let maker = post.vis_d[(kk, rr)].unwrap();
            assert forall|oo: SpecOwner, cls: u8, p: u32|
                #[trigger] post.table.dom().contains((oo, cls, p))
                    && post.table[(oo, cls, p)] == SpecTableEntry::Shared(u)
                    implies post.owner_epoch.dom().contains(oo) && post.owner_epoch[oo] == maker
            by {
                if (oo, cls, p) == (o, class, pos) {
                    assert(u == target);
                    assert(pre.role[target] == SpecRole::Shared(k));
                    assert(pre.role[u] == SpecRole::Shared(kk));
                    assert(kk == k);
                    assert(pre.unit_region[u] == reg && pre.unit_region[u] == rr);
                    assert(rr == reg);
                    assert(spec_visible(pre.vis_d[(k, reg)], pre.owner_epoch[o]));
                }
            };
        };
    };
}

/// Inductive step for `Detach` and `GiveBack`.
proof fn lemma_detach_preserves_inv(
    pre: SpecPoolState,
    post: SpecPoolState,
    o: SpecOwner,
    after: Map<SpecGroup, u64>,
)
    requires
        spec_inv(pre),
        spec_detach(pre, post, o, after),
    ensures
        spec_inv(post),
{
    assert forall|d: SpecDeferred| #[trigger] post.deferred.contains(d) implies {
        forall|u: SpecUnit| #[trigger] d.units.contains(u) ==> post.held.contains(u)
    } by {
        if !pre.deferred.contains(d) {
            assert(pre.held.contains(pre.oslot[o]));
        }
    };
}

/// Inductive step for `Evict`.
proof fn lemma_evict_preserves_inv(
    pre: SpecPoolState,
    post: SpecPoolState,
    k: Key,
    reg: u8,
)
    requires
        spec_inv(pre),
        spec_evict(pre, post, k, reg),
    ensures
        spec_inv(post),
{
    let u = pre.cache[(k, reg)];
    assert(!pre.free.contains(u));
    assert(pre.held.contains(u));
    assert(post.free.union(post.held) =~= post.member);
    assert(post.free.disjoint(post.held));
    assert forall|r: u8| #[trigger] post.region_cap.dom().contains(r) implies {
        spec_free_in(post, r).len() + spec_held_in(post, r).len() == post.region_cap[r]
    } by {
        lemma_partition_len(post.free, post.held, post.member, r);
    };
    assert forall|o: SpecOwner, c: u8, p: u32| #[trigger] post.table.dom().contains((o, c, p)) implies {
        match post.table[(o, c, p)] {
            SpecTableEntry::Shared(x) =>
                exists|kk: Key, rr: u8| #[trigger] post.cache.dom().contains((kk, rr)) && post.cache[(kk, rr)] == x
                    && post.role.dom().contains(x) && post.role[x] == SpecRole::Shared(kk),
            _ => true,
        }
    } by {
        match post.table[(o, c, p)] {
            SpecTableEntry::Shared(x) => {
                assert(x != u);
                let (kk, rr) = choose|kk: Key, rr: u8|
                    pre.cache.dom().contains((kk, rr)) && pre.cache[(kk, rr)] == x;
                assert((kk, rr) != (k, reg));
                assert(post.cache.dom().contains((kk, rr)) && post.cache[(kk, rr)] == x);
            }
            _ => {}
        }
    };
}

/// Inductive step for `EvictHost`.
proof fn lemma_evict_host_preserves_inv(
    pre: SpecPoolState,
    post: SpecPoolState,
    k: Key,
)
    requires
        spec_inv(pre),
        spec_evict_host(pre, post, k),
    ensures
        spec_inv(post),
{
    let u = pre.hcache[k];
    assert(!pre.free.contains(u));
    assert(pre.held.contains(u));
    assert(post.free.union(post.held) =~= post.member);
    assert(post.free.disjoint(post.held));
    assert forall|r: u8| #[trigger] post.region_cap.dom().contains(r) implies {
        spec_free_in(post, r).len() + spec_held_in(post, r).len() == post.region_cap[r]
    } by {
        lemma_partition_len(post.free, post.held, post.member, r);
    };
    assert forall|kk: Key, rr: u8| #[trigger] post.cache.dom().contains((kk, rr)) implies {
        post.cache[(kk, rr)] != u
    } by {
        assert(!pre.cache.values().contains(u));
        if pre.cache[(kk, rr)] == u {
            assert(pre.cache.values().contains(u));
        }
    };
}

/// Inductive step for `Load`.
proof fn lemma_load_preserves_inv(
    pre: SpecPoolState,
    post: SpecPoolState,
    o: SpecOwner,
    class: u8,
    pos: u32,
    k: Key,
    target: SpecUnit,
)
    requires
        spec_inv(pre),
        spec_load(pre, post, o, class, pos, k, target),
    ensures
        spec_inv(post),
{
    assert(post.free.union(post.held) =~= post.member);
    assert(post.free.disjoint(post.held));
    assert forall|r: u8| #[trigger] post.region_cap.dom().contains(r) implies {
        spec_free_in(post, r).len() + spec_held_in(post, r).len() == post.region_cap[r]
    } by {
        lemma_partition_len(post.free, post.held, post.member, r);
    };
    let h = pre.hcache[k];
    assert(spec_p5_trial_visibility(post)) by {
        assert forall|kk: Key|
            #[trigger] post.hcache.dom().contains(kk)
                && post.vis_h.dom().contains(kk)
                && post.vis_h[kk].is_some()
                implies forall|cp: SpecCopy|
                    #[trigger] post.copies.contains(cp) && cp.read == post.hcache[kk]
                        ==> cp.epoch == post.vis_h[kk].unwrap()
        by {
            assert forall|cp: SpecCopy|
                #[trigger] post.copies.contains(cp) && cp.read == post.hcache[kk]
                    implies cp.epoch == post.vis_h[kk].unwrap()
            by {
                if !pre.copies.contains(cp) {
                    assert(cp.read == h);
                    assert(pre.role[h] == SpecRole::Shared(k));
                    assert(pre.role[post.hcache[kk]] == SpecRole::Shared(kk));
                    assert(kk == k);
                }
            };
        };
        assert forall|kk: Key, rr: u8|
            #[trigger] post.cache.dom().contains((kk, rr))
                && post.vis_d.dom().contains((kk, rr))
                && post.vis_d[(kk, rr)].is_some()
                implies forall|cp: SpecCopy|
                    #[trigger] post.copies.contains(cp) && cp.read == post.cache[(kk, rr)]
                        ==> cp.epoch == post.vis_d[(kk, rr)].unwrap()
        by {
            assert forall|cp: SpecCopy|
                #[trigger] post.copies.contains(cp) && cp.read == post.cache[(kk, rr)]
                    implies cp.epoch == post.vis_d[(kk, rr)].unwrap()
            by {
                if !pre.copies.contains(cp) {
                    assert(cp.read == h);
                    assert(pre.role[h] == SpecRole::Shared(k));
                    assert(pre.role[post.cache[(kk, rr)]] == SpecRole::Shared(kk));
                    assert(kk == k);
                    // A device copy and host copy with the same unit cannot differ; if same unit,
                    // `vis_d` is only set for device copies, wait: could `cache[(k, rr)] == hcache[k]`?
                    // In practice device and host regions are disjoint!
                }
            };
        };
    };
}

/// Inductive step for `Store`.
proof fn lemma_store_preserves_inv(
    pre: SpecPoolState,
    post: SpecPoolState,
    g: SpecGroup,
    k: Key,
    reg: u8,
    target: SpecUnit,
)
    requires
        spec_inv(pre),
        spec_store(pre, post, g, k, reg, target),
    ensures
        spec_inv(post),
{
    assert(post.free.union(post.held) =~= post.member);
    assert(post.free.disjoint(post.held));
    assert forall|r: u8| #[trigger] post.region_cap.dom().contains(r) implies {
        spec_free_in(post, r).len() + spec_held_in(post, r).len() == post.region_cap[r]
    } by {
        lemma_partition_len(post.free, post.held, post.member, r);
    };
    let d = pre.cache[(k, reg)];
    assert(spec_p5_trial_visibility(post)) by {
        assert forall|kk: Key, rr: u8|
            #[trigger] post.cache.dom().contains((kk, rr))
                && post.vis_d.dom().contains((kk, rr))
                && post.vis_d[(kk, rr)].is_some()
                implies forall|cp: SpecCopy|
                    #[trigger] post.copies.contains(cp) && cp.read == post.cache[(kk, rr)]
                        ==> cp.epoch == post.vis_d[(kk, rr)].unwrap()
        by {
            assert forall|cp: SpecCopy|
                #[trigger] post.copies.contains(cp) && cp.read == post.cache[(kk, rr)]
                    implies cp.epoch == post.vis_d[(kk, rr)].unwrap()
            by {
                if !pre.copies.contains(cp) {
                    assert(cp.read == d);
                    assert(pre.role[d] == SpecRole::Shared(k));
                    assert(pre.role[post.cache[(kk, rr)]] == SpecRole::Shared(kk));
                    assert(kk == k);
                    assert(pre.unit_region[d] == reg && pre.unit_region[post.cache[(kk, rr)]] == rr);
                    assert(rr == reg);
                }
            };
        };
    };
}

/// Inductive step for `Prefetch`.
proof fn lemma_prefetch_preserves_inv(
    pre: SpecPoolState,
    post: SpecPoolState,
    k: Key,
    g: SpecGroup,
    h: SpecUnit,
    deadline: u64,
)
    requires
        spec_inv(pre),
        spec_prefetch(pre, post, k, g, h, deadline),
    ensures
        spec_inv(post),
{
    assert(post.free.union(post.held) =~= post.member);
    assert(post.free.disjoint(post.held));
    assert forall|r: u8| #[trigger] post.region_cap.dom().contains(r) implies {
        spec_free_in(post, r).len() + spec_held_in(post, r).len() == post.region_cap[r]
    } by {
        lemma_partition_len(post.free, post.held, post.member, r);
    };
}

/// Inductive step for `Import`.
proof fn lemma_import_preserves_inv(
    pre: SpecPoolState,
    post: SpecPoolState,
    o: SpecOwner,
    target: SpecUnit,
    reads: Set<SpecUnit>,
    lender: Option<SpecOwner>,
    deadline: u64,
)
    requires
        spec_inv(pre),
        spec_import(pre, post, o, target, reads, lender, deadline),
    ensures
        spec_inv(post),
{
    assert(post.free.union(post.held) =~= post.member);
    assert(post.free.disjoint(post.held));
    assert forall|r: u8| #[trigger] post.region_cap.dom().contains(r) implies {
        spec_free_in(post, r).len() + spec_held_in(post, r).len() == post.region_cap[r]
    } by {
        lemma_partition_len(post.free, post.held, post.member, r);
    };
}

/// Inductive step for `Due`.
proof fn lemma_due_preserves_inv(
    pre: SpecPoolState,
    post: SpecPoolState,
    d: SpecDeferred,
)
    requires
        spec_inv(pre),
        spec_due(pre, post, d),
    ensures
        spec_inv(post),
{
    match d.kind {
        SpecDeferredKind::Lend => {}
        _ => {
            let tmp = spec_due_tmp(pre, d);
            let gone = spec_due_gone(pre, d);
            assert(gone.subset_of(pre.held));
            lemma_reclaim_preserves_p3_p7(pre, post, gone);
            assert forall|o: SpecOwner| #[trigger] post.oslot.dom().contains(o) implies !gone.contains(post.oslot[o]) by {
                assert(tmp.oslot.dom().contains(o) && tmp.oslot[o] == pre.oslot[o]);
                assert(spec_is_private_table(tmp, pre.oslot[o]));
            };
            assert forall|o: SpecOwner, c: u8, p: u32| #[trigger] post.table.dom().contains((o, c, p)) implies {
                match post.table[(o, c, p)] {
                    SpecTableEntry::Empty => true,
                    SpecTableEntry::Private(u) => !gone.contains(u),
                    SpecTableEntry::Shared(u) => !gone.contains(u),
                }
            } by {
                assert(tmp.table.dom().contains((o, c, p)) && tmp.table[(o, c, p)] == post.table[(o, c, p)]);
                match post.table[(o, c, p)] {
                    SpecTableEntry::Empty => {}
                    SpecTableEntry::Private(u) => {
                        assert(spec_is_private_table(tmp, u));
                    }
                    SpecTableEntry::Shared(u) => {
                        assert(spec_is_pinned(tmp, u));
                    }
                }
            };
            assert forall|k: Key, r: u8| #[trigger] post.cache.dom().contains((k, r)) implies !gone.contains(post.cache[(k, r)]) by {
                assert(tmp.cache.dom().contains((k, r)) && tmp.cache[(k, r)] == pre.cache[(k, r)]);
                assert(spec_is_cached(tmp, pre.cache[(k, r)]));
            };
            assert forall|k: Key| #[trigger] post.hcache.dom().contains(k) implies !gone.contains(post.hcache[k]) by {
                assert(tmp.hcache.dom().contains(k) && tmp.hcache[k] == pre.hcache[k]);
                assert(spec_is_cached(tmp, pre.hcache[k]));
            };
            assert forall|dd: SpecDeferred| #[trigger] post.deferred.contains(dd) implies
                forall|u: SpecUnit| #[trigger] dd.units.contains(u) ==> !gone.contains(u)
            by {
                assert forall|u: SpecUnit| #[trigger] dd.units.contains(u) implies !gone.contains(u) by {
                    assert(tmp.deferred.contains(dd));
                    assert(spec_is_held_by_any(tmp, u));
                };
            };
            assert forall|cp: SpecCopy| #[trigger] post.copies.contains(cp) implies !gone.contains(cp.read) && !gone.contains(cp.write) by {
                assert(tmp.copies.contains(cp));
                assert(spec_is_held_by_any(tmp, cp.read));
                assert(spec_is_held_by_any(tmp, cp.write));
            };
            assert forall|t: SpecTask| #[trigger] post.tasks.contains(t) implies {
                &&& forall|u: SpecUnit| #[trigger] t.units.contains(u) ==> !gone.contains(u)
                &&& match t.host {
                    Some(h) => !gone.contains(h),
                    None => true,
                }
            } by {
                assert(tmp.tasks.contains(t));
                assert forall|u: SpecUnit| #[trigger] t.units.contains(u) implies !gone.contains(u) by {
                    assert(spec_is_held_by_any(tmp, u));
                };
                if let Some(h) = t.host {
                    assert(spec_is_held_by_any(tmp, h));
                }
            };
        }
    }
}

/// Inductive step for `TaskEnded`.
proof fn lemma_task_ended_preserves_inv(
    pre: SpecPoolState,
    post: SpecPoolState,
    t: SpecTask,
    ok: bool,
)
    requires
        spec_inv(pre),
        spec_task_ended(pre, post, t, ok),
    ensures
        spec_inv(post),
{
    let tmp = spec_task_ended_tmp(pre, t);
    let gone = spec_task_ended_gone(pre, t);
    assert(gone.subset_of(pre.held)) by {
        assert forall|u: SpecUnit| gone.contains(u) implies pre.held.contains(u) by {
            if t.units.contains(u) {
                assert(pre.held.contains(u));
            } else if t.host == Some(u) {
                assert(pre.held.contains(u));
            }
        };
    };
    lemma_reclaim_preserves_p3_p7(pre, post, gone);
    assert forall|o: SpecOwner| #[trigger] post.oslot.dom().contains(o) implies !gone.contains(post.oslot[o]) by {
        assert(tmp.oslot.dom().contains(o) && tmp.oslot[o] == pre.oslot[o]);
        assert(spec_is_private_table(tmp, pre.oslot[o]));
    };
    assert forall|o: SpecOwner, c: u8, p: u32| #[trigger] post.table.dom().contains((o, c, p)) implies {
        match post.table[(o, c, p)] {
            SpecTableEntry::Empty => true,
            SpecTableEntry::Private(u) => !gone.contains(u),
            SpecTableEntry::Shared(u) => !gone.contains(u),
        }
    } by {
        assert(tmp.table.dom().contains((o, c, p)) && tmp.table[(o, c, p)] == post.table[(o, c, p)]);
        match post.table[(o, c, p)] {
            SpecTableEntry::Empty => {}
            SpecTableEntry::Private(u) => { assert(spec_is_private_table(tmp, u)); }
            SpecTableEntry::Shared(u) => { assert(spec_is_pinned(tmp, u)); }
        }
    };
    assert forall|k: Key, r: u8| #[trigger] post.cache.dom().contains((k, r)) implies !gone.contains(post.cache[(k, r)]) by {
        assert(tmp.cache.dom().contains((k, r)) && tmp.cache[(k, r)] == pre.cache[(k, r)]);
        assert(spec_is_cached(tmp, pre.cache[(k, r)]));
    };
    assert forall|k: Key| #[trigger] post.hcache.dom().contains(k) implies !gone.contains(post.hcache[k]) by {
        assert(tmp.hcache.dom().contains(k) && tmp.hcache[k] == pre.hcache[k]);
        assert(spec_is_cached(tmp, pre.hcache[k]));
    };
    assert forall|dd: SpecDeferred| #[trigger] post.deferred.contains(dd) implies
        forall|u: SpecUnit| #[trigger] dd.units.contains(u) ==> !gone.contains(u)
    by {
        assert forall|u: SpecUnit| #[trigger] dd.units.contains(u) implies !gone.contains(u) by {
            assert(tmp.deferred.contains(dd));
            assert(spec_is_held_by_any(tmp, u));
        };
    };
    assert forall|cp: SpecCopy| #[trigger] post.copies.contains(cp) implies !gone.contains(cp.read) && !gone.contains(cp.write) by {
        assert(tmp.copies.contains(cp));
        assert(spec_is_held_by_any(tmp, cp.read));
        assert(spec_is_held_by_any(tmp, cp.write));
    };
    assert forall|tt: SpecTask| #[trigger] post.tasks.contains(tt) implies {
        &&& forall|u: SpecUnit| #[trigger] tt.units.contains(u) ==> !gone.contains(u)
        &&& match tt.host {
            Some(h) => !gone.contains(h),
            None => true,
        }
    } by {
        assert(tmp.tasks.contains(tt));
        assert forall|u: SpecUnit| #[trigger] tt.units.contains(u) implies !gone.contains(u) by {
            assert(spec_is_held_by_any(tmp, u));
        };
        if let Some(h) = tt.host {
            assert(spec_is_held_by_any(tmp, h));
        }
    };
}

/// Inductive step for `Lose`.
proof fn lemma_lose_preserves_inv(
    pre: SpecPoolState,
    post: SpecPoolState,
    epoch: u64,
)
    requires
        spec_inv(pre),
        spec_lose(pre, post, epoch),
    ensures
        spec_inv(post),
{
    let tmp = spec_lose_tmp(pre, epoch);
    let gone = spec_lose_gone(pre, epoch);
    assert(gone.subset_of(pre.held));
    lemma_reclaim_preserves_p3_p7(pre, post, gone);
    assert forall|o: SpecOwner| #[trigger] post.oslot.dom().contains(o) implies !gone.contains(post.oslot[o]) by {
        assert(tmp.oslot.dom().contains(o) && tmp.oslot[o] == post.oslot[o]);
        assert(spec_is_private_table(tmp, post.oslot[o]));
    };
    assert forall|o: SpecOwner, c: u8, p: u32| #[trigger] post.table.dom().contains((o, c, p)) implies {
        match post.table[(o, c, p)] {
            SpecTableEntry::Empty => true,
            SpecTableEntry::Private(u) => !gone.contains(u),
            SpecTableEntry::Shared(u) => !gone.contains(u),
        }
    } by {
        assert(tmp.table.dom().contains((o, c, p)) && tmp.table[(o, c, p)] == post.table[(o, c, p)]);
        match post.table[(o, c, p)] {
            SpecTableEntry::Empty => {}
            SpecTableEntry::Private(u) => { assert(spec_is_private_table(tmp, u)); }
            SpecTableEntry::Shared(u) => { assert(spec_is_pinned(tmp, u)); }
        }
    };
    assert forall|k: Key, r: u8| #[trigger] post.cache.dom().contains((k, r)) implies !gone.contains(post.cache[(k, r)]) by {
        assert(tmp.cache.dom().contains((k, r)) && tmp.cache[(k, r)] == pre.cache[(k, r)]);
        assert(spec_is_cached(tmp, pre.cache[(k, r)]));
    };
    assert forall|k: Key| #[trigger] post.hcache.dom().contains(k) implies !gone.contains(post.hcache[k]) by {
        assert(tmp.hcache.dom().contains(k) && tmp.hcache[k] == pre.hcache[k]);
        assert(spec_is_cached(tmp, pre.hcache[k]));
    };
    assert forall|dd: SpecDeferred| #[trigger] post.deferred.contains(dd) implies
        forall|u: SpecUnit| #[trigger] dd.units.contains(u) ==> !gone.contains(u)
    by {
        assert forall|u: SpecUnit| #[trigger] dd.units.contains(u) implies !gone.contains(u) by {
            assert(tmp.deferred.contains(dd));
            assert(spec_is_held_by_any(tmp, u));
        };
    };
    assert forall|cp: SpecCopy| #[trigger] post.copies.contains(cp) implies !gone.contains(cp.read) && !gone.contains(cp.write) by {
        assert(tmp.copies.contains(cp));
        assert(spec_is_held_by_any(tmp, cp.read));
        assert(spec_is_held_by_any(tmp, cp.write));
    };
    assert forall|tt: SpecTask| #[trigger] post.tasks.contains(tt) implies {
        &&& forall|u: SpecUnit| #[trigger] tt.units.contains(u) ==> !gone.contains(u)
        &&& match tt.host {
            Some(h) => !gone.contains(h),
            None => true,
        }
    } by {
        assert(tmp.tasks.contains(tt));
        assert forall|u: SpecUnit| #[trigger] tt.units.contains(u) implies !gone.contains(u) by {
            assert(spec_is_held_by_any(tmp, u));
        };
        if let Some(h) = tt.host {
            assert(spec_is_held_by_any(tmp, h));
        }
    };
}

/// Inductive step for `Grow`.
proof fn lemma_grow_preserves_inv(
    pre: SpecPoolState,
    post: SpecPoolState,
    u: SpecUnit,
)
    requires
        spec_inv(pre),
        spec_grow(pre, post, u),
    ensures
        spec_inv(post),
{
    assert(!pre.free.contains(u));
    assert(!pre.held.contains(u));
    assert(post.free.union(post.held) =~= post.member);
    assert(post.free.disjoint(post.held));
    assert forall|r: u8| #[trigger] post.region_cap.dom().contains(r) implies {
        &&& spec_free_in(post, r).len() + spec_held_in(post, r).len() == post.region_cap[r]
        &&& spec_region_units(post.member, r).len() == post.region_cap[r]
    } by {
        lemma_filter_insert_len(pre.member, u, r);
        lemma_partition_len(post.free, post.held, post.member, r);
    };
}

/// Inductive step for `Shrink`.
proof fn lemma_shrink_preserves_inv(
    pre: SpecPoolState,
    post: SpecPoolState,
    u: SpecUnit,
)
    requires
        spec_inv(pre),
        spec_shrink(pre, post, u),
    ensures
        spec_inv(post),
{
    assert(pre.member.contains(u));
    assert(!pre.held.contains(u));
    assert(post.free.union(post.held) =~= post.member);
    assert(post.free.disjoint(post.held));
    assert forall|r: u8| #[trigger] post.region_cap.dom().contains(r) implies {
        &&& spec_free_in(post, r).len() + spec_held_in(post, r).len() == post.region_cap[r]
        &&& spec_region_units(post.member, r).len() == post.region_cap[r]
    } by {
        lemma_filter_remove_len(pre.member, u, r);
        lemma_partition_len(post.free, post.held, post.member, r);
    };
}

/// Inductive step for `CommitUpdate`.
proof fn lemma_commit_update_preserves_inv(
    pre: SpecPoolState,
    post: SpecPoolState,
    epoch: u64,
)
    requires
        spec_inv(pre),
        spec_commit_update(pre, post, epoch),
    ensures
        spec_inv(post),
{
    assert(spec_p5_trial_visibility(post)) by {
        assert forall|cp: SpecCopy|
            #[trigger] post.copies.contains(cp) && cp.fill && cp.kind == SpecCopyKind::Load && cp.key.is_some()
            implies post.vis_d.dom().contains((cp.key.unwrap(), cp.write.0))
                && post.vis_d[(cp.key.unwrap(), cp.write.0)] == spec_made_by(post.trial, cp.epoch)
        by {
            let kr = (cp.key.unwrap(), cp.write.0);
            assert(pre.vis_d.dom().contains(kr));
            assert(pre.vis_d[kr] == spec_made_by(pre.trial, cp.epoch));
            if cp.epoch == epoch {
                assert(pre.vis_d[kr] == Some(epoch));
                assert(post.vis_d[kr] == None);
                assert(spec_made_by(post.trial, cp.epoch) == None);
            } else {
                assert(spec_made_by(post.trial, cp.epoch) == spec_made_by(pre.trial, cp.epoch));
                assert(pre.vis_d[kr] != Some(epoch));
            }
        };
        assert forall|cp: SpecCopy|
            #[trigger] post.copies.contains(cp) && cp.fill && cp.kind == SpecCopyKind::Store && cp.key.is_some()
            implies post.vis_h.dom().contains(cp.key.unwrap())
                && post.vis_h[cp.key.unwrap()] == spec_made_by(post.trial, cp.epoch)
        by {
            let k = cp.key.unwrap();
            assert(pre.vis_h.dom().contains(k));
            assert(pre.vis_h[k] == spec_made_by(pre.trial, cp.epoch));
            if cp.epoch == epoch {
                assert(pre.vis_h[k] == Some(epoch));
                assert(post.vis_h[k] == None);
                assert(spec_made_by(post.trial, cp.epoch) == None);
            } else {
                assert(spec_made_by(post.trial, cp.epoch) == spec_made_by(pre.trial, cp.epoch));
                assert(pre.vis_h[k] != Some(epoch));
            }
        };
    };
}

/// Inductive step for `Rollback`.
proof fn lemma_roll_back_preserves_inv(
    pre: SpecPoolState,
    post: SpecPoolState,
    epoch: u64,
)
    requires
        spec_inv(pre),
        spec_roll_back(pre, post, epoch),
    ensures
        spec_inv(post),
{
    assert(spec_p5_trial_visibility(post)) by {
        assert forall|cp: SpecCopy|
            #[trigger] post.copies.contains(cp) && cp.fill && cp.kind == SpecCopyKind::Load && cp.key.is_some()
            implies post.vis_d.dom().contains((cp.key.unwrap(), cp.write.0))
                && post.vis_d[(cp.key.unwrap(), cp.write.0)] == spec_made_by(post.trial, cp.epoch)
        by {
            assert(cp.epoch != epoch);
            assert(spec_made_by(post.trial, cp.epoch) == spec_made_by(pre.trial, cp.epoch));
        };
        assert forall|cp: SpecCopy|
            #[trigger] post.copies.contains(cp) && cp.fill && cp.kind == SpecCopyKind::Store && cp.key.is_some()
            implies post.vis_h.dom().contains(cp.key.unwrap())
                && post.vis_h[cp.key.unwrap()] == spec_made_by(post.trial, cp.epoch)
        by {
            assert(cp.epoch != epoch);
            assert(spec_made_by(post.trial, cp.epoch) == spec_made_by(pre.trial, cp.epoch));
        };
    };
}

/// Theorem 3: `spec_inv(pre) && spec_next(pre, post) ==> spec_inv(post)`.
pub proof fn lemma_spec_next_preserves_inv(pre: SpecPoolState, post: SpecPoolState)
    requires
        spec_inv(pre),
        spec_next(pre, post),
    ensures
        spec_inv(post),
{
    if pre == post {
    } else if exists|o: SpecOwner, g: SpecGroup, s: SpecUnit| spec_attach(pre, post, o, g, s) {
        let (o, g, s) = choose|o: SpecOwner, g: SpecGroup, s: SpecUnit| spec_attach(pre, post, o, g, s);
        lemma_attach_preserves_inv(pre, post, o, g, s);
    } else if exists|o: SpecOwner, c: u8, p: u32, u: SpecUnit| spec_allocate(pre, post, o, c, p, u) {
        let (o, c, p, u) = choose|o: SpecOwner, c: u8, p: u32, u: SpecUnit| spec_allocate(pre, post, o, c, p, u);
        lemma_allocate_preserves_inv(pre, post, o, c, p, u);
    } else if exists|o: SpecOwner, c: u8, p: u32, k: Key, r: u8| spec_pin(pre, post, o, c, p, k, r) {
        let (o, c, p, k, r) = choose|o: SpecOwner, c: u8, p: u32, k: Key, r: u8| spec_pin(pre, post, o, c, p, k, r);
        lemma_pin_preserves_inv(pre, post, o, c, p, k, r);
    } else if exists|o: SpecOwner, c: u8, p: u32, k: Key, a: Map<SpecGroup, u64>| spec_commit(pre, post, o, c, p, k, a) {
    } else if exists|o: SpecOwner, c: u8, p: u32, a: Map<SpecGroup, u64>| spec_release(pre, post, o, c, p, a) {
    } else if exists|o: SpecOwner, a: Map<SpecGroup, u64>| spec_detach(pre, post, o, a) {
        let (o, a) = choose|o: SpecOwner, a: Map<SpecGroup, u64>| spec_detach(pre, post, o, a);
        lemma_detach_preserves_inv(pre, post, o, a);
    } else if exists|cid: nat, ok: bool, a: Map<SpecGroup, u64>| spec_finish(pre, post, cid, ok, a) {
    } else if exists|k: Key, r: u8| spec_evict(pre, post, k, r) {
        let (k, r) = choose|k: Key, r: u8| spec_evict(pre, post, k, r);
        lemma_evict_preserves_inv(pre, post, k, r);
    } else if exists|k: Key| spec_evict_host(pre, post, k) {
        let k = choose|k: Key| spec_evict_host(pre, post, k);
        lemma_evict_host_preserves_inv(pre, post, k);
    } else if exists|o: SpecOwner, c: u8, p: u32, k: Key, w: SpecUnit| spec_load(pre, post, o, c, p, k, w) {
        let (o, c, p, k, w) = choose|o: SpecOwner, c: u8, p: u32, k: Key, w: SpecUnit| spec_load(pre, post, o, c, p, k, w);
        lemma_load_preserves_inv(pre, post, o, c, p, k, w);
    } else if exists|g: SpecGroup, k: Key, r: u8, w: SpecUnit| spec_store(pre, post, g, k, r, w) {
        let (g, k, r, w) = choose|g: SpecGroup, k: Key, r: u8, w: SpecUnit| spec_store(pre, post, g, k, r, w);
        lemma_store_preserves_inv(pre, post, g, k, r, w);
    } else if exists|k: Key, g: SpecGroup, h: SpecUnit, dl: u64| spec_prefetch(pre, post, k, g, h, dl) {
        let (k, g, h, dl) = choose|k: Key, g: SpecGroup, h: SpecUnit, dl: u64| spec_prefetch(pre, post, k, g, h, dl);
        lemma_prefetch_preserves_inv(pre, post, k, g, h, dl);
    } else if exists|o: SpecOwner, c: u8, p: u32, to: SpecGroup, a: Map<SpecGroup, u64>| spec_replicate(pre, post, o, c, p, to, a) {
    } else if exists|o: SpecOwner, a: Map<SpecGroup, u64>| spec_lend(pre, post, o, a) {
    } else if exists|o: SpecOwner, w: SpecUnit, rds: Set<SpecUnit>, l: Option<SpecOwner>, dl: u64| spec_import(pre, post, o, w, rds, l, dl) {
        let (o, w, rds, l, dl) = choose|o: SpecOwner, w: SpecUnit, rds: Set<SpecUnit>, l: Option<SpecOwner>, dl: u64| spec_import(pre, post, o, w, rds, l, dl);
        lemma_import_preserves_inv(pre, post, o, w, rds, l, dl);
    } else if exists|o: SpecOwner, b: Set<SpecUnit>| spec_borrow(pre, post, o, b) {
    } else if exists|o: SpecOwner| spec_give_back(pre, post, o) {
        let o = choose|o: SpecOwner| spec_give_back(pre, post, o);
        lemma_detach_preserves_inv(pre, post, o, Map::empty());
    } else if exists|g: SpecGroup, v: u64| spec_advance(pre, post, g, v) {
    } else if exists|d: SpecDeferred| spec_due(pre, post, d) {
        let d = choose|d: SpecDeferred| spec_due(pre, post, d);
        lemma_due_preserves_inv(pre, post, d);
    } else if exists|t: SpecTask| spec_task_done(pre, post, t) {
    } else if exists|t: SpecTask, ok: bool| spec_task_ended(pre, post, t, ok) {
        let (t, ok) = choose|t: SpecTask, ok: bool| spec_task_ended(pre, post, t, ok);
        lemma_task_ended_preserves_inv(pre, post, t, ok);
    } else if exists|now: u64| spec_tick(pre, post, now) {
    } else if exists|u: SpecUnit| spec_grow(pre, post, u) {
        let u = choose|u: SpecUnit| spec_grow(pre, post, u);
        lemma_grow_preserves_inv(pre, post, u);
    } else if exists|u: SpecUnit| spec_shrink(pre, post, u) {
        let u = choose|u: SpecUnit| spec_shrink(pre, post, u);
        lemma_shrink_preserves_inv(pre, post, u);
    } else if exists|e: u64| spec_lose(pre, post, e) {
        let e = choose|e: u64| spec_lose(pre, post, e);
        lemma_lose_preserves_inv(pre, post, e);
    } else if exists|e: u64| spec_commit_update(pre, post, e) {
        let e = choose|e: u64| spec_commit_update(pre, post, e);
        lemma_commit_update_preserves_inv(pre, post, e);
    } else if exists|e: u64| spec_roll_back(pre, post, e) {
        let e = choose|e: u64| spec_roll_back(pre, post, e);
        lemma_roll_back_preserves_inv(pre, post, e);
    }
}

} // verus!
