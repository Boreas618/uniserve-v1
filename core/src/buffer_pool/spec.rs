//! Abstract state model and state safety invariants for `KvCore.tla` / `MC_Pool.tla`.
//!
//! Defines [`SpecPoolState`] (grouped into [`SpecUnits`], [`SpecTopology`], [`SpecSessions`], and
//! [`SpecInFlight`]), the inductive state invariant [`spec_inv`], [`spec_init`], and all state
//! safety properties P1, P2, P3, P5, P6, P7 and P8 from `tools/verification/buffer-pool/README.md`
//! with P9 (host isolation, which this module states ahead of the design model), together with
//! zero-escape Verus proofs of:
//! - `spec_init(s) ==> spec_inv(s)` ([`lemma_spec_init_implies_inv`])
//! - `spec_inv(s) ==> P1(s) && P2(s) && P3(s) && P5(s) && P6(s) && P7(s) && P8(s) && P9(s)`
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
    pub key: Option<Key>,
    pub group: SpecGroup,
    pub read: SpecUnit,
    pub write: SpecUnit,
    pub fill: bool,
    pub parts: Set<u8>,
}

/// One deferred work item waiting for stamps (`deferred` element in `KvCore.tla`).
pub struct SpecDeferred {
    pub units: Set<SpecUnit>,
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
    pub host: Option<SpecUnit>,
    pub owner: Option<SpecOwner>,
    pub to: Option<SpecGroup>,
    pub units: Set<SpecUnit>,
    pub writes: Set<SpecUnit>,
}

/// Abstract physical-unit membership, role exclusivity, validity, and region ownership.
pub struct SpecUnits {
    /// Units belonging to their region (`member` in `KvCore.tla`).
    pub member: Set<SpecUnit>,
    /// Free units (`free` in `KvCore.tla`).
    pub free: Set<SpecUnit>,
    /// Units currently held by at least one live holder (`Held(u)`).
    pub held: Set<SpecUnit>,
    /// Exclusive role witness per unit (captures `alloc` + `sharedKey` + private isolation).
    pub role: Map<SpecUnit, SpecRole>,
    /// Valid memories / host parts per unit (`valid[u]`).
    pub valid: Map<SpecUnit, Set<u8>>,
    /// Unit -> the region the block it names lies in. A block lies in the region of the unit that
    /// names it, except a paged block: its pages lie in its arena and are not units, so it is
    /// named by a unit of a run a crossing gave it, and lies in its arena.
    pub unit_region: Map<SpecUnit, u8>,
    /// Units of blocks of runs that lie in host memory (a region of the host tier): host copies,
    /// and the blocks a lent owner swapped out (`Request::SwapOut`). A paged block lies in its
    /// device arena whatever runs a crossing gave it.
    pub host: Set<SpecUnit>,
}

/// Abstract region/group memory topology and per-region capacity accounting (P6, P7).
pub struct SpecTopology {
    /// Group -> device memory bit (`GroupMemory`).
    pub group_memory: Map<SpecGroup, u8>,
    /// Group -> host parts (`GroupParts`).
    pub group_parts: Map<SpecGroup, Set<u8>>,
    /// Region -> the one memory bit its units lie in, for the regions whose units exist once
    /// (`Region::memory`). A run of any other region lies in the memory of the group that holds
    /// it ([`spec_lies_in`]).
    pub region_memory: Map<u8, u8>,
    /// Capacity words per region: total capacity, free, evictable, retiring (`P6`, `P7`).
    pub region_cap: Map<u8, nat>,
    pub cap_free: Map<u8, nat>,
    pub cap_evictable: Map<u8, nat>,
    pub cap_retiring: Map<u8, nat>,
}

/// Abstract owner tables, device/host caches, session-scoped imports, and trial visibility (P1, P2, P5).
pub struct SpecSessions {
    /// Owner lifecycle (`ostate`).
    pub ostate: Map<SpecOwner, SpecOwnerState>,
    /// Group each live owner is attached to (`ogroup`).
    pub ogroup: Map<SpecOwner, SpecGroup>,
    /// Slot row held by each live owner (`oslot`).
    pub oslot: Map<SpecOwner, SpecUnit>,
    /// Owner -> epoch mapping (`OwnerEpoch`).
    pub owner_epoch: Map<SpecOwner, u64>,
    /// Owner block tables (`table[o][class][pos]`).
    pub table: Map<(SpecOwner, u8, u32), SpecTableEntry>,
    /// Device cache (`cache[key, region] -> unit`).
    pub cache: Map<(Key, u8), SpecUnit>,
    /// Host cache (`hcache[key] -> unit`).
    pub hcache: Map<Key, SpecUnit>,
    /// Session-scoped cross-layout import deduplication (`unit -> owning destination session`).
    pub imported: Map<SpecUnit, ClientId>,
    /// Trial epoch visibility for device copies (`vis[k].d`).
    pub vis_d: Map<(Key, u8), Option<u64>>,
    /// Trial epoch visibility for host copies (`vis[k].h`).
    pub vis_h: Map<Key, Option<u64>>,
    /// Trial state per epoch (`trial[e]`).
    pub trial: Map<u64, SpecTrial>,
    /// The owners whose lend stands (`lent`): each takes no request but its end, and an import
    /// reads its blocks by position.
    pub lent: Set<SpecOwner>,
}

/// Abstract asynchronous work holding units across deferred stamps, copies, and tasks (P8).
pub struct SpecInFlight {
    /// Deferred work waiting for stamps (`deferred`).
    pub deferred: Set<SpecDeferred>,
    /// Copies in flight (`copies`).
    pub copies: Set<SpecCopy>,
    /// Tasks, lends, and borrows (`tasks`).
    pub tasks: Set<SpecTask>,
}

/// Abstract safety state of `KvCore.tla` / `MC_Pool.tla`, grouped by domain.
pub struct SpecPoolState {
    pub units: SpecUnits,
    pub topology: SpecTopology,
    pub sessions: SpecSessions,
    pub in_flight: SpecInFlight,
    /// Monotonic clock (`now`).
    pub now: u64,
}

/// Visibility of a copy made by `epoch` (`MadeBy(e)` in `KvCore.tla`).
pub open spec fn spec_made_by(trial: Map<u64, SpecTrial>, epoch: u64) -> Option<u64> {
    if trial.dom().contains(epoch) && trial[epoch] == SpecTrial::Yes {
        Some(epoch)
    } else {
        None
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
    if s.topology.region_memory.dom().contains(region) {
        s.topology.region_memory[region]
    } else {
        own
    }
}

/// Whether unit `u` lies in host memory: its block lies in a host region.
pub open spec fn spec_on_host(s: SpecPoolState, u: SpecUnit) -> bool {
    s.units.host.contains(u)
}

/// Whether a unit is cached (device or host).
pub open spec fn spec_is_cached(s: SpecPoolState, u: SpecUnit) -> bool {
    (exists|k: Key, r: u8|
        #[trigger] s.sessions.cache.dom().contains((k, r)) && s.sessions.cache[(k, r)] == u)
    || (exists|k: Key| #[trigger] s.sessions.hcache.dom().contains(k) && s.sessions.hcache[k] == u)
}

/// Whether a unit is pinned by some owner table entry.
pub open spec fn spec_is_pinned(s: SpecPoolState, u: SpecUnit) -> bool {
    exists|o: SpecOwner, c: u8, p: u32|
        #[trigger] s.sessions.table.dom().contains((o, c, p))
            && s.sessions.table[(o, c, p)] == SpecTableEntry::Shared(u)
}

/// Whether a unit is held by a private table entry or slot.
pub open spec fn spec_is_private_table(s: SpecPoolState, u: SpecUnit) -> bool {
    (exists|o: SpecOwner|
        #[trigger] s.sessions.oslot.dom().contains(o) && s.sessions.oslot[o] == u)
    || (exists|o: SpecOwner, c: u8, p: u32|
        #[trigger] s.sessions.table.dom().contains((o, c, p))
            && s.sessions.table[(o, c, p)] == SpecTableEntry::Private(u))
}

/// Whether a unit is a non-fill copy target.
pub open spec fn spec_is_copy_target(s: SpecPoolState, u: SpecUnit) -> bool {
    exists|c: SpecCopy| #[trigger] s.in_flight.copies.contains(c) && !c.fill && c.write == u
}

/// Whether a unit is evictable (cached, not pinned, not held by copy/deferred/task).
pub open spec fn spec_is_evictable(s: SpecPoolState, u: SpecUnit) -> bool {
    &&& spec_is_cached(s, u)
    &&& !spec_is_pinned(s, u)
    &&& forall|d: SpecDeferred| #[trigger] s.in_flight.deferred.contains(d) ==> !d.units.contains(u)
    &&& forall|c: SpecCopy|
        #[trigger] s.in_flight.copies.contains(c) ==> c.read != u && c.write != u
    &&& forall|t: SpecTask|
        #[trigger] s.in_flight.tasks.contains(t) ==> !t.units.contains(u) && t.host != Some(u)
}

/// Whether a unit is retired (held, neither cached nor privately owned).
pub open spec fn spec_is_retired(s: SpecPoolState, u: SpecUnit) -> bool {
    &&& s.units.held.contains(u)
    &&& s.units.role.dom().contains(u)
    &&& s.units.role[u] == SpecRole::Retired
}

/// Evictable units in region `r`.
pub open spec fn spec_evictable_in(s: SpecPoolState, r: u8) -> Set<SpecUnit> {
    s.units.member.filter(|u: SpecUnit| u.0 == r && spec_is_evictable(s, u))
}

/// Retired units in region `r`.
pub open spec fn spec_retired_in(s: SpecPoolState, r: u8) -> Set<SpecUnit> {
    s.units.member.filter(|u: SpecUnit| u.0 == r && spec_is_retired(s, u))
}

/// Free units in region `r`.
pub open spec fn spec_free_in(s: SpecPoolState, r: u8) -> Set<SpecUnit> {
    s.units.free.filter(|u: SpecUnit| u.0 == r)
}

/// Held units in region `r`.
pub open spec fn spec_held_in(s: SpecPoolState, r: u8) -> Set<SpecUnit> {
    s.units.held.filter(|u: SpecUnit| u.0 == r)
}

/// Recomputes exact capacity word maps for `post` from its sets (matching `settle_counts`).
pub open spec fn spec_capacities_match(s: SpecPoolState) -> bool {
    forall|r: u8|
        #[trigger] s.topology.region_cap.dom().contains(r) ==> {
            &&& s.topology.cap_free.dom().contains(r)
            &&& s.topology.cap_evictable.dom().contains(r)
            &&& s.topology.cap_retiring.dom().contains(r)
            &&& s.topology.cap_free[r] == spec_free_in(s, r).len()
            &&& s.topology.cap_evictable[r] == spec_evictable_in(s, r).len()
            &&& s.topology.cap_retiring[r] == spec_retired_in(s, r).len()
        }
}

// ============================================================================
// Safety Properties (P1, P2, P3, P5, P6, P7, P8 from README.md)
// ============================================================================

/// P1 (Isolation): A private block has at most one holder (and is neither pinned nor cached);
/// free units are unheld.
pub open spec fn spec_p1_isolation(s: SpecPoolState) -> bool {
    &&& s.units.free.disjoint(s.units.held)
    &&& forall|u: SpecUnit| #[trigger] s.units.free.contains(u) ==> {
        &&& !spec_is_private_table(s, u)
        &&& !spec_is_pinned(s, u)
        &&& !spec_is_cached(s, u)
        &&& !spec_is_copy_target(s, u)
    }
    &&& forall|o1: SpecOwner, c1: u8, p1: u32, o2: SpecOwner, c2: u8, p2: u32|
        #![trigger s.sessions.table[(o1, c1, p1)], s.sessions.table[(o2, c2, p2)]]
        s.sessions.table.dom().contains((o1, c1, p1))
            && s.sessions.table.dom().contains((o2, c2, p2))
            ==> match (s.sessions.table[(o1, c1, p1)], s.sessions.table[(o2, c2, p2)]) {
                (SpecTableEntry::Private(u1), SpecTableEntry::Private(u2)) =>
                    u1 == u2 ==> (o1 == o2 && c1 == c2 && p1 == p2),
                (SpecTableEntry::Private(u1), SpecTableEntry::Shared(u2)) => u1 != u2,
                _ => true,
            }
    &&& forall|o1: SpecOwner, o2: SpecOwner|
        #![trigger s.sessions.oslot[o1], s.sessions.oslot[o2]]
        s.sessions.oslot.dom().contains(o1)
            && s.sessions.oslot.dom().contains(o2)
            && s.sessions.oslot[o1] == s.sessions.oslot[o2]
            ==> o1 == o2
    &&& forall|u: SpecUnit|
        (spec_is_private_table(s, u) || spec_is_copy_target(s, u))
            ==> !spec_is_cached(s, u) && !spec_is_pinned(s, u)
    &&& forall|c1: SpecCopy, c2: SpecCopy|
        #![trigger s.in_flight.copies.contains(c1), s.in_flight.copies.contains(c2)]
        s.in_flight.copies.contains(c1)
            && s.in_flight.copies.contains(c2)
            && !c1.fill
            && !c2.fill
            && c1.write == c2.write
            ==> c1.id == c2.id
}

/// P2 (Integrity): A committed/cached block is valid & immutable (never private, unique key,
/// pins always point to cached blocks valid in the memory the pinned block lies in: a device
/// block in the device memory it lies in for the pinning group, a host block by being in host
/// memory, where a lent owner alone pins it (P9)); deferred work holds its units until due.
pub open spec fn spec_p2_integrity(s: SpecPoolState) -> bool {
    &&& forall|k1: Key, r1: u8, k2: Key, r2: u8|
        #![trigger s.sessions.cache[(k1, r1)], s.sessions.cache[(k2, r2)]]
        s.sessions.cache.dom().contains((k1, r1))
            && s.sessions.cache.dom().contains((k2, r2))
            && s.sessions.cache[(k1, r1)] == s.sessions.cache[(k2, r2)]
            ==> k1 == k2 && r1 == r2
    &&& forall|k1: Key, k2: Key|
        #![trigger s.sessions.hcache[k1], s.sessions.hcache[k2]]
        s.sessions.hcache.dom().contains(k1)
            && s.sessions.hcache.dom().contains(k2)
            && s.sessions.hcache[k1] == s.sessions.hcache[k2]
            ==> k1 == k2
    &&& forall|k: Key, r: u8|
        #[trigger] s.sessions.cache.dom().contains((k, r)) ==> {
            let u = s.sessions.cache[(k, r)];
            &&& s.units.unit_region.dom().contains(u) && s.units.unit_region[u] == r
            &&& s.units.held.contains(u)
            &&& !s.units.free.contains(u)
            &&& !spec_is_private_table(s, u)
            &&& !spec_is_copy_target(s, u)
            &&& s.units.valid.dom().contains(u) && !s.units.valid[u].is_empty()
        }
    &&& forall|k: Key|
        #[trigger] s.sessions.hcache.dom().contains(k) ==> {
            let u = s.sessions.hcache[k];
            &&& s.units.held.contains(u)
            &&& !s.units.free.contains(u)
            &&& !spec_is_private_table(s, u)
            &&& !spec_is_copy_target(s, u)
            &&& s.units.valid.dom().contains(u)
        }
    &&& forall|o: SpecOwner, c: u8, p: u32|
        #[trigger] s.sessions.table.dom().contains((o, c, p)) ==> match s.sessions.table[(o, c, p)] {
            SpecTableEntry::Shared(u) => {
                &&& spec_is_cached(s, u)
                &&& s.sessions.ogroup.dom().contains(o)
                &&& s.topology.group_memory.dom().contains(s.sessions.ogroup[o])
                // The pinned block lies in `unit_region[u]`: a block of a region that lies in one
                // memory is valid there, whichever group pins it; a block in host memory is
                // pinned by a lent owner, whose blocks an import reads and no step does.
                &&& s.units.valid.dom().contains(u)
                &&& (s.units.valid[u].contains(spec_lies_in(
                    s,
                    s.units.unit_region[u],
                    s.topology.group_memory[s.sessions.ogroup[o]],
                )) || (spec_on_host(s, u) && s.sessions.lent.contains(o)))
            }
            _ => true,
        }
    &&& forall|d: SpecDeferred|
        #[trigger] s.in_flight.deferred.contains(d) ==> {
            forall|u: SpecUnit|
                #[trigger] d.units.contains(u) ==> s.units.held.contains(u) && !s.units.free.contains(u)
        }
}

/// P9 (Host isolation): only a lent owner's table names a block in host memory, so a block a
/// swap moved to host memory (`Request::SwapOut`) is read by imports alone and never by a step.
pub open spec fn spec_p9_host_isolation(s: SpecPoolState) -> bool {
    forall|o: SpecOwner, c: u8, p: u32|
        #[trigger] s.sessions.table.dom().contains((o, c, p)) ==> match s.sessions.table[(o, c, p)] {
            SpecTableEntry::Private(u) | SpecTableEntry::Shared(u) => spec_on_host(s, u) ==> s.sessions.lent.contains(o),
            SpecTableEntry::Empty => true,
        }
}

/// P3 (Conservation): Every unit in a region is in exactly one place — free or held by a live block;
/// units outside a region are neither free nor held.
pub open spec fn spec_p3_conservation(s: SpecPoolState) -> bool {
    &&& s.units.free.subset_of(s.units.member)
    &&& s.units.held.subset_of(s.units.member)
    &&& s.units.free.disjoint(s.units.held)
    &&& s.units.free.union(s.units.held) =~= s.units.member
}

/// P5 (Trial visibility): A trial epoch's keys are visible only to that epoch until commit;
/// an epoch on trial fills no memory of a block another epoch may use.
pub open spec fn spec_p5_trial_visibility(s: SpecPoolState) -> bool {
    &&& forall|k: Key, r: u8|
        #[trigger] s.sessions.cache.dom().contains((k, r))
            && s.sessions.vis_d.dom().contains((k, r))
            && s.sessions.vis_d[(k, r)].is_some()
            ==> {
                let u = s.sessions.cache[(k, r)];
                let maker = s.sessions.vis_d[(k, r)].unwrap();
                &&& forall|o: SpecOwner, cls: u8, pos: u32|
                    #[trigger] s.sessions.table.dom().contains((o, cls, pos))
                        && s.sessions.table[(o, cls, pos)] == SpecTableEntry::Shared(u)
                        ==> s.sessions.owner_epoch.dom().contains(o)
                            && s.sessions.owner_epoch[o] == maker
                &&& forall|cp: SpecCopy|
                    #[trigger] s.in_flight.copies.contains(cp) && cp.read == u ==> cp.epoch == maker
            }
    &&& forall|k: Key|
        #[trigger] s.sessions.hcache.dom().contains(k)
            && s.sessions.vis_h.dom().contains(k)
            && s.sessions.vis_h[k].is_some()
            ==> {
                let u = s.sessions.hcache[k];
                let maker = s.sessions.vis_h[k].unwrap();
                &&& forall|cp: SpecCopy|
                    #[trigger] s.in_flight.copies.contains(cp) && cp.read == u ==> cp.epoch == maker
                &&& forall|t: SpecTask|
                    #[trigger] s.in_flight.tasks.contains(t) && t.kind == SpecTaskKind::Put
                        ==> t.host != Some(u)
            }
    &&& forall|cp: SpecCopy|
        #[trigger] s.in_flight.copies.contains(cp)
            && cp.fill
            && cp.kind == SpecCopyKind::Load
            && cp.key.is_some()
            ==> s.sessions.vis_d.dom().contains((cp.key.unwrap(), cp.write.0))
                && s.sessions.vis_d[(cp.key.unwrap(), cp.write.0)]
                    == spec_made_by(s.sessions.trial, cp.epoch)
    &&& forall|cp: SpecCopy|
        #[trigger] s.in_flight.copies.contains(cp)
            && cp.fill
            && cp.kind == SpecCopyKind::Store
            && cp.key.is_some()
            ==> s.sessions.vis_h.dom().contains(cp.key.unwrap())
                && s.sessions.vis_h[cp.key.unwrap()]
                    == spec_made_by(s.sessions.trial, cp.epoch)
}

/// P6 (Exactness): Capacity word counts match actual free, evictable, and retiring units.
pub open spec fn spec_p6_exactness(s: SpecPoolState) -> bool {
    spec_capacities_match(s)
}

/// P7 (Capacity identity): Per region, `free + held == region capacity`.
pub open spec fn spec_p7_capacity_identity(s: SpecPoolState) -> bool {
    forall|r: u8|
        #[trigger] s.topology.region_cap.dom().contains(r) ==> {
            &&& spec_free_in(s, r).len() + spec_held_in(s, r).len() == s.topology.region_cap[r]
            &&& spec_region_units(s.units.member, r).len() == s.topology.region_cap[r]
        }
}

/// P8 (Copy validity / Location): Every copy/crossing/import reads a block valid in the
/// source memory (or host parts) and writes an isolated private target (or unvalid fill memory).
/// An import reads its lender's blocks wherever they lie, in device memory or, swapped out, in
/// host memory: every unit it reads holds content.
pub open spec fn spec_p8_copy_validity(s: SpecPoolState) -> bool {
    &&& forall|cp: SpecCopy| #[trigger] s.in_flight.copies.contains(cp) ==> {
        &&& s.units.held.contains(cp.read) && !s.units.free.contains(cp.read)
        &&& s.units.held.contains(cp.write) && !s.units.free.contains(cp.write)
        &&& s.topology.group_memory.dom().contains(cp.group)
        &&& s.topology.group_parts.dom().contains(cp.group)
        &&& match cp.kind {
            SpecCopyKind::Clone | SpecCopyKind::Store => {
                &&& s.units.valid.dom().contains(cp.read)
                &&& s.units.valid[cp.read].contains(s.topology.group_memory[cp.group])
            }
            SpecCopyKind::Load | SpecCopyKind::Restore => {
                &&& s.units.valid.dom().contains(cp.read)
                &&& s.topology.group_parts[cp.group].subset_of(s.units.valid[cp.read])
            }
            SpecCopyKind::Save => true,
        }
        &&& if cp.fill {
            match cp.kind {
                SpecCopyKind::Load =>
                    s.units.valid.dom().contains(cp.write)
                        && !s.units.valid[cp.write].contains(s.topology.group_memory[cp.group]),
                SpecCopyKind::Store =>
                    s.units.valid.dom().contains(cp.write)
                        && cp.parts.disjoint(s.units.valid[cp.write]),
                _ => true,
            }
        } else {
            s.units.role.dom().contains(cp.write)
                && s.units.role[cp.write] == SpecRole::CopyTarget(cp.id)
        }
    }
    &&& forall|t: SpecTask| #[trigger] s.in_flight.tasks.contains(t) ==> {
        &&& forall|u: SpecUnit|
            #[trigger] t.units.contains(u) ==> s.units.held.contains(u) && !s.units.free.contains(u)
        &&& match t.kind {
            SpecTaskKind::Import => {
                &&& forall|u: SpecUnit| #[trigger] t.writes.contains(u) ==> {
                    &&& t.units.contains(u)
                    &&& s.units.role.dom().contains(u)
                    &&& s.units.role[u] == SpecRole::TaskTarget(t.id)
                }
                &&& forall|u: SpecUnit|
                    #[trigger] t.units.contains(u) && !t.writes.contains(u) ==> {
                        &&& s.units.valid.dom().contains(u)
                        &&& !s.units.valid[u].is_empty()
                    }
            },
            SpecTaskKind::Prefetch => match t.host {
                Some(h) => s.units.held.contains(h)
                    && !s.units.free.contains(h)
                    && s.units.role.dom().contains(h)
                    && s.units.role[h] == SpecRole::TaskTarget(t.id),
                None => false,
            },
            SpecTaskKind::Put => match t.host {
                Some(h) => s.units.held.contains(h) && !s.units.free.contains(h),
                None => false,
            },
            SpecTaskKind::Replicate => {
                &&& t.owner.is_some()
                &&& t.to.is_some()
                &&& s.sessions.ogroup.dom().contains(t.owner.unwrap())
                &&& s.topology.group_memory.dom().contains(s.sessions.ogroup[t.owner.unwrap()])
                &&& s.topology.group_memory.dom().contains(t.to.unwrap())
                &&& forall|u: SpecUnit| #[trigger] t.writes.contains(u) ==> {
                    &&& t.units.contains(u)
                    &&& s.units.valid.dom().contains(u)
                    &&& s.units.valid[u].contains(
                        s.topology.group_memory[s.sessions.ogroup[t.owner.unwrap()]],
                    )
                    &&& !s.units.valid[u].contains(s.topology.group_memory[t.to.unwrap()])
                }
            },
            _ => true,
        }
    }
}

/// Complete inductive invariant (`IndInv` of `KvInductive.tla`).
pub open spec fn spec_inv(s: SpecPoolState) -> bool {
    // Conservation & membership (P3)
    &&& s.units.free.subset_of(s.units.member)
    &&& s.units.held.subset_of(s.units.member)
    &&& s.units.free.disjoint(s.units.held)
    &&& s.units.free.union(s.units.held) =~= s.units.member
    // Exclusive role assignment per unit (yields P1 & P2 directly!)
    &&& forall|u: SpecUnit| #[trigger] s.units.free.contains(u) ==>
        s.units.role.dom().contains(u) && s.units.role[u] == SpecRole::Free
    &&& forall|u: SpecUnit| #[trigger] s.units.held.contains(u) ==>
        s.units.role.dom().contains(u)
            && s.units.role[u] != SpecRole::Free
            && s.units.role[u] != SpecRole::Outside
    &&& forall|u: SpecUnit| !s.units.member.contains(u) ==>
        !s.units.role.dom().contains(u) || s.units.role[u] == SpecRole::Outside
    // Uniqueness of copy and task ids
    &&& forall|c1: SpecCopy, c2: SpecCopy|
        #[trigger] s.in_flight.copies.contains(c1)
            && #[trigger] s.in_flight.copies.contains(c2)
            && c1.id == c2.id
            ==> c1 == c2
    &&& forall|t1: SpecTask, t2: SpecTask|
        #[trigger] s.in_flight.tasks.contains(t1)
            && #[trigger] s.in_flight.tasks.contains(t2)
            && t1.id == t2.id
            ==> t1 == t2
    // Unattached owners have no group mapping yet
    &&& forall|o: SpecOwner| #[trigger] s.sessions.ogroup.dom().contains(o) ==>
        s.sessions.ostate.dom().contains(o) && s.sessions.ostate[o] != SpecOwnerState::New
    // Slots match role
    &&& forall|o: SpecOwner| #[trigger] s.sessions.oslot.dom().contains(o) ==> {
        let u = s.sessions.oslot[o];
        &&& s.sessions.ostate.dom().contains(o) && s.sessions.ostate[o] == SpecOwnerState::Live
        &&& s.units.held.contains(u)
        &&& s.units.role.dom().contains(u) && s.units.role[u] == SpecRole::Slot(o)
    }
    // Table entries match role and validity
    &&& forall|o: SpecOwner, c: u8, p: u32| #[trigger] s.sessions.table.dom().contains((o, c, p)) ==> {
        match s.sessions.table[(o, c, p)] {
            SpecTableEntry::Empty => true,
            SpecTableEntry::Private(u) => {
                &&& s.sessions.ostate.dom().contains(o)
                    && s.sessions.ostate[o] == SpecOwnerState::Live
                &&& s.units.held.contains(u)
                &&& s.units.role.dom().contains(u) && s.units.role[u] == SpecRole::Private(o, c, p)
            }
            SpecTableEntry::Shared(u) => {
                &&& s.sessions.ostate.dom().contains(o)
                    && s.sessions.ostate[o] == SpecOwnerState::Live
                &&& s.units.held.contains(u)
                &&& s.sessions.ogroup.dom().contains(o)
                &&& s.topology.group_memory.dom().contains(s.sessions.ogroup[o])
                &&& s.units.valid.dom().contains(u)
                &&& s.units.valid[u].contains(spec_lies_in(
                    s,
                    s.units.unit_region[u],
                    s.topology.group_memory[s.sessions.ogroup[o]],
                ))
                &&& exists|k: Key, r: u8|
                    #[trigger] s.sessions.cache.dom().contains((k, r))
                        && s.sessions.cache[(k, r)] == u
                        && s.units.role.dom().contains(u)
                        && s.units.role[u] == SpecRole::Shared(k)
            }
        }
    }
    // Cache entries match role, region, and validity
    &&& forall|k: Key, r: u8| #[trigger] s.sessions.cache.dom().contains((k, r)) ==> {
        let u = s.sessions.cache[(k, r)];
        &&& s.units.unit_region.dom().contains(u) && s.units.unit_region[u] == r
        &&& s.units.held.contains(u)
        &&& s.units.role.dom().contains(u) && s.units.role[u] == SpecRole::Shared(k)
        &&& s.units.valid.dom().contains(u) && !s.units.valid[u].is_empty()
    }
    &&& forall|k: Key| #[trigger] s.sessions.hcache.dom().contains(k) ==> {
        let u = s.sessions.hcache[k];
        &&& s.units.held.contains(u)
        &&& s.units.role.dom().contains(u) && s.units.role[u] == SpecRole::Shared(k)
        &&& s.units.valid.dom().contains(u)
        &&& forall|kk: Key, rr: u8|
            #[trigger] s.sessions.cache.dom().contains((kk, rr)) ==> s.sessions.cache[(kk, rr)] != u
    }
    // Task host handles are always held, and task write units are a subset of held task units
    &&& forall|t: SpecTask|
        #[trigger] s.in_flight.tasks.contains(t) && t.host.is_some()
            ==> s.units.held.contains(t.host.unwrap())
    &&& forall|t: SpecTask| #[trigger] s.in_flight.tasks.contains(t) ==> t.writes.subset_of(t.units)
    // Deferred work holds units
    &&& forall|d: SpecDeferred| #[trigger] s.in_flight.deferred.contains(d) ==> {
        forall|u: SpecUnit| #[trigger] d.units.contains(u) ==> s.units.held.contains(u)
    }
    // Trial visibility (P5)
    &&& spec_p5_trial_visibility(s)
    // Capacity words exactness (P6) and identity (P7)
    &&& spec_p6_exactness(s)
    &&& spec_p7_capacity_identity(s)
    // Copy & task location/isolation (P8)
    &&& spec_p8_copy_validity(s)
    // Host blocks are lent owners' alone (P9)
    &&& spec_p9_host_isolation(s)
}

/// Initial state (`Init` of `KvCore.tla`): all initial region units are free, nothing held/cached.
/// Group and region memories are constants of the configuration.
pub open spec fn spec_init(s: SpecPoolState) -> bool {
    &&& s.units.free =~= s.units.member
    &&& s.units.held =~= Set::empty()
    &&& forall|u: SpecUnit| #[trigger] s.units.member.contains(u) ==>
        s.units.role.dom().contains(u) && s.units.role[u] == SpecRole::Free
    &&& forall|u: SpecUnit| !s.units.member.contains(u) ==>
        !s.units.role.dom().contains(u) || s.units.role[u] == SpecRole::Outside
    &&& s.sessions.ogroup.dom() =~= Set::empty()
    &&& s.sessions.oslot.dom() =~= Set::empty()
    &&& s.sessions.table.dom() =~= Set::empty()
    &&& s.sessions.cache.dom() =~= Set::empty()
    &&& s.sessions.hcache.dom() =~= Set::empty()
    &&& s.in_flight.deferred =~= Set::empty()
    &&& s.in_flight.copies =~= Set::empty()
    &&& s.in_flight.tasks =~= Set::empty()
    &&& forall|r: u8| #[trigger] s.topology.region_cap.dom().contains(r) ==> {
        &&& s.topology.region_cap[r] == spec_region_units(s.units.member, r).len()
        &&& s.topology.cap_free.dom().contains(r)
            && s.topology.cap_free[r] == s.topology.region_cap[r]
        &&& s.topology.cap_evictable.dom().contains(r) && s.topology.cap_evictable[r] == 0
        &&& s.topology.cap_retiring.dom().contains(r) && s.topology.cap_retiring[r] == 0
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
    assert forall|r: u8| #[trigger] s.topology.region_cap.dom().contains(r) implies {
        &&& s.topology.cap_free[r] == spec_free_in(s, r).len()
        &&& s.topology.cap_evictable[r] == spec_evictable_in(s, r).len()
        &&& s.topology.cap_retiring[r] == spec_retired_in(s, r).len()
        &&& spec_free_in(s, r).len() + spec_held_in(s, r).len() == s.topology.region_cap[r]
    } by {
        assert(spec_free_in(s, r) =~= spec_region_units(s.units.member, r));
        assert(spec_held_in(s, r) =~= Set::empty());
        assert(spec_evictable_in(s, r) =~= Set::empty());
        assert(spec_retired_in(s, r) =~= Set::empty());
    };
}

/// Theorem 2: `spec_inv(s) ==> P1 /\ P2 /\ P3 /\ P5 /\ P6 /\ P7 /\ P8 /\ P9`.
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
        spec_p9_host_isolation(s),
{
    assert(spec_p1_isolation(s)) by {
        assert forall|u: SpecUnit| #[trigger] s.units.free.contains(u) implies {
            &&& !spec_is_private_table(s, u)
            &&& !spec_is_pinned(s, u)
            &&& !spec_is_cached(s, u)
            &&& !spec_is_copy_target(s, u)
        } by {
            assert(s.units.role[u] == SpecRole::Free);
            assert(!s.units.held.contains(u));
        };
        assert forall|u: SpecUnit|
            (spec_is_private_table(s, u) || spec_is_copy_target(s, u))
                implies !spec_is_cached(s, u) && !spec_is_pinned(s, u)
        by {
            if spec_is_cached(s, u) {
                assert(exists|k: Key| s.units.role[u] == SpecRole::Shared(k));
            }
            if spec_is_pinned(s, u) {
                let (o, c, p) = choose|o: SpecOwner, c: u8, p: u32|
                    s.sessions.table.dom().contains((o, c, p))
                        && s.sessions.table[(o, c, p)] == SpecTableEntry::Shared(u);
                assert(exists|k: Key| s.units.role[u] == SpecRole::Shared(k));
            }
        };
    };

    assert(spec_p2_integrity(s)) by {
        assert forall|k: Key, r: u8| #[trigger] s.sessions.cache.dom().contains((k, r)) implies {
            let u = s.sessions.cache[(k, r)];
            &&& s.units.unit_region.dom().contains(u) && s.units.unit_region[u] == r
            &&& s.units.held.contains(u)
            &&& !s.units.free.contains(u)
            &&& !spec_is_private_table(s, u)
            &&& !spec_is_copy_target(s, u)
            &&& s.units.valid.dom().contains(u) && !s.units.valid[u].is_empty()
        } by {
            let u = s.sessions.cache[(k, r)];
            assert(s.units.role[u] == SpecRole::Shared(k));
        };
        assert forall|k: Key| #[trigger] s.sessions.hcache.dom().contains(k) implies {
            let u = s.sessions.hcache[k];
            &&& s.units.held.contains(u)
            &&& !s.units.free.contains(u)
            &&& !spec_is_private_table(s, u)
            &&& !spec_is_copy_target(s, u)
            &&& s.units.valid.dom().contains(u)
        } by {
            let u = s.sessions.hcache[k];
            assert(s.units.role[u] == SpecRole::Shared(k));
        };
    };
}

} // verus!
