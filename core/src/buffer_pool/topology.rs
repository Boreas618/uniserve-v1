//! Region/quota lifecycle, session/class/trial tables, and layout/visibility queries.

use vstd::prelude::*;

use crate::collections::DenseMap;
#[cfg(verus_keep_ghost)]
use crate::collections::seq_sum;
#[cfg(verus_keep_ghost)]
use crate::key::Key;
use crate::storage::{Cause, Class, GroupId, Page, Segments};
#[cfg(verus_keep_ghost)]
use crate::storage::{OwnerId, RequestId};

use super::BufferPool;
#[cfg(verus_keep_ghost)]
use super::image::{regions_state, same_state};
#[cfg(verus_keep_ghost)]
use super::invariants::*;
#[cfg(verus_keep_ghost)]
use super::proofs::*;
use super::region::{Region, Run};
use super::types::*;
use super::util;
#[cfg(verus_keep_ghost)]
use super::util::ranges_wf;
use super::util::{sat_add_u64, sat_sub_u32, take_quota_from_high};

verus! {

/// The most memory spaces a pool numbers at once: a region and a dual-arena borrow name their
/// space by a byte. A space's number is reused once the space is retired
/// ([`BufferPool::retire_spaces`]), so the count bounds the spaces in use, not the spaces a
/// long-lived pool ever names.
pub(crate) const SPACES: usize = 256;

/// Every space number fits the byte that names it, and every number has its name, its free quota
/// and its segment table: the three space tables have `spaces` entries, at most [`SPACES`].
/// Opaque, so the proofs that keep the tables' lengths carry it by equal lengths alone; a proof
/// that changes a length reveals it.
#[verifier::opaque]
pub(crate) open spec fn spaces_numbered(spaces: nat, quota: nat, segments: nat) -> bool {
    &&& spaces <= SPACES
    &&& quota == spaces
    &&& segments == spaces
}

/// A sequence with `v` pushed holds exactly what it held and `v`.
proof fn lemma_push_contains_exactly(s: Seq<ClientId>, v: ClientId)
    ensures
        forall|x: ClientId| #[trigger] s.push(v).contains(x) <==> (s.contains(x) || x == v),
{
    assert forall|x: ClientId| #[trigger] s.push(v).contains(x) <==> (s.contains(x) || x == v) by {
        if s.push(v).contains(x) {
            let i = choose|i: int| 0 <= i < s.push(v).len() && s.push(v)[i] == x;
            if i < s.len() {
                assert(s[i] == x);
            }
        }
        if s.contains(x) {
            let i = choose|i: int| 0 <= i < s.len() && s[i] == x;
            assert(s.push(v)[i] == x);
        }
        if x == v {
            assert(s.push(v)[s.len() as int] == v);
        }
    };
}

/// Regions, memory spaces, free quotas, segment tables, open sessions, trial epochs, and per-session
/// classes owned by [`BufferPool`].
pub(crate) struct Topology {
    pub(crate) regions: Vec<Region>,
    /// The names of the memory spaces the sessions stated, by number; an empty name is a number
    /// no space holds (retired, or never named). `quota` and `segments` have one entry per
    /// number, so the three tables always have the same length.
    pub(crate) spaces: Vec<String>,
    /// The memories the sessions stated, by their bit in a block's validity; at most 64.
    pub(crate) memories: Vec<(String, Option<u32>)>,
    /// Per memory space, the sorted disjoint byte ranges in no region: the free quota.
    pub(crate) quota: Vec<Vec<(u64, u64)>>,
    /// Per memory space, its segment table.
    pub(crate) segments: Vec<Segments>,
    /// Peer-space quota ranges `(borrower_region, lender_space, offset, bytes)` borrowed by a
    /// dual-arena region so `(arena_rw, arena_ro)` share one physical budget and return
    /// exact original byte intervals on shrink or close.
    pub(crate) dual_borrowed: Vec<(u8, u8, u64, u64)>,
    /// Units past `reserved` mapped by each open session `(client, region)` for device regions.
    pub(crate) mapped: DenseMap<(ClientId, u8), u32>,
    /// Per session, its classes and which of them holds stored trajectories.
    pub(crate) classes: DenseMap<ClientId, (Vec<Class>, u8)>,
    /// The epoch of each open session.
    pub(crate) sessions: DenseMap<ClientId, u64>,
    /// Per epoch, whether it is on trial; an epoch whose update was rolled back is absent.
    pub(crate) trial: DenseMap<u64, bool>,
    /// The reservations of host region units issued so far ([`Region::reserve`]): the next one
    /// takes the number past it, so no two reservations of the pool's life share a number.
    pub(crate) issued: u64,
    /// The open sessions whose admission is closed (`Request::Admission`), each once: each
    /// attaches no owner until it opens its admission again, so once it holds no owner it has not
    /// lent it runs no step. A pool holds a few sessions, so a list serves.
    pub(crate) admission_closed: Vec<ClientId>,
    /// The open sessions whose negotiated runtime protocol version supports zero-copy
    /// `Completion::Repoint` (`>= crate::storage::REPOINT`). Sessions absent from this list fall
    /// back to R4 private duplicate retention on `Duplicate` commits.
    pub(crate) repoint_sessions: Vec<ClientId>,
    /// The open sessions whose negotiated runtime protocol version distinguishes unused tentative
    /// allocation rollbacks (`Completion::Undone`, `>= crate::storage::UNDONE`) from genuinely
    /// freed held pages (`Completion::Freed`).
    pub(crate) undone_sessions: Vec<ClientId>,
}

impl Topology {
    /// Structural invariant of regions, memory spaces, quotas, sessions, classes, and trial map.
    pub(crate) open spec fn wf(&self) -> bool {
        &&& self.regions@.len() <= 255
        &&& spaces_numbered(self.spaces@.len(), self.quota@.len(), self.segments@.len())
        &&& self.memories@.len() <= Memories::CAPACITY
        &&& forall|i: int| 0 <= i < self.regions@.len() ==>
            (#[trigger] self.regions@[i]).wf(i as u8)
        &&& forall|i: int| 0 <= i < self.quota@.len() ==>
            ranges_wf((#[trigger] self.quota@[i])@)
        &&& self.classes.wf()
        &&& self.sessions.wf()
        &&& self.trial.wf()
        &&& self.mapped.wf()
    }

    pub(crate) fn new() -> (res: Self)
        ensures
            res.wf(),
            res.regions@ == Seq::<Region>::empty(),
            res.spaces@ == Seq::<String>::empty(),
            res.memories@ == Seq::<(String, Option<u32>)>::empty(),
            res.quota@ == Seq::<Vec<(u64, u64)>>::empty(),
            res.segments@ == Seq::<Segments>::empty(),
            res.dual_borrowed@ == Seq::<(u8, u8, u64, u64)>::empty(),
            res.mapped.dom_spec() =~= Set::empty(),
            res.classes.dom_spec() =~= Set::empty(),
            res.sessions.dom_spec() =~= Set::empty(),
            res.sessions.keys_spec() =~= Seq::empty(),
            res.sessions.vals_spec() =~= Seq::empty(),
            res.trial.dom_spec() =~= Set::empty(),
            res.admission_closed@ == Seq::<ClientId>::empty(),
            res.repoint_sessions@ == Seq::<ClientId>::empty(),
            res.undone_sessions@ == Seq::<ClientId>::empty(),
    {
        proof {
            reveal(spaces_numbered);
        }
        Self {
            regions: Vec::new(),
            spaces: Vec::new(),
            memories: Vec::new(),
            quota: Vec::new(),
            segments: Vec::new(),
            dual_borrowed: Vec::new(),
            mapped: DenseMap::new(),
            classes: DenseMap::new(),
            sessions: DenseMap::new(),
            trial: DenseMap::new(),
            issued: 0,
            admission_closed: Vec::new(),
            repoint_sessions: Vec::new(),
            undone_sessions: Vec::new(),
        }
    }

    /// Whether the admission of session `client` is closed.
    pub(crate) fn admission_closed_contains(&self, client: ClientId) -> (res: bool)
        ensures
            res == self.admission_closed@.contains(client),
    {
        let mut i: usize = 0;
        while i < self.admission_closed.len()
            invariant
                0 <= i <= self.admission_closed@.len(),
                forall|j: int| 0 <= j < i ==> self.admission_closed@[j] != client,
            decreases self.admission_closed@.len() - i,
        {
            if self.admission_closed[i] == client {
                proof {
                    assert(self.admission_closed@[i as int] == client);
                }
                return true;
            }
            i = i + 1;
        }
        false
    }

    /// Closes the admission of session `client`.
    pub(crate) fn close_admission(&mut self, client: ClientId)
        ensures
            final(self).admission_closed@.contains(client),
            forall|other: ClientId| other != client ==>
                (final(self).admission_closed@.contains(other)
                    == old(self).admission_closed@.contains(other)),
            final(self).regions == old(self).regions,
            final(self).spaces == old(self).spaces,
            final(self).memories == old(self).memories,
            final(self).quota == old(self).quota,
            final(self).segments == old(self).segments,
            final(self).dual_borrowed == old(self).dual_borrowed,
            final(self).mapped == old(self).mapped,
            final(self).classes == old(self).classes,
            final(self).sessions == old(self).sessions,
            final(self).trial == old(self).trial,
            final(self).issued == old(self).issued,
            final(self).repoint_sessions == old(self).repoint_sessions,
            final(self).undone_sessions == old(self).undone_sessions,
    {
        if !self.admission_closed_contains(client) {
            proof {
                lemma_push_contains_exactly(self.admission_closed@, client);
            }
            self.admission_closed.push(client);
        }
    }

    /// Opens the admission of session `client` again.
    pub(crate) fn open_admission(&mut self, client: ClientId)
        ensures
            !final(self).admission_closed@.contains(client),
            forall|other: ClientId| other != client ==>
                (final(self).admission_closed@.contains(other)
                    == old(self).admission_closed@.contains(other)),
            final(self).regions == old(self).regions,
            final(self).spaces == old(self).spaces,
            final(self).memories == old(self).memories,
            final(self).quota == old(self).quota,
            final(self).segments == old(self).segments,
            final(self).dual_borrowed == old(self).dual_borrowed,
            final(self).mapped == old(self).mapped,
            final(self).classes == old(self).classes,
            final(self).sessions == old(self).sessions,
            final(self).trial == old(self).trial,
            final(self).issued == old(self).issued,
            final(self).repoint_sessions == old(self).repoint_sessions,
            final(self).undone_sessions == old(self).undone_sessions,
    {
        let mut kept: Vec<ClientId> = Vec::new();
        let mut i: usize = 0;
        while i < self.admission_closed.len()
            invariant
                0 <= i <= self.admission_closed@.len(),
                forall|c: ClientId| kept@.contains(c) <==>
                    (c != client && self.admission_closed@.subrange(0, i as int).contains(c)),
            decreases self.admission_closed@.len() - i,
        {
            let c = self.admission_closed[i];
            proof {
                assert(self.admission_closed@.subrange(0, i as int + 1)
                    =~= self.admission_closed@.subrange(0, i as int).push(c));
                lemma_push_contains_exactly(self.admission_closed@.subrange(0, i as int), c);
                lemma_push_contains_exactly(kept@, c);
            }
            if c != client {
                kept.push(c);
            }
            i = i + 1;
        }
        proof {
            assert(self.admission_closed@.subrange(0, self.admission_closed@.len() as int)
                =~= self.admission_closed@);
        }
        self.admission_closed = kept;
    }

    /// Whether session `client` negotiated zero-copy `Completion::Repoint` support.
    pub(crate) fn repoint_supported(&self, client: ClientId) -> (res: bool)
        ensures
            res == self.repoint_sessions@.contains(client),
    {
        let mut i: usize = 0;
        while i < self.repoint_sessions.len()
            invariant
                0 <= i <= self.repoint_sessions@.len(),
                forall|j: int| 0 <= j < i ==> self.repoint_sessions@[j] != client,
            decreases self.repoint_sessions@.len() - i,
        {
            if self.repoint_sessions[i] == client {
                proof {
                    assert(self.repoint_sessions@[i as int] == client);
                }
                return true;
            }
            i = i + 1;
        }
        false
    }

    /// Marks session `client` as supporting zero-copy `Completion::Repoint`.
    pub(crate) fn enable_repoint(&mut self, client: ClientId)
        ensures
            final(self).repoint_sessions@.contains(client),
            forall|other: ClientId| other != client ==>
                (final(self).repoint_sessions@.contains(other)
                    == old(self).repoint_sessions@.contains(other)),
            final(self).regions == old(self).regions,
            final(self).spaces == old(self).spaces,
            final(self).memories == old(self).memories,
            final(self).quota == old(self).quota,
            final(self).segments == old(self).segments,
            final(self).dual_borrowed == old(self).dual_borrowed,
            final(self).mapped == old(self).mapped,
            final(self).classes == old(self).classes,
            final(self).sessions == old(self).sessions,
            final(self).trial == old(self).trial,
            final(self).issued == old(self).issued,
            final(self).admission_closed == old(self).admission_closed,
            final(self).undone_sessions == old(self).undone_sessions,
    {
        if !self.repoint_supported(client) {
            proof {
                lemma_push_contains_exactly(self.repoint_sessions@, client);
            }
            self.repoint_sessions.push(client);
        }
    }

    /// Removes session `client` from `repoint_sessions` on session close.
    pub(crate) fn disable_repoint(&mut self, client: ClientId)
        ensures
            !final(self).repoint_sessions@.contains(client),
            forall|other: ClientId| other != client ==>
                (final(self).repoint_sessions@.contains(other)
                    == old(self).repoint_sessions@.contains(other)),
            final(self).regions == old(self).regions,
            final(self).spaces == old(self).spaces,
            final(self).memories == old(self).memories,
            final(self).quota == old(self).quota,
            final(self).segments == old(self).segments,
            final(self).dual_borrowed == old(self).dual_borrowed,
            final(self).mapped == old(self).mapped,
            final(self).classes == old(self).classes,
            final(self).sessions == old(self).sessions,
            final(self).trial == old(self).trial,
            final(self).issued == old(self).issued,
            final(self).admission_closed == old(self).admission_closed,
            final(self).undone_sessions == old(self).undone_sessions,
    {
        let mut kept: Vec<ClientId> = Vec::new();
        let mut i: usize = 0;
        while i < self.repoint_sessions.len()
            invariant
                0 <= i <= self.repoint_sessions@.len(),
                forall|c: ClientId| kept@.contains(c) <==>
                    (c != client && self.repoint_sessions@.subrange(0, i as int).contains(c)),
            decreases self.repoint_sessions@.len() - i,
        {
            let c = self.repoint_sessions[i];
            proof {
                assert(self.repoint_sessions@.subrange(0, i as int + 1)
                    =~= self.repoint_sessions@.subrange(0, i as int).push(c));
                lemma_push_contains_exactly(self.repoint_sessions@.subrange(0, i as int), c);
                lemma_push_contains_exactly(kept@, c);
            }
            if c != client {
                kept.push(c);
            }
            i = i + 1;
        }
        proof {
            assert(self.repoint_sessions@.subrange(0, self.repoint_sessions@.len() as int)
                =~= self.repoint_sessions@);
        }
        self.repoint_sessions = kept;
    }

    /// Whether session `client` negotiated a protocol version that supports `Completion::Undone`.
    pub(crate) fn undone_supported(&self, client: ClientId) -> (res: bool)
        ensures
            res == self.undone_sessions@.contains(client),
    {
        let mut i: usize = 0;
        while i < self.undone_sessions.len()
            invariant
                0 <= i <= self.undone_sessions@.len(),
                forall|j: int| 0 <= j < i ==> self.undone_sessions@[j] != client,
            decreases self.undone_sessions@.len() - i,
        {
            if self.undone_sessions[i] == client {
                proof {
                    assert(self.undone_sessions@[i as int] == client);
                }
                return true;
            }
            i = i + 1;
        }
        false
    }

    /// Marks session `client` as supporting `Completion::Undone`.
    pub(crate) fn enable_undone(&mut self, client: ClientId)
        ensures
            final(self).undone_sessions@.contains(client),
            forall|other: ClientId| other != client ==>
                (final(self).undone_sessions@.contains(other)
                    == old(self).undone_sessions@.contains(other)),
            final(self).regions == old(self).regions,
            final(self).spaces == old(self).spaces,
            final(self).memories == old(self).memories,
            final(self).quota == old(self).quota,
            final(self).segments == old(self).segments,
            final(self).dual_borrowed == old(self).dual_borrowed,
            final(self).mapped == old(self).mapped,
            final(self).classes == old(self).classes,
            final(self).sessions == old(self).sessions,
            final(self).trial == old(self).trial,
            final(self).issued == old(self).issued,
            final(self).admission_closed == old(self).admission_closed,
            final(self).repoint_sessions == old(self).repoint_sessions,
    {
        if !self.undone_supported(client) {
            proof {
                lemma_push_contains_exactly(self.undone_sessions@, client);
            }
            self.undone_sessions.push(client);
        }
    }

    /// Removes session `client` from `undone_sessions` on session close.
    pub(crate) fn disable_undone(&mut self, client: ClientId)
        ensures
            !final(self).undone_sessions@.contains(client),
            forall|other: ClientId| other != client ==>
                (final(self).undone_sessions@.contains(other)
                    == old(self).undone_sessions@.contains(other)),
            final(self).regions == old(self).regions,
            final(self).spaces == old(self).spaces,
            final(self).memories == old(self).memories,
            final(self).quota == old(self).quota,
            final(self).segments == old(self).segments,
            final(self).dual_borrowed == old(self).dual_borrowed,
            final(self).mapped == old(self).mapped,
            final(self).classes == old(self).classes,
            final(self).sessions == old(self).sessions,
            final(self).trial == old(self).trial,
            final(self).issued == old(self).issued,
            final(self).admission_closed == old(self).admission_closed,
            final(self).repoint_sessions == old(self).repoint_sessions,
    {
        let mut kept: Vec<ClientId> = Vec::new();
        let mut i: usize = 0;
        while i < self.undone_sessions.len()
            invariant
                0 <= i <= self.undone_sessions@.len(),
                forall|c: ClientId| kept@.contains(c) <==>
                    (c != client && self.undone_sessions@.subrange(0, i as int).contains(c)),
            decreases self.undone_sessions@.len() - i,
        {
            let c = self.undone_sessions[i];
            proof {
                assert(self.undone_sessions@.subrange(0, i as int + 1)
                    =~= self.undone_sessions@.subrange(0, i as int).push(c));
                lemma_push_contains_exactly(self.undone_sessions@.subrange(0, i as int), c);
                lemma_push_contains_exactly(kept@, c);
            }
            if c != client {
                kept.push(c);
            }
            i = i + 1;
        }
        proof {
            assert(self.undone_sessions@.subrange(0, self.undone_sessions@.len() as int)
                =~= self.undone_sessions@);
        }
        self.undone_sessions = kept;
    }

    pub(crate) fn classes_find(&self, client: ClientId) -> (res: Option<usize>)
        requires
            self.classes.wf(),
        ensures
            match res {
                Some(idx) => {
                    &&& idx < self.classes.keys_spec().len()
                    &&& self.classes.keys_spec()[idx as int] == client
                },
                None => !self.classes.dom_spec().contains(client),
            },
    {
        self.classes.find(&client)
    }

    pub(crate) fn sessions_find(&self, client: ClientId) -> (res: Option<usize>)
        requires
            self.sessions.wf(),
        ensures
            match res {
                Some(idx) => idx < self.sessions.keys_spec().len()
                    && self.sessions.keys_spec()[idx as int] == client
                    && self.sessions.dom_spec().contains(client),
                None => !self.sessions.dom_spec().contains(client),
            },
    {
        self.sessions.find(&client)
    }

    pub(crate) fn trial_find(&self, epoch: u64) -> (res: Option<usize>)
        requires
            self.trial.wf(),
        ensures
            match res {
                Some(idx) => idx < self.trial.keys_spec().len() && self.trial.keys_spec()[idx as int] == epoch,
                None => !self.trial.dom_spec().contains(epoch),
            },
    {
        self.trial.find(&epoch)
    }

    /// A class of a session (R1).
    pub(crate) fn class(&self, client: ClientId, class: u8) -> Result<&Class, Cause>
        requires
            self.classes.wf(),
    {
        let idx = match self.classes_find(client) {
            Some(i) => i,
            None => return Err(Cause::Class),
        };
        let classes = &self.classes.val_at(idx).0;
        if (class as usize) < classes.len() {
            Ok(&classes[class as usize])
        } else {
            Err(Cause::Class)
        }
    }

    /// The representation the blocks session `client` writes for class `class` hold
    /// ([`Block::encoding`]): the class's content and layout digests, zero for a class the
    /// session does not state.
    pub(crate) fn representation(&self, client: ClientId, class: u8) -> Encoding
        requires
            self.classes.wf(),
    {
        match self.class(client, class) {
            Ok(found) => (found.tensors, found.encoding),
            Err(_) => ([0u8; 32], [0u8; 32]),
        }
    }

    /// Whether a copy made by `maker`, an epoch on trial or none, may be used
    /// by the session (R8).
    pub(crate) fn visible(&self, maker: Option<u64>, client: ClientId) -> (res: bool)
        requires
            self.sessions.wf(),
        ensures
            res <==> spec_visible_client(self.sessions.map_view(), maker, client),
    {
        match maker {
            None => true,
            Some(m) => match self.sessions.find(&client) {
                Some(idx) => {
                    proof {
                        self.sessions.lemma_map_view_at(idx as int);
                    }
                    *self.sessions.val_at(idx) == m
                }
                None => false,
            },
        }
    }

    /// The visibility of a copy that the session's epoch makes: its own while
    /// it is on trial.
    pub(crate) fn made_by(&self, client: ClientId) -> (res: Option<u64>)
        requires
            self.sessions.wf(),
            self.trial.wf(),
        ensures
            res == spec_made_by_client(self.sessions.map_view(), self.trial.map_view(), client),
    {
        let sidx = self.sessions.find(&client)?;
        proof {
            self.sessions.lemma_map_view_at(sidx as int);
        }
        let epoch = *self.sessions.val_at(sidx);
        match self.trial.find(&epoch) {
            Some(tidx) => {
                proof {
                    self.trial.lemma_map_view_at(tidx as int);
                }
                if !*self.trial.val_at(tidx) {
                    None
                } else {
                    Some(epoch)
                }
            }
            None => Some(epoch),
        }
    }

    /// The place of a run of units of its region, as the queue pairs state places: the region's
    /// number as the arena's, in the bytes of one rank's part of its units.
    pub(crate) fn run_page(&self, run: Run) -> Page {
        let part = if (run.region() as usize) < self.regions.len() {
            self.regions[run.region() as usize].part_bytes
        } else {
            0
        };
        Page {
            arena: run.region() as u32,
            offset: util::sat_mul_u64(run.first() as u64, part),
            bytes: util::sat_mul_u64(run.count() as u64, part),
        }
    }

}

impl BufferPool {
    // -------------------------------------------------------------------------
    // Region lifecycle wrappers preserving `BufferPool::inv`
    // -------------------------------------------------------------------------

    /// Grows `region` by up to `count` units from its space's quota.
    pub(crate) fn grow_region_from_quota(&mut self, region: u8, count: u32) -> (grown: u32)
        requires
            old(self).inv(),
        ensures
            final(self).topology.sessions == old(self).topology.sessions,
            final(self).inv(),
            final(self)._ghost_held@ == old(self)._ghost_held@,
            final(self)._ghost_priv@ == old(self)._ghost_priv@,
            final(self)._ghost_commit@ == old(self)._ghost_commit@,
            keeps_outputs(*old(self), *final(self)),
            final(self).workload.now == old(self).workload.now,
            final(self).topology.regions@.len() == old(self).topology.regions@.len(),
            grown <= count,
            (region as int) < old(self).topology.regions@.len() ==>
                final(self).topology.regions@[region as int].units_spec() as int
                    == old(self).topology.regions@[region as int].units_spec() as int + grown as int,
            final(self).workload.groups == old(self).workload.groups,
            final(self).store.blocks@.len() == old(self).store.blocks@.len(),
            forall|b: int| 0 <= b < final(self).store.blocks@.len() ==>
                final(self).store.blocks@[b].is_some() == old(self).store.blocks@[b].is_some(),
    {
        let r_idx = region as usize;
        if r_idx >= self.topology.regions.len() || count == 0 {
            return 0;
        }
        let space = self.topology.regions[r_idx].space as usize;
        let unit_bytes = self.topology.regions[r_idx].unit_bytes;
        let limit = self.topology.regions[r_idx].span().1;
        if space >= self.topology.quota.len() || (unit_bytes > 0 && (limit as u64) > u64::MAX / unit_bytes) {
            return 0;
        }
        proof {
            if unit_bytes > 0 {
                assert((limit as int) * (unit_bytes as int) <= u64::MAX as int) by (nonlinear_arith)
                    requires
                        unit_bytes > 0,
                        (limit as u64) <= u64::MAX / unit_bytes;
            }
        }
        let ghost old_regions = self.topology.regions@;
        let mut ranges: Vec<(u64, u64)> = Vec::new();
        self.topology.quota.set_and_swap(space, &mut ranges);
        let ghost pre_host = *self;
        let grown = self.topology.regions[r_idx].grow_from_quota(count, &mut ranges);
        proof { super::swap::lemma_host_lent_meta(pre_host, *self); }
        self.topology.quota.set_and_swap(space, &mut ranges);
        proof {
            lemma_immutable_partners_wf_frame(old_regions, self.topology.regions@, self.workload.groups.vals_spec(), self.workload.groups.vals_spec());
            assert(self.topology.regions@[r_idx as int].free_set().union(self.topology.regions@[r_idx as int].outside_set())
                =~= old_regions[r_idx as int].free_set().union(old_regions[r_idx as int].outside_set()));
            lemma_regions_covered_same_nonfree(old_regions, self.topology.regions@, self.store.blocks@, r_idx as int);
            assert forall|bid: int| 0 <= bid < self.store.blocks@.len() implies
                match #[trigger] self.store.blocks@[bid] {
                    None => true,
                    Some(b) => b.wf(self.topology.regions@),
                }
            by {
                if let Some(b) = self.store.blocks@[bid] {
                    assert forall|k: int| 0 <= k < b.runs@.len() implies {
                        let br = #[trigger] b.runs@[k];
                        &&& (br.region as int) < self.topology.regions@.len()
                        &&& br.wf(
                            br.region,
                            self.topology.regions@[br.region as int].span_spec().0,
                            self.topology.regions@[br.region as int].span_spec().1,
                        )
                        &&& self.topology.regions@[br.region as int].free_set().disjoint(br.unit_set())
                        &&& self.topology.regions@[br.region as int].outside_set().disjoint(br.unit_set())
                    } by {
                        let br = b.runs@[k];
                        if br.region as int == r_idx as int {
                            assert(old_regions[r_idx as int].free_set().disjoint(br.unit_set()));
                            assert(old_regions[r_idx as int].outside_set().disjoint(br.unit_set()));
                            assert(self.topology.regions@[r_idx as int].free_set().disjoint(br.unit_set())) by {
                                assert forall|u: int| !(self.topology.regions@[r_idx as int].free_set().contains(u) && br.unit_set().contains(u)) by {
                                    if self.topology.regions@[r_idx as int].free_set().contains(u) {
                                        assert(old_regions[r_idx as int].free_set().union(old_regions[r_idx as int].outside_set()).contains(u));
                                    }
                                };
                            };
                            assert(self.topology.regions@[r_idx as int].outside_set().disjoint(br.unit_set())) by {
                                assert forall|u: int| !(self.topology.regions@[r_idx as int].outside_set().contains(u) && br.unit_set().contains(u)) by {
                                    if self.topology.regions@[r_idx as int].outside_set().contains(u) {
                                        assert(old_regions[r_idx as int].free_set().union(old_regions[r_idx as int].outside_set()).contains(u));
                                    }
                                };
                            };
                        }
                    };
                }
            };
        }
        grown
    }

    /// Grows dual-arena region `region` by up to `count` units by borrowing whole units from the
    /// high end of its partner `peer`'s space quota (so sequential low-end growth of `peer` never
    /// collides) and recording exact borrowed intervals in `self.topology.dual_borrowed` for LIFO return.
    pub(crate) fn grow_dual_from_peer(&mut self, region: u8, peer: u8, count: u32) -> (grown: u32)
        requires
            old(self).inv(),
        ensures
            final(self).topology.sessions == old(self).topology.sessions,
            final(self).inv(),
            final(self)._ghost_held@ == old(self)._ghost_held@,
            final(self)._ghost_priv@ == old(self)._ghost_priv@,
            final(self)._ghost_commit@ == old(self)._ghost_commit@,
            keeps_outputs(*old(self), *final(self)),
            final(self).workload.now == old(self).workload.now,
            final(self).topology.regions@.len() == old(self).topology.regions@.len(),
            final(self).workload.groups == old(self).workload.groups,
            final(self).store.blocks@.len() == old(self).store.blocks@.len(),
            forall|b: int| 0 <= b < final(self).store.blocks@.len() ==>
                final(self).store.blocks@[b].is_some() == old(self).store.blocks@[b].is_some(),
            grown <= count,
            (region as int) < old(self).topology.regions@.len() ==>
                final(self).topology.regions@[region as int].units_spec() as int
                    == old(self).topology.regions@[region as int].units_spec() as int + grown as int,
    {
        let r_idx = region as usize;
        let p_idx = peer as usize;
        if r_idx >= self.topology.regions.len() || p_idx >= self.topology.regions.len() || r_idx == p_idx || count == 0 {
            return 0;
        }
        let r_space = self.topology.regions[r_idx].space;
        let p_space = self.topology.regions[p_idx].space;
        let unit_bytes = self.topology.regions[r_idx].unit_bytes;
        let span = self.topology.regions[r_idx].span();
        if r_space == p_space
            || unit_bytes == 0
            || self.topology.regions[p_idx].unit_bytes != unit_bytes
            || (p_space as usize) >= self.topology.quota.len()
            || (span.1 as u64) > u64::MAX / unit_bytes
        {
            return 0;
        }
        let cap_units = sat_sub_u32(sat_sub_u32(span.1, span.0), self.topology.regions[r_idx].units());
        let want = if count < cap_units { count } else { cap_units };
        if want == 0 {
            return 0;
        }
        proof {
            assert((span.1 as int) * (unit_bytes as int) <= u64::MAX as int) by (nonlinear_arith)
                requires
                    unit_bytes > 0,
                    (span.1 as u64) <= u64::MAX / unit_bytes;
        }
        let mut peer_ranges: Vec<(u64, u64)> = Vec::new();
        self.topology.quota.set_and_swap(p_space as usize, &mut peer_ranges);
        let (borrowed, lent) = take_quota_from_high(&mut peer_ranges, unit_bytes, want);
        self.topology.quota.set_and_swap(p_space as usize, &mut peer_ranges);
        if borrowed == 0 {
            return 0;
        }
        let (_, mut temp_quota) = self.topology.regions[r_idx].outside_byte_ranges(borrowed);
        let ghost old_regions = self.topology.regions@;
        let ghost pre_host = *self;
        let grown = self.topology.regions[r_idx].grow_from_quota(borrowed, &mut temp_quota);
        proof { super::swap::lemma_host_lent_meta(pre_host, *self); }
        proof {
            lemma_immutable_partners_wf_frame(old_regions, self.topology.regions@, self.workload.groups.vals_spec(), self.workload.groups.vals_spec());
            assert(self.topology.regions@[r_idx as int].free_set().union(self.topology.regions@[r_idx as int].outside_set())
                =~= old_regions[r_idx as int].free_set().union(old_regions[r_idx as int].outside_set()));
            lemma_regions_covered_same_nonfree(old_regions, self.topology.regions@, self.store.blocks@, r_idx as int);
            assert forall|bid: int| 0 <= bid < self.store.blocks@.len() implies
                match #[trigger] self.store.blocks@[bid] {
                    None => true,
                    Some(b) => b.wf(self.topology.regions@),
                }
            by {
                if let Some(b) = self.store.blocks@[bid] {
                    assert forall|k: int| 0 <= k < b.runs@.len() implies {
                        let br = #[trigger] b.runs@[k];
                        &&& (br.region as int) < self.topology.regions@.len()
                        &&& br.wf(
                            br.region,
                            self.topology.regions@[br.region as int].span_spec().0,
                            self.topology.regions@[br.region as int].span_spec().1,
                        )
                        &&& self.topology.regions@[br.region as int].free_set().disjoint(br.unit_set())
                        &&& self.topology.regions@[br.region as int].outside_set().disjoint(br.unit_set())
                    } by {
                        let br = b.runs@[k];
                        if br.region as int == r_idx as int {
                            assert(old_regions[r_idx as int].free_set().disjoint(br.unit_set()));
                            assert(old_regions[r_idx as int].outside_set().disjoint(br.unit_set()));
                            assert(self.topology.regions@[r_idx as int].free_set().disjoint(br.unit_set())) by {
                                assert forall|u: int| !(self.topology.regions@[r_idx as int].free_set().contains(u) && br.unit_set().contains(u)) by {
                                    if self.topology.regions@[r_idx as int].free_set().contains(u) {
                                        assert(old_regions[r_idx as int].free_set().union(old_regions[r_idx as int].outside_set()).contains(u));
                                    }
                                };
                            };
                            assert(self.topology.regions@[r_idx as int].outside_set().disjoint(br.unit_set())) by {
                                assert forall|u: int| !(self.topology.regions@[r_idx as int].outside_set().contains(u) && br.unit_set().contains(u)) by {
                                    if self.topology.regions@[r_idx as int].outside_set().contains(u) {
                                        assert(old_regions[r_idx as int].free_set().union(old_regions[r_idx as int].outside_set()).contains(u));
                                    }
                                };
                            };
                        }
                    };
                }
            };
        }
        let mut keep_bytes = util::sat_mul_u64(grown as u64, unit_bytes);
        let mut i: usize = 0;
        while i < lent.len()
            invariant
                self.topology.sessions == old(self).topology.sessions,
                self.inv(),
                self._ghost_held@ == old(self)._ghost_held@,
                self._ghost_priv@ == old(self)._ghost_priv@,
                self._ghost_commit@ == old(self)._ghost_commit@,
                keeps_outputs(*old(self), *self),
                self.workload.now == old(self).workload.now,
                self.topology.regions@.len() == old(self).topology.regions@.len(),
                self.topology.regions@[r_idx as int].units_spec() as int
                    == old(self).topology.regions@[r_idx as int].units_spec() as int + grown as int,
                self.workload.groups == old(self).workload.groups,
                self.store.blocks@ == old(self).store.blocks@,
                (p_space as usize) < self.topology.quota@.len(),
                0 <= i <= lent@.len(),
                forall|k: int| 0 <= k < lent@.len() ==> lent@[k].0 as int + lent@[k].1 as int <= u64::MAX as int,
            decreases lent@.len() - i,
        {
            let (off, len) = lent[i];
            if keep_bytes >= len {
                if len > 0 {
                    self.topology.dual_borrowed.push((region, p_space, off, len));
                }
                keep_bytes = keep_bytes - len;
            } else if keep_bytes > 0 {
                // Keep the high slice borrowed and return the unused low slice to `p_space`.
                let ret = len - keep_bytes;
                let kept_off = off + ret;
                self.grant_in_space(p_space as usize, off, ret);
                self.topology.dual_borrowed.push((region, p_space, kept_off, keep_bytes));
                keep_bytes = 0;
            } else if len > 0 {
                self.grant_in_space(p_space as usize, off, len);
            }
            i = i + 1;
        }
        grown
    }

    /// Returns freed byte ranges `left` from shrinking or closing `region`: borrowed bytes return
    /// LIFO (from each borrowed range's low end, matching the partner's sequential growth frontier)
    /// to their original lender space, and any remaining lowest bytes return to `space`.
    fn return_region_left_to_quota(&mut self, region: u8, space: u8, left: Vec<(u64, u64)>)
        requires
            old(self).inv(),
            forall|k: int| 0 <= k < left@.len() ==> left@[k].0 as int + left@[k].1 as int <= u64::MAX as int,
        ensures
            final(self).topology.sessions == old(self).topology.sessions,
            final(self).handoffs.imports == old(self).handoffs.imports,
            final(self).handoffs.imported_sources == old(self).handoffs.imported_sources,
            final(self).inv(),
            final(self)._ghost_held@ == old(self)._ghost_held@,
            final(self)._ghost_priv@ == old(self)._ghost_priv@,
            final(self)._ghost_commit@ == old(self)._ghost_commit@,
            keeps_outputs(*old(self), *final(self)),
            final(self).workload.now == old(self).workload.now,
            final(self).topology.regions@ == old(self).topology.regions@,
            final(self).workload.groups == old(self).workload.groups,
            final(self).workload.owners == old(self).workload.owners,
            final(self).store.cache == old(self).store.cache,
            final(self).workload.copies == old(self).workload.copies,
            final(self).handoffs.borrows == old(self).handoffs.borrows,
            final(self).handoffs.lends == old(self).handoffs.lends,
            final(self).paging.placing == old(self).paging.placing,
            final(self).store.blocks@ == old(self).store.blocks@,
    {
        let mut total_left: u64 = 0;
        let mut li: usize = 0;
        while li < left.len()
            invariant
                0 <= li <= left@.len(),
            decreases left@.len() - li,
        {
            total_left = sat_add_u64(total_left, left[li].1);
            li = li + 1;
        }
        let mut rem_borrow = total_left;
        let mut borrowed_returned: u64 = 0;
        while rem_borrow > 0
            invariant
                self.topology.sessions == old(self).topology.sessions,
                self.handoffs.imports == old(self).handoffs.imports,
                self.handoffs.imported_sources == old(self).handoffs.imported_sources,
                self.inv(),
                self._ghost_held@ == old(self)._ghost_held@,
                self._ghost_priv@ == old(self)._ghost_priv@,
                self._ghost_commit@ == old(self)._ghost_commit@,
                keeps_outputs(*old(self), *self),
                self.workload.now == old(self).workload.now,
                self.topology.regions@ == old(self).topology.regions@,
                self.workload.groups == old(self).workload.groups,
                self.workload.owners == old(self).workload.owners,
                self.store.cache == old(self).store.cache,
                self.workload.copies == old(self).workload.copies,
                self.handoffs.borrows == old(self).handoffs.borrows,
                self.handoffs.lends == old(self).handoffs.lends,
                self.paging.placing == old(self).paging.placing,
                self.store.blocks@ == old(self).store.blocks@,
                borrowed_returned <= total_left,
                rem_borrow == total_left - borrowed_returned,
            decreases rem_borrow, self.topology.dual_borrowed@.len(),
        {
            let mut found: Option<usize> = None;
            let mut idx = self.topology.dual_borrowed.len();
            while idx > 0
                invariant_except_break
                    found.is_none(),
                invariant
                    0 <= idx <= self.topology.dual_borrowed@.len(),
                ensures
                    match found {
                        Some(p) => p < self.topology.dual_borrowed@.len(),
                        None => true,
                    },
                decreases idx,
            {
                idx = idx - 1;
                if self.topology.dual_borrowed[idx].0 == region {
                    found = Some(idx);
                    break;
                }
            }
            let p = match found {
                Some(p) => p,
                None => break,
            };
            let (reg, lender_space, off, len) = self.topology.dual_borrowed[p];
            if len == 0 {
                let _ = self.topology.dual_borrowed.remove(p);
                continue;
            }
            let take = if len <= rem_borrow { len } else { rem_borrow };
            if take == len {
                let _ = self.topology.dual_borrowed.remove(p);
            } else {
                self.topology.dual_borrowed.set(p, (reg, lender_space, sat_add_u64(off, take), len - take));
            }
            if take <= u64::MAX - off {
                self.ensure_space(lender_space);
                self.grant_in_space(lender_space as usize, off, take);
            }
            rem_borrow = rem_borrow - take;
            borrowed_returned = borrowed_returned + take;
        }
        self.ensure_space(space);
        let mut rem_own = total_left - borrowed_returned;
        let mut i: usize = 0;
        while i < left.len() && rem_own > 0
            invariant
                self.topology.sessions == old(self).topology.sessions,
                self.handoffs.imports == old(self).handoffs.imports,
                self.handoffs.imported_sources == old(self).handoffs.imported_sources,
                self.inv(),
                self._ghost_held@ == old(self)._ghost_held@,
                self._ghost_priv@ == old(self)._ghost_priv@,
                self._ghost_commit@ == old(self)._ghost_commit@,
                keeps_outputs(*old(self), *self),
                self.workload.now == old(self).workload.now,
                self.topology.regions@ == old(self).topology.regions@,
                self.workload.groups == old(self).workload.groups,
                self.workload.owners == old(self).workload.owners,
                self.store.cache == old(self).store.cache,
                self.workload.copies == old(self).workload.copies,
                self.handoffs.borrows == old(self).handoffs.borrows,
                self.handoffs.lends == old(self).handoffs.lends,
                self.paging.placing == old(self).paging.placing,
                self.store.blocks@ == old(self).store.blocks@,
                (space as usize) < self.topology.quota@.len(),
                0 <= i <= left@.len(),
                forall|k: int| 0 <= k < left@.len() ==> left@[k].0 as int + left@[k].1 as int <= u64::MAX as int,
            decreases left@.len() - i,
        {
            let (off, len) = left[i];
            let give = if len <= rem_own { len } else { rem_own };
            if give > 0 {
                self.grant_in_space(space as usize, off, give);
            }
            rem_own = rem_own - give;
            i = i + 1;
        }
    }

    /// Shrinks `region` to units below `end`, returning freed byte ranges to its space's quota
    /// (and returning any borrowed dual-arena units LIFO to their lender space).
    pub(crate) fn shrink_region_to_quota(&mut self, region: u8, end: u32)
        requires
            old(self).inv(),
        ensures
            final(self).inv(),
            final(self)._ghost_held@ == old(self)._ghost_held@,
            final(self)._ghost_priv@ == old(self)._ghost_priv@,
            final(self)._ghost_commit@ == old(self)._ghost_commit@,
            keeps_outputs(*old(self), *final(self)),
            final(self).workload.now == old(self).workload.now,
            final(self).topology.regions@.len() == old(self).topology.regions@.len(),
            regions_units_le(old(self).topology.regions@, final(self).topology.regions@),
            final(self).topology.sessions == old(self).topology.sessions,
            final(self).workload.groups == old(self).workload.groups,
            final(self).workload.owners == old(self).workload.owners,
            final(self).workload.copies == old(self).workload.copies,
            final(self).handoffs.borrows == old(self).handoffs.borrows,
            final(self).paging.placing == old(self).paging.placing,
            final(self).store.blocks@ == old(self).store.blocks@,
            final(self).store.blocks@.len() == old(self).store.blocks@.len(),
            forall|b: int| 0 <= b < final(self).store.blocks@.len() ==>
                final(self).store.blocks@[b].is_some() == old(self).store.blocks@[b].is_some(),
    {
        let r_idx = region as usize;
        if r_idx >= self.topology.regions.len() {
            return;
        }
        let space = self.topology.regions[r_idx].space;
        let unit_bytes = self.topology.regions[r_idx].unit_bytes;
        let limit = self.topology.regions[r_idx].span().1;
        if unit_bytes > 0 && (limit as u64) > u64::MAX / unit_bytes {
            return;
        }
        proof {
            if unit_bytes > 0 {
                assert((limit as int) * (unit_bytes as int) <= u64::MAX as int) by (nonlinear_arith)
                    requires
                        unit_bytes > 0,
                        (limit as u64) <= u64::MAX / unit_bytes;
            }
        }
        let ghost old_regions = self.topology.regions@;
        let ghost pre_host = *self;
        let left = self.topology.regions[r_idx].shrink_from(end);
        proof { super::swap::lemma_host_lent_meta(pre_host, *self); }
        proof {
            lemma_immutable_partners_wf_frame(old_regions, self.topology.regions@, self.workload.groups.vals_spec(), self.workload.groups.vals_spec());
            assert(self.topology.regions@[r_idx as int].free_set().union(self.topology.regions@[r_idx as int].outside_set())
                =~= old_regions[r_idx as int].free_set().union(old_regions[r_idx as int].outside_set()));
            lemma_regions_covered_same_nonfree(old_regions, self.topology.regions@, self.store.blocks@, r_idx as int);
            assert forall|bid: int| 0 <= bid < self.store.blocks@.len() implies
                match #[trigger] self.store.blocks@[bid] {
                    None => true,
                    Some(b) => b.wf(self.topology.regions@),
                }
            by {
                if let Some(b) = self.store.blocks@[bid] {
                    assert forall|k: int| 0 <= k < b.runs@.len() implies {
                        let br = #[trigger] b.runs@[k];
                        &&& (br.region as int) < self.topology.regions@.len()
                        &&& br.wf(
                            br.region,
                            self.topology.regions@[br.region as int].span_spec().0,
                            self.topology.regions@[br.region as int].span_spec().1,
                        )
                        &&& self.topology.regions@[br.region as int].free_set().disjoint(br.unit_set())
                        &&& self.topology.regions@[br.region as int].outside_set().disjoint(br.unit_set())
                    } by {
                        let br = b.runs@[k];
                        if br.region as int == r_idx as int {
                            assert(old_regions[r_idx as int].free_set().disjoint(br.unit_set()));
                            assert(old_regions[r_idx as int].outside_set().disjoint(br.unit_set()));
                            assert(self.topology.regions@[r_idx as int].free_set().disjoint(br.unit_set())) by {
                                assert forall|u: int| !(self.topology.regions@[r_idx as int].free_set().contains(u) && br.unit_set().contains(u)) by {
                                    if self.topology.regions@[r_idx as int].free_set().contains(u) {
                                        assert(old_regions[r_idx as int].free_set().union(old_regions[r_idx as int].outside_set()).contains(u));
                                    }
                                };
                            };
                            assert(self.topology.regions@[r_idx as int].outside_set().disjoint(br.unit_set())) by {
                                assert forall|u: int| !(self.topology.regions@[r_idx as int].outside_set().contains(u) && br.unit_set().contains(u)) by {
                                    if self.topology.regions@[r_idx as int].outside_set().contains(u) {
                                        assert(old_regions[r_idx as int].free_set().union(old_regions[r_idx as int].outside_set()).contains(u));
                                    }
                                };
                            };
                        }
                    };
                }
            };
        }
        self.return_region_left_to_quota(region, space, left);
    }

    /// Closes `region` and returns its freed byte ranges to its space's quota (and borrowed
    /// dual-arena units LIFO to their lender space).
    pub(crate) fn close_region_and_return_quota(&mut self, region: u8)
        requires
            old(self).inv(),
        ensures
            final(self).topology.sessions == old(self).topology.sessions,
            final(self).handoffs.imports == old(self).handoffs.imports,
            final(self).handoffs.imported_sources == old(self).handoffs.imported_sources,
            final(self).inv(),
            final(self)._ghost_held@ == old(self)._ghost_held@,
            final(self)._ghost_priv@ == old(self)._ghost_priv@,
            final(self)._ghost_commit@ == old(self)._ghost_commit@,
            keeps_outputs(*old(self), *final(self)),
            final(self).workload.now == old(self).workload.now,
            final(self).topology.regions@.len() == old(self).topology.regions@.len(),
            regions_units_le(old(self).topology.regions@, final(self).topology.regions@),
            final(self).workload.groups == old(self).workload.groups,
            final(self).workload.owners == old(self).workload.owners,
            final(self).store.cache == old(self).store.cache,
            final(self).workload.copies == old(self).workload.copies,
            final(self).handoffs.borrows == old(self).handoffs.borrows,
            final(self).handoffs.lends == old(self).handoffs.lends,
            final(self).paging.placing == old(self).paging.placing,
            final(self).store.blocks@ == old(self).store.blocks@,
    {
        let r_idx = region as usize;
        if r_idx >= self.topology.regions.len() {
            return;
        }
        let space = self.topology.regions[r_idx].space;
        let unit_bytes = self.topology.regions[r_idx].unit_bytes;
        let limit = self.topology.regions[r_idx].span().1;
        if unit_bytes > 0 && (limit as u64) > u64::MAX / unit_bytes {
            return;
        }
        proof {
            if unit_bytes > 0 {
                assert((limit as int) * (unit_bytes as int) <= u64::MAX as int) by (nonlinear_arith)
                    requires
                        unit_bytes > 0,
                        (limit as u64) <= u64::MAX / unit_bytes;
            }
        }
        let ghost old_regions = self.topology.regions@;
        let ghost pre_host = *self;
        let left = self.topology.regions[r_idx].close();
        proof { super::swap::lemma_host_lent_meta(pre_host, *self); }
        proof {
            lemma_immutable_partners_wf_frame(old_regions, self.topology.regions@, self.workload.groups.vals_spec(), self.workload.groups.vals_spec());
            assert(self.topology.regions@[r_idx as int].free_set().union(self.topology.regions@[r_idx as int].outside_set())
                =~= old_regions[r_idx as int].free_set().union(old_regions[r_idx as int].outside_set()));
            lemma_regions_covered_same_nonfree(old_regions, self.topology.regions@, self.store.blocks@, r_idx as int);
            assert forall|bid: int| 0 <= bid < self.store.blocks@.len() implies
                match #[trigger] self.store.blocks@[bid] {
                    None => true,
                    Some(b) => b.wf(self.topology.regions@),
                }
            by {
                if let Some(b) = self.store.blocks@[bid] {
                    assert forall|k: int| 0 <= k < b.runs@.len() implies {
                        let br = #[trigger] b.runs@[k];
                        &&& (br.region as int) < self.topology.regions@.len()
                        &&& br.wf(
                            br.region,
                            self.topology.regions@[br.region as int].span_spec().0,
                            self.topology.regions@[br.region as int].span_spec().1,
                        )
                        &&& self.topology.regions@[br.region as int].free_set().disjoint(br.unit_set())
                        &&& self.topology.regions@[br.region as int].outside_set().disjoint(br.unit_set())
                    } by {
                        let br = b.runs@[k];
                        if br.region as int == r_idx as int {
                            assert(old_regions[r_idx as int].free_set().disjoint(br.unit_set()));
                            assert(old_regions[r_idx as int].outside_set().disjoint(br.unit_set()));
                            assert(self.topology.regions@[r_idx as int].free_set().disjoint(br.unit_set())) by {
                                assert forall|u: int| !(self.topology.regions@[r_idx as int].free_set().contains(u) && br.unit_set().contains(u)) by {
                                    if self.topology.regions@[r_idx as int].free_set().contains(u) {
                                        assert(old_regions[r_idx as int].free_set().union(old_regions[r_idx as int].outside_set()).contains(u));
                                    }
                                };
                            };
                            assert(self.topology.regions@[r_idx as int].outside_set().disjoint(br.unit_set())) by {
                                assert forall|u: int| !(self.topology.regions@[r_idx as int].outside_set().contains(u) && br.unit_set().contains(u)) by {
                                    if self.topology.regions@[r_idx as int].outside_set().contains(u) {
                                        assert(old_regions[r_idx as int].free_set().union(old_regions[r_idx as int].outside_set()).contains(u));
                                    }
                                };
                            };
                        }
                    };
                }
            };
        }
        self.return_region_left_to_quota(region, space, left);
    }

    pub(crate) fn region_reopen(&mut self, idx: usize)
        requires
            old(self).inv(),
            idx < old(self).topology.regions@.len(),
        ensures
            final(self).topology.sessions == old(self).topology.sessions,
            final(self).inv(),
            final(self)._ghost_held@ == old(self)._ghost_held@,
            final(self)._ghost_priv@ == old(self)._ghost_priv@,
            final(self)._ghost_commit@ == old(self)._ghost_commit@,
            keeps_outputs(*old(self), *final(self)),
            final(self).workload.now == old(self).workload.now,
            final(self).topology.regions@.len() == old(self).topology.regions@.len(),
            final(self).workload.groups == old(self).workload.groups,
    {
        let ghost old_regions = self.topology.regions@;
        let ghost pre_host = *self;
        self.topology.regions[idx].reopen();
        proof { super::swap::lemma_host_lent_meta(pre_host, *self); }
        proof {
            lemma_regions_covered_same_nonfree(old_regions, self.topology.regions@, self.store.blocks@, idx as int);
            lemma_immutable_partners_wf_frame(old_regions, self.topology.regions@, self.workload.groups.vals_spec(), self.workload.groups.vals_spec());
        }
    }

    pub(crate) fn recount_all_regions(&mut self)
        requires
            old(self).struct_inv(),
        ensures
            final(self).struct_inv(),
            old(self).refs_balanced() ==> final(self).refs_balanced(),
            regions_covered(old(self).topology.regions@, old(self).store.blocks@)
                ==> regions_covered(final(self).topology.regions@, final(self).store.blocks@),
            old(self).roles_inv() ==> final(self).roles_inv(),
            final(self)._ghost_held@ == old(self)._ghost_held@,
            final(self)._ghost_priv@ == old(self)._ghost_priv@,
            final(self)._ghost_commit@ == old(self)._ghost_commit@,
            same_state(*old(self), *final(self)),
            keeps_outputs(*old(self), *final(self)),
            final(self).workload.now == old(self).workload.now,
            final(self).topology.regions@.len() == old(self).topology.regions@.len(),
            final(self).workload.groups == old(self).workload.groups,
            final(self).store.blocks@ == old(self).store.blocks@,
            final(self).store.cache == old(self).store.cache,
            final(self).workload.owners == old(self).workload.owners,
            final(self).store.holds == old(self).store.holds,
            final(self).handoffs.borrows == old(self).handoffs.borrows,
            final(self).paging.placing == old(self).paging.placing,
            final(self).workload.copies == old(self).workload.copies,
    {
        let mut i: usize = 0;
        while i < self.topology.regions.len()
            invariant
                self.struct_inv(),
                old(self).refs_balanced() ==> self.refs_balanced(),
                regions_covered(old(self).topology.regions@, old(self).store.blocks@)
                    ==> regions_covered(self.topology.regions@, self.store.blocks@),
                old(self).roles_inv() ==> self.roles_inv(),
                self._ghost_held@ == old(self)._ghost_held@,
                self._ghost_priv@ == old(self)._ghost_priv@,
                self._ghost_commit@ == old(self)._ghost_commit@,
                same_state(*old(self), *self),
                keeps_outputs(*old(self), *self),
                self.workload.now == old(self).workload.now,
                self.topology.regions@.len() == old(self).topology.regions@.len(),
                self.workload.groups == old(self).workload.groups,
                self.store.blocks@ == old(self).store.blocks@,
                self.store.cache == old(self).store.cache,
                self.workload.owners == old(self).workload.owners,
                self.store.holds == old(self).store.holds,
                self.handoffs.borrows == old(self).handoffs.borrows,
                self.paging.placing == old(self).paging.placing,
                self.workload.copies == old(self).workload.copies,
                0 <= i <= self.topology.regions@.len(),
            decreases self.topology.regions@.len() - i,
        {
            let ghost prev_regions = self.topology.regions@;
            let ghost pre_host = *self;
            self.topology.regions[i].recount();
            proof {
                if old(self).roles_inv() {
                    super::swap::lemma_host_lent_meta(pre_host, *self);
                }
            }
            proof {
                lemma_immutable_partners_wf_frame(prev_regions, self.topology.regions@, self.workload.groups.vals_spec(), self.workload.groups.vals_spec());
                assert(regions_state(self.topology.regions@) =~= regions_state(old(self).topology.regions@));
                if regions_covered(prev_regions, self.store.blocks@) {
                    lemma_regions_covered_same_nonfree(prev_regions, self.topology.regions@, self.store.blocks@, i as int);
                }
            }
            i = i + 1;
        }
    }

    pub(crate) fn classes_insert(&mut self, client: ClientId, classes: Vec<Class>, trajectory: u8)
        requires
            old(self).inv(),
        ensures
            final(self).topology.sessions == old(self).topology.sessions,
            final(self).inv(),
            final(self)._ghost_held@ == old(self)._ghost_held@,
            final(self)._ghost_priv@ == old(self)._ghost_priv@,
            final(self)._ghost_commit@ == old(self)._ghost_commit@,
            keeps_outputs(*old(self), *final(self)),
            final(self).workload.now == old(self).workload.now,
            final(self).topology.regions@ == old(self).topology.regions@,
            final(self).workload.groups == old(self).workload.groups,
    {
        let _ = self.topology.classes.insert(client, (classes, trajectory));
    }

    pub(crate) fn classes_remove(&mut self, client: ClientId)
        requires
            old(self).inv(),
        ensures
            final(self).inv(),
            final(self)._ghost_held@ == old(self)._ghost_held@,
            final(self)._ghost_priv@ == old(self)._ghost_priv@,
            final(self)._ghost_commit@ == old(self)._ghost_commit@,
            keeps_outputs(*old(self), *final(self)),
            final(self).workload.now == old(self).workload.now,
            final(self).topology.regions@ == old(self).topology.regions@,
            final(self).workload.groups == old(self).workload.groups,
            final(self).topology.sessions == old(self).topology.sessions,
            final(self).paging.placing == old(self).paging.placing,
            final(self).workload.copies == old(self).workload.copies,
    {
        let _ = self.topology.classes.remove(&client);
    }

    pub(crate) fn sessions_insert(&mut self, client: ClientId, epoch: u64)
        requires
            old(self).inv(),
            old(self).topology.trial.dom_spec().contains(epoch),
            !old(self).topology.sessions.dom_spec().contains(client),
        ensures
            final(self).inv(),
            final(self)._ghost_held@ == old(self)._ghost_held@,
            final(self)._ghost_priv@ == old(self)._ghost_priv@,
            final(self)._ghost_commit@ == old(self)._ghost_commit@,
            keeps_outputs(*old(self), *final(self)),
            final(self).workload.now == old(self).workload.now,
            final(self).topology.regions@ == old(self).topology.regions@,
            final(self).workload.groups == old(self).workload.groups,
            final(self).workload.owners == old(self).workload.owners,
            final(self).workload.copies == old(self).workload.copies,
            final(self).handoffs.imports == old(self).handoffs.imports,
            final(self).topology.trial == old(self).topology.trial,
            final(self).topology.sessions.map_view() =~= old(self).topology.sessions.map_view().insert(client, epoch),
    {
        let ghost pre_sessions = self.topology.sessions.map_view();
        let _ = self.topology.sessions.insert(client, epoch);
        proof {
            // A client without a session pins no device copy an epoch on trial made (P5), so its
            // new epoch leaves every pin visible.
            reveal(pins_visible_wf);
            let sm = self.topology.sessions.map_view();
            assert(pre_sessions.dom() =~= old(self).topology.sessions.dom_spec());
            assert forall|k: Key, d: int|
                self.store.cache.map_view().dom().contains(k) && 0 <= d < self.store.cache.map_view()[k].device@.len()
            implies device_pins_visible(self.workload.owners.map_view(), sm, #[trigger] self.store.cache.map_view()[k].device@[d])
            by {
                let copy = self.store.cache.map_view()[k].device@[d];
                assert(device_pins_visible(self.workload.owners.map_view(), pre_sessions, copy));
                assert forall|o: (ClientId, OwnerId)| #[trigger] owner_pins(self.workload.owners.map_view(), o, copy.0)
                    implies spec_visible_client(sm, copy.1, o.0)
                by {
                    assert(spec_visible_client(pre_sessions, copy.1, o.0));
                };
            };
            // Every existing session keeps its epoch, so every load fill stays visible.
            lemma_fills_visible_sessions(self.workload.copies.map_view(), self.store.cache.map_view(), pre_sessions, sm);
            reveal(imported_sources_wf);
            assert forall|i: int| 0 <= i < self.handoffs.imported_sources.keys_spec().len() implies
                imported_entry_wf(
                    #[trigger] self.handoffs.imported_sources.keys_spec()[i],
                    self.handoffs.imported_sources.vals_spec()[i],
                    self.store.blocks@,
                    self.workload.owners.map_view(),
                    sm,
                )
            by {
                let ik = old(self).handoffs.imported_sources.keys_spec()[i];
                let bid = old(self).handoffs.imported_sources.vals_spec()[i];
                assert(imported_entry_wf(ik, bid, self.store.blocks@, self.workload.owners.map_view(), pre_sessions));
                assert(pre_sessions.dom().contains(ik.client));
            };
        }
        proof {
            // An open session stays open.
            assert(self.topology.sessions.map_view().dom() =~= self.topology.sessions.dom_spec());
            assert(old(self).topology.sessions.map_view().dom() =~= old(self).topology.sessions.dom_spec());
            super::lends::lemma_transfers_held(
                old(self).handoffs.transfers,
                old(self).handoffs.borrows,
                old(self).topology.sessions,
            );
            super::lends::lemma_transfers_wf_frame(
                old(self).handoffs.transfers@,
                old(self).handoffs.borrows.dom_spec(),
                old(self).topology.sessions.dom_spec(),
                self.handoffs.borrows.dom_spec(),
                self.topology.sessions.dom_spec(),
            );
            super::lends::lemma_transfers_held(
                self.handoffs.transfers,
                self.handoffs.borrows,
                self.topology.sessions,
            );
        }
    }

    pub(crate) fn sessions_remove(&mut self, client: ClientId)
        requires
            old(self).inv(),
            // No lend is transferred to the session: its transfers ended before it closes.
            forall|i: int| 0 <= i < old(self).handoffs.transfers@.len()
                ==> (#[trigger] old(self).handoffs.transfers@[i]).1.to != client,
            forall|g: GroupId| !old(self).workload.groups.dom_spec().contains((client, g)),
            forall|o: OwnerId| !old(self).workload.owners.dom_spec().contains((client, o)),
            forall|k: ImportSourceKey| old(self).handoffs.imported_sources.dom_spec().contains(k) ==> k.client != client,
            forall|task: (QueueId, RequestId), ci: int|
                old(self).workload.copies.dom_spec().contains(task)
                    && task.0.0 == client
                    && 0 <= ci < old(self).workload.copies.map_view()[task]@.len()
                ==> !is_worker_copy(#[trigger] old(self).workload.copies.map_view()[task]@[ci]),
        ensures
            final(self).inv(),
            final(self)._ghost_held@ == old(self)._ghost_held@,
            final(self)._ghost_priv@ == old(self)._ghost_priv@,
            final(self)._ghost_commit@ == old(self)._ghost_commit@,
            keeps_outputs(*old(self), *final(self)),
            final(self).workload.now == old(self).workload.now,
            final(self).topology.regions@ == old(self).topology.regions@,
            final(self).workload.groups == old(self).workload.groups,
            final(self).workload.owners == old(self).workload.owners,
            final(self).workload.copies == old(self).workload.copies,
            final(self).paging.placing == old(self).paging.placing,
            final(self).handoffs.imports == old(self).handoffs.imports,
            final(self).topology.trial == old(self).topology.trial,
            final(self).topology.sessions.map_view() =~= old(self).topology.sessions.map_view().remove(client),
    {
        let ghost pre = *self;
        let _ = self.topology.sessions.remove(&client);
        proof {
            // Only `sessions` changed: every other conjunct of `inv` is about untouched fields,
            // and `sessions_meta_wf` keeps holding because no group, owner or worker copy of
            // `client` remains to need its session.
            let sm = self.topology.sessions.map_view();
            assert(sm =~= pre.topology.sessions.map_view().remove(client));
            assert(pre.workload.groups.map_view().dom() =~= pre.workload.groups.dom_spec());
            assert(pre.workload.owners.map_view().dom() =~= pre.workload.owners.dom_spec());
            assert(pre.workload.copies.map_view().dom() =~= pre.workload.copies.dom_spec());
            assert forall|c: ClientId| #[trigger] sm.dom().contains(c)
                implies self.topology.trial.map_view().dom().contains(sm[c])
            by {
                assert(pre.topology.sessions.map_view().dom().contains(c));
            };
            assert forall|k: (ClientId, GroupId)| #[trigger] self.workload.groups.map_view().dom().contains(k)
                implies sm.dom().contains(k.0)
            by {
                assert(pre.topology.sessions.map_view().dom().contains(k.0));
                if k.0 == client {
                    assert(!pre.workload.groups.dom_spec().contains((client, k.1)));
                }
            };
            // No owner of `client` remains, so every pin's session is kept (P5).
            reveal(pins_visible_wf);
            assert forall|k: Key, d: int|
                self.store.cache.map_view().dom().contains(k) && 0 <= d < self.store.cache.map_view()[k].device@.len()
            implies device_pins_visible(self.workload.owners.map_view(), sm, #[trigger] self.store.cache.map_view()[k].device@[d])
            by {
                let copy = self.store.cache.map_view()[k].device@[d];
                assert(device_pins_visible(self.workload.owners.map_view(), pre.topology.sessions.map_view(), copy));
                assert forall|o: (ClientId, OwnerId)| #[trigger] owner_pins(self.workload.owners.map_view(), o, copy.0)
                    implies spec_visible_client(sm, copy.1, o.0)
                by {
                    if o.0 == client {
                        assert(!pre.workload.owners.dom_spec().contains((client, o.1)));
                    }
                    assert(spec_visible_client(pre.topology.sessions.map_view(), copy.1, o.0));
                };
            };
            // A load fill is a worker copy and `client` has none, so every task with a load fill
            // keeps its session.
            assert forall|t: (QueueId, RequestId), j: int|
                pre.workload.copies.map_view().dom().contains(t) && 0 <= j < pre.workload.copies.map_view()[t]@.len()
                    && is_load_fill(#[trigger] pre.workload.copies.map_view()[t]@[j])
                    && pre.topology.sessions.map_view().dom().contains(t.0.0)
                implies sm.dom().contains(t.0.0) && sm[t.0.0] == pre.topology.sessions.map_view()[t.0.0]
            by {
                reveal(fills_visible_wf);
                if t.0.0 == client {
                    assert(is_worker_copy(pre.workload.copies.map_view()[t]@[j]));
                }
            };
            lemma_fills_visible_sessions(self.workload.copies.map_view(), self.store.cache.map_view(), pre.topology.sessions.map_view(), sm);
            // Every `imported_sources` entry for `client` was cleared before `sessions_remove`.
            reveal(imported_sources_wf);
            assert forall|i: int| 0 <= i < self.handoffs.imported_sources.keys_spec().len() implies
                imported_entry_wf(
                    #[trigger] self.handoffs.imported_sources.keys_spec()[i],
                    self.handoffs.imported_sources.vals_spec()[i],
                    self.store.blocks@,
                    self.workload.owners.map_view(),
                    sm,
                )
            by {
                self.handoffs.imported_sources.lemma_map_view_at(i);
                let ik = pre.handoffs.imported_sources.keys_spec()[i];
                let bid = pre.handoffs.imported_sources.vals_spec()[i];
                assert(imported_entry_wf(ik, bid, self.store.blocks@, self.workload.owners.map_view(), pre.topology.sessions.map_view()));
                assert(pre.handoffs.imported_sources.dom_spec().contains(ik));
                assert(ik.client != client);
                assert(pre.topology.sessions.map_view().dom().contains(ik.client));
            };
            assert forall|k: (ClientId, OwnerId)| #[trigger] self.workload.owners.map_view().dom().contains(k)
                implies sm.dom().contains(k.0)
            by {
                assert(pre.topology.sessions.map_view().dom().contains(k.0));
                if k.0 == client {
                    assert(!pre.workload.owners.dom_spec().contains((client, k.1)));
                }
            };
            assert forall|task: (QueueId, RequestId), ci: int|
                self.workload.copies.map_view().dom().contains(task)
                    && 0 <= ci < (#[trigger] self.workload.copies.map_view()[task])@.len()
                    && is_worker_copy((#[trigger] self.workload.copies.map_view()[task]@[ci]))
            implies sm.dom().contains(task.0.0)
            by {
                assert(pre.topology.sessions.map_view().dom().contains(task.0.0));
                if task.0.0 == client {
                    assert(!is_worker_copy(pre.workload.copies.map_view()[task]@[ci]));
                }
            };
            assert(sessions_meta_wf(
                self.topology.sessions.map_view(),
                self.topology.trial.map_view(),
                self.workload.groups.map_view(),
                self.workload.owners.map_view(),
                self.workload.copies.map_view(),
                self.handoffs.imports.dom_spec(),
                self._ghost_closing@,
            ));
        }
        proof {
            // Every session a transfer record names is another session, which stays open.
            assert(self.topology.sessions.map_view().dom() =~= self.topology.sessions.dom_spec());
            assert(old(self).topology.sessions.map_view().dom() =~= old(self).topology.sessions.dom_spec());
            assert forall|i: int|
                0 <= i < old(self).handoffs.transfers@.len()
                    && old(self).topology.sessions.dom_spec().contains((#[trigger] old(self).handoffs.transfers@[i]).1.to)
                implies self.topology.sessions.dom_spec().contains(old(self).handoffs.transfers@[i].1.to)
            by {
                assert(old(self).handoffs.transfers@[i].1.to != client);
            };
            super::lends::lemma_transfers_held(
                old(self).handoffs.transfers,
                old(self).handoffs.borrows,
                old(self).topology.sessions,
            );
            super::lends::lemma_transfers_wf_frame(
                old(self).handoffs.transfers@,
                old(self).handoffs.borrows.dom_spec(),
                old(self).topology.sessions.dom_spec(),
                self.handoffs.borrows.dom_spec(),
                self.topology.sessions.dom_spec(),
            );
            super::lends::lemma_transfers_held(
                self.handoffs.transfers,
                self.handoffs.borrows,
                self.topology.sessions,
            );
        }
    }

    /// Spec form of [`Self::memory`].
    pub(crate) open spec fn memory_spec(&self, client: ClientId, group: GroupId) -> Memories {
        if self.workload.groups.dom_spec().contains((client, group)) {
            Memories::one_spec(self.workload.groups.map_view()[(client, group)].memory)
        } else {
            Memories::NONE
        }
    }

    /// A group's device memory.
    pub(crate) fn memory(&self, client: ClientId, group: GroupId) -> (res: Memories)
        requires
            self.workload.groups.wf(),
        ensures
            res == self.memory_spec(client, group),
            self.workload.groups.dom_spec().contains((client, group))
                && memories_indices_wf(self.workload.groups.vals_spec(), self.topology.regions@)
                ==> res.0 != 0,
    {
        match self.workload.groups_find(client, group) {
            Some(idx) => {
                proof {
                    self.workload.groups.lemma_map_view_at(idx as int);
                }
                Memories::one(self.workload.groups.val_at(idx).memory)
            }
            None => Memories::NONE,
        }
    }

    /// Spec form of [`Self::lies_in`].
    pub(crate) open spec fn lies_in_spec(&self, region: u8, own: Memories) -> Memories {
        if (region as int) < self.topology.regions@.len() {
            match self.topology.regions@[region as int].memory_spec() {
                Some(m) => Memories::one_spec(m),
                None => own,
            }
        } else {
            own
        }
    }

    /// The memory in which a block's run in `region` lies, for a group whose
    /// memory is `own`.
    pub(crate) fn lies_in(&self, region: u8, own: Memories) -> (res: Memories)
        ensures
            res == self.lies_in_spec(region, own),
            own.0 != 0 && memories_indices_wf(self.workload.groups.vals_spec(), self.topology.regions@)
                ==> res.0 != 0,
    {
        if (region as usize) < self.topology.regions.len() {
            match self.topology.regions[region as usize].memory() {
                Some(m) => Memories::one(m),
                None => own,
            }
        } else {
            own
        }
    }

    /// The memories in which runs in `regions` lie, for a group whose
    /// memory is `own`.
    pub(crate) fn spread(&self, regions: &[u8], own: Memories) -> Memories {
        let mut all = Memories::NONE;
        let mut i: usize = 0;
        while i < regions.len()
            invariant
                0 <= i <= regions@.len(),
            decreases regions@.len() - i,
        {
            all = all.union(self.lies_in(regions[i], own));
            i = i + 1;
        }
        all
    }

    /// The host parts `written` as a copy's response names them (`Completion::Copy::parts`): a
    /// bit for each host part the group copies the class with, in the order of their hosts'
    /// names and then their part indices, set where `written` holds it.
    pub(crate) fn stated_parts(
        &self,
        client: ClientId,
        group: GroupId,
        class: u8,
        written: Memories,
    ) -> u64
        requires
            self.workload.groups.wf(),
    {
        let mut parts = self.workload.parts(client, group, class).to_vec();
        // Insertion-sort `parts` by `self.topology.memories[part]`.
        let n = parts.len();
        let mut i: usize = 1;
        while i < n
            invariant
                parts@.len() == n,
                1 <= i <= n || n == 0,
            decreases if n > i { n - i } else { 0 },
        {
            let mut j = i;
            while j > 0
                invariant
                    parts@.len() == n,
                    0 <= j <= i < n,
                decreases j,
            {
                let a = parts[j] as usize;
                let b = parts[j - 1] as usize;
                let lt = if a < self.topology.memories.len() && b < self.topology.memories.len() {
                    util::memory_desc_lt(&self.topology.memories[a], &self.topology.memories[b])
                } else {
                    a < b
                };
                if lt {
                    let prev = parts[j - 1];
                    let cur = parts[j];
                    parts.set(j - 1, cur);
                    parts.set(j, prev);
                    j = j - 1;
                } else {
                    break;
                }
            }
            i = i + 1;
        }
        let mut mask: u64 = 0;
        let mut k: usize = 0;
        while k < parts.len() && k < 64
            invariant
                0 <= k <= parts@.len(),
            decreases parts@.len() - k,
        {
            if written.meets(Memories::one(parts[k])) {
                mask = mask | (1u64 << (k as u64));
            }
            k = k + 1;
        }
        mask
    }

    /// R11: whether a group's owners may load or restore a host copy: the session binds `class`
    /// to an open host region containing `host_id`, and `host_id` holds every host part the group
    /// copies the class with.
    pub(crate) fn loadable(
        &self,
        client: ClientId,
        group: GroupId,
        class: u8,
        host_id: BlockId,
    ) -> bool
        requires
            self.workload.groups.wf(),
            self.topology.classes.wf(),
    {
        if self.block_in_closed_region(host_id) {
            return false;
        }
        let host_region = match self.topology.class(client, class) {
            Ok(found) => match found.host {
                Some((region, _)) => region,
                None => return false,
            },
            Err(_) => return false,
        };
        self.store.region(host_id) == host_region
            && self
                .store
                .valid(host_id)
                .holds(self.workload.parts(client, group, class))
    }


}

} // verus!
