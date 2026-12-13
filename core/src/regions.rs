//! `AddressSpace`: which directly addressed regions of one process's device may be unmapped or
//! remapped, and when.
//!
//! A *region* is a range of device addresses an owner of the process maps for itself: a block of
//! a graph pool, a read-only mapping of a retained weight. Captured graphs and operands hold
//! leases of it, and the device runs work that addresses it. The map holds every region the
//! process has mapped and not yet unmapped, with its address range and its state, and grants or
//! refuses each operation an owner asks for before the owner calls the driver:
//!
//! - **address**: a region is mapped only over addresses no region of the map covers, so an
//!   address is given to a new principal only after the region that held it was unmapped, which
//!   in turn requires every lease of it back (below);
//! - **lease**: a region is unmapped only once its owner retired it (it lends no further lease)
//!   and then stated, from the lender's count after the reclaimer returned every lease parked
//!   behind unobserved points, that no lease of it is held ([`RegionInput::Drain`]);
//! - **completion**: the backing of a region is replaced at its addresses (a suspend that gives
//!   the storage back keeping its bytes on the host, the restore that maps storage there again, a
//!   weight rebind that maps another allocation there) only while the region is *quiet*: its
//!   owner stated, from the observed points of every use the device registry holds, that no use
//!   of it is unended, and it issues none until it resumes the region ([`RegionInput::Quiesce`],
//!   [`RegionInput::Resume`]).
//!
//! A refused operation changes nothing, and its owner does not call the driver: a refusal can
//! leak a region, never release one early. The two completions are premises, as every
//! completion the core takes is: the map proves that its grants follow the rules given that a
//! `Drain` means no lease is held and a `Quiesce` means no use is unended, and the backend
//! constructs those inputs only from the evidence their names state. With those meanings the
//! map's grants imply the guards of the device interface's own actions in [`DeviceModel`]
//! (`lemma_unmap_guard`, `lemma_retire_guard`, `lemma_remap_guard`).
//!
//! The map counts no lease and sees no use, so it costs one step per mapping, retirement,
//! unmapping and remapping, none per launch: a lender states its count when asked, and the device
//! registry states its observation.
//!
//! The quota of the GPU stays the Storage Server's (`DeviceStorage`): an owner reserves room
//! there before it asks this map to map, and restates its smaller reservation after the map
//! granted an unmap and the driver unmapped.
//!
//! At verification time, [`AddressSpace::abstraction`] also refines the shared permission ledger
//! model ([`crate::ledger::model`]): every region is drawn from the single [`REGIONS`] quota and
//! lent whole to its backend from `Map` until `Drain` (`Draw` + `Lend`), returned by `Drain`
//! (`Return`), and freed by `Unmap` (`Free`), while in-place state and access transitions
//! (`Quiesce`, `Resume`, `Suspend`, `Restore`, `Rebind`, `Retire`) preserve the ledger state in
//! zero steps (`lemma_step_refines`). From the ledger's isolation and reclamation theorems
//! ([`crate::ledger::theorems`]) this yields directly that a region cannot be unmapped before it
//! has drained (`theorem_regions_no_unmap_before_drain`, `theorem_regions_unmap_requires_drained`)
//! and that a drained region's loan is never live again (`theorem_regions_reclamation`).

use vstd::prelude::*;
#[cfg(verus_keep_ghost)]
use vstd::set_lib::lemma_len_subset;

use crate::collections::FifoQueue;
// The device interface's model and the permission ledger model are named only by the proofs,
// which ordinary builds erase.
#[cfg(verus_keep_ghost)]
use crate::device::{DeviceModel, Mapping, Rule};
use crate::ledger::QuotaId;
#[cfg(verus_keep_ghost)]
use crate::ledger::algebra::{Carrier, big_op, lemma_combine_empty, lemma_combine_insert};
#[cfg(verus_keep_ghost)]
use crate::ledger::model::{
    self, Generation, Holder, LeaseView, Lifetime, Permission, PermissionMode as LedgerAccess,
    Quota, ResourceEntry, ResourceId, ResourceKind, Step as LedgerStep, Value, View as LedgerView,
};
#[cfg(verus_keep_ghost)]
use crate::ledger::theorems as ledger_theorems;
use crate::machine::Machine;

verus! {

/// What device accesses a mapped region permits.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RegionAccess {
    /// Device reads and writes are permitted.
    ReadWrite,
    /// Hardware read-only mapping: device reads are permitted, writes are refused.
    ReadOnly,
    /// Unmapped guard-page VA hole: reserved in the address map to forbid overlapping mappings,
    /// never mapped on the device, and every device access is refused.
    Guard,
}

/// Where a region is in its life.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RegionState {
    /// Mapped; its owner lends leases of it and the device may run work that addresses it.
    Mapped,
    /// Mapped, with no unended use of it, and its owner issues none until it resumes it: its
    /// backing or access protection may be replaced at its addresses.
    Quiet,
    /// Its backing was given back at unchanged addresses, which stay reserved; nothing addresses
    /// it until it is restored.
    Suspended,
    /// Given up by its owner, who lends no further lease of it; still mapped.
    Retiring,
    /// Retired, and no lease of it is held: it may be unmapped.
    Drained,
}

/// One region the map holds: its number, its addresses `[start, end)`, its access permission,
/// and its state.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Region {
    pub id: u64,
    pub start: u64,
    pub end: u64,
    pub access: RegionAccess,
    pub state: RegionState,
}

/// An operation an owner asks the map for.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RegionInput {
    /// Map `bytes` at `start` as a new region with `access`; granted with the region's number.
    Map { start: u64, bytes: u64, access: RegionAccess },
    /// No use of the region is unended, as observed points state, and its owner issues none
    /// until it resumes it.
    Quiesce { region: u64 },
    /// The owner issues work that addresses the region again.
    Resume { region: u64 },
    /// The region's backing is given back at its unchanged addresses.
    Suspend { region: u64 },
    /// Backing is mapped at the suspended region's addresses again.
    Restore { region: u64 },
    /// Another backing or access permission (`ReadWrite` / `ReadOnly`) is bound at the region's
    /// addresses in place of its own while quiet.
    Rebind { region: u64, access: RegionAccess },
    /// The owner gives the region up: it lends no further lease of it.
    Retire { region: u64 },
    /// No lease of the retired region is held, as its lender counts once the reclaimer returned
    /// every lease parked behind a point.
    Drain { region: u64 },
    /// The region is unmapped; its addresses are free for a later mapping.
    Unmap { region: u64 },
}

/// The rule an operation broke.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RegionError {
    /// It names a region the map does not hold.
    Unknown,
    /// A mapping of no bytes, or past the end of the address space.
    Empty,
    /// A mapping over addresses a region holds (address).
    Overlap,
    /// A number past what the map counts.
    Capacity,
    /// An operation the region's state does not permit: an unmap before the region drained
    /// (lease), a remap of a region that is not quiet (completion), a retirement twice.
    State,
}

/// What the map answers.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RegionOutput {
    /// The operation may be carried out; for a mapping, the new region's number.
    Granted { region: u64 },
    /// The operation must not be carried out.
    Refused { rule: RegionError },
}

/// The regions of one process's device; see the module documentation.
pub struct AddressSpace {
    regions: Vec<Region>,
    /// The number the next mapping is given; every region's number is below it.
    next_id: u64,
    outputs: FifoQueue<RegionOutput>,
}

/// Whether two address ranges share no byte.
pub open spec fn disjoint(a: Region, b: Region) -> bool {
    a.end <= b.start || b.end <= a.start
}

/// Whether `regions` hold distinct numbers below `next_id`, non-empty ranges, and pairwise
/// disjoint addresses.
pub open spec fn well_formed(regions: Seq<Region>, next_id: u64) -> bool {
    &&& forall|i: int| 0 <= i < regions.len() ==> regions[i].start < regions[i].end
    &&& forall|i: int| 0 <= i < regions.len() ==> regions[i].id < next_id
    &&& forall|i: int, j: int|
        #![trigger regions[i], regions[j]]
        0 <= i < regions.len() && 0 <= j < regions.len() && i != j ==> regions[i].id
            != regions[j].id && disjoint(regions[i], regions[j])
}

/// Whether `regions` hold no region numbered `id`.
pub open spec fn absent(regions: Seq<Region>, id: u64) -> bool {
    forall|i: int| 0 <= i < regions.len() ==> regions[i].id != id
}

/// The states and access modes an operation on an existing region may start from. Guard holes
/// are never quiesced, suspended, restored or rebound: they only retire, drain and unmap when
/// their owning VA reservation drops.
pub open spec fn permits(input: RegionInput, region: Region) -> bool {
    match input {
        RegionInput::Map { .. } => false,
        RegionInput::Quiesce { .. } => region.state == RegionState::Mapped
            && region.access != RegionAccess::Guard,
        RegionInput::Resume { .. } => region.state == RegionState::Quiet
            && region.access != RegionAccess::Guard,
        RegionInput::Suspend { .. } => region.state == RegionState::Quiet
            && region.access != RegionAccess::Guard,
        RegionInput::Restore { .. } => region.state == RegionState::Suspended
            && region.access != RegionAccess::Guard,
        RegionInput::Rebind { access, .. } => region.state == RegionState::Quiet
            && region.access != RegionAccess::Guard && access != RegionAccess::Guard,
        RegionInput::Retire { .. } => region.state == RegionState::Mapped
            || region.state == RegionState::Quiet || region.state == RegionState::Suspended,
        RegionInput::Drain { .. } => region.state == RegionState::Retiring,
        RegionInput::Unmap { .. } => region.state == RegionState::Drained,
    }
}

/// The state an operation on an existing region leaves it in (an unmap removes it).
pub open spec fn target(input: RegionInput, state: RegionState) -> RegionState {
    match input {
        RegionInput::Quiesce { .. } => RegionState::Quiet,
        RegionInput::Resume { .. } => RegionState::Mapped,
        RegionInput::Suspend { .. } => RegionState::Suspended,
        RegionInput::Restore { .. } => RegionState::Quiet,
        RegionInput::Rebind { .. } => RegionState::Quiet,
        RegionInput::Retire { .. } => RegionState::Retiring,
        RegionInput::Drain { .. } => RegionState::Drained,
        _ => state,
    }
}

/// The access permission an operation on an existing region leaves it with.
pub open spec fn target_access(input: RegionInput, access: RegionAccess) -> RegionAccess {
    match input {
        RegionInput::Rebind { access: next, .. } => next,
        _ => access,
    }
}

impl AddressSpace {
    pub closed spec fn spec_regions(&self) -> Seq<Region> {
        self.regions@
    }

    pub closed spec fn spec_next_id(&self) -> u64 {
        self.next_id
    }

    pub closed spec fn spec_outputs(&self) -> Seq<RegionOutput> {
        self.outputs.view()
    }

    pub closed spec fn spec_outputs_wf(&self) -> bool {
        self.outputs.wf()
    }

    /// A refused operation: nothing changes but the refusal it answers.
    pub open spec fn spec_refused(pre: AddressSpace, post: AddressSpace, rule: RegionError) -> bool {
        &&& post.spec_regions() == pre.spec_regions()
        &&& post.spec_next_id() == pre.spec_next_id()
        &&& post.spec_outputs() == pre.spec_outputs().push(RegionOutput::Refused { rule })
    }

    /// `Map(start, bytes, access)`: refused unless the range is non-empty, ends inside the address
    /// space and meets no region; granted, it is a new region numbered `next_id` with `access`.
    pub open spec fn spec_map(
        pre: AddressSpace,
        post: AddressSpace,
        start: u64,
        bytes: u64,
        access: RegionAccess,
    ) -> bool {
        let fresh = Region {
            id: pre.spec_next_id(),
            start,
            end: (start + bytes) as u64,
            access,
            state: RegionState::Mapped,
        };
        if bytes == 0 || start > u64::MAX - bytes {
            Self::spec_refused(pre, post, RegionError::Empty)
        } else if pre.spec_next_id() == u64::MAX {
            Self::spec_refused(pre, post, RegionError::Capacity)
        } else if exists|i: int|
            0 <= i < pre.spec_regions().len() && !disjoint(pre.spec_regions()[i], fresh) {
            Self::spec_refused(pre, post, RegionError::Overlap)
        } else {
            &&& post.spec_regions() == pre.spec_regions().push(fresh)
            &&& post.spec_next_id() == pre.spec_next_id() + 1
            &&& post.spec_outputs() == pre.spec_outputs().push(
                RegionOutput::Granted { region: fresh.id },
            )
        }
    }

    /// An operation on region `id`: refused when the map holds no such region or its state or
    /// access does not permit the operation; granted, the region moves to its target state and
    /// access, or is removed by an unmap.
    pub open spec fn spec_change(pre: AddressSpace, post: AddressSpace, input: RegionInput, id: u64) -> bool {
        if absent(pre.spec_regions(), id) {
            Self::spec_refused(pre, post, RegionError::Unknown)
        } else {
            exists|i: int|
                0 <= i < pre.spec_regions().len() && pre.spec_regions()[i].id == id && {
                    let region = pre.spec_regions()[i];
                    if !permits(input, region) {
                        Self::spec_refused(pre, post, RegionError::State)
                    } else {
                        &&& post.spec_regions() == match input {
                            RegionInput::Unmap { .. } => pre.spec_regions().remove(i),
                            _ => pre.spec_regions().update(
                                i,
                                Region {
                                    state: target(input, region.state),
                                    access: target_access(input, region.access),
                                    ..region
                                },
                            ),
                        }
                        &&& post.spec_next_id() == pre.spec_next_id()
                        &&& post.spec_outputs() == pre.spec_outputs().push(
                            RegionOutput::Granted { region: id },
                        )
                    }
                }
        }
    }

    /// The region an operation names; `None` for a mapping.
    pub open spec fn named(input: RegionInput) -> Option<u64> {
        match input {
            RegionInput::Map { .. } => None,
            RegionInput::Quiesce { region } => Some(region),
            RegionInput::Resume { region } => Some(region),
            RegionInput::Suspend { region } => Some(region),
            RegionInput::Restore { region } => Some(region),
            RegionInput::Rebind { region, .. } => Some(region),
            RegionInput::Retire { region } => Some(region),
            RegionInput::Drain { region } => Some(region),
            RegionInput::Unmap { region } => Some(region),
        }
    }

    /// An empty map.
    pub fn new() -> (res: Self)
        ensures
            res.inv(),
            res.spec_regions().len() == 0,
            res.spec_next_id() == 0,
            res.spec_outputs().len() == 0,
    {
        AddressSpace { regions: Vec::new(), next_id: 0, outputs: FifoQueue::new() }
    }

    /// The position of region `id`, when the map holds it.
    fn position(&self, id: u64) -> (res: Option<usize>)
        requires
            self.inv(),
        ensures
            match res {
                Some(i) => i < self.spec_regions().len() && self.spec_regions()[i as int].id == id,
                None => absent(self.spec_regions(), id),
            },
    {
        let mut i: usize = 0;
        while i < self.regions.len()
            invariant
                i <= self.regions@.len(),
                forall|k: int| 0 <= k < i ==> self.regions@[k].id != id,
            decreases self.regions@.len() - i,
        {
            if self.regions[i].id == id {
                return Some(i);
            }
            i = i + 1;
        }
        None
    }

    /// Whether `fresh` meets no region of the map.
    fn meets_none(&self, fresh: Region) -> (res: bool)
        ensures
            res == forall|i: int| 0 <= i < self.spec_regions().len() ==> disjoint(self.spec_regions()[i], fresh),
    {
        let mut i: usize = 0;
        while i < self.regions.len()
            invariant
                i <= self.regions@.len(),
                forall|k: int| 0 <= k < i ==> disjoint(self.regions@[k], fresh),
            decreases self.regions@.len() - i,
        {
            let region = self.regions[i];
            assert(region == self.spec_regions()[i as int]);
            if !(region.end <= fresh.start || fresh.end <= region.start) {
                assert(!disjoint(self.spec_regions()[i as int], fresh));
                return false;
            }
            i = i + 1;
        }
        true
    }

    fn map(&mut self, start: u64, bytes: u64, access: RegionAccess)
        requires
            old(self).inv(),
        ensures
            final(self).inv(),
            Self::spec_map(*old(self), *final(self), start, bytes, access),
    {
        if bytes == 0 || start > u64::MAX - bytes {
            self.outputs.push_back(RegionOutput::Refused { rule: RegionError::Empty });
            return;
        }
        if self.next_id == u64::MAX {
            self.outputs.push_back(RegionOutput::Refused { rule: RegionError::Capacity });
            return;
        }
        let fresh = Region {
            id: self.next_id,
            start,
            end: start + bytes,
            access,
            state: RegionState::Mapped,
        };
        if !self.meets_none(fresh) {
            self.outputs.push_back(RegionOutput::Refused { rule: RegionError::Overlap });
            return;
        }

        let ghost before = self.regions@;
        let ghost next = self.next_id;
        proof {
            assert(well_formed(before, next));
            assert(forall|k: int| 0 <= k < before.len() ==> disjoint(before[k], fresh));
        }
        self.regions.push(fresh);
        self.next_id = self.next_id + 1;
        self.outputs.push_back(RegionOutput::Granted { region: fresh.id });

        proof {
            let after = self.regions@;
            assert(after == before.push(fresh));
            assert forall|i: int, j: int|
                0 <= i < after.len() && 0 <= j < after.len() && i != j implies after[i].id
                    != after[j].id && disjoint(after[i], after[j]) by {
                if i < before.len() && j < before.len() {
                    assert(after[i] == before[i] && after[j] == before[j]);
                    assert(before[i].id != before[j].id && disjoint(before[i], before[j]));
                } else if i < before.len() {
                    assert(j == before.len());
                    assert(after[i] == before[i] && after[j] == fresh);
                    assert(before[i].id < next && disjoint(before[i], fresh));
                } else {
                    assert(i == before.len() && j < before.len());
                    assert(after[j] == before[j] && after[i] == fresh);
                    assert(before[j].id < next && disjoint(before[j], fresh));
                }
            }
            assert forall|i: int| 0 <= i < after.len() implies after[i].id < self.next_id by {
                if i < before.len() {
                    assert(after[i] == before[i]);
                }
            }
            assert forall|i: int| 0 <= i < after.len() implies after[i].start < after[i].end by {
                if i < before.len() {
                    assert(after[i] == before[i]);
                }
            }
        }
    }

    fn change(&mut self, input: RegionInput, id: u64)
        requires
            old(self).inv(),
            Self::named(input) == Some(id),
        ensures
            final(self).inv(),
            Self::spec_change(*old(self), *final(self), input, id),
    {
        let Some(i) = self.position(id) else {
            self.outputs.push_back(RegionOutput::Refused { rule: RegionError::Unknown });
            return;
        };
        let region = self.regions[i];
        let state = region.state;
        let is_guard = matches!(region.access, RegionAccess::Guard);
        let permitted = match input {
            RegionInput::Map { .. } => false,
            RegionInput::Quiesce { .. } => matches!(state, RegionState::Mapped) && !is_guard,
            RegionInput::Resume { .. } => matches!(state, RegionState::Quiet) && !is_guard,
            RegionInput::Suspend { .. } => matches!(state, RegionState::Quiet) && !is_guard,
            RegionInput::Restore { .. } => matches!(state, RegionState::Suspended) && !is_guard,
            RegionInput::Rebind { access, .. } => matches!(state, RegionState::Quiet)
                && !is_guard
                && !matches!(access, RegionAccess::Guard),
            RegionInput::Retire { .. } => matches!(
                state,
                RegionState::Mapped | RegionState::Quiet | RegionState::Suspended
            ),
            RegionInput::Drain { .. } => matches!(state, RegionState::Retiring),
            RegionInput::Unmap { .. } => matches!(state, RegionState::Drained),
        };
        let ghost pre = *old(self);
        assert(region == pre.spec_regions()[i as int]);
        assert(permitted == permits(input, region));
        assert(!absent(pre.spec_regions(), id));
        if !permitted {
            self.outputs.push_back(RegionOutput::Refused { rule: RegionError::State });
            assert(Self::spec_refused(pre, *self, RegionError::State));
            assert(0 <= i < pre.spec_regions().len() && pre.spec_regions()[i as int].id == id && !permits(input, pre.spec_regions()[i as int]));
            return;
        }

        let ghost before = self.regions@;
        proof {
            assert(before == pre.spec_regions());
            assert(well_formed(before, pre.spec_next_id()));
        }
        match input {
            RegionInput::Unmap { .. } => {
                self.regions.remove(i);
                proof {
                    let after = self.regions@;
                    assert(after == before.remove(i as int));
                    // Every region after the removal is one before it, at its index or one past.
                    assert forall|a: int| 0 <= a < after.len() implies after[a] == before[if a
                        < i { a } else { a + 1 }] by {}
                    assert forall|a: int, b: int|
                        0 <= a < after.len() && 0 <= b < after.len() && a != b implies after[a].id
                            != after[b].id && disjoint(after[a], after[b]) by {
                        let a0 = if a < i { a } else { a + 1 };
                        let b0 = if b < i { b } else { b + 1 };
                        assert(after[a] == before[a0] && after[b] == before[b0] && a0 != b0);
                        assert(before[a0].id != before[b0].id && disjoint(before[a0], before[b0]));
                    }
                    assert forall|a: int| 0 <= a < after.len() implies after[a].id < self.next_id
                        && after[a].start < after[a].end by {
                        let a0 = if a < i { a } else { a + 1 };
                        assert(after[a] == before[a0]);
                    }
                }
            },
            _ => {
                let state = match input {
                    RegionInput::Quiesce { .. } => RegionState::Quiet,
                    RegionInput::Resume { .. } => RegionState::Mapped,
                    RegionInput::Suspend { .. } => RegionState::Suspended,
                    RegionInput::Restore { .. } => RegionState::Quiet,
                    RegionInput::Rebind { .. } => RegionState::Quiet,
                    RegionInput::Retire { .. } => RegionState::Retiring,
                    RegionInput::Drain { .. } => RegionState::Drained,
                    _ => region.state,
                };
                let access = match input {
                    RegionInput::Rebind { access: next, .. } => next,
                    _ => region.access,
                };
                assert(state == target(input, region.state));
                assert(access == target_access(input, region.access));
                self.regions.set(i, Region { state, access, ..region });
                proof {
                    let after = self.regions@;
                    assert(after == before.update(i as int, Region { state, access, ..region }));
                    assert forall|a: int, b: int|
                        0 <= a < after.len() && 0 <= b < after.len() && a != b implies after[a].id
                            != after[b].id && disjoint(after[a], after[b]) by {
                        assert(after[a].id == before[a].id && after[a].start == before[a].start
                            && after[a].end == before[a].end);
                        assert(after[b].id == before[b].id && after[b].start == before[b].start
                            && after[b].end == before[b].end);
                        assert(before[a].id != before[b].id && disjoint(before[a], before[b]));
                    }
                    assert forall|a: int| 0 <= a < after.len() implies after[a].id < self.next_id
                        && after[a].start < after[a].end by {
                        assert(after[a].id == before[a].id && after[a].start == before[a].start
                            && after[a].end == before[a].end);
                    }
                }
            },
        }
        self.outputs.push_back(RegionOutput::Granted { region: id });
        proof {
            assert(self.spec_next_id() == pre.spec_next_id());
            assert(self.spec_outputs() == pre.spec_outputs().push(RegionOutput::Granted { region: id }));
            assert(self.spec_regions() == match input {
                RegionInput::Unmap { .. } => pre.spec_regions().remove(i as int),
                _ => pre.spec_regions().update(
                    i as int,
                    Region {
                        state: target(input, region.state),
                        access: target_access(input, region.access),
                        ..region
                    },
                ),
            });
        }
    }

    /// The region numbered `id`, when the map holds it.
    pub fn region(&self, id: u64) -> (res: Option<Region>)
        requires
            self.inv(),
    {
        match self.position(id) {
            Some(i) => Some(self.regions[i]),
            None => None,
        }
    }

    /// The unique region containing `address` (`start <= address < end`), when the map holds one.
    pub fn find_address(&self, address: u64) -> (res: Option<Region>)
        requires
            self.inv(),
        ensures
            match res {
                Some(r) => exists|i: int|
                    0 <= i < self.spec_regions().len()
                        && self.spec_regions()[i] == r
                        && r.start <= address
                        && address < r.end,
                None => forall|i: int|
                    0 <= i < self.spec_regions().len() ==>
                        !(self.spec_regions()[i].start <= address && address < self.spec_regions()[i].end),
            },
    {
        let mut i: usize = 0;
        while i < self.regions.len()
            invariant
                i <= self.regions@.len(),
                forall|k: int| 0 <= k < i ==>
                    !(self.regions@[k].start <= address && address < self.regions@[k].end),
            decreases self.regions@.len() - i,
        {
            let region = self.regions[i];
            if region.start <= address && address < region.end {
                proof {
                    assert(self.spec_regions()[i as int] == region);
                }
                return Some(region);
            }
            i = i + 1;
        }
        None
    }

    /// How many regions the map holds.
    pub fn len(&self) -> usize {
        self.regions.len()
    }

    /// Whether the map holds no region.
    pub fn is_empty(&self) -> bool {
        self.regions.len() == 0
    }
}

impl Default for AddressSpace {
    fn default() -> Self {
        Self::new()
    }
}

impl Machine for AddressSpace {
    type Input = RegionInput;

    type Output = RegionOutput;

    open spec fn inv(&self) -> bool {
        well_formed(self.spec_regions(), self.spec_next_id()) && self.spec_outputs_wf()
    }

    open spec fn spec_step(pre: AddressSpace, post: AddressSpace, input: RegionInput) -> bool {
        match input {
            RegionInput::Map { start, bytes, access } => Self::spec_map(pre, post, start, bytes, access),
            _ => match Self::named(input) {
                Some(id) => Self::spec_change(pre, post, input, id),
                None => false,
            },
        }
    }

    fn take(&mut self, input: RegionInput) {
        match input {
            RegionInput::Map { start, bytes, access } => self.map(start, bytes, access),
            RegionInput::Quiesce { region } => self.change(input, region),
            RegionInput::Resume { region } => self.change(input, region),
            RegionInput::Suspend { region } => self.change(input, region),
            RegionInput::Restore { region } => self.change(input, region),
            RegionInput::Rebind { region, .. } => self.change(input, region),
            RegionInput::Retire { region } => self.change(input, region),
            RegionInput::Drain { region } => self.change(input, region),
            RegionInput::Unmap { region } => self.change(input, region),
        }
    }

    fn next(&mut self) -> Option<RegionOutput> {
        self.outputs.pop_front()
    }
}

/// The meaning of the map's states, access permissions, and completions in the device interface's
/// model: region `r` of `map` is device range `range(r.id)` of `device`, a directly addressed
/// range matching `r.access` (`ReadOnly` -> `read_only`, `Guard` -> `guard`). Guard regions stay
/// permanently unmapped (`Mapping::Free`) on the device; non-guard regions are held mapped while
/// `Mapped`, `Quiet` or `Suspended`, and given up once `Retiring` or `Drained`, with no live
/// lease when `Drained` and no unended use when `Quiet` or `Suspended`.
pub open spec fn abstracts(map: AddressSpace, device: DeviceModel, range: spec_fn(u64) -> usize) -> bool {
    forall|i: int|
        #![trigger map.spec_regions()[i]]
        0 <= i < map.spec_regions().len() ==> {
            let region = map.spec_regions()[i];
            let x = range(region.id);
            &&& x < device.spec_ranges().len()
            &&& device.spec_ranges()[x as int].direct
            &&& device.spec_ranges()[x as int].read_only == (region.access == RegionAccess::ReadOnly)
            &&& device.spec_ranges()[x as int].guard == (region.access == RegionAccess::Guard)
            &&& region.access == RegionAccess::Guard ==> device.spec_ranges()[x as int].mapping == Mapping::Free
            &&& region.access != RegionAccess::Guard ==> {
                &&& (region.state == RegionState::Mapped || region.state == RegionState::Quiet
                    || region.state == RegionState::Suspended) ==> device.spec_ranges()[x as int].mapping
                    == Mapping::Owned
                &&& (region.state == RegionState::Retiring || region.state == RegionState::Drained)
                    ==> device.spec_ranges()[x as int].mapping == Mapping::Retiring
                &&& region.state == RegionState::Drained ==> forall|l: int|
                    0 <= l < device.spec_leases().len() && device.spec_leases()[l].range == x
                        ==> !device.spec_leases()[l].live
                &&& (region.state == RegionState::Quiet || region.state == RegionState::Suspended)
                    ==> forall|u: int|
                    0 <= u < device.spec_uses().len() && device.spec_uses()[u].range == x
                        ==> device.spec_ended(u)
            }
        }
}

/// The region of `map` numbered `id` is at index `i`, in a state and access mode that permit `input`.
pub open spec fn granted_at(map: AddressSpace, input: RegionInput, id: u64, i: int) -> bool {
    &&& 0 <= i < map.spec_regions().len()
    &&& map.spec_regions()[i].id == id
    &&& permits(input, map.spec_regions()[i])
}

/// An unmap the map grants for a mapped (non-guard) region is one the device interface's model
/// takes: the range was given up and no lease of it is live.
pub proof fn lemma_unmap_guard(
    map: AddressSpace,
    device: DeviceModel,
    range: spec_fn(u64) -> usize,
    id: u64,
    i: int,
)
    requires
        abstracts(map, device, range),
        granted_at(map, RegionInput::Unmap { region: id }, id, i),
        map.spec_regions()[i].access != RegionAccess::Guard,
    ensures
        device.spec_unmap_refusal(range(id)).is_none(),
{
    let _ = map.spec_regions()[i];
}

/// A retirement the map grants for a mapped (non-guard) region is a release the device interface's
/// model takes: the owner holds the range mapped.
pub proof fn lemma_retire_guard(
    map: AddressSpace,
    device: DeviceModel,
    range: spec_fn(u64) -> usize,
    id: u64,
    i: int,
)
    requires
        abstracts(map, device, range),
        granted_at(map, RegionInput::Retire { region: id }, id, i),
        map.spec_regions()[i].access != RegionAccess::Guard,
    ensures
        device.spec_release_refusal(range(id)).is_none(),
{
    let _ = map.spec_regions()[i];
}

/// A suspension, restoration or rebinding the map grants is a remap the device interface's model
/// takes: the owner holds the range mapped and no use of it is unended.
pub proof fn lemma_remap_guard(
    map: AddressSpace,
    device: DeviceModel,
    range: spec_fn(u64) -> usize,
    input: RegionInput,
    id: u64,
    i: int,
)
    requires
        abstracts(map, device, range),
        input == (RegionInput::Suspend { region: id })
            || input == (RegionInput::Restore { region: id })
            || matches!(input, RegionInput::Rebind { region, .. } if region == id),
        granted_at(map, input, id, i),
    ensures
        device.spec_remap_refusal(range(id)).is_none(),
{
    let _ = map.spec_regions()[i];
}

/// A write issued to a `ReadOnly` region is refused by the device interface's model (`Rule::ReadOnly`).
pub proof fn lemma_read_only_write_refused(
    map: AddressSpace,
    device: DeviceModel,
    range: spec_fn(u64) -> usize,
    i: int,
    s: usize,
    r: Option<usize>,
    b: u64,
    f: bool,
    l: Option<usize>,
)
    requires
        abstracts(map, device, range),
        0 <= i < map.spec_regions().len(),
        map.spec_regions()[i].access == RegionAccess::ReadOnly,
        s < device.spec_streams(),
        device.spec_items()[s as int].len() < usize::MAX - 1,
        device.spec_uses().len() < usize::MAX - 1,
    ensures
        device.spec_issue_refusal(s, r, b, range(map.spec_regions()[i].id), true, f, l)
            == Some(Rule::ReadOnly),
{
    let _ = map.spec_regions()[i];
}

/// Any map or device access targeting a `Guard` region is refused by the device interface's model
/// (`Rule::Guard`).
pub proof fn lemma_guard_access_refused(
    map: AddressSpace,
    device: DeviceModel,
    range: spec_fn(u64) -> usize,
    i: int,
    s: usize,
    r: Option<usize>,
    b: u64,
    w: bool,
    f: bool,
    l: Option<usize>,
)
    requires
        abstracts(map, device, range),
        0 <= i < map.spec_regions().len(),
        map.spec_regions()[i].access == RegionAccess::Guard,
        s < device.spec_streams(),
        device.spec_items()[s as int].len() < usize::MAX - 1,
        device.spec_uses().len() < usize::MAX - 1,
        !(f && !w),
    ensures
        device.spec_map_refusal(range(map.spec_regions()[i].id)) == Some(Rule::Guard),
        device.spec_issue_refusal(s, r, b, range(map.spec_regions()[i].id), w, f, l)
            == Some(Rule::Guard),
{
    let _ = map.spec_regions()[i];
}

// ---------------------------------------------------------------------------
// Refinement to the permission ledger (`crate::ledger::model`)
// ---------------------------------------------------------------------------

/// The single quota from which every active region of a [`AddressSpace`] draws one unit.
pub const REGIONS: QuotaId = 0;

/// Whether a region is still borrowed by the backend (every state from `Map` until `Drain`).
pub open spec fn is_borrowed(state: RegionState) -> bool {
    state != RegionState::Drained
}

/// Authoritative ledger record for one region in `state`.
///
/// While borrowed (`Mapped`, `Quiet`, `Suspended`, `Retiring`), the whole resource is lent to the
/// backend with undefined content (`Draw` + `Lend`); once `Drained`, the backend has returned the
/// whole (`Return`), leaving `Excl(Written)` with nothing lent so `Unmap` can `Free` it.
pub open spec fn region_record(state: RegionState) -> ResourceEntry {
    if is_borrowed(state) {
        ResourceEntry {
            kind: ResourceKind::Page,
            quota: REGIONS,
            amount: 1,
            content: Carrier::Excl(Value::Undefined),
            lent: Carrier::Excl(Value::Undefined),
            assignment: None,
            deciding: None,
            depth: 0,
            faulty: false,
        }
    } else {
        ResourceEntry {
            kind: ResourceKind::Page,
            quota: REGIONS,
            amount: 1,
            content: Carrier::Excl(Value::Written),
            lent: Carrier::Unit,
            assignment: None,
            deciding: None,
            depth: 0,
            faulty: false,
        }
    }
}

/// The exclusive fragment lent to `holder` for region `id` under loan generation `id`.
pub open spec fn region_fragment(id: ResourceId, holder: Holder) -> Permission {
    Permission {
        resource: id,
        access: LedgerAccess::Whole,
        element: Carrier::Excl(Value::Undefined),
        term: Lifetime::Completion,
        holder,
        generation: id,
    }
}

/// The completion-termed loan of region `id` held by `holder`.
pub open spec fn region_loan(id: ResourceId, holder: Holder) -> LeaseView {
    LeaseView {
        holder,
        term: Lifetime::Completion,
        resources: seq![id],
        mount: None,
    }
}

/// Map from region identifier to its [`Region`] record across a sequence of regions.
pub open spec fn region_map(regions: Seq<Region>) -> Map<ResourceId, Region>
    decreases regions.len(),
{
    if regions.len() == 0 {
        Map::empty()
    } else {
        region_map(regions.drop_last()).insert(regions.last().id, regions.last())
    }
}

/// The permission ledger [`LedgerView`] refined by `(regions, next_id)` for `holder`.
pub open spec fn abstraction_of(
    regions: Seq<Region>,
    next_id: u64,
    holder: Holder,
) -> LedgerView {
    let rmap = region_map(regions);
    let borrowed = rmap.dom().filter(|id: ResourceId| is_borrowed(rmap[id].state));
    LedgerView {
        resources: Map::new(rmap.dom(), |id: ResourceId| region_record(rmap[id].state)),
        fragments: Map::new(
            borrowed.map_by(
                |id: ResourceId| (id, id),
                |k: (Generation, ResourceId)| k.0,
            ),
            |k: (Generation, ResourceId)| region_fragment(k.0, holder),
        ),
        loans: Map::new(borrowed, |g: Generation| region_loan(g, holder)),
        quotas: Map::empty().insert(
            REGIONS,
            Quota { limit: u64::MAX, drawn: regions.len() as u64 },
        ),
        covered: Map::empty(),
        next: next_id,
    }
}

impl AddressSpace {
    /// The permission ledger state refined by this address-region map for `holder`.
    pub open spec fn abstraction(&self, holder: Holder) -> LedgerView {
        abstraction_of(self.spec_regions(), self.spec_next_id(), holder)
    }

    /// The map's invariant implies the permission ledger invariant of its abstraction.
    pub proof fn lemma_abstraction_inv(&self, holder: Holder)
        requires
            self.inv(),
        ensures
            model::inv(self.abstraction(holder)),
    {
        lemma_abstraction_inv(self.spec_regions(), self.spec_next_id(), holder);
    }
}

proof fn lemma_well_formed_drop_last(regions: Seq<Region>, next_id: u64)
    requires
        well_formed(regions, next_id),
        regions.len() > 0,
    ensures
        well_formed(regions.drop_last(), next_id),
{
    let prefix = regions.drop_last();
    assert forall|i: int| 0 <= i < prefix.len() implies prefix[i].start < prefix[i].end
        && prefix[i].id < next_id by {
        assert(prefix[i] == regions[i]);
    }
    assert forall|i: int, j: int|
        0 <= i < prefix.len() && 0 <= j < prefix.len() && i != j implies prefix[i].id
            != prefix[j].id && disjoint(prefix[i], prefix[j]) by {
        assert(prefix[i] == regions[i] && prefix[j] == regions[j]);
    }
}

/// Characterizes [`region_map`] for any well-formed region sequence.
pub proof fn lemma_region_map(regions: Seq<Region>, next_id: u64)
    requires
        well_formed(regions, next_id),
    ensures
        region_map(regions).dom().len() == regions.len(),
        forall|id: ResourceId| #[trigger]
            region_map(regions).contains_key(id) <==> exists|i: int|
                0 <= i < regions.len() && regions[i].id == id,
        forall|i: int|
            0 <= i < regions.len() ==> region_map(regions).contains_key(
                (#[trigger] regions[i]).id,
            ) && region_map(regions)[regions[i].id] == regions[i],
        forall|id: ResourceId| #[trigger] region_map(regions).contains_key(id) ==> id < next_id,
    decreases regions.len(),
{
    if regions.len() == 0 {
        assert(region_map(regions) == Map::<ResourceId, Region>::empty());
    } else {
        let prefix = regions.drop_last();
        let last = regions.last();
        let last_idx = regions.len() - 1;
        lemma_well_formed_drop_last(regions, next_id);
        lemma_region_map(prefix, next_id);
        assert(last == regions[last_idx]);
        assert(!region_map(prefix).contains_key(last.id)) by {
            if region_map(prefix).contains_key(last.id) {
                let k = choose|k: int| 0 <= k < prefix.len() && prefix[k].id == last.id;
                assert(prefix[k] == regions[k]);
                assert(k != last_idx);
            }
        }
        assert(region_map(regions).dom() =~= region_map(prefix).dom().insert(last.id));
        assert forall|id: ResourceId| #[trigger]
            region_map(regions).contains_key(id) <==> exists|i: int|
                0 <= i < regions.len() && regions[i].id == id by {
            if region_map(regions).contains_key(id) {
                if id == last.id {
                    assert(0 <= last_idx < regions.len() && regions[last_idx].id == id);
                } else {
                    assert(region_map(prefix).contains_key(id));
                    let k = choose|k: int| 0 <= k < prefix.len() && prefix[k].id == id;
                    assert(regions[k] == prefix[k]);
                }
            }
            if exists|i: int| 0 <= i < regions.len() && regions[i].id == id {
                let i = choose|i: int| 0 <= i < regions.len() && regions[i].id == id;
                if i < prefix.len() {
                    assert(prefix[i] == regions[i]);
                    assert(region_map(prefix).contains_key(id));
                } else {
                    assert(i == last_idx);
                    assert(id == last.id);
                }
            }
        }
        assert forall|i: int|
            0 <= i < regions.len() implies region_map(regions).contains_key(
                (#[trigger] regions[i]).id,
            ) && region_map(regions)[regions[i].id] == regions[i] by {
            if i < prefix.len() {
                assert(prefix[i] == regions[i]);
                assert(regions[i].id != last.id);
            } else {
                assert(i == last_idx);
            }
        }
    }
}

/// Distinct region identifiers below `next_id` bound the table length by `next_id`.
pub proof fn lemma_regions_len_le_next_id(regions: Seq<Region>, next_id: u64)
    requires
        well_formed(regions, next_id),
    ensures
        regions.len() <= next_id,
{
    broadcast use vstd::set_lib::range_set_properties;

    lemma_region_map(regions, next_id);
    let dom = region_map(regions).dom();
    let bound = Set::<ResourceId>::range(0, next_id);
    assert(dom.subset_of(bound));
    lemma_len_subset(dom, bound);
}

proof fn lemma_region_map_push(regions: Seq<Region>, fresh: Region)
    ensures
        region_map(regions.push(fresh)) == region_map(regions).insert(fresh.id, fresh),
{
    assert(regions.push(fresh).drop_last() =~= regions);
    assert(regions.push(fresh).last() == fresh);
}

proof fn lemma_region_map_update(regions: Seq<Region>, next_id: u64, i: int, updated: Region)
    requires
        well_formed(regions, next_id),
        0 <= i < regions.len(),
        updated.id == regions[i].id,
    ensures
        region_map(regions.update(i, updated)) == region_map(regions).insert(updated.id, updated),
    decreases regions.len(),
{
    let after = regions.update(i, updated);
    let last_idx = regions.len() - 1;
    if i == last_idx {
        assert(after.drop_last() =~= regions.drop_last());
        assert(after.last() == updated);
        assert(regions.last() == regions[last_idx]);
        assert(region_map(after) =~= region_map(regions).insert(updated.id, updated));
    } else {
        lemma_well_formed_drop_last(regions, next_id);
        let prefix = regions.drop_last();
        assert(after.drop_last() =~= prefix.update(i, updated));
        assert(after.last() == regions.last());
        assert(prefix[i] == regions[i]);
        assert(regions.last() == regions[last_idx]);
        assert(updated.id != regions.last().id);
        lemma_region_map_update(prefix, next_id, i, updated);
        assert(region_map(after) =~= region_map(regions).insert(updated.id, updated));
    }
}

proof fn lemma_region_map_remove(regions: Seq<Region>, next_id: u64, i: int)
    requires
        well_formed(regions, next_id),
        0 <= i < regions.len(),
    ensures
        region_map(regions.remove(i)) == region_map(regions).remove(regions[i].id),
    decreases regions.len(),
{
    let after = regions.remove(i);
    let last_idx = regions.len() - 1;
    lemma_well_formed_drop_last(regions, next_id);
    let prefix = regions.drop_last();
    if i == last_idx {
        assert(after =~= prefix);
        assert(regions.last() == regions[last_idx]);
        lemma_region_map(prefix, next_id);
        assert(!region_map(prefix).contains_key(regions.last().id)) by {
            if region_map(prefix).contains_key(regions.last().id) {
                let k = choose|k: int| 0 <= k < prefix.len() && prefix[k].id == regions.last().id;
                assert(prefix[k] == regions[k]);
                assert(k != last_idx);
            }
        }
        assert(region_map(after) =~= region_map(regions).remove(regions[i].id));
    } else {
        assert(after.len() == regions.len() - 1);
        assert(after.drop_last() =~= prefix.remove(i));
        assert(after.last() == regions.last());
        assert(prefix[i] == regions[i]);
        assert(regions.last() == regions[last_idx]);
        assert(regions[i].id != regions.last().id);
        lemma_region_map_remove(prefix, next_id, i);
        assert(region_map(after) =~= region_map(regions).remove(regions[i].id));
    }
}

/// Characterizes every map of [`abstraction_of`] for a well-formed region sequence.
pub proof fn lemma_abstraction(regions: Seq<Region>, next_id: u64, holder: Holder)
    requires
        well_formed(regions, next_id),
    ensures
        ({
            let m = abstraction_of(regions, next_id, holder);
            let rmap = region_map(regions);
            &&& forall|id: ResourceId| #[trigger] m.resources.contains_key(id) <==> rmap.contains_key(id)
            &&& forall|id: ResourceId| #[trigger] m.resources.contains_key(id) ==> m.resources[id]
                == region_record(rmap[id].state)
            &&& forall|k: (Generation, ResourceId)| #[trigger]
                m.fragments.contains_key(k) <==> (k.0 == k.1 && rmap.contains_key(k.1)
                    && is_borrowed(rmap[k.1].state))
            &&& forall|k: (Generation, ResourceId)| #[trigger]
                m.fragments.contains_key(k) ==> m.fragments[k] == region_fragment(k.0, holder)
            &&& forall|g: Generation| #[trigger]
                m.loans.contains_key(g) <==> (rmap.contains_key(g) && is_borrowed(rmap[g].state))
            &&& forall|g: Generation| #[trigger]
                m.loans.contains_key(g) ==> m.loans[g] == region_loan(g, holder)
            &&& m.quotas == Map::<QuotaId, Quota>::empty().insert(
                REGIONS,
                Quota { limit: u64::MAX, drawn: regions.len() as u64 },
            )
            &&& m.covered == Map::<(ResourceId, u64), u64>::empty()
            &&& m.next == next_id
        }),
{
    broadcast use Set::lemma_map_by_contains;

    lemma_region_map(regions, next_id);
    let m = abstraction_of(regions, next_id, holder);
    let rmap = region_map(regions);
    let borrowed = rmap.dom().filter(|id: ResourceId| is_borrowed(rmap[id].state));
    assert forall|k: (Generation, ResourceId)| #[trigger]
        m.fragments.contains_key(k) <==> (k.0 == k.1 && rmap.contains_key(k.1) && is_borrowed(
            rmap[k.1].state,
        )) by {
        assert(borrowed.contains(k.0) <==> (rmap.contains_key(k.0) && is_borrowed(rmap[k.0].state)));
    }
}

proof fn lemma_region_draws(regions: Seq<Region>, next_id: u64, holder: Holder)
    requires
        well_formed(regions, next_id),
    ensures
        big_op(model::draws(abstraction_of(regions, next_id, holder).resources, REGIONS))
            == model::drawn_element(regions.len() as u64),
    decreases regions.len(),
{
    lemma_regions_len_le_next_id(regions, next_id);
    let m = abstraction_of(regions, next_id, holder);
    let d = model::draws(m.resources, REGIONS);
    if regions.len() == 0 {
        assert(d =~= Map::<ResourceId, Carrier<()>>::empty());
        lemma_combine_empty::<ResourceId, Carrier<()>>();
    } else {
        let prefix = regions.drop_last();
        let last = regions.last();
        let last_idx = regions.len() - 1;
        lemma_well_formed_drop_last(regions, next_id);
        lemma_region_draws(prefix, next_id, holder);
        lemma_region_map(prefix, next_id);
        lemma_region_map(regions, next_id);
        let mp = abstraction_of(prefix, next_id, holder);
        let dp = model::draws(mp.resources, REGIONS);
        assert(last == regions[last_idx]);
        assert(!region_map(prefix).contains_key(last.id)) by {
            if region_map(prefix).contains_key(last.id) {
                let k = choose|k: int| 0 <= k < prefix.len() && prefix[k].id == last.id;
                assert(prefix[k] == regions[k]);
                assert(k != last_idx);
            }
        }
        assert(!dp.contains_key(last.id));
        assert(d =~= dp.insert(last.id, Carrier::Frac(1, ())));
        lemma_combine_insert(dp, last.id, Carrier::Frac(1, ()));
    }
}

/// The address-region table's invariant implies the permission ledger invariant of its abstraction.
pub proof fn lemma_abstraction_inv(regions: Seq<Region>, next_id: u64, holder: Holder)
    requires
        well_formed(regions, next_id),
    ensures
        model::inv(abstraction_of(regions, next_id, holder)),
{
    let m = abstraction_of(regions, next_id, holder);
    let rmap = region_map(regions);
    lemma_region_map(regions, next_id);
    lemma_regions_len_le_next_id(regions, next_id);
    lemma_abstraction(regions, next_id, holder);
    assert forall|r: ResourceId| #[trigger] m.resources.contains_key(r) implies model::record_valid(
        m,
        r,
    ) by {
        let parts = model::content_parts(m.fragments, r);
        if is_borrowed(rmap[r].state) {
            let k = (r, r);
            let e = Carrier::Excl(Value::Undefined);
            assert(parts =~= Map::<(Generation, ResourceId), Carrier<Value>>::empty().insert(k, e));
            lemma_combine_empty::<(Generation, ResourceId), Carrier<Value>>();
            lemma_combine_insert(Map::<(Generation, ResourceId), Carrier<Value>>::empty(), k, e);
        } else {
            assert(parts =~= Map::<(Generation, ResourceId), Carrier<Value>>::empty());
            lemma_combine_empty::<(Generation, ResourceId), Carrier<Value>>();
        }
        assert forall|g: Generation| #[trigger]
            m.fragments.contains_key((g, r)) && m.fragments[(g, r)].access
                == LedgerAccess::Assign implies m.resources[r].deciding == Some(g) by {}
    }
    assert forall|k: (Generation, ResourceId)| #[trigger]
        m.fragments.contains_key(k) implies model::fragment_valid(m, k) by {
        assert(k.0 == k.1);
        assert(m.loans[k.0].resources == seq![k.1]);
        assert(m.loans[k.0].resources[0] == k.1);
    }
    assert forall|g: Generation| #[trigger] m.loans.contains_key(g) implies model::loan_valid(
        m,
        g,
    ) by {
        assert(g < next_id);
        assert(m.loans[g].resources == seq![g]);
        assert(m.fragments.contains_key((g, g)));
        assert forall|i: int| 0 <= i < m.loans[g].resources.len() implies m.fragments.contains_key(
            (g, #[trigger] m.loans[g].resources[i]),
        ) by {
            assert(i == 0);
        }
    }
    assert forall|q: QuotaId| #[trigger] m.quotas.contains_key(q) implies model::quota_valid(
        m,
        q,
    ) by {
        assert(q == REGIONS);
        lemma_region_draws(regions, next_id, holder);
    }
}

/// An empty [`AddressSpace`] refines the initial permission ledger state with the [`REGIONS`]
/// quota.
pub proof fn lemma_new_abstraction(map: AddressSpace, holder: Holder)
    requires
        map.inv(),
        map.spec_regions().len() == 0,
        map.spec_next_id() == 0,
    ensures
        map.abstraction(holder) == model::initial(
            Map::empty().insert(REGIONS, Quota { limit: u64::MAX, drawn: 0 }),
        ),
        model::inv(map.abstraction(holder)),
{
    let m = map.abstraction(holder);
    let init = model::initial(Map::empty().insert(REGIONS, Quota { limit: u64::MAX, drawn: 0 }));
    lemma_abstraction(map.spec_regions(), map.spec_next_id(), holder);
    lemma_abstraction_inv(map.spec_regions(), map.spec_next_id(), holder);
    assert(m.resources =~= init.resources);
    assert(m.fragments =~= init.fragments);
    assert(m.loans =~= init.loans);
    assert(m.quotas =~= init.quotas);
    assert(m.covered =~= init.covered);
    assert(m =~= init);
}

/// `Map` refines `Draw` followed by `Lend` of the whole region to `holder` when granted, and zero
/// steps when refused.
pub proof fn lemma_map_refines(
    pre: AddressSpace,
    post: AddressSpace,
    start: u64,
    bytes: u64,
    access: RegionAccess,
    holder: Holder,
)
    requires
        pre.inv(),
        AddressSpace::spec_map(pre, post, start, bytes, access),
    ensures
        model::reachable(pre.abstraction(holder), post.abstraction(holder)),
{
    let m = pre.abstraction(holder);
    let m2 = post.abstraction(holder);
    let fresh = Region {
        id: pre.spec_next_id(),
        start,
        end: (start + bytes) as u64,
        access,
        state: RegionState::Mapped,
    };
    if bytes == 0 || start > u64::MAX - bytes || pre.spec_next_id() == u64::MAX || exists|i: int|
        0 <= i < pre.spec_regions().len() && !disjoint(pre.spec_regions()[i], fresh) {
        assert(m =~= m2);
        model::lemma_reachable_refl(m);
    } else {
        let id = fresh.id;
        assert(id < u64::MAX);
        assert(post.spec_regions() == pre.spec_regions().push(fresh));
        assert(post.spec_next_id() == (id + 1) as u64);
        assert(well_formed(post.spec_regions(), post.spec_next_id())) by {
            let before = pre.spec_regions();
            let after = post.spec_regions();
            assert forall|i: int| 0 <= i < after.len() implies after[i].start < after[i].end
                && after[i].id < post.spec_next_id() by {
                if i < before.len() {
                    assert(after[i] == before[i]);
                }
            }
            assert forall|i: int, j: int|
                0 <= i < after.len() && 0 <= j < after.len() && i != j implies after[i].id
                    != after[j].id && disjoint(after[i], after[j]) by {
                if i < before.len() && j < before.len() {
                    assert(after[i] == before[i] && after[j] == before[j]);
                } else if i < before.len() {
                    assert(j == before.len() && after[i] == before[i] && after[j] == fresh);
                } else {
                    assert(i == before.len() && after[j] == before[j] && after[i] == fresh);
                }
            }
        }
        lemma_region_map(pre.spec_regions(), pre.spec_next_id());
        lemma_regions_len_le_next_id(pre.spec_regions(), pre.spec_next_id());
        lemma_region_map_push(pre.spec_regions(), fresh);
        lemma_abstraction(pre.spec_regions(), pre.spec_next_id(), holder);
        lemma_abstraction(post.spec_regions(), post.spec_next_id(), holder);
        assert(!region_map(pre.spec_regions()).contains_key(id));

        // Step 1: Draw the new region resource from `REGIONS`.
        assert(model::can_draw(m, REGIONS, id, 1));
        let d = model::draw(m, REGIONS, id, ResourceKind::Page, 1);
        model::lemma_next_draw(m, REGIONS, id, ResourceKind::Page, 1);

        // Step 2: Lend the whole region to `holder` under completion loan `id`.
        let items = seq![(id, LedgerAccess::Whole)];
        assert(model::item_resources(items) =~= seq![id]);
        assert(model::item_resources(items).no_duplicates());
        assert(items.drop_last() =~= Seq::<(ResourceId, LedgerAccess)>::empty());
        assert(items.last() == (id, LedgerAccess::Whole));
        assert(model::mount_items(d, Seq::<(ResourceId, LedgerAccess)>::empty()) == 0);
        assert(model::mount_items(d, items) == 0);
        assert(model::can_lend(d, 1, items));
        let o = model::open(d, holder, Lifetime::Completion);
        assert(model::lend_items(o, id, 1, items.drop_last()) == o);
        let l = model::lend(d, holder, Lifetime::Completion, 1, items);
        assert(l == model::lend_one(o, id, 1, id, LedgerAccess::Whole));
        model::lemma_next_lend(d, holder, Lifetime::Completion, 1, items);

        assert(l.resources =~= m2.resources);
        assert(l.fragments =~= m2.fragments);
        assert(l.loans =~= m2.loans);
        assert(l.quotas =~= m2.quotas);
        assert(l.covered =~= m2.covered);
        assert(l =~= m2);

        model::lemma_reachable_next(m, d);
        model::lemma_reachable_next(d, m2);
        model::lemma_reachable_trans(m, d, m2);
    }
}

/// Shared proof for operations that keep the borrowed set unchanged (`Quiesce`, `Resume`,
/// `Suspend`, `Restore`, `Rebind`, `Retire`): they preserve the ledger abstraction in zero steps.
proof fn lemma_in_place_refines(
    pre: AddressSpace,
    post: AddressSpace,
    input: RegionInput,
    id: u64,
    holder: Holder,
)
    requires
        pre.inv(),
        AddressSpace::spec_change(pre, post, input, id),
        !(input is Map) && !(input is Drain) && !(input is Unmap),
    ensures
        post.abstraction(holder) == pre.abstraction(holder),
        model::reachable(pre.abstraction(holder), post.abstraction(holder)),
{
    let m = pre.abstraction(holder);
    let m2 = post.abstraction(holder);
    if absent(pre.spec_regions(), id) {
        assert(m =~= m2);
        model::lemma_reachable_refl(m);
    } else {
        let i = choose|i: int|
            0 <= i < pre.spec_regions().len() && pre.spec_regions()[i].id == id && {
                let region = pre.spec_regions()[i];
                if !permits(input, region) {
                    AddressSpace::spec_refused(pre, post, RegionError::State)
                } else {
                    &&& post.spec_regions() == pre.spec_regions().update(
                        i,
                        Region {
                            state: target(input, region.state),
                            access: target_access(input, region.access),
                            ..region
                        },
                    )
                    &&& post.spec_next_id() == pre.spec_next_id()
                    &&& post.spec_outputs() == pre.spec_outputs().push(
                        RegionOutput::Granted { region: id },
                    )
                }
            };
        let region = pre.spec_regions()[i];
        if !permits(input, region) {
            assert(m =~= m2);
            model::lemma_reachable_refl(m);
        } else {
            let updated = Region {
                state: target(input, region.state),
                access: target_access(input, region.access),
                ..region
            };
            assert(is_borrowed(region.state));
            assert(is_borrowed(updated.state));
            assert(well_formed(post.spec_regions(), post.spec_next_id())) by {
                let before = pre.spec_regions();
                let after = post.spec_regions();
                assert forall|a: int| 0 <= a < after.len() implies after[a].start < after[a].end
                    && after[a].id < post.spec_next_id() by {
                    assert(after[a].id == before[a].id && after[a].start == before[a].start
                        && after[a].end == before[a].end);
                }
                assert forall|a: int, b: int|
                    0 <= a < after.len() && 0 <= b < after.len() && a != b implies after[a].id
                        != after[b].id && disjoint(after[a], after[b]) by {
                    assert(after[a].id == before[a].id && after[a].start == before[a].start
                        && after[a].end == before[a].end);
                    assert(after[b].id == before[b].id && after[b].start == before[b].start
                        && after[b].end == before[b].end);
                }
            }
            lemma_region_map(pre.spec_regions(), pre.spec_next_id());
            lemma_region_map_update(pre.spec_regions(), pre.spec_next_id(), i, updated);
            lemma_abstraction(pre.spec_regions(), pre.spec_next_id(), holder);
            lemma_abstraction(post.spec_regions(), post.spec_next_id(), holder);
            assert(m2.resources =~= m.resources);
            assert(m2.fragments =~= m.fragments);
            assert(m2.loans =~= m.loans);
            assert(m2.quotas =~= m.quotas);
            assert(m2.covered =~= m.covered);
            assert(m2 =~= m);
            model::lemma_reachable_refl(m);
        }
    }
}

/// `Quiesce` leaves the ledger abstraction unchanged (0 ledger steps).
pub proof fn lemma_quiesce_refines(
    pre: AddressSpace,
    post: AddressSpace,
    id: u64,
    holder: Holder,
)
    requires
        pre.inv(),
        AddressSpace::spec_change(pre, post, RegionInput::Quiesce { region: id }, id),
    ensures
        post.abstraction(holder) == pre.abstraction(holder),
        model::reachable(pre.abstraction(holder), post.abstraction(holder)),
{
    lemma_in_place_refines(pre, post, RegionInput::Quiesce { region: id }, id, holder);
}

/// `Resume` leaves the ledger abstraction unchanged (0 ledger steps).
pub proof fn lemma_resume_refines(
    pre: AddressSpace,
    post: AddressSpace,
    id: u64,
    holder: Holder,
)
    requires
        pre.inv(),
        AddressSpace::spec_change(pre, post, RegionInput::Resume { region: id }, id),
    ensures
        post.abstraction(holder) == pre.abstraction(holder),
        model::reachable(pre.abstraction(holder), post.abstraction(holder)),
{
    lemma_in_place_refines(pre, post, RegionInput::Resume { region: id }, id, holder);
}

/// `Suspend` leaves the ledger abstraction unchanged (0 ledger steps).
pub proof fn lemma_suspend_refines(
    pre: AddressSpace,
    post: AddressSpace,
    id: u64,
    holder: Holder,
)
    requires
        pre.inv(),
        AddressSpace::spec_change(pre, post, RegionInput::Suspend { region: id }, id),
    ensures
        post.abstraction(holder) == pre.abstraction(holder),
        model::reachable(pre.abstraction(holder), post.abstraction(holder)),
{
    lemma_in_place_refines(pre, post, RegionInput::Suspend { region: id }, id, holder);
}

/// `Restore` leaves the ledger abstraction unchanged (0 ledger steps).
pub proof fn lemma_restore_refines(
    pre: AddressSpace,
    post: AddressSpace,
    id: u64,
    holder: Holder,
)
    requires
        pre.inv(),
        AddressSpace::spec_change(pre, post, RegionInput::Restore { region: id }, id),
    ensures
        post.abstraction(holder) == pre.abstraction(holder),
        model::reachable(pre.abstraction(holder), post.abstraction(holder)),
{
    lemma_in_place_refines(pre, post, RegionInput::Restore { region: id }, id, holder);
}

/// `Rebind` (including `ReadWrite`/`ReadOnly` access changes while quiet) leaves the ledger
/// abstraction unchanged (0 ledger steps).
pub proof fn lemma_rebind_refines(
    pre: AddressSpace,
    post: AddressSpace,
    id: u64,
    access: RegionAccess,
    holder: Holder,
)
    requires
        pre.inv(),
        AddressSpace::spec_change(pre, post, RegionInput::Rebind { region: id, access }, id),
    ensures
        post.abstraction(holder) == pre.abstraction(holder),
        model::reachable(pre.abstraction(holder), post.abstraction(holder)),
{
    lemma_in_place_refines(pre, post, RegionInput::Rebind { region: id, access }, id, holder);
}

/// `Retire` leaves the ledger abstraction unchanged (0 ledger steps): the backend continues to
/// hold the region loan until `Drain`.
pub proof fn lemma_retire_refines(
    pre: AddressSpace,
    post: AddressSpace,
    id: u64,
    holder: Holder,
)
    requires
        pre.inv(),
        AddressSpace::spec_change(pre, post, RegionInput::Retire { region: id }, id),
    ensures
        post.abstraction(holder) == pre.abstraction(holder),
        model::reachable(pre.abstraction(holder), post.abstraction(holder)),
{
    lemma_in_place_refines(pre, post, RegionInput::Retire { region: id }, id, holder);
}

/// `Drain` refines `Return` of region `id`'s loan when granted, and zero steps when refused.
pub proof fn lemma_drain_refines(
    pre: AddressSpace,
    post: AddressSpace,
    id: u64,
    holder: Holder,
)
    requires
        pre.inv(),
        AddressSpace::spec_change(pre, post, RegionInput::Drain { region: id }, id),
    ensures
        model::reachable(pre.abstraction(holder), post.abstraction(holder)),
        post.spec_outputs().last() == (RegionOutput::Granted { region: id }) ==> model::step(
            pre.abstraction(holder),
            post.abstraction(holder),
            LedgerStep::Return { generation: id },
        ),
{
    let input = RegionInput::Drain { region: id };
    let m = pre.abstraction(holder);
    let m2 = post.abstraction(holder);
    if absent(pre.spec_regions(), id) {
        assert(m =~= m2);
        model::lemma_reachable_refl(m);
    } else {
        let i = choose|i: int|
            0 <= i < pre.spec_regions().len() && pre.spec_regions()[i].id == id && {
                let region = pre.spec_regions()[i];
                if !permits(input, region) {
                    AddressSpace::spec_refused(pre, post, RegionError::State)
                } else {
                    &&& post.spec_regions() == pre.spec_regions().update(
                        i,
                        Region {
                            state: target(input, region.state),
                            access: target_access(input, region.access),
                            ..region
                        },
                    )
                    &&& post.spec_next_id() == pre.spec_next_id()
                    &&& post.spec_outputs() == pre.spec_outputs().push(
                        RegionOutput::Granted { region: id },
                    )
                }
            };
        let region = pre.spec_regions()[i];
        if !permits(input, region) {
            assert(m =~= m2);
            model::lemma_reachable_refl(m);
        } else {
            let updated = Region {
                state: RegionState::Drained,
                ..region
            };
            assert(region.state == RegionState::Retiring);
            assert(updated == Region {
                state: target(input, region.state),
                access: target_access(input, region.access),
                ..region
            });
            assert(well_formed(post.spec_regions(), post.spec_next_id())) by {
                let before = pre.spec_regions();
                let after = post.spec_regions();
                assert forall|a: int| 0 <= a < after.len() implies after[a].start < after[a].end
                    && after[a].id < post.spec_next_id() by {
                    assert(after[a].id == before[a].id && after[a].start == before[a].start
                        && after[a].end == before[a].end);
                }
                assert forall|a: int, b: int|
                    0 <= a < after.len() && 0 <= b < after.len() && a != b implies after[a].id
                        != after[b].id && disjoint(after[a], after[b]) by {
                    assert(after[a].id == before[a].id && after[a].start == before[a].start
                        && after[a].end == before[a].end);
                    assert(after[b].id == before[b].id && after[b].start == before[b].start
                        && after[b].end == before[b].end);
                }
            }
            lemma_region_map(pre.spec_regions(), pre.spec_next_id());
            lemma_region_map_update(pre.spec_regions(), pre.spec_next_id(), i, updated);
            lemma_abstraction(pre.spec_regions(), pre.spec_next_id(), holder);
            lemma_abstraction(post.spec_regions(), post.spec_next_id(), holder);

            assert(m.loans.contains_key(id));
            assert(m.loans[id].resources == seq![id]);
            let e1 = model::end_one(m, id, false, Map::empty());
            assert(m.loans[id].resources.last() == id);
            assert(seq![id].drop_last() =~= Seq::<ResourceId>::empty());
            assert(model::end_all(e1, id, false, Map::empty()) == e1);
            assert(model::end_all(m, id, false, Map::empty()) == e1);
            let e = model::ended(m, id, false, Map::empty(), false);
            assert(e == model::close(e1, id));
            assert(e.resources =~= m2.resources);
            assert(e.fragments =~= m2.fragments);
            assert(e.loans =~= m2.loans);
            assert(e.quotas =~= m2.quotas);
            assert(e.covered =~= m2.covered);
            assert(e =~= m2);
            model::lemma_next_return(m, id);
            model::lemma_reachable_next(m, m2);
            assert(model::step(m, m2, LedgerStep::Return { generation: id }));
        }
    }
}

/// `Unmap` refines `Free` of region `id` when granted, and zero steps when refused.
pub proof fn lemma_unmap_refines(
    pre: AddressSpace,
    post: AddressSpace,
    id: u64,
    holder: Holder,
)
    requires
        pre.inv(),
        AddressSpace::spec_change(pre, post, RegionInput::Unmap { region: id }, id),
    ensures
        model::reachable(pre.abstraction(holder), post.abstraction(holder)),
        post.spec_outputs().last() == (RegionOutput::Granted { region: id }) ==> model::step(
            pre.abstraction(holder),
            post.abstraction(holder),
            LedgerStep::Free { resource: id },
        ),
{
    let input = RegionInput::Unmap { region: id };
    let m = pre.abstraction(holder);
    let m2 = post.abstraction(holder);
    if absent(pre.spec_regions(), id) {
        assert(m =~= m2);
        model::lemma_reachable_refl(m);
    } else {
        let i = choose|i: int|
            0 <= i < pre.spec_regions().len() && pre.spec_regions()[i].id == id && {
                let region = pre.spec_regions()[i];
                if !permits(input, region) {
                    AddressSpace::spec_refused(pre, post, RegionError::State)
                } else {
                    &&& post.spec_regions() == pre.spec_regions().remove(i)
                    &&& post.spec_next_id() == pre.spec_next_id()
                    &&& post.spec_outputs() == pre.spec_outputs().push(
                        RegionOutput::Granted { region: id },
                    )
                }
            };
        let region = pre.spec_regions()[i];
        if !permits(input, region) {
            assert(m =~= m2);
            model::lemma_reachable_refl(m);
        } else {
            assert(region.state == RegionState::Drained);
            assert(well_formed(post.spec_regions(), post.spec_next_id())) by {
                let before = pre.spec_regions();
                let after = post.spec_regions();
                assert forall|a: int| 0 <= a < after.len() implies after[a] == before[if a < i {
                    a
                } else {
                    a + 1
                }] by {}
                assert forall|a: int| 0 <= a < after.len() implies after[a].start < after[a].end
                    && after[a].id < post.spec_next_id() by {
                    let a0 = if a < i { a } else { a + 1 };
                    assert(after[a] == before[a0]);
                }
                assert forall|a: int, b: int|
                    0 <= a < after.len() && 0 <= b < after.len() && a != b implies after[a].id
                        != after[b].id && disjoint(after[a], after[b]) by {
                    let a0 = if a < i { a } else { a + 1 };
                    let b0 = if b < i { b } else { b + 1 };
                    assert(after[a] == before[a0] && after[b] == before[b0] && a0 != b0);
                }
            }
            lemma_region_map(pre.spec_regions(), pre.spec_next_id());
            lemma_regions_len_le_next_id(pre.spec_regions(), pre.spec_next_id());
            lemma_region_map_remove(pre.spec_regions(), pre.spec_next_id(), i);
            lemma_abstraction(pre.spec_regions(), pre.spec_next_id(), holder);
            lemma_abstraction(post.spec_regions(), post.spec_next_id(), holder);

            assert(model::can_free(m, id));
            let f = model::free(m, id);
            assert(f.resources =~= m2.resources);
            assert(f.fragments =~= m2.fragments);
            assert(f.loans =~= m2.loans);
            assert(f.quotas =~= m2.quotas);
            assert(f.covered =~= m2.covered);
            assert(f =~= m2);
            model::lemma_next_free(m, id);
            model::lemma_reachable_next(m, m2);
            assert(model::step(m, m2, LedgerStep::Free { resource: id }));
        }
    }
}

/// Every step of [`AddressSpace`] refines a finite sequence of steps accepted by the permission
/// ledger (`Map` -> `Draw` + `Lend`, `Drain` -> `Return`, `Unmap` -> `Free`, all in-place and
/// refused operations -> 0 steps).
pub proof fn lemma_step_refines(
    pre: AddressSpace,
    post: AddressSpace,
    input: RegionInput,
    holder: Holder,
)
    requires
        pre.inv(),
        AddressSpace::spec_step(pre, post, input),
    ensures
        model::reachable(pre.abstraction(holder), post.abstraction(holder)),
{
    match input {
        RegionInput::Map { start, bytes, access } => {
            lemma_map_refines(pre, post, start, bytes, access, holder);
        },
        RegionInput::Quiesce { region } => {
            lemma_quiesce_refines(pre, post, region, holder);
        },
        RegionInput::Resume { region } => {
            lemma_resume_refines(pre, post, region, holder);
        },
        RegionInput::Suspend { region } => {
            lemma_suspend_refines(pre, post, region, holder);
        },
        RegionInput::Restore { region } => {
            lemma_restore_refines(pre, post, region, holder);
        },
        RegionInput::Rebind { region, access } => {
            lemma_rebind_refines(pre, post, region, access, holder);
        },
        RegionInput::Retire { region } => {
            lemma_retire_refines(pre, post, region, holder);
        },
        RegionInput::Drain { region } => {
            lemma_drain_refines(pre, post, region, holder);
        },
        RegionInput::Unmap { region } => {
            lemma_unmap_refines(pre, post, region, holder);
        },
    }
}

// ---------------------------------------------------------------------------
// Permission ledger theorems lifted to `AddressSpace`
// ---------------------------------------------------------------------------

/// **Isolation (Theorem 2 of `crate::ledger::theorems`), for [`AddressSpace`]: a region cannot
/// be unmapped before it has drained.**
///
/// While region `id` is in any state other than [`RegionState::Drained`], its backend still holds
/// the whole fragment `(id, id)` in the ledger abstraction: by `theorem_isolation`, no ledger step
/// can destroy resource `id`, `can_free` is false, and `AddressSpace` refuses `Unmap`.
pub proof fn theorem_regions_no_unmap_before_drain(
    pre: AddressSpace,
    post: AddressSpace,
    holder: Holder,
    id: u64,
    i: int,
)
    requires
        pre.inv(),
        0 <= i < pre.spec_regions().len(),
        pre.spec_regions()[i].id == id,
        pre.spec_regions()[i].state != RegionState::Drained,
    ensures
        model::allowed(pre.abstraction(holder), holder, id, id, LedgerAccess::Whole),
        !model::can_free(pre.abstraction(holder), id),
        forall|next_view: LedgerView, s: LedgerStep| #[trigger]
            model::step(pre.abstraction(holder), next_view, s)
                ==> next_view.resources.contains_key(id),
        AddressSpace::spec_step(pre, post, RegionInput::Unmap { region: id })
            ==> AddressSpace::spec_refused(pre, post, RegionError::State),
{
    let m = pre.abstraction(holder);
    pre.lemma_abstraction_inv(holder);
    lemma_region_map(pre.spec_regions(), pre.spec_next_id());
    lemma_abstraction(pre.spec_regions(), pre.spec_next_id(), holder);
    assert(m.resources.contains_key(id));
    assert(m.fragments.contains_key((id, id)));

    assert forall|next_view: LedgerView, s: LedgerStep| #[trigger]
        model::step(m, next_view, s) implies next_view.resources.contains_key(id) by {
        ledger_theorems::theorem_isolation(m, next_view, s);
        if !next_view.resources.contains_key(id) {
            assert((id, id).1 == id);
            assert(!m.fragments.contains_key((id, id)));
        }
    }

    if AddressSpace::spec_step(pre, post, RegionInput::Unmap { region: id }) {
        assert(!absent(pre.spec_regions(), id));
        let j = choose|j: int|
            0 <= j < pre.spec_regions().len() && pre.spec_regions()[j].id == id && {
                let region = pre.spec_regions()[j];
                if !permits(RegionInput::Unmap { region: id }, region) {
                    AddressSpace::spec_refused(pre, post, RegionError::State)
                } else {
                    &&& post.spec_regions() == pre.spec_regions().remove(j)
                    &&& post.spec_next_id() == pre.spec_next_id()
                    &&& post.spec_outputs() == pre.spec_outputs().push(
                        RegionOutput::Granted { region: id },
                    )
                }
            };
        assert(j == i);
    }
}

/// **Converse of isolation for [`AddressSpace`]:** whenever `Unmap` is granted, it refines
/// `LedgerStep::Free`, so by `theorem_isolation` no fragment of region `id` was still held in the
/// ledger abstraction and the region was already [`RegionState::Drained`].
pub proof fn theorem_regions_unmap_requires_drained(
    pre: AddressSpace,
    post: AddressSpace,
    holder: Holder,
    id: u64,
)
    requires
        pre.inv(),
        AddressSpace::spec_step(pre, post, RegionInput::Unmap { region: id }),
        post.spec_outputs().last() == (RegionOutput::Granted { region: id }),
    ensures
        model::step(
            pre.abstraction(holder),
            post.abstraction(holder),
            LedgerStep::Free { resource: id },
        ),
        forall|k: (Generation, ResourceId)| #[trigger]
            pre.abstraction(holder).fragments.contains_key(k) ==> k.1 != id,
        exists|i: int|
            0 <= i < pre.spec_regions().len() && pre.spec_regions()[i].id == id
                && pre.spec_regions()[i].state == RegionState::Drained,
{
    let m = pre.abstraction(holder);
    let m2 = post.abstraction(holder);
    pre.lemma_abstraction_inv(holder);
    lemma_unmap_refines(pre, post, id, holder);
    lemma_region_map(pre.spec_regions(), pre.spec_next_id());
    lemma_abstraction(pre.spec_regions(), pre.spec_next_id(), holder);
    assert(!absent(pre.spec_regions(), id));
    let i = choose|i: int|
        0 <= i < pre.spec_regions().len() && pre.spec_regions()[i].id == id && {
            let region = pre.spec_regions()[i];
            if !permits(RegionInput::Unmap { region: id }, region) {
                AddressSpace::spec_refused(pre, post, RegionError::State)
            } else {
                &&& post.spec_regions() == pre.spec_regions().remove(i)
                &&& post.spec_next_id() == pre.spec_next_id()
                &&& post.spec_outputs() == pre.spec_outputs().push(
                    RegionOutput::Granted { region: id },
                )
            }
        };
    assert(m.resources.contains_key(id));
    assert(!m2.resources.contains_key(id));
    ledger_theorems::theorem_isolation(m, m2, LedgerStep::Free { resource: id });
}

/// **Reclamation (Theorem 5 of `crate::ledger::theorems`), for [`AddressSpace`]:** once a
/// region's loan `id` ends (at `Drain`), no subsequent sequence of ledger-accepted operations can
/// ever make loan `id` live again.
pub proof fn theorem_regions_reclamation(
    pre: AddressSpace,
    post: AddressSpace,
    holder: Holder,
    id: u64,
)
    requires
        pre.inv(),
        post.inv(),
        model::reachable(pre.abstraction(holder), post.abstraction(holder)),
        pre.abstraction(holder).loans.contains_key(id),
        !post.abstraction(holder).loans.contains_key(id),
    ensures
        forall|later: LedgerView| #[trigger]
            model::reachable(post.abstraction(holder), later) ==> !later.loans.contains_key(id),
{
    let m0 = pre.abstraction(holder);
    let m1 = post.abstraction(holder);
    pre.lemma_abstraction_inv(holder);
    assert(model::loan_valid(m0, id));
    model::lemma_reachable(m0, m1);
    assert forall|later: LedgerView| #[trigger]
        model::reachable(m1, later) implies !later.loans.contains_key(id) by {
        model::lemma_reachable(m1, later);
    }
}

} // verus!

impl RegionError {
    /// Parses the canonical variant name emitted in conformance logs back into a [`RegionError`].
    #[must_use]
    pub fn from_name(name: &str) -> Option<Self> {
        match name {
            "Unknown" => Some(Self::Unknown),
            "Empty" => Some(Self::Empty),
            "Overlap" => Some(Self::Overlap),
            "Capacity" => Some(Self::Capacity),
            "State" => Some(Self::State),
            _ => None,
        }
    }

    /// Returns `(category, statement)` explaining the invariant enforced by this rule.
    #[must_use]
    pub const fn explanation(self) -> (&'static str, &'static str) {
        match self {
            Self::Unknown | Self::Capacity => {
                ("well-formedness", "it names what the ledger does not hold")
            }
            Self::Empty | Self::Overlap | Self::State => (
                "region",
                "a region is mapped only over addresses no held region covers, unmapped only once retired with no lease held, and its backing replaced or given back only while its device is quiet",
            ),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn take(map: &mut AddressSpace, input: RegionInput) -> RegionOutput {
        map.take(input);
        map.next().expect("every input is answered")
    }

    fn granted(output: RegionOutput) -> u64 {
        match output {
            RegionOutput::Granted { region } => region,
            RegionOutput::Refused { rule } => panic!("refused: {rule:?}"),
        }
    }

    #[test]
    fn a_region_is_unmapped_only_after_it_retired_and_drained() {
        let mut map = AddressSpace::new();
        let region = granted(take(
            &mut map,
            RegionInput::Map {
                start: 0x1000,
                bytes: 0x1000,
                access: RegionAccess::ReadWrite,
            },
        ));

        assert_eq!(
            take(&mut map, RegionInput::Unmap { region }),
            RegionOutput::Refused {
                rule: RegionError::State
            }
        );
        assert_eq!(
            take(&mut map, RegionInput::Drain { region }),
            RegionOutput::Refused {
                rule: RegionError::State
            }
        );
        granted(take(&mut map, RegionInput::Retire { region }));
        assert_eq!(
            take(&mut map, RegionInput::Unmap { region }),
            RegionOutput::Refused {
                rule: RegionError::State
            }
        );
        granted(take(&mut map, RegionInput::Drain { region }));
        granted(take(&mut map, RegionInput::Unmap { region }));
        assert_eq!(map.len(), 0);
        assert_eq!(
            take(&mut map, RegionInput::Unmap { region }),
            RegionOutput::Refused {
                rule: RegionError::Unknown
            }
        );
    }

    #[test]
    fn addresses_are_given_again_only_after_the_region_holding_them_was_unmapped() {
        let mut map = AddressSpace::new();
        let first = granted(take(
            &mut map,
            RegionInput::Map {
                start: 0x1000,
                bytes: 0x2000,
                access: RegionAccess::ReadWrite,
            },
        ));

        // Any byte in common is refused; an adjacent range is not.
        assert_eq!(
            take(
                &mut map,
                RegionInput::Map {
                    start: 0x2fff,
                    bytes: 0x10,
                    access: RegionAccess::ReadWrite,
                }
            ),
            RegionOutput::Refused {
                rule: RegionError::Overlap
            }
        );
        granted(take(
            &mut map,
            RegionInput::Map {
                start: 0x3000,
                bytes: 0x10,
                access: RegionAccess::ReadOnly,
            },
        ));
        assert_eq!(
            map.find_address(0x3008).map(|r| r.access),
            Some(RegionAccess::ReadOnly)
        );
        assert_eq!(map.find_address(0x3010), None);

        // A retiring region keeps its addresses.
        granted(take(&mut map, RegionInput::Retire { region: first }));
        assert_eq!(
            take(
                &mut map,
                RegionInput::Map {
                    start: 0x1000,
                    bytes: 0x2000,
                    access: RegionAccess::ReadWrite,
                }
            ),
            RegionOutput::Refused {
                rule: RegionError::Overlap
            }
        );
        granted(take(&mut map, RegionInput::Drain { region: first }));
        granted(take(&mut map, RegionInput::Unmap { region: first }));
        let again = granted(take(
            &mut map,
            RegionInput::Map {
                start: 0x1000,
                bytes: 0x2000,
                access: RegionAccess::ReadWrite,
            },
        ));
        assert_ne!(again, first);

        assert_eq!(
            take(
                &mut map,
                RegionInput::Map {
                    start: 0,
                    bytes: 0,
                    access: RegionAccess::ReadWrite,
                }
            ),
            RegionOutput::Refused {
                rule: RegionError::Empty
            }
        );
        assert_eq!(
            take(
                &mut map,
                RegionInput::Map {
                    start: u64::MAX,
                    bytes: 2,
                    access: RegionAccess::ReadWrite,
                }
            ),
            RegionOutput::Refused {
                rule: RegionError::Empty
            }
        );
    }

    #[test]
    fn a_backing_and_access_are_replaced_only_while_quiet_and_guards_cannot_rebind() {
        let mut map = AddressSpace::new();
        let region = granted(take(
            &mut map,
            RegionInput::Map {
                start: 0x1000,
                bytes: 0x1000,
                access: RegionAccess::ReadWrite,
            },
        ));
        let guard = granted(take(
            &mut map,
            RegionInput::Map {
                start: 0x2000,
                bytes: 0x1000,
                access: RegionAccess::Guard,
            },
        ));

        for input in [
            RegionInput::Suspend { region },
            RegionInput::Rebind {
                region,
                access: RegionAccess::ReadOnly,
            },
            RegionInput::Quiesce { region: guard },
        ] {
            assert_eq!(
                take(&mut map, input),
                RegionOutput::Refused {
                    rule: RegionError::State
                }
            );
        }
        granted(take(&mut map, RegionInput::Quiesce { region }));
        // Rebinding a mapped region into a Guard hole is refused.
        assert_eq!(
            take(
                &mut map,
                RegionInput::Rebind {
                    region,
                    access: RegionAccess::Guard,
                }
            ),
            RegionOutput::Refused {
                rule: RegionError::State
            }
        );
        granted(take(
            &mut map,
            RegionInput::Rebind {
                region,
                access: RegionAccess::ReadOnly,
            },
        ));
        assert_eq!(
            map.region(region).map(|r| r.access),
            Some(RegionAccess::ReadOnly)
        );
        granted(take(&mut map, RegionInput::Suspend { region }));
        // A suspended region is restored before it serves again.
        assert_eq!(
            take(&mut map, RegionInput::Resume { region }),
            RegionOutput::Refused {
                rule: RegionError::State
            }
        );
        granted(take(&mut map, RegionInput::Restore { region }));
        granted(take(&mut map, RegionInput::Resume { region }));
        assert_eq!(
            map.region(region)
                .map(|region| (region.state, region.access)),
            Some((RegionState::Mapped, RegionAccess::ReadOnly))
        );
        assert_eq!(
            map.find_address(0x2800).map(|r| r.access),
            Some(RegionAccess::Guard)
        );
    }
}
