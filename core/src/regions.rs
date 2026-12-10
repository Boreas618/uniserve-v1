//! `PermissionMap`: which directly addressed regions of one process's device may be unmapped or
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

use vstd::prelude::*;

use crate::collections::FifoQueue;
// The device interface's model is named only by the proofs, which ordinary builds erase.
#[cfg(verus_keep_ghost)]
use crate::device::{DeviceModel, Mapping, Rule};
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
pub enum RegionRule {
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
    Refused { rule: RegionRule },
}

/// The regions of one process's device; see the module documentation.
pub struct PermissionMap {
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

impl PermissionMap {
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
    pub open spec fn spec_refused(pre: PermissionMap, post: PermissionMap, rule: RegionRule) -> bool {
        &&& post.spec_regions() == pre.spec_regions()
        &&& post.spec_next_id() == pre.spec_next_id()
        &&& post.spec_outputs() == pre.spec_outputs().push(RegionOutput::Refused { rule })
    }

    /// `Map(start, bytes, access)`: refused unless the range is non-empty, ends inside the address
    /// space and meets no region; granted, it is a new region numbered `next_id` with `access`.
    pub open spec fn spec_map(
        pre: PermissionMap,
        post: PermissionMap,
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
            Self::spec_refused(pre, post, RegionRule::Empty)
        } else if pre.spec_next_id() == u64::MAX {
            Self::spec_refused(pre, post, RegionRule::Capacity)
        } else if exists|i: int|
            0 <= i < pre.spec_regions().len() && !disjoint(pre.spec_regions()[i], fresh) {
            Self::spec_refused(pre, post, RegionRule::Overlap)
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
    pub open spec fn spec_change(pre: PermissionMap, post: PermissionMap, input: RegionInput, id: u64) -> bool {
        if absent(pre.spec_regions(), id) {
            Self::spec_refused(pre, post, RegionRule::Unknown)
        } else {
            exists|i: int|
                0 <= i < pre.spec_regions().len() && pre.spec_regions()[i].id == id && {
                    let region = pre.spec_regions()[i];
                    if !permits(input, region) {
                        Self::spec_refused(pre, post, RegionRule::State)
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
            res.spec_outputs().len() == 0,
    {
        PermissionMap { regions: Vec::new(), next_id: 0, outputs: FifoQueue::new() }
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
            self.outputs.push_back(RegionOutput::Refused { rule: RegionRule::Empty });
            return;
        }
        if self.next_id == u64::MAX {
            self.outputs.push_back(RegionOutput::Refused { rule: RegionRule::Capacity });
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
            self.outputs.push_back(RegionOutput::Refused { rule: RegionRule::Overlap });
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
            self.outputs.push_back(RegionOutput::Refused { rule: RegionRule::Unknown });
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
            self.outputs.push_back(RegionOutput::Refused { rule: RegionRule::State });
            assert(Self::spec_refused(pre, *self, RegionRule::State));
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

impl Default for PermissionMap {
    fn default() -> Self {
        Self::new()
    }
}

impl Machine for PermissionMap {
    type Input = RegionInput;

    type Output = RegionOutput;

    open spec fn inv(&self) -> bool {
        well_formed(self.spec_regions(), self.spec_next_id()) && self.spec_outputs_wf()
    }

    open spec fn spec_step(pre: PermissionMap, post: PermissionMap, input: RegionInput) -> bool {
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
pub open spec fn abstracts(map: PermissionMap, device: DeviceModel, range: spec_fn(u64) -> usize) -> bool {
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
pub open spec fn granted_at(map: PermissionMap, input: RegionInput, id: u64, i: int) -> bool {
    &&& 0 <= i < map.spec_regions().len()
    &&& map.spec_regions()[i].id == id
    &&& permits(input, map.spec_regions()[i])
}

/// An unmap the map grants for a mapped (non-guard) region is one the device interface's model
/// takes: the range was given up and no lease of it is live.
pub proof fn lemma_unmap_guard(
    map: PermissionMap,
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
    map: PermissionMap,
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
    map: PermissionMap,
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
    map: PermissionMap,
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
    map: PermissionMap,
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

} // verus!

#[cfg(test)]
mod tests {
    use super::*;

    fn take(map: &mut PermissionMap, input: RegionInput) -> RegionOutput {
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
        let mut map = PermissionMap::new();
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
                rule: RegionRule::State
            }
        );
        assert_eq!(
            take(&mut map, RegionInput::Drain { region }),
            RegionOutput::Refused {
                rule: RegionRule::State
            }
        );
        granted(take(&mut map, RegionInput::Retire { region }));
        assert_eq!(
            take(&mut map, RegionInput::Unmap { region }),
            RegionOutput::Refused {
                rule: RegionRule::State
            }
        );
        granted(take(&mut map, RegionInput::Drain { region }));
        granted(take(&mut map, RegionInput::Unmap { region }));
        assert_eq!(map.len(), 0);
        assert_eq!(
            take(&mut map, RegionInput::Unmap { region }),
            RegionOutput::Refused {
                rule: RegionRule::Unknown
            }
        );
    }

    #[test]
    fn addresses_are_given_again_only_after_the_region_holding_them_was_unmapped() {
        let mut map = PermissionMap::new();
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
                rule: RegionRule::Overlap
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
                rule: RegionRule::Overlap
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
                rule: RegionRule::Empty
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
                rule: RegionRule::Empty
            }
        );
    }

    #[test]
    fn a_backing_and_access_are_replaced_only_while_quiet_and_guards_cannot_rebind() {
        let mut map = PermissionMap::new();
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
                    rule: RegionRule::State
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
                rule: RegionRule::State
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
                rule: RegionRule::State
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
