//! `DualPool`: deterministic verified machine for rank-local single-pool dual-arena physical
//! segment management (`[ImmutableArena | GuardPage | MutableArena]`).
//!
//! `backends/engine/src/storage/pool/` wraps this machine: every VMM segment
//! map/park/migrate/detach/restore decision is gated here and verified in place by Verus.

pub mod expand;
mod relocate;

pub use expand::{
    DualExpandPolicy, DualPairState, ExpandFlight, ExpandInput, ExpandOutput, ExpandRule,
    lookahead_watermark_units, round_up_to_quantum, rw_headroom_units,
};

use vstd::prelude::*;

use crate::collections::FifoQueue;
use crate::machine::Machine;

verus! {

/// Which subregion of a dual-arena mapping owns or maps a physical segment handle.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Subregion {
    /// Hardware read-only alias (`ImmutableArena`, `DualReadOnly`, Storage Server `column = 0`).
    Immutable,
    /// Writable alias (`MutableArena`, `ReadWrite`, Storage Server `column = 3`).
    Mutable,
}

/// Direction of a physical segment migration across the `GuardPage` frontier.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MigrateDir {
    /// Shrink `ImmutableArena` and grow `MutableArena` without freeing or reallocating HBM.
    RoToRw,
    /// Shrink `MutableArena` and grow `ImmutableArena` without freeing or reallocating HBM.
    RwToRo,
}

/// Kind of two-phase non-blocking retirement on a dual-arena subregion.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RetireKind {
    /// Shift physical handles across the `GuardPage` frontier.
    Migrate(MigrateDir),
    /// Unmap physical handles from `Subregion` and park them into `free_slots`.
    Park(Subregion),
    /// Unmap the old addresses of the handles a relocation of `Subregion` moved to lower slots
    /// ([`DualPoolInput::Relocate`]): each such handle is mapped at both its old and its new
    /// slot until every launch that may read its pages at the old address has returned.
    Relocate(Subregion),
}

/// Executable structural equality on [`Subregion`] with an explicit Verus postcondition.
pub fn subregion_eq(a: Subregion, b: Subregion) -> (eq: bool)
    ensures
        eq == (a == b),
{
    match (a, b) {
        (Subregion::Immutable, Subregion::Immutable) => true,
        (Subregion::Mutable, Subregion::Mutable) => true,
        _ => false,
    }
}

/// Authoritative column number in Storage Server for `owner`.
pub open spec fn spec_owner_column(owner: Subregion) -> u8 {
    match owner {
        Subregion::Immutable => 0u8,
        Subregion::Mutable => 3u8,
    }
}

/// Executable counterpart of [`spec_owner_column`].
pub fn owner_column(owner: Subregion) -> (col: u8)
    ensures
        col == spec_owner_column(owner),
{
    match owner {
        Subregion::Immutable => 0u8,
        Subregion::Mutable => 3u8,
    }
}

/// Whether completing `kind` requires in-flight `Publisher` copies touching `immut_rw` / `src_rw`
/// to have finished (`E_published` observed).
///
/// A relocation's old addresses need no publish drain: a page with a queued or in-flight
/// `Publisher` copy is pinned in the buffer pool's ledger and is not moved, so no publish copy
/// reads a page at the old address of a relocated handle.
pub open spec fn spec_needs_publish_drain(kind: RetireKind) -> bool {
    match kind {
        RetireKind::Migrate(_) => true,
        RetireKind::Park(Subregion::Immutable) => true,
        RetireKind::Park(Subregion::Mutable) => false,
        RetireKind::Relocate(_) => false,
    }
}

/// Executable counterpart of [`spec_needs_publish_drain`].
pub fn needs_publish_drain(kind: RetireKind) -> (needs: bool)
    ensures
        needs == spec_needs_publish_drain(kind),
{
    match kind {
        RetireKind::Migrate(_) => true,
        RetireKind::Park(Subregion::Immutable) => true,
        RetireKind::Park(Subregion::Mutable) => false,
        RetireKind::Relocate(_) => false,
    }
}

/// Source subregion whose tail segments are retired by `kind`.
pub open spec fn spec_retire_source(kind: RetireKind) -> Subregion {
    match kind {
        RetireKind::Migrate(MigrateDir::RoToRw) => Subregion::Immutable,
        RetireKind::Migrate(MigrateDir::RwToRo) => Subregion::Mutable,
        RetireKind::Park(sub) => sub,
        RetireKind::Relocate(sub) => sub,
    }
}

/// Executable counterpart of [`spec_retire_source`].
pub fn retire_source(kind: RetireKind) -> (sub: Subregion)
    ensures
        sub == spec_retire_source(kind),
{
    match kind {
        RetireKind::Migrate(MigrateDir::RoToRw) => Subregion::Immutable,
        RetireKind::Migrate(MigrateDir::RwToRo) => Subregion::Mutable,
        RetireKind::Park(sub) => sub,
        RetireKind::Relocate(sub) => sub,
    }
}

/// One physical segment handle tracked by [`DualPool`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SlotHandle {
    /// Unique opaque handle identifier matching backend physical-handle metadata.
    pub handle_id: u64,
    /// Owning Storage Server region (`Immutable` = `kv_ro`, `Mutable` = `kv_rw`).
    pub owner: Subregion,
    /// Storage Server plane column (`0` for `Immutable`, `3` for `Mutable`).
    pub column: u8,
}

impl SlotHandle {
    /// Whether this handle's column agrees with its owning subregion.
    pub open spec fn wf(self) -> bool {
        self.column == spec_owner_column(self.owner)
    }
}

/// Active two-phase non-blocking retire/migration state inside [`DualPool`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RetireState {
    pub kind: RetireKind,
    pub count: usize,
    /// Extent (in segments) to which the retiring subregion has been shrunk in phase 1.
    pub new_extent_units: usize,
    /// Whether all launch leases covering the retiring range have been observed returned.
    pub lease_drained: bool,
    /// Whether all in-flight `Publisher` copies covering the retiring range have been observed ended.
    pub publish_drained: bool,
}

/// Rule violated by a refused [`DualPoolInput`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DualPoolRule {
    /// Physical handle count would exceed the pool capacity `N` or overflow VA indices.
    Capacity,
    /// Handle column disagrees with its owning subregion (`0` for `Immutable`, `3` for `Mutable`).
    InvalidColumn,
    /// Handle identifier already exists in `ro_slots`, `rw_slots`, or `free_slots`.
    DuplicateHandle,
    /// Operation requested zero segments where a positive count is required.
    ZeroCount,
    /// Operation cannot proceed while another retire/migration is pending.
    ActiveRetire,
    /// Operation requires an active retire/migration.
    NoActiveRetire,
    /// Source subregion or free pool has fewer segments than requested.
    Underflow,
    /// Launch leases or `Publisher` copies covering retiring segments were not observed drained.
    UnobservedDrain,
    /// Handle owner does not match the subregion being restored.
    ForeignOwner,
    /// Peer subregion's mapped slots still borrow handles owned by this subregion: detaching now
    /// would punch a non-contiguous Storage Server ordinal hole below the borrowed handles.
    BorrowedByPeer,
    /// Detaching down to `keep_owned` would unmap mapped slots below `bounded_mapped` (live pages
    /// that the scheduler has not bounded/evicted).
    UnboundedMappedSlot,
    /// A relocation's aliases are completed, never cancelled: the buffer pool's ledger may already
    /// have repointed pages to the new addresses, so the old addresses only ever go away.
    Relocating,
}

/// Input accepted by [`DualPool`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum DualPoolInput {
    /// Seed an initially mapped handle directly into `subregion` during arena open.
    SeedMapped { subregion: Subregion, handle: SlotHandle },
    /// Add a freshly allocated or imported physical handle into `free_slots` (`front` if `true`,
    /// `back` if `false`).
    AllocateParked { handle: SlotHandle, front: bool },
    /// Map `count` parked physical handles from `free_slots` into `target` (`Immutable` pops from
    /// front; `Mutable` pops from back).
    MapFree { target: Subregion, count: usize },
    /// Phase 1 (non-blocking): shrink the retiring subregion's extent by `count` segments.
    BeginRetire { kind: RetireKind, count: usize },
    /// Record observation that every launch lease covering the retiring range has returned.
    ObserveLeaseDrain,
    /// Record observation that every in-flight `Publisher` batch has finished.
    ObservePublishDrain,
    /// Phase 2: execute the batched VMM range remap once all required drains are observed.
    CompleteRetire,
    /// Abort a pending retire before VMM remapping and restore the subregion extent.
    CancelRetire,
    /// Symmetrically detach `subregion` down to `keep_owned` owned handles: refuses if
    /// segmented `Immutable` still has handles borrowed by `Mutable` (`BorrowedByPeer`), or if
    /// unmapping would shrink mapped slots below `bounded_mapped` (`UnboundedMappedSlot`). For
    /// unsegmented `Mutable`, clamps the kept count to `keep_owned.max(peer_borrowed)` so
    /// unborrowed `free_slots` and `rw_slots` tail handles release cleanly without touching
    /// `ro_slots`. Always releases `subregion`-owned parked handles first, parks borrowed
    /// peer-owned tail handles into `free_slots`, and removes ONLY `subregion`-owned handles.
    Detach {
        subregion: Subregion,
        keep_owned: usize,
        bounded_mapped: usize,
        lease_drained: bool,
        publish_drained: bool,
    },
    /// Atomically transfers ownership of every peer-owned handle currently mapped inside `target`
    /// to `owner = target, column = owner_column(target)` without moving any slot or VMM mapping.
    /// Drives `peer_borrowed(peer)` to `0` while conserving total physical handles.
    Rehome { target: Subregion },
    /// Restore `subregion`-owned physical handles back into `subregion` (direct-mapped if no
    /// borrowed peer handles occupy `subregion`'s slots, otherwise parked into `free_slots`).
    Restore { subregion: Subregion, handles: Vec<SlotHandle> },
    /// Returns every peer-owned handle `subregion` maps (its borrowed handles) without unmapping
    /// its own handles: the borrowed handles are parked, and each own handle at or above the new
    /// slot count is mapped, in addition, at the slot a borrowed handle left below it (a hole), so
    /// the pages on it keep their bytes and change only their address. `drained` states that the
    /// caller observed that the borrowed slots hold no page and that no launch reads them. The old
    /// addresses stay mapped (aliases) until [`RetireKind::Relocate`] completes.
    Relocate { subregion: Subregion, drained: bool },
}

/// Linear VMM command or refusal emitted by [`DualPool`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum DualPoolOutput {
    /// Initial handle recorded directly in `subregion` at slot index `slot_idx`.
    Seeded { subregion: Subregion, slot_idx: usize, handle_id: u64 },
    /// Parked handle added to `free_slots`.
    Parked { handle_id: u64, front: bool },
    /// Map `count` parked handles from `free_slots` into `target` starting at VA part `dst_start`,
    /// preferring `target`-owned handles first (`OwnerFirstMapFree`) and returning the exact
    /// pre-operation `free_slots` indices in mapping order.
    MapFree { target: Subregion, dst_start: usize, count: usize, parked_indices: Vec<usize> },
    /// Phase 1: shrink `source`'s live extent to `new_units` segments before waiting on drains.
    ShrinkExtent { source: Subregion, new_units: usize },
    /// Phase 2 (migrate): batched VMM `move_segments_range(src_start, dst_start, count)`.
    MoveRange { direction: MigrateDir, src_start: usize, dst_start: usize, count: usize },
    /// Phase 2 (park): batched VMM `park_range(src_start, count)` into `free_slots`.
    ParkRange { source: Subregion, src_start: usize, count: usize, push_front: bool },
    /// Pending retire cancelled: restore extents to `(ro_units, rw_units)`.
    RestoreExtent { ro_units: usize, rw_units: usize },
    /// Symmetrical detach plan: park `park_tail_count` borrowed peer handles (if any), release
    /// `release_parked_indices` from `free_slots` (descending), and unmap/release
    /// `release_mapped_count` owned tail handles from `subregion` starting at `release_mapped_start`.
    Detached {
        subregion: Subregion,
        park_tail_start: usize,
        park_tail_count: usize,
        release_parked_indices: Vec<usize>,
        release_mapped_start: usize,
        release_mapped_count: usize,
    },
    /// Atomically rehomed `count` peer-owned handles mapped inside `target` to `target`.
    Rehomed { target: Subregion, count: usize },
    /// Restored `count` `subregion`-owned handles: mapped directly at `dst_start` when
    /// `direct_mapped == true`, or appended to `free_slots` when `false`.
    Restored { subregion: Subregion, direct_mapped: bool, dst_start: usize, count: usize },
    /// A relocation of `subregion`: unmap and park the borrowed handles at the VA part indices
    /// `parked` (ascending), then map each handle at VA part `src` also at VA part `dst` for every
    /// `(src, dst)` of `aliases` (ascending in both). Every index is absolute (`MutableArena`
    /// parts start at `guard_index + 1`).
    Relocated { subregion: Subregion, parked: Vec<usize>, aliases: Vec<(usize, usize)> },
    /// A relocation of `subregion` completed: unmap the old addresses, the VA part indices
    /// `slots` (the alias sources, ascending), whose handles stay mapped at their new slots.
    Unaliased { subregion: Subregion, slots: Vec<usize> },
    /// Input refused without mutating state.
    Refused { rule: DualPoolRule },
}

/// Whether `id` appears in `slots`.
pub open spec fn seq_contains_id(slots: Seq<SlotHandle>, id: u64) -> bool {
    exists|i: int| 0 <= i < slots.len() && (#[trigger] slots[i]).handle_id == id
}

/// Whether all handles in `slots` have pairwise distinct `handle_id`s.
pub open spec fn seq_unique_ids(slots: Seq<SlotHandle>) -> bool {
    forall|i: int, j: int|
        0 <= i < slots.len() && 0 <= j < slots.len() && i != j ==> (#[trigger] slots[i]).handle_id
            != (#[trigger] slots[j]).handle_id
}

/// Whether two slot sequences share no `handle_id`.
pub open spec fn seqs_disjoint_ids(a: Seq<SlotHandle>, b: Seq<SlotHandle>) -> bool {
    forall|i: int, j: int|
        0 <= i < a.len() && 0 <= j < b.len() ==> (#[trigger] a[i]).handle_id
            != (#[trigger] b[j]).handle_id
}

/// Whether every slot in `slots` satisfies [`SlotHandle::wf`].
pub open spec fn seq_slots_wf(slots: Seq<SlotHandle>) -> bool {
    forall|i: int| 0 <= i < slots.len() ==> (#[trigger] slots[i]).wf()
}

/// Count of handles owned by `owner` in `slots`.
pub open spec fn spec_count_owned(slots: Seq<SlotHandle>, owner: Subregion) -> nat
    decreases slots.len(),
{
    if slots.len() == 0 {
        0nat
    } else {
        let last = slots[slots.len() - 1];
        spec_count_owned(slots.drop_last(), owner) + if last.owner == owner { 1nat } else { 0nat }
    }
}

/// Proof helper: `spec_count_owned(s, owner) <= s.len()`.
proof fn lemma_count_owned_le_len(s: Seq<SlotHandle>, owner: Subregion)
    ensures
        spec_count_owned(s, owner) <= s.len(),
    decreases s.len(),
{
    if s.len() > 0 {
        lemma_count_owned_le_len(s.drop_last(), owner);
    }
}

/// Proof helper: `spec_count_owned` distributes over `push`.
proof fn lemma_count_owned_push(s: Seq<SlotHandle>, x: SlotHandle, owner: Subregion)
    ensures
        spec_count_owned(s.push(x), owner) == spec_count_owned(s, owner) + if x.owner == owner {
            1nat
        } else {
            0nat
        },
{
    assert(s.push(x).drop_last() =~= s);
}

/// Proof helper: `spec_count_owned` of a singleton sequence.
proof fn lemma_count_owned_singleton(h: SlotHandle, owner: Subregion)
    ensures
        spec_count_owned(seq![h], owner) == if h.owner == owner { 1nat } else { 0nat },
{
    let one = seq![h];
    assert(one.drop_last() =~= Seq::<SlotHandle>::empty());
    assert(spec_count_owned(Seq::<SlotHandle>::empty(), owner) == 0nat);
}

/// Proof helper: `spec_count_owned` distributes over `subrange(0, n)` vs `subrange(n, len)`.
proof fn lemma_count_owned_concat(a: Seq<SlotHandle>, b: Seq<SlotHandle>, owner: Subregion)
    ensures
        spec_count_owned(a + b, owner) == spec_count_owned(a, owner) + spec_count_owned(b, owner),
    decreases b.len(),
{
    if b.len() == 0 {
        assert(a + b =~= a);
    } else {
        let b_init = b.drop_last();
        assert((a + b).drop_last() =~= a + b_init);
        assert((a + b)[(a + b).len() - 1] == b[b.len() - 1]);
        lemma_count_owned_concat(a, b_init, owner);
    }
}

/// Proof helper: updating one slot changes `spec_count_owned` by `+1`, `-1`, or `0`.
proof fn lemma_count_owned_update(
    s: Seq<SlotHandle>,
    idx: int,
    new_h: SlotHandle,
    owner: Subregion,
)
    requires
        0 <= idx < s.len(),
    ensures
        spec_count_owned(s.update(idx, new_h), owner)
            + if s[idx].owner == owner { 1nat } else { 0nat }
            == spec_count_owned(s, owner)
                + if new_h.owner == owner { 1nat } else { 0nat },
{
    let left = s.subrange(0, idx);
    let right = s.subrange(idx + 1, s.len() as int);
    let old_one = seq![s[idx]];
    let new_one = seq![new_h];
    assert(s =~= left + (old_one + right));
    assert(s.update(idx, new_h) =~= left + (new_one + right));
    lemma_count_owned_concat(left, old_one + right, owner);
    lemma_count_owned_concat(old_one, right, owner);
    lemma_count_owned_singleton(s[idx], owner);
    lemma_count_owned_concat(left, new_one + right, owner);
    lemma_count_owned_concat(new_one, right, owner);
    lemma_count_owned_singleton(new_h, owner);
}

/// Proof helper: if no slot in `s` has `owner`, then `spec_count_owned(s, owner) == 0`.
proof fn lemma_count_owned_zero_when_none(s: Seq<SlotHandle>, owner: Subregion)
    requires
        forall|i: int| 0 <= i < s.len() ==> (#[trigger] s[i]).owner != owner,
    ensures
        spec_count_owned(s, owner) == 0nat,
    decreases s.len(),
{
    if s.len() > 0 {
        lemma_count_owned_zero_when_none(s.drop_last(), owner);
    }
}

/// Count of `true` entries in `flags`.
pub open spec fn spec_count_true(flags: Seq<bool>) -> nat
    decreases flags.len(),
{
    if flags.len() == 0 {
        0nat
    } else {
        spec_count_true(flags.drop_last()) + if flags[flags.len() - 1] { 1nat } else { 0nat }
    }
}

proof fn lemma_count_true_push(s: Seq<bool>, b: bool)
    ensures
        spec_count_true(s.push(b)) == spec_count_true(s) + if b { 1nat } else { 0nat },
{
    assert(s.push(b).drop_last() =~= s);
}

proof fn lemma_count_true_concat(a: Seq<bool>, b: Seq<bool>)
    ensures
        spec_count_true(a + b) == spec_count_true(a) + spec_count_true(b),
    decreases b.len(),
{
    if b.len() == 0 {
        assert(a + b =~= a);
    } else {
        let b_init = b.drop_last();
        assert((a + b).drop_last() =~= a + b_init);
        assert((a + b)[(a + b).len() - 1] == b[b.len() - 1]);
        lemma_count_true_concat(a, b_init);
    }
}

proof fn lemma_count_true_all_false(s: Seq<bool>)
    requires
        forall|i: int| 0 <= i < s.len() ==> !s[i],
    ensures
        spec_count_true(s) == 0nat,
    decreases s.len(),
{
    if s.len() > 0 {
        lemma_count_true_all_false(s.drop_last());
    }
}

proof fn lemma_count_true_all_true(s: Seq<bool>)
    requires
        forall|i: int| 0 <= i < s.len() ==> s[i],
    ensures
        spec_count_true(s) == s.len(),
    decreases s.len(),
{
    if s.len() > 0 {
        lemma_count_true_all_true(s.drop_last());
    }
}

proof fn lemma_count_true_set_true(s: Seq<bool>, idx: int)
    requires
        0 <= idx < s.len(),
        !s[idx],
    ensures
        spec_count_true(s.update(idx, true)) == spec_count_true(s) + 1nat,
{
    let left = s.subrange(0, idx);
    let right = s.subrange(idx + 1, s.len() as int);
    let one_false = seq![false];
    let one_true = seq![true];
    assert(s =~= left + (one_false + right));
    assert(s.update(idx, true) =~= left + (one_true + right));
    lemma_count_true_concat(left, one_false + right);
    lemma_count_true_concat(one_false, right);
    assert(one_false.drop_last() =~= Seq::<bool>::empty());
    assert(spec_count_true(Seq::<bool>::empty()) == 0nat);
    assert(spec_count_true(one_false) == 0nat);
    lemma_count_true_concat(left, one_true + right);
    lemma_count_true_concat(one_true, right);
    assert(one_true.drop_last() =~= Seq::<bool>::empty());
    assert(spec_count_true(one_true) == 1nat);
}

/// Well-formed relocation aliases of a subregion with `len` mapped slots inside a VA window of
/// `capacity` slots: each `(src, dst)` maps the handle at slot `dst` (below `len`) also at its old
/// slot `src` (at or past `len`, inside the window), both strictly ascending, so no two aliases
/// share a slot.
pub open spec fn spec_aliases_wf(aliases: Seq<(usize, usize)>, len: int, capacity: int) -> bool {
    &&& forall|a: int|
        0 <= a < aliases.len() ==> {
            &&& len <= (#[trigger] aliases[a]).0 < capacity
            &&& aliases[a].1 < len
        }
    &&& forall|a: int, c: int|
        0 <= a < c < aliases.len() ==> aliases[a].0 < aliases[c].0 && aliases[a].1 < aliases[c].1
}

/// Rank-local single-pool dual-arena physical segment and `GuardPage` state machine.
#[derive(Clone)]
pub struct DualPool {
    /// Total physical segment capacity `N`; `GuardPage` sits permanently at VA part index `N`,
    /// `ImmutableArena` occupies `0..N`, and `MutableArena` occupies `N+1..2*N+1`.
    capacity: usize,
    ro_slots: Vec<SlotHandle>,
    rw_slots: Vec<SlotHandle>,
    free_slots: Vec<SlotHandle>,
    pending: Option<RetireState>,
    /// While a relocation's old addresses are still mapped ([`RetireKind::Relocate`]): each
    /// `(src, dst)` pair of slot indices within the relocating subregion, where the handle now at
    /// slot `dst` is also mapped at its old slot `src` (at or past the subregion's slot count).
    /// Empty otherwise.
    aliases: Vec<(usize, usize)>,
    outputs: FifoQueue<DualPoolOutput>,
}

impl DualPool {
    /// Well-formedness and safety invariant of [`DualPool`].
    pub closed spec fn spec_inv(&self) -> bool {
        &&& self.capacity <= usize::MAX / 2 - 2
        &&& self.outputs.wf()
        &&& self.ro_slots@.len() + self.rw_slots@.len() + self.free_slots@.len() <= self.capacity
        &&& seq_slots_wf(self.ro_slots@)
        &&& seq_slots_wf(self.rw_slots@)
        &&& seq_slots_wf(self.free_slots@)
        &&& seq_unique_ids(self.ro_slots@)
        &&& seq_unique_ids(self.rw_slots@)
        &&& seq_unique_ids(self.free_slots@)
        &&& seqs_disjoint_ids(self.ro_slots@, self.rw_slots@)
        &&& seqs_disjoint_ids(self.ro_slots@, self.free_slots@)
        &&& seqs_disjoint_ids(self.rw_slots@, self.free_slots@)
        &&& match self.pending {
            None => self.aliases@.len() == 0,
            Some(p) => {
                let src_len = match spec_retire_source(p.kind) {
                    Subregion::Immutable => self.ro_slots@.len(),
                    Subregion::Mutable => self.rw_slots@.len(),
                };
                match p.kind {
                    RetireKind::Relocate(_) => {
                        &&& p.count > 0
                        &&& p.count == self.aliases@.len()
                        &&& p.new_extent_units == src_len
                        &&& p.publish_drained
                        &&& spec_aliases_wf(self.aliases@, src_len as int, self.capacity as int)
                    }
                    _ => {
                        &&& p.count > 0
                        &&& p.count <= src_len
                        &&& p.new_extent_units == src_len - p.count
                        &&& self.aliases@.len() == 0
                    }
                }
            }
        }
    }

    /// The relocation aliases as `(src, dst)` slot indices within the relocating subregion.
    pub closed spec fn spec_aliases(&self) -> Seq<(usize, usize)> {
        self.aliases@
    }

    pub closed spec fn spec_capacity(&self) -> usize {
        self.capacity
    }

    /// VA part index of the permanently unmapped `GuardPage`.
    pub closed spec fn spec_guard_index(&self) -> usize {
        self.capacity
    }

    /// First VA part index of `MutableArena` (`guard_index + 1`).
    pub closed spec fn spec_rw_start(&self) -> usize {
        (self.capacity + 1) as usize
    }

    pub closed spec fn spec_ro_slots(&self) -> Seq<SlotHandle> {
        self.ro_slots@
    }

    pub closed spec fn spec_rw_slots(&self) -> Seq<SlotHandle> {
        self.rw_slots@
    }

    pub closed spec fn spec_free_slots(&self) -> Seq<SlotHandle> {
        self.free_slots@
    }

    pub closed spec fn spec_pending(&self) -> Option<RetireState> {
        self.pending
    }

    pub closed spec fn spec_outputs(&self) -> Seq<DualPoolOutput> {
        self.outputs.view()
    }

    /// Total handles owned by `owner` across all three queues (`ro_slots`, `rw_slots`, `free_slots`).
    pub open spec fn spec_total_owned(&self, owner: Subregion) -> nat {
        spec_count_owned(self.spec_ro_slots(), owner)
            + spec_count_owned(self.spec_rw_slots(), owner)
            + spec_count_owned(self.spec_free_slots(), owner)
    }

    /// GuardPage isolation: mapped `ImmutableArena` slots lie strictly below `guard_index` and
    /// mapped `MutableArena` slots lie strictly above `guard_index`.
    pub open spec fn spec_guard_isolated(&self) -> bool {
        &&& self.spec_ro_slots().len() <= self.spec_guard_index()
        &&& self.spec_rw_start() == self.spec_guard_index() + 1
        &&& self.spec_rw_slots().len() <= self.spec_capacity()
    }

    /// Creates an empty dual-arena pool with physical capacity `capacity` (`GuardPage` at index
    /// `capacity`, `MutableArena` starting at `capacity + 1`).
    pub fn new(capacity: usize) -> (pool: Self)
        requires
            capacity <= usize::MAX / 2 - 2,
        ensures
            pool.inv(),
            pool.spec_capacity() == capacity,
            pool.spec_ro_slots().len() == 0,
            pool.spec_rw_slots().len() == 0,
            pool.spec_free_slots().len() == 0,
            pool.spec_pending() is None,
            pool.spec_guard_isolated(),
    {
        DualPool {
            capacity,
            ro_slots: Vec::new(),
            rw_slots: Vec::new(),
            free_slots: Vec::new(),
            pending: None,
            aliases: Vec::new(),
            outputs: FifoQueue::new(),
        }
    }

    pub fn capacity(&self) -> (n: usize)
        requires
            self.inv(),
        ensures
            n == self.spec_capacity(),
    {
        self.capacity
    }

    pub fn guard_index(&self) -> (idx: usize)
        requires
            self.inv(),
        ensures
            idx == self.spec_guard_index(),
    {
        self.capacity
    }

    pub fn rw_start_index(&self) -> (idx: usize)
        requires
            self.inv(),
        ensures
            idx == self.spec_rw_start(),
    {
        self.capacity + 1
    }

    pub fn ro_held(&self) -> (n: usize)
        requires
            self.inv(),
        ensures
            n == self.spec_ro_slots().len(),
    {
        self.ro_slots.len()
    }

    pub fn rw_held(&self) -> (n: usize)
        requires
            self.inv(),
        ensures
            n == self.spec_rw_slots().len(),
    {
        self.rw_slots.len()
    }

    pub fn free_held(&self) -> (n: usize)
        requires
            self.inv(),
        ensures
            n == self.spec_free_slots().len(),
    {
        self.free_slots.len()
    }

    pub fn total_held(&self) -> (n: usize)
        requires
            self.inv(),
        ensures
            n == self.spec_ro_slots().len() + self.spec_rw_slots().len() + self.spec_free_slots().len(),
            n <= self.spec_capacity(),
    {
        self.ro_slots.len() + self.rw_slots.len() + self.free_slots.len()
    }

    pub fn pending(&self) -> (p: Option<RetireState>)
        requires
            self.inv(),
        ensures
            p == self.spec_pending(),
    {
        self.pending
    }

    pub fn ro_slots(&self) -> (s: &[SlotHandle])
        requires
            self.inv(),
        ensures
            s@ == self.spec_ro_slots(),
    {
        self.ro_slots.as_slice()
    }

    pub fn rw_slots(&self) -> (s: &[SlotHandle])
        requires
            self.inv(),
        ensures
            s@ == self.spec_rw_slots(),
    {
        self.rw_slots.as_slice()
    }

    pub fn free_slots(&self) -> (s: &[SlotHandle])
        requires
            self.inv(),
        ensures
            s@ == self.spec_free_slots(),
    {
        self.free_slots.as_slice()
    }

    /// The aliases of a relocation whose old addresses are still mapped, as `(src, dst)` slot
    /// indices within the relocating subregion ([`RetireKind::Relocate`]); empty otherwise.
    pub fn aliases(&self) -> (s: &[(usize, usize)])
        requires
            self.inv(),
        ensures
            s@ == self.spec_aliases(),
    {
        self.aliases.as_slice()
    }

    /// The VA part index of slot `slot` of `subregion`: `ImmutableArena` parts start at `0`,
    /// `MutableArena` parts right after the `GuardPage`.
    pub open spec fn spec_part(&self, subregion: Subregion, slot: int) -> int {
        match subregion {
            Subregion::Immutable => slot,
            Subregion::Mutable => self.spec_capacity() + 1 + slot,
        }
    }

    /// Executable counterpart of [`Self::spec_peer`].
    pub fn peer_of(subregion: Subregion) -> (peer: Subregion)
        ensures
            peer == Self::spec_peer(subregion),
    {
        match subregion {
            Subregion::Immutable => Subregion::Mutable,
            Subregion::Mutable => Subregion::Immutable,
        }
    }

    fn count_owned_vec(slots: &Vec<SlotHandle>, owner: Subregion) -> (n: usize)
        ensures
            n as nat == spec_count_owned(slots@, owner),
    {
        let mut count: usize = 0;
        let mut i: usize = 0;
        while i < slots.len()
            invariant
                0 <= i <= slots@.len(),
                count as nat == spec_count_owned(slots@.subrange(0, i as int), owner),
                count <= i,
            decreases slots@.len() - i,
        {
            let h = slots[i];
            if subregion_eq(h.owner, owner) {
                count = count + 1;
            }
            proof {
                let prefix = slots@.subrange(0, i as int);
                let next_prefix = slots@.subrange(0, (i + 1) as int);
                assert(next_prefix =~= prefix.push(h));
                lemma_count_owned_push(prefix, h, owner);
            }
            i = i + 1;
        }
        proof {
            assert(slots@.subrange(0, slots@.len() as int) =~= slots@);
        }
        count
    }

    /// Total physical handles owned by `owner` across `ro_slots`, `rw_slots`, and `free_slots`.
    pub fn owned_count(&self, owner: Subregion) -> (n: usize)
        requires
            self.inv(),
        ensures
            n as nat == self.spec_total_owned(owner),
            n <= self.spec_capacity(),
    {
        let a = Self::count_owned_vec(&self.ro_slots, owner);
        let b = Self::count_owned_vec(&self.rw_slots, owner);
        let c = Self::count_owned_vec(&self.free_slots, owner);
        proof {
            lemma_count_owned_le_len(self.ro_slots@, owner);
            lemma_count_owned_le_len(self.rw_slots@, owner);
            lemma_count_owned_le_len(self.free_slots@, owner);
        }
        a + b + c
    }

    /// Peer subregion opposite `subregion`.
    pub open spec fn spec_peer(subregion: Subregion) -> Subregion {
        match subregion {
            Subregion::Immutable => Subregion::Mutable,
            Subregion::Mutable => Subregion::Immutable,
        }
    }

    /// Mapped slot sequence of `subregion`.
    pub open spec fn spec_slots_of(&self, subregion: Subregion) -> Seq<SlotHandle> {
        match subregion {
            Subregion::Immutable => self.spec_ro_slots(),
            Subregion::Mutable => self.spec_rw_slots(),
        }
    }

    /// Count of `subregion`-owned handles currently borrowed and mapped in the peer subregion.
    pub open spec fn spec_peer_borrowed(&self, subregion: Subregion) -> nat {
        spec_count_owned(self.spec_slots_of(Self::spec_peer(subregion)), subregion)
    }

    /// Count of `subregion`-owned handles currently parked in `free_slots`.
    pub open spec fn spec_parked_owned(&self, subregion: Subregion) -> nat {
        spec_count_owned(self.spec_free_slots(), subregion)
    }

    /// Number of currently mapped slots of `subregion`.
    pub fn mapped_held(&self, subregion: Subregion) -> (n: usize)
        requires
            self.inv(),
        ensures
            n == self.spec_slots_of(subregion).len(),
    {
        match subregion {
            Subregion::Immutable => self.ro_slots.len(),
            Subregion::Mutable => self.rw_slots.len(),
        }
    }

    /// Number of `subregion`-owned handles currently borrowed and mapped inside the peer subregion.
    pub fn borrowed_by_peer(&self, subregion: Subregion) -> (n: usize)
        requires
            self.inv(),
        ensures
            n as nat == self.spec_peer_borrowed(subregion),
            n <= self.spec_capacity(),
    {
        let peer_slots = match subregion {
            Subregion::Immutable => &self.rw_slots,
            Subregion::Mutable => &self.ro_slots,
        };
        let n = Self::count_owned_vec(peer_slots, subregion);
        proof {
            lemma_count_owned_le_len(peer_slots@, subregion);
        }
        n
    }

    /// Number of `subregion`-owned handles currently parked in `free_slots`.
    pub fn parked_owned(&self, subregion: Subregion) -> (n: usize)
        requires
            self.inv(),
        ensures
            n as nat == self.spec_parked_owned(subregion),
            n <= self.spec_capacity(),
    {
        let n = Self::count_owned_vec(&self.free_slots, subregion);
        proof {
            lemma_count_owned_le_len(self.free_slots@, subregion);
        }
        n
    }

    /// Lowest mapped slot index inside `peer(subregion)` currently holding a handle owned by
    /// `subregion`, or `peer_slots.len()` if `peer(subregion)` borrows no handle of `subregion`.
    ///
    /// Parking `peer(subregion)` down to `floor` mapped slots clears `borrowed_by_peer(subregion)`
    /// to zero in a single pass even when peer-owned handles were later mapped above borrowed
    /// handles.
    pub fn peer_borrowed_floor(&self, subregion: Subregion) -> (floor: usize)
        requires
            self.inv(),
        ensures
            floor <= self.spec_slots_of(Self::spec_peer(subregion)).len(),
            forall|i: int|
                0 <= i < floor ==> (#[trigger] self.spec_slots_of(Self::spec_peer(subregion))[i]).owner
                    != subregion,
            floor < self.spec_slots_of(Self::spec_peer(subregion)).len() ==>
                self.spec_slots_of(Self::spec_peer(subregion))[floor as int].owner == subregion,
    {
        let peer_slots = match subregion {
            Subregion::Immutable => &self.rw_slots,
            Subregion::Mutable => &self.ro_slots,
        };
        let mut i: usize = 0;
        while i < peer_slots.len()
            invariant
                0 <= i <= peer_slots@.len(),
                peer_slots@ == self.spec_slots_of(Self::spec_peer(subregion)),
                forall|k: int| 0 <= k < i ==> (#[trigger] peer_slots@[k]).owner != subregion,
            decreases peer_slots@.len() - i,
        {
            if subregion_eq(peer_slots[i].owner, subregion) {
                return i;
            }
            i = i + 1;
        }
        i
    }

    /// Specification of [`Self::relocation_plan`]: `(borrowed_slots, aliases)` matches the
    /// subregion-local parked indices and alias pairs of [`relocate::spec_plan`].
    pub closed spec fn spec_relocation_plan(
        self,
        subregion: Subregion,
        borrowed_slots: Seq<usize>,
        aliases: Seq<(usize, usize)>,
    ) -> bool {
        exists|kept: Seq<SlotHandle>, parked: Seq<SlotHandle>, aliases_at: Seq<(usize, usize)>|
            relocate::spec_plan(
                self.spec_slots_of(subregion),
                subregion,
                0,
                kept,
                parked,
                borrowed_slots,
                aliases,
                aliases_at,
            )
    }

    /// Verified read-only relocation plan for `subregion`: returns `(borrowed_slots, aliases)` in
    /// subregion-local slot coordinates — the exact parked slot indices and `(src_slot, dst_slot)`
    /// alias pairs that [`DualPoolInput::Relocate`] establishes.
    pub fn relocation_plan(&self, subregion: Subregion) -> (res: (Vec<usize>, Vec<(usize, usize)>))
        requires
            self.inv(),
        ensures
            self.spec_relocation_plan(subregion, res.0@, res.1@),
    {
        let (_kept, _parked, parked_at, aliases, _aliases_at) = match subregion {
            Subregion::Immutable => relocate::plan(&self.ro_slots, subregion, 0),
            Subregion::Mutable => relocate::plan(&self.rw_slots, subregion, 0),
        };
        proof {
            assert(relocate::spec_plan(
                self.spec_slots_of(subregion),
                subregion,
                0,
                _kept@,
                _parked@,
                parked_at@,
                aliases@,
                _aliases_at@,
            ));
        }
        (parked_at, aliases)
    }

    /// Contiguous `subregion`-owned handles sitting directly below `borrowed_tail` peer-owned tail
    /// handles in `subregion`'s mapped slots.
    fn owned_tail_below_borrowed(&self, subregion: Subregion, borrowed_tail: usize) -> (n: usize)
        requires
            self.inv(),
            borrowed_tail <= self.spec_slots_of(subregion).len(),
        ensures
            n <= self.spec_slots_of(subregion).len() - borrowed_tail,
            n < self.spec_slots_of(subregion).len() - borrowed_tail ==>
                self.spec_slots_of(subregion)[(self.spec_slots_of(subregion).len() as int) - (borrowed_tail as int) - (n as int) - 1].owner != subregion,
    {
        let slots = match subregion {
            Subregion::Immutable => &self.ro_slots,
            Subregion::Mutable => &self.rw_slots,
        };
        let mut idx: usize = slots.len() - borrowed_tail;
        let mut count: usize = 0;
        while idx > 0
            invariant
                0 <= idx <= slots@.len() - borrowed_tail,
                count == (slots@.len() - borrowed_tail) - idx,
                slots@ == self.spec_slots_of(subregion),
                slots@.len() <= usize::MAX / 2,
            decreases idx,
        {
            if !subregion_eq(slots[idx - 1].owner, subregion) {
                return count;
            }
            count = count + 1;
            idx = idx - 1;
        }
        count
    }

    /// Exact post-detach mapped slot count of `subregion` if `Detach(subregion, keep_owned)` runs,
    /// or `None` when segmented `Immutable` must release handles while `Mutable` still borrows
    /// `Immutable`-owned handles (`BorrowedByPeer`).
    pub fn detach_mapped_after(&self, subregion: Subregion, keep_owned: usize) -> (res: Option<usize>)
        requires
            self.inv(),
        ensures
            match res {
                Some(after) => after <= self.spec_slots_of(subregion).len(),
                None => matches!(subregion, Subregion::Immutable)
                    && self.spec_total_owned(subregion) > keep_owned as nat
                    && self.spec_peer_borrowed(subregion) > 0,
            },
    {
        let mapped_before = self.mapped_held(subregion);
        let owned = self.owned_count(subregion);
        if owned <= keep_owned {
            return Some(mapped_before);
        }
        let peer_borrowed = self.borrowed_by_peer(subregion);
        if subregion_eq(subregion, Subregion::Immutable) && peer_borrowed > 0 {
            return None;
        }
        let effective_keep = if keep_owned >= peer_borrowed {
            keep_owned
        } else {
            peer_borrowed
        };
        if owned <= effective_keep {
            return Some(mapped_before);
        }
        let to_release = owned - effective_keep;
        let free_owned = self.parked_owned(subregion);
        if to_release <= free_owned {
            return Some(mapped_before);
        }
        let need_mapped = to_release - free_owned;
        let park_tail = self.borrowed_tail_count(subregion);
        let avail_owned = self.owned_tail_below_borrowed(subregion, park_tail);
        let release_mapped = if need_mapped <= avail_owned {
            need_mapped
        } else {
            avail_owned
        };
        Some(mapped_before - park_tail - release_mapped)
    }

    /// Number of contiguous borrowed peer-owned segments at the tail of `subregion`'s mapped slots.
    pub fn borrowed_tail_count(&self, subregion: Subregion) -> (n: usize)
        requires
            self.inv(),
        ensures
            n <= match subregion {
                Subregion::Immutable => self.spec_ro_slots().len(),
                Subregion::Mutable => self.spec_rw_slots().len(),
            },
    {
        let slots = match subregion {
            Subregion::Immutable => &self.ro_slots,
            Subregion::Mutable => &self.rw_slots,
        };
        let mut count: usize = 0;
        let mut idx: usize = slots.len();
        while idx > 0
            invariant
                0 <= idx <= slots@.len(),
                slots@.len() <= usize::MAX / 2,
                count == slots@.len() - idx,
            decreases idx,
        {
            if subregion_eq(slots[idx - 1].owner, subregion) {
                break;
            }
            count = count + 1;
            idx = idx - 1;
        }
        count
    }

    fn vec_contains_id(slots: &Vec<SlotHandle>, id: u64) -> (found: bool)
        ensures
            found == seq_contains_id(slots@, id),
    {
        let mut i: usize = 0;
        while i < slots.len()
            invariant
                0 <= i <= slots@.len(),
                forall|k: int| 0 <= k < i ==> (#[trigger] slots@[k]).handle_id != id,
            decreases slots@.len() - i,
        {
            if slots[i].handle_id == id {
                return true;
            }
            i = i + 1;
        }
        false
    }

    fn contains_id(&self, id: u64) -> (found: bool)
        requires
            self.inv(),
        ensures
            found == (seq_contains_id(self.spec_ro_slots(), id)
                || seq_contains_id(self.spec_rw_slots(), id)
                || seq_contains_id(self.spec_free_slots(), id)),
    {
        Self::vec_contains_id(&self.ro_slots, id)
            || Self::vec_contains_id(&self.rw_slots, id)
            || Self::vec_contains_id(&self.free_slots, id)
    }

    fn refuse(&mut self, rule: DualPoolRule)
        requires
            old(self).inv(),
        ensures
            final(self).inv(),
            final(self).capacity == old(self).capacity,
            final(self).ro_slots == old(self).ro_slots,
            final(self).rw_slots == old(self).rw_slots,
            final(self).free_slots == old(self).free_slots,
            final(self).pending == old(self).pending,
            final(self).aliases == old(self).aliases,
            final(self).spec_outputs() == old(self).spec_outputs().push(DualPoolOutput::Refused { rule }),
    {
        self.outputs.push_back(DualPoolOutput::Refused { rule });
    }

    fn seed_mapped(&mut self, subregion: Subregion, handle: SlotHandle)
        requires
            old(self).inv(),
        ensures
            final(self).inv(),
            final(self).spec_outputs().len() == old(self).spec_outputs().len() + 1,
            (old(self).spec_pending() is None
                && handle.wf()
                && old(self).spec_ro_slots().len() + old(self).spec_rw_slots().len()
                    + old(self).spec_free_slots().len() < old(self).spec_capacity()
                && !seq_contains_id(old(self).spec_ro_slots(), handle.handle_id)
                && !seq_contains_id(old(self).spec_rw_slots(), handle.handle_id)
                && !seq_contains_id(old(self).spec_free_slots(), handle.handle_id)) ==> {
                &&& final(self).spec_slots_of(subregion)
                    == old(self).spec_slots_of(subregion).push(handle)
                &&& final(self).spec_slots_of(Self::spec_peer(subregion))
                    == old(self).spec_slots_of(Self::spec_peer(subregion))
                &&& final(self).spec_free_slots() == old(self).spec_free_slots()
                &&& final(self).spec_outputs()
                    == old(self).spec_outputs().push(DualPoolOutput::Seeded {
                        subregion,
                        slot_idx: old(self).spec_slots_of(subregion).len() as usize,
                        handle_id: handle.handle_id,
                    })
            },
    {
        if self.pending.is_some() {
            return self.refuse(DualPoolRule::ActiveRetire);
        }
        if handle.column != owner_column(handle.owner) {
            return self.refuse(DualPoolRule::InvalidColumn);
        }
        if self.total_held() >= self.capacity {
            return self.refuse(DualPoolRule::Capacity);
        }
        if self.contains_id(handle.handle_id) {
            return self.refuse(DualPoolRule::DuplicateHandle);
        }
        let slot_idx = match subregion {
            Subregion::Immutable => {
                let idx = self.ro_slots.len();
                self.ro_slots.push(handle);
                idx
            }
            Subregion::Mutable => {
                let idx = self.rw_slots.len();
                self.rw_slots.push(handle);
                idx
            }
        };
        self.outputs.push_back(DualPoolOutput::Seeded {
            subregion,
            slot_idx,
            handle_id: handle.handle_id,
        });
    }

    fn allocate_parked(&mut self, handle: SlotHandle, front: bool)
        requires
            old(self).inv(),
        ensures
            final(self).inv(),
            final(self).spec_ro_slots() == old(self).spec_ro_slots(),
            final(self).spec_rw_slots() == old(self).spec_rw_slots(),
            final(self).spec_outputs().len() == old(self).spec_outputs().len() + 1,
            (handle.wf()
                && old(self).spec_ro_slots().len() + old(self).spec_rw_slots().len()
                    + old(self).spec_free_slots().len() < old(self).spec_capacity()
                && !seq_contains_id(old(self).spec_ro_slots(), handle.handle_id)
                && !seq_contains_id(old(self).spec_rw_slots(), handle.handle_id)
                && !seq_contains_id(old(self).spec_free_slots(), handle.handle_id)) ==> {
                &&& final(self).spec_free_slots().len() == old(self).spec_free_slots().len() + 1
                &&& final(self).spec_outputs()
                    == old(self).spec_outputs().push(DualPoolOutput::Parked {
                        handle_id: handle.handle_id,
                        front,
                    })
            },
    {
        if handle.column != owner_column(handle.owner) {
            return self.refuse(DualPoolRule::InvalidColumn);
        }
        if self.total_held() >= self.capacity {
            return self.refuse(DualPoolRule::Capacity);
        }
        if self.contains_id(handle.handle_id) {
            return self.refuse(DualPoolRule::DuplicateHandle);
        }
        if front {
            self.free_slots.insert(0, handle);
        } else {
            self.free_slots.push(handle);
        }
        self.outputs.push_back(DualPoolOutput::Parked {
            handle_id: handle.handle_id,
            front,
        });
    }

    /// Selects `count` distinct pre-operation indices from `self.free_slots` for `MapFree`,
    /// taking `target`-owned handles first (`OwnerFirstMapFree`) in ordinal-preserving scan order
    /// (front-to-back for `Immutable`, back-to-front for `Mutable`) before borrowing peer-owned
    /// handles. Returns `(parked_indices, chosen_mask)`.
    fn select_free_indices(&self, target: Subregion, count: usize) -> (res: (Vec<usize>, Vec<bool>))
        requires
            self.inv(),
            count > 0,
            count <= self.free_slots@.len(),
        ensures
            res.0@.len() == count,
            res.1@.len() == self.free_slots@.len(),
            spec_count_true(res.1@) == count as nat,
            forall|a: int| 0 <= a < res.0@.len() ==> {
                &&& (#[trigger] res.0@[a]) < self.free_slots@.len()
                &&& res.1@[res.0@[a] as int]
            },
            forall|a: int, b: int|
                0 <= a < res.0@.len() && 0 <= b < res.0@.len() && a != b ==> res.0@[a] != res.0@[b],
            self.spec_parked_owned(target) >= count as nat ==> forall|a: int|
                0 <= a < res.0@.len() ==> self.free_slots@[res.0@[a] as int].owner == target,
    {
        let n = self.free_slots.len();
        let mut chosen: Vec<bool> = Vec::new();
        let mut ci: usize = 0;
        while ci < n
            invariant
                0 <= ci <= n,
                n == self.free_slots@.len(),
                chosen@.len() == ci,
                forall|j: int| 0 <= j < ci ==> !chosen@[j],
            decreases n - ci,
        {
            chosen.push(false);
            ci = ci + 1;
        }
        proof {
            lemma_count_true_all_false(chosen@);
        }

        let mut selected: Vec<usize> = Vec::new();
        match target {
            Subregion::Immutable => {
                // Pass 1 (front-to-back): prefer `Immutable`-owned handles in ascending ordinal order.
                let mut k: usize = 0;
                while k < n && selected.len() < count
                    invariant
                        self.inv(),
                        n == self.free_slots@.len(),
                        0 <= k <= n,
                        count <= n,
                        chosen@.len() == n,
                        selected@.len() <= count,
                        spec_count_true(chosen@) == selected@.len() as nat,
                        spec_count_owned(self.free_slots@.subrange(0, k as int), target)
                            == selected@.len() as nat,
                        forall|a: int| 0 <= a < selected@.len() ==> {
                            &&& (#[trigger] selected@[a]) < k
                            &&& chosen@[selected@[a] as int]
                            &&& self.free_slots@[selected@[a] as int].owner == target
                        },
                        forall|a: int, b: int|
                            0 <= a < selected@.len() && 0 <= b < selected@.len() && a != b
                                ==> selected@[a] != selected@[b],
                        forall|j: int| k <= j < n ==> !chosen@[j],
                    decreases n - k,
                {
                    let h = self.free_slots[k];
                    proof {
                        let prev = self.free_slots@.subrange(0, k as int);
                        let next = self.free_slots@.subrange(0, (k + 1) as int);
                        assert(next =~= prev.push(h));
                        lemma_count_owned_push(prev, h, target);
                    }
                    if subregion_eq(h.owner, target) {
                        proof {
                            lemma_count_true_set_true(chosen@, k as int);
                        }
                        chosen.set(k, true);
                        selected.push(k);
                    }
                    k = k + 1;
                }
                proof {
                    if selected@.len() < count {
                        assert(k == n);
                        assert(self.free_slots@.subrange(0, n as int) =~= self.free_slots@);
                        assert(selected@.len() as nat == self.spec_parked_owned(target));
                    }
                }
                // Pass 2 (front-to-back): only if fewer than `count` `Immutable` handles exist,
                // fill remaining slots with unchosen (peer-owned) handles.
                let mut m: usize = 0;
                while m < n && selected.len() < count
                    invariant
                        self.inv(),
                        n == self.free_slots@.len(),
                        0 <= m <= n,
                        count <= n,
                        chosen@.len() == n,
                        selected@.len() <= count,
                        spec_count_true(chosen@) == selected@.len() as nat,
                        forall|a: int| 0 <= a < selected@.len() ==> {
                            &&& (#[trigger] selected@[a]) < n
                            &&& chosen@[selected@[a] as int]
                        },
                        forall|a: int, b: int|
                            0 <= a < selected@.len() && 0 <= b < selected@.len() && a != b
                                ==> selected@[a] != selected@[b],
                        forall|j: int| 0 <= j < m ==> chosen@[j],
                        self.spec_parked_owned(target) >= count as nat ==> {
                            &&& selected@.len() == count
                            &&& forall|a: int| 0 <= a < selected@.len()
                                ==> self.free_slots@[selected@[a] as int].owner == target
                        },
                    decreases n - m,
                {
                    if !chosen[m] {
                        proof {
                            lemma_count_true_set_true(chosen@, m as int);
                        }
                        chosen.set(m, true);
                        selected.push(m);
                    }
                    m = m + 1;
                }
                proof {
                    if selected@.len() < count {
                        assert(m == n);
                        lemma_count_true_all_true(chosen@);
                        assert(false);
                    }
                }
            }
            Subregion::Mutable => {
                // Pass 1 (back-to-front): prefer `Mutable`-owned handles in ascending ordinal order.
                let mut rem: usize = n;
                while rem > 0 && selected.len() < count
                    invariant
                        self.inv(),
                        n == self.free_slots@.len(),
                        0 <= rem <= n,
                        count <= n,
                        chosen@.len() == n,
                        selected@.len() <= count,
                        spec_count_true(chosen@) == selected@.len() as nat,
                        spec_count_owned(self.free_slots@.subrange(rem as int, n as int), target)
                            == selected@.len() as nat,
                        forall|a: int| 0 <= a < selected@.len() ==> {
                            &&& rem <= (#[trigger] selected@[a])
                            &&& selected@[a] < n
                            &&& chosen@[selected@[a] as int]
                            &&& self.free_slots@[selected@[a] as int].owner == target
                        },
                        forall|a: int, b: int|
                            0 <= a < selected@.len() && 0 <= b < selected@.len() && a != b
                                ==> selected@[a] != selected@[b],
                        forall|j: int| 0 <= j < rem ==> !chosen@[j],
                    decreases rem,
                {
                    let idx = rem - 1;
                    let h = self.free_slots[idx];
                    proof {
                        let tail = self.free_slots@.subrange(rem as int, n as int);
                        let next = self.free_slots@.subrange(idx as int, n as int);
                        let one = seq![h];
                        assert(next =~= one + tail);
                        lemma_count_owned_concat(one, tail, target);
                        lemma_count_owned_singleton(h, target);
                    }
                    if subregion_eq(h.owner, target) {
                        proof {
                            lemma_count_true_set_true(chosen@, idx as int);
                        }
                        chosen.set(idx, true);
                        selected.push(idx);
                    }
                    rem = idx;
                }
                proof {
                    if selected@.len() < count {
                        assert(rem == 0);
                        assert(self.free_slots@.subrange(0, n as int) =~= self.free_slots@);
                        assert(selected@.len() as nat == self.spec_parked_owned(target));
                    }
                }
                // Pass 2 (back-to-front): only if fewer than `count` `Mutable` handles exist,
                // fill remaining slots with unchosen (peer-owned) handles.
                let mut rem2: usize = n;
                while rem2 > 0 && selected.len() < count
                    invariant
                        self.inv(),
                        n == self.free_slots@.len(),
                        0 <= rem2 <= n,
                        count <= n,
                        chosen@.len() == n,
                        selected@.len() <= count,
                        spec_count_true(chosen@) == selected@.len() as nat,
                        forall|a: int| 0 <= a < selected@.len() ==> {
                            &&& (#[trigger] selected@[a]) < n
                            &&& chosen@[selected@[a] as int]
                        },
                        forall|a: int, b: int|
                            0 <= a < selected@.len() && 0 <= b < selected@.len() && a != b
                                ==> selected@[a] != selected@[b],
                        forall|j: int| rem2 <= j < n ==> chosen@[j],
                        self.spec_parked_owned(target) >= count as nat ==> {
                            &&& selected@.len() == count
                            &&& forall|a: int| 0 <= a < selected@.len()
                                ==> self.free_slots@[selected@[a] as int].owner == target
                        },
                    decreases rem2,
                {
                    let idx = rem2 - 1;
                    if !chosen[idx] {
                        proof {
                            lemma_count_true_set_true(chosen@, idx as int);
                        }
                        chosen.set(idx, true);
                        selected.push(idx);
                    }
                    rem2 = idx;
                }
                proof {
                    if selected@.len() < count {
                        assert(rem2 == 0);
                        lemma_count_true_all_true(chosen@);
                        assert(false);
                    }
                }
            }
        }
        (selected, chosen)
    }

    fn map_free(&mut self, target: Subregion, count: usize)
        requires
            old(self).inv(),
        ensures
            final(self).inv(),
            // OwnerFirstMapFree: when at least `count` `target`-owned handles are parked in
            // `free_slots`, every newly mapped slot is owned by `target` (zero peer borrowing).
            (old(self).spec_pending() is None
                && count > 0
                && count <= old(self).spec_free_slots().len()
                && old(self).spec_parked_owned(target) >= count as nat) ==> {
                &&& final(self).spec_slots_of(target).len()
                    == old(self).spec_slots_of(target).len() + count
                &&& forall|i: int|
                    old(self).spec_slots_of(target).len() <= i
                        < final(self).spec_slots_of(target).len()
                        ==> (#[trigger] final(self).spec_slots_of(target)[i]).owner == target
            },
    {
        if self.pending.is_some() {
            return self.refuse(DualPoolRule::ActiveRetire);
        }
        if count == 0 {
            return self.refuse(DualPoolRule::ZeroCount);
        }
        if count > self.free_slots.len() {
            return self.refuse(DualPoolRule::Underflow);
        }
        let (parked_indices, chosen) = self.select_free_indices(target, count);
        let ghost old_ro = self.ro_slots@;
        let ghost old_rw = self.rw_slots@;
        let ghost old_free = self.free_slots@;
        let dst_start = match target {
            Subregion::Immutable => self.ro_slots.len(),
            Subregion::Mutable => self.rw_start_index() + self.rw_slots.len(),
        };

        // Append selected handles into `target`'s mapped slots in exact `parked_indices` order.
        match target {
            Subregion::Immutable => {
                let mut i: usize = 0;
                while i < count
                    invariant
                        self.pending is None,
                        self.capacity == old(self).capacity,
                        self.capacity <= usize::MAX / 2 - 2,
                        self.outputs.wf(),
                        self.rw_slots@ == old_rw,
                        self.free_slots@ == old_free,
                        old_ro.len() + old_rw.len() + old_free.len() <= self.capacity,
                        0 <= i <= count,
                        count <= old_free.len(),
                        parked_indices@.len() == count,
                        chosen@.len() == old_free.len(),
                        self.ro_slots@.len() == old_ro.len() + i,
                        self.ro_slots@.subrange(0, old_ro.len() as int) =~= old_ro,
                        forall|k: int| 0 <= k < i ==>
                            self.ro_slots@[old_ro.len() + k] == old_free[parked_indices@[k] as int],
                        seq_slots_wf(self.ro_slots@),
                        seq_unique_ids(self.ro_slots@),
                        seqs_disjoint_ids(self.ro_slots@, old_rw),
                        forall|a: int| 0 <= a < parked_indices@.len() ==> {
                            &&& (#[trigger] parked_indices@[a]) < old_free.len()
                            &&& chosen@[parked_indices@[a] as int]
                        },
                        forall|a: int, b: int|
                            0 <= a < parked_indices@.len() && 0 <= b < parked_indices@.len() && a != b
                                ==> parked_indices@[a] != parked_indices@[b],
                        seq_slots_wf(old_free),
                        seq_unique_ids(old_free),
                        seqs_disjoint_ids(old_ro, old_free),
                        seqs_disjoint_ids(old_rw, old_free),
                    decreases count - i,
                {
                    let idx = parked_indices[i];
                    let h = self.free_slots[idx];
                    let ghost pre_ro = self.ro_slots@;
                    self.ro_slots.push(h);
                    proof {
                        assert(seq_unique_ids(self.ro_slots@)) by {
                            assert forall|a: int, b: int|
                                0 <= a < self.ro_slots@.len()
                                    && 0 <= b < self.ro_slots@.len()
                                    && a != b
                                implies (#[trigger] self.ro_slots@[a]).handle_id
                                    != (#[trigger] self.ro_slots@[b]).handle_id by {
                                if a < pre_ro.len() && b < pre_ro.len() {
                                    assert(self.ro_slots@[a] == pre_ro[a]);
                                    assert(self.ro_slots@[b] == pre_ro[b]);
                                } else {
                                    let other = if a == pre_ro.len() { b } else { a };
                                    assert(self.ro_slots@[pre_ro.len() as int] == old_free[idx as int]);
                                    if other < old_ro.len() {
                                        assert(self.ro_slots@[other] == old_ro[other]);
                                    } else {
                                        let k = other - old_ro.len();
                                        let oi = parked_indices@[k] as int;
                                        assert(self.ro_slots@[other] == old_free[oi]);
                                        assert(oi != idx as int);
                                    }
                                }
                            };
                        };
                    }
                    i = i + 1;
                }
            }
            Subregion::Mutable => {
                let mut i: usize = 0;
                while i < count
                    invariant
                        self.pending is None,
                        self.capacity == old(self).capacity,
                        self.capacity <= usize::MAX / 2 - 2,
                        self.outputs.wf(),
                        self.ro_slots@ == old_ro,
                        self.free_slots@ == old_free,
                        old_ro.len() + old_rw.len() + old_free.len() <= self.capacity,
                        0 <= i <= count,
                        count <= old_free.len(),
                        parked_indices@.len() == count,
                        chosen@.len() == old_free.len(),
                        self.rw_slots@.len() == old_rw.len() + i,
                        self.rw_slots@.subrange(0, old_rw.len() as int) =~= old_rw,
                        forall|k: int| 0 <= k < i ==>
                            self.rw_slots@[old_rw.len() + k] == old_free[parked_indices@[k] as int],
                        seq_slots_wf(self.rw_slots@),
                        seq_unique_ids(self.rw_slots@),
                        seqs_disjoint_ids(old_ro, self.rw_slots@),
                        forall|a: int| 0 <= a < parked_indices@.len() ==> {
                            &&& (#[trigger] parked_indices@[a]) < old_free.len()
                            &&& chosen@[parked_indices@[a] as int]
                        },
                        forall|a: int, b: int|
                            0 <= a < parked_indices@.len() && 0 <= b < parked_indices@.len() && a != b
                                ==> parked_indices@[a] != parked_indices@[b],
                        seq_slots_wf(old_free),
                        seq_unique_ids(old_free),
                        seqs_disjoint_ids(old_ro, old_free),
                        seqs_disjoint_ids(old_rw, old_free),
                    decreases count - i,
                {
                    let idx = parked_indices[i];
                    let h = self.free_slots[idx];
                    let ghost pre_rw = self.rw_slots@;
                    self.rw_slots.push(h);
                    proof {
                        assert(seq_unique_ids(self.rw_slots@)) by {
                            assert forall|a: int, b: int|
                                0 <= a < self.rw_slots@.len()
                                    && 0 <= b < self.rw_slots@.len()
                                    && a != b
                                implies (#[trigger] self.rw_slots@[a]).handle_id
                                    != (#[trigger] self.rw_slots@[b]).handle_id by {
                                if a < pre_rw.len() && b < pre_rw.len() {
                                    assert(self.rw_slots@[a] == pre_rw[a]);
                                    assert(self.rw_slots@[b] == pre_rw[b]);
                                } else {
                                    let other = if a == pre_rw.len() { b } else { a };
                                    assert(self.rw_slots@[pre_rw.len() as int] == old_free[idx as int]);
                                    if other < old_rw.len() {
                                        assert(self.rw_slots@[other] == old_rw[other]);
                                    } else {
                                        let k = other - old_rw.len();
                                        let oi = parked_indices@[k] as int;
                                        assert(self.rw_slots@[other] == old_free[oi]);
                                        assert(oi != idx as int);
                                    }
                                }
                            };
                        };
                    }
                    i = i + 1;
                }
            }
        }

        // Compact remaining unchosen handles into `new_free`, preserving their relative order.
        let mut new_free: Vec<SlotHandle> = Vec::new();
        let ghost mut ghost_src: Seq<int> = Seq::empty();
        let mut j: usize = 0;
        while j < self.free_slots.len()
            invariant
                self.free_slots@ == old_free,
                chosen@.len() == old_free.len(),
                0 <= j <= old_free.len(),
                new_free@.len() + spec_count_true(chosen@.subrange(0, j as int)) == j as nat,
                ghost_src.len() == new_free@.len(),
                forall|a: int| 0 <= a < new_free@.len() ==> {
                    &&& 0 <= (#[trigger] ghost_src[a]) < j
                    &&& !chosen@[ghost_src[a]]
                    &&& new_free@[a] == old_free[ghost_src[a]]
                },
                forall|a: int, b: int|
                    0 <= a < new_free@.len() && 0 <= b < new_free@.len() && a < b
                        ==> ghost_src[a] < ghost_src[b],
            decreases old_free.len() - j,
        {
            let flag = chosen[j];
            proof {
                let prev = chosen@.subrange(0, j as int);
                let next = chosen@.subrange(0, (j + 1) as int);
                assert(next =~= prev.push(flag));
                lemma_count_true_push(prev, flag);
            }
            if !flag {
                new_free.push(self.free_slots[j]);
                proof {
                    ghost_src = ghost_src.push(j as int);
                }
            }
            j = j + 1;
        }
        proof {
            assert(chosen@.subrange(0, old_free.len() as int) =~= chosen@);
            assert(new_free@.len() == old_free.len() - count);
        }
        self.free_slots = new_free;
        proof {
            assert(seq_slots_wf(self.free_slots@)) by {
                assert forall|a: int| 0 <= a < self.free_slots@.len() implies (#[trigger] self.free_slots@[a]).wf() by {
                    let src = ghost_src[a];
                    assert(self.free_slots@[a] == old_free[src]);
                };
            };
            assert(seq_unique_ids(self.free_slots@)) by {
                assert forall|a: int, b: int|
                    0 <= a < self.free_slots@.len() && 0 <= b < self.free_slots@.len() && a != b
                    implies (#[trigger] self.free_slots@[a]).handle_id
                        != (#[trigger] self.free_slots@[b]).handle_id by {
                    let sa = ghost_src[a];
                    let sb = ghost_src[b];
                    if a < b {
                        assert(sa < sb);
                    } else {
                        assert(sb < sa);
                    }
                    assert(self.free_slots@[a] == old_free[sa]);
                    assert(self.free_slots@[b] == old_free[sb]);
                };
            };
            assert(seqs_disjoint_ids(self.ro_slots@, self.free_slots@)) by {
                assert forall|a: int, b: int|
                    0 <= a < self.ro_slots@.len() && 0 <= b < self.free_slots@.len()
                    implies (#[trigger] self.ro_slots@[a]).handle_id
                        != (#[trigger] self.free_slots@[b]).handle_id by {
                    let sb = ghost_src[b];
                    assert(self.free_slots@[b] == old_free[sb]);
                    assert(!chosen@[sb]);
                    if a < old_ro.len() {
                        assert(self.ro_slots@[a] == old_ro[a]);
                    } else {
                        let k = a - old_ro.len();
                        let sa = parked_indices@[k] as int;
                        assert(self.ro_slots@[a] == old_free[sa]);
                        assert(chosen@[sa]);
                        assert(sa != sb);
                    }
                };
            };
            assert(seqs_disjoint_ids(self.rw_slots@, self.free_slots@)) by {
                assert forall|a: int, b: int|
                    0 <= a < self.rw_slots@.len() && 0 <= b < self.free_slots@.len()
                    implies (#[trigger] self.rw_slots@[a]).handle_id
                        != (#[trigger] self.free_slots@[b]).handle_id by {
                    let sb = ghost_src[b];
                    assert(self.free_slots@[b] == old_free[sb]);
                    assert(!chosen@[sb]);
                    if a < old_rw.len() {
                        assert(self.rw_slots@[a] == old_rw[a]);
                    } else {
                        let k = a - old_rw.len();
                        let sa = parked_indices@[k] as int;
                        assert(self.rw_slots@[a] == old_free[sa]);
                        assert(chosen@[sa]);
                        assert(sa != sb);
                    }
                };
            };
            if old(self).spec_parked_owned(target) >= count as nat {
                assert forall|i: int|
                    old(self).spec_slots_of(target).len() <= i
                        < self.spec_slots_of(target).len()
                    implies (#[trigger] self.spec_slots_of(target)[i]).owner == target by {
                    let k = i - old(self).spec_slots_of(target).len();
                    assert(self.spec_slots_of(target)[i] == old_free[parked_indices@[k] as int]);
                };
            }
        }
        self.outputs.push_back(DualPoolOutput::MapFree {
            target,
            dst_start,
            count,
            parked_indices,
        });
    }

    fn begin_retire(&mut self, kind: RetireKind, count: usize)
        requires
            old(self).inv(),
        ensures
            final(self).inv(),
            final(self).spec_ro_slots() == old(self).spec_ro_slots(),
            final(self).spec_rw_slots() == old(self).spec_rw_slots(),
            final(self).spec_free_slots() == old(self).spec_free_slots(),
            final(self).spec_outputs().len() == old(self).spec_outputs().len() + 1,
            // A relocation's retirement begins only by `Relocate`, which maps the aliases it
            // retires.
            kind is Relocate ==> {
                &&& final(self).spec_pending() == old(self).spec_pending()
                &&& final(self).spec_outputs()
                    == old(self).spec_outputs().push(DualPoolOutput::Refused {
                        rule: DualPoolRule::Relocating,
                    })
            },
            (old(self).spec_pending() is None
                && !(kind is Relocate)
                && count > 0
                && count <= old(self).spec_slots_of(spec_retire_source(kind)).len()) ==> {
                let source = spec_retire_source(kind);
                let new_units = (old(self).spec_slots_of(source).len() - count) as usize;
                &&& final(self).spec_pending() == Some(RetireState {
                    kind,
                    count,
                    new_extent_units: new_units,
                    lease_drained: false,
                    publish_drained: !spec_needs_publish_drain(kind),
                })
                &&& final(self).spec_outputs()
                    == old(self).spec_outputs().push(DualPoolOutput::ShrinkExtent {
                        source,
                        new_units,
                    })
            },
    {
        if let RetireKind::Relocate(_) = kind {
            return self.refuse(DualPoolRule::Relocating);
        }
        if self.pending.is_some() {
            return self.refuse(DualPoolRule::ActiveRetire);
        }
        if count == 0 {
            return self.refuse(DualPoolRule::ZeroCount);
        }
        let source = retire_source(kind);
        let src_len = match source {
            Subregion::Immutable => self.ro_slots.len(),
            Subregion::Mutable => self.rw_slots.len(),
        };
        if count > src_len {
            return self.refuse(DualPoolRule::Underflow);
        }
        let new_units = src_len - count;
        self.pending = Some(RetireState {
            kind,
            count,
            new_extent_units: new_units,
            lease_drained: false,
            publish_drained: !needs_publish_drain(kind),
        });
        self.outputs.push_back(DualPoolOutput::ShrinkExtent { source, new_units });
    }

    fn observe_lease_drain(&mut self)
        requires
            old(self).inv(),
        ensures
            final(self).inv(),
            final(self).spec_ro_slots() == old(self).spec_ro_slots(),
            final(self).spec_rw_slots() == old(self).spec_rw_slots(),
            final(self).spec_free_slots() == old(self).spec_free_slots(),
            match old(self).spec_pending() {
                None => final(self).spec_pending() is None
                    && final(self).spec_outputs()
                        == old(self).spec_outputs().push(DualPoolOutput::Refused {
                            rule: DualPoolRule::NoActiveRetire,
                        }),
                Some(p) => final(self).spec_pending() == Some(RetireState { lease_drained: true, ..p })
                    && final(self).spec_outputs() == old(self).spec_outputs(),
            },
    {
        match self.pending {
            None => self.refuse(DualPoolRule::NoActiveRetire),
            Some(mut p) => {
                p.lease_drained = true;
                self.pending = Some(p);
            }
        }
    }

    fn observe_publish_drain(&mut self)
        requires
            old(self).inv(),
        ensures
            final(self).inv(),
            final(self).spec_ro_slots() == old(self).spec_ro_slots(),
            final(self).spec_rw_slots() == old(self).spec_rw_slots(),
            final(self).spec_free_slots() == old(self).spec_free_slots(),
            match old(self).spec_pending() {
                None => final(self).spec_pending() is None
                    && final(self).spec_outputs()
                        == old(self).spec_outputs().push(DualPoolOutput::Refused {
                            rule: DualPoolRule::NoActiveRetire,
                        }),
                Some(p) => final(self).spec_pending()
                    == Some(RetireState { publish_drained: true, ..p })
                    && final(self).spec_outputs() == old(self).spec_outputs(),
            },
    {
        match self.pending {
            None => self.refuse(DualPoolRule::NoActiveRetire),
            Some(mut p) => {
                p.publish_drained = true;
                self.pending = Some(p);
            }
        }
    }

    fn cancel_retire(&mut self)
        requires
            old(self).inv(),
        ensures
            final(self).inv(),
            final(self).spec_ro_slots() == old(self).spec_ro_slots(),
            final(self).spec_rw_slots() == old(self).spec_rw_slots(),
            final(self).spec_free_slots() == old(self).spec_free_slots(),
            match old(self).spec_pending() {
                None => final(self).spec_pending() is None
                    && final(self).spec_outputs()
                    == old(self).spec_outputs().push(DualPoolOutput::Refused {
                        rule: DualPoolRule::NoActiveRetire,
                    }),
                // A relocation's aliases are completed, never cancelled.
                Some(p) if p.kind is Relocate => final(self).spec_pending()
                    == old(self).spec_pending()
                    && final(self).spec_aliases() == old(self).spec_aliases()
                    && final(self).spec_outputs()
                    == old(self).spec_outputs().push(DualPoolOutput::Refused {
                        rule: DualPoolRule::Relocating,
                    }),
                Some(_) => final(self).spec_pending() is None
                    && final(self).spec_outputs()
                    == old(self).spec_outputs().push(DualPoolOutput::RestoreExtent {
                        ro_units: old(self).spec_ro_slots().len() as usize,
                        rw_units: old(self).spec_rw_slots().len() as usize,
                    }),
            },
    {
        match self.pending {
            None => {
                return self.refuse(DualPoolRule::NoActiveRetire);
            }
            Some(p) => {
                if let RetireKind::Relocate(_) = p.kind {
                    return self.refuse(DualPoolRule::Relocating);
                }
            }
        }
        self.pending = None;
        self.outputs.push_back(DualPoolOutput::RestoreExtent {
            ro_units: self.ro_slots.len(),
            rw_units: self.rw_slots.len(),
        });
    }

    fn complete_retire(&mut self)
        requires
            old(self).inv(),
        ensures
            final(self).inv(),
            // SlideGuardAfterObserved: completion is strictly refused if lease or publish drain
            // was not observed.
            match old(self).spec_pending() {
                Some(p) if !p.lease_drained
                    || (spec_needs_publish_drain(p.kind) && !p.publish_drained) => {
                    &&& final(self).spec_ro_slots() == old(self).spec_ro_slots()
                    &&& final(self).spec_rw_slots() == old(self).spec_rw_slots()
                    &&& final(self).spec_free_slots() == old(self).spec_free_slots()
                    &&& final(self).spec_outputs()
                        == old(self).spec_outputs().push(DualPoolOutput::Refused {
                            rule: DualPoolRule::UnobservedDrain,
                        })
                }
                Some(p) if p.kind is Relocate => Self::spec_unaliased(*old(self), *final(self)),
                _ => true,
            },
    {
        let p = match self.pending {
            None => return self.refuse(DualPoolRule::NoActiveRetire),
            Some(p) => p,
        };
        if !p.lease_drained || (needs_publish_drain(p.kind) && !p.publish_drained) {
            return self.refuse(DualPoolRule::UnobservedDrain);
        }
        if let RetireKind::Relocate(subregion) = p.kind {
            return self.complete_relocate(subregion);
        }
        let count = p.count;
        self.pending = None;
        match p.kind {
            RetireKind::Migrate(MigrateDir::RoToRw) => {
                let src_start = self.ro_slots.len() - count;
                let dst_start = self.rw_start_index() + self.rw_slots.len();
                let mut i: usize = 0;
                while i < count
                    invariant
                        self.inv(),
                        self.pending is None,
                        0 <= i <= count,
                        self.ro_slots@.len() >= count - i,
                    decreases count - i,
                {
                    let popped = self.ro_slots.pop();
                    if let Some(h) = popped {
                        self.rw_slots.push(h);
                    }
                    i = i + 1;
                }
                self.outputs.push_back(DualPoolOutput::MoveRange {
                    direction: MigrateDir::RoToRw,
                    src_start,
                    dst_start,
                    count,
                });
            }
            RetireKind::Migrate(MigrateDir::RwToRo) => {
                let src_start = self.rw_start_index() + (self.rw_slots.len() - count);
                let dst_start = self.ro_slots.len();
                let mut i: usize = 0;
                while i < count
                    invariant
                        self.inv(),
                        self.pending is None,
                        0 <= i <= count,
                        self.rw_slots@.len() >= count - i,
                    decreases count - i,
                {
                    let popped = self.rw_slots.pop();
                    if let Some(h) = popped {
                        self.ro_slots.push(h);
                    }
                    i = i + 1;
                }
                self.outputs.push_back(DualPoolOutput::MoveRange {
                    direction: MigrateDir::RwToRo,
                    src_start,
                    dst_start,
                    count,
                });
            }
            RetireKind::Park(Subregion::Immutable) => {
                let src_start = self.ro_slots.len() - count;
                let mut i: usize = 0;
                while i < count
                    invariant
                        self.inv(),
                        self.pending is None,
                        0 <= i <= count,
                        self.ro_slots@.len() >= count - i,
                    decreases count - i,
                {
                    let popped = self.ro_slots.pop();
                    if let Some(h) = popped {
                        self.free_slots.insert(0, h);
                    }
                    i = i + 1;
                }
                self.outputs.push_back(DualPoolOutput::ParkRange {
                    source: Subregion::Immutable,
                    src_start,
                    count,
                    push_front: true,
                });
            }
            RetireKind::Park(Subregion::Mutable) => {
                let src_start = self.rw_start_index() + (self.rw_slots.len() - count);
                let mut i: usize = 0;
                while i < count
                    invariant
                        self.inv(),
                        self.pending is None,
                        0 <= i <= count,
                        self.rw_slots@.len() >= count - i,
                    decreases count - i,
                {
                    let popped = self.rw_slots.pop();
                    if let Some(h) = popped {
                        self.free_slots.push(h);
                    }
                    i = i + 1;
                }
                self.outputs.push_back(DualPoolOutput::ParkRange {
                    source: Subregion::Mutable,
                    src_start,
                    count,
                    push_front: false,
                });
            }
            // Completed by `complete_relocate` above.
            RetireKind::Relocate(_) => {}
        }
    }

    /// Symmetrical detach of `subregion` down to `keep_owned` owned handles:
    /// 0. Refuses if the peer subregion still maps any `subregion`-owned handle (`BorrowedByPeer`),
    ///    or if detaching would shrink mapped slots strictly below `bounded_mapped`
    ///    (`UnboundedMappedSlot`).
    /// 1. Removes `subregion`-owned handles from `free_slots` (descending ordinal order, returning
    ///    strictly descending `release_parked_indices`).
    /// 2. Parks any contiguous borrowed peer-owned tail handles from `subregion` into `free_slots`.
    /// 3. Removes owned tail handles from `subregion`'s mapped slots (stopping before any peer-owned
    ///    handle — NEVER releasing a handle owned by the peer subregion!).
    /// Releases up to `to_release_orig` `Immutable`-owned handles already parked in `free_slots`
    /// in descending Storage Server ordinal order (back-to-front in `free_slots`), returning
    /// `(release_parked_indices, remaining_to_release)`.
    fn detach_parked_immutable(
        &mut self,
        to_release_orig: usize,
        Ghost(free_owned): Ghost<usize>,
    ) -> (res: (Vec<usize>, usize))
        requires
            old(self).inv(),
            old(self).spec_pending() is None,
            free_owned as nat == old(self).spec_parked_owned(Subregion::Immutable),
            to_release_orig <= old(self).spec_capacity(),
        ensures
            final(self).inv(),
            final(self).spec_pending() is None,
            final(self).spec_ro_slots() == old(self).spec_ro_slots(),
            final(self).spec_rw_slots() == old(self).spec_rw_slots(),
            final(self).spec_total_owned(Subregion::Mutable)
                == old(self).spec_total_owned(Subregion::Mutable),
            res.1 as int == if to_release_orig <= free_owned {
                0int
            } else {
                to_release_orig - free_owned
            },
    {
        let mut release_parked_indices: Vec<usize> = Vec::new();
        let mut to_release = to_release_orig;
        let mut fi: usize = self.free_slots.len();
        let mut removed_parked: usize = 0;
        proof {
            assert(self.free_slots@.subrange(0, fi as int) =~= self.free_slots@);
        }
        while fi > 0 && to_release > 0
            invariant
                self.inv(),
                self.pending is None,
                0 <= fi <= self.free_slots@.len(),
                removed_parked + to_release == to_release_orig,
                to_release_orig <= self.capacity,
                self.ro_slots == old(self).ro_slots,
                self.rw_slots == old(self).rw_slots,
                self.spec_total_owned(Subregion::Mutable)
                    == old(self).spec_total_owned(Subregion::Mutable),
                spec_count_owned(self.free_slots@.subrange(0, fi as int), Subregion::Immutable)
                    + removed_parked as nat == free_owned as nat,
            decreases fi,
        {
            fi = fi - 1;
            let h_at = self.free_slots[fi];
            proof {
                let prev_sub = self.free_slots@.subrange(0, (fi + 1) as int);
                let next_sub = self.free_slots@.subrange(0, fi as int);
                assert(prev_sub =~= next_sub.push(h_at));
                lemma_count_owned_push(next_sub, h_at, Subregion::Immutable);
            }
            if subregion_eq(h_at.owner, Subregion::Immutable) {
                let ghost pre_free = self.free_slots@;
                let _h = self.free_slots.remove(fi);
                proof {
                    let left = pre_free.subrange(0, fi as int);
                    let right = pre_free.subrange((fi + 1) as int, pre_free.len() as int);
                    let one = seq![_h];
                    assert(pre_free =~= left + (one + right));
                    assert(self.free_slots@ =~= left + right);
                    assert(self.free_slots@.subrange(0, fi as int) =~= left);
                    lemma_count_owned_concat(left, one + right, Subregion::Mutable);
                    lemma_count_owned_concat(one, right, Subregion::Mutable);
                    lemma_count_owned_singleton(_h, Subregion::Mutable);
                    lemma_count_owned_concat(left, right, Subregion::Mutable);
                }
                release_parked_indices.push(fi);
                removed_parked = removed_parked + 1;
                to_release = to_release - 1;
            }
        }
        proof {
            if fi == 0 {
                assert(self.free_slots@.subrange(0, 0) =~= Seq::<SlotHandle>::empty());
                assert(removed_parked == free_owned);
            }
        }
        (release_parked_indices, to_release)
    }

    /// Releases up to `to_release_orig` `Mutable`-owned handles already parked in `free_slots` in
    /// descending Storage Server ordinal order (collecting front-to-back where highest Mutable
    /// ordinals sit, then removing in reverse so returned indices are strictly descending).
    fn detach_parked_mutable(
        &mut self,
        to_release_orig: usize,
        Ghost(free_owned): Ghost<usize>,
    ) -> (res: (Vec<usize>, usize))
        requires
            old(self).inv(),
            old(self).spec_pending() is None,
            free_owned as nat == old(self).spec_parked_owned(Subregion::Mutable),
            to_release_orig <= old(self).spec_capacity(),
        ensures
            final(self).inv(),
            final(self).spec_pending() is None,
            final(self).spec_ro_slots() == old(self).spec_ro_slots(),
            final(self).spec_rw_slots() == old(self).spec_rw_slots(),
            final(self).spec_total_owned(Subregion::Immutable)
                == old(self).spec_total_owned(Subregion::Immutable),
            res.1 as int == if to_release_orig <= free_owned {
                0int
            } else {
                to_release_orig - free_owned
            },
    {
        let ghost need_mapped: usize = if to_release_orig <= free_owned {
            0usize
        } else {
            (to_release_orig - free_owned) as usize
        };
        let mut targets: Vec<usize> = Vec::new();
        let mut k: usize = 0;
        while k < self.free_slots.len() && targets.len() < to_release_orig
            invariant
                self.inv(),
                self.pending is None,
                0 <= k <= self.free_slots@.len(),
                targets@.len() <= to_release_orig,
                targets@.len() <= k,
                self.ro_slots == old(self).ro_slots,
                self.rw_slots == old(self).rw_slots,
                spec_count_owned(self.free_slots@.subrange(0, k as int), Subregion::Mutable)
                    == targets@.len() as nat,
                forall|a: int| 0 <= a < targets@.len() ==> {
                    &&& (#[trigger] targets@[a]) < k
                    &&& self.free_slots@[targets@[a] as int].owner == Subregion::Mutable
                },
                forall|a: int, b: int|
                    0 <= a < b && b < targets@.len() ==> targets@[a] < targets@[b],
            decreases self.free_slots@.len() - k,
        {
            let h_at = self.free_slots[k];
            proof {
                let prev_sub = self.free_slots@.subrange(0, k as int);
                let next_sub = self.free_slots@.subrange(0, (k + 1) as int);
                assert(next_sub =~= prev_sub.push(h_at));
                lemma_count_owned_push(prev_sub, h_at, Subregion::Mutable);
            }
            if subregion_eq(h_at.owner, Subregion::Mutable) {
                targets.push(k);
            }
            k = k + 1;
        }
        proof {
            let left = self.free_slots@.subrange(0, k as int);
            let right = self.free_slots@.subrange(k as int, self.free_slots@.len() as int);
            assert(self.free_slots@ =~= left + right);
            lemma_count_owned_concat(left, right, Subregion::Mutable);
            if k == self.free_slots@.len() {
                assert(left =~= self.free_slots@);
                assert(targets@.len() == free_owned);
            }
            assert(targets@.len() <= free_owned);
            assert(targets@.len() == to_release_orig - need_mapped);
        }
        let mut release_parked_indices: Vec<usize> = Vec::new();
        let mut to_release = to_release_orig;
        let mut ti: usize = targets.len();
        while ti > 0
            invariant
                self.inv(),
                self.pending is None,
                0 <= ti <= targets@.len(),
                targets@.len() == to_release_orig - need_mapped,
                to_release == need_mapped + ti,
                self.ro_slots == old(self).ro_slots,
                self.rw_slots == old(self).rw_slots,
                self.spec_total_owned(Subregion::Immutable)
                    == old(self).spec_total_owned(Subregion::Immutable),
                forall|a: int| 0 <= a < ti ==> {
                    &&& (#[trigger] targets@[a]) < self.free_slots@.len()
                    &&& self.free_slots@[targets@[a] as int].owner == Subregion::Mutable
                },
                forall|a: int, b: int|
                    0 <= a < b && b < ti ==> targets@[a] < targets@[b],
            decreases ti,
        {
            ti = ti - 1;
            let idx = targets[ti];
            let ghost pre_free = self.free_slots@;
            let _h = self.free_slots.remove(idx);
            proof {
                let left = pre_free.subrange(0, idx as int);
                let right = pre_free.subrange((idx + 1) as int, pre_free.len() as int);
                let one = seq![_h];
                assert(pre_free =~= left + (one + right));
                assert(self.free_slots@ =~= left + right);
                lemma_count_owned_concat(left, one + right, Subregion::Immutable);
                lemma_count_owned_concat(one, right, Subregion::Immutable);
                lemma_count_owned_singleton(_h, Subregion::Immutable);
                lemma_count_owned_concat(left, right, Subregion::Immutable);
                assert forall|a: int| 0 <= a < ti implies {
                    &&& (#[trigger] targets@[a]) < self.free_slots@.len()
                    &&& self.free_slots@[targets@[a] as int].owner == Subregion::Mutable
                } by {
                    assert(targets@[a] < targets@[ti as int]);
                    assert(targets@[a] < idx);
                    assert(self.free_slots@[targets@[a] as int] == left[targets@[a] as int]);
                    assert(left[targets@[a] as int] == pre_free[targets@[a] as int]);
                };
            }
            release_parked_indices.push(idx);
            to_release = to_release - 1;
        }
        (release_parked_indices, to_release)
    }

    /// Appends one output event without altering any pool slot or invariant state.
    fn push_output(&mut self, out: DualPoolOutput)
        requires
            old(self).inv(),
        ensures
            final(self).inv(),
            final(self).spec_ro_slots() == old(self).spec_ro_slots(),
            final(self).spec_rw_slots() == old(self).spec_rw_slots(),
            final(self).spec_free_slots() == old(self).spec_free_slots(),
            final(self).spec_pending() == old(self).spec_pending(),
            final(self).spec_total_owned(Subregion::Immutable)
                == old(self).spec_total_owned(Subregion::Immutable),
            final(self).spec_total_owned(Subregion::Mutable)
                == old(self).spec_total_owned(Subregion::Mutable),
            final(self).spec_outputs() == old(self).spec_outputs().push(out),
    {
        self.outputs.push_back(out);
    }

    /// Parks `count` borrowed peer-owned tail handles from `subregion` into `free_slots` without
    /// altering peer handle conservation.
    fn detach_park_borrowed_tail(&mut self, subregion: Subregion, count: usize)
        requires
            old(self).inv(),
            old(self).spec_pending() is None,
            count <= old(self).spec_slots_of(subregion).len(),
        ensures
            final(self).inv(),
            final(self).spec_pending() is None,
            final(self).spec_slots_of(subregion).len()
                == old(self).spec_slots_of(subregion).len() - count,
            final(self).spec_slots_of(subregion)
                == old(self).spec_slots_of(subregion).subrange(
                    0,
                    (old(self).spec_slots_of(subregion).len() as int) - (count as int),
                ),
            final(self).spec_slots_of(Self::spec_peer(subregion))
                == old(self).spec_slots_of(Self::spec_peer(subregion)),
            final(self).spec_total_owned(Self::spec_peer(subregion))
                == old(self).spec_total_owned(Self::spec_peer(subregion)),
    {
        let ghost peer = Self::spec_peer(subregion);
        let ghost mapped_before: usize = self.spec_slots_of(subregion).len() as usize;
        let mut pi: usize = 0;
        while pi < count
            invariant
                self.inv(),
                self.pending is None,
                peer == Self::spec_peer(subregion),
                0 <= pi <= count,
                count <= mapped_before,
                old(self).spec_slots_of(subregion).len() == mapped_before,
                self.spec_slots_of(subregion).len() == mapped_before - pi,
                self.spec_slots_of(subregion)
                    =~= old(self).spec_slots_of(subregion).subrange(
                        0,
                        (mapped_before as int) - (pi as int),
                    ),
                self.spec_slots_of(peer) == old(self).spec_slots_of(peer),
                self.spec_total_owned(peer) == old(self).spec_total_owned(peer),
            decreases count - pi,
        {
            match subregion {
                Subregion::Immutable => {
                    let ghost pre_ro = self.ro_slots@;
                    let ghost pre_free = self.free_slots@;
                    let popped = self.ro_slots.pop();
                    if let Some(h) = popped {
                        self.free_slots.insert(0, h);
                        proof {
                            assert(pre_ro =~= self.ro_slots@.push(h));
                            assert(self.ro_slots@ =~= pre_ro.subrange(0, pre_ro.len() - 1));
                            assert(pre_ro =~= old(self).spec_slots_of(subregion).subrange(0, (mapped_before as int) - (pi as int)));
                            assert(self.ro_slots@ =~= old(self).spec_slots_of(subregion).subrange(0, (mapped_before as int) - (pi as int) - 1));
                            lemma_count_owned_push(self.ro_slots@, h, peer);
                            let one = seq![h];
                            assert(self.free_slots@ =~= one + pre_free);
                            lemma_count_owned_concat(one, pre_free, peer);
                            lemma_count_owned_singleton(h, peer);
                        }
                    }
                }
                Subregion::Mutable => {
                    let ghost pre_rw = self.rw_slots@;
                    let ghost pre_free = self.free_slots@;
                    let popped = self.rw_slots.pop();
                    if let Some(h) = popped {
                        self.free_slots.push(h);
                        proof {
                            assert(pre_rw =~= self.rw_slots@.push(h));
                            assert(self.rw_slots@ =~= pre_rw.subrange(0, pre_rw.len() - 1));
                            assert(pre_rw =~= old(self).spec_slots_of(subregion).subrange(0, (mapped_before as int) - (pi as int)));
                            assert(self.rw_slots@ =~= old(self).spec_slots_of(subregion).subrange(0, (mapped_before as int) - (pi as int) - 1));
                            lemma_count_owned_push(self.rw_slots@, h, peer);
                            lemma_count_owned_push(pre_free, h, peer);
                        }
                    }
                }
            }
            pi = pi + 1;
        }
    }

    /// Releases up to `to_release` contiguous `subregion`-owned tail handles from `subregion`'s
    /// mapped slots, stopping immediately before any peer-owned handle.
    fn detach_release_mapped_tail(
        &mut self,
        subregion: Subregion,
        mut to_release: usize,
        Ghost(avail_owned): Ghost<usize>,
    ) -> (release_mapped_count: usize)
        requires
            old(self).inv(),
            old(self).spec_pending() is None,
            avail_owned <= old(self).spec_slots_of(subregion).len(),
            (to_release > 0 && avail_owned < old(self).spec_slots_of(subregion).len()) ==>
                old(self).spec_slots_of(subregion)[
                    (old(self).spec_slots_of(subregion).len() as int) - (avail_owned as int) - 1
                ].owner != subregion,
        ensures
            final(self).inv(),
            final(self).spec_pending() is None,
            release_mapped_count <= to_release,
            release_mapped_count <= avail_owned,
            final(self).spec_slots_of(subregion).len()
                == old(self).spec_slots_of(subregion).len() - release_mapped_count,
            final(self).spec_slots_of(Self::spec_peer(subregion))
                == old(self).spec_slots_of(Self::spec_peer(subregion)),
            final(self).spec_free_slots() == old(self).spec_free_slots(),
            final(self).spec_total_owned(Self::spec_peer(subregion))
                == old(self).spec_total_owned(Self::spec_peer(subregion)),
    {
        let ghost peer = Self::spec_peer(subregion);
        let ghost need_mapped = to_release;
        let ghost mapped_start = old(self).spec_slots_of(subregion).len();
        let mut release_mapped_count: usize = 0;
        while to_release > 0
            invariant
                self.inv(),
                self.pending is None,
                peer == Self::spec_peer(subregion),
                peer != subregion,
                to_release == need_mapped - release_mapped_count,
                release_mapped_count <= need_mapped,
                release_mapped_count <= avail_owned,
                avail_owned <= mapped_start,
                old(self).spec_slots_of(subregion).len() == mapped_start,
                (need_mapped > 0 && avail_owned < mapped_start) ==>
                    old(self).spec_slots_of(subregion)[
                        (mapped_start as int) - (avail_owned as int) - 1
                    ].owner != subregion,
                self.spec_slots_of(subregion).len() == mapped_start - release_mapped_count,
                self.spec_slots_of(subregion) =~= old(self).spec_slots_of(subregion).subrange(
                    0,
                    (mapped_start as int) - (release_mapped_count as int),
                ),
                self.spec_slots_of(peer) == old(self).spec_slots_of(peer),
                self.spec_free_slots() == old(self).spec_free_slots(),
                self.spec_total_owned(peer) == old(self).spec_total_owned(peer),
            decreases to_release,
        {
            let tail_is_owned = match subregion {
                Subregion::Immutable => {
                    let n = self.ro_slots.len();
                    n > 0 && subregion_eq(self.ro_slots[n - 1].owner, subregion)
                }
                Subregion::Mutable => {
                    let n = self.rw_slots.len();
                    n > 0 && subregion_eq(self.rw_slots[n - 1].owner, subregion)
                }
            };
            if !tail_is_owned {
                break;
            }
            proof {
                let last_idx = (mapped_start as int) - (release_mapped_count as int) - 1;
                assert(self.spec_slots_of(subregion)[last_idx].owner == subregion);
                assert(old(self).spec_slots_of(subregion)[last_idx].owner == subregion);
                assert(release_mapped_count < avail_owned);
            }
            match subregion {
                Subregion::Immutable => {
                    let ghost pre_ro = self.ro_slots@;
                    let popped = self.ro_slots.pop();
                    if let Some(_h) = popped {
                        proof {
                            assert(pre_ro =~= self.ro_slots@.push(_h));
                            assert(self.ro_slots@ =~= pre_ro.subrange(0, pre_ro.len() - 1));
                            assert(
                                self.ro_slots@ =~= old(self).spec_slots_of(subregion).subrange(
                                    0,
                                    (mapped_start as int) - (release_mapped_count as int) - 1,
                                )
                            );
                            assert(_h == pre_ro[pre_ro.len() - 1]);
                            lemma_count_owned_push(self.ro_slots@, _h, peer);
                        }
                    }
                }
                Subregion::Mutable => {
                    let ghost pre_rw = self.rw_slots@;
                    let popped = self.rw_slots.pop();
                    if let Some(_h) = popped {
                        proof {
                            assert(pre_rw =~= self.rw_slots@.push(_h));
                            assert(self.rw_slots@ =~= pre_rw.subrange(0, pre_rw.len() - 1));
                            assert(
                                self.rw_slots@ =~= old(self).spec_slots_of(subregion).subrange(
                                    0,
                                    (mapped_start as int) - (release_mapped_count as int) - 1,
                                )
                            );
                            assert(_h == pre_rw[pre_rw.len() - 1]);
                            lemma_count_owned_push(self.rw_slots@, _h, peer);
                        }
                    }
                }
            }
            release_mapped_count = release_mapped_count + 1;
            to_release = to_release - 1;
        }
        release_mapped_count
    }

    fn detach(
        &mut self,
        subregion: Subregion,
        keep_owned: usize,
        bounded_mapped: usize,
        lease_drained: bool,
        publish_drained: bool,
    )
        requires
            old(self).inv(),
        ensures
            final(self).inv(),
            // Owner-exact conservation: detaching `subregion` NEVER drops a single peer-owned handle.
            final(self).spec_total_owned(Self::spec_peer(subregion))
                == old(self).spec_total_owned(Self::spec_peer(subregion)),
            // NoBorrowedPeerDetach (segmented `Immutable`): detaching `Immutable` while `Mutable`
            // still maps `Immutable`-owned handles is refused with `BorrowedByPeer`.
            (old(self).spec_pending() is None
                && lease_drained
                && matches!(subregion, Subregion::Immutable)
                && publish_drained
                && old(self).spec_total_owned(subregion) > keep_owned as nat
                && old(self).spec_peer_borrowed(subregion) > 0) ==> {
                &&& final(self).spec_ro_slots() == old(self).spec_ro_slots()
                &&& final(self).spec_rw_slots() == old(self).spec_rw_slots()
                &&& final(self).spec_free_slots() == old(self).spec_free_slots()
                &&& final(self).spec_outputs()
                    == old(self).spec_outputs().push(DualPoolOutput::Refused {
                        rule: DualPoolRule::BorrowedByPeer,
                    })
            },
            // MutablePeerPreserved (unsegmented `Mutable`): detaching `Mutable` NEVER mutates
            // `ro_slots` and keeps at least `peer_borrowed(Mutable)` owned handles intact.
            matches!(subregion, Subregion::Mutable) ==> {
                &&& final(self).spec_ro_slots() == old(self).spec_ro_slots()
                &&& final(self).spec_total_owned(Subregion::Mutable)
                    >= old(self).spec_peer_borrowed(Subregion::Mutable)
            },
            // NoUnboundedDetach: mapped slots NEVER shrink below `bounded_mapped`.
            final(self).spec_slots_of(subregion).len() == old(self).spec_slots_of(subregion).len()
                || final(self).spec_slots_of(subregion).len() >= bounded_mapped,
    {
        if self.pending.is_some() {
            return self.refuse(DualPoolRule::ActiveRetire);
        }
        if !lease_drained || (subregion_eq(subregion, Subregion::Immutable) && !publish_drained) {
            return self.refuse(DualPoolRule::UnobservedDrain);
        }
        let owned = self.owned_count(subregion);
        if owned <= keep_owned {
            self.push_output(DualPoolOutput::Detached {
                subregion,
                park_tail_start: 0,
                park_tail_count: 0,
                release_parked_indices: Vec::new(),
                release_mapped_start: 0,
                release_mapped_count: 0,
            });
            return;
        }
        let peer_borrowed = self.borrowed_by_peer(subregion);
        if subregion_eq(subregion, Subregion::Immutable) && peer_borrowed > 0 {
            return self.refuse(DualPoolRule::BorrowedByPeer);
        }
        let effective_keep = if keep_owned >= peer_borrowed {
            keep_owned
        } else {
            peer_borrowed
        };
        if owned <= effective_keep {
            self.push_output(DualPoolOutput::Detached {
                subregion,
                park_tail_start: 0,
                park_tail_count: 0,
                release_parked_indices: Vec::new(),
                release_mapped_start: 0,
                release_mapped_count: 0,
            });
            return;
        }

        let mapped_before = self.mapped_held(subregion);
        let to_release_orig = owned - effective_keep;
        let free_owned = self.parked_owned(subregion);
        let need_mapped = if to_release_orig <= free_owned {
            0usize
        } else {
            to_release_orig - free_owned
        };
        let planned_park_tail = if need_mapped > 0 {
            self.borrowed_tail_count(subregion)
        } else {
            0usize
        };
        let avail_owned = if need_mapped > 0 {
            self.owned_tail_below_borrowed(subregion, planned_park_tail)
        } else {
            0usize
        };
        let planned_release_mapped = if need_mapped <= avail_owned {
            need_mapped
        } else {
            avail_owned
        };
        let mapped_after = mapped_before - planned_park_tail - planned_release_mapped;
        if mapped_after < mapped_before && mapped_after < bounded_mapped {
            return self.refuse(DualPoolRule::UnboundedMappedSlot);
        }

        // Step 1: release `subregion`-owned handles already parked in `free_slots` in descending
        // Storage Server ordinal order.
        let (release_parked_indices, to_release) =
            if subregion_eq(subregion, Subregion::Immutable) {
                self.detach_parked_immutable(to_release_orig, Ghost(free_owned))
            } else {
                self.detach_parked_mutable(to_release_orig, Ghost(free_owned))
            };

        // Step 2: if more `subregion`-owned handles must still be released from mapped slots, park
        // any contiguous borrowed peer-owned tail handles from `subregion` into `free_slots`.
        let park_tail_count = planned_park_tail;
        let park_tail_start = match subregion {
            Subregion::Immutable => self.ro_slots.len() - park_tail_count,
            Subregion::Mutable => self.rw_start_index() + (self.rw_slots.len() - park_tail_count),
        };
        self.detach_park_borrowed_tail(subregion, park_tail_count);

        // Step 3: release contiguous `subregion`-owned tail handles from `subregion`'s mapped
        // slots, stopping immediately before any peer-owned handle.
        let release_mapped_count =
            self.detach_release_mapped_tail(subregion, to_release, Ghost(avail_owned));
        let release_mapped_start = match subregion {
            Subregion::Immutable => self.ro_slots.len(),
            Subregion::Mutable => self.rw_start_index() + self.rw_slots.len(),
        };
        self.push_output(DualPoolOutput::Detached {
            subregion,
            park_tail_start,
            park_tail_count,
            release_parked_indices,
            release_mapped_start,
            release_mapped_count,
        });
    }

    /// Atomically transfers ownership of all peer-owned handles mapped inside `target` to
    /// `owner = target, column = owner_column(target)` without moving any slot or VMM mapping.
    fn rehome(&mut self, target: Subregion)
        requires
            old(self).inv(),
        ensures
            final(self).inv(),
            final(self).spec_ro_slots().len() == old(self).spec_ro_slots().len(),
            final(self).spec_rw_slots().len() == old(self).spec_rw_slots().len(),
            final(self).spec_free_slots() == old(self).spec_free_slots(),
            final(self).spec_slots_of(Self::spec_peer(target))
                == old(self).spec_slots_of(Self::spec_peer(target)),
            forall|k: int|
                0 <= k < final(self).spec_slots_of(target).len() ==> (
                    #[trigger] final(self).spec_slots_of(target)[k]
                ).handle_id == old(self).spec_slots_of(target)[k].handle_id,
            final(self).spec_total_owned(Subregion::Immutable)
                + final(self).spec_total_owned(Subregion::Mutable)
                == old(self).spec_total_owned(Subregion::Immutable)
                    + old(self).spec_total_owned(Subregion::Mutable),
            old(self).spec_pending() is None ==> {
                let peer = Self::spec_peer(target);
                &&& final(self).spec_peer_borrowed(peer) == 0nat
                &&& final(self).spec_total_owned(target)
                    == old(self).spec_total_owned(target) + old(self).spec_peer_borrowed(peer)
                &&& final(self).spec_total_owned(peer)
                    == old(self).spec_total_owned(peer) - old(self).spec_peer_borrowed(peer)
            },
    {
        if self.pending.is_some() {
            return self.refuse(DualPoolRule::ActiveRetire);
        }
        let ghost peer = Self::spec_peer(target);
        let target_col = owner_column(target);
        let mut count: usize = 0;
        let len = match target {
            Subregion::Immutable => self.ro_slots.len(),
            Subregion::Mutable => self.rw_slots.len(),
        };
        let ghost old_target_slots = self.spec_slots_of(target);
        let ghost old_peer_in_target = spec_count_owned(old_target_slots, peer);
        let ghost old_target_in_target = spec_count_owned(old_target_slots, target);
        let mut i: usize = 0;
        while i < len
            invariant
                self.inv(),
                self.pending is None,
                peer == Self::spec_peer(target),
                peer != target,
                target_col == spec_owner_column(target),
                0 <= i <= len,
                len == old_target_slots.len(),
                self.spec_slots_of(target).len() == len,
                self.spec_slots_of(peer) == old(self).spec_slots_of(peer),
                self.free_slots == old(self).free_slots,
                forall|k: int|
                    0 <= k < len ==> (#[trigger] self.spec_slots_of(target)[k]).handle_id
                        == old_target_slots[k].handle_id,
                forall|k: int|
                    0 <= k < i ==> (#[trigger] self.spec_slots_of(target)[k]).owner == target,
                count as nat <= i as nat,
                spec_count_owned(self.spec_slots_of(target), peer) + (count as nat)
                    == old_peer_in_target,
                spec_count_owned(self.spec_slots_of(target), target)
                    == old_target_in_target + (count as nat),
            decreases len - i,
        {
            let h = match target {
                Subregion::Immutable => self.ro_slots[i],
                Subregion::Mutable => self.rw_slots[i],
            };
            if !subregion_eq(h.owner, target) {
                let rehomed = SlotHandle {
                    handle_id: h.handle_id,
                    owner: target,
                    column: target_col,
                };
                let ghost pre_slots = self.spec_slots_of(target);
                match target {
                    Subregion::Immutable => {
                        self.ro_slots.set(i, rehomed);
                    }
                    Subregion::Mutable => {
                        self.rw_slots.set(i, rehomed);
                    }
                }
                proof {
                    lemma_count_owned_update(pre_slots, i as int, rehomed, peer);
                    lemma_count_owned_update(pre_slots, i as int, rehomed, target);
                    assert(h.owner == peer);
                    assert(rehomed.owner == target);
                    assert(rehomed.wf());
                }
                count = count + 1;
            }
            i = i + 1;
        }
        proof {
            lemma_count_owned_zero_when_none(self.spec_slots_of(target), peer);
            assert(spec_count_owned(self.spec_slots_of(target), peer) == 0nat);
            assert(count as nat == old_peer_in_target);
        }
        self.outputs
            .push_back(DualPoolOutput::Rehomed { target, count });
    }

    fn has_foreign_in_subregion(&self, subregion: Subregion) -> (has_foreign: bool)
        requires
            self.inv(),
    {
        let slots = match subregion {
            Subregion::Immutable => &self.ro_slots,
            Subregion::Mutable => &self.rw_slots,
        };
        let mut i: usize = 0;
        while i < slots.len()
            invariant
                0 <= i <= slots@.len(),
            decreases slots@.len() - i,
        {
            if !subregion_eq(slots[i].owner, subregion) {
                return true;
            }
            i = i + 1;
        }
        false
    }

    fn validate_restore(&self, subregion: Subregion, handles: &Vec<SlotHandle>) -> (err: Option<DualPoolRule>)
        requires
            self.inv(),
        ensures
            err is None ==> {
                &&& handles@.len() <= self.capacity - (self.ro_slots@.len() + self.rw_slots@.len() + self.free_slots@.len())
                &&& forall|k: int| 0 <= k < handles@.len() ==> {
                    &&& (#[trigger] handles@[k]).wf()
                    &&& handles@[k].owner == subregion
                    &&& !seq_contains_id(self.ro_slots@, handles@[k].handle_id)
                    &&& !seq_contains_id(self.rw_slots@, handles@[k].handle_id)
                    &&& !seq_contains_id(self.free_slots@, handles@[k].handle_id)
                }
                &&& forall|a: int, b: int|
                    0 <= a < handles@.len() && 0 <= b < handles@.len() && a != b ==> (#[trigger] handles@[a]).handle_id
                        != (#[trigger] handles@[b]).handle_id
            },
    {
        let count = handles.len();
        if count > self.capacity - self.total_held() {
            return Some(DualPoolRule::Capacity);
        }
        let mut i: usize = 0;
        while i < count
            invariant
                0 <= i <= count,
                count == handles@.len(),
                self.inv(),
                forall|k: int| 0 <= k < i ==> {
                    &&& (#[trigger] handles@[k]).wf()
                    &&& handles@[k].owner == subregion
                    &&& !seq_contains_id(self.ro_slots@, handles@[k].handle_id)
                    &&& !seq_contains_id(self.rw_slots@, handles@[k].handle_id)
                    &&& !seq_contains_id(self.free_slots@, handles@[k].handle_id)
                },
                forall|a: int, b: int|
                    0 <= a < i && 0 <= b < i && a != b ==> (#[trigger] handles@[a]).handle_id
                        != (#[trigger] handles@[b]).handle_id,
            decreases count - i,
        {
            let h = handles[i];
            if !subregion_eq(h.owner, subregion) {
                return Some(DualPoolRule::ForeignOwner);
            }
            if h.column != owner_column(h.owner) {
                return Some(DualPoolRule::InvalidColumn);
            }
            if self.contains_id(h.handle_id) {
                return Some(DualPoolRule::DuplicateHandle);
            }
            let mut j: usize = 0;
            while j < i
                invariant
                    0 <= j <= i,
                    i < handles@.len(),
                    forall|k: int| 0 <= k < j ==> (#[trigger] handles@[k]).handle_id != h.handle_id,
                decreases i - j,
            {
                if handles[j].handle_id == h.handle_id {
                    return Some(DualPoolRule::DuplicateHandle);
                }
                j = j + 1;
            }
            i = i + 1;
        }
        None
    }

    fn restore(&mut self, subregion: Subregion, handles: Vec<SlotHandle>)
        requires
            old(self).inv(),
        ensures
            final(self).inv(),
            final(self).spec_outputs().len() == old(self).spec_outputs().len() + 1,
            old(self).spec_pending() is Some ==> {
                &&& final(self).spec_ro_slots() == old(self).spec_ro_slots()
                &&& final(self).spec_rw_slots() == old(self).spec_rw_slots()
                &&& final(self).spec_free_slots() == old(self).spec_free_slots()
                &&& final(self).spec_outputs()
                    == old(self).spec_outputs().push(DualPoolOutput::Refused {
                        rule: DualPoolRule::ActiveRetire,
                    })
            },
    {
        if self.pending.is_some() {
            return self.refuse(DualPoolRule::ActiveRetire);
        }
        let count = handles.len();
        if count == 0 {
            self.outputs.push_back(DualPoolOutput::Restored {
                subregion,
                direct_mapped: true,
                dst_start: match subregion {
                    Subregion::Immutable => self.ro_slots.len(),
                    Subregion::Mutable => self.rw_start_index() + self.rw_slots.len(),
                },
                count: 0,
            });
            return;
        }
        if let Some(rule) = self.validate_restore(subregion, &handles) {
            return self.refuse(rule);
        }

        let direct_mapped = !self.has_foreign_in_subregion(subregion);
        let dst_start = match subregion {
            Subregion::Immutable => self.ro_slots.len(),
            Subregion::Mutable => self.rw_start_index() + self.rw_slots.len(),
        };
        let mut k: usize = 0;
        while k < count
            invariant
                self.inv(),
                self.pending is None,
                0 <= k <= count,
                count == handles@.len(),
                self.ro_slots@.len() + self.rw_slots@.len() + self.free_slots@.len()
                    + (count - k) <= self.capacity,
                forall|m: int| k <= m < count ==> {
                    &&& (#[trigger] handles@[m]).wf()
                    &&& !seq_contains_id(self.ro_slots@, handles@[m].handle_id)
                    &&& !seq_contains_id(self.rw_slots@, handles@[m].handle_id)
                    &&& !seq_contains_id(self.free_slots@, handles@[m].handle_id)
                },
                forall|a: int, b: int|
                    k <= a < count && k <= b < count && a != b ==> (#[trigger] handles@[a]).handle_id
                        != (#[trigger] handles@[b]).handle_id,
            decreases count - k,
        {
            let h = handles[k];
            if direct_mapped {
                match subregion {
                    Subregion::Immutable => self.ro_slots.push(h),
                    Subregion::Mutable => self.rw_slots.push(h),
                }
            } else {
                match subregion {
                    Subregion::Immutable => self.free_slots.insert(0, h),
                    Subregion::Mutable => self.free_slots.push(h),
                }
            }
            k = k + 1;
        }
        self.outputs.push_back(DualPoolOutput::Restored {
            subregion,
            direct_mapped,
            dst_start,
            count,
        });
    }

    /// The step a `Relocate { subregion, drained }` input takes from `pre` to `post`.
    ///
    /// It is refused, changing nothing but the outputs, while a retirement is pending, when the
    /// caller did not observe the borrowed slots drained, or when `subregion` borrows nothing.
    /// Otherwise, with `n` slots of which `n - l` borrowed: the subregion keeps `l` slots, all its
    /// own handles, an own handle below `l` where it was; every borrowed handle is parked; each
    /// alias `(src, dst)` maps the own handle at old slot `src` (at or past `l`) also at the hole
    /// `dst` (below `l`) a borrowed handle left, every hole is filled by one, and the relocation's
    /// retirement of the old addresses is pending exactly while an alias exists. Each owner keeps
    /// every handle it owns.
    pub open spec fn spec_relocate_step(
        pre: Self,
        post: Self,
        subregion: Subregion,
        drained: bool,
    ) -> bool {
        let peer = Self::spec_peer(subregion);
        let slots = pre.spec_slots_of(subregion);
        let n = slots.len() as int;
        let l = spec_count_owned(slots, subregion) as int;
        &&& post.spec_outputs().len() == pre.spec_outputs().len() + 1
        &&& post.spec_total_owned(Subregion::Immutable) == pre.spec_total_owned(
            Subregion::Immutable,
        )
        &&& post.spec_total_owned(Subregion::Mutable) == pre.spec_total_owned(Subregion::Mutable)
        &&& post.spec_slots_of(peer) == pre.spec_slots_of(peer)
        &&& if pre.spec_pending() is Some || !drained || pre.spec_peer_borrowed(peer) == 0 {
            let rule = if pre.spec_pending() is Some {
                DualPoolRule::ActiveRetire
            } else if !drained {
                DualPoolRule::UnobservedDrain
            } else {
                DualPoolRule::ZeroCount
            };
            &&& post.spec_ro_slots() == pre.spec_ro_slots()
            &&& post.spec_rw_slots() == pre.spec_rw_slots()
            &&& post.spec_free_slots() == pre.spec_free_slots()
            &&& post.spec_pending() == pre.spec_pending()
            &&& post.spec_aliases() == pre.spec_aliases()
            &&& post.spec_outputs() == pre.spec_outputs().push(DualPoolOutput::Refused { rule })
        } else {
            let kept = post.spec_slots_of(subregion);
            let aliases = post.spec_aliases();
            &&& kept.len() == l
            &&& forall|i: int| 0 <= i < l ==> (#[trigger] kept[i]).owner == subregion
            &&& forall|i: int|
                0 <= i < l && slots[i].owner == subregion ==> (#[trigger] kept[i]) == slots[i]
            &&& post.spec_peer_borrowed(peer) == 0
            &&& post.spec_free_slots().len() == pre.spec_free_slots().len() + (n - l)
            &&& post.spec_parked_owned(peer) == pre.spec_parked_owned(peer) + (n - l)
            &&& post.spec_parked_owned(subregion) == pre.spec_parked_owned(subregion)
            &&& match subregion {
                Subregion::Mutable => post.spec_free_slots().subrange(
                    0,
                    pre.spec_free_slots().len() as int,
                ) == pre.spec_free_slots(),
                Subregion::Immutable => post.spec_free_slots().subrange(
                    n - l,
                    post.spec_free_slots().len() as int,
                ) == pre.spec_free_slots(),
            }
            &&& spec_aliases_wf(aliases, l, n)
            &&& forall|a: int|
                0 <= a < aliases.len() ==> {
                    &&& slots[(#[trigger] aliases[a]).0 as int].owner == subregion
                    &&& slots[aliases[a].1 as int].owner == peer
                    &&& kept[aliases[a].1 as int] == slots[aliases[a].0 as int]
                }
            &&& forall|i: int|
                0 <= i < l && slots[i].owner != subregion ==> exists|a: int|
                    0 <= a < aliases.len() && (#[trigger] aliases[a]).1 == i
            &&& if aliases.len() == 0 {
                post.spec_pending() is None
            } else {
                post.spec_pending() == Some(
                    RetireState {
                        kind: RetireKind::Relocate(subregion),
                        count: aliases.len() as usize,
                        new_extent_units: l as usize,
                        lease_drained: false,
                        publish_drained: true,
                    },
                )
            }
            &&& post.spec_outputs().subrange(0, pre.spec_outputs().len() as int)
                == pre.spec_outputs()
            &&& match post.spec_outputs().last() {
                DualPoolOutput::Relocated { subregion: relocated, parked, aliases: at } => {
                    &&& relocated == subregion
                    &&& parked@.len() == n - l
                    &&& forall|j: int|
                        0 <= j < parked@.len() ==> {
                            let x = (#[trigger] parked@[j]) as int - pre.spec_part(subregion, 0);
                            &&& 0 <= x < n
                            &&& slots[x].owner == peer
                        }
                    &&& forall|j: int, k: int|
                        0 <= j < k < parked@.len() ==> parked@[j] < parked@[k]
                    &&& at@.len() == aliases.len()
                    &&& forall|a: int|
                        0 <= a < at@.len() ==> {
                            &&& (#[trigger] at@[a]).0 as int == pre.spec_part(
                                subregion,
                                aliases[a].0 as int,
                            )
                            &&& at@[a].1 as int == pre.spec_part(subregion, aliases[a].1 as int)
                        }
                },
                _ => false,
            }
        }
    }

    /// The step a `CompleteRetire` of a pending relocation takes from `pre` to `post`: the
    /// aliases go, every slot stays, and the output names the old addresses to unmap.
    pub open spec fn spec_unaliased(pre: Self, post: Self) -> bool {
        let sub = match pre.spec_pending() {
            Some(p) => spec_retire_source(p.kind),
            None => Subregion::Immutable,
        };
        &&& post.spec_ro_slots() == pre.spec_ro_slots()
        &&& post.spec_rw_slots() == pre.spec_rw_slots()
        &&& post.spec_free_slots() == pre.spec_free_slots()
        &&& post.spec_pending() is None
        &&& post.spec_aliases().len() == 0
        &&& post.spec_outputs().len() == pre.spec_outputs().len() + 1
        &&& post.spec_outputs().subrange(0, pre.spec_outputs().len() as int) == pre.spec_outputs()
        &&& match post.spec_outputs().last() {
            DualPoolOutput::Unaliased { subregion, slots } => {
                &&& subregion == sub
                &&& slots@.len() == pre.spec_aliases().len()
                &&& forall|a: int|
                    0 <= a < slots@.len() ==> (#[trigger] slots@[a]) as int == pre.spec_part(
                        sub,
                        pre.spec_aliases()[a].0 as int,
                    )
            },
            _ => false,
        }
    }

    /// Phase 2 of a relocation: the old addresses of its aliases are unmapped
    /// ([`DualPoolOutput::Unaliased`]); every handle stays at its new slot.
    fn complete_relocate(&mut self, subregion: Subregion)
        requires
            old(self).inv(),
            old(self).spec_pending() is Some,
            old(self).spec_pending()->Some_0.kind == RetireKind::Relocate(subregion),
        ensures
            final(self).inv(),
            Self::spec_unaliased(*old(self), *final(self)),
    {
        let base = match subregion {
            Subregion::Immutable => 0,
            Subregion::Mutable => self.rw_start_index(),
        };
        let ghost capacity = self.capacity;
        let aliases = &self.aliases;
        let mut slots: Vec<usize> = Vec::new();
        let mut a: usize = 0;
        while a < aliases.len()
            invariant
                capacity <= usize::MAX / 2 - 2,
                base == old(self).spec_part(subregion, 0),
                capacity == old(self).spec_capacity(),
                aliases@ == old(self).spec_aliases(),
                forall|q: int| 0 <= q < aliases@.len() ==> (#[trigger] aliases@[q]).0 < capacity,
                0 <= a <= aliases@.len(),
                slots@.len() == a,
                forall|q: int|
                    0 <= q < a ==> (#[trigger] slots@[q]) as int == old(self).spec_part(
                        subregion,
                        aliases@[q].0 as int,
                    ),
            decreases aliases@.len() - a,
        {
            slots.push(base + aliases[a].0);
            a = a + 1;
        }
        self.pending = None;
        self.aliases = Vec::new();
        self.outputs.push_back(DualPoolOutput::Unaliased { subregion, slots });
        proof {
            assert(self.spec_outputs().subrange(0, old(self).spec_outputs().len() as int)
                =~= old(self).spec_outputs());
        }
    }

    /// Phase 1 of a relocation of `subregion` ([`DualPoolInput::Relocate`]): parks its borrowed
    /// handles and maps each own handle at or past its new slot count also at the hole a borrowed
    /// handle left below it ([`relocate::plan`]), so its pages change only their address. Refused
    /// while a retirement is pending (no slot moves under another), when the borrowed slots were
    /// not observed drained, or when nothing is borrowed.
    fn relocate(&mut self, subregion: Subregion, drained: bool)
        requires
            old(self).inv(),
        ensures
            final(self).inv(),
            Self::spec_relocate_step(*old(self), *final(self), subregion, drained),
    {
        if self.pending.is_some() {
            return self.refuse(DualPoolRule::ActiveRetire);
        }
        if !drained {
            return self.refuse(DualPoolRule::UnobservedDrain);
        }
        let peer = Self::peer_of(subregion);
        if self.borrowed_by_peer(peer) == 0 {
            return self.refuse(DualPoolRule::ZeroCount);
        }

        let base = match subregion {
            Subregion::Immutable => 0,
            Subregion::Mutable => self.rw_start_index(),
        };
        let ghost slots = old(self).spec_slots_of(subregion);
        let ghost peer_slots = old(self).spec_slots_of(peer);
        let ghost old_free = old(self).spec_free_slots();
        let (kept, parked, parked_at, aliases, aliases_at) = match subregion {
            Subregion::Immutable => relocate::plan(&self.ro_slots, subregion, base),
            Subregion::Mutable => relocate::plan(&self.rw_slots, subregion, base),
        };
        let free = match subregion {
            Subregion::Immutable => relocate::concat(&parked, &self.free_slots),
            Subregion::Mutable => relocate::concat(&self.free_slots, &parked),
        };
        let l = kept.len();
        let count = aliases.len();
        let ghost plan = (kept@, parked@, parked_at@, aliases@, aliases_at@);
        proof {
            assert(base as int == old(self).spec_part(subregion, 0));
            assert(plan.0.len() == l && plan.3.len() == count);
        }

        match subregion {
            Subregion::Immutable => {
                self.ro_slots = kept;
            }
            Subregion::Mutable => {
                self.rw_slots = kept;
            }
        }
        self.free_slots = free;
        self.aliases = aliases;
        if count > 0 {
            self.pending = Some(
                RetireState {
                    kind: RetireKind::Relocate(subregion),
                    count,
                    new_extent_units: l,
                    lease_drained: false,
                    publish_drained: true,
                },
            );
        }
        let relocated = DualPoolOutput::Relocated {
            subregion,
            parked: parked_at,
            aliases: aliases_at,
        };
        let ghost out = relocated;
        self.outputs.push_back(relocated);
        proof {
            Self::lemma_relocated(*old(self), *self, subregion, plan, out);
        }
    }

    /// The state a relocation's phase 1 leaves keeps the invariant and is the step
    /// [`Self::spec_relocate_step`] states.
    proof fn lemma_relocated(
        pre: Self,
        post: Self,
        subregion: Subregion,
        plan: (
            Seq<SlotHandle>,
            Seq<SlotHandle>,
            Seq<usize>,
            Seq<(usize, usize)>,
            Seq<(usize, usize)>,
        ),
        out: DualPoolOutput,
    )
        requires
            pre.inv(),
            pre.spec_pending() is None,
            pre.spec_peer_borrowed(Self::spec_peer(subregion)) > 0,
            relocate::spec_plan(
                pre.spec_slots_of(subregion),
                subregion,
                pre.spec_part(subregion, 0),
                plan.0,
                plan.1,
                plan.2,
                plan.3,
                plan.4,
            ),
            plan.0.len() <= usize::MAX,
            plan.3.len() <= usize::MAX,
            post.capacity == pre.capacity,
            post.outputs.wf(),
            post.spec_slots_of(subregion) == plan.0,
            post.spec_slots_of(Self::spec_peer(subregion)) == pre.spec_slots_of(
                Self::spec_peer(subregion),
            ),
            post.spec_free_slots() == match subregion {
                Subregion::Immutable => plan.1 + pre.spec_free_slots(),
                Subregion::Mutable => pre.spec_free_slots() + plan.1,
            },
            post.aliases@ == plan.3,
            post.pending == if plan.3.len() > 0 {
                Some(
                    RetireState {
                        kind: RetireKind::Relocate(subregion),
                        count: plan.3.len() as usize,
                        new_extent_units: plan.0.len() as usize,
                        lease_drained: false,
                        publish_drained: true,
                    },
                )
            } else {
                None
            },
            match out {
                DualPoolOutput::Relocated { subregion: relocated, parked, aliases } => {
                    &&& relocated == subregion
                    &&& parked@ == plan.2
                    &&& aliases@ == plan.4
                },
                _ => false,
            },
            post.spec_outputs() == pre.spec_outputs().push(out),
        ensures
            post.inv(),
            Self::spec_relocate_step(pre, post, subregion, true),
    {
        let (kept, parked, parked_at, aliases, aliases_at) = plan;
        let peer = Self::spec_peer(subregion);
        let slots = pre.spec_slots_of(subregion);
        let peer_slots = pre.spec_slots_of(peer);
        let old_free = pre.spec_free_slots();
        let b = parked.len();
        assert(peer != subregion);
        assert(Self::spec_peer(peer) == subregion);

        // The parked handles and the kept slots are handles of `slots`, which shares no id with
        // the peer's slots or the free ones.
        assert(seqs_disjoint_ids(slots, old_free));
        if subregion == Subregion::Immutable {
            assert(seqs_disjoint_ids(slots, peer_slots));
        } else {
            relocate::lemma_disjoint_sym(peer_slots, slots);
        }
        relocate::lemma_disjoint_from_subset(parked, slots, old_free);
        relocate::lemma_disjoint_from_subset(parked, slots, peer_slots);
        relocate::lemma_disjoint_from_subset(kept, slots, old_free);
        relocate::lemma_disjoint_from_subset(kept, slots, peer_slots);
        relocate::lemma_disjoint_sym(kept, parked);
        if subregion == Subregion::Immutable {
            relocate::lemma_concat_unique(parked, old_free);
            relocate::lemma_disjoint_concat(kept, parked, old_free);
            relocate::lemma_disjoint_concat(peer_slots, parked, old_free);
        } else {
            relocate::lemma_disjoint_sym(parked, old_free);
            relocate::lemma_concat_unique(old_free, parked);
            relocate::lemma_disjoint_concat(kept, old_free, parked);
            relocate::lemma_disjoint_concat(peer_slots, old_free, parked);
        }

        // Each owner keeps every handle: the kept slots are all own handles, the parked ones
        // all borrowed, and the free ones gain exactly the parked ones.
        relocate::lemma_count_owned_all(kept, subregion);
        relocate::lemma_count_owned_all(parked, peer);
        lemma_count_owned_concat(parked, old_free, subregion);
        lemma_count_owned_concat(parked, old_free, peer);
        lemma_count_owned_concat(old_free, parked, subregion);
        lemma_count_owned_concat(old_free, parked, peer);
        assert(spec_count_owned(slots, peer) == b);
        assert(pre.ro_slots@.len() + pre.rw_slots@.len() + old_free.len() <= pre.capacity);
        if subregion == Subregion::Mutable {
            assert(post.spec_free_slots().subrange(0, old_free.len() as int) =~= old_free);
        } else {
            assert(post.spec_free_slots().subrange(b as int, post.spec_free_slots().len() as int)
                =~= old_free);
        }
        assert(post.spec_outputs().subrange(0, pre.spec_outputs().len() as int)
            =~= pre.spec_outputs());
    }
}

impl Machine for DualPool {
    type Input = DualPoolInput;
    type Output = DualPoolOutput;

    closed spec fn inv(&self) -> bool {
        self.spec_inv()
    }

    open spec fn spec_step(pre: Self, post: Self, input: Self::Input) -> bool {
        &&& post.spec_guard_isolated()
        &&& match input {
            DualPoolInput::SeedMapped { subregion, handle } => {
                &&& post.spec_outputs().len() == pre.spec_outputs().len() + 1
                &&& ((pre.spec_pending() is None
                    && handle.wf()
                    && pre.spec_ro_slots().len() + pre.spec_rw_slots().len()
                        + pre.spec_free_slots().len() < pre.spec_capacity()
                    && !seq_contains_id(pre.spec_ro_slots(), handle.handle_id)
                    && !seq_contains_id(pre.spec_rw_slots(), handle.handle_id)
                    && !seq_contains_id(pre.spec_free_slots(), handle.handle_id)) ==> {
                    &&& post.spec_slots_of(subregion)
                        == pre.spec_slots_of(subregion).push(handle)
                    &&& post.spec_slots_of(Self::spec_peer(subregion))
                        == pre.spec_slots_of(Self::spec_peer(subregion))
                    &&& post.spec_free_slots() == pre.spec_free_slots()
                    &&& post.spec_outputs()
                        == pre.spec_outputs().push(DualPoolOutput::Seeded {
                            subregion,
                            slot_idx: pre.spec_slots_of(subregion).len() as usize,
                            handle_id: handle.handle_id,
                        })
                })
            }
            DualPoolInput::AllocateParked { handle, front } => {
                &&& post.spec_ro_slots() == pre.spec_ro_slots()
                &&& post.spec_rw_slots() == pre.spec_rw_slots()
                &&& post.spec_outputs().len() == pre.spec_outputs().len() + 1
                &&& ((handle.wf()
                    && pre.spec_ro_slots().len() + pre.spec_rw_slots().len()
                        + pre.spec_free_slots().len() < pre.spec_capacity()
                    && !seq_contains_id(pre.spec_ro_slots(), handle.handle_id)
                    && !seq_contains_id(pre.spec_rw_slots(), handle.handle_id)
                    && !seq_contains_id(pre.spec_free_slots(), handle.handle_id)) ==> {
                    &&& post.spec_free_slots().len() == pre.spec_free_slots().len() + 1
                    &&& post.spec_outputs()
                        == pre.spec_outputs().push(DualPoolOutput::Parked {
                            handle_id: handle.handle_id,
                            front,
                        })
                })
            }
            DualPoolInput::MapFree { target, count } => {
                (pre.spec_pending() is None
                    && count > 0
                    && count <= pre.spec_free_slots().len()
                    && pre.spec_parked_owned(target) >= count as nat) ==> {
                    &&& post.spec_slots_of(target).len()
                        == pre.spec_slots_of(target).len() + count
                    &&& forall|i: int|
                        pre.spec_slots_of(target).len() <= i < post.spec_slots_of(target).len()
                            ==> (#[trigger] post.spec_slots_of(target)[i]).owner == target
                }
            }
            DualPoolInput::BeginRetire { kind, count } => {
                &&& post.spec_ro_slots() == pre.spec_ro_slots()
                &&& post.spec_rw_slots() == pre.spec_rw_slots()
                &&& post.spec_free_slots() == pre.spec_free_slots()
                &&& post.spec_outputs().len() == pre.spec_outputs().len() + 1
                &&& (kind is Relocate ==> {
                    &&& post.spec_pending() == pre.spec_pending()
                    &&& post.spec_outputs() == pre.spec_outputs().push(DualPoolOutput::Refused {
                        rule: DualPoolRule::Relocating,
                    })
                })
                &&& ((pre.spec_pending() is None
                    && !(kind is Relocate)
                    && count > 0
                    && count <= pre.spec_slots_of(spec_retire_source(kind)).len()) ==> {
                    let source = spec_retire_source(kind);
                    let new_units = (pre.spec_slots_of(source).len() - count) as usize;
                    &&& post.spec_pending() == Some(RetireState {
                        kind,
                        count,
                        new_extent_units: new_units,
                        lease_drained: false,
                        publish_drained: !spec_needs_publish_drain(kind),
                    })
                    &&& post.spec_outputs()
                        == pre.spec_outputs().push(DualPoolOutput::ShrinkExtent {
                            source,
                            new_units,
                        })
                })
            }
            DualPoolInput::ObserveLeaseDrain => {
                &&& post.spec_ro_slots() == pre.spec_ro_slots()
                &&& post.spec_rw_slots() == pre.spec_rw_slots()
                &&& post.spec_free_slots() == pre.spec_free_slots()
                &&& match pre.spec_pending() {
                    None => post.spec_pending() is None
                        && post.spec_outputs()
                            == pre.spec_outputs().push(DualPoolOutput::Refused {
                                rule: DualPoolRule::NoActiveRetire,
                            }),
                    Some(p) => post.spec_pending()
                        == Some(RetireState { lease_drained: true, ..p })
                        && post.spec_outputs() == pre.spec_outputs(),
                }
            }
            DualPoolInput::ObservePublishDrain => {
                &&& post.spec_ro_slots() == pre.spec_ro_slots()
                &&& post.spec_rw_slots() == pre.spec_rw_slots()
                &&& post.spec_free_slots() == pre.spec_free_slots()
                &&& match pre.spec_pending() {
                    None => post.spec_pending() is None
                        && post.spec_outputs()
                            == pre.spec_outputs().push(DualPoolOutput::Refused {
                                rule: DualPoolRule::NoActiveRetire,
                            }),
                    Some(p) => post.spec_pending()
                        == Some(RetireState { publish_drained: true, ..p })
                        && post.spec_outputs() == pre.spec_outputs(),
                }
            }
            DualPoolInput::CompleteRetire => match pre.spec_pending() {
                Some(p) if !p.lease_drained
                    || (spec_needs_publish_drain(p.kind) && !p.publish_drained) => {
                    &&& post.spec_ro_slots() == pre.spec_ro_slots()
                    &&& post.spec_rw_slots() == pre.spec_rw_slots()
                    &&& post.spec_free_slots() == pre.spec_free_slots()
                    &&& post.spec_outputs() == pre.spec_outputs().push(DualPoolOutput::Refused {
                        rule: DualPoolRule::UnobservedDrain,
                    })
                }
                Some(p) if p.kind is Relocate => Self::spec_unaliased(pre, post),
                _ => true,
            },
            DualPoolInput::CancelRetire => {
                &&& post.spec_ro_slots() == pre.spec_ro_slots()
                &&& post.spec_rw_slots() == pre.spec_rw_slots()
                &&& post.spec_free_slots() == pre.spec_free_slots()
                &&& match pre.spec_pending() {
                    None => post.spec_pending() is None
                        && post.spec_outputs()
                        == pre.spec_outputs().push(DualPoolOutput::Refused {
                            rule: DualPoolRule::NoActiveRetire,
                        }),
                    Some(p) if p.kind is Relocate => post.spec_pending() == pre.spec_pending()
                        && post.spec_aliases() == pre.spec_aliases()
                        && post.spec_outputs()
                        == pre.spec_outputs().push(DualPoolOutput::Refused {
                            rule: DualPoolRule::Relocating,
                        }),
                    Some(_) => post.spec_pending() is None
                        && post.spec_outputs()
                        == pre.spec_outputs().push(DualPoolOutput::RestoreExtent {
                            ro_units: pre.spec_ro_slots().len() as usize,
                            rw_units: pre.spec_rw_slots().len() as usize,
                        }),
                }
            }
            DualPoolInput::Detach {
                subregion,
                keep_owned,
                bounded_mapped,
                lease_drained,
                publish_drained,
            } => {
                let peer = Self::spec_peer(subregion);
                &&& post.spec_total_owned(peer) == pre.spec_total_owned(peer)
                &&& ((pre.spec_pending() is None
                    && lease_drained
                    && matches!(subregion, Subregion::Immutable)
                    && publish_drained
                    && pre.spec_total_owned(subregion) > keep_owned as nat
                    && pre.spec_peer_borrowed(subregion) > 0) ==> {
                    &&& post.spec_ro_slots() == pre.spec_ro_slots()
                    &&& post.spec_rw_slots() == pre.spec_rw_slots()
                    &&& post.spec_free_slots() == pre.spec_free_slots()
                    &&& post.spec_outputs()
                        == pre.spec_outputs().push(DualPoolOutput::Refused {
                            rule: DualPoolRule::BorrowedByPeer,
                        })
                })
                &&& (matches!(subregion, Subregion::Mutable) ==> {
                    &&& post.spec_ro_slots() == pre.spec_ro_slots()
                    &&& post.spec_total_owned(Subregion::Mutable)
                        >= pre.spec_peer_borrowed(Subregion::Mutable)
                })
                &&& (post.spec_slots_of(subregion).len() == pre.spec_slots_of(subregion).len()
                    || post.spec_slots_of(subregion).len() >= bounded_mapped)
            }
            DualPoolInput::Rehome { target } => {
                let peer = Self::spec_peer(target);
                &&& post.spec_ro_slots().len() == pre.spec_ro_slots().len()
                &&& post.spec_rw_slots().len() == pre.spec_rw_slots().len()
                &&& post.spec_free_slots() == pre.spec_free_slots()
                &&& post.spec_total_owned(Subregion::Immutable)
                    + post.spec_total_owned(Subregion::Mutable)
                    == pre.spec_total_owned(Subregion::Immutable)
                        + pre.spec_total_owned(Subregion::Mutable)
                &&& (pre.spec_pending() is None ==> {
                    &&& post.spec_peer_borrowed(peer) == 0nat
                    &&& post.spec_total_owned(target)
                        == pre.spec_total_owned(target) + pre.spec_peer_borrowed(peer)
                    &&& post.spec_total_owned(peer)
                        == pre.spec_total_owned(peer) - pre.spec_peer_borrowed(peer)
                })
            }
            DualPoolInput::Relocate { subregion, drained } => Self::spec_relocate_step(
                pre,
                post,
                subregion,
                drained,
            ),
            DualPoolInput::Restore { .. } => {
                &&& post.spec_outputs().len() == pre.spec_outputs().len() + 1
                &&& (pre.spec_pending() is Some ==> {
                    &&& post.spec_ro_slots() == pre.spec_ro_slots()
                    &&& post.spec_rw_slots() == pre.spec_rw_slots()
                    &&& post.spec_free_slots() == pre.spec_free_slots()
                    &&& post.spec_outputs()
                        == pre.spec_outputs().push(DualPoolOutput::Refused {
                            rule: DualPoolRule::ActiveRetire,
                        })
                })
            }
        }
    }

    fn take(&mut self, input: Self::Input) {
        match input {
            DualPoolInput::SeedMapped { subregion, handle } => self.seed_mapped(subregion, handle),
            DualPoolInput::AllocateParked { handle, front } => self.allocate_parked(handle, front),
            DualPoolInput::MapFree { target, count } => self.map_free(target, count),
            DualPoolInput::BeginRetire { kind, count } => self.begin_retire(kind, count),
            DualPoolInput::ObserveLeaseDrain => self.observe_lease_drain(),
            DualPoolInput::ObservePublishDrain => self.observe_publish_drain(),
            DualPoolInput::CompleteRetire => self.complete_retire(),
            DualPoolInput::CancelRetire => self.cancel_retire(),
            DualPoolInput::Detach {
                subregion,
                keep_owned,
                bounded_mapped,
                lease_drained,
                publish_drained,
            } => self.detach(
                subregion,
                keep_owned,
                bounded_mapped,
                lease_drained,
                publish_drained,
            ),
            DualPoolInput::Rehome { target } => self.rehome(target),
            DualPoolInput::Restore { subregion, handles } => self.restore(subregion, handles),
            DualPoolInput::Relocate { subregion, drained } => self.relocate(subregion, drained),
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

    fn ro_handle(id: u64) -> SlotHandle {
        SlotHandle {
            handle_id: id,
            owner: Subregion::Immutable,
            column: 0,
        }
    }

    fn rw_handle(id: u64) -> SlotHandle {
        SlotHandle {
            handle_id: id,
            owner: Subregion::Mutable,
            column: 3,
        }
    }

    #[test]
    fn dual_pool_enforces_conservation_guard_isolation_drain_and_owner_exact_detach() {
        let mut pool = DualPool::new(4);
        assert_eq!(pool.guard_index(), 4);
        assert_eq!(pool.rw_start_index(), 5);

        // Seed 2 RO handles and 1 RW handle, plus 1 parked handle (total = 4 == capacity).
        pool.take(DualPoolInput::SeedMapped {
            subregion: Subregion::Immutable,
            handle: ro_handle(10),
        });
        pool.take(DualPoolInput::SeedMapped {
            subregion: Subregion::Immutable,
            handle: ro_handle(11),
        });
        pool.take(DualPoolInput::SeedMapped {
            subregion: Subregion::Mutable,
            handle: rw_handle(20),
        });
        pool.take(DualPoolInput::AllocateParked {
            handle: rw_handle(21),
            front: false,
        });
        let _ = drain(&mut pool);
        assert_eq!(
            (pool.ro_held(), pool.rw_held(), pool.free_held()),
            (2, 1, 1)
        );

        // 5th handle refused by capacity conservation.
        pool.take(DualPoolInput::AllocateParked {
            handle: rw_handle(22),
            front: false,
        });
        assert_eq!(
            drain(&mut pool),
            vec![DualPoolOutput::Refused {
                rule: DualPoolRule::Capacity
            }]
        );

        // Map free handle into MutableArena (now ro=2, rw=2, free=0).
        pool.take(DualPoolInput::MapFree {
            target: Subregion::Mutable,
            count: 1,
        });
        assert_eq!(
            drain(&mut pool),
            vec![DualPoolOutput::MapFree {
                target: Subregion::Mutable,
                dst_start: 6,
                count: 1,
                parked_indices: vec![0],
            }]
        );
        assert_eq!(
            (pool.ro_held(), pool.rw_held(), pool.free_held()),
            (2, 2, 0)
        );

        // Migrate 1 segment RoToRw: refuses CompleteRetire before both lease and publish drains!
        pool.take(DualPoolInput::BeginRetire {
            kind: RetireKind::Migrate(MigrateDir::RoToRw),
            count: 1,
        });
        assert_eq!(
            drain(&mut pool),
            vec![DualPoolOutput::ShrinkExtent {
                source: Subregion::Immutable,
                new_units: 1,
            }]
        );
        pool.take(DualPoolInput::CompleteRetire);
        assert_eq!(
            drain(&mut pool),
            vec![DualPoolOutput::Refused {
                rule: DualPoolRule::UnobservedDrain
            }]
        );
        pool.take(DualPoolInput::ObserveLeaseDrain);
        pool.take(DualPoolInput::CompleteRetire);
        assert_eq!(
            drain(&mut pool),
            vec![DualPoolOutput::Refused {
                rule: DualPoolRule::UnobservedDrain
            }]
        );
        pool.take(DualPoolInput::ObservePublishDrain);
        pool.take(DualPoolInput::CompleteRetire);
        assert_eq!(
            drain(&mut pool),
            vec![DualPoolOutput::MoveRange {
                direction: MigrateDir::RoToRw,
                src_start: 1,
                dst_start: 7,
                count: 1,
            }]
        );
        // Handle 11 (Immutable-owned) now sits at the tail of MutableArena!
        assert_eq!(pool.borrowed_tail_count(Subregion::Mutable), 1);
        assert_eq!(pool.owned_count(Subregion::Immutable), 2);
        assert_eq!(pool.owned_count(Subregion::Mutable), 2);

        // Detach MutableArena down to 1 owned handle: parks borrowed RO handle 11 into free_slots
        // and releases ONLY Mutable-owned handle 21 (Immutable owned count stays 2!).
        pool.take(DualPoolInput::Detach {
            subregion: Subregion::Mutable,
            keep_owned: 1,
            bounded_mapped: 1,
            lease_drained: true,
            publish_drained: false,
        });
        assert_eq!(
            drain(&mut pool),
            vec![DualPoolOutput::Detached {
                subregion: Subregion::Mutable,
                park_tail_start: 7,
                park_tail_count: 1,
                release_parked_indices: vec![],
                release_mapped_start: 6,
                release_mapped_count: 1,
            }]
        );
        assert_eq!(pool.owned_count(Subregion::Immutable), 2);
        assert_eq!(pool.owned_count(Subregion::Mutable), 1);
        assert_eq!(
            (pool.ro_held(), pool.rw_held(), pool.free_held()),
            (1, 1, 1)
        );
    }

    #[test]
    fn detach_refuses_while_peer_borrows_and_unbounded_then_reclaims_parked_and_mapped_in_ordinal_order()
     {
        let mut pool = DualPool::new(16);
        for id in 0..10u64 {
            pool.take(DualPoolInput::SeedMapped {
                subregion: Subregion::Immutable,
                handle: ro_handle(id),
            });
            let _ = drain(&mut pool);
        }
        for id in 100..104u64 {
            pool.take(DualPoolInput::SeedMapped {
                subregion: Subregion::Mutable,
                handle: rw_handle(id),
            });
            let _ = drain(&mut pool);
        }

        // Migrate 3 Immutable segments across the frontier into MutableArena (`RoToRw`).
        pool.take(DualPoolInput::BeginRetire {
            kind: RetireKind::Migrate(MigrateDir::RoToRw),
            count: 3,
        });
        let _ = drain(&mut pool);
        pool.take(DualPoolInput::ObserveLeaseDrain);
        pool.take(DualPoolInput::ObservePublishDrain);
        pool.take(DualPoolInput::CompleteRetire);
        let _ = drain(&mut pool);

        assert_eq!(pool.ro_held(), 7);
        assert_eq!(pool.rw_held(), 7);
        assert_eq!(pool.owned_count(Subregion::Immutable), 10);
        assert_eq!(pool.borrowed_by_peer(Subregion::Immutable), 3);
        assert_eq!(pool.parked_owned(Subregion::Immutable), 0);
        assert_eq!(pool.detach_mapped_after(Subregion::Immutable, 9), None);

        // Detaching Immutable while Mutable still borrows 3 Immutable handles must be refused
        // (`NoBorrowedPeerDetach`), leaving mapped ro_slots untouched and creating zero hole.
        pool.take(DualPoolInput::Detach {
            subregion: Subregion::Immutable,
            keep_owned: 9,
            bounded_mapped: 7,
            lease_drained: true,
            publish_drained: true,
        });
        assert_eq!(
            drain(&mut pool),
            vec![DualPoolOutput::Refused {
                rule: DualPoolRule::BorrowedByPeer,
            }]
        );
        assert_eq!(pool.ro_held(), 7);
        assert_eq!(pool.owned_count(Subregion::Immutable), 10);

        // Return all 3 borrowed handles from MutableArena via Park into free_slots.
        pool.take(DualPoolInput::BeginRetire {
            kind: RetireKind::Park(Subregion::Mutable),
            count: 3,
        });
        let _ = drain(&mut pool);
        pool.take(DualPoolInput::ObserveLeaseDrain);
        pool.take(DualPoolInput::CompleteRetire);
        let _ = drain(&mut pool);

        assert_eq!(pool.ro_held(), 7);
        assert_eq!(pool.rw_held(), 4);
        assert_eq!(pool.borrowed_by_peer(Subregion::Immutable), 0);
        assert_eq!(pool.parked_owned(Subregion::Immutable), 3);
        // `free_slots` holds Immutable handles [7, 8, 9] in ascending ordinal order.
        let free_ids: Vec<u64> = pool.free_slots().iter().map(|h| h.handle_id).collect();
        assert_eq!(free_ids, vec![7, 8, 9]);

        // Reclaim 1 handle from parked tail with bounded_mapped = 7: drops handle 9 (index 2),
        // zero mapped unmap!
        pool.take(DualPoolInput::Detach {
            subregion: Subregion::Immutable,
            keep_owned: 9,
            bounded_mapped: 7,
            lease_drained: true,
            publish_drained: true,
        });
        assert_eq!(
            drain(&mut pool),
            vec![DualPoolOutput::Detached {
                subregion: Subregion::Immutable,
                park_tail_start: 7,
                park_tail_count: 0,
                release_parked_indices: vec![2],
                release_mapped_start: 7,
                release_mapped_count: 0,
            }]
        );
        assert_eq!(
            pool.free_slots()
                .iter()
                .map(|h| h.handle_id)
                .collect::<Vec<_>>(),
            vec![7, 8]
        );
        assert_eq!(pool.ro_held(), 7);

        // Reclaim remaining 2 parked handles (8 then 7) in descending index/ordinal order.
        pool.take(DualPoolInput::Detach {
            subregion: Subregion::Immutable,
            keep_owned: 7,
            bounded_mapped: 7,
            lease_drained: true,
            publish_drained: true,
        });
        assert_eq!(
            drain(&mut pool),
            vec![DualPoolOutput::Detached {
                subregion: Subregion::Immutable,
                park_tail_start: 7,
                park_tail_count: 0,
                release_parked_indices: vec![1, 0],
                release_mapped_start: 7,
                release_mapped_count: 0,
            }]
        );
        assert_eq!(pool.free_held(), 0);
        assert_eq!(pool.ro_held(), 7);

        // Shrinking mapped ro_slots below bounded_mapped=7 must be refused (`NoUnboundedDetach`).
        pool.take(DualPoolInput::Detach {
            subregion: Subregion::Immutable,
            keep_owned: 5,
            bounded_mapped: 7,
            lease_drained: true,
            publish_drained: true,
        });
        assert_eq!(
            drain(&mut pool),
            vec![DualPoolOutput::Refused {
                rule: DualPoolRule::UnboundedMappedSlot,
            }]
        );
        assert_eq!(pool.ro_held(), 7);

        // Once scheduler bounds Immutable to 5 mapped segments, Detach releases ro_slots[5..7].
        pool.take(DualPoolInput::Detach {
            subregion: Subregion::Immutable,
            keep_owned: 5,
            bounded_mapped: 5,
            lease_drained: true,
            publish_drained: true,
        });
        assert_eq!(
            drain(&mut pool),
            vec![DualPoolOutput::Detached {
                subregion: Subregion::Immutable,
                park_tail_start: 7,
                park_tail_count: 0,
                release_parked_indices: vec![],
                release_mapped_start: 5,
                release_mapped_count: 2,
            }]
        );
        assert_eq!(
            pool.ro_slots()
                .iter()
                .map(|h| h.handle_id)
                .collect::<Vec<_>>(),
            vec![0, 1, 2, 3, 4]
        );
    }

    #[test]
    fn mutable_detach_releases_unborrowed_tail_while_immutable_borrows_and_releases_parked_descending()
     {
        let mut pool = DualPool::new(12);
        for id in 0..4u64 {
            pool.take(DualPoolInput::SeedMapped {
                subregion: Subregion::Immutable,
                handle: ro_handle(id),
            });
            let _ = drain(&mut pool);
        }
        for id in 100..108u64 {
            pool.take(DualPoolInput::SeedMapped {
                subregion: Subregion::Mutable,
                handle: rw_handle(id),
            });
            let _ = drain(&mut pool);
        }

        // Migrate 3 Mutable handles into ImmutableArena (`RwToRo`): ro_slots has 7 handles
        // (4 RO + 3 borrowed RW), rw_slots has 5 handles (100..105).
        pool.take(DualPoolInput::BeginRetire {
            kind: RetireKind::Migrate(MigrateDir::RwToRo),
            count: 3,
        });
        let _ = drain(&mut pool);
        pool.take(DualPoolInput::ObserveLeaseDrain);
        pool.take(DualPoolInput::ObservePublishDrain);
        pool.take(DualPoolInput::CompleteRetire);
        let _ = drain(&mut pool);

        assert_eq!(pool.borrowed_by_peer(Subregion::Mutable), 3);
        assert_eq!(pool.detach_mapped_after(Subregion::Mutable, 6), Some(3));
        // Still enforces `NoUnboundedDetach` if rw_slots is bounded at 5.
        pool.take(DualPoolInput::Detach {
            subregion: Subregion::Mutable,
            keep_owned: 6,
            bounded_mapped: 5,
            lease_drained: true,
            publish_drained: false,
        });
        assert_eq!(
            drain(&mut pool),
            vec![DualPoolOutput::Refused {
                rule: DualPoolRule::UnboundedMappedSlot,
            }]
        );

        // Once rw_slots is bounded to 3, unsegmented Mutable detaches 2 unborrowed tail handles
        // (`103, 104`) even while Immutable borrows 3 Mutable handles, leaving `ro_slots` intact.
        pool.take(DualPoolInput::Detach {
            subregion: Subregion::Mutable,
            keep_owned: 6,
            bounded_mapped: 3,
            lease_drained: true,
            publish_drained: false,
        });
        assert_eq!(
            drain(&mut pool),
            vec![DualPoolOutput::Detached {
                subregion: Subregion::Mutable,
                park_tail_start: pool.rw_start_index() + 5,
                park_tail_count: 0,
                release_parked_indices: vec![],
                release_mapped_start: pool.rw_start_index() + 3,
                release_mapped_count: 2,
            }]
        );
        assert_eq!(pool.rw_held(), 3);
        assert_eq!(pool.ro_held(), 7);
        assert_eq!(pool.owned_count(Subregion::Mutable), 6);
        assert_eq!(pool.owned_count(Subregion::Immutable), 4);
        assert_eq!(pool.borrowed_by_peer(Subregion::Mutable), 3);

        // Requesting keep_owned=0 clamps at `peer_borrowed=3`, releasing the remaining 3 rw_slots
        // without touching the 3 borrowed Mutable handles in `ro_slots`.
        pool.take(DualPoolInput::Detach {
            subregion: Subregion::Mutable,
            keep_owned: 0,
            bounded_mapped: 0,
            lease_drained: true,
            publish_drained: false,
        });
        assert_eq!(
            drain(&mut pool),
            vec![DualPoolOutput::Detached {
                subregion: Subregion::Mutable,
                park_tail_start: pool.rw_start_index() + 3,
                park_tail_count: 0,
                release_parked_indices: vec![],
                release_mapped_start: pool.rw_start_index(),
                release_mapped_count: 3,
            }]
        );
        assert_eq!(pool.rw_held(), 0);
        assert_eq!(pool.ro_held(), 7);
        assert_eq!(pool.owned_count(Subregion::Mutable), 3);
        assert_eq!(pool.owned_count(Subregion::Immutable), 4);

        // Park the 3 borrowed Mutable handles back from ImmutableArena.
        pool.take(DualPoolInput::BeginRetire {
            kind: RetireKind::Park(Subregion::Immutable),
            count: 3,
        });
        let _ = drain(&mut pool);
        pool.take(DualPoolInput::ObserveLeaseDrain);
        pool.take(DualPoolInput::ObservePublishDrain);
        pool.take(DualPoolInput::CompleteRetire);
        let _ = drain(&mut pool);

        // `free_slots` holds Mutable handles [107, 106, 105] (highest ordinal at front).
        assert_eq!(
            pool.free_slots()
                .iter()
                .map(|h| h.handle_id)
                .collect::<Vec<_>>(),
            vec![107, 106, 105]
        );
        // Releasing 2 Mutable handles removes indices [1, 0] (handles 106 and 107) in strictly
        // descending index order, leaving lowest ordinal 105 parked and rw_slots untouched.
        pool.take(DualPoolInput::Detach {
            subregion: Subregion::Mutable,
            keep_owned: 1,
            bounded_mapped: 0,
            lease_drained: true,
            publish_drained: false,
        });
        assert_eq!(
            drain(&mut pool),
            vec![DualPoolOutput::Detached {
                subregion: Subregion::Mutable,
                park_tail_start: pool.rw_start_index(),
                park_tail_count: 0,
                release_parked_indices: vec![1, 0],
                release_mapped_start: pool.rw_start_index(),
                release_mapped_count: 0,
            }]
        );
        assert_eq!(
            pool.free_slots()
                .iter()
                .map(|h| h.handle_id)
                .collect::<Vec<_>>(),
            vec![105]
        );
        assert_eq!(pool.rw_held(), 0);
    }

    #[test]
    fn rehome_transfers_borrowed_handles_and_unblocks_immutable_detach() {
        let mut pool = DualPool::new(12);
        for id in 0..8u64 {
            pool.take(DualPoolInput::SeedMapped {
                subregion: Subregion::Immutable,
                handle: ro_handle(id),
            });
            let _ = drain(&mut pool);
        }
        for id in 100..102u64 {
            pool.take(DualPoolInput::SeedMapped {
                subregion: Subregion::Mutable,
                handle: rw_handle(id),
            });
            let _ = drain(&mut pool);
        }

        // Migrate 3 Immutable segments into MutableArena (`RoToRw`).
        pool.take(DualPoolInput::BeginRetire {
            kind: RetireKind::Migrate(MigrateDir::RoToRw),
            count: 3,
        });
        let _ = drain(&mut pool);
        pool.take(DualPoolInput::ObserveLeaseDrain);
        pool.take(DualPoolInput::ObservePublishDrain);
        pool.take(DualPoolInput::CompleteRetire);
        let _ = drain(&mut pool);

        assert_eq!(pool.borrowed_by_peer(Subregion::Immutable), 3);
        // Rehome while a retire is active must be refused with ActiveRetire.
        pool.take(DualPoolInput::BeginRetire {
            kind: RetireKind::Park(Subregion::Immutable),
            count: 1,
        });
        let _ = drain(&mut pool);
        pool.take(DualPoolInput::Rehome {
            target: Subregion::Mutable,
        });
        assert_eq!(
            drain(&mut pool),
            vec![DualPoolOutput::Refused {
                rule: DualPoolRule::ActiveRetire,
            }]
        );
        pool.take(DualPoolInput::CancelRetire);
        let _ = drain(&mut pool);

        // Atomic Rehome transfers all 3 borrowed handles to Mutable without moving any slot.
        let pre_rw_ids: Vec<u64> = pool.rw_slots().iter().map(|h| h.handle_id).collect();
        pool.take(DualPoolInput::Rehome {
            target: Subregion::Mutable,
        });
        assert_eq!(
            drain(&mut pool),
            vec![DualPoolOutput::Rehomed {
                target: Subregion::Mutable,
                count: 3,
            }]
        );
        assert_eq!(pool.borrowed_by_peer(Subregion::Immutable), 0);
        assert_eq!(pool.owned_count(Subregion::Immutable), 5);
        assert_eq!(pool.owned_count(Subregion::Mutable), 5);
        assert_eq!(
            pool.rw_slots()
                .iter()
                .map(|h| h.handle_id)
                .collect::<Vec<_>>(),
            pre_rw_ids
        );
        assert!(
            pool.rw_slots()
                .iter()
                .all(|h| h.owner == Subregion::Mutable && h.column == 3)
        );

        // Now Immutable detaches 3 tail segments immediately while rw_slots stays 100% live!
        pool.take(DualPoolInput::Detach {
            subregion: Subregion::Immutable,
            keep_owned: 2,
            bounded_mapped: 2,
            lease_drained: true,
            publish_drained: true,
        });
        assert_eq!(
            drain(&mut pool),
            vec![DualPoolOutput::Detached {
                subregion: Subregion::Immutable,
                park_tail_start: 5,
                park_tail_count: 0,
                release_parked_indices: vec![],
                release_mapped_start: 2,
                release_mapped_count: 3,
            }]
        );
        assert_eq!(pool.ro_held(), 2);
        assert_eq!(pool.rw_held(), 5);
        assert_eq!(pool.owned_count(Subregion::Mutable), 5);
    }

    #[test]
    fn owner_first_map_free_preserves_ordinals_and_only_borrows_after_own_parked() {
        // Reproduce Bug X-3's exact `free_slots` ordering after parking `[RW, RO, RW]`:
        // `free_slots` ends up with RW handles at the front and RO handles at the back.
        // `MapFree(Mutable, ...)` must consume Mutable-owned handles first (back-to-front)
        // before ever re-borrowing an Immutable-owned handle; symmetrically `MapFree(Immutable, ...)`
        // consumes Immutable-owned handles first (front-to-back) before borrowing Mutable-owned.
        let mut pool = DualPool::new(12);
        for h in [
            rw_handle(100),
            rw_handle(101),
            ro_handle(10),
            rw_handle(102),
            ro_handle(11),
            ro_handle(12),
        ] {
            pool.take(DualPoolInput::AllocateParked {
                handle: h,
                front: false,
            });
            let _ = drain(&mut pool);
        }
        // free_slots = [RW(100), RW(101), RO(10), RW(102), RO(11), RO(12)]

        // Mutable asks for 2: must select indices [3, 1] -> [RW(102), RW(101)] in back-to-front
        // order, leaving zero Immutable handles borrowed by Mutable!
        pool.take(DualPoolInput::MapFree {
            target: Subregion::Mutable,
            count: 2,
        });
        assert_eq!(
            drain(&mut pool),
            vec![DualPoolOutput::MapFree {
                target: Subregion::Mutable,
                dst_start: pool.rw_start_index(),
                count: 2,
                parked_indices: vec![3, 1],
            }]
        );
        assert_eq!(
            pool.rw_slots()
                .iter()
                .map(|h| h.handle_id)
                .collect::<Vec<_>>(),
            vec![102, 101]
        );
        assert_eq!(pool.borrowed_by_peer(Subregion::Immutable), 0);
        // Remaining free_slots = [RW(100), RO(10), RO(11), RO(12)]
        assert_eq!(
            pool.free_slots()
                .iter()
                .map(|h| h.handle_id)
                .collect::<Vec<_>>(),
            vec![100, 10, 11, 12]
        );

        // Immutable asks for 2: must select indices [1, 2] -> [RO(10), RO(11)] front-to-back,
        // leaving RW(100) untouched and zero Mutable handles borrowed by Immutable!
        pool.take(DualPoolInput::MapFree {
            target: Subregion::Immutable,
            count: 2,
        });
        assert_eq!(
            drain(&mut pool),
            vec![DualPoolOutput::MapFree {
                target: Subregion::Immutable,
                dst_start: 0,
                count: 2,
                parked_indices: vec![1, 2],
            }]
        );
        assert_eq!(
            pool.ro_slots()
                .iter()
                .map(|h| h.handle_id)
                .collect::<Vec<_>>(),
            vec![10, 11]
        );
        assert_eq!(pool.borrowed_by_peer(Subregion::Mutable), 0);
        // Remaining free_slots = [RW(100), RO(12)]

        // Mutable now asks for 2 when only 1 RW handle remains: must take RW(100) FIRST, then
        // borrow RO(12) only for the 1-segment deficit.
        pool.take(DualPoolInput::MapFree {
            target: Subregion::Mutable,
            count: 2,
        });
        assert_eq!(
            drain(&mut pool),
            vec![DualPoolOutput::MapFree {
                target: Subregion::Mutable,
                dst_start: pool.rw_start_index() + 2,
                count: 2,
                parked_indices: vec![0, 1],
            }]
        );
        assert_eq!(
            pool.rw_slots()
                .iter()
                .map(|h| h.handle_id)
                .collect::<Vec<_>>(),
            vec![102, 101, 100, 12]
        );
        assert_eq!(pool.borrowed_by_peer(Subregion::Immutable), 1);
        assert_eq!(pool.peer_borrowed_floor(Subregion::Immutable), 3);
    }

    /// A pool of capacity 12 whose `MutableArena` maps `[RW(100), RW(101), RO(3), RW(103),
    /// RO(2), RW(105)]` (two borrowed `ImmutableArena` handles buried under own handles) and
    /// whose `ImmutableArena` maps `[RO(0), RO(1)]`.
    fn pool_with_buried_borrows() -> DualPool {
        let mut pool = DualPool::new(12);
        for id in 0..4u64 {
            pool.take(DualPoolInput::SeedMapped {
                subregion: Subregion::Immutable,
                handle: ro_handle(id),
            });
        }
        let mapped = |pool: &mut DualPool, id: u64| {
            pool.take(DualPoolInput::SeedMapped {
                subregion: Subregion::Mutable,
                handle: rw_handle(id),
            });
        };
        let borrow = |pool: &mut DualPool| {
            pool.take(DualPoolInput::BeginRetire {
                kind: RetireKind::Migrate(MigrateDir::RoToRw),
                count: 1,
            });
            pool.take(DualPoolInput::ObserveLeaseDrain);
            pool.take(DualPoolInput::ObservePublishDrain);
            pool.take(DualPoolInput::CompleteRetire);
        };
        mapped(&mut pool, 100);
        mapped(&mut pool, 101);
        borrow(&mut pool);
        mapped(&mut pool, 103);
        borrow(&mut pool);
        mapped(&mut pool, 105);
        let _ = drain(&mut pool);
        let ids: Vec<u64> = pool.rw_slots().iter().map(|h| h.handle_id).collect();
        assert_eq!(ids, vec![100, 101, 3, 103, 2, 105]);
        pool
    }

    #[test]
    fn relocate_fills_holes_with_own_handles_and_keeps_aliases_until_their_launches_return() {
        let mut pool = pool_with_buried_borrows();
        let rw_start = pool.rw_start_index();
        assert_eq!(pool.peer_borrowed_floor(Subregion::Immutable), 2);

        // Not observed drained: nothing moves.
        pool.take(DualPoolInput::Relocate {
            subregion: Subregion::Mutable,
            drained: false,
        });
        assert_eq!(
            drain(&mut pool),
            vec![DualPoolOutput::Refused {
                rule: DualPoolRule::UnobservedDrain
            }]
        );

        // The own handle above the new top (RW(105) at slot 5) fills the hole at slot 2; RW(103)
        // stays at slot 3; both borrowed handles are parked at the back of `free_slots`.
        pool.take(DualPoolInput::Relocate {
            subregion: Subregion::Mutable,
            drained: true,
        });
        assert_eq!(
            drain(&mut pool),
            vec![DualPoolOutput::Relocated {
                subregion: Subregion::Mutable,
                parked: vec![rw_start + 2, rw_start + 4],
                aliases: vec![(rw_start + 5, rw_start + 2)],
            }]
        );
        let ids: Vec<u64> = pool.rw_slots().iter().map(|h| h.handle_id).collect();
        assert_eq!(ids, vec![100, 101, 105, 103]);
        let free: Vec<u64> = pool.free_slots().iter().map(|h| h.handle_id).collect();
        assert_eq!(free, vec![3, 2]);
        assert_eq!(pool.borrowed_by_peer(Subregion::Immutable), 0);
        assert_eq!(pool.owned_count(Subregion::Immutable), 4);
        assert_eq!(pool.owned_count(Subregion::Mutable), 4);
        assert_eq!(pool.aliases(), &[(5, 2)]);
        assert_eq!(
            pool.pending(),
            Some(RetireState {
                kind: RetireKind::Relocate(Subregion::Mutable),
                count: 1,
                new_extent_units: 4,
                lease_drained: false,
                publish_drained: true,
            })
        );

        // While the old address of RW(105) is mapped, no handle maps over it, and the relocation
        // is not cancelled.
        pool.take(DualPoolInput::MapFree {
            target: Subregion::Mutable,
            count: 1,
        });
        pool.take(DualPoolInput::CancelRetire);
        pool.take(DualPoolInput::CompleteRetire);
        assert_eq!(
            drain(&mut pool),
            vec![
                DualPoolOutput::Refused {
                    rule: DualPoolRule::ActiveRetire
                },
                DualPoolOutput::Refused {
                    rule: DualPoolRule::Relocating
                },
                DualPoolOutput::Refused {
                    rule: DualPoolRule::UnobservedDrain
                },
            ]
        );

        // Once the launches issued before the extent shrank returned, the old address goes.
        pool.take(DualPoolInput::ObserveLeaseDrain);
        pool.take(DualPoolInput::CompleteRetire);
        assert_eq!(
            drain(&mut pool),
            vec![DualPoolOutput::Unaliased {
                subregion: Subregion::Mutable,
                slots: vec![rw_start + 5],
            }]
        );
        assert_eq!(pool.pending(), None);
        assert!(pool.aliases().is_empty());

        // The read-only half now releases segments: nothing it owns is borrowed.
        pool.take(DualPoolInput::Detach {
            subregion: Subregion::Immutable,
            keep_owned: 2,
            bounded_mapped: 0,
            lease_drained: true,
            publish_drained: true,
        });
        let outputs = drain(&mut pool);
        assert!(
            matches!(outputs.as_slice(), [DualPoolOutput::Detached { .. }]),
            "{outputs:?}"
        );
        assert_eq!(pool.owned_count(Subregion::Immutable), 2);
    }

    #[test]
    fn relocate_with_borrows_only_on_top_parks_them_without_aliases() {
        let mut pool = DualPool::new(8);
        for id in 0..2u64 {
            pool.take(DualPoolInput::SeedMapped {
                subregion: Subregion::Immutable,
                handle: ro_handle(id),
            });
        }
        for id in 100..102u64 {
            pool.take(DualPoolInput::SeedMapped {
                subregion: Subregion::Mutable,
                handle: rw_handle(id),
            });
        }
        let _ = drain(&mut pool);
        pool.take(DualPoolInput::Relocate {
            subregion: Subregion::Mutable,
            drained: true,
        });
        pool.take(DualPoolInput::BeginRetire {
            kind: RetireKind::Migrate(MigrateDir::RoToRw),
            count: 1,
        });
        pool.take(DualPoolInput::ObserveLeaseDrain);
        pool.take(DualPoolInput::ObservePublishDrain);
        pool.take(DualPoolInput::CompleteRetire);
        let rw_start = pool.rw_start_index();
        assert_eq!(
            drain(&mut pool)[0],
            DualPoolOutput::Refused {
                rule: DualPoolRule::ZeroCount
            }
        );

        pool.take(DualPoolInput::Relocate {
            subregion: Subregion::Mutable,
            drained: true,
        });
        assert_eq!(
            drain(&mut pool),
            vec![DualPoolOutput::Relocated {
                subregion: Subregion::Mutable,
                parked: vec![rw_start + 2],
                aliases: vec![],
            }]
        );
        assert_eq!(pool.pending(), None);
        assert_eq!(pool.rw_held(), 2);
        assert_eq!(pool.borrowed_by_peer(Subregion::Immutable), 0);

        // A relocation's retirement begins only by `Relocate`.
        pool.take(DualPoolInput::BeginRetire {
            kind: RetireKind::Relocate(Subregion::Mutable),
            count: 1,
        });
        assert_eq!(
            drain(&mut pool),
            vec![DualPoolOutput::Refused {
                rule: DualPoolRule::Relocating
            }]
        );
    }

    #[test]
    fn peer_borrowed_floor_tracks_lowest_buried_borrowed_slot() {
        let mut pool = DualPool::new(12);
        for id in 0..4u64 {
            pool.take(DualPoolInput::SeedMapped {
                subregion: Subregion::Immutable,
                handle: ro_handle(id),
            });
            let _ = drain(&mut pool);
        }
        for id in 100..102u64 {
            pool.take(DualPoolInput::SeedMapped {
                subregion: Subregion::Mutable,
                handle: rw_handle(id),
            });
            let _ = drain(&mut pool);
        }
        assert_eq!(pool.peer_borrowed_floor(Subregion::Immutable), 2);

        // Migrate 2 RO handles into rw_slots -> rw_slots = [RW(100), RW(101), RO(3), RO(2)].
        pool.take(DualPoolInput::BeginRetire {
            kind: RetireKind::Migrate(MigrateDir::RoToRw),
            count: 2,
        });
        let _ = drain(&mut pool);
        pool.take(DualPoolInput::ObserveLeaseDrain);
        pool.take(DualPoolInput::ObservePublishDrain);
        pool.take(DualPoolInput::CompleteRetire);
        let _ = drain(&mut pool);
        assert_eq!(pool.peer_borrowed_floor(Subregion::Immutable), 2);

        // Stack 3 new RW handles above the borrowed RO handles -> [RW, RW, RO, RO, RW, RW, RW].
        for id in 102..105u64 {
            pool.take(DualPoolInput::SeedMapped {
                subregion: Subregion::Mutable,
                handle: rw_handle(id),
            });
            let _ = drain(&mut pool);
        }
        assert_eq!(pool.rw_held(), 7);
        assert_eq!(pool.borrowed_by_peer(Subregion::Immutable), 2);
        assert_eq!(pool.peer_borrowed_floor(Subregion::Immutable), 2);
        // Parking `rw_held - peer_borrowed_floor = 5` clears all buried RO handles in one pass,
        // and restoring 3 RW handles via owner-first `MapFree` leaves `peer_borrowed == 0`!
        pool.take(DualPoolInput::BeginRetire {
            kind: RetireKind::Park(Subregion::Mutable),
            count: 5,
        });
        let _ = drain(&mut pool);
        pool.take(DualPoolInput::ObserveLeaseDrain);
        pool.take(DualPoolInput::CompleteRetire);
        let _ = drain(&mut pool);
        assert_eq!(pool.rw_held(), 2);
        assert_eq!(pool.borrowed_by_peer(Subregion::Immutable), 0);
        assert_eq!(pool.parked_owned(Subregion::Mutable), 3);
        assert_eq!(pool.parked_owned(Subregion::Immutable), 2);

        pool.take(DualPoolInput::MapFree {
            target: Subregion::Mutable,
            count: 3,
        });
        let _ = drain(&mut pool);
        assert_eq!(pool.rw_held(), 5);
        assert_eq!(pool.borrowed_by_peer(Subregion::Immutable), 0);
        assert_eq!(pool.parked_owned(Subregion::Immutable), 2);
    }
}
