//! Refinement of concrete [`BufferPool`] state to the unified permission ledger model
//! ([`crate::ledger::model`]).
//!
//! Built directly over [`BufferPool`]'s concrete tables (`topology.regions`, `store.blocks`,
//! `store.cache`, `store.holds`, `workload.owners`, `workload.groups`, `workload.copies`,
//! `handoffs.borrows`, `handoffs.imported_sources`, `paging.placing`) without routing through
//! `spec_view`, and without adding any inputs to [`crate::ledger::model`]:
//!
//! - **Resources & region quotas**: each live physical unit `(region, u)` held by a live block's
//!   runs is one [`ResourceKind::Page`] resource (`unit_id(region, u)`) drawn from its region's
//!   quota (`region as QuotaId`, `amount = 1`). Free and outside region units are absent from
//!   `m.resources`; every non-free member unit of every region is drawn from its region quota.
//! - **Whole loans (`PermissionMode::Whole`, `Lifetime::Completion`)**: private owner blocks (`Held::Private`
//!   and `Owner::slot`), dedicated private/slot copy write targets (`cw == 1` or `sw == 1`), and
//!   detached private blocks awaiting `Deferred::Commit` (with no cache/import entry, shared pin,
//!   host hold, cross-host borrow, non-commit deferred work, non-write copy, or placement) are
//!   lent whole to their unique writer/owner under [`Lifetime::Completion`].
//! - **Shared loans (`PermissionMode::Share`)**: cached, imported-dedup, multi-holder, deferred-release,
//!   deferred-replicate, read/fill/put copy, host-held, and cross-host borrowed blocks are
//!   published (`Carrier::Frac(WHOLE, Value::Named(u))`) and lend one unit share per active holder:
//!   - Local owners, deferred work groups waiting on device batch completion (`Deferred::Release`,
//!     `Deferred::Commit`, `Deferred::Replicate`), KV-program host holds (`store.holds`), in-flight
//!     copy tasks (`workload.copies`), and arena placements (`paging.placing`) hold
//!     [`Lifetime::Completion`] shares.
//!   - Cross-host borrows in `handoffs.borrows` — both active (`peer < REVOKING`) and revoking
//!     (`peer >= REVOKING`) — hold [`Lifetime::CrossHost`] shares under `Holder::Remote(borrow_peer(peer))`.
//!     Disconnecting a borrower (`Input::BorrowerGone`) moves its key from `peer` to
//!     `peer + REVOKING`, preserving the normalized `CrossHostBorrow` share key so no cross-host
//!     loan ends without fencing evidence; only normal return (`Input::ReleaseBorrows` ->
//!     `Step::Return`) or completed revocation (`Input::Revoked` -> `Step::End { status: None }`)
//!     ends the `Lifetime::CrossHost` loan permanently.
//!
//! The proof is structured in two layers so Verus verifies every transition at default `rlimit`:
//! 1. **Layer 1 (`UnitSlot` map -> `ledger::model::View`)**: characterizes the ledger view,
//!    proves `slots_inv ==> model::inv`, proves all nine atomic ledger steps (including
//!    `Lifetime::CrossHost` lending, return, and `Step::End { status: None }` revocation), and
//!    composes them into a general multi-unit transition theorem ([`lemma_slots_transition`]).
//! 2. **Layer 2 (Concrete `BufferPool` + `PoolLedger` -> `UnitSlot` map)**: projects concrete
//!    `BufferPool` state into per-unit permission shapes, proves `safe_inv ==> ledger::model::inv`,
//!    initial-state refinement, every `BufferPool` / `Machine::take` operation refinement
//!    (including explicit cross-host disconnect/revocation lemmas), and lifts the ledger's
//!    isolation and reclamation theorems onto [`BufferPool`].

use vstd::prelude::*;

use crate::collections::{lemma_seq_sum_at, lemma_seq_sum_two_at, seq_sum};
use crate::ledger::QuotaId;
use crate::ledger::algebra::*;
use crate::ledger::model::View;
use crate::ledger::model::{self, *};
use crate::ledger::theorems::{self, completes};
use crate::machine::Machine;
use crate::storage::{GroupId, OwnerId, RequestId};
use vstd::prelude::View as _;

use super::BufferPool;
use super::invariants::*;
use super::lends::REVOKING;
use super::machine::Input;
use super::region::Run;
use super::types::*;

verus! {

broadcast use {
    vstd::set_lib::group_set_lib_default,
    vstd::set_lib::range_set_properties,
    vstd::seq_lib::group_seq_properties,
};

// ===========================================================================
// 0. Finite-set summation helpers
// ===========================================================================

/// Mathematical sum of `f(x)` over every element `x` of a finite set `s`.
pub open spec fn set_sum<K>(s: Set<K>, f: spec_fn(K) -> nat) -> nat
    decreases s.len(),
{
    if !s.is_empty() {
        let x = s.choose();
        f(x) + set_sum(s.remove(x), f)
    } else {
        0
    }
}

proof fn lemma_set_sum_empty<K>(f: spec_fn(K) -> nat)
    ensures
        set_sum(Set::<K>::empty(), f) == 0,
{
}

proof fn lemma_set_sum_remove<K>(s: Set<K>, x: K, f: spec_fn(K) -> nat)
    requires
        s.contains(x),
    ensures
        set_sum(s, f) == f(x) + set_sum(s.remove(x), f),
    decreases s.len(),
{
    let y = s.choose();
    if y != x {
        let s1 = s.remove(y);
        assert(s1.contains(x));
        lemma_set_sum_remove(s1, x, f);
        let s2 = s.remove(x);
        assert(s2.contains(y));
        lemma_set_sum_remove(s2, y, f);
        assert(s1.remove(x) =~= s2.remove(y));
    }
}

proof fn lemma_set_sum_eq<K>(
    s1: Set<K>,
    s2: Set<K>,
    f1: spec_fn(K) -> nat,
    f2: spec_fn(K) -> nat,
)
    requires
        s1 =~= s2,
        forall|x: K| s1.contains(x) ==> f1(x) == f2(x),
    ensures
        set_sum(s1, f1) == set_sum(s2, f2),
    decreases s1.len(),
{
    assert(s1 == s2);
    if !s1.is_empty() {
        let x = s1.choose();
        lemma_set_sum_eq(s1.remove(x), s2.remove(x), f1, f2);
    }
}

proof fn lemma_set_sum_zero<K>(s: Set<K>, f: spec_fn(K) -> nat)
    requires
        forall|x: K| s.contains(x) ==> f(x) == 0,
    ensures
        set_sum(s, f) == 0,
    decreases s.len(),
{
    if !s.is_empty() {
        let x = s.choose();
        lemma_set_sum_zero(s.remove(x), f);
    }
}

proof fn lemma_seq_sum_pos_exists<V>(s: Seq<V>, f: spec_fn(V) -> nat)
    requires
        seq_sum(s, f) > 0,
    ensures
        exists|i: int| 0 <= i < s.len() && f(#[trigger] s[i]) > 0,
    decreases s.len(),
{
    if s.len() > 0 {
        let last = s.len() - 1;
        if f(s[last]) > 0 {
            assert(0 <= last < s.len() && f(s[last]) > 0);
        } else {
            assert(s.last() == s[last]);
            assert(seq_sum(s.drop_last(), f) > 0);
            lemma_seq_sum_pos_exists(s.drop_last(), f);
            let i = choose|i: int| 0 <= i < s.drop_last().len() && f(#[trigger] s.drop_last()[i]) > 0;
            assert(s[i] == s.drop_last()[i]);
            assert(0 <= i < s.len() && f(s[i]) > 0);
        }
    }
}

/// Cardinality bound for `s.map(f)`: mapping never increases the size of a finite set.
proof fn lemma_set_map_len_le<A, B>(s: Set<A>, f: spec_fn(A) -> B)
    ensures
        s.map(f).len() <= s.len(),
    decreases s.len(),
{
    if s.is_empty() {
        assert(s.map(f) =~= Set::<B>::empty());
    } else {
        let a0 = s.choose();
        let rest = s.remove(a0);
        lemma_set_map_len_le(rest, f);
        assert(s.map(f) =~= rest.map(f).insert(f(a0))) by {
            assert forall|b: B| s.map(f).contains(b) <==> rest.map(f).insert(f(a0)).contains(b) by {
                if s.map(f).contains(b) {
                    let a = choose|a: A| s.contains(a) && f(a) == b;
                    if a != a0 {
                        assert(rest.contains(a));
                        assert(rest.map(f).contains(b));
                    }
                }
                if rest.map(f).contains(b) {
                    let a = choose|a: A| rest.contains(a) && f(a) == b;
                    assert(s.contains(a));
                }
            }
        }
    }
}

/// Cardinality bound for union of two finite sets.
proof fn lemma_set_union_len_le<A>(a: Set<A>, b: Set<A>)
    ensures
        a.union(b).len() <= a.len() + b.len(),
    decreases b.len(),
{
    if b.is_empty() {
        assert(a.union(b) =~= a);
    } else {
        let x = b.choose();
        let rest = b.remove(x);
        lemma_set_union_len_le(a, rest);
        assert(a.union(b) =~= a.union(rest).insert(x));
    }
}

// ===========================================================================
// 1. Layer 1: UnitSlot map -> ledger::model::View
// ===========================================================================

/// Exclusive upper bound of `u8` region ids cast to `QuotaId` (`0..256`).
/// Fixed across all transitions so `m.quotas.dom()` and every `Quota::limit` remain constant as
/// required by `ledger::model::next`, while [`BufferPool::safe_inv`] enforces dynamic per-region
/// capacities (`free_units + held_units == units`).
pub const REGION_QUOTA_BOUND: QuotaId = 256;

/// Upper bound of encoded physical unit object ids (`256 * 2^32`).
pub const UNIT_ID_BOUND: ResourceId = 256u64 << 32u64;

/// Set of all per-region quotas (`0 .. 256`).
pub open spec fn all_region_quotas() -> Set<QuotaId> {
    Set::<QuotaId>::range(0, REGION_QUOTA_BOUND)
}

/// Encodes physical unit `(region, unit)` injectively into a ledger [`ResourceId`].
pub open spec fn unit_id(region: u8, unit: u32) -> ResourceId {
    ((region as u64) << 32u64) | (unit as u64)
}

/// Recovers the region index encoded in a physical unit [`ResourceId`].
pub open spec fn unit_region(obj: ResourceId) -> u8 {
    (obj >> 32u64) as u8
}

/// Recovers the unit index encoded in a physical unit [`ResourceId`].
pub open spec fn unit_index(obj: ResourceId) -> u32 {
    (obj & 0xFFFF_FFFFu64) as u32
}

/// Bit-vector round-trip and upper bound for [`unit_id`].
pub proof fn lemma_unit_id_roundtrip(region: u8, unit: u32)
    ensures
        unit_region(unit_id(region, unit)) == region,
        unit_index(unit_id(region, unit)) == unit,
        unit_id(region, unit) < UNIT_ID_BOUND,
{
    let r = region as u64;
    let u = unit as u64;
    let id = (r << 32u64) | u;
    assert(
        ((id >> 32u64) == r)
            && ((id & 0xFFFF_FFFFu64) == u)
            && (id < (256u64 << 32u64))
    ) by (bit_vector)
        requires
            r < 256u64,
            u < 0x1_0000_0000u64,
            id == ((r << 32u64) | u);
}

/// Injectivity of [`unit_id`].
pub proof fn lemma_unit_id_injective(r1: u8, u1: u32, r2: u8, u2: u32)
    requires
        unit_id(r1, u1) == unit_id(r2, u2),
    ensures
        r1 == r2,
        u1 == u2,
{
    lemma_unit_id_roundtrip(r1, u1);
    lemma_unit_id_roundtrip(r2, u2);
}

/// Strips the [`REVOKING`] bit from a borrow key's peer id so an active borrow (`peer < REVOKING`)
/// and its in-flight revocation (`peer + REVOKING`) identify the same remote host and keep the
/// same [`Lifetime::CrossHost`] share across [`Input::BorrowerGone`].
pub open spec fn borrow_peer(peer: u64) -> u64 {
    if peer >= REVOKING {
        (peer - REVOKING) as u64
    } else {
        peer
    }
}

/// Bit shift for the 3-bit principal-kind tag inside [`Holder::Backend`].
pub const HOLDER_TAG_SHIFT: u64 = 61;

/// Bit mask selecting the 61-bit payload inside [`Holder::Backend`].
pub const HOLDER_PAYLOAD_MASK: u64 = 0x1FFF_FFFF_FFFF_FFFFu64;

/// Disjoint 3-bit kind tags in bits `61..63` of [`Holder::Backend`] so the five local principal
/// classes are provably pairwise disjoint across classes.
pub const TAG_OWNER: u64 = 1u64 << 61;
pub const TAG_GROUP: u64 = 2u64 << 61;
pub const TAG_HOST_HOLD: u64 = 3u64 << 61;
pub const TAG_TASK: u64 = 4u64 << 61;
pub const TAG_PLACING: u64 = 5u64 << 61;

/// Ledger [`Holder`] identity for a local owner `(client, owner)` (tag `TAG_OWNER`).
pub open spec fn owner_holder(client: ClientId, owner: OwnerId) -> Holder {
    Holder::Backend(
        TAG_OWNER
            | (((client as u64) & 0x1FFF_FFFFu64) << 32u64)
            | (owner.0 & 0xFFFF_FFFFu64),
    )
}

/// Ledger [`Holder`] identity for a worker group `(client, group)` awaiting device completion
/// (tag `TAG_GROUP`, lossless 40-bit payload).
pub open spec fn group_holder(client: ClientId, group: GroupId) -> Holder {
    Holder::Backend(TAG_GROUP | ((client as u64) << 8u64) | (group.0 as u64))
}

/// Ledger [`Holder`] identity for a KV-program host-copy hold `holder` (tag `TAG_HOST_HOLD`).
pub open spec fn host_hold_holder(holder: u64) -> Holder {
    Holder::Backend(TAG_HOST_HOLD | (holder & HOLDER_PAYLOAD_MASK))
}

/// Ledger [`Holder`] identity for an in-flight copy task `(queue, request)` (tag `TAG_TASK`).
pub open spec fn task_holder(queue: QueueId, request: RequestId) -> Holder {
    Holder::Backend(
        TAG_TASK
            | (((queue.0 as u64) & 0x1FFF_FFFFu64) << 32u64)
            | ((queue.1 as u64) << 16u64)
            | (request.0 & 0xFFFFu64),
    )
}

/// Ledger [`Holder`] identity for an in-flight arena placement `placing_id` (tag `TAG_PLACING`).
pub open spec fn placing_holder(placing_id: u64) -> Holder {
    Holder::Backend(TAG_PLACING | (placing_id & HOLDER_PAYLOAD_MASK))
}

/// Ledger [`Holder`] identity for a remote host borrowing lent blocks (`raw_peer < REVOKING`).
pub open spec fn remote_holder(raw_peer: u64) -> Holder {
    Holder::Remote(raw_peer)
}

/// Cross-class disjointness of every [`Holder`] constructor: distinct principal classes always
/// produce distinct [`Holder`] values (and `group_holder` is additionally lossless-injective).
pub proof fn lemma_holder_kinds_disjoint(
    c1: ClientId,
    o1: OwnerId,
    c2: ClientId,
    g2: GroupId,
    h3: u64,
    q4: QueueId,
    r4: RequestId,
    p5: u64,
    rem6: u64,
)
    ensures
        owner_holder(c1, o1) != group_holder(c2, g2),
        owner_holder(c1, o1) != host_hold_holder(h3),
        owner_holder(c1, o1) != task_holder(q4, r4),
        owner_holder(c1, o1) != placing_holder(p5),
        owner_holder(c1, o1) != remote_holder(rem6),
        owner_holder(c1, o1) != Holder::Core,
        group_holder(c2, g2) != host_hold_holder(h3),
        group_holder(c2, g2) != task_holder(q4, r4),
        group_holder(c2, g2) != placing_holder(p5),
        group_holder(c2, g2) != remote_holder(rem6),
        group_holder(c2, g2) != Holder::Core,
        host_hold_holder(h3) != task_holder(q4, r4),
        host_hold_holder(h3) != placing_holder(p5),
        host_hold_holder(h3) != remote_holder(rem6),
        host_hold_holder(h3) != Holder::Core,
        task_holder(q4, r4) != placing_holder(p5),
        task_holder(q4, r4) != remote_holder(rem6),
        task_holder(q4, r4) != Holder::Core,
        placing_holder(p5) != remote_holder(rem6),
        placing_holder(p5) != Holder::Core,
{
    let c1_u64: u64 = c1 as u64;
    let o1_u64: u64 = o1.0;
    let c2_u64: u64 = c2 as u64;
    let g2_u64: u64 = g2.0 as u64;
    let q4_0_u64: u64 = q4.0 as u64;
    let q4_1_u64: u64 = q4.1 as u64;
    let r4_u64: u64 = r4.0;
    let v1: u64 = TAG_OWNER
        | ((c1_u64 & 0x1FFF_FFFFu64) << 32u64)
        | (o1_u64 & 0xFFFF_FFFFu64);
    let v2: u64 = TAG_GROUP | (c2_u64 << 8u64) | g2_u64;
    let v3: u64 = TAG_HOST_HOLD | (h3 & HOLDER_PAYLOAD_MASK);
    let v4: u64 = TAG_TASK
        | ((q4_0_u64 & 0x1FFF_FFFFu64) << 32u64)
        | (q4_1_u64 << 16u64)
        | (r4_u64 & 0xFFFFu64);
    let v5: u64 = TAG_PLACING | (p5 & HOLDER_PAYLOAD_MASK);
    assert(
        (v1 >> 61u64) == 1u64
        && (v2 >> 61u64) == 2u64
        && (v3 >> 61u64) == 3u64
        && (v4 >> 61u64) == 4u64
        && (v5 >> 61u64) == 5u64
    ) by (bit_vector)
        requires
            v1 == (1u64 << 61u64)
                | ((c1_u64 & 0x1FFF_FFFFu64) << 32u64)
                | (o1_u64 & 0xFFFF_FFFFu64),
            v2 == (2u64 << 61u64) | (c2_u64 << 8u64) | g2_u64,
            c2_u64 <= 0xFFFF_FFFFu64,
            g2_u64 <= 0xFFu64,
            v3 == (3u64 << 61u64) | (h3 & 0x1FFF_FFFF_FFFF_FFFFu64),
            v4 == (4u64 << 61u64)
                | ((q4_0_u64 & 0x1FFF_FFFFu64) << 32u64)
                | (q4_1_u64 << 16u64)
                | (r4_u64 & 0xFFFFu64),
            q4_1_u64 <= 0xFFFFu64,
            v5 == (5u64 << 61u64) | (p5 & 0x1FFF_FFFF_FFFF_FFFFu64);
}

/// Collision-free concrete principal identity for an exclusively lent block (`PermissionMode::Whole`,
/// `Lifetime::Completion`). Storing the full un-truncated principal key inside [`UnitState::Exclusive`]
/// and [`UnitShapeKind::Exclusive`] ensures that transferring an exclusive block between any two
/// distinct principals — even within the same class or with matching low bits — always ends the
/// previous loan and allocates a strictly fresh generation.
pub ghost enum ExclusiveKey {
    /// Core initialization pass turning an `Undefined` idle unit `Written` before publishing.
    CoreInit,
    /// Local owner `(client, owner)` holding a private or slot block.
    Owner(ClientId, OwnerId),
    /// In-flight copy task `(queue, request)` writing a dedicated private/slot target block.
    CopyTask(QueueId, RequestId),
    /// Worker group `(client, group)` awaiting device completion of `Deferred::Commit`.
    DeferredCommit(ClientId, GroupId),
}

/// Ledger [`Holder`] corresponding to exclusive key `k`.
pub open spec fn exclusive_key_holder(k: ExclusiveKey) -> Holder {
    match k {
        ExclusiveKey::CoreInit => Holder::Core,
        ExclusiveKey::Owner(c, o) => owner_holder(c, o),
        ExclusiveKey::CopyTask(q, r) => task_holder(q, r),
        ExclusiveKey::DeferredCommit(c, g) => group_holder(c, g),
    }
}

/// Distinct share-holding principal keys on a published/shared block in [`BufferPool`].
pub ghost enum ShareKey {
    /// Owner `(client, owner)` holding a shared pin (or frozen lent/committed block).
    Owner(ClientId, OwnerId),
    /// Worker group `(client, group)` holding the block in pending `Deferred` work
    /// (`Release`, `Commit`, or `Replicate`) waiting for device batch completion.
    Deferred(ClientId, GroupId),
    /// KV-program host-copy hold `holder` in `store.holds`.
    HostHold(u64),
    /// In-flight copy task `(queue, request)` in `workload.copies` reading, filling, or putting.
    CopyTask(QueueId, RequestId),
    /// In-flight arena placement `placing_id` in `paging.placing`.
    Placing(u64),
    /// Remote host `(raw_peer, client, owner)` borrowing the block in `handoffs.borrows`
    /// (both active `peer < REVOKING` and revoking `peer >= REVOKING`, normalized by [`borrow_peer`]).
    CrossHostBorrow(u64, ClientId, OwnerId),
}

/// Ledger [`Holder`] corresponding to share key `k`.
pub open spec fn share_holder(k: ShareKey) -> Holder {
    match k {
        ShareKey::Owner(c, o) => owner_holder(c, o),
        ShareKey::Deferred(c, g) => group_holder(c, g),
        ShareKey::HostHold(h) => host_hold_holder(h),
        ShareKey::CopyTask(q, r) => task_holder(q, r),
        ShareKey::Placing(id) => placing_holder(id),
        ShareKey::CrossHostBorrow(peer, _, _) => remote_holder(peer),
    }
}

/// Ledger [`Lifetime`] corresponding to share key `k`: [`Lifetime::CrossHost`] for remote borrows and
/// revocations, [`Lifetime::Completion`] for all local holders and deferred device completions.
pub open spec fn share_term(k: ShareKey) -> Lifetime {
    match k {
        ShareKey::CrossHostBorrow(_, _, _) => Lifetime::CrossHost,
        _ => Lifetime::Completion,
    }
}

/// Abstract ledger state of one physical unit resource, carrying the exact live loan generations.
pub ghost enum UnitState {
    /// Held whole by the core with nothing lent (`content = Excl(content)`, `lent = Unit`).
    Idle { content: Value },
    /// Lent whole (`PermissionMode::Whole`, `Lifetime::Completion`) to `owner` under loan generation `loan`.
    Exclusive { owner: ExclusiveKey, loan: Generation, content: Value },
    /// Published read-only (`Frac(WHOLE, Named(u))`), with one `PermissionMode::Share` loan per key in
    /// `shares` (using `share_holder(k)` and `share_term(k)`).
    Shared { shares: Map<ShareKey, Generation> },
}

/// One physical unit entry in Layer 1: its region quota and its permission state.
pub ghost struct UnitSlot {
    pub region: u8,
    pub state: UnitState,
}

/// Pure permission shape of one physical unit (without loan generations or `Idle` content value).
pub ghost enum UnitShapeKind {
    /// Held whole by the core with nothing lent.
    Idle,
    /// Lent whole (`PermissionMode::Whole`, `Lifetime::Completion`) to concrete principal `owner`.
    Exclusive(ExclusiveKey),
    /// Published read-only with one `PermissionMode::Share` loan per key in `shares`.
    Shared(Set<ShareKey>),
}

/// Region quota and pure permission shape of one physical unit.
pub ghost struct UnitShape {
    pub region: u8,
    pub shape: UnitShapeKind,
}

/// Whether `slot` matches `shape` (ignoring loan generations and `Idle` content value).
pub open spec fn matches_shape(slot: UnitSlot, shape: UnitShape) -> bool {
    &&& slot.region == shape.region
    &&& match (slot.state, shape.shape) {
        (UnitState::Idle { .. }, UnitShapeKind::Idle) => true,
        (UnitState::Exclusive { owner: k1, .. }, UnitShapeKind::Exclusive(k2)) => k1 == k2,
        (UnitState::Shared { shares: s1 }, UnitShapeKind::Shared(s2)) => s1.dom() == s2,
        _ => false,
    }
}

/// Whether every unit in `slots` matches `shapes` and their domains coincide.
pub open spec fn matches_all(
    slots: Map<ResourceId, UnitSlot>,
    shapes: Map<ResourceId, UnitShape>,
) -> bool {
    &&& slots.dom() == shapes.dom()
    &&& forall|u: ResourceId| #[trigger] slots.contains_key(u) ==> matches_shape(slots[u], shapes[u])
}

/// Whether `slot` currently holds a live loan of generation `g`.
pub open spec fn slot_has_loan(slot: UnitSlot, g: Generation) -> bool {
    match slot.state {
        UnitState::Idle { .. } => false,
        UnitState::Exclusive { loan, .. } => loan == g,
        UnitState::Shared { shares } =>
            exists|k: ShareKey| #[trigger] shares.contains_key(k) && shares[k] == g,
    }
}

/// The unit whose live loans include generation `g`.
pub open spec fn loan_owner(slots: Map<ResourceId, UnitSlot>, g: Generation) -> ResourceId {
    choose|u: ResourceId| #[trigger] slots.contains_key(u) && slot_has_loan(slots[u], g)
}

/// The share key whose share loan on a `Shared` slot has generation `g`.
pub open spec fn loan_share_key(shares: Map<ShareKey, Generation>, g: Generation) -> ShareKey {
    choose|k: ShareKey| #[trigger] shares.contains_key(k) && shares[k] == g
}

/// Holder of live loan `g` on `slot`.
pub open spec fn loan_holder(slot: UnitSlot, g: Generation) -> Holder {
    match slot.state {
        UnitState::Exclusive { owner, .. } => exclusive_key_holder(owner),
        UnitState::Shared { shares } => share_holder(loan_share_key(shares, g)),
        UnitState::Idle { .. } => Holder::Core,
    }
}

/// Lifetime of live loan `g` on `slot`.
pub open spec fn loan_term(slot: UnitSlot, g: Generation) -> Lifetime {
    match slot.state {
        UnitState::Exclusive { .. } => Lifetime::Completion,
        UnitState::Shared { shares } => share_term(loan_share_key(shares, g)),
        UnitState::Idle { .. } => Lifetime::Completion,
    }
}

/// PermissionMode mode of live loans on `slot`.
pub open spec fn loan_access(slot: UnitSlot) -> PermissionMode {
    match slot.state {
        UnitState::Exclusive { .. } => PermissionMode::Whole,
        UnitState::Shared { .. } => PermissionMode::Share,
        UnitState::Idle { .. } => PermissionMode::Whole,
    }
}

/// Permission element of live loans on unit `u` with `slot`.
pub open spec fn loan_element(u: ResourceId, slot: UnitSlot) -> Carrier<Value> {
    match slot.state {
        UnitState::Exclusive { content, .. } => Carrier::Excl(content),
        UnitState::Shared { .. } => Carrier::Frac(1, Value::Named(u)),
        UnitState::Idle { .. } => Carrier::Unit,
    }
}

/// Authoritative ledger record of physical unit `u` with `slot`.
pub open spec fn slot_record(u: ResourceId, slot: UnitSlot) -> ResourceEntry {
    let (content, lent) = match slot.state {
        UnitState::Idle { content } => (Carrier::Excl(content), Carrier::Unit),
        UnitState::Exclusive { content, .. } => (Carrier::Excl(content), Carrier::Excl(content)),
        UnitState::Shared { shares } => (
            Carrier::Frac(WHOLE, Value::Named(u)),
            if shares.dom().len() == 0 {
                Carrier::Unit
            } else {
                Carrier::Frac(shares.dom().len() as u64, Value::Named(u))
            },
        ),
    };
    ResourceEntry {
        kind: ResourceKind::Page,
        quota: slot.region as QuotaId,
        amount: 1,
        content,
        lent,
        assignment: None,
        deciding: None,
        depth: 0,
        faulty: false,
    }
}

/// Units drawn from region quota `q`.
pub open spec fn slots_at(slots: Map<ResourceId, UnitSlot>, q: QuotaId) -> Set<ResourceId> {
    slots.dom().filter(|u: ResourceId| (slots[u].region as QuotaId) == q)
}

/// Whether an `Idle` or `Exclusive` content value belongs to unit `u`.
pub open spec fn slot_content_ok(u: ResourceId, content: Value) -> bool {
    content == Value::Undefined || content == Value::Written || content == Value::Named(u)
}

/// Content value of an `Idle` or `Exclusive` slot.
pub open spec fn slot_content(st: UnitState) -> Value {
    match st {
        UnitState::Idle { content } => content,
        UnitState::Exclusive { content, .. } => content,
        UnitState::Shared { .. } => Value::Undefined,
    }
}

/// Layer-1 invariant on `(slots, next)`: bounded unit count, all live generations `< next`,
/// valid per-unit content, and pairwise-distinct generations within each shared slot and across
/// distinct units.
pub open spec fn slots_inv(slots: Map<ResourceId, UnitSlot>, next: Generation) -> bool {
    &&& slots.dom().len() <= u64::MAX
    &&& forall|u: ResourceId| #[trigger] slots.contains_key(u) ==> match slots[u].state {
        UnitState::Idle { content } => slot_content_ok(u, content),
        UnitState::Exclusive { loan, content, .. } => loan < next && slot_content_ok(u, content),
        UnitState::Shared { shares } => {
            &&& shares.dom().len() <= WHOLE
            &&& forall|k: ShareKey| #[trigger] shares.contains_key(k) ==> shares[k] < next
            &&& forall|k1: ShareKey, k2: ShareKey|
                #[trigger] shares.contains_key(k1) && #[trigger] shares.contains_key(k2)
                && k1 != k2
                    ==> shares[k1] != shares[k2]
        }
    }
    &&& forall|u1: ResourceId, u2: ResourceId, g: Generation|
        #[trigger] slots.contains_key(u1) && #[trigger] slots.contains_key(u2)
        && u1 != u2
        && #[trigger] slot_has_loan(slots[u1], g)
            ==> !slot_has_loan(slots[u2], g)
}

/// Ledger [`View`] induced by `(slots, next)`.
pub open spec fn abstraction_of(slots: Map<ResourceId, UnitSlot>, next: Generation) -> View {
    let loans_dom = Set::<Generation>::range(0, next).filter(
        |g: Generation| exists|u: ResourceId| #[trigger] slots.contains_key(u) && slot_has_loan(slots[u], g),
    );
    let frags_dom = loans_dom.map_by(
        |g: Generation| (g, loan_owner(slots, g)),
        |k: (Generation, ResourceId)| k.0,
    );
    View {
        resources: Map::new(slots.dom(), |u: ResourceId| slot_record(u, slots[u])),
        fragments: Map::new(
            frags_dom,
            |k: (Generation, ResourceId)| {
                let sl = slots[k.1];
                Permission {
                    resource: k.1,
                    access: loan_access(sl),
                    element: loan_element(k.1, sl),
                    term: loan_term(sl, k.0),
                    holder: loan_holder(sl, k.0),
                    generation: k.0,
                }
            },
        ),
        loans: Map::new(
            loans_dom,
            |g: Generation| {
                let u = loan_owner(slots, g);
                LeaseView {
                    holder: loan_holder(slots[u], g),
                    term: loan_term(slots[u], g),
                    resources: seq![u],
                    mount: None,
                }
            },
        ),
        quotas: Map::new(
            all_region_quotas(),
            |q: QuotaId| Quota {
                limit: u64::MAX,
                drawn: slots_at(slots, q).len() as u64,
            },
        ),
        covered: Map::empty(),
        next,
    }
}

/// Uniqueness of [`loan_owner`].
proof fn lemma_loan_owner(
    slots: Map<ResourceId, UnitSlot>,
    next: Generation,
    u: ResourceId,
    g: Generation,
)
    requires
        slots_inv(slots, next),
        slots.contains_key(u),
        slot_has_loan(slots[u], g),
    ensures
        loan_owner(slots, g) == u,
        g < next,
{
    match slots[u].state {
        UnitState::Idle { .. } => {}
        UnitState::Exclusive { .. } => {}
        UnitState::Shared { shares } => {
            let k = choose|k: ShareKey| #[trigger] shares.contains_key(k) && shares[k] == g;
            assert(shares[k] < next);
        }
    }
    let owner = loan_owner(slots, g);
    assert(slots.contains_key(owner) && slot_has_loan(slots[owner], g));
    if owner != u {
        assert(!slot_has_loan(slots[owner], g));
    }
}

/// Uniqueness of [`loan_share_key`].
proof fn lemma_loan_share_key(
    slots: Map<ResourceId, UnitSlot>,
    next: Generation,
    u: ResourceId,
    k: ShareKey,
)
    requires
        slots_inv(slots, next),
        slots.contains_key(u),
        slots[u].state is Shared,
        slots[u].state->shares.contains_key(k),
    ensures
        ({
            let shares = slots[u].state->shares;
            let g = shares[k];
            &&& slot_has_loan(slots[u], g)
            &&& loan_share_key(shares, g) == k
            &&& loan_holder(slots[u], g) == share_holder(k)
            &&& loan_term(slots[u], g) == share_term(k)
            &&& loan_owner(slots, g) == u
            &&& g < next
        }),
{
    let shares = slots[u].state->shares;
    let g = shares[k];
    assert(slot_has_loan(slots[u], g));
    let k2 = loan_share_key(shares, g);
    assert(shares.contains_key(k2) && shares[k2] == g);
    if k2 != k {
        assert(shares[k2] != shares[k]);
    }
    lemma_loan_owner(slots, next, u, g);
}

/// Characterizes all maps of [`abstraction_of`] under [`slots_inv`].
proof fn lemma_abstraction_of_facts(slots: Map<ResourceId, UnitSlot>, next: Generation)
    requires
        slots_inv(slots, next),
    ensures
        ({
            let m = abstraction_of(slots, next);
            &&& m.resources.dom() == slots.dom()
            &&& forall|u: ResourceId| #[trigger] slots.contains_key(u) ==>
                m.resources[u] == slot_record(u, slots[u])
            &&& forall|g: Generation| #[trigger] m.loans.contains_key(g) <==>
                exists|u: ResourceId| #[trigger] slots.contains_key(u) && slot_has_loan(slots[u], g)
            &&& forall|k: (Generation, ResourceId)| #[trigger] m.fragments.contains_key(k) <==> (
                slots.contains_key(k.1) && slot_has_loan(slots[k.1], k.0))
            &&& forall|u: ResourceId, g: Generation|
                #[trigger] slots.contains_key(u) && #[trigger] slot_has_loan(slots[u], g) ==> {
                    &&& m.loans.contains_key(g)
                    &&& m.fragments.contains_key((g, u))
                    &&& m.loans[g] == LeaseView {
                        holder: loan_holder(slots[u], g),
                        term: loan_term(slots[u], g),
                        resources: seq![u],
                        mount: None,
                    }
                    &&& m.fragments[(g, u)] == Permission {
                        resource: u,
                        access: loan_access(slots[u]),
                        element: loan_element(u, slots[u]),
                        term: loan_term(slots[u], g),
                        holder: loan_holder(slots[u], g),
                        generation: g,
                    }
                }
            &&& forall|q: QuotaId| #[trigger] m.quotas.contains_key(q) <==> q < REGION_QUOTA_BOUND
            &&& forall|q: QuotaId| q < REGION_QUOTA_BOUND ==>
                #[trigger] m.quotas[q] == Quota {
                    limit: u64::MAX,
                    drawn: slots_at(slots, q).len() as u64,
                }
            &&& m.covered == Map::<(ResourceId, u64), u64>::empty()
            &&& m.next == next
        }),
{
    broadcast use vstd::set_lib::range_set_properties;
    broadcast use Set::lemma_map_by_contains;

    let m = abstraction_of(slots, next);
    let loans_dom = Set::<Generation>::range(0, next).filter(
        |g: Generation| exists|u: ResourceId| #[trigger] slots.contains_key(u) && slot_has_loan(slots[u], g),
    );
    assert forall|g: Generation| #[trigger] m.loans.contains_key(g) <==>
        exists|u: ResourceId| #[trigger] slots.contains_key(u) && slot_has_loan(slots[u], g)
    by {
        if exists|u: ResourceId| #[trigger] slots.contains_key(u) && slot_has_loan(slots[u], g) {
            let u = choose|u: ResourceId| #[trigger] slots.contains_key(u) && slot_has_loan(slots[u], g);
            lemma_loan_owner(slots, next, u, g);
            assert(Set::<Generation>::range(0, next).contains(g));
            assert(loans_dom.contains(g));
        }
    }
    assert forall|k: (Generation, ResourceId)| #[trigger] m.fragments.contains_key(k) <==> (
        slots.contains_key(k.1) && slot_has_loan(slots[k.1], k.0))
    by {
        if m.fragments.contains_key(k) {
            assert(loans_dom.contains(k.0));
            let u = loan_owner(slots, k.0);
            assert(k == (k.0, u));
            assert(slots.contains_key(u) && slot_has_loan(slots[u], k.0));
        }
        if slots.contains_key(k.1) && slot_has_loan(slots[k.1], k.0) {
            lemma_loan_owner(slots, next, k.1, k.0);
            assert(loans_dom.contains(k.0));
            assert(loan_owner(slots, k.0) == k.1);
        }
    }
    assert forall|u: ResourceId, g: Generation|
        #[trigger] slots.contains_key(u) && #[trigger] slot_has_loan(slots[u], g)
    implies {
        &&& m.loans.contains_key(g)
        &&& m.fragments.contains_key((g, u))
        &&& m.loans[g] == LeaseView {
            holder: loan_holder(slots[u], g),
            term: loan_term(slots[u], g),
            resources: seq![u],
            mount: None,
        }
        &&& m.fragments[(g, u)] == Permission {
            resource: u,
            access: loan_access(slots[u]),
            element: loan_element(u, slots[u]),
            term: loan_term(slots[u], g),
            holder: loan_holder(slots[u], g),
            generation: g,
        }
    } by {
        lemma_loan_owner(slots, next, u, g);
    }
}

/// Combining `dom.len()` unit draws gives `drawn_element(dom.len() as u64)`.
proof fn lemma_unit_draws(dom: Set<ResourceId>)
    requires
        dom.len() <= u64::MAX,
    ensures
        big_op(Map::new(dom, |_u: ResourceId| Carrier::<()>::Frac(1, ())))
            == drawn_element(dom.len() as u64),
    decreases dom.len(),
{
    let parts = Map::new(dom, |_u: ResourceId| Carrier::<()>::Frac(1, ()));
    if dom.is_empty() {
        assert(parts =~= Map::<ResourceId, Carrier<()>>::empty());
        lemma_combine_empty::<ResourceId, Carrier<()>>();
    } else {
        let u0 = dom.choose();
        let rest = dom.remove(u0);
        lemma_unit_draws(rest);
        let rest_parts = Map::new(rest, |_u: ResourceId| Carrier::<()>::Frac(1, ()));
        assert(parts =~= rest_parts.insert(u0, Carrier::<()>::Frac(1, ())));
        lemma_combine_insert(rest_parts, u0, Carrier::<()>::Frac(1, ()));
    }
}

/// Combining `dom.len()` unit shares of `Named(u)` gives `Frac(dom.len(), Named(u))` (or `Unit`).
proof fn lemma_unit_shares(dom: Set<(Generation, ResourceId)>, u: ResourceId)
    requires
        dom.len() <= WHOLE,
    ensures
        big_op(Map::new(dom, |_k: (Generation, ResourceId)| Carrier::Frac(1, Value::Named(u))))
            == if dom.len() == 0 {
                Carrier::Unit
            } else {
                Carrier::Frac(dom.len() as u64, Value::Named(u))
            },
    decreases dom.len(),
{
    let parts = Map::new(dom, |_k: (Generation, ResourceId)| Carrier::Frac(1, Value::Named(u)));
    if dom.is_empty() {
        assert(parts =~= Map::<(Generation, ResourceId), Carrier<Value>>::empty());
        lemma_combine_empty::<(Generation, ResourceId), Carrier<Value>>();
    } else {
        let k0 = dom.choose();
        let rest = dom.remove(k0);
        lemma_unit_shares(rest, u);
        let rest_parts = Map::new(rest, |_k: (Generation, ResourceId)| Carrier::Frac(1, Value::Named(u)));
        assert(parts =~= rest_parts.insert(k0, Carrier::Frac(1, Value::Named(u))));
        lemma_combine_insert(rest_parts, k0, Carrier::Frac(1, Value::Named(u)));
    }
}

/// Bijection cardinality: an injective `shares: Map<ShareKey, Generation>` has the same
/// cardinality as its fragment-key image `{(shares[k], u)}`.
proof fn lemma_share_frag_dom_len(shares: Map<ShareKey, Generation>, u: ResourceId)
    requires
        forall|k1: ShareKey, k2: ShareKey|
            #[trigger] shares.contains_key(k1) && #[trigger] shares.contains_key(k2) && k1 != k2
                ==> shares[k1] != shares[k2],
    ensures
        ({
            let fdom = shares.dom().map(|sk: ShareKey| (shares[sk], u));
            &&& fdom.len() == shares.dom().len()
            &&& forall|k: (Generation, ResourceId)| #[trigger] fdom.contains(k) <==> (
                k.1 == u && exists|sk: ShareKey| #[trigger] shares.contains_key(sk) && shares[sk] == k.0)
        }),
    decreases shares.dom().len(),
{
    let fdom = shares.dom().map(|sk: ShareKey| (shares[sk], u));
    assert forall|k: (Generation, ResourceId)| #[trigger] fdom.contains(k) <==> (
        k.1 == u && exists|sk: ShareKey| #[trigger] shares.contains_key(sk) && shares[sk] == k.0)
    by {
        if fdom.contains(k) {
            let sk = choose|sk: ShareKey| shares.dom().contains(sk) && k == (shares[sk], u);
            assert(shares.contains_key(sk) && shares[sk] == k.0);
        }
        if k.1 == u && exists|sk: ShareKey| #[trigger] shares.contains_key(sk) && shares[sk] == k.0 {
            let sk = choose|sk: ShareKey| #[trigger] shares.contains_key(sk) && shares[sk] == k.0;
            assert(shares.dom().contains(sk));
            assert((shares[sk], u) == k);
        }
    }
    if shares.dom().is_empty() {
        assert(fdom =~= Set::<(Generation, ResourceId)>::empty());
    } else {
        let sk0 = shares.dom().choose();
        let rest = shares.remove(sk0);
        assert forall|k1: ShareKey, k2: ShareKey|
            #[trigger] rest.contains_key(k1) && #[trigger] rest.contains_key(k2) && k1 != k2
        implies rest[k1] != rest[k2] by {
            assert(shares.contains_key(k1) && shares.contains_key(k2));
        }
        lemma_share_frag_dom_len(rest, u);
        let rdom = rest.dom().map(|sk: ShareKey| (rest[sk], u));
        let k0 = (shares[sk0], u);
        assert(!rdom.contains(k0)) by {
            if rdom.contains(k0) {
                let sk1 = choose|sk1: ShareKey| #[trigger] rest.contains_key(sk1) && rest[sk1] == k0.0;
                assert(sk1 != sk0);
                assert(shares[sk1] == shares[sk0]);
            }
        }
        assert(fdom =~= rdom.insert(k0)) by {
            assert forall|k: (Generation, ResourceId)| fdom.contains(k) <==> rdom.insert(k0).contains(k) by {
                if fdom.contains(k) {
                    let sk = choose|sk: ShareKey| #[trigger] shares.contains_key(sk) && shares[sk] == k.0;
                    if sk != sk0 {
                        assert(rest.contains_key(sk) && rest[sk] == k.0);
                        assert(rdom.contains(k));
                    } else {
                        assert(k == k0);
                    }
                }
                if rdom.contains(k) {
                    let sk = choose|sk: ShareKey| #[trigger] rest.contains_key(sk) && rest[sk] == k.0;
                    assert(shares.contains_key(sk) && shares[sk] == k.0);
                }
            }
        }
    }
}

/// **Layer-1 invariant bridge**: [`slots_inv`] implies `ledger::model::inv`.
pub proof fn lemma_slots_abstraction_inv(slots: Map<ResourceId, UnitSlot>, next: Generation)
    requires
        slots_inv(slots, next),
    ensures
        model::inv(abstraction_of(slots, next)),
{
    let m = abstraction_of(slots, next);
    lemma_abstraction_of_facts(slots, next);
    assert forall|u: ResourceId| #[trigger] m.resources.contains_key(u) implies record_valid(m, u) by {
        let sl = slots[u];
        let parts = content_parts(m.fragments, u);
        assert((sl.region as QuotaId) < REGION_QUOTA_BOUND);
        assert(m.quotas.contains_key(sl.region as QuotaId));
        match sl.state {
            UnitState::Idle { .. } => {
                assert(parts =~= Map::<(Generation, ResourceId), Carrier<Value>>::empty());
                lemma_combine_empty::<(Generation, ResourceId), Carrier<Value>>();
            }
            UnitState::Exclusive { loan, content, .. } => {
                assert(slot_has_loan(sl, loan));
                let k = (loan, u);
                assert(parts =~= Map::<(Generation, ResourceId), Carrier<Value>>::empty()
                    .insert(k, Carrier::Excl(content))) by {
                    assert forall|k2: (Generation, ResourceId)|
                        parts.contains_key(k2) <==> k2 == k
                    by {
                        if parts.contains_key(k2) {
                            assert(m.fragments.contains_key(k2));
                            assert(slot_has_loan(sl, k2.0));
                        }
                    }
                }
                lemma_combine_empty::<(Generation, ResourceId), Carrier<Value>>();
                lemma_combine_insert(
                    Map::<(Generation, ResourceId), Carrier<Value>>::empty(),
                    k,
                    Carrier::Excl(content),
                );
            }
            UnitState::Shared { shares } => {
                lemma_share_frag_dom_len(shares, u);
                let fdom = shares.dom().map(|sk: ShareKey| (shares[sk], u));
                assert(parts =~= Map::new(fdom, |_k: (Generation, ResourceId)| Carrier::Frac(1, Value::Named(u)))) by {
                    assert forall|k2: (Generation, ResourceId)|
                        parts.contains_key(k2) <==> fdom.contains(k2)
                    by {
                        if parts.contains_key(k2) {
                            assert(m.fragments.contains_key(k2));
                            assert(slot_has_loan(sl, k2.0));
                        }
                        if fdom.contains(k2) {
                            let sk = choose|sk: ShareKey| #[trigger] shares.contains_key(sk) && shares[sk] == k2.0;
                            assert(slot_has_loan(sl, k2.0));
                            assert(m.fragments.contains_key(k2));
                        }
                    }
                    assert forall|k2: (Generation, ResourceId)| #[trigger] parts.contains_key(k2)
                        implies parts[k2] == Carrier::Frac(1, Value::Named(u))
                    by {}
                }
                lemma_unit_shares(fdom, u);
            }
        }
        assert forall|g: Generation| #[trigger]
            m.fragments.contains_key((g, u)) && m.fragments[(g, u)].access == PermissionMode::Assign
        implies m.resources[u].deciding == Some(g) by {}
    }
    assert forall|k: (Generation, ResourceId)| #[trigger] m.fragments.contains_key(k)
        implies fragment_valid(m, k)
    by {
        assert(slots.contains_key(k.1) && slot_has_loan(slots[k.1], k.0));
        assert(m.loans[k.0].resources == seq![k.1]);
        assert(m.loans[k.0].resources[0] == k.1);
    }
    assert forall|g: Generation| #[trigger] m.loans.contains_key(g) implies loan_valid(m, g) by {
        let u = choose|u: ResourceId| #[trigger] slots.contains_key(u) && slot_has_loan(slots[u], g);
        lemma_loan_owner(slots, next, u, g);
        assert(m.loans[g].resources == seq![u]);
        assert(m.fragments.contains_key((g, u)));
        assert forall|i: int| 0 <= i < m.loans[g].resources.len() implies m.fragments.contains_key(
            (g, #[trigger] m.loans[g].resources[i]),
        ) by {
            assert(i == 0);
        }
    }
    assert forall|q: QuotaId| #[trigger] m.quotas.contains_key(q) implies quota_valid(m, q) by {
        let at_q = slots_at(slots, q);
        vstd::set_lib::lemma_len_subset(at_q, slots.dom());
        assert(at_q.len() <= u64::MAX);
        assert(draws(m.resources, q) =~= Map::new(at_q, |_u: ResourceId| Carrier::<()>::Frac(1, ())));
        lemma_unit_draws(at_q);
    }
}

// ---------------------------------------------------------------------------
// Layer 1: Nine atomic ledger step lemmas
// ---------------------------------------------------------------------------

/// Helper: updating `slots[u]` without changing `region` preserves `slots_at` for every quota.
proof fn lemma_slots_at_same_region(
    slots: Map<ResourceId, UnitSlot>,
    u: ResourceId,
    new_slot: UnitSlot,
)
    requires
        slots.contains_key(u),
        new_slot.region == slots[u].region,
    ensures
        forall|q: QuotaId| #[trigger] slots_at(slots.insert(u, new_slot), q) =~= slots_at(slots, q),
{
    let post_slots = slots.insert(u, new_slot);
    assert(post_slots.dom() =~= slots.dom());
    assert forall|q: QuotaId| #[trigger] slots_at(post_slots, q) =~= slots_at(slots, q) by {
        assert forall|x: ResourceId|
            slots_at(post_slots, q).contains(x) <==> slots_at(slots, q).contains(x)
        by {
            if slots.contains_key(x) {
                assert(post_slots[x].region == slots[x].region);
            }
        }
    }
}

/// Atomic step 1: `Draw(region, u, Page, 1)` inserts fresh `Idle { Undefined }` unit `u`.
proof fn lemma_slots_draw(
    slots: Map<ResourceId, UnitSlot>,
    next: Generation,
    u: ResourceId,
    region: u8,
)
    requires
        slots_inv(slots, next),
        !slots.contains_key(u),
        slots.dom().len() < u64::MAX,
    ensures
        ({
            let post_slots = slots.insert(u, UnitSlot {
                region,
                state: UnitState::Idle { content: Value::Undefined },
            });
            &&& slots_inv(post_slots, next)
            &&& model::next(abstraction_of(slots, next), abstraction_of(post_slots, next))
        }),
{
    let post_slots = slots.insert(u, UnitSlot {
        region,
        state: UnitState::Idle { content: Value::Undefined },
    });
    assert(post_slots.dom() =~= slots.dom().insert(u));
    assert(slots_inv(post_slots, next)) by {
        assert forall|u1: ResourceId, u2: ResourceId, g: Generation|
            #[trigger] post_slots.contains_key(u1) && #[trigger] post_slots.contains_key(u2)
            && u1 != u2 && #[trigger] slot_has_loan(post_slots[u1], g)
        implies !slot_has_loan(post_slots[u2], g) by {
            assert(u1 != u);
            if u2 != u {
                assert(slots.contains_key(u1) && slots.contains_key(u2));
            }
        }
    }
    let pre = abstraction_of(slots, next);
    let post = abstraction_of(post_slots, next);
    lemma_abstraction_of_facts(slots, next);
    lemma_abstraction_of_facts(post_slots, next);
    let q = region as QuotaId;
    assert(q < REGION_QUOTA_BOUND);
    vstd::set_lib::lemma_len_subset(slots_at(slots, q), slots.dom());
    assert(can_draw(pre, q, u, 1));
    let after = draw(pre, q, u, ResourceKind::Page, 1);
    lemma_next_draw(pre, q, u, ResourceKind::Page, 1);
    assert(after.resources =~= post.resources);
    assert(after.fragments =~= post.fragments) by {
        assert forall|k: (Generation, ResourceId)|
            after.fragments.contains_key(k) <==> #[trigger] post.fragments.contains_key(k)
        by {
            if k.1 == u {
                assert(!slot_has_loan(post_slots[u], k.0));
            }
        }
    }
    assert(after.loans =~= post.loans) by {
        assert forall|g: Generation|
            after.loans.contains_key(g) <==> #[trigger] post.loans.contains_key(g)
        by {
            if post.loans.contains_key(g) {
                let u0 = choose|u0: ResourceId| #[trigger] post_slots.contains_key(u0) && slot_has_loan(post_slots[u0], g);
                assert(u0 != u);
                assert(slots.contains_key(u0) && slot_has_loan(slots[u0], g));
            }
            if after.loans.contains_key(g) {
                let u0 = choose|u0: ResourceId| #[trigger] slots.contains_key(u0) && slot_has_loan(slots[u0], g);
                assert(post_slots.contains_key(u0) && slot_has_loan(post_slots[u0], g));
            }
        }
        assert forall|g: Generation| #[trigger] after.loans.contains_key(g)
            implies after.loans[g] == post.loans[g]
        by {
            let u0 = choose|u0: ResourceId| #[trigger] slots.contains_key(u0) && slot_has_loan(slots[u0], g);
            assert(u0 != u && post_slots[u0] == slots[u0]);
        }
    }
    assert(after.quotas =~= post.quotas) by {
        assert forall|q2: QuotaId| q2 < REGION_QUOTA_BOUND implies
            #[trigger] after.quotas[q2] == post.quotas[q2]
        by {
            if q2 == q {
                assert(!slots_at(slots, q).contains(u));
                assert(slots_at(post_slots, q) =~= slots_at(slots, q).insert(u));
            } else {
                assert(slots_at(post_slots, q2) =~= slots_at(slots, q2));
            }
        }
    }
    assert(after =~= post);
}

/// Atomic step 2: `Free(u)` removes an `Idle` unit `u`.
proof fn lemma_slots_free(
    slots: Map<ResourceId, UnitSlot>,
    next: Generation,
    u: ResourceId,
)
    requires
        slots_inv(slots, next),
        slots.contains_key(u),
        slots[u].state is Idle,
    ensures
        ({
            let post_slots = slots.remove(u);
            &&& slots_inv(post_slots, next)
            &&& model::next(abstraction_of(slots, next), abstraction_of(post_slots, next))
        }),
{
    let post_slots = slots.remove(u);
    assert(post_slots.dom() =~= slots.dom().remove(u));
    assert(slots_inv(post_slots, next)) by {
        assert forall|u1: ResourceId, u2: ResourceId, g: Generation|
            #[trigger] post_slots.contains_key(u1) && #[trigger] post_slots.contains_key(u2)
            && u1 != u2 && #[trigger] slot_has_loan(post_slots[u1], g)
        implies !slot_has_loan(post_slots[u2], g) by {
            assert(slots.contains_key(u1) && slots.contains_key(u2));
        }
    }
    let pre = abstraction_of(slots, next);
    let post = abstraction_of(post_slots, next);
    lemma_abstraction_of_facts(slots, next);
    lemma_abstraction_of_facts(post_slots, next);
    let q = slots[u].region as QuotaId;
    assert(q < REGION_QUOTA_BOUND);
    assert(can_free(pre, u));
    let after = free(pre, u);
    lemma_next_free(pre, u);
    assert(after.resources =~= post.resources);
    assert(after.fragments =~= post.fragments) by {
        assert forall|k: (Generation, ResourceId)|
            after.fragments.contains_key(k) <==> #[trigger] post.fragments.contains_key(k)
        by {
            if k.1 == u {
                assert(!slot_has_loan(slots[u], k.0));
            }
        }
    }
    assert(after.loans =~= post.loans) by {
        assert forall|g: Generation|
            after.loans.contains_key(g) <==> #[trigger] post.loans.contains_key(g)
        by {
            if after.loans.contains_key(g) {
                let u0 = choose|u0: ResourceId| #[trigger] slots.contains_key(u0) && slot_has_loan(slots[u0], g);
                assert(u0 != u);
                assert(post_slots.contains_key(u0) && slot_has_loan(post_slots[u0], g));
            }
            if post.loans.contains_key(g) {
                let u0 = choose|u0: ResourceId| #[trigger] post_slots.contains_key(u0) && slot_has_loan(post_slots[u0], g);
                assert(slots.contains_key(u0) && slot_has_loan(slots[u0], g));
            }
        }
        assert forall|g: Generation| #[trigger] after.loans.contains_key(g)
            implies after.loans[g] == post.loans[g]
        by {
            let u0 = choose|u0: ResourceId| #[trigger] post_slots.contains_key(u0) && slot_has_loan(post_slots[u0], g);
            assert(slots.contains_key(u0) && slots[u0] == post_slots[u0]);
        }
    }
    assert(after.quotas =~= post.quotas) by {
        assert forall|q2: QuotaId| q2 < REGION_QUOTA_BOUND implies
            #[trigger] after.quotas[q2] == post.quotas[q2]
        by {
            if q2 == q {
                vstd::set_lib::lemma_len_subset(slots_at(slots, q), slots.dom());
                assert(slots_at(slots, q).contains(u));
                assert(slots_at(post_slots, q) =~= slots_at(slots, q).remove(u));
            } else {
                assert(slots_at(post_slots, q2) =~= slots_at(slots, q2));
            }
        }
    }
    assert(after =~= post);
}

/// Atomic step 3: `Lend(exclusive_key_holder(owner), Lifetime::Completion, 1, [(u, Whole)])`
/// transitions `Idle { content }` -> `Exclusive { owner, loan: next, content }`.
proof fn lemma_slots_lend_whole(
    slots: Map<ResourceId, UnitSlot>,
    next: Generation,
    u: ResourceId,
    owner: ExclusiveKey,
)
    requires
        slots_inv(slots, next),
        slots.contains_key(u),
        slots[u].state is Idle,
        next < u64::MAX,
    ensures
        ({
            let content = slot_content(slots[u].state);
            let post_slots = slots.insert(u, UnitSlot {
                region: slots[u].region,
                state: UnitState::Exclusive { owner, loan: next, content },
            });
            let post_next = (next + 1) as Generation;
            &&& slots_inv(post_slots, post_next)
            &&& model::next(abstraction_of(slots, next), abstraction_of(post_slots, post_next))
        }),
{
    let content = slot_content(slots[u].state);
    let holder = exclusive_key_holder(owner);
    let new_slot = UnitSlot {
        region: slots[u].region,
        state: UnitState::Exclusive { owner, loan: next, content },
    };
    let post_slots = slots.insert(u, new_slot);
    let post_next = (next + 1) as Generation;
    assert(post_slots.dom() =~= slots.dom());
    assert(slots_inv(post_slots, post_next)) by {
        assert forall|u1: ResourceId, u2: ResourceId, g: Generation|
            #[trigger] post_slots.contains_key(u1) && #[trigger] post_slots.contains_key(u2)
            && u1 != u2 && #[trigger] slot_has_loan(post_slots[u1], g)
        implies !slot_has_loan(post_slots[u2], g) by {
            if u1 == u {
                assert(g == next);
                if slot_has_loan(post_slots[u2], next) {
                    lemma_loan_owner(slots, next, u2, next);
                }
            } else if u2 == u {
                lemma_loan_owner(slots, next, u1, g);
                assert(g < next);
            } else {
                assert(slots.contains_key(u1) && slots.contains_key(u2));
            }
        }
    }
    let pre = abstraction_of(slots, next);
    let post = abstraction_of(post_slots, post_next);
    lemma_abstraction_of_facts(slots, next);
    lemma_abstraction_of_facts(post_slots, post_next);
    let items = seq![(u, PermissionMode::Whole)];
    assert(items.drop_last() =~= Seq::<(ResourceId, PermissionMode)>::empty());
    assert(items.last() == (u, PermissionMode::Whole));
    assert(item_resources(items) =~= seq![u]);
    assert(mount_items(pre, items.drop_last()) == 0);
    assert(mount_items(pre, items) == 0);
    assert(can_lend(pre, 1, items));
    let m0 = open(pre, holder, Lifetime::Completion);
    assert(lend_items(m0, next, 1, items.drop_last()) == m0);
    let after = lend(pre, holder, Lifetime::Completion, 1, items);
    lemma_next_lend(pre, holder, Lifetime::Completion, 1, items);
    assert(after == lend_one(m0, next, 1, u, PermissionMode::Whole));
    assert(after.resources =~= post.resources);
    assert(after.fragments =~= post.fragments) by {
        assert forall|k: (Generation, ResourceId)|
            after.fragments.contains_key(k) <==> #[trigger] post.fragments.contains_key(k)
        by {
            if k.1 == u {
                assert(!slot_has_loan(slots[u], k.0));
                assert(slot_has_loan(post_slots[u], k.0) <==> k.0 == next);
            } else if k == (next, u) {
                assert(false);
            }
        }
    }
    assert(after.loans =~= post.loans) by {
        assert forall|g: Generation|
            after.loans.contains_key(g) <==> #[trigger] post.loans.contains_key(g)
        by {
            if g == next {
                assert(post_slots.contains_key(u) && slot_has_loan(post_slots[u], next));
            } else {
                if after.loans.contains_key(g) {
                    let u0 = choose|u0: ResourceId| #[trigger] slots.contains_key(u0) && slot_has_loan(slots[u0], g);
                    assert(u0 != u);
                    assert(post_slots.contains_key(u0) && slot_has_loan(post_slots[u0], g));
                }
                if post.loans.contains_key(g) {
                    let u0 = choose|u0: ResourceId| #[trigger] post_slots.contains_key(u0) && slot_has_loan(post_slots[u0], g);
                    assert(u0 != u);
                    assert(slots.contains_key(u0) && slot_has_loan(slots[u0], g));
                }
            }
        }
        assert forall|g: Generation| #[trigger] after.loans.contains_key(g)
            implies after.loans[g] == post.loans[g]
        by {
            if g == next {
                assert(post_slots.contains_key(u) && slot_has_loan(post_slots[u], next));
                lemma_loan_owner(post_slots, post_next, u, next);
            } else {
                let u0 = choose|u0: ResourceId| #[trigger] slots.contains_key(u0) && slot_has_loan(slots[u0], g);
                assert(u0 != u && post_slots[u0] == slots[u0]);
            }
        }
    }
    lemma_slots_at_same_region(slots, u, new_slot);
    assert(after.quotas =~= post.quotas);
    assert(after =~= post);
}

/// Atomic step 4: ends an `Exclusive` loan via `Return` (`!fault`, leaving `Value::Written`)
/// or `End { status: None }` (`fault`, leaving `Value::Undefined`).
proof fn lemma_slots_end_exclusive(
    slots: Map<ResourceId, UnitSlot>,
    next: Generation,
    u: ResourceId,
    fault: bool,
)
    requires
        slots_inv(slots, next),
        slots.contains_key(u),
        slots[u].state is Exclusive,
    ensures
        ({
            let g = slots[u].state->loan;
            let post_content = if fault { Value::Undefined } else { Value::Written };
            let post_slots = slots.insert(u, UnitSlot {
                region: slots[u].region,
                state: UnitState::Idle { content: post_content },
            });
            let st = if fault {
                Step::End { generation: g, status: None }
            } else {
                Step::Return { generation: g }
            };
            &&& slots_inv(post_slots, next)
            &&& model::accepted(abstraction_of(slots, next), st)
            &&& model::step(abstraction_of(slots, next), abstraction_of(post_slots, next), st)
            &&& model::next(abstraction_of(slots, next), abstraction_of(post_slots, next))
        }),
{
    let g = slots[u].state->loan;
    let post_content = if fault { Value::Undefined } else { Value::Written };
    let new_slot = UnitSlot {
        region: slots[u].region,
        state: UnitState::Idle { content: post_content },
    };
    let post_slots = slots.insert(u, new_slot);
    assert(post_slots.dom() =~= slots.dom());
    assert(slots_inv(post_slots, next)) by {
        assert forall|u1: ResourceId, u2: ResourceId, g2: Generation|
            #[trigger] post_slots.contains_key(u1) && #[trigger] post_slots.contains_key(u2)
            && u1 != u2 && #[trigger] slot_has_loan(post_slots[u1], g2)
        implies !slot_has_loan(post_slots[u2], g2) by {
            assert(u1 != u);
            if u2 != u {
                assert(slots.contains_key(u1) && slots.contains_key(u2));
            }
        }
    }
    let pre = abstraction_of(slots, next);
    let post = abstraction_of(post_slots, next);
    lemma_abstraction_of_facts(slots, next);
    lemma_abstraction_of_facts(post_slots, next);
    assert(slot_has_loan(slots[u], g));
    assert(pre.loans.contains_key(g));
    assert(pre.loans[g].term == Lifetime::Completion);
    assert(pre.loans[g].resources == seq![u]);
    assert(pre.loans[g].resources.drop_last() =~= Seq::<ResourceId>::empty());
    let e1 = end_one(pre, g, fault, Map::empty());
    assert(e1.loans[g].resources =~= Seq::<ResourceId>::empty());
    assert(end_all(e1, g, fault, Map::empty()) == e1);
    let after = ended(pre, g, fault, Map::empty(), false);
    assert(after == close(e1, g));
    assert(after.resources =~= post.resources);
    assert(after.fragments =~= post.fragments) by {
        assert forall|k: (Generation, ResourceId)|
            after.fragments.contains_key(k) <==> #[trigger] post.fragments.contains_key(k)
        by {
            if k.1 == u {
                assert(!slot_has_loan(post_slots[u], k.0));
                assert(slot_has_loan(slots[u], k.0) <==> k.0 == g);
            } else if k.0 == g {
                if slots.contains_key(k.1) && slot_has_loan(slots[k.1], g) {
                    lemma_loan_owner(slots, next, k.1, g);
                    lemma_loan_owner(slots, next, u, g);
                }
            }
        }
    }
    assert(after.loans =~= post.loans) by {
        assert forall|g2: Generation|
            after.loans.contains_key(g2) <==> #[trigger] post.loans.contains_key(g2)
        by {
            if g2 == g {
                assert(!after.loans.contains_key(g));
                if post.loans.contains_key(g) {
                    let u0 = choose|u0: ResourceId| #[trigger] post_slots.contains_key(u0) && slot_has_loan(post_slots[u0], g);
                    assert(u0 != u);
                    assert(slots.contains_key(u0) && slot_has_loan(slots[u0], g));
                    lemma_loan_owner(slots, next, u0, g);
                    lemma_loan_owner(slots, next, u, g);
                }
            } else {
                if after.loans.contains_key(g2) {
                    let u0 = choose|u0: ResourceId| #[trigger] slots.contains_key(u0) && slot_has_loan(slots[u0], g2);
                    assert(u0 != u);
                    assert(post_slots.contains_key(u0) && slot_has_loan(post_slots[u0], g2));
                }
                if post.loans.contains_key(g2) {
                    let u0 = choose|u0: ResourceId| #[trigger] post_slots.contains_key(u0) && slot_has_loan(post_slots[u0], g2);
                    assert(u0 != u);
                    assert(slots.contains_key(u0) && slot_has_loan(slots[u0], g2));
                }
            }
        }
        assert forall|g2: Generation| #[trigger] after.loans.contains_key(g2)
            implies after.loans[g2] == post.loans[g2]
        by {
            let u0 = choose|u0: ResourceId| #[trigger] post_slots.contains_key(u0) && slot_has_loan(post_slots[u0], g2);
            assert(u0 != u && slots[u0] == post_slots[u0]);
        }
    }
    lemma_slots_at_same_region(slots, u, new_slot);
    assert(after.quotas =~= post.quotas);
    assert(after =~= post);
    let st = if fault {
        Step::End { generation: g, status: None }
    } else {
        Step::Return { generation: g }
    };
    assert(evidence_fits(None, Lifetime::Completion));
    assert(model::accepted(pre, st));
    assert(model::step(pre, post, st));
    lemma_step_next(pre, post, st);
}

/// Atomic step 5: `Commit(u, u)` transitions `Idle { Written }` -> `Idle { Named(u) }`.
proof fn lemma_slots_commit(
    slots: Map<ResourceId, UnitSlot>,
    next: Generation,
    u: ResourceId,
)
    requires
        slots_inv(slots, next),
        slots.contains_key(u),
        slots[u].state == (UnitState::Idle { content: Value::Written }),
    ensures
        ({
            let post_slots = slots.insert(u, UnitSlot {
                region: slots[u].region,
                state: UnitState::Idle { content: Value::Named(u) },
            });
            &&& slots_inv(post_slots, next)
            &&& model::next(abstraction_of(slots, next), abstraction_of(post_slots, next))
        }),
{
    let new_slot = UnitSlot {
        region: slots[u].region,
        state: UnitState::Idle { content: Value::Named(u) },
    };
    let post_slots = slots.insert(u, new_slot);
    assert(post_slots.dom() =~= slots.dom());
    assert(slots_inv(post_slots, next)) by {
        assert forall|u1: ResourceId, u2: ResourceId, g: Generation|
            #[trigger] post_slots.contains_key(u1) && #[trigger] post_slots.contains_key(u2)
            && u1 != u2 && #[trigger] slot_has_loan(post_slots[u1], g)
        implies !slot_has_loan(post_slots[u2], g) by {
            assert(u1 != u);
            if u2 != u {
                assert(slots.contains_key(u1) && slots.contains_key(u2));
            }
        }
    }
    let pre = abstraction_of(slots, next);
    let post = abstraction_of(post_slots, next);
    lemma_abstraction_of_facts(slots, next);
    lemma_abstraction_of_facts(post_slots, next);
    assert(can_commit(pre, u));
    let after = set_content(pre, u, Carrier::Excl(Value::Named(u)));
    lemma_next_commit(pre, u, u);
    assert(after.resources =~= post.resources);
    assert(after.fragments =~= post.fragments) by {
        assert forall|k: (Generation, ResourceId)|
            after.fragments.contains_key(k) <==> #[trigger] post.fragments.contains_key(k)
        by {
            if k.1 == u {
                assert(!slot_has_loan(slots[u], k.0) && !slot_has_loan(post_slots[u], k.0));
            }
        }
    }
    assert(after.loans =~= post.loans) by {
        assert forall|g: Generation|
            after.loans.contains_key(g) <==> #[trigger] post.loans.contains_key(g)
        by {
            if after.loans.contains_key(g) {
                let u0 = choose|u0: ResourceId| #[trigger] slots.contains_key(u0) && slot_has_loan(slots[u0], g);
                assert(u0 != u && post_slots.contains_key(u0) && slot_has_loan(post_slots[u0], g));
            }
            if post.loans.contains_key(g) {
                let u0 = choose|u0: ResourceId| #[trigger] post_slots.contains_key(u0) && slot_has_loan(post_slots[u0], g);
                assert(u0 != u && slots.contains_key(u0) && slot_has_loan(slots[u0], g));
            }
        }
        assert forall|g: Generation| #[trigger] after.loans.contains_key(g)
            implies after.loans[g] == post.loans[g]
        by {
            let u0 = choose|u0: ResourceId| #[trigger] slots.contains_key(u0) && slot_has_loan(slots[u0], g);
            assert(u0 != u && post_slots[u0] == slots[u0]);
        }
    }
    lemma_slots_at_same_region(slots, u, new_slot);
    assert(after.quotas =~= post.quotas);
    assert(after =~= post);
}

/// Atomic step 6: `Publish(u)` transitions `Idle { Named(u) }` -> `Shared { empty }`.
proof fn lemma_slots_publish(
    slots: Map<ResourceId, UnitSlot>,
    next: Generation,
    u: ResourceId,
)
    requires
        slots_inv(slots, next),
        slots.contains_key(u),
        slots[u].state == (UnitState::Idle { content: Value::Named(u) }),
    ensures
        ({
            let post_slots = slots.insert(u, UnitSlot {
                region: slots[u].region,
                state: UnitState::Shared { shares: Map::empty() },
            });
            &&& slots_inv(post_slots, next)
            &&& model::next(abstraction_of(slots, next), abstraction_of(post_slots, next))
        }),
{
    let new_slot = UnitSlot {
        region: slots[u].region,
        state: UnitState::Shared { shares: Map::empty() },
    };
    let post_slots = slots.insert(u, new_slot);
    assert(post_slots.dom() =~= slots.dom());
    assert(slots_inv(post_slots, next)) by {
        assert forall|u1: ResourceId, u2: ResourceId, g: Generation|
            #[trigger] post_slots.contains_key(u1) && #[trigger] post_slots.contains_key(u2)
            && u1 != u2 && #[trigger] slot_has_loan(post_slots[u1], g)
        implies !slot_has_loan(post_slots[u2], g) by {
            assert(u1 != u);
            if u2 != u {
                assert(slots.contains_key(u1) && slots.contains_key(u2));
            }
        }
    }
    let pre = abstraction_of(slots, next);
    let post = abstraction_of(post_slots, next);
    lemma_abstraction_of_facts(slots, next);
    lemma_abstraction_of_facts(post_slots, next);
    assert(can_publish(pre, u));
    let after = set_content(pre, u, Carrier::Frac(WHOLE, Value::Named(u)));
    lemma_next_publish(pre, u);
    assert(after.resources =~= post.resources);
    assert(after.fragments =~= post.fragments) by {
        assert forall|k: (Generation, ResourceId)|
            after.fragments.contains_key(k) <==> #[trigger] post.fragments.contains_key(k)
        by {
            if k.1 == u {
                assert(!slot_has_loan(slots[u], k.0) && !slot_has_loan(post_slots[u], k.0));
            }
        }
    }
    assert(after.loans =~= post.loans) by {
        assert forall|g: Generation|
            after.loans.contains_key(g) <==> #[trigger] post.loans.contains_key(g)
        by {
            if after.loans.contains_key(g) {
                let u0 = choose|u0: ResourceId| #[trigger] slots.contains_key(u0) && slot_has_loan(slots[u0], g);
                assert(u0 != u && post_slots.contains_key(u0) && slot_has_loan(post_slots[u0], g));
            }
            if post.loans.contains_key(g) {
                let u0 = choose|u0: ResourceId| #[trigger] post_slots.contains_key(u0) && slot_has_loan(post_slots[u0], g);
                assert(u0 != u && slots.contains_key(u0) && slot_has_loan(slots[u0], g));
            }
        }
        assert forall|g: Generation| #[trigger] after.loans.contains_key(g)
            implies after.loans[g] == post.loans[g]
        by {
            let u0 = choose|u0: ResourceId| #[trigger] slots.contains_key(u0) && slot_has_loan(slots[u0], g);
            assert(u0 != u && post_slots[u0] == slots[u0]);
        }
    }
    lemma_slots_at_same_region(slots, u, new_slot);
    assert(after.quotas =~= post.quotas);
    assert(after =~= post);
}

/// Atomic step 7: `Reclaim(u)` transitions `Shared { empty }` -> `Idle { Named(u) }`.
proof fn lemma_slots_reclaim(
    slots: Map<ResourceId, UnitSlot>,
    next: Generation,
    u: ResourceId,
)
    requires
        slots_inv(slots, next),
        slots.contains_key(u),
        slots[u].state is Shared,
        slots[u].state->shares.dom().is_empty(),
    ensures
        ({
            let post_slots = slots.insert(u, UnitSlot {
                region: slots[u].region,
                state: UnitState::Idle { content: Value::Named(u) },
            });
            &&& slots_inv(post_slots, next)
            &&& model::next(abstraction_of(slots, next), abstraction_of(post_slots, next))
        }),
{
    let new_slot = UnitSlot {
        region: slots[u].region,
        state: UnitState::Idle { content: Value::Named(u) },
    };
    let post_slots = slots.insert(u, new_slot);
    assert(post_slots.dom() =~= slots.dom());
    assert(slots_inv(post_slots, next)) by {
        assert forall|u1: ResourceId, u2: ResourceId, g: Generation|
            #[trigger] post_slots.contains_key(u1) && #[trigger] post_slots.contains_key(u2)
            && u1 != u2 && #[trigger] slot_has_loan(post_slots[u1], g)
        implies !slot_has_loan(post_slots[u2], g) by {
            assert(u1 != u);
            if u2 != u {
                assert(slots.contains_key(u1) && slots.contains_key(u2));
            }
        }
    }
    let pre = abstraction_of(slots, next);
    let post = abstraction_of(post_slots, next);
    lemma_abstraction_of_facts(slots, next);
    lemma_abstraction_of_facts(post_slots, next);
    assert(can_reclaim(pre, u));
    let after = set_content(pre, u, Carrier::Excl(Value::Named(u)));
    lemma_next_reclaim(pre, u);
    assert(after.resources =~= post.resources);
    assert(after.fragments =~= post.fragments) by {
        assert forall|k: (Generation, ResourceId)|
            after.fragments.contains_key(k) <==> #[trigger] post.fragments.contains_key(k)
        by {
            if k.1 == u {
                assert(!slot_has_loan(slots[u], k.0) && !slot_has_loan(post_slots[u], k.0));
            }
        }
    }
    assert(after.loans =~= post.loans) by {
        assert forall|g: Generation|
            after.loans.contains_key(g) <==> #[trigger] post.loans.contains_key(g)
        by {
            if after.loans.contains_key(g) {
                let u0 = choose|u0: ResourceId| #[trigger] slots.contains_key(u0) && slot_has_loan(slots[u0], g);
                assert(u0 != u && post_slots.contains_key(u0) && slot_has_loan(post_slots[u0], g));
            }
            if post.loans.contains_key(g) {
                let u0 = choose|u0: ResourceId| #[trigger] post_slots.contains_key(u0) && slot_has_loan(post_slots[u0], g);
                assert(u0 != u && slots.contains_key(u0) && slot_has_loan(slots[u0], g));
            }
        }
        assert forall|g: Generation| #[trigger] after.loans.contains_key(g)
            implies after.loans[g] == post.loans[g]
        by {
            let u0 = choose|u0: ResourceId| #[trigger] slots.contains_key(u0) && slot_has_loan(slots[u0], g);
            assert(u0 != u && post_slots[u0] == slots[u0]);
        }
    }
    lemma_slots_at_same_region(slots, u, new_slot);
    assert(after.quotas =~= post.quotas);
    assert(after =~= post);
}

/// Atomic step 8: `Lend(share_holder(sk), share_term(sk), 1, [(u, Share)])` adds share key `sk`
/// (`Lifetime::Completion` for local/deferred holders, `Lifetime::CrossHost` for remote borrows) to a
/// `Shared` unit `u`.
proof fn lemma_slots_lend_share(
    slots: Map<ResourceId, UnitSlot>,
    next: Generation,
    u: ResourceId,
    sk: ShareKey,
)
    requires
        slots_inv(slots, next),
        slots.contains_key(u),
        slots[u].state is Shared,
        !slots[u].state->shares.contains_key(sk),
        slots[u].state->shares.dom().len() < WHOLE,
        next < u64::MAX,
    ensures
        ({
            let shares = slots[u].state->shares;
            let post_slots = slots.insert(u, UnitSlot {
                region: slots[u].region,
                state: UnitState::Shared { shares: shares.insert(sk, next) },
            });
            let post_next = (next + 1) as Generation;
            &&& slots_inv(post_slots, post_next)
            &&& model::next(abstraction_of(slots, next), abstraction_of(post_slots, post_next))
        }),
{
    let shares = slots[u].state->shares;
    let new_shares = shares.insert(sk, next);
    let new_slot = UnitSlot {
        region: slots[u].region,
        state: UnitState::Shared { shares: new_shares },
    };
    let post_slots = slots.insert(u, new_slot);
    let post_next = (next + 1) as Generation;
    assert(post_slots.dom() =~= slots.dom());
    assert(new_shares.dom() =~= shares.dom().insert(sk));
    assert(slots_inv(post_slots, post_next)) by {
        assert forall|k1: ShareKey, k2: ShareKey|
            #[trigger] new_shares.contains_key(k1) && #[trigger] new_shares.contains_key(k2)
            && k1 != k2
        implies new_shares[k1] != new_shares[k2] by {
            if k1 == sk {
                assert(shares.contains_key(k2) && shares[k2] < next);
            } else if k2 == sk {
                assert(shares.contains_key(k1) && shares[k1] < next);
            } else {
                assert(shares.contains_key(k1) && shares.contains_key(k2));
            }
        }
        assert forall|u1: ResourceId, u2: ResourceId, g: Generation|
            #[trigger] post_slots.contains_key(u1) && #[trigger] post_slots.contains_key(u2)
            && u1 != u2 && #[trigger] slot_has_loan(post_slots[u1], g)
        implies !slot_has_loan(post_slots[u2], g) by {
            if u1 == u {
                let k0 = choose|k0: ShareKey| #[trigger] new_shares.contains_key(k0) && new_shares[k0] == g;
                if k0 == sk {
                    assert(g == next);
                    if slot_has_loan(post_slots[u2], next) {
                        lemma_loan_owner(slots, next, u2, next);
                    }
                } else {
                    assert(shares.contains_key(k0) && shares[k0] == g);
                    assert(slot_has_loan(slots[u], g));
                }
            } else if u2 == u {
                lemma_loan_owner(slots, next, u1, g);
                assert(g < next);
                if slot_has_loan(post_slots[u], g) {
                    let k0 = choose|k0: ShareKey| #[trigger] new_shares.contains_key(k0) && new_shares[k0] == g;
                    assert(k0 != sk);
                    assert(shares.contains_key(k0) && shares[k0] == g);
                    assert(slot_has_loan(slots[u], g));
                }
            } else {
                assert(slots.contains_key(u1) && slots.contains_key(u2));
            }
        }
    }
    let pre = abstraction_of(slots, next);
    let post = abstraction_of(post_slots, post_next);
    lemma_abstraction_of_facts(slots, next);
    lemma_abstraction_of_facts(post_slots, post_next);
    let items = seq![(u, PermissionMode::Share)];
    assert(items.drop_last() =~= Seq::<(ResourceId, PermissionMode)>::empty());
    assert(items.last() == (u, PermissionMode::Share));
    assert(item_resources(items) =~= seq![u]);
    assert(mount_items(pre, items.drop_last()) == 0);
    assert(mount_items(pre, items) == 0);
    assert(can_lend(pre, 1, items));
    let m0 = open(pre, share_holder(sk), share_term(sk));
    assert(lend_items(m0, next, 1, items.drop_last()) == m0);
    let after = lend(pre, share_holder(sk), share_term(sk), 1, items);
    lemma_next_lend(pre, share_holder(sk), share_term(sk), 1, items);
    assert(after == lend_one(m0, next, 1, u, PermissionMode::Share));
    assert(after.resources =~= post.resources);
    assert(after.fragments =~= post.fragments) by {
        assert forall|k: (Generation, ResourceId)|
            after.fragments.contains_key(k) <==> #[trigger] post.fragments.contains_key(k)
        by {
            if k == (next, u) {
                assert(new_shares.contains_key(sk) && new_shares[sk] == next);
                assert(slot_has_loan(post_slots[u], next));
            } else if k.1 == u {
                if slot_has_loan(slots[u], k.0) {
                    let k0 = choose|k0: ShareKey| #[trigger] shares.contains_key(k0) && shares[k0] == k.0;
                    assert(new_shares.contains_key(k0) && new_shares[k0] == k.0);
                }
                if slot_has_loan(post_slots[u], k.0) {
                    let k0 = choose|k0: ShareKey| #[trigger] new_shares.contains_key(k0) && new_shares[k0] == k.0;
                    assert(k0 != sk);
                    assert(shares.contains_key(k0) && shares[k0] == k.0);
                }
            }
        }
        assert forall|k: (Generation, ResourceId)| #[trigger] after.fragments.contains_key(k)
            implies after.fragments[k] == post.fragments[k]
        by {
            if k == (next, u) {
                lemma_loan_share_key(post_slots, post_next, u, sk);
            } else if k.1 == u {
                let k0 = choose|k0: ShareKey| #[trigger] shares.contains_key(k0) && shares[k0] == k.0;
                lemma_loan_share_key(slots, next, u, k0);
                assert(new_shares.contains_key(k0) && new_shares[k0] == k.0);
                lemma_loan_share_key(post_slots, post_next, u, k0);
            }
        }
    }
    assert(after.loans =~= post.loans) by {
        assert forall|g: Generation|
            after.loans.contains_key(g) <==> #[trigger] post.loans.contains_key(g)
        by {
            if g == next {
                assert(new_shares.contains_key(sk) && new_shares[sk] == next);
                assert(post_slots.contains_key(u) && slot_has_loan(post_slots[u], next));
            } else {
                if after.loans.contains_key(g) {
                    let u0 = choose|u0: ResourceId| #[trigger] slots.contains_key(u0) && slot_has_loan(slots[u0], g);
                    if u0 == u {
                        let k0 = choose|k0: ShareKey| #[trigger] shares.contains_key(k0) && shares[k0] == g;
                        assert(new_shares.contains_key(k0) && new_shares[k0] == g);
                    }
                    assert(post_slots.contains_key(u0) && slot_has_loan(post_slots[u0], g));
                }
                if post.loans.contains_key(g) {
                    let u0 = choose|u0: ResourceId| #[trigger] post_slots.contains_key(u0) && slot_has_loan(post_slots[u0], g);
                    if u0 == u {
                        let k0 = choose|k0: ShareKey| #[trigger] new_shares.contains_key(k0) && new_shares[k0] == g;
                        assert(k0 != sk);
                        assert(shares.contains_key(k0) && shares[k0] == g);
                    }
                    assert(slots.contains_key(u0) && slot_has_loan(slots[u0], g));
                }
            }
        }
        assert forall|g: Generation| #[trigger] after.loans.contains_key(g)
            implies after.loans[g] == post.loans[g]
        by {
            if g == next {
                lemma_loan_share_key(post_slots, post_next, u, sk);
            } else {
                let u0 = choose|u0: ResourceId| #[trigger] slots.contains_key(u0) && slot_has_loan(slots[u0], g);
                if u0 == u {
                    let k0 = choose|k0: ShareKey| #[trigger] shares.contains_key(k0) && shares[k0] == g;
                    lemma_loan_share_key(slots, next, u, k0);
                    assert(new_shares.contains_key(k0) && new_shares[k0] == g);
                    lemma_loan_share_key(post_slots, post_next, u, k0);
                } else {
                    assert(post_slots[u0] == slots[u0]);
                }
            }
        }
    }
    lemma_slots_at_same_region(slots, u, new_slot);
    assert(after.quotas =~= post.quotas);
    assert(after =~= post);
}

/// Atomic step 9: ends share key `sk`'s share loan on `Shared` unit `u`, via `Step::Return`
/// (`!fault`, normal return) or `Step::End { status: None }` (`fault`, completed fencing /
/// revocation evidence valid for both `Lifetime::Completion` and `Lifetime::CrossHost`).
proof fn lemma_slots_end_share(
    slots: Map<ResourceId, UnitSlot>,
    next: Generation,
    u: ResourceId,
    sk: ShareKey,
    fault: bool,
)
    requires
        slots_inv(slots, next),
        slots.contains_key(u),
        slots[u].state is Shared,
        slots[u].state->shares.contains_key(sk),
    ensures
        ({
            let shares = slots[u].state->shares;
            let g = shares[sk];
            let post_slots = slots.insert(u, UnitSlot {
                region: slots[u].region,
                state: UnitState::Shared { shares: shares.remove(sk) },
            });
            let st = if fault {
                Step::End { generation: g, status: None }
            } else {
                Step::Return { generation: g }
            };
            &&& slots_inv(post_slots, next)
            &&& model::accepted(abstraction_of(slots, next), st)
            &&& model::step(abstraction_of(slots, next), abstraction_of(post_slots, next), st)
            &&& model::next(abstraction_of(slots, next), abstraction_of(post_slots, next))
        }),
{
    let shares = slots[u].state->shares;
    let g = shares[sk];
    let new_shares = shares.remove(sk);
    let new_slot = UnitSlot {
        region: slots[u].region,
        state: UnitState::Shared { shares: new_shares },
    };
    let post_slots = slots.insert(u, new_slot);
    assert(post_slots.dom() =~= slots.dom());
    assert(new_shares.dom() =~= shares.dom().remove(sk));
    assert(slots_inv(post_slots, next)) by {
        assert forall|k1: ShareKey, k2: ShareKey|
            #[trigger] new_shares.contains_key(k1) && #[trigger] new_shares.contains_key(k2)
            && k1 != k2
        implies new_shares[k1] != new_shares[k2] by {
            assert(shares.contains_key(k1) && shares.contains_key(k2));
        }
        assert forall|u1: ResourceId, u2: ResourceId, g2: Generation|
            #[trigger] post_slots.contains_key(u1) && #[trigger] post_slots.contains_key(u2)
            && u1 != u2 && #[trigger] slot_has_loan(post_slots[u1], g2)
        implies !slot_has_loan(post_slots[u2], g2) by {
            if u1 == u {
                let k0 = choose|k0: ShareKey| #[trigger] new_shares.contains_key(k0) && new_shares[k0] == g2;
                assert(shares.contains_key(k0) && shares[k0] == g2);
                assert(slot_has_loan(slots[u], g2));
            } else if u2 == u {
                if slot_has_loan(post_slots[u], g2) {
                    let k0 = choose|k0: ShareKey| #[trigger] new_shares.contains_key(k0) && new_shares[k0] == g2;
                    assert(shares.contains_key(k0) && shares[k0] == g2);
                    assert(slot_has_loan(slots[u], g2));
                }
            } else {
                assert(slots.contains_key(u1) && slots.contains_key(u2));
            }
        }
    }
    let pre = abstraction_of(slots, next);
    let post = abstraction_of(post_slots, next);
    lemma_abstraction_of_facts(slots, next);
    lemma_abstraction_of_facts(post_slots, next);
    lemma_loan_share_key(slots, next, u, sk);
    assert(pre.loans.contains_key(g));
    assert(pre.loans[g].term == share_term(sk));
    assert(pre.loans[g].resources == seq![u]);
    assert(pre.loans[g].resources.drop_last() =~= Seq::<ResourceId>::empty());
    let e1 = end_one(pre, g, fault, Map::empty());
    assert(e1.loans[g].resources =~= Seq::<ResourceId>::empty());
    assert(end_all(e1, g, fault, Map::empty()) == e1);
    let after = ended(pre, g, fault, Map::empty(), false);
    assert(after == close(e1, g));
    assert(after.resources =~= post.resources);
    assert(after.fragments =~= post.fragments) by {
        assert forall|k: (Generation, ResourceId)|
            after.fragments.contains_key(k) <==> #[trigger] post.fragments.contains_key(k)
        by {
            if k == (g, u) {
                assert(!after.fragments.contains_key(k));
                if slot_has_loan(post_slots[u], g) {
                    let k0 = choose|k0: ShareKey| #[trigger] new_shares.contains_key(k0) && new_shares[k0] == g;
                    assert(k0 != sk && shares.contains_key(k0) && shares[k0] == shares[sk]);
                }
            } else if k.1 == u {
                if slot_has_loan(slots[u], k.0) {
                    let k0 = choose|k0: ShareKey| #[trigger] shares.contains_key(k0) && shares[k0] == k.0;
                    assert(k0 != sk);
                    assert(new_shares.contains_key(k0) && new_shares[k0] == k.0);
                }
                if slot_has_loan(post_slots[u], k.0) {
                    let k0 = choose|k0: ShareKey| #[trigger] new_shares.contains_key(k0) && new_shares[k0] == k.0;
                    assert(shares.contains_key(k0) && shares[k0] == k.0);
                }
            }
        }
        assert forall|k: (Generation, ResourceId)| #[trigger] after.fragments.contains_key(k)
            implies after.fragments[k] == post.fragments[k]
        by {
            if k.1 == u {
                let k0 = choose|k0: ShareKey| #[trigger] new_shares.contains_key(k0) && new_shares[k0] == k.0;
                lemma_loan_share_key(post_slots, next, u, k0);
                assert(shares.contains_key(k0) && shares[k0] == k.0);
                lemma_loan_share_key(slots, next, u, k0);
            }
        }
    }
    assert(after.loans =~= post.loans) by {
        assert forall|g2: Generation|
            after.loans.contains_key(g2) <==> #[trigger] post.loans.contains_key(g2)
        by {
            if g2 == g {
                assert(!after.loans.contains_key(g));
                if post.loans.contains_key(g) {
                    let u0 = choose|u0: ResourceId| #[trigger] post_slots.contains_key(u0) && slot_has_loan(post_slots[u0], g);
                    if u0 == u {
                        let k0 = choose|k0: ShareKey| #[trigger] new_shares.contains_key(k0) && new_shares[k0] == g;
                        assert(k0 != sk && shares.contains_key(k0) && shares[k0] == shares[sk]);
                    } else {
                        assert(slots.contains_key(u0) && slot_has_loan(slots[u0], g));
                    }
                }
            } else {
                if after.loans.contains_key(g2) {
                    let u0 = choose|u0: ResourceId| #[trigger] slots.contains_key(u0) && slot_has_loan(slots[u0], g2);
                    if u0 == u {
                        let k0 = choose|k0: ShareKey| #[trigger] shares.contains_key(k0) && shares[k0] == g2;
                        assert(k0 != sk && new_shares.contains_key(k0) && new_shares[k0] == g2);
                    }
                    assert(post_slots.contains_key(u0) && slot_has_loan(post_slots[u0], g2));
                }
                if post.loans.contains_key(g2) {
                    let u0 = choose|u0: ResourceId| #[trigger] post_slots.contains_key(u0) && slot_has_loan(post_slots[u0], g2);
                    if u0 == u {
                        let k0 = choose|k0: ShareKey| #[trigger] new_shares.contains_key(k0) && new_shares[k0] == g2;
                        assert(shares.contains_key(k0) && shares[k0] == g2);
                    }
                    assert(slots.contains_key(u0) && slot_has_loan(slots[u0], g2));
                }
            }
        }
        assert forall|g2: Generation| #[trigger] after.loans.contains_key(g2)
            implies after.loans[g2] == post.loans[g2]
        by {
            let u0 = choose|u0: ResourceId| #[trigger] post_slots.contains_key(u0) && slot_has_loan(post_slots[u0], g2);
            if u0 == u {
                let k0 = choose|k0: ShareKey| #[trigger] new_shares.contains_key(k0) && new_shares[k0] == g2;
                lemma_loan_share_key(post_slots, next, u, k0);
                assert(shares.contains_key(k0) && shares[k0] == g2);
                lemma_loan_share_key(slots, next, u, k0);
            } else {
                assert(slots[u0] == post_slots[u0]);
            }
        }
    }
    lemma_slots_at_same_region(slots, u, new_slot);
    assert(after.quotas =~= post.quotas);
    assert(after =~= post);
    let st = if fault {
        Step::End { generation: g, status: None }
    } else {
        Step::Return { generation: g }
    };
    assert(evidence_fits(None, share_term(sk)));
    assert(model::accepted(pre, st));
    assert(model::step(pre, post, st));
    lemma_step_next(pre, post, st);
}

// ---------------------------------------------------------------------------
// Layer 1: Composite multi-share and multi-unit transition lemmas
// ---------------------------------------------------------------------------

/// Composite: publishes an `Idle` unit `u` into `Shared { empty }`.
/// Consumes 0 generations for `Written`/`Named(u)`, and 1 generation for `Undefined`.
proof fn lemma_slots_publish_from_idle(
    slots: Map<ResourceId, UnitSlot>,
    next: Generation,
    u: ResourceId,
) -> (res: (Map<ResourceId, UnitSlot>, Generation))
    requires
        slots_inv(slots, next),
        slots.contains_key(u),
        slots[u].state is Idle,
        slot_content(slots[u].state) == Value::Undefined ==> next < u64::MAX,
    ensures
        ({
            let (post_slots, post_next) = res;
            let cost: nat = if slot_content(slots[u].state) == Value::Undefined { 1 } else { 0 };
            &&& post_slots == slots.insert(u, UnitSlot {
                region: slots[u].region,
                state: UnitState::Shared { shares: Map::empty() },
            })
            &&& post_next == next + cost
            &&& slots_inv(post_slots, post_next)
            &&& model::reachable(abstraction_of(slots, next), abstraction_of(post_slots, post_next))
        }),
{
    let reg = slots[u].region;
    let content = slot_content(slots[u].state);
    if content == Value::Named(u) {
        lemma_slots_publish(slots, next, u);
        let post_slots = slots.insert(u, UnitSlot {
            region: reg,
            state: UnitState::Shared { shares: Map::empty() },
        });
        lemma_reachable_next(abstraction_of(slots, next), abstraction_of(post_slots, next));
        (post_slots, next)
    } else if content == Value::Written {
        lemma_slots_commit(slots, next, u);
        let s1 = slots.insert(u, UnitSlot {
            region: reg,
            state: UnitState::Idle { content: Value::Named(u) },
        });
        lemma_slots_publish(s1, next, u);
        let s2 = s1.insert(u, UnitSlot {
            region: reg,
            state: UnitState::Shared { shares: Map::empty() },
        });
        assert(s2 =~= slots.insert(u, UnitSlot {
            region: reg,
            state: UnitState::Shared { shares: Map::empty() },
        }));
        lemma_reachable_next(abstraction_of(slots, next), abstraction_of(s1, next));
        lemma_reachable_next(abstraction_of(s1, next), abstraction_of(s2, next));
        lemma_reachable_trans(
            abstraction_of(slots, next),
            abstraction_of(s1, next),
            abstraction_of(s2, next),
        );
        (s2, next)
    } else {
        assert(content == Value::Undefined);
        lemma_slots_lend_whole(slots, next, u, ExclusiveKey::CoreInit);
        let s1 = slots.insert(u, UnitSlot {
            region: reg,
            state: UnitState::Exclusive { owner: ExclusiveKey::CoreInit, loan: next, content },
        });
        let n1 = (next + 1) as Generation;
        lemma_slots_end_exclusive(s1, n1, u, false);
        let s2 = s1.insert(u, UnitSlot {
            region: reg,
            state: UnitState::Idle { content: Value::Written },
        });
        lemma_slots_commit(s2, n1, u);
        let s3 = s2.insert(u, UnitSlot {
            region: reg,
            state: UnitState::Idle { content: Value::Named(u) },
        });
        lemma_slots_publish(s3, n1, u);
        let s4 = s3.insert(u, UnitSlot {
            region: reg,
            state: UnitState::Shared { shares: Map::empty() },
        });
        assert(s4 =~= slots.insert(u, UnitSlot {
            region: reg,
            state: UnitState::Shared { shares: Map::empty() },
        }));
        lemma_reachable_next(abstraction_of(slots, next), abstraction_of(s1, n1));
        lemma_reachable_next(abstraction_of(s1, n1), abstraction_of(s2, n1));
        lemma_reachable_trans(
            abstraction_of(slots, next),
            abstraction_of(s1, n1),
            abstraction_of(s2, n1),
        );
        lemma_reachable_next(abstraction_of(s2, n1), abstraction_of(s3, n1));
        lemma_reachable_trans(
            abstraction_of(slots, next),
            abstraction_of(s2, n1),
            abstraction_of(s3, n1),
        );
        lemma_reachable_next(abstraction_of(s3, n1), abstraction_of(s4, n1));
        lemma_reachable_trans(
            abstraction_of(slots, next),
            abstraction_of(s3, n1),
            abstraction_of(s4, n1),
        );
        (s4, n1)
    }
}

/// Composite: ends all shares in `rem` on a `Shared` unit `u` (0 gens), using
/// `Step::End { status: None }` for keys satisfying `fenced(u, sk)` and `Step::Return` otherwise.
proof fn lemma_slots_remove_shares(
    slots: Map<ResourceId, UnitSlot>,
    next: Generation,
    u: ResourceId,
    rem: Set<ShareKey>,
    fenced: spec_fn(ResourceId, ShareKey) -> bool,
)
    requires
        slots_inv(slots, next),
        slots.contains_key(u),
        slots[u].state is Shared,
        rem.subset_of(slots[u].state->shares.dom()),
    ensures
        ({
            let shares = slots[u].state->shares;
            let post_slots = slots.insert(u, UnitSlot {
                region: slots[u].region,
                state: UnitState::Shared { shares: shares.remove_keys(rem) },
            });
            &&& slots_inv(post_slots, next)
            &&& model::reachable(abstraction_of(slots, next), abstraction_of(post_slots, next))
        }),
    decreases rem.len(),
{
    let shares = slots[u].state->shares;
    let reg = slots[u].region;
    if rem.is_empty() {
        assert(shares.remove_keys(rem) =~= shares);
        assert(slots.insert(u, UnitSlot {
            region: reg,
            state: UnitState::Shared { shares: shares.remove_keys(rem) },
        }) =~= slots);
        lemma_reachable_refl(abstraction_of(slots, next));
    } else {
        let sk0 = rem.choose();
        assert(shares.contains_key(sk0));
        lemma_slots_end_share(slots, next, u, sk0, fenced(u, sk0));
        let mid_slots = slots.insert(u, UnitSlot {
            region: reg,
            state: UnitState::Shared { shares: shares.remove(sk0) },
        });
        let rest = rem.remove(sk0);
        assert(rest.subset_of(mid_slots[u].state->shares.dom()));
        lemma_slots_remove_shares(mid_slots, next, u, rest, fenced);
        let post_shares = shares.remove(sk0).remove_keys(rest);
        assert(post_shares =~= shares.remove_keys(rem));
        let post_slots = slots.insert(u, UnitSlot {
            region: reg,
            state: UnitState::Shared { shares: shares.remove_keys(rem) },
        });
        assert(mid_slots.insert(u, UnitSlot {
            region: reg,
            state: UnitState::Shared { shares: post_shares },
        }) =~= post_slots);
        lemma_reachable_next(abstraction_of(slots, next), abstraction_of(mid_slots, next));
        lemma_reachable_trans(
            abstraction_of(slots, next),
            abstraction_of(mid_slots, next),
            abstraction_of(post_slots, next),
        );
    }
}

/// Composite: lends unit shares for all share keys in `add` on a `Shared` unit `u`
/// (`add.len()` generations consumed, preserving all pre-existing share generations).
proof fn lemma_slots_add_shares(
    slots: Map<ResourceId, UnitSlot>,
    next: Generation,
    u: ResourceId,
    add: Set<ShareKey>,
) -> (res: (Map<ResourceId, UnitSlot>, Generation))
    requires
        slots_inv(slots, next),
        slots.contains_key(u),
        slots[u].state is Shared,
        add.disjoint(slots[u].state->shares.dom()),
        slots[u].state->shares.dom().len() + add.len() <= WHOLE,
        next + add.len() <= u64::MAX,
    ensures
        ({
            let (post_slots, post_next) = res;
            let pre_shares = slots[u].state->shares;
            &&& post_next == next + add.len()
            &&& slots_inv(post_slots, post_next)
            &&& post_slots.dom() == slots.dom()
            &&& forall|x: ResourceId| #[trigger] slots.contains_key(x) && x != u ==>
                post_slots[x] == slots[x]
            &&& post_slots[u].region == slots[u].region
            &&& post_slots[u].state is Shared
            &&& post_slots[u].state->shares.dom() == pre_shares.dom().union(add)
            &&& forall|sk: ShareKey| #[trigger] pre_shares.contains_key(sk) ==>
                post_slots[u].state->shares[sk] == pre_shares[sk]
            &&& forall|sk: ShareKey|
                #[trigger] post_slots[u].state->shares.contains_key(sk)
                && !pre_shares.contains_key(sk) ==>
                    next <= post_slots[u].state->shares[sk]
            &&& model::reachable(abstraction_of(slots, next), abstraction_of(post_slots, post_next))
        }),
    decreases add.len(),
{
    let pre_shares = slots[u].state->shares;
    if add.is_empty() {
        assert(pre_shares.dom().union(add) =~= pre_shares.dom());
        lemma_reachable_refl(abstraction_of(slots, next));
        (slots, next)
    } else {
        let sk0 = add.choose();
        assert(!pre_shares.contains_key(sk0));
        lemma_slots_lend_share(slots, next, u, sk0);
        let mid_slots = slots.insert(u, UnitSlot {
            region: slots[u].region,
            state: UnitState::Shared { shares: pre_shares.insert(sk0, next) },
        });
        let mid_next = (next + 1) as Generation;
        let rest = add.remove(sk0);
        assert(mid_slots[u].state->shares.dom() =~= pre_shares.dom().insert(sk0));
        assert(rest.disjoint(mid_slots[u].state->shares.dom()));
        let (post_slots, post_next) = lemma_slots_add_shares(mid_slots, mid_next, u, rest);
        assert(post_slots[u].state->shares.dom() =~= pre_shares.dom().union(add));
        assert forall|sk: ShareKey| #[trigger] pre_shares.contains_key(sk) implies
            post_slots[u].state->shares[sk] == pre_shares[sk]
        by {
            assert(sk != sk0);
            assert(mid_slots[u].state->shares.contains_key(sk));
            assert(mid_slots[u].state->shares[sk] == pre_shares[sk]);
        }
        assert forall|sk: ShareKey|
            #[trigger] post_slots[u].state->shares.contains_key(sk) && !pre_shares.contains_key(sk)
        implies next <= post_slots[u].state->shares[sk] by {
            if sk == sk0 {
                assert(mid_slots[u].state->shares.contains_key(sk0));
                assert(post_slots[u].state->shares[sk0] == mid_slots[u].state->shares[sk0]);
            } else {
                assert(!mid_slots[u].state->shares.contains_key(sk));
                assert(mid_next <= post_slots[u].state->shares[sk]);
            }
        }
        lemma_reachable_next(abstraction_of(slots, next), abstraction_of(mid_slots, mid_next));
        lemma_reachable_trans(
            abstraction_of(slots, next),
            abstraction_of(mid_slots, mid_next),
            abstraction_of(post_slots, post_next),
        );
        (post_slots, post_next)
    }
}

/// Composite: drops one unit `u` of any state (`Idle`, `Exclusive`, or `Shared`), consuming 0 gens.
proof fn lemma_slots_drop_unit(
    slots: Map<ResourceId, UnitSlot>,
    next: Generation,
    u: ResourceId,
    fenced_excl: spec_fn(ResourceId) -> bool,
    fenced_shares: spec_fn(ResourceId, ShareKey) -> bool,
)
    requires
        slots_inv(slots, next),
        slots.contains_key(u),
    ensures
        ({
            let post_slots = slots.remove(u);
            &&& slots_inv(post_slots, next)
            &&& model::reachable(abstraction_of(slots, next), abstraction_of(post_slots, next))
        }),
{
    let post_slots = slots.remove(u);
    match slots[u].state {
        UnitState::Idle { .. } => {
            lemma_slots_free(slots, next, u);
            lemma_reachable_next(abstraction_of(slots, next), abstraction_of(post_slots, next));
        }
        UnitState::Exclusive { .. } => {
            let fault = fenced_excl(u);
            lemma_slots_end_exclusive(slots, next, u, fault);
            let s1 = slots.insert(u, UnitSlot {
                region: slots[u].region,
                state: UnitState::Idle {
                    content: if fault { Value::Undefined } else { Value::Written },
                },
            });
            lemma_slots_free(s1, next, u);
            assert(s1.remove(u) =~= post_slots);
            lemma_reachable_next(abstraction_of(slots, next), abstraction_of(s1, next));
            lemma_reachable_next(abstraction_of(s1, next), abstraction_of(post_slots, next));
            lemma_reachable_trans(
                abstraction_of(slots, next),
                abstraction_of(s1, next),
                abstraction_of(post_slots, next),
            );
        }
        UnitState::Shared { shares } => {
            lemma_slots_remove_shares(slots, next, u, shares.dom(), fenced_shares);
            let empty_sh: Map<ShareKey, Generation> = Map::empty();
            assert(shares.remove_keys(shares.dom()) =~= empty_sh);
            let s1 = slots.insert(u, UnitSlot {
                region: slots[u].region,
                state: UnitState::Shared { shares: empty_sh },
            });
            lemma_slots_reclaim(s1, next, u);
            let s2 = s1.insert(u, UnitSlot {
                region: slots[u].region,
                state: UnitState::Idle { content: Value::Named(u) },
            });
            lemma_slots_free(s2, next, u);
            assert(s2.remove(u) =~= post_slots);
            lemma_reachable_next(abstraction_of(s1, next), abstraction_of(s2, next));
            lemma_reachable_next(abstraction_of(s2, next), abstraction_of(post_slots, next));
            lemma_reachable_trans(
                abstraction_of(slots, next),
                abstraction_of(s1, next),
                abstraction_of(s2, next),
            );
            lemma_reachable_trans(
                abstraction_of(slots, next),
                abstraction_of(s2, next),
                abstraction_of(post_slots, next),
            );
        }
    }
}

/// Composite: drops every unit in `removed` (0 generations consumed).
proof fn lemma_slots_drop_set(
    slots: Map<ResourceId, UnitSlot>,
    next: Generation,
    removed: Set<ResourceId>,
    fenced_excl: spec_fn(ResourceId) -> bool,
    fenced_shares: spec_fn(ResourceId, ShareKey) -> bool,
)
    requires
        slots_inv(slots, next),
        removed.subset_of(slots.dom()),
    ensures
        ({
            let post_slots = slots.remove_keys(removed);
            &&& slots_inv(post_slots, next)
            &&& model::reachable(abstraction_of(slots, next), abstraction_of(post_slots, next))
        }),
    decreases removed.len(),
{
    if removed.is_empty() {
        assert(slots.remove_keys(removed) =~= slots);
        lemma_reachable_refl(abstraction_of(slots, next));
    } else {
        let u0 = removed.choose();
        assert(slots.contains_key(u0));
        lemma_slots_drop_unit(slots, next, u0, fenced_excl, fenced_shares);
        let mid_slots = slots.remove(u0);
        let rest = removed.remove(u0);
        assert(rest.subset_of(mid_slots.dom()));
        lemma_slots_drop_set(mid_slots, next, rest, fenced_excl, fenced_shares);
        assert(mid_slots.remove_keys(rest) =~= slots.remove_keys(removed));
        lemma_reachable_trans(
            abstraction_of(slots, next),
            abstraction_of(mid_slots, next),
            abstraction_of(slots.remove_keys(removed), next),
        );
    }
}

/// Exact number of fresh loan generations needed to update a surviving unit `pre_slot` to
/// `post_shape` (covers all 9 combinations of `Idle`/`Exclusive`/`Shared`).
pub open spec fn slot_update_gens(pre_slot: UnitSlot, post_shape: UnitShape) -> nat {
    match (pre_slot.state, post_shape.shape) {
        (UnitState::Idle { .. }, UnitShapeKind::Idle) => 0,
        (UnitState::Idle { .. }, UnitShapeKind::Exclusive(_)) => 1,
        (UnitState::Idle { content }, UnitShapeKind::Shared(sh)) =>
            (if content == Value::Undefined { 1nat } else { 0nat }) + sh.len(),
        (UnitState::Exclusive { .. }, UnitShapeKind::Idle) => 0,
        (UnitState::Exclusive { owner: k1, .. }, UnitShapeKind::Exclusive(k2)) =>
            if k1 == k2 { 0 } else { 1 },
        (UnitState::Exclusive { .. }, UnitShapeKind::Shared(sh)) => sh.len(),
        (UnitState::Shared { .. }, UnitShapeKind::Idle) => 0,
        (UnitState::Shared { .. }, UnitShapeKind::Exclusive(_)) => 1,
        (UnitState::Shared { shares: s1 }, UnitShapeKind::Shared(s2)) =>
            s2.difference(s1.dom()).len(),
    }
}

/// Exact number of fresh loan generations needed to draw and initialize a fresh unit with `shape`.
pub open spec fn slot_add_gens(shape: UnitShape) -> nat {
    match shape.shape {
        UnitShapeKind::Idle => 0,
        UnitShapeKind::Exclusive(_) => 1,
        UnitShapeKind::Shared(sh) => 1 + sh.len(),
    }
}

/// Total fresh loan generations needed to transition `(slots, next)` to `target`.
pub open spec fn total_transition_gens(
    slots: Map<ResourceId, UnitSlot>,
    target: Map<ResourceId, UnitShape>,
) -> nat {
    let kept = slots.dom().intersect(target.dom());
    let added = target.dom().difference(slots.dom());
    set_sum(kept, |u: ResourceId| slot_update_gens(slots[u], target[u]))
        + set_sum(added, |u: ResourceId| slot_add_gens(target[u]))
}

/// Whether `target_shape` has a valid share count (`<= WHOLE`).
pub open spec fn shape_wf(shape: UnitShape) -> bool {
    match shape.shape {
        UnitShapeKind::Shared(sh) => sh.len() <= WHOLE,
        _ => true,
    }
}

/// Composite: updates a single surviving unit `u` from `slots[u]` to `target_shape`, handling
/// all 9 state pairs (`Idle`/`Exclusive`/`Shared`), preserving all other units and all kept
/// share/exclusive loan generations.
proof fn lemma_slots_update_one(
    slots: Map<ResourceId, UnitSlot>,
    next: Generation,
    u: ResourceId,
    target_shape: UnitShape,
    fenced_excl: bool,
    fenced_shares: spec_fn(ResourceId, ShareKey) -> bool,
) -> (res: (Map<ResourceId, UnitSlot>, Generation))
    requires
        slots_inv(slots, next),
        slots.contains_key(u),
        slots[u].region == target_shape.region,
        shape_wf(target_shape),
        next + slot_update_gens(slots[u], target_shape) <= u64::MAX,
    ensures
        res.1 == next + slot_update_gens(slots[u], target_shape),
        slots_inv(res.0, res.1),
        res.0.dom() =~= slots.dom(),
        forall|x: ResourceId| #[trigger] slots.contains_key(x) && x != u ==>
            res.0[x] == slots[x],
        matches_shape(res.0[u], target_shape),
        // Kept share generations on `Shared -> Shared` stay unchanged; newly added shares get `>= next`.
        (slots[u].state is Shared && target_shape.shape is Shared) ==> {
            &&& res.0[u].state is Shared
            &&& forall|sk: ShareKey|
                #[trigger] slots[u].state->shares.contains_key(sk)
                && target_shape.shape->Shared_0.contains(sk) ==>
                    res.0[u].state->shares[sk] == slots[u].state->shares[sk]
            &&& forall|sk: ShareKey|
                #[trigger] res.0[u].state->shares.contains_key(sk)
                && !slots[u].state->shares.contains_key(sk) ==>
                    next <= res.0[u].state->shares[sk]
        },
        (slots[u].state is Shared && target_shape.shape is Exclusive) ==> {
            &&& res.0[u].state is Exclusive
            &&& next <= res.0[u].state->loan
        },
        (slots[u].state is Exclusive && target_shape.shape is Exclusive) ==> {
            &&& res.0[u].state is Exclusive
            &&& (slots[u].state->owner == target_shape.shape->Exclusive_0 ==>
                    res.0[u] == slots[u])
            &&& (slots[u].state->owner != target_shape.shape->Exclusive_0 ==>
                    next <= res.0[u].state->loan)
        },
        forall|g: Generation| #[trigger] slot_has_loan(res.0[u], g) ==>
            slot_has_loan(slots[u], g) || next <= g,
        model::reachable(abstraction_of(slots, next), abstraction_of(res.0, res.1)),
{
    let reg = slots[u].region;
    match (slots[u].state, target_shape.shape) {
        (UnitState::Idle { .. }, UnitShapeKind::Idle) => {
            lemma_reachable_refl(abstraction_of(slots, next));
            (slots, next)
        }
        (UnitState::Idle { content }, UnitShapeKind::Exclusive(k)) => {
            lemma_slots_lend_whole(slots, next, u, k);
            let post_slots = slots.insert(u, UnitSlot {
                region: reg,
                state: UnitState::Exclusive { owner: k, loan: next, content },
            });
            let post_next = (next + 1) as Generation;
            lemma_reachable_next(abstraction_of(slots, next), abstraction_of(post_slots, post_next));
            (post_slots, post_next)
        }
        (UnitState::Idle { .. }, UnitShapeKind::Shared(sh)) => {
            let (s1, n1) = lemma_slots_publish_from_idle(slots, next, u);
            assert(sh.disjoint(s1[u].state->shares.dom()));
            let (s2, n2) = lemma_slots_add_shares(s1, n1, u, sh);
            assert(s2[u].state->shares.dom() =~= sh);
            assert forall|x: ResourceId| #[trigger] slots.contains_key(x) && x != u implies
                s2[x] == slots[x]
            by {
                assert(s1.contains_key(x) && s1[x] == slots[x]);
            }
            assert forall|g: Generation| #[trigger] slot_has_loan(s2[u], g) implies
                slot_has_loan(slots[u], g) || next <= g
            by {
                let sk = choose|sk: ShareKey|
                    #[trigger] s2[u].state->shares.contains_key(sk) && s2[u].state->shares[sk] == g;
                assert(!s1[u].state->shares.contains_key(sk));
                assert(n1 <= g);
            }
            lemma_reachable_trans(
                abstraction_of(slots, next),
                abstraction_of(s1, n1),
                abstraction_of(s2, n2),
            );
            (s2, n2)
        }
        (UnitState::Exclusive { .. }, UnitShapeKind::Idle) => {
            lemma_slots_end_exclusive(slots, next, u, fenced_excl);
            let post_content = if fenced_excl { Value::Undefined } else { Value::Written };
            let post_slots = slots.insert(u, UnitSlot {
                region: reg,
                state: UnitState::Idle { content: post_content },
            });
            lemma_reachable_next(abstraction_of(slots, next), abstraction_of(post_slots, next));
            (post_slots, next)
        }
        (UnitState::Exclusive { owner: k1, .. }, UnitShapeKind::Exclusive(k2)) => {
            if k1 == k2 {
                lemma_reachable_refl(abstraction_of(slots, next));
                (slots, next)
            } else {
                lemma_slots_end_exclusive(slots, next, u, fenced_excl);
                let mid_content = if fenced_excl { Value::Undefined } else { Value::Written };
                let s1 = slots.insert(u, UnitSlot {
                    region: reg,
                    state: UnitState::Idle { content: mid_content },
                });
                lemma_slots_lend_whole(s1, next, u, k2);
                let s2 = s1.insert(u, UnitSlot {
                    region: reg,
                    state: UnitState::Exclusive { owner: k2, loan: next, content: mid_content },
                });
                let n2 = (next + 1) as Generation;
                lemma_reachable_next(abstraction_of(slots, next), abstraction_of(s1, next));
                lemma_reachable_next(abstraction_of(s1, next), abstraction_of(s2, n2));
                lemma_reachable_trans(
                    abstraction_of(slots, next),
                    abstraction_of(s1, next),
                    abstraction_of(s2, n2),
                );
                (s2, n2)
            }
        }
        (UnitState::Exclusive { .. }, UnitShapeKind::Shared(sh)) => {
            lemma_slots_end_exclusive(slots, next, u, false);
            let s1 = slots.insert(u, UnitSlot {
                region: reg,
                state: UnitState::Idle { content: Value::Written },
            });
            let (s2, n2) = lemma_slots_publish_from_idle(s1, next, u);
            assert(n2 == next);
            assert(sh.disjoint(s2[u].state->shares.dom()));
            let (s3, n3) = lemma_slots_add_shares(s2, n2, u, sh);
            assert(s3[u].state->shares.dom() =~= sh);
            assert forall|x: ResourceId| #[trigger] slots.contains_key(x) && x != u implies
                s3[x] == slots[x]
            by {
                assert(s1.contains_key(x) && s1[x] == slots[x]);
                assert(s2.contains_key(x) && s2[x] == s1[x]);
            }
            assert forall|g: Generation| #[trigger] slot_has_loan(s3[u], g) implies
                slot_has_loan(slots[u], g) || next <= g
            by {
                let sk = choose|sk: ShareKey|
                    #[trigger] s3[u].state->shares.contains_key(sk) && s3[u].state->shares[sk] == g;
                assert(!s2[u].state->shares.contains_key(sk));
                assert(n2 <= g);
            }
            lemma_reachable_next(abstraction_of(slots, next), abstraction_of(s1, next));
            lemma_reachable_trans(
                abstraction_of(slots, next),
                abstraction_of(s1, next),
                abstraction_of(s2, n2),
            );
            lemma_reachable_trans(
                abstraction_of(slots, next),
                abstraction_of(s2, n2),
                abstraction_of(s3, n3),
            );
            (s3, n3)
        }
        (UnitState::Shared { shares: s1 }, UnitShapeKind::Idle) => {
            lemma_slots_remove_shares(slots, next, u, s1.dom(), fenced_shares);
            let empty_sh: Map<ShareKey, Generation> = Map::empty();
            assert(s1.remove_keys(s1.dom()) =~= empty_sh);
            let st1 = slots.insert(u, UnitSlot {
                region: reg,
                state: UnitState::Shared { shares: empty_sh },
            });
            lemma_slots_reclaim(st1, next, u);
            let st2 = st1.insert(u, UnitSlot {
                region: reg,
                state: UnitState::Idle { content: Value::Named(u) },
            });
            lemma_reachable_next(abstraction_of(st1, next), abstraction_of(st2, next));
            lemma_reachable_trans(
                abstraction_of(slots, next),
                abstraction_of(st1, next),
                abstraction_of(st2, next),
            );
            (st2, next)
        }
        (UnitState::Shared { shares: s1 }, UnitShapeKind::Exclusive(k)) => {
            lemma_slots_remove_shares(slots, next, u, s1.dom(), fenced_shares);
            let empty_sh: Map<ShareKey, Generation> = Map::empty();
            assert(s1.remove_keys(s1.dom()) =~= empty_sh);
            let st1 = slots.insert(u, UnitSlot {
                region: reg,
                state: UnitState::Shared { shares: empty_sh },
            });
            lemma_slots_reclaim(st1, next, u);
            let st2 = st1.insert(u, UnitSlot {
                region: reg,
                state: UnitState::Idle { content: Value::Named(u) },
            });
            lemma_slots_lend_whole(st2, next, u, k);
            let st3 = st2.insert(u, UnitSlot {
                region: reg,
                state: UnitState::Exclusive { owner: k, loan: next, content: Value::Named(u) },
            });
            let n3 = (next + 1) as Generation;
            lemma_reachable_next(abstraction_of(st1, next), abstraction_of(st2, next));
            lemma_reachable_next(abstraction_of(st2, next), abstraction_of(st3, n3));
            lemma_reachable_trans(
                abstraction_of(slots, next),
                abstraction_of(st1, next),
                abstraction_of(st2, next),
            );
            lemma_reachable_trans(
                abstraction_of(slots, next),
                abstraction_of(st2, next),
                abstraction_of(st3, n3),
            );
            (st3, n3)
        }
        (UnitState::Shared { shares: s1 }, UnitShapeKind::Shared(s2)) => {
            let rem = s1.dom().difference(s2);
            let add = s2.difference(s1.dom());
            assert(rem.subset_of(s1.dom()));
            lemma_slots_remove_shares(slots, next, u, rem, fenced_shares);
            let kept = s1.remove_keys(rem);
            let st1 = slots.insert(u, UnitSlot {
                region: reg,
                state: UnitState::Shared { shares: kept },
            });
            assert(kept.dom() =~= s1.dom().intersect(s2));
            assert(add.disjoint(kept.dom()));
            assert(kept.dom().union(add) =~= s2);
            vstd::set_lib::lemma_set_disjoint_lens(kept.dom(), add);
            assert(kept.dom().len() + add.len() == s2.len());
            let (st2, n2) = lemma_slots_add_shares(st1, next, u, add);
            assert(st2[u].state->shares.dom() =~= s2);
            assert forall|x: ResourceId| #[trigger] slots.contains_key(x) && x != u implies
                st2[x] == slots[x]
            by {
                assert(st1.contains_key(x) && st1[x] == slots[x]);
            }
            assert forall|sk: ShareKey|
                #[trigger] s1.contains_key(sk) && s2.contains(sk)
            implies st2[u].state->shares[sk] == s1[sk] by {
                assert(kept.contains_key(sk) && kept[sk] == s1[sk]);
                assert(st2[u].state->shares[sk] == kept[sk]);
            }
            assert forall|g: Generation| #[trigger] slot_has_loan(st2[u], g) implies
                slot_has_loan(slots[u], g) || next <= g
            by {
                let sk = choose|sk: ShareKey|
                    #[trigger] st2[u].state->shares.contains_key(sk) && st2[u].state->shares[sk] == g;
                if kept.contains_key(sk) {
                    assert(s1.contains_key(sk) && s1[sk] == kept[sk]);
                    assert(st2[u].state->shares[sk] == kept[sk]);
                } else {
                    assert(next <= st2[u].state->shares[sk]);
                }
            }
            lemma_reachable_trans(
                abstraction_of(slots, next),
                abstraction_of(st1, next),
                abstraction_of(st2, n2),
            );
            (st2, n2)
        }
    }
}

/// Composite: updates every surviving unit in `todo` (`todo ⊆ slots.dom() ∩ target.dom()`).
proof fn lemma_slots_update_set(
    slots: Map<ResourceId, UnitSlot>,
    next: Generation,
    todo: Set<ResourceId>,
    target: Map<ResourceId, UnitShape>,
    fenced_excl: spec_fn(ResourceId) -> bool,
    fenced_shares: spec_fn(ResourceId, ShareKey) -> bool,
) -> (res: (Map<ResourceId, UnitSlot>, Generation))
    requires
        slots_inv(slots, next),
        todo.subset_of(slots.dom()),
        todo.subset_of(target.dom()),
        forall|u: ResourceId| #[trigger] todo.contains(u) ==>
            slots[u].region == target[u].region && shape_wf(target[u]),
        next + set_sum(todo, |u: ResourceId| slot_update_gens(slots[u], target[u])) <= u64::MAX,
    ensures
        ({
            let (post_slots, post_next) = res;
            &&& post_next == next + set_sum(todo, |u: ResourceId| slot_update_gens(slots[u], target[u]))
            &&& slots_inv(post_slots, post_next)
            &&& post_slots.dom() == slots.dom()
            &&& forall|x: ResourceId| #[trigger] slots.contains_key(x) && !todo.contains(x) ==>
                post_slots[x] == slots[x]
            &&& forall|u: ResourceId| #[trigger] todo.contains(u) ==>
                matches_shape(post_slots[u], target[u])
            &&& forall|u: ResourceId, sk: ShareKey|
                #[trigger] todo.contains(u)
                && slots[u].state is Shared
                && target[u].shape is Shared
                && #[trigger] slots[u].state->shares.contains_key(sk)
                && target[u].shape->Shared_0.contains(sk) ==>
                    post_slots[u].state is Shared
                    && post_slots[u].state->shares.contains_key(sk)
                    && post_slots[u].state->shares[sk] == slots[u].state->shares[sk]
            &&& forall|u: ResourceId, sk: ShareKey|
                #[trigger] todo.contains(u)
                && slots[u].state is Shared
                && target[u].shape is Shared
                && #[trigger] post_slots[u].state->shares.contains_key(sk)
                && !slots[u].state->shares.contains_key(sk) ==>
                    next <= post_slots[u].state->shares[sk]
            &&& forall|u: ResourceId|
                #[trigger] todo.contains(u)
                && slots[u].state is Shared
                && target[u].shape is Exclusive ==>
                    post_slots[u].state is Exclusive
                    && next <= post_slots[u].state->loan
            &&& forall|u: ResourceId|
                #[trigger] todo.contains(u)
                && slots[u].state is Exclusive
                && target[u].shape is Exclusive ==> {
                    &&& post_slots[u].state is Exclusive
                    &&& (slots[u].state->owner == target[u].shape->Exclusive_0 ==>
                            post_slots[u] == slots[u])
                    &&& (slots[u].state->owner != target[u].shape->Exclusive_0 ==>
                            next <= post_slots[u].state->loan)
                }
            &&& forall|x: ResourceId, g: Generation|
                #[trigger] post_slots.contains_key(x) && #[trigger] slot_has_loan(post_slots[x], g) ==>
                    (slots.contains_key(x) && slot_has_loan(slots[x], g)) || next <= g
            &&& model::reachable(abstraction_of(slots, next), abstraction_of(post_slots, post_next))
        }),
    decreases todo.len(),
{
    let f = |u: ResourceId| slot_update_gens(slots[u], target[u]);
    if todo.is_empty() {
        lemma_set_sum_empty(f);
        lemma_reachable_refl(abstraction_of(slots, next));
        (slots, next)
    } else {
        let u0 = todo.choose();
        let rest = todo.remove(u0);
        lemma_set_sum_remove(todo, u0, f);
        let (s1, n1) = lemma_slots_update_one(
            slots,
            next,
            u0,
            target[u0],
            fenced_excl(u0),
            fenced_shares,
        );
        let f1 = |u: ResourceId| slot_update_gens(s1[u], target[u]);
        assert forall|u: ResourceId| rest.contains(u) implies
            f1(u) == f(u) && s1[u].region == target[u].region && shape_wf(target[u])
        by {
            assert(u != u0 && s1[u] == slots[u]);
        }
        lemma_set_sum_eq(rest, rest, f1, f);
        let (s2, n2) = lemma_slots_update_set(s1, n1, rest, target, fenced_excl, fenced_shares);
        assert forall|u: ResourceId| #[trigger] todo.contains(u) implies
            matches_shape(s2[u], target[u])
        by {
            if u == u0 {
                assert(!rest.contains(u0) && s2[u0] == s1[u0]);
            }
        }
        assert forall|u: ResourceId, sk: ShareKey|
            #[trigger] todo.contains(u)
            && slots[u].state is Shared
            && target[u].shape is Shared
            && #[trigger] slots[u].state->shares.contains_key(sk)
            && target[u].shape->Shared_0.contains(sk)
        implies
            s2[u].state is Shared
            && s2[u].state->shares.contains_key(sk)
            && s2[u].state->shares[sk] == slots[u].state->shares[sk]
        by {
            if u == u0 {
                assert(!rest.contains(u0) && s2[u0] == s1[u0]);
            } else {
                assert(rest.contains(u) && s1[u] == slots[u]);
            }
        }
        assert forall|u: ResourceId, sk: ShareKey|
            #[trigger] todo.contains(u)
            && slots[u].state is Shared
            && target[u].shape is Shared
            && #[trigger] s2[u].state->shares.contains_key(sk)
            && !slots[u].state->shares.contains_key(sk)
        implies next <= s2[u].state->shares[sk] by {
            if u == u0 {
                assert(!rest.contains(u0) && s2[u0] == s1[u0]);
            } else {
                assert(rest.contains(u) && s1[u] == slots[u]);
                assert(n1 <= s2[u].state->shares[sk]);
            }
        }
        assert forall|u: ResourceId|
            #[trigger] todo.contains(u)
            && slots[u].state is Shared
            && target[u].shape is Exclusive
        implies s2[u].state is Exclusive && next <= s2[u].state->loan by {
            if u == u0 {
                assert(!rest.contains(u0) && s2[u0] == s1[u0]);
            } else {
                assert(rest.contains(u) && s1[u] == slots[u]);
                assert(n1 <= s2[u].state->loan);
            }
        }
        assert forall|u: ResourceId|
            #[trigger] todo.contains(u)
            && slots[u].state is Exclusive
            && target[u].shape is Exclusive
        implies {
            &&& s2[u].state is Exclusive
            &&& (slots[u].state->owner == target[u].shape->Exclusive_0 ==> s2[u] == slots[u])
            &&& (slots[u].state->owner != target[u].shape->Exclusive_0 ==> next <= s2[u].state->loan)
        } by {
            if u == u0 {
                assert(!rest.contains(u0) && s2[u0] == s1[u0]);
            } else {
                assert(rest.contains(u) && s1[u] == slots[u]);
                if slots[u].state->owner != target[u].shape->Exclusive_0 {
                    assert(n1 <= s2[u].state->loan);
                }
            }
        }
        assert forall|x: ResourceId, g: Generation|
            #[trigger] s2.contains_key(x) && #[trigger] slot_has_loan(s2[x], g)
        implies (slots.contains_key(x) && slot_has_loan(slots[x], g)) || next <= g by {
            if n1 <= g {
                assert(next <= g);
            } else {
                assert(s1.contains_key(x) && slot_has_loan(s1[x], g));
                if x == u0 {
                    assert(slot_has_loan(slots[u0], g) || next <= g);
                } else {
                    assert(s1[x] == slots[x]);
                }
            }
        }
        lemma_reachable_trans(
            abstraction_of(slots, next),
            abstraction_of(s1, n1),
            abstraction_of(s2, n2),
        );
        (s2, n2)
    }
}

/// Composite: draws and initializes every fresh unit in `added` (`added ∩ slots.dom() == ∅`)
/// directly to its target shape (`Idle`, `Exclusive`, or `Shared`).
proof fn lemma_slots_draw_and_init_set(
    slots: Map<ResourceId, UnitSlot>,
    next: Generation,
    added: Set<ResourceId>,
    target: Map<ResourceId, UnitShape>,
) -> (res: (Map<ResourceId, UnitSlot>, Generation))
    requires
        slots_inv(slots, next),
        added.disjoint(slots.dom()),
        added.subset_of(target.dom()),
        slots.dom().len() + added.len() <= u64::MAX,
        forall|u: ResourceId| #[trigger] added.contains(u) ==> shape_wf(target[u]),
        next + set_sum(added, |u: ResourceId| slot_add_gens(target[u])) <= u64::MAX,
    ensures
        ({
            let (post_slots, post_next) = res;
            &&& post_next == next + set_sum(added, |u: ResourceId| slot_add_gens(target[u]))
            &&& slots_inv(post_slots, post_next)
            &&& post_slots.dom() == slots.dom().union(added)
            &&& forall|x: ResourceId| #[trigger] slots.contains_key(x) ==> post_slots[x] == slots[x]
            &&& forall|u: ResourceId| #[trigger] added.contains(u) ==> matches_shape(post_slots[u], target[u])
            &&& forall|x: ResourceId, g: Generation|
                #[trigger] post_slots.contains_key(x) && #[trigger] slot_has_loan(post_slots[x], g) ==>
                    (slots.contains_key(x) && slot_has_loan(slots[x], g)) || next <= g
            &&& model::reachable(abstraction_of(slots, next), abstraction_of(post_slots, post_next))
        }),
    decreases added.len(),
{
    let f = |u: ResourceId| slot_add_gens(target[u]);
    if added.is_empty() {
        lemma_set_sum_empty(f);
        assert(slots.dom().union(added) =~= slots.dom());
        lemma_reachable_refl(abstraction_of(slots, next));
        (slots, next)
    } else {
        let u0 = added.choose();
        let rest = added.remove(u0);
        lemma_set_sum_remove(added, u0, f);
        assert(!slots.contains_key(u0));
        lemma_slots_draw(slots, next, u0, target[u0].region);
        let s1 = slots.insert(u0, UnitSlot {
            region: target[u0].region,
            state: UnitState::Idle { content: Value::Undefined },
        });
        assert(slot_update_gens(s1[u0], target[u0]) == slot_add_gens(target[u0]));
        let (s2, n2) = lemma_slots_update_one(
            s1,
            next,
            u0,
            target[u0],
            false,
            |_u: ResourceId, _sk: ShareKey| false,
        );
        assert(s2.dom() =~= slots.dom().insert(u0));
        assert(s2.contains_key(u0));
        assert(rest.disjoint(s2.dom()));
        let (s3, n3) = lemma_slots_draw_and_init_set(s2, n2, rest, target);
        assert(s3.dom() =~= slots.dom().union(added));
        assert forall|x: ResourceId| #[trigger] slots.contains_key(x) implies s3[x] == slots[x] by {
            assert(x != u0);
            assert(s1.contains_key(x) && s1[x] == slots[x]);
            assert(s2.contains_key(x) && s2[x] == s1[x]);
        }
        assert forall|u: ResourceId| #[trigger] added.contains(u) implies matches_shape(s3[u], target[u]) by {
            if u == u0 {
                assert(s2.contains_key(u0));
                assert(s3[u0] == s2[u0]);
            }
        }
        assert forall|x: ResourceId, g: Generation|
            #[trigger] s3.contains_key(x) && #[trigger] slot_has_loan(s3[x], g)
        implies (slots.contains_key(x) && slot_has_loan(slots[x], g)) || next <= g by {
            if n2 <= g {
                assert(next <= g);
            } else {
                assert(s2.contains_key(x) && slot_has_loan(s2[x], g));
                if x == u0 {
                    assert(!slot_has_loan(s1[u0], g));
                    assert(next <= g);
                } else {
                    assert(slots.contains_key(x) && s2[x] == slots[x]);
                }
            }
        }
        lemma_reachable_next(abstraction_of(slots, next), abstraction_of(s1, next));
        lemma_reachable_trans(
            abstraction_of(slots, next),
            abstraction_of(s1, next),
            abstraction_of(s2, n2),
        );
        lemma_reachable_trans(
            abstraction_of(slots, next),
            abstraction_of(s2, n2),
            abstraction_of(s3, n3),
        );
        (s3, n3)
    }
}

/// **General Layer-1 simulation theorem**:
/// Transitions any valid `(slots, next)` to a new valid `(post_slots, post_next)` matching
/// `target` in three phases:
/// 1. Drop removed units (`slots.dom() \ target.dom()`), consuming 0 generations;
/// 2. Update surviving units (`slots.dom() ∩ target.dom()`), preserving kept share generations;
/// 3. Draw and initialize fresh units (`target.dom() \ slots.dom()`).
proof fn lemma_slots_transition(
    slots: Map<ResourceId, UnitSlot>,
    next: Generation,
    target: Map<ResourceId, UnitShape>,
    fenced_excl: spec_fn(ResourceId) -> bool,
    fenced_shares: spec_fn(ResourceId, ShareKey) -> bool,
) -> (res: (Map<ResourceId, UnitSlot>, Generation))
    requires
        slots_inv(slots, next),
        target.dom().len() <= u64::MAX,
        forall|u: ResourceId| #[trigger] target.contains_key(u) ==> shape_wf(target[u]),
        forall|u: ResourceId| #[trigger] slots.contains_key(u) && #[trigger] target.contains_key(u) ==>
            slots[u].region == target[u].region,
        next + total_transition_gens(slots, target) <= u64::MAX,
    ensures
        ({
            let (post_slots, post_next) = res;
            &&& post_next == next + total_transition_gens(slots, target)
            &&& slots_inv(post_slots, post_next)
            &&& matches_all(post_slots, target)
            &&& forall|u: ResourceId, sk: ShareKey|
                #[trigger] slots.contains_key(u)
                && target.contains_key(u)
                && slots[u].state is Shared
                && target[u].shape is Shared
                && #[trigger] slots[u].state->shares.contains_key(sk)
                && target[u].shape->Shared_0.contains(sk) ==>
                    post_slots[u].state is Shared
                    && post_slots[u].state->shares.contains_key(sk)
                    && post_slots[u].state->shares[sk] == slots[u].state->shares[sk]
            &&& forall|u: ResourceId, sk: ShareKey|
                #[trigger] slots.contains_key(u)
                && target.contains_key(u)
                && slots[u].state is Shared
                && target[u].shape is Shared
                && #[trigger] post_slots[u].state->shares.contains_key(sk)
                && !slots[u].state->shares.contains_key(sk) ==>
                    next <= post_slots[u].state->shares[sk]
            &&& forall|u: ResourceId|
                #[trigger] slots.contains_key(u)
                && target.contains_key(u)
                && slots[u].state is Shared
                && target[u].shape is Exclusive ==>
                    post_slots[u].state is Exclusive
                    && next <= post_slots[u].state->loan
            &&& forall|u: ResourceId|
                #[trigger] slots.contains_key(u)
                && target.contains_key(u)
                && slots[u].state is Exclusive
                && target[u].shape is Exclusive ==> {
                    &&& post_slots[u].state is Exclusive
                    &&& (slots[u].state->owner == target[u].shape->Exclusive_0 ==>
                            post_slots[u] == slots[u])
                    &&& (slots[u].state->owner != target[u].shape->Exclusive_0 ==>
                            next <= post_slots[u].state->loan)
                }
            &&& forall|x: ResourceId, g: Generation|
                #[trigger] post_slots.contains_key(x) && #[trigger] slot_has_loan(post_slots[x], g) ==>
                    (slots.contains_key(x) && slot_has_loan(slots[x], g)) || next <= g
            &&& model::reachable(abstraction_of(slots, next), abstraction_of(post_slots, post_next))
        }),
{
    let removed = slots.dom().difference(target.dom());
    let kept = slots.dom().intersect(target.dom());
    let added = target.dom().difference(slots.dom());

    // Phase 1: drop removed units.
    lemma_slots_drop_set(slots, next, removed, fenced_excl, fenced_shares);
    let s1 = slots.remove_keys(removed);
    assert(s1.dom() =~= kept);
    let f0 = |u: ResourceId| slot_update_gens(slots[u], target[u]);
    let f1 = |u: ResourceId| slot_update_gens(s1[u], target[u]);
    assert forall|u: ResourceId| kept.contains(u) implies
        f1(u) == f0(u) && s1[u].region == target[u].region && shape_wf(target[u])
    by {
        assert(s1[u] == slots[u]);
    }
    lemma_set_sum_eq(kept, kept, f1, f0);

    // Phase 2: update surviving units.
    let (s2, n2) = lemma_slots_update_set(s1, next, kept, target, fenced_excl, fenced_shares);
    assert(s2.dom() =~= kept);
    lemma_reachable_trans(
        abstraction_of(slots, next),
        abstraction_of(s1, next),
        abstraction_of(s2, n2),
    );

    // Phase 3: draw and initialize fresh units.
    assert(added.disjoint(s2.dom()));
    assert(s2.dom().union(added) =~= target.dom());
    vstd::set_lib::lemma_set_disjoint_lens(s2.dom(), added);
    assert(s2.dom().len() + added.len() == target.dom().len());
    let (s3, n3) = lemma_slots_draw_and_init_set(s2, n2, added, target);
    assert(s3.dom() =~= target.dom());
    assert forall|u: ResourceId| #[trigger] s3.contains_key(u) implies matches_shape(s3[u], target[u]) by {
        if !added.contains(u) {
            assert(kept.contains(u));
            assert(s3[u] == s2[u]);
        }
    }
    assert forall|u: ResourceId, sk: ShareKey|
        #[trigger] slots.contains_key(u)
        && target.contains_key(u)
        && slots[u].state is Shared
        && target[u].shape is Shared
        && #[trigger] slots[u].state->shares.contains_key(sk)
        && target[u].shape->Shared_0.contains(sk)
    implies
        s3[u].state is Shared
        && s3[u].state->shares.contains_key(sk)
        && s3[u].state->shares[sk] == slots[u].state->shares[sk]
    by {
        assert(kept.contains(u));
        assert(s1[u] == slots[u]);
        assert(s2.contains_key(u));
        assert(s3[u] == s2[u]);
    }
    assert forall|u: ResourceId, sk: ShareKey|
        #[trigger] slots.contains_key(u)
        && target.contains_key(u)
        && slots[u].state is Shared
        && target[u].shape is Shared
        && #[trigger] s3[u].state->shares.contains_key(sk)
        && !slots[u].state->shares.contains_key(sk)
    implies next <= s3[u].state->shares[sk] by {
        assert(kept.contains(u));
        assert(s1[u] == slots[u]);
        assert(s2.contains_key(u));
        assert(s3[u] == s2[u]);
    }
    assert forall|u: ResourceId|
        #[trigger] slots.contains_key(u)
        && target.contains_key(u)
        && slots[u].state is Shared
        && target[u].shape is Exclusive
    implies s3[u].state is Exclusive && next <= s3[u].state->loan by {
        assert(kept.contains(u));
        assert(s1[u] == slots[u]);
        assert(s2.contains_key(u));
        assert(s3[u] == s2[u]);
    }
    assert forall|u: ResourceId|
        #[trigger] slots.contains_key(u)
        && target.contains_key(u)
        && slots[u].state is Exclusive
        && target[u].shape is Exclusive
    implies {
        &&& s3[u].state is Exclusive
        &&& (slots[u].state->owner == target[u].shape->Exclusive_0 ==> s3[u] == slots[u])
        &&& (slots[u].state->owner != target[u].shape->Exclusive_0 ==> next <= s3[u].state->loan)
    } by {
        assert(kept.contains(u));
        assert(s1[u] == slots[u]);
        assert(s2.contains_key(u));
        assert(s3[u] == s2[u]);
    }
    assert forall|x: ResourceId, g: Generation|
        #[trigger] s3.contains_key(x) && #[trigger] slot_has_loan(s3[x], g)
    implies (slots.contains_key(x) && slot_has_loan(slots[x], g)) || next <= g by {
        if n2 <= g {
            assert(next <= g);
        } else {
            assert(s2.contains_key(x) && slot_has_loan(s2[x], g));
            assert(s1.contains_key(x) && s1[x] == slots[x]);
        }
    }
    lemma_reachable_trans(
        abstraction_of(slots, next),
        abstraction_of(s2, n2),
        abstraction_of(s3, n3),
    );
    (s3, n3)
}

// ===========================================================================
// 2. Layer 2: Concrete BufferPool -> UnitShape map + PoolLedger
// ===========================================================================

// ---------------------------------------------------------------------------
// 2a. Physical unit sets directly from `BufferPool::store.blocks`
// ---------------------------------------------------------------------------

/// Finite set of encoded physical unit [`ResourceId`]s covered by one [`Run`].
pub(crate) open spec fn run_units(run: Run) -> Set<ResourceId> {
    Set::<u64>::range(run.first as u64, (run.first as u64 + run.count as u64) as u64)
        .map(|u: u64| unit_id(run.region, u as u32))
}

/// Finite set of encoded physical unit [`ResourceId`]s covered by a run sequence.
pub(crate) open spec fn runs_units(runs: Seq<Run>) -> Set<ResourceId>
    decreases runs.len(),
{
    if runs.len() == 0 {
        Set::empty()
    } else {
        runs_units(runs.drop_last()).union(run_units(runs.last()))
    }
}

/// Finite set of encoded physical unit [`ResourceId`]s held by all live blocks in `blocks`.
pub(crate) open spec fn blocks_units(blocks: Seq<Option<Block>>) -> Set<ResourceId>
    decreases blocks.len(),
{
    if blocks.len() == 0 {
        Set::empty()
    } else {
        let prev = blocks_units(blocks.drop_last());
        match blocks.last() {
            Some(b) => prev.union(runs_units(b.runs@)),
            None => prev,
        }
    }
}

/// All live physical unit [`ResourceId`]s currently held by concrete [`BufferPool`] `p`.
pub open(crate) spec fn pool_units(p: BufferPool) -> Set<ResourceId> {
    blocks_units(p.store.blocks@)
}

/// Whether unit `u` of region `r` is currently a non-free member unit in `p`.
pub open(crate) spec fn region_unit_held(p: BufferPool, r: int, u: u32) -> bool {
    0 <= r < p.topology.regions@.len()
        && p.topology.regions@[r].member_set().contains(u as int)
        && !p.topology.regions@[r].free_set().contains(u as int)
}

/// Whether unit `u` of region `r` is currently free or outside (withdrawn) in `p`.
pub open(crate) spec fn region_unit_unheld(p: BufferPool, r: int, u: u32) -> bool {
    0 <= r < p.topology.regions@.len()
        && (p.topology.regions@[r].free_set().contains(u as int)
            || p.topology.regions@[r].outside_set().contains(u as int))
}

/// Exact membership of [`run_units`] for a well-formed run (`first + count <= u32::MAX`).
proof fn lemma_run_units_membership(run: Run, obj: ResourceId)
    requires
        run.end_spec() <= u32::MAX as int,
    ensures
        run_units(run).contains(obj) <==> (
            unit_region(obj) == run.region
            && run.unit_set().contains(unit_index(obj) as int)
            && obj == unit_id(unit_region(obj), unit_index(obj))
        ),
{
    broadcast use vstd::set_lib::range_set_properties;
    let rng = Set::<u64>::range(run.first as u64, (run.first as u64 + run.count as u64) as u64);
    if run_units(run).contains(obj) {
        let u = choose|u: u64| rng.contains(u) && obj == unit_id(run.region, u as u32);
        assert(run.first as u64 <= u < run.first as u64 + run.count as u64);
        lemma_unit_id_roundtrip(run.region, u as u32);
        assert(unit_region(obj) == run.region);
        assert(unit_index(obj) == u as u32);
        assert(run.unit_set().contains(unit_index(obj) as int));
        assert(obj == unit_id(unit_region(obj), unit_index(obj)));
    }
    if unit_region(obj) == run.region
        && run.unit_set().contains(unit_index(obj) as int)
        && obj == unit_id(unit_region(obj), unit_index(obj))
    {
        let u = unit_index(obj) as u64;
        assert(rng.contains(u));
        assert(unit_id(run.region, u as u32) == obj);
    }
}

/// Exact membership of [`runs_units`] relative to [`runs_hold_unit`].
proof fn lemma_runs_units_membership(runs: Seq<Run>, obj: ResourceId)
    requires
        forall|k: int| 0 <= k < runs.len() ==> (#[trigger] runs[k]).end_spec() <= u32::MAX as int,
    ensures
        runs_units(runs).contains(obj) <==> (
            runs_hold_unit(runs, unit_region(obj), unit_index(obj) as int)
            && obj == unit_id(unit_region(obj), unit_index(obj))
        ),
    decreases runs.len(),
{
    if runs.len() == 0 {
        assert(!runs_hold_unit(runs, unit_region(obj), unit_index(obj) as int));
    } else {
        let prefix = runs.drop_last();
        let last = runs.last();
        let last_idx = runs.len() - 1;
        assert(last == runs[last_idx]);
        assert forall|k: int| 0 <= k < prefix.len() implies (#[trigger] prefix[k]).end_spec() <= u32::MAX as int by {
            assert(prefix[k] == runs[k]);
        }
        lemma_runs_units_membership(prefix, obj);
        lemma_run_units_membership(last, obj);
        if runs_units(runs).contains(obj) {
            if runs_units(prefix).contains(obj) {
                let k = choose|k: int|
                    0 <= k < prefix.len()
                    && (#[trigger] prefix[k]).region == unit_region(obj)
                    && prefix[k].unit_set().contains(unit_index(obj) as int);
                assert(runs[k] == prefix[k]);
                assert(runs_hold_unit(runs, unit_region(obj), unit_index(obj) as int));
            } else {
                assert(run_units(last).contains(obj));
                assert(runs[last_idx] == last);
                assert(runs_hold_unit(runs, unit_region(obj), unit_index(obj) as int));
            }
        }
        if runs_hold_unit(runs, unit_region(obj), unit_index(obj) as int)
            && obj == unit_id(unit_region(obj), unit_index(obj))
        {
            let k = choose|k: int|
                0 <= k < runs.len()
                && (#[trigger] runs[k]).region == unit_region(obj)
                && runs[k].unit_set().contains(unit_index(obj) as int);
            if k < prefix.len() {
                assert(prefix[k] == runs[k]);
                assert(runs_hold_unit(prefix, unit_region(obj), unit_index(obj) as int));
                assert(runs_units(prefix).contains(obj));
            } else {
                assert(k == last_idx);
                assert(run_units(last).contains(obj));
            }
        }
    }
}

/// Exact membership of [`blocks_units`] across all live blocks in `blocks`.
proof fn lemma_blocks_units_membership(
    blocks: Seq<Option<Block>>,
    regions: Seq<super::region::Region>,
    obj: ResourceId,
)
    requires
        forall|bid: int| 0 <= bid < blocks.len() && (#[trigger] blocks[bid]).is_some() ==>
            blocks[bid].unwrap().wf(regions),
    ensures
        blocks_units(blocks).contains(obj) <==> (
            obj == unit_id(unit_region(obj), unit_index(obj))
            && exists|bid: int|
                0 <= bid < blocks.len()
                && (#[trigger] blocks[bid]).is_some()
                && runs_hold_unit(blocks[bid].unwrap().runs@, unit_region(obj), unit_index(obj) as int)
        ),
    decreases blocks.len(),
{
    if blocks.len() == 0 {
    } else {
        let prefix = blocks.drop_last();
        let last_idx = blocks.len() - 1;
        assert(blocks.last() == blocks[last_idx]);
        assert forall|bid: int| 0 <= bid < prefix.len() && (#[trigger] prefix[bid]).is_some()
            implies prefix[bid].unwrap().wf(regions)
        by {
            assert(prefix[bid] == blocks[bid]);
        }
        lemma_blocks_units_membership(prefix, regions, obj);
        match blocks.last() {
            Some(b) => {
                assert(b.wf(regions));
                assert forall|k: int| 0 <= k < b.runs@.len() implies (#[trigger] b.runs@[k]).end_spec() <= u32::MAX as int by {
                    let run = b.runs@[k];
                    assert(run.wf(
                        run.region,
                        regions[run.region as int].span_spec().0,
                        regions[run.region as int].span_spec().1,
                    ));
                }
                lemma_runs_units_membership(b.runs@, obj);
                if blocks_units(blocks).contains(obj) {
                    if blocks_units(prefix).contains(obj) {
                        let bid = choose|bid: int|
                            0 <= bid < prefix.len()
                            && (#[trigger] prefix[bid]).is_some()
                            && runs_hold_unit(prefix[bid].unwrap().runs@, unit_region(obj), unit_index(obj) as int);
                        assert(blocks[bid] == prefix[bid]);
                    } else {
                        assert(runs_units(b.runs@).contains(obj));
                        assert(blocks[last_idx].is_some() && blocks[last_idx].unwrap() == b);
                    }
                }
                if obj == unit_id(unit_region(obj), unit_index(obj))
                    && exists|bid: int|
                        0 <= bid < blocks.len()
                        && (#[trigger] blocks[bid]).is_some()
                        && runs_hold_unit(blocks[bid].unwrap().runs@, unit_region(obj), unit_index(obj) as int)
                {
                    let bid = choose|bid: int|
                        0 <= bid < blocks.len()
                        && (#[trigger] blocks[bid]).is_some()
                        && runs_hold_unit(blocks[bid].unwrap().runs@, unit_region(obj), unit_index(obj) as int);
                    if bid < prefix.len() {
                        assert(prefix[bid] == blocks[bid]);
                        assert(blocks_units(prefix).contains(obj));
                    } else {
                        assert(bid == last_idx);
                        assert(blocks[bid].unwrap() == b);
                        assert(runs_units(b.runs@).contains(obj));
                    }
                }
            }
            None => {
                if blocks_units(blocks).contains(obj) {
                    let bid = choose|bid: int|
                        0 <= bid < prefix.len()
                        && (#[trigger] prefix[bid]).is_some()
                        && runs_hold_unit(prefix[bid].unwrap().runs@, unit_region(obj), unit_index(obj) as int);
                    assert(blocks[bid] == prefix[bid]);
                }
                if obj == unit_id(unit_region(obj), unit_index(obj))
                    && exists|bid: int|
                        0 <= bid < blocks.len()
                        && (#[trigger] blocks[bid]).is_some()
                        && runs_hold_unit(blocks[bid].unwrap().runs@, unit_region(obj), unit_index(obj) as int)
                {
                    let bid = choose|bid: int|
                        0 <= bid < blocks.len()
                        && (#[trigger] blocks[bid]).is_some()
                        && runs_hold_unit(blocks[bid].unwrap().runs@, unit_region(obj), unit_index(obj) as int);
                    assert(bid < last_idx);
                    assert(prefix[bid] == blocks[bid]);
                    assert(blocks_units(prefix).contains(obj));
                }
            }
        }
    }
}

/// The unique live [`BlockId`] owning physical unit `obj` in `p` (unique under `blocks_disjoint`).
pub open(crate) spec fn block_of_unit(p: BufferPool, obj: ResourceId) -> BlockId {
    (choose|bid: int|
        0 <= bid < p.store.blocks@.len()
        && (#[trigger] p.store.blocks@[bid]).is_some()
        && runs_hold_unit(p.store.blocks@[bid].unwrap().runs@, unit_region(obj), unit_index(obj) as int)
    ) as BlockId
}

/// Structural characterization of [`pool_units`] and [`block_of_unit`] directly from `p.safe_inv()`:
/// - Every `obj` in `pool_units(p)` belongs to a unique live block `bid = block_of_unit(p, obj)`,
///   lies in a valid region `r < p.topology.regions@.len() <= 255`, lies in `member_set()` and
///   outside `free_set()` / `outside_set()`.
/// - Conversely, every non-free member unit `(r, u)` of every region lies in `pool_units(p)`.
/// - `pool_units(p).len() <= UNIT_ID_BOUND <= u64::MAX`.
pub(crate) proof fn lemma_pool_units_facts(p: BufferPool)
    requires
        p.safe_inv(),
    ensures
        pool_units(p).len() <= UNIT_ID_BOUND,
        pool_units(p).len() <= u64::MAX,
        forall|obj: ResourceId| #[trigger] pool_units(p).contains(obj) ==> {
            let r = unit_region(obj);
            let u = unit_index(obj);
            let bid = block_of_unit(p, obj);
            &&& obj == unit_id(r, u)
            &&& (r as int) < p.topology.regions@.len()
            &&& (bid as int) < p.store.blocks@.len()
            &&& p.store.blocks@[bid as int].is_some()
            &&& runs_hold_unit(p.store.blocks@[bid as int].unwrap().runs@, r, u as int)
            &&& p.topology.regions@[r as int].member_set().contains(u as int)
            &&& !p.topology.regions@[r as int].free_set().contains(u as int)
            &&& !p.topology.regions@[r as int].outside_set().contains(u as int)
        },
        forall|bid: int, k: int, u: u32|
            0 <= bid < p.store.blocks@.len()
            && p.store.blocks@[bid].is_some()
            && 0 <= k < p.store.blocks@[bid].unwrap().runs@.len()
            && #[trigger] p.store.blocks@[bid].unwrap().runs@[k].unit_set().contains(u as int)
        ==> {
            let r = p.store.blocks@[bid].unwrap().runs@[k].region;
            let obj = unit_id(r, u);
            &&& pool_units(p).contains(obj)
            &&& block_of_unit(p, obj) == bid as BlockId
        },
        forall|r: int, u: u32|
            0 <= r < p.topology.regions@.len()
            && (#[trigger] p.topology.regions@[r].member_set().contains(u as int))
            && !p.topology.regions@[r].free_set().contains(u as int)
        ==> pool_units(p).contains(unit_id(r as u8, u)),
{
    broadcast use vstd::set_lib::range_set_properties;
    vstd::std_specs::vec::axiom_spec_len(&p.store.blocks);
    let blocks = p.store.blocks@;
    let regions = p.topology.regions@;
    assert(p.store.blocks@.len() <= usize::MAX);

    assert forall|obj: ResourceId| #[trigger] pool_units(p).contains(obj) implies {
        let r = unit_region(obj);
        let u = unit_index(obj);
        let bid = block_of_unit(p, obj);
        &&& obj == unit_id(r, u)
        &&& obj < UNIT_ID_BOUND
        &&& (r as int) < regions.len()
        &&& (bid as int) < blocks.len()
        &&& blocks[bid as int].is_some()
        &&& runs_hold_unit(blocks[bid as int].unwrap().runs@, r, u as int)
        &&& regions[r as int].member_set().contains(u as int)
        &&& !regions[r as int].free_set().contains(u as int)
        &&& !regions[r as int].outside_set().contains(u as int)
    } by {
        lemma_blocks_units_membership(blocks, regions, obj);
        let r = unit_region(obj);
        let u = unit_index(obj);
        lemma_unit_id_roundtrip(r, u);
        assert(exists|bid: int|
            0 <= bid < p.store.blocks@.len()
            && (#[trigger] p.store.blocks@[bid]).is_some()
            && runs_hold_unit(p.store.blocks@[bid].unwrap().runs@, r, u as int)
        );
        let bid_int = choose|bid: int|
            0 <= bid < p.store.blocks@.len()
            && (#[trigger] p.store.blocks@[bid]).is_some()
            && runs_hold_unit(p.store.blocks@[bid].unwrap().runs@, r, u as int);
        assert(0 <= bid_int <= usize::MAX);
        assert(block_of_unit(p, obj) == bid_int as BlockId);
        let b = blocks[bid_int].unwrap();
        assert(b.wf(regions));
        let k = choose|k: int|
            0 <= k < b.runs@.len()
            && (#[trigger] b.runs@[k]).region == r
            && b.runs@[k].unit_set().contains(u as int);
        let run = b.runs@[k];
        assert((r as int) < regions.len());
        assert(run.wf(r, regions[r as int].span_spec().0, regions[r as int].span_spec().1));
        assert(regions[r as int].span_set().contains(u as int));
        assert(regions[r as int].free_set().disjoint(run.unit_set()));
        assert(regions[r as int].outside_set().disjoint(run.unit_set()));
        assert(!regions[r as int].free_set().contains(u as int));
        assert(!regions[r as int].outside_set().contains(u as int));
        assert(regions[r as int].member_set().contains(u as int));
    }

    assert(pool_units(p).subset_of(Set::<ResourceId>::range(0, UNIT_ID_BOUND)));
    vstd::set_lib::lemma_len_subset(pool_units(p), Set::<ResourceId>::range(0, UNIT_ID_BOUND));

    assert forall|bid: int, k: int, u: u32|
        0 <= bid < blocks.len()
        && blocks[bid].is_some()
        && 0 <= k < blocks[bid].unwrap().runs@.len()
        && #[trigger] blocks[bid].unwrap().runs@[k].unit_set().contains(u as int)
    implies {
        let r = blocks[bid].unwrap().runs@[k].region;
        let obj = unit_id(r, u);
        &&& pool_units(p).contains(obj)
        &&& block_of_unit(p, obj) == bid as BlockId
    } by {
        assert(0 <= bid <= usize::MAX);
        let r = blocks[bid].unwrap().runs@[k].region;
        let obj = unit_id(r, u);
        lemma_unit_id_roundtrip(r, u);
        assert(runs_hold_unit(blocks[bid].unwrap().runs@, r, u as int));
        lemma_blocks_units_membership(blocks, regions, obj);
        assert(pool_units(p).contains(obj));
        let b2 = block_of_unit(p, obj) as int;
        if b2 != bid {
            let k2 = choose|k2: int|
                0 <= k2 < blocks[b2].unwrap().runs@.len()
                && (#[trigger] blocks[b2].unwrap().runs@[k2]).region == r
                && blocks[b2].unwrap().runs@[k2].unit_set().contains(u as int);
            assert(blocks_disjoint(blocks));
            assert(blocks[bid].unwrap().runs@[k].unit_set().disjoint(
                blocks[b2].unwrap().runs@[k2].unit_set(),
            ));
            assert(false);
        }
    }

    assert forall|r: int, u: u32|
        0 <= r < regions.len()
        && (#[trigger] regions[r].member_set().contains(u as int))
        && !regions[r].free_set().contains(u as int)
    implies pool_units(p).contains(unit_id(r as u8, u)) by {
        assert(regions_covered(regions, blocks));
        assert(!runs_hold_unit(Seq::empty(), r as u8, u as int));
        let bid = choose|bid: int|
            0 <= bid < blocks.len()
            && (#[trigger] blocks[bid]).is_some()
            && runs_hold_unit(blocks[bid].unwrap().runs@, r as u8, u as int);
        let obj = unit_id(r as u8, u);
        lemma_unit_id_roundtrip(r as u8, u);
        lemma_blocks_units_membership(blocks, regions, obj);
    }
}

// ---------------------------------------------------------------------------
// 2b. Direct concrete holder & role classification of every live block
// ---------------------------------------------------------------------------

/// Owners holding `bid` (slot, private, or shared).
pub open(crate) spec fn block_owner_shares(p: BufferPool, bid: BlockId) -> Set<ShareKey> {
    p.workload.owners.dom_spec()
        .filter(|k: (ClientId, OwnerId)| owner_refs(p.workload.owners.map_view()[k], bid) > 0)
        .map(|k: (ClientId, OwnerId)| ShareKey::Owner(k.0, k.1))
}

/// Worker groups holding `bid` in pending `Deferred` work (`Release`, `Commit`, `Replicate`)
/// waiting on device batch completion.
pub open(crate) spec fn block_deferred_shares(p: BufferPool, bid: BlockId) -> Set<ShareKey> {
    p.workload.groups.dom_spec()
        .filter(|k: (ClientId, GroupId)| group_refs(p.workload.groups.map_view()[k], bid) > 0)
        .map(|k: (ClientId, GroupId)| ShareKey::Deferred(k.0, k.1))
}

/// KV-program host-copy holds holding `bid`.
pub open(crate) spec fn block_host_hold_shares(p: BufferPool, bid: BlockId) -> Set<ShareKey> {
    p.store.holds.dom_spec()
        .filter(|h: u64| bid_seq_count(p.store.holds.map_view()[h]@, bid) > 0)
        .map(|h: u64| ShareKey::HostHold(h))
}

/// In-flight copy tasks holding `bid` (reads or writes).
pub open(crate) spec fn block_copy_shares(p: BufferPool, bid: BlockId) -> Set<ShareKey> {
    p.workload.copies.dom_spec()
        .filter(|t: (QueueId, RequestId)| copy_list_refs(p.workload.copies.map_view()[t]@, bid) > 0)
        .map(|t: (QueueId, RequestId)| ShareKey::CopyTask(t.0, t.1))
}

/// In-flight arena placements referencing `bid`.
pub open(crate) spec fn block_placing_shares(p: BufferPool, bid: BlockId) -> Set<ShareKey> {
    p.paging.placing.dom_spec()
        .filter(|k: u64| placing_refs(p.paging.placing.map_view()[k], bid) > 0)
        .map(|k: u64| ShareKey::Placing(k))
}

/// Cross-host remote borrows holding `bid` (both active `peer < REVOKING` and revoking
/// `peer >= REVOKING`, normalized under [`borrow_peer`]).
pub open(crate) spec fn block_borrow_shares(p: BufferPool, bid: BlockId) -> Set<ShareKey> {
    p.handoffs.borrows.dom_spec()
        .filter(|k: (u64, ClientId, OwnerId)| bid_seq_count(p.handoffs.borrows.map_view()[k]@, bid) > 0)
        .map(|k: (u64, ClientId, OwnerId)| ShareKey::CrossHostBorrow(borrow_peer(k.0), k.1, k.2))
}

/// All share holder keys currently holding `bid` in `p`.
pub open spec fn block_shares(p: BufferPool, bid: BlockId) -> Set<ShareKey> {
    block_owner_shares(p, bid)
        .union(block_deferred_shares(p, bid))
        .union(block_host_hold_shares(p, bid))
        .union(block_copy_shares(p, bid))
        .union(block_placing_shares(p, bid))
        .union(block_borrow_shares(p, bid))
}

/// Total entries across the six holder tables that contribute to [`block_shares`].
pub open(crate) spec fn total_holder_entries(p: BufferPool) -> nat {
    p.workload.owners.dom_spec().len()
        + p.workload.groups.dom_spec().len()
        + p.store.holds.dom_spec().len()
        + p.workload.copies.dom_spec().len()
        + p.paging.placing.dom_spec().len()
        + p.handoffs.borrows.dom_spec().len()
}

/// Share-count capacity bound: every block's share count fits in the ledger's `WHOLE` denominator.
pub open spec fn shares_within_whole(p: BufferPool) -> bool {
    forall|bid: BlockId| #[trigger] block_shares(p, bid).len() <= WHOLE
}

/// `total_holder_entries(p) <= WHOLE` implies [`shares_within_whole`].
pub proof fn lemma_total_holder_entries_implies_shares_within_whole(p: BufferPool)
    requires
        total_holder_entries(p) <= WHOLE,
    ensures
        shares_within_whole(p),
{
    assert forall|bid: BlockId| #[trigger] block_shares(p, bid).len() <= WHOLE by {
        let s1 = block_owner_shares(p, bid);
        let s2 = block_deferred_shares(p, bid);
        let s3 = block_host_hold_shares(p, bid);
        let s4 = block_copy_shares(p, bid);
        let s5 = block_placing_shares(p, bid);
        let s6 = block_borrow_shares(p, bid);

        let f1 = p.workload.owners.dom_spec().filter(|k: (ClientId, OwnerId)| owner_refs(p.workload.owners.map_view()[k], bid) > 0);
        let f2 = p.workload.groups.dom_spec().filter(|k: (ClientId, GroupId)| group_refs(p.workload.groups.map_view()[k], bid) > 0);
        let f3 = p.store.holds.dom_spec().filter(|h: u64| bid_seq_count(p.store.holds.map_view()[h]@, bid) > 0);
        let f4 = p.workload.copies.dom_spec().filter(|t: (QueueId, RequestId)| copy_list_refs(p.workload.copies.map_view()[t]@, bid) > 0);
        let f5 = p.paging.placing.dom_spec().filter(|k: u64| placing_refs(p.paging.placing.map_view()[k], bid) > 0);
        let f6 = p.handoffs.borrows.dom_spec().filter(|k: (u64, ClientId, OwnerId)| bid_seq_count(p.handoffs.borrows.map_view()[k]@, bid) > 0);

        vstd::set_lib::lemma_len_subset(f1, p.workload.owners.dom_spec());
        vstd::set_lib::lemma_len_subset(f2, p.workload.groups.dom_spec());
        vstd::set_lib::lemma_len_subset(f3, p.store.holds.dom_spec());
        vstd::set_lib::lemma_len_subset(f4, p.workload.copies.dom_spec());
        vstd::set_lib::lemma_len_subset(f5, p.paging.placing.dom_spec());
        vstd::set_lib::lemma_len_subset(f6, p.handoffs.borrows.dom_spec());

        lemma_set_map_len_le(f1, |k: (ClientId, OwnerId)| ShareKey::Owner(k.0, k.1));
        lemma_set_map_len_le(f2, |k: (ClientId, GroupId)| ShareKey::Deferred(k.0, k.1));
        lemma_set_map_len_le(f3, |h: u64| ShareKey::HostHold(h));
        lemma_set_map_len_le(f4, |t: (QueueId, RequestId)| ShareKey::CopyTask(t.0, t.1));
        lemma_set_map_len_le(f5, |k: u64| ShareKey::Placing(k));
        lemma_set_map_len_le(f6, |k: (u64, ClientId, OwnerId)| ShareKey::CrossHostBorrow(borrow_peer(k.0), k.1, k.2));

        lemma_set_union_len_le(s1, s2);
        lemma_set_union_len_le(s1.union(s2), s3);
        lemma_set_union_len_le(s1.union(s2).union(s3), s4);
        lemma_set_union_len_le(s1.union(s2).union(s3).union(s4), s5);
        lemma_set_union_len_le(s1.union(s2).union(s3).union(s4).union(s5), s6);
    }
}

pub open(crate) spec fn block_in_cache(p: BufferPool, bid: BlockId) -> bool {
    seq_sum(p.store.cache.vals_spec(), f_entry_refs(bid)) > 0
}

pub open(crate) spec fn block_in_imported(p: BufferPool, bid: BlockId) -> bool {
    seq_sum(p.handoffs.imported_sources.vals_spec(), f_bid_count(bid)) > 0
}

pub open(crate) spec fn block_has_owner_shared(p: BufferPool, bid: BlockId) -> bool {
    seq_sum(p.workload.owners.vals_spec(), f_owner_shared_refs(bid)) > 0
}

pub open(crate) spec fn block_has_owner_priv(p: BufferPool, bid: BlockId) -> bool {
    seq_sum(p.workload.owners.vals_spec(), f_owner_slot_refs(bid))
        + seq_sum(p.workload.owners.vals_spec(), f_owner_priv_refs(bid)) > 0
}

pub open(crate) spec fn block_has_copy_write(p: BufferPool, bid: BlockId) -> bool {
    seq_sum(p.workload.copies.vals_spec(), f_copy_list_priv_write_refs(bid))
        + seq_sum(p.workload.copies.vals_spec(), f_copy_list_slot_write_refs(bid)) > 0
}

pub open(crate) spec fn block_has_deferred_commit(p: BufferPool, bid: BlockId) -> bool {
    seq_sum(p.workload.groups.vals_spec(), f_group_commit_refs(bid)) > 0
}

pub open(crate) spec fn block_has_non_commit_deferred(p: BufferPool, bid: BlockId) -> bool {
    seq_sum(p.workload.groups.vals_spec(), f_group_refs(bid))
        > seq_sum(p.workload.groups.vals_spec(), f_group_commit_refs(bid))
}

pub open(crate) spec fn block_has_non_write_copy(p: BufferPool, bid: BlockId) -> bool {
    seq_sum(p.workload.copies.vals_spec(), f_copy_list_refs(bid))
        > seq_sum(p.workload.copies.vals_spec(), f_copy_list_priv_write_refs(bid))
            + seq_sum(p.workload.copies.vals_spec(), f_copy_list_slot_write_refs(bid))
}

pub open(crate) spec fn block_has_host_hold(p: BufferPool, bid: BlockId) -> bool {
    seq_sum(p.store.holds.vals_spec(), f_vec_bid_refs(bid)) > 0
}

pub open(crate) spec fn block_has_borrow(p: BufferPool, bid: BlockId) -> bool {
    seq_sum(p.handoffs.borrows.vals_spec(), f_vec_bid_refs(bid)) > 0
}

pub open(crate) spec fn block_has_placing(p: BufferPool, bid: BlockId) -> bool {
    seq_sum(p.paging.placing.vals_spec(), f_placing_refs(bid)) > 0
}

/// Whether live block `bid` is exclusively lent whole (`PermissionMode::Whole`, `Lifetime::Completion`):
/// held as a private owner block / slot row, dedicated private/slot copy write target, or
/// detached private block waiting on `Deferred::Commit`, with zero cache/import entries, shared
/// pins, host holds, cross-host borrows, non-commit deferred work, non-write copies, or placements.
pub open spec fn block_is_exclusive(p: BufferPool, bid: BlockId) -> bool {
    &&& (block_has_copy_write(p, bid) || block_has_owner_priv(p, bid) || block_has_deferred_commit(p, bid))
    &&& !block_in_cache(p, bid)
    &&& !block_in_imported(p, bid)
    &&& !block_has_owner_shared(p, bid)
    &&& !block_has_host_hold(p, bid)
    &&& !block_has_borrow(p, bid)
    &&& !block_has_non_commit_deferred(p, bid)
    &&& !block_has_non_write_copy(p, bid)
    &&& !block_has_placing(p, bid)
}

/// Unique copy task writing `bid` (`cw == 1` or `sw == 1`).
pub open(crate) spec fn copy_writer_of(p: BufferPool, bid: BlockId) -> (QueueId, RequestId) {
    choose|t: (QueueId, RequestId)|
        #[trigger] p.workload.copies.dom_spec().contains(t)
        && (copy_list_priv_write_refs(p.workload.copies.map_view()[t]@, bid) > 0
            || copy_list_slot_write_refs(p.workload.copies.map_view()[t]@, bid) > 0)
}

/// Unique owner holding `bid` privately (`sl == 1` or `pr == 1`).
pub open(crate) spec fn owner_priv_of(p: BufferPool, bid: BlockId) -> (ClientId, OwnerId) {
    choose|o: (ClientId, OwnerId)|
        #[trigger] p.workload.owners.dom_spec().contains(o)
        && (p.workload.owners.map_view()[o].slot == bid
            || owner_priv_refs(p.workload.owners.map_view()[o], bid) > 0)
}

/// Unique group holding a pending `Deferred::Commit` for `bid` (`dc == 1`).
pub open(crate) spec fn deferred_commit_group_of(p: BufferPool, bid: BlockId) -> (ClientId, GroupId) {
    choose|g: (ClientId, GroupId)|
        #[trigger] p.workload.groups.dom_spec().contains(g)
        && group_commit_refs(p.workload.groups.map_view()[g], bid) > 0
}

/// Concrete collision-free exclusive principal key of an exclusively held block `bid`.
pub open spec fn exclusive_key(p: BufferPool, bid: BlockId) -> ExclusiveKey {
    if block_has_copy_write(p, bid) {
        let t = copy_writer_of(p, bid);
        ExclusiveKey::CopyTask(t.0, t.1)
    } else if block_has_owner_priv(p, bid) {
        let o = owner_priv_of(p, bid);
        ExclusiveKey::Owner(o.0, o.1)
    } else {
        let g = deferred_commit_group_of(p, bid);
        ExclusiveKey::DeferredCommit(g.0, g.1)
    }
}

/// Ledger [`Holder`] of an exclusively held block `bid`.
pub open spec fn exclusive_holder(p: BufferPool, bid: BlockId) -> Holder {
    exclusive_key_holder(exclusive_key(p, bid))
}

/// Pure ledger permission shape of live block `bid` in `p`.
pub open spec fn block_shape_kind(p: BufferPool, bid: BlockId) -> UnitShapeKind {
    if block_is_exclusive(p, bid) {
        UnitShapeKind::Exclusive(exclusive_key(p, bid))
    } else {
        UnitShapeKind::Shared(block_shares(p, bid))
    }
}

/// Pure ledger permission shape of physical unit `obj` in `p`.
pub open spec fn unit_shape(p: BufferPool, obj: ResourceId) -> UnitShape {
    UnitShape {
        region: unit_region(obj),
        shape: block_shape_kind(p, block_of_unit(p, obj)),
    }
}

/// Map of permission shapes for every live physical unit in `p`.
pub open spec fn unit_shapes(p: BufferPool) -> Map<ResourceId, UnitShape> {
    Map::new(pool_units(p), |obj: ResourceId| unit_shape(p, obj))
}

// ---------------------------------------------------------------------------
// 2c. Uniqueness lemmas for exclusive holders directly from `safe_inv()`
// ---------------------------------------------------------------------------

/// Under `safe_inv()`, at most one copy task writes `bid` as a private or slot copy target.
pub(crate) proof fn lemma_copy_writer_unique(
    p: BufferPool,
    bid: BlockId,
    t: (QueueId, RequestId),
)
    requires
        p.safe_inv(),
        p.workload.copies.dom_spec().contains(t),
        copy_list_priv_write_refs(p.workload.copies.map_view()[t]@, bid) > 0
            || copy_list_slot_write_refs(p.workload.copies.map_view()[t]@, bid) > 0,
    ensures
        block_has_copy_write(p, bid),
        copy_writer_of(p, bid) == t,
{
    p.workload.copies.lemma_wf_facts();
    let keys = p.workload.copies.keys_spec();
    let vals = p.workload.copies.vals_spec();
    let idx = choose|i: int| 0 <= i < keys.len() && keys[i] == t;
    p.workload.copies.lemma_map_view_at(idx);
    lemma_seq_sum_at(vals, idx, f_copy_list_priv_write_refs(bid));
    lemma_seq_sum_at(vals, idx, f_copy_list_slot_write_refs(bid));
    assert(block_has_copy_write(p, bid));

    let t2 = copy_writer_of(p, bid);
    if t2 != t {
        let idx2 = choose|i: int| 0 <= i < keys.len() && keys[i] == t2;
        p.workload.copies.lemma_map_view_at(idx2);
        assert(idx != idx2);
        assert(block_roles_ok_fields(
            p.store.cache.vals_spec(),
            p.workload.owners.vals_spec(),
            p.workload.groups.vals_spec(),
            p.store.holds.vals_spec(),
            vals,
            p.handoffs.imported_sources.vals_spec(),
            p._ghost_held@,
            p._ghost_priv@,
            p._ghost_commit@,
            bid,
        ));
        lemma_seq_sum_at(vals, idx2, f_copy_list_priv_write_refs(bid));
        lemma_seq_sum_at(vals, idx2, f_copy_list_slot_write_refs(bid));
        if idx < idx2 {
            lemma_seq_sum_two_at(vals, idx, idx2, f_copy_list_priv_write_refs(bid));
            lemma_seq_sum_two_at(vals, idx, idx2, f_copy_list_slot_write_refs(bid));
        } else {
            lemma_seq_sum_two_at(vals, idx2, idx, f_copy_list_priv_write_refs(bid));
            lemma_seq_sum_two_at(vals, idx2, idx, f_copy_list_slot_write_refs(bid));
        }
        assert(false);
    }
}

/// Under `safe_inv()`, at most one owner privately holds `bid` (either in `o.slot` or `Held::Private`).
pub(crate) proof fn lemma_owner_priv_unique(
    p: BufferPool,
    bid: BlockId,
    o: (ClientId, OwnerId),
)
    requires
        p.safe_inv(),
        p.workload.owners.dom_spec().contains(o),
        p.workload.owners.map_view()[o].slot == bid
            || owner_priv_refs(p.workload.owners.map_view()[o], bid) > 0,
    ensures
        block_has_owner_priv(p, bid),
        owner_priv_of(p, bid) == o,
{
    p.workload.owners.lemma_wf_facts();
    let keys = p.workload.owners.keys_spec();
    let vals = p.workload.owners.vals_spec();
    let idx = choose|i: int| 0 <= i < keys.len() && keys[i] == o;
    p.workload.owners.lemma_map_view_at(idx);
    lemma_seq_sum_at(vals, idx, f_owner_slot_refs(bid));
    lemma_seq_sum_at(vals, idx, f_owner_priv_refs(bid));
    assert(block_has_owner_priv(p, bid));

    let o2 = owner_priv_of(p, bid);
    if o2 != o {
        let idx2 = choose|i: int| 0 <= i < keys.len() && keys[i] == o2;
        p.workload.owners.lemma_map_view_at(idx2);
        assert(idx != idx2);
        assert(block_roles_ok_fields(
            p.store.cache.vals_spec(),
            vals,
            p.workload.groups.vals_spec(),
            p.store.holds.vals_spec(),
            p.workload.copies.vals_spec(),
            p.handoffs.imported_sources.vals_spec(),
            p._ghost_held@,
            p._ghost_priv@,
            p._ghost_commit@,
            bid,
        ));
        lemma_seq_sum_at(vals, idx2, f_owner_slot_refs(bid));
        lemma_seq_sum_at(vals, idx2, f_owner_priv_refs(bid));
        if idx < idx2 {
            lemma_seq_sum_two_at(vals, idx, idx2, f_owner_slot_refs(bid));
            lemma_seq_sum_two_at(vals, idx, idx2, f_owner_priv_refs(bid));
        } else {
            lemma_seq_sum_two_at(vals, idx2, idx, f_owner_slot_refs(bid));
            lemma_seq_sum_two_at(vals, idx2, idx, f_owner_priv_refs(bid));
        }
        assert(false);
    }
}

/// Under `safe_inv()`, at most one group carries a pending `Deferred::Commit` for `bid`.
pub(crate) proof fn lemma_deferred_commit_unique(
    p: BufferPool,
    bid: BlockId,
    g: (ClientId, GroupId),
)
    requires
        p.safe_inv(),
        p.workload.groups.dom_spec().contains(g),
        group_commit_refs(p.workload.groups.map_view()[g], bid) > 0,
    ensures
        block_has_deferred_commit(p, bid),
        deferred_commit_group_of(p, bid) == g,
{
    p.workload.groups.lemma_wf_facts();
    let keys = p.workload.groups.keys_spec();
    let vals = p.workload.groups.vals_spec();
    let idx = choose|i: int| 0 <= i < keys.len() && keys[i] == g;
    p.workload.groups.lemma_map_view_at(idx);
    lemma_seq_sum_at(vals, idx, f_group_commit_refs(bid));
    assert(block_has_deferred_commit(p, bid));

    let g2 = deferred_commit_group_of(p, bid);
    if g2 != g {
        let idx2 = choose|i: int| 0 <= i < keys.len() && keys[i] == g2;
        p.workload.groups.lemma_map_view_at(idx2);
        assert(idx != idx2);
        assert(block_roles_ok_fields(
            p.store.cache.vals_spec(),
            p.workload.owners.vals_spec(),
            vals,
            p.store.holds.vals_spec(),
            p.workload.copies.vals_spec(),
            p.handoffs.imported_sources.vals_spec(),
            p._ghost_held@,
            p._ghost_priv@,
            p._ghost_commit@,
            bid,
        ));
        if idx < idx2 {
            lemma_seq_sum_two_at(vals, idx, idx2, f_group_commit_refs(bid));
        } else {
            lemma_seq_sum_two_at(vals, idx2, idx, f_group_commit_refs(bid));
        }
        assert(false);
    }
}

// ---------------------------------------------------------------------------
// 2d. Ghost ledger witness, coupling invariant, abstraction, and core theorems
// ---------------------------------------------------------------------------

/// Ghost history tracking live permission-ledger loan generations for each physical unit in
/// [`BufferPool`]. Coupled directly to concrete [`BufferPool`] state by [`pool_track_inv`], this
/// Abadi-Lamport history variable preserves monotonic loan generations without adding any runtime
/// fields to [`BufferPool`].
pub ghost struct PoolLedger {
    pub slots: Map<ResourceId, UnitSlot>,
    pub next: Generation,
}

impl PoolLedger {
    /// Initial empty ledger tracking state matching `BufferPool::new`.
    pub open spec fn empty() -> PoolLedger {
        PoolLedger { slots: Map::empty(), next: 0 }
    }
}

/// Coupling invariant relating concrete [`BufferPool`] state `p` to its ghost ledger witness `h`.
pub open spec fn pool_track_inv(p: BufferPool, h: PoolLedger) -> bool {
    slots_inv(h.slots, h.next) && matches_all(h.slots, unit_shapes(p))
}

/// Abstraction function mapping a tracked [`BufferPool`] state to a permission-ledger [`View`].
pub open spec fn pool_abstraction(h: PoolLedger) -> View {
    abstraction_of(h.slots, h.next)
}

/// Initial per-region quota map (`0 .. 256`, each capped at `u64::MAX` units with `0` drawn).
pub open spec fn initial_region_quotas() -> Map<QuotaId, Quota> {
    Map::new(all_region_quotas(), |_q: QuotaId| Quota { limit: u64::MAX, drawn: 0 })
}

/// Exact number of fresh ledger loan generations needed to refine a step from `h_pre` to `post`.
pub open spec fn step_loan_budget(h_pre: PoolLedger, post: BufferPool) -> nat {
    total_transition_gens(h_pre.slots, unit_shapes(post))
}

/// **Invariant Bridge Theorem**: concrete `BufferPool::safe_inv` together with the ghost ledger
/// coupling [`pool_track_inv`] implies `ledger::model::inv` and exact unit/quota correspondence
/// with `topology.regions` and `store.blocks`.
#[verifier::spinoff_prover]
pub proof fn lemma_pool_inv_implies_ledger_inv(p: BufferPool, h: PoolLedger)
    requires
        p.safe_inv(),
        pool_track_inv(p, h),
    ensures
        ({
            let m = pool_abstraction(h);
            &&& model::inv(m)
            &&& m.resources.dom() == pool_units(p)
            &&& forall|r: int, u: u32|
                0 <= r < p.num_regions_spec() ==> {
                    let obj = unit_id(r as u8, u);
                    &&& (m.resources.contains_key(obj) <==> #[trigger] region_unit_held(p, r, u))
                    &&& (m.resources.contains_key(obj) ==> (
                        m.resources[obj].kind == ResourceKind::Page
                        && m.resources[obj].quota == r as QuotaId
                        && m.resources[obj].amount == 1
                    ))
                }
            &&& forall|q: QuotaId|
                p.num_regions_spec() <= q < REGION_QUOTA_BOUND ==>
                    #[trigger] m.quotas[q].drawn == 0
        }),
{
    // Hide the full `BufferPool::inv` quantifier suite except for extracting the region-count
    // bound so Z3 does not cross-instantiate `blocks_runs_disjoint` against `ledger::model::inv`.
    hide(BufferPool::inv);
    assert(p.num_regions_spec() <= REGION_QUOTA_BOUND) by {
        reveal(BufferPool::inv);
    };
    lemma_pool_units_facts(p);
    lemma_slots_abstraction_inv(h.slots, h.next);
    lemma_abstraction_of_facts(h.slots, h.next);
    let m = pool_abstraction(h);
    assert(h.slots.dom() =~= pool_units(p));
    assert(m.resources.dom() =~= pool_units(p));

    assert forall|r: int, u: u32| 0 <= r < p.num_regions_spec() implies {
        let obj = unit_id(r as u8, u);
        &&& (m.resources.contains_key(obj) <==> #[trigger] region_unit_held(p, r, u))
        &&& (m.resources.contains_key(obj) ==> (
            m.resources[obj].kind == ResourceKind::Page
            && m.resources[obj].quota == r as QuotaId
            && m.resources[obj].amount == 1
        ))
    } by {
        let obj = unit_id(r as u8, u);
        lemma_unit_id_roundtrip(r as u8, u);
        if m.resources.contains_key(obj) {
            assert(pool_units(p).contains(obj));
            assert(matches_shape(h.slots[obj], unit_shape(p, obj)));
            assert(h.slots[obj].region == r as u8);
        }
        if region_unit_held(p, r, u) {
            assert(pool_units(p).contains(obj));
        }
    }

    assert forall|q: QuotaId| p.num_regions_spec() <= q < REGION_QUOTA_BOUND implies
        #[trigger] m.quotas[q].drawn == 0
    by {
        assert(slots_at(h.slots, q) =~= Set::<ResourceId>::empty()) by {
            assert forall|obj: ResourceId| !slots_at(h.slots, q).contains(obj) by {
                if slots_at(h.slots, q).contains(obj) {
                    assert(h.slots.contains_key(obj));
                    assert(pool_units(p).contains(obj));
                    assert(matches_shape(h.slots[obj], unit_shape(p, obj)));
                    assert((h.slots[obj].region as int) < p.num_regions_spec());
                    assert(false);
                }
            }
        }
    }
}

/// **Initial-State Refinement**: every fresh [`BufferPool::new`] (`safe_inv() && num_regions == 0`)
/// matches [`PoolLedger::empty`] and refines `ledger::model::initial(initial_region_quotas())`.
pub proof fn lemma_pool_init_refines(p: BufferPool)
    requires
        p.safe_inv(),
        p.num_regions_spec() == 0,
    ensures
        pool_track_inv(p, PoolLedger::empty()),
        pool_abstraction(PoolLedger::empty()) == model::initial(initial_region_quotas()),
        model::inv(pool_abstraction(PoolLedger::empty())),
{
    broadcast use vstd::set_lib::range_set_properties;
    lemma_pool_units_facts(p);
    assert(pool_units(p) =~= Set::<ResourceId>::empty()) by {
        assert forall|obj: ResourceId| !pool_units(p).contains(obj) by {
            if pool_units(p).contains(obj) {
                assert((unit_region(obj) as int) < p.topology.regions@.len());
                assert(false);
            }
        }
    }
    let h0 = PoolLedger::empty();
    assert(slots_inv(h0.slots, h0.next));
    assert(unit_shapes(p).dom() =~= Set::<ResourceId>::empty());
    assert(matches_all(h0.slots, unit_shapes(p)));
    lemma_slots_abstraction_inv(h0.slots, h0.next);
    lemma_abstraction_of_facts(h0.slots, h0.next);
    let m0 = pool_abstraction(h0);
    let init = model::initial(initial_region_quotas());
    assert(m0.resources =~= init.resources);
    assert(m0.fragments =~= init.fragments);
    assert(m0.loans =~= init.loans);
    assert(m0.quotas =~= init.quotas) by {
        assert forall|q: QuotaId| q < REGION_QUOTA_BOUND implies
            #[trigger] m0.quotas[q] == init.quotas[q]
        by {
            assert(slots_at(h0.slots, q) =~= Set::<ResourceId>::empty());
        }
    }
    assert(m0 =~= init);
}

// ---------------------------------------------------------------------------
// 2e. Concrete role-to-ledger characterization lemmas (HANDOFF.md:579)
// ---------------------------------------------------------------------------

/// Every unit of an exclusively held private owner block (`Held::Private` or `o.slot`) is lent
/// whole (`PermissionMode::Whole`, `Lifetime::Completion`) to `owner_holder(o.0, o.1)` with zero competing
/// fragments.
pub(crate) proof fn lemma_private_block_is_whole_loan(
    p: BufferPool,
    h: PoolLedger,
    o: (ClientId, OwnerId),
    bid: BlockId,
    k: int,
    u: u32,
)
    requires
        p.safe_inv(),
        pool_track_inv(p, h),
        p.workload.owners.dom_spec().contains(o),
        p.workload.owners.map_view()[o].slot == bid
            || owner_priv_refs(p.workload.owners.map_view()[o], bid) > 0,
        !block_has_copy_write(p, bid),
        !block_has_borrow(p, bid),
        !block_has_non_commit_deferred(p, bid),
        !block_has_non_write_copy(p, bid),
        !block_has_placing(p, bid),
        (bid as int) < p.store.blocks@.len(),
        p.store.blocks@[bid as int].is_some(),
        0 <= k < p.store.blocks@[bid as int].unwrap().runs@.len(),
        p.store.blocks@[bid as int].unwrap().runs@[k].unit_set().contains(u as int),
    ensures
        ({
            let r = p.store.blocks@[bid as int].unwrap().runs@[k].region;
            let obj = unit_id(r, u);
            let m = pool_abstraction(h);
            &&& m.resources.contains_key(obj)
            &&& exists|g: Generation|
                #[trigger] m.loans.contains_key(g)
                && m.loans[g].holder == owner_holder(o.0, o.1)
                && m.loans[g].term == Lifetime::Completion
                && allowed(m, owner_holder(o.0, o.1), g, obj, PermissionMode::Whole)
                && (forall|g2: Generation| #[trigger] m.fragments.contains_key((g2, obj)) ==> g2 == g)
        }),
{
    lemma_pool_units_facts(p);
    lemma_abstraction_of_facts(h.slots, h.next);
    lemma_owner_priv_unique(p, bid, o);
    assert(block_roles_ok_fields(
        p.store.cache.vals_spec(),
        p.workload.owners.vals_spec(),
        p.workload.groups.vals_spec(),
        p.store.holds.vals_spec(),
        p.workload.copies.vals_spec(),
        p.handoffs.imported_sources.vals_spec(),
        p._ghost_held@,
        p._ghost_priv@,
        p._ghost_commit@,
        bid,
    ));
    lemma_subcounts_from_principal_refs(
        p.store.cache.vals_spec(),
        p.workload.owners.vals_spec(),
        p.workload.groups.vals_spec(),
        p.workload.copies.vals_spec(),
        bid,
    );
    assert(block_is_exclusive(p, bid));
    assert(exclusive_holder(p, bid) == owner_holder(o.0, o.1));

    let r = p.store.blocks@[bid as int].unwrap().runs@[k].region;
    let obj = unit_id(r, u);
    assert(pool_units(p).contains(obj));
    assert(block_of_unit(p, obj) == bid);
    assert(matches_shape(h.slots[obj], unit_shape(p, obj)));
    let g = h.slots[obj].state->loan;
    assert(slot_has_loan(h.slots[obj], g));
    lemma_loan_owner(h.slots, h.next, obj, g);
    let m = pool_abstraction(h);
    assert(m.loans.contains_key(g));
    assert(allowed(m, owner_holder(o.0, o.1), g, obj, PermissionMode::Whole));
    assert forall|g2: Generation| #[trigger] m.fragments.contains_key((g2, obj)) implies g2 == g by {
        assert(slot_has_loan(h.slots[obj], g2));
    }
}

/// Every unit of a dedicated private/slot copy write target (`cw == 1` or `sw == 1`) is lent
/// whole (`PermissionMode::Whole`, `Lifetime::Completion`) to `task_holder(t.0, t.1)` with zero competing
/// fragments.
pub(crate) proof fn lemma_copy_target_is_whole_loan(
    p: BufferPool,
    h: PoolLedger,
    t: (QueueId, RequestId),
    bid: BlockId,
    k: int,
    u: u32,
)
    requires
        p.safe_inv(),
        pool_track_inv(p, h),
        p.workload.copies.dom_spec().contains(t),
        copy_list_priv_write_refs(p.workload.copies.map_view()[t]@, bid) > 0
            || copy_list_slot_write_refs(p.workload.copies.map_view()[t]@, bid) > 0,
        !block_has_borrow(p, bid),
        !block_has_non_commit_deferred(p, bid),
        !block_has_non_write_copy(p, bid),
        !block_has_placing(p, bid),
        (bid as int) < p.store.blocks@.len(),
        p.store.blocks@[bid as int].is_some(),
        0 <= k < p.store.blocks@[bid as int].unwrap().runs@.len(),
        p.store.blocks@[bid as int].unwrap().runs@[k].unit_set().contains(u as int),
    ensures
        ({
            let r = p.store.blocks@[bid as int].unwrap().runs@[k].region;
            let obj = unit_id(r, u);
            let m = pool_abstraction(h);
            &&& m.resources.contains_key(obj)
            &&& exists|g: Generation|
                #[trigger] m.loans.contains_key(g)
                && m.loans[g].holder == task_holder(t.0, t.1)
                && m.loans[g].term == Lifetime::Completion
                && allowed(m, task_holder(t.0, t.1), g, obj, PermissionMode::Whole)
                && (forall|g2: Generation| #[trigger] m.fragments.contains_key((g2, obj)) ==> g2 == g)
        }),
{
    lemma_pool_units_facts(p);
    lemma_abstraction_of_facts(h.slots, h.next);
    lemma_copy_writer_unique(p, bid, t);
    assert(block_roles_ok_fields(
        p.store.cache.vals_spec(),
        p.workload.owners.vals_spec(),
        p.workload.groups.vals_spec(),
        p.store.holds.vals_spec(),
        p.workload.copies.vals_spec(),
        p.handoffs.imported_sources.vals_spec(),
        p._ghost_held@,
        p._ghost_priv@,
        p._ghost_commit@,
        bid,
    ));
    lemma_subcounts_from_principal_refs(
        p.store.cache.vals_spec(),
        p.workload.owners.vals_spec(),
        p.workload.groups.vals_spec(),
        p.workload.copies.vals_spec(),
        bid,
    );
    assert(block_is_exclusive(p, bid));
    assert(exclusive_holder(p, bid) == task_holder(t.0, t.1));

    let r = p.store.blocks@[bid as int].unwrap().runs@[k].region;
    let obj = unit_id(r, u);
    assert(pool_units(p).contains(obj));
    assert(block_of_unit(p, obj) == bid);
    assert(matches_shape(h.slots[obj], unit_shape(p, obj)));
    let g = h.slots[obj].state->loan;
    assert(slot_has_loan(h.slots[obj], g));
    lemma_loan_owner(h.slots, h.next, obj, g);
    let m = pool_abstraction(h);
    assert(m.loans.contains_key(g));
    assert(allowed(m, task_holder(t.0, t.1), g, obj, PermissionMode::Whole));
    assert forall|g2: Generation| #[trigger] m.fragments.contains_key((g2, obj)) implies g2 == g by {
        assert(slot_has_loan(h.slots[obj], g2));
    }
}

/// Every unit of a shared/cached block lends one `PermissionMode::Share` fragment per active holder in
/// `block_shares(p, bid)`, and no concurrent `PermissionMode::Whole` fragment exists on that unit.
pub(crate) proof fn lemma_shared_block_holder_share(
    p: BufferPool,
    h: PoolLedger,
    bid: BlockId,
    sk: ShareKey,
    k: int,
    u: u32,
)
    requires
        p.safe_inv(),
        pool_track_inv(p, h),
        !block_is_exclusive(p, bid),
        block_shares(p, bid).contains(sk),
        (bid as int) < p.store.blocks@.len(),
        p.store.blocks@[bid as int].is_some(),
        0 <= k < p.store.blocks@[bid as int].unwrap().runs@.len(),
        p.store.blocks@[bid as int].unwrap().runs@[k].unit_set().contains(u as int),
    ensures
        ({
            let r = p.store.blocks@[bid as int].unwrap().runs@[k].region;
            let obj = unit_id(r, u);
            let m = pool_abstraction(h);
            &&& m.resources.contains_key(obj)
            &&& h.slots.contains_key(obj)
            &&& h.slots[obj].state is Shared
            &&& h.slots[obj].state->shares.contains_key(sk)
            &&& m.resources[obj].content == Carrier::Frac(WHOLE, Value::Named(obj))
            &&& exists|g: Generation|
                #[trigger] m.loans.contains_key(g)
                && m.loans[g].holder == share_holder(sk)
                && m.loans[g].term == share_term(sk)
                && allowed(m, share_holder(sk), g, obj, PermissionMode::Share)
            &&& forall|g2: Generation| #[trigger] m.fragments.contains_key((g2, obj)) ==>
                m.fragments[(g2, obj)].access == PermissionMode::Share
        }),
{
    lemma_pool_units_facts(p);
    lemma_abstraction_of_facts(h.slots, h.next);
    let r = p.store.blocks@[bid as int].unwrap().runs@[k].region;
    let obj = unit_id(r, u);
    assert(pool_units(p).contains(obj));
    assert(block_of_unit(p, obj) == bid);
    assert(matches_shape(h.slots[obj], unit_shape(p, obj)));
    assert(h.slots[obj].state is Shared);
    let shares = h.slots[obj].state->shares;
    assert(shares.contains_key(sk));
    let g = shares[sk];
    lemma_loan_share_key(h.slots, h.next, obj, sk);
    let m = pool_abstraction(h);
    assert(m.loans.contains_key(g));
    assert(allowed(m, share_holder(sk), g, obj, PermissionMode::Share));
}

/// Every unit of a block referenced in any worker group's `deferred` queue (`Deferred::Release`,
/// `Deferred::Commit`, or `Deferred::Replicate`) remains actively lent (`lent != Unit`, holding a
/// live `Lifetime::Completion` loan, never `can_free`) until device completion settles it.
pub(crate) proof fn lemma_deferred_block_remains_lent(
    p: BufferPool,
    h: PoolLedger,
    gk: (ClientId, GroupId),
    bid: BlockId,
    k: int,
    u: u32,
)
    requires
        p.safe_inv(),
        pool_track_inv(p, h),
        p.workload.groups.dom_spec().contains(gk),
        group_refs(p.workload.groups.map_view()[gk], bid) > 0,
        (bid as int) < p.store.blocks@.len(),
        p.store.blocks@[bid as int].is_some(),
        0 <= k < p.store.blocks@[bid as int].unwrap().runs@.len(),
        p.store.blocks@[bid as int].unwrap().runs@[k].unit_set().contains(u as int),
    ensures
        ({
            let r = p.store.blocks@[bid as int].unwrap().runs@[k].region;
            let obj = unit_id(r, u);
            let m = pool_abstraction(h);
            &&& m.resources.contains_key(obj)
            &&& m.resources[obj].lent != Carrier::<Value>::Unit
            &&& !can_free(m, obj)
            &&& exists|g: Generation|
                #[trigger] m.fragments.contains_key((g, obj))
                && m.fragments[(g, obj)].term == Lifetime::Completion
        }),
{
    lemma_pool_units_facts(p);
    lemma_abstraction_of_facts(h.slots, h.next);
    let r = p.store.blocks@[bid as int].unwrap().runs@[k].region;
    let obj = unit_id(r, u);
    assert(pool_units(p).contains(obj));
    assert(block_of_unit(p, obj) == bid);
    assert(matches_shape(h.slots[obj], unit_shape(p, obj)));
    let m = pool_abstraction(h);
    if block_is_exclusive(p, bid) {
        let g = h.slots[obj].state->loan;
        assert(slot_has_loan(h.slots[obj], g));
        lemma_loan_owner(h.slots, h.next, obj, g);
        assert(m.fragments.contains_key((g, obj)));
        assert(m.fragments[(g, obj)].term == Lifetime::Completion);
    } else {
        let sk = ShareKey::Deferred(gk.0, gk.1);
        assert(block_deferred_shares(p, bid).contains(sk)) by {
            let filt = p.workload.groups.dom_spec()
                .filter(|x: (ClientId, GroupId)| group_refs(p.workload.groups.map_view()[x], bid) > 0);
            assert(filt.contains(gk));
        }
        assert(block_shares(p, bid).contains(sk));
        let shares = h.slots[obj].state->shares;
        assert(shares.contains_key(sk));
        assert(shares.dom().len() > 0);
        let g = shares[sk];
        lemma_loan_share_key(h.slots, h.next, obj, sk);
        assert(m.fragments.contains_key((g, obj)));
        assert(m.fragments[(g, obj)].term == Lifetime::Completion);
    }
}

/// Every unit of a block borrowed by a remote host in `handoffs.borrows` (whether active
/// `peer < REVOKING` or revoking `peer >= REVOKING`) is published (`Frac(WHOLE, Named(obj))`) and
/// holds a live `PermissionMode::Share` loan with [`Lifetime::CrossHost`] for `Holder::Remote(borrow_peer(peer))`.
pub(crate) proof fn lemma_cross_host_borrow_uses_cross_host_term(
    p: BufferPool,
    h: PoolLedger,
    bk: (u64, ClientId, OwnerId),
    bid: BlockId,
    k: int,
    u: u32,
)
    requires
        p.safe_inv(),
        pool_track_inv(p, h),
        p.handoffs.borrows.dom_spec().contains(bk),
        bid_seq_count(p.handoffs.borrows.map_view()[bk]@, bid) > 0,
        (bid as int) < p.store.blocks@.len(),
        p.store.blocks@[bid as int].is_some(),
        0 <= k < p.store.blocks@[bid as int].unwrap().runs@.len(),
        p.store.blocks@[bid as int].unwrap().runs@[k].unit_set().contains(u as int),
    ensures
        ({
            let r = p.store.blocks@[bid as int].unwrap().runs@[k].region;
            let obj = unit_id(r, u);
            let m = pool_abstraction(h);
            let raw_peer = borrow_peer(bk.0);
            let sk = ShareKey::CrossHostBorrow(raw_peer, bk.1, bk.2);
            &&& m.resources.contains_key(obj)
            &&& h.slots[obj].state is Shared
            &&& h.slots[obj].state->shares.contains_key(sk)
            &&& {
                let g = h.slots[obj].state->shares[sk];
                &&& m.loans.contains_key(g)
                &&& m.loans[g].holder == remote_holder(raw_peer)
                &&& m.loans[g].term == Lifetime::CrossHost
                &&& allowed(m, remote_holder(raw_peer), g, obj, PermissionMode::Share)
                &&& !can_free(m, obj)
            }
        }),
{
    p.handoffs.borrows.lemma_wf_facts();
    let idx = choose|i: int|
        0 <= i < p.handoffs.borrows.keys_spec().len()
        && p.handoffs.borrows.keys_spec()[i] == bk;
    p.handoffs.borrows.lemma_map_view_at(idx);
    lemma_seq_sum_at(p.handoffs.borrows.vals_spec(), idx, f_vec_bid_refs(bid));
    assert(block_has_borrow(p, bid));
    assert(!block_is_exclusive(p, bid));

    let raw_peer = borrow_peer(bk.0);
    let sk = ShareKey::CrossHostBorrow(raw_peer, bk.1, bk.2);
    assert(block_borrow_shares(p, bid).contains(sk)) by {
        let filt = p.handoffs.borrows.dom_spec()
            .filter(|x: (u64, ClientId, OwnerId)| bid_seq_count(p.handoffs.borrows.map_view()[x]@, bid) > 0);
        assert(filt.contains(bk));
    }
    assert(block_shares(p, bid).contains(sk));
    lemma_shared_block_holder_share(p, h, bid, sk, k, u);
    let r = p.store.blocks@[bid as int].unwrap().runs@[k].region;
    let obj = unit_id(r, u);
    lemma_loan_share_key(h.slots, h.next, obj, sk);
    assert(h.slots[obj].state->shares.dom().len() > 0);
}

/// Every live unit of an uncached, un-imported block carries at least one live loan (`lent != Unit`,
/// `!can_free`): only unreferenced core-cached or core-imported blocks can be reclaimed and freed.
pub(crate) proof fn lemma_uncached_live_block_not_freeable(
    p: BufferPool,
    h: PoolLedger,
    bid: BlockId,
    k: int,
    u: u32,
)
    requires
        p.safe_inv(),
        pool_track_inv(p, h),
        !block_in_cache(p, bid),
        !block_in_imported(p, bid),
        (bid as int) < p.store.blocks@.len(),
        p.store.blocks@[bid as int].is_some(),
        p.store.blocks@[bid as int].unwrap().refs < u32::MAX,
        0 <= k < p.store.blocks@[bid as int].unwrap().runs@.len(),
        p.store.blocks@[bid as int].unwrap().runs@[k].unit_set().contains(u as int),
    ensures
        ({
            let r = p.store.blocks@[bid as int].unwrap().runs@[k].region;
            let obj = unit_id(r, u);
            let m = pool_abstraction(h);
            &&& m.resources.contains_key(obj)
            &&& m.resources[obj].lent != Carrier::<Value>::Unit
            &&& !can_free(m, obj)
        }),
{
    lemma_pool_units_facts(p);
    lemma_abstraction_of_facts(h.slots, h.next);
    let r = p.store.blocks@[bid as int].unwrap().runs@[k].region;
    let obj = unit_id(r, u);
    assert(pool_units(p).contains(obj));
    assert(block_of_unit(p, obj) == bid);
    assert(matches_shape(h.slots[obj], unit_shape(p, obj)));

    if !block_is_exclusive(p, bid) {
        // Under `safe_inv`, `b.refs > 0` implies `principal_refs(bid) > 0`; with `cache == 0` and
        // `imported == 0`, at least one of the 6 holder tables contributes a `ShareKey`.
        assert(block_refs_ok_fields(
            p.store.blocks@,
            p._ghost_held@,
            p.store.cache.vals_spec(),
            p.workload.owners.vals_spec(),
            p.workload.groups.vals_spec(),
            p.store.holds.vals_spec(),
            p.handoffs.borrows.vals_spec(),
            p.paging.placing.vals_spec(),
            p.workload.copies.vals_spec(),
            p.handoffs.imported_sources.vals_spec(),
            bid,
        ));
        assert(held_at(p._ghost_held@, bid) == 0);
        let b = p.store.blocks@[bid as int].unwrap();
        assert(b.refs > 0 && b.refs < u32::MAX);
        assert(p.principal_refs(bid) == b.refs as nat);
        assert(p.principal_refs(bid) > 0);
        let shares = h.slots[obj].state->shares;
        if seq_sum(p.workload.owners.vals_spec(), f_owner_refs(bid)) > 0 {
            p.workload.owners.lemma_wf_facts();
            lemma_seq_sum_pos_exists(p.workload.owners.vals_spec(), f_owner_refs(bid));
            let i = choose|i: int| 0 <= i < p.workload.owners.vals_spec().len()
                && f_owner_refs(bid)(#[trigger] p.workload.owners.vals_spec()[i]) > 0;
            p.workload.owners.lemma_map_view_at(i);
            let ok = p.workload.owners.keys_spec()[i];
            let sk = ShareKey::Owner(ok.0, ok.1);
            assert(block_owner_shares(p, bid).contains(sk)) by {
                let filt = p.workload.owners.dom_spec()
                    .filter(|x: (ClientId, OwnerId)| owner_refs(p.workload.owners.map_view()[x], bid) > 0);
                assert(filt.contains(ok));
            }
            assert(shares.contains_key(sk));
        } else if seq_sum(p.workload.groups.vals_spec(), f_group_refs(bid)) > 0 {
            p.workload.groups.lemma_wf_facts();
            lemma_seq_sum_pos_exists(p.workload.groups.vals_spec(), f_group_refs(bid));
            let i = choose|i: int| 0 <= i < p.workload.groups.vals_spec().len()
                && f_group_refs(bid)(#[trigger] p.workload.groups.vals_spec()[i]) > 0;
            p.workload.groups.lemma_map_view_at(i);
            let gk = p.workload.groups.keys_spec()[i];
            let sk = ShareKey::Deferred(gk.0, gk.1);
            assert(block_deferred_shares(p, bid).contains(sk)) by {
                let filt = p.workload.groups.dom_spec()
                    .filter(|x: (ClientId, GroupId)| group_refs(p.workload.groups.map_view()[x], bid) > 0);
                assert(filt.contains(gk));
            }
            assert(shares.contains_key(sk));
        } else if seq_sum(p.store.holds.vals_spec(), f_vec_bid_refs(bid)) > 0 {
            p.store.holds.lemma_wf_facts();
            lemma_seq_sum_pos_exists(p.store.holds.vals_spec(), f_vec_bid_refs(bid));
            let i = choose|i: int| 0 <= i < p.store.holds.vals_spec().len()
                && f_vec_bid_refs(bid)(#[trigger] p.store.holds.vals_spec()[i]) > 0;
            p.store.holds.lemma_map_view_at(i);
            let hk = p.store.holds.keys_spec()[i];
            let sk = ShareKey::HostHold(hk);
            assert(block_host_hold_shares(p, bid).contains(sk)) by {
                let filt = p.store.holds.dom_spec()
                    .filter(|x: u64| bid_seq_count(p.store.holds.map_view()[x]@, bid) > 0);
                assert(filt.contains(hk));
            }
            assert(shares.contains_key(sk));
        } else if seq_sum(p.handoffs.borrows.vals_spec(), f_vec_bid_refs(bid)) > 0 {
            p.handoffs.borrows.lemma_wf_facts();
            lemma_seq_sum_pos_exists(p.handoffs.borrows.vals_spec(), f_vec_bid_refs(bid));
            let i = choose|i: int| 0 <= i < p.handoffs.borrows.vals_spec().len()
                && f_vec_bid_refs(bid)(#[trigger] p.handoffs.borrows.vals_spec()[i]) > 0;
            p.handoffs.borrows.lemma_map_view_at(i);
            let bk = p.handoffs.borrows.keys_spec()[i];
            let sk = ShareKey::CrossHostBorrow(borrow_peer(bk.0), bk.1, bk.2);
            assert(block_borrow_shares(p, bid).contains(sk)) by {
                let filt = p.handoffs.borrows.dom_spec()
                    .filter(|x: (u64, ClientId, OwnerId)| bid_seq_count(p.handoffs.borrows.map_view()[x]@, bid) > 0);
                assert(filt.contains(bk));
            }
            assert(shares.contains_key(sk));
        } else if seq_sum(p.paging.placing.vals_spec(), f_placing_refs(bid)) > 0 {
            p.paging.placing.lemma_wf_facts();
            lemma_seq_sum_pos_exists(p.paging.placing.vals_spec(), f_placing_refs(bid));
            let i = choose|i: int| 0 <= i < p.paging.placing.vals_spec().len()
                && f_placing_refs(bid)(#[trigger] p.paging.placing.vals_spec()[i]) > 0;
            p.paging.placing.lemma_map_view_at(i);
            let pk = p.paging.placing.keys_spec()[i];
            let sk = ShareKey::Placing(pk);
            assert(block_placing_shares(p, bid).contains(sk)) by {
                let filt = p.paging.placing.dom_spec()
                    .filter(|x: u64| placing_refs(p.paging.placing.map_view()[x], bid) > 0);
                assert(filt.contains(pk));
            }
            assert(shares.contains_key(sk));
        } else {
            assert(seq_sum(p.workload.copies.vals_spec(), f_copy_list_refs(bid)) > 0);
            p.workload.copies.lemma_wf_facts();
            lemma_seq_sum_pos_exists(p.workload.copies.vals_spec(), f_copy_list_refs(bid));
            let i = choose|i: int| 0 <= i < p.workload.copies.vals_spec().len()
                && f_copy_list_refs(bid)(#[trigger] p.workload.copies.vals_spec()[i]) > 0;
            p.workload.copies.lemma_map_view_at(i);
            let tk = p.workload.copies.keys_spec()[i];
            let sk = ShareKey::CopyTask(tk.0, tk.1);
            assert(block_copy_shares(p, bid).contains(sk)) by {
                let filt = p.workload.copies.dom_spec()
                    .filter(|x: (QueueId, RequestId)| copy_list_refs(p.workload.copies.map_view()[x]@, bid) > 0);
                assert(filt.contains(tk));
            }
            assert(shares.contains_key(sk));
        }
        assert(shares.dom().len() > 0);
    }
}

// ---------------------------------------------------------------------------
// 2f. General & per-operation refinement lemmas
// ---------------------------------------------------------------------------

/// Core Layer-2 refinement engine: any transition from `pre` to `post` preserving `safe_inv()`
/// advances the ghost ledger `h_pre` to `h_post` via a finite sequence of ledger-accepted steps
/// (`model::reachable`), preserving every kept share generation and never reusing ended loan
/// generations.
pub proof fn lemma_pool_transition_refines(
    pre: BufferPool,
    post: BufferPool,
    h_pre: PoolLedger,
    fenced_excl: spec_fn(ResourceId) -> bool,
    fenced_shares: spec_fn(ResourceId, ShareKey) -> bool,
) -> (h_post: PoolLedger)
    requires
        pre.safe_inv(),
        post.safe_inv(),
        pool_track_inv(pre, h_pre),
        shares_within_whole(post),
        h_pre.next + step_loan_budget(h_pre, post) <= u64::MAX,
    ensures
        pool_track_inv(post, h_post),
        h_post.next == h_pre.next + step_loan_budget(h_pre, post),
        model::inv(pool_abstraction(h_post)),
        model::reachable(pool_abstraction(h_pre), pool_abstraction(h_post)),
        forall|u: ResourceId, sk: ShareKey|
            #[trigger] h_pre.slots.contains_key(u)
            && unit_shapes(post).contains_key(u)
            && h_pre.slots[u].state is Shared
            && unit_shapes(post)[u].shape is Shared
            && #[trigger] h_pre.slots[u].state->shares.contains_key(sk)
            && unit_shapes(post)[u].shape->Shared_0.contains(sk) ==>
                h_post.slots[u].state is Shared
                && h_post.slots[u].state->shares.contains_key(sk)
                && h_post.slots[u].state->shares[sk] == h_pre.slots[u].state->shares[sk],
        forall|u: ResourceId, sk: ShareKey|
            #[trigger] h_pre.slots.contains_key(u)
            && unit_shapes(post).contains_key(u)
            && h_pre.slots[u].state is Shared
            && unit_shapes(post)[u].shape is Shared
            && #[trigger] h_post.slots[u].state->shares.contains_key(sk)
            && !h_pre.slots[u].state->shares.contains_key(sk) ==>
                h_pre.next <= h_post.slots[u].state->shares[sk],
        forall|u: ResourceId|
            #[trigger] h_pre.slots.contains_key(u)
            && unit_shapes(post).contains_key(u)
            && h_pre.slots[u].state is Shared
            && unit_shapes(post)[u].shape is Exclusive ==>
                h_post.slots[u].state is Exclusive
                && h_pre.next <= h_post.slots[u].state->loan,
        forall|u: ResourceId|
            #[trigger] h_pre.slots.contains_key(u)
            && unit_shapes(post).contains_key(u)
            && h_pre.slots[u].state is Exclusive
            && unit_shapes(post)[u].shape is Exclusive ==> {
                &&& h_post.slots[u].state is Exclusive
                &&& (h_pre.slots[u].state->owner == unit_shapes(post)[u].shape->Exclusive_0 ==>
                        h_post.slots[u] == h_pre.slots[u])
                &&& (h_pre.slots[u].state->owner != unit_shapes(post)[u].shape->Exclusive_0 ==>
                        h_pre.next <= h_post.slots[u].state->loan)
            },
        forall|x: ResourceId, g: Generation|
            #[trigger] h_post.slots.contains_key(x) && #[trigger] slot_has_loan(h_post.slots[x], g) ==>
                (h_pre.slots.contains_key(x) && slot_has_loan(h_pre.slots[x], g)) || h_pre.next <= g,
{
    lemma_pool_units_facts(pre);
    lemma_pool_units_facts(post);
    let target = unit_shapes(post);
    assert(target.dom() =~= pool_units(post));
    assert(target.dom().len() <= u64::MAX);
    assert forall|u: ResourceId| #[trigger] target.contains_key(u) implies shape_wf(target[u]) by {
        assert(pool_units(post).contains(u));
        let bid = block_of_unit(post, u);
        assert(block_shares(post, bid).len() <= WHOLE);
    }
    assert forall|u: ResourceId|
        #[trigger] h_pre.slots.contains_key(u) && #[trigger] target.contains_key(u)
    implies h_pre.slots[u].region == target[u].region by {
        assert(matches_shape(h_pre.slots[u], unit_shape(pre, u)));
        assert(h_pre.slots[u].region == unit_region(u));
        assert(target[u].region == unit_region(u));
    }
    let (post_slots, post_next) = lemma_slots_transition(
        h_pre.slots,
        h_pre.next,
        target,
        fenced_excl,
        fenced_shares,
    );
    let h_post = PoolLedger { slots: post_slots, next: post_next };
    lemma_slots_abstraction_inv(h_post.slots, h_post.next);
    h_post
}

/// Every `u64` peer key maps under [`borrow_peer`] into `0 .. REVOKING`, with exact inverse
/// pairing between `p` (`< REVOKING`) and `p + REVOKING` (`>= REVOKING`).
proof fn lemma_borrow_peer_props(p: u64)
    ensures
        borrow_peer(p) < REVOKING,
        p < REVOKING ==> borrow_peer(p) == p,
        p >= REVOKING ==> (
            borrow_peer(p) == (p - REVOKING) as u64
            && ((borrow_peer(p) + REVOKING) as u64) == p
        ),
{
    assert(REVOKING == 0x8000_0000_0000_0000u64);
    assert(u64::MAX == 0xFFFF_FFFF_FFFF_FFFFu64);
}

/// Under [`borrower_gone_frame`], every physical unit, its owning block, and its full ledger
/// permission shape are strictly identical between `pre` and `post`: moving a borrow key from
/// `peer` to `peer + REVOKING` preserves every normalized `CrossHostBorrow` share and changes
/// zero ledger objects or loans.
proof fn lemma_borrower_gone_frame_preserves_shapes(pre: BufferPool, post: BufferPool)
    requires
        pre.safe_inv(),
        post.safe_inv(),
        borrower_gone_frame(pre, post),
    ensures
        pool_units(post) == pool_units(pre),
        forall|obj: ResourceId| pool_units(pre).contains(obj) ==>
            block_of_unit(post, obj) == block_of_unit(pre, obj),
        unit_shapes(post) == unit_shapes(pre),
{
    lemma_pool_units_facts(pre);
    lemma_pool_units_facts(post);
    assert(pool_units(post) =~= pool_units(pre));
    assert forall|obj: ResourceId| pool_units(pre).contains(obj) implies
        block_of_unit(post, obj) == block_of_unit(pre, obj)
    by {
        assert(post.store.blocks@ == pre.store.blocks@);
    };

    pre.handoffs.borrows.lemma_wf_facts();
    post.handoffs.borrows.lemma_wf_facts();

    assert forall|bid: BlockId| block_borrow_shares(post, bid) =~= block_borrow_shares(pre, bid) by {
        assert forall|sk: ShareKey|
            block_borrow_shares(post, bid).contains(sk)
                <==> block_borrow_shares(pre, bid).contains(sk)
        by {
            if block_borrow_shares(post, bid).contains(sk) {
                let filt_post = post.handoffs.borrows.dom_spec()
                    .filter(|k: (u64, ClientId, OwnerId)| bid_seq_count(post.handoffs.borrows.map_view()[k]@, bid) > 0);
                let bk = choose|k: (u64, ClientId, OwnerId)|
                    filt_post.contains(k) && ShareKey::CrossHostBorrow(borrow_peer(k.0), k.1, k.2) == sk;
                lemma_borrow_peer_props(bk.0);
                let rp = borrow_peer(bk.0);
                let c = bk.1;
                let o = bk.2;
                assert(rp < REVOKING);
                if bk.0 < REVOKING {
                    assert(bk == (rp, c, o));
                } else {
                    assert(bk == ((rp + REVOKING) as u64, c, o));
                }
                assert(borrows_has_share(post.handoffs.borrows, rp, c, o, bid));
                assert(borrows_has_share(pre.handoffs.borrows, rp, c, o, bid));
                let filt_pre = pre.handoffs.borrows.dom_spec()
                    .filter(|k: (u64, ClientId, OwnerId)| bid_seq_count(pre.handoffs.borrows.map_view()[k]@, bid) > 0);
                if pre.handoffs.borrows.dom_spec().contains((rp, c, o))
                    && bid_seq_count(pre.handoffs.borrows.map_view()[(rp, c, o)]@, bid) > 0
                {
                    assert(filt_pre.contains((rp, c, o)));
                    assert(borrow_peer(rp) == rp);
                    assert(block_borrow_shares(pre, bid).contains(sk));
                } else {
                    let bk_rev = ((rp + REVOKING) as u64, c, o);
                    assert(filt_pre.contains(bk_rev));
                    lemma_borrow_peer_props(bk_rev.0);
                    assert(borrow_peer(bk_rev.0) == rp);
                    assert(block_borrow_shares(pre, bid).contains(sk));
                }
            }
            if block_borrow_shares(pre, bid).contains(sk) {
                let filt_pre = pre.handoffs.borrows.dom_spec()
                    .filter(|k: (u64, ClientId, OwnerId)| bid_seq_count(pre.handoffs.borrows.map_view()[k]@, bid) > 0);
                let bk = choose|k: (u64, ClientId, OwnerId)|
                    filt_pre.contains(k) && ShareKey::CrossHostBorrow(borrow_peer(k.0), k.1, k.2) == sk;
                lemma_borrow_peer_props(bk.0);
                let rp = borrow_peer(bk.0);
                let c = bk.1;
                let o = bk.2;
                assert(rp < REVOKING);
                if bk.0 < REVOKING {
                    assert(bk == (rp, c, o));
                } else {
                    assert(bk == ((rp + REVOKING) as u64, c, o));
                }
                assert(borrows_has_share(pre.handoffs.borrows, rp, c, o, bid));
                assert(borrows_has_share(post.handoffs.borrows, rp, c, o, bid));
                let filt_post = post.handoffs.borrows.dom_spec()
                    .filter(|k: (u64, ClientId, OwnerId)| bid_seq_count(post.handoffs.borrows.map_view()[k]@, bid) > 0);
                if post.handoffs.borrows.dom_spec().contains((rp, c, o))
                    && bid_seq_count(post.handoffs.borrows.map_view()[(rp, c, o)]@, bid) > 0
                {
                    assert(filt_post.contains((rp, c, o)));
                    assert(borrow_peer(rp) == rp);
                    assert(block_borrow_shares(post, bid).contains(sk));
                } else {
                    let bk_rev = ((rp + REVOKING) as u64, c, o);
                    assert(filt_post.contains(bk_rev));
                    lemma_borrow_peer_props(bk_rev.0);
                    assert(borrow_peer(bk_rev.0) == rp);
                    assert(block_borrow_shares(post, bid).contains(sk));
                }
            }
        };
    };

    assert forall|bid: BlockId| block_has_borrow(post, bid) == block_has_borrow(pre, bid) by {
        if block_has_borrow(post, bid) {
            lemma_seq_sum_pos_exists(post.handoffs.borrows.vals_spec(), f_vec_bid_refs(bid));
            let i = choose|i: int| 0 <= i < post.handoffs.borrows.vals_spec().len()
                && f_vec_bid_refs(bid)(#[trigger] post.handoffs.borrows.vals_spec()[i]) > 0;
            post.handoffs.borrows.lemma_map_view_at(i);
            let bk = post.handoffs.borrows.keys_spec()[i];
            lemma_borrow_peer_props(bk.0);
            let rp = borrow_peer(bk.0);
            let c = bk.1;
            let o = bk.2;
            if bk.0 < REVOKING {
                assert(bk == (rp, c, o));
            } else {
                assert(bk == ((rp + REVOKING) as u64, c, o));
            }
            assert(borrows_has_share(post.handoffs.borrows, rp, c, o, bid));
            assert(borrows_has_share(pre.handoffs.borrows, rp, c, o, bid));
            let bk_pre = if pre.handoffs.borrows.dom_spec().contains((rp, c, o))
                && bid_seq_count(pre.handoffs.borrows.map_view()[(rp, c, o)]@, bid) > 0
            {
                (rp, c, o)
            } else {
                ((rp + REVOKING) as u64, c, o)
            };
            let idx = choose|idx: int|
                0 <= idx < pre.handoffs.borrows.keys_spec().len()
                && pre.handoffs.borrows.keys_spec()[idx] == bk_pre;
            pre.handoffs.borrows.lemma_map_view_at(idx);
            lemma_seq_sum_at(pre.handoffs.borrows.vals_spec(), idx, f_vec_bid_refs(bid));
            assert(block_has_borrow(pre, bid));
        }
        if block_has_borrow(pre, bid) {
            lemma_seq_sum_pos_exists(pre.handoffs.borrows.vals_spec(), f_vec_bid_refs(bid));
            let i = choose|i: int| 0 <= i < pre.handoffs.borrows.vals_spec().len()
                && f_vec_bid_refs(bid)(#[trigger] pre.handoffs.borrows.vals_spec()[i]) > 0;
            pre.handoffs.borrows.lemma_map_view_at(i);
            let bk = pre.handoffs.borrows.keys_spec()[i];
            lemma_borrow_peer_props(bk.0);
            let rp = borrow_peer(bk.0);
            let c = bk.1;
            let o = bk.2;
            if bk.0 < REVOKING {
                assert(bk == (rp, c, o));
            } else {
                assert(bk == ((rp + REVOKING) as u64, c, o));
            }
            assert(borrows_has_share(pre.handoffs.borrows, rp, c, o, bid));
            assert(borrows_has_share(post.handoffs.borrows, rp, c, o, bid));
            let bk_post = if post.handoffs.borrows.dom_spec().contains((rp, c, o))
                && bid_seq_count(post.handoffs.borrows.map_view()[(rp, c, o)]@, bid) > 0
            {
                (rp, c, o)
            } else {
                ((rp + REVOKING) as u64, c, o)
            };
            let idx = choose|idx: int|
                0 <= idx < post.handoffs.borrows.keys_spec().len()
                && post.handoffs.borrows.keys_spec()[idx] == bk_post;
            post.handoffs.borrows.lemma_map_view_at(idx);
            lemma_seq_sum_at(post.handoffs.borrows.vals_spec(), idx, f_vec_bid_refs(bid));
            assert(block_has_borrow(post, bid));
        }
    };

    assert forall|bid: BlockId| block_shape_kind(post, bid) == block_shape_kind(pre, bid) by {
        assert(block_is_exclusive(post, bid) == block_is_exclusive(pre, bid));
        if block_is_exclusive(pre, bid) {
            assert(exclusive_key(post, bid) == exclusive_key(pre, bid));
        } else {
            assert(block_shares(post, bid) =~= block_shares(pre, bid));
        }
    };

    assert(unit_shapes(post) =~= unit_shapes(pre)) by {
        assert forall|obj: ResourceId| pool_units(pre).contains(obj) implies
            unit_shape(post, obj) == unit_shape(pre, obj)
        by {
            let bid = block_of_unit(pre, obj);
            assert(block_of_unit(post, obj) == bid);
            assert(block_shape_kind(post, bid) == block_shape_kind(pre, bid));
        };
    };
}

/// When `unit_shapes(post) == unit_shapes(pre)`, a matching ghost ledger `h_pre` needs zero fresh
/// generations (`step_loan_budget(h_pre, post) == 0`).
proof fn lemma_step_loan_budget_zero_same_shapes(
    h_pre: PoolLedger,
    pre: BufferPool,
    post: BufferPool,
)
    requires
        pool_track_inv(pre, h_pre),
        unit_shapes(post) == unit_shapes(pre),
    ensures
        step_loan_budget(h_pre, post) == 0,
{
    let target = unit_shapes(post);
    let kept = h_pre.slots.dom().intersect(target.dom());
    let added = target.dom().difference(h_pre.slots.dom());
    assert(target.dom() =~= h_pre.slots.dom());
    assert(added =~= Set::<ResourceId>::empty());
    assert(kept =~= h_pre.slots.dom());
    lemma_set_sum_empty(|u: ResourceId| slot_add_gens(target[u]));
    assert forall|u: ResourceId| kept.contains(u) implies
        slot_update_gens(h_pre.slots[u], target[u]) == 0
    by {
        assert(matches_shape(h_pre.slots[u], unit_shapes(pre)[u]));
        match (h_pre.slots[u].state, target[u].shape) {
            (UnitState::Shared { shares }, UnitShapeKind::Shared(sh)) => {
                assert(shares.dom() =~= sh);
                assert(sh.difference(shares.dom()) =~= Set::<ShareKey>::empty());
            }
            _ => {}
        }
    };
    lemma_set_sum_zero(kept, |u: ResourceId| slot_update_gens(h_pre.slots[u], target[u]));
}

/// **Machine-Step Refinement**: every [`Machine::take`] step of [`BufferPool`] (all 27 [`Input`]
/// variants, including segmented maintenance [`Input::StepMaintenance`]) refines
/// `ledger::model::reachable` directly on concrete [`BufferPool`] state.
///
/// - [`Input::BorrowerGone`] is proved to be an exact 0-step stutter (`h_post == h_pre`) directly
///   from `BufferPool::borrower_gone`'s executable frame (`borrower_gone_frame`), ending zero
///   loans.
/// - [`Input::Revoked(answer)`] fences strictly the single revoked `ShareKey::CrossHostBorrow`
///   bound to `answer.spec_key()` via `Step::End { status: None }`.
/// - Every other input (including [`Input::StepMaintenance`], [`Input::Lost`], and [`Input::Tick`])
///   performs zero unfenced ends (`fenced_excl = false`, `fenced_shares = false`).
pub proof fn lemma_machine_step_refines(
    pre: BufferPool,
    post: BufferPool,
    input: Input,
    h_pre: PoolLedger,
) -> (h_post: PoolLedger)
    requires
        <BufferPool as Machine>::spec_step(pre, post, input),
        pool_track_inv(pre, h_pre),
        shares_within_whole(post),
        h_pre.next + step_loan_budget(h_pre, post) <= u64::MAX,
    ensures
        pool_track_inv(post, h_post),
        h_post.next == h_pre.next + step_loan_budget(h_pre, post),
        input is BorrowerGone ==> h_post == h_pre,
        model::inv(pool_abstraction(h_post)),
        model::reachable(pool_abstraction(h_pre), pool_abstraction(h_post)),
        forall|u: ResourceId, sk: ShareKey|
            #[trigger] h_pre.slots.contains_key(u)
            && unit_shapes(post).contains_key(u)
            && h_pre.slots[u].state is Shared
            && unit_shapes(post)[u].shape is Shared
            && #[trigger] h_pre.slots[u].state->shares.contains_key(sk)
            && unit_shapes(post)[u].shape->Shared_0.contains(sk) ==>
                h_post.slots[u].state is Shared
                && h_post.slots[u].state->shares.contains_key(sk)
                && h_post.slots[u].state->shares[sk] == h_pre.slots[u].state->shares[sk],
        forall|u: ResourceId, sk: ShareKey|
            #[trigger] h_pre.slots.contains_key(u)
            && unit_shapes(post).contains_key(u)
            && h_pre.slots[u].state is Shared
            && unit_shapes(post)[u].shape is Shared
            && #[trigger] h_post.slots[u].state->shares.contains_key(sk)
            && !h_pre.slots[u].state->shares.contains_key(sk) ==>
                h_pre.next <= h_post.slots[u].state->shares[sk],
        forall|u: ResourceId|
            #[trigger] h_pre.slots.contains_key(u)
            && unit_shapes(post).contains_key(u)
            && h_pre.slots[u].state is Shared
            && unit_shapes(post)[u].shape is Exclusive ==>
                h_post.slots[u].state is Exclusive
                && h_pre.next <= h_post.slots[u].state->loan,
        forall|u: ResourceId|
            #[trigger] h_pre.slots.contains_key(u)
            && unit_shapes(post).contains_key(u)
            && h_pre.slots[u].state is Exclusive
            && unit_shapes(post)[u].shape is Exclusive ==> {
                &&& h_post.slots[u].state is Exclusive
                &&& (h_pre.slots[u].state->owner == unit_shapes(post)[u].shape->Exclusive_0 ==>
                        h_post.slots[u] == h_pre.slots[u])
                &&& (h_pre.slots[u].state->owner != unit_shapes(post)[u].shape->Exclusive_0 ==>
                        h_pre.next <= h_post.slots[u].state->loan)
            },
        forall|x: ResourceId, g: Generation|
            #[trigger] h_post.slots.contains_key(x) && #[trigger] slot_has_loan(h_post.slots[x], g) ==>
                (h_pre.slots.contains_key(x) && slot_has_loan(h_pre.slots[x], g)) || h_pre.next <= g,
{
    match input {
        Input::BorrowerGone { .. } => {
            // `BufferPool::borrower_gone` preserves every unit shape verbatim: literal 0-step stutter.
            reveal(super::machine::spec_step_frame);
            lemma_borrower_gone_frame_preserves_shapes(pre, post);
            lemma_step_loan_budget_zero_same_shapes(h_pre, pre, post);
            lemma_slots_abstraction_inv(h_pre.slots, h_pre.next);
            lemma_reachable_refl(pool_abstraction(h_pre));
            h_pre
        }
        Input::Revoked(answer) => {
            // Revocation ends ONLY the specific revoked cross-host share via `Step::End { status: None }`.
            let rev_key = answer.spec_key();
            lemma_pool_transition_refines(
                pre,
                post,
                h_pre,
                |_u: ResourceId| false,
                |_u: ResourceId, sk: ShareKey| sk == ShareKey::CrossHostBorrow(rev_key.0, rev_key.1, rev_key.2),
            )
        }
        _ => lemma_pool_transition_refines(
            pre,
            post,
            h_pre,
            |_u: ResourceId| false,
            |_u: ResourceId, _sk: ShareKey| false,
        ),
    }
}

/// Per-operation refinement: session admission (`Input::Admit`).
pub proof fn lemma_admit_refines(
    pre: BufferPool,
    post: BufferPool,
    client: ClientId,
    open: crate::storage::Open,
    h_pre: PoolLedger,
) -> (h_post: PoolLedger)
    requires
        <BufferPool as Machine>::spec_step(pre, post, Input::Admit { client, open }),
        pool_track_inv(pre, h_pre),
        shares_within_whole(post),
        h_pre.next + step_loan_budget(h_pre, post) <= u64::MAX,
    ensures
        pool_track_inv(post, h_post),
        model::reachable(pool_abstraction(h_pre), pool_abstraction(h_post)),
{
    lemma_machine_step_refines(pre, post, Input::Admit { client, open }, h_pre)
}

/// Per-operation refinement: session close (`Input::Close`, bounded or synchronous).
pub proof fn lemma_close_refines(
    pre: BufferPool,
    post: BufferPool,
    client: ClientId,
    budget: usize,
    h_pre: PoolLedger,
) -> (h_post: PoolLedger)
    requires
        <BufferPool as Machine>::spec_step(pre, post, Input::Close { client, budget }),
        pool_track_inv(pre, h_pre),
        shares_within_whole(post),
        h_pre.next + step_loan_budget(h_pre, post) <= u64::MAX,
    ensures
        pool_track_inv(post, h_post),
        model::reachable(pool_abstraction(h_pre), pool_abstraction(h_post)),
{
    lemma_machine_step_refines(pre, post, Input::Close { client, budget }, h_pre)
}

/// Per-operation refinement: queue-pair request (`Input::Request`, bounded or synchronous:
/// `Attach`, `Detach`, `Grow`, `Truncate`, `Shrink`, `Commit`, `Pin`, `Unpin`, `Clone`, `Load`,
/// `Store`, `Put`, `Prefetch`, `Save`, `Restore`, `Lend`, `Import`, `Take`, `Replicate`, `Finish`,
/// `Evict`, `SetTarget`, ...).
pub proof fn lemma_request_refines(
    pre: BufferPool,
    post: BufferPool,
    queue: QueueId,
    id: RequestId,
    request: crate::storage::Request,
    budget: usize,
    h_pre: PoolLedger,
) -> (h_post: PoolLedger)
    requires
        <BufferPool as Machine>::spec_step(pre, post, Input::Request { queue, id, request, budget }),
        pool_track_inv(pre, h_pre),
        shares_within_whole(post),
        h_pre.next + step_loan_budget(h_pre, post) <= u64::MAX,
    ensures
        pool_track_inv(post, h_post),
        model::reachable(pool_abstraction(h_pre), pool_abstraction(h_post)),
{
    lemma_machine_step_refines(pre, post, Input::Request { queue, id, request, budget }, h_pre)
}

/// Per-operation refinement: bounded maintenance slice (`Input::StepMaintenance`).
pub proof fn lemma_step_maintenance_refines(
    pre: BufferPool,
    post: BufferPool,
    budget: usize,
    h_pre: PoolLedger,
) -> (h_post: PoolLedger)
    requires
        <BufferPool as Machine>::spec_step(pre, post, Input::StepMaintenance { budget }),
        pool_track_inv(pre, h_pre),
        shares_within_whole(post),
        h_pre.next + step_loan_budget(h_pre, post) <= u64::MAX,
    ensures
        pool_track_inv(post, h_post),
        model::reachable(pool_abstraction(h_pre), pool_abstraction(h_post)),
{
    lemma_machine_step_refines(pre, post, Input::StepMaintenance { budget }, h_pre)
}

/// Per-operation refinement: device completion stamp advance (`Input::Advance`), settling due
/// `Deferred::Release`, `Deferred::Commit`, `Deferred::Lend`, `Deferred::Finish`, and
/// `Deferred::Replicate` items.
pub proof fn lemma_advance_refines(
    pre: BufferPool,
    post: BufferPool,
    client: ClientId,
    group: GroupId,
    completed: u64,
    h_pre: PoolLedger,
) -> (h_post: PoolLedger)
    requires
        <BufferPool as Machine>::spec_step(pre, post, Input::Advance { client, group, completed }),
        pool_track_inv(pre, h_pre),
        shares_within_whole(post),
        h_pre.next + step_loan_budget(h_pre, post) <= u64::MAX,
    ensures
        pool_track_inv(post, h_post),
        model::reachable(pool_abstraction(h_pre), pool_abstraction(h_post)),
{
    lemma_machine_step_refines(pre, post, Input::Advance { client, group, completed }, h_pre)
}

/// Per-operation refinement: host monotonic clock tick (`Input::Tick`).
pub proof fn lemma_tick_refines(
    pre: BufferPool,
    post: BufferPool,
    now: u64,
    h_pre: PoolLedger,
) -> (h_post: PoolLedger)
    requires
        <BufferPool as Machine>::spec_step(pre, post, Input::Tick(now)),
        pool_track_inv(pre, h_pre),
        shares_within_whole(post),
        h_pre.next + step_loan_budget(h_pre, post) <= u64::MAX,
    ensures
        pool_track_inv(post, h_post),
        model::reachable(pool_abstraction(h_pre), pool_abstraction(h_post)),
{
    lemma_machine_step_refines(pre, post, Input::Tick(now), h_pre)
}

/// Per-operation refinement: copy task progress (`Input::Done`).
pub proof fn lemma_done_refines(
    pre: BufferPool,
    post: BufferPool,
    queue: QueueId,
    request: RequestId,
    tokens: u16,
    h_pre: PoolLedger,
) -> (h_post: PoolLedger)
    requires
        <BufferPool as Machine>::spec_step(pre, post, Input::Done { queue, request, tokens }),
        pool_track_inv(pre, h_pre),
        shares_within_whole(post),
        h_pre.next + step_loan_budget(h_pre, post) <= u64::MAX,
    ensures
        pool_track_inv(post, h_post),
        model::reachable(pool_abstraction(h_pre), pool_abstraction(h_post)),
{
    lemma_machine_step_refines(pre, post, Input::Done { queue, request, tokens }, h_pre)
}

/// Per-operation refinement: copy task completion (`Input::Ended`).
pub proof fn lemma_ended_refines(
    pre: BufferPool,
    post: BufferPool,
    queue: QueueId,
    request: RequestId,
    ok: bool,
    h_pre: PoolLedger,
) -> (h_post: PoolLedger)
    requires
        <BufferPool as Machine>::spec_step(pre, post, Input::Ended { queue, request, ok }),
        pool_track_inv(pre, h_pre),
        shares_within_whole(post),
        h_pre.next + step_loan_budget(h_pre, post) <= u64::MAX,
    ensures
        pool_track_inv(post, h_post),
        model::reachable(pool_abstraction(h_pre), pool_abstraction(h_post)),
{
    lemma_machine_step_refines(pre, post, Input::Ended { queue, request, ok }, h_pre)
}

/// Per-operation refinement: copy task executor loss (`Input::Lost`).
pub proof fn lemma_lost_refines(
    pre: BufferPool,
    post: BufferPool,
    queue: QueueId,
    request: RequestId,
    h_pre: PoolLedger,
) -> (h_post: PoolLedger)
    requires
        <BufferPool as Machine>::spec_step(pre, post, Input::Lost { queue, request }),
        pool_track_inv(pre, h_pre),
        shares_within_whole(post),
        h_pre.next + step_loan_budget(h_pre, post) <= u64::MAX,
    ensures
        pool_track_inv(post, h_post),
        model::reachable(pool_abstraction(h_pre), pool_abstraction(h_post)),
{
    lemma_machine_step_refines(pre, post, Input::Lost { queue, request }, h_pre)
}

/// Per-operation refinement: trial update commit (`Input::CommitUpdate`) and rollback
/// (`Input::RollBack`).
pub proof fn lemma_trial_epoch_refines(
    pre: BufferPool,
    post: BufferPool,
    input: Input,
    h_pre: PoolLedger,
) -> (h_post: PoolLedger)
    requires
        input is CommitUpdate || input is RollBack,
        <BufferPool as Machine>::spec_step(pre, post, input),
        pool_track_inv(pre, h_pre),
        shares_within_whole(post),
        h_pre.next + step_loan_budget(h_pre, post) <= u64::MAX,
    ensures
        pool_track_inv(post, h_post),
        model::reachable(pool_abstraction(h_pre), pool_abstraction(h_post)),
{
    lemma_machine_step_refines(pre, post, input, h_pre)
}

/// Per-operation refinement: KV-program host-copy hold and release (`Input::Hold`,
/// `Input::ReleaseHolds`).
pub proof fn lemma_host_holds_refines(
    pre: BufferPool,
    post: BufferPool,
    input: Input,
    h_pre: PoolLedger,
) -> (h_post: PoolLedger)
    requires
        input is Hold || input is ReleaseHolds,
        <BufferPool as Machine>::spec_step(pre, post, input),
        pool_track_inv(pre, h_pre),
        shares_within_whole(post),
        h_pre.next + step_loan_budget(h_pre, post) <= u64::MAX,
    ensures
        pool_track_inv(post, h_post),
        model::reachable(pool_abstraction(h_pre), pool_abstraction(h_post)),
{
    lemma_machine_step_refines(pre, post, input, h_pre)
}

/// Per-operation refinement: region segment and host-region lifecycle (`GrantSegments`,
/// `WithdrawSegment`, `RetireRegion`, `AttachHost`, `DetachHost`, `Reply`).
pub proof fn lemma_region_and_reply_refines(
    pre: BufferPool,
    post: BufferPool,
    input: Input,
    h_pre: PoolLedger,
) -> (h_post: PoolLedger)
    requires
        input is GrantSegments || input is WithdrawSegment || input is RetireRegion
            || input is AttachHost || input is DetachHost || input is Reply,
        <BufferPool as Machine>::spec_step(pre, post, input),
        pool_track_inv(pre, h_pre),
        shares_within_whole(post),
        h_pre.next + step_loan_budget(h_pre, post) <= u64::MAX,
    ensures
        pool_track_inv(post, h_post),
        model::reachable(pool_abstraction(h_pre), pool_abstraction(h_post)),
{
    lemma_machine_step_refines(pre, post, input, h_pre)
}

/// Per-operation refinement: cross-host borrow, follow, give-back, release, disconnect, and
/// revocation (`Borrow`, `BorrowFollow`, `FollowBatch`, `FollowEnded`, `GiveBack`,
/// `ReleaseBorrows`, `BorrowerGone`, `Revoked`).
pub proof fn lemma_handoff_refines(
    pre: BufferPool,
    post: BufferPool,
    input: Input,
    h_pre: PoolLedger,
) -> (h_post: PoolLedger)
    requires
        input is Borrow || input is BorrowFollow || input is FollowBatch || input is FollowEnded
            || input is GiveBack || input is ReleaseBorrows || input is BorrowerGone
            || input is Revoked,
        <BufferPool as Machine>::spec_step(pre, post, input),
        pool_track_inv(pre, h_pre),
        shares_within_whole(post),
        h_pre.next + step_loan_budget(h_pre, post) <= u64::MAX,
    ensures
        pool_track_inv(post, h_post),
        model::reachable(pool_abstraction(h_pre), pool_abstraction(h_post)),
{
    lemma_machine_step_refines(pre, post, input, h_pre)
}

// ---------------------------------------------------------------------------
// 2g. Explicit Cross-Host Disconnect, Return, and Fencing Reclamation Proofs
// ---------------------------------------------------------------------------

/// Layer-1 helper: if a shared loan `(obj, sk)` with generation `g` is absent from `h_post`
/// (either `obj` was freed or `sk` was removed from `obj`'s shares) under the monotonicity
/// postconditions of `lemma_slots_transition`, then `g` is absent from `m_post` and permanently
/// dead in every future reachable ledger state (via `model::lemma_reachable` and
/// `theorems::theorem_reclamation`).
proof fn lemma_removed_share_dead_forever(
    h_pre: PoolLedger,
    h_post: PoolLedger,
    obj: ResourceId,
    sk: ShareKey,
)
    requires
        slots_inv(h_pre.slots, h_pre.next),
        slots_inv(h_post.slots, h_post.next),
        h_pre.next <= h_post.next,
        h_pre.slots.contains_key(obj),
        h_pre.slots[obj].state is Shared,
        h_pre.slots[obj].state->shares.contains_key(sk),
        !h_post.slots.contains_key(obj)
            || match h_post.slots[obj].state {
                UnitState::Idle { .. } => true,
                UnitState::Exclusive { loan, .. } => h_pre.next <= loan,
                UnitState::Shared { shares } => {
                    &&& !shares.contains_key(sk)
                    &&& forall|sk2: ShareKey| #[trigger] shares.contains_key(sk2) ==>
                        if h_pre.slots[obj].state->shares.contains_key(sk2) {
                            shares[sk2] == h_pre.slots[obj].state->shares[sk2]
                        } else {
                            h_pre.next <= shares[sk2]
                        }
                }
            },
        forall|x: ResourceId, g: Generation|
            #[trigger] h_post.slots.contains_key(x) && #[trigger] slot_has_loan(h_post.slots[x], g) ==>
                (h_pre.slots.contains_key(x) && slot_has_loan(h_pre.slots[x], g)) || h_pre.next <= g,
    ensures
        ({
            let g = h_pre.slots[obj].state->shares[sk];
            let m_post = pool_abstraction(h_post);
            &&& !m_post.loans.contains_key(g)
            &&& !m_post.fragments.contains_key((g, obj))
            &&& forall|m_future: View| #[trigger] model::reachable(m_post, m_future) ==> {
                &&& !m_future.loans.contains_key(g)
                &&& !m_future.fragments.contains_key((g, obj))
                &&& forall|s2: Step, m2: View|
                    completes(s2, g) && #[trigger] model::step(m_future, m2, s2) ==>
                        !model::accepted(m_future, s2) && m2 == m_future
            }
        }),
{
    let g = h_pre.slots[obj].state->shares[sk];
    let m_post = pool_abstraction(h_post);
    lemma_slots_abstraction_inv(h_post.slots, h_post.next);
    lemma_abstraction_of_facts(h_post.slots, h_post.next);
    assert(g < h_pre.next);

    assert(!m_post.loans.contains_key(g)) by {
        if m_post.loans.contains_key(g) {
            let x = choose|x: ResourceId| #[trigger] h_post.slots.contains_key(x) && slot_has_loan(h_post.slots[x], g);
            if x != obj {
                lemma_loan_owner(h_pre.slots, h_pre.next, obj, g);
                assert(h_pre.slots.contains_key(x) && slot_has_loan(h_pre.slots[x], g));
                assert(!slot_has_loan(h_pre.slots[x], g));
            } else {
                match h_post.slots[obj].state {
                    UnitState::Idle { .. } => assert(false),
                    UnitState::Exclusive { loan, .. } => assert(false),
                    UnitState::Shared { shares } => {
                        let sk2 = choose|sk2: ShareKey| #[trigger] shares.contains_key(sk2) && shares[sk2] == g;
                        assert(sk2 != sk);
                        if h_pre.slots[obj].state->shares.contains_key(sk2) {
                            assert(shares[sk2] == h_pre.slots[obj].state->shares[sk2]);
                            assert(h_pre.slots[obj].state->shares[sk2] != h_pre.slots[obj].state->shares[sk]);
                        } else {
                            assert(h_pre.next <= shares[sk2]);
                        }
                        assert(false);
                    }
                }
            }
        }
    }
    assert(!m_post.fragments.contains_key((g, obj)));

    assert forall|m_future: View| #[trigger] model::reachable(m_post, m_future) implies {
        &&& !m_future.loans.contains_key(g)
        &&& !m_future.fragments.contains_key((g, obj))
        &&& forall|s2: Step, m2: View|
            completes(s2, g) && #[trigger] model::step(m_future, m2, s2) ==>
                !model::accepted(m_future, s2) && m2 == m_future
    } by {
        model::lemma_reachable(m_post, m_future);
        assert(g < m_post.next);
        assert(!m_future.loans.contains_key(g));
        if m_future.fragments.contains_key((g, obj)) {
            assert(fragment_valid(m_future, (g, obj)));
        }
        assert forall|s2: Step, m2: View|
            completes(s2, g) && #[trigger] model::step(m_future, m2, s2)
        implies !model::accepted(m_future, s2) && m2 == m_future by {
            theorems::theorem_reclamation(m_future, m2, s2);
        }
    }
}

/// Concrete helper: if no borrow entry matching `(peer, client, owner)` (active or revoking)
/// references `bid` in `post`, then `ShareKey::CrossHostBorrow(peer, client, owner)` is not in
/// `block_shares(post, bid)`.
proof fn lemma_cross_host_share_absent(
    post: BufferPool,
    peer: u64,
    client: ClientId,
    owner: OwnerId,
    bid: BlockId,
)
    requires
        forall|p2: u64|
            borrow_peer(p2) == peer && #[trigger] post.handoffs.borrows.dom_spec().contains((p2, client, owner)) ==>
                bid_seq_count(post.handoffs.borrows.map_view()[(p2, client, owner)]@, bid) == 0,
    ensures
        !block_shares(post, bid).contains(ShareKey::CrossHostBorrow(peer, client, owner)),
{
    let sk = ShareKey::CrossHostBorrow(peer, client, owner);
    if block_shares(post, bid).contains(sk) {
        assert(block_borrow_shares(post, bid).contains(sk));
        let filt = post.handoffs.borrows.dom_spec()
            .filter(|z: (u64, ClientId, OwnerId)| bid_seq_count(post.handoffs.borrows.map_view()[z]@, bid) > 0);
        let bk2 = choose|z: (u64, ClientId, OwnerId)|
            filt.contains(z) && ShareKey::CrossHostBorrow(borrow_peer(z.0), z.1, z.2) == sk;
        assert(borrow_peer(bk2.0) == peer && bk2.1 == client && bk2.2 == owner);
        assert(bid_seq_count(post.handoffs.borrows.map_view()[(bk2.0, client, owner)]@, bid) == 0);
        assert(false);
    }
}

/// Layer-1 helper: if a shared loan `(obj, sk)` keeps the same generation in `h_post`, its ledger
/// loan record and fragment in `pool_abstraction(h_post)` are identical to `pool_abstraction(h_pre)`.
proof fn lemma_preserved_share_unchanged(
    h_pre: PoolLedger,
    h_post: PoolLedger,
    obj: ResourceId,
    sk: ShareKey,
)
    requires
        slots_inv(h_pre.slots, h_pre.next),
        slots_inv(h_post.slots, h_post.next),
        h_pre.slots.contains_key(obj),
        h_pre.slots[obj].state is Shared,
        h_pre.slots[obj].state->shares.contains_key(sk),
        h_post.slots.contains_key(obj),
        h_post.slots[obj].state is Shared,
        h_post.slots[obj].state->shares.contains_key(sk),
        h_post.slots[obj].state->shares[sk] == h_pre.slots[obj].state->shares[sk],
    ensures
        ({
            let g = h_pre.slots[obj].state->shares[sk];
            let m_pre = pool_abstraction(h_pre);
            let m_post = pool_abstraction(h_post);
            &&& m_pre.loans.contains_key(g)
            &&& m_pre.loans[g].term == share_term(sk)
            &&& m_post.loans.contains_key(g)
            &&& m_post.loans[g] == m_pre.loans[g]
            &&& m_post.fragments.contains_key((g, obj))
            &&& m_post.fragments[(g, obj)] == m_pre.fragments[(g, obj)]
        }),
{
    lemma_abstraction_of_facts(h_pre.slots, h_pre.next);
    lemma_abstraction_of_facts(h_post.slots, h_post.next);
    lemma_loan_share_key(h_pre.slots, h_pre.next, obj, sk);
    lemma_loan_share_key(h_post.slots, h_post.next, obj, sk);
}

/// **Cross-Host Disconnect Preservation (`Input::BorrowerGone`, Rule 3)** — zero post-state
/// hypotheses:
/// Directly from `<BufferPool as Machine>::spec_step(pre, post, Input::BorrowerGone { peer })`
/// (which carries `BufferPool::borrower_gone`'s proved executable frame `borrower_gone_frame`),
/// disconnecting `peer` is a literal 0-step stutter (`h_post == h_pre`): every unit of every
/// borrowed block `bid` keeps its exact live `Lifetime::CrossHost` loan generation `g` untouched and
/// remains `!can_free`.
pub(crate) proof fn lemma_borrower_gone_preserves_cross_host_loan(
    pre: BufferPool,
    post: BufferPool,
    h_pre: PoolLedger,
    peer: u64,
    client: ClientId,
    owner: OwnerId,
    bid: BlockId,
    k: int,
    u: u32,
) -> (h_post: PoolLedger)
    requires
        <BufferPool as Machine>::spec_step(pre, post, Input::BorrowerGone { peer }),
        pool_track_inv(pre, h_pre),
        peer < REVOKING,
        pre.handoffs.borrows.dom_spec().contains((peer, client, owner)),
        bid_seq_count(pre.handoffs.borrows.map_view()[(peer, client, owner)]@, bid) > 0,
        (bid as int) < pre.store.blocks@.len(),
        pre.store.blocks@[bid as int].is_some(),
        0 <= k < pre.store.blocks@[bid as int].unwrap().runs@.len(),
        pre.store.blocks@[bid as int].unwrap().runs@[k].unit_set().contains(u as int),
    ensures
        h_post == h_pre,
        pool_track_inv(post, h_post),
        model::reachable(pool_abstraction(h_pre), pool_abstraction(h_post)),
        ({
            let r = pre.store.blocks@[bid as int].unwrap().runs@[k].region;
            let obj = unit_id(r, u);
            let sk = ShareKey::CrossHostBorrow(peer, client, owner);
            let m_pre = pool_abstraction(h_pre);
            let m_post = pool_abstraction(h_post);
            &&& h_pre.slots.contains_key(obj)
            &&& h_pre.slots[obj].state is Shared
            &&& h_pre.slots[obj].state->shares.contains_key(sk)
            &&& {
                let g = h_pre.slots[obj].state->shares[sk];
                &&& m_pre.loans.contains_key(g)
                &&& m_pre.loans[g].term == Lifetime::CrossHost
                &&& m_post.loans.contains_key(g)
                &&& m_post.loans[g] == m_pre.loans[g]
                &&& m_post.fragments.contains_key((g, obj))
                &&& m_post.fragments[(g, obj)] == m_pre.fragments[(g, obj)]
                &&& !can_free(m_post, obj)
            }
        }),
{
    reveal(super::machine::spec_step_frame);
    let bk_pre = (peer, client, owner);
    assert(borrow_peer(peer) == peer);
    lemma_cross_host_borrow_uses_cross_host_term(pre, h_pre, bk_pre, bid, k, u);
    lemma_borrower_gone_frame_preserves_shapes(pre, post);
    lemma_slots_abstraction_inv(h_pre.slots, h_pre.next);
    lemma_reachable_refl(pool_abstraction(h_pre));
    let r = pre.store.blocks@[bid as int].unwrap().runs@[k].region;
    let obj = unit_id(r, u);
    let sk = ShareKey::CrossHostBorrow(peer, client, owner);
    lemma_preserved_share_unchanged(h_pre, h_pre, obj, sk);
    h_pre
}

/// **Cross-Host Fencing Reclamation Theorem (`Input::Revoked`)** — zero post-state hypotheses:
/// Directly from `<BufferPool as Machine>::spec_step(pre, post, Input::Revoked(answer))` with
/// `answer.spec_key() == (peer, client, owner)` and pure pre-state absence of an active
/// `(peer, client, owner)` borrow, `BufferPool::revoked`'s executable frame
/// (`borrow_released_frame`) removes `(peer + REVOKING, client, owner)` globally without
/// reintroducing `(peer, client, owner)`. Therefore the `Lifetime::CrossHost` loan `g` on every unit
/// of `bid` ends via accepted `Step::End { generation: g, status: None }`, fragment `(g, obj)` is
/// reclaimed immediately, and `g` stays permanently dead in every future reachable ledger state.
#[verifier::spinoff_prover]
pub(crate) proof fn lemma_revoked_ends_cross_host_loan(
    pre: BufferPool,
    post: BufferPool,
    answer: super::Revoked,
    h_pre: PoolLedger,
    peer: u64,
    client: ClientId,
    owner: OwnerId,
    bid: BlockId,
    k: int,
    u: u32,
) -> (h_post: PoolLedger)
    requires
        <BufferPool as Machine>::spec_step(pre, post, Input::Revoked(answer)),
        pool_track_inv(pre, h_pre),
        shares_within_whole(post),
        h_pre.next + step_loan_budget(h_pre, post) <= u64::MAX,
        peer < REVOKING,
        answer.spec_key() == (peer, client, owner),
        !pre.handoffs.borrows.dom_spec().contains((peer, client, owner)),
        pre.handoffs.borrows.dom_spec().contains(((peer + REVOKING) as u64, client, owner)),
        bid_seq_count(pre.handoffs.borrows.map_view()[((peer + REVOKING) as u64, client, owner)]@, bid) > 0,
        (bid as int) < pre.store.blocks@.len(),
        pre.store.blocks@[bid as int].is_some(),
        0 <= k < pre.store.blocks@[bid as int].unwrap().runs@.len(),
        pre.store.blocks@[bid as int].unwrap().runs@[k].unit_set().contains(u as int),
    ensures
        pool_track_inv(post, h_post),
        model::reachable(pool_abstraction(h_pre), pool_abstraction(h_post)),
        ({
            let r = pre.store.blocks@[bid as int].unwrap().runs@[k].region;
            let obj = unit_id(r, u);
            let sk = ShareKey::CrossHostBorrow(peer, client, owner);
            let m_pre = pool_abstraction(h_pre);
            let m_post = pool_abstraction(h_post);
            &&& h_pre.slots.contains_key(obj)
            &&& h_pre.slots[obj].state is Shared
            &&& h_pre.slots[obj].state->shares.contains_key(sk)
            &&& {
                let g = h_pre.slots[obj].state->shares[sk];
                let st = Step::End { generation: g, status: None };
                &&& m_pre.loans.contains_key(g)
                &&& m_pre.loans[g].holder == remote_holder(peer)
                &&& m_pre.loans[g].term == Lifetime::CrossHost
                &&& model::accepted(m_pre, st)
                &&& !m_post.loans.contains_key(g)
                &&& !m_post.fragments.contains_key((g, obj))
                &&& forall|m_future: View| #[trigger] model::reachable(m_post, m_future) ==> {
                    &&& !m_future.loans.contains_key(g)
                    &&& !m_future.fragments.contains_key((g, obj))
                    &&& forall|s2: Step, m2: View|
                        completes(s2, g) && #[trigger] model::step(m_future, m2, s2) ==>
                            !model::accepted(m_future, s2) && m2 == m_future
                }
            }
        }),
{
    reveal(super::machine::spec_step_frame);
    let bk_pre = ((peer + REVOKING) as u64, client, owner);
    lemma_borrow_peer_props(bk_pre.0);
    assert(borrow_peer(bk_pre.0) == peer);
    lemma_cross_host_borrow_uses_cross_host_term(pre, h_pre, bk_pre, bid, k, u);

    let r = pre.store.blocks@[bid as int].unwrap().runs@[k].region;
    let obj = unit_id(r, u);
    let sk = ShareKey::CrossHostBorrow(peer, client, owner);
    let g = h_pre.slots[obj].state->shares[sk];
    lemma_slots_end_share(h_pre.slots, h_pre.next, obj, sk, true);
    assert(model::accepted(pool_abstraction(h_pre), Step::End { generation: g, status: None }));

    let h_post = lemma_machine_step_refines(pre, post, Input::Revoked(answer), h_pre);
    lemma_removed_cross_host_key_dead(pre, post, h_pre, h_post, peer, client, owner, obj);
    h_post
}

/// Shared structural helper: once `post.handoffs.borrows` contains neither `(peer, client, owner)`
/// nor `(peer + REVOKING, client, owner)`, `ShareKey::CrossHostBorrow(peer, client, owner)` is
/// absent from every block in `post` and its pre-state loan generation is permanently dead.
proof fn lemma_removed_cross_host_key_dead(
    pre: BufferPool,
    post: BufferPool,
    h_pre: PoolLedger,
    h_post: PoolLedger,
    peer: u64,
    client: ClientId,
    owner: OwnerId,
    obj: ResourceId,
)
    requires
        pre.safe_inv(),
        post.safe_inv(),
        pool_track_inv(pre, h_pre),
        pool_track_inv(post, h_post),
        h_pre.next <= h_post.next,
        peer < REVOKING,
        !post.handoffs.borrows.dom_spec().contains((peer, client, owner)),
        !post.handoffs.borrows.dom_spec().contains(((peer + REVOKING) as u64, client, owner)),
        h_pre.slots.contains_key(obj),
        h_pre.slots[obj].state is Shared,
        h_pre.slots[obj].state->shares.contains_key(ShareKey::CrossHostBorrow(peer, client, owner)),
        h_post.slots.contains_key(obj) ==> match h_post.slots[obj].state {
            UnitState::Idle { .. } => true,
            UnitState::Exclusive { loan, .. } => h_pre.next <= loan,
            UnitState::Shared { shares } => forall|sk2: ShareKey| #[trigger] shares.contains_key(sk2) ==>
                if h_pre.slots[obj].state->shares.contains_key(sk2) {
                    shares[sk2] == h_pre.slots[obj].state->shares[sk2]
                } else {
                    h_pre.next <= shares[sk2]
                },
        },
        forall|x: ResourceId, g: Generation|
            #[trigger] h_post.slots.contains_key(x) && #[trigger] slot_has_loan(h_post.slots[x], g) ==>
                (h_pre.slots.contains_key(x) && slot_has_loan(h_pre.slots[x], g)) || h_pre.next <= g,
    ensures
        ({
            let sk = ShareKey::CrossHostBorrow(peer, client, owner);
            let g = h_pre.slots[obj].state->shares[sk];
            let m_post = pool_abstraction(h_post);
            &&& !m_post.loans.contains_key(g)
            &&& !m_post.fragments.contains_key((g, obj))
            &&& forall|m_future: View| #[trigger] model::reachable(m_post, m_future) ==> {
                &&& !m_future.loans.contains_key(g)
                &&& !m_future.fragments.contains_key((g, obj))
                &&& forall|s2: Step, m2: View|
                    completes(s2, g) && #[trigger] model::step(m_future, m2, s2) ==>
                        !model::accepted(m_future, s2) && m2 == m_future
            }
        }),
{
    let sk = ShareKey::CrossHostBorrow(peer, client, owner);
    if h_post.slots.contains_key(obj) {
        assert(matches_shape(h_post.slots[obj], unit_shapes(post)[obj]));
        let bid2 = block_of_unit(post, obj);
        assert forall|p2: u64|
            borrow_peer(p2) == peer && #[trigger] post.handoffs.borrows.dom_spec().contains((p2, client, owner))
        implies bid_seq_count(post.handoffs.borrows.map_view()[(p2, client, owner)]@, bid2) == 0 by {
            lemma_borrow_peer_props(p2);
            if p2 < REVOKING {
                assert((p2, client, owner) == (peer, client, owner));
            } else {
                assert((p2, client, owner) == ((peer + REVOKING) as u64, client, owner));
            }
            assert(false);
        };
        lemma_cross_host_share_absent(post, peer, client, owner, bid2);
        match h_post.slots[obj].state {
            UnitState::Idle { .. } => {}
            UnitState::Exclusive { .. } => {
                assert(unit_shapes(post)[obj].shape is Exclusive);
            }
            UnitState::Shared { shares } => {
                assert(unit_shapes(post)[obj].shape is Shared);
                assert(!shares.contains_key(sk));
            }
        }
    }
    lemma_removed_share_dead_forever(h_pre, h_post, obj, sk);
}

/// **Cross-Host Normal Return Theorem (`Input::ReleaseBorrows`)** — zero post-state hypotheses:
/// Directly from `<BufferPool as Machine>::spec_step(pre, post, Input::ReleaseBorrows { peer, lend })`
/// for a connection's holder `peer` (no transfer bit) with pure pre-state absence of a revoking
/// `(peer + REVOKING, client, owner)` entry,
/// `BufferPool::release_borrows`'s executable frame (`borrow_released_frame`) removes
/// `(peer, client, owner)` globally, ending the `Lifetime::CrossHost` loan `g` via accepted
/// `Step::Return { generation: g }` and rendering `g` permanently dead in every future reachable
/// ledger state.
#[verifier::spinoff_prover]
pub(crate) proof fn lemma_release_borrows_returns_cross_host_loan(
    pre: BufferPool,
    post: BufferPool,
    h_pre: PoolLedger,
    peer: u64,
    client: ClientId,
    owner: OwnerId,
    bid: BlockId,
    k: int,
    u: u32,
) -> (h_post: PoolLedger)
    requires
        <BufferPool as Machine>::spec_step(pre, post, Input::ReleaseBorrows { peer, lend: (client, owner) }),
        pool_track_inv(pre, h_pre),
        shares_within_whole(post),
        h_pre.next + step_loan_budget(h_pre, post) <= u64::MAX,
        peer < REVOKING,
        peer & super::lends::TRANSFERRED == 0,
        pre.handoffs.borrows.dom_spec().contains((peer, client, owner)),
        bid_seq_count(pre.handoffs.borrows.map_view()[(peer, client, owner)]@, bid) > 0,
        !pre.handoffs.borrows.dom_spec().contains(((peer + REVOKING) as u64, client, owner)),
        (bid as int) < pre.store.blocks@.len(),
        pre.store.blocks@[bid as int].is_some(),
        0 <= k < pre.store.blocks@[bid as int].unwrap().runs@.len(),
        pre.store.blocks@[bid as int].unwrap().runs@[k].unit_set().contains(u as int),
    ensures
        pool_track_inv(post, h_post),
        model::reachable(pool_abstraction(h_pre), pool_abstraction(h_post)),
        ({
            let r = pre.store.blocks@[bid as int].unwrap().runs@[k].region;
            let obj = unit_id(r, u);
            let sk = ShareKey::CrossHostBorrow(peer, client, owner);
            let m_pre = pool_abstraction(h_pre);
            let m_post = pool_abstraction(h_post);
            &&& h_pre.slots.contains_key(obj)
            &&& h_pre.slots[obj].state is Shared
            &&& h_pre.slots[obj].state->shares.contains_key(sk)
            &&& {
                let g = h_pre.slots[obj].state->shares[sk];
                let st = Step::Return { generation: g };
                &&& m_pre.loans.contains_key(g)
                &&& m_pre.loans[g].holder == remote_holder(peer)
                &&& m_pre.loans[g].term == Lifetime::CrossHost
                &&& model::accepted(m_pre, st)
                &&& !m_post.loans.contains_key(g)
                &&& !m_post.fragments.contains_key((g, obj))
                &&& forall|m_future: View| #[trigger] model::reachable(m_post, m_future) ==> {
                    &&& !m_future.loans.contains_key(g)
                    &&& !m_future.fragments.contains_key((g, obj))
                    &&& forall|s2: Step, m2: View|
                        completes(s2, g) && #[trigger] model::step(m_future, m2, s2) ==>
                            !model::accepted(m_future, s2) && m2 == m_future
                }
            }
        }),
{
    reveal(super::machine::spec_step_frame);
    let bk_pre = (peer, client, owner);
    let bk_rev = ((peer + REVOKING) as u64, client, owner);
    assert(borrow_peer(peer) == peer);
    lemma_cross_host_borrow_uses_cross_host_term(pre, h_pre, bk_pre, bid, k, u);

    let r = pre.store.blocks@[bid as int].unwrap().runs@[k].region;
    let obj = unit_id(r, u);
    let sk = ShareKey::CrossHostBorrow(peer, client, owner);
    let g = h_pre.slots[obj].state->shares[sk];
    lemma_slots_end_share(h_pre.slots, h_pre.next, obj, sk, false);
    assert(model::accepted(pool_abstraction(h_pre), Step::Return { generation: g }));

    let h_post = lemma_machine_step_refines(
        pre,
        post,
        Input::ReleaseBorrows { peer, lend: (client, owner) },
        h_pre,
    );
    lemma_removed_cross_host_key_dead(pre, post, h_pre, h_post, peer, client, owner, obj);
    h_post
}

/// Shared proof engine for steps whose executable frame satisfies `borrows_preserved(pre, post)`:
/// any standing cross-host borrow (active or revoking) keeps its exact `Lifetime::CrossHost` loan
/// generation `g` and fragment untouched with zero post-state hypotheses.
proof fn lemma_preserved_borrow_step(
    pre: BufferPool,
    post: BufferPool,
    input: Input,
    h_pre: PoolLedger,
    bk: (u64, ClientId, OwnerId),
    bid: BlockId,
    k: int,
    u: u32,
) -> (h_post: PoolLedger)
    requires
        <BufferPool as Machine>::spec_step(pre, post, input),
        borrows_preserved(pre, post),
        pool_track_inv(pre, h_pre),
        shares_within_whole(post),
        h_pre.next + step_loan_budget(h_pre, post) <= u64::MAX,
        pre.handoffs.borrows.dom_spec().contains(bk),
        bid_seq_count(pre.handoffs.borrows.map_view()[bk]@, bid) > 0,
        (bid as int) < pre.store.blocks@.len(),
        pre.store.blocks@[bid as int].is_some(),
        0 <= k < pre.store.blocks@[bid as int].unwrap().runs@.len(),
        pre.store.blocks@[bid as int].unwrap().runs@[k].unit_set().contains(u as int),
    ensures
        pool_track_inv(post, h_post),
        model::reachable(pool_abstraction(h_pre), pool_abstraction(h_post)),
        ({
            let r = pre.store.blocks@[bid as int].unwrap().runs@[k].region;
            let obj = unit_id(r, u);
            let raw_peer = borrow_peer(bk.0);
            let sk = ShareKey::CrossHostBorrow(raw_peer, bk.1, bk.2);
            let m_pre = pool_abstraction(h_pre);
            let m_post = pool_abstraction(h_post);
            &&& h_pre.slots.contains_key(obj)
            &&& h_pre.slots[obj].state is Shared
            &&& h_pre.slots[obj].state->shares.contains_key(sk)
            &&& {
                let g = h_pre.slots[obj].state->shares[sk];
                &&& m_pre.loans.contains_key(g)
                &&& m_pre.loans[g].holder == remote_holder(raw_peer)
                &&& m_pre.loans[g].term == Lifetime::CrossHost
                &&& m_post.loans.contains_key(g)
                &&& m_post.loans[g] == m_pre.loans[g]
                &&& m_post.fragments.contains_key((g, obj))
                &&& m_post.fragments[(g, obj)] == m_pre.fragments[(g, obj)]
                &&& !can_free(m_post, obj)
            }
        }),
{
    lemma_cross_host_borrow_uses_cross_host_term(pre, h_pre, bk, bid, k, u);
    let h_post = lemma_machine_step_refines(pre, post, input, h_pre);
    assert(post.handoffs.borrows.dom_spec().contains(bk));
    assert(bid_seq_count(post.handoffs.borrows.map_view()[bk]@, bid) > 0);
    assert((bid as int) < post.store.blocks@.len() && post.store.blocks@[bid as int].is_some());
    assert(post.store.blocks@[bid as int].unwrap().runs@ == pre.store.blocks@[bid as int].unwrap().runs@);
    lemma_cross_host_borrow_uses_cross_host_term(post, h_post, bk, bid, k, u);

    let r = pre.store.blocks@[bid as int].unwrap().runs@[k].region;
    let obj = unit_id(r, u);
    let sk = ShareKey::CrossHostBorrow(borrow_peer(bk.0), bk.1, bk.2);
    lemma_pool_units_facts(post);
    assert(pool_units(post).contains(obj));
    assert(block_of_unit(post, obj) == bid);
    assert(unit_shapes(post).contains_key(obj));
    assert(unit_shapes(post)[obj].shape is Shared);
    assert(unit_shapes(post)[obj].shape->Shared_0.contains(sk));
    assert(h_post.slots[obj].state->shares[sk] == h_pre.slots[obj].state->shares[sk]);
    lemma_preserved_share_unchanged(h_pre, h_post, obj, sk);
    h_post
}

/// **Clock Tick & Lease Expiration Preservation (`Input::Tick`, Rule 3)** — zero post-state
/// hypotheses:
/// Advancing the monotonic clock (even past lend lease expiry via `expire_lends`/`give_back`)
/// never ends any standing cross-host borrow: every `Lifetime::CrossHost` loan `g` remains live with
/// identical generation and fragment.
pub(crate) proof fn lemma_tick_preserves_cross_host_loan(
    pre: BufferPool,
    post: BufferPool,
    now: u64,
    h_pre: PoolLedger,
    bk: (u64, ClientId, OwnerId),
    bid: BlockId,
    k: int,
    u: u32,
) -> (h_post: PoolLedger)
    requires
        <BufferPool as Machine>::spec_step(pre, post, Input::Tick(now)),
        pool_track_inv(pre, h_pre),
        shares_within_whole(post),
        h_pre.next + step_loan_budget(h_pre, post) <= u64::MAX,
        pre.handoffs.borrows.dom_spec().contains(bk),
        bid_seq_count(pre.handoffs.borrows.map_view()[bk]@, bid) > 0,
        (bid as int) < pre.store.blocks@.len(),
        pre.store.blocks@[bid as int].is_some(),
        0 <= k < pre.store.blocks@[bid as int].unwrap().runs@.len(),
        pre.store.blocks@[bid as int].unwrap().runs@[k].unit_set().contains(u as int),
    ensures
        pool_track_inv(post, h_post),
        model::reachable(pool_abstraction(h_pre), pool_abstraction(h_post)),
        ({
            let r = pre.store.blocks@[bid as int].unwrap().runs@[k].region;
            let obj = unit_id(r, u);
            let raw_peer = borrow_peer(bk.0);
            let sk = ShareKey::CrossHostBorrow(raw_peer, bk.1, bk.2);
            let m_pre = pool_abstraction(h_pre);
            let m_post = pool_abstraction(h_post);
            &&& h_pre.slots.contains_key(obj)
            &&& h_pre.slots[obj].state is Shared
            &&& h_pre.slots[obj].state->shares.contains_key(sk)
            &&& {
                let g = h_pre.slots[obj].state->shares[sk];
                &&& m_pre.loans.contains_key(g)
                &&& m_pre.loans[g].holder == remote_holder(raw_peer)
                &&& m_pre.loans[g].term == Lifetime::CrossHost
                &&& m_post.loans.contains_key(g)
                &&& m_post.loans[g] == m_pre.loans[g]
                &&& m_post.fragments.contains_key((g, obj))
                &&& m_post.fragments[(g, obj)] == m_pre.fragments[(g, obj)]
                &&& !can_free(m_post, obj)
            }
        }),
{
    reveal(super::machine::spec_step_frame);
    lemma_preserved_borrow_step(pre, post, Input::Tick(now), h_pre, bk, bid, k, u)
}

/// **Lend Return Preservation (`Input::GiveBack`, Rule 3 / R9)** — zero post-state hypotheses:
/// Returning a lend (`Input::GiveBack`) never ends any standing cross-host borrow: every
/// `Lifetime::CrossHost` loan `g` keeps its exact generation and fragment untouched.
pub(crate) proof fn lemma_give_back_preserves_cross_host_loan(
    pre: BufferPool,
    post: BufferPool,
    give_client: ClientId,
    give_owner: OwnerId,
    h_pre: PoolLedger,
    bk: (u64, ClientId, OwnerId),
    bid: BlockId,
    k: int,
    u: u32,
) -> (h_post: PoolLedger)
    requires
        <BufferPool as Machine>::spec_step(pre, post, Input::GiveBack { client: give_client, owner: give_owner }),
        pool_track_inv(pre, h_pre),
        shares_within_whole(post),
        h_pre.next + step_loan_budget(h_pre, post) <= u64::MAX,
        pre.handoffs.borrows.dom_spec().contains(bk),
        bid_seq_count(pre.handoffs.borrows.map_view()[bk]@, bid) > 0,
        (bid as int) < pre.store.blocks@.len(),
        pre.store.blocks@[bid as int].is_some(),
        0 <= k < pre.store.blocks@[bid as int].unwrap().runs@.len(),
        pre.store.blocks@[bid as int].unwrap().runs@[k].unit_set().contains(u as int),
    ensures
        pool_track_inv(post, h_post),
        model::reachable(pool_abstraction(h_pre), pool_abstraction(h_post)),
        ({
            let r = pre.store.blocks@[bid as int].unwrap().runs@[k].region;
            let obj = unit_id(r, u);
            let raw_peer = borrow_peer(bk.0);
            let sk = ShareKey::CrossHostBorrow(raw_peer, bk.1, bk.2);
            let m_pre = pool_abstraction(h_pre);
            let m_post = pool_abstraction(h_post);
            &&& h_pre.slots.contains_key(obj)
            &&& h_pre.slots[obj].state is Shared
            &&& h_pre.slots[obj].state->shares.contains_key(sk)
            &&& {
                let g = h_pre.slots[obj].state->shares[sk];
                &&& m_pre.loans.contains_key(g)
                &&& m_pre.loans[g].holder == remote_holder(raw_peer)
                &&& m_pre.loans[g].term == Lifetime::CrossHost
                &&& m_post.loans.contains_key(g)
                &&& m_post.loans[g] == m_pre.loans[g]
                &&& m_post.fragments.contains_key((g, obj))
                &&& m_post.fragments[(g, obj)] == m_pre.fragments[(g, obj)]
                &&& !can_free(m_post, obj)
            }
        }),
{
    reveal(super::machine::spec_step_frame);
    lemma_preserved_borrow_step(
        pre,
        post,
        Input::GiveBack { client: give_client, owner: give_owner },
        h_pre,
        bk,
        bid,
        k,
        u,
    )
}

/// Private/slot write references in any copy list are bounded by total copy references.
proof fn lemma_copy_list_write_refs_le_refs(copies: Seq<Copy>, bid: BlockId)
    ensures
        copy_list_priv_write_refs(copies, bid) + copy_list_slot_write_refs(copies, bid)
            <= copy_list_refs(copies, bid),
    decreases copies.len(),
{
    if copies.len() > 0 {
        lemma_copy_list_write_refs_le_refs(copies.drop_last(), bid);
        let cp = copies.last();
        assert(copy_priv_write_refs(cp, bid) + copy_slot_write_refs(cp, bid) <= copy_refs(cp, bid));
    }
}

/// Equal copy reference/role lists have identical private-write and slot-write ref counts.
proof fn lemma_copy_list_refs_eq_write_counts(a: Seq<Copy>, b: Seq<Copy>, bid: BlockId)
    requires
        copy_list_refs_eq(a, b),
    ensures
        copy_list_priv_write_refs(b, bid) == copy_list_priv_write_refs(a, bid),
        copy_list_slot_write_refs(b, bid) == copy_list_slot_write_refs(a, bid),
{
    assert forall|i: int| 0 <= i < a.len() implies
        f_copy_priv_write_refs(bid)(b[i]) == f_copy_priv_write_refs(bid)(a[i])
        && f_copy_slot_write_refs(bid)(b[i]) == f_copy_slot_write_refs(bid)(a[i])
    by {
        assert(b[i].fill == a[i].fill);
        assert(b[i].write == a[i].write);
        assert(b[i].to == a[i].to);
    };
    crate::collections::lemma_seq_sum_eq(b, a, f_copy_priv_write_refs(bid));
    crate::collections::lemma_seq_sum_eq(b, a, f_copy_slot_write_refs(bid));
}

/// If a single copy task `task` holds a non-write reference to `bid`, then `block_has_non_write_copy`
/// holds (so `bid` is `Shared` rather than `Exclusive`).
proof fn lemma_copy_task_non_write_implies_shared(
    p: BufferPool,
    task: (QueueId, RequestId),
    bid: BlockId,
)
    requires
        p.safe_inv(),
        p.workload.copies.dom_spec().contains(task),
        copy_list_refs(p.workload.copies.map_view()[task]@, bid)
            > copy_list_priv_write_refs(p.workload.copies.map_view()[task]@, bid)
                + copy_list_slot_write_refs(p.workload.copies.map_view()[task]@, bid),
    ensures
        block_has_non_write_copy(p, bid),
        !block_is_exclusive(p, bid),
{
    p.workload.copies.lemma_wf_facts();
    let vals = p.workload.copies.vals_spec();
    let idx = choose|i: int|
        0 <= i < p.workload.copies.keys_spec().len()
        && p.workload.copies.keys_spec()[i] == task;
    p.workload.copies.lemma_map_view_at(idx);
    let f_w = |cl: Vec<Copy>| copy_list_priv_write_refs(cl@, bid) + copy_list_slot_write_refs(cl@, bid);
    let f_r = f_copy_list_refs(bid);
    assert(seq_sum(vals, f_w)
        == seq_sum(vals, f_copy_list_priv_write_refs(bid))
            + seq_sum(vals, f_copy_list_slot_write_refs(bid))) by {
        crate::collections::lemma_seq_sum_add(
            vals,
            f_copy_list_priv_write_refs(bid),
            f_copy_list_slot_write_refs(bid),
            f_w,
        );
    };
    assert forall|j: int| 0 <= j < vals.len() implies f_w(#[trigger] vals[j]) <= f_r(vals[j]) by {
        lemma_copy_list_write_refs_le_refs(vals[j]@, bid);
    };
    let prefix = vals.subrange(0, idx);
    let suffix = vals.subrange(idx + 1, vals.len() as int);
    assert(vals =~= prefix.push(vals[idx]) + suffix);
    crate::collections::lemma_seq_sum_concat(prefix.push(vals[idx]), suffix, f_w);
    crate::collections::lemma_seq_sum_concat(prefix.push(vals[idx]), suffix, f_r);
    crate::collections::lemma_seq_sum_push(prefix, vals[idx], f_w);
    crate::collections::lemma_seq_sum_push(prefix, vals[idx], f_r);
    assert forall|j: int| 0 <= j < prefix.len() implies f_w(#[trigger] prefix[j]) <= f_r(prefix[j]) by {
        assert(prefix[j] == vals[j]);
    };
    assert forall|j: int| 0 <= j < suffix.len() implies f_w(#[trigger] suffix[j]) <= f_r(suffix[j]) by {
        assert(suffix[j] == vals[idx + 1 + j]);
    };
    crate::collections::lemma_seq_sum_le(prefix, f_w, f_r);
    crate::collections::lemma_seq_sum_le(suffix, f_w, f_r);
    assert(f_w(vals[idx]) < f_r(vals[idx]));
    assert(seq_sum(vals, f_w) < seq_sum(vals, f_r));
}

/// Structural helper: in any tracked state `p`, a copy task `task` holding `bid` owns a live
/// `Lifetime::Completion` loan (`PermissionMode::Whole` if exclusive, `PermissionMode::Share` if shared) on unit `obj`
/// and prevents freeing `obj`.
proof fn lemma_copy_task_holds_live_loan(
    p: BufferPool,
    h: PoolLedger,
    task: (QueueId, RequestId),
    bid: BlockId,
    k: int,
    u: u32,
)
    requires
        p.safe_inv(),
        pool_track_inv(p, h),
        p.workload.copies.dom_spec().contains(task),
        copy_list_refs(p.workload.copies.map_view()[task]@, bid) > 0,
        (bid as int) < p.store.blocks@.len(),
        p.store.blocks@[bid as int].is_some(),
        0 <= k < p.store.blocks@[bid as int].unwrap().runs@.len(),
        p.store.blocks@[bid as int].unwrap().runs@[k].unit_set().contains(u as int),
    ensures
        ({
            let r = p.store.blocks@[bid as int].unwrap().runs@[k].region;
            let obj = unit_id(r, u);
            let holder = task_holder(task.0, task.1);
            let m = pool_abstraction(h);
            &&& m.resources.contains_key(obj)
            &&& !can_free(m, obj)
            &&& exists|g: Generation, a: PermissionMode|
                m.loans.contains_key(g)
                && m.loans[g].holder == holder
                && m.loans[g].term == Lifetime::Completion
                && #[trigger] allowed(m, holder, g, obj, a)
                && m.fragments.contains_key((g, obj))
        }),
{
    lemma_pool_units_facts(p);
    lemma_abstraction_of_facts(h.slots, h.next);
    let r = p.store.blocks@[bid as int].unwrap().runs@[k].region;
    let obj = unit_id(r, u);
    let holder = task_holder(task.0, task.1);
    let sk = ShareKey::CopyTask(task.0, task.1);
    let lb = p.workload.copies.map_view()[task]@;
    assert(pool_units(p).contains(obj));
    assert(block_of_unit(p, obj) == bid);
    assert(matches_shape(h.slots[obj], unit_shape(p, obj)));
    let m = pool_abstraction(h);
    if block_is_exclusive(p, bid) {
        lemma_copy_list_write_refs_le_refs(lb, bid);
        if copy_list_priv_write_refs(lb, bid) + copy_list_slot_write_refs(lb, bid) == 0 {
            lemma_copy_task_non_write_implies_shared(p, task, bid);
            assert(false);
        }
        lemma_copy_writer_unique(p, bid, task);
        assert(exclusive_key(p, bid) == ExclusiveKey::CopyTask(task.0, task.1));
        assert(exclusive_holder(p, bid) == holder);
        let g = h.slots[obj].state->loan;
        assert(slot_has_loan(h.slots[obj], g));
        lemma_loan_owner(h.slots, h.next, obj, g);
        assert(m.loans.contains_key(g));
        assert(allowed(m, holder, g, obj, PermissionMode::Whole));
        assert(m.fragments.contains_key((g, obj)));
        assert(!can_free(m, obj));
    } else {
        assert(block_copy_shares(p, bid).contains(sk)) by {
            let filt = p.workload.copies.dom_spec()
                .filter(|x: (QueueId, RequestId)| copy_list_refs(p.workload.copies.map_view()[x]@, bid) > 0);
            assert(filt.contains(task));
        };
        assert(block_shares(p, bid).contains(sk));
        lemma_shared_block_holder_share(p, h, bid, sk, k, u);
        let g = h.slots[obj].state->shares[sk];
        lemma_loan_share_key(h.slots, h.next, obj, sk);
        assert(h.slots[obj].state->shares.dom().len() > 0);
        assert(m.loans.contains_key(g));
        assert(allowed(m, holder, g, obj, PermissionMode::Share));
        assert(m.fragments.contains_key((g, obj)));
        assert(!can_free(m, obj));
    }
}

/// Structural helper: when a live copy task holds a non-write reference to `bid` in both `pre`
/// and `post` and `h_post` keeps shared-state generations, `ShareKey::CopyTask(task.0, task.1)`
/// keeps the exact same ledger loan generation and fragment on `obj`.
#[verifier::spinoff_prover]
proof fn lemma_non_write_copy_preserved_share(
    pre: BufferPool,
    post: BufferPool,
    h_pre: PoolLedger,
    h_post: PoolLedger,
    task: (QueueId, RequestId),
    bid: BlockId,
    k: int,
    u: u32,
)
    requires
        pre.safe_inv(),
        post.safe_inv(),
        pool_track_inv(pre, h_pre),
        pool_track_inv(post, h_post),
        pre.workload.copies.dom_spec().contains(task),
        post.workload.copies.dom_spec().contains(task),
        copy_list_refs(pre.workload.copies.map_view()[task]@, bid)
            > copy_list_priv_write_refs(pre.workload.copies.map_view()[task]@, bid)
                + copy_list_slot_write_refs(pre.workload.copies.map_view()[task]@, bid),
        copy_list_refs(post.workload.copies.map_view()[task]@, bid)
            > copy_list_priv_write_refs(post.workload.copies.map_view()[task]@, bid)
                + copy_list_slot_write_refs(post.workload.copies.map_view()[task]@, bid),
        (bid as int) < pre.store.blocks@.len(),
        pre.store.blocks@[bid as int].is_some(),
        (bid as int) < post.store.blocks@.len(),
        post.store.blocks@[bid as int].is_some(),
        post.store.blocks@[bid as int].unwrap().runs@ == pre.store.blocks@[bid as int].unwrap().runs@,
        0 <= k < pre.store.blocks@[bid as int].unwrap().runs@.len(),
        pre.store.blocks@[bid as int].unwrap().runs@[k].unit_set().contains(u as int),
        ({
            let r = pre.store.blocks@[bid as int].unwrap().runs@[k].region;
            let obj = unit_id(r, u);
            let sk = ShareKey::CopyTask(task.0, task.1);
            h_pre.slots.contains_key(obj)
                && unit_shapes(post).contains_key(obj)
                && h_pre.slots[obj].state is Shared
                && unit_shapes(post)[obj].shape is Shared
                && h_pre.slots[obj].state->shares.contains_key(sk)
                && unit_shapes(post)[obj].shape->Shared_0.contains(sk)
                ==> h_post.slots[obj].state is Shared
                    && h_post.slots[obj].state->shares.contains_key(sk)
                    && h_post.slots[obj].state->shares[sk] == h_pre.slots[obj].state->shares[sk]
        }),
    ensures
        ({
            let r = pre.store.blocks@[bid as int].unwrap().runs@[k].region;
            let obj = unit_id(r, u);
            let holder = task_holder(task.0, task.1);
            let sk = ShareKey::CopyTask(task.0, task.1);
            let m_pre = pool_abstraction(h_pre);
            let m_post = pool_abstraction(h_post);
            &&& h_pre.slots.contains_key(obj)
            &&& h_pre.slots[obj].state is Shared
            &&& h_pre.slots[obj].state->shares.contains_key(sk)
            &&& {
                let g = h_pre.slots[obj].state->shares[sk];
                &&& m_pre.loans.contains_key(g)
                &&& m_pre.loans[g].holder == holder
                &&& m_pre.loans[g].term == Lifetime::Completion
                &&& m_post.loans.contains_key(g)
                &&& m_post.loans[g] == m_pre.loans[g]
                &&& m_post.fragments.contains_key((g, obj))
                &&& m_post.fragments[(g, obj)] == m_pre.fragments[(g, obj)]
            }
        }),
{
    let r = pre.store.blocks@[bid as int].unwrap().runs@[k].region;
    let obj = unit_id(r, u);
    let sk = ShareKey::CopyTask(task.0, task.1);
    lemma_copy_task_non_write_implies_shared(pre, task, bid);
    lemma_copy_task_non_write_implies_shared(post, task, bid);
    assert(block_copy_shares(pre, bid).contains(sk)) by {
        let filt = pre.workload.copies.dom_spec()
            .filter(|x: (QueueId, RequestId)| copy_list_refs(pre.workload.copies.map_view()[x]@, bid) > 0);
        assert(filt.contains(task));
    };
    assert(block_copy_shares(post, bid).contains(sk)) by {
        let filt = post.workload.copies.dom_spec()
            .filter(|x: (QueueId, RequestId)| copy_list_refs(post.workload.copies.map_view()[x]@, bid) > 0);
        assert(filt.contains(task));
    };
    assert(block_shares(pre, bid).contains(sk));
    assert(block_shares(post, bid).contains(sk));
    lemma_shared_block_holder_share(pre, h_pre, bid, sk, k, u);
    lemma_shared_block_holder_share(post, h_post, bid, sk, k, u);
    assert(unit_shapes(post).contains_key(obj));
    assert(unit_shapes(post)[obj].shape is Shared);
    assert(unit_shapes(post)[obj].shape->Shared_0.contains(sk));
    assert(h_post.slots[obj].state->shares[sk] == h_pre.slots[obj].state->shares[sk]);
    lemma_preserved_share_unchanged(h_pre, h_post, obj, sk);
}

/// Shared proof engine for steps whose executable frame satisfies `live_copies_preserved(pre, post)`
/// (`Input::Tick` and `Input::Lost`): every started live copy task `task` retains a live
/// `Lifetime::Completion` loan on every unit of every block it holds (and never frees the unit), with
/// exact generation preservation for every read/fill/put copy reference.
#[verifier::spinoff_prover]
proof fn lemma_live_copy_preserved_step(
    pre: BufferPool,
    post: BufferPool,
    input: Input,
    h_pre: PoolLedger,
    task: (QueueId, RequestId),
    bid: BlockId,
    k: int,
    u: u32,
) -> (h_post: PoolLedger)
    requires
        <BufferPool as Machine>::spec_step(pre, post, input),
        live_copies_preserved(pre, post),
        pool_track_inv(pre, h_pre),
        shares_within_whole(post),
        h_pre.next + step_loan_budget(h_pre, post) <= u64::MAX,
        copy_task_live(pre, task),
        copy_list_refs(pre.workload.copies.map_view()[task]@, bid) > 0,
        (bid as int) < pre.store.blocks@.len(),
        pre.store.blocks@[bid as int].is_some(),
        0 <= k < pre.store.blocks@[bid as int].unwrap().runs@.len(),
        pre.store.blocks@[bid as int].unwrap().runs@[k].unit_set().contains(u as int),
    ensures
        pool_track_inv(post, h_post),
        model::reachable(pool_abstraction(h_pre), pool_abstraction(h_post)),
        ({
            let r = pre.store.blocks@[bid as int].unwrap().runs@[k].region;
            let obj = unit_id(r, u);
            let holder = task_holder(task.0, task.1);
            let m_pre = pool_abstraction(h_pre);
            let m_post = pool_abstraction(h_post);
            &&& m_pre.resources.contains_key(obj)
            &&& m_post.resources.contains_key(obj)
            &&& !can_free(m_post, obj)
            &&& exists|g: Generation, a: PermissionMode|
                m_post.loans.contains_key(g)
                && m_post.loans[g].holder == holder
                && m_post.loans[g].term == Lifetime::Completion
                && #[trigger] allowed(m_post, holder, g, obj, a)
                && m_post.fragments.contains_key((g, obj))
            &&& (copy_list_refs(pre.workload.copies.map_view()[task]@, bid)
                    > copy_list_priv_write_refs(pre.workload.copies.map_view()[task]@, bid)
                        + copy_list_slot_write_refs(pre.workload.copies.map_view()[task]@, bid)
                ==> {
                    let sk = ShareKey::CopyTask(task.0, task.1);
                    &&& h_pre.slots.contains_key(obj)
                    &&& h_pre.slots[obj].state is Shared
                    &&& h_pre.slots[obj].state->shares.contains_key(sk)
                    &&& {
                        let g = h_pre.slots[obj].state->shares[sk];
                        &&& m_pre.loans.contains_key(g)
                        &&& m_pre.loans[g].holder == holder
                        &&& m_pre.loans[g].term == Lifetime::Completion
                        &&& m_post.loans.contains_key(g)
                        &&& m_post.loans[g] == m_pre.loans[g]
                        &&& m_post.fragments.contains_key((g, obj))
                        &&& m_post.fragments[(g, obj)] == m_pre.fragments[(g, obj)]
                    }
                })
        }),
{
    lemma_copy_task_holds_live_loan(pre, h_pre, task, bid, k, u);
    let h_post = lemma_machine_step_refines(pre, post, input, h_pre);

    assert(copy_task_live(post, task));
    let la = pre.workload.copies.map_view()[task]@;
    let lb = post.workload.copies.map_view()[task]@;
    assert(copy_list_refs_eq(la, lb));
    lemma_copy_list_refs_eq_counts(la, lb, bid);
    lemma_copy_list_refs_eq_write_counts(la, lb, bid);
    assert(copy_list_refs(lb, bid) > 0);
    assert((bid as int) < post.store.blocks@.len() && post.store.blocks@[bid as int].is_some());
    assert(post.store.blocks@[bid as int].unwrap().runs@ == pre.store.blocks@[bid as int].unwrap().runs@);

    lemma_copy_task_holds_live_loan(post, h_post, task, bid, k, u);

    if copy_list_refs(la, bid) > copy_list_priv_write_refs(la, bid) + copy_list_slot_write_refs(la, bid) {
        lemma_non_write_copy_preserved_share(pre, post, h_pre, h_post, task, bid, k, u);
    }
    h_post
}

/// **Deadline Tick Copy Preservation (`Input::Tick`, R9)** — zero post-state hypotheses:
/// Passing a started copy task's deadline on `Input::Tick(now)` never releases its blocks or ends
/// its `Lifetime::Completion` loan (for reads, fills, puts, or write targets) until `Input::Ended`.
pub(crate) proof fn lemma_tick_preserves_copy_loan(
    pre: BufferPool,
    post: BufferPool,
    now: u64,
    h_pre: PoolLedger,
    task: (QueueId, RequestId),
    bid: BlockId,
    k: int,
    u: u32,
) -> (h_post: PoolLedger)
    requires
        <BufferPool as Machine>::spec_step(pre, post, Input::Tick(now)),
        pool_track_inv(pre, h_pre),
        shares_within_whole(post),
        h_pre.next + step_loan_budget(h_pre, post) <= u64::MAX,
        copy_task_live(pre, task),
        copy_list_refs(pre.workload.copies.map_view()[task]@, bid) > 0,
        (bid as int) < pre.store.blocks@.len(),
        pre.store.blocks@[bid as int].is_some(),
        0 <= k < pre.store.blocks@[bid as int].unwrap().runs@.len(),
        pre.store.blocks@[bid as int].unwrap().runs@[k].unit_set().contains(u as int),
    ensures
        pool_track_inv(post, h_post),
        model::reachable(pool_abstraction(h_pre), pool_abstraction(h_post)),
        ({
            let r = pre.store.blocks@[bid as int].unwrap().runs@[k].region;
            let obj = unit_id(r, u);
            let holder = task_holder(task.0, task.1);
            let m_pre = pool_abstraction(h_pre);
            let m_post = pool_abstraction(h_post);
            &&& m_pre.resources.contains_key(obj)
            &&& m_post.resources.contains_key(obj)
            &&& !can_free(m_post, obj)
            &&& exists|g: Generation, a: PermissionMode|
                m_post.loans.contains_key(g)
                && m_post.loans[g].holder == holder
                && m_post.loans[g].term == Lifetime::Completion
                && #[trigger] allowed(m_post, holder, g, obj, a)
                && m_post.fragments.contains_key((g, obj))
            &&& (copy_list_refs(pre.workload.copies.map_view()[task]@, bid)
                    > copy_list_priv_write_refs(pre.workload.copies.map_view()[task]@, bid)
                        + copy_list_slot_write_refs(pre.workload.copies.map_view()[task]@, bid)
                ==> {
                    let sk = ShareKey::CopyTask(task.0, task.1);
                    &&& h_pre.slots.contains_key(obj)
                    &&& h_pre.slots[obj].state is Shared
                    &&& h_pre.slots[obj].state->shares.contains_key(sk)
                    &&& {
                        let g = h_pre.slots[obj].state->shares[sk];
                        &&& m_pre.loans.contains_key(g)
                        &&& m_pre.loans[g].holder == holder
                        &&& m_pre.loans[g].term == Lifetime::Completion
                        &&& m_post.loans.contains_key(g)
                        &&& m_post.loans[g] == m_pre.loans[g]
                        &&& m_post.fragments.contains_key((g, obj))
                        &&& m_post.fragments[(g, obj)] == m_pre.fragments[(g, obj)]
                    }
                })
        }),
{
    reveal(super::machine::spec_step_frame);
    lemma_live_copy_preserved_step(pre, post, Input::Tick(now), h_pre, task, bid, k, u)
}

/// **Executor Loss Copy Preservation (`Input::Lost`, R9)** — zero post-state hypotheses:
/// Losing the executor of a started task (`Input::Lost { queue, request }`) never frees its blocks
/// or ends its `Lifetime::Completion` loan (including for the lost task itself) until `Input::Ended`.
pub(crate) proof fn lemma_lost_preserves_copy_loan(
    pre: BufferPool,
    post: BufferPool,
    queue: QueueId,
    request: RequestId,
    h_pre: PoolLedger,
    task: (QueueId, RequestId),
    bid: BlockId,
    k: int,
    u: u32,
) -> (h_post: PoolLedger)
    requires
        <BufferPool as Machine>::spec_step(pre, post, Input::Lost { queue, request }),
        pool_track_inv(pre, h_pre),
        shares_within_whole(post),
        h_pre.next + step_loan_budget(h_pre, post) <= u64::MAX,
        copy_task_live(pre, task),
        copy_list_refs(pre.workload.copies.map_view()[task]@, bid) > 0,
        (bid as int) < pre.store.blocks@.len(),
        pre.store.blocks@[bid as int].is_some(),
        0 <= k < pre.store.blocks@[bid as int].unwrap().runs@.len(),
        pre.store.blocks@[bid as int].unwrap().runs@[k].unit_set().contains(u as int),
    ensures
        pool_track_inv(post, h_post),
        model::reachable(pool_abstraction(h_pre), pool_abstraction(h_post)),
        ({
            let r = pre.store.blocks@[bid as int].unwrap().runs@[k].region;
            let obj = unit_id(r, u);
            let holder = task_holder(task.0, task.1);
            let m_pre = pool_abstraction(h_pre);
            let m_post = pool_abstraction(h_post);
            &&& m_pre.resources.contains_key(obj)
            &&& m_post.resources.contains_key(obj)
            &&& !can_free(m_post, obj)
            &&& exists|g: Generation, a: PermissionMode|
                m_post.loans.contains_key(g)
                && m_post.loans[g].holder == holder
                && m_post.loans[g].term == Lifetime::Completion
                && #[trigger] allowed(m_post, holder, g, obj, a)
                && m_post.fragments.contains_key((g, obj))
            &&& (copy_list_refs(pre.workload.copies.map_view()[task]@, bid)
                    > copy_list_priv_write_refs(pre.workload.copies.map_view()[task]@, bid)
                        + copy_list_slot_write_refs(pre.workload.copies.map_view()[task]@, bid)
                ==> {
                    let sk = ShareKey::CopyTask(task.0, task.1);
                    &&& h_pre.slots.contains_key(obj)
                    &&& h_pre.slots[obj].state is Shared
                    &&& h_pre.slots[obj].state->shares.contains_key(sk)
                    &&& {
                        let g = h_pre.slots[obj].state->shares[sk];
                        &&& m_pre.loans.contains_key(g)
                        &&& m_pre.loans[g].holder == holder
                        &&& m_pre.loans[g].term == Lifetime::Completion
                        &&& m_post.loans.contains_key(g)
                        &&& m_post.loans[g] == m_pre.loans[g]
                        &&& m_post.fragments.contains_key((g, obj))
                        &&& m_post.fragments[(g, obj)] == m_pre.fragments[(g, obj)]
                    }
                })
        }),
{
    reveal(super::machine::spec_step_frame);
    lemma_live_copy_preserved_step(pre, post, Input::Lost { queue, request }, h_pre, task, bid, k, u)
}

/// **Segmented Maintenance Cross-Host Preservation (`Input::StepMaintenance`, Rule 3)** — zero
/// post-state hypotheses:
/// Advancing any bounded maintenance slice (`List`, shrinking `SetTarget`, batch `Evict`,
/// `CloseRegion`, `RollBackSweep`, `CommitUpdate`) never ends any standing cross-host borrow:
/// every `Lifetime::CrossHost` loan `g` keeps its exact generation and fragment untouched and stays
/// `!can_free`.
pub(crate) proof fn lemma_step_maintenance_preserves_cross_host_loan(
    pre: BufferPool,
    post: BufferPool,
    budget: usize,
    h_pre: PoolLedger,
    bk: (u64, ClientId, OwnerId),
    bid: BlockId,
    k: int,
    u: u32,
) -> (h_post: PoolLedger)
    requires
        <BufferPool as Machine>::spec_step(pre, post, Input::StepMaintenance { budget }),
        pool_track_inv(pre, h_pre),
        shares_within_whole(post),
        h_pre.next + step_loan_budget(h_pre, post) <= u64::MAX,
        pre.handoffs.borrows.dom_spec().contains(bk),
        bid_seq_count(pre.handoffs.borrows.map_view()[bk]@, bid) > 0,
        (bid as int) < pre.store.blocks@.len(),
        pre.store.blocks@[bid as int].is_some(),
        0 <= k < pre.store.blocks@[bid as int].unwrap().runs@.len(),
        pre.store.blocks@[bid as int].unwrap().runs@[k].unit_set().contains(u as int),
    ensures
        pool_track_inv(post, h_post),
        model::reachable(pool_abstraction(h_pre), pool_abstraction(h_post)),
        ({
            let r = pre.store.blocks@[bid as int].unwrap().runs@[k].region;
            let obj = unit_id(r, u);
            let raw_peer = borrow_peer(bk.0);
            let sk = ShareKey::CrossHostBorrow(raw_peer, bk.1, bk.2);
            let m_pre = pool_abstraction(h_pre);
            let m_post = pool_abstraction(h_post);
            &&& h_pre.slots.contains_key(obj)
            &&& h_pre.slots[obj].state is Shared
            &&& h_pre.slots[obj].state->shares.contains_key(sk)
            &&& {
                let g = h_pre.slots[obj].state->shares[sk];
                &&& m_pre.loans.contains_key(g)
                &&& m_pre.loans[g].holder == remote_holder(raw_peer)
                &&& m_pre.loans[g].term == Lifetime::CrossHost
                &&& m_post.loans.contains_key(g)
                &&& m_post.loans[g] == m_pre.loans[g]
                &&& m_post.fragments.contains_key((g, obj))
                &&& m_post.fragments[(g, obj)] == m_pre.fragments[(g, obj)]
                &&& !can_free(m_post, obj)
            }
        }),
{
    reveal(super::machine::spec_step_frame);
    lemma_preserved_borrow_step(pre, post, Input::StepMaintenance { budget }, h_pre, bk, bid, k, u)
}

/// **Segmented Maintenance Copy Preservation (`Input::StepMaintenance`, R9)** — zero post-state
/// hypotheses:
/// Advancing any bounded maintenance slice never releases blocks of a started live copy task or
/// ends its `Lifetime::Completion` loan (with exact generation preservation for read/fill/put copy
/// references).
pub(crate) proof fn lemma_step_maintenance_preserves_copy_loan(
    pre: BufferPool,
    post: BufferPool,
    budget: usize,
    h_pre: PoolLedger,
    task: (QueueId, RequestId),
    bid: BlockId,
    k: int,
    u: u32,
) -> (h_post: PoolLedger)
    requires
        <BufferPool as Machine>::spec_step(pre, post, Input::StepMaintenance { budget }),
        pool_track_inv(pre, h_pre),
        shares_within_whole(post),
        h_pre.next + step_loan_budget(h_pre, post) <= u64::MAX,
        copy_task_live(pre, task),
        copy_list_refs(pre.workload.copies.map_view()[task]@, bid) > 0,
        (bid as int) < pre.store.blocks@.len(),
        pre.store.blocks@[bid as int].is_some(),
        0 <= k < pre.store.blocks@[bid as int].unwrap().runs@.len(),
        pre.store.blocks@[bid as int].unwrap().runs@[k].unit_set().contains(u as int),
    ensures
        pool_track_inv(post, h_post),
        model::reachable(pool_abstraction(h_pre), pool_abstraction(h_post)),
        ({
            let r = pre.store.blocks@[bid as int].unwrap().runs@[k].region;
            let obj = unit_id(r, u);
            let holder = task_holder(task.0, task.1);
            let m_pre = pool_abstraction(h_pre);
            let m_post = pool_abstraction(h_post);
            &&& m_pre.resources.contains_key(obj)
            &&& m_post.resources.contains_key(obj)
            &&& !can_free(m_post, obj)
            &&& exists|g: Generation, a: PermissionMode|
                m_post.loans.contains_key(g)
                && m_post.loans[g].holder == holder
                && m_post.loans[g].term == Lifetime::Completion
                && #[trigger] allowed(m_post, holder, g, obj, a)
                && m_post.fragments.contains_key((g, obj))
            &&& (copy_list_refs(pre.workload.copies.map_view()[task]@, bid)
                    > copy_list_priv_write_refs(pre.workload.copies.map_view()[task]@, bid)
                        + copy_list_slot_write_refs(pre.workload.copies.map_view()[task]@, bid)
                ==> {
                    let sk = ShareKey::CopyTask(task.0, task.1);
                    &&& h_pre.slots.contains_key(obj)
                    &&& h_pre.slots[obj].state is Shared
                    &&& h_pre.slots[obj].state->shares.contains_key(sk)
                    &&& {
                        let g = h_pre.slots[obj].state->shares[sk];
                        &&& m_pre.loans.contains_key(g)
                        &&& m_pre.loans[g].holder == holder
                        &&& m_pre.loans[g].term == Lifetime::Completion
                        &&& m_post.loans.contains_key(g)
                        &&& m_post.loans[g] == m_pre.loans[g]
                        &&& m_post.fragments.contains_key((g, obj))
                        &&& m_post.fragments[(g, obj)] == m_pre.fragments[(g, obj)]
                    }
                })
        }),
{
    reveal(super::machine::spec_step_frame);
    lemma_live_copy_preserved_step(pre, post, Input::StepMaintenance { budget }, h_pre, task, bid, k, u)
}

/// **Exclusive Ownership Transfer Generation Rotation (Collision-Free [`ExclusiveKey`])**:
/// Whenever a physical unit `obj` transitions from exclusive ownership under `k_pre` to exclusive
/// ownership under any distinct concrete principal `k_post != k_pre` — even if their 64-bit
/// `Holder::Backend` encodings coincide (e.g., two `OwnerId`s sharing the same low 32 bits) —
/// the refinement ends the prior `PermissionMode::Whole` loan `g_pre`, allocates a strictly fresher
/// generation `g_post >= h_pre.next > g_pre`, and leaves `g_pre` permanently dead across all
/// future reachable ledger states.
pub(crate) proof fn lemma_exclusive_transfer_rotates_generation(
    pre: BufferPool,
    post: BufferPool,
    input: Input,
    h_pre: PoolLedger,
    obj: ResourceId,
) -> (h_post: PoolLedger)
    requires
        <BufferPool as Machine>::spec_step(pre, post, input),
        pool_track_inv(pre, h_pre),
        shares_within_whole(post),
        h_pre.next + step_loan_budget(h_pre, post) <= u64::MAX,
        pool_units(pre).contains(obj),
        pool_units(post).contains(obj),
        block_is_exclusive(pre, block_of_unit(pre, obj)),
        block_is_exclusive(post, block_of_unit(post, obj)),
        exclusive_key(post, block_of_unit(post, obj)) != exclusive_key(pre, block_of_unit(pre, obj)),
    ensures
        pool_track_inv(post, h_post),
        model::reachable(pool_abstraction(h_pre), pool_abstraction(h_post)),
        ({
            let m_pre = pool_abstraction(h_pre);
            let m_post = pool_abstraction(h_post);
            &&& h_pre.slots.contains_key(obj)
            &&& h_pre.slots[obj].state is Exclusive
            &&& h_post.slots.contains_key(obj)
            &&& h_post.slots[obj].state is Exclusive
            &&& {
                let g_pre = h_pre.slots[obj].state->loan;
                let g_post = h_post.slots[obj].state->loan;
                &&& g_pre < h_pre.next
                &&& h_pre.next <= g_post
                &&& g_pre < g_post
                &&& m_pre.loans.contains_key(g_pre)
                &&& !m_post.loans.contains_key(g_pre)
                &&& !m_post.fragments.contains_key((g_pre, obj))
                &&& m_post.loans.contains_key(g_post)
                &&& m_post.fragments.contains_key((g_post, obj))
                &&& forall|m_future: View| #[trigger] model::reachable(m_post, m_future) ==> {
                    &&& !m_future.loans.contains_key(g_pre)
                    &&& !m_future.fragments.contains_key((g_pre, obj))
                    &&& forall|s2: Step, m2: View|
                        completes(s2, g_pre) && #[trigger] model::step(m_future, m2, s2) ==>
                            !model::accepted(m_future, s2) && m2 == m_future
                }
            }
        }),
{
    let h_post = lemma_machine_step_refines(pre, post, input, h_pre);
    lemma_slots_abstraction_inv(h_pre.slots, h_pre.next);
    lemma_slots_abstraction_inv(h_post.slots, h_post.next);
    lemma_abstraction_of_facts(h_pre.slots, h_pre.next);
    lemma_abstraction_of_facts(h_post.slots, h_post.next);

    assert(matches_shape(h_pre.slots[obj], unit_shapes(pre)[obj]));
    assert(matches_shape(h_post.slots[obj], unit_shapes(post)[obj]));
    let g_pre = h_pre.slots[obj].state->loan;
    let g_post = h_post.slots[obj].state->loan;
    assert(slot_has_loan(h_pre.slots[obj], g_pre));
    assert(slot_has_loan(h_post.slots[obj], g_post));
    lemma_loan_owner(h_pre.slots, h_pre.next, obj, g_pre);
    lemma_loan_owner(h_post.slots, h_post.next, obj, g_post);
    assert(g_pre < h_pre.next);
    assert(h_pre.next <= g_post);

    let m_post = pool_abstraction(h_post);
    assert(!m_post.loans.contains_key(g_pre)) by {
        if m_post.loans.contains_key(g_pre) {
            let x = choose|x: ResourceId| #[trigger] h_post.slots.contains_key(x) && slot_has_loan(h_post.slots[x], g_pre);
            if x != obj {
                assert(h_pre.slots.contains_key(x) && slot_has_loan(h_pre.slots[x], g_pre));
                assert(!slot_has_loan(h_pre.slots[x], g_pre));
            } else {
                assert(g_pre == g_post);
            }
            assert(false);
        }
    };
    assert(!m_post.fragments.contains_key((g_pre, obj)));

    assert forall|m_future: View| #[trigger] model::reachable(m_post, m_future) implies {
        &&& !m_future.loans.contains_key(g_pre)
        &&& !m_future.fragments.contains_key((g_pre, obj))
        &&& forall|s2: Step, m2: View|
            completes(s2, g_pre) && #[trigger] model::step(m_future, m2, s2) ==>
                !model::accepted(m_future, s2) && m2 == m_future
    } by {
        model::lemma_reachable(m_post, m_future);
        assert(g_pre < m_post.next);
        assert(!m_future.loans.contains_key(g_pre));
        if m_future.fragments.contains_key((g_pre, obj)) {
            assert(fragment_valid(m_future, (g_pre, obj)));
        }
        assert forall|s2: Step, m2: View|
            completes(s2, g_pre) && #[trigger] model::step(m_future, m2, s2)
        implies !model::accepted(m_future, s2) && m2 == m_future by {
            theorems::theorem_reclamation(m_future, m2, s2);
        }
    };
    h_post
}

// ---------------------------------------------------------------------------
// 2h. Lifted Permission-Ledger Theorems (Theorem 2: Isolation & Theorem 5: Reclamation)
// ---------------------------------------------------------------------------

/// **Lifted Isolation Theorem (Theorem 2, `ledger::theorems::theorem_isolation`)**:
/// In every quiescent concrete [`BufferPool`] state `p` coupled to `h`:
/// - (a) Every step accepted on `m = pool_abstraction(h)` obeys `theorems::theorem_isolation`
///   (actions require an authorizing fragment; content changes require `Whole` or `is_final`;
///   freeing requires zero live fragments).
/// - (b) Every live physical unit of an exclusively held private block or copy write target has
///   a single `PermissionMode::Whole` (`Lifetime::Completion`) fragment held by `exclusive_holder(p, bid)`
///   and zero other fragments.
/// - (c) Every live physical unit of a shared/cached/borrowed block has only `PermissionMode::Share`
///   fragments, one per active holder in `block_shares(p, bid)` (with `Lifetime::CrossHost` for
///   cross-host borrows and `Lifetime::Completion` for local/deferred holders).
/// - (d) Every free or outside unit of every region is absent from `m.resources` and carries
///   zero live fragments.
pub proof fn theorem_buffer_pool_isolation(p: BufferPool, h: PoolLedger)
    requires
        p.safe_inv(),
        pool_track_inv(p, h),
    ensures
        ({
            let m = pool_abstraction(h);
            &&& model::inv(m)
            &&& (forall|m2: View, s: Step| #[trigger] model::step(m, m2, s) ==> {
                &&& (forall|holder: Holder, g: Generation, r: ResourceId, a: PermissionMode|
                    s == (Step::Act { holder, generation: g, resource: r, access: a })
                        && accepted(m, s)
                    ==> allowed(m, holder, g, r, a))
                &&& (forall|r: ResourceId| #[trigger]
                    m.resources.contains_key(r) && !m2.resources.contains_key(r)
                    ==> forall|k: (Generation, ResourceId)| #[trigger] m.fragments.contains_key(k) ==> k.1 != r)
            })
            &&& (forall|obj: ResourceId|
                #[trigger] pool_units(p).contains(obj)
                && block_is_exclusive(p, block_of_unit(p, obj))
            ==> {
                let holder = exclusive_holder(p, block_of_unit(p, obj));
                exists|g: Generation|
                    #[trigger] m.loans.contains_key(g)
                    && m.loans[g].holder == holder
                    && m.loans[g].term == Lifetime::Completion
                    && allowed(m, holder, g, obj, PermissionMode::Whole)
                    && (forall|g2: Generation| #[trigger] m.fragments.contains_key((g2, obj)) ==> g2 == g)
            })
            &&& (forall|obj: ResourceId, sk: ShareKey|
                #[trigger] pool_units(p).contains(obj)
                && !block_is_exclusive(p, block_of_unit(p, obj))
                && #[trigger] block_shares(p, block_of_unit(p, obj)).contains(sk)
            ==> {
                &&& exists|g: Generation|
                    #[trigger] m.loans.contains_key(g)
                    && m.loans[g].holder == share_holder(sk)
                    && m.loans[g].term == share_term(sk)
                    && allowed(m, share_holder(sk), g, obj, PermissionMode::Share)
                &&& forall|g2: Generation| #[trigger] m.fragments.contains_key((g2, obj)) ==>
                    m.fragments[(g2, obj)].access == PermissionMode::Share
            })
            &&& (forall|r: int, u: u32|
                #[trigger] region_unit_unheld(p, r, u)
            ==> {
                let obj = unit_id(r as u8, u);
                &&& !m.resources.contains_key(obj)
                &&& forall|k: (Generation, ResourceId)| #[trigger] m.fragments.contains_key(k) ==> k.1 != obj
            })
        }),
{
    let m = pool_abstraction(h);
    lemma_pool_inv_implies_ledger_inv(p, h);
    lemma_pool_units_facts(p);
    lemma_abstraction_of_facts(h.slots, h.next);

    assert forall|m2: View, s: Step| #[trigger] model::step(m, m2, s) implies {
        &&& (forall|holder: Holder, g: Generation, r: ResourceId, a: PermissionMode|
            s == (Step::Act { holder, generation: g, resource: r, access: a })
                && accepted(m, s)
            ==> allowed(m, holder, g, r, a))
        &&& (forall|r: ResourceId| #[trigger]
            m.resources.contains_key(r) && !m2.resources.contains_key(r)
            ==> forall|k: (Generation, ResourceId)| #[trigger] m.fragments.contains_key(k) ==> k.1 != r)
    } by {
        theorems::theorem_isolation(m, m2, s);
    }

    assert forall|obj: ResourceId|
        #[trigger] pool_units(p).contains(obj)
        && block_is_exclusive(p, block_of_unit(p, obj))
    implies {
        let holder = exclusive_holder(p, block_of_unit(p, obj));
        exists|g: Generation|
            #[trigger] m.loans.contains_key(g)
            && m.loans[g].holder == holder
            && m.loans[g].term == Lifetime::Completion
            && allowed(m, holder, g, obj, PermissionMode::Whole)
            && (forall|g2: Generation| #[trigger] m.fragments.contains_key((g2, obj)) ==> g2 == g)
    } by {
        assert(matches_shape(h.slots[obj], unit_shape(p, obj)));
        let g = h.slots[obj].state->loan;
        assert(slot_has_loan(h.slots[obj], g));
        lemma_loan_owner(h.slots, h.next, obj, g);
        assert(m.loans.contains_key(g));
        assert(allowed(m, exclusive_holder(p, block_of_unit(p, obj)), g, obj, PermissionMode::Whole));
        assert forall|g2: Generation| #[trigger] m.fragments.contains_key((g2, obj)) implies g2 == g by {
            assert(slot_has_loan(h.slots[obj], g2));
        }
    }

    assert forall|obj: ResourceId, sk: ShareKey|
        #[trigger] pool_units(p).contains(obj)
        && !block_is_exclusive(p, block_of_unit(p, obj))
        && #[trigger] block_shares(p, block_of_unit(p, obj)).contains(sk)
    implies {
        &&& exists|g: Generation|
            #[trigger] m.loans.contains_key(g)
            && m.loans[g].holder == share_holder(sk)
            && m.loans[g].term == share_term(sk)
            && allowed(m, share_holder(sk), g, obj, PermissionMode::Share)
        &&& forall|g2: Generation| #[trigger] m.fragments.contains_key((g2, obj)) ==>
            m.fragments[(g2, obj)].access == PermissionMode::Share
    } by {
        assert(matches_shape(h.slots[obj], unit_shape(p, obj)));
        let shares = h.slots[obj].state->shares;
        assert(shares.contains_key(sk));
        let g = shares[sk];
        lemma_loan_share_key(h.slots, h.next, obj, sk);
        assert(m.loans.contains_key(g));
        assert(allowed(m, share_holder(sk), g, obj, PermissionMode::Share));
    }

    assert forall|r: int, u: u32|
        #[trigger] region_unit_unheld(p, r, u)
    implies {
        let obj = unit_id(r as u8, u);
        &&& !m.resources.contains_key(obj)
        &&& forall|k: (Generation, ResourceId)| #[trigger] m.fragments.contains_key(k) ==> k.1 != obj
    } by {
        let obj = unit_id(r as u8, u);
        lemma_unit_id_roundtrip(r as u8, u);
        assert(!pool_units(p).contains(obj));
        assert(!m.resources.contains_key(obj));
        assert forall|k: (Generation, ResourceId)| #[trigger] m.fragments.contains_key(k) implies k.1 != obj by {
            assert(fragment_valid(m, k));
        }
    }
}

/// **Lifted Reclamation Theorem (Theorem 5, `ledger::theorems::theorem_reclamation`)**:
/// Across any [`Machine::take`] step of [`BufferPool`]:
/// - Every reclaimed unit is removed from `m_post.resources` and carries zero live fragments.
/// - Loan generations increase monotonically (`m_post.next >= m_pre.next`).
/// - Every loan `g` ended during the step (`m_pre.loans.contains_key(g) && !m_post.loans.contains_key(g)`)
///   remains dead across every future reachable ledger state `m_future`, and any late action or
///   completion under `g` is refused with zero effect.
pub proof fn theorem_buffer_pool_reclamation(
    pre: BufferPool,
    post: BufferPool,
    input: Input,
    h_pre: PoolLedger,
) -> (h_post: PoolLedger)
    requires
        <BufferPool as Machine>::spec_step(pre, post, input),
        pool_track_inv(pre, h_pre),
        shares_within_whole(post),
        h_pre.next + step_loan_budget(h_pre, post) <= u64::MAX,
    ensures
        pool_track_inv(post, h_post),
        model::reachable(pool_abstraction(h_pre), pool_abstraction(h_post)),
        ({
            let m_pre = pool_abstraction(h_pre);
            let m_post = pool_abstraction(h_post);
            &&& m_post.next >= m_pre.next
            &&& forall|obj: ResourceId|
                #[trigger] pool_units(pre).contains(obj) && !pool_units(post).contains(obj) ==> {
                    &&& !m_post.resources.contains_key(obj)
                    &&& forall|k: (Generation, ResourceId)|
                        #[trigger] m_post.fragments.contains_key(k) ==> k.1 != obj
                }
            &&& forall|g: Generation|
                #[trigger] m_pre.loans.contains_key(g) && !m_post.loans.contains_key(g) ==> {
                    &&& g < m_post.next
                    &&& forall|m_future: View| #[trigger] model::reachable(m_post, m_future) ==> {
                        &&& !m_future.loans.contains_key(g)
                        &&& forall|s2: Step, m2: View|
                            completes(s2, g) && #[trigger] model::step(m_future, m2, s2) ==>
                                !model::accepted(m_future, s2) && m2 == m_future
                    }
                }
        }),
{
    let h_post = lemma_machine_step_refines(pre, post, input, h_pre);
    let m_pre = pool_abstraction(h_pre);
    let m_post = pool_abstraction(h_post);
    lemma_slots_abstraction_inv(h_pre.slots, h_pre.next);
    lemma_slots_abstraction_inv(h_post.slots, h_post.next);
    lemma_abstraction_of_facts(h_pre.slots, h_pre.next);
    lemma_abstraction_of_facts(h_post.slots, h_post.next);
    model::lemma_reachable(m_pre, m_post);

    assert forall|obj: ResourceId|
        #[trigger] pool_units(pre).contains(obj) && !pool_units(post).contains(obj)
    implies {
        &&& !m_post.resources.contains_key(obj)
        &&& forall|k: (Generation, ResourceId)| #[trigger] m_post.fragments.contains_key(k) ==> k.1 != obj
    } by {
        assert(!h_post.slots.contains_key(obj));
        assert forall|k: (Generation, ResourceId)| #[trigger] m_post.fragments.contains_key(k) implies k.1 != obj by {
            assert(fragment_valid(m_post, k));
        }
    }

    assert forall|g: Generation|
        #[trigger] m_pre.loans.contains_key(g) && !m_post.loans.contains_key(g)
    implies {
        &&& g < m_post.next
        &&& forall|m_future: View| #[trigger] model::reachable(m_post, m_future) ==> {
            &&& !m_future.loans.contains_key(g)
            &&& forall|s2: Step, m2: View|
                completes(s2, g) && #[trigger] model::step(m_future, m2, s2) ==>
                    !model::accepted(m_future, s2) && m2 == m_future
        }
    } by {
        assert(g < m_pre.next);
        assert(g < m_post.next);
        assert forall|m_future: View| #[trigger] model::reachable(m_post, m_future) implies {
            &&& !m_future.loans.contains_key(g)
            &&& forall|s2: Step, m2: View|
                completes(s2, g) && #[trigger] model::step(m_future, m2, s2) ==>
                    !model::accepted(m_future, s2) && m2 == m_future
        } by {
            model::lemma_reachable(m_post, m_future);
            assert(!m_future.loans.contains_key(g));
            assert forall|s2: Step, m2: View|
                completes(s2, g) && #[trigger] model::step(m_future, m2, s2)
            implies !model::accepted(m_future, s2) && m2 == m_future by {
                theorems::theorem_reclamation(m_future, m2, s2);
            }
        }
    }
    h_post
}

} // verus!
