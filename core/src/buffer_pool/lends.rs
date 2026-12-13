//! Handoffs between replicas: a lend of a prefill replica's owner, and the import of its blocks
//! into a decode replica's owner.
//!
//! - **`Lend`.** Once the stamps of the batches that may still write the owner's blocks are
//!   reached, the owner is lent: it takes no other request, its blocks stay as they are, and an
//!   import may read them. The lend ends when the importer returns it ([`BufferPool::give_back`])
//!   or its lease passes, and the owner is then released as a `Detach` releases it; the queue
//!   pair that lent it is told ([`Completion::Returned`]), so that a draining scheduler can wait
//!   for its lends to end before its session closes. A lend's end never frees a block something
//!   still reads: an import of this pool holds what its copies read, and a borrow of another
//!   host's server holds the lent blocks under its connection ([`BufferPool::borrow`]) until it
//!   returns them (R9).
//! - **Revocation.** The borrow's connection is not the path that host's reads take: its
//!   Transfer Server READs the lent blocks over connections and RDMA registrations of its own,
//!   and this host's Transfer Server may copy them for it. A connection that closes therefore
//!   proves nothing of those reads, and the borrow it held is not released then: the pool asks
//!   its backend to revoke whatever may still read the lent blocks ([`Revoke`]), keeps the
//!   blocks held by that revocation, and releases them only once the backend answers that
//!   nothing can read them any more ([`BufferPool::revoked`]).
//! - **`Import`.** The owner's private blocks at the positions named are written by a task of
//!   the Transfer Server, read from the lender's blocks that hold the same request positions: a
//!   lend of this pool, whose blocks the task holds, or of another host's pool, which this host's
//!   server borrows. Each block covers the request positions its class states per block
//!   ([`crate::storage::Class::positions`]), which two layouts may state differently: an
//!   importing block then reads half of a lent block, or several lent blocks
//!   ([`crate::storage::covering`]), and the lender's block at its own position when both state
//!   the same. The owner takes no other request until the task ends. The task is responded to
//!   `Done` when it copied every page, `Failed` otherwise; the main loop returns the lend once
//!   the task ended.
//! - **An import from a running owner.** A lender of this pool that is not lent may still be
//!   read at the positions it holds shared blocks at: those blocks are committed and keep their
//!   bytes while the owner runs on. An update's target copies a running request's committed
//!   blocks into its own representation this way before the switch (`Request::Owners` lists
//!   them), so that the request's move at the switch imports only what is left. Such an import
//!   ends no lend.

use vstd::prelude::*;

use crate::collections::DenseMap;
#[cfg(verus_keep_ghost)]
use crate::collections::{
    lemma_seq_sum_at, lemma_seq_sum_concat, lemma_seq_sum_push, lemma_seq_sum_swap_remove,
    lemma_seq_sum_update, seq_sum,
};
use crate::key::Key;
use crate::storage::{
    Cause, Completion, GroupId, Lender, OwnerId, Page, RequestId, Stamps, TransportCode,
};

use super::pages::{Continuation, Effect};
use super::util::{bytes32_eq, clone_lender, devices_meet, sat_add_u32, sat_add_u64, str_eq};
use super::{
    BlockId, BufferPool, ClientId, Copy, Deadline, Deferred, Entry, Held, ImportSourceKey, QueueId,
    Taken, Target, Validity, table_get,
};
#[cfg(verus_keep_ghost)]
use super::{
    bid_seq_count, block_refs_ok_fields, block_roles_ok_fields, cache_entries_wf,
    copy_is_priv_write, copy_list_priv_write_refs, copy_list_refs, copy_priv_write_refs,
    device_pins_visible, f_bid_count, f_copy_priv_write_refs, f_copy_refs, f_entry_device_refs,
    f_entry_host_refs, f_entry_refs, f_group_commit_refs, f_held_refs, f_owner_priv_refs,
    f_owner_refs, f_owner_shared_refs, f_owner_slot_refs, f_owner_table_refs, f_vec_bid_refs,
    fill_copies_cache_wf, held_at, held_dec, held_eq, held_inc, imported_entry_wf,
    imported_sources_wf, is_load_fill, keeps_pending_commits, lemma_bid_seq_count_suffix_step,
    lemma_cache_push_kept, lemma_fills_visible_cache, lemma_load_fill_refs,
    lemma_pins_visible_push, lemma_roles_ok_drop_ghost_priv, owner_pins, spec_visible_client,
};

verus! {

/// A lent or committed source block: `(class, position, block_id, shareable)`, where `shareable`
/// is `true` for immutable committed blocks (eligible for session-scoped cross-layout dedup) and
/// `false` for live/partial private tail blocks that the successor continues writing.
type LentBlock = (u8, u32, BlockId, bool);

/// The `k`-th reference of run `s` that a release gives back one at a time, from counts `before`
/// (the counts at the start, `start`, plus every reference of `s`) down to `now` (the first `k`
/// given back already): the block still holds more references than `commit`, its committed
/// ones, which `start` bounds. This is `reclaim`'s precondition for that reference.
proof fn lemma_released_above_commit(
    now: spec_fn(BlockId) -> nat,
    before: spec_fn(BlockId) -> nat,
    start: spec_fn(BlockId) -> nat,
    commit: spec_fn(BlockId) -> nat,
    s: Seq<BlockId>,
    k: int,
)
    requires
        0 <= k < s.len(),
        held_at(before, s[k]) == held_at(start, s[k]) + bid_seq_count(s, s[k]),
        held_at(now, s[k]) + bid_seq_count(s.subrange(0, k), s[k]) == held_at(before, s[k]),
        held_at(commit, s[k]) <= held_at(start, s[k]),
    ensures
        held_at(commit, s[k]) < held_at(now, s[k]),
{
    let b = s[k];
    assert(s =~= s.subrange(0, k) + s.subrange(k, s.len() as int));
    lemma_seq_sum_concat(s.subrange(0, k), s.subrange(k, s.len() as int), f_bid_count(b));
    lemma_bid_seq_count_suffix_step(s, k);
}

/// What an import copies, as the main loop runs it ([`BufferPool::import_work`]).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ImportWork {
    /// The owner it imports from.
    pub lender: Lender,
    /// Whether this task is a batch of a streaming follow (`Request::Import { follow: true }`),
    /// which runs at `Priority::Warming` and keeps any cross-host borrow open until
    /// `Output::StopFollowRemote`.
    pub follow: bool,
    /// The transport the pages cross between the two hosts by.
    pub transport: TransportCode,
    /// The memory the importing owner's group addresses.
    pub memory: String,
    /// Per importing block, its class and position, its pages, and for a lender of this pool the
    /// lent blocks it reads, each by its position in the lender's table with its pages, by the
    /// names of their regions. The lent blocks are those that hold the importing block's
    /// positions ([`crate::storage::covering`]): the lender's block at the same position when
    /// both sides' blocks cover as many positions, half of one or several when they differ, in
    /// position order. A lender of another host lends nothing here: its server's borrow states
    /// its blocks.
    pub pages: Vec<(u8, u32, Vec<NamedPage>, Vec<LentRead>)>,
    /// For a lender of this pool, the memory its group addresses.
    pub lender_memory: Option<String>,
    /// For a lend transferred to the importing session ([`BufferPool::transfer_lend`]), the
    /// lender's epoch, which its session stated when the lend was transferred: the importer reads
    /// the lender's facts from here, its session and epoch may be gone.
    pub lender_epoch: Option<u64>,
    /// Whether the import reads a standing lend, which ends once its task ended; `false` for
    /// one that reads a running owner's shared blocks, whose owner is lent by nobody.
    pub lent: bool,
}

/// Per-position disposition of an in-flight [`Import`] task, preserving the exact order of the
/// requesting `tables` runs: `(class, at, copy_index, dedup_source)`.
/// - `copy_index = Some(ci)`: copied by `copies[ci]`; if `dedup_source` is `Some(t)`, the source
///   block was immutable and enters `BufferPool::imported_sources` on `ok == true` (`Held::Shared`),
///   otherwise mounts `Held::Private`.
/// - `copy_index = None`: already deduplicated in `BufferPool::imported_sources` under
///   `dedup_source = Some(t)`; zero-copy mounted `Held::Shared` on `ok == true`.
pub(crate) type ImportSlot = (u8, u32, Option<usize>, Option<ImportSourceKey>);

/// An import a task of the pool runs: what it keeps beside its copies until the task starts.
#[derive(Clone, Debug)]
#[cfg_attr(all(not(verus_keep_ghost), feature = "serde"), derive(serde::Serialize, serde::Deserialize))]
pub(crate) struct Import {
    /// The importing owner.
    pub(crate) owner: OwnerId,
    pub(crate) lender: Lender,
    pub(crate) follow: bool,
    pub(crate) transport: TransportCode,
    /// Whether it reads a running owner's committed blocks rather than a standing lend
    /// ([`BufferPool::committed_blocks`]).
    pub(crate) live: bool,
    /// Per-position copy/reuse plan in original `tables` order.
    pub(crate) slots: Vec<ImportSlot>,
}

/// Active streaming follow import (`Request::Import { follow: true }`).
///
/// Holds zero [`BlockId`]s: while a batch is copying, its blocks live in `workload.copies` under
/// the same `(queue, request)` key; between batches and once ended or cancelled, the follow holds
/// zero block references anywhere in [`BufferPool`].
#[derive(Clone, Debug, PartialEq, Eq)]
#[cfg_attr(all(not(verus_keep_ghost), feature = "serde"), derive(serde::Serialize, serde::Deserialize))]
pub(crate) struct Follow {
    pub(crate) owner: OwnerId,
    pub(crate) lender: Lender,
    pub(crate) transport: TransportCode,
    /// Remaining `(class, at, count)` position ranges not yet dispatched.
    pub(crate) remaining: Vec<(u8, u32, u32)>,
    /// The blocks a lender of another host announced by `FollowBatch` that an importing block
    /// not yet dispatched may still read: `(class, position, positions)`, where `position` is
    /// the block's position in the lender's table and `positions` the request positions one
    /// lent block of the class covers ([`crate::storage::Class::positions`]).
    pub(crate) remote_ready: Vec<(u8, u32, u32)>,
    /// Whether a Transfer Server copy batch is currently in flight under `(queue, request)`.
    pub(crate) in_flight: bool,
    /// Whether the lender has stopped committing (`Lend` / `Detach` / `Close` / `FollowEnded`).
    pub(crate) closing: bool,
}

/// Active cross-host streaming follow served by this pool for `(peer, client, owner)`.
///
/// Holds zero [`BlockId`]s: all retained source blocks live in `handoffs.borrows[(peer, client, owner)]`.
#[derive(Clone, Debug, PartialEq, Eq)]
#[cfg_attr(all(not(verus_keep_ghost), feature = "serde"), derive(serde::Serialize, serde::Deserialize))]
pub(crate) struct PeerFollow {
    /// Committed `(class, pos)` pairs already announced to `peer` under this single borrow.
    pub(crate) sent: Vec<(u8, u32)>,
}

/// A lend whose blocks the importing session holds in place of the lender
/// ([`BufferPool::transfer_lend`]), keyed in `handoffs.transfers` by the lender's name, which the
/// importer keeps using.
///
/// Holds zero [`BlockId`]s: the blocks are held by the borrow `(TRANSFERRED | to, lender)` in
/// `handoffs.borrows`, in the order of `positions`, so the reference counts of a transferred lend
/// are the borrow's. The borrow is released, and the record removed, when the importer's import
/// of the lend ends, when the importer returns the lend unread, or when the importer's session
/// ends.
#[derive(Clone, Debug, PartialEq, Eq)]
#[cfg_attr(all(not(verus_keep_ghost), feature = "serde"), derive(serde::Serialize, serde::Deserialize))]
pub(crate) struct Transfer {
    /// The importing session, which now holds the lend's blocks.
    pub(crate) to: ClientId,
    /// Per held block, in the borrow's order: its class and position in the lender's tables, and
    /// whether it is shareable (an immutable committed block an import may deduplicate).
    pub(crate) positions: Vec<(u8, u32, bool)>,
    /// What an import of the lend reads of the lender, as the lender stated it when the lend was
    /// transferred: its session may close and its epoch retire before the import runs.
    pub(crate) lender: TransferredLender,
}

/// The lender's facts an import of a transferred lend reads in place of the lender's session
/// ([`BufferPool::transfer_lend`]).
#[derive(Clone, Debug, PartialEq, Eq)]
#[cfg_attr(all(not(verus_keep_ghost), feature = "serde"), derive(serde::Serialize, serde::Deserialize))]
pub(crate) struct TransferredLender {
    /// The lender's epoch.
    pub(crate) epoch: u64,
    /// The memory the lent owner's group addressed, by name.
    pub(crate) memory: String,
    /// Per class of the lender's session: the request positions one of its blocks covers
    /// ([`crate::storage::Class::positions`], at least one) and the representation its blocks
    /// hold ([`super::topology::Topology::representation`]).
    pub(crate) classes: Vec<(u32, super::types::Encoding)>,
}

/// Outcome of launching one import batch ([`BufferPool::launch_import_batch`]).
enum BatchLaunch {
    /// Every requested position hit session-scoped `imported_sources` zero-copy.
    Reused(Vec<(u8, u32)>, Vec<Page>),
    /// Target unit region hit shortage before committing any block.
    Shortage,
    /// Copy task was registered in `workload.copies` and `handoffs.imports`.
    Started,
}

/// The blocks a lent owner holds, by class and position, as a borrow states them
/// ([`BufferPool::borrow`]), with the memory its group addresses.
pub type LentBlocks = (String, Vec<(u8, u32, Vec<NamedPage>)>);

/// A page by the name of its region: its first byte and its bytes, in one rank's part of the
/// region (the ranks of a group share every offset). What a task of the Transfer Server names:
/// a page of an arena lies at any byte of it, and a block of a unit region covers whole units.
pub type NamedPage = (String, u64, u64);

/// A lent block an importing block reads ([`ImportWork::pages`]): its position in the lender's
/// table and its pages, by the names of their regions.
pub type LentRead = (u32, Vec<NamedPage>);

/// The lent blocks of a lender of this pool by `(class, position)` key
/// ([`BufferPool::index_lent_blocks`]), each with whether it is shareable.
type LentIndex = DenseMap<u64, (BlockId, bool)>;

/// The bit a borrow's holder takes once the connection that held the borrow closed: the borrow
/// is then held by its revocation, under `(peer + REVOKING, client, owner)`, until the backend
/// answers the [`Revoke`] the pool asked ([`BufferPool::revoked`]). A peer is the server's number
/// of a connection, which never reaches this bit; a borrow, a return or a disconnection naming a
/// peer that does is refused.
pub const REVOKING: u64 = 0x8000_0000_0000_0000;

/// The bit of a borrow's holder that names a session of this pool rather than a connection: the
/// borrow `(TRANSFERRED | to, client, owner)` holds the blocks of a lend transferred to session
/// `to` ([`BufferPool::transfer_lend`]). A connection's number never reaches this bit: a borrow
/// by a peer that does is refused, a disconnection of one ends nothing, and only the transfer's
/// own end ([`BufferPool::return_lend`], or the close of the importing session) returns such a
/// borrow.
pub const TRANSFERRED: u64 = 0x4000_0000_0000_0000;

/// The borrow that holds the blocks of the transfer `record`: the importing session's holder and
/// the lender's name.
pub(crate) open spec fn transfer_key(record: ((ClientId, OwnerId), Transfer)) -> (u64, ClientId, OwnerId) {
    ((TRANSFERRED | (record.1.to as u64)) as u64, record.0.0, record.0.1)
}

/// The invariant of the transfer records ([`BufferPool::transfer_lend`]): every record names a
/// lender no other record names, the borrow that holds its blocks stands, and its importing
/// session is open. So the borrow of a transfer ends only with its record
/// ([`BufferPool::end_transfer`]), and a session closes only once the transfers to it ended.
#[verifier::opaque]
pub(crate) open spec fn transfers_wf(
    transfers: Seq<((ClientId, OwnerId), Transfer)>,
    borrows: Set<(u64, ClientId, OwnerId)>,
    sessions: Set<ClientId>,
) -> bool {
    &&& forall|i: int| 0 <= i < transfers.len() ==> borrows.contains(#[trigger] transfer_key(transfers[i]))
    &&& forall|i: int| 0 <= i < transfers.len() ==> sessions.contains((#[trigger] transfers[i]).1.to)
    &&& forall|i: int, j: int|
        0 <= i < transfers.len() && 0 <= j < transfers.len() && i != j
            ==> (#[trigger] transfers[i]).0 != (#[trigger] transfers[j]).0
    &&& forall|i: int| 0 <= i < transfers.len() ==> transfer_classes_wf(#[trigger] transfers[i].1)
}

/// Every class a transfer records covers at least one request position per block.
pub(crate) open spec fn transfer_classes_wf(transfer: Transfer) -> bool {
    forall|c: int| 0 <= c < transfer.lender.classes@.len() ==> (#[trigger] transfer.lender.classes@[c]).0 >= 1
}

/// [`transfers_wf`] of the pool's transfer list, borrow table and open sessions, as the pool's
/// representation invariant states it (`roles_inv`): it reads the two tables whole, so a handler
/// that changes neither of them, nor the list, keeps it without unfolding it.
#[verifier::opaque]
pub(crate) open spec fn transfers_held(
    transfers: Vec<((ClientId, OwnerId), Transfer)>,
    borrows: DenseMap<(u64, ClientId, OwnerId), Vec<BlockId>>,
    sessions: DenseMap<ClientId, u64>,
) -> bool {
    transfers_wf(transfers@, borrows.dom_spec(), sessions.dom_spec())
}

/// [`transfers_held`] is [`transfers_wf`] of the tables' keys.
pub(crate) proof fn lemma_transfers_held(
    transfers: Vec<((ClientId, OwnerId), Transfer)>,
    borrows: DenseMap<(u64, ClientId, OwnerId), Vec<BlockId>>,
    sessions: DenseMap<ClientId, u64>,
)
    ensures
        transfers_held(transfers, borrows, sessions)
            == transfers_wf(transfers@, borrows.dom_spec(), sessions.dom_spec()),
{
    reveal(transfers_held);
}

/// A holder with the transfer bit lies below the revocation bit and has the transfer bit.
pub(crate) proof fn lemma_transfer_holder(to: ClientId)
    ensures
        (TRANSFERRED | (to as u64)) & TRANSFERRED != 0,
        (TRANSFERRED | (to as u64)) < REVOKING,
{
    let t = to as u64;
    assert(t < 0x1_0000_0000u64);
    assert((0x4000_0000_0000_0000u64 | t) & 0x4000_0000_0000_0000u64 != 0) by (bit_vector);
    assert(t < 0x1_0000_0000u64 ==> (0x4000_0000_0000_0000u64 | t) < 0x8000_0000_0000_0000u64)
        by (bit_vector);
}

/// A borrow whose holder has no transfer bit, or the revocation bit, holds no transfer's blocks.
pub(crate) proof fn lemma_not_transfer_key(
    transfers: Seq<((ClientId, OwnerId), Transfer)>,
    key: (u64, ClientId, OwnerId),
)
    requires
        key.0 & TRANSFERRED == 0 || key.0 >= REVOKING,
    ensures
        forall|i: int| 0 <= i < transfers.len() ==> #[trigger] transfer_key(transfers[i]) != key,
{
    assert forall|i: int| 0 <= i < transfers.len() implies #[trigger] transfer_key(transfers[i]) != key by {
        lemma_transfer_holder(transfers[i].1.to);
    };
}

/// No transfer record of `transfers` names the borrow of session `to` for the lend of `lender`,
/// whose lender none of them names.
pub(crate) proof fn lemma_other_lender_key(
    transfers: Seq<((ClientId, OwnerId), Transfer)>,
    lender: (ClientId, OwnerId),
    to: ClientId,
)
    requires
        forall|i: int| 0 <= i < transfers.len() ==> (#[trigger] transfers[i]).0 != lender,
    ensures
        forall|i: int| 0 <= i < transfers.len()
            ==> #[trigger] transfer_key(transfers[i]) != ((TRANSFERRED | (to as u64)) as u64, lender.0, lender.1),
{
    assert forall|i: int| 0 <= i < transfers.len()
        implies #[trigger] transfer_key(transfers[i]) != ((TRANSFERRED | (to as u64)) as u64, lender.0, lender.1)
    by {
        assert(transfers[i].0 != lender);
    };
}

/// [`transfers_wf`] of no transfer.
pub(crate) proof fn lemma_transfers_wf_empty(
    borrows: Set<(u64, ClientId, OwnerId)>,
    sessions: Set<ClientId>,
)
    ensures
        transfers_wf(Seq::empty(), borrows, sessions),
{
    reveal(transfers_wf);
}

/// Number of transfer records in `transfers` currently held by session `client`.
spec fn count_transfers_to(transfers: Seq<((ClientId, OwnerId), Transfer)>, client: ClientId) -> nat
    decreases transfers.len(),
{
    if transfers.len() == 0 {
        0
    } else {
        count_transfers_to(transfers.drop_last(), client)
            + if transfers.last().1.to == client { 1nat } else { 0nat }
    }
}

proof fn lemma_count_transfers_remove(
    transfers: Seq<((ClientId, OwnerId), Transfer)>,
    index: int,
    client: ClientId,
)
    requires
        0 <= index < transfers.len(),
    ensures
        count_transfers_to(transfers.remove(index), client)
            + (if transfers[index].1.to == client { 1nat } else { 0nat })
            == count_transfers_to(transfers, client),
    decreases transfers.len(),
{
    if index == transfers.len() - 1 {
        assert(transfers.remove(index) =~= transfers.drop_last());
    } else {
        assert(transfers.remove(index).drop_last() =~= transfers.drop_last().remove(index));
        assert(transfers.remove(index).last() == transfers.last());
        lemma_count_transfers_remove(transfers.drop_last(), index, client);
    }
}

proof fn lemma_count_transfers_push(
    transfers: Seq<((ClientId, OwnerId), Transfer)>,
    record: ((ClientId, OwnerId), Transfer),
    client: ClientId,
)
    ensures
        count_transfers_to(transfers.push(record), client)
            == count_transfers_to(transfers, client)
                + if record.1.to == client { 1nat } else { 0nat },
{
    assert(transfers.push(record).drop_last() =~= transfers);
    assert(transfers.push(record).last() == record);
}

/// [`transfers_wf`] carries over a change that keeps every borrow and session a record names and
/// every record.
pub(crate) proof fn lemma_transfers_wf_frame(
    transfers: Seq<((ClientId, OwnerId), Transfer)>,
    borrows: Set<(u64, ClientId, OwnerId)>,
    sessions: Set<ClientId>,
    borrows2: Set<(u64, ClientId, OwnerId)>,
    sessions2: Set<ClientId>,
)
    requires
        transfers_wf(transfers, borrows, sessions),
        forall|i: int| 0 <= i < transfers.len() && borrows.contains(#[trigger] transfer_key(transfers[i]))
            ==> borrows2.contains(transfer_key(transfers[i])),
        forall|i: int| 0 <= i < transfers.len() && sessions.contains((#[trigger] transfers[i]).1.to)
            ==> sessions2.contains(transfers[i].1.to),
    ensures
        transfers_wf(transfers, borrows2, sessions2),
{
    reveal(transfers_wf);
}

/// [`transfers_wf`] after a record is appended whose lender no record names, whose borrow stands
/// and whose importing session is open.
pub(crate) proof fn lemma_transfers_wf_push(
    transfers: Seq<((ClientId, OwnerId), Transfer)>,
    borrows: Set<(u64, ClientId, OwnerId)>,
    sessions: Set<ClientId>,
    record: ((ClientId, OwnerId), Transfer),
)
    requires
        transfers_wf(transfers, borrows, sessions),
        borrows.contains(transfer_key(record)),
        sessions.contains(record.1.to),
        forall|i: int| 0 <= i < transfers.len() ==> (#[trigger] transfers[i]).0 != record.0,
        transfer_classes_wf(record.1),
    ensures
        transfers_wf(transfers.push(record), borrows, sessions),
{
    reveal(transfers_wf);
    let after = transfers.push(record);
    assert forall|i: int| 0 <= i < after.len() implies transfer_classes_wf(#[trigger] after[i].1) by {
        if i < transfers.len() {
            assert(after[i] == transfers[i]);
        }
    };
    assert forall|i: int| 0 <= i < after.len() implies borrows.contains(#[trigger] transfer_key(after[i])) by {
        if i < transfers.len() {
            assert(after[i] == transfers[i]);
        }
    };
    assert forall|i: int| 0 <= i < after.len() implies sessions.contains((#[trigger] after[i]).1.to) by {
        if i < transfers.len() {
            assert(after[i] == transfers[i]);
        }
    };
    assert forall|i: int, j: int|
        0 <= i < after.len() && 0 <= j < after.len() && i != j
        implies (#[trigger] after[i]).0 != (#[trigger] after[j]).0
    by {
        if i < transfers.len() && j < transfers.len() {
            assert(after[i] == transfers[i] && after[j] == transfers[j]);
        } else if i < transfers.len() {
            assert(after[i] == transfers[i] && after[j] == record);
        } else {
            assert(after[i] == record && after[j] == transfers[j]);
        }
    };
}

/// [`transfers_wf`] after the record at `index` is removed; no remaining record names its lender.
pub(crate) proof fn lemma_transfers_wf_remove(
    transfers: Seq<((ClientId, OwnerId), Transfer)>,
    borrows: Set<(u64, ClientId, OwnerId)>,
    sessions: Set<ClientId>,
    index: int,
)
    requires
        transfers_wf(transfers, borrows, sessions),
        0 <= index < transfers.len(),
    ensures
        transfers_wf(transfers.remove(index), borrows, sessions),
        forall|i: int| 0 <= i < transfers.remove(index).len()
            ==> (#[trigger] transfers.remove(index)[i]).0 != transfers[index].0,
{
    reveal(transfers_wf);
    let after = transfers.remove(index);
    assert forall|i: int| 0 <= i < after.len() implies (#[trigger] after[i]).0 != transfers[index].0 by {
        let k = if i < index { i } else { i + 1 };
        assert(after[i] == transfers[k]);
        assert(k != index);
    };
    assert forall|i: int| 0 <= i < after.len() implies borrows.contains(#[trigger] transfer_key(after[i])) by {
        let k = if i < index { i } else { i + 1 };
        assert(after[i] == transfers[k]);
    };
    assert forall|i: int| 0 <= i < after.len() implies sessions.contains((#[trigger] after[i]).1.to) by {
        let k = if i < index { i } else { i + 1 };
        assert(after[i] == transfers[k]);
    };
    assert forall|i: int| 0 <= i < after.len() implies transfer_classes_wf(#[trigger] after[i].1) by {
        let k = if i < index { i } else { i + 1 };
        assert(after[i] == transfers[k]);
    };
    assert forall|i: int, j: int|
        0 <= i < after.len() && 0 <= j < after.len() && i != j
        implies (#[trigger] after[i]).0 != (#[trigger] after[j]).0
    by {
        let ki = if i < index { i } else { i + 1 };
        let kj = if j < index { j } else { j + 1 };
        assert(after[i] == transfers[ki] && after[j] == transfers[kj]);
        assert(ki != kj);
    };
}

/// The facts [`transfers_wf`] states of one record.
pub(crate) proof fn lemma_transfers_wf_at(
    transfers: Seq<((ClientId, OwnerId), Transfer)>,
    borrows: Set<(u64, ClientId, OwnerId)>,
    sessions: Set<ClientId>,
    index: int,
)
    requires
        transfers_wf(transfers, borrows, sessions),
        0 <= index < transfers.len(),
    ensures
        borrows.contains(transfer_key(transfers[index])),
        sessions.contains(transfers[index].1.to),
        forall|i: int| 0 <= i < transfers.len() && i != index ==> (#[trigger] transfers[i]).0 != transfers[index].0,
        transfer_classes_wf(transfers[index].1),
{
    reveal(transfers_wf);
}

/// A borrow whose connection closed, which the pool asks its backend to revoke: whatever may
/// still read the lent blocks (another host's reads through exposures of this host, this host's
/// copies for that host) must be made unable to read them and be seen to have stopped before
/// the blocks are released. Only the pool makes one ([`BufferPool::borrower_gone`]), and the
/// backend answers it by consuming it ([`Revoke::revoked`]).
#[derive(Debug, PartialEq, Eq)]
pub struct Revoke {
    peer: u64,
    client: ClientId,
    owner: OwnerId,
    /// The memories that hold the borrowed blocks' content, by name: the lend's group's, and any
    /// a crossing filled.
    memories: Vec<String>,
    /// The pages of every borrowed block, by the names of their regions.
    pages: Vec<NamedPage>,
}

impl Revoke {
    /// The connection that held the borrow.
    pub fn peer(&self) -> u64 {
        self.peer
    }

    /// The lend borrowed: its session and owner.
    pub fn lend(&self) -> (ClientId, OwnerId) {
        (self.client, self.owner)
    }

    /// The memories that hold the borrowed blocks' content, by name.
    pub fn memories(&self) -> &[String] {
        self.memories.as_slice()
    }

    /// The pages of the borrowed blocks, by the names of their regions: what a read of the lend
    /// reaches, in every memory of [`Self::memories`].
    pub fn pages(&self) -> &[NamedPage] {
        self.pages.as_slice()
    }

    /// The answer to this revocation: nothing reads the borrowed blocks any more, and nothing
    /// can. The backend makes it only once it saw that, and only from the revocation it answers.
    pub fn revoked(self) -> (res: Revoked)
        ensures
            res.spec_key() == self.spec_key(),
    {
        Revoked {
            peer: self.peer,
            client: self.client,
            owner: self.owner,
        }
    }

    /// Specification identity `(peer, client, owner)` of the revoked borrow requested by `self`.
    pub closed spec fn spec_key(&self) -> (u64, ClientId, OwnerId) {
        (self.peer, self.client, self.owner)
    }
}

/// The backend's answer to a [`Revoke`], which only consuming it makes: what could read the
/// borrowed blocks was revoked and has stopped ([`BufferPool::revoked`]).
#[derive(Debug, PartialEq, Eq)]
pub struct Revoked {
    peer: u64,
    client: ClientId,
    owner: OwnerId,
}

impl Revoked {
    /// Specification identity `(peer, client, owner)` of the revoked borrow answered by `self`.
    pub closed spec fn spec_key(&self) -> (u64, ClientId, OwnerId) {
        (self.peer, self.client, self.owner)
    }
}

/// Opaque predicate asserting every `BlockId` in a lent-blocks lookup map is live in `blocks`.
#[verifier::opaque]
pub(crate) open spec fn reads_index_live(
    index: crate::collections::DenseMap<u64, (BlockId, bool)>,
    blocks: Seq<Option<super::Block>>,
) -> bool {
    &&& index.wf()
    &&& forall|k: u64| #[trigger] index.dom_spec().contains(k) ==> (
        (index.map_view()[k].0 as int) < blocks.len()
        && blocks[index.map_view()[k].0 as int].is_some()
    )
}

/// Proves exact refcount balance, role exclusivity, and `fill_copies_cache_wf` across
/// [`BufferPool::promote_imported_swap`]'s atomic transfer of `block` from `imported_sources`
/// into `cache[cidx].device`. Isolated from `BufferPool::inv` so `promote_imported_swap`
/// verifies at default Verus rlimit.
proof fn lemma_promote_imported_refs_and_roles(
    pre_imp_vals: Seq<BlockId>,
    post_imp_vals: Seq<BlockId>,
    rm_idx: int,
    pre_cache_vals: Seq<Entry>,
    post_cache_vals: Seq<Entry>,
    cidx: int,
    new_entry: Entry,
    block: BlockId,
    maker: Option<u64>,
    blocks: Seq<Option<super::Block>>,
    owners: Seq<super::Owner>,
    groups: Seq<super::Group>,
    holds: Seq<Vec<BlockId>>,
    borrows: Seq<Vec<BlockId>>,
    placing: Seq<super::pages::Placing>,
    copies: Seq<Vec<super::Copy>>,
    gh: spec_fn(BlockId) -> nat,
    gp: spec_fn(BlockId) -> nat,
    gc: spec_fn(BlockId) -> nat,
)
    requires
        0 <= rm_idx < pre_imp_vals.len(),
        pre_imp_vals[rm_idx] == block,
        post_imp_vals == if rm_idx == pre_imp_vals.len() - 1 {
            pre_imp_vals.drop_last()
        } else {
            pre_imp_vals.update(rm_idx, pre_imp_vals.last()).drop_last()
        },
        0 <= cidx < pre_cache_vals.len(),
        post_cache_vals == pre_cache_vals.update(cidx, new_entry),
        new_entry.device@ == pre_cache_vals[cidx].device@.push((block, maker)),
        new_entry.host == pre_cache_vals[cidx].host,
        forall|b: BlockId| #[trigger] block_refs_ok_fields(
            blocks,
            gh,
            pre_cache_vals,
            owners,
            groups,
            holds,
            borrows,
            placing,
            copies,
            pre_imp_vals,
            b,
        ),
        forall|b: BlockId| #[trigger] block_roles_ok_fields(
            pre_cache_vals,
            owners,
            groups,
            holds,
            copies,
            pre_imp_vals,
            gh,
            gp,
            gc,
            b,
        ),
        fill_copies_cache_wf(copies, pre_cache_vals),
    ensures
        forall|b: BlockId| #[trigger] block_refs_ok_fields(
            blocks,
            gh,
            post_cache_vals,
            owners,
            groups,
            holds,
            borrows,
            placing,
            copies,
            post_imp_vals,
            b,
        ),
        forall|b: BlockId| #[trigger] block_roles_ok_fields(
            post_cache_vals,
            owners,
            groups,
            holds,
            copies,
            post_imp_vals,
            gh,
            gp,
            gc,
            b,
        ),
        fill_copies_cache_wf(copies, post_cache_vals),
{
    let pre_entry = pre_cache_vals[cidx];
    lemma_seq_sum_at(pre_imp_vals, rm_idx, f_bid_count(block));
    assert(block_roles_ok_fields(
        pre_cache_vals,
        owners,
        groups,
        holds,
        copies,
        pre_imp_vals,
        gh,
        gp,
        gc,
        block,
    ));

    assert forall|b: BlockId| #[trigger] seq_sum(post_imp_vals, f_bid_count(b))
        + (if b == block { 1nat } else { 0nat })
        == seq_sum(pre_imp_vals, f_bid_count(b))
    by {
        lemma_seq_sum_swap_remove(pre_imp_vals, rm_idx, f_bid_count(b));
    };
    assert forall|b: BlockId| #[trigger] seq_sum(post_cache_vals, f_entry_refs(b))
        == seq_sum(pre_cache_vals, f_entry_refs(b)) + (if b == block { 1nat } else { 0nat })
    by {
        lemma_seq_sum_push(pre_entry.device@, (block, maker), super::f_device_refs(b));
        lemma_seq_sum_update(pre_cache_vals, cidx, new_entry, f_entry_refs(b));
    };
    assert forall|b: BlockId| #[trigger] seq_sum(post_cache_vals, f_entry_device_refs(b))
        == seq_sum(pre_cache_vals, f_entry_device_refs(b))
            + (if b == block { 1nat } else { 0nat })
    by {
        lemma_seq_sum_push(pre_entry.device@, (block, maker), super::f_device_refs(b));
        lemma_seq_sum_update(pre_cache_vals, cidx, new_entry, f_entry_device_refs(b));
    };
    assert forall|b: BlockId| #[trigger] seq_sum(post_cache_vals, f_entry_host_refs(b))
        == seq_sum(pre_cache_vals, f_entry_host_refs(b))
    by {
        lemma_seq_sum_update(pre_cache_vals, cidx, new_entry, f_entry_host_refs(b));
    };

    assert forall|b: BlockId| #[trigger] block_refs_ok_fields(
        blocks,
        gh,
        post_cache_vals,
        owners,
        groups,
        holds,
        borrows,
        placing,
        copies,
        post_imp_vals,
        b,
    ) by {
        assert(block_refs_ok_fields(
            blocks,
            gh,
            pre_cache_vals,
            owners,
            groups,
            holds,
            borrows,
            placing,
            copies,
            pre_imp_vals,
            b,
        ));
    };

    assert forall|b: BlockId| #[trigger] block_roles_ok_fields(
        post_cache_vals,
        owners,
        groups,
        holds,
        copies,
        post_imp_vals,
        gh,
        gp,
        gc,
        b,
    ) by {
        assert(block_roles_ok_fields(
            pre_cache_vals,
            owners,
            groups,
            holds,
            copies,
            pre_imp_vals,
            gh,
            gp,
            gc,
            b,
        ));
    };

    assert forall|ti: int, ci: int|
        0 <= ti < copies.len()
            && 0 <= ci < (#[trigger] copies[ti])@.len()
    implies {
        let cp = (#[trigger] copies[ti]@[ci]);
        cp.fill ==> match cp.to {
            Target::Owner { key: Some(_), .. } =>
                seq_sum(post_cache_vals, f_entry_device_refs(cp.write)) == 1,
            Target::Entry { remote: false, .. } =>
                seq_sum(post_cache_vals, f_entry_host_refs(cp.write)) == 1
                    && forall|k: int| 0 <= k < copies[ti]@.len()
                        ==> (#[trigger] copies[ti]@[k]).deadline.is_none(),
            Target::Memory { .. } => true,
            _ => false,
        }
    } by {
        let cp = copies[ti]@[ci];
        if cp.fill {
            match cp.to {
                Target::Owner { key: Some(_), .. } => {
                    assert(seq_sum(pre_cache_vals, f_entry_device_refs(cp.write)) == 1);
                    assert(cp.write != block);
                }
                Target::Entry { remote: false, .. } => {
                    assert(seq_sum(pre_cache_vals, f_entry_host_refs(cp.write)) == 1);
                }
                _ => {}
            }
        }
    };
}

/// Proves [`imported_sources_wf`] and [`super::imported_by_block_wf`] after removing `(imp_key,
/// block)` from `imported_sources` and `imported_by_block`. Isolated so `promote_imported_swap`
/// keeps its SMT context compact at default Verus rlimit.
proof fn lemma_promote_imported_maps_wf(
    pre_imp: crate::collections::DenseMap<ImportSourceKey, BlockId>,
    post_imp: crate::collections::DenseMap<ImportSourceKey, BlockId>,
    pre_rev: crate::collections::DenseMap<BlockId, ImportSourceKey>,
    post_rev: crate::collections::DenseMap<BlockId, ImportSourceKey>,
    imp_key: ImportSourceKey,
    block: BlockId,
    blocks: Seq<Option<super::Block>>,
    owners_map: Map<(ClientId, OwnerId), super::Owner>,
    sessions_map: Map<ClientId, u64>,
)
    requires
        pre_imp.wf(),
        post_imp.wf(),
        pre_rev.wf(),
        post_rev.wf(),
        pre_imp.dom_spec().contains(imp_key),
        pre_imp.map_view()[imp_key] == block,
        post_imp.map_view() == pre_imp.map_view().remove(imp_key),
        post_rev.map_view() == pre_rev.map_view().remove(block),
        imported_sources_wf(
            pre_imp.keys_spec(),
            pre_imp.vals_spec(),
            blocks,
            owners_map,
            sessions_map,
        ),
        super::imported_by_block_wf(pre_imp.map_view(), pre_rev),
    ensures
        imported_sources_wf(
            post_imp.keys_spec(),
            post_imp.vals_spec(),
            blocks,
            owners_map,
            sessions_map,
        ),
        super::imported_by_block_wf(post_imp.map_view(), post_rev),
{
    reveal(super::imported_by_block_wf);
    reveal(imported_sources_wf);
    pre_imp.lemma_wf_lens();
    post_imp.lemma_wf_lens();
    let pre_fwd = pre_imp.map_view();
    let pre_rev_m = pre_rev.map_view();
    assert forall|k2: ImportSourceKey|
        #[trigger] post_imp.map_view().dom().contains(k2)
    implies (
        post_rev.map_view().dom().contains(post_imp.map_view()[k2])
        && post_rev.map_view()[post_imp.map_view()[k2]] == k2
    ) by {
        assert(k2 != imp_key);
        assert(pre_fwd.dom().contains(k2));
        assert(pre_rev_m.dom().contains(pre_fwd[k2]));
        assert(pre_rev_m[pre_fwd[k2]] == k2);
        assert(pre_fwd.dom().contains(imp_key));
        assert(pre_fwd[imp_key] == block);
        assert(pre_rev_m[block] == imp_key);
        assert(pre_fwd[k2] != block);
    };
    assert forall|b2: BlockId|
        #[trigger] post_rev.map_view().dom().contains(b2)
    implies (
        post_imp.map_view().dom().contains(post_rev.map_view()[b2])
        && post_imp.map_view()[post_rev.map_view()[b2]] == b2
    ) by {
        assert(b2 != block);
        assert(pre_rev_m.dom().contains(b2));
        assert(pre_fwd.dom().contains(pre_rev_m[b2]));
        assert(pre_fwd[pre_rev_m[b2]] == b2);
        assert(pre_rev_m[b2] != imp_key);
    };
    assert forall|i: int| 0 <= i < post_imp.keys_spec().len() implies
        imported_entry_wf(
            #[trigger] post_imp.keys_spec()[i],
            post_imp.vals_spec()[i],
            blocks,
            owners_map,
            sessions_map,
        )
    by {
        post_imp.lemma_map_view_at(i);
        let k2 = post_imp.keys_spec()[i];
        assert(pre_imp.dom_spec().contains(k2));
        let src = choose|j: int| 0 <= j < pre_imp.keys_spec().len() && pre_imp.keys_spec()[j] == k2;
        pre_imp.lemma_map_view_at(src);
        assert(imported_entry_wf(
            pre_imp.keys_spec()[src],
            pre_imp.vals_spec()[src],
            blocks,
            owners_map,
            sessions_map,
        ));
        assert(post_imp.vals_spec()[i] == pre_imp.vals_spec()[src]);
    };
}

/// Pushing `(block, maker)` onto `pre_cache_vals[cidx].device` preserves [`cache_entries_wf`]
/// when `block` has valid storage and a region distinct from every existing device copy in that
/// entry. Isolated in a standalone lemma so [`BufferPool::promote_imported_swap`] keeps low SMT
/// quantifier load without touching rlimits.
proof fn lemma_cache_entries_wf_push_device(
    pre_cache_vals: Seq<Entry>,
    post_cache_vals: Seq<Entry>,
    blocks: Seq<Option<super::Block>>,
    cidx: int,
    new_entry: Entry,
    block: BlockId,
    maker: Option<u64>,
)
    requires
        0 <= cidx < pre_cache_vals.len(),
        post_cache_vals == pre_cache_vals.update(cidx, new_entry),
        new_entry.device@ == pre_cache_vals[cidx].device@.push((block, maker)),
        cache_entries_wf(pre_cache_vals, blocks),
        (block as int) < blocks.len(),
        blocks[block as int].is_some(),
        blocks[block as int].unwrap().valid.nonempty_spec(),
        blocks[block as int].unwrap().has_storage_spec(),
        forall|d: int|
            0 <= d < pre_cache_vals[cidx].device@.len() ==> {
                let ob = (#[trigger] pre_cache_vals[cidx].device@[d]).0;
                blocks[ob as int].unwrap().region_spec()
                    != blocks[block as int].unwrap().region_spec()
            },
    ensures
        cache_entries_wf(post_cache_vals, blocks),
{
    let pre_entry = pre_cache_vals[cidx];
    assert forall|ci: int| 0 <= ci < post_cache_vals.len() implies {
        let dev = (#[trigger] post_cache_vals[ci]).device@;
        &&& forall|d: int| 0 <= d < dev.len() ==> {
            let bid = (#[trigger] dev[d]).0;
            (bid as int) < blocks.len()
                && blocks[bid as int].is_some()
                && blocks[bid as int].unwrap().valid.nonempty_spec()
                && blocks[bid as int].unwrap().has_storage_spec()
        }
        &&& forall|d1: int, d2: int|
            #![trigger dev[d1], dev[d2]]
            0 <= d1 < d2 < dev.len() ==> {
                let b1 = dev[d1].0;
                let b2 = dev[d2].0;
                blocks[b1 as int].unwrap().region_spec()
                    != blocks[b2 as int].unwrap().region_spec()
            }
    } by {
        if ci != cidx {
            assert(post_cache_vals[ci] == pre_cache_vals[ci]);
        } else {
            let dev = new_entry.device@;
            assert forall|d: int| 0 <= d < dev.len() implies {
                let bid = (#[trigger] dev[d]).0;
                (bid as int) < blocks.len()
                    && blocks[bid as int].is_some()
                    && blocks[bid as int].unwrap().valid.nonempty_spec()
                    && blocks[bid as int].unwrap().has_storage_spec()
            } by {
                if d < pre_entry.device@.len() {
                    assert(dev[d] == pre_entry.device@[d]);
                } else {
                    assert(dev[d].0 == block);
                }
            };
            assert forall|d1: int, d2: int|
                #![trigger dev[d1], dev[d2]]
                0 <= d1 < d2 < dev.len()
            implies {
                let b1 = dev[d1].0;
                let b2 = dev[d2].0;
                blocks[b1 as int].unwrap().region_spec()
                    != blocks[b2 as int].unwrap().region_spec()
            } by {
                if d2 < pre_entry.device@.len() {
                    assert(dev[d1] == pre_entry.device@[d1]);
                    assert(dev[d2] == pre_entry.device@[d2]);
                } else {
                    assert(dev[d1] == pre_entry.device@[d1]);
                    assert(dev[d2].0 == block);
                }
            };
        }
    };
}

impl BufferPool {
    /// A block's places as pages by the names of their regions.
    fn named_pages(&self, block_id: BlockId) -> Vec<NamedPage>
        requires
            self.inv(),
    {
        let stated = self.block_stated(block_id);
        let mut out: Vec<NamedPage> = Vec::with_capacity(stated.len());
        let mut i: usize = 0;
        while i < stated.len()
            invariant
                self.inv(),
                0 <= i <= stated@.len(),
            decreases stated@.len() - i,
        {
            let page = stated[i];
            let name = if page.arena <= 255 { self.region_name(page.arena as u8) } else { "" };
            out.push((name.to_owned(), page.offset, page.bytes));
            i = i + 1;
        }
        out
    }

    /// See [`crate::storage::Request::Lend`]. R3: the lend takes effect once the stamps are
    /// reached; until then the owner takes no other request either.
    pub(crate) fn lend(
        &mut self,
        queue: QueueId,
        request: RequestId,
        owner: OwnerId,
        lease: u64,
        after: Stamps,
    ) -> (res: Taken)
        requires
            old(self).inv(),
        ensures
            final(self).inv(),
            held_eq(final(self)._ghost_held@, old(self)._ghost_held@),
            held_eq(final(self)._ghost_priv@, old(self)._ghost_priv@),
            held_eq(final(self)._ghost_commit@, old(self)._ghost_commit@),
            super::keeps_outputs(*old(self), *final(self)),
            final(self).workload.now == old(self).workload.now,
            final(self).topology.regions@.len() == old(self).topology.regions@.len(),
    {
        let client = queue.0;
        if let Err(c) = self.workload.settled(client, owner) {
            return Err(c);
        }
        if let Err(c) = self.workload.stamped(client, &after) {
            return Err(c);
        }
        // R1: an owner a copy writes for, or whose crossing waits or runs, is not lent.
        if self.copied(client, owner) || self.replicating(client, owner, None) {
            return Err(Cause::Copy);
        }
        if let Some(idx) = self.workload.owners_find(client, owner) {
            self.owner_set_moving(idx, true);
        }
        proof {
            assert forall|b: BlockId| #[trigger] held_at(self._ghost_priv@, b) <= held_at(self._ghost_held@, b)
            by {
                assert(super::block_roles_ok_fields(
                    self.store.cache.vals_spec(),
                    self.workload.owners.vals_spec(),
                    self.workload.groups.vals_spec(),
                    self.store.holds.vals_spec(),
                    self.workload.copies.vals_spec(),
                    self.handoffs.imported_sources.vals_spec(),
                    self._ghost_held@,
                    self._ghost_priv@,
                    self._ghost_commit@,
                    b,
                ));
            };
            assert forall|b: BlockId| #[trigger] held_at(self._ghost_commit@, b) <= held_at(self._ghost_held@, b)
            by {
                assert(super::block_roles_ok_fields(
                    self.store.cache.vals_spec(),
                    self.workload.owners.vals_spec(),
                    self.workload.groups.vals_spec(),
                    self.store.holds.vals_spec(),
                    self.workload.copies.vals_spec(),
                    self.handoffs.imported_sources.vals_spec(),
                    self._ghost_held@,
                    self._ghost_priv@,
                    self._ghost_commit@,
                    b,
                ));
            };
        }
        self.defer(
            client,
            after,
            Deferred::Lend {
                queue,
                request,
                owner,
                lease,
                rest: Vec::new(),
            },
        );
        Ok(None)
    }

    /// A lend takes effect: an import may read the owner's blocks until its lease passes.
    pub(crate) fn lent(&mut self, queue: QueueId, request: RequestId, owner: OwnerId, lease: u64)
        requires
            old(self).inv(),
        ensures
            final(self).inv(),
            final(self)._ghost_held@ == old(self)._ghost_held@,
            final(self)._ghost_priv@ == old(self)._ghost_priv@,
            final(self)._ghost_commit@ == old(self)._ghost_commit@,
            keeps_pending_commits(*old(self), *final(self)),
            super::keeps_outputs(*old(self), *final(self)),
            final(self).workload.now == old(self).workload.now,
            final(self).topology.regions@.len() == old(self).topology.regions@.len(),
            final(self).workload.groups == old(self).workload.groups,
            final(self).workload.owners == old(self).workload.owners,
            final(self).topology.sessions == old(self).topology.sessions,
            super::reclaim_frame(*old(self), *final(self)),
    {
        let client = queue.0;
        if self.workload.owners_find(client, owner).is_some() {
            let caps_before = self.snapshot_region_caps_for_peer(client);
            let deadline = sat_add_u64(self.workload.now, lease);
            self.lends_insert(queue, owner, deadline);
            self.notify_cap_lifted(&caps_before);
        }
        self.close_follows_for(client, owner);
        self.complete(queue, request, Completion::Done);
    }

    /// The lend of the owner `owner` of `client` ends: the owner is released as a `Detach`
    /// releases it, every stamp it waited for being reached, and the queue pair that lent it is
    /// told so ([`Completion::Returned`], under request number 0). What still reads its blocks
    /// keeps them (R9). Returns whether such a lend stood; when it did, the lent owner no longer
    /// stands: nothing after its release (sweeping, settling, completing) attaches an owner.
    pub(crate) fn give_back(&mut self, client: ClientId, owner: OwnerId) -> (changed: bool)
        requires
            old(self).inv(),
        ensures
            final(self).inv(),
            super::keeps_held(*old(self), *final(self)),
            super::keeps_outputs(*old(self), *final(self)),
            final(self).now_spec() == old(self).now_spec(),
            final(self).num_regions_spec() == old(self).num_regions_spec(),
            super::borrows_preserved(*old(self), *final(self)),
            super::live_copies_preserved(*old(self), *final(self)),
            changed == old(self).lend_stands(client, owner),
            changed ==> !final(self).owner_stands(client, owner),
    {
        // The lend ends with its owner: the owner goes first, so that no owner outlives its lend
        // holding a host block ([`super::host_blocks_lent_wf`]).
        let lender = match self.handoffs.lends_find(client, owner) {
            Some(idx) => (client, self.handoffs.lends.val_at(idx).1),
            None => {
                proof {
                    super::lemma_reclaim_frame_preserves(*old(self), *self);
                }
                return false;
            }
        };
        self.orphan(client, owner);
        if let Some(found) = self.owners_remove(client, owner) {
            let blocks = self.disown_owner(found);
            let ghost after_rm = self._ghost_held@;
            proof {
                assert forall|b: BlockId|
                    #[trigger] held_at(old(self)._ghost_priv@, b) <= held_at(old(self)._ghost_held@, b)
                    && held_at(old(self)._ghost_commit@, b) <= held_at(old(self)._ghost_held@, b)
                by {
                    assert(block_roles_ok_fields(
                        old(self).store.cache.vals_spec(),
                        old(self).workload.owners.vals_spec(),
                        old(self).workload.groups.vals_spec(),
                        old(self).store.holds.vals_spec(),
                        old(self).workload.copies.vals_spec(),
                        old(self).handoffs.imported_sources.vals_spec(),
                        old(self)._ghost_held@,
                        old(self)._ghost_priv@,
                        old(self)._ghost_commit@,
                        b,
                    ));
                };
            }
            let mut i: usize = 0;
            while i < blocks.len()
                invariant
                    self.inv(),
                    super::keeps_outputs(*old(self), *self),
                    super::reclaim_frame(*old(self), *self),
                    self.workload.now == old(self).workload.now,
                    self.topology.regions@.len() == old(self).topology.regions@.len(),
                    self._ghost_priv@ == old(self)._ghost_priv@,
                    self._ghost_commit@ == old(self)._ghost_commit@,
                    0 <= i <= blocks@.len(),
                    !self.workload.owners.dom_spec().contains((client, owner)),
                    forall|b: BlockId| #[trigger] held_at(old(self)._ghost_priv@, b) <= held_at(old(self)._ghost_held@, b)
                        && held_at(old(self)._ghost_commit@, b) <= held_at(old(self)._ghost_held@, b),
                    forall|b: BlockId| #[trigger] held_at(after_rm, b)
                        == held_at(old(self)._ghost_held@, b) + bid_seq_count(blocks@, b),
                    forall|b: BlockId| #[trigger] held_at(self._ghost_held@, b)
                        + bid_seq_count(blocks@.subrange(0, i as int), b)
                        == held_at(after_rm, b),
                decreases blocks@.len() - i,
            {
                proof {
                    assert(blocks@ =~= blocks@.subrange(0, i as int) + blocks@.subrange(i as int, blocks@.len() as int));
                    lemma_seq_sum_concat(
                        blocks@.subrange(0, i as int),
                        blocks@.subrange(i as int, blocks@.len() as int),
                        f_bid_count(blocks@[i as int]),
                    );
                    lemma_bid_seq_count_suffix_step(blocks@, i as int);
                    let b_i = blocks@[i as int];
                    assert(held_at(old(self)._ghost_priv@, b_i) <= held_at(old(self)._ghost_held@, b_i));
                    assert(held_at(old(self)._ghost_commit@, b_i) <= held_at(old(self)._ghost_held@, b_i));
                    assert(held_at(self._ghost_held@, b_i) >= 1);
                    assert(held_at(self._ghost_commit@, b_i) < held_at(self._ghost_held@, b_i));
                }
                self.reclaim(blocks[i]);
                proof {
                    assert(blocks@.subrange(0, i + 1).drop_last() =~= blocks@.subrange(0, i as int));
                    assert(blocks@.subrange(0, i + 1).last() == blocks@[i as int]);
                    assert forall|b: BlockId| #[trigger] held_at(self._ghost_held@, b)
                        + bid_seq_count(blocks@.subrange(0, i + 1), b)
                        == held_at(after_rm, b)
                    by {
                        lemma_seq_sum_push(blocks@.subrange(0, i as int), blocks@[i as int], f_bid_count(b));
                    };
                }
                i = i + 1;
            }
            proof {
                assert(blocks@.subrange(0, blocks@.len() as int) =~= blocks@);
            }
        }
        let _ = self.lends_remove(client, owner);
        let ghost released_owners = self.workload.owners.dom_spec();
        self.sweep();
        let ghost after_sweep = *self;
        proof {
            super::lemma_reclaim_frame_preserves(*old(self), after_sweep);
        }
        self.settle();
        let ghost after_settle = *self;
        self.complete(lender, RequestId(0), Completion::Returned { owner });
        proof {
            super::lemma_borrows_preserved_trans(*old(self), after_sweep, after_settle);
            super::lemma_live_copies_preserved_trans(*old(self), after_sweep, after_settle);
            super::lemma_reclaim_frame_preserves(after_settle, *self);
            super::lemma_borrows_preserved_trans(*old(self), after_settle, *self);
            super::lemma_live_copies_preserved_trans(*old(self), after_settle, *self);
            // Sweeping, settling and completing name the owners the release left: the lent owner
            // does not come back.
            assert(!released_owners.contains((client, owner)));
            assert(self.workload.owners.dom_spec() == released_owners);
        }
        true
    }

    /// The lends whose lease passed by `now` end ([`Self::give_back`]), in the order of their
    /// owners. Returns whether one did.
    pub(crate) fn expire_lends(&mut self, now: u64) -> (expired: bool)
        requires
            old(self).inv(),
        ensures
            final(self).inv(),
            held_eq(final(self)._ghost_held@, old(self)._ghost_held@),
            held_eq(final(self)._ghost_priv@, old(self)._ghost_priv@),
            held_eq(final(self)._ghost_commit@, old(self)._ghost_commit@),
            super::keeps_outputs(*old(self), *final(self)),
            final(self).workload.now == old(self).workload.now,
            final(self).topology.regions@.len() == old(self).topology.regions@.len(),
            super::borrows_preserved(*old(self), *final(self)),
            super::live_copies_preserved(*old(self), *final(self)),
    {
        let mut due: Vec<(ClientId, OwnerId)> = Vec::new();
        let mut i: usize = 0;
        while i < self.handoffs.lends.len()
            invariant
                self.inv(),
                *self == *old(self),
                0 <= i <= self.handoffs.lends.keys_spec().len(),
            decreases self.handoffs.lends.keys_spec().len() - i,
        {
            if self.handoffs.lends.val_at(i).0 <= now {
                due.push(*self.handoffs.lends.key_at(i));
            }
            i = i + 1;
        }
        // Sort `due` by ascending `(ClientId, OwnerId.0)` for deterministic lease expiration order.
        let due_len = due.len();
        let mut si: usize = 1;
        while si < due_len
            invariant
                due@.len() == due_len,
                1 <= si <= due_len || due_len == 0,
            decreases if due_len > si { due_len - si } else { 0 },
        {
            let mut sj = si;
            while sj > 0
                invariant
                    due@.len() == due_len,
                    0 <= sj <= si < due_len,
                decreases sj,
            {
                let a = due[sj - 1];
                let b = due[sj];
                if b.0 < a.0 || (b.0 == a.0 && b.1.0 < a.1.0) {
                    due.set(sj - 1, b);
                    due.set(sj, a);
                    sj = sj - 1;
                } else {
                    break;
                }
            }
            si = si + 1;
        }
        proof {
            super::lemma_preserved_refl(*self);
        }
        let mut j: usize = 0;
        while j < due.len()
            invariant
                self.inv(),
                held_eq(self._ghost_held@, old(self)._ghost_held@),
                held_eq(self._ghost_priv@, old(self)._ghost_priv@),
                held_eq(self._ghost_commit@, old(self)._ghost_commit@),
                super::keeps_outputs(*old(self), *self),
                self.workload.now == old(self).workload.now,
                self.topology.regions@.len() == old(self).topology.regions@.len(),
                super::borrows_preserved(*old(self), *self),
                super::live_copies_preserved(*old(self), *self),
                0 <= j <= due@.len(),
            decreases due@.len() - j,
        {
            let ghost pre_gb = *self;
            let (client, owner) = due[j];
            let _ = self.give_back(client, owner);
            proof {
                super::lemma_borrows_preserved_trans(*old(self), pre_gb, *self);
                super::lemma_live_copies_preserved_trans(*old(self), pre_gb, *self);
            }
            j = j + 1;
        }
        due.len() > 0
    }

    /// The earliest lease of a lend: when [`Self::tick`] next ends one.
    pub(crate) fn next_lease(&self) -> Option<u64>
        requires
            self.inv(),
    {
        let mut best: Option<u64> = None;
        let mut i: usize = 0;
        while i < self.handoffs.lends.len()
            invariant
                self.inv(),
                0 <= i <= self.handoffs.lends.keys_spec().len(),
            decreases self.handoffs.lends.keys_spec().len() - i,
        {
            let d = self.handoffs.lends.val_at(i).0;
            best = match best {
                Some(b) if b <= d => Some(b),
                _ => Some(d),
            };
            i = i + 1;
        }
        best
    }

    /// The blocks the lent owner `owner` of `client` holds, by class and position, with the
    /// memory its group addresses; `None` when no such lend stands.
    fn lent_blocks(&self, client: ClientId, owner: OwnerId) -> (res: Option<(u8, Vec<LentBlock>)>)
        requires
            self.inv(),
        ensures
            match res {
                Some((_, blks)) => forall|i: int| 0 <= i < blks@.len() ==>
                    (#[trigger] blks@[i].2 as int) < self.store.blocks@.len()
                    && self.store.blocks@[blks@[i].2 as int].is_some(),
                None => true,
            },
    {
        if self.handoffs.lends_find(client, owner).is_none() {
            return None;
        }
        let oidx = match self.workload.owners_find(client, owner) {
            Some(idx) => idx,
            None => return None,
        };
        let group_id = self.workload.owners.val_at(oidx).group;
        let gidx = match self.workload.groups_find(client, group_id) {
            Some(idx) => idx,
            None => return None,
        };
        let memory = self.workload.groups.val_at(gidx).memory;
        let mut blocks: Vec<LentBlock> = Vec::new();
        let tables = &self.workload.owners.val_at(oidx).tables;
        let mut c: usize = 0;
        while c < tables.len()
            invariant
                self.inv(),
                oidx < self.workload.owners.keys_spec().len(),
                tables@ == self.workload.owners.vals_spec()[oidx as int].tables@,
                0 <= c <= tables@.len(),
                forall|i: int| 0 <= i < blocks@.len() ==>
                    (#[trigger] blocks@[i].2 as int) < self.store.blocks@.len()
                    && self.store.blocks@[blocks@[i].2 as int].is_some(),
            decreases tables@.len() - c,
        {
            let table = &tables[c];
            let mut k: usize = 0;
            while k < table.len()
                invariant
                    self.inv(),
                    oidx < self.workload.owners.keys_spec().len(),
                    tables@ == self.workload.owners.vals_spec()[oidx as int].tables@,
                    c < tables@.len(),
                    table@ == tables@[c as int]@,
                    0 <= k <= table@.len(),
                    forall|i: int| 0 <= i < blocks@.len() ==>
                        (#[trigger] blocks@[i].2 as int) < self.store.blocks@.len()
                        && self.store.blocks@[blocks@[i].2 as int].is_some(),
                decreases table@.len() - k,
            {
                let (position, ref held) = table[k];
                let bid = held.block_id();
                let shareable = !held.is_private() || self.store.committed(bid);
                proof {
                    self.workload.owners.lemma_wf_lens();
                    lemma_seq_sum_at(table@, k as int, f_held_refs(bid));
                    lemma_seq_sum_at(tables@, c as int, f_owner_table_refs(bid));
                    lemma_seq_sum_at(self.workload.owners.vals_spec(), oidx as int, f_owner_refs(bid));
                    self.lemma_held_is_live(bid);
                }
                blocks.push((c as u8, position, bid, shareable));
                k = k + 1;
            }
            c = c + 1;
        }
        Some((memory, blocks))
    }

    /// Spec predicate asserting that `bid` is a live committed block at `(class, pos)` of
    /// running (non-moving) owner `(client, owner)`: either `Held::Shared(bid)` or
    /// `Held::Private(bid)` with `Block::committed == true`.
    pub(crate) open spec fn block_is_committed_spec(
        &self,
        client: ClientId,
        owner: OwnerId,
        class: u8,
        pos: u32,
        bid: BlockId,
    ) -> bool {
        &&& self.workload.owners.dom_spec().contains((client, owner))
        &&& !self.workload.owners.map_view()[(client, owner)].moving
        &&& (class as int) < self.workload.owners.map_view()[(client, owner)].tables@.len()
        &&& (bid as int) < self.store.blocks@.len()
        &&& self.store.blocks@[bid as int].is_some()
        &&& match super::table_lookup_spec(
            self.workload.owners.map_view()[(client, owner)].tables@[class as int]@,
            pos,
        ) {
            Some(Held::Shared(b)) => b == bid,
            Some(Held::Private(b)) => b == bid && self.store.blocks@[bid as int].unwrap().committed,
            None => false,
        }
    }

    /// The committed blocks of owner `owner` of `client` that an `Import` or streaming `Follow`
    /// may read while the owner runs, each by its class and position, with the memory its group
    /// addresses: the owner is neither lent nor importing (`Owner::moving`). A committed block
    /// keeps its bytes whatever the owner computes next: a shared block, and a private one a
    /// commit left with the owner as a duplicate of a cached key (`Block::committed`). The private
    /// blocks its steps still write are not read. The import holds what its copies read until they
    /// end, as it holds a lent block (R9).
    fn committed_blocks(&self, client: ClientId, owner: OwnerId) -> (res: Option<(u8, Vec<LentBlock>)>)
        requires
            self.inv(),
        ensures
            match res {
                Some((_, blks)) => forall|i: int| 0 <= i < blks@.len() ==> {
                    let entry = #[trigger] blks@[i];
                    &&& (entry.2 as int) < self.store.blocks@.len()
                    &&& self.store.blocks@[entry.2 as int].is_some()
                    &&& entry.3 == true
                    &&& self.block_is_committed_spec(client, owner, entry.0, entry.1, entry.2)
                },
                None => true,
            },
    {
        let oidx = match self.workload.owners_find(client, owner) {
            Some(idx) => idx,
            None => return None,
        };
        proof {
            self.workload.owners.lemma_map_view_at(oidx as int);
        }
        if self.workload.owners.val_at(oidx).moving
            || self.handoffs.lends_find(client, owner).is_some()
        {
            return None;
        }
        let group_id = self.workload.owners.val_at(oidx).group;
        let gidx = match self.workload.groups_find(client, group_id) {
            Some(idx) => idx,
            None => return None,
        };
        let memory = self.workload.groups.val_at(gidx).memory;
        let mut blocks: Vec<LentBlock> = Vec::new();
        let tables = &self.workload.owners.val_at(oidx).tables;
        let mut c: usize = 0;
        while c < tables.len() && c < 256
            invariant
                self.inv(),
                oidx < self.workload.owners.keys_spec().len(),
                self.workload.owners.keys_spec()[oidx as int] == (client, owner),
                self.workload.owners.dom_spec().contains((client, owner)),
                self.workload.owners.map_view()[(client, owner)] == self.workload.owners.vals_spec()[oidx as int],
                !self.workload.owners.map_view()[(client, owner)].moving,
                tables@ == self.workload.owners.vals_spec()[oidx as int].tables@,
                0 <= c <= tables@.len(),
                c <= 256,
                forall|i: int| 0 <= i < blocks@.len() ==> {
                    let entry = #[trigger] blocks@[i];
                    &&& (entry.2 as int) < self.store.blocks@.len()
                    &&& self.store.blocks@[entry.2 as int].is_some()
                    &&& entry.3 == true
                    &&& self.block_is_committed_spec(client, owner, entry.0, entry.1, entry.2)
                },
            decreases tables@.len() - c,
        {
            let table = &tables[c];
            let mut k: usize = 0;
            while k < table.len()
                invariant
                    self.inv(),
                    oidx < self.workload.owners.keys_spec().len(),
                    self.workload.owners.keys_spec()[oidx as int] == (client, owner),
                    self.workload.owners.dom_spec().contains((client, owner)),
                    self.workload.owners.map_view()[(client, owner)] == self.workload.owners.vals_spec()[oidx as int],
                    !self.workload.owners.map_view()[(client, owner)].moving,
                    tables@ == self.workload.owners.vals_spec()[oidx as int].tables@,
                    c < tables@.len(),
                    c < 256,
                    table@ == tables@[c as int]@,
                    0 <= k <= table@.len(),
                    forall|i: int| 0 <= i < blocks@.len() ==> {
                        let entry = #[trigger] blocks@[i];
                        &&& (entry.2 as int) < self.store.blocks@.len()
                        &&& self.store.blocks@[entry.2 as int].is_some()
                        &&& entry.3 == true
                        &&& self.block_is_committed_spec(client, owner, entry.0, entry.1, entry.2)
                    },
                decreases table@.len() - k,
            {
                let (position, ref held) = table[k];
                let bid = held.block_id();
                proof {
                    self.workload.owners.lemma_wf_lens();
                    lemma_seq_sum_at(table@, k as int, f_held_refs(bid));
                    lemma_seq_sum_at(tables@, c as int, f_owner_table_refs(bid));
                    lemma_seq_sum_at(self.workload.owners.vals_spec(), oidx as int, f_owner_refs(bid));
                    self.lemma_held_is_live(bid);
                    assert(super::table_sorted(table@));
                    assert(table@[k as int].0 == position);
                    assert(super::table_has_pos(table@, position));
                    let j = choose|j: int| 0 <= j < table@.len() && (#[trigger] table@[j]).0 == position;
                    if j < k as int {
                        assert(table@[j].0 < table@[k as int].0);
                    } else if j > k as int {
                        assert(table@[k as int].0 < table@[j].0);
                    }
                    assert(j == k as int);
                    assert(super::table_lookup_spec(table@, position) == Some(table@[k as int].1));
                }
                if self.shareable(*held) {
                    blocks.push((c as u8, position, bid, true));
                }
                k = k + 1;
            }
            c = c + 1;
        }
        Some((memory, blocks))
    }

    /// Whether group `own` of `client` reads in place the blocks of group `group` of session
    /// `session`: both address the same device memory, every class of `client` lies in the same
    /// region in both groups, and each class has the same representation (tensors and encoding)
    /// in both sessions.
    pub(super) fn group_reads_in_place(
        &self,
        client: ClientId,
        own: GroupId,
        session: u32,
        group: GroupId,
    ) -> bool
        requires
            self.inv(),
    {
        let ours = match self.workload.groups_find(client, own) {
            Some(g) => g,
            None => return false,
        };
        let lender = match self.workload.groups_find(session, group) {
            Some(g) => g,
            None => return false,
        };
        if self.workload.groups.val_at(ours).memory != self.workload.groups.val_at(lender).memory {
            return false;
        }
        let count: usize = match self.topology.classes_find(client) {
            Some(c) => self.topology.classes.val_at(c).0.len(),
            None => return false,
        };
        let theirs: usize = match self.topology.classes_find(session) {
            Some(c) => self.topology.classes.val_at(c).0.len(),
            None => return false,
        };
        if count != theirs || count > 256 {
            return false;
        }
        // Every class in the same region, of the same representation.
        let mut c: usize = 0;
        while c < count
            invariant
                self.inv(),
                0 <= c <= count,
                count <= 256,
            decreases count - c,
        {
            let class = c as u8;
            let r1 = match self.workload.immutable_region(client, own, class) {
                Some(r) => Ok(r),
                None => self.workload.region(client, own, class),
            };
            let r2 = match self.workload.immutable_region(session, group, class) {
                Some(r) => Ok(r),
                None => self.workload.region(session, group, class),
            };
            let regions = match (r1, r2) {
                (Ok(a), Ok(b)) => a == b,
                (Err(_), Err(_)) => true,
                _ => false,
            };
            let wanted = self.topology.representation(client, class);
            let held = self.topology.representation(session, class);
            if !(regions && bytes32_eq(&wanted.0, &held.0) && bytes32_eq(&wanted.1, &held.1)) {
                return false;
            }
            c = c + 1;
        }
        true
    }

    /// The groups of `client` that read group `group` of session `session` in place
    /// ([`Self::group_reads_in_place`]): each addresses the same device memory, maps every class
    /// to the same region (using `immutable_region` when opened in dual-arena mode), and shares
    /// every class's representation.
    fn in_place_groups(&self, client: ClientId, session: u32, group: GroupId) -> (res: Vec<GroupId>)
        requires
            self.inv(),
    {
        let mut groups: Vec<GroupId> = Vec::new();
        let mut gi: usize = 0;
        while gi < self.workload.groups.len()
            invariant
                self.inv(),
                0 <= gi <= self.workload.groups.keys_spec().len(),
            decreases self.workload.groups.keys_spec().len() - gi,
        {
            let (asking, own) = *self.workload.groups.key_at(gi);
            if asking == client && self.group_reads_in_place(client, own, session, group) {
                groups.push(own);
            }
            gi = gi + 1;
        }
        groups
    }

    /// Whether any group in `in_place` (groups of `client` satisfying
    /// [`Self::group_reads_in_place`] with the lender's group) can adopt committed block `held` of
    /// `class` in place via [`Self::take_lent`], requiring zero bytes copied before handover.
    ///
    /// Evaluating readability per block yields the minimal-copy partition in dual-arena mode
    /// (`[kv_rw, kv_ro]`): blocks already published in shared `kv_ro` pass `usable_block` and are
    /// skipped (adopted zero-copy by `Request::Take`), whereas committed blocks still residing in
    /// the predecessor's epoch-private `kv_rw` fail `block_in_foreign_dual_mutable` (and foreign
    /// session-scoped imported dedup blocks fail `usable_block`), so [`Self::owners_of`] lists
    /// them for pre-switch copy.
    fn block_readable_in_place(
        &self,
        client: ClientId,
        in_place: &[GroupId],
        class: u8,
        held: &Held,
        deferred_commits: &DenseMap<BlockId, ()>,
    ) -> (res: bool)
        requires
            self.inv(),
            deferred_commits.wf(),
            forall|gi: int, di: int|
                0 <= gi < self.workload.groups.vals_spec().len()
                    && 0 <= di < (#[trigger] self.workload.groups.vals_spec()[gi]).deferred@.len()
                ==> match (#[trigger] self.workload.groups.vals_spec()[gi].deferred@[di]).1 {
                    Deferred::Commit { block, .. }
                    | Deferred::Seal { block, .. } => deferred_commits.dom_spec().contains(block),
                    _ => true,
                },
        ensures
            res ==> match *held {
                Held::Shared(bid) => (
                    (bid as int) < self.store.blocks@.len()
                    && self.store.blocks@[bid as int].is_some()
                    && super::block_seen_map(self.store.cache.map_view(), self.topology.sessions.map_view(), bid, client)
                ),
                Held::Private(bid) => forall|gi: int, di: int|
                    0 <= gi < self.workload.groups.vals_spec().len()
                        && 0 <= di < (#[trigger] self.workload.groups.vals_spec()[gi]).deferred@.len()
                    ==> match (#[trigger] self.workload.groups.vals_spec()[gi].deferred@[di]).1 {
                        Deferred::Commit { block, .. }
                        | Deferred::Seal { block, .. } => block != bid,
                        _ => true,
                    },
            },
    {
        let mut i: usize = 0;
        while i < in_place.len()
            invariant
                self.inv(),
                deferred_commits.wf(),
                forall|gi: int, di: int|
                    0 <= gi < self.workload.groups.vals_spec().len()
                        && 0 <= di < (#[trigger] self.workload.groups.vals_spec()[gi]).deferred@.len()
                    ==> match (#[trigger] self.workload.groups.vals_spec()[gi].deferred@[di]).1 {
                        Deferred::Commit { block, .. }
                        | Deferred::Seal { block, .. } => deferred_commits.dom_spec().contains(block),
                        _ => true,
                    },
                0 <= i <= in_place@.len(),
            decreases in_place@.len() - i,
        {
            let own = in_place[i];
            let ok = match *held {
                Held::Shared(bid) => self.usable_block(client, own, class, bid),
                Held::Private(bid) => {
                    self.private_usable(client, own, class, bid)
                        && (deferred_commits.is_empty() || deferred_commits.find(&bid).is_none())
                }
            };
            if ok {
                return true;
            }
            i = i + 1;
        }
        false
    }

    /// See [`crate::storage::Request::Owners`]: the owners of the other sessions whose groups
    /// address a device memory that shares a device with a memory one of `client`'s groups
    /// addresses ([`devices_meet`]), neither lent nor importing, each run of consecutive positions
    /// of a class it holds committed blocks at (`Held::Shared`, or `Held::Private` with
    /// `Block::committed`) that no group of `client` can adopt in place
    /// ([`Self::block_readable_in_place`]).
    pub(crate) fn owners_of(&self, client: ClientId) -> (res: Completion)
        requires
            self.inv(),
    {
        // The memories the asking session's groups address, a bit each.
        let mut memories: u64 = 0;
        let mut gi: usize = 0;
        while gi < self.workload.groups.len()
            invariant
                self.inv(),
                0 <= gi <= self.workload.groups.keys_spec().len(),
            decreases self.workload.groups.keys_spec().len() - gi,
        {
            if self.workload.groups.key_at(gi).0 == client {
                let memory = self.workload.groups.val_at(gi).memory;
                if memory < 64 {
                    memories = memories | (1u64 << memory);
                }
            }
            gi = gi + 1;
        }

        // The device memories that share a device with one of those, a bit each: a target of
        // another parallel configuration on the same GPUs names its memory by another list of
        // the same devices. A host part shares no device.
        let mut reached: u64 = 0;
        let mut j: usize = 0;
        while j < self.topology.memories.len() && j < 64
            invariant
                0 <= j <= self.topology.memories@.len(),
            decreases self.topology.memories@.len() - j,
        {
            if self.topology.memories[j].1.is_none() {
                let mut i: usize = 0;
                while i < self.topology.memories.len() && i < 64
                    invariant
                        0 <= i <= self.topology.memories@.len(),
                        j < self.topology.memories@.len(),
                        j < 64,
                    decreases self.topology.memories@.len() - i,
                {
                    let asked = (memories >> (i as u64)) & 1u64 == 1u64;
                    if asked && self.topology.memories[i].1.is_none()
                        && devices_meet(self.topology.memories[i].0.as_str(), self.topology.memories[j].0.as_str())
                    {
                        reached = reached | (1u64 << (j as u64));
                        break;
                    }
                    i = i + 1;
                }
            }
            j = j + 1;
        }

        let deferred_commits = self.collect_deferred_commit_blocks();
        let mut runs: Vec<(u32, OwnerId, u8, u32, u32)> = Vec::new();
        let mut oi: usize = 0;
        while oi < self.workload.owners.len()
            invariant
                self.inv(),
                deferred_commits.wf(),
                forall|gi: int, di: int|
                    0 <= gi < self.workload.groups.vals_spec().len()
                        && 0 <= di < (#[trigger] self.workload.groups.vals_spec()[gi]).deferred@.len()
                    ==> match (#[trigger] self.workload.groups.vals_spec()[gi].deferred@[di]).1 {
                        Deferred::Commit { block, .. }
                        | Deferred::Seal { block, .. } => deferred_commits.dom_spec().contains(block),
                        _ => true,
                    },
                0 <= oi <= self.workload.owners.keys_spec().len(),
            decreases self.workload.owners.keys_spec().len() - oi,
        {
            let (session, owner) = *self.workload.owners.key_at(oi);
            let found = self.workload.owners.val_at(oi);
            let addressed = match self.workload.groups_find(session, found.group) {
                Some(g) => {
                    let memory = self.workload.groups.val_at(g).memory;
                    memory < 64 && (reached & (1u64 << memory)) != 0
                }
                None => false,
            };
            if session != client
                && addressed
                && !found.moving
                && self.handoffs.lends_find(session, owner).is_none()
            {
                let in_place = self.in_place_groups(client, session, found.group);
                let tables = &found.tables;
                let mut c: usize = 0;
                while c < tables.len() && c < 256
                    invariant
                        self.inv(),
                        deferred_commits.wf(),
                        forall|gi: int, di: int|
                            0 <= gi < self.workload.groups.vals_spec().len()
                                && 0 <= di < (#[trigger] self.workload.groups.vals_spec()[gi]).deferred@.len()
                            ==> match (#[trigger] self.workload.groups.vals_spec()[gi].deferred@[di]).1 {
                                Deferred::Commit { block, .. }
                                | Deferred::Seal { block, .. } => deferred_commits.dom_spec().contains(block),
                                _ => true,
                            },
                        0 <= c <= tables@.len(),
                    decreases tables@.len() - c,
                {
                    // Runs of consecutive positions whose committed blocks no group of `client`
                    // reads in place: cross-layout blocks, and same-layout dual-arena blocks still
                    // sitting in a foreign epoch-private mutable arena (`kv_rw`).
                    let table = &tables[c];
                    // A run is stated in the asking session's blocks: those whose positions the
                    // run's committed blocks hold in full ([`asked_run`]).
                    let held_positions = self.block_positions(session, c as u8);
                    let own_positions = self.block_positions(client, c as u8);
                    let mut run: Option<(u32, u32)> = None;
                    let mut k: usize = 0;
                    while k < table.len()
                        invariant
                            self.inv(),
                            deferred_commits.wf(),
                            forall|gi: int, di: int|
                                0 <= gi < self.workload.groups.vals_spec().len()
                                    && 0 <= di < (#[trigger] self.workload.groups.vals_spec()[gi]).deferred@.len()
                                ==> match (#[trigger] self.workload.groups.vals_spec()[gi].deferred@[di]).1 {
                                    Deferred::Commit { block, .. }
                                    | Deferred::Seal { block, .. } => deferred_commits.dom_spec().contains(block),
                                    _ => true,
                                },
                            0 <= k <= table@.len(),
                            c < 256,
                        decreases table@.len() - k,
                    {
                        let (position, ref held) = table[k];
                        let committed = !held.is_private() || self.store.committed(held.block_id());
                        let needs_copy = committed
                            && !self.block_readable_in_place(
                                client,
                                in_place.as_slice(),
                                c as u8,
                                held,
                                &deferred_commits,
                            );
                        run = match run {
                            Some((at, count))
                                if needs_copy && at as u64 + count as u64 == position as u64 =>
                            {
                                Some((at, sat_add_u32(count, 1)))
                            }
                            Some((at, count)) => {
                                if let Some((first, blocks)) =
                                    asked_run((at, count), held_positions, own_positions)
                                {
                                    runs.push((session, owner, c as u8, first, blocks));
                                }
                                if needs_copy { Some((position, 1)) } else { None }
                            }
                            None => if needs_copy { Some((position, 1)) } else { None },
                        };
                        k = k + 1;
                    }
                    if let Some((at, count)) = run {
                        if let Some((first, blocks)) =
                            asked_run((at, count), held_positions, own_positions)
                        {
                            runs.push((session, owner, c as u8, first, blocks));
                        }
                    }
                    c = c + 1;
                }
            }
            oi = oi + 1;
        }
        Completion::Owners { runs }
    }

    /// Holds the blocks the lent owner `owner` of `client` holds for `peer`, another host's
    /// Storage Server that imports them, until it returns the lend ([`Self::release_borrows`])
    /// or, once its connection closed ([`Self::borrower_gone`]), until the revocation of what
    /// may still read them is answered ([`Self::revoked`]); a held block is a holder like any
    /// other (R2). Covers both standing lends and host-resident lends transferred to a local
    /// importing session ([`Self::transfer_lend`]). Returns the blocks and the memory their
    /// group addresses; `None` when no such lend or transfer stands, or for a peer numbered at
    /// or above [`REVOKING`].
    pub(crate) fn borrow(&mut self, peer: u64, client: ClientId, owner: OwnerId) -> (res: Option<LentBlocks>)
        requires
            old(self).inv(),
        ensures
            final(self).inv(),
            super::keeps_held(*old(self), *final(self)),
            super::keeps_outputs(*old(self), *final(self)),
            final(self).now_spec() == old(self).now_spec(),
            final(self).num_regions_spec() == old(self).num_regions_spec(),
    {
        // A holder with the transfer bit is a session of this pool, never a connection.
        if peer >= REVOKING || peer & TRANSFERRED != 0 {
            return None;
        }
        self.hold_lend(peer, client, owner)
    }

    /// Holds the blocks of the lend of `client`'s `owner` under the borrow of `holder`: another
    /// host's server ([`Self::borrow`]) or, with [`TRANSFERRED`], the session a transfer gives the
    /// lend to ([`Self::transfer_lend`]).
    fn hold_lend(&mut self, peer: u64, client: ClientId, owner: OwnerId) -> (res: Option<LentBlocks>)
        requires
            old(self).inv(),
        ensures
            final(self).inv(),
            super::keeps_held(*old(self), *final(self)),
            super::keeps_outputs(*old(self), *final(self)),
            final(self).now_spec() == old(self).now_spec(),
            final(self).num_regions_spec() == old(self).num_regions_spec(),
            res.is_some() ==> final(self).handoffs.borrows.dom_spec().contains((peer, client, owner)),
    {
        if peer >= REVOKING {
            return None;
        }
        // Peer borrows (`peer & TRANSFERRED == 0`) read both standing lends and host-resident
        // lends transferred to a local importing session, whereas `transfer_lend` itself
        // (`peer & TRANSFERRED != 0`) only transfers a standing lend.
        let (mem_name, blocks) = match self.lent_blocks(client, owner) {
            Some((memory, blocks)) => {
                let mem_name = if (memory as usize) < self.topology.memories.len() {
                    self.topology.memories[memory as usize].0.as_str().to_owned()
                } else {
                    String::new()
                };
                (mem_name, blocks)
            }
            None if peer & TRANSFERRED == 0 => match self.transferred_borrow_blocks(client, owner) {
                Some(pair) => pair,
                None => return None,
            },
            None => return None,
        };
        let mut held: Vec<BlockId> = Vec::with_capacity(blocks.len());
        proof {
            assert forall|b: BlockId|
                #[trigger] held_at(old(self)._ghost_priv@, b) <= held_at(old(self)._ghost_held@, b)
            by {
                assert(block_roles_ok_fields(
                    old(self).store.cache.vals_spec(),
                    old(self).workload.owners.vals_spec(),
                    old(self).workload.groups.vals_spec(),
                    old(self).store.holds.vals_spec(),
                    old(self).workload.copies.vals_spec(),
                    old(self).handoffs.imported_sources.vals_spec(),
                    old(self)._ghost_held@,
                    old(self)._ghost_priv@,
                    old(self)._ghost_commit@,
                    b,
                ));
            };
            assert forall|b: BlockId|
                #[trigger] held_at(old(self)._ghost_commit@, b) <= held_at(old(self)._ghost_held@, b)
            by {
                assert(block_roles_ok_fields(
                    old(self).store.cache.vals_spec(),
                    old(self).workload.owners.vals_spec(),
                    old(self).workload.groups.vals_spec(),
                    old(self).store.holds.vals_spec(),
                    old(self).workload.copies.vals_spec(),
                    old(self).handoffs.imported_sources.vals_spec(),
                    old(self)._ghost_held@,
                    old(self)._ghost_priv@,
                    old(self)._ghost_commit@,
                    b,
                ));
            };
        }
        let mut i: usize = 0;
        while i < blocks.len()
            invariant
                self.inv(),
                super::keeps_outputs(*old(self), *self),
                self.workload.now == old(self).workload.now,
                self.topology.regions@.len() == old(self).topology.regions@.len(),
                self.handoffs.lends == old(self).handoffs.lends,
                self._ghost_priv@ == old(self)._ghost_priv@,
                self._ghost_commit@ == old(self)._ghost_commit@,
                forall|b: BlockId| #[trigger] held_at(old(self)._ghost_priv@, b) <= held_at(old(self)._ghost_held@, b)
                    && held_at(old(self)._ghost_commit@, b) <= held_at(old(self)._ghost_held@, b),
                self.store.blocks@.len() == old(self).store.blocks@.len(),
                forall|b: int| 0 <= b < self.store.blocks@.len() ==>
                    self.store.blocks@[b].is_some() == old(self).store.blocks@[b].is_some(),
                forall|j: int| 0 <= j < blocks@.len() ==>
                    (#[trigger] blocks@[j].2 as int) < old(self).store.blocks@.len()
                    && old(self).store.blocks@[blocks@[j].2 as int].is_some(),
                0 <= i <= blocks@.len(),
                forall|b: BlockId| #[trigger] held_at(self._ghost_held@, b)
                    == held_at(old(self)._ghost_held@, b) + bid_seq_count(held@, b),
            decreases blocks@.len() - i,
        {
            let ghost pre_held = held@;
            let block_id = blocks[i].2;
            proof {
                assert((blocks@[i as int].2 as int) < old(self).store.blocks@.len()
                    && old(self).store.blocks@[blocks@[i as int].2 as int].is_some());
                assert((block_id as int) < self.store.blocks@.len()
                    && self.store.blocks@[block_id as int].is_some());
            }
            self.retain_block(block_id);
            held.push(block_id);
            proof {
                assert forall|b: BlockId| #[trigger] held_at(self._ghost_held@, b)
                    == held_at(old(self)._ghost_held@, b) + bid_seq_count(held@, b)
                by {
                    lemma_seq_sum_push(pre_held, block_id, f_bid_count(b));
                };
            }
            i = i + 1;
        }
        proof {
            assert forall|b: BlockId| #[trigger] held_at(self._ghost_priv@, b) + bid_seq_count(held@, b)
                <= held_at(self._ghost_held@, b)
            by {
                assert(super::block_roles_ok_fields(
                    old(self).store.cache.vals_spec(),
                    old(self).workload.owners.vals_spec(),
                    old(self).workload.groups.vals_spec(),
                    old(self).store.holds.vals_spec(),
                    old(self).workload.copies.vals_spec(),
                    old(self).handoffs.imported_sources.vals_spec(),
                    old(self)._ghost_held@,
                    old(self)._ghost_priv@,
                    old(self)._ghost_commit@,
                    b,
                ));
            };
            assert forall|b: BlockId| #[trigger] held_at(self._ghost_commit@, b) + bid_seq_count(held@, b)
                <= held_at(self._ghost_held@, b)
            by {
                assert(super::block_roles_ok_fields(
                    old(self).store.cache.vals_spec(),
                    old(self).workload.owners.vals_spec(),
                    old(self).workload.groups.vals_spec(),
                    old(self).store.holds.vals_spec(),
                    old(self).workload.copies.vals_spec(),
                    old(self).handoffs.imported_sources.vals_spec(),
                    old(self)._ghost_held@,
                    old(self)._ghost_priv@,
                    old(self)._ghost_commit@,
                    b,
                ));
            };
        }
        // If this `(peer, client, owner)` already stood, release its prior refs cleanly.
        if let Some(prev) = self.borrows_insert((peer, client, owner), held) {
            let ghost after_ins = self._ghost_held@;
            // The entry's counts, by name: the release below compares each block's committed
            // references with what the entry held.
            let ghost entry_held = old(self)._ghost_held@;
            let ghost entry_commit = old(self)._ghost_commit@;
            let mut p: usize = 0;
            while p < prev.len()
                invariant
                    self.inv(),
                    super::keeps_outputs(*old(self), *self),
                    self.workload.now == old(self).workload.now,
                    self.topology.regions@.len() == old(self).topology.regions@.len(),
                    self.handoffs.lends == old(self).handoffs.lends,
                    self._ghost_priv@ == old(self)._ghost_priv@,
                    self._ghost_commit@ == old(self)._ghost_commit@,
                    self.handoffs.borrows.dom_spec().contains((peer, client, owner)),
                    entry_held == old(self)._ghost_held@,
                    entry_commit == old(self)._ghost_commit@,
                    forall|b: BlockId| #[trigger] held_at(old(self)._ghost_priv@, b) <= held_at(old(self)._ghost_held@, b)
                        && held_at(old(self)._ghost_commit@, b) <= held_at(old(self)._ghost_held@, b),
                    forall|b: BlockId| #[trigger] held_at(entry_commit, b) <= held_at(entry_held, b),
                    0 <= p <= prev@.len(),
                    forall|b: BlockId| #[trigger] held_at(after_ins, b)
                        == held_at(old(self)._ghost_held@, b) + bid_seq_count(prev@, b),
                    forall|b: BlockId| #[trigger] held_at(self._ghost_held@, b)
                        + bid_seq_count(prev@.subrange(0, p as int), b)
                        == held_at(after_ins, b),
                decreases prev@.len() - p,
            {
                proof {
                    assert(prev@ =~= prev@.subrange(0, p as int) + prev@.subrange(p as int, prev@.len() as int));
                    lemma_seq_sum_concat(
                        prev@.subrange(0, p as int),
                        prev@.subrange(p as int, prev@.len() as int),
                        f_bid_count(prev@[p as int]),
                    );
                    lemma_bid_seq_count_suffix_step(prev@, p as int);
                    lemma_released_above_commit(
                        self._ghost_held@,
                        after_ins,
                        entry_held,
                        entry_commit,
                        prev@,
                        p as int,
                    );
                }
                self.reclaim(prev[p]);
                proof {
                    assert(prev@.subrange(0, p + 1).drop_last() =~= prev@.subrange(0, p as int));
                    assert(prev@.subrange(0, p + 1).last() == prev@[p as int]);
                    assert forall|b: BlockId| #[trigger] held_at(self._ghost_held@, b)
                        + bid_seq_count(prev@.subrange(0, p + 1), b)
                        == held_at(after_ins, b)
                    by {
                        lemma_seq_sum_push(prev@.subrange(0, p as int), prev@[p as int], f_bid_count(b));
                    };
                }
                p = p + 1;
            }
            proof {
                assert(prev@.subrange(0, prev@.len() as int) =~= prev@);
            }
            self.sweep();
            self.return_due();
        }
        let mut stated: Vec<(u8, u32, Vec<NamedPage>)> = Vec::with_capacity(blocks.len());
        let mut j: usize = 0;
        while j < blocks.len()
            invariant
                self.inv(),
                held_eq(self._ghost_held@, old(self)._ghost_held@),
                held_eq(self._ghost_priv@, old(self)._ghost_priv@),
                self._ghost_commit@ == old(self)._ghost_commit@,
                super::keeps_outputs(*old(self), *self),
                self.workload.now == old(self).workload.now,
                self.topology.regions@.len() == old(self).topology.regions@.len(),
                self.handoffs.borrows.dom_spec().contains((peer, client, owner)),
                0 <= j <= blocks@.len(),
            decreases blocks@.len() - j,
        {
            let (class, position, block_id, _) = blocks[j];
            stated.push((class, position, self.named_pages(block_id)));
            j = j + 1;
        }
        Some((mem_name, stated))
    }

    /// `peer` returned its borrow of the lend of `client`'s `owner` on the connection that holds
    /// it: its import ended, and its host read the lent blocks for the last time. What nothing
    /// else holds is reclaimed. Returns whether such a borrow stood; a borrow whose connection
    /// closed is not returned so, but revoked ([`Self::borrower_gone`]).
    pub(crate) fn release_borrows(
        &mut self,
        peer: u64,
        (client, owner): (ClientId, OwnerId),
    ) -> (changed: bool)
        requires
            old(self).inv(),
        ensures
            final(self).inv(),
            super::keeps_held(*old(self), *final(self)),
            super::keeps_outputs(*old(self), *final(self)),
            final(self).now_spec() == old(self).now_spec(),
            final(self).num_regions_spec() == old(self).num_regions_spec(),
            peer < REVOKING && peer & TRANSFERRED == 0 ==> super::borrow_released_frame(
                *old(self),
                *final(self),
                (peer, client, owner),
            ),
            peer >= REVOKING || peer & TRANSFERRED != 0
                ==> super::borrows_unchanged_frame(*old(self), *final(self)),
    {
        // A holder with the transfer bit is a session of this pool, whose borrow ends with its
        // transfer alone ([`Self::end_transfer`]).
        if peer >= REVOKING || peer & TRANSFERRED != 0 {
            return false;
        }
        let _ = self.peer_follows_remove((peer, client, owner));
        proof {
            lemma_not_transfer_key(self.handoffs.transfers@, (peer, client, owner));
        }
        self.release_borrow((peer, client, owner))
    }

    /// The owners of session `client` whose lends stand.
    pub fn lent_owners(&self, client: ClientId) -> (res: Vec<OwnerId>)
        requires
            self.inv(),
    {
        let mut owners: Vec<OwnerId> = Vec::new();
        let mut i: usize = 0;
        while i < self.handoffs.lends.len()
            invariant
                self.inv(),
                0 <= i <= self.handoffs.lends.keys_spec().len(),
            decreases self.handoffs.lends.keys_spec().len() - i,
        {
            let key = *self.handoffs.lends.key_at(i);
            if key.0 == client {
                owners.push(key.1);
            }
            i = i + 1;
        }
        owners
    }

    /// Whether the lend of `client`'s `owner` stands: an import may read the owner's blocks.
    pub open(crate) spec fn lend_stands(&self, client: ClientId, owner: OwnerId) -> bool {
        self.handoffs.lends.dom_spec().contains((client, owner))
    }

    /// Whether `client`'s owner `owner` stands: its session holds the blocks its tables name.
    pub open(crate) spec fn owner_stands(&self, client: ClientId, owner: OwnerId) -> bool {
        self.workload.owners.dom_spec().contains((client, owner))
    }

    /// Whether the lend of `client`'s `owner` stands transferred to the session `to`: the newest
    /// transfer record names the lender and `to`, and the borrow of `to` that the record names
    /// holds the lend's blocks.
    pub open(crate) spec fn transfer_stands(&self, client: ClientId, owner: OwnerId, to: ClientId) -> bool {
        &&& self.handoffs.borrows.dom_spec().contains((TRANSFERRED | (to as u64), client, owner))
        &&& self.handoffs.transfers@.len() > 0
        &&& self.handoffs.transfers@.last().0 == (client, owner)
        &&& self.handoffs.transfers@.last().1.to == to
    }

    /// Transfers the lend of the owner `owner` of `client` to the session `to` that imports it.
    ///
    /// The lend lies in host memory as a whole (its owner was swapped out, `Request::SwapOut`),
    /// so what the import reads no longer depends on the lender's device memory or session. From
    /// now on the importing session holds the lend's blocks, under the borrow
    /// `(TRANSFERRED | to, client, owner)` beside a [`Transfer`] record of their positions, and the
    /// lend ends for its lender as a return by its importer ends it ([`Self::give_back`]): the
    /// lent owner is released and the queue pair that lent it is told so
    /// ([`Completion::Returned`]). The lender's session may then close and its epoch retire, which
    /// gives the device memory the import waits for. The blocks are still released when this
    /// import of the lend completes: the importer keeps naming the lend by its lender, and an
    /// import of it reads the transferred blocks ([`Self::import`]), and its return
    /// ([`Self::return_lend`]) or the end of the importing session ([`Self::take_transfers_to`])
    /// releases them.
    ///
    /// Returns whether the lend was transferred. Nothing changes unless the lend stands, nothing
    /// reads it yet (no import, follow, borrow or swap copy, [`Self::lend_read`]), every block it
    /// names lies in a host region, no transfer of a lend by the same name stands, and `to` is
    /// another open session.
    ///
    /// A transfer leaves its record and its borrow together: the record names the lender and
    /// the importing session, and the borrow it names holds the blocks (the postcondition);
    /// [`Self::end_transfer`] removes the record and releases that borrow together, and no other
    /// handler releases a borrow of a session ([`TRANSFERRED`]), whose holder no connection is.
    /// The lender no longer holds the blocks: its lent owner no longer stands (the postcondition),
    /// for holding the blocks leaves the lend standing and ending the lend releases its owner.
    pub(crate) fn transfer_lend(&mut self, client: ClientId, owner: OwnerId, to: ClientId) -> (moved: bool)
        requires
            old(self).inv(),
        ensures
            final(self).inv(),
            super::keeps_held(*old(self), *final(self)),
            super::keeps_outputs(*old(self), *final(self)),
            final(self).now_spec() == old(self).now_spec(),
            final(self).num_regions_spec() == old(self).num_regions_spec(),
            moved ==> final(self).transfer_stands(client, owner, to),
            moved ==> !final(self).owner_stands(client, owner),
    {
        if to == client || !self.topology.sessions.contains_key(&to) {
            return false;
        }
        if self.handoffs.lends_find(client, owner).is_none()
            || self.transfer_index((client, owner)).is_some()
            || self.lend_read(client, owner)
        {
            return false;
        }
        let (memory, blocks) = match self.lent_blocks(client, owner) {
            Some(pair) => pair,
            None => return false,
        };
        // What an import of the lend reads of the lender, stated now, while its session stands.
        let lender = match self.lender_facts(client, memory) {
            Some(facts) => facts,
            None => return false,
        };
        let mut positions: Vec<(u8, u32, bool)> = Vec::with_capacity(blocks.len());
        let mut i: usize = 0;
        while i < blocks.len()
            invariant
                self.inv(),
                0 <= i <= blocks@.len(),
            decreases blocks@.len() - i,
        {
            let (class, at, block_id, shareable) = blocks[i];
            if !self.lies_on_host(block_id) {
                return false;
            }
            positions.push((class, at, shareable));
            i = i + 1;
        }
        // The borrow holds the blocks in the order `lent_blocks` states them, the order of
        // `positions`: the pool is unchanged between the two readings. The lend ends once the
        // borrow holds its blocks, so that none of them is released between the two.
        let holder = TRANSFERRED | (to as u64);
        if self.hold_lend(holder, client, owner).is_none() {
            return false;
        }
        let given_back = self.give_back(client, owner);
        // The record names the borrow that holds the lend's blocks, which the lend's end kept, a
        // lender no record names and an open importing session ([`transfers_wf`]); the last two
        // are read again now that the lend ended.
        if given_back
            && self.topology.sessions.contains_key(&to)
            && self.transfer_index((client, owner)).is_none()
        {
            self.transfers_insert((client, owner), Transfer { to, positions, lender });
            return true;
        }
        // No record can name the borrow of a lender no record names: it is released, and the
        // lend's blocks with it, as the lend's end released the lender's hold on them.
        if self.transfer_index((client, owner)).is_none() {
            proof {
                lemma_other_lender_key(self.handoffs.transfers@, (client, owner), to);
            }
            let _ = self.release_borrow((holder, client, owner));
        }
        false
    }

    /// The facts of session `client` an import of its lend reads ([`TransferredLender`]): its
    /// epoch, the name of memory `memory`, which the lent owner's group addresses, and each of its
    /// classes' block positions and representation. `None` when the session is not open or the
    /// memory not numbered.
    fn lender_facts(&self, client: ClientId, memory: u8) -> (res: Option<TransferredLender>)
        requires
            self.inv(),
        ensures
            match res {
                Some(facts) => forall|c: int| 0 <= c < facts.classes@.len() ==> (#[trigger] facts.classes@[c]).0 >= 1,
                None => true,
            },
    {
        let epoch = match self.epoch(client) {
            Some(epoch) => epoch,
            None => return None,
        };
        if (memory as usize) >= self.topology.memories.len() {
            return None;
        }
        let name = self.topology.memories[memory as usize].0.as_str().to_owned();
        let count = match self.topology.classes_find(client) {
            Some(idx) => self.topology.classes.val_at(idx).0.len(),
            None => 0,
        };
        let mut classes: Vec<(u32, super::types::Encoding)> = Vec::with_capacity(count);
        let mut c: usize = 0;
        while c < count && c < 256
            invariant
                self.inv(),
                0 <= c,
                classes@.len() == c,
                forall|j: int| 0 <= j < classes@.len() ==> (#[trigger] classes@[j]).0 >= 1,
            decreases count - c,
        {
            let positions = self.block_positions(client, c as u8);
            let representation = self.topology.representation(client, c as u8);
            classes.push((positions, representation));
            c = c + 1;
        }
        Some(TransferredLender { epoch, memory: name, classes })
    }

    /// Whether open sessions `a` and `b` belong to the same engine epoch.
    fn same_session_epoch(&self, a: ClientId, b: ClientId) -> bool
        requires
            self.inv(),
    {
        if a == b {
            return self.topology.sessions.contains_key(&a);
        }
        match (self.topology.sessions.get(&a), self.topology.sessions.get(&b)) {
            (Some(ea), Some(eb)) => *ea == *eb,
            _ => false,
        }
    }

    /// Another open session belonging to the same epoch as `client`, if any.
    fn other_session_of_same_epoch(&self, client: ClientId) -> (res: Option<ClientId>)
        requires
            self.inv(),
        ensures
            match res {
                Some(other) => other != client && self.topology.sessions.dom_spec().contains(other),
                None => true,
            },
    {
        let epoch = match self.topology.sessions.get(&client) {
            Some(ep) => *ep,
            None => return None,
        };
        let mut i: usize = 0;
        while i < self.topology.sessions.len()
            invariant
                self.inv(),
                0 <= i <= self.topology.sessions.keys_spec().len(),
            decreases self.topology.sessions.keys_spec().len() - i,
        {
            let other = *self.topology.sessions.key_at(i);
            if other != client && *self.topology.sessions.val_at(i) == epoch {
                proof {
                    self.topology.sessions.lemma_wf_lens();
                    self.topology.sessions.lemma_map_view_at(i as int);
                }
                return Some(other);
            }
            i = i + 1;
        }
        None
    }

    /// The record of the lend of `lender` transferred to `client`'s importing epoch, if one
    /// stands and the lender is of this pool.
    fn transfer_of(&self, client: ClientId, lender: &Lender) -> (res: Option<usize>)
        requires
            self.inv(),
        ensures
            match res {
                Some(index) => {
                    &&& index < self.handoffs.transfers@.len()
                    &&& transfer_classes_wf(self.handoffs.transfers@[index as int].1)
                },
                None => true,
            },
    {
        if lender.endpoint.is_some() {
            return None;
        }
        let index = match self.transfer_index((lender.session, lender.owner)) {
            Some(index) => index,
            None => return None,
        };
        if !self.same_session_epoch(self.handoffs.transfers[index].1.to, client) {
            return None;
        }
        proof {
            lemma_transfers_held(self.handoffs.transfers, self.handoffs.borrows, self.topology.sessions);
            lemma_transfers_wf_at(
                self.handoffs.transfers@,
                self.handoffs.borrows.dom_spec(),
                self.topology.sessions.dom_spec(),
                index as int,
            );
        }
        Some(index)
    }

    /// The request positions one block of class `class` of `lender` covers, as the lender states
    /// it: by the record of its lend transferred to the importing session `client`, whose lender's
    /// session may be gone, and by its session otherwise ([`Self::block_positions`]).
    fn lender_positions(&self, client: ClientId, lender: &Lender, class: u8) -> (n: u32)
        requires
            self.inv(),
        ensures
            n >= 1,
    {
        if let Some(index) = self.transfer_of(client, lender) {
            let classes = &self.handoffs.transfers[index].1.lender.classes;
            if (class as usize) < classes.len() {
                return classes[class as usize].0;
            }
        }
        self.block_positions(lender.session, class)
    }

    /// The representation the blocks of class `class` of `lender` hold, as the lender states it:
    /// by the record of its lend transferred to the importing session `client`, and by its
    /// session otherwise ([`super::topology::Topology::representation`]).
    fn lender_representation(&self, client: ClientId, lender: &Lender, class: u8) -> ([u8; 32], [u8; 32])
        requires
            self.inv(),
    {
        if let Some(index) = self.transfer_of(client, lender) {
            let classes = &self.handoffs.transfers[index].1.lender.classes;
            if (class as usize) < classes.len() {
                return classes[class as usize].1;
            }
        }
        self.topology.representation(lender.session, class)
    }

    /// Whether the lend of `client`'s `owner` stands transferred to its importing session.
    pub fn has_transfer(&self, client: ClientId, owner: OwnerId) -> bool {
        self.transfer_index((client, owner)).is_some()
    }

    /// The name of the memory the group of the lent owner `owner` of `client` addresses; `None`
    /// when no such lend stands.
    pub fn lend_memory(&self, client: ClientId, owner: OwnerId) -> Option<String>
        requires
            self.inv(),
    {
        let memory = match self.lent_blocks(client, owner) {
            Some((memory, _)) => memory,
            None => return None,
        };
        if (memory as usize) < self.topology.memories.len() {
            Some(self.topology.memories[memory as usize].0.as_str().to_owned())
        } else {
            None
        }
    }

    /// The host regions, by name, and classes of the blocks of the lend of `client`'s `owner` that
    /// lie in host memory, each pair once; none when no such lend stands.
    pub fn lent_host_classes(&self, client: ClientId, owner: OwnerId) -> Vec<(String, u8)>
        requires
            self.inv(),
    {
        let mut found: Vec<(String, u8)> = Vec::new();
        let blocks = match self.lent_blocks(client, owner) {
            Some((_, blocks)) => blocks,
            None => return found,
        };
        let mut i: usize = 0;
        while i < blocks.len()
            invariant
                self.inv(),
                0 <= i <= blocks@.len(),
            decreases blocks@.len() - i,
        {
            let (class, _, block_id, _) = blocks[i];
            if self.lies_on_host(block_id) {
                let region = match &self.store.blocks[block_id] {
                    Some(block) if block.runs.len() > 0 => block.runs[0].region(),
                    _ => 0,
                };
                let name = self.region_name(region).to_owned();
                let mut seen = false;
                let mut k: usize = 0;
                while k < found.len()
                    invariant
                        0 <= k <= found@.len(),
                    decreases found@.len() - k,
                {
                    if found[k].1 == class && str_eq(found[k].0.as_str(), name.as_str()) {
                        seen = true;
                    }
                    k = k + 1;
                }
                if !seen {
                    found.push((name, class));
                }
            }
            i = i + 1;
        }
        found
    }

    /// Collects the live host blocks of the standing transfer record at `index` in
    /// `self.handoffs.transfers`, paired with their recorded `(class, position, shareable)`
    /// metadata.
    fn collect_transfer_blocks(
        &self,
        index: usize,
        client: ClientId,
        owner: OwnerId,
    ) -> (res: Option<Vec<LentBlock>>)
        requires
            self.inv(),
            index < self.handoffs.transfers@.len(),
        ensures
            match res {
                Some(blks) => forall|i: int| 0 <= i < blks@.len() ==>
                    (#[trigger] blks@[i].2 as int) < self.store.blocks@.len()
                    && self.store.blocks@[blks@[i].2 as int].is_some(),
                None => true,
            },
    {
        let transfer = &self.handoffs.transfers[index].1;
        let held = match self.handoffs.borrows.get(&(TRANSFERRED | (transfer.to as u64), client, owner)) {
            Some(held) => held,
            None => return None,
        };
        if held.len() != transfer.positions.len() {
            return None;
        }
        let mut blocks: Vec<LentBlock> = Vec::with_capacity(held.len());
        let mut i: usize = 0;
        while i < held.len()
            invariant
                self.inv(),
                held@.len() == transfer.positions@.len(),
                0 <= i <= held@.len(),
                forall|j: int| 0 <= j < blocks@.len() ==>
                    (#[trigger] blocks@[j].2 as int) < self.store.blocks@.len()
                    && self.store.blocks@[blocks@[j].2 as int].is_some(),
            decreases held@.len() - i,
        {
            let block_id = held[i];
            // A borrowed block is live while the borrow holds it; the check states it here.
            if block_id >= self.store.blocks.len() || self.store.blocks[block_id].is_none() {
                return None;
            }
            let (class, at, shareable) = transfer.positions[i];
            blocks.push((class, at, block_id, shareable));
            i = i + 1;
        }
        Some(blocks)
    }

    /// The blocks of the lend of `client`'s `owner` transferred to the session `to`, by class and
    /// position as the lender's tables held them; `None` when no such transfer stands.
    fn transferred_blocks(&self, to: ClientId, client: ClientId, owner: OwnerId) -> (res: Option<Vec<LentBlock>>)
        requires
            self.inv(),
        ensures
            match res {
                Some(blks) => forall|i: int| 0 <= i < blks@.len() ==>
                    (#[trigger] blks@[i].2 as int) < self.store.blocks@.len()
                    && self.store.blocks@[blks@[i].2 as int].is_some(),
                None => true,
            },
    {
        let index = match self.transfer_index((client, owner)) {
            Some(index) => index,
            None => return None,
        };
        if !self.same_session_epoch(self.handoffs.transfers[index].1.to, to) {
            return None;
        }
        self.collect_transfer_blocks(index, client, owner)
    }

    /// The memory name and live host blocks of a lend of `client`'s `owner` that stands
    /// transferred to a local importing session, for a peer host borrowing it across hosts.
    fn transferred_borrow_blocks(
        &self,
        client: ClientId,
        owner: OwnerId,
    ) -> (res: Option<(String, Vec<LentBlock>)>)
        requires
            self.inv(),
        ensures
            match res {
                Some((_, blks)) => forall|i: int| 0 <= i < blks@.len() ==>
                    (#[trigger] blks@[i].2 as int) < self.store.blocks@.len()
                    && self.store.blocks@[blks@[i].2 as int].is_some(),
                None => true,
            },
    {
        let index = match self.transfer_index((client, owner)) {
            Some(index) => index,
            None => return None,
        };
        let blocks = match self.collect_transfer_blocks(index, client, owner) {
            Some(blocks) => blocks,
            None => return None,
        };
        let mem_name = self.handoffs.transfers[index].1.lender.memory.as_str().to_owned();
        Some((mem_name, blocks))
    }

    /// Ends the transfer of the lend of `client`'s `owner`: the importing session's borrow of
    /// its blocks is released, and what nothing else holds is reclaimed. Returns whether such a
    /// transfer stood.
    pub(crate) fn end_transfer(&mut self, client: ClientId, owner: OwnerId) -> (ended: bool)
        requires
            old(self).inv(),
        ensures
            final(self).inv(),
            super::keeps_held(*old(self), *final(self)),
            super::keeps_outputs(*old(self), *final(self)),
            final(self).now_spec() == old(self).now_spec(),
            final(self).num_regions_spec() == old(self).num_regions_spec(),
    {
        let index = match self.transfer_index((client, owner)) {
            Some(index) => index,
            None => return false,
        };
        let ghost record = self.handoffs.transfers@[index as int];
        let transfer = self.transfers_remove(index);
        let key = (TRANSFERRED | (transfer.to as u64), client, owner);
        proof {
            // The record goes first, and no other record names its lender, so no record names
            // its borrow when the borrow ends.
            lemma_other_lender_key(self.handoffs.transfers@, record.0, record.1.to);
            assert(record.0 == (client, owner));
        }
        let _ = self.release_borrow(key);
        true
    }

    /// The importer of the lend of `client`'s `owner` returns it: its import of the lend ended, or
    /// it returns the lend unread. A standing lend ends ([`Self::give_back`]); a lend transferred
    /// to the importer ([`Self::transfer_lend`]) releases its blocks. Returns whether either
    /// stood.
    pub(crate) fn return_lend(&mut self, client: ClientId, owner: OwnerId) -> (changed: bool)
        requires
            old(self).inv(),
        ensures
            final(self).inv(),
            super::keeps_held(*old(self), *final(self)),
            super::keeps_outputs(*old(self), *final(self)),
            final(self).now_spec() == old(self).now_spec(),
            final(self).num_regions_spec() == old(self).num_regions_spec(),
    {
        if self.give_back(client, owner) {
            return true;
        }
        self.end_transfer(client, owner)
    }

    /// Takes every transfer to the closing session `client` out of the pool in direct steps: each
    /// record, and then the borrow it names, so that no other change comes between them and the
    /// session's removal ([`Self::close_inner`]). Returns the blocks the borrows held, which the
    /// caller reclaims ([`Self::reclaim_taken`]) once the session is gone.
    // The loop states, as its `ensures`, what holds when it breaks: that no transfer to `client`
    // is left, which a `while let` loop would not carry past its end.
    #[allow(clippy::while_let_loop)]
    pub(crate) fn take_transfers_to(&mut self, client: ClientId) -> (taken: Vec<BlockId>)
        requires
            old(self).inv(),
        ensures
            final(self).inv(),
            forall|i: int| 0 <= i < final(self).handoffs.transfers@.len()
                ==> (#[trigger] final(self).handoffs.transfers@[i]).1.to != client,
            forall|b: BlockId| #[trigger] held_at(final(self)._ghost_held@, b)
                == held_at(old(self)._ghost_held@, b) + bid_seq_count(taken@, b),
            forall|b: BlockId| #[trigger] held_at(old(self)._ghost_priv@, b) <= held_at(old(self)._ghost_held@, b),
            forall|b: BlockId| #[trigger] held_at(old(self)._ghost_commit@, b) <= held_at(old(self)._ghost_held@, b),
            final(self)._ghost_priv@ == old(self)._ghost_priv@,
            final(self)._ghost_commit@ == old(self)._ghost_commit@,
            final(self)._ghost_closing@ == old(self)._ghost_closing@,
            super::keeps_outputs(*old(self), *final(self)),
            final(self).workload.now == old(self).workload.now,
            final(self).topology.regions@ == old(self).topology.regions@,
            final(self).topology.sessions == old(self).topology.sessions,
            final(self).workload.groups == old(self).workload.groups,
            final(self).workload.owners == old(self).workload.owners,
            final(self).workload.copies == old(self).workload.copies,
            final(self).store.blocks@ == old(self).store.blocks@,
            final(self).store.cache == old(self).store.cache,
            final(self).store.holds == old(self).store.holds,
            final(self).paging.placing == old(self).paging.placing,
            final(self).handoffs.imported_sources == old(self).handoffs.imported_sources,
    {
        let rehome = self.other_session_of_same_epoch(client);
        let mut taken: Vec<BlockId> = Vec::new();
        proof {
            assert forall|b: BlockId| #[trigger] held_at(old(self)._ghost_priv@, b) <= held_at(old(self)._ghost_held@, b)
            by {
                assert(block_roles_ok_fields(
                    old(self).store.cache.vals_spec(),
                    old(self).workload.owners.vals_spec(),
                    old(self).workload.groups.vals_spec(),
                    old(self).store.holds.vals_spec(),
                    old(self).workload.copies.vals_spec(),
                    old(self).handoffs.imported_sources.vals_spec(),
                    old(self)._ghost_held@,
                    old(self)._ghost_priv@,
                    old(self)._ghost_commit@,
                    b,
                ));
            };
            assert forall|b: BlockId| #[trigger] held_at(old(self)._ghost_commit@, b) <= held_at(old(self)._ghost_held@, b)
            by {
                assert(block_roles_ok_fields(
                    old(self).store.cache.vals_spec(),
                    old(self).workload.owners.vals_spec(),
                    old(self).workload.groups.vals_spec(),
                    old(self).store.holds.vals_spec(),
                    old(self).workload.copies.vals_spec(),
                    old(self).handoffs.imported_sources.vals_spec(),
                    old(self)._ghost_held@,
                    old(self)._ghost_priv@,
                    old(self)._ghost_commit@,
                    b,
                ));
            };
        }
        loop
            invariant
                self.inv(),
                forall|b: BlockId| #[trigger] held_at(self._ghost_held@, b)
                    == held_at(old(self)._ghost_held@, b) + bid_seq_count(taken@, b),
                forall|b: BlockId| #[trigger] held_at(old(self)._ghost_priv@, b) <= held_at(old(self)._ghost_held@, b),
                forall|b: BlockId| #[trigger] held_at(old(self)._ghost_commit@, b) <= held_at(old(self)._ghost_held@, b),
                self._ghost_priv@ == old(self)._ghost_priv@,
                self._ghost_commit@ == old(self)._ghost_commit@,
                self._ghost_closing@ == old(self)._ghost_closing@,
                super::keeps_outputs(*old(self), *self),
                self.workload.now == old(self).workload.now,
                self.topology.regions@ == old(self).topology.regions@,
                self.topology.sessions == old(self).topology.sessions,
                self.workload.groups == old(self).workload.groups,
                self.workload.owners == old(self).workload.owners,
                self.workload.copies == old(self).workload.copies,
                self.store.blocks@ == old(self).store.blocks@,
                self.store.cache == old(self).store.cache,
                self.store.holds == old(self).store.holds,
                self.paging.placing == old(self).paging.placing,
                self.handoffs.imported_sources == old(self).handoffs.imported_sources,
                match rehome {
                    Some(other) => other != client && self.topology.sessions.dom_spec().contains(other),
                    None => true,
                },
            ensures
                forall|i: int| 0 <= i < self.handoffs.transfers@.len()
                    ==> (#[trigger] self.handoffs.transfers@[i]).1.to != client,
            decreases count_transfers_to(self.handoffs.transfers@, client)
        {
            let index = match self.transfer_to_index(client) {
                Some(index) => index,
                None => break,
            };
            let ghost pre_transfers = self.handoffs.transfers@;
            proof {
                lemma_transfers_held(self.handoffs.transfers, self.handoffs.borrows, self.topology.sessions);
                lemma_transfers_wf_at(
                    self.handoffs.transfers@,
                    self.handoffs.borrows.dom_spec(),
                    self.topology.sessions.dom_spec(),
                    index as int,
                );
                lemma_count_transfers_remove(pre_transfers, index as int, client);
            }
            let lender = self.handoffs.transfers[index].0;
            let transfer = self.transfers_remove(index);
            let key = (TRANSFERRED | (transfer.to as u64), lender.0, lender.1);
            proof {
                // The record went first, and no other record names its lender.
                lemma_other_lender_key(self.handoffs.transfers@, lender, transfer.to);
            }
            if let Some(blocks) = self.borrows_remove(key) {
                if let Some(other) = rehome {
                    let new_key = (TRANSFERRED | (other as u64), lender.0, lender.1);
                    let prev_opt = self.borrows_insert(new_key, blocks);
                    let ghost before_push = taken@;
                    if let Some(prev_blocks) = prev_opt {
                        let mut k: usize = 0;
                        while k < prev_blocks.len()
                            invariant
                                0 <= k <= prev_blocks@.len(),
                                taken@ == before_push + prev_blocks@.subrange(0, k as int),
                            decreases prev_blocks@.len() - k,
                        {
                            taken.push(prev_blocks[k]);
                            proof {
                                assert(prev_blocks@.subrange(0, k + 1) =~= prev_blocks@.subrange(0, k as int).push(prev_blocks@[k as int]));
                            }
                            k = k + 1;
                        }
                        proof {
                            assert(prev_blocks@.subrange(0, prev_blocks@.len() as int) =~= prev_blocks@);
                            assert forall|b: BlockId| #[trigger] held_at(self._ghost_held@, b)
                                == held_at(old(self)._ghost_held@, b) + bid_seq_count(taken@, b)
                            by {
                                lemma_seq_sum_concat(before_push, prev_blocks@, f_bid_count(b));
                            };
                        }
                    }
                    let moved = Transfer {
                        to: other,
                        positions: transfer.positions,
                        lender: transfer.lender,
                    };
                    let ghost after_remove = self.handoffs.transfers@;
                    self.transfers_insert(lender, moved);
                    proof {
                        lemma_count_transfers_push(after_remove, (lender, moved), client);
                    }
                } else {
                    let ghost before = taken@;
                    let mut k: usize = 0;
                    while k < blocks.len()
                        invariant
                            0 <= k <= blocks@.len(),
                            taken@ == before + blocks@.subrange(0, k as int),
                        decreases blocks@.len() - k,
                    {
                        taken.push(blocks[k]);
                        proof {
                            assert(blocks@.subrange(0, k + 1) =~= blocks@.subrange(0, k as int).push(blocks@[k as int]));
                        }
                        k = k + 1;
                    }
                    proof {
                        assert(blocks@.subrange(0, blocks@.len() as int) =~= blocks@);
                        assert forall|b: BlockId| #[trigger] held_at(self._ghost_held@, b)
                            == held_at(old(self)._ghost_held@, b) + bid_seq_count(taken@, b)
                        by {
                            lemma_seq_sum_concat(before, blocks@, f_bid_count(b));
                        };
                    }
                }
            }
        }
        taken
    }

    /// Reclaims the blocks [`Self::take_transfers_to`] took, whose references the pool counts as
    /// released and not yet reclaimed (`_ghost_held`): `entry_held` and `entry_commit` are the
    /// counts before they were taken.
    pub(crate) fn reclaim_taken(
        &mut self,
        taken: &Vec<BlockId>,
        Ghost(entry_held): Ghost<spec_fn(BlockId) -> nat>,
        Ghost(entry_commit): Ghost<spec_fn(BlockId) -> nat>,
    )
        requires
            old(self).inv(),
            forall|b: BlockId| #[trigger] held_at(old(self)._ghost_held@, b)
                == held_at(entry_held, b) + bid_seq_count(taken@, b),
            forall|b: BlockId| #[trigger] held_at(old(self)._ghost_priv@, b) <= held_at(entry_held, b),
            forall|b: BlockId| #[trigger] held_at(entry_commit, b) <= held_at(entry_held, b),
            old(self)._ghost_commit@ == entry_commit,
        ensures
            final(self).inv(),
            held_eq(final(self)._ghost_held@, entry_held),
            final(self)._ghost_priv@ == old(self)._ghost_priv@,
            final(self)._ghost_commit@ == old(self)._ghost_commit@,
            final(self)._ghost_closing@ == old(self)._ghost_closing@,
            super::keeps_outputs(*old(self), *final(self)),
            final(self).workload.now == old(self).workload.now,
            final(self).topology.regions@.len() == old(self).topology.regions@.len(),
            final(self).topology.sessions == old(self).topology.sessions,
            final(self).workload.groups == old(self).workload.groups,
            final(self).workload.owners == old(self).workload.owners,
            final(self).workload.copies == old(self).workload.copies,
            final(self).paging.placing == old(self).paging.placing,
            final(self).handoffs.borrows == old(self).handoffs.borrows,
            final(self).handoffs.lends == old(self).handoffs.lends,
            final(self).handoffs.imports == old(self).handoffs.imports,
            final(self).handoffs.imported_sources.dom_spec().subset_of(old(self).handoffs.imported_sources.dom_spec()),
    {
        let ghost after_rm = self._ghost_held@;
        proof {
            assert(taken@.subrange(0, 0) =~= Seq::<BlockId>::empty());
        }
        let mut k: usize = 0;
        while k < taken.len()
            invariant
                self.inv(),
                super::keeps_outputs(*old(self), *self),
                self.workload.now == old(self).workload.now,
                self.topology.regions@.len() == old(self).topology.regions@.len(),
                self.topology.sessions == old(self).topology.sessions,
                self.workload.groups == old(self).workload.groups,
                self.workload.owners == old(self).workload.owners,
                self.workload.copies == old(self).workload.copies,
                self.paging.placing == old(self).paging.placing,
                self.handoffs.borrows == old(self).handoffs.borrows,
                self.handoffs.lends == old(self).handoffs.lends,
                self.handoffs.imports == old(self).handoffs.imports,
                self.handoffs.imported_sources.dom_spec().subset_of(old(self).handoffs.imported_sources.dom_spec()),
                self._ghost_priv@ == old(self)._ghost_priv@,
                self._ghost_commit@ == old(self)._ghost_commit@,
                self._ghost_closing@ == old(self)._ghost_closing@,
                after_rm == old(self)._ghost_held@,
                entry_commit == old(self)._ghost_commit@,
                forall|b: BlockId| #[trigger] held_at(old(self)._ghost_priv@, b) <= held_at(entry_held, b),
                forall|b: BlockId| #[trigger] held_at(entry_commit, b) <= held_at(entry_held, b),
                0 <= k <= taken@.len(),
                forall|b: BlockId| #[trigger] held_at(after_rm, b)
                    == held_at(entry_held, b) + bid_seq_count(taken@, b),
                forall|b: BlockId| #[trigger] held_at(self._ghost_held@, b)
                    + bid_seq_count(taken@.subrange(0, k as int), b)
                    == held_at(after_rm, b),
            decreases taken@.len() - k,
        {
            proof {
                assert(taken@ =~= taken@.subrange(0, k as int) + taken@.subrange(k as int, taken@.len() as int));
                lemma_seq_sum_concat(
                    taken@.subrange(0, k as int),
                    taken@.subrange(k as int, taken@.len() as int),
                    f_bid_count(taken@[k as int]),
                );
                lemma_bid_seq_count_suffix_step(taken@, k as int);
                assert(held_at(self._ghost_held@, taken@[k as int]) >= 1);
                lemma_released_above_commit(
                    self._ghost_held@,
                    after_rm,
                    entry_held,
                    entry_commit,
                    taken@,
                    k as int,
                );
            }
            self.reclaim(taken[k]);
            proof {
                assert(taken@.subrange(0, k + 1).drop_last() =~= taken@.subrange(0, k as int));
                assert(taken@.subrange(0, k + 1).last() == taken@[k as int]);
                assert forall|b: BlockId| #[trigger] held_at(self._ghost_held@, b)
                    + bid_seq_count(taken@.subrange(0, k + 1), b)
                    == held_at(after_rm, b)
                by {
                    lemma_seq_sum_push(taken@.subrange(0, k as int), taken@[k as int], f_bid_count(b));
                };
            }
            k = k + 1;
        }
        proof {
            assert(taken@.subrange(0, taken@.len() as int) =~= taken@);
        }
    }

    /// The connection of `peer` closed. Its borrows are not released (R9): another host's
    /// Transfer Server may still read the lent blocks over a path the connection never carried.
    /// Each is held from now on by its revocation, which the returned [`Revoke`] asks the
    /// backend for, one per borrow, and released once the backend answers it
    /// ([`Self::revoked`]). A peer numbered at or above [`REVOKING`] holds no borrow.
    pub(crate) fn borrower_gone(&mut self, peer: u64) -> (asked: Vec<Revoke>)
        requires
            old(self).inv(),
        ensures
            final(self).inv(),
            super::keeps_held(*old(self), *final(self)),
            super::keeps_outputs(*old(self), *final(self)),
            final(self).now_spec() == old(self).now_spec(),
            final(self).num_regions_spec() == old(self).num_regions_spec(),
            super::borrower_gone_frame(*old(self), *final(self)),
    {
        let mut asked: Vec<Revoke> = Vec::new();
        // A holder with the transfer bit is a session of this pool, never a connection that
        // closes: its borrows end with its transfers alone.
        if peer >= REVOKING || peer & TRANSFERRED != 0 {
            return asked;
        }
        self.remove_peer_follows_for_peer(peer);
        let mut gone: Vec<(u64, ClientId, OwnerId)> = Vec::new();
        proof {
            assert forall|b: BlockId|
                #[trigger] held_at(old(self)._ghost_priv@, b) <= held_at(old(self)._ghost_held@, b)
            by {
                assert(block_roles_ok_fields(
                    old(self).store.cache.vals_spec(),
                    old(self).workload.owners.vals_spec(),
                    old(self).workload.groups.vals_spec(),
                    old(self).store.holds.vals_spec(),
                    old(self).workload.copies.vals_spec(),
                    old(self).handoffs.imported_sources.vals_spec(),
                    old(self)._ghost_held@,
                    old(self)._ghost_priv@,
                    old(self)._ghost_commit@,
                    b,
                ));
            };
            assert forall|b: BlockId|
                #[trigger] held_at(old(self)._ghost_commit@, b) <= held_at(old(self)._ghost_held@, b)
            by {
                assert(block_roles_ok_fields(
                    old(self).store.cache.vals_spec(),
                    old(self).workload.owners.vals_spec(),
                    old(self).workload.groups.vals_spec(),
                    old(self).store.holds.vals_spec(),
                    old(self).workload.copies.vals_spec(),
                    old(self).handoffs.imported_sources.vals_spec(),
                    old(self)._ghost_held@,
                    old(self)._ghost_priv@,
                    old(self)._ghost_commit@,
                    b,
                ));
            };
        }
        let mut i: usize = 0;
        while i < self.handoffs.borrows.len()
            invariant
                self.inv(),
                self._ghost_held@ == old(self)._ghost_held@,
                self._ghost_priv@ == old(self)._ghost_priv@,
                self._ghost_commit@ == old(self)._ghost_commit@,
                super::keeps_outputs(*old(self), *self),
                self.store.blocks@ == old(self).store.blocks@,
                self.store.cache == old(self).store.cache,
                self.store.holds == old(self).store.holds,
                self.workload.owners == old(self).workload.owners,
                self.workload.groups == old(self).workload.groups,
                self.workload.copies == old(self).workload.copies,
                self.paging.placing == old(self).paging.placing,
                self.topology.sessions == old(self).topology.sessions,
                self.handoffs.imported_sources == old(self).handoffs.imported_sources,
                self.handoffs.borrows == old(self).handoffs.borrows,
                forall|k: int| 0 <= k < gone@.len() ==> (#[trigger] gone@[k]).0 == peer,
                0 <= i <= self.handoffs.borrows.keys_spec().len(),
            decreases self.handoffs.borrows.keys_spec().len() - i,
        {
            let key = *self.handoffs.borrows.key_at(i);
            if key.0 == peer {
                gone.push(key);
            }
            i = i + 1;
        }
        proof {
            assert forall|b: BlockId| #[trigger] held_at(old(self)._ghost_priv@, b) <= held_at(old(self)._ghost_held@, b)
            by {
                assert(super::block_roles_ok_fields(
                    old(self).store.cache.vals_spec(),
                    old(self).workload.owners.vals_spec(),
                    old(self).workload.groups.vals_spec(),
                    old(self).store.holds.vals_spec(),
                    old(self).workload.copies.vals_spec(),
                    old(self).handoffs.imported_sources.vals_spec(),
                    old(self)._ghost_held@,
                    old(self)._ghost_priv@,
                    old(self)._ghost_commit@,
                    b,
                ));
            };
            assert forall|b: BlockId| #[trigger] held_at(old(self)._ghost_commit@, b) <= held_at(old(self)._ghost_held@, b)
            by {
                assert(super::block_roles_ok_fields(
                    old(self).store.cache.vals_spec(),
                    old(self).workload.owners.vals_spec(),
                    old(self).workload.groups.vals_spec(),
                    old(self).store.holds.vals_spec(),
                    old(self).workload.copies.vals_spec(),
                    old(self).handoffs.imported_sources.vals_spec(),
                    old(self)._ghost_held@,
                    old(self)._ghost_priv@,
                    old(self)._ghost_commit@,
                    b,
                ));
            };
        }
        let mut j: usize = 0;
        while j < gone.len()
            invariant
                self.inv(),
                held_eq(self._ghost_held@, old(self)._ghost_held@),
                self._ghost_priv@ == old(self)._ghost_priv@,
                self._ghost_commit@ == old(self)._ghost_commit@,
                forall|b: BlockId| #[trigger] held_at(old(self)._ghost_priv@, b) <= held_at(old(self)._ghost_held@, b),
                forall|b: BlockId| #[trigger] held_at(old(self)._ghost_commit@, b) <= held_at(old(self)._ghost_held@, b),
                super::keeps_outputs(*old(self), *self),
                self.workload.now == old(self).workload.now,
                self.topology.regions@.len() == old(self).topology.regions@.len(),
                self.store.blocks@ == old(self).store.blocks@,
                self.store.cache == old(self).store.cache,
                self.store.holds == old(self).store.holds,
                self.workload.owners == old(self).workload.owners,
                self.workload.groups == old(self).workload.groups,
                self.workload.copies == old(self).workload.copies,
                self.paging.placing == old(self).paging.placing,
                self.topology.sessions == old(self).topology.sessions,
                self.handoffs.imported_sources == old(self).handoffs.imported_sources,
                super::borrows_modulo_peer_eq(old(self).handoffs.borrows, self.handoffs.borrows),
                forall|k: int| 0 <= k < gone@.len() ==> (#[trigger] gone@[k]).0 == peer,
                peer < REVOKING,
                peer & TRANSFERRED == 0,
                0 <= j <= gone@.len(),
            decreases gone@.len() - j,
        {
            let ghost pre_iter_borrows = self.handoffs.borrows;
            let (_, client, owner) = gone[j];
            proof {
                // The closed connection's holder has no transfer bit ([`TRANSFERRED`]).
                lemma_not_transfer_key(self.handoffs.transfers@, gone[j as int]);
            }
            if let Some(blocks) = self.borrows_remove(gone[j]) {
                let ghost after_rm1 = self.handoffs.borrows;
                // The same borrow taken again on another connection of the same number cannot
                // be, but a revocation already asked under this key keeps its blocks as well:
                // its answer releases both.
                let held_by = (peer + REVOKING, client, owner);
                let mut held: Vec<BlockId> = Vec::with_capacity(blocks.len());
                let mut b: usize = 0;
                while b < blocks.len()
                    invariant
                        0 <= b <= blocks@.len(),
                        held@ =~= blocks@.subrange(0, b as int),
                    decreases blocks@.len() - b,
                {
                    held.push(blocks[b]);
                    b = b + 1;
                }
                proof {
                    assert(blocks@.subrange(0, blocks@.len() as int) =~= blocks@);
                    assert(held@ =~= blocks@);
                }
                let ghost prior_opt: Option<Vec<BlockId>> = if pre_iter_borrows.dom_spec().contains(held_by) {
                    Some(pre_iter_borrows.map_view()[held_by])
                } else {
                    None
                };
                proof {
                    assert(gone@[j as int] == (peer, client, owner));
                    assert(held_by != gone@[j as int]);
                    assert(after_rm1.dom_spec().contains(held_by)
                        == pre_iter_borrows.dom_spec().contains(held_by));
                    if pre_iter_borrows.dom_spec().contains(held_by) {
                        assert(after_rm1.map_view()[held_by] == pre_iter_borrows.map_view()[held_by]);
                    }
                }
                proof {
                    // The revocation's holder has the revocation bit, which no transfer's has.
                    lemma_not_transfer_key(self.handoffs.transfers@, held_by);
                }
                if let Some(prior) = self.borrows_remove(held_by) {
                    let ghost base_held = held@;
                    let mut p: usize = 0;
                    while p < prior.len()
                        invariant
                            0 <= p <= prior@.len(),
                            held@ =~= base_held + prior@.subrange(0, p as int),
                        decreases prior@.len() - p,
                    {
                        held.push(prior[p]);
                        p = p + 1;
                    }
                    proof {
                        assert(prior@.subrange(0, prior@.len() as int) =~= prior@);
                        assert(held@ =~= blocks@ + prior@);
                        assert forall|bid: BlockId| #[trigger] held_at(self._ghost_held@, bid)
                            == held_at(old(self)._ghost_held@, bid) + bid_seq_count(held@, bid)
                        by {
                            lemma_seq_sum_concat(blocks@, prior@, f_bid_count(bid));
                        };
                    }
                }
                let ghost after_rm2 = self.handoffs.borrows;
                let (memories, pages) = self.held_extent(held.as_slice());
                proof {
                    assert forall|b: BlockId| #[trigger] held_at(self._ghost_priv@, b) + bid_seq_count(held@, b)
                        <= held_at(self._ghost_held@, b)
                    by {};
                    assert forall|b: BlockId| #[trigger] held_at(self._ghost_commit@, b) + bid_seq_count(held@, b)
                        <= held_at(self._ghost_held@, b)
                    by {};
                }
                let ghost ins_held = held@;
                let _ = self.borrows_insert(held_by, held);
                proof {
                    assert(gone@[j as int] == (peer, client, owner));
                    assert forall|rp: u64, c: ClientId, o: OwnerId, bid: BlockId|
                        #[trigger] super::borrows_has_share(self.handoffs.borrows, rp, c, o, bid)
                            == super::borrows_has_share(pre_iter_borrows, rp, c, o, bid)
                    by {
                        if rp < REVOKING {
                            if rp == peer && c == client && o == owner {
                                assert(!after_rm1.dom_spec().contains((peer, client, owner)));
                                assert(!after_rm2.dom_spec().contains((peer, client, owner)));
                                assert(!self.handoffs.borrows.dom_spec().contains((peer, client, owner)));
                                assert(self.handoffs.borrows.dom_spec().contains(held_by));
                                assert(self.handoffs.borrows.map_view()[held_by]@ =~= ins_held);
                                match prior_opt {
                                    Some(pr) => {
                                        assert(pre_iter_borrows.dom_spec().contains(held_by));
                                        assert(after_rm1.dom_spec().contains(held_by));
                                        assert(after_rm1.map_view()[held_by] == pr);
                                        assert(ins_held =~= blocks@ + pr@);
                                        lemma_seq_sum_concat(blocks@, pr@, f_bid_count(bid));
                                    }
                                    None => {
                                        assert(!pre_iter_borrows.dom_spec().contains(held_by));
                                        assert(!after_rm1.dom_spec().contains(held_by));
                                        assert(ins_held =~= blocks@);
                                    }
                                }
                            } else {
                                let k1 = (rp, c, o);
                                let k2 = ((rp + REVOKING) as u64, c, o);
                                assert(k1 != (peer, client, owner) && k1 != held_by);
                                assert(k2 != (peer, client, owner) && k2 != held_by);
                                assert(after_rm1.dom_spec().contains(k1) == pre_iter_borrows.dom_spec().contains(k1));
                                assert(after_rm2.dom_spec().contains(k1) == after_rm1.dom_spec().contains(k1));
                                assert(self.handoffs.borrows.dom_spec().contains(k1) == after_rm2.dom_spec().contains(k1));
                                if pre_iter_borrows.dom_spec().contains(k1) {
                                    assert(after_rm1.map_view()[k1] == pre_iter_borrows.map_view()[k1]);
                                    assert(after_rm2.map_view()[k1] == after_rm1.map_view()[k1]);
                                    assert(self.handoffs.borrows.map_view()[k1] == after_rm2.map_view()[k1]);
                                }
                                assert(after_rm1.dom_spec().contains(k2) == pre_iter_borrows.dom_spec().contains(k2));
                                assert(after_rm2.dom_spec().contains(k2) == after_rm1.dom_spec().contains(k2));
                                assert(self.handoffs.borrows.dom_spec().contains(k2) == after_rm2.dom_spec().contains(k2));
                                if pre_iter_borrows.dom_spec().contains(k2) {
                                    assert(after_rm1.map_view()[k2] == pre_iter_borrows.map_view()[k2]);
                                    assert(after_rm2.map_view()[k2] == after_rm1.map_view()[k2]);
                                    assert(self.handoffs.borrows.map_view()[k2] == after_rm2.map_view()[k2]);
                                }
                            }
                        }
                    };
                }
                asked.push(Revoke {
                    peer,
                    client,
                    owner,
                    memories,
                    pages,
                });
            } else {
                proof {
                    assert(!pre_iter_borrows.dom_spec().contains(gone@[j as int]));
                    assert forall|rp: u64, c: ClientId, o: OwnerId, bid: BlockId|
                        #[trigger] super::borrows_has_share(self.handoffs.borrows, rp, c, o, bid)
                            == super::borrows_has_share(pre_iter_borrows, rp, c, o, bid)
                    by {
                        if rp < REVOKING {
                            assert(self.handoffs.borrows.dom_spec().contains((rp, c, o))
                                == pre_iter_borrows.dom_spec().contains((rp, c, o)));
                            assert(self.handoffs.borrows.dom_spec().contains(((rp + REVOKING) as u64, c, o))
                                == pre_iter_borrows.dom_spec().contains(((rp + REVOKING) as u64, c, o)));
                        }
                    };
                }
            }
            proof {
                assert forall|rp: u64, c: ClientId, o: OwnerId, bid: BlockId|
                    #[trigger] super::borrows_has_share(self.handoffs.borrows, rp, c, o, bid)
                        == super::borrows_has_share(old(self).handoffs.borrows, rp, c, o, bid)
                by {
                    assert(super::borrows_has_share(self.handoffs.borrows, rp, c, o, bid)
                        == super::borrows_has_share(pre_iter_borrows, rp, c, o, bid));
                };
            }
            j = j + 1;
        }
        asked
    }

    /// The backend answered a revocation the pool asked ([`Self::borrower_gone`]): nothing can
    /// read the borrowed blocks any more, and what nothing else holds is reclaimed. Returns
    /// whether the borrow was still held by its revocation; an answer the pool holds no such
    /// borrow for changes nothing.
    pub(crate) fn revoked(&mut self, answer: Revoked) -> (released: bool)
        requires
            old(self).inv(),
        ensures
            final(self).inv(),
            super::keeps_held(*old(self), *final(self)),
            super::keeps_outputs(*old(self), *final(self)),
            final(self).now_spec() == old(self).now_spec(),
            final(self).num_regions_spec() == old(self).num_regions_spec(),
            answer.spec_key().0 < REVOKING ==> super::borrow_released_frame(
                *old(self),
                *final(self),
                ((answer.spec_key().0 + REVOKING) as u64, answer.spec_key().1, answer.spec_key().2),
            ),
            answer.spec_key().0 >= REVOKING ==> super::borrows_unchanged_frame(*old(self), *final(self)),
    {
        if answer.peer >= REVOKING {
            return false;
        }
        proof {
            // A revoked borrow's holder has the revocation bit, which no transfer's has.
            lemma_not_transfer_key(
                self.handoffs.transfers@,
                ((answer.peer + REVOKING) as u64, answer.client, answer.owner),
            );
        }
        self.release_borrow((answer.peer + REVOKING, answer.client, answer.owner))
    }

    /// The borrow under `key` ends: what nothing else holds is reclaimed. Returns whether it
    /// stood.
    fn release_borrow(&mut self, key: (u64, ClientId, OwnerId)) -> (changed: bool)
        requires
            old(self).inv(),
            forall|i: int| 0 <= i < old(self).handoffs.transfers@.len()
                ==> #[trigger] transfer_key(old(self).handoffs.transfers@[i]) != key,
        ensures
            final(self).inv(),
            held_eq(final(self)._ghost_held@, old(self)._ghost_held@),
            held_eq(final(self)._ghost_priv@, old(self)._ghost_priv@),
            final(self)._ghost_commit@ == old(self)._ghost_commit@,
            super::keeps_outputs(*old(self), *final(self)),
            final(self).workload.now == old(self).workload.now,
            final(self).topology.regions@.len() == old(self).topology.regions@.len(),
            super::borrows_removed_key(old(self).handoffs.borrows, final(self).handoffs.borrows, key),
            super::blocks_runs_monotone_free(old(self).store.blocks@, final(self).store.blocks@),
            super::non_placing_copies_kept(
                old(self).paging.placing,
                old(self).workload.copies,
                final(self).paging.placing,
                final(self).workload.copies,
            ),
            final(self).workload.groups == old(self).workload.groups,
    {
        let blocks = match self.borrows_remove(key) {
            Some(blocks) => blocks,
            None => return false,
        };
        let ghost after_rm = self._ghost_held@;
        let ghost after_rm_borrows = self.handoffs.borrows;
        proof {
            assert forall|b: BlockId|
                #[trigger] held_at(old(self)._ghost_priv@, b) <= held_at(old(self)._ghost_held@, b)
            by {
                assert(block_roles_ok_fields(
                    old(self).store.cache.vals_spec(),
                    old(self).workload.owners.vals_spec(),
                    old(self).workload.groups.vals_spec(),
                    old(self).store.holds.vals_spec(),
                    old(self).workload.copies.vals_spec(),
                    old(self).handoffs.imported_sources.vals_spec(),
                    old(self)._ghost_held@,
                    old(self)._ghost_priv@,
                    old(self)._ghost_commit@,
                    b,
                ));
            };
            assert forall|b: BlockId|
                #[trigger] held_at(old(self)._ghost_commit@, b) <= held_at(old(self)._ghost_held@, b)
            by {
                assert(block_roles_ok_fields(
                    old(self).store.cache.vals_spec(),
                    old(self).workload.owners.vals_spec(),
                    old(self).workload.groups.vals_spec(),
                    old(self).store.holds.vals_spec(),
                    old(self).workload.copies.vals_spec(),
                    old(self).handoffs.imported_sources.vals_spec(),
                    old(self)._ghost_held@,
                    old(self)._ghost_priv@,
                    old(self)._ghost_commit@,
                    b,
                ));
            };
        }
        // The entry's counts, by name: each reclaim below compares the block's committed
        // references with what the entry held.
        let ghost entry_held = old(self)._ghost_held@;
        let ghost entry_commit = old(self)._ghost_commit@;
        let mut k: usize = 0;
        while k < blocks.len()
            invariant
                self.inv(),
                super::keeps_outputs(*old(self), *self),
                self.workload.now == old(self).workload.now,
                self.topology.regions@.len() == old(self).topology.regions@.len(),
                self.handoffs.borrows == after_rm_borrows,
                self.workload.groups == old(self).workload.groups,
                self.workload.copies == old(self).workload.copies,
                self.paging.placing == old(self).paging.placing,
                self.topology.sessions == old(self).topology.sessions,
                super::blocks_runs_monotone_free(old(self).store.blocks@, self.store.blocks@),
                self._ghost_priv@ == old(self)._ghost_priv@,
                self._ghost_commit@ == old(self)._ghost_commit@,
                entry_held == old(self)._ghost_held@,
                entry_commit == old(self)._ghost_commit@,
                forall|b: BlockId| #[trigger] held_at(old(self)._ghost_priv@, b) <= held_at(old(self)._ghost_held@, b)
                    && held_at(old(self)._ghost_commit@, b) <= held_at(old(self)._ghost_held@, b),
                forall|b: BlockId| #[trigger] held_at(entry_commit, b) <= held_at(entry_held, b),
                0 <= k <= blocks@.len(),
                forall|b: BlockId| #[trigger] held_at(after_rm, b)
                    == held_at(old(self)._ghost_held@, b) + bid_seq_count(blocks@, b),
                forall|b: BlockId| #[trigger] held_at(self._ghost_held@, b)
                    + bid_seq_count(blocks@.subrange(0, k as int), b)
                    == held_at(after_rm, b),
            decreases blocks@.len() - k,
        {
            proof {
                assert(blocks@ =~= blocks@.subrange(0, k as int) + blocks@.subrange(k as int, blocks@.len() as int));
                lemma_seq_sum_concat(
                    blocks@.subrange(0, k as int),
                    blocks@.subrange(k as int, blocks@.len() as int),
                    f_bid_count(blocks@[k as int]),
                );
                lemma_bid_seq_count_suffix_step(blocks@, k as int);
                assert(held_at(self._ghost_held@, blocks@[k as int]) >= 1);
                lemma_released_above_commit(
                    self._ghost_held@,
                    after_rm,
                    entry_held,
                    entry_commit,
                    blocks@,
                    k as int,
                );
            }
            self.reclaim(blocks[k]);
            proof {
                assert(blocks@.subrange(0, k + 1).drop_last() =~= blocks@.subrange(0, k as int));
                assert(blocks@.subrange(0, k + 1).last() == blocks@[k as int]);
                assert forall|b: BlockId| #[trigger] held_at(self._ghost_held@, b)
                    + bid_seq_count(blocks@.subrange(0, k + 1), b)
                    == held_at(after_rm, b)
                by {
                    lemma_seq_sum_push(blocks@.subrange(0, k as int), blocks@[k as int], f_bid_count(b));
                };
            }
            k = k + 1;
        }
        proof {
            assert(blocks@.subrange(0, blocks@.len() as int) =~= blocks@);
        }
        self.sweep();
        self.return_due();
        true
    }

    /// What a revocation of `blocks` reaches: the memories that hold their content, by name,
    /// and every block's pages, by the names of their regions.
    fn held_extent(&self, blocks: &[BlockId]) -> (Vec<String>, Vec<NamedPage>)
        requires
            self.inv(),
    {
        let mut memories: Vec<String> = Vec::new();
        let mut pages: Vec<NamedPage> = Vec::new();
        let mut i: usize = 0;
        while i < blocks.len()
            invariant
                self.inv(),
                0 <= i <= blocks@.len(),
            decreases blocks@.len() - i,
        {
            let valid = if blocks[i] < self.store.blocks.len() {
                match &self.store.blocks[blocks[i]] {
                    Some(block) => Some(block.valid),
                    None => None,
                }
            } else {
                None
            };
            if let Some(valid) = valid {
                let (names, _) = self.memory_names(valid);
                let mut n: usize = 0;
                while n < names.len()
                    invariant
                        0 <= n <= names@.len(),
                    decreases names@.len() - n,
                {
                    let mut known = false;
                    let mut m: usize = 0;
                    while m < memories.len()
                        invariant
                            0 <= m <= memories@.len(),
                            n < names@.len(),
                        decreases memories@.len() - m,
                    {
                        if str_eq(memories[m].as_str(), names[n]) {
                            known = true;
                        }
                        m = m + 1;
                    }
                    if !known {
                        memories.push(names[n].to_owned());
                    }
                    n = n + 1;
                }
            }
            let named = self.named_pages(blocks[i]);
            let mut r: usize = 0;
            while r < named.len()
                invariant
                    0 <= r <= named@.len(),
                decreases named@.len() - r,
            {
                pages.push((named[r].0.as_str().to_owned(), named[r].1, named[r].2));
                r = r + 1;
            }
            i = i + 1;
        }
        (memories, pages)
    }

    /// Packs `(class, pos)` into a unique `u64` lookup key for O(1) lent-block indexing.
    fn lent_block_key(class: u8, pos: u32) -> (k: u64)
        ensures
            k == (((class as u64) << 32u64) | (pos as u64)),
    {
        ((class as u64) << 32u64) | (pos as u64)
    }

    /// Indexes a lent-blocks slice by `(class, pos)` into an O(1) [`DenseMap`] preserving first-hit
    /// semantics and live-block membership.
    fn index_lent_blocks(
        reads: &Vec<LentBlock>,
        Ghost(blocks): Ghost<Seq<Option<super::Block>>>,
    ) -> (index: crate::collections::DenseMap<u64, (BlockId, bool)>)
        requires
            forall|i: int| 0 <= i < reads@.len() ==> (
                (#[trigger] reads@[i].2 as int) < blocks.len()
                && blocks[reads@[i].2 as int].is_some()
            ),
        ensures
            index.wf(),
            reads_index_live(index, blocks),
    {
        let mut index: crate::collections::DenseMap<u64, (BlockId, bool)> =
            crate::collections::DenseMap::new();
        let mut i: usize = 0;
        while i < reads.len()
            invariant
                0 <= i <= reads@.len(),
                index.wf(),
                forall|j: int| 0 <= j < reads@.len() ==> (
                    (#[trigger] reads@[j].2 as int) < blocks.len()
                    && blocks[reads@[j].2 as int].is_some()
                ),
                forall|k: u64|
                    #[trigger] index.dom_spec().contains(k) ==> (
                        (index.map_view()[k].0 as int) < blocks.len()
                        && blocks[index.map_view()[k].0 as int].is_some()
                    ),
            decreases reads@.len() - i,
        {
            let key = Self::lent_block_key(reads[i].0, reads[i].1);
            if !index.contains_key(&key) {
                let ghost before = index.map_view();
                let val = (reads[i].2, reads[i].3);
                let _ = index.insert(key, val);
                proof {
                    assert forall|k: u64| #[trigger] index.dom_spec().contains(k) implies (
                        (index.map_view()[k].0 as int) < blocks.len()
                        && blocks[index.map_view()[k].0 as int].is_some()
                    ) by {
                        if k == key {
                            assert(reads@[i as int].2 == val.0);
                        } else {
                            assert(before.dom().contains(k));
                        }
                    };
                }
            }
            i = i + 1;
        }
        proof {
            reveal(reads_index_live);
        }
        index
    }

    /// The request positions one block of class `class` of session `client` covers
    /// ([`crate::storage::Class::positions`]); one for a class the session does not state, whose
    /// blocks then pair by their position in the table alone.
    fn block_positions(&self, client: ClientId, class: u8) -> (n: u32)
        requires
            self.inv(),
        ensures
            n >= 1,
    {
        match self.topology.class(client, class) {
            Ok(found) => found.positions(),
            Err(_) => 1,
        }
    }

    /// The lent blocks of class `class` an importing block reads: the lender's blocks
    /// `first..=last` that hold the positions the importing block covers
    /// ([`crate::storage::covering`]), in position order, each with whether it is shareable.
    ///
    /// The lender's blocks of the class end before `end`. A block at or past `end` holds no
    /// position of the request, so the importing block's positions there are past the request's
    /// last one and nothing is read for them; a block missing before `end` is a gap the
    /// importing block cannot be filled across, and gives `None`, as does a range holding no lent
    /// block at all. A running owner's committed blocks pass `u64::MAX`: a block it has not
    /// committed is one it still writes, which no copy may read.
    fn lent_reads(
        reads_index: &crate::collections::DenseMap<u64, (BlockId, bool)>,
        class: u8,
        (first, last): (u64, u64),
        end: u64,
        Ghost(blocks): Ghost<Seq<Option<super::Block>>>,
    ) -> (res: Option<Vec<(BlockId, bool)>>)
        requires
            reads_index.wf(),
            reads_index_live(*reads_index, blocks),
        ensures
            match res {
                Some(found) => {
                    &&& found@.len() > 0
                    &&& forall|i: int| 0 <= i < found@.len() ==> (
                        (#[trigger] found@[i].0 as int) < blocks.len()
                        && blocks[found@[i].0 as int].is_some()
                    )
                },
                None => true,
            },
    {
        let mut found: Vec<(BlockId, bool)> = Vec::new();
        let mut q = first;
        while q <= last
            invariant
                reads_index.wf(),
                reads_index_live(*reads_index, blocks),
                forall|i: int| 0 <= i < found@.len() ==> (
                    (#[trigger] found@[i].0 as int) < blocks.len()
                    && blocks[found@[i].0 as int].is_some()
                ),
            decreases last - q,
        {
            // No table holds a position beyond `u32::MAX`, so such a block is never lent.
            let lent = if q <= u32::MAX as u64 {
                let key = Self::lent_block_key(class, q as u32);
                match reads_index.get(&key) {
                    Some(&(read_id, shared)) => {
                        proof {
                            reveal(reads_index_live);
                            assert(reads_index.dom_spec().contains(key));
                            assert(reads_index.map_view()[key].0 == read_id);
                        }
                        Some((read_id, shared))
                    },
                    None => None,
                }
            } else {
                None
            };
            match lent {
                Some(read) => found.push(read),
                None => {
                    if q >= end {
                        break;
                    }
                    return None;
                },
            }
            if q == last {
                break;
            }
            q = q + 1;
        }
        if found.len() == 0 {
            None
        } else {
            Some(found)
        }
    }

    /// Retains every lent block in `reads` for the copy that reads them, and gives their ids in
    /// the order given: each is held once more, as [`Self::retain_block`] holds one.
    fn retain_reads(&mut self, reads: &Vec<(BlockId, bool)>) -> (ids: Vec<BlockId>)
        requires
            old(self).inv(),
            forall|i: int| 0 <= i < reads@.len() ==> (
                (#[trigger] reads@[i].0 as int) < old(self).store.blocks@.len()
                && old(self).store.blocks@[reads@[i].0 as int].is_some()
            ),
        ensures
            final(self).inv(),
            final(self).handoffs.lends == old(self).handoffs.lends,
            super::keeps_outputs(*old(self), *final(self)),
            final(self).workload.now == old(self).workload.now,
            final(self).topology.regions@ == old(self).topology.regions@,
            final(self).workload.groups == old(self).workload.groups,
            final(self).store.cache == old(self).store.cache,
            final(self).workload.owners == old(self).workload.owners,
            final(self).workload.copies == old(self).workload.copies,
            final(self).topology.sessions == old(self).topology.sessions,
            final(self).handoffs.imports == old(self).handoffs.imports,
            final(self).handoffs.imported_sources == old(self).handoffs.imported_sources,
            final(self).handoffs.borrows == old(self).handoffs.borrows,
            final(self).paging.placing == old(self).paging.placing,
            final(self)._ghost_priv@ == old(self)._ghost_priv@,
            final(self)._ghost_commit@ == old(self)._ghost_commit@,
            final(self).store.blocks@.len() == old(self).store.blocks@.len(),
            forall|b: int| 0 <= b < final(self).store.blocks@.len() ==> {
                &&& final(self).store.blocks@[b].is_some() == old(self).store.blocks@[b].is_some()
                &&& (old(self).store.blocks@[b].is_some() ==> {
                    &&& final(self).store.blocks@[b].unwrap().valid == old(self).store.blocks@[b].unwrap().valid
                    &&& final(self).store.blocks@[b].unwrap().runs@ == old(self).store.blocks@[b].unwrap().runs@
                    &&& final(self).store.blocks@[b].unwrap().paged == old(self).store.blocks@[b].unwrap().paged
                })
            },
            ids@.len() == reads@.len(),
            forall|i: int| 0 <= i < ids@.len() ==> #[trigger] ids@[i] == reads@[i].0,
            forall|b: BlockId| #[trigger] held_at(final(self)._ghost_held@, b)
                == held_at(old(self)._ghost_held@, b) + bid_seq_count(ids@, b),
    {
        let mut ids: Vec<BlockId> = Vec::with_capacity(reads.len());
        let mut i: usize = 0;
        while i < reads.len()
            invariant
                self.inv(),
                self.handoffs.lends == old(self).handoffs.lends,
                super::keeps_outputs(*old(self), *self),
                self.workload.now == old(self).workload.now,
                self.topology.regions@ == old(self).topology.regions@,
                self.workload.groups == old(self).workload.groups,
                self.store.cache == old(self).store.cache,
                self.workload.owners == old(self).workload.owners,
                self.workload.copies == old(self).workload.copies,
                self.topology.sessions == old(self).topology.sessions,
                self.handoffs.imports == old(self).handoffs.imports,
                self.handoffs.imported_sources == old(self).handoffs.imported_sources,
                self.handoffs.borrows == old(self).handoffs.borrows,
                self.paging.placing == old(self).paging.placing,
                self.topology.sessions == old(self).topology.sessions,
                self._ghost_priv@ == old(self)._ghost_priv@,
                self._ghost_commit@ == old(self)._ghost_commit@,
                self.store.blocks@.len() == old(self).store.blocks@.len(),
                forall|b: int| 0 <= b < self.store.blocks@.len() ==> {
                    &&& self.store.blocks@[b].is_some() == old(self).store.blocks@[b].is_some()
                    &&& (old(self).store.blocks@[b].is_some() ==> {
                        &&& self.store.blocks@[b].unwrap().valid == old(self).store.blocks@[b].unwrap().valid
                        &&& self.store.blocks@[b].unwrap().runs@ == old(self).store.blocks@[b].unwrap().runs@
                        &&& self.store.blocks@[b].unwrap().paged == old(self).store.blocks@[b].unwrap().paged
                    })
                },
                forall|j: int| 0 <= j < reads@.len() ==> (
                    (#[trigger] reads@[j].0 as int) < old(self).store.blocks@.len()
                    && old(self).store.blocks@[reads@[j].0 as int].is_some()
                ),
                0 <= i <= reads@.len(),
                ids@.len() == i,
                forall|j: int| 0 <= j < ids@.len() ==> #[trigger] ids@[j] == reads@[j].0,
                forall|b: BlockId| #[trigger] held_at(self._ghost_held@, b)
                    == held_at(old(self)._ghost_held@, b) + bid_seq_count(ids@, b),
            decreases reads@.len() - i,
        {
            let id = reads[i].0;
            let ghost pre_ids = ids@;
            let ghost pre_held = self._ghost_held@;
            proof {
                assert((id as int) < old(self).store.blocks@.len() && old(self).store.blocks@[id as int].is_some());
            }
            self.retain_block(id);
            ids.push(id);
            proof {
                assert forall|b: BlockId| #[trigger] held_at(self._ghost_held@, b)
                    == held_at(old(self)._ghost_held@, b) + bid_seq_count(ids@, b)
                by {
                    lemma_seq_sum_push(pre_ids, id, f_bid_count(b));
                    assert(held_at(self._ghost_held@, b) == held_at(held_inc(pre_held, id, 1), b));
                };
            }
            i = i + 1;
        }
        ids
    }

    /// Zero-copy fast path for `import`: every requested position already has an entry in
    /// `self.handoffs.imported_sources` for `client`, so mount each block directly as `Held::Shared`.
    fn mount_reused_import(
        &mut self,
        client: ClientId,
        owner: OwnerId,
        slots: &Vec<ImportSlot>,
    ) -> (res: (Vec<(u8, u32)>, Vec<crate::storage::Page>))
        requires
            old(self).inv(),
            forall|j: int| 0 <= j < slots@.len() ==> match #[trigger] slots@[j].3 {
                Some(t) => t.client == client,
                None => true,
            },
        ensures
            final(self).inv(),
            held_eq(final(self)._ghost_held@, old(self)._ghost_held@),
            held_eq(final(self)._ghost_priv@, old(self)._ghost_priv@),
            final(self)._ghost_commit@ == old(self)._ghost_commit@,
            super::keeps_outputs(*old(self), *final(self)),
            final(self).workload.now == old(self).workload.now,
            final(self).topology.regions@.len() == old(self).topology.regions@.len(),
            final(self).workload.owners.dom_spec() =~= old(self).workload.owners.dom_spec(),
            final(self).topology.sessions == old(self).topology.sessions,
            super::reclaim_frame(*old(self), *final(self)),
    {
        let mut blocks: Vec<(u8, u32)> = Vec::new();
        let mut runs: Vec<crate::storage::Page> = Vec::new();
        let mut si: usize = 0;
        while si < slots.len()
            invariant
                self.inv(),
                held_eq(self._ghost_held@, old(self)._ghost_held@),
                held_eq(self._ghost_priv@, old(self)._ghost_priv@),
                self._ghost_commit@ == old(self)._ghost_commit@,
                super::keeps_outputs(*old(self), *self),
                super::reclaim_frame(*old(self), *self),
                self.workload.owners.dom_spec() =~= old(self).workload.owners.dom_spec(),
                self.workload.now == old(self).workload.now,
                self.topology.regions@.len() == old(self).topology.regions@.len(),
                self.topology.sessions == old(self).topology.sessions,
                0 <= si <= slots@.len(),
                forall|j: int| 0 <= j < slots@.len() ==> match #[trigger] slots@[j].3 {
                    Some(t) => t.client == client,
                    None => true,
                },
            decreases slots@.len() - si,
        {
            let (class, at, copy_idx, source_opt) = slots[si];
            if copy_idx.is_none() {
                if let Some(key) = source_opt {
                    if let Some(iidx) = self.handoffs.imported_sources_find(&key) {
                        let dst_bid = *self.handoffs.imported_sources.val_at(iidx);
                        proof {
                            reveal(super::imported_sources_wf);
                            assert((dst_bid as int) < self.store.blocks@.len()
                                && self.store.blocks@[dst_bid as int].is_some());
                        }
                        let stated = self.block_stated(dst_bid);
                        let mut pi: usize = 0;
                        while pi < stated.len()
                            invariant
                                0 <= pi <= stated@.len(),
                            decreases stated@.len() - pi,
                        {
                            runs.push(stated[pi]);
                            pi = pi + 1;
                        }
                        if stated.len() > 0 {
                            blocks.push((class, at));
                        }
                        if let Some(oi) = self.workload.owners_find(client, owner) {
                            if (class as usize) < self.workload.owners.val_at(oi).tables.len()
                                && self.may_name(client, owner, dst_bid)
                            {
                                self.retain_block(dst_bid);
                                proof {
                                    self.workload.owners.lemma_map_view_at(oi as int);
                                    assert(self.workload.owners.keys_spec()[oi as int].0 == client);
                                    assert(self.handoffs.imported_sources.dom_spec().contains(key));
                                    assert(self.handoffs.imported_sources.map_view()[key] == dst_bid);
                                    assert(key.client == client);
                                }
                                if let Some(prev) =
                                    self.owner_table_insert(oi, class, at, Held::Shared(dst_bid))
                                {
                                    if prev.is_private() {
                                        self.disown_block(prev.block_id());
                                    }
                                    self.reclaim(prev.block_id());
                                }
                            }
                        }
                    }
                }
            }
            si = si + 1;
        }
        (blocks, runs)
    }

    /// See [`crate::storage::Request::Import`]. R1: every position named is free, all or
    /// none take blocks, and the owner takes no other request until the task ends. A lender of
    /// this pool (`lender.endpoint` absent) must have its lend standing or transferred to the
    /// importing session ([`Self::transfer_lend`]), or the import fails at once; its blocks that
    /// hold the positions of each block named ([`Self::lent_reads`]) are what the task reads, and
    /// holds (R9). A block some of whose positions no lent block holds fails the import at once.
    ///
    /// When `follow` is `true`, registers a streaming follow ([`Follow`]) that incrementally
    /// copies committed blocks as the lender produces them and completes each landed batch with
    /// [`Completion::Followed`].
    #[verifier::spinoff_prover]
    pub(crate) fn import(
        &mut self,
        queue: QueueId,
        request: RequestId,
        owner: OwnerId,
        tables: &[(u8, u32, u32)],
        (lender, follow, transport): (Lender, bool, TransportCode),
    ) -> (res: Taken)
        requires
            old(self).inv(),
            !old(self).workload.copies.dom_spec().contains((queue, request)),
        ensures
            final(self).inv(),
            held_eq(final(self)._ghost_held@, old(self)._ghost_held@),
            held_eq(final(self)._ghost_priv@, old(self)._ghost_priv@),
            held_eq(final(self)._ghost_commit@, old(self)._ghost_commit@),
            super::keeps_outputs(*old(self), *final(self)),
            final(self).workload.now == old(self).workload.now,
            final(self).topology.regions@.len() == old(self).topology.regions@.len(),
    {
        let client = queue.0;
        let group = match self.workload.settled(client, owner) {
            Ok(idx) => self.workload.owners.val_at(idx).group,
            Err(c) => return Err(c),
        };
        // A lend whose swap to host memory runs is read once its copies landed: the pages the
        // lend names change when they do.
        if lender.endpoint.is_none() && self.swapping(lender.session, lender.owner) {
            return Err(Cause::Copy);
        }
        let memory = self.memory(client, group);
        proof {
            assert forall|b: BlockId|
                #[trigger] held_at(old(self)._ghost_priv@, b) <= held_at(old(self)._ghost_held@, b)
            by {
                assert(block_roles_ok_fields(
                    old(self).store.cache.vals_spec(),
                    old(self).workload.owners.vals_spec(),
                    old(self).workload.groups.vals_spec(),
                    old(self).store.holds.vals_spec(),
                    old(self).workload.copies.vals_spec(),
                    old(self).handoffs.imported_sources.vals_spec(),
                    old(self)._ghost_held@,
                    old(self)._ghost_priv@,
                    old(self)._ghost_commit@,
                    b,
                ));
            };
            assert forall|b: BlockId|
                #[trigger] held_at(old(self)._ghost_commit@, b) <= held_at(old(self)._ghost_held@, b)
            by {
                assert(block_roles_ok_fields(
                    old(self).store.cache.vals_spec(),
                    old(self).workload.owners.vals_spec(),
                    old(self).workload.groups.vals_spec(),
                    old(self).store.holds.vals_spec(),
                    old(self).workload.copies.vals_spec(),
                    old(self).handoffs.imported_sources.vals_spec(),
                    old(self)._ghost_held@,
                    old(self)._ghost_priv@,
                    old(self)._ghost_commit@,
                    b,
                ));
            };
        }

        // Each table's blocks: its class's size and its one region, with room for them all.
        let mut wanted: Vec<(u8, u32, u32, u8, u32)> = Vec::with_capacity(tables.len());
        let mut ti: usize = 0;
        while ti < tables.len()
            invariant
                self.inv(),
                self._ghost_held@ == old(self)._ghost_held@,
                self._ghost_priv@ == old(self)._ghost_priv@,
                self._ghost_commit@ == old(self)._ghost_commit@,
                self.workload.copies == old(self).workload.copies,
                self.workload.groups == old(self).workload.groups,
                self.store.blocks@ == old(self).store.blocks@,
                super::keeps_outputs(*old(self), *self),
                0 <= ti <= tables@.len(),
                wanted@.len() == ti,
                self.workload.groups.dom_spec().contains((client, group)) ==> memory.0 != 0,
                ti > 0 ==> memory.0 != 0,
            decreases tables@.len() - ti,
        {
            let (class, at, count) = tables[ti];
            let size = match self.topology.class(client, class) {
                Ok(c) => c.units,
                Err(cause) => return Err(cause),
            };
            if size == 0 && !self.paged_class(client, class) {
                return Err(Cause::Size);
            }
            if count == 0 || !self.free_positions(client, owner, class, at, count) {
                return Err(Cause::Position);
            }
            let region = match self.workload.region(client, group, class) {
                Ok(r) => r,
                Err(cause) => return Err(cause),
            };
            proof {
                assert(self.workload.groups.dom_spec().contains((client, group)));
                assert(memory.0 != 0);
            }
            wanted.push((class, at, count, region, size));
            ti = ti + 1;
        }

        if follow {
            let mut remaining: Vec<(u8, u32, u32)> = Vec::with_capacity(tables.len());
            let mut ri: usize = 0;
            while ri < tables.len()
                invariant
                    0 <= ri <= tables@.len(),
                decreases tables@.len() - ri,
            {
                remaining.push(tables[ri]);
                ri = ri + 1;
            }
            if remaining.len() == 0 {
                return Ok(Some(Completion::Followed {
                    blocks: Vec::new(),
                    pages: Vec::new(),
                    done: true,
                }));
            }
            if lender.endpoint.is_none() {
                if self.committed_blocks(lender.session, lender.owner).is_none() {
                    return Ok(Some(Completion::Followed {
                        blocks: Vec::new(),
                        pages: Vec::new(),
                        done: true,
                    }));
                }
                let task = (queue, request);
                self.follows_insert(
                    task,
                    Follow {
                        owner,
                        lender,
                        transport,
                        remaining,
                        remote_ready: Vec::new(),
                        in_flight: false,
                        closing: false,
                    },
                );
                self.advance_follow(task);
                return Ok(None);
            } else {
                let task = (queue, request);
                let ask_lender = clone_lender(&lender);
                self.follows_insert(
                    task,
                    Follow {
                        owner,
                        lender,
                        transport,
                        remaining,
                        remote_ready: Vec::new(),
                        in_flight: false,
                        closing: false,
                    },
                );
                self.outbox.asked.push_back(super::machine::Output::FollowRemote {
                    queue,
                    request,
                    lender: ask_lender,
                });
                return Ok(None);
            }
        }

        // Zero-copy lend-return import (`follow == false`, `tables` empty): every position was
        // already mounted locally (for example by a streaming follower or in-place `Take`), so
        // no bytes copy, yet the standing lend still returns immediately (same-host `give_back`
        // or cross-host empty-page `Import` task issuing `Request::Return`).
        if wanted.len() == 0 {
            if lender.endpoint.is_none() {
                // A lend transferred to this importer ends alike: its blocks are released.
                let _ = self.return_lend(lender.session, lender.owner);
                return Ok(Some(Completion::Imported { pages: Vec::new() }));
            }
            return self.start_empty_remote_import(queue, request, owner, lender, transport);
        }

        // A lender of this pool lends the blocks the copies read, or, running, reads none but
        // its shared ones: an update's target copies a running request's committed blocks while
        // its predecessor still computes the request.
        let mut reads_index: crate::collections::DenseMap<u64, (BlockId, bool)> =
            crate::collections::DenseMap::new();
        proof {
            reveal(reads_index_live);
        }
        let mut live = false;
        // Where a standing lend's blocks of each wanted class end; none for a running owner's
        // committed blocks, whose every block an importing block covers must be committed.
        let mut ends: Vec<(u8, u64)> = Vec::new();
        if lender.endpoint.is_none() {
            // A lend transferred to this importer ([`Self::transfer_lend`]) is read from the
            // blocks its session holds for it, by the lender's name the importer keeps using.
            let lent = match self.lent_blocks(lender.session, lender.owner) {
                Some((_, blocks)) => blocks,
                None => match self.transferred_blocks(client, lender.session, lender.owner) {
                    Some(blocks) => blocks,
                    None => match self.committed_blocks(lender.session, lender.owner) {
                        Some((_, blocks)) => {
                            live = true;
                            blocks
                        }
                        None => return Ok(Some(Completion::Failed)),
                    },
                },
            };
            reads_index = Self::index_lent_blocks(&lent, Ghost(old(self).store.blocks@));
            if !live {
                ends = lent_ends(&lent, wanted.as_slice());
            }
            // Each importing block reads the lent blocks that hold its positions: the lender's
            // block at its own position when both sides' blocks cover as many positions, half
            // of one or several of them when they differ. An importing block some of whose
            // positions no lent block holds is not imported.
            let mut wi: usize = 0;
            while wi < wanted.len()
                invariant
                    self.inv(),
                    reads_index.wf(),
                    reads_index_live(reads_index, old(self).store.blocks@),
                    self._ghost_held@ == old(self)._ghost_held@,
                    self._ghost_priv@ == old(self)._ghost_priv@,
                    self._ghost_commit@ == old(self)._ghost_commit@,
                    self.workload.copies == old(self).workload.copies,
                    self.store.blocks@ == old(self).store.blocks@,
                    super::keeps_outputs(*old(self), *self),
                    self.workload.now == old(self).workload.now,
                    self.topology.regions@.len() == old(self).topology.regions@.len(),
                    0 <= wi <= wanted@.len(),
                decreases wanted@.len() - wi,
            {
                let (class, at, count, _, _) = wanted[wi];
                let own = self.block_positions(client, class);
                let lends = self.lender_positions(client, &lender, class);
                let end = end_of(ends.as_slice(), class);
                let mut offset: u32 = 0;
                while offset < count
                    invariant
                        self.inv(),
                        reads_index.wf(),
                        reads_index_live(reads_index, old(self).store.blocks@),
                        self._ghost_held@ == old(self)._ghost_held@,
                        self._ghost_priv@ == old(self)._ghost_priv@,
                        self._ghost_commit@ == old(self)._ghost_commit@,
                        self.workload.copies == old(self).workload.copies,
                        self.store.blocks@ == old(self).store.blocks@,
                        super::keeps_outputs(*old(self), *self),
                        self.workload.now == old(self).workload.now,
                        self.topology.regions@.len() == old(self).topology.regions@.len(),
                        0 <= offset <= count,
                    decreases count - offset,
                {
                    let pos = sat_add_u32(at, offset);
                    let covered = crate::storage::covering(pos, own, lends);
                    if Self::lent_reads(&reads_index, class, covered, end, Ghost(old(self).store.blocks@))
                        .is_none()
                    {
                        return Ok(Some(Completion::Failed));
                    }
                    offset = offset + 1;
                }
                wi = wi + 1;
            }
        }

        let lender_session = lender.session;
        let lender_owner = lender.owner;
        let lender_local = lender.endpoint.is_none();
        match self.launch_import_batch(
            queue,
            request,
            (owner, group, memory),
            wanted.as_slice(),
            (lender, false, transport, live),
            (&reads_index, ends.as_slice()),
        ) {
            BatchLaunch::Reused(_, runs) => {
                if !live && lender_local {
                    let _ = self.return_lend(lender_session, lender_owner);
                }
                Ok(Some(Completion::Imported { pages: runs }))
            }
            BatchLaunch::Shortage => Ok(Some(Completion::Shortage {
                owner: Some(owner),
                rollback_pages: Vec::new(),
            })),
            BatchLaunch::Started => Ok(None),
        }
    }

    /// Registers a zero-page remote `Import` task whose sole work on the main loop is returning
    /// the remote host's standing lend (`Request::Return`) after streaming follow already copied
    /// every block of the prompt.
    #[verifier::spinoff_prover]
    fn start_empty_remote_import(
        &mut self,
        queue: QueueId,
        request: RequestId,
        owner: OwnerId,
        lender: Lender,
        transport: TransportCode,
    ) -> (res: Taken)
        requires
            old(self).inv(),
            !old(self).workload.copies.dom_spec().contains((queue, request)),
        ensures
            final(self).inv(),
            held_eq(final(self)._ghost_held@, old(self)._ghost_held@),
            held_eq(final(self)._ghost_priv@, old(self)._ghost_priv@),
            held_eq(final(self)._ghost_commit@, old(self)._ghost_commit@),
            super::keeps_outputs(*old(self), *final(self)),
            final(self).workload.now == old(self).workload.now,
            final(self).topology.regions@.len() == old(self).topology.regions@.len(),
    {
        let client = queue.0;
        if let Some(oidx) = self.workload.owners_find(client, owner) {
            self.owner_set_moving(oidx, true);
        }
        let task = (queue, request);
        let copies: Vec<Copy> = Vec::new();
        proof {
            assert forall|b: BlockId|
                #[trigger] copy_list_refs(copies@, b) == 0
                && copy_list_priv_write_refs(copies@, b) == 0
                && super::copy_list_slot_write_refs(copies@, b) == 0
                && super::copy_list_worker_read_refs(copies@, b) == 0
                && super::copy_list_put_write_refs(copies@, b) == 0
                && super::copy_list_fill_write_refs(copies@, b) == 0
            by {
                crate::collections::lemma_seq_sum_zero(copies@, f_copy_refs(b));
                crate::collections::lemma_seq_sum_zero(copies@, f_copy_priv_write_refs(b));
                crate::collections::lemma_seq_sum_zero(copies@, super::f_copy_slot_write_refs(b));
                crate::collections::lemma_seq_sum_zero(copies@, super::f_copy_worker_read_refs(b));
                crate::collections::lemma_seq_sum_zero(copies@, super::f_copy_put_write_refs(b));
                crate::collections::lemma_seq_sum_zero(copies@, super::f_copy_fill_write_refs(b));
            };
            assert forall|b: BlockId|
                #[trigger] (held_at(self._ghost_priv@, b) - copy_list_priv_write_refs(copies@, b))
                    + copy_list_refs(copies@, b)
                    <= held_at(self._ghost_held@, b)
            by {
                assert(super::block_roles_ok_fields(
                    self.store.cache.vals_spec(),
                    self.workload.owners.vals_spec(),
                    self.workload.groups.vals_spec(),
                    self.store.holds.vals_spec(),
                    self.workload.copies.vals_spec(),
                    self.handoffs.imported_sources.vals_spec(),
                    self._ghost_held@,
                    self._ghost_priv@,
                    self._ghost_commit@,
                    b,
                ));
            };
            assert forall|b: BlockId|
                #[trigger] held_at(self._ghost_commit@, b) + copy_list_refs(copies@, b)
                    <= held_at(self._ghost_held@, b)
            by {
                assert(super::block_roles_ok_fields(
                    self.store.cache.vals_spec(),
                    self.workload.owners.vals_spec(),
                    self.workload.groups.vals_spec(),
                    self.store.holds.vals_spec(),
                    self.workload.copies.vals_spec(),
                    self.handoffs.imported_sources.vals_spec(),
                    self._ghost_held@,
                    self._ghost_priv@,
                    self._ghost_commit@,
                    b,
                ));
            };
        }
        self.hold_copies(task, copies);
        self.imports_insert(
            task,
            Import {
                owner,
                lender,
                follow: false,
                transport,
                live: false,
                slots: Vec::new(),
            },
        );
        self.responses_insert(task, Vec::new());
        self.begin_span(task);
        self.outbox.started.push_back(task);
        Ok(None)
    }

    /// Allocates destination blocks and registers one import copy batch (`workload.copies` +
    /// `handoffs.imports`) — or mounts zero-copy reused blocks from `imported_sources` — for both
    /// one-shot `Import` (`follow == false`) and streaming `Follow` batches (`follow == true`).
    #[verifier::spinoff_prover]
    fn launch_import_batch(
        &mut self,
        queue: QueueId,
        request: RequestId,
        (owner, group, memory): (OwnerId, GroupId, super::Memories),
        wanted: &[(u8, u32, u32, u8, u32)],
        (lender, follow, transport, live): (Lender, bool, TransportCode, bool),
        (reads_index, ends): (&LentIndex, &[(u8, u64)]),
    ) -> (res: BatchLaunch)
        requires
            old(self).inv(),
            !old(self).workload.copies.dom_spec().contains((queue, request)),
            reads_index.wf(),
            reads_index_live(*reads_index, old(self).store.blocks@),
            wanted@.len() > 0 ==> memory.0 != 0,
        ensures
            final(self).inv(),
            held_eq(final(self)._ghost_held@, old(self)._ghost_held@),
            held_eq(final(self)._ghost_priv@, old(self)._ghost_priv@),
            held_eq(final(self)._ghost_commit@, old(self)._ghost_commit@),
            super::keeps_outputs(*old(self), *final(self)),
            final(self).workload.now == old(self).workload.now,
            final(self).topology.regions@.len() == old(self).topology.regions@.len(),
            final(self).workload.owners.dom_spec() =~= old(self).workload.owners.dom_spec(),
            super::borrows_preserved(*old(self), *final(self)),
            super::live_copies_preserved(*old(self), *final(self)),
            final(self).topology.sessions == old(self).topology.sessions,
            forall|t: (QueueId, RequestId)|
                t != (queue, request)
                    && #[trigger] super::task_is_placing(final(self).paging.placing, t)
                    ==> super::task_is_placing(old(self).paging.placing, t),
    {
        let client = queue.0;
        proof {
            assert forall|b: BlockId|
                #[trigger] held_at(old(self)._ghost_priv@, b) <= held_at(old(self)._ghost_held@, b)
            by {
                assert(block_roles_ok_fields(
                    old(self).store.cache.vals_spec(),
                    old(self).workload.owners.vals_spec(),
                    old(self).workload.groups.vals_spec(),
                    old(self).store.holds.vals_spec(),
                    old(self).workload.copies.vals_spec(),
                    old(self).handoffs.imported_sources.vals_spec(),
                    old(self)._ghost_held@,
                    old(self)._ghost_priv@,
                    old(self)._ghost_commit@,
                    b,
                ));
            };
            assert forall|b: BlockId|
                #[trigger] held_at(old(self)._ghost_commit@, b) <= held_at(old(self)._ghost_held@, b)
            by {
                assert(block_roles_ok_fields(
                    old(self).store.cache.vals_spec(),
                    old(self).workload.owners.vals_spec(),
                    old(self).workload.groups.vals_spec(),
                    old(self).store.holds.vals_spec(),
                    old(self).workload.copies.vals_spec(),
                    old(self).handoffs.imported_sources.vals_spec(),
                    old(self)._ghost_held@,
                    old(self)._ghost_priv@,
                    old(self)._ghost_commit@,
                    b,
                ));
            };
        }

        // Partition requested positions into session-scoped dedup hits (`copy_index = None`) and
        // misses (`copy_index = Some(ci)`), coalescing consecutive misses into `miss_runs` so only
        // miss blocks are allocated, page-placed, and copied by the Transfer Server.
        let mut slots: Vec<ImportSlot> = Vec::new();
        let mut miss_runs: Vec<(u8, u32, u32, u8, u32)> = Vec::new();
        let mut miss_count: usize = 0;
        let mut swi: usize = 0;
        while swi < wanted.len()
            invariant
                self.inv(),
                reads_index.wf(),
                reads_index_live(*reads_index, old(self).store.blocks@),
                self._ghost_held@ == old(self)._ghost_held@,
                self._ghost_priv@ == old(self)._ghost_priv@,
                self._ghost_commit@ == old(self)._ghost_commit@,
                self.workload.copies == old(self).workload.copies,
                self.workload.groups == old(self).workload.groups,
                self.handoffs.borrows == old(self).handoffs.borrows,
                self.paging.placing == old(self).paging.placing,
                self.topology.sessions == old(self).topology.sessions,
                self.topology.classes == old(self).topology.classes,
                self.topology.sessions == old(self).topology.sessions,
                self.store.blocks@ == old(self).store.blocks@,
                super::keeps_outputs(*old(self), *self),
                self.workload.now == old(self).workload.now,
                self.topology.regions@.len() == old(self).topology.regions@.len(),
                self.workload.owners.dom_spec() =~= old(self).workload.owners.dom_spec(),
                wanted@.len() > 0 ==> memory.0 != 0,
                miss_runs@.len() > 0 ==> memory.0 != 0,
                0 <= swi <= wanted@.len(),
                forall|j: int| 0 <= j < slots@.len() ==> match #[trigger] slots@[j].3 {
                    Some(t) => t.client == client,
                    None => true,
                },
            decreases wanted@.len() - swi,
        {
            let (class, at, count, region, size) = wanted[swi];
            // Session-scoped cross-layout dedup applies only to cross-session imports whose class
            // representation (`tensors`, `encoding`) differs from the lender's (e.g., TP4 <-> TP2,
            // TP4 <-> TP8, BF16 <-> E4M3). Same-representation cross-session imports (same-host
            // P/D replicas, same-layout region switches) and same-session group moves (`MoveGroup`)
            // keep `Held::Private` copies so the destination can `Commit` them into `self.store.cache`
            // (and relocate them to `kv_ro` under dual-arena) without leaving un-evictable entries
            // in `imported_sources` on long-lived P/D sessions.
            // A deduplicated source is one lent block standing for one importing block, which
            // holds only when both sides' blocks cover as many positions.
            let cross_repr = if lender.endpoint.is_none() && lender.session != client
                && self.block_positions(client, class) == self.lender_positions(client, &lender, class)
            {
                let wanted_repr = self.topology.representation(client, class);
                let lender_repr = self.lender_representation(client, &lender, class);
                !bytes32_eq(&wanted_repr.0, &lender_repr.0)
                    || !bytes32_eq(&wanted_repr.1, &lender_repr.1)
            } else {
                false
            };
            let mut offset: u32 = 0;
            while offset < count
                invariant
                    self.inv(),
                    reads_index.wf(),
                    reads_index_live(*reads_index, old(self).store.blocks@),
                    self._ghost_held@ == old(self)._ghost_held@,
                    self._ghost_priv@ == old(self)._ghost_priv@,
                    self._ghost_commit@ == old(self)._ghost_commit@,
                    self.workload.copies == old(self).workload.copies,
                    self.workload.groups == old(self).workload.groups,
                    self.handoffs.borrows == old(self).handoffs.borrows,
                    self.paging.placing == old(self).paging.placing,
                self.topology.sessions == old(self).topology.sessions,
                    self.topology.classes == old(self).topology.classes,
                self.topology.sessions == old(self).topology.sessions,
                    self.store.blocks@ == old(self).store.blocks@,
                    super::keeps_outputs(*old(self), *self),
                    self.workload.now == old(self).workload.now,
                    self.topology.regions@.len() == old(self).topology.regions@.len(),
                    self.workload.owners.dom_spec() =~= old(self).workload.owners.dom_spec(),
                    swi < wanted@.len(),
                    wanted@.len() > 0 ==> memory.0 != 0,
                    miss_runs@.len() > 0 ==> memory.0 != 0,
                    0 <= offset <= count,
                    forall|j: int| 0 <= j < slots@.len() ==> match #[trigger] slots@[j].3 {
                        Some(t) => t.client == client,
                        None => true,
                    },
                decreases count - offset,
            {
                let pos = sat_add_u32(at, offset);
                let dedup_key: Option<ImportSourceKey> = if cross_repr {
                    let rkey = Self::lent_block_key(class, pos);
                    match reads_index.get(&rkey) {
                        Some(&(src_bid, true)) => {
                            let src_uid = self.store.uid(src_bid);
                            if src_uid != 0 {
                                Some(ImportSourceKey {
                                    client,
                                    group,
                                    class,
                                    source_client: lender.session,
                                    source_uid: src_uid,
                                })
                            } else {
                                None
                            }
                        }
                        _ => None,
                    }
                } else {
                    None
                };
                let hit = match dedup_key {
                    Some(key) => self.handoffs.imported_sources_find(&key).is_some(),
                    None => false,
                };
                if hit {
                    if let Some(key) = dedup_key {
                        slots.push((class, pos, None, Some(key)));
                    }
                } else {
                    let copy_index = miss_count;
                    if miss_count < usize::MAX {
                        miss_count = miss_count + 1;
                    }
                    slots.push((class, pos, Some(copy_index), dedup_key));
                    let mlen = miss_runs.len();
                    let coalesced = if mlen > 0 {
                        let (c0, a0, n0, r0, s0) = miss_runs[mlen - 1];
                        if c0 == class
                            && r0 == region
                            && s0 == size
                            && (a0 as u64) + (n0 as u64) == (pos as u64)
                            && n0 < u32::MAX
                        {
                            miss_runs.set(mlen - 1, (c0, a0, n0 + 1, r0, s0));
                            true
                        } else {
                            false
                        }
                    } else {
                        false
                    };
                    if !coalesced {
                        miss_runs.push((class, pos, 1, region, size));
                    }
                }
                offset = offset + 1;
            }
            swi = swi + 1;
        }

        // Fast path: every requested position hit `imported_sources` — zero allocations, zero
        // Transfer Server copies. Mount all blocks directly as `Held::Shared`.
        if !slots.is_empty() && miss_runs.is_empty() {
            let (blocks, runs) = self.mount_reused_import(client, owner, &slots);
            proof {
                super::lemma_reclaim_frame_preserves(*old(self), *self);
            }
            return BatchLaunch::Reused(blocks, runs);
        }

        // All or none: every region has room for all miss classes' block sizes simultaneously
        // before any is taken (sorted by region id for determinism matching `BTreeMap`).
        // A class of a region takes units of the region now, as long as its free runs hold them;
        // a context class's blocks are pages its group's allocator places, and the import's task
        // starts once every one of them is placed.
        let mut taken: Vec<Vec<BlockId>> = Vec::with_capacity(miss_runs.len());
        let mut wi: usize = 0;
        while wi < miss_runs.len()
            invariant
                old(self).inv(),
                self.inv(),
                self.workload.copies == old(self).workload.copies,
                self.workload.groups == old(self).workload.groups,
                self.handoffs.borrows == old(self).handoffs.borrows,
                self.paging.placing == old(self).paging.placing,
                self.topology.sessions == old(self).topology.sessions,
                self._ghost_commit@ == old(self)._ghost_commit@,
                forall|b: BlockId| #[trigger] held_at(old(self)._ghost_priv@, b) <= held_at(old(self)._ghost_held@, b),
                forall|b: BlockId| #[trigger] held_at(old(self)._ghost_commit@, b) <= held_at(old(self)._ghost_held@, b),
                miss_runs@.len() > 0 ==> memory.0 != 0,
                self.store.blocks@.len() >= old(self).store.blocks@.len(),
                forall|b: int| 0 <= b < old(self).store.blocks@.len() && (#[trigger] old(self).store.blocks@[b]).is_some()
                    ==> self.store.blocks@[b].is_some()
                        && self.store.blocks@[b].unwrap().runs@ == old(self).store.blocks@[b].unwrap().runs@,
                super::keeps_outputs(*old(self), *self),
                self.workload.now == old(self).workload.now,
                self.topology.regions@.len() == old(self).topology.regions@.len(),
                self.workload.owners.dom_spec() =~= old(self).workload.owners.dom_spec(),
                0 <= wi <= miss_runs@.len(),
                taken@.len() == wi,
                forall|x: int| 0 <= x < wi ==> (#[trigger] taken@[x])@.len() <= miss_runs@[x].2 as nat,
                forall|x: int| 0 <= x < wi && self.paged_class_spec(client, miss_runs@[x].0) ==>
                    (#[trigger] taken@[x])@.len() == 0,
                forall|x: int, j: int| 0 <= x < wi && 0 <= j < (#[trigger] taken@[x])@.len() ==> {
                    let bid = (#[trigger] taken@[x]@[j]);
                    &&& (bid as int) < self.store.blocks@.len()
                    &&& self.store.blocks@[bid as int].is_some()
                    &&& self.store.blocks@[bid as int].unwrap().valid.nonempty_spec()
                    &&& self.store.blocks@[bid as int].unwrap().has_storage_spec()
                },
                forall|b: BlockId| #[trigger] held_at(self._ghost_held@, b)
                    == held_at(old(self)._ghost_held@, b) + seq_sum(taken@, f_vec_bid_refs(b)),
                forall|b: BlockId| #[trigger] held_at(self._ghost_priv@, b)
                    == held_at(old(self)._ghost_priv@, b) + seq_sum(taken@, f_vec_bid_refs(b)),
                self.topology.classes == old(self).topology.classes,
            decreases miss_runs@.len() - wi,
        {
            let ghost pre_taken = taken@;
            let (class, _, count, region, size) = miss_runs[wi];
            let mut allocated: Vec<BlockId> = Vec::new();
            if !self.paged_class(client, class) {
                let encoding = self.topology.representation(client, class);
                allocated = self.obtain((region, None), class, encoding, count, size, Validity::In(memory));
                if allocated.len() < count as usize {
                    // Nothing of the import is held: what was taken goes back.
                    let ghost alloc_v = allocated;
                    let mut gone = taken;
                    gone.push(allocated);
                    proof {
                        assert forall|b: BlockId| #[trigger] held_at(self._ghost_held@, b)
                            == held_at(old(self)._ghost_held@, b) + seq_sum(gone@, f_vec_bid_refs(b))
                        by {
                            lemma_seq_sum_push(pre_taken, alloc_v, f_vec_bid_refs(b));
                        };
                        assert forall|b: BlockId| #[trigger] held_at(self._ghost_priv@, b)
                            == held_at(old(self)._ghost_priv@, b) + seq_sum(gone@, f_vec_bid_refs(b))
                        by {
                            lemma_seq_sum_push(pre_taken, alloc_v, f_vec_bid_refs(b));
                        };
                    }
                    let ghost before_rec = *self;
                    proof {
                        super::lemma_monotone_alloc_preserves(*old(self), before_rec);
                    }
                    self.reclaim_all(gone);
                    self.evict_client_imported_in_region(client, region);
                    proof {
                        super::lemma_reclaim_frame_preserves(before_rec, *self);
                        super::lemma_borrows_preserved_trans(*old(self), before_rec, *self);
                        super::lemma_live_copies_preserved_trans(*old(self), before_rec, *self);
                    }
                    return BatchLaunch::Shortage;
                }
            }
            let ghost alloc_v = allocated;
            taken.push(allocated);
            proof {
                assert forall|b: BlockId| #[trigger] held_at(self._ghost_held@, b)
                    == held_at(old(self)._ghost_held@, b) + seq_sum(taken@, f_vec_bid_refs(b))
                by {
                    lemma_seq_sum_push(pre_taken, alloc_v, f_vec_bid_refs(b));
                };
                assert forall|b: BlockId| #[trigger] held_at(self._ghost_priv@, b)
                    == held_at(old(self)._ghost_priv@, b) + seq_sum(taken@, f_vec_bid_refs(b))
                by {
                    lemma_seq_sum_push(pre_taken, alloc_v, f_vec_bid_refs(b));
                };
            }
            wi = wi + 1;
        }
        let mut effects: Vec<Effect> = Vec::new();
        let mut waits = false;
        let mut wp: usize = 0;
        while wp < miss_runs.len()
            invariant
                old(self).inv(),
                self.inv(),
                self.workload.copies == old(self).workload.copies,
                self.workload.groups == old(self).workload.groups,
                self.handoffs.borrows == old(self).handoffs.borrows,
                forall|t: (QueueId, RequestId)|
                    t != (queue, request) ==>
                        #[trigger] super::task_is_placing(self.paging.placing, t)
                            == super::task_is_placing(old(self).paging.placing, t),
                self.topology.classes == old(self).topology.classes,
                self.topology.sessions == old(self).topology.sessions,
                self._ghost_commit@ == old(self)._ghost_commit@,
                forall|b: BlockId| #[trigger] held_at(old(self)._ghost_priv@, b) <= held_at(old(self)._ghost_held@, b)
                    && held_at(old(self)._ghost_commit@, b) <= held_at(old(self)._ghost_held@, b),
                self.store.blocks@.len() >= old(self).store.blocks@.len(),
                forall|b: int| 0 <= b < old(self).store.blocks@.len() && (#[trigger] old(self).store.blocks@[b]).is_some()
                    ==> self.store.blocks@[b].is_some()
                        && self.store.blocks@[b].unwrap().runs@ == old(self).store.blocks@[b].unwrap().runs@,
                super::keeps_outputs(*old(self), *self),
                self.workload.now == old(self).workload.now,
                self.topology.regions@.len() == old(self).topology.regions@.len(),
                self.workload.owners.dom_spec() =~= old(self).workload.owners.dom_spec(),
                taken@.len() == miss_runs@.len(),
                0 <= wp <= miss_runs@.len(),
                forall|x: int| 0 <= x < taken@.len() ==> (#[trigger] taken@[x])@.len() <= miss_runs@[x].2 as nat,
                forall|x: int| wp <= x < taken@.len() && self.paged_class_spec(client, miss_runs@[x].0) ==>
                    (#[trigger] taken@[x])@.len() == 0,
                forall|x: int, j: int| 0 <= x < taken@.len() && 0 <= j < (#[trigger] taken@[x])@.len() ==> {
                    let bid = (#[trigger] taken@[x]@[j]);
                    &&& (bid as int) < self.store.blocks@.len()
                    &&& self.store.blocks@[bid as int].is_some()
                    &&& self.store.blocks@[bid as int].unwrap().valid.nonempty_spec()
                    &&& self.store.blocks@[bid as int].unwrap().has_storage_spec()
                },
                forall|b: BlockId| #[trigger] held_at(self._ghost_held@, b)
                    == held_at(old(self)._ghost_held@, b) + seq_sum(taken@, f_vec_bid_refs(b)),
                forall|b: BlockId| #[trigger] held_at(self._ghost_priv@, b)
                    == held_at(old(self)._ghost_priv@, b) + seq_sum(taken@, f_vec_bid_refs(b)),
            decreases miss_runs@.len() - wp,
        {
            let (class, at, count, _, _) = miss_runs[wp];
            if self.paged_class(client, class) {
                let mut sources: Vec<Option<Vec<Page>>> = Vec::new();
                let mut c: u32 = 0;
                while c < count
                    invariant
                        0 <= c <= count,
                        sources@.len() == c as nat,
                    decreases count - c,
                {
                    sources.push(None);
                    c = c + 1;
                }
                if let Some((blocks, asked)) =
                    self.alloc_pages(queue, request, (owner, group, class, at), &sources, Continuation::Task)
                {
                    let ghost pre_taken = taken@;
                    let ghost blk_v = blocks;
                    taken.set(wp, blocks);
                    proof {
                        assert(pre_taken[wp as int]@.len() == 0);
                        assert forall|b: BlockId| #[trigger] held_at(self._ghost_held@, b)
                            == held_at(old(self)._ghost_held@, b) + seq_sum(taken@, f_vec_bid_refs(b))
                        by {
                            assert(bid_seq_count(pre_taken[wp as int]@, b) == 0);
                            lemma_seq_sum_update(pre_taken, wp as int, blk_v, f_vec_bid_refs(b));
                        };
                        assert forall|b: BlockId| #[trigger] held_at(self._ghost_priv@, b)
                            == held_at(old(self)._ghost_priv@, b) + seq_sum(taken@, f_vec_bid_refs(b))
                        by {
                            assert(bid_seq_count(pre_taken[wp as int]@, b) == 0);
                            lemma_seq_sum_update(pre_taken, wp as int, blk_v, f_vec_bid_refs(b));
                        };
                    }
                    let mut rest = asked;
                    super::util::vec_reverse(&mut rest);
                    while let Some(eff) = rest.pop()
                        decreases rest@.len(),
                    {
                        effects.push(eff);
                    }
                    waits = true;
                }
            }
            wp = wp + 1;
        }
        if let Some(oidx) = self.workload.owners_find(client, owner) {
            self.owner_set_moving(oidx, true);
        }

        let ghost after_wp_placing = self.paging.placing;
        let ghost after_alloc = self._ghost_held@;
        let deadline = Some(Deadline::At(sat_add_u64(self.workload.now, self.workload.limits.0)));
        let mut copies: Vec<Copy> = Vec::new();
        let mut wi2: usize = 0;
        while wi2 < miss_runs.len()
            invariant
                old(self).inv(),
                self.inv(),
                self.workload.copies == old(self).workload.copies,
                self.workload.groups == old(self).workload.groups,
                self.handoffs.borrows == old(self).handoffs.borrows,
                self.paging.placing == after_wp_placing,
                self.topology.sessions == old(self).topology.sessions,
                self._ghost_commit@ == old(self)._ghost_commit@,
                forall|b: BlockId| #[trigger] held_at(old(self)._ghost_priv@, b) <= held_at(old(self)._ghost_held@, b)
                    && held_at(old(self)._ghost_commit@, b) <= held_at(old(self)._ghost_held@, b),
                self.store.blocks@.len() >= old(self).store.blocks@.len(),
                forall|b: int| 0 <= b < old(self).store.blocks@.len() && (#[trigger] old(self).store.blocks@[b]).is_some()
                    ==> self.store.blocks@[b].is_some()
                        && self.store.blocks@[b].unwrap().runs@ == old(self).store.blocks@[b].unwrap().runs@,
                reads_index.wf(),
                reads_index_live(*reads_index, old(self).store.blocks@),
                super::keeps_outputs(*old(self), *self),
                self.workload.now == old(self).workload.now,
                self.topology.regions@.len() == old(self).topology.regions@.len(),
                self.workload.owners.dom_spec() =~= old(self).workload.owners.dom_spec(),
                taken@.len() == miss_runs@.len(),
                0 <= wi2 <= miss_runs@.len(),
                forall|x: int| 0 <= x < taken@.len() ==> (#[trigger] taken@[x])@.len() <= miss_runs@[x].2 as nat,
                forall|x: int, j: int| 0 <= x < taken@.len() && 0 <= j < (#[trigger] taken@[x])@.len() ==> {
                    let bid = (#[trigger] taken@[x]@[j]);
                    &&& (bid as int) < self.store.blocks@.len()
                    &&& self.store.blocks@[bid as int].is_some()
                    &&& self.store.blocks@[bid as int].unwrap().valid.nonempty_spec()
                    &&& self.store.blocks@[bid as int].unwrap().has_storage_spec()
                },
                forall|b: BlockId| #[trigger] held_at(after_alloc, b)
                    == held_at(old(self)._ghost_held@, b) + seq_sum(taken@, f_vec_bid_refs(b)),
                forall|b: BlockId| #[trigger] held_at(self._ghost_priv@, b)
                    == held_at(old(self)._ghost_priv@, b) + seq_sum(taken@, f_vec_bid_refs(b)),
                forall|b: BlockId| #[trigger] held_at(self._ghost_held@, b)
                    + seq_sum(taken@.subrange(0, wi2 as int), f_vec_bid_refs(b))
                    == held_at(after_alloc, b) + copy_list_refs(copies@, b),
                forall|b: BlockId| copy_list_priv_write_refs(copies@, b)
                    == seq_sum(taken@.subrange(0, wi2 as int), f_vec_bid_refs(b)),
                forall|c: int| 0 <= c < copies@.len() ==> {
                    let cp = #[trigger] copies@[c];
                    &&& !cp.fill
                    &&& cp.to is Import
                    &&& (cp.write as int) < self.store.blocks@.len()
                    &&& self.store.blocks@[cp.write as int].is_some()
                    &&& self.store.blocks@[cp.write as int].unwrap().valid.nonempty_spec()
                    &&& self.store.blocks@[cp.write as int].unwrap().has_storage_spec()
                },
            decreases miss_runs@.len() - wi2,
        {
            let (class, at, count, _, _) = miss_runs[wi2];
            let blk_list_len = taken[wi2].len();
            // The positions one block covers on each side: a lender of another host is read by
            // its own server, which pairs the blocks, so its copies name no lent block here.
            let own = self.block_positions(client, class);
            let lends = if lender.endpoint.is_none() {
                self.lender_positions(client, &lender, class)
            } else {
                own
            };
            let end = end_of(ends, class);
            let mut bi: usize = 0;
            while bi < blk_list_len && (bi as u64) < (count as u64)
                invariant
                    self.inv(),
                    self.workload.copies == old(self).workload.copies,
                    self.workload.groups == old(self).workload.groups,
                    self.handoffs.borrows == old(self).handoffs.borrows,
                    self.paging.placing == after_wp_placing,
                self.topology.sessions == old(self).topology.sessions,
                    self._ghost_commit@ == old(self)._ghost_commit@,
                    self.store.blocks@.len() >= old(self).store.blocks@.len(),
                    forall|b: int| 0 <= b < old(self).store.blocks@.len() && (#[trigger] old(self).store.blocks@[b]).is_some()
                        ==> self.store.blocks@[b].is_some()
                            && self.store.blocks@[b].unwrap().runs@ == old(self).store.blocks@[b].unwrap().runs@,
                    reads_index.wf(),
                    reads_index_live(*reads_index, old(self).store.blocks@),
                    super::keeps_outputs(*old(self), *self),
                    self.workload.now == old(self).workload.now,
                    self.topology.regions@.len() == old(self).topology.regions@.len(),
                    self.workload.owners.dom_spec() =~= old(self).workload.owners.dom_spec(),
                    taken@.len() == miss_runs@.len(),
                    wi2 < miss_runs@.len(),
                    blk_list_len == taken@[wi2 as int]@.len(),
                    blk_list_len <= count as nat,
                    0 <= bi <= blk_list_len,
                    forall|x: int, j: int| 0 <= x < taken@.len() && 0 <= j < (#[trigger] taken@[x])@.len() ==> {
                        let bid = (#[trigger] taken@[x]@[j]);
                        &&& (bid as int) < self.store.blocks@.len()
                        &&& self.store.blocks@[bid as int].is_some()
                        &&& self.store.blocks@[bid as int].unwrap().valid.nonempty_spec()
                        &&& self.store.blocks@[bid as int].unwrap().has_storage_spec()
                    },
                    forall|b: BlockId| #[trigger] held_at(self._ghost_priv@, b)
                        == held_at(old(self)._ghost_priv@, b) + seq_sum(taken@, f_vec_bid_refs(b)),
                    forall|b: BlockId| #[trigger] held_at(self._ghost_held@, b)
                        + seq_sum(taken@.subrange(0, wi2 as int), f_vec_bid_refs(b))
                        + bid_seq_count(taken@[wi2 as int]@.subrange(0, bi as int), b)
                        == held_at(after_alloc, b) + copy_list_refs(copies@, b),
                    forall|b: BlockId| copy_list_priv_write_refs(copies@, b)
                        == seq_sum(taken@.subrange(0, wi2 as int), f_vec_bid_refs(b))
                            + bid_seq_count(taken@[wi2 as int]@.subrange(0, bi as int), b),
                    forall|c: int| 0 <= c < copies@.len() ==> {
                        let cp = #[trigger] copies@[c];
                        &&& !cp.fill
                        &&& cp.to is Import
                        &&& (cp.write as int) < self.store.blocks@.len()
                        &&& self.store.blocks@[cp.write as int].is_some()
                        &&& self.store.blocks@[cp.write as int].unwrap().valid.nonempty_spec()
                        &&& self.store.blocks@[cp.write as int].unwrap().has_storage_spec()
                    },
                decreases blk_list_len - bi,
            {
                let ghost pre_copies = copies@;
                let position = sat_add_u32(at, bi as u32);
                let write_id = taken[wi2][bi];
                // The lent blocks that hold the block's positions, each held by the copy until it
                // ends (R9); none for a lender of another host.
                let found = Self::lent_reads(
                    reads_index,
                    class,
                    crate::storage::covering(position, own, lends),
                    end,
                    Ghost(old(self).store.blocks@),
                );
                let reads: Vec<(BlockId, bool)> = match found {
                    Some(lent) => lent,
                    None => Vec::new(),
                };
                let ghost pre_held = self._ghost_held@;
                proof {
                    assert forall|i: int| 0 <= i < reads@.len() implies (
                        (#[trigger] reads@[i].0 as int) < self.store.blocks@.len()
                        && self.store.blocks@[reads@[i].0 as int].is_some()
                    ) by {
                        assert((reads@[i].0 as int) < old(self).store.blocks@.len()
                            && old(self).store.blocks@[reads@[i].0 as int].is_some());
                    };
                }
                let copy_reads = self.retain_reads(&reads);
                let cp = Copy {
                    memory,
                    reads: copy_reads,
                    write: write_id,
                    to: Target::Import {
                        owner,
                        class,
                        at: position,
                    },
                    fill: false,
                    deadline,
                };
                let ghost pushed_cp = cp;
                copies.push(cp);
                proof {
                    assert(taken@[wi2 as int]@.subrange(0, bi as int).push(write_id)
                        =~= taken@[wi2 as int]@.subrange(0, bi + 1));
                    // The copy holds each block it reads once more than before, as
                    // `retain_reads` counted them.
                    assert forall|b: BlockId| #[trigger] held_at(self._ghost_held@, b)
                        + seq_sum(taken@.subrange(0, wi2 as int), f_vec_bid_refs(b))
                        + bid_seq_count(taken@[wi2 as int]@.subrange(0, bi + 1), b)
                        == held_at(after_alloc, b) + copy_list_refs(copies@, b)
                    by {
                        assert(held_at(self._ghost_held@, b)
                            == held_at(pre_held, b) + bid_seq_count(pushed_cp.reads@, b));
                        lemma_seq_sum_push(pre_copies, pushed_cp, f_copy_refs(b));
                        lemma_seq_sum_push(taken@[wi2 as int]@.subrange(0, bi as int), write_id, f_bid_count(b));
                    };
                    assert forall|b: BlockId| copy_list_priv_write_refs(copies@, b)
                        == seq_sum(taken@.subrange(0, wi2 as int), f_vec_bid_refs(b))
                            + bid_seq_count(taken@[wi2 as int]@.subrange(0, bi + 1), b)
                    by {
                        assert(copy_list_priv_write_refs(pre_copies, b)
                            == seq_sum(taken@.subrange(0, wi2 as int), f_vec_bid_refs(b))
                                + bid_seq_count(taken@[wi2 as int]@.subrange(0, bi as int), b));
                        assert(copies@ =~= pre_copies.push(pushed_cp));
                        assert(pushed_cp.to is Import && !pushed_cp.fill && pushed_cp.write == write_id);
                        assert(copy_is_priv_write(pushed_cp));
                        assert(copy_priv_write_refs(pushed_cp, b) == (if write_id == b { 1nat } else { 0nat }));
                        lemma_seq_sum_push(pre_copies, pushed_cp, f_copy_priv_write_refs(b));
                        lemma_seq_sum_push(taken@[wi2 as int]@.subrange(0, bi as int), write_id, f_bid_count(b));
                    };
                }
                bi = bi + 1;
            }
            proof {
                assert(bi == blk_list_len);
                assert(taken@[wi2 as int]@.subrange(0, blk_list_len as int) =~= taken@[wi2 as int]@);
                assert(taken@.subrange(0, wi2 + 1).drop_last() =~= taken@.subrange(0, wi2 as int));
                assert(taken@.subrange(0, wi2 + 1).last() == taken@[wi2 as int]);
                assert forall|b: BlockId| #[trigger] held_at(self._ghost_held@, b)
                    + seq_sum(taken@.subrange(0, wi2 + 1), f_vec_bid_refs(b))
                    == held_at(after_alloc, b) + copy_list_refs(copies@, b)
                by {
                    lemma_seq_sum_push(taken@.subrange(0, wi2 as int), taken@[wi2 as int], f_vec_bid_refs(b));
                };
                assert forall|b: BlockId| copy_list_priv_write_refs(copies@, b)
                    == seq_sum(taken@.subrange(0, wi2 + 1), f_vec_bid_refs(b))
                by {
                    lemma_seq_sum_push(taken@.subrange(0, wi2 as int), taken@[wi2 as int], f_vec_bid_refs(b));
                };
            }
            wi2 = wi2 + 1;
        }
        proof {
            assert(taken@.subrange(0, taken@.len() as int) =~= taken@);
            assert forall|b: BlockId| super::copy_list_slot_write_refs(copies@, b) == 0
                && super::copy_list_worker_read_refs(copies@, b) == 0
                && super::copy_list_put_write_refs(copies@, b) == 0
                && super::copy_list_fill_write_refs(copies@, b) == 0
            by {
                crate::collections::lemma_seq_sum_zero(copies@, super::f_copy_slot_write_refs(b));
                crate::collections::lemma_seq_sum_zero(copies@, super::f_copy_worker_read_refs(b));
                crate::collections::lemma_seq_sum_zero(copies@, super::f_copy_put_write_refs(b));
                crate::collections::lemma_seq_sum_zero(copies@, super::f_copy_fill_write_refs(b));
            };
            assert forall|b: BlockId| #[trigger] held_at(self._ghost_commit@, b) + copy_list_refs(copies@, b)
                <= held_at(self._ghost_held@, b)
                && (held_at(self._ghost_priv@, b) - copy_list_priv_write_refs(copies@, b)) + copy_list_refs(copies@, b)
                    <= held_at(self._ghost_held@, b)
            by {
                assert(super::block_roles_ok_fields(
                    old(self).store.cache.vals_spec(),
                    old(self).workload.owners.vals_spec(),
                    old(self).workload.groups.vals_spec(),
                    old(self).store.holds.vals_spec(),
                    old(self).workload.copies.vals_spec(),
                    old(self).handoffs.imported_sources.vals_spec(),
                    old(self)._ghost_held@,
                    old(self)._ghost_priv@,
                    old(self)._ghost_commit@,
                    b,
                ));
            };
        }

        let task = (queue, request);
        let ghost ins_copies = copies@;
        self.hold_copies(task, copies);
        proof {
            assert forall|ci: int|
                self.workload.copies.dom_spec().contains(task)
                    && 0 <= ci < (#[trigger] self.workload.copies.map_view()[task])@.len()
            implies !super::is_worker_copy(self.workload.copies.map_view()[task]@[ci]) by {
                assert(self.workload.copies.map_view()[task]@ == ins_copies);
            };
        }
        self.imports_insert(
            task,
            Import {
                owner,
                lender,
                follow,
                transport,
                live,
                slots,
            },
        );
        self.responses_insert(task, Vec::new());
        if !waits {
            self.begin_span(task);
            self.outbox.started.push_back(task);
        }
        let ghost before_apply = *self;
        proof {
            assert forall|t: (QueueId, RequestId)| #[trigger] super::copy_task_live(*old(self), t) implies ({
                &&& !super::task_is_placing(before_apply.paging.placing, t)
                &&& before_apply.workload.copies.dom_spec().contains(t)
                &&& before_apply.workload.copies.map_view()[t] == old(self).workload.copies.map_view()[t]
            }) by {
                assert(t != task);
            };
            super::lemma_monotone_alloc_preserves(*old(self), before_apply);
        }
        self.apply(effects);
        proof {
            super::lemma_reclaim_frame_preserves(before_apply, *self);
            super::lemma_borrows_preserved_trans(*old(self), before_apply, *self);
            super::lemma_live_copies_preserved_trans(*old(self), before_apply, *self);
        }
        BatchLaunch::Started
    }

    /// Whether `task` is an active import whose importing owner (or its group/memory) has already
    /// been detached from the pool before the import started running.
    pub fn is_orphaned_import(&self, task: (QueueId, RequestId)) -> bool
        requires
            self.inv(),
    {
        let idx = match self.handoffs.imports_find(task) {
            Some(i) => i,
            None => return false,
        };
        let importing = self.handoffs.imports.val_at(idx);
        let client = task.0.0;
        match self.workload.owners_find(client, importing.owner) {
            Some(oidx) => {
                let grp = self.workload.owners.val_at(oidx).group;
                match self.workload.groups_find(client, grp) {
                    Some(gidx) => (self.workload.groups.val_at(gidx).memory as usize) >= self.topology.memories.len(),
                    None => true,
                }
            }
            None => true,
        }
    }

    pub fn import_work(&self, task: (QueueId, RequestId)) -> Option<ImportWork>
        requires
            self.inv(),
    {
        let idx = match self.handoffs.imports_find(task) {
            Some(i) => i,
            None => return None,
        };
        let importing = self.handoffs.imports.val_at(idx);
        let client = task.0.0;
        let memory = match self.workload.owners_find(client, importing.owner) {
            Some(oidx) => {
                let grp = self.workload.owners.val_at(oidx).group;
                match self.workload.groups_find(client, grp) {
                    Some(gidx) => {
                        let m = self.workload.groups.val_at(gidx).memory as usize;
                        if m < self.topology.memories.len() {
                            self.topology.memories[m].0.as_str().to_owned()
                        } else {
                            return None;
                        }
                    }
                    None => return None,
                }
            }
            None => return None,
        };
        let lender_memory = if importing.lender.endpoint.is_none() {
            match self.workload.owners_find(importing.lender.session, importing.lender.owner) {
                Some(oidx) => {
                    let grp = self.workload.owners.val_at(oidx).group;
                    match self.workload.groups_find(importing.lender.session, grp) {
                        Some(gidx) => {
                            let m = self.workload.groups.val_at(gidx).memory as usize;
                            if m < self.topology.memories.len() {
                                Some(self.topology.memories[m].0.as_str().to_owned())
                            } else {
                                None
                            }
                        }
                        None => None,
                    }
                }
                None => None,
            }
        } else {
            None
        };
        // A lend transferred to the importer has no lent owner any more: the record states the
        // lender's memory and epoch, which its session may no longer state.
        let transferred = self.transfer_of(client, &importing.lender);
        let (lender_memory, lender_epoch) = match transferred {
            Some(index) => {
                let facts = &self.handoffs.transfers[index].1.lender;
                (Some(facts.memory.clone()), Some(facts.epoch))
            }
            None => (lender_memory, None),
        };
        let mut pages: Vec<(u8, u32, Vec<NamedPage>, Vec<LentRead>)> = Vec::new();
        if let Some(cidx) = self.workload.copies_find(task) {
            let copies = self.workload.copies.val_at(cidx);
            let mut ci: usize = 0;
            while ci < copies.len()
                invariant
                    self.inv(),
                    0 <= ci <= copies@.len(),
                decreases copies@.len() - ci,
            {
                if let Target::Import { class, at,.. } = copies[ci].to {
                    let write_pages = self.named_pages(copies[ci].write);
                    // A copy reads the lender's blocks from the first one that holds the
                    // importing block's first position, consecutively ([`Self::lent_reads`]).
                    let mut reads: Vec<LentRead> = Vec::new();
                    if copies[ci].reads.len() > 0 {
                        let own = self.block_positions(client, class);
                        let lends = self.lender_positions(client, &importing.lender, class);
                        let first = crate::storage::covering(at, own, lends).0;
                        let mut r: usize = 0;
                        while r < copies[ci].reads.len()
                            invariant
                                self.inv(),
                                0 <= ci < copies@.len(),
                                0 <= r <= copies@[ci as int].reads@.len(),
                            decreases copies@[ci as int].reads@.len() - r,
                        {
                            let position = sat_add_u64(first, r as u64);
                            if position <= u32::MAX as u64 {
                                reads.push((position as u32, self.named_pages(copies[ci].reads[r])));
                            }
                            r = r + 1;
                        }
                    }
                    pages.push((class, at, write_pages, reads));
                }
                ci = ci + 1;
            }
        }
        Some(ImportWork {
            lender: clone_lender(&importing.lender),
            follow: importing.follow,
            transport: importing.transport,
            memory,
            pages,
            lender_memory,
            lender_epoch,
            lent: !importing.live,
        })
    }

    /// Mounts one pre-deduplicated `imported_sources` entry into `owner`'s table as `Held::Shared`
    /// and appends its stated pages to `runs`, preserving metadata of all `ghost_held` blocks.
    pub(super) fn mount_imported_reused(
        &mut self,
        client: ClientId,
        owner: OwnerId,
        class: u8,
        at: u32,
        key: ImportSourceKey,
        runs: &mut Vec<crate::storage::Page>,
    )
        requires
            old(self).inv(),
            key.client == client,
        ensures
            final(self).inv(),
            held_eq(final(self)._ghost_held@, old(self)._ghost_held@),
            final(self)._ghost_priv@ == old(self)._ghost_priv@,
            final(self)._ghost_commit@ == old(self)._ghost_commit@,
            super::keeps_outputs(*old(self), *final(self)),
            final(self).workload.now == old(self).workload.now,
            final(self).topology.regions@.len() == old(self).topology.regions@.len(),
            super::reclaim_frame(*old(self), *final(self)),
            forall|b: BlockId|
                #[trigger] held_at(old(self)._ghost_held@, b) >= 1
                    && (b as int) < old(self).store.blocks@.len()
                    && old(self).store.blocks@[b as int].is_some()
                ==> {
                    &&& (b as int) < final(self).store.blocks@.len()
                    &&& final(self).store.blocks@[b as int].is_some()
                    &&& final(self).store.blocks@[b as int].unwrap().valid
                        == old(self).store.blocks@[b as int].unwrap().valid
                    &&& final(self).store.blocks@[b as int].unwrap().has_storage_spec()
                        == old(self).store.blocks@[b as int].unwrap().has_storage_spec()
                },
    {
        if let Some(iidx) = self.handoffs.imported_sources_find(&key) {
            let dst_bid = *self.handoffs.imported_sources.val_at(iidx);
            proof {
                reveal(super::imported_sources_wf);
                assert((dst_bid as int) < self.store.blocks@.len()
                    && self.store.blocks@[dst_bid as int].is_some());
            }
            let stated = self.block_stated(dst_bid);
            let mut pi: usize = 0;
            while pi < stated.len()
                invariant
                    0 <= pi <= stated@.len(),
                decreases stated@.len() - pi,
            {
                runs.push(stated[pi]);
                pi = pi + 1;
            }
            if let Some(oi) = self.workload.owners_find(client, owner) {
                if (class as usize) < self.workload.owners.val_at(oi).tables.len()
                    && self.may_name(client, owner, dst_bid)
                {
                    let ghost pre_blocks = self.store.blocks@;
                    self.retain_block(dst_bid);
                    proof {
                        self.workload.owners.lemma_map_view_at(oi as int);
                        assert(self.workload.owners.keys_spec()[oi as int].0 == client);
                        assert(self.handoffs.imported_sources.dom_spec().contains(key));
                        assert(self.handoffs.imported_sources.map_view()[key] == dst_bid);
                    }
                    if let Some(prev) =
                        self.owner_table_insert(oi, class, at, Held::Shared(dst_bid))
                    {
                        let ghost mid_blocks = self.store.blocks@;
                        if prev.is_private() {
                            self.disown_block(prev.block_id());
                        }
                        let ghost pre_rec_blocks = self.store.blocks@;
                        self.reclaim(prev.block_id());
                        proof {
                            assert forall|b: BlockId|
                                #[trigger] held_at(old(self)._ghost_held@, b) >= 1
                                    && (b as int) < old(self).store.blocks@.len()
                                    && old(self).store.blocks@[b as int].is_some()
                                implies {
                                    &&& (b as int) < self.store.blocks@.len()
                                    &&& self.store.blocks@[b as int].is_some()
                                    &&& self.store.blocks@[b as int].unwrap().valid
                                        == old(self).store.blocks@[b as int].unwrap().valid
                                    &&& self.store.blocks@[b as int].unwrap().has_storage_spec()
                                        == old(self).store.blocks@[b as int].unwrap().has_storage_spec()
                                }
                            by {
                                assert(held_at(self._ghost_held@, b) >= 1);
                                assert(pre_blocks[b as int].is_some());
                                assert(mid_blocks[b as int].is_some());
                                assert(pre_rec_blocks[b as int].is_some());
                            };
                        }
                    }
                }
            }
        }
    }

    /// Registers freshly copied immutable block `write_id` into session-scoped `imported_sources`
    /// under `key` (or reuses an existing entry if a concurrent import raced ahead), mounts it
    /// `Held::Shared` into `owner`'s table, and appends its stated pages to `runs`.
    fn mount_imported_dedup_copy(
        &mut self,
        (client, owner, class, at): (ClientId, OwnerId, u8, u32),
        write_id: BlockId,
        key: ImportSourceKey,
        runs: &mut Vec<crate::storage::Page>,
    )
        requires
            old(self).inv(),
            key.client == client,
            old(self).topology.sessions.dom_spec().contains(client),
            held_at(old(self)._ghost_held@, write_id) >= 1,
            held_at(old(self)._ghost_priv@, write_id) >= 1,
            (write_id as int) < old(self).store.blocks@.len(),
            old(self).store.blocks@[write_id as int].is_some(),
            old(self).store.blocks@[write_id as int].unwrap().valid.nonempty_spec(),
            old(self).store.blocks@[write_id as int].unwrap().has_storage_spec(),
        ensures
            final(self).inv(),
            held_eq(final(self)._ghost_held@, old(self)._ghost_held@),
            final(self)._ghost_commit@ == old(self)._ghost_commit@,
            forall|b: BlockId| b != write_id ==>
                held_at(final(self)._ghost_priv@, b) == held_at(old(self)._ghost_priv@, b),
            held_at(final(self)._ghost_priv@, write_id) <= held_at(old(self)._ghost_priv@, write_id),
            super::keeps_outputs(*old(self), *final(self)),
            final(self).workload.now == old(self).workload.now,
            final(self).topology.regions@.len() == old(self).topology.regions@.len(),
            super::reclaim_frame(*old(self), *final(self)),
            forall|b: BlockId|
                #[trigger] held_at(old(self)._ghost_held@, b) >= 1
                    && (b as int) < old(self).store.blocks@.len()
                    && old(self).store.blocks@[b as int].is_some()
                ==> {
                    &&& (b as int) < final(self).store.blocks@.len()
                    &&& final(self).store.blocks@[b as int].is_some()
                    &&& final(self).store.blocks@[b as int].unwrap().valid
                        == old(self).store.blocks@[b as int].unwrap().valid
                    &&& final(self).store.blocks@[b as int].unwrap().has_storage_spec()
                        == old(self).store.blocks@[b as int].unwrap().has_storage_spec()
                },
    {
        let mount_bid = if let Some(iidx) = self.handoffs.imported_sources_find(&key) {
            *self.handoffs.imported_sources.val_at(iidx)
        } else {
            proof {
                assert(block_roles_ok_fields(
                    self.store.cache.vals_spec(),
                    self.workload.owners.vals_spec(),
                    self.workload.groups.vals_spec(),
                    self.store.holds.vals_spec(),
                    self.workload.copies.vals_spec(),
                    self.handoffs.imported_sources.vals_spec(),
                    self._ghost_held@,
                    self._ghost_priv@,
                    self._ghost_commit@,
                    write_id,
                ));
                let pre_gp = self._ghost_priv@;
                self._ghost_priv = Ghost(held_dec(pre_gp, write_id, 1));
                lemma_roles_ok_drop_ghost_priv(
                    self.store.cache.vals_spec(),
                    self.workload.owners.vals_spec(),
                    self.workload.groups.vals_spec(),
                    self.store.holds.vals_spec(),
                    self.workload.copies.vals_spec(),
                    self.handoffs.imported_sources.vals_spec(),
                    self._ghost_held@,
                    pre_gp,
                    self._ghost_commit@,
                    write_id,
                );
                assert(held_at(self._ghost_priv@, write_id) == 0);
                assert(held_at(self._ghost_commit@, write_id) == 0);
                assert(seq_sum(self.store.cache.vals_spec(), f_entry_device_refs(write_id)) == 0);
                assert(seq_sum(self.store.cache.vals_spec(), f_entry_host_refs(write_id)) == 0);
                assert(seq_sum(self.workload.owners.vals_spec(), f_owner_slot_refs(write_id)) == 0);
                assert(seq_sum(self.workload.owners.vals_spec(), f_owner_priv_refs(write_id)) == 0);
                assert(seq_sum(self.workload.owners.vals_spec(), f_owner_shared_refs(write_id)) == 0);
                assert(seq_sum(self.workload.groups.vals_spec(), f_group_commit_refs(write_id)) == 0);
                assert(seq_sum(self.workload.copies.vals_spec(), super::f_copy_list_priv_write_refs(write_id)) == 0);
                assert(seq_sum(self.workload.copies.vals_spec(), super::f_copy_list_slot_write_refs(write_id)) == 0);
                assert(seq_sum(self.handoffs.imported_sources.vals_spec(), f_bid_count(write_id)) == 0);
            }
            self.retain_block(write_id);
            self.imported_sources_insert(key, write_id);
            write_id
        };
        let ghost after_ins_blocks = self.store.blocks@;
        proof {
            reveal(super::imported_sources_wf);
            assert(self.handoffs.imported_sources.dom_spec().contains(key));
            assert(self.handoffs.imported_sources.map_view()[key] == mount_bid);
            let idx = choose|idx: int|
                0 <= idx < self.handoffs.imported_sources.keys_spec().len()
                    && self.handoffs.imported_sources.keys_spec()[idx] == key;
            self.handoffs.imported_sources.lemma_map_view_at(idx);
            assert((mount_bid as int) < self.store.blocks@.len()
                && self.store.blocks@[mount_bid as int].is_some());
        }
        let stated = self.block_stated(mount_bid);
        let mut pi: usize = 0;
        while pi < stated.len()
            invariant
                0 <= pi <= stated@.len(),
            decreases stated@.len() - pi,
        {
            runs.push(stated[pi]);
            pi = pi + 1;
        }
        if let Some(oi) = self.workload.owners_find(client, owner) {
            if (class as usize) < self.workload.owners.val_at(oi).tables.len()
                && self.may_name(client, owner, mount_bid)
            {
                self.retain_block(mount_bid);
                let ghost post_ret_blocks = self.store.blocks@;
                proof {
                    self.workload.owners.lemma_map_view_at(oi as int);
                    assert(self.workload.owners.keys_spec()[oi as int].0 == client);
                    assert(self.handoffs.imported_sources.dom_spec().contains(key));
                    assert(self.handoffs.imported_sources.map_view()[key] == mount_bid);
                }
                if let Some(prev) =
                    self.owner_table_insert(oi, class, at, Held::Shared(mount_bid))
                {
                    let ghost mid_blocks = self.store.blocks@;
                    if prev.is_private() {
                        self.disown_block(prev.block_id());
                    }
                    let ghost pre_rec_blocks = self.store.blocks@;
                    self.reclaim(prev.block_id());
                    proof {
                        assert forall|b: BlockId|
                            #[trigger] held_at(old(self)._ghost_held@, b) >= 1
                                && (b as int) < old(self).store.blocks@.len()
                                && old(self).store.blocks@[b as int].is_some()
                            implies {
                                &&& (b as int) < self.store.blocks@.len()
                                &&& self.store.blocks@[b as int].is_some()
                                &&& self.store.blocks@[b as int].unwrap().valid
                                    == old(self).store.blocks@[b as int].unwrap().valid
                                &&& self.store.blocks@[b as int].unwrap().has_storage_spec()
                                    == old(self).store.blocks@[b as int].unwrap().has_storage_spec()
                            }
                        by {
                            assert(held_at(self._ghost_held@, b) >= 1);
                            assert(after_ins_blocks[b as int].is_some());
                            assert(post_ret_blocks[b as int].is_some());
                            assert(mid_blocks[b as int].is_some());
                            assert(pre_rec_blocks[b as int].is_some());
                        };
                    }
                }
            }
        }
    }

    /// Whether `reads` is non-empty and every local source block it names holds finalized
    /// (committed or shared) bytes.
    fn reads_all_committed(&self, reads: &[BlockId]) -> bool
        requires
            self.inv(),
    {
        if reads.is_empty() {
            return false;
        }
        let mut i: usize = 0;
        while i < reads.len()
            invariant
                self.inv(),
                0 <= i <= reads@.len(),
            decreases reads@.len() - i,
        {
            let rb = reads[i];
            if !self.store.committed(rb)
                && self.store.cached(rb).is_none()
                && self.handoffs.imported_source_key(rb).is_none()
            {
                return false;
            }
            i = i + 1;
        }
        true
    }

    /// Mounts freshly copied private/live block `write_id` into `owner`'s table as `Held::Private`
    /// and appends its stated pages to `runs`. When `committed` is true, preserves `Block::committed`
    /// so subsequent handovers (`Owners`, `Follow`, `Take`) can stream or adopt the full block.
    fn mount_imported_private_copy(
        &mut self,
        (client, owner, class, at): (ClientId, OwnerId, u8, u32),
        write_id: BlockId,
        committed: bool,
        runs: &mut Vec<crate::storage::Page>,
    )
        requires
            old(self).inv(),
            held_at(old(self)._ghost_held@, write_id) >= 1,
            held_at(old(self)._ghost_priv@, write_id) >= 1,
            (write_id as int) < old(self).store.blocks@.len(),
            old(self).store.blocks@[write_id as int].is_some(),
            old(self).store.blocks@[write_id as int].unwrap().valid.nonempty_spec(),
        ensures
            final(self).inv(),
            held_eq(final(self)._ghost_held@, old(self)._ghost_held@),
            final(self)._ghost_commit@ == old(self)._ghost_commit@,
            forall|b: BlockId| b != write_id ==>
                held_at(final(self)._ghost_priv@, b) == held_at(old(self)._ghost_priv@, b),
            held_at(final(self)._ghost_priv@, write_id) <= held_at(old(self)._ghost_priv@, write_id),
            super::keeps_outputs(*old(self), *final(self)),
            final(self).workload.now == old(self).workload.now,
            final(self).topology.regions@.len() == old(self).topology.regions@.len(),
            super::reclaim_frame(*old(self), *final(self)),
            forall|b: BlockId|
                #[trigger] held_at(old(self)._ghost_held@, b) >= 1
                    && (b as int) < old(self).store.blocks@.len()
                    && old(self).store.blocks@[b as int].is_some()
                ==> {
                    &&& (b as int) < final(self).store.blocks@.len()
                    &&& final(self).store.blocks@[b as int].is_some()
                    &&& final(self).store.blocks@[b as int].unwrap().valid
                        == old(self).store.blocks@[b as int].unwrap().valid
                    &&& final(self).store.blocks@[b as int].unwrap().has_storage_spec()
                        == old(self).store.blocks@[b as int].unwrap().has_storage_spec()
                },
    {
        if committed {
            self.set_block_committed(write_id);
        }
        let stated = self.block_stated(write_id);
        let mut pi: usize = 0;
        while pi < stated.len()
            invariant
                0 <= pi <= stated@.len(),
            decreases stated@.len() - pi,
        {
            runs.push(stated[pi]);
            pi = pi + 1;
        }
        if let Some(oi) = self.workload.owners_find(client, owner) {
            if (class as usize) < self.workload.owners.val_at(oi).tables.len()
                && self.may_name(client, owner, write_id)
            {
                let ghost pre_owners = self.workload.owners;
                self.own_block(write_id);
                let ghost post_own_blocks = self.store.blocks@;
                self.retain_block(write_id);
                let ghost post_ret_blocks = self.store.blocks@;
                proof {
                    assert(self.workload.owners == pre_owners);
                }
                if let Some(prev) =
                    self.owner_table_insert(oi, class, at, Held::Private(write_id))
                {
                    let ghost mid_blocks = self.store.blocks@;
                    if prev.is_private() {
                        self.disown_block(prev.block_id());
                    }
                    let ghost pre_rec_blocks = self.store.blocks@;
                    self.reclaim(prev.block_id());
                    proof {
                        assert forall|b: BlockId|
                            #[trigger] held_at(old(self)._ghost_held@, b) >= 1
                                && (b as int) < old(self).store.blocks@.len()
                                && old(self).store.blocks@[b as int].is_some()
                            implies {
                                &&& (b as int) < self.store.blocks@.len()
                                &&& self.store.blocks@[b as int].is_some()
                                &&& self.store.blocks@[b as int].unwrap().valid
                                    == old(self).store.blocks@[b as int].unwrap().valid
                                &&& self.store.blocks@[b as int].unwrap().has_storage_spec()
                                    == old(self).store.blocks@[b as int].unwrap().has_storage_spec()
                            }
                        by {
                            assert(held_at(self._ghost_held@, b) >= 1);
                            assert(post_own_blocks[b as int].is_some());
                            assert(post_ret_blocks[b as int].is_some());
                            assert(mid_blocks[b as int].is_some());
                            assert(pre_rec_blocks[b as int].is_some());
                        };
                    }
                }
            }
        }
    }

    /// Mounts one freshly copied slot of a finished import task: registers into `imported_sources`
    /// (`Held::Shared`) when `source_opt` names an immutable shareable source block of open session
    /// `client`, otherwise mounts `Held::Private`.
    #[verifier::spinoff_prover]
    pub(super) fn mount_imported_copy_slot(
        &mut self,
        (client, owner, class, at): (ClientId, OwnerId, u8, u32),
        write_id: BlockId,
        source_opt: Option<ImportSourceKey>,
        committed: bool,
        runs: &mut Vec<crate::storage::Page>,
    )
        requires
            old(self).inv(),
            held_at(old(self)._ghost_held@, write_id) >= 1,
            held_at(old(self)._ghost_priv@, write_id) >= 1,
            (write_id as int) < old(self).store.blocks@.len(),
            old(self).store.blocks@[write_id as int].is_some(),
            old(self).store.blocks@[write_id as int].unwrap().valid.nonempty_spec(),
            old(self).store.blocks@[write_id as int].unwrap().has_storage_spec(),
        ensures
            final(self).inv(),
            held_eq(final(self)._ghost_held@, old(self)._ghost_held@),
            final(self)._ghost_commit@ == old(self)._ghost_commit@,
            forall|b: BlockId| b != write_id ==>
                held_at(final(self)._ghost_priv@, b) == held_at(old(self)._ghost_priv@, b),
            held_at(final(self)._ghost_priv@, write_id) <= held_at(old(self)._ghost_priv@, write_id),
            super::keeps_outputs(*old(self), *final(self)),
            final(self).workload.now == old(self).workload.now,
            final(self).topology.regions@.len() == old(self).topology.regions@.len(),
            super::reclaim_frame(*old(self), *final(self)),
            forall|b: BlockId|
                #[trigger] held_at(old(self)._ghost_held@, b) >= 1
                    && (b as int) < old(self).store.blocks@.len()
                    && old(self).store.blocks@[b as int].is_some()
                ==> {
                    &&& (b as int) < final(self).store.blocks@.len()
                    &&& final(self).store.blocks@[b as int].is_some()
                    &&& final(self).store.blocks@[b as int].unwrap().valid
                        == old(self).store.blocks@[b as int].unwrap().valid
                    &&& final(self).store.blocks@[b as int].unwrap().has_storage_spec()
                        == old(self).store.blocks@[b as int].unwrap().has_storage_spec()
                },
    {
        let dedup_key = match source_opt {
            Some(key) if key.client == client && self.topology.sessions_find(client).is_some() => {
                Some(key)
            }
            _ => None,
        };
        if let Some(key) = dedup_key {
            self.mount_imported_dedup_copy(
                (client, owner, class, at),
                write_id,
                key,
                runs,
            );
        } else {
            self.mount_imported_private_copy(
                (client, owner, class, at),
                write_id,
                committed,
                runs,
            );
        }
    }

    /// An import's task ended: the owner takes requests again, and with every page copied its
    /// blocks enter its table — immutable shareable source blocks entering session-scoped
    /// `imported_sources` and mounting `Held::Shared`, private tail/live blocks mounting
    /// `Held::Private`, and pre-deduplicated positions zero-copy mounting `Held::Shared` —
    /// responded to with `Imported` with their runs in exact request order; otherwise nothing
    /// enters `imported_sources` (`UnfinishedImportDedup`) or the owner's table, responded to
    /// with `Failed`.
    #[verifier::spinoff_prover]
    pub(crate) fn imported(
        &mut self,
        task: (QueueId, RequestId),
        copies: &[Copy],
        ok: bool,
    ) -> (res: Option<Completion>)
        requires
            old(self).inv(),
            forall|ci: int| 0 <= ci < copies@.len() ==> {
                let cp = #[trigger] copies@[ci];
                &&& held_at(old(self)._ghost_held@, cp.write) >= 1
                &&& (cp.to is Import ==> {
                    &&& !cp.fill
                    &&& (cp.write as int) < old(self).store.blocks@.len()
                    &&& old(self).store.blocks@[cp.write as int].is_some()
                    &&& old(self).store.blocks@[cp.write as int].unwrap().valid.nonempty_spec()
                    &&& old(self).store.blocks@[cp.write as int].unwrap().has_storage_spec()
                })
            },
            forall|b: BlockId| #[trigger] held_at(old(self)._ghost_priv@, b)
                >= copy_list_priv_write_refs(copies@, b),
        ensures
            final(self).inv(),
            held_eq(final(self)._ghost_held@, old(self)._ghost_held@),
            final(self)._ghost_commit@ == old(self)._ghost_commit@,
            forall|b: BlockId|
                (copy_list_priv_write_refs(copies@, b) == 0
                    ==> held_at(final(self)._ghost_priv@, b) == held_at(old(self)._ghost_priv@, b))
                && held_at(final(self)._ghost_priv@, b) <= held_at(old(self)._ghost_priv@, b),
            super::keeps_outputs(*old(self), *final(self)),
            final(self).workload.now == old(self).workload.now,
            final(self).topology.regions@.len() == old(self).topology.regions@.len(),
            super::reclaim_frame(*old(self), *final(self)),
    {
        let importing = match self.imports_remove(task) {
            Some(imp) => imp,
            None => return None,
        };
        let client = task.0.0;
        let oidx = match self.workload.owners_find(client, importing.owner) {
            Some(i) => i,
            None => {
                if importing.follow {
                    if self.follows_remove(task).is_some() && importing.lender.endpoint.is_some() {
                        self.outbox.asked.push_back(super::machine::Output::StopFollowRemote {
                            queue: task.0,
                            request: task.1,
                        });
                    }
                    return Some(Completion::Followed {
                        blocks: Vec::new(),
                        pages: Vec::new(),
                        done: true,
                    });
                }
                return None;
            }
        };
        self.owner_set_moving(oidx, false);
        if !ok {
            if importing.follow {
                if self.follows_remove(task).is_some() && importing.lender.endpoint.is_some() {
                    self.outbox.asked.push_back(super::machine::Output::StopFollowRemote {
                        queue: task.0,
                        request: task.1,
                    });
                }
            }
            return Some(Completion::Failed);
        }

        // All-or-nothing validation: verify every reused dedup entry still stands for `client`
        // and every copied slot matches `copies` in order before mutating `imported_sources` or
        // the owner's table.
        let mut check_ci: usize = 0;
        let mut vi: usize = 0;
        while vi < importing.slots.len()
            invariant
                self.inv(),
                held_eq(self._ghost_held@, old(self)._ghost_held@),
                self._ghost_priv@ == old(self)._ghost_priv@,
                self._ghost_commit@ == old(self)._ghost_commit@,
                super::keeps_outputs(*old(self), *self),
                super::reclaim_frame(*old(self), *self),
                self.workload.now == old(self).workload.now,
                self.topology.regions@.len() == old(self).topology.regions@.len(),
                self.store.blocks@ == old(self).store.blocks@,
                0 <= vi <= importing.slots@.len(),
                0 <= check_ci <= copies@.len(),
            decreases importing.slots@.len() - vi,
        {
            let (_class, _at, copy_opt, source_opt) = importing.slots[vi];
            match copy_opt {
                None => {
                    let key = match source_opt {
                        Some(key) => key,
                        None => {
                            if importing.follow && self.follows_remove(task).is_some() && importing.lender.endpoint.is_some() {
                                self.outbox.asked.push_back(super::machine::Output::StopFollowRemote {
                                    queue: task.0,
                                    request: task.1,
                                });
                            }
                            return Some(Completion::Failed);
                        }
                    };
                    if key.client != client || self.handoffs.imported_sources_find(&key).is_none() {
                        if importing.follow && self.follows_remove(task).is_some() && importing.lender.endpoint.is_some() {
                            self.outbox.asked.push_back(super::machine::Output::StopFollowRemote {
                                queue: task.0,
                                request: task.1,
                            });
                        }
                        return Some(Completion::Failed);
                    }
                }
                Some(copy_index) => {
                    if copy_index != check_ci || copy_index >= copies.len() {
                        if importing.follow && self.follows_remove(task).is_some() && importing.lender.endpoint.is_some() {
                            self.outbox.asked.push_back(super::machine::Output::StopFollowRemote {
                                queue: task.0,
                                request: task.1,
                            });
                        }
                        return Some(Completion::Failed);
                    }
                    if let Some(key) = source_opt {
                        if key.client != client {
                            if importing.follow && self.follows_remove(task).is_some() && importing.lender.endpoint.is_some() {
                                self.outbox.asked.push_back(super::machine::Output::StopFollowRemote {
                                    queue: task.0,
                                    request: task.1,
                                });
                            }
                            return Some(Completion::Failed);
                        }
                    }
                    check_ci = check_ci + 1;
                }
            }
            vi = vi + 1;
        }

        let mut blocks: Vec<(u8, u32)> = Vec::new();
        let mut runs: Vec<crate::storage::Page> = Vec::new();
        let mut next_ci: usize = 0;
        let mut si: usize = 0;
        while si < importing.slots.len()
            invariant
                self.inv(),
                old(self).inv(),
                held_eq(self._ghost_held@, old(self)._ghost_held@),
                self._ghost_commit@ == old(self)._ghost_commit@,
                forall|j: int| 0 <= j < copies@.len() ==> {
                    let cp = #[trigger] copies@[j];
                    &&& held_at(old(self)._ghost_held@, cp.write) >= 1
                    &&& (cp.to is Import ==> {
                        &&& !cp.fill
                        &&& (cp.write as int) < self.store.blocks@.len()
                        &&& self.store.blocks@[cp.write as int].is_some()
                        &&& self.store.blocks@[cp.write as int].unwrap().valid.nonempty_spec()
                        &&& self.store.blocks@[cp.write as int].unwrap().has_storage_spec()
                    })
                },
                forall|b: BlockId| #[trigger] held_at(old(self)._ghost_priv@, b)
                    >= copy_list_priv_write_refs(copies@, b),
                forall|b: BlockId|
                    (copy_list_priv_write_refs(copies@.subrange(0, next_ci as int), b) == 0
                        ==> held_at(self._ghost_priv@, b) == held_at(old(self)._ghost_priv@, b))
                    && held_at(self._ghost_priv@, b) <= held_at(old(self)._ghost_priv@, b),
                super::keeps_outputs(*old(self), *self),
                super::reclaim_frame(*old(self), *self),
                self.workload.now == old(self).workload.now,
                self.topology.regions@.len() == old(self).topology.regions@.len(),
                0 <= si <= importing.slots@.len(),
                0 <= next_ci <= copies@.len(),
            decreases importing.slots@.len() - si,
        {
            let ghost pre_step_gh = self._ghost_held@;
            let ghost pre_step_blocks = self.store.blocks@;
            let (class, at, copy_opt, source_opt) = importing.slots[si];
            match copy_opt {
                None => {
                    if let Some(key) = source_opt {
                        if key.client == client {
                            let before = runs.len();
                            self.mount_imported_reused(
                                client,
                                importing.owner,
                                class,
                                at,
                                key,
                                &mut runs,
                            );
                            if runs.len() > before {
                                blocks.push((class, at));
                            }
                        }
                    }
                }
                Some(copy_index) => {
                    if copy_index == next_ci && next_ci < copies.len() {
                        let ci = next_ci;
                        if let Target::Import { .. } = copies[ci].to {
                            let write_id = copies[ci].write;
                            proof {
                                assert(copies@[ci as int].write == write_id);
                                assert(held_at(old(self)._ghost_held@, write_id) >= 1);
                                assert(held_at(self._ghost_held@, write_id) >= 1);
                                self.lemma_held_is_live(write_id);
                                assert(block_roles_ok_fields(
                                    old(self).store.cache.vals_spec(),
                                    old(self).workload.owners.vals_spec(),
                                    old(self).workload.groups.vals_spec(),
                                    old(self).store.holds.vals_spec(),
                                    old(self).workload.copies.vals_spec(),
                                    old(self).handoffs.imported_sources.vals_spec(),
                                    old(self)._ghost_held@,
                                    old(self)._ghost_priv@,
                                    old(self)._ghost_commit@,
                                    write_id,
                                ));
                                assert(held_at(old(self)._ghost_priv@, write_id) <= 1);
                                assert(copies@ =~= copies@.subrange(0, ci as int)
                                    + copies@.subrange(ci as int, copies@.len() as int));
                                lemma_seq_sum_concat(
                                    copies@.subrange(0, ci as int),
                                    copies@.subrange(ci as int, copies@.len() as int),
                                    f_copy_priv_write_refs(write_id),
                                );
                                assert(copies@.subrange(ci as int, copies@.len() as int)[0] == copies@[ci as int]);
                                assert(copy_is_priv_write(copies@[ci as int]));
                                lemma_seq_sum_at(
                                    copies@.subrange(ci as int, copies@.len() as int),
                                    0,
                                    f_copy_priv_write_refs(write_id),
                                );
                                assert(copy_list_priv_write_refs(copies@.subrange(0, ci as int), write_id) == 0);
                                assert(held_at(self._ghost_priv@, write_id) >= 1);
                            }
                            let committed = importing.follow
                                || self.reads_all_committed(copies[ci].reads.as_slice());
                            let before = runs.len();
                            self.mount_imported_copy_slot(
                                (client, importing.owner, class, at),
                                write_id,
                                source_opt,
                                committed,
                                &mut runs,
                            );
                            if runs.len() > before {
                                blocks.push((class, at));
                            }
                        }
                        proof {
                            assert(copies@.subrange(0, ci as int).push(copies@[ci as int])
                                =~= copies@.subrange(0, ci + 1));
                            assert forall|b: BlockId|
                                copy_list_priv_write_refs(copies@.subrange(0, ci + 1), b)
                                    == copy_list_priv_write_refs(copies@.subrange(0, ci as int), b)
                                        + copy_priv_write_refs(copies@[ci as int], b)
                            by {
                                lemma_seq_sum_push(
                                    copies@.subrange(0, ci as int),
                                    copies@[ci as int],
                                    f_copy_priv_write_refs(b),
                                );
                            };
                        }
                        next_ci = next_ci + 1;
                    }
                }
            }
            proof {
                assert forall|j: int| 0 <= j < copies@.len() implies {
                    let cp = #[trigger] copies@[j];
                    &&& held_at(old(self)._ghost_held@, cp.write) >= 1
                    &&& (cp.to is Import ==> {
                        &&& !cp.fill
                        &&& (cp.write as int) < self.store.blocks@.len()
                        &&& self.store.blocks@[cp.write as int].is_some()
                        &&& self.store.blocks@[cp.write as int].unwrap().valid.nonempty_spec()
                        &&& self.store.blocks@[cp.write as int].unwrap().has_storage_spec()
                    })
                } by {
                    let cp = copies@[j];
                    assert(held_at(pre_step_gh, cp.write) >= 1);
                    if cp.to is Import {
                        assert((cp.write as int) < pre_step_blocks.len()
                            && pre_step_blocks[cp.write as int].is_some());
                    }
                };
            }
            si = si + 1;
        }
        proof {
            assert(copies@ =~= copies@.subrange(0, next_ci as int)
                + copies@.subrange(next_ci as int, copies@.len() as int));
            assert forall|b: BlockId|
                copy_list_priv_write_refs(copies@, b) == 0
                implies copy_list_priv_write_refs(copies@.subrange(0, next_ci as int), b) == 0
            by {
                lemma_seq_sum_concat(
                    copies@.subrange(0, next_ci as int),
                    copies@.subrange(next_ci as int, copies@.len() as int),
                    f_copy_priv_write_refs(b),
                );
            };
        }
        if importing.follow {
            if let Some(mut fl) = self.follows_remove(task) {
                if fl.remaining.len() == 0 || fl.closing {
                    if fl.lender.endpoint.is_some() {
                        self.outbox.asked.push_back(super::machine::Output::StopFollowRemote {
                            queue: task.0,
                            request: task.1,
                        });
                    }
                    return Some(Completion::Followed {
                        blocks,
                        pages: runs,
                        done: true,
                    });
                }
                fl.in_flight = false;
                self.follows_insert(task, fl);
                return Some(Completion::Followed {
                    blocks,
                    pages: runs,
                    done: false,
                });
            }
            return Some(Completion::Followed {
                blocks,
                pages: runs,
                done: true,
            });
        }
        Some(Completion::Imported { pages: runs })
    }

    /// Whether any in-flight import task currently carries a reused deduplication slot
    /// (`copy_opt == None`) waiting to mount `target` from `self.handoffs.imported_sources` on finish.
    fn has_inflight_import_reuse(&self, target: &ImportSourceKey) -> bool
        requires
            self.inv(),
    {
        let mut ii: usize = 0;
        while ii < self.handoffs.imports.len()
            invariant
                self.inv(),
                0 <= ii <= self.handoffs.imports.keys_spec().len(),
            decreases self.handoffs.imports.keys_spec().len() - ii,
        {
            let slots = &self.handoffs.imports.val_at(ii).slots;
            let mut si: usize = 0;
            while si < slots.len()
                invariant
                    self.inv(),
                    0 <= si <= slots@.len(),
                decreases slots@.len() - si,
            {
                let (_c, _at, copy_opt, source_opt) = slots[si];
                if copy_opt.is_none() {
                    if let Some(key) = source_opt {
                        if key.client == target.client
                            && key.group == target.group
                            && key.class == target.class
                            && key.source_client == target.source_client
                            && key.source_uid == target.source_uid
                        {
                            return true;
                        }
                    }
                }
                si = si + 1;
            }
            ii = ii + 1;
        }
        false
    }

    /// Atomically transfers `block` from session-scoped `self.handoffs.imported_sources[imp_key]` into
    /// `self.store.cache[cidx].device` under `(block, maker)` with zero net refcount change and zero
    /// owner-table mutation: every owner of `client` already mounting `Held::Shared(block)` stays
    /// shared and visible under P5 (`pins_visible_wf`), while `imp: 1 -> 0` and `cd: 0 -> 1`
    /// preserves `block_roles_ok_fields` and `refs_balanced_fields`.
    #[verifier::spinoff_prover]
    fn promote_imported_swap(
        &mut self,
        client: ClientId,
        imp_key: ImportSourceKey,
        block: BlockId,
        cidx: usize,
        maker: Option<u64>,
    )
        requires
            old(self).inv(),
            imp_key.client == client,
            old(self).handoffs.imported_sources.dom_spec().contains(imp_key),
            old(self).handoffs.imported_sources.map_view()[imp_key] == block,
            cidx < old(self).store.cache.keys_spec().len(),
            spec_visible_client(old(self).topology.sessions.map_view(), maker, client),
            forall|d: int|
                0 <= d < old(self).store.cache.vals_spec()[cidx as int].device@.len() ==> {
                    let ob = (#[trigger] old(self).store.cache.vals_spec()[cidx as int].device@[d]).0;
                    old(self).store.blocks@[ob as int].unwrap().region_spec()
                        != old(self).store.blocks@[block as int].unwrap().region_spec()
                },
        ensures
            final(self).inv(),
            final(self)._ghost_held@ == old(self)._ghost_held@,
            final(self)._ghost_priv@ == old(self)._ghost_priv@,
            final(self)._ghost_commit@ == old(self)._ghost_commit@,
            super::keeps_outputs(*old(self), *final(self)),
            final(self).workload.now == old(self).workload.now,
            final(self).topology.regions@ == old(self).topology.regions@,
            final(self).workload.groups == old(self).workload.groups,
            final(self).workload.owners == old(self).workload.owners,
            final(self).store.blocks@ == old(self).store.blocks@,
    {
        let ghost pre_imp = self.handoffs.imported_sources;
        let ghost pre_rev = self.handoffs.imported_by_block;
        let ghost pre_imp_keys = self.handoffs.imported_sources.keys_spec();
        let ghost pre_imp_vals = self.handoffs.imported_sources.vals_spec();
        let ghost pre_cache_vals = self.store.cache.vals_spec();
        let ghost pre_cache_map = self.store.cache.map_view();
        let ghost pre_entry = pre_cache_vals[cidx as int];
        let ghost cache_key = self.store.cache.keys_spec()[cidx as int];

        proof {
            assert(imported_entry_wf(
                imp_key,
                block,
                self.store.blocks@,
                self.workload.owners.map_view(),
                self.topology.sessions.map_view(),
            )) by {
                self.handoffs.imported_sources.lemma_wf_lens();
                let idx0 = choose|i: int|
                    0 <= i < pre_imp_keys.len() && pre_imp_keys[i] == imp_key;
                self.handoffs.imported_sources.lemma_map_view_at(idx0);
                reveal(imported_sources_wf);
                assert(pre_imp_vals[idx0] == block);
            };
            self.store.cache.lemma_wf_lens();
            self.store.cache.lemma_map_view_at(cidx as int);
            assert(self.handoffs.imported_by_block.wf()) by {
                reveal(super::imported_by_block_wf);
            };
        }

        let ghost pre_ui = self.read_sets.unheld_imported;
        let removed = self.handoffs.imported_sources.remove(&imp_key);
        let _ = self.handoffs.imported_by_block.remove(&block);
        let imp_region = self.store.region(block);
        let bucket_key = (imp_key.client, imp_region);
        proof {
            reveal(super::read_sets_inv_fields);
            reveal(super::unheld_imported_sound);
        }
        self.read_sets.unheld_imported_remove(bucket_key, &imp_key);
        let _ = (client, removed);
        let ghost pre_tk = self.store.trial_keys;
        let key = *self.store.cache.key_at(cidx);
        let mut entry = Entry {
            class: 0,
            device: Vec::new(),
            host: None,
            tokens: 0,
            remote: false,
        };
        self.store.cache.swap_val(cidx, &mut entry);
        entry.device.push((block, maker));
        let ghost new_entry = entry;
        self.store.cache.swap_val(cidx, &mut entry);
        if maker.is_some() {
            proof {
                reveal(super::trial_keys_wf);
            }
            let _ = self.store.trial_keys.insert(key, ());
        }
        if !self.store.paged(block) {
            let reg = self.store.region(block);
            self.store.non_paged_add(reg, key);
        }

        proof {
            assert(removed == Some(block));
            assert(self.store.cache.vals_spec() =~= pre_cache_vals.update(cidx as int, new_entry));
            assert(new_entry.device@ =~= pre_entry.device@.push((block, maker)));
            assert(new_entry.host == pre_entry.host);
            assert(self.store.cache.map_view() =~= pre_cache_map.insert(cache_key, new_entry));
            assert(self.handoffs.imported_sources.map_view() =~= pre_imp.map_view().remove(imp_key));
            assert(self.handoffs.imported_by_block.map_view() =~= pre_rev.map_view().remove(block));

            // 1. `trial_keys_wf` and `extents_unheld_sound`.
            assert(super::trial_keys_wf(self.store.cache.map_view(), self.store.trial_keys)) by {
                reveal(super::trial_keys_wf);
                if super::entry_has_trial(new_entry) && maker is None {
                    if exists|d: int| 0 <= d < new_entry.device@.len() && (#[trigger] new_entry.device@[d]).1 is Some {
                        let d = choose|d: int| 0 <= d < new_entry.device@.len() && (#[trigger] new_entry.device@[d]).1 is Some;
                        assert(d < pre_entry.device@.len());
                        assert(pre_entry.device@[d] == new_entry.device@[d]);
                    }
                    assert(super::entry_has_trial(pre_entry));
                }
                super::lemma_trial_keys_wf_update_key(
                    pre_cache_map,
                    self.store.cache.map_view(),
                    pre_tk,
                    self.store.trial_keys,
                    cache_key,
                    new_entry,
                );
            };
            super::lemma_extents_unheld_sound_promote_imported(
                self.paging.ledgers.map_view(),
                self.paging.places.map_view(),
                self.store.blocks@,
                pre_cache_vals,
                self.store.cache.vals_spec(),
                pre_rev.dom_spec(),
                self.handoffs.imported_by_block.dom_spec(),
                cidx as int,
                block,
            );

            // 2. Exact refcount balance, role exclusivity, and `fill_copies_cache_wf`.
            let rm_idx = choose|idx: int|
                0 <= idx < pre_imp_vals.len()
                    && pre_imp_keys[idx] == imp_key
                    && pre_imp_vals[idx] == block
                    && self.handoffs.imported_sources.vals_spec() =~= if idx == pre_imp_vals.len() - 1 {
                        pre_imp_vals.drop_last()
                    } else {
                        pre_imp_vals.update(idx, pre_imp_vals.last()).drop_last()
                    };
            assert(0 <= rm_idx < pre_imp_vals.len()
                && pre_imp_vals[rm_idx] == block
                && self.handoffs.imported_sources.vals_spec() == if rm_idx == pre_imp_vals.len() - 1 {
                    pre_imp_vals.drop_last()
                } else {
                    pre_imp_vals.update(rm_idx, pre_imp_vals.last()).drop_last()
                }) by {
                reveal(crate::collections::dense_remove_vals_spec);
            };
            lemma_promote_imported_refs_and_roles(
                pre_imp_vals,
                self.handoffs.imported_sources.vals_spec(),
                rm_idx,
                pre_cache_vals,
                self.store.cache.vals_spec(),
                cidx as int,
                new_entry,
                block,
                maker,
                self.store.blocks@,
                self.workload.owners.vals_spec(),
                self.workload.groups.vals_spec(),
                self.store.holds.vals_spec(),
                self.handoffs.borrows.vals_spec(),
                self.paging.placing.vals_spec(),
                self.workload.copies.vals_spec(),
                self._ghost_held@,
                self._ghost_priv@,
                self._ghost_commit@,
            );

            // 3. `cache_entries_wf`.
            lemma_cache_entries_wf_push_device(
                pre_cache_vals,
                self.store.cache.vals_spec(),
                self.store.blocks@,
                cidx as int,
                new_entry,
                block,
                maker,
            );

            // 4. P5 (`pins_visible_wf` and `fills_visible_wf`).
            assert(device_pins_visible(
                self.workload.owners.map_view(),
                self.topology.sessions.map_view(),
                (block, maker),
            )) by {
                assert forall|o: (ClientId, OwnerId)|
                    #[trigger] owner_pins(self.workload.owners.map_view(), o, block)
                implies spec_visible_client(self.topology.sessions.map_view(), maker, o.0) by {
                    assert(o.0 == imp_key.client);
                };
            };
            lemma_pins_visible_push(
                self.workload.owners.map_view(),
                pre_cache_map,
                self.topology.sessions.map_view(),
                cache_key,
                new_entry,
                block,
                maker,
            );
            lemma_cache_push_kept(pre_cache_map, cache_key, new_entry, block, maker);
            assert(seq_sum(pre_cache_vals, f_entry_device_refs(block)) == 0) by {
                lemma_seq_sum_at(pre_imp_vals, rm_idx, f_bid_count(block));
                assert(block_roles_ok_fields(
                    pre_cache_vals,
                    self.workload.owners.vals_spec(),
                    self.workload.groups.vals_spec(),
                    self.store.holds.vals_spec(),
                    self.workload.copies.vals_spec(),
                    pre_imp_vals,
                    self._ghost_held@,
                    self._ghost_priv@,
                    self._ghost_commit@,
                    block,
                ));
            };
            assert forall|t: (QueueId, RequestId), j: int|
                self.workload.copies.map_view().dom().contains(t)
                    && 0 <= j < self.workload.copies.map_view()[t]@.len()
                    && is_load_fill(#[trigger] self.workload.copies.map_view()[t]@[j])
            implies Some(self.workload.copies.map_view()[t]@[j].write) != Some(block) by {
                lemma_load_fill_refs(old(self).workload.copies, pre_cache_vals, t, j);
            };
            lemma_fills_visible_cache(
                self.workload.copies.map_view(),
                pre_cache_map,
                self.store.cache.map_view(),
                self.topology.sessions.map_view(),
                Some(block),
            );

            // 5. `imported_sources_wf`, `imported_by_block_wf`, and `unheld_imported_sound`.
            lemma_promote_imported_maps_wf(
                pre_imp,
                self.handoffs.imported_sources,
                pre_rev,
                self.handoffs.imported_by_block,
                imp_key,
                block,
                self.store.blocks@,
                self.workload.owners.map_view(),
                self.topology.sessions.map_view(),
            );
            assert(super::unheld_imported_sound(
                self.store.blocks@,
                self.handoffs.imported_sources,
                self.read_sets.unheld_imported,
            )) by {
                assert forall|k2: ImportSourceKey|
                    #[trigger] self.handoffs.imported_sources.dom_spec().contains(k2)
                implies {
                    let b2 = self.handoffs.imported_sources.map_view()[k2];
                    ((b2 as int) < self.store.blocks@.len()
                        && self.store.blocks@[b2 as int].is_some()
                        && self.store.blocks@[b2 as int].unwrap().refs == 1)
                        ==> super::unheld_imported_has(
                            self.read_sets.unheld_imported,
                            (k2.client, self.store.blocks@[b2 as int].unwrap().region_spec()),
                            k2,
                        )
                } by {
                    assert(k2 != imp_key);
                    assert(pre_imp.dom_spec().contains(k2));
                    let b2 = pre_imp.map_view()[k2];
                    if (b2 as int) < self.store.blocks@.len()
                        && self.store.blocks@[b2 as int].is_some()
                        && self.store.blocks@[b2 as int].unwrap().refs == 1
                    {
                        assert(super::unheld_imported_has(
                            pre_ui,
                            (k2.client, self.store.blocks@[b2 as int].unwrap().region_spec()),
                            k2,
                        ));
                    }
                };
            };
        }
        self.mark_block_unheld(block);
    }

    /// Synchronous commit path for a cross-representation imported block mounted as
    /// `Held::Shared(bid)` in `self.handoffs.imported_sources` for `queue.0`.
    ///
    /// - Returns `Ok(None)` when `(queue.0, owner, class, at)` holds `Held::Private(_)`, deferring
    ///   unchanged to the standard private-block `Deferred::Commit` path.
    /// - Returns `Ok(Some(Completion::Committed))` after atomically promoting `bid` from
    ///   `self.handoffs.imported_sources` into `self.store.cache` under `key` (and triggering dual-arena
    ///   `publish_block_if_dual` when non-trial), or `Ok(Some(Completion::Duplicate))` under R4
    ///   when `key` is already cached in `bid`'s region (or with a mismatched class).
    /// - Returns `Err(Cause)` on R1 violations, non-empty `after`, already-cached `Held::Shared`
    ///   blocks, class/client mismatches, non-committable blocks, or concurrent in-flight imports
    ///   waiting to mount the same `imported_sources` entry.
    pub(crate) fn commit_imported(
        &mut self,
        queue: QueueId,
        (owner, class, at): (OwnerId, u8, u32),
        key: Key,
        tokens: u16,
        after: &Stamps,
    ) -> (res: Taken)
        requires
            old(self).inv(),
        ensures
            final(self).inv(),
            final(self)._ghost_held@ == old(self)._ghost_held@,
            final(self)._ghost_priv@ == old(self)._ghost_priv@,
            final(self)._ghost_commit@ == old(self)._ghost_commit@,
            super::keeps_outputs(*old(self), *final(self)),
            final(self).workload.now == old(self).workload.now,
            final(self).topology.regions@.len() == old(self).topology.regions@.len(),
    {
        let client = queue.0;
        let oidx = match self.workload.settled(client, owner) {
            Ok(i) => i,
            Err(c) => return Err(c),
        };
        if let Err(c) = self.topology.class(client, class) {
            return Err(c);
        }
        if let Err(c) = self.workload.stamped(client, after) {
            return Err(c);
        }
        if (class as usize) >= self.workload.owners.val_at(oidx).tables.len() {
            return Err(Cause::Position);
        }
        let bid = match table_get(self.workload.owners.val_at(oidx).tables[class as usize].as_slice(), at) {
            Some(Held::Private(_)) => return Ok(None),
            Some(Held::Shared(id)) => id,
            None => return Err(Cause::Position),
        };
        if !after.is_empty() {
            return Err(Cause::Position);
        }

        // Locate the unique `imported_sources` entry backing `bid` in O(1) (`imp <= 1`).
        let found_imp = self.handoffs.imported_source_key(bid);
        let imp_key = match found_imp {
            Some(k) if k.client == client && k.class == class => k,
            _ => return Err(Cause::Position),
        };
        if !self.store.committable(bid) {
            return Err(Cause::Class);
        }
        if self.has_inflight_import_reuse(&imp_key) {
            return Err(Cause::Position);
        }

        let region = self.store.region(bid);
        let found_cache = self.store.cache_find(&key);
        let cached = match found_cache {
            Some(cidx0) => {
                self.store.cache.val_at(cidx0).class != class
                    || self.entry_has_copy_for(client, cidx0, region, bid)
            }
            None => false,
        };
        if cached {
            return Ok(Some(Completion::Duplicate));
        }

        let maker = self.topology.made_by(client);
        let cidx = self.cache_ensure(key, class, tokens);
        proof {
            self.handoffs.imported_sources.lemma_wf_lens();
            let idx0 = choose|i: int|
                0 <= i < self.handoffs.imported_sources.keys_spec().len()
                    && self.handoffs.imported_sources.keys_spec()[i] == imp_key;
            self.handoffs.imported_sources.lemma_map_view_at(idx0);
            reveal(imported_sources_wf);
            assert(imported_entry_wf(
                self.handoffs.imported_sources.keys_spec()[idx0],
                self.handoffs.imported_sources.vals_spec()[idx0],
                self.store.blocks@,
                self.workload.owners.map_view(),
                self.topology.sessions.map_view(),
            ));
            assert(self.topology.sessions.dom_spec().contains(client));
            assert(spec_visible_client(self.topology.sessions.map_view(), maker, client));
            assert forall|d: int|
                0 <= d < self.store.cache.vals_spec()[cidx as int].device@.len()
            implies {
                let ob = (#[trigger] self.store.cache.vals_spec()[cidx as int].device@[d]).0;
                self.store.blocks@[ob as int].unwrap().region_spec()
                    != self.store.blocks@[bid as int].unwrap().region_spec()
            } by {
                if old(self).store.cache.dom_spec().contains(key) {
                    let cidx0 = found_cache.unwrap();
                    self.store.cache.lemma_wf_facts();
                    old(self).store.cache.lemma_wf_facts();
                    assert(self.store.cache.keys_spec() == old(self).store.cache.keys_spec());
                    assert(self.store.cache.vals_spec() == old(self).store.cache.vals_spec());
                    assert(cidx == cidx0);
                    let ob = self.store.cache.vals_spec()[cidx as int].device@[d].0;
                    assert(old(self).store.region_spec(ob) != region);
                }
            };
        }
        self.promote_imported_swap(client, imp_key, bid, cidx, maker);
        self.set_block_cached(bid, Some(key));
        if maker.is_none() {
            self.publish_block_if_dual(owner, class, at, bid);
        }
        Ok(Some(Completion::Committed))
    }

    // -------------------------------------------------------------------------
    // Streaming KV follow (same-host & single-borrow cross-host)
    // -------------------------------------------------------------------------

    /// A shared entry or a committed private entry may supply a streaming import.
    spec fn readable(&self, held: Held) -> bool {
        let b = held.block_id_spec() as int;
        !held.is_private_spec() || (b < self.store.blocks@.len()
            && self.store.blocks@[b].is_some() && self.store.blocks@[b].unwrap().committed)
    }

    fn shareable(&self, held: Held) -> (ready: bool)
        ensures
            ready == self.readable(held),
    {
        !held.is_private() || self.store.committed(held.block_id())
    }

    /// The outstanding interval usually begins beyond a long prefix that the destination
    /// already owns. Seek directly to its first possible source entry. The bounds are `u64`
    /// and inclusive, since the lent blocks that meet an importing range may lie past the last
    /// `u32` position when the lender's blocks are smaller.
    fn readable_in(&self, table: &[(u32, Held)], first: u64, last: u64) -> (ready: bool)
        requires
            super::table_sorted(table@),
        ensures
            ready == (exists|i: int| 0 <= i < table@.len()
                && first <= (#[trigger] table@[i]).0 <= last
                && self.readable(table@[i].1)),
    {
        let mut lo = 0usize;
        let mut hi = table.len();
        while lo < hi
            invariant
                super::table_sorted(table@),
                0 <= lo <= hi <= table@.len(),
                forall|i: int| 0 <= i < lo ==> (#[trigger] table@[i]).0 < first,
                forall|i: int| hi <= i < table@.len() ==> (#[trigger] table@[i]).0 >= first,
            decreases hi - lo,
        {
            let mid = lo + (hi - lo) / 2;
            if (table[mid].0 as u64) < first {
                proof {
                    assert forall|i: int| 0 <= i <= mid implies (#[trigger] table@[i]).0 < first by {
                        if i < mid {
                            assert(table@[i].0 < table@[mid as int].0);
                        }
                    };
                }
                lo = mid + 1;
            } else {
                proof {
                    assert forall|i: int| mid <= i < table@.len() implies (#[trigger] table@[i]).0 >= first by {
                        if i > mid {
                            assert(table@[i].0 > table@[mid as int].0);
                        }
                    };
                }
                hi = mid;
            }
        }

        while lo < table.len()
            invariant
                super::table_sorted(table@),
                0 <= lo <= table@.len(),
                forall|i: int| 0 <= i < lo ==> (#[trigger] table@[i]).0 < first || !self.readable(table@[i].1),
                forall|i: int| lo <= i < table@.len() ==> (#[trigger] table@[i]).0 >= first,
            decreases table@.len() - lo,
        {
            let (pos, held) = table[lo];
            if pos as u64 > last {
                proof {
                    assert forall|i: int| lo <= i < table@.len() implies (#[trigger] table@[i]).0 > last by {
                        if i > lo {
                            assert(table@[i].0 > table@[lo as int].0);
                        }
                    };
                }
                return false;
            }
            if self.shareable(held) {
                proof {
                    assert(self.readable(table@[lo as int].1));
                }
                return true;
            }
            lo = lo + 1;
        }
        false
    }

    /// The lender's blocks `(first, last)`, both inclusive, that hold a request position of
    /// the importing blocks `range = (class, at, count)`, when one importing block of the class
    /// covers `sizes.0` request positions and one lent block `sizes.1`: the first lent block
    /// [`crate::storage::covering`] names for block `at` and the last it names for the range's
    /// last block. An importing table ends at position `u32::MAX`.
    spec fn lent_span(range: (u8, u32, u32), sizes: (u32, u32)) -> (int, int) {
        let o = crate::storage::spec_block_positions(sizes.0);
        let t = crate::storage::spec_block_positions(sizes.1);
        let end = range.1 as int + range.2 as int - 1;
        let last = if end > u32::MAX as int { u32::MAX as int } else { end };
        ((range.1 as int * o) / t, ((last + 1) * o - 1) / t)
    }

    /// No lent block of the lender's `tables` that holds a request position of the importing
    /// range `range` is readable, at the block sizes `sizes` ([`Self::lent_span`]).
    spec fn no_readable(&self, tables: Seq<Vec<(u32, Held)>>, range: (u8, u32, u32), sizes: (u32, u32)) -> bool {
        let c = range.0 as int;
        let span = Self::lent_span(range, sizes);
        c < tables.len() && range.2 > 0 ==> forall|i: int| 0 <= i < tables[c]@.len()
            && span.0 <= (#[trigger] tables[c]@[i]).0 <= span.1
            ==> !self.readable(tables[c]@[i].1)
    }

    /// Per remaining range of follow `fl` of session `client` from a lender of this pool, the
    /// request positions one block of the range's class covers at the importing owner and at
    /// the lender ([`Self::block_positions`]).
    fn follow_sizes(&self, client: ClientId, fl: &Follow) -> (sizes: Vec<(u32, u32)>)
        requires
            self.inv(),
        ensures
            sizes@.len() == fl.remaining@.len(),
    {
        let mut sizes: Vec<(u32, u32)> = Vec::with_capacity(fl.remaining.len());
        let mut r: usize = 0;
        while r < fl.remaining.len()
            invariant
                self.inv(),
                0 <= r <= fl.remaining@.len(),
                sizes@.len() == r,
            decreases fl.remaining@.len() - r,
        {
            let class = fl.remaining[r].0;
            sizes.push((
                self.block_positions(client, class),
                self.block_positions(fl.lender.session, class),
            ));
            r = r + 1;
        }
        sizes
    }

    /// Only a lent block that holds a request position of a remaining range can start a local
    /// batch, at the block sizes `sizes` of each remaining range ([`Self::follow_sizes`]). Check
    /// the current tables after settlement so that a delayed stamp, a completed load or a newly
    /// released destination needs no separate notification or invalidation.
    ///
    /// A readable lent block wakes the follow even when another lent block an importing block
    /// also reads is not readable yet ([`Self::follow_batch`] then copies nothing): the check
    /// only spares the follows whose lender committed nothing they read.
    fn follow_ready(&self, fl: &Follow, sizes: &[(u32, u32)]) -> (ready: bool)
        requires
            self.inv(),
            sizes@.len() == fl.remaining@.len(),
        ensures
            !ready ==> {
                let key = (fl.lender.session, fl.lender.owner);
                let tables = self.workload.owners.map_view()[key].tables@;
                &&& self.workload.owners.dom_spec().contains(key)
                &&& !self.workload.owners.map_view()[key].moving
                &&& forall|r: int| 0 <= r < fl.remaining@.len() ==>
                    self.no_readable(tables, #[trigger] fl.remaining@[r], sizes@[r])
            },
    {
        let key = (fl.lender.session, fl.lender.owner);
        let idx = match self.workload.settled(key.0, key.1) {
            Ok(idx) => idx,
            Err(_) => return true,
        };
        proof {
            self.workload.owners.lemma_map_view_at(idx as int);
        }
        let source = self.workload.owners.val_at(idx);
        if source.moving || self.workload.groups_find(key.0, source.group).is_none() {
            return true;
        }
        let tables = &source.tables;
        let mut r = 0usize;
        while r < fl.remaining.len()
            invariant
                self.inv(),
                self.workload.owners.dom_spec().contains(key),
                tables@ == self.workload.owners.map_view()[key].tables@,
                sizes@.len() == fl.remaining@.len(),
                0 <= r <= fl.remaining@.len(),
                forall|k: int| 0 <= k < r ==>
                    self.no_readable(tables@, #[trigger] fl.remaining@[k], sizes@[k]),
            decreases fl.remaining@.len() - r,
        {
            let (class, start, count) = fl.remaining[r];
            let (own, other) = sizes[r];
            if count > 0 && (class as usize) < tables.len() {
                // The range's last importing block; no table holds one past `u32::MAX`.
                let last = if start as u64 + count as u64 - 1 > u32::MAX as u64 {
                    u32::MAX
                } else {
                    start + (count - 1)
                };
                let (first_lent, _) = crate::storage::covering(start, own, other);
                let (_, last_lent) = crate::storage::covering(last, own, other);
                proof {
                    assert(Self::lent_span(fl.remaining@[r as int], sizes@[r as int])
                        == (first_lent as int, last_lent as int));
                }
                if self.readable_in(tables[class as usize].as_slice(), first_lent, last_lent) {
                    return true;
                }
            }
            r = r + 1;
        }
        false
    }

    /// Whether every lent block `first..=last` of class `class` is ready to be read: committed
    /// by a lender of this pool (`reads_index`, [`Self::committed_blocks`]), or announced by a
    /// lender of another host (`announced`, `remote`). No table holds a block past `u32::MAX`.
    fn lent_ready(
        reads_index: &crate::collections::DenseMap<u64, (BlockId, bool)>,
        (announced, remote): (&[(u8, u32, u32)], bool),
        class: u8,
        (first, last): (u64, u64),
    ) -> (ready: bool)
        requires
            reads_index.wf(),
    {
        let mut q = first;
        while q <= last
            invariant
                reads_index.wf(),
            decreases last - q,
        {
            if q > u32::MAX as u64 {
                return false;
            }
            let found = if remote {
                contains_lent(announced, class, q as u32)
            } else {
                reads_index.contains_key(&Self::lent_block_key(class, q as u32))
            };
            if !found {
                return false;
            }
            if q == last {
                break;
            }
            q = q + 1;
        }
        true
    }

    /// The blocks of a remote lender's `ready` blocks that follow `fl` of session `client` may
    /// still read once the runs `wanted` are dispatched. A lent block stays while an importing
    /// block that holds one of its request positions, `covering(position, other, own)`, lies in
    /// no dispatched run: that block's copy reads it later. With equal block sizes a lent block
    /// stays unless the importing block at its own position was dispatched.
    fn unread_remote(
        &self,
        client: ClientId,
        ready: &[(u8, u32, u32)],
        wanted: &[(u8, u32, u32, u8, u32)],
    ) -> Vec<(u8, u32, u32)>
        requires
            self.inv(),
    {
        let mut kept: Vec<(u8, u32, u32)> = Vec::new();
        let mut i: usize = 0;
        while i < ready.len()
            invariant
                self.inv(),
                0 <= i <= ready@.len(),
            decreases ready@.len() - i,
        {
            let (class, position, other) = ready[i];
            let own = self.block_positions(client, class);
            let (first, last) = crate::storage::covering(position, other, own);
            // No importing table holds a block past `u32::MAX`, so none reads from there.
            let mut read = false;
            let mut p = first;
            while p <= last && p <= u32::MAX as u64
                decreases last - p,
            {
                if !wanted_contains(wanted, class, p as u32) {
                    read = true;
                    break;
                }
                if p == last {
                    break;
                }
                p = p + 1;
            }
            if read {
                kept.push(ready[i]);
            }
            i = i + 1;
        }
        kept
    }

    /// The importing owner's blocks the next batch of follow `fl` copies, as runs `(class, at,
    /// count, region, size)` in the order of the lender's `ready` blocks `(class, position,
    /// other)`, where `other` is the request positions one lent block of the class covers.
    ///
    /// A ready lent block at `position` holds request positions of the importing blocks
    /// `covering(position, other, own)`, where one block of the class covers `own` request
    /// positions at the importing owner ([`Self::block_positions`]). Such an importing block is
    /// copied once it lies in a remaining range, the owner holds no entry for it, no copy in
    /// flight writes for it (`writing`), and every lent block its copy reads, `covering(at, own,
    /// other)`, is ready ([`Self::lent_ready`]). With equal block sizes both ranges are the
    /// block's own position, so the lent block at a position fills the importing block at the
    /// same position.
    ///
    /// Each ready block is visited once and meets `other / own + 1` importing blocks at most, so
    /// an open-ended follow (`count = u32::MAX - at`) stays O(|ready| * |remaining|) per step.
    fn follow_batch(
        &self,
        (client, group): (ClientId, GroupId),
        fl: &Follow,
        reads_index: &crate::collections::DenseMap<u64, (BlockId, bool)>,
        ready: &[(u8, u32, u32)],
        writing: &[(u8, u32)],
    ) -> (wanted: Vec<(u8, u32, u32, u8, u32)>)
        requires
            self.inv(),
            reads_index.wf(),
        ensures
            wanted@.len() > 0 ==> self.workload.groups.dom_spec().contains((client, group)),
    {
        let remote = fl.lender.endpoint.is_some();
        let mut wanted: Vec<(u8, u32, u32, u8, u32)> = Vec::new();
        let mut pi: usize = 0;
        while pi < ready.len()
            invariant
                self.inv(),
                reads_index.wf(),
                0 <= pi <= ready@.len(),
                wanted@.len() > 0 ==> self.workload.groups.dom_spec().contains((client, group)),
            decreases ready@.len() - pi,
        {
            let (class, position, other) = ready[pi];
            let own = self.block_positions(client, class);
            let (first, last) = crate::storage::covering(position, other, own);
            let mut p = first;
            while p <= last && p <= u32::MAX as u64
                invariant
                    self.inv(),
                    reads_index.wf(),
                    wanted@.len() > 0 ==> self.workload.groups.dom_spec().contains((client, group)),
                decreases last - p,
            {
                let at = p as u32;
                if in_ranges(fl.remaining.as_slice(), class, at)
                    && !wanted_contains(wanted.as_slice(), class, at)
                    && self.unheld_positions(client, fl.owner, class, at, 1)
                    && !contains_pos(writing, class, at)
                    && Self::lent_ready(
                        reads_index,
                        (ready, remote),
                        class,
                        crate::storage::covering(at, own, other),
                    )
                {
                    if let Ok(found) = self.topology.class(client, class) {
                        if let Ok(region) = self.workload.region(client, group, class) {
                            coalesce_wanted(&mut wanted, class, at, region, found.units);
                        }
                    }
                }
                if p == last {
                    break;
                }
                p = p + 1;
            }
            pi = pi + 1;
        }
        wanted
    }

    /// Advances one streaming follow `task`, launching the next batch of committed blocks
    /// (or completing with `Completion::Followed { done: true }` if finished/closed, or
    /// `Completion::Shortage` if the target region is short).
    ///
    /// Verified invariant: for a same-host follow (`lender.endpoint.is_none()`), every read
    /// block comes strictly from [`Self::committed_blocks`] (proven `block_is_committed_spec`).
    #[verifier::spinoff_prover]
    pub(crate) fn advance_follow(&mut self, task: (QueueId, RequestId))
        requires
            old(self).inv(),
        ensures
            final(self).inv(),
            held_eq(final(self)._ghost_held@, old(self)._ghost_held@),
            held_eq(final(self)._ghost_priv@, old(self)._ghost_priv@),
            held_eq(final(self)._ghost_commit@, old(self)._ghost_commit@),
            super::keeps_outputs(*old(self), *final(self)),
            final(self).workload.now == old(self).workload.now,
            final(self).topology.regions@.len() == old(self).topology.regions@.len(),
            final(self).workload.owners.dom_spec() =~= old(self).workload.owners.dom_spec(),
            super::borrows_preserved(*old(self), *final(self)),
            super::live_copies_preserved(*old(self), *final(self)),
            super::closed_sessions_placing_clean(*old(self), *final(self)),
    {
        if self.workload.copies_find(task).is_some() {
            proof {
                super::lemma_preserved_refl(*self);
                super::lemma_closed_sessions_placing_clean_refl(*self);
            }
            return;
        }
        if let Some(idx) = self.handoffs.follows_find(task) {
            let fl = self.handoffs.follows.val_at(idx);
            if !fl.in_flight && !fl.closing && fl.remaining.len() > 0
                && fl.lender.endpoint.is_none()
                && self.workload.settled(task.0.0, fl.owner).is_ok()
            {
                let sizes = self.follow_sizes(task.0.0, fl);
                if !self.follow_ready(fl, sizes.as_slice()) {
                    proof {
                        super::lemma_preserved_refl(*self);
                        super::lemma_closed_sessions_placing_clean_refl(*self);
                    }
                    return;
                }
            }
        }
        let mut fl = match self.follows_remove(task) {
            Some(f) => f,
            None => {
                proof {
                    super::lemma_reclaim_frame_preserves(*old(self), *self);
                    super::lemma_reclaim_frame_closed_placing(*old(self), *self);
                }
                return;
            }
        };
        if fl.in_flight {
            self.follows_insert(task, fl);
            proof {
                super::lemma_reclaim_frame_preserves(*old(self), *self);
                super::lemma_reclaim_frame_closed_placing(*old(self), *self);
            }
            return;
        }
        let client = task.0.0;
        let is_remote = fl.lender.endpoint.is_some();
        let group = match self.workload.settled(client, fl.owner) {
            Ok(oidx) => self.workload.owners.val_at(oidx).group,
            Err(_) => {
                if is_remote {
                    self.outbox.asked.push_back(super::machine::Output::StopFollowRemote {
                        queue: task.0,
                        request: task.1,
                    });
                }
                self.complete(
                    task.0,
                    task.1,
                    Completion::Followed {
                        blocks: Vec::new(),
                        pages: Vec::new(),
                        done: true,
                    },
                );
                proof {
                    super::lemma_reclaim_frame_preserves(*old(self), *self);
                    super::lemma_reclaim_frame_closed_placing(*old(self), *self);
                }
                return;
            }
        };
        let memory = self.memory(client, group);

        let mut reads_index: crate::collections::DenseMap<u64, (BlockId, bool)> =
            crate::collections::DenseMap::new();
        // The lender's ready blocks, each with the request positions one block of its class
        // covers at the lender ([`Self::follow_batch`]).
        let mut ready_positions: Vec<(u8, u32, u32)> = Vec::new();
        proof {
            reveal(reads_index_live);
        }
        if !is_remote {
            let committed = match self.committed_blocks(fl.lender.session, fl.lender.owner) {
                Some((_, blocks)) => blocks,
                None => {
                    self.complete(
                        task.0,
                        task.1,
                        Completion::Followed {
                            blocks: Vec::new(),
                            pages: Vec::new(),
                            done: true,
                        },
                    );
                    proof {
                        super::lemma_reclaim_frame_preserves(*old(self), *self);
                        super::lemma_reclaim_frame_closed_placing(*old(self), *self);
                    }
                    return;
                }
            };
            reads_index = Self::index_lent_blocks(&committed, Ghost(self.store.blocks@));
            let mut ci: usize = 0;
            while ci < committed.len()
                invariant
                    self.inv(),
                    0 <= ci <= committed@.len(),
                decreases committed@.len() - ci,
            {
                let (c, p, _, _) = committed[ci];
                ready_positions.push((c, p, self.block_positions(fl.lender.session, c)));
                ci = ci + 1;
            }
        } else {
            let mut ri: usize = 0;
            while ri < fl.remote_ready.len()
                invariant
                    0 <= ri <= fl.remote_ready@.len(),
                decreases fl.remote_ready@.len() - ri,
            {
                ready_positions.push(fl.remote_ready[ri]);
                ri = ri + 1;
            }
        }

        // The positions of the owner that copies in flight write for, read once for the whole
        // batch: nothing below changes the copies in flight before the batch is launched, and a
        // read per ready position would cost every copy of the session times the batch's blocks.
        let writing = self.writes_in_flight(client, fl.owner);

        let batch_wanted = self.follow_batch(
            (client, group),
            &fl,
            &reads_index,
            ready_positions.as_slice(),
            writing.as_slice(),
        );
        proof {
            if batch_wanted@.len() > 0 {
                assert(self.workload.groups.dom_spec().contains((client, group)));
                assert(memory.0 != 0);
            }
        }

        if batch_wanted.len() == 0 {
            if fl.remaining.len() == 0 || fl.closing {
                if is_remote {
                    self.outbox.asked.push_back(super::machine::Output::StopFollowRemote {
                        queue: task.0,
                        request: task.1,
                    });
                }
                self.complete(
                    task.0,
                    task.1,
                    Completion::Followed {
                        blocks: Vec::new(),
                        pages: Vec::new(),
                        done: true,
                    },
                );
            } else {
                self.follows_insert(task, fl);
            }
            proof {
                super::lemma_reclaim_frame_preserves(*old(self), *self);
                super::lemma_reclaim_frame_closed_placing(*old(self), *self);
            }
            return;
        }

        let owner = fl.owner;
        let transport = fl.transport;
        let lender = clone_lender(&fl.lender);
        let ghost before_launch = *self;
        proof {
            super::lemma_reclaim_frame_preserves(*old(self), before_launch);
        }
        // A follow reads committed blocks only, so every lent block a batch's block covers is
        // committed: no class's lent blocks end short of it.
        let no_ends: Vec<(u8, u64)> = Vec::new();
        let launch = self.launch_import_batch(
            task.0,
            task.1,
            (owner, group, memory),
            batch_wanted.as_slice(),
            (lender, true, transport, true),
            (&reads_index, no_ends.as_slice()),
        );
        let ghost after_launch = *self;
        match launch {
            BatchLaunch::Shortage => {
                if is_remote {
                    self.outbox.asked.push_back(super::machine::Output::StopFollowRemote {
                        queue: task.0,
                        request: task.1,
                    });
                }
                self.complete(
                    task.0,
                    task.1,
                    Completion::Shortage {
                        owner: Some(owner),
                        rollback_pages: Vec::new(),
                    },
                );
            }
            BatchLaunch::Reused(blocks, runs) => {
                fl.remaining = subtract_wanted(fl.remaining, batch_wanted.as_slice());
                if is_remote {
                    fl.remote_ready = self.unread_remote(
                        client,
                        fl.remote_ready.as_slice(),
                        batch_wanted.as_slice(),
                    );
                }
                let done = fl.remaining.len() == 0 || fl.closing;
                if done {
                    if is_remote {
                        self.outbox.asked.push_back(super::machine::Output::StopFollowRemote {
                            queue: task.0,
                            request: task.1,
                        });
                    }
                } else {
                    self.follows_insert(task, fl);
                }
                self.complete(task.0, task.1, Completion::Followed { blocks, pages: runs, done });
            }
            BatchLaunch::Started => {
                fl.remaining = subtract_wanted(fl.remaining, batch_wanted.as_slice());
                if is_remote {
                    fl.remote_ready = self.unread_remote(
                        client,
                        fl.remote_ready.as_slice(),
                        batch_wanted.as_slice(),
                    );
                }
                fl.in_flight = true;
                self.follows_insert(task, fl);
            }
        }
        proof {
            super::lemma_reclaim_frame_closed_placing(*old(self), before_launch);
            assert(before_launch.topology.sessions.dom_spec().contains(client)) by {
                assert(before_launch.workload.owners.dom_spec().contains((client, owner)));
                assert(before_launch.workload.owners.map_view().dom()
                    =~= before_launch.workload.owners.dom_spec());
                assert(before_launch.topology.sessions.map_view().dom()
                    =~= before_launch.topology.sessions.dom_spec());
            };
            assert(super::closed_sessions_placing_clean(before_launch, after_launch)) by {
                assert forall|c: ClientId|
                    !before_launch.topology.sessions.dom_spec().contains(c)
                        && !super::client_is_placing(before_launch.paging.placing, c)
                    implies !#[trigger] super::client_is_placing(after_launch.paging.placing, c)
                by {
                    assert(c != client);
                    if super::client_is_placing(after_launch.paging.placing, c) {
                        let i = choose|i: int|
                            0 <= i < after_launch.paging.placing.vals_spec().len()
                                && (#[trigger] after_launch.paging.placing.vals_spec()[i]).queue.0
                                    == c;
                        let t = (
                            after_launch.paging.placing.vals_spec()[i].queue,
                            after_launch.paging.placing.vals_spec()[i].request,
                        );
                        assert(t != task);
                        assert(super::task_is_placing(after_launch.paging.placing, t));
                        assert(super::task_is_placing(before_launch.paging.placing, t));
                        let j = choose|j: int|
                            0 <= j < before_launch.paging.placing.vals_spec().len()
                                && (#[trigger] before_launch.paging.placing.vals_spec()[j]).queue
                                    == t.0
                                && before_launch.paging.placing.vals_spec()[j].request == t.1;
                        assert(before_launch.paging.placing.vals_spec()[j].queue.0 == c);
                    }
                };
            };
            super::lemma_reclaim_frame_closed_placing(after_launch, *self);
            super::lemma_closed_sessions_placing_clean_trans(*old(self), before_launch, after_launch);
            super::lemma_closed_sessions_placing_clean_trans(*old(self), after_launch, *self);
            super::lemma_borrows_preserved_trans(*old(self), before_launch, after_launch);
            super::lemma_live_copies_preserved_trans(*old(self), before_launch, after_launch);
            super::lemma_reclaim_frame_preserves(after_launch, *self);
            super::lemma_borrows_preserved_trans(*old(self), after_launch, *self);
            super::lemma_live_copies_preserved_trans(*old(self), after_launch, *self);
        }
    }

    /// Wakes all idle same-host follows and cross-host peer follows (e.g. after `settle` or
    /// `Finish`). Zero-cost fast path when no follows are active.
    pub(crate) fn advance_all_follows(&mut self)
        requires
            old(self).inv(),
        ensures
            final(self).inv(),
            held_eq(final(self)._ghost_held@, old(self)._ghost_held@),
            held_eq(final(self)._ghost_priv@, old(self)._ghost_priv@),
            held_eq(final(self)._ghost_commit@, old(self)._ghost_commit@),
            super::keeps_outputs(*old(self), *final(self)),
            final(self).workload.now == old(self).workload.now,
            final(self).topology.regions@.len() == old(self).topology.regions@.len(),
            final(self).workload.owners.dom_spec() =~= old(self).workload.owners.dom_spec(),
            super::borrows_preserved(*old(self), *final(self)),
            super::live_copies_preserved(*old(self), *final(self)),
            super::closed_sessions_placing_clean(*old(self), *final(self)),
    {
        if self.handoffs.follows.len() == 0 && self.handoffs.peer_follows.len() == 0 {
            proof {
                super::lemma_preserved_refl(*self);
                super::lemma_closed_sessions_placing_clean_refl(*self);
            }
            return;
        }
        let mut tasks: Vec<(QueueId, RequestId)> = Vec::new();
        let mut i: usize = 0;
        while i < self.handoffs.follows.len()
            invariant
                self.inv(),
                *self == *old(self),
                0 <= i <= self.handoffs.follows.keys_spec().len(),
            decreases self.handoffs.follows.keys_spec().len() - i,
        {
            let fl = self.handoffs.follows.val_at(i);
            if !fl.in_flight && fl.lender.endpoint.is_none() {
                tasks.push(*self.handoffs.follows.key_at(i));
            }
            i = i + 1;
        }
        proof {
            super::lemma_preserved_refl(*self);
            super::lemma_closed_sessions_placing_clean_refl(*self);
        }
        let mut ti: usize = 0;
        while ti < tasks.len()
            invariant
                self.inv(),
                held_eq(self._ghost_held@, old(self)._ghost_held@),
                held_eq(self._ghost_priv@, old(self)._ghost_priv@),
                held_eq(self._ghost_commit@, old(self)._ghost_commit@),
                super::keeps_outputs(*old(self), *self),
                self.workload.now == old(self).workload.now,
                self.topology.regions@.len() == old(self).topology.regions@.len(),
                self.workload.owners.dom_spec() =~= old(self).workload.owners.dom_spec(),
                super::borrows_preserved(*old(self), *self),
                super::live_copies_preserved(*old(self), *self),
                super::closed_sessions_placing_clean(*old(self), *self),
                0 <= ti <= tasks@.len(),
            decreases tasks@.len() - ti,
        {
            let ghost pre_af = *self;
            self.advance_follow(tasks[ti]);
            proof {
                super::lemma_closed_sessions_placing_clean_trans(*old(self), pre_af, *self);
                super::lemma_borrows_preserved_trans(*old(self), pre_af, *self);
                super::lemma_live_copies_preserved_trans(*old(self), pre_af, *self);
            }
            ti = ti + 1;
        }
        let ghost after_follows = *self;
        let mut peers: Vec<(u64, ClientId, OwnerId)> = Vec::new();
        let mut pi: usize = 0;
        while pi < self.handoffs.peer_follows.len()
            invariant
                self.inv(),
                *self == after_follows,
                0 <= pi <= self.handoffs.peer_follows.keys_spec().len(),
            decreases self.handoffs.peer_follows.keys_spec().len() - pi,
        {
            peers.push(*self.handoffs.peer_follows.key_at(pi));
            pi = pi + 1;
        }
        let mut pj: usize = 0;
        while pj < peers.len()
            invariant
                self.inv(),
                held_eq(self._ghost_held@, old(self)._ghost_held@),
                held_eq(self._ghost_priv@, old(self)._ghost_priv@),
                held_eq(self._ghost_commit@, old(self)._ghost_commit@),
                super::keeps_outputs(*old(self), *self),
                self.workload.now == old(self).workload.now,
                self.topology.regions@.len() == old(self).topology.regions@.len(),
                self.workload.owners.dom_spec() =~= old(self).workload.owners.dom_spec(),
                super::borrows_preserved(*old(self), *self),
                super::live_copies_preserved(*old(self), *self),
                super::closed_sessions_placing_clean(*old(self), *self),
                0 <= pj <= peers@.len(),
            decreases peers@.len() - pj,
        {
            let ghost pre_apf = *self;
            self.advance_peer_follow(peers[pj]);
            proof {
                super::lemma_closed_sessions_placing_clean_trans(*old(self), pre_apf, *self);
                super::lemma_borrows_preserved_trans(*old(self), pre_apf, *self);
                super::lemma_live_copies_preserved_trans(*old(self), pre_apf, *self);
            }
            pj = pj + 1;
        }
    }

    /// Wakes same-host follows and cross-host peer follows watching lender `(client, owner)`
    /// after newly committed or pinned blocks appear in its table.
    pub(crate) fn notify_committed(&mut self, client: ClientId, owner: OwnerId)
        requires
            old(self).inv(),
        ensures
            final(self).inv(),
            held_eq(final(self)._ghost_held@, old(self)._ghost_held@),
            held_eq(final(self)._ghost_priv@, old(self)._ghost_priv@),
            held_eq(final(self)._ghost_commit@, old(self)._ghost_commit@),
            super::keeps_outputs(*old(self), *final(self)),
            final(self).workload.now == old(self).workload.now,
            final(self).topology.regions@.len() == old(self).topology.regions@.len(),
    {
        if self.handoffs.follows.len() == 0 && self.handoffs.peer_follows.len() == 0 {
            return;
        }
        let mut tasks: Vec<(QueueId, RequestId)> = Vec::new();
        let mut i: usize = 0;
        while i < self.handoffs.follows.len()
            invariant
                self.inv(),
                0 <= i <= self.handoffs.follows.keys_spec().len(),
            decreases self.handoffs.follows.keys_spec().len() - i,
        {
            let fl = self.handoffs.follows.val_at(i);
            if !fl.in_flight
                && fl.lender.endpoint.is_none()
                && fl.lender.session == client
                && fl.lender.owner.0 == owner.0
            {
                tasks.push(*self.handoffs.follows.key_at(i));
            }
            i = i + 1;
        }
        let mut ti: usize = 0;
        while ti < tasks.len()
            invariant
                self.inv(),
                held_eq(self._ghost_held@, old(self)._ghost_held@),
                held_eq(self._ghost_priv@, old(self)._ghost_priv@),
                held_eq(self._ghost_commit@, old(self)._ghost_commit@),
                super::keeps_outputs(*old(self), *self),
                self.workload.now == old(self).workload.now,
                self.topology.regions@.len() == old(self).topology.regions@.len(),
                0 <= ti <= tasks@.len(),
            decreases tasks@.len() - ti,
        {
            self.advance_follow(tasks[ti]);
            ti = ti + 1;
        }
        let mut peers: Vec<(u64, ClientId, OwnerId)> = Vec::new();
        let mut pi: usize = 0;
        while pi < self.handoffs.peer_follows.len()
            invariant
                self.inv(),
                0 <= pi <= self.handoffs.peer_follows.keys_spec().len(),
            decreases self.handoffs.peer_follows.keys_spec().len() - pi,
        {
            let k = *self.handoffs.peer_follows.key_at(pi);
            if k.1 == client && k.2.0 == owner.0 {
                peers.push(k);
            }
            pi = pi + 1;
        }
        let mut pj: usize = 0;
        while pj < peers.len()
            invariant
                self.inv(),
                held_eq(self._ghost_held@, old(self)._ghost_held@),
                held_eq(self._ghost_priv@, old(self)._ghost_priv@),
                held_eq(self._ghost_commit@, old(self)._ghost_commit@),
                super::keeps_outputs(*old(self), *self),
                self.workload.now == old(self).workload.now,
                self.topology.regions@.len() == old(self).topology.regions@.len(),
                0 <= pj <= peers@.len(),
            decreases peers@.len() - pj,
        {
            self.advance_peer_follow(peers[pj]);
            pj = pj + 1;
        }
    }

    /// Whether releasing positions `[at, at + count)` of class `class` of owner `owner` of
    /// `client` withdraws a committed block that a streaming follow of the owner has not read
    /// yet ([`Self::followed_unread`]). Once released, such a position becomes readable again
    /// only when the owner computes and commits it anew, which a preempted owner does only after
    /// it is admitted again: a follower left waiting for it would wait on the owner's
    /// readmission, which may need the very memory the follower holds, rather than on a copy
    /// this pool runs. The request dispatch therefore ends the owner's follows after such a
    /// release ([`Self::close_follows_for`]); a follower keeps what it already read and imports
    /// the rest when the owner lends.
    fn withdraws_followed(
        &self,
        client: ClientId,
        owner: OwnerId,
        class: u8,
        at: u32,
        count: u32,
    ) -> bool
        requires
            self.inv(),
    {
        if self.handoffs.follows.len() == 0 && self.handoffs.peer_follows.len() == 0 {
            return false;
        }
        let oidx = match self.workload.owners_find(client, owner) {
            Some(idx) => idx,
            None => return false,
        };
        let tables = &self.workload.owners.val_at(oidx).tables;
        if (class as usize) >= tables.len() {
            return false;
        }
        let table = &tables[class as usize];

        // Positions are compared in `u64` so that a range ending at the last `u32` position
        // does not overflow.
        let end = at as u64 + count as u64;
        let mut k: usize = 0;
        while k < table.len()
            invariant
                self.inv(),
                0 <= k <= table@.len(),
            decreases table@.len() - k,
        {
            let (pos, held) = table[k];
            if pos as u64 >= at as u64
                && (pos as u64) < end
                && self.shareable(held)
                && self.followed_unread(client, owner, class, pos)
            {
                return true;
            }
            k = k + 1;
        }
        false
    }

    /// Whether a streaming follow of owner `owner` of `client` has yet to read the owner's
    /// committed position `pos` of class `class`: a same-host follow whose remaining ranges hold
    /// the position, or a cross-host follow this pool has not announced it to.
    fn followed_unread(&self, client: ClientId, owner: OwnerId, class: u8, pos: u32) -> bool
        requires
            self.inv(),
    {
        let mut i: usize = 0;
        while i < self.handoffs.follows.len()
            invariant
                self.inv(),
                0 <= i <= self.handoffs.follows.keys_spec().len(),
            decreases self.handoffs.follows.keys_spec().len() - i,
        {
            let fl = self.handoffs.follows.val_at(i);
            if fl.lender.endpoint.is_none()
                && fl.lender.session == client
                && fl.lender.owner.0 == owner.0
                && in_ranges(fl.remaining.as_slice(), class, pos)
            {
                return true;
            }
            i = i + 1;
        }
        let mut p: usize = 0;
        while p < self.handoffs.peer_follows.len()
            invariant
                self.inv(),
                0 <= p <= self.handoffs.peer_follows.keys_spec().len(),
            decreases self.handoffs.peer_follows.keys_spec().len() - p,
        {
            let key = *self.handoffs.peer_follows.key_at(p);
            if key.1 == client
                && key.2.0 == owner.0
                && !contains_pos(self.handoffs.peer_follows.val_at(p).sent.as_slice(), class, pos)
            {
                return true;
            }
            p = p + 1;
        }
        false
    }

    /// Releases positions `[at, at + count)` of class `class` of owner `owner` ([`Self::release`])
    /// and ends the owner's streaming follows when the release withdrew a committed block one of
    /// them had not read yet ([`Self::withdraws_followed`]). Every follow of the owner ends then,
    /// so a follower never waits for a position only the owner's recomputation brings back.
    pub(crate) fn release_followed(
        &mut self,
        queue: QueueId,
        owner: OwnerId,
        class: u8,
        at: u32,
        count: u32,
        after: &Stamps,
    ) -> Taken
        requires
            old(self).inv(),
        ensures
            final(self).inv(),
            held_eq(final(self)._ghost_held@, old(self)._ghost_held@),
            final(self)._ghost_priv@ == old(self)._ghost_priv@,
            final(self)._ghost_commit@ == old(self)._ghost_commit@,
            super::keeps_outputs(*old(self), *final(self)),
            final(self).workload.now == old(self).workload.now,
            final(self).topology.regions@.len() == old(self).topology.regions@.len(),
    {
        let withdraws = self.withdraws_followed(queue.0, owner, class, at, count);
        let released = self.release(queue, owner, class, at, count, after);
        if withdraws && released.is_ok() {
            self.close_follows_for(queue.0, owner);
        }
        released
    }

    /// Marks every same-host follow watching lender `(client, owner)` as closing (completing
    /// idle ones immediately with `Followed { done: true }`) and ends every cross-host
    /// `PeerFollow` watching `(client, owner)` with `Output::FollowEnded` (keeping borrows alive
    /// until returned or revoked).
    pub(crate) fn close_follows_for(&mut self, client: ClientId, owner: OwnerId)
        requires
            old(self).inv(),
        ensures
            final(self).inv(),
            final(self)._ghost_held@ == old(self)._ghost_held@,
            final(self)._ghost_priv@ == old(self)._ghost_priv@,
            final(self)._ghost_commit@ == old(self)._ghost_commit@,
            keeps_pending_commits(*old(self), *final(self)),
            super::keeps_outputs(*old(self), *final(self)),
            final(self).workload.now == old(self).workload.now,
            final(self).topology.regions@ == old(self).topology.regions@,
            final(self).topology.sessions == old(self).topology.sessions,
            final(self).workload.groups == old(self).workload.groups,
            final(self).workload.owners == old(self).workload.owners,
            final(self).workload.copies == old(self).workload.copies,
            final(self).handoffs.borrows == old(self).handoffs.borrows,
            final(self).paging.placing == old(self).paging.placing,
            final(self).store.blocks@ == old(self).store.blocks@,
    {
        if self.handoffs.follows.len() > 0 {
            let mut watching: Vec<(QueueId, RequestId)> = Vec::new();
            let mut i: usize = 0;
            while i < self.handoffs.follows.len()
                invariant
                    self.inv(),
                    *self == *old(self),
                    0 <= i <= self.handoffs.follows.keys_spec().len(),
                decreases self.handoffs.follows.keys_spec().len() - i,
            {
                let fl = self.handoffs.follows.val_at(i);
                if fl.lender.endpoint.is_none()
                    && fl.lender.session == client
                    && fl.lender.owner.0 == owner.0
                {
                    watching.push(*self.handoffs.follows.key_at(i));
                }
                i = i + 1;
            }
            let mut wi: usize = 0;
            while wi < watching.len()
                invariant
                    self.inv(),
                    self._ghost_held@ == old(self)._ghost_held@,
                    self._ghost_priv@ == old(self)._ghost_priv@,
                    self._ghost_commit@ == old(self)._ghost_commit@,
                    keeps_pending_commits(*old(self), *self),
                    super::keeps_outputs(*old(self), *self),
                    self.workload.now == old(self).workload.now,
                    self.topology.regions@ == old(self).topology.regions@,
                    self.workload.groups == old(self).workload.groups,
                    self.workload.owners == old(self).workload.owners,
                    self.workload.copies == old(self).workload.copies,
                    self.handoffs.borrows == old(self).handoffs.borrows,
                    self.paging.placing == old(self).paging.placing,
                self.topology.sessions == old(self).topology.sessions,
                    self.store.blocks@ == old(self).store.blocks@,
                    0 <= wi <= watching@.len(),
                decreases watching@.len() - wi,
            {
                let task = watching[wi];
                if let Some(mut fl) = self.follows_remove(task) {
                    if fl.in_flight {
                        fl.closing = true;
                        self.follows_insert(task, fl);
                    } else {
                        self.complete(
                            task.0,
                            task.1,
                            Completion::Followed {
                                blocks: Vec::new(),
                                pages: Vec::new(),
                                done: true,
                            },
                        );
                    }
                }
                wi = wi + 1;
            }
        }
        if self.handoffs.peer_follows.len() > 0 {
            let ghost before_pf = *self;
            let mut peers: Vec<(u64, ClientId, OwnerId)> = Vec::new();
            let mut pi: usize = 0;
            while pi < self.handoffs.peer_follows.len()
                invariant
                    self.inv(),
                    *self == before_pf,
                    0 <= pi <= self.handoffs.peer_follows.keys_spec().len(),
                decreases self.handoffs.peer_follows.keys_spec().len() - pi,
            {
                let k = *self.handoffs.peer_follows.key_at(pi);
                if k.1 == client && k.2.0 == owner.0 {
                    peers.push(k);
                }
                pi = pi + 1;
            }
            let mut pj: usize = 0;
            while pj < peers.len()
                invariant
                    self.inv(),
                    self._ghost_held@ == old(self)._ghost_held@,
                    self._ghost_priv@ == old(self)._ghost_priv@,
                    self._ghost_commit@ == old(self)._ghost_commit@,
                    keeps_pending_commits(*old(self), *self),
                    super::keeps_outputs(*old(self), *self),
                    self.workload.now == old(self).workload.now,
                    self.topology.regions@ == old(self).topology.regions@,
                    self.workload.groups == old(self).workload.groups,
                    self.workload.owners == old(self).workload.owners,
                    self.workload.copies == old(self).workload.copies,
                    self.handoffs.borrows == old(self).handoffs.borrows,
                    self.paging.placing == old(self).paging.placing,
                self.topology.sessions == old(self).topology.sessions,
                    self.store.blocks@ == old(self).store.blocks@,
                    0 <= pj <= peers@.len(),
                decreases peers@.len() - pj,
            {
                let k = peers[pj];
                if self.peer_follows_remove(k).is_some() {
                    self.outbox.asked.push_back(super::machine::Output::FollowEnded {
                        peer: k.0,
                        client: k.1,
                        owner: k.2,
                    });
                }
                pj = pj + 1;
            }
        }
    }

    /// Cancels every active follow whose importing owner is `(client, owner)`. Idle follows are
    /// removed immediately with `Completion::Followed { done: true }` (and `StopFollowRemote` if
    /// cross-host); in-flight batches are stopped and marked closing so `ended` releases them
    /// cleanly with zero leaked block references.
    pub(crate) fn cancel_follows_of(&mut self, client: ClientId, owner: OwnerId)
        requires
            old(self).inv(),
        ensures
            final(self).inv(),
            final(self)._ghost_held@ == old(self)._ghost_held@,
            final(self)._ghost_priv@ == old(self)._ghost_priv@,
            final(self)._ghost_commit@ == old(self)._ghost_commit@,
            super::keeps_outputs(*old(self), *final(self)),
            final(self).workload.now == old(self).workload.now,
            final(self).topology.regions@ == old(self).topology.regions@,
            final(self).workload.groups == old(self).workload.groups,
            final(self).workload.owners == old(self).workload.owners,
            final(self).workload.copies == old(self).workload.copies,
            final(self).store.blocks@ == old(self).store.blocks@,
    {
        if self.handoffs.follows.len() == 0 {
            return;
        }
        let mut owned: Vec<(QueueId, RequestId)> = Vec::new();
        let mut i: usize = 0;
        while i < self.handoffs.follows.len()
            invariant
                self.inv(),
                0 <= i <= self.handoffs.follows.keys_spec().len(),
            decreases self.handoffs.follows.keys_spec().len() - i,
        {
            let task = *self.handoffs.follows.key_at(i);
            let fl = self.handoffs.follows.val_at(i);
            if task.0.0 == client && fl.owner.0 == owner.0 {
                owned.push(task);
            }
            i = i + 1;
        }
        let mut oi: usize = 0;
        while oi < owned.len()
            invariant
                self.inv(),
                self._ghost_held@ == old(self)._ghost_held@,
                self._ghost_priv@ == old(self)._ghost_priv@,
                self._ghost_commit@ == old(self)._ghost_commit@,
                super::keeps_outputs(*old(self), *self),
                self.workload.now == old(self).workload.now,
                self.topology.regions@ == old(self).topology.regions@,
                self.workload.groups == old(self).workload.groups,
                self.workload.owners == old(self).workload.owners,
                self.workload.copies == old(self).workload.copies,
                self.store.blocks@ == old(self).store.blocks@,
                0 <= oi <= owned@.len(),
            decreases owned@.len() - oi,
        {
            let task = owned[oi];
            if let Some(mut fl) = self.follows_remove(task) {
                if fl.in_flight {
                    fl.closing = true;
                    self.follows_insert(task, fl);
                    if !self.waits_placing(task) {
                        self.outbox.stopped.push_back(task);
                    }
                } else {
                    if fl.lender.endpoint.is_some() {
                        self.outbox.asked.push_back(super::machine::Output::StopFollowRemote {
                            queue: task.0,
                            request: task.1,
                        });
                    }
                    self.complete(
                        task.0,
                        task.1,
                        Completion::Followed {
                            blocks: Vec::new(),
                            pages: Vec::new(),
                            done: true,
                        },
                    );
                }
            }
            oi = oi + 1;
        }
    }

    /// Tears down all follows owned by or watching closing session `client`.
    pub(crate) fn close_follows_for_client(&mut self, client: ClientId)
        requires
            old(self).inv(),
        ensures
            final(self).inv(),
            final(self)._ghost_held@ == old(self)._ghost_held@,
            final(self)._ghost_priv@ == old(self)._ghost_priv@,
            final(self)._ghost_commit@ == old(self)._ghost_commit@,
            super::keeps_outputs(*old(self), *final(self)),
            final(self).workload.now == old(self).workload.now,
            final(self).topology.regions@ == old(self).topology.regions@,
            final(self).workload.groups == old(self).workload.groups,
            final(self).workload.owners == old(self).workload.owners,
            final(self).workload.copies == old(self).workload.copies,
            final(self).topology.sessions == old(self).topology.sessions,
            final(self).paging.placing == old(self).paging.placing,
            final(self).store.blocks@ == old(self).store.blocks@,
    {
        if self.handoffs.follows.len() > 0 {
            let mut drop_own: Vec<(QueueId, RequestId)> = Vec::new();
            let mut close_watch: Vec<(QueueId, RequestId)> = Vec::new();
            let mut i: usize = 0;
            while i < self.handoffs.follows.len()
                invariant
                    self.inv(),
                    0 <= i <= self.handoffs.follows.keys_spec().len(),
                decreases self.handoffs.follows.keys_spec().len() - i,
            {
                let task = *self.handoffs.follows.key_at(i);
                let fl = self.handoffs.follows.val_at(i);
                if task.0.0 == client {
                    drop_own.push(task);
                } else if fl.lender.endpoint.is_none() && fl.lender.session == client {
                    close_watch.push(task);
                }
                i = i + 1;
            }
            let mut di: usize = 0;
            while di < drop_own.len()
                invariant
                    self.inv(),
                    self._ghost_held@ == old(self)._ghost_held@,
                    self._ghost_priv@ == old(self)._ghost_priv@,
                    self._ghost_commit@ == old(self)._ghost_commit@,
                    super::keeps_outputs(*old(self), *self),
                    self.workload.now == old(self).workload.now,
                    self.topology.regions@ == old(self).topology.regions@,
                    self.workload.groups == old(self).workload.groups,
                    self.workload.owners == old(self).workload.owners,
                    self.workload.copies == old(self).workload.copies,
                    self.topology.sessions == old(self).topology.sessions,
                    self.paging.placing == old(self).paging.placing,
                    self.store.blocks@ == old(self).store.blocks@,
                    0 <= di <= drop_own@.len(),
                decreases drop_own@.len() - di,
            {
                let task = drop_own[di];
                if let Some(fl) = self.follows_remove(task) {
                    if fl.lender.endpoint.is_some() {
                        self.outbox.asked.push_back(super::machine::Output::StopFollowRemote {
                            queue: task.0,
                            request: task.1,
                        });
                    }
                }
                di = di + 1;
            }
            let mut wi: usize = 0;
            while wi < close_watch.len()
                invariant
                    self.inv(),
                    self._ghost_held@ == old(self)._ghost_held@,
                    self._ghost_priv@ == old(self)._ghost_priv@,
                    self._ghost_commit@ == old(self)._ghost_commit@,
                    super::keeps_outputs(*old(self), *self),
                    self.workload.now == old(self).workload.now,
                    self.topology.regions@ == old(self).topology.regions@,
                    self.workload.groups == old(self).workload.groups,
                    self.workload.owners == old(self).workload.owners,
                    self.workload.copies == old(self).workload.copies,
                    self.topology.sessions == old(self).topology.sessions,
                    self.paging.placing == old(self).paging.placing,
                    self.store.blocks@ == old(self).store.blocks@,
                    0 <= wi <= close_watch@.len(),
                decreases close_watch@.len() - wi,
            {
                let task = close_watch[wi];
                if let Some(mut fl) = self.follows_remove(task) {
                    if fl.in_flight {
                        fl.closing = true;
                        self.follows_insert(task, fl);
                    } else {
                        self.complete(
                            task.0,
                            task.1,
                            Completion::Followed {
                                blocks: Vec::new(),
                                pages: Vec::new(),
                                done: true,
                            },
                        );
                    }
                }
                wi = wi + 1;
            }
        }
        if self.handoffs.peer_follows.len() > 0 {
            let mut peers: Vec<(u64, ClientId, OwnerId)> = Vec::new();
            let mut pi: usize = 0;
            while pi < self.handoffs.peer_follows.len()
                invariant
                    self.inv(),
                    0 <= pi <= self.handoffs.peer_follows.keys_spec().len(),
                decreases self.handoffs.peer_follows.keys_spec().len() - pi,
            {
                let k = *self.handoffs.peer_follows.key_at(pi);
                if k.1 == client {
                    peers.push(k);
                }
                pi = pi + 1;
            }
            let mut pj: usize = 0;
            while pj < peers.len()
                invariant
                    self.inv(),
                    self._ghost_held@ == old(self)._ghost_held@,
                    self._ghost_priv@ == old(self)._ghost_priv@,
                    self._ghost_commit@ == old(self)._ghost_commit@,
                    super::keeps_outputs(*old(self), *self),
                    self.workload.now == old(self).workload.now,
                    self.topology.regions@ == old(self).topology.regions@,
                    self.workload.groups == old(self).workload.groups,
                    self.workload.owners == old(self).workload.owners,
                    self.workload.copies == old(self).workload.copies,
                    self.topology.sessions == old(self).topology.sessions,
                    self.paging.placing == old(self).paging.placing,
                    self.store.blocks@ == old(self).store.blocks@,
                    0 <= pj <= peers@.len(),
                decreases peers@.len() - pj,
            {
                let k = peers[pj];
                if self.peer_follows_remove(k).is_some() {
                    self.outbox.asked.push_back(super::machine::Output::FollowEnded {
                        peer: k.0,
                        client: k.1,
                        owner: k.2,
                    });
                }
                pj = pj + 1;
            }
        }
    }

    /// Removes all `PeerFollow` entries belonging to disconnected peer `peer` (their underlying
    /// borrows are moved to revocation by [`Self::borrower_gone`]).
    fn remove_peer_follows_for_peer(&mut self, peer: u64)
        requires
            old(self).inv(),
        ensures
            final(self).inv(),
            final(self)._ghost_held@ == old(self)._ghost_held@,
            final(self)._ghost_priv@ == old(self)._ghost_priv@,
            final(self)._ghost_commit@ == old(self)._ghost_commit@,
            super::keeps_outputs(*old(self), *final(self)),
            final(self).workload.now == old(self).workload.now,
            final(self).topology.regions@ == old(self).topology.regions@,
            final(self).topology.sessions == old(self).topology.sessions,
            final(self).workload.groups == old(self).workload.groups,
            final(self).workload.owners == old(self).workload.owners,
            final(self).workload.copies == old(self).workload.copies,
            final(self).store.blocks@ == old(self).store.blocks@,
            final(self).store.cache == old(self).store.cache,
            final(self).store.holds == old(self).store.holds,
            final(self).handoffs.borrows == old(self).handoffs.borrows,
            final(self).handoffs.imported_sources == old(self).handoffs.imported_sources,
            final(self).paging.placing == old(self).paging.placing,
    {
        if self.handoffs.peer_follows.len() == 0 {
            return;
        }
        let mut gone: Vec<(u64, ClientId, OwnerId)> = Vec::new();
        let mut i: usize = 0;
        while i < self.handoffs.peer_follows.len()
            invariant
                self.inv(),
                0 <= i <= self.handoffs.peer_follows.keys_spec().len(),
            decreases self.handoffs.peer_follows.keys_spec().len() - i,
        {
            let k = *self.handoffs.peer_follows.key_at(i);
            if k.0 == peer {
                gone.push(k);
            }
            i = i + 1;
        }
        let mut j: usize = 0;
        while j < gone.len()
            invariant
                self.inv(),
                self._ghost_held@ == old(self)._ghost_held@,
                self._ghost_priv@ == old(self)._ghost_priv@,
                self._ghost_commit@ == old(self)._ghost_commit@,
                super::keeps_outputs(*old(self), *self),
                self.workload.now == old(self).workload.now,
                self.topology.regions@ == old(self).topology.regions@,
                self.workload.groups == old(self).workload.groups,
                self.workload.owners == old(self).workload.owners,
                self.workload.copies == old(self).workload.copies,
                self.store.blocks@ == old(self).store.blocks@,
                self.store.cache == old(self).store.cache,
                self.store.holds == old(self).store.holds,
                self.handoffs.borrows == old(self).handoffs.borrows,
                self.handoffs.imported_sources == old(self).handoffs.imported_sources,
                self.paging.placing == old(self).paging.placing,
                self.topology.sessions == old(self).topology.sessions,
                0 <= j <= gone@.len(),
            decreases gone@.len() - j,
        {
            let _ = self.peer_follows_remove(gone[j]);
            j = j + 1;
        }
    }

    /// Starts a single-borrow cross-host streaming follow of running owner `(client, owner)` for
    /// peer connection `peer`. Retains every already-committed block into `handoffs.borrows`
    /// under `(peer, client, owner)` and registers a [`PeerFollow`] so subsequent commits push
    /// `Output::FollowBatch` under the same borrow until `Lend`/`Detach`/`Close` emits
    /// `Output::FollowEnded`. Returns `None` if `peer >= REVOKING` or the owner is not running.
    pub(crate) fn borrow_follow(
        &mut self,
        peer: u64,
        client: ClientId,
        owner: OwnerId,
    ) -> (res: Option<LentBlocks>)
        requires
            old(self).inv(),
        ensures
            final(self).inv(),
            super::keeps_held(*old(self), *final(self)),
            super::keeps_outputs(*old(self), *final(self)),
            final(self).now_spec() == old(self).now_spec(),
            final(self).num_regions_spec() == old(self).num_regions_spec(),
    {
        if peer >= REVOKING {
            return None;
        }
        let (memory, blocks) = match self.committed_blocks(client, owner) {
            Some(pair) => pair,
            None => return None,
        };
        let mut held: Vec<BlockId> = Vec::with_capacity(blocks.len());
        let mut sent: Vec<(u8, u32)> = Vec::with_capacity(blocks.len());
        proof {
            assert forall|b: BlockId|
                #[trigger] held_at(old(self)._ghost_priv@, b) <= held_at(old(self)._ghost_held@, b)
            by {
                assert(block_roles_ok_fields(
                    old(self).store.cache.vals_spec(),
                    old(self).workload.owners.vals_spec(),
                    old(self).workload.groups.vals_spec(),
                    old(self).store.holds.vals_spec(),
                    old(self).workload.copies.vals_spec(),
                    old(self).handoffs.imported_sources.vals_spec(),
                    old(self)._ghost_held@,
                    old(self)._ghost_priv@,
                    old(self)._ghost_commit@,
                    b,
                ));
            };
            assert forall|b: BlockId|
                #[trigger] held_at(old(self)._ghost_commit@, b) <= held_at(old(self)._ghost_held@, b)
            by {
                assert(block_roles_ok_fields(
                    old(self).store.cache.vals_spec(),
                    old(self).workload.owners.vals_spec(),
                    old(self).workload.groups.vals_spec(),
                    old(self).store.holds.vals_spec(),
                    old(self).workload.copies.vals_spec(),
                    old(self).handoffs.imported_sources.vals_spec(),
                    old(self)._ghost_held@,
                    old(self)._ghost_priv@,
                    old(self)._ghost_commit@,
                    b,
                ));
            };
        }
        let mut i: usize = 0;
        while i < blocks.len()
            invariant
                self.inv(),
                super::keeps_outputs(*old(self), *self),
                self.workload.now == old(self).workload.now,
                self.topology.regions@.len() == old(self).topology.regions@.len(),
                self._ghost_priv@ == old(self)._ghost_priv@,
                self._ghost_commit@ == old(self)._ghost_commit@,
                forall|b: BlockId| #[trigger] held_at(old(self)._ghost_priv@, b) <= held_at(old(self)._ghost_held@, b),
                forall|b: BlockId| #[trigger] held_at(old(self)._ghost_commit@, b) <= held_at(old(self)._ghost_held@, b),
                self.store.blocks@.len() == old(self).store.blocks@.len(),
                forall|b: int| 0 <= b < self.store.blocks@.len() ==>
                    self.store.blocks@[b].is_some() == old(self).store.blocks@[b].is_some(),
                forall|j: int| 0 <= j < blocks@.len() ==>
                    (#[trigger] blocks@[j].2 as int) < old(self).store.blocks@.len()
                    && old(self).store.blocks@[blocks@[j].2 as int].is_some(),
                0 <= i <= blocks@.len(),
                forall|b: BlockId| #[trigger] held_at(self._ghost_held@, b)
                    == held_at(old(self)._ghost_held@, b) + bid_seq_count(held@, b),
            decreases blocks@.len() - i,
        {
            let ghost pre_held = held@;
            let (class, pos, block_id, _) = blocks[i];
            proof {
                assert((blocks@[i as int].2 as int) < old(self).store.blocks@.len()
                    && old(self).store.blocks@[blocks@[i as int].2 as int].is_some());
                assert((block_id as int) < self.store.blocks@.len()
                    && self.store.blocks@[block_id as int].is_some());
            }
            self.retain_block(block_id);
            held.push(block_id);
            sent.push((class, pos));
            proof {
                assert forall|b: BlockId| #[trigger] held_at(self._ghost_held@, b)
                    == held_at(old(self)._ghost_held@, b) + bid_seq_count(held@, b)
                by {
                    lemma_seq_sum_push(pre_held, block_id, f_bid_count(b));
                };
            }
            i = i + 1;
        }
        proof {
            assert forall|b: BlockId| #[trigger] held_at(self._ghost_priv@, b) + bid_seq_count(held@, b)
                <= held_at(self._ghost_held@, b)
            by {
                assert(held_at(self._ghost_priv@, b) == held_at(old(self)._ghost_priv@, b));
            };
            assert forall|b: BlockId| #[trigger] held_at(self._ghost_commit@, b) + bid_seq_count(held@, b)
                <= held_at(self._ghost_held@, b)
            by {
                assert(held_at(self._ghost_commit@, b) == held_at(old(self)._ghost_commit@, b));
            };
        }
        if let Some(prev) = self.borrows_insert((peer, client, owner), held) {
            let ghost after_ins = self._ghost_held@;
            let ghost entry_held = old(self)._ghost_held@;
            let ghost entry_commit = old(self)._ghost_commit@;
            let mut p: usize = 0;
            while p < prev.len()
                invariant
                    self.inv(),
                    super::keeps_outputs(*old(self), *self),
                    self.workload.now == old(self).workload.now,
                    self.topology.regions@.len() == old(self).topology.regions@.len(),
                    self._ghost_priv@ == old(self)._ghost_priv@,
                    self._ghost_commit@ == old(self)._ghost_commit@,
                    entry_held == old(self)._ghost_held@,
                    entry_commit == old(self)._ghost_commit@,
                    forall|b: BlockId| #[trigger] held_at(old(self)._ghost_priv@, b) <= held_at(old(self)._ghost_held@, b),
                    forall|b: BlockId| #[trigger] held_at(old(self)._ghost_commit@, b) <= held_at(old(self)._ghost_held@, b),
                    forall|b: BlockId| #[trigger] held_at(entry_commit, b) <= held_at(entry_held, b),
                    0 <= p <= prev@.len(),
                    forall|b: BlockId| #[trigger] held_at(after_ins, b)
                        == held_at(old(self)._ghost_held@, b) + bid_seq_count(prev@, b),
                    forall|b: BlockId| #[trigger] held_at(self._ghost_held@, b)
                        + bid_seq_count(prev@.subrange(0, p as int), b)
                        == held_at(after_ins, b),
                decreases prev@.len() - p,
            {
                proof {
                    assert(prev@ =~= prev@.subrange(0, p as int) + prev@.subrange(p as int, prev@.len() as int));
                    lemma_seq_sum_concat(
                        prev@.subrange(0, p as int),
                        prev@.subrange(p as int, prev@.len() as int),
                        f_bid_count(prev@[p as int]),
                    );
                    lemma_bid_seq_count_suffix_step(prev@, p as int);
                    lemma_released_above_commit(
                        self._ghost_held@,
                        after_ins,
                        entry_held,
                        entry_commit,
                        prev@,
                        p as int,
                    );
                }
                self.reclaim(prev[p]);
                proof {
                    assert(prev@.subrange(0, p + 1).drop_last() =~= prev@.subrange(0, p as int));
                    assert(prev@.subrange(0, p + 1).last() == prev@[p as int]);
                    assert forall|b: BlockId| #[trigger] held_at(self._ghost_held@, b)
                        + bid_seq_count(prev@.subrange(0, p + 1), b)
                        == held_at(after_ins, b)
                    by {
                        lemma_seq_sum_push(prev@.subrange(0, p as int), prev@[p as int], f_bid_count(b));
                    };
                }
                p = p + 1;
            }
            proof {
                assert(prev@.subrange(0, prev@.len() as int) =~= prev@);
            }
            self.sweep();
            self.return_due();
        }
        self.peer_follows_insert((peer, client, owner), PeerFollow { sent });
        let mut stated: Vec<(u8, u32, Vec<NamedPage>)> = Vec::with_capacity(blocks.len());
        let mut j: usize = 0;
        while j < blocks.len()
            invariant
                self.inv(),
                held_eq(self._ghost_held@, old(self)._ghost_held@),
                held_eq(self._ghost_priv@, old(self)._ghost_priv@),
                self._ghost_commit@ == old(self)._ghost_commit@,
                super::keeps_outputs(*old(self), *self),
                self.workload.now == old(self).workload.now,
                self.topology.regions@.len() == old(self).topology.regions@.len(),
                0 <= j <= blocks@.len(),
            decreases blocks@.len() - j,
        {
            let (class, position, block_id, _) = blocks[j];
            stated.push((class, position, self.named_pages(block_id)));
            j = j + 1;
        }
        let mem_name = if (memory as usize) < self.topology.memories.len() {
            self.topology.memories[memory as usize].0.as_str().to_owned()
        } else {
            String::new()
        };
        Some((mem_name, stated))
    }

    /// A peer receives each committed position once per borrow. In the usual append-only
    /// order the table and the announcements line up. A late commit or a released position
    /// can break that order, so an index mismatch alone never establishes freshness.
    fn peer_ready(&self, client: ClientId, owner: OwnerId, sent: &[(u8, u32)]) -> (ready: bool)
        requires
            self.inv(),
        ensures
            !ready ==> {
                let key = (client, owner);
                let tables = self.workload.owners.map_view()[key].tables@;
                &&& self.workload.owners.dom_spec().contains(key)
                &&& !self.workload.owners.map_view()[key].moving
                &&& forall|c: int| 0 <= c < tables.len() && c <= u8::MAX ==>
                    self.announced((#[trigger] tables[c])@, c as u8, sent@, tables[c]@.len())
            },
    {
        let key = (client, owner);
        let idx = match self.workload.settled(key.0, key.1) {
            Ok(idx) => idx,
            Err(_) => return true,
        };
        proof {
            self.workload.owners.lemma_map_view_at(idx as int);
        }
        let source = self.workload.owners.val_at(idx);
        if source.moving || self.workload.groups_find(client, source.group).is_none() {
            return true;
        }

        let tables = &source.tables;
        let mut c = 0usize;
        let mut next = 0usize;
        while c < tables.len() && c <= u8::MAX as usize
            invariant
                next <= sent@.len(),
                0 <= c <= tables@.len(),
                forall|k: int| 0 <= k < c ==>
                    self.announced((#[trigger] tables@[k])@, k as u8, sent@, tables@[k]@.len()),
            decreases tables@.len() - c,
        {
            let table = &tables[c];
            let mut i = 0usize;
            while i < table.len()
                invariant
                    next <= sent@.len(),
                    0 <= i <= table@.len(),
                    self.announced(table@, c as u8, sent@, i as nat),
                decreases table@.len() - i,
            {
                let (pos, held) = table[i];
                if self.shareable(held) {
                    if next < sent.len() && sent[next].0 == c as u8 && sent[next].1 == pos {
                        proof {
                            assert(sent@.contains((c as u8, pos))) by {
                                assert(sent@[next as int] == (c as u8, pos));
                            };
                        }
                        next = next + 1;
                    } else if !contains_pos(sent, c as u8, pos) {
                        return true;
                    }
                }
                i = i + 1;
            }
            c = c + 1;
        }
        false
    }

    spec fn announced(&self, table: Seq<(u32, Held)>, class: u8, sent: Seq<(u8, u32)>, end: nat) -> bool {
        forall|i: int| 0 <= i < end && self.readable((#[trigger] table[i]).1)
            ==> sent.contains((class, table[i].0))
    }

    /// Checks one active [`PeerFollow`] for newly committed blocks, extends its single borrow in
    /// `handoffs.borrows`, and pushes `Output::FollowBatch` (or `Output::FollowEnded` if the
    /// lender stopped running).
    fn advance_peer_follow(&mut self, key: (u64, ClientId, OwnerId))
        requires
            old(self).inv(),
        ensures
            final(self).inv(),
            held_eq(final(self)._ghost_held@, old(self)._ghost_held@),
            held_eq(final(self)._ghost_priv@, old(self)._ghost_priv@),
            held_eq(final(self)._ghost_commit@, old(self)._ghost_commit@),
            super::keeps_outputs(*old(self), *final(self)),
            final(self).workload.now == old(self).workload.now,
            final(self).topology.regions@.len() == old(self).topology.regions@.len(),
            final(self).workload.owners == old(self).workload.owners,
            super::borrows_preserved(*old(self), *final(self)),
            super::live_copies_preserved(*old(self), *final(self)),
            super::closed_sessions_placing_clean(*old(self), *final(self)),
    {
        if let Some(pf) = self.handoffs.peer_follows.get(&key) {
            if self.handoffs.borrows.contains_key(&key)
                && !self.peer_ready(key.1, key.2, pf.sent.as_slice())
            {
                proof {
                    super::lemma_preserved_refl(*self);
                    super::lemma_closed_sessions_placing_clean_refl(*self);
                }
                return;
            }
        }
        let mut pf = match self.peer_follows_remove(key) {
            Some(p) => p,
            None => {
                proof {
                    super::lemma_reclaim_frame_preserves(*old(self), *self);
                    super::lemma_reclaim_frame_closed_placing(*old(self), *self);
                }
                return;
            }
        };
        if !self.handoffs.borrows.contains_key(&key) {
            proof {
                super::lemma_reclaim_frame_preserves(*old(self), *self);
                super::lemma_reclaim_frame_closed_placing(*old(self), *self);
            }
            return;
        }
        let (_, blocks) = match self.committed_blocks(key.1, key.2) {
            Some(pair) => pair,
            None => {
                self.outbox.asked.push_back(super::machine::Output::FollowEnded {
                    peer: key.0,
                    client: key.1,
                    owner: key.2,
                });
                proof {
                    super::lemma_reclaim_frame_preserves(*old(self), *self);
                    super::lemma_reclaim_frame_closed_placing(*old(self), *self);
                }
                return;
            }
        };
        let ghost after_pf_rm = *self;
        let mut fresh: Vec<LentBlock> = Vec::new();
        let mut bi: usize = 0;
        while bi < blocks.len()
            invariant
                self.inv(),
                *self == after_pf_rm,
                0 <= bi <= blocks@.len(),
                forall|j: int| 0 <= j < blocks@.len() ==>
                    (#[trigger] blocks@[j].2 as int) < self.store.blocks@.len()
                    && self.store.blocks@[blocks@[j].2 as int].is_some(),
                forall|j: int| 0 <= j < fresh@.len() ==>
                    (#[trigger] fresh@[j].2 as int) < self.store.blocks@.len()
                    && self.store.blocks@[fresh@[j].2 as int].is_some(),
            decreases blocks@.len() - bi,
        {
            let entry = blocks[bi];
            if !contains_pos(pf.sent.as_slice(), entry.0, entry.1) {
                fresh.push(entry);
            }
            bi = bi + 1;
        }
        if fresh.len() == 0 {
            self.peer_follows_insert(key, pf);
            proof {
                super::lemma_reclaim_frame_preserves(*old(self), *self);
                super::lemma_reclaim_frame_closed_placing(*old(self), *self);
            }
            return;
        }
        proof {
            assert forall|b: BlockId|
                #[trigger] held_at(old(self)._ghost_priv@, b) <= held_at(old(self)._ghost_held@, b)
            by {
                assert(block_roles_ok_fields(
                    old(self).store.cache.vals_spec(),
                    old(self).workload.owners.vals_spec(),
                    old(self).workload.groups.vals_spec(),
                    old(self).store.holds.vals_spec(),
                    old(self).workload.copies.vals_spec(),
                    old(self).handoffs.imported_sources.vals_spec(),
                    old(self)._ghost_held@,
                    old(self)._ghost_priv@,
                    old(self)._ghost_commit@,
                    b,
                ));
            };
            assert forall|b: BlockId|
                #[trigger] held_at(old(self)._ghost_commit@, b) <= held_at(old(self)._ghost_held@, b)
            by {
                assert(block_roles_ok_fields(
                    old(self).store.cache.vals_spec(),
                    old(self).workload.owners.vals_spec(),
                    old(self).workload.groups.vals_spec(),
                    old(self).store.holds.vals_spec(),
                    old(self).workload.copies.vals_spec(),
                    old(self).handoffs.imported_sources.vals_spec(),
                    old(self)._ghost_held@,
                    old(self)._ghost_priv@,
                    old(self)._ghost_commit@,
                    b,
                ));
            };
        }
        let mut extra: Vec<BlockId> = Vec::with_capacity(fresh.len());
        let mut stated: Vec<(u8, u32, Vec<NamedPage>)> = Vec::with_capacity(fresh.len());
        let mut fi: usize = 0;
        while fi < fresh.len()
            invariant
                self.inv(),
                self.handoffs.borrows.dom_spec().contains(key),
                self.handoffs.borrows == old(self).handoffs.borrows,
                self.workload.groups == old(self).workload.groups,
                self.workload.owners == old(self).workload.owners,
                self.workload.copies == old(self).workload.copies,
                self.paging.placing == old(self).paging.placing,
                self.topology.sessions == old(self).topology.sessions,
                super::keeps_outputs(*old(self), *self),
                self.workload.now == old(self).workload.now,
                self.topology.regions@.len() == old(self).topology.regions@.len(),
                self._ghost_priv@ == old(self)._ghost_priv@,
                self._ghost_commit@ == old(self)._ghost_commit@,
                forall|b: BlockId| #[trigger] held_at(old(self)._ghost_priv@, b) <= held_at(old(self)._ghost_held@, b),
                forall|b: BlockId| #[trigger] held_at(old(self)._ghost_commit@, b) <= held_at(old(self)._ghost_held@, b),
                self.store.blocks@.len() == old(self).store.blocks@.len(),
                forall|b: int| 0 <= b < self.store.blocks@.len() ==> {
                    &&& self.store.blocks@[b].is_some() == old(self).store.blocks@[b].is_some()
                    &&& (old(self).store.blocks@[b].is_some() ==>
                        self.store.blocks@[b].unwrap().runs@ == old(self).store.blocks@[b].unwrap().runs@)
                },
                forall|j: int| 0 <= j < fresh@.len() ==>
                    (#[trigger] fresh@[j].2 as int) < old(self).store.blocks@.len()
                    && old(self).store.blocks@[fresh@[j].2 as int].is_some(),
                0 <= fi <= fresh@.len(),
                forall|b: BlockId| #[trigger] held_at(self._ghost_held@, b)
                    == held_at(old(self)._ghost_held@, b) + bid_seq_count(extra@, b),
            decreases fresh@.len() - fi,
        {
            let ghost pre_extra = extra@;
            let (class, pos, block_id, _) = fresh[fi];
            proof {
                assert((fresh@[fi as int].2 as int) < old(self).store.blocks@.len()
                    && old(self).store.blocks@[fresh@[fi as int].2 as int].is_some());
                assert((block_id as int) < self.store.blocks@.len()
                    && self.store.blocks@[block_id as int].is_some());
            }
            self.retain_block(block_id);
            extra.push(block_id);
            pf.sent.push((class, pos));
            stated.push((class, pos, self.named_pages(block_id)));
            proof {
                assert forall|b: BlockId| #[trigger] held_at(self._ghost_held@, b)
                    == held_at(old(self)._ghost_held@, b) + bid_seq_count(extra@, b)
                by {
                    lemma_seq_sum_push(pre_extra, block_id, f_bid_count(b));
                };
            }
            fi = fi + 1;
        }
        proof {
            assert forall|b: BlockId| #[trigger] held_at(self._ghost_priv@, b) + bid_seq_count(extra@, b)
                <= held_at(self._ghost_held@, b)
            by {
                assert(held_at(self._ghost_priv@, b) == held_at(old(self)._ghost_priv@, b));
            };
            assert forall|b: BlockId| #[trigger] held_at(self._ghost_commit@, b) + bid_seq_count(extra@, b)
                <= held_at(self._ghost_held@, b)
            by {
                assert(held_at(self._ghost_commit@, b) == held_at(old(self)._ghost_commit@, b));
            };
        }
        let ghost pre_ext = *self;
        let ghost extra_seq = extra@;
        proof {
            super::lemma_reclaim_frame_preserves(*old(self), pre_ext);
        }
        self.borrows_extend(key, extra);
        self.peer_follows_insert(key, pf);
        self.outbox.asked.push_back(super::machine::Output::FollowBatch {
            peer: key.0,
            client: key.1,
            owner: key.2,
            blocks: stated,
        });
        proof {
            super::lemma_borrows_extend_preserves(pre_ext, *self, key, extra_seq);
            super::lemma_borrows_preserved_trans(*old(self), pre_ext, *self);
            super::lemma_live_copies_preserved_trans(*old(self), pre_ext, *self);
            assert(self.topology.sessions == old(self).topology.sessions);
            assert(self.paging.placing == old(self).paging.placing);
        }
    }

    /// Feeds the blocks a remote lender newly committed into receiver-side follow `task` and
    /// immediately advances it if idle: `(class, position, positions)`, each block's position in
    /// the lender's table and the request positions one lent block of its class covers, as the
    /// lender's layout states them. A block announced twice is kept once.
    pub(crate) fn follow_remote_batch(
        &mut self,
        task: (QueueId, RequestId),
        positions: Vec<(u8, u32, u32)>,
    )
        requires
            old(self).inv(),
        ensures
            final(self).inv(),
            super::keeps_held(*old(self), *final(self)),
            super::keeps_outputs(*old(self), *final(self)),
            final(self).now_spec() == old(self).now_spec(),
            final(self).num_regions_spec() == old(self).num_regions_spec(),
    {
        let mut fl = match self.follows_remove(task) {
            Some(f) => f,
            None => return,
        };
        let mut i: usize = 0;
        while i < positions.len()
            invariant
                0 <= i <= positions@.len(),
            decreases positions@.len() - i,
        {
            let (class, pos, _) = positions[i];
            if !contains_lent(fl.remote_ready.as_slice(), class, pos) {
                fl.remote_ready.push(positions[i]);
            }
            i = i + 1;
        }
        let idle = !fl.in_flight;
        self.follows_insert(task, fl);
        if idle {
            self.advance_follow(task);
        }
    }

    /// Marks receiver-side remote follow `task` as closed (lender ended streaming or peer
    /// connection dropped), advancing it to emit `Followed { done: true }` + `StopFollowRemote`
    /// once no batch is in flight.
    pub(crate) fn follow_remote_ended(&mut self, task: (QueueId, RequestId))
        requires
            old(self).inv(),
        ensures
            final(self).inv(),
            super::keeps_held(*old(self), *final(self)),
            super::keeps_outputs(*old(self), *final(self)),
            final(self).now_spec() == old(self).now_spec(),
            final(self).num_regions_spec() == old(self).num_regions_spec(),
    {
        let mut fl = match self.follows_remove(task) {
            Some(f) => f,
            None => return,
        };
        fl.closing = true;
        let idle = !fl.in_flight;
        self.follows_insert(task, fl);
        if idle {
            self.advance_follow(task);
        }
    }

    /// Whether any cross-host receiver-side streaming follow (`lender.endpoint.is_some()`) is
    /// currently registered in this pool. Used by Storage Server switchover quiescence checks so
    /// no remote follow loses its `follow_at` helper across an in-place exec.
    pub fn has_remote_follows(&self) -> bool
        requires
            self.inv(),
    {
        let mut i: usize = 0;
        while i < self.handoffs.follows.len()
            invariant
                self.inv(),
                0 <= i <= self.handoffs.follows.keys_spec().len(),
            decreases self.handoffs.follows.keys_spec().len() - i,
        {
            if self.handoffs.follows.val_at(i).lender.endpoint.is_some() {
                return true;
            }
            i = i + 1;
        }
        false
    }

    /// Lists all active cross-host receiver-side follow tasks (`lender.endpoint.is_some()`) so a
    /// Storage Server preparing a live switchover can drain them gracefully through
    /// [`Self::follow_remote_ended`] (preserving trace/log replay without format changes).
    pub fn remote_follow_tasks(&self) -> Vec<(QueueId, RequestId)>
        requires
            self.inv(),
    {
        let mut tasks: Vec<(QueueId, RequestId)> = Vec::new();
        let mut i: usize = 0;
        while i < self.handoffs.follows.len()
            invariant
                self.inv(),
                0 <= i <= self.handoffs.follows.keys_spec().len(),
            decreases self.handoffs.follows.keys_spec().len() - i,
        {
            if self.handoffs.follows.val_at(i).lender.endpoint.is_some() {
                tasks.push(*self.handoffs.follows.key_at(i));
            }
            i = i + 1;
        }
        tasks
    }

    /// Formal proof that once a streaming follow `task` has ended or been cancelled (absent from
    /// `follows`, `imports`, and `copies`), it retains zero references to any block in the pool.
    #[cfg(verus_keep_ghost)]
    pub(crate) proof fn lemma_follow_ended_zero_refs(&self, task: (QueueId, RequestId))
        requires
            self.safe_inv(),
            !self.handoffs.follows.dom_spec().contains(task),
            !self.handoffs.imports.dom_spec().contains(task),
            !self.workload.copies.dom_spec().contains(task),
        ensures
            forall|b: BlockId| #[trigger] block_refs_ok_fields(
                self.store.blocks@,
                self._ghost_held@,
                self.store.cache.vals_spec(),
                self.workload.owners.vals_spec(),
                self.workload.groups.vals_spec(),
                self.store.holds.vals_spec(),
                self.handoffs.borrows.vals_spec(),
                self.paging.placing.vals_spec(),
                self.workload.copies.vals_spec(),
                self.handoffs.imported_sources.vals_spec(),
                b,
            ),
            forall|b: BlockId| held_at(self._ghost_held@, b) == 0,
    {
    }
}

/// A run `(at, count)` of an owner's committed blocks that cover `held` positions each, as the
/// blocks of a session whose blocks cover `own` positions each: the asking session's blocks
/// whose every position the run's blocks hold, `(first, count)`, which it may then import
/// without reading a position the owner still writes; `None` when the run holds no such block
/// in full. Equal block sizes state the run as it is.
fn asked_run((at, count): (u32, u32), held: u32, own: u32) -> Option<(u32, u32)> {
    let held = if held == 0 { 1u128 } else { held as u128 };
    let own = if own == 0 { 1u128 } else { own as u128 };
    // The run's positions `[start, end)`, which fit `u128`: each factor is below 2^33.
    let through = at as u128 + count as u128;
    proof {
        assert(at as u128 * held <= 0x1_0000_0000u128 * 0x1_0000_0000u128) by (nonlinear_arith)
            requires
                at as u128 <= 0x1_0000_0000u128,
                held <= 0x1_0000_0000u128,
        ;
        assert(through * held <= 0x2_0000_0000u128 * 0x1_0000_0000u128) by (nonlinear_arith)
            requires
                through <= 0x2_0000_0000u128,
                held <= 0x1_0000_0000u128,
        ;
    }
    let start = at as u128 * held;
    let end = through * held;
    // The asking session's blocks inside them: from the first that starts at or after `start`
    // to the last that ends at or before `end`.
    let first = (start + own - 1) / own;
    let last = end / own;
    if first >= last || first > u32::MAX as u128 {
        return None;
    }
    let last = if last > u32::MAX as u128 + 1 { u32::MAX as u128 + 1 } else { last };
    Some((first as u32, (last - first) as u32))
}

/// Where a standing lend's blocks of each class end, `(class, end)` for every class of `wanted`:
/// one past the last position the lender holds a block of the class at, zero when it holds
/// none. An importing block whose positions run past the end reads only the lent blocks before
/// it ([`BufferPool::lent_reads`]).
fn lent_ends(lent: &Vec<LentBlock>, wanted: &[(u8, u32, u32, u8, u32)]) -> Vec<(u8, u64)> {
    let mut ends: Vec<(u8, u64)> = Vec::new();
    let mut w: usize = 0;
    while w < wanted.len()
        invariant
            0 <= w <= wanted@.len(),
        decreases wanted@.len() - w,
    {
        let class = wanted[w].0;
        if !has_end(ends.as_slice(), class) {
            let mut end: u64 = 0;
            let mut i: usize = 0;
            while i < lent.len()
                invariant
                    0 <= i <= lent@.len(),
                decreases lent@.len() - i,
            {
                if lent[i].0 == class && lent[i].1 as u64 >= end {
                    end = lent[i].1 as u64 + 1;
                }
                i = i + 1;
            }
            ends.push((class, end));
        }
        w = w + 1;
    }
    ends
}

/// Whether `ends` states where the lent blocks of `class` end.
fn has_end(ends: &[(u8, u64)], class: u8) -> bool {
    let mut i: usize = 0;
    while i < ends.len()
        invariant
            0 <= i <= ends@.len(),
        decreases ends@.len() - i,
    {
        if ends[i].0 == class {
            return true;
        }
        i = i + 1;
    }
    false
}

/// Where the lent blocks of `class` end, as `ends` states it ([`lent_ends`]); `u64::MAX` for a
/// class it does not state, whose every block an importing block covers must then be lent.
fn end_of(ends: &[(u8, u64)], class: u8) -> u64 {
    let mut i: usize = 0;
    while i < ends.len()
        invariant
            0 <= i <= ends@.len(),
        decreases ends@.len() - i,
    {
        if ends[i].0 == class {
            return ends[i].1;
        }
        i = i + 1;
    }
    u64::MAX
}

/// Whether `(class, pos)` falls inside any `(c, at, count)` range in `ranges`.
fn in_ranges(ranges: &[(u8, u32, u32)], class: u8, pos: u32) -> bool {
    let mut i: usize = 0;
    while i < ranges.len()
        invariant
            0 <= i <= ranges@.len(),
        decreases ranges@.len() - i,
    {
        let (c, at, count) = ranges[i];
        if c == class
            && (pos as u64) >= (at as u64)
            && (pos as u64) < (at as u64) + (count as u64)
        {
            return true;
        }
        i = i + 1;
    }
    false
}

/// Whether `(class, pos)` is already covered by any run in `wanted`.
fn wanted_contains(wanted: &[(u8, u32, u32, u8, u32)], class: u8, pos: u32) -> bool {
    let mut i: usize = 0;
    while i < wanted.len()
        invariant
            0 <= i <= wanted@.len(),
        decreases wanted@.len() - i,
    {
        let (c, at, count, _, _) = wanted[i];
        if c == class
            && (pos as u64) >= (at as u64)
            && (pos as u64) < (at as u64) + (count as u64)
        {
            return true;
        }
        i = i + 1;
    }
    false
}

/// Whether `list` contains `(class, pos)`.
fn contains_pos(list: &[(u8, u32)], class: u8, pos: u32) -> (found: bool)
    ensures
        found ==> list@.contains((class, pos)),
{
    let mut i: usize = 0;
    while i < list.len()
        invariant
            0 <= i <= list@.len(),
        decreases list@.len() - i,
    {
        if list[i].0 == class && list[i].1 == pos {
            proof {
                assert(list@[i as int] == (class, pos));
            }
            return true;
        }
        i = i + 1;
    }
    false
}

/// Appends `(class, pos, 1, region, size)` to `out`, coalescing with the last run if contiguous.
fn coalesce_wanted(
    out: &mut Vec<(u8, u32, u32, u8, u32)>,
    class: u8,
    pos: u32,
    region: u8,
    size: u32,
) {
    let len = out.len();
    if len > 0 {
        let (c0, a0, n0, r0, s0) = out[len - 1];
        if c0 == class
            && r0 == region
            && s0 == size
            && (a0 as u64) + (n0 as u64) == (pos as u64)
            && n0 < u32::MAX
        {
            out.set(len - 1, (c0, a0, n0 + 1, r0, s0));
            return;
        }
    }
    out.push((class, pos, 1, region, size));
}

/// Subtracts the contiguous run `(class, r_at..r_at+r_count)` from `ranges`.
fn subtract_run(
    ranges: &[(u8, u32, u32)],
    class: u8,
    r_at: u32,
    r_count: u32,
) -> Vec<(u8, u32, u32)> {
    let r_start = r_at as u64;
    let r_end = (r_at as u64) + (r_count as u64);
    let mut out: Vec<(u8, u32, u32)> = Vec::with_capacity(ranges.len());
    let mut i: usize = 0;
    while i < ranges.len()
        invariant
            0 <= i <= ranges@.len(),
        decreases ranges@.len() - i,
    {
        let (c, at, count) = ranges[i];
        let s = at as u64;
        let e = (at as u64) + (count as u64);
        if c != class || r_end <= s || r_start >= e {
            if count > 0 {
                out.push((c, at, count));
            }
        } else {
            if s < r_start {
                out.push((c, at, (r_start - s) as u32));
            }
            if r_end < e {
                out.push((c, r_end as u32, (e - r_end) as u32));
            }
        }
        i = i + 1;
    }
    out
}

/// Subtracts every dispatched run in `wanted` from `ranges`.
fn subtract_wanted(
    mut ranges: Vec<(u8, u32, u32)>,
    wanted: &[(u8, u32, u32, u8, u32)],
) -> Vec<(u8, u32, u32)> {
    let mut i: usize = 0;
    while i < wanted.len()
        invariant
            0 <= i <= wanted@.len(),
        decreases wanted@.len() - i,
    {
        let (class, at, count, _, _) = wanted[i];
        ranges = subtract_run(ranges.as_slice(), class, at, count);
        i = i + 1;
    }
    ranges
}

/// Whether `list` holds the lent block at `(class, pos)`, whatever block size it states.
fn contains_lent(list: &[(u8, u32, u32)], class: u8, pos: u32) -> bool {
    let mut i: usize = 0;
    while i < list.len()
        invariant
            0 <= i <= list@.len(),
        decreases list@.len() - i,
    {
        if list[i].0 == class && list[i].1 == pos {
            return true;
        }
        i = i + 1;
    }
    false
}

} // verus!
