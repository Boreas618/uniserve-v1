//! Visibility, import-deduplication, share-commit, reclaim, and cache-eviction proof lemmas.

use vstd::prelude::*;

#[cfg(verus_keep_ghost)]
use crate::collections::{
    DenseMap, lemma_seq_sum_at, lemma_seq_sum_concat, lemma_seq_sum_ext, lemma_seq_sum_insert,
    lemma_seq_sum_push, lemma_seq_sum_remove, lemma_seq_sum_reverse, lemma_seq_sum_swap_remove,
    lemma_seq_sum_update, lemma_seq_sum_zero, seq_sum,
};
#[cfg(verus_keep_ghost)]
use crate::key::Key;
#[cfg(verus_keep_ghost)]
use crate::storage::{GroupId, OwnerId, RequestId};

#[cfg(verus_keep_ghost)]
use super::invariants::*;
#[cfg(verus_keep_ghost)]
use super::pages::Placing;
#[cfg(verus_keep_ghost)]
use super::region::Region;
#[cfg(verus_keep_ghost)]
use super::types::*;

verus! {

/// [`imported_sources_wf`] carries over an owner-map change when any newly added pin `(o, b)` is
/// either absent from `imported_sources` or belongs to the entry's own destination session.
pub(crate) proof fn lemma_imported_sources_owners(
    imported_keys: Seq<ImportSourceKey>,
    imported_vals: Seq<BlockId>,
    blocks: Seq<Option<Block>>,
    pre: Map<(ClientId, OwnerId), Owner>,
    post: Map<(ClientId, OwnerId), Owner>,
    sessions: Map<ClientId, u64>,
    client: ClientId,
    added: spec_fn(BlockId) -> bool,
)
    requires
        imported_sources_wf(imported_keys, imported_vals, blocks, pre, sessions),
        forall|o: (ClientId, OwnerId), b: BlockId| #[trigger] owner_pins(post, o, b)
            ==> owner_pins(pre, o, b) || (o.0 == client && added(b)),
        forall|i: int| 0 <= i < imported_keys.len() && i < imported_vals.len() && added(imported_vals[i])
            ==> (#[trigger] imported_keys[i]).client == client,
    ensures
        imported_sources_wf(imported_keys, imported_vals, blocks, post, sessions),
{
    reveal(imported_sources_wf);
    assert forall|i: int| 0 <= i < imported_keys.len() implies
        imported_entry_wf(#[trigger] imported_keys[i], imported_vals[i], blocks, post, sessions)
    by {
        let key = imported_keys[i];
        let bid = imported_vals[i];
        assert(imported_entry_wf(key, bid, blocks, pre, sessions));
        assert forall|o: (ClientId, OwnerId)|
            #[trigger] owner_pins(post, o, bid) implies o.0 == key.client
        by {
            if !owner_pins(pre, o, bid) {
                assert(o.0 == client && added(bid));
                assert(imported_keys[i].client == client);
            }
        };
    };
}

/// Isolated proof helper for `BufferPool::pin`: pinning cached device blocks never adds a pin to
/// any block indexed by `imported_sources` (`block_roles_ok_fields` forbids `cr > 0 && imp > 0`).
pub(crate) proof fn lemma_pin_imported_sources(
    imported_keys: Seq<ImportSourceKey>,
    imported_vals: Seq<BlockId>,
    blocks_vec: Seq<Option<Block>>,
    pre_owners_map: Map<(ClientId, OwnerId), Owner>,
    post_owners_map: Map<(ClientId, OwnerId), Owner>,
    sessions: Map<ClientId, u64>,
    cache_vals: Seq<Entry>,
    pre_owners_vals: Seq<Owner>,
    groups_vals: Seq<Group>,
    holds_vals: Seq<Vec<BlockId>>,
    copies_vals: Seq<Vec<Copy>>,
    pre_gh: spec_fn(BlockId) -> nat,
    gp: spec_fn(BlockId) -> nat,
    gc: spec_fn(BlockId) -> nat,
    pinned: Seq<BlockId>,
    client: ClientId,
)
    requires
        imported_sources_wf(imported_keys, imported_vals, blocks_vec, pre_owners_map, sessions),
        forall|o: (ClientId, OwnerId), b: BlockId| #[trigger] owner_pins(post_owners_map, o, b)
            ==> owner_pins(pre_owners_map, o, b) || (o.0 == client && pinned.contains(b)),
        forall|j: int| 0 <= j < pinned.len() ==>
            seq_sum(cache_vals, f_entry_device_refs(#[trigger] pinned[j])) == 1,
        forall|b: BlockId| #[trigger] block_roles_ok_fields(
            cache_vals,
            pre_owners_vals,
            groups_vals,
            holds_vals,
            copies_vals,
            imported_vals,
            pre_gh,
            gp,
            gc,
            b,
        ),
    ensures
        imported_sources_wf(imported_keys, imported_vals, blocks_vec, post_owners_map, sessions),
{
    reveal(imported_sources_wf);
    let added = |b: BlockId| pinned.contains(b);
    assert forall|i: int| 0 <= i < imported_keys.len() && i < imported_vals.len() && added(imported_vals[i])
        implies (#[trigger] imported_keys[i]).client == client
    by {
        let b = imported_vals[i];
        let j = choose|j: int| 0 <= j < pinned.len() && pinned[j] == b;
        lemma_seq_sum_at(imported_vals, i, f_bid_count(b));
        assert(block_roles_ok_fields(
            cache_vals,
            pre_owners_vals,
            groups_vals,
            holds_vals,
            copies_vals,
            imported_vals,
            pre_gh,
            gp,
            gc,
            b,
        ));
        assert(seq_sum(cache_vals, f_entry_device_refs(pinned[j])) == 1);
    };
    lemma_imported_sources_owners(
        imported_keys,
        imported_vals,
        blocks_vec,
        pre_owners_map,
        post_owners_map,
        sessions,
        client,
        added,
    );
}

/// Isolated proof helper for `BufferPool::owner_table_insert`: preserves both P5 pin visibility
/// (`pins_visible_wf`) and session-scoped import deduplication (`imported_sources_wf`) when
/// inserting `held` into `okey`'s table.
pub(crate) proof fn lemma_owner_table_insert_visibility(
    cache: &crate::collections::DenseMap<Key, Entry>,
    imported_sources: &crate::collections::DenseMap<ImportSourceKey, BlockId>,
    blocks: Seq<Option<Block>>,
    pre_owners: Seq<Owner>,
    pre_owners_map: Map<(ClientId, OwnerId), Owner>,
    post_owners_map: Map<(ClientId, OwnerId), Owner>,
    sessions: Map<ClientId, u64>,
    groups_vals: Seq<Group>,
    holds_vals: Seq<Vec<BlockId>>,
    copies_vals: Seq<Vec<Copy>>,
    pre_gh: spec_fn(BlockId) -> nat,
    pre_gp: spec_fn(BlockId) -> nat,
    gc: spec_fn(BlockId) -> nat,
    okey: (ClientId, OwnerId),
    pre_owner: Owner,
    new_owner: Owner,
    class: int,
    held: Held,
)
    requires
        cache.wf(),
        imported_sources.wf(),
        pins_visible_wf(pre_owners_map, cache.map_view(), sessions),
        imported_sources_wf(
            imported_sources.keys_spec(),
            imported_sources.vals_spec(),
            blocks,
            pre_owners_map,
            sessions,
        ),
        post_owners_map =~= pre_owners_map.insert(okey, new_owner),
        pre_owners_map.dom().contains(okey),
        pre_owners_map[okey] == pre_owner,
        0 <= class < pre_owner.tables@.len(),
        class < new_owner.tables@.len(),
        new_owner.tables@ =~= pre_owner.tables@.update(class, new_owner.tables@[class]),
        forall|b: BlockId| #[trigger] owner_table_shared_refs(new_owner.tables@[class]@, b) > 0 ==>
            owner_table_shared_refs(pre_owner.tables@[class]@, b) > 0 || held == Held::Shared(b),
        match held {
            Held::Private(_) => true,
            Held::Shared(b) => (
                seq_sum(cache.vals_spec(), f_entry_device_refs(b)) == 1
                    && block_seen_map(cache.map_view(), sessions, b, okey.0)
            ) || (
                exists|k: ImportSourceKey|
                    imported_sources.dom_spec().contains(k)
                        && (#[trigger] imported_sources.map_view()[k]) == b
                        && k.client == okey.0
            ),
        },
        forall|b: BlockId| #[trigger] block_roles_ok_fields(
            cache.vals_spec(),
            pre_owners,
            groups_vals,
            holds_vals,
            copies_vals,
            imported_sources.vals_spec(),
            pre_gh,
            pre_gp,
            gc,
            b,
        ),
    ensures
        pins_visible_wf(post_owners_map, cache.map_view(), sessions),
        imported_sources_wf(
            imported_sources.keys_spec(),
            imported_sources.vals_spec(),
            blocks,
            post_owners_map,
            sessions,
        ),
{
    cache.lemma_wf_lens();
    imported_sources.lemma_wf_lens();
    let added = |b: BlockId| held == Held::Shared(b);
    assert forall|o: (ClientId, OwnerId), b: BlockId| #[trigger] owner_pins(post_owners_map, o, b)
        implies owner_pins(pre_owners_map, o, b) || (o.0 == okey.0 && added(b))
    by {
        if o == okey {
            lemma_seq_sum_update(
                pre_owner.tables@,
                class,
                new_owner.tables@[class],
                f_owner_table_shared_refs(b),
            );
            if !owner_pins(pre_owners_map, o, b) {
                lemma_seq_sum_at(pre_owner.tables@, class, f_owner_table_shared_refs(b));
                assert(owner_table_shared_refs(pre_owner.tables@[class]@, b) == 0);
                assert(owner_table_shared_refs(new_owner.tables@[class]@, b) > 0);
                assert(held == Held::Shared(b));
            }
        } else {
            assert(post_owners_map[o] == pre_owners_map[o]);
        }
    };
    assert forall|k: Key, d: int|
        cache.map_view().dom().contains(k)
            && 0 <= d < cache.map_view()[k].device@.len()
            && added((#[trigger] cache.map_view()[k].device@[d]).0)
    implies spec_visible_client(sessions, cache.map_view()[k].device@[d].1, okey.0)
    by {
        let b = cache.map_view()[k].device@[d].0;
        let ci = choose|ci: int| 0 <= ci < cache.keys_spec().len() && cache.keys_spec()[ci] == k;
        cache.lemma_map_view_at(ci);
        lemma_seq_sum_at(cache.vals_spec()[ci].device@, d, f_device_refs(b));
        lemma_seq_sum_at(cache.vals_spec(), ci, f_entry_device_refs(b));
        if !block_seen_map(cache.map_view(), sessions, b, okey.0) {
            let ik = choose|ik: ImportSourceKey|
                imported_sources.dom_spec().contains(ik)
                    && (#[trigger] imported_sources.map_view()[ik]) == b
                    && ik.client == okey.0;
            let ii = choose|ii: int| 0 <= ii < imported_sources.keys_spec().len()
                && imported_sources.keys_spec()[ii] == ik;
            imported_sources.lemma_map_view_at(ii);
            lemma_seq_sum_at(imported_sources.vals_spec(), ii, f_bid_count(b));
            assert(block_roles_ok_fields(
                cache.vals_spec(),
                pre_owners,
                groups_vals,
                holds_vals,
                copies_vals,
                imported_sources.vals_spec(),
                pre_gh,
                pre_gp,
                gc,
                b,
            ));
        }
        assert(block_seen_map(cache.map_view(), sessions, b, okey.0));
    };
    lemma_pins_visible_owners(
        pre_owners_map,
        post_owners_map,
        cache.map_view(),
        sessions,
        okey.0,
        added,
    );
    assert forall|i: int|
        0 <= i < imported_sources.keys_spec().len()
            && i < imported_sources.vals_spec().len()
            && added(imported_sources.vals_spec()[i])
    implies (#[trigger] imported_sources.keys_spec()[i]).client == okey.0
    by {
        let b = imported_sources.vals_spec()[i];
        lemma_seq_sum_at(imported_sources.vals_spec(), i, f_bid_count(b));
        assert(block_roles_ok_fields(
            cache.vals_spec(),
            pre_owners,
            groups_vals,
            holds_vals,
            copies_vals,
            imported_sources.vals_spec(),
            pre_gh,
            pre_gp,
            gc,
            b,
        ));
        let ik = choose|ik: ImportSourceKey|
            imported_sources.dom_spec().contains(ik)
                && (#[trigger] imported_sources.map_view()[ik]) == b
                && ik.client == okey.0;
        let ii = choose|ii: int| 0 <= ii < imported_sources.keys_spec().len()
            && imported_sources.keys_spec()[ii] == ik;
        imported_sources.lemma_map_view_at(ii);
        if i != ii {
            if i < ii {
                crate::collections::lemma_seq_sum_two_at(
                    imported_sources.vals_spec(),
                    i,
                    ii,
                    f_bid_count(b),
                );
            } else {
                crate::collections::lemma_seq_sum_two_at(
                    imported_sources.vals_spec(),
                    ii,
                    i,
                    f_bid_count(b),
                );
            }
        }
        assert(imported_sources.keys_spec()[i] == ik);
    };
    lemma_imported_sources_owners(
        imported_sources.keys_spec(),
        imported_sources.vals_spec(),
        blocks,
        pre_owners_map,
        post_owners_map,
        sessions,
        okey.0,
        added,
    );
}

/// [`imported_sources_wf`] carries over a change of one owner `key` to `next` whose tables add
/// no shared pins.
pub(crate) proof fn lemma_imported_sources_owner_same(
    imported_keys: Seq<ImportSourceKey>,
    imported_vals: Seq<BlockId>,
    blocks: Seq<Option<Block>>,
    pre: Map<(ClientId, OwnerId), Owner>,
    sessions: Map<ClientId, u64>,
    key: (ClientId, OwnerId),
    next: Owner,
)
    requires
        imported_sources_wf(imported_keys, imported_vals, blocks, pre, sessions),
        pre.dom().contains(key),
        forall|b: BlockId| #[trigger] owner_shared_refs(next, b) > 0 ==> owner_shared_refs(pre[key], b) > 0,
    ensures
        imported_sources_wf(imported_keys, imported_vals, blocks, pre.insert(key, next), sessions),
{
    let post = pre.insert(key, next);
    assert forall|o: (ClientId, OwnerId), b: BlockId| #[trigger] owner_pins(post, o, b)
        implies owner_pins(pre, o, b)
    by {
        if o == key {
            assert(owner_shared_refs(next, b) > 0);
        }
    };
    lemma_imported_sources_owners(
        imported_keys,
        imported_vals,
        blocks,
        pre,
        post,
        sessions,
        key.0,
        |_b: BlockId| false,
    );
}

/// [`imported_sources_wf`] carries over block-metadata updates that preserve liveness, non-empty
/// validity, and backing storage of every previously live block.
pub(crate) proof fn lemma_blocks_meta_preserves_imported_sources(
    old_blocks: Seq<Option<Block>>,
    new_blocks: Seq<Option<Block>>,
    imported_keys: Seq<ImportSourceKey>,
    imported_vals: Seq<BlockId>,
    owners: Map<(ClientId, OwnerId), Owner>,
    sessions: Map<ClientId, u64>,
)
    requires
        imported_sources_wf(imported_keys, imported_vals, old_blocks, owners, sessions),
        new_blocks.len() >= old_blocks.len(),
        forall|bid: int| 0 <= bid < old_blocks.len() && old_blocks[bid].is_some() ==> {
            &&& new_blocks[bid].is_some()
            &&& (old_blocks[bid].unwrap().valid.nonempty_spec()
                ==> new_blocks[bid].unwrap().valid.nonempty_spec())
            &&& (old_blocks[bid].unwrap().has_storage_spec()
                ==> new_blocks[bid].unwrap().has_storage_spec())
        },
    ensures
        imported_sources_wf(imported_keys, imported_vals, new_blocks, owners, sessions),
{
    reveal(imported_sources_wf);
    assert forall|i: int| 0 <= i < imported_keys.len() implies
        imported_entry_wf(#[trigger] imported_keys[i], imported_vals[i], new_blocks, owners, sessions)
    by {
        let key = imported_keys[i];
        let bid = imported_vals[i];
        assert(imported_entry_wf(key, bid, old_blocks, owners, sessions));
        assert(old_blocks[bid as int].is_some());
        assert(old_blocks[bid as int].unwrap().valid.nonempty_spec());
        assert(old_blocks[bid as int].unwrap().has_storage_spec());
    };
}

/// P5 pin visibility: a device copy that an epoch on trial made is pinned only by owners of
/// sessions of that epoch, so no other epoch reads what the trial wrote before it commits.
/// Opaque: a step that changes no owner, cache entry or session keeps it as is, and the lemmas
/// below carry it over the steps that do.
#[verifier::opaque]
pub(crate) open spec fn pins_visible_wf(
    owners: Map<(ClientId, OwnerId), Owner>,
    cache: Map<Key, Entry>,
    sessions: Map<ClientId, u64>,
) -> bool {
    forall|k: Key, d: int|
        cache.dom().contains(k) && 0 <= d < cache[k].device@.len()
            ==> device_pins_visible(owners, sessions, #[trigger] cache[k].device@[d])
}

/// [`pins_visible_wf`] carries over a change of the owners in which every pin of the new owners
/// is a pin of the old ones or, for an owner of `client`, a pin of a block in `added` whose every
/// device copy `client`'s session sees.
pub(crate) proof fn lemma_pins_visible_owners(
    pre: Map<(ClientId, OwnerId), Owner>,
    post: Map<(ClientId, OwnerId), Owner>,
    cache: Map<Key, Entry>,
    sessions: Map<ClientId, u64>,
    client: ClientId,
    added: spec_fn(BlockId) -> bool,
)
    requires
        pins_visible_wf(pre, cache, sessions),
        forall|o: (ClientId, OwnerId), b: BlockId| #[trigger] owner_pins(post, o, b)
            ==> owner_pins(pre, o, b) || (o.0 == client && added(b)),
        forall|k: Key, d: int|
            cache.dom().contains(k) && 0 <= d < cache[k].device@.len()
                && added((#[trigger] cache[k].device@[d]).0)
                ==> spec_visible_client(sessions, cache[k].device@[d].1, client),
    ensures
        pins_visible_wf(post, cache, sessions),
{
    reveal(pins_visible_wf);
    assert forall|k: Key, d: int|
        cache.dom().contains(k) && 0 <= d < cache[k].device@.len()
        implies device_pins_visible(post, sessions, #[trigger] cache[k].device@[d])
    by {
        let copy = cache[k].device@[d];
        assert(device_pins_visible(pre, sessions, copy));
        assert forall|o: (ClientId, OwnerId)| #[trigger] owner_pins(post, o, copy.0)
            implies spec_visible_client(sessions, copy.1, o.0)
        by {
            if owner_pins(pre, o, copy.0) {
            }
        };
    };
}

/// [`pins_visible_wf`] carries over a change of one owner, `key`, to `next` whose tables pin no
/// block the old owner did not pin.
pub(crate) proof fn lemma_pins_visible_owner_same(
    pre: Map<(ClientId, OwnerId), Owner>,
    cache: Map<Key, Entry>,
    sessions: Map<ClientId, u64>,
    key: (ClientId, OwnerId),
    next: Owner,
)
    requires
        pins_visible_wf(pre, cache, sessions),
        pre.dom().contains(key),
        forall|b: BlockId| #[trigger] owner_shared_refs(next, b) > 0
            ==> owner_shared_refs(pre[key], b) > 0,
    ensures
        pins_visible_wf(pre.insert(key, next), cache, sessions),
{
    let post = pre.insert(key, next);
    assert forall|o: (ClientId, OwnerId), b: BlockId| #[trigger] owner_pins(post, o, b)
        implies owner_pins(pre, o, b) || (o.0 == key.0 && (|_b: BlockId| false)(b))
    by {
        if o == key {
            assert(owner_shared_refs(next, b) > 0);
        }
    };
    lemma_pins_visible_owners(pre, post, cache, sessions, key.0, |_b: BlockId| false);
}

/// [`pins_visible_wf`] carries over a change of the device cache in which every device copy of
/// the new cache is one of the old cache or one whose pinning owners all see it.
pub(crate) proof fn lemma_pins_visible_cache(
    owners: Map<(ClientId, OwnerId), Owner>,
    pre: Map<Key, Entry>,
    post: Map<Key, Entry>,
    sessions: Map<ClientId, u64>,
)
    requires
        pins_visible_wf(owners, pre, sessions),
        forall|k: Key, d: int|
            post.dom().contains(k) && 0 <= d < post[k].device@.len()
                ==> (exists|k2: Key, d2: int|
                    pre.dom().contains(k2) && 0 <= d2 < pre[k2].device@.len()
                        && #[trigger] pre[k2].device@[d2] == #[trigger] post[k].device@[d])
                    || device_pins_visible(owners, sessions, post[k].device@[d]),
    ensures
        pins_visible_wf(owners, post, sessions),
{
    reveal(pins_visible_wf);
    assert forall|k: Key, d: int|
        post.dom().contains(k) && 0 <= d < post[k].device@.len()
        implies device_pins_visible(owners, sessions, #[trigger] post[k].device@[d])
    by {
        if !device_pins_visible(owners, sessions, post[k].device@[d]) {
            let (k2, d2) = choose|k2: Key, d2: int|
                pre.dom().contains(k2) && 0 <= d2 < pre[k2].device@.len()
                    && #[trigger] pre[k2].device@[d2] == post[k].device@[d];
            assert(device_pins_visible(owners, sessions, pre[k2].device@[d2]));
        }
    };
}

/// [`pins_visible_wf`] carries over a change of one cache entry at `key` to `next` (or its
/// removal) whose device copies are copies of the old entry or ones whose pinning owners all see
/// them.
pub(crate) proof fn lemma_pins_visible_entry(
    owners: Map<(ClientId, OwnerId), Owner>,
    pre: Map<Key, Entry>,
    sessions: Map<ClientId, u64>,
    key: Key,
    next: Entry,
)
    requires
        pins_visible_wf(owners, pre, sessions),
        forall|d: int| 0 <= d < next.device@.len()
            ==> (exists|d2: int| 0 <= d2 < pre[key].device@.len()
                    && pre[key].device@[d2] == #[trigger] next.device@[d])
                || device_pins_visible(owners, sessions, next.device@[d]),
        pre.dom().contains(key) || forall|d: int| 0 <= d < next.device@.len()
            ==> device_pins_visible(owners, sessions, #[trigger] next.device@[d]),
    ensures
        pins_visible_wf(owners, pre.insert(key, next), sessions),
        pins_visible_wf(owners, pre.remove(key), sessions),
{
    reveal(pins_visible_wf);
    let post = pre.insert(key, next);
    assert forall|k: Key, d: int|
        post.dom().contains(k) && 0 <= d < post[k].device@.len()
        implies device_pins_visible(owners, sessions, #[trigger] post[k].device@[d])
    by {
        if k == key {
            assert(post[k] == next);
            if !device_pins_visible(owners, sessions, next.device@[d]) {
                let d2 = choose|d2: int| 0 <= d2 < pre[key].device@.len()
                    && pre[key].device@[d2] == #[trigger] next.device@[d];
                assert(device_pins_visible(owners, sessions, pre[key].device@[d2]));
            }
        } else {
            assert(post[k] == pre[k]);
            assert(device_pins_visible(owners, sessions, pre[k].device@[d]));
        }
    };
    let gone = pre.remove(key);
    assert forall|k: Key, d: int|
        gone.dom().contains(k) && 0 <= d < gone[k].device@.len()
        implies device_pins_visible(owners, sessions, #[trigger] gone[k].device@[d])
    by {
        assert(gone[k] == pre[k]);
    };
}

/// A block with at most one device-cache reference is the block of at most one device copy.
pub(crate) proof fn lemma_device_copy_unique(cache: Seq<Entry>, bid: BlockId, c1: int, d1: int, c2: int, d2: int)
    requires
        seq_sum(cache, f_entry_device_refs(bid)) <= 1,
        0 <= c1 < cache.len(),
        0 <= c2 < cache.len(),
        0 <= d1 < cache[c1].device@.len(),
        0 <= d2 < cache[c2].device@.len(),
        cache[c1].device@[d1].0 == bid,
        cache[c2].device@[d2].0 == bid,
    ensures
        c1 == c2 && d1 == d2,
{
    lemma_seq_sum_at(cache[c1].device@, d1, f_device_refs(bid));
    lemma_seq_sum_at(cache[c2].device@, d2, f_device_refs(bid));
    if c1 != c2 {
        if c1 < c2 {
            crate::collections::lemma_seq_sum_two_at(cache, c1, c2, f_entry_device_refs(bid));
        } else {
            crate::collections::lemma_seq_sum_two_at(cache, c2, c1, f_entry_device_refs(bid));
        }
    } else if d1 != d2 {
        if d1 < d2 {
            crate::collections::lemma_seq_sum_two_at(cache[c1].device@, d1, d2, f_device_refs(bid));
        } else {
            crate::collections::lemma_seq_sum_two_at(cache[c1].device@, d2, d1, f_device_refs(bid));
        }
        lemma_seq_sum_at(cache, c1, f_entry_device_refs(bid));
    }
}

/// A block with one device copy, at entry `cidx` position `d`, is seen by every session that
/// sees that copy's maker.
pub(crate) proof fn lemma_seen_unique(
    cache: DenseMap<Key, Entry>,
    sessions: Map<ClientId, u64>,
    cidx: int,
    d: int,
    client: ClientId,
)
    requires
        cache.wf(),
        0 <= cidx < cache.keys_spec().len(),
        0 <= d < cache.vals_spec()[cidx].device@.len(),
        seq_sum(cache.vals_spec(), f_entry_device_refs(cache.vals_spec()[cidx].device@[d].0)) == 1,
        spec_visible_client(sessions, cache.vals_spec()[cidx].device@[d].1, client),
    ensures
        block_seen_map(cache.map_view(), sessions, cache.vals_spec()[cidx].device@[d].0, client),
{
    cache.lemma_wf_lens();
    let bid = cache.vals_spec()[cidx].device@[d].0;
    assert forall|k: Key, e: int|
        cache.map_view().dom().contains(k) && 0 <= e < cache.map_view()[k].device@.len()
            && (#[trigger] cache.map_view()[k].device@[e]).0 == bid
        implies spec_visible_client(sessions, cache.map_view()[k].device@[e].1, client)
    by {
        let c2 = choose|c: int| 0 <= c < cache.keys_spec().len() && cache.keys_spec()[c] == k;
        cache.lemma_map_view_at(c2);
        lemma_device_copy_unique(cache.vals_spec(), bid, cidx, d, c2, e);
    };
}

/// The maker a session's epoch stamps on its copies is one that session sees.
pub(crate) proof fn lemma_made_by_visible(sessions: Map<ClientId, u64>, trial: Map<u64, bool>, client: ClientId)
    ensures
        spec_visible_client(sessions, spec_made_by_client(sessions, trial, client), client),
{
}

/// Whether `client`'s session sees every device copy of block `bid` in `cache` (keyed form).
pub(crate) open spec fn block_seen_map(
    cache: Map<Key, Entry>,
    sessions: Map<ClientId, u64>,
    bid: BlockId,
    client: ClientId,
) -> bool {
    forall|k: Key, d: int|
        cache.dom().contains(k) && 0 <= d < cache[k].device@.len()
            && (#[trigger] cache[k].device@[d]).0 == bid
            ==> spec_visible_client(sessions, cache[k].device@[d].1, client)
}

/// Whether copy `c` loads into a device block the cache already holds: a load fill, whose
/// finish pins that block for the loading owner.
pub(crate) open spec fn is_load_fill(c: Copy) -> bool {
    c.fill && match c.to {
        Target::Owner { key: Some(_), .. } => true,
        _ => false,
    }
}

/// Every device copy of `bid` in `post` is one `pre` already had, or carries no maker (every
/// session sees it): moving from `pre` to `post` never hid a copy of `bid` from a session.
#[verifier::opaque]
pub(crate) open spec fn device_copies_kept(
    pre: Map<Key, Entry>,
    post: Map<Key, Entry>,
    bid: BlockId,
) -> bool {
    forall|k: Key, d: int|
        post.dom().contains(k) && 0 <= d < post[k].device@.len()
            && (#[trigger] post[k].device@[d]).0 == bid
            ==> post[k].device@[d].1 is None || exists|k2: Key, d2: int|
                pre.dom().contains(k2) && 0 <= d2 < pre[k2].device@.len()
                    && #[trigger] pre[k2].device@[d2] == post[k].device@[d]
}

/// Every in-flight load fill has no deadline and its task's session sees the device block it
/// fills, so the pin its finish creates is visible (P5).
#[verifier::opaque]
pub(crate) open spec fn fills_visible_wf(
    copies: Map<(QueueId, RequestId), Vec<Copy>>,
    cache: Map<Key, Entry>,
    sessions: Map<ClientId, u64>,
) -> bool {
    forall|t: (QueueId, RequestId), j: int|
        copies.dom().contains(t) && 0 <= j < copies[t]@.len()
            && is_load_fill(#[trigger] copies[t]@[j])
            ==> copies[t]@[j].deadline.is_none()
                && block_seen_map(cache, sessions, copies[t]@[j].write, t.0.0)
}

/// A session that saw every copy of `bid` still sees them once the cache only kept them.
pub(crate) proof fn lemma_seen_kept(
    pre: Map<Key, Entry>,
    post: Map<Key, Entry>,
    sessions: Map<ClientId, u64>,
    bid: BlockId,
    client: ClientId,
)
    requires
        block_seen_map(pre, sessions, bid, client),
        device_copies_kept(pre, post, bid),
    ensures
        block_seen_map(post, sessions, bid, client),
{
    reveal(device_copies_kept);
    assert forall|k: Key, d: int|
        post.dom().contains(k) && 0 <= d < post[k].device@.len()
            && (#[trigger] post[k].device@[d]).0 == bid
        implies spec_visible_client(sessions, post[k].device@[d].1, client)
    by {
        if post[k].device@[d].1 is Some {
            let (k2, d2) = choose|k2: Key, d2: int|
                pre.dom().contains(k2) && 0 <= d2 < pre[k2].device@.len()
                    && #[trigger] pre[k2].device@[d2] == post[k].device@[d];
            assert(pre[k2].device@[d2].0 == bid);
        }
    };
}

/// [`device_copies_kept`] composes along a sequence of cache states.
pub(crate) proof fn lemma_kept_trans(a: Map<Key, Entry>, b: Map<Key, Entry>, c: Map<Key, Entry>, bid: BlockId)
    requires
        device_copies_kept(a, b, bid),
        device_copies_kept(b, c, bid),
    ensures
        device_copies_kept(a, c, bid),
{
    reveal(device_copies_kept);
    assert forall|k: Key, d: int|
        c.dom().contains(k) && 0 <= d < c[k].device@.len()
            && (#[trigger] c[k].device@[d]).0 == bid
        implies c[k].device@[d].1 is None || exists|k2: Key, d2: int|
            a.dom().contains(k2) && 0 <= d2 < a[k2].device@.len()
                && #[trigger] a[k2].device@[d2] == c[k].device@[d]
    by {
        if c[k].device@[d].1 is Some {
            let (k1, d1) = choose|k1: Key, d1: int|
                b.dom().contains(k1) && 0 <= d1 < b[k1].device@.len()
                    && #[trigger] b[k1].device@[d1] == c[k].device@[d];
            assert(b[k1].device@[d1].0 == bid);
            let (k2, d2) = choose|k2: Key, d2: int|
                a.dom().contains(k2) && 0 <= d2 < a[k2].device@.len()
                    && #[trigger] a[k2].device@[d2] == b[k1].device@[d1];
            assert(a[k2].device@[d2] == c[k].device@[d]);
        }
    };
}

/// [`device_copies_kept`] for every block composes along a sequence of cache states.
pub(crate) proof fn lemma_kept_trans_all(a: Map<Key, Entry>, b: Map<Key, Entry>, c: Map<Key, Entry>)
    requires
        forall|bid: BlockId| #[trigger] device_copies_kept(a, b, bid),
        forall|bid: BlockId| #[trigger] device_copies_kept(b, c, bid),
    ensures
        forall|bid: BlockId| #[trigger] device_copies_kept(a, c, bid),
{
    assert forall|bid: BlockId| #[trigger] device_copies_kept(a, c, bid) by {
        lemma_kept_trans(a, b, c, bid);
    };
}

/// An unchanged cache keeps every copy.
pub(crate) proof fn lemma_kept_refl(m: Map<Key, Entry>)
    ensures
        forall|bid: BlockId| #[trigger] device_copies_kept(m, m, bid),
{
    reveal(device_copies_kept);
    assert forall|bid: BlockId| #[trigger] device_copies_kept(m, m, bid) by {
        assert forall|k: Key, d: int|
            m.dom().contains(k) && 0 <= d < m[k].device@.len()
                && (#[trigger] m[k].device@[d]).0 == bid
            implies m[k].device@[d].1 is None || exists|k2: Key, d2: int|
                m.dom().contains(k2) && 0 <= d2 < m[k2].device@.len()
                    && #[trigger] m[k2].device@[d2] == m[k].device@[d]
        by {
            assert(m[k].device@[d] == m[k].device@[d]);
        };
    };
}

/// Replacing (or dropping) the entry at `key` by `next`, which drops the device copy at `at`
/// or keeps every position (possibly clearing its maker), keeps every copy of every block. A
/// new key must start with no device copy.
pub(crate) proof fn lemma_cache_entry_kept(pre: Map<Key, Entry>, key: Key, next: Entry, at: Option<int>)
    requires
        pre.dom().contains(key) || next.device@.len() == 0,
        pre.dom().contains(key) ==> match at {
            Some(a) => 0 <= a < pre[key].device@.len() && next.device@ == pre[key].device@.remove(a),
            None => next.device@.len() == pre[key].device@.len() && forall|q: int|
                0 <= q < next.device@.len() ==> #[trigger] next.device@[q] == pre[key].device@[q]
                    || next.device@[q].1 is None,
        },
    ensures
        forall|bid: BlockId| #[trigger] device_copies_kept(pre, pre.insert(key, next), bid),
        forall|bid: BlockId| #[trigger] device_copies_kept(pre, pre.remove(key), bid),
{
    reveal(device_copies_kept);
    let post = pre.insert(key, next);
    assert forall|bid: BlockId| #[trigger] device_copies_kept(pre, post, bid) by {
        assert forall|k: Key, d: int|
            post.dom().contains(k) && 0 <= d < post[k].device@.len()
                && (#[trigger] post[k].device@[d]).0 == bid
            implies post[k].device@[d].1 is None || exists|k2: Key, d2: int|
                pre.dom().contains(k2) && 0 <= d2 < pre[k2].device@.len()
                    && #[trigger] pre[k2].device@[d2] == post[k].device@[d]
        by {
            if k == key {
                assert(post[k] == next);
                if next.device@[d].1 is Some {
                    match at {
                        Some(a) => {
                            if d < a {
                                assert(pre[key].device@[d] == post[k].device@[d]);
                            } else {
                                assert(pre[key].device@[d + 1] == post[k].device@[d]);
                            }
                        }
                        None => {
                            assert(pre[key].device@[d] == post[k].device@[d]);
                        }
                    }
                }
            } else {
                assert(pre[k].device@[d] == post[k].device@[d]);
            }
        };
    };
    let gone = pre.remove(key);
    assert forall|bid: BlockId| #[trigger] device_copies_kept(pre, gone, bid) by {
        assert forall|k: Key, d: int|
            gone.dom().contains(k) && 0 <= d < gone[k].device@.len()
                && (#[trigger] gone[k].device@[d]).0 == bid
            implies gone[k].device@[d].1 is None || exists|k2: Key, d2: int|
                pre.dom().contains(k2) && 0 <= d2 < pre[k2].device@.len()
                    && #[trigger] pre[k2].device@[d2] == gone[k].device@[d]
        by {
            assert(pre[k].device@[d] == gone[k].device@[d]);
        };
    };
}

/// [`pins_visible_wf`] and [`fills_visible_wf`] carry over the swap-out, edit, swap-back pattern
/// on the cache entry at `key` (then dropping the entry when `empty`), where the edit drops the
/// device copy at `at` or keeps the device copies; every copy of every block is kept.
pub(crate) proof fn lemma_cache_drop_visible(
    owners: Map<(ClientId, OwnerId), Owner>,
    copies: Map<(QueueId, RequestId), Vec<Copy>>,
    pre: Map<Key, Entry>,
    sessions: Map<ClientId, u64>,
    key: Key,
    blank: Entry,
    next: Entry,
    at: Option<int>,
    empty: bool,
    post: Map<Key, Entry>,
)
    requires
        pins_visible_wf(owners, pre, sessions),
        fills_visible_wf(copies, pre, sessions),
        pre.dom().contains(key),
        match at {
            Some(a) => 0 <= a < pre[key].device@.len() && next.device@ == pre[key].device@.remove(a),
            None => next.device@ == pre[key].device@,
        },
        post == if empty {
            pre.insert(key, blank).insert(key, next).remove(key)
        } else {
            pre.insert(key, blank).insert(key, next)
        },
    ensures
        pins_visible_wf(owners, post, sessions),
        fills_visible_wf(copies, post, sessions),
        forall|bid: BlockId| #[trigger] device_copies_kept(pre, post, bid),
{
    lemma_map_insert_twice(pre, key, blank, next);
    lemma_pins_visible_device_remove(owners, pre, sessions, key, next, at);
    lemma_cache_entry_kept(pre, key, next, at);
    lemma_fills_visible_cache(copies, pre, post, sessions, None);
}

/// Pushing device copy `(bid, maker)` onto the entry at `key` keeps every copy of every other
/// block.
pub(crate) proof fn lemma_cache_push_kept(pre: Map<Key, Entry>, key: Key, next: Entry, bid: BlockId, maker: Option<u64>)
    requires
        pre.dom().contains(key),
        next.device@ == pre[key].device@.push((bid, maker)),
    ensures
        forall|b: BlockId| b != bid ==> #[trigger] device_copies_kept(pre, pre.insert(key, next), b),
{
    reveal(device_copies_kept);
    let post = pre.insert(key, next);
    assert forall|b: BlockId| b != bid implies #[trigger] device_copies_kept(pre, post, b) by {
        assert forall|k: Key, d: int|
            post.dom().contains(k) && 0 <= d < post[k].device@.len()
                && (#[trigger] post[k].device@[d]).0 == b
            implies post[k].device@[d].1 is None || exists|k2: Key, d2: int|
                pre.dom().contains(k2) && 0 <= d2 < pre[k2].device@.len()
                    && #[trigger] pre[k2].device@[d2] == post[k].device@[d]
        by {
            if k == key {
                assert(d < pre[key].device@.len());
                assert(pre[key].device@[d] == post[k].device@[d]);
            } else {
                assert(pre[k].device@[d] == post[k].device@[d]);
            }
        };
    };
}

/// [`fills_visible_wf`] carries over a cache change that keeps every copy of every block,
/// except `except`, which no load fill writes.
pub(crate) proof fn lemma_fills_visible_cache(
    copies: Map<(QueueId, RequestId), Vec<Copy>>,
    pre: Map<Key, Entry>,
    post: Map<Key, Entry>,
    sessions: Map<ClientId, u64>,
    except: Option<BlockId>,
)
    requires
        fills_visible_wf(copies, pre, sessions),
        forall|bid: BlockId| Some(bid) != except ==> #[trigger] device_copies_kept(pre, post, bid),
        forall|t: (QueueId, RequestId), j: int|
            copies.dom().contains(t) && 0 <= j < copies[t]@.len()
                && is_load_fill(#[trigger] copies[t]@[j])
                ==> Some(copies[t]@[j].write) != except,
    ensures
        fills_visible_wf(copies, post, sessions),
{
    reveal(fills_visible_wf);
    assert forall|t: (QueueId, RequestId), j: int|
        copies.dom().contains(t) && 0 <= j < copies[t]@.len()
            && is_load_fill(#[trigger] copies[t]@[j])
        implies copies[t]@[j].deadline.is_none()
            && block_seen_map(post, sessions, copies[t]@[j].write, t.0.0)
    by {
        lemma_seen_kept(pre, post, sessions, copies[t]@[j].write, t.0.0);
    };
}

/// [`fills_visible_wf`] carries over a sessions change that keeps the session of every task
/// with a load fill.
pub(crate) proof fn lemma_fills_visible_sessions(
    copies: Map<(QueueId, RequestId), Vec<Copy>>,
    cache: Map<Key, Entry>,
    pre: Map<ClientId, u64>,
    post: Map<ClientId, u64>,
)
    requires
        fills_visible_wf(copies, cache, pre),
        forall|t: (QueueId, RequestId), j: int|
            copies.dom().contains(t) && 0 <= j < copies[t]@.len()
                && is_load_fill(#[trigger] copies[t]@[j])
                && pre.dom().contains(t.0.0)
                ==> post.dom().contains(t.0.0) && post[t.0.0] == pre[t.0.0],
    ensures
        fills_visible_wf(copies, cache, post),
{
    reveal(fills_visible_wf);
    assert forall|t: (QueueId, RequestId), j: int|
        copies.dom().contains(t) && 0 <= j < copies[t]@.len()
            && is_load_fill(#[trigger] copies[t]@[j])
        implies copies[t]@[j].deadline.is_none()
            && block_seen_map(cache, post, copies[t]@[j].write, t.0.0)
    by {
        let bid = copies[t]@[j].write;
        assert forall|k: Key, d: int|
            cache.dom().contains(k) && 0 <= d < cache[k].device@.len()
                && (#[trigger] cache[k].device@[d]).0 == bid
            implies spec_visible_client(post, cache[k].device@[d].1, t.0.0)
        by {
            assert(spec_visible_client(pre, cache[k].device@[d].1, t.0.0));
        };
    };
}

/// [`fills_visible_wf`] carries over a copies change whose every load fill was already in
/// flight for the same task.
pub(crate) proof fn lemma_fills_visible_copies(
    pre: Map<(QueueId, RequestId), Vec<Copy>>,
    post: Map<(QueueId, RequestId), Vec<Copy>>,
    cache: Map<Key, Entry>,
    sessions: Map<ClientId, u64>,
)
    requires
        fills_visible_wf(pre, cache, sessions),
        forall|t: (QueueId, RequestId), j: int|
            post.dom().contains(t) && 0 <= j < post[t]@.len()
                && is_load_fill(#[trigger] post[t]@[j])
                ==> pre.dom().contains(t) && exists|j2: int|
                    0 <= j2 < pre[t]@.len() && #[trigger] pre[t]@[j2] == post[t]@[j],
    ensures
        fills_visible_wf(post, cache, sessions),
{
    reveal(fills_visible_wf);
    assert forall|t: (QueueId, RequestId), j: int|
        post.dom().contains(t) && 0 <= j < post[t]@.len()
            && is_load_fill(#[trigger] post[t]@[j])
        implies post[t]@[j].deadline.is_none()
            && block_seen_map(cache, sessions, post[t]@[j].write, t.0.0)
    by {
        let j2 = choose|j2: int| 0 <= j2 < pre[t]@.len() && #[trigger] pre[t]@[j2] == post[t]@[j];
        assert(is_load_fill(pre[t]@[j2]));
    };
}

/// [`fills_visible_wf`] carries over starting task `task` with `list`, whose load fills have
/// no deadline and whose session sees the blocks they fill.
pub(crate) proof fn lemma_fills_visible_insert(
    pre: Map<(QueueId, RequestId), Vec<Copy>>,
    cache: Map<Key, Entry>,
    sessions: Map<ClientId, u64>,
    task: (QueueId, RequestId),
    list: Vec<Copy>,
)
    requires
        fills_visible_wf(pre, cache, sessions),
        forall|j: int| 0 <= j < list@.len() && is_load_fill(#[trigger] list@[j])
            ==> list@[j].deadline.is_none()
                && block_seen_map(cache, sessions, list@[j].write, task.0.0),
    ensures
        fills_visible_wf(pre.insert(task, list), cache, sessions),
{
    reveal(fills_visible_wf);
}

/// [`fills_visible_wf`] carries over ending task `task`.
pub(crate) proof fn lemma_fills_visible_remove(
    pre: Map<(QueueId, RequestId), Vec<Copy>>,
    cache: Map<Key, Entry>,
    sessions: Map<ClientId, u64>,
    task: (QueueId, RequestId),
)
    requires
        fills_visible_wf(pre, cache, sessions),
    ensures
        fills_visible_wf(pre.remove(task), cache, sessions),
{
    reveal(fills_visible_wf);
}

/// [`fills_visible_wf`] carries over taking the first copy off task `task`'s list.
pub(crate) proof fn lemma_fills_visible_pop(
    pre: Map<(QueueId, RequestId), Vec<Copy>>,
    cache: Map<Key, Entry>,
    sessions: Map<ClientId, u64>,
    task: (QueueId, RequestId),
    list: Vec<Copy>,
)
    requires
        fills_visible_wf(pre, cache, sessions),
        pre.dom().contains(task),
        pre[task]@.len() > 0,
        list@ == pre[task]@.remove(0),
    ensures
        fills_visible_wf(pre.insert(task, list), cache, sessions),
{
    reveal(fills_visible_wf);
    let post = pre.insert(task, list);
    assert forall|t: (QueueId, RequestId), j: int|
        post.dom().contains(t) && 0 <= j < post[t]@.len()
            && is_load_fill(#[trigger] post[t]@[j])
        implies post[t]@[j].deadline.is_none()
            && block_seen_map(cache, sessions, post[t]@[j].write, t.0.0)
    by {
        if t == task {
            assert(post[t]@[j] == pre[task]@[j + 1]);
        } else {
            assert(post[t] == pre[t]);
        }
    };
}

/// [`fills_visible_wf`] carries over replacing task `task`'s list by one without load fills.
pub(crate) proof fn lemma_fills_visible_no_fills(
    pre: Map<(QueueId, RequestId), Vec<Copy>>,
    cache: Map<Key, Entry>,
    sessions: Map<ClientId, u64>,
    task: (QueueId, RequestId),
    list: Vec<Copy>,
)
    requires
        fills_visible_wf(pre, cache, sessions),
        forall|j: int| 0 <= j < list@.len() ==> !is_load_fill(#[trigger] list@[j]),
    ensures
        fills_visible_wf(pre.insert(task, list), cache, sessions),
{
    reveal(fills_visible_wf);
}

/// The load fills of the copies of a well-formed pool write blocks with exactly one device copy.
pub(crate) proof fn lemma_load_fill_refs(
    copies: DenseMap<(QueueId, RequestId), Vec<Copy>>,
    cache: Seq<Entry>,
    t: (QueueId, RequestId),
    j: int,
)
    requires
        copies.wf(),
        fill_copies_cache_wf(copies.vals_spec(), cache),
        copies.map_view().dom().contains(t),
        0 <= j < copies.map_view()[t]@.len(),
        is_load_fill(copies.map_view()[t]@[j]),
    ensures
        seq_sum(cache, f_entry_device_refs(copies.map_view()[t]@[j].write)) == 1,
{
    copies.lemma_wf_lens();
    let idx = choose|idx: int| 0 <= idx < copies.keys_spec().len() && copies.keys_spec()[idx] == t;
    copies.lemma_map_view_at(idx);
    assert(copies.vals_spec()[idx]@[j] == copies.map_view()[t]@[j]);
}

/// [`pins_visible_wf`] carries over pushing device copy `(bid, maker)`, which every owner that
/// pins `bid` sees, onto the cache entry at `key`.
pub(crate) proof fn lemma_pins_visible_push(
    owners: Map<(ClientId, OwnerId), Owner>,
    pre: Map<Key, Entry>,
    sessions: Map<ClientId, u64>,
    key: Key,
    next: Entry,
    bid: BlockId,
    maker: Option<u64>,
)
    requires
        pins_visible_wf(owners, pre, sessions),
        pre.dom().contains(key),
        next.device@ == pre[key].device@.push((bid, maker)),
        device_pins_visible(owners, sessions, (bid, maker)),
    ensures
        pins_visible_wf(owners, pre.insert(key, next), sessions),
{
    assert forall|d: int| 0 <= d < next.device@.len()
    implies (exists|d2: int| 0 <= d2 < pre[key].device@.len()
            && pre[key].device@[d2] == #[trigger] next.device@[d])
        || device_pins_visible(owners, sessions, next.device@[d])
    by {
        if d < pre[key].device@.len() {
            assert(pre[key].device@[d] == next.device@[d]);
        } else {
            assert(next.device@[d] == (bid, maker));
        }
    };
    lemma_pins_visible_entry(owners, pre, sessions, key, next);
}

/// Writing a map key twice leaves the second value: the swap-out, swap-back
/// pattern on one cache entry equals one insert (or one remove when the
/// entry is dropped afterwards).
pub(crate) proof fn lemma_map_insert_twice<K, V>(m: Map<K, V>, k: K, a: V, b: V)
    ensures
        m.insert(k, a).insert(k, b) == m.insert(k, b),
        m.insert(k, a).insert(k, b).remove(k) == m.remove(k),
{
    assert(m.insert(k, a).insert(k, b) =~= m.insert(k, b));
    assert(m.insert(k, a).insert(k, b).remove(k) =~= m.remove(k));
}

/// [`pins_visible_wf`] carries over removing device copy `at` (or none) of the cache entry at
/// `key`, leaving the entry as `next` or dropping it.
pub(crate) proof fn lemma_pins_visible_device_remove(
    owners: Map<(ClientId, OwnerId), Owner>,
    pre: Map<Key, Entry>,
    sessions: Map<ClientId, u64>,
    key: Key,
    next: Entry,
    at: Option<int>,
)
    requires
        pins_visible_wf(owners, pre, sessions),
        pre.dom().contains(key),
        match at {
            Some(a) => 0 <= a < pre[key].device@.len() && next.device@ == pre[key].device@.remove(a),
            None => next.device@ == pre[key].device@,
        },
    ensures
        pins_visible_wf(owners, pre.insert(key, next), sessions),
        pins_visible_wf(owners, pre.remove(key), sessions),
{
    assert forall|q: int| 0 <= q < next.device@.len()
    implies (exists|d2: int| 0 <= d2 < pre[key].device@.len()
            && pre[key].device@[d2] == #[trigger] next.device@[q])
        || device_pins_visible(owners, sessions, next.device@[q])
    by {
        match at {
            Some(a) => {
                if q < a {
                    assert(pre[key].device@[q] == next.device@[q]);
                } else {
                    assert(pre[key].device@[q + 1] == next.device@[q]);
                }
            }
            None => {
                assert(pre[key].device@[q] == next.device@[q]);
            }
        }
    };
    lemma_pins_visible_entry(owners, pre, sessions, key, next);
}

/// An owner whose table at `class` loses entries pins no block it did not pin before.
pub(crate) proof fn lemma_owner_table_shrink_pins(pre: Owner, next: Owner, class: int)
    requires
        0 <= class < pre.tables@.len(),
        next.tables@ =~= pre.tables@.update(class, next.tables@[class]),
        forall|b: BlockId|
            owner_table_shared_refs(next.tables@[class]@, b) <= owner_table_shared_refs(pre.tables@[class]@, b),
    ensures
        forall|b: BlockId| #[trigger] owner_shared_refs(next, b) > 0 ==> owner_shared_refs(pre, b) > 0,
{
    assert forall|b: BlockId| #[trigger] owner_shared_refs(next, b) > 0 implies owner_shared_refs(pre, b) > 0 by {
        lemma_seq_sum_update(pre.tables@, class, next.tables@[class], f_owner_table_shared_refs(b));
    };
}

/// [`pins_visible_wf`] carries over sharing block `bid`, which no owner pinned and no device copy
/// was of: its new device copy `(bid, maker)` is pushed onto the entry at `key`, and only owner
/// `pinner`, whose session sees `maker`, may pin it.
pub(crate) proof fn lemma_pins_visible_share(
    pre_owners: Map<(ClientId, OwnerId), Owner>,
    post_owners: Map<(ClientId, OwnerId), Owner>,
    pre: Map<Key, Entry>,
    sessions: Map<ClientId, u64>,
    pinner: (ClientId, OwnerId),
    key: Key,
    next: Entry,
    bid: BlockId,
    maker: Option<u64>,
)
    requires
        pins_visible_wf(pre_owners, pre, sessions),
        forall|o: (ClientId, OwnerId), b: BlockId| #[trigger] owner_pins(post_owners, o, b)
            ==> owner_pins(pre_owners, o, b) || (o == pinner && b == bid),
        forall|o: (ClientId, OwnerId)| !#[trigger] owner_pins(pre_owners, o, bid),
        forall|k: Key, d: int|
            pre.dom().contains(k) && 0 <= d < pre[k].device@.len()
                ==> (#[trigger] pre[k].device@[d]).0 != bid,
        spec_visible_client(sessions, maker, pinner.0),
        pre.dom().contains(key),
        next.device@ == pre[key].device@.push((bid, maker)),
    ensures
        pins_visible_wf(post_owners, pre.insert(key, next), sessions),
{
    let added = |b: BlockId| b == bid;
    assert forall|o: (ClientId, OwnerId), b: BlockId| #[trigger] owner_pins(post_owners, o, b)
        implies owner_pins(pre_owners, o, b) || (o.0 == pinner.0 && added(b))
    by {};
    lemma_pins_visible_owners(pre_owners, post_owners, pre, sessions, pinner.0, added);
    assert forall|o: (ClientId, OwnerId)| #[trigger] owner_pins(post_owners, o, bid)
        implies spec_visible_client(sessions, maker, o.0)
    by {
        assert(!owner_pins(pre_owners, o, bid));
    };
    assert(device_pins_visible(post_owners, sessions, (bid, maker)));
    lemma_pins_visible_push(post_owners, pre, sessions, key, next, bid, maker);
}

/// An owner pins every block that one of its tables holds shared.
pub(crate) proof fn lemma_owner_pins_at(owner: Owner, cls: int, j: int, bid: BlockId)
    requires
        0 <= cls < owner.tables@.len(),
        0 <= j < owner.tables@[cls]@.len(),
        owner.tables@[cls]@[j].1 == Held::Shared(bid),
    ensures
        owner_shared_refs(owner, bid) > 0,
{
    lemma_seq_sum_at(owner.tables@[cls]@, j, f_held_shared_refs(bid));
    lemma_seq_sum_at(owner.tables@, cls, f_owner_table_shared_refs(bid));
}

/// A pool-wide shared reference count of zero leaves no owner pinning the block.
pub(crate) proof fn lemma_no_owner_pins(
    owners: &DenseMap<(ClientId, OwnerId), Owner>,
    o: (ClientId, OwnerId),
    bid: BlockId,
)
    requires
        owners.wf(),
        seq_sum(owners.vals_spec(), f_owner_shared_refs(bid)) == 0,
    ensures
        !owner_pins(owners.map_view(), o, bid),
{
    if owners.dom_spec().contains(o) {
        owners.lemma_wf_lens();
        let i = choose|i: int| 0 <= i < owners.keys_spec().len() && owners.keys_spec()[i] == o;
        owners.lemma_map_view_at(i);
        lemma_seq_sum_at(owners.vals_spec(), i, f_owner_shared_refs(bid));
    }
}

/// Every group's memory index and every region's dedicated memory index lies below `Memories::CAPACITY` (64).
pub(crate) open spec fn memories_indices_wf(
    groups: Seq<Group>,
    regions: Seq<Region>,
) -> bool {
    &&& forall|gi: int| 0 <= gi < groups.len() ==> (#[trigger] groups[gi]).memory < 64
    &&& forall|ri: int| 0 <= ri < regions.len() ==> match (#[trigger] regions[ri]).memory_spec() {
        Some(m) => m < 64,
        None => true,
    }
}

/// Proves exact refcount balance and role exclusivity after `share_commit_swap`.
#[verifier::spinoff_prover]
pub(crate) proof fn lemma_share_swap_refs_and_roles(
    blocks: Seq<Option<Block>>,
    pre_cache: Seq<Entry>,
    new_cache: Seq<Entry>,
    cidx: int,
    pre_entry: Entry,
    new_entry: Entry,
    maker: Option<u64>,
    pre_owners: Seq<Owner>,
    new_owners: Seq<Owner>,
    new_owner_ghost: Option<(usize, Owner)>,
    class: int,
    block: BlockId,
    groups: Seq<Group>,
    holds: Seq<Vec<BlockId>>,
    borrows: Seq<Vec<BlockId>>,
    placing: Seq<Placing>,
    copies: Seq<Vec<Copy>>,
    imported: Seq<BlockId>,
    pre_gh: spec_fn(BlockId) -> nat,
    new_gh: spec_fn(BlockId) -> nat,
    gp: spec_fn(BlockId) -> nat,
    pre_gc: spec_fn(BlockId) -> nat,
    new_gc: spec_fn(BlockId) -> nat,
)
    requires
        refs_balanced_fields(blocks, pre_gh, pre_cache, pre_owners, groups, holds, borrows, placing, copies, imported),
        roles_ok_fields(pre_cache, pre_owners, groups, holds, copies, imported, pre_gh, gp, pre_gc),
        held_at(pre_gh, block) >= 1,
        held_at(pre_gc, block) >= 1,
        new_gh == held_dec(pre_gh, block, 1),
        new_gc == held_dec(pre_gc, block, 1),
        0 <= cidx < pre_cache.len(),
        pre_entry == pre_cache[cidx],
        new_entry.device@ =~= pre_entry.device@.push((block, maker)),
        new_entry.host == pre_entry.host,
        new_cache =~= pre_cache.update(cidx, new_entry),
        match new_owner_ghost {
            Some((oidx, new_owner)) => {
                &&& 0 <= oidx < pre_owners.len()
                &&& 0 <= class < pre_owners[oidx as int].tables@.len()
                &&& new_owner.slot == pre_owners[oidx as int].slot
                &&& new_owner.tables@ =~= pre_owners[oidx as int].tables@.update(class, new_owner.tables@[class])
                &&& new_owners =~= pre_owners.update(oidx as int, new_owner)
                &&& forall|b: BlockId| #[trigger] seq_sum(new_owner.tables@[class]@, f_held_refs(b))
                    == seq_sum(pre_owners[oidx as int].tables@[class]@, f_held_refs(b))
                &&& forall|b: BlockId| #[trigger] seq_sum(new_owner.tables@[class]@, f_held_priv_refs(b))
                    + (if b == block { 1nat } else { 0nat })
                    == seq_sum(pre_owners[oidx as int].tables@[class]@, f_held_priv_refs(b))
                &&& forall|b: BlockId| #[trigger] seq_sum(new_owner.tables@[class]@, f_held_shared_refs(b))
                    == seq_sum(pre_owners[oidx as int].tables@[class]@, f_held_shared_refs(b))
                        + (if b == block { 1nat } else { 0nat })
            }
            None => new_owners == pre_owners && seq_sum(pre_owners, f_owner_priv_refs(block)) == 0,
        },
    ensures
        refs_balanced_fields(blocks, new_gh, new_cache, new_owners, groups, holds, borrows, placing, copies, imported),
        roles_ok_fields(new_cache, new_owners, groups, holds, copies, imported, new_gh, gp, new_gc),
        forall|b: BlockId| #[trigger] seq_sum(new_owners, f_owner_priv_refs(b))
            + (if new_owner_ghost.is_some() && b == block { 1nat } else { 0nat })
            == seq_sum(pre_owners, f_owner_priv_refs(b)),
        forall|b: BlockId| #[trigger] seq_sum(new_cache, f_entry_device_refs(b))
            == seq_sum(pre_cache, f_entry_device_refs(b)) + (if b == block { 1nat } else { 0nat }),
        forall|b: BlockId| #[trigger] seq_sum(new_cache, f_entry_host_refs(b))
            == seq_sum(pre_cache, f_entry_host_refs(b)),
{
    assert(block_roles_ok_fields(pre_cache, pre_owners, groups, holds, copies, imported, pre_gh, gp, pre_gc, block));
    assert forall|b: BlockId| #[trigger] seq_sum(new_owners, f_owner_refs(b))
        == seq_sum(pre_owners, f_owner_refs(b))
    by {
        if let Some((oidx, new_owner)) = new_owner_ghost {
            let pre_owner = pre_owners[oidx as int];
            lemma_seq_sum_update(pre_owner.tables@, class, new_owner.tables@[class], f_owner_table_refs(b));
            lemma_seq_sum_update(pre_owners, oidx as int, new_owner, f_owner_refs(b));
        }
    };
    assert forall|b: BlockId| #[trigger] seq_sum(new_owners, f_owner_slot_refs(b))
        == seq_sum(pre_owners, f_owner_slot_refs(b))
    by {
        if let Some((oidx, new_owner)) = new_owner_ghost {
            lemma_seq_sum_update(pre_owners, oidx as int, new_owner, f_owner_slot_refs(b));
        }
    };
    assert forall|b: BlockId| #[trigger] seq_sum(new_owners, f_owner_priv_refs(b))
        + (if new_owner_ghost.is_some() && b == block { 1nat } else { 0nat })
        == seq_sum(pre_owners, f_owner_priv_refs(b))
    by {
        if let Some((oidx, new_owner)) = new_owner_ghost {
            let pre_owner = pre_owners[oidx as int];
            lemma_seq_sum_update(pre_owner.tables@, class, new_owner.tables@[class], f_owner_table_priv_refs(b));
            lemma_seq_sum_update(pre_owners, oidx as int, new_owner, f_owner_priv_refs(b));
        }
    };
    assert forall|b: BlockId| #[trigger] seq_sum(new_owners, f_owner_shared_refs(b))
        == seq_sum(pre_owners, f_owner_shared_refs(b))
            + (if new_owner_ghost.is_some() && b == block { 1nat } else { 0nat })
    by {
        if let Some((oidx, new_owner)) = new_owner_ghost {
            let pre_owner = pre_owners[oidx as int];
            lemma_seq_sum_update(pre_owner.tables@, class, new_owner.tables@[class], f_owner_table_shared_refs(b));
            lemma_seq_sum_update(pre_owners, oidx as int, new_owner, f_owner_shared_refs(b));
        }
    };
    assert forall|b: BlockId| #[trigger] seq_sum(new_cache, f_entry_refs(b))
        == seq_sum(pre_cache, f_entry_refs(b)) + (if b == block { 1nat } else { 0nat })
    by {
        lemma_seq_sum_push(pre_entry.device@, (block, maker), f_device_refs(b));
        lemma_seq_sum_update(pre_cache, cidx, new_entry, f_entry_refs(b));
    };
    assert forall|b: BlockId| #[trigger] seq_sum(new_cache, f_entry_device_refs(b))
        == seq_sum(pre_cache, f_entry_device_refs(b)) + (if b == block { 1nat } else { 0nat })
    by {
        lemma_seq_sum_push(pre_entry.device@, (block, maker), f_device_refs(b));
        lemma_seq_sum_update(pre_cache, cidx, new_entry, f_entry_device_refs(b));
    };
    assert forall|b: BlockId| #[trigger] seq_sum(new_cache, f_entry_host_refs(b))
        == seq_sum(pre_cache, f_entry_host_refs(b))
    by {
        lemma_seq_sum_update(pre_cache, cidx, new_entry, f_entry_host_refs(b));
    };
    assert forall|b: BlockId| #[trigger] block_refs_ok_fields(
        blocks, new_gh, new_cache, new_owners, groups, holds, borrows, placing, copies, imported, b,
    ) by {
        assert(block_refs_ok_fields(
            blocks, pre_gh, pre_cache, pre_owners, groups, holds, borrows, placing, copies, imported, b,
        ));
    };
    assert forall|b: BlockId| #[trigger] block_roles_ok_fields(
        new_cache, new_owners, groups, holds, copies, imported, new_gh, gp, new_gc, b,
    ) by {
        assert(block_roles_ok_fields(
            pre_cache, pre_owners, groups, holds, copies, imported, pre_gh, gp, pre_gc, b,
        ));
    };
}

/// Proves cache/copy/deferred/slot/owner-validity well-formedness after `share_commit_swap`.
#[verifier::spinoff_prover]
pub(crate) proof fn lemma_share_swap_wf(
    blocks: Seq<Option<Block>>,
    pre_cache: Seq<Entry>,
    new_cache: Seq<Entry>,
    cidx: int,
    pre_entry: Entry,
    new_entry: Entry,
    maker: Option<u64>,
    pre_owners: Seq<Owner>,
    new_owners: Seq<Owner>,
    pre_owners_map: Map<(ClientId, OwnerId), Owner>,
    new_owners_map: Map<(ClientId, OwnerId), Owner>,
    new_owner_ghost: Option<(usize, Owner)>,
    client: ClientId,
    owner: OwnerId,
    class: u8,
    at: u32,
    block: BlockId,
    groups: Seq<Group>,
    copies_vals: Seq<Vec<Copy>>,
    copies_map: Map<(QueueId, RequestId), Vec<Copy>>,
    new_gc: spec_fn(BlockId) -> nat,
)
    requires
        (block as int) < blocks.len(),
        blocks[block as int].is_some(),
        blocks[block as int].unwrap().valid.nonempty_spec(),
        blocks[block as int].unwrap().has_storage_spec(),
        cache_entries_wf(pre_cache, blocks),
        fill_copies_cache_wf(copies_vals, pre_cache),
        deferred_commits_wf(groups, pre_owners, pre_owners_map, blocks),
        slot_copies_wf(copies_map, pre_owners_map),
        owners_priv_valid_wf(pre_owners, blocks),
        0 <= cidx < pre_cache.len(),
        pre_entry == pre_cache[cidx],
        new_entry.device@ =~= pre_entry.device@.push((block, maker)),
        new_entry.host == pre_entry.host,
        new_cache =~= pre_cache.update(cidx, new_entry),
        forall|d: int| 0 <= d < pre_entry.device@.len() ==> {
            let ob = (#[trigger] pre_entry.device@[d]).0;
            blocks[ob as int].unwrap().region_spec() != blocks[block as int].unwrap().region_spec()
        },
        seq_sum(pre_cache, f_entry_device_refs(block)) == 0,
        seq_sum(new_owners, f_owner_priv_refs(block)) == 0,
        forall|b: BlockId| #[trigger] seq_sum(new_owners, f_owner_priv_refs(b))
            + (if new_owner_ghost.is_some() && b == block { 1nat } else { 0nat })
            == seq_sum(pre_owners, f_owner_priv_refs(b)),
        forall|b: BlockId| #[trigger] seq_sum(new_cache, f_entry_device_refs(b))
            == seq_sum(pre_cache, f_entry_device_refs(b)) + (if b == block { 1nat } else { 0nat }),
        forall|b: BlockId| #[trigger] seq_sum(new_cache, f_entry_host_refs(b))
            == seq_sum(pre_cache, f_entry_host_refs(b)),
        match new_owner_ghost {
            Some((oidx, new_owner)) => {
                &&& 0 <= oidx < pre_owners.len()
                &&& (class as int) < pre_owners[oidx as int].tables@.len()
                &&& new_owner.slot == pre_owners[oidx as int].slot
                &&& new_owner.tables@ =~= pre_owners[oidx as int].tables@.update(
                    class as int,
                    new_owner.tables@[class as int],
                )
                &&& table_sorted(new_owner.tables@[class as int]@)
                &&& table_lookup_spec(pre_owners[oidx as int].tables@[class as int]@, at)
                    == Some(Held::Private(block))
                &&& table_lookup_spec(new_owner.tables@[class as int]@, at)
                    == Some(Held::Shared(block))
                &&& forall|p: u32| p != at ==>
                    table_lookup_spec(new_owner.tables@[class as int]@, p)
                        == table_lookup_spec(pre_owners[oidx as int].tables@[class as int]@, p)
                &&& new_owners =~= pre_owners.update(oidx as int, new_owner)
                &&& pre_owners_map.dom().contains((client, owner))
                &&& pre_owners_map[(client, owner)] == pre_owners[oidx as int]
                &&& new_owners_map =~= pre_owners_map.insert((client, owner), new_owner)
            }
            None => new_owners == pre_owners && new_owners_map == pre_owners_map,
        },
    ensures
        cache_entries_wf(new_cache, blocks),
        fill_copies_cache_wf(copies_vals, new_cache),
        deferred_commits_wf(groups, new_owners, new_owners_map, blocks),
        slot_copies_wf(copies_map, new_owners_map),
        owners_priv_valid_wf(new_owners, blocks),
        forall|c: ClientId, ow: OwnerId, cls: u8, a: u32, b2: BlockId|
            #![trigger owner_priv_at_ok(new_owners, new_owners_map, c, ow, cls, a, b2)]
            held_at(new_gc, b2) >= 1
                && owner_priv_at_ok(pre_owners, pre_owners_map, c, ow, cls, a, b2)
                ==> owner_priv_at_ok(new_owners, new_owners_map, c, ow, cls, a, b2),
{
    assert(cache_entries_wf(new_cache, blocks)) by {
        assert forall|ci: int| 0 <= ci < new_cache.len() implies {
            let dev = (#[trigger] new_cache[ci]).device@;
            &&& forall|d: int| 0 <= d < dev.len() ==> {
                let b2 = (#[trigger] dev[d]).0;
                (b2 as int) < blocks.len()
                    && blocks[b2 as int].is_some()
                    && blocks[b2 as int].unwrap().valid.nonempty_spec()
                    && blocks[b2 as int].unwrap().has_storage_spec()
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
            if ci == cidx {
                let dev = new_cache[ci].device@;
                assert forall|d: int| 0 <= d < dev.len() implies {
                    let b2 = (#[trigger] dev[d]).0;
                    (b2 as int) < blocks.len()
                        && blocks[b2 as int].is_some()
                        && blocks[b2 as int].unwrap().valid.nonempty_spec()
                        && blocks[b2 as int].unwrap().has_storage_spec()
                } by {
                    if d < pre_entry.device@.len() {
                        assert(dev[d] == pre_entry.device@[d]);
                    }
                };
                assert forall|d1: int, d2: int|
                    #![trigger dev[d1], dev[d2]]
                    0 <= d1 < d2 < dev.len() implies {
                        let b1 = dev[d1].0;
                        let b2 = dev[d2].0;
                        blocks[b1 as int].unwrap().region_spec()
                            != blocks[b2 as int].unwrap().region_spec()
                    }
                by {
                    if d2 < pre_entry.device@.len() {
                        assert(dev[d1] == pre_entry.device@[d1]);
                        assert(dev[d2] == pre_entry.device@[d2]);
                    } else {
                        assert(dev[d1] == pre_entry.device@[d1]);
                        assert(dev[d2].0 == block);
                    }
                };
            } else {
                assert(new_cache[ci] == pre_cache[ci]);
            }
        };
    };
    assert(fill_copies_cache_wf(copies_vals, new_cache)) by {
        assert forall|ti: int, ci: int|
            0 <= ti < copies_vals.len()
                && 0 <= ci < (#[trigger] copies_vals[ti])@.len()
        implies {
            let cp = (#[trigger] copies_vals[ti]@[ci]);
            cp.fill ==> match cp.to {
                Target::Owner { key: Some(_), .. } =>
                    seq_sum(new_cache, f_entry_device_refs(cp.write)) == 1,
                Target::Entry { remote: false, .. } =>
                    seq_sum(new_cache, f_entry_host_refs(cp.write)) == 1
                        && forall|k: int| 0 <= k < copies_vals[ti]@.len()
                            ==> (#[trigger] copies_vals[ti]@[k]).deadline.is_none(),
                Target::Memory { .. } => true,
                _ => false,
            }
        } by {
            let cp = copies_vals[ti]@[ci];
            if cp.fill {
                match cp.to {
                    Target::Owner { key: Some(_), .. } => {
                        assert(seq_sum(pre_cache, f_entry_device_refs(cp.write)) == 1);
                        assert(cp.write != block);
                    }
                    _ => {}
                }
            }
        };
    };
    assert(deferred_commits_wf(groups, new_owners, new_owners_map, blocks)) by {
        assert forall|gi: int, di: int|
            0 <= gi < groups.len()
                && 0 <= di < (#[trigger] groups[gi]).deferred@.len()
        implies deferred_item_wf(
            new_owners,
            new_owners_map,
            blocks,
            (#[trigger] groups[gi].deferred@[di]).1,
        ) by {
            let d = groups[gi].deferred@[di].1;
            assert(deferred_item_wf(pre_owners, pre_owners_map, blocks, d));
            match d {
                Deferred::Commit { queue: dq, owner: oid, class: c2, at: at2, block: b2, .. }
                | Deferred::Seal { queue: dq, owner: oid, class: c2, at: at2, block: b2, .. } => {
                    if seq_sum(new_owners, f_owner_priv_refs(b2)) > 0 {
                        assert(b2 != block);
                        if let Some((oidx, _)) = new_owner_ghost {
                            if (dq.0, oid) == (client, owner) && c2 == class && at2 == at {
                                assert(table_lookup_spec(pre_owners[oidx as int].tables@[class as int]@, at)
                                    == Some(Held::Private(block)));
                            }
                        }
                    }
                }
                _ => {}
            }
        };
    };
    assert forall|c: ClientId, ow: OwnerId, cls: u8, a: u32, b2: BlockId|
        #![trigger owner_priv_at_ok(new_owners, new_owners_map, c, ow, cls, a, b2)]
        held_at(new_gc, b2) >= 1
            && owner_priv_at_ok(pre_owners, pre_owners_map, c, ow, cls, a, b2)
    implies owner_priv_at_ok(new_owners, new_owners_map, c, ow, cls, a, b2) by {
        if seq_sum(new_owners, f_owner_priv_refs(b2)) > 0 {
            assert(b2 != block);
            if let Some((oidx, _)) = new_owner_ghost {
                if (c, ow) == (client, owner) && cls == class && a == at {
                    assert(table_lookup_spec(pre_owners[oidx as int].tables@[class as int]@, at)
                        == Some(Held::Private(block)));
                }
            }
        }
    };
    assert(slot_copies_wf(copies_map, new_owners_map)) by {
        if new_owner_ghost.is_some() {
            assert forall|task: (QueueId, RequestId), ci: int|
                copies_map.dom().contains(task)
                    && 0 <= ci < (#[trigger] copies_map[task])@.len()
            implies {
                let cp = (#[trigger] copies_map[task]@[ci]);
                match cp.to {
                    Target::Slot { owner: ow } => {
                        &&& !cp.fill
                        &&& forall|c2: ClientId, o2: OwnerId|
                            #![trigger new_owners_map[(c2, o2)]]
                            new_owners_map.dom().contains((c2, o2))
                                && new_owners_map[(c2, o2)].slot == cp.write
                                ==> c2 == task.0.0 && o2 == ow
                    }
                    _ => true,
                }
            } by {
                let cp = copies_map[task]@[ci];
                match cp.to {
                    Target::Slot { owner: ow } => {
                        assert forall|c2: ClientId, o2: OwnerId|
                            #![trigger new_owners_map[(c2, o2)]]
                            new_owners_map.dom().contains((c2, o2))
                                && new_owners_map[(c2, o2)].slot == cp.write
                        implies c2 == task.0.0 && o2 == ow by {
                            assert(pre_owners_map[(c2, o2)].slot == cp.write);
                        };
                    }
                    _ => {}
                }
            };
        }
    };
    assert(owners_priv_valid_wf(new_owners, blocks)) by {
        if let Some((oidx, new_owner)) = new_owner_ghost {
            let pre_owner = pre_owners[oidx as int];
            assert forall|oi: int, cls: int, j: int|
                0 <= oi < new_owners.len()
                    && 0 <= cls < (#[trigger] new_owners[oi]).tables@.len()
                    && 0 <= j < (#[trigger] new_owners[oi].tables@[cls])@.len()
            implies match (#[trigger] new_owners[oi].tables@[cls]@[j]).1 {
                Held::Private(bid) => (bid as int) < blocks.len()
                    && blocks[bid as int].is_some()
                    && blocks[bid as int].unwrap().valid.nonempty_spec(),
                Held::Shared(_) => true,
            } by {
                if oi == oidx as int && cls == class as int {
                    let pair = new_owner.tables@[class as int]@[j];
                    assert(table_lookup_spec(new_owner.tables@[class as int]@, pair.0) == Some(pair.1)) by {
                        let tbl_s = new_owner.tables@[class as int]@;
                        let k = pair.0;
                        assert(table_sorted(tbl_s));
                        let idx_j = choose|m: int| 0 <= m < tbl_s.len() && tbl_s[m].0 == k;
                        if idx_j < j { assert(tbl_s[idx_j].0 < tbl_s[j].0); }
                        else if j < idx_j { assert(tbl_s[j].0 < tbl_s[idx_j].0); }
                    };
                    if pair.0 == at {
                        assert(pair.1 == Held::Shared(block));
                    } else {
                        assert(table_lookup_spec(pre_owner.tables@[class as int]@, pair.0) == Some(pair.1));
                        let pj = choose|m: int|
                            0 <= m < pre_owner.tables@[class as int]@.len()
                                && pre_owner.tables@[class as int]@[m].0 == pair.0;
                        assert(pre_owner.tables@[class as int]@[pj].1 == pair.1);
                    }
                } else if oi == oidx as int {
                    assert(new_owners[oi].tables@[cls]@ == pre_owners[oi].tables@[cls]@);
                } else {
                    assert(new_owners[oi] == pre_owners[oi]);
                }
            };
        }
    };
}

/// Preserves block-dependent role invariants whenever existing live blocks remain live, preserve
/// non-empty validity, and preserve storage and `region_spec`.
pub(crate) proof fn lemma_blocks_meta_preserves_roles_inv(
    old_blocks: Seq<Option<Block>>,
    new_blocks: Seq<Option<Block>>,
    cache: Seq<Entry>,
    owners_vals: Seq<Owner>,
    owners_map: Map<(ClientId, OwnerId), Owner>,
    groups: Seq<Group>,
    copies: Seq<Vec<Copy>>,
)
    requires
        cache_entries_wf(cache, old_blocks),
        deferred_commits_wf(groups, owners_vals, owners_map, old_blocks),
        owners_priv_valid_wf(owners_vals, old_blocks),
        copies_valid_mem_wf(copies, old_blocks),
        new_blocks.len() >= old_blocks.len(),
        forall|bid: int| 0 <= bid < old_blocks.len() && old_blocks[bid].is_some() ==> {
            &&& new_blocks[bid].is_some()
            &&& (old_blocks[bid].unwrap().valid.nonempty_spec()
                ==> new_blocks[bid].unwrap().valid.nonempty_spec())
            &&& (old_blocks[bid].unwrap().has_storage_spec()
                ==> new_blocks[bid].unwrap().has_storage_spec()
                    && new_blocks[bid].unwrap().region_spec() == old_blocks[bid].unwrap().region_spec())
        },
    ensures
        cache_entries_wf(cache, new_blocks),
        deferred_commits_wf(groups, owners_vals, owners_map, new_blocks),
        owners_priv_valid_wf(owners_vals, new_blocks),
        copies_valid_mem_wf(copies, new_blocks),
{
    assert(cache_entries_wf(cache, new_blocks)) by {
        assert forall|ci: int| 0 <= ci < cache.len() implies {
            let dev = (#[trigger] cache[ci]).device@;
            &&& forall|d: int| 0 <= d < dev.len() ==> {
                let bid = (#[trigger] dev[d]).0;
                (bid as int) < new_blocks.len()
                    && new_blocks[bid as int].is_some()
                    && new_blocks[bid as int].unwrap().valid.nonempty_spec()
                    && new_blocks[bid as int].unwrap().has_storage_spec()
            }
            &&& forall|d1: int, d2: int|
                #![trigger dev[d1], dev[d2]]
                0 <= d1 < d2 < dev.len() ==> {
                    let b1 = dev[d1].0;
                    let b2 = dev[d2].0;
                    new_blocks[b1 as int].unwrap().region_spec()
                        != new_blocks[b2 as int].unwrap().region_spec()
                }
        } by {
            let dev = cache[ci].device@;
            assert forall|d: int| 0 <= d < dev.len() implies {
                let bid = (#[trigger] dev[d]).0;
                (bid as int) < new_blocks.len()
                    && new_blocks[bid as int].is_some()
                    && new_blocks[bid as int].unwrap().valid.nonempty_spec()
                    && new_blocks[bid as int].unwrap().has_storage_spec()
            } by {
                let bid = dev[d].0;
                assert((bid as int) < old_blocks.len() && old_blocks[bid as int].is_some());
            };
            assert forall|d1: int, d2: int|
                #![trigger dev[d1], dev[d2]]
                0 <= d1 < d2 < dev.len() implies {
                    let b1 = dev[d1].0;
                    let b2 = dev[d2].0;
                    new_blocks[b1 as int].unwrap().region_spec()
                        != new_blocks[b2 as int].unwrap().region_spec()
                }
            by {
                let b1 = dev[d1].0;
                let b2 = dev[d2].0;
                assert((b1 as int) < old_blocks.len() && old_blocks[b1 as int].is_some());
                assert((b2 as int) < old_blocks.len() && old_blocks[b2 as int].is_some());
                assert(old_blocks[b1 as int].unwrap().region_spec()
                    != old_blocks[b2 as int].unwrap().region_spec());
            };
        };
    };
    assert(deferred_commits_wf(groups, owners_vals, owners_map, new_blocks)) by {
        assert forall|gi: int, di: int|
            0 <= gi < groups.len() && 0 <= di < (#[trigger] groups[gi]).deferred@.len()
        implies deferred_item_wf(owners_vals, owners_map, new_blocks, (#[trigger] groups[gi].deferred@[di]).1)
        by {
            assert(deferred_item_wf(owners_vals, owners_map, old_blocks, groups[gi].deferred@[di].1));
        };
    };
    assert(owners_priv_valid_wf(owners_vals, new_blocks)) by {
        assert forall|oi: int, cls: int, j: int|
            0 <= oi < owners_vals.len()
                && 0 <= cls < (#[trigger] owners_vals[oi]).tables@.len()
                && 0 <= j < (#[trigger] owners_vals[oi].tables@[cls])@.len()
        implies match (#[trigger] owners_vals[oi].tables@[cls]@[j]).1 {
            Held::Private(bid) => (bid as int) < new_blocks.len()
                && new_blocks[bid as int].is_some()
                && new_blocks[bid as int].unwrap().valid.nonempty_spec(),
            Held::Shared(_) => true,
        } by {
            match owners_vals[oi].tables@[cls]@[j].1 {
                Held::Private(bid) => {
                    assert((bid as int) < old_blocks.len() && old_blocks[bid as int].is_some());
                }
                Held::Shared(_) => {}
            }
        };
    };
    assert(copies_valid_mem_wf(copies, new_blocks)) by {
        assert forall|ti: int, ci: int|
            0 <= ti < copies.len() && 0 <= ci < (#[trigger] copies[ti])@.len()
        implies {
            let cp = (#[trigger] copies[ti]@[ci]);
            match cp.to {
                Target::Owner { key, .. } => {
                    &&& cp.memory.0 != 0
                    &&& (key.is_some() && !cp.fill ==> (cp.write as int) < new_blocks.len()
                        && new_blocks[cp.write as int].is_some()
                        && new_blocks[cp.write as int].unwrap().has_storage_spec())
                }
                Target::Import { .. } => {
                    &&& (cp.write as int) < new_blocks.len()
                    &&& new_blocks[cp.write as int].is_some()
                    &&& new_blocks[cp.write as int].unwrap().valid.nonempty_spec()
                    &&& new_blocks[cp.write as int].unwrap().has_storage_spec()
                }
                _ => true,
            }
        } by {
            let cp = copies[ti]@[ci];
            match cp.to {
                Target::Owner { key, .. } => {
                    if key.is_some() && !cp.fill {
                        assert((cp.write as int) < old_blocks.len() && old_blocks[cp.write as int].is_some());
                    }
                }
                Target::Import { .. } => {
                    assert((cp.write as int) < old_blocks.len() && old_blocks[cp.write as int].is_some());
                }
                _ => {}
            }
        };
    };
}

/// Preserves block-dependent role invariants when at most one live block (`target_bid`) updates
/// its `region_spec` (for example, rehoming a published block's `paged.arena` from `kv_rw` to
/// `kv_ro` once all of its pages have moved) and no sibling copy in the same cache entry shares
/// the new region.
pub(crate) proof fn lemma_blocks_rehome_preserves_roles_inv(
    old_blocks: Seq<Option<Block>>,
    new_blocks: Seq<Option<Block>>,
    cache: Seq<Entry>,
    owners_vals: Seq<Owner>,
    owners_map: Map<(ClientId, OwnerId), Owner>,
    groups: Seq<Group>,
    copies: Seq<Vec<Copy>>,
    target_bid: BlockId,
)
    requires
        cache_entries_wf(cache, old_blocks),
        deferred_commits_wf(groups, owners_vals, owners_map, old_blocks),
        owners_priv_valid_wf(owners_vals, old_blocks),
        copies_valid_mem_wf(copies, old_blocks),
        new_blocks.len() == old_blocks.len(),
        forall|bid: int| 0 <= bid < old_blocks.len() && old_blocks[bid].is_some() ==> {
            &&& new_blocks[bid].is_some()
            &&& (old_blocks[bid].unwrap().valid.nonempty_spec()
                ==> new_blocks[bid].unwrap().valid.nonempty_spec())
            &&& (old_blocks[bid].unwrap().has_storage_spec()
                ==> new_blocks[bid].unwrap().has_storage_spec())
            &&& (bid != target_bid as int ==> new_blocks[bid] == old_blocks[bid])
        },
        forall|ci: int, d1: int, d2: int|
            #![trigger cache[ci].device@[d1], cache[ci].device@[d2]]
            0 <= ci < cache.len()
                && 0 <= d1 < cache[ci].device@.len()
                && 0 <= d2 < cache[ci].device@.len()
                && d1 != d2
                && cache[ci].device@[d1].0 == target_bid
            ==> {
                let other = cache[ci].device@[d2].0;
                (other as int) < new_blocks.len()
                    && new_blocks[other as int].is_some()
                    && (target_bid as int) < new_blocks.len()
                    && new_blocks[target_bid as int].is_some()
                    && new_blocks[other as int].unwrap().region_spec()
                        != new_blocks[target_bid as int].unwrap().region_spec()
            },
    ensures
        cache_entries_wf(cache, new_blocks),
        deferred_commits_wf(groups, owners_vals, owners_map, new_blocks),
        owners_priv_valid_wf(owners_vals, new_blocks),
        copies_valid_mem_wf(copies, new_blocks),
{
    assert(cache_entries_wf(cache, new_blocks)) by {
        assert forall|ci: int| 0 <= ci < cache.len() implies {
            let dev = (#[trigger] cache[ci]).device@;
            &&& forall|d: int| 0 <= d < dev.len() ==> {
                let bid = (#[trigger] dev[d]).0;
                (bid as int) < new_blocks.len()
                    && new_blocks[bid as int].is_some()
                    && new_blocks[bid as int].unwrap().valid.nonempty_spec()
                    && new_blocks[bid as int].unwrap().has_storage_spec()
            }
            &&& forall|d1: int, d2: int|
                #![trigger dev[d1], dev[d2]]
                0 <= d1 < d2 < dev.len() ==> {
                    let b1 = dev[d1].0;
                    let b2 = dev[d2].0;
                    new_blocks[b1 as int].unwrap().region_spec()
                        != new_blocks[b2 as int].unwrap().region_spec()
                }
        } by {
            let dev = cache[ci].device@;
            assert forall|d: int| 0 <= d < dev.len() implies {
                let bid = (#[trigger] dev[d]).0;
                (bid as int) < new_blocks.len()
                    && new_blocks[bid as int].is_some()
                    && new_blocks[bid as int].unwrap().valid.nonempty_spec()
                    && new_blocks[bid as int].unwrap().has_storage_spec()
            } by {
                let bid = dev[d].0;
                assert((bid as int) < old_blocks.len() && old_blocks[bid as int].is_some());
            };
            assert forall|d1: int, d2: int|
                #![trigger dev[d1], dev[d2]]
                0 <= d1 < d2 < dev.len() implies {
                    let b1 = dev[d1].0;
                    let b2 = dev[d2].0;
                    new_blocks[b1 as int].unwrap().region_spec()
                        != new_blocks[b2 as int].unwrap().region_spec()
                }
            by {
                let b1 = dev[d1].0;
                let b2 = dev[d2].0;
                assert((b1 as int) < old_blocks.len() && old_blocks[b1 as int].is_some());
                assert((b2 as int) < old_blocks.len() && old_blocks[b2 as int].is_some());
                if b1 == target_bid {
                    assert(new_blocks[b2 as int].unwrap().region_spec()
                        != new_blocks[b1 as int].unwrap().region_spec());
                } else if b2 == target_bid {
                    assert(new_blocks[b1 as int].unwrap().region_spec()
                        != new_blocks[b2 as int].unwrap().region_spec());
                } else {
                    assert(old_blocks[b1 as int].unwrap().region_spec()
                        != old_blocks[b2 as int].unwrap().region_spec());
                }
            };
        };
    };
    assert(deferred_commits_wf(groups, owners_vals, owners_map, new_blocks)) by {
        assert forall|gi: int, di: int|
            0 <= gi < groups.len() && 0 <= di < (#[trigger] groups[gi]).deferred@.len()
        implies deferred_item_wf(owners_vals, owners_map, new_blocks, (#[trigger] groups[gi].deferred@[di]).1)
        by {
            assert(deferred_item_wf(owners_vals, owners_map, old_blocks, groups[gi].deferred@[di].1));
        };
    };
    assert(owners_priv_valid_wf(owners_vals, new_blocks)) by {
        assert forall|oi: int, cls: int, j: int|
            0 <= oi < owners_vals.len()
                && 0 <= cls < (#[trigger] owners_vals[oi]).tables@.len()
                && 0 <= j < (#[trigger] owners_vals[oi].tables@[cls])@.len()
        implies match (#[trigger] owners_vals[oi].tables@[cls]@[j]).1 {
            Held::Private(bid) => (bid as int) < new_blocks.len()
                && new_blocks[bid as int].is_some()
                && new_blocks[bid as int].unwrap().valid.nonempty_spec(),
            Held::Shared(_) => true,
        } by {
            match owners_vals[oi].tables@[cls]@[j].1 {
                Held::Private(bid) => {
                    assert((bid as int) < old_blocks.len() && old_blocks[bid as int].is_some());
                }
                Held::Shared(_) => {}
            }
        };
    };
    assert(copies_valid_mem_wf(copies, new_blocks)) by {
        assert forall|ti: int, ci: int|
            0 <= ti < copies.len() && 0 <= ci < (#[trigger] copies[ti])@.len()
        implies {
            let cp = (#[trigger] copies[ti]@[ci]);
            match cp.to {
                Target::Owner { key, .. } => {
                    &&& cp.memory.0 != 0
                    &&& (key.is_some() && !cp.fill ==> (cp.write as int) < new_blocks.len()
                        && new_blocks[cp.write as int].is_some()
                        && new_blocks[cp.write as int].unwrap().has_storage_spec())
                }
                Target::Import { .. } => {
                    &&& (cp.write as int) < new_blocks.len()
                    &&& new_blocks[cp.write as int].is_some()
                    &&& new_blocks[cp.write as int].unwrap().valid.nonempty_spec()
                    &&& new_blocks[cp.write as int].unwrap().has_storage_spec()
                }
                _ => true,
            }
        } by {
            let cp = copies[ti]@[ci];
            match cp.to {
                Target::Owner { key, .. } => {
                    if key.is_some() && !cp.fill {
                        assert((cp.write as int) < old_blocks.len() && old_blocks[cp.write as int].is_some());
                    }
                }
                Target::Import { .. } => {
                    assert((cp.write as int) < old_blocks.len() && old_blocks[cp.write as int].is_some());
                }
                _ => {}
            }
        };
    };
}

/// Clearing a block slot `id` whose 8-table `principal_refs` is 0 preserves all block-dependent
/// role invariants.
pub(crate) proof fn lemma_reclaim_last_preserves_roles_inv(
    old_blocks: Seq<Option<Block>>,
    new_blocks: Seq<Option<Block>>,
    cache: Seq<Entry>,
    owners_vals: Seq<Owner>,
    owners_map: Map<(ClientId, OwnerId), Owner>,
    groups: Seq<Group>,
    holds: Seq<Vec<BlockId>>,
    borrows: Seq<Vec<BlockId>>,
    placing: Seq<Placing>,
    copies: Seq<Vec<Copy>>,
    imported_keys: Seq<ImportSourceKey>,
    imported_vals: Seq<BlockId>,
    sessions: Map<ClientId, u64>,
    id: BlockId,
)
    requires
        cache_entries_wf(cache, old_blocks),
        deferred_commits_wf(groups, owners_vals, owners_map, old_blocks),
        owners_priv_valid_wf(owners_vals, old_blocks),
        copies_valid_mem_wf(copies, old_blocks),
        imported_sources_wf(imported_keys, imported_vals, old_blocks, owners_map, sessions),
        principal_refs_fields(
            cache, owners_vals, groups, holds, borrows, placing, copies, imported_vals, id,
        ) == 0,
        new_blocks.len() == old_blocks.len(),
        forall|bid: int| 0 <= bid < old_blocks.len() && bid != id as int ==>
            new_blocks[bid] == old_blocks[bid],
    ensures
        cache_entries_wf(cache, new_blocks),
        deferred_commits_wf(groups, owners_vals, owners_map, new_blocks),
        owners_priv_valid_wf(owners_vals, new_blocks),
        copies_valid_mem_wf(copies, new_blocks),
        imported_sources_wf(imported_keys, imported_vals, new_blocks, owners_map, sessions),
{
    assert(cache_entries_wf(cache, new_blocks)) by {
        assert forall|ci: int| 0 <= ci < cache.len() implies {
            let dev = (#[trigger] cache[ci]).device@;
            &&& forall|d: int| 0 <= d < dev.len() ==> {
                let bid = (#[trigger] dev[d]).0;
                (bid as int) < new_blocks.len()
                    && new_blocks[bid as int].is_some()
                    && new_blocks[bid as int].unwrap().valid.nonempty_spec()
                    && new_blocks[bid as int].unwrap().has_storage_spec()
            }
            &&& forall|d1: int, d2: int|
                #![trigger dev[d1], dev[d2]]
                0 <= d1 < d2 < dev.len() ==> {
                    let b1 = dev[d1].0;
                    let b2 = dev[d2].0;
                    new_blocks[b1 as int].unwrap().region_spec()
                        != new_blocks[b2 as int].unwrap().region_spec()
                }
        } by {
            let dev = cache[ci].device@;
            assert forall|d: int| 0 <= d < dev.len() implies dev[d].0 != id by {
                if dev[d].0 == id {
                    lemma_seq_sum_at(dev, d, f_device_refs(id));
                    lemma_seq_sum_at(cache, ci, f_entry_refs(id));
                }
            };
        };
    };
    assert(deferred_commits_wf(groups, owners_vals, owners_map, new_blocks)) by {
        assert forall|gi: int, di: int|
            0 <= gi < groups.len() && 0 <= di < (#[trigger] groups[gi]).deferred@.len()
        implies deferred_item_wf(owners_vals, owners_map, new_blocks, (#[trigger] groups[gi].deferred@[di]).1)
        by {
            let d = groups[gi].deferred@[di].1;
            assert(deferred_item_wf(owners_vals, owners_map, old_blocks, d));
            match d {
                Deferred::Commit { block, .. } | Deferred::Seal { block, .. } => {
                    if block == id {
                        lemma_seq_sum_at(groups[gi].deferred@, di, f_deferred_pair_refs(id));
                        lemma_seq_sum_at(groups, gi, f_group_refs(id));
                    }
                }
                _ => {}
            }
        };
    };
    assert(owners_priv_valid_wf(owners_vals, new_blocks)) by {
        assert forall|oi: int, cls: int, j: int|
            0 <= oi < owners_vals.len()
                && 0 <= cls < (#[trigger] owners_vals[oi]).tables@.len()
                && 0 <= j < (#[trigger] owners_vals[oi].tables@[cls])@.len()
        implies match (#[trigger] owners_vals[oi].tables@[cls]@[j]).1 {
            Held::Private(bid) => (bid as int) < new_blocks.len()
                && new_blocks[bid as int].is_some()
                && new_blocks[bid as int].unwrap().valid.nonempty_spec(),
            Held::Shared(_) => true,
        } by {
            match owners_vals[oi].tables@[cls]@[j].1 {
                Held::Private(bid) => {
                    if bid == id {
                        lemma_seq_sum_at(owners_vals[oi].tables@[cls]@, j, f_held_refs(id));
                        lemma_seq_sum_at(owners_vals[oi].tables@, cls, f_owner_table_refs(id));
                        lemma_seq_sum_at(owners_vals, oi, f_owner_refs(id));
                    }
                }
                Held::Shared(_) => {}
            }
        };
    };
    assert(copies_valid_mem_wf(copies, new_blocks)) by {
        assert forall|ti: int, ci: int|
            0 <= ti < copies.len() && 0 <= ci < (#[trigger] copies[ti])@.len()
        implies {
            let cp = (#[trigger] copies[ti]@[ci]);
            match cp.to {
                Target::Owner { key, .. } => {
                    &&& cp.memory.0 != 0
                    &&& (key.is_some() && !cp.fill ==> (cp.write as int) < new_blocks.len()
                        && new_blocks[cp.write as int].is_some()
                        && new_blocks[cp.write as int].unwrap().has_storage_spec())
                }
                Target::Import { .. } => {
                    &&& (cp.write as int) < new_blocks.len()
                    &&& new_blocks[cp.write as int].is_some()
                    &&& new_blocks[cp.write as int].unwrap().valid.nonempty_spec()
                    &&& new_blocks[cp.write as int].unwrap().has_storage_spec()
                }
                _ => true,
            }
        } by {
            let cp = copies[ti]@[ci];
            if cp.write == id {
                lemma_seq_sum_at(copies[ti]@, ci, f_copy_refs(id));
                lemma_seq_sum_at(copies, ti, f_copy_list_refs(id));
            }
        };
    };
    assert(imported_sources_wf(imported_keys, imported_vals, new_blocks, owners_map, sessions)) by {
        reveal(imported_sources_wf);
        assert forall|i: int| 0 <= i < imported_keys.len() implies
            imported_entry_wf(#[trigger] imported_keys[i], imported_vals[i], new_blocks, owners_map, sessions)
        by {
            let key = imported_keys[i];
            let bid = imported_vals[i];
            assert(imported_entry_wf(key, bid, old_blocks, owners_map, sessions));
            if bid == id {
                lemma_seq_sum_at(imported_vals, i, f_bid_count(id));
            }
            assert(bid != id);
        };
    };
}

/// Reference-count half of removing one single-reference cache copy of `id` (the device copy at
/// `dev_at`, or the host copy when `dev_at` is `None`), possibly dropping the emptied entry by
/// swap-removal: the cache's reference moves into `post_gh`, so every block's
/// [`block_refs_ok_fields`] balance still holds.
pub(crate) proof fn lemma_cache_remove_single_ref_refs(
    blocks: Seq<Option<Block>>,
    pre_cache: Seq<Entry>,
    mid_cache: Seq<Entry>,
    post_cache: Seq<Entry>,
    cidx: int,
    pre_entry: Entry,
    new_entry: Entry,
    dev_at: Option<int>,
    empty: bool,
    owners: Seq<Owner>,
    groups: Seq<Group>,
    holds: Seq<Vec<BlockId>>,
    borrows: Seq<Vec<BlockId>>,
    placing: Seq<Placing>,
    copies: Seq<Vec<Copy>>,
    imported: Seq<BlockId>,
    pre_gh: spec_fn(BlockId) -> nat,
    post_gh: spec_fn(BlockId) -> nat,
    id: BlockId,
)
    requires
        forall|b: BlockId| #[trigger] block_refs_ok_fields(
            blocks, pre_gh, pre_cache, owners, groups, holds, borrows, placing, copies, imported, b),
        0 <= cidx < pre_cache.len(),
        pre_entry == pre_cache[cidx],
        match dev_at {
            Some(at) => 0 <= at < pre_entry.device@.len()
                && pre_entry.device@[at].0 == id
                && new_entry.device@ =~= pre_entry.device@.remove(at)
                && new_entry.host == pre_entry.host,
            None => (exists|m: Option<u64>, t: Encoding| pre_entry.host == Some((id, m, t)))
                && new_entry.device@ =~= pre_entry.device@
                && new_entry.host.is_none(),
        },
        mid_cache =~= pre_cache.update(cidx, new_entry),
        empty ==> (
            new_entry.device@.len() == 0
                && new_entry.host.is_none()
                && post_cache =~= if cidx == mid_cache.len() - 1 {
                    mid_cache.drop_last()
                } else {
                    mid_cache.update(cidx, mid_cache.last()).drop_last()
                }
        ),
        !empty ==> post_cache =~= mid_cache,
        post_gh == held_inc(pre_gh, id, 1),
    ensures
        forall|b: BlockId| #[trigger] block_refs_ok_fields(
            blocks, post_gh, post_cache, owners, groups, holds, borrows, placing, copies, imported, b),
{
    assert forall|b: BlockId| #[trigger] block_refs_ok_fields(
        blocks, post_gh, post_cache, owners, groups, holds, borrows, placing, copies, imported, b)
    by {
        assert(block_refs_ok_fields(blocks, pre_gh, pre_cache, owners, groups, holds, borrows, placing, copies, imported, b));
        match dev_at {
            Some(at) => {
                lemma_seq_sum_remove(pre_entry.device@, at, f_device_refs(b));
            }
            None => {}
        }
        assert(entry_refs(pre_entry, b) == entry_refs(new_entry, b) + (if b == id { 1nat } else { 0nat }));
        lemma_seq_sum_update(pre_cache, cidx, new_entry, f_entry_refs(b));
        if empty {
            assert(entry_refs(new_entry, b) == 0);
            lemma_seq_sum_swap_remove(mid_cache, cidx, f_entry_refs(b));
        }
    };
}

/// Removing a single cache entry for a block with `refs == 1` preserves `roles_ok_fields`,
/// `cache_entries_wf`, and `fill_copies_cache_wf` (shared by `uncache_closed` and `cache_evict_at`).
pub(crate) proof fn lemma_cache_remove_single_ref_preserves_roles_inv(
    blocks: Seq<Option<Block>>,
    pre_cache: Seq<Entry>,
    mid_cache: Seq<Entry>,
    post_cache: Seq<Entry>,
    cidx: int,
    pre_entry: Entry,
    new_entry: Entry,
    dev_at: Option<int>,
    empty: bool,
    owners: Seq<Owner>,
    groups: Seq<Group>,
    holds: Seq<Vec<BlockId>>,
    borrows: Seq<Vec<BlockId>>,
    placing: Seq<Placing>,
    copies: Seq<Vec<Copy>>,
    imported: Seq<BlockId>,
    pre_gh: spec_fn(BlockId) -> nat,
    post_gh: spec_fn(BlockId) -> nat,
    ghost_priv: spec_fn(BlockId) -> nat,
    ghost_commit: spec_fn(BlockId) -> nat,
    id: BlockId,
)
    requires
        block_refs_ok_fields(blocks, pre_gh, pre_cache, owners, groups, holds, borrows, placing, copies, imported, id),
        (id as int) < blocks.len(),
        blocks[id as int].is_some(),
        blocks[id as int].unwrap().refs == 1,
        roles_ok_fields(pre_cache, owners, groups, holds, copies, imported, pre_gh, ghost_priv, ghost_commit),
        cache_entries_wf(pre_cache, blocks),
        fill_copies_cache_wf(copies, pre_cache),
        0 <= cidx < pre_cache.len(),
        pre_entry == pre_cache[cidx],
        match dev_at {
            Some(at) => 0 <= at < pre_entry.device@.len()
                && pre_entry.device@[at].0 == id
                && new_entry.device@ =~= pre_entry.device@.remove(at)
                && new_entry.host == pre_entry.host,
            None => (exists|m: Option<u64>, t: Encoding| pre_entry.host == Some((id, m, t)))
                && new_entry.device@ =~= pre_entry.device@
                && new_entry.host.is_none(),
        },
        mid_cache =~= pre_cache.update(cidx, new_entry),
        empty ==> (
            new_entry.device@.len() == 0
                && new_entry.host.is_none()
                && post_cache =~= if cidx == mid_cache.len() - 1 {
                    mid_cache.drop_last()
                } else {
                    mid_cache.update(cidx, mid_cache.last()).drop_last()
                }
        ),
        !empty ==> post_cache =~= mid_cache,
        held_eq(post_gh, held_inc(pre_gh, id, 1)),
    ensures
        held_at(pre_gh, id) == 0,
        forall|bid: BlockId|
            seq_sum(post_cache, f_entry_device_refs(bid))
                + (if dev_at.is_some() && bid == id { 1nat } else { 0nat })
                == seq_sum(pre_cache, f_entry_device_refs(bid))
            && seq_sum(post_cache, f_entry_host_refs(bid))
                + (if dev_at.is_none() && bid == id { 1nat } else { 0nat })
                == seq_sum(pre_cache, f_entry_host_refs(bid)),
        roles_ok_fields(post_cache, owners, groups, holds, copies, imported, post_gh, ghost_priv, ghost_commit),
        cache_entries_wf(post_cache, blocks),
        fill_copies_cache_wf(copies, post_cache),
{
    match dev_at {
        Some(at) => {
            lemma_seq_sum_at(pre_entry.device@, at, f_device_refs(id));
        }
        None => {}
    }
    lemma_seq_sum_at(pre_cache, cidx, f_entry_refs(id));
    lemma_subcounts_from_principal_refs(pre_cache, owners, groups, copies, id);
    assert(seq_sum(owners, f_owner_refs(id)) == 0);
    assert(seq_sum(holds, f_vec_bid_refs(id)) == 0);
    assert(seq_sum(copies, f_copy_list_refs(id)) == 0);
    assert(seq_sum(pre_cache, f_entry_refs(id)) == 1);

    assert forall|bid: BlockId|
        seq_sum(post_cache, f_entry_device_refs(bid))
            + (if dev_at.is_some() && bid == id { 1nat } else { 0nat })
            == seq_sum(pre_cache, f_entry_device_refs(bid))
        && seq_sum(post_cache, f_entry_host_refs(bid))
            + (if dev_at.is_none() && bid == id { 1nat } else { 0nat })
            == seq_sum(pre_cache, f_entry_host_refs(bid))
    by {
        match dev_at {
            Some(at) => {
                lemma_seq_sum_remove(pre_entry.device@, at, f_device_refs(bid));
            }
            None => {}
        }
        lemma_seq_sum_update(pre_cache, cidx, new_entry, f_entry_device_refs(bid));
        lemma_seq_sum_update(pre_cache, cidx, new_entry, f_entry_host_refs(bid));
        if empty {
            lemma_seq_sum_swap_remove(mid_cache, cidx, f_entry_device_refs(bid));
            lemma_seq_sum_swap_remove(mid_cache, cidx, f_entry_host_refs(bid));
        }
    };

    assert(roles_ok_fields(post_cache, owners, groups, holds, copies, imported, post_gh, ghost_priv, ghost_commit)) by {
        assert forall|bid: BlockId| #[trigger] block_roles_ok_fields(
            post_cache, owners, groups, holds, copies, imported, post_gh, ghost_priv, ghost_commit, bid,
        ) by {
            assert(block_roles_ok_fields(
                pre_cache, owners, groups, holds, copies, imported, pre_gh, ghost_priv, ghost_commit, bid,
            ));
        };
    };

    assert(cache_entries_wf(post_cache, blocks)) by {
        assert forall|ci: int| 0 <= ci < post_cache.len() implies {
            let dev = (#[trigger] post_cache[ci]).device@;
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
            let e = post_cache[ci];
            if !empty && ci == cidx {
                assert(e == new_entry);
                match dev_at {
                    Some(at) => {
                        let old_dev = pre_entry.device@;
                        assert(pre_cache[cidx] == pre_entry);
                        assert forall|d: int| 0 <= d < e.device@.len() implies {
                            let bid = (#[trigger] e.device@[d]).0;
                            (bid as int) < blocks.len()
                                && blocks[bid as int].is_some()
                                && blocks[bid as int].unwrap().valid.nonempty_spec()
                                && blocks[bid as int].unwrap().has_storage_spec()
                        } by {
                            let od = if d < at { d } else { d + 1 };
                            assert(e.device@[d] == old_dev[od]);
                        };
                        assert forall|d1: int, d2: int|
                            #![trigger e.device@[d1], e.device@[d2]]
                            0 <= d1 < d2 < e.device@.len() implies {
                                let b1 = e.device@[d1].0;
                                let b2 = e.device@[d2].0;
                                blocks[b1 as int].unwrap().region_spec()
                                    != blocks[b2 as int].unwrap().region_spec()
                            }
                        by {
                            let od1 = if d1 < at { d1 } else { d1 + 1 };
                            let od2 = if d2 < at { d2 } else { d2 + 1 };
                            assert(0 <= od1 < od2 < old_dev.len());
                            assert(e.device@[d1] == old_dev[od1]);
                            assert(e.device@[d2] == old_dev[od2]);
                        };
                    }
                    None => {
                        assert(pre_cache[cidx] == pre_entry);
                        assert(e.device@ =~= pre_entry.device@);
                    }
                }
            } else if empty && ci == cidx {
                assert(e == pre_cache[pre_cache.len() - 1]);
            } else {
                assert(e == pre_cache[ci]);
            }
        };
    };

    assert(fill_copies_cache_wf(copies, post_cache)) by {
        assert forall|ti: int, ci: int|
            0 <= ti < copies.len() && 0 <= ci < (#[trigger] copies[ti])@.len()
        implies {
            let cp = (#[trigger] copies[ti]@[ci]);
            cp.fill ==> match cp.to {
                Target::Owner { key: Some(_), .. } =>
                    seq_sum(post_cache, f_entry_device_refs(cp.write)) == 1,
                Target::Entry { remote: false, .. } =>
                    seq_sum(post_cache, f_entry_host_refs(cp.write)) == 1
                        && forall|k: int| 0 <= k < copies[ti]@.len()
                            ==> (#[trigger] copies[ti]@[k]).deadline.is_none(),
                Target::Memory { .. } => true,
                _ => false,
            }
        } by {
            let cp = copies[ti]@[ci];
            if cp.write == id {
                lemma_seq_sum_at(copies[ti]@, ci, f_copy_refs(id));
                lemma_seq_sum_at(copies, ti, f_copy_list_refs(id));
            }
        };
    };
}

/// Peels off element `i` from the suffix `s.subrange(i, s.len())` in `bid_seq_count`.
pub(crate) proof fn lemma_bid_seq_count_suffix_step(s: Seq<BlockId>, i: int)
    requires
        0 <= i < s.len(),
    ensures
        bid_seq_count(s.subrange(i, s.len() as int), s[i]) >= 1,
        forall|bid: BlockId|
            bid_seq_count(s.subrange(i, s.len() as int), bid)
                == bid_seq_count(s.subrange(i + 1, s.len() as int), bid)
                    + (if s[i] == bid { 1nat } else { 0nat }),
{
    let suf = s.subrange(i, s.len() as int);
    assert(suf.len() > 0 && suf[0] == s[i]);
    assert(suf.remove(0) =~= s.subrange(i + 1, s.len() as int));
    lemma_seq_sum_at(suf, 0, f_bid_count(s[i]));
    assert forall|bid: BlockId|
        bid_seq_count(suf, bid)
            == bid_seq_count(s.subrange(i + 1, s.len() as int), bid)
                + (if s[i] == bid { 1nat } else { 0nat })
    by {
        lemma_seq_sum_remove(suf, 0, f_bid_count(bid));
    };
}

/// Peels off element `i` from a `Placing.blocks` suffix `s.subrange(i, s.len())`.
pub(crate) proof fn lemma_placing_blocks_suffix_step(
    s: Seq<(BlockId, u8, u32, u32)>,
    i: int,
)
    requires
        0 <= i < s.len(),
    ensures
        seq_sum(s.subrange(i, s.len() as int), f_placing_block_refs(s[i].0)) >= 1,
        forall|bid: BlockId|
            seq_sum(s.subrange(i, s.len() as int), f_placing_block_refs(bid))
                == seq_sum(s.subrange(i + 1, s.len() as int), f_placing_block_refs(bid))
                    + (if s[i].0 == bid { 1nat } else { 0nat }),
{
    let suf = s.subrange(i, s.len() as int);
    assert(suf.len() > 0 && suf[0] == s[i]);
    assert(suf.remove(0) =~= s.subrange(i + 1, s.len() as int));
    lemma_seq_sum_at(suf, 0, f_placing_block_refs(s[i].0));
    assert forall|bid: BlockId|
        seq_sum(suf, f_placing_block_refs(bid))
            == seq_sum(s.subrange(i + 1, s.len() as int), f_placing_block_refs(bid))
                + (if s[i].0 == bid { 1nat } else { 0nat })
    by {
        lemma_seq_sum_remove(suf, 0, f_placing_block_refs(bid));
    };
}

/// Reversing a `Seq<Copy>` preserves `copy_list_refs` for every `bid`.
pub(crate) proof fn lemma_copy_list_refs_reverse(s: Seq<Copy>, r: Seq<Copy>)
    requires
        s.len() == r.len(),
        forall|i: int| 0 <= i < s.len() ==> r[i] == s[s.len() - 1 - i],
    ensures
        forall|bid: BlockId| copy_list_refs(r, bid) == copy_list_refs(s, bid),
{
    assert forall|bid: BlockId| copy_list_refs(r, bid) == copy_list_refs(s, bid) by {
        lemma_seq_sum_reverse(s, r, f_copy_refs(bid));
    };
}

/// Reversing a `Seq<(u64, Deferred)>` preserves `seq_sum(_, f_deferred_pair_refs(bid))`.
pub(crate) proof fn lemma_deferred_refs_reverse(
    s: Seq<(u64, Deferred)>,
    r: Seq<(u64, Deferred)>,
)
    requires
        s.len() == r.len(),
        forall|i: int| 0 <= i < s.len() ==> r[i] == s[s.len() - 1 - i],
    ensures
        forall|bid: BlockId|
            seq_sum(r, f_deferred_pair_refs(bid)) == seq_sum(s, f_deferred_pair_refs(bid)),
{
    assert forall|bid: BlockId|
        seq_sum(r, f_deferred_pair_refs(bid)) == seq_sum(s, f_deferred_pair_refs(bid))
    by {
        lemma_seq_sum_reverse(s, r, f_deferred_pair_refs(bid));
    };
}

/// Non-increasing region units across a transition that does not grow any region.
pub(crate) open spec fn regions_units_le(pre: Seq<Region>, post: Seq<Region>) -> bool {
    &&& post.len() == pre.len()
    &&& forall|r: int| 0 <= r < pre.len() ==> post[r].units_spec() <= pre[r].units_spec()
}


} // verus!
