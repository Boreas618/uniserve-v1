//! Owner lifecycle (`Attach`/`Detach`/`Orphan`/`Retire`), per-class block tables, pinning, and release.

use vstd::prelude::*;

#[cfg(verus_keep_ghost)]
use crate::collections::{
    lemma_seq_sum_at, lemma_seq_sum_concat, lemma_seq_sum_ext, lemma_seq_sum_insert,
    lemma_seq_sum_push, lemma_seq_sum_remove, lemma_seq_sum_swap_remove, lemma_seq_sum_update,
    lemma_seq_sum_zero, seq_sum,
};
use crate::key::Key;
#[cfg(verus_keep_ghost)]
use crate::storage::RequestId;
use crate::storage::{Cause, Completion, GroupId, OwnerId, Page, Stamps};

use super::BufferPool;
#[cfg(verus_keep_ghost)]
use super::invariants::*;
#[cfg(verus_keep_ghost)]
use super::pages::Placing;
#[cfg(verus_keep_ghost)]
use super::proofs::*;
use super::types::*;
use super::util::sat_add_u32;

verus! {

/// The class and position of `owner`'s tables that a copy with the target `to` writes for: a copy
/// into an entry of the owner's table, and an import's copy into a private block of the owner.
/// `None` for a copy that writes for no table position of `owner`.
fn written_position(to: Target, owner: OwnerId) -> Option<(u8, u32)> {
    match to {
        Target::Owner {
            owner: target,
            class,
            at,
            ..
        }
        | Target::Import {
            owner: target,
            class,
            at,
        } => {
            if target.0 == owner.0 {
                Some((class, at))
            } else {
                None
            }
        }
        _ => None,
    }
}

impl BufferPool {
    /// Disowns an owner's slot and all private table entries, returning all its block ids
    /// (slot first) for retirement or reclamation.
    pub(crate) fn disown_owner(&mut self, found: Owner) -> (blocks: Vec<BlockId>)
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
            final(self).topology.sessions == old(self).topology.sessions,
            final(self).workload.groups == old(self).workload.groups,
            final(self).workload.owners == old(self).workload.owners,
            final(self).workload.copies == old(self).workload.copies,
            final(self).handoffs.borrows == old(self).handoffs.borrows,
            final(self).paging.placing == old(self).paging.placing,
            blocks_runs_monotone_free(old(self).store.blocks@, final(self).store.blocks@),
            forall|bid: BlockId| bid_seq_count(blocks@, bid) == owner_refs(found, bid),
    {
        self.disown_block(found.slot);
        let mut blocks: Vec<BlockId> = Vec::new();
        blocks.push(found.slot);
        proof {
            assert forall|bid: BlockId|
                bid_seq_count(blocks@, bid)
                    == (if found.slot == bid { 1nat } else { 0nat })
                        + seq_sum(found.tables@.subrange(0, 0), f_owner_table_refs(bid))
            by {
                lemma_seq_sum_push(Seq::empty(), found.slot, f_bid_count(bid));
            };
        }
        let mut ti: usize = 0;
        while ti < found.tables.len()
            invariant
                self.inv(),
                self._ghost_held@ == old(self)._ghost_held@,
                self._ghost_priv@ == old(self)._ghost_priv@,
                self._ghost_commit@ == old(self)._ghost_commit@,
                keeps_outputs(*old(self), *self),
                self.workload.now == old(self).workload.now,
                self.topology.regions@.len() == old(self).topology.regions@.len(),
                self.topology.sessions == old(self).topology.sessions,
                self.workload.groups == old(self).workload.groups,
                self.workload.owners == old(self).workload.owners,
                self.workload.copies == old(self).workload.copies,
                self.handoffs.borrows == old(self).handoffs.borrows,
                self.paging.placing == old(self).paging.placing,
                blocks_runs_monotone_free(old(self).store.blocks@, self.store.blocks@),
                0 <= ti <= found.tables@.len(),
                forall|bid: BlockId|
                    bid_seq_count(blocks@, bid)
                        == (if found.slot == bid { 1nat } else { 0nat })
                            + seq_sum(found.tables@.subrange(0, ti as int), f_owner_table_refs(bid)),
            decreases found.tables@.len() - ti,
        {
            let ghost pre_blocks = blocks@;
            let table = &found.tables[ti];
            let mut tj: usize = 0;
            while tj < table.len()
                invariant
                    self.inv(),
                    self._ghost_held@ == old(self)._ghost_held@,
                    self._ghost_priv@ == old(self)._ghost_priv@,
                    self._ghost_commit@ == old(self)._ghost_commit@,
                    keeps_outputs(*old(self), *self),
                    self.workload.now == old(self).workload.now,
                    self.topology.regions@.len() == old(self).topology.regions@.len(),
                    self.topology.sessions == old(self).topology.sessions,
                    self.workload.groups == old(self).workload.groups,
                    self.workload.owners == old(self).workload.owners,
                    self.workload.copies == old(self).workload.copies,
                    self.handoffs.borrows == old(self).handoffs.borrows,
                    self.paging.placing == old(self).paging.placing,
                    blocks_runs_monotone_free(old(self).store.blocks@, self.store.blocks@),
                    0 <= ti < found.tables@.len(),
                    table@ == found.tables@[ti as int]@,
                    0 <= tj <= table@.len(),
                    forall|bid: BlockId|
                        bid_seq_count(blocks@, bid)
                            == bid_seq_count(pre_blocks, bid)
                                + owner_table_refs(table@.subrange(0, tj as int), bid),
                decreases table@.len() - tj,
            {
                let held = table[tj].1;
                let bid_val = held.block_id();
                if held.is_private() {
                    self.disown_block(bid_val);
                }
                let ghost before_push = blocks@;
                blocks.push(bid_val);
                proof {
                    assert(table@.subrange(0, tj as int).push(table@[tj as int])
                        =~= table@.subrange(0, tj + 1));
                    assert forall|bid: BlockId|
                        bid_seq_count(blocks@, bid)
                            == bid_seq_count(pre_blocks, bid)
                                + owner_table_refs(table@.subrange(0, tj + 1), bid)
                    by {
                        assert(bid_seq_count(before_push, bid)
                            == bid_seq_count(pre_blocks, bid)
                                + owner_table_refs(table@.subrange(0, tj as int), bid));
                        lemma_seq_sum_push(before_push, bid_val, f_bid_count(bid));
                        lemma_seq_sum_push(
                            table@.subrange(0, tj as int),
                            table@[tj as int],
                            f_held_refs(bid),
                        );
                    };
                }
                tj = tj + 1;
            }
            proof {
                assert(table@.subrange(0, table@.len() as int) =~= table@);
                assert(found.tables@.subrange(0, ti + 1).drop_last() =~= found.tables@.subrange(0, ti as int));
                assert(found.tables@.subrange(0, ti + 1).last() == found.tables@[ti as int]);
            }
            ti = ti + 1;
        }
        proof {
            assert(found.tables@.subrange(0, found.tables@.len() as int) =~= found.tables@);
        }
        blocks
    }

    /// Inserts `(pos, held)` into `self.workload.owners.val_at(oidx).tables[class]`, returning any previous
    /// entry. Transfers 1 reference of `held.block_id()` from `ghost_held` into `self.workload.owners` (and
    /// 1 private token from `ghost_priv` when `held` is `Held::Private`), moving any displaced
    /// `prev.block_id()`'s reference into `ghost_held`.
    #[verifier::spinoff_prover]
    pub(crate) fn owner_table_insert(
        &mut self,
        oidx: usize,
        class: u8,
        pos: u32,
        held: Held,
    ) -> (prev: Option<Held>)
        requires
            old(self).inv(),
            oidx < old(self).workload.owners.keys_spec().len(),
            (class as usize) < old(self).workload.owners.vals_spec()[oidx as int].tables@.len(),
            held_at(old(self)._ghost_held@, held.block_id_spec()) >= 1,
            match held {
                Held::Private(b) => held_at(old(self)._ghost_priv@, b) >= 1
                    && (b as int) < old(self).store.blocks@.len()
                    && old(self).store.blocks@[b as int].is_some()
                    && old(self).store.blocks@[b as int].unwrap().valid.nonempty_spec(),
                Held::Shared(b) => (
                    seq_sum(old(self).store.cache.vals_spec(), f_entry_device_refs(b)) == 1
                        // The owner's session sees the block's device copy (P5).
                        && block_seen_map(
                            old(self).store.cache.map_view(),
                            old(self).topology.sessions.map_view(),
                            b,
                            old(self).workload.owners.keys_spec()[oidx as int].0,
                        )
                ) || (
                    exists|k: ImportSourceKey|
                        old(self).handoffs.imported_sources.dom_spec().contains(k)
                            && (#[trigger] old(self).handoffs.imported_sources.map_view()[k]) == b
                            && k.client == old(self).workload.owners.keys_spec()[oidx as int].0
                ),
            },
            // Host isolation (P9): a block lying in a host region enters a lent owner's table alone.
            ((held.block_id_spec() as int) < old(self).store.blocks@.len()
                && old(self).store.blocks@[held.block_id_spec() as int].is_some()
                && block_on_host(old(self).store.blocks@[held.block_id_spec() as int].unwrap(), old(self).topology.regions@))
                ==> old(self).handoffs.lends.dom_spec().contains(old(self).workload.owners.keys_spec()[oidx as int]),
        ensures
            final(self).inv(),
            final(self).topology.sessions == old(self).topology.sessions,
            forall|b: BlockId| #[trigger] held_at(final(self)._ghost_held@, b)
                + (if held.block_id_spec() == b { 1nat } else { 0nat })
                == held_at(old(self)._ghost_held@, b)
                    + match prev { Some(h) if h.block_id_spec() == b => 1nat, _ => 0nat },
            match held {
                Held::Private(b) => held_eq(final(self)._ghost_priv@, held_dec(old(self)._ghost_priv@, b, 1)),
                Held::Shared(_) => final(self)._ghost_priv@ == old(self)._ghost_priv@,
            },
            match prev {
                Some(h) => held_at(final(self)._ghost_priv@, h.block_id_spec())
                    < held_at(final(self)._ghost_held@, h.block_id_spec())
                    && held_at(final(self)._ghost_commit@, h.block_id_spec())
                        < held_at(final(self)._ghost_held@, h.block_id_spec()),
                None => true,
            },
            final(self)._ghost_commit@ == old(self)._ghost_commit@,
            keeps_pending_commits(*old(self), *final(self)),
            keeps_outputs(*old(self), *final(self)),
            final(self).workload.now == old(self).workload.now,
            final(self).topology.regions@ == old(self).topology.regions@,
            final(self).topology.sessions == old(self).topology.sessions,
            final(self).workload.groups == old(self).workload.groups,
            final(self).store.cache == old(self).store.cache,
            final(self).workload.copies == old(self).workload.copies,
            final(self).handoffs.imported_sources == old(self).handoffs.imported_sources,
            final(self).handoffs.borrows == old(self).handoffs.borrows,
            final(self).paging.placing == old(self).paging.placing,
            final(self).store.blocks@ == old(self).store.blocks@,
            final(self).workload.owners.dom_spec() =~= old(self).workload.owners.dom_spec(),
    {
        // The topology is unchanged here, so its well-formedness carries over as one fact, and the
        // owners' private-validity invariant carries over by `lemma_owners_priv_valid_wf_table`:
        // hidden, their quantifiers stay out of this proof's context.
        hide(super::topology::Topology::wf);
        hide(super::pages::Paging::wf);
        hide(super::outbox::Outbox::wf);
        hide(owners_priv_valid_wf);
        hide(cache_entries_wf);
        hide(copies_fill_disjoint);
        hide(fill_copies_cache_wf);
        hide(copies_valid_mem_wf);
        hide(memories_indices_wf);
        hide(regions_covered);
        let ghost pre_owners = self.workload.owners.vals_spec();
        let ghost pre_owners_map = self.workload.owners.map_view();
        let ghost pre_owner = pre_owners[oidx as int];
        let ghost okey = self.workload.owners.keys_spec()[oidx as int];
        let ghost pre_gh = self._ghost_held@;
        let ghost pre_gp = self._ghost_priv@;
        let mut owner = Owner {
            group: GroupId(0),
            slot: 0,
            tables: Vec::new(),
            moving: false,
        };
        self.workload.owners.swap_val(oidx, &mut owner);
        let prev = if (class as usize) < owner.tables.len() {
            let mut tbl: Vec<(u32, Held)> = Vec::new();
            owner.tables.set_and_swap(class as usize, &mut tbl);
            let p = table_insert(&mut tbl, pos, held);
            owner.tables.set_and_swap(class as usize, &mut tbl);
            p
        } else {
            None
        };
        let ghost new_owner = owner;
        self.workload.owners.swap_val(oidx, &mut owner);
        proof {
            let dec_gh = held_dec(pre_gh, held.block_id_spec(), 1);
            self._ghost_held = Ghost(match prev {
                Some(h) => held_inc(dec_gh, h.block_id_spec(), 1),
                None => dec_gh,
            });
            match held {
                Held::Private(hb) => {
                    self._ghost_priv = Ghost(held_dec(pre_gp, hb, 1));
                }
                Held::Shared(_) => {}
            }
            assert(new_owner.tables@ =~= pre_owner.tables@.update(class as int, new_owner.tables@[class as int]));
            assert(self.workload.owners.vals_spec() =~= pre_owners.update(oidx as int, new_owner));
            lemma_owner_table_insert_sums(pre_owners, self.workload.owners.vals_spec(), oidx as int, class as int, held, prev);
            assert forall|b: BlockId| #[trigger] block_refs_ok_fields(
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
            ) by {
                assert(block_refs_ok_fields(
                    self.store.blocks@,
                    pre_gh,
                    self.store.cache.vals_spec(),
                    pre_owners,
                    self.workload.groups.vals_spec(),
                    self.store.holds.vals_spec(),
                    self.handoffs.borrows.vals_spec(),
                    self.paging.placing.vals_spec(),
                    self.workload.copies.vals_spec(),
                    self.handoffs.imported_sources.vals_spec(),
                    b,
                ));
            };
            assert(roles_ok_fields(
                self.store.cache.vals_spec(),
                self.workload.owners.vals_spec(),
                self.workload.groups.vals_spec(),
                self.store.holds.vals_spec(),
                self.workload.copies.vals_spec(),
                self.handoffs.imported_sources.vals_spec(),
                self._ghost_held@,
                self._ghost_priv@,
                self._ghost_commit@,
            )) by {
                assert forall|b: BlockId| #[trigger] block_roles_ok_fields(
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
                ) by {
                    assert(block_roles_ok_fields(
                        self.store.cache.vals_spec(),
                        pre_owners,
                        self.workload.groups.vals_spec(),
                        self.store.holds.vals_spec(),
                        self.workload.copies.vals_spec(),
                        self.handoffs.imported_sources.vals_spec(),
                        pre_gh,
                        pre_gp,
                        self._ghost_commit@,
                        b,
                    ));
                    if held == Held::Shared(b)
                        && seq_sum(old(self).store.cache.vals_spec(), f_entry_device_refs(b)) != 1
                    {
                        old(self).handoffs.imported_sources.lemma_wf_lens();
                        let ik = choose|ik: ImportSourceKey|
                            old(self).handoffs.imported_sources.dom_spec().contains(ik)
                                && (#[trigger] old(self).handoffs.imported_sources.map_view()[ik]) == b
                                && ik.client == okey.0;
                        let ii = choose|ii: int| 0 <= ii < old(self).handoffs.imported_sources.keys_spec().len()
                            && old(self).handoffs.imported_sources.keys_spec()[ii] == ik;
                        old(self).handoffs.imported_sources.lemma_map_view_at(ii);
                        lemma_seq_sum_at(old(self).handoffs.imported_sources.vals_spec(), ii, f_bid_count(b));
                    }
                };
            };
            if let Some(h) = prev {
                let pb = h.block_id_spec();
                assert(block_roles_ok_fields(
                    self.store.cache.vals_spec(),
                    pre_owners,
                    self.workload.groups.vals_spec(),
                    self.store.holds.vals_spec(),
                    self.workload.copies.vals_spec(),
                    self.handoffs.imported_sources.vals_spec(),
                    pre_gh,
                    pre_gp,
                    self._ghost_commit@,
                    pb,
                ));
                if held == Held::Shared(pb)
                    && seq_sum(old(self).store.cache.vals_spec(), f_entry_device_refs(pb)) != 1
                {
                    old(self).handoffs.imported_sources.lemma_wf_lens();
                    let ik = choose|ik: ImportSourceKey|
                        old(self).handoffs.imported_sources.dom_spec().contains(ik)
                            && (#[trigger] old(self).handoffs.imported_sources.map_view()[ik]) == pb
                            && ik.client == okey.0;
                    let ii = choose|ii: int| 0 <= ii < old(self).handoffs.imported_sources.keys_spec().len()
                        && old(self).handoffs.imported_sources.keys_spec()[ii] == ik;
                    old(self).handoffs.imported_sources.lemma_map_view_at(ii);
                    lemma_seq_sum_at(old(self).handoffs.imported_sources.vals_spec(), ii, f_bid_count(pb));
                }
                lemma_seq_sum_at(pre_owners, oidx as int, f_owner_shared_refs(pb));
                lemma_seq_sum_at(pre_owners, oidx as int, f_owner_priv_refs(pb));
                lemma_seq_sum_at(pre_owner.tables@, class as int, f_owner_table_shared_refs(pb));
                lemma_seq_sum_at(pre_owner.tables@, class as int, f_owner_table_priv_refs(pb));
            }
            assert(self.workload.owners.map_view() =~= pre_owners_map.insert(okey, new_owner));
            assert(pre_owners_map[okey] == pre_owner) by {
                old(self).workload.owners.lemma_map_view_at(oidx as int);
            };
            assert(owner_tables_wf(self.workload.owners.map_view())) by {
                assert forall|ok: (ClientId, OwnerId), c: int|
                    #![trigger self.workload.owners.map_view()[ok].tables@[c]]
                    self.workload.owners.map_view().dom().contains(ok)
                        && 0 <= c < self.workload.owners.map_view()[ok].tables@.len()
                implies table_sorted(self.workload.owners.map_view()[ok].tables@[c]@) by {
                    if ok != okey {
                        assert(self.workload.owners.map_view()[ok].tables@[c] == pre_owners_map[ok].tables@[c]);
                    } else if c != class as int {
                        assert(new_owner.tables@[c] == pre_owners_map[okey].tables@[c]);
                    } else {
                        assert(table_sorted(new_owner.tables@[class as int]@));
                    }
                };
            };
            lemma_owner_table_insert_commits(*old(self), *self, oidx as int, class, pos, held, prev);
            lemma_slot_copies_wf_same_slot(
                self.workload.copies.map_view(),
                pre_owners_map,
                self.workload.owners.map_view(),
                okey,
                new_owner,
            );
            assert(pre_owners[oidx as int] == pre_owner);
            lemma_owners_priv_valid_wf_table(
                pre_owners,
                self.workload.owners.vals_spec(),
                self.store.blocks@,
                oidx as int,
                class as int,
                pos,
                held,
            );
            // Every position the insert leaves names what it named, but `pos` of `class`, which
            // names `held`: a host block there is a lent owner's by the precondition (P9).
            lemma_host_blocks_lent_insert(
                pre_owners_map,
                self.workload.owners.map_view(),
                okey,
                new_owner,
                class as int,
                pos,
                held,
                self.handoffs.lends.dom_spec(),
                self.store.blocks@,
                self.topology.regions@,
            );
            // A pin the insert adds is either a cached device copy the owner's session sees (P5)
            // or a session-scoped imported source block belonging to this session (`okey.0`).
            lemma_owner_table_insert_visibility(
                &self.store.cache,
                &self.handoffs.imported_sources,
                self.store.blocks@,
                pre_owners,
                pre_owners_map,
                self.workload.owners.map_view(),
                self.topology.sessions.map_view(),
                self.workload.groups.vals_spec(),
                self.store.holds.vals_spec(),
                self.workload.copies.vals_spec(),
                pre_gh,
                pre_gp,
                self._ghost_commit@,
                okey,
                pre_owner,
                new_owner,
                class as int,
                held,
            );
        }
        prev
    }

    /// Updates `self.workload.owners.val_at(oidx).moving`.
    pub(crate) fn owner_set_moving(&mut self, oidx: usize, moving: bool)
        requires
            old(self).inv(),
            oidx < old(self).workload.owners.keys_spec().len(),
        ensures
            final(self).topology.sessions == old(self).topology.sessions,
            final(self).handoffs.imports == old(self).handoffs.imports,
            final(self).handoffs.imported_sources == old(self).handoffs.imported_sources,
            final(self).inv(),
            final(self)._ghost_held@ == old(self)._ghost_held@,
            final(self)._ghost_priv@ == old(self)._ghost_priv@,
            final(self)._ghost_commit@ == old(self)._ghost_commit@,
            keeps_pending_commits(*old(self), *final(self)),
            keeps_outputs(*old(self), *final(self)),
            final(self).workload.now == old(self).workload.now,
            final(self).topology.regions@ == old(self).topology.regions@,
            final(self).topology.sessions == old(self).topology.sessions,
            final(self).workload.groups == old(self).workload.groups,
            final(self).store.cache == old(self).store.cache,
            final(self).workload.copies == old(self).workload.copies,
            final(self).handoffs.imported_sources == old(self).handoffs.imported_sources,
            final(self).handoffs.borrows == old(self).handoffs.borrows,
            final(self).paging.placing == old(self).paging.placing,
            final(self).store.blocks@ == old(self).store.blocks@,
            final(self).workload.owners.dom_spec() =~= old(self).workload.owners.dom_spec(),
    {
        let ghost pre_owners = self.workload.owners.vals_spec();
        let ghost pre_owners_map = self.workload.owners.map_view();
        let ghost pre_owner = pre_owners[oidx as int];
        let ghost okey = self.workload.owners.keys_spec()[oidx as int];
        let mut owner = Owner {
            group: GroupId(0),
            slot: 0,
            tables: Vec::new(),
            moving: false,
        };
        self.workload.owners.swap_val(oidx, &mut owner);
        owner.moving = moving;
        let ghost new_owner = owner;
        self.workload.owners.swap_val(oidx, &mut owner);
        proof {
            // The tables are unchanged: every owner names the blocks it named (P9).
            old(self).workload.owners.lemma_map_view_at(oidx as int);
            assert(self.workload.owners.map_view() =~= pre_owners_map.insert(okey, new_owner));
            assert(new_owner.tables@ == pre_owners_map[okey].tables@);
            lemma_host_blocks_lent_owners(
                pre_owners_map,
                self.workload.owners.map_view(),
                self.handoffs.lends.dom_spec(),
                self.store.blocks@,
                self.topology.regions@,
            );
        }
        proof {
            // The tables are unchanged: no pin is added (P5).
            assert(pins_visible_wf(self.workload.owners.map_view(), self.store.cache.map_view(), self.topology.sessions.map_view())) by {
                old(self).workload.owners.lemma_map_view_at(oidx as int);
                assert(self.workload.owners.map_view() =~= pre_owners_map.insert(okey, new_owner));
                assert(new_owner.tables == pre_owners_map[okey].tables);
                lemma_pins_visible_owner_same(
                    pre_owners_map,
                    self.store.cache.map_view(),
                    self.topology.sessions.map_view(),
                    okey,
                    new_owner,
                );
            };
            assert(imported_sources_wf(
                self.handoffs.imported_sources.keys_spec(),
                self.handoffs.imported_sources.vals_spec(),
                self.store.blocks@,
                self.workload.owners.map_view(),
                self.topology.sessions.map_view(),
            )) by {
                old(self).workload.owners.lemma_map_view_at(oidx as int);
                assert(self.workload.owners.map_view() =~= pre_owners_map.insert(okey, new_owner));
                assert(new_owner.tables == pre_owners_map[okey].tables);
                lemma_imported_sources_owner_same(
                    self.handoffs.imported_sources.keys_spec(),
                    self.handoffs.imported_sources.vals_spec(),
                    self.store.blocks@,
                    pre_owners_map,
                    self.topology.sessions.map_view(),
                    okey,
                    new_owner,
                );
            };
            assert forall|b: BlockId| #[trigger] block_refs_ok_fields(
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
            ) by {
                assert(block_refs_ok_fields(
                    self.store.blocks@,
                    self._ghost_held@,
                    self.store.cache.vals_spec(),
                    pre_owners,
                    self.workload.groups.vals_spec(),
                    self.store.holds.vals_spec(),
                    self.handoffs.borrows.vals_spec(),
                    self.paging.placing.vals_spec(),
                    self.workload.copies.vals_spec(),
                    self.handoffs.imported_sources.vals_spec(),
                    b,
                ));
                assert(self.workload.owners.vals_spec() =~= pre_owners.update(oidx as int, new_owner));
                lemma_seq_sum_update(pre_owners, oidx as int, new_owner, f_owner_refs(b));
            };
            assert forall|b: BlockId|
                seq_sum(self.workload.owners.vals_spec(), f_owner_slot_refs(b))
                    == seq_sum(pre_owners, f_owner_slot_refs(b))
                && seq_sum(self.workload.owners.vals_spec(), f_owner_priv_refs(b))
                    == seq_sum(pre_owners, f_owner_priv_refs(b))
                && seq_sum(self.workload.owners.vals_spec(), f_owner_shared_refs(b))
                    == seq_sum(pre_owners, f_owner_shared_refs(b))
            by {
                assert(self.workload.owners.vals_spec() =~= pre_owners.update(oidx as int, new_owner));
                lemma_seq_sum_update(pre_owners, oidx as int, new_owner, f_owner_slot_refs(b));
                lemma_seq_sum_update(pre_owners, oidx as int, new_owner, f_owner_priv_refs(b));
                lemma_seq_sum_update(pre_owners, oidx as int, new_owner, f_owner_shared_refs(b));
            };
            assert(roles_ok_fields(
                self.store.cache.vals_spec(),
                self.workload.owners.vals_spec(),
                self.workload.groups.vals_spec(),
                self.store.holds.vals_spec(),
                self.workload.copies.vals_spec(),
                self.handoffs.imported_sources.vals_spec(),
                self._ghost_held@,
                self._ghost_priv@,
                self._ghost_commit@,
            )) by {
                assert forall|b: BlockId| #[trigger] block_roles_ok_fields(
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
                ) by {
                    assert(block_roles_ok_fields(
                        self.store.cache.vals_spec(),
                        pre_owners,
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
            };
            assert(self.workload.owners.map_view() =~= pre_owners_map.insert(okey, new_owner));
            assert(pre_owners_map[okey] == pre_owner) by {
                old(self).workload.owners.lemma_map_view_at(oidx as int);
            };
            assert(owner_tables_wf(self.workload.owners.map_view())) by {
                let post = self.workload.owners.map_view();
                assert forall|o: (ClientId, OwnerId), cls: int|
                    post.dom().contains(o) && 0 <= cls < post[o].tables@.len()
                    implies table_sorted(#[trigger] post[o].tables@[cls]@)
                by {
                    if o == okey {
                        assert(post[o].tables == pre_owners_map[okey].tables);
                    } else {
                        assert(post[o] == pre_owners_map[o]);
                    }
                    assert(pre_owners_map.dom().contains(o));
                    assert(table_sorted(pre_owners_map[o].tables@[cls]@));
                };
            };
            assert(deferred_commits_wf(
                self.workload.groups.vals_spec(),
                self.workload.owners.vals_spec(),
                self.workload.owners.map_view(),
                self.store.blocks@,
            )) by {
                assert forall|gi: int, di: int|
                    0 <= gi < self.workload.groups.vals_spec().len()
                        && 0 <= di < (#[trigger] self.workload.groups.vals_spec()[gi]).deferred@.len()
                implies deferred_item_wf(
                    self.workload.owners.vals_spec(),
                    self.workload.owners.map_view(),
                    self.store.blocks@,
                    (#[trigger] self.workload.groups.vals_spec()[gi].deferred@[di]).1,
                ) by {
                    let d = self.workload.groups.vals_spec()[gi].deferred@[di].1;
                    assert(deferred_item_wf(pre_owners, pre_owners_map, self.store.blocks@, d));
                };
            };
            assert(slot_copies_wf(self.workload.copies.map_view(), self.workload.owners.map_view())) by {
                assert forall|task: (QueueId, RequestId), ci: int|
                    self.workload.copies.dom_spec().contains(task)
                        && 0 <= ci < (#[trigger] self.workload.copies.map_view()[task])@.len()
                implies {
                    let cp = (#[trigger] self.workload.copies.map_view()[task]@[ci]);
                    match cp.to {
                        Target::Slot { owner: ow } => {
                            &&& !cp.fill
                            &&& forall|c2: ClientId, o2: OwnerId|
                                #![trigger self.workload.owners.map_view()[(c2, o2)]]
                                self.workload.owners.dom_spec().contains((c2, o2))
                                    && self.workload.owners.map_view()[(c2, o2)].slot == cp.write
                                    ==> c2 == task.0.0 && o2 == ow
                        }
                        _ => true,
                    }
                } by {
                    let cp = self.workload.copies.map_view()[task]@[ci];
                    match cp.to {
                        Target::Slot { owner: ow } => {
                            assert forall|c2: ClientId, o2: OwnerId|
                                #![trigger self.workload.owners.map_view()[(c2, o2)]]
                                self.workload.owners.dom_spec().contains((c2, o2))
                                    && self.workload.owners.map_view()[(c2, o2)].slot == cp.write
                            implies c2 == task.0.0 && o2 == ow by {
                                assert(pre_owners_map[(c2, o2)].slot == cp.write);
                            };
                        }
                        _ => {}
                    }
                };
            };
            assert(owners_priv_valid_wf(self.workload.owners.vals_spec(), self.store.blocks@)) by {
                assert forall|oi: int, cls: int, j: int|
                    0 <= oi < self.workload.owners.vals_spec().len()
                        && 0 <= cls < (#[trigger] self.workload.owners.vals_spec()[oi]).tables@.len()
                        && 0 <= j < (#[trigger] self.workload.owners.vals_spec()[oi].tables@[cls])@.len()
                implies match (#[trigger] self.workload.owners.vals_spec()[oi].tables@[cls]@[j]).1 {
                    Held::Private(bid) => (bid as int) < self.store.blocks@.len()
                        && self.store.blocks@[bid as int].is_some()
                        && self.store.blocks@[bid as int].unwrap().valid.nonempty_spec(),
                    Held::Shared(_) => true,
                } by {
                    assert(self.workload.owners.vals_spec()[oi].tables@ == pre_owners[oi].tables@);
                };
            };
        }
    }

    #[verifier::spinoff_prover]
    pub(crate) fn owners_remove(&mut self, client: ClientId, owner: OwnerId) -> (res: Option<Owner>)
        requires
            old(self).inv(),
        ensures
            final(self).inv(),
            match res {
                Some(o) => forall|b: BlockId| #[trigger] held_at(final(self)._ghost_held@, b)
                    == held_at(old(self)._ghost_held@, b) + owner_refs(o, b),
                None => final(self)._ghost_held@ == old(self)._ghost_held@,
            },
            final(self)._ghost_priv@ == old(self)._ghost_priv@,
            final(self)._ghost_commit@ == old(self)._ghost_commit@,
            keeps_pending_commits(*old(self), *final(self)),
            keeps_outputs(*old(self), *final(self)),
            final(self).workload.now == old(self).workload.now,
            final(self).topology.regions@ == old(self).topology.regions@,
            final(self).topology.sessions == old(self).topology.sessions,
            final(self).workload.groups == old(self).workload.groups,
            final(self).workload.copies == old(self).workload.copies,
            final(self).handoffs.borrows == old(self).handoffs.borrows,
            final(self).paging.placing == old(self).paging.placing,
            final(self).store.blocks@ == old(self).store.blocks@,
            final(self).workload.owners.dom_spec() =~= old(self).workload.owners.dom_spec().remove((client, owner)),
    {
        let ghost pre_owners = self.workload.owners.vals_spec();
        let ghost pre_owners_map = self.workload.owners.map_view();
        let ghost pre_gh = self._ghost_held@;
        let res = self.workload.owners.remove(&(client, owner));
        proof {
            // Every remaining owner keeps its tables (P9).
            assert forall|o: (ClientId, OwnerId)| #[trigger] self.workload.owners.map_view().dom().contains(o)
                implies (pre_owners_map.dom().contains(o)
                    && self.workload.owners.map_view()[o].tables@ == pre_owners_map[o].tables@)
                    || forall|c: int| 0 <= c < self.workload.owners.map_view()[o].tables@.len()
                        ==> (#[trigger] self.workload.owners.map_view()[o].tables@[c])@.len() == 0
            by {
                assert(self.workload.owners.map_view()[o] == pre_owners_map[o]);
            };
            lemma_host_blocks_lent_owners(
                pre_owners_map,
                self.workload.owners.map_view(),
                self.handoffs.lends.dom_spec(),
                self.store.blocks@,
                self.topology.regions@,
            );
        }
        proof {
            // Removing an owner removes only its pins (P5).
            let none = |_b: BlockId| false;
            assert forall|o: (ClientId, OwnerId), b: BlockId| #[trigger] owner_pins(self.workload.owners.map_view(), o, b)
                implies owner_pins(pre_owners_map, o, b) || (o.0 == client && none(b))
            by {
                assert(self.workload.owners.map_view()[o] == pre_owners_map[o]);
            };
            lemma_pins_visible_owners(
                pre_owners_map,
                self.workload.owners.map_view(),
                self.store.cache.map_view(),
                self.topology.sessions.map_view(),
                client,
                none,
            );
            lemma_imported_sources_owners(
                self.handoffs.imported_sources.keys_spec(),
                self.handoffs.imported_sources.vals_spec(),
                self.store.blocks@,
                pre_owners_map,
                self.workload.owners.map_view(),
                self.topology.sessions.map_view(),
                client,
                none,
            );
            reveal(crate::collections::dense_remove_vals_spec);
            if res.is_some() {
                let o = res.unwrap();
                let idx = choose|idx: int|
                    0 <= idx < pre_owners.len()
                    && old(self).workload.owners.keys_spec()[idx] == (client, owner)
                    && pre_owners[idx] == o
                    && self.workload.owners.vals_spec() =~= if idx == pre_owners.len() - 1 {
                        pre_owners.drop_last()
                    } else {
                        pre_owners.update(idx, pre_owners.last()).drop_last()
                    };
                self._ghost_held = Ghost(held_map_add(pre_gh, |b: BlockId| owner_refs(o, b)));
                assert forall|b: BlockId| #[trigger] block_refs_ok_fields(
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
                ) by {
                    assert(block_refs_ok_fields(
                        self.store.blocks@,
                        pre_gh,
                        self.store.cache.vals_spec(),
                        pre_owners,
                        self.workload.groups.vals_spec(),
                        self.store.holds.vals_spec(),
                        self.handoffs.borrows.vals_spec(),
                        self.paging.placing.vals_spec(),
                        self.workload.copies.vals_spec(),
                        self.handoffs.imported_sources.vals_spec(),
                        b,
                    ));
                    lemma_seq_sum_swap_remove(pre_owners, idx, f_owner_refs(b));
                };
                assert forall|b: BlockId|
                    seq_sum(self.workload.owners.vals_spec(), f_owner_slot_refs(b)) + f_owner_slot_refs(b)(o)
                        == seq_sum(pre_owners, f_owner_slot_refs(b))
                    && seq_sum(self.workload.owners.vals_spec(), f_owner_priv_refs(b)) + f_owner_priv_refs(b)(o)
                        == seq_sum(pre_owners, f_owner_priv_refs(b))
                    && seq_sum(self.workload.owners.vals_spec(), f_owner_shared_refs(b)) + f_owner_shared_refs(b)(o)
                        == seq_sum(pre_owners, f_owner_shared_refs(b))
                by {
                    lemma_seq_sum_swap_remove(pre_owners, idx, f_owner_slot_refs(b));
                    lemma_seq_sum_swap_remove(pre_owners, idx, f_owner_priv_refs(b));
                    lemma_seq_sum_swap_remove(pre_owners, idx, f_owner_shared_refs(b));
                };
                assert(roles_ok_fields(
                    self.store.cache.vals_spec(),
                    self.workload.owners.vals_spec(),
                    self.workload.groups.vals_spec(),
                    self.store.holds.vals_spec(),
                    self.workload.copies.vals_spec(),
                    self.handoffs.imported_sources.vals_spec(),
                    self._ghost_held@,
                    self._ghost_priv@,
                    self._ghost_commit@,
                )) by {
                    assert forall|b: BlockId| #[trigger] block_roles_ok_fields(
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
                    ) by {
                        assert(block_roles_ok_fields(
                            self.store.cache.vals_spec(),
                            pre_owners,
                            self.workload.groups.vals_spec(),
                            self.store.holds.vals_spec(),
                            self.workload.copies.vals_spec(),
                            self.handoffs.imported_sources.vals_spec(),
                            pre_gh,
                            self._ghost_priv@,
                            self._ghost_commit@,
                            b,
                        ));
                    };
                };
                assert(deferred_commits_wf(
                    self.workload.groups.vals_spec(),
                    self.workload.owners.vals_spec(),
                    self.workload.owners.map_view(),
                    self.store.blocks@,
                )) by {
                    old(self).workload.owners.lemma_wf_lens();
                    assert(self.workload.owners.map_view() =~= pre_owners_map.remove((client, owner)));
                    assert(pre_owners_map[(client, owner)] == o) by {
                        old(self).workload.owners.lemma_map_view_at(idx);
                    };
                    assert forall|gi: int, di: int|
                        0 <= gi < self.workload.groups.vals_spec().len()
                            && 0 <= di < (#[trigger] self.workload.groups.vals_spec()[gi]).deferred@.len()
                    implies deferred_item_wf(
                        self.workload.owners.vals_spec(),
                        self.workload.owners.map_view(),
                        self.store.blocks@,
                        (#[trigger] self.workload.groups.vals_spec()[gi].deferred@[di]).1,
                    ) by {
                        let d = self.workload.groups.vals_spec()[gi].deferred@[di].1;
                        assert(deferred_item_wf(pre_owners, pre_owners_map, self.store.blocks@, d));
                        match d {
                            Deferred::Commit { queue, owner: oid, class: c2, at: at2, block: b2, .. }
                            | Deferred::Seal { queue, owner: oid, class: c2, at: at2, block: b2, .. } => {
                                if seq_sum(self.workload.owners.vals_spec(), f_owner_priv_refs(b2)) > 0 {
                                    assert(block_roles_ok_fields(
                                        self.store.cache.vals_spec(),
                                        pre_owners,
                                        self.workload.groups.vals_spec(),
                                        self.store.holds.vals_spec(),
                                        self.workload.copies.vals_spec(),
                                        self.handoffs.imported_sources.vals_spec(),
                                        pre_gh,
                                        self._ghost_priv@,
                                        self._ghost_commit@,
                                        b2,
                                    ));
                                    assert(f_owner_priv_refs(b2)(o) == 0);
                                    if (queue.0, oid) == (client, owner) {
                                        let tbl_s = o.tables@[c2 as int]@;
                                        let mj = choose|m: int|
                                            0 <= m < tbl_s.len() && tbl_s[m].0 == at2;
                                        assert(tbl_s[mj].1 == Held::Private(b2));
                                        lemma_seq_sum_at(tbl_s, mj, f_held_priv_refs(b2));
                                        lemma_seq_sum_at(o.tables@, c2 as int, f_owner_table_priv_refs(b2));
                                        assert(f_owner_priv_refs(b2)(o) >= 1);
                                    }
                                }
                            }
                            _ => {}
                        }
                    };
                };
                assert(keeps_pending_commits(*old(self), *self)) by {
                    old(self).workload.owners.lemma_wf_lens();
                    assert(self.workload.owners.map_view() =~= pre_owners_map.remove((client, owner)));
                    assert(pre_owners_map[(client, owner)] == o) by {
                        old(self).workload.owners.lemma_map_view_at(idx);
                    };
                    assert forall|c: ClientId, ow: OwnerId, cls: u8, a: u32, b2: BlockId|
                        #![trigger owner_priv_at_ok(self.workload.owners.vals_spec(), self.workload.owners.map_view(), c, ow, cls, a, b2)]
                        held_at(self._ghost_commit@, b2) >= 1
                            && owner_priv_at_ok(pre_owners, pre_owners_map, c, ow, cls, a, b2)
                    implies owner_priv_at_ok(self.workload.owners.vals_spec(), self.workload.owners.map_view(), c, ow, cls, a, b2) by {
                        if seq_sum(self.workload.owners.vals_spec(), f_owner_priv_refs(b2)) > 0 {
                            assert(block_roles_ok_fields(
                                self.store.cache.vals_spec(),
                                pre_owners,
                                self.workload.groups.vals_spec(),
                                self.store.holds.vals_spec(),
                                self.workload.copies.vals_spec(),
                                self.handoffs.imported_sources.vals_spec(),
                                pre_gh,
                                self._ghost_priv@,
                                self._ghost_commit@,
                                b2,
                            ));
                            assert(f_owner_priv_refs(b2)(o) == 0);
                            if (c, ow) == (client, owner) {
                                let tbl_s = o.tables@[cls as int]@;
                                let mj = choose|m: int|
                                    0 <= m < tbl_s.len() && tbl_s[m].0 == a;
                                assert(tbl_s[mj].1 == Held::Private(b2));
                                lemma_seq_sum_at(tbl_s, mj, f_held_priv_refs(b2));
                                lemma_seq_sum_at(o.tables@, cls as int, f_owner_table_priv_refs(b2));
                                assert(f_owner_priv_refs(b2)(o) >= 1);
                            }
                        }
                    };
                };
                assert(slot_copies_wf(self.workload.copies.map_view(), self.workload.owners.map_view())) by {
                    assert(self.workload.owners.map_view() =~= pre_owners_map.remove((client, owner)));
                    assert forall|task: (QueueId, RequestId), ci: int|
                        self.workload.copies.dom_spec().contains(task)
                            && 0 <= ci < (#[trigger] self.workload.copies.map_view()[task])@.len()
                    implies {
                        let cp = (#[trigger] self.workload.copies.map_view()[task]@[ci]);
                        match cp.to {
                            Target::Slot { owner: ow } => {
                                &&& !cp.fill
                                &&& forall|c2: ClientId, o2: OwnerId|
                                    #![trigger self.workload.owners.map_view()[(c2, o2)]]
                                    self.workload.owners.dom_spec().contains((c2, o2))
                                        && self.workload.owners.map_view()[(c2, o2)].slot == cp.write
                                        ==> c2 == task.0.0 && o2 == ow
                            }
                            _ => true,
                        }
                    } by {
                        let cp = self.workload.copies.map_view()[task]@[ci];
                        match cp.to {
                            Target::Slot { owner: ow } => {
                                assert forall|c2: ClientId, o2: OwnerId|
                                    #![trigger self.workload.owners.map_view()[(c2, o2)]]
                                    self.workload.owners.dom_spec().contains((c2, o2))
                                        && self.workload.owners.map_view()[(c2, o2)].slot == cp.write
                                implies c2 == task.0.0 && o2 == ow by {
                                    assert(pre_owners_map.dom().contains((c2, o2)));
                                    assert(pre_owners_map[(c2, o2)].slot == cp.write);
                                };
                            }
                            _ => {}
                        }
                    };
                };
                assert(owners_priv_valid_wf(self.workload.owners.vals_spec(), self.store.blocks@)) by {
                    let post = self.workload.owners.vals_spec();
                    assert forall|i: int| 0 <= i < post.len()
                        implies exists|k: int| 0 <= k < pre_owners.len() && #[trigger] post[i] == pre_owners[k]
                    by {
                        if i == idx && idx < pre_owners.len() - 1 {
                            assert(post[i] == pre_owners[pre_owners.len() - 1]);
                        } else {
                            assert(post[i] == pre_owners[i]);
                        }
                    };
                    lemma_owners_priv_valid_wf_sub(pre_owners, post, self.store.blocks@);
                };
            }
        }
        res
    }

    /// Whether positions `at .. at + count` of the owner's table of a class hold no entry. A
    /// position without an entry is free once no copy in flight writes for it either
    /// ([`Self::free_positions`], [`Self::writes_in_flight`]).
    pub(crate) fn unheld_positions(
        &self,
        client: ClientId,
        owner: OwnerId,
        class: u8,
        at: u32,
        count: u32,
    ) -> (res: bool)
        requires
            self.workload.owners.wf(),
        ensures
            res ==> (
                count <= u32::MAX - at
                && self.workload.owners.dom_spec().contains((client, owner))
                && (class as usize) < self.workload.owners.map_view()[(client, owner)].tables@.len()
                && forall|i: int|
                    0 <= i < self.workload.owners.map_view()[(client, owner)].tables@[class as int]@.len()
                    ==> !(at <= (#[trigger] self.workload.owners.map_view()[(client, owner)].tables@[class as int]@[i]).0
                        && self.workload.owners.map_view()[(client, owner)].tables@[class as int]@[i].0 < at + count)
            ),
    {
        if count > u32::MAX - at {
            return false;
        }
        let end = at + count;
        let oidx = match self.workload.owners_find(client, owner) {
            Some(i) => i,
            None => return false,
        };
        proof {
            self.workload.owners.lemma_map_view_at(oidx as int);
        }
        let tables = &self.workload.owners.val_at(oidx).tables;
        if (class as usize) >= tables.len() {
            return false;
        }
        !table_has_in_range(tables[class as usize].as_slice(), at, end)
    }

    /// Whether positions `at .. at + count` of the owner's table of a class
    /// are free: they hold no entry, and no copy writes for them.
    ///
    /// The copies in flight have no index by the owner they write for, so the second half reads
    /// every copy of the owner's session. A caller that asks about many positions of one owner
    /// reads them once instead ([`Self::writes_in_flight`]) and asks [`Self::unheld_positions`]
    /// of each position.
    pub(crate) fn free_positions(
        &self,
        client: ClientId,
        owner: OwnerId,
        class: u8,
        at: u32,
        count: u32,
    ) -> (res: bool)
        requires
            self.workload.owners.wf(),
            self.workload.copies.wf(),
        ensures
            res ==> (
                count <= u32::MAX - at
                && self.workload.owners.dom_spec().contains((client, owner))
                && (class as usize) < self.workload.owners.map_view()[(client, owner)].tables@.len()
                && forall|i: int|
                    0 <= i < self.workload.owners.map_view()[(client, owner)].tables@[class as int]@.len()
                    ==> !(at <= (#[trigger] self.workload.owners.map_view()[(client, owner)].tables@[class as int]@[i]).0
                        && self.workload.owners.map_view()[(client, owner)].tables@[class as int]@[i].0 < at + count)
            ),
    {
        if !self.unheld_positions(client, owner, class, at, count) {
            return false;
        }
        let end = at + count;
        let mut ci: usize = 0;
        while ci < self.workload.copies.len()
            invariant
                self.workload.copies.wf(),
                0 <= ci <= self.workload.copies.keys_spec().len(),
            decreases self.workload.copies.keys_spec().len() - ci,
        {
            if self.workload.copies.key_at(ci).0.0 == client {
                let list = self.workload.copies.val_at(ci);
                let mut cj: usize = 0;
                while cj < list.len()
                    invariant
                        0 <= cj <= list@.len(),
                    decreases list@.len() - cj,
                {
                    let hits = match written_position(list[cj].to, owner) {
                        Some((of, position)) => of == class && position >= at && position < end,
                        None => false,
                    };
                    if hits {
                        return false;
                    }
                    cj = cj + 1;
                }
            }
            ci = ci + 1;
        }
        true
    }

    /// The positions of the owner's tables that copies in flight write for, each with its class:
    /// one read of every copy of the owner's session. A position of the owner is free when its
    /// table holds no entry at it ([`Self::unheld_positions`]) and it is none of these.
    pub(crate) fn writes_in_flight(&self, client: ClientId, owner: OwnerId) -> (writes: Vec<(u8, u32)>)
        requires
            self.workload.copies.wf(),
    {
        let mut writes: Vec<(u8, u32)> = Vec::new();
        let mut ci: usize = 0;
        while ci < self.workload.copies.len()
            invariant
                self.workload.copies.wf(),
                0 <= ci <= self.workload.copies.keys_spec().len(),
            decreases self.workload.copies.keys_spec().len() - ci,
        {
            if self.workload.copies.key_at(ci).0.0 == client {
                let list = self.workload.copies.val_at(ci);
                let mut cj: usize = 0;
                while cj < list.len()
                    invariant
                        0 <= cj <= list@.len(),
                    decreases list@.len() - cj,
                {
                    if let Some(written) = written_position(list[cj].to, owner) {
                        writes.push(written);
                    }
                    cj = cj + 1;
                }
            }
            ci = ci + 1;
        }
        writes
    }

    // -------------------------------------------------------------------------
    // Core request handlers
    // -------------------------------------------------------------------------

    /// Whether any in-flight copy or pending page placement in `client`'s session still targets
    /// `owner`, preventing cross-queue-pair `OwnerId` reuse after `Detach` while async work runs.
    fn owner_in_flight(&self, client: ClientId, owner: OwnerId) -> (res: bool)
        requires
            self.workload.copies.wf(),
            self.paging.placing.wf(),
        ensures
            !res ==> (
                (forall|task: (QueueId, RequestId), ci: int|
                    self.workload.copies.dom_spec().contains(task)
                        && task.0.0 == client
                        && 0 <= ci < self.workload.copies.map_view()[task]@.len()
                    ==> !target_names_owner((#[trigger] self.workload.copies.map_view()[task]@[ci]).to, owner))
                && (forall|pi: int|
                    0 <= pi < self.paging.placing.vals_spec().len()
                    ==> !((#[trigger] self.paging.placing.vals_spec()[pi]).queue.0 == client
                        && self.paging.placing.vals_spec()[pi].owner == owner))
            ),
    {
        proof {
            self.workload.copies.lemma_wf_lens();
            self.paging.placing.lemma_wf_lens();
        }
        let mut ti: usize = 0;
        while ti < self.workload.copies.len()
            invariant
                self.workload.copies.wf(),
                self.workload.copies.vals_spec().len() == self.workload.copies.keys_spec().len(),
                0 <= ti <= self.workload.copies.keys_spec().len(),
                forall|a: int, ci: int|
                    0 <= a < ti
                        && self.workload.copies.keys_spec()[a].0.0 == client
                        && 0 <= ci < self.workload.copies.vals_spec()[a]@.len()
                    ==> !target_names_owner((#[trigger] self.workload.copies.vals_spec()[a]@[ci]).to, owner),
            decreases self.workload.copies.keys_spec().len() - ti,
        {
            if self.workload.copies.key_at(ti).0.0 == client {
                let list = self.workload.copies.val_at(ti);
                let mut ci: usize = 0;
                while ci < list.len()
                    invariant
                        0 <= ti < self.workload.copies.keys_spec().len(),
                        *list == self.workload.copies.vals_spec()[ti as int],
                        0 <= ci <= list@.len(),
                        forall|k: int| 0 <= k < ci ==> !target_names_owner((#[trigger] list@[k]).to, owner),
                    decreases list@.len() - ci,
                {
                    let named = match list[ci].to {
                        Target::Owner { owner: o, .. } => o.0 == owner.0,
                        Target::Slot { owner: o } => o.0 == owner.0,
                        Target::Import { owner: o, .. } => o.0 == owner.0,
                        Target::Swap { owner: o, .. } => o.0 == owner.0,
                        _ => false,
                    };
                    if named {
                        return true;
                    }
                    ci = ci + 1;
                }
            }
            ti = ti + 1;
        }
        let mut pi: usize = 0;
        while pi < self.paging.placing.len()
            invariant
                self.paging.placing.wf(),
                0 <= pi <= self.paging.placing.keys_spec().len(),
                self.paging.placing.vals_spec().len() == self.paging.placing.keys_spec().len(),
                forall|j: int| 0 <= j < pi ==>
                    !((#[trigger] self.paging.placing.vals_spec()[j]).queue.0 == client
                        && self.paging.placing.vals_spec()[j].owner == owner),
            decreases self.paging.placing.keys_spec().len() - pi,
        {
            let p = self.paging.placing.val_at(pi);
            if p.queue.0 == client && p.owner.0 == owner.0 {
                return true;
            }
            pi = pi + 1;
        }
        proof {
            assert forall|task: (QueueId, RequestId), ci: int|
                self.workload.copies.dom_spec().contains(task)
                    && task.0.0 == client
                    && 0 <= ci < self.workload.copies.map_view()[task]@.len()
            implies !target_names_owner((#[trigger] self.workload.copies.map_view()[task]@[ci]).to, owner) by {
                let a = choose|a: int|
                    0 <= a < self.workload.copies.keys_spec().len() && self.workload.copies.keys_spec()[a] == task;
                self.workload.copies.lemma_map_view_at(a);
                assert(self.workload.copies.vals_spec()[a]@[ci] == self.workload.copies.map_view()[task]@[ci]);
            };
        }
        false
    }

    /// `Admission`: the session of `queue` opens (`open`) or closes its admission. A session whose
    /// admission is closed has its `Attach` refused; once it also holds no owner it has not lent,
    /// it runs no step and no longer bounds the growth of a newer session sharing its regions,
    /// whose risen caps are announced (`Output::RegionCapLifted`).
    ///
    /// An engine opens its admission again only after its promotion took the leases of its
    /// arenas (each scheduler's `Lease` precedes its `Resume`), so the steps it runs from then on
    /// are placed by its own allocator, which places nothing past the units its ranks map.
    pub(crate) fn admission(&mut self, queue: QueueId, open: bool) -> (res: Taken)
        requires
            old(self).inv(),
        ensures
            final(self).inv(),
            held_eq(final(self)._ghost_held@, old(self)._ghost_held@),
            held_eq(final(self)._ghost_priv@, old(self)._ghost_priv@),
            final(self)._ghost_commit@ == old(self)._ghost_commit@,
            keeps_outputs(*old(self), *final(self)),
            final(self).workload.now == old(self).workload.now,
            final(self).topology.regions@.len() == old(self).topology.regions@.len(),
            final(self).workload.groups == old(self).workload.groups,
    {
        let client = queue.0;
        if open {
            self.topology.open_admission(client);
        } else {
            let caps_before = self.snapshot_region_caps_for_peer(client);
            self.topology.close_admission(client);
            self.notify_cap_lifted(&caps_before);
        }
        Ok(Some(Completion::Done))
    }

    pub(crate) fn attach(&mut self, queue: QueueId, owner: OwnerId, group: GroupId) -> (res: Taken)
        requires
            old(self).inv(),
        ensures
            final(self).inv(),
            held_eq(final(self)._ghost_held@, old(self)._ghost_held@),
            held_eq(final(self)._ghost_priv@, old(self)._ghost_priv@),
            final(self)._ghost_commit@ == old(self)._ghost_commit@,
            keeps_outputs(*old(self), *final(self)),
            final(self).workload.now == old(self).workload.now,
            final(self).topology.regions@.len() == old(self).topology.regions@.len(),
            final(self).workload.groups == old(self).workload.groups,
            // A session whose admission is closed gains no owner, so a passive session
            // (`session_passive_spec`) stays passive until it opens its admission again.
            old(self).admission_closed_spec(queue.0) ==> {
                &&& res == Err::<Option<Completion>, Cause>(Cause::Request)
                &&& final(self).workload.owners == old(self).workload.owners
            },
    {
        let client = queue.0;
        // A session whose admission is closed attaches no owner (`Request::Admission`): a newer
        // session may have grown the regions they share past the units it maps.
        if self.topology.admission_closed_contains(client) {
            return Err(Cause::Request);
        }
        // R1: an owner number is taken once on its queue pair, and once in its session, and may
        // not be reused while detached copies or placements still reference it.
        let taken = match self.workload.numbers_find(queue) {
            Some(idx) => self.workload.numbers.val_at(idx).0,
            None => 0,
        };
        if owner.0 <= taken
            || self.workload.owners_find(client, owner).is_some()
            || self.owner_in_flight(client, owner)
        {
            return Err(Cause::Owner);
        }
        let gidx = match self.workload.groups_find(client, group) {
            Some(i) => i,
            None => return Err(Cause::Group),
        };
        proof {
            self.workload.groups.lemma_map_view_at(gidx as int);
        }
        let slots = self.workload.groups.val_at(gidx).slots;
        let (block_id, slot) = match self.take_row_and_alloc_block(slots) {
            Some(pair) => pair,
            None => return Ok(Some(Completion::Shortage { owner: Some(owner), rollback_pages: Vec::new() })),
        };
        let class_count = match self.topology.classes_find(client) {
            Some(cidx) => self.topology.classes.val_at(cidx).0.len(),
            None => 0,
        };
        let mut tables: Vec<Vec<(u32, Held)>> = Vec::with_capacity(class_count);
        let mut ci: usize = 0;
        while ci < class_count
            invariant
                0 <= ci <= class_count,
                tables@.len() == ci,
                forall|c: int| 0 <= c < tables@.len() ==> {
                    &&& table_sorted((#[trigger] tables@[c])@)
                    &&& tables@[c]@.len() == 0
                },
            decreases class_count - ci,
        {
            tables.push(Vec::new());
            ci = ci + 1;
        }
        let ghost pre_owners = self.workload.owners.vals_spec();
        let ghost pre_owners_map = self.workload.owners.map_view();
        let ghost pre_gh = self._ghost_held@;
        let ghost pre_gp = self._ghost_priv@;
        let new_owner = Owner {
            group,
            slot: block_id,
            tables,
            moving: false,
        };
        let ghost ins_o = new_owner;
        let _ = self.workload.owners.insert((client, owner), new_owner);
        proof {
            // The new owner's tables are empty: it names no block (P9).
            assert(self.workload.owners.map_view() =~= pre_owners_map.insert((client, owner), ins_o));
            assert forall|o: (ClientId, OwnerId)| #[trigger] self.workload.owners.map_view().dom().contains(o)
                implies (pre_owners_map.dom().contains(o)
                    && self.workload.owners.map_view()[o].tables@ == pre_owners_map[o].tables@)
                    || forall|c: int| 0 <= c < self.workload.owners.map_view()[o].tables@.len()
                        ==> (#[trigger] self.workload.owners.map_view()[o].tables@[c])@.len() == 0
            by {
                if o != (client, owner) {
                    assert(pre_owners_map.dom().contains(o));
                }
            };
            lemma_host_blocks_lent_owners(
                pre_owners_map,
                self.workload.owners.map_view(),
                self.handoffs.lends.dom_spec(),
                self.store.blocks@,
                self.topology.regions@,
            );
        }
        proof {
            reveal(crate::collections::dense_insert_vals_spec);
            // The new owner's tables are empty: it pins nothing (P5).
            let none = |_b: BlockId| false;
            assert forall|o: (ClientId, OwnerId), b: BlockId| #[trigger] owner_pins(self.workload.owners.map_view(), o, b)
                implies owner_pins(pre_owners_map, o, b) || (o.0 == client && none(b))
            by {
                if o == (client, owner) {
                    assert forall|c: int| 0 <= c < ins_o.tables@.len() implies
                        f_owner_table_shared_refs(b)(#[trigger] ins_o.tables@[c]) == 0
                    by {};
                    lemma_seq_sum_zero(ins_o.tables@, f_owner_table_shared_refs(b));
                } else {
                    assert(self.workload.owners.map_view()[o] == pre_owners_map[o]);
                }
            };
            lemma_pins_visible_owners(
                pre_owners_map,
                self.workload.owners.map_view(),
                self.store.cache.map_view(),
                self.topology.sessions.map_view(),
                client,
                none,
            );
            lemma_imported_sources_owners(
                self.handoffs.imported_sources.keys_spec(),
                self.handoffs.imported_sources.vals_spec(),
                self.store.blocks@,
                pre_owners_map,
                self.workload.owners.map_view(),
                self.topology.sessions.map_view(),
                client,
                none,
            );
            self._ghost_held = Ghost(held_dec(pre_gh, block_id, 1));
            self._ghost_priv = Ghost(held_dec(pre_gp, block_id, 1));
            assert forall|b: BlockId| #[trigger] block_refs_ok_fields(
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
            ) by {
                assert(block_refs_ok_fields(
                    self.store.blocks@,
                    pre_gh,
                    self.store.cache.vals_spec(),
                    pre_owners,
                    self.workload.groups.vals_spec(),
                    self.store.holds.vals_spec(),
                    self.handoffs.borrows.vals_spec(),
                    self.paging.placing.vals_spec(),
                    self.workload.copies.vals_spec(),
                    self.handoffs.imported_sources.vals_spec(),
                    b,
                ));
                assert forall|c: int| 0 <= c < ins_o.tables@.len() implies
                    f_owner_table_refs(b)(#[trigger] ins_o.tables@[c]) == 0
                by {};
                lemma_seq_sum_zero(ins_o.tables@, f_owner_table_refs(b));
                assert(owner_refs(ins_o, b) == if block_id == b { 1nat } else { 0nat });
                lemma_seq_sum_push(pre_owners, ins_o, f_owner_refs(b));
            };
            assert forall|b: BlockId|
                seq_sum(self.workload.owners.vals_spec(), f_owner_slot_refs(b))
                    == seq_sum(pre_owners, f_owner_slot_refs(b)) + (if block_id == b { 1nat } else { 0nat })
                && seq_sum(self.workload.owners.vals_spec(), f_owner_priv_refs(b))
                    == seq_sum(pre_owners, f_owner_priv_refs(b))
                && seq_sum(self.workload.owners.vals_spec(), f_owner_shared_refs(b))
                    == seq_sum(pre_owners, f_owner_shared_refs(b))
            by {
                assert forall|c: int| 0 <= c < ins_o.tables@.len() implies
                    f_owner_table_priv_refs(b)(#[trigger] ins_o.tables@[c]) == 0
                        && f_owner_table_shared_refs(b)(ins_o.tables@[c]) == 0
                by {};
                lemma_seq_sum_zero(ins_o.tables@, f_owner_table_priv_refs(b));
                lemma_seq_sum_zero(ins_o.tables@, f_owner_table_shared_refs(b));
                lemma_seq_sum_push(pre_owners, ins_o, f_owner_slot_refs(b));
                lemma_seq_sum_push(pre_owners, ins_o, f_owner_priv_refs(b));
                lemma_seq_sum_push(pre_owners, ins_o, f_owner_shared_refs(b));
            };
            assert(roles_ok_fields(
                self.store.cache.vals_spec(),
                self.workload.owners.vals_spec(),
                self.workload.groups.vals_spec(),
                self.store.holds.vals_spec(),
                self.workload.copies.vals_spec(),
                self.handoffs.imported_sources.vals_spec(),
                self._ghost_held@,
                self._ghost_priv@,
                self._ghost_commit@,
            )) by {
                assert forall|b: BlockId| #[trigger] block_roles_ok_fields(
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
                ) by {
                    assert(block_roles_ok_fields(
                        self.store.cache.vals_spec(),
                        pre_owners,
                        self.workload.groups.vals_spec(),
                        self.store.holds.vals_spec(),
                        self.workload.copies.vals_spec(),
                        self.handoffs.imported_sources.vals_spec(),
                        pre_gh,
                        pre_gp,
                        self._ghost_commit@,
                        b,
                    ));
                };
            };
            assert(sessions_meta_wf(
                self.topology.sessions.map_view(),
                self.topology.trial.map_view(),
                self.workload.groups.map_view(),
                self.workload.owners.map_view(),
                self.workload.copies.map_view(),
                self.handoffs.imports.dom_spec(),
                self._ghost_closing@,
            )) by {
                assert(self.workload.owners.map_view() =~= pre_owners_map.insert((client, owner), ins_o));
                assert(self.workload.groups.dom_spec().contains((client, group)));
                assert(self.topology.sessions.dom_spec().contains(client));
                assert forall|k: (ClientId, OwnerId)| #[trigger] self.workload.owners.dom_spec().contains(k) implies {
                    &&& self.topology.sessions.dom_spec().contains(k.0)
                    &&& (self._ghost_closing@ != Some(k.0)
                        ==> self.workload.groups.dom_spec().contains((k.0, self.workload.owners.map_view()[k].group)))
                } by {
                    if k == (client, owner) {
                        assert(self.workload.owners.map_view()[k] == ins_o);
                    } else {
                        assert(pre_owners_map.dom().contains(k));
                        assert(self.workload.owners.map_view()[k] == pre_owners_map[k]);
                    }
                };
            };
            assert(deferred_commits_wf(
                self.workload.groups.vals_spec(),
                self.workload.owners.vals_spec(),
                self.workload.owners.map_view(),
                self.store.blocks@,
            )) by {
                assert(self.workload.owners.map_view() =~= pre_owners_map.insert((client, owner), ins_o));
                assert(!pre_owners_map.dom().contains((client, owner)));
                assert forall|gi: int, di: int|
                    0 <= gi < self.workload.groups.vals_spec().len()
                        && 0 <= di < (#[trigger] self.workload.groups.vals_spec()[gi]).deferred@.len()
                implies deferred_item_wf(
                    self.workload.owners.vals_spec(),
                    self.workload.owners.map_view(),
                    self.store.blocks@,
                    (#[trigger] self.workload.groups.vals_spec()[gi].deferred@[di]).1,
                ) by {
                    let d = self.workload.groups.vals_spec()[gi].deferred@[di].1;
                    assert(deferred_item_wf(pre_owners, pre_owners_map, self.store.blocks@, d));
                };
            };
            assert(slot_copies_wf(self.workload.copies.map_view(), self.workload.owners.map_view())) by {
                assert(self.workload.owners.map_view() =~= pre_owners_map.insert((client, owner), ins_o));
                assert(block_roles_ok_fields(
                    self.store.cache.vals_spec(),
                    pre_owners,
                    self.workload.groups.vals_spec(),
                    self.store.holds.vals_spec(),
                    self.workload.copies.vals_spec(),
                    self.handoffs.imported_sources.vals_spec(),
                    pre_gh,
                    pre_gp,
                    self._ghost_commit@,
                    block_id,
                ));
                assert forall|task: (QueueId, RequestId), ci2: int|
                    self.workload.copies.dom_spec().contains(task)
                        && 0 <= ci2 < (#[trigger] self.workload.copies.map_view()[task])@.len()
                implies {
                    let cp = (#[trigger] self.workload.copies.map_view()[task]@[ci2]);
                    match cp.to {
                        Target::Slot { owner: ow } => {
                            &&& !cp.fill
                            &&& forall|c2: ClientId, o2: OwnerId|
                                #![trigger self.workload.owners.map_view()[(c2, o2)]]
                                self.workload.owners.dom_spec().contains((c2, o2))
                                    && self.workload.owners.map_view()[(c2, o2)].slot == cp.write
                                    ==> c2 == task.0.0 && o2 == ow
                        }
                        _ => true,
                    }
                } by {
                    let cp = self.workload.copies.map_view()[task]@[ci2];
                    match cp.to {
                        Target::Slot { owner: ow } => {
                            assert forall|c2: ClientId, o2: OwnerId|
                                #![trigger self.workload.owners.map_view()[(c2, o2)]]
                                self.workload.owners.dom_spec().contains((c2, o2))
                                    && self.workload.owners.map_view()[(c2, o2)].slot == cp.write
                            implies c2 == task.0.0 && o2 == ow by {
                                if (c2, o2) == (client, owner) {
                                    assert(cp.write == block_id);
                                    let tidx = choose|ti: int|
                                        0 <= ti < self.workload.copies.keys_spec().len()
                                            && self.workload.copies.keys_spec()[ti] == task;
                                    self.workload.copies.lemma_wf_lens();
                                    self.workload.copies.lemma_map_view_at(tidx);
                                    lemma_seq_sum_at(
                                        self.workload.copies.vals_spec()[tidx]@,
                                        ci2,
                                        f_copy_slot_write_refs(block_id),
                                    );
                                    lemma_seq_sum_at(
                                        self.workload.copies.vals_spec(),
                                        tidx,
                                        f_copy_list_slot_write_refs(block_id),
                                    );
                                } else {
                                    assert(pre_owners_map.dom().contains((c2, o2)));
                                    assert(pre_owners_map[(c2, o2)].slot == cp.write);
                                }
                            };
                        }
                        _ => {}
                    }
                };
            };
            assert(owners_priv_valid_wf(self.workload.owners.vals_spec(), self.store.blocks@)) by {
                assert forall|oi: int, cls: int, j: int|
                    0 <= oi < self.workload.owners.vals_spec().len()
                        && 0 <= cls < (#[trigger] self.workload.owners.vals_spec()[oi]).tables@.len()
                        && 0 <= j < (#[trigger] self.workload.owners.vals_spec()[oi].tables@[cls])@.len()
                implies match (#[trigger] self.workload.owners.vals_spec()[oi].tables@[cls]@[j]).1 {
                    Held::Private(bid) => (bid as int) < self.store.blocks@.len()
                        && self.store.blocks@[bid as int].is_some()
                        && self.store.blocks@[bid as int].unwrap().valid.nonempty_spec(),
                    Held::Shared(_) => true,
                } by {
                    if oi < pre_owners.len() {
                        assert(self.workload.owners.vals_spec()[oi] == pre_owners[oi]);
                    } else {
                        assert(self.workload.owners.vals_spec()[oi] == ins_o);
                        assert(ins_o.tables@[cls]@.len() == 0);
                    }
                };
            };
        }
        match self.workload.numbers_find(queue) {
            Some(idx) => {
                let req_max = self.workload.numbers.val_at(idx).1;
                self.workload.numbers.set_val(idx, (owner.0, req_max));
            }
            None => {
                let _ = self.workload.numbers.insert(queue, (owner.0, 0));
            }
        }
        Ok(Some(Completion::Attached { slot }))
    }

    /// Holds `blocks` under every stamp of `after` that is not reached, then
    /// lets go of them: a block is reclaimed by the last reference (R3).
    fn retire(&mut self, client: ClientId, blocks: Vec<BlockId>, after: &Stamps)
        requires
            old(self).inv(),
            forall|b: BlockId| #[trigger] held_at(old(self)._ghost_held@, b) >= bid_seq_count(blocks@, b),
            forall|b: BlockId| #[trigger] held_at(old(self)._ghost_priv@, b) + bid_seq_count(blocks@, b)
                <= held_at(old(self)._ghost_held@, b),
            forall|b: BlockId| #[trigger] held_at(old(self)._ghost_commit@, b) + bid_seq_count(blocks@, b)
                <= held_at(old(self)._ghost_held@, b),
        ensures
            final(self).inv(),
            forall|b: BlockId| #[trigger] held_at(final(self)._ghost_held@, b) + bid_seq_count(blocks@, b)
                == held_at(old(self)._ghost_held@, b),
            final(self)._ghost_priv@ == old(self)._ghost_priv@,
            final(self)._ghost_commit@ == old(self)._ghost_commit@,
            keeps_outputs(*old(self), *final(self)),
            final(self).workload.now == old(self).workload.now,
            final(self).topology.regions@.len() == old(self).topology.regions@.len(),
    {
        let ghost start_gh = self._ghost_held@;
        let ghost start_gp = self._ghost_priv@;
        let ghost start_gc = self._ghost_commit@;
        let mut si: usize = 0;
        while si < after.len()
            invariant
                self.inv(),
                held_eq(self._ghost_held@, start_gh),
                self._ghost_priv@ == start_gp,
                self._ghost_commit@ == start_gc,
                keeps_outputs(*old(self), *self),
                self.workload.now == old(self).workload.now,
                self.topology.regions@.len() == old(self).topology.regions@.len(),
                0 <= si <= after@.len(),
                forall|b: BlockId| #[trigger] held_at(start_gh, b) >= bid_seq_count(blocks@, b),
                forall|b: BlockId| #[trigger] held_at(start_gp, b) + bid_seq_count(blocks@, b)
                    <= held_at(start_gh, b),
                forall|b: BlockId| #[trigger] held_at(start_gc, b) + bid_seq_count(blocks@, b)
                    <= held_at(start_gh, b),
            decreases after@.len() - si,
        {
            let group = after[si].0;
            let stamp = after[si].1;
            if let Some(gidx) = self.workload.groups_find(client, group) {
                if self.workload.groups.val_at(gidx).completed < stamp {
                    let ghost iter_gh = self._ghost_held@;
                    let mut bi: usize = 0;
                    while bi < blocks.len()
                        invariant
                            self.inv(),
                            self._ghost_priv@ == start_gp,
                            self._ghost_commit@ == start_gc,
                            keeps_outputs(*old(self), *self),
                            self.workload.now == old(self).workload.now,
                            self.topology.regions@.len() == old(self).topology.regions@.len(),
                            gidx < self.workload.groups.keys_spec().len(),
                            0 <= bi <= blocks@.len(),
                            forall|b: BlockId| #[trigger] held_at(self._ghost_held@, b)
                                == held_at(iter_gh, b) + bid_seq_count(blocks@.subrange(0, bi as int), b),
                            forall|b: BlockId| #[trigger] held_at(iter_gh, b) >= bid_seq_count(blocks@, b),
                            forall|b: BlockId| #[trigger] held_at(start_gp, b) <= held_at(iter_gh, b)
                                && held_at(start_gc, b) <= held_at(iter_gh, b),
                        decreases blocks@.len() - bi,
                    {
                        proof {
                            lemma_seq_sum_at(blocks@, bi as int, f_bid_count(blocks@[bi as int]));
                            assert(held_at(self._ghost_held@, blocks@[bi as int]) >= 1);
                            self.lemma_held_is_live(blocks@[bi as int]);
                        }
                        self.retain_block(blocks[bi]);
                        proof {
                            assert(blocks@.subrange(0, bi + 1).drop_last() =~= blocks@.subrange(0, bi as int));
                            assert(blocks@.subrange(0, bi + 1).last() == blocks@[bi as int]);
                            assert forall|b: BlockId| #[trigger] held_at(self._ghost_held@, b)
                                == held_at(iter_gh, b) + bid_seq_count(blocks@.subrange(0, bi + 1), b)
                            by {
                                lemma_seq_sum_push(blocks@.subrange(0, bi as int), blocks@[bi as int], f_bid_count(b));
                            };
                        }
                        bi = bi + 1;
                    }
                    proof {
                        assert(blocks@.subrange(0, blocks@.len() as int) =~= blocks@);
                    }
                    let cloned = crate::collections::copy_vec(&blocks);
                    let mut at: usize = 0;
                    let def_len = self.workload.groups.val_at(gidx).deferred.len();
                    while at < def_len && self.workload.groups.val_at(gidx).deferred[at].0 <= stamp
                        invariant
                            self.inv(),
                            self._ghost_priv@ == start_gp,
                            self._ghost_commit@ == start_gc,
                            keeps_outputs(*old(self), *self),
                            self.workload.now == old(self).workload.now,
                            self.topology.regions@.len() == old(self).topology.regions@.len(),
                            gidx < self.workload.groups.keys_spec().len(),
                            def_len == self.workload.groups.vals_spec()[gidx as int].deferred@.len(),
                            0 <= at <= def_len,
                            forall|b: BlockId| #[trigger] held_at(self._ghost_held@, b)
                                == held_at(iter_gh, b) + bid_seq_count(blocks@, b),
                        decreases def_len - at,
                    {
                        at = at + 1;
                    }
                    let ghost pre_groups = self.workload.groups.vals_spec();
                    let ghost pre_grp = pre_groups[gidx as int];
                    let ghost pre_gh = self._ghost_held@;
                    let mut grp = Group::new(0, 0, Vec::new());
                    self.workload.groups.swap_val(gidx, &mut grp);
                    let item = (stamp, Deferred::Release { blocks: cloned });
                    let ghost ins_item = item;
                    grp.deferred.insert(at, item);
                    let ghost new_grp = grp;
                    self.workload.groups.swap_val(gidx, &mut grp);
                    proof {
                        assert(self.workload.groups.vals_spec() =~= pre_groups.update(gidx as int, new_grp));
                        lemma_immutable_partners_wf_frame(self.topology.regions@, self.topology.regions@, pre_groups, self.workload.groups.vals_spec());
                        self._ghost_held = Ghost(held_map_sub(pre_gh, |b: BlockId| bid_seq_count(blocks@, b)));
                        assert forall|b: BlockId| #[trigger] block_refs_ok_fields(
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
                        ) by {
                            assert(block_refs_ok_fields(
                                self.store.blocks@,
                                pre_gh,
                                self.store.cache.vals_spec(),
                                self.workload.owners.vals_spec(),
                                pre_groups,
                                self.store.holds.vals_spec(),
                                self.handoffs.borrows.vals_spec(),
                                self.paging.placing.vals_spec(),
                                self.workload.copies.vals_spec(),
                                self.handoffs.imported_sources.vals_spec(),
                                b,
                            ));
                            assert(new_grp.deferred@ =~= pre_grp.deferred@.insert(at as int, ins_item));
                            lemma_seq_sum_insert(pre_grp.deferred@, at as int, ins_item, f_deferred_pair_refs(b));
                            assert(self.workload.groups.vals_spec() =~= pre_groups.update(gidx as int, new_grp));
                            lemma_seq_sum_update(pre_groups, gidx as int, new_grp, f_group_refs(b));
                        };
                        assert(roles_ok_fields(
                            self.store.cache.vals_spec(),
                            self.workload.owners.vals_spec(),
                            self.workload.groups.vals_spec(),
                            self.store.holds.vals_spec(),
                            self.workload.copies.vals_spec(),
                            self.handoffs.imported_sources.vals_spec(),
                            self._ghost_held@,
                            self._ghost_priv@,
                            self._ghost_commit@,
                        )) by {
                            assert forall|b: BlockId| #[trigger] block_roles_ok_fields(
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
                            ) by {
                                assert(block_roles_ok_fields(
                                    self.store.cache.vals_spec(),
                                    self.workload.owners.vals_spec(),
                                    pre_groups,
                                    self.store.holds.vals_spec(),
                                    self.workload.copies.vals_spec(),
                                    self.handoffs.imported_sources.vals_spec(),
                                    pre_gh,
                                    self._ghost_priv@,
                                    self._ghost_commit@,
                                    b,
                                ));
                                assert(new_grp.deferred@ =~= pre_grp.deferred@.insert(at as int, ins_item));
                                lemma_seq_sum_insert(pre_grp.deferred@, at as int, ins_item, f_deferred_pair_commit_refs(b));
                                assert(self.workload.groups.vals_spec() =~= pre_groups.update(gidx as int, new_grp));
                                lemma_seq_sum_update(pre_groups, gidx as int, new_grp, f_group_commit_refs(b));
                            };
                        };
                        assert(deferred_commits_wf(
                            self.workload.groups.vals_spec(),
                            self.workload.owners.vals_spec(),
                            self.workload.owners.map_view(),
                            self.store.blocks@,
                        )) by {
                            assert forall|gi2: int, di2: int|
                                0 <= gi2 < self.workload.groups.vals_spec().len()
                                    && 0 <= di2 < (#[trigger] self.workload.groups.vals_spec()[gi2]).deferred@.len()
                            implies deferred_item_wf(
                                self.workload.owners.vals_spec(),
                                self.workload.owners.map_view(),
                                self.store.blocks@,
                                (#[trigger] self.workload.groups.vals_spec()[gi2].deferred@[di2]).1,
                            ) by {
                                if gi2 == gidx as int {
                                    if di2 < at as int {
                                        assert(new_grp.deferred@[di2] == pre_grp.deferred@[di2]);
                                    } else if di2 == at as int {
                                        assert(new_grp.deferred@[di2] == ins_item);
                                    } else {
                                        assert(new_grp.deferred@[di2] == pre_grp.deferred@[di2 - 1]);
                                    }
                                } else {
                                    assert(self.workload.groups.vals_spec()[gi2] == pre_groups[gi2]);
                                }
                            };
                        };
                        assert(memories_indices_wf(self.workload.groups.vals_spec(), self.topology.regions@)) by {
                            assert forall|gi2: int| 0 <= gi2 < self.workload.groups.vals_spec().len() implies
                                (#[trigger] self.workload.groups.vals_spec()[gi2]).memory < 64
                            by {
                                if gi2 == gidx as int {
                                    assert(self.workload.groups.vals_spec()[gi2].memory == pre_groups[gi2].memory);
                                } else {
                                    assert(self.workload.groups.vals_spec()[gi2] == pre_groups[gi2]);
                                }
                            };
                        };
                    }
                }
            }
            si = si + 1;
        }
        let mut bi: usize = 0;
        while bi < blocks.len()
            invariant
                self.inv(),
                self._ghost_priv@ == start_gp,
                self._ghost_commit@ == start_gc,
                keeps_outputs(*old(self), *self),
                self.workload.now == old(self).workload.now,
                self.topology.regions@.len() == old(self).topology.regions@.len(),
                0 <= bi <= blocks@.len(),
                forall|b: BlockId| #[trigger] held_at(self._ghost_held@, b)
                    + bid_seq_count(blocks@.subrange(0, bi as int), b)
                    == held_at(start_gh, b),
                forall|b: BlockId| #[trigger] held_at(start_gh, b) >= bid_seq_count(blocks@, b),
                forall|b: BlockId| #[trigger] held_at(start_gp, b) + bid_seq_count(blocks@, b)
                    <= held_at(start_gh, b),
                forall|b: BlockId| #[trigger] held_at(start_gc, b) + bid_seq_count(blocks@, b)
                    <= held_at(start_gh, b),
            decreases blocks@.len() - bi,
        {
            proof {
                assert(blocks@ =~= blocks@.subrange(0, bi as int) + blocks@.subrange(bi as int, blocks@.len() as int));
                lemma_seq_sum_concat(
                    blocks@.subrange(0, bi as int),
                    blocks@.subrange(bi as int, blocks@.len() as int),
                    f_bid_count(blocks@[bi as int]),
                );
                lemma_bid_seq_count_suffix_step(blocks@, bi as int);
                assert(held_at(self._ghost_held@, blocks@[bi as int]) >= 1);
            }
            self.reclaim(blocks[bi]);
            proof {
                assert(blocks@.subrange(0, bi + 1).drop_last() =~= blocks@.subrange(0, bi as int));
                assert(blocks@.subrange(0, bi + 1).last() == blocks@[bi as int]);
                assert forall|b: BlockId| #[trigger] held_at(self._ghost_held@, b)
                    + bid_seq_count(blocks@.subrange(0, bi + 1), b)
                    == held_at(start_gh, b)
                by {
                    lemma_seq_sum_push(blocks@.subrange(0, bi as int), blocks@[bi as int], f_bid_count(b));
                };
            }
            bi = bi + 1;
        }
        proof {
            assert(blocks@.subrange(0, blocks@.len() as int) =~= blocks@);
        }
    }

    pub(crate) fn detach(&mut self, queue: QueueId, owner: OwnerId, after: &Stamps) -> Taken
        requires
            old(self).inv(),
        ensures
            final(self).inv(),
            held_eq(final(self)._ghost_held@, old(self)._ghost_held@),
            final(self)._ghost_priv@ == old(self)._ghost_priv@,
            final(self)._ghost_commit@ == old(self)._ghost_commit@,
            keeps_outputs(*old(self), *final(self)),
            final(self).workload.now == old(self).workload.now,
            final(self).topology.regions@.len() == old(self).topology.regions@.len(),
    {
        if self.workload.owners_find(queue.0, owner).is_none() {
            return Err(Cause::Owner);
        }
        if let Err(c) = self.workload.stamped(queue.0, after) {
            return Err(c);
        }
        self.orphan(queue.0, owner);
        self.close_follows_for(queue.0, owner);
        self.cancel_follows_of(queue.0, owner);
        let ghost pre_rem_gh = self._ghost_held@;
        proof {
            assert forall|b: BlockId| #[trigger] held_at(self._ghost_priv@, b) <= held_at(pre_rem_gh, b)
            by {
                assert(block_roles_ok_fields(
                    self.store.cache.vals_spec(),
                    self.workload.owners.vals_spec(),
                    self.workload.groups.vals_spec(),
                    self.store.holds.vals_spec(),
                    self.workload.copies.vals_spec(),
                    self.handoffs.imported_sources.vals_spec(),
                    pre_rem_gh,
                    self._ghost_priv@,
                    self._ghost_commit@,
                    b,
                ));
            };
            assert forall|b: BlockId| #[trigger] held_at(self._ghost_commit@, b) <= held_at(pre_rem_gh, b)
            by {
                assert(block_roles_ok_fields(
                    self.store.cache.vals_spec(),
                    self.workload.owners.vals_spec(),
                    self.workload.groups.vals_spec(),
                    self.store.holds.vals_spec(),
                    self.workload.copies.vals_spec(),
                    self.handoffs.imported_sources.vals_spec(),
                    pre_rem_gh,
                    self._ghost_priv@,
                    self._ghost_commit@,
                    b,
                ));
            };
        }
        // Only a session whose admission is closed can stop stepping when an owner goes: one
        // whose admission is open may attach another.
        let caps_before = if self.topology.admission_closed_contains(queue.0) {
            self.snapshot_region_caps_for_peer(queue.0)
        } else {
            Vec::new()
        };
        // A lent owner's `Detach` is its lender ending the lend: the lend, which holds nothing
        // of its own, ends with the owner, which goes first so that no owner outlives its lend
        // holding a host block. What still reads the owner's blocks keeps them (R9).
        let found = match self.owners_remove(queue.0, owner) {
            Some(f) => f,
            None => return Err(Cause::Owner),
        };
        let _ = self.lends_remove(queue.0, owner);
        let blocks = self.disown_owner(found);
        self.retire(queue.0, blocks, after);
        if caps_before.len() > 0 {
            self.notify_cap_lifted(&caps_before);
        }
        Ok(Some(Completion::Done))
    }

    /// The copies that write for an owner about to go write for a target
    /// that is gone: what they write is no longer private by them.
    pub(crate) fn orphan(&mut self, client: ClientId, owner: OwnerId)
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
            final(self).topology.sessions == old(self).topology.sessions,
            final(self).workload.groups == old(self).workload.groups,
            final(self).workload.owners == old(self).workload.owners,
            final(self).workload.copies == old(self).workload.copies,
            final(self).handoffs.borrows == old(self).handoffs.borrows,
            final(self).paging.placing == old(self).paging.placing,
            blocks_runs_monotone_free(old(self).store.blocks@, final(self).store.blocks@),
    {
        let mut writes: Vec<BlockId> = Vec::new();
        let mut ci: usize = 0;
        while ci < self.workload.copies.len()
            invariant
                self.inv(),
                self._ghost_held@ == old(self)._ghost_held@,
                self._ghost_priv@ == old(self)._ghost_priv@,
                self._ghost_commit@ == old(self)._ghost_commit@,
                keeps_outputs(*old(self), *self),
                0 <= ci <= self.workload.copies.keys_spec().len(),
            decreases self.workload.copies.keys_spec().len() - ci,
        {
            if self.workload.copies.key_at(ci).0.0 == client {
                let list = self.workload.copies.val_at(ci);
                let mut cj: usize = 0;
                while cj < list.len()
                    invariant
                        self.inv(),
                        self._ghost_held@ == old(self)._ghost_held@,
                        self._ghost_priv@ == old(self)._ghost_priv@,
                        self._ghost_commit@ == old(self)._ghost_commit@,
                        keeps_outputs(*old(self), *self),
                        0 <= cj <= list@.len(),
                    decreases list@.len() - cj,
                {
                    // A copy that writes for the owner holds its write as the owner's until it
                    // lands; with the owner gone it no longer does, and the write goes with the
                    // copy: a swap's host block too, whose lend ended before its copies landed.
                    let named = match list[cj].to {
                        Target::Owner { owner: target, .. }
                        | Target::Slot { owner: target }
                        | Target::Import { owner: target, .. }
                        | Target::Swap { owner: target, .. } => target.0 == owner.0,
                        _ => false,
                    };
                    if named && self.live(client, &list[cj]) {
                        writes.push(list[cj].write);
                    }
                    cj = cj + 1;
                }
            }
            ci = ci + 1;
        }
        let mut wi: usize = 0;
        while wi < writes.len()
            invariant
                self.inv(),
                self._ghost_held@ == old(self)._ghost_held@,
                self._ghost_priv@ == old(self)._ghost_priv@,
                self._ghost_commit@ == old(self)._ghost_commit@,
                keeps_outputs(*old(self), *self),
                self.workload.now == old(self).workload.now,
                self.topology.regions@ == old(self).topology.regions@,
                self.topology.sessions == old(self).topology.sessions,
                self.workload.groups == old(self).workload.groups,
                self.workload.owners == old(self).workload.owners,
                self.workload.copies == old(self).workload.copies,
                self.handoffs.borrows == old(self).handoffs.borrows,
                self.paging.placing == old(self).paging.placing,
                blocks_runs_monotone_free(old(self).store.blocks@, self.store.blocks@),
                0 <= wi <= writes@.len(),
            decreases writes@.len() - wi,
        {
            self.disown_block(writes[wi]);
            wi = wi + 1;
        }
    }

    fn pin_collect_blocks(
        &self,
        queue: QueueId,
        client: ClientId,
        group: GroupId,
        class: u8,
        keys: &[Key],
    ) -> (blocks: Vec<BlockId>)
        requires
            self.inv(),
        ensures
            blocks@.len() <= keys@.len(),
            forall|j: int| 0 <= j < blocks@.len() ==> block_seen_map(
                self.store.cache.map_view(),
                self.topology.sessions.map_view(),
                #[trigger] blocks@[j],
                client,
            ),
            forall|j: int| 0 <= j < blocks@.len() ==> {
                &&& (blocks@[j] as int) < self.store.blocks@.len()
                &&& self.store.blocks@[blocks@[j] as int].is_some()
                &&& seq_sum(self.store.cache.vals_spec(), f_entry_device_refs(blocks@[j])) == 1
                &&& !self.on_host_spec(blocks@[j])
            },
    {
        let mut blocks: Vec<BlockId> = Vec::new();
        let mut ki: usize = 0;
        while ki < keys.len()
            invariant
                self.inv(),
                0 <= ki <= keys@.len(),
                blocks@.len() == ki,
                forall|j: int| 0 <= j < blocks@.len() ==> block_seen_map(
                    self.store.cache.map_view(),
                    self.topology.sessions.map_view(),
                    #[trigger] blocks@[j],
                    client,
                ),
                forall|j: int| 0 <= j < blocks@.len() ==> {
                    &&& (blocks@[j] as int) < self.store.blocks@.len()
                    &&& self.store.blocks@[blocks@[j] as int].is_some()
                    &&& seq_sum(self.store.cache.vals_spec(), f_entry_device_refs(blocks@[j])) == 1
                    &&& !self.on_host_spec(blocks@[j])
                },
            decreases keys@.len() - ki,
        {
            // A page another queue pair's workers move is repointed in their tables alone, and a
            // block whose device pages extend past what `client` maps in a segmented device region
            // cannot be addressed by `client`: the pin stops short of that block, as at a key no
            // device copy serves. A step reads no block in host memory (P9).
            match self.usable(client, group, class, &keys[ki]) {
                Some(bid) => {
                    if self.moved_elsewhere(queue, bid)
                        || !self.block_within_client_mapped(client, bid)
                        || self.lies_on_host(bid)
                    {
                        break;
                    }
                    blocks.push(bid);
                    ki = ki + 1;
                }
                None => break,
            }
        }
        blocks
    }

    fn pin_count_host(
        &self,
        client: ClientId,
        group: GroupId,
        class: u8,
        keys: &[Key],
        start: usize,
    ) -> u32
        requires
            self.inv(),
            start <= keys@.len(),
    {
        let mut host: u32 = 0;
        let mut hi: usize = start;
        while hi < keys.len()
            invariant
                self.inv(),
                0 <= hi <= keys@.len(),
            decreases keys@.len() - hi,
        {
            let ok = match self.store.cache_get(&keys[hi]) {
                Some(entry) => match entry.host {
                    Some((hid, maker, _)) => {
                        self.topology.visible(maker, client) && self.loadable(client, group, class, hid)
                    }
                    None => false,
                },
                None => false,
            };
            if !ok {
                break;
            }
            host = sat_add_u32(host, 1);
            hi = hi + 1;
        }
        host
    }

    fn pin_retain_blocks(&mut self, blocks: &Vec<BlockId>) -> (stated: Vec<Vec<Page>>)
        requires
            old(self).inv(),
            forall|j: int| 0 <= j < blocks@.len() ==> {
                &&& (blocks@[j] as int) < old(self).store.blocks@.len()
                &&& old(self).store.blocks@[blocks@[j] as int].is_some()
                &&& seq_sum(old(self).store.cache.vals_spec(), f_entry_device_refs(blocks@[j])) == 1
            },
        ensures
            final(self).inv(),
            final(self)._ghost_priv@ == old(self)._ghost_priv@,
            final(self)._ghost_commit@ == old(self)._ghost_commit@,
            keeps_outputs(*old(self), *final(self)),
            final(self).workload.now == old(self).workload.now,
            final(self).topology.regions@.len() == old(self).topology.regions@.len(),
            final(self).topology.regions@ == old(self).topology.regions@,
            forall|b: BlockId| old(self).on_host_spec(b) == #[trigger] final(self).on_host_spec(b),
            final(self).handoffs.lends == old(self).handoffs.lends,
            final(self).workload.groups == old(self).workload.groups,
            final(self).workload.owners == old(self).workload.owners,
            final(self).store.cache == old(self).store.cache,
            final(self).topology.sessions == old(self).topology.sessions,
            final(self).handoffs.imported_sources == old(self).handoffs.imported_sources,
            final(self).store.blocks@.len() == old(self).store.blocks@.len(),
            forall|j: int| 0 <= j < blocks@.len() ==> {
                &&& (blocks@[j] as int) < final(self).store.blocks@.len()
                &&& final(self).store.blocks@[blocks@[j] as int].is_some()
                &&& seq_sum(final(self).store.cache.vals_spec(), f_entry_device_refs(blocks@[j])) == 1
            },
            forall|b: BlockId| #[trigger] held_at(final(self)._ghost_held@, b)
                == held_at(old(self)._ghost_held@, b) + bid_seq_count(blocks@, b),
    {
        let ghost start_gh = self._ghost_held@;
        let mut stated: Vec<Vec<Page>> = Vec::with_capacity(blocks.len());
        let mut bi: usize = 0;
        while bi < blocks.len()
            invariant
                self.inv(),
                self._ghost_priv@ == old(self)._ghost_priv@,
                self._ghost_commit@ == old(self)._ghost_commit@,
                keeps_outputs(*old(self), *self),
                self.workload.now == old(self).workload.now,
                self.topology.regions@.len() == old(self).topology.regions@.len(),
                self.workload.groups == old(self).workload.groups,
                self.workload.owners == old(self).workload.owners,
                self.store.cache == old(self).store.cache,
                self.topology.sessions == old(self).topology.sessions,
                self.handoffs.imported_sources == old(self).handoffs.imported_sources,
                self.store.blocks@.len() == old(self).store.blocks@.len(),
                self.topology.regions@ == old(self).topology.regions@,
                forall|b: BlockId| old(self).on_host_spec(b) == #[trigger] self.on_host_spec(b),
                self.handoffs.lends == old(self).handoffs.lends,
                forall|j: int| 0 <= j < blocks@.len() ==> {
                    &&& (blocks@[j] as int) < self.store.blocks@.len()
                    &&& self.store.blocks@[blocks@[j] as int].is_some()
                    &&& seq_sum(self.store.cache.vals_spec(), f_entry_device_refs(blocks@[j])) == 1
                },
                0 <= bi <= blocks@.len(),
                forall|b: BlockId| #[trigger] held_at(self._ghost_held@, b)
                    == held_at(start_gh, b) + bid_seq_count(blocks@.subrange(0, bi as int), b),
            decreases blocks@.len() - bi,
        {
            let bid = blocks[bi];
            stated.push(self.block_stated(bid));
            let ghost before = *self;
            self.retain_block(bid);
            proof {
                assert forall|b: BlockId| old(self).on_host_spec(b) == #[trigger] self.on_host_spec(b) by {
                    assert(before.on_host_spec(b) == self.on_host_spec(b));
                };
                assert(blocks@.subrange(0, bi + 1).drop_last() =~= blocks@.subrange(0, bi as int));
                assert(blocks@.subrange(0, bi + 1).last() == blocks@[bi as int]);
                assert forall|b: BlockId| #[trigger] held_at(self._ghost_held@, b)
                    == held_at(start_gh, b) + bid_seq_count(blocks@.subrange(0, bi + 1), b)
                by {
                    lemma_seq_sum_push(blocks@.subrange(0, bi as int), bid, f_bid_count(b));
                };
            }
            bi = bi + 1;
        }
        proof {
            assert(blocks@.subrange(0, blocks@.len() as int) =~= blocks@);
        }
        stated
    }

    fn pin_insert_table_entries(
        table: &mut Vec<(u32, Held)>,
        blocks: &Vec<BlockId>,
        at: u32,
        _pool_blocks: Ghost<Seq<Option<Block>>>,
    )
        requires
            table_sorted(old(table)@),
            blocks@.len() <= u32::MAX as int - at as int,
            forall|k: int|
                0 <= k < old(table)@.len()
                ==> !(at <= (#[trigger] old(table)@[k]).0
                    && old(table)@[k].0 < at + blocks@.len()),
            forall|k: int|
                0 <= k < old(table)@.len() ==> match (#[trigger] old(table)@[k]).1 {
                    Held::Private(bid) => (bid as int) < _pool_blocks@.len()
                        && _pool_blocks@[bid as int].is_some()
                        && _pool_blocks@[bid as int].unwrap().valid.nonempty_spec(),
                    Held::Shared(_) => true,
                },
        ensures
            table_sorted(final(table)@),
            forall|b: BlockId|
                owner_table_refs(final(table)@, b)
                    == owner_table_refs(old(table)@, b) + bid_seq_count(blocks@, b),
            forall|b: BlockId|
                owner_table_priv_refs(final(table)@, b)
                    == owner_table_priv_refs(old(table)@, b),
            forall|b: BlockId|
                owner_table_shared_refs(final(table)@, b)
                    == owner_table_shared_refs(old(table)@, b) + bid_seq_count(blocks@, b),
            forall|p: u32, bid: BlockId|
                table_lookup_spec(old(table)@, p) == Some(Held::Private(bid))
                    ==> table_lookup_spec(final(table)@, p) == Some(Held::Private(bid)),
            forall|p: u32| #[trigger] table_lookup_spec(final(table)@, p) == table_lookup_spec(old(table)@, p)
                || exists|j: int| 0 <= j < blocks@.len()
                    && table_lookup_spec(final(table)@, p) == Some(Held::Shared(#[trigger] blocks@[j])),
            forall|k: int|
                0 <= k < final(table)@.len() ==> match (#[trigger] final(table)@[k]).1 {
                    Held::Private(bid) => (bid as int) < _pool_blocks@.len()
                        && _pool_blocks@[bid as int].is_some()
                        && _pool_blocks@[bid as int].unwrap().valid.nonempty_spec(),
                    Held::Shared(_) => true,
                },
    {
        let ghost pre_tbl = table@;
        let mut pos_off: usize = 0;
        while pos_off < blocks.len()
            invariant
                0 <= pos_off <= blocks@.len(),
                blocks@.len() <= u32::MAX as int - at as int,
                table_sorted(table@),
                forall|k: int|
                    0 <= k < table@.len()
                    ==> !(at + pos_off <= (#[trigger] table@[k]).0
                        && table@[k].0 < at + blocks@.len()),
                forall|b: BlockId|
                    owner_table_refs(table@, b)
                        == owner_table_refs(pre_tbl, b) + bid_seq_count(blocks@.subrange(0, pos_off as int), b),
                forall|b: BlockId|
                    owner_table_priv_refs(table@, b)
                        == owner_table_priv_refs(pre_tbl, b),
                forall|b: BlockId|
                    owner_table_shared_refs(table@, b)
                        == owner_table_shared_refs(pre_tbl, b)
                            + bid_seq_count(blocks@.subrange(0, pos_off as int), b),
                forall|p: u32, bid: BlockId|
                    table_lookup_spec(pre_tbl, p) == Some(Held::Private(bid))
                        ==> table_lookup_spec(table@, p) == Some(Held::Private(bid)),
                forall|p: u32| #[trigger] table_lookup_spec(table@, p) == table_lookup_spec(pre_tbl, p)
                    || exists|j: int| 0 <= j < blocks@.len()
                        && table_lookup_spec(table@, p) == Some(Held::Shared(#[trigger] blocks@[j])),
                forall|k: int|
                    0 <= k < table@.len() ==> match (#[trigger] table@[k]).1 {
                        Held::Private(bid) => (bid as int) < _pool_blocks@.len()
                            && _pool_blocks@[bid as int].is_some()
                            && _pool_blocks@[bid as int].unwrap().valid.nonempty_spec(),
                        Held::Shared(_) => true,
                    },
            decreases blocks@.len() - pos_off,
        {
            if (pos_off as u64) <= (u32::MAX as u64) - (at as u64) {
                let pos = at + (pos_off as u32);
                let ghost before_t = table@;
                let bid_i = blocks[pos_off];
                let _prev_h = table_insert(table, pos, Held::Shared(bid_i));
                proof {
                    assert(!table_has_pos(before_t, pos));
                    assert(_prev_h.is_none());
                    let lo = choose|lo: int|
                        0 <= lo <= before_t.len()
                        && table@ =~= before_t.insert(lo, (pos, Held::Shared(bid_i)));
                    assert forall|k: int|
                        0 <= k < table@.len()
                        implies !(at + pos_off + 1 <= (#[trigger] table@[k]).0
                            && table@[k].0 < at + blocks@.len())
                    by {
                        if k == lo {
                            assert(table@[k].0 == pos);
                        } else if k < lo {
                            assert(table@[k] == before_t[k]);
                        } else {
                            assert(table@[k] == before_t[k - 1]);
                        }
                    };
                    assert forall|k: int|
                        0 <= k < table@.len()
                    implies match (#[trigger] table@[k]).1 {
                        Held::Private(bid) => (bid as int) < _pool_blocks@.len()
                            && _pool_blocks@[bid as int].is_some()
                            && _pool_blocks@[bid as int].unwrap().valid.nonempty_spec(),
                        Held::Shared(_) => true,
                    } by {
                        if k == lo {
                            assert(table@[k].1 == Held::Shared(bid_i));
                        } else if k < lo {
                            assert(table@[k] == before_t[k]);
                        } else {
                            assert(table@[k] == before_t[k - 1]);
                        }
                    };
                    assert forall|p: u32, bid: BlockId|
                        table_lookup_spec(pre_tbl, p) == Some(Held::Private(bid))
                    implies table_lookup_spec(table@, p) == Some(Held::Private(bid)) by {
                        assert(table_lookup_spec(before_t, p) == Some(Held::Private(bid)));
                        assert(p != pos);
                    };
                    assert forall|p: u32| #[trigger] table_lookup_spec(table@, p) == table_lookup_spec(pre_tbl, p)
                        || exists|j: int| 0 <= j < blocks@.len()
                            && table_lookup_spec(table@, p) == Some(Held::Shared(#[trigger] blocks@[j]))
                    by {
                        if p == pos {
                            assert(table_lookup_spec(table@, p) == Some(Held::Shared(blocks@[pos_off as int])));
                        } else {
                            assert(table_lookup_spec(table@, p) == table_lookup_spec(before_t, p));
                        }
                    };
                    assert(blocks@.subrange(0, pos_off + 1).drop_last() =~= blocks@.subrange(0, pos_off as int));
                    assert(blocks@.subrange(0, pos_off + 1).last() == bid_i);
                    assert forall|b: BlockId|
                        owner_table_refs(table@, b)
                            == owner_table_refs(pre_tbl, b) + bid_seq_count(blocks@.subrange(0, pos_off + 1), b)
                        && owner_table_shared_refs(table@, b)
                            == owner_table_shared_refs(pre_tbl, b) + bid_seq_count(blocks@.subrange(0, pos_off + 1), b)
                    by {
                        lemma_seq_sum_push(blocks@.subrange(0, pos_off as int), bid_i, f_bid_count(b));
                    };
                }
            }
            pos_off = pos_off + 1;
        }
        proof {
            assert(blocks@.subrange(0, blocks@.len() as int) =~= blocks@);
        }
    }

    #[verifier::spinoff_prover]
    proof fn lemma_pin_attach_refs(
        blocks_pool: Seq<Option<Block>>,
        cache_vals: Seq<Entry>,
        pre_owners: Seq<Owner>,
        new_owners: Seq<Owner>,
        groups_vals: Seq<Group>,
        holds_vals: Seq<Vec<BlockId>>,
        borrows_vals: Seq<Vec<BlockId>>,
        placing_vals: Seq<Placing>,
        copies_vals: Seq<Vec<Copy>>,
        imported_vals: Seq<BlockId>,
        pre_gh: spec_fn(BlockId) -> nat,
        new_gh: spec_fn(BlockId) -> nat,
        ghost_priv: spec_fn(BlockId) -> nat,
        ghost_commit: spec_fn(BlockId) -> nat,
        oidx: int,
        class: int,
        pre_owner: Owner,
        new_owner: Owner,
        blocks: Seq<BlockId>,
    )
        requires
            0 <= oidx < pre_owners.len(),
            pre_owners[oidx] == pre_owner,
            new_owners =~= pre_owners.update(oidx, new_owner),
            0 <= class < pre_owner.tables@.len(),
            new_owner.slot == pre_owner.slot,
            new_owner.tables@ =~= pre_owner.tables@.update(class, new_owner.tables@[class]),
            new_gh == held_map_sub(pre_gh, |b: BlockId| bid_seq_count(blocks, b)),
            forall|b: BlockId| #[trigger] held_at(pre_gh, b) >= bid_seq_count(blocks, b),
            forall|j: int| 0 <= j < blocks.len() ==>
                seq_sum(cache_vals, f_entry_device_refs(blocks[j])) == 1,
            forall|b: BlockId|
                owner_table_refs(new_owner.tables@[class]@, b)
                    == owner_table_refs(pre_owner.tables@[class]@, b) + bid_seq_count(blocks, b),
            forall|b: BlockId|
                owner_table_priv_refs(new_owner.tables@[class]@, b)
                    == owner_table_priv_refs(pre_owner.tables@[class]@, b),
            forall|b: BlockId|
                owner_table_shared_refs(new_owner.tables@[class]@, b)
                    == owner_table_shared_refs(pre_owner.tables@[class]@, b) + bid_seq_count(blocks, b),
            forall|b: BlockId| #[trigger] block_refs_ok_fields(
                blocks_pool, pre_gh, cache_vals, pre_owners, groups_vals,
                holds_vals, borrows_vals, placing_vals, copies_vals, imported_vals, b,
            ),
            roles_ok_fields(
                cache_vals, pre_owners, groups_vals, holds_vals, copies_vals,
                imported_vals, pre_gh, ghost_priv, ghost_commit,
            ),
        ensures
            forall|b: BlockId| #[trigger] block_refs_ok_fields(
                blocks_pool, new_gh, cache_vals, new_owners, groups_vals,
                holds_vals, borrows_vals, placing_vals, copies_vals, imported_vals, b,
            ),
            roles_ok_fields(
                cache_vals, new_owners, groups_vals, holds_vals, copies_vals,
                imported_vals, new_gh, ghost_priv, ghost_commit,
            ),
            forall|b: BlockId|
                seq_sum(new_owners, f_owner_priv_refs(b)) == seq_sum(pre_owners, f_owner_priv_refs(b)),
    {
        assert forall|b: BlockId| #[trigger] block_refs_ok_fields(
            blocks_pool, new_gh, cache_vals, new_owners, groups_vals,
            holds_vals, borrows_vals, placing_vals, copies_vals, imported_vals, b,
        ) by {
            assert(block_refs_ok_fields(
                blocks_pool, pre_gh, cache_vals, pre_owners, groups_vals,
                holds_vals, borrows_vals, placing_vals, copies_vals, imported_vals, b,
            ));
            lemma_seq_sum_update(pre_owner.tables@, class, new_owner.tables@[class], f_owner_table_refs(b));
            lemma_seq_sum_update(pre_owners, oidx, new_owner, f_owner_refs(b));
        };
        assert forall|b: BlockId|
            seq_sum(new_owners, f_owner_slot_refs(b)) == seq_sum(pre_owners, f_owner_slot_refs(b))
            && seq_sum(new_owners, f_owner_priv_refs(b)) == seq_sum(pre_owners, f_owner_priv_refs(b))
            && seq_sum(new_owners, f_owner_shared_refs(b)) == seq_sum(pre_owners, f_owner_shared_refs(b)) + bid_seq_count(blocks, b)
        by {
            lemma_seq_sum_update(pre_owners, oidx, new_owner, f_owner_slot_refs(b));
            lemma_seq_sum_update(pre_owner.tables@, class, new_owner.tables@[class], f_owner_table_priv_refs(b));
            lemma_seq_sum_update(pre_owners, oidx, new_owner, f_owner_priv_refs(b));
            lemma_seq_sum_update(pre_owner.tables@, class, new_owner.tables@[class], f_owner_table_shared_refs(b));
            lemma_seq_sum_update(pre_owners, oidx, new_owner, f_owner_shared_refs(b));
        };
        assert forall|b: BlockId| #[trigger] block_roles_ok_fields(
            cache_vals, new_owners, groups_vals, holds_vals, copies_vals,
            imported_vals, new_gh, ghost_priv, ghost_commit, b,
        ) by {
            assert(block_roles_ok_fields(
                cache_vals, pre_owners, groups_vals, holds_vals, copies_vals,
                imported_vals, pre_gh, ghost_priv, ghost_commit, b,
            ));
            if seq_sum(cache_vals, f_entry_device_refs(b)) != 1 {
                assert forall|j: int| 0 <= j < blocks.len() implies
                    f_bid_count(b)(#[trigger] blocks[j]) == 0
                by {};
                lemma_seq_sum_zero(blocks, f_bid_count(b));
            }
        };
    }

    #[verifier::spinoff_prover]
    proof fn lemma_pin_attach_visibility(
        pre_owners_map: Map<(ClientId, OwnerId), Owner>,
        new_owners_map: Map<(ClientId, OwnerId), Owner>,
        cache_map: Map<Key, Entry>,
        sessions_map: Map<ClientId, u64>,
        imported_keys: Seq<ImportSourceKey>,
        imported_vals: Seq<BlockId>,
        blocks_pool: Seq<Option<Block>>,
        cache_vals: Seq<Entry>,
        pre_owners: Seq<Owner>,
        groups_vals: Seq<Group>,
        holds_vals: Seq<Vec<BlockId>>,
        copies_vals: Seq<Vec<Copy>>,
        pre_gh: spec_fn(BlockId) -> nat,
        ghost_priv: spec_fn(BlockId) -> nat,
        ghost_commit: spec_fn(BlockId) -> nat,
        client: ClientId,
        owner: OwnerId,
        class: int,
        pre_owner: Owner,
        new_owner: Owner,
        blocks: Seq<BlockId>,
    )
        requires
            pre_owners_map.dom().contains((client, owner)),
            pre_owners_map[(client, owner)] == pre_owner,
            new_owners_map =~= pre_owners_map.insert((client, owner), new_owner),
            0 <= class < pre_owner.tables@.len(),
            new_owner.tables@ =~= pre_owner.tables@.update(class, new_owner.tables@[class]),
            forall|b: BlockId|
                owner_table_shared_refs(new_owner.tables@[class]@, b)
                    == owner_table_shared_refs(pre_owner.tables@[class]@, b) + bid_seq_count(blocks, b),
            forall|j: int| 0 <= j < blocks.len() ==> block_seen_map(
                cache_map, sessions_map, #[trigger] blocks[j], client,
            ),
            pins_visible_wf(pre_owners_map, cache_map, sessions_map),
            imported_sources_wf(imported_keys, imported_vals, blocks_pool, pre_owners_map, sessions_map),
            roles_ok_fields(
                cache_vals, pre_owners, groups_vals, holds_vals, copies_vals,
                imported_vals, pre_gh, ghost_priv, ghost_commit,
            ),
            forall|j: int| 0 <= j < blocks.len() ==>
                seq_sum(cache_vals, f_entry_device_refs(blocks[j])) == 1,
            forall|b: BlockId| #[trigger] held_at(pre_gh, b) >= bid_seq_count(blocks, b),
        ensures
            pins_visible_wf(new_owners_map, cache_map, sessions_map),
            imported_sources_wf(imported_keys, imported_vals, blocks_pool, new_owners_map, sessions_map),
    {
        let added = |b: BlockId| blocks.contains(b);
        assert forall|o: (ClientId, OwnerId), b: BlockId| #[trigger] owner_pins(new_owners_map, o, b)
            implies owner_pins(pre_owners_map, o, b) || (o.0 == client && added(b))
        by {
            if o == (client, owner) {
                lemma_seq_sum_update(
                    pre_owner.tables@,
                    class,
                    new_owner.tables@[class],
                    f_owner_table_shared_refs(b),
                );
                if !blocks.contains(b) {
                    assert forall|j: int| 0 <= j < blocks.len() implies
                        f_bid_count(b)(#[trigger] blocks[j]) == 0
                    by {};
                    lemma_seq_sum_zero(blocks, f_bid_count(b));
                }
            } else {
                assert(new_owners_map[o] == pre_owners_map[o]);
            }
        };
        assert forall|k: Key, d: int|
            cache_map.dom().contains(k) && 0 <= d < cache_map[k].device@.len()
                && added((#[trigger] cache_map[k].device@[d]).0)
        implies spec_visible_client(sessions_map, cache_map[k].device@[d].1, client)
        by {
            let j = choose|j: int| 0 <= j < blocks.len() && blocks[j] == cache_map[k].device@[d].0;
            assert(block_seen_map(cache_map, sessions_map, blocks[j], client));
        };
        lemma_pins_visible_owners(pre_owners_map, new_owners_map, cache_map, sessions_map, client, added);
        lemma_pin_imported_sources(
            imported_keys, imported_vals, blocks_pool, pre_owners_map, new_owners_map, sessions_map,
            cache_vals, pre_owners, groups_vals, holds_vals, copies_vals,
            pre_gh, ghost_priv, ghost_commit, blocks, client,
        );
    }

    #[verifier::spinoff_prover]
    pub(crate) fn pin(&mut self, queue: QueueId, owner: OwnerId, class: u8, at: u32, keys: &[Key]) -> Taken
        requires
            old(self).inv(),
        ensures
            final(self).inv(),
            held_eq(final(self)._ghost_held@, old(self)._ghost_held@),
            held_eq(final(self)._ghost_priv@, old(self)._ghost_priv@),
            final(self)._ghost_commit@ == old(self)._ghost_commit@,
            keeps_outputs(*old(self), *final(self)),
            final(self).workload.now == old(self).workload.now,
            final(self).topology.regions@.len() == old(self).topology.regions@.len(),
    {
        let client = queue.0;
        let group = match self.workload.settled(client, owner) {
            Ok(idx) => self.workload.owners.val_at(idx).group,
            Err(c) => return Err(c),
        };
        if let Err(c) = self.topology.class(client, class) {
            return Err(c);
        }
        let blocks = self.pin_collect_blocks(queue, client, group, class, keys);
        if blocks.len() > (u32::MAX as usize)
            || !self.free_positions(client, owner, class, at, blocks.len() as u32)
        {
            return Err(Cause::Position);
        }
        let host = self.pin_count_host(client, group, class, keys, blocks.len());
        let ghost pre_retain = *self;
        let stated = self.pin_retain_blocks(&blocks);
        proof {
            // Every pinned block lies on a device (P9).
            assert forall|j: int| 0 <= j < blocks@.len() implies !self.on_host_spec(#[trigger] blocks@[j]) by {
                assert(pre_retain.on_host_spec(blocks@[j]) == self.on_host_spec(blocks@[j]));
            };
        }

        if let Some(oidx) = self.workload.owners_find(client, owner) {
            proof {
                self.workload.owners.lemma_map_view_at(oidx as int);
            }
            let ghost pre_owners = self.workload.owners.vals_spec();
            let ghost pre_owners_map = self.workload.owners.map_view();
            let ghost pre_owner = pre_owners[oidx as int];
            let ghost pre_tbl = pre_owner.tables@[class as int]@;
            let ghost pre_gh = self._ghost_held@;
            let mut found = Owner {
                group,
                slot: 0,
                tables: Vec::new(),
                moving: false,
            };
            self.workload.owners.swap_val(oidx, &mut found);
            if (class as usize) < found.tables.len() {
                Self::pin_insert_table_entries(
                    &mut found.tables[class as usize],
                    &blocks,
                    at,
                    Ghost(self.store.blocks@),
                );
            }
            let ghost new_owner = found;
            self.workload.owners.swap_val(oidx, &mut found);
            proof {
                self.workload.owners.lemma_map_view_at(oidx as int);
                assert(self.workload.owners.map_view() =~= pre_owners_map.insert((client, owner), new_owner));
                assert(pre_owners_map[(client, owner)] == pre_owner);
                // Every pinned block lies on a device: each position names what it named or one
                // of them (P9).
                assert forall|p: u32| #[trigger] owner_names_host(new_owner, class as int, p, self.store.blocks@, self.topology.regions@)
                    implies owner_names_host(pre_owner, class as int, p, self.store.blocks@, self.topology.regions@)
                        || self.handoffs.lends.dom_spec().contains((client, owner))
                by {
                    if table_lookup_spec(new_owner.tables@[class as int]@, p) != table_lookup_spec(pre_tbl, p) {
                        let j = choose|j: int| 0 <= j < blocks@.len()
                            && table_lookup_spec(new_owner.tables@[class as int]@, p) == Some(Held::Shared(#[trigger] blocks@[j]));
                        assert(!self.on_host_spec(blocks@[j]));
                    }
                };
                lemma_host_blocks_lent_table(
                    pre_owners_map,
                    self.workload.owners.map_view(),
                    (client, owner),
                    new_owner,
                    class as int,
                    self.handoffs.lends.dom_spec(),
                    self.store.blocks@,
                    self.topology.regions@,
                );
            }
            proof {
                self.workload.owners.lemma_map_view_at(oidx as int);
                assert(self.workload.owners.map_view() =~= pre_owners_map.insert((client, owner), new_owner));
                assert(pre_owners_map[(client, owner)] == pre_owner);
                assert(new_owner.tables@ =~= pre_owner.tables@.update(class as int, new_owner.tables@[class as int]));
                assert(self.workload.owners.vals_spec() =~= pre_owners.update(oidx as int, new_owner));
                assert(owner_tables_wf(self.workload.owners.map_view())) by {
                    assert forall|ok: (ClientId, OwnerId), c: int|
                        self.workload.owners.map_view().dom().contains(ok)
                            && 0 <= c < (#[trigger] self.workload.owners.map_view()[ok].tables@).len()
                    implies table_sorted((#[trigger] self.workload.owners.map_view()[ok].tables@[c])@) by {
                        if ok != (client, owner) {
                            assert(self.workload.owners.map_view()[ok] == pre_owners_map[ok]);
                        }
                    };
                };
                self._ghost_held = Ghost(held_map_sub(pre_gh, |b: BlockId| bid_seq_count(blocks@, b)));
                Self::lemma_pin_attach_refs(
                    self.store.blocks@,
                    self.store.cache.vals_spec(),
                    pre_owners,
                    self.workload.owners.vals_spec(),
                    self.workload.groups.vals_spec(),
                    self.store.holds.vals_spec(),
                    self.handoffs.borrows.vals_spec(),
                    self.paging.placing.vals_spec(),
                    self.workload.copies.vals_spec(),
                    self.handoffs.imported_sources.vals_spec(),
                    pre_gh,
                    self._ghost_held@,
                    self._ghost_priv@,
                    self._ghost_commit@,
                    oidx as int,
                    class as int,
                    pre_owner,
                    new_owner,
                    blocks@,
                );
                assert(deferred_commits_wf(
                    self.workload.groups.vals_spec(),
                    self.workload.owners.vals_spec(),
                    self.workload.owners.map_view(),
                    self.store.blocks@,
                )) by {
                    assert forall|gi: int, di: int|
                        0 <= gi < self.workload.groups.vals_spec().len()
                            && 0 <= di < (#[trigger] self.workload.groups.vals_spec()[gi]).deferred@.len()
                    implies deferred_item_wf(
                        self.workload.owners.vals_spec(),
                        self.workload.owners.map_view(),
                        self.store.blocks@,
                        (#[trigger] self.workload.groups.vals_spec()[gi].deferred@[di]).1,
                    ) by {
                        let d = self.workload.groups.vals_spec()[gi].deferred@[di].1;
                        assert(deferred_item_wf(pre_owners, pre_owners_map, self.store.blocks@, d));
                    };
                };
                assert(slot_copies_wf(self.workload.copies.map_view(), self.workload.owners.map_view())) by {
                    assert forall|task: (QueueId, RequestId), ci: int|
                        self.workload.copies.dom_spec().contains(task)
                            && 0 <= ci < (#[trigger] self.workload.copies.map_view()[task])@.len()
                    implies {
                        let cp = (#[trigger] self.workload.copies.map_view()[task]@[ci]);
                        match cp.to {
                            Target::Slot { owner: ow } => {
                                &&& !cp.fill
                                &&& forall|c2: ClientId, o2: OwnerId|
                                    #![trigger self.workload.owners.map_view()[(c2, o2)]]
                                    self.workload.owners.dom_spec().contains((c2, o2))
                                        && self.workload.owners.map_view()[(c2, o2)].slot == cp.write
                                        ==> c2 == task.0.0 && o2 == ow
                            }
                            _ => true,
                        }
                    } by {
                        let cp = self.workload.copies.map_view()[task]@[ci];
                        match cp.to {
                            Target::Slot { owner: ow } => {
                                assert forall|c2: ClientId, o2: OwnerId|
                                    #![trigger self.workload.owners.map_view()[(c2, o2)]]
                                    self.workload.owners.dom_spec().contains((c2, o2))
                                        && self.workload.owners.map_view()[(c2, o2)].slot == cp.write
                                implies c2 == task.0.0 && o2 == ow by {
                                    assert(pre_owners_map[(c2, o2)].slot == cp.write);
                                };
                            }
                            _ => {}
                        }
                    };
                };
                assert(owners_priv_valid_wf(self.workload.owners.vals_spec(), self.store.blocks@)) by {
                    assert forall|oi: int, cls: int, j: int|
                        0 <= oi < self.workload.owners.vals_spec().len()
                            && 0 <= cls < (#[trigger] self.workload.owners.vals_spec()[oi]).tables@.len()
                            && 0 <= j < (#[trigger] self.workload.owners.vals_spec()[oi].tables@[cls])@.len()
                    implies match (#[trigger] self.workload.owners.vals_spec()[oi].tables@[cls]@[j]).1 {
                        Held::Private(bid) => (bid as int) < self.store.blocks@.len()
                            && self.store.blocks@[bid as int].is_some()
                            && self.store.blocks@[bid as int].unwrap().valid.nonempty_spec(),
                        Held::Shared(_) => true,
                    } by {
                        if oi != oidx as int {
                            assert(self.workload.owners.vals_spec()[oi] == pre_owners[oi]);
                        } else if cls != class as int {
                            assert(self.workload.owners.vals_spec()[oi].tables@[cls]@ == pre_owners[oi].tables@[cls]@);
                        }
                    };
                };
                Self::lemma_pin_attach_visibility(
                    pre_owners_map,
                    self.workload.owners.map_view(),
                    self.store.cache.map_view(),
                    self.topology.sessions.map_view(),
                    self.handoffs.imported_sources.keys_spec(),
                    self.handoffs.imported_sources.vals_spec(),
                    self.store.blocks@,
                    self.store.cache.vals_spec(),
                    pre_owners,
                    self.workload.groups.vals_spec(),
                    self.store.holds.vals_spec(),
                    self.workload.copies.vals_spec(),
                    pre_gh,
                    self._ghost_priv@,
                    self._ghost_commit@,
                    client,
                    owner,
                    class as int,
                    pre_owner,
                    new_owner,
                    blocks@,
                );
            }
        }

        // The queue pair's tables name the pinned blocks' pages from now on: a paged block is
        // moved by no allocator but its own lessee's, whose workers alone repoint tables.
        let mut pi: usize = 0;
        while pi < blocks.len()
            invariant
                self.inv(),
                held_eq(self._ghost_held@, old(self)._ghost_held@),
                held_eq(self._ghost_priv@, old(self)._ghost_priv@),
                self._ghost_commit@ == old(self)._ghost_commit@,
                keeps_outputs(*old(self), *self),
                self.workload.now == old(self).workload.now,
                self.topology.regions@.len() == old(self).topology.regions@.len(),
                0 <= pi <= blocks@.len(),
            decreases blocks@.len() - pi,
        {
            self.pin_pages(queue, blocks[pi]);
            pi = pi + 1;
        }

        Ok(Some(Completion::Pinned {
            blocks: stated,
            host,
        }))
    }

    /// Proves that removing a `Held::Private(b)` entry at `at2` from sorted table `pre_tbl` while
    /// keeping `owner_table_priv_refs(nt, b) == owner_table_priv_refs(pre_tbl, b)` implies `b`
    /// appeared at least twice in `pre_tbl` (contradicting unique private ownership).
    proof fn lemma_removed_priv_table_contradiction(
        pre_tbl: Seq<(u32, Held)>,
        nt: Seq<(u32, Held)>,
        at: u32,
        end: u32,
        at2: u32,
        b2: BlockId,
    )
        requires
            table_sorted(pre_tbl),
            table_sorted(nt),
            at <= at2 && at2 < end,
            table_lookup_spec(pre_tbl, at2) == Some(Held::Private(b2)),
            forall|p: u32|
                table_lookup_spec(nt, p)
                    == if at <= p && p < end { None } else { table_lookup_spec(pre_tbl, p) },
            owner_table_priv_refs(nt, b2) == owner_table_priv_refs(pre_tbl, b2),
        ensures
            owner_table_priv_refs(pre_tbl, b2) >= 2,
    {
        let j = choose|k: int| 0 <= k < pre_tbl.len() && (#[trigger] pre_tbl[k]).0 == at2;
        assert(pre_tbl[j].1 == Held::Private(b2));
        lemma_seq_sum_at(pre_tbl, j, f_held_priv_refs(b2));
        assert(table_lookup_spec(nt, at2).is_none());
        assert(owner_table_priv_refs(nt, b2) >= 1);
        if forall|m: int| 0 <= m < nt.len() ==> f_held_priv_refs(b2)(#[trigger] nt[m]) == 0 {
            lemma_seq_sum_zero(nt, f_held_priv_refs(b2));
        }
        let m = choose|m: int| 0 <= m < nt.len() && f_held_priv_refs(b2)(#[trigger] nt[m]) > 0;
        let p2 = nt[m].0;
        assert(table_lookup_spec(nt, p2) == Some(Held::Private(b2))) by {
            let m2 = choose|k: int| 0 <= k < nt.len() && (#[trigger] nt[k]).0 == p2;
            if m2 < m {
                assert(nt[m2].0 < nt[m].0);
            } else if m < m2 {
                assert(nt[m].0 < nt[m2].0);
            }
        };
        assert(p2 != at2);
        assert(table_lookup_spec(pre_tbl, p2) == Some(Held::Private(b2)));
        let j2 = choose|k: int| 0 <= k < pre_tbl.len() && (#[trigger] pre_tbl[k]).0 == p2;
        assert(pre_tbl[j2].1 == Held::Private(b2));
        assert(j2 != j);
        if j < j2 {
            crate::collections::lemma_seq_sum_two_at(pre_tbl, j, j2, f_held_priv_refs(b2));
        } else {
            crate::collections::lemma_seq_sum_two_at(pre_tbl, j2, j, f_held_priv_refs(b2));
        }
    }

    /// Removes positions `at..at + count` from `owner`'s table of `class` and transfers their
    /// block references into `ghost_held`, returning the removed entries.
    #[verifier::spinoff_prover]
    fn owner_table_remove_range(
        &mut self,
        oidx: usize,
        class: u8,
        at: u32,
        count: u32,
    ) -> (removed: Vec<Held>)
        requires
            old(self).inv(),
            oidx < old(self).workload.owners.keys_spec().len(),
            (class as usize) < old(self).workload.owners.vals_spec()[oidx as int].tables@.len(),
            count > 0,
            count <= u32::MAX - at,
        ensures
            final(self).inv(),
            final(self)._ghost_priv@ == old(self)._ghost_priv@,
            final(self)._ghost_commit@ == old(self)._ghost_commit@,
            forall|b: BlockId| #[trigger] held_at(final(self)._ghost_held@, b)
                == held_at(old(self)._ghost_held@, b)
                    + seq_sum(removed@, |h: Held| if h.block_id_spec() == b { 1nat } else { 0nat }),
            forall|b: BlockId| #[trigger] held_at(old(self)._ghost_priv@, b) <= held_at(old(self)._ghost_held@, b),
            forall|b: BlockId| #[trigger] held_at(old(self)._ghost_commit@, b) <= held_at(old(self)._ghost_held@, b),
            keeps_outputs(*old(self), *final(self)),
            final(self).workload.now == old(self).workload.now,
            final(self).topology.regions@.len() == old(self).topology.regions@.len(),
            final(self).workload.groups == old(self).workload.groups,
    {
        let end = at + count;
        let ghost pre_owners = self.workload.owners.vals_spec();
        let ghost pre_owners_map = self.workload.owners.map_view();
        let ghost pre_owner = pre_owners[oidx as int];
        let ghost pre_tbl = pre_owner.tables@[class as int]@;
        let ghost pre_gh = self._ghost_held@;
        let mut removed: Vec<Held> = Vec::with_capacity(count as usize);
        let mut found = Owner {
            group: GroupId(0),
            slot: 0,
            tables: Vec::new(),
            moving: false,
        };
        self.workload.owners.swap_val(oidx, &mut found);
        if (class as usize) < found.tables.len() {
            let mut pos = at;
            while pos < end
                invariant
                    (class as usize) < found.tables@.len(),
                    found.slot == pre_owner.slot,
                    found.tables@.len() == pre_owner.tables@.len(),
                    forall|c: int| 0 <= c < found.tables@.len() && c != class as int ==>
                        found.tables@[c] == pre_owner.tables@[c],
                    at <= pos <= end,
                    forall|c: int| 0 <= c < found.tables@.len() ==> table_sorted((#[trigger] found.tables@[c])@),
                    forall|b: BlockId|
                        owner_table_refs(pre_tbl, b)
                            == owner_table_refs(found.tables@[class as int]@, b)
                                + seq_sum(removed@, |h: Held| if h.block_id_spec() == b { 1nat } else { 0nat }),
                    forall|b: BlockId|
                        owner_table_priv_refs(pre_tbl, b)
                            == owner_table_priv_refs(found.tables@[class as int]@, b)
                                + seq_sum(removed@, |h: Held| match h { Held::Private(id) if id == b => 1nat, _ => 0nat }),
                    forall|b: BlockId|
                        owner_table_shared_refs(pre_tbl, b)
                            == owner_table_shared_refs(found.tables@[class as int]@, b)
                                + seq_sum(removed@, |h: Held| match h { Held::Shared(id) if id == b => 1nat, _ => 0nat }),
                    forall|p: u32|
                        table_lookup_spec(found.tables@[class as int]@, p)
                            == if at <= p && p < pos { None } else { table_lookup_spec(pre_tbl, p) },
                    forall|k: int|
                        0 <= k < found.tables@[class as int]@.len() ==> match (#[trigger] found.tables@[class as int]@[k]).1 {
                            Held::Private(bid) => (bid as int) < self.store.blocks@.len()
                                && self.store.blocks@[bid as int].is_some()
                                && self.store.blocks@[bid as int].unwrap().valid.nonempty_spec(),
                            Held::Shared(_) => true,
                        },
                decreases end - pos,
            {
                let ghost before_t = found.tables@[class as int]@;
                if let Some(held) = table_remove(&mut found.tables[class as usize], pos) {
                    let ghost pre_rem = removed@;
                    removed.push(held);
                    proof {
                        assert forall|b: BlockId|
                            owner_table_refs(pre_tbl, b)
                                == owner_table_refs(found.tables@[class as int]@, b)
                                    + seq_sum(removed@, |h: Held| if h.block_id_spec() == b { 1nat } else { 0nat })
                            && owner_table_priv_refs(pre_tbl, b)
                                == owner_table_priv_refs(found.tables@[class as int]@, b)
                                    + seq_sum(removed@, |h: Held| match h { Held::Private(id) if id == b => 1nat, _ => 0nat })
                            && owner_table_shared_refs(pre_tbl, b)
                                == owner_table_shared_refs(found.tables@[class as int]@, b)
                                    + seq_sum(removed@, |h: Held| match h { Held::Shared(id) if id == b => 1nat, _ => 0nat })
                        by {
                            lemma_seq_sum_push(
                                pre_rem,
                                held,
                                |h: Held| if h.block_id_spec() == b { 1nat } else { 0nat },
                            );
                            lemma_seq_sum_push(
                                pre_rem,
                                held,
                                |h: Held| match h { Held::Private(id) if id == b => 1nat, _ => 0nat },
                            );
                            lemma_seq_sum_push(
                                pre_rem,
                                held,
                                |h: Held| match h { Held::Shared(id) if id == b => 1nat, _ => 0nat },
                            );
                        };
                    }
                }
                proof {
                    assert forall|k: int|
                        0 <= k < found.tables@[class as int]@.len()
                    implies match (#[trigger] found.tables@[class as int]@[k]).1 {
                        Held::Private(bid) => (bid as int) < self.store.blocks@.len()
                            && self.store.blocks@[bid as int].is_some()
                            && self.store.blocks@[bid as int].unwrap().valid.nonempty_spec(),
                        Held::Shared(_) => true,
                    } by {
                        let cur_t = found.tables@[class as int]@;
                        let pair = cur_t[k];
                        assert(table_lookup_spec(cur_t, pair.0) == Some(pair.1)) by {
                            assert(table_sorted(cur_t));
                            let k2 = choose|m: int| 0 <= m < cur_t.len() && cur_t[m].0 == pair.0;
                            if k2 < k {
                                assert(cur_t[k2].0 < cur_t[k].0);
                            } else if k < k2 {
                                assert(cur_t[k].0 < cur_t[k2].0);
                            }
                        };
                        assert(pair.0 != pos);
                        assert(table_lookup_spec(before_t, pair.0) == Some(pair.1));
                        let bk = choose|m: int| 0 <= m < before_t.len() && (#[trigger] before_t[m]).0 == pair.0;
                        assert(0 <= bk < before_t.len() && before_t[bk].1 == pair.1);
                    };
                }
                pos = pos + 1;
            }
        }
        let ghost new_owner = found;
        self.workload.owners.swap_val(oidx, &mut found);
        proof {
            // Releasing positions names no block a position did not name (P9).
            let okey = self.workload.owners.keys_spec()[oidx as int];
            old(self).workload.owners.lemma_map_view_at(oidx as int);
            assert(pre_owners_map[okey] == pre_owner);
            assert(self.workload.owners.map_view() =~= pre_owners_map.insert(okey, new_owner));
            assert forall|o: (ClientId, OwnerId), c: int, p: u32|
                self.workload.owners.map_view().dom().contains(o)
                    && #[trigger] owner_names_host(self.workload.owners.map_view()[o], c, p, self.store.blocks@, self.topology.regions@)
                implies self.handoffs.lends.dom_spec().contains(o) || (
                    pre_owners_map.dom().contains(o)
                        && owner_names_host(pre_owners_map[o], c, p, self.store.blocks@, self.topology.regions@)
                        && (self.handoffs.lends.dom_spec().contains(o) ==> self.handoffs.lends.dom_spec().contains(o))
                )
            by {
                if o == okey {
                    if c != class as int {
                        assert(new_owner.tables@[c] == pre_owner.tables@[c]);
                    }
                }
            };
            lemma_host_blocks_lent(
                pre_owners_map,
                self.handoffs.lends.dom_spec(),
                self.store.blocks@,
                self.topology.regions@,
                self.workload.owners.map_view(),
                self.handoffs.lends.dom_spec(),
                self.store.blocks@,
                self.topology.regions@,
            );
        }
        proof {
            // Releasing positions only removes pins (P5).
            let okey = self.workload.owners.keys_spec()[oidx as int];
            let (client, owner) = okey;
            old(self).workload.owners.lemma_map_view_at(oidx as int);
            assert(pre_owners_map[okey] == pre_owner);
            assert(self.workload.owners.map_view() =~= pre_owners_map.insert(okey, new_owner));
            assert forall|b: BlockId| #[trigger] owner_shared_refs(new_owner, b) > 0
                implies owner_shared_refs(pre_owners_map[okey], b) > 0
            by {
                if (class as int) < pre_owner.tables@.len() {
                    assert(new_owner.tables@ =~= pre_owner.tables@.update(class as int, new_owner.tables@[class as int]));
                    lemma_seq_sum_update(
                        pre_owner.tables@,
                        class as int,
                        new_owner.tables@[class as int],
                        f_owner_table_shared_refs(b),
                    );
                } else {
                    assert(new_owner == pre_owner);
                }
            };
            lemma_pins_visible_owner_same(
                pre_owners_map,
                self.store.cache.map_view(),
                self.topology.sessions.map_view(),
                okey,
                new_owner,
            );
            lemma_imported_sources_owner_same(
                self.handoffs.imported_sources.keys_spec(),
                self.handoffs.imported_sources.vals_spec(),
                self.store.blocks@,
                pre_owners_map,
                self.topology.sessions.map_view(),
                okey,
                new_owner,
            );
            self._ghost_held = Ghost(held_map_add(
                pre_gh,
                |b: BlockId| seq_sum(removed@, |h: Held| if h.block_id_spec() == b { 1nat } else { 0nat }),
            ));
            assert forall|b: BlockId| #[trigger] block_refs_ok_fields(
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
            ) by {
                assert(block_refs_ok_fields(
                    self.store.blocks@,
                    pre_gh,
                    self.store.cache.vals_spec(),
                    pre_owners,
                    self.workload.groups.vals_spec(),
                    self.store.holds.vals_spec(),
                    self.handoffs.borrows.vals_spec(),
                    self.paging.placing.vals_spec(),
                    self.workload.copies.vals_spec(),
                    self.handoffs.imported_sources.vals_spec(),
                    b,
                ));
                assert(new_owner.tables@ =~= pre_owner.tables@.update(class as int, new_owner.tables@[class as int]));
                lemma_seq_sum_update(
                    pre_owner.tables@,
                    class as int,
                    new_owner.tables@[class as int],
                    f_owner_table_refs(b),
                );
                assert(self.workload.owners.vals_spec() =~= pre_owners.update(oidx as int, new_owner));
                lemma_seq_sum_update(pre_owners, oidx as int, new_owner, f_owner_refs(b));
            };
            assert forall|b: BlockId|
                seq_sum(self.workload.owners.vals_spec(), f_owner_slot_refs(b))
                    == seq_sum(pre_owners, f_owner_slot_refs(b))
                && seq_sum(self.workload.owners.vals_spec(), f_owner_priv_refs(b))
                    + seq_sum(removed@, |h: Held| match h { Held::Private(id) if id == b => 1nat, _ => 0nat })
                    == seq_sum(pre_owners, f_owner_priv_refs(b))
                && seq_sum(self.workload.owners.vals_spec(), f_owner_shared_refs(b))
                    + seq_sum(removed@, |h: Held| match h { Held::Shared(id) if id == b => 1nat, _ => 0nat })
                    == seq_sum(pre_owners, f_owner_shared_refs(b))
            by {
                assert(new_owner.tables@ =~= pre_owner.tables@.update(class as int, new_owner.tables@[class as int]));
                assert(self.workload.owners.vals_spec() =~= pre_owners.update(oidx as int, new_owner));
                lemma_seq_sum_update(pre_owners, oidx as int, new_owner, f_owner_slot_refs(b));
                lemma_seq_sum_update(
                    pre_owner.tables@,
                    class as int,
                    new_owner.tables@[class as int],
                    f_owner_table_priv_refs(b),
                );
                lemma_seq_sum_update(pre_owners, oidx as int, new_owner, f_owner_priv_refs(b));
                lemma_seq_sum_update(
                    pre_owner.tables@,
                    class as int,
                    new_owner.tables@[class as int],
                    f_owner_table_shared_refs(b),
                );
                lemma_seq_sum_update(pre_owners, oidx as int, new_owner, f_owner_shared_refs(b));
            };
            assert(roles_ok_fields(
                self.store.cache.vals_spec(),
                self.workload.owners.vals_spec(),
                self.workload.groups.vals_spec(),
                self.store.holds.vals_spec(),
                self.workload.copies.vals_spec(),
                self.handoffs.imported_sources.vals_spec(),
                self._ghost_held@,
                self._ghost_priv@,
                self._ghost_commit@,
            )) by {
                assert forall|b: BlockId| #[trigger] block_roles_ok_fields(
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
                ) by {
                    assert(block_roles_ok_fields(
                        self.store.cache.vals_spec(),
                        pre_owners,
                        self.workload.groups.vals_spec(),
                        self.store.holds.vals_spec(),
                        self.workload.copies.vals_spec(),
                        self.handoffs.imported_sources.vals_spec(),
                        pre_gh,
                        self._ghost_priv@,
                        self._ghost_commit@,
                        b,
                    ));
                };
            };
            assert(deferred_commits_wf(
                self.workload.groups.vals_spec(),
                self.workload.owners.vals_spec(),
                self.workload.owners.map_view(),
                self.store.blocks@,
            )) by {
                assert(self.workload.owners.map_view() =~= pre_owners_map.insert((client, owner), new_owner));
                assert(pre_owners_map[(client, owner)] == pre_owner) by {
                    old(self).workload.owners.lemma_map_view_at(oidx as int);
                };
                assert forall|gi: int, di: int|
                    0 <= gi < self.workload.groups.vals_spec().len()
                        && 0 <= di < (#[trigger] self.workload.groups.vals_spec()[gi]).deferred@.len()
                implies deferred_item_wf(
                    self.workload.owners.vals_spec(),
                    self.workload.owners.map_view(),
                    self.store.blocks@,
                    (#[trigger] self.workload.groups.vals_spec()[gi].deferred@[di]).1,
                ) by {
                    let d = self.workload.groups.vals_spec()[gi].deferred@[di].1;
                    assert(deferred_item_wf(pre_owners, pre_owners_map, self.store.blocks@, d));
                    match d {
                        Deferred::Commit { queue: dq, owner: oid, class: c2, at: at2, block: b2, .. }
                        | Deferred::Seal { queue: dq, owner: oid, class: c2, at: at2, block: b2, .. } => {
                            if seq_sum(self.workload.owners.vals_spec(), f_owner_priv_refs(b2)) > 0 {
                                assert(block_roles_ok_fields(
                                    self.store.cache.vals_spec(),
                                    pre_owners,
                                    self.workload.groups.vals_spec(),
                                    self.store.holds.vals_spec(),
                                    self.workload.copies.vals_spec(),
                                    self.handoffs.imported_sources.vals_spec(),
                                    pre_gh,
                                    self._ghost_priv@,
                                    self._ghost_commit@,
                                    b2,
                                ));
                                assert(seq_sum(pre_owners, f_owner_priv_refs(b2)) == 1);
                                assert(seq_sum(removed@, |h: Held| match h { Held::Private(id) if id == b2 => 1nat, _ => 0nat }) == 0);
                                if (dq.0, oid) == (client, owner) && c2 == class && at <= at2 && at2 < end {
                                    assert(table_lookup_spec(pre_tbl, at2) == Some(Held::Private(b2)));
                                    assert(owner_table_priv_refs(new_owner.tables@[class as int]@, b2) == owner_table_priv_refs(pre_tbl, b2));
                                    Self::lemma_removed_priv_table_contradiction(
                                        pre_tbl,
                                        new_owner.tables@[class as int]@,
                                        at,
                                        end,
                                        at2,
                                        b2,
                                    );
                                    lemma_seq_sum_at(pre_owner.tables@, class as int, f_owner_table_priv_refs(b2));
                                    lemma_seq_sum_at(pre_owners, oidx as int, f_owner_priv_refs(b2));
                                }
                            }
                        }
                        _ => {}
                    }
                };
            };
            lemma_slot_copies_wf_same_slot(
                self.workload.copies.map_view(),
                pre_owners_map,
                self.workload.owners.map_view(),
                okey,
                new_owner,
            );
            assert(owners_priv_valid_wf(self.workload.owners.vals_spec(), self.store.blocks@)) by {
                assert forall|oi: int, cls: int, j: int|
                    0 <= oi < self.workload.owners.vals_spec().len()
                        && 0 <= cls < (#[trigger] self.workload.owners.vals_spec()[oi]).tables@.len()
                        && 0 <= j < (#[trigger] self.workload.owners.vals_spec()[oi].tables@[cls])@.len()
                implies match (#[trigger] self.workload.owners.vals_spec()[oi].tables@[cls]@[j]).1 {
                    Held::Private(bid) => (bid as int) < self.store.blocks@.len()
                        && self.store.blocks@[bid as int].is_some()
                        && self.store.blocks@[bid as int].unwrap().valid.nonempty_spec(),
                    Held::Shared(_) => true,
                } by {
                    if oi != oidx as int {
                        assert(self.workload.owners.vals_spec()[oi] == pre_owners[oi]);
                    } else if cls != class as int {
                        assert(self.workload.owners.vals_spec()[oi].tables@[cls]@ == pre_owners[oi].tables@[cls]@);
                    }
                };
            };
            assert forall|b: BlockId| #[trigger] held_at(old(self)._ghost_priv@, b) <= held_at(pre_gh, b)
            by {
                assert(block_roles_ok_fields(
                    self.store.cache.vals_spec(),
                    pre_owners,
                    self.workload.groups.vals_spec(),
                    self.store.holds.vals_spec(),
                    self.workload.copies.vals_spec(),
                    self.handoffs.imported_sources.vals_spec(),
                    pre_gh,
                    old(self)._ghost_priv@,
                    old(self)._ghost_commit@,
                    b,
                ));
            };
            assert forall|b: BlockId| #[trigger] held_at(old(self)._ghost_commit@, b) <= held_at(pre_gh, b)
            by {
                assert(block_roles_ok_fields(
                    self.store.cache.vals_spec(),
                    pre_owners,
                    self.workload.groups.vals_spec(),
                    self.store.holds.vals_spec(),
                    self.workload.copies.vals_spec(),
                    self.handoffs.imported_sources.vals_spec(),
                    pre_gh,
                    old(self)._ghost_priv@,
                    old(self)._ghost_commit@,
                    b,
                ));
            };
        }
        removed
    }

    #[verifier::spinoff_prover]
    pub(crate) fn release(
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
            keeps_outputs(*old(self), *final(self)),
            final(self).workload.now == old(self).workload.now,
            final(self).topology.regions@.len() == old(self).topology.regions@.len(),
    {
        let client = queue.0;
        if let Err(c) = self.workload.settled(client, owner) {
            return Err(c);
        }
        if let Err(c) = self.topology.class(client, class) {
            return Err(c);
        }
        if let Err(c) = self.workload.stamped(client, after) {
            return Err(c);
        }
        if count == 0 || count > u32::MAX - at {
            return Err(Cause::Position);
        }
        let end = at + count;
        let oidx = match self.workload.owners_find(client, owner) {
            Some(i) => i,
            None => return Err(Cause::Owner),
        };
        if (class as usize) >= self.workload.owners.val_at(oidx).tables.len() {
            return Err(Cause::Position);
        }
        if table_count_in_range(
            self.workload.owners.val_at(oidx).tables[class as usize].as_slice(),
            at,
            end,
        ) != count
        {
            return Err(Cause::Position);
        }

        let ghost pre_gh = self._ghost_held@;
        let removed = self.owner_table_remove_range(oidx, class, at, count);

        let mut blocks: Vec<BlockId> = Vec::with_capacity(removed.len());
        let mut i: usize = 0;
        while i < removed.len()
            invariant
                self.inv(),
                self._ghost_priv@ == old(self)._ghost_priv@,
                self._ghost_commit@ == old(self)._ghost_commit@,
                forall|b: BlockId| #[trigger] held_at(self._ghost_held@, b)
                    == held_at(pre_gh, b)
                        + seq_sum(removed@, |h: Held| if h.block_id_spec() == b { 1nat } else { 0nat }),
                forall|b: BlockId| #[trigger] held_at(old(self)._ghost_priv@, b) <= held_at(pre_gh, b),
                forall|b: BlockId| #[trigger] held_at(old(self)._ghost_commit@, b) <= held_at(pre_gh, b),
                keeps_outputs(*old(self), *self),
                self.workload.now == old(self).workload.now,
                self.topology.regions@.len() == old(self).topology.regions@.len(),
                self.workload.groups == old(self).workload.groups,
                0 <= i <= removed@.len(),
                forall|b: BlockId|
                    bid_seq_count(blocks@, b)
                        == seq_sum(removed@.subrange(0, i as int), |h: Held| if h.block_id_spec() == b { 1nat } else { 0nat }),
            decreases removed@.len() - i,
        {
            let h = removed[i];
            let bid = h.block_id();
            if h.is_private() {
                self.disown_block(bid);
            }
            let ghost pre_blks = blocks@;
            blocks.push(bid);
            proof {
                assert(removed@.subrange(0, i as int).push(h) =~= removed@.subrange(0, i + 1));
                assert forall|b: BlockId|
                    bid_seq_count(blocks@, b)
                        == seq_sum(removed@.subrange(0, i + 1), |h: Held| if h.block_id_spec() == b { 1nat } else { 0nat })
                by {
                    assert(bid_seq_count(pre_blks, b)
                        == seq_sum(removed@.subrange(0, i as int), |h: Held| if h.block_id_spec() == b { 1nat } else { 0nat }));
                    lemma_seq_sum_push(pre_blks, bid, f_bid_count(b));
                    lemma_seq_sum_push(
                        removed@.subrange(0, i as int),
                        h,
                        |h: Held| if h.block_id_spec() == b { 1nat } else { 0nat },
                    );
                };
            }
            i = i + 1;
        }
        proof {
            assert(removed@.subrange(0, removed@.len() as int) =~= removed@);
        }
        self.retire(client, blocks, after);
        Ok(Some(Completion::Done))
    }


}

} // verus!
