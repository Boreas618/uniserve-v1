//! Registration: an implementation registered under `(interface, key)` on top of what the
//! path held, and the lemmas that keep the table well formed and its view exact.

// The registry's imports, types and specification views.
use super::*;

verus! {

impl<I> Registry<I> {
    /// Inserting the new interface `iface_b` with its one path at sorted index `ii` keeps the
    /// registry well formed.
    pub(super) proof fn lemma_register_new_iface_wf(
        pre: &Registry<I>,
        post: &Registry<I>,
        ii: int,
        iface_b: SpecPath,
        key_b: SpecPath,
        imp: I,
    )
        requires
            pre.wf(),
            !pre.sealed,
            pre.next_point < u64::MAX,
            0 <= ii <= pre.table@.len(),
            forall|k: int| 0 <= k < ii ==> bytes_lt_spec((#[trigger] pre.table@[k]).iface_bytes(), iface_b),
            ii < pre.table@.len() ==> bytes_lt_spec(iface_b, pre.table@[ii].iface_bytes()),
            post.sealed == pre.sealed,
            post.next_point == pre.next_point + 1,
            post.next_gen == pre.next_gen,
            post.table@.len() == pre.table@.len() + 1,
            forall|k: int| 0 <= k < ii ==> post.table@[k] == pre.table@[k],
            forall|k: int| ii < k < post.table@.len() ==> post.table@[k] == pre.table@[k - 1],
            post.table@[ii].iface_bytes() =~= iface_b,
            post.table@[ii].paths@.len() == 1,
            post.table@[ii].paths@[0].path_bytes() =~= key_b,
            post.table@[ii].paths@[0].stack@ =~= Seq::empty().push(imp),
            post.table@[ii].paths@[0].active == 0,
            !post.table@[ii].paths@[0].faulty,
            post.table@[ii].paths@[0].point@ == pre.next_point,
            post.table@[ii].paths@[0].impl_ids@.len() == 1,
            post.table@[ii].paths@[0].call_gens@ == Seq::<Generation>::empty(),
        ensures
            post.wf(),
    {
        hide(Registry::wf);
        hide(Registry::order_wf);
        hide(Registry::mount_wf);
        assert(post.order_wf()) by {
            reveal(Registry::wf);
            reveal(Registry::order_wf);
            assert(Self::paths_wf(post.table@[ii].paths@));
            assert forall|a: int, b: int| 0 <= a < b < post.table@.len() implies
                bytes_lt_spec((#[trigger] post.table@[a]).iface_bytes(), (#[trigger] post.table@[b]).iface_bytes())
            by {
                if a == ii {
                    if b == ii + 1 {
                        assert(post.table@[b] == pre.table@[ii]);
                    } else {
                        lemma_bytes_cmp_total_order(
                            iface_b,
                            pre.table@[ii].iface_bytes(),
                            pre.table@[b - 1].iface_bytes(),
                        );
                    }
                } else if b == ii {
                    assert(a < ii);
                } else if b < ii {
                    assert(post.table@[a] == pre.table@[a]);
                    assert(post.table@[b] == pre.table@[b]);
                } else if a > ii {
                    assert(post.table@[a] == pre.table@[a - 1]);
                    assert(post.table@[b] == pre.table@[b - 1]);
                } else {
                    assert(post.table@[a] == pre.table@[a]);
                    assert(post.table@[b] == pre.table@[b - 1]);
                }
            };
        };

        assert(post.mount_wf()) by {
            reveal(Registry::wf);
            reveal(Registry::mount_wf);
            assert forall|i: int, j: int|
                0 <= i < post.table@.len() && 0 <= j < post.table@[i].paths@.len()
                implies Self::entry_mount_wf(
                    #[trigger] post.table@[i].paths@[j],
                    post.sealed,
                    post.next_point,
                    post.next_gen,
                )
            by {
                if i != ii {
                    let oi = if i < ii { i } else { i - 1 };
                    assert(post.table@[i] == pre.table@[oi]);
                    assert(Self::entry_mount_wf(
                        pre.table@[oi].paths@[j],
                        pre.sealed,
                        pre.next_point,
                        pre.next_gen,
                    ));
                }
            };
            assert forall|i1: int, j1: int, i2: int, j2: int|
                0 <= i1 < post.table@.len() && 0 <= j1 < post.table@[i1].paths@.len()
                && 0 <= i2 < post.table@.len() && 0 <= j2 < post.table@[i2].paths@.len()
                && (i1 != i2 || j1 != j2)
                implies (#[trigger] post.table@[i1].paths@[j1]).point@
                    != (#[trigger] post.table@[i2].paths@[j2]).point@
            by {
                if i1 == ii {
                    assert(i2 != ii);
                    let oi2 = if i2 < ii { i2 } else { i2 - 1 };
                    assert(post.table@[i2] == pre.table@[oi2]);
                    assert(Self::entry_mount_wf(
                        pre.table@[oi2].paths@[j2],
                        pre.sealed,
                        pre.next_point,
                        pre.next_gen,
                    ));
                } else if i2 == ii {
                    let oi1 = if i1 < ii { i1 } else { i1 - 1 };
                    assert(post.table@[i1] == pre.table@[oi1]);
                    assert(Self::entry_mount_wf(
                        pre.table@[oi1].paths@[j1],
                        pre.sealed,
                        pre.next_point,
                        pre.next_gen,
                    ));
                } else {
                    let oi1 = if i1 < ii { i1 } else { i1 - 1 };
                    let oi2 = if i2 < ii { i2 } else { i2 - 1 };
                    assert(post.table@[i1] == pre.table@[oi1]);
                    assert(post.table@[i2] == pre.table@[oi2]);
                }
            };
            assert forall|i1: int, j1: int, i2: int, j2: int, k1: int, k2: int|
                0 <= i1 < post.table@.len() && 0 <= j1 < post.table@[i1].paths@.len()
                && 0 <= i2 < post.table@.len() && 0 <= j2 < post.table@[i2].paths@.len()
                && (i1 != i2 || j1 != j2)
                && 0 <= k1 < post.table@[i1].paths@[j1].call_gens@.len()
                && 0 <= k2 < post.table@[i2].paths@[j2].call_gens@.len()
                implies (#[trigger] post.table@[i1].paths@[j1].call_gens@[k1])
                    != (#[trigger] post.table@[i2].paths@[j2].call_gens@[k2])
            by {
                assert(i1 != ii && i2 != ii);
                let oi1 = if i1 < ii { i1 } else { i1 - 1 };
                let oi2 = if i2 < ii { i2 } else { i2 - 1 };
                assert(post.table@[i1] == pre.table@[oi1]);
                assert(post.table@[i2] == pre.table@[oi2]);
            };
        };
        assert(post.wf()) by {
            reveal(Registry::wf);
        };
    }

    /// Inserting the new interface `iface_b` with its one path at sorted index `ii` gives it the
    /// one-path table and leaves every other interface's table unchanged.
    ///
    /// `wf` of both registries is hidden: [`Self::lemma_view_interface_at`] supplies the tables
    /// at the indices named below, and the order of `pre` is revealed only to place `iface_b`
    /// below the entries after `ii`. Unfolded, the quadratic order quantifiers of both tables
    /// and of every path list instantiate against every table term of the query.
    pub(super) proof fn lemma_register_new_iface_view(
        pre: &Registry<I>,
        post: &Registry<I>,
        ii: int,
        iface_b: SpecPath,
        key_b: SpecPath,
        imp: I,
    )
        requires
            pre.wf(),
            0 <= ii <= pre.table@.len(),
            forall|k: int| 0 <= k < ii ==> bytes_lt_spec((#[trigger] pre.table@[k]).iface_bytes(), iface_b),
            ii < pre.table@.len() ==> bytes_lt_spec(iface_b, pre.table@[ii].iface_bytes()),
            post.sealed == pre.sealed,
            post.table@.len() == pre.table@.len() + 1,
            forall|k: int| 0 <= k < ii ==> post.table@[k] == pre.table@[k],
            forall|k: int| ii < k < post.table@.len() ==> post.table@[k] == pre.table@[k - 1],
            post.table@[ii].iface_bytes() =~= iface_b,
            post.table@[ii].paths@.len() == 1,
            post.table@[ii].paths@[0].path_bytes() =~= key_b,
            post.table@[ii].paths@[0].stack@ =~= Seq::empty().push(imp),
            post.wf(),
        ensures
            post.view_interface(iface_b) =~= Map::empty().insert(key_b, Seq::empty().push(imp)),
            pre.view_interface(iface_b) =~= Map::empty(),
            forall|other: SpecPath| !(other =~= iface_b) ==>
                post.view_interface(other) =~= pre.view_interface(other),
    {
        hide(Registry::wf);
        hide(Registry::order_wf);
        hide(Registry::mount_wf);
        post.lemma_view_interface_at(ii);
        assert forall|k: int| 0 <= k < pre.table@.len() implies
            !(pre.table@[k].iface_bytes() =~= iface_b)
        by {
            if k < ii {
                assert(bytes_lt_spec(pre.table@[k].iface_bytes(), iface_b));
                lemma_bytes_cmp_total_order(pre.table@[k].iface_bytes(), iface_b, iface_b);
            } else if k == ii {
                lemma_bytes_cmp_total_order(iface_b, pre.table@[k].iface_bytes(), pre.table@[k].iface_bytes());
            } else {
                assert(bytes_lt_spec(pre.table@[ii].iface_bytes(), pre.table@[k].iface_bytes())) by {
                    reveal(Registry::wf);
                    reveal(Registry::order_wf);
                };
                lemma_bytes_cmp_total_order(
                    iface_b,
                    pre.table@[ii].iface_bytes(),
                    pre.table@[k].iface_bytes(),
                );
                lemma_bytes_cmp_total_order(iface_b, pre.table@[k].iface_bytes(), pre.table@[k].iface_bytes());
            }
        };
        assert(pre.view_interface(iface_b) =~= Map::empty());
        assert(post.view_interface(iface_b) =~= Map::empty().insert(key_b, Seq::empty().push(imp)));
        assert forall|other: SpecPath| !(other =~= iface_b) implies
            post.view_interface(other) =~= pre.view_interface(other)
        by {
            if exists|k: int| 0 <= k < pre.table@.len() && pre.table@[k].iface_bytes() =~= other {
                let k = choose|k: int| 0 <= k < pre.table@.len() && pre.table@[k].iface_bytes() =~= other;
                let nk = if k < ii { k } else { k + 1 };
                pre.lemma_view_interface_at(k);
                post.lemma_view_interface_at(nk);
                assert(post.table@[nk] == pre.table@[k]);
            } else {
                assert forall|k: int| 0 <= k < post.table@.len() implies
                    !(post.table@[k].iface_bytes() =~= other)
                by {
                    if k < ii {
                        assert(post.table@[k] == pre.table@[k]);
                    } else if k > ii {
                        assert(post.table@[k] == pre.table@[k - 1]);
                    }
                };
            }
        };
    }

    pub(super) proof fn lemma_register_existing_path(
        pre: &Registry<I>,
        post: &Registry<I>,
        ii: int,
        pi: int,
        imp: I,
        imp_id: u64,
    )
        requires
            pre.wf(),
            !pre.sealed,
            0 <= ii < pre.table@.len(),
            0 <= pi < pre.table@[ii].paths@.len(),
            pre.table@[ii].paths@[pi].stack@.len() < u64::MAX,
            post.sealed == pre.sealed,
            post.next_point == pre.next_point,
            post.next_gen == pre.next_gen,
            post.table@.len() == pre.table@.len(),
            forall|k: int| 0 <= k < pre.table@.len() && k != ii ==> post.table@[k] == pre.table@[k],
            post.table@[ii].interface == pre.table@[ii].interface,
            post.table@[ii].paths@.len() == pre.table@[ii].paths@.len(),
            forall|k: int| 0 <= k < pre.table@[ii].paths@.len() && k != pi ==>
                post.table@[ii].paths@[k] == pre.table@[ii].paths@[k],
            post.table@[ii].paths@[pi].path == pre.table@[ii].paths@[pi].path,
            post.table@[ii].paths@[pi].stack@ == pre.table@[ii].paths@[pi].stack@.push(imp),
            post.table@[ii].paths@[pi].active == pre.table@[ii].paths@[pi].active,
            post.table@[ii].paths@[pi].faulty == pre.table@[ii].paths@[pi].faulty,
            post.table@[ii].paths@[pi].point == pre.table@[ii].paths@[pi].point,
            post.table@[ii].paths@[pi].impl_ids@ == pre.table@[ii].paths@[pi].impl_ids@.push(imp_id),
            post.table@[ii].paths@[pi].call_gens == pre.table@[ii].paths@[pi].call_gens,
        ensures
            post.wf(),
            ({
                let iface_b = pre.table@[ii].iface_bytes();
                let key_b = pre.table@[ii].paths@[pi].path_bytes();
                let old_t = pre.view_interface(iface_b);
                &&& old_t.dom().contains(key_b)
                &&& post.view_interface(iface_b) =~= old_t.insert(key_b, old_t[key_b].push(imp))
                &&& forall|other: SpecPath| !(other =~= iface_b) ==>
                    post.view_interface(other) =~= pre.view_interface(other)
            }),
    {
        hide(Registry::wf);
        hide(Registry::order_wf);
        hide(Registry::mount_wf);
        assert(post.order_wf()) by {
            reveal(Registry::wf);
            reveal(Registry::order_wf);
            assert forall|a: int, b: int| 0 <= a < b < post.table@[ii].paths@.len() implies
                bytes_lt_spec(
                    (#[trigger] post.table@[ii].paths@[a]).path_bytes(),
                    (#[trigger] post.table@[ii].paths@[b]).path_bytes(),
                )
            by {
                assert(post.table@[ii].paths@[a].path_bytes() == pre.table@[ii].paths@[a].path_bytes());
                assert(post.table@[ii].paths@[b].path_bytes() == pre.table@[ii].paths@[b].path_bytes());
            };
            assert(Self::paths_wf(post.table@[ii].paths@));
            assert forall|a: int, b: int| 0 <= a < b < post.table@.len() implies
                bytes_lt_spec((#[trigger] post.table@[a]).iface_bytes(), (#[trigger] post.table@[b]).iface_bytes())
            by {
                assert(post.table@[a].iface_bytes() == pre.table@[a].iface_bytes());
                assert(post.table@[b].iface_bytes() == pre.table@[b].iface_bytes());
            };
        };

        assert(post.mount_wf()) by {
            reveal(Registry::wf);
            reveal(Registry::mount_wf);
            assert(Self::entry_mount_wf(
                pre.table@[ii].paths@[pi],
                pre.sealed,
                pre.next_point,
                pre.next_gen,
            ));
            assert(Self::entry_mount_wf(
                post.table@[ii].paths@[pi],
                post.sealed,
                post.next_point,
                post.next_gen,
            ));
            assert forall|i: int, j: int|
                0 <= i < post.table@.len() && 0 <= j < post.table@[i].paths@.len()
                implies Self::entry_mount_wf(
                    #[trigger] post.table@[i].paths@[j],
                    post.sealed,
                    post.next_point,
                    post.next_gen,
                )
            by {
                if i != ii || j != pi {
                    assert(post.table@[i].paths@[j] == pre.table@[i].paths@[j]);
                }
            };
            assert forall|i1: int, j1: int, i2: int, j2: int|
                0 <= i1 < post.table@.len() && 0 <= j1 < post.table@[i1].paths@.len()
                && 0 <= i2 < post.table@.len() && 0 <= j2 < post.table@[i2].paths@.len()
                && (i1 != i2 || j1 != j2)
                implies (#[trigger] post.table@[i1].paths@[j1]).point@
                    != (#[trigger] post.table@[i2].paths@[j2]).point@
            by {
                assert(post.table@[i1].paths@[j1].point@ == pre.table@[i1].paths@[j1].point@);
                assert(post.table@[i2].paths@[j2].point@ == pre.table@[i2].paths@[j2].point@);
            };
            assert forall|i1: int, j1: int, i2: int, j2: int, k1: int, k2: int|
                0 <= i1 < post.table@.len() && 0 <= j1 < post.table@[i1].paths@.len()
                && 0 <= i2 < post.table@.len() && 0 <= j2 < post.table@[i2].paths@.len()
                && (i1 != i2 || j1 != j2)
                && 0 <= k1 < post.table@[i1].paths@[j1].call_gens@.len()
                && 0 <= k2 < post.table@[i2].paths@[j2].call_gens@.len()
                implies (#[trigger] post.table@[i1].paths@[j1].call_gens@[k1])
                    != (#[trigger] post.table@[i2].paths@[j2].call_gens@[k2])
            by {
                assert(post.table@[i1].paths@[j1].call_gens@ == pre.table@[i1].paths@[j1].call_gens@);
                assert(post.table@[i2].paths@[j2].call_gens@ == pre.table@[i2].paths@[j2].call_gens@);
            };
        };

        assert(post.wf()) by {
            reveal(Registry::wf);
        };
        pre.lemma_view_interface_at(ii);
        post.lemma_view_interface_at(ii);
        let iface_b = pre.table@[ii].iface_bytes();
        let key_b = pre.table@[ii].paths@[pi].path_bytes();
        let old_t = pre.view_interface(iface_b);
        let new_t = post.view_interface(iface_b);
        assert(old_t.dom().contains(key_b));
        assert(new_t =~= old_t.insert(key_b, old_t[key_b].push(imp)));
        Self::lemma_other_ifaces_same_slot(pre, post, ii);
    }

    pub(super) proof fn lemma_other_ifaces_same_slot(
        pre: &Registry<I>,
        post: &Registry<I>,
        ii: int,
    )
        requires
            pre.wf(),
            post.wf(),
            0 <= ii < pre.table@.len(),
            post.table@.len() == pre.table@.len(),
            post.table@[ii].interface == pre.table@[ii].interface,
            forall|k: int| 0 <= k < pre.table@.len() && k != ii ==> post.table@[k] == pre.table@[k],
        ensures
            forall|other: SpecPath| !(other =~= pre.table@[ii].iface_bytes()) ==>
                post.view_interface(other) =~= pre.view_interface(other),
    {
        let iface_b = pre.table@[ii].iface_bytes();
        assert forall|other: SpecPath| !(other =~= iface_b) implies
            post.view_interface(other) =~= pre.view_interface(other)
        by {
            if exists|k: int| 0 <= k < pre.table@.len() && pre.table@[k].iface_bytes() =~= other {
                let k = choose|k: int| 0 <= k < pre.table@.len() && pre.table@[k].iface_bytes() =~= other;
                assert(k != ii);
                pre.lemma_view_interface_at(k);
                post.lemma_view_interface_at(k);
                assert(post.table@[k] == pre.table@[k]);
            } else {
                assert forall|k: int| 0 <= k < post.table@.len() implies
                    !(post.table@[k].iface_bytes() =~= other)
                by {
                    if k != ii {
                        assert(post.table@[k] == pre.table@[k]);
                    }
                };
            }
        };
    }

    pub(super) proof fn lemma_register_new_path_wf(
        pre: &Registry<I>,
        post: &Registry<I>,
        ii: int,
        pi: int,
        key_b: SpecPath,
        imp: I,
    )
        requires
            pre.wf(),
            !pre.sealed,
            pre.next_point < u64::MAX,
            0 <= ii < pre.table@.len(),
            0 <= pi <= pre.table@[ii].paths@.len(),
            forall|k: int| 0 <= k < pi ==>
                bytes_lt_spec((#[trigger] pre.table@[ii].paths@[k]).path_bytes(), key_b),
            pi < pre.table@[ii].paths@.len() ==>
                bytes_lt_spec(key_b, pre.table@[ii].paths@[pi].path_bytes()),
            post.sealed == pre.sealed,
            post.next_point == pre.next_point + 1,
            post.next_gen == pre.next_gen,
            post.table@.len() == pre.table@.len(),
            forall|k: int| 0 <= k < pre.table@.len() && k != ii ==> post.table@[k] == pre.table@[k],
            post.table@[ii].interface == pre.table@[ii].interface,
            post.table@[ii].paths@.len() == pre.table@[ii].paths@.len() + 1,
            forall|k: int| 0 <= k < pi ==> post.table@[ii].paths@[k] == pre.table@[ii].paths@[k],
            forall|k: int| pi < k < post.table@[ii].paths@.len() ==>
                post.table@[ii].paths@[k] == pre.table@[ii].paths@[k - 1],
            post.table@[ii].paths@[pi].path_bytes() =~= key_b,
            post.table@[ii].paths@[pi].stack@ =~= Seq::empty().push(imp),
            post.table@[ii].paths@[pi].active == 0,
            !post.table@[ii].paths@[pi].faulty,
            post.table@[ii].paths@[pi].point@ == pre.next_point,
            post.table@[ii].paths@[pi].impl_ids@.len() == 1,
            post.table@[ii].paths@[pi].call_gens@ == Seq::<Generation>::empty(),
        ensures
            post.wf(),
            forall|k: int| 0 <= k < pre.table@[ii].paths@.len() ==>
                !(pre.table@[ii].paths@[k].path_bytes() =~= key_b),
    {
        hide(Registry::wf);
        hide(Registry::order_wf);
        hide(Registry::mount_wf);
        let old_ps = pre.table@[ii].paths@;
        let new_ps = post.table@[ii].paths@;
        assert(post.order_wf()) by {
            reveal(Registry::wf);
            reveal(Registry::order_wf);
            assert forall|a: int, b: int| 0 <= a < b < new_ps.len() implies
                bytes_lt_spec((#[trigger] new_ps[a]).path_bytes(), (#[trigger] new_ps[b]).path_bytes())
            by {
                if a == pi {
                    if b == pi + 1 {
                        assert(new_ps[b] == old_ps[pi]);
                    } else {
                        lemma_bytes_cmp_total_order(
                            key_b,
                            old_ps[pi].path_bytes(),
                            old_ps[b - 1].path_bytes(),
                        );
                    }
                } else if b == pi {
                    assert(a < pi);
                } else if b < pi {
                    assert(new_ps[a] == old_ps[a]);
                    assert(new_ps[b] == old_ps[b]);
                } else if a > pi {
                    assert(new_ps[a] == old_ps[a - 1]);
                    assert(new_ps[b] == old_ps[b - 1]);
                } else {
                    assert(new_ps[a] == old_ps[a]);
                    assert(new_ps[b] == old_ps[b - 1]);
                }
            };
            assert(Self::paths_wf(new_ps));
            assert forall|a: int, b: int| 0 <= a < b < post.table@.len() implies
                bytes_lt_spec((#[trigger] post.table@[a]).iface_bytes(), (#[trigger] post.table@[b]).iface_bytes())
            by {
                assert(post.table@[a].iface_bytes() == pre.table@[a].iface_bytes());
                assert(post.table@[b].iface_bytes() == pre.table@[b].iface_bytes());
            };
        };

        assert(post.mount_wf()) by {
            reveal(Registry::wf);
            reveal(Registry::mount_wf);
            assert forall|i: int, j: int|
                0 <= i < post.table@.len() && 0 <= j < post.table@[i].paths@.len()
                implies Self::entry_mount_wf(
                    #[trigger] post.table@[i].paths@[j],
                    post.sealed,
                    post.next_point,
                    post.next_gen,
                )
            by {
                if i == ii {
                    if j != pi {
                        let oj = if j < pi { j } else { j - 1 };
                        assert(post.table@[ii].paths@[j] == pre.table@[ii].paths@[oj]);
                        assert(Self::entry_mount_wf(
                            pre.table@[ii].paths@[oj],
                            pre.sealed,
                            pre.next_point,
                            pre.next_gen,
                        ));
                    }
                } else {
                    assert(post.table@[i] == pre.table@[i]);
                    assert(Self::entry_mount_wf(
                        pre.table@[i].paths@[j],
                        pre.sealed,
                        pre.next_point,
                        pre.next_gen,
                    ));
                }
            };
            assert forall|i1: int, j1: int, i2: int, j2: int|
                0 <= i1 < post.table@.len() && 0 <= j1 < post.table@[i1].paths@.len()
                && 0 <= i2 < post.table@.len() && 0 <= j2 < post.table@[i2].paths@.len()
                && (i1 != i2 || j1 != j2)
                implies (#[trigger] post.table@[i1].paths@[j1]).point@
                    != (#[trigger] post.table@[i2].paths@[j2]).point@
            by {
                if i1 == ii && j1 == pi {
                    if i2 == ii {
                        let oj2 = if j2 < pi { j2 } else { j2 - 1 };
                        assert(post.table@[ii].paths@[j2] == pre.table@[ii].paths@[oj2]);
                        assert(Self::entry_mount_wf(
                            pre.table@[ii].paths@[oj2],
                            pre.sealed,
                            pre.next_point,
                            pre.next_gen,
                        ));
                    } else {
                        assert(post.table@[i2] == pre.table@[i2]);
                        assert(Self::entry_mount_wf(
                            pre.table@[i2].paths@[j2],
                            pre.sealed,
                            pre.next_point,
                            pre.next_gen,
                        ));
                    }
                } else if i2 == ii && j2 == pi {
                    if i1 == ii {
                        let oj1 = if j1 < pi { j1 } else { j1 - 1 };
                        assert(post.table@[ii].paths@[j1] == pre.table@[ii].paths@[oj1]);
                        assert(Self::entry_mount_wf(
                            pre.table@[ii].paths@[oj1],
                            pre.sealed,
                            pre.next_point,
                            pre.next_gen,
                        ));
                    } else {
                        assert(post.table@[i1] == pre.table@[i1]);
                        assert(Self::entry_mount_wf(
                            pre.table@[i1].paths@[j1],
                            pre.sealed,
                            pre.next_point,
                            pre.next_gen,
                        ));
                    }
                } else {
                    let oj1 = if i1 == ii && j1 > pi { j1 - 1 } else { j1 };
                    let oj2 = if i2 == ii && j2 > pi { j2 - 1 } else { j2 };
                    assert(post.table@[i1].paths@[j1] == pre.table@[i1].paths@[oj1]);
                    assert(post.table@[i2].paths@[j2] == pre.table@[i2].paths@[oj2]);
                }
            };
            assert forall|i1: int, j1: int, i2: int, j2: int, k1: int, k2: int|
                0 <= i1 < post.table@.len() && 0 <= j1 < post.table@[i1].paths@.len()
                && 0 <= i2 < post.table@.len() && 0 <= j2 < post.table@[i2].paths@.len()
                && (i1 != i2 || j1 != j2)
                && 0 <= k1 < post.table@[i1].paths@[j1].call_gens@.len()
                && 0 <= k2 < post.table@[i2].paths@[j2].call_gens@.len()
                implies (#[trigger] post.table@[i1].paths@[j1].call_gens@[k1])
                    != (#[trigger] post.table@[i2].paths@[j2].call_gens@[k2])
            by {
                assert(!(i1 == ii && j1 == pi));
                assert(!(i2 == ii && j2 == pi));
                let oj1 = if i1 == ii && j1 > pi { j1 - 1 } else { j1 };
                let oj2 = if i2 == ii && j2 > pi { j2 - 1 } else { j2 };
                assert(post.table@[i1].paths@[j1] == pre.table@[i1].paths@[oj1]);
                assert(post.table@[i2].paths@[j2] == pre.table@[i2].paths@[oj2]);
            };
        };

        assert(post.wf()) by {
            reveal(Registry::wf);
        };
        assert forall|k: int| 0 <= k < old_ps.len() implies !(old_ps[k].path_bytes() =~= key_b) by {
            reveal(Registry::wf);
            reveal(Registry::order_wf);
            if k < pi {
                assert(bytes_lt_spec(old_ps[k].path_bytes(), key_b));
                lemma_bytes_cmp_total_order(old_ps[k].path_bytes(), key_b, key_b);
            } else if k == pi {
                lemma_bytes_cmp_total_order(key_b, old_ps[k].path_bytes(), old_ps[k].path_bytes());
            } else {
                lemma_bytes_cmp_total_order(key_b, old_ps[pi].path_bytes(), old_ps[k].path_bytes());
                lemma_bytes_cmp_total_order(key_b, old_ps[k].path_bytes(), old_ps[k].path_bytes());
            }
        };
    }

    pub(super) proof fn lemma_insert_path_map(
        old_ps: Seq<PathEntry<I>>,
        new_ps: Seq<PathEntry<I>>,
        old_t: Map<SpecPath, Seq<I>>,
        new_t: Map<SpecPath, Seq<I>>,
        pi: int,
        key_b: SpecPath,
        imp: I,
    )
        requires
            0 <= pi <= old_ps.len(),
            new_ps.len() == old_ps.len() + 1,
            forall|k: int| 0 <= k < old_ps.len() ==> !(old_ps[k].path_bytes() =~= key_b),
            forall|k: int| 0 <= k < pi ==> new_ps[k] == old_ps[k],
            forall|k: int| pi < k < new_ps.len() ==> new_ps[k] == old_ps[k - 1],
            new_ps[pi].path_bytes() =~= key_b,
            new_ps[pi].stack@ =~= Seq::empty().push(imp),
            forall|p: SpecPath| #[trigger] old_t.dom().contains(p) <==>
                exists|j: int| 0 <= j < old_ps.len() && old_ps[j].path_bytes() =~= p,
            forall|j: int| 0 <= j < old_ps.len() ==> {
                let p = (#[trigger] old_ps[j]).path_bytes();
                &&& old_t.dom().contains(p)
                &&& old_t[p] == old_ps[j].stack@
            },
            forall|p: SpecPath| #[trigger] new_t.dom().contains(p) <==>
                exists|j: int| 0 <= j < new_ps.len() && new_ps[j].path_bytes() =~= p,
            forall|j: int| 0 <= j < new_ps.len() ==> {
                let p = (#[trigger] new_ps[j]).path_bytes();
                &&& new_t.dom().contains(p)
                &&& new_t[p] == new_ps[j].stack@
            },
        ensures
            !old_t.dom().contains(key_b),
            new_t =~= old_t.insert(key_b, Seq::empty().push(imp)),
    {
        let expected = old_t.insert(key_b, Seq::empty().push(imp));
        assert(!old_t.dom().contains(key_b));
        assert forall|p: SpecPath| new_t.dom().contains(p) <==> expected.dom().contains(p) by {
            if new_t.dom().contains(p) {
                let k = choose|k: int| 0 <= k < new_ps.len() && new_ps[k].path_bytes() =~= p;
                if k == pi {
                    assert(p =~= key_b);
                    assert(p == key_b);
                } else {
                    let ok = if k < pi { k } else { k - 1 };
                    assert(new_ps[k] == old_ps[ok]);
                    assert(old_ps[ok].path_bytes() =~= p);
                    assert(old_t.dom().contains(p));
                }
            }
            if expected.dom().contains(p) {
                if p == key_b {
                    assert(new_ps[pi].path_bytes() =~= p);
                    assert(new_t.dom().contains(p));
                } else {
                    assert(old_t.dom().contains(p));
                    let ok = choose|ok: int| 0 <= ok < old_ps.len() && old_ps[ok].path_bytes() =~= p;
                    let nk = if ok < pi { ok } else { ok + 1 };
                    assert(new_ps[nk] == old_ps[ok]);
                    assert(new_ps[nk].path_bytes() =~= p);
                    assert(new_t.dom().contains(p));
                }
            }
        };
        assert forall|p: SpecPath| new_t.dom().contains(p) implies new_t[p] == expected[p] by {
            let k = choose|k: int| 0 <= k < new_ps.len() && new_ps[k].path_bytes() =~= p;
            assert(new_ps[k].path_bytes() == p);
            assert(new_t[p] == new_ps[k].stack@);
            if k == pi {
                assert(p =~= key_b);
                assert(p == key_b);
                assert(new_ps[pi].stack@ == Seq::empty().push(imp));
                assert(expected[p] == Seq::empty().push(imp));
            } else {
                let ok = if k < pi { k } else { k - 1 };
                assert(new_ps[k] == old_ps[ok]);
                assert(old_ps[ok].path_bytes() == p);
                assert(!(p =~= key_b));
                assert(p != key_b);
                assert(old_t[p] == old_ps[ok].stack@);
                assert(expected[p] == old_t[p]);
            }
        };
        assert(new_t =~= expected);
    }

    pub(super) proof fn lemma_register_new_path(
        pre: &Registry<I>,
        post: &Registry<I>,
        ii: int,
        pi: int,
        key_b: SpecPath,
        imp: I,
    )
        requires
            pre.wf(),
            post.wf(),
            0 <= ii < pre.table@.len(),
            0 <= pi <= pre.table@[ii].paths@.len(),
            forall|k: int| 0 <= k < pre.table@[ii].paths@.len() ==>
                !(pre.table@[ii].paths@[k].path_bytes() =~= key_b),
            post.sealed == pre.sealed,
            post.table@.len() == pre.table@.len(),
            forall|k: int| 0 <= k < pre.table@.len() && k != ii ==> post.table@[k] == pre.table@[k],
            post.table@[ii].interface == pre.table@[ii].interface,
            post.table@[ii].paths@.len() == pre.table@[ii].paths@.len() + 1,
            forall|k: int| 0 <= k < pi ==> post.table@[ii].paths@[k] == pre.table@[ii].paths@[k],
            forall|k: int| pi < k < post.table@[ii].paths@.len() ==>
                post.table@[ii].paths@[k] == pre.table@[ii].paths@[k - 1],
            post.table@[ii].paths@[pi].path_bytes() =~= key_b,
            post.table@[ii].paths@[pi].stack@ =~= Seq::empty().push(imp),
        ensures
            ({
                let iface_b = pre.table@[ii].iface_bytes();
                let old_t = pre.view_interface(iface_b);
                &&& !old_t.dom().contains(key_b)
                &&& post.view_interface(iface_b) =~= old_t.insert(key_b, Seq::empty().push(imp))
                &&& forall|other: SpecPath| !(other =~= iface_b) ==>
                    post.view_interface(other) =~= pre.view_interface(other)
            }),
    {
        pre.lemma_view_interface_at(ii);
        post.lemma_view_interface_at(ii);
        let iface_b = pre.table@[ii].iface_bytes();
        Self::lemma_insert_path_map(
            pre.table@[ii].paths@,
            post.table@[ii].paths@,
            pre.view_interface(iface_b),
            post.view_interface(iface_b),
            pi,
            key_b,
            imp,
        );
        Self::lemma_other_ifaces_same_slot(pre, post, ii);
    }

    /// Registers `implementation` for `interface` at `key`, covering what was registered there
    /// before.
    ///
    /// # Errors
    ///
    /// [`Fault::Sealed`] if the registry has been sealed after `main` returned, or [`Fault::Full`]
    /// if the mount-point or stack counter is exhausted.
    pub fn register(
        &mut self,
        interface: &str,
        key: &str,
        implementation: I,
    ) -> (res: Result<(), Fault>)
        requires
            old(self).wf(),
        ensures
            final(self).wf(),
            final(self).sealed_spec() == old(self).sealed_spec(),
            reachable(old(self).abstraction(), final(self).abstraction()),
            match res {
                Ok(()) => {
                    let iface_b = interface.spec_bytes();
                    let key_b = key.spec_bytes();
                    let old_t = old(self).view_interface(iface_b);
                    let old_stack = if old_t.dom().contains(key_b) {
                        old_t[key_b]
                    } else {
                        Seq::empty()
                    };
                    &&& !old(self).sealed_spec()
                    &&& final(self).view_interface(iface_b) =~=
                        old_t.insert(key_b, old_stack.push(implementation))
                    &&& forall|other: SpecPath| !(other =~= iface_b) ==>
                        final(self).view_interface(other) =~= old(self).view_interface(other)
                }
                Err(Fault::Sealed { interface: fi, key: fk }) => {
                    &&& old(self).sealed_spec()
                    &&& fi@ == interface@
                    &&& fk@ == key@
                    &&& forall|any_i: SpecPath|
                        final(self).view_interface(any_i) =~= old(self).view_interface(any_i)
                }
                Err(Fault::Full) => {
                    &&& !old(self).sealed_spec()
                    &&& forall|any_i: SpecPath|
                        final(self).view_interface(any_i) =~= old(self).view_interface(any_i)
                }
                Err(_) => false,
            },
    {
        if self.sealed {
            proof {
                crate::ledger::model::lemma_reachable_refl(old(self).abstraction());
            }
            return Err(Fault::Sealed {
                interface: interface.to_owned(),
                key: key.to_owned(),
            });
        }
        let iface_bytes = interface.as_bytes();
        let key_bytes = key.as_bytes();
        let (ii, found_iface) = self.find_interface_pos(iface_bytes);

        if !found_iface {
            if self.next_point == u64::MAX {
                proof {
                    crate::ledger::model::lemma_reachable_refl(old(self).abstraction());
                }
                return Err(Fault::Full);
            }
            let point = self.next_point;
            self.next_point = point + 1;
            let ghost imp_id = self.next_impl@;
            self.next_impl = Ghost(if imp_id < u64::MAX { (imp_id + 1) as u64 } else { 0 });

            let mut stack = Vec::new();
            stack.push(implementation);
            let mut paths = Vec::new();
            paths.push(PathEntry {
                path: key.to_owned(),
                stack,
                active: 0,
                faulty: false,
                point: Ghost(point),
                impl_ids: Ghost(Seq::empty().push(imp_id)),
                call_gens: Ghost(Seq::empty()),
            });
            self.table.insert(
                ii,
                InterfaceEntry {
                    interface: interface.to_owned(),
                    paths,
                },
            );
            proof {
                Self::lemma_register_new_iface_wf(
                    old(self),
                    self,
                    ii as int,
                    iface_bytes@,
                    key_bytes@,
                    implementation,
                );
                Self::lemma_register_new_iface_view(
                    old(self),
                    self,
                    ii as int,
                    iface_bytes@,
                    key_bytes@,
                    implementation,
                );
                Self::lemma_register_new_iface_refines(old(self), self, ii as int);
            }
            return Ok(());
        }

        let (pi, found_path) = Self::find_path_pos(self.table[ii].paths.as_slice(), key_bytes);

        if found_path {
            if self.table[ii].paths[pi].stack.len() as u64 == u64::MAX {
                proof {
                    crate::ledger::model::lemma_reachable_refl(old(self).abstraction());
                }
                return Err(Fault::Full);
            }
            let ghost imp_id = self.next_impl@;
            self.next_impl = Ghost(if imp_id < u64::MAX { (imp_id + 1) as u64 } else { 0 });
            self.table[ii].paths[pi].stack.push(implementation);
            self.table[ii].paths[pi].impl_ids =
                Ghost(self.table@[ii as int].paths@[pi as int].impl_ids@.push(imp_id));
            proof {
                assert(Self::entry_mount_wf(
                    old(self).table@[ii as int].paths@[pi as int],
                    old(self).sealed,
                    old(self).next_point,
                    old(self).next_gen,
                ));
                Self::lemma_register_existing_path(
                    old(self),
                    self,
                    ii as int,
                    pi as int,
                    implementation,
                    imp_id,
                );
                Self::lemma_register_existing_refines(old(self), self, ii as int, pi as int, imp_id);
            }
        } else {
            if self.next_point == u64::MAX {
                proof {
                    crate::ledger::model::lemma_reachable_refl(old(self).abstraction());
                }
                return Err(Fault::Full);
            }
            let point = self.next_point;
            self.next_point = point + 1;
            let ghost imp_id = self.next_impl@;
            self.next_impl = Ghost(if imp_id < u64::MAX { (imp_id + 1) as u64 } else { 0 });

            let mut stack = Vec::new();
            stack.push(implementation);
            self.table[ii].paths.insert(
                pi,
                PathEntry {
                    path: key.to_owned(),
                    stack,
                    active: 0,
                    faulty: false,
                    point: Ghost(point),
                    impl_ids: Ghost(Seq::empty().push(imp_id)),
                    call_gens: Ghost(Seq::empty()),
                },
            );
            proof {
                Self::lemma_register_new_path_wf(
                    old(self),
                    self,
                    ii as int,
                    pi as int,
                    key_bytes@,
                    implementation,
                );
                Self::lemma_register_new_path(
                    old(self),
                    self,
                    ii as int,
                    pi as int,
                    key_bytes@,
                    implementation,
                );
                Self::lemma_register_new_path_refines(old(self), self, ii as int, pi as int);
            }
        }
        Ok(())
    }
}

} // verus!
