//! Unregistration after a post-commit fault: the implementation in effect for
//! `(interface, key)` is removed when idle, and resolution falls back to what it covered.

// The registry's imports, types and specification views.
use super::*;

verus! {

impl<I> Registry<I> {
    pub(super) proof fn lemma_unregister_pop_nonempty(
        pre: &Registry<I>,
        post: &Registry<I>,
        ii: int,
        pi: int,
    )
        requires
            pre.wf(),
            0 <= ii < pre.table@.len(),
            0 <= pi < pre.table@[ii].paths@.len(),
            pre.table@[ii].paths@[pi].stack@.len() > 1,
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
            post.table@[ii].paths@[pi].stack@ == pre.table@[ii].paths@[pi].stack@.drop_last(),
            post.table@[ii].paths@[pi].active == 0,
            !post.table@[ii].paths@[pi].faulty,
            post.table@[ii].paths@[pi].point == pre.table@[ii].paths@[pi].point,
            post.table@[ii].paths@[pi].impl_ids@ == pre.table@[ii].paths@[pi].impl_ids@.drop_last(),
            post.table@[ii].paths@[pi].call_gens@ == Seq::<Generation>::empty(),
        ensures
            post.wf(),
            ({
                let iface_b = pre.table@[ii].iface_bytes();
                let best_b = pre.table@[ii].paths@[pi].path_bytes();
                let old_t = pre.view_interface(iface_b);
                &&& post.view_interface(iface_b) =~= old_t.insert(best_b, spec_pop_top(old_t[best_b]))
                &&& forall|other: SpecPath| !(other =~= iface_b) ==>
                    post.view_interface(other) =~= pre.view_interface(other)
            }),
    {
        // `wf`, `order_wf`, `mount_wf` and `paths_wf` are revealed only in the focused blocks
        // that prove `order_wf` and `mount_wf`; the interface tables come from
        // `lemma_view_interface_at` and `lemma_other_ifaces_same_slot`.
        hide(Registry::wf);
        hide(Registry::order_wf);
        hide(Registry::mount_wf);
        hide(Registry::paths_wf);
        assert(post.order_wf()) by {
            reveal(Registry::wf);
            reveal(Registry::order_wf);
            reveal(Registry::paths_wf);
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
                assert(!(i1 == ii && j1 == pi));
                assert(!(i2 == ii && j2 == pi));
                assert(post.table@[i1].paths@[j1] == pre.table@[i1].paths@[j1]);
                assert(post.table@[i2].paths@[j2] == pre.table@[i2].paths@[j2]);
            };
        };
        assert(post.wf()) by {
            reveal(Registry::wf);
        };
        pre.lemma_view_interface_at(ii);
        post.lemma_view_interface_at(ii);
        let iface_b = pre.table@[ii].iface_bytes();
        assert(post.table@[ii].iface_bytes() == iface_b);
        let best_b = pre.table@[ii].paths@[pi].path_bytes();
        let old_t = pre.view_interface(iface_b);
        let new_t = post.view_interface(iface_b);
        assert(new_t =~= old_t.insert(best_b, spec_pop_top(old_t[best_b])));
        Self::lemma_other_ifaces_same_slot(pre, post, ii);
    }

    pub(super) proof fn lemma_unregister_remove_path_wf(
        pre: &Registry<I>,
        post: &Registry<I>,
        ii: int,
        pi: int,
    )
        requires
            pre.wf(),
            0 <= ii < pre.table@.len(),
            0 <= pi < pre.table@[ii].paths@.len(),
            pre.table@[ii].paths@.len() > 1,
            post.sealed == pre.sealed,
            post.next_point == pre.next_point,
            post.next_gen == pre.next_gen,
            post.table@.len() == pre.table@.len(),
            forall|k: int| 0 <= k < pre.table@.len() && k != ii ==> post.table@[k] == pre.table@[k],
            post.table@[ii].interface == pre.table@[ii].interface,
            post.table@[ii].paths@ == pre.table@[ii].paths@.remove(pi),
        ensures
            post.wf(),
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
                let oa = if a < pi { a } else { a + 1 };
                let ob = if b < pi { b } else { b + 1 };
                assert(0 <= oa < ob < old_ps.len());
                assert(new_ps[a] == old_ps[oa]);
                assert(new_ps[b] == old_ps[ob]);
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
                let oj = if i == ii && j >= pi { j + 1 } else { j };
                assert(post.table@[i].paths@[j] == pre.table@[i].paths@[oj]);
            };
            assert forall|i1: int, j1: int, i2: int, j2: int|
                0 <= i1 < post.table@.len() && 0 <= j1 < post.table@[i1].paths@.len()
                && 0 <= i2 < post.table@.len() && 0 <= j2 < post.table@[i2].paths@.len()
                && (i1 != i2 || j1 != j2)
                implies (#[trigger] post.table@[i1].paths@[j1]).point@
                    != (#[trigger] post.table@[i2].paths@[j2]).point@
            by {
                let oj1 = if i1 == ii && j1 >= pi { j1 + 1 } else { j1 };
                let oj2 = if i2 == ii && j2 >= pi { j2 + 1 } else { j2 };
                assert(post.table@[i1].paths@[j1] == pre.table@[i1].paths@[oj1]);
                assert(post.table@[i2].paths@[j2] == pre.table@[i2].paths@[oj2]);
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
                let oj1 = if i1 == ii && j1 >= pi { j1 + 1 } else { j1 };
                let oj2 = if i2 == ii && j2 >= pi { j2 + 1 } else { j2 };
                assert(post.table@[i1].paths@[j1] == pre.table@[i1].paths@[oj1]);
                assert(post.table@[i2].paths@[j2] == pre.table@[i2].paths@[oj2]);
            };
        };
        assert(post.wf()) by {
            reveal(Registry::wf);
        };
    }

    /// Pure sequence-to-map bridge for removing path index `pi` from a single interface's path list,
    /// kept outside `Registry::wf` scope so `lemma_unregister_remove_path` verifies at default rlimit.
    pub(super) proof fn lemma_remove_path_map(
        old_ps: Seq<PathEntry<I>>,
        new_ps: Seq<PathEntry<I>>,
        old_t: Map<SpecPath, Seq<I>>,
        new_t: Map<SpecPath, Seq<I>>,
        pi: int,
        best_b: SpecPath,
    )
        requires
            0 <= pi < old_ps.len(),
            old_ps.len() > 1,
            new_ps == old_ps.remove(pi),
            old_ps[pi].path_bytes() =~= best_b,
            forall|i: int, j: int|
                0 <= i < old_ps.len() && 0 <= j < old_ps.len() && i != j ==>
                    !(old_ps[i].path_bytes() =~= old_ps[j].path_bytes()),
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
            new_t =~= old_t.remove(best_b),
    {
        assert(!new_t.dom().contains(best_b)) by {
            if new_t.dom().contains(best_b) {
                let k = choose|k: int| 0 <= k < new_ps.len() && new_ps[k].path_bytes() =~= best_b;
                let ok = if k < pi { k } else { k + 1 };
                assert(ok != pi);
                assert(old_ps[ok].path_bytes() =~= best_b);
            }
        };
        assert forall|p: SpecPath| new_t.dom().contains(p) <==> old_t.remove(best_b).dom().contains(p) by {
            if new_t.dom().contains(p) {
                let k = choose|k: int| 0 <= k < new_ps.len() && new_ps[k].path_bytes() =~= p;
                let ok = if k < pi { k } else { k + 1 };
                assert(old_ps[ok].path_bytes() =~= p);
                assert(old_t.dom().contains(p));
                assert(!(p =~= best_b));
            }
            if old_t.remove(best_b).dom().contains(p) {
                let ok = choose|ok: int| 0 <= ok < old_ps.len() && old_ps[ok].path_bytes() =~= p;
                assert(ok != pi);
                let nk = if ok < pi { ok } else { ok - 1 };
                assert(new_ps[nk] == old_ps[ok]);
                assert(new_t.dom().contains(p));
            }
        };
        assert forall|p: SpecPath| new_t.dom().contains(p) implies new_t[p] == old_t.remove(best_b)[p] by {
            let k = choose|k: int| 0 <= k < new_ps.len() && new_ps[k].path_bytes() =~= p;
            let ok = if k < pi { k } else { k + 1 };
            assert(new_ps[k] == old_ps[ok]);
            assert(new_t[p] == new_ps[k].stack@);
            assert(old_t[p] == old_ps[ok].stack@);
        };
        assert(new_t =~= old_t.remove(best_b));
    }

    pub(super) proof fn lemma_unregister_remove_path(
        pre: &Registry<I>,
        post: &Registry<I>,
        ii: int,
        pi: int,
    )
        requires
            pre.wf(),
            0 <= ii < pre.table@.len(),
            0 <= pi < pre.table@[ii].paths@.len(),
            pre.table@[ii].paths@.len() > 1,
            pre.table@[ii].paths@[pi].stack@.len() == 1,
            post.sealed == pre.sealed,
            post.next_point == pre.next_point,
            post.next_gen == pre.next_gen,
            post.table@.len() == pre.table@.len(),
            forall|k: int| 0 <= k < pre.table@.len() && k != ii ==> post.table@[k] == pre.table@[k],
            post.table@[ii].interface == pre.table@[ii].interface,
            post.table@[ii].paths@ == pre.table@[ii].paths@.remove(pi),
        ensures
            post.wf(),
            ({
                let iface_b = pre.table@[ii].iface_bytes();
                let best_b = pre.table@[ii].paths@[pi].path_bytes();
                let old_t = pre.view_interface(iface_b);
                &&& post.view_interface(iface_b) =~= old_t.remove(best_b)
                &&& forall|other: SpecPath| !(other =~= iface_b) ==>
                    post.view_interface(other) =~= pre.view_interface(other)
            }),
    {
        hide(Registry::wf);
        hide(Registry::order_wf);
        hide(Registry::mount_wf);
        hide(Registry::paths_wf);
        Self::lemma_unregister_remove_path_wf(pre, post, ii, pi);
        let old_ps = pre.table@[ii].paths@;
        let new_ps = post.table@[ii].paths@;
        pre.lemma_view_interface_at(ii);
        post.lemma_view_interface_at(ii);
        let iface_b = pre.table@[ii].iface_bytes();
        assert(post.table@[ii].iface_bytes() == iface_b);
        let best_b = old_ps[pi].path_bytes();
        assert(Self::paths_wf(old_ps)) by {
            reveal(Registry::wf);
            reveal(Registry::order_wf);
        };
        Self::lemma_paths_distinct(old_ps);
        Self::lemma_remove_path_map(
            old_ps,
            new_ps,
            pre.view_interface(iface_b),
            post.view_interface(iface_b),
            pi,
            best_b,
        );
        Self::lemma_other_ifaces_same_slot(pre, post, ii);
    }

    pub(super) proof fn lemma_unregister_remove_iface(
        pre: &Registry<I>,
        post: &Registry<I>,
        ii: int,
    )
        requires
            pre.wf(),
            0 <= ii < pre.table@.len(),
            pre.table@[ii].paths@.len() == 1,
            pre.table@[ii].paths@[0].stack@.len() == 1,
            post.sealed == pre.sealed,
            post.next_point == pre.next_point,
            post.next_gen == pre.next_gen,
            post.table@ == pre.table@.remove(ii),
        ensures
            post.wf(),
            ({
                let iface_b = pre.table@[ii].iface_bytes();
                let best_b = pre.table@[ii].paths@[0].path_bytes();
                let old_t = pre.view_interface(iface_b);
                &&& post.view_interface(iface_b) =~= old_t.remove(best_b)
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
            assert forall|a: int, b: int| 0 <= a < b < post.table@.len() implies
                bytes_lt_spec(post.table@[a].iface_bytes(), post.table@[b].iface_bytes())
            by {
                let oa = if a < ii { a } else { a + 1 };
                let ob = if b < ii { b } else { b + 1 };
                assert(0 <= oa < ob < pre.table@.len());
                assert(post.table@[a] == pre.table@[oa]);
                assert(post.table@[b] == pre.table@[ob]);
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
                let oi = if i < ii { i } else { i + 1 };
                assert(post.table@[i] == pre.table@[oi]);
            };
            assert forall|i1: int, j1: int, i2: int, j2: int|
                0 <= i1 < post.table@.len() && 0 <= j1 < post.table@[i1].paths@.len()
                && 0 <= i2 < post.table@.len() && 0 <= j2 < post.table@[i2].paths@.len()
                && (i1 != i2 || j1 != j2)
                implies (#[trigger] post.table@[i1].paths@[j1]).point@
                    != (#[trigger] post.table@[i2].paths@[j2]).point@
            by {
                let oi1 = if i1 < ii { i1 } else { i1 + 1 };
                let oi2 = if i2 < ii { i2 } else { i2 + 1 };
                assert(post.table@[i1] == pre.table@[oi1]);
                assert(post.table@[i2] == pre.table@[oi2]);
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
                let oi1 = if i1 < ii { i1 } else { i1 + 1 };
                let oi2 = if i2 < ii { i2 } else { i2 + 1 };
                assert(post.table@[i1] == pre.table@[oi1]);
                assert(post.table@[i2] == pre.table@[oi2]);
            };
        };

        assert(post.wf()) by {
            reveal(Registry::wf);
        };
        pre.lemma_ifaces_distinct();
        pre.lemma_view_interface_at(ii);
        let iface_b = pre.table@[ii].iface_bytes();
        let best_b = pre.table@[ii].paths@[0].path_bytes();
        assert forall|k: int| 0 <= k < post.table@.len() implies
            !(post.table@[k].iface_bytes() =~= iface_b)
        by {
            let ok = if k < ii { k } else { k + 1 };
            assert(ok != ii);
            assert(post.table@[k] == pre.table@[ok]);
        };
        let old_t = pre.view_interface(iface_b);
        let new_t = post.view_interface(iface_b);
        assert(new_t =~= Map::empty());
        assert(old_t.remove(best_b) =~= Map::empty());
        assert forall|other: SpecPath| !(other =~= iface_b) implies
            post.view_interface(other) =~= pre.view_interface(other)
        by {
            if exists|k: int| 0 <= k < pre.table@.len() && pre.table@[k].iface_bytes() =~= other {
                let k = choose|k: int| 0 <= k < pre.table@.len() && pre.table@[k].iface_bytes() =~= other;
                assert(k != ii);
                let nk = if k < ii { k } else { k - 1 };
                pre.lemma_view_interface_at(k);
                post.lemma_view_interface_at(nk);
                assert(post.table@[nk] == pre.table@[k]);
            } else {
                assert forall|k: int| 0 <= k < post.table@.len() implies
                    !(post.table@[k].iface_bytes() =~= other)
                by {
                    let ok = if k < ii { k } else { k + 1 };
                    assert(post.table@[k] == pre.table@[ok]);
                };
            }
        };
    }

    /// Removes the implementation in effect for `(interface, key)` and returns it, refusing if
    /// any call is currently active on the resolved mount point. From here on `(interface, key)`
    /// resolves to what that implementation covered: the registration before it at the same path,
    /// or else the one at the next shorter path (R5).
    pub fn unregister(&mut self, interface: &str, key: &str) -> (res: Option<I>)
        requires
            old(self).wf(),
        ensures
            final(self).wf(),
            final(self).sealed_spec() == old(self).sealed_spec(),
            reachable(old(self).abstraction(), final(self).abstraction()),
            ({
                let iface = interface.spec_bytes();
                let old_t = old(self).view_interface(iface);
                let new_t = final(self).view_interface(iface);
                let k = key.spec_bytes();
                match res {
                    Some(removed) => {
                        let best = spec_best_path(old_t, k);
                        &&& spec_resolves(old_t, k)
                        &&& old(self).spec_active(iface, best) == 0
                        &&& removed == old_t[best].last()
                        &&& (if old_t[best].len() > 1 {
                            new_t =~= old_t.insert(best, spec_pop_top(old_t[best]))
                        } else {
                            new_t =~= old_t.remove(best)
                        })
                        &&& forall|other: SpecPath| !(other =~= iface) ==>
                            final(self).view_interface(other) =~= old(self).view_interface(other)
                        // Direct R5 fallback property on every key `x`:
                        &&& forall|x: SpecPath| spec_resolves(old_t, x) ==> (
                            spec_resolves(new_t, x)
                            || (spec_best_path(old_t, x) =~= best && !spec_has_covered(old_t, best))
                        )
                    }
                    None => {
                        &&& (!spec_resolves(old_t, k)
                            || old(self).spec_active(iface, spec_best_path(old_t, k)) > 0)
                        &&& forall|any_i: SpecPath|
                            final(self).view_interface(any_i) =~= old(self).view_interface(any_i)
                    }
                }
            }),
    {
        let ii = match self.find_interface(interface.as_bytes()) {
            Some(idx) => idx,
            None => {
                proof {
                    crate::ledger::model::lemma_reachable_refl(old(self).abstraction());
                }
                return None;
            }
        };
        proof {
            old(self).lemma_view_interface_at(ii as int);
        }
        let pi = match Self::find_best_path_in(self.table[ii].paths.as_slice(), key.as_bytes()) {
            Some(idx) => idx,
            None => {
                proof {
                    crate::ledger::model::lemma_reachable_refl(old(self).abstraction());
                }
                return None;
            }
        };
        let ghost iface_b = interface.spec_bytes();
        let ghost best_b = self.table@[ii as int].paths@[pi as int].path_bytes();
        let ghost old_t = old(self).view_interface(iface_b);
        proof {
            assert(spec_resolves(old_t, key.spec_bytes()));
            assert(spec_is_most_specific(old_t, key.spec_bytes(), best_b));
            lemma_best_path_prop_unique(old_t, key.spec_bytes(), best_b);
            assert(best_b =~= spec_best_path(old_t, key.spec_bytes()));
            old(self).lemma_entry_spec_at(ii as int, pi as int);
        }

        if self.table[ii].paths[pi].active > 0 {
            proof {
                crate::ledger::model::lemma_reachable_refl(old(self).abstraction());
            }
            return None;
        }

        let removed = match self.table[ii].paths[pi].stack.pop() {
            Some(v) => v,
            None => {
                proof { assert(false); }
                return None;
            }
        };
        self.table[ii].paths[pi].impl_ids =
            Ghost(self.table@[ii as int].paths@[pi as int].impl_ids@.drop_last());

        let stack_empty = self.table[ii].paths[pi].stack.is_empty();
        if stack_empty {
            let _ = self.table[ii].paths.remove(pi);
            if self.table[ii].paths.is_empty() {
                let _ = self.table.remove(ii);
                proof {
                    assert(self.table@ =~= old(self).table@.remove(ii as int));
                    Self::lemma_unregister_remove_iface(old(self), self, ii as int);
                    Self::lemma_unregister_remove_iface_refines(old(self), self, ii as int);
                }
            } else {
                proof {
                    assert(self.table@[ii as int].paths@ =~= old(self).table@[ii as int].paths@.remove(pi as int));
                    Self::lemma_unregister_remove_path(old(self), self, ii as int, pi as int);
                    Self::lemma_unregister_remove_path_refines(old(self), self, ii as int, pi as int);
                }
            }
        } else {
            proof {
                assert(Self::entry_mount_wf(
                    old(self).table@[ii as int].paths@[pi as int],
                    old(self).sealed,
                    old(self).next_point,
                    old(self).next_gen,
                ));
                assert(self.table@[ii as int].paths@[pi as int].call_gens@ =~= Seq::<Generation>::empty());
                Self::lemma_unregister_pop_nonempty(old(self), self, ii as int, pi as int);
                Self::lemma_unregister_pop_refines(old(self), self, ii as int, pi as int);
            }
        }

        proof {
            let new_t = self.view_interface(iface_b);
            lemma_pop_table_r5(old_t, new_t, best_b);
        }
        Some(removed)
    }
}

} // verus!
