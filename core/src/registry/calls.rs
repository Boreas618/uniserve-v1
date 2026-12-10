//! Call-lifetime accounting and deferred post-fault fallback on [`Registry`].
//!
//! Entering a call on `(interface, key)` borrows a unit share of the resolved mount point
//! ([`Registry::enter_call`]), preventing replacement or unregistration while any call is active.
//! When a call ends without an answer (`expired = true`), the mount point becomes faulty: new
//! calls are refused immediately, and the top implementation falls back to what it covered as
//! soon as the last active call at that mount point returns ([`Registry::end_call`]).

use super::*;

verus! {

impl<I> Registry<I> {
    /// Entering a call at `(ii, pi)` preserves `order_wf`, `mount_wf`, and every interface's
    /// path-stack view.
    proof fn lemma_enter_call_wf_view(
        pre: &Registry<I>,
        post: &Registry<I>,
        ii: int,
        pi: int,
    )
        requires
            pre.wf(),
            0 <= ii < pre.table@.len(),
            0 <= pi < pre.table@[ii].paths@.len(),
            pre.sealed,
            pre.next_gen < u64::MAX,
            !pre.table@[ii].paths@[pi].faulty,
            pre.table@[ii].paths@[pi].active < u64::MAX,
            post.sealed == pre.sealed,
            post.next_point == pre.next_point,
            post.next_gen == (pre.next_gen + 1) as Generation,
            post.table@.len() == pre.table@.len(),
            forall|k: int| 0 <= k < pre.table@.len() && k != ii ==> post.table@[k] == pre.table@[k],
            post.table@[ii].interface == pre.table@[ii].interface,
            post.table@[ii].paths@.len() == pre.table@[ii].paths@.len(),
            forall|k: int| 0 <= k < pre.table@[ii].paths@.len() && k != pi ==>
                post.table@[ii].paths@[k] == pre.table@[ii].paths@[k],
            post.table@[ii].paths@[pi].path == pre.table@[ii].paths@[pi].path,
            post.table@[ii].paths@[pi].stack == pre.table@[ii].paths@[pi].stack,
            post.table@[ii].paths@[pi].active == (pre.table@[ii].paths@[pi].active + 1) as u64,
            post.table@[ii].paths@[pi].faulty == pre.table@[ii].paths@[pi].faulty,
            post.table@[ii].paths@[pi].point == pre.table@[ii].paths@[pi].point,
            post.table@[ii].paths@[pi].impl_ids == pre.table@[ii].paths@[pi].impl_ids,
            post.table@[ii].paths@[pi].call_gens@ == pre.table@[ii].paths@[pi].call_gens@.push(pre.next_gen),
        ensures
            post.wf(),
            forall|any_i: SpecPath| post.view_interface(any_i) =~= pre.view_interface(any_i),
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
                bytes_lt_spec(
                    (#[trigger] post.table@[a]).iface_bytes(),
                    (#[trigger] post.table@[b]).iface_bytes(),
                )
            by {
                assert(post.table@[a].iface_bytes() == pre.table@[a].iface_bytes());
                assert(post.table@[b].iface_bytes() == pre.table@[b].iface_bytes());
            };
        };

        assert(post.mount_wf()) by {
            reveal(Registry::wf);
            reveal(Registry::mount_wf);
            let old_e = pre.table@[ii].paths@[pi];
            let new_e = post.table@[ii].paths@[pi];
            assert(Self::entry_mount_wf(old_e, pre.sealed, pre.next_point, pre.next_gen));
            assert(new_e.call_gens@.no_duplicates()) by {
                assert forall|a: int, b: int|
                    0 <= a < new_e.call_gens@.len() && 0 <= b < new_e.call_gens@.len() && a != b
                    implies new_e.call_gens@[a] != new_e.call_gens@[b]
                by {
                    if a < old_e.call_gens@.len() && b < old_e.call_gens@.len() {
                        assert(new_e.call_gens@[a] == old_e.call_gens@[a]);
                        assert(new_e.call_gens@[b] == old_e.call_gens@[b]);
                    } else if a == old_e.call_gens@.len() {
                        assert(old_e.call_gens@[b] < pre.next_gen);
                    } else {
                        assert(old_e.call_gens@[a] < pre.next_gen);
                    }
                };
            };
            assert(Self::entry_mount_wf(new_e, post.sealed, post.next_point, post.next_gen));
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
                assert(Self::entry_mount_wf(
                    pre.table@[i1].paths@[j1],
                    pre.sealed,
                    pre.next_point,
                    pre.next_gen,
                ));
                assert(Self::entry_mount_wf(
                    pre.table@[i2].paths@[j2],
                    pre.sealed,
                    pre.next_point,
                    pre.next_gen,
                ));
                if i1 == ii && j1 == pi && k1 == old_e.call_gens@.len() {
                    assert(pre.table@[i2].paths@[j2].call_gens@[k2] < pre.next_gen);
                } else if i2 == ii && j2 == pi && k2 == old_e.call_gens@.len() {
                    assert(pre.table@[i1].paths@[j1].call_gens@[k1] < pre.next_gen);
                } else {
                    assert(post.table@[i1].paths@[j1].call_gens@[k1]
                        == pre.table@[i1].paths@[j1].call_gens@[k1]);
                    assert(post.table@[i2].paths@[j2].call_gens@[k2]
                        == pre.table@[i2].paths@[j2].call_gens@[k2]);
                }
            };
        };

        assert(post.wf()) by {
            reveal(Registry::wf);
        };
        let iface_b = pre.table@[ii].iface_bytes();
        pre.lemma_view_interface_at(ii);
        post.lemma_view_interface_at(ii);
        assert(post.view_interface(iface_b) =~= pre.view_interface(iface_b)) by {
            let old_t = pre.view_interface(iface_b);
            let new_t = post.view_interface(iface_b);
            assert forall|p: SpecPath| new_t.dom().contains(p) <==> old_t.dom().contains(p) by {
                if new_t.dom().contains(p) {
                    let j = choose|j: int|
                        0 <= j < post.table@[ii].paths@.len()
                        && post.table@[ii].paths@[j].path_bytes() =~= p;
                    assert(pre.table@[ii].paths@[j].path_bytes() =~= p);
                }
                if old_t.dom().contains(p) {
                    let j = choose|j: int|
                        0 <= j < pre.table@[ii].paths@.len()
                        && pre.table@[ii].paths@[j].path_bytes() =~= p;
                    assert(post.table@[ii].paths@[j].path_bytes() =~= p);
                }
            };
            assert forall|p: SpecPath| new_t.dom().contains(p) implies new_t[p] == old_t[p] by {
                let j = choose|j: int|
                    0 <= j < post.table@[ii].paths@.len()
                    && post.table@[ii].paths@[j].path_bytes() =~= p;
                assert(pre.table@[ii].paths@[j].path_bytes() =~= p);
                assert(post.table@[ii].paths@[j].stack@ == pre.table@[ii].paths@[j].stack@);
            };
        };
        Self::lemma_other_ifaces_same_slot(pre, post, ii);
    }

    /// Ending a call at `(ii, pi)` without falling back preserves `order_wf`, `mount_wf`, and
    /// every interface's path-stack view.
    proof fn lemma_end_call_keep_wf_view(
        pre: &Registry<I>,
        post: &Registry<I>,
        ii: int,
        pi: int,
        expired: bool,
    )
        requires
            pre.wf(),
            0 <= ii < pre.table@.len(),
            0 <= pi < pre.table@[ii].paths@.len(),
            pre.table@[ii].paths@[pi].active > 0,
            pre.table@[ii].paths@[pi].active > 1 || (!pre.table@[ii].paths@[pi].faulty && !expired),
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
            post.table@[ii].paths@[pi].stack == pre.table@[ii].paths@[pi].stack,
            post.table@[ii].paths@[pi].active == (pre.table@[ii].paths@[pi].active - 1) as u64,
            post.table@[ii].paths@[pi].faulty == (pre.table@[ii].paths@[pi].faulty || expired),
            post.table@[ii].paths@[pi].point == pre.table@[ii].paths@[pi].point,
            post.table@[ii].paths@[pi].impl_ids == pre.table@[ii].paths@[pi].impl_ids,
            post.table@[ii].paths@[pi].call_gens@ == pre.table@[ii].paths@[pi].call_gens@.drop_last(),
        ensures
            post.wf(),
            forall|any_i: SpecPath| post.view_interface(any_i) =~= pre.view_interface(any_i),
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
                bytes_lt_spec(
                    (#[trigger] post.table@[a]).iface_bytes(),
                    (#[trigger] post.table@[b]).iface_bytes(),
                )
            by {
                assert(post.table@[a].iface_bytes() == pre.table@[a].iface_bytes());
                assert(post.table@[b].iface_bytes() == pre.table@[b].iface_bytes());
            };
        };

        assert(post.mount_wf()) by {
            reveal(Registry::wf);
            reveal(Registry::mount_wf);
            let old_e = pre.table@[ii].paths@[pi];
            let new_e = post.table@[ii].paths@[pi];
            assert(Self::entry_mount_wf(old_e, pre.sealed, pre.next_point, pre.next_gen));
            assert(new_e.call_gens@.no_duplicates()) by {
                assert forall|a: int, b: int|
                    0 <= a < new_e.call_gens@.len() && 0 <= b < new_e.call_gens@.len() && a != b
                    implies new_e.call_gens@[a] != new_e.call_gens@[b]
                by {
                    assert(new_e.call_gens@[a] == old_e.call_gens@[a]);
                    assert(new_e.call_gens@[b] == old_e.call_gens@[b]);
                };
            };
            assert forall|k: int| 0 <= k < new_e.call_gens@.len()
                implies (#[trigger] new_e.call_gens@[k]) < post.next_gen
            by {
                assert(new_e.call_gens@[k] == old_e.call_gens@[k]);
            };
            assert(Self::entry_mount_wf(new_e, post.sealed, post.next_point, post.next_gen));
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
                assert(post.table@[i1].paths@[j1].call_gens@[k1]
                    == pre.table@[i1].paths@[j1].call_gens@[k1]);
                assert(post.table@[i2].paths@[j2].call_gens@[k2]
                    == pre.table@[i2].paths@[j2].call_gens@[k2]);
            };
        };

        assert(post.wf()) by {
            reveal(Registry::wf);
        };
        let iface_b = pre.table@[ii].iface_bytes();
        pre.lemma_view_interface_at(ii);
        post.lemma_view_interface_at(ii);
        assert(post.view_interface(iface_b) =~= pre.view_interface(iface_b)) by {
            let old_t = pre.view_interface(iface_b);
            let new_t = post.view_interface(iface_b);
            assert forall|p: SpecPath| new_t.dom().contains(p) <==> old_t.dom().contains(p) by {
                if new_t.dom().contains(p) {
                    let j = choose|j: int|
                        0 <= j < post.table@[ii].paths@.len()
                        && post.table@[ii].paths@[j].path_bytes() =~= p;
                    assert(pre.table@[ii].paths@[j].path_bytes() =~= p);
                }
                if old_t.dom().contains(p) {
                    let j = choose|j: int|
                        0 <= j < pre.table@[ii].paths@.len()
                        && pre.table@[ii].paths@[j].path_bytes() =~= p;
                    assert(post.table@[ii].paths@[j].path_bytes() =~= p);
                }
            };
            assert forall|p: SpecPath| new_t.dom().contains(p) implies new_t[p] == old_t[p] by {
                let j = choose|j: int|
                    0 <= j < post.table@[ii].paths@.len()
                    && post.table@[ii].paths@[j].path_bytes() =~= p;
                assert(pre.table@[ii].paths@[j].path_bytes() =~= p);
                assert(post.table@[ii].paths@[j].stack@ == pre.table@[ii].paths@[j].stack@);
            };
        };
        Self::lemma_other_ifaces_same_slot(pre, post, ii);
    }

    /// Any `(iface, path)` absent from `view_interface` has zero active calls and is not faulty.
    proof fn lemma_absent_entry_idle(&self, iface: SpecPath, path: SpecPath)
        requires
            self.wf(),
            !self.view_interface(iface).dom().contains(path),
        ensures
            self.spec_active(iface, path) == 0,
            !self.spec_faulty(iface, path),
    {
        hide(Registry::wf);
        hide(Registry::order_wf);
        hide(Registry::mount_wf);
        if exists|i: int| 0 <= i < self.table@.len() && self.table@[i].iface_bytes() =~= iface {
            let ii = choose|i: int|
                0 <= i < self.table@.len() && self.table@[i].iface_bytes() =~= iface;
            self.lemma_view_interface_at(ii);
            let ps = self.table@[ii].paths@;
            if exists|j: int| 0 <= j < ps.len() && ps[j].path_bytes() =~= path {
                let pi = choose|j: int| 0 <= j < ps.len() && ps[j].path_bytes() =~= path;
                assert(self.view_interface(iface).dom().contains(ps[pi].path_bytes()));
                assert(ps[pi].path_bytes() == path);
                assert(false);
            }
        }
    }

    /// When `find_path_pos` reports `found == false` at sorted insertion index `pi`, `path_b` is
    /// absent from interface `ii`'s table.
    proof fn lemma_path_pos_absent(&self, ii: int, pi: int, path_b: SpecPath)
        requires
            self.wf(),
            0 <= ii < self.table@.len(),
            0 <= pi <= self.table@[ii].paths@.len(),
            forall|j: int| 0 <= j < pi ==>
                bytes_lt_spec((#[trigger] self.table@[ii].paths@[j]).path_bytes(), path_b),
            pi < self.table@[ii].paths@.len() ==>
                bytes_lt_spec(path_b, self.table@[ii].paths@[pi].path_bytes()),
        ensures
            !self.view_interface(self.table@[ii].iface_bytes()).dom().contains(path_b),
    {
        hide(Registry::wf);
        hide(Registry::order_wf);
        hide(Registry::mount_wf);
        self.lemma_view_interface_at(ii);
        let old_ps = self.table@[ii].paths@;
        assert(Self::paths_wf(old_ps)) by {
            reveal(Registry::wf);
            reveal(Registry::order_wf);
        };
        assert forall|j: int| 0 <= j < old_ps.len() implies !(old_ps[j].path_bytes() =~= path_b) by {
            if j < pi {
                lemma_bytes_cmp_total_order(old_ps[j].path_bytes(), path_b, path_b);
            } else if j == pi {
                lemma_bytes_cmp_total_order(path_b, old_ps[j].path_bytes(), old_ps[j].path_bytes());
            } else {
                lemma_bytes_cmp_total_order(path_b, old_ps[pi].path_bytes(), old_ps[j].path_bytes());
                lemma_bytes_cmp_total_order(path_b, old_ps[j].path_bytes(), old_ps[j].path_bytes());
            }
        };
    }

    /// Resolves `(interface, key)` and enters a call on the resolved mount point, returning its
    /// registered path and top implementation.
    ///
    /// Returns `None` if the registry is not sealed, `(interface, key)` does not resolve, the
    /// resolved mount point already has a pending fault fallback, or the call counter / loan
    /// generation counter is exhausted.
    pub fn enter_call<'a>(
        &'a mut self,
        interface: &str,
        key: &str,
    ) -> (res: Option<(&'a str, &'a I)>)
        requires
            old(self).wf(),
        ensures
            final(self).wf(),
            final(self).sealed_spec() == old(self).sealed_spec(),
            reachable(old(self).abstraction(), final(self).abstraction()),
            forall|any_i: SpecPath|
                final(self).view_interface(any_i) =~= old(self).view_interface(any_i),
            ({
                let iface = interface.spec_bytes();
                let t = old(self).view_interface(iface);
                let k = key.spec_bytes();
                match res {
                    Some((matched, imp)) => {
                        let best = spec_best_path(t, k);
                        &&& old(self).sealed_spec()
                        &&& old(self).spec_next_gen() < u64::MAX
                        &&& final(self).spec_next_gen() == old(self).spec_next_gen() + 1
                        &&& spec_resolves(t, k)
                        &&& matched.spec_bytes() =~= best
                        &&& *imp == t[best].last()
                        &&& !old(self).spec_faulty(iface, best)
                        &&& old(self).spec_active(iface, best) < u64::MAX
                        &&& final(self).spec_active(iface, best)
                            == old(self).spec_active(iface, best) + 1
                    }
                    None => {
                        &&& final(self).spec_next_gen() == old(self).spec_next_gen()
                        &&& (!old(self).sealed_spec()
                            || old(self).spec_next_gen() == u64::MAX
                            || !spec_resolves(t, k)
                            || old(self).spec_faulty(iface, spec_best_path(t, k))
                            || old(self).spec_active(iface, spec_best_path(t, k)) == u64::MAX)
                    }
                }
            }),
    {
        if !self.sealed || self.next_gen == u64::MAX {
            proof {
                crate::ledger::model::lemma_reachable_refl(old(self).abstraction());
            }
            return None;
        }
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
        proof {
            let iface = interface.spec_bytes();
            let t = old(self).view_interface(iface);
            let k = key.spec_bytes();
            let p = old(self).table@[ii as int].paths@[pi as int].path_bytes();
            assert(spec_resolves(t, k));
            assert(spec_is_most_specific(t, k, p));
            lemma_best_path_prop_unique(t, k, p);
            old(self).lemma_entry_spec_at(ii as int, pi as int);
        }
        if self.table[ii].paths[pi].faulty || self.table[ii].paths[pi].active == u64::MAX {
            proof {
                crate::ledger::model::lemma_reachable_refl(old(self).abstraction());
            }
            return None;
        }

        let ghost g = self.next_gen;
        self.next_gen = self.next_gen + 1;
        self.table[ii].paths[pi].active = self.table[ii].paths[pi].active + 1;
        self.table[ii].paths[pi].call_gens =
            Ghost(self.table@[ii as int].paths@[pi as int].call_gens@.push(g));

        proof {
            Self::lemma_enter_call_wf_view(old(self), self, ii as int, pi as int);
            Self::lemma_enter_call_refines(old(self), self, ii as int, pi as int);
            self.lemma_entry_spec_at(ii as int, pi as int);
        }

        let entry = &self.table[ii].paths[pi];
        let last_idx = entry.stack.len() - 1;
        Some((entry.path.as_str(), &entry.stack[last_idx]))
    }

    /// Executes the fallback branch of [`Self::end_call`] when the last active call at `(ii, pi)`
    /// ends on a faulty or expiring mount point.
    fn end_call_fallback(
        &mut self,
        ii: usize,
        pi: usize,
        _iface_b: Ghost<SpecPath>,
        _path_b: Ghost<SpecPath>,
        _expired: Ghost<bool>,
    ) -> (res: Option<I>)
        requires
            old(self).wf(),
            (ii as int) < old(self).table@.len(),
            (pi as int) < old(self).table@[ii as int].paths@.len(),
            old(self).table@[ii as int].iface_bytes() =~= _iface_b@,
            old(self).table@[ii as int].paths@[pi as int].path_bytes() =~= _path_b@,
            old(self).table@[ii as int].paths@[pi as int].active == 1,
            old(self).table@[ii as int].paths@[pi as int].faulty || _expired@,
        ensures
            final(self).wf(),
            final(self).sealed_spec() == old(self).sealed_spec(),
            final(self).spec_next_gen() == old(self).spec_next_gen(),
            reachable(old(self).abstraction(), final(self).abstraction()),
            ({
                let old_t = old(self).view_interface(_iface_b@);
                let new_t = final(self).view_interface(_iface_b@);
                &&& res == Some(old_t[_path_b@].last())
                &&& (if old_t[_path_b@].len() > 1 {
                    new_t =~= old_t.insert(_path_b@, spec_pop_top(old_t[_path_b@]))
                } else {
                    new_t =~= old_t.remove(_path_b@)
                })
                &&& forall|other: SpecPath| !(other =~= _iface_b@) ==>
                    final(self).view_interface(other) =~= old(self).view_interface(other)
                &&& final(self).spec_active(_iface_b@, _path_b@) == 0
                &&& !final(self).spec_faulty(_iface_b@, _path_b@)
                &&& forall|x: SpecPath| spec_resolves(old_t, x) ==> (
                    spec_resolves(new_t, x)
                    || (spec_best_path(old_t, x) =~= _path_b@
                        && !spec_has_covered(old_t, _path_b@))
                )
            }),
    {
        let ghost old_t = old(self).view_interface(_iface_b@);
        proof {
            old(self).lemma_view_interface_at(ii as int);
            assert(Self::entry_mount_wf(
                old(self).table@[ii as int].paths@[pi as int],
                old(self).sealed,
                old(self).next_point,
                old(self).next_gen,
            ));
        }

        self.table[ii].paths[pi].active = 0;
        self.table[ii].paths[pi].faulty = false;
        self.table[ii].paths[pi].call_gens =
            Ghost(self.table@[ii as int].paths@[pi as int].call_gens@.drop_last());
        let removed = match self.table[ii].paths[pi].stack.pop() {
            Some(v) => v,
            None => {
                proof { assert(false); }
                return None;
            }
        };
        self.table[ii].paths[pi].impl_ids =
            Ghost(self.table@[ii as int].paths@[pi as int].impl_ids@.drop_last());

        if self.table[ii].paths[pi].stack.is_empty() {
            let _ = self.table[ii].paths.remove(pi);
            if self.table[ii].paths.is_empty() {
                let _ = self.table.remove(ii);
                proof {
                    assert(self.table@ =~= old(self).table@.remove(ii as int));
                    Self::lemma_unregister_remove_iface(old(self), self, ii as int);
                    Self::lemma_end_call_remove_iface_refines(old(self), self, ii as int, _expired@);
                    self.lemma_absent_entry_idle(_iface_b@, _path_b@);
                }
            } else {
                proof {
                    assert(self.table@[ii as int].paths@ =~= old(self).table@[ii as int].paths@.remove(pi as int));
                    Self::lemma_unregister_remove_path(old(self), self, ii as int, pi as int);
                    Self::lemma_end_call_remove_path_refines(old(self), self, ii as int, pi as int, _expired@);
                    self.lemma_absent_entry_idle(_iface_b@, _path_b@);
                }
            }
        } else {
            proof {
                assert(self.table@[ii as int].paths@[pi as int].call_gens@ =~= Seq::<Generation>::empty());
                Self::lemma_unregister_pop_nonempty(old(self), self, ii as int, pi as int);
                Self::lemma_end_call_pop_refines(old(self), self, ii as int, pi as int, _expired@);
                self.lemma_entry_spec_at(ii as int, pi as int);
            }
        }

        proof {
            let new_t = self.view_interface(_iface_b@);
            lemma_pop_table_r5(old_t, new_t, _path_b@);
        }
        Some(removed)
    }

    /// Ends one active call on the exact mount point `(interface, path)`.
    ///
    /// If `expired` is true, the mount point is marked faulty and refuses new calls; once the
    /// last active call on a faulty mount point returns, the top implementation is removed and
    /// returned so subsequent calls fall back to what it covered.
    pub fn end_call(&mut self, interface: &str, path: &str, expired: bool) -> (res: Option<I>)
        requires
            old(self).wf(),
        ensures
            final(self).wf(),
            final(self).sealed_spec() == old(self).sealed_spec(),
            final(self).spec_next_gen() == old(self).spec_next_gen(),
            reachable(old(self).abstraction(), final(self).abstraction()),
            ({
                let iface = interface.spec_bytes();
                let path_b = path.spec_bytes();
                let old_t = old(self).view_interface(iface);
                let new_t = final(self).view_interface(iface);
                let active = old(self).spec_active(iface, path_b);
                let faulty = old(self).spec_faulty(iface, path_b);
                if old_t.dom().contains(path_b) && active > 0 {
                    if active == 1 && (faulty || expired) {
                        &&& res == Some(old_t[path_b].last())
                        &&& (if old_t[path_b].len() > 1 {
                            new_t =~= old_t.insert(path_b, spec_pop_top(old_t[path_b]))
                        } else {
                            new_t =~= old_t.remove(path_b)
                        })
                        &&& forall|other: SpecPath| !(other =~= iface) ==>
                            final(self).view_interface(other) =~= old(self).view_interface(other)
                        &&& final(self).spec_active(iface, path_b) == 0
                        &&& !final(self).spec_faulty(iface, path_b)
                        &&& forall|x: SpecPath| spec_resolves(old_t, x) ==> (
                            spec_resolves(new_t, x)
                            || (spec_best_path(old_t, x) =~= path_b
                                && !spec_has_covered(old_t, path_b))
                        )
                    } else {
                        &&& res.is_none()
                        &&& forall|any_i: SpecPath|
                            final(self).view_interface(any_i) =~= old(self).view_interface(any_i)
                        &&& final(self).spec_active(iface, path_b) == active - 1
                        &&& final(self).spec_faulty(iface, path_b) == (faulty || expired)
                    }
                } else {
                    &&& res.is_none()
                    &&& forall|any_i: SpecPath|
                        final(self).view_interface(any_i) =~= old(self).view_interface(any_i)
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
        let (pi, found) = Self::find_path_pos(self.table[ii].paths.as_slice(), path.as_bytes());
        if !found {
            proof {
                old(self).lemma_path_pos_absent(ii as int, pi as int, path.spec_bytes());
                assert(old(self).table@[ii as int].iface_bytes() =~= interface.spec_bytes());
                assert(old(self).table@[ii as int].iface_bytes() == interface.spec_bytes());
                crate::ledger::model::lemma_reachable_refl(old(self).abstraction());
            }
            return None;
        }
        proof {
            old(self).lemma_entry_spec_at(ii as int, pi as int);
        }
        if self.table[ii].paths[pi].active == 0 {
            proof {
                crate::ledger::model::lemma_reachable_refl(old(self).abstraction());
            }
            return None;
        }

        let remaining = self.table[ii].paths[pi].active - 1;
        let now_faulty = self.table[ii].paths[pi].faulty || expired;
        if remaining == 0 && now_faulty {
            return self.end_call_fallback(
                ii,
                pi,
                Ghost(interface.spec_bytes()),
                Ghost(path.spec_bytes()),
                Ghost(expired),
            );
        }

        self.table[ii].paths[pi].active = remaining;
        self.table[ii].paths[pi].faulty = now_faulty;
        self.table[ii].paths[pi].call_gens =
            Ghost(self.table@[ii as int].paths@[pi as int].call_gens@.drop_last());
        proof {
            Self::lemma_end_call_keep_wf_view(old(self), self, ii as int, pi as int, expired);
            Self::lemma_end_call_keep_refines(old(self), self, ii as int, pi as int, expired);
            self.lemma_entry_spec_at(ii as int, pi as int);
        }
        None
    }
}

} // verus!
