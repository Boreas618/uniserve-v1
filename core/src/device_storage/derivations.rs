//! Derived storages: a worker has the server create a storage for a read-only key and fill it by
//! a Transfer Server task from tensors its epoch retains; the key is put in it, read-only, with
//! the worker's retainer, only when the backend reports that every copy of the task landed
//! (`Derive` and `DeriveEnd` of `DeviceStorage.tla`). Until then nothing lies in the storage, so
//! no reader maps partial bytes.

use vstd::prelude::*;

#[cfg(verus_keep_ghost)]
use super::actions::*;
#[cfg(verus_keep_ghost)]
use super::ledger::*;
#[cfg(verus_keep_ghost)]
use super::moves::*;
use super::ops::*;
#[cfg(verus_keep_ghost)]
use super::retention::*;
#[cfg(verus_keep_ghost)]
use super::spec::*;
#[cfg(verus_keep_ghost)]
use super::tensors::*;
use super::types::*;

verus! {

broadcast use {
    vstd::set_lib::group_set_lib_default,
    vstd::seq_lib::group_seq_properties,
};

/// Whether every tensor `sources` names is held, read-only when `shared`, and retained by `ret`.
pub(crate) open spec fn sources_held(s: DeviceStorageSpec, sources: Set<TensorId>, ret: Retainer, shared: bool) -> bool {
    forall|x: TensorId| #[trigger] sources.contains(x) ==> {
        &&& s.tensors.contains_key(x)
        &&& shared ==> s.tensors[x].access == TensorAccess::Shared
        &&& s.tensors[x].retainers.contains(ret)
    }
}

/// A derivation of `key` at `location` from `sources` into storage `s` is the step a `Derive`
/// names.
pub(crate) proof fn lemma_take_derive(
    pre: DeviceStorageSpec,
    post: DeviceStorageSpec,
    proc_id: ProcId,
    s: StorageId,
    key: TensorKey,
    location: LocationId,
    bytes: u64,
    len: u64,
    sources: Vec<TensorId>,
    meta: Vec<u8>,
    tag: u64,
)
    requires
        spec_derive(pre, post, proc_id, s, key, location, bytes as nat, len as nat, sources@.to_set()),
    ensures
        spec_take(pre, post, Input::Derive { proc_id, key, location, bytes, len, sources, meta, tag }),
{
    // `spec_take` reads the input's fields through its pattern: name them the same way so the
    // witness matches the existential's trigger.
    let input = Input::Derive { proc_id, key, location, bytes, len, sources, meta, tag };
    match input {
        Input::Derive { proc_id: p, key: k, location: l, bytes: b, len: ln, sources: srcs, .. } => {
            assert(spec_derive(pre, post, p, s, k, l, b as nat, ln as nat, srcs@.to_set()));
        }
        _ => {}
    }
}

/// A step that creates storage `dv.storage` for a derivation, frees none and starts no fence,
/// answered by its derivation alone, makes the effects it states.
pub(crate) proof fn lemma_effects_derive(pre: DeviceStorageSpec, post: DeviceStorageSpec, out: Seq<Output>, dv: Derive)
    requires
        !pre.storages.contains_key(dv.storage),
        post.storages.contains_key(dv.storage),
        post.storages[dv.storage].location == dv.location,
        post.storages[dv.storage].size == dv.bytes as nat,
        spec_deriving(post.storages[dv.storage].state),
        forall|t: StorageId| #[trigger] pre.storages.contains_key(t) ==> post.storages.contains_key(t),
        forall|t: StorageId| #[trigger] post.storages.contains_key(t) && t != dv.storage ==> pre.storages.contains_key(t),
        post.procs == pre.procs,
        post.sessions == pre.sessions,
        out == seq![Output::Derive(dv)],
    ensures
        spec_effects(pre, post, out),
{
    assert(out[0] == Output::Derive(dv));
    assert forall|s: StorageId| created_deriving(pre, post, s) implies exists|i: int| 0 <= i < out.len() && match #[trigger] out[i] {
        Output::Derive(d) => d.storage == s,
        _ => false,
    } by {
        assert(s == dv.storage);
    };
    assert forall|s: StorageId, m: bool| !created_for(pre, post, s, m) by {
        if created_for(pre, post, s, m) {
            assert(s == dv.storage);
        }
    };
}

/// A storage's derivation taken out of its record changes nothing the invariant or a quota
/// reads: the storage keeps its location, owner, size and lifecycle.
pub(crate) proof fn lemma_derivation_taken(pre: DeviceStorageSpec, mid: DeviceStorageSpec, s: StorageId)
    requires
        pre.spec_inv(),
        pre.storages.contains_key(s),
        mid == (DeviceStorageSpec {
            storages: pre.storages.insert(s, SpecStorage { derive: None, ..pre.storages[s] }),
            ..pre
        }),
    ensures
        mid.spec_inv(),
        forall|d: DeploymentId, g: LocationId| #[trigger] mid.storage_bytes(d, g) == pre.storage_bytes(d, g),
        forall|d: DeploymentId, g: LocationId| #[trigger] mid.usage(d, g) == pre.usage(d, g),
        forall|g: LocationId| #[trigger] mid.device_usage(g) == pre.device_usage(g),
{
    assert forall|t: StorageId| #[trigger] mid.storages.contains_key(t) implies {
        &&& pre.storages.contains_key(t)
        &&& mid.storages[t].location == pre.storages[t].location
        &&& mid.storages[t].owner == pre.storages[t].owner
        &&& mid.storages[t].size == pre.storages[t].size
        &&& mid.storages[t].state == pre.storages[t].state
    } by {};
    assert(mid.storages.dom() =~= pre.storages.dom());
    assert forall|d: DeploymentId, g: LocationId| #[trigger] mid.storage_bytes(d, g) == pre.storage_bytes(d, g) by {
        assert(mid.storages_of(d, g) =~= pre.storages_of(d, g));
        lemma_set_sum_eq(
            mid.storages_of(d, g),
            pre.storages_of(d, g),
            |t: StorageId| mid.storages[t].size,
            |t: StorageId| pre.storages[t].size,
        );
    };
    assert forall|d: DeploymentId, g: LocationId|
        #![trigger mid.usage(d, g)]
        #![trigger mid.shrinks_at(pre, d, g)]
        #![trigger pre.shrinks_at(mid, d, g)]
        mid.usage(d, g) == pre.usage(d, g) && mid.shrinks_at(pre, d, g) && pre.shrinks_at(mid, d, g)
    by {
        lemma_usage_storages(pre, mid, d, g);
    };
    assert(mid.dep_and_quota_inv());
    assert(mid.proc_inv());
    assert(mid.tensor_inv());
    assert(mid.reserved_live());
    assert forall|d: DeploymentId, g: LocationId| mid.gpu_locations.contains(g) implies mid.fits(d, g) by {
        assert(pre.fits(d, g));
    };
    assert forall|g: LocationId| #[trigger] mid.device_usage(g) == pre.device_usage(g) by {
        lemma_device_usage_le(pre, mid, g);
        lemma_device_usage_le(mid, pre, g);
    };
    lemma_device_kept(pre, mid, None);
    lemma_outside_unchanged(pre, mid);
}

/// Proves a `Derive` step's invariant, effects, and `spec_take` from pure spec states.
proof fn lemma_do_derive_step(
    pre: DeviceStorageSpec,
    post: DeviceStorageSpec,
    proc_id: ProcId,
    d: DeploymentId,
    s: StorageId,
    key: TensorKey,
    location: LocationId,
    bytes: u64,
    len: u64,
    given_sources: Vec<TensorId>,
    given_meta: Vec<u8>,
    tag: u64,
    q0: Seq<Output>,
    q1: Seq<Output>,
)
    requires
        pre.spec_inv(),
        len <= bytes,
        pre.is_connected(proc_id),
        pre.is_held(proc_id),
        pre.procs[proc_id].identity.deployment == d,
        sources_held(pre, given_sources@.to_set(), pre.retainer_of(proc_id), true),
        !pre.tensors.contains_key((key, location)),
        !pre.storages.contains_key(s),
        pre.gpu_locations.contains(location) ==> forall|e: EpochId|
            #[trigger] pre.limits.contains_key((d, location, e)) && pre.limits[(d, location, e)] > 0
                ==> pre.usage(d, location) + bytes <= pre.limits[(d, location, e)],
        pre.device_room.contains_key(location) ==>
            pre.device_usage(location) + bytes <= pre.device_room[location],
        post == (DeviceStorageSpec {
            storages: pre.storages.insert(s, SpecStorage {
                location,
                size: bytes as nat,
                owner: d,
                state: StorageState::Allocating(StorageHolder::Derive(proc_id)),
                origin: None,
                derive: Some((key, len as nat, given_sources@.to_set())),
            }),
            ..pre
        }),
        q1 == q0.push(Output::Derive(Derive { storage: s, location, bytes, tag })),
    ensures
        post.spec_inv(),
        grew(q0, q1),
        spec_effects(pre, post, appended(q0, q1)),
        spec_take(pre, post, Input::Derive {
            proc_id,
            key,
            location,
            bytes,
            len,
            sources: given_sources,
            meta: given_meta,
            tag,
        }),
{
    let srcs = given_sources@.to_set();
    let st = SpecStorage {
        location,
        size: bytes as nat,
        owner: d,
        state: StorageState::Allocating(StorageHolder::Derive(proc_id)),
        origin: None,
        derive: Some((key, len as nat, srcs)),
    };
    let out0 = Output::Derive(Derive { storage: s, location, bytes, tag });
    lemma_storage_fits(pre, post, s, st, 0);
    assert(spec_derive(pre, post, proc_id, s, key, location, bytes as nat, len as nat, srcs));
    lemma_step_derive_preserves(pre, post, proc_id, s, key, location, bytes as nat, len as nat, srcs);
    lemma_grew_refl(q0);
    lemma_grew_push(q0, q0, out0);
    let out = appended(q0, q1);
    assert(out =~= seq![out0]);
    lemma_effects_derive(pre, post, out, Derive { storage: s, location, bytes, tag });
    lemma_take_derive(pre, post, proc_id, s, key, location, bytes, len, given_sources, given_meta, tag);
}

/// Proves that publishing a derivation keeps its quota and calibrated GPU room.
proof fn lemma_publish_derived_fits(
    mid: DeviceStorageSpec,
    post: DeviceStorageSpec,
    s: StorageId,
    holder: ProcId,
    owner: DeploymentId,
    location: LocationId,
    size: u64,
    observed: u64,
    key: TensorKey,
    len: u64,
)
    requires
        mid.spec_inv(),
        mid.storages.contains_key(s),
        mid.storages[s].location == location,
        mid.storages[s].owner == owner,
        mid.storages[s].size == size as nat,
        mid.gpu_locations.contains(location) ==> forall|e: EpochId|
            #[trigger] mid.limits.contains_key((owner, location, e))
            && mid.limits[(owner, location, e)] > 0
                ==> mid.usage(owner, location) - size + observed
                    <= mid.limits[(owner, location, e)],
        mid.device_room.contains_key(location) ==>
            mid.device_usage(location) - size + observed <= mid.device_room[location],
        post == (DeviceStorageSpec {
            tensors: mid.tensors.insert((key, location), spec_derived_tensor(mid, s, holder, len as nat)),
            storages: mid.storages.insert(
                s,
                SpecStorage { size: observed as nat, state: StorageState::Retained, ..mid.storages[s] },
            ),
            ..mid
        }),
    ensures
        spec_fits_at(post, owner, location),
        post.device_fits(location),
{
    let st = SpecStorage { size: observed as nat, state: StorageState::Retained, ..mid.storages[s] };
    let stored = DeviceStorageSpec { storages: post.storages, ..mid };
    lemma_storage_fits(mid, stored, s, st, size as nat);
    lemma_usage_frame(mid, post, owner, location);
    lemma_usage_storages(mid, stored, owner, location);
    assert(post.storages_of(owner, location) =~= stored.storages_of(owner, location));
    lemma_set_sum_eq(
        post.storages_of(owner, location),
        stored.storages_of(owner, location),
        |t: StorageId| post.storages[t].size,
        |t: StorageId| stored.storages[t].size,
    );
    assert(post.storage_bytes(owner, location) == stored.storage_bytes(owner, location));
    assert(post.usage(owner, location) == stored.usage(owner, location));
    assert(spec_fits_at(post, owner, location));
    lemma_same_device_usage(stored, post, location);
    assert(post.device_fits(location));
}

impl DeviceStorage {
    /// Whether every tensor of `sources` is held, read-only when `shared`, and retained by `ret`.
    pub(crate) fn sources_retained(&self, sources: &Vec<TensorId>, ret: Retainer, shared: bool) -> (res: bool)
        requires
            self.wf_struct(),
        ensures
            res == sources_held(self.spec_view(), sources@.to_set(), ret, shared),
    {
        let ghost sv = self.spec_view();
        proof {
            assert(self.tensors.map_view().dom() =~= self.tensors.dom_spec());
        }
        let mut i: usize = 0;
        while i < sources.len()
            invariant
                self.wf_struct(),
                sv == self.spec_view(),
                self.tensors.map_view().dom() =~= self.tensors.dom_spec(),
                0 <= i <= sources@.len(),
                forall|j: int| 0 <= j < i ==> {
                    let x = #[trigger] sources@[j];
                    &&& sv.tensors.contains_key(x)
                    &&& shared ==> sv.tensors[x].access == TensorAccess::Shared
                    &&& sv.tensors[x].retainers.contains(ret)
                },
            decreases sources@.len() - i,
        {
            let x = sources[i];
            proof {
                assert(sources@.to_set().contains(x));
            }
            match self.tensors.get(&x) {
                Some(t) => {
                    proof {
                        assert(sv.tensors[x] == t.spec_view());
                    }
                    if shared && !matches!(t.access, TensorAccess::Shared) {
                        return false;
                    }
                    if !vec_set_contains(&t.retainers, ret) {
                        return false;
                    }
                },
                None => {
                    return false;
                },
            }
            i += 1;
        }
        proof {
            assert forall|x: TensorId| #[trigger] sources@.to_set().contains(x) implies {
                &&& sv.tensors.contains_key(x)
                &&& shared ==> sv.tensors[x].access == TensorAccess::Shared
                &&& sv.tensors[x].retainers.contains(ret)
            } by {
                let j = choose|j: int| 0 <= j < sources@.len() && sources@[j] == x;
            };
        }
        true
    }

    pub(crate) fn do_derive(
        &mut self,
        proc_id: ProcId,
        target: (TensorKey, LocationId, u64, u64),
        sources: Vec<TensorId>,
        meta: Vec<u8>,
        tag: u64,
    )
        requires
            old(self).wf_struct(),
            old(self).spec_view().spec_inv(),
        ensures
            stepped(
                *old(self),
                *final(self),
                Input::Derive {
                    proc_id,
                    key: target.0,
                    location: target.1,
                    bytes: target.2,
                    len: target.3,
                    sources,
                    meta,
                    tag,
                },
            ),
    {
        let (key, location, bytes, len) = target;
        let ghost given_sources = sources;
        let ghost given_meta = meta;
        if len > bytes {
            self.refuse(Refusal::NotDerivable);
            return;
        }
        if !self.is_connected(proc_id) {
            self.refuse(Refusal::UnknownProcess);
            return;
        }
        if !self.is_held(proc_id) {
            self.refuse(Refusal::UnheldEpoch);
            return;
        }
        let p_idx = match self.find_proc(proc_id) {
            Some(i) => i,
            None => {
                self.refuse(Refusal::UnknownProcess);
                return;
            }
        };
        let d = self.procs[p_idx].1.identity.deployment;
        let ret: Retainer = (d, self.procs[p_idx].1.identity.scope, self.procs[p_idx].1.epoch);
        let ghost pre = old(self).spec_view();
        proof {
            assert(pre.procs[proc_id].identity.deployment == d);
            assert(pre.retainer_of(proc_id) == ret);
        }
        // Every source is a read-only tensor the worker's scope and epoch retains: a get before.
        // A derivation that reads another host's storage alone names none.
        if !self.sources_retained(&sources, ret, true) {
            self.refuse(Refusal::NotDerivable);
            return;
        }
        proof {
            assert(self.tensors.map_view().dom() =~= self.tensors.dom_spec());
        }
        if self.tensors.contains_key(&(key, location)) {
            self.refuse(Refusal::StorageExists);
            return;
        }
        if !self.admits(d, location, 0, bytes) {
            self.refuse(Refusal::QuotaExceeded);
            return;
        }
        if !self.device_admits(location, 0, bytes) {
            self.refuse(Refusal::DeviceExceeded);
            return;
        }
        let s = match self.fresh_storage() {
            Some(s) => s,
            None => {
                self.refuse(Refusal::Overflow);
                return;
            }
        };
        let ghost q0 = self.queued();
        proof {
            assert(self.spec_view() == pre);
            assert(q0 == old(self).queued());
        }
        // The copies of a key are looked for at every location a storage was asked for at.
        self.ensure_location(location);
        let ghost srcs = sources@.to_set();
        let derivation = Derivation { key, len, sources, meta, tag };
        self.add_storage(s, (location, bytes, d), StorageState::Allocating(StorageHolder::Derive(proc_id)), None, Some(derivation));
        self.outputs.push_back(Output::Derive(Derive { storage: s, location, bytes, tag }));
        proof {
            let post = self.spec_view();
            let st = SpecStorage {
                location,
                size: bytes as nat,
                owner: d,
                state: StorageState::Allocating(StorageHolder::Derive(proc_id)),
                origin: None,
                derive: Some((key, len as nat, srcs)),
            };
            assert(post.storages =~= pre.storages.insert(s, st));
            assert(post == (DeviceStorageSpec { storages: post.storages, ..pre }));
            lemma_do_derive_step(pre, post, proc_id, d, s, key, location, bytes, len, given_sources, given_meta, tag, q0, self.queued());
        }
    }

    /// Why derivation `s` of `holder`, `size` bytes long as asked, of `owner` at `location`, for
    /// `key` from `sources`, does not publish with the allocator's `bytes` (`None`: its copy did
    /// not complete), if it does not.
    pub(crate) fn derived_refusal(
        &self,
        holder: ProcId,
        storage_spec: (DeploymentId, LocationId, u64),
        key: TensorKey,
        sources: &Vec<TensorId>,
        bytes: Option<u64>,
    ) -> (res: Option<Refusal>)
        requires
            self.wf_struct(),
            self.spec_view().spec_inv(),
            storage_spec.2 as nat <= self.spec_view().storage_bytes(storage_spec.0, storage_spec.1),
            storage_spec.2 as nat <= self.spec_view().device_usage(storage_spec.1),
        ensures
            res is None ==> match bytes {
                Some(observed) => {
                    &&& storage_spec.2 <= observed
                    &&& self.spec_view().is_connected(holder)
                    &&& self.spec_view().is_held(holder)
                    &&& self.spec_view().procs[holder].identity.deployment == storage_spec.0
                    &&& !self.spec_view().tensors.contains_key((key, storage_spec.1))
                    &&& sources_held(self.spec_view(), sources@.to_set(), self.spec_view().retainer_of(holder), false)
                    &&& self.spec_view().storage_bytes(storage_spec.0, storage_spec.1) - storage_spec.2 + observed <= u64::MAX
                    &&& self.spec_view().gpu_locations.contains(storage_spec.1) ==> forall|e: EpochId|
                        #[trigger] self.spec_view().limits.contains_key((storage_spec.0, storage_spec.1, e))
                        && self.spec_view().limits[(storage_spec.0, storage_spec.1, e)] > 0
                            ==> self.spec_view().usage(storage_spec.0, storage_spec.1) - storage_spec.2 + observed
                                <= self.spec_view().limits[(storage_spec.0, storage_spec.1, e)]
                    &&& self.spec_view().device_room.contains_key(storage_spec.1) ==>
                        self.spec_view().device_usage(storage_spec.1) - storage_spec.2 + observed
                            <= self.spec_view().device_room[storage_spec.1]
                }
                None => false,
            },
    {
        let (owner, location, size) = storage_spec;
        let observed = match bytes {
            None => return Some(Refusal::CopyFailed),
            Some(b) => b,
        };
        if observed < size {
            return Some(Refusal::CopyFailed);
        }
        if !self.is_connected(holder) {
            return Some(Refusal::UnknownProcess);
        }
        if !self.is_held(holder) {
            return Some(Refusal::UnheldEpoch);
        }
        let p_idx = match self.find_proc(holder) {
            Some(i) => i,
            None => return Some(Refusal::UnknownProcess),
        };
        let d = self.procs[p_idx].1.identity.deployment;
        if d != owner {
            return Some(Refusal::UnknownProcess);
        }
        let ret: Retainer = (d, self.procs[p_idx].1.identity.scope, self.procs[p_idx].1.epoch);
        proof {
            assert(self.spec_view().retainer_of(holder) == ret);
            assert(self.tensors.map_view().dom() =~= self.tensors.dom_spec());
        }
        if self.tensors.contains_key(&(key, location)) {
            return Some(Refusal::StorageExists);
        }
        if !self.sources_retained(sources, ret, false) {
            return Some(Refusal::NotDerivable);
        }
        if !self.admits(owner, location, size, observed) {
            return Some(Refusal::QuotaExceeded);
        }
        if !self.device_admits(location, size, observed) {
            return Some(Refusal::DeviceExceeded);
        }
        None
    }

    /// Frees derivation `s`'s storage, which no tensor lies in, answering `reason`.
    pub(crate) fn fail_derived(&mut self, s: StorageId, reason: Refusal)
        requires
            old(self).wf_struct(),
            old(self).spec_view().spec_inv(),
            old(self).spec_view().storages.contains_key(s),
            old(self).spec_view().storages[s].pending(),
        ensures
            final(self).wf_struct(),
            final(self).spec_view() == (DeviceStorageSpec {
                storages: old(self).spec_view().storages.remove(s),
                ..old(self).spec_view()
            }),
            grew(old(self).queued(), final(self).queued()),
            released_ok(old(self).spec_view(), final(self).spec_view(), seq![s], 0),
            appended(old(self).queued(), final(self).queued()).len() == 2,
            appended(old(self).queued(), final(self).queued())[0] == (Output::Refused { reason }),
            match appended(old(self).queued(), final(self).queued())[1] {
                Output::Release(r) => r.storages@ == seq![s],
                _ => false,
            },
    {
        let ghost pre = old(self).spec_view();
        proof {
            lemma_pending_empty(*self, s);
        }
        self.remove_storage(s);
        let mut freed: Vec<StorageId> = Vec::new();
        freed.push(s);
        let ghost rel = freed@;
        self.answer(Output::Refused { reason }, freed);
        proof {
            let post = self.spec_view();
            assert(post.storages =~= pre.storages.remove(s));
            assert(rel =~= seq![s]);
            assert(released_ok(pre, post, rel, 0)) by {
                assert(rel[0] == s);
                assert forall|t: StorageId| pre.storages.contains_key(t) && !post.storages.contains_key(t) implies
                    exists|i: int| 0 <= i < rel.len() && #[trigger] rel[i] == t by {
                    assert(rel[0] == t);
                };
            };
        }
    }

    /// Puts derivation `s`'s key, `derivation.key`, in its storage at `location`: the storage is
    /// retained at its `observed` size and the key lies in it, read-only, the whole storage as
    /// asked (`size`), retained by its worker `holder`'s scope and epoch alone.
    pub(crate) fn publish_derived(
        &mut self,
        s: StorageId,
        holder: ProcId,
        storage_spec: (DeploymentId, LocationId, u64),
        observed: u64,
        derivation: Derivation,
    )
        requires
            old(self).wf_struct(),
            old(self).spec_view().spec_inv(),
            old(self).spec_view().storages.contains_key(s),
            old(self).spec_view().storages[s].location == storage_spec.1,
            old(self).spec_view().storages[s].owner == storage_spec.0,
            old(self).spec_view().storages[s].size == storage_spec.2 as nat,
            old(self).spec_view().storages[s].pending(),
            derivation.len <= storage_spec.2,
            storage_spec.2 <= observed,
            old(self).spec_view().is_connected(holder),
            old(self).spec_view().procs[holder].identity.deployment == storage_spec.0,
            !old(self).spec_view().tensors.contains_key((derivation.key, storage_spec.1)),
            old(self).spec_view().storage_bytes(storage_spec.0, storage_spec.1) - storage_spec.2 + observed <= u64::MAX,
            old(self).spec_view().gpu_locations.contains(storage_spec.1) ==> forall|e: EpochId|
                #[trigger] old(self).spec_view().limits.contains_key((storage_spec.0, storage_spec.1, e))
                && old(self).spec_view().limits[(storage_spec.0, storage_spec.1, e)] > 0
                    ==> old(self).spec_view().usage(storage_spec.0, storage_spec.1) - storage_spec.2 + observed
                        <= old(self).spec_view().limits[(storage_spec.0, storage_spec.1, e)],
            old(self).spec_view().device_room.contains_key(storage_spec.1) ==>
                old(self).spec_view().device_usage(storage_spec.1) - storage_spec.2 + observed
                    <= old(self).spec_view().device_room[storage_spec.1],
        ensures
            final(self).wf_struct(),
            final(self).spec_view() == (DeviceStorageSpec {
                tensors: old(self).spec_view().tensors.insert(
                    (derivation.key, storage_spec.1),
                    spec_derived_tensor(old(self).spec_view(), s, holder, derivation.len as nat),
                ),
                storages: old(self).spec_view().storages.insert(
                    s,
                    SpecStorage { size: observed as nat, state: StorageState::Retained, ..old(self).spec_view().storages[s] },
                ),
                ..old(self).spec_view()
            }),
            spec_fits_at(final(self).spec_view(), storage_spec.0, storage_spec.1),
            final(self).spec_view().device_fits(storage_spec.1),
            grew(old(self).queued(), final(self).queued()),
            appended(old(self).queued(), final(self).queued()) == seq![Output::Done(Done::Derived { tag: derivation.tag })],
    {
        let (owner, location, _size) = storage_spec;
        let ghost mid = old(self).spec_view();
        let p_idx = match self.find_proc(holder) {
            Some(i) => i,
            None => {
                proof { assert(false); }
                return;
            }
        };
        let ep = self.procs[p_idx].1.epoch;
        let ret: Retainer = (owner, self.procs[p_idx].1.identity.scope, ep);
        proof {
            assert(mid.retainer_of(holder) == ret);
            assert(mid.procs[holder].epoch == ep);
        }
        self.update_storage(s, observed, StorageState::Retained);
        let mut retainers: Vec<Retainer> = Vec::new();
        retainers.push(ret);
        let tag = derivation.tag;
        let len = derivation.len;
        let x = (derivation.key, location);
        let rec = TensorRecord {
            access: TensorAccess::Shared,
            retainers,
            publisher: (owner, ep),
            writer: None,
            standby: Vec::new(),
            storage: s,
            wrote: Vec::new(),
            offset: 0,
            len,
            meta: derivation.meta,
        };
        proof {
            assert(rec.retainers@.to_set() =~= Set::empty().insert(ret));
            assert(rec.standby@.to_set() =~= Set::<ProcId>::empty());
            assert(rec.wrote@.to_set() =~= Set::<ProcId>::empty());
            assert(rec.spec_view() == spec_derived_tensor(mid, s, holder, len as nat));
            assert(rec.wf());
        }
        // The copies of a key are looked for at every location a storage was asked for at.
        self.ensure_location(location);
        self.insert_tensor(x, rec);
        self.answer(Output::Done(Done::Derived { tag }), Vec::new());
        proof {
            let post = self.spec_view();
            let st = SpecStorage { size: observed as nat, state: StorageState::Retained, ..mid.storages[s] };
            assert(post.storages =~= mid.storages.insert(s, st));
            assert(post.tensors =~= mid.tensors.insert(x, spec_derived_tensor(mid, s, holder, len as nat)));
            assert(post == (DeviceStorageSpec { tensors: post.tensors, storages: post.storages, ..mid }));
            lemma_publish_derived_fits(mid, post, s, holder, owner, location, _size, observed, x.0, len);
        }
    }

    pub(crate) fn do_derived(&mut self, dv: Derived)
        requires
            old(self).wf_struct(),
            old(self).spec_view().spec_inv(),
        ensures
            stepped(*old(self), *final(self), Input::Derived(dv)),
    {
        let s = dv.storage;
        let ghost pre = old(self).spec_view();
        let ghost observed_nat = match dv.bytes {
            Some(b) => Some(b as nat),
            None => None,
        };
        proof {
            assert(self.storages.map_view().dom() =~= self.storages.dom_spec());
        }
        let (location, owner, size, holder) = match self.storages.get(&s) {
            Some(rec) => match (rec.state, &rec.derivation) {
                (StorageState::Allocating(StorageHolder::Derive(p)), Some(_)) => (rec.location, rec.owner, rec.size, p),
                _ => {
                    self.refuse(Refusal::Unanswered);
                    return;
                }
            },
            None => {
                self.refuse(Refusal::Unanswered);
                return;
            }
        };
        proof {
            assert(pre.storages.contains_key(s));
            assert(pre.storages[s].state == StorageState::Allocating(StorageHolder::Derive(holder)));
            assert(pre.storages[s].derive is Some);
            lemma_storage_bytes_member(pre, s);
        }
        // The derivation's key and sources leave its record; the storage keeps its other facts.
        let taken = self.take_derivation(s);
        let derivation = match taken {
            Some(d) => d,
            None => {
                proof { assert(false); }
                return;
            }
        };
        let ghost mid = self.spec_view();
        let ghost srcs = derivation.sources@.to_set();
        proof {
            assert(pre.storages[s].derive == Some((derivation.key, derivation.len as nat, srcs)));
            assert(derivation.len as nat <= pre.storages[s].size);
            assert(mid.storages =~= pre.storages.insert(s, SpecStorage { derive: None, ..pre.storages[s] }));
            assert(mid == (DeviceStorageSpec { storages: mid.storages, ..pre }));
            lemma_derivation_taken(pre, mid, s);
            lemma_storage_device_member(mid, s);
        }
        let refusal = self.derived_refusal(holder, (owner, location, size), derivation.key, &derivation.sources, dv.bytes);
        match refusal {
            Some(reason) => {
                // The derivation publishes nothing: its storage goes, and its descriptor closes.
                self.fail_derived(s, reason);
                proof {
                    let post = self.spec_view();
                    assert(post.storages =~= pre.storages.remove(s));
                    assert(post == (DeviceStorageSpec { storages: post.storages, ..pre }));
                    assert(spec_derived(pre, post, s, observed_nat));
                    lemma_step_derived_preserves(pre, post, s, observed_nat);
                    let rel = seq![s];
                    assert(released_ok(pre, post, rel, 0)) by {
                        assert forall|t: StorageId| pre.storages.contains_key(t) && !post.storages.contains_key(t) implies
                            exists|i: int| 0 <= i < rel.len() && #[trigger] rel[i] == t by {
                            assert(rel[0] == t);
                        };
                    };
                    let out = appended(old(self).queued(), self.queued());
                    lemma_effects_released(pre, post, pre, rel, out);
                }
            }
            None => {
                let observed = match dv.bytes {
                    Some(b) => b,
                    None => {
                        proof { assert(false); }
                        0
                    }
                };
                let ghost tag = derivation.tag;
                let ghost key = derivation.key;
                let ghost len = derivation.len as nat;
                self.publish_derived(s, holder, (owner, location, size), observed, derivation);
                proof {
                    let post = self.spec_view();
                    assert(spec_derived_tensor(mid, s, holder, len) == spec_derived_tensor(pre, s, holder, len));
                    let st = SpecStorage { size: observed as nat, state: StorageState::Retained, derive: None, ..pre.storages[s] };
                    assert(post.storages =~= pre.storages.insert(s, st));
                    assert(post.tensors =~= pre.tensors.insert((key, location), spec_derived_tensor(pre, s, holder, len)));
                    assert(post == (DeviceStorageSpec { tensors: post.tensors, storages: post.storages, ..pre }));
                    assert(spec_derive_ok(pre, s, observed as nat));
                    assert(spec_derived(pre, post, s, Some(observed as nat)));
                    lemma_step_derived_preserves(pre, post, s, Some(observed as nat));
                    let out = appended(old(self).queued(), self.queued());
                    assert(out =~= seq![Output::Done(Done::Derived { tag })]);
                    lemma_effects_quiet(pre, post, out);
                }
            }
        }
    }
}

} // verus!
