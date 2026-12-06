//! Read-only queries of the ledger: what the Storage Server reports and maps from. None decides
//! anything; every decision is a step of the machine ([`DeviceStorage::take`]).

use vstd::prelude::*;

#[cfg(verus_keep_ghost)]
use crate::machine::Machine;

#[cfg(verus_keep_ghost)]
use super::actions::*;
use super::image::clone_derivation;
#[cfg(verus_keep_ghost)]
use super::ledger::*;
#[cfg(verus_keep_ghost)]
use super::ops::*;
#[cfg(verus_keep_ghost)]
use super::spec::*;
use super::types::*;

verus! {

broadcast use {
    vstd::set_lib::group_set_lib_default,
    vstd::seq_lib::group_seq_properties,
};

/// The quota of a deployment at a location, as the ledger counts it: the parts of its usage and
/// its strictest stated limit.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Quota {
    /// The strictest positive limit stated for it, if any.
    pub limit: Option<u64>,
    /// The bytes of the storages it owns there, each at the size its allocator observed.
    pub storages: u64,
    /// Its processes' reservations there and what its lost processes left (the largest of each
    /// scope, epoch and item); `None` past `u64::MAX`.
    pub reservations: Option<u64>,
    /// The Transfer Server's reservations there; `None` past `u64::MAX`.
    pub transfer: Option<u64>,
}

impl Quota {
    /// The usage the limit holds: storages, reservations and the Transfer Server's reservations;
    /// `None` past `u64::MAX`.
    pub fn usage(&self) -> (res: Option<u64>)
        ensures
            match (res, self.reservations, self.transfer) {
                (Some(u), Some(r), Some(t)) => u as nat == self.storages as nat + r as nat + t as nat,
                (Some(_), _, _) => false,
                _ => true,
            },
    {
        let r = match self.reservations {
            Some(r) => r,
            None => return None,
        };
        let t = match self.transfer {
            Some(t) => t,
            None => return None,
        };
        match self.storages.checked_add(r) {
            Some(sr) => sr.checked_add(t),
            None => None,
        }
    }
}

/// What the ledger counts on one GPU across every deployment and the Transfer Server, and the
/// room the GPU had as the server started.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Device {
    /// The bytes the GPU had free as the server started ([`Input::Calibrate`]), if calibrated.
    pub room: Option<u64>,
    /// The bytes of the storages every deployment owns there; `None` past `u64::MAX`.
    pub storages: Option<u64>,
    /// Every deployment's reservations there, inside its quota and outside it; `None` past
    /// `u64::MAX`.
    pub reservations: Option<u64>,
    /// The Transfer Server's reservations there; `None` past `u64::MAX`.
    pub transfer: Option<u64>,
}

impl Device {
    /// Everything the ledger counts on the GPU: storages, reservations and the Transfer Server's
    /// reservations; `None` past `u64::MAX`.
    pub fn usage(&self) -> (res: Option<u64>)
        ensures
            match (res, self.storages, self.reservations, self.transfer) {
                (Some(u), Some(s), Some(r), Some(t)) => u as nat == s as nat + r as nat + t as nat,
                (Some(_), _, _, _) => false,
                _ => true,
            },
    {
        let s = match self.storages {
            Some(s) => s,
            None => return None,
        };
        let r = match self.reservations {
            Some(r) => r,
            None => return None,
        };
        let t = match self.transfer {
            Some(t) => t,
            None => return None,
        };
        match s.checked_add(r) {
            Some(sr) => sr.checked_add(t),
            None => None,
        }
    }
}

impl DeviceStorage {
    /// Storage `s`, if the ledger holds it.
    pub fn storage(&self, s: StorageId) -> (res: Option<StorageImage>)
        requires
            self.inv(),
        ensures
            res.is_some() == self.abstract_state().storages.contains_key(s),
            match res {
                Some(r) => self.abstract_state().storages[s] == r.spec_view(),
                None => true,
            },
    {
        proof {
            self.lemma_inv();
            self.lemma_abstract_state();
            assert(self.storages.map_view().dom() =~= self.storages.dom_spec());
        }
        match self.storages.get(&s) {
            Some(rec) => Some(StorageImage {
                location: rec.location,
                size: rec.size,
                owner: rec.owner,
                state: rec.state,
                origin: rec.origin,
                derivation: clone_derivation(&rec.derivation),
            }),
            None => None,
        }
    }

    /// The copy of `key` at `location`, if the ledger holds one.
    pub fn tensor(&self, key: TensorKey, location: LocationId) -> (res: Option<&TensorRecord>)
        requires
            self.inv(),
        ensures
            res.is_some() == self.abstract_state().tensors.contains_key((key, location)),
            match res {
                Some(t) => {
                    let st = self.abstract_state().tensors[(key, location)];
                    &&& st.access == t.access
                    &&& st.publisher == t.publisher
                    &&& st.writer == t.writer
                    &&& st.storage == t.storage
                    &&& st.offset == t.offset as nat
                    &&& st.len == t.len as nat
                },
                None => true,
            },
    {
        proof {
            self.lemma_inv();
            self.lemma_abstract_state();
            assert(self.tensors.map_view().dom() =~= self.tensors.dom_spec());
        }
        self.tensors.get(&(key, location))
    }

    /// The locations of the copies of `key`, each once.
    pub fn copies(&self, key: TensorKey) -> (res: Vec<LocationId>)
        requires
            self.inv(),
        ensures
            forall|g: LocationId| #[trigger] res@.contains(g) <==> self.abstract_state().tensors.contains_key((key, g)),
    {
        proof {
            self.lemma_inv();
            self.lemma_abstract_state();
        }
        let ghost sv = self.spec_view();
        let mut out: Vec<LocationId> = Vec::new();
        let mut i: usize = 0;
        while i < self.locations.len()
            invariant
                self.wf_struct(),
                sv == self.spec_view(),
                0 <= i <= self.locations@.len(),
                forall|g: LocationId| #[trigger] out@.contains(g) <==> (
                    sv.tensors.contains_key((key, g)) && exists|j: int| 0 <= j < i && self.locations@[j] == g),
            decreases self.locations@.len() - i,
        {
            let g = self.locations[i];
            proof {
                assert(self.tensors.map_view().dom() =~= self.tensors.dom_spec());
            }
            let ghost out0 = out@;
            if self.tensors.contains_key(&(key, g)) {
                out.push(g);
            }
            proof {
                assert forall|h: LocationId| #[trigger] out@.contains(h) <==> (
                    sv.tensors.contains_key((key, h)) && exists|j: int| 0 <= j < i + 1 && self.locations@[j] == h) by {
                    if out@.contains(h) && h != g {
                        let m = choose|m: int| 0 <= m < out@.len() && out@[m] == h;
                        assert(out0[m] == h);
                    }
                    if out0.contains(h) {
                        let m = choose|m: int| 0 <= m < out0.len() && out0[m] == h;
                        assert(out@[m] == h);
                    }
                    if h == g && sv.tensors.contains_key((key, h)) {
                        assert(out@[out@.len() - 1] == h);
                    }
                    if exists|j: int| 0 <= j < i + 1 && self.locations@[j] == h {
                        let j = choose|j: int| 0 <= j < i + 1 && self.locations@[j] == h;
                        if j < i {
                            assert(exists|j: int| 0 <= j < i && self.locations@[j] == h);
                        }
                    }
                };
            }
            i += 1;
        }
        proof {
            // Every copy lies at a location the ledger lists (`ledger_ok`).
            assert forall|g: LocationId| #[trigger] out@.contains(g) <==> sv.tensors.contains_key((key, g)) by {
                if sv.tensors.contains_key((key, g)) {
                    assert(tensors_view(self.tensors).contains_key((key, g)));
                    assert(self.locations@.contains(g));
                    let j = choose|j: int| 0 <= j < self.locations@.len() && self.locations@[j] == g;
                }
            };
        }
        out
    }

    /// The quota of `deployment` at `location`: its parts and its limit.
    pub fn quota(&self, deployment: DeploymentId, location: LocationId) -> (res: Quota)
        requires
            self.inv(),
        ensures
            res.storages as nat == self.abstract_state().storage_bytes(deployment, location),
            match res.reservations {
                Some(b) => b as nat == self.abstract_state().worker_bytes(deployment, location),
                None => self.abstract_state().worker_bytes(deployment, location) > u64::MAX as nat,
            },
            match res.transfer {
                Some(b) => b as nat == self.abstract_state().ts_bytes(location),
                None => self.abstract_state().ts_bytes(location) > u64::MAX as nat,
            },
            match res.limit {
                Some(m) => {
                    &&& m > 0
                    &&& exists|e: EpochId| self.abstract_state().limits.contains_key((deployment, location, e))
                        && self.abstract_state().limits[(deployment, location, e)] == m as nat
                    &&& forall|e: EpochId| self.abstract_state().limits.contains_key((deployment, location, e))
                        ==> m as nat <= self.abstract_state().limits[(deployment, location, e)]
                }
                None => forall|e: EpochId| !self.abstract_state().limits.contains_key((deployment, location, e)),
            },
    {
        proof {
            self.lemma_inv();
            self.lemma_abstract_state();
        }
        Quota {
            limit: self.limit(deployment, location),
            storages: self.storage_bytes_of(deployment, location),
            reservations: Self::worker_bytes_checked(&self.procs, &self.lost, Ghost(self.spec_view()), deployment, location, false),
            transfer: Self::ts_bytes_checked(&self.ts_reservations, Ghost(self.spec_view()), location),
        }
    }

    /// Sums the storages and all-item reservations on `location` over the holder list `hs`.
    fn device_holder_totals(
        &self,
        location: LocationId,
        hs: &Vec<DeploymentId>,
    ) -> (res: (Option<u64>, Option<u64>))
        requires
            self.wf_struct(),
            self.spec_view().spec_inv(),
            seq_unique(hs@),
            forall|d: DeploymentId| !hs@.to_set().contains(d) ==> self.spec_view().device_part(d, location) == 0,
        ensures
            match res {
                (Some(s), Some(r)) =>
                    s as nat + r as nat + self.spec_view().ts_bytes(location) == self.spec_view().device_usage(location),
                _ => self.spec_view().device_usage(location) > u64::MAX as nat,
            },
    {
        let ghost sv = self.spec_view();
        let ghost f = |d: DeploymentId| sv.device_part(d, location);
        proof {
            lemma_device_holders_sum(sv, hs@.to_set(), location, f);
            assert(hs@.subrange(0, 0).to_set() =~= Set::<DeploymentId>::empty());
            lemma_set_sum_empty(f);
        }
        let mut storages: Option<u64> = Some(0);
        let mut reservations: Option<u64> = Some(0);
        let ghost mut s_sum: nat = 0;
        let ghost mut w_sum: nat = 0;
        let mut i: usize = 0;
        while i < hs.len()
            invariant
                self.wf_struct(),
                sv == self.spec_view(),
                sv.spec_inv(),
                seq_unique(hs@),
                0 <= i <= hs@.len(),
                forall|d: DeploymentId| #[trigger] f(d) == sv.device_part(d, location),
                set_sum(hs@.to_set(), f) + sv.ts_bytes(location) == sv.device_usage(location),
                s_sum + w_sum == set_sum(hs@.subrange(0, i as int).to_set(), f),
                match storages {
                    Some(v) => v as nat == s_sum,
                    None => s_sum > u64::MAX as nat,
                },
                match reservations {
                    Some(v) => v as nat == w_sum,
                    None => w_sum > u64::MAX as nat,
                },
            decreases hs@.len() - i,
        {
            let d = hs[i];
            let ghost prev = hs@.subrange(0, i as int).to_set();
            let ghost next = hs@.subrange(0, i + 1).to_set();
            proof {
                assert(hs@.contains(d)) by { assert(hs@[i as int] == d); };
                assert(!prev.contains(d)) by {
                    if prev.contains(d) {
                        let m = choose|m: int| 0 <= m < i && hs@[m] == d;
                        assert(hs@[m] == hs@[i as int]);
                    }
                };
                assert(hs@.subrange(0, i + 1) =~= hs@.subrange(0, i as int).push(d));
                assert(next =~= prev.insert(d));
                lemma_set_sum_insert(prev, d, f);
                assert(f(d) == sv.device_part(d, location));
                assert(f(d) == sv.storage_bytes(d, location) + sv.worker_all_bytes(d, location));
            }
            let sb = self.storage_bytes_of(d, location);
            storages = match storages {
                Some(cur) => cur.checked_add(sb),
                None => None,
            };
            let wb = Self::worker_bytes_checked(&self.procs, &self.lost, Ghost(sv), d, location, true);
            reservations = match (reservations, wb) {
                (Some(cur), Some(add)) => cur.checked_add(add),
                _ => None,
            };
            proof {
                s_sum = s_sum + sv.storage_bytes(d, location);
                w_sum = w_sum + sv.worker_all_bytes(d, location);
            }
            i += 1;
        }
        proof {
            assert(hs@.subrange(0, hs@.len() as int) =~= hs@);
            assert(s_sum + w_sum + sv.ts_bytes(location) == sv.device_usage(location));
        }
        (storages, reservations)
    }

    /// What the ledger counts on `location` across every deployment and the Transfer Server, and
    /// its calibrated room, if any.
    pub fn device(&self, location: LocationId) -> (res: Device)
        requires
            self.inv(),
        ensures
            match res.room {
                Some(r) => self.abstract_state().device_room.contains_key(location)
                    && self.abstract_state().device_room[location] == r as nat,
                None => !self.abstract_state().device_room.contains_key(location),
            },
            match res.transfer {
                Some(b) => b as nat == self.abstract_state().ts_bytes(location),
                None => self.abstract_state().ts_bytes(location) > u64::MAX as nat,
            },
            match (res.storages, res.reservations, res.transfer) {
                (Some(s), Some(r), Some(t)) =>
                    s as nat + r as nat + t as nat == self.abstract_state().device_usage(location),
                _ => self.abstract_state().device_usage(location) > u64::MAX as nat,
            },
    {
        proof {
            self.lemma_inv();
            self.lemma_abstract_state();
        }
        let room = self.room_of(location);
        let hs = self.device_holders(location, &self.procs, &self.lost, Ghost(self.spec_view()));
        let (storages, reservations) = self.device_holder_totals(location, &hs);
        let transfer = Self::ts_bytes_checked(&self.ts_reservations, Ghost(self.spec_view()), location);
        Device { room, storages, reservations, transfer }
    }

    /// The calibrated GPUs and their rooms.
    pub fn device_rooms(&self) -> (res: &Vec<(LocationId, u64)>)
        requires
            self.inv(),
        ensures
            forall|i: int, j: int| 0 <= i < res@.len() && 0 <= j < res@.len() && i != j ==> res@[i].0 != res@[j].0,
            forall|j: int| 0 <= j < res@.len() ==> {
                let entry = #[trigger] res@[j];
                self.abstract_state().device_room.contains_key(entry.0)
                    && self.abstract_state().device_room[entry.0] == entry.1 as nat
            },
            forall|g: LocationId| #[trigger] self.abstract_state().device_room.contains_key(g) ==>
                exists|j: int| 0 <= j < res@.len() && res@[j].0 == g,
    {
        proof {
            self.lemma_inv();
            self.lemma_abstract_state();
            lemma_kv_dom_finite(self.device_room@);
            assert forall|g: LocationId| #[trigger] self.abstract_state().device_room.contains_key(g) implies
                exists|j: int| 0 <= j < self.device_room@.len() && self.device_room@[j].0 == g
            by {
                assert(kv_dom(self.device_room@).contains(g));
            };
        }
        &self.device_room
    }

    /// The declared outside-quota reservation cap (`Item::Sanitizer`) for `(deployment, gpu)`,
    /// if any.
    pub fn outside_limit(&self, deployment: DeploymentId, gpu: LocationId) -> (res: Option<u64>)
        requires
            self.inv(),
        ensures
            match res {
                Some(lim) => self.abstract_state().outside_limits.contains_key((deployment, gpu))
                    && self.abstract_state().outside_limits[(deployment, gpu)] == lim as nat,
                None => !self.abstract_state().outside_limits.contains_key((deployment, gpu)),
            },
    {
        proof {
            self.lemma_inv();
            self.lemma_abstract_state();
        }
        self.outside_limit_of(deployment, gpu)
    }

    /// The total outside-quota reservations (`Item::Sanitizer`) currently accounted for
    /// `(deployment, gpu)`, or `None` if the sum exceeds `u64::MAX`.
    pub fn outside_usage(&self, deployment: DeploymentId, gpu: LocationId) -> (res: Option<u64>)
        requires
            self.inv(),
        ensures
            match res {
                Some(b) => b as nat == self.abstract_state().worker_outside_bytes(deployment, gpu),
                None => self.abstract_state().worker_outside_bytes(deployment, gpu) > u64::MAX as nat,
            },
    {
        proof {
            self.lemma_inv();
            self.lemma_abstract_state();
        }
        Self::worker_outside_bytes_checked(
            &self.procs,
            &self.lost,
            Ghost(self.spec_view()),
            deployment,
            gpu,
        )
    }

    /// The bytes of the storages each deployment owns at each location, for each pair that owns
    /// any.
    pub fn storage_bytes(&self) -> (res: Vec<((DeploymentId, LocationId), u64)>)
        requires
            self.inv(),
        ensures
            forall|j: int| 0 <= j < res@.len() ==>
                (#[trigger] res@[j]).1 as nat == self.abstract_state().storage_bytes(res@[j].0.0, res@[j].0.1),
    {
        proof {
            self.lemma_inv();
            self.lemma_abstract_state();
        }
        let mut out: Vec<((DeploymentId, LocationId), u64)> = Vec::new();
        let mut i: usize = 0;
        proof {
            self.bytes.lemma_wf_facts();
        }
        while i < self.bytes.len()
            invariant
                self.wf_struct(),
                0 <= i <= self.bytes.keys_spec().len(),
                forall|j: int| 0 <= j < out@.len() ==>
                    (#[trigger] out@[j]).1 as nat == self.spec_view().storage_bytes(out@[j].0.0, out@[j].0.1),
            decreases self.bytes.keys_spec().len() - i,
        {
            let key = *self.bytes.key_at(i);
            let b = *self.bytes.val_at(i);
            proof {
                self.bytes.lemma_map_view_at(i as int);
                assert(count_of(self.bytes.map_view(), key) == b as nat);
                assert(self.spec_view().storages_of(key.0, key.1) =~= owned(storages_view(self.storages), key.0, key.1));
                assert(count_of(self.bytes.map_view(), (key.0, key.1)) == owned_bytes(storages_view(self.storages), key.0, key.1));
            }
            out.push((key, b));
            i += 1;
        }
        out
    }

    /// The session `key`: the head that opened it and whether it closes.
    pub fn session(&self, key: SessionId) -> (res: Option<(HeadId, bool)>)
        requires
            self.inv(),
        ensures
            match res {
                Some(v) => self.abstract_state().sessions.contains_key(key) && self.abstract_state().sessions[key] == v,
                None => !self.abstract_state().sessions.contains_key(key),
            },
    {
        proof {
            self.lemma_inv();
            self.lemma_abstract_state();
        }
        match self.find_session(key) {
            Some(i) => Some(self.sessions[i].1),
            None => None,
        }
    }

    /// Process `p`'s record, if the ledger knows it.
    pub fn proc(&self, p: ProcId) -> (res: Option<&ProcState>)
        requires
            self.inv(),
        ensures
            res.is_some() == self.abstract_state().procs.contains_key(p),
            match res {
                Some(st) => {
                    let sp = self.abstract_state().procs[p];
                    &&& sp.identity == st.identity
                    &&& sp.lifecycle == st.lifecycle
                    &&& sp.epoch == st.epoch
                    &&& sp.claim == st.claim as nat
                    &&& sp.alive == st.alive
                    &&& sp.shoot == st.shoot
                },
                None => true,
            },
    {
        proof {
            self.lemma_inv();
            self.lemma_abstract_state();
        }
        match self.find_proc(p) {
            Some(i) => Some(&self.procs[i].1),
            None => None,
        }
    }

    /// Deployment `d`'s record, if the ledger knows it.
    pub fn deployment(&self, d: DeploymentId) -> (res: Option<&DeploymentState>)
        requires
            self.inv(),
        ensures
            res.is_some() == self.abstract_state().deployments.contains_key(d),
            match res {
                Some(st) => {
                    let sd = self.abstract_state().deployments[d];
                    &&& sd.claim == st.claim as nat
                    &&& sd.head == st.head
                },
                None => true,
            },
    {
        proof {
            self.lemma_inv();
            self.lemma_abstract_state();
        }
        match self.find_dep(d) {
            Some(i) => Some(&self.deployments[i].1),
            None => None,
        }
    }

    /// The GPUs the quotas hold on.
    pub fn gpus(&self) -> (res: &Vec<LocationId>)
        requires
            self.inv(),
        ensures
            res@.to_set() == self.abstract_state().gpu_locations,
    {
        proof {
            self.lemma_inv();
            self.lemma_abstract_state();
        }
        &self.gpu_locations
    }
}

} // verus!

impl DeviceStorage {
    /// Every tensor the ledger holds, with its record, in no particular order.
    pub fn list_tensors(&self) -> impl Iterator<Item = (&TensorId, &TensorRecord)> {
        self.tensors.iter()
    }

    /// Every storage the ledger holds, with its record, in no particular order.
    pub fn list_storages(&self) -> impl Iterator<Item = (&StorageId, &StorageRecord)> {
        self.storages.iter()
    }

    /// The tensors that lie in storage `s`, in no particular order; none when the ledger holds
    /// no `s`.
    pub fn storage_tensors(&self, s: StorageId) -> impl Iterator<Item = &TensorId> {
        self.storages
            .get(&s)
            .into_iter()
            .flat_map(|record| record.members.iter().map(|(id, ())| id))
    }

    /// Every deployment the ledger knows, with its record.
    pub fn list_deployments(&self) -> impl Iterator<Item = &(DeploymentId, DeploymentState)> {
        self.deployments.iter()
    }

    /// Every process the ledger knows, with its record (its reservations among it).
    pub fn list_procs(&self) -> impl Iterator<Item = &(ProcId, ProcState)> {
        self.procs.iter()
    }

    /// What each lost process left reserved for its relaunch, by its retainer: its reservations
    /// by GPU and item.
    pub fn list_lost(&self) -> impl Iterator<Item = &(Retainer, Vec<((LocationId, ItemId), u64)>)> {
        self.lost.iter()
    }

    /// The limit each epoch of a deployment stated for a GPU.
    pub fn list_limits(&self) -> impl Iterator<Item = &((DeploymentId, LocationId, EpochId), u64)> {
        self.limits.iter()
    }

    /// The Transfer Server's reservations, by GPU and item.
    pub fn transfer_reservations(&self) -> &[((LocationId, ItemId), u64)] {
        &self.ts_reservations
    }

    /// Starts noting the storages each later change touches, for [`Self::take_changed`]: a
    /// backend that keeps figures derived from the storages and their tensors calls it once, with
    /// those figures counted from the ledger as it stands.
    pub fn track_changes(&mut self) {
        self.tracking = true;
    }

    /// The storages changed since the last call (or since [`Self::track_changes`]): each storage
    /// added, resized, given another state or taken out, and the storage of each tensor put,
    /// changed or taken out, in the order of the changes, a storage once per change. A storage
    /// named here may no longer be in the ledger. Empty while changes are not tracked.
    pub fn take_changed(&mut self) -> Vec<StorageId> {
        std::mem::take(&mut self.changed)
    }

    /// Every distinct `(deployment, epoch)` currently holding any storage or reservation (live
    /// connected process or lost reservation) on `gpu`, sorted in deterministic order.
    pub fn gpu_epoch_holders(&self, gpu: LocationId) -> Vec<(DeploymentId, EpochId)> {
        let mut holders = std::collections::BTreeSet::new();
        for ((_, loc), tensor) in self.list_tensors() {
            if *loc == gpu {
                for &(dep, _, epoch) in &tensor.retainers {
                    holders.insert((dep, epoch));
                }
            }
        }
        for (_, storage) in self.list_storages() {
            if storage.location == gpu {
                let proc_id = match storage.state {
                    StorageState::Allocating(StorageHolder::Proc(p) | StorageHolder::Derive(p))
                    | StorageState::Allocated(StorageHolder::Proc(p) | StorageHolder::Derive(p)) => {
                        Some(p)
                    }
                    _ => None,
                };
                if let Some(p) = proc_id {
                    if let Some(st) = self.proc(p) {
                        holders.insert((st.identity.deployment, st.epoch));
                    }
                }
            }
        }
        for (_, st) in self.list_procs() {
            if st.lifecycle == ProcLifecycle::Connected
                && st
                    .reservations
                    .iter()
                    .any(|((loc, _), bytes)| *loc == gpu && *bytes > 0)
            {
                holders.insert((st.identity.deployment, st.epoch));
            }
        }
        for ((dep, _, epoch), items) in self.list_lost() {
            if items
                .iter()
                .any(|((loc, _), bytes)| *loc == gpu && *bytes > 0)
            {
                holders.insert((*dep, *epoch));
            }
        }
        holders.into_iter().collect()
    }

    /// Exact byte deficit on `gpu` to admit `add_bytes` additional bytes for `deployment` (or
    /// `None` for the Transfer Server, whose reservations count against every deployment's quota
    /// on `gpu`), taking both whole-device room and (when `in_quota`) deployment quota into
    /// account.
    pub fn shortfall(
        &self,
        deployment: Option<DeploymentId>,
        gpu: LocationId,
        add_bytes: u64,
        in_quota: bool,
    ) -> u64 {
        let mut deficit: u128 = 0;
        let dev = self.device(gpu);
        if let (Some(room), Some(used)) = (dev.room, dev.usage()) {
            let need = u128::from(used) + u128::from(add_bytes);
            deficit = deficit.max(need.saturating_sub(u128::from(room)));
        }
        if in_quota {
            match deployment {
                Some(dep) => {
                    let q = self.quota(dep, gpu);
                    if let (Some(limit), Some(used)) = (q.limit, q.usage()) {
                        let need = u128::from(used) + u128::from(add_bytes);
                        deficit = deficit.max(need.saturating_sub(u128::from(limit)));
                    }
                }
                None => {
                    let mut seen = std::collections::BTreeSet::new();
                    for &((dep, loc, _), _) in self.list_limits() {
                        if loc == gpu && seen.insert(dep) {
                            let q = self.quota(dep, gpu);
                            if let (Some(limit), Some(used)) = (q.limit, q.usage()) {
                                let need = u128::from(used) + u128::from(add_bytes);
                                deficit = deficit.max(need.saturating_sub(u128::from(limit)));
                            }
                        }
                    }
                }
            }
        }
        u64::try_from(deficit).unwrap_or(u64::MAX)
    }
}
