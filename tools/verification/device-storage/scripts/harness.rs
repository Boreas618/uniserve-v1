use std::collections::{BTreeMap, BTreeSet};
use std::process::exit;

use hlse_core::device_storage::{
    Allocate, AllocateBatch, Close, DeploymentId, DeviceStorage, EpochId, GetMode, HeadId, Image,
    Input, ItemId, Kill, LocationId, Move, Open, Output, ProcId, ProcIdentity, ProcLifecycle, Put,
    ReclaimInput, ReclaimOutput, ReclaimQueue, ReclaimRefusal, Retainer, SANITIZER_ITEM, ScopeId,
    SessionId, ShootState, StorageHolder, StorageId, StorageState, TensorAccess, TensorRecord,
    WindowOwner,
};
use hlse_core::key::Key;
use hlse_core::machine::{Machine, drain};
use hlse_core::replay::violate as violated;

/// A scenario's own premise failed: the run shows nothing about a property.
fn premise(ok: bool, msg: &str) {
    if !ok {
        println!("PREMISE: {msg}");
        exit(2);
    }
}

fn key(i: u8) -> Key {
    Key([i; 32])
}

const GPU: LocationId = 1;
const HOST: LocationId = 2;

/// The machine and the backend around it: the outputs that await an answer, the size the
/// allocator made each storage, and whether the Transfer Server is connected.
struct Rig {
    m: DeviceStorage,
    kills: BTreeMap<ProcId, Kill>,
    allocs: BTreeMap<StorageId, Allocate>,
    batch_allocs: BTreeMap<StorageId, AllocateBatch>,
    moves: BTreeMap<StorageId, Move>,
    opens: BTreeMap<SessionId, Open>,
    closes: BTreeMap<SessionId, Close>,
    made: BTreeMap<StorageId, u64>,
    ts_conn: bool,
    tag: u64,
}

impl Rig {
    fn new() -> Self {
        Rig {
            m: DeviceStorage::new(vec![GPU]),
            kills: BTreeMap::new(),
            allocs: BTreeMap::new(),
            batch_allocs: BTreeMap::new(),
            moves: BTreeMap::new(),
            opens: BTreeMap::new(),
            closes: BTreeMap::new(),
            made: BTreeMap::new(),
            ts_conn: false,
            tag: 0,
        }
    }

    /// Takes `input`, holds the outputs that await an answer, forgets the storages the
    /// machine releases, checks every property, and returns the other outputs.
    fn take(&mut self, input: Input) -> Vec<String> {
        let token = match &input {
            Input::OpenSession { token, .. } => Some(*token),
            _ => None,
        };
        let before = self.m.image();
        self.m.take(input);
        let mut said = Vec::new();
        for out in drain(&mut self.m) {
            match out {
                Output::Kill(k) => {
                    self.kills.insert(k.proc_id(), k);
                }
                Output::Allocate(a) => {
                    self.allocs.insert(a.storage(), a);
                }
                Output::AllocateBatch(ab) => {
                    self.batch_allocs.insert(ab.storages()[0].0, ab);
                }
                Output::Move(m) => {
                    self.moves.insert(m.target(), m);
                }
                Output::Open(o) => {
                    self.opens.insert(o.session(), o);
                }
                Output::Close(c) => {
                    self.closes.insert(c.session(), c);
                }
                Output::Release(r) => {
                    for s in r.storages() {
                        self.made.remove(s);
                    }
                    said.push(format!("{r:?}"));
                }
                other => said.push(format!("{other:?}")),
            }
        }
        let after = self.m.image();
        check_step(&before, &after, token);
        self.check_state(&after);
        said
    }

    fn head(&mut self, head: HeadId, deployment: DeploymentId) {
        self.take(Input::HeadConnect { head, deployment });
    }

    fn claim(&mut self, head: HeadId, epoch: EpochId, retire: Vec<EpochId>, secret: u128) -> Vec<String> {
        self.take(Input::Claim { head, claimant: 0, scopes: vec![1], epoch, retire, secret })
    }

    fn publish(&mut self, head: HeadId, epochs: Vec<EpochId>) {
        self.take(Input::Publish { head, epochs });
    }

    /// Process `p` of scope 1 starts with the token `token` and connects.
    fn launch(&mut self, p: ProcId, deployment: DeploymentId, generation: u64, epoch: EpochId, token: Option<u128>) {
        let identity = ProcIdentity { deployment, scope: 1, generation };
        self.take(Input::LaunchProc { proc_id: p, identity, epoch, token });
        self.take(Input::ConnectProc { proc_id: p });
    }

    fn reserve(&mut self, p: ProcId, limit: Option<u64>, items: Vec<(u8, u64)>) -> Vec<String> {
        self.take(Input::Reserve { proc_id: p, gpu: GPU, limit, items })
    }

    /// `p` asks for `bytes` at `location`: the storage the machine creates for it, if any.
    fn allocate(&mut self, p: ProcId, location: LocationId, bytes: u64) -> Option<StorageId> {
        self.tag += 1;
        let pending: BTreeSet<StorageId> = self.allocs.keys().copied().collect();
        self.take(Input::Allocate { proc_id: p, location, bytes, tag: self.tag });
        self.allocs.keys().copied().find(|s| !pending.contains(s))
    }

    /// The allocator made storage `s`, `observed` bytes long.
    fn made(&mut self, s: StorageId, observed: u64) -> Vec<String> {
        let a = self.allocs.remove(&s).expect("an allocation awaits its size");
        self.made.insert(s, observed);
        self.take(a.done(observed))
    }

    /// `p` asks for a batch of allocations `sizes` at `location`: the first storage ID created, if any.
    fn allocate_batch(&mut self, p: ProcId, location: LocationId, sizes: Vec<u64>) -> Option<StorageId> {
        self.tag += 1;
        let pending: BTreeSet<StorageId> = self.batch_allocs.keys().copied().collect();
        self.take(Input::AllocateBatch { proc_id: p, location, sizes, tag: self.tag });
        self.batch_allocs.keys().copied().find(|s| !pending.contains(s))
    }

    /// The allocator made every storage of the batch keyed by `first`, at `observed` sizes.
    fn made_batch(&mut self, first: StorageId, observed: Vec<u64>) -> Vec<String> {
        let ab = self.batch_allocs.remove(&first).expect("a batch allocation awaits its sizes");
        for ((s, _), &b) in ab.storages().iter().zip(&observed) {
            self.made.insert(*s, b);
        }
        self.take(ab.done(observed))
    }

    /// An allocation of `bytes` made at that size, its storage.
    fn storage(&mut self, p: ProcId, location: LocationId, bytes: u64) -> StorageId {
        let s = self.allocate(p, location, bytes);
        premise(s.is_some(), "the allocation is asked for");
        let s = s.unwrap();
        let said = self.made(s, bytes);
        premise(said.iter().any(|o| o.starts_with("Granting")), "the allocation is granted");
        s
    }

    fn put(&mut self, p: ProcId, k: u8, access: TensorAccess, storage: StorageId) -> Vec<String> {
        let t = Put { key: key(k), access, storage, offset: 0, len: 1, meta: Vec::new() };
        self.take(Input::Put { proc_id: p, tensors: vec![t], storages: Vec::new() })
    }

    fn get(&mut self, p: ProcId, k: u8, mode: GetMode) -> Vec<String> {
        self.take(Input::Get { proc_id: p, keys: vec![key(k)], at: Vec::new(), mode })
    }

    fn tensor(&self, k: u8, location: LocationId) -> Option<&TensorRecord> {
        self.m.tensor(key(k), location)
    }

    /// QuotaBound (S1) and DeviceBound (S10), every storage at the size its allocator made
    /// it; OneWriter (S2); ReservedLive (S3); Layout (S8).
    fn check_state(&self, img: &Image) {
        let procs: BTreeMap<ProcId, _> = img.procs.iter().map(|(p, st)| (*p, st)).collect();
        for (d, dep) in &img.deployments {
            let private = |e: EpochId| {
                (dep.epochs.contains(&e) && !dep.published.contains(&e)) || dep.discarded.contains(&e)
            };
            for e in &dep.published {
                if private(*e) {
                    violated(
                        "PublishedReadable",
                        format!("deployment {d} published epoch {e} is still private (discarded={:?})", dep.discarded),
                    );
                }
            }
            for g in &img.gpu_locations {
                let q = self.m.quota(*d, *g);
                let Some(limit) = q.limit else { continue };
                let mut bytes: u64 = 0;
                for (s, st) in &img.storages {
                    if st.owner == *d && st.location == *g {
                        bytes += self.made.get(s).copied().unwrap_or(st.size);
                    }
                }
                let usage = bytes.saturating_add(q.reservations.unwrap_or(u64::MAX)).saturating_add(q.transfer.unwrap_or(u64::MAX));
                if usage > limit {
                    violated("QuotaBound", format!("deployment {d} on GPU {g} holds {usage} bytes past its limit {limit}"));
                }
            }
        }
        self.check_device(img);
        for ((d, s, e), slots) in &img.lost {
            for ((g, i), b) in slots {
                if *i == SANITIZER_ITEM && *b > 0 {
                    violated(
                        "NoLostOutside",
                        format!("lost slot ({d}, {s}, {e}) on GPU {g} holds {b} outside bytes"),
                    );
                }
            }
        }
        for ((d, g), cap) in &img.outside_limits {
            let mut outside: BTreeMap<(ScopeId, EpochId, ItemId), u64> = BTreeMap::new();
            for (_, st) in &img.procs {
                if st.lifecycle != ProcLifecycle::Connected || st.identity.deployment != *d {
                    continue;
                }
                for ((gg, i), b) in &st.reservations {
                    if gg == g && *i == SANITIZER_ITEM {
                        let slot = outside.entry((st.identity.scope, st.epoch, *i)).or_default();
                        *slot = (*slot).max(*b);
                    }
                }
            }
            for ((dd, s, e), slots) in &img.lost {
                if dd != d {
                    continue;
                }
                for ((gg, i), b) in slots {
                    if gg == g && *i == SANITIZER_ITEM {
                        let slot = outside.entry((*s, *e, *i)).or_default();
                        *slot = (*slot).max(*b);
                    }
                }
            }
            let used: u64 = outside.values().sum();
            if used > *cap {
                violated(
                    "OutsideBound",
                    format!("deployment {d} on GPU {g} holds {used} outside bytes past its cap {cap}"),
                );
            }
        }
        for (p, st) in &img.procs {
            if !st.reservations.is_empty() && st.lifecycle != ProcLifecycle::Connected {
                violated("ReservedLive", format!("process {p} reserves while {:?}", st.lifecycle));
            }
        }
        if !img.ts_reservations.is_empty() && !self.ts_conn {
            violated("ReservedLive", format!("the Transfer Server's reservations {:?} outlive its connection", img.ts_reservations));
        }
        for ((k, loc), t) in &img.tensors {
            let live = t.wrote.iter().filter(|q| procs.get(q).is_some_and(|st| st.alive)).count();
            if live > 1 {
                violated("OneWriter", format!("{} live writers of {k:?} at {loc}: {:?}", live, t.wrote));
            }
            match img.storages.iter().find(|(s, _)| *s == t.storage) {
                Some((_, s)) => {
                    if t.offset + t.len > s.size {
                        violated("WithinStorage", format!("{k:?} at {loc} past the end of storage {}", t.storage));
                    }
                    if s.state != StorageState::Retained || s.location != *loc || s.owner != t.publisher.0 {
                        violated("OwnStorage", format!("{k:?} at {loc} in storage {} {s:?}", t.storage));
                    }
                }
                None => violated("OwnStorage", format!("{k:?} at {loc} in storage {}, which the machine does not hold", t.storage)),
            }
            if t.retainers.iter().any(|r| r.0 != t.publisher.0) {
                violated("OwnStorage", format!("{k:?} at {loc} of deployment {} retained by {:?}", t.publisher.0, t.retainers));
            }
            if t.access == TensorAccess::Private
                && img.tensors.iter().any(|((k2, l2), u)| (k2, l2) != (k, loc) && u.storage == t.storage)
            {
                violated("ExclusiveAlone", format!("{k:?} at {loc} shares storage {}", t.storage));
            }
        }
        for (s, st) in &img.storages {
            let holds = img.tensors.iter().any(|(_, t)| t.storage == *s);
            if (st.state == StorageState::Retained) != holds {
                violated("StorageHeld", format!("storage {s} {:?} holding a tensor: {holds}", st.state));
            }
        }
    }

    /// DeviceBound (S10): every calibrated GPU's room holds `DeviceUsage` of
    /// `DeviceStorage.tla`, every owner's storages there, every worker reservation there of
    /// any item (inside its deployment's quota or not), the largest per deployment, scope,
    /// epoch and item over its connected processes and the reservations lost of them, and
    /// the Transfer Server's reservations there.
    fn check_device(&self, img: &Image) {
        for (g, room) in &img.device_room {
            let mut bytes: u64 = 0;
            for (s, st) in &img.storages {
                if st.location == *g {
                    bytes += self.made.get(s).copied().unwrap_or(st.size);
                }
            }

            // Keyed by (deployment, scope, epoch, item): what `WorkerRes` maximises over.
            let mut worker: BTreeMap<(DeploymentId, ScopeId, EpochId, ItemId), u64> = BTreeMap::new();
            for (_, st) in &img.procs {
                if st.lifecycle != ProcLifecycle::Connected {
                    continue;
                }
                for ((gg, i), b) in &st.reservations {
                    if gg == g {
                        let slot = worker.entry((st.identity.deployment, st.identity.scope, st.epoch, *i)).or_default();
                        *slot = (*slot).max(*b);
                    }
                }
            }
            for ((d, s, e), slots) in &img.lost {
                for ((gg, i), b) in slots {
                    if gg == g {
                        let slot = worker.entry((*d, *s, *e, *i)).or_default();
                        *slot = (*slot).max(*b);
                    }
                }
            }
            bytes += worker.values().sum::<u64>();
            bytes += img.ts_reservations.iter().filter(|((gg, _), _)| gg == g).map(|(_, b)| b).sum::<u64>();

            if bytes > *room {
                violated("DeviceBound", format!("GPU {g} holds {bytes} bytes past its room {room}"));
            }
        }
    }
}

/// `GrantOK(q, t)` of `StorageSafety.tla` in the state `img`.
fn grant_ok(img: &Image, q: ProcId, t: &TensorRecord) -> bool {
    let Some((_, st)) = img.procs.iter().find(|(p, _)| *p == q) else { return false };
    let d = st.identity.deployment;
    let Some((_, dep)) = img.deployments.iter().find(|(x, _)| *x == d) else { return false };
    let holds = st.claim > 0 && st.claim == dep.claim && dep.epochs.contains(&st.epoch);
    let private = |e: EpochId| (dep.epochs.contains(&e) && !dep.published.contains(&e)) || dep.discarded.contains(&e);
    holds && t.publisher.0 == d && (t.publisher.1 == st.epoch || !private(t.publisher.1))
}

/// `Scoped` and `SessionScoped` (S2) and `Retired` (S5) of a step from `before` to `after`;
/// `token` is the token an opening of a session stated.
fn check_step(before: &Image, after: &Image, token: Option<Option<u128>>) {
    let retainer = |st: &hlse_core::device_storage::ProcState| -> Retainer { (st.identity.deployment, st.identity.scope, st.epoch) };
    let old = |id: &(Key, LocationId)| before.tensors.iter().find(|(x, _)| x == id).map(|(_, t)| t);
    for (id, t) in &after.tensors {
        let prev = old(id);
        // A copy that stays keeps its storage, unless the epoch that published it was discarded.
        if let Some(p) = prev.filter(|p| p.storage != t.storage) {
            let (d, e) = p.publisher;
            let dropped = before.deployments.iter().any(|(x, dep)| *x == d && dep.discarded.contains(&e));
            if !dropped {
                violated("CopyKept", format!("{:?} at {} moved from storage {} to {}", id.0, id.1, p.storage, t.storage));
            }
        }
        for r in &t.retainers {
            if prev.is_some_and(|p| p.retainers.contains(r)) {
                continue;
            }
            let granted = before.procs.iter().any(|(q, st)| retainer(st) == *r && grant_ok(before, *q, t));
            // A retainer a relocation carries from a copy of the key it took away.
            let carried = before.tensors.iter().any(|(from, u)| {
                from.0 == id.0 && from != id && !after.tensors.iter().any(|(x, _)| x == from) && u.retainers.contains(r)
            });
            if !granted && !carried {
                violated("Scoped", format!("retainer {r:?} of {:?} at {}", id.0, id.1));
            }
            // MergeSeen: a retainer carried onto a copy that stays is of an epoch that reads it.
            if let Some(p) = prev.filter(|_| carried) {
                let (d, e) = p.publisher;
                let dep = before.deployments.iter().find(|(x, _)| *x == d).map(|(_, dep)| dep);
                let dropped = dep.is_some_and(|dep| dep.discarded.contains(&e));
                let private = dep.is_some_and(|dep| {
                    (dep.epochs.contains(&e) && !dep.published.contains(&e)) || dep.discarded.contains(&e)
                });
                if !dropped && private && r.2 != e {
                    violated("MergeSeen", format!("retainer {r:?} merged into {:?} at {}, private to epoch {e}", id.0, id.1));
                }
            }
        }
        if let Some(w) = t.writer {
            if prev.map_or(true, |p| p.writer != Some(w)) && !grant_ok(before, w, t) {
                violated("Scoped", format!("writer {w} of {:?} at {}", id.0, id.1));
            }
        }
        for q in &t.standby {
            if !prev.is_some_and(|p| p.standby.contains(q)) && !grant_ok(before, *q, t) {
                violated("Scoped", format!("standby {q} of {:?} at {}", id.0, id.1));
            }
        }
    }
    for (p, st) in &after.procs {
        let prev = before.procs.iter().find(|(q, _)| q == p).map(|(_, s)| s);
        let grew = st.reservations.iter().any(|(slot, b)| {
            *b > prev.and_then(|s| s.reservations.iter().find(|(x, _)| x == slot)).map_or(0, |(_, v)| *v)
        });
        if grew {
            let dep = before.deployments.iter().find(|(d, _)| *d == st.identity.deployment).map(|(_, d)| d);
            let current = prev.is_some_and(|s| s.claim > 0 && dep.is_some_and(|d| d.claim == s.claim));
            if !current {
                violated("Scoped", format!("process {p} reserves more under a claim not current"));
            }
        }
    }
    for ((d, e, g), (h, _)) in &after.sessions {
        if before.sessions.iter().any(|(k, _)| *k == (*d, *e, *g)) {
            continue;
        }
        let dep = before.deployments.iter().find(|(x, _)| x == d).map(|(_, x)| x);
        let head_ok = before.heads.iter().any(|(x, (hd, c))| x == h && hd == d && *c);
        let claim_ok = dep.is_some_and(|dep| dep.claim > 0 && token == Some(Some(dep.secret)) && dep.epochs.contains(e));
        if !head_ok || !claim_ok {
            violated("SessionScoped", format!("session {:?} opened by head {h} with token {token:?}", (d, e, g)));
        }
    }
    for (d, dep) in &before.deployments {
        let Some((_, dep1)) = after.deployments.iter().find(|(x, _)| x == d) else { continue };
        for e in &dep.epochs {
            let retired = !dep1.epochs.contains(e) && (dep1.claim == dep.claim || !dep.published.contains(e));
            if retired && after.tensors.iter().any(|(_, t)| t.retainers.iter().any(|r| r.0 == *d && r.2 == *e)) {
                violated("Retired", format!("retired epoch {e} of deployment {d} still retains a tensor"));
            }
        }
    }
    // BatchAtomicity (S11): if one allocating storage of worker p becomes allocated in a step,
    // no other allocating storage of p is dropped in that same step.
    for (s1, st1) in &before.storages {
        let StorageState::Allocating(StorageHolder::Proc(p)) = st1.state else { continue };
        let granted1 = after
            .storages
            .iter()
            .any(|(s, st)| s == s1 && matches!(st.state, StorageState::Allocated(_)));
        if !granted1 {
            continue;
        }
        for (s2, st2) in &before.storages {
            if st2.state == StorageState::Allocating(StorageHolder::Proc(p))
                && !after.storages.iter().any(|(s, _)| s == s2)
            {
                violated(
                    "BatchAtomicity",
                    format!("worker {p} storage {s1} granted while storage {s2} was dropped in the same step"),
                );
            }
        }
    }
}

// ---------------------------------------------------------------------------
// One scenario per hazard. Each states its premise and then takes the step the hazard's
// guard refuses in the design; the properties are checked after every step.
// ---------------------------------------------------------------------------

/// A limit stated below the usage: refused in the design.
fn shrinking_limit() {
    let mut r = Rig::new();
    r.head(1, 1);
    r.claim(1, 1, vec![], 11);
    r.launch(1, 1, 1, 1, Some(11));
    let s = r.storage(1, GPU, 2);
    r.put(1, 1, TensorAccess::Shared, s);
    premise(r.m.quota(1, GPU).storages == 2, "the deployment holds two bytes");
    r.reserve(1, Some(1), vec![]);
}

/// An allocation past the limit: refused in the design.
fn no_admission() {
    let mut r = Rig::new();
    r.head(1, 1);
    r.claim(1, 1, vec![], 11);
    r.launch(1, 1, 1, 1, Some(11));
    r.reserve(1, Some(2), vec![]);
    premise(r.m.quota(1, GPU).limit == Some(2), "a limit of two bytes stands");
    r.allocate(1, GPU, 3);
}

/// An allocation of one byte the allocator made two beside one of two, over the limit of
/// three: refused at the size observed in the design.
fn stated_admission() {
    let mut r = Rig::new();
    r.head(1, 1);
    r.claim(1, 1, vec![], 11);
    r.launch(1, 1, 1, 1, Some(11));
    r.reserve(1, Some(3), vec![]);
    r.storage(1, GPU, 2);
    let s = r.allocate(1, GPU, 1);
    premise(s.is_some(), "the allocation of one byte is admitted");
    r.made(s.unwrap(), 2);
}

/// A put in place of a discarded epoch's copy, into an allocation whose allocator has not
/// reported the size it made: the design puts only into an allocation granted at its observed
/// size, so a put never brings storage the quota counts at the size asked. Epoch 1 publishes
/// its copy, which epoch 2 reads; epoch 1 is retired, claimed again on trial and rolled back,
/// which leaves its copy, discarded, to epoch 2, which no longer sees it. Epoch 2's put takes
/// its place; the allocator made two bytes of the one asked, and the quota then admits a
/// further allocation past the limit of two.
fn unadmitted_replace() {
    let mut r = Rig::new();
    r.head(1, 1);
    r.claim(1, 1, vec![], 11);
    r.publish(1, vec![1]);
    r.launch(1, 1, 1, 1, Some(11));
    let s1 = r.storage(1, GPU, 1);
    r.put(1, 1, TensorAccess::Shared, s1);
    r.claim(1, 2, vec![], 11);
    r.launch(2, 1, 2, 2, Some(11));
    r.get(2, 1, GetMode::Read);
    r.claim(1, 2, vec![1], 11);
    r.claim(1, 1, vec![], 11);
    r.claim(1, 2, vec![1], 11);
    premise(
        r.tensor(1, GPU).is_some_and(|t| t.publisher == (1, 1) && t.retainers.iter().all(|x| x.2 == 2)),
        "the discarded epoch 1's copy holds epoch 2's retainer alone",
    );

    r.reserve(2, Some(2), vec![]);
    let s2 = r.allocate(2, GPU, 1);
    premise(s2.is_some(), "epoch 2's allocation of one byte is admitted");
    let s2 = s2.unwrap();
    r.put(2, 1, TensorAccess::Shared, s2);
    r.made(s2, 2);
    r.allocate(2, GPU, 1);
}

/// A put of epoch 2 in place of the copy epoch 1, held and not published, put and reads.
fn hidden_replace() {
    let mut r = Rig::new();
    r.head(1, 1);
    r.claim(1, 1, vec![], 11);
    r.claim(1, 2, vec![], 11);
    r.launch(1, 1, 1, 1, Some(11));
    r.launch(2, 1, 2, 2, Some(11));
    let s1 = r.storage(1, GPU, 1);
    r.put(1, 1, TensorAccess::Shared, s1);
    let s2 = r.storage(2, GPU, 1);
    r.put(2, 1, TensorAccess::Shared, s2);
}

/// Epoch 1's weights, offloaded to host storage, are restored onto the GPU, where its trial
/// epoch 2 put the key: the restore would merge epoch 1's retainer into epoch 2's copy.
fn hidden_merge() {
    let mut r = Rig::new();
    r.head(1, 1);
    r.claim(1, 1, vec![], 11);
    r.publish(1, vec![1]);
    r.launch(1, 1, 1, 1, Some(11));
    let s1 = r.storage(1, GPU, 1);
    r.put(1, 1, TensorAccess::Shared, s1);
    r.take(Input::Offload { head: 1, epoch: 1, host: HOST, tag: 7 });
    premise(r.moves.len() == 1, "the offload copies epoch 1's storage");
    let (target, mv) = r.moves.pop_first().unwrap();
    r.made.insert(target, 1);
    r.take(mv.done(1));

    r.claim(1, 2, vec![], 11);
    r.launch(2, 1, 2, 2, Some(11));
    let s2 = r.storage(2, GPU, 1);
    r.put(2, 1, TensorAccess::Shared, s2);
    premise(r.tensor(1, GPU).is_some_and(|t| t.publisher == (1, 2)), "epoch 2 holds the GPU copy");
    r.take(Input::Restore { head: 1, epoch: 1, tag: 8 });
    premise(r.moves.len() == 1, "the restore copies epoch 1's host storage");
    let (target, mv) = r.moves.pop_first().unwrap();
    r.made.insert(target, 1);
    r.take(mv.done(1));
}

/// A process that stated no token reserves.
fn stale_access() {
    let mut r = Rig::new();
    r.head(1, 1);
    r.claim(1, 1, vec![], 11);
    r.launch(1, 1, 1, 1, None);
    r.reserve(1, None, vec![(1, 10)]);
}

/// A process of deployment 2 reads deployment 1's published copy.
fn foreign_read() {
    let mut r = Rig::new();
    r.head(1, 1);
    r.claim(1, 1, vec![], 11);
    r.publish(1, vec![1]);
    r.launch(1, 1, 1, 1, Some(11));
    let s = r.storage(1, GPU, 1);
    r.put(1, 1, TensorAccess::Shared, s);
    r.head(2, 2);
    r.claim(2, 1, vec![], 21);
    r.launch(2, 2, 1, 1, Some(21));
    premise(r.tensor(1, GPU).is_some(), "deployment 1 holds the copy");
    r.get(2, 1, GetMode::Read);
}

/// A process of the published epoch 1 stands by for an exclusive copy of epoch 2, which is
/// on trial.
fn trial_visible() {
    let mut r = Rig::new();
    r.head(1, 1);
    r.claim(1, 1, vec![], 11);
    r.publish(1, vec![1]);
    r.claim(1, 2, vec![], 11);
    r.launch(1, 1, 1, 1, Some(11));
    r.launch(2, 1, 2, 2, Some(11));
    let s = r.storage(2, GPU, 1);
    r.put(2, 1, TensorAccess::Private, s);
    premise(r.tensor(1, GPU).is_some_and(|t| t.publisher == (1, 2)), "epoch 2 holds the copy");
    r.get(1, 1, GetMode::Standby);
}

/// A process of epoch 2, which its deployment does not hold, allocates and puts.
fn unheld_epoch() {
    let mut r = Rig::new();
    r.head(1, 1);
    r.claim(1, 1, vec![], 11);
    r.launch(1, 1, 1, 2, Some(11));
    let Some(s) = r.allocate(1, GPU, 1) else { return };
    r.made(s, 1);
    r.put(1, 1, TensorAccess::Private, s);
}

/// `log.md` entry 3's behaviour: epoch 2's process stands by for epoch 1's exclusive
/// copy; epoch 1 is retired and claimed again, on trial, so epoch 2 no longer sees the
/// copy; the standby asks to be promoted.
fn blind_promote() {
    let mut r = Rig::new();
    r.head(1, 1);
    r.claim(1, 1, vec![], 11);
    r.publish(1, vec![1]);
    r.launch(1, 1, 1, 1, Some(11));
    let s = r.storage(1, GPU, 1);
    r.put(1, 1, TensorAccess::Private, s);
    r.claim(1, 2, vec![], 11);
    r.launch(2, 1, 2, 2, Some(11));
    r.get(2, 1, GetMode::Standby);
    r.take(Input::ReleaseWrite { proc_id: 1, keys: vec![key(1)] });
    r.claim(1, 2, vec![1], 11);
    r.claim(1, 1, vec![], 11);
    premise(r.tensor(1, GPU).is_some_and(|t| t.standby.contains(&2) && t.writer.is_none()), "epoch 2's process stands by for the copy");
    r.take(Input::Promote { proc_id: 2, keys: vec![key(1)] });
}

/// A later generation of the scope writes the exclusive copy its earlier generation writes.
fn unfenced_writer() {
    let mut r = Rig::new();
    r.head(1, 1);
    r.claim(1, 1, vec![], 11);
    r.launch(1, 1, 1, 1, Some(11));
    let s = r.storage(1, GPU, 1);
    r.put(1, 1, TensorAccess::Private, s);
    r.launch(2, 1, 2, 1, Some(11));
    premise(r.tensor(1, GPU).is_some_and(|t| t.writer == Some(1)), "the first generation writes the copy");
    r.get(2, 1, GetMode::Write);
}

/// The Transfer Server reserves, then its connection closes.
fn kept_child_reservation() {
    let mut r = Rig::new();
    r.head(1, 1);
    r.claim(1, 1, vec![], 11);
    r.ts_conn = true;
    r.take(Input::TransferServerReserve { gpu: GPU, items: vec![(1, 50)] });
    premise(r.m.quota(1, GPU).transfer == Some(50), "the Transfer Server reserves");
    r.ts_conn = false;
    r.take(Input::TransferServerReset);
}

/// Deployment 1 offloads its copy of a key to host storage, where deployment 2's copy of
/// the key lies.
fn foreign_merge() {
    let mut r = Rig::new();
    r.head(1, 1);
    r.claim(1, 1, vec![], 11);
    r.launch(1, 1, 1, 1, Some(11));
    let s1 = r.storage(1, GPU, 1);
    r.put(1, 1, TensorAccess::Shared, s1);
    r.head(2, 2);
    r.claim(2, 1, vec![], 21);
    r.launch(2, 2, 1, 1, Some(21));
    let s2 = r.storage(2, HOST, 1);
    r.put(2, 1, TensorAccess::Shared, s2);
    premise(r.tensor(1, HOST).is_some_and(|t| t.publisher.0 == 2), "deployment 2 holds the copy in host storage");
    r.take(Input::Offload { head: 1, epoch: 1, host: HOST, tag: 7 });
    premise(r.moves.len() == 1, "the offload copies deployment 1's storage");
    let (target, mv) = r.moves.pop_first().unwrap();
    r.made.insert(target, 1);
    r.take(mv.done(1));
}

/// A head opens a session of epoch 2, which its deployment does not hold, stating no token.
fn unclaimed_session() {
    let mut r = Rig::new();
    r.head(1, 1);
    r.claim(1, 1, vec![], 11);
    r.take(Input::OpenSession { head: 1, epoch: 2, generation: 1, token: None });
}

/// A head retires an unpublished trial epoch (adding it to `discarded`), then tries to reclaim
/// and publish the same epoch number under the same claim: refused in the design so a published
/// epoch can never remain private.
fn discarded_reuse() {
    let mut r = Rig::new();
    r.head(1, 1);
    r.claim(1, 1, vec![], 11);
    r.claim(1, 2, vec![1], 11);
    r.claim(1, 1, vec![], 11);
    r.take(Input::Publish { head: 1, epochs: vec![1] });
}

/// An allocation past a calibrated GPU's room while within the deployment's quota: refused in the
/// design.
fn no_device_admission() {
    let mut r = Rig::new();
    r.head(1, 1);
    r.claim(1, 1, vec![], 11);
    r.launch(1, 1, 1, 1, Some(11));
    r.take(Input::Calibrate { gpu: GPU, bytes: 2 });
    r.reserve(1, None, vec![(SANITIZER_ITEM, 1)]);
    premise(r.m.device(GPU).room == Some(2), "a room of two bytes stands");
    premise(r.m.device(GPU).usage() == Some(1), "one outside-quota byte is held");
    r.allocate(1, GPU, 2);
}

fn step_reclaim(q: &mut ReclaimQueue, input: ReclaimInput) -> Vec<ReclaimOutput> {
    q.take(input);
    drain(q)
}

/// Promoting a zero-shortfall FIFO head whose targets are all already exhausted must immediately
/// refuse it rather than leaving an exhausted positive-shortfall entry stuck in the queue.
fn no_exhausted_check_on_promote() {
    let mut q = ReclaimQueue::new();
    step_reclaim(
        &mut q,
        ReclaimInput::ProcConnected { proc_id: 1, deployment: 1, epoch: 1, reclaimable: true },
    );
    step_reclaim(
        &mut q,
        ReclaimInput::ProcConnected { proc_id: 2, deployment: 1, epoch: 2, reclaimable: true },
    );
    step_reclaim(
        &mut q,
        ReclaimInput::SetOverrun {
            owner: WindowOwner::Proc(2),
            gpu: GPU,
            item: 1,
            bytes: 100,
            targets: vec![(1, 1)],
        },
    );
    step_reclaim(&mut q, ReclaimInput::Reclaimed { proc_id: 1, gpu: GPU, exhausted: true });
    premise(
        q.demands().iter().any(|d| d.gpu == GPU && d.deployment == 1 && d.epoch == 1 && d.exhausted),
        "target epoch is marked exhausted under standing overrun demand",
    );
    step_reclaim(
        &mut q,
        ReclaimInput::Enqueue {
            id: 1,
            requester: WindowOwner::Proc(2),
            gpu: GPU,
            deployment: Some(1),
            epoch: Some(2),
            bytes: 0,
            targets: Vec::new(),
        },
    );
    premise(q.pending_on(GPU) == vec![1], "zero-shortfall waiter queued");
    let outs = step_reclaim(
        &mut q,
        ReclaimInput::Promote { id: 1, bytes: 50, targets: vec![(1, 1)] },
    );
    if !q.pending_on(GPU).is_empty()
        || !outs.iter().any(|o| matches!(
            o,
            ReclaimOutput::PendingRefused { id: 1, reason: ReclaimRefusal::Exhausted, .. }
        ))
    {
        violated(
            "NoExhaustedPending",
            format!("promoted request 1 remained pending with exhausted target: pending={:?} outs={outs:?}", q.pending_on(GPU)),
        );
    }
}

/// Reporting target exhaustion must never refuse a zero-shortfall FIFO waiter (`bytes == 0`,
/// empty targets) that is waiting on the window/queue rather than on reclaim.
fn refuse_zero_shortfall_on_exhausted() {
    let mut q = ReclaimQueue::new();
    step_reclaim(
        &mut q,
        ReclaimInput::ProcConnected { proc_id: 1, deployment: 1, epoch: 1, reclaimable: true },
    );
    step_reclaim(
        &mut q,
        ReclaimInput::ProcConnected { proc_id: 2, deployment: 1, epoch: 2, reclaimable: true },
    );
    step_reclaim(
        &mut q,
        ReclaimInput::SetOverrun {
            owner: WindowOwner::Proc(2),
            gpu: GPU,
            item: 1,
            bytes: 100,
            targets: vec![(1, 1)],
        },
    );
    step_reclaim(
        &mut q,
        ReclaimInput::Enqueue {
            id: 1,
            requester: WindowOwner::Proc(2),
            gpu: GPU,
            deployment: Some(1),
            epoch: Some(2),
            bytes: 0,
            targets: Vec::new(),
        },
    );
    premise(q.pending_on(GPU) == vec![1], "zero-shortfall waiter queued");
    let outs = step_reclaim(&mut q, ReclaimInput::Reclaimed { proc_id: 1, gpu: GPU, exhausted: true });
    if !q.pending_on(GPU).contains(&1)
        || outs.iter().any(|o| matches!(o, ReclaimOutput::PendingRefused { id: 1, .. }))
    {
        violated(
            "NoZeroShortfallExhaustedRefusal",
            format!("zero-shortfall waiter 1 was refused on exhausted report: outs={outs:?}"),
        );
    }
}

/// An overrun standing demand targeting a predecessor epoch must survive that predecessor's
/// disconnect and re-deliver `SendReclaim` when a replacement process of that epoch connects.
fn drop_overrun_demand_on_death() {
    let mut q = ReclaimQueue::new();
    step_reclaim(
        &mut q,
        ReclaimInput::ProcConnected { proc_id: 1, deployment: 1, epoch: 1, reclaimable: true },
    );
    step_reclaim(
        &mut q,
        ReclaimInput::ProcConnected { proc_id: 2, deployment: 1, epoch: 2, reclaimable: true },
    );
    step_reclaim(
        &mut q,
        ReclaimInput::SetOverrun {
            owner: WindowOwner::Proc(2),
            gpu: GPU,
            item: 1,
            bytes: 100,
            targets: vec![(1, 1)],
        },
    );
    premise(
        q.demands().iter().any(|d| d.gpu == GPU && d.deployment == 1 && d.epoch == 1 && d.bytes == 100),
        "overrun demand stands against predecessor epoch 1",
    );
    step_reclaim(&mut q, ReclaimInput::ProcGone { proc_id: 1 });
    if !q.demands().iter().any(|d| d.gpu == GPU && d.deployment == 1 && d.epoch == 1 && d.bytes == 100) {
        violated(
            "OverrunDemandKept",
            format!("overrun demand against epoch 1 dropped on predecessor death: demands={:?}", q.demands()),
        );
    }
    let outs = step_reclaim(
        &mut q,
        ReclaimInput::ProcConnected { proc_id: 3, deployment: 1, epoch: 1, reclaimable: true },
    );
    if !outs.iter().any(|o| matches!(
        o,
        ReclaimOutput::SendReclaim { proc_id: 3, gpu, deployment: 1, epoch: 1, bytes: 100 } if *gpu == GPU
    )) {
        violated(
            "OverrunDemandKept",
            format!("restarting predecessor proc 3 did not receive overrun reclaim demand: outs={outs:?}"),
        );
    }
}

/// An older epoch must never target a strictly newer epoch of the same deployment via `SetOverrun`
/// or `Enqueue`, nor evict the starting successor's pending admission.
fn allow_newer_epoch_target() {
    let mut q = ReclaimQueue::new();
    step_reclaim(
        &mut q,
        ReclaimInput::ProcConnected { proc_id: 1, deployment: 1, epoch: 1, reclaimable: true },
    );
    step_reclaim(
        &mut q,
        ReclaimInput::ProcConnected { proc_id: 2, deployment: 1, epoch: 2, reclaimable: true },
    );
    step_reclaim(
        &mut q,
        ReclaimInput::Enqueue {
            id: 1,
            requester: WindowOwner::Proc(2),
            gpu: GPU,
            deployment: Some(1),
            epoch: Some(2),
            bytes: 50,
            targets: vec![(1, 1)],
        },
    );
    premise(q.pending_on(GPU) == vec![1], "successor epoch 2 queued waiting on epoch 1");
    let outs = step_reclaim(
        &mut q,
        ReclaimInput::SetOverrun {
            owner: WindowOwner::Proc(1),
            gpu: GPU,
            item: 1,
            bytes: 100,
            targets: vec![(1, 2)],
        },
    );
    if q.demands().iter().any(|d| d.gpu == GPU && d.deployment == 1 && d.epoch == 2)
        || q.pending_on(GPU) != vec![1]
        || outs.iter().any(|o| matches!(o, ReclaimOutput::PendingRefused { id: 1, .. }))
    {
        violated(
            "EpochMonotoneTargets",
            format!(
                "older epoch 1 overrun targeted newer epoch 2: demands={:?} pending={:?} outs={outs:?}",
                q.demands(),
                q.pending_on(GPU),
            ),
        );
    }
}

/// A zero-shortfall request blocked behind an active measurement window must queue FIFO rather
/// than being dropped/refused.
fn window_block_drops_request() {
    let mut q = ReclaimQueue::new();
    step_reclaim(
        &mut q,
        ReclaimInput::ProcConnected { proc_id: 1, deployment: 1, epoch: 1, reclaimable: true },
    );
    step_reclaim(
        &mut q,
        ReclaimInput::ProcConnected { proc_id: 2, deployment: 1, epoch: 2, reclaimable: true },
    );
    let enter = step_reclaim(
        &mut q,
        ReclaimInput::EnterWindow { owner: WindowOwner::Proc(2), gpu: GPU, tag: 1 },
    );
    premise(
        enter.iter().any(|o| matches!(o, ReclaimOutput::WindowGranted { owner: WindowOwner::Proc(2), .. })),
        "proc 2 holds the GPU window",
    );
    let outs = step_reclaim(
        &mut q,
        ReclaimInput::Enqueue {
            id: 1,
            requester: WindowOwner::Proc(1),
            gpu: GPU,
            deployment: Some(1),
            epoch: Some(1),
            bytes: 0,
            targets: Vec::new(),
        },
    );
    if q.pending_on(GPU) != vec![1]
        || outs.iter().any(|o| matches!(o, ReclaimOutput::PendingRefused { id: 1, .. }))
    {
        violated(
            "NoWindowBlockDrop",
            format!("zero-shortfall request 1 behind active window was dropped: outs={outs:?}"),
        );
    }
}

/// A batch allocation whose combined size exceeds the deployment's quota limit: refused whole in
/// the design.
fn no_batch_admission() {
    let mut r = Rig::new();
    r.head(1, 1);
    r.claim(1, 1, vec![], 11);
    r.launch(1, 1, 1, 1, Some(11));
    r.reserve(1, Some(2), vec![]);
    premise(r.m.quota(1, GPU).limit == Some(2), "a limit of two bytes stands");
    r.allocate_batch(1, GPU, vec![2, 2]);
}

/// A batch allocation of `[1, 1]` whose observed sizes `[1, 2]` exceed the limit of two: refused
/// whole at the observed sizes in the design.
fn batch_stated_admission() {
    let mut r = Rig::new();
    r.head(1, 1);
    r.claim(1, 1, vec![], 11);
    r.launch(1, 1, 1, 1, Some(11));
    r.reserve(1, Some(2), vec![]);
    let first = r.allocate_batch(1, GPU, vec![1, 1]);
    premise(first.is_some(), "the batch of two one-byte storages is admitted");
    r.made_batch(first.unwrap(), vec![1, 2]);
}

/// A batch allocation past a calibrated GPU's room while no deployment quota limit is stated:
/// refused whole in the design.
fn no_batch_device_admission() {
    let mut r = Rig::new();
    r.head(1, 1);
    r.claim(1, 1, vec![], 11);
    r.launch(1, 1, 1, 1, Some(11));
    r.take(Input::Calibrate { gpu: GPU, bytes: 2 });
    premise(r.m.device(GPU).room == Some(2), "a room of two bytes stands");
    r.allocate_batch(1, GPU, vec![2, 2]);
}

/// A batch allocation of `[1, 1]` whose observed sizes `[1, 2]` exceed the limit of two: in the
/// design both storages roll back atomically; granting the first and dropping the second violates
/// `BatchAtomicity`.
fn partial_batch_grant() {
    let mut r = Rig::new();
    r.head(1, 1);
    r.claim(1, 1, vec![], 11);
    r.launch(1, 1, 1, 1, Some(11));
    r.reserve(1, Some(2), vec![]);
    let first = r.allocate_batch(1, GPU, vec![1, 1]);
    premise(first.is_some(), "the batch of two one-byte storages is admitted");
    r.made_batch(first.unwrap(), vec![1, 2]);
}

/// A worker reserves `SANITIZER_ITEM` and disconnects while its epoch is claimed:
/// `NoLostOutside` forbids outside-quota reservations from entering `lost`.
fn lost_outside() {
    let mut r = Rig::new();
    r.head(1, 1);
    r.claim(1, 1, vec![], 11);
    r.launch(1, 1, 1, 1, Some(11));
    r.reserve(1, None, vec![(SANITIZER_ITEM, 10)]);
    premise(r.m.outside_usage(1, GPU) == Some(10), "sanitizer bytes reserved");
    r.take(Input::DisconnectProc { proc_id: 1 });
}

/// A worker reserves `SANITIZER_ITEM` past the deployment's outside-quota cap on GPU:
/// refused in the design with `OutsideExceeded`.
fn no_outside_limit_admission() {
    let mut r = Rig::new();
    r.head(1, 1);
    r.claim(1, 1, vec![], 11);
    r.launch(1, 1, 1, 1, Some(11));
    r.take(Input::SetOutsideLimit { deployment: 1, gpu: GPU, bytes: 1 });
    premise(r.m.outside_limit(1, GPU) == Some(1), "an outside limit of one byte stands");
    r.reserve(1, None, vec![(SANITIZER_ITEM, 2)]);
}

fn main() {
    let scenarios: [(&str, fn()); 28] = [
        ("ShrinkingLimit", shrinking_limit),
        ("NoAdmission", no_admission),
        ("StatedAdmission", stated_admission),
        ("UnadmittedReplace", unadmitted_replace),
        ("HiddenReplace", hidden_replace),
        ("HiddenMerge", hidden_merge),
        ("StaleAccess", stale_access),
        ("ForeignRead", foreign_read),
        ("TrialVisible", trial_visible),
        ("UnheldEpoch", unheld_epoch),
        ("BlindPromote", blind_promote),
        ("UnfencedWriter", unfenced_writer),
        ("KeptChildReservation", kept_child_reservation),
        ("ForeignMerge", foreign_merge),
        ("UnclaimedSession", unclaimed_session),
        ("DiscardedReuse", discarded_reuse),
        ("NoDeviceAdmission", no_device_admission),
        ("NoExhaustedCheckOnPromote", no_exhausted_check_on_promote),
        ("RefuseZeroShortfallOnExhausted", refuse_zero_shortfall_on_exhausted),
        ("DropOverrunDemandOnDeath", drop_overrun_demand_on_death),
        ("WindowBlockDropsRequest", window_block_drops_request),
        ("AllowNewerEpochTarget", allow_newer_epoch_target),
        ("NoBatchAdmission", no_batch_admission),
        ("BatchStatedAdmission", batch_stated_admission),
        ("NoBatchDeviceAdmission", no_batch_device_admission),
        ("PartialBatchGrant", partial_batch_grant),
        ("LostOutside", lost_outside),
        ("NoOutsideLimitAdmission", no_outside_limit_admission),
    ];
    let only = std::env::args().nth(1);
    for (name, run) in scenarios {
        if only.as_deref().map_or(true, |o| o == name) {
            run();
        }
    }
}
