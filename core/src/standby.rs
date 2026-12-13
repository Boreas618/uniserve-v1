//! Verified failure-domain standby lifecycle state machine.
//!
//! Owns every failure-domain standby transition in pure `hlse-core` (verified in place with
//! Verus, zero `assume`, `admit`, `external_body`, or `unsafe`):
//! - **Domain partition integrity**: every node maps to a valid failure domain (`domain_of[n] <
//!   domains.len()`) and every domain member index is in bounds and maps back to its domain.
//! - **Whole-domain promotion safety**: a domain enters `Phase::Parked` or `Phase::Promoting` only
//!   when every live member holds a parked standby; any member lacking one forces whole-domain
//!   relaunch instead.
//! - **No orphaned standbys**: gone or retired nodes, and domains in `Phase::Absent` or
//!   `Phase::Relaunching`, never retain a live standby record.
//! - **Deferred allocation discipline**: `Phase::Allocating` holds iff the domain records the
//!   triggering host in `deferred`, and clearing or abandoning the round clears `deferred`.
//! - **No launch-number minting**: the machine never computes launch numbers; it requests them via
//!   [`Action::Allocate`] and consumes each number upon [`Action::Spawn`] or [`Action::Relaunch`].

use vstd::prelude::*;

use crate::collections::FifoQueue;
use crate::machine::Machine;
use crate::updater::EpochRecordState;

verus! {

/// Configured standby storage policy (`worker_config.standby_storage`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum StoragePolicy {
    /// Keep graph pools resident unless any member device is crowded; otherwise suspend.
    Auto,
    /// Always keep graph pools resident on devices.
    Resident,
    /// Always move graph pools to host storage while parked.
    Suspended,
}

/// What a spawned standby keeps on its devices, chosen uniformly for an entire domain.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Storage {
    /// Graph pools stay mapped on devices while the standby parks.
    Resident,
    /// Graph pools move to host storage while parked and restore at their addresses on promotion.
    Suspended,
}

/// What a node's devices and host memory can keep of a parked standby.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct StandbyRoom {
    /// Whether any device on the node lacks room beside the serving engine for resident graph pools.
    pub crowded: bool,
    /// Whether the standby's graph pools fit in host storage while suspended.
    pub fits_suspended: bool,
}

/// Deployment standby options (`worker_config`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct StandbyOptions {
    pub enabled: bool,
    pub storage: StoragePolicy,
}

/// One node's engine of an epoch, as the standby rules see it.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RunningProcess {
    pub host: String,
    pub group: String,
    pub rank: u32,
    pub launch: u64,
    /// Launch number allocated from the caller's single launch counter for this node's next engine.
    pub standby_launch: Option<u64>,
    /// Cross-node epoch shared by members of the same failure domain, or `None` for a singleton.
    pub epoch: Option<u64>,
}

/// What the daemon is to do to an engine, emitted by [`Standbys`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Action {
    Spawn {
        host: String,
        group: String,
        rank: u32,
        launch: u64,
        storage: Storage,
    },
    Promote {
        host: String,
        launch: u64,
    },
    Stop {
        host: String,
        group: String,
        launch: u64,
    },
    Relaunch {
        host: String,
        group: String,
        rank: u32,
        launch: u64,
    },
    Terminate {
        host: String,
        launch: u64,
    },
    Allocate {
        host: String,
        group: String,
        rank: u32,
    },
    Migrate {
        host: String,
    },
}

/// Where a failure domain stands in its standby lifecycle.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Phase {
    /// No standby is active.
    Absent,
    /// Standbys were spawned and are preparing to park.
    Starting,
    /// Every live member's standby is parked and ready for whole-domain promotion.
    Parked,
    /// Whole-domain promotion was issued and `acknowledged` members have acknowledged it.
    Promoting { acknowledged: usize },
    /// Every live member is relaunching, with `awaiting` members not yet serving.
    Relaunching { awaiting: usize },
    /// A replacement round awaits launch numbers from the caller's launch counter.
    Allocating,
}

impl Phase {
    /// Canonical lowercase name reported by daemon status APIs.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Absent => "absent",
            Self::Starting => "starting",
            Self::Parked => "parked",
            Self::Promoting { .. } => "promoting",
            Self::Relaunching { .. } => "relaunching",
            Self::Allocating => "allocating",
        }
    }
}

/// Every input reaching [`Standbys`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Input {
    /// Start standbys for every `Phase::Absent` domain whose epoch is serving and has room.
    Serve {
        status: EpochRecordState,
        options: StandbyOptions,
        facts: Vec<(String, StandbyRoom)>,
    },
    /// The standby of `host` reported `Parked` at `launch`.
    Parked { host: String, launch: u64 },
    /// The standby of `host` failed to start, died, or failed preparation.
    StandbyLost { host: String },
    /// The serving engine of `host` failed; `replaces_domain` indicates a process-fatal failure.
    Failed { host: String, replaces_domain: bool },
    /// Caller allocated `launch` from the group/rank launch counter for `host`'s next engine.
    Allocated { host: String, launch: u64 },
    /// Promotion of `host`'s parked standby took effect at `launch`.
    Promoted { host: String, launch: u64 },
    /// Promotion of `host`'s standby failed; fall back to whole-domain relaunch.
    PromoteFailed { host: String },
    /// The relaunched serving engine of `host` is serving at `launch`.
    Relaunched { host: String, launch: u64 },
    /// A GPU on `host` requires hardware recovery; stop the domain and request migration.
    Unusable { host: String },
    /// The epoch stopped serving on `host`; terminate its standby unless a replacement owns it.
    Retired { host: String },
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Standby {
    launch: u64,
    parked: bool,
}

#[derive(Clone, Debug)]
struct Node {
    process: RunningProcess,
    standby: Option<Standby>,
    gone: bool,
    retired: bool,
}

fn clone_string(s: &String) -> (res: String)
    ensures
        res@ == s@,
{
    let mut out = String::new();
    out.append(s.as_str());
    out
}

fn str_eq(a: &str, b: &str) -> (res: bool)
    ensures
        res <==> (a@ == b@),
{
    let ab = a.as_bytes();
    let bb = b.as_bytes();
    proof {
        assert(ab@ == vstd::utf8::encode_utf8(a@));
        assert(bb@ == vstd::utf8::encode_utf8(b@));
    }
    if ab.len() != bb.len() {
        return false;
    }
    let mut i: usize = 0;
    while i < ab.len()
        invariant
            0 <= i <= ab@.len(),
            ab@.len() == bb@.len(),
            ab@ == vstd::utf8::encode_utf8(a@),
            bb@ == vstd::utf8::encode_utf8(b@),
            forall|k: int| 0 <= k < i ==> ab@[k] == bb@[k],
        decreases ab@.len() - i,
    {
        if ab[i] != bb[i] {
            return false;
        }
        i = i + 1;
    }
    proof {
        assert(ab@ =~= bb@);
        vstd::utf8::encode_utf8_valid_utf8(a@);
        vstd::utf8::encode_utf8_valid_utf8(b@);
        vstd::utf8::encode_utf8_decode_utf8(a@);
        vstd::utf8::encode_utf8_decode_utf8(b@);
        assert(vstd::utf8::decode_utf8(ab@) == a@);
        assert(vstd::utf8::decode_utf8(bb@) == b@);
    }
    true
}

fn choose_storage(mode: StoragePolicy, observed: &Vec<StandbyRoom>) -> (res: Option<Storage>) {
    let resolved = match mode {
        StoragePolicy::Resident => Storage::Resident,
        StoragePolicy::Suspended => Storage::Suspended,
        StoragePolicy::Auto => {
            let mut crowded = false;
            let mut i: usize = 0;
            while i < observed.len()
                invariant
                    0 <= i <= observed@.len(),
                decreases observed@.len() - i,
            {
                if observed[i].crowded {
                    crowded = true;
                    break;
                }
                i = i + 1;
            }
            if crowded {
                Storage::Suspended
            } else {
                Storage::Resident
            }
        }
    };
    match resolved {
        Storage::Suspended => {
            let mut i: usize = 0;
            while i < observed.len()
                invariant
                    0 <= i <= observed@.len(),
                decreases observed@.len() - i,
            {
                if !observed[i].fits_suspended {
                    return None;
                }
                i = i + 1;
            }
            Some(Storage::Suspended)
        }
        Storage::Resident => Some(Storage::Resident),
    }
}

/// Pure, Verus-verified failure-domain standby state machine.
#[derive(Clone, Debug)]
pub struct Standbys {
    nodes: Vec<Node>,
    domains: Vec<Vec<usize>>,
    domain_of: Vec<usize>,
    phases: Vec<Phase>,
    deferred: Vec<Option<String>>,
    outputs: FifoQueue<Action>,
}

impl Standbys {
    /// Creates a [`Standbys`] machine over `processes`, partitioning nodes that share a cross-node
    /// `epoch` into one failure domain and placing nodes with `epoch: None` in singleton domains.
    pub fn new(processes: Vec<RunningProcess>) -> (res: Self)
        ensures
            res.inv(),
            res.spec_nodes_len() == processes@.len(),
    {
        let mut nodes: Vec<Node> = Vec::new();
        let mut domains: Vec<Vec<usize>> = Vec::new();
        let mut domain_of: Vec<usize> = Vec::new();
        let mut epoch_domains: Vec<(u64, usize)> = Vec::new();

        let mut i: usize = 0;
        while i < processes.len()
            invariant
                0 <= i <= processes@.len(),
                nodes@.len() == i,
                domain_of@.len() == i,
                forall|k: int| 0 <= k < i ==> (#[trigger] domain_of@[k]) < domains@.len(),
                forall|k: int| 0 <= k < i ==> (#[trigger] nodes@[k]).standby.is_none(),
                forall|d: int, m: int|
                    0 <= d < domains@.len() && 0 <= m < domains@[d]@.len() ==> {
                        let idx = (#[trigger] domains@[d]@[m]) as int;
                        0 <= idx < i && domain_of@[idx] == d
                    },
                forall|e: int| 0 <= e < epoch_domains@.len()
                    ==> (#[trigger] epoch_domains@[e]).1 < domains@.len(),
            decreases processes@.len() - i,
        {
            let proc_ref = &processes[i];
            let dom = match proc_ref.epoch {
                Some(ep) => {
                    let mut found: Option<usize> = None;
                    let mut j: usize = 0;
                    while j < epoch_domains.len()
                        invariant
                            0 <= j <= epoch_domains@.len(),
                            forall|e: int| 0 <= e < epoch_domains@.len()
                                ==> (#[trigger] epoch_domains@[e]).1 < domains@.len(),
                            found.is_some() ==> found.unwrap() < domains@.len(),
                        decreases epoch_domains@.len() - j,
                    {
                        if epoch_domains[j].0 == ep {
                            found = Some(epoch_domains[j].1);
                            break;
                        }
                        j = j + 1;
                    }
                    match found {
                        Some(d) => d,
                        None => {
                            let d = domains.len();
                            domains.push(Vec::new());
                            epoch_domains.push((ep, d));
                            d
                        }
                    }
                }
                None => {
                    let d = domains.len();
                    domains.push(Vec::new());
                    d
                }
            };
            let mut members: Vec<usize> = Vec::new();
            domains.set_and_swap(dom, &mut members);
            members.push(i);
            domains.set_and_swap(dom, &mut members);
            domain_of.push(dom);
            nodes.push(Node {
                process: RunningProcess {
                    host: clone_string(&proc_ref.host),
                    group: clone_string(&proc_ref.group),
                    rank: proc_ref.rank,
                    launch: proc_ref.launch,
                    standby_launch: proc_ref.standby_launch,
                    epoch: proc_ref.epoch,
                },
                standby: None,
                gone: false,
                retired: false,
            });
            i = i + 1;
        }

        let mut phases: Vec<Phase> = Vec::new();
        let mut deferred: Vec<Option<String>> = Vec::new();
        let mut d: usize = 0;
        while d < domains.len()
            invariant
                0 <= d <= domains@.len(),
                phases@.len() == d,
                deferred@.len() == d,
                forall|k: int| 0 <= k < d ==> (#[trigger] phases@[k]) == Phase::Absent,
                forall|k: int| 0 <= k < d ==> (#[trigger] deferred@[k]).is_none(),
            decreases domains@.len() - d,
        {
            phases.push(Phase::Absent);
            deferred.push(None);
            d = d + 1;
        }

        Self {
            nodes,
            domains,
            domain_of,
            phases,
            deferred,
            outputs: FifoQueue::new(),
        }
    }

    pub closed spec fn spec_nodes_len(&self) -> nat {
        self.nodes@.len()
    }

    pub closed spec fn spec_domains_len(&self) -> nat {
        self.domains@.len()
    }

    spec fn spec_node_live(node: Node) -> bool {
        !node.gone && !node.retired
    }

    pub closed spec fn spec_phase_at(&self, domain: int) -> Phase
        recommends
            0 <= domain < self.spec_domains_len(),
    {
        self.phases@[domain]
    }

    /// Inductive safety invariant of [`Standbys`].
    pub closed spec fn spec_inv(&self) -> bool {
        &&& self.outputs.wf()
        &&& self.domain_of@.len() == self.nodes@.len()
        &&& self.phases@.len() == self.domains@.len()
        &&& self.deferred@.len() == self.domains@.len()
        &&& forall|n: int| 0 <= n < self.nodes@.len()
            ==> (#[trigger] self.domain_of@[n]) < self.domains@.len()
        &&& forall|d: int, m: int|
            0 <= d < self.domains@.len() && 0 <= m < self.domains@[d]@.len() ==> {
                let idx = (#[trigger] self.domains@[d]@[m]) as int;
                0 <= idx < self.nodes@.len() && self.domain_of@[idx] == d
            }
        &&& forall|n: int| 0 <= n < self.nodes@.len() ==> {
            let node = #[trigger] self.nodes@[n];
            (!Self::spec_node_live(node) ==> node.standby.is_none())
        }
        &&& forall|d: int| 0 <= d < self.domains@.len() ==> {
            let phase = #[trigger] self.phases@[d];
            &&& (matches!(phase, Phase::Allocating) <==> self.deferred@[d].is_some())
            &&& (match phase {
                Phase::Relaunching { awaiting } => awaiting >= 1,
                _ => true,
            })
            &&& (matches!(phase, Phase::Absent | Phase::Relaunching { .. }) ==> forall|n: int|
                0 <= n < self.nodes@.len() && self.domain_of@[n] == d
                    ==> (#[trigger] self.nodes@[n]).standby.is_none())
            &&& (matches!(phase, Phase::Parked | Phase::Promoting { .. }) ==> forall|n: int|
                0 <= n < self.nodes@.len()
                    && self.domain_of@[n] == d
                    && Self::spec_node_live(#[trigger] self.nodes@[n])
                    ==> (self.nodes@[n].standby.is_some()
                        && self.nodes@[n].standby.unwrap().parked))
        }
    }

    /// Number of failure domains.
    pub fn domain_count(&self) -> (res: usize)
        requires
            self.inv(),
        ensures
            res == self.spec_domains_len(),
    {
        self.domains.len()
    }

    /// Current phase of `domain`, if in bounds.
    pub fn phase(&self, domain: usize) -> (res: Option<Phase>)
        requires
            self.inv(),
        ensures
            domain < self.spec_domains_len() ==> res == Some(self.spec_phase_at(domain as int)),
            domain >= self.spec_domains_len() ==> res.is_none(),
    {
        if domain < self.phases.len() {
            Some(self.phases[domain])
        } else {
            None
        }
    }

    /// 1-to-1 specification transition relation on `(pre, post, input)`.
    pub closed spec fn spec_transition(pre: Self, post: Self, _input: Input) -> bool {
        &&& post.spec_inv()
        &&& post.nodes@.len() == pre.nodes@.len()
        &&& post.domains@.len() == pre.domains@.len()
        &&& post.domain_of@ == pre.domain_of@
        // Monotonicity of `gone` and `retired`: once a node is gone or retired, it stays so.
        &&& forall|n: int| 0 <= n < pre.nodes@.len() ==> {
            &&& ((#[trigger] pre.nodes@[n]).gone ==> post.nodes@[n].gone)
            &&& (pre.nodes@[n].retired ==> post.nodes@[n].retired)
        }
    }

    fn node_of(&self, host: &str) -> (res: Option<usize>)
        requires
            self.spec_inv(),
        ensures
            res.is_some() ==> res.unwrap() < self.nodes@.len(),
    {
        let mut i: usize = 0;
        while i < self.nodes.len()
            invariant
                0 <= i <= self.nodes@.len(),
            decreases self.nodes@.len() - i,
        {
            if str_eq(self.nodes[i].process.host.as_str(), host) {
                return Some(i);
            }
            i = i + 1;
        }
        None
    }

    fn live_nodes(&self, domain: usize) -> (res: Vec<usize>)
        requires
            self.spec_inv(),
            domain < self.domains@.len(),
        ensures
            forall|k: int| 0 <= k < res@.len() ==> {
                let idx = (#[trigger] res@[k]) as int;
                0 <= idx < self.nodes@.len()
                    && self.domain_of@[idx] == domain
                    && Self::spec_node_live(self.nodes@[idx])
            },
            forall|m: int| 0 <= m < self.domains@[domain as int]@.len() ==> {
                let n = (#[trigger] self.domains@[domain as int]@[m]) as int;
                Self::spec_node_live(self.nodes@[n])
                    ==> exists|k: int| 0 <= k < res@.len() && (#[trigger] res@[k]) as int == n
            },
    {
        let mut live: Vec<usize> = Vec::new();
        let mut i: usize = 0;
        while i < self.domains[domain].len()
            invariant
                0 <= i <= self.domains@[domain as int]@.len(),
                self.spec_inv(),
                domain < self.domains@.len(),
                forall|k: int| 0 <= k < live@.len() ==> {
                    let idx = (#[trigger] live@[k]) as int;
                    0 <= idx < self.nodes@.len()
                        && self.domain_of@[idx] == domain
                        && Self::spec_node_live(self.nodes@[idx])
                },
                forall|m: int| 0 <= m < i ==> {
                    let idx = (#[trigger] self.domains@[domain as int]@[m]) as int;
                    Self::spec_node_live(self.nodes@[idx])
                        ==> exists|k: int| 0 <= k < live@.len() && (#[trigger] live@[k]) as int == idx
                },
            decreases self.domains@[domain as int]@.len() - i,
        {
            let idx = self.domains[domain][i];
            if !self.nodes[idx].gone && !self.nodes[idx].retired {
                let ghost old_live = live@;
                live.push(idx);
                proof {
                    assert forall|m: int| 0 <= m < i + 1 implies {
                        let n = (#[trigger] self.domains@[domain as int]@[m]) as int;
                        Self::spec_node_live(self.nodes@[n])
                            ==> exists|k: int| 0 <= k < live@.len() && (#[trigger] live@[k]) as int == n
                    } by {
                        if m < i {
                            let n = self.domains@[domain as int]@[m] as int;
                            if Self::spec_node_live(self.nodes@[n]) {
                                let k = choose|k: int| 0 <= k < old_live.len() && old_live[k] as int == n;
                                assert(live@[k] == old_live[k]);
                            }
                        } else {
                            assert(live@[live@.len() - 1] == idx);
                        }
                    };
                }
            }
            i = i + 1;
        }
        live
    }

    fn all_domain_live_parked(&self, domain: usize) -> (res: bool)
        requires
            self.spec_inv(),
            domain < self.domains@.len(),
        ensures
            res <==> forall|n: int|
                0 <= n < self.nodes@.len()
                    && self.domain_of@[n] == domain
                    && Self::spec_node_live(#[trigger] self.nodes@[n])
                    ==> (self.nodes@[n].standby.is_some()
                        && self.nodes@[n].standby.unwrap().parked),
    {
        let mut n: usize = 0;
        while n < self.nodes.len()
            invariant
                0 <= n <= self.nodes@.len(),
                self.spec_inv(),
                domain < self.domains@.len(),
                forall|k: int| 0 <= k < n
                    && self.domain_of@[k] == domain
                    && Self::spec_node_live(#[trigger] self.nodes@[k])
                    ==> (self.nodes@[k].standby.is_some()
                        && self.nodes@[k].standby.unwrap().parked),
            decreases self.nodes@.len() - n,
        {
            if self.domain_of[n] == domain && !self.nodes[n].gone && !self.nodes[n].retired {
                let is_parked = match self.nodes[n].standby {
                    Some(st) => st.parked,
                    None => false,
                };
                if !is_parked {
                    return false;
                }
            }
            n = n + 1;
        }
        true
    }

    fn has_any_live_in_domain(&self, domain: usize) -> (res: bool)
        requires
            self.spec_inv(),
            domain < self.domains@.len(),
        ensures
            res <==> exists|n: int|
                0 <= n < self.nodes@.len()
                    && self.domain_of@[n] == domain
                    && Self::spec_node_live(#[trigger] self.nodes@[n]),
    {
        let mut n: usize = 0;
        while n < self.nodes.len()
            invariant
                0 <= n <= self.nodes@.len(),
                self.spec_inv(),
                domain < self.domains@.len(),
                forall|k: int| 0 <= k < n
                    && self.domain_of@[k] == domain
                    ==> !Self::spec_node_live(#[trigger] self.nodes@[k]),
            decreases self.nodes@.len() - n,
        {
            if self.domain_of[n] == domain && !self.nodes[n].gone && !self.nodes[n].retired {
                return true;
            }
            n = n + 1;
        }
        false
    }

    fn emit_allocate_actions(&mut self, domain: usize)
        requires
            old(self).spec_inv(),
            domain < old(self).domains@.len(),
        ensures
            final(self).spec_inv(),
            final(self).nodes@ == old(self).nodes@,
            final(self).domains@ == old(self).domains@,
            final(self).domain_of@ == old(self).domain_of@,
            final(self).phases@ == old(self).phases@,
            final(self).deferred@ == old(self).deferred@,
    {
        let live = self.live_nodes(domain);
        let mut i: usize = 0;
        while i < live.len()
            invariant
                0 <= i <= live@.len(),
                self.spec_inv(),
                self.nodes@ == old(self).nodes@,
                self.domains@ == old(self).domains@,
                self.domain_of@ == old(self).domain_of@,
                self.phases@ == old(self).phases@,
                self.deferred@ == old(self).deferred@,
                forall|k: int| 0 <= k < live@.len() ==> (#[trigger] live@[k]) < self.nodes@.len(),
            decreases live@.len() - i,
        {
            let idx = live[i];
            if self.nodes[idx].process.standby_launch.is_none() {
                let host = clone_string(&self.nodes[idx].process.host);
                let group = clone_string(&self.nodes[idx].process.group);
                let rank = self.nodes[idx].process.rank;
                self.outputs.push_back(Action::Allocate { host, group, rank });
            }
            i = i + 1;
        }
    }

    fn clear_domain_standbys(&mut self, domain: usize, skip: Option<usize>)
        requires
            old(self).spec_inv(),
            domain < old(self).domains@.len(),
            !match old(self).phases@[domain as int] {
                Phase::Parked | Phase::Promoting { .. } => true,
                _ => false,
            },
        ensures
            final(self).spec_inv(),
            final(self).nodes@.len() == old(self).nodes@.len(),
            final(self).domains@ == old(self).domains@,
            final(self).domain_of@ == old(self).domain_of@,
            final(self).phases@ == old(self).phases@,
            final(self).deferred@ == old(self).deferred@,
            forall|n: int| 0 <= n < old(self).nodes@.len() ==> {
                &&& (#[trigger] final(self).nodes@[n]).gone == old(self).nodes@[n].gone
                &&& final(self).nodes@[n].retired == old(self).nodes@[n].retired
                &&& (old(self).domain_of@[n] == domain ==> final(self).nodes@[n].standby.is_none())
                &&& (old(self).domain_of@[n] != domain ==> final(self).nodes@[n].standby == old(self).nodes@[n].standby)
            },
    {
        let mut n: usize = 0;
        while n < self.nodes.len()
            invariant
                0 <= n <= self.nodes@.len(),
                self.spec_inv(),
                self.nodes@.len() == old(self).nodes@.len(),
                self.domains@ == old(self).domains@,
                self.domain_of@ == old(self).domain_of@,
                self.phases@ == old(self).phases@,
                self.deferred@ == old(self).deferred@,
                domain < self.domains@.len(),
                !match self.phases@[domain as int] {
                    Phase::Parked | Phase::Promoting { .. } => true,
                    _ => false,
                },
                forall|k: int| 0 <= k < old(self).nodes@.len() ==> {
                    &&& (#[trigger] self.nodes@[k]).gone == old(self).nodes@[k].gone
                    &&& self.nodes@[k].retired == old(self).nodes@[k].retired
                    &&& (old(self).domain_of@[k] != domain ==> self.nodes@[k].standby == old(self).nodes@[k].standby)
                },
                forall|k: int| 0 <= k < n && self.domain_of@[k] == domain
                    ==> (#[trigger] self.nodes@[k]).standby.is_none(),
            decreases self.nodes@.len() - n,
        {
            if self.domain_of[n] == domain {
                let taken = self.nodes[n].standby;
                if let Some(st) = taken {
                    let is_skip = match skip {
                        Some(s) => s == n,
                        None => false,
                    };
                    let node = Node {
                        process: RunningProcess {
                            host: clone_string(&self.nodes[n].process.host),
                            group: clone_string(&self.nodes[n].process.group),
                            rank: self.nodes[n].process.rank,
                            launch: self.nodes[n].process.launch,
                            standby_launch: self.nodes[n].process.standby_launch,
                            epoch: self.nodes[n].process.epoch,
                        },
                        standby: None,
                        gone: self.nodes[n].gone,
                        retired: self.nodes[n].retired,
                    };
                    let host = clone_string(&self.nodes[n].process.host);
                    self.nodes.set(n, node);
                    if !is_skip {
                        self.outputs.push_back(Action::Terminate {
                            host,
                            launch: st.launch,
                        });
                    }
                }
            }
            n = n + 1;
        }
    }

    fn relaunch_all(&mut self, failed: &str, domain: usize) -> (started: bool)
        requires
            old(self).spec_inv(),
            domain < old(self).domains@.len(),
        ensures
            final(self).spec_inv(),
            final(self).nodes@.len() == old(self).nodes@.len(),
            final(self).domains@ == old(self).domains@,
            final(self).domain_of@ == old(self).domain_of@,
            forall|n: int| 0 <= n < old(self).nodes@.len() ==> {
                &&& ((#[trigger] old(self).nodes@[n]).gone ==> final(self).nodes@[n].gone)
                &&& (old(self).nodes@[n].retired ==> final(self).nodes@[n].retired)
            },
    {
        let live = self.live_nodes(domain);
        if live.len() == 0 {
            return false;
        }
        let mut check: usize = 0;
        while check < live.len()
            invariant
                0 <= check <= live@.len(),
                self.spec_inv(),
                *self == *old(self),
                forall|k: int| 0 <= k < live@.len() ==> (#[trigger] live@[k]) < self.nodes@.len(),
            decreases live@.len() - check,
        {
            if self.nodes[live[check]].process.standby_launch.is_none() {
                return false;
            }
            check = check + 1;
        }
        // Clear phase to Starting first so clearing standbys preserves `spec_inv`.
        self.phases.set(domain, Phase::Starting);
        self.deferred.set(domain, None);

        let mut i: usize = 0;
        while i < live.len()
            invariant
                0 <= i <= live@.len(),
                self.spec_inv(),
                self.nodes@.len() == old(self).nodes@.len(),
                self.domains@ == old(self).domains@,
                self.domain_of@ == old(self).domain_of@,
                domain < self.domains@.len(),
                self.phases@[domain as int] == Phase::Starting,
                forall|k: int| 0 <= k < live@.len() ==> {
                    let idx = (#[trigger] live@[k]) as int;
                    0 <= idx < self.nodes@.len()
                        && self.domain_of@[idx] == domain
                        && Self::spec_node_live(self.nodes@[idx])
                },
                forall|n: int| 0 <= n < old(self).nodes@.len() ==> {
                    &&& (self.nodes@[n].gone == old(self).nodes@[n].gone)
                    &&& (self.nodes@[n].retired == old(self).nodes@[n].retired)
                },
            decreases live@.len() - i,
        {
            let idx = live[i];
            let host = clone_string(&self.nodes[idx].process.host);
            let group = clone_string(&self.nodes[idx].process.group);
            let rank = self.nodes[idx].process.rank;
            let launch = self.nodes[idx].process.launch;
            let next = match self.nodes[idx].process.standby_launch {
                Some(l) => l,
                None => {
                    i = i + 1;
                    continue;
                }
            };
            let prev_standby = self.nodes[idx].standby;
            let node = Node {
                process: RunningProcess {
                    host: clone_string(&self.nodes[idx].process.host),
                    group: clone_string(&self.nodes[idx].process.group),
                    rank,
                    launch,
                    standby_launch: None,
                    epoch: self.nodes[idx].process.epoch,
                },
                standby: None,
                gone: self.nodes[idx].gone,
                retired: self.nodes[idx].retired,
            };
            self.nodes.set(idx, node);
            if let Some(st) = prev_standby {
                self.outputs.push_back(Action::Terminate {
                    host: clone_string(&host),
                    launch: st.launch,
                });
            }
            if !str_eq(host.as_str(), failed) {
                self.outputs.push_back(Action::Stop {
                    host: clone_string(&host),
                    group: clone_string(&group),
                    launch,
                });
            }
            self.outputs.push_back(Action::Relaunch {
                host,
                group,
                rank,
                launch: next,
            });
            i = i + 1;
        }
        // Clear any remaining standbys in the domain (defensive proof closure for `Relaunching`).
        self.clear_domain_standbys(domain, None);
        self.phases.set(
            domain,
            Phase::Relaunching {
                awaiting: live.len(),
            },
        );
        true
    }

    fn replace_domain(&mut self, host: &str, domain: usize)
        requires
            old(self).spec_inv(),
            domain < old(self).domains@.len(),
        ensures
            final(self).spec_inv(),
            final(self).nodes@.len() == old(self).nodes@.len(),
            final(self).domains@ == old(self).domains@,
            final(self).domain_of@ == old(self).domain_of@,
            forall|n: int| 0 <= n < old(self).nodes@.len() ==> {
                &&& ((#[trigger] old(self).nodes@[n]).gone ==> final(self).nodes@[n].gone)
                &&& (old(self).nodes@[n].retired ==> final(self).nodes@[n].retired)
            },
    {
        if !self.relaunch_all(host, domain) {
            let mut deferred_host = String::new();
            deferred_host.append(host);
            self.phases.set(domain, Phase::Allocating);
            self.deferred.set(domain, Some(deferred_host));
            self.emit_allocate_actions(domain);
        }
    }

    fn handle_serve(
        &mut self,
        status: EpochRecordState,
        options: StandbyOptions,
        facts: Vec<(String, StandbyRoom)>,
    )
        requires
            old(self).spec_inv(),
        ensures
            final(self).spec_inv(),
            final(self).nodes@.len() == old(self).nodes@.len(),
            final(self).domains@ == old(self).domains@,
            final(self).domain_of@ == old(self).domain_of@,
            forall|n: int| 0 <= n < old(self).nodes@.len() ==> {
                &&& ((#[trigger] old(self).nodes@[n]).gone ==> final(self).nodes@[n].gone)
                &&& (old(self).nodes@[n].retired ==> final(self).nodes@[n].retired)
            },
    {
        if !options.enabled || !matches!(status, EpochRecordState::Serving) {
            return;
        }
        let mut domain: usize = 0;
        while domain < self.domains.len()
            invariant
                0 <= domain <= self.domains@.len(),
                self.spec_inv(),
                self.nodes@.len() == old(self).nodes@.len(),
                self.domains@ == old(self).domains@,
                self.domain_of@ == old(self).domain_of@,
                forall|n: int| 0 <= n < old(self).nodes@.len() ==> {
                    &&& ((#[trigger] old(self).nodes@[n]).gone ==> self.nodes@[n].gone)
                    &&& (old(self).nodes@[n].retired ==> self.nodes@[n].retired)
                },
            decreases self.domains@.len() - domain,
        {
            if !matches!(self.phases[domain], Phase::Absent) {
                domain = domain + 1;
                continue;
            }
            let live = self.live_nodes(domain);
            if live.len() == 0 {
                domain = domain + 1;
                continue;
            }
            let mut observed: Vec<StandbyRoom> = Vec::new();
            let mut missing_fact = false;
            let mut needs_alloc = false;
            let mut li: usize = 0;
            while li < live.len()
                invariant
                    0 <= li <= live@.len(),
                    forall|k: int| 0 <= k < live@.len() ==> (#[trigger] live@[k]) < self.nodes@.len(),
                    !needs_alloc ==> forall|k: int| 0 <= k < li
                        ==> self.nodes@[live@[k] as int].process.standby_launch.is_some(),
                decreases live@.len() - li,
            {
                let idx = live[li];
                if self.nodes[idx].process.standby_launch.is_none() {
                    needs_alloc = true;
                }
                let mut found: Option<StandbyRoom> = None;
                let mut fi: usize = 0;
                while fi < facts.len()
                    invariant
                        0 <= fi <= facts@.len(),
                        idx < self.nodes@.len(),
                    decreases facts@.len() - fi,
                {
                    if str_eq(facts[fi].0.as_str(), self.nodes[idx].process.host.as_str()) {
                        found = Some(facts[fi].1);
                        break;
                    }
                    fi = fi + 1;
                }
                match found {
                    Some(room) => observed.push(room),
                    None => {
                        missing_fact = true;
                        break;
                    }
                }
                li = li + 1;
            }
            if missing_fact {
                domain = domain + 1;
                continue;
            }
            let storage = match choose_storage(options.storage, &observed) {
                Some(s) => s,
                None => {
                    domain = domain + 1;
                    continue;
                }
            };
            if needs_alloc {
                self.emit_allocate_actions(domain);
                domain = domain + 1;
                continue;
            }
            self.phases.set(domain, Phase::Starting);
            let mut si: usize = 0;
            while si < live.len()
                invariant
                    0 <= si <= live@.len(),
                    self.spec_inv(),
                    self.nodes@.len() == old(self).nodes@.len(),
                    self.domains@ == old(self).domains@,
                    self.domain_of@ == old(self).domain_of@,
                    domain < self.domains@.len(),
                    self.phases@[domain as int] == Phase::Starting,
                    forall|k: int| 0 <= k < live@.len() ==> {
                        let idx = (#[trigger] live@[k]) as int;
                        0 <= idx < self.nodes@.len()
                            && self.domain_of@[idx] == domain
                            && Self::spec_node_live(self.nodes@[idx])
                    },
                    forall|n: int| 0 <= n < old(self).nodes@.len() ==> {
                        &&& ((#[trigger] old(self).nodes@[n]).gone ==> self.nodes@[n].gone)
                        &&& (old(self).nodes@[n].retired ==> self.nodes@[n].retired)
                    },
                decreases live@.len() - si,
            {
                let idx = live[si];
                if let Some(launch) = self.nodes[idx].process.standby_launch {
                    let host = clone_string(&self.nodes[idx].process.host);
                    let group = clone_string(&self.nodes[idx].process.group);
                    let rank = self.nodes[idx].process.rank;
                    let node = Node {
                        process: RunningProcess {
                            host: clone_string(&self.nodes[idx].process.host),
                            group: clone_string(&self.nodes[idx].process.group),
                            rank,
                            launch: self.nodes[idx].process.launch,
                            standby_launch: None,
                            epoch: self.nodes[idx].process.epoch,
                        },
                        standby: Some(Standby {
                            launch,
                            parked: false,
                        }),
                        gone: self.nodes[idx].gone,
                        retired: self.nodes[idx].retired,
                    };
                    self.nodes.set(idx, node);
                    self.outputs.push_back(Action::Spawn {
                        host,
                        group,
                        rank,
                        launch,
                        storage,
                    });
                }
                si = si + 1;
            }
            domain = domain + 1;
        }
    }

    fn handle_parked(&mut self, host: &str, launch: u64)
        requires
            old(self).spec_inv(),
        ensures
            final(self).spec_inv(),
            final(self).nodes@.len() == old(self).nodes@.len(),
            final(self).domains@ == old(self).domains@,
            final(self).domain_of@ == old(self).domain_of@,
            forall|n: int| 0 <= n < old(self).nodes@.len() ==> {
                &&& ((#[trigger] old(self).nodes@[n]).gone ==> final(self).nodes@[n].gone)
                &&& (old(self).nodes@[n].retired ==> final(self).nodes@[n].retired)
            },
    {
        let idx = match self.node_of(host) {
            Some(n) => n,
            None => return,
        };
        let domain = self.domain_of[idx];
        match self.nodes[idx].standby {
            Some(st) if st.launch == launch => {
                let node = Node {
                    process: RunningProcess {
                        host: clone_string(&self.nodes[idx].process.host),
                        group: clone_string(&self.nodes[idx].process.group),
                        rank: self.nodes[idx].process.rank,
                        launch: self.nodes[idx].process.launch,
                        standby_launch: self.nodes[idx].process.standby_launch,
                        epoch: self.nodes[idx].process.epoch,
                    },
                    standby: Some(Standby {
                        launch: st.launch,
                        parked: true,
                    }),
                    gone: self.nodes[idx].gone,
                    retired: self.nodes[idx].retired,
                };
                self.nodes.set(idx, node);
            }
            _ => return,
        }
        if matches!(self.phases[domain], Phase::Starting) && self.all_domain_live_parked(domain) {
            self.phases.set(domain, Phase::Parked);
        }
    }

    fn handle_standby_lost(&mut self, host: &str)
        requires
            old(self).spec_inv(),
        ensures
            final(self).spec_inv(),
            final(self).nodes@.len() == old(self).nodes@.len(),
            final(self).domains@ == old(self).domains@,
            final(self).domain_of@ == old(self).domain_of@,
            forall|n: int| 0 <= n < old(self).nodes@.len() ==> {
                &&& ((#[trigger] old(self).nodes@[n]).gone ==> final(self).nodes@[n].gone)
                &&& (old(self).nodes@[n].retired ==> final(self).nodes@[n].retired)
            },
    {
        let idx = match self.node_of(host) {
            Some(n) => n,
            None => return,
        };
        let domain = self.domain_of[idx];
        if !matches!(self.phases[domain], Phase::Starting | Phase::Parked) {
            return;
        }
        self.phases.set(domain, Phase::Starting);
        self.clear_domain_standbys(domain, Some(idx));
        self.phases.set(domain, Phase::Absent);
    }

    fn handle_failed(&mut self, host: &str, replaces_domain: bool)
        requires
            old(self).spec_inv(),
        ensures
            final(self).spec_inv(),
            final(self).nodes@.len() == old(self).nodes@.len(),
            final(self).domains@ == old(self).domains@,
            final(self).domain_of@ == old(self).domain_of@,
            forall|n: int| 0 <= n < old(self).nodes@.len() ==> {
                &&& ((#[trigger] old(self).nodes@[n]).gone ==> final(self).nodes@[n].gone)
                &&& (old(self).nodes@[n].retired ==> final(self).nodes@[n].retired)
            },
    {
        if !replaces_domain {
            return;
        }
        let idx = match self.node_of(host) {
            Some(n) => n,
            None => return,
        };
        if self.nodes[idx].gone || self.nodes[idx].retired {
            return;
        }
        let domain = self.domain_of[idx];
        if matches!(
            self.phases[domain],
            Phase::Promoting { .. } | Phase::Relaunching { .. } | Phase::Allocating
        ) {
            return;
        }
        let live = self.live_nodes(domain);
        if live.len() == 0 {
            return;
        }
        if self.all_domain_live_parked(domain) {
            self.phases.set(domain, Phase::Promoting { acknowledged: 0 });
            let mut i: usize = 0;
            while i < live.len()
                invariant
                    0 <= i <= live@.len(),
                    self.spec_inv(),
                    self.nodes@.len() == old(self).nodes@.len(),
                    self.domains@ == old(self).domains@,
                    self.domain_of@ == old(self).domain_of@,
                    domain < self.domains@.len(),
                    self.phases@[domain as int] == (Phase::Promoting { acknowledged: 0 }),
                    forall|k: int| 0 <= k < live@.len() ==> {
                        let n = (#[trigger] live@[k]) as int;
                        0 <= n < self.nodes@.len()
                            && self.domain_of@[n] == domain
                            && Self::spec_node_live(self.nodes@[n])
                    },
                    forall|n: int| 0 <= n < old(self).nodes@.len() ==> {
                        &&& (self.nodes@[n].gone == old(self).nodes@[n].gone)
                        &&& (self.nodes@[n].retired == old(self).nodes@[n].retired)
                    },
                decreases live@.len() - i,
            {
                let n = live[i];
                if let Some(st) = self.nodes[n].standby {
                    let h = clone_string(&self.nodes[n].process.host);
                    self.outputs.push_back(Action::Promote {
                        host: h,
                        launch: st.launch,
                    });
                }
                i = i + 1;
            }
            return;
        }
        self.replace_domain(host, domain);
    }

    fn handle_allocated(&mut self, host: &str, launch: u64)
        requires
            old(self).spec_inv(),
        ensures
            final(self).spec_inv(),
            final(self).nodes@.len() == old(self).nodes@.len(),
            final(self).domains@ == old(self).domains@,
            final(self).domain_of@ == old(self).domain_of@,
            forall|n: int| 0 <= n < old(self).nodes@.len() ==> {
                &&& ((#[trigger] old(self).nodes@[n]).gone ==> final(self).nodes@[n].gone)
                &&& (old(self).nodes@[n].retired ==> final(self).nodes@[n].retired)
            },
    {
        let idx = match self.node_of(host) {
            Some(n) => n,
            None => return,
        };
        let node = Node {
            process: RunningProcess {
                host: clone_string(&self.nodes[idx].process.host),
                group: clone_string(&self.nodes[idx].process.group),
                rank: self.nodes[idx].process.rank,
                launch: self.nodes[idx].process.launch,
                standby_launch: Some(launch),
                epoch: self.nodes[idx].process.epoch,
            },
            standby: self.nodes[idx].standby,
            gone: self.nodes[idx].gone,
            retired: self.nodes[idx].retired,
        };
        self.nodes.set(idx, node);
        let domain = self.domain_of[idx];
        if !matches!(self.phases[domain], Phase::Allocating) {
            return;
        }
        let live = self.live_nodes(domain);
        let mut i: usize = 0;
        while i < live.len()
            invariant
                0 <= i <= live@.len(),
                self.spec_inv(),
                self.nodes@.len() == old(self).nodes@.len(),
                self.domains@ == old(self).domains@,
                self.domain_of@ == old(self).domain_of@,
                domain < self.domains@.len(),
                forall|k: int| 0 <= k < live@.len() ==> (#[trigger] live@[k]) < self.nodes@.len(),
                forall|n: int| 0 <= n < old(self).nodes@.len() ==> {
                    &&& ((#[trigger] old(self).nodes@[n]).gone ==> self.nodes@[n].gone)
                    &&& (old(self).nodes@[n].retired ==> self.nodes@[n].retired)
                },
            decreases live@.len() - i,
        {
            if self.nodes[live[i]].process.standby_launch.is_none() {
                return;
            }
            i = i + 1;
        }
        let failed = match &self.deferred[domain] {
            Some(h) => Some(clone_string(h)),
            None => None,
        };
        if let Some(failed_host) = failed {
            let _ = self.relaunch_all(failed_host.as_str(), domain);
        }
    }

    fn handle_promoted(&mut self, host: &str, launch: u64)
        requires
            old(self).spec_inv(),
        ensures
            final(self).spec_inv(),
            final(self).nodes@.len() == old(self).nodes@.len(),
            final(self).domains@ == old(self).domains@,
            final(self).domain_of@ == old(self).domain_of@,
            forall|n: int| 0 <= n < old(self).nodes@.len() ==> {
                &&& ((#[trigger] old(self).nodes@[n]).gone ==> final(self).nodes@[n].gone)
                &&& (old(self).nodes@[n].retired ==> final(self).nodes@[n].retired)
            },
    {
        let idx = match self.node_of(host) {
            Some(n) => n,
            None => return,
        };
        let domain = self.domain_of[idx];
        let acknowledged = match self.phases[domain] {
            Phase::Promoting { acknowledged } => acknowledged,
            _ => return,
        };
        let matches_launch = match self.nodes[idx].standby {
            Some(st) => st.launch == launch,
            None => false,
        };
        if !matches_launch {
            return;
        }
        let live = self.live_nodes(domain);
        let next_ack = if acknowledged < usize::MAX {
            acknowledged + 1
        } else {
            acknowledged
        };
        if next_ack < live.len() {
            self.phases.set(domain, Phase::Promoting { acknowledged: next_ack });
            return;
        }
        self.phases.set(domain, Phase::Starting);
        let mut i: usize = 0;
        while i < live.len()
            invariant
                0 <= i <= live@.len(),
                self.spec_inv(),
                self.nodes@.len() == old(self).nodes@.len(),
                self.domains@ == old(self).domains@,
                self.domain_of@ == old(self).domain_of@,
                domain < self.domains@.len(),
                self.phases@[domain as int] == Phase::Starting,
                forall|k: int| 0 <= k < live@.len() ==> {
                    let n = (#[trigger] live@[k]) as int;
                    0 <= n < self.nodes@.len()
                        && self.domain_of@[n] == domain
                        && Self::spec_node_live(self.nodes@[n])
                },
                forall|n: int| 0 <= n < old(self).nodes@.len() ==> {
                    &&& (self.nodes@[n].gone == old(self).nodes@[n].gone)
                    &&& (self.nodes@[n].retired == old(self).nodes@[n].retired)
                },
            decreases live@.len() - i,
        {
            let n = live[i];
            let old_host = clone_string(&self.nodes[n].process.host);
            let old_group = clone_string(&self.nodes[n].process.group);
            let old_launch = self.nodes[n].process.launch;
            self.outputs.push_back(Action::Stop {
                host: old_host,
                group: old_group,
                launch: old_launch,
            });
            if let Some(st) = self.nodes[n].standby {
                let node = Node {
                    process: RunningProcess {
                        host: clone_string(&self.nodes[n].process.host),
                        group: clone_string(&self.nodes[n].process.group),
                        rank: self.nodes[n].process.rank,
                        launch: st.launch,
                        standby_launch: None,
                        epoch: self.nodes[n].process.epoch,
                    },
                    standby: None,
                    gone: self.nodes[n].gone,
                    retired: self.nodes[n].retired,
                };
                self.nodes.set(n, node);
            }
            i = i + 1;
        }
        self.clear_domain_standbys(domain, None);
        self.phases.set(domain, Phase::Absent);
    }

    fn handle_promote_failed(&mut self, host: &str)
        requires
            old(self).spec_inv(),
        ensures
            final(self).spec_inv(),
            final(self).nodes@.len() == old(self).nodes@.len(),
            final(self).domains@ == old(self).domains@,
            final(self).domain_of@ == old(self).domain_of@,
            forall|n: int| 0 <= n < old(self).nodes@.len() ==> {
                &&& ((#[trigger] old(self).nodes@[n]).gone ==> final(self).nodes@[n].gone)
                &&& (old(self).nodes@[n].retired ==> final(self).nodes@[n].retired)
            },
    {
        let idx = match self.node_of(host) {
            Some(n) => n,
            None => return,
        };
        let domain = self.domain_of[idx];
        if !matches!(self.phases[domain], Phase::Promoting { .. }) {
            return;
        }
        self.replace_domain(host, domain);
    }

    fn handle_relaunched(&mut self, host: &str, launch: u64)
        requires
            old(self).spec_inv(),
        ensures
            final(self).spec_inv(),
            final(self).nodes@.len() == old(self).nodes@.len(),
            final(self).domains@ == old(self).domains@,
            final(self).domain_of@ == old(self).domain_of@,
            forall|n: int| 0 <= n < old(self).nodes@.len() ==> {
                &&& ((#[trigger] old(self).nodes@[n]).gone ==> final(self).nodes@[n].gone)
                &&& (old(self).nodes@[n].retired ==> final(self).nodes@[n].retired)
            },
    {
        let idx = match self.node_of(host) {
            Some(n) => n,
            None => return,
        };
        let domain = self.domain_of[idx];
        let awaiting = match self.phases[domain] {
            Phase::Relaunching { awaiting } => awaiting,
            _ => return,
        };
        let node = Node {
            process: RunningProcess {
                host: clone_string(&self.nodes[idx].process.host),
                group: clone_string(&self.nodes[idx].process.group),
                rank: self.nodes[idx].process.rank,
                launch,
                standby_launch: None,
                epoch: self.nodes[idx].process.epoch,
            },
            standby: self.nodes[idx].standby,
            gone: self.nodes[idx].gone,
            retired: self.nodes[idx].retired,
        };
        self.nodes.set(idx, node);
        if awaiting <= 1 {
            self.phases.set(domain, Phase::Absent);
        } else {
            self.phases.set(
                domain,
                Phase::Relaunching {
                    awaiting: awaiting - 1,
                },
            );
        }
    }

    fn handle_unusable(&mut self, host: &str)
        requires
            old(self).spec_inv(),
        ensures
            final(self).spec_inv(),
            final(self).nodes@.len() == old(self).nodes@.len(),
            final(self).domains@ == old(self).domains@,
            final(self).domain_of@ == old(self).domain_of@,
            forall|n: int| 0 <= n < old(self).nodes@.len() ==> {
                &&& ((#[trigger] old(self).nodes@[n]).gone ==> final(self).nodes@[n].gone)
                &&& (old(self).nodes@[n].retired ==> final(self).nodes@[n].retired)
            },
    {
        let idx = match self.node_of(host) {
            Some(n) => n,
            None => return,
        };
        let domain = self.domain_of[idx];
        let prev_standby = self.nodes[idx].standby;
        self.phases.set(domain, Phase::Starting);
        self.deferred.set(domain, None);
        let gone_node = Node {
            process: RunningProcess {
                host: clone_string(&self.nodes[idx].process.host),
                group: clone_string(&self.nodes[idx].process.group),
                rank: self.nodes[idx].process.rank,
                launch: self.nodes[idx].process.launch,
                standby_launch: self.nodes[idx].process.standby_launch,
                epoch: self.nodes[idx].process.epoch,
            },
            standby: None,
            gone: true,
            retired: self.nodes[idx].retired,
        };
        self.nodes.set(idx, gone_node);
        if let Some(st) = prev_standby {
            let mut h = String::new();
            h.append(host);
            self.outputs.push_back(Action::Terminate {
                host: h,
                launch: st.launch,
            });
        }
        let live = self.live_nodes(domain);
        let mut i: usize = 0;
        while i < live.len()
            invariant
                0 <= i <= live@.len(),
                self.spec_inv(),
                self.nodes@.len() == old(self).nodes@.len(),
                self.domains@ == old(self).domains@,
                self.domain_of@ == old(self).domain_of@,
                domain < self.domains@.len(),
                self.phases@[domain as int] == Phase::Starting,
                forall|k: int| 0 <= k < live@.len() ==> {
                    let n = (#[trigger] live@[k]) as int;
                    0 <= n < self.nodes@.len()
                        && self.domain_of@[n] == domain
                        && Self::spec_node_live(self.nodes@[n])
                },
                forall|n: int| 0 <= n < old(self).nodes@.len() ==> {
                    &&& ((#[trigger] old(self).nodes@[n]).gone ==> self.nodes@[n].gone)
                    &&& (old(self).nodes@[n].retired ==> self.nodes@[n].retired)
                },
            decreases live@.len() - i,
        {
            let n = live[i];
            let sib_standby = self.nodes[n].standby;
            let sib_host = clone_string(&self.nodes[n].process.host);
            let sib_group = clone_string(&self.nodes[n].process.group);
            let sib_launch = self.nodes[n].process.launch;
            if let Some(st) = sib_standby {
                let updated = Node {
                    process: RunningProcess {
                        host: clone_string(&self.nodes[n].process.host),
                        group: clone_string(&self.nodes[n].process.group),
                        rank: self.nodes[n].process.rank,
                        launch: sib_launch,
                        standby_launch: self.nodes[n].process.standby_launch,
                        epoch: self.nodes[n].process.epoch,
                    },
                    standby: None,
                    gone: self.nodes[n].gone,
                    retired: self.nodes[n].retired,
                };
                self.nodes.set(n, updated);
                self.outputs.push_back(Action::Terminate {
                    host: clone_string(&sib_host),
                    launch: st.launch,
                });
            }
            self.outputs.push_back(Action::Stop {
                host: sib_host,
                group: sib_group,
                launch: sib_launch,
            });
            i = i + 1;
        }
        self.clear_domain_standbys(domain, None);
        self.phases.set(domain, Phase::Absent);
        let mut migrate_host = String::new();
        migrate_host.append(host);
        self.outputs.push_back(Action::Migrate { host: migrate_host });
    }

    fn handle_retired(&mut self, host: &str)
        requires
            old(self).spec_inv(),
        ensures
            final(self).spec_inv(),
            final(self).nodes@.len() == old(self).nodes@.len(),
            final(self).domains@ == old(self).domains@,
            final(self).domain_of@ == old(self).domain_of@,
            forall|n: int| 0 <= n < old(self).nodes@.len() ==> {
                &&& ((#[trigger] old(self).nodes@[n]).gone ==> final(self).nodes@[n].gone)
                &&& (old(self).nodes@[n].retired ==> final(self).nodes@[n].retired)
            },
    {
        let idx = match self.node_of(host) {
            Some(n) => n,
            None => return,
        };
        let domain = self.domain_of[idx];
        if matches!(
            self.phases[domain],
            Phase::Promoting { .. } | Phase::Relaunching { .. }
        ) {
            return;
        }
        let prev_standby = self.nodes[idx].standby;
        let retired_node = Node {
            process: RunningProcess {
                host: clone_string(&self.nodes[idx].process.host),
                group: clone_string(&self.nodes[idx].process.group),
                rank: self.nodes[idx].process.rank,
                launch: self.nodes[idx].process.launch,
                standby_launch: self.nodes[idx].process.standby_launch,
                epoch: self.nodes[idx].process.epoch,
            },
            standby: None,
            gone: self.nodes[idx].gone,
            retired: true,
        };
        self.nodes.set(idx, retired_node);
        if let Some(st) = prev_standby {
            let mut h = String::new();
            h.append(host);
            self.outputs.push_back(Action::Terminate {
                host: h,
                launch: st.launch,
            });
        }
        if !self.has_any_live_in_domain(domain) {
            self.phases.set(domain, Phase::Absent);
            self.deferred.set(domain, None);
        } else if matches!(self.phases[domain], Phase::Starting)
            && self.all_domain_live_parked(domain)
        {
            self.phases.set(domain, Phase::Parked);
        }
    }
}

impl Machine for Standbys {
    type Input = Input;
    type Output = Action;

    closed spec fn inv(&self) -> bool {
        self.spec_inv()
    }

    closed spec fn spec_step(pre: Self, post: Self, input: Self::Input) -> bool {
        Self::spec_transition(pre, post, input)
    }

    fn take(&mut self, input: Self::Input) {
        match input {
            Input::Serve {
                status,
                options,
                facts,
            } => self.handle_serve(status, options, facts),
            Input::Parked { host, launch } => self.handle_parked(host.as_str(), launch),
            Input::StandbyLost { host } => self.handle_standby_lost(host.as_str()),
            Input::Failed {
                host,
                replaces_domain,
            } => self.handle_failed(host.as_str(), replaces_domain),
            Input::Allocated { host, launch } => self.handle_allocated(host.as_str(), launch),
            Input::Promoted { host, launch } => self.handle_promoted(host.as_str(), launch),
            Input::PromoteFailed { host } => self.handle_promote_failed(host.as_str()),
            Input::Relaunched { host, launch } => self.handle_relaunched(host.as_str(), launch),
            Input::Unusable { host } => self.handle_unusable(host.as_str()),
            Input::Retired { host } => self.handle_retired(host.as_str()),
        }
    }

    fn next(&mut self) -> Option<Self::Output> {
        self.outputs.pop_front()
    }
}

} // verus!

/// Read-only view of one failure domain's standby state for daemon reporting.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DomainState<'a> {
    pub hosts: Vec<&'a str>,
    pub phase: Phase,
}

impl Standbys {
    /// The failure domains: the engines replaced, promoted, or relaunched together.
    pub fn domains(&self) -> Vec<Vec<&RunningProcess>> {
        self.domains
            .iter()
            .map(|domain| {
                domain
                    .iter()
                    .map(|&node| &self.nodes[node].process)
                    .collect()
            })
            .collect()
    }

    /// Where the standby of each domain stands, for daemon status reports.
    pub fn state(&self) -> Vec<DomainState<'_>> {
        self.domains
            .iter()
            .enumerate()
            .map(|(domain, nodes)| DomainState {
                hosts: nodes
                    .iter()
                    .map(|&node| self.nodes[node].process.host.as_str())
                    .collect(),
                phase: self.phases[domain],
            })
            .collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::machine::drain;

    fn proc_entry(host: &str, epoch: Option<u64>) -> RunningProcess {
        RunningProcess {
            host: host.to_owned(),
            group: format!("main-{host}"),
            rank: 0,
            launch: 7,
            standby_launch: Some(8),
            epoch,
        }
    }

    fn drive(m: &mut Standbys, input: Input) -> Vec<Action> {
        m.take(input);
        drain(m)
    }

    #[test]
    fn serve_park_promote_and_stop_domain_through_machine() {
        let mut s = Standbys::new(vec![
            proc_entry("a", None),
            proc_entry("b", Some(3)),
            proc_entry("c", Some(3)),
        ]);
        assert_eq!(s.domain_count(), 2);
        let facts = vec![
            (
                "a".to_owned(),
                StandbyRoom {
                    crowded: false,
                    fits_suspended: true,
                },
            ),
            (
                "b".to_owned(),
                StandbyRoom {
                    crowded: false,
                    fits_suspended: true,
                },
            ),
            (
                "c".to_owned(),
                StandbyRoom {
                    crowded: false,
                    fits_suspended: true,
                },
            ),
        ];
        let spawned = drive(
            &mut s,
            Input::Serve {
                status: EpochRecordState::Serving,
                options: StandbyOptions {
                    enabled: true,
                    storage: StoragePolicy::Auto,
                },
                facts,
            },
        );
        assert_eq!(spawned.len(), 3);
        assert_eq!(s.phase(1), Some(Phase::Starting));

        assert!(
            drive(
                &mut s,
                Input::Parked {
                    host: "b".to_owned(),
                    launch: 8
                }
            )
            .is_empty()
        );
        assert!(
            drive(
                &mut s,
                Input::Parked {
                    host: "c".to_owned(),
                    launch: 8
                }
            )
            .is_empty()
        );
        assert_eq!(s.phase(1), Some(Phase::Parked));

        let promoted = drive(
            &mut s,
            Input::Failed {
                host: "b".to_owned(),
                replaces_domain: true,
            },
        );
        assert_eq!(
            promoted,
            vec![
                Action::Promote {
                    host: "b".to_owned(),
                    launch: 8
                },
                Action::Promote {
                    host: "c".to_owned(),
                    launch: 8
                },
            ]
        );
        assert!(
            drive(
                &mut s,
                Input::Promoted {
                    host: "b".to_owned(),
                    launch: 8
                }
            )
            .is_empty()
        );
        let stopped = drive(
            &mut s,
            Input::Promoted {
                host: "c".to_owned(),
                launch: 8,
            },
        );
        assert_eq!(
            stopped,
            vec![
                Action::Stop {
                    host: "b".to_owned(),
                    group: "main-b".to_owned(),
                    launch: 7
                },
                Action::Stop {
                    host: "c".to_owned(),
                    group: "main-c".to_owned(),
                    launch: 7
                },
            ]
        );
        assert_eq!(s.phase(1), Some(Phase::Absent));
    }

    #[test]
    fn deferred_allocation_triggers_domain_relaunch_when_all_launches_arrive() {
        let mut s = Standbys::new(vec![proc_entry("b", Some(3)), proc_entry("c", Some(3))]);
        let facts = vec![
            (
                "b".to_owned(),
                StandbyRoom {
                    crowded: false,
                    fits_suspended: true,
                },
            ),
            (
                "c".to_owned(),
                StandbyRoom {
                    crowded: false,
                    fits_suspended: true,
                },
            ),
        ];
        let _ = drive(
            &mut s,
            Input::Serve {
                status: EpochRecordState::Serving,
                options: StandbyOptions {
                    enabled: true,
                    storage: StoragePolicy::Auto,
                },
                facts,
            },
        );
        let _ = drive(
            &mut s,
            Input::StandbyLost {
                host: "b".to_owned(),
            },
        );
        let _ = drive(
            &mut s,
            Input::StandbyLost {
                host: "c".to_owned(),
            },
        );
        let alloc = drive(
            &mut s,
            Input::Failed {
                host: "b".to_owned(),
                replaces_domain: true,
            },
        );
        assert_eq!(
            alloc,
            vec![
                Action::Allocate {
                    host: "b".to_owned(),
                    group: "main-b".to_owned(),
                    rank: 0
                },
                Action::Allocate {
                    host: "c".to_owned(),
                    group: "main-c".to_owned(),
                    rank: 0
                },
            ]
        );
        assert_eq!(s.phase(0), Some(Phase::Allocating));
        assert!(
            drive(
                &mut s,
                Input::Allocated {
                    host: "b".to_owned(),
                    launch: 41
                }
            )
            .is_empty()
        );
        let relaunch = drive(
            &mut s,
            Input::Allocated {
                host: "c".to_owned(),
                launch: 42,
            },
        );
        assert_eq!(
            relaunch,
            vec![
                Action::Relaunch {
                    host: "b".to_owned(),
                    group: "main-b".to_owned(),
                    rank: 0,
                    launch: 41
                },
                Action::Stop {
                    host: "c".to_owned(),
                    group: "main-c".to_owned(),
                    launch: 7
                },
                Action::Relaunch {
                    host: "c".to_owned(),
                    group: "main-c".to_owned(),
                    rank: 0,
                    launch: 42
                },
            ]
        );
        assert_eq!(s.phase(0), Some(Phase::Relaunching { awaiting: 2 }));
    }
}
