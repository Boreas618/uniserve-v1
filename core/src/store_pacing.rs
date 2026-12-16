//! Verified host-tier store pacing, deferred behind-store eviction, and coalesced carrier
//! scheduling state machine (`tools/verification/scheduler/model/StorePacing.tla`).
//!
//! [`StorePacing`] enforces all four safety properties of `StorePacingProps.tla` for one worker
//! group's host-tier offload queue without timers, unbounded history sets, or shadow state:
//!
//! - **SP1 (`BudgetBounded`)**: In-flight store bytes never exceed `copy_budget` whenever more
//!   than one block is in flight; when `in_flight_bytes == 0`, a single block is always admitted
//!   so a block larger than `copy_budget` still makes progress.
//! - **SP2 (`InFlightExact`)**: `in_flight_bytes` equals the exact sum of byte sizes of all keys
//!   currently in `in_flight` (preventing byte-accounting drift on partial async `Copy` skips),
//!   and `pending` is strictly disjoint from `in_flight`.
//! - **SP3 (`NoEvictWhileStoring`)**: Reclaiming a key that is queued or in flight parks it in
//!   `behind_stores` (preserving its hot/cold `maintenance` lane priority) and emits
//!   `Output::Evict` only once that key leaves `storing`.
//! - **SP4 (`CarrierAndWaveBounded`)**: Every emitted `Output::SubmitStore` wave satisfies
//!   `1 <= keys.len() <= max_wave`, `batches_in_flight <= queue_depth`, and async `Copy` waves
//!   coalesce behind a single `pending_carrier` flag instead of spawning uncoalesced carriers.

use vstd::prelude::*;

use crate::collections::{DenseMap, FifoQueue};
#[cfg(verus_keep_ghost)]
use crate::collections::{
    dense_insert_vals_spec, dense_remove_vals_spec, lemma_seq_sum_at, lemma_seq_sum_push,
    lemma_seq_sum_swap_remove, seq_sum,
};
use crate::key::Key;
use crate::machine::Machine;

verus! {

/// Configuration of one group's host-tier store pacer.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct StorePacingConfig {
    /// Maximum aggregate bytes allowed in flight concurrently across multi-block waves (`>= 1`).
    pub copy_budget: u64,
    /// Maximum number of block keys submitted in a single `Request::Store` wave (`>= 1`).
    pub max_wave: usize,
    /// Maximum concurrent batches allowed in flight on the group (`>= 1`).
    pub queue_depth: u32,
}

/// Every input that drives [`StorePacing`] through [`Machine::take`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Input {
    /// Offer a published device block of `bytes` (`>= 1`) for host-tier offload.
    Offer { key: Key, bytes: u64 },
    /// Flush the next budget- and wave-bounded prefix of pending blocks into `in_flight`.
    Flush,
    /// Handle an asynchronous `Completion::Copy` on `copied_keys` from a submitted `wave_keys`:
    /// keys in `wave_keys` absent from `copied_keys` settle immediately (freeing their bytes and
    /// releasing any deferred `behind_stores` evictions), while non-empty `copied_keys` coalesce
    /// behind `pending_carrier`.
    AsyncCopy {
        wave_keys: Vec<Key>,
        copied_keys: Vec<Key>,
    },
    /// Settle keys whose direct `Store` (`Stored`/`Failed`) or async `Finish` completed.
    Ended { keys: Vec<Key> },
    /// Reclaim a device block: if queued or in flight, defer eviction in `behind_stores` (an
    /// online reclaim `maintenance = false` upgrades any prior `maintenance = true` deferral);
    /// otherwise emit `Output::Evict` immediately.
    Reclaim { key: Key, maintenance: bool },
    /// Record that a real or coalesced carrier batch launched on the group, carrying every
    /// uncarried async copy and clearing `pending_carrier`.
    BatchLaunched,
    /// Record that one in-flight batch on the group completed.
    BatchEnded,
}

/// Every output emitted by [`StorePacing`] through [`Machine::next`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Output {
    /// Submit a paced `Request::Store` wave (`1 <= keys.len() <= max_wave`).
    SubmitStore { keys: Vec<Key> },
    /// Submit `Request::Evict` for keys guaranteed outside `storing`.
    Evict { keys: Vec<Key>, maintenance: bool },
}

/// Exact byte-sum specification helper over a `DenseMap<Key, u64>`'s value sequence.
pub open spec fn spec_bytes_fn() -> spec_fn(u64) -> nat {
    |b: u64| b as nat
}

/// Pure, Verus-verified state machine for host-tier store pacing (`StorePacing.tla`).
///
/// All fields are private; every state transition enters exclusively through [`Machine::take`].
#[derive(Clone, Debug)]
pub struct StorePacing {
    copy_budget: u64,
    max_wave: usize,
    queue_depth: u32,
    pending: FifoQueue<(Key, u64)>,
    pending_keys: DenseMap<Key, u64>,
    in_flight: DenseMap<Key, u64>,
    in_flight_bytes: u64,
    behind_stores: DenseMap<Key, bool>,
    uncarried_copies: u64,
    pending_carrier: bool,
    batches_in_flight: u32,
    outputs: FifoQueue<Output>,
    refused: u64,
}

impl StorePacing {
    /// The set of all keys currently queued or in flight for host-tier store.
    pub closed spec fn storing_dom(&self) -> Set<Key> {
        self.pending_keys.dom_spec().union(self.in_flight.dom_spec())
    }

    pub closed spec fn spec_copy_budget(&self) -> u64 { self.copy_budget }
    pub closed spec fn spec_max_wave(&self) -> usize { self.max_wave }
    pub closed spec fn spec_queue_depth(&self) -> u32 { self.queue_depth }
    pub closed spec fn spec_in_flight_bytes(&self) -> u64 { self.in_flight_bytes }
    pub closed spec fn spec_pending_len(&self) -> nat { self.pending.view().len() }
    pub closed spec fn spec_in_flight_len(&self) -> nat { self.in_flight.keys_spec().len() }
    pub closed spec fn spec_behind_dom(&self) -> Set<Key> { self.behind_stores.dom_spec() }
    pub closed spec fn spec_pending_carrier(&self) -> bool { self.pending_carrier }
    pub closed spec fn spec_uncarried_copies(&self) -> u64 { self.uncarried_copies }
    pub closed spec fn spec_batches_in_flight(&self) -> u32 { self.batches_in_flight }
    pub closed spec fn spec_refused(&self) -> u64 { self.refused }

    /// Structural and safety invariant corresponding to `StorePacingProps.tla` (`SP1`–`SP4`).
    pub closed spec fn spec_inv(&self) -> bool {
        &&& self.copy_budget >= 1
        &&& self.max_wave >= 1
        &&& self.queue_depth >= 1
        &&& self.pending.wf()
        &&& self.pending_keys.wf()
        &&& self.in_flight.wf()
        &&& self.behind_stores.wf()
        &&& self.outputs.wf()
        // SP1: multi-block in-flight bytes never exceed copy_budget.
        &&& (self.in_flight.keys_spec().len() <= 1 || self.in_flight_bytes <= self.copy_budget)
        // SP2: exact in-flight byte sum, positive sizes, disjoint pending vs in-flight.
        &&& self.in_flight_bytes as nat == seq_sum(self.in_flight.vals_spec(), spec_bytes_fn())
        &&& forall|k: Key|
            self.in_flight.dom_spec().contains(k) ==> self.in_flight.map_view()[k] >= 1
        &&& forall|k: Key|
            self.pending_keys.dom_spec().contains(k) ==> self.pending_keys.map_view()[k] >= 1
        &&& self.pending_keys.dom_spec().disjoint(self.in_flight.dom_spec())
        &&& forall|i: int, j: int|
            0 <= i < j < self.pending.view().len()
                ==> self.pending.view()[i].0 != self.pending.view()[j].0
        &&& forall|i: int|
            0 <= i < self.pending.view().len() ==> {
                let entry = #[trigger] self.pending.view()[i];
                self.pending_keys.dom_spec().contains(entry.0)
                    && self.pending_keys.map_view()[entry.0] == entry.1
            }
        &&& forall|k: Key|
            self.pending_keys.dom_spec().contains(k) ==> exists|i: int|
                0 <= i < self.pending.view().len() && #[trigger] self.pending.view()[i].0 == k
        // SP3: deferred evictions live strictly within storing.
        &&& self.behind_stores.dom_spec().subset_of(self.storing_dom())
        // SP4: bounded batches, coalesced carrier flag, bounded store waves in outputs.
        &&& self.batches_in_flight <= self.queue_depth
        &&& (self.pending_carrier <==> self.uncarried_copies > 0)
        &&& forall|i: int|
            0 <= i < self.outputs.view().len() ==> match #[trigger] self.outputs.view()[i] {
                Output::SubmitStore { keys } => 1 <= keys@.len() <= self.max_wave,
                Output::Evict { keys, .. } => keys@.len() >= 1,
            }
    }

    /// Creates a new [`StorePacing`] machine, clamping zero configuration bounds to `1`.
    pub fn new(config: StorePacingConfig) -> (res: Self)
        ensures
            res.spec_inv(),
            res.spec_in_flight_bytes() == 0,
            res.spec_batches_in_flight() == 0,
            !res.spec_pending_carrier(),
    {
        let copy_budget = if config.copy_budget == 0 { 1 } else { config.copy_budget };
        let max_wave = if config.max_wave == 0 { 1 } else { config.max_wave };
        let queue_depth = if config.queue_depth == 0 { 1 } else { config.queue_depth };
        Self {
            copy_budget,
            max_wave,
            queue_depth,
            pending: FifoQueue::new(),
            pending_keys: DenseMap::new(),
            in_flight: DenseMap::new(),
            in_flight_bytes: 0,
            behind_stores: DenseMap::new(),
            uncarried_copies: 0,
            pending_carrier: false,
            batches_in_flight: 0,
            outputs: FifoQueue::new(),
            refused: 0,
        }
    }

    /// Configured per-group copy budget in bytes.
    pub fn copy_budget(&self) -> (res: u64)
        requires
            self.spec_inv(),
        ensures
            res == self.spec_copy_budget(),
    {
        self.copy_budget
    }

    /// Configured maximum keys per store wave.
    pub fn max_wave(&self) -> (res: usize)
        requires
            self.spec_inv(),
        ensures
            res == self.spec_max_wave(),
    {
        self.max_wave
    }

    /// Configured maximum concurrent batches on the group.
    pub fn queue_depth(&self) -> (res: u32)
        requires
            self.spec_inv(),
        ensures
            res == self.spec_queue_depth(),
    {
        self.queue_depth
    }

    /// Current bytes in flight across active host-tier store waves.
    pub fn in_flight_bytes(&self) -> (res: u64)
        requires
            self.spec_inv(),
        ensures
            res == self.spec_in_flight_bytes(),
    {
        self.in_flight_bytes
    }

    /// Number of keys currently queued in `pending`.
    pub fn pending_len(&self) -> (res: usize)
        requires
            self.spec_inv(),
        ensures
            res as nat == self.spec_pending_len(),
    {
        self.pending.len()
    }

    /// Number of keys currently in flight.
    pub fn in_flight_len(&self) -> (res: usize)
        requires
            self.spec_inv(),
        ensures
            res as nat == self.spec_in_flight_len(),
    {
        self.in_flight.len()
    }

    /// Whether `key` is currently queued or in flight for a host-tier store.
    pub fn is_storing(&self, key: &Key) -> (res: bool)
        requires
            self.spec_inv(),
        ensures
            res <==> self.storing_dom().contains(*key),
    {
        self.pending_keys.contains_key(key) || self.in_flight.contains_key(key)
    }

    /// Deferred eviction lane (`Some(maintenance)`) if `key` is waiting in `behind_stores`.
    pub fn behind_store(&self, key: &Key) -> (res: Option<bool>)
        requires
            self.spec_inv(),
        ensures
            res.is_some() <==> self.spec_behind_dom().contains(*key),
    {
        match self.behind_stores.get(key) {
            Some(m) => Some(*m),
            None => None,
        }
    }

    /// Whether one or more async copies are awaiting a real or coalesced carrier batch.
    pub fn pending_carrier(&self) -> (res: bool)
        requires
            self.spec_inv(),
        ensures
            res == self.spec_pending_carrier(),
    {
        self.pending_carrier
    }

    /// Number of uncarried async copy waves coalesced behind `pending_carrier`.
    pub fn uncarried_copies(&self) -> (res: u64)
        requires
            self.spec_inv(),
        ensures
            res == self.spec_uncarried_copies(),
    {
        self.uncarried_copies
    }

    /// Active batches currently in flight on the group.
    pub fn batches_in_flight(&self) -> (res: u32)
        requires
            self.spec_inv(),
        ensures
            res == self.spec_batches_in_flight(),
    {
        self.batches_in_flight
    }

    /// Whether a carrier or real batch can launch without exceeding `queue_depth`.
    pub fn can_launch_batch(&self) -> (res: bool)
        requires
            self.spec_inv(),
        ensures
            res <==> self.spec_batches_in_flight() < self.spec_queue_depth(),
    {
        self.batches_in_flight < self.queue_depth
    }

    /// Count of refused malformed or duplicate inputs.
    pub fn refusals(&self) -> (res: u64)
        requires
            self.spec_inv(),
        ensures
            res == self.spec_refused(),
    {
        self.refused
    }

    fn refuse(&mut self)
        requires
            old(self).spec_inv(),
        ensures
            final(self).spec_inv(),
            final(self).in_flight_bytes == old(self).in_flight_bytes,
    {
        if self.refused < u64::MAX {
            self.refused = self.refused + 1;
        }
    }

    /// Enqueues a newly offered device block if not already queued or in flight.
    fn handle_offer(&mut self, key: Key, bytes: u64)
        requires
            old(self).spec_inv(),
        ensures
            final(self).spec_inv(),
    {
        if bytes == 0 || self.pending_keys.contains_key(&key) || self.in_flight.contains_key(&key) {
            self.refuse();
            return;
        }
        let ghost old_pending = self.pending.view();
        let ghost old_pk = self.pending_keys.map_view();
        self.pending.push_back((key, bytes));
        let _ = self.pending_keys.insert(key, bytes);
        proof {
            let new_p = self.pending.view();
            let new_pk = self.pending_keys.map_view();
            assert(new_p =~= old_pending.push((key, bytes)));
            assert(new_pk =~= old_pk.insert(key, bytes));
            assert forall|i: int, j: int|
                0 <= i < j < new_p.len() implies new_p[i].0 != new_p[j].0
            by {
                if j < old_pending.len() {
                    assert(old_pending[i].0 != old_pending[j].0);
                } else {
                    assert(new_p[j].0 == key);
                    assert(old_pk.dom().contains(old_pending[i].0));
                    assert(!old_pk.dom().contains(key));
                }
            };
            assert forall|k: Key|
                self.pending_keys.dom_spec().contains(k) implies exists|i: int|
                    0 <= i < new_p.len() && #[trigger] new_p[i].0 == k
            by {
                if k == key {
                    let idx = old_pending.len() as int;
                    assert(new_p[idx].0 == key);
                } else {
                    assert(old_pk.dom().contains(k));
                    let idx = choose|i: int| 0 <= i < old_pending.len() && old_pending[i].0 == k;
                    assert(new_p[idx].0 == k);
                }
            };
            assert(self.behind_stores.dom_spec().subset_of(self.storing_dom()));
        }
    }

    /// Inserts an absent `(key, bytes)` into `in_flight` and updates `in_flight_bytes` exactly.
    fn add_in_flight(&mut self, key: Key, bytes: u64)
        requires
            old(self).in_flight.wf(),
            !old(self).in_flight.dom_spec().contains(key),
            bytes >= 1,
            old(self).in_flight_bytes as nat == seq_sum(old(self).in_flight.vals_spec(), spec_bytes_fn()),
            old(self).in_flight_bytes <= u64::MAX - bytes,
        ensures
            final(self).in_flight.wf(),
            final(self).in_flight.map_view() =~= old(self).in_flight.map_view().insert(key, bytes),
            final(self).in_flight.keys_spec().len() == old(self).in_flight.keys_spec().len() + 1,
            final(self).in_flight_bytes == old(self).in_flight_bytes + bytes,
            final(self).in_flight_bytes as nat == seq_sum(final(self).in_flight.vals_spec(), spec_bytes_fn()),
            final(self).copy_budget == old(self).copy_budget,
            final(self).max_wave == old(self).max_wave,
            final(self).queue_depth == old(self).queue_depth,
            final(self).pending == old(self).pending,
            final(self).pending_keys == old(self).pending_keys,
            final(self).behind_stores == old(self).behind_stores,
            final(self).uncarried_copies == old(self).uncarried_copies,
            final(self).pending_carrier == old(self).pending_carrier,
            final(self).batches_in_flight == old(self).batches_in_flight,
            final(self).outputs == old(self).outputs,
            final(self).refused == old(self).refused,
    {
        let ghost pre_vals = self.in_flight.vals_spec();
        let _prev = self.in_flight.insert(key, bytes);
        self.in_flight_bytes = self.in_flight_bytes + bytes;
        proof {
            reveal(dense_insert_vals_spec);
            assert(_prev.is_none());
            assert(self.in_flight.vals_spec() =~= pre_vals.push(bytes));
            lemma_seq_sum_push(pre_vals, bytes, spec_bytes_fn());
            self.in_flight.lemma_wf_lens();
        }
    }

    /// Removes `key` from `in_flight` (if present) and subtracts its exact byte count.
    fn remove_in_flight(&mut self, key: &Key) -> (removed: Option<u64>)
        requires
            old(self).in_flight.wf(),
            old(self).in_flight_bytes as nat == seq_sum(old(self).in_flight.vals_spec(), spec_bytes_fn()),
        ensures
            final(self).in_flight.wf(),
            final(self).in_flight.map_view() =~= old(self).in_flight.map_view().remove(*key),
            old(self).in_flight.dom_spec().contains(*key) ==> (
                removed == Some(old(self).in_flight.map_view()[*key])
                && final(self).in_flight.keys_spec().len() + 1 == old(self).in_flight.keys_spec().len()
                && final(self).in_flight_bytes == old(self).in_flight_bytes - old(self).in_flight.map_view()[*key]
            ),
            !old(self).in_flight.dom_spec().contains(*key) ==> (
                removed.is_none()
                && final(self).in_flight.keys_spec().len() == old(self).in_flight.keys_spec().len()
                && final(self).in_flight_bytes == old(self).in_flight_bytes
            ),
            final(self).in_flight_bytes as nat == seq_sum(final(self).in_flight.vals_spec(), spec_bytes_fn()),
            final(self).copy_budget == old(self).copy_budget,
            final(self).max_wave == old(self).max_wave,
            final(self).queue_depth == old(self).queue_depth,
            final(self).pending == old(self).pending,
            final(self).pending_keys == old(self).pending_keys,
            final(self).behind_stores == old(self).behind_stores,
            final(self).uncarried_copies == old(self).uncarried_copies,
            final(self).pending_carrier == old(self).pending_carrier,
            final(self).batches_in_flight == old(self).batches_in_flight,
            final(self).outputs == old(self).outputs,
            final(self).refused == old(self).refused,
    {
        let ghost pre_keys = self.in_flight.keys_spec();
        let ghost pre_vals = self.in_flight.vals_spec();
        proof {
            self.in_flight.lemma_wf_lens();
        }
        match self.in_flight.remove(key) {
            Some(bytes) => {
                proof {
                    reveal(dense_remove_vals_spec);
                    let idx = choose|idx: int|
                        0 <= idx < pre_vals.len()
                        && pre_keys[idx] == *key
                        && pre_vals[idx] == bytes
                        && self.in_flight.vals_spec() =~= if idx == pre_vals.len() - 1 {
                            pre_vals.drop_last()
                        } else {
                            pre_vals.update(idx, pre_vals.last()).drop_last()
                        };
                    lemma_seq_sum_at(pre_vals, idx, spec_bytes_fn());
                    lemma_seq_sum_swap_remove(pre_vals, idx, spec_bytes_fn());
                    self.in_flight.lemma_wf_lens();
                }
                self.in_flight_bytes = self.in_flight_bytes - bytes;
                Some(bytes)
            }
            None => {
                proof {
                    reveal(dense_remove_vals_spec);
                    self.in_flight.lemma_wf_lens();
                }
                None
            }
        }
    }

    /// Flushes a single budget- and wave-bounded batch from `pending` into `in_flight`.
    fn handle_flush(&mut self)
        requires
            old(self).spec_inv(),
        ensures
            final(self).spec_inv(),
    {
        let mut wave: Vec<Key> = Vec::new();
        while wave.len() < self.max_wave
            invariant
                self.spec_inv(),
                wave@.len() <= self.max_wave,
            decreases self.max_wave - wave@.len(),
        {
            let next_bytes = match self.pending.peek_front() {
                Some(entry) => entry.1,
                None => break,
            };
            // SP1: allow one block when completely idle so a block > copy_budget makes progress;
            // once in_flight_bytes > 0, admit only while staying <= copy_budget.
            let fits = if self.in_flight_bytes == 0 {
                true
            } else {
                next_bytes <= self.copy_budget && self.in_flight_bytes <= self.copy_budget - next_bytes
            };
            if !fits {
                break;
            }
            let ghost old_p = self.pending.view();
            let ghost old_pk = self.pending_keys.map_view();
            let ghost old_if = self.in_flight.map_view();
            let ghost old_if_len = self.in_flight.keys_spec().len();
            let ghost old_if_bytes = self.in_flight_bytes;
            let Some((key, bytes)) = self.pending.pop_front() else {
                break;
            };
            let _ = self.pending_keys.remove(&key);
            proof {
                assert(old_p[0] == (key, bytes));
                assert(old_pk.dom().contains(key));
                assert(old_pk[key] == bytes);
                assert(bytes >= 1);
                assert(!old_if.dom().contains(key));
                if old_if_bytes == 0 {
                    // Since every in_flight entry has bytes >= 1 and their sum is 0, in_flight is empty.
                    if old_if_len > 0 {
                        self.in_flight.lemma_wf_lens();
                        self.in_flight.lemma_map_view_at(0);
                        lemma_seq_sum_at(self.in_flight.vals_spec(), 0, spec_bytes_fn());
                        assert(self.in_flight.vals_spec()[0] >= 1);
                        assert(false);
                    }
                    assert(old_if_len == 0);
                }
            }
            self.add_in_flight(key, bytes);
            wave.push(key);
            proof {
                let new_p = self.pending.view();
                assert(new_p =~= old_p.subrange(1, old_p.len() as int));
                assert forall|i: int, j: int|
                    0 <= i < j < new_p.len() implies new_p[i].0 != new_p[j].0
                by {
                    assert(new_p[i] == old_p[i + 1]);
                    assert(new_p[j] == old_p[j + 1]);
                };
                assert forall|i: int| 0 <= i < new_p.len() implies {
                    let entry = #[trigger] new_p[i];
                    self.pending_keys.dom_spec().contains(entry.0)
                        && self.pending_keys.map_view()[entry.0] == entry.1
                } by {
                    assert(new_p[i] == old_p[i + 1]);
                    assert(old_p[i + 1].0 != old_p[0].0);
                };
                assert forall|k: Key|
                    self.pending_keys.dom_spec().contains(k) implies exists|i: int|
                        0 <= i < new_p.len() && #[trigger] new_p[i].0 == k
                by {
                    assert(k != key);
                    assert(old_pk.dom().contains(k));
                    let j = choose|j: int| 0 <= j < old_p.len() && old_p[j].0 == k;
                    assert(j >= 1);
                    assert(new_p[j - 1].0 == k);
                };
                assert(self.storing_dom() =~= old_pk.dom().union(old_if.dom()));
                assert(self.behind_stores.dom_spec().subset_of(self.storing_dom()));
            }
        }
        if wave.len() > 0 {
            self.outputs.push_back(Output::SubmitStore { keys: wave });
        }
    }

    /// Settles `keys` out of `in_flight` and flushes any deferred `behind_stores` evictions,
    /// preserving online (`maintenance = false`) vs maintenance (`maintenance = true`) lanes.
    fn settle_keys(&mut self, keys: &Vec<Key>)
        requires
            old(self).spec_inv(),
        ensures
            final(self).spec_inv(),
    {
        let mut online_evicts: Vec<Key> = Vec::new();
        let mut maint_evicts: Vec<Key> = Vec::new();
        let mut i: usize = 0;
        while i < keys.len()
            invariant
                self.spec_inv(),
                i <= keys@.len(),
            decreases keys@.len() - i,
        {
            let key = keys[i];
            let ghost old_if_len = self.in_flight.keys_spec().len();
            let ghost old_if_bytes = self.in_flight_bytes;
            let removed = self.remove_in_flight(&key);
            if removed.is_some() {
                if let Some(is_maint) = self.behind_stores.remove(&key) {
                    if is_maint {
                        maint_evicts.push(key);
                    } else {
                        online_evicts.push(key);
                    }
                }
                proof {
                    if old_if_len > 1 {
                        assert(old_if_bytes <= self.copy_budget);
                        assert(self.in_flight_bytes <= old_if_bytes);
                    } else {
                        assert(self.in_flight.keys_spec().len() == 0);
                    }
                    assert(self.behind_stores.dom_spec().subset_of(self.storing_dom()));
                }
            }
            i += 1;
        }
        if online_evicts.len() > 0 {
            self.outputs.push_back(Output::Evict {
                keys: online_evicts,
                maintenance: false,
            });
        }
        if maint_evicts.len() > 0 {
            self.outputs.push_back(Output::Evict {
                keys: maint_evicts,
                maintenance: true,
            });
        }
    }

    /// Handles an asynchronous `Completion::Copy`: settles skipped keys immediately and coalesces
    /// the remaining copied wave behind `pending_carrier`.
    fn handle_async_copy(&mut self, wave_keys: Vec<Key>, copied_keys: Vec<Key>)
        requires
            old(self).spec_inv(),
        ensures
            final(self).spec_inv(),
    {
        let mut copied_set: DenseMap<Key, ()> = DenseMap::new();
        let mut ci: usize = 0;
        let mut has_in_flight_copied = false;
        while ci < copied_keys.len()
            invariant
                self.spec_inv(),
                copied_set.wf(),
                ci <= copied_keys@.len(),
            decreases copied_keys@.len() - ci,
        {
            let k = copied_keys[ci];
            let _ = copied_set.insert(k, ());
            if self.in_flight.contains_key(&k) {
                has_in_flight_copied = true;
            }
            ci += 1;
        }

        let mut skipped: Vec<Key> = Vec::new();
        let mut wi: usize = 0;
        while wi < wave_keys.len()
            invariant
                self.spec_inv(),
                copied_set.wf(),
                wi <= wave_keys@.len(),
            decreases wave_keys@.len() - wi,
        {
            let k = wave_keys[wi];
            if !copied_set.contains_key(&k) {
                skipped.push(k);
            }
            wi += 1;
        }
        self.settle_keys(&skipped);

        if has_in_flight_copied {
            if self.uncarried_copies < u64::MAX {
                self.uncarried_copies = self.uncarried_copies + 1;
            }
            self.pending_carrier = true;
        }
    }

    /// Reclaims `key`: defers in `behind_stores` if queued or in flight (SP3), else emits `Evict`.
    fn handle_reclaim(&mut self, key: Key, maintenance: bool)
        requires
            old(self).spec_inv(),
        ensures
            final(self).spec_inv(),
    {
        if self.pending_keys.contains_key(&key) || self.in_flight.contains_key(&key) {
            let next_maint = match self.behind_stores.get(&key) {
                Some(prev) => *prev && maintenance,
                None => maintenance,
            };
            let _ = self.behind_stores.insert(key, next_maint);
        } else {
            let mut keys: Vec<Key> = Vec::new();
            keys.push(key);
            self.outputs.push_back(Output::Evict { keys, maintenance });
        }
    }

    fn handle_batch_launched(&mut self)
        requires
            old(self).spec_inv(),
        ensures
            final(self).spec_inv(),
            old(self).batches_in_flight < old(self).queue_depth ==> (
                final(self).batches_in_flight == old(self).batches_in_flight + 1
                && !final(self).pending_carrier
                && final(self).uncarried_copies == 0
            ),
    {
        if self.batches_in_flight >= self.queue_depth {
            self.refuse();
            return;
        }
        self.batches_in_flight = self.batches_in_flight + 1;
        self.uncarried_copies = 0;
        self.pending_carrier = false;
    }

    fn handle_batch_ended(&mut self)
        requires
            old(self).spec_inv(),
        ensures
            final(self).spec_inv(),
            old(self).batches_in_flight > 0
                ==> final(self).batches_in_flight + 1 == old(self).batches_in_flight,
    {
        if self.batches_in_flight == 0 {
            self.refuse();
            return;
        }
        self.batches_in_flight = self.batches_in_flight - 1;
    }
}

impl Machine for StorePacing {
    type Input = Input;
    type Output = Output;

    closed spec fn inv(&self) -> bool {
        self.spec_inv()
    }

    closed spec fn spec_step(pre: Self, post: Self, input: Input) -> bool {
        &&& post.spec_inv()
        &&& (match input {
            Input::BatchLaunched =>
                pre.batches_in_flight < pre.queue_depth
                    ==> (post.batches_in_flight == pre.batches_in_flight + 1
                         && !post.pending_carrier
                         && post.uncarried_copies == 0),
            Input::BatchEnded =>
                pre.batches_in_flight > 0
                    ==> post.batches_in_flight + 1 == pre.batches_in_flight,
            _ => true,
        })
    }

    fn take(&mut self, input: Input) {
        match input {
            Input::Offer { key, bytes } => self.handle_offer(key, bytes),
            Input::Flush => self.handle_flush(),
            Input::AsyncCopy {
                wave_keys,
                copied_keys,
            } => self.handle_async_copy(wave_keys, copied_keys),
            Input::Ended { keys } => self.settle_keys(&keys),
            Input::Reclaim { key, maintenance } => self.handle_reclaim(key, maintenance),
            Input::BatchLaunched => self.handle_batch_launched(),
            Input::BatchEnded => self.handle_batch_ended(),
        }
    }

    fn next(&mut self) -> (res: Option<Output>) {
        self.outputs.pop_front()
    }
}

} // verus!

#[cfg(test)]
mod tests {
    use super::*;

    fn key(id: u8) -> Key {
        Key([id; 32])
    }

    fn drain(m: &mut StorePacing) -> Vec<Output> {
        let mut out = Vec::new();
        while let Some(item) = m.next() {
            out.push(item);
        }
        out
    }

    #[test]
    fn enforces_copy_budget_and_max_wave_with_oversize_progress() {
        let mut m = StorePacing::new(StorePacingConfig {
            copy_budget: 200,
            max_wave: 2,
            queue_depth: 2,
        });
        for id in 1..=5 {
            m.take(Input::Offer {
                key: key(id),
                bytes: 100,
            });
        }
        // First flush capped at 2 keys (200 bytes == copy_budget == max_wave).
        m.take(Input::Flush);
        assert_eq!(
            drain(&mut m),
            vec![Output::SubmitStore {
                keys: vec![key(1), key(2)]
            }]
        );
        assert_eq!(m.in_flight_bytes(), 200);
        // Second flush while at budget submits nothing (prevents UnpacedStore).
        m.take(Input::Flush);
        assert!(drain(&mut m).is_empty());

        // Settle all and test single block > copy_budget still makes progress when idle.
        m.take(Input::Ended {
            keys: vec![key(1), key(2)],
        });
        assert_eq!(m.in_flight_bytes(), 0);
        m.take(Input::Offer {
            key: key(9),
            bytes: 500,
        });
        // Drain 3,4,5 first then 9.
        m.take(Input::Flush);
        assert_eq!(
            drain(&mut m),
            vec![Output::SubmitStore {
                keys: vec![key(3), key(4)]
            }]
        );
        m.take(Input::Ended {
            keys: vec![key(3), key(4)],
        });
        m.take(Input::Flush);
        assert_eq!(
            drain(&mut m),
            vec![Output::SubmitStore { keys: vec![key(5)] }]
        );
        // Key 9 (500 bytes) does NOT piggyback while key 5 (100 bytes) is in flight.
        assert_eq!(m.in_flight_bytes(), 100);
        m.take(Input::Ended { keys: vec![key(5)] });
        m.take(Input::Flush);
        assert_eq!(
            drain(&mut m),
            vec![Output::SubmitStore { keys: vec![key(9)] }]
        );
        assert_eq!(m.in_flight_bytes(), 500);
    }

    #[test]
    fn partial_async_copy_frees_skipped_bytes_and_coalesces_carriers() {
        let mut m = StorePacing::new(StorePacingConfig {
            copy_budget: 300,
            max_wave: 4,
            queue_depth: 1,
        });
        for id in 1..=3 {
            m.take(Input::Offer {
                key: key(id),
                bytes: 100,
            });
        }
        m.take(Input::Flush);
        let _ = drain(&mut m);
        assert_eq!(m.in_flight_bytes(), 300);

        // Reclaim key 1 (maintenance) and key 2 (online) while storing -> deferred in behind_stores.
        m.take(Input::Reclaim {
            key: key(1),
            maintenance: true,
        });
        m.take(Input::Reclaim {
            key: key(2),
            maintenance: false,
        });
        assert!(drain(&mut m).is_empty());

        // AsyncCopy skips keys 1 & 2, copies only key 3: skipped bytes freed immediately and
        // behind_stores evictions emitted split by lane!
        m.take(Input::AsyncCopy {
            wave_keys: vec![key(1), key(2), key(3)],
            copied_keys: vec![key(3)],
        });
        assert_eq!(m.in_flight_bytes(), 100);
        assert!(m.pending_carrier());
        assert_eq!(m.uncarried_copies(), 1);
        assert_eq!(
            drain(&mut m),
            vec![
                Output::Evict {
                    keys: vec![key(2)],
                    maintenance: false,
                },
                Output::Evict {
                    keys: vec![key(1)],
                    maintenance: true,
                },
            ]
        );

        // Second wave coalesces onto the same pending_carrier without exceeding queue_depth.
        m.take(Input::Offer {
            key: key(4),
            bytes: 100,
        });
        m.take(Input::Flush);
        let _ = drain(&mut m);
        m.take(Input::AsyncCopy {
            wave_keys: vec![key(4)],
            copied_keys: vec![key(4)],
        });
        assert_eq!(m.uncarried_copies(), 2);
        assert!(m.can_launch_batch());

        m.take(Input::BatchLaunched);
        assert!(!m.pending_carrier());
        assert_eq!(m.uncarried_copies(), 0);
        assert!(!m.can_launch_batch());

        // Attempting a second launch beyond queue_depth is refused.
        m.take(Input::BatchLaunched);
        assert_eq!(m.refusals(), 1);
        assert_eq!(m.batches_in_flight(), 1);

        m.take(Input::BatchEnded);
        assert_eq!(m.batches_in_flight(), 0);
    }

    #[test]
    fn online_reclaim_upgrades_maintenance_behind_store() {
        let mut m = StorePacing::new(StorePacingConfig {
            copy_budget: 100,
            max_wave: 2,
            queue_depth: 1,
        });
        m.take(Input::Offer {
            key: key(7),
            bytes: 100,
        });
        m.take(Input::Flush);
        let _ = drain(&mut m);
        m.take(Input::Reclaim {
            key: key(7),
            maintenance: true,
        });
        assert_eq!(m.behind_store(&key(7)), Some(true));
        m.take(Input::Reclaim {
            key: key(7),
            maintenance: false,
        });
        assert_eq!(m.behind_store(&key(7)), Some(false));
        m.take(Input::Ended { keys: vec![key(7)] });
        assert_eq!(
            drain(&mut m),
            vec![Output::Evict {
                keys: vec![key(7)],
                maintenance: false,
            }]
        );
    }
}
