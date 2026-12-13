//! Unified strongly-typed in-process multi-rank rendezvous for single-host NVSwitch multicast
//! (`multicast.rs`) and multi-host MNNVL fabric local phases (`fabric.rs`).
//!
//! Guarantees:
//! - Zero `Box<dyn Any>` / `Arc<dyn Any>` downcasts: each table carries concrete `(K, T, G)` types.
//! - Panic safety: an RAII [`AbortOnDrop`] guard aborts the slot and wakes all waiting peers
//!   immediately if the leader's `build` / `make_group` closure or a rank's `build_rank` closure
//!   panics, preventing 30-second peer hangs.
//! - No phantom-reentry race: a live slot is removed only once every arrived participant has
//!   departed (`departed == arrived`), and an early timeout/abort while `arrived < size` records
//!   the key in a bounded tombstone ring so a late-arriving peer observes the abort immediately
//!   instead of creating a brand-new orphan slot.

use std::collections::{HashMap, VecDeque};
use std::hash::Hash;
use std::sync::{Arc, Condvar, Mutex, MutexGuard, WaitTimeoutResult};
use std::time::{Duration, Instant};

use crate::lock;

/// Default upper bound a rank waits per phase before aborting the rendezvous.
pub(super) const DEFAULT_RENDEZVOUS_TIMEOUT: Duration = Duration::from_secs(30);

/// Maximum recently aborted keys kept to reject late-arriving peers after an early timeout.
const MAX_ABORTED_KEYS: usize = 256;

/// One local participant's rank and group size in a rendezvous slot.
#[derive(Clone, Copy, Debug)]
pub(super) struct Participant {
    pub(super) rank: usize,
    pub(super) size: usize,
}

struct SlotState<T, G> {
    items: Vec<Option<T>>,
    arrived: usize,
    departed: usize,
    aborted: bool,
    group_done: bool,
    group: Option<Arc<G>>,
    finished: usize,
    all_ready: bool,
}

struct Slot<T, G> {
    size: usize,
    state: Mutex<SlotState<T, G>>,
    ready: Condvar,
}

impl<T, G> Slot<T, G> {
    fn new(size: usize) -> Self {
        Self {
            size,
            state: Mutex::new(SlotState {
                items: (0..size).map(|_| None).collect(),
                arrived: 0,
                departed: 0,
                aborted: false,
                group_done: false,
                group: None,
                finished: 0,
                all_ready: true,
            }),
            ready: Condvar::new(),
        }
    }

    /// Waits under `state` until `condition` holds or `state.aborted` is set, aborting the slot
    /// and waking all peers if `deadline` expires first.
    fn wait_until<'a>(
        &'a self,
        mut state: MutexGuard<'a, SlotState<T, G>>,
        deadline: Instant,
        mut condition: impl FnMut(&SlotState<T, G>) -> bool,
    ) -> MutexGuard<'a, SlotState<T, G>> {
        while !condition(&state) && !state.aborted {
            let remaining = deadline
                .checked_duration_since(Instant::now())
                .filter(|duration| !duration.is_zero());
            let Some(remaining) = remaining else {
                state.aborted = true;
                state.all_ready = false;
                self.ready.notify_all();
                break;
            };
            let wait_result;
            (state, wait_result) = wait_condvar_timeout(&self.ready, state, remaining);
            if wait_result.timed_out() && !condition(&state) {
                state.aborted = true;
                state.all_ready = false;
                self.ready.notify_all();
                break;
            }
        }
        state
    }
}

/// RAII guard that aborts the rendezvous slot and wakes all waiting peers if a user callback
/// unwinds before disarmed, and ensures the calling rank departs the table cleanly.
struct ParticipantGuard<'a, K, T, G>
where
    K: Eq + Hash + Clone,
{
    table: &'a LocalRendezvous<K, T, G>,
    key: K,
    slot: Arc<Slot<T, G>>,
    timeout: Duration,
    /// When `true`, dropping while armed sets `slot.state.aborted = true` and wakes all peers
    /// (covering panics inside leader `build` / `make_group` or per-rank `build_rank`).
    abort_on_drop: bool,
}

impl<K, T, G> Drop for ParticipantGuard<'_, K, T, G>
where
    K: Eq + Hash + Clone,
{
    fn drop(&mut self) {
        let should_remove_and_tombstone = {
            let mut state = lock(&self.slot.state);
            if self.abort_on_drop {
                state.aborted = true;
                state.all_ready = false;
                self.slot.ready.notify_all();
            }
            state.departed += 1;
            let all_arrived_departed = state.departed == state.arrived;
            let incomplete_abort = state.aborted && state.arrived < self.slot.size;
            (all_arrived_departed, incomplete_abort)
        };
        if should_remove_and_tombstone.0 {
            self.table.finish_slot(
                &self.key,
                &self.slot,
                should_remove_and_tombstone.1,
                self.timeout,
            );
        }
    }
}

struct TableInner<K, T, G> {
    slots: HashMap<K, Arc<Slot<T, G>>>,
    /// Recently aborted keys where fewer than `size` ranks arrived before timeout/panic,
    /// preventing late peers from inserting an orphan slot and hanging for a full timeout.
    aborted: VecDeque<(K, Instant)>,
}

/// Strongly-typed in-process rendezvous table keyed by `K` (typically a communicator `UniqueId`).
pub(super) struct LocalRendezvous<K, T, G> {
    inner: Mutex<TableInner<K, T, G>>,
}

impl<K, T, G> LocalRendezvous<K, T, G>
where
    K: Eq + Hash + Clone,
{
    pub(super) fn new() -> Self {
        Self {
            inner: Mutex::new(TableInner {
                slots: HashMap::new(),
                aborted: VecDeque::new(),
            }),
        }
    }

    fn join_slot(&self, key: &K, size: usize) -> Option<Arc<Slot<T, G>>> {
        let now = Instant::now();
        let mut inner = lock(&self.inner);
        while inner
            .aborted
            .front()
            .is_some_and(|(_, expires)| *expires <= now)
        {
            inner.aborted.pop_front();
        }
        if inner
            .aborted
            .iter()
            .any(|(aborted_key, _)| aborted_key == key)
        {
            return None;
        }
        if let Some(existing) = inner.slots.get(key) {
            if existing.size != size {
                // Group size disagreement: abort the existing slot immediately and wake waiting
                // peers rather than letting them hang until timeout.
                let existing = Arc::clone(existing);
                drop(inner);
                {
                    let mut state = lock(&existing.state);
                    state.aborted = true;
                    state.all_ready = false;
                    existing.ready.notify_all();
                }
                return None;
            }
            return Some(Arc::clone(existing));
        }
        let slot = Arc::new(Slot::new(size));
        inner.slots.insert(key.clone(), Arc::clone(&slot));
        Some(slot)
    }

    fn finish_slot(&self, key: &K, slot: &Arc<Slot<T, G>>, record_tombstone: bool, ttl: Duration) {
        let mut inner = lock(&self.inner);
        if inner
            .slots
            .get(key)
            .is_some_and(|existing| Arc::ptr_eq(existing, slot))
        {
            inner.slots.remove(key);
        }
        if record_tombstone {
            let now = Instant::now();
            while inner
                .aborted
                .front()
                .is_some_and(|(_, expires)| *expires <= now)
                || inner.aborted.len() >= MAX_ABORTED_KEYS
            {
                inner.aborted.pop_front();
            }
            // Keep tombstones for at least one full peer wait window so a late peer fails fast.
            let keep = ttl.max(Duration::from_millis(500));
            inner.aborted.push_back((key.clone(), now + keep));
        }
    }

    /// One-phase local gather: collects one `T` per rank `0..size`, runs `build(items)` on the
    /// last arriving rank (outside the slot lock, protected by `AbortOnDrop`), and broadcasts the
    /// resulting `Option<Arc<G>>` to every rank.
    pub(super) fn gather(
        &self,
        key: K,
        size: usize,
        rank: usize,
        item: T,
        timeout: Duration,
        build: impl FnOnce(Vec<T>) -> Option<Arc<G>>,
    ) -> Option<Arc<G>> {
        if size == 0 || rank >= size {
            return None;
        }
        if size == 1 {
            return build(vec![item]);
        }

        let slot = self.join_slot(&key, size)?;
        let mut guard = ParticipantGuard {
            table: self,
            key,
            slot: Arc::clone(&slot),
            timeout,
            abort_on_drop: false,
        };

        let collected = {
            let mut state = lock(&slot.state);
            if state.aborted {
                return None;
            }
            state.items[rank] = Some(item);
            state.arrived += 1;
            if state.arrived == size {
                let mut out = Vec::with_capacity(size);
                for slot_item in &mut state.items {
                    out.push(slot_item.take()?);
                }
                Some(out)
            } else {
                None
            }
        };

        if let Some(items) = collected {
            guard.abort_on_drop = true;
            let built = build(items);
            guard.abort_on_drop = false;

            let mut state = lock(&slot.state);
            if state.aborted {
                return None;
            }
            state.group = built.clone();
            state.group_done = true;
            slot.ready.notify_all();
            return built;
        }

        let deadline = Instant::now() + timeout;
        let state = slot.wait_until(lock(&slot.state), deadline, |s| s.group_done);
        if state.aborted {
            return None;
        }
        state.group.clone()
    }

    /// Two-phase all-or-nothing consensus:
    /// 1. Gathers one `T` per rank `0..participant.size`; rank 0 runs `make_group(items)` outside
    ///    the slot lock (protected by `ParticipantGuard`) and broadcasts `Option<Arc<G>>`.
    /// 2. Every rank runs `build_rank(group)` in parallel (protected by `ParticipantGuard`), then
    ///    all ranks synchronize so either every rank receives `Some(R)` or every rank receives
    ///    `None`.
    pub(super) fn consensus<R>(
        &self,
        key: K,
        participant: Participant,
        item: T,
        timeout: Duration,
        make_group: impl FnOnce(Vec<T>) -> Option<Arc<G>>,
        build_rank: impl FnOnce(Arc<G>) -> Option<R>,
    ) -> Option<R> {
        let Participant { rank, size } = participant;
        if size == 0 || rank >= size {
            return None;
        }
        if size == 1 {
            return make_group(vec![item]).and_then(build_rank);
        }

        let slot = self.join_slot(&key, size)?;
        let mut guard = ParticipantGuard {
            table: self,
            key,
            slot: Arc::clone(&slot),
            timeout,
            abort_on_drop: false,
        };

        // Phase 1a: publish this rank's item and wait for all `size` ranks.
        let phase1_items = {
            let deadline = Instant::now() + timeout;
            let mut state = lock(&slot.state);
            if state.aborted {
                return None;
            }
            state.items[rank] = Some(item);
            state.arrived += 1;
            if state.arrived == size {
                slot.ready.notify_all();
            } else {
                state = slot.wait_until(state, deadline, |s| s.arrived >= size);
            }
            if state.aborted {
                return None;
            }
            if rank == 0 {
                let mut out = Vec::with_capacity(size);
                for slot_item in &mut state.items {
                    out.push(slot_item.take()?);
                }
                Some(out)
            } else {
                None
            }
        };

        // Phase 1b: rank 0 builds the shared group outside `slot.state` with `AbortOnDrop` so a
        // panic immediately wakes peers instead of leaving them hung until `timeout`.
        let group: Option<Arc<G>> = if rank == 0 {
            guard.abort_on_drop = true;
            let created = phase1_items.and_then(make_group);
            guard.abort_on_drop = false;

            let mut state = lock(&slot.state);
            if state.aborted {
                return None;
            }
            state.group = created.clone();
            state.group_done = true;
            slot.ready.notify_all();
            created
        } else {
            let deadline = Instant::now() + timeout;
            let state = slot.wait_until(lock(&slot.state), deadline, |s| s.group_done);
            if state.aborted {
                return None;
            }
            state.group.clone()
        };

        // Phase 2: every rank runs `build_rank` in parallel (also panic-guarded) and agrees
        // all-or-nothing.
        guard.abort_on_drop = true;
        let built = group.and_then(build_rank);
        guard.abort_on_drop = false;

        let all_ready = {
            let deadline = Instant::now() + timeout;
            let mut state = lock(&slot.state);
            if built.is_none() {
                state.all_ready = false;
            }
            state.finished += 1;
            if state.finished == size {
                slot.ready.notify_all();
                state.all_ready && !state.aborted
            } else {
                state = slot.wait_until(state, deadline, |s| s.finished >= size);
                state.all_ready && !state.aborted && state.finished == size
            }
        };

        if all_ready { built } else { None }
    }
}

fn wait_condvar_timeout<'a, T>(
    condvar: &Condvar,
    guard: MutexGuard<'a, T>,
    timeout: Duration,
) -> (MutexGuard<'a, T>, WaitTimeoutResult) {
    #[expect(
        clippy::expect_used,
        reason = "a poisoned lock is a holder's panic, which ends the process"
    )]
    condvar
        .wait_timeout(guard, timeout)
        .expect("a thread panicked while it held a multicast rendezvous lock")
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::DeviceId;

    #[test]
    fn consensus_times_out_when_peer_absent_and_rejects_late_peer_immediately() {
        let table: LocalRendezvous<[u8; 128], DeviceId, ()> = LocalRendezvous::new();
        let key = [0x11; 128];

        let start = Instant::now();
        let first: Option<usize> = table.consensus(
            key,
            Participant { rank: 0, size: 2 },
            DeviceId(0),
            Duration::from_millis(40),
            |_| Some(Arc::new(())),
            |_| Some(1),
        );
        assert!(first.is_none());
        assert!(start.elapsed() < Duration::from_secs(2));

        // Late-arriving peer must observe the tombstone immediately instead of creating an orphan
        // slot and waiting a full timeout.
        let late_start = Instant::now();
        let late: Option<usize> = table.consensus(
            key,
            Participant { rank: 1, size: 2 },
            DeviceId(1),
            Duration::from_secs(10),
            |_| Some(Arc::new(())),
            |_| Some(1),
        );
        assert!(late.is_none());
        assert!(
            late_start.elapsed() < Duration::from_millis(200),
            "late peer should observe aborted tombstone immediately"
        );
    }

    #[test]
    fn mismatched_group_size_aborts_immediately() {
        let table: LocalRendezvous<[u8; 128], usize, usize> = LocalRendezvous::new();
        let key = [0x77; 128];
        let started = Instant::now();
        std::thread::scope(|scope| {
            let t0 = scope.spawn(|| {
                table.gather(key, 2, 0, 10, Duration::from_secs(10), |_| {
                    Some(Arc::new(1usize))
                })
            });
            let t1 = scope.spawn(|| {
                table.gather(key, 3, 1, 20, Duration::from_secs(10), |_| {
                    Some(Arc::new(1usize))
                })
            });
            assert!(t0.join().unwrap().is_none());
            assert!(t1.join().unwrap().is_none());
        });
        assert!(
            started.elapsed() < Duration::from_secs(2),
            "mismatched group size hung instead of aborting immediately"
        );
    }

    #[test]
    fn leader_panic_aborts_and_wakes_peers_immediately() {
        // Gather leader panic wakes sibling promptly instead of waiting 10 seconds.
        let gather_table: LocalRendezvous<[u8; 128], usize, usize> = LocalRendezvous::new();
        let key = [0x55; 128];
        let started = Instant::now();
        std::thread::scope(|scope| {
            let t0 = scope.spawn(|| {
                std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                    gather_table.gather(key, 2, 0, 10, Duration::from_secs(10), |_| {
                        panic!("simulated leader panic in gather")
                    })
                }))
            });
            let t1 = scope.spawn(|| {
                std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                    gather_table.gather(key, 2, 1, 20, Duration::from_secs(10), |_| {
                        panic!("simulated leader panic in gather")
                    })
                }))
            });
            let r0 = t0.join().unwrap();
            let r1 = t1.join().unwrap();
            assert!(
                (r0.is_err() && r1.as_ref().is_ok_and(Option::is_none))
                    || (r1.is_err() && r0.as_ref().is_ok_and(Option::is_none)),
                "one rank must panic and the waiting peer must wake with None"
            );
        });
        assert!(
            started.elapsed() < Duration::from_secs(2),
            "sibling hung instead of waking immediately on leader panic"
        );

        // Consensus rank-0 `make_group` panic wakes rank 1 promptly.
        let consensus_table: LocalRendezvous<[u8; 128], DeviceId, ()> = LocalRendezvous::new();
        let ckey = [0x66; 128];
        let cstart = Instant::now();
        std::thread::scope(|scope| {
            let t0 = scope.spawn(|| {
                std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                    consensus_table.consensus(
                        ckey,
                        Participant { rank: 0, size: 2 },
                        DeviceId(0),
                        Duration::from_secs(10),
                        |_| panic!("simulated make_group panic"),
                        |_| Some(1usize),
                    )
                }))
            });
            let t1 = scope.spawn(|| {
                consensus_table.consensus(
                    ckey,
                    Participant { rank: 1, size: 2 },
                    DeviceId(1),
                    Duration::from_secs(10),
                    |_| Some(Arc::new(())),
                    |_| Some(1usize),
                )
            });
            assert!(t0.join().unwrap().is_err());
            assert!(t1.join().unwrap().is_none());
        });
        assert!(
            cstart.elapsed() < Duration::from_secs(2),
            "rank 1 hung instead of waking on rank 0 make_group panic"
        );
    }

    #[test]
    fn consensus_all_or_nothing_and_timeout_on_build_hang() {
        let table: LocalRendezvous<[u8; 128], DeviceId, Vec<DeviceId>> = LocalRendezvous::new();

        // Success path: both ranks receive `Some`.
        let ok_key = [0x22; 128];
        let results: Vec<Option<usize>> = std::thread::scope(|scope| {
            let t0 = scope.spawn(|| {
                table.consensus(
                    ok_key,
                    Participant { rank: 0, size: 2 },
                    DeviceId(0),
                    Duration::from_secs(2),
                    |devs| Some(Arc::new(devs)),
                    |group| Some(group.len()),
                )
            });
            let t1 = scope.spawn(|| {
                table.consensus(
                    ok_key,
                    Participant { rank: 1, size: 2 },
                    DeviceId(1),
                    Duration::from_secs(2),
                    |devs| Some(Arc::new(devs)),
                    |group| Some(group.len()),
                )
            });
            vec![t0.join().unwrap(), t1.join().unwrap()]
        });
        assert_eq!(results, vec![Some(2), Some(2)]);

        // Partial failure: if rank 1 fails `build_rank`, rank 0 also receives `None`.
        let fail_key = [0x33; 128];
        let results: Vec<Option<usize>> = std::thread::scope(|scope| {
            let t0 = scope.spawn(|| {
                table.consensus(
                    fail_key,
                    Participant { rank: 0, size: 2 },
                    DeviceId(0),
                    Duration::from_secs(2),
                    |devs| Some(Arc::new(devs)),
                    |_| Some(7),
                )
            });
            let t1 = scope.spawn(|| {
                table.consensus(
                    fail_key,
                    Participant { rank: 1, size: 2 },
                    DeviceId(1),
                    Duration::from_secs(2),
                    |devs| Some(Arc::new(devs)),
                    |_| None,
                )
            });
            vec![t0.join().unwrap(), t1.join().unwrap()]
        });
        assert_eq!(results, vec![None, None]);

        // Hang in rank 0's `make_group`: rank 1 times out and aborts, so rank 0 also discards its
        // group and returns `None` instead of split-braining.
        let hang_key = [0x44; 128];
        let (release_tx, release_rx) = std::sync::mpsc::channel::<()>();
        let table_ref = &table;
        let results: Vec<Option<usize>> = std::thread::scope(|scope| {
            let t0 = scope.spawn(move || {
                table_ref.consensus(
                    hang_key,
                    Participant { rank: 0, size: 2 },
                    DeviceId(0),
                    Duration::from_millis(40),
                    |devs| {
                        let _ = release_rx.recv_timeout(Duration::from_secs(2));
                        Some(Arc::new(devs))
                    },
                    |_| Some(9),
                )
            });
            let t1 = scope.spawn(move || {
                let res = table_ref.consensus(
                    hang_key,
                    Participant { rank: 1, size: 2 },
                    DeviceId(1),
                    Duration::from_millis(40),
                    |devs| Some(Arc::new(devs)),
                    |_| Some(9),
                );
                let _ = release_tx.send(());
                res
            });
            vec![t0.join().unwrap(), t1.join().unwrap()]
        });
        assert_eq!(results, vec![None, None]);
    }
}
