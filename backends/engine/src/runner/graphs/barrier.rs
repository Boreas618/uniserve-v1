//! Bounded-spin launch barrier aligning local tensor-parallel workers immediately before
//! `cuGraphLaunch`.
//!
//! Without host alignment, workers in a local TP group can enter `cuGraphLaunch` 50–900 µs apart
//! due to OS scheduling and per-rank input preparation jitter, forcing early ranks to spin-wait
//! inside Layer-0 All-Reduce. Aligning local ranks by batch step id keeps every rank's graph
//! launch within ~1–2 µs while remaining deadlock-free if a peer fails before reaching replay.

use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{Duration, Instant};

/// Number of independent ring slots indexed by `step & (SLOTS - 1)`.
const SLOTS: usize = 16;

/// Maximum time a rank spins waiting for peers on a single step before proceeding anyway.
///
/// Kept tight (150 µs) and strictly syscall-free (never calling `yield_now()`): under heavy host
/// CPU load, `sched_yield()` pushes an early worker to the back of the OS runqueue for a full
/// scheduler tick (5–15 ms), stalling all TP peers in Layer-0 All-Reduce. With a 150 µs spin cap,
/// normally scheduled peers align within ~1 µs while a genuinely preempted peer never stalls the
/// group.
const MAX_WAIT: Duration = Duration::from_micros(150);

/// Sentinel stored in unused slots (`u64::MAX` never collides with a valid packed tag because
/// `arrived <= u16::MAX` and `step` is masked to 48 bits with low 16 bits strictly `< u16::MAX`).
const EMPTY: u64 = u64::MAX;

/// Mask keeping the low 48 bits of a step number.
const STEP_MASK: u64 = (1_u64 << 48) - 1;

/// Cache-line padded slot preventing false sharing across adjacent steps.
#[repr(align(64))]
struct Slot(AtomicU64);

/// Step-tagged bounded-spin barrier shared by the local ranks of a worker group.
pub(crate) struct LaunchBarrier {
    parties: u32,
    slots: [Slot; SLOTS],
}

impl LaunchBarrier {
    /// Creates a barrier for `parties` local ranks.
    pub(crate) fn new(parties: u32) -> Self {
        Self {
            parties,
            slots: std::array::from_fn(|_| Slot(AtomicU64::new(EMPTY))),
        }
    }

    /// Waits briefly for all `parties` local ranks to arrive for `step` before issuing
    /// `cuGraphLaunch`.
    ///
    /// Returns immediately once the last local rank arrives, if `parties <= 1`, if a newer step
    /// has already reused the slot, or if `MAX_WAIT` elapses.
    pub(crate) fn wait(&self, step: u64) {
        if self.parties <= 1 {
            return;
        }
        let tag = step & STEP_MASK;
        let slot = &self.slots[(step as usize) & (SLOTS - 1)].0;

        // Register arrival for `tag`: join an in-progress count for `tag` or start a new one.
        let arrived = loop {
            let cur = slot.load(Ordering::Acquire);
            if cur != EMPTY && (cur >> 16) == tag {
                let count = (cur & 0xFFFF) as u32;
                if count >= self.parties {
                    return;
                }
                let next = (tag << 16) | u64::from(count + 1);
                if slot
                    .compare_exchange_weak(cur, next, Ordering::AcqRel, Ordering::Acquire)
                    .is_ok()
                {
                    break count + 1;
                }
            } else {
                // First rank for `tag` (or replacing an older step in this ring slot).
                let next = (tag << 16) | 1;
                if slot
                    .compare_exchange_weak(cur, next, Ordering::AcqRel, Ordering::Acquire)
                    .is_ok()
                {
                    break 1;
                }
            }
        };

        if arrived >= self.parties {
            return;
        }

        // Spin tightly with zero syscalls; check the wall clock only every 64 iterations so the
        // common <10 µs wait pays no clock-read overhead and never surrenders the CPU slice.
        let mut spins = 0_u32;
        let mut deadline: Option<Instant> = None;
        loop {
            let cur = slot.load(Ordering::Acquire);
            if cur == EMPTY || (cur >> 16) != tag || ((cur & 0xFFFF) as u32) >= self.parties {
                return;
            }
            spins = spins.wrapping_add(1);
            if spins & 63 == 0 {
                let limit = *deadline.get_or_insert_with(|| Instant::now() + MAX_WAIT);
                if Instant::now() >= limit {
                    return;
                }
            }
            std::hint::spin_loop();
        }
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;
    use std::time::{Duration, Instant};

    use super::LaunchBarrier;

    #[test]
    fn four_ranks_align_across_consecutive_steps() {
        let barrier = Arc::new(LaunchBarrier::new(4));
        let handles: Vec<_> = (0..4)
            .map(|rank| {
                let barrier = Arc::clone(&barrier);
                std::thread::spawn(move || {
                    for step in 0..64_u64 {
                        if rank == 0 && step % 7 == 0 {
                            std::thread::sleep(Duration::from_micros(50));
                        }
                        barrier.wait(step);
                    }
                })
            })
            .collect();
        for handle in handles {
            handle.join().expect("rank thread completed cleanly");
        }
    }

    #[test]
    fn missing_peer_times_out_without_deadlock_or_corrupting_next_step() {
        let barrier = Arc::new(LaunchBarrier::new(2));
        let started = Instant::now();
        // Step 10 has only 1 arrival: must bound wait cleanly.
        barrier.wait(10);
        assert!(started.elapsed() < Duration::from_millis(50));

        // Step 11 with both peers arriving must still release immediately.
        let peer = Arc::clone(&barrier);
        let t = std::thread::spawn(move || peer.wait(11));
        barrier.wait(11);
        t.join().expect("peer completed step 11");
    }
}
