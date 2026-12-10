//! The resource limits of host media work: bounded defaults and configurable per-supervisor
//! limits on what one media operation or `hlse-media` child process may hold.
//!
//! The extents of host media work come from requests and from the packages a deployment runs, so
//! the work is refused, with [`crate::Error::Invalid`], before it allocates beyond these bounds.
//! FFmpeg work runs in the `hlse-media` child ([`crate::subprocess`]), whose calls and process are
//! bounded by [`ChildLimits`].

use std::num::NonZeroUsize;
use std::time::Duration;

use crate::{Error, Result};

/// The default maximum bytes one media operation holds in one buffer: a resampled raster, the
/// intermediate pass and the filter bank it is computed with, a decoded clip or track (`4 GiB`).
pub const OUTPUT_BYTES: usize = 4 << 30;

/// Unified chunk size (64 KiB) used when streaming samples or file bytes into a sealed `memfd`.
pub(crate) const STREAM_CHUNK_BYTES: usize = 64 << 10;

/// Returns the calling process's available CPU parallelism (honoring CPU affinity and cgroup
/// quotas), falling back to `1` if the OS query fails.
pub fn host_parallelism() -> usize {
    std::thread::available_parallelism().map_or(1, NonZeroUsize::get)
}

/// Returns the calling process's effective host memory budget in bytes, honoring a finite cgroup
/// v2 `memory.max` ceiling when smaller than physical RAM (`sysconf(_SC_PHYS_PAGES)`).
pub fn host_memory_bytes() -> u64 {
    // SAFETY: `sysconf` with `_SC_PHYS_PAGES` / `_SC_PAGE_SIZE` is thread-safe and has no pointer
    // arguments; negative return values are rejected via `u64::try_from`.
    let physical = unsafe {
        let pages = u64::try_from(libc::sysconf(libc::_SC_PHYS_PAGES)).ok();
        let page_size = u64::try_from(libc::sysconf(libc::_SC_PAGE_SIZE)).ok();
        pages.zip(page_size).map(|(p, s)| p.saturating_mul(s))
    };
    let cgroup = std::fs::read_to_string("/sys/fs/cgroup/memory.max")
        .ok()
        .and_then(|text| text.trim().parse::<u64>().ok())
        .filter(|&bytes| bytes > 0);
    match (physical, cgroup) {
        (Some(phys), Some(limit)) => phys.min(limit),
        (Some(phys), None) => phys,
        (None, Some(limit)) => limit,
        (None, None) => OUTPUT_BYTES as u64,
    }
}

/// The number of `T` elements of the buffer `what` whose extents are `factors`, bounded by
/// `max_bytes`.
///
/// # Errors
///
/// [`Error::Invalid`] when the product overflows or the buffer exceeds `max_bytes`.
pub(crate) fn elements_within<T>(what: &str, factors: &[usize], max_bytes: usize) -> Result<usize> {
    factors
        .iter()
        .try_fold(1usize, |product, &factor| product.checked_mul(factor))
        .filter(|&count| {
            count
                .checked_mul(size_of::<T>())
                .is_some_and(|bytes| bytes <= max_bytes)
        })
        .ok_or_else(|| {
            Error::Invalid(format!(
                "{what} of extents {factors:?} exceeds the {max_bytes} bytes one media \
                 operation may hold"
            ))
        })
}

/// The number of `T` elements of the buffer `what` whose extents are `factors`.
///
/// # Errors
///
/// [`Error::Invalid`] when the product overflows or the buffer exceeds [`OUTPUT_BYTES`].
pub(crate) fn elements<T>(what: &str, factors: &[usize]) -> Result<usize> {
    elements_within::<T>(what, factors, OUTPUT_BYTES)
}

/// The default longest wall-clock time one call to the `hlse-media` child runs: the child stops
/// reading and decoding media at this deadline and fails the call, and the parent ends (kills and
/// reaps) a child that has not answered [`CALL_GRACE`] after it.
pub const CALL_DEADLINE: Duration = Duration::from_secs(60);

/// How long past a call's deadline the parent waits for the child's own answer before it ends the
/// child.
pub const CALL_GRACE: Duration = Duration::from_secs(1);

/// Runtime-configurable resource bounds for a `hlse-media` child process or supervisor pool.
///
/// [`ChildLimits::for_host`] (and [`Default`]) partitions [`host_parallelism()`] cleanly into a
/// balanced `max_processes * decoder_threads <= host_parallelism()` budget (`isqrt` split) and
/// divides [`host_memory_bytes()`] across `max_processes` so the pool never oversubscribes host
/// CPUs or amplifies virtual address space across many-core machines.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ChildLimits {
    /// Largest single output or transferred media buffer in bytes.
    pub output_bytes: usize,
    /// Maximum wall-clock duration for a single media RPC call.
    pub call_deadline: Duration,
    /// Grace window past `call_deadline` before the parent kills and reaps the child.
    pub call_grace: Duration,
    /// Virtual address space ceiling (`RLIMIT_AS`) applied to each `hlse-media` child.
    pub address_space: u64,
    /// Maximum concurrent stateless `hlse-media` children kept in a supervisor pool (at least 1).
    pub max_processes: usize,
    /// FFmpeg encoder/decoder thread concurrency per child (also sizes per-call `RLIMIT_CPU`).
    pub decoder_threads: usize,
}

impl Default for ChildLimits {
    fn default() -> Self {
        Self::for_host()
    }
}

impl ChildLimits {
    /// Derives balanced default child resource bounds from available host CPUs and memory.
    pub fn for_host() -> Self {
        Self::for_host_resources(host_parallelism(), host_memory_bytes())
    }

    /// Derives balanced child resource bounds from explicit `(cpus, memory_bytes)`:
    /// - `decoder_threads = isqrt(cpus).max(1)`
    /// - `max_processes = (cpus / decoder_threads).max(1)` (so `max_processes * decoder_threads <= cpus`)
    /// - `address_space = (memory_bytes / max_processes).max(OUTPUT_BYTES)`
    pub fn for_host_resources(cpus: usize, memory_bytes: u64) -> Self {
        let cpus = cpus.max(1);
        let decoder_threads = cpus.isqrt().max(1);
        let max_processes = (cpus / decoder_threads).max(1);
        let address_space = (memory_bytes / max_processes as u64).max(OUTPUT_BYTES as u64);
        Self {
            output_bytes: OUTPUT_BYTES,
            call_deadline: CALL_DEADLINE,
            call_grace: CALL_GRACE,
            address_space,
            max_processes,
            decoder_threads,
        }
    }

    /// Effective per-child FFmpeg thread count (always at least 1).
    pub const fn effective_threads(&self) -> usize {
        if self.decoder_threads == 0 {
            1
        } else {
            self.decoder_threads
        }
    }

    /// Per-call CPU-time budget (`RLIMIT_CPU`) derived from `effective_threads() * call_deadline`.
    pub const fn cpu_limit(&self) -> Duration {
        let threads = self.effective_threads() as u64;
        let secs = threads.saturating_mul(self.call_deadline.as_secs());
        Duration::from_secs(if secs == 0 { 1 } else { secs })
    }

    /// Effective stateless child pool capacity (always at least 1).
    pub const fn pool_capacity(&self) -> usize {
        if self.max_processes == 0 {
            1
        } else {
            self.max_processes
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn for_host_resources_partitions_cpus_and_memory_without_amplification() {
        // 144-core, 512 GiB host: balanced 12 processes x 12 threads <= 144 CPUs, total RLIMIT_AS
        // across pool stays within 1x host RAM instead of multiplying linearly by core count.
        let large = ChildLimits::for_host_resources(144, 512u64 << 30);
        assert_eq!(large.decoder_threads, 12);
        assert_eq!(large.max_processes, 12);
        assert!(large.max_processes * large.decoder_threads <= 144);
        assert!(large.address_space * large.max_processes as u64 <= (512u64 << 30));
        assert_eq!(large.cpu_limit(), Duration::from_secs(12 * 60));

        // 1-core, tiny memory container: still grants at least 1 process, 1 thread, OUTPUT_BYTES.
        let tiny = ChildLimits::for_host_resources(1, 512u64 << 20);
        assert_eq!(tiny.decoder_threads, 1);
        assert_eq!(tiny.max_processes, 1);
        assert_eq!(tiny.address_space, OUTPUT_BYTES as u64);
        assert_eq!(tiny.cpu_limit(), CALL_DEADLINE);

        let host = ChildLimits::for_host();
        assert!(host.max_processes * host.decoder_threads <= host_parallelism());
    }
}
