//! The resource limits of host media work: bounded defaults and configurable per-supervisor
//! limits on what one media operation or `hlse-media` child process may hold.
//!
//! The extents of host media work come from requests and from the packages a deployment runs, so
//! the work is refused, with [`crate::Error::Invalid`], before it allocates beyond these bounds.
//! FFmpeg work runs in the `hlse-media` child ([`crate::subprocess`]), whose calls and process are
//! bounded by [`ChildLimits`].

use std::num::NonZeroUsize;
use std::path::{Path, PathBuf};
use std::time::Duration;
#[cfg(feature = "ffmpeg")]
use std::time::Instant;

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

/// Parses the calling process's cgroup v2 unified hierarchy path from `/proc/self/cgroup` content
/// (`0::<path>`) and walks from that cgroup up to `cgroup_root`, returning the tightest finite
/// `memory.max` ceiling along the ancestor chain.
fn cgroup_memory_limit_in(proc_cgroup: &str, cgroup_root: &Path) -> Option<u64> {
    let relative = proc_cgroup.lines().find_map(|line| {
        let mut parts = line.splitn(3, ':');
        let hierarchy = parts.next()?;
        let controllers = parts.next()?;
        let path = parts.next()?;
        (hierarchy == "0" && controllers.is_empty()).then_some(path.trim())
    })?;

    let trimmed = relative.trim_start_matches('/');
    let mut current = if trimmed.is_empty() {
        cgroup_root.to_path_buf()
    } else {
        let mut joined = cgroup_root.to_path_buf();
        for component in Path::new(trimmed).components() {
            if let std::path::Component::Normal(part) = component {
                joined.push(part);
            }
        }
        joined
    };

    let mut tightest: Option<u64> = None;
    loop {
        if let Ok(text) = std::fs::read_to_string(current.join("memory.max"))
            && let Some(bytes) = text.trim().parse::<u64>().ok().filter(|&b| b > 0)
        {
            tightest = Some(tightest.map_or(bytes, |prev| prev.min(bytes)));
        }
        if current == cgroup_root {
            break;
        }
        let Some(parent) = current.parent() else {
            break;
        };
        current = PathBuf::from(parent);
    }
    tightest
}

/// Returns the calling process's effective host memory budget in bytes, honoring the tightest
/// finite cgroup v2 `memory.max` ceiling along the process's own `/proc/self/cgroup` ancestor
/// chain when smaller than physical RAM (`sysconf(_SC_PHYS_PAGES)`).
pub fn host_memory_bytes() -> u64 {
    // SAFETY: `sysconf` with `_SC_PHYS_PAGES` / `_SC_PAGE_SIZE` is thread-safe and has no pointer
    // arguments; negative return values are rejected via `u64::try_from`.
    let physical = unsafe {
        let pages = u64::try_from(libc::sysconf(libc::_SC_PHYS_PAGES)).ok();
        let page_size = u64::try_from(libc::sysconf(libc::_SC_PAGE_SIZE)).ok();
        pages.zip(page_size).map(|(p, s)| p.saturating_mul(s))
    };
    let cgroup = std::fs::read_to_string("/proc/self/cgroup")
        .ok()
        .and_then(|text| cgroup_memory_limit_in(&text, Path::new("/sys/fs/cgroup")));
    match (physical, cgroup) {
        (Some(phys), Some(limit)) => phys.min(limit),
        (Some(phys), None) => phys,
        (None, Some(limit)) => limit,
        (None, None) => OUTPUT_BYTES as u64,
    }
}

/// Shared request-level wall-clock deadline propagated across all FFmpeg shim calls and pure-Rust
/// resampling loops belonging to one media operation.
#[cfg(feature = "ffmpeg")]
#[derive(Clone, Copy, Debug)]
pub(crate) struct CallDeadline(Instant);

#[cfg(feature = "ffmpeg")]
impl CallDeadline {
    /// Creates a deadline `budget` from now.
    pub(crate) fn after(budget: Duration) -> Self {
        Self(Instant::now() + budget)
    }

    /// Creates a deadline at an explicit `Instant`.
    #[cfg(test)]
    pub(crate) fn at(instant: Instant) -> Self {
        Self(instant)
    }

    /// Remaining milliseconds for a C shim call, failing immediately if the deadline has passed.
    pub(crate) fn remaining_ms(self, context: &str) -> Result<i64> {
        let remaining = self.0.saturating_duration_since(Instant::now());
        if remaining.is_zero() {
            return Err(Error::Codec(format!(
                "{context} exceeded its call deadline"
            )));
        }
        // Round up sub-millisecond remainders to 1 ms so a valid deadline is never passed as 0.
        let ms = remaining.as_nanos().div_ceil(1_000_000).max(1);
        Ok(i64::try_from(ms).unwrap_or(i64::MAX))
    }

    /// Fails with [`Error::Codec`] once the deadline has passed.
    pub(crate) fn check(self, context: &str) -> Result<()> {
        if Instant::now() >= self.0 {
            return Err(Error::Codec(format!(
                "{context} exceeded its call deadline"
            )));
        }
        Ok(())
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
    /// Maximum concurrent `hlse-media` children (both stateless and container sessions) kept in a
    /// supervisor pool.
    pub max_processes: NonZeroUsize,
    /// FFmpeg encoder/decoder thread concurrency per child (also sizes per-call `RLIMIT_CPU`).
    pub decoder_threads: NonZeroUsize,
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
        let decoder_threads = NonZeroUsize::new(cpus.isqrt()).unwrap_or(NonZeroUsize::MIN);
        let max_processes =
            NonZeroUsize::new(cpus / decoder_threads.get()).unwrap_or(NonZeroUsize::MIN);
        let address_space = (memory_bytes / max_processes.get() as u64).max(OUTPUT_BYTES as u64);
        Self {
            output_bytes: OUTPUT_BYTES,
            call_deadline: CALL_DEADLINE,
            call_grace: CALL_GRACE,
            address_space,
            max_processes,
            decoder_threads,
        }
    }

    /// Per-call CPU-time budget (`RLIMIT_CPU`) derived from `decoder_threads * call_deadline`.
    pub const fn cpu_limit(&self) -> Duration {
        let threads = self.decoder_threads.get() as u64;
        let secs = threads.saturating_mul(self.call_deadline.as_secs());
        Duration::from_secs(if secs == 0 { 1 } else { secs })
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
        assert_eq!(large.decoder_threads.get(), 12);
        assert_eq!(large.max_processes.get(), 12);
        assert!(large.max_processes.get() * large.decoder_threads.get() <= 144);
        assert!(large.address_space * large.max_processes.get() as u64 <= (512u64 << 30));
        assert_eq!(large.cpu_limit(), Duration::from_secs(12 * 60));

        // 1-core, tiny memory container: still grants at least 1 process, 1 thread, OUTPUT_BYTES.
        let tiny = ChildLimits::for_host_resources(1, 512u64 << 20);
        assert_eq!(tiny.decoder_threads.get(), 1);
        assert_eq!(tiny.max_processes.get(), 1);
        assert_eq!(tiny.address_space, OUTPUT_BYTES as u64);
        assert_eq!(tiny.cpu_limit(), CALL_DEADLINE);

        let host = ChildLimits::for_host();
        assert!(host.max_processes.get() * host.decoder_threads.get() <= host_parallelism());
    }

    #[test]
    fn cgroup_memory_limit_walks_own_cgroup_and_ancestors() {
        let root = tempfile::tempdir().unwrap();
        let slice = root.path().join("kubepods.slice/pod-abc.slice/container-1");
        std::fs::create_dir_all(&slice).unwrap();
        // Root is unlimited ("max"), intermediate slice caps at 8 GiB, leaf caps at 4 GiB.
        std::fs::write(root.path().join("memory.max"), "max\n").unwrap();
        std::fs::write(
            root.path().join("kubepods.slice/memory.max"),
            format!("{}\n", 8u64 << 30),
        )
        .unwrap();
        std::fs::write(slice.join("memory.max"), format!("{}\n", 4u64 << 30)).unwrap();

        let proc_cgroup = "0::/kubepods.slice/pod-abc.slice/container-1\n";
        assert_eq!(
            cgroup_memory_limit_in(proc_cgroup, root.path()),
            Some(4u64 << 30)
        );

        // If the leaf is "max" while an ancestor is bounded, the ancestor's limit applies.
        std::fs::write(slice.join("memory.max"), "max\n").unwrap();
        assert_eq!(
            cgroup_memory_limit_in(proc_cgroup, root.path()),
            Some(8u64 << 30)
        );

        // If every level is "max", no cgroup ceiling is reported.
        std::fs::write(root.path().join("kubepods.slice/memory.max"), "max\n").unwrap();
        assert_eq!(cgroup_memory_limit_in(proc_cgroup, root.path()), None);
    }
}
