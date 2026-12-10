//! The resource limits of host media work: bounded defaults and configurable per-supervisor
//! limits on what one media operation or `hlse-media` child process may hold.
//!
//! The extents of host media work come from requests and from the packages a deployment runs, so
//! the work is refused, with [`crate::Error::Invalid`], before it allocates beyond these bounds.
//! FFmpeg work runs in the `hlse-media` child ([`crate::subprocess`]), whose calls and process are
//! bounded by [`ChildLimits`].

use std::time::Duration;

use crate::{Error, Result};

/// The default maximum bytes one media operation holds in one buffer: a resampled raster, the
/// intermediate pass and the filter bank it is computed with, a decoded clip or track. A reference
/// video's clip at the largest resolution and duration a deployment serves stays well inside it.
pub const OUTPUT_BYTES: usize = 4 << 30;

/// Maximum automatic decoder threads FFmpeg may spin per decoding call; used to derive
/// [`CALL_CPU`] from [`CALL_DEADLINE`] rather than repeating an unexplained multiplier.
pub const DECODER_THREADS: usize = 16;

/// Unified chunk size (64 KiB) used when streaming samples or file bytes into a sealed `memfd`.
pub(crate) const STREAM_CHUNK_BYTES: usize = 64 << 10;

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

/// The default address space of the `hlse-media` child (`RLIMIT_AS`): its decoders' frame pools
/// and threads, the media it maps and the largest output it holds ([`OUTPUT_BYTES`]) fit inside it
/// several times over.
pub const CHILD_ADDRESS_SPACE: u64 = 32 << 30;

/// The default maximum `hlse-media` children one supervisor keeps for stateless calls
/// ([`crate::subprocess::SupervisedClient`]), beside any dedicated stateful container child.
pub const CHILD_PROCESSES: usize = 4;

/// The default CPU time one call to the `hlse-media` child may use (`RLIMIT_CPU`, rearmed before
/// every call): [`DECODER_THREADS`] decoder threads busy for the whole [`CALL_DEADLINE`].
pub const CALL_CPU: Duration =
    Duration::from_secs((DECODER_THREADS as u64).saturating_mul(CALL_DEADLINE.as_secs()));

/// Runtime-configurable resource bounds for a `hlse-media` child process or supervisor pool.
///
/// [`Default`] yields the module's standard safe bounds (`OUTPUT_BYTES`, `CALL_DEADLINE`,
/// `CALL_GRACE`, `CHILD_ADDRESS_SPACE`, `CHILD_PROCESSES`, `DECODER_THREADS`).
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
    /// Decoder thread concurrency used to derive per-call `RLIMIT_CPU` from `call_deadline`.
    pub decoder_threads: usize,
}

impl Default for ChildLimits {
    fn default() -> Self {
        Self {
            output_bytes: OUTPUT_BYTES,
            call_deadline: CALL_DEADLINE,
            call_grace: CALL_GRACE,
            address_space: CHILD_ADDRESS_SPACE,
            max_processes: CHILD_PROCESSES,
            decoder_threads: DECODER_THREADS,
        }
    }
}

impl ChildLimits {
    /// Per-call CPU-time budget (`RLIMIT_CPU`) derived from `decoder_threads * call_deadline`.
    pub const fn cpu_limit(&self) -> Duration {
        let threads = if self.decoder_threads == 0 {
            1
        } else {
            self.decoder_threads as u64
        };
        Duration::from_secs(threads.saturating_mul(self.call_deadline.as_secs()))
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
