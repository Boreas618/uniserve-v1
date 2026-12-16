//! Typed failures of the runtime-loaded CUDA driver, NVML, NCCL and CUPTI libraries.

use std::sync::Arc;

pub type Result<T, E = Error> = std::result::Result<T, E>;

/// A failure reported by this crate.
///
/// The type is `Clone` because library loading is attempted once per process
/// and its result is returned to every later caller; foreign errors are kept
/// behind `Arc` for that reason.
#[derive(Debug, Clone, thiserror::Error)]
pub enum Error {
    /// An owner's release of memory that a lease of it still holds ([`crate::Lender`]): a graph
    /// captured over it, or a tensor or operand over it, still exists. The memory stays mapped.
    #[error("{what} is still held by {leases} leases and stays mapped")]
    Leased {
        /// What the release would have freed.
        what: &'static str,
        /// The leases held when it was asked.
        leases: usize,
    },

    /// An operation on a directly addressed region the process's verified permission map
    /// refused (`regions`): the driver was not called, and the region stays as it was.
    #[error("the region permission map refused the {operation}: rule {rule}")]
    Refused {
        /// The operation asked for (`map`, `retire`, `drain`, `unmap`, `suspend`, ...).
        operation: &'static str,
        /// The rule it broke.
        rule: String,
    },

    /// A shared library could not be opened (for example, no NVIDIA driver).
    #[error("cannot load {library}: {source}")]
    Load {
        library: &'static str,
        #[source]
        source: Arc<libloading::Error>,
    },

    /// A loaded library reports a version outside the range this crate supports: older than the
    /// release its generated bindings or behaviour require, or newer than the ABI series whose
    /// record layouts this crate understands. The library is opened by its soname from the
    /// loader's default search path, so the remedy is installing `package` there.
    #[error(
        "{library} is {found}, incompatible with the {required} this build requires; install {package}"
    )]
    Version {
        library: &'static str,
        found: String,
        required: String,
        package: &'static str,
    },

    /// A library the process's configuration keeps unloaded ([`crate::cupti::disable`]): every
    /// use of it fails as a missing library does, without the library being opened.
    #[error("{library} is not loaded: the process's configuration switched its use off")]
    Disabled { library: &'static str },

    /// A loaded library does not export a required entry point.
    #[error("{library} does not export {symbol}: {source}")]
    Symbol {
        library: &'static str,
        symbol: &'static str,
        #[source]
        source: Arc<libloading::Error>,
    },

    /// A native kernel library could not be opened (`NativeLibrary::open`).
    #[error("cannot load native library {path}: {source}")]
    NativeLoad {
        path: std::path::PathBuf,
        #[source]
        source: Arc<libloading::Error>,
    },

    /// A native kernel library does not export the entry point its package
    /// declares (`NativeLibrary::entry`).
    #[error("native library {path} does not export {symbol}: {source}")]
    NativeSymbol {
        path: std::path::PathBuf,
        symbol: String,
        #[source]
        source: Arc<libloading::Error>,
    },

    /// A CUDA driver call returned a `CUresult` other than `CUDA_SUCCESS`.
    #[error("{call} failed with {name} ({code}): {message}")]
    Driver {
        call: &'static str,
        code: i32,
        name: &'static str,
        message: &'static str,
    },

    /// An NCCL call returned an `ncclResult_t` other than `ncclSuccess`.
    #[error("{call} failed with NCCL result {code}: {message}")]
    Nccl {
        call: &'static str,
        code: i32,
        message: String,
    },

    /// An NVML call returned an `nvmlReturn_t` other than `NVML_SUCCESS`.
    #[error("{call} failed with NVML return {code}: {message}")]
    Nvml {
        call: &'static str,
        code: i32,
        message: &'static str,
    },

    /// A CUPTI call returned a `CUptiResult` other than `CUPTI_SUCCESS`.
    /// `CUPTI_ERROR_MULTIPLE_SUBSCRIBERS_NOT_SUPPORTED` (39) means another
    /// CUPTI client, such as a profiler, holds the process's subscription.
    #[error("{call} failed with CUPTI result {code}")]
    Cupti { call: &'static str, code: i32 },

    /// The operation is not issued on a stream that is being captured into a
    /// CUDA graph.
    #[error("{call} is not permitted on a capturing stream")]
    Capturing { call: &'static str },

    /// The event has no recorded work to time or export.
    #[error("the CUDA event has not been recorded")]
    NotRecorded,

    /// A recording of stream activity started while another records
    /// (`cupti::activity::StreamActivity`).
    #[error("stream activity is already recorded")]
    ActivityRecorded,

    /// The operating system refused a thread this crate starts.
    #[error("cannot start the {name} thread: {source}")]
    Thread {
        name: &'static str,
        source: Arc<std::io::Error>,
    },

    /// A caller-supplied value violates the operation's preconditions.
    #[error("invalid argument: {0}")]
    InvalidArgument(String),

    /// NVML attributes no device storage on the device to this process, for
    /// example inside a PID namespace NVML does not report.
    #[error("NVML reports no device storage for process {pid} on cuda:{device}")]
    ProcessNotFound { pid: u32, device: i32 },

    /// Deferred releases failed since the previous [`crate::reclaim::flush`].
    #[error("{failed} deferred CUDA releases failed; first failure: {first}")]
    Reclaim { failed: usize, first: Box<Error> },

    /// The background `cuda-reclaim` thread exited or panicked before
    /// completing a [`crate::reclaim::flush`].
    #[error("the cuda-reclaim background thread exited unexpectedly")]
    ReclaimThreadExited,

    /// A carve from a device's reserved page-locked staging found no room
    /// ([`crate::PinnedBuffer::carve`]): its owner reserved less than it carves.
    #[error(
        "the page-locked staging reserved for device {} holds {reserved} bytes and no free span \
         of {bytes} bytes",
        device.0
    )]
    PinnedReserve {
        device: crate::DeviceId,
        bytes: usize,
        reserved: usize,
    },

    /// A device operation violated a rule of the verified device interface
    /// (`hlse_core::device::DeviceModel`, `crate::ledger`).
    #[error("device ledger refused {0}")]
    Ledger(#[from] crate::ledger::DeviceRuleError),

    /// A storage accounting backend refused a reservation because it exceeds the device's quota.
    #[error("storage quota refused: {0}")]
    Quota(String),

    /// Host memory prefaulting or pinning failed (e.g. `ENOMEM` or insufficient host headroom).
    #[error("host memory exhausted: {0}")]
    HostMemory(String),

    /// A long-running host or device preparation operation was aborted because its caller
    /// cancelled it.
    #[error("{0} was cancelled")]
    Cancelled(&'static str),

    /// A batched VMM unmap or migration failed partway through after unmapping one or more virtual
    /// address aliases, leaving device address space diverged from the caller's model.
    ///
    /// Callers MUST NOT roll back their model to treat unmapped slots as mapped, and must fail the
    /// owning engine instead.
    #[error("partial VMM unmap diverged ({detached} detached, {partial} half-unmapped): {cause}")]
    PartialUnmap {
        detached: usize,
        partial: usize,
        #[source]
        cause: Box<Error>,
    },
}

impl Error {
    pub(crate) fn invalid(message: impl Into<String>) -> Self {
        Self::InvalidArgument(message.into())
    }

    /// Whether this error indicates a device storage quota refusal from [`crate::private`].
    pub fn is_quota(&self) -> bool {
        matches!(self, Self::Quota(_))
    }

    /// Whether this error indicates an irreversible partial VMM unmap divergence.
    pub fn is_partial_unmap(&self) -> bool {
        matches!(self, Self::PartialUnmap { .. })
    }

    /// Whether this error indicates GPU out-of-memory (either CUDA driver
    /// `CUDA_ERROR_OUT_OF_MEMORY` or an NCCL `ncclUnhandledCudaError`).
    pub fn is_out_of_memory(&self) -> bool {
        match self {
            Self::Driver { code, .. } => *code == crate::sys::cuda::CUDA_ERROR_OUT_OF_MEMORY as i32,
            Self::Nccl { code, .. } => *code == crate::sys::nccl::ncclUnhandledCudaError as i32,
            _ => false,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn driver_errors_name_the_call_and_status() {
        let error = Error::Driver {
            call: "cuMemAlloc_v2",
            code: 2,
            name: "CUDA_ERROR_OUT_OF_MEMORY",
            message: "out of memory",
        };

        assert_eq!(
            error.to_string(),
            "cuMemAlloc_v2 failed with CUDA_ERROR_OUT_OF_MEMORY (2): out of memory"
        );
    }

    #[test]
    fn reclaim_errors_report_the_first_failure() {
        let error = Error::Reclaim {
            failed: 3,
            first: Box::new(Error::Capturing {
                call: "cuMemcpyBatchAsync_v2",
            }),
        };

        assert_eq!(
            error.to_string(),
            "3 deferred CUDA releases failed; first failure: \
             cuMemcpyBatchAsync_v2 is not permitted on a capturing stream"
        );
    }

    #[test]
    fn process_errors_name_the_device() {
        let error = Error::ProcessNotFound { pid: 42, device: 3 };

        assert_eq!(
            error.to_string(),
            "NVML reports no device storage for process 42 on cuda:3"
        );
    }

    #[test]
    fn quota_errors_preserve_detail_and_distinguish_from_driver_oom() {
        let error = Error::Quota("private storage exceeds device limit".to_owned());

        assert!(error.is_quota());
        assert!(!error.is_out_of_memory());
        assert_eq!(
            error.to_string(),
            "storage quota refused: private storage exceeds device limit"
        );
    }
}
