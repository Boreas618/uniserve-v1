//! Typed failures of the runtime-loaded CUDA driver, NVML, NCCL and CUPTI libraries.

use std::sync::Arc;

use crate::sys::cuda as sys;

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

    /// A device operation violated a rule of the verified device interface
    /// (`evoserve_core::device::DeviceModel`, `crate::ledger`).
    #[error("device ledger refused {0}")]
    Ledger(#[from] crate::ledger::Refusal),
}

/// Driver results after which the process cannot continue using CUDA.
///
/// The driver documents each as leaving the process in an inconsistent
/// state in which further CUDA work returns the same error, or its context
/// as unusable (`CUDA_ERROR_ASSERT`). An uncorrectable ECC error is included
/// because the storage the process computes with can no longer be trusted.
const UNRECOVERABLE_DRIVER_RESULTS: &[sys::CUresult] = &[
    sys::CUDA_ERROR_ECC_UNCORRECTABLE,
    sys::CUDA_ERROR_CONTAINED,
    sys::CUDA_ERROR_ILLEGAL_ADDRESS,
    sys::CUDA_ERROR_LAUNCH_TIMEOUT,
    sys::CUDA_ERROR_ASSERT,
    sys::CUDA_ERROR_HARDWARE_STACK_ERROR,
    sys::CUDA_ERROR_ILLEGAL_INSTRUCTION,
    sys::CUDA_ERROR_MISALIGNED_ADDRESS,
    sys::CUDA_ERROR_INVALID_ADDRESS_SPACE,
    sys::CUDA_ERROR_INVALID_PC,
    sys::CUDA_ERROR_LAUNCH_FAILED,
    sys::CUDA_ERROR_TENSOR_MEMORY_LEAK,
    sys::CUDA_ERROR_MPS_CLIENT_TERMINATED,
    sys::CUDA_ERROR_EXTERNAL_DEVICE,
];

impl Error {
    pub(crate) fn invalid(message: impl Into<String>) -> Self {
        Self::InvalidArgument(message.into())
    }

    /// The driver could not allocate storage or another resource for the
    /// call; the process and its contexts remain usable.
    pub fn is_out_of_memory(&self) -> bool {
        match self {
            Self::Driver { code, .. } => *code == sys::CUDA_ERROR_OUT_OF_MEMORY as i32,
            Self::Reclaim { first, .. } => first.is_out_of_memory(),
            _ => false,
        }
    }

    /// The driver reported a failure after which this process cannot
    /// continue using CUDA and must be restarted.
    pub fn is_unrecoverable(&self) -> bool {
        match self {
            Self::Driver { code, .. } => UNRECOVERABLE_DRIVER_RESULTS
                .iter()
                .any(|&result| result as i32 == *code),
            Self::Reclaim { first, .. } => first.is_unrecoverable(),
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
    fn driver_results_decide_the_failure_class() {
        let driver = |code| Error::Driver {
            call: "cuMemcpyBatchAsync_v2",
            code,
            name: "CUDA_ERROR",
            message: "failed",
        };

        assert!(driver(2).is_out_of_memory());
        assert!(!driver(2).is_unrecoverable());
        assert!(driver(700).is_unrecoverable());
        assert!(driver(719).is_unrecoverable());
        // CUDA_ERROR_INVALID_VALUE reports a rejected call.
        assert!(!driver(1).is_out_of_memory() && !driver(1).is_unrecoverable());

        let reclaim = Error::Reclaim {
            failed: 1,
            first: Box::new(driver(700)),
        };
        assert!(reclaim.is_unrecoverable());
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
}
