//! The crate's error.

use std::io;

/// Why a process the Storage Server runs, its Transfer Server or its
/// Mooncake connector, stopped.
#[derive(Debug, thiserror::Error)]
pub enum Error {
    #[error(transparent)]
    Cuda(#[from] platform::Error),
    #[error("mooncake: {0}")]
    Mooncake(#[from] mooncake_store::StoreError),
    #[error(transparent)]
    Storage(#[from] ::storage::Error),
    #[error(transparent)]
    Io(#[from] io::Error),
    /// The connector's settings name no usable store.
    #[error("{0}")]
    Settings(String),
    /// The host's transfer calibration cannot be read, does not hold together, or names a GPU
    /// the driver does not show (`transfer::calibration`).
    #[error("the transfer calibration {0}")]
    Calibration(String),
    /// NIXL's C API library cannot be used: it is not installed where the loader's default search
    /// finds it, or it lacks an entry point the bindings of `release` call.
    #[error("NIXL's C API ({library}, of NIXL {release}) cannot be used: {reason}")]
    NixlLibrary {
        library: &'static str,
        release: &'static str,
        reason: String,
    },
    /// A NIXL call failed. NIXL's C API reports a few status classes (`ERROR_INVALID_PARAM`,
    /// `ERROR_NOT_FOUND`, `ERROR_BACKEND`, ...), not the backend's own error, which NIXL logs.
    #[error("{call} failed: {name} ({status})", name = nixl_status_name(*.status))]
    Nixl { call: &'static str, status: i32 },
    /// An argument NIXL would reject or misread, refused before any call.
    #[error("{0}")]
    NixlArgument(String),
    /// Mooncake Transfer Engine's library cannot be used: it is not installed where the loader's
    /// default search finds it, or it lacks an entry point the bindings of `release` call.
    #[error("Mooncake Transfer Engine ({library}, of Mooncake {release}) cannot be used: {reason}")]
    TransferEngineLibrary {
        library: &'static str,
        release: &'static str,
        reason: String,
    },
    /// A Transfer Engine call failed with a code of its `error.h`; the engine logs the cause.
    #[error("{call} failed: {name} ({code})", name = mooncake_code_name(*.code))]
    TransferEngine { call: &'static str, code: i32 },
    /// A transfer the Transfer Engine posted ended without completing, after `transferred`
    /// bytes.
    #[error(
        "a Transfer Engine transfer ended {name} after {transferred} bytes",
        name = mooncake_status_name(*.status)
    )]
    TransferStatus { status: i32, transferred: u64 },
    /// An argument the Transfer Engine would reject or misread, refused before any call.
    #[error("{0}")]
    TransferEngineArgument(String),
    /// A network transfer did not complete before its wait timeout elapsed.
    #[error("a network transfer timed out after {timeout:?}")]
    TransferTimeout { timeout: std::time::Duration },
    /// Waiting on a network transfer was interrupted by cancellation or server shutdown.
    #[error("a network transfer wait was cancelled")]
    TransferCancelled,
}

/// The name of a NIXL status, as `nixl_capi_status_t` names it.
fn nixl_status_name(status: i32) -> &'static str {
    match status {
        0 => "SUCCESS",
        1 => "IN_PROG",
        -1 => "ERROR_INVALID_PARAM",
        -2 => "ERROR_BACKEND",
        -3 => "ERROR_INVALID_STATE",
        -4 => "ERROR_EXCEPTION",
        -5 => "ERROR_NO_TELEMETRY",
        -6 => "ERROR_NOT_FOUND",
        _ => "unknown status",
    }
}

/// The name of a Mooncake Transfer Engine return code, as `include/error.h` names it.
pub(crate) fn mooncake_code_name(code: i32) -> &'static str {
    match code {
        0 => "OK",
        -1 => "ERR_INVALID_ARGUMENT",
        -2 => "ERR_TOO_MANY_REQUESTS",
        -3 => "ERR_ADDRESS_NOT_REGISTERED",
        -4 => "ERR_BATCH_BUSY",
        -6 => "ERR_DEVICE_NOT_FOUND",
        -7 => "ERR_ADDRESS_OVERLAPPED",
        -101 => "ERR_DNS",
        -102 => "ERR_SOCKET",
        -103 => "ERR_MALFORMED_JSON",
        -104 => "ERR_REJECT_HANDSHAKE",
        -200 => "ERR_METADATA",
        -201 => "ERR_ENDPOINT",
        -202 => "ERR_CONTEXT",
        -300 => "ERR_NUMA",
        -301 => "ERR_CLOCK",
        -302 => "ERR_MEMORY",
        -303 => "ERR_NOT_IMPLEMENTED",
        _ => "unknown code",
    }
}

/// The name of a Mooncake Transfer Engine transfer status, as `transfer_engine_c.h` names it.
fn mooncake_status_name(status: i32) -> &'static str {
    match status {
        0 => "WAITING",
        1 => "PENDING",
        2 => "INVALID",
        3 => "CANCELED",
        4 => "COMPLETED",
        5 => "TIMEOUT",
        6 => "FAILED",
        _ => "unknown status",
    }
}
