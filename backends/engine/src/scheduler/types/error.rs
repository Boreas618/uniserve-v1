//! Error, batch-failure, and schedule-fault types for the scheduler.

use std::fmt;

use proto::request::RequestId;

use crate::batch::ErrorCode;

/// A fault of the schedule: what ends or unregisters the implementation that serves.
#[derive(Debug)]
pub enum Fault {
    /// The call failed through the registry: the module did not load, the instance trapped,
    /// violated a handle check, ran past fuel or epoch deadline, returned an error, or failed
    /// to decode.
    Package(registry::Error),
    /// The schedule returned a value the interface does not allow.
    Illegal(String),
    /// A ready request made no progress past the stall watchdog bound while a group had room.
    Stalled(RequestId),
    /// The model of the module did not open on the scheduler's thread, or its `next` failed or
    /// trapped.
    Model(String),
}

impl fmt::Display for Fault {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Package(error) => error.fmt(formatter),
            Self::Illegal(reason) => write!(formatter, "the schedule returned {reason}"),
            Self::Stalled(request) => {
                write!(
                    formatter,
                    "the schedule stalled ready request {} past starvation_timeout",
                    request.0
                )
            }
            Self::Model(error) => write!(formatter, "the model's `next`: {error}"),
        }
    }
}

impl std::error::Error for Fault {}

/// Where a batch failure originated within a worker group.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FailureSource {
    /// A specific rank within the group (global rank index).
    Rank(u32),
    /// Joining outputs or requests across ranks of the group detected divergence, cancellation,
    /// or partial execution across ranks.
    GroupJoin,
    /// Batch submission failed before reaching a specific rank (for example unknown group or
    /// unserved function).
    Dispatch,
}

impl fmt::Display for FailureSource {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Rank(rank) => write!(formatter, "rank {rank}"),
            Self::GroupJoin => formatter.write_str("group join"),
            Self::Dispatch => formatter.write_str("dispatch"),
        }
    }
}

/// Structured failure of a submitted batch carrying its source, protocol [`ErrorCode`], and
/// whether the worker group is unsafe to serve further batches.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct BatchFailure {
    /// Where the failure originated (offending rank, cross-rank join, or dispatch).
    pub source: FailureSource,
    /// Protocol classification matching `CallOutput::error_code`.
    pub code: ErrorCode,
    /// Whether this failure leaves the worker group unsafe to continue serving.
    ///
    /// True for any fatal error class, cancellation, device/state/transport/invariant failure, or
    /// partial group execution where some ranks succeeded while others failed; false only when the
    /// entire group consistently voided the batch before execution with a recoverable refusal.
    pub fatal: bool,
    /// Human-readable diagnostic message.
    pub message: String,
}

impl BatchFailure {
    /// Whether this failure leaves the worker group unsafe to serve further work.
    pub const fn is_fatal(&self) -> bool {
        self.fatal || self.code.fatal()
    }
}

impl fmt::Display for BatchFailure {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            formatter,
            "batch failed ({}, {}): {}",
            self.source, self.code, self.message
        )
    }
}

/// The engine's error: what ends a scheduler, fails a batch or refuses an operation.
#[derive(Debug)]
pub enum Error {
    /// The schedule faulted.
    Schedule(Fault),
    /// A submitted batch failed with structured source, error class, and fatality.
    Batch(BatchFailure),
    /// The executor failed a map, stamp, or control-plane invariant.
    Executor(String),
    /// The buffer pool or the queue pair broke the interface, or responded to a request the
    /// scheduler chose from its own counts with a refusal.
    Storage(String),
    /// A request or an operation the scheduler refuses as stated.
    InvalidRequest(String),
}

impl Error {
    /// Whether this error leaves the scheduler or worker group unsafe to continue serving.
    pub fn is_fatal(&self) -> bool {
        match self {
            Self::Batch(failure) => failure.is_fatal(),
            Self::Schedule(_) | Self::Executor(_) | Self::Storage(_) => true,
            Self::InvalidRequest(_) => false,
        }
    }
}

impl fmt::Display for Error {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Schedule(fault) => write!(formatter, "the schedule faulted: {fault}"),
            Self::Batch(failure) => failure.fmt(formatter),
            Self::Executor(message) => write!(formatter, "an executor failed: {message}"),
            Self::Storage(message) => write!(formatter, "the buffer pool failed: {message}"),
            Self::InvalidRequest(message) => write!(formatter, "invalid request: {message}"),
        }
    }
}

impl std::error::Error for Error {}

pub(in crate::scheduler) fn storage_error(error: storage::Error) -> Error {
    Error::Storage(error.to_string())
}
