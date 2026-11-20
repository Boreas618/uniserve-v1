//! Shared error, completion, and runner-identifier primitives of the engine.
//!
//! Lower layers (`parallel`, `profiling`, `memory`, `runner`) fail with [`Error`] and coordinate
//! asynchronous host work through [`Completion`] and [`Status`] without depending on the worker
//! thread (`crate::worker`). `crate::worker` re-exports [`Error`], [`Result`], [`Status`], and
//! [`Settled`] at their established public paths; `crate::runner` re-exports [`RunnerId`].

use std::sync::{Arc, Condvar, Mutex, MutexGuard};
use std::time::{Duration, Instant};

use service::lock;

/// The worker's name for one runner of its device.
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Debug)]
pub struct RunnerId(pub u32);

/// A failure a [`Submission`](crate::worker::completion::Submission) reports: the worker's own
/// [`Error`] in every submission this crate completes, which a reader may downcast to; a peer's
/// failure arrives as one too.
pub(crate) type Fault = dyn std::error::Error + Send + Sync;

/// What an operation of the worker failed with.
#[derive(Debug, thiserror::Error)]
pub enum Error {
    /// A socket, thread, shared-memory object or peer exchange failed, or a
    /// peer sent what its protocol does not allow. `source` is the error that
    /// caused it, when one did.
    #[error("{what}")]
    Transport {
        /// What failed.
        what: String,
        /// The failure that caused it.
        #[source]
        source: Option<Box<dyn std::error::Error + Send + Sync>>,
    },
    /// A CUDA driver or NCCL call failed.
    #[error(transparent)]
    Cuda(#[from] platform::Error),
    /// An operator's launch, a kernel's load, or a refusal of the device backend outside a tensor
    /// operation (a context, an allocation, a copy) failed.
    #[error(transparent)]
    Ops(#[from] ops::Error),
    /// A model's computation failed: a module, a tensor operation or a launch of the device
    /// backend, which the tensor library and `nn` carry here as typed causes.
    #[error(transparent)]
    Nn(#[from] nn::Error),
    /// The media encoders or the muxer refused: a raster or a track the codecs cannot take, or an
    /// assembly that is not complete. The class is the media crate's own, kept whole so a caller
    /// can tell a refused request from a codec failure.
    #[error(transparent)]
    Media(#[from] media::Error),
    #[error("{0}")]
    Invalid(String),
    #[error("{0}")]
    State(&'static str),
    #[error("{0}")]
    Resource(&'static str),
    #[error("{0}")]
    Unsupported(String),
    #[error("asynchronous transfer ticket capacity is exhausted")]
    ReadBackpressure { returns: u64 },
    #[error("{0}")]
    Invariant(String),
    /// A library, module or value does not satisfy the interface it is used
    /// under: a missing descriptor, a kernel whose metadata contradicts its
    /// launch, a module path that names no file.
    #[error("{0}")]
    Interface(String),
    /// A failure as it happened, with the work in flight when it was taken.
    ///
    /// A device fault arrives at the control thread with a batch number and nothing else, and the
    /// device thread is the only owner of what it was doing: the bucket, its rows and the operator
    /// whose launch was issued. That work travels here, inside the error, so every report of the
    /// failure - the device's own line, the submission's result, the main process's reason - names
    /// it without any of them having to reach back for state that is gone by then.
    ///
    /// The wrapper is transparent: an illegal address is still a driver failure and its kind is
    /// still the inner error's, so classification does not change by being namable.
    #[error("{error} (in flight: {activity})")]
    InFlight {
        /// The work in flight, as the device thread states it.
        activity: String,
        /// The failure taken while it ran.
        error: Box<Error>,
    },
    /// The failure of a batch that copies had started with, and what the worker returns for
    /// them: their result is unknown, so each is reported failed. It reports and classifies as
    /// the batch's failure.
    #[error("{error}")]
    Copies {
        /// The batch's failure.
        error: Box<Error>,
        /// A `Finish { ok: false }` per copy that started with the batch, stamped with the
        /// batch's group and number, returned once the device has passed what the batch issued.
        finished: Vec<storage::runtime::Request>,
    },
    /// A failure every party of one operation observes: the result of a read,
    /// the state of a pool or an export that several owners consult. It
    /// reports and classifies as the failure it shares.
    #[error(transparent)]
    Shared(Arc<Fault>),
}

impl Error {
    /// A transport failure without an underlying error, such as a malformed
    /// message from a peer.
    pub fn transport(what: impl Into<String>) -> Self {
        Self::Transport {
            what: what.into(),
            source: None,
        }
    }

    /// `error`, stated with the work that was in flight when it was taken.
    pub fn in_flight(activity: impl Into<String>, error: Error) -> Self {
        Self::InFlight {
            activity: activity.into(),
            error: Box::new(error),
        }
    }

    /// The `Finish { ok: false }` of each copy that started with a failed batch, which the
    /// batch's failure carries ([`Error::Copies`]), also inside the statement of the work in
    /// flight or a failure a submission shares: what the scheduler submits for those copies.
    /// Empty for any other failure.
    pub fn finished(&self) -> &[storage::runtime::Request] {
        match self {
            Self::Copies { finished, .. } => finished,
            Self::InFlight { error, .. } => error.finished(),
            Self::Shared(shared) => shared.downcast_ref::<Error>().map_or(&[], Error::finished),
            _ => &[],
        }
    }

    /// A transport failure `source` caused while the worker was doing
    /// `what`.
    pub fn transport_source(
        what: impl Into<String>,
        source: impl std::error::Error + Send + Sync + 'static,
    ) -> Self {
        Self::Transport {
            what: what.into(),
            source: Some(Box::new(source)),
        }
    }
}

pub type Result<T> = std::result::Result<T, Error>;

/// A tensor operation's failure is a model computation's: the conversion through `nn::Error`
/// recovers the backend's typed cause the tensor library carried boxed.
impl From<tensor::Error> for Error {
    fn from(error: tensor::Error) -> Self {
        Self::Nn(nn::Error::from(error))
    }
}

/// A completion that already has its status: the second status is not recorded.
#[derive(Debug, thiserror::Error)]
#[error("operation has already completed")]
pub struct Settled;

/// A second result of a completion that already has one is the worker's state error.
impl From<Settled> for Error {
    fn from(_: Settled) -> Self {
        Self::State("operation has already completed")
    }
}

/// A batch or a frame the protocol's own checks refuse (`ipc`) is one this worker cannot serve.
impl From<crate::batch::ValidationError> for Error {
    fn from(error: crate::batch::ValidationError) -> Self {
        Self::Invalid(error.reason().to_owned())
    }
}

/// `error` and each of its sources, joined by `: `: the message of a failure
/// whose cause travels as its source.
pub(crate) fn report(error: &dyn std::error::Error) -> String {
    let mut message = error.to_string();
    let mut source = error.source();
    while let Some(cause) = source {
        message.push_str(": ");
        message.push_str(&cause.to_string());
        source = cause.source();
    }
    message
}

/// How an operation of the worker ended.
///
/// Storage a device addressed is released only on a success: a failure or a cancellation does
/// not establish that the device stopped addressing it. `E` is the failure's type: the worker's
/// own error for a host task, a [`Fault`] for a submission.
#[derive(Debug)]
pub enum Status<T = (), E: ?Sized = Error> {
    /// The operation completed with its value.
    Success(T),
    /// The operation failed.
    Failed(Arc<E>),
    /// The operation was cancelled before it completed.
    Cancelled,
}

impl<T: Clone, E: ?Sized> Clone for Status<T, E> {
    fn clone(&self) -> Self {
        match self {
            Self::Success(value) => Self::Success(value.clone()),
            Self::Failed(error) => Self::Failed(Arc::clone(error)),
            Self::Cancelled => Self::Cancelled,
        }
    }
}

/// One completion shared by an operation and its waiters: its status, recorded once, the
/// waiters it wakes and the callbacks it returns for dispatch.
///
/// `C` is the callback type (such as a [`Waker`]), `T` the operation's value and `E` its failure.
/// Completing an operation returns its callbacks, so its owner dispatches them after it released
/// its own lock.
pub(crate) struct Completion<C, T = (), E: ?Sized = Error> {
    state: Mutex<CompletionState<C, T, E>>,
    /// Signalled when the status lands, so a waiter sleeps instead of polling.
    ready: Condvar,
}

struct CompletionState<C, T, E: ?Sized> {
    status: Option<Status<T, E>>,
    callbacks: Vec<C>,
}

impl<C, T, E: ?Sized> Default for Completion<C, T, E> {
    fn default() -> Self {
        Self {
            state: Mutex::new(CompletionState {
                status: None,
                callbacks: Vec::new(),
            }),
            ready: Condvar::new(),
        }
    }
}

impl<C, T: Clone, E: ?Sized> Completion<C, T, E> {
    fn state(&self) -> MutexGuard<'_, CompletionState<C, T, E>> {
        // No code mutates the state partially under the lock, so a panicking holder cannot leave
        // an operation half completed.
        lock(&self.state)
    }

    /// The status, once the operation ended.
    pub(crate) fn status(&self) -> Option<Status<T, E>> {
        self.state().status.clone()
    }

    /// Waits for the operation's status.
    pub(crate) fn wait(&self) -> Status<T, E> {
        let mut state = self.state();
        loop {
            if let Some(status) = &state.status {
                return status.clone();
            }
            state = service::wait(&self.ready, state);
        }
    }

    /// Waits at most `timeout` for the status; `Duration::ZERO` is a look.
    pub(crate) fn wait_timeout(&self, timeout: Duration) -> Option<Status<T, E>> {
        let deadline = Instant::now() + timeout;
        let mut state = self.state();
        while state.status.is_none() {
            let left = deadline.saturating_duration_since(Instant::now());
            if left.is_zero() {
                return None;
            }
            state = service::wait_timeout(&self.ready, state, left).0;
        }
        state.status.clone()
    }

    /// Registers a callback, or returns it for immediate dispatch when the operation ended.
    pub(crate) fn subscribe(&self, callback: C) -> Option<C> {
        let mut state = self.state();
        if state.status.is_some() {
            return Some(callback);
        }
        state.callbacks.push(callback);
        None
    }

    /// Records `status` when the operation has none yet, wakes every waiter, and returns the
    /// callbacks to run; `None` when a status was already recorded, which this one does not
    /// replace.
    pub(crate) fn settle(&self, status: Status<T, E>) -> Option<Vec<C>> {
        let mut state = self.state();
        if state.status.is_some() {
            return None;
        }
        state.status = Some(status);
        let callbacks = std::mem::take(&mut state.callbacks);
        drop(state);
        self.ready.notify_all();
        Some(callbacks)
    }

    /// Cancels an unresolved completion, returning whether it is now cancelled and the callbacks
    /// to run. This does not stop its producer.
    #[cfg(test)]
    pub(crate) fn cancel(&self) -> (bool, Vec<C>) {
        let mut state = self.state();
        match state.status {
            Some(Status::Cancelled) => return (true, Vec::new()),
            Some(_) => return (false, Vec::new()),
            None => {}
        }
        state.status = Some(Status::Cancelled);
        let callbacks = std::mem::take(&mut state.callbacks);
        drop(state);
        self.ready.notify_all();
        (true, callbacks)
    }
}

#[cfg(test)]
impl<C, T: Clone, E> Completion<C, T, E> {
    /// Records the operation's result, as [`Completion::settle`] does.
    ///
    /// # Errors
    ///
    /// [`Settled`] when the operation already has a status.
    pub(crate) fn complete(
        &self,
        result: std::result::Result<T, E>,
    ) -> std::result::Result<Vec<C>, Settled> {
        let status = match result {
            Ok(value) => Status::Success(value),
            Err(error) => Status::Failed(Arc::new(error)),
        };
        self.settle(status).ok_or(Settled)
    }
}

/// What a completion calls once its status lands
/// ([`HostTask::on_settled`](crate::runner::thread_pool::HostTask::on_settled)).
///
/// It runs on the thread that completed the operation (a device's worker thread, a peer
/// link's thread), so it must only signal: wake a waiter, never do the waiter's work.
pub(crate) type Waker = Arc<dyn Fn() + Send + Sync>;

#[cfg(test)]
mod tests {
    use std::sync::atomic::{AtomicUsize, Ordering};
    use std::thread;

    use super::*;

    #[test]
    fn a_subscriber_racing_completion_is_notified_exactly_once() -> Result<()> {
        for _ in 0..64 {
            let completion = Completion::<Waker>::default();
            let calls = Arc::new(AtomicUsize::new(0));
            let observer: Waker = {
                let calls = Arc::clone(&calls);
                Arc::new(move || {
                    calls.fetch_add(1, Ordering::Relaxed);
                })
            };

            thread::scope(|scope| -> Result<()> {
                let subscriber = scope.spawn(|| {
                    if let Some(observer) = completion.subscribe(observer) {
                        observer();
                    }
                });
                for observer in completion.complete(Ok(()))? {
                    observer();
                }
                subscriber
                    .join()
                    .map_err(|_| Error::State("subscriber panicked"))
            })?;

            assert_eq!(calls.load(Ordering::Relaxed), 1);
            assert!(matches!(completion.status(), Some(Status::Success(()))));
            assert!(!completion.cancel().0);
            assert!(completion.complete(Ok(())).is_err());
        }
        Ok(())
    }

    #[test]
    fn a_failure_and_a_cancellation_are_done_and_not_succeeded() -> Result<()> {
        let failed = Completion::<Waker>::default();
        assert!(failed.status().is_none());
        failed.complete(Err(Error::transport("device completion unknown")))?;
        let Some(Status::Failed(error)) = failed.status() else {
            return Err(Error::State("the producer error was lost"));
        };
        assert!(error.to_string().contains("device completion unknown"));

        let cancelled = Completion::<Waker>::default();
        assert!(cancelled.cancel().0);
        assert!(matches!(cancelled.status(), Some(Status::Cancelled)));
        assert!(cancelled.cancel().0);
        assert!(cancelled.complete(Ok(())).is_err());
        Ok(())
    }
}
