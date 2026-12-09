//! Bounded background reaper worker for deferred teardowns and C-heap purges.
//!
//! Dropping a replaced WebAssembly store, purging jemalloc's capture arena, or finalizing an
//! abnormal-drop cleanup can unmap memory or run slow teardown work that must not stall a serving
//! or lock-holding thread. All such tasks funnel into one bounded resident worker channel
//! (`CAPACITY`), eliminating unbounded per-call OS thread creation while falling back to the
//! calling thread only if the worker cannot start or the bounded queue is full.

use std::sync::OnceLock;

use crossbeam_channel::{Sender, TrySendError};

type Task = Box<dyn FnOnce() + Send + 'static>;

/// Maximum queued background teardown/purge tasks before applying backpressure on the caller.
const CAPACITY: usize = 256;

static WORKER: OnceLock<Option<Sender<Task>>> = OnceLock::new();

fn worker() -> Option<&'static Sender<Task>> {
    WORKER
        .get_or_init(|| {
            let (tx, rx) = crossbeam_channel::bounded::<Task>(CAPACITY);
            match std::thread::Builder::new()
                .name("reaper".to_owned())
                .spawn(move || {
                    // Lower background reaper priority (`nice 19` + `SCHED_BATCH`) so deferred
                    // Wasmtime store drops and capture-arena `MADV_DONTNEED` purges never preempt
                    // live serving threads.
                    builder::child::lower_thread_priority();
                    for task in rx {
                        task();
                    }
                }) {
                Ok(_) => Some(tx),
                Err(error) => {
                    tracing::warn!(
                        "the background reaper thread did not start; teardowns run inline: {error}"
                    );
                    None
                }
            }
        })
        .as_ref()
}

/// Runs `task` on the bounded background reaper thread, falling back to the calling thread if the
/// worker could not start or its queue is full.
pub(crate) fn run(task: impl FnOnce() + Send + 'static) {
    let task: Task = Box::new(task);
    let Some(tx) = worker() else {
        task();
        return;
    };
    if let Err(error) = tx.try_send(task) {
        let task = match error {
            TrySendError::Full(task) => {
                tracing::warn!(
                    capacity = CAPACITY,
                    "reaper queue full; running teardown inline"
                );
                task
            }
            TrySendError::Disconnected(task) => {
                tracing::warn!("reaper worker exited; running teardown inline");
                task
            }
        };
        task();
    }
}

/// Drops `ended`, which nothing else holds, on the bounded background reaper thread.
pub(crate) fn reap<T: Send + 'static>(ended: T) {
    run(move || drop(ended));
}
