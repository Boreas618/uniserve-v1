//! Background reaper worker for deferred teardowns and C-heap purges.
//!
//! Dropping a replaced WebAssembly store, purging jemalloc's capture arena, or finalizing an
//! abnormal-drop cleanup can unmap memory or run slow teardown work that must not stall a serving
//! or lock-holding thread. All such tasks funnel into one unbounded resident worker channel,
//! eliminating per-call OS thread creation and ensuring serving/lock-holding threads never run
//! teardown inline due to a full queue (falling back inline only if the worker thread could not
//! start or exited).

use std::sync::OnceLock;

use crossbeam_channel::Sender;

type Task = Box<dyn FnOnce() + Send + 'static>;

static WORKER: OnceLock<Option<Sender<Task>>> = OnceLock::new();

fn worker() -> Option<&'static Sender<Task>> {
    WORKER
        .get_or_init(|| {
            let (tx, rx) = crossbeam_channel::unbounded::<Task>();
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

/// Runs `task` on the background reaper thread, falling back to the calling thread only if the
/// worker could not start or exited.
pub(crate) fn run(task: impl FnOnce() + Send + 'static) {
    let task: Task = Box::new(task);
    let Some(tx) = worker() else {
        task();
        return;
    };
    if let Err(crossbeam_channel::SendError(task)) = tx.send(task) {
        tracing::warn!("reaper worker exited; running teardown inline");
        task();
    }
}

/// Drops `ended`, which nothing else holds, on the background reaper thread.
pub(crate) fn reap<T: Send + 'static>(ended: T) {
    run(move || drop(ended));
}
