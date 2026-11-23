//! The reaper of what an update replaced: the instances of a program no serving path reaches any
//! longer (a schedule, a router's registry, handler and processor instances), dropped on a thread
//! of their own.
//!
//! Dropping an instance tears down its WebAssembly store, whose linear memory and machine code
//! are unmapped, for a few milliseconds each. An update swaps its instances in under the locks
//! the serving path takes (a scheduler's thread between two steps, the router's lock of every
//! request, the handler pool of every response), so the replaced ones are taken out under the
//! lock and handed here, and no serving thread waits for their teardown.

/// Drops `ended`, which nothing else holds, on a thread of its own; when no thread starts, the
/// closure that owns it drops it on the calling thread.
pub(crate) fn reap<T: Send + 'static>(ended: T) {
    let spawned = std::thread::Builder::new()
        .name("reaper".to_owned())
        .spawn(move || drop(ended));
    if let Err(error) = spawned {
        tracing::warn!("the replaced instances are dropped on the serving thread: {error}");
    }
}
