//! A worker's shadow thread: the paired forwards of a generation update's shadow batches,
//! computed beside the serving steps.
//!
//! The worker thread takes a shadow batch's snapshot on the runner's stream, ahead of the batch's
//! own step (`Runner::snapshot_shadow`): the rows' cached history and recurrent state into the
//! scratch set, their slot state into the runner's snapshot, and the bytes of the paired
//! forward's input block on the host. It hands the rest to this thread as a [`Pairing`] and goes
//! on serving. The thread waits for the snapshot's event, which puts the shadow batch's remainder
//! back in the worker's queue (the batch's number then ends, since nothing of the batch's
//! requests is read any more), computes the paired forward over the runner's detached graphs
//! (`Graphs::compare_detached`), on their stream, through their communicators, in the runner's
//! rehearsal region, and puts the remainder back again with the comparison's [`Outcome`], which
//! the worker reads and states as the forward compared (`Worker::paired`, `Worker::barren`).
//!
//! A runner computes one paired forward at a time: its detached graphs are the pairing's until
//! the outcome returns them, and the executor shadows no batch of a group while one of its shadow
//! batches is in flight (`crate::executor::Shadow`).

use std::collections::HashMap;
use std::sync::{Arc, Mutex};
use std::thread::JoinHandle;

use crossbeam_channel::Sender;
use ops::Generation;
use platform::{DeviceId, Event};
use service::lock;

use crate::runner::Detached;
use crate::runner::buckets::Bucket;
use crate::runner::graphs::Graphs;
use crate::worker::queue::Queue;
use crate::worker::{Error, Result};

/// The paired forward of one shadow batch, as the worker thread hands it to the shadow thread.
pub(crate) struct Pairing {
    /// The shadow batch's number, under which its remainder waits in the worker's queue.
    pub(crate) sequence: u64,
    /// The forward instance and the comparison's sides (`Runner::detached`).
    pub(crate) detached: Detached,
    /// The runner's comparison, whose region the pairs' shadow outputs are carved from.
    pub(crate) comparison: Arc<Mutex<ops::Comparison>>,
    /// The serving generation and the one being prepared.
    pub(crate) kernels: (Arc<Generation>, Arc<Generation>),
    /// The bucket the forward computes over.
    pub(crate) bucket: Bucket,
    /// The paths of the functions the generation changes.
    pub(crate) changed: Vec<String>,
    /// The bytes of the forward's input block.
    pub(crate) inputs: Vec<u8>,
    /// The snapshot's event on the runner's stream; `None` for graphs that hold no device.
    pub(crate) taken: Option<Event>,
}

/// How a pairing ended: the calls compared and the largest difference among them, or the
/// comparison's refusal or the forward's failure; the bucket the forward computed over, which
/// the worker states with the comparison; and the runner's detached graphs, returned.
pub(crate) struct Outcome {
    pub(crate) compared: crate::error::Result<(usize, f32)>,
    pub(crate) bucket: Bucket,
    pub(crate) graphs: Option<Graphs>,
}

/// A worker's shadow thread (module documentation).
pub(crate) struct Shadows {
    work: Option<Sender<Pairing>>,
    thread: Option<JoinHandle<()>>,
    /// Each ended pairing's outcome, by its shadow batch's number, until the worker reads it.
    outcomes: Arc<Mutex<HashMap<u64, Outcome>>>,
}

impl Shadows {
    /// Starts the shadow thread of `device` (`None` for a worker of no device), which puts each
    /// pairing's remainder back in `queue`.
    ///
    /// # Errors
    ///
    /// When the thread cannot start.
    pub(crate) fn spawn(device: Option<DeviceId>, queue: Arc<Queue>) -> Result<Self> {
        let (work, jobs) = crossbeam_channel::unbounded::<Pairing>();
        let outcomes: Arc<Mutex<HashMap<u64, Outcome>>> = Arc::default();
        let ended = Arc::clone(&outcomes);
        let name = match device {
            Some(device) => format!("shadow-{}", device.0),
            None => "shadow-host".to_owned(),
        };

        let thread = std::thread::Builder::new()
            .name(name)
            .spawn(move || {
                // The device's context stays current on the thread, as on its worker's: a native
                // module reads the device from the runtime.
                let context = device.map(platform::PrimaryContext::retain);
                let _current = match &context {
                    Some(Ok(context)) => context.enter().ok(),
                    _ => None,
                };

                for pairing in jobs {
                    let sequence = pairing.sequence;
                    let outcome = pair(pairing, &queue);
                    lock(&ended).insert(sequence, outcome);
                    queue.resume(sequence);
                }
            })
            .map_err(|error| Error::transport_source("starting a shadow thread", error))?;

        Ok(Self {
            work: Some(work),
            thread: Some(thread),
            outcomes,
        })
    }

    /// Hands `pairing` to the thread, behind the pairings handed before it.
    ///
    /// # Errors
    ///
    /// When the thread has stopped.
    pub(crate) fn submit(&self, pairing: Pairing) -> Result<()> {
        self.work
            .as_ref()
            .and_then(|sender| sender.send(pairing).ok())
            .ok_or(Error::State("the worker's shadow thread has stopped"))
    }

    /// The outcome of the pairing of shadow batch `sequence`, once it ended.
    pub(crate) fn take(&self, sequence: u64) -> Option<Outcome> {
        lock(&self.outcomes).remove(&sequence)
    }
}

impl Drop for Shadows {
    fn drop(&mut self) {
        drop(self.work.take());
        if let Some(thread) = self.thread.take()
            && thread.join().is_err()
        {
            tracing::error!("a shadow thread panicked");
        }
    }
}

/// Computes `pairing`'s paired forward: once the snapshot's copies passed on the device, puts its
/// shadow batch's remainder back in `queue`, and then computes the forward.
fn pair(pairing: Pairing, queue: &Queue) -> Outcome {
    let Pairing {
        sequence,
        detached,
        comparison,
        kernels,
        bucket,
        changed,
        inputs,
        taken,
    } = pairing;

    // The batch's requests are read no more once the snapshot's copies passed: its number ends.
    let passed = match &taken {
        Some(taken) => taken.synchronize().map_err(crate::error::Error::from),
        None => Ok(()),
    };
    queue.resume(sequence);

    let Detached {
        forward,
        replaced,
        judge,
    } = detached;
    let compared = passed.and_then(|()| {
        // A generation of another model's compared calls take their references from the
        // serving model.
        if let Some((prepared, serving)) = &replaced {
            prepared.replaces(serving);
        }
        forward.graphs().compare_detached(
            (&*forward, judge),
            &comparison,
            kernels,
            &bucket,
            &changed,
            &inputs,
            taken.as_ref(),
        )
    });
    Outcome {
        compared,
        bucket,
        graphs: forward.into_graphs(),
    }
}
