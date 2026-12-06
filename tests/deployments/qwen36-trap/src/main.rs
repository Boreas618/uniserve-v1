//! A deployment of the hybrid Qwen3.6 model package whose instance traps: an instance of the
//! module panics in its first forward of a decode batch of eight rows that follows its first
//! four forwards, before it launches anything. The base loads the package again in a new
//! instance, whose count starts over, so the forward it runs again computes, and the end-to-end
//! cases see one trap of a package that is loaded again with its requests' contexts, the
//! appended keys and values and the overwritten gated delta state, untouched.

use std::sync::atomic::{AtomicU32, Ordering};

use qwen36::{Qwen36, Qwen36State};
use hlse::prelude::*;

/// The rows of the decode batch whose forward traps.
const ROWS: usize = 8;

/// The forwards an instance runs before one over [`ROWS`] rows traps.
const BEFORE: u32 = 4;

/// Qwen3.6, with the instance's count of forwards.
struct Trapping {
    model: Qwen36,
    forwards: AtomicU32,
}

impl Model for Trapping {
    type Contexts = Qwen36State;

    fn open(checkpoint: &Checkpoint, mesh: &DeviceMesh) -> Result<Self> {
        Ok(Self {
            model: Qwen36::open(checkpoint, mesh)?,
            forwards: AtomicU32::new(0),
        })
    }

    fn contexts(&self) -> Qwen36State {
        self.model.contexts()
    }

    fn next(&self, request: &Request) -> Option<Forward> {
        self.model.next(request)
    }

    fn forward(&self, batch: &mut Batch<Qwen36State>) -> Result<Outputs> {
        let before = self.forwards.fetch_add(1, Ordering::Relaxed);
        if before >= BEFORE && batch.ids.len() == ROWS {
            panic!("a forward of {ROWS} rows after {before} forwards");
        }
        self.model.forward(batch)
    }

    fn compute_logits(&self, hidden: &Tensor) -> Result<Tensor> {
        self.model.compute_logits(hidden)
    }
}

fn main() {
    register::model::register::<Trapping>(qwen36::ARCHITECTURE);
}
