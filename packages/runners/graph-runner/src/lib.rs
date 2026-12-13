//! The built-in runner: what a deployment that registers no runner of its own is served by.
//!
//! [`BuiltInRunner::buckets`] plans the runners' shared bucket ladder
//! ([`hlse::runner::plan_buckets`]: the decode, verification and prefill sizes and the
//! expert-parallel capacity classes, under `cuda_graph_config` and `moe_config.beside_rows`), the
//! ladder every runner of the SDK plans, so an eager runner launches each step at the shape a
//! graph of this runner replays. Every planned shape is captured once during `warm_up`, and each
//! step replays the smallest captured shape that holds it. A deployment covers it by registering its own runner at the key
//! `runner`: another choice of shapes (`GraphRunner::new`), or a runner that executes every step
//! (`EagerRunner`).
//!
//! ## Microbatches
//!
//! A member of an expert union exchanges every expert layer's routes with the other members. The
//! runner cuts an expert-union decode or verification shape of at least [`MICROBATCH_MIN_ROWS`] rows (the
//! package's parameter, [`register_split`]) into two microbatches
//! (`hlse::schedule::Bucket::microbatches`), which the base runs interleaved so that one
//! part's exchange overlaps the other's computation; every other shape runs whole. A small batch
//! is not cut: halving it leaves too little computation to hide an exchange behind, and each
//! part's kernels run at half the rows. By default [`MICROBATCH_MIN_ROWS`] is `u32::MAX` (microbatch
//! splitting disabled); deployments enable splitting at an explicit row threshold (such as 32) via
//! [`register_split`].

use hlse::Result;
use hlse::model::Batch;
use hlse::register;
use hlse::runner::{GraphRunner, Runner, options, plan_buckets};
use hlse::schedule::{Bucket, Budget};

/// The fewest rows of an expert-union decode or verification shape the built-in runner cuts into
/// two microbatches when the deployment registers it without a parameter ([`register`]): none
/// (`u32::MAX`), until an end-to-end measurement of the cut shows it gains; a deployment states
/// its own threshold with [`register_split`].
pub const MICROBATCH_MIN_ROWS: u32 = u32::MAX;

/// The built-in CUDA graph runner: plans shapes using the built-in ladder and expert capacity
/// classes, captures every prepared shape during `warm_up`, and replays the smallest captured
/// shape that holds each step.
pub struct BuiltInRunner {
    inner: GraphRunner,
    /// The fewest rows of an expert-union decode or verification shape cut into two
    /// microbatches.
    split_rows: u32,
}

impl Default for BuiltInRunner {
    fn default() -> Self {
        Self::splitting(MICROBATCH_MIN_ROWS)
    }
}

impl BuiltInRunner {
    /// The built-in runner, cutting every expert-union decode or verification shape of at least
    /// `split_rows` rows into two microbatches; `u32::MAX` cuts none.
    pub fn splitting(split_rows: u32) -> Self {
        Self {
            inner: GraphRunner::default(),
            split_rows,
        }
    }
}

impl Runner for BuiltInRunner {
    fn buckets(&self, functions: &[&str], limits: &Budget) -> Vec<Bucket> {
        plan_buckets(functions, limits, &options(), self.split_rows)
    }

    fn warm_up(&mut self, prepared: &[Bucket]) -> Result<Vec<Bucket>> {
        self.inner.warm_up(prepared)
    }

    fn run(&mut self, batch: &mut Batch<'_>) -> Result<()> {
        self.inner.run(batch)
    }
}

/// Registers the built-in runner at the key `runner`, cutting expert-union decode and
/// verification shapes of at least [`MICROBATCH_MIN_ROWS`] rows into two microbatches (none by default).
pub fn register() {
    register::runner(BuiltInRunner::default());
}

/// Registers the built-in runner at the key `runner`, cutting expert-union decode and
/// verification shapes of at least `split_rows` rows into two microbatches; `u32::MAX` cuts none.
pub fn register_split(split_rows: u32) {
    register::runner(BuiltInRunner::splitting(split_rows));
}
