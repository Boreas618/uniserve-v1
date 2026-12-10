//! The computation of a [`Manifest`] (module documentation of [`super`]).

mod context;
mod draft;
mod placement;
mod rank;
mod routing;
mod runs;
mod verify;

use std::time::Instant;

use super::{Error, Gpu, Manifest, Request, Result};
use context::Context;
use draft::Draft;

pub(super) use placement::{costs, place};
pub(super) use verify::verify;

/// Selects a worker thread count for parallel manifest cell evaluation based on available host
/// parallelism and work size so small manifests avoid thread-spawn overhead while large manifests
/// scale without hardcoded thread bounds.
pub(super) fn worker_count(items: usize) -> usize {
    let available = service::fork_join_threads();
    if available <= 1 || items < available.saturating_mul(64) {
        1
    } else {
        available.min(items)
    }
}

pub(super) fn compute(request: &Request) -> Result<Manifest> {
    let started = Instant::now();
    // `request.digest()` depends only on immutable `request`; run it concurrently with planning
    // and verification so its latency overlaps with manifest construction.
    std::thread::scope(|scope| {
        let request_digest = scope.spawn(|| request.digest());
        let context = Context::new(request)?;
        // Target ranks already running on their GPUs keep them; otherwise the
        // manifest assigns every rank a GPU.
        let fixed: Option<Vec<usize>> = request
            .target
            .ranks
            .iter()
            .map(|rank| {
                rank.gpu
                    .and_then(|gpu| request.gpus.iter().position(|candidate| *candidate == gpu))
            })
            .collect();
        let assignment = match fixed {
            Some(assignment) => assignment,
            None if request.target.ranks.iter().any(|rank| rank.gpu.is_some()) => {
                return Err(Error::Manifest(
                    "target ranks name GPUs for some ranks only, or GPUs outside the request's"
                        .into(),
                ));
            }
            None => place(&context.costs())?,
        };
        let assigned = started.elapsed();
        let gpus: Vec<Gpu> = assignment.iter().map(|&gpu| request.gpus[gpu]).collect();
        let mut manifest = Draft::new(&context, gpus).build()?;
        verify(request, &manifest)?;
        let digesting = Instant::now();
        manifest.request = request_digest
            .join()
            .unwrap_or_else(|panic| std::panic::resume_unwind(panic))?;
        manifest.digest = manifest.compute_digest()?;
        manifest.planning.digest_seconds = digesting.elapsed().as_secs_f64();
        manifest.planning.assignment_seconds = assigned.as_secs_f64();
        manifest.planning.seconds = started.elapsed().as_secs_f64();
        Ok(manifest)
    })
}
