//! Startup/load-time profiling and planning passes for media ranks.

use std::cell::RefCell;
use std::collections::{BTreeMap, BTreeSet};
use std::sync::Arc;

use hlse::request::Media;
use platform::Stream;
use tensor::Tensor;

use super::captures::{Captures, Measured, captured_call, media_bucket, meta_pages, model_plan};
use super::slots::{allocate, lent};
use super::topology::bind_partition;
use crate::error::{Error, Result};
use crate::package::{MediaCall, PackageModel};
use crate::process::topology::ranks::Partitioning;
use crate::runner::Forward;
use crate::runner::buckets::Bucket;
use crate::runner::graphs::{FirstUses, Graphs};
use crate::storage::context::ContextLayout;

/// What a media rank's load planning pass did on its device ([`plan_load`]).
#[derive(Debug, Default)]
pub(crate) struct MediaPlan {
    /// The furthest byte any walked call's forward reached from an empty region, the workspaces
    /// its plan entries state included: one call's activations, as [`Measured::peak`] counts
    /// them without those workspaces.
    pub(crate) peak: u64,
    /// The native kernels whose first use the captured buckets' walks planned.
    pub(crate) used: FirstUses,
    /// The candidate capture buckets whose call cannot run over captured state alone, left eager.
    pub(crate) refused: BTreeSet<Bucket>,
    /// The eager calls walked.
    pub(crate) calls: usize,
    /// The captured buckets walked.
    pub(crate) buckets: usize,
    /// What the plan entries did over every walk.
    pub(crate) planned: ops::plan::Planned,
    /// The bytes of the planning region the runs wrote in, released with the pass.
    pub(crate) region: u64,
    /// The host time of the pass.
    pub(crate) walk: std::time::Duration,
}

impl MediaPlan {
    /// Adds one walk's cost: its reach to the peak and its plan entries' work to the totals.
    fn add(&mut self, cost: crate::runner::graphs::PlanCost) {
        self.peak = self.peak.max(cost.reached);
        self.planned.calls += cost.planned.calls;
        self.planned.runs += cost.planned.runs;
        self.planned.run_time += cost.planned.run_time;
    }
}

/// The forward of a media rank's load planning walks ([`plan_load`]): the call it is handed,
/// computed by the rank's model.
struct MediaWalk {
    model: Arc<PackageModel>,
    graphs: Graphs,
    /// The call the next walk computes.
    call: RefCell<Option<MediaCall>>,
}

impl MediaWalk {
    /// Walks `call` once under a planning context of these graphs, labelled `bucket`
    /// ([`Graphs::plan`]).
    fn plan(
        &self,
        background: &platform::Background,
        bucket: &Bucket,
        call: MediaCall,
        kernels: &Arc<ops::Generation>,
    ) -> Result<crate::runner::graphs::PlanCost> {
        *self.call.borrow_mut() = Some(call);
        let cost = self.graphs.plan(background, self, bucket, kernels);
        *self.call.borrow_mut() = None;
        cost
    }
}

impl Forward for MediaWalk {
    fn buckets(&self) -> Vec<Bucket> {
        Vec::new()
    }

    fn forward(&self, bucket: &Bucket) -> Result<Vec<Tensor>> {
        let call = self.call.borrow();
        let call = call.as_ref().ok_or_else(|| {
            Error::Invariant(format!(
                "the walk of bucket {bucket} was handed no media call"
            ))
        })?;
        self.model.call_media(call)?;
        Ok(Vec::new())
    }

    /// Nothing: a media call's bucket has no input tensors.
    fn idle_inputs(&self, _bucket: &Bucket, _columns: &mut [u8]) -> Result<()> {
        Ok(())
    }

    fn graphs(&self) -> &Graphs {
        &self.graphs
    }

    fn packages(&self) -> Arc<dyn ops::Packages> {
        self.model.packages()
    }
}

/// The kernels and the region one slot's request takes at most, measured by computing every
/// function of `functions` once over each of `records` on the meta device, `model`'s
/// collectives along `partitionings`.
pub(super) fn profile(
    model: &PackageModel,
    functions: &[String],
    partitionings: &BTreeMap<String, Partitioning>,
    records: &[(Arc<Media>, bool)],
) -> Result<(
    std::collections::BTreeSet<ops::LaunchRecord>,
    Measured,
    Vec<ops::collective::DeferredSymmetric>,
)> {
    crate::modules::kernels::ensure_base();
    let context = ops::Context::meta(None);
    context.set_kernels(Arc::new(crate::modules::kernels::generation(0)));
    context.record_launches();
    let contexts = model.contexts();

    let mut buffers = 0u64;
    {
        let _guard = context.enter();
        for (media, whole) in records {
            // The request's buffers, measured apart from the calls' activations: serving holds
            // them in a context of their own at the region's start.
            let held = {
                let buffers_ctx = ops::Context::meta(None);
                let _guard = buffers_ctx.enter();
                allocate(model, media, None)?
            };
            buffers = buffers.max(held.bytes());
            let pages = meta_pages(&contexts)?;
            let mut seen: Vec<String> = Vec::new();
            for (index, function) in model_plan(model, media)?.into_iter().enumerate() {
                if !functions.contains(&function) || (!*whole && seen.contains(&function)) {
                    continue;
                }
                bind_meta_partition(&context, model, partitionings, &function)?;
                let index = u32::try_from(index).unwrap_or(u32::MAX);
                // A call starts from an empty region and input cursor, as a serving call does:
                // the peaks are one call's, not the calls' sum.
                context.reset();
                model.call_media(&lent(&contexts, &pages, &held, media, (&function, index)))?;
                seen.push(function);
            }
        }
    }
    let keys = context
        .take_launches()
        .into_iter()
        .map(|record| record.key_only())
        .collect();
    let measured = Measured {
        peak: context.peak(),
        buffers,
        inputs: context.input_peak(),
        state: Captures::of(
            model,
            functions,
            &records
                .iter()
                .map(|(media, _)| Arc::clone(media))
                .collect::<Vec<_>>(),
        )?
        .bytes(),
    };
    let deferred = context.take_deferred_symmetric();
    Ok((keys, measured, deferred))
}

fn bind_meta_partition(
    context: &ops::Context,
    model: &PackageModel,
    partitionings: &BTreeMap<String, Partitioning>,
    function: &str,
) -> Result<()> {
    match partitionings.get(function) {
        Some(partitioning) => {
            let splits = partitioning
                .members
                .iter()
                .map(ops::Member::split)
                .collect();
            context
                .set_axes(splits)
                .map_err(|error| Error::Invariant(format!("binding {function}'s axes: {error}")))?;
            model.partition(Some(partitioning.axes.clone()));
        }
        None => model.partition(None),
    }
    Ok(())
}

/// Plans the rank's media calls on its device at its load, before the division of the GPU's
/// quota and with no capture of the process open: background work (`background`), which grows
/// the planning region and releases it.
pub(super) fn plan_load(
    background: &platform::Background,
    model: &Arc<PackageModel>,
    (functions, captures): (&[String], &Captures),
    partitionings: &BTreeMap<String, Partitioning>,
    records: &[(Arc<Media>, bool)],
    (stream, kernels, values): (Stream, &Arc<ops::Generation>, u64),
) -> Result<MediaPlan> {
    let began = std::time::Instant::now();
    let sync_stream = stream.clone();
    let graphs = Graphs::load_planning(
        background,
        stream,
        Arc::clone(kernels),
        0,
        &crate::runner::graphs::Profiles::of_values(values),
        None,
    )?;
    let walk = MediaWalk {
        model: Arc::clone(model),
        graphs,
        call: RefCell::new(None),
    };
    let mut plan = MediaPlan::default();

    // The request's buffers, the pages and the captured state are a meta context's: a walk
    // reads none of their memory, and serving allocates them apart from a call's activations.
    let contexts = model.contexts();
    let meta = ops::Context::meta(Some(
        ops::allocator::ALIGNMENT..ops::allocator::ALIGNMENT + u64::MAX / 4,
    ));
    let (pages, state) = {
        let _guard = meta.enter();
        (meta_pages(&contexts)?, captures.allocate_state(None)?)
    };

    plan_eager_calls(
        background,
        &walk,
        (&meta, &contexts, &pages),
        (functions, partitionings),
        records,
        kernels,
        &mut plan,
    )?;
    plan_captured_buckets(
        background,
        &walk,
        (&contexts, &state),
        (captures, partitionings),
        kernels,
        &mut plan,
    )?;

    plan.region = walk
        .graphs
        .planning_held()
        .map_or(0, |region| region.bytes());
    // Wait for every stream-ordered planning operation before dropping the walk and flushing
    // deferred CUDA frees so the media planning region is released before quota division.
    sync_stream.synchronize()?;
    drop(walk);
    platform::reclaim::flush(background)?;
    plan.walk = began.elapsed();
    Ok(plan)
}

fn plan_eager_calls(
    background: &platform::Background,
    walk: &MediaWalk,
    (meta, contexts, pages): (&ops::Context, &[ContextLayout], &[Option<Tensor>]),
    (functions, partitionings): (&[String], &BTreeMap<String, Partitioning>),
    records: &[(Arc<Media>, bool)],
    kernels: &Arc<ops::Generation>,
    plan: &mut MediaPlan,
) -> Result<()> {
    for (media, whole) in records {
        let held = {
            let _guard = meta.enter();
            allocate(&walk.model, media, None)?
        };
        let mut seen: Vec<String> = Vec::new();
        for (index, function) in model_plan(&walk.model, media)?.into_iter().enumerate() {
            if !functions.contains(&function) || (!*whole && seen.contains(&function)) {
                continue;
            }
            bind_partition(partitionings, &walk.graphs, &walk.model, &function)?;
            let index = u32::try_from(index).unwrap_or(u32::MAX);
            let call = lent(contexts, pages, &held, media, (&function, index));
            plan.add(walk.plan(background, &media_bucket(&function, media), call, kernels)?);
            plan.calls += 1;
            seen.push(function);
        }
    }
    Ok(())
}

fn plan_captured_buckets(
    background: &platform::Background,
    walk: &MediaWalk,
    (contexts, state): (&[ContextLayout], &[Option<Tensor>]),
    (captures, partitionings): (&Captures, &BTreeMap<String, Partitioning>),
    kernels: &Arc<ops::Generation>,
    plan: &mut MediaPlan,
) -> Result<()> {
    for (bucket, media, index) in captures.planned() {
        bind_partition(partitionings, &walk.graphs, &walk.model, &bucket.function)?;
        let make_call = || {
            captured_call(
                &walk.model,
                (contexts, state),
                &bucket.function,
                (Arc::clone(&media), index),
            )
        };
        let profiled = make_call().and_then(|media_call| {
            *walk.call.borrow_mut() = Some(media_call);
            let result = walk
                .graphs
                .profile_buckets(walk, std::slice::from_ref(&bucket));
            *walk.call.borrow_mut() = None;
            result
        });
        if let Err(error) = profiled {
            tracing::warn!(
                %bucket,
                %error,
                "a media call's bucket cannot run over captured state alone; leaving it eager"
            );
            plan.refused.insert(bucket);
            continue;
        }
        let first = walk.graphs.first_uses(&bucket, None, kernels, &plan.used)?;
        let cost = walk.plan(background, &bucket, make_call()?, kernels)?;
        plan.add(cost);
        let reached = cost.reached;
        tracing::info!(
            %bucket,
            first_uses = first.len(),
            reached,
            "the media rank's load planned a captured bucket"
        );
        for kernel in &first {
            plan.used
                .insert(Arc::as_ptr(kernel) as usize, Arc::downgrade(kernel));
        }
        plan.buckets += 1;
    }
    Ok(())
}

/// Which of `records` the profile computes whole: the first of each plan, normalized to its
/// size and kind.
pub(super) fn whole_plans(records: &[Arc<Media>]) -> Vec<(Arc<Media>, bool)> {
    let mut planned: Vec<Media> = Vec::new();
    records
        .iter()
        .map(|media| {
            let plan = Media {
                capacity: hlse::request::Capacity {
                    text_rows: 0,
                    ..media.capacity
                },
                frames: 0,
                units: 0,
                ..Media::clone(media)
            };
            let whole = !planned.contains(&plan);
            if whole {
                planned.push(plan);
            }
            (Arc::clone(media), whole)
        })
        .collect()
}
