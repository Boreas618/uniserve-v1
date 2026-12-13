//! The media runner: what serves the calls of a media request (a diffusion pipeline's, such as
//! MiniMax-H3's) on a rank of a model whose contexts are no attention layer's keys and values.
//!
//! Responsibilities are decomposed along real lifecycle and ownership boundaries:
//! - [`slots`]: per-slot request workspace allocations, condition decoding, and buffer-flow progress;
//! - [`topology`]: multi-rank partitioning, unit placement, dealt-round scheduling, and NCCL buffer moves;
//! - [`captures`]: captured-state allocations, CUDA graph capture/replay state, and launch barriers;
//! - [`encode`]: background H.264/AAC frame encoding and MP4 container muxing;
//! - [`plan`]: startup/load-time meta profiling and planning walks.

mod captures;
mod encode;
mod plan;
mod slots;
mod topology;

use std::collections::{BTreeMap, HashMap};
use std::sync::{Arc, Mutex};

use hlse::request::Media;
use platform::{Completed, Event, Pending, Point, Stream};
use service::lock;
use tensor::Tensor;

pub(crate) use captures::{Captures, Measured, media_bucket};
use captures::{MediaCaptures, live_pages};
use encode::MediaEncoder;
pub(crate) use plan::MediaPlan;
use slots::{Held, RequestSlots, lent};
use topology::RankTopology;

use super::buckets::Bucket;
use super::graphs::{Graphs, LaunchPermit, StepExecution};
use super::{Forward, HostForward, Runner, performed};
use crate::batch::{BatchId, BatchOutput, MediaRow, ScheduleOutput};
use crate::error::{Error, Result};
use crate::package::PackageModel;
use crate::package::processor::{Modules, Processors};
use crate::process::topology::ranks::{Partitioning, Placement};
use crate::storage::pool::{KvStorage, PageTable};

/// A started call: its row, what its landing found and the rows of the request's buffers it
/// finishes.
type Started = (MediaRow, Arc<Landed>, Vec<(String, u32, u32)>);

/// What a started call's landing found: `None` until the device completed the call, then the
/// wait's outcome.
type Landed = Mutex<Option<std::result::Result<Event<Completed>, String>>>;

/// A started call to land: the event behind its last copy, where its outcome goes, and what wakes
/// the worker once it is there.
struct Landing {
    point: Point,
    landed: Arc<Landed>,
    resume: crate::error::Waker,
}

impl Landing {
    fn land(self) {
        let pending = Event::pending((), Vec::new(), vec![self.point]);
        let outcome = pending.wait().map_err(|error| error.to_string());
        *lock(&self.landed) = Some(outcome);
        (self.resume)();
    }
}

/// Async landing thread and in-flight call tracking for captured media calls.
#[derive(Default)]
struct AsyncFlight {
    lander: Option<super::Lander<Landing>>,
    started: HashMap<BatchId, Started>,
}

impl AsyncFlight {
    fn ensure_lander(&mut self) -> Result<()> {
        if self.lander.is_none() {
            self.lander = Some(super::Lander::spawn(
                "media-lander",
                "starting a media runner's lander",
                Landing::land,
            )?);
        }
        Ok(())
    }

    fn submit(
        &mut self,
        batch: BatchId,
        row: &MediaRow,
        finished: Vec<(String, u32, u32)>,
        point: Point,
        resume: crate::error::Waker,
    ) -> Result<()> {
        let landed = Arc::new(Landed::default());
        let landing = Landing {
            point,
            landed: Arc::clone(&landed),
            resume,
        };
        let submitted = match &self.lander {
            Some(lander) => lander.submit(landing),
            None => Err(Box::new(landing)),
        };
        if submitted.is_err() {
            return Err(Error::State("the media runner's lander has stopped"));
        }
        self.started.insert(batch, (row.clone(), landed, finished));
        Ok(())
    }

    fn take(&mut self, batch: BatchId) -> Option<Started> {
        self.started.remove(&batch)
    }
}

/// The rank's runner of media calls (module documentation).
pub(crate) struct MediaRunner {
    model: Arc<PackageModel>,
    /// Every function the model's blocks compute: a batch of a call runs on every rank of the
    /// request's group.
    functions: Vec<String>,
    graphs: Graphs,
    stream: Option<Stream>,
    /// The bytes of host values one call copies to the device ([`Measured::inputs`]), staged
    /// through a page-locked buffer of the call's.
    staging: usize,
    /// The most bytes one request's buffers and prompt take ([`Measured::buffers`]): what one
    /// copy between a request's buffer and the host stages at most, which a step makes one at a
    /// time through the rank's page-locked reservation ([`MediaRunner::host_staging`]).
    request: u64,
    cache: Arc<Mutex<KvStorage>>,
    topology: RankTopology,
    slots: RequestSlots,
    encoder: MediaEncoder,
    captures: MediaCaptures,
    flight: AsyncFlight,
    /// Single-row calls executed synchronously during `start_call` when collective consensus
    /// downgraded a captured multi-rank step from `GraphLaunch` to `Eager`, consumed by the
    /// immediately following `execute` without repeating `turn` or re-entering `LaunchBarrier`.
    eager_completed: HashMap<BatchId, crate::batch::CallOutput>,
}

impl MediaRunner {
    /// The runner of `model`'s calls of `functions`, decomposing storage, topology, capture, and
    /// encoding state across dedicated domain owners.
    ///
    /// # Errors
    ///
    /// When the captured state cannot be allocated.
    #[expect(
        clippy::too_many_arguments,
        reason = "signature is shared with process::topology::ranks::open across Phase D slices"
    )]
    pub(crate) fn new(
        model: Arc<PackageModel>,
        (functions, captures): (Vec<String>, Captures),
        (graphs, buffers, (staging, request)): (Graphs, Option<ops::Context>, (u64, u64)),
        stream: Option<Stream>,
        cache: Arc<Mutex<KvStorage>>,
        partitionings: BTreeMap<String, Partitioning>,
        (processors, modules): (Arc<Processors>, Modules),
        (group, position, placements): (
            Option<Arc<ops::Group>>,
            usize,
            BTreeMap<String, Placement>,
        ),
    ) -> Result<Self> {
        let contexts = model.contexts();
        // The captured state lies first in the region every slot's buffers are allocated in, and
        // lives as long as the runner: a graph addresses it.
        let captures = MediaCaptures::new(captures, buffers.as_ref(), stream.as_ref())?;
        Ok(Self {
            model,
            functions,
            graphs,
            stream,
            staging: usize::try_from(staging).unwrap_or(usize::MAX),
            request,
            cache,
            topology: RankTopology::new(partitionings, group, position, placements),
            slots: RequestSlots::new(buffers, contexts),
            encoder: MediaEncoder::new(processors, modules),
            captures,
            flight: AsyncFlight::default(),
            eager_completed: HashMap::new(),
        })
    }

    /// Every model-parallel `Placement::Every` function on this rank with a device stream,
    /// whether captured (such as `denoise`) or eager-only (such as `encode`). Each multi-rank
    /// function gets a dedicated [`super::graphs::LaunchBarrier`] so every local rank completes
    /// pre-step `driver_gate` work (such as page-locked staging allocation) and unanimously agrees
    /// on replay vs eager execution before acquiring `GroupHold` and entering collectives.
    pub(crate) fn collective_every_functions(&self) -> Vec<String> {
        if self.stream.is_none() {
            return Vec::new();
        }
        self.topology.every_functions(|_| true)
    }

    /// Attaches a local collective launch barrier for `function`'s captured multi-rank replays
    /// and registers it on the runner's [`Graphs`] so aborts and worker shutdown always reach it.
    pub(crate) fn set_function_launch_barrier(
        &mut self,
        function: String,
        barrier: Arc<super::graphs::LaunchBarrier>,
    ) {
        self.graphs.register_launch_barrier(Arc::clone(&barrier));
        self.captures.set_launch_barrier(function, barrier);
    }

    /// Meta-device profiling pass measuring kernel keys, peak activations, and slot buffer bytes.
    pub(crate) fn profile(
        model: &PackageModel,
        functions: &[String],
        partitionings: &BTreeMap<String, Partitioning>,
        records: &[(Arc<Media>, bool)],
    ) -> Result<(
        std::collections::BTreeSet<ops::LaunchRecord>,
        Measured,
        Vec<ops::collective::DeferredSymmetric>,
    )> {
        plan::profile(model, functions, partitionings, records)
    }

    /// Device load-planning pass walking eager calls and captured buckets before quota division:
    /// background work of the rank's load (`background`).
    pub(crate) fn plan_load(
        background: &platform::Background,
        model: &Arc<PackageModel>,
        (functions, captures): (&[String], &Captures),
        partitionings: &BTreeMap<String, Partitioning>,
        records: &[(Arc<Media>, bool)],
        (stream, kernels, values): (Stream, &Arc<ops::Generation>, u64),
    ) -> Result<MediaPlan> {
        plan::plan_load(
            background,
            model,
            (functions, captures),
            partitionings,
            records,
            (stream, kernels, values),
        )
    }

    /// Adopts native first-uses and refused buckets discovered during [`MediaRunner::plan_load`].
    pub(crate) fn hold_planned(&mut self, plan: MediaPlan) {
        self.captures.hold_planned(plan.used, plan.refused);
    }

    /// Marks which records should run every call in their plan during profiling/planning.
    pub(crate) fn whole_plans(records: &[Arc<Media>]) -> Vec<(Arc<Media>, bool)> {
        plan::whole_plans(records)
    }

    fn synchronize(&self) -> Result<()> {
        if let Some(stream) = &self.stream {
            stream.synchronize()?;
        }
        Ok(())
    }

    fn behind(&self) -> Result<Event<Pending>> {
        let points = match &self.stream {
            Some(stream) => vec![Point::record(stream)?],
            None => Vec::new(),
        };
        Ok(Event::pending((), Vec::new(), points))
    }

    /// Computes `row`'s call of `function` and returns its output.
    fn call(
        &mut self,
        batch_id: Option<u64>,
        function: &str,
        row: &MediaRow,
        outer_permit: Option<&LaunchPermit>,
    ) -> Result<crate::batch::CallOutput> {
        let (media, computing) = self.turn(function, row)?;
        self.compute_round(function, row, &media)?;
        if self.slots.take_ahead(row.slot, row.call) {
            return self.ended(row, &computing);
        }
        if !computing.contains(&self.topology.position()) {
            return Ok(passed());
        }

        self.compute(batch_id, function, row, &media, &computing, outer_permit)?;
        self.ended(row, &computing)
    }

    /// Computes `row`'s call of `function` on this rank from its graph or eagerly, then starts
    /// background encoding of any finished frames.
    fn compute(
        &mut self,
        batch_id: Option<u64>,
        function: &str,
        row: &MediaRow,
        media: &Arc<Media>,
        computing: &[usize],
        outer_permit: Option<&LaunchPermit>,
    ) -> Result<()> {
        self.topology
            .partition(&self.graphs, &self.model, function)?;
        let pages = {
            let cache = lock(&self.cache);
            live_pages(&cache, self.slots.contexts(), row.slot)?
        };
        self.slots
            .ensure_held(&self.model, row, media, self.stream.as_ref())?;
        let held = self.slots.held(row.slot).ok_or(Error::Invariant(
            "the slot's buffers were just allocated".into(),
        ))?;
        let captured = self.captures.captures(function);
        let bucket = media_bucket(function, media);
        let can_replay =
            outer_permit.is_none() && captured && self.replays(&bucket, (media, row.call))?;
        // Issue the local inward state copy (`lent -> captures.state`) BEFORE acquiring the
        // collective `LaunchPermit` (`GroupHold(GraphSubmit)` = `GATE Side A`). Under pipelined
        // media replay (`queue_depth >= 2`), `cuMemcpyAsync` can stall in the stream pushbuffer
        // for a full GPU step (~1.1 s on H3); running it outside `GATE Side A` prevents starving
        // concurrent epoch-2 `plan_load` (`run_plan_gated` / `PlanningRegion::grow`). If
        // consensus downgrades to `Eager`, the copy into unused `captures.state` is harmless and
        // stream-ordered strictly ahead of eager `model.call_media`.
        let staged = if can_replay {
            Some(self.stage_captured_state((&pages, held), media)?)
        } else {
            None
        };
        let barrier = (outer_permit.is_none() && computing.len() > 1)
            .then(|| self.captures.launch_barrier(function))
            .flatten();
        let requested = if can_replay {
            StepExecution::GraphLaunch
        } else {
            StepExecution::Eager
        };
        let (step_permit, resolved) = match (batch_id, barrier) {
            (Some(step_id), Some(barrier)) => {
                let _ = self.graphs.take_align_step();
                let (permit, mode) = barrier.enter_consensus(step_id, requested)?;
                (Some(permit), mode)
            }
            _ => (None, requested),
        };
        let replayed = resolved == StepExecution::GraphLaunch;
        let finished = if replayed {
            let staged = staged.ok_or(Error::Invariant(
                "captured state copies were staged before GraphLaunch consensus".into(),
            ))?;
            if let Err(error) = self.finish_staged_replay(&bucket, staged, step_permit) {
                if batch_id.is_some() {
                    self.graphs.abort_pending_launch(batch_id);
                }
                return Err(error);
            }
            self.captures.take_finishing()
        } else {
            drop(staged);
            if can_replay {
                self.graphs.clear_prepared();
            }
            let call = lent(
                self.slots.contexts(),
                &pages,
                held,
                media,
                (function, row.call),
            );
            let permit_ref = step_permit.as_ref().or(outer_permit);
            let finished = self.graphs.run_eager_with_permit(
                self.model.packages(),
                self.staging,
                permit_ref,
                || self.model.call_media(&call),
            )?;
            drop(step_permit);
            finished
        };
        self.synchronize()?;
        self.encode_finished(row, computing, &finished)?;

        // A step captures nothing: a capture is background work. A bucket whose graph is stale
        // under the serving generation is captured again by the worker's background work
        // (`Runner::warm`), and its calls run eagerly until then.
        if captured && !replayed && self.captures.is_stale(&bucket, self.graphs.generation()) {
            self.captures.want(&bucket);
        }
        Ok(())
    }

    fn compute_round(&mut self, function: &str, row: &MediaRow, media: &Arc<Media>) -> Result<()> {
        let Some(progress) = self.slots.progress(row.slot) else {
            return Ok(());
        };
        let calls = self.topology.round_calls(function, row, progress);
        for (call, named) in calls {
            let ahead = MediaRow {
                call,
                ..row.clone()
            };
            let computing = [self.topology.position()];
            self.compute(None, &named, &ahead, media, &computing, None)?;
            self.slots.mark_ahead(row.slot, call);
        }
        Ok(())
    }

    fn turn(&mut self, function: &str, row: &MediaRow) -> Result<(Arc<Media>, Vec<usize>)> {
        self.slots.keep_conditions(row);
        let media = row.record.clone().ok_or_else(|| {
            Error::Invalid(format!(
                "a call of `{function}` of request {} states no media record",
                row.request.0
            ))
        })?;
        // Mark this request shape's captured `at_first_replay` buckets wanted on the earliest
        // call (e.g. `encode`), so background instantiation overlaps pre-denoise calls instead of
        // waiting until `denoise` step 0. Calls no driver.
        self.want_captured_buckets(&media);
        // A block placed on other ranks of this worker group still has a placement entry here
        // (and non-computing ranks skip after buffer exchange in `call`). No placement entry means
        // no rank in the worker group runs `function` at all, so refuse explicitly rather than
        // returning a silent zero-work pass.
        if !self.topology.has_placement(function) {
            return Err(Error::Unsupported(format!(
                "function `{function}` is not placed in this worker group (request {})",
                row.request.0
            )));
        }
        let deals = self.topology.deals();
        let unit = {
            let progress = self
                .slots
                .ensure_progress(&self.model, deals, row, &media)?;
            progress.units.get(row.call as usize).copied().flatten()
        };
        let computing = self.topology.computing(function, unit);
        if self.topology.has_group() {
            let progress = self
                .slots
                .progress_mut(row.slot)
                .ok_or(Error::Invariant("a call's turn tracks its request".into()))?;
            let moves = self
                .topology
                .plan_moves(function, row, progress, &computing)?;
            if !moves.is_empty() {
                let held =
                    self.slots
                        .ensure_held(&self.model, row, &media, self.stream.as_ref())?;
                self.topology
                    .exchange_buffers(&moves, held, self.stream.as_ref())?;
            }
        }
        self.slots.note_writes(function, row, &computing);
        Ok((media, computing))
    }

    /// Marks every ready `at_first_replay` captured bucket matching `media`'s shape as wanted so
    /// the worker's background renewal thread instantiates it before the request reaches its
    /// captured calls. Pure in-memory state update; calls no driver.
    fn want_captured_buckets(&self, media: &Media) {
        let serving = self.graphs.generation();
        for function in self.captures.captured_functions() {
            let bucket = media_bucket(function, media);
            if self.captures.is_ready(&bucket, serving) {
                self.graphs.want_bucket(&bucket);
            }
        }
    }

    fn encode_finished(
        &mut self,
        row: &MediaRow,
        computing: &[usize],
        finished: &[(String, u32, u32)],
    ) -> Result<()> {
        if computing.first() != Some(&self.topology.position()) {
            return Ok(());
        }
        let Some(held) = self.slots.held(row.slot) else {
            return Ok(());
        };
        self.encoder
            .encode_finished(self.stream.as_ref(), row, held, finished)
    }

    fn ended(&mut self, row: &MediaRow, computing: &[usize]) -> Result<crate::batch::CallOutput> {
        let mut output = passed();
        if row.call + 1 == row.calls
            && computing.first() == Some(&self.topology.position())
            && let Some(held) = self.slots.held(row.slot)
        {
            output.media_output = self.encoder.mux(self.stream.as_ref(), row, held)?;
        }
        Ok(output)
    }

    fn start_call(
        &mut self,
        (batch, function): (BatchId, &str),
        row: &MediaRow,
        resume: crate::error::Waker,
    ) -> Result<bool> {
        if !self.topology.is_every_member(function)
            || !self.captures.captures(function)
            || self.stream.is_none()
        {
            return Ok(false);
        }
        let Some(media) = row.record.clone() else {
            return Ok(false);
        };
        let barrier = self.captures.launch_barrier(function);
        let outcome = self.start_captured((batch, function), row, &media, barrier, resume);
        if outcome.is_err() {
            self.graphs.abort_pending_launch(Some(batch.0));
        }
        outcome
    }

    fn start_captured(
        &mut self,
        (batch, function): (BatchId, &str),
        row: &MediaRow,
        media: &Arc<Media>,
        barrier: Option<Arc<super::graphs::LaunchBarrier>>,
        resume: crate::error::Waker,
    ) -> Result<bool> {
        if let Some(barrier) = &barrier {
            self.graphs.set_launch_barrier(Arc::clone(barrier));
            self.graphs.set_align_step(batch.0);
        } else {
            self.graphs.clear_launch_barrier();
        }
        let bucket = media_bucket(function, media);
        self.topology
            .partition(&self.graphs, &self.model, function)?;
        self.flight.ensure_lander()?;

        let (media, computing) = self.turn(function, row)?;
        let pages = {
            let cache = lock(&self.cache);
            live_pages(&cache, self.slots.contexts(), row.slot)?
        };
        self.slots
            .ensure_held(&self.model, row, &media, self.stream.as_ref())?;
        if self.slots.held(row.slot).is_none() {
            return Err(Error::Invariant(
                "the slot's buffers were just allocated".into(),
            ));
        }
        let can_replay = self.replays(&bucket, (&media, row.call))?;
        // Stage local inward state copies (`lent -> captures.state`) BEFORE `enter_consensus` so
        // stream pushbuffer stalls in `cuMemcpyAsync` never hold `GroupHold(GraphSubmit)` (`GATE
        // Side A`) across a GPU step and starve concurrent epoch-2 planning/loading.
        let staged = if can_replay {
            let held = self.slots.held(row.slot).ok_or(Error::Invariant(
                "the slot's buffers were just allocated".into(),
            ))?;
            Some(self.stage_captured_state((&pages, held), &media)?)
        } else {
            None
        };

        let requested = if can_replay {
            StepExecution::GraphLaunch
        } else {
            StepExecution::Eager
        };
        let (permit, resolved) = match barrier {
            Some(barrier) => {
                let _ = self.graphs.take_align_step();
                let (permit, mode) = barrier.enter_consensus(batch.0, requested)?;
                (Some(permit), mode)
            }
            None => (None, requested),
        };

        if resolved == StepExecution::Eager {
            drop(staged);
            if can_replay {
                self.graphs.clear_prepared();
            }
            let call = self
                .finish_consensus_eager(
                    &bucket,
                    (function, row),
                    &pages,
                    (&media, &computing),
                    permit,
                )
                .or_else(|error| {
                    tracing::warn!(
                        request = row.request.0,
                        function = %function,
                        %error,
                        "a media call failed on this rank"
                    );
                    Ok::<_, Error>(super::refused(format!(
                        "the call of `{function}` of request {} failed: {error}",
                        row.request.0
                    )))
                })?;
            self.eager_completed.insert(batch, call);
            return Ok(false);
        }

        let staged = staged.ok_or(Error::Invariant(
            "captured state copies were staged before GraphLaunch consensus".into(),
        ))?;
        self.finish_staged_replay(&bucket, staged, permit)?;
        let finished = self.captures.take_finishing();

        let stream = self
            .stream
            .as_ref()
            .ok_or(Error::State("a runner that holds no device starts no call"))?;
        let point = match Point::record(stream) {
            Ok(point) => point,
            Err(error) => {
                self.synchronize()?;
                return Err(error.into());
            }
        };
        if let Err(error) = self.flight.submit(batch, row, finished, point, resume) {
            self.synchronize()?;
            return Err(error);
        }
        Ok(true)
    }

    /// Runs a captured multi-rank call synchronously under the consensus `Eager` [`LaunchPermit`]
    /// when any peer rank voted eager (for example while its background executable instantiation
    /// is still in flight), releasing `permit` before stream synchronization.
    fn finish_consensus_eager(
        &mut self,
        bucket: &Bucket,
        (function, row): (&str, &MediaRow),
        pages: &[Option<Tensor>],
        (media, computing): (&Arc<Media>, &[usize]),
        permit: Option<LaunchPermit>,
    ) -> Result<crate::batch::CallOutput> {
        let held = self.slots.held(row.slot).ok_or(Error::Invariant(
            "the slot's buffers were just allocated".into(),
        ))?;
        let call = lent(
            self.slots.contexts(),
            pages,
            held,
            media,
            (function, row.call),
        );
        let finished = self.graphs.run_eager_with_permit(
            self.model.packages(),
            self.staging,
            permit.as_ref(),
            || self.model.call_media(&call),
        )?;
        drop(permit);
        self.synchronize()?;
        self.encode_finished(row, computing, &finished)?;
        if self.captures.is_stale(bucket, self.graphs.generation()) {
            self.captures.want(bucket);
        }
        self.ended(row, computing)
    }

    /// Captures every planned bucket not captured yet, and again every bucket a step wanted
    /// whose graph is stale under the serving generation ([`MediaCaptures::want`]): background
    /// work, as every capture is.
    fn warm_buckets(&mut self, background: &platform::Background) -> Result<()> {
        let serving = self.graphs.generation();
        for (bucket, media, index) in self.captures.planned() {
            if self.captures.is_refused(&bucket) || self.captures.is_captured(&bucket) {
                continue;
            }
            if let Err(error) = self.capture(background, &bucket, (&media, index), false) {
                tracing::warn!(%bucket, %error, "a media call's bucket was not captured");
                self.captures.mark_refused(bucket);
            }
        }
        for (bucket, media, index) in self.captures.stale_wanted(serving) {
            if let Err(error) = self.capture(background, &bucket, (&media, index), true) {
                tracing::warn!(%bucket, %error, "a media call's bucket was not captured again");
                self.captures.mark_refused(bucket);
            }
        }
        Ok(())
    }

    fn capture(
        &mut self,
        background: &platform::Background,
        bucket: &Bucket,
        (media, index): (&Arc<Media>, u32),
        warmed: bool,
    ) -> Result<()> {
        self.topology
            .partition(&self.graphs, &self.model, &bucket.function)?;
        self.captures.set_current(Some((Arc::clone(media), index)));
        let captured = self.capture_current(background, bucket, warmed);
        self.captures.set_current(None);
        let number = captured?;
        self.captures.mark_captured(bucket.clone(), number);
        Ok(())
    }

    fn capture_current(
        &mut self,
        background: &platform::Background,
        bucket: &Bucket,
        warmed: bool,
    ) -> Result<u64> {
        let kernels = self.graphs.kernels();
        self.graphs
            .profile_buckets(&*self, std::slice::from_ref(bucket))?;
        self.captures
            .record_first_uses(&self.graphs, bucket, &kernels, warmed)?;

        let graph = self.graphs.capture(background, &*self, bucket, &kernels)?;
        let costs = graph.costs();
        self.graphs
            .install_at_first_replay(bucket, kernels.number(), graph)?;
        tracing::info!(
            %bucket,
            generation = kernels.number(),
            capture_ms = costs.capture.as_secs_f64() * 1e3,
            kernel_nodes = costs.kernel_nodes,
            segments = costs.segments,
            "a media call's bucket was captured"
        );
        Ok(kernels.number())
    }

    fn replays(&self, bucket: &Bucket, (media, index): (&Arc<Media>, u32)) -> Result<bool> {
        if !self.captures.is_ready(bucket, self.graphs.generation()) {
            return Ok(false);
        }
        // A step replays only a current executable: one the background has not instantiated yet
        // is wanted now, and the call runs eagerly until it is installed.
        if !self.graphs.is_current(bucket) {
            return Ok(false);
        }
        self.captures.set_current(Some((Arc::clone(media), index)));
        let prepared = self.graphs.prepare_matching(self, bucket);
        self.captures.set_current(None);
        if !prepared? {
            tracing::debug!(%bucket, "a media call launches otherwise than its bucket's graph");
            return Ok(false);
        }
        Ok(true)
    }

    /// Copies the request's live state into the fixed captured-state buffers on `self.stream`
    /// before entering `LaunchBarrier::enter_consensus`, returning the inward recording event and
    /// the matching outward copy descriptors.
    ///
    /// Keeping `super::issue(&inward, ...)` outside `GroupHold(GraphSubmit)` ensures pushbuffer
    /// backpressure inside `cuMemcpyAsync` never holds `GATE Side A` across an entire GPU step.
    fn stage_captured_state(
        &self,
        (pages, held): (&[Option<Tensor>], &Held),
        media: &Media,
    ) -> Result<(Option<Event<platform::Recording>>, Vec<super::DeviceCopy>)> {
        let inward = self.captures.state_copies(
            self.slots.contexts(),
            pages,
            held,
            media,
            self.stream.is_some(),
        )?;
        let outward: Vec<super::DeviceCopy> = inward
            .iter()
            .map(|(slot, state)| (state.clone(), slot.clone()))
            .collect();
        let copied_in = super::issue(&inward, self.stream.as_ref())?;
        Ok((copied_in, outward))
    }

    /// Launches the captured graph under `permit` (releasing `permit` immediately after
    /// `cuGraphLaunch` inside `Graphs::replay_with_permit`), then issues the outward state copies
    /// outside `GATE Side A`.
    fn finish_staged_replay(
        &self,
        bucket: &Bucket,
        (copied_in, outward): (Option<Event<platform::Recording>>, Vec<super::DeviceCopy>),
        permit: Option<LaunchPermit>,
    ) -> Result<()> {
        self.graphs.replay_with_permit(bucket, permit)?;
        let copied_out = super::issue(&outward, self.stream.as_ref())?;
        drop((copied_in, copied_out));
        Ok(())
    }
}

/// The output of a call this rank passes or computed: performed, its one position committed.
fn passed() -> crate::batch::CallOutput {
    let mut output = performed();
    output.committed = 1;
    output
}

impl Forward for MediaRunner {
    fn buckets(&self) -> Vec<Bucket> {
        Vec::new()
    }

    fn forward(&self, bucket: &Bucket) -> Result<Vec<Tensor>> {
        let call = self
            .captures
            .computed_call(&self.model, self.slots.contexts(), bucket)?;
        self.captures.set_finishing(self.model.call_media(&call)?);
        Ok(Vec::new())
    }

    fn idle_inputs(&self, _bucket: &Bucket, _columns: &mut [u8]) -> Result<()> {
        Ok(())
    }

    fn graphs(&self) -> &Graphs {
        &self.graphs
    }

    fn packages(&self) -> std::sync::Arc<dyn ops::Packages> {
        self.model.packages()
    }
}

impl Runner for MediaRunner {
    fn functions(&self) -> &[String] {
        &self.functions
    }

    fn capturer(&self, graphs: Graphs) -> Result<Box<dyn Forward>> {
        Ok(Box::new(HostForward::new(
            graphs,
            self.model.clone_packages()?,
        )))
    }

    fn capture_pair(&self, capture: Graphs, planning: Graphs) -> Result<crate::runner::Pair> {
        let packages = self.model.clone_packages()?;
        Ok((
            Box::new(HostForward::new(capture, Arc::clone(&packages))),
            Box::new(HostForward::new(planning, packages)),
        ))
    }

    fn warm(&mut self, background: &platform::Background) -> Result<()> {
        self.warm_buckets(background)
    }

    fn wants_warm(&self) -> bool {
        self.captures.wants_capture(self.graphs.generation())
    }

    /// A call's eager staging or extra input slot ([`Graphs::host_staging`]), and one copy of a
    /// request's buffer or prompt to or from the host (aligned to the slab alignment), which
    /// completes before the next starts.
    fn host_staging(&self) -> u64 {
        let staging = u64::try_from(self.staging).unwrap_or(u64::MAX);
        let request = self
            .request
            .checked_next_multiple_of(ops::allocator::ALIGNMENT)
            .unwrap_or(u64::MAX);
        self.graphs.host_staging(staging).saturating_add(request)
    }

    fn first_replay_bucket(&self, batch: &ScheduleOutput) -> Option<Bucket> {
        if !batch.shape.is_media() || self.stream.is_none() {
            return None;
        }
        let [row] = batch.media.as_slice() else {
            return None;
        };
        let media = row.record.as_ref()?;
        if !self.captures.captures(&batch.function) {
            return None;
        }
        let bucket = media_bucket(&batch.function, media);
        if !self.captures.is_ready(&bucket, self.graphs.generation()) {
            return None;
        }
        self.graphs
            .needs_first_replay(&bucket, batch.kernels)
            .then_some(bucket)
    }

    fn prepare_inputs(&mut self, batch: &ScheduleOutput, _tables: &PageTable) -> Result<Bucket> {
        Err(Error::Unsupported(format!(
            "batch {} is a media call, which prepares inputs through MediaRunner::replays",
            batch.id.0
        )))
    }

    fn prepare_batch(&mut self, batch: &ScheduleOutput, _tables: &PageTable) -> Result<()> {
        if !batch.shape.is_media() {
            return Err(Error::Invalid(format!(
                "batch {} is a token step, which a media runner serves none of",
                batch.id.0
            )));
        }
        let function = batch.function.as_ref();
        if !batch.media.is_empty() && !self.topology.has_placement(function) {
            return Err(Error::Unsupported(format!(
                "batch {} calls `{function}`, which is not placed in this worker group",
                batch.id.0
            )));
        }
        let deals = self.topology.deals();
        for row in &batch.media {
            // Retain condition containers carried on a request's first call before any
            // `ensure_held` / `decode_conditions` runs, matching `MediaRunner::turn`.
            self.slots.keep_conditions(row);
            let media = row.record.as_ref().ok_or_else(|| {
                Error::Invalid(format!(
                    "a call of `{function}` of request {} states no media record",
                    row.request.0
                ))
            })?;
            let plan = {
                let progress = self.slots.ensure_progress(&self.model, deals, row, media)?;
                self.topology.row_preparation(function, row, progress)?
            };
            if !plan.participates() {
                continue;
            }
            if plan.computes_here {
                self.topology
                    .partition(&self.graphs, &self.model, function)?;
            }
            for (_, named) in &plan.round_calls {
                self.topology.partition(&self.graphs, &self.model, named)?;
            }
            if plan.computes_here || !plan.round_calls.is_empty() {
                let cache = lock(&self.cache);
                let _ = live_pages(&cache, self.slots.contexts(), row.slot)?;
            }
            let _ = self
                .slots
                .ensure_held(&self.model, row, media, self.stream.as_ref())?;
        }
        Ok(())
    }

    fn start(
        &mut self,
        batch: &Arc<ScheduleOutput>,
        _tables: &PageTable,
        resume: crate::error::Waker,
    ) -> Result<bool> {
        let [row] = batch.media.as_slice() else {
            return Ok(false);
        };
        if !batch.shape.is_media() {
            return Ok(false);
        }
        self.start_call((batch.id, &batch.function), row, resume)
            .inspect_err(|error| {
                tracing::warn!(
                    request = row.request.0,
                    function = %batch.function,
                    %error,
                    "a media call failed to start on this rank"
                );
            })
    }

    fn execute(
        &mut self,
        batch: &ScheduleOutput,
        _tables: &PageTable,
    ) -> Result<Event<Completed, BatchOutput>> {
        if let Some((row, landed, finished)) = self.flight.take(batch.id) {
            let end = lock(&landed)
                .take()
                .unwrap_or_else(|| Err("the call was ended before its landing".to_owned()))
                .map_err(|error| {
                    Error::Invariant(format!("the device failed the call: {error}"))
                })?;
            let computing = self.topology.computing(batch.function.as_ref(), None);
            let call = self
                .encode_finished(&row, &computing, &finished)
                .and_then(|()| self.ended(&row, &computing));
            let call = call.or_else(|error| {
                Ok::<_, Error>(super::refused(format!(
                    "the call of `{}` of request {} failed: {error}",
                    batch.function, row.request.0
                )))
            })?;
            return Ok(end.map(|()| BatchOutput {
                calls: vec![call],
                ..BatchOutput::default()
            }));
        }
        if let Some(call) = self.eager_completed.remove(&batch.id) {
            let end = self.behind()?.wait()?;
            return Ok(end.map(|()| BatchOutput {
                calls: vec![call],
                ..BatchOutput::default()
            }));
        }
        if !batch.shape.is_media() {
            return Err(Error::Invalid(format!(
                "batch {} is a token step, which a media runner serves none of",
                batch.id.0
            )));
        }
        let function = batch.function.clone();
        // Multi-row batches of a collective function rendezvous once across all local ranks
        // before running every row eagerly under the shared `GroupHold(Eager)`.
        let batch_barrier = (batch.media.len() > 1)
            .then(|| self.captures.launch_barrier(&function))
            .flatten();
        let outer_permit = match batch_barrier {
            Some(barrier) => {
                self.graphs.set_launch_barrier(Arc::clone(&barrier));
                self.graphs.set_align_step(batch.id.0);
                let _ = self.graphs.take_align_step();
                Some(barrier.enter_consensus(batch.id.0, StepExecution::Eager)?.0)
            }
            None => None,
        };
        let batch_id = (batch.media.len() == 1).then_some(batch.id.0);
        if let (Some(step_id), Some(barrier)) = (batch_id, self.captures.launch_barrier(&function))
        {
            self.graphs.set_launch_barrier(barrier);
            self.graphs.set_align_step(step_id);
        } else if outer_permit.is_none() {
            self.graphs.clear_launch_barrier();
        }
        let calls = batch
            .media
            .iter()
            .map(|row| {
                self.call(batch_id, &function, row, outer_permit.as_ref())
                    .or_else(|error| {
                        if batch_id.is_some() {
                            self.graphs.abort_pending_launch(batch_id);
                        }
                        tracing::warn!(
                            request = row.request.0,
                            function = %function,
                            %error,
                            "a media call failed on this rank"
                        );
                        Ok::<_, Error>(super::refused(format!(
                            "the call of `{function}` of request {} failed: {error}",
                            row.request.0
                        )))
                    })
            })
            .collect::<Result<_>>()?;
        drop(outer_permit);
        let end = self.behind()?.wait()?;
        Ok(end.map(|()| BatchOutput {
            calls,
            ..BatchOutput::default()
        }))
    }

    fn write_tables(&mut self, tables: &PageTable) -> Result<Event<Pending>> {
        for entry in tables.pending() {
            if entry.position == 0 && entry.pages.is_empty() {
                self.slots.evict(entry.slot);
                self.encoder.evict(entry.slot);
            }
        }
        lock(&self.cache).sync_tables(tables, self.stream.as_ref())?;
        self.behind()
    }

    fn move_pages(
        &mut self,
        moves: &[(storage::runtime::Page, storage::runtime::Page)],
    ) -> Result<Option<Event<Pending>>> {
        lock(&self.cache).move_pages(moves, self.stream.as_ref())
    }

    fn maps(&mut self, region: u8) -> bool {
        lock(&self.cache).holds(region)
    }

    fn copy(&mut self, copies: &[crate::storage::pool::BlockCopy]) -> crate::runner::CopyWork {
        let mut copied = Event::empty();
        let mut deferred = Vec::new();
        let issued = KvStorage::plan_block_copies(
            &self.cache,
            copies,
            self.stream.as_ref(),
            &mut copied,
            &mut deferred,
        );
        let mut pending = Event::pending(issued, Vec::new(), Vec::new());
        pending.join(copied);
        crate::runner::CopyWork { pending, deferred }
    }
}
