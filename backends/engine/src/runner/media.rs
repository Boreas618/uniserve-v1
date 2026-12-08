//! The media runner: what serves the calls of a media request (a diffusion pipeline's, such as
//! MiniMax-H3's) on a rank of a model whose contexts are no attention layer's keys and values.
//!
//! A media request's calls are its positions: the scheduler forms each call as a batch of the
//! one function the model named for it, one request a batch, whose row states the request's
//! record and the call's index among its calls ([`MediaRow::record`], [`MediaRow::call`]). The
//! runner computes the call eagerly on its stream, in the media region of the rank's graph pool
//! (its graphs' region), and returns once the device completed it.
//!
//! What a call is lent, from the model's declarations alone (`Model::contexts`,
//! `Model::workspace`):
//!
//! | Context or buffer | Lent as | Lives in |
//! | --- | --- | --- |
//! | An overwritten context (the latents) | its present half: the slot's live page of its field | the rank's arena, whose page the buffer pool placed |
//! | A context keyed by content (the prompt's features, the conditioning) | both halves, the past read-only: the request's rows of it | a buffer of the request's, the model's workspace of the context's name |
//! | Any other buffer the model's workspace states | by its name | the media region |
//! | The prompt's ids and their one offset pair | the batch's `ids` and `offsets` | the media region |
//!
//! The request's buffers are allocated zeroed at its first call on the rank and kept until
//! another request takes its slot or the arena gives its slot's live pages back; the media region
//! holds them for every slot beside one call's activations, which the rank's profile run measured
//! ([`MediaRunner::profile`]).
//!
//! ## Captured calls
//!
//! A function whose calls follow each other in a request's plan (a diffusion's denoising steps)
//! is served from CUDA graphs ([`Captures`]): one per request shape the deployment admits
//! ([`media_bucket`]), captured when the worker warms the runner up (`Runner::warm`). The rank's
//! load walks every call the rank computes and every bucket once under a planning context before
//! the division of the GPU's quota ([`MediaRunner::plan_load`]): the native kernels do their
//! first-use host work there, outside any capture, and the workspaces their plan entries state
//! join the media region the division sizes, so the warm-up only captures. In place of
//! the request's contexts, such a call is lent fixed tensors of the runner's at the start of the
//! media region (the captured state), so a graph reads and writes the same addresses for every
//! request; a replay copies the slot's contexts into them before the launch and back after it,
//! on the runner's stream. The call's host values (the step's levels, the layout's tables) are
//! computed again before each replay by the call's forward under a meta context
//! (`Graphs::prepare_inputs`), so they land where the graph reads them. A captured call is lent
//! its contexts alone: no other buffer of the request's and no prompt ids.
//!
//! A replayed call is started (`Runner::start`) rather than computed to its end: the runner
//! issues its copies and its graph on its stream and a lander thread of its own waits for the
//! device and wakes the worker, which meanwhile prepares the request's next call, whose host
//! values its forward computes while the device runs this one; the worker then ends the call
//! (`Runner::execute`). Every call of the runner issues on its one stream, so a later call reads
//! what an earlier one wrote, and a slot's buffers released meanwhile are reused only behind it.
//!
//! A captured forward issues its collectives inside its graph, so the started exchanges of a
//! sequence-parallel network run beside the computation they overlap, and a replay launches a
//! call's kernels with one launch. A bucket whose capture failed, and one whose graph an earlier
//! generation of kernels captured, is computed eagerly; the latter is captured again once an
//! eager call of it ran under the serving generation.
//!
//! ## Dealt units
//!
//! A block of units deals a request's units over its ranks (`crate::process::ranks::Placement`):
//! a call that states a unit (`hlse::model::Forward::unit`, a clip's gather and decode) runs
//! on the rank its unit is dealt to, and a call of the block that states none (a clip's splice)
//! on the block's first rank. When the group reaches the first call of a round of units, every
//! rank of the block computes its first unit of the round then, in plan order, and passes those
//! calls when their turn comes: the round's units compute on every rank at once, while the
//! request's calls still reach the ranks one at a time, in the group's order. What a join reads
//! of a unit reaches its rank through the buffer's flow, a send from the unit's rank posted in
//! the join's turn, behind the unit's computation on that rank's stream.
//!
//! After a request's last call, the rank that ran it holds the request's video and soundtrack in
//! the buffers `rgb` (`[frames, rows, columns, 3]` U8) and `pcm` (`[samples, 2]` I16): it reads
//! them and has the model's processor mux them (`Processor::mux`), and the call's output carries
//! the container ([`CallOutput::media_output`](crate::batch::CallOutput::media_output)). The frames each call finishes, and the
//! soundtrack once the first of them are, encode on threads of their own while the later calls
//! run ([`MediaRunner::encode_finished`]): the container joins what they encoded.

mod captures;

use std::cell::RefCell;
use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};

use hlse::model::Decoding;
use hlse::processor::{Decoded, Muxing};
use hlse::request::Media;
use ops::allocator::ALIGNMENT;
use platform::{Completed, Event, Pending, Point, Stream};
use proto::MappedMedia;
use proto::request::ArtifactMedia as _;
use proto::request::RequestId;
use service::lock;
use tensor::Tensor;

pub(crate) use captures::{Captures, Measured, media_bucket};
use captures::{bytes, live_pages, meta_pages, model_plan, upload};

use super::buckets::Bucket;
use super::graphs::{FirstUses, Graphs};
use super::{Forward, HostForward, Runner, performed};
use crate::batch::{BatchOutput, MediaOutput, MediaRow, ScheduleOutput};
use crate::error::{Error, Result};
use crate::package::processor::{Modules, Processors};
use crate::package::{MediaCall, PackageModel};
use crate::process::topology::ranks::{Partitioning, Placement};
use crate::storage::context::ContextLayout;
use crate::storage::pool::{KvStorage, PageTable};

/// The buffers holding a media request's video and soundtrack once its last call ran.
const RGB: &str = "rgb";
const PCM: &str = "pcm";

/// The base's one container: H.264 video and AAC audio in MP4.
const MP4: &str = "video/mp4";

/// What the rank holds of a request it computes calls of: its buffers, and its prompt's ids.
struct Held {
    request: RequestId,
    /// The request's buffers by name, as the model's workspace states them.
    workspace: Vec<(String, Tensor)>,
    /// The buffers that hold a decoded condition, by their index in `workspace`, and what each
    /// holds.
    decodings: Vec<(usize, Decoding)>,
    /// The prompt's ids, `[tokens]` U32, and `[0, tokens]` U32.
    ids: Tensor,
    offsets: Tensor,
}

/// What a rank tracks of the request a slot serves: its plan's units, its buffers' flows
/// between ranks (`hlse::model::Workspace::writers`) and the calls of its units the rank
/// computed ahead of their turn (module documentation, "Dealt units").
struct Progress {
    request: RequestId,
    /// The unit each call of the request's plan states, by call index; empty on a rank whose
    /// group deals no units over several ranks, where every call is computed in its turn.
    units: Vec<Option<u32>>,
    /// The functions of the request's plan, by call index, alongside `units`.
    functions: Vec<String>,
    /// The rank's buffers of the request as its model states them, by name.
    buffers: Vec<hlse::model::Workspace>,
    /// The ranks that computed the call that last wrote each buffer, by buffer.
    written: HashMap<String, Vec<usize>>,
    /// The buffers sent to the ranks that read them since their last write.
    delivered: HashSet<String>,
    /// The calls the rank computed ahead of their turn, which it passes when they come.
    ahead: BTreeSet<u32>,
}

/// What a media rank's load planning pass did on its device ([`MediaRunner::plan_load`]).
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
    fn add(&mut self, cost: super::graphs::PlanCost) {
        self.peak = self.peak.max(cost.reached);
        self.planned.calls += cost.planned.calls;
        self.planned.runs += cost.planned.runs;
        self.planned.run_time += cost.planned.run_time;
    }
}

/// The forward of a media rank's load planning walks ([`MediaRunner::plan_load`]): the call it
/// is handed, computed by the rank's model.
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
        bucket: &Bucket,
        call: MediaCall,
        kernels: &Arc<ops::Generation>,
    ) -> Result<super::graphs::PlanCost> {
        *self.call.borrow_mut() = Some(call);
        let cost = self.graphs.plan(self, bucket, kernels);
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

/// A buffer's move between two ranks of the group before a call that reads it.
enum Move {
    Send { buffer: String, to: usize },
    Receive { buffer: String, from: usize },
}

/// The rank's runner of media calls (module documentation).
pub(crate) struct MediaRunner {
    model: Arc<PackageModel>,
    /// Every function the model's blocks compute: a batch of a call runs on every rank of the
    /// request's group.
    functions: Vec<String>,
    graphs: Graphs,
    stream: Option<Stream>,
    /// The context the requests' buffers are allocated in: a launching context over the start
    /// of the rank's media region, every slot's buffers (`None` for a runner that holds no
    /// device). The calls compute in the region after it, through `graphs`, whose allocator
    /// each call starts empty.
    buffers: Option<ops::Context>,
    /// The bytes of host values one call copies to the device ([`Measured::inputs`]), staged
    /// through a page-locked buffer of the call's.
    staging: usize,
    cache: Arc<Mutex<KvStorage>>,
    contexts: Vec<ContextLayout>,
    partitionings: BTreeMap<String, Partitioning>,
    /// The request each slot holds buffers of, by slot.
    held: HashMap<u32, Held>,
    /// The containers of the conditions of the request each slot serves, by slot: what its
    /// first call's row carried, which the rank decodes into the request's buffers when it
    /// allocates them, whichever call of the request it computes first.
    conditions: HashMap<u32, (RequestId, Vec<Arc<MappedMedia>>)>,
    /// The model's processor, which muxes a request's video and soundtrack.
    processors: Arc<Processors>,
    modules: Modules,
    /// The communicator of the rank's worker group (`None` for a group of one rank), its
    /// position there, and how the group's ranks compute each function's calls: what moves a
    /// buffer the ranks of one call write to the ranks of a later call that read it.
    group: Option<Arc<ops::Group>>,
    position: usize,
    placements: BTreeMap<String, Placement>,
    /// Whether a block deals units over more than one rank: a request's plan is read for its
    /// calls' units only then.
    deals: bool,
    /// The progress of the request each slot serves, by slot.
    progress: HashMap<u32, Progress>,
    /// The video units of the request each slot serves that encode while its later calls run:
    /// each of the frames a call finished (`Outputs::finishing` of the `rgb` buffer), from its
    /// first frame, on a thread of its own; the rank that writes the container muxes them.
    encoding: HashMap<u32, Encoding>,
    /// What the runner captures (module documentation, "Captured calls").
    captures: Captures,
    /// The captured state: per context, the fixed tensor a captured call is lent in its place,
    /// allocated at the start of the media region before every slot's buffers.
    state: Vec<Option<Tensor>>,
    /// The generation of kernels each bucket's graph was captured under.
    captured: HashMap<Bucket, u64>,
    /// The buckets whose capture failed, whose calls run eagerly.
    refused: BTreeSet<Bucket>,
    /// The call a captured bucket's forward computes ([`Forward::forward`]): the record and the
    /// index of the call being prepared or captured.
    current: RefCell<Option<(Arc<Media>, u32)>>,
    /// The native kernels whose first use ran on the device, which a capture records as they are.
    used: FirstUses,
    /// The rows of the request's buffers the call a captured bucket's forward last computed
    /// finished (`Outputs::finishing`): a replayed call's, which its forward on the meta
    /// device states as the eager call would.
    finishing: RefCell<Vec<(String, u32, u32)>>,
    /// The thread that waits for each started call's end on the device, made by the first start.
    lander: Option<super::Lander<Landing>>,
    /// Per-function local collective launch barriers aligning multi-rank captured model-parallel
    /// calls right before `cuGraphLaunch` under `platform::driver_gate`.
    launch_barriers: BTreeMap<String, Arc<super::graphs::LaunchBarrier>>,
    /// Each started batch's call, until the worker ends it: its row, what its landing found and
    /// the rows of the request's buffers it finishes (`Outputs::finishing`).
    started: HashMap<crate::batch::BatchId, Started>,
}

/// A started call: its row, what its landing found and the rows of the request's buffers it
/// finishes.
type Started = (MediaRow, Arc<Landed>, Vec<(String, u32, u32)>);

/// What a started call's landing found: `None` until the device completed the call, then the
/// wait's outcome.
type Landed = Mutex<Option<std::result::Result<Event<Completed>, String>>>;

/// A started call to land: the event behind its last copy, the batch's block copies observed on
/// this lander thread, where its outcome goes, and what wakes the worker once it is there.
struct Landing {
    /// The point behind the call's work on the runner's stream.
    point: Point,
    /// Pending work of the block copies that started with this batch, awaited off the worker
    /// thread so the worker's settling turn does not stall on DMA copies.
    copies: Option<Event<Pending>>,
    landed: Arc<Landed>,
    resume: crate::error::Waker,
}

impl Landing {
    fn land(self) {
        let mut pending = Event::pending((), Vec::new(), vec![self.point]);
        if let Some(copies) = self.copies {
            pending.join(copies);
        }
        let outcome = pending.wait().map_err(|error| error.to_string());
        *lock(&self.landed) = Some(outcome);
        (self.resume)();
    }
}

/// A video unit encoding on a thread of its own: its first frame, its frames, and the thread
/// that returns its encoded bytes.
type Unit = (u32, u32, std::thread::JoinHandle<hlse::Result<Vec<u8>>>);

/// The soundtrack encoding on a thread of its own: the samples it encodes (`pcm` as read) and
/// the thread that returns its encoded bytes.
type Track = (Vec<u8>, std::thread::JoinHandle<hlse::Result<Vec<u8>>>);

/// The video units and the soundtrack of one request encoding beside its calls
/// ([`MediaRunner::encode_finished`]). Dropping an unconsumed [`Encoding`] signals cancellation
/// and joins every spawned encode thread so evicted or failed requests never leave orphan threads.
struct Encoding {
    request: RequestId,
    /// How the container is written, as the model's processor stated it.
    muxing: Muxing,
    /// Cooperative cancel token observed before an encode thread enters the media codec.
    cancelled: Arc<AtomicBool>,
    /// Each unit's first frame, its frames and its encoding.
    units: Vec<Unit>,
    /// The soundtrack as the request's buffer held it when its first frames were finished, and
    /// its encoding; `None` for a request without one. The container takes it when its samples
    /// are still the buffer's at the mux, and encodes the buffer's then otherwise.
    track: Option<Track>,
}

impl Drop for Encoding {
    fn drop(&mut self) {
        self.cancelled.store(true, Ordering::Release);
        for (.., handle) in self.units.drain(..) {
            let _ = handle.join();
        }
        if let Some((_, handle)) = self.track.take() {
            let _ = handle.join();
        }
    }
}

impl MediaRunner {
    /// The runner of `model`'s calls of `functions` (every function of the model's blocks),
    /// computing on this rank the calls `placements` places here and passing the rest,
    /// capturing what `captures` states, allocating its captured state and its requests'
    /// buffers in `buffers` and staging `staging` bytes of host values a call, computing in
    /// `graphs` on `stream` (`None` for graphs that hold no device) over the rank's arena
    /// `cache`, each function's collectives along its block's `partitionings`, muxing through
    /// the processors of `modules`, and moving buffers between ranks over `group`, in which the
    /// rank is at `position`.
    ///
    /// # Errors
    ///
    /// When the captured state cannot be allocated.
    #[expect(
        clippy::too_many_arguments,
        reason = "the runner is joined to its model, graphs, stream, arena, partitions and processor"
    )]
    pub(crate) fn new(
        model: Arc<PackageModel>,
        (functions, captures): (Vec<String>, Captures),
        (graphs, buffers, staging): (Graphs, Option<ops::Context>, u64),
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
        let deals = placements.values().any(
            |placement| matches!(placement, Placement::Dealt { ranks, .. } if ranks.len() > 1),
        );
        // The captured state lies first in the region every slot's buffers are allocated in, and
        // lives as long as the runner: a graph addresses it.
        let state = match &buffers {
            Some(buffers) => {
                let _guard = buffers.enter();
                captures.allocate_state(stream.as_ref())?
            }
            None => {
                let meta = ops::Context::meta(None);
                let _guard = meta.enter();
                captures.allocate_state(None)?
            }
        };
        Ok(Self {
            model,
            functions,
            graphs,
            stream,
            buffers,
            staging: usize::try_from(staging).unwrap_or(usize::MAX),
            cache,
            contexts,
            partitionings,
            held: HashMap::new(),
            conditions: HashMap::new(),
            processors,
            modules,
            group,
            position,
            placements,
            deals,
            progress: HashMap::new(),
            encoding: HashMap::new(),
            captures,
            state,
            captured: HashMap::new(),
            refused: BTreeSet::new(),
            current: RefCell::new(None),
            used: FirstUses::new(),
            finishing: RefCell::new(Vec::new()),
            lander: None,
            launch_barriers: BTreeMap::new(),
            started: HashMap::new(),
        })
    }

    /// Every function this rank replays as a captured model-parallel call (`Placement::Every`
    /// including this rank's position, with a device stream and captured buckets).
    pub(crate) fn captured_every_functions(&self) -> Vec<String> {
        if self.stream.is_none() {
            return Vec::new();
        }
        self.placements
            .iter()
            .filter_map(|(function, placement)| match placement {
                Placement::Every(ranks)
                    if ranks.contains(&self.position) && self.captures.captures(function) =>
                {
                    Some(function.clone())
                }
                _ => None,
            })
            .collect()
    }

    /// Attaches a local collective launch barrier for `function`'s captured multi-rank replays
    /// and registers it on the runner's [`Graphs`] so aborts and worker shutdown always reach it.
    pub(crate) fn set_function_launch_barrier(
        &mut self,
        function: String,
        barrier: Arc<super::graphs::LaunchBarrier>,
    ) {
        self.graphs.register_launch_barrier(Arc::clone(&barrier));
        self.launch_barriers.insert(function, barrier);
    }

    /// The kernels and the region one slot's request takes at most, measured by computing every
    /// function of `functions` once over each of `records` on the meta device, `model`'s
    /// collectives along `partitionings`: the launch keys of every call and `(peak, buffers)`,
    /// the furthest byte any call
    /// reached with its request's buffers held, and the most bytes one request's buffers take.
    /// A media region of `peak + (slots − 1) · buffers` holds every slot's buffers beside one
    /// call's activations.
    ///
    /// `records` are requests of the largest extents the deployment admits, each in every prompt
    /// capacity that holds it, one after another: the calls' launches and activations follow
    /// from a request's extents and each call's place in its plan.
    ///
    /// # Errors
    ///
    /// The model's refusal of a call.
    pub(crate) fn profile(
        model: &PackageModel,
        functions: &[String],
        partitionings: &BTreeMap<String, Partitioning>,
        records: &[(Arc<Media>, bool)],
    ) -> Result<(
        crate::modules::kernels::Keys,
        Measured,
        Vec<ops::collective::DeferredSymmetric>,
    )> {
        crate::modules::kernels::ensure_base();
        let context = ops::Context::meta(None);
        context.set_kernels(Arc::new(crate::modules::kernels::generation(0)));
        context.set_defer_symmetric(true);
        context.record_launches();
        let contexts = model.contexts();

        let mut buffers = 0u64;
        {
            let _guard = context.enter();
            let bind = |function: &str| -> Result<()> {
                match partitionings.get(function) {
                    Some(partitioning) => {
                        let splits = partitioning
                            .members
                            .iter()
                            .map(ops::Member::split)
                            .collect();
                        context.set_axes(splits).map_err(|error| {
                            Error::Invariant(format!("binding {function}'s axes: {error}"))
                        })?;
                        model.partition(Some(partitioning.axes.clone()));
                    }
                    None => model.partition(None),
                }
                Ok(())
            };

            for (media, whole) in records {
                let whole = *whole;
                // The request's buffers, measured apart from the calls' activations: serving
                // holds them in a context of their own at the region's start.
                let held = {
                    let buffers = ops::Context::meta(None);
                    let _guard = buffers.enter();
                    allocate(model, media, None)?
                };
                buffers = buffers.max(held.bytes());
                let pages = meta_pages(&contexts)?;
                let mut seen: Vec<String> = Vec::new();
                for (index, function) in model_plan(model, media)?.into_iter().enumerate() {
                    if functions.contains(&function) && (whole || !seen.contains(&function)) {
                        bind(&function)?;
                        let index = u32::try_from(index).unwrap_or(u32::MAX);
                        // A call starts from an empty region and input cursor, as a serving
                        // call does (`Graphs::run_eager`): the peaks are one call's, not the
                        // calls' sum.
                        context.reset();
                        model.call_media(&lent(
                            &contexts,
                            &pages,
                            &held,
                            media,
                            (&function, index),
                        ))?;
                        seen.push(function);
                    }
                }
            }
        }
        let keys = context
            .take_launches()
            .into_iter()
            .map(|(operator, key, ..)| (operator, key))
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

    /// Plans the rank's media calls on its device at its load, before the division of the GPU's
    /// quota and with no capture of the process open (module documentation, "Captured calls"):
    /// every call the profile computes ([`MediaRunner::profile`], `records` as
    /// [`MediaRunner::whole_plans`] marks them) and every bucket of `captures`, each walked once
    /// under a planning context of `model`, the loaded model, along `partitionings`
    /// ([`Graphs::plan`]). A call is lent what it is lent when served: an eager call the request's
    /// buffers and pages, a captured call the captured state, all as tensors of a meta context,
    /// whose addresses no plan entry reads. The walks run on `stream` under `kernels`, with
    /// `values` bytes of host values a call stages.
    ///
    /// Each plan entry the walks meet does the host work a first launch of its shape would do
    /// (a cuDNN execution plan, a cuBLASLt algorithm's kernels) and states the workspace its
    /// launch takes, which the walk allocates as the launch does: the furthest byte any walk
    /// reached is one call's activations with those workspaces, which the meta profile does
    /// not count. The memory the entries' runs write is a planning region of the pass, released
    /// when it returns: a media runner plans nothing once it serves.
    ///
    /// # Errors
    ///
    /// The model's refusal of a call, a plan entry's refusal, or device memory the region cannot
    /// grow by.
    pub(crate) fn plan_load(
        model: &Arc<PackageModel>,
        (functions, captures): (&[String], &Captures),
        partitionings: &BTreeMap<String, Partitioning>,
        records: &[(Arc<Media>, bool)],
        (stream, kernels, values): (Stream, &Arc<ops::Generation>, u64),
    ) -> Result<MediaPlan> {
        let began = std::time::Instant::now();
        let sync_stream = stream.clone();
        let graphs = Graphs::load_planning(
            stream,
            Arc::clone(kernels),
            0,
            &super::graphs::Profiles::of_values(values),
            None,
        )?;
        let walk = MediaWalk {
            model: Arc::clone(model),
            graphs,
            call: RefCell::new(None),
        };
        let bind = |function: &str| -> Result<()> {
            match partitionings.get(function) {
                Some(partitioning) => {
                    walk.graphs
                        .set_axes(partitioning.members.clone())
                        .map_err(|error| {
                            Error::Invariant(format!("binding {function}'s axes: {error}"))
                        })?;
                    model.partition(Some(partitioning.axes.clone()));
                }
                None => model.partition(None),
            }
            Ok(())
        };
        let mut plan = MediaPlan::default();

        // The request's buffers, the pages and the captured state are a meta context's: a walk
        // reads none of their memory, and serving allocates them apart from a call's activations.
        // Their addresses start one alignment unit up, so no plan entry's argument check takes one
        // for a null pointer.
        let contexts = model.contexts();
        let meta = ops::Context::meta(Some(
            ops::allocator::ALIGNMENT..ops::allocator::ALIGNMENT + u64::MAX / 4,
        ));
        let (pages, state) = {
            let _guard = meta.enter();
            (meta_pages(&contexts)?, captures.allocate_state(None)?)
        };

        // Every eager call the profile computes, in its order.
        for (media, whole) in records {
            let held = {
                let _guard = meta.enter();
                allocate(model, media, None)?
            };
            let mut seen: Vec<String> = Vec::new();
            for (index, function) in model_plan(model, media)?.into_iter().enumerate() {
                if !functions.contains(&function) || (!*whole && seen.contains(&function)) {
                    continue;
                }
                bind(&function)?;
                let index = u32::try_from(index).unwrap_or(u32::MAX);
                let call = lent(&contexts, &pages, &held, media, (&function, index));
                plan.add(walk.plan(&media_bucket(&function, media), call, kernels)?);
                plan.calls += 1;
                seen.push(function);
            }
        }

        // Every captured bucket, over the captured state: the kernels its launch table holds are
        // the ones its capture launches, whose first use the walk planned. A repeated function
        // that reads a request buffer or prompt ids refuses a captured call, which lends contexts
        // alone: its eager call was already planned above, so its bucket stays eager.
        for (bucket, media, index) in captures.planned() {
            bind(&bucket.function)?;
            let call = || {
                captured(
                    model,
                    (&contexts, &state),
                    &bucket.function,
                    (Arc::clone(&media), index),
                )
            };
            let profiled = call().and_then(|media_call| {
                *walk.call.borrow_mut() = Some(media_call);
                let result = walk
                    .graphs
                    .profile_buckets(&walk, std::slice::from_ref(&bucket));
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
            let cost = walk.plan(&bucket, call()?, kernels)?;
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

        plan.region = walk
            .graphs
            .planning_held()
            .map_or(0, |region| region.bytes());
        // Wait for every stream-ordered planning operation before dropping the walk and flushing
        // deferred CUDA frees so the media planning region is never unmapped while GPU work is
        // still in flight, and is actually released before the division measures device memory.
        sync_stream.synchronize()?;
        drop(walk);
        platform::reclaim::flush()?;
        plan.walk = began.elapsed();
        Ok(plan)
    }

    /// Makes what the rank's load planning pass found ([`MediaRunner::plan_load`]) the runner's:
    /// the native kernels whose first use it planned, so warm-up captures without an eager
    /// forward, and the buckets that cannot run over captured state alone, left eager.
    pub(crate) fn hold_planned(&mut self, plan: MediaPlan) {
        self.used.extend(plan.used);
        self.refused.extend(plan.refused);
    }

    /// Which of `records` the profile computes whole: the first of each plan, normalized to its
    /// size and kind. A call's place in its plan may launch kernels another of its function does
    /// not (a clip joined onto the one before it), so a plan's every call runs once; in another
    /// prompt capacity or at another length, each function once, since only the extents its
    /// prompt rows or its frames set change.
    pub(crate) fn whole_plans(records: &[Arc<Media>]) -> Vec<(Arc<Media>, bool)> {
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

    /// Binds `function`'s partition: its block's groups along its axes, and the model host the
    /// axes' order; a function of a block of units runs whole on its rank.
    fn partition(&self, function: &str) -> Result<()> {
        match self.partitionings.get(function) {
            Some(partitioning) => {
                self.graphs
                    .set_axes(partitioning.members.clone())
                    .map_err(|error| {
                        Error::Invariant(format!("binding {function}'s axes: {error}"))
                    })?;
                self.model.partition(Some(partitioning.axes.clone()));
            }
            None => self.model.partition(None),
        }
        Ok(())
    }

    /// Waits for everything the runner issued on its stream; nothing for graphs that hold no
    /// device.
    fn synchronize(&self) -> Result<()> {
        if let Some(stream) = &self.stream {
            stream.synchronize()?;
        }
        Ok(())
    }

    /// The pending work of everything issued on the runner's stream so far: a point behind it.
    /// A runner that holds no device issues nothing, and its work has no point.
    fn behind(&self) -> Result<Event<Pending>> {
        let points = match &self.stream {
            Some(stream) => vec![Point::record(stream)?],
            None => Vec::new(),
        };
        Ok(Event::pending((), Vec::new(), points))
    }

    /// The buffers of `row`'s request on its slot: those it holds, or for a request the slot
    /// does not hold yet, the model's workspace for its record allocated zeroed and each
    /// buffer of a condition's decoding holding it decoded ([`MediaRunner::decode`]), the slot's
    /// previous request's released.
    fn held(&mut self, row: &MediaRow, media: &Arc<Media>) -> Result<&Held> {
        if self
            .held
            .get(&row.slot)
            .is_none_or(|held| held.request != row.request)
        {
            self.held.remove(&row.slot);
            let held = match &self.buffers {
                Some(buffers) => {
                    let _guard = buffers.enter();
                    allocate(&self.model, media, self.stream.as_ref())?
                }
                None => {
                    let meta = ops::Context::meta(None);
                    let _guard = meta.enter();
                    allocate(&self.model, media, None)?
                }
            };
            let held = Held {
                request: row.request,
                ..held
            };
            self.decode(row, media, &held)?;
            self.held.insert(row.slot, held);
        }
        self.held.get(&row.slot).ok_or(Error::Invariant(
            "the slot's buffers were just allocated".into(),
        ))
    }

    /// Writes into each of `held`'s buffers of a condition's decoding the condition decoded from
    /// its container by the base's media decoders (`crate::package::media::condition_decoding`),
    /// copied to the device, for `row`'s request of record `media`; nothing on a runner that
    /// holds no device.
    ///
    /// # Errors
    ///
    /// A request whose containers did not reach the rank, a container the media child cannot
    /// decode as the record states, or decoded media of another element type or extents than
    /// the buffer the model stated.
    fn decode(&self, row: &MediaRow, media: &Media, held: &Held) -> Result<()> {
        let Some(stream) = &self.stream else {
            return Ok(());
        };
        if held.decodings.is_empty() {
            return Ok(());
        }
        let containers = match self.conditions.get(&row.slot) {
            Some((request, containers)) if *request == row.request => containers,
            _ => {
                return Err(Error::Invariant(format!(
                    "request {} reached its call on the rank without its conditions' containers",
                    row.request.0
                )));
            }
        };

        for &(position, decoding) in &held.decodings {
            let (name, buffer) = &held.workspace[position];
            let (Decoding::Pixels(index) | Decoding::Samples(index)) = decoding;
            let container = containers.get(index as usize).ok_or_else(|| {
                Error::Invalid(format!(
                    "buffer `{name}` reads condition {index} of a request of {} containers",
                    containers.len()
                ))
            })?;
            let file = container
                .descriptor()
                .ok_or(Error::State("a condition's container holds no descriptor"))?
                .try_clone_to_owned()
                .map(std::fs::File::from)
                .map_err(|error| {
                    Error::Invalid(format!("condition {index}'s container: {error}"))
                })?;
            let (bytes, dtype, extents) = crate::package::media::condition_decoding(
                &media.conditions,
                decoding,
                &file,
                container.bytes(),
            )
            .map_err(|error| Error::Invalid(error.to_string()))?;
            if crate::package::element(dtype) != buffer.dtype() || extents != buffer.dims() {
                return Err(Error::Invalid(format!(
                    "buffer `{name}` is {:?} {:?}, and condition {index} decodes to {extents:?} \
                     {dtype:?}",
                    buffer.dims(),
                    buffer.dtype()
                )));
            }

            // The destination is the request's buffer just allocated, which no call reads yet.
            let to = super::span(buffer, bytes.len() as u64)?;
            platform::copy_from_host(&to, &bytes, stream)?.wait()?;
        }
        Ok(())
    }

    /// The progress of `row`'s request on its slot, begun afresh when the slot held another
    /// request or the request computes its calls again from its first (after a preemption):
    /// the rank's buffers of the request as the model states them for `media`, and the units of
    /// its plan when a block deals units over several ranks.
    fn progress(&mut self, row: &MediaRow, media: &Arc<Media>) -> Result<&mut Progress> {
        let stale = self
            .progress
            .get(&row.slot)
            .is_none_or(|progress| progress.request != row.request || row.call == 0);
        if stale {
            let mut buffers = self.model.workspace(media)?;
            // Every rank moves a request's buffers in one order: by name.
            buffers.sort_by(|left, right| left.name.cmp(&right.name));
            let plan = match self.deals {
                true => self.model.plan(media).map_err(Error::from)?,
                false => Vec::new(),
            };
            self.progress.insert(
                row.slot,
                Progress {
                    request: row.request,
                    units: plan.iter().map(hlse::model::Forward::unit).collect(),
                    functions: plan.iter().map(|call| call.function().to_owned()).collect(),
                    buffers,
                    written: HashMap::new(),
                    delivered: HashSet::new(),
                    ahead: BTreeSet::new(),
                },
            );
        }
        self.progress.get_mut(&row.slot).ok_or(Error::Invariant(
            "the slot's progress was just begun".into(),
        ))
    }

    /// The positions of the ranks that compute a call of `function` that states `unit`: every
    /// rank of a model-parallel block, and for a block of units, the rank the call's unit is
    /// dealt to or the block's first rank. None for a function no block of the group computes.
    fn computing(&self, function: &str, unit: Option<u32>) -> Vec<usize> {
        self.placements
            .get(function)
            .map(|placement| placement.computing(unit))
            .unwrap_or_default()
    }

    /// Moves each buffer the call of `function` of `row`'s request reads to `computing`, the
    /// ranks that compute the call, from the first rank of the call that last wrote it, when
    /// those ranks did not compute that call too (`hlse::model::Workspace::writers`): this
    /// rank sends what it wrote, or receives into its buffer, allocating the request's buffers
    /// first. A buffer moves once after each write. Nothing moves in a group of one rank. Every
    /// rank of the group takes the request's calls in one order, so the ranks meet in these
    /// transfers on each rank's stream, behind what it computed before.
    ///
    /// # Errors
    ///
    /// A model that states no buffers, a buffer the rank does not hold, a call the rank computed
    /// ahead of its turn that reads a buffer another rank wrote since, or a transfer the
    /// communicator refuses.
    fn move_buffers(
        &mut self,
        function: &str,
        row: &MediaRow,
        (media, computing): (&Arc<Media>, &[usize]),
    ) -> Result<()> {
        if self.group.is_none() {
            return Ok(());
        }
        let position = self.position;
        // The call's turn began the request's progress on the slot.
        let progress = self
            .progress
            .get_mut(&row.slot)
            .ok_or(Error::Invariant("a call's turn tracks its request".into()))?;

        let mut moves = Vec::new();
        for buffer in &progress.buffers {
            if !buffer.readers.iter().any(|reader| reader == function)
                || progress.delivered.contains(&buffer.name)
            {
                continue;
            }
            let Some(writing) = progress.written.get(&buffer.name) else {
                continue;
            };
            let receivers: Vec<usize> = computing
                .iter()
                .copied()
                .filter(|rank| !writing.contains(rank))
                .collect();
            let (Some(&source), false) = (writing.first(), receivers.is_empty()) else {
                continue;
            };
            if position == source {
                moves.extend(receivers.iter().map(|&to| Move::Send {
                    buffer: buffer.name.clone(),
                    to,
                }));
            } else if receivers.contains(&position) {
                // A call computed ahead of its turn read the buffer before it arrives.
                if progress.ahead.contains(&row.call) {
                    return Err(Error::Invariant(format!(
                        "call {} of `{function}` of request {} was computed ahead of its turn, \
                         and it reads buffer `{}`, which another rank wrote since",
                        row.call, row.request.0, buffer.name
                    )));
                }
                moves.push(Move::Receive {
                    buffer: buffer.name.clone(),
                    from: source,
                });
            }
        }
        let mut moved: Vec<String> = Vec::new();
        for buffer in &progress.buffers {
            if buffer.readers.iter().any(|reader| reader == function)
                && progress.written.contains_key(&buffer.name)
            {
                moved.push(buffer.name.clone());
            }
        }
        progress.delivered.extend(moved);
        if moves.is_empty() {
            return Ok(());
        }

        self.held(row, media)?;
        let (Some(group), Some(stream), Some(held)) =
            (&self.group, &self.stream, self.held.get(&row.slot))
        else {
            return Ok(());
        };
        let tensor = |name: &str| {
            held.workspace
                .iter()
                .find(|(held, _)| held == name)
                .map(|(_, tensor)| tensor)
                .ok_or_else(|| {
                    Error::Invalid(format!(
                        "buffer `{name}` moves to or from a rank that does not hold it"
                    ))
                })
        };
        let communicator = group.communicator();
        for planned in &moves {
            let (name, peer, sends) = match planned {
                Move::Send { buffer, to } => (buffer, *to, true),
                Move::Receive { buffer, from } => (buffer, *from, false),
            };
            let buffer = tensor(name)?;
            let size = bytes(buffer) as usize;
            // The buffer's bytes, as its lease lends them.
            let span = super::span(buffer, size as u64)?;
            let peer = i32::try_from(peer)
                .map_err(|_| Error::Invariant(format!("rank {peer} past what NCCL addresses")))?;
            match sends {
                true => communicator.send(stream, &span, size, platform::DataType::Uint8, peer),
                false => communicator.recv(stream, &span, size, platform::DataType::Uint8, peer),
            }
            .map_err(|error| Error::Invalid(format!("moving buffer `{name}`: {error}")))?;
        }
        Ok(())
    }

    /// Notes the buffers of `row`'s request the call of `function`, computed by the ranks
    /// `computing`, writes: the next call that reads them moves them to its ranks
    /// ([`MediaRunner::move_buffers`]).
    fn note_writes(&mut self, function: &str, row: &MediaRow, computing: &[usize]) {
        let Some(progress) = self
            .progress
            .get_mut(&row.slot)
            .filter(|progress| progress.request == row.request)
        else {
            return;
        };
        for buffer in &progress.buffers {
            if buffer.writers.iter().any(|writer| writer == function) {
                progress
                    .written
                    .insert(buffer.name.clone(), computing.to_vec());
                progress.delivered.remove(&buffer.name);
            }
        }
    }

    /// Computes `row`'s call of `function` and returns its output: the call performed, and for
    /// the request's last call on the rank that writes its container, the muxed container. A
    /// call another rank computes, or one this rank computed ahead of its turn, is passed: its
    /// output joins the computing rank's (`crate::worker::completion`).
    fn call(
        &mut self,
        batch_id: Option<u64>,
        function: &str,
        row: &MediaRow,
    ) -> Result<crate::batch::CallOutput> {
        let Some((media, computing)) = self.turn(function, row)? else {
            return Ok(passed());
        };
        // The first call of a round of units: this rank computes its own unit of the round now,
        // beside the other ranks' (module documentation, "Dealt units").
        self.compute_round(function, row, &media)?;
        let ahead = self
            .progress
            .get_mut(&row.slot)
            .is_some_and(|progress| progress.ahead.remove(&row.call));
        if ahead {
            return self.ended(row, &computing);
        }
        if !computing.contains(&self.position) {
            return Ok(passed());
        }

        self.compute(batch_id, function, row, &media, &computing)?;
        self.ended(row, &computing)
    }

    /// Computes `row`'s call of `function` of the request of record `media` on this rank, one
    /// of the ranks `computing`: from its bucket's graph when it replays one, otherwise
    /// eagerly, and to its end on the device; the frames it finishes start encoding.
    fn compute(
        &mut self,
        batch_id: Option<u64>,
        function: &str,
        row: &MediaRow,
        media: &Arc<Media>,
        computing: &[usize],
    ) -> Result<()> {
        self.partition(function)?;
        let pages = {
            let cache = lock(&self.cache);
            live_pages(&cache, &self.contexts, row.slot)?
        };
        self.held(row, media)?;
        let held = self.held.get(&row.slot).ok_or(Error::Invariant(
            "the slot's buffers were just allocated".into(),
        ))?;
        let captured = self.captures.captures(function);
        let bucket = media_bucket(function, media);
        let replayed = captured && self.replays(&bucket, (media, row.call))?;
        let finished = if replayed {
            // Preserve the collective launch barrier whenever a multi-rank model-parallel call
            // replays synchronously through `compute()`; clear it only for single-rank calls.
            let barrier = (computing.len() > 1)
                .then(|| self.launch_barriers.get(function).cloned())
                .flatten();
            if let (Some(step_id), Some(barrier)) = (batch_id, barrier) {
                self.graphs.set_launch_barrier(barrier);
                self.graphs.set_align_step(step_id);
            } else {
                self.graphs.clear_launch_barrier();
            }
            if let Err(error) = self.replay(&bucket, (&pages, held), media) {
                if batch_id.is_some() {
                    self.graphs.abort_pending_launch(batch_id);
                }
                return Err(error);
            }
            self.finishing.take()
        } else {
            let call = lent(&self.contexts, &pages, held, media, (function, row.call));
            // Each call starts the region's allocator empty and stages its host values through
            // the graphs' page-locked staging buffer; `synchronize` below awaits completion once.
            self.graphs
                .run_eager(self.model.packages(), self.staging, || {
                    self.model.call_media(&call)
                })?
        };
        self.synchronize()?;
        self.encode_finished(row, computing, &finished)?;

        // A captured function's bucket whose graph an earlier generation captured is captured
        // again behind an eager call of it under the serving one, which ran its first uses.
        let stale = captured
            && !replayed
            && !self.refused.contains(&bucket)
            && self
                .captured
                .get(&bucket)
                .is_some_and(|number| *number != self.graphs.generation());
        if stale {
            let index = row.call;
            if let Err(error) = self.capture(&bucket, (media, index), true) {
                tracing::warn!(%bucket, %error, "a media call's bucket was not captured again");
                self.refused.insert(bucket);
            }
        }
        Ok(())
    }

    /// When `row`'s call of `function` is the first call of a round of a dealt block's units,
    /// computes on this rank, in plan order, every call of its own first unit of the round
    /// (`Placement::ahead`) and notes them computed ahead of their turn. Nothing for any other
    /// call, on a rank outside the block, or for a round that deals this rank no unit.
    fn compute_round(&mut self, function: &str, row: &MediaRow, media: &Arc<Media>) -> Result<()> {
        let Some(placement) = self.placements.get(function).cloned() else {
            return Ok(());
        };
        let Some(progress) = self.progress.get(&row.slot) else {
            return Ok(());
        };
        let index = row.call as usize;
        let Some(unit) = progress.units.get(index).copied().flatten() else {
            return Ok(());
        };
        let Some(own) = placement.ahead(unit, self.position) else {
            return Ok(());
        };
        // The calls of the block's units in the request's plan, by index and unit.
        let block_calls: Vec<(usize, u32)> = progress
            .units
            .iter()
            .zip(&progress.functions)
            .enumerate()
            .filter_map(|(at, (unit, named))| {
                let same = self
                    .placements
                    .get(named)
                    .is_some_and(|other| other.same_block(&placement));
                unit.filter(|_| same).map(|unit| (at, unit))
            })
            .collect();
        // Only the unit's first call begins its round.
        if block_calls
            .iter()
            .any(|&(at, named)| at < index && named == unit)
        {
            return Ok(());
        }
        let calls: Vec<(u32, String)> = block_calls
            .iter()
            .filter(|&&(at, named)| named == own && at >= index)
            .filter_map(|&(at, _)| {
                let call = u32::try_from(at).ok()?;
                Some((call, progress.functions[at].clone()))
            })
            .collect();

        for (call, named) in calls {
            let ahead = MediaRow {
                call,
                ..row.clone()
            };
            let computing = [self.position];
            self.compute(None, &named, &ahead, media, &computing)?;
            if let Some(progress) = self.progress.get_mut(&row.slot) {
                progress.ahead.insert(call);
            }
        }
        Ok(())
    }

    /// What every rank does in the turn of `row`'s call of `function`: keeps the containers its
    /// row carries, moves the buffers the call reads to the ranks that compute it and notes
    /// what it writes. Returns the request's record and the positions of the ranks that compute
    /// the call; `None` for a function no block of the group computes.
    fn turn(&mut self, function: &str, row: &MediaRow) -> Result<Option<(Arc<Media>, Vec<usize>)>> {
        // The containers ride the request's first call: the rank keeps them for whichever of
        // the request's calls it computes first.
        if !row.media.is_empty() {
            self.conditions
                .insert(row.slot, (row.request, row.media.clone()));
        }
        let media = row.record.clone().ok_or_else(|| {
            Error::Invalid(format!(
                "a call of `{function}` of request {} states no media record",
                row.request.0
            ))
        })?;
        if !self.placements.contains_key(function) {
            return Ok(None);
        }
        let progress = self.progress(row, &media)?;
        let unit = progress.units.get(row.call as usize).copied().flatten();
        let computing = self.computing(function, unit);
        // Every rank of the group takes every call in the group's order, so the ranks meet in
        // the moves of the buffers the call reads before it, and each notes what it writes.
        self.move_buffers(function, row, (&media, &computing))?;
        self.note_writes(function, row, &computing);
        Ok(Some((media, computing)))
    }

    /// The output of `row`'s call, which the device completed on the ranks `computing`:
    /// performed, and for the request's last call on the rank that writes its container, the
    /// container.
    fn ended(&mut self, row: &MediaRow, computing: &[usize]) -> Result<crate::batch::CallOutput> {
        let mut output = passed();
        if row.call + 1 == row.calls {
            output.media_output = self.mux(row, computing)?;
        }
        Ok(output)
    }

    /// Starts `row`'s call of `function` from its bucket's graph ([`MediaRunner::replays`]) and
    /// hands its end to the lander, which wakes the worker through `resume`; `false`, having
    /// issued nothing, for a call the rank computes otherwise.
    fn start_call(
        &mut self,
        (batch, function): (crate::batch::BatchId, &str),
        row: &MediaRow,
        copies: &mut Option<Event<Pending>>,
        resume: crate::error::Waker,
    ) -> Result<bool> {
        // A call of a block of units runs on one rank of the block, computed to its end there.
        let computes = matches!(
            self.placements.get(function),
            Some(Placement::Every(ranks)) if ranks.contains(&self.position)
        );
        if !computes || !self.captures.captures(function) || self.stream.is_none() {
            return Ok(false);
        }
        // Whether the call replays is settled before it begins, so a call computed otherwise
        // begins once, in `MediaRunner::call` (its moves of buffers are collectives every rank
        // of the group meets once).
        let Some(media) = row.record.clone() else {
            return Ok(false);
        };
        let barrier = self.launch_barriers.get(function).cloned();
        let outcome = self.start_captured((batch, function), row, &media, barrier, copies, resume);
        if outcome.is_err() {
            self.graphs.abort_pending_launch(Some(batch.0));
        }
        outcome
    }

    /// Inner fallible body of [`MediaRunner::start_call`] once the call is eligible for captured
    /// replay, so any failure before `cuGraphLaunch` aborts peer ranks waiting on `batch`.
    fn start_captured(
        &mut self,
        (batch, function): (crate::batch::BatchId, &str),
        row: &MediaRow,
        media: &Arc<Media>,
        barrier: Option<Arc<super::graphs::LaunchBarrier>>,
        copies: &mut Option<Event<Pending>>,
        resume: crate::error::Waker,
    ) -> Result<bool> {
        let bucket = media_bucket(function, media);
        self.partition(function)?;
        if !self.replays(&bucket, (media, row.call))? {
            return Ok(false);
        }
        if self.lander.is_none() {
            self.lander = Some(super::Lander::spawn(
                "media-lander",
                "starting a media runner's lander",
                Landing::land,
            )?);
        }

        let (media, _) = self.turn(function, row)?.ok_or(Error::Invariant(
            "a call the rank computes takes its turn on it".into(),
        ))?;
        let pages = {
            let cache = lock(&self.cache);
            live_pages(&cache, &self.contexts, row.slot)?
        };
        self.held(row, &media)?;
        let held = self.held.get(&row.slot).ok_or(Error::Invariant(
            "the slot's buffers were just allocated".into(),
        ))?;
        if let Some(barrier) = barrier {
            self.graphs.set_launch_barrier(barrier);
            self.graphs.set_align_step(batch.0);
        } else {
            self.graphs.clear_launch_barrier();
        }
        self.replay(&bucket, (&pages, held), &media)?;
        let finished = self.finishing.take();

        let stream = self
            .stream
            .as_ref()
            .ok_or(Error::State("a runner that holds no device starts no call"))?;
        let point = match Point::record(stream) {
            Ok(point) => point,
            Err(error) => {
                // A call that is not landed leaves nothing running: it is waited for here.
                self.synchronize()?;
                return Err(error.into());
            }
        };
        let landed = Arc::new(Landed::default());
        let landing = Landing {
            point,
            copies: copies.take(),
            landed: Arc::clone(&landed),
            resume,
        };
        let submitted = match &self.lander {
            Some(lander) => lander.submit(landing),
            None => Err(Box::new(landing)),
        };
        if let Err(mut landing) = submitted {
            // Restore the batch's copies to the worker and wait for the stream before failing.
            *copies = landing.copies.take();
            self.synchronize()?;
            return Err(Error::State("the media runner's lander has stopped"));
        }
        self.started.insert(batch, (row.clone(), landed, finished));
        Ok(true)
    }

    /// Captures every bucket the runner captures (module documentation, "Captured calls"), in
    /// the order of [`Captures`], which every rank of a group shares: what the worker's warm-up
    /// runs before the rank serves (`Runner::warm`). A bucket whose capture fails is computed
    /// eagerly.
    fn warm_buckets(&mut self) -> Result<()> {
        for (bucket, media, index) in self.captures.planned() {
            if self.refused.contains(&bucket) {
                continue;
            }
            if let Err(error) = self.capture(&bucket, (&media, index), false) {
                tracing::warn!(%bucket, %error, "a media call's bucket was not captured");
                self.refused.insert(bucket);
            }
        }
        Ok(())
    }

    /// Captures `bucket`'s forward under the serving generation, computing the call at `index`
    /// of `media` over the captured state, and installs its graph. Every native kernel the
    /// bucket launches had its first use planned at the rank's load (`MediaRunner::plan_load`),
    /// or, when `warmed` states it, run by an eager call of the bucket under that generation just
    /// before.
    ///
    /// # Errors
    ///
    /// A native kernel of the bucket whose first use neither happened, or what the forward, the
    /// capture or the install refuses.
    fn capture(
        &mut self,
        bucket: &Bucket,
        (media, index): (&Arc<Media>, u32),
        warmed: bool,
    ) -> Result<()> {
        self.partition(&bucket.function)?;
        *self.current.borrow_mut() = Some((Arc::clone(media), index));
        let captured = self.capture_current(bucket, warmed);
        *self.current.borrow_mut() = None;
        let number = captured?;
        self.captured.insert(bucket.clone(), number);
        Ok(())
    }

    /// [`MediaRunner::capture`] of the call [`MediaRunner::current`] holds: the generation its
    /// graph was captured under.
    fn capture_current(&mut self, bucket: &Bucket, warmed: bool) -> Result<u64> {
        let kernels = self.graphs.kernels();
        self.graphs
            .profile_buckets(&*self, std::slice::from_ref(bucket))?;

        // The rank's load planned the first use of every native kernel a bucket of the deployment
        // launches (`MediaRunner::plan_load`); a recapture under a later generation follows an
        // eager call of the bucket under that generation, which ran its first uses.
        let first = self.graphs.first_uses(bucket, None, &kernels, &self.used)?;
        if !first.is_empty() && !warmed {
            return Err(Error::Invariant(format!(
                "{} native kernels bucket {bucket} launches under generation {} were neither \
                 planned at the rank's load nor run by an eager call of it",
                first.len(),
                kernels.number()
            )));
        }
        for kernel in &first {
            self.used
                .insert(Arc::as_ptr(kernel) as usize, Arc::downgrade(kernel));
        }

        let graph = self.graphs.capture(&*self, bucket, &kernels)?;
        let costs = graph.costs();
        // A workload replays few of the request shapes: each graph is instantiated at its first
        // replay, so only the shapes served hold an executable.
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

    /// Whether the call at `index` of `media` replays `bucket`'s graph, which it then prepares
    /// for [`MediaRunner::replay`]: not for a bucket with no graph of the serving generation,
    /// nor for a call whose launches are not the graph's, which the caller computes eagerly.
    /// It issues nothing on the device; the function's partition is bound before it.
    ///
    /// # Errors
    ///
    /// What the forward of the call's host values refuses.
    fn replays(&self, bucket: &Bucket, (media, index): (&Arc<Media>, u32)) -> Result<bool> {
        let serving = self.graphs.generation();
        if self.refused.contains(bucket) || self.captured.get(bucket) != Some(&serving) {
            return Ok(false);
        }

        *self.current.borrow_mut() = Some((Arc::clone(media), index));
        let prepared = self.graphs.prepare_matching(self, bucket);
        *self.current.borrow_mut() = None;
        if !prepared? {
            tracing::debug!(%bucket, "a media call launches otherwise than its bucket's graph");
            return Ok(false);
        }
        Ok(true)
    }

    /// Replays `bucket`'s graph, which [`MediaRunner::replays`] prepared for the call of `media`:
    /// the slot's contexts among `pages` and `held` are copied into the captured state before
    /// the launch and back after it, all on the runner's stream.
    fn replay(
        &self,
        bucket: &Bucket,
        (pages, held): (&[Option<Tensor>], &Held),
        media: &Media,
    ) -> Result<()> {
        // Into the captured state before the launch, and back to the slot's contexts after it.
        let inward = self.state_copies(pages, held, media)?;
        let outward: Vec<super::DeviceCopy> = inward
            .iter()
            .map(|(slot, state)| (state.clone(), slot.clone()))
            .collect();
        // Each run lies in the slot's live page, the request's buffer or the captured state,
        // which nothing else writes while the runner's stream passes the call; the copies hold
        // them until the device passed them.
        let copied_in = super::issue(&inward, self.stream.as_ref())?;
        self.graphs.replay(bucket)?;
        let copied_out = super::issue(&outward, self.stream.as_ref())?;
        drop((copied_in, copied_out));
        Ok(())
    }

    /// The runs between the slot's contexts a captured call of `media` reads and writes and the
    /// captured state, `(slot's lease, state's lease)`: each overwritten context's live page in
    /// `pages` and each content context's rows among `held`'s buffers; none for a runner of no
    /// device, whose contexts are still checked.
    fn state_copies(
        &self,
        pages: &[Option<Tensor>],
        held: &Held,
        media: &Media,
    ) -> Result<Vec<super::DeviceCopy>> {
        let mut copies = Vec::new();
        for ((context, page), state) in self.contexts.iter().zip(pages).zip(&self.state) {
            let Some(state) = state else { continue };
            let lent = match (context.is_overwrite(), context.is_content()) {
                (true, _) => page.as_ref(),
                (false, true) => held
                    .workspace
                    .iter()
                    .find(|(name, _)| *name == context.name)
                    .map(|(_, tensor)| tensor),
                (false, false) => None,
            };
            let Some(lent) = lent else {
                return Err(Error::Invariant(format!(
                    "a captured call of request shape {}x{}x{} is lent no `{}`",
                    media.frames, media.width, media.height, context.name
                )));
            };
            // A runner of no device issues no copy, and its meta tensors lend no memory.
            if self.stream.is_some() {
                let length = bytes(lent);
                copies.push((super::span(lent, length)?, super::span(state, length)?));
            }
        }
        Ok(copies)
    }

    /// The call a captured bucket's forward computes: the one [`MediaRunner::current`] holds,
    /// else the bucket's own record at its function's first call, lent the captured state in
    /// place of the request's contexts (module documentation, "Captured calls").
    fn computed(&self, bucket: &Bucket) -> Result<MediaCall> {
        let (media, index) = match self.current.borrow().clone() {
            Some(current) => current,
            None => self.captures.record_of(bucket)?,
        };
        captured(
            &self.model,
            (&self.contexts, &self.state),
            &bucket.function,
            (media, index),
        )
    }

    /// The container of `row`'s request, whose last call ran on the ranks `computing`: its
    /// `rgb` and `pcm` buffers read and muxed by the model's processor; `None` on a rank that
    /// holds no `rgb` buffer of it, and on every rank of the call but its first, which hold the
    /// same video.
    fn mux(&mut self, row: &MediaRow, computing: &[usize]) -> Result<Option<MediaOutput>> {
        if computing.first() != Some(&self.position) {
            return Ok(None);
        }
        let Some(held) = self.held.get(&row.slot) else {
            return Ok(None);
        };
        let buffer = |name: &str| {
            held.workspace
                .iter()
                .find(|(held, _)| held == name)
                .map(|(_, tensor)| tensor)
        };
        let Some(rgb) = buffer(RGB) else {
            return Ok(None);
        };
        let &[frames, height, width, _] = rgb.dims() else {
            return Err(Error::Invalid(format!(
                "a request's `rgb` is [frames, rows, columns, 3], not {:?}",
                rgb.dims()
            )));
        };
        let pcm = match buffer(PCM) {
            Some(pcm) => self.read(pcm)?,
            None => Vec::new(),
        };
        // Interleaved stereo 16-bit samples: four bytes a sample.
        let decoded = Decoded {
            width: width as u32,
            height: height as u32,
            frames: frames as u32,
            samples: u32::try_from(pcm.len() / 4).unwrap_or(u32::MAX),
        };
        let encoded = self.encoding.remove(&row.slot).filter(|encoding| {
            encoding.request == row.request && covers(&encoding.units, decoded.frames)
        });
        let (container, content_type) = match encoded {
            // Every frame encoded as its call finished it: the container joins the units.
            Some(mut encoding) => {
                let units = encoding
                    .units
                    .drain(..)
                    .map(|(.., unit)| {
                        unit.join().unwrap_or_else(|_| {
                            Err(hlse::Error::new("an encoding thread panicked"))
                        })
                    })
                    .collect::<hlse::Result<Vec<_>>>()
                    .map_err(|error| Error::Invalid(format!("muxing the video: {error}")))?;
                // The soundtrack encoded early holds the samples the buffer holds now, or it is
                // encoded again from them.
                let track = match encoding.track.take() {
                    Some((samples, thread)) if samples == pcm => {
                        Some(thread.join().unwrap_or_else(|_| {
                            Err(hlse::Error::new("an encoding thread panicked"))
                        }))
                    }
                    Some((_, thread)) => {
                        encoding.cancelled.store(true, Ordering::Release);
                        let _ = thread.join();
                        None
                    }
                    None => None,
                };
                let container = mux_units(&encoding.muxing, units, (&pcm, track))?;
                (container, encoding.muxing.content_type.clone())
            }
            None => {
                let muxing = self.muxing(&decoded)?;
                let container = mp4(&decoded, &muxing, &self.read(rgb)?, &pcm)?;
                (container, muxing.content_type)
            }
        };
        let medium = MappedMedia::copy(&container)
            .map_err(|error| Error::Invalid(format!("the muxed video is not kept: {error}")))?;
        Ok(Some(MediaOutput {
            media: Arc::new(medium),
            content_type,
        }))
    }

    /// How the model's processor writes the container of `decoded` (`Processor::mux`).
    fn muxing(&self, decoded: &Decoded) -> Result<Muxing> {
        self.processors
            .mux(&self.modules, decoded)
            .map_err(|error| {
                Error::Invalid(format!("the model's processor muxes no video: {error}"))
            })
    }

    /// Starts encoding the video frames `row`'s call, computed by the ranks `computing`, finished
    /// (`finished`, from the model's `Outputs::finishing`), each run a unit of its own on a
    /// thread, on the first of those ranks, which writes the request's container: the frames
    /// are read now, and the unit encodes while the request's later calls run. Other buffers'
    /// rows, and every other rank, start nothing.
    ///
    /// # Errors
    ///
    /// A buffer the rank does not hold, or rows past it.
    fn encode_finished(
        &mut self,
        row: &MediaRow,
        computing: &[usize],
        finished: &[(String, u32, u32)],
    ) -> Result<()> {
        if computing.first() != Some(&self.position) {
            return Ok(());
        }
        let frames: Vec<(u32, u32)> = finished
            .iter()
            .filter(|(buffer, ..)| buffer == RGB)
            .map(|(_, first, rows)| (*first, *rows))
            .collect();
        if frames.is_empty() || self.stream.is_none() {
            return Ok(());
        }
        let Some(held) = self.held.get(&row.slot) else {
            return Ok(());
        };
        let buffer = |name: &str| {
            held.workspace
                .iter()
                .find(|(held, _)| held == name)
                .map(|(_, tensor)| tensor.clone())
        };
        let Some(rgb) = buffer(RGB) else {
            return Ok(());
        };
        let &[total, height, width, _] = rgb.dims() else {
            return Err(Error::Invalid(format!(
                "a request's `rgb` is [frames, rows, columns, 3], not {:?}",
                rgb.dims()
            )));
        };
        // The container's rates are the processor's for the whole video.
        let samples = buffer(PCM).map_or(0, |pcm| pcm.dims().first().copied().unwrap_or(0));
        let decoded = Decoded {
            width: width as u32,
            height: height as u32,
            frames: total as u32,
            samples: u32::try_from(samples).unwrap_or(u32::MAX),
        };
        if self
            .encoding
            .get(&row.slot)
            .is_none_or(|encoding| encoding.request != row.request)
        {
            let muxing = self.muxing(&decoded)?;
            let cancelled = Arc::new(AtomicBool::new(false));
            // The soundtrack encodes from the request's first finished frames on, beside the
            // video's later calls, rather than after its last: the samples are read now and
            // compared with the buffer at the mux.
            let track = match buffer(PCM) {
                Some(pcm) => {
                    let samples = self.read(&pcm)?;
                    let input = samples.clone();
                    let sample_rate = muxing.sample_rate;
                    let cancelled = Arc::clone(&cancelled);
                    let thread = std::thread::Builder::new()
                        .name("media-encode-audio".to_owned())
                        .spawn(move || {
                            if cancelled.load(Ordering::Acquire) {
                                return Err(hlse::Error::new("media encoding cancelled"));
                            }
                            use hlse::objects::Media as _;
                            crate::package::media::HostMedia.encode_audio(&input, sample_rate)
                        })
                        .map_err(|error| {
                            Error::Invalid(format!("starting the soundtrack's encoding: {error}"))
                        })?;
                    Some((samples, thread))
                }
                None => None,
            };
            self.encoding.insert(
                row.slot,
                Encoding {
                    request: row.request,
                    muxing,
                    cancelled,
                    units: Vec::new(),
                    track,
                },
            );
        }
        let frame_bytes = width * height * 3;
        for (first, count) in frames {
            let pixels = self.read_rows(
                &rgb,
                first as usize * frame_bytes,
                count as usize * frame_bytes,
            )?;
            let Some(encoding) = self.encoding.get_mut(&row.slot) else {
                break;
            };
            let frame_rate = encoding.muxing.frame_rate;
            let (width, height) = (width as u32, height as u32);
            let cancelled = Arc::clone(&encoding.cancelled);
            let unit = std::thread::Builder::new()
                .name("media-encode".to_owned())
                .spawn(move || {
                    if cancelled.load(Ordering::Acquire) {
                        return Err(hlse::Error::new("media encoding cancelled"));
                    }
                    use hlse::objects::Media as _;
                    crate::package::media::HostMedia
                        .encode_video(&pixels, width, height, count, frame_rate)
                })
                .map_err(|error| Error::Invalid(format!("starting a unit's encoding: {error}")))?;
            encoding.units.push((first, count, unit));
        }
        Ok(())
    }

    /// `bytes` bytes of `tensor`, a contiguous buffer on the runner's device, from byte
    /// `offset`, read to the host.
    fn read_rows(&self, tensor: &Tensor, offset: usize, bytes: usize) -> Result<Vec<u8>> {
        let stream = self.stream.as_ref().ok_or(Error::State(
            "a runner that holds no device reads no buffer",
        ))?;
        let mut host = vec![0u8; bytes];
        // The source lies in the buffer the runner holds, written by calls the stream ordered
        // before.
        let from =
            super::span(tensor, (offset + bytes) as u64)?.slice(offset as u64, bytes as u64)?;
        platform::copy_to_host(&mut host, &from, stream)?;
        Ok(host)
    }

    /// The bytes of `tensor`, a contiguous buffer on the runner's device, read to the host.
    fn read(&self, tensor: &Tensor) -> Result<Vec<u8>> {
        let stream = self.stream.as_ref().ok_or(Error::State(
            "a runner that holds no device reads no buffer",
        ))?;
        let size = bytes(tensor);
        let mut host = vec![0u8; size as usize];
        // The source is the buffer the runner holds, written by calls the stream ordered before.
        platform::copy_to_host(&mut host, &super::span(tensor, size)?, stream)?;
        Ok(host)
    }
}

/// The MP4 of `decoded`'s frames `rgb` and soundtrack `pcm` as `muxing` states: the frames
/// encoded to H.264 at its frame rate, the soundtrack to AAC at its sample rate, multiplexed by
/// the base's media child (`crate::package::media::HostMedia`).
///
/// # Errors
///
/// A container other than the base's MP4, or media the codec refuses.
fn mp4(decoded: &Decoded, muxing: &Muxing, rgb: &[u8], pcm: &[u8]) -> Result<Vec<u8>> {
    use hlse::objects::Media as _;

    if muxing.content_type != MP4 {
        return Err(Error::Unsupported(format!(
            "the model's processor muxes into `{}`, and the base writes `{MP4}` alone",
            muxing.content_type
        )));
    }
    let media = crate::package::media::HostMedia;
    let failed = |error: hlse::Error| Error::Invalid(format!("muxing the video: {error}"));

    // The frames encode as consecutive units of their own, each an H.264 session that starts
    // at a key frame, on threads of their own beside the soundtrack's: an encoder session
    // scales over few threads at this raster, so several at once take a fraction of one
    // session's time over the whole video. The container plays the units in order.
    let frames = decoded.frames as usize;
    let frame_bytes = decoded.width as usize * decoded.height as usize * 3;
    let units = ENCODE_UNITS.min(frames.max(1));
    let per = frames.div_ceil(units);
    let (video, audio) = std::thread::scope(|scope| {
        let encodes: Vec<_> = (0..frames)
            .step_by(per.max(1))
            .map(|first| {
                let count = per.min(frames - first);
                let pixels = &rgb[first * frame_bytes..(first + count) * frame_bytes];
                scope.spawn(move || {
                    media.encode_video(
                        pixels,
                        decoded.width,
                        decoded.height,
                        count as u32,
                        muxing.frame_rate,
                    )
                })
            })
            .collect();
        let audio = media.encode_audio(pcm, muxing.sample_rate);
        let video: hlse::Result<Vec<Vec<u8>>> = encodes
            .into_iter()
            .map(|encode| {
                encode
                    .join()
                    .unwrap_or_else(|_| Err(hlse::Error::new("an encoding thread panicked")))
            })
            .collect();
        (video, audio)
    });
    media
        .mux_mp4(
            &video.map_err(failed)?,
            &audio.map_err(failed)?,
            muxing.frame_rate,
            muxing.sample_rate,
        )
        .map_err(failed)
}

/// Whether `units` (each its first frame and its frames) are every frame of a video of `frames`
/// frames, once each, in order.
fn covers(units: &[Unit], frames: u32) -> bool {
    let mut next = 0;
    for (first, count, _) in units {
        if *first != next {
            return false;
        }
        next += count;
    }
    next == frames
}

/// The MP4 of the encoded video `units`, in order, and the soundtrack `pcm` as `muxing` states:
/// `encoded`, its encoding when one ran beside the request's calls, or encoded now.
///
/// # Errors
///
/// A container other than the base's MP4, or media the codec refuses.
fn mux_units(
    muxing: &Muxing,
    units: Vec<Vec<u8>>,
    (pcm, encoded): (&[u8], Option<hlse::Result<Vec<u8>>>),
) -> Result<Vec<u8>> {
    use hlse::objects::Media as _;

    if muxing.content_type != MP4 {
        return Err(Error::Unsupported(format!(
            "the model's processor muxes into `{}`, and the base writes `{MP4}` alone",
            muxing.content_type
        )));
    }
    let media = crate::package::media::HostMedia;
    let failed = |error: hlse::Error| Error::Invalid(format!("muxing the video: {error}"));
    let audio = match encoded {
        Some(encoded) => encoded,
        None => media.encode_audio(pcm, muxing.sample_rate),
    }
    .map_err(failed)?;
    media
        .mux_mp4(&units, &audio, muxing.frame_rate, muxing.sample_rate)
        .map_err(failed)
}

/// The output of a call this rank passes or computed: performed, its one position committed.
fn passed() -> crate::batch::CallOutput {
    let mut output = performed();
    output.committed = 1;
    output
}

/// The units a video's frames are encoded in at once ([`mp4`]).
const ENCODE_UNITS: usize = 4;

impl Held {
    /// The bytes the request's buffers and prompt take of the region they are allocated in:
    /// each tensor in whole allocator blocks.
    fn bytes(&self) -> u64 {
        self.workspace
            .iter()
            .map(|(_, tensor)| tensor)
            .chain([&self.ids, &self.offsets])
            .map(|tensor| bytes(tensor).max(1).next_multiple_of(ALIGNMENT))
            .sum()
    }
}

/// The buffers of `media`'s calls, as `model`'s workspace states them, allocated in the context
/// installed on the thread, and its prompt's ids: zeroed on `stream`, and on a meta context
/// left as they are.
fn allocate(model: &PackageModel, media: &Arc<Media>, stream: Option<&Stream>) -> Result<Held> {
    let mut workspace = Vec::new();
    let mut decodings = Vec::new();
    for buffer in model.workspace(media)? {
        if let Some(decoding) = buffer.decoding {
            decodings.push((workspace.len(), decoding));
        }
        let dtype = crate::package::element(buffer.dtype);
        let tensor = ops::empty(buffer.extents.clone(), dtype)?;
        if let Some(stream) = stream {
            // The tensor was just allocated; nothing else addresses it yet.
            drop(platform::fill_u8(
                &super::span(&tensor, bytes(&tensor))?,
                0,
                stream,
            )?);
        }
        workspace.push((buffer.name, tensor));
    }

    let tokens = media.prompt.len();
    let ids = upload(&media.prompt, stream)?;
    let offsets = upload(&[0, u32::try_from(tokens).unwrap_or(u32::MAX)], stream)?;
    Ok(Held {
        request: RequestId(0),
        workspace,
        decodings,
        ids,
        offsets,
    })
}

/// The call of `function` at `index` of `media` as a captured bucket computes it (module
/// documentation, "Captured calls"): lent the captured state `state` of `contexts` in place of the
/// request's contexts, and no other buffer of the request's and no prompt ids.
///
/// # Errors
///
/// The model's refusal of the record's workspace, or a content context it states no buffer of.
fn captured(
    model: &PackageModel,
    (contexts, state): (&[ContextLayout], &[Option<Tensor>]),
    function: &str,
    (media, index): (Arc<Media>, u32),
) -> Result<MediaCall> {
    let workspace = model.workspace(&media)?;

    let contexts = contexts
        .iter()
        .zip(state)
        .map(|(context, state)| {
            let halves = match (state, context.is_overwrite(), context.is_content()) {
                (Some(state), true, _) => (None, Some(state.clone())),
                (Some(state), false, true) => {
                    let buffer = workspace
                        .iter()
                        .find(|buffer| buffer.name == context.name)
                        .ok_or_else(|| {
                            Error::Invalid(format!(
                                "the model states no buffer of the context `{}` of a captured call",
                                context.name
                            ))
                        })?;
                    let elements = buffer.extents.iter().product::<usize>();
                    let rows = state
                        .narrow(0, 0, elements)
                        .and_then(|rows| rows.reshape(buffer.extents.clone()))
                        .map_err(|error| Error::Invalid(error.to_string()))?;
                    (Some(rows.clone()), Some(rows))
                }
                _ => (None, None),
            };
            Ok((context.name.clone(), halves.0, halves.1))
        })
        .collect::<Result<Vec<_>>>()?;
    Ok(MediaCall {
        function: function.to_owned(),
        media: Some(media),
        index,
        ids: None,
        offsets: None,
        contexts,
        workspace: Vec::new(),
    })
}

/// What a call of `function` at `index` of `media` is lent (module documentation): each
/// overwritten context's page of `pages`, each context keyed by content its rows among `held`'s
/// buffers, and `held`'s buffers and prompt.
fn lent(
    contexts: &[ContextLayout],
    pages: &[Option<Tensor>],
    held: &Held,
    media: &Arc<Media>,
    (function, index): (&str, u32),
) -> MediaCall {
    let buffer = |name: &str| {
        held.workspace
            .iter()
            .find(|(held, _)| held == name)
            .map(|(_, tensor)| tensor.clone())
    };
    let contexts = contexts
        .iter()
        .zip(pages)
        .map(|(context, page)| {
            let halves = match (context.is_overwrite(), context.is_content()) {
                (true, _) => (None, page.clone()),
                (false, true) => {
                    let rows = buffer(&context.name);
                    (rows.clone(), rows)
                }
                (false, false) => (None, None),
            };
            (context.name.clone(), halves.0, halves.1)
        })
        .collect();
    MediaCall {
        function: function.to_owned(),
        media: Some(Arc::clone(media)),
        index,
        ids: Some(held.ids.clone()),
        offsets: Some(held.offsets.clone()),
        contexts,
        workspace: held.workspace.clone(),
    }
}

impl Forward for MediaRunner {
    /// None: the runner captures its buckets itself, at its warm-up (`Runner::warm`), every rank
    /// of its group at the same point, the first uses of their native kernels planned at the
    /// rank's load (`MediaRunner::plan_load`).
    fn buckets(&self) -> Vec<Bucket> {
        Vec::new()
    }

    /// The captured call [`MediaRunner::computed`] states, over the captured state; it outputs
    /// nothing but what it writes there, and keeps the rows the call finished
    /// ([`MediaRunner::finishing`]).
    fn forward(&self, bucket: &Bucket) -> Result<Vec<Tensor>> {
        let call = self.computed(bucket)?;
        *self.finishing.borrow_mut() = self.model.call_media(&call)?;
        Ok(Vec::new())
    }

    /// Nothing: a media call's bucket has no input tensors, its host values being its forward's.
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
        Ok(Box::new(HostForward::new(graphs, self.model.packages())))
    }

    fn warm(&mut self) -> Result<()> {
        self.warm_buckets()
    }

    fn prepare_inputs(&mut self, batch: &ScheduleOutput, _tables: &PageTable) -> Result<Bucket> {
        Err(Error::Unsupported(format!(
            "batch {} is a media call, which prepares inputs through MediaRunner::replays",
            batch.id.0
        )))
    }

    /// Starts a batch whose one call replays its bucket's graph ([`MediaRunner::start_call`]).
    fn start(
        &mut self,
        batch: &Arc<ScheduleOutput>,
        _tables: &PageTable,
        copies: &mut Option<Event<Pending>>,
        resume: crate::error::Waker,
    ) -> Result<bool> {
        let [row] = batch.media.as_slice() else {
            return Ok(false);
        };
        if !batch.shape.is_media() {
            return Ok(false);
        }
        self.start_call((batch.id, &batch.function), row, copies, resume)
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
        // A started call's device work ended: its landing observed it, or states why it could
        // not be observed, which fails the batch: its end is unknown.
        if let Some((row, landed, finished)) = self.started.remove(&batch.id) {
            let end = lock(&landed)
                .take()
                .unwrap_or_else(|| Err("the call was ended before its landing".to_owned()))
                .map_err(|error| {
                    Error::Invariant(format!("the device failed the call: {error}"))
                })?;
            // The frames the call finished are on the device now, and their units start encoding.
            // A started call is a model-parallel block's: every rank of the block computed it.
            let computing = self
                .placements
                .get(batch.function.as_ref())
                .map(|placement| placement.computing(None))
                .unwrap_or_default();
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
        if !batch.shape.is_media() {
            return Err(Error::Invalid(format!(
                "batch {} is a token step, which a media runner serves none of",
                batch.id.0
            )));
        }
        let function = batch.function.clone();
        let batch_id = (batch.media.len() == 1).then_some(batch.id.0);
        let calls = batch
            .media
            .iter()
            .map(|row| {
                self.call(batch_id, &function, row).or_else(|error| {
                    // Logged where it fails: the request's other ranks may wait on this one's
                    // collectives until the stall bound ends the epoch, before the call's joined
                    // output reports it.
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
        // The calls ran on the runner's stream: the batch ends once the device passed them.
        let end = self.behind()?.wait()?;
        Ok(end.map(|()| BatchOutput {
            calls,
            ..BatchOutput::default()
        }))
    }

    fn write_tables(&mut self, tables: &PageTable) -> Result<Event<Pending>> {
        // A slot whose live pages the arena gave back holds no request: its buffers go with it.
        for entry in tables.pending() {
            if entry.position == 0 && entry.pages.is_empty() {
                self.held.remove(&entry.slot);
                self.conditions.remove(&entry.slot);
                self.progress.remove(&entry.slot);
                self.encoding.remove(&entry.slot);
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

    fn copy(&mut self, copies: &[crate::storage::pool::BlockCopy]) -> Event<Pending, Result<()>> {
        let mut copied = Event::empty();
        let issued = (|| -> Result<()> {
            if let Some(copy) = copies.iter().find(|copy| copy.encodings.is_some()) {
                return Err(Error::Unsupported(format!(
                    "the copies of request {} read a block of another encoding, which the arena \
                     does not convert",
                    copy.request.0
                )));
            }
            let pages: Vec<(storage::runtime::Page, storage::runtime::Page)> = copies
                .iter()
                .flat_map(|copy| copy.pages.iter().copied())
                .collect();
            for issued in lock(&self.cache).copy(&pages, self.stream.as_ref())? {
                copied.join(issued);
            }
            Ok(())
        })();
        let mut pending = Event::pending(issued, Vec::new(), Vec::new());
        pending.join(copied);
        pending
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn dropping_encoding_cancels_and_joins_encode_threads() {
        let cancelled = Arc::new(AtomicBool::new(false));
        let exited = Arc::new(AtomicBool::new(false));
        let (started_tx, started_rx) = crossbeam_channel::bounded(1);

        let thread_cancelled = Arc::clone(&cancelled);
        let thread_exited = Arc::clone(&exited);
        let handle = std::thread::spawn(move || {
            let _ = started_tx.send(());
            while !thread_cancelled.load(Ordering::Acquire) {
                std::thread::yield_now();
            }
            thread_exited.store(true, Ordering::Release);
            Ok(Vec::new())
        });
        started_rx.recv().unwrap();

        let encoding = Encoding {
            request: RequestId(1),
            muxing: Muxing {
                content_type: "video/mp4".to_owned(),
                frame_rate: 24,
                sample_rate: 0,
            },
            cancelled: Arc::clone(&cancelled),
            units: vec![(0, 1, handle)],
            track: None,
        };
        drop(encoding);

        assert!(cancelled.load(Ordering::Acquire));
        assert!(
            exited.load(Ordering::Acquire),
            "dropping Encoding must join all spawned encode threads before returning"
        );
    }
}
