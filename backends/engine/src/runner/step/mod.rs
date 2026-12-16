//! `ModelRunner`: the runner of every causal language model.
//!
//! The runner holds its model through `crate::package::PackageModel` and never names a concrete one.
//! It owns the input tensors its forwards read, the request slots' device state and the
//! sampler over it, and its [`Graphs`]; it borrows the key/value cache, the recurrent state's
//! blocks included, as tensors its owner lends.
//!
//! The runner is structured into four step-execution stage modules: [`plan`] (rank wiring, expert
//! exchange, and pipeline parts), [`stage`] (columns, multimodal content staging, and slot state),
//! [`execute`] (forward/graph replay and step probes), and [`commit`] (slot commit, device-to-host
//! readback, and output assembly).
//!
//! ## The forward
//!
//! One function computes every bucket, on the meta device for the profile run, under a capture,
//! and again before each replay ([`Forward::forward`]). It is tensor operations and model calls
//! over the input tensors alone:
//!
//! ```text
//! page tables [layers, slots + 1, w]    ─ index_select(table rows) → Blocks::tables
//! slots' progress, staged rows          → prepare_inputs  → ids, parents, positions, cache
//!                                                            slots, draws, following tokens
//! contexts           [slots + 1, w]     ─ index_select(slot rows) → ForwardBatch::token_history
//! ids, batch, cache, state, record      → Model::forward  → tokens [logits], commit flags,
//!                                                            proposal, hidden [tokens, hidden]
//! hidden, targets (a scoring bucket)    → compute_logits, logprobs, in chunks
//! tokens, flags, proposal, ids          → commit          → the slots' progress and contexts,
//!                                                            committed [rows]
//! a stride above one: the commit's moves → compact_entries, commit_entries → cache
//! ```
//!
//! A bucket's rows are packed (a prompt's chunks, staged by the host) or strided (each row
//! continues from its slot's progress on the device, `columns`): a strided row's tokens are
//! the slot's future tokens, the one the step before committed and the ones a function proposed
//! after it, read on the device, so a step can be issued behind the step it continues. The
//! function chooses the token after every logits row and states which positions stand and what
//! the next step takes after its next token; the commit applies that to the slots' progress on
//! the step's stream, so the host learns only how many positions each row committed and their
//! tokens. Every bucket that draws scores its chosen tokens: whether a row's request asked is not
//! a value a captured graph branches on, and the completion keeps what the batch asked for. The
//! outputs and their order are stated in [`commit`].
//!
//! A model whose layers read token ids (`PackageModel::token_history`) is lent the ids the
//! forward embeds and the `w` ids before each row its history declares, which its slot keeps on
//! the device: the commit appends the ids of the positions the row commits and keeps the last
//! `w`, so a strided row's history follows the drafts that stand without the host
//! (`columns`, token ids).
//!
//! A model that declares an overwritten context is lent the arena's view, which its kernels
//! address by the page columns `prepare_inputs` states from the state table and the request
//! slots' state rings (`hlse::progress`): the ring page that holds each row's state, read and
//! written in place, the pages of the checkpoint the row keeps, and in a bucket of a stride above
//! one the ring pages that keep the state after each earlier token. The commit advances each
//! slot's rotation to the page after its last standing token, so no state is copied. A slot's
//! ring is its live block, which the buffer pool places, and its spare pages, which the runner's
//! step pages hold: before the live block leaves the runner, a lend of the request to another
//! engine or a switch to a shape of other rings, the runner settles the ring, copying the state
//! of a slot whose rotation names a spare into its live block ([`ModelRunner::settle`]).
//!
//! A runner given a content staging ([`ModelRunner::set_content`]) serves prefills with image
//! rows: before the replay each image block the batch carries is encoded into the staging at the
//! block's token rows ([`stage`]), and the forward of every prefill bucket takes the marked
//! rows' embeddings from it and lends the batch its rotary coordinates.
//!
//! ## A step
//!
//! Before a batch, the worker hands the runner the changes of the rank's device block table
//! ([`Runner::write_tables`]) and the copies that start with the batch ([`Runner::copy`]).
//! [`Runner::execute`] then serves the batch over that table:
//!
//! 1. the batch is checked and the smallest captured bucket that holds it is chosen;
//! 2. a staged call that would write an entry that is missing or read-only is refused through the
//!    tables (`stage::refusals`); every token's cache slot in each layer is the device's;
//! 3. the batch's columns are padded to the bucket ([`stage`]);
//! 4. the slots the batch starts a request on are started, and its ban masks copied
//!    ([`stage`]);
//! 5. the batch's page work that precedes the forward is issued ([`PageWork::BeforeReplay`]);
//! 6. the padded columns are written into the input block, with the host values the forward
//!    computes, and the bucket's graph is replayed;
//! 7. the step's outputs are copied to page-locked host memory behind it (`readback`);
//! 8. the point behind that copy is observed, which is the step's end on the runner's stream;
//!    one `CallOutput` per call is assembled from the outputs on the host, in the batch's order,
//!    a refused call's as a failure. The block copies that started beside the batch are no part
//!    of its end: the worker observes theirs apart (`crate::worker`, "Copies").
//!
//! Steps 4 to 7 are issued on one stream in that order, which is the only synchronization
//! between them: the replay reads the slot state, the pooled page tables and the pages as the
//! copies before it left them.
//!
//! ## Steps in flight
//!
//! A batch that overlaps (`ModelRunner::overlaps`: no expert union, no content staging) is served
//! in two turns of the worker. [`Runner::start`] issues steps 1 to 7 and returns; the runner's
//! lander thread waits for the event behind the step's read, reads the step's outputs into the
//! batch's output and wakes the worker, which meanwhile issues its next job, the next step
//! included, on the stream behind it. [`Runner::execute`] of the batch then settles the step with
//! the output the lander assembled: step 8. The host's work for a step (its columns, the forward
//! that writes the host values, the launch) is thus done while the device computes the step
//! before it, as the scheduler's queue depth intends: the next decode reads its input token from
//! the slot state the previous one committed on the device. The step's outputs are read from the
//! host copy, which no later
//! replay writes, and the slot state's staging turns and the input buffer's slots are written
//! again only once the stream has passed the copies that read them.
//!
//! A batch with no rows, which a group with copies queued and no other work is sent,
//! takes only step 8: the table's changes and the copies reached the runner before it, nothing is
//! replayed, and its output names no call.
//!
//! ## Page work
//!
//! The key/value cache belongs to the rank, which two runners of a device may share. The runner
//! takes its tensors at construction and never copies a page: the tables' changes, the moves
//! and copies of pages and the state restores are issued by the rank's arena through its
//! [`PageWorkHook`]. A runner with no hook serves the batches that carry no page work and
//! refuses one that carries some. [`wiring`] builds the runner and the hook from the rank's
//! cache.
//!
//! ## Expert unions
//!
//! A runner whose model's experts are split across ranks is a member of an expert union
//! ([`ModelRunner::join_union`], [`experts`]). Its buckets are captured once per capacity
//! class, with the join bucket beside them. Before the replay of a batch the member agrees
//! the step's capacity with the other members, which blocks until each has entered, and
//! replays the smallest class of its bucket that holds it; a member with no batch is driven
//! by a join batch (`Shape::expert_join`) and replays the join bucket, the forward of one row
//! that holds no token. Everything of a step that can refuse the batch is done before the agreement: once
//! a step is agreed, every member launches it, or the others wait on their devices.
//!
//! ## Shapes
//!
//! What a kernel generation's options fix of the runner is its shape: the buckets and the
//! candidates a scored row reports (`GraphOptions`), with what follows from them (the config,
//! the input layout, the samplers, the ban masks, the content staging) and the graphs captured
//! for them. A
//! generation of other options prepares the shape beside the serving one ([`Runner::reshape`]):
//! its graphs are made over the runner's region or one of their own ([`Graphs::over`]) and
//! every bucket of the shape is captured for them by the worker's capture thread
//! ([`Runner::reshaped_capturer`]), while the serving shape serves. The switch exchanges the two
//! whole at a batch boundary ([`Runner::switch_shape`]), the serving one kept until the commit
//! ([`Runner::commit_shape`]) and served again after a rollback ([`Runner::rollback_shape`]).
//! The request slots' state, the cache and the recurrent state's pages, the page work and the
//! expert union are the runner's whatever shape serves; a step lands with the candidates of the
//! shape that launched it.
//!
//! A model that keeps a recurrent state also steps through the arena's step pages: the spare
//! pages of the request slots' state rings, which the arena lays out at its open for the shape
//! the epoch starts with. A switch between shapes, and a rollback, settles the rings of the
//! shape that served first, so the next one starts every slot's ring at its live block.
//! Each shape holds what its forwards address them through ([`State`]). A shape that steps
//! through more of them (a generation that starts speculating, or speculates over more drafts)
//! holds step pages of its own past the arena's (`KvStorage::shape_pages`): mapped when the
//! shape is prepared and counted in its room, and freed once the last forward of the shape is
//! dropped, after its graphs, whether a commit replaces the shape or a rollback discards it. They
//! live in this process alone: an epoch that starts with such a shape lays its step pages out for
//! it at its open.
//!
//! A slot's future holds as many tokens as the widest stride of the shape it was made for, and,
//! where the shape's verifications read them, the distributions its proposed tokens were drawn
//! from. A shape of a wider stride (a generation that starts speculating, or speculates over more
//! drafts), or one whose verifications read distributions the serving future keeps none of,
//! holds a future of its own, made beside the serving one while that serves
//! ([`Slots::with_future`]); the switch hands each slot's next token to it on the stream, behind
//! the steps launched before, and a rollback hands it back ([`Slots::carry`]), a proposal in the
//! handed-over future being dropped with its distributions, so the slot's next step verifies no
//! drafts.

pub(crate) mod commit;
mod execute;
pub(crate) use self::execute::ShadowProfile;
pub(crate) mod plan;
pub(crate) mod stage;

use self::execute::{at_capacity, check_cache, check_state, refuse_drawn_rows, stated};

use std::cell::{Cell, RefCell};
use std::collections::VecDeque;
use std::sync::{Arc, Mutex};
use std::time::Instant;

use crate::batch::{BatchOutput, ScheduleOutput, Shape as BatchShape, TimingCounters};
use hlse::progress::{KeptEntries, KeptEntriesArgs};
use hlse::sampling::parameters::{PARAMETER_COLUMNS, TEMPERATURE};
use ops::ForwardBatch;
use platform::private::PrivateReservation;
use platform::{Completed, Event, Stream};
use service::span::{self, Stage};
use tensor::{DType, Shape, Tensor};

use self::commit::{Pending, Readback};
use self::plan::{Agreed, Member, Regions, Step};
use self::stage::{Column, ContentState, Layout, Refusal, Slots};
use crate::error::Waker;
use crate::error::{Error, Result};
use crate::runner::buckets::{Bucket, Buckets};
use crate::runner::graphs::Graphs;
use crate::runner::model::{Sampling, Scores};
use crate::runner::policy::{self, Decision, WasmRunner};
use crate::runner::{Forward, GraphOptions, Measure, Runner};
use crate::storage::context;
use crate::storage::pool::{BlockCopy, Blocks, PageTable, View};
use service::lock;

/// The function of a step runner's settle buckets ([`ModelRunner::settle_buckets`]): the settle
/// of its slots' state rings, which it runs eagerly and states for its profiles alone.
pub(crate) const SETTLE: &str = "settle";

/// What a deployment fixes of a causal runner. Immutable once the runner is built.
#[derive(Clone, Debug)]
pub struct StepConfig {
    /// The opaque function names the runner serves, as the scheduler names them in a batch.
    pub functions: Vec<String>,
    /// The buckets the runner captures (`Buckets::for_batch`):
    /// their largest rows and tokens are the batch bound the rank admits.
    pub buckets: Buckets,
    /// Request slots: the rows of the slot state and of the pooled page tables, which hold one
    /// row more, the padding row.
    pub slots: u32,
    /// Tokens of one cache page.
    pub page_size: u32,
    /// The longest key reduction the deployment serves: the attention descriptor's bound,
    /// one value for every step.
    pub max_kv_len: u32,
    /// The most likely tokens a scored row reports beside its own: the deployment's
    /// `max_logprobs`, and zero to report none.
    pub candidates: u32,
    /// When `true`, `cuda_graph_config.prefill_token_sizes` was omitted, so `GraphRunner::warm_up`
    /// captures compact prefill tiers up to `DEFAULT_PREFILL_GRAPH_MAX_TOKENS` and runs larger
    /// prepared prefill tiers eagerly instead of multiplying CUDA graph pool memory.
    pub eager_large_prefill: bool,
}

/// Which part of a batch's page work the rank's cache issues, with what that part reads.
pub(crate) enum PageWork<'a> {
    /// The rank's host [`PageTable`] holding pending position updates since it was last written
    /// ([`PageTable::pending`]): the units the buffer pool allocated are reset and the pooled
    /// page tables' rows that changed are written, before the next forward reads them.
    Tables(&'a PageTable),
    /// The moves of pages that start with the next batch ([`PageTable::start_moves`]): each
    /// page copied to its new place on the runner's stream, ahead of the table write that
    /// repoints it. The hook sets the pending work over the copies' leases and the point recorded
    /// behind them, or leaves `None` when it issued none on a device.
    Moves(
        &'a [(storage::runtime::Page, storage::runtime::Page)],
        &'a mut Option<Event<platform::Pending>>,
    ),
    /// The copies of blocks that start with the next batch ([`PageTable::start_copy`]): each
    /// from its first page to its second. Intra-arena device copies issue immediately into the
    /// given pending work; host-tier copies may be handed off as [`crate::runner::DeferredCopy`]
    /// closures to execute off `hlse.worker.execute` on the rank's copy lander.
    Copies(
        &'a [BlockCopy],
        &'a mut Event<platform::Pending>,
        &'a mut Vec<crate::runner::DeferredCopy>,
    ),
    /// What the forward of the batch reads: its state restores are resolved through the tables,
    /// each a checkpoint's pages and the live pages of the request that continues from it, and
    /// refused where an entry is missing or the live pages are read-only; each checkpoint is
    /// copied into the live pages.
    BeforeReplay(&'a ScheduleOutput, &'a PageTable),
    /// Whether the cache's memory holds the region of this number (`KvStorage::holds`): the
    /// hook sets the flag when it does, and issues nothing.
    Holds(u8, &'a Cell<bool>),
    /// Whether `(from, to)` moves between two active VMM aliases of the same physical handle at
    /// the identical intra-segment offset: sets `(is_alias, zero_copy)`.
    AliasMove(
        storage::runtime::Page,
        storage::runtime::Page,
        &'a Cell<(bool, bool)>,
    ),
    /// Cold-path single-shot forensic snapshot invoked strictly after a step observes
    /// `ErrorCode::NumericalFault`: scans the faulted slots' overwritten states, spare ring pages,
    /// and appended KV blocks on this rank's arena.
    DiagnoseNumericalFault(
        &'a platform::Background,
        &'a PageTable,
        &'a crate::storage::pool::NumericalFaultContext<'a>,
    ),
}

/// The seam through which the rank's cache issues a batch's page work on the runner's stream
/// (`plan::page_work` builds it from the rank's cache).
///
/// The runner calls the hook on the worker thread: with [`PageWork::Tables`] for the changes of
/// the device block table the worker hands it, with [`PageWork::Copies`] for the copies that
/// start with a batch, and for every batch it serves with [`PageWork::BeforeReplay`] after the
/// slot state's writes and before the replay; between batches, with [`PageWork::Holds`] for the
/// regions the worker asks the runner whether it maps.
/// The hook issues on the stream the runner's graphs replay on, or on the rank's copy stream,
/// and waits for nothing but at the end: the stream's order places the table writes, unit resets
/// and state copies ahead of the replay that reads the pooled tables, the planes and the live
/// blocks. A step's completion is returned after the end, so it is behind every copy of its
/// batch.
///
/// A hook's error fails the batch.
pub(crate) type PageWorkHook = Box<dyn FnMut(PageWork<'_>) -> Result<()> + Send>;

/// What the arena lends a runner of a model that keeps a recurrent state
/// (`crate::storage::pool::KvStorage`): the view its overwritten contexts' kernels address
/// pages in, the table `prepare_inputs` states each row's pages from, and the spare pages of the
/// request slots' state rings.
#[derive(Clone)]
pub(crate) struct State {
    /// The arena's view.
    pub(crate) arena: View,
    /// `[slots + 1, columns, fields]` U32: each slot's live page and checkpoints of each layer
    /// field, as page indices at the field's alignment.
    pub(crate) table: Tensor,
    /// `[fields]` U32: each layer field's alignment.
    pub(crate) aligns: Tensor,
    /// `[fields]` I64: the bytes of one page of each layer field.
    pub(crate) bytes: Tensor,
    /// The bytes of the largest page of any layer field: the most of `bytes`.
    pub(crate) page: u64,
    /// `[fields, slots, ring − 1]` I64: each request slot's spare pages of each layer field, the
    /// pages of its state ring past its live block (`hlse::progress::PrepareArgs::spares`);
    /// `None` for a runner of no strided bucket, whose rings are the live blocks alone.
    pub(crate) spares: Option<Tensor>,
    /// The first byte and the end of the mapped step pages `spares` lie in, bytes of the arena:
    /// every spare page lies whole inside them, which each step checks on the device
    /// ([`Column::Bound`]).
    pub(crate) steps: (u64, u64),
    /// The device storage `bytes` and `spares` lie in; `None` for a runner that holds no device.
    pub(crate) constants: Option<Arc<crate::storage::allocation::Storage>>,
    /// The step pages `spares` lie in when the shape holds its own, past the arena's
    /// (`KvStorage::shape_pages`); `None` for the arena's. Every clone holds them, so they
    /// are freed once no forward of the shape is left.
    pub(crate) pages: Option<crate::storage::pool::ShapePages>,
}

impl State {
    /// The pages of a request slot's state ring: its live block and its spares.
    pub(crate) fn ring(&self) -> usize {
        self.spares
            .as_ref()
            .map_or(1, |spares| spares.dims().get(2).copied().unwrap_or(0) + 1)
    }
}

/// Async step-readback and lander-thread pipeline owned by [`ModelRunner`].
struct StepFlight {
    /// The page-locked memory each step's outputs are copied to behind it, which the runner's
    /// lander thread reads them from; `None` for graphs that hold no device.
    readback: Option<Arc<Mutex<Readback>>>,
    /// The steps [`Runner::start`] launched and whose settling turn has not come, oldest first.
    flights: VecDeque<(crate::batch::BatchId, Arc<Landed>)>,
    /// The thread that wakes the worker once a step in `flights` completed on the device,
    /// started with the runner's first such step.
    lander: Option<super::Lander<Landing>>,
}

impl StepFlight {
    fn new(readback: Option<Arc<Mutex<Readback>>>) -> Self {
        Self {
            readback,
            flights: VecDeque::new(),
            lander: None,
        }
    }

    const fn has_device(&self) -> bool {
        self.readback.is_some()
    }

    fn readback(&self) -> Result<&Arc<Mutex<Readback>>> {
        self.readback.as_ref().ok_or(Error::State(
            "the runner's graphs hold no device to read a step from",
        ))
    }

    fn ensure_lander(&mut self) -> Result<()> {
        if self.lander.is_none() {
            self.lander = Some(crate::runner::Lander::spawn(
                "lander",
                "starting a runner's lander thread",
                Landing::land,
            )?);
        }
        Ok(())
    }

    fn submit(
        &mut self,
        batch: &Arc<ScheduleOutput>,
        flight: Flight,
        store: &Arc<crate::stats::Store>,
        resume: Waker,
    ) -> Result<()> {
        let readback = Arc::clone(self.readback()?);
        let landed = Arc::new(Landed::default());
        let landing = Landing::Step {
            flight: Box::new(flight),
            batch: Arc::clone(batch),
            readback,
            store: Arc::clone(store),
            landed: Arc::clone(&landed),
            resume,
        };
        let watched = match &self.lander {
            Some(lander) => lander.submit(landing),
            None => Err(Box::new(landing)),
        };
        // A step no thread lands would never be read: it is read here, which frees its turn,
        // and the batch fails.
        if let Err(boxed) = watched {
            if let Landing::Step {
                flight,
                batch: landed_batch,
                readback,
                store,
                ..
            } = *boxed
            {
                let _ = land(&readback, &store, &landed_batch, *flight);
            }
            return Err(Error::State("a runner's lander thread has stopped"));
        }
        self.flights.push_back((batch.id, landed));
        Ok(())
    }

    /// Hands a launched expert-union join step's stream event and collective lease to the lander
    /// thread so the worker thread never blocks synchronously in `observe()` while GPU kernels
    /// execute.
    fn submit_join(
        &mut self,
        pending: Event<platform::Pending>,
        step_lease: Option<Arc<crate::process::control::collective_lease::StepLeaseGuard>>,
    ) -> Result<()> {
        let landing = Landing::Join {
            pending,
            step_lease,
        };
        let watched = match &self.lander {
            Some(lander) => lander.submit(landing),
            None => Err(Box::new(landing)),
        };
        if let Err(boxed) = watched {
            if let Landing::Join {
                pending,
                step_lease,
            } = *boxed
            {
                let _ = pending.wait();
                drop(step_lease);
            }
            return Err(Error::State("a runner's lander thread has stopped"));
        }
        Ok(())
    }

    fn take_landed(
        &mut self,
        batch: &ScheduleOutput,
    ) -> Option<Result<Event<Completed, BatchOutput>>> {
        // Expert-join batches carry the union round in `batch.id` (a separate namespace from
        // scheduler `BatchId`s) and empty carrier batches never enter `self.flights`.
        if batch.shape.is_expert_join() || (batch.requests.is_empty() && batch.columns.calls() == 0)
        {
            return None;
        }
        let pos = self
            .flights
            .iter()
            .position(|(held, _)| *held == batch.id)?;
        let (_, landed) = self.flights.remove(pos)?;
        Some(lock(&landed.0).take().unwrap_or(Err(Error::State(
            "a step's settling turn came before its lander landed it",
        ))))
    }
}

/// The runner of a causal language model (module documentation).
pub struct ModelRunner {
    /// Active serving shape: model, config, graphs, input layout, slot state, buckets, runner
    /// policy, content staging, draft-retention flags, and recurrent-state handle — exchanged
    /// atomically with `shapes` on shape switches.
    active: Form,
    /// How the forwards of each function of a model of blocks are partitioned: the axes of the
    /// function's block and the rank's groups along them, which every forward of the function
    /// binds first (`process::ranks::blocks::partitionings`); empty for a whole model, whose
    /// runner binds its worker group's one axis once.
    partitionings:
        std::collections::BTreeMap<String, crate::process::topology::ranks::Partitioning>,
    /// Default axis order bound onto every `PackageModel` of a whole-model runner when it carries
    /// multiple collective axes (such as `[Axis::Tensor, Axis::Experts]` in an expert union).
    default_axes: Option<Vec<hlse::mesh::Axis>>,
    /// The model's appended contexts, as the arena lends them, in class order: each one's page
    /// tables `[layers, slots + 1, width]` with their writable bits.
    cache: Vec<Blocks>,
    /// The bytes of the arena's region it holds now, which every step is staged with
    /// ([`Column::Bound`]): what its tables' entries may name.
    extent: crate::storage::pool::Extent,
    /// The rank's arena, which a shape that steps through more step pages than it laid out takes
    /// its own from (`ModelRunner::shape_state`); `None` for a runner built over an arena it does
    /// not share ([`ModelRunner::over`]).
    arena: Option<Arc<Mutex<crate::storage::pool::KvStorage>>>,
    /// What issues a batch's page work; `None` for a runner that serves no batch with any.
    page_work: Option<PageWorkHook>,
    /// Whether the runner decided to execute the step [`ModelRunner::choose`] chose last
    /// rather than replay its graph.
    eager: Cell<bool>,
    /// WasmRunner decision cached by [`Runner::missing_buckets`] for `batch.id.0` so
    /// [`ModelRunner::choose`] never runs the deployment's runner policy twice for one batch.
    cached_decision: RefCell<Option<(u64, Decision)>>,
    /// What the member of the union lends the runner's forwards: the transport's regions, with
    /// which every forward instance of the runner shapes its exchange.
    regions: Option<Regions>,
    /// The stream the graphs replay on; `None` for graphs that hold no device.
    stream: Option<Stream>,
    /// Async readback ring, in-flight launched batches, and dedicated lander thread.
    flight: StepFlight,
    /// Live shape-update two-phase slot (`prepared` / `kept` [`Form`]).
    shapes: super::Staged<Form>,
    /// Live model-update two-phase slot (`prepared` / `kept` [`ModelRunner`] writer instance).
    models: super::Staged<Box<ModelRunner>>,
    /// Slot-owned metrics store recording per-step GPU queue/exec/gap timings.
    store: Arc<crate::stats::Store>,
    /// Per-slot dirty flag tracking whether the slot has executed a strided step (`stride > 1`)
    /// since its last [`Slots::start`] or [`ModelRunner::settle`], and may therefore have a
    /// non-zero state-ring rotation on the device. Slots that only ran prefill (`stride == 0`) or
    /// unit-stride decode (`stride == 1`) stay at rotation 0, letting [`Runner::settle_slot`] skip
    /// the no-op CUDA copy and stream wait on prefill-only cards.
    slot_rotated: RefCell<Vec<bool>>,
    /// Pre-staged inputs from [`Runner::prepare_batch`] awaiting the cross-host prepare barrier
    /// decision, consumed by [`ModelRunner::launch`] or discarded by [`Runner::abort_prepared`].
    staged: Option<StagedBatch>,
    /// This rank's member of the expert union, for a model whose experts are split across
    /// ranks. Declared last so `active`, `regions`, `shapes`, and `models` drop every lease over
    /// the transport's views before `Member` / `Transport` drops (avoiding active-lease retention
    /// if a runner unwinds without calling [`Runner::leave_union`]).
    union: Option<Member>,
}

/// Pre-collective staged batch state produced by [`ModelRunner::prepare_batch`] and consumed by
/// [`ModelRunner::launch`] once the cross-host prepare barrier releases.
struct StagedBatch {
    batch_id: crate::batch::BatchId,
    base: Bucket,
    refused: Vec<Refusal>,
}

/// One shape of a runner: what a kernel generation's options fix of it, and the graphs captured
/// for them (module documentation, "Shapes"), which a switch exchanges whole.
pub(in crate::runner) struct Form {
    model: Arc<crate::package::PackageModel>,
    config: StepConfig,
    graphs: Graphs,
    layout: Layout,
    slots: Slots,
    buckets: Buckets,
    policy: Arc<Mutex<WasmRunner>>,
    content: Option<ContentState>,
    /// Whether the writer of each appended context keeps a verification's drafts under the
    /// shape's model's kernels.
    drafts: Vec<bool>,
    /// What the shape's forwards address a recurrent state through, with the step pages the
    /// shape holds of its own when it steps through more than the arena laid out
    /// (`ModelRunner::shape_state`). Declared after `graphs`, so a shape's graphs are released
    /// before the pages they were captured over.
    state: Option<State>,
}

impl Form {
    /// Clones this shape's shared views onto `graphs` with `model` for a capture/planning instance.
    fn for_capture(&self, model: Arc<crate::package::PackageModel>, graphs: Graphs) -> Self {
        Self {
            model,
            config: self.config.clone(),
            graphs,
            layout: self.layout.clone(),
            slots: self.slots.shared(),
            buckets: self.buckets.clone(),
            policy: Arc::clone(&self.policy),
            content: self.content.clone(),
            drafts: self.drafts.clone(),
            state: self.state.clone(),
        }
    }
}

/// A step the runner launched and has not landed: what its landing reads beside its batch.
struct Flight {
    /// The bucket that served the batch.
    bucket: Bucket,
    /// The calls refused before the step was issued, by their index among the batch's calls.
    refused: Vec<Refusal>,
    /// The step's outputs (`output`).
    pending: Pending,
    /// The candidates each scored row of the step reports: the shape's that launched it, which a
    /// switch between its launch and its landing does not change.
    candidates: u32,
    /// The vocabulary of the model that launched the step: a token at or past it is no token.
    vocabulary: u32,
    /// When the runner took the batch, and when it launched the step.
    started: Instant,
    launched: Instant,
    /// Recycled GPU timing events recorded around the step's forward launch (`start`, `end`,
    /// host `launch_done`) for per-batch 3-stage GPU timing on landing.
    timing: Option<(platform::CudaEvent, platform::CudaEvent, Instant)>,
    /// Expert-union collective step lease retained until GPU execution and D2H readback land,
    /// allowing overlapped pipelined rounds on expert unions without premature lease release.
    step_lease: Option<Arc<crate::process::control::collective_lease::StepLeaseGuard>>,
}

/// The outputs of a step the runner's lander thread landed, which the batch's settling turn
/// takes ([`Runner::execute`]), with the observed end of the step.
#[derive(Default)]
struct Landed(Mutex<Option<Result<Event<Completed, BatchOutput>>>>);

/// Work the runner's lander thread settles off the worker thread: either a real step's flight
/// (readback + decode + worker wake) or an expert-union join step's stream completion and
/// collective step lease release.
enum Landing {
    Step {
        flight: Box<Flight>,
        batch: Arc<ScheduleOutput>,
        readback: Arc<Mutex<Readback>>,
        store: Arc<crate::stats::Store>,
        landed: Arc<Landed>,
        resume: Waker,
    },
    Join {
        pending: Event<platform::Pending>,
        step_lease: Option<Arc<crate::process::control::collective_lease::StepLeaseGuard>>,
    },
}

impl Landing {
    /// Waits until the device completed the step and its outputs reached the host; assembles the
    /// batch's output, leaves it for the settling turn, and wakes the worker. The block copies
    /// that started with the batch are not waited for: their end is observed apart from the
    /// step's (`crate::worker`, "Copies"). Both the device wait and host decoding run lock-free,
    /// so the worker thread never contends on `self.readback` while issuing subsequent steps.
    fn land(self) {
        match self {
            Self::Step {
                flight,
                batch,
                readback,
                store,
                landed,
                resume,
            } => {
                let output = land(&readback, &store, &batch, *flight);
                *lock(&landed.0) = Some(output);
                (resume)();
            }
            Self::Join {
                pending,
                step_lease,
            } => {
                let _ = pending.wait();
                drop(step_lease);
            }
        }
    }
}

/// Lands `flight`, the step a runner launched for `batch`: waits until the device completed it
/// and its outputs reached `readback`'s host memory (without holding `readback`'s mutex), and
/// assembles one `CallOutput` per call, in the batch's order, a refused call's as a failure.
/// Returns the outputs with the observed end of the step.
fn land(
    readback: &Mutex<Readback>,
    store: &crate::stats::Store,
    batch: &ScheduleOutput,
    flight: Flight,
) -> Result<Event<Completed, BatchOutput>> {
    let Flight {
        bucket,
        refused,
        pending,
        candidates,
        vocabulary,
        started,
        launched,
        timing,
        step_lease,
    } = flight;

    let observed = pending.read_with(readback, |read| {
        let read = commit::read(&bucket, candidates, read)?;
        let calls = commit::calls_output(&batch.columns, &bucket, vocabulary, candidates, &read)?;
        Ok((calls, read.refused.to_vec()))
    })?;
    // Release any expert-union collective step lease strictly after the GPU forward and D2H
    // readback have completed on this rank.
    drop(step_lease);
    let (end, (mut calls, denied)) = observed.split();
    let landed = *end.value();
    let gpu_timing = timing.and_then(|(start_ev, end_ev, launch_done)| {
        Readback::complete_timing(readback, start_ev, end_ev, launch_done, landed)
    });
    let gpu_exec_us = gpu_timing.map_or(0, |(_, gpu_exec_s, _)| {
        if gpu_exec_s.is_finite() && gpu_exec_s > 0.0 {
            (gpu_exec_s * 1_000_000.0).round() as u64
        } else {
            0
        }
    });
    if let Some((queue_delay_s, gpu_exec_s, inter_step_gap_s)) = gpu_timing {
        store.record_gpu_step(queue_delay_s, gpu_exec_s, inter_step_gap_s);
    }
    span::end(Stage::CopyOut, batch.id.0);
    let _postprocess = span::enter(Stage::Postprocess, batch.id.0);

    commit::refuse(&mut calls, &refused);
    commit::deny(&mut calls, &batch.columns, &denied);

    let host = launched.duration_since(started) + landed.elapsed();
    Ok(end.map(|_| BatchOutput {
        calls,
        timing: TimingCounters {
            // The worker states the wait it saw before it called the runner.
            queued_us: 0,
            device_us: landed.duration_since(launched).as_micros() as u64,
            gpu_exec_us,
            // Nothing is transferred for a completion: the scheduler reads it here.
            copy_us: 0,
            host_us: host.as_micros() as u64,
        },
        forward_stats: None,
    }))
}

impl ModelRunner {
    /// Attaches the slot-owned stats store so landed steps record GPU timing histograms there.
    pub(crate) fn set_store(&mut self, store: Arc<crate::stats::Store>) {
        self.store = store;
    }

    /// Partitions the forwards of each function of a model of blocks along its block's axes
    /// (`process::ranks::blocks::partitionings`), which each forward of the function binds
    /// before it computes.
    pub(crate) fn set_partitionings(
        &mut self,
        partitionings: std::collections::BTreeMap<
            String,
            crate::process::topology::ranks::Partitioning,
        >,
    ) {
        self.partitionings = partitionings;
    }

    /// Sets the default axis order for a whole-model runner whose contexts hold multiple axes
    /// (such as `[Axis::Tensor, Axis::Experts]` in an expert union) and binds it onto the active
    /// model immediately.
    pub(crate) fn set_default_axes(&mut self, axes: Vec<hlse::mesh::Axis>) {
        self.active.model.partition(Some(axes.clone()));
        self.default_axes = Some(axes);
    }

    /// Binds the partitioning of `function`'s forwards, when the model's blocks state one: the
    /// graphs' contexts take the block's groups along its axes and the model host the axes'
    /// order, so the model's collectives along an axis resolve to that axis's group.
    pub(super) fn partition(&self, function: &str) -> Result<()> {
        if let Some(partitioning) = self.partitionings.get(function) {
            self.active
                .graphs
                .set_axes(partitioning.members.clone())
                .map_err(|error| Error::Invariant(format!("binding {function}'s axes: {error}")))?;
            self.active.model.partition(Some(partitioning.axes.clone()));
        } else if let Some(axes) = &self.default_axes {
            self.active.model.partition(Some(axes.clone()));
        }
        Ok(())
    }
}

impl ModelRunner {
    /// The bounds every step of the runner is staged with ([`Column::Bound`]): the arena's held
    /// extent now, then the first byte and the live mapped end of the step pages its state's spare
    /// pages lie in (none for a runner of no recurrent state, which keeps no spare page).
    fn bounds(&self) -> [u64; stage::BOUNDS] {
        let (first, end) = match self.active.state.as_ref() {
            Some(state) if state.pages.is_some() => state.steps,
            Some(state) => (state.steps.0, self.extent.step_end().min(state.steps.1)),
            None => (0, 0),
        };
        [self.extent.bytes(), first, end]
    }

    /// The inputs of a join (`forward`): an empty batch over one padding row (zero calls, zero
    /// live tokens, zero `count` so `prepare_inputs` writes `seq_lens = [0]` and attention issues
    /// no KV loads on the unbacked padding row) so routed layers dispatch no local route while
    /// participating in the expert union's exchange.
    fn join_inputs(&self, columns: &mut [u8]) -> Result<()> {
        let joined = Bucket::step("", crate::batch::StepMode::DECODE_GREEDY, 1, 1);
        let empty = stage::join(self.active.config.page_size, self.active.config.max_kv_len);
        stage::fill(
            (
                &self.active.layout,
                self.active.config.slots,
                self.active.model.vocabulary(),
                self.bounds(),
            ),
            &empty,
            &joined,
            columns,
        )?;
        Ok(())
    }

    /// The bytes of the input tensors of a runner under `config`, whatever its model: the
    /// `inputs` its [`Graphs`] are made with.
    ///
    /// # Errors
    ///
    /// [`Error::Invalid`] for a config with no bucket.
    pub fn input_bytes(config: &StepConfig, _model: &crate::package::PackageModel) -> Result<u64> {
        Ok(stated(config)?.1.bytes())
    }

    /// The pages of a request slot's state ring under `config` (`hlse::progress`): the
    /// tokens of a row of its widest strided bucket, one for a runner of no strided bucket,
    /// whose rows each keep their state in their live block alone.
    pub(crate) fn ring(config: &StepConfig) -> u32 {
        config
            .buckets
            .iter()
            .filter(|bucket| bucket.stride() > 1)
            .map(|bucket| bucket.stride())
            .max()
            .unwrap_or(1)
    }

    /// The step pages a runner of `config` needs of the arena (`crate::storage::pool::step`): the
    /// spare pages of every request slot's state ring ([`Self::ring`]), for a model that keeps a
    /// recurrent state (`stateful`).
    pub(crate) fn step_counts(
        config: &StepConfig,
        stateful: bool,
    ) -> crate::storage::pool::StepCounts {
        let spares = Self::ring(config) - 1;

        crate::storage::pool::StepCounts {
            pages: if stateful { config.slots * spares } else { 0 },
        }
    }
    /// The function names a runner of `model` over `buckets` serves (`Buckets::functions`).
    pub(crate) fn served_functions(
        buckets: &Buckets,
        _model: &crate::package::PackageModel,
    ) -> Vec<String> {
        buckets.functions()
    }

    /// The bytes of device memory the request slots' state takes for a runner of `model` under
    /// `config`: the count and bias tables over the model's vocabulary, the commit state, the
    /// ban masks, the contexts where its forwards read them, and the draft distributions where
    /// its verifications read them, which the runner allocates when its graphs hold a device.
    ///
    /// # Errors
    ///
    /// [`Error::Invalid`] for a config with no bucket.
    pub(crate) fn slot_bytes(
        config: &StepConfig,
        model: &crate::package::PackageModel,
    ) -> Result<u64> {
        let layout = stated(config)?.1;

        Ok(Slots::bytes(
            config.slots,
            model.vocabulary(),
            layout.logits() as u32,
            layout.width() as u32,
            (model.token_history(), model.keeps_distributions()),
        ))
    }

    /// A runner of `model` under `config`.
    ///
    /// - `graphs` are made for [`ModelRunner::input_bytes`] bytes of input tensors.
    /// - `stream` is the stream `graphs` replay on, on which the runner issues the slot
    ///   state's writes; `None` for graphs that serve no device (`Graphs::meta` and
    ///   `Graphs::load_planning`), whose runner holds meta slot, cache and state tensors and
    ///   allocates no serving device state.
    /// - `cache` is the model's appended contexts, in class order, as the rank's arena lends
    ///   them: each one's page tables `[layers, slots + 1, width]` U32, row `slot - 1` holding
    ///   the pages of the request on that slot and the last row naming no page, with their
    ///   writable bits, its per-page state and the workspace. A forward gathers its rows'
    ///   tables from them.
    /// - `state` is what the arena lends a model that keeps a recurrent state ([`State`]).
    /// - `extent` is the arena's held extent, which every step is staged with ([`Column::Bound`]).
    ///
    /// The caller keeps the memory of `cache` and `state` valid and at its addresses for as
    /// long as the runner exists, and writes it only on `stream`.
    ///
    /// # Errors
    ///
    /// [`Error::Invalid`] for a bucket that is no causal forward, input tensors `graphs` do
    /// not hold, a stream without a device or the reverse, a cache that is not the model's
    /// layers over `config`'s page size and slots, or a state lent exactly when the model keeps
    /// none; the refusals of the slot state's allocation and of the sampler.
    pub(crate) fn new(
        background: &platform::Background,
        model: Arc<crate::package::PackageModel>,
        config: StepConfig,
        graphs: Graphs,
        stream: Option<Stream>,
        (cache, state, extent): (Vec<Blocks>, Option<State>, crate::storage::pool::Extent),
    ) -> Result<Self> {
        for bucket in config.buckets.iter() {
            bucket.causal_lm()?;
        }
        let (buckets, layout) = stated(&config)?;

        if graphs.serves_device() != stream.is_some() {
            return Err(Error::Invalid(
                "a causal runner takes the stream of its graphs, and none for graphs that serve \
                 no device"
                    .into(),
            ));
        }
        check_cache(&model, &config, &cache)?;
        check_state(&model, state.as_ref())?;
        // The state's constants are device memory the runner holds exactly when it computes on a
        // device: a captured forward reads them at fixed addresses.
        if state
            .as_ref()
            .is_some_and(|state| state.constants.is_some() != stream.is_some())
        {
            return Err(Error::Invalid(
                "a runner's recurrent-state constants lie on a device exactly when it has a stream"
                    .into(),
            ));
        }

        let vocabulary = model.vocabulary();
        let slots = Slots::new(
            stream.clone().map(|stream| (background, stream)),
            config.slots,
            vocabulary,
            layout.logits() as u32,
            layout.width() as u32,
            (model.token_history(), model.keeps_distributions()),
        )?;
        if config.candidates > vocabulary {
            return Err(Error::Invalid(format!(
                "{} reported candidates of a vocabulary of {vocabulary}",
                config.candidates
            )));
        }

        // Every launch of the graphs leases the arena's held extent until the device ran it.
        graphs.lend_arena(extent.clone());
        // Bound steady-state on-demand graph cache size uniformly to the runner's declared bucket
        // set across decode, prefill, and hybrid workloads.
        let declared_buckets = buckets.iter().count();
        if declared_buckets > 0 {
            graphs.set_max_resident_graphs(Some(declared_buckets));
        }
        let readback = stream
            .as_ref()
            .map(|stream| Arc::new(Mutex::new(Readback::new(stream.device()))));
        let store = Arc::new(crate::stats::Store::new());
        let runner_options = config
            .eager_large_prefill
            .then(hlse::runner::RunnerOptions::default);
        let policy = WasmRunner::new_with_options(
            (model.builtins(), model.module().as_ref()),
            buckets.iter(),
            runner_options.as_ref(),
            &store,
            Arc::new(registry::Unreachable),
        )?;
        let drafts = Self::keeps_drafts(&model, &cache)?;
        let slot_count = config.slots as usize;
        let runner = Self {
            active: Form {
                model,
                config,
                graphs,
                layout,
                slots,
                buckets,
                policy: Arc::new(Mutex::new(policy)),
                content: None,
                drafts,
                state,
            },
            partitionings: std::collections::BTreeMap::new(),
            default_axes: None,
            cache,
            extent,
            arena: None,
            page_work: None,
            eager: Cell::new(false),
            cached_decision: RefCell::new(None),
            regions: None,
            stream,
            flight: StepFlight::new(readback),
            shapes: super::Staged::new("shape"),
            models: super::Staged::new("model"),
            store,
            slot_rotated: RefCell::new(vec![false; slot_count]),
            staged: None,
            union: None,
        };

        // Every input tensor lies inside the block the graphs were made for.
        let block = runner.active.layout.bytes() as usize;
        if runner.active.graphs.input(0, block, DType::U8).is_err() {
            return Err(Error::Invalid(format!(
                "the graphs hold fewer than the {} bytes of the runner's input tensors",
                runner.active.layout.bytes()
            )));
        }
        Ok(runner)
    }

    /// The bytes of device memory the content staging buffer of a runner of `model` under `config`
    /// takes ([`ModelRunner::set_content`]): zero for a model without a content-keyed context.
    ///
    /// # Errors
    ///
    /// [`Error::Invalid`] for a config with no bucket.
    pub(crate) fn content_bytes(
        config: &StepConfig,
        model: &crate::package::PackageModel,
    ) -> Result<u64> {
        ContentState::staging_bytes(model, stated(config)?.1.tokens())
    }

    /// Gives the runner its content staging, [`ModelRunner::content_bytes`] of device memory it
    /// allocates on its stream's device, through which a prefill encodes its image blocks before
    /// its forward and the forward reads their rows ([`ContentState`]).
    ///
    /// # Errors
    ///
    /// [`Error::Invalid`] for a model without a content-keyed context; the driver's refusal of the
    /// allocation.
    pub(crate) fn set_content(&mut self, background: &platform::Background) -> Result<()> {
        let content = ContentState::new(
            &self.active.model,
            self.active.layout.tokens(),
            self.stream.as_ref().map(|stream| (background, stream)),
        )?;

        let function = content.function().to_owned();
        if !self.active.config.functions.iter().any(|f| f == &function) {
            self.active.config.functions.push(function);
        }
        self.active.content = Some(content);
        Ok(())
    }

    /// Encodes `batch`'s image blocks into the content staging and marks their rows, on the
    /// runner's stream ahead of the batch's inputs and replay, after clearing the marks an earlier
    /// batch set ([`ContentState::encode`]); nothing for a runner of no content staging.
    fn place_content(&mut self, batch: &ScheduleOutput) -> Result<()> {
        match self.active.content.as_mut() {
            Some(content) => content.encode(
                &self.active.model,
                &self.active.graphs,
                self.stream.as_ref(),
                batch,
            ),
            None => Ok(()),
        }
    }

    /// Makes the runner `member` of an expert union: its buckets become the capacity classes
    /// of the config's buckets and the join bucket (`plan::classes`), its forwards are lent
    /// the member's exchange, and its steps are agreed with the other members.
    ///
    /// It is called before the profile run and the captures, which state the buckets, and for
    /// graphs that hold a device after the members created their transport
    /// (`Member::create_transport`).
    ///
    /// # Errors
    ///
    /// [`Error::Invalid`] for a model that splits no experts, a member whose largest step is
    /// smaller than the runner's largest bucket, or a runner that holds captured graphs.
    pub(crate) fn join_union(&mut self, member: Member) -> Result<()> {
        let (_, tokens) = self.active.config.buckets.bounds();
        if self.active.model.experts().is_none() || member.capacity() < tokens {
            return Err(Error::Invalid(format!(
                "an expert union whose members send at most {} rows a step, for a model that \
                 routes {} and buckets of up to {tokens} tokens",
                member.capacity(),
                match self.active.model.experts() {
                    Some(_) => "experts",
                    None => "no experts",
                }
            )));
        }
        if !self.active.graphs.buckets().is_empty() {
            return Err(Error::Invalid(
                "a runner joins an expert union before its buckets are captured".into(),
            ));
        }

        self.active.buckets = Self::resolve_union_buckets(
            &self.active.model,
            &self.active.config.buckets,
            &member,
            &self.store,
        )?;
        let runner_options = self
            .active
            .config
            .eager_large_prefill
            .then(hlse::runner::RunnerOptions::default);
        self.active.policy = Arc::new(Mutex::new(WasmRunner::new_with_options(
            (
                self.active.model.builtins(),
                self.active.model.module().as_ref(),
            ),
            self.active.buckets.iter(),
            runner_options.as_ref(),
            &self.store,
            Arc::new(registry::Unreachable),
        )?));
        // An exchange launch waits on its device for the same launch of every member, so the
        // members of this process meet on the host before each one an eager forward issues. A
        // capture launches none on a device and a planning walk issues none, so neither meets.
        self.active
            .graphs
            .set_exchange(member.transport(), member.meeting());
        self.regions = Some(member.regions());
        self.union = Some(member);
        Ok(())
    }

    /// Resolves the buckets a member of an expert union executes: preserves explicitly
    /// capacity-stamped buckets (`capacity > 0`, as supplied by shadow replay) verbatim after
    /// validating against `member.capacity()`, and expands un-stamped serving buckets
    /// (`capacity == 0`) across the deployment's capacity classes through
    /// [`WasmRunner::plan_expert_buckets`].
    fn resolve_union_buckets(
        model: &crate::package::PackageModel,
        configured: &Buckets,
        member: &Member,
        store: &Arc<crate::stats::Store>,
    ) -> Result<Buckets> {
        if let Some(explicit) = plan::explicit_union_buckets(configured, member.capacity())? {
            return Ok(explicit);
        }
        plan::union_buckets(&WasmRunner::plan_expert_buckets(
            (model.builtins(), model.module().as_ref()),
            configured,
            member.capacity(),
            member.beside(),
            store,
            Arc::new(registry::Unreachable),
        )?)
    }

    /// The shape of `options` (module documentation, "Shapes") computing with `model`, over the
    /// graphs `graphs` makes for the bytes of its input tensors: its config with the phases its
    /// buckets serve, its buckets (their capacity classes for a member of an expert union), its
    /// input layout, its ban masks, its samplers and the content staging, each of the serving
    /// shape's that the options leave as they are shared. Background work (`background`): on the
    /// `device`, what differs is allocated on the runner's stream; otherwise it is made of meta
    /// tensors, for a measurement, and step pages of its own are laid out, not mapped. `pages` is
    /// the storage booked on the device for the step pages a shape on the device holds of its own
    /// ([`ModelRunner::shape_state`]), `None` for a measurement.
    ///
    /// `model` is the serving model, or the model a generation of other options loads. Every
    /// shape computes over the runner's views of the recurrent state and its slots' progress.
    ///
    /// # Errors
    ///
    /// [`Error::Invalid`] for a bucket that is no causal forward or of more tokens than a member
    /// of an expert union sends; what `graphs` and the allocations refuse.
    fn shape(
        &self,
        options: &GraphOptions,
        model: &Arc<crate::package::PackageModel>,
        (background, device): (&platform::Background, bool),
        pages: Option<PrivateReservation>,
        graphs: impl FnOnce(u64) -> Result<Graphs>,
    ) -> Result<Form> {
        self.shape_buckets(
            (options.buckets.clone(), options.candidates),
            model,
            (background, device),
            pages,
            None,
            graphs,
        )
    }

    pub(super) fn shape_buckets(
        &self,
        (configured_buckets, candidates): (Buckets, u32),
        model: &Arc<crate::package::PackageModel>,
        (background, device): (&platform::Background, bool),
        pages: Option<PrivateReservation>,
        alt_cache: Option<&crate::storage::pool::KvStorage>,
        graphs: impl FnOnce(u64) -> Result<Graphs>,
    ) -> Result<Form> {
        let mut config = StepConfig {
            buckets: configured_buckets,
            candidates,
            ..self.active.config.clone()
        };
        for bucket in config.buckets.iter() {
            bucket.causal_lm()?;
        }
        config.functions = Self::served_functions(&config.buckets, model);
        if let Some(content) = &self.active.content {
            let function = content.function();
            if !config.functions.iter().any(|f| f == function) {
                config.functions.push(function.to_owned());
            }
        }
        let (mut buckets, layout) = stated(&config)?;

        // A member of an expert union captures every bucket at each capacity class, which bound
        // what the member sends a step.
        if let Some(member) = &self.union {
            let (_, tokens) = config.buckets.bounds();
            if member.capacity() < tokens {
                return Err(Error::Invalid(format!(
                    "an expert union whose members send at most {} rows a step, for buckets of up \
                     to {tokens} tokens",
                    member.capacity()
                )));
            }
            buckets = Self::resolve_union_buckets(model, &config.buckets, member, &self.store)?;
        }

        let stream = if device { self.stream.as_ref() } else { None };
        let serving = match device {
            true => self
                .active
                .slots
                .with_rows(background, layout.logits() as u32)?,
            false => self
                .active
                .slots
                .shared()
                .with_rows(background, layout.logits() as u32)?,
        };
        // A shape whose rows continue from more next input tokens than the slots' future holds
        // (a generation that starts speculating, or speculates over more drafts), or whose
        // verifications read draft distributions the serving future keeps none of, holds a
        // future of its own, which the switch hands the slots' next tokens to (`Slots::carry`).
        // A shape whose verifications read none leaves the distributions the slots keep alone.
        let width = layout.width() as u32;
        let distributed = model.keeps_distributions();
        let slots = match serving.holds_less(width, distributed) {
            true => serving.with_future(background, width, distributed)?,
            false => serving.keeping(distributed),
        };
        if config.candidates > model.vocabulary() {
            return Err(Error::Invalid(format!(
                "{} reported candidates of a vocabulary of {}",
                config.candidates,
                model.vocabulary()
            )));
        }
        let content = self
            .active
            .content
            .as_ref()
            .map(|content| {
                content.with_tokens(
                    model,
                    layout.tokens(),
                    stream.map(|stream| (background, stream)),
                )
            })
            .transpose()?;

        let graphs = graphs(layout.bytes())?;
        // Every input tensor of the shape lies inside the block its graphs were made for.
        if graphs.input(0, layout.bytes() as usize, DType::U8).is_err() {
            return Err(Error::Invalid(format!(
                "the shape's graphs hold fewer than the {} bytes of its input tensors",
                layout.bytes()
            )));
        }

        // The recurrent state the shape steps through: when an explicit alternate cache is supplied
        // (such as a temporary wider PoisonPool opened for replaying a predecessor's speculative
        // steps), bind its natively-sized step pages directly; otherwise take from `self.arena`
        // (mapping a spare segment when the shape steps through more than the arena laid out).
        let state = match alt_cache {
            Some(cache) => {
                plan::wiring::state(cache, &config, stream.map(|s| (background, s)), None)?
            }
            None => self.shape_state(background, &config, device, pages)?,
        };

        let runner_options = config
            .eager_large_prefill
            .then(hlse::runner::RunnerOptions::default);
        let policy = WasmRunner::new_with_options(
            (model.builtins(), model.module().as_ref()),
            buckets.iter(),
            runner_options.as_ref(),
            &self.store,
            Arc::new(registry::Unreachable),
        )?;
        let drafts = Self::keeps_drafts(model, &self.cache)?;
        Ok(Form {
            model: Arc::clone(model),
            config,
            graphs,
            layout,
            slots,
            buckets,
            policy: Arc::new(Mutex::new(policy)),
            content,
            drafts,
            state,
        })
    }

    /// The device bytes `shape` allocates beside its graphs' region: its ban masks when they
    /// are not the serving shape's, its future tokens, their parents and their distributions
    /// when its rows continue from more next input tokens than the serving slots hold or read
    /// draft distributions the serving slots keep none of, a content staging buffer
    /// larger than the serving one, and the constants of its recurrent state with the step pages
    /// it holds of its own when it steps through more than the arena laid out.
    ///
    /// Returns those bytes and what the device's quota books for the private allocations among
    /// them beside the step pages: each is one private allocation, which at most maps a segment
    /// of its own (`platform::private::segment_bytes`); none on a runner of no device.
    fn shape_bytes(&self, shape: &Form) -> Result<(u64, u64)> {
        let vocabulary = self.active.model.vocabulary();
        let rows = shape.layout.logits() as u32;
        let bans = if rows == self.active.layout.logits() as u32 {
            0
        } else {
            Slots::ban_bytes(vocabulary, rows)
        };
        let width = shape.layout.width() as u32;
        let distributed = shape.model.keeps_distributions();
        let future = match self.active.slots.holds_less(width, distributed) {
            true => self.active.slots.future_bytes(width, distributed),
            false => 0,
        };
        let content = match &self.active.content {
            Some(_) if shape.layout.tokens() > self.active.layout.tokens() => {
                ContentState::staging_bytes(&shape.model, shape.layout.tokens())?
            }
            _ => 0,
        };
        let pages = shape.state.as_ref().map_or(0, State::pages);
        let constants = shape.state.as_ref().map_or(0, State::bytes) - pages;

        // The allocations `Runner::shape` makes on a device: `Slots::with_rows`,
        // `Slots::with_future`, `ContentState::with_tokens` and the state's constants.
        let allocations = [bans, future, content, constants];
        let private = match &self.stream {
            Some(stream) => allocations
                .iter()
                .filter(|&&bytes| bytes > 0)
                .map(|&bytes| {
                    let bytes = usize::try_from(bytes)
                        .map_err(|_| Error::Invalid("a shape's storage past memory".into()))?;
                    Ok(platform::private::segment_bytes(stream.device(), bytes)?)
                })
                .sum::<Result<u64>>()?,
            None => 0,
        };
        Ok((allocations.iter().sum::<u64>() + pages, private))
    }

    /// Whether the writer of each of `cache`'s appended contexts keeps a verification's drafts in
    /// the step's entries under `model`'s kernels, asked once of the package that registers the
    /// writer ([`hlse::progress::KeptEntries`]) with the field's element type, page and
    /// extents and the model's activation type: the same selection the write makes. A context
    /// with no field stored in E4M3 keeps none. A writer that keeps none (the unit-scale E4M3
    /// write) writes every draft as final, so a strided step over its context allocates no
    /// entries and the commit moves its fields' standing entries as stored.
    ///
    /// The package answers on the host with a value, so the question launches nothing on the
    /// runner's stream. The write it selects depends on the process's device (its compute
    /// capability), not on whether this runner holds a stream: a measurement of a serving
    /// runner's buckets (the warm-up's profile run) asks the same question and gets the same
    /// answer, so its launches are the capture's. Only a process that serves no GPU, which states
    /// no device properties to select a write by, takes every context with a field stored in E4M3
    /// as keeping its drafts, whose entries bound the step's memory.
    ///
    /// # Errors
    ///
    /// What the package refuses of the question.
    fn keeps_drafts(model: &crate::package::PackageModel, cache: &[Blocks]) -> Result<Vec<bool>> {
        let device = crate::modules::kernels::properties().is_ok();
        let rows = crate::package::package_element(model.dtype()).map_err(Error::Unsupported)?;
        cache
            .iter()
            .map(|context| {
                // Every field the context stores in E4M3 is written by the same quantizing
                // write: its first such field answers for the context.
                let Some(part) = context.layout.parts.iter().find(|part| part.scaled()) else {
                    return Ok(false);
                };
                if !device {
                    return Ok(true);
                }

                let arguments = KeptEntriesArgs {
                    cache: crate::package::package_element(part.dtype)
                        .map_err(Error::Unsupported)?,
                    rows,
                    page: part.entries(context.positions),
                    extents: part.dims.clone(),
                };
                Ok(model.query::<KeptEntries>(&arguments)?)
            })
            .collect()
    }

    /// A forward instance of the runner computing with `shape` (`Runner::capturer`).
    fn instance(&self, shape: Form) -> Self {
        // The instance's launches lease the arena as the runner's do.
        shape.graphs.lend_arena(self.extent.clone());

        let slot_count = shape.config.slots as usize;
        Self {
            active: shape,
            // A capturer partitions each function's forwards as its runner does.
            partitionings: self.partitionings.clone(),
            default_axes: self.default_axes.clone(),
            cache: self.cache.clone(),
            extent: self.extent.clone(),
            arena: None,
            page_work: None,
            eager: Cell::new(false),
            cached_decision: RefCell::new(None),
            regions: self.regions.clone(),
            stream: None,
            flight: StepFlight::new(None),
            shapes: super::Staged::new("shape"),
            models: super::Staged::new("model"),
            store: Arc::clone(&self.store),
            slot_rotated: RefCell::new(vec![false; slot_count]),
            staged: None,
            union: None,
        }
    }

    /// The head of input tensor `column`, as `shape`.
    fn column(&self, column: Column, shape: impl Into<Shape>) -> Result<Tensor> {
        self.active
            .graphs
            .input(self.active.layout.offset(column), shape, column.dtype())
    }

    /// The outputs a step that reports scores has its `rows` chosen tokens scored into: their
    /// log-probabilities and ranks, and each row's `max_logprobs` most likely candidates when the
    /// runner reports any.
    pub(crate) fn scores(&self, rows: usize) -> Result<Scores> {
        let candidates = self.active.config.candidates as usize;
        Ok(Scores {
            logprobs: ops::empty(rows, DType::F32)?,
            ranks: ops::empty(rows, DType::I32)?,
            candidates: (candidates > 0)
                .then(|| -> Result<_> {
                    Ok((
                        ops::empty((rows, candidates), DType::F32)?,
                        ops::empty((rows, candidates), DType::U32)?,
                    ))
                })
                .transpose()?,
        })
    }

    /// Scores `tokens` under `logits` (`[rows, vocabulary]`): the `logprobs` operator
    /// (`hlse::sampling::Logprobs`), into the outputs of [`ModelRunner::scores`], in the order
    /// a step's outputs state them.
    pub(crate) fn score_logits(&self, logits: &Tensor, tokens: &Tensor) -> Result<Vec<Tensor>> {
        let rows = tokens.dims().first().copied().unwrap_or(0);
        let scores = self.scores(rows)?;
        // A runner that reports no candidates has them zero wide: the kernel scores alone.
        let none = || -> Result<(Tensor, Tensor)> {
            Ok((
                ops::empty((rows, 0), DType::F32)?,
                ops::empty((rows, 0), DType::U32)?,
            ))
        };
        let (values, ids) = match &scores.candidates {
            Some((values, ids)) => (values.clone(), ids.clone()),
            None => none()?,
        };
        ops::call::<ops::sampler::Logprobs>(ops::sampler::LogprobsArgs {
            logits: ops::operand(logits)?,
            tokens: ops::operand(tokens)?,
            logprobs: ops::operand(&scores.logprobs)?,
            ranks: ops::operand(&scores.ranks)?,
            values: ops::operand(&values)?,
            ids: ops::operand(&ids)?,
        })?;
        Ok(scores.into_outputs())
    }

    /// Effective batch shape for bucket matching: a progress step lays its rows out at a stride
    /// sized to its longest row (`Bucket::holds`).
    pub(super) fn effective_shape(batch: &ScheduleOutput) -> BatchShape {
        let shape = &batch.shape;
        if shape.mode.is_progress() {
            let longest = batch
                .columns
                .rows
                .query_offsets
                .windows(2)
                .map(|span| u32::try_from(span[1] - span[0]).unwrap_or(0))
                .max()
                .unwrap_or(1)
                .max(1);
            let rows = batch.columns.calls() as u32;
            BatchShape::step(shape.function.clone(), shape.mode, rows, rows * longest)
        } else {
            shape.clone()
        }
    }

    /// Queries the deployment's runner policy for `batch` when applicable (non-union step with a
    /// policy shape), optionally reusing or populating `self.cached_decision`.
    pub(super) fn decide_policy(
        &self,
        batch: &ScheduleOutput,
        shape: &BatchShape,
        use_cache: bool,
    ) -> Result<Option<Decision>> {
        if self.union.is_some() || policy::batch_shape(shape).is_none() {
            return Ok(None);
        }
        let function = shape.function.as_ref();
        let tokens = batch.columns.tokens() as u32;
        let id = batch.id.0 as u32;
        if use_cache {
            let mut slot = self.cached_decision.borrow_mut();
            if let Some((cached_id, decision)) = slot.take()
                && cached_id == batch.id.0
            {
                return Ok(Some(decision));
            }
        }
        let decision = lock(&self.active.policy)
            .run(function, tokens, &batch.requests, id)?
            .of(function, id)?;
        if !use_cache {
            *self.cached_decision.borrow_mut() = Some((batch.id.0, decision.clone()));
        }
        Ok(Some(decision))
    }

    /// Checks `batch` against what the runner serves and returns the smallest captured bucket
    /// that holds it (or the smallest prepared bucket when the runner policy selects eager).
    fn choose(&self, batch: &ScheduleOutput) -> Result<Bucket> {
        let columns = &batch.columns;
        let shape = &batch.shape;

        if !batch.media.is_empty() || shape.is_media() {
            return Err(Error::Invalid(format!(
                "batch {} is a media computation, which a causal runner serves none of",
                batch.id.0
            )));
        }
        batch.check()?;

        // The page size and the key bound are part of every captured launch.
        if columns.page_size != self.active.config.page_size
            || columns.max_kv_len > self.active.config.max_kv_len
        {
            return Err(Error::Invalid(format!(
                "batch {} states pages of {} tokens under a key bound of {}, and the runner's \
                 graphs are captured for pages of {} under a bound of {}",
                batch.id.0,
                columns.page_size,
                columns.max_kv_len,
                self.active.config.page_size,
                self.active.config.max_kv_len
            )));
        }

        refuse_drawn_rows(shape, &columns.parameters, &columns.rows.logits_rows)?;

        // Image rows are placed by the prefill of a runner given a content staging, and work the
        // runner states no bucket for is refused by its name, never served as text.
        let prefill = !shape.is_decode();
        if !columns.vision.is_empty() && (self.active.content.is_none() || !prefill) {
            return Err(Error::Unsupported(format!(
                "batch {} carries content rows, which this runner places only in a prefill and \
                 only when it is lent a content buffer",
                batch.id.0
            )));
        }

        let shape = Self::effective_shape(batch);

        // The deployment's runner decides how the step executes: by a graph it captured, or
        // now at the smallest prepared shape that holds it. If the chosen graph bucket is still
        // cold (background capture in flight), fall back to that prepared bucket so `launch_step`
        // runs this step eagerly without blocking while subsequent hits replay the graph once
        // installed. A member of an expert union replays the capacity class its members agree,
        // which is the base's.
        self.eager.set(false);
        if let Some(decision) = self.decide_policy(batch, &shape, true)? {
            return match decision {
                Decision::Replay(graph) => {
                    let replays = |bucket: &Bucket| {
                        bucket.holds(&shape)
                            && policy::shape(bucket).is_some_and(|held| held == graph)
                    };
                    // Select deterministically from the static prepared bucket ladder (never from
                    // the mutable per-rank `Graphs` table) so sibling collective ranks always agree
                    // on the exact bucket shape while asynchronous cold captures install.
                    self.active
                        .buckets
                        .iter()
                        .filter(|bucket| replays(bucket))
                        .min()
                        .cloned()
                        .ok_or_else(|| {
                            Error::Invalid(format!(
                                "the deployment's runner replays its graph of `{}` at {} tokens \
                                 and {} requests for batch {}, which that graph does not hold",
                                graph.function, graph.tokens, graph.requests, batch.id.0
                            ))
                        })
                }
                Decision::Execute => {
                    self.eager.set(true);
                    self.active
                        .buckets
                        .iter()
                        .filter(|bucket| bucket.holds(&shape))
                        .min()
                        .cloned()
                        .ok_or_else(|| {
                            let (rows, tokens) = self.active.buckets.bounds();
                            Error::Invalid(format!(
                                "no prepared bucket holds {shape}: the runner's buckets top at \
                                 {rows} rows and {tokens} tokens"
                            ))
                        })
                }
            };
        }

        // Always select from the static prepared bucket ladder rather than `Graphs::select`: if a
        // larger bucket is already warm while a smaller bucket is still capturing asynchronously,
        // inspecting `Graphs` could pick different bucket sizes on sibling TP ranks and deadlock
        // NCCL collectives. `Graphs::launch_step` decides Graph vs Eager consensus on the chosen
        // bucket.
        self.active.buckets.select(&shape).ok_or_else(|| {
            let (rows, tokens) = self.active.config.buckets.bounds();
            Error::Invalid(format!(
                "no bucket holds {shape}: the runner's buckets top at {rows} rows and {tokens} \
                 tokens, and a batch past that bound is admitted as smaller ones"
            ))
        })
    }

    /// The calls of `batch` refused for a staged token whose entry may not be written
    /// (`stage::refusals`). A call writes the appended context its class names.
    fn refusals(&self, batch: &ScheduleOutput, tables: &PageTable) -> Result<Vec<Refusal>> {
        stage::refusals(
            &batch.columns.rows,
            tables,
            self.active.config.page_size,
            self.cache.len() as u32,
        )
        .map_err(|error| Error::Invalid(format!("batch {}: {error}", batch.id.0)))
    }

    /// Pads `batch`'s columns to `bucket` in `block` and returns the ban masks of the step's
    /// sampling rows (`sampler::adjustments`), empty for a step that bans nothing. The columns of
    /// a bucket are invariant across its expert-union capacity classes.
    fn fill_inputs_into(
        &self,
        batch: &ScheduleOutput,
        bucket: &Bucket,
        block: &mut [u8],
    ) -> Result<Vec<u32>> {
        stage::fill(
            (
                &self.active.layout,
                self.active.config.slots,
                self.active.model.vocabulary(),
                self.bounds(),
            ),
            &batch.columns,
            bucket,
            block,
        )
    }

    /// Fills `batch`'s columns directly into the pinned `InputBuffer` slot prepared for `bucket`,
    /// avoiding any intermediate host buffer copy.
    fn prepare_direct_inputs(&self, batch: &ScheduleOutput, bucket: &Bucket) -> Result<Vec<u32>> {
        let active = self.active.layout.active_bytes(bucket);
        let mut masks = Vec::new();
        self.active
            .graphs
            .prepare_inputs_sized(self.writer(bucket), bucket, active, |block| {
                masks = self.fill_inputs_into(batch, bucket, block)?;
                Ok(())
            })?;
        Ok(masks)
    }

    /// The forward that writes the host values of the next step of `bucket` before its graph
    /// replays: the forward of the model of the generation the step computes at
    /// (`Graphs::computes_at`). That is the serving model, unless a generation of other modules
    /// is in flight: a step of a bucket switched ahead to the prepared generation computes with
    /// its model ([`ModelRunner::next_model`]), and on trial a step of the kept generation (a
    /// batch stamped before the switch, a bucket still held) with the model it kept
    /// ([`ModelRunner::kept_model`]). A bucket whose graph the generation kept computes at
    /// whichever generation serves it: both models' launches of it are equal, fingerprints and
    /// input copies included, so either writes host values its graph reads.
    fn writer(&self, bucket: &Bucket) -> &dyn Forward {
        if !self.models.is_active() {
            return self;
        }

        let at = self.active.graphs.computes_at(bucket);
        match (self.models.prepared(), self.models.kept()) {
            (Some((number, next)), _) if number == at => &**next,
            (_, Some((number, kept))) if at < number => &**kept,
            _ => self,
        }
    }

    /// A forward instance of the serving shape computing with `model` and the runner policy of
    /// its modules over `graphs` ([`Runner::instances`], [`Runner::prepare_model`]).
    ///
    /// # Errors
    ///
    /// What allocating the instance's own tensors, or instantiating the policy, fails with.
    fn remodeled(
        &self,
        model: &Arc<crate::package::PackageModel>,
        graphs: Graphs,
    ) -> Result<Box<ModelRunner>> {
        let runner_options = self
            .active
            .config
            .eager_large_prefill
            .then(hlse::runner::RunnerOptions::default);
        let policy = WasmRunner::new_with_options(
            (model.builtins(), model.module().as_ref()),
            self.active.buckets.iter(),
            runner_options.as_ref(),
            &self.store,
            Arc::new(registry::Unreachable),
        )?;
        let drafts = Self::keeps_drafts(model, &self.cache)?;
        let mut shape = self.active.for_capture(Arc::clone(model), graphs);
        shape.policy = Arc::new(Mutex::new(policy));
        shape.drafts = drafts;

        Ok(Box::new(self.instance(shape)))
    }

    /// Launches this member's `expert_join` forward for an already-agreed union step `agreed`,
    /// preferring the join bucket matching `function` when provided and propagating `agreed.eager`
    /// or `self.eager` into `launch_step`.
    fn run_agreed_join(&mut self, agreed: Agreed, function: Option<&str>) -> Result<Instant> {
        if agreed.kernels > 0 {
            self.active.graphs.stamp(agreed.kernels);
        }
        // Key the union's collective launch barrier on `agreed.round` so this rank waits for
        // sibling union members to finish lazy graph instantiation before calling `cuGraphLaunch`.
        self.active.graphs.set_align_step(agreed.round);

        (|| -> Result<Instant> {
            let join_bucket = function
                .and_then(|func| {
                    self.active
                        .buckets
                        .iter()
                        .find(|bucket| bucket.is_expert_join() && bucket.function.as_ref() == func)
                })
                .or_else(|| {
                    self.active
                        .buckets
                        .iter()
                        .find(|bucket| bucket.is_expert_join())
                })
                .cloned()
                .ok_or_else(|| {
                    Error::Invalid(format!(
                        "expert step {} asks a runner without a join bucket to join a step",
                        agreed.round
                    ))
                })?;
            let bucket = at_capacity(&self.active.buckets, &join_bucket, agreed)?;
            if let (Some(member), Some(stream)) = (self.union.as_mut(), &self.stream) {
                member.write(agreed.capacity, stream)?;
            }

            let writer = self.writer(&bucket);
            let active = self.active.layout.active_bytes(&bucket);
            self.active
                .graphs
                .prepare_inputs_sized(writer, &bucket, active, |columns| {
                    self.join_inputs(columns)
                })?;

            let launched = Instant::now();
            self.active
                .graphs
                .launch_step(writer, &bucket, agreed.eager)?;
            Ok(launched)
        })()
        .inspect_err(|_| self.active.graphs.abort_pending_launch(None))
    }

    /// Computes the MoE exchange-sequence signature for `bucket` so compatible phases of the same
    /// model (`"prefill"`, `"decode"`, `"verify"`, `"expert_join"`) agree in one round while
    /// functions with distinct exchange collective sequences defer cleanly.
    fn exchange_signature(
        &self,
        bucket: &Bucket,
        shape: &ops::moe::exchange::TransportShape,
    ) -> u64 {
        if let Some(sig) = self.active.graphs.exchange_signature(bucket, shape) {
            return sig;
        }
        if self.partitionings.is_empty() {
            // Whole-model runner: every causal phase shares the same MoE layer stack.
            1
        } else {
            plan::experts::function_tag(bucket.function.as_ref())
        }
    }

    /// Runs a 0-token join step for a round where this active rank was deterministically deferred
    /// behind peers with a smaller exchange signature, retiring the join asynchronously on the
    /// lander thread when a device is attached.
    fn launch_deferred_join(&mut self, agreed: Agreed) -> Result<()> {
        let result = (|| -> Result<()> {
            let _ = self.run_agreed_join(agreed, None)?;
            let step_lease = self.union.as_mut().and_then(Member::take_step_lease);
            if self.flight.has_device() {
                self.flight.ensure_lander()?;
                let pending = self.active.graphs.behind()?;
                self.flight.submit_join(pending, step_lease)?;
            } else {
                let _ = self.active.graphs.observe()?;
                drop(step_lease);
            }
            Ok(())
        })();
        if result.is_err()
            && let Some(member) = self.union.as_mut()
        {
            member.release_step_lease();
        }
        result
    }

    /// One step of a member with no batch of its own: the join of the step `batch` asks it to
    /// take part in, or nothing when the member already took part in that step.
    fn join_step(
        &mut self,
        batch: &ScheduleOutput,
        started: Instant,
    ) -> Result<Event<Completed, BatchOutput>> {
        let Some(agreed) = self
            .union
            .as_mut()
            .ok_or_else(|| {
                Error::Invalid(format!(
                    "batch {} asks a runner outside an expert union to join a step",
                    batch.id.0
                ))
            })?
            .join(batch)?
        else {
            // The member took part in the step already, and issues nothing for it.
            return Ok(Event::pending(BatchOutput::default(), Vec::new(), Vec::new()).wait()?);
        };
        let result = (|| -> Result<Event<Completed, BatchOutput>> {
            let launched = self.run_agreed_join(agreed, Some(batch.function.as_ref()))?;
            let step_lease = self.union.as_mut().and_then(Member::take_step_lease);
            if self.flight.has_device() {
                // Keep the worker thread non-blocking on expert-union joins: record a stream
                // event behind the join forward and release `step_lease` on the lander thread
                // once the GPU finishes, preserving 2-step pipelining across the union.
                self.flight.ensure_lander()?;
                let pending = self.active.graphs.behind()?;
                self.flight.submit_join(pending, step_lease)?;
                let end = Event::pending((), Vec::new(), Vec::new()).wait()?;
                return Ok(end.map(|()| BatchOutput {
                    calls: Vec::new(),
                    timing: TimingCounters {
                        queued_us: 0,
                        device_us: 0,
                        gpu_exec_us: 0,
                        copy_us: 0,
                        host_us: launched.duration_since(started).as_micros() as u64,
                    },
                    forward_stats: None,
                }));
            }

            let end = self.active.graphs.observe()?;
            drop(step_lease);

            Ok(end.map(|()| BatchOutput {
                calls: Vec::new(),
                timing: TimingCounters {
                    queued_us: 0,
                    device_us: launched.elapsed().as_micros() as u64,
                    gpu_exec_us: 0,
                    copy_us: 0,
                    host_us: launched.duration_since(started).as_micros() as u64,
                },
                forward_stats: None,
            }))
        })();
        if result.is_err()
            && let Some(member) = self.union.as_mut()
        {
            member.release_step_lease();
        }
        result
    }

    /// The appended contexts of a forward: every attention group's page-table rows of the
    /// serving cache gathered by `table_rows`.
    fn gathered_pages(&self, table_rows: &Tensor) -> Result<Vec<Blocks>> {
        self.pages_of(&self.cache, table_rows)
    }

    /// Gathers every attention group's page-table rows by `table_rows`.
    fn pages_of(&self, groups: &[Blocks], table_rows: &Tensor) -> Result<Vec<Blocks>> {
        if groups.is_empty() {
            return Err(Error::Invariant(
                "a causal forward over no attention group".into(),
            ));
        }
        groups
            .iter()
            .map(|group| Ok(group.gathered(table_rows)?))
            .collect()
    }
}

/// The state a step's overwritten contexts are lent ([`ModelRunner::state_columns`]).
pub(super) struct LentState {
    /// The view the page columns address.
    pub(super) arena: View,
    /// `[fields, rows]` I64: each row's page of each layer field.
    pub(super) pages: Tensor,
    /// `[rows]` U32: the position each row keeps a checkpoint at, zero for none.
    pub(super) checkpoints: Tensor,
    /// `[fields, rows]` I64: the page each row's checkpoint of each layer field goes into.
    pub(super) checkpoint_pages: Tensor,
    /// `[fields, tokens]` I64: at a stride above one, the ring page that keeps the state after
    /// each token, the last token's the row's own page.
    pub(super) tokens: Option<Tensor>,
}

/// What `prepare_inputs` reads of a step's recurrent state ([`ModelRunner::prepare_over`]).
pub(super) struct StateTables {
    /// `[rows, fields, columns]` U32: the rows' gathered state table rows.
    tables: Tensor,
    /// `[fields]` U32 and I64: each layer field's alignment and page bytes.
    aligns: Tensor,
    bytes: Tensor,
    /// `[fields, slots, ring − 1]` I64: the request slots' spare pages (`State::spares`), of no
    /// spare for a runner of rings of one page.
    spares: Tensor,
    /// Whether the step keeps the state after each of its tokens: a stride above one.
    strided: bool,
}

/// The inputs of a step's rows, computed on the device from their progress
/// ([`ModelRunner::prepare`]): each a function of the row's slot and position alone.
pub(super) struct Prepared {
    /// `[tokens]` U32: each token's id, a staged one or its slot's future token.
    pub(super) ids: Tensor,
    /// `[fields, tokens]` I64: at a stride above one, the ring page that keeps each layer
    /// field's state after each token, as `prepare_inputs` resolved it through each slot's
    /// rotation (`u64::MAX` for none); `None` for a step that keeps none.
    pub(super) step_pages: Option<Tensor>,
    /// `[tokens]` I32: each token's parent among its row's tokens, −1 for the first.
    pub(super) parents: Tensor,
    /// `[tokens]` I32: each token's rotary position.
    pub(super) positions: Tensor,
    /// `[2 + drafts, tokens]` F32: each token's sampling draw, then its acceptance draw, then,
    /// for a model whose drafter draws its drafts, the draw of each draft after it.
    pub(super) draws: Tensor,
    /// `[rows]` U32: the keys each row's last token sees.
    pub(super) seq_lens: Tensor,
    /// `[fields, rows]` I64: the ring page that holds each row's state of each layer field of
    /// the overwritten contexts; `None` for a model that keeps no recurrent state.
    pub(super) state_pages: Option<Tensor>,
    /// `[rows]` U32: the token position each row checkpoints its recurrent state at (`0` for none).
    pub(super) checkpoints: Tensor,
    /// `[fields, rows]` I64: the page each row's checkpoint of each layer field goes into
    /// (`ops::NO_PAGE` for none).
    pub(super) checkpoint_pages: Tensor,
    /// `[rows]` U32: 1 for a row one of whose device-placed tokens named an entry it may not
    /// write, which therefore wrote nothing; the step's last output, which fails the row's call.
    pub(super) refused: Tensor,
    /// `[tokens]` U32: the token after each token where the step does not choose it: a staged
    /// token's next staged one, a staged row's last token's prompt token after it; `u32::MAX`
    /// elsewhere (`ops::ForwardBatch::following`).
    pub(super) following: Tensor,
    /// `[tokens]` I32: each token's draw position, the position of the token its choice is.
    pub(super) drawn: Tensor,
    /// `[tokens]` I32: each token's row of the slots' draft distributions, the one it was drawn
    /// from, −1 for none (`ops::ForwardBatch::draft_rows`).
    pub(super) draft_rows: Tensor,
}

impl ModelRunner {
    /// The inputs of a step of `rows` rows and `tokens` tokens from the requests' progress on
    /// the device: the base's call of `prepare_inputs` (`hlse::progress`) for each appended
    /// context of `pages`, the rows' gathered tables, which a forward issues before anything
    /// that reads its inputs. Each row's progress row, random stream and staged ids are the
    /// host's columns ([`Column::Progress`], [`Column::Seeds`], [`Column::StagedIds`], with
    /// [`Column::Positions`] the staged rows' positions). Each context's call states the cache
    /// slot of every token in each of its layers, which it is lent with ([`Blocks::slots`]); the
    /// first's also states the rows' recurrent-state pages from the state table, gathered by the
    /// rows' slots. Every other input is the first's: they depend on the rows alone.
    ///
    /// # Errors
    ///
    /// What the operator's kernel refuses of its operands; [`Error::Invariant`] for a step of no
    /// appended context.
    pub(super) fn prepare(
        &self,
        (rows, tokens, stride): (usize, usize, usize),
        pages: &mut [Blocks],
    ) -> Result<Prepared> {
        let page = self.active.config.page_size;
        let state = match &self.active.state {
            Some(state) => {
                let slot_rows = self.column(Column::SlotRows, rows)?;
                // A step of a stride above one keeps the state after each of its tokens in its
                // rows' state rings, whose spares a runner of a strided bucket holds.
                if stride > 1 && state.ring() < stride {
                    return Err(Error::Invariant(format!(
                        "a step of stride {stride} over state rings of {} pages",
                        state.ring()
                    )));
                }
                let spares = match &state.spares {
                    Some(spares) => spares.clone(),
                    None => ops::empty(
                        (state.aligns.dim(0)?, self.active.config.slots as usize, 0),
                        DType::I64,
                    )?,
                };
                Some(StateTables {
                    tables: state.table.index_select(&slot_rows, 0)?,
                    aligns: state.aligns.clone(),
                    bytes: state.bytes.clone(),
                    spares,
                    strided: stride > 1,
                })
            }
            None => None,
        };

        let mut first = None;
        for (index, context) in pages.iter_mut().enumerate() {
            let state = state.as_ref().filter(|_| index == 0);
            let (prepared, slots) = self.prepare_over(
                (rows, tokens),
                (self.active.slots.lengths(), context, page),
                state,
            )?;
            context.slots = Some(slots);
            // A verification keeps each token's unquantized entry of every field stored in E4M3
            // with per-page scales, which the commit writes the standing drafts from
            // (`hlse::progress::CommitEntries`): the step's own memory, from its forward to
            // its commit. A context whose writer keeps no drafts (the unit-scale E4M3 write)
            // has none, and the commit moves its standing entries as stored.
            context.entries = match stride > 1 && self.active.drafts[index] {
                true => {
                    let layers = context.layers();
                    context
                        .layout
                        .parts
                        .iter()
                        .map(|part| {
                            let width = part.dims.iter().product::<usize>();
                            part.scaled()
                                .then(|| ops::empty((layers, tokens, width), DType::F32))
                                .transpose()
                        })
                        .collect::<std::result::Result<_, _>>()?
                }
                false => Vec::new(),
            };
            first.get_or_insert(prepared);
        }
        first.ok_or_else(|| Error::Invariant("a causal forward over no appended context".into()))
    }

    /// The state a step's overwritten contexts read and write (module documentation): the ring
    /// page that holds each row's state `live`, the checkpoints `prepare_inputs` stated, and at
    /// a stride above one the ring page that keeps the state after each token (`step_pages`),
    /// each row's last token's its own `live` page.
    ///
    /// # Errors
    ///
    /// A strided step whose ring pages `prepare_inputs` did not state.
    pub(super) fn state_columns(
        &self,
        state: &State,
        (live, checkpoints, checkpoint_pages): (&Tensor, &Tensor, &Tensor),
        (step_pages, stride): (Option<&Tensor>, usize),
    ) -> Result<LentState> {
        let tokens = match stride > 1 {
            true => Some(
                step_pages
                    .ok_or_else(|| {
                        Error::Invariant(format!(
                            "a step of stride {stride} whose ring pages were not stated"
                        ))
                    })?
                    .clone(),
            ),
            false => None,
        };
        Ok(LentState {
            arena: state.arena.clone(),
            pages: live.clone(),
            checkpoints: checkpoints.clone(),
            checkpoint_pages: checkpoint_pages.clone(),
            tokens,
        })
    }

    /// [`ModelRunner::prepare`] over one appended context `context` of the rows, its tables
    /// gathered: `lengths` states the position each slot's first future token takes in it,
    /// `[slots + 1]` I32, and `page` the positions of one of its blocks. When `state` is `Some`,
    /// the rows' state pages and checkpoints are computed from its tables and the slots' rings,
    /// and at a stride above one the ring page each token keeps its state after; when `None`,
    /// the call states no field. Every page the call
    /// turns into an address is checked against the bounds the step was staged with
    /// ([`Column::Bound`]). Returns the inputs and the context's `[layers, tokens]` cache slots.
    pub(super) fn prepare_over(
        &self,
        (rows, tokens): (usize, usize),
        (lengths, context, page): (&Tensor, &Blocks, u32),
        state: Option<&StateTables>,
    ) -> Result<(Prepared, Tensor)> {
        let layers = context.layers();
        let ids = ops::empty(tokens, DType::U32)?;
        let parents = ops::empty(tokens, DType::I32)?;
        let positions = ops::empty(tokens, DType::I32)?;
        let slots = ops::empty((layers, tokens), DType::I64)?;
        // A drafter that draws its drafts draws each of the drafts a slot's next step holds
        // after a token by a draw of its own (`PrepareArgs::draws`).
        let draft_draws = match self.active.model.draws_drafts() {
            true => self.active.layout.width().saturating_sub(1),
            false => 0,
        };
        let draws = ops::empty((2 + draft_draws, tokens), DType::F32)?;
        let seq_lens = ops::empty(rows, DType::U32)?;
        let checkpoints = ops::empty(rows, DType::U32)?;
        let refused = ops::empty(rows, DType::U32)?;
        let following = ops::empty(tokens, DType::U32)?;
        let drawn = ops::empty(tokens, DType::I32)?;
        let draft_rows = ops::empty(tokens, DType::I32)?;
        // A call that states no field reads a table of no field and writes columns of none.
        let (state_tables, state_aligns, state_bytes) = match state {
            Some(state) => (
                state.tables.clone(),
                state.aligns.clone(),
                state.bytes.clone(),
            ),
            None => (
                ops::empty((rows, 1, 0), DType::U32)?,
                ops::empty(0, DType::U32)?,
                ops::empty(0, DType::I64)?,
            ),
        };
        let fields = state_aligns.dim(0)?;
        // The slots' spare pages, and the ring page each token keeps its state after in, of no
        // column for a step that keeps none.
        let (spares, stepped) = match state {
            Some(state) => (state.spares.clone(), state.strided),
            None => (
                ops::empty((0, self.active.config.slots as usize, 0), DType::I64)?,
                false,
            ),
        };
        let step_pages = ops::empty((fields, if stepped { tokens } else { 0 }), DType::I64)?;
        let state_pages = ops::empty((fields, rows), DType::I64)?;
        let checkpoint_pages = ops::empty((fields, rows), DType::I64)?;

        ops::call::<ops::progress::PrepareInputs>(ops::progress::PrepareArgs {
            lengths: ops::operand(lengths)?,
            future: ops::operand(self.active.slots.future())?,
            future_parents: ops::operand(self.active.slots.parents())?,
            logical: ops::operand(self.active.slots.logical())?,
            sampling: ops::operand(self.active.slots.sampling())?,
            rows: ops::operand(&self.column(Column::Progress, (rows, stage::PROGRESS_FIELDS))?)?,
            staged: ops::operand(&self.column(Column::StagedIds, tokens)?)?,
            staged_positions: ops::operand(&self.column(Column::Positions, tokens)?)?,
            tables: ops::operand(&context.tables)?,
            writable: ops::operand(&context.writable)?,
            seeds: ops::operand(&self.column(Column::Seeds, (rows, 2))?)?,
            state_tables: ops::operand(&state_tables)?,
            state_aligns: ops::operand(&state_aligns)?,
            ids: ops::operand(&ids)?,
            parents: ops::operand(&parents)?,
            positions: ops::operand(&positions)?,
            slots: ops::operand(&slots)?,
            draws: ops::operand(&draws)?,
            seq_lens: ops::operand(&seq_lens)?,
            checkpoints: ops::operand(&checkpoints)?,
            state_pages: ops::operand(&state_pages)?,
            checkpoint_pages: ops::operand(&checkpoint_pages)?,
            refused: ops::operand(&refused)?,
            page: u64::from(page),
            staged_following: ops::operand(&self.column(Column::StagedFollowing, rows)?)?,
            following: ops::operand(&following)?,
            drawn: ops::operand(&drawn)?,
            draft_rows: ops::operand(&draft_rows)?,
            bound: ops::operand(&self.column(Column::Bound, stage::BOUNDS)?)?,
            state_bytes: ops::operand(&state_bytes)?,
            spares: ops::operand(&spares)?,
            rotation: ops::operand(self.active.slots.rotation())?,
            step_pages: ops::operand(&step_pages)?,
            align: context.layout.align,
            page_bytes: context.layout.bytes,
        })?;

        let prepared = Prepared {
            step_pages: stepped.then_some(step_pages),
            ids,
            parents,
            positions,
            draws,
            seq_lens,
            state_pages: state.map(|_| state_pages),
            checkpoints,
            checkpoint_pages,
            refused,
            following,
            drawn,
            draft_rows,
        };
        Ok((prepared, slots))
    }
}
