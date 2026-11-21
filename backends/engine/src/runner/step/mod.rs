//! `StepRunner`: the runner of every causal language model.
//!
//! The runner holds its model through `crate::runner::model::TextModel` and never names a concrete one.
//! It owns the input tensors its forwards read, the request slots' device state and the
//! sampler over it, and its [`Graphs`]; it borrows the key/value cache, the recurrent state's
//! blocks included, as tensors its owner lends.
//!
//! ## The forward
//!
//! One function computes every bucket, on the meta device for the profile run, under a capture,
//! and again before each replay ([`Forward::forward`]). It is tensor operations and model calls
//! over the input tensors alone:
//!
//! ```text
//! pooled page tables [slots + 1, width] ─ index_select(slot rows) → Blocks::block_tables
//! next input tokens  [slots + 1, …]     ─ index_select(slot rows) → a decode's input ids
//! contexts           [slots + 1, w]     ─ index_select(slot rows) → TokenBatch::token_history
//! input ids                             → embed_input_ids         → hidden [tokens, hidden]
//! hidden, batch, cache, state           → forward                 → hidden [tokens, hidden]
//! hidden                                ─ index_select(logits rows) → compute_logits
//! logits [rows, vocabulary]             → Sampler::greedy | forward → tokens [rows]
//! logits, tokens                        → Sampler::score          → logprobs, ranks, candidates
//! hidden, targets (a scoring bucket)    → compute_logits, Sampler::score, in chunks
//! tokens, commit table                  → Sampler::commit_        → the slots' state
//! contexts, input ids                   ─ index_select(next contexts) → scatter(slots) → contexts
//! positions [slots + 1]                 ─ index_select(call slots) → each call's positions
//! ```
//!
//! A decode row's input token is the one the step before it committed into its slot, read on
//! the device, so a step can be issued behind the step it continues. Every bucket selects a
//! token per row and scores it: whether a row's request asked is not a value a captured graph
//! branches on, and the completion keeps what the batch asked for. The outputs and their order
//! are stated in [`output`].
//!
//! A model whose layers read token ids (`TextModel::token_history`) is lent the ids the
//! forward embeds and the `w` ids before each row its history declares, which its slot keeps
//! and the forward advances to the row's last `w` (`columns`, token ids).
//!
//! A model that declares an overwritten context is lent its fields as views of the cache's pool
//! (`KvCacheMemory::state_views`) and each state row's blocks as input columns: the live block
//! its request's table holds at `crate::batch::cache::LIVE`, read and written in place, and the
//! block of the checkpoint the row keeps (`columns`, state blocks).
//!
//! A runner lent a feature buffer ([`StepRunner::set_features`]) serves prefills with image
//! rows: before the replay the encoder output each image block names is copied from the block
//! the rank's tables hold into the buffer, and the forward of every prefill bucket takes the
//! marked rows' embeddings from it and lends the batch its rotary coordinates (`features`).
//!
//! ## A step
//!
//! Before a batch, the worker hands the runner the changes of the rank's device block table
//! ([`Runner::write_tables`]) and the copies that start with the batch ([`Runner::copy`]).
//! [`Runner::execute`] then serves the batch over that table:
//!
//! 1. the batch is checked and the smallest captured bucket that holds it is chosen;
//! 2. the cache slot each token writes is computed from its cache position through the table,
//!    and a call that would write an entry that is missing or read-only is refused
//!    (`columns::slot_mapping`);
//! 3. the batch's columns are padded to the bucket ([`columns`]);
//! 4. the slots the batch starts a request on are started, and its ban masks copied
//!    ([`slots`]);
//! 5. the batch's page work that precedes the forward is issued ([`PageWork::BeforeReplay`]);
//! 6. the padded columns are written into the input block, with the host values the forward
//!    computes, and the bucket's graph is replayed;
//! 7. the page work that follows the forward is issued ([`PageWork::AfterReplay`]);
//! 8. the step's outputs are copied to page-locked host memory behind it (`readback`);
//! 9. the event behind that copy is waited for, and the copies the batch took
//!    ([`PageWork::Ended`]); one `CallOutput` per call is assembled from the outputs on the
//!    host, in the batch's order, a refused call's as a failure.
//!
//! Steps 4 to 8 are issued on one stream in that order, which is the only synchronization
//! between them: the replay reads the slot state, the pooled page tables and the pages as the
//! copies before it left them.
//!
//! ## Steps in flight
//!
//! A batch that overlaps (`StepRunner::overlaps`: no expert union, no feature buffer) is served
//! in two turns of the worker. [`Runner::start`] issues steps 1 to 8 and returns; the runner's
//! lander thread waits for the event behind the step's read, reads the step's outputs into the
//! batch's output and wakes the worker, which meanwhile issues its next job, the next step
//! included, on the stream behind it. [`Runner::execute`] of the batch then settles the step with
//! the output the lander assembled: step 9. The host's work for a step (its columns, the forward
//! that writes the host values, the launch) is thus done while the device computes the step
//! before it, as the scheduler's queue depth intends: the next decode reads its input token from
//! the slot state the previous one committed on the device. The step's outputs are read from the
//! host copy, which no later
//! replay writes, and the slot state's staging turns and the input buffer's slots are written
//! again only once the stream has passed the copies that read them.
//!
//! A batch with no rows, which a group with copies queued and no other work is sent,
//! takes only step 9: the table's changes and the copies
//! reached the runner before it, nothing is replayed, the copies are waited for, and its output
//! names no call. A step that fails waits for the copies all the same before it returns.
//!
//! ## Page work
//!
//! The key/value cache belongs to the rank, which two runners of a device may share. The runner
//! takes its tensors at construction and never copies a page: the device block table's changes,
//! the copies of blocks and the state copies are issued by the rank's cache through the hook
//! given to [`StepRunner::set_page_work`]. A runner with no hook serves the batches that
//! carry no page work and refuses one that carries some. [`wiring`] builds the runner and the
//! hook from the rank's cache.
//!
//! ## Paired forwards
//!
//! While a generation update prepares, and while it is on trial when a probe judges
//! `Model::forward`, the worker computes a served batch again as a paired forward
//! (`Graphs::shadow`, `Graphs::agreement`), whose inputs
//! [`StepRunner::prepare_shadow_inputs`] writes. A prompt's is the same forward over other
//! pages: the rows write and read the scratch page set the cache lends
//! ([`StepRunner::set_scratch`]), the commit table is inert and no slot is started, so
//! nothing a serving request reads is written. A model that keeps a recurrent state advances
//! each row's state in a block of the same set, after the pages of the rows' contexts: the
//! forward first copies the row's live block into it, and keeps no checkpoint
//! (`columns::scratch_state`). A decode is paired before the step it shadows and reads the
//! state that step reads; a prompt is paired after it, so a row that continues a prompt reads
//! the state the served chunk left, and a prompt's first chunk reads none.
//!
//! A verification's paired forward computes before the served step (`crate::executor`) over its
//! requests' own blocks: it writes the positions and the per-token state blocks the served step
//! writes again after it, its commit table is inert, and the state it reads is the live block's,
//! which each side copies into the block of its last token's state and advances there, so the
//! live block is never written (`speculation`, paired verifications).
//!
//! The scratch page set is one set the rows of a batch share: `ceil(T / page) + R` pages for
//! the `T` tokens and `R` rows of the runner's largest bucket, and for a model that keeps a
//! recurrent state a state block for each of the `R` rows after them
//! ([`StepRunner::scratch_pages`]). It hands its pages to the rows in order, each row the pages
//! of the context it reads, its history copied in before the forward
//! ([`PageWork::BeforeShadow`]); state row `r` advances its state in the set's block `r`, which
//! lies at the same place in every paired forward ([`StepRunner::scratch_blocks`]). A batch
//! whose rows' contexts need no more than `T` tokens always fits, since a row wastes less than
//! one page. A batch whose rows need more pages than the set holds has no paired forward: it is
//! reported uncompared (`Graphs::unpaired`), and the batch itself was served as it was.
//!
//! A batch whose rows name no request slot is one the engine formed for an update's paired
//! forwards when no running request presents a step ([`synthetic`]). Its rows own no live
//! block, page or slot: each reads and writes only its pages and its state block of the set,
//! where the paired forward before it left its history, and a verification of such rows
//! computes over the set's pages and state blocks too
//! ([`StepRunner::prepare_scratch_verification`]).
//!
//! ## Expert unions
//!
//! A runner whose model's experts are split across ranks is a member of an expert union
//! ([`StepRunner::join_union`], [`experts`]). Its buckets are captured once per capacity
//! class, with the join bucket beside them. Before the replay of a batch the member agrees
//! the step's capacity with the other members, which blocks until each has entered, and
//! replays the smallest class of its bucket that holds it; a member with no batch is driven
//! by a join batch (`Shape::expert_join`) and replays the join bucket, the forward of one row
//! that holds no token. Everything of a step that can refuse the batch is done before the agreement: once
//! a step is agreed, every member launches it, or the others wait on their devices.
//!
//! ## Shapes
//!
//! What a kernel generation's options fix of the runner is its shape: the buckets, the
//! candidates a scored row reports and the drafts a verification holds (`GraphOptions`), with
//! what follows from them (the config, the input layout, the samplers, the ban masks, a
//! speculating runner's kept outputs, the feature buffer) and the graphs captured for them. A
//! generation of other options prepares the shape beside the serving one ([`Runner::reshape`]):
//! its graphs are made over the runner's region or one of their own ([`Graphs::over`]) and
//! every bucket of the shape is captured for them by the worker's capture thread
//! ([`Runner::reshaped_capturer`]), while the serving shape serves. The switch exchanges the two
//! whole at a batch boundary ([`Runner::switch_shape`]), the serving one kept until the commit
//! ([`Runner::commit_shape`]) and served again after a rollback ([`Runner::rollback_shape`]).
//! The request slots' state, the cache and the recurrent state's views of it, the scratch page
//! set, the page work and the expert union are the runner's whatever shape serves; a step lands
//! with the candidates of the shape that launched it.
//!
//! ## Speculation
//!
//! A runner whose config states drafts speculates with its model's drafter ([`speculation`]).
//! Its decode buckets are verification buckets, and every prefill and verification bucket has
//! the drafter's bucket of its rows and tokens beside it. A step replays two graphs back to
//! back: the batch's own, which for a verification samples every token, accepts the drafts
//! its samples agree with and commits them, and the drafter's, which writes the draft cache
//! and proposes each row's next drafts. Nothing is read back between them: what the second
//! graph and the completion read of the first is kept in the runner's memory. A drafter whose
//! layers keep a state (`crate::runner::model::Drafter::state_layers`) is lent its live rows by each of its forwards,
//! and every proposal is the argmax of the model's head over the drafter's own read of its
//! output (`crate::runner::model::Drafter::logits_rows`).

mod columns;
mod execute;

use self::execute::{
    at_capacity, check_cache, check_draft_cache, check_state, instance_speculation,
    refuse_drawn_rows, stated,
};
pub(crate) mod experts;
mod features;
mod output;
mod readback;
mod slots;
pub mod speculation;
mod synthetic;
pub(crate) mod vision;
pub(crate) mod wiring;

use std::cell::{Cell, RefCell};
use std::collections::VecDeque;
use std::ops::Range;
use std::sync::{Arc, Mutex};
use std::thread::JoinHandle;
use std::time::Instant;

use crate::batch::{Batch, BatchOutput, Shape as BatchShape, StepMode, TimingCounters};
use nn::TokenBatch;
use platform::Stream;
use service::span::{self, Stage};
use tensor::{DType, Shape, Tensor};
use uniserve::sampling::commit::COMMIT_FIELDS;
use uniserve::sampling::parameters::{PARAMETER_COLUMNS, TEMPERATURE};

use self::columns::{Column, Layout, Refusal};
use self::experts::{Member, Regions};
use self::features::Features;
use self::readback::{Pending, Readback};
use self::slots::Slots;
use self::speculation::{DraftPool, Entry, Kept, Speculation};
use crate::error::Waker;
use crate::error::{Error, Result};
use crate::memory::buffers::BufferMemory;
use crate::memory::context::{self, state_layers};
use crate::memory::pool::{Blocks, CacheLayout, scratch};
use crate::memory::tables::{BlockCopy, BlockTables, Change};
use crate::runner::DeviceCopy;
use crate::runner::buckets::{Bucket, Buckets};
use crate::runner::graphs::Graphs;
use crate::runner::model::{Sampling, Scores, StateViews};
use crate::runner::policy::{self, Decision, Policy};
use crate::runner::{Forward, GraphOptions, Measure, Runner};
use service::lock;

/// The tokens one chunk of a scoring bucket's prompt projection holds: a chunk's logits and
/// log-probabilities are `[SCORE_ROWS, vocabulary]` FP32 each (39 MB over 151936 tokens), and
/// the next chunk takes the memory the one before it returned.
const SCORE_ROWS: usize = 64;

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
    /// The pages of the scratch page set a paired forward's rows share
    /// ([`StepRunner::scratch_pages`]), and zero for a runner that computes no paired
    /// forward. A batch whose rows' contexts and states need more is not compared. For a model
    /// that keeps a recurrent state, the set holds a state block of `state_units` pages for each
    /// row of the largest bucket beside the pages of its contexts.
    pub scratch_pages: u32,
    /// The drafts a verification holds at most (`speculative_config.num_draft_tokens`), and
    /// zero for a runner that speculates nothing. A runner that states some serves its decode
    /// steps as verifications and runs its model's drafter behind every step.
    pub drafts: u32,
    /// How the draft cache lies in the cache's unit pool ([`DraftPool::of`]): stated exactly
    /// when `drafts` is above zero.
    pub draft_pool: Option<DraftPool>,
    /// The class of the cache's state group, in which a request's table names its state blocks,
    /// and the most frames one state of a field spans (`crate::memory::pool::StateCells`):
    /// `None` and zero for a model that keeps no recurrent state.
    pub state_class: Option<u8>,
    /// The frames of the field of the most frames (`state_class`); zero without one.
    pub state_frames: u32,
    /// The units of one block of the state group (`CacheLayout::state_units`); zero without
    /// one.
    pub state_units: u32,
}

/// Which part of a batch's page work the rank's cache issues, with what that part reads.
#[derive(Clone, Copy)]
pub enum PageWork<'a> {
    /// The rank's device block table changed at these positions since the last batch
    /// ([`BlockTables::take_changes`]): the units the buffer pool allocated are reset and the
    /// pooled page tables' rows that changed are written, before the next forward reads them.
    Tables(&'a [Change]),
    /// Queries whether applying these V1 transitions would change the hardware VMM protection
    /// (`ReadWrite <-> ReadOnly`) of any currently-mapped segment, without mutating protections.
    WillChangeProtection(&'a [(storage::runtime::Run, bool)], &'a Cell<bool>),
    /// Per-run writability transitions `(run, writable)` for V1 read-only VMM enforcement on
    /// published shared blocks.
    Protect(&'a [(storage::runtime::Run, bool)]),
    /// The copies of blocks that start with the next batch ([`BlockTables::start_copy`]): each
    /// from its first run to its second, ended before the batch is.
    Copies(&'a [BlockCopy]),
    /// What the forward of the batch reads: its state copies are resolved through the tables,
    /// each a checkpoint's block and the live block of the request that continues from it, and
    /// refused where an entry is missing or the live block is read-only; each checkpoint is
    /// copied into the live block.
    BeforeReplay(&'a Batch, &'a BlockTables),
    /// The batch ended, or failed, or the batch another runner served that the copies started
    /// with ([`Runner::wait_copies`]): the copies issued since the last end are waited for, so
    /// the device has completed them when the runner returns.
    Ended,
    /// Whether the cache's memory holds the region of this number (`KvCacheMemory::holds`): the
    /// hook sets the flag when it does, and issues nothing.
    Holds(u8, &'a Cell<bool>),
    /// What a paired forward of the batch reads: the pages its rows have cached are copied into
    /// the rows' scratch pages, row `r`'s from the first page of the set it takes, the slice's
    /// entry `r` (`columns::scratch_spans`).
    BeforeShadow(&'a Batch, &'a [u32]),
}

/// The seam through which the rank's cache issues a batch's page work on the runner's stream
/// ([`StepRunner::set_page_work`]).
pub(crate) type PageWorkHook = Box<dyn FnMut(PageWork<'_>) -> Result<()> + Send>;

/// The runner of a causal language model (module documentation).
pub struct StepRunner {
    model: Arc<crate::package::PackageModel>,
    config: StepConfig,
    graphs: Graphs,
    /// Where each input tensor lies in the input block.
    layout: Layout,
    /// The request slots' device state.
    slots: Slots,
    /// The model's attention groups, as the cache lends them: each group's `block_tables` is
    /// the group's pooled page table.
    cache: Vec<Blocks>,
    /// The views of the recurrent state's fields over the cache's pool, when the model keeps
    /// one: what every shape's forwards address the rows' blocks in.
    state: Option<StateViews>,
    /// The state group's pooled writable checkpoint table, `[slots + 1, width]` U32, read by
    /// device `prepare_inputs` to resolve `checkpoint_blocks` without host lookups.
    state_table: Option<Tensor>,
    /// What issues a batch's page work; `None` for a runner that serves no batch with any.
    page_work: Option<PageWorkHook>,
    /// The scratch page set of paired forwards, group for group as `cache`; empty for a
    /// runner that was lent none.
    scratch: Vec<Blocks>,
    /// The views of the recurrent state's fields over the scratch page set, for a model that
    /// keeps one: what a paired forward of a decode or a prompt advances its rows' states in.
    scratch_state: Option<StateViews>,
    /// Whether the prepared inputs are a decode's or a prompt's paired forward's: the forward
    /// then computes over `scratch` and `scratch_state`. Set by [`StepRunner::prepare_shadow_inputs`] and cleared by every
    /// other fill of the input block, so no capture and no replay computes over the scratch set.
    paired: Cell<bool>,
    /// Whether the prepared inputs are a verification's paired forward's: the forward then
    /// computes over its requests' own blocks, its recurrent state copied from the live blocks
    /// first, and writes none a later step reads (`speculation`). Set and cleared as `paired`.
    verification: Cell<bool>,
    /// The buckets the runner states: the config's, or their capacity classes and the join
    /// bucket for a member of an expert union. These are the shapes the base prepares; the
    /// runner package captures those it replays ([`Policy`]).
    buckets: Buckets,
    /// The deployment's runner over the buckets: which are captured, and whether a step
    /// replays one or executes now.
    policy: Arc<Mutex<Policy>>,
    /// Whether the runner decided to execute the step [`StepRunner::choose`] chose last
    /// rather than replay its graph.
    eager: Cell<bool>,
    /// What the runner decided for the drafter's forward behind the step
    /// [`StepRunner::choose`] chose last, for a runner that speculates; `None` for a member
    /// of an expert union, whose drafter replays the graph behind the class the members agree.
    drafting: RefCell<Option<Decision>>,
    /// This rank's member of the expert union, for a model whose experts are split across
    /// ranks.
    union: Option<Member>,
    /// What the member of the union lends the runner's forwards: the transport's regions, with
    /// which every forward instance of the runner shapes its exchange.
    regions: Option<Regions>,
    /// What a runner that speculates holds beside its sampler: the draft cache it is lent,
    /// the selection of its verifications and what its forwards keep.
    speculation: Option<Speculation>,
    /// The draft cache as the rank's cache lends it, for a cache that lays one out
    /// ([`StepRunner::set_draft_cache`]): what a shape that verifies drafts computes its
    /// drafter's forwards over, whether or not the serving shape speculates.
    draft_cache: Option<Blocks>,
    /// The stream the graphs replay on; `None` for graphs that hold no device.
    stream: Option<Stream>,
    /// The feature buffer of prefills with image rows, for a runner lent one.
    features: Option<Features>,
    /// Integrated vision image-encoding state when the model declares a content-keyed image context.
    vision: Option<vision::VisionState>,
    /// The bytes of the input block of the step being prepared: a batch's columns are padded
    /// here, where a refusal costs nothing, before anything of the step is issued.
    inputs: Vec<u8>,
    /// The page-locked memory each step's outputs are copied to behind it, which the runner's
    /// lander thread reads them from; `None` for graphs that hold no device.
    readback: Option<Arc<Mutex<Readback>>>,
    /// The steps [`Runner::start`] launched and whose settling turn has not come, oldest first:
    /// each batch's landed outputs, which the lander thread fills.
    flights: VecDeque<(crate::batch::BatchId, Arc<Landed>)>,
    /// The thread that wakes the worker once a step in `flights` completed on the device,
    /// started with the runner's first such step.
    lander: Option<Lander>,
    /// The shape a kernel generation of other options prepared beside the serving one, with
    /// the generation's number ([`Runner::reshape`]).
    prepared: Option<(u64, Form)>,
    /// The shape that served before the generation of this number switched to its own, kept
    /// for its rollback until its commit ([`Runner::switch_shape`]).
    kept: Option<(u64, Form)>,
    /// The serving shape computing with the model a generation of other modules prepared, with
    /// the generation's number ([`Runner::prepare_model`]): a forward instance over graphs beside
    /// the runner's, whose input tensors are the runner's, holding the model and its runner
    /// policy. It writes the host values of each step that computes at the generation
    /// ([`StepRunner::writer`]) and is what the generation's paired forwards compute with.
    next_model: Option<(u64, Box<StepRunner>)>,
    /// After the switch to the generation of this number, the instance [`StepRunner::next_model`]
    /// was holding the model and the policy that served before: it writes the host values of the
    /// steps that still compute at the kept generation (a batch stamped before the switch, a
    /// bucket the generation holds), until the generation commits or serves it again on a
    /// rollback ([`Runner::switch_model`]).
    kept_model: Option<(u64, Box<StepRunner>)>,
}

/// One shape of a runner: what a kernel generation's options fix of it, and the graphs captured
/// for them (module documentation, "Shapes"), as the fields of [`StepRunner`] of the same
/// names, which a switch exchanges whole.
struct Form {
    model: Arc<crate::package::PackageModel>,
    config: StepConfig,
    graphs: Graphs,
    layout: Layout,
    slots: Slots,
    buckets: Buckets,
    policy: Arc<Mutex<Policy>>,
    speculation: Option<Speculation>,
    features: Option<Features>,
}

/// A step the runner launched and has not landed: what its landing reads beside its batch.
struct Flight {
    /// The bucket that served the batch.
    bucket: Bucket,
    /// The calls refused before the step was issued, by their index among the batch's calls.
    refused: Vec<Refusal>,
    /// The step's outputs, and behind them the drafter's proposals, on their way to the host.
    pending: Pending,
    /// How many of the read tensors are the drafter's proposals, the last ones.
    proposals: usize,
    /// Whether the shape that launched the step speculates, so its calls carry the drafter's
    /// proposals: a switch between its launch and its landing does not change it.
    speculates: bool,
    /// The candidates each scored row of the step reports: the shape's that launched it, which a
    /// switch between its launch and its landing does not change.
    candidates: u32,
    /// The vocabulary of the model that launched the step: a token at or past it is no token.
    vocabulary: u32,
    /// When the runner took the batch, and when it launched the step.
    started: Instant,
    launched: Instant,
}

/// The outputs of a step the runner's lander thread landed, which the batch's settling turn
/// takes ([`Runner::execute`]).
#[derive(Default)]
struct Landed(Mutex<Option<Result<BatchOutput>>>);

/// A step the lander thread lands: its flight, the batch it serves, the readback its outputs
/// are copied to, where it leaves them and whom it wakes then.
struct Landing {
    flight: Flight,
    batch: Arc<Batch>,
    /// The event behind the copy of the step's outputs to the host.
    event: Arc<platform::Event>,
    readback: Arc<Mutex<Readback>>,
    landed: Arc<Landed>,
    resume: Waker,
}

impl Landing {
    /// Waits until the device completed the step and its outputs reached the host, assembles
    /// the batch's output from them, leaves it for the settling turn and wakes the worker. The
    /// wait holds nothing the worker takes: it issues the next steps' reads meanwhile, and the
    /// read takes the readback once the outputs are there.
    fn land(self) {
        // A failed wait is the read's to report: it waits on the same event, and the device's
        // failure fails the batch there.
        let _ = self.event.synchronize();
        let output = land(&mut lock(&self.readback), &self.batch, self.flight);
        *lock(&self.landed.0) = Some(output);
        (self.resume)();
    }
}

/// The thread that lands each step a runner launched ahead of its settling turn
/// ([`Runner::start`]): it waits until the device completed the step, reads its outputs from the
/// host copy into the batch's output and wakes the worker, which settles the batch. It is what
/// keeps the worker thread from blocking on a step, and from reading one, while it could issue
/// the next: the wait for the device and the read move here, and the worker blocks only on its
/// queue.
struct Lander {
    steps: Option<crossbeam_channel::Sender<Landing>>,
    thread: Option<JoinHandle<()>>,
}

impl Lander {
    /// Starts the thread, which ends once the lander is dropped and every step passed to it was
    /// landed.
    fn spawn() -> Result<Self> {
        let (steps, landings) = crossbeam_channel::unbounded::<Landing>();
        let thread = std::thread::Builder::new()
            .name("lander".to_owned())
            .spawn(move || {
                for landing in landings {
                    landing.land();
                }
            })
            .map_err(|error| Error::transport_source("starting a runner's lander thread", error))?;

        Ok(Self {
            steps: Some(steps),
            thread: Some(thread),
        })
    }

    /// Lands `landing` once every step passed over before it was landed; the landing back when
    /// the thread has stopped.
    fn watch(&self, landing: Landing) -> std::result::Result<(), Landing> {
        match &self.steps {
            Some(steps) => steps.send(landing).map_err(|returned| returned.0),
            None => Err(landing),
        }
    }
}

/// Lands `flight`, the step a runner launched for `batch`: waits until the device completed it
/// and its outputs reached `readback`'s host memory, and assembles one `CallOutput` per call, in
/// the batch's order, a refused call's as a failure (step 8 of the module documentation, but
/// for the copies the batch took).
fn land(readback: &mut Readback, batch: &Batch, flight: Flight) -> Result<BatchOutput> {
    let Flight {
        bucket,
        refused,
        pending,
        proposals,
        speculates,
        candidates,
        vocabulary,
        started,
        launched,
    } = flight;

    let (landed, mut calls) = readback.read_with(pending, |all_outputs| {
        let split = all_outputs.len().saturating_sub(proposals);
        let (outputs, proposal_slices) = all_outputs.split_at(split);

        let mut calls = if bucket.is_verify() {
            output::verification_output_slices(
                &batch.columns,
                &bucket,
                vocabulary,
                candidates,
                outputs,
            )?
        } else {
            output::calls_output_slices(&batch.columns, &bucket, vocabulary, candidates, outputs)?
        };
        if speculates {
            let mut steps = Vec::with_capacity(proposal_slices.len());
            for step in proposal_slices {
                steps.push(step.as_slice::<u32>(DType::U32)?);
            }
            speculation::propose_slices(batch, vocabulary, &steps, &mut calls)?;
        }
        Ok(calls)
    })?;
    span::end(Stage::CopyOut, batch.id.0);
    let _postprocess = span::enter(Stage::Postprocess, batch.id.0);

    output::refuse(&mut calls, &refused);

    let host = launched.duration_since(started) + landed.elapsed();
    Ok(BatchOutput {
        calls,
        timing: TimingCounters {
            // The worker states the wait it saw before it called the runner.
            queued_us: 0,
            device_us: landed.duration_since(launched).as_micros() as u64,
            // Nothing is transferred for a completion: the scheduler reads it here.
            copy_us: 0,
            host_us: host.as_micros() as u64,
        },
        forward_stats: None,
    })
}

impl Drop for Lander {
    fn drop(&mut self) {
        drop(self.steps.take());
        if let Some(thread) = self.thread.take() {
            let _ = thread.join();
        }
    }
}

impl StepRunner {
    /// Writes the state columns of an idle step of `bucket` into `columns` for a runner lent a
    /// recurrent state: its rows and tokens name no block ([`columns::idle_state`]), so a
    /// capture's, a rehearsal's or a warm-up's forward reads and writes no request's state,
    /// whatever the input block held before.
    /// The inputs of a join (`forward`): the idle columns of a decode of one row, whose row
    /// holds no token, so its routed layers dispatch no route.
    fn join_inputs(&self, columns: &mut [u8]) -> Result<()> {
        let joined = Bucket::decode(1, true);
        let idle = columns::idle(&joined, self.config.page_size, self.config.max_kv_len);
        columns::fill(
            &self.layout,
            self.config.slots,
            self.model.vocabulary(),
            &idle,
            &joined,
            &[],
            None,
            columns,
        )?;
        self.layout.put(columns, Column::LiveTokens, &[0_u32])?;
        self.idle_state(&joined, columns)
    }

    fn idle_state(&self, bucket: &Bucket, columns: &mut [u8]) -> Result<()> {
        if self.config.state_class.is_none() {
            return Ok(());
        }
        let frames = self.config.state_frames as usize;

        columns::idle_state(&self.layout, frames, bucket.is_verify(), bucket, columns)
    }

    /// The bytes of the input tensors of a runner of `model` under `config`: the `inputs` its
    /// [`Graphs`] are made with.
    ///
    /// # Errors
    ///
    /// [`Error::Invalid`] for a config with no bucket.
    pub fn input_bytes(config: &StepConfig, model: &crate::package::PackageModel) -> Result<u64> {
        Ok(stated(config, model)?.1.bytes())
    }

    /// The function names a runner of `model` over `buckets`, the buckets with their drafts
    /// (`Buckets::with_drafts`), serves: those its buckets are launched as (`Buckets::functions`),
    /// with no refill for a model whose layers or drafter keep a recurrent state.
    pub(crate) fn served_functions(
        buckets: &Buckets,
        model: &crate::package::PackageModel,
    ) -> Vec<String> {
        let stateless = state_layers(&model.contexts()).is_empty();

        buckets
            .functions()
            .into_iter()
            .filter(|function| function != "refill" || stateless)
            .collect()
    }

    /// The pages of the scratch page set paired forwards of a runner of `buckets` compute over,
    /// for pages of `page_size` tokens and state blocks of `state_units` units:
    /// `ceil(T / page_size) + R` for the `T` tokens and `R` rows of the largest bucket
    /// (`Buckets::bounds`), then `R · state_units`, a state block for each row.
    ///
    /// The rows of a batch share the set and take its pages in order, each the pages of the
    /// context it reads, and a row wastes less than one page, so every batch whose rows' contexts
    /// sum to at most `T` tokens fits: a prompt's chunks with no history always do. Each state
    /// row advances its state in its own block of the pages after those
    /// ([`StepRunner::scratch_blocks`]).
    pub(crate) fn scratch_pages(buckets: &Buckets, page_size: u32, state_units: u32) -> u32 {
        let rows = buckets.bounds().0;

        Self::scratch_context(buckets, page_size).saturating_add(rows.saturating_mul(state_units))
    }

    /// The pages of the scratch page set the contexts of a paired forward's rows take at most,
    /// `ceil(T / page_size) + R` ([`StepRunner::scratch_pages`]): the state blocks lie after
    /// them.
    fn scratch_context(buckets: &Buckets, page_size: u32) -> u32 {
        let (rows, tokens) = buckets.bounds();

        tokens.div_ceil(page_size.max(1)).saturating_add(rows)
    }

    /// The first page of each state block of the scratch page set a paired forward of `rows`
    /// state rows advances their states in: state row `r`'s block is the `state_units` pages
    /// from `C + r · state_units` on, `C` the pages the rows' contexts take at most
    /// ([`StepRunner::scratch_context`]). A row's block is thus the same in every paired forward
    /// whatever the contexts of the batch take, so an engine-formed row that continues the history
    /// an earlier paired forward left in the set finds its state where that forward advanced it
    /// (`synthetic`). Empty for a model that keeps no recurrent state.
    fn scratch_blocks(&self, rows: u32) -> Vec<u32> {
        let units = self.config.state_units;
        if units == 0 {
            return Vec::new();
        }

        let context = Self::scratch_context(&self.config.buckets, self.config.page_size);
        (0..rows).map(|row| context + row * units).collect()
    }

    /// Why a paired forward of `batch`, whose rows take the scratch pages `spans`
    /// (`columns::scratch_spans`), cannot compute over the set: its rows' contexts take more
    /// pages than the set keeps for contexts ([`StepRunner::scratch_context`]). `None` when it
    /// fits.
    fn outgrows_scratch(&self, batch: &Batch, spans: &[Range<u32>]) -> Option<String> {
        let needed = spans.last().map_or(0, |span| span.end);
        let context = Self::scratch_context(&self.config.buckets, self.config.page_size);

        (needed > context).then(|| {
            format!(
                "batch {}: its {} rows' contexts take {needed} scratch pages of {} tokens and the \
                 scratch page set holds {context} for contexts",
                batch.id.0,
                spans.len(),
                self.config.page_size,
            )
        })
    }

    /// The bytes a cache write of a paired forward of a runner under `config`, over a cache of
    /// `layout`, writes in place beyond what the same call of a profiled forward writes, which
    /// the shadow region holds beside the largest profiled call (`Graphs::shadow_peak`): one
    /// layer of the scratch page set (`memory::pool::scratch::in_place`), the pages a paired
    /// forward's cache writes write instead of the cache's. Zero for a runner that computes no
    /// paired forward. What every other paired call writes in place, the request slots' state
    /// and a speculating runner's kept outputs included, is the profiled call's own.
    pub(crate) fn cache_writes(config: &StepConfig, layout: &CacheLayout) -> u64 {
        scratch::in_place(layout, config.scratch_pages)
    }

    /// The bytes of device memory a runner of `model` that speculates under `config` keeps its
    /// target forwards' outputs in: each bucket's chosen tokens and scores and the rows the
    /// largest one's forward returns, `TextModel::stream_width` wide in the model's element
    /// type, which the drafter's forward reads. Zero for a config that states no drafts.
    ///
    /// # Errors
    ///
    /// [`Error::Invalid`] for a config with no bucket, or one that states drafts and no draft
    /// pool.
    pub(crate) fn kept_bytes(
        config: &StepConfig,
        model: &crate::package::PackageModel,
    ) -> Result<u64> {
        if config.drafts == 0 {
            return Ok(0);
        }
        let layout = stated(config, model)?.1;

        Kept::bytes(
            layout.rows(),
            layout.tokens(),
            config.candidates,
            model.stream_width(),
            model.dtype(),
        )
    }

    /// The bytes of device memory the request slots' state takes for a runner of `model` under
    /// `config`: the count and bias tables over the model's vocabulary, the commit state, the
    /// ban masks, and the contexts where its forwards read them, which the runner allocates
    /// when its graphs hold a device.
    ///
    /// # Errors
    ///
    /// [`Error::Invalid`] for a config with no bucket.
    pub(crate) fn slot_bytes(
        config: &StepConfig,
        model: &crate::package::PackageModel,
    ) -> Result<u64> {
        let layout = stated(config, model)?.1;

        Ok(Slots::bytes(
            config.slots,
            model.vocabulary(),
            layout.rows() as u32,
            future_width(config),
            model.token_history(),
        ))
    }

    /// A runner of `model` under `config`.
    ///
    /// - `graphs` are made for [`StepRunner::input_bytes`] bytes of input tensors.
    /// - `stream` is the stream `graphs` replay on, on which the runner issues the slot
    ///   state's writes; `None` for graphs that hold no device (`Graphs::meta`), whose runner
    ///   computes over meta tensors.
    /// - `cache` is the model's attention groups, in the order its attention layers index
    ///   them, as the rank's cache lends them: each group's planes and workspace, and in
    ///   `block_tables` the group's **pooled** page table, `[slots + 1, width]` U32, row
    ///   `slot` holding the pages of the request on that slot and the last row naming the
    ///   padding unit alone. A forward gathers its rows' tables from it.
    /// - `state` is the views of the recurrent state's fields over the cache's pool, in the layout
    ///   of `crate::runner::model::StateViews`, for a model that keeps one: a view per field of
    ///   every layer of the model's runs (`crate::memory::context::state_layers`,
    ///   `KvCacheMemory::state_views`).
    ///
    /// The caller keeps the memory of `cache` and `state` valid and at its addresses for as
    /// long as the runner exists, and writes it only on `stream`.
    ///
    /// # Errors
    ///
    /// [`Error::Invalid`] for a bucket that is no causal forward, input tensors `graphs` do
    /// not hold, a stream without a device or the reverse, a cache that is not the model's
    /// layers over `config`'s page size and slots, views that are not the model's fields or a
    /// config whose state class and frames are not stated exactly with them, or a config that
    /// states drafts for a model that loaded no drafter or without the draft pool of
    /// its cache; the refusals of the slot state's allocation and of the sampler.
    pub fn new(
        model: Arc<crate::package::PackageModel>,
        config: StepConfig,
        graphs: Graphs,
        stream: Option<Stream>,
        cache: Vec<Blocks>,
        state: Option<StateViews>,
    ) -> Result<Self> {
        for bucket in config.buckets.iter() {
            bucket.causal_lm()?;
        }
        let (buckets, layout) = stated(&config, &model)?;

        if graphs.enter().is_ok() != stream.is_some() {
            return Err(Error::Invalid(
                "a causal runner takes the stream of its graphs, and none for graphs that hold \
                 no device"
                    .into(),
            ));
        }
        check_cache(&model, &config, &cache)?;
        check_state(&model, state.as_ref())?;
        if state.is_some() != (config.state_class.is_some() && config.state_frames > 0) {
            return Err(Error::Invalid(
                "a runner lent a recurrent state states its class and frames, and one lent none \
                 states neither"
                    .into(),
            ));
        }

        let vocabulary = model.vocabulary();
        let slots = Slots::new(
            stream.clone(),
            config.slots,
            vocabulary,
            layout.rows() as u32,
            future_width(&config),
            model.token_history(),
        )?;
        if config.candidates > vocabulary {
            return Err(Error::Invalid(format!(
                "{} reported candidates of a vocabulary of {vocabulary}",
                config.candidates
            )));
        }

        let speculation = match config.draft_pool {
            Some(pool) if config.drafts > 0 => {
                if !model.has_drafter() {
                    return Err(Error::Invalid(
                        "the deployment speculates and its model loaded no drafter".into(),
                    ));
                }

                // The drafter reads the rows the model's forward returns, which are its
                // streams for a model that carries several.
                let kept = Kept::new(
                    stream.as_ref(),
                    layout.rows(),
                    layout.tokens(),
                    config.candidates,
                    model.stream_width(),
                    model.dtype(),
                )?;

                Some(Speculation {
                    drafts: config.drafts,
                    pool,
                    kept,
                    draft: None,
                })
            }
            _ => None,
        };

        let readback = stream
            .as_ref()
            .map(|stream| Arc::new(Mutex::new(Readback::new(stream.device()))));
        let policy = Policy::new((model.builtins(), model.module().as_ref()), buckets.iter())?;
        let runner = Self {
            buckets,
            policy: Arc::new(Mutex::new(policy)),
            eager: Cell::new(false),
            drafting: RefCell::new(None),
            speculation,
            draft_cache: None,
            model,
            config,
            graphs,
            layout,
            slots,
            cache,
            state,
            state_table: None,
            page_work: None,
            scratch: Vec::new(),
            scratch_state: None,
            paired: Cell::new(false),
            verification: Cell::new(false),
            union: None,
            regions: None,
            stream,
            features: None,
            vision: None,
            inputs: Vec::new(),
            readback,
            flights: VecDeque::new(),
            lander: None,
            prepared: None,
            kept: None,
            next_model: None,
            kept_model: None,
        };

        // Every input tensor lies inside the block the graphs were made for.
        let block = runner.layout.bytes() as usize;
        if runner.graphs.input(0, block, DType::U8).is_err() {
            return Err(Error::Invalid(format!(
                "the graphs hold fewer than the {} bytes of the runner's input tensors",
                runner.layout.bytes()
            )));
        }
        Ok(runner)
    }

    /// Builds a [`StepRunner`] configured to serve vision image encoding for `model`.
    pub(crate) fn for_vision(
        model: Arc<crate::package::PackageModel>,
        graphs: Graphs,
        stream: Option<Stream>,
        memory: Arc<BufferMemory>,
        (class, rows): (u8, u32),
        threads: std::num::NonZeroUsize,
    ) -> Result<Self> {
        let vision = vision::VisionState::new(&model, memory, class, rows, threads)?;
        let input_bytes = vision::input_bytes(&model, rows)? as usize;
        if graphs.input(0, input_bytes, DType::U8).is_err() {
            return Err(Error::Invalid(format!(
                "the graphs hold fewer than the {input_bytes} bytes of the vision runner's input pixels"
            )));
        }
        let dummy_buckets = Buckets::for_batch(Some(&[1]), Some(&[1]), 1, 1, false)?;
        let layout = Layout::of(dummy_buckets.iter(), 0, (0, 0, 0))?;
        let slots = Slots::new(None, 1, model.vocabulary().max(1), 1, 1, None)?;
        let config = StepConfig {
            functions: vec!["encode_image".to_owned()],
            buckets: dummy_buckets.clone(),
            slots: 1,
            page_size: 1,
            max_kv_len: 1,
            candidates: 0,
            scratch_pages: 0,
            drafts: 0,
            draft_pool: None,
            state_class: None,
            state_frames: 0,
            state_units: 0,
        };
        let policy = Policy::new((model.builtins(), None), std::iter::empty())?;
        Ok(Self {
            model,
            config,
            graphs,
            layout,
            slots,
            cache: Vec::new(),
            state: None,
            state_table: None,
            page_work: None,
            scratch: Vec::new(),
            scratch_state: None,
            paired: Cell::new(false),
            verification: Cell::new(false),
            buckets: dummy_buckets,
            policy: Arc::new(Mutex::new(policy)),
            eager: Cell::new(false),
            drafting: RefCell::new(None),
            union: None,
            regions: None,
            speculation: None,
            draft_cache: None,
            stream,
            features: None,
            vision: Some(vision),
            inputs: Vec::new(),
            readback: None,
            flights: VecDeque::new(),
            lander: None,
            prepared: None,
            kept: None,
            next_model: None,
            kept_model: None,
        })
    }

    /// Lends the runner the draft cache its drafter's forwards compute over. A runner whose
    /// config states no drafts keeps it for the shape of a kernel generation that verifies
    /// drafts ([`Runner::reshape`]).
    ///
    /// `draft` is the draft group as the rank's cache lends it: the drafter's planes, pages of the
    /// draft pool's page size, and the workspace. Its `block_tables` is not read: a forward
    /// states each row's pages as an input column. The caller keeps its memory as it keeps the
    /// cache's.
    ///
    /// # Errors
    ///
    /// [`Error::Invalid`] for a runner whose config states no draft pool, or a draft cache that
    /// is not over the draft pool's pages or not the drafter's layers.
    pub fn set_draft_cache(&mut self, draft: Blocks) -> Result<()> {
        let Some(pool) = self.config.draft_pool else {
            return Err(Error::Invalid(
                "a draft cache lent to a runner whose config states no draft pool".into(),
            ));
        };
        if draft.block_size != pool.page {
            return Err(Error::Invalid(format!(
                "a draft cache over pages of {} tokens, and the draft pool's are of {}",
                draft.block_size, pool.page
            )));
        }
        if self.speculation.is_none() {
            self.draft_cache = Some(draft);
            return Ok(());
        }

        check_draft_cache(&self.model, &draft)?;
        if let Some(speculation) = self.speculation.as_mut() {
            speculation.draft = Some(draft.clone());
        }
        self.draft_cache = Some(draft);
        Ok(())
    }

    /// Sets what issues a batch's page work on the runner's stream.
    ///
    /// The runner calls `hook` on the worker thread: with [`PageWork::Tables`] for the
    /// changes of the device block table the worker hands it, with [`PageWork::Copies`] for
    /// the copies that start with a batch, and for every batch it serves with
    /// [`PageWork::BeforeReplay`] after the slot state's writes and before the replay, and with
    /// [`PageWork::Ended`] once the batch ended or failed; between batches, with
    /// [`PageWork::Holds`] for the regions the worker asks the runner whether it maps, and
    /// with [`PageWork::Ended`] when the worker waits for its copies. The hook issues on the
    /// stream the runner's graphs replay on, or on the rank's copy stream, and waits for
    /// nothing but at the end: the stream's order places the table writes, unit resets and
    /// state copies ahead of the replay that reads the pooled tables, the planes and the live
    /// blocks. A step's completion is returned after the end, so it is behind every copy of its
    /// batch.
    ///
    /// A hook's error fails the batch.
    pub fn set_page_work(&mut self, hook: PageWorkHook) {
        assert!(
            self.flights.is_empty(),
            "cannot replace page work while batches are in flight"
        );
        self.page_work = Some(hook);
    }

    /// The bytes of device memory the feature buffer of a runner of `model` under `config`
    /// takes ([`StepRunner::set_features`]): zero for a model without a vision tower.
    ///
    /// # Errors
    ///
    /// [`Error::Invalid`] for a config with no bucket.
    pub(crate) fn image_bytes(
        config: &StepConfig,
        model: &crate::package::PackageModel,
    ) -> Result<u64> {
        Features::bytes(model, stated(config, model)?.1.tokens())
    }

    /// Lends the runner a feature buffer, [`StepRunner::image_bytes`] of device memory it
    /// allocates on its stream's device, through which its prefills place image rows: the
    /// encoder output of an image block is the block of class `class` that the rank's tables
    /// hold at the block's position, in `memory`, the rank's media memory. The runner also
    /// issues through `memory` the copies of encoder outputs that start with its batches.
    ///
    /// # Errors
    ///
    /// [`Error::Invalid`] for a model without a vision tower; the driver's refusal of the
    /// allocation.
    pub(crate) fn set_features(&mut self, memory: Arc<BufferMemory>, class: u8) -> Result<()> {
        let features = Features::new(
            &self.model,
            self.layout.tokens(),
            self.stream.as_ref(),
            memory,
            class,
        )?;

        self.features = Some(features);
        Ok(())
    }

    /// The copies that place `batch`'s image rows through `tables` (`features`); none for a
    /// runner lent no feature buffer.
    fn image_copies(&self, batch: &Batch, tables: &BlockTables) -> Result<Vec<DeviceCopy>> {
        match &self.features {
            Some(features) => features.copies(batch, tables),
            None => Ok(Vec::new()),
        }
    }

    /// Issues `copies`, those of [`StepRunner::image_copies`], and marks `batch`'s image
    /// rows, on the runner's stream ahead of the replay.
    fn place_images(&mut self, batch: &Batch, copies: &[DeviceCopy]) -> Result<()> {
        match self.features.as_mut() {
            Some(features) => features.issue(batch, copies, self.stream.as_ref()),
            None => Ok(()),
        }
    }

    /// Makes the runner `member` of an expert union: its buckets become the capacity classes
    /// of the config's buckets and the join bucket (`experts::classes`), its forwards are lent
    /// the member's exchange, and its steps are agreed with the other members.
    ///
    /// It is called before the profile run and the captures, which state the buckets, and for
    /// graphs that hold a device after the members created their transport
    /// (`Member::create_transport`).
    ///
    /// # Errors
    ///
    /// [`Error::Invalid`] for a model that splits no experts, a member whose largest step is
    /// smaller than the runner's largest bucket, or a runner that holds captured graphs;
    /// [`Error::Unsupported`] for a runner that speculates.
    pub(crate) fn join_union(&mut self, member: Member) -> Result<()> {
        if self.speculation.is_some() {
            return Err(Error::Unsupported(
                "speculative decoding of a model whose experts are split across ranks".into(),
            ));
        }
        let (_, tokens) = self.config.buckets.bounds();
        if self.model.experts().is_none() || member.capacity() < tokens {
            return Err(Error::Invalid(format!(
                "an expert union whose members send at most {} rows a step, for a model that \
                 routes {} and buckets of up to {tokens} tokens",
                member.capacity(),
                match self.model.experts() {
                    Some(_) => "experts",
                    None => "no experts",
                }
            )));
        }
        if !self.graphs.buckets().is_empty() {
            return Err(Error::Invalid(
                "a runner joins an expert union before its buckets are captured".into(),
            ));
        }

        self.buckets = experts::classes(&self.config.buckets, member.capacity(), member.beside());
        // A union's members meet in each step's agreement; a capture runs no exchange, and a
        // rehearsal issues none, so no forward meets the members on its own.
        self.graphs.set_exchange(member.transport(), None);
        self.regions = Some(member.regions());
        self.union = Some(member);
        Ok(())
    }

    /// Lends the scratch page set paired forwards compute over: one `Blocks` per attention
    /// group, in the order and with the layers of the runner's cache, over the config's
    /// `scratch_pages` pages, whose `block_tables` is the set's own page table: `[pages, width]`
    /// U32, row `i` naming the pages `i, i + 1, …` of the set's planes and the set's last page
    /// where they run past its end, `width` the set's pages or, when fewer, the width of the
    /// group's pooled table, which bounds the pages any served row reads. A row of a paired
    /// forward whose pages begin at page `i` gathers row `i`.
    ///
    /// The caller keeps the set's memory as it keeps the cache's. Before each paired forward
    /// the pages the batch's rows read are copied, on the runner's stream, into the pages the
    /// set hands each row (page `k` of row `r`'s request into the `k`-th page row `r` takes), so
    /// the forward attends over the context the served batch attended over: the runner asks the
    /// page-work hook for it ([`PageWork::BeforeShadow`]).
    ///
    /// A runner of a model that keeps a recurrent state is lent `state` too, the views of its
    /// fields over the same set (`KvCacheMemory::scratch_state_views`): a paired forward copies
    /// each row's live block into the row's block of the set, after the pages of the rows'
    /// contexts, and advances it there ([`StepRunner::scratch_blocks`]).
    ///
    /// # Errors
    ///
    /// [`Error::Invalid`] for a config that states no scratch pages, a set that is not the
    /// cache's groups and layers over the config's page size and scratch pages, or state views
    /// lent exactly when the runner keeps no recurrent state, or not of the model's fields.
    pub(crate) fn set_scratch(
        &mut self,
        scratch: Vec<Blocks>,
        state: Option<StateViews>,
    ) -> Result<()> {
        let pages = self.config.scratch_pages as usize;
        let same_groups = scratch.len() == self.cache.len()
            && scratch
                .iter()
                .zip(&self.cache)
                .all(|(lent, group)| lent.layers() == group.layers());

        let tabled = scratch.iter().zip(&self.cache).all(|(lent, group)| {
            let table = &lent.tables;
            let width = pages.min(group.tables.dims().get(1).copied().unwrap_or(0));

            table.dims() == [pages, width]
                && table.dtype() == DType::U32
                && lent.block_size == self.config.page_size
        });
        if pages == 0 || !same_groups || !tabled {
            return Err(Error::Invalid(format!(
                "a scratch page set of {} groups for a cache of {}, whose tables are not u32 \
                 rows of the {pages} pages of the set",
                scratch.len(),
                self.cache.len()
            )));
        }

        if state.is_some() != self.state.is_some() {
            return Err(Error::Invalid(
                "a runner that keeps a recurrent state is lent its fields over the scratch set, \
                 and one that keeps none is lent none"
                    .into(),
            ));
        }
        check_state(&self.model, state.as_ref())?;

        self.scratch = scratch;
        self.scratch_state = state;
        Ok(())
    }

    /// The shape of `options` (module documentation, "Shapes") computing with `model`, over the
    /// graphs `graphs` makes for the bytes of its input tensors: its config with the phases its
    /// buckets serve, its buckets (their capacity classes for a member of an expert union), its
    /// input layout, its ban masks, its samplers, a speculating shape's kept outputs and the
    /// feature buffer, each of the serving shape's that the options leave as they are shared. A
    /// shape that verifies drafts where the serving one speculates nothing does so over the
    /// draft cache the runner keeps ([`StepRunner::set_draft_cache`]). On the `device`,
    /// what differs is allocated on the runner's stream; otherwise it is made of meta tensors,
    /// for a measurement.
    ///
    /// `model` is the serving model, or the model a generation of other drafts loads: one that
    /// loaded the drafter for a shape that verifies drafts, or released it for one that
    /// verifies none. Every shape computes over the runner's views of the recurrent state.
    ///
    /// # Errors
    ///
    /// [`Error::Invalid`] for a bucket that is no causal forward, of more tokens than a member
    /// of an expert union sends, for drafts of a model that loaded no drafter or over a cache
    /// that lays no draft cache out; what `graphs` and the allocations refuse.
    fn shape(
        &self,
        options: &GraphOptions,
        model: &Arc<crate::package::PackageModel>,
        device: bool,
        graphs: impl FnOnce(u64) -> Result<Graphs>,
    ) -> Result<Form> {
        let mut config = StepConfig {
            buckets: options.buckets.clone(),
            candidates: options.candidates,
            drafts: options.drafts,
            ..self.config.clone()
        };
        for bucket in config.buckets.iter() {
            bucket.causal_lm()?;
        }
        if config.drafts > 0 && config.draft_pool.is_none() {
            return Err(Error::Invalid(
                "a shape that verifies drafts over a cache that lays no draft cache out".into(),
            ));
        }
        config.functions =
            Self::served_functions(&config.buckets.with_drafts(config.drafts), model);
        let (mut buckets, layout) = stated(&config, model)?;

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
            buckets = experts::classes(&config.buckets, member.capacity(), member.beside());
        }

        let stream = if device { self.stream.as_ref() } else { None };
        let slots = match device {
            true => self.slots.with_rows(layout.rows() as u32)?,
            false => self.slots.shared().with_rows(layout.rows() as u32)?,
        };
        if config.candidates > model.vocabulary() {
            return Err(Error::Invalid(format!(
                "{} reported candidates of a vocabulary of {}",
                config.candidates,
                model.vocabulary()
            )));
        }
        // A shape that verifies drafts keeps its own outputs for its drafter and lends its
        // drafter the draft cache the runner keeps.
        let speculation = if config.drafts == 0 {
            None
        } else {
            let pool = config.draft_pool.ok_or_else(|| {
                Error::Invalid(
                    "a shape that verifies drafts over a cache that lays no draft cache out".into(),
                )
            })?;
            let draft = match &self.speculation {
                Some(serving) => serving.draft.clone(),
                None => self.draft_cache.clone(),
            };
            if !model.has_drafter() {
                return Err(Error::Invalid(
                    "a shape that verifies drafts with a model that loaded no drafter".into(),
                ));
            }
            if let Some(draft) = &draft {
                check_draft_cache(model, draft)?;
            }
            Some(Speculation {
                drafts: config.drafts,
                pool,
                kept: Kept::new(
                    stream,
                    layout.rows(),
                    layout.tokens(),
                    config.candidates,
                    model.stream_width(),
                    model.dtype(),
                )?,
                draft,
            })
        };
        let features = self
            .features
            .as_ref()
            .map(|features| features.with_tokens(model, layout.tokens(), stream))
            .transpose()?;

        let graphs = graphs(layout.bytes())?;
        // Every input tensor of the shape lies inside the block its graphs were made for.
        if graphs.input(0, layout.bytes() as usize, DType::U8).is_err() {
            return Err(Error::Invalid(format!(
                "the shape's graphs hold fewer than the {} bytes of its input tensors",
                layout.bytes()
            )));
        }

        let policy = Policy::new((model.builtins(), model.module().as_ref()), buckets.iter())?;
        Ok(Form {
            model: Arc::clone(model),
            config,
            graphs,
            layout,
            slots,
            buckets,
            policy: Arc::new(Mutex::new(policy)),
            speculation,
            features,
        })
    }

    /// The device bytes `shape` allocates beside its graphs' region: its ban masks when they
    /// are not the serving shape's, a speculating runner's kept outputs, and a feature buffer
    /// larger than the serving one.
    fn shape_bytes(&self, shape: &Form) -> Result<u64> {
        let vocabulary = self.model.vocabulary();
        let rows = shape.layout.rows() as u32;
        let bans = if rows == self.layout.rows() as u32 {
            0
        } else {
            Slots::ban_bytes(vocabulary, rows)
        };
        let kept = Self::kept_bytes(&shape.config, &shape.model)?;
        let features = match &self.features {
            Some(_) if shape.layout.tokens() > self.layout.tokens() => {
                Features::bytes(&shape.model, shape.layout.tokens())?
            }
            _ => 0,
        };

        Ok(bans + kept + features)
    }

    /// A runner of the serving shape that computes with `model` over `graphs`: one side of an
    /// update's paired forward, over the inputs the serving shape prepared for a batch it
    /// computed (`Runner::compared`, `Runner::reference`).
    ///
    /// # Errors
    ///
    /// What allocating the instance's own tensors fails with.
    fn paired(
        &self,
        model: Arc<crate::package::PackageModel>,
        graphs: Graphs,
    ) -> Result<Box<dyn Forward>> {
        let speculation = instance_speculation(self.speculation.as_ref(), &graphs)?;
        let shape = Form {
            model,
            config: self.config.clone(),
            graphs,
            layout: self.layout.clone(),
            slots: self.slots.shared(),
            buckets: self.buckets.clone(),
            policy: Arc::clone(&self.policy),
            speculation,
            features: self.features.clone(),
        };

        // The side computes over the inputs the runner prepared for the pair.
        let instance = self.instance(shape);
        instance.paired.set(self.paired.get());
        instance.verification.set(self.verification.get());
        Ok(Box::new(instance))
    }

    /// A forward instance of the runner computing with `shape` (`Runner::capturer`): the model,
    /// the slot state, the cache and the state buffers, the scratch page set and the union's
    /// regions are the runner's own, and it holds nothing that serves (no stream, page work,
    /// union member, readback or lander).
    fn instance(&self, shape: Form) -> Self {
        let Form {
            model,
            config,
            graphs,
            layout,
            slots,
            buckets,
            policy,
            speculation,
            features,
        } = shape;

        Self {
            model,
            config,
            graphs,
            layout,
            slots,
            cache: self.cache.clone(),
            state: self.state.clone(),
            state_table: self.state_table.clone(),
            page_work: None,
            scratch: self.scratch.clone(),
            scratch_state: self.scratch_state.clone(),
            paired: Cell::new(false),
            verification: Cell::new(false),
            buckets,
            policy,
            eager: Cell::new(false),
            drafting: RefCell::new(None),
            union: None,
            regions: self.regions.clone(),
            speculation,
            draft_cache: self.draft_cache.clone(),
            stream: None,
            features,
            vision: self.vision.clone(),
            inputs: Vec::new(),
            readback: None,
            flights: VecDeque::new(),
            lander: None,
            prepared: None,
            kept: None,
            next_model: None,
            kept_model: None,
        }
    }

    /// Exchanges the serving shape's fields with `shape`'s: the runner serves `shape` from its
    /// next step on, and `shape` holds what served.
    fn exchange(&mut self, shape: &mut Form) {
        std::mem::swap(&mut self.model, &mut shape.model);
        std::mem::swap(&mut self.config, &mut shape.config);
        std::mem::swap(&mut self.graphs, &mut shape.graphs);
        std::mem::swap(&mut self.layout, &mut shape.layout);
        std::mem::swap(&mut self.slots, &mut shape.slots);
        std::mem::swap(&mut self.buckets, &mut shape.buckets);
        std::mem::swap(&mut self.policy, &mut shape.policy);
        std::mem::swap(&mut self.speculation, &mut shape.speculation);
        std::mem::swap(&mut self.features, &mut shape.features);
    }

    /// The head of input tensor `column`, as `shape`.
    fn column(&self, column: Column, shape: impl Into<Shape>) -> Result<Tensor> {
        self.graphs
            .input(self.layout.offset(column), shape, column.dtype())
    }

    /// The outputs a step that reports scores has its `rows` chosen tokens scored into: their
    /// log-probabilities and ranks, and each row's `max_logprobs` most likely candidates when the
    /// runner reports any.
    pub(crate) fn scores(&self, rows: usize) -> Result<Scores> {
        let candidates = self.config.candidates as usize;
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
    /// (`uniserve::sampling::Logprobs`), into the outputs of [`StepRunner::scores`], in the order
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

    /// Commits a step's chosen tokens into the slots' device state: the `slot_commit` operator
    /// (`uniserve::sampling::SlotCommit`) over the step's commit rows `table`,
    /// `[COMMIT_FIELDS, rows]` I32, each row's task columns and the slots' state, the penalty
    /// counts the runner's slots keep among it.
    #[expect(
        clippy::too_many_arguments,
        reason = "the columns and slot state tensors of one commit"
    )]
    pub(crate) fn commit_tokens(
        &self,
        table: &Tensor,
        tokens: &Tensor,
        valid: &Tensor,
        active: &Tensor,
        continuation: &Tensor,
        points: &Tensor,
        future: &Tensor,
        predicates: &Tensor,
        logical: &Tensor,
        sampling: &Tensor,
        verified: &Tensor,
    ) -> Result<()> {
        let rows = table.dims().get(1).copied().unwrap_or(0) as u64;
        ops::call::<ops::commit::SlotCommit>(ops::commit::CommitArgs {
            columns: ops::operand(table)?,
            tokens: ops::operand(tokens)?,
            valid: ops::operand(valid)?,
            active: ops::operand(active)?,
            continuation: ops::operand(continuation)?,
            points: ops::operand(points)?,
            future: ops::operand(future)?,
            predicates: ops::operand(predicates)?,
            logical: ops::operand(logical)?,
            sampling: ops::operand(sampling)?,
            verified: ops::operand(verified)?,
            penalties: ops::operand(self.slots.counts())?,
            count: rows,
        })?;
        Ok(())
    }

    /// Checks `batch` against what the runner serves and returns the smallest captured bucket
    /// that holds it.
    fn choose(&self, batch: &Batch) -> Result<Bucket> {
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
        if columns.page_size != self.config.page_size || columns.max_kv_len > self.config.max_kv_len
        {
            return Err(Error::Invalid(format!(
                "batch {} states pages of {} tokens under a key bound of {}, and the runner's \
                 graphs are captured for pages of {} under a bound of {}",
                batch.id.0,
                columns.page_size,
                columns.max_kv_len,
                self.config.page_size,
                self.config.max_kv_len
            )));
        }

        let verify = match &self.speculation {
            Some(speculation) => {
                // A refill evaluates positions behind its slot's own, and leaves the request's
                // state as it was.
                let refills = columns.drafts.iter().any(|work| work.refill.is_some());
                if refills && self.state.is_some() {
                    return Err(Error::Unsupported(format!(
                        "batch {} refills the draft cache of a model whose layers keep a \
                         recurrent state, which needs a scratch state for each refill row",
                        batch.id.0
                    )));
                }
                speculation::verifies(columns, speculation.drafts)?
            }
            None => {
                let verifies = columns
                    .rows
                    .calls
                    .iter()
                    .any(|call| call.function == "verify");
                if verifies || !columns.drafts.is_empty() {
                    return Err(Error::Unsupported(format!(
                        "batch {} verifies or drafts tokens, and this runner's config states no \
                         drafts",
                        batch.id.0
                    )));
                }
                false
            }
        };

        refuse_drawn_rows(shape, &columns.parameters, &columns.rows.logits_rows)?;

        // Image rows are placed by the prefill of a runner lent a feature buffer, and work the
        // runner states no bucket for is refused by its name, never served as text.
        let prefill = !verify && !shape.is_decode();
        if !columns.vision.is_empty() && (self.features.is_none() || !prefill) {
            return Err(Error::Unsupported(format!(
                "batch {} carries image rows, which this runner places only in a prefill and \
                 only when it is lent a feature buffer",
                batch.id.0
            )));
        }

        // A verification is served from the verification bucket of its selection, whether its
        // batch states a decode's shape or a verification's.
        let shape = if verify {
            let stated = shape.is_decode() || shape.is_verify();
            if !stated {
                return Err(Error::Invalid(format!(
                    "batch {} verifies drafts and states the shape {shape}",
                    batch.id.0
                )));
            }

            BatchShape::verify(
                columns.calls() as u32,
                columns.tokens() as u32,
                shape.mode.greedy,
            )
        } else {
            shape.clone()
        };

        // The deployment's runner decides how the step executes: by a graph it captured, or
        // now at the smallest prepared shape that holds it. A member of an expert union replays
        // the capacity class its members agree, which is the base's.
        self.eager.set(false);
        self.drafting.replace(None);
        if self.union.is_none()
            && let Some(function) = policy::function(&shape.function)
        {
            let tokens = columns.tokens() as u32;
            let id = batch.id.0 as u32;
            let decisions = lock(&self.policy).run(function, tokens, &batch.requests, id)?;

            // A speculating step computes the drafter's forward after its own, which the runner
            // decides as it decides the step's.
            if self.speculation.is_some() {
                self.drafting
                    .replace(Some(decisions.of(policy::DRAFT, id)?));
            }

            return match decisions.of(function, id)? {
                Decision::Replay(graph) => {
                    let replays = |bucket: &Bucket| {
                        bucket.holds(&shape)
                            && policy::shape(bucket).is_some_and(|held| held == graph)
                    };
                    match self.graphs.select(replays) {
                        Some(bucket) => Ok(bucket),
                        // The graph's shape holds the batch and the worker has not captured
                        // it yet: the base's state, not the runner's choice.
                        None if self.buckets.iter().any(replays) => Err(Error::State(
                            "the bucket of the graph the runner replays is not captured",
                        )),
                        None => Err(Error::Invalid(format!(
                            "the deployment's runner replays its graph of `{}` at {} tokens and \
                             {} requests for batch {}, which that graph does not hold",
                            graph.function, graph.tokens, graph.requests, batch.id.0
                        ))),
                    }
                }
                Decision::Execute => {
                    self.eager.set(true);
                    self.buckets
                        .iter()
                        .filter(|bucket| bucket.holds(&shape))
                        .min()
                        .cloned()
                        .ok_or_else(|| {
                            let (rows, tokens) = self.buckets.bounds();
                            Error::Invalid(format!(
                                "no prepared bucket holds {shape}: the runner's buckets top at \
                                 {rows} rows and {tokens} tokens"
                            ))
                        })
                }
            };
        }

        self.graphs
            .select(|bucket| bucket.holds(&shape))
            .ok_or_else(|| {
                let stated = self.config.buckets.with_drafts(self.config.drafts);

                match stated.select(&shape) {
                    Some(bucket) if bucket.is_verify() => {
                        Error::State("a verification bucket that holds the batch is not captured")
                    }
                    Some(bucket) => Error::State(match bucket.is_decode() {
                        true => "a decode bucket that holds the batch is not captured",
                        false => "a prefill bucket that holds the batch is not captured",
                    }),
                    None => {
                        let (rows, tokens) = stated.bounds();
                        Error::Invalid(format!(
                            "no bucket holds {shape}: the runner's buckets top at {rows} rows \
                             and {tokens} tokens, and a batch past that bound is admitted as \
                             smaller ones"
                        ))
                    }
                }
            })
    }

    /// The cache slot each token of `batch` writes through `tables`, and the calls refused for
    /// a token whose entry may not be written (`columns::slot_mapping`). A call writes the
    /// attention group it names: the model's attention groups come first among the cache
    /// groups, in the order the runner is lent them.
    fn slot_mapping(
        &self,
        batch: &Batch,
        tables: &BlockTables,
    ) -> Result<(Vec<u32>, Vec<Refusal>)> {
        columns::slot_mapping(
            &batch.columns.rows,
            tables,
            self.config.page_size,
            self.cache.len() as u32,
        )
        .map_err(|error| Error::Invalid(format!("batch {}: {error}", batch.id.0)))
    }

    /// Prepares the inputs of a step of `batch` in `bucket` over `tables`: its padded columns,
    /// with `mapping` the cache slot each token writes and, for a paired forward, `scratch` the
    /// scratch pages each row takes (`columns::fill`), and the host values the bucket's forward
    /// computes.
    fn fill(
        &mut self,
        batch: &Batch,
        bucket: &Bucket,
        tables: &BlockTables,
        mapping: &[u32],
        scratch: Option<&[Range<u32>]>,
    ) -> Result<()> {
        self.fill_inputs(batch, bucket, tables, mapping, scratch)?;
        self.write_inputs(bucket)
    }

    /// Pads `batch`'s columns to `bucket` in the runner's own bytes of the input block, with
    /// `mapping` the cache slot each of its tokens writes and `scratch` the scratch pages each
    /// row of a paired forward takes, and returns the ban masks of the step's sampling rows
    /// (`sampler::adjustments`), empty for a step that bans nothing. The columns of a bucket
    /// are those of every capacity class of it. A runner that speculates also pads the columns
    /// of the drafter's forward behind the bucket, which lie in the same block, with each row's
    /// draft pages from `tables`.
    /// Pads `batch`'s columns to `bucket` directly into `block` (either the pinned `InputBuffer`
    /// slot on the direct serving path or `self.inputs` for union / eager-drafter / paired paths),
    /// returning the ban masks of the step's sampling rows.
    fn fill_inputs_into(
        &self,
        batch: &Batch,
        bucket: &Bucket,
        tables: &BlockTables,
        mapping: &[u32],
        scratch: Option<&[Range<u32>]>,
        block: &mut [u8],
    ) -> Result<Vec<u32>> {
        let vocabulary = self.model.vocabulary();
        let verify = bucket.is_verify();

        let masks = if verify {
            // Each verification call occupies a uniform `drafts + 1` token slice.
            let rows = speculation::token_rows(&batch.columns, self.layout.drafts());

            speculation::fill_verification(
                &self.layout,
                self.config.slots,
                vocabulary,
                &batch.columns,
                &rows,
                bucket,
                (mapping, scratch),
                block,
            )?
        } else {
            columns::fill(
                &self.layout,
                self.config.slots,
                vocabulary,
                &batch.columns,
                bucket,
                mapping,
                scratch,
                block,
            )?
        };

        // A model that keeps a recurrent state reads each state row's blocks from its request's
        // table of the state group.
        if let Some(class) = self.config.state_class {
            columns::fill_state(
                &self.layout,
                tables,
                (class, self.config.state_frames as usize),
                &batch.columns,
                verify,
                bucket,
                block,
            )?;
        }

        if let Some(speculation) = &self.speculation {
            speculation::fill_drafter_fast(
                &self.layout,
                &speculation.pool,
                vocabulary,
                &batch.columns,
                tables,
                bucket,
                block,
            )?;
        }
        Ok(masks)
    }

    fn fill_inputs(
        &mut self,
        batch: &Batch,
        bucket: &Bucket,
        tables: &BlockTables,
        mapping: &[u32],
        scratch: Option<&[Range<u32>]>,
    ) -> Result<Vec<u32>> {
        self.inputs.resize(self.layout.bytes() as usize, 0);
        let mut inputs = std::mem::take(&mut self.inputs);
        let result = self.fill_inputs_into(batch, bucket, tables, mapping, scratch, &mut inputs);
        self.inputs = inputs;
        result
    }

    /// Fills `batch`'s columns directly into the pinned `InputBuffer` slot prepared for `bucket`,
    /// eliminating the intermediate `self.inputs` memcpy on the hot serving path.
    fn prepare_direct_inputs(
        &self,
        batch: &Batch,
        bucket: &Bucket,
        tables: &BlockTables,
        mapping: &[u32],
    ) -> Result<Vec<u32>> {
        self.paired.set(false);
        self.verification.set(false);

        let active = self.layout.active_bytes(bucket);
        let mut masks = Vec::new();
        self.graphs
            .prepare_inputs_sized(self.writer(bucket), bucket, active, |block| {
                masks = self.fill_inputs_into(batch, bucket, tables, mapping, None, block)?;
                Ok(())
            })?;
        Ok(masks)
    }

    /// Prepares the step of `bucket` over the filled columns: they are written into the input
    /// block, with the host values the bucket's forward computes.
    fn write_inputs(&self, bucket: &Bucket) -> Result<()> {
        // The meta forward that writes the host values computes over the serving cache: a
        // forward's host values follow from the bucket alone.
        self.paired.set(false);
        self.verification.set(false);

        let active = self.layout.active_bytes(bucket);
        self.graphs
            .prepare_inputs_sized(self.writer(bucket), bucket, active, |block| {
                block.copy_from_slice(&self.inputs[..block.len()]);
                Ok(())
            })
    }

    /// The forward that writes the host values of the next step of `bucket` before its graph
    /// replays: the forward of the model of the generation the step computes at
    /// (`Graphs::computes_at`). That is the serving model, unless a generation of other modules
    /// is in flight: a step of a bucket switched ahead to the prepared generation computes with
    /// its model ([`StepRunner::next_model`]), and on trial a step of the kept generation (a
    /// batch stamped before the switch, a bucket still held) with the model it kept
    /// ([`StepRunner::kept_model`]). A bucket whose graph the generation kept computes at
    /// whichever generation serves it: both models' launches of it are equal, fingerprints and
    /// input copies included, so either writes host values its graph reads.
    fn writer(&self, bucket: &Bucket) -> &dyn Forward {
        if self.next_model.is_none() && self.kept_model.is_none() {
            return self;
        }

        let at = self.graphs.computes_at(bucket);
        match (&self.next_model, &self.kept_model) {
            (Some((number, next)), _) if *number == at => &**next,
            (_, Some((number, kept))) if at < *number => &**kept,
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
    ) -> Result<Box<StepRunner>> {
        let speculation = instance_speculation(self.speculation.as_ref(), &graphs)?;
        // A vision runner's encoder buckets are the base's: its policy is the built-in one over
        // none, as the runner's own was made (`StepRunner::for_vision`).
        let policy = match self.vision {
            Some(_) => Policy::new((model.builtins(), None), std::iter::empty())?,
            None => Policy::new(
                (model.builtins(), model.module().as_ref()),
                self.buckets.iter(),
            )?,
        };
        let shape = Form {
            model: Arc::clone(model),
            config: self.config.clone(),
            graphs,
            layout: self.layout.clone(),
            slots: self.slots.shared(),
            buckets: self.buckets.clone(),
            policy: Arc::new(Mutex::new(policy)),
            speculation,
            features: self.features.clone(),
        };

        Ok(Box::new(self.instance(shape)))
    }

    /// Exchanges the model and the runner policy the runner serves with `other`'s: what a switch
    /// of models, and its rollback, does ([`Runner::switch_model`]).
    fn exchange_model(&mut self, other: &mut StepRunner) {
        std::mem::swap(&mut self.model, &mut other.model);
        std::mem::swap(&mut self.policy, &mut other.policy);
    }

    /// One step of a member with no batch of its own: the join of the step `batch` asks it to
    /// take part in, or nothing when the member already took part in that step.
    fn join_step(&mut self, batch: &Batch, started: Instant) -> Result<BatchOutput> {
        let member = self.union.as_mut().ok_or_else(|| {
            Error::Invalid(format!(
                "batch {} asks a runner outside an expert union to join a step",
                batch.id.0
            ))
        })?;
        let Some(capacity) = member.join(batch)? else {
            return Ok(BatchOutput::default());
        };

        let bucket = at_capacity(&self.graphs, &Bucket::expert_join(), capacity)?;
        if let Some(stream) = &self.stream {
            member.write(capacity, stream)?;
        }

        self.paired.set(false);
        self.graphs
            .prepare_inputs(&*self, &bucket, |columns| self.join_inputs(columns))?;

        let launched = Instant::now();
        self.graphs.replay(&bucket)?;
        self.graphs.wait()?;

        Ok(BatchOutput {
            calls: Vec::new(),
            timing: TimingCounters {
                queued_us: 0,
                device_us: launched.elapsed().as_micros() as u64,
                copy_us: 0,
                host_us: launched.duration_since(started).as_micros() as u64,
            },
            forward_stats: None,
        })
    }

    /// The appended context of a forward: its group's page-table rows gathered by
    /// `table_rows`, from the pooled table of the serving cache or, in a paired forward, from
    /// the scratch set's table.
    fn gathered_pages(&self, table_rows: &Tensor) -> Result<Blocks> {
        let groups = if self.paired.get() {
            &self.scratch
        } else {
            &self.cache
        };
        self.pages_of(groups, table_rows)
    }

    /// The appended context of a verification: its group's page-table rows gathered by
    /// `table_rows` from the serving cache, which a paired verification of serving requests
    /// computes over too (`speculation`, paired verifications), or, in a paired verification of
    /// rows that name no request slot, from the scratch set's table
    /// ([`StepRunner::prepare_scratch_verification`]).
    pub(super) fn verified_pages(&self, table_rows: &Tensor) -> Result<Blocks> {
        let groups = match self.scratch_verification() {
            true => &self.scratch,
            false => &self.cache,
        };
        self.pages_of(groups, table_rows)
    }

    /// Whether the prepared inputs are a paired verification of rows that name no request slot,
    /// which computes over the scratch set's pages and state blocks
    /// ([`StepRunner::prepare_scratch_verification`]).
    pub(super) fn scratch_verification(&self) -> bool {
        self.verification.get() && self.paired.get()
    }

    /// The appended context of a forward over `groups`, the serving cache's or the scratch
    /// set's: its group's page-table rows gathered by `table_rows`.
    fn pages_of(&self, groups: &[Blocks], table_rows: &Tensor) -> Result<Blocks> {
        // The model declares one appended context of its attention layers' keys and values
        // (`crate::package::layout`), which the cache lays out as one attention group.
        let [group] = groups else {
            return Err(Error::Invariant(format!(
                "a causal forward over {} attention groups, and the model's keys and values are \
                 one context",
                groups.len()
            )));
        };
        Ok(group.gathered(table_rows)?)
    }
}

/// The ids `index` names in the id history of a forward (`columns`, token ids): `contexts`,
/// `[rows, w]` U32, the `w` ids before each of its rows, then `ids`, `[tokens]` U32, its token
/// ids. The result has `index`'s shape.
///
/// # Errors
///
/// Tensors of other shapes or element types.
pub(crate) fn history_ids(contexts: &Tensor, ids: &Tensor, index: &Tensor) -> Result<Tensor> {
    let history = Tensor::cat(&[&contexts.flatten_all()?, ids], 0)?;

    Ok(history
        .index_select(&index.flatten_all()?, 0)?
        .reshape(index.shape())?)
}

/// The inputs of a step's rows, computed on the device from their progress
/// ([`StepRunner::prepare`]): each a function of the row's slot and position alone.
pub(super) struct Prepared {
    /// `[tokens]` U32: each token's id, a staged one or its slot's future token.
    pub(super) ids: Tensor,
    /// `[tokens]` I32: each token's parent among its row's tokens, −1 for the first.
    #[allow(dead_code)]
    pub(super) parents: Tensor,
    /// `[tokens]` I32: each token's rotary position.
    pub(super) positions: Tensor,
    /// `[tokens]` U32: the cache slot each token's keys and values are written at.
    pub(super) slots: Tensor,
    /// `[2, tokens]` F32: each token's sampling draw, then its acceptance draw.
    pub(super) draws: Tensor,
    /// `[rows]` U32: the keys each row's last token sees.
    pub(super) seq_lens: Tensor,
    /// `[rows]` U32: the token position each row checkpoints its recurrent state at (`0` for none).
    pub(super) checkpoints: Tensor,
    /// `[rows]` U32: the physical block each row writes its state checkpoint into (`NO_SLOT` for none).
    pub(super) checkpoint_blocks: Tensor,
}

impl StepRunner {
    /// The inputs of a step of `rows` rows and `tokens` tokens from the requests' progress on
    /// the device: the base's call of `prepare_inputs` (`uniserve::progress`), which a forward
    /// issues before anything that reads its inputs. Each row's progress row, random stream and
    /// staged ids are the host's columns ([`Column::Progress`], [`Column::Seeds`],
    /// [`Column::StagedIds`], with [`Column::Positions`] and [`Column::SlotMapping`] the staged
    /// rows' positions and cache slots); `tables`
    /// is each row's page table, `[rows, pages]` U32, the one the step's attention reads.
    ///
    /// # Errors
    ///
    /// What the operator's kernel refuses of its operands.
    pub(super) fn prepare(
        &self,
        (rows, tokens): (usize, usize),
        tables: &Tensor,
    ) -> Result<Prepared> {
        let page = self.config.page_size;
        // Paired/scratch forwards keep no checkpoints so serving state blocks are never touched.
        let state = match (&self.state_table, self.paired.get() || self.verification.get()) {
            (Some(table), false) => {
                let table_rows = self.column(Column::TableRows, rows)?;
                Some((table.index_select(&table_rows, 0)?, page))
            }
            _ => None,
        };
        self.prepare_over(
            (rows, tokens),
            (self.slots.verified(), tables, page),
            state.as_ref().map(|(t, p)| (t, *p)),
        )
    }

    /// [`StepRunner::prepare`] over another context of the rows: `lengths` states the position
    /// each slot's first future token takes in it, `[slots + 1]` I32, and `tables` its pages of
    /// `page` positions, as that context's attention reads them. When `state` is `Some((state_tables,
    /// state_page))`, device-side recurrent-state checkpoints are computed from `lengths` and
    /// `state_tables`; when `None`, `checkpoints` is zeroed and `checkpoint_blocks` is filled with
    /// `NO_SLOT`.
    pub(super) fn prepare_over(
        &self,
        (rows, tokens): (usize, usize),
        (lengths, tables, page): (&Tensor, &Tensor, u32),
        state: Option<(&Tensor, u32)>,
    ) -> Result<Prepared> {
        let ids = ops::empty(tokens, DType::U32)?;
        let parents = ops::empty(tokens, DType::I32)?;
        let positions = ops::empty(tokens, DType::I32)?;
        let slots = ops::empty(tokens, DType::U32)?;
        let draws = ops::empty((2, tokens), DType::F32)?;
        let seq_lens = ops::empty(rows, DType::U32)?;
        let checkpoints = ops::empty(rows, DType::U32)?;
        let checkpoint_blocks = ops::empty(rows, DType::U32)?;
        let (state_tables, state_page) = match state {
            Some((state_tables, state_page)) => (state_tables, u64::from(state_page)),
            None => (tables, 0),
        };

        ops::call::<ops::progress::PrepareInputs>(ops::progress::PrepareArgs {
            lengths: ops::operand(lengths)?,
            future: ops::operand(self.slots.future())?,
            future_parents: ops::operand(self.slots.parents())?,
            logical: ops::operand(self.slots.logical())?,
            sampling: ops::operand(self.slots.sampling())?,
            rows: ops::operand(&self.column(Column::Progress, (rows, columns::PROGRESS_FIELDS))?)?,
            staged: ops::operand(&self.column(Column::StagedIds, tokens)?)?,
            staged_positions: ops::operand(&self.column(Column::Positions, tokens)?)?,
            staged_slots: ops::operand(&self.column(Column::SlotMapping, tokens)?)?,
            tables: ops::operand(tables)?,
            seeds: ops::operand(&self.column(Column::Seeds, (rows, 2))?)?,
            state_tables: ops::operand(state_tables)?,
            ids: ops::operand(&ids)?,
            parents: ops::operand(&parents)?,
            positions: ops::operand(&positions)?,
            slots: ops::operand(&slots)?,
            draws: ops::operand(&draws)?,
            seq_lens: ops::operand(&seq_lens)?,
            checkpoints: ops::operand(&checkpoints)?,
            checkpoint_blocks: ops::operand(&checkpoint_blocks)?,
            page: u64::from(page),
            state_page,
        })?;

        Ok(Prepared {
            ids,
            parents,
            positions,
            slots,
            draws,
            seq_lens,
            checkpoints,
            checkpoint_blocks,
        })
    }

    /// Installs `proposals`, one `[rows]` U32 tensor a chained step, as the future
    /// tokens of each row's slot after the token its commit installed (`slots` module
    /// documentation): the progress the slot's next verification reads on the device, without
    /// waiting for the host to read the proposals back.
    ///
    /// Every row of the drafter's bucket writes its slot's future row, whose column 0 it gathers
    /// and writes back as it found it: rows on no slot write the padding row, whose column 0, the
    /// one a row on no slot gathers, stays as the state started it.
    pub(super) fn propose(&self, proposals: &[Tensor], rows: usize) -> Result<()> {
        // A paired forward writes nothing a serving request reads.
        if self.paired.get() {
            return Ok(());
        }
        let future = self.slots.future();
        let width = future.dim(1)?;
        if proposals.len() + 1 != width {
            return Err(Error::Invariant(format!(
                "{} proposals for future rows of {width} tokens",
                proposals.len()
            )));
        }

        let slots = self.column(Column::CallSlots, rows)?;
        let mut columns = vec![future.narrow(1, 0, 1)?.index_select(&slots, 0)?];
        for proposal in proposals {
            columns.push(proposal.reshape((rows, 1))?);
        }
        let row = Tensor::cat(&columns.iter().collect::<Vec<_>>(), 1)?;

        write_rows(future, &slots, &row)
    }
}

/// The tokens a slot's next step holds under `config`: the token it continues from, then one per
/// draft of a runner that speculates (`slots`, the future row), which its drafter proposes.
fn future_width(config: &StepConfig) -> u32 {
    config.drafts + 1
}

/// Writes `values`, one entry along the leading axis for each entry of `slots`, `[rows]` U32,
/// into the rows of `table`, a per-slot buffer, that `slots` names; an entry of `slots` that
/// names no row (`nn::NO_SLOT`, a row on no request slot) writes nothing.
///
/// # Errors
///
/// Tensors of other shapes or element types.
pub(crate) fn write_rows(table: &Tensor, slots: &Tensor, values: &Tensor) -> Result<()> {
    let mut broadcast = vec![1; values.rank()];
    broadcast[0] = slots.elem_count();
    let index = slots.reshape(broadcast)?.broadcast_as(values.shape())?;

    Ok(table.scatter_set(&index, values, 0)?)
}
