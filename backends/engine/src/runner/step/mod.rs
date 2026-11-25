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
//! pooled page tables [slots + 1, width] ─ index_select(table rows) → Blocks::block_tables
//! slots' progress, staged rows          → prepare_inputs  → ids, parents, positions, cache
//!                                                            slots, draws, following tokens
//! contexts           [slots + 1, w]     ─ index_select(slot rows) → TokenBatch::token_history
//! ids, batch, cache, state, record      → Model::forward  → tokens [logits], commit flags,
//!                                                            proposal, hidden [tokens, hidden]
//! hidden, targets (a scoring bucket)    → compute_logits, logprobs, in chunks
//! tokens, flags, proposal               → commit          → the slots' progress, committed [rows]
//! a stride above one: the commit's moves → compact_entries, copy_rows_batch → cache, states
//! contexts, ids                         ─ index_select(next contexts) → scatter(slots) → contexts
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
//! outputs and their order are stated in [`output`].
//!
//! A model whose layers read token ids (`TextModel::token_history`) is lent the ids the
//! forward embeds and the `w` ids before each row its history declares, which its slot keeps
//! and the forward advances to the row's last `w` (`columns`, token ids).
//!
//! A model that declares an overwritten context is lent its fields as views of the cache's pool
//! (`KvCacheMemory::state_views`) and each state row's blocks as input columns: the live block
//! its request's table holds at `crate::batch::cache::LIVE`, read and written in place, the
//! block of the checkpoint the row keeps, and in a bucket of a stride above one the block of the
//! state after each token, the state after the last that stands copied into the live block by
//! the commit (`columns`, state blocks).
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
//! ([`StepRunner::set_scratch`]), the forward commits nothing and no slot is started, so
//! nothing a serving request reads is written. A model that keeps a recurrent state advances
//! each row's state in a block of the same set, after the pages of the rows' contexts: the
//! forward first copies the row's live block into it, and keeps no checkpoint and no state after
//! each token (`columns::scratch_state`). A step that continues its rows from the device is
//! paired before the step it shadows (`crate::executor`) and reads the progress and the state
//! that step reads, whatever its stride; a prompt is paired after it, so a row that continues a
//! prompt reads the state the served chunk left, and a prompt's first chunk reads none.
//!
//! The scratch page set is one set the rows of a batch share: `ceil(T / page) + R` pages for
//! the `T` tokens and `R` rows of the runner's largest bucket, and for a model that keeps a
//! recurrent state a state block for each of the `R` rows after them
//! ([`StepRunner::scratch_pages`]). It hands its pages to the rows in order, each row the pages
//! of the context it reads, its history copied in before the forward
//! ([`PageWork::BeforeShadow`]); state row `r` advances its state in the set's block `r`, which
//! lies at the same place in every paired forward ([`StepRunner::scratch_blocks`]). A batch
//! whose rows' contexts need no more than `T` tokens always fits, since a row wastes less than
//! one page, and a row of a model whose step writes a context past its last position takes those
//! positions too (`columns::scratch_spans`). A batch whose rows need more pages than the set
//! holds is paired on its leading calls whose rows' contexts the set holds together
//! ([`Scratch::calls`], `Batch::prefix`): the paired forward computes them over the bucket that
//! serves the whole batch, the rows past them being that bucket's padding, so every changed call
//! is computed by both sides at the shapes the served step launches it at, over the rows of those
//! calls. A batch whose first call's rows alone outgrow the set has no paired forward: it is
//! reported uncompared (`Graphs::unpaired`), and the batch itself was served as it was.
//!
//! A batch whose rows name no request slot owns no live block, page or slot: each of its rows
//! reads and writes only its pages and its state block of the set, where the paired forward
//! before it left its history.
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
//! What a kernel generation's options fix of the runner is its shape: the buckets and the
//! candidates a scored row reports (`GraphOptions`), with what follows from them (the config,
//! the input layout, the samplers, the ban masks, the feature buffer) and the graphs captured
//! for them. A
//! generation of other options prepares the shape beside the serving one ([`Runner::reshape`]):
//! its graphs are made over the runner's region or one of their own ([`Graphs::over`]) and
//! every bucket of the shape is captured for them by the worker's capture thread
//! ([`Runner::reshaped_capturer`]), while the serving shape serves. The switch exchanges the two
//! whole at a batch boundary ([`Runner::switch_shape`]), the serving one kept until the commit
//! ([`Runner::commit_shape`]) and served again after a rollback ([`Runner::rollback_shape`]).
//! The request slots' state, the cache and the recurrent state's views of it, the scratch page
//! set, the page work and the expert union are the runner's whatever shape serves; a step lands
//! with the candidates of the shape that launched it. A slot's future holds as many tokens as the
//! widest stride of the shape it was made for; a shape of a wider stride is not prepared beside
//! it.

mod columns;
mod execute;

use self::execute::{at_capacity, check_cache, check_state, refuse_drawn_rows, stated};
pub(crate) mod content;
pub(crate) mod experts;
mod output;
mod parts;
mod readback;
mod slots;
pub(crate) mod wiring;

use std::cell::Cell;
use std::collections::VecDeque;
use std::ops::Range;
use std::sync::{Arc, Mutex};
use std::thread::JoinHandle;
use std::time::Instant;

use crate::batch::{Batch, BatchOutput, Shape as BatchShape, TimingCounters};
use nn::TokenBatch;
use platform::Stream;
use service::span::{self, Stage};
use tensor::{DType, Shape, Tensor};
use evoserve::sampling::parameters::{PARAMETER_COLUMNS, TEMPERATURE};

use self::columns::{Column, Layout, Refusal};
use self::content::ContentState;
use self::experts::{Agreed, Member, Regions};
use self::parts::Step;
use self::readback::{Pending, Readback};
use self::slots::Slots;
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
use crate::runner::{CopyWait, Forward, GraphOptions, Measure, Runner};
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

/// What the rows of a paired forward may take of a runner's scratch page set
/// ([`StepRunner::scratch_pages`]): the pages it keeps for the rows' contexts,
/// `ceil(T / page_size) + R` for the `T` tokens and `R` rows of the runner's largest bucket,
/// with the tokens of a page and the positions past a step's last one a step writes of any
/// context (`columns::scratch_spans`).
///
/// A paired forward computes the batch's leading calls whose rows' contexts these pages hold
/// together ([`Scratch::calls`]), over the bucket that serves the whole batch. Every rank of a
/// worker group states the same, its runners sharing the deployment's buckets, page size and
/// model: the shadow pass of a generation update reads it to shadow only the batches a paired
/// forward computes some calls of (`crate::executor::Shadow`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Scratch {
    /// The pages of the set kept for the rows' contexts; the state blocks lie after them.
    pub pages: u32,
    /// Tokens of one cache page.
    pub page_size: u32,
    /// The positions past its last one a step writes of any context the model declares.
    pub ahead: u32,
}

impl Scratch {
    /// The leading calls of `batch` a paired forward computes: the most calls, in row order,
    /// whose rows' contexts the set's context pages hold together, each row taking the pages
    /// `columns::scratch_spans` hands it. Zero when the first call's rows alone outgrow those
    /// pages, or when the calls do not own the batch's rows in row order from the first on.
    ///
    /// # Errors
    ///
    /// As `columns::scratch_spans`, for columns that describe different rows or token counts.
    pub fn calls(&self, batch: &Batch) -> Result<usize> {
        let spans = columns::scratch_spans(&batch.columns.rows, self.page_size, self.ahead)?;
        let fitting = spans
            .iter()
            .take_while(|span| span.end <= self.pages)
            .count();

        // A call is kept with every row it owns: the rows past the last call kept are the
        // bucket's padding in the paired forward.
        let mut next = 0_usize;
        let mut calls = 0;
        for call in &batch.columns.rows.calls {
            let (start, end) = (call.rows.start as usize, call.rows.end as usize);
            if start != next || end > fitting {
                break;
            }
            next = end;
            calls += 1;
        }
        Ok(calls)
    }
}

/// Which part of a batch's page work the rank's cache issues, with what that part reads.
pub enum PageWork<'a> {
    /// The rank's device block table changed at these positions since it was last written
    /// ([`BlockTables::changes`]): the units the buffer pool allocated are reset and the
    /// pooled page tables' rows that changed are written, before the next forward reads them.
    Tables(&'a [Change]),
    /// Queries whether applying these V1 transitions requires upgrading at least one `ReadOnly`
    /// mapped segment back to `ReadWrite`, without mutating protections.
    NeedsWritableProtection(&'a [(storage::runtime::Run, bool)], &'a Cell<bool>),
    /// Per-run writability transitions `(run, writable)` for V1 read-only VMM enforcement on
    /// published shared blocks, with `apply_readonly` controlling whether `ReadOnly` downgrades
    /// run now or are deferred to [`PageWork::FlushReadOnly`].
    Protect(&'a [(storage::runtime::Run, bool)], bool),
    /// Flushes deferred `ReadWrite -> ReadOnly` VMM downgrades at a settled/idle boundary.
    FlushReadOnly,
    /// The copies of blocks that start with the next batch ([`BlockTables::start_copy`]): each
    /// from its first run to its second, returning this batch's [`CopyWait`] handles.
    Copies(&'a [BlockCopy], &'a mut Vec<Arc<CopyWait>>),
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
    /// How the forwards of each function of a model of blocks are partitioned: the axes of the
    /// function's block and the rank's groups along them, which every forward of the function
    /// binds first (`process::ranks::blocks::partitionings`); empty for a whole model, whose
    /// runner binds its worker group's one axis once.
    partitionings: std::collections::BTreeMap<String, crate::process::ranks::Partitioning>,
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
    /// The writable bits of the first attention group's pooled page table, `[slots + 1, width]`
    /// U32 (`KvCacheMemory::writable_table`), gathered beside the table rows a serving step's
    /// `prepare_inputs` computes its device-placed cache slots from. `None` for a runner over no
    /// cache, which serves no step.
    writable: Option<Tensor>,
    /// What issues a batch's page work; `None` for a runner that serves no batch with any.
    page_work: Option<PageWorkHook>,
    /// The scratch page set of paired forwards, group for group as `cache`; empty for a
    /// runner that was lent none.
    scratch: Vec<Blocks>,
    /// The views of the recurrent state's fields over the scratch page set, for a model that
    /// keeps one: what a paired forward of a decode or a prompt advances its rows' states in.
    scratch_state: Option<StateViews>,
    /// Whether the prepared inputs are a paired forward's: the forward then computes over
    /// `scratch` and `scratch_state` and commits nothing. Set by
    /// [`StepRunner::prepare_shadow_inputs`] and cleared by every other fill of the input block,
    /// so no capture and no replay computes over the scratch set.
    paired: Cell<bool>,
    /// Whether this is the instance of a detached paired forward ([`Runner::detached`]): its
    /// rows' recurrent state was copied into the scratch set when the snapshot was taken, so
    /// its forward copies none before it computes.
    detached: bool,
    /// What the runner's detached paired forwards compute with ([`Runner::detach`]); `None`
    /// before the worker's start detached it, and for an instance.
    detachment: Option<Detachment>,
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
    /// This rank's member of the expert union, for a model whose experts are split across
    /// ranks.
    union: Option<Member>,
    /// What the member of the union lends the runner's forwards: the transport's regions, with
    /// which every forward instance of the runner shapes its exchange.
    regions: Option<Regions>,
    /// The stream the graphs replay on; `None` for graphs that hold no device.
    stream: Option<Stream>,
    /// Generic content-keyed context state for encoding and prefill staging.
    content: Option<ContentState>,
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
    /// Per-batch asynchronous copy wait handles from the immediately preceding [`Runner::copy`]
    /// call, awaiting handoff via [`Runner::take_copy_waits`] to an overlapping batch's lander.
    pending_copy_waits: Option<Vec<Arc<CopyWait>>>,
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

/// What a runner holds for the detached paired forwards of its shadow batches (module
/// documentation, "Paired forwards"), made once at its worker's start ([`Runner::detach`]) and
/// part of the rank's standing update room (`docs/configuration.md`): everything such a forward
/// reads or writes that a serving forward also does, in memory of its own.
struct Detachment {
    /// The slot state a detached paired forward reads, a row per row of the largest bucket
    /// ([`Slots::snapshot`]), which each snapshot fills ([`Slots::copy_rows`]).
    slots: Slots,
    /// The attention workspace of the detached forwards (`Blocks::workspace`): its head holds a
    /// decode's arrival counters, which a forward clears before its first layer and which two
    /// forwards on two streams must not share. `None` for graphs that hold no device.
    workspace: Option<(Arc<crate::memory::allocation::Storage>, Tensor)>,
    /// The content staging of the detached forwards, whose marks stay clear
    /// ([`ContentState::apart`]); `None` for a runner of no content context.
    content: Option<ContentState>,
    /// For a model that keeps a recurrent state on a device: the frames of each state row's
    /// live block and of its block of the scratch set, `[2, rows, frames]` U32, which the copy
    /// of the rows' state reads ([`StepRunner::copy_state_frames`]), and the page-locked memory
    /// they are copied from on the runner's stream.
    frames: Option<(
        Arc<crate::memory::allocation::Storage>,
        platform::PinnedBuffer,
    )>,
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
    content: Option<ContentState>,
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
    /// Asynchronous copy waits issued with this batch alone, awaited here on the lander thread
    /// rather than on the device worker thread.
    copy_waits: Vec<Arc<CopyWait>>,
    readback: Arc<Mutex<Readback>>,
    landed: Arc<Landed>,
    resume: Waker,
}

impl Landing {
    /// Waits until the device completed the step, its outputs reached the host, and this batch's
    /// own copies completed; assembles the batch's output, leaves it for the settling turn, and
    /// wakes the worker. The wait holds nothing the worker takes: it issues the next steps' reads
    /// meanwhile, and the read takes the readback once the outputs are there.
    fn land(self) {
        // A failed wait is the read's to report: it waits on the same event, and the device's
        // failure fails the batch there.
        let _ = self.event.synchronize();
        let mut copy_error: Option<Error> = None;
        for wait in &self.copy_waits {
            if let Err(error) = wait.wait()
                && copy_error.is_none()
            {
                copy_error = Some(error);
            }
        }
        let landed_output = land(&mut lock(&self.readback), &self.batch, self.flight);
        let output = match (landed_output, copy_error) {
            (Err(error), _) => Err(error),
            (Ok(_), Some(error)) => Err(error),
            (Ok(output), None) => Ok(output),
        };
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
        candidates,
        vocabulary,
        started,
        launched,
    } = flight;

    let (landed, (mut calls, denied)) = readback.read_with(pending, |read| {
        let read = output::read(&bucket, candidates, read)?;
        let calls = output::calls_output(&batch.columns, &bucket, vocabulary, candidates, &read)?;
        Ok((calls, read.refused.to_vec()))
    })?;
    span::end(Stage::CopyOut, batch.id.0);
    let _postprocess = span::enter(Stage::Postprocess, batch.id.0);

    output::refuse(&mut calls, &refused);
    output::deny(&mut calls, &batch.columns, &denied);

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
    /// Partitions the forwards of each function of a model of blocks along its block's axes
    /// (`process::ranks::blocks::partitionings`), which each forward of the function binds
    /// before it computes.
    pub(crate) fn set_partitionings(
        &mut self,
        partitionings: std::collections::BTreeMap<String, crate::process::ranks::Partitioning>,
    ) {
        self.partitionings = partitionings;
    }

    /// Binds the partitioning of `function`'s forwards, when the model's blocks state one: the
    /// graphs' contexts take the block's groups along its axes and the model host the axes'
    /// order, so the model's collectives along an axis resolve to that axis's group.
    pub(super) fn partition(&self, function: &str) -> Result<()> {
        let Some(partitioning) = self.partitionings.get(function) else {
            return Ok(());
        };
        self.graphs
            .set_axes(partitioning.members.clone())
            .map_err(|error| Error::Invariant(format!("binding {function}'s axes: {error}")))?;
        self.model.partition(Some(partitioning.axes.clone()));
        Ok(())
    }
}

impl StepRunner {
    /// The inputs of a join (`forward`): the idle columns of a decode of one row, whose row
    /// holds no token, so its routed layers dispatch no route.
    fn join_inputs(&self, columns: &mut [u8]) -> Result<()> {
        let joined = Bucket::step("", crate::batch::StepMode::DECODE_GREEDY, 1, 1);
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

    /// Writes the state columns of an idle step of `bucket` for a runner lent a recurrent state
    /// ([`columns::idle_state`]).
    fn idle_state(&self, bucket: &Bucket, columns: &mut [u8]) -> Result<()> {
        match self.config.state_class {
            Some(_) => columns::idle_state(&self.layout, bucket, columns),
            None => Ok(()),
        }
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

    /// The function names a runner of `model` over `buckets` serves (`Buckets::functions`).
    pub(crate) fn served_functions(
        buckets: &Buckets,
        _model: &crate::package::PackageModel,
    ) -> Vec<String> {
        buckets.functions()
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

    /// The most positions past a step's last one a step writes of any context the model declares
    /// (`evoserve::context::Context::ahead`), which a paired forward's rows take scratch pages for
    /// (`columns::scratch_spans`).
    fn ahead(&self) -> u32 {
        self.model
            .contexts()
            .iter()
            .map(|context| context.ahead)
            .max()
            .unwrap_or(0)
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

    /// The bytes a cache write of a paired forward of a runner under `config`, over a cache of
    /// `layout`, writes in place beyond what the same call of a profiled forward writes, which
    /// the shadow region holds beside the largest profiled call (`Graphs::shadow_peak`): one
    /// layer of the scratch page set (`memory::pool::scratch::in_place`), the pages a paired
    /// forward's cache writes write instead of the cache's. Zero for a runner that computes no
    /// paired forward. What every other paired call writes in place, the request slots' state
    /// included, is the profiled call's own.
    pub(crate) fn cache_writes(config: &StepConfig, layout: &CacheLayout) -> u64 {
        scratch::in_place(layout, config.scratch_pages)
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
            layout.logits() as u32,
            layout.width() as u32,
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
    /// layers over `config`'s page size and slots, or views that are not the model's fields or a
    /// config whose state class and frames are not stated exactly with them;
    /// [`Error::Unsupported`] for a bucket of a stride above one of a model that reads token ids
    /// (`columns`, token ids); the refusals of the slot state's allocation and of the sampler.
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
        strided_history(&model, &layout)?;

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
            layout.logits() as u32,
            layout.width() as u32,
            model.token_history(),
        )?;
        if config.candidates > vocabulary {
            return Err(Error::Invalid(format!(
                "{} reported candidates of a vocabulary of {vocabulary}",
                config.candidates
            )));
        }

        let readback = stream
            .as_ref()
            .map(|stream| Arc::new(Mutex::new(Readback::new(stream.device()))));
        let policy = Policy::new((model.builtins(), model.module().as_ref()), buckets.iter())?;
        let runner = Self {
            buckets,
            policy: Arc::new(Mutex::new(policy)),
            eager: Cell::new(false),
            partitionings: std::collections::BTreeMap::new(),
            model,
            config,
            graphs,
            layout,
            slots,
            cache,
            state,
            state_table: None,
            writable: None,
            page_work: None,
            scratch: Vec::new(),
            scratch_state: None,
            paired: Cell::new(false),
            detached: false,
            detachment: None,
            union: None,
            regions: None,
            stream,
            content: None,
            inputs: Vec::new(),
            readback,
            flights: VecDeque::new(),
            lander: None,
            pending_copy_waits: None,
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

    /// The bytes of device memory the content staging buffer of a runner of `model` under `config`
    /// takes ([`StepRunner::set_content`]): zero for a model without a content-keyed context.
    ///
    /// # Errors
    ///
    /// [`Error::Invalid`] for a config with no bucket.
    pub(crate) fn content_bytes(
        config: &StepConfig,
        model: &crate::package::PackageModel,
    ) -> Result<u64> {
        ContentState::staging_bytes(model, stated(config, model)?.1.tokens())
    }

    /// The bytes of device memory a runner of `config` computing with `model` holds for its
    /// detached paired forwards ([`Runner::detach`]): the snapshot of slot state, a row per logits
    /// row of its largest bucket ([`Slots::snapshot`]); an attention workspace of `workspace`
    /// bytes, the cache's; the content staging of a runner that stages content (`content`); and
    /// the frames of the copy of the rows' recurrent state. Zero for a config that states no
    /// scratch pages, whose runner computes no paired forward. Part of the rank's standing update
    /// room, which its division counts (`docs/configuration.md`).
    ///
    /// # Errors
    ///
    /// [`Error::Invalid`] for a config with no bucket.
    pub(crate) fn detachment_bytes(
        config: &StepConfig,
        model: &crate::package::PackageModel,
        (workspace, content): (u64, bool),
    ) -> Result<u64> {
        if config.scratch_pages == 0 {
            return Ok(0);
        }
        let (_, layout) = stated(config, model)?;
        let rows = layout.logits() as u32;
        let snapshot = Slots::bytes(
            rows,
            model.vocabulary(),
            rows,
            layout.width() as u32,
            model.token_history(),
        );
        let content = match content {
            true => ContentState::staging_bytes(model, layout.tokens())?,
            false => 0,
        };
        let frames = match config.state_class {
            Some(_) => {
                2 * layout.rows() as u64
                    * u64::from(config.state_frames)
                    * std::mem::size_of::<u32>() as u64
            }
            None => 0,
        };
        Ok(snapshot + workspace + content + frames)
    }

    /// Lends the runner a content buffer state, [`StepRunner::content_bytes`] of device memory it
    /// allocates on its stream's device, through which it serves content encoding and prefills
    /// with content rows in `memory` at class `class`.
    ///
    /// # Errors
    ///
    /// [`Error::Invalid`] for a model without a content-keyed context; the driver's refusal of the
    /// allocation.
    pub(crate) fn set_content(&mut self, memory: Arc<BufferMemory>, class: u8) -> Result<()> {
        let content = ContentState::new(
            &self.model,
            self.layout.tokens(),
            self.stream.as_ref(),
            memory,
            class,
        )?;

        let function = content.function().to_owned();
        if !self.config.functions.iter().any(|f| f == &function) {
            self.config.functions.push(function);
        }
        self.content = Some(content);
        Ok(())
    }

    /// The copies that place `batch`'s content rows through `tables` (`content`); none for a
    /// runner lent no content buffer.
    fn content_copies(&self, batch: &Batch, tables: &BlockTables) -> Result<Vec<DeviceCopy>> {
        match &self.content {
            Some(content) => content.copies(batch, tables),
            None => Ok(Vec::new()),
        }
    }

    /// Issues `copies`, those of [`StepRunner::content_copies`], and marks `batch`'s content
    /// rows, on the runner's stream ahead of the replay.
    fn place_content(&mut self, batch: &Batch, copies: &[DeviceCopy]) -> Result<()> {
        match self.content.as_mut() {
            Some(content) => content.issue(batch, copies, self.stream.as_ref()),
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
    /// [`Error::Unsupported`] for a runner of a bucket of a stride above one, whose rows the
    /// members' agreement does not step together.
    pub(crate) fn join_union(&mut self, member: Member) -> Result<()> {
        if self.layout.width() > 1 {
            return Err(Error::Unsupported(
                "a step of several tokens a row continued from the device, of a model whose \
                 experts are split across ranks"
                    .into(),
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

        self.buckets = experts::union_buckets(&Policy::plan_expert_buckets(
            (self.model.builtins(), self.model.module().as_ref()),
            &self.config.buckets,
            member.capacity(),
            member.beside(),
        )?)?;
        self.policy = Arc::new(Mutex::new(Policy::new(
            (self.model.builtins(), self.model.module().as_ref()),
            self.buckets.iter(),
        )?));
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
    /// input layout, its ban masks, its samplers and the feature buffer, each of the serving
    /// shape's that the options leave as they are shared. On the `device`, what differs is
    /// allocated on the runner's stream; otherwise it is made of meta tensors, for a measurement.
    ///
    /// `model` is the serving model, or the model a generation of other options loads. Every
    /// shape computes over the runner's views of the recurrent state and its slots' progress.
    ///
    /// # Errors
    ///
    /// [`Error::Invalid`] for a bucket that is no causal forward or of more tokens than a member
    /// of an expert union sends; [`Error::Unsupported`] for buckets of a wider stride than the
    /// slots' future holds, or of a stride above one of a model that reads token ids; what
    /// `graphs` and the allocations refuse.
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
            ..self.config.clone()
        };
        for bucket in config.buckets.iter() {
            bucket.causal_lm()?;
        }
        config.functions = Self::served_functions(&config.buckets, model);
        if let Some(content) = &self.content {
            let function = content.function();
            if !config.functions.iter().any(|f| f == function) {
                config.functions.push(function.to_owned());
            }
        }
        let (mut buckets, layout) = stated(&config, model)?;
        strided_history(model, &layout)?;
        if layout.width() > self.layout.width() {
            return Err(Error::Unsupported(format!(
                "a shape of {} tokens a row continued from the device beside slots whose future \
                 holds {}",
                layout.width(),
                self.layout.width()
            )));
        }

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
            buckets = experts::union_buckets(&Policy::plan_expert_buckets(
                (model.builtins(), model.module().as_ref()),
                &config.buckets,
                member.capacity(),
                member.beside(),
            )?)?;
        }

        let stream = if device { self.stream.as_ref() } else { None };
        let slots = match device {
            true => self.slots.with_rows(layout.logits() as u32)?,
            false => self.slots.shared().with_rows(layout.logits() as u32)?,
        };
        if config.candidates > model.vocabulary() {
            return Err(Error::Invalid(format!(
                "{} reported candidates of a vocabulary of {}",
                config.candidates,
                model.vocabulary()
            )));
        }
        let content = self
            .content
            .as_ref()
            .map(|content| content.with_tokens(model, layout.tokens(), stream))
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
            content,
        })
    }

    /// The device bytes `shape` allocates beside its graphs' region: its ban masks when they
    /// are not the serving shape's, and a content staging buffer larger than the serving one.
    fn shape_bytes(&self, shape: &Form) -> Result<u64> {
        let vocabulary = self.model.vocabulary();
        let rows = shape.layout.logits() as u32;
        let bans = if rows == self.layout.logits() as u32 {
            0
        } else {
            Slots::ban_bytes(vocabulary, rows)
        };
        let content = match &self.content {
            Some(_) if shape.layout.tokens() > self.layout.tokens() => {
                ContentState::staging_bytes(&shape.model, shape.layout.tokens())?
            }
            _ => 0,
        };

        Ok(bans + content)
    }

    /// Graphs beside the runner's for an instance of a paired forward: the last of `free`, the
    /// worker's free list of them made at its start, or new ones when it holds none. A probe's
    /// whole-step paired forward launches on the runner's own context and stream
    /// (`Graphs::agreement`), so graphs beside them serve any number of paired forwards in turn,
    /// and the worker returns them to its free list once the forward ended
    /// (`Forward::into_graphs`): no stream or event is made or destroyed on the serving thread for
    /// a pair.
    fn free_graphs(&self, free: &mut Vec<Graphs>) -> Result<Graphs> {
        match free.pop() {
            Some(graphs) => Ok(graphs),
            None => self.graphs.beside(),
        }
    }

    /// A runner of the serving shape that computes with `model` over `graphs`: one side of an
    /// update's paired forward, over the inputs the serving shape prepared for a batch it
    /// computed (`Runner::compared`, `Runner::reference`).
    fn paired(
        &self,
        model: Arc<crate::package::PackageModel>,
        graphs: Graphs,
    ) -> Result<Box<dyn Forward>> {
        let shape = Form {
            model,
            config: self.config.clone(),
            graphs,
            layout: self.layout.clone(),
            slots: self.slots.shared(),
            buckets: self.buckets.clone(),
            policy: Arc::clone(&self.policy),
            content: self.content.clone(),
        };

        // The side computes over the inputs the runner prepared for the pair.
        let instance = self.instance(shape);
        instance.paired.set(self.paired.get());
        Ok(Box::new(instance))
    }

    /// A forward instance of the runner computing with `shape` (`Runner::capturer`).
    fn instance(&self, shape: Form) -> Self {
        let Form {
            model,
            config,
            graphs,
            layout,
            slots,
            buckets,
            policy,
            content,
        } = shape;

        Self {
            // A capturer partitions each function's forwards as its runner does.
            partitionings: self.partitionings.clone(),
            model,
            config,
            graphs,
            layout,
            slots,
            cache: self.cache.clone(),
            state: self.state.clone(),
            state_table: self.state_table.clone(),
            writable: self.writable.clone(),
            page_work: None,
            scratch: self.scratch.clone(),
            scratch_state: self.scratch_state.clone(),
            paired: Cell::new(false),
            detached: false,
            detachment: None,
            buckets,
            policy,
            eager: Cell::new(false),
            union: None,
            regions: self.regions.clone(),
            stream: None,
            content,
            inputs: Vec::new(),
            readback: None,
            flights: VecDeque::new(),
            lander: None,
            pending_copy_waits: None,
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
        std::mem::swap(&mut self.content, &mut shape.content);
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
    /// (`evoserve::sampling::Logprobs`), into the outputs of [`StepRunner::scores`], in the order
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

        refuse_drawn_rows(shape, &columns.parameters, &columns.rows.logits_rows)?;

        // Image rows are placed by the prefill of a runner lent a feature buffer, and work the
        // runner states no bucket for is refused by its name, never served as text.
        let prefill = !shape.is_decode();
        if !columns.vision.is_empty() && (self.content.is_none() || !prefill) {
            return Err(Error::Unsupported(format!(
                "batch {} carries content rows, which this runner places only in a prefill and \
                 only when it is lent a content buffer",
                batch.id.0
            )));
        }

        // A progress step lays its rows out at a stride: it is held by a bucket of as many rows
        // whose stride holds its longest row (`Bucket::holds`).
        let shape = match shape.mode.progress {
            true => {
                let longest = columns
                    .rows
                    .query_offsets
                    .windows(2)
                    .map(|span| u32::try_from(span[1] - span[0]).unwrap_or(0))
                    .max()
                    .unwrap_or(1)
                    .max(1);
                let rows = columns.calls() as u32;
                BatchShape::step(shape.function.clone(), shape.mode, rows, rows * longest)
            }
            false => shape.clone(),
        };

        // The deployment's runner decides how the step executes: by a graph it captured, or
        // now at the smallest prepared shape that holds it. A member of an expert union replays
        // the capacity class its members agree, which is the base's.
        self.eager.set(false);
        if self.union.is_none() && policy::batch_shape(&shape).is_some() {
            let function = shape.function.as_ref();
            let tokens = columns.tokens() as u32;
            let id = batch.id.0 as u32;
            let decisions = lock(&self.policy).run(function, tokens, &batch.requests, id)?;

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
                let stated = &self.config.buckets;

                match stated.select(&shape) {
                    Some(bucket) => Error::State(match bucket.is_decode() {
                        true => "a progress bucket that holds the batch is not captured",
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
    /// are those of every capacity class of it. `block` is either the pinned `InputBuffer` slot
    /// on the direct serving path or `self.inputs` for the union and paired paths.
    fn fill_inputs_into(
        &self,
        batch: &Batch,
        bucket: &Bucket,
        tables: &BlockTables,
        mapping: &[u32],
        scratch: Option<&[Range<u32>]>,
        block: &mut [u8],
    ) -> Result<Vec<u32>> {
        let masks = columns::fill(
            &self.layout,
            self.config.slots,
            self.model.vocabulary(),
            &batch.columns,
            bucket,
            mapping,
            scratch,
            block,
        )?;

        // A model that keeps a recurrent state reads each state row's blocks from its request's
        // table of the state group.
        if let Some(class) = self.config.state_class {
            columns::fill_state(&self.layout, tables, class, &batch.columns, bucket, block)?;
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
        let policy = Policy::new(
            (model.builtins(), model.module().as_ref()),
            self.buckets.iter(),
        )?;
        let shape = Form {
            model: Arc::clone(model),
            config: self.config.clone(),
            graphs,
            layout: self.layout.clone(),
            slots: self.slots.shared(),
            buckets: self.buckets.clone(),
            policy: Arc::new(Mutex::new(policy)),
            content: self.content.clone(),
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
        let Some(agreed) = member.join(batch)? else {
            return Ok(BatchOutput::default());
        };

        let join_bucket = self
            .buckets
            .iter()
            .find(|bucket| bucket.is_expert_join())
            .cloned()
            .ok_or_else(|| {
                Error::Invalid(format!(
                    "batch {} asks a runner without a join bucket to join a step",
                    batch.id.0
                ))
            })?;
        let bucket = at_capacity(&self.graphs, &join_bucket, agreed)?;
        if let Some(stream) = &self.stream {
            member.write(agreed.capacity, stream)?;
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

    /// The appended contexts of a forward: every attention group's page-table rows gathered by
    /// `table_rows`, from the serving cache or, in a paired forward, from the scratch page set.
    fn gathered_pages(&self, table_rows: &Tensor) -> Result<Vec<Blocks>> {
        let groups = if self.paired.get() {
            &self.scratch
        } else {
            &self.cache
        };
        self.pages_of(groups, table_rows)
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

    /// Copies, on the runner's stream, each state row of the paired forward of `bucket` whose
    /// columns the input block on the host holds ([`Runner::snapshot_shadow`]) from its live
    /// block into its block of the scratch set, under `kernels`, the generation being prepared:
    /// the copy a paired forward computed on the runner's stream makes first
    /// ([`StepRunner::copy_paired_state`]), with the frames it reads copied from the host block
    /// into the detachment's memory ahead of it. Nothing for a model that keeps no recurrent
    /// state, or graphs that hold no device.
    ///
    /// # Errors
    ///
    /// A block that holds no such columns, or a copy or launch the driver refuses.
    fn snapshot_state(&mut self, bucket: &Bucket, kernels: &Arc<ops::Generation>) -> Result<()> {
        let frames = self.config.state_frames as usize;
        let count = bucket.rows as usize * frames;
        let mut block = std::mem::take(&mut self.inputs);
        let read = |block: &mut [u8], column: Column| -> Result<Vec<u32>> {
            Ok(self.layout.slice_mut::<u32>(block, column, count)?.to_vec())
        };
        let frames_of = read(&mut block, Column::LiveFrames)
            .and_then(|live| Ok((live, read(&mut block, Column::AdvancedFrames)?)));
        self.inputs = block;

        let (Some(live), Some(scratch), Some(stream)) =
            (&self.state, &self.scratch_state, &self.stream)
        else {
            return Ok(());
        };
        let Some((memory, staging)) = self
            .detachment
            .as_ref()
            .and_then(|detachment| detachment.frames.as_ref())
        else {
            return Ok(());
        };
        let (live_frames, advanced_frames) = frames_of?;

        // The staging is written only while no copy of an earlier snapshot reads it: a runner's
        // paired forwards are detached one at a time, the next snapshot after the previous
        // forward ended, long behind its copies on the stream.
        let bytes = count * std::mem::size_of::<u32>();
        if 2 * bytes > staging.len() {
            return Err(Error::Invariant(format!(
                "the frames of {count} state rows outgrow the detachment's {} bytes",
                staging.len()
            )));
        }
        // SAFETY: the staging holds both halves, bounded above, and nothing reads it now.
        unsafe {
            std::ptr::copy_nonoverlapping(
                live_frames.as_ptr().cast::<u8>(),
                staging.as_ptr(),
                bytes,
            );
            std::ptr::copy_nonoverlapping(
                advanced_frames.as_ptr().cast::<u8>(),
                staging.as_ptr().add(bytes),
                bytes,
            );
            platform::memcpy_async(memory.address(), staging.address(), 2 * bytes, stream)?;
        }

        let shape = (bucket.rows as usize, frames);
        // SAFETY: both tensors lie inside the detachment's memory, which the runner keeps.
        let (live_frames, advanced_frames) = unsafe {
            (
                memory.external(0, shape, DType::U32)?,
                memory.external(bytes, shape, DType::U32)?,
            )
        };
        // The base's calls of the copy resolve in the serving model's modules, as a forward's
        // calls resolve in its model's.
        let _packages = ops::packages::enter(self.model.packages());
        self.graphs.launch(kernels, || {
            self.copy_state_frames((live, scratch), (&live_frames, &advanced_frames))
        })
    }

    /// Copies the recurrent state of each state row's live block into the block a paired forward
    /// advances in its place.
    pub(super) fn copy_paired_state(
        &self,
        (from, into): (&StateViews, &StateViews),
        rows: usize,
    ) -> Result<()> {
        let frames = self.config.state_frames as usize;
        let live = self.column(Column::LiveFrames, (rows, frames))?;
        let advanced = self.column(Column::AdvancedFrames, (rows, frames))?;
        self.copy_state_frames((from, into), (&live, &advanced))
    }

    /// Copies, for each row, the frames `live` names (`[rows, frames]` U32) of the views `from`
    /// into the frames `advanced` names of the views `into`, field by field, each field's frames
    /// it spans: the copy of each state row's live block into its block of the scratch set.
    pub(super) fn copy_state_frames(
        &self,
        (from, into): (&StateViews, &StateViews),
        (live, advanced): (&Tensor, &Tensor),
    ) -> Result<()> {
        let fields = crate::memory::context::state_layers(&self.model.contexts());
        let mut indices: std::collections::BTreeMap<usize, (Tensor, Tensor)> =
            std::collections::BTreeMap::new();
        let views = from.iter().flatten().zip(into.iter().flatten());
        let mut groups: std::collections::BTreeMap<(usize, usize), (Vec<&Tensor>, Vec<&Tensor>)> =
            std::collections::BTreeMap::new();
        for ((source, target), field) in views.zip(fields.iter().flatten()) {
            let held = columns::field_frames(source, field);
            let row_bytes = target.dims()[1] * target.dtype().size_in_bytes().unwrap_or(0);
            let entry = groups.entry((held, row_bytes)).or_default();
            entry.0.push(target);
            entry.1.push(source);
        }
        let get_indices = |indices: &mut std::collections::BTreeMap<usize, (Tensor, Tensor)>,
                           held: usize|
         -> Result<(Tensor, Tensor)> {
            match indices.entry(held) {
                std::collections::btree_map::Entry::Occupied(entry) => Ok(entry.get().clone()),
                std::collections::btree_map::Entry::Vacant(entry) => {
                    let read = live
                        .narrow(1, 0, held)?
                        .contiguous()?
                        .flatten_all()?
                        .view(DType::I32)?;
                    let written = advanced
                        .narrow(1, 0, held)?
                        .contiguous()?
                        .flatten_all()?
                        .view(DType::I32)?;
                    Ok(entry.insert((read, written)).clone())
                }
            }
        };
        for ((held, _), (dst_views, src_views)) in groups {
            let (read, written) = get_indices(&mut indices, held)?;
            columns::copy_rows(&dst_views, &src_views, &written, &read)?;
        }
        Ok(())
    }
}

/// Refuses a runner of `layout`'s buckets of a stride above one for a `model` whose layers read
/// token ids: such a row commits as many of its tokens as stand, which the host does not know,
/// so the ids its slot continues from are not the host's to name (`columns`, token ids).
///
/// # Errors
///
/// [`Error::Unsupported`] for such a runner.
fn strided_history(model: &crate::package::PackageModel, layout: &Layout) -> Result<()> {
    if layout.width() > 1 && model.token_history().is_some() {
        return Err(Error::Unsupported(format!(
            "steps of {} tokens a row continued from the device, of a model whose layers read \
             the token ids before each token",
            layout.width()
        )));
    }
    Ok(())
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
    /// `[rows]` U32: 1 for a row one of whose device-placed tokens named an entry it may not
    /// write, which therefore wrote nothing; the step's last output, which fails the row's call.
    pub(super) refused: Tensor,
    /// `[tokens]` U32: the token after each token where the step does not choose it: a staged
    /// token's next staged one, a staged row's last token's prompt token after it; `u32::MAX`
    /// elsewhere (`nn::TokenBatch::following`).
    pub(super) following: Tensor,
    /// `[tokens]` I32: each token's draw position, the position of the token its choice is.
    pub(super) drawn: Tensor,
}

impl StepRunner {
    /// The inputs of a step of `rows` rows and `tokens` tokens from the requests' progress on
    /// the device: the base's call of `prepare_inputs` (`evoserve::progress`), which a forward
    /// issues before anything that reads its inputs. Each row's progress row, random stream and
    /// staged ids are the host's columns ([`Column::Progress`], [`Column::Seeds`],
    /// [`Column::StagedIds`], with [`Column::Positions`] and [`Column::SlotMapping`] the staged
    /// rows' positions and cache slots); `tables`
    /// is each row's page table, `[rows, pages]` U32, the one the step's attention reads, and
    /// `scratch` whether it is the scratch page set's, every entry of which a paired forward
    /// writes. A serving step's rows write only the entries whose writable bit is set: the bits
    /// of the pooled table gathered by the same table rows.
    ///
    /// # Errors
    ///
    /// What the operator's kernel refuses of its operands; [`Error::Invariant`] for a serving
    /// step of a runner lent no writable bits.
    pub(super) fn prepare(
        &self,
        (rows, tokens): (usize, usize),
        (tables, scratch): (&Tensor, bool),
    ) -> Result<Prepared> {
        let page = self.config.page_size;
        // A scratch page set's pages are the paired forward's own: an entry that names one is
        // writable, so the set's table is its own writable bits.
        let writable = match (scratch, &self.writable) {
            (true, _) => tables.clone(),
            (false, Some(bits)) => bits.index_select(&self.column(Column::TableRows, rows)?, 0)?,
            (false, None) => {
                return Err(Error::Invariant(
                    "a step over the cache's tables of a runner lent no writable bits".into(),
                ));
            }
        };
        // A paired forward keeps no checkpoint, so no serving state block is written.
        let state = match (&self.state_table, self.paired.get()) {
            (Some(table), false) => {
                let table_rows = self.column(Column::TableRows, rows)?;
                Some((table.index_select(&table_rows, 0)?, page))
            }
            _ => None,
        };
        self.prepare_over(
            (rows, tokens),
            (self.slots.lengths(), (tables, &writable), page),
            state.as_ref().map(|(t, p)| (t, *p)),
        )
    }

    /// [`StepRunner::prepare`] over another context of the rows: `lengths` states the position
    /// each slot's first future token takes in it, `[slots + 1]` I32, and `tables` its pages of
    /// `page` positions, as that context's attention reads them, with their writable bits. When `state` is `Some((state_tables,
    /// state_page))`, device-side recurrent-state checkpoints are computed from `lengths` and
    /// `state_tables`; when `None`, `checkpoints` is zeroed and `checkpoint_blocks` is filled with
    /// `NO_SLOT`.
    pub(super) fn prepare_over(
        &self,
        (rows, tokens): (usize, usize),
        (lengths, (tables, writable), page): (&Tensor, (&Tensor, &Tensor), u32),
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
        let refused = ops::empty(rows, DType::U32)?;
        let following = ops::empty(tokens, DType::U32)?;
        let drawn = ops::empty(tokens, DType::I32)?;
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
            writable: ops::operand(writable)?,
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
            refused: ops::operand(&refused)?,
            page: u64::from(page),
            state_page,
            staged_following: ops::operand(&self.column(Column::StagedFollowing, rows)?)?,
            following: ops::operand(&following)?,
            drawn: ops::operand(&drawn)?,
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
            refused,
            following,
            drawn,
        })
    }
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
