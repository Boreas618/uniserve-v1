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
//! page tables [layers, slots + 1, w]    ─ index_select(table rows) → Blocks::tables
//! slots' progress, staged rows          → prepare_inputs  → ids, parents, positions, cache
//!                                                            slots, draws, following tokens
//! contexts           [slots + 1, w]     ─ index_select(slot rows) → TokenBatch::token_history
//! ids, batch, cache, state, record      → Model::forward  → tokens [logits], commit flags,
//!                                                            proposal, hidden [tokens, hidden]
//! hidden, targets (a scoring bucket)    → compute_logits, logprobs, in chunks
//! tokens, flags, proposal, ids          → commit          → the slots' progress and contexts,
//!                                                            committed [rows]
//! a stride above one: the commit's moves → compact_entries, copy_pages → cache, states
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
//! forward embeds and the `w` ids before each row its history declares, which its slot keeps on
//! the device: the commit appends the ids of the positions the row commits and keeps the last
//! `w`, so a strided row's history follows the drafts that stand without the host
//! (`columns`, token ids).
//!
//! A model that declares an overwritten context is lent the arena's view, which its kernels
//! address by the page columns `prepare_inputs` states from the state table: each row's live
//! pages, read and written in place, the pages of the checkpoint the row keeps, and in a bucket
//! of a stride above one the rank's token pages, which keep the state after each token; the
//! commit copies the state after the last token that stands into the row's live pages
//! (`copy_pages`).
//!
//! A runner given a content staging ([`StepRunner::set_content`]) serves prefills with image
//! rows: before the replay each image block the batch carries is encoded into the staging at the
//! block's token rows ([`content`]), and the forward of every prefill bucket takes the marked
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
//!    tables (`columns::refusals`); every token's cache slot in each layer is the device's;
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
//! A batch that overlaps (`StepRunner::overlaps`: no expert union, no content staging) is served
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
//! takes its tensors at construction and never copies a page: the tables' changes, the moves
//! and copies of pages and the state restores are issued by the rank's arena through the hook
//! given to [`StepRunner::set_page_work`]. A runner with no hook serves the batches that
//! carry no page work and refuses one that carries some. [`wiring`] builds the runner and the
//! hook from the rank's cache.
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
//! A model that keeps a recurrent state also steps through the arena's step pages: the token
//! pages a strided step keeps the state after each of its tokens in, which the arena lays out at
//! its open for the shape the epoch starts with.
//! Each shape holds what its forwards address them through ([`State`]). A shape that steps
//! through more of them (a generation that starts speculating, or speculates over more drafts)
//! holds step pages of its own past the arena's (`KvCacheMemory::shape_pages`): mapped when the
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

mod columns;
mod execute;

use self::execute::{at_capacity, check_cache, check_state, refuse_drawn_rows, stated};
pub(crate) mod content;
pub(crate) mod experts;
mod output;
mod parts;
mod probe;
pub(crate) use self::probe::ShadowProfile;
mod readback;
mod slots;
pub(crate) mod wiring;

use std::cell::Cell;
use std::collections::VecDeque;
use std::sync::{Arc, Mutex};
use std::thread::JoinHandle;
use std::time::Instant;

use crate::batch::{Batch, BatchOutput, Shape as BatchShape, TimingCounters};
use evoserve::sampling::parameters::{PARAMETER_COLUMNS, TEMPERATURE};
use nn::TokenBatch;
use platform::Stream;
use service::span::{self, Stage};
use tensor::{DType, Shape, Tensor};

use self::columns::{Column, Layout, Refusal};
use self::content::ContentState;
use self::experts::{Agreed, Member, Regions};
use self::parts::Step;
use self::readback::{Pending, Readback};
use self::slots::Slots;
use crate::error::Waker;
use crate::error::{Error, Result};
use crate::memory::context;
use crate::memory::pool::{Blocks, View};
use crate::memory::tables::{BlockCopy, BlockTables, Change};
use crate::runner::buckets::{Bucket, Buckets};
use crate::runner::graphs::Graphs;
use crate::runner::model::{Sampling, Scores};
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
}

/// Which part of a batch's page work the rank's cache issues, with what that part reads.
pub enum PageWork<'a> {
    /// The rank's device block table changed at these positions since it was last written
    /// ([`BlockTables::changes`]): the units the buffer pool allocated are reset and the
    /// pooled page tables' rows that changed are written, before the next forward reads them.
    Tables(&'a [Change]),
    /// The moves of pages that start with the next batch ([`BlockTables::start_moves`]): each
    /// page copied to its new place on the runner's stream, ahead of the table write that
    /// repoints it. The hook sets the pending work over the copies' leases and the point recorded
    /// behind them, or leaves `None` when it issued none on a device.
    Moves(
        &'a [(storage::runtime::Page, storage::runtime::Page)],
        &'a mut Option<platform::Pending<()>>,
    ),
    /// The copies of blocks that start with the next batch ([`BlockTables::start_copy`]): each
    /// from its first page to its second, returning this batch's [`CopyWait`] handles.
    Copies(&'a [BlockCopy], &'a mut Vec<Arc<CopyWait>>),
    /// What the forward of the batch reads: its state restores are resolved through the tables,
    /// each a checkpoint's pages and the live pages of the request that continues from it, and
    /// refused where an entry is missing or the live pages are read-only; each checkpoint is
    /// copied into the live pages.
    BeforeReplay(&'a Batch, &'a BlockTables),
    /// The batch ended, or failed, or the batch another runner served that the copies started
    /// with ([`Runner::wait_copies`]): the copies issued since the last end are waited for, so
    /// the device has completed them when the runner returns.
    Ended,
    /// Whether the cache's memory holds the region of this number (`KvCacheMemory::holds`): the
    /// hook sets the flag when it does, and issues nothing.
    Holds(u8, &'a Cell<bool>),
}

/// The seam through which the rank's cache issues a batch's page work on the runner's stream
/// ([`StepRunner::set_page_work`]).
pub(crate) type PageWorkHook = Box<dyn FnMut(PageWork<'_>) -> Result<()> + Send>;

/// What the arena lends a runner of a model that keeps a recurrent state
/// (`crate::memory::pool::KvCacheMemory`): the view its overwritten contexts' kernels address
/// pages in, the table `prepare_inputs` states each row's pages from, and the step's own pages.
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
    /// `[fields, tokens]` I64: the token pages of the largest strided step, the state after token
    /// `t` of field `f` at `[f, t]`; `None` for a runner of no strided bucket.
    pub(crate) tokens: Option<Tensor>,
    /// The first byte and the end of the mapped step pages `tokens` lie in, bytes of the arena:
    /// every token page lies whole inside them, which each step checks on the device
    /// ([`Column::Bound`]).
    pub(crate) steps: (u64, u64),
    /// The device storage `bytes` and `tokens` lie in; `None` for a
    /// runner that holds no device.
    pub(crate) constants: Option<Arc<crate::memory::allocation::Storage>>,
    /// The step pages `tokens` lie in when the shape holds its own, past the
    /// arena's (`KvCacheMemory::shape_pages`); `None` for the arena's. Every clone holds them,
    /// so they are freed once no forward of the shape is left.
    pub(crate) pages: Option<crate::memory::pool::ShapePages>,
    /// Loaded device kernel aliasing each strided verify row's final token page to its live state
    /// page so recurrent kernels skip the duplicate final-token write and `copy_pages` skips
    /// rows whose draft tokens are all accepted; `None` when no device or no strided bucket exists.
    pub(crate) alias_last: Option<platform::Function>,
}

/// PTX kernel producing `[fields, rows * stride]` I64 step token pages from the static scratch
/// `base_tokens` (`[fields, base_cols]`) while replacing each row's last live token (`s + 1 ==
/// queries[r]`, when `live[f, r] >= 0`) with its live state page `live[f, r]`.
pub(super) const ALIAS_LAST_TOKEN_PAGES_PTX: &[u8] = br#"
.version 7.0
.target sm_80
.address_size 64

.visible .entry alias_last_token_pages(
    .param .u64 param_out,
    .param .u64 param_base,
    .param .u64 param_live,
    .param .u64 param_queries,
    .param .u32 param_rows,
    .param .u32 param_stride,
    .param .u32 param_base_cols
)
{
    .reg .pred %p<4>;
    .reg .b32  %r<12>;
    .reg .b64  %rd<14>;

    mov.u32        %r0, %ctaid.x;
    mov.u32        %r1, %ntid.x;
    mov.u32        %r2, %tid.x;
    mad.lo.u32     %r3, %r0, %r1, %r2;
    ld.param.u32   %r4, [param_rows];
    ld.param.u32   %r5, [param_stride];
    mul.lo.u32     %r6, %r4, %r5;
    setp.ge.u32    %p0, %r3, %r6;
    @%p0 bra       DONE;

    mov.u32        %r7, %ctaid.y;
    div.u32        %r8, %r3, %r5;
    rem.u32        %r9, %r3, %r5;

    ld.param.u64   %rd0, [param_out];
    ld.param.u64   %rd1, [param_base];
    ld.param.u64   %rd2, [param_live];
    ld.param.u64   %rd3, [param_queries];
    ld.param.u32   %r10, [param_base_cols];

    mul.wide.u32   %rd4, %r8, 4;
    add.u64        %rd5, %rd3, %rd4;
    ld.global.u32  %r11, [%rd5];

    add.u32        %r9, %r9, 1;
    setp.eq.u32    %p1, %r9, %r11;

    mad.lo.u32     %r0, %r7, %r10, %r3;
    mul.wide.u32   %rd6, %r0, 8;
    add.u64        %rd7, %rd1, %rd6;
    ld.global.s64  %rd8, [%rd7];

    @!%p1 bra      STORE;

    mad.lo.u32     %r1, %r7, %r4, %r8;
    mul.wide.u32   %rd9, %r1, 8;
    add.u64        %rd10, %rd2, %rd9;
    ld.global.s64  %rd11, [%rd10];

    setp.ge.s64    %p2, %rd11, 0;
    selp.b64       %rd8, %rd11, %rd8, %p2;

STORE:
    mad.lo.u32     %r2, %r7, %r6, %r3;
    mul.wide.u32   %rd12, %r2, 8;
    add.u64        %rd13, %rd0, %rd12;
    st.global.s64  [%rd13], %rd8;

DONE:
    ret;
}
"#;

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
    /// The model's appended contexts, as the arena lends them, in class order: each one's page
    /// tables `[layers, slots + 1, width]` with their writable bits.
    cache: Vec<Blocks>,
    /// What the arena lends a model that keeps a recurrent state: what the serving shape's
    /// forwards address the rows' pages in.
    state: Option<State>,
    /// The bytes of the arena's region it holds now, which every step is staged with
    /// ([`Column::Bound`]): what its tables' entries may name.
    extent: crate::memory::pool::Extent,
    /// The rank's arena, which a shape that steps through more step pages than it laid out takes
    /// its own from (`StepRunner::shape_state`); `None` for a runner built over an arena it does
    /// not share ([`StepRunner::over`]).
    arena: Option<Arc<Mutex<crate::memory::pool::KvCacheMemory>>>,
    /// What issues a batch's page work; `None` for a runner that serves no batch with any.
    page_work: Option<PageWorkHook>,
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
    /// ([`StepRunner::writer`]).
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
    content: Option<ContentState>,
    /// What the shape's forwards address a recurrent state through, with the step pages the
    /// shape holds of its own when it steps through more than the arena laid out
    /// (`StepRunner::shape_state`). Declared after `graphs`, so a shape's graphs are released
    /// before the pages they were captured over.
    state: Option<State>,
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
    /// The point behind the copy of the step's outputs to the host.
    event: platform::Watch,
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

    /// Lands `landing` once every step passed over before it was landed; the landing back, boxed
    /// as the rare case it is, when the thread has stopped.
    fn watch(&self, landing: Landing) -> std::result::Result<(), Box<Landing>> {
        match &self.steps {
            Some(steps) => steps.send(landing).map_err(|returned| Box::new(returned.0)),
            None => Err(Box::new(landing)),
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
    /// The bounds every step of the runner is staged with ([`Column::Bound`]): the arena's held
    /// extent now, then the first byte and the end of the mapped step pages its state's token
    /// pages lie in (none for a runner of no recurrent state, whose steps keep no token page).
    fn bounds(&self) -> [u64; columns::BOUNDS] {
        let (first, end) = self.state.as_ref().map_or((0, 0), |state| state.steps);
        [self.extent.bytes(), first, end]
    }

    /// The inputs of a join (`forward`): the idle columns of a decode of one row, whose row
    /// holds no token, so its routed layers dispatch no route.
    fn join_inputs(&self, columns: &mut [u8]) -> Result<()> {
        let joined = Bucket::step("", crate::batch::StepMode::DECODE_GREEDY, 1, 1);
        let idle = columns::idle(&joined, self.config.page_size, self.config.max_kv_len);
        columns::fill(
            (
                &self.layout,
                self.config.slots,
                self.model.vocabulary(),
                self.bounds(),
            ),
            &idle,
            &joined,
            columns,
        )?;
        self.layout.put(columns, Column::LiveTokens, &[0_u32])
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

    /// The step pages a runner of `config` needs of the arena (`crate::memory::pool::step`): the
    /// token pages of its largest strided bucket, for a model that keeps a recurrent state
    /// (`stateful`).
    pub(crate) fn step_counts(
        config: &StepConfig,
        stateful: bool,
    ) -> crate::memory::pool::StepCounts {
        let strided = config
            .buckets
            .iter()
            .filter(|bucket| bucket.stride() > 1)
            .map(|bucket| bucket.tokens)
            .max()
            .unwrap_or(0);

        crate::memory::pool::StepCounts {
            tokens: if stateful { strided } else { 0 },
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
    /// - `graphs` are made for [`StepRunner::input_bytes`] bytes of input tensors.
    /// - `stream` is the stream `graphs` replay on, on which the runner issues the slot
    ///   state's writes; `None` for graphs that hold no device (`Graphs::meta`), whose runner
    ///   computes over meta tensors.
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
        model: Arc<crate::package::PackageModel>,
        config: StepConfig,
        graphs: Graphs,
        stream: Option<Stream>,
        (cache, state, extent): (Vec<Blocks>, Option<State>, crate::memory::pool::Extent),
    ) -> Result<Self> {
        for bucket in config.buckets.iter() {
            bucket.causal_lm()?;
        }
        let (buckets, layout) = stated(&config)?;

        if graphs.enter().is_ok() != stream.is_some() {
            return Err(Error::Invalid(
                "a causal runner takes the stream of its graphs, and none for graphs that hold \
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
            stream.clone(),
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
            extent,
            arena: None,
            page_work: None,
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
        ContentState::staging_bytes(model, stated(config)?.1.tokens())
    }

    /// Gives the runner its content staging, [`StepRunner::content_bytes`] of device memory it
    /// allocates on its stream's device, through which a prefill encodes its image blocks before
    /// its forward and the forward reads their rows ([`ContentState`]).
    ///
    /// # Errors
    ///
    /// [`Error::Invalid`] for a model without a content-keyed context; the driver's refusal of the
    /// allocation.
    pub(crate) fn set_content(&mut self) -> Result<()> {
        let content = ContentState::new(&self.model, self.layout.tokens(), self.stream.as_ref())?;

        let function = content.function().to_owned();
        if !self.config.functions.iter().any(|f| f == &function) {
            self.config.functions.push(function);
        }
        self.content = Some(content);
        Ok(())
    }

    /// Encodes `batch`'s image blocks into the content staging and marks their rows, on the
    /// runner's stream ahead of the batch's inputs and replay, after clearing the marks an earlier
    /// batch set ([`ContentState::encode`]); nothing for a runner of no content staging.
    fn place_content(&mut self, batch: &Batch) -> Result<()> {
        match self.content.as_mut() {
            Some(content) => content.encode(&self.model, &self.graphs, self.stream.as_ref(), batch),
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

    /// The shape of `options` (module documentation, "Shapes") computing with `model`, over the
    /// graphs `graphs` makes for the bytes of its input tensors: its config with the phases its
    /// buckets serve, its buckets (their capacity classes for a member of an expert union), its
    /// input layout, its ban masks, its samplers and the content staging, each of the serving
    /// shape's that the options leave as they are shared. On the `device`, what differs is
    /// allocated on the runner's stream; otherwise it is made of meta tensors, for a measurement.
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
            buckets = experts::union_buckets(&Policy::plan_expert_buckets(
                (model.builtins(), model.module().as_ref()),
                &config.buckets,
                member.capacity(),
                member.beside(),
            )?)?;
        }

        let stream = if device { self.stream.as_ref() } else { None };
        let serving = match device {
            true => self.slots.with_rows(layout.logits() as u32)?,
            false => self.slots.shared().with_rows(layout.logits() as u32)?,
        };
        // A shape whose rows continue from more next input tokens than the slots' future holds
        // (a generation that starts speculating, or speculates over more drafts), or whose
        // verifications read draft distributions the serving future keeps none of, holds a
        // future of its own, which the switch hands the slots' next tokens to (`Slots::carry`).
        // A shape whose verifications read none leaves the distributions the slots keep alone.
        let width = layout.width() as u32;
        let distributed = model.keeps_distributions();
        let slots = match serving.holds_less(width, distributed) {
            true => serving.with_future(width, distributed)?,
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

        // The recurrent state the shape steps through, its own step pages mapped on the device
        // when it needs more than the arena laid out; last, so nothing after it can refuse the
        // shape while it holds them.
        let state = self.shape_state(&config, device)?;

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
            state,
        })
    }

    /// The device bytes `shape` allocates beside its graphs' region: its ban masks when they
    /// are not the serving shape's, its future tokens, their parents and their distributions
    /// when its rows continue from more next input tokens than the serving slots hold or read
    /// draft distributions the serving slots keep none of, a content staging buffer
    /// larger than the serving one, and the constants of its recurrent state with the step pages
    /// it holds of its own when it steps through more than the arena laid out.
    fn shape_bytes(&self, shape: &Form) -> Result<u64> {
        let vocabulary = self.model.vocabulary();
        let rows = shape.layout.logits() as u32;
        let bans = if rows == self.layout.logits() as u32 {
            0
        } else {
            Slots::ban_bytes(vocabulary, rows)
        };
        let width = shape.layout.width() as u32;
        let distributed = shape.model.keeps_distributions();
        let future = match self.slots.holds_less(width, distributed) {
            true => self.slots.future_bytes(width, distributed),
            false => 0,
        };
        let content = match &self.content {
            Some(_) if shape.layout.tokens() > self.layout.tokens() => {
                ContentState::staging_bytes(&shape.model, shape.layout.tokens())?
            }
            _ => 0,
        };

        let state = shape.state.as_ref().map_or(0, State::bytes);

        Ok(bans + future + content + state)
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
            state,
        } = shape;
        // The instance's launches lease the arena as the runner's do.
        graphs.lend_arena(self.extent.clone());

        Self {
            // A capturer partitions each function's forwards as its runner does.
            partitionings: self.partitionings.clone(),
            model,
            config,
            graphs,
            layout,
            slots,
            cache: self.cache.clone(),
            state,
            extent: self.extent.clone(),
            arena: None,
            page_work: None,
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
        std::mem::swap(&mut self.state, &mut shape.state);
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

        // Image rows are placed by the prefill of a runner given a content staging, and work the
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

    /// The calls of `batch` refused for a staged token whose entry may not be written
    /// (`columns::refusals`). A call writes the appended context its class names.
    fn refusals(&self, batch: &Batch, tables: &BlockTables) -> Result<Vec<Refusal>> {
        columns::refusals(
            &batch.columns.rows,
            tables,
            self.config.page_size,
            self.cache.len() as u32,
        )
        .map_err(|error| Error::Invalid(format!("batch {}: {error}", batch.id.0)))
    }

    /// Prepares the inputs of a step of `batch` in `bucket`: its padded columns (`columns::fill`)
    /// and the host values the bucket's forward computes.
    fn fill(&mut self, batch: &Batch, bucket: &Bucket) -> Result<()> {
        self.fill_inputs(batch, bucket)?;
        self.write_inputs(bucket)
    }

    /// Pads `batch`'s columns to `bucket` in `block` and returns the ban masks of the step's
    /// sampling rows (`sampler::adjustments`), empty for a step that bans nothing. The columns of
    /// a bucket are those of every capacity class of it. `block` is either the pinned
    /// `InputBuffer` slot on the direct serving path or `self.inputs` for the union path.
    fn fill_inputs_into(
        &self,
        batch: &Batch,
        bucket: &Bucket,
        block: &mut [u8],
    ) -> Result<Vec<u32>> {
        columns::fill(
            (
                &self.layout,
                self.config.slots,
                self.model.vocabulary(),
                self.bounds(),
            ),
            &batch.columns,
            bucket,
            block,
        )
    }

    fn fill_inputs(&mut self, batch: &Batch, bucket: &Bucket) -> Result<Vec<u32>> {
        self.inputs.resize(self.layout.bytes() as usize, 0);
        let mut inputs = std::mem::take(&mut self.inputs);
        let result = self.fill_inputs_into(batch, bucket, &mut inputs);
        self.inputs = inputs;
        result
    }

    /// Fills `batch`'s columns directly into the pinned `InputBuffer` slot prepared for `bucket`,
    /// eliminating the intermediate `self.inputs` memcpy on the hot serving path.
    fn prepare_direct_inputs(&self, batch: &Batch, bucket: &Bucket) -> Result<Vec<u32>> {
        let active = self.layout.active_bytes(bucket);
        let mut masks = Vec::new();
        self.graphs
            .prepare_inputs_sized(self.writer(bucket), bucket, active, |block| {
                masks = self.fill_inputs_into(batch, bucket, block)?;
                Ok(())
            })?;
        Ok(masks)
    }

    /// Prepares the step of `bucket` over the filled columns: they are written into the input
    /// block, with the host values the bucket's forward computes.
    fn write_inputs(&self, bucket: &Bucket) -> Result<()> {
        // The meta forward that writes the host values computes over the serving cache: a
        // forward's host values follow from the bucket alone.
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
            state: self.state.clone(),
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

/// The state a step's overwritten contexts are lent ([`StepRunner::state_columns`]).
pub(super) struct LentState {
    /// The view the page columns address.
    pub(super) arena: View,
    /// `[fields, rows]` I64: each row's page of each layer field.
    pub(super) pages: Tensor,
    /// `[rows]` U32: the position each row keeps a checkpoint at, zero for none.
    pub(super) checkpoints: Tensor,
    /// `[fields, rows]` I64: the page each row's checkpoint of each layer field goes into.
    pub(super) checkpoint_pages: Tensor,
    /// `[fields, tokens]` I64: at a stride above one, the page that keeps the state after each
    /// token.
    pub(super) tokens: Option<Tensor>,
}

/// What `prepare_inputs` reads of a step's recurrent state ([`StepRunner::prepare_over`]).
pub(super) struct StateTables {
    /// `[rows, fields, columns]` U32: the rows' gathered state table rows.
    tables: Tensor,
    /// `[fields]` U32 and I64: each layer field's alignment and page bytes.
    aligns: Tensor,
    bytes: Tensor,
    /// `[fields, tokens]` I64: the token pages of a step of a stride above one, which the call
    /// checks into the step's; `None` for a step that keeps none.
    token_pages: Option<Tensor>,
}

/// The inputs of a step's rows, computed on the device from their progress
/// ([`StepRunner::prepare`]): each a function of the row's slot and position alone.
pub(super) struct Prepared {
    /// `[tokens]` U32: each token's id, a staged one or its slot's future token.
    pub(super) ids: Tensor,
    /// `[fields, tokens]` I64: at a stride above one, the step page that keeps each layer
    /// field's state after each token, as `prepare_inputs` checked it inside the mapped step
    /// pages (`u64::MAX` for one outside them); `None` for a step that keeps none.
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
    /// `[fields, rows]` I64: each row's live page of each layer field of the overwritten
    /// contexts; `None` for a model that keeps no recurrent state.
    pub(super) state_pages: Option<Tensor>,
    /// `[rows]` U32: the token position each row checkpoints its recurrent state at (`0` for none).
    pub(super) checkpoints: Tensor,
    /// `[fields, rows]` I64: the page each row's checkpoint of each layer field goes into
    /// (`nn::NO_PAGE` for none).
    pub(super) checkpoint_pages: Tensor,
    /// `[rows]` U32: 1 for a row one of whose device-placed tokens named an entry it may not
    /// write, which therefore wrote nothing; the step's last output, which fails the row's call.
    pub(super) refused: Tensor,
    /// `[tokens]` U32: the token after each token where the step does not choose it: a staged
    /// token's next staged one, a staged row's last token's prompt token after it; `u32::MAX`
    /// elsewhere (`nn::TokenBatch::following`).
    pub(super) following: Tensor,
    /// `[tokens]` I32: each token's draw position, the position of the token its choice is.
    pub(super) drawn: Tensor,
    /// `[tokens]` I32: each token's row of the slots' draft distributions, the one it was drawn
    /// from, −1 for none (`nn::TokenBatch::draft_rows`).
    pub(super) draft_rows: Tensor,
}

impl StepRunner {
    /// The inputs of a step of `rows` rows and `tokens` tokens from the requests' progress on
    /// the device: the base's call of `prepare_inputs` (`evoserve::progress`) for each appended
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
        let page = self.config.page_size;
        let state = match &self.state {
            Some(state) => {
                let slot_rows = self.column(Column::SlotRows, rows)?;
                // A step of a stride above one keeps the state after each of its tokens in the
                // head of the token pages of the largest strided step.
                let token_pages = match stride > 1 {
                    true => Some(
                        state
                            .tokens
                            .as_ref()
                            .ok_or_else(|| {
                                Error::Invariant(format!(
                                    "a step of stride {stride} over a runner of no token pages"
                                ))
                            })?
                            .narrow(1, 0, tokens)?,
                    ),
                    false => None,
                };
                Some(StateTables {
                    tables: state.table.index_select(&slot_rows, 0)?,
                    aligns: state.aligns.clone(),
                    bytes: state.bytes.clone(),
                    token_pages,
                })
            }
            None => None,
        };

        let mut first = None;
        for (index, context) in pages.iter_mut().enumerate() {
            let state = state.as_ref().filter(|_| index == 0);
            let (prepared, slots) =
                self.prepare_over((rows, tokens), (self.slots.lengths(), context, page), state)?;
            context.slots = Some(slots);
            first.get_or_insert(prepared);
        }
        first.ok_or_else(|| Error::Invariant("a causal forward over no appended context".into()))
    }

    /// The state a step's overwritten contexts read and write (module documentation): the rows'
    /// live pages `live` and the checkpoints `prepare_inputs` stated, and at a stride above one
    /// the checked token pages (`step_pages`) with each live row's final token (`queries[r] - 1`)
    /// aliased to its live page so recurrent kernels write the final state once and `copy_pages`
    /// skips rows whose drafts all stand.
    ///
    /// # Errors
    ///
    /// A strided step whose token pages `prepare_inputs` did not check.
    pub(super) fn state_columns(
        &self,
        state: &State,
        (live, checkpoints, checkpoint_pages, queries): (&Tensor, &Tensor, &Tensor, &Tensor),
        (step_pages, rows, tokens, stride): (Option<&Tensor>, usize, usize, usize),
    ) -> Result<LentState> {
        let tokens = match stride > 1 {
            true => {
                let base = step_pages.ok_or_else(|| {
                    Error::Invariant(format!(
                        "a step of stride {stride} whose token pages were not checked"
                    ))
                })?;
                let fields = base.dim(0)?;
                let base_cols = base.dim(1)?;
                if (state.alias_last.is_some() || ops::context::current_stream().is_none())
                    && fields > 0
                    && rows > 0
                    && tokens == rows * stride
                {
                    let out = ops::empty((fields, tokens), DType::I64)?;
                    if let (Some(alias_last), Some(stream)) =
                        (state.alias_last.as_ref(), ops::context::current_stream())
                    {
                        let mut out_ptr = ops::operand(&out)?.ptr().address();
                        let mut base_ptr = ops::operand(base)?.ptr().address();
                        let mut live_ptr = ops::operand(live)?.ptr().address();
                        let mut queries_ptr = ops::operand(queries)?.ptr().address();
                        let mut rows_u32 = u32::try_from(rows)
                            .map_err(|_| Error::Invalid("strided row count exceeds u32".into()))?;
                        let mut stride_u32 = u32::try_from(stride)
                            .map_err(|_| Error::Invalid("stride exceeds u32".into()))?;
                        let mut base_cols_u32 = u32::try_from(base_cols)
                            .map_err(|_| Error::Invalid("token-page columns exceed u32".into()))?;
                        let fields_u32 = u32::try_from(fields)
                            .map_err(|_| Error::Invalid("state field count exceeds u32".into()))?;
                        let tokens_u32 = u32::try_from(tokens).map_err(|_| {
                            Error::Invalid("strided token count exceeds u32".into())
                        })?;
                        let threads = 256_u32;
                        let config = platform::LaunchConfig::new(
                            [tokens_u32.div_ceil(threads), fields_u32, 1],
                            [threads, 1, 1],
                        );
                        let mut params: [*mut std::ffi::c_void; 7] = [
                            std::ptr::from_mut(&mut out_ptr).cast(),
                            std::ptr::from_mut(&mut base_ptr).cast(),
                            std::ptr::from_mut(&mut live_ptr).cast(),
                            std::ptr::from_mut(&mut queries_ptr).cast(),
                            std::ptr::from_mut(&mut rows_u32).cast(),
                            std::ptr::from_mut(&mut stride_u32).cast(),
                            std::ptr::from_mut(&mut base_cols_u32).cast(),
                        ];
                        // SAFETY: `params` matches `alias_last_token_pages`; every operand is a
                        // live contiguous device tensor of the declared shape (`out` `[fields,
                        // tokens]` I64, `base` `[fields, base_cols]` I64, `live` `[fields, rows]`
                        // I64, `queries` `[rows]` U32), and `stream` orders the launch behind
                        // `prepare_inputs` and ahead of the forward and `copy_pages`.
                        unsafe { alias_last.launch_ex(&stream, &config, &mut params) }?;
                    }
                    Some(out)
                } else {
                    Some(base.clone())
                }
            }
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

    /// [`StepRunner::prepare`] over one appended context `context` of the rows, its tables
    /// gathered: `lengths` states the position each slot's first future token takes in it,
    /// `[slots + 1]` I32, and `page` the positions of one of its blocks. When `state` is `Some`,
    /// the rows' state pages and checkpoints are computed from its tables, and its token pages
    /// checked into the step's; when `None`, the call states no field. Every page the call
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
        let slots = ops::empty((layers, tokens), DType::U32)?;
        // A drafter that draws its drafts draws each of the drafts a slot's next step holds
        // after a token by a draw of its own (`PrepareArgs::draws`).
        let draft_draws = match self.model.draws_drafts() {
            true => self.layout.width().saturating_sub(1),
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
        // The token pages the call checks, of no column for a step that keeps none, and the
        // step's checked pages.
        let token_pages = match state.and_then(|state| state.token_pages.as_ref()) {
            Some(pages) => pages.clone(),
            None => ops::empty((fields, 0), DType::I64)?,
        };
        let step_pages = ops::empty(token_pages.dims(), DType::I64)?;
        let state_pages = ops::empty((fields, rows), DType::I64)?;
        let checkpoint_pages = ops::empty((fields, rows), DType::I64)?;

        ops::call::<ops::progress::PrepareInputs>(ops::progress::PrepareArgs {
            lengths: ops::operand(lengths)?,
            future: ops::operand(self.slots.future())?,
            future_parents: ops::operand(self.slots.parents())?,
            logical: ops::operand(self.slots.logical())?,
            sampling: ops::operand(self.slots.sampling())?,
            rows: ops::operand(&self.column(Column::Progress, (rows, columns::PROGRESS_FIELDS))?)?,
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
            bound: ops::operand(&self.column(Column::Bound, columns::BOUNDS)?)?,
            state_bytes: ops::operand(&state_bytes)?,
            token_pages: ops::operand(&token_pages)?,
            step_pages: ops::operand(&step_pages)?,
            align: context.layout.align,
            page_bytes: context.layout.bytes,
        })?;

        let stepped = state.is_some_and(|state| state.token_pages.is_some());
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

#[cfg(test)]
mod alias_tests {
    use std::sync::Arc;

    use super::ALIAS_LAST_TOKEN_PAGES_PTX;
    use platform::{Device, DeviceAllocation, DeviceId, LaunchConfig, Library, Stream};

    /// Verifies that `alias_last_token_pages` replaces only the final live token (`s + 1 ==
    /// queries[r]`, when `live >= 0`) of each row across every field while leaving earlier
    /// scratch tokens, padding rows (`queries == 0`), and missing live pages (`live < 0`) equal
    /// to `base_tokens` (including when `base_cols > tokens`).
    #[test]
    #[ignore = "requires a CUDA device"]
    fn alias_last_token_pages_replaces_only_each_live_rows_final_token() {
        let device = DeviceId(0);
        let stream = Stream::new(device).unwrap();
        let handle = Device::new(device).unwrap();
        let func = Library::load(&handle, ALIAS_LAST_TOKEN_PAGES_PTX)
            .unwrap()
            .kernel("alias_last_token_pages")
            .unwrap();

        let (fields, rows, stride, base_cols) = (2_usize, 4_usize, 4_usize, 24_usize);
        let tokens = rows * stride;
        let base: Vec<i64> = (0..fields)
            .flat_map(|f| (0..base_cols).map(move |c| (f as i64) * 1000 + c as i64))
            .collect();
        // Row 0: 4 queries (normal verify), live >= 0
        // Row 1: 1 query (post-prefill no drafts), live >= 0
        // Row 2: 0 queries (padding), live = -1
        // Row 3: 4 queries, live = -1 (no live page -> keep base)
        let live: Vec<i64> = vec![
            10_000, 10_100, -1, -1, // field 0
            20_000, 20_100, -1, -1, // field 1
        ];
        let queries: Vec<u32> = vec![4, 1, 0, 4];

        let d_out = Arc::new(DeviceAllocation::linear(device, fields * tokens * 8).unwrap());
        let d_base = Arc::new(DeviceAllocation::linear(device, base.len() * 8).unwrap());
        let d_live = Arc::new(DeviceAllocation::linear(device, live.len() * 8).unwrap());
        let d_queries = Arc::new(DeviceAllocation::linear(device, queries.len() * 4).unwrap());

        platform::copy_from_host(&d_base.lease(), bytemuck::cast_slice(&base), &stream)
            .unwrap()
            .wait()
            .unwrap();
        platform::copy_from_host(&d_live.lease(), bytemuck::cast_slice(&live), &stream)
            .unwrap()
            .wait()
            .unwrap();
        platform::copy_from_host(&d_queries.lease(), bytemuck::cast_slice(&queries), &stream)
            .unwrap()
            .wait()
            .unwrap();

        let mut out_ptr = d_out.address();
        let mut base_ptr = d_base.address();
        let mut live_ptr = d_live.address();
        let mut queries_ptr = d_queries.address();
        let mut rows_u32 = rows as u32;
        let mut stride_u32 = stride as u32;
        let mut base_cols_u32 = base_cols as u32;
        let mut params: [*mut std::ffi::c_void; 7] = [
            std::ptr::from_mut(&mut out_ptr).cast(),
            std::ptr::from_mut(&mut base_ptr).cast(),
            std::ptr::from_mut(&mut live_ptr).cast(),
            std::ptr::from_mut(&mut queries_ptr).cast(),
            std::ptr::from_mut(&mut rows_u32).cast(),
            std::ptr::from_mut(&mut stride_u32).cast(),
            std::ptr::from_mut(&mut base_cols_u32).cast(),
        ];
        let config = LaunchConfig::new(
            [(tokens as u32).div_ceil(256), fields as u32, 1],
            [256, 1, 1],
        );
        // SAFETY: parameters match `alias_last_token_pages` and all buffers stay live through sync.
        unsafe { func.launch_ex(&stream, &config, &mut params) }.unwrap();

        let mut host_out = vec![0_i64; fields * tokens];
        platform::copy_to_host(
            bytemuck::cast_slice_mut(&mut host_out),
            &d_out.lease(),
            &stream,
        )
        .unwrap();

        for f in 0..fields {
            for r in 0..rows {
                for s in 0..stride {
                    let t = r * stride + s;
                    let expected = if (s + 1) as u32 == queries[r] && live[f * rows + r] >= 0 {
                        live[f * rows + r]
                    } else {
                        base[f * base_cols + t]
                    };
                    assert_eq!(host_out[f * tokens + t], expected, "f={f} r={r} s={s}");
                }
            }
        }
    }
}
