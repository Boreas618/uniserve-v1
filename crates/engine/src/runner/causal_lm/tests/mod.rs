//! `CausalLmRunner` without a device: the bucket set, the profile run and the meta capture of
//! every bucket, the bytes of the input tensors, the cache slots a batch writes through the
//! rank's device block table, the refusals, the page-work seam, the paired forward's inputs,
//! the completion and the step agreement of an expert union, over a small causal language
//! model of `nn` operators on meta weights.
//!
//! The model exercises the cache through the modules a served model uses: its one layer
//! writes its keys and values (`kv_write_`) and attends over them (`paged_attention`) through
//! the page tables the runner gathers.

use std::sync::{Arc, Mutex};

use crate::batch::philox::{DrawAddress, sampling_uniform};
use crate::batch::{
    Batch, BatchId, BatchOutput, CallOutput, CallStatus, Columns, ErrorCode, NewSlot, Phase, Row,
    Rows, Shape as BatchShape, StateCopy, Variant,
};
use nn::family::{ExpertShape, TokenHistory};
use nn::functional::{
    WeightOrder, embedding, kv_write_, paged_attention, rms_norm, zero_arrival_counters_,
};
use nn::modules::Linear;
use nn::{ExpertExchange, NO_SLOT, TokenBatch};

use crate::memory::cache::Blocks;
use crate::memory::context::{Backing, StateField};
use crate::runner::model::{CausalLm, Drafter, StateViews, TextModel};
use ops::Generation;
use ops::moe::exchange::{Mode, TransportShape};
use proto::module::commit::{COMMIT_FIELDS, column, mode};
use proto::module::sampler::{PARAMETER_COLUMNS, TEMPERATURE, TOP_K, TOP_P};
use proto::request::{RequestId, TokenLogprob};
use storage::Key;
use storage::runtime::{Completion, GroupId, OwnerId, Request, Run};
use tensor::{DType, Device, Tensor, WithDType};

use super::columns::{self, Column, Layout};
use super::experts::{self, JoinHook, Member};
use super::output::{calls_output, refuse};
use super::wiring;
use super::{CausalLmConfig, CausalLmRunner, PageWork};
use crate::error::Error;
use crate::error::Status;
use crate::memory::cache::{CacheLayout, CacheRegions, KvCacheConfig, KvCacheMemory};
use crate::memory::tables::{BlockCopy, BlockTables};
use crate::parallel::HostGroup;
use crate::runner::buckets::{Bucket, Buckets};
use crate::runner::graphs::Graphs;
use crate::runner::{Forward, Runner};
use crate::worker::{Sequences, Worker};
use testkit::serving::unlaunched_kernel;

/// The first `elements` elements of `column` in `block`, as [`Layout::put`] wrote them: what a
/// prepared step's columns hand the device.
fn read<T: bytemuck::Pod>(
    layout: &Layout,
    block: &[u8],
    column: Column,
    elements: usize,
) -> Vec<T> {
    let start = layout.offset(column) as usize;
    let bytes = elements * std::mem::size_of::<T>();

    bytemuck::pod_collect_to_vec(&block[start..start + bytes])
}

const VOCABULARY: usize = 64;
const HIDDEN: usize = 16;
/// The model's heads: two of eight elements, for its queries and for its cache.
const HEADS: usize = 2;
const DIM: usize = 8;

/// The runner's request slots, the tokens of a page and the pages a slot's table row names.
const SLOTS: u32 = 6;
const PAGE: u32 = 16;
const TABLE_WIDTH: usize = 4;
const MAX_KV_LEN: u32 = PAGE * TABLE_WIDTH as u32;
/// The pages of the cache's planes, and of the scratch page set the rows of a paired forward
/// share: the largest bucket's eighty tokens are five pages, and its four rows one page more
/// each.
const PAGES: usize = 32;
const SCRATCH_PAGES: u32 = 9;
/// The most likely tokens a scored row reports.
const CANDIDATES: u32 = 3;
/// The ids before each token a model that reads token ids reads, and the id that stands for a
/// position before a request's first token.
const HISTORY: u32 = 2;
const FILL: u32 = 0;

/// A meta tensor: a shape and an element type at an address nothing reads.
fn meta(shape: impl Into<tensor::Shape>, dtype: DType) -> Tensor {
    ops::retained(0x1_0000, shape, dtype, &ops::meta()).unwrap()
}

/// A causal language model of one attention layer over the paged cache, with one host value.
struct Tiny {
    table: Tensor,
    gain: Tensor,
    key: Linear,
    value: Linear,
    head: Linear,
    /// Whether the model keeps a recurrent state, which its forward then asks for.
    stateful: bool,
    /// Whether the model's layers read token ids, which its forward then asks for.
    reads: bool,
    /// Whether the model's experts are split across ranks, whose exchange its forward then
    /// asks for.
    routed: bool,
    /// The model's drafter, when it loaded one.
    drafter: Option<TinyDrafter>,
}

impl Tiny {
    fn new(stateful: bool) -> Self {
        let linear = |rows: usize| {
            Linear::new(meta((rows, HIDDEN), DType::BF16), None, WeightOrder::NxK).unwrap()
        };

        Self {
            table: meta((VOCABULARY, HIDDEN), DType::BF16),
            gain: meta(HIDDEN, DType::BF16),
            key: linear(HEADS * DIM),
            value: linear(HEADS * DIM),
            head: linear(VOCABULARY),
            stateful,
            reads: false,
            routed: false,
            drafter: None,
        }
    }

    /// The model with its drafter loaded.
    fn drafting(stateful: bool) -> Self {
        Self {
            drafter: Some(TinyDrafter::new()),
            ..Self::new(stateful)
        }
    }
}

/// A drafter of one attention layer over the draft cache: it reads the sum of the model's
/// hidden row and the next token's embedding.
struct TinyDrafter {
    gain: Tensor,
    key: Linear,
    value: Linear,
}

impl TinyDrafter {
    fn new() -> Self {
        let linear = || {
            Linear::new(
                meta((HEADS * DIM, HIDDEN), DType::BF16),
                None,
                WeightOrder::NxK,
            )
            .unwrap()
        };

        Self {
            gain: meta(HIDDEN, DType::BF16),
            key: linear(),
            value: linear(),
        }
    }

    /// The layer over the batch: the rows the drafter returns.
    fn attend(
        &self,
        batch: &TokenBatch,
        pages: &Blocks,
        embedded: &Tensor,
        hidden: &Tensor,
    ) -> nn::Result<Tensor> {
        let tokens = batch.tokens();
        let fused = embedded.add(hidden)?;

        let heads = |projected: Tensor| projected.reshape((tokens, HEADS, DIM));
        let attended = attend(
            batch,
            pages,
            &heads(fused.clone())?,
            (
                &heads(self.key.forward(&fused)?)?,
                &heads(self.value.forward(&fused)?)?,
            ),
        )?;
        rms_norm(
            &attended.reshape((tokens, HIDDEN))?,
            &self.gain,
            1e-6,
            false,
            fused.dtype(),
        )
    }
}

impl Drafter for TinyDrafter {
    fn forward(
        &self,
        batch: &TokenBatch,
        pages: &Blocks,
        embedded: &Tensor,
        hidden: &Tensor,
    ) -> nn::Result<Tensor> {
        self.attend(batch, pages, embedded, hidden)
    }

    fn logits_rows(&self, hidden: &Tensor) -> nn::Result<Tensor> {
        Ok(hidden.clone())
    }
}

impl CausalLm for Tiny {
    fn embed_input_ids(&self, ids: &Tensor) -> nn::Result<Tensor> {
        embedding(ids, &self.table, 0)
    }

    fn forward(
        &self,
        batch: &TokenBatch,
        pages: &Blocks,
        state: Option<&StateViews>,
        exchange: Option<&ExpertExchange>,
        hidden: &Tensor,
    ) -> nn::Result<Tensor> {
        // The state's rows are the batch's, or a verification's sequences, each with its live
        // block and its checkpoint's; a verification's tokens each name a block too.
        let rows = batch.state_lens.as_ref().map(Tensor::elem_count);
        let named = |column: &Option<Tensor>| {
            column
                .as_ref()
                .zip(rows)
                .is_some_and(|(column, rows)| column.dims() == [rows])
        };
        let lent = state.is_some()
            && named(&batch.state_blocks)
            && named(&batch.checkpoint_blocks)
            && (batch.phase != Phase::Prefill || batch.token_blocks.is_none());
        if self.stateful != lent {
            return Err(nn::Error::Unsupported(
                "the model's recurrent state is not the batch's rows' blocks".to_owned(),
            ));
        }
        if self.reads != (batch.token_ids.is_some() && batch.token_history.is_some()) {
            return Err(nn::Error::Unsupported(
                "the model reads token ids exactly when it states it (token_ids, token_history)"
                    .to_owned(),
            ));
        }
        if self.routed != exchange.is_some_and(|exchange| exchange.step_rows > 0) {
            return Err(nn::Error::Unsupported(
                "the model's expert exchange is not the step's".to_owned(),
            ));
        }
        let tokens = batch.tokens();

        // A host value whose shape follows from the bucket: one FP32 per token.
        let bound = vec![batch.max_kv_len as f32; tokens];
        let bound = Tensor::from_vec(bound, (tokens, 1), &Device::Cpu)?
            .to_device(hidden.device())?
            .to_dtype(hidden.dtype())?;
        let hidden = hidden.broadcast_add(&bound)?;

        let heads = |projected: Tensor| projected.reshape((tokens, HEADS, DIM));
        let attended = attend(
            batch,
            pages,
            &heads(hidden.clone())?,
            (
                &heads(self.key.forward(&hidden)?)?,
                &heads(self.value.forward(&hidden)?)?,
            ),
        )?;
        rms_norm(
            &attended.reshape((tokens, HIDDEN))?,
            &self.gain,
            1e-6,
            false,
            hidden.dtype(),
        )
    }

    fn compute_logits(&self, hidden: &Tensor) -> nn::Result<Tensor> {
        Ok(self.head.forward(hidden)?.to_dtype(DType::F32)?)
    }

    fn join_expert_step(&self, exchange: &ExpertExchange) -> nn::Result<()> {
        exchange.check()
    }
}

impl TextModel for Tiny {
    fn hidden(&self) -> u32 {
        HIDDEN as u32
    }

    fn vocabulary(&self) -> u32 {
        VOCABULARY as u32
    }

    fn dtype(&self) -> DType {
        DType::BF16
    }

    /// One appended context of its one layer's keys and values, the drafter's beside it when it
    /// loaded one, and an overwritten context of the layers it keeps a state of.
    fn contexts(&self) -> Vec<(String, Backing)> {
        let pages = || Backing::Pages {
            layers: 1,
            kv_heads: HEADS as u32,
            head_dim: DIM as u32,
            index_keys: None,
        };
        let mut contexts = vec![("kv".to_owned(), pages())];
        if self.drafter.is_some() {
            let Backing::Pages {
                layers,
                kv_heads,
                head_dim,
                index_keys,
            } = pages()
            else {
                unreachable!("the pages are pages")
            };
            contexts.push((
                "draft".to_owned(),
                Backing::DraftPages {
                    layers,
                    kv_heads,
                    head_dim,
                    index_keys,
                },
            ));
        }

        if self.stateful {
            contexts.push(("state".to_owned(), Backing::State(state_shape())));
        }
        contexts
    }

    fn token_history(&self) -> Option<TokenHistory> {
        self.reads.then_some(TokenHistory {
            width: HISTORY,
            fill: FILL,
        })
    }

    fn experts(&self) -> Option<ExpertShape> {
        self.routed.then_some(ExpertShape {
            experts: 8,
            intermediate: 32,
            top: 2,
            encoded: false,
        })
    }

    fn drafter(&self) -> Option<&dyn Drafter> {
        self.drafter.as_ref().map(|drafter| drafter as &dyn Drafter)
    }
}

/// Writes `key` and `value` into the one layer of `pages` at the batch's positions, then attends
/// `query` over it, after the arrival counters of the forward's first attention are cleared.
fn attend(
    batch: &TokenBatch,
    pages: &Blocks,
    query: &Tensor,
    (key, value): (&Tensor, &Tensor),
) -> nn::Result<Tensor> {
    let (planes, flags, scales) = (pages.planes(0)?, pages.flags(0)?, pages.scales(0)?);

    zero_arrival_counters_(&pages.workspace, batch.rows(), HEADS as u32)?;
    kv_write_(
        batch,
        (&planes.0, &planes.1),
        (&flags.0, &flags.1),
        (scales.0.as_ref(), scales.1.as_ref()),
        key,
        value,
    )?;
    paged_attention(
        query,
        batch,
        (&planes.0, &planes.1),
        (scales.0.as_ref(), scales.1.as_ref()),
        (&pages.tables, &pages.workspace),
        0.35,
        None,
        batch.max_kv_len,
    )
}

/// One appended context of one layer over `pages` meta blocks, with the block tables `table`.
fn group(pages: usize, table: Tensor) -> Blocks {
    let plane = || meta((1, pages, PAGE as usize, HEADS, DIM), DType::BF16);
    let flags = || meta((1, pages, 1, 1, 1), DType::U8);

    Blocks {
        tables: table,
        block_size: PAGE,
        planes: [plane(), plane()],
        flags: [flags(), flags()],
        scales: None,
        index_keys: None,
        workspace: meta(1 << 16, DType::U8),
    }
}

/// Decode buckets of two and four rows, greedy and drawn, and prefill buckets of four rows
/// over eight and eighty tokens in the four prefill variants.
fn config() -> CausalLmConfig {
    CausalLmConfig {
        phases: vec![Phase::Prefill, Phase::Decode],
        buckets: Buckets::causal_lm(&[2, 4], &[8, 80], true),
        slots: SLOTS,
        page_size: PAGE,
        max_kv_len: MAX_KV_LEN,
        candidates: CANDIDATES,
        scratch_pages: SCRATCH_PAGES,
        drafts: 0,
        draft_pool: None,
        state_class: None,
        state_frames: 0,
        state_units: 0,
    }
}

/// `config` of a runner lent a recurrent state: its state blocks of class 1, one frame each.
fn stated(config: CausalLmConfig) -> CausalLmConfig {
    CausalLmConfig {
        state_class: Some(1),
        state_frames: 1,
        state_units: 1,
        ..config
    }
}

/// A runner of [`Tiny`] over graphs that hold no device, with nothing captured, whose generation
/// resolves its calls in the built-in kernels.
fn runner(stateful: bool) -> CausalLmRunner {
    crate::modules::kernels::ensure_base();
    let config = if stateful { stated(config()) } else { config() };
    let graphs = Graphs::meta(
        Arc::new(crate::modules::kernels::generation(0)),
        CausalLmRunner::input_bytes(&config, &Tiny::new(false)).unwrap(),
    );

    let pooled = meta((SLOTS as usize + 1, TABLE_WIDTH), DType::U32);
    let state = stateful.then(|| vec![vec![meta((PAGES, HIDDEN), DType::BF16)]]);

    CausalLmRunner::new(
        Arc::new(Tiny::new(stateful)),
        config,
        graphs,
        None,
        vec![group(PAGES, pooled)],
        state,
    )
    .unwrap()
}

/// A runner with every bucket profiled and captured.
fn captured() -> CausalLmRunner {
    let runner = runner(false);

    runner.graphs().profile_run(&runner).unwrap();
    for bucket in runner.buckets() {
        crate::runner::graphs::tests::warm(&runner, &bucket).unwrap();
    }
    runner
}

/// One row of sampling parameters at `temperature`: no top-k, the whole nucleus.
fn request(temperature: f32) -> [f32; PARAMETER_COLUMNS as usize] {
    let mut row = [0.0; PARAMETER_COLUMNS as usize];
    row[TEMPERATURE as usize] = temperature;
    row[TOP_P as usize] = 1.0;
    row
}

/// The field-major commit table of `rows`, each `(slot, mode, task)`.
fn commit(rows: &[(i64, i64, i64)]) -> Vec<i64> {
    let mut table = vec![0; COMMIT_FIELDS * rows.len()];
    for (row, (slot, mode, task)) in rows.iter().enumerate() {
        table[column::SLOT * rows.len() + row] = *slot;
        table[column::MODE * rows.len() + row] = *mode;
        table[column::TASK * rows.len() + row] = *task;
    }
    table
}

/// The batch of `columns` in `shape`, of the phase of its first call, advancing one request per
/// call from request 100 on.
fn batch(shape: BatchShape, columns: Columns) -> Batch {
    let phase = columns
        .rows
        .calls
        .first()
        .map_or(Phase::Prefill, |call| call.kind);

    Batch {
        id: BatchId(7),
        group: GroupId(0),
        phase,
        kernels: 1,
        schedule: 1,
        revision: 0,
        copy_budget: proto::config::DEFAULT_COPY_BUDGET,
        shape,
        requests: (0..columns.calls() as u64)
            .map(|call| RequestId(100 + call))
            .collect(),
        columns,
        media: Vec::new(),
        new_slots: Vec::new(),
    }
}

/// A decode batch of one row per entry of `slots`, each at its `temperatures` entry: row `r`
/// decodes the token at position `10 + r` of its request, whose draw is at that position of
/// stream `100 + r`.
fn decode(slots: &[i32], temperatures: &[f32]) -> Batch {
    let rows = slots.len();
    let variant = if temperatures.iter().all(|temperature| *temperature == 0.0) {
        Variant::DecodeGreedy
    } else {
        Variant::DecodeSampled
    };

    let columns = Columns {
        rows: Rows {
            calls: (0..rows as u32)
                .map(|row| Row {
                    slot: slots[row as usize] as u32,
                    kind: Phase::Decode,
                    cache_group: 0,
                    rows: row..row + 1,
                })
                .collect(),
            positions: (0..rows as i32).map(|row| 10 + row).collect(),
            cache_positions: (0..rows as i32).map(|row| 10 + row).collect(),
            seq_lens: (0..rows as i32).map(|row| 11 + row).collect(),
            query_offsets: (0..=rows as i32).collect(),
            logits_rows: (0..rows as i32).collect(),
        },
        input_ids: vec![0; rows],
        slots: slots.to_vec(),
        parameters: temperatures
            .iter()
            .flat_map(|temperature| request(*temperature))
            .collect(),
        draws: (0..rows as u64)
            .map(|row| DrawAddress {
                key: 100 + row,
                position: 10 + row,
            })
            .collect(),
        commit: commit(
            &slots
                .iter()
                .enumerate()
                .map(|(row, slot)| (i64::from(*slot), mode::DECODE, row as i64))
                .collect::<Vec<_>>(),
        ),
        page_size: PAGE,
        max_kv_len: MAX_KV_LEN,
        ..Columns::default()
    };

    batch(BatchShape::decode(rows as u32, variant), columns)
}

/// A prefill batch of two calls: slot 2's three tokens, which end its prompt, and slot 4's
/// two, which end none.
fn prefill(variant: Variant) -> Batch {
    let call = |slot: u32, rows: std::ops::Range<u32>| Row {
        slot,
        kind: Phase::Prefill,
        cache_group: 0,
        rows,
    };

    let mut table = commit(&[(2, mode::EXPLICIT, 0), (4, mode::CACHE, -1)]);
    table[column::CACHE_LENGTH * 2..][..2].copy_from_slice(&[3, 2]);
    table[column::LOGICAL * 2] = 3;
    table[column::SAMPLING * 2] = 1;

    let columns = Columns {
        rows: Rows {
            calls: vec![call(2, 0..1), call(4, 1..2)],
            positions: vec![0, 1, 2, 0, 1],
            cache_positions: vec![0, 1, 2, 0, 1],
            seq_lens: vec![3, 2],
            query_offsets: vec![0, 3, 5],
            logits_rows: vec![0, -1],
        },
        input_ids: vec![5, 6, 7, 8, 9],
        slots: vec![2, 4],
        parameters: [request(0.0), request(0.0)].concat(),
        draws: vec![DrawAddress::default(); 2],
        commit: table,
        page_size: PAGE,
        max_kv_len: MAX_KV_LEN,
        ..Columns::default()
    };

    batch(BatchShape::prefill(2, 5, variant), columns)
}

/// The completion `calls_output` names for `batch` served from `bucket`.
fn completion(
    batch: &Batch,
    bucket: &Bucket,
    vocabulary: u32,
    candidates: u32,
    outputs: &[Tensor],
) -> crate::error::Result<Vec<CallOutput>> {
    calls_output(&batch.columns, bucket, vocabulary, candidates, outputs)
}

/// A performed call's output of `tokens`, with no score, and the slot's positions after it.
fn performed(tokens: Vec<u32>, step_index: u32, computed: u32, visible: u32) -> CallOutput {
    CallOutput {
        status: CallStatus::Ok,
        error_code: None,
        error_message: None,
        tokens,
        step_index,
        cache_computed_len: computed,
        cache_visible_len: visible,
        token_logprobs: Vec::new(),
        prompt_logprobs: Vec::new(),
        media_output: None,
        draft_token_ids: Vec::new(),
    }
}

/// The input block `columns::fill` writes for `batch` in `bucket`, over bytes that held
/// something else, with the layout its columns are read by: `mapping` is the cache slot each
/// token writes, and `scratch` the scratch pages each row of a paired forward takes.
fn filled(
    batch: &Batch,
    bucket: &Bucket,
    mapping: &[u32],
    scratch: Option<&[std::ops::Range<u32>]>,
) -> (Layout, Vec<u8>) {
    let layout = Layout::of(config().buckets.iter(), 0, (0, HISTORY, 0)).unwrap();
    let mut block = vec![0xA5_u8; layout.bytes() as usize];

    columns::fill(
        &layout,
        SLOTS,
        VOCABULARY as u32,
        &batch.columns,
        bucket,
        mapping,
        scratch,
        &mut block,
    )
    .unwrap();
    (layout, block)
}

// ---- The rank's device block table ---------------------------------------------------------------

/// The region the test tables' runs lie in: the cache's units.
const UNITS: u8 = 0;

/// The unit the test tables give the attention block at `position` of request slot `slot`:
/// each slot's blocks apart from every other's, none of them the padding unit.
fn unit(slot: u32, position: u32) -> u32 {
    slot * TABLE_WIDTH as u32 + position + 1
}

/// Hands `tables` the `Attach` of the owner of slot `slot`, numbered by its slot, with its
/// `Attached`.
fn attach(tables: &mut BlockTables, slot: u32) {
    let request = Request::Attach {
        owner: OwnerId(u64::from(slot)),
        group: GroupId(0),
    };
    tables
        .map(
            slot,
            storage::runtime::RequestId(0),
            &request,
            &Completion::Attached { slot },
        )
        .unwrap();
}

/// Hands `tables` an `Allocate` of one block per run of `runs` at `at` of `class` for the owner
/// of slot `slot`, with its `Allocated`.
fn allocate(tables: &mut BlockTables, slot: u32, class: u8, at: u32, runs: &[Run]) {
    let request = Request::Allocate {
        owner: OwnerId(u64::from(slot)),
        class,
        at,
        count: runs.len() as u32,
        units: 0,
    };
    let completion = Completion::Allocated {
        runs: runs.to_vec(),
        evicted: vec![],
    };
    tables
        .map(slot, storage::runtime::RequestId(1), &request, &completion)
        .unwrap();
}

/// Applies to `tables` the `Commit` of the block at `at` of `class` of the owner of slot
/// `slot`: the entry becomes read-only.
fn commit_entry(tables: &mut BlockTables, slot: u32, class: u8, at: u32) {
    tables
        .apply(&Request::Commit {
            owner: OwnerId(u64::from(slot)),
            class,
            at,
            key: Key([7; 32]),
            tokens: PAGE as u16,
            after: vec![],
        })
        .unwrap();
}

/// The device block table of a rank on which each of `slots` is attached and holds a
/// writable attention block at every position of a row, in [`unit`].
fn held(slots: &[u32]) -> BlockTables {
    let mut tables = BlockTables::new(GroupId(0), &[UNITS], &[]);
    for &slot in slots {
        attach(&mut tables, slot);
        let runs: Vec<Run> = (0..TABLE_WIDTH as u32)
            .map(|position| (UNITS, unit(slot, position), 1))
            .collect();
        allocate(&mut tables, slot, 0, 0, &runs);
    }
    tables
}

/// The cache slot a token at cache position `position` of slot `slot` writes in [`held`]'s
/// tables.
fn written(slot: u32, position: u32) -> u32 {
    unit(slot, position / PAGE) * PAGE + position % PAGE
}

/// The cache slot each token of `batch` writes through `tables`, of a batch none of whose calls
/// is refused.
fn mapping(batch: &Batch, tables: &BlockTables) -> Vec<u32> {
    let (mapping, refused) = columns::slot_mapping(&batch.columns.rows, tables, PAGE, 1).unwrap();
    assert_eq!(refused, []);
    mapping
}

/// The operators of `bucket`'s launch table, in launch order.
fn operators(runner: &CausalLmRunner, bucket: &Bucket) -> Vec<String> {
    runner
        .graphs()
        .launch_table(bucket)
        .unwrap()
        .into_iter()
        .map(|(operator, _, _)| operator.into_owned())
        .collect()
}

/// How often `operator` is launched in `launches`.
fn count(launches: &[String], operator: &str) -> usize {
    launches
        .iter()
        .filter(|name| name.as_str() == operator)
        .count()
}

// ---- Buckets, the profile run and the capture ---------------------------------------------------

#[test]
fn the_buckets_are_the_config_s_largest_first() {
    let runner = runner(false);
    let buckets = runner.buckets();

    // Two decode sizes in two selections, and one prefill row size over two token sizes in
    // the four prefill variants.
    assert_eq!(buckets.len(), 2 * 2 + 2 * 4);
    assert!(buckets.windows(2).all(|pair| pair[0] > pair[1]));

    assert_eq!(
        buckets.first(),
        Some(&Bucket::prefill(4, 80, Variant::PrefillScored))
    );
    assert_eq!(
        buckets.last(),
        Some(&Bucket::decode(2, Variant::DecodeGreedy))
    );
    assert!(buckets.contains(&Bucket::decode(4, Variant::DecodeSampled)));
    assert!(buckets.contains(&Bucket::prefill(4, 8, Variant::PrefillWrite)));
}

#[test]
fn a_profile_run_states_the_launches_of_every_bucket_and_the_runner_s_memory() {
    let runner = runner(false);
    runner.graphs().profile_run(&runner).unwrap();

    for bucket in runner.buckets() {
        let launches = operators(&runner, &bucket);

        // Every bucket writes and reads the cache once, selects and scores a token per row,
        // and commits once.
        for operator in ["kv_write", "paged_attention", "slot_commit"] {
            assert_eq!(count(&launches, operator), 1, "{operator} in {bucket}");
        }

        // A greedy variant runs the fused greedy sampler; any other shapes and draws.
        let greedy = usize::from(bucket.variant.greedy());
        assert_eq!(count(&launches, "greedy_sample"), greedy, "{bucket}");
        assert_eq!(count(&launches, "logits_shape"), 1 - greedy, "{bucket}");
        assert_eq!(
            count(&launches, "sampling_from_logits"),
            1 - greedy,
            "{bucket}"
        );

        // The chosen tokens are scored once, and a scoring bucket scores its tokens besides,
        // sixty-four to a chunk.
        let chunks = match bucket.variant.scores() {
            true => bucket.tokens.div_ceil(64) as usize,
            false => 0,
        };
        assert_eq!(count(&launches, "log_softmax"), 1 + chunks, "{bucket}");
        assert_eq!(count(&launches, "logprob_gather"), 1 + chunks, "{bucket}");
    }

    // A decode attends as a decode and a prefill as a prefill.
    let phase = |bucket: &Bucket| {
        let table = runner.graphs().launch_table(bucket).unwrap();
        let attention = table
            .iter()
            .find(|(operator, _, _)| *operator == "paged_attention");

        attention.unwrap().1.clone()
    };
    // Heads of eight are the Triton programs': one kernel whose decode and prefill are two
    // modules.
    let (decode, prefill) = (
        phase(&Bucket::decode(4, Variant::DecodeGreedy)),
        phase(&Bucket::prefill(4, 8, Variant::PrefillWrite)),
    );
    assert!(decode.starts_with("paged_attention "), "{decode}");
    assert!(prefill.starts_with("paged_attention "), "{prefill}");
    assert_ne!(decode, prefill);

    let keys = runner.graphs().keys();
    assert!(!keys.is_empty());
    assert!(keys.iter().all(|(_, key)| !key.is_empty()));

    // The region holds the input tensors and the largest forward's activations, and the
    // model's one host value is an FP32 per token of the largest bucket, at whatever offset its
    // alignment gives it.
    let inputs = CausalLmRunner::input_bytes(&config(), &Tiny::new(false)).unwrap();
    assert!(runner.graphs().peak() > inputs + (80 * HIDDEN * 2) as u64);
    assert_eq!(
        runner.graphs().input_peak(),
        4 * 80 + ops::allocator::ALIGNMENT - 1
    );
}

#[test]
fn every_bucket_is_captured_with_its_profile_run_s_launches() {
    let runner = captured();

    let mut ascending = runner.buckets();
    ascending.reverse();
    assert_eq!(runner.graphs().buckets(), ascending);

    // The host value of each capture is the forward's own: one FP32 per token.
    for bucket in runner.buckets() {
        let copies = runner.graphs().input_copies(&bucket).unwrap();
        let bytes: Vec<u64> = copies.iter().map(|(_, _, bytes)| *bytes).collect();

        assert_eq!(bytes, [4 * u64::from(bucket.tokens)], "{bucket}");
    }
}

#[test]
fn the_runner_s_memory_is_a_function_of_its_config() {
    let config = config();

    // Twenty-one columns, none longer than one 256-byte block but the token columns and the
    // commit table of the largest bucket.
    let inputs = CausalLmRunner::input_bytes(&config, &Tiny::new(false)).unwrap();
    assert_eq!(inputs % 256, 0);
    assert!(inputs >= 4 * 320 + 21 * 256 - 4 * 256);

    // The two tables of a row per slot and vocabulary entry dominate the slot state.
    let slots = CausalLmRunner::slot_bytes(&config, &Tiny::new(false)).unwrap();
    let tables = 2 * u64::from(SLOTS) * VOCABULARY as u64 * 4;
    assert!(slots >= tables && slots < tables + 8 * 256);

    let mut wider = config;
    wider.slots = 2 * SLOTS;
    assert!(CausalLmRunner::slot_bytes(&wider, &Tiny::new(false)).unwrap() >= 2 * tables);
}

// ---- The bytes of the input tensors -------------------------------------------------------------

#[test]
fn a_decode_batch_is_padded_with_rows_that_address_nothing() {
    // Three rows in a bucket of four: a greedy row beside two drawn ones.
    // The scheduler numbers request slots from one: the last row runs on the last slot.
    let batch = decode(&[3, 1, SLOTS as i32], &[0.0, 0.7, 1.0]);
    let bucket = Bucket::decode(4, Variant::DecodeSampled);
    let tables = held(&[3, 1, SLOTS]);
    let (layout, block) = filled(&batch, &bucket, &mapping(&batch, &tables), None);

    let u32s = |column, elements| read::<u32>(&layout, &block, column, elements);
    let i32s = |column, elements| read::<i32>(&layout, &block, column, elements);

    // The batch's tokens write the slots their entries name at their cache positions, and
    // the padding token writes none.
    assert_eq!(i32s(Column::Positions, 4), [10, 11, 12, 0]);
    assert_eq!(
        u32s(Column::SlotMapping, 4),
        [written(3, 10), written(1, 11), written(SLOTS, 12), NO_SLOT]
    );
    assert_eq!(u32s(Column::LiveTokens, 1), [3]);

    // The padding row is an empty sequence past the batch's tokens.
    assert_eq!(u32s(Column::SeqLens, 4), [11, 12, 13, 0]);
    assert_eq!(u32s(Column::QueryOffsets, 5), [0, 1, 2, 3, 3]);
    assert_eq!(u32s(Column::LogitsRows, 4), [0, 1, 2, 0]);

    // Request slot `s` owns row `s - 1` of every per-slot buffer. A padding row is no slot
    // to the sampler, and gathers the padding row of the tables, the row past the last slot's.
    assert_eq!(u32s(Column::Slots, 4), [2, 0, 5, NO_SLOT]);
    assert_eq!(u32s(Column::TableRows, 4), [2, 0, 5, SLOTS]);
    assert_eq!(u32s(Column::SlotRows, 4), [2, 0, 5, SLOTS]);
    assert_eq!(u32s(Column::CallSlots, 4), [2, 0, 5, SLOTS]);

    // A greedy row in a drawing bucket draws from its one largest candidate.
    let parameters = read::<f32>(&layout, &block, Column::Parameters, 4 * 8);
    let row = |row: usize| &parameters[row * 8..(row + 1) * 8];
    assert_eq!(row(0)[TOP_K as usize], 1.0);
    assert_eq!(row(1)[TEMPERATURE as usize], 0.7);
    assert_eq!(row(1)[TOP_K as usize], 0.0);
    assert_eq!(row(3), [0.0; 8]);

    // Each row's draw is its request's stream at the position it samples.
    let draws = read::<f32>(&layout, &block, Column::Draws, 4);
    let expected: Vec<f32> = (0..3)
        .map(|row| sampling_uniform(100 + row, 10 + row, 0, 0))
        .collect();
    assert_eq!(draws[..3], expected);
    assert_eq!(draws[3], 0.0);

    // No row adjusts its logits.
    assert_eq!(u32s(Column::Adjustments, 8), [0, NO_SLOT].repeat(4));

    // The commit table holds the batch's calls and an inert row past them.
    let table = i32s(Column::Commit, COMMIT_FIELDS * 4);
    assert_eq!(table[column::SLOT * 4..][..4], [2, 0, 5, -1]);
    assert_eq!(table[column::TASK * 4..][..4], [0, 1, 2, -1]);
    assert_eq!(i32s(Column::Valid, 4), [1; 4]);
    assert_eq!(i32s(Column::Active, 4), [1; 4]);
    assert_eq!(i32s(Column::Points, 4), [0; 4]);
    assert_eq!(read::<u8>(&layout, &block, Column::Continuation, 4), [0; 4]);
}

#[test]
fn a_prefill_batch_is_padded_with_tokens_no_row_holds() {
    let mut batch = prefill(Variant::PrefillScored);
    batch.columns.targets = vec![6, 7, -1, 9, -1];
    let bucket = Bucket::prefill(4, 8, Variant::PrefillScored);
    let (layout, block) = filled(&batch, &bucket, &mapping(&batch, &held(&[2, 4])), None);

    let u32s = |column, elements| read::<u32>(&layout, &block, column, elements);

    assert_eq!(u32s(Column::InputIds, 8), [5, 6, 7, 8, 9, 0, 0, 0]);
    assert_eq!(
        u32s(Column::SlotMapping, 8),
        [
            written(2, 0),
            written(2, 1),
            written(2, 2),
            written(4, 0),
            written(4, 1),
            NO_SLOT,
            NO_SLOT,
            NO_SLOT
        ]
    );
    assert_eq!(
        u32s(Column::Targets, 8),
        [6, 7, NO_SLOT, 9, NO_SLOT, NO_SLOT, NO_SLOT, NO_SLOT]
    );
    assert_eq!(u32s(Column::LiveTokens, 1), [5]);

    // The query offsets end at the batch's own tokens: the padding lies in no row's span.
    assert_eq!(u32s(Column::SeqLens, 4), [3, 2, 0, 0]);
    assert_eq!(u32s(Column::QueryOffsets, 5), [0, 3, 5, 5, 5]);

    // The row that ends its prompt reads the last token of its span; a row that samples
    // nothing, and a padding row, read a hidden row whose sample is discarded.
    assert_eq!(u32s(Column::LogitsRows, 4), [2, 0, 0, 0]);

    assert_eq!(u32s(Column::Slots, 4), [1, 3, NO_SLOT, NO_SLOT]);
    assert_eq!(u32s(Column::TableRows, 4), [1, 3, SLOTS, SLOTS]);
    assert_eq!(u32s(Column::CallSlots, 4), [1, 3, SLOTS, SLOTS]);

    let table = read::<i32>(&layout, &block, Column::Commit, COMMIT_FIELDS * 4);
    assert_eq!(table[column::SLOT * 4..][..4], [1, 3, -1, -1]);
    assert_eq!(table[column::TASK * 4..][..4], [0, -1, -1, -1]);
    assert_eq!(table[column::CACHE_LENGTH * 4..][..4], [3, 2, 0, 0]);
}

#[test]
fn a_row_s_adjustments_are_its_bias_flag_and_its_ban_mask() {
    let mut batch = decode(&[1, 2], &[0.0, 0.0]);
    batch.columns.biased = vec![true, false];
    batch.columns.banned = vec![Vec::new(), vec![3, 40]];
    let (layout, block) = filled(&batch, &Bucket::decode(2, Variant::DecodeGreedy), &[], None);

    // The second row is the first that bans, so its mask is mask zero.
    assert_eq!(
        read::<u32>(&layout, &block, Column::Adjustments, 4),
        [1, NO_SLOT, 0, 0]
    );
}

#[test]
fn the_idle_inputs_of_every_bucket_write_and_commit_nothing() {
    let runner = runner(false);
    let layout = Layout::of(config().buckets.iter(), 0, (0, HISTORY, 0)).unwrap();

    for bucket in runner.buckets() {
        let (rows, tokens) = (bucket.rows as usize, bucket.tokens as usize);
        let mut block = vec![0xA5_u8; layout.bytes() as usize];
        runner.idle_inputs(&bucket, &mut block).unwrap();

        // No token writes a cache slot and no row has a key, a slot or a request's pages.
        assert_eq!(
            read::<u32>(&layout, &block, Column::SlotMapping, tokens),
            vec![NO_SLOT; tokens]
        );
        assert_eq!(
            read::<u32>(&layout, &block, Column::SeqLens, rows),
            vec![0; rows]
        );
        assert_eq!(
            read::<u32>(&layout, &block, Column::Slots, rows),
            vec![NO_SLOT; rows]
        );
        assert_eq!(
            read::<u32>(&layout, &block, Column::TableRows, rows),
            vec![SLOTS; rows]
        );

        // The step is a full batch of the bucket: every token lies in a row's span.
        let offsets = read::<u32>(&layout, &block, Column::QueryOffsets, rows + 1);
        assert_eq!((offsets[0], offsets[rows]), (0, bucket.tokens));
        assert_eq!(
            read::<u32>(&layout, &block, Column::LiveTokens, 1),
            [bucket.tokens]
        );

        // Every row of the commit table is inert.
        let capacity = layout.rows();
        let table = read::<i32>(&layout, &block, Column::Commit, COMMIT_FIELDS * capacity);
        assert_eq!(
            table[column::SLOT * capacity..][..capacity],
            vec![-1; capacity]
        );
        assert_eq!(
            table[column::TASK * capacity..][..capacity],
            vec![-1; capacity]
        );
    }

    // A bucket the runner does not state has no idle step.
    let unstated = Bucket::decode(3, Variant::DecodeGreedy);
    assert!(runner.idle_inputs(&unstated, &mut []).is_err());
    assert!(runner.forward(&unstated).is_err());
}

// ---- The cache slots a batch writes ----------------------------------------------------------

/// A prefill of `cache_positions` on slot 2: one call of one row whose tokens are an image's
/// rows, which share one rotary position.
fn chunk(cache_positions: &[i32]) -> Batch {
    let tokens = cache_positions.len();
    let mut batch = prefill(Variant::PrefillWrite);

    batch.columns.rows = Rows {
        calls: vec![Row {
            slot: 2,
            kind: Phase::Prefill,
            cache_group: 0,
            rows: 0..1,
        }],
        positions: vec![3; tokens],
        cache_positions: cache_positions.to_vec(),
        seq_lens: vec![cache_positions.iter().max().map_or(0, |last| last + 1)],
        query_offsets: vec![0, tokens as i32],
        logits_rows: vec![-1],
    };
    batch.columns.input_ids = vec![5; tokens];
    batch.columns.slots = vec![2];
    batch.columns.parameters = request(0.0).to_vec();
    batch.columns.draws = vec![DrawAddress::default()];
    batch.columns.commit = commit(&[(2, mode::CACHE, -1)]);
    batch.requests.truncate(1);
    batch.shape = BatchShape::prefill(1, tokens as u32, Variant::PrefillWrite);
    batch
}

/// The cache slots the runner wrote into its input block for the step it prepared last.
fn prepared_mapping(runner: &CausalLmRunner, tokens: usize) -> Vec<u32> {
    read::<u32>(&runner.layout, &runner.inputs, Column::SlotMapping, tokens)
}

#[test]
fn a_token_writes_the_cache_slot_its_entry_names_at_its_cache_position() {
    let mut runner = captured();

    // Slot 2's blocks at positions 0 and 1 are units 9 and 4: a token's slot is the unit of
    // the block its cache position lies in, whatever its rotary position, and a token at a
    // negative position writes nothing.
    let mut tables = held(&[]);
    attach(&mut tables, 2);
    allocate(&mut tables, 2, 0, 0, &[(UNITS, 9, 1), (UNITS, 4, 1)]);

    let batch = chunk(&[14, 15, 16, -1, 17]);
    let bucket = runner.prepare_inputs(&batch, &tables).unwrap();
    assert_eq!(bucket, Bucket::prefill(4, 8, Variant::PrefillWrite));
    assert_eq!(
        prepared_mapping(&runner, 8),
        [
            9 * PAGE + 14,
            9 * PAGE + 15,
            4 * PAGE,
            NO_SLOT,
            4 * PAGE + 1,
            NO_SLOT,
            NO_SLOT,
            NO_SLOT
        ]
    );
}

#[test]
fn a_token_whose_entry_is_read_only_or_missing_writes_nothing_and_fails_its_call() {
    let mut runner = captured();
    let batch = prefill(Variant::PrefillGreedy);

    // Slot 4's first block was committed: it is read-only, and the call that writes into it
    // is refused while slot 2's call writes its tokens.
    let mut tables = held(&[2, 4]);
    commit_entry(&mut tables, 4, 0, 0);
    let (mapping, refused) = columns::slot_mapping(&batch.columns.rows, &tables, PAGE, 1).unwrap();
    assert_eq!(
        mapping,
        [
            written(2, 0),
            written(2, 1),
            written(2, 2),
            NO_SLOT,
            NO_SLOT
        ]
    );
    assert_eq!(refused.len(), 1);
    let (call, reason) = &refused[0];
    assert_eq!(*call, 1);
    assert!(
        reason.contains("slot 4") && reason.contains("read-only"),
        "{reason}"
    );

    // A preparation reports no call, so it refuses the batch, naming the entry.
    let message = runner
        .prepare_inputs(&batch, &tables)
        .unwrap_err()
        .to_string();
    assert!(message.contains("read-only"), "{message}");

    // A slot whose table holds no entry at a position its call writes is refused alike.
    let missing = held(&[2]);
    let (mapping, refused) = columns::slot_mapping(&batch.columns.rows, &missing, PAGE, 1).unwrap();
    assert_eq!(mapping[3..], [NO_SLOT, NO_SLOT]);
    assert!(refused[0].1.contains("holds no entry"), "{}", refused[0].1);
    let message = runner
        .prepare_inputs(&batch, &missing)
        .unwrap_err()
        .to_string();
    assert!(message.contains("holds no entry"), "{message}");

    // A served step fails the refused call alone, as an invariant violation, which the
    // control plane's scheduling of a row outside its writable entries is.
    let outputs = vec![
        tensor(&[11_u32, 22, 0, 0], 4),
        tensor(&[-0.5_f32, -2.0, 0.0, 0.0], 4),
        tensor(&[1_i32, 1, 0, 0], 4),
        tensor(&[3_i32, 2, 0, 0], 4),
        tensor(&[1_i32, 0, 0, 0], 4),
    ];
    let bucket = Bucket::prefill(4, 8, Variant::PrefillGreedy);
    let mut calls = completion(&batch, &bucket, 64, 0, &outputs).unwrap();
    refuse(&mut calls, &refused);

    assert_eq!(calls[0].status, CallStatus::Ok);
    assert_eq!(calls[0].tokens, [11]);
    assert_eq!(calls[1].status, CallStatus::Error);
    assert_eq!(calls[1].error_code, Some(ErrorCode::InvariantViolation));
    assert_eq!(calls[1].cache_computed_len, 0);
    let output = BatchOutput {
        calls,
        ..BatchOutput::default()
    };
    output.check(&batch).unwrap();
}

#[test]
fn a_call_writes_only_the_attention_groups_the_runner_is_lent() {
    let mut runner = captured();
    let mut batch = prefill(Variant::PrefillGreedy);
    batch.columns.rows.calls[1].cache_group = 1;

    let message = runner
        .prepare_inputs(&batch, &held(&[2, 4]))
        .unwrap_err()
        .to_string();
    assert!(message.contains("cache group 1"), "{message}");
}

// ---- The choice of a bucket and the refusals ----------------------------------------------------

#[test]
fn a_step_runs_the_smallest_captured_bucket_that_holds_it() {
    let mut runner = captured();
    let tables = held(&[1, 2, 3]);

    let small = runner
        .prepare_inputs(&decode(&[1, 2], &[0.0, 0.0]), &tables)
        .unwrap();
    assert_eq!(small, Bucket::decode(2, Variant::DecodeGreedy));

    let wide = runner
        .prepare_inputs(&decode(&[1, 2, 3], &[0.0, 0.5, 0.0]), &tables)
        .unwrap();
    assert_eq!(wide, Bucket::decode(4, Variant::DecodeSampled));

    let prompt = runner
        .prepare_inputs(&prefill(Variant::PrefillGreedy), &held(&[2, 4]))
        .unwrap();
    assert_eq!(prompt, Bucket::prefill(4, 8, Variant::PrefillGreedy));
}

#[test]
fn the_last_request_slot_serves_and_gathers_its_own_rows() {
    let mut runner = captured();
    let tables = held(&[SLOTS]);

    // Every per-slot buffer holds rows `0..SLOTS` for the slots `1..=SLOTS`: the last slot's
    // batch is prepared, and starts its request on the last row.
    let mut batch = decode(&[SLOTS as i32], &[0.0]);
    batch.new_slots = vec![NewSlot {
        slot: SLOTS,
        history: vec![3, 3],
        bias: vec![(3, 1.5)],
        allowed: None,
        context: vec![0, 0],
    }];
    runner.prepare_inputs(&batch, &tables).unwrap();

    // The slot's writes are made, and the step reaches the replay graphs with no device
    // refuse.
    let refused = runner.execute(&batch, &tables).unwrap_err();
    assert!(matches!(refused, Error::State(_)), "{refused}");

    // Its rows gather row `SLOTS - 1` of the page tables and of the slot state, and its call
    // commits into that row; the padding row is the one after it.
    let bucket = Bucket::decode(2, Variant::DecodeGreedy);
    let (layout, block) = filled(&batch, &bucket, &mapping(&batch, &tables), None);
    let u32s = |column| read::<u32>(&layout, &block, column, 2);

    assert_eq!(u32s(Column::Slots), [SLOTS - 1, NO_SLOT]);
    assert_eq!(u32s(Column::TableRows), [SLOTS - 1, SLOTS]);
    assert_eq!(u32s(Column::SlotRows), [SLOTS - 1, SLOTS]);
    assert_eq!(u32s(Column::CallSlots), [SLOTS - 1, SLOTS]);
    assert_eq!(u32s(Column::SlotMapping), [written(SLOTS, 10), NO_SLOT]);

    let table = read::<i32>(&layout, &block, Column::Commit, COMMIT_FIELDS * 4);
    assert_eq!(table[column::SLOT * 4..][..2], [SLOTS as i32 - 1, -1]);
}

#[test]
fn a_batch_no_bucket_holds_is_refused_by_its_shape_and_the_bound() {
    let mut runner = captured();

    let refused = runner
        .prepare_inputs(
            &decode(&[5, 1, 2, 3, 4], &[0.0; 5]),
            &held(&[1, 2, 3, 4, 5]),
        )
        .unwrap_err();
    let message = refused.to_string();

    assert!(matches!(refused, Error::Invalid(_)), "{message}");
    assert!(
        message.contains("decode_greedy/5 rows/5 tokens"),
        "{message}"
    );
    assert!(message.contains("4 rows and 80 tokens"), "{message}");
}

#[test]
fn a_bucket_that_is_not_captured_serves_nothing() {
    let mut runner = runner(false);

    let refused = runner
        .prepare_inputs(&decode(&[1, 2], &[0.0, 0.0]), &held(&[1, 2]))
        .unwrap_err();
    assert!(matches!(refused, Error::State(_)), "{refused}");
}

#[test]
fn a_drawn_row_in_a_greedy_bucket_is_refused_by_the_row() {
    let mut runner = captured();

    // The batch states a greedy shape and its second row states a temperature.
    let mut batch = decode(&[1, 2], &[0.0, 0.0]);
    batch.columns.parameters[PARAMETER_COLUMNS as usize + TEMPERATURE as usize] = 0.8;

    let message = runner
        .prepare_inputs(&batch, &held(&[1, 2]))
        .unwrap_err()
        .to_string();
    assert!(message.contains("row 1"), "{message}");
    assert!(message.contains("temperature 0.8"), "{message}");
}

/// A request that draws states its temperature on every chunk of its prompt, and only the chunk
/// that ends the prompt keeps a token. The chunks before it are served by the greedy buckets the
/// scheduler gives a batch whose kept tokens are all greedy: alone, a write; beside a greedy
/// prompt ending, a greedy prefill. Its last chunk takes a drawing bucket, which a greedy one
/// still refuses.
#[test]
fn a_drawing_request_s_prompt_chunks_are_served_and_only_its_last_one_draws() {
    let mut runner = captured();
    let tables = held(&[2, 4]);
    let drawing = |batch: &mut Batch, row: usize| {
        batch.columns.parameters[row * PARAMETER_COLUMNS as usize + TEMPERATURE as usize] = 1.0;
    };

    // Slot 4's chunk, which ends no prompt, with slot 2's chunk that ends none either: a write.
    let mut alone = prefill(Variant::PrefillWrite);
    alone.columns.rows.logits_rows = vec![-1, -1];
    alone.columns.commit = commit(&[(2, mode::CACHE, -1), (4, mode::CACHE, -1)]);
    alone.columns.commit[column::CACHE_LENGTH * 2..][..2].copy_from_slice(&[3, 2]);
    drawing(&mut alone, 1);
    assert_eq!(
        runner.prepare_inputs(&alone, &tables).unwrap().variant,
        Variant::PrefillWrite
    );

    // The same chunk beside slot 2's greedy prompt ending: a greedy prefill.
    let mut beside = prefill(Variant::PrefillGreedy);
    drawing(&mut beside, 1);
    assert_eq!(
        runner.prepare_inputs(&beside, &tables).unwrap(),
        Bucket::prefill(4, 8, Variant::PrefillGreedy)
    );

    // A chunk that ends a drawing request's prompt keeps its drawn token: a drawing prefill
    // serves it, and a greedy one refuses it by its row.
    let mut ending = prefill(Variant::PrefillOutput);
    drawing(&mut ending, 0);
    drawing(&mut ending, 1);
    assert_eq!(
        runner.prepare_inputs(&ending, &tables).unwrap(),
        Bucket::prefill(4, 8, Variant::PrefillOutput)
    );

    ending.shape.variant = Variant::PrefillGreedy;
    let message = runner
        .prepare_inputs(&ending, &tables)
        .unwrap_err()
        .to_string();
    assert!(message.contains("row 0"), "{message}");
    assert!(message.contains("temperature 1"), "{message}");
}

#[test]
fn a_batch_the_runner_s_graphs_were_not_captured_for_is_refused() {
    let mut runner = captured();
    let tables = held(&[1, 2, SLOTS]);

    // Another page size than the cache's.
    let mut paged = decode(&[1, 2], &[0.0, 0.0]);
    paged.columns.page_size = 2 * PAGE;
    assert!(matches!(
        runner.prepare_inputs(&paged, &tables),
        Err(Error::Invalid(_))
    ));

    // A row on a slot the runner holds no state for, whose table holds nothing either.
    let slotted = decode(&[1, SLOTS as i32 + 1], &[0.0, 0.0]);
    let message = runner
        .prepare_inputs(&slotted, &tables)
        .unwrap_err()
        .to_string();
    assert!(message.contains("slot 7"), "{message}");

    // Slot zero is no request slot: the scheduler numbers them from one.
    let zeroth = decode(&[0, 1], &[0.0, 0.0]);
    let message = runner
        .prepare_inputs(&zeroth, &tables)
        .unwrap_err()
        .to_string();
    assert!(message.contains("slot 0"), "{message}");

    // A verification, which a runner whose config states no drafts serves none of.
    let mut verified = decode(&[1, 2], &[0.0, 0.0]);
    verified.columns.rows.calls[0].kind = Phase::Verify;
    assert!(matches!(
        runner.prepare_inputs(&verified, &tables),
        Err(Error::Unsupported(_))
    ));

    // Columns that are not the batch's rows.
    let mut short = decode(&[1, 2], &[0.0, 0.0]);
    short.columns.slots.pop();
    assert!(matches!(
        runner.prepare_inputs(&short, &tables),
        Err(Error::Invalid(_))
    ));
}

use self::cache_tests::{
    cache_config, config_over, deliver, entry, holding, host_groups, member, over, reshaped,
    served, serving_worker, state_shape, tensor,
};
use self::spec_tests::{DRAFTS, speculating};
use service::lock;
mod cache_tests;
mod spec_tests;
