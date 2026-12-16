//! `Graphs` without a device: profile runs, captures that record a meta forward, the inputs a
//! replay prepares, bucket choice and the generation state machine with its switch bucket by
//! bucket, over a small causal language model of `nn` modules on meta weights.

use std::borrow::Cow;
use std::cell::{Cell, RefCell};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};

use crate::batch::{BatchId, BatchOutput, Columns, ScheduleOutput, Shape as BatchShape};
use ops::gemm::WeightOrder;
use ops::{ExpertExchange, ForwardBatch};

use crate::storage::pool::Blocks;
use crate::storage::pool::View;
use ops::fill;
use ops::{Generation, Image};
use tensor::{DType, Device, Tensor};

use storage::runtime::GroupId;

use super::{FirstUses, Graphs, Prepared};
use crate::error::{Error, Result};
use crate::runner::buckets::Bucket;
use crate::runner::{Forward, Runner};
use crate::storage::pool::PageTable;
use testkit::serving::unlaunched_kernel;

const VOCABULARY: usize = 32;
const HIDDEN: usize = 16;
/// The rows of the largest bucket.
const ROWS: usize = 4;

/// The bytes of one column of the runner's input tensors, and the offsets of its five columns.
const COLUMN: u64 = 256;
const IDS: u64 = 0;
const POSITIONS: u64 = COLUMN;
const LENGTHS: u64 = 3 * COLUMN;
const OFFSETS: u64 = 4 * COLUMN;
const INPUTS: u64 = 5 * COLUMN;

/// The module path of the test model's routed layer, whose expert load a context may lend.
const ROUTED: &str = "model.decoder.experts";

/// A meta weight: a shape and an element type at an address nothing reads.
/// The packages the tests' forwards resolve the base's operators in: the tree's built-in
/// packages, instantiated once for every test of the process.
pub(crate) fn packages() -> Arc<dyn ops::Packages> {
    static TREE: std::sync::OnceLock<Arc<dyn ops::Packages>> = std::sync::OnceLock::new();
    Arc::clone(TREE.get_or_init(|| {
        let builtins = registry::tree_builtins().expect("the tree's built-in packages build");
        crate::packages(builtins, None).expect("the built-in packages instantiate")
    }))
}

/// The tests' normalization: `x` scaled by `gain`, one `elementwise_binary` launch, whose
/// weight a model regains.
/// Dense projection `x · weightᵀ` through `ops::gemm::Gemm` for graph unit tests.
fn linear(x: &Tensor, weight: &Tensor, order: WeightOrder) -> ops::Result<Tensor> {
    let out = ops::empty((x.dims()[0], weight.dims()[0]), x.dtype())?;
    ops::call::<ops::gemm::Gemm>(ops::gemm::Args {
        input: ops::operand(x)?,
        weight: ops::operand(weight)?,
        bias: None,
        out: ops::operand(&out)?,
        alpha: 1.0,
        order,
    })?;
    Ok(out)
}

pub(crate) fn scaled(x: &Tensor, gain: &Tensor) -> ops::Result<Tensor> {
    Ok(x.broadcast_mul(gain)?)
}

/// The tests' embedding: the rows of `table` the ids name, one `index` launch.
pub(crate) fn embedded(ids: &Tensor, table: &Tensor) -> ops::Result<Tensor> {
    Ok(table.index_select(ids, 0)?)
}

fn weight(address: u64, dims: &[usize]) -> Tensor {
    ops::meta_at(address, dims, DType::BF16).unwrap()
}

/// A causal language model of three `nn` operators and one host value.
struct Tiny {
    table: Tensor,
    gain: Tensor,
    /// A gain of the same shape at another address: what a model loaded again reads where a
    /// table of its own lies elsewhere.
    regained: Tensor,
    head: Tensor,
    /// Whether the decoder normalizes twice: another launch table for the same bucket.
    deep: AtomicBool,
    /// Whether the decoder normalizes with `regained`: the same launch table, another
    /// operand.
    regain: AtomicBool,
    /// What the routed layer reads where its context lends no expert load.
    uncounted: Tensor,
}

impl Tiny {
    fn new() -> Self {
        Self {
            uncounted: ops::meta_at(0x6_0000, &[HIDDEN], DType::I64).unwrap(),
            table: weight(0x1_0000, &[VOCABULARY, HIDDEN]),
            gain: weight(0x2_0000, &[HIDDEN]),
            regained: weight(0x4_0000, &[HIDDEN]),
            head: weight(0x3_0000, &[VOCABULARY, HIDDEN]),
            deep: AtomicBool::new(false),
            regain: AtomicBool::new(false),
        }
    }
}

/// An appended context the test model attends over none of: one layer of one head of 8 BF16
/// elements, over an arena of no device.
fn unread() -> Blocks {
    use crate::storage::context::{ContextLayout, StateField};

    let field = |name: &str| StateField {
        name: name.to_owned(),
        dtype: DType::BF16,
        dims: vec![1, 8],
    };
    let keys =
        ContextLayout::appended_planes("kv", (0, 0), 1, vec![field("keys"), field("values")]);
    let arena =
        crate::storage::pool::meta_arena(&[keys], (16, DType::BF16), (1, 1), Default::default())
            .unwrap();
    arena.blocks(0).unwrap()
}

impl Tiny {
    fn embed_input_ids(&self, ids: &Tensor) -> ops::Result<Tensor> {
        embedded(ids, &self.table)
    }

    fn forward(
        &self,
        batch: &ForwardBatch,
        _pages: &Blocks,
        _state: Option<&View>,
        _exchange: Option<&ExpertExchange>,
        hidden: &Tensor,
    ) -> ops::Result<Tensor> {
        // A host value whose shape follows from the bucket and whose value is the step's:
        // one FP32 per token, moved to the device of the rows it meets.
        let bound = vec![batch.max_kv_len as f32; batch.tokens()];
        let bound = Tensor::from_vec(bound, (batch.tokens(), 1), &Device::Cpu)?
            .to_device(hidden.device())?
            .to_dtype(hidden.dtype())?;

        let shifted = hidden.broadcast_add(&bound)?;
        let gain = match self.regain.load(Ordering::Relaxed) {
            true => &self.regained,
            false => &self.gain,
        };
        let normed = scaled(&shifted, gain)?;
        // A routed layer adds its routes into the counters its context lends, or into none:
        // the same launches, of which the counters are an operand.
        let counters = ops::moe::layer_load(ROUTED).unwrap_or_else(|| self.uncounted.clone());
        let normed = normed.broadcast_add(&counters.to_dtype(normed.dtype())?)?;
        if self.deep.load(Ordering::Relaxed) {
            return scaled(&normed, &self.gain);
        }
        Ok(normed)
    }

    fn compute_logits(&self, hidden: &Tensor) -> ops::Result<Tensor> {
        linear(hidden, &self.head, WeightOrder::NxK)
    }
}

/// A runner of [`Tiny`]: decode buckets of four and of two rows over five input columns.
struct TinyRunner {
    model: Arc<Tiny>,
    functions: Vec<String>,
    graphs: Graphs,
    /// The key bound of the step being prepared: the plain value the model's host value holds.
    bound: Cell<u32>,
    /// The native kernels whose first use the runner's captures planned, as the capture thread
    /// of its device records them.
    used: RefCell<FirstUses>,
    /// Buckets reported by [`Forward::buckets`].
    buckets: Vec<Bucket>,
}

impl TinyRunner {
    fn new(kernels: Arc<Generation>) -> Self {
        Self {
            model: Arc::new(Tiny::new()),
            functions: vec!["decode".to_owned()],
            graphs: Graphs::meta(kernels, INPUTS),
            bound: Cell::new(16),
            used: RefCell::new(FirstUses::new()),
            buckets: vec![Bucket::decode(ROWS as u32, true), Bucket::decode(2, true)],
        }
    }

    /// The first `elements` elements of the input column at `offset`.
    fn column(&self, offset: u64, elements: usize, dtype: DType) -> Result<Tensor> {
        self.graphs.input(offset, elements, dtype)
    }
}

impl Forward for TinyRunner {
    fn buckets(&self) -> Vec<Bucket> {
        self.buckets.clone()
    }

    fn forward(&self, bucket: &Bucket) -> Result<Vec<Tensor>> {
        let rows = bucket.rows as usize;
        let batch = ForwardBatch {
            token_ids: None,
            token_history: None,
            positions: self.column(POSITIONS, rows, DType::I32)?,
            seq_lens: self.column(LENGTHS, rows, DType::U32)?,
            query_offsets: self.column(OFFSETS, rows + 1, DType::U32)?,
            queries: ops::spans(&self.column(OFFSETS, rows + 1, DType::U32)?)?,
            logits_rows: self.column(IDS, rows, DType::U32)?,
            decode: true,
            page_size: 16,
            num_tokens: bucket.tokens,
            max_kv_len: self.bound.get(),
            content: None,
            live_tokens: None,
            state_offsets: None,
            state_lens: None,
            state_pages: None,
            checkpoints: None,
            checkpoint_pages: None,
            token_pages: None,
            parents: None,
            draws: None,
            following: None,
            draft: None,
            draft_rows: None,
        };
        batch.check()?;

        let ids = self.column(IDS, rows, DType::U32)?;
        let hidden = self.model.embed_input_ids(&ids)?;
        let hidden = self.model.forward(&batch, &unread(), None, None, &hidden)?;
        Ok(vec![self.model.compute_logits(&hidden)?])
    }

    fn idle_inputs(&self, _bucket: &Bucket, columns: &mut [u8]) -> Result<()> {
        columns.fill(0);
        Ok(())
    }

    fn graphs(&self) -> &Graphs {
        &self.graphs
    }

    fn packages(&self) -> std::sync::Arc<dyn ops::Packages> {
        packages()
    }
}

impl Runner for TinyRunner {
    fn functions(&self) -> &[String] {
        &self.functions
    }

    fn capturer(&self, graphs: Graphs) -> Result<Box<dyn Forward>> {
        Ok(Box::new(Self {
            model: Arc::clone(&self.model),
            functions: self.functions.clone(),
            graphs,
            bound: Cell::new(16),
            used: RefCell::new(FirstUses::new()),
            buckets: self.buckets.clone(),
        }))
    }

    fn prepare_inputs(&mut self, batch: &ScheduleOutput, _tables: &PageTable) -> Result<Bucket> {
        let bucket = self
            .graphs
            .select(|bucket| bucket.holds(&batch.shape))
            .ok_or_else(|| Error::Invalid(format!("no bucket holds {}", batch.shape)))?;

        self.bound.set(batch.columns.max_kv_len);
        self.graphs.prepare_inputs(&*self, &bucket, |columns| {
            for (index, id) in batch.columns.input_ids.iter().enumerate() {
                let at = IDS as usize + 4 * index;
                columns[at..at + 4].copy_from_slice(&id.to_ne_bytes());
            }
            Ok(())
        })?;
        Ok(bucket)
    }

    fn execute(
        &mut self,
        _batch: &ScheduleOutput,
        _tables: &PageTable,
    ) -> Result<platform::Event<platform::Completed, BatchOutput>> {
        Err(Error::State("a runner with no device executes nothing"))
    }
}

/// A decode batch of `ids`, whose model reads keys up to `bound`.
fn batch(ids: &[i32], bound: u32) -> ScheduleOutput {
    ScheduleOutput {
        id: BatchId(1),
        group: GroupId(0),
        function: Cow::Borrowed("decode"),
        kernels: 1,
        schedule: 1,
        revision: 0,
        copy_budget: 0,
        shape: BatchShape::decode(ids.len() as u32, true),
        requests: Vec::new(),
        columns: Columns {
            input_ids: ids.to_vec(),
            max_kv_len: bound,
            ..Columns::default()
        },
        media: Vec::new(),
        new_slots: Vec::new(),
    }
}

/// The device block table of a rank whose requests hold nothing.
fn tables() -> PageTable {
    PageTable::new(GroupId(0), &[], &[])
}

/// The modules the launch entries `keys` name, of `operator` alone when one is named, each
/// loaded as `kernel`: an entry is the path its call resolved to, its kernel's identity and the
/// key of every module its launch reached (`ops::call`).
pub(crate) fn modules(
    keys: &std::collections::BTreeSet<ops::LaunchRecord>,
    operator: Option<&str>,
    kernel: &Arc<Image>,
) -> Vec<(builder::Key, Arc<Image>)> {
    keys.iter()
        .filter(|record| operator.is_none_or(|operator| record.operator.as_ref() == operator))
        .flat_map(|record| record.key.module_keys.iter())
        .map(|key| (key.clone(), Arc::clone(kernel)))
        .collect()
}

/// Generation `number` holding one kernel for every module a profile run of the runner names.
fn generation_of(runner: &TinyRunner, number: u64) -> Arc<Generation> {
    let kernel = unlaunched_kernel();

    Arc::new(
        crate::modules::kernels::meta_generation(number).with_modules(modules(
            &runner.graphs.keys(),
            None,
            &kernel,
        )),
    )
}

/// The generation after `serving` in which every module a call of `operator` by `runner`
/// reaches is another one.
fn replacing(
    runner: &TinyRunner,
    serving: &Generation,
    number: u64,
    operator: &str,
) -> Arc<Generation> {
    let kernel = unlaunched_kernel();
    let replaced = modules(&runner.graphs.keys(), Some(operator), &kernel);

    Arc::new(serving.next(number).with_modules(replaced))
}

/// What the worker's capture thread does for `runner`'s buckets of generation `kernels` beside
/// `serving` (`None` at warm-up): each is examined over a capture instance of the runner's
/// forward (a warm-up's are captured unexamined, their launches the profile run's), captured when
/// it needs it, planned first when it launches a native kernel no earlier planning of the
/// runner ran, and installed in the runner's graphs. Returns, for each bucket, whether it was
/// captured, and whether a planning walk preceded the capture.
fn captured_beside(
    background: &platform::Background,
    runner: &TinyRunner,
    buckets: &[Bucket],
    serving: Option<&Generation>,
    kernels: &Arc<Generation>,
) -> Vec<(bool, bool)> {
    let instance = runner.capturer(runner.graphs.beside().unwrap()).unwrap();

    let mut examined = Vec::new();
    for bucket in buckets {
        let held = serving.and_then(|_| runner.graphs.served_launches(bucket));
        let capture = serving.is_none()
            || instance
                .graphs()
                .examine(&*instance, bucket, held.as_ref(), serving, kernels)
                .unwrap();
        let first = match capture {
            true => instance
                .graphs()
                .first_uses(bucket, serving, kernels, &runner.used.borrow())
                .unwrap(),
            false => Vec::new(),
        };
        let plan = !first.is_empty();
        for kernel in &first {
            runner
                .used
                .borrow_mut()
                .insert(Arc::as_ptr(kernel) as usize, Arc::downgrade(kernel));
        }
        let graph = capture.then(|| {
            instance
                .graphs()
                .capture(background, &*instance, bucket, kernels)
                .unwrap()
        });

        runner
            .graphs
            .install(bucket, kernels.number(), graph)
            .unwrap();
        examined.push((capture, plan));
    }
    examined
}

/// A runner serving generation 1 with both buckets captured, and that generation.
fn captured(background: &platform::Background) -> (TinyRunner, Arc<Generation>) {
    // The keys come from a profile run, which needs no kernel: the first runner states them and
    // the second serves a generation that holds them.
    let profiled = TinyRunner::new(Arc::new(crate::modules::kernels::meta_generation(0)));
    profiled.graphs.profile_run(&profiled).unwrap();
    let serving = generation_of(&profiled, 1);

    let runner = TinyRunner::new(Arc::clone(&serving));
    runner.graphs.profile_run(&runner).unwrap();
    captured_beside(background, &runner, &runner.buckets(), None, &serving);
    (runner, serving)
}

/// Prepares `next` on `runner` and captures each of its buckets beside the serving graphs, the
/// way a worker and its capture thread do; returns the buckets in the order they were examined
/// and each one's examination.
fn prepared(
    background: &platform::Background,
    runner: &TinyRunner,
    serving: &Generation,
    next: &Arc<Generation>,
) -> (Vec<Bucket>, Vec<(bool, bool)>) {
    let buckets = runner
        .graphs
        .prepare(runner.buckets(), Arc::clone(next))
        .unwrap();
    let examined = captured_beside(background, runner, &buckets, Some(serving), next);
    (buckets, examined)
}

/// The generation of the graph a step of `bucket` stamped with kernel generation `stamp`
/// replays, as `prepare_inputs` chooses it.
fn replayed(runner: &mut TinyRunner, rows: usize, stamp: u64) -> (Bucket, Option<u64>) {
    runner.graphs.stamp(stamp);
    let ids: Vec<i32> = (1..=rows as i32).collect();
    let bucket = runner.prepare_inputs(&batch(&ids, 16), &tables()).unwrap();

    let state = runner.graphs.state.borrow();
    let Some(Prepared { generation, .. }) = &state.prepared else {
        panic!("inputs are prepared");
    };
    (bucket, *generation)
}

/// The host values the prepared replay's input copies read: the values area of its slot.
fn prepared_values(graphs: &Graphs, bytes: usize) -> Vec<u8> {
    let mut state = graphs.state.borrow_mut();
    let Some(Prepared { slot, .. }) = &state.prepared else {
        panic!("inputs are prepared");
    };
    let slot = *slot;
    let (base, length, _) = state.buffer.as_mut().unwrap().values_ptr(slot).unwrap();
    assert!(bytes as u64 <= length);

    // SAFETY: the area is `length` bytes of the ring's host memory, which the borrow keeps.
    unsafe { std::slice::from_raw_parts(base, bytes) }.to_vec()
}

fn operators(table: &[ops::LaunchRecord]) -> Vec<&str> {
    table
        .iter()
        .map(|record| record.operator.as_ref())
        .collect()
}

#[test]
fn a_profile_run_states_keys_the_region_and_the_input_copy_bytes() {
    let runner = TinyRunner::new(Arc::new(crate::modules::kernels::meta_generation(0)));
    runner.graphs.profile_run(&runner).unwrap();

    let large = Bucket::decode(ROWS as u32, true);
    let table = runner.graphs.launch_table(&large).unwrap();

    // The operators in the order the forward launches them: the batch's query spans, then the
    // model's embedding gather, the host value's cast, its addition, the normalization's
    // product, the routed layer's cast of its counters and their addition, and the head's
    // product.
    let launched = operators(&table);
    assert_eq!(
        launched,
        [
            "elementwise_binary",
            "index",
            "cast",
            "elementwise_binary",
            "elementwise_binary",
            "cast",
            "elementwise_binary",
            "gemm"
        ]
    );

    // Two buckets of one model launch the same operators under keys of their own or shared.
    let keys = runner.graphs.keys();
    assert!(
        keys.iter()
            .any(|record| record.operator == "elementwise_binary")
    );
    assert!(keys.iter().all(|record| !record.key.is_empty()));

    // The region holds the input tensors and what the largest forward allocates: at least the
    // embedding's rows and the logits.
    let activations = (ROWS * HIDDEN * 2 + ROWS * VOCABULARY * 2) as u64;
    assert!(runner.graphs.peak() >= INPUTS + activations);

    // One FP32 host value per token of the largest bucket, at whatever offset its alignment
    // gives it.
    assert_eq!(
        runner.graphs.input_peak(),
        4 * ROWS as u64 + ops::allocator::ALIGNMENT - 1
    );
}

/// A runner whose forward writes outputs of known sizes with two operators: `norms`
/// normalizations of its rows of 64 BF16 elements, then one fill of a row of 512 FP32 elements
/// each, in decode buckets of four and two rows.
struct Writes {
    functions: Vec<String>,
    graphs: Graphs,
    weight: Tensor,
    norms: usize,
}

impl Writes {
    fn new(norms: usize) -> Self {
        Self {
            functions: vec!["decode".to_owned()],
            graphs: Graphs::meta(
                Arc::new(crate::modules::kernels::meta_generation(0)),
                4 * 64 * 2,
            ),
            weight: weight(0x4_0000, &[64]),
            norms,
        }
    }
}

impl Forward for Writes {
    fn buckets(&self) -> Vec<Bucket> {
        vec![Bucket::decode(4, true), Bucket::decode(2, true)]
    }

    fn forward(&self, bucket: &Bucket) -> Result<Vec<Tensor>> {
        let rows = bucket.rows as usize;
        let rows_in = self.graphs.input(0, (rows, 64), DType::BF16)?;
        let mut outputs = Vec::new();

        for _ in 0..self.norms {
            outputs.push(scaled(&rows_in, &self.weight)?);
        }

        let filled = ops::empty((rows, 512), DType::F32)?;
        ops::call::<fill::Fill>(fill::Args {
            destination: ops::operand(&filled)?,
            bits: 0,
        })?;
        outputs.push(filled);
        Ok(outputs)
    }

    fn idle_inputs(&self, _bucket: &Bucket, columns: &mut [u8]) -> Result<()> {
        columns.fill(0);
        Ok(())
    }

    fn graphs(&self) -> &Graphs {
        &self.graphs
    }

    fn packages(&self) -> std::sync::Arc<dyn ops::Packages> {
        packages()
    }
}

impl Runner for Writes {
    fn functions(&self) -> &[String] {
        &self.functions
    }

    fn capturer(&self, graphs: Graphs) -> Result<Box<dyn Forward>> {
        Ok(Box::new(Self {
            functions: self.functions.clone(),
            graphs,
            weight: self.weight.clone(),
            norms: self.norms,
        }))
    }

    fn prepare_inputs(&mut self, _batch: &ScheduleOutput, _tables: &PageTable) -> Result<Bucket> {
        Err(Error::State("the runner only profiles"))
    }

    fn execute(
        &mut self,
        _batch: &ScheduleOutput,
        _tables: &PageTable,
    ) -> Result<platform::Event<platform::Completed, BatchOutput>> {
        Err(Error::State("the runner only profiles"))
    }
}

#[test]
fn a_forward_s_shadow_region_holds_its_largest_call_s_shadow_outputs() {
    // Four rows' fill writes 8192 bytes and each of their normalizations 512: the region holds
    // the area the forward's pending differences take (4096 pairs of two FP32 numbers) and the
    // fill's shadow output, in the bucket of four rows, not everything the forward writes.
    const DIFFERENCES: u64 = 4096 * 8;
    let writes = Writes::new(2);
    writes.graphs.profile_run(&writes).unwrap();
    assert_eq!(
        writes.graphs.shadow_peak(&writes.buckets()),
        DIFFERENCES + 8192
    );

    // A per-operator comparison compares each call as both kernels ran it, so twenty
    // normalizations of four rows, 10240 bytes in all, take the region no more than one of them
    // does.
    let writes = Writes::new(20);
    writes.graphs.profile_run(&writes).unwrap();
    assert_eq!(
        writes.graphs.shadow_peak(&writes.buckets()),
        DIFFERENCES + 8192
    );
}

#[test]
fn a_planning_region_holds_the_forwards_of_the_buckets_it_plans_alone() {
    let writes = Writes::new(1);
    writes.graphs.profile_run(&writes).unwrap();
    let four = writes.graphs.planning_peak(&[Bucket::decode(4, true)]);
    let two = writes.graphs.planning_peak(&[Bucket::decode(2, true)]);

    // The widest bucket's forward is the furthest any profiled forward reached: a region for it
    // is the runner's whole peak.
    assert_eq!(four, writes.graphs.peak());
    assert_eq!(writes.graphs.planning_peak(&writes.buckets()), four);

    // Planning two rows alone needs no room for the four-row forward: its fill writes 4096
    // bytes fewer, and none of its tensors is larger.
    assert!(
        two + 4096 <= four,
        "{two} bytes for two rows against {four} for four"
    );
    assert_eq!(writes.graphs.planning_peak(&[]), 0);
}

#[test]
fn a_capture_records_the_profile_run_s_launches_and_the_forward_s_input_copies() {
    platform::background::run(platform::Admission::Immediate, |background| {
        let (runner, _) = captured(background);

        for (bucket, bytes) in [(Bucket::decode(4, true), 16), (Bucket::decode(2, true), 8)] {
            let copies = runner.graphs.input_copies(&bucket).unwrap();
            assert_eq!(copies.len(), 1);

            // The one host value is the first copy of the forward: offset zero of the values.
            assert_eq!((copies[0].offset(), copies[0].bytes()), (0, bytes));
        }

        assert_eq!(
            runner.graphs.buckets(),
            [Bucket::decode(2, true), Bucket::decode(4, true)]
        );
    });
}

#[test]
fn a_capture_whose_launches_differ_from_the_profile_run_is_refused() {
    platform::background::run(platform::Admission::Immediate, |background| {
        let runner = TinyRunner::new(Arc::new(crate::modules::kernels::meta_generation(0)));
        runner.graphs.profile_run(&runner).unwrap();

        // The forward the capture runs is not the one the profile run stated keys for.
        let instance = runner.capturer(runner.graphs.beside().unwrap()).unwrap();
        let bucket = Bucket::decode(2, true);
        let kernels = generation_of(&runner, 1);
        instance
            .graphs()
            .examine(&*instance, &bucket, None, None, &kernels)
            .unwrap();
        runner.model.deep.store(true, Ordering::Relaxed);
        let Err(refused) = instance
            .graphs()
            .capture(background, &*instance, &bucket, &kernels)
        else {
            panic!("a capture whose launches differ from the profile run's is refused");
        };

        assert!(matches!(refused, Error::Invariant(_)), "{refused}");
    });
}

#[test]
fn prepare_inputs_writes_each_replay_s_host_values_where_the_input_copies_read() {
    platform::background::run(platform::Admission::Immediate, |background| {
        let (mut runner, _) = captured(background);
        let bucket = Bucket::decode(4, true);
        let copy = runner.graphs.input_copies(&bucket).unwrap()[0].clone();
        let (offset, bytes) = (copy.offset(), copy.bytes());
        assert_eq!(offset, 0);

        for bound in [32_u32, 48] {
            let chosen = runner
                .prepare_inputs(&batch(&[5, 6, 7], bound), &tables())
                .unwrap();
            assert_eq!(chosen, bucket);

            // The forward's host value for this replay: the step's bound, once per token of the
            // bucket, at the offset the capture's input copy reads.
            let expected: Vec<u8> = std::iter::repeat_n(bound as f32, ROWS)
                .flat_map(f32::to_ne_bytes)
                .collect();
            assert_eq!(prepared_values(&runner.graphs, bytes as usize), expected);
        }
    });
}

#[test]
fn a_matching_step_is_prepared_only_when_it_launches_what_its_graph_captured() {
    platform::background::run(platform::Admission::Immediate, |background| {
        let (runner, _) = captured(background);
        let bucket = Bucket::decode(4, true);
        let prepared = |runner: &TinyRunner| runner.graphs.state.borrow().prepared.is_some();

        // The same launches over the same operands, whatever the step's host values: prepared, with
        // this step's values where the capture's copy reads them.
        runner.bound.set(40);
        assert!(runner.graphs.prepare_matching(&runner, &bucket).unwrap());
        let bytes = runner.graphs.input_copies(&bucket).unwrap()[0].bytes();
        let expected: Vec<u8> = std::iter::repeat_n(40_f32, ROWS)
            .flat_map(f32::to_ne_bytes)
            .collect();
        assert_eq!(prepared_values(&runner.graphs, bytes as usize), expected);
        runner.graphs.state.borrow_mut().prepared = None;

        // The same launch table over another operand, and another launch table: nothing prepared.
        runner.model.regain.store(true, Ordering::Relaxed);
        assert!(!runner.graphs.prepare_matching(&runner, &bucket).unwrap());
        assert!(!prepared(&runner));
        runner.model.regain.store(false, Ordering::Relaxed);
        runner.model.deep.store(true, Ordering::Relaxed);
        assert!(!runner.graphs.prepare_matching(&runner, &bucket).unwrap());
        assert!(!prepared(&runner));
        runner.model.deep.store(false, Ordering::Relaxed);

        // A bucket with no graph prepares nothing.
        assert!(
            !runner
                .graphs
                .prepare_matching(&runner, &Bucket::decode(8, true))
                .unwrap()
        );
        assert!(!prepared(&runner));
    });
}

#[test]
fn a_step_runs_the_smallest_bucket_that_holds_it() {
    platform::background::run(platform::Admission::Immediate, |background| {
        let (mut runner, _) = captured(background);

        let small = runner
            .prepare_inputs(&batch(&[1, 2], 16), &tables())
            .unwrap();
        assert_eq!(small, Bucket::decode(2, true));

        let large = runner
            .prepare_inputs(&batch(&[1, 2, 3], 16), &tables())
            .unwrap();
        assert_eq!(large, Bucket::decode(4, true));

        // A batch no bucket holds is an error, and so is another computation's.
        assert!(
            runner
                .prepare_inputs(&batch(&[1, 2, 3, 4, 5], 16), &tables())
                .is_err()
        );
        let sampled = BatchShape::decode(2, false);
        assert_eq!(runner.graphs.select(|bucket| bucket.holds(&sampled)), None);
    });
}

#[test]
fn graphs_with_no_device_replay_nothing() {
    platform::background::run(platform::Admission::Immediate, |background| {
        let (mut runner, _) = captured(background);
        let bucket = runner
            .prepare_inputs(&batch(&[1, 2], 16), &tables())
            .unwrap();

        assert!(matches!(
            runner.graphs.replay(&bucket),
            Err(Error::State(_))
        ));
        assert!(runner.graphs.enter().is_err());
    });
}

#[test]
fn a_changed_kernel_is_captured_again_beside_the_serving_graph_and_planned_first() {
    platform::background::run(platform::Admission::Immediate, |background| {
        let (runner, serving) = captured(background);
        let next = replacing(&runner, &serving, 2, "elementwise_binary");

        // Both buckets launch the normalization, whose kernel is another: each is captured again,
        // and the first planned first, since the new kernel is a native entry nothing has used.
        let (buckets, examined) = prepared(background, &runner, &serving, &next);
        assert_eq!(buckets.len(), 2);
        // Every bucket is captured again; the new image is planned before its first capture, and
        // the buckets after it launch it as one that ran.
        assert!(examined.iter().all(|&(capture, _)| capture));
        assert_eq!(examined.first(), Some(&(true, true)));

        // The serving generation serves whole until the switch, and the replaced graphs stay
        // beside the new ones until the commit.
        assert_eq!(runner.graphs.generation(), 1);
        runner.graphs.switch(2).unwrap();
        assert_eq!(runner.graphs.generation(), 2);
        assert_eq!(runner.graphs.state.borrow().graphs.len(), 4);

        runner.graphs.commit(2).unwrap();
        assert_eq!(runner.graphs.state.borrow().graphs.len(), 2);
        assert_eq!(runner.graphs.buckets().len(), 2);
    });
}

#[test]
fn a_generation_that_changes_no_launched_kernel_keeps_every_graph() {
    platform::background::run(platform::Admission::Immediate, |background| {
        let (runner, serving) = captured(background);

        // Another module that no call of the runner reaches.
        let unlaunched = builder::Key::parse(&"0".repeat(64)).unwrap();
        let next = Arc::new(
            serving
                .next(2)
                .with_modules([(unlaunched, unlaunched_kernel())]),
        );

        let (_, examined) = prepared(background, &runner, &serving, &next);
        assert!(examined.iter().all(|&(capture, plan)| !capture && !plan));
        runner.graphs.switch(2).unwrap();
        assert_eq!(runner.graphs.generation(), 2);

        // The buckets serve from the graphs they had.
        let shape = BatchShape::decode(2, true);
        assert_eq!(
            runner.graphs.select(|bucket| bucket.holds(&shape)),
            Some(Bucket::decode(2, true))
        );
        assert_eq!(runner.graphs.state.borrow().graphs.len(), 2);
        runner.graphs.commit(2).unwrap();
    });
}

#[test]
fn a_changed_launch_table_is_captured_again() {
    platform::background::run(platform::Admission::Immediate, |background| {
        let (runner, serving) = captured(background);
        let next = Arc::new(serving.next(2));
        let bucket = Bucket::decode(4, true);

        // The forward itself launches differently for the new generation, under the same kernels:
        // the bucket is captured again, and planned by nothing, since the device ran each of its
        // native kernels' first use when the rank's planning walks planned them.
        runner.model.deep.store(true, Ordering::Relaxed);
        let (_, examined) = prepared(background, &runner, &serving, &next);
        assert!(examined.iter().all(|&(capture, plan)| capture && !plan));

        // The serving graph is untouched until the switch, and the new one serves after it.
        let before = runner.graphs.launch_table(&bucket).unwrap();
        runner.graphs.switch(2).unwrap();
        let after = runner.graphs.launch_table(&bucket).unwrap();
        assert_eq!(after.len(), before.len() + 1);
    });
}

/// A bucket switches to the prepared generation ahead of the others once its capture is
/// installed, and a step replays the newest graph at or below both what its bucket switched to
/// and its batch's kernel stamp: every rank, stamping and switching alike, replays a batch with
/// graphs of one generation.
#[test]
fn a_bucket_switches_ahead_of_the_others_within_its_batches_stamp() {
    platform::background::run(platform::Admission::Immediate, |background| {
        let (mut runner, serving) = captured(background);
        let next = replacing(&runner, &serving, 2, "elementwise_binary");
        let (large, small) = (Bucket::decode(4, true), Bucket::decode(2, true));

        // Nothing switches before its capture is installed.
        let buckets = runner
            .graphs
            .prepare(runner.buckets(), Arc::clone(&next))
            .unwrap();
        assert!(
            runner
                .graphs
                .switch_buckets(2, std::slice::from_ref(&large))
                .is_err()
        );
        captured_beside(background, &runner, &buckets, Some(&serving), &next);

        // The large bucket switches; the small one serves its kept graph.
        runner
            .graphs
            .switch_buckets(2, std::slice::from_ref(&large))
            .unwrap();
        assert_eq!(replayed(&mut runner, 3, 2), (large.clone(), Some(2)));
        assert_eq!(replayed(&mut runner, 2, 2), (small.clone(), Some(1)));

        // A batch stamped with the kept generation replays the kept graph of a switched bucket.
        assert_eq!(replayed(&mut runner, 3, 1), (large.clone(), Some(1)));

        // Whole, the bucket switched ahead replays the new generation's graph, and the one no rank
        // switched yet is held on its kept graph until it switches.
        runner.graphs.switch(2).unwrap();
        assert_eq!(replayed(&mut runner, 3, 2), (large, Some(2)));
        assert_eq!(replayed(&mut runner, 2, 2), (small.clone(), Some(1)));
        runner
            .graphs
            .switch_buckets(2, std::slice::from_ref(&small))
            .unwrap();
        assert_eq!(replayed(&mut runner, 2, 2), (small, Some(2)));
    });
}

/// A rollback while buckets serve from the prepared generation returns every bucket to its kept
/// graph from the next step on, whatever the step's stamp, and releases the rolled-back graphs.
#[test]
fn after_a_rollback_no_step_replays_the_rolled_back_generation() {
    platform::background::run(platform::Admission::Immediate, |background| {
        let (mut runner, serving) = captured(background);
        let next = replacing(&runner, &serving, 2, "elementwise_binary");
        let (buckets, _) = prepared(background, &runner, &serving, &next);
        runner.graphs.switch_buckets(2, &buckets).unwrap();

        runner.graphs.rollback(2).unwrap();
        for rows in [2, 3] {
            for stamp in [1, 2] {
                assert_eq!(replayed(&mut runner, rows, stamp).1, Some(1));
            }
        }
        assert!(
            runner
                .graphs
                .state
                .borrow()
                .graphs
                .keys()
                .all(|(_, generation)| *generation == 1)
        );
    });
}

#[test]
fn a_rollback_on_trial_serves_the_kept_generation_again() {
    platform::background::run(platform::Admission::Immediate, |background| {
        let (runner, serving) = captured(background);
        let bucket = Bucket::decode(4, true);
        let kept = runner.graphs.launch_table(&bucket).unwrap();

        runner.model.deep.store(true, Ordering::Relaxed);
        let next = replacing(&runner, &serving, 2, "elementwise_binary");
        prepared(background, &runner, &serving, &next);
        runner.graphs.switch(2).unwrap();
        assert_ne!(runner.graphs.launch_table(&bucket).unwrap(), kept);

        // A commit names the generation on trial, and so does a rollback.
        assert!(runner.graphs.commit(1).is_err());
        assert!(runner.graphs.rollback(1).is_err());

        runner.graphs.rollback(2).unwrap();
        assert_eq!(runner.graphs.generation(), 1);
        assert_eq!(runner.graphs.launch_table(&bucket).unwrap(), kept);

        // Nothing of the rolled-back generation is left to commit or roll back.
        assert!(runner.graphs.commit(2).is_err());
        assert!(runner.graphs.rollback(2).is_err());
    });
}

/// The expert load of [`ROUTED`]: `HIDDEN` I64 counters at an address nothing reads.
fn expert_load() -> ops::moe::ExpertLoad {
    let counters = ops::meta_at(0x5_0000, &[HIDDEN], DType::I64).unwrap();
    ops::moe::ExpertLoad::new(std::collections::BTreeMap::from([(
        ROUTED.to_owned(),
        counters,
    )]))
}

/// A generation that changes nothing the forward launches finds every bucket unchanged on graphs
/// whose captures counted an expert load, as on graphs that count none: the examination of a
/// generation's forward, over an instance beside the serving graphs as a worker profiles it, lends
/// the load the captures were made under. A tensor group's first rank counts the group's load and
/// the others count none, so a disagreement here has the first rank capture every bucket again
/// and the others none.
#[test]
fn a_generation_examines_a_bucket_under_the_expert_load_its_graph_counts() {
    platform::background::run(platform::Admission::Immediate, |background| {
        let profiled = TinyRunner::new(Arc::new(crate::modules::kernels::meta_generation(0)));
        profiled.graphs.profile_run(&profiled).unwrap();
        let serving = generation_of(&profiled, 1);
        let next = Arc::new(serving.next(2));

        for counts in [true, false] {
            let runner = TinyRunner::new(Arc::clone(&serving));
            if counts {
                runner.graphs.lend_expert_load(expert_load());
            }
            runner.graphs.profile_run(&runner).unwrap();

            // Each bucket captured under the load the graphs lend, as the launching context captures.
            for bucket in runner.buckets() {
                let graph = runner
                    .graphs
                    .capture(background, &runner, &bucket, &serving)
                    .unwrap();
                runner.graphs.install(&bucket, 1, Some(graph)).unwrap();
            }

            let instance = runner.capturer(runner.graphs.beside().unwrap()).unwrap();
            for bucket in runner.buckets() {
                let held = runner.graphs.served_launches(&bucket);
                let changed = instance
                    .graphs()
                    .examine(&*instance, &bucket, held.as_ref(), Some(&serving), &next)
                    .unwrap();
                assert!(
                    !changed,
                    "bucket {bucket} is examined as changed (load counted: {counts})"
                );
            }
        }
    });
}

/// A release the process's reclaimer runs (`platform::reclaim`) that blocks until `go` is sent,
/// as a `cuMemFree` on a device whose collective waits for another rank does, or for a bound
/// that ends the test either way; `done` is set once it returned.
fn blocked_release() -> (std::sync::mpsc::Sender<()>, Arc<AtomicBool>) {
    let (go, wait) = std::sync::mpsc::channel::<()>();
    let done = Arc::new(AtomicBool::new(false));
    let returned = Arc::clone(&done);
    platform::reclaim::defer(move |_| {
        let _ = wait.recv_timeout(std::time::Duration::from_secs(5));
        returned.store(true, Ordering::Release);
        Ok(())
    });
    (go, done)
}

/// A rank's commit and rollback end without waiting for the process's reclaimer, whose queue
/// holds the releases of every rank of the process: a release that waits for another rank's
/// device, whose collective waits for this rank's next batch, would otherwise hold the rank in
/// its commit for good.
#[test]
fn a_commit_or_rollback_does_not_wait_for_the_process_s_deferred_releases() {
    platform::background::run(platform::Admission::Immediate, |background| {
        let (runner, serving) = captured(background);
        let next = replacing(&runner, &serving, 2, "elementwise_binary");
        prepared(background, &runner, &serving, &next);
        runner.graphs.switch(2).unwrap();

        let (go, released) = blocked_release();
        runner.graphs.commit(2).unwrap();
        assert!(!released.load(Ordering::Acquire));
        go.send(()).unwrap();
        assert_eq!(runner.graphs.generation(), 2);

        let later = replacing(&runner, &next, 3, "elementwise_binary");
        prepared(background, &runner, &next, &later);
        runner.graphs.switch(3).unwrap();

        let (go, released) = blocked_release();
        runner.graphs.rollback(3).unwrap();
        assert!(!released.load(Ordering::Acquire));
        go.send(()).unwrap();
        assert_eq!(runner.graphs.generation(), 2);
    });
}

#[test]
fn a_prepared_generation_is_rolled_back_without_touching_the_serving_one() {
    platform::background::run(platform::Admission::Immediate, |background| {
        let (runner, serving) = captured(background);
        let next = replacing(&runner, &serving, 2, "elementwise_binary");
        let buckets = runner
            .graphs
            .prepare(runner.buckets(), Arc::clone(&next))
            .unwrap();
        captured_beside(background, &runner, &buckets[..1], Some(&serving), &next);

        // One update at a time.
        assert!(
            runner
                .graphs
                .prepare(runner.buckets(), Arc::clone(&next))
                .is_err()
        );
        assert_eq!(runner.graphs.pending(), buckets[1..]);

        runner.graphs.rollback(2).unwrap();
        assert_eq!(runner.graphs.generation(), 1);
        assert!(runner.graphs.pending().is_empty());
        assert!(runner.graphs.switch(2).is_err());

        // The next update starts from the serving generation.
        let again = replacing(&runner, &serving, 3, "elementwise_binary");
        assert_eq!(
            runner.graphs.prepare(runner.buckets(), again).unwrap(),
            buckets
        );
    });
}

#[test]
fn a_generation_missing_a_launched_kernel_is_refused() {
    platform::background::run(platform::Admission::Immediate, |background| {
        let (runner, serving) = captured(background);
        let next = Arc::new(crate::modules::kernels::meta_generation(2));
        let buckets = runner
            .graphs
            .prepare(runner.buckets(), Arc::clone(&next))
            .unwrap();

        // The bucket it is examined at is refused, and the generation cannot be switched to.
        let instance = runner.capturer(runner.graphs.beside().unwrap()).unwrap();
        let held = runner.graphs.served_launches(&buckets[0]);
        let refused = instance
            .graphs()
            .examine(
                &*instance,
                &buckets[0],
                held.as_ref(),
                Some(&serving),
                &next,
            )
            .and_then(|_| {
                runner
                    .graphs
                    .first_uses(&buckets[0], Some(&serving), &next, &FirstUses::default())
            })
            .unwrap_err();
        // Nothing of the generation is installed.
        assert!(matches!(refused, Error::Interface(_)), "{refused}");
        let mut examined = buckets;
        examined.sort();
        assert_eq!(runner.graphs.pending(), examined);
    });
}

/// A generation switched to whole before every bucket it captures again was installed and
/// switched serves those from the kept generation's graphs, a batch stamped with it included,
/// until each is installed and switched; it commits once every capture is installed, switching
/// the ones still held.
#[test]
fn a_switch_holds_the_buckets_still_captured_on_the_kept_generation() {
    platform::background::run(platform::Admission::Immediate, |background| {
        let (mut runner, serving) = captured(background);
        let next = replacing(&runner, &serving, 2, "elementwise_binary");
        let (large, small) = (Bucket::decode(4, true), Bucket::decode(2, true));
        runner
            .graphs
            .prepare(vec![large.clone(), small.clone()], Arc::clone(&next))
            .unwrap();
        captured_beside(
            background,
            &runner,
            std::slice::from_ref(&large),
            Some(&serving),
            &next,
        );

        // On trial, the bucket whose capture is not installed and the one not switched ahead both
        // serve from the kept generation's graphs.
        runner.graphs.switch(2).unwrap();
        assert_eq!(runner.graphs.generation(), 2);
        assert_eq!(runner.graphs.pending(), std::slice::from_ref(&small));
        assert_eq!(replayed(&mut runner, 3, 2), (large.clone(), Some(1)));
        assert_eq!(replayed(&mut runner, 2, 2), (small.clone(), Some(1)));

        // The installed bucket switches; the other cannot before its capture is installed, and
        // neither can the trial commit.
        runner
            .graphs
            .switch_buckets(2, std::slice::from_ref(&large))
            .unwrap();
        assert_eq!(replayed(&mut runner, 3, 2), (large.clone(), Some(2)));
        assert!(
            runner
                .graphs
                .switch_buckets(2, std::slice::from_ref(&small))
                .is_err()
        );
        assert!(runner.graphs.commit(2).is_err());

        // Its capture installed during the trial, the commit switches it.
        captured_beside(
            background,
            &runner,
            std::slice::from_ref(&small),
            Some(&serving),
            &next,
        );
        assert_eq!(replayed(&mut runner, 2, 2), (small.clone(), Some(1)));
        runner.graphs.commit(2).unwrap();
        assert_eq!(replayed(&mut runner, 2, 2), (small, Some(2)));
        assert_eq!(replayed(&mut runner, 3, 2), (large, Some(2)));
    });
}

/// A generation whose forward of a bucket launches the same calls with the same operands keeps
/// the bucket's graph; one whose call reads another tensor under the same keys captures it again,
/// though its launch table is the same.
#[test]
fn a_bucket_is_captured_again_when_a_launch_reads_another_tensor() {
    platform::background::run(platform::Admission::Immediate, |background| {
        let (runner, serving) = captured(background);
        let next = Arc::new(serving.next(2));
        let instance = runner.capturer(runner.graphs.beside().unwrap()).unwrap();
        let examine = |bucket: &Bucket| {
            let held = runner.graphs.served_launches(bucket);
            instance
                .graphs()
                .examine(&*instance, bucket, held.as_ref(), Some(&serving), &next)
                .unwrap()
        };

        for bucket in runner.buckets() {
            assert!(!examine(&bucket), "{bucket}");
        }

        runner.model.regain.store(true, Ordering::Relaxed);
        for bucket in runner.buckets() {
            let table = runner.graphs.served_launches(&bucket).unwrap().table;
            let (launches, _) = instance
                .graphs()
                .forward_launches(&*instance, &bucket, &next)
                .unwrap();
            assert_eq!(launches.table, table, "{bucket}");
            assert!(examine(&bucket), "{bucket}");
        }
    });
}

/// The buckets a generation examines come most replayed first: what its switch reaches first.
#[test]
fn a_generation_examines_the_most_replayed_bucket_first() {
    platform::background::run(platform::Admission::Immediate, |background| {
        let (runner, serving) = captured(background);
        {
            let mut state = runner.graphs.state.borrow_mut();
            let bid = state.intern_bucket(&Bucket::decode(2, true));
            state.uses.insert(bid, 7);
        }

        let order = runner
            .graphs
            .prepare(
                runner.buckets(),
                replacing(&runner, &serving, 2, "elementwise_binary"),
            )
            .unwrap();
        assert_eq!(order, [Bucket::decode(2, true), Bucket::decode(4, true)]);
    });
}

#[test]
fn an_input_tensor_lies_inside_the_runner_s_input_block() {
    let runner = TinyRunner::new(Arc::new(crate::modules::kernels::meta_generation(0)));

    assert!(runner.graphs.input(IDS, ROWS, DType::U32).is_ok());
    // Unaligned, and past the block.
    assert!(runner.graphs.input(4, ROWS, DType::U32).is_err());
    assert!(runner.graphs.input(OFFSETS, 65, DType::U32).is_err());
}

/// The planning walks' peaks replace the profiled peaks of the buckets they walked, larger or
/// smaller, and a bucket no walk planned keeps its profiled peak: the region holds the input
/// tensors and the furthest byte any bucket's forward reaches.
#[test]
fn planning_peaks_replace_the_profiled_peaks_of_the_walked_buckets() {
    use ops::allocator::ALIGNMENT;

    let (small, large, eager) = (
        Bucket::decode(2, true),
        Bucket::decode(4, true),
        Bucket::decode(8, true),
    );
    let mut profiles = super::Profiles::default();
    for (bucket, peak) in [(&small, 1_000), (&large, 3_000), (&eager, 2_000)] {
        profiles.buckets.entry(bucket.clone()).or_default().peak = Some(peak);
    }
    profiles.peak = 3_000;

    // The large bucket's walk reached less than its meta forward, the small one's more, through
    // a workspace its plan entry states; the eager bucket is not walked.
    let reached = std::collections::HashMap::from([(small, 2_500), (large, 1_500)]);
    profiles.plan_peaks(&reached, 0);

    let inputs = 100;
    assert_eq!(
        profiles.region_bytes(inputs),
        inputs.next_multiple_of(ALIGNMENT) + 2_500
    );

    // With a walk that reaches past every profiled forward, the region follows it.
    profiles.plan_peaks(
        &std::collections::HashMap::from([(eager.clone(), 9_000)]),
        0,
    );
    assert_eq!(
        profiles.region_bytes(inputs),
        inputs.next_multiple_of(ALIGNMENT) + 9_000
    );

    // A walk whose calls keep device state adds the block of the most any of them stated at the
    // region's start; a later walk stating less keeps it.
    let state = 4_100;
    profiles.plan_peaks(
        &std::collections::HashMap::from([(eager.clone(), 9_000)]),
        state,
    );
    profiles.plan_peaks(&std::collections::HashMap::from([(eager, 9_000)]), 64);
    assert_eq!(profiles.state(), state);
    assert_eq!(
        profiles.region_bytes(inputs),
        state.next_multiple_of(ALIGNMENT) + inputs.next_multiple_of(ALIGNMENT) + 9_000
    );
}

/// A runner's region holds its calls' device state at its first aligned address, its input
/// tensors after it and the allocator's region after them, so a shape that computes in the same
/// region with other input tensors finds the state where the runner's forwards left it; a
/// runner whose calls keep no state lays out no block, and a region too small for the state and
/// the input tensors is refused.
#[test]
fn a_runners_region_holds_its_call_state_before_its_input_tensors() {
    use ops::allocator::ALIGNMENT;

    use super::update::region_ranges;

    let (start, bytes) = (0x10_0000_u64, 16 * ALIGNMENT);
    let (state, inputs) = (100, 300);
    let [kept, block, rest] = region_ranges(start, bytes, state, inputs).unwrap();
    assert_eq!(kept, start..start + state);
    let block_at = start + state.next_multiple_of(ALIGNMENT);
    assert_eq!(
        block,
        block_at..block_at + inputs.next_multiple_of(ALIGNMENT)
    );
    assert_eq!(rest, block.end..start + bytes);

    // Another shape over the same region, with more input tensors, finds the same state.
    let [other, ..] = region_ranges(start, bytes, state, 5 * ALIGNMENT).unwrap();
    assert_eq!(other, kept);

    // An unaligned region starts its blocks at its first aligned address.
    let [kept, ..] = region_ranges(start + 8, bytes, state, inputs).unwrap();
    assert_eq!(kept.start, start + ALIGNMENT);

    let [none, block, _] = region_ranges(start, bytes, 0, inputs).unwrap();
    assert!(none.is_empty());
    assert_eq!(block.start, start);

    assert!(region_ranges(start, bytes, bytes, inputs).is_err());
}

/// Offline diagnostic sizing returns the exact profiled scratch peak for the requested bucket
/// subset so single-step decode diagnostics never reserve a larger prefill bucket's peak.
#[test]
fn diagnostic_bytes_for_returns_exact_peak_of_requested_buckets() {
    let prefill = Bucket::prefill(16, 270, crate::batch::StepMode::PREFILL_GREEDY);
    let decode = Bucket::decode(16, true);
    let unprofiled = Bucket::decode(4, true);

    let mut profiles = super::Profiles::default();
    profiles.buckets.entry(prefill.clone()).or_default().shadow = Some(77_594_624);
    profiles.buckets.entry(decode.clone()).or_default().shadow = Some(4_194_304);

    assert_eq!(
        profiles.diagnostic_bytes_for(std::slice::from_ref(&decode)),
        4_194_304
    );
    assert_eq!(
        profiles.diagnostic_bytes_for(&[prefill, decode]),
        77_594_624
    );
    assert_eq!(
        profiles.diagnostic_bytes_for(std::slice::from_ref(&unprofiled)),
        0
    );
    assert_eq!(profiles.diagnostic_bytes_for(&[]), 0);
}

#[test]
fn union_launch_barrier_keys_by_agreed_round_and_ignores_pre_agreement_batch_aborts() {
    use std::sync::atomic::{AtomicBool, Ordering};
    use std::time::Duration;

    use super::LaunchBarrier;

    let kernels = Arc::new(crate::modules::kernels::meta_generation(1));
    let barrier = Arc::new(LaunchBarrier::new(2));

    // Dedicated attention rank (group 0) and dedicated expert rank (group 1) share one union
    // launch barrier keyed by agreed union round rather than each scheduler's `batch.id`.
    let attention = Graphs::meta(Arc::clone(&kernels), 64);
    let experts = Graphs::meta(kernels, 64);
    attention.set_union_launch_barrier(Arc::clone(&barrier));
    experts.set_union_launch_barrier(Arc::clone(&barrier));

    // A batch that fails on the attention rank BEFORE union agreement must not poison round 0
    // or the failed batch's own id.
    attention.mark_step(0);
    assert_eq!(attention.state.borrow().align_step, None);
    attention.abort_pending_launch(Some(0));

    // Round 0: attention rank runs with scheduler batch id 101 while expert rank joins with
    // batch id 0. The fast expert rank enters the union barrier first (without holding
    // `driver_gate`), while the attention rank simulates lazy cold-bucket instantiation
    // (`cuGraphInstantiateWithFlags` under `driver_gate::enter_driver_op`) before entering.
    attention.mark_step(101);
    experts.mark_step(0);
    attention.set_align_step(0);
    experts.set_align_step(0);

    let instantiated = Arc::new(AtomicBool::new(false));
    let expert_barrier = experts.launch_barrier().expect("union barrier attached");
    let expert_step = experts.state.borrow_mut().align_step.take().unwrap();
    let expert_saw_instantiated = Arc::clone(&instantiated);
    let expert_thread = std::thread::spawn(move || {
        let _permit = expert_barrier
            .enter(expert_step)
            .expect("expert rank aligned with attention rank on round 0");
        expert_saw_instantiated.load(Ordering::Acquire)
    });

    // Give the fast expert rank time to park at the barrier, then run a driver op on the
    // attention rank: this would deadlock if the expert rank already held `driver_gate`.
    std::thread::sleep(Duration::from_millis(5));
    // The driver op runs on a thread of background work, as an instantiation does.
    platform::background::run(platform::Admission::Immediate, |background| {
        let _instantiate = platform::driver_gate::enter_driver_op(background, "test_instantiate");
        instantiated.store(true, Ordering::Release);
    });
    let attn_barrier = attention.launch_barrier().expect("union barrier attached");
    let attn_step = attention.state.borrow_mut().align_step.take().unwrap();
    let permit = attn_barrier
        .enter(attn_step)
        .expect("attention rank aligned with expert rank on round 0");
    drop(permit);
    assert!(
        expert_thread.join().unwrap(),
        "expert rank must not enter launch before attention rank finished lazy instantiation"
    );

    // Round 1: attention rank agrees round 1, then fails before reaching `cuGraphLaunch` (e.g.
    // instantiation OOM). `abort_pending_launch` must wake the waiting expert rank immediately
    // without poisoning round 2.
    attention.set_align_step(1);
    experts.set_align_step(1);
    let expert_barrier = experts.launch_barrier().unwrap();
    let expert_step = experts.state.borrow_mut().align_step.take().unwrap();
    let expert_aborted = std::thread::spawn(move || expert_barrier.enter(expert_step).is_err());

    std::thread::sleep(Duration::from_millis(2));
    attention.abort_pending_launch(Some(102));
    assert!(
        expert_aborted.join().unwrap(),
        "post-agreement failure must wake waiting union peer on agreed round 1"
    );

    // Round 2 still succeeds cleanly across both ranks.
    let b0 = Arc::clone(&barrier);
    let b1 = Arc::clone(&barrier);
    let t = std::thread::spawn(move || b1.enter(2).is_ok());
    assert!(b0.enter(2).is_ok());
    assert!(t.join().unwrap());
}

#[test]
fn media_launch_barriers_align_lazy_instantiation_abort_before_replay_and_close_all() {
    use std::sync::atomic::{AtomicBool, Ordering};
    use std::time::Duration;

    use super::LaunchBarrier;

    let kernels = Arc::new(crate::modules::kernels::meta_generation(1));
    let denoise = Arc::new(LaunchBarrier::new(2));
    let decode = Arc::new(LaunchBarrier::new(2));

    let rank0 = Graphs::meta(Arc::clone(&kernels), 0);
    let rank1 = Graphs::meta(kernels, 0);
    rank0.register_launch_barrier(Arc::clone(&denoise));
    rank0.register_launch_barrier(Arc::clone(&decode));
    rank1.register_launch_barrier(Arc::clone(&denoise));
    rank1.register_launch_barrier(Arc::clone(&decode));

    // All registered barriers are visible for shutdown closing even before any call selects an
    // active barrier, and selecting one as active does not duplicate it.
    assert_eq!(rank0.all_launch_barriers().len(), 2);
    rank0.set_launch_barrier(Arc::clone(&denoise));
    assert_eq!(rank0.all_launch_barriers().len(), 2);

    // Step 4 (`denoise`): rank 1 parks at the media barrier while rank 0 runs lazy
    // `cuGraphInstantiateWithFlags` under `platform::driver_gate::enter_driver_op`, proving
    // rank 1 never launches a partial collective or deadlocks the driver gate.
    rank0.set_align_step(4);
    rank1.set_launch_barrier(Arc::clone(&denoise));
    rank1.set_align_step(4);

    let instantiated = Arc::new(AtomicBool::new(false));
    let peer_barrier = rank1.launch_barrier().expect("active media barrier");
    let peer_step = rank1.state.borrow_mut().align_step.take().unwrap();
    let peer_saw = Arc::clone(&instantiated);
    let peer = std::thread::spawn(move || {
        let _permit = peer_barrier
            .enter(peer_step)
            .expect("peer aligned on media step 4");
        peer_saw.load(Ordering::Acquire)
    });

    std::thread::sleep(Duration::from_millis(5));
    // The driver op runs on a thread of background work, as an instantiation does.
    platform::background::run(platform::Admission::Immediate, |background| {
        let _instantiate = platform::driver_gate::enter_driver_op(background, "test_instantiate");
        instantiated.store(true, Ordering::Release);
    });
    let local_barrier = rank0.launch_barrier().expect("active media barrier");
    let local_step = rank0.state.borrow_mut().align_step.take().unwrap();
    let permit = local_barrier
        .enter(local_step)
        .expect("local rank aligned on media step 4");
    drop(permit);
    assert!(
        peer.join().unwrap(),
        "peer media rank must wait for lazy instantiation before launching step 4"
    );

    // Pre-replay failure on rank 0 (e.g. `write_tables` / `turn` error before `set_launch_barrier`
    // is reached for batch 5): clearing the active barrier leaves the registered barriers intact,
    // so `abort_pending_launch(Some(5))` wakes rank 1 immediately without poisoning batch 6.
    rank0.clear_launch_barrier();
    assert!(rank0.launch_barrier().is_none());
    let waiting_peer = Arc::clone(&denoise);
    let aborted = std::thread::spawn(move || waiting_peer.enter(5).is_err());
    std::thread::sleep(Duration::from_millis(2));
    rank0.abort_pending_launch(Some(5));
    assert!(
        aborted.join().unwrap(),
        "pre-replay media failure must abort waiting peer on batch 5"
    );

    let d0 = Arc::clone(&denoise);
    let d1 = Arc::clone(&denoise);
    let step6 = std::thread::spawn(move || d1.enter(6).is_ok());
    assert!(d0.enter(6).is_ok());
    assert!(step6.join().unwrap());

    // Closing every barrier reported by `all_launch_barriers()` (worker exit / sticky error)
    // wakes peers waiting on any registered per-function barrier even when no barrier is active.
    let decode_peer = Arc::clone(&decode);
    let closed = std::thread::spawn(move || decode_peer.enter(7).is_err());
    std::thread::sleep(Duration::from_millis(2));
    for barrier in rank0.all_launch_barriers() {
        barrier.close();
    }
    assert!(
        closed.join().unwrap(),
        "worker shutdown must close all registered per-function media barriers"
    );
}

#[test]
fn media_consensus_barrier_downgrades_split_instantiation_and_prevents_meeting_deadlock() {
    use super::{LaunchBarrier, StepExecution};

    // Reproduces the 2-rank H3 `denoise` batch=8 deadlock where rank 1 finished background
    // `cuGraphInstantiateWithFlags` (`is_current == true`) one batch ahead of rank 0
    // (`is_current == false`). With `LaunchBarrier::enter_consensus`, both ranks unanimously
    // downgrade batch 8 to `Eager`, clear any prepared graph slot, and meet in `ops::collective::Meeting`
    // together; once both ranks are current on batch 9, both unanimously resolve `GraphLaunch`.
    let kernels = Arc::new(crate::modules::kernels::meta_generation(1));
    let denoise = Arc::new(LaunchBarrier::new(2));
    let meeting = ops::collective::Meeting::new(2);

    let barrier_peer = Arc::clone(&denoise);
    let meeting_peer = Arc::clone(&meeting);
    let kernels_peer = Arc::clone(&kernels);
    let rank1 = std::thread::spawn(move || {
        let graphs = Graphs::meta(kernels_peer, 0);
        graphs.register_launch_barrier(Arc::clone(&barrier_peer));
        graphs.set_launch_barrier(Arc::clone(&barrier_peer));
        graphs.set_align_step(8);

        // Rank 1 votes GraphLaunch on batch 8 while rank 0 votes Eager -> must downgrade to Eager.
        let _ = graphs.take_align_step();
        let (permit8, mode8) = barrier_peer
            .enter_consensus(8, StepExecution::GraphLaunch)
            .expect("rank 1 consensus on batch 8");
        assert_eq!(mode8, StepExecution::Eager);
        graphs.clear_prepared();
        meeting_peer
            .meet()
            .expect("rank 1 must enter Meeting with rank 0 after eager downgrade");
        drop(permit8);

        // Batch 9: both ranks current -> both unanimously resolve GraphLaunch.
        graphs.set_align_step(9);
        let _ = graphs.take_align_step();
        let (permit9, mode9) = barrier_peer
            .enter_consensus(9, StepExecution::GraphLaunch)
            .expect("rank 1 consensus on batch 9");
        assert_eq!(mode9, StepExecution::GraphLaunch);
        drop(permit9);
    });

    let graphs0 = Graphs::meta(kernels, 0);
    graphs0.register_launch_barrier(Arc::clone(&denoise));
    graphs0.set_launch_barrier(Arc::clone(&denoise));
    graphs0.set_align_step(8);
    let _ = graphs0.take_align_step();
    let (permit8, mode8) = denoise
        .enter_consensus(8, StepExecution::Eager)
        .expect("rank 0 consensus on batch 8");
    assert_eq!(mode8, StepExecution::Eager);
    meeting
        .meet()
        .expect("rank 0 must meet rank 1 in Meeting on batch 8");
    drop(permit8);

    graphs0.set_align_step(9);
    let _ = graphs0.take_align_step();
    let (permit9, mode9) = denoise
        .enter_consensus(9, StepExecution::GraphLaunch)
        .expect("rank 0 consensus on batch 9");
    assert_eq!(mode9, StepExecution::GraphLaunch);
    drop(permit9);

    rank1.join().unwrap();
}

#[test]
fn media_eager_consensus_barrier_prevents_driver_gate_vs_meeting_abba_deadlock() {
    use std::sync::Barrier;
    use std::sync::atomic::{AtomicUsize, Ordering};

    use super::{LaunchBarrier, StepExecution};

    // Reproduces the 4-rank H3 `encode` batch=0 AB-BA deadlock: ranks 0, 2, 3 finish
    // `Thread::reserve_staging` (`cuMemHostAlloc` under `driver_gate` Side B) and reach `encode`
    // before rank 1 enters `cuMemHostAlloc`. Under `LaunchBarrier::enter_consensus`, ranks 0, 2, 3
    // park at lock rank 0 without holding `GATE` Side A until rank 1 completes `cuMemHostAlloc`
    // and arrives, then all 4 enter `Meeting::meet()` together under a single `GroupHold(Eager)`.
    let encode = Arc::new(LaunchBarrier::new(4));
    let meeting = ops::collective::Meeting::new(4);
    let fast_arriving = Arc::new(Barrier::new(4));
    let completed = Arc::new(AtomicUsize::new(0));

    let fast_ranks: Vec<_> = [0usize, 2, 3]
        .into_iter()
        .map(|_| {
            let barrier = Arc::clone(&encode);
            let meeting = Arc::clone(&meeting);
            let fast = Arc::clone(&fast_arriving);
            let done = Arc::clone(&completed);
            std::thread::spawn(move || {
                platform::background::run(platform::Admission::Immediate, |background| {
                    let _alloc =
                        platform::driver_gate::enter_driver_op(background, "cuMemHostAlloc");
                });
                // Signal rank 1 that fast ranks are entering the encode barrier now.
                fast.wait();
                let (permit, mode) = barrier
                    .enter_consensus(0, StepExecution::Eager)
                    .expect("fast rank eager consensus on batch 0");
                assert_eq!(mode, StepExecution::Eager);
                meeting
                    .meet()
                    .expect("all 4 ranks must meet in Tensor collective");
                done.fetch_add(1, Ordering::AcqRel);
                drop(permit);
            })
        })
        .collect();

    // Wait until all 3 fast ranks have finished their staging alloc and are entering the barrier,
    // then delay briefly so they are parked inside `enter_consensus` before rank 1 calls
    // `enter_driver_op("cuMemHostAlloc")` (Side B). Without the barrier (if fast ranks had called
    // `GroupHold::enter(Eager)` directly before `Meeting::meet()`), this deterministically
    // deadlocks forever.
    fast_arriving.wait();
    std::thread::sleep(std::time::Duration::from_millis(5));
    platform::background::run(platform::Admission::Immediate, |background| {
        let _alloc = platform::driver_gate::enter_driver_op(background, "cuMemHostAlloc");
    });
    let (permit, mode) = encode
        .enter_consensus(0, StepExecution::Eager)
        .expect("rank 1 eager consensus on batch 0");
    assert_eq!(mode, StepExecution::Eager);
    meeting
        .meet()
        .expect("rank 1 must meet peers in Tensor collective");
    completed.fetch_add(1, Ordering::AcqRel);
    drop(permit);

    for peer in fast_ranks {
        peer.join().unwrap();
    }
    assert_eq!(completed.load(Ordering::Acquire), 4);

    // Pre-barrier staging reservation failure on rank 1 (`abort_launch_step(Some(1))`) must wake
    // all 3 peers parked in `enter_consensus(1, Eager)`.
    let kernels = Arc::new(crate::modules::kernels::meta_generation(1));
    let graphs1 = Graphs::meta(kernels, 0);
    graphs1.register_launch_barrier(Arc::clone(&encode));
    let peers: Vec<_> = (0..3)
        .map(|_| {
            let b = Arc::clone(&encode);
            std::thread::spawn(move || b.enter_consensus(1, StepExecution::Eager).is_err())
        })
        .collect();
    std::thread::sleep(std::time::Duration::from_millis(5));
    graphs1.abort_pending_launch(Some(1));
    for peer in peers {
        assert!(
            peer.join().unwrap(),
            "staging reservation failure must wake all peers parked at encode LaunchBarrier"
        );
    }
}

#[test]
fn evict_unused_and_model_switch_refreshes_stale_profile_on_demand() {
    platform::background::run(platform::Admission::Immediate, |background| {
        let (runner, serving) = captured(background);
        let buckets = runner.buckets();
        assert!(
            buckets.len() >= 2,
            "test runner must hold at least 2 buckets"
        );
        let active = buckets[0].clone();
        let unused = buckets[1].clone();

        // Idle runner (`all uses == 0`) evicts nothing.
        assert!(runner.graphs.evict_unused().is_empty());

        // Record active replay on `active` so `unused` is eligible for pre-update eviction.
        {
            let mut state = runner.graphs.state.borrow_mut();
            let bid = state.intern_bucket(&active);
            state.uses.insert(bid, 12);
        }
        let evicted = runner.graphs.evict_unused();
        assert!(evicted.contains(&unused));
        assert!(!evicted.contains(&active));
        assert_eq!(runner.graphs.needs_capture(&unused), Some(serving.number()));

        // Simulate a replaced-model generation whose `unused` cached profile held an old-package
        // kernel key absent from `next`: commit prunes the stale profile and on-demand capture
        // re-profiles `unused` against the active model without error.
        let stale_parsed = builder::Key::parse(&"1".repeat(64)).unwrap();
        let stale_key = ops::LaunchKey::registered(
            "all_reduce_add_rms_norm",
            "package",
            vec![stale_parsed.clone()],
        );
        let serving_with_stale = Arc::new(
            serving
                .next(serving.number())
                .with_modules([(stale_parsed, unlaunched_kernel())]),
        );
        runner
            .graphs
            .state
            .borrow_mut()
            .generations
            .insert(serving.number(), Arc::clone(&serving_with_stale));
        runner
            .graphs
            .state
            .borrow_mut()
            .profiles
            .buckets
            .get_mut(&unused)
            .and_then(|profile| profile.table.as_mut().map(Arc::make_mut))
            .unwrap()
            .push(ops::LaunchRecord::new(
                "all_reduce_add_rms_norm",
                stale_key.clone(),
                "",
            ));

        let next = Arc::new(serving.next(serving.number() + 1));
        let prepared = runner
            .graphs
            .prepare(vec![active.clone()], Arc::clone(&next))
            .unwrap();
        assert_eq!(prepared, vec![active.clone()]);
        let beside = runner.capturer(runner.graphs.beside().unwrap()).unwrap();
        let graph = beside
            .graphs()
            .capture(background, &*beside, &active, &next)
            .unwrap();
        runner
            .graphs
            .install(&active, next.number(), Some(graph))
            .unwrap();
        runner
            .graphs
            .switch_buckets(next.number(), std::slice::from_ref(&active))
            .unwrap();
        runner.graphs.switch(next.number()).unwrap();
        runner.graphs.commit(next.number()).unwrap();

        // Commit pruned the stale profile of `unused`; `Graphs::keys()` no longer contains `stale_key`.
        assert!(
            !runner
                .graphs
                .keys()
                .iter()
                .any(|record| record.key == stale_key)
        );

        // On-demand capture of `unused` under `next` refreshes its profile and succeeds.
        let renewed = runner.capturer(runner.graphs.beside().unwrap()).unwrap();
        renewed
            .graphs()
            .refresh_profile_if_stale(&*renewed, &unused, None, &next)
            .unwrap();
        let _first = renewed
            .graphs()
            .first_uses(&unused, None, &next, &FirstUses::default())
            .unwrap();
        let on_demand = renewed
            .graphs()
            .capture(background, &*renewed, &unused, &next)
            .unwrap();
        runner
            .graphs
            .install_on_demand(&unused, next.number(), on_demand)
            .unwrap();
        assert_eq!(runner.graphs.needs_capture(&unused), None);

        // A generation genuinely missing a kernel launched by the current model is still refused.
        let missing_gen = Arc::new(crate::modules::kernels::meta_generation(next.number() + 1));
        renewed
            .graphs()
            .refresh_profile_if_stale(&*renewed, &unused, Some(&next), &missing_gen)
            .unwrap();
        let err = renewed
            .graphs()
            .first_uses(&unused, Some(&next), &missing_gen, &FirstUses::default())
            .unwrap_err();
        assert!(matches!(err, Error::Interface(_)), "{err}");
    });
}

#[test]
fn evict_unused_matching_preserves_unmatched_unused_graphs() {
    platform::background::run(platform::Admission::Immediate, |background| {
        let (runner, serving) = captured(background);
        let buckets = runner.buckets();
        assert!(
            buckets.len() >= 2,
            "test runner must hold at least 2 buckets"
        );
        let active = buckets[0].clone();
        let unused = buckets[1].clone();

        {
            let mut state = runner.graphs.state.borrow_mut();
            let bid = state.intern_bucket(&active);
            state.uses.insert(bid, 5);
        }

        // Predicate rejecting all buckets must leave every unused graph hot and instantiated.
        assert!(runner.graphs.evict_unused_matching(|_| false).is_empty());
        assert_eq!(runner.graphs.needs_capture(&unused), None);
        assert_eq!(runner.graphs.needs_capture(&active), None);

        // Matching only `unused` evicts it while leaving `active` and any other unmatched buckets hot.
        let evicted = runner.graphs.evict_unused_matching(|b| b == &unused);
        assert_eq!(evicted, vec![unused.clone()]);
        assert_eq!(runner.graphs.needs_capture(&unused), Some(serving.number()));
        assert_eq!(runner.graphs.needs_capture(&active), None);
    });
}

#[test]
fn region_bytes_for_matches_full_region_bytes_and_prepare_clears_prior_state_on_error() {
    platform::background::run(platform::Admission::Immediate, |background| {
        let (runner, _) = captured(background);
        let buckets = runner.buckets();
        let profiles = runner.graphs.profiles();
        assert_eq!(
            profiles.region_bytes_for(INPUTS, &buckets),
            profiles.region_bytes(INPUTS),
            "region_bytes_for over all buckets must match region_bytes without extra alignment drift"
        );

        // Prepare a valid bucket, then fail `prepare_inputs` for a subsequent call: stale prepared
        // state must be cleared rather than surviving across the error.
        let valid = &buckets[0];
        runner
            .graphs
            .prepare_inputs(&runner, valid, |_| Ok(()))
            .unwrap();
        let err = runner
            .graphs
            .prepare_inputs(&runner, valid, |_| Err(Error::State("stage failed")))
            .unwrap_err();
        assert!(matches!(err, Error::State(_)));
        assert!(
            runner.graphs.take_prepared(valid).is_err(),
            "a failing prepare_inputs must clear any previously prepared bucket"
        );
    });
}

#[test]
fn profiles_adopt_merges_partial_bucket_metadata_and_round_trips() {
    platform::background::run(platform::Admission::Immediate, |background| {
        let (runner, _) = captured(background);
        let buckets = runner.buckets();
        let original = runner.graphs.profiles();
        let b0 = &buckets[0];

        // Adopting a partial profile carrying a higher peak updates that bucket's peak while
        // retaining the existing profile table and other buckets' recorded peaks/shadows.
        let mut partial = super::Profiles::default();
        let boosted = original.peak_for(std::slice::from_ref(b0)) + 4096;
        partial.plan_peaks(&std::collections::HashMap::from([(b0.clone(), boosted)]), 0);
        runner.graphs.adopt_profiles(&partial);

        let merged = runner.graphs.profiles();
        assert_eq!(merged.peak_for(std::slice::from_ref(b0)), boosted);
        assert!(
            merged.table(b0).is_some(),
            "adopting peak-only updates must preserve the bucket's profiled table"
        );
        assert_eq!(
            merged.region_bytes_for(INPUTS, &buckets),
            merged.region_bytes(INPUTS)
        );
    });
}

#[test]
fn on_demand_install_enforces_deterministic_lru_bound_and_allows_reinstall() {
    platform::background::run(platform::Admission::Immediate, |background| {
        let mut profiled = TinyRunner::new(Arc::new(crate::modules::kernels::meta_generation(0)));
        profiled.buckets.push(Bucket::decode(1, true));
        profiled.graphs.profile_run(&profiled).unwrap();
        let kernels = generation_of(&profiled, 1);

        let mut runner = TinyRunner::new(Arc::clone(&kernels));
        runner.buckets.push(Bucket::decode(1, true));
        runner.graphs.profile_run(&runner).unwrap();
        let buckets = runner.buckets();
        assert!(buckets.len() >= 3);
        let (b1, b2, b3) = (&buckets[0], &buckets[1], &buckets[2]);
        runner.graphs.set_max_resident_graphs(Some(2));

        let g1 = runner
            .graphs
            .capture(background, &runner, b1, &kernels)
            .unwrap();
        let g2 = runner
            .graphs
            .capture(background, &runner, b2, &kernels)
            .unwrap();
        let g3 = runner
            .graphs
            .capture(background, &runner, b3, &kernels)
            .unwrap();

        runner.graphs.install_on_demand(b1, 1, g1).unwrap();
        runner.graphs.install_on_demand(b2, 1, g2).unwrap();
        assert_eq!(runner.graphs.captured_count(), 2);

        // Installing a 3rd bucket exceeds the cap of 2 and deterministically evicts the oldest (`b1`).
        runner.graphs.install_on_demand(b3, 1, g3).unwrap();
        assert_eq!(runner.graphs.captured_count(), 2);
        assert_eq!(runner.graphs.needs_capture(b1), Some(1));
        assert_eq!(runner.graphs.needs_capture(b2), None);
        assert_eq!(runner.graphs.needs_capture(b3), None);

        // Re-installing the evicted bucket succeeds cleanly and evicts the next-oldest (`b2`).
        let g1_again = runner
            .graphs
            .capture(background, &runner, b1, &kernels)
            .unwrap();
        runner.graphs.install_on_demand(b1, 1, g1_again).unwrap();
        assert_eq!(runner.graphs.captured_count(), 2);
        assert_eq!(runner.graphs.needs_capture(b1), None);
        assert_eq!(runner.graphs.needs_capture(b2), Some(1));
        assert_eq!(runner.graphs.needs_capture(b3), None);

        // Steady-state LRU eviction of launched graphs drains `GraphLifecycle::stream_queue` and
        // returns dropped graphs' leases so `lifecycle.graphs` stays strictly bounded without
        // requiring any `commit()` call.
        for round in 0..64 {
            let bucket = &buckets[round % 3];
            if runner.graphs.needs_capture(bucket).is_some() {
                let captured = runner
                    .graphs
                    .capture(background, &runner, bucket, &kernels)
                    .unwrap();
                runner
                    .graphs
                    .install_on_demand(bucket, 1, captured)
                    .unwrap();
            }
            let mut state = runner.graphs.state.borrow_mut();
            if let Some(bid) = state.lookup_bucket(bucket)
                && let Some(&gid) = state.lifecycle.active().get(&(bid, 1))
                && state
                    .lifecycle
                    .graphs()
                    .get(&gid)
                    .is_some_and(|r| !r.launched)
            {
                let _ = super::update::lc_launch(&mut state.lifecycle, gid);
            }
        }
        let next_bucket = &buckets[64 % 3];
        let captured = runner
            .graphs
            .capture(background, &runner, next_bucket, &kernels)
            .unwrap();
        runner
            .graphs
            .install_on_demand(next_bucket, 1, captured)
            .unwrap();
        let state = runner.graphs.state.borrow();
        assert_eq!(state.graphs.len(), 2);
        assert!(
            state.lifecycle.stream_queue().is_empty(),
            "steady-state LRU eviction must drain stream_queue instead of leaking: len={}",
            state.lifecycle.stream_queue().len()
        );
        assert!(
            state.lifecycle.graphs().len() <= 2,
            "retired graph records must not accumulate across LRU evictions: len={}",
            state.lifecycle.graphs().len()
        );
    });
}

#[test]
fn faulted_front_stream_point_freezes_queue_without_returning_faulted_graph_leases() {
    use hlse_core::graph_lease::{GraphLifecycle, LifecycleInput, StreamItemKind};

    use super::update::{
        StreamDrainQueue, StreamPoll, lc_ack, lc_install, lc_launch, lc_pass_stream,
    };

    let mut lifecycle = GraphLifecycle::new(1);
    lc_ack(&mut lifecycle, LifecycleInput::MapRange { range: 1 }).unwrap();
    lc_ack(&mut lifecycle, LifecycleInput::MapRange { range: 2 }).unwrap();
    lc_install(
        &mut lifecycle,
        LifecycleInput::InstallOnDemand {
            bucket: 0,
            generation: 1,
            ranges: vec![1],
        },
    )
    .unwrap();
    let g1 = *lifecycle.active().get(&(0, 1)).unwrap();
    lc_launch(&mut lifecycle, g1).unwrap();
    lc_ack(&mut lifecycle, LifecycleInput::DropGraph { graph: g1 }).unwrap();

    let mut drains = StreamDrainQueue::new();
    // Point 1 covers `g1`'s launch + drop point (2 entries) and will fault when polled.
    drains.record(lifecycle.stream_queue().len(), false);
    assert_eq!(drains.untracked(lifecycle.stream_queue().len()), 0);

    lc_install(
        &mut lifecycle,
        LifecycleInput::InstallOnDemand {
            bucket: 1,
            generation: 1,
            ranges: vec![2],
        },
    )
    .unwrap();
    let g2 = *lifecycle.active().get(&(1, 1)).unwrap();
    lc_launch(&mut lifecycle, g2).unwrap();
    lc_ack(&mut lifecycle, LifecycleInput::DropGraph { graph: g2 }).unwrap();

    // Point 2 covers `g2`'s entries and reports Ready, sitting strictly behind faulted Point 1.
    drains.record(lifecycle.stream_queue().len(), true);
    let queue_len_before = lifecycle.stream_queue().len();
    assert_eq!(queue_len_before, 4);

    let mut passed = 0usize;
    drains.drain(
        |ready| {
            if ready {
                StreamPoll::Ready
            } else {
                StreamPoll::Faulted
            }
        },
        || match lc_pass_stream(&mut lifecycle) {
            Ok(item) => {
                passed += 1;
                if matches!(item.kind, StreamItemKind::Point) {
                    let _ = lc_ack(
                        &mut lifecycle,
                        LifecycleInput::ReturnLeases { graph: item.graph },
                    );
                }
                true
            }
            Err(_) => false,
        },
    );

    assert!(drains.is_faulted());
    assert_eq!(passed, 0, "must not advance past a faulted front point");
    assert_eq!(
        lifecycle.stream_queue().len(),
        queue_len_before,
        "stream_queue head must remain intact when the front drain point faults"
    );
    assert!(
        lifecycle.is_range_leased(1) && lifecycle.graphs().contains_key(&g1),
        "faulted graph g1 must retain its leases rather than being released prematurely"
    );
    assert!(
        lifecycle.is_range_leased(2) && lifecycle.graphs().contains_key(&g2),
        "graph g2 behind a faulted front must not be released out of FIFO order"
    );
    // Subsequent ready points recorded after a fault stay quarantined without shifting `tracked`.
    drains.record(lifecycle.stream_queue().len(), true);
    drains.drain(
        |_| StreamPoll::Ready,
        || {
            passed += 1;
            true
        },
    );
    assert_eq!(passed, 0);
}

#[test]
fn plan_instantiate_executes_off_worker_in_deterministic_order_and_guards_renewals() {
    platform::background::run(platform::Admission::Immediate, |background| {
        let (runner, serving) = captured(background);
        let buckets = runner.buckets();
        assert!(
            buckets.len() >= 2,
            "test runner must hold at least 2 captured buckets"
        );
        let gen_num = serving.number();
        // Attach real uninstantiated `MetaRecording` executables to every captured graph, marking the
        // last bucket `at_first_replay = true` so we verify eager warm-up filtering.
        let deferred_bucket = buckets.last().unwrap().clone();
        {
            // A capture under a meta context records nothing: its recording is a meta one.
            let meta = ops::Context::meta(None);
            let _meta = meta.enter();
            let mut state = runner.graphs.state.borrow_mut();
            for bucket in &buckets {
                let graph = state.graphs.get_mut(&(bucket.clone(), gen_num)).unwrap();
                let recording = ops::capture(background, &mut || Ok(())).unwrap();
                graph.executable = Some(super::capture::Executable::new(recording, Vec::new()));
                graph.at_first_replay = *bucket == deferred_bucket;
            }
        }

        let device = platform::DeviceId(9_300);
        let plans = runner.graphs.plan_instantiate_on(device).unwrap();
        let mut expected_buckets: Vec<Bucket> = buckets
            .iter()
            .filter(|bucket| **bucket != deferred_bucket)
            .cloned()
            .collect();
        expected_buckets.sort();
        assert_eq!(plans.len(), expected_buckets.len());

        // Execute every plan off-worker on a separate background thread (compile-time proof that
        // `PendingInstantiation` and `InstantiatedGraph` are `Send`), leaving `Graphs` untouched until
        // `install_instantiated` runs.
        let built = std::thread::scope(|scope| {
            background
                .spawn_in(scope, move |background| {
                    plans
                        .into_iter()
                        .map(|plan| plan.execute(background))
                        .collect::<Result<Vec<_>>>()
                })
                .join()
        })
        .expect("off-worker instantiation thread must not panic")
        .unwrap();

        // Before install, the runner's originals remain uninstantiated (abort-safe).
        assert!(runner.graphs.resident().is_empty());

        runner.graphs.install_instantiated(built);

        // Every non-deferred bucket is now instantiated and reported by `resident()`, while the
        // `at_first_replay` bucket remains uninstantiated.
        let resident_buckets: Vec<Bucket> = runner
            .graphs
            .resident()
            .into_iter()
            .map(|(bucket, _)| bucket)
            .collect();
        assert_eq!(resident_buckets, expected_buckets);
        {
            let state = runner.graphs.state.borrow();
            let deferred = state
                .graphs
                .get(&(deferred_bucket.clone(), gen_num))
                .unwrap();
            assert!(deferred.executable.as_ref().unwrap().renewed().is_none());
        }

        // Idempotent once current: planning again produces no work.
        assert!(
            runner
                .graphs
                .plan_instantiate_on(device)
                .unwrap()
                .is_empty()
        );

        // Simulate a concurrent newer renewal already installed on the worker (`renewals = Some(r + 1)`)
        // and verify that an older off-worker batch (`renewals = Some(r)`) cannot regress `renewed()`
        // or overwrite recorded `costs.bytes`.
        let current = crate::profiling::graph_renewals();
        let newer = current + 1;
        let first_bucket = expected_buckets[0].clone();
        {
            let mut state = runner.graphs.state.borrow_mut();
            let graph = state
                .graphs
                .get_mut(&(first_bucket.clone(), gen_num))
                .unwrap();
            graph.costs.bytes = Some(4096);
            graph.executable.as_mut().unwrap().set_renewed(None);
        }
        let stale_plans = runner.graphs.plan_instantiate_on(device).unwrap();
        assert_eq!(stale_plans.len(), 1);
        let stale_built: Vec<_> = stale_plans
            .into_iter()
            .map(|plan| plan.execute(background).unwrap())
            .collect();

        // Advance the worker's installed renewal ahead of `stale_built` before installing `stale_built`.
        {
            let mut state = runner.graphs.state.borrow_mut();
            let graph = state
                .graphs
                .get_mut(&(first_bucket.clone(), gen_num))
                .unwrap();
            graph.executable.as_mut().unwrap().set_renewed(Some(newer));
        }
        runner.graphs.install_instantiated(stale_built);

        {
            let state = runner.graphs.state.borrow();
            let graph = state.graphs.get(&(first_bucket.clone(), gen_num)).unwrap();
            assert_eq!(graph.executable.as_ref().unwrap().renewed(), Some(newer));
            assert_eq!(graph.costs.bytes, Some(4096));
        }

        // Verify that planning a renewal of an already-instantiated stale executable strips the
        // stale `CUgraphExec` immediately (preventing 2x graph VRAM bloat during off-worker
        // instantiation) while preserving `costs.bytes` and refreshing cleanly on install.
        {
            let mut state = runner.graphs.state.borrow_mut();
            let graph = state
                .graphs
                .get_mut(&(first_bucket.clone(), gen_num))
                .unwrap();
            graph
                .executable
                .as_mut()
                .unwrap()
                .set_renewed(Some(current.wrapping_sub(1)));
        }
        let renew_plans = runner.graphs.plan_instantiate_on(device).unwrap();
        assert_eq!(renew_plans.len(), 1);
        {
            let state = runner.graphs.state.borrow();
            let graph = state.graphs.get(&(first_bucket.clone(), gen_num)).unwrap();
            assert_eq!(
                graph.executable.as_ref().unwrap().renewed(),
                None,
                "stale executable must be stripped to template-only immediately upon planning"
            );
            assert_eq!(graph.costs.bytes, Some(4096));
        }
        let renew_built: Vec<_> = renew_plans
            .into_iter()
            .map(|plan| plan.execute(background).unwrap())
            .collect();
        runner.graphs.install_instantiated(renew_built);
        {
            let state = runner.graphs.state.borrow();
            let graph = state.graphs.get(&(first_bucket, gen_num)).unwrap();
            assert_eq!(graph.executable.as_ref().unwrap().renewed(), Some(current));
            assert_eq!(graph.costs.bytes, Some(4096));
        }
    });
}

#[test]
fn replay_preparation_failure_preserves_align_step_and_wakes_union_peer() {
    platform::background::run(platform::Admission::Immediate, |background| {
        use std::sync::Barrier;

        use super::LaunchBarrier;

        let (runner, _) = captured(background);
        let bucket = Bucket::decode(4, true);
        let generation = runner.graphs.generation();
        let key = (bucket.clone(), generation);

        let barrier = Arc::new(LaunchBarrier::new(2));
        runner.graphs.set_union_launch_barrier(Arc::clone(&barrier));
        runner.graphs.mark_step(99);
        runner.graphs.set_align_step(17);

        // Every fallible replay preparation helper (`replay_needs_refresh`, `replay`) must leave
        // `align_step` intact on error so `abort_pending_launch(None)` wakes a sibling rank already
        // waiting on the union barrier.
        assert!(
            runner
                .graphs
                .replay_needs_refresh(&(Bucket::decode(8, true), generation))
                .is_err()
        );
        assert_eq!(runner.graphs.state.borrow().align_step, Some(17));
        assert!(runner.graphs.replay_needs_refresh(&key).is_err());
        assert_eq!(runner.graphs.state.borrow().align_step, Some(17));
        assert!(runner.graphs.prepare_graph_copies(0, &key, 0).is_err());
        assert_eq!(runner.graphs.state.borrow().align_step, Some(17));
        assert!(runner.graphs.replay(&bucket).is_err());
        assert_eq!(runner.graphs.state.borrow().align_step, Some(17));

        // Synchronize the peer thread right before it enters `barrier.enter(17)`, then invoke
        // `abort_pending_launch(None)` (the union-barrier / no-batch-step error path) and verify
        // the peer wakes immediately with `Err` and round 18 still succeeds.
        let peer_ready = Arc::new(Barrier::new(2));
        let peer_barrier = Arc::clone(&barrier);
        let ready_clone = Arc::clone(&peer_ready);
        let peer = std::thread::spawn(move || {
            ready_clone.wait();
            peer_barrier.enter(17).is_err()
        });

        peer_ready.wait();
        runner.graphs.abort_pending_launch(None);
        assert_eq!(runner.graphs.state.borrow().align_step, None);
        assert!(
            peer.join().unwrap(),
            "abort_pending_launch(None) must wake union peer when replay preparation fails"
        );

        let b0 = Arc::clone(&barrier);
        let b1 = Arc::clone(&barrier);
        let next_peer = std::thread::spawn(move || b1.enter(18).is_ok());
        assert!(b0.enter(18).is_ok());
        assert!(next_peer.join().unwrap());
    });
}

#[test]
fn want_bucket_and_first_replay_plan_only_the_requested_deferred_bucket() {
    platform::background::run(platform::Admission::Immediate, |background| {
        let (runner, serving) = captured(background);
        let buckets = runner.buckets();
        assert!(
            buckets.len() >= 2,
            "test runner must hold at least 2 captured buckets"
        );
        let gen_num = serving.number();
        let first_bucket = buckets[0].clone();
        let second_bucket = buckets[1].clone();

        // Install uninstantiated `MetaRecording` executables with `at_first_replay = true` on
        // every bucket, mirroring `MediaRunner::capture_current`.
        {
            let meta = ops::Context::meta(None);
            let _meta = meta.enter();
            let mut state = runner.graphs.state.borrow_mut();
            for bucket in &buckets {
                let graph = state.graphs.get_mut(&(bucket.clone(), gen_num)).unwrap();
                let recording = ops::capture(background, &mut || Ok(())).unwrap();
                graph.executable = Some(super::capture::Executable::new(recording, Vec::new()));
                graph.at_first_replay = true;
                graph.wanted = false;
            }
        }

        let device = platform::DeviceId(9_301);
        runner.graphs.stamp(gen_num);

        // Startup plans nothing while no `at_first_replay` bucket has been demanded yet.
        assert!(
            runner
                .graphs
                .plan_instantiate_on(device)
                .unwrap()
                .is_empty()
        );
        assert!(
            runner
                .graphs
                .needs_first_replay_unconditional(&first_bucket, gen_num)
        );
        assert!(
            runner
                .graphs
                .needs_first_replay_unconditional(&second_bucket, gen_num)
        );

        // Early demand on `first_bucket` (e.g. during `encode`) marks only that bucket wanted so
        // `plan_instantiate_on` instantiates only the active request's shape and leaves all other
        // admitted shapes untouched.
        runner.graphs.want_bucket(&first_bucket);
        let early_plans = runner.graphs.plan_instantiate_on(device).unwrap();
        assert_eq!(early_plans.len(), 1);

        let built: Vec<_> = early_plans
            .into_iter()
            .map(|plan| plan.execute(background).unwrap())
            .collect();
        runner.graphs.install_instantiated(built);

        assert!(
            !runner
                .graphs
                .needs_first_replay_unconditional(&first_bucket, gen_num),
            "installed first-replay bucket must no longer report needs_first_replay"
        );
        assert!(
            runner
                .graphs
                .needs_first_replay_unconditional(&second_bucket, gen_num),
            "unrequested deferred buckets must stay uninstantiated"
        );

        // Single-bucket first-replay planning instantiates `second_bucket` directly when a request
        // reaches step 0 without a prior `want_bucket`, and is idempotent afterwards.
        let direct_plan = runner
            .graphs
            .plan_instantiate_bucket_on(&second_bucket, gen_num, device)
            .unwrap()
            .expect("uninstantiated at_first_replay bucket must produce a direct plan");
        let direct_built = direct_plan.execute(background).unwrap();
        runner.graphs.install_instantiated(vec![direct_built]);
        assert!(
            !runner
                .graphs
                .needs_first_replay_unconditional(&second_bucket, gen_num)
        );
        assert!(
            runner
                .graphs
                .plan_instantiate_bucket_on(&second_bucket, gen_num, device)
                .unwrap()
                .is_none()
        );

        // A post-update renewal bump on an already-instantiated bucket must NOT re-trigger
        // synchronous `needs_first_replay` (online renewal remains asynchronous via `renew-graphs`).
        let previous = crate::profiling::graph_renewals();
        {
            let mut state = runner.graphs.state.borrow_mut();
            let graph = state
                .graphs
                .get_mut(&(first_bucket.clone(), gen_num))
                .unwrap();
            graph
                .executable
                .as_mut()
                .unwrap()
                .set_renewed(Some(previous.saturating_sub(1)));
        }
        assert!(
            !runner
                .graphs
                .needs_first_replay_unconditional(&first_bucket, gen_num),
            "already-instantiated stale buckets must refresh asynchronously, not block step 0"
        );
    });
}

#[test]
fn media_pre_consensus_staging_leaves_driver_gate_open_for_concurrent_plan() {
    use std::sync::Barrier;
    use std::sync::atomic::{AtomicBool, Ordering};

    use super::{LaunchBarrier, StepExecution};

    // Mirrors `MediaRunner::start_captured` / `MediaRunner::compute`: each rank performs its
    // local inward state copy (`stage_captured_state`, which can stall in CUDA's stream
    // pushbuffer for an entire GPU step under `queue_depth >= 2`) BEFORE calling
    // `LaunchBarrier::enter_consensus(step, StepExecution::GraphLaunch)`.
    //
    // While both ranks are blocked inside pre-consensus staging, a concurrent Epoch-2
    // `MediaRunner::plan_load` thread invoking `run_plan_gated` (`GATE.wait_side_a_idle`) and
    // `enter_driver_op` (`PlanningRegion::grow` / `GATE Side B`) must complete immediately without
    // being starved by `GroupHold(GraphSubmit)`.
    let barrier = Arc::new(LaunchBarrier::new(2));
    let staging_entered = Arc::new(Barrier::new(3));
    let plan_done = Arc::new(Barrier::new(3));
    let plan_completed_while_staging = Arc::new(AtomicBool::new(false));

    let mut ranks = Vec::new();
    for _ in 0..2 {
        let barrier = Arc::clone(&barrier);
        let staging_entered = Arc::clone(&staging_entered);
        let plan_done = Arc::clone(&plan_done);
        ranks.push(std::thread::spawn(move || {
            // Phase 1: pre-consensus inward staging (holds ZERO `GATE` locks).
            staging_entered.wait();
            plan_done.wait();

            // Phase 2: collective consensus and brief `GraphSubmit` launch permit.
            let (permit, mode) = barrier
                .enter_consensus(88, StepExecution::GraphLaunch)
                .expect("consensus must succeed once staging finishes");
            assert_eq!(mode, StepExecution::GraphLaunch);
            drop(permit);
        }));
    }

    let planner_entered = Arc::clone(&staging_entered);
    let planner_done = Arc::clone(&plan_done);
    let planner_flag = Arc::clone(&plan_completed_while_staging);
    let planner = std::thread::spawn(move || {
        platform::background::run(platform::Admission::Immediate, |background| {
            // Wait until both media ranks are parked inside pre-consensus staging.
            planner_entered.wait();
            let ran = platform::driver_gate::run_plan_gated(true, || 42_u32);
            assert_eq!(ran, 42);
            let op = platform::driver_gate::enter_driver_op(background, "media_plan_grow");
            drop(op);
            planner_flag.store(true, Ordering::Release);
            planner_done.wait();
        });
    });

    planner
        .join()
        .expect("epoch-2 planner thread must not hang");
    assert!(
        plan_completed_while_staging.load(Ordering::Acquire),
        "epoch-2 plan_load must complete while media ranks are in pre-consensus inward staging"
    );
    for rank in ranks {
        rank.join()
            .expect("media rank must finish consensus launch");
    }
}

/// Regression for generation hot-updates leaving stale `gen=1` launch tables in `state.profiles`
/// for uncaptured cold buckets when all old kernel keys still exist in the committed generation
/// (e.g., switching dispatch between two resident kernels like `mxfp8_gemm -> block_linear`):
/// 1. Raw `Graphs::commit(2)` without staged profiles invalidates uncaptured cold buckets' stale
///    launch tables even when every prior kernel key remains in `gen=2`, so cold capture cleanly
///    re-profiles under `gen=2` with zero `check_profile` mismatch.
/// 2. `stage_profiles` (`Change::Model`) leaves `state.profiles` intact on `rollback`, atomically
///    replaces cold/eager tables on `commit`, and propagates cleanly through `promote_committed`.
/// 3. `stage_retarget_profiles` (`Change::Sources`) retargets uncaptured cold tables so
///    `Graphs::keys()` retains them across consecutive kernel-source updates.
#[test]
fn generation_commit_invalidates_or_updates_uncaptured_cold_profiles_without_check_profile_mismatch()
 {
    platform::background::run(platform::Admission::Immediate, |background| {
        // 1. Start at gen 1 (`deep = false`): profile BOTH `hot` and `cold`, capture ONLY `hot`.
        let profiled = TinyRunner::new(Arc::new(crate::modules::kernels::meta_generation(0)));
        profiled.graphs.profile_run(&profiled).unwrap();
        let gen1 = generation_of(&profiled, 1);

        let runner = TinyRunner::new(Arc::clone(&gen1));
        runner.graphs.adopt_profiles(&profiled.graphs.profiles());
        let hot = Bucket::decode(2, true);
        let cold = Bucket::decode(4, true);
        let gen1_cold_len = runner.graphs.launch_table(&cold).unwrap().len();
        let cold_peak_before = runner
            .graphs
            .profiles()
            .peak_for(std::slice::from_ref(&cold));

        let g_hot_1 = runner
            .graphs
            .capture(background, &runner, &hot, &gen1)
            .unwrap();
        runner.graphs.install(&hot, 1, Some(g_hot_1)).unwrap();
        assert_eq!(runner.graphs.needs_capture(&hot), None);
        assert_eq!(runner.graphs.needs_capture(&cold), Some(1));

        // 2. Advance to gen 2 where the model launches a DIFFERENT kernel sequence (`deep = true`),
        //    while ALL gen 1 kernel keys still exist in `gen2`. Capture and commit ONLY `hot`.
        runner.model.deep.store(true, Ordering::Relaxed);
        let gen2 = Arc::new(gen1.next(2));
        runner
            .graphs
            .prepare(vec![hot.clone()], Arc::clone(&gen2))
            .unwrap();
        let beside2 = runner.capturer(runner.graphs.beside().unwrap()).unwrap();
        beside2
            .graphs()
            .examine(&*beside2, &hot, None, Some(&gen1), &gen2)
            .unwrap();
        let g_hot_2 = beside2
            .graphs()
            .capture(background, &*beside2, &hot, &gen2)
            .unwrap();
        runner.graphs.install(&hot, 2, Some(g_hot_2)).unwrap();
        runner
            .graphs
            .switch_buckets(2, std::slice::from_ref(&hot))
            .unwrap();
        runner.graphs.switch(2).unwrap();
        runner.graphs.commit(2).unwrap();

        // Commit must have invalidated `cold`'s stale gen-1 launch table while preserving sizing.
        assert!(
            runner.graphs.launch_table(&cold).is_none(),
            "commit without staged profiles must invalidate uncaptured cold bucket launch table"
        );
        assert_eq!(
            runner
                .graphs
                .profiles()
                .peak_for(std::slice::from_ref(&cold)),
            cold_peak_before,
            "invalidating a cold launch table must preserve its recorded peak sizing"
        );

        // Cold capture path A: `refresh_profile_if_stale` + `first_uses` + `capture` (worker cold
        // capture path) must re-profile `cold` under gen 2 and succeed with zero mismatch.
        let cold_cap_a = runner.capturer(runner.graphs.beside().unwrap()).unwrap();
        cold_cap_a
            .graphs()
            .refresh_profile_if_stale(&*cold_cap_a, &cold, None, &gen2)
            .unwrap();
        let _ = cold_cap_a
            .graphs()
            .first_uses(&cold, None, &gen2, &FirstUses::default())
            .unwrap();
        let g_cold_2a = cold_cap_a
            .graphs()
            .capture(background, &*cold_cap_a, &cold, &gen2)
            .unwrap();
        assert_eq!(g_cold_2a.table.len(), gen1_cold_len + 1);

        // Cold capture path B: direct `capture` (without `refresh_profile_if_stale`) must also
        // re-profile `cold` under gen 2 cleanly.
        let cold_cap_b = runner.capturer(runner.graphs.beside().unwrap()).unwrap();
        let g_cold_2b = cold_cap_b
            .graphs()
            .capture(background, &*cold_cap_b, &cold, &gen2)
            .unwrap();
        assert_eq!(g_cold_2b.table.len(), gen1_cold_len + 1);

        // 3. `Change::Model` staged profiles: rollback leaves serving profiles intact, and commit
        //    installs the new model's cold-bucket table so `promote_committed` + cold capture match.
        runner.model.deep.store(false, Ordering::Relaxed);
        let gen3 = Arc::new(gen2.next(3));
        let candidate = runner.capturer(runner.graphs.beside().unwrap()).unwrap();
        candidate
            .graphs()
            .forward_launches(&*candidate, &hot, &gen3)
            .unwrap();
        candidate
            .graphs()
            .forward_launches(&*candidate, &cold, &gen3)
            .unwrap();
        candidate.graphs().stamp_profile_generation(3);

        // First test rollback safety: staged profiles must be discarded on rollback.
        runner
            .graphs
            .prepare(vec![hot.clone()], Arc::clone(&gen3))
            .unwrap();
        runner
            .graphs
            .stage_profiles(3, candidate.graphs().profiles());
        runner.graphs.rollback(3).unwrap();
        assert!(
            runner.graphs.launch_table(&cold).is_none(),
            "rollback must discard staged_profiles without mutating serving state.profiles"
        );

        // Now prepare, commit ONLY `hot`, promote `candidate`, and hit `cold` under gen 3.
        runner
            .graphs
            .prepare(vec![hot.clone()], Arc::clone(&gen3))
            .unwrap();
        runner
            .graphs
            .stage_profiles(3, candidate.graphs().profiles());
        let g_hot_3 = candidate
            .graphs()
            .capture(background, &*candidate, &hot, &gen3)
            .unwrap();
        runner.graphs.install(&hot, 3, Some(g_hot_3)).unwrap();
        runner
            .graphs
            .switch_buckets(3, std::slice::from_ref(&hot))
            .unwrap();
        runner.graphs.switch(3).unwrap();
        runner.graphs.commit(3).unwrap();

        assert_eq!(
            runner.graphs.launch_table(&cold).map(|t| t.len()),
            Some(gen1_cold_len),
            "Change::Model commit must adopt staged cold-bucket profile for gen 3"
        );
        candidate
            .graphs()
            .promote_committed(Arc::clone(&gen3), runner.graphs.profiles());
        let g_cold_3 = candidate
            .graphs()
            .capture(background, &*candidate, &cold, &gen3)
            .unwrap();
        assert_eq!(g_cold_3.table.len(), gen1_cold_len);

        // 4. `Change::Sources` staged retarget: uncaptured `cold` table is retargeted on commit so
        //    `Graphs::keys()` carries the replacement module key and drops the superseded key.
        let cold_table_3 = runner.graphs.launch_table(&cold).unwrap();
        let old_key = cold_table_3
            .iter()
            .flat_map(|r| r.key.module_keys.iter())
            .next()
            .cloned()
            .expect("cold table must reference at least one module key");
        let new_key = builder::Key::parse(&"2".repeat(64)).unwrap();
        let replaced_map = std::collections::BTreeMap::from([(old_key.clone(), new_key.clone())]);
        let gen4 = Arc::new(
            gen3.next(4)
                .with_modules([(new_key.clone(), unlaunched_kernel())]),
        );
        runner
            .graphs
            .prepare(vec![hot.clone()], Arc::clone(&gen4))
            .unwrap();
        runner
            .graphs
            .stage_retarget_profiles(4, replaced_map.clone());
        let beside4 = runner.capturer(runner.graphs.beside().unwrap()).unwrap();
        beside4
            .graphs()
            .examine(&*beside4, &hot, None, Some(&gen3), &gen4)
            .unwrap();
        let g_hot_4 = beside4
            .graphs()
            .capture(background, &*beside4, &hot, &gen4)
            .unwrap();
        runner.graphs.install(&hot, 4, Some(g_hot_4)).unwrap();
        runner
            .graphs
            .switch_buckets(4, std::slice::from_ref(&hot))
            .unwrap();
        runner.graphs.switch(4).unwrap();
        runner.graphs.commit(4).unwrap();

        let cold_table_4 = runner
            .graphs
            .launch_table(&cold)
            .expect("Change::Sources commit must retain retargeted cold table");
        assert!(
            cold_table_4
                .iter()
                .flat_map(|r| &r.key.module_keys)
                .any(|k| k == &new_key),
            "retargeted cold table must carry the replacement module key"
        );
        assert!(
            cold_table_4
                .iter()
                .flat_map(|r| &r.key.module_keys)
                .all(|k| k != &old_key),
            "retargeted cold table must contain no superseded gen-3 module key"
        );
        assert!(
            runner
                .graphs
                .keys()
                .iter()
                .flat_map(|r| &r.key.module_keys)
                .any(|k| k == &new_key),
            "Graphs::keys() must expose retargeted cold/eager module keys after commit"
        );
    });
}
