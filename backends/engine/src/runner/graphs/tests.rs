//! `Graphs` without a device: profile runs, captures that record a meta forward, the inputs a
//! replay prepares, bucket choice and the generation state machine with its switch bucket by
//! bucket, over a small causal language model of `nn` modules on meta weights.

use std::borrow::Cow;
use std::cell::{Cell, RefCell};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};

use crate::batch::{Batch, BatchId, BatchOutput, Columns, Shape as BatchShape};
use nn::functional::{WeightOrder, linear};
use nn::{ExpertExchange, TokenBatch};

use crate::memory::pool::Blocks;
use crate::memory::pool::View;
use ops::fill;
use ops::{Generation, Image};
use tensor::{DType, Device, Tensor};

use storage::runtime::GroupId;

use super::{FirstUses, Graphs, Prepared};
use crate::error::{Error, Result};
use crate::memory::tables::BlockTables;
use crate::runner::buckets::Bucket;
use crate::runner::{Forward, Runner};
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

/// A meta weight: a shape and an element type at an address nothing reads.
/// The packages the tests' forwards resolve the base's operators in: the tree's built-in
/// packages, instantiated once for every test of the process.
pub(crate) fn packages() -> Arc<dyn ops::Packages> {
    static TREE: std::sync::OnceLock<Arc<dyn ops::Packages>> = std::sync::OnceLock::new();
    Arc::clone(TREE.get_or_init(|| {
        let builtins = registry::tree_builtins().expect("the tree's built-in packages build");
        crate::modules::packages(builtins, None).expect("the built-in packages instantiate")
    }))
}

/// The tests' normalization: `x` scaled by `gain`, one `elementwise_binary` launch, whose
/// weight a model regains.
pub(crate) fn scaled(x: &Tensor, gain: &Tensor) -> nn::Result<Tensor> {
    Ok(x.broadcast_mul(gain)?)
}

/// The tests' embedding: the rows of `table` the ids name, one `index` launch.
pub(crate) fn embedded(ids: &Tensor, table: &Tensor) -> nn::Result<Tensor> {
    Ok(table.index_select(ids, 0)?)
}

fn weight(address: u64, dims: &[usize]) -> Tensor {
    ops::retained(address, dims, DType::BF16, &ops::meta()).unwrap()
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
}

impl Tiny {
    fn new() -> Self {
        Self {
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
    use crate::memory::context::{AttentionPlanes, ContextLayout, StateField};

    let field = |name: &str| StateField {
        name: name.to_owned(),
        dtype: DType::BF16,
        dims: vec![1, 8],
    };
    let planes = AttentionPlanes {
        layers: 1,
        kv_heads: 1,
        head_dim: 8,
        index_keys: None,
    };
    let keys =
        ContextLayout::appended_planes("kv", (0, 0), planes, vec![field("keys"), field("values")]);
    let arena =
        crate::memory::pool::meta_arena(&[keys], (16, DType::BF16), (1, 1), Default::default())
            .unwrap();
    arena.blocks(0).unwrap()
}

impl Tiny {
    fn embed_input_ids(&self, ids: &Tensor) -> nn::Result<Tensor> {
        embedded(ids, &self.table)
    }

    fn forward(
        &self,
        batch: &TokenBatch,
        _pages: &Blocks,
        _state: Option<&View>,
        _exchange: Option<&ExpertExchange>,
        hidden: &Tensor,
    ) -> nn::Result<Tensor> {
        ops::profiler::range("Decoder", "model.decoder", || {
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
            if self.deep.load(Ordering::Relaxed) {
                return scaled(&normed, &self.gain);
            }
            Ok(normed)
        })
    }

    fn compute_logits(&self, hidden: &Tensor) -> nn::Result<Tensor> {
        linear(hidden, &self.head, None, WeightOrder::NxK)
    }
}

/// A runner of [`Tiny`]: decode buckets of four and of two rows over five input columns.
struct TinyRunner {
    model: Arc<Tiny>,
    functions: Vec<String>,
    graphs: Graphs,
    /// The key bound of the step being prepared: the plain value the model's host value holds.
    bound: Cell<u32>,
    /// The native kernels whose first use the runner's captures rehearsed, as the capture thread
    /// of its device records them.
    used: RefCell<FirstUses>,
}

impl TinyRunner {
    fn new(kernels: Arc<Generation>) -> Self {
        Self {
            model: Arc::new(Tiny::new()),
            functions: vec!["decode".to_owned()],
            graphs: Graphs::meta(kernels, INPUTS),
            bound: Cell::new(16),
            used: RefCell::new(FirstUses::new()),
        }
    }

    /// The first `elements` elements of the input column at `offset`.
    fn column(&self, offset: u64, elements: usize, dtype: DType) -> Result<Tensor> {
        self.graphs.input(offset, elements, dtype)
    }
}

impl Forward for TinyRunner {
    fn buckets(&self) -> Vec<Bucket> {
        vec![Bucket::decode(ROWS as u32, true), Bucket::decode(2, true)]
    }

    fn forward(&self, bucket: &Bucket) -> Result<Vec<Tensor>> {
        let _packages = ops::packages::enter(packages());
        let rows = bucket.rows as usize;
        let batch = TokenBatch {
            token_ids: None,
            token_history: None,
            positions: self.column(POSITIONS, rows, DType::I32)?,
            seq_lens: self.column(LENGTHS, rows, DType::U32)?,
            query_offsets: self.column(OFFSETS, rows + 1, DType::U32)?,
            queries: nn::spans(&self.column(OFFSETS, rows + 1, DType::U32)?)?,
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
        }))
    }

    fn prepare_inputs(&mut self, batch: &Batch, _tables: &BlockTables) -> Result<Bucket> {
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

    fn execute(&mut self, _batch: &Batch, _tables: &BlockTables) -> Result<BatchOutput> {
        Err(Error::State("a runner with no device executes nothing"))
    }
}

/// A decode batch of `ids`, whose model reads keys up to `bound`.
fn batch(ids: &[i32], bound: u32) -> Batch {
    Batch {
        id: BatchId(1),
        group: GroupId(0),
        function: Cow::Borrowed("decode"),
        kernels: 1,
        schedule: 1,
        revision: 0,
        copy_budget: proto::config::DEFAULT_COPY_BUDGET,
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
fn tables() -> BlockTables {
    BlockTables::new(GroupId(0), &[], &[])
}

/// The modules the launch entries `keys` name, of `operator` alone when one is named, each
/// loaded as `kernel`: an entry is the path its call resolved to, its kernel's identity and the
/// key of every module its launch reached (`ops::call`).
pub(crate) fn modules(
    keys: &std::collections::BTreeSet<(std::borrow::Cow<'static, str>, String)>,
    operator: Option<&str>,
    kernel: &Arc<Image>,
) -> Vec<(compile::Key, Arc<Image>)> {
    keys.iter()
        .filter(|(launched, _)| operator.is_none_or(|operator| launched.as_ref() == operator))
        .flat_map(|(_, entry)| entry.split(' ').skip(2))
        .map(|word| (compile::Key::parse(word).unwrap(), Arc::clone(kernel)))
        .collect()
}

/// Generation `number` holding one kernel for every module a profile run of the runner names.
fn generation_of(runner: &TinyRunner, number: u64) -> Arc<Generation> {
    let kernel = unlaunched_kernel();

    Arc::new(
        crate::modules::kernels::generation(number).with_modules(modules(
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
/// it needs it, rehearsed first when it launches a native kernel no earlier rehearsal of the
/// runner ran, and installed in the runner's graphs. Returns, for each bucket, whether it was
/// captured, and whether a rehearsal preceded the capture.
fn captured_beside(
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
        let rehearse = !first.is_empty();
        for kernel in &first {
            runner
                .used
                .borrow_mut()
                .insert(Arc::as_ptr(kernel) as usize, Arc::downgrade(kernel));
        }
        let graph = capture.then(|| {
            instance
                .graphs()
                .capture(&*instance, bucket, kernels)
                .unwrap()
        });

        runner
            .graphs
            .install(bucket, kernels.number(), graph)
            .unwrap();
        examined.push((capture, rehearse));
    }
    examined
}

/// A runner serving generation 1 with both buckets captured, and that generation.
fn captured() -> (TinyRunner, Arc<Generation>) {
    // The keys come from a profile run, which needs no kernel: the first runner states them and
    // the second serves a generation that holds them.
    let profiled = TinyRunner::new(Arc::new(crate::modules::kernels::generation(0)));
    profiled.graphs.profile_run(&profiled).unwrap();
    let serving = generation_of(&profiled, 1);

    let runner = TinyRunner::new(Arc::clone(&serving));
    runner.graphs.profile_run(&runner).unwrap();
    captured_beside(&runner, &runner.buckets(), None, &serving);
    (runner, serving)
}

/// Prepares `next` on `runner` and captures each of its buckets beside the serving graphs, the
/// way a worker and its capture thread do; returns the buckets in the order they were examined
/// and each one's examination.
fn prepared(
    runner: &TinyRunner,
    serving: &Generation,
    next: &Arc<Generation>,
) -> (Vec<Bucket>, Vec<(bool, bool)>) {
    let buckets = runner
        .graphs
        .prepare(runner.buckets(), Arc::clone(next))
        .unwrap();
    let examined = captured_beside(runner, &buckets, Some(serving), next);
    (buckets, examined)
}

/// The generation of the graph a step of `bucket` stamped with kernel generation `stamp`
/// replays, as `prepare_inputs` chooses it.
fn replayed(runner: &mut TinyRunner, rows: usize, stamp: u64) -> (Bucket, Option<u64>) {
    runner.graphs.stamp(stamp);
    let ids: Vec<i32> = (1..=rows as i32).collect();
    let bucket = runner.prepare_inputs(&batch(&ids, 16), &tables()).unwrap();

    let state = runner.graphs.state.borrow();
    let Some(Prepared::Inputs(_, _, generation, _)) = &state.prepared else {
        panic!("inputs are prepared");
    };
    (bucket, *generation)
}

/// The host values the prepared replay's input copies read: the values area of its slot.
fn prepared_values(graphs: &Graphs, bytes: usize) -> Vec<u8> {
    let mut state = graphs.state.borrow_mut();
    let Some(Prepared::Inputs(_, slot, _, _)) = &state.prepared else {
        panic!("inputs are prepared");
    };
    let slot = *slot;
    let (base, length) = state.buffer.as_mut().unwrap().values_ptr(slot);
    assert!(bytes as u64 <= length);

    // SAFETY: the area is `length` bytes of the ring's host memory, which the borrow keeps.
    unsafe { std::slice::from_raw_parts(base, bytes) }.to_vec()
}

fn operators<'a>(table: &'a [(std::borrow::Cow<'static, str>, String, String)]) -> Vec<&'a str> {
    table
        .iter()
        .map(|(operator, _, _)| operator.as_ref())
        .collect()
}

#[test]
fn a_profile_run_states_keys_the_region_and_the_input_copy_bytes() {
    let runner = TinyRunner::new(Arc::new(crate::modules::kernels::generation(0)));
    runner.graphs.profile_run(&runner).unwrap();

    let large = Bucket::decode(ROWS as u32, true);
    let table = runner.graphs.launch_table(&large).unwrap();

    // The operators in the order the forward launches them: the batch's query spans, then the
    // model's embedding gather, the host value's cast, its addition, the normalization's
    // product and the head's product.
    let launched = operators(&table);
    assert_eq!(
        launched,
        [
            "elementwise_binary",
            "index",
            "cast",
            "elementwise_binary",
            "elementwise_binary",
            "gemm"
        ]
    );

    // A launch states the profiler range it was issued in.
    let (_, _, path) = &table[4];
    assert_eq!(path, "model.decoder");
    assert_eq!(table[0].2, "");

    // Two buckets of one model launch the same operators under keys of their own or shared.
    let keys = runner.graphs.keys();
    assert!(
        keys.iter()
            .any(|(operator, _)| *operator == "elementwise_binary")
    );
    assert!(keys.iter().all(|(_, key)| !key.is_empty()));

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

/// A runner of [`Tiny`] whose paired forward of a bucket first fills a row of 512 FP32 elements
/// for each of its rows, a kernel no step of it launches, as a model that keeps a recurrent
/// state copies each row's live state into the block its paired forward advances, and then
/// computes the step's forward.
struct Pairing {
    runner: TinyRunner,
}

impl Forward for Pairing {
    fn buckets(&self) -> Vec<Bucket> {
        self.runner.buckets()
    }

    fn forward(&self, bucket: &Bucket) -> Result<Vec<Tensor>> {
        self.runner.forward(bucket)
    }

    fn paired_forwards(&self, bucket: &Bucket) -> Result<bool> {
        let _packages = ops::packages::enter(packages());
        let staged = ops::empty((bucket.rows as usize, 512), DType::F32)?;
        ops::call::<fill::Fill>(fill::Args {
            destination: ops::operand(&staged)?,
            bits: 0,
        })?;
        self.runner.forward(bucket).map(|_| true)
    }

    fn idle_inputs(&self, bucket: &Bucket, columns: &mut [u8]) -> Result<()> {
        self.runner.idle_inputs(bucket, columns)
    }

    fn graphs(&self) -> &Graphs {
        self.runner.graphs()
    }
}

/// The kernels graphs state for a generation ([`Graphs::keys`]) are every one their buckets'
/// forwards launch, the paired forwards' a shadow pass computes included: as the start's
/// profile run and the graphs that adopt it state them, and as a generation of another model
/// profiles them over a capture instance ([`Graphs::forward_launches`]). No bucket's launch
/// table, which its captures are checked against, holds a paired forward's kernel.
#[test]
fn the_kernels_graphs_state_include_those_of_their_paired_forwards() {
    let fills = |keys: &std::collections::BTreeSet<(Cow<'static, str>, String)>| {
        keys.iter()
            .filter(|(operator, _)| *operator == "fill")
            .count()
    };
    let pairing = Pairing {
        runner: TinyRunner::new(Arc::new(crate::modules::kernels::generation(0))),
    };

    pairing.graphs().profile_run(&pairing).unwrap();
    let keys = pairing.graphs().keys();
    assert!(fills(&keys) > 0, "{keys:?}");
    for bucket in pairing.buckets() {
        let table = pairing.graphs().launch_table(&bucket).unwrap();
        assert!(!operators(&table).contains(&"fill"), "{table:?}");
    }

    // Graphs beside the profiled ones adopt its profiles, and state the same kernels.
    let beside = pairing.graphs().beside().unwrap();
    assert_eq!(beside.keys(), keys);

    // Graphs that profile each bucket under a generation's kernels state its paired forwards'.
    let profiled = Pairing {
        runner: TinyRunner::new(Arc::new(crate::modules::kernels::generation(0))),
    };
    let next = Arc::new(crate::modules::kernels::generation(2));
    for bucket in profiled.buckets() {
        profiled
            .graphs()
            .forward_launches(&profiled, &bucket, &next)
            .unwrap();
    }
    assert!(fills(&profiled.graphs().keys()) > 0);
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
            graphs: Graphs::meta(Arc::new(crate::modules::kernels::generation(0)), 4 * 64 * 2),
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
        let _packages = ops::packages::enter(packages());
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

    fn prepare_inputs(&mut self, _batch: &Batch, _tables: &BlockTables) -> Result<Bucket> {
        Err(Error::State("the runner only profiles"))
    }

    fn execute(&mut self, _batch: &Batch, _tables: &BlockTables) -> Result<BatchOutput> {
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
    assert_eq!(writes.graphs.shadow_peak(0), DIFFERENCES + 8192);

    // A paired forward compares each call as both kernels ran it, so twenty normalizations of
    // four rows, 10240 bytes in all, take the region no more than one of them does.
    let writes = Writes::new(20);
    writes.graphs.profile_run(&writes).unwrap();
    assert_eq!(writes.graphs.shadow_peak(0), DIFFERENCES + 8192);

    // What a paired forward's cache writes write in place beyond the profiled forward's is
    // held beside the largest call.
    assert_eq!(
        writes.graphs.shadow_peak(12_000),
        DIFFERENCES + 8192 + 12_000
    );
}

/// A runner whose step forward writes a view of a whole arena in place, as a recurrent field
/// or a commit's page copies of a step do, and whose paired forward copies the rows' state into
/// scratch pages outside the comparison and then computes over the scratch pages alone.
struct Arena {
    graphs: Graphs,
}

impl Arena {
    /// The F32 elements of the arena: 4 MiB, far beyond what one row's call writes.
    const ELEMENTS: usize = 1 << 20;

    /// Fills `elements` F32 elements of a new tensor in place.
    fn fill(elements: usize) -> Result<()> {
        let written = ops::empty(elements, DType::F32)?;
        ops::call::<fill::Fill>(fill::Args {
            destination: ops::operand(&written)?,
            bits: 0,
        })?;
        Ok(())
    }
}

impl Forward for Arena {
    fn buckets(&self) -> Vec<Bucket> {
        vec![Bucket::decode(4, true)]
    }

    fn forward(&self, _bucket: &Bucket) -> Result<Vec<Tensor>> {
        let _packages = ops::packages::enter(packages());
        Self::fill(Self::ELEMENTS)?;
        Ok(Vec::new())
    }

    fn paired_forwards(&self, bucket: &Bucket) -> Result<bool> {
        let _packages = ops::packages::enter(packages());
        ops::comparison::without_comparison(|| Self::fill(Self::ELEMENTS))?;
        Self::fill(bucket.rows as usize * 512)?;
        Ok(true)
    }

    fn idle_inputs(&self, _bucket: &Bucket, columns: &mut [u8]) -> Result<()> {
        columns.fill(0);
        Ok(())
    }

    fn graphs(&self) -> &Graphs {
        &self.graphs
    }
}

#[test]
fn a_shadow_region_holds_the_largest_call_a_paired_forward_compares() {
    // The paired forward of four rows compares its fill of 4 x 512 F32 elements, 8192 bytes:
    // the region holds the pending differences and those, and neither the arena the step's
    // forward writes in place nor the copy the paired forward makes outside its comparison.
    const DIFFERENCES: u64 = 4096 * 8;
    let arena = Arena {
        graphs: Graphs::meta(Arc::new(crate::modules::kernels::generation(0)), 4 * 64 * 2),
    };
    arena.graphs.profile_run(&arena).unwrap();
    assert_eq!(arena.graphs.shadow_peak(0), DIFFERENCES + 8192);
}

#[test]
fn a_capture_records_the_profile_run_s_launches_and_the_forward_s_input_copies() {
    let (runner, _) = captured();

    for (bucket, bytes) in [(Bucket::decode(4, true), 16), (Bucket::decode(2, true), 8)] {
        let copies = runner.graphs.input_copies(&bucket).unwrap();
        assert_eq!(copies.len(), 1);

        // The one host value is the first copy of the forward: offset zero of the values.
        let (offset, _, length) = copies[0];
        assert_eq!((offset, length), (0, bytes));
    }

    assert_eq!(
        runner.graphs.buckets(),
        [Bucket::decode(2, true), Bucket::decode(4, true)]
    );
}

#[test]
fn a_capture_whose_launches_differ_from_the_profile_run_is_refused() {
    let runner = TinyRunner::new(Arc::new(crate::modules::kernels::generation(0)));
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
    let Err(refused) = instance.graphs().capture(&*instance, &bucket, &kernels) else {
        panic!("a capture whose launches differ from the profile run's is refused");
    };

    assert!(matches!(refused, Error::Invariant(_)), "{refused}");
}

#[test]
fn prepare_inputs_writes_each_replay_s_host_values_where_the_input_copies_read() {
    let (mut runner, _) = captured();
    let bucket = Bucket::decode(4, true);
    let (offset, _, bytes) = runner.graphs.input_copies(&bucket).unwrap()[0];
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
}

#[test]
fn a_matching_step_is_prepared_only_when_it_launches_what_its_graph_captured() {
    let (runner, _) = captured();
    let bucket = Bucket::decode(4, true);
    let prepared = |runner: &TinyRunner| runner.graphs.state.borrow().prepared.is_some();

    // The same launches over the same operands, whatever the step's host values: prepared, with
    // this step's values where the capture's copy reads them.
    runner.bound.set(40);
    assert!(runner.graphs.prepare_matching(&runner, &bucket).unwrap());
    let (_, _, bytes) = runner.graphs.input_copies(&bucket).unwrap()[0];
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
}

#[test]
fn a_step_runs_the_smallest_bucket_that_holds_it() {
    let (mut runner, _) = captured();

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
}

#[test]
fn graphs_with_no_device_replay_nothing() {
    let (mut runner, _) = captured();
    let bucket = runner
        .prepare_inputs(&batch(&[1, 2], 16), &tables())
        .unwrap();

    assert!(matches!(
        runner.graphs.replay(&bucket),
        Err(Error::State(_))
    ));
    assert!(runner.graphs.enter().is_err());
}

/// A shadow batch whose paired forward computes none of its calls is named uncompared, with its
/// bucket and the runner's reason, for as long as the generation is prepared.
#[test]
fn an_unpaired_batch_is_reported_uncompared() {
    let (runner, serving) = captured();
    runner
        .graphs
        .prepare(
            runner.buckets(),
            replacing(&runner, &serving, 2, "elementwise_binary"),
        )
        .unwrap();

    let bucket = runner.buckets()[0].clone();
    runner
        .graphs
        .record_unpaired(&bucket, "its rows hold no scratch page");

    let uncompared = runner.graphs.uncompared();
    assert_eq!(uncompared.len(), 1, "{uncompared:?}");
    assert!(
        uncompared[0].contains(&bucket.to_string()),
        "{uncompared:?}"
    );
    assert!(
        uncompared[0].contains("its rows hold no scratch page"),
        "{uncompared:?}"
    );
}

#[test]
fn a_changed_kernel_is_captured_again_beside_the_serving_graph_and_rehearsed_first() {
    let (runner, serving) = captured();
    let next = replacing(&runner, &serving, 2, "elementwise_binary");

    // Both buckets launch the normalization, whose kernel is another: each is captured again,
    // and the first rehearsed first, since the new kernel is a native entry nothing has used.
    let (buckets, examined) = prepared(&runner, &serving, &next);
    assert_eq!(buckets.len(), 2);
    // Every bucket is captured again; the new image is rehearsed before its first capture, and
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
}

#[test]
fn a_generation_that_changes_no_launched_kernel_keeps_every_graph() {
    let (runner, serving) = captured();

    // Another module that no call of the runner reaches.
    let unlaunched = compile::Key::parse(&"0".repeat(64)).unwrap();
    let next = Arc::new(
        serving
            .next(2)
            .with_modules([(unlaunched, unlaunched_kernel())]),
    );

    let (_, examined) = prepared(&runner, &serving, &next);
    assert!(
        examined
            .iter()
            .all(|&(capture, rehearse)| !capture && !rehearse)
    );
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
}

#[test]
fn a_changed_launch_table_is_captured_again() {
    let (runner, serving) = captured();
    let next = Arc::new(serving.next(2));
    let bucket = Bucket::decode(4, true);

    // The forward itself launches differently for the new generation, under the same kernels:
    // the bucket is captured again, and rehearsed by nothing, since the device ran each of its
    // native kernels' first use when the warm-up rehearsed them.
    runner.model.deep.store(true, Ordering::Relaxed);
    let (_, examined) = prepared(&runner, &serving, &next);
    assert!(
        examined
            .iter()
            .all(|&(capture, rehearse)| capture && !rehearse)
    );

    // The serving graph is untouched until the switch, and the new one serves after it.
    let before = runner.graphs.launch_table(&bucket).unwrap();
    runner.graphs.switch(2).unwrap();
    let after = runner.graphs.launch_table(&bucket).unwrap();
    assert_eq!(after.len(), before.len() + 1);
}

/// A bucket switches to the prepared generation ahead of the others once its capture is
/// installed, and a step replays the newest graph at or below both what its bucket switched to
/// and its batch's kernel stamp: every rank, stamping and switching alike, replays a batch with
/// graphs of one generation.
#[test]
fn a_bucket_switches_ahead_of_the_others_within_its_batches_stamp() {
    let (mut runner, serving) = captured();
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
    captured_beside(&runner, &buckets, Some(&serving), &next);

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
}

/// A rollback while buckets serve from the prepared generation returns every bucket to its kept
/// graph from the next step on, whatever the step's stamp, and releases the rolled-back graphs.
#[test]
fn after_a_rollback_no_step_replays_the_rolled_back_generation() {
    let (mut runner, serving) = captured();
    let next = replacing(&runner, &serving, 2, "elementwise_binary");
    let (buckets, _) = prepared(&runner, &serving, &next);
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
}

#[test]
fn a_rollback_on_trial_serves_the_kept_generation_again() {
    let (runner, serving) = captured();
    let bucket = Bucket::decode(4, true);
    let kept = runner.graphs.launch_table(&bucket).unwrap();

    runner.model.deep.store(true, Ordering::Relaxed);
    let next = replacing(&runner, &serving, 2, "elementwise_binary");
    prepared(&runner, &serving, &next);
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
}

#[test]
fn a_prepared_generation_is_rolled_back_without_touching_the_serving_one() {
    let (runner, serving) = captured();
    let next = replacing(&runner, &serving, 2, "elementwise_binary");
    let buckets = runner
        .graphs
        .prepare(runner.buckets(), Arc::clone(&next))
        .unwrap();
    captured_beside(&runner, &buckets[..1], Some(&serving), &next);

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
}

#[test]
fn a_generation_missing_a_launched_kernel_is_refused() {
    let (runner, serving) = captured();
    let next = Arc::new(crate::modules::kernels::generation(2));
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
}

/// A generation switched to whole before every bucket it captures again was installed and
/// switched serves those from the kept generation's graphs, a batch stamped with it included,
/// until each is installed and switched; it commits once every capture is installed, switching
/// the ones still held.
#[test]
fn a_switch_holds_the_buckets_still_captured_on_the_kept_generation() {
    let (mut runner, serving) = captured();
    let next = replacing(&runner, &serving, 2, "elementwise_binary");
    let (large, small) = (Bucket::decode(4, true), Bucket::decode(2, true));
    runner
        .graphs
        .prepare(vec![large.clone(), small.clone()], Arc::clone(&next))
        .unwrap();
    captured_beside(&runner, std::slice::from_ref(&large), Some(&serving), &next);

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
    captured_beside(&runner, std::slice::from_ref(&small), Some(&serving), &next);
    assert_eq!(replayed(&mut runner, 2, 2), (small.clone(), Some(1)));
    runner.graphs.commit(2).unwrap();
    assert_eq!(replayed(&mut runner, 2, 2), (small, Some(2)));
    assert_eq!(replayed(&mut runner, 3, 2), (large, Some(2)));
}

/// A generation whose forward of a bucket launches the same calls with the same operands keeps
/// the bucket's graph; one whose call reads another tensor under the same keys captures it again,
/// though its launch table is the same.
#[test]
fn a_bucket_is_captured_again_when_a_launch_reads_another_tensor() {
    let (runner, serving) = captured();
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
}

/// The buckets a generation examines come most replayed first: what its switch reaches first.
#[test]
fn a_generation_examines_the_most_replayed_bucket_first() {
    let (runner, serving) = captured();
    runner
        .graphs
        .state
        .borrow_mut()
        .uses
        .insert(Bucket::decode(2, true), 7);

    let order = runner
        .graphs
        .prepare(
            runner.buckets(),
            replacing(&runner, &serving, 2, "elementwise_binary"),
        )
        .unwrap();
    assert_eq!(order, [Bucket::decode(2, true), Bucket::decode(4, true)]);
}

#[test]
fn an_input_tensor_lies_inside_the_runner_s_input_block() {
    let runner = TinyRunner::new(Arc::new(crate::modules::kernels::generation(0)));

    assert!(runner.graphs.input(IDS, ROWS, DType::U32).is_ok());
    // Unaligned, and past the block.
    assert!(runner.graphs.input(4, ROWS, DType::U32).is_err());
    assert!(runner.graphs.input(OFFSETS, 65, DType::U32).is_err());
}
