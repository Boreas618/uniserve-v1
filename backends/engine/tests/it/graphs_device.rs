//! `Graphs` on a device: a capture launches what its profile run stated and a replay computes
//! what the eager forward computes; a replay's columns and host values reach the device through
//! the input buffer; a generation is planned and captured on a thread beside the one that
//! replays, switched to bucket by bucket and whole, and rolled back.
//!
//! Every case needs GPU 0; the cases that launch kernels compile their modules through the
//! tree's compile environment. A case runs on a thread `platform::background::run` started:
//! its loads, allocations, captures and instantiations take that thread's capability, and the
//! thread that captures beside the replays holds one of its own (`Background::spawn_in`). A
//! replay takes none and replays only an instantiated graph, so a case instantiates the graphs
//! it installed (`Graphs::instantiate`) before it replays them. Run them on a GPU host:
//!
//! ```text
//! cargo test -p engine --test graphs_device -- --ignored --test-threads 1
//! ```

// The helpers below unwrap, as tests do (`clippy.toml`).

use super::device;

use engine::storage::pool::Blocks;
use engine::storage::pool::View;
use std::borrow::Cow;
use std::cell::Cell;
use std::sync::Arc;

use engine::batch::{BatchId, BatchOutput, Columns, ScheduleOutput, Shape as BatchShape};
use engine::runner::buckets::Bucket;
use engine::runner::graphs::{FirstUses, Graph, Graphs, Launches};
use engine::runner::{Forward, Runner};
use engine::storage::pool::PageTable;
use engine::worker::{Error, Result};
use ops::Generation;
use ops::gemm::WeightOrder;
use ops::{ExpertExchange, ForwardBatch};
use platform::{Background, DeviceAllocation, Stream};
use storage::runtime::GroupId;
use tensor::{DType, Device, Tensor};

use device::{DEVICE, Kernels, TestResult};

/// Whether a bucket is captured (`Graphs::examine`), and whether a planning walk precedes its capture
/// (`Graphs::first_uses`).
type Examination = (bool, bool);

const VOCABULARY: usize = 32;
const HIDDEN: usize = 16;
const ROWS: usize = 4;

/// The bytes of one column of the runner's input tensors, and the offsets of its columns.
const COLUMN: u64 = 256;
const IDS: u64 = 0;
const POSITIONS: u64 = COLUMN;
const SLOTS: u64 = 2 * COLUMN;
const LENGTHS: u64 = 3 * COLUMN;
const OFFSETS: u64 = 4 * COLUMN;
const INPUTS: u64 = 5 * COLUMN;

/// The table's row `id` holds `id + column / HIDDEN`, the gain is one half everywhere, and the
/// head's row `token` holds `(token % 5) / 4`: values a host computation reproduces exactly.
fn table_values() -> Vec<f32> {
    (0..VOCABULARY * HIDDEN)
        .map(|index| (index / HIDDEN) as f32 + (index % HIDDEN) as f32 / HIDDEN as f32)
        .collect()
}

fn head_values() -> Vec<f32> {
    (0..VOCABULARY * HIDDEN)
        .map(|index| ((index / HIDDEN) % 5) as f32 / 4.0)
        .collect()
}

/// A causal language model of three `nn` operators and one host value.
struct Tiny {
    table: Tensor,
    gain: Tensor,
    head: Tensor,
    /// The device memory the weights are over, when they are on a device.
    _memory: Vec<std::sync::Arc<DeviceAllocation>>,
}

impl Tiny {
    /// The model over meta weights: what a profile run loads.
    fn meta() -> Self {
        let weight =
            |address: u64, dims: &[usize]| ops::meta_at(address, dims, DType::F32).unwrap();

        Self {
            table: weight(0x1_0000, &[VOCABULARY, HIDDEN]),
            gain: weight(0x2_0000, &[HIDDEN]),
            head: weight(0x3_0000, &[VOCABULARY, HIDDEN]),
            _memory: Vec::new(),
        }
    }

    /// The model over weights on the device.
    fn on_device(background: &Background, stream: &Stream) -> TestResult<Self> {
        let (table_memory, table) =
            device::weight(background, stream, &table_values(), &[VOCABULARY, HIDDEN])?;
        let (gain_memory, gain) = device::weight(background, stream, &[0.5; HIDDEN], &[HIDDEN])?;
        let (head_memory, head) =
            device::weight(background, stream, &head_values(), &[VOCABULARY, HIDDEN])?;

        Ok(Self {
            table,
            gain,
            head,
            _memory: vec![table_memory, gain_memory, head_memory],
        })
    }

    /// The model over host weights: the reference a device result is compared with.
    fn on_host() -> TestResult<Self> {
        let cpu = Device::Cpu;

        Ok(Self {
            table: Tensor::from_vec(table_values(), (VOCABULARY, HIDDEN), &cpu)?,
            gain: Tensor::from_vec(vec![0.5_f32; HIDDEN], HIDDEN, &cpu)?,
            head: Tensor::from_vec(head_values(), (VOCABULARY, HIDDEN), &cpu)?,
            _memory: Vec::new(),
        })
    }
}

/// An appended context the test model attends over none of: one layer of one head of 8 F32
/// elements, over an arena of no device.
fn unread() -> Blocks {
    use engine::storage::context::{ContextLayout, StateField};

    let field = |name: &str| StateField {
        name: name.to_owned(),
        dtype: DType::F32,
        dims: vec![1, 8],
    };
    let keys =
        ContextLayout::appended_planes("kv", (0, 0), 1, vec![field("keys"), field("values")]);
    let arena =
        engine::storage::pool::meta_arena(&[keys], (16, DType::F32), (1, 1), Default::default())
            .expect("an arena of no device");
    arena.blocks(0).expect("its context")
}

impl Tiny {
    fn embed_input_ids(&self, ids: &Tensor) -> ops::Result<Tensor> {
        Ok(self.table.index_select(ids, 0)?)
    }

    fn forward(
        &self,
        batch: &ForwardBatch,
        _pages: &Blocks,
        _state: Option<&View>,
        _exchange: Option<&ExpertExchange>,
        hidden: &Tensor,
    ) -> ops::Result<Tensor> {
        // A host value whose shape follows from the bucket and whose value is the step's.
        let bound = vec![batch.max_kv_len as f32; batch.tokens()];
        let bound = Tensor::from_vec(bound, (batch.tokens(), 1), &Device::Cpu)?
            .to_device(hidden.device())?;

        let shifted = hidden.broadcast_add(&bound)?;
        Ok(shifted.broadcast_mul(&self.gain)?)
    }

    fn compute_logits(&self, hidden: &Tensor) -> ops::Result<Tensor> {
        linear(hidden, &self.head, WeightOrder::NxK)
    }
}

/// Dense projection `x · weightᵀ` through `ops::gemm::Gemm` on device (or `matmul` on CPU for
/// host reference checks in device graph integration tests).
fn linear(x: &Tensor, weight: &Tensor, order: WeightOrder) -> ops::Result<Tensor> {
    if matches!(x.device(), Device::Cpu) {
        return Ok(match order {
            WeightOrder::NxK => x.matmul(&weight.t()?)?,
            WeightOrder::KxN => x.matmul(weight)?,
        });
    }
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

/// The model's batch over five index columns of `rows` rows.
fn token_batch(columns: [Tensor; 5], rows: usize, bound: u32) -> ForwardBatch {
    let [ids, positions, _, seq_lens, query_offsets] = columns;

    ForwardBatch {
        token_ids: None,
        token_history: None,
        positions,
        seq_lens,
        queries: ops::spans(&query_offsets).expect("the rows' spans"),
        query_offsets,
        logits_rows: ids,
        decode: true,
        page_size: 16,
        num_tokens: rows as u32,
        max_kv_len: bound,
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
    }
}

/// The logits of `ids` under key bound `bound`, computed on the host by the model's own
/// functions on CPU tensors.
fn host_logits(ids: &[u32], bound: u32) -> TestResult<Vec<Vec<f32>>> {
    let model = Tiny::on_host()?;
    let cpu = Device::Cpu;
    let rows = ids.len();
    let column = |dtype: DType, elements: usize| Tensor::zeros(elements, dtype, &cpu);

    let ids = Tensor::from_vec(ids.to_vec(), rows, &cpu)?;
    let batch = token_batch(
        [
            ids.clone(),
            column(DType::I32, rows)?,
            column(DType::U32, rows)?,
            column(DType::U32, rows)?,
            column(DType::U32, rows + 1)?,
        ],
        rows,
        bound,
    );

    let hidden = model.embed_input_ids(&ids)?;
    let hidden = model.forward(&batch, &unread(), None, None, &hidden)?;
    Ok(model.compute_logits(&hidden)?.to_vec2::<f32>()?)
}

/// A runner of [`Tiny`]: decode buckets of four and of two rows.
struct TinyRunner {
    model: Arc<Tiny>,
    graphs: Graphs,
    /// The key bound of the step being prepared.
    bound: Cell<u32>,
}

impl TinyRunner {
    fn column(&self, offset: u64, elements: usize, dtype: DType) -> Result<Tensor> {
        self.graphs.input(offset, elements, dtype)
    }

    /// The logits the graphs' last step of `rows` rows left in `outputs`.
    fn read(&self, outputs: &[Tensor], rows: usize) -> TestResult<Vec<Vec<f32>>> {
        self.graphs.wait()?;
        let _guard = self.graphs.enter()?;

        let logits = outputs[0].to_vec2::<f32>()?;
        Ok(logits[..rows].to_vec())
    }
}

impl Forward for TinyRunner {
    fn buckets(&self) -> Vec<Bucket> {
        vec![
            Bucket::step(
                "decode",
                engine::batch::StepMode::DECODE_GREEDY,
                ROWS as u32,
                ROWS as u32,
            ),
            Bucket::step("decode", engine::batch::StepMode::DECODE_GREEDY, 2, 2),
        ]
    }

    fn forward(&self, bucket: &Bucket) -> Result<Vec<Tensor>> {
        let rows = bucket.rows as usize;
        let ids = self.column(IDS, rows, DType::U32)?;
        let batch = token_batch(
            [
                ids.clone(),
                self.column(POSITIONS, rows, DType::I32)?,
                self.column(SLOTS, rows, DType::U32)?,
                self.column(LENGTHS, rows, DType::U32)?,
                self.column(OFFSETS, rows + 1, DType::U32)?,
            ],
            rows,
            self.bound.get(),
        );
        batch.check()?;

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
        device::packages()
    }
}

impl Runner for TinyRunner {
    fn functions(&self) -> &[String] {
        static FNS: std::sync::OnceLock<Vec<String>> = std::sync::OnceLock::new();
        FNS.get_or_init(|| vec!["decode".to_owned()])
    }

    fn capturer(&self, graphs: Graphs) -> Result<Box<dyn Forward>> {
        Ok(Box::new(Self {
            model: Arc::clone(&self.model),
            graphs,
            bound: Cell::new(16),
        }))
    }

    fn prepare_inputs(&mut self, batch: &ScheduleOutput, _tables: &PageTable) -> Result<Bucket> {
        let bucket = self
            .graphs
            .select(|bucket| bucket.holds(&batch.shape))
            .ok_or_else(|| Error::Invalid(format!("no bucket holds {}", batch.shape)))?;

        self.bound.set(batch.columns.max_kv_len);
        self.graphs.prepare_inputs(&*self, &bucket, |columns| {
            columns.fill(0);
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
        Err(Error::State("the cases drive the graphs themselves"))
    }
}

/// A decode batch of `ids`, whose model reads keys up to `bound`.
fn batch(ids: &[u32], bound: u32) -> ScheduleOutput {
    ScheduleOutput {
        id: BatchId(1),
        group: GroupId(0),
        function: Cow::Borrowed("decode"),
        kernels: 1,
        schedule: 1,
        revision: 0,
        copy_budget: 0,
        shape: BatchShape::step(
            "decode",
            engine::batch::StepMode::DECODE_GREEDY,
            ids.len() as u32,
            ids.len() as u32,
        ),
        requests: Vec::new(),
        columns: Columns {
            input_ids: ids.iter().map(|id| *id as i32).collect(),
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

/// A runner on the device with both buckets captured, the compile jobs its modules come from and
/// the region its graphs address.
struct Bench {
    runner: TinyRunner,
    serving: Arc<Generation>,
    kernels: Kernels,
    /// The native kernels whose first use the bench's planning walks planned on the device.
    used: FirstUses,
    /// The runner's region, which its graphs and tensors lease.
    region: std::sync::Arc<DeviceAllocation>,
    /// The stream the runner's graphs replay on.
    stream: Stream,
    /// Page-locked readback staging reserved for the bench's host downloads (`to_vec2`).
    staging: platform::PinnedReservation,
}

impl Bench {
    /// The bench, its graphs captured and instantiated with `background` before any step.
    fn open(background: &Background) -> TestResult<Self> {
        // The profile run states the keys and the peaks before anything touches the device,
        // under the base keyed for it.
        let mut kernels = Kernels::open()?;
        let profiled = TinyRunner {
            model: Arc::new(Tiny::meta()),
            graphs: Graphs::meta(Arc::new(engine::modules::generation(0)), INPUTS),
            bound: Cell::new(16),
        };
        profiled.graphs.profile_run(&profiled)?;

        let serving = kernels.generation(background, 1, &profiled.graphs.keys())?;

        let stream = Stream::with_least_priority(DEVICE)?;
        let region = std::sync::Arc::new(DeviceAllocation::linear(
            background,
            DEVICE,
            profiled.graphs.peak() as usize,
        )?);
        let range = region.lease();

        let runner = TinyRunner {
            model: Arc::new(Tiny::on_device(background, &stream)?),
            graphs: Graphs::new(
                background,
                stream.clone(),
                Arc::clone(&serving),
                range,
                (0, INPUTS),
                profiled.graphs.input_peak(),
                2,
            )?,
            bound: Cell::new(16),
        };
        // The device's runner takes the one profile pass, as a rank's serving runner does.
        runner.graphs.adopt_profiles(&profiled.graphs.profiles());
        let mut used = FirstUses::new();
        for bucket in runner.buckets() {
            let graph = beside(background, &runner, &bucket, None, &serving, &mut used)?;
            runner.graphs.install(&bucket, 1, graph)?;
        }
        // A worker's warm-up ends with the instantiation of every graph it captured.
        runner.graphs.instantiate(background)?;

        // Host readbacks (`outputs[0].to_vec2::<f32>()`) carve page-locked staging via
        // `platform::copy_to_host_reserved`; reserve the exact size of one full logit matrix.
        let staging = platform::reserve_pinned(
            background,
            DEVICE,
            ROWS * VOCABULARY * std::mem::size_of::<f32>(),
        )?;

        Ok(Self {
            runner,
            serving,
            kernels,
            used,
            region,
            stream,
            staging,
        })
    }

    /// Reads the logits of `rows` rows from `outputs` under this bench's staging reservation.
    fn read(&self, outputs: &[Tensor], rows: usize) -> TestResult<Vec<Vec<f32>>> {
        let _staging = self.staging.enter();
        self.runner.read(outputs, rows)
    }

    /// One replayed step of `ids` under `bound`: its logits.
    fn step(&mut self, ids: &[u32], bound: u32) -> TestResult<Vec<Vec<f32>>> {
        let _staging = self.staging.enter();
        let bucket = self.runner.prepare_inputs(&batch(ids, bound), &tables())?;
        let outputs = self.runner.graphs.replay(&bucket)?;
        self.runner.read(&outputs, ids.len())
    }
}

/// What a worker's capture thread makes of `bucket` of `runner` for generation `kernels` beside
/// `serving` (`None` at warm-up): a capture instance of the runner's forward examines it, a
/// planning instance plans it when it launches a native kernel whose first use `used` does
/// not hold, and the capture instance captures it. `None` for a bucket that keeps its graph.
fn beside(
    background: &Background,
    runner: &dyn Runner,
    bucket: &Bucket,
    serving: Option<&Generation>,
    kernels: &Arc<Generation>,
    used: &mut FirstUses,
) -> Result<Option<Graph>> {
    let (capture, planning) = instances(background, runner)?;
    let held = serving.and_then(|_| runner.graphs().served_launches(bucket));
    let examination = examined(&*capture, bucket, (held.as_ref(), serving), kernels, used)?;
    capture_examined(
        background,
        (&*capture, &*planning),
        bucket,
        examination,
        kernels,
    )
}

/// What a capture thread finds of `bucket` for generation `kernels` beside `serving`, whose graph
/// of it launches `held`: whether it is captured again, and whether a planning walk plans a native
/// kernel's first use before the capture, which `used` (the device's kernels whose first use ran)
/// then records.
fn examined(
    capture: &dyn Forward,
    bucket: &Bucket,
    (held, serving): (Option<&Launches>, Option<&Generation>),
    kernels: &Arc<Generation>,
    used: &mut FirstUses,
) -> Result<Examination> {
    let graphs = capture.graphs();
    let captured = graphs.examine(capture, bucket, held, serving, kernels)?;
    let first = match captured {
        true => graphs.first_uses(bucket, serving, kernels, used)?,
        false => Vec::new(),
    };
    for kernel in &first {
        used.insert(Arc::as_ptr(kernel) as usize, Arc::downgrade(kernel));
    }
    Ok((captured, !first.is_empty()))
}

/// The capture and planning instances of `runner`'s forward, as its worker makes them.
fn instances(
    background: &Background,
    runner: &dyn Runner,
) -> Result<(Box<dyn Forward>, Box<dyn Forward>)> {
    let graphs = runner.graphs();
    Ok((
        runner.capturer(graphs.beside()?)?,
        runner.capturer(graphs.planning(background, &runner.buckets())?)?,
    ))
}

/// The graph `examination` (whether to capture, whether to plan first) asks of `bucket`.
fn capture_examined(
    background: &Background,
    (capture, planning): (&dyn Forward, &dyn Forward),
    bucket: &Bucket,
    (capture_it, plan): Examination,
    kernels: &Arc<Generation>,
) -> Result<Option<Graph>> {
    if !capture_it {
        return Ok(None);
    }
    if plan {
        planning
            .graphs()
            .plan(background, planning, bucket, kernels)?;
    }
    let graph = capture
        .graphs()
        .capture(background, capture, bucket, kernels)?;
    Ok(Some(graph))
}

/// Whether two logit matrices agree within the rounding of an FP32 normalization and product.
fn close(left: &[Vec<f32>], right: &[Vec<f32>]) -> bool {
    left.len() == right.len()
        && left.iter().zip(right).all(|(left, right)| {
            left.iter()
                .zip(right)
                .all(|(left, right)| (left - right).abs() <= 1e-4 * right.abs().max(1.0))
        })
}

/// A runner whose forward launches nothing: its outputs are a host value moved to the device
/// and one of its input columns.
struct Copies {
    graphs: Graphs,
    value: Cell<f32>,
}

impl Forward for Copies {
    fn buckets(&self) -> Vec<Bucket> {
        vec![Bucket::step(
            "decode",
            engine::batch::StepMode::DECODE_GREEDY,
            ROWS as u32,
            ROWS as u32,
        )]
    }

    fn forward(&self, bucket: &Bucket) -> Result<Vec<Tensor>> {
        let rows = bucket.rows as usize;
        let ids = self.graphs.input(IDS, rows, DType::U32)?;
        let value = Tensor::from_vec(vec![self.value.get(); rows], rows, &Device::Cpu)?
            .to_device(ids.device())?;

        Ok(vec![value, ids])
    }

    fn idle_inputs(&self, _bucket: &Bucket, columns: &mut [u8]) -> Result<()> {
        columns.fill(0);
        Ok(())
    }

    fn graphs(&self) -> &Graphs {
        &self.graphs
    }

    fn packages(&self) -> std::sync::Arc<dyn ops::Packages> {
        device::packages()
    }
}

impl Runner for Copies {
    fn functions(&self) -> &[String] {
        static FNS: std::sync::OnceLock<Vec<String>> = std::sync::OnceLock::new();
        FNS.get_or_init(|| vec!["decode".to_owned()])
    }

    fn capturer(&self, graphs: Graphs) -> Result<Box<dyn Forward>> {
        Ok(Box::new(Self {
            graphs,
            value: Cell::new(0.0),
        }))
    }

    fn prepare_inputs(&mut self, batch: &ScheduleOutput, _tables: &PageTable) -> Result<Bucket> {
        let bucket = Bucket::step(
            "decode",
            engine::batch::StepMode::DECODE_GREEDY,
            ROWS as u32,
            ROWS as u32,
        );

        self.value.set(batch.columns.max_kv_len as f32);
        self.graphs.prepare_inputs(&*self, &bucket, |columns| {
            for (index, id) in batch.columns.input_ids.iter().enumerate() {
                columns[4 * index..4 * index + 4].copy_from_slice(&id.to_ne_bytes());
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
        Err(Error::State("the cases drive the graphs themselves"))
    }
}

#[test]
#[ignore = "[hw:gpu1] requires a GPU"]
fn a_replay_copies_its_columns_and_its_host_values_to_the_device() -> TestResult {
    platform::background::run(platform::Admission::Immediate, |background| {
        let stream = Stream::with_least_priority(DEVICE)?;
        let region = std::sync::Arc::new(DeviceAllocation::linear(background, DEVICE, 1 << 20)?);
        let range = region.lease();

        // Three slots and five replays: a slot is taken again once the stream passed its copies.
        let mut runner = Copies {
            graphs: Graphs::new(
                background,
                stream,
                Arc::new(engine::modules::meta_generation(1)),
                range,
                (0, COLUMN),
                COLUMN,
                3,
            )?,
            value: Cell::new(0.0),
        };
        let bucket = runner.buckets()[0].clone();
        let graph = beside(
            background,
            &runner,
            &bucket,
            None,
            &Arc::new(engine::modules::meta_generation(1)),
            &mut FirstUses::new(),
        )?;
        runner.graphs.install(&bucket, 1, graph)?;
        runner.graphs.instantiate(background)?;

        // The graph launches no kernel and has one input copy: the host value.
        assert!(runner.graphs.launch_table(&bucket).unwrap().is_empty());
        assert_eq!(runner.graphs.input_copies(&bucket).unwrap().len(), 1);

        // Host readbacks (`outputs[0].to_vec1`, `outputs[1].to_vec1`) carve page-locked staging
        // via `platform::copy_to_host_reserved`; reserve one column's bytes on GPU 0.
        let staging =
            platform::reserve_pinned(background, DEVICE, ROWS * std::mem::size_of::<f32>())?;
        let _staging = staging.enter();

        for step in 0..5_u32 {
            let ids: Vec<u32> = (0..ROWS as u32).map(|row| 10 * step + row).collect();
            let prepared = runner.prepare_inputs(&batch(&ids, 100 + step), &tables())?;
            let outputs = runner.graphs.replay(&prepared)?;

            runner.graphs.wait()?;
            let _guard = runner.graphs.enter()?;
            assert_eq!(outputs[0].to_vec1::<f32>()?, [(100 + step) as f32; ROWS]);
            assert_eq!(outputs[1].to_vec1::<u32>()?, ids);
        }
        Ok(())
    })
}

#[test]
#[ignore = "[hw:gpu1] requires a GPU"]
fn a_replay_computes_what_the_eager_forward_and_the_host_formula_compute() -> TestResult {
    platform::background::run(platform::Admission::Immediate, |background| {
        let mut bench = Bench::open(background)?;

        // The capture launched the profile run's keys, or it would have been refused; the
        // launch tables of the two are the same launches.
        for bucket in bench.runner.buckets() {
            let captured = bench.runner.graphs.launch_table(&bucket).unwrap();
            assert!(!captured.is_empty());
        }

        // Every forward counts each launch of its table under its operator and key, a replay
        // and an eager forward of one bucket alike.
        let mut launched = std::collections::BTreeMap::new();
        bench.runner.graphs.take_kernels();
        for (ids, bound) in [(vec![3_u32, 7, 11, 2], 32_u32), (vec![5, 9], 48)] {
            let replayed = bench.step(&ids, bound)?;

            // The same step run eagerly, with no graph.
            let bucket = bench
                .runner
                .prepare_inputs(&batch(&ids, bound), &tables())?;
            let outputs = bench.runner.graphs.eager(&bench.runner, &bucket)?;
            let eager = bench.read(&outputs, ids.len())?;
            assert_eq!(replayed, eager);

            assert!(close(&replayed, &host_logits(&ids, bound)?));
            for record in bench.runner.graphs.launch_table(&bucket).unwrap() {
                let launch = proto::report::KernelLaunch {
                    operator: record.operator.into_owned(),
                    kernel: record.key.to_string(),
                };
                *launched.entry(launch).or_insert(0_u64) += 2;
            }
        }
        assert_eq!(bench.runner.graphs.take_kernels(), launched);
        assert!(bench.runner.graphs.take_kernels().is_empty());
        Ok(())
    })
}

/// A graph keeps the memory it captured: once its owner let go of the runner's region, the
/// region stays allocated while the graphs captured over it exist, and is freed after they are
/// dropped and the device passed their last replay.
#[test]
#[ignore = "[hw:gpu1] requires a GPU"]
fn a_region_outlives_its_graphs() -> TestResult {
    platform::background::run(platform::Admission::Immediate, |background| {
        let bench = Bench::open(background)?;
        let Bench {
            mut runner,
            region,
            stream,
            ..
        } = bench;
        let ids = [3_u32, 7, 11, 2];
        let bucket = runner.prepare_inputs(&batch(&ids, 32), &tables())?;
        runner.graphs.replay(&bucket)?;
        stream.synchronize()?;

        // The owner lets go of the region; the graphs and the tensors over it hold its lease.
        let weak = std::sync::Arc::downgrade(&region);
        drop(region);
        platform::reclaim::flush(background)?;
        assert!(weak.upgrade().is_some());

        // The graphs are dropped: once the device passed their last replay, their leases return
        // and the region is freed. (That the return waits for the replay is the recording's own
        // test, `ops/tests/lease.rs`.)
        let bucket = runner.prepare_inputs(&batch(&ids, 32), &tables())?;
        runner.graphs.replay(&bucket)?;
        drop(runner);

        // Once the device passed the replay, the graphs' leases return and the region is freed.
        stream.synchronize()?;
        platform::reclaim::flush(background)?;
        assert!(weak.upgrade().is_none());
        Ok(())
    })
}

/// A generation of the same modules loaded again holds other kernels under every key: every
/// bucket is captured again on a thread beside the one that replays, the first planned before
/// its capture (the product, a native entry of the generation, runs its first use there) and the
/// second captured at once, and the steps replayed meanwhile compute what they computed.
#[test]
#[ignore = "[hw:gpu1] requires a GPU"]
fn a_generation_is_captured_beside_the_steps_switched_bucket_by_bucket_and_rolled_back()
-> TestResult {
    platform::background::run(platform::Admission::Immediate, |background| {
        let mut bench = Bench::open(background)?;
        let ids = [4_u32, 8, 15, 16];
        let served = bench.step(&ids, 24)?;

        let keys = bench.runner.graphs.keys();
        let next = bench.kernels.generation(background, 2, &keys)?;
        let buckets = bench
            .runner
            .graphs
            .prepare(bench.runner.buckets(), Arc::clone(&next))?;
        assert_eq!(buckets.len(), 2);

        // The capture thread's work, on a thread of its own with a capability of its own, while
        // this one replays steps.
        let (capture, planning) = instances(background, &bench.runner)?;
        let held: Vec<_> = buckets
            .iter()
            .map(|bucket| bench.runner.graphs.served_launches(bucket))
            .collect();
        let serving = Arc::clone(&bench.serving);
        // The capture thread holds the device's record of first uses while it captures.
        let mut used = std::mem::take(&mut bench.used);
        let (buckets_ref, held, next_ref, used_ref) = (&buckets, &held, &next, &mut used);
        let captured =
            std::thread::scope(|scope| -> TestResult<Vec<(Examination, Option<Graph>)>> {
                // The instances move to the capture thread, as a worker's do.
                let thread = background.spawn_in(
                    scope,
                    move |background| -> Result<Vec<(Examination, Option<Graph>)>> {
                        let context = platform::PrimaryContext::retain(DEVICE)?;
                        let _current = context.enter()?;

                        let mut graphs = Vec::new();
                        for (bucket, held) in buckets_ref.iter().zip(held) {
                            let examination = examined(
                                &*capture,
                                bucket,
                                (held.as_ref(), Some(&serving)),
                                next_ref,
                                used_ref,
                            )?;
                            let graph = capture_examined(
                                background,
                                (&*capture, &*planning),
                                bucket,
                                examination,
                                next_ref,
                            )?;
                            graphs.push((examination, graph));
                        }
                        Ok(graphs)
                    },
                );

                while !thread.is_finished() {
                    assert_eq!(bench.step(&ids, 24)?, served);
                }
                Ok(thread.join().expect("the capture thread")?)
            })?;

        bench.used = used;
        for (index, (bucket, (examination, graph))) in buckets.iter().zip(captured).enumerate() {
            assert_eq!(examination, (true, index == 0), "{bucket}");
            bench.runner.graphs.install(bucket, 2, graph)?;
        }
        // The new graphs are instantiated before a step replays them, as the capture thread
        // instantiates them beside serving.
        bench.runner.graphs.instantiate(background)?;

        // One bucket switches ahead of the other: a step stamped with the new generation
        // replays its new graph, and computes what the kept one computed.
        let large = Bucket::step(
            "decode",
            engine::batch::StepMode::DECODE_GREEDY,
            ROWS as u32,
            ROWS as u32,
        );
        bench.runner.graphs.switch_buckets(2, &[large])?;
        bench.runner.graphs.stamp(2);
        assert_eq!(bench.step(&ids, 24)?, served);
        assert_eq!(bench.step(&ids[..2], 24)?, served[..2]);

        // Whole, then rolled back: the kept graphs serve again.
        bench.runner.graphs.switch(2)?;
        assert_eq!(bench.runner.graphs.generation(), 2);
        assert_eq!(bench.step(&ids, 24)?, served);
        bench.runner.graphs.rollback(2)?;
        bench.runner.graphs.stamp(1);
        assert_eq!(bench.runner.graphs.generation(), 1);
        assert_eq!(bench.step(&ids, 24)?, served);

        // The next update is committed: the replaced graphs go and the new ones serve.
        let again = bench.kernels.generation(background, 3, &keys)?;
        for bucket in bench
            .runner
            .graphs
            .prepare(bench.runner.buckets(), Arc::clone(&again))?
        {
            let graph = beside(
                background,
                &bench.runner,
                &bucket,
                Some(&bench.serving),
                &again,
                &mut bench.used,
            )?;
            bench.runner.graphs.install(&bucket, 3, graph)?;
        }
        bench.runner.graphs.instantiate(background)?;
        bench.runner.graphs.switch(3)?;
        bench.runner.graphs.stamp(3);
        bench.runner.graphs.commit(3)?;
        assert_eq!(bench.step(&ids, 24)?, served);
        Ok(())
    })
}

/// A generation that adds a bucket under the serving kernels: the new bucket runs the product's
/// native entry at a shape no serving bucket ran, whose algorithm choice and workspace the entry
/// makes at that shape's first run, inside the relaxed capture; the device ran the entry's first
/// use when the serving buckets were planned, so the bucket is captured without a planning walk,
/// and the capture succeeds.
#[test]
#[ignore = "[hw:gpu1] requires a GPU"]
fn a_generation_captures_a_bucket_it_adds_without_a_planning_walk() -> TestResult {
    platform::background::run(platform::Admission::Immediate, |background| {
        let mut bench = Bench::open(background)?;
        let next = Arc::new(bench.serving.next(2));
        let added = Bucket::step("decode", engine::batch::StepMode::DECODE_GREEDY, 3, 3);

        let (capture, planning) = instances(background, &bench.runner)?;
        let examination = examined(
            &*capture,
            &added,
            (None, Some(&bench.serving)),
            &next,
            &mut bench.used,
        )?;
        assert_eq!(examination, (true, false));
        let graph = capture_examined(
            background,
            (&*capture, &*planning),
            &added,
            examination,
            &next,
        )?;
        assert!(graph.is_some());

        // A bucket the serving generation captured, of unchanged launches and kernels, is kept.
        let kept = Bucket::step(
            "decode",
            engine::batch::StepMode::DECODE_GREEDY,
            ROWS as u32,
            ROWS as u32,
        );
        let held = bench.runner.graphs.served_launches(&kept);
        let examination = examined(
            &*capture,
            &kept,
            (held.as_ref(), Some(&bench.serving)),
            &next,
            &mut bench.used,
        )?;
        assert_eq!(examination, (false, false));
        Ok(())
    })
}
