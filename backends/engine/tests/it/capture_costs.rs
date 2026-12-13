//! What a generation's background capture costs on a device, over a layered model of the shape
//! of a 48-layer dense decoder: each bucket's examination, planning and capture on a thread
//! beside the one that serves, and the time of the serving steps while the capture runs beside
//! them against their time without it. No step instantiates a graph: the captured graphs are
//! instantiated with the background capability before the switch to them
//! (`Graphs::instantiate`), and a step replays only a current executable.
//!
//! The measurement runs on a thread `platform::background::run` started, whose capability the
//! loads, allocations, captures and instantiations take; the capture thread beside the steps
//! holds a capability of its own (`Background::spawn_in`). The steps themselves take none.
//!
//! A measurement, not a check of behavior: it prints one JSON line per measured item and asserts
//! only that the steps computed what they computed before. Needs GPU 0; its modules compile
//! through the tree's compile environment:
//!
//! ```text
//! cargo test -p engine --release --test capture_costs -- --ignored --nocapture
//! ```

// The helpers below unwrap, as tests do (`clippy.toml`).

use super::device;

use std::borrow::Cow;
use std::sync::Arc;
use std::time::{Duration, Instant};

use engine::batch::{BatchId, BatchOutput, Columns, ScheduleOutput, Shape as BatchShape};
use engine::runner::buckets::Bucket;
use engine::runner::graphs::{Costs, FirstUses, Graph, Graphs};
use engine::runner::{Forward, Runner};
use engine::storage::pool::PageTable;
use engine::worker::{Error, Result};
use ops::Generation;
use ops::gemm::WeightOrder;
use platform::{Background, DeviceAllocation, Stream};
use storage::runtime::GroupId;
use tensor::{DType, Tensor};

use device::{DEVICE, Kernels, TestResult};

/// Whether a bucket is captured (`Graphs::examine`), and whether a planning walk precedes its capture
/// (`Graphs::first_uses`).
type Examination = (bool, bool);

/// The model's width, layers and vocabulary: a 48-layer decoder of hidden width 2048.
const HIDDEN: usize = 2048;
const LAYERS: usize = 48;
const VOCABULARY: usize = 256;

/// The decode buckets, largest first, as a runner captures them.
const BUCKETS: [u32; 9] = [256, 128, 64, 32, 16, 8, 4, 2, 1];

/// The rows of the steps the measurement serves.
const SERVED_ROWS: u32 = 8;

/// How many times the capture thread plans and captures every bucket of the update while
/// the steps run beside it: enough steps fall beside the captures to read their time.
const ROUNDS: usize = 20;

/// The bytes of the input block: one U32 token id per row of the largest bucket.
const INPUTS: u64 = 4 * 256;

/// One layer: a normalization, two products and the residual sum.
struct Layer {
    gain: Tensor,
    up: Tensor,
    down: Tensor,
}

/// The model's weights, on the meta device for the profile run or on GPU 0.
struct Layered {
    table: Tensor,
    layers: Vec<Layer>,
    head: Tensor,
    _memory: Vec<std::sync::Arc<DeviceAllocation>>,
}

impl Layered {
    /// The model over meta weights: what a profile run loads.
    fn meta() -> Self {
        let weight = |dims: &[usize]| ops::meta_at(0x1_0000, dims, DType::F32);

        Self {
            table: weight(&[VOCABULARY, HIDDEN]).unwrap(),
            layers: (0..LAYERS)
                .map(|_| Layer {
                    gain: weight(&[HIDDEN]).unwrap(),
                    up: weight(&[HIDDEN, HIDDEN]).unwrap(),
                    down: weight(&[HIDDEN, HIDDEN]).unwrap(),
                })
                .collect(),
            head: weight(&[VOCABULARY, HIDDEN]).unwrap(),
            _memory: Vec::new(),
        }
    }

    /// The model over small deterministic weights on the device.
    fn on_device(background: &Background, stream: &Stream) -> TestResult<Self> {
        let mut memory = Vec::new();
        let mut weight = |dims: &[usize], scale: f32| -> TestResult<Tensor> {
            let elements: usize = dims.iter().product();
            let values: Vec<f32> = (0..elements)
                .map(|index| scale * ((index % 7) as f32 - 3.0))
                .collect();
            let (allocation, tensor) = device::weight(background, stream, &values, dims)?;
            memory.push(allocation);
            Ok(tensor)
        };

        let table = weight(&[VOCABULARY, HIDDEN], 0.01)?;
        let mut layers = Vec::with_capacity(LAYERS);
        for _ in 0..LAYERS {
            layers.push(Layer {
                gain: weight(&[HIDDEN], 1.0)?,
                up: weight(&[HIDDEN, HIDDEN], 1e-4)?,
                down: weight(&[HIDDEN, HIDDEN], 1e-4)?,
            });
        }
        let head = weight(&[VOCABULARY, HIDDEN], 1e-3)?;

        Ok(Self {
            table,
            layers,
            head,
            _memory: memory,
        })
    }

    /// The decoder over `ids`: its logits.
    fn forward(&self, ids: &Tensor) -> ops::Result<Tensor> {
        let mut hidden = self.table.index_select(ids, 0)?;
        for layer in &self.layers {
            let normed = hidden.broadcast_mul(&layer.gain)?;
            let up = linear(&normed, &layer.up, WeightOrder::NxK)?;
            let down = linear(&up, &layer.down, WeightOrder::NxK)?;
            hidden = hidden.broadcast_add(&down)?;
        }
        linear(&hidden, &self.head, WeightOrder::NxK)
    }
}

/// Dense projection `x · weightᵀ` through `ops::gemm::Gemm` for capture-cost integration tests.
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

/// A runner of [`Layered`] with the decode buckets of [`BUCKETS`].
struct LayeredRunner {
    model: Arc<Layered>,
    graphs: Graphs,
}

impl Forward for LayeredRunner {
    fn buckets(&self) -> Vec<Bucket> {
        BUCKETS
            .iter()
            .map(|rows| {
                Bucket::step(
                    "decode",
                    engine::batch::StepMode::DECODE_GREEDY,
                    *rows,
                    *rows,
                )
            })
            .collect()
    }

    fn forward(&self, bucket: &Bucket) -> Result<Vec<Tensor>> {
        let ids = self.graphs.input(0, bucket.rows as usize, DType::U32)?;
        Ok(vec![self.model.forward(&ids)?])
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

impl Runner for LayeredRunner {
    fn functions(&self) -> &[String] {
        static FNS: std::sync::OnceLock<Vec<String>> = std::sync::OnceLock::new();
        FNS.get_or_init(|| vec!["decode".to_owned()])
    }

    fn capturer(&self, graphs: Graphs) -> Result<Box<dyn Forward>> {
        Ok(Box::new(Self {
            model: Arc::clone(&self.model),
            graphs,
        }))
    }

    fn prepare_inputs(&mut self, batch: &ScheduleOutput, _tables: &PageTable) -> Result<Bucket> {
        let bucket = self
            .graphs
            .select(|bucket| bucket.holds(&batch.shape))
            .ok_or_else(|| Error::Invalid(format!("no bucket holds {}", batch.shape)))?;

        self.graphs.prepare_inputs(&*self, &bucket, |columns| {
            columns.fill(0);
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
        Err(Error::State("the measurement drives the graphs itself"))
    }
}

/// A decode step of `rows` rows.
fn step_batch(rows: u32) -> ScheduleOutput {
    ScheduleOutput {
        id: BatchId(1),
        group: GroupId(0),
        function: Cow::Borrowed("decode"),
        kernels: 1,
        schedule: 1,
        revision: 0,
        copy_budget: 0,
        shape: BatchShape::step("decode", engine::batch::StepMode::DECODE_GREEDY, rows, rows),
        requests: Vec::new(),
        columns: Columns {
            input_ids: (0..rows as i32)
                .map(|row| row % VOCABULARY as i32)
                .collect(),
            ..Columns::default()
        },
        media: Vec::new(),
        new_slots: Vec::new(),
    }
}

/// One served step of `rows` rows: its time, from its preparation to the device's completion,
/// and its logits.
fn step(runner: &mut LayeredRunner, rows: u32) -> TestResult<(Duration, Vec<Vec<f32>>)> {
    let tables = PageTable::new(GroupId(0), &[], &[]);
    let began = Instant::now();
    let bucket = runner.prepare_inputs(&step_batch(rows), &tables)?;
    let outputs = runner.graphs.replay(&bucket)?;
    runner.graphs.wait()?;
    let took = began.elapsed();

    let _guard = runner.graphs.enter()?;
    let logits = outputs[0].to_vec2::<f32>()?;
    Ok((took, logits[..rows as usize].to_vec()))
}

/// The mean, median and 99th percentile of `times`, in microseconds.
fn summary(times: &mut [Duration]) -> (f64, f64, f64) {
    times.sort();
    let micros = |time: Duration| time.as_secs_f64() * 1e6;
    let mean = times.iter().map(|time| micros(*time)).sum::<f64>() / times.len() as f64;
    let at = |fraction: f64| micros(times[((times.len() - 1) as f64 * fraction) as usize]);
    (mean, at(0.5), at(0.99))
}

/// What the capture thread does for one bucket of generation `kernels` beside `serving`, timed:
/// whether it was captured and planned, the examination's and the planning walk's time, and its graph with what its capture cost.
fn capture_bucket(
    background: &Background,
    (capture, planning): (&dyn Forward, &dyn Forward),
    bucket: &Bucket,
    held: Option<&engine::runner::graphs::Launches>,
    serving: Option<&Generation>,
    kernels: &Arc<Generation>,
) -> Result<(Examination, Duration, Duration, Option<Graph>)> {
    let began = Instant::now();
    let captured = capture
        .graphs()
        .examine(capture, bucket, held, serving, kernels)?;
    let examined = began.elapsed();

    // The measurement plans every captured bucket whose launches include a native kernel,
    // as if the device had run none of their first uses: the planning walk's cost is what it reads.
    let began = Instant::now();
    let plan = captured
        && !capture
            .graphs()
            .first_uses(bucket, serving, kernels, &FirstUses::new())?
            .is_empty();
    if plan {
        planning
            .graphs()
            .plan(background, planning, bucket, kernels)?;
    }
    let planned = began.elapsed();

    let graph = if captured {
        Some(
            capture
                .graphs()
                .capture(background, capture, bucket, kernels)?,
        )
    } else {
        None
    };
    Ok(((captured, plan), examined, planned, graph))
}

/// One JSON line of a bucket's capture. Its instantiation is its first replay's
/// (`Graphs::replay`), which the steps beside the captures time.
fn print_capture(
    phase: &str,
    bucket: &Bucket,
    timed: (Examination, Duration, Duration),
    costs: Costs,
) {
    let ((_, plan), examined, planned) = timed;
    let ms = |time: Duration| time.as_secs_f64() * 1e3;
    println!(
        "{{\"phase\":\"{phase}\",\"rows\":{},\"planned\":{},\"examine_ms\":{:.3},\
         \"plan_ms\":{:.3},\"capture_ms\":{:.3},\"segments\":{},\"kernel_nodes\":{}}}",
        bucket.rows,
        plan,
        ms(examined),
        ms(planned),
        ms(costs.capture),
        costs.segments,
        costs.kernel_nodes,
    );
}

#[test]
#[ignore = "[hw:benchmark] requires a GPU; a measurement"]
fn capture_costs_beside_serving_steps() -> TestResult {
    platform::background::run(platform::Admission::Immediate, |background| {
        // The profile run states the keys and the region before anything touches the device,
        // under the base keyed for it.
        let mut kernels = Kernels::open()?;
        let profiled = LayeredRunner {
            model: Arc::new(Layered::meta()),
            graphs: Graphs::meta(Arc::new(engine::modules::generation(0)), INPUTS),
        };
        profiled.graphs.profile_run(&profiled)?;
        let keys = profiled.graphs.keys();
        let serving = kernels.generation(background, 1, &keys)?;

        let stream = Stream::with_least_priority(DEVICE)?;
        let region = std::sync::Arc::new(DeviceAllocation::linear(
            background,
            DEVICE,
            profiled.graphs.peak() as usize,
        )?);
        let range = region.lease();
        let mut runner = LayeredRunner {
            model: Arc::new(Layered::on_device(background, &stream)?),
            graphs: Graphs::new(
                background,
                stream.clone(),
                Arc::clone(&serving),
                range,
                (0, INPUTS),
                profiled.graphs.input_peak(),
                2,
            )?,
        };
        runner.graphs.profile_run(&runner)?;

        // The warm-up, as the capture thread runs it, and the instantiation that ends it
        // before the first step.
        let capture = runner.capturer(runner.graphs.beside()?)?;
        let planning = runner.capturer(runner.graphs.planning(background, &runner.buckets())?)?;
        for bucket in runner.buckets() {
            let (examination, examined, planned, graph) = capture_bucket(
                background,
                (&*capture, &*planning),
                &bucket,
                None,
                None,
                &serving,
            )?;
            let graph = graph.expect("a warm-up captures every bucket");
            print_capture(
                "warm-up",
                &bucket,
                (examination, examined, planned),
                graph.costs(),
            );
            runner.graphs.install(&bucket, 1, Some(graph))?;
        }
        runner.graphs.instantiate(background)?;

        // Each `step` reads back `outputs[0]` (`[SERVED_ROWS, VOCABULARY]` of `f32`) through
        // `platform::copy_to_host_reserved`, so bind an exclusive staging reservation for GPU 0.
        let staging = platform::reserve_pinned(
            background,
            DEVICE,
            SERVED_ROWS as usize * VOCABULARY * std::mem::size_of::<f32>(),
        )?;
        let _staging = staging.enter();

        // The steps alone.
        let (_, served) = step(&mut runner, SERVED_ROWS)?;
        let mut alone = Vec::new();
        for _ in 0..1000 {
            alone.push(step(&mut runner, SERVED_ROWS)?.0);
        }

        // The same modules loaded again are other kernels under every key: every bucket is
        // planned (the products are cuBLASLt's native entries) and captured again on a thread
        // beside the steps.
        let reloaded = kernels.generation(background, 2, &keys)?;
        let instances = (capture, planning);
        let (mut beside, instances) =
            update_beside(background, &mut runner, instances, &reloaded, &served)?;
        print_steps("native", &mut alone, &mut beside);

        // Every kernel but the products' loaded again: every bucket is captured again, and none
        // is planned, which is a generation of compiled kernels.
        let compiled: std::collections::BTreeSet<_> = keys
            .iter()
            .filter(|record| record.operator != "gemm")
            .cloned()
            .collect();
        let fresh = kernels.generation(background, 3, &compiled)?;
        let modules: Vec<_> = fresh
            .module_keys()
            .filter_map(|key| Some((key.clone(), fresh.module(key)?)))
            .collect();
        let cubins = Arc::new(reloaded.next(3).with_modules(modules));
        let (mut beside, _) = update_beside(background, &mut runner, instances, &cubins, &served)?;
        print_steps("compiled", &mut alone, &mut beside);
        Ok(())
    })
}

/// Prepares `next` on `runner` and has a thread plan and capture each of its buckets
/// [`ROUNDS`] times while this one serves steps of [`SERVED_ROWS`] rows, each of which computes
/// `served`; then installs the last round's graphs, instantiates them with `background` (this
/// thread's capability, which the steps do not take) and switches to and commits the
/// generation. The capture thread holds a capability of its own, admitted as `background` is.
/// Returns the steps' times and the instances, which the thread takes and gives back, and prints
/// each bucket's capture of the first round and the time of one round.
fn update_beside(
    background: &Background,
    runner: &mut LayeredRunner,
    instances: Instances,
    next: &Arc<Generation>,
    served: &[Vec<f32>],
) -> TestResult<(Vec<Duration>, Instances)> {
    let serving = runner.graphs.kernels();
    let number = next.number();
    let buckets = runner.graphs.prepare(runner.buckets(), Arc::clone(next))?;
    let held: Vec<_> = buckets
        .iter()
        .map(|bucket| runner.graphs.served_launches(bucket))
        .collect();

    let (buckets_ref, held_ref, serving_ref) = (&buckets, &held, &serving);
    let mut beside = Vec::new();
    let began = Instant::now();
    let (captured, instances) =
        std::thread::scope(|scope| -> TestResult<(Vec<Graph>, Instances)> {
            let thread = background.spawn_in(
                scope,
                move |background| -> Result<(Vec<Graph>, Instances)> {
                    let (capture, planning) = &instances;
                    let (capture, planning) = (&**capture, &**planning);
                    let context = platform::PrimaryContext::retain(DEVICE)?;
                    let _current = context.enter()?;

                    let mut graphs = Vec::new();
                    for round in 0..ROUNDS {
                        graphs.clear();
                        for (bucket, held) in buckets_ref.iter().zip(held_ref) {
                            let (examination, examined, planned, graph) = capture_bucket(
                                background,
                                (capture, planning),
                                bucket,
                                held.as_ref(),
                                Some(serving_ref),
                                next,
                            )?;
                            let graph = graph.expect("other kernels capture every bucket again");
                            if round == 0 {
                                let phase = format!("generation-{number}");
                                print_capture(
                                    &phase,
                                    bucket,
                                    (examination, examined, planned),
                                    graph.costs(),
                                );
                            }
                            graphs.push(graph);
                        }
                    }
                    Ok((graphs, instances))
                },
            );

            while !thread.is_finished() {
                let (took, logits) = step(runner, SERVED_ROWS)?;
                assert_eq!(
                    logits, served,
                    "a step beside the capture computes what it computed"
                );
                beside.push(took);
            }
            Ok(thread.join().expect("the capture thread")?)
        })?;
    println!(
        "{{\"phase\":\"generation-{number}\",\"round_ms\":{:.3}}}",
        (began.elapsed() / ROUNDS as u32).as_secs_f64() * 1e3
    );

    for (bucket, graph) in buckets.iter().zip(captured) {
        runner.graphs.install(bucket, number, Some(graph))?;
    }
    runner.graphs.instantiate(background)?;
    runner.graphs.switch(number)?;
    runner.graphs.stamp(number);
    assert_eq!(step(runner, SERVED_ROWS)?.1, served);
    runner.graphs.commit(number)?;
    Ok((beside, instances))
}

/// A runner's capture and planning instances of its forward, as its capture thread holds them.
type Instances = (Box<dyn Forward>, Box<dyn Forward>);

/// One JSON line of the steps' times alone and beside the captures of `phase`.
fn print_steps(phase: &str, alone: &mut [Duration], beside: &mut [Duration]) {
    let (alone_mean, alone_median, alone_p99) = summary(alone);
    let (beside_mean, beside_median, beside_p99) = summary(beside);
    println!(
        "{{\"phase\":\"steps-{phase}\",\"rows\":{SERVED_ROWS},\"alone_steps\":{},         \"alone_mean_us\":{:.1},\"alone_p50_us\":{:.1},\"alone_p99_us\":{:.1},         \"beside_steps\":{},\"beside_mean_us\":{:.1},\"beside_p50_us\":{:.1},         \"beside_p99_us\":{:.1}}}",
        alone.len(),
        alone_mean,
        alone_median,
        alone_p99,
        beside.len(),
        beside_mean,
        beside_median,
        beside_p99,
    );
}

/// A runner's planning walks walk in one region sized for its captured buckets' forwards, made with
/// the first planning graphs and shared by every later one: neither a planning walk nor the
/// planning graphs a later generation makes allocate device memory beside the serving graphs
/// (the planning region of the standing update room).
#[test]
#[ignore = "[hw:gpu1] requires a GPU"]
fn a_runner_s_planning_walks_share_one_region_made_with_the_first() -> TestResult {
    platform::background::run(platform::Admission::Immediate, |background| {
        let mut kernels = Kernels::open()?;
        let profiled = LayeredRunner {
            model: Arc::new(Layered::meta()),
            graphs: Graphs::meta(Arc::new(engine::modules::generation(0)), INPUTS),
        };
        profiled.graphs.profile_run(&profiled)?;
        let keys = profiled.graphs.keys();
        let serving = kernels.generation(background, 1, &keys)?;

        let stream = Stream::with_least_priority(DEVICE)?;
        let bytes = profiled.graphs.peak() as usize;
        let region = std::sync::Arc::new(DeviceAllocation::linear(background, DEVICE, bytes)?);
        let range = region.lease();
        let runner = LayeredRunner {
            model: Arc::new(Layered::on_device(background, &stream)?),
            graphs: Graphs::new(
                background,
                stream.clone(),
                Arc::clone(&serving),
                range,
                (0, INPUTS),
                profiled.graphs.input_peak(),
                2,
            )?,
        };
        runner.graphs.profile_run(&runner)?;
        let captured = runner.buckets();
        let bucket = captured[0].clone();
        let planned = runner.graphs.planning_peak(&captured);
        let free = || stream.device().memory_info().map(|memory| memory.free);

        // The first planning graphs make the region, and a planning walk walks in it.
        let before = free()?;
        let first = runner.capturer(runner.graphs.planning(background, &captured)?)?;
        let made = before.saturating_sub(free()?);
        first
            .graphs()
            .plan(background, &*first, &bucket, &serving)?;

        // A later generation's planning graphs take what graphs beside the runner's take (their
        // launching context and stream), and no region of their own.
        let before = free()?;
        let _beside = runner.capturer(runner.graphs.beside()?)?;
        let context = before.saturating_sub(free()?);
        let before = free()?;
        let later = runner.capturer(runner.graphs.planning(background, &captured)?)?;
        later
            .graphs()
            .plan(background, &*later, &bucket, &serving)?;
        let shared = before.saturating_sub(free()?);

        assert!(
            made >= shared + planned,
            "the first planning graphs took {made} bytes, a later one's {shared}, for a \
             {planned}-byte region"
        );
        assert!(
            shared < context + planned,
            "a later planning graphs took {shared} bytes beside {context} for graphs beside the \
             runner's and a {planned}-byte region"
        );
        Ok(())
    })
}
