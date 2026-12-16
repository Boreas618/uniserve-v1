//! A node's main process for one epoch.
//!
//! The daemon starts one main process per node and epoch and hands it one
//! launch ([`proto::config::EngineArgs`], read from the sealed file the
//! process inherits, `proto::LAUNCH_OPTION`): the epoch's engine
//! configuration, what the process takes over from the one it succeeds, the
//! request address, the Storage Server namespacing, the devices, the rank
//! and the durations. [`run`] takes it, starts the control thread, one
//! scheduler per DP rank and one worker per device, and serves until its
//! daemon commands it down or the epoch fails. [`serve`] is the same control
//! thread over two given connections and a [`Start`], the function that
//! builds the started epoch ([`Engine`]): the process's loads
//! ranks, a test's builds fakes. The process itself is the `engine` command of
//! the `hlse` executable ([`command`]), which a node's daemon starts from its
//! own image.
//!
//! ## The modules, by the thread that runs them
//!
//! | Module | Holds | Thread |
//! | --- | --- | --- |
//! | `process` | The control thread: the daemon's request and process interfaces, the lifecycle, routing to schedulers, event streams, reports and metrics; the start (ranks, the session with the Storage Server, the [`Engine`]); jobs of generation updates, epochs and operations, and the weight binding (the changes of what the ranks hold on their devices) they act through | control, operations, start |
//! | [`scheduler`] | One scheduler per data-parallel rank: requests, admission, the memory decisions over the buffer pool, batches, updates, drains; the deployment's schedule (`Schedule`) called through the registry | one per DP rank |
//! | [`batch`] | What a scheduler hands its executor and gets back: [`ScheduleOutput`](batch::ScheduleOutput), [`BatchOutput`](batch::BatchOutput), [`Capacity`](batch::Capacity), the products' order | — |
//! | [`executor`] | A scheduler's executor: the [`Executor`](executor::Executor) trait the scheduler calls and [`WorkerExecutor`](executor::WorkerExecutor), which numbers a group's jobs and hands them to the workers of the group on this node and to peers on other nodes; the peer link | one waiter per worker group |
//! | [`worker`] | One [`Worker`](worker::Worker) per device, the only thread that issues on its streams: its job queue, sequences, watchdog, the completion of its jobs | one per device |
//! | [`runner`] | The runners (causal language model, encoder, vision, denoiser, decoder, media host), graphs, buckets, the sampler | worker |
//! | [`storage`] | A rank's storage: [`PageTable`](storage::pool::PageTable), [`KvStorage`](storage::pool::KvStorage) KV cache planes and recurrent state, weights, [`CapacityPlanner`](storage::capacity::CapacityPlanner), and the Storage Server client (head and rank) | worker, start |
//! | `profiling`, `parallel` | The probes' device stamps, range markers and CUPTI's always-on counters; the host groups ranks agree over | worker, start |
//! | [`modules`] | The built-in kernel package as the base registry and the compile jobs of the modules the profile runs name | start, jobs |

pub mod batch;
pub mod command;
mod error;
pub mod executor;
pub mod grammar;
mod heap;
pub mod modules;
mod package;
mod parallel;
mod process;
mod profiling;
mod reaper;
pub mod runner;
pub mod scheduler;
pub mod storage;
pub mod worker;

pub use process::ingress::handlers;
pub use process::topology::ranks::text_layout;
pub use process::{Engine, Failed, Start, connect, describe, run, serve};
pub(crate) use profiling::{probes, stats};
pub use scheduler::Error;

/// The collective partitioning of one model function on one rank: the axes its block declares,
/// and for each axis the group along it with the rank's place in it (`None` for an axis the block
/// does not divide or a fiber of one rank). The runner binds it before every forward of the
/// function (eager, profile or capture), so the model's collectives along an axis resolve to that
/// axis's group.
#[derive(Clone)]
pub(crate) struct Partitioning {
    pub(crate) axes: Vec<hlse::mesh::Axis>,
    pub(crate) members: Vec<ops::Member>,
}

/// The kernels the base's calls of operators resolve in, of the deployment's `module` over the
/// built-in packages' `builtins`: what a computation with them enters (`ops::packages::enter`),
/// as every model the engine loads does with its own generation's modules.
///
/// # Errors
///
/// A module that does not instantiate.
pub fn packages(
    builtins: &registry::Module,
    module: Option<&registry::Module>,
) -> weights::Result<std::sync::Arc<dyn ops::Packages>> {
    Ok(std::sync::Arc::new(package::dispatch::Kernels::new(
        builtins, module,
    )?))
}

mod sampling {
    //! Tensor views a step lends the `sample` operator's kernel, shared by `package` and `runner`
    //! and re-exported at [`crate::runner::model`].

    use tensor::Tensor;

    /// What a step lends the `sample` operator's kernel of its rows
    /// (`hlse::sampling::Sampling`, in whose field order the host lends them): every row's
    /// sampling parameters and the state of the slot it continues, the draws of a sampled step,
    /// the tokens each row counts besides its slot's, and the validity a sampled step writes.
    pub struct Sampling {
        /// `[rows, PARAMETER_COLUMNS]` F32.
        pub parameters: Tensor,
        /// `[rows]` U32.
        pub slots: Tensor,
        /// `[slots, vocabulary]` I32 penalty counts.
        pub counts: Tensor,
        /// `[slots, vocabulary]` F32 bias rows.
        pub bias: Tensor,
        /// `[rows, 2]` U32.
        pub adjustments: Tensor,
        /// `[masks, ceil(vocabulary / 32)]` U32 ban masks.
        pub bans: Tensor,
        /// `[rows]` F32, for a step that draws.
        pub draws: Option<Tensor>,
        /// `[rows, extras]` U32, for a step whose rows count tokens besides their slots'.
        pub extras: Option<Tensor>,
        /// `[rows]` I32, written by a step that draws.
        pub valid: Option<Tensor>,
        /// What a step that reports scores has its chosen tokens scored into.
        pub scores: Option<Scores>,
        /// The token after each row in its row's tree, which a strided step that reports scores
        /// has scored beside its chosen tokens (`u32::MAX` for a row followed by none): `[rows]`
        /// U32, and their log-probabilities and ranks, written.
        pub successors: Option<[Tensor; 3]>,
        /// A strided step's token ids, `[requests, stride]` U32, the tree whose path to each token
        /// its penalties count (`hlse::sampling::Sampling::inputs`); `None` for a step of
        /// stride one or a packed step.
        pub inputs: Option<Tensor>,
        /// Each of those tokens' parent among its request's tokens, `[requests, stride]` I32;
        /// `None` with `inputs`.
        pub parents: Option<Tensor>,
    }

    /// The scores of a step's chosen tokens (`hlse::sampling::Sampling`): `[rows]` F32
    /// log-probabilities and `[rows]` I32 ranks, and for a step that reports candidates each row's
    /// most likely `[rows, candidates]` F32 log-probabilities and U32 tokens, all written.
    pub struct Scores {
        pub logprobs: Tensor,
        pub ranks: Tensor,
        pub candidates: Option<(Tensor, Tensor)>,
    }

    impl Sampling {
        /// The record of the sampled rows `rows` of this one: what one part of a step cut into
        /// microbatches samples under. Every per-row column is a view of its rows, so what the
        /// part's step writes (its validity, its scores) lands in this record's rows, and a
        /// strided step's tree is a view of the requests whose tokens they are; the slots' penalty
        /// counts, the bias rows and the ban masks are the step's whole, which the rows address by
        /// slot and by mask.
        ///
        /// # Errors
        ///
        /// Rows the record does not hold.
        pub fn part(&self, rows: std::ops::Range<usize>) -> tensor::Result<Self> {
            let (first, count) = (rows.start, rows.len());
            let narrow = |column: &Tensor| column.narrow(0, first, count);
            let optional = |column: &Option<Tensor>| column.as_ref().map(narrow).transpose();
            // A strided step's tree is `[requests, stride]`: the requests whose tokens the rows are.
            let tree = |column: &Option<Tensor>| {
                column
                    .as_ref()
                    .map(|tree| {
                        let stride = tree.dims().get(1).copied().unwrap_or(1).max(1);
                        tree.narrow(0, first / stride, count / stride)
                    })
                    .transpose()
            };

            Ok(Self {
                parameters: narrow(&self.parameters)?,
                slots: narrow(&self.slots)?,
                counts: self.counts.clone(),
                bias: self.bias.clone(),
                adjustments: narrow(&self.adjustments)?,
                bans: self.bans.clone(),
                draws: optional(&self.draws)?,
                extras: optional(&self.extras)?,
                valid: optional(&self.valid)?,
                scores: self
                    .scores
                    .as_ref()
                    .map(|scores| scores.part(first, count))
                    .transpose()?,
                successors: self
                    .successors
                    .as_ref()
                    .map(|successors| -> tensor::Result<[Tensor; 3]> {
                        Ok([
                            narrow(&successors[0])?,
                            narrow(&successors[1])?,
                            narrow(&successors[2])?,
                        ])
                    })
                    .transpose()?,
                inputs: tree(&self.inputs)?,
                parents: tree(&self.parents)?,
            })
        }
    }

    impl Scores {
        /// The scores in the order a step's outputs state them: the log-probabilities and the
        /// ranks, then the candidates' values and tokens when the step reports any.
        pub fn into_outputs(self) -> Vec<Tensor> {
            let mut outputs = vec![self.logprobs, self.ranks];
            if let Some((values, ids)) = self.candidates {
                outputs.extend([values, ids]);
            }
            outputs
        }

        /// The scores of the `count` rows from `first`, views of these.
        fn part(&self, first: usize, count: usize) -> tensor::Result<Self> {
            let narrow = |column: &Tensor| column.narrow(0, first, count);

            Ok(Self {
                logprobs: narrow(&self.logprobs)?,
                ranks: narrow(&self.ranks)?,
                candidates: self
                    .candidates
                    .as_ref()
                    .map(|(values, ids)| -> tensor::Result<(Tensor, Tensor)> {
                        Ok((narrow(values)?, narrow(ids)?))
                    })
                    .transpose()?,
            })
        }
    }
}
