//! The runner interface: how a batch executes on the device.

use serde::{Deserialize, Serialize};

use crate::compute::{Graph, capture, execute, replay};
use crate::interface::{Interface, output, unknown};
use crate::model::{Batch, Forward};
use crate::request::Request;
use crate::schedule::{Bucket, Budget};
use crate::tensor::Tensor;
use crate::{Result, abi, base};

/// Deployment sizing and expert-union configuration read by [`Runner::buckets`] from the base.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct RunnerOptions {
    /// Explicit decode/verification row tiers (`cuda_graph_config.decode_batch_sizes`).
    pub decode_batch_sizes: Option<Vec<u32>>,
    /// Explicit prefill token tiers (`cuda_graph_config.prefill_token_sizes`).
    pub prefill_token_sizes: Option<Vec<u32>>,
    /// Maximum speculative drafts verified per row (`0` when not speculating).
    pub drafts: u32,
    /// Largest step token capacity for an expert-parallel union (`0` outside an expert union).
    pub expert_capacity: u32,
    /// Intermediate step token capacity (`moe_config.beside_rows`) for an expert-parallel union.
    pub expert_beside: u32,
}

/// Reads the deployment's [`RunnerOptions`] from the runner host.
pub fn options() -> RunnerOptions {
    let bytes = base::runner_options();
    if bytes.is_empty() {
        return RunnerOptions::default();
    }
    abi::decode(&bytes).unwrap_or_default()
}

/// A runner: which shapes the base prepares, which of them are captured as graphs, and how a
/// step executes them. Capture and replay are the backend's mechanism ([`capture`], [`replay`],
/// [`execute`]); which shapes are planned, captured, and replayed is the runner's policy.
pub trait Runner {
    /// Before profiling and capture: returns the shapes the base prepares (profiles, compiles the
    /// kernels of, and sizes memory for) for `functions` within `limits`.
    fn buckets(&self, functions: &[&str], limits: &Budget) -> Vec<Bucket>;

    /// Before serving: `prepared` are the shapes the base prepared, each a function at a number
    /// of tokens and requests whose kernels its profile runs compiled and whose memory it sized.
    /// The runner captures those it replays and returns the shapes it serves, which the schedule
    /// reads in its budget.
    fn warm_up(&mut self, prepared: &[Bucket]) -> Result<Vec<Bucket>>;

    /// Every step: runs the batch's function, by replaying a captured graph or executing it
    /// now.
    fn run(&mut self, batch: &mut Batch<'_>) -> Result<()>;
}

impl Interface for dyn Runner {
    const NAME: &'static str = "Runner";
    const METHODS: &'static [&'static str] = &["buckets", "warm_up", "run"];
    const ACCESS: &'static [crate::interface::Access] = &[
        crate::interface::Access::Read,
        crate::interface::Access::Write,
        crate::interface::Access::Write,
    ];

    fn dispatch(runner: &mut Self, method: u32, input: &[u8]) -> Result<Vec<u8>> {
        match method {
            0 => {
                let (functions, limits): (Vec<String>, Budget) = abi::decode(input)?;
                let refs: Vec<&str> = functions.iter().map(String::as_str).collect();
                output(&runner.buckets(&refs, &limits))
            }

            1 => {
                let prepared: Vec<Bucket> = abi::decode(input)?;
                output(&runner.warm_up(&prepared)?)
            }

            // run(forward, batch, [ids, parents, positions, offsets, logits, next, draws,
            // sampling], requests): the step's function and tokens, and the batch's inputs lent
            // for the call.
            2 => {
                type Lent = (Forward, u32, [u32; 8], Vec<Request>);
                let (forward, id, inputs, requests): Lent = abi::decode(input)?;
                let [
                    ids,
                    parents,
                    positions,
                    offsets,
                    logits,
                    next,
                    draws,
                    sampling,
                ] = inputs.map(Tensor::from_handle);

                runner.run(
                    &mut Batch {
                        ids: &ids,
                        parents: &parents,
                        positions: &positions,
                        offsets: &offsets,
                        logits: &logits,
                        next: &next,
                        draws: &draws,
                        sampling: &sampling,
                        requests: &requests,
                        contexts: &mut (),
                        function: forward.function(),
                        tokens: forward.positions(),
                        id,
                    },
                )?;
                output(&())
            }

            other => Err(unknown(Self::NAME, other)),
        }
    }
}

/// The runner of devices that record graphs: it captures each shape once and replays it.
///
/// [`GraphRunner::default`] captures every shape the base prepared; [`GraphRunner::new`] plans
/// and captures only `buckets`. A batch that no captured shape holds is executed.
#[derive(Default)]
pub struct GraphRunner {
    /// The shapes to plan and capture; `None` for every prepared one.
    only: Option<Vec<Bucket>>,
    /// The captured shapes, smallest first, and their graphs.
    captured: Vec<(Bucket, Graph)>,
}

impl GraphRunner {
    /// A runner that plans and captures the shapes of `buckets`.
    pub fn new(buckets: Vec<Bucket>) -> Self {
        Self {
            only: Some(buckets),
            captured: Vec::new(),
        }
    }
}

/// Whether two buckets are one shape, whatever step time either states: the parts a step is cut
/// into are part of it.
fn same_shape(one: &Bucket, other: &Bucket) -> bool {
    one.function == other.function
        && one.tokens == other.tokens
        && one.requests == other.requests
        && one.capacity == other.capacity
        && one.microbatches == other.microbatches
}

/// Default capability flags inferred by a runner package from its own function names: a
/// function's name is a contract between the model and the runner package, and the base reads
/// only the flags and the bucket's stride.
fn function_flags(function: &str) -> u8 {
    match function {
        "decode" | "verify" => Bucket::PROGRESS,
        "expert_join" => Bucket::JOIN,
        _ => 0,
    }
}

impl Runner for GraphRunner {
    fn buckets(&self, functions: &[&str], limits: &Budget) -> Vec<Bucket> {
        if let Some(only) = &self.only {
            return only
                .iter()
                .filter(|bucket| {
                    (functions.is_empty()
                        || functions.iter().any(|name| *name == bucket.function.as_ref()))
                        && bucket.requests > 0
                        && bucket.requests <= limits.requests
                        && bucket.tokens <= limits.tokens
                })
                .cloned()
                .collect();
        }
        let defaults = ["decode", "prefill"];
        let names = if functions.is_empty() {
            &defaults[..]
        } else {
            functions
        };
        let mut planned = Vec::new();
        for &function in names {
            let flags = function_flags(function);
            let mut requests = 1;
            while requests <= limits.requests {
                planned.push(Bucket {
                    function: function.to_owned().into(),
                    tokens: requests.min(limits.tokens),
                    requests,
                    micros: 0,
                    capacity: 0,
                    flags,
                    microbatches: 1,
                });
                match requests.checked_mul(2) {
                    Some(next) if next <= limits.requests => requests = next,
                    _ => break,
                }
            }
        }
        planned
    }

    fn warm_up(&mut self, prepared: &[Bucket]) -> Result<Vec<Bucket>> {
        let mut chosen: Vec<Bucket> = prepared
            .iter()
            .filter(|bucket| match &self.only {
                Some(only) => only.iter().any(|wanted| same_shape(wanted, bucket)),
                None => true,
            })
            .cloned()
            .collect();

        // Capture largest first, so the smaller captures reuse the memory of the larger ones.
        chosen.sort_by_key(|bucket| {
            std::cmp::Reverse((bucket.capacity, bucket.tokens, bucket.requests))
        });
        self.captured.clear();
        for bucket in chosen {
            let graph = capture(&bucket)?;
            self.captured.push((bucket, graph));
        }
        self.captured
            .sort_by_key(|(bucket, _)| (bucket.capacity, bucket.tokens, bucket.requests));

        Ok(prepared.to_vec())
    }

    fn run(&mut self, batch: &mut Batch<'_>) -> Result<()> {
        // A batch runs at the smallest captured shape that holds it, and is executed when none
        // does. Scan `self.captured` directly without cloning buckets on every step.
        let requests = u32::try_from(batch.requests.len()).unwrap_or(u32::MAX);
        let Some((_, graph)) = self
            .captured
            .iter()
            .filter(|(bucket, _)| {
                bucket.function == batch.function()
                    && bucket.tokens >= batch.tokens()
                    && bucket.requests >= requests
            })
            .min_by_key(|(bucket, _)| (bucket.tokens, bucket.requests))
        else {
            return execute(batch);
        };

        replay(graph, batch)
    }
}

/// The runner of devices without graphs, or of a deployment that executes every step: it
/// captures nothing and executes each step at the shape the base prepared that holds it.
#[derive(Default)]
pub struct EagerRunner;

impl Runner for EagerRunner {
    fn buckets(&self, functions: &[&str], limits: &Budget) -> Vec<Bucket> {
        let opts = options();
        let defaults: &[&str] = if opts.drafts > 0 {
            &["verify", "prefill"]
        } else {
            &["decode", "prefill"]
        };
        let names = if functions.is_empty() {
            defaults
        } else {
            functions
        };
        let rows = limits.requests.max(1);
        let tokens = limits.tokens.max(1);
        let capacity = opts.expert_capacity;
        names
            .iter()
            .map(|&function| Bucket {
                function: function.to_owned().into(),
                tokens: if function == "decode" {
                    rows
                } else if function == "verify" {
                    rows.saturating_mul(opts.drafts.saturating_add(1))
                } else {
                    tokens
                },
                requests: rows,
                micros: 0,
                capacity,
                flags: function_flags(function),
                microbatches: 1,
            })
            .collect()
    }

    fn warm_up(&mut self, prepared: &[Bucket]) -> Result<Vec<Bucket>> {
        Ok(prepared.to_vec())
    }

    fn run(&mut self, batch: &mut Batch<'_>) -> Result<()> {
        execute(batch)
    }
}
