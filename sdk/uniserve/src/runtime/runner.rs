//! The runner interface: how a batch executes on the device.

use crate::compute::{Graph, capture, execute, replay};
use crate::interface::{Interface, output, unknown};
use crate::model::{Batch, Forward};
use crate::request::Request;
use crate::schedule::Bucket;
use crate::tensor::Tensor;
use crate::{Result, abi};

/// A runner: whether a model's functions are captured and at which shapes, and how many times
/// and in what order a step executes them. Capture and replay are the backend's mechanism
/// ([`capture`], [`replay`], [`execute`]); which shapes are captured and whether a step replays
/// one is the runner's policy.
pub trait Runner {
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
    const METHODS: &'static [&'static str] = &["warm_up", "run"];
    const ACCESS: &'static [crate::interface::Access] = &[
        crate::interface::Access::Write,
        crate::interface::Access::Write,
    ];

    fn dispatch(runner: &mut Self, method: u32, input: &[u8]) -> Result<Vec<u8>> {
        match method {
            0 => {
                let prepared: Vec<Bucket> = abi::decode(input)?;
                output(&runner.warm_up(&prepared)?)
            }

            // run(forward, batch, [ids, parents, positions, offsets, logits, draws, sampling],
            // requests): the step's function and tokens, and the batch's inputs lent for the call.
            1 => {
                type Lent = (Forward, u32, [u32; 7], Vec<Request>);
                let (forward, id, inputs, requests): Lent = abi::decode(input)?;
                let [ids, parents, positions, offsets, logits, draws, sampling] =
                    inputs.map(Tensor::from_handle);

                runner.run(
                    &mut Batch {
                        ids: &ids,
                        parents: &parents,
                        positions: &positions,
                        offsets: &offsets,
                        logits: &logits,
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
/// [`GraphRunner::default`] captures every shape the base prepared, the built-in runner's
/// policy; [`GraphRunner::new`] captures those of `buckets` the base prepared. A batch that no
/// captured shape holds is executed.
#[derive(Default)]
pub struct GraphRunner {
    /// The shapes to capture; `None` for every prepared one.
    only: Option<Vec<Bucket>>,
    /// The captured shapes, smallest first, and their graphs.
    captured: Vec<(Bucket, Graph)>,
}

impl GraphRunner {
    /// A runner that captures the shapes of `buckets` the base prepared.
    pub fn new(buckets: Vec<Bucket>) -> Self {
        Self {
            only: Some(buckets),
            captured: Vec::new(),
        }
    }
}

/// Whether two buckets are one shape, whatever step time either states.
fn same_shape(one: &Bucket, other: &Bucket) -> bool {
    one.function == other.function && one.tokens == other.tokens && one.requests == other.requests
}

impl Runner for GraphRunner {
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
        chosen.sort_by_key(|bucket| std::cmp::Reverse((bucket.tokens, bucket.requests)));
        self.captured.clear();
        for bucket in chosen {
            let graph = capture(&bucket)?;
            self.captured.push((bucket, graph));
        }
        self.captured
            .sort_by_key(|(bucket, _)| (bucket.tokens, bucket.requests));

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
    fn warm_up(&mut self, prepared: &[Bucket]) -> Result<Vec<Bucket>> {
        Ok(prepared.to_vec())
    }

    fn run(&mut self, batch: &mut Batch<'_>) -> Result<()> {
        execute(batch)
    }
}
