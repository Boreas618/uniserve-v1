//! The runner interface: how a batch executes on the device.

use std::collections::HashMap;

use crate::compute::{Graph, capture, execute, replay};
use crate::interface::{Interface, output, unknown};
use crate::model::{Batch, Call};
use crate::request::Request;
use crate::schedule::Bucket;
use crate::tensor::Tensor;
use crate::{Error, Result, abi};

/// A runner: whether a model's functions are captured and at which shapes, and how many times
/// and in what order a step executes them.
pub trait Runner {
    /// Before serving: prepares the shapes the runner executes, which the schedule reads in
    /// its budget.
    fn warm_up(&mut self) -> Result<Vec<Bucket>>;

    /// Every step: executes `call` on `batch`.
    fn run(&mut self, call: &Call, batch: &mut Batch<'_>) -> Result<()>;
}

impl Interface for dyn Runner {
    const NAME: &'static str = "Runner";
    const METHODS: &'static [&'static str] = &["warm_up", "run"];

    fn dispatch(runner: &mut Self, method: u32, input: &[u8]) -> Result<Vec<u8>> {
        match method {
            0 => output(&runner.warm_up()?),

            // run(call, batch, [ids, positions, offsets, logits, sampling], requests): the
            // batch's inputs are lent for the call.
            1 => {
                type Lent = (Call, u32, [u32; 5], Vec<Request>);
                let (call, id, inputs, requests): Lent = abi::decode(input)?;
                let [ids, positions, offsets, logits, sampling] = inputs.map(Tensor::from_handle);
                let function = call.name().to_owned();

                runner.run(
                    &call,
                    &mut Batch {
                        ids: &ids,
                        positions: &positions,
                        offsets: &offsets,
                        logits: &logits,
                        sampling: &sampling,
                        requests: &requests,
                        state: &mut (),
                        function: &function,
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
#[derive(Default)]
pub struct GraphRunner {
    buckets: Vec<Bucket>,
    graphs: HashMap<Bucket, Graph>,
}

impl GraphRunner {
    /// A runner that captures `buckets`.
    pub fn new(buckets: Vec<Bucket>) -> Self {
        Self {
            buckets,
            graphs: HashMap::new(),
        }
    }
}

impl Runner for GraphRunner {
    fn warm_up(&mut self) -> Result<Vec<Bucket>> {
        for bucket in &self.buckets {
            self.graphs.insert(bucket.clone(), capture(&bucket.call())?);
        }

        Ok(self.buckets.clone())
    }

    fn run(&mut self, call: &Call, batch: &mut Batch<'_>) -> Result<()> {
        // A batch runs at the smallest captured shape that holds it.
        let bucket = Bucket::fit(&self.buckets, call).ok_or_else(|| {
            Error::new(format!(
                "no captured bucket of `{}` holds {} tokens",
                call.name(),
                call.tokens()
            ))
        })?;
        let graph = self
            .graphs
            .get(&bucket)
            .ok_or_else(|| Error::new("the runner ran before it warmed up"))?;

        replay(graph, batch)
    }
}

/// The runner of devices without graphs: it executes every step.
#[derive(Default)]
pub struct EagerRunner;

impl Runner for EagerRunner {
    fn warm_up(&mut self) -> Result<Vec<Bucket>> {
        Ok(Vec::new())
    }

    fn run(&mut self, call: &Call, batch: &mut Batch<'_>) -> Result<()> {
        execute(call, batch)
    }
}
