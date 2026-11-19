//! Speculative decoding: what the library gives a package that composes a target model with a
//! draft module.
//!
//! How a draft module reads the target (its last hidden state, its features injected into the
//! drafter's keys and values, nothing at all) differs from one drafter to the next, so the
//! library fixes no protocol for it: the package implements `Model` itself, with a `verify`
//! and a `draft` function. The library gives the two things every such package shares: the
//! acceptance of a verification step, and the runner that executes the two functions in turn.

use crate::Result;
use crate::compute::Arg;
use crate::model::{Batch, Call, Outputs};
use crate::ops::{Op, call};
use crate::runner::{GraphRunner, Runner};
use crate::schedule::Bucket;
use crate::tensor::{DType, Tensor};

/// Compares each request's drafts with the tokens the target chose and commits the positions on
/// the path the target confirms. The drafts of a request may be a chain or a tree; which shape
/// they have is between the drafter and the `accept` kernel.
pub fn accept(outputs: Outputs, drafts: &Tensor, offsets: &Tensor) -> Result<Outputs> {
    let Some(chosen) = outputs.chosen() else {
        return Ok(outputs);
    };
    let mut commit = Tensor::temporary(&[chosen.len()], DType::U32);

    call::<Accept>(AcceptArgs {
        drafts,
        chosen,
        offsets,
        commit: &mut commit,
    })?;

    Ok(outputs.commit(commit))
}

/// Marks the positions of a verification step that are committed.
pub struct Accept;

pub struct AcceptArgs<'a> {
    pub drafts: &'a Tensor,
    pub chosen: &'a Tensor,
    pub offsets: &'a Tensor,
    pub commit: &'a mut Tensor,
}

impl Op for Accept {
    const NAME: &'static str = "accept";
    type Args<'a> = AcceptArgs<'a>;

    fn arguments<'a>(arguments: &'a mut AcceptArgs<'_>) -> Vec<Arg<'a>> {
        vec![
            Arg::Read(arguments.drafts),
            Arg::Read(arguments.chosen),
            Arg::Read(arguments.offsets),
            Arg::Write(arguments.commit),
        ]
    }

    fn from_arguments<'a>(
        arguments: Vec<crate::compute::Arg<'a>>,
    ) -> crate::Result<AcceptArgs<'a>> {
        let [drafts, chosen, offsets, commit] = crate::ops::listed(Self::NAME, arguments)?;
        Ok(AcceptArgs {
            drafts: drafts.read()?,
            chosen: chosen.read()?,
            offsets: offsets.read()?,
            commit: commit.write()?,
        })
    }
}

/// The runner of a speculating deployment: a step executes twice, the step's own function (a
/// prefill, or the verification of each request's certain token and its drafts) and then the
/// drafter's, `draft`, over the same rows and tokens; each by `R`'s policy, the built-in
/// [`GraphRunner`]'s by default.
///
/// A deployment that does not speculate prepares no `draft` shape, and a step executes once.
pub struct SpeculativeRunner<R: Runner = GraphRunner> {
    steps: R,
    /// Whether the base prepared the drafter's shapes: the deployment speculates.
    drafts: bool,
}

impl Default for SpeculativeRunner {
    fn default() -> Self {
        Self::over(GraphRunner::default())
    }
}

impl SpeculativeRunner {
    /// A runner that captures `buckets` of the steps' functions and of `draft`.
    pub fn new(buckets: Vec<Bucket>) -> Self {
        Self::over(GraphRunner::new(buckets))
    }
}

impl<R: Runner> SpeculativeRunner<R> {
    /// A runner that executes each function of a step by `steps`' policy: an
    /// [`EagerRunner`](crate::runner::EagerRunner) executes both every step.
    pub fn over(steps: R) -> Self {
        Self {
            steps,
            drafts: false,
        }
    }
}

impl<R: Runner> Runner for SpeculativeRunner<R> {
    fn warm_up(&mut self, prepared: &[Bucket]) -> Result<Vec<Bucket>> {
        self.drafts = prepared.iter().any(|bucket| bucket.function == DRAFT);
        self.steps.warm_up(prepared)
    }

    fn run(&mut self, call: &Call, batch: &mut Batch<'_>) -> Result<()> {
        // The step's own function: a prefill, or the target's verification of each request's
        // certain token and the drafts the schedule granted it.
        self.steps.run(call, batch)?;

        // Drafting: the drafter proposes each request's next tokens for the next step.
        if self.drafts {
            self.steps.run(&call.function(DRAFT), batch)?;
        }
        Ok(())
    }
}

/// The function of the drafter's forward.
const DRAFT: &str = "draft";
