//! Speculative decoding: what the library gives a package that composes a target model with a
//! draft module.
//!
//! How a draft module reads the target (its last hidden state, its features injected into the
//! drafter's keys and values, nothing at all) differs from one drafter to the next, so the
//! library fixes no protocol for it: the package implements `Model` itself, with a `verify`
//! and a `draft` function. The library gives the two things every such package shares: the
//! acceptance of a verification step, an operator whose kernel a package may register, and the
//! runner that executes the two functions in turn.

use crate::Result;
use crate::compute::Arg;
use crate::kernel::Op;
use crate::model::{Batch, Call};
use crate::runner::{GraphRunner, Runner};
use crate::schedule::Bucket;
use crate::tensor::Tensor;

/// The acceptance of a verification step: which of each request's drafts stand. The base calls
/// it once a verification chose its tokens, through the kernel the deployment registers at
/// `accept` (`register::kernel::<Accept>("", ...)`) or its own, and in an update's paired forward
/// a changed `accept` is computed by both sides on the step's inputs and compared
/// (`specs/design.md` §5.4).
///
/// A verification of `R` requests is `T` tokens: each request's certain token and its drafts,
/// packed. With `D` the most drafts a request carries:
///
/// ```text
/// agrees(t)  = chosen[t] == drafts[t]             the token chosen after t is the draft at t + 1
/// agreed[r]  = the first j with windows[r, j] naming no token, or !agrees(windows[r, j])
/// last[r]    = firsts[r] + agreed[r]               the token whose choice ends the accepted prefix
/// ```
///
/// A request commits `agreed[r] + 1` tokens: its agreed drafts and the token chosen after them.
pub struct Accept;

/// The arguments of [`Accept`].
pub struct AcceptArgs<'a> {
    /// `[T]` U32: the token the verification chose after each of its tokens.
    pub chosen: &'a Tensor,
    /// `[T]` U32: the draft each choice is compared with, the token after it in its request;
    /// `u32::MAX` after a request's last token.
    pub drafts: &'a Tensor,
    /// `[R, D + 1]` U32: each request's tokens at offsets `0..=D`, its last token repeated past
    /// its end, and `u32::MAX` for a row the step does not hold.
    pub windows: &'a Tensor,
    /// `[R]` U32: each request's first token.
    pub firsts: &'a Tensor,
    /// `[R]` U32: receives each request's agreed drafts.
    pub agreed: &'a mut Tensor,
    /// `[R]` U32: receives the token each request's accepted prefix ends on.
    pub last: &'a mut Tensor,
}

impl Op for Accept {
    const NAME: &'static str = "accept";
    type Args<'a> = AcceptArgs<'a>;

    fn arguments<'a>(arguments: &'a mut AcceptArgs<'_>) -> Vec<Arg<'a>> {
        vec![
            Arg::Read(arguments.chosen),
            Arg::Read(arguments.drafts),
            Arg::Read(arguments.windows),
            Arg::Read(arguments.firsts),
            Arg::Write(arguments.agreed),
            Arg::Write(arguments.last),
        ]
    }

    fn from_arguments<'a>(arguments: Vec<Arg<'a>>) -> Result<AcceptArgs<'a>> {
        let [chosen, drafts, windows, firsts, agreed, last] =
            crate::kernel::listed(Self::NAME, arguments)?;
        Ok(AcceptArgs {
            chosen: chosen.read()?,
            drafts: drafts.read()?,
            windows: windows.read()?,
            firsts: firsts.read()?,
            agreed: agreed.write()?,
            last: last.write()?,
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
