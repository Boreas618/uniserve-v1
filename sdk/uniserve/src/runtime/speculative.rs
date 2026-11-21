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
use crate::model::Batch;
use crate::runner::{GraphRunner, Runner};
use crate::schedule::Bucket;
use crate::tensor::Tensor;

/// The acceptance of a verification step: which of each request's drafts stand. The base calls
/// it once a verification chose its tokens, through the kernel the deployment registers at
/// `accept` (`register::kernel::<Accept>("", ...)`) or its own, and in an update's paired forward
/// a changed `accept` is computed by both sides on the step's inputs and compared.
///
/// A verification of `R` requests is `T` tokens: each request's certain token and its drafts,
/// packed. With `D` the most drafts a request carries, the deployment's rejection sampling
/// method (`speculative_config.rejection_sample_method`) is stated by `rates`:
///
/// ```text
/// standard   (rates[0] < 0)
/// stands(t, j) = chosen[t] == drafts[t]           the token chosen after t is the draft at t + 1
/// synthetic  (rates[0] >= 0)
/// stands(t, j) = drafts[t] names a token and draws[t] < rates[j]
///
/// agreed[r]  = the first j with windows[r, j] naming no token, or !stands(windows[r, j], j)
/// last[r]    = firsts[r] + agreed[r]               the token whose choice ends the accepted prefix
/// ```
///
/// The standard rule accepts a draft the target's own sample at its position equals, the
/// rejection rule of a drafter that proposes its argmax, which keeps the target's distribution.
/// The synthetic rule is vLLM 0.34.0's `"synthetic"` method: the draft at offset `j` stands with
/// the conditional probability `rates[j]` once every earlier one stood, whatever the tokens, so a
/// verification of `D` drafts commits `1 + Σ_j Π_{i ≤ j} rates[i]` tokens on average.
///
/// A request commits `agreed[r] + 1` tokens: its agreed drafts and the token chosen after them,
/// whichever rule accepted them.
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
    /// `[D]` F32: the conditional rate at which the draft at each offset stands under synthetic
    /// rejection sampling, the probability it stands once every earlier draft stood, in
    /// `[0, 1]`; `-1` at every offset under the standard method, which accepts by token equality.
    pub rates: &'a Tensor,
    /// `[T]` F32: each token's acceptance draw in `[0, 1)`, which the synthetic rule tests the
    /// draft after the token with: a uniform of the request's random stream at the draft's
    /// position, independent of the draw that chooses the token there, so a request's
    /// acceptances depend on its seed and positions alone. Read only under synthetic rejection
    /// sampling.
    pub draws: &'a Tensor,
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
            Arg::Read(arguments.rates),
            Arg::Read(arguments.draws),
            Arg::Write(arguments.agreed),
            Arg::Write(arguments.last),
        ]
    }

    fn from_arguments<'a>(arguments: Vec<Arg<'a>>) -> Result<AcceptArgs<'a>> {
        let [chosen, drafts, windows, firsts, rates, draws, agreed, last] =
            crate::kernel::listed(Self::NAME, arguments)?;
        Ok(AcceptArgs {
            chosen: chosen.read()?,
            drafts: drafts.read()?,
            windows: windows.read()?,
            firsts: firsts.read()?,
            rates: rates.read()?,
            draws: draws.read()?,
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

    fn run(&mut self, batch: &mut Batch<'_>) -> Result<()> {
        // The step's own function: a prefill, or the target's verification of each request's
        // certain token and the drafts the schedule granted it.
        self.steps.run(batch)?;

        // Drafting: the drafter proposes each request's next tokens for the next step.
        if self.drafts {
            let step = batch.function;
            batch.function = DRAFT;
            let drafted = self.steps.run(batch);
            batch.function = step;
            drafted?;
        }
        Ok(())
    }
}

/// The function of the drafter's forward.
const DRAFT: &str = "draft";
