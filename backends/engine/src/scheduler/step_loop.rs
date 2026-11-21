//! Unified single step loop over `uniserve-core`.
//!
//! One model-agnostic, phase-free, modality-free execution loop:
//! 1. Demand comes from `Model::next` (any architecture: causal LM, speculative drafter, hybrid
//!    recurrent, vision-language, video diffusion `H3State`).
//! 2. Batch selection comes from `Schedule::pick`, validated by `uniserve_core::scheduler::Scheduler`
//!    with stall watchdog fallback via `Registry::unregister("Schedule", "schedule")`.
//! 3. Context blocks are managed uniformly by declaration through [`ContextManager`]
//!    (`uniserve_core::contexts::Contexts`, aligned with `Contexts.tla` and Verus) + [`TierRegistry`]
//!    (`"host"`, `"mock"`, remote tiers), emitting V1 read-only block protection on commit.
//! 4. Token selection (`sample`) and draft acceptance (`accept`) are operators invoked by models
//!    through the kernel registry — the base never calls a built-in sampler or acceptance loop.
//! 5. Committed positions and named outputs (`Outputs::commit`, `Outputs::with`) enter the durable
//!    [`uniserve_core::requests::Requests`] record (Q1–Q4).
//!
//! Zero `Phase`, zero `Variant`, zero capability traits, zero per-modality runner branches.

use std::collections::BTreeMap;

use uniserve_core::contexts::{ContextDecl, Input as CtxInput, Token};
use uniserve_core::registry::Registry;
use uniserve_core::requests::{Input as ReqInput, Requests};
use uniserve_core::scheduler::{
    Batch, Budget, Executor, ExecutorInput, Input as SchedInput, Output as SchedOutput, Scheduler,
    Work,
};
use uniserve_core::{Fault, Machine};

use crate::error::{Error, Result};
use crate::memory::contexts::ContextManager;
use crate::memory::tier::TierRegistry;

/// What `Model::next` says one request needs in its next step.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct NextCall {
    /// Model function name (`"forward"`, `"denoise"`, `"encode"`, `"decode"`, ...).
    pub function: String,
    /// Number of positions/tokens waiting to be computed (`>= 1`).
    pub tokens: u32,
    /// Optional draft tokens proposed for speculative verification.
    pub drafts: Vec<Token>,
}

/// What `Model::forward` returns for one request in a step.
#[derive(Clone, Debug, PartialEq)]
pub struct StepOutputs {
    /// Tokens produced by the model's own `sample` operator call.
    pub tokens: Vec<Token>,
    /// Commit mask produced by the model's `accept` operator call (defaults to all `true`).
    pub commit_mask: Vec<bool>,
    /// Named scalar/vector outputs stored on the request record (e.g., `"survival"`, `"logprob"`).
    pub named: BTreeMap<String, Vec<f32>>,
    /// Overwritten context indices to snapshot at crossed block boundaries.
    pub snapshots: Vec<usize>,
}

impl StepOutputs {
    /// Ordinary single-token or multi-token commit with every produced token standing.
    pub fn committed(tokens: Vec<Token>) -> Self {
        let len = tokens.len();
        Self {
            tokens,
            commit_mask: vec![true; len],
            named: BTreeMap::new(),
            snapshots: Vec::new(),
        }
    }

    /// Attaches an explicit commit mask returned by the `accept` operator.
    pub fn with_commit(mut self, mask: Vec<bool>) -> Self {
        self.commit_mask = mask;
        self
    }

    /// Attaches a named output written to the durable request record (`request.output(name)`).
    pub fn with_output(mut self, name: impl Into<String>, values: Vec<f32>) -> Self {
        self.named.insert(name.into(), values);
        self
    }

    /// Tokens accepted by `commit_mask`, in order.
    pub fn accepted_tokens(&self) -> Vec<Token> {
        self.tokens
            .iter()
            .zip(
                self.commit_mask
                    .iter()
                    .copied()
                    .chain(std::iter::repeat(true)),
            )
            .filter_map(|(&tok, keep)| keep.then_some(tok))
            .collect()
    }
}

/// Swappable `sample` operator contract (`Kernel<Sample>`): built-in or `packages/mock::Fixed`.
pub trait SampleOp: Send + Sync {
    fn sample(&self, request: u64, logits: &[f32]) -> Token;
}

/// Swappable `accept` operator contract (`Kernel<Accept>`): built-in or `packages/mock::Agreed`.
pub trait AcceptOp: Send + Sync {
    /// Given proposed `drafts` and target-sampled `chosen` tokens (`chosen.len() == drafts.len() + 1`),
    /// returns `(accepted_draft_count, commit_mask)`.
    fn accept(&self, drafts: &[Token], chosen: &[Token]) -> (usize, Vec<bool>);
}

/// Built-in greedy `sample` operator (argmax over logits).
pub struct ArgmaxSample;

impl SampleOp for ArgmaxSample {
    fn sample(&self, _request: u64, logits: &[f32]) -> Token {
        logits
            .iter()
            .enumerate()
            .max_by(|(_, a), (_, b)| a.total_cmp(b))
            .map_or(0, |(idx, _)| idx as Token)
    }
}

/// Mock `sample` operator matching `packages/mock::Fixed`: emits a fixed non-EOS token.
pub struct FixedSample {
    pub token: Token,
}

impl SampleOp for FixedSample {
    fn sample(&self, _request: u64, _logits: &[f32]) -> Token {
        self.token
    }
}

/// Built-in exact-match speculative `accept` operator.
pub struct ExactAccept;

impl AcceptOp for ExactAccept {
    fn accept(&self, drafts: &[Token], chosen: &[Token]) -> (usize, Vec<bool>) {
        let mut agreed = 0usize;
        for (&d, &c) in drafts.iter().zip(chosen.iter()) {
            if d == c {
                agreed += 1;
            } else {
                break;
            }
        }
        let mut mask = vec![false; chosen.len()];
        for slot in mask.iter_mut().take((agreed + 1).min(chosen.len())) {
            *slot = true;
        }
        (agreed, mask)
    }
}

/// Mock `accept` operator matching `packages/mock::Agreed`: accepts `min(script_accept, drafts.len())`.
pub struct ScriptedAccept {
    pub accept: usize,
}

impl AcceptOp for ScriptedAccept {
    fn accept(&self, drafts: &[Token], chosen: &[Token]) -> (usize, Vec<bool>) {
        let agreed = self.accept.min(drafts.len());
        let mut mask = vec![false; chosen.len()];
        for slot in mask.iter_mut().take((agreed + 1).min(chosen.len())) {
            *slot = true;
        }
        (agreed, mask)
    }
}

/// Unified model step contract invoked by [`StepLoop`].
pub trait StepModel {
    fn contexts(&self) -> Vec<ContextDecl>;
    fn next(
        &self,
        request: u64,
        committed: usize,
        prompt_len: usize,
        generated: usize,
    ) -> Option<NextCall>;
    fn forward(
        &self,
        request: u64,
        call: &NextCall,
        tokens: u32,
        sample: &dyn SampleOp,
        accept: &dyn AcceptOp,
    ) -> Result<StepOutputs>;
}

/// Schedule policy function evaluated inside [`StepLoop`].
pub type ScheduleFn = Box<dyn FnMut(&[(u64, u32)], Budget, u32) -> Vec<Batch> + Send>;

/// One unified step loop joining `Scheduler`, `Executor`, `Contexts`, `Requests`, `Registry`,
/// `TierRegistry`, and operator-dispatched `sample`/`accept`.
pub struct StepLoop {
    scheduler: Scheduler,
    executor: Executor,
    contexts: ContextManager,
    requests: Requests,
    schedules: Registry<ScheduleFn>,
    samples: Registry<Box<dyn SampleOp>>,
    accepts: Registry<Box<dyn AcceptOp>>,
    /// Map from external request id to `Contexts` index and prompt length.
    req_ctx: BTreeMap<u64, (usize, usize)>,
    pending_calls: BTreeMap<u64, NextCall>,
    unregistered_schedules: usize,
}

impl StepLoop {
    /// Builds a step loop with built-in `"arrival"` schedule, built-in `ArgmaxSample`, built-in
    /// `ExactAccept`, and `tiers`.
    #[expect(
        clippy::too_many_arguments,
        reason = "keeps each core machine parameter explicit without introducing a parameter bag"
    )]
    pub fn new(
        groups: u32,
        ranks_per_group: u32,
        budget: Budget,
        stall_bound: u32,
        decls: Vec<ContextDecl>,
        block_size: usize,
        max_len: usize,
        blocks_per_group: usize,
        tiers: TierRegistry,
    ) -> Self {
        let caps = vec![blocks_per_group; groups as usize];
        let total = blocks_per_group * groups as usize;
        let mut schedules: Registry<ScheduleFn> = Registry::new();
        let _ = schedules.register(
            "Schedule",
            "schedule",
            Box::new(|ready: &[(u64, u32)], budget: Budget, groups: u32| {
                if ready.is_empty() || groups == 0 {
                    return Vec::new();
                }
                let mut work = Vec::new();
                let mut tok_left = budget.tokens;
                for &(req, pending) in ready.iter().take(budget.requests as usize) {
                    if tok_left == 0 {
                        break;
                    }
                    let take = pending.min(tok_left);
                    if take > 0 {
                        work.push(Work {
                            request: req,
                            tokens: take,
                        });
                        tok_left -= take;
                    }
                }
                if work.is_empty() {
                    Vec::new()
                } else {
                    vec![Batch { group: 0, work }]
                }
            }),
        );

        let mut samples: Registry<Box<dyn SampleOp>> = Registry::new();
        let _ = samples.register("Kernel", "sample", Box::new(ArgmaxSample));

        let mut accepts: Registry<Box<dyn AcceptOp>> = Registry::new();
        let _ = accepts.register("Kernel", "accept", Box::new(ExactAccept));

        Self {
            scheduler: Scheduler::new(groups, budget, stall_bound),
            executor: Executor::new(ranks_per_group),
            contexts: ContextManager::new(block_size, max_len, decls, caps, total, tiers),
            requests: Requests::new(0..ranks_per_group),
            schedules,
            samples,
            accepts,
            req_ctx: BTreeMap::new(),
            pending_calls: BTreeMap::new(),
            unregistered_schedules: 0,
        }
    }

    /// Registers a deployment schedule covering built-in `"arrival"`.
    pub fn register_schedule(&mut self, f: ScheduleFn) -> Result<()> {
        self.schedules
            .register("Schedule", "schedule", f)
            .map_err(|f| Error::Invalid(format!("{f:?}")))
    }

    /// Registers a `sample` kernel (e.g., `FixedSample` from `packages/mock`).
    pub fn register_sample(&mut self, op: Box<dyn SampleOp>) -> Result<()> {
        self.samples
            .register("Kernel", "sample", op)
            .map_err(|f| Error::Invalid(format!("{f:?}")))
    }

    /// Registers an `accept` kernel (e.g., `ScriptedAccept` from `packages/mock`).
    pub fn register_accept(&mut self, op: Box<dyn AcceptOp>) -> Result<()> {
        self.accepts
            .register("Kernel", "accept", op)
            .map_err(|f| Error::Invalid(format!("{f:?}")))
    }

    /// Seals all registries once deployment `main` completes.
    pub fn seal(&mut self) {
        self.schedules.seal();
        self.samples.seal();
        self.accepts.seal();
    }

    /// Admits a request through `Requests`, `Contexts` (+ `TierRegistry`), and `Model::next`.
    pub fn admit(
        &mut self,
        request_id: u64,
        prompt: Vec<Token>,
        seed: u64,
        model: &dyn StepModel,
    ) -> Result<usize> {
        let prompt_len = prompt.len();
        self.requests.take(ReqInput::Admit {
            request: request_id,
            prompt: prompt.clone(),
            seed,
        });
        self.requests.take(ReqInput::Mount {
            request: request_id,
        });
        while self.requests.next().is_some() {}

        let (ctx_req, prefix, _) = self.contexts.admit_with_tiers(0, prompt)?;
        self.req_ctx.insert(request_id, (ctx_req, prompt_len));
        let cached_prefix = prefix.min(prompt_len.saturating_sub(1));
        if cached_prefix > 0 {
            self.requests.take(ReqInput::Launch {
                request: request_id,
                count: cached_prefix,
            });
            let ranks = self.executor.rank_count();
            for rank in 0..ranks {
                self.requests.take(ReqInput::RankFinish {
                    request: request_id,
                    rank,
                });
            }
            self.requests.take(ReqInput::ContextCommit {
                request: request_id,
            });
            self.requests.take(ReqInput::RecordCommitPosOnly {
                request: request_id,
            });
            while self.requests.next().is_some() {}
        }

        if let Some(call) = model.next(request_id, prefix, prompt_len, 0) {
            self.scheduler.take(SchedInput::Arrived {
                request: request_id,
                pending: call.tokens,
            });
            self.pending_calls.insert(request_id, call);
        }
        Ok(prefix)
    }

    /// Executes one full turn of the unified step loop (`Model::next` -> `Schedule::pick` ->
    /// `Scheduler::check` / stall watchdog `unregister` -> `Contexts::Pick/Forward/Commit` ->
    /// `Executor` -> `Requests` commit).
    pub fn step(&mut self, model: &dyn StepModel) -> Result<Vec<Fault>> {
        let mut faults = Vec::new();

        // Build ready demand view from current `Model::next` calls.
        let ready: Vec<(u64, u32)> = self
            .pending_calls
            .iter()
            .filter(|&(&req, _)| self.scheduler.is_ready(req))
            .map(|(&req, call)| (req, call.tokens))
            .collect();

        let budget = self.scheduler.budget();
        let groups = self.scheduler.groups();
        let picked = if let Some(sched_fn) = self.schedules.resolve("Schedule", "schedule") {
            // Invoke via interior mutability pattern by temporarily unregistering & re-reading?
            // Use `resolve_mut` pattern via raw call on Box<FnMut>:
            let _ = sched_fn;
            self.invoke_schedule(&ready, budget, groups)
        } else {
            Vec::new()
        };

        self.scheduler.take(SchedInput::Picked(picked));
        let mut launched = Vec::new();
        while let Some(out) = self.scheduler.next() {
            match out {
                SchedOutput::Launch(batch) => launched.push(batch),
                SchedOutput::Fault(fault) => {
                    if matches!(fault, Fault::Stalled { .. }) {
                        // Watchdog triggers `unregister("Schedule", "schedule")` back to `arrival`.
                        if self.schedules.unregister("Schedule", "schedule").is_some() {
                            self.unregistered_schedules += 1;
                        }
                    }
                    faults.push(fault);
                }
                SchedOutput::Ended(req) => {
                    self.requests.take(ReqInput::RecordFinish {
                        request: req,
                        named_outputs: BTreeMap::new(),
                    });
                    while self.requests.next().is_some() {}
                    self.pending_calls.remove(&req);
                }
            }
        }

        let ranks = self.executor.rank_count();
        for batch in launched {
            self.executor.take(ExecutorInput::HandBatch);
            for rank in 0..ranks {
                self.executor.take(ExecutorInput::RankStep { rank });
            }

            for work in &batch.work {
                let Some(call) = self.pending_calls.get(&work.request).cloned() else {
                    continue;
                };
                let Some(&(ctx_req, prompt_len)) = self.req_ctx.get(&work.request) else {
                    continue;
                };

                self.contexts.apply(
                    "Pick",
                    CtxInput::Pick {
                        request: ctx_req,
                        tokens: work.tokens as usize,
                        drafts: call.drafts.clone(),
                    },
                )?;
                // `Requests::Launch` tracks positions already present in the record before this
                // step commits new tokens; draft tokens are speculative and committed one by one.
                let launch_count = (work.tokens as usize)
                    .saturating_sub(call.drafts.len())
                    .max(1);
                self.requests.take(ReqInput::Launch {
                    request: work.request,
                    count: launch_count,
                });

                let sample_op = self
                    .samples
                    .resolve("Kernel", "sample")
                    .ok_or_else(|| Error::Invariant("no sample kernel registered".into()))?;
                let accept_op = self
                    .accepts
                    .resolve("Kernel", "accept")
                    .ok_or_else(|| Error::Invariant("no accept kernel registered".into()))?;

                let out = model.forward(
                    work.request,
                    &call,
                    work.tokens,
                    sample_op.as_ref(),
                    accept_op.as_ref(),
                )?;

                self.contexts
                    .apply("Forward", CtxInput::Forward { request: ctx_req })?;
                for rank in 0..ranks {
                    self.requests.take(ReqInput::RankFinish {
                        request: work.request,
                        rank,
                    });
                }

                let accepted = out.accepted_tokens();
                let accepted_drafts = accepted.len().saturating_sub(1).min(call.drafts.len());
                let sampled = accepted.last().copied();
                self.contexts.apply(
                    "Commit",
                    CtxInput::Commit {
                        request: ctx_req,
                        accepted: accepted_drafts,
                        sampled,
                        snapshots: out.snapshots.clone(),
                    },
                )?;

                let new_pos = self.contexts.core().requests()[ctx_req].n;
                let encoded_named: BTreeMap<String, Vec<u8>> = out
                    .named
                    .into_iter()
                    .map(|(k, vals)| {
                        let bytes: Vec<u8> = vals.iter().flat_map(|v| v.to_le_bytes()).collect();
                        (k, bytes)
                    })
                    .collect();

                if accepted.is_empty() {
                    self.requests.take(ReqInput::ContextCommit {
                        request: work.request,
                    });
                    self.requests.take(ReqInput::RecordCommitPosOnly {
                        request: work.request,
                    });
                } else {
                    for (idx, &tok) in accepted.iter().enumerate() {
                        if idx > 0 {
                            self.requests.take(ReqInput::Launch {
                                request: work.request,
                                count: 1,
                            });
                            for rank in 0..ranks {
                                self.requests.take(ReqInput::RankFinish {
                                    request: work.request,
                                    rank,
                                });
                            }
                        }
                        self.requests.take(ReqInput::ContextCommit {
                            request: work.request,
                        });
                        let named_outputs = if idx + 1 == accepted.len() {
                            encoded_named.clone()
                        } else {
                            BTreeMap::new()
                        };
                        self.requests.take(ReqInput::RecordCommitToken {
                            request: work.request,
                            token: tok,
                            named_outputs,
                        });
                    }
                }
                while self.requests.next().is_some() {}

                let generated = self
                    .requests
                    .records()
                    .get(&work.request)
                    .map_or(0, |r| r.generated.len());
                if let Some(next_call) = model.next(work.request, new_pos, prompt_len, generated) {
                    self.pending_calls.insert(work.request, next_call);
                } else {
                    self.pending_calls.remove(&work.request);
                }
            }

            for rank in 0..ranks {
                self.executor.take(ExecutorInput::DeviceEnd { rank });
                self.executor.take(ExecutorInput::ReportEnded { rank });
            }
            while self.executor.next().is_some() {}
            self.scheduler
                .take(SchedInput::Finished { group: batch.group });
            while let Some(out) = self.scheduler.next() {
                if let SchedOutput::Ended(req) = out {
                    if let Some(next_call) = self.pending_calls.get(&req) {
                        self.scheduler.take(SchedInput::Arrived {
                            request: req,
                            pending: next_call.tokens,
                        });
                    } else {
                        self.requests.take(ReqInput::RecordFinish {
                            request: req,
                            named_outputs: BTreeMap::new(),
                        });
                        while self.requests.next().is_some() {}
                    }
                }
            }
        }

        // Refresh demand for idle requests whose `Model::next` wants another step.
        for (&req, call) in &self.pending_calls {
            if !self.scheduler.is_ready(req) {
                self.scheduler.take(SchedInput::Demand {
                    request: req,
                    pending: call.tokens,
                });
            }
        }

        self.requests
            .check()
            .map_err(|e| Error::Invariant(format!("Requests invariant failed: {e}")))?;
        self.executor
            .check()
            .map_err(|e| Error::Invariant(format!("Executor invariant failed: {e}")))?;
        Ok(faults)
    }

    fn invoke_schedule(&mut self, ready: &[(u64, u32)], budget: Budget, groups: u32) -> Vec<Batch> {
        // Temporarily inspect via mutable access on `Registry`? Use `resolve_mut` helper below.
        if let Some(f) = self.schedules.resolve_mut("Schedule", "schedule") {
            f(ready, budget, groups)
        } else {
            Vec::new()
        }
    }

    pub fn requests(&self) -> &Requests {
        &self.requests
    }

    pub fn contexts(&self) -> &ContextManager {
        &self.contexts
    }

    pub fn unregistered_schedules(&self) -> usize {
        self.unregistered_schedules
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use uniserve_core::contexts::Kind;

    use super::*;
    use crate::memory::tier::TierBackend;

    struct SyntheticHitTier {
        seed: u64,
    }

    impl TierBackend for SyntheticHitTier {
        fn name(&self) -> &str {
            "synthetic"
        }

        fn holds(&self, _key: &uniserve_core::Key) -> bool {
            true
        }

        fn get(&self, key: &uniserve_core::Key, dst: &mut [u8]) -> Result<()> {
            let mut state = self.seed ^ u64::from_le_bytes(key.0[0..8].try_into().unwrap());
            for byte in dst.iter_mut() {
                state = state.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                *byte = (state >> 56) as u8;
            }
            Ok(())
        }

        fn put(&self, _key: &uniserve_core::Key, _src: &[u8]) -> Result<()> {
            Ok(())
        }
    }

    /// Speculative causal model calling `sample` and `accept` operators directly.
    struct SpeculativeModel {
        max_generated: usize,
        drafts_per_step: usize,
    }

    impl StepModel for SpeculativeModel {
        fn contexts(&self) -> Vec<ContextDecl> {
            vec![
                ContextDecl::new("kv", Kind::Append, 0, false),
                ContextDecl::new("recurrent", Kind::Overwrite, 0, false),
            ]
        }

        fn next(
            &self,
            _request: u64,
            committed: usize,
            prompt_len: usize,
            generated: usize,
        ) -> Option<NextCall> {
            if generated >= self.max_generated {
                return None;
            }
            if committed + 1 < prompt_len {
                Some(NextCall {
                    function: "forward".to_owned(),
                    tokens: (prompt_len - 1 - committed) as u32,
                    drafts: Vec::new(),
                })
            } else {
                let drafts: Vec<Token> =
                    (0..self.drafts_per_step).map(|i| 100 + i as u32).collect();
                Some(NextCall {
                    function: "verify".to_owned(),
                    tokens: (1 + drafts.len()) as u32,
                    drafts,
                })
            }
        }

        fn forward(
            &self,
            request: u64,
            call: &NextCall,
            _tokens: u32,
            sample: &dyn SampleOp,
            accept: &dyn AcceptOp,
        ) -> Result<StepOutputs> {
            if call.function == "forward" {
                return Ok(StepOutputs::committed(Vec::new()));
            }
            let logits = [0.1, 0.9, 0.2, 0.3];
            let chosen_one = sample.sample(request, &logits);
            if call.drafts.is_empty() {
                return Ok(
                    StepOutputs::committed(vec![chosen_one]).with_output("survival", vec![1.0])
                );
            }
            let chosen = vec![chosen_one; call.drafts.len() + 1];
            let (agreed, mask) = accept.accept(&call.drafts, &chosen);
            Ok(StepOutputs::committed(chosen)
                .with_commit(mask)
                .with_output("survival", vec![agreed as f32]))
        }
    }

    #[test]
    fn swapping_accept_and_sample_operators_controls_committed_drafts_and_named_outputs() {
        let model = SpeculativeModel {
            max_generated: 4,
            drafts_per_step: 4,
        };
        let mut tiers = TierRegistry::with_host(1 << 20);
        // `Tier: mock` skips prefill so step 1 starts speculative decode directly!
        tiers.register(Arc::new(SyntheticHitTier { seed: 42 }));

        let mut loop_ = StepLoop::new(
            1,
            2,
            Budget {
                tokens: 16,
                requests: 4,
            },
            2,
            model.contexts(),
            4,
            32,
            32,
            tiers,
        );
        // Swap `sample` -> FixedSample(1000) and `accept` -> ScriptedAccept(3) (packages/mock!).
        loop_
            .register_sample(Box::new(FixedSample { token: 1000 }))
            .unwrap();
        loop_
            .register_accept(Box::new(ScriptedAccept { accept: 3 }))
            .unwrap();
        loop_.seal();

        // 9-token prompt = 2 full blocks of 4 tokens + 1 final token: `Tier: mock` hits all 8
        // prefix positions (matching `Contexts.tla` `Depths(r) = 0..(Len-1)`), so step 1 starts
        // speculative verification directly without prefilling the prefix blocks.
        let prefix = loop_
            .admit(1, vec![1, 2, 3, 4, 5, 6, 7, 8, 9], 42, &model)
            .unwrap();
        assert_eq!(
            prefix, 8,
            "Tier: mock hits all full prompt prefix blocks without prefill"
        );

        let faults = loop_.step(&model).unwrap();
        assert!(faults.is_empty());

        // ScriptedAccept(3) commits 3 accepted drafts + 1 bonus token = 4 tokens of 1000, and
        // records the named output `"survival" = 3.0_f32` on the durable request record!
        let rec = &loop_.requests().records()[&1];
        assert_eq!(rec.generated, vec![1000, 1000, 1000, 1000]);
        assert_eq!(
            rec.named_outputs.get("survival"),
            Some(&3.0_f32.to_le_bytes().to_vec())
        );
    }

    #[test]
    fn stalled_schedule_unregisters_to_builtin_arrival_with_zero_failed_requests() {
        let model = SpeculativeModel {
            max_generated: 1,
            drafts_per_step: 0,
        };
        let mut loop_ = StepLoop::new(
            1,
            1,
            Budget {
                tokens: 16,
                requests: 4,
            },
            1,
            model.contexts(),
            4,
            32,
            32,
            TierRegistry::with_host(1 << 20),
        );
        // Faulty schedule that always returns empty batches.
        loop_
            .register_schedule(Box::new(|_ready, _budget, _groups| Vec::new()))
            .unwrap();
        loop_.seal();

        loop_.admit(1, vec![1, 2, 3, 4], 7, &model).unwrap();
        // Step 1: idle=1 <= stall(1), no fault yet.
        assert!(loop_.step(&model).unwrap().is_empty());
        // Step 2: idle=2 > stall(1) -> Fault::Stalled + unregister("Schedule", "schedule")!
        let faults = loop_.step(&model).unwrap();
        assert!(matches!(faults.as_slice(), [Fault::Stalled { .. }]));
        assert_eq!(loop_.unregistered_schedules(), 1);

        // Step 3: built-in `arrival` takes over seamlessly, advances prefill, then Step 4 emits the token!
        assert!(loop_.step(&model).unwrap().is_empty());
        assert_eq!(loop_.requests().records()[&1].rec_pos, 3);
        assert!(loop_.step(&model).unwrap().is_empty());
        assert_eq!(loop_.requests().records()[&1].generated.len(), 1);
    }
}
