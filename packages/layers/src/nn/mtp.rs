//! The drafting chain of a one-layer multi-token-prediction (MTP) drafter, whatever the model's
//! drafter computes in its layer.
//!
//! The drafter runs inside the target's forward (and its CUDA graph):
//!
//! 1. An entry pass over every token of the step writes the drafter's entry of each standing
//!    position into its draft cache, and each row's last standing output predicts the first draft.
//! 2. `drafts - 1` chained passes of one token a row each embed the previous draft at the position
//!    after it, write its entry `ahead` of the commit, and predict the next draft.
//! 3. The drafts are packed into a [`Proposal`] of shape `[rows, drafts]` with chain parents
//!    `[-1, 0, 1, ...]`.
//!
//! The model supplies what one pass computes ([`MtpStep`]): its input fusion of the token
//! embedding and the target's hidden rows, its drafter layer and its greedy read-out. The chain
//! supplies every coordinate a pass writes and reads by ([`Pass`]) and the acceptance of a
//! verification ([`MtpChain::accept`]).

use hlse::compute::{self, Arg, Grid, Source, Value};
use hlse::context;
use hlse::model::{Outputs, Proposal};
use hlse::progress::{Drafting, Rule};
use serde::Deserialize;

use crate::nn::{attention_context, distribution};
use crate::ops::{
    Accept, AcceptArgs, DEFAULT_SPAN, IndexSelect, IndexSelectArgs, KEYS, MarkovSample,
    MarkovSampleArgs,
};
use crate::prelude::*;

const MTP_STEP_CUDA: Source = Source::Cuda {
    files: &[
        hlse::kernel_file!("build.py", "mtp/mtp_step_build.py"),
        hlse::kernel_file!("mtp_step.cu", "mtp/mtp_step.cu"),
    ],
    module: "build",
};

/// Multi-token prediction (MTP) drafter layer count declared by a checkpoint
/// (`mtp_num_hidden_layers`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Deserialize)]
pub struct MtpConfig {
    #[serde(default)]
    pub mtp_num_hidden_layers: usize,
}

impl MtpConfig {
    /// Whether the checkpoint carries at least one MTP drafter layer.
    #[must_use]
    pub const fn enabled(self) -> bool {
        self.mtp_num_hidden_layers > 0
    }

    /// Validates that the checkpoint declares exactly `expected` drafter layers for `model`.
    pub fn expect_layers(self, model: &str, expected: usize) -> Result<()> {
        if self.mtp_num_hidden_layers != expected {
            return Err(Error::new(format!(
                "{model}'s drafter is {expected} layer(s), and the checkpoint declares {}",
                self.mtp_num_hidden_layers
            )));
        }
        Ok(())
    }
}

/// Where one pass of the drafter writes and reads its draft cache.
///
/// The entry pass leaves `lengths`, `offsets` and `queries` unbound (the base's columns of the
/// step) and states each token's write `slots`, `-1` for a position that does not stand. A
/// chained pass states all of them: one query a live row (`queries`, `offsets` over the rows), the
/// positions each row sees once its draft is written (`lengths`), and its draft's slot.
#[derive(Clone, Copy)]
pub struct Pass<'a> {
    /// `[tokens]` I32 (or `[axes, tokens]` for a step that places image rows): each token's
    /// position, a view of the chain's positions.
    pub positions: &'a Tensor,
    /// The pass's `(cos, sin)` rotation factors of `positions` under the target's rotary.
    pub rope: (&'a Tensor, &'a Tensor),
    /// `[rows]` U32 override of the positions each row sees, or unbound.
    pub lengths: &'a Tensor,
    /// `[rows + 1]` U32 override of each row's first token, or unbound.
    pub offsets: &'a Tensor,
    /// `[rows]` U32 override of each row's queries, or unbound.
    pub queries: &'a Tensor,
    /// `[tokens]` I64: the slot each token writes its entry at, `-1` for none.
    pub slots: &'a Tensor,
    /// `[rows]` U32 in a chained pass, unbound in the entry pass: the step's token each row's
    /// draft follows (its last standing one), whose state a drafter that keeps an overwritten
    /// context reads and advances: in a verification the ring page after that token
    /// (`hlse::context::Field::token_pages`), which the commit makes the row's current one.
    pub last: &'a Tensor,
    /// The tokens of a row's span: one in a chained pass, [`DEFAULT_SPAN`] (the step's own) in
    /// the entry pass.
    pub span: usize,
}

impl Pass<'_> {
    /// Whether this is the entry pass, over the step's own tokens and columns.
    pub fn is_entry(&self) -> bool {
        self.span == DEFAULT_SPAN
    }
}

/// What one pass of a model's drafter computes, over the contexts `C` it keeps.
pub trait MtpStep<C: ?Sized> {
    /// The draft cache among `contexts`: the appended context whose pages the chain places its
    /// passes' entries by.
    fn cache<'c>(&self, contexts: &'c mut C) -> &'c mut Context;

    /// The drafter's output rows of tokens `ids`, `[tokens]` U32, each the token after the one
    /// `hidden` (`[tokens, width]`, the target's or the previous pass's output rows) belongs to,
    /// writing its entries into `contexts` at `pass`'s slots. The output rows have the width of
    /// `hidden`, so a chained pass reads its predecessor's.
    fn step(
        &self,
        ids: &Tensor,
        hidden: &Tensor,
        pass: Pass<'_>,
        contexts: &mut C,
    ) -> Result<Tensor>;

    /// The greedy draft after every row of `hidden`, `[rows]` U32.
    fn greedy(&self, hidden: &Tensor) -> Result<Tensor>;

    /// The whole-vocabulary logits after every row of `hidden`, `[rows, vocab_size]` F32, used by
    /// sampled drafting (`Drafting::Sampled`) to draw drafts and record their distributions.
    fn logits(&self, hidden: &Tensor) -> Result<Tensor>;

    /// The rotation factors of `positions` (`[tokens]`, or `[axes, tokens]`).
    fn rope(&self, positions: &Tensor) -> Result<(Tensor, Tensor)>;

    /// Whether a chained draft pass of `rows` rows reads precomputed `(cos, sin)` tables from
    /// [`Self::rope`]. Drafters whose fused attention computes rotations internally from
    /// `inv_freq` return `false` to skip the unused trigonometric pass.
    fn needs_chained_rope(&self, _rows: usize) -> bool {
        true
    }
}

/// The draft cache of a drafter whose layer keeps `context` (an appended context of one layer),
/// chaining `drafts` proposals a step ([`MtpChain::context`]).
///
/// Its entry at a position embeds the token after it, so position `p` depends on the input
/// through `p + 1` (`after(1)`: its blocks are keyed over one more token and published once the
/// record holds it). A step's chain writes the entries of its `drafts - 1` chained drafts at the
/// positions after the row's last standing one, past what the step commits (`ahead(drafts - 1)`:
/// the base reserves them with the step and publishes none of them). A model whose checkpoint
/// carries the drafter declares it whatever the drafts, zero among them, as the draft cache
/// (`Context::draft`), so the cache's layout is the same for every count and a kernel generation
/// that starts speculating verifies over it; only the chain's reach past a step follows the drafts.
pub fn draft_cache(context: Context, drafts: usize) -> Context {
    context.ahead(drafts.saturating_sub(1)).after(1).draft()
}

/// The draft cache of a drafter whose one attention layer keeps `kv` (the rank's slice of the
/// key/value heads, their width and element type): [`draft_cache`] over its keys and values.
pub fn draft_context(
    (kv_heads, head_dim, dtype): (AxisRange, usize, DType),
    drafts: usize,
) -> Context {
    draft_cache(attention_context(1, kv_heads, head_dim, dtype), drafts)
}

/// Borrowed batch inputs for [`MtpChain::finish_step`].
pub struct MtpStepInputs<'a> {
    /// Whether this step is a speculative verification (`Batch::function() == VERIFY`).
    pub is_verify: bool,
    /// `[tokens]` U32: input token ids (`Batch::ids`).
    pub ids: &'a Tensor,
    /// `[tokens]` U32: next staged prompt/verify token (`Batch::following`).
    pub following: &'a Tensor,
    /// `[logits]` U32: sampling token indices (`Batch::logits`).
    pub logits: &'a Tensor,
    /// `[tokens]` I32: proposal parent indices (`Batch::parents`).
    pub parents: &'a Tensor,
    /// `[tokens]` or `[axes, tokens]` I32: token positions (`Batch::positions`).
    pub positions: &'a Tensor,
    /// Target `(cos, sin)` rotation factors for `positions`.
    pub entry_rope: (&'a Tensor, &'a Tensor),
    /// `[rows + 1]` U32: row token offsets (`Batch::offsets`).
    pub offsets: &'a Tensor,
    /// `[logits, columns]` F32: per-logits-row sampling parameters (`Batch::sampling`).
    pub sampling: &'a Tensor,
    /// `[stages, tokens]` F32: acceptance and draft draws (`Batch::draws`).
    pub draws: &'a Tensor,
    /// `[kept, vocabulary]` F32: draft distributions carried from the proposing step
    /// (`Batch::draft`), read when verification judges against draft distributions.
    pub draft: &'a Tensor,
    /// `[tokens]` I32: row index into `draft` for each token (`Batch::draft_rows`), `-1` for none.
    pub draft_rows: &'a Tensor,
}

/// The target step's borrowed tensors that [`MtpChain::propose`] drafts after.
pub struct DraftStep<'a> {
    /// `[tokens]` U32: the next staged token of a prompt chunk, or the prompt token after it
    /// (`Batch::following`).
    pub following: &'a Tensor,
    /// `[logits]` U32: the sampling token indices of the step (`Batch::logits`).
    pub logits: &'a Tensor,
    /// `[tokens]` or `[axes, tokens]` I32: each token's position (`Batch::positions`).
    pub positions: &'a Tensor,
    /// The target's `(cos, sin)` rotation factors for `positions`.
    pub entry_rope: (&'a Tensor, &'a Tensor),
    /// `[rows + 1]` U32: where each row's tokens begin (`Batch::offsets`).
    pub offsets: &'a Tensor,
    /// `[tokens, width]`: the target's final hidden states.
    pub hidden: &'a Tensor,
    /// In a verification (`commit.is_some()`), the committed token after each position
    /// (`[tokens]` U32); otherwise the token chosen at each logits row (`[logits]` U32).
    pub chosen: &'a Tensor,
    /// `[tokens]` U32: a verification's commit flags; `None` outside verification.
    pub commit: Option<&'a Tensor>,
    /// `[logits, columns]` F32: per-logits-row sampling parameters (`Batch::sampling`).
    pub sampling: &'a Tensor,
    /// `[stages, tokens]` F32: acceptance and draft draws (`Batch::draws`).
    pub draws: &'a Tensor,
}

/// The chain of a one-layer MTP drafter proposing `drafts` tokens a step.
pub struct MtpChain {
    drafts: usize,
    vocab_size: usize,
    /// `[depths]` F32 on the device: the rates a verification accepts the drafts by
    /// (`Checkpoint::acceptance`), read when the drafter opens.
    rates: Tensor,
    /// The rule a verification judges the drafts by (`Rule::Standard`, `Rule::Block`, or
    /// `Rule::Synthetic`).
    rule: Rule,
    /// How each draft depth selects its token (`Drafting::Argmax` or `Drafting::Sampled`).
    drafting: Drafting,
    /// Whether verifications read target distributions (`Rule::reads_distributions`).
    reads: bool,
    /// Whether proposals keep draft distributions (`Acceptance::keeps_distributions`).
    keeps: bool,
}

impl MtpChain {
    /// The chain of `drafts` proposals over a vocabulary of `vocab_size` tokens, with the
    /// acceptance policy `checkpoint` states, placed on the device of `like`.
    pub fn open(
        checkpoint: &Checkpoint,
        drafts: usize,
        vocab_size: usize,
        like: &Tensor,
    ) -> Result<Self> {
        let acceptance = checkpoint.acceptance();
        let drafted = acceptance.drafting == Drafting::Sampled;
        let reads = acceptance.rule.reads_distributions(drafted);
        let keeps = acceptance.keeps_distributions();
        let rates = Tensor::host(&acceptance.rates, &[acceptance.rates.len()])?.to_device(like)?;

        Ok(Self {
            drafts,
            vocab_size,
            rates,
            rule: acceptance.rule,
            drafting: acceptance.drafting,
            reads,
            keeps,
        })
    }

    /// Number of speculative draft tokens proposed per step.
    pub fn drafts(&self) -> usize {
        self.drafts
    }

    /// The rates a verification accepts this drafter's proposals by, one a draft depth
    /// (`AcceptArgs::rates`).
    pub fn rates(&self) -> &Tensor {
        &self.rates
    }

    /// Whether verifications read target probability distributions (`Rule::reads_distributions`).
    pub fn reads_distributions(&self) -> bool {
        self.reads
    }

    /// Whether proposals retain draft probability distributions (`Acceptance::keeps_distributions`).
    pub fn keeps_distributions(&self) -> bool {
        self.keeps
    }

    /// The draft cache over `context`, the appended context the drafter's layer keeps
    /// ([`draft_cache`]).
    pub fn context(&self, context: Context) -> Context {
        draft_cache(context, self.drafts)
    }

    /// The acceptance of a verification: `(commit, committed)`, `[tokens]` U32 each, whether each
    /// token's choice stands and the committed token after each position, judged over the target's
    /// `chosen` tokens (or its `target_logits`, converted in place to target distributions when
    /// [`Self::reads_distributions`] is true) and optional draft distributions (`draft`,
    /// `draft_rows`).
    #[allow(clippy::too_many_arguments)]
    pub fn accept(
        &self,
        chosen: &Tensor,
        mut target_logits: Option<Tensor>,
        ids: &Tensor,
        parents: &Tensor,
        offsets: &Tensor,
        draws: &Tensor,
        draft: &Tensor,
        draft_rows: &Tensor,
    ) -> Result<(Tensor, Tensor)> {
        if self.reads {
            let target = target_logits.as_mut().ok_or_else(|| {
                Error::new("verification reads target distributions without target logits")
            })?;
            distribution(target)?;
        }

        let tokens = ids.len();
        let unbound = Tensor::unbound();
        let mut commit = Tensor::temporary(&[tokens], DType::U32);
        let mut committed = Tensor::temporary(&[tokens], DType::U32);
        call::<Accept>(AcceptArgs {
            chosen: if self.reads { &unbound } else { chosen },
            ids,
            parents,
            offsets,
            rule: self.rule,
            rates: &self.rates,
            draws,
            target: if self.reads {
                target_logits.as_ref().unwrap_or(&unbound)
            } else {
                &unbound
            },
            draft: if self.keeps { draft } else { &unbound },
            draft_rows: if self.keeps { draft_rows } else { &unbound },
            commit: &mut commit,
            committed: &mut committed,
        })?;
        Ok((commit, committed))
    }

    /// Completes a target step with this MTP drafter: runs verification acceptance when
    /// `inputs.is_verify` is true, drafts the next step's proposal over `hidden`, and assembles
    /// [`Outputs`] carrying the committed/chosen tokens, proposal, `hidden`, and optional
    /// verification commit flags.
    pub fn finish_step<C: ?Sized>(
        &self,
        drafter: &impl MtpStep<C>,
        inputs: &MtpStepInputs<'_>,
        hidden: Tensor,
        (chosen, target_logits): (Tensor, Option<Tensor>),
        contexts: &mut C,
    ) -> Result<Outputs> {
        let (tokens, commit) = match inputs.is_verify {
            true => {
                let (commit, committed) = self.accept(
                    &chosen,
                    target_logits,
                    inputs.ids,
                    inputs.parents,
                    inputs.offsets,
                    inputs.draws,
                    inputs.draft,
                    inputs.draft_rows,
                )?;
                drop(chosen);
                (committed, Some(commit))
            }
            false => {
                drop(target_logits);
                (chosen, None)
            }
        };
        let proposal = self.propose(
            drafter,
            &DraftStep {
                following: inputs.following,
                logits: inputs.logits,
                positions: inputs.positions,
                entry_rope: inputs.entry_rope,
                offsets: inputs.offsets,
                hidden: &hidden,
                chosen: &tokens,
                commit: commit.as_ref(),
                sampling: inputs.sampling,
                draws: inputs.draws,
            },
            contexts,
        )?;
        let outputs = Outputs::tokens(tokens).propose(proposal).hidden(hidden);
        Ok(match commit {
            Some(commit) => outputs.commit(commit),
            None => outputs,
        })
    }

    /// Runs the entry pass over the step's hidden rows followed by `self.drafts - 1` chained
    /// passes, returning the `[rows, self.drafts]` [`Proposal`].
    ///
    /// The entry at a position embeds the token after it: `step.following[t]` where the step
    /// states it, else the step's own choice after token `t` (`step.chosen[t]` in a verification
    /// when `step.commit` is `Some`, and `step.chosen[l]` for the logits row `l` of token `t`
    /// otherwise).
    pub fn propose<C: ?Sized>(
        &self,
        drafter: &impl MtpStep<C>,
        step: &DraftStep<'_>,
        contexts: &mut C,
    ) -> Result<Proposal> {
        self.propose_steps(drafter, step, contexts, self.drafts)
    }

    /// Runs the entry pass over the step's hidden rows followed by `steps.saturating_sub(1)`
    /// chained passes, returning a `[rows, steps]` [`Proposal`] for any `steps <= self.drafts`.
    ///
    /// Passing `steps == 0` still runs the entry pass so the drafter's KV cache stays synchronized
    /// with standing target positions, then returns an empty `[rows, 0]` proposal.
    pub fn propose_steps<C: ?Sized>(
        &self,
        drafter: &impl MtpStep<C>,
        step: &DraftStep<'_>,
        contexts: &mut C,
        steps: usize,
    ) -> Result<Proposal> {
        if steps > self.drafts {
            return Err(Error::new(format!(
                "MtpChain::propose_steps asked for {steps} draft steps, exceeding configured \
                 capacity {}",
                self.drafts
            )));
        }
        let DraftStep {
            following,
            logits,
            positions,
            entry_rope,
            offsets,
            hidden,
            chosen: chosen_or_committed,
            commit,
            sampling,
            draws,
        } = *step;
        let sampled = self.drafting == Drafting::Sampled && steps > 0;
        if sampled {
            let draft_draws = if draws.is_bound() {
                draws
                    .shape()
                    .first()
                    .map_or(0, |held| held.saturating_sub(2))
            } else {
                0
            };
            if draft_draws < steps {
                return Err(Error::new(format!(
                    "MtpChain sampled drafting of {steps} drafts requires at least {steps} draft \
                     draws per token, got {draft_draws}"
                )));
            }
        }
        let tokens = following.len();
        let rows = offsets.len().saturating_sub(1);
        let pos_shape = positions.shape();
        let pos_axes = if pos_shape.len() == 2 {
            pos_shape[0]
        } else {
            1
        };

        // Read the lent draft-cache page metadata (`tables` and their `writable` bits, `lengths`,
        // `queries`, `page`): a draft writes only the blocks the step may write.
        let (tables, writable, lengths, queries, page) = {
            let (_, present) = drafter.cache(contexts).split();
            let pages = context::pages(present, 0, KEYS)?;
            (
                pages.tables,
                pages.writable,
                pages.lengths,
                pages.queries,
                pages.page,
            )
        };
        let max_pages = tables.shape().get(1).copied().unwrap_or(1);
        let vocab_cap = self.vocab_size.saturating_sub(1);
        let chain_steps = steps.saturating_sub(1);

        // 1. The entry pass's inputs, each row's last standing token, every chained pass's
        //    coordinates, and (when drafting by sampling) each row's temperature and draft draws,
        //    all in one PDL launch.
        let mut next_ids = Tensor::temporary(&[tokens], DType::U32);
        let mut entry_slots = Tensor::temporary(&[tokens], DType::I64);
        let mut last_idx = Tensor::temporary(&[rows], DType::U32);
        let mut chain_offsets = Tensor::temporary(&[rows + 1], DType::U32);
        let mut chain_queries = Tensor::temporary(&[rows], DType::U32);

        let chain_pos_shape: Vec<usize> = if pos_axes == 1 {
            vec![chain_steps.max(1) * rows]
        } else {
            vec![pos_axes, chain_steps.max(1) * rows]
        };
        let mut chain_pos = Tensor::temporary(&chain_pos_shape, DType::I32);
        let mut chain_lens = Tensor::temporary(&[chain_steps.max(1), rows], DType::U32);
        let mut chain_slots = Tensor::temporary(&[chain_steps.max(1), rows], DType::I64);
        let mut temperatures =
            Tensor::temporary(&[if sampled { rows.max(1) } else { 1 }], DType::F32);
        let mut uniforms = Tensor::temporary(
            &[
                if sampled { steps } else { 1 },
                if sampled { rows.max(1) } else { 1 },
            ],
            DType::F32,
        );

        // A forward reads no commit flags, and argmax drafting reads no sampling parameters or
        // draws: substitute already-bound F32 inputs (`draws`, or `self.rates` when unbound) so
        // every `Arg::Read` operand is backed by an initialized tensor.
        let is_verify = commit.is_some();
        let commit_arg = commit.unwrap_or(following);
        let param_cols = if sampled { sampling.width() } else { 0 };
        let draws_arg = if draws.is_bound() { draws } else { &self.rates };
        let parameters_arg = if param_cols > 0 { sampling } else { draws_arg };
        let prep_module = compute::module(
            MTP_STEP_CUDA,
            &[("KERNEL", Value::Text("hlse_mtp_prepare"))],
        )?;
        compute::launch(
            &prep_module,
            Grid::linear(rows.max(1)),
            &mut [
                Arg::Read(positions),
                Arg::Read(offsets),
                Arg::Read(&lengths),
                Arg::Read(&queries),
                Arg::Read(&tables),
                Arg::Read(&writable),
                Arg::Read(chosen_or_committed),
                Arg::Read(logits),
                Arg::Read(commit_arg),
                Arg::Read(following),
                Arg::Read(parameters_arg),
                Arg::Read(draws_arg),
                Arg::Write(&mut next_ids),
                Arg::Write(&mut entry_slots),
                Arg::Write(&mut last_idx),
                Arg::Write(&mut chain_offsets),
                Arg::Write(&mut chain_queries),
                Arg::Write(&mut chain_pos),
                Arg::Write(&mut chain_lens),
                Arg::Write(&mut chain_slots),
                Arg::Write(&mut temperatures),
                Arg::Write(&mut uniforms),
                Arg::from(rows),
                Arg::from(tokens),
                Arg::from(max_pages),
                Arg::from(vocab_cap),
                Arg::from(page),
                Arg::from(pos_axes),
                Arg::from(steps),
                Arg::from(usize::from(is_verify)),
                Arg::from(logits.len()),
                Arg::from(param_cols),
                Arg::from(usize::from(sampled)),
            ],
        )?;
        drop((lengths, queries, tables, writable));

        // 2. The entry pass over every token of the step, at the target's rotation.
        let unbound = Tensor::unbound();
        let entry_hidden = drafter.step(
            &next_ids,
            hidden,
            Pass {
                positions,
                rope: entry_rope,
                lengths: &unbound,
                offsets: &unbound,
                queries: &unbound,
                slots: &entry_slots,
                last: &unbound,
                span: DEFAULT_SPAN,
            },
            contexts,
        )?;
        drop((next_ids, entry_slots));

        if steps == 0 {
            drop((
                entry_hidden,
                last_idx,
                chain_pos,
                chain_lens,
                chain_slots,
                chain_offsets,
                chain_queries,
                temperatures,
                uniforms,
            ));
            let prop_tokens = Tensor::temporary(&[rows, 0], DType::U32);
            let prop_parents = Tensor::temporary(&[rows, 0], DType::I32);
            return Ok(Proposal::new(prop_tokens, prop_parents));
        }

        let mut current_hidden =
            Tensor::temporary(&[rows, entry_hidden.width()], entry_hidden.dtype());
        call::<IndexSelect>(IndexSelectArgs {
            x: &entry_hidden,
            indices: &last_idx,
            out: &mut current_hidden,
        })?;
        drop(entry_hidden);

        // When verifications read draft distributions (`self.keeps`), record each depth's FP32
        // distribution in `[rows, steps, vocab_size]` and draw from it via `MarkovSample`. When
        // drafting is greedy (or sampled on an all-greedy batch without kept distributions), stay on
        // the fused argmax path.
        let all_greedy = crate::step::greedy(sampling);
        let mut distributions = self
            .keeps
            .then(|| Tensor::temporary(&[rows, steps, self.vocab_size], DType::F32));
        let draw_depth =
            |hidden: &Tensor, depth: usize, distributions: &mut Option<Tensor>| -> Result<Tensor> {
                if !sampled || (!self.keeps && all_greedy) {
                    return drafter.greedy(hidden);
                }
                let logits = drafter.logits(hidden)?;
                let uniform = uniforms.narrow(0, depth, 1)?.reshape(&[rows])?;
                let (mut written, keeps) = match distributions.as_ref() {
                    Some(kept) => (
                        kept.reshape(&[rows, steps * self.vocab_size])?.narrow(
                            1,
                            depth * self.vocab_size,
                            self.vocab_size,
                        )?,
                        1,
                    ),
                    None => (Tensor::temporary(&[1], DType::F32), 0),
                };
                let mut tokens = Tensor::temporary(&[rows], DType::U32);
                call::<MarkovSample>(MarkovSampleArgs {
                    logits: &logits,
                    temperatures: &temperatures,
                    uniforms: &uniform,
                    distributions: &mut written,
                    tokens: &mut tokens,
                    keeps,
                })?;
                drop(logits);
                Ok(tokens)
            };

        let mut draft_cols: Vec<Tensor> = Vec::with_capacity(steps);
        draft_cols.push(draw_depth(&current_hidden, 0, &mut distributions)?);

        // 3. The chained passes `1..drafts`, one token a row (`span = 1`). The rotation of every
        //    chained pass is evaluated once in one launch when the drafter consumes `(cos, sin)`.
        if chain_steps > 0 {
            let chained_rope = match drafter.needs_chained_rope(rows) {
                true => Some(drafter.rope(&chain_pos)?),
                false => None,
            };

            for s in 0..chain_steps {
                let step_lens = chain_lens.narrow(0, s, 1)?.reshape(&[rows])?;
                let step_slots = chain_slots.narrow(0, s, 1)?.reshape(&[rows])?;
                let step_rope = match &chained_rope {
                    Some((all_cos, all_sin)) => Some((
                        all_cos.narrow(0, s * rows, rows)?,
                        all_sin.narrow(0, s * rows, rows)?,
                    )),
                    None => None,
                };
                let rope_refs = match &step_rope {
                    Some((cos, sin)) => (cos, sin),
                    None => (&unbound, &unbound),
                };
                let step_pos = chain_pos.narrow(pos_axes.min(2) - 1, s * rows, rows)?;

                let next_hidden = drafter.step(
                    &draft_cols[s],
                    &current_hidden,
                    Pass {
                        positions: &step_pos,
                        rope: rope_refs,
                        lengths: &step_lens,
                        offsets: &chain_offsets,
                        queries: &chain_queries,
                        slots: &step_slots,
                        last: &last_idx,
                        span: 1,
                    },
                    contexts,
                )?;
                drop((step_rope, step_pos, step_lens, step_slots, current_hidden));

                draft_cols.push(draw_depth(&next_hidden, s + 1, &mut distributions)?);
                current_hidden = next_hidden;
            }
            drop(chained_rope);
        }
        drop((
            current_hidden,
            last_idx,
            chain_pos,
            chain_lens,
            chain_slots,
            chain_offsets,
            temperatures,
            uniforms,
        ));

        // 4. The draft columns packed into `Proposal { tokens: [R, S] U32, parents: [R, S] I32 }`,
        //    up to 4 columns a PDL launch (one launch for `steps <= 4`).
        let mut prop_tokens = Tensor::temporary(&[rows, steps], DType::U32);
        let mut prop_parents = Tensor::temporary(&[rows, steps], DType::I32);
        let pack_module = compute::module(
            MTP_STEP_CUDA,
            &[("KERNEL", Value::Text("hlse_mtp_pack_proposal"))],
        )?;
        let pack_grid = Grid::linear(rows.div_ceil(64).max(1));
        for step_base in (0..steps).step_by(4) {
            let batch_count = (steps - step_base).min(4);
            let d0 = &draft_cols[step_base];
            let d1 = draft_cols.get(step_base + 1).unwrap_or(d0);
            let d2 = draft_cols.get(step_base + 2).unwrap_or(d0);
            let d3 = draft_cols.get(step_base + 3).unwrap_or(d0);
            compute::launch(
                &pack_module,
                pack_grid,
                &mut [
                    Arg::Read(d0),
                    Arg::Read(d1),
                    Arg::Read(d2),
                    Arg::Read(d3),
                    Arg::Read(&chain_queries),
                    Arg::Write(&mut prop_tokens),
                    Arg::Write(&mut prop_parents),
                    Arg::from(rows),
                    Arg::from(steps),
                    Arg::from(step_base),
                    Arg::from(batch_count),
                    Arg::from(vocab_cap),
                ],
            )?;
        }
        drop((draft_cols, chain_queries));

        let proposal = Proposal::new(prop_tokens, prop_parents);
        Ok(match distributions {
            Some(distributions) => proposal.drawn_from(distributions),
            None => proposal,
        })
    }
}

#[cfg(all(test, not(target_arch = "wasm32")))]
mod tests {
    use super::*;

    struct NoopDrafter;

    impl MtpStep<Context> for NoopDrafter {
        fn cache<'c>(&self, contexts: &'c mut Context) -> &'c mut Context {
            contexts
        }

        fn step(
            &self,
            _ids: &Tensor,
            _hidden: &Tensor,
            _pass: Pass<'_>,
            _contexts: &mut Context,
        ) -> Result<Tensor> {
            unreachable!("step must not run when requested draft count exceeds capacity")
        }

        fn greedy(&self, _hidden: &Tensor) -> Result<Tensor> {
            unreachable!("greedy must not run when requested draft count exceeds capacity")
        }

        fn logits(&self, _hidden: &Tensor) -> Result<Tensor> {
            unreachable!("logits must not run in noop drafter")
        }

        fn rope(&self, _positions: &Tensor) -> Result<(Tensor, Tensor)> {
            unreachable!("rope must not run when requested draft count exceeds capacity")
        }
    }

    fn test_chain(drafts: usize, rule: Rule, drafting: Drafting) -> MtpChain {
        let drafted = drafting == Drafting::Sampled;
        MtpChain {
            drafts,
            vocab_size: 128,
            rates: Tensor::unbound(),
            rule,
            drafting,
            reads: rule.reads_distributions(drafted),
            keeps: drafted && rule.reads_distributions(true),
        }
    }

    #[test]
    fn propose_steps_rejects_count_exceeding_configured_draft_capacity() {
        let chain = test_chain(3, Rule::Standard, Drafting::Argmax);
        let unbound = Tensor::unbound();
        let step = DraftStep {
            following: &unbound,
            logits: &unbound,
            positions: &unbound,
            entry_rope: (&unbound, &unbound),
            offsets: &unbound,
            hidden: &unbound,
            chosen: &unbound,
            commit: None,
            sampling: &unbound,
            draws: &unbound,
        };
        let mut ctx = draft_cache(Context::append(1, &[("k", DType::Bf16, &[1, 1])]), 3);
        let err = chain
            .propose_steps(&NoopDrafter, &step, &mut ctx, 4)
            .expect_err("steps > self.drafts must be rejected");
        assert!(
            err.to_string().contains("exceeding configured capacity 3"),
            "{err}"
        );
    }

    #[test]
    fn propose_steps_rejects_sampled_drafting_without_draws() {
        let chain = test_chain(3, Rule::Standard, Drafting::Sampled);
        assert!(chain.reads_distributions());
        assert!(chain.keeps_distributions());

        let unbound = Tensor::unbound();
        let step = DraftStep {
            following: &unbound,
            logits: &unbound,
            positions: &unbound,
            entry_rope: (&unbound, &unbound),
            offsets: &unbound,
            hidden: &unbound,
            chosen: &unbound,
            commit: None,
            sampling: &unbound,
            draws: &unbound,
        };
        let mut ctx = draft_cache(Context::append(1, &[("k", DType::Bf16, &[1, 1])]), 3);
        let err = chain
            .propose_steps(&NoopDrafter, &step, &mut ctx, 3)
            .expect_err("sampled drafting without draft draws must fail");
        assert!(
            err.to_string().contains("requires at least 3 draft draws"),
            "{err}"
        );
    }

    #[test]
    fn accept_requires_target_logits_when_rule_reads_distributions() {
        let unbound = Tensor::unbound();
        for (rule, drafting, expect_reads, expect_keeps) in [
            (Rule::Standard, Drafting::Argmax, false, false),
            (Rule::Standard, Drafting::Sampled, true, true),
            (Rule::Block, Drafting::Argmax, true, false),
            (Rule::Block, Drafting::Sampled, true, true),
            (Rule::Synthetic, Drafting::Argmax, false, false),
            (Rule::Synthetic, Drafting::Sampled, false, false),
        ] {
            let chain = test_chain(3, rule, drafting);
            assert_eq!(chain.reads_distributions(), expect_reads);
            assert_eq!(chain.keeps_distributions(), expect_keeps);
            if expect_reads {
                let err = chain
                    .accept(
                        &unbound, None, &unbound, &unbound, &unbound, &unbound, &unbound, &unbound,
                    )
                    .expect_err(
                        "distribution-reading verification without target logits must fail",
                    );
                assert!(err.to_string().contains("without target logits"), "{err}");
            }
        }
    }

    #[test]
    fn mtp_config_defaults_disabled_and_validates_expected_layers() {
        let absent: MtpConfig = serde_json::from_value(serde_json::json!({})).unwrap();
        assert!(!absent.enabled());
        assert!(absent.expect_layers("Qwen3.6", 1).is_err());

        let single: MtpConfig =
            serde_json::from_value(serde_json::json!({"mtp_num_hidden_layers": 1})).unwrap();
        assert!(single.enabled());
        single.expect_layers("Qwen3.6", 1).unwrap();
        assert!(single.expect_layers("Qwen3.6", 2).is_err());
    }
}
