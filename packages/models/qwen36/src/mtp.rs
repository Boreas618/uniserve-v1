//! Multi-token prediction (MTP) drafter embedded directly inside the Qwen3.6 model package.
//!
//! Runs inside the same `Model::forward` call (and CUDA graph) as the target backbone:
//! 1. Entry pass over all tokens of the step, writing committed (or prefill) entries into the
//!    spanned `mtp` KV cache and projecting the first draft token `d_0` from each row's last
//!    standing hidden state.
//! 2. `drafts - 1` chained single-token-per-row passes over `mtp`, each embedding the previous
//!    draft token and writing its KV at `last_kv_pos + s`, emitting a [`Proposal`] of shape
//!    `[rows, drafts]` with chain parent indices `[-1, 0, 1, ...]`.

use layers::nn::{Linear, Partial, RmsNorm, attention_context};
use layers::ops::{Cat, CatArgs, DEFAULT_SPAN, IndexSelect, IndexSelectArgs, KEYS};
use layers::prelude::*;
use evoserve::compute::{self, Arg, Grid, Source, Value};
use evoserve::context;
use evoserve::model::Proposal;
use evoserve::progress::Rule;

use crate::attention::AttentionCoords;
use crate::config::{Config, LayerType};
use crate::model::{DecoderLayer, Qwen36};

const MTP_STEP_CUDA: Source = Source::Cuda {
    files: &[
        evoserve::kernel_file!("build.py", "mtp_step_build.py"),
        evoserve::kernel_file!("mtp_step.cu", "mtp_step.cu"),
    ],
    module: "build",
};

const DUAL_NORM_CAT: Source = Source::Cuda {
    files: &[
        evoserve::kernel_file!("build.py", "dual_norm_cat_build.py"),
        evoserve::kernel_file!("dual_norm_cat.cu", "dual_norm_cat.cu"),
    ],
    module: "build",
};

/// The multi-token-prediction drafter of a Qwen3.6 checkpoint (`mtp.*`).
pub struct Mtp {
    pre_fc_norm_embedding: RmsNorm,
    pre_fc_norm_hidden: RmsNorm,
    fc: Linear,
    layer: DecoderLayer,
    norm: RmsNorm,
    kv: (Slice, usize, DType),
    vocab_size: usize,
    drafts: usize,
    /// `[depths]` F32 on the device: the rates a verification accepts the drafts by
    /// (`Checkpoint::acceptance`), read when the drafter opens.
    rates: Tensor,
    /// The rule a verification judges the drafts by: the target's choices, or the synthetic
    /// rates.
    rule: Rule,
}

/// The draft cache of a 1-layer MTP drafter whose attention keeps `kv` (the rank's slice of the
/// key/value heads, their width and element type), chaining `drafts` proposals a step
/// ([`Mtp::context`]). A model whose checkpoint carries the drafter declares it whatever the
/// drafts, zero among them, as the draft cache (`Context::draft`), so the cache's layout is the
/// same for every count and a kernel generation that starts speculating verifies over it; only
/// the chain's reach past a step (`ahead`) follows the drafts.
pub fn draft_context((kv_heads, head_dim, dtype): (Slice, usize, DType), drafts: usize) -> Context {
    attention_context(1, kv_heads, head_dim, dtype)
        .ahead(drafts.saturating_sub(1))
        .after(1)
        .draft()
}

impl Mtp {
    /// Opens the 1-layer MTP drafter at `mtp` of `checkpoint` for `drafts` chained proposals.
    pub fn open(
        config: &Config,
        checkpoint: &Checkpoint,
        mesh: &DeviceMesh,
        drafts: usize,
    ) -> Result<Self> {
        let text = &config.text_config;
        if text.mtp_num_hidden_layers != 1 {
            return Err(Error::new(format!(
                "Qwen3.6 MTP expects 1 multi-token-prediction layer, checkpoint declares {}",
                text.mtp_num_hidden_layers
            )));
        }
        let dtype = text.dtype();
        let mtp = checkpoint.weights(dtype).at("mtp");
        let eps = text.rms_norm_eps;
        let kv_heads = text.kv_heads(mesh);

        let norm = RmsNorm::centred(mtp.at("norm"), text.hidden_size, eps)?;
        let acceptance = checkpoint.acceptance();
        let rule = acceptance.by_choices()?;
        let rates = &acceptance.rates;
        let rates = Tensor::host(rates, &[rates.len()])?.to_device(norm.weight())?;

        Ok(Self {
            pre_fc_norm_embedding: RmsNorm::centred(
                mtp.at("pre_fc_norm_embedding"),
                text.hidden_size,
                eps,
            )?,
            pre_fc_norm_hidden: RmsNorm::centred(
                mtp.at("pre_fc_norm_hidden"),
                text.hidden_size,
                eps,
            )?,
            fc: Linear::new(
                mtp.at("fc"),
                &config.quantization,
                2 * text.hidden_size,
                text.hidden_size,
                Parallel::None,
            )?,
            layer: DecoderLayer::new(
                text,
                mtp.at("layers").at(0),
                &config.quantization,
                mesh,
                LayerType::FullAttention,
                0,
                String::new(),
            )?,
            norm,
            kv: (kv_heads, text.head_dim, dtype),
            vocab_size: text.vocab_size,
            drafts,
            rates,
            rule,
        })
    }

    /// The single-layer appended KV context kept for the MTP drafter.
    ///
    /// Its entry at a position embeds the token after it, so position `p` depends on the input
    /// through `p + 1` (`after(1)`: its blocks are keyed over one more token and published once
    /// the record holds it). A step's chain writes the entries of its `drafts - 1` chained drafts
    /// at the positions after the row's last standing one, past what the step commits
    /// (`ahead(drafts - 1)`: the base reserves them with the step and publishes none of them).
    pub fn context(&self) -> Context {
        draft_context(self.kv, self.drafts)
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

    /// The rule a verification judges this drafter's proposals by (`AcceptArgs::rule`).
    pub fn rule(&self) -> Rule {
        self.rule
    }

    /// One MTP layer pass: `norm(layer(fc(cat(norm_e(embed(ids)), norm_h(hidden)))))`.
    fn step_layer(
        &self,
        target: &Qwen36,
        ids: &Tensor,
        hidden: &Tensor,
        rope: (&Tensor, &Tensor),
        context: &mut Context,
        coords: AttentionCoords<'_>,
    ) -> Result<Tensor> {
        let tokens = ids.len();
        let norm_matches = self.pre_fc_norm_embedding.eps() == self.pre_fc_norm_hidden.eps()
            && self.pre_fc_norm_embedding.is_centred() == self.pre_fc_norm_hidden.is_centred();

        let joined = if let Some(table) = target.embed_table()
            && table.dtype() == DType::Bf16
            && hidden.dtype() == DType::Bf16
            && table.width() == hidden.width()
            && ids.dtype() == DType::U32
            && norm_matches
        {
            let width = table.width();
            let mut joined = Tensor::temporary(&[tokens, 2 * width], DType::Bf16);
            if tokens > 0 {
                let program = compute::module(
                    DUAL_NORM_CAT,
                    &[("KERNEL", Value::Text("evoserve_embed_dual_rms_norm_cat_bf16"))],
                )?;
                compute::launch(
                    &program,
                    Grid::new([tokens, 2, 1]),
                    &mut [
                        Arg::Read(ids),
                        Arg::Read(table),
                        Arg::Read(self.pre_fc_norm_embedding.weight()),
                        Arg::Read(hidden),
                        Arg::Read(self.pre_fc_norm_hidden.weight()),
                        Arg::Write(&mut joined),
                        Arg::from(table.len()),
                        Arg::from(width),
                        Arg::from(self.pre_fc_norm_embedding.eps()),
                        Arg::from(usize::from(self.pre_fc_norm_embedding.is_centred())),
                    ],
                )?;
            }
            joined
        } else {
            let embedded = target.embed_input_ids(ids)?;
            let width = embedded.width();
            let mut joined = Tensor::temporary(&[tokens, width + hidden.width()], embedded.dtype());
            if embedded.dtype() == DType::Bf16
                && hidden.dtype() == DType::Bf16
                && width == hidden.width()
                && norm_matches
            {
                if tokens > 0 {
                    let program = compute::module(
                        DUAL_NORM_CAT,
                        &[("KERNEL", Value::Text("evoserve_dual_rms_norm_cat_bf16"))],
                    )?;
                    compute::launch(
                        &program,
                        Grid::new([tokens, 2, 1]),
                        &mut [
                            Arg::Read(&embedded),
                            Arg::Read(self.pre_fc_norm_embedding.weight()),
                            Arg::Read(hidden),
                            Arg::Read(self.pre_fc_norm_hidden.weight()),
                            Arg::Write(&mut joined),
                            Arg::from(width),
                            Arg::from(self.pre_fc_norm_embedding.eps()),
                            Arg::from(usize::from(self.pre_fc_norm_embedding.is_centred())),
                        ],
                    )?;
                }
                drop(embedded);
            } else {
                let embedded = self.pre_fc_norm_embedding.forward(&embedded)?;
                let hidden = self.pre_fc_norm_hidden.forward(hidden)?;
                call::<Cat>(CatArgs {
                    left: &embedded,
                    right: &hidden,
                    out: &mut joined,
                })?;
                drop((embedded, hidden));
            }
            joined
        };

        let stream = self.fc.forward(&joined)?;
        drop(joined);

        let mut residual = None;
        let output = self.layer.forward_over(
            Partial::from(stream),
            &mut residual,
            rope,
            context,
            coords,
        )?;
        let mut residual =
            residual.ok_or_else(|| Error::new("the drafter's layer opens its residual stream"))?;
        self.norm.add(output, &mut residual)
    }

    /// Runs the MTP entry pass over the step's hidden states followed by `self.drafts - 1`
    /// chained draft steps, returning the `[rows, drafts]` [`Proposal`].
    ///
    /// The entry at a position embeds the token after it: `following[t]` where the step states
    /// it (`Batch::following`: the next staged token of a prompt chunk, or the prompt token after
    /// a chunk that does not end the prompt), else the step's own choice after token `t`. That is
    /// `chosen_or_committed[t]` in a verification (`commit` bound: the committed token after each
    /// position, `[tokens]`), and otherwise `chosen_or_committed[l]` for the logits row `l` of
    /// token `t` (`logits`, `Batch::logits`: the sampling tokens in increasing order, then the
    /// shape's padding rows).
    #[allow(clippy::too_many_arguments)]
    pub fn propose(
        &self,
        target: &Qwen36,
        (following, logits): (&Tensor, &Tensor),
        positions: &Tensor,
        entry_rope: (&Tensor, &Tensor),
        offsets: &Tensor,
        hidden: &Tensor,
        chosen_or_committed: &Tensor,
        commit: Option<&Tensor>,
        context: &mut Context,
    ) -> Result<Proposal> {
        let tokens = following.len();
        let rows = offsets.len().saturating_sub(1);
        let pos_shape = positions.shape();
        let pos_axes = if pos_shape.len() == 2 { pos_shape[0] } else { 1 };

        // Read the lent MTP page metadata (`tables` and their `writable` bits, `lengths`,
        // `queries`, `page`): a draft writes only the blocks the step may write.
        let (tables, writable, lengths, queries, page) = {
            let (_, present) = context.split();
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
        let chain_steps = self.drafts.saturating_sub(1);

        // 1. Prepare entry-pass inputs, standing indices, and all chained-step coordinates in one
        //    PDL CUDA launch (eliminating per-step `mtp_prepare_chain` Triton launches).
        let mut next_ids = Tensor::temporary(&[tokens], DType::U32);
        let mut entry_slots = Tensor::temporary(&[tokens], DType::U32);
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
        let mut chain_slots = Tensor::temporary(&[chain_steps.max(1), rows], DType::U32);

        // A forward reads no commit flags: the kernel reads the operand only in a verification.
        let is_verify = commit.is_some();
        let commit_arg = commit.unwrap_or(following);
        let prep_module = compute::module(
            MTP_STEP_CUDA,
            &[("KERNEL", Value::Text("evoserve_mtp_prepare"))],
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
                Arg::Write(&mut next_ids),
                Arg::Write(&mut entry_slots),
                Arg::Write(&mut last_idx),
                Arg::Write(&mut chain_offsets),
                Arg::Write(&mut chain_queries),
                Arg::Write(&mut chain_pos),
                Arg::Write(&mut chain_lens),
                Arg::Write(&mut chain_slots),
                Arg::from(rows),
                Arg::from(tokens),
                Arg::from(max_pages),
                Arg::from(vocab_cap),
                Arg::from(page),
                Arg::from(pos_axes),
                Arg::from(self.drafts),
                Arg::from(usize::from(is_verify)),
                Arg::from(logits.len()),
            ],
        )?;
        drop((lengths, queries, tables, writable));

        // 2. Entry pass over all tokens of the step, reusing the target model's RoPE factors.
        let unbound = Tensor::unbound();
        let entry_hidden = self.step_layer(
            target,
            &next_ids,
            hidden,
            entry_rope,
            context,
            AttentionCoords {
                lengths: &unbound,
                offsets: &unbound,
                queries: &unbound,
                slots: &entry_slots,
                span: DEFAULT_SPAN,
            },
        )?;
        drop((next_ids, entry_slots));

        let mut current_hidden =
            Tensor::temporary(&[rows, entry_hidden.width()], entry_hidden.dtype());
        call::<IndexSelect>(IndexSelectArgs {
            x: &entry_hidden,
            indices: &last_idx,
            out: &mut current_hidden,
        })?;
        drop((entry_hidden, last_idx));

        let mut draft_cols: Vec<Tensor> = Vec::with_capacity(self.drafts);
        draft_cols.push(target.greedy_tokens_rows(&current_hidden)?);

        // 3. Chained draft steps `1..self.drafts`, one token per row (`span = 1`).
        //    Evaluate RoPE (both 1D and 3D M-RoPE) once across all chained steps in a single
        //    `rotary` launch.
        if chain_steps > 0 {
            let (all_cos, all_sin) = target.rope(&chain_pos)?;

            for s in 0..chain_steps {
                let step_lens = chain_lens.narrow(0, s, 1)?.reshape(&[rows])?;
                let step_slots = chain_slots.narrow(0, s, 1)?.reshape(&[rows])?;
                let step_cos = all_cos.narrow(0, s * rows, rows)?;
                let step_sin = all_sin.narrow(0, s * rows, rows)?;

                let next_hidden = self.step_layer(
                    target,
                    &draft_cols[s],
                    &current_hidden,
                    (&step_cos, &step_sin),
                    context,
                    AttentionCoords {
                        lengths: &step_lens,
                        offsets: &chain_offsets,
                        queries: &chain_queries,
                        slots: &step_slots,
                        span: 1,
                    },
                )?;
                drop((step_cos, step_sin, step_lens, step_slots, current_hidden));

                draft_cols.push(target.greedy_tokens_rows(&next_hidden)?);
                current_hidden = next_hidden;
            }
            drop((all_cos, all_sin));
        }
        drop((current_hidden, chain_pos, chain_lens, chain_slots, chain_offsets));

        // 4. Pack all proposed draft columns into `Proposal { tokens: [R, D] U32, parents: [R, D] I32 }`
        //    in batches of up to 4 per PDL CUDA launch (1 launch for `drafts <= 4`).
        let mut prop_tokens = Tensor::temporary(&[rows, self.drafts], DType::U32);
        let mut prop_parents = Tensor::temporary(&[rows, self.drafts], DType::I32);
        let pack_module = compute::module(
            MTP_STEP_CUDA,
            &[("KERNEL", Value::Text("evoserve_mtp_pack_proposal"))],
        )?;
        let pack_grid = Grid::linear(rows.div_ceil(64).max(1));
        for step_base in (0..self.drafts).step_by(4) {
            let batch_count = (self.drafts - step_base).min(4);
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
                    Arg::from(self.drafts),
                    Arg::from(step_base),
                    Arg::from(batch_count),
                    Arg::from(vocab_cap),
                ],
            )?;
        }
        drop((draft_cols, chain_queries));

        Ok(Proposal {
            tokens: prop_tokens,
            parents: prop_parents,
        })
    }
}
