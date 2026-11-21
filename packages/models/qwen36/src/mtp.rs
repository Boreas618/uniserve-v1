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
use layers::ops::{
    Cat, CatArgs, DEFAULT_SPAN, IndexSelect, IndexSelectArgs, KEYS,
};
use layers::prelude::*;
use uniserve::compute::{self, Arg, Constant, File, Grid, Source, Value};
use uniserve::context;
use uniserve::model::Proposal;

use crate::attention::AttentionCoords;
use crate::config::{Config, LayerType};
use crate::model::{DecoderLayer, Qwen36};

const MTP_STEP_FILES: &[File] = &[uniserve::kernel_file!("mtp_step.py", "mtp_step.py")];

const PREPARE_ENTRIES: Source = Source::Triton {
    files: MTP_STEP_FILES,
    module: "mtp_step",
    kernel: "mtp_prepare_entries",
};

const PREPARE_CHAIN: Source = Source::Triton {
    files: MTP_STEP_FILES,
    module: "mtp_step",
    kernel: "mtp_prepare_chain",
};

const PACK_PROPOSAL: Source = Source::Triton {
    files: MTP_STEP_FILES,
    module: "mtp_step",
    kernel: "mtp_pack_proposal",
};

const U32_PTR: Value = Value::Type {
    name: "*u32",
    aligned: false,
};

const I32_PTR: Value = Value::Type {
    name: "*i32",
    aligned: false,
};

const I64_ARG: Value = Value::Type {
    name: "i64",
    aligned: false,
};

/// The multi-token-prediction drafter of a Qwen3.6 checkpoint (`mtp.*`).
pub struct Mtp {
    pre_fc_norm_embedding: RmsNorm,
    pre_fc_norm_hidden: RmsNorm,
    fc: Linear,
    layer: DecoderLayer,
    norm: RmsNorm,
    kv: (usize, usize, DType),
    vocab_size: usize,
    drafts: usize,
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
            norm: RmsNorm::centred(mtp.at("norm"), text.hidden_size, eps)?,
            kv: (kv_heads, text.head_dim, dtype),
            vocab_size: text.vocab_size,
            drafts,
        })
    }

    /// The single-layer appended KV context kept for the MTP drafter.
    pub fn context(&self) -> Context {
        let (kv_heads, head_dim, dtype) = self.kv;
        attention_context(1, kv_heads, head_dim, dtype)
    }

    /// Number of speculative draft tokens proposed per step.
    pub fn drafts(&self) -> usize {
        self.drafts
    }

    /// One MTP layer pass: `norm(layer(fc(cat(norm_e(embed(ids)), norm_h(hidden)))))`.
    fn step_layer(
        &self,
        target: &Qwen36,
        ids: &Tensor,
        hidden: &Tensor,
        positions: &Tensor,
        context: &mut Context,
        coords: AttentionCoords<'_>,
    ) -> Result<Tensor> {
        let embedded = target.embed_input_ids(ids)?;
        let embedded = self.pre_fc_norm_embedding.forward(&embedded)?;
        let hidden = self.pre_fc_norm_hidden.forward(hidden)?;
        let mut joined = Tensor::temporary(
            &[embedded.len(), embedded.width() + hidden.width()],
            embedded.dtype(),
        );
        call::<Cat>(CatArgs {
            left: &embedded,
            right: &hidden,
            out: &mut joined,
        })?;
        drop((embedded, hidden));
        let stream = self.fc.forward(&joined)?;
        drop(joined);

        let (cos, sin) = target.rope(positions)?;
        let mut residual = None;
        let output = self.layer.forward_over(
            Partial::from(stream),
            &mut residual,
            (&cos, &sin),
            context,
            coords,
        )?;
        drop((cos, sin));
        let mut residual =
            residual.ok_or_else(|| Error::new("the drafter's layer opens its residual stream"))?;
        self.norm.add(output, &mut residual)
    }

    /// Runs the MTP entry pass over the step's hidden states followed by `self.drafts - 1`
    /// chained draft steps, returning the `[rows, drafts]` [`Proposal`].
    #[allow(clippy::too_many_arguments)]
    pub fn propose(
        &self,
        target: &Qwen36,
        ids: &Tensor,
        positions: &Tensor,
        offsets: &Tensor,
        hidden: &Tensor,
        chosen_or_committed: &Tensor,
        commit: Option<&Tensor>,
        context: &mut Context,
    ) -> Result<Proposal> {
        let tokens = ids.len();
        let rows = offsets.len().saturating_sub(1);
        let pos_shape = positions.shape();
        let pos_axes = if pos_shape.len() == 2 { pos_shape[0] } else { 1 };

        // Read the lent MTP page metadata (`tables`, `lengths`, `queries`, `page`).
        let (tables, lengths, queries, page) = {
            let (_, present) = context.split();
            let pages = context::pages(present, 0, KEYS)?;
            (pages.tables, pages.lengths, pages.queries, pages.page)
        };
        let max_pages = tables.shape().get(1).copied().unwrap_or(1);
        let vocab_cap = self.vocab_size.saturating_sub(1);

        // 1. Compute entry-pass next_ids, MTP KV write slots, and per-row last-standing coordinates.
        let mut next_ids = Tensor::temporary(&[tokens], DType::U32);
        let mut entry_slots = Tensor::temporary(&[tokens], DType::U32);
        let mut last_idx = Tensor::temporary(&[rows], DType::U32);
        let mut last_kv_pos = Tensor::temporary(&[rows], DType::U32);
        let last_rope_shape: Vec<usize> = if pos_axes == 1 {
            vec![rows]
        } else {
            vec![pos_axes, rows]
        };
        let mut last_rope_pos = Tensor::temporary(&last_rope_shape, DType::I32);
        let mut chain_offsets = Tensor::temporary(&[rows + 1], DType::U32);
        let mut chain_queries = Tensor::temporary(&[rows], DType::U32);

        let is_verify = commit.is_some();
        let entry_block = if is_verify {
            (tokens / rows.max(1))
                .max(self.drafts + 1)
                .next_power_of_two()
                .max(4)
        } else {
            128
        };
        let prep_constants: [Constant; 23] = [
            ("ids_ptr", U32_PTR),
            ("positions_ptr", I32_PTR),
            ("offsets_ptr", U32_PTR),
            ("lengths_ptr", U32_PTR),
            ("queries_ptr", U32_PTR),
            ("tables_ptr", U32_PTR),
            ("chosen_ptr", U32_PTR),
            ("commit_ptr", U32_PTR),
            ("next_ids_ptr", U32_PTR),
            ("entry_slots_ptr", U32_PTR),
            ("last_idx_ptr", U32_PTR),
            ("last_kv_pos_ptr", U32_PTR),
            ("last_rope_pos_ptr", I32_PTR),
            ("chain_offsets_ptr", U32_PTR),
            ("chain_queries_ptr", U32_PTR),
            ("rows", I64_ARG),
            ("tokens", I64_ARG),
            ("max_pages", I64_ARG),
            ("vocab_cap", I64_ARG),
            ("PAGE", Value::from(page)),
            ("POS_AXES", Value::from(pos_axes)),
            ("IS_VERIFY", Value::Bool(is_verify)),
            ("BLOCK", Value::from(entry_block)),
        ];
        let prep_module = compute::module(PREPARE_ENTRIES, &prep_constants)?;
        let commit_arg = commit.unwrap_or(ids);
        compute::launch(
            &prep_module,
            Grid::linear(rows.max(1)),
            &mut [
                Arg::Read(ids),
                Arg::Read(positions),
                Arg::Read(offsets),
                Arg::Read(&lengths),
                Arg::Read(&queries),
                Arg::Read(&tables),
                Arg::Read(chosen_or_committed),
                Arg::Read(commit_arg),
                Arg::Write(&mut next_ids),
                Arg::Write(&mut entry_slots),
                Arg::Write(&mut last_idx),
                Arg::Write(&mut last_kv_pos),
                Arg::Write(&mut last_rope_pos),
                Arg::Write(&mut chain_offsets),
                Arg::Write(&mut chain_queries),
                Arg::from(rows),
                Arg::from(tokens),
                Arg::from(max_pages),
                Arg::from(vocab_cap),
            ],
        )?;
        drop((lengths, queries));

        // 2. Entry pass over all tokens of the step, overriding only the MTP KV write slots.
        let unbound = Tensor::unbound();
        let entry_hidden = self.step_layer(
            target,
            &next_ids,
            hidden,
            positions,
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

        let d0 = target.greedy_tokens(&entry_hidden, &last_idx)?;
        let mut current_hidden =
            Tensor::temporary(&[rows, entry_hidden.width()], entry_hidden.dtype());
        call::<IndexSelect>(IndexSelectArgs {
            x: &entry_hidden,
            indices: &last_idx,
            out: &mut current_hidden,
        })?;
        drop((entry_hidden, last_idx));

        // 3. Allocate `Proposal { tokens: [R, D] U32, parents: [R, D] I32 }` and pack d_0.
        let mut prop_tokens = Tensor::temporary(&[rows, self.drafts], DType::U32);
        let mut prop_parents = Tensor::temporary(&[rows, self.drafts], DType::I32);
        let pack_block = 64usize;
        let pack_constants: [Constant; 10] = [
            ("draft_ptr", U32_PTR),
            ("chain_queries_ptr", U32_PTR),
            ("tokens_out_ptr", U32_PTR),
            ("parents_out_ptr", I32_PTR),
            ("rows", I64_ARG),
            ("step", I64_ARG),
            ("vocab_cap", I64_ARG),
            ("DRAFTS", Value::from(self.drafts)),
            ("BLOCK", Value::from(pack_block)),
            ("num_warps", Value::Integer(1)),
        ];
        let pack_module = compute::module(PACK_PROPOSAL, &pack_constants)?;
        let pack_step = |draft: &Tensor,
                         step: usize,
                         tokens_out: &mut Tensor,
                         parents_out: &mut Tensor|
         -> Result<()> {
            compute::launch(
                &pack_module,
                Grid::linear(rows.div_ceil(pack_block).max(1)),
                &mut [
                    Arg::Read(draft),
                    Arg::Read(&chain_queries),
                    Arg::Write(tokens_out),
                    Arg::Write(parents_out),
                    Arg::from(rows),
                    Arg::from(step),
                    Arg::from(vocab_cap),
                ],
            )
        };
        pack_step(&d0, 0, &mut prop_tokens, &mut prop_parents)?;

        // 4. Chained draft steps `1..self.drafts`, one token per row (`span = 1`).
        if self.drafts > 1 {
            let chain_block = 64usize;
            let chain_constants: [Constant; 14] = [
                ("last_kv_pos_ptr", U32_PTR),
                ("last_rope_pos_ptr", I32_PTR),
                ("chain_queries_ptr", U32_PTR),
                ("tables_ptr", U32_PTR),
                ("chain_pos_ptr", I32_PTR),
                ("chain_lens_ptr", U32_PTR),
                ("chain_slots_ptr", U32_PTR),
                ("rows", I64_ARG),
                ("max_pages", I64_ARG),
                ("step", I64_ARG),
                ("PAGE", Value::from(page)),
                ("POS_AXES", Value::from(pos_axes)),
                ("BLOCK", Value::from(chain_block)),
                ("num_warps", Value::Integer(1)),
            ];
            let chain_module = compute::module(PREPARE_CHAIN, &chain_constants)?;
            let row_indices = chain_offsets.narrow(0, 0, rows)?;
            let mut prev_draft = d0;

            for step in 1..self.drafts {
                let mut chain_pos = Tensor::temporary(&last_rope_shape, DType::I32);
                let mut chain_lens = Tensor::temporary(&[rows], DType::U32);
                let mut chain_slots = Tensor::temporary(&[rows], DType::U32);

                compute::launch(
                    &chain_module,
                    Grid::linear(rows.div_ceil(chain_block).max(1)),
                    &mut [
                        Arg::Read(&last_kv_pos),
                        Arg::Read(&last_rope_pos),
                        Arg::Read(&chain_queries),
                        Arg::Read(&tables),
                        Arg::Write(&mut chain_pos),
                        Arg::Write(&mut chain_lens),
                        Arg::Write(&mut chain_slots),
                        Arg::from(rows),
                        Arg::from(max_pages),
                        Arg::from(step),
                    ],
                )?;

                let next_hidden = self.step_layer(
                    target,
                    &prev_draft,
                    &current_hidden,
                    &chain_pos,
                    context,
                    AttentionCoords {
                        lengths: &chain_lens,
                        offsets: &chain_offsets,
                        queries: &chain_queries,
                        slots: &chain_slots,
                        span: 1,
                    },
                )?;
                drop((chain_pos, chain_lens, chain_slots, prev_draft, current_hidden));

                let next_draft = target.greedy_tokens(&next_hidden, &row_indices)?;
                pack_step(&next_draft, step, &mut prop_tokens, &mut prop_parents)?;
                prev_draft = next_draft;
                current_hidden = next_hidden;
            }
            drop((prev_draft, current_hidden, row_indices));
        } else {
            drop((d0, current_hidden));
        }

        drop((last_kv_pos, last_rope_pos, chain_offsets, chain_queries, tables));
        Ok(Proposal {
            tokens: prop_tokens,
            parents: prop_parents,
        })
    }
}
