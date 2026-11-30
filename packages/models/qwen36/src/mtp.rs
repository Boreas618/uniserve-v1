//! Multi-token prediction (MTP) drafter embedded directly inside the Qwen3.6 model package.
//!
//! The shared drafting chain (`layers::nn::MtpChain`) runs it inside the same `Model::forward`
//! call (and CUDA graph) as the target backbone; this module supplies what one pass computes:
//! `norm(layer(fc(cat(norm_e(embed(ids)), norm_h(hidden)))))` over the `mtp` KV cache.

use evoserve::compute::{self, Arg, Grid, Source, Value};
use layers::nn::{Linear, MtpChain, MtpStep, Partial, Pass, RmsNorm};
use layers::ops::{Cat, CatArgs};
use layers::prelude::*;

use crate::attention::AttentionCoords;
use crate::config::{Config, LayerType};
use crate::model::{DecoderLayer, Qwen36};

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
    chain: MtpChain,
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
        let chain = MtpChain::open(checkpoint, drafts, text.vocab_size, norm.weight())?;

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
            chain,
        })
    }

    /// The single-layer appended KV context kept for the MTP drafter, as its draft cache
    /// ([`layers::nn::draft_context`]).
    pub fn context(&self) -> Context {
        layers::nn::draft_context(self.kv, self.chain.drafts())
    }

    /// The drafting chain over this drafter.
    pub fn chain(&self) -> &MtpChain {
        &self.chain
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
}

/// The drafter beside the target it shares its embedding and head with: what one pass of the
/// shared chain computes.
pub struct Drafting<'a> {
    pub mtp: &'a Mtp,
    pub target: &'a Qwen36,
}

impl MtpStep<Context> for Drafting<'_> {
    fn cache<'c>(&self, contexts: &'c mut Context) -> &'c mut Context {
        contexts
    }

    fn step(
        &self,
        ids: &Tensor,
        hidden: &Tensor,
        pass: Pass<'_>,
        context: &mut Context,
    ) -> Result<Tensor> {
        self.mtp.step_layer(
            self.target,
            ids,
            hidden,
            pass.rope,
            context,
            AttentionCoords {
                lengths: pass.lengths,
                offsets: pass.offsets,
                queries: pass.queries,
                slots: pass.slots,
                span: pass.span,
            },
        )
    }

    fn greedy(&self, hidden: &Tensor) -> Result<Tensor> {
        self.target.greedy_tokens_rows(hidden)
    }

    fn rope(&self, positions: &Tensor) -> Result<(Tensor, Tensor)> {
        self.target.rope(positions)
    }
}
