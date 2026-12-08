//! Language model head (`Head`) and token sampling helpers (`sample`, `distribution`).

use hlse::Result;
use hlse::checkpoint::Weights;
use hlse::compute::collective;
use hlse::kernel::call;
use hlse::mesh::{Axis, Split};
use hlse::tensor::{DType, Tensor};

use super::linear::Linear;
use crate::ops::{
    AllReduceArgmax, AllReduceArgmaxArgs, Distribution, DistributionArgs, IndexSelect,
    IndexSelectArgs, LmHeadArgmax, LmHeadArgmaxArgs, LocalArgmax, LocalArgmaxArgs, ReduceArgmax,
    ReduceArgmaxArgs, Sample, SampleArgs, VocabUnpad, VocabUnpadArgs,
};
use crate::quantization::Quantization;

/// Language model head projecting `[rows, hidden]` to FP32 `[rows, vocabulary]` logits.
pub struct Head {
    projection: Linear,
    vocabulary: usize,
    rank: usize,
    ranks: usize,
    /// The element type the projection writes before its FP32 logits: the activations' type
    /// unless the model states FP32 ([`Head::fp32`]).
    product: Option<DType>,
}

impl Head {
    /// Whole head of `[vocabulary, hidden]`.
    pub fn new(
        weights: Weights<'_>,
        quantization: &Quantization,
        hidden: usize,
        vocabulary: usize,
    ) -> Result<Self> {
        Self::vocab_parallel(weights, quantization, hidden, vocabulary, Split::WHOLE)
    }

    /// Vocabulary-sharded head of `[vocabulary, hidden]` under `split`.
    pub fn vocab_parallel(
        weights: Weights<'_>,
        quantization: &Quantization,
        hidden: usize,
        vocabulary: usize,
        split: Split,
    ) -> Result<Self> {
        let rows = split.range(vocabulary);
        let ranks = split.parts as usize;
        let rank = split.index as usize;
        if ranks > 1 && rows.len() != vocabulary.div_ceil(ranks) {
            return Err(hlse::Error::new(format!(
                "a head of {vocabulary} rows over {ranks} ranks leaves rank {} a shorter shard",
                split.index
            )));
        }
        let projection = Linear::concat(quantization, hidden, &[(weights, &[rows][..])])?;

        Ok(Self {
            projection,
            vocabulary,
            rank,
            ranks,
            product: None,
        })
    }

    /// This head computing its logits in FP32 from its activations' type: the product
    /// accumulates in FP32 and writes FP32, never rounding a logit to the activations' type (a
    /// model whose reference serves FP32 logits from a BF16 product, as Ergo's).
    #[must_use]
    pub fn fp32(mut self) -> Self {
        self.product = Some(DType::F32);
        self
    }

    /// Pure-greedy distributed argmax over TP-sharded logits for gathered `rows`: each rank
    /// computes `(max_val, min_global_idx)` over its local shard and gathers only 8 bytes/row
    /// instead of `[rows, vocabulary]` logits (eliminating full-vocab `all_gather`, `VocabUnpad`,
    /// and FP32 `Sample`). Bit-exact with full-vocabulary greedy argmax.
    pub fn greedy_argmax(&self, hidden: &Tensor, rows: &Tensor) -> Result<Tensor> {
        let count = rows.len();
        let mut gathered = Tensor::temporary(&[count, hidden.width()], hidden.dtype());
        call::<IndexSelect>(IndexSelectArgs {
            x: hidden,
            indices: rows,
            out: &mut gathered,
        })?;
        self.greedy_argmax_rows(&gathered)
    }

    /// Pure-greedy distributed argmax over every row of `hidden` without a preceding row gather.
    /// Respects [`Head::fp32`] so models that keep logits in FP32 run the local argmax over the
    /// same FP32 product without rounding through the activations' type.
    pub fn greedy_argmax_rows(&self, hidden: &Tensor) -> Result<Tensor> {
        let count = hidden.len();
        let shard_step = self.vocabulary.div_ceil(self.ranks);
        let rank_base = self.rank * shard_step;
        let valid_cols = shard_step.min(self.vocabulary.saturating_sub(rank_base));

        let mut tokens = Tensor::temporary(&[count], DType::U32);
        // Physical gate for fused 256-bit PDL `lm_head` + argmax: bandwidth-bound decode/draft
        // batches (`<= 8` rows) avoid materializing `[rows, shard]` logits in HBM and eliminate
        // the non-PDL cuBLASLt GEMM -> `AllReduceArgmax` drain boundary. The fused kernel rounds
        // each logit to BF16 before comparing, so it serves only a head whose logits are in the
        // activations' type; an FP32-product head ([`Head::fp32`]) compares its FP32 logits below.
        let k = hidden.width();
        if count > 0
            && self.product.is_none()
            && count <= 8
            && hidden.dtype() == DType::Bf16
            && k >= 64
            && k.is_multiple_of(64)
            && valid_cols > 0
            && let Some(weight) = self.projection.dense_weight()
            && weight.dtype() == DType::Bf16
            && weight.width() == k
            && weight.len() >= valid_cols
        {
            call::<LmHeadArgmax>(LmHeadArgmaxArgs {
                axis: Axis::Tensor as usize,
                hidden,
                weight,
                out_tok: &mut tokens,
                valid_cols,
                rank_base,
                ranks: self.ranks,
                vocab: self.vocabulary,
            })?;
            return Ok(tokens);
        }

        let local_logits = match self.product {
            Some(dtype) => self.projection.forward_as(hidden, dtype)?,
            None => self.projection.forward(hidden)?,
        };

        if self.ranks == 1 {
            let mut local_best = Tensor::temporary(&[count, 2], DType::I32);
            call::<LocalArgmax>(LocalArgmaxArgs {
                local_logits: &local_logits,
                out_best: &mut local_best,
                valid_cols,
                rank_base,
            })?;
            drop(local_logits);
            call::<ReduceArgmax>(ReduceArgmaxArgs {
                all_best: &local_best,
                out_tok: &mut tokens,
                ranks: 1,
                vocab: self.vocabulary,
            })?;
        } else {
            call::<AllReduceArgmax>(AllReduceArgmaxArgs {
                axis: Axis::Tensor as usize,
                local_logits: &local_logits,
                out_tok: &mut tokens,
                valid_cols,
                rank_base,
                ranks: self.ranks,
                vocab: self.vocabulary,
            })?;
            drop(local_logits);
        }
        Ok(tokens)
    }

    /// The rows of the vocabulary this rank's logits hold: the first token id of its shard and
    /// the shard's held columns, `(first, columns)`; the whole vocabulary on one rank.
    pub fn shard(&self) -> (usize, usize) {
        let step = self.vocabulary.div_ceil(self.ranks);
        let first = self.rank * step;
        (first, step.min(self.vocabulary.saturating_sub(first)))
    }

    /// The rows of the whole vocabulary.
    pub fn vocabulary(&self) -> usize {
        self.vocabulary
    }

    /// The ranks the vocabulary is split over.
    pub fn ranks(&self) -> usize {
        self.ranks
    }

    /// This rank's logits of every row of `hidden` over its shard of the vocabulary ([`Head::shard`]),
    /// `[rows, shard]` in the head's product type, gathering nothing: what a computation that
    /// reduces over the vocabulary on each rank (a distributed argmax, a drafter's chain) reads.
    pub fn local(&self, hidden: &Tensor) -> Result<Tensor> {
        match self.product {
            None => self.projection.forward(hidden),
            Some(dtype) => self.projection.forward_as(hidden, dtype),
        }
    }

    /// The whole logits of `local` rows, every rank's shard of them ([`Head::local`]) gathered
    /// over the tensor axis, `[rows, vocabulary]` F32.
    pub fn gather(&self, local: &Tensor) -> Result<Tensor> {
        let rows = local.len();
        let gathered;
        let shards = match self.ranks {
            1 => local,
            ranks => {
                let mut shards = Tensor::temporary(&[rows, local.width() * ranks], local.dtype());
                collective::all_gather(Axis::Tensor, local, &mut shards)?;
                gathered = shards;
                &gathered
            }
        };
        let mut logits = Tensor::temporary(&[rows, self.vocabulary], DType::F32);
        call::<VocabUnpad>(VocabUnpadArgs {
            projected: shards,
            vocabulary: self.vocabulary,
            ranks: self.ranks,
            out: &mut logits,
        })?;
        Ok(logits)
    }

    pub fn forward(&self, hidden: &Tensor, rows: &Tensor) -> Result<Tensor> {
        let mut gathered = Tensor::temporary(&[rows.len(), hidden.width()], hidden.dtype());

        call::<IndexSelect>(IndexSelectArgs {
            x: hidden,
            indices: rows,
            out: &mut gathered,
        })?;

        self.project(&gathered)
    }

    pub fn project(&self, hidden: &Tensor) -> Result<Tensor> {
        self.gather(&self.local(hidden)?)
    }
}

/// Chooses each row's token from its logits.
pub fn sample(logits: &Tensor, sampling: &Tensor) -> Result<Tensor> {
    let mut tokens = Tensor::temporary(&[logits.len()], DType::U32);

    call::<Sample>(SampleArgs {
        logits,
        sampling,
        tokens: &mut tokens,
    })?;

    Ok(tokens)
}

/// Overwrites each row of `logits` (contiguous `[rows, vocabulary]` F32) with the distribution
/// [`sample`] draws its token from ([`Distribution`]). Call it after every operator that reads
/// the same logits as logits.
pub fn distribution(logits: &mut Tensor) -> Result<()> {
    call::<Distribution>(DistributionArgs { logits })
}
