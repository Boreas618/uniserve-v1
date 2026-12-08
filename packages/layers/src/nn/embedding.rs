//! Token embedding table, replicated or vocabulary-parallel across tensor ranks.

use hlse::Result;
use hlse::checkpoint::Weights;
use hlse::kernel::call;
use hlse::mesh::{Axis, Parallel, Split};
use hlse::tensor::{DType, Tensor};

use crate::ops::{
    Embedding as EmbeddingOp, EmbeddingArgs, TensorExt, VocabEmbedding, VocabEmbeddingArgs,
};

/// A token embedding table, whole or split by vocabulary rows over the tensor axis.
pub struct Embedding {
    table: Tensor,
    first: usize,
    vocab: usize,
    split: bool,
}

impl Embedding {
    /// The whole table of `vocabulary` rows and `width` features at `weights`.
    pub fn new(weights: Weights<'_>, vocabulary: usize, width: usize) -> Result<Self> {
        Ok(Self {
            table: weights
                .at("weight")
                .tensor(&[vocabulary, width], Parallel::None)?,
            first: 0,
            vocab: vocabulary,
            split: false,
        })
    }

    /// The table at `weights` of `vocabulary` rows and `width` features, sharded by `split`.
    pub fn vocab_parallel(
        weights: Weights<'_>,
        vocabulary: usize,
        width: usize,
        split: Split,
    ) -> Result<Self> {
        let rows = split.range(vocabulary);
        let table = match split.parts {
            1 => weights
                .at("weight")
                .tensor(&[vocabulary, width], Parallel::None)?,
            _ => weights
                .at("weight")
                .select(&[rows.len(), width], &[(0, std::slice::from_ref(&rows))])?,
        };

        Ok(Self {
            table,
            first: rows.start,
            vocab: vocabulary,
            split: split.parts > 1,
        })
    }

    /// The element type of the table.
    pub fn dtype(&self) -> DType {
        self.table.dtype()
    }

    /// The whole `[vocabulary, width]` table when replicated on every rank (`None` when
    /// vocabulary-sharded across tensor ranks).
    pub fn table(&self) -> Option<&Tensor> {
        (!self.split && self.first == 0).then_some(&self.table)
    }

    /// The rows of `ids`, `[tokens, width]`, all-reduced when split.
    pub fn forward(&self, ids: &Tensor) -> Result<Tensor> {
        self.forward_as(ids, self.table.dtype())
    }

    /// The rows of `ids`, `[tokens, width]` in `dtype`, broadcasting each token's row directly
    /// from its single owning vocabulary shard when split (bit-exact with local lookup + optional
    /// cast + all-reduce).
    pub fn forward_as(&self, ids: &Tensor, dtype: DType) -> Result<Tensor> {
        if self.split {
            let mut out = Tensor::temporary(&[ids.len(), self.table.width()], dtype);
            call::<VocabEmbedding>(VocabEmbeddingArgs {
                axis: Axis::Tensor.code() as usize,
                ids,
                table: &self.table,
                first: self.first,
                vocab: self.vocab,
                out: &mut out,
            })?;
            return Ok(out);
        }

        let mut out = Tensor::temporary(&[ids.len(), self.table.width()], self.table.dtype());

        call::<EmbeddingOp>(EmbeddingArgs {
            ids,
            table: &self.table,
            first: self.first,
            out: &mut out,
        })?;

        if dtype != self.table.dtype() {
            out = out.to_dtype(dtype)?;
        }
        Ok(out)
    }
}
