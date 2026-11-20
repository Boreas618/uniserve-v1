//! The vocabulary embedding: a masked gather of the vocabulary rows one rank holds.
//!
//! A token outside a rank's shard embeds to zeros on that rank, every rank contributes its own
//! rows, and the sum over the ranks is the token's embedding. The operator is therefore a gather
//! with a mask, and two implementations of it agree bit for bit.

use ops::embedding::{Args, Embedding};
use tensor::{Device, Tensor};

use crate::error::{Error, Result};
use crate::functional::common::{Fused, columns, compute};

/// The embedding rows of `ids` from `weight`, the `[rows, hidden]` shard of a vocabulary table
/// that opens at vocabulary id `first`: `[tokens, hidden]` in the table's element type, with
/// zeros for every token outside `first..first + rows`.
///
/// `ids` is one column of token ids, `U32`.
///
/// # Errors
///
/// When `ids` is not one column or `weight` is not a matrix, or the operator refuses its
/// arguments.
pub fn embedding(ids: &Tensor, weight: &Tensor, first: u32) -> Result<Tensor> {
    const OWNER: &str = EmbeddingCall::OWNER;

    let &[tokens] = ids.dims() else {
        return Err(Error::shape(
            OWNER,
            format!("ids are a column, not {:?}", ids.dims()),
        ));
    };
    let &[rows, _] = weight.dims() else {
        return Err(Error::shape(
            OWNER,
            format!("a table is [rows, hidden], not {:?}", weight.dims()),
        ));
    };
    let hidden = columns(OWNER, weight)?;
    let rows = u32::try_from(rows)
        .map_err(|_| Error::shape(OWNER, "more vocabulary rows than a kernel's key holds"))?;

    compute(EmbeddingCall {
        ids,
        weight,
        first,
        tokens,
        hidden,
        rows,
    })
}

/// A checked call of [`embedding`]: `tokens` ids into a shard of `rows` rows of `hidden`.
struct EmbeddingCall<'t> {
    ids: &'t Tensor,
    weight: &'t Tensor,
    first: u32,
    tokens: usize,
    hidden: u32,
    rows: u32,
}

impl EmbeddingCall<'_> {
    const OWNER: &'static str = "embedding";
}

impl Fused for EmbeddingCall<'_> {
    type Output = Tensor;

    fn device(&self) -> &Device {
        self.ids.device()
    }

    fn cpu(self) -> Result<Tensor> {
        let Self {
            ids,
            weight,
            first,
            tokens,
            hidden,
            rows,
        } = self;

        // A rank past the vocabulary's end holds no row: every token is outside its shard.
        if rows == 0 {
            return Ok(Tensor::zeros(
                (tokens, hidden as usize),
                weight.dtype(),
                ids.device(),
            )?);
        }

        // A token below the shard or past its end has no row here: it reads the nearest row the
        // shard holds, and the mask writes zeros in its place.
        // The scalar operators of the tensor library evaluate in floating point, so the shard's
        // first id is subtracted as a tensor of the ids' own type.
        let opening = Tensor::new(first, ids.device())?.to_dtype(ids.dtype())?;
        let (first, last) = (f64::from(first), f64::from(first) + f64::from(rows) - 1.0);
        let local = ids.maximum(first)?.minimum(last)?.broadcast_sub(&opening)?;
        let gathered = weight.index_select(&local, 0)?;

        let outside = (ids.lt(first)? + ids.gt(last)?)?;
        let mask = outside.unsqueeze(1)?.broadcast_as(gathered.shape())?;
        Ok(mask.where_cond(&gathered.zeros_like()?, &gathered)?)
    }

    fn launch(self) -> Result<Tensor> {
        let Self {
            ids,
            weight,
            first,
            tokens,
            hidden,
            ..
        } = self;

        let out = ops::empty((tokens, hidden as usize), weight.dtype())?;
        ops::call::<Embedding>(Args {
            ids: ops::operand(ids)?,
            weight: ops::operand(weight)?,
            out: ops::operand(&out)?,
            first,
        })?;
        Ok(out)
    }
}
