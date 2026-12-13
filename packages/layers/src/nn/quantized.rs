//! A projection's weight in the representation its checkpoint stores it in ([`Weight`]), the
//! entries of it one rank reads ([`ProjectionShard`]), and the product each representation computes.
//!
//! The representation is decided once, at load, from the module's [`Scheme`]
//! ([`Quantization::scheme`]): a dense matrix, or an encoded one whose fields are read as plain
//! tensors in the layouts their products declare. Every encoded field is a typed tensor of the
//! weight; nothing about a projection's representation is decided in a forward.

use std::ops::Range;

use hlse::checkpoint::{Layout, Selection, Weights};
use hlse::kernel::call;
use hlse::mesh::Parallel;
use hlse::tensor::{DType, Tensor};
use hlse::{Error, Result};

use crate::ops::{
    DequantGemm, DequantGemmArgs, Fp8Gemm, Fp8GemmArgs, Gemm, GemmArgs, Linear as LinearOp,
    LinearArgs, NVFP4_BLOCK, Nvfp4Gemm, Nvfp4GemmArgs, TensorExt, WeightOrder,
};
use crate::quantization::{Quantization, Scheme};

/// The entries of a projection's `[output, input]` matrix one rank reads: runs of its rows (the
/// output features), in order, and one run of its columns (the contraction).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ProjectionShard {
    pub rows: Vec<Range<usize>>,
    pub columns: Range<usize>,
}

impl ProjectionShard {
    /// The share `parallel` gives one rank of a matrix of `output` rows and `input` columns: a
    /// block of its rows (`Column`), a block of its columns (`Row`), or the whole matrix.
    pub fn of(parallel: Parallel, (output, input): (usize, usize)) -> Self {
        match parallel {
            // Each share is one run of rows: `rows` lists runs so that a fused projection's share
            // can hold one run per part.
            Parallel::None => Self::rows(std::iter::once(0..output).collect(), input),
            Parallel::Column(split) => Self::rows(vec![split.range(output)], input),
            Parallel::Row(split) => Self {
                rows: std::iter::once(0..output).collect(),
                columns: split.range(input),
            },
        }
    }

    /// The runs `rows` of a matrix of `input` columns, every column.
    pub fn rows(rows: Vec<Range<usize>>, input: usize) -> Self {
        Self {
            rows,
            columns: 0..input,
        }
    }

    /// The rows the share holds.
    pub fn row_count(&self) -> usize {
        self.rows.iter().map(ExactSizeIterator::len).sum()
    }

    /// The share of a table that holds one entry per `rows × columns` block of the matrix: the
    /// entries of the blocks the share's entries lie in. A product finds an entry's scale at its
    /// local index over the block, so every run begins on a block and every run but the last
    /// holds whole blocks; the last may end inside one, where the matrix ends.
    ///
    /// # Errors
    ///
    /// A run that begins inside a block, or one before the last that ends inside one.
    fn blocks(&self, (rows, columns): (usize, usize)) -> Result<Self> {
        let scaled = |run: &Range<usize>, block: usize, last: bool| -> Result<Range<usize>> {
            if !run.start.is_multiple_of(block) || (!last && !run.len().is_multiple_of(block)) {
                return Err(Error::new(format!(
                    "the entries {run:?} of a matrix scaled in blocks of {block} are no whole \
                     blocks"
                )));
            }
            Ok(run.start / block..run.end.div_ceil(block))
        };
        let count = self.rows.len();
        Ok(Self {
            rows: self
                .rows
                .iter()
                .enumerate()
                .map(|(index, run)| scaled(run, rows, index + 1 == count))
                .collect::<Result<_>>()?,
            columns: scaled(&self.columns, columns, true)?,
        })
    }

    /// The selection of the share's entries.
    fn selection(&self) -> [(usize, &[Range<usize>]); 2] {
        [
            (0, self.rows.as_slice()),
            (1, std::slice::from_ref(&self.columns)),
        ]
    }

    /// The share's entries of the tensor at `position`, of `columns` columns a row in this
    /// share's units, in `layout`.
    fn read(&self, position: Weights<'_>, layout: Layout) -> Result<Tensor> {
        let selection: Selection<'_> = &self.selection();
        position
            .layout(layout)
            .select(&[self.row_count(), self.columns.len()], selection)
    }
}

/// A projection's weight `[output, input]` (this rank's share of it), in the representation it
/// is stored in, and every field its product reads (`crate::ops::quantized`).
pub enum Weight {
    /// A floating-point matrix, the activations' element type.
    Dense(Tensor),
    /// NVFP4 with encoded activations: packed values `[output, input / 2]` U8, block scales in
    /// [`Nvfp4Gemm::SCALES`], the weight's tensor scale `[1]` F32 and the calibration's
    /// activation tensor scale `[1]` F32.
    Nvfp4 {
        values: Tensor,
        scales: Tensor,
        scale: Tensor,
        input: Tensor,
    },
    /// Per-tensor FP8 with encoded activations: the E4M3 matrix, its tensor scale `[1]` F32 and
    /// the calibration's activation tensor scale `[1]` F32.
    Fp8 {
        weight: Tensor,
        scale: Tensor,
        input: Tensor,
    },
    /// A weight-only encoding decoded inside the product ([`DequantGemm`]): NVFP4 values with
    /// linear block scales and a tensor scale, or E4M3 values with one FP32 scale per
    /// `block` (rows, columns) and an unbound tensor scale.
    Dequant {
        values: Tensor,
        scales: Tensor,
        scale: Tensor,
        block: (usize, usize),
    },
    /// A floating-point matrix a checkpoint stores `[input, output]`, contraction first, read
    /// as stored and multiplied in that order (`WeightOrder::KxN`).
    Transposed(Tensor),
}

impl Weight {
    /// The share `share` of the dense matrix at `position` (the tensor itself) that its
    /// checkpoint stores transposed, `[input, output]`: the share's columns of its rows and its
    /// rows of its columns, read as stored.
    ///
    /// # Errors
    ///
    /// The load's.
    pub fn transposed(position: &Weights<'_>, share: &ProjectionShard) -> Result<Self> {
        let columns = std::slice::from_ref(&share.columns);
        let selection = [(0, columns), (1, &share.rows[..])];
        let shape = [share.columns.len(), share.row_count()];
        Ok(Self::Transposed(Weights::concat(
            &shape,
            &[(position.clone(), &selection[..])],
        )?))
    }

    /// The share `share` of the projection at `module` (whose fields are its leaves: `weight`,
    /// `weight_scale`, …), read in the representation `quantization` states for it.
    ///
    /// # Errors
    ///
    /// A share of an encoded matrix that is not whole blocks of its encoding, or the load's.
    pub fn load(
        module: &Weights<'_>,
        quantization: &Quantization,
        share: &ProjectionShard,
    ) -> Result<Self> {
        let path = module.path();
        let refuse = |problem: String| Error::new(format!("the projection `{path}`: {problem}"));
        let whole = |columns: usize| -> Result<()> {
            match share.columns.start.is_multiple_of(columns)
                && share.columns.len().is_multiple_of(columns)
            {
                true => Ok(()),
                false => Err(refuse(format!(
                    "its columns {:?} are no whole blocks of {columns}",
                    share.columns
                ))),
            }
        };
        let fields = quantization.fields();
        let scalar = |leaf: &str| tensor_scale(module.at(leaf));

        match quantization.scheme(module)? {
            Scheme::Dense => Ok(Self::Dense(
                share.read(module.at("weight"), Layout::ROW_MAJOR)?,
            )),
            Scheme::Fp8 => Ok(Self::Fp8 {
                weight: share.read(
                    module.at("weight").with_dtype(DType::Fp8),
                    Layout::ROW_MAJOR,
                )?,
                scale: scalar("weight_scale")?,
                input: scalar("input_scale")?,
            }),
            Scheme::Nvfp4 => {
                whole(NVFP4_BLOCK)?;
                let values = share.columns_per(2).read(
                    module.at(fields.values).with_dtype(DType::U8),
                    Layout::ROW_MAJOR,
                )?;
                let input = match quantization.activation_scale(path) {
                    Some(scale) => Tensor::host(&[scale], &[1])?.to_device(&values)?,
                    None => scalar(fields.input_scale)?,
                };
                Ok(Self::Nvfp4 {
                    scales: share.columns_per(NVFP4_BLOCK).read(
                        module.at(fields.block_scale).with_dtype(DType::Fp8),
                        Nvfp4Gemm::SCALES,
                    )?,
                    scale: scalar(fields.tensor_scale)?,
                    input,
                    values,
                })
            }
            Scheme::Nvfp4WeightOnly => {
                whole(NVFP4_BLOCK)?;
                Ok(Self::Dequant {
                    values: share.columns_per(2).read(
                        module.at(fields.values).with_dtype(DType::U8),
                        Layout::ROW_MAJOR,
                    )?,
                    scales: share.columns_per(NVFP4_BLOCK).read(
                        module.at(fields.block_scale).with_dtype(DType::Fp8),
                        Layout::ROW_MAJOR,
                    )?,
                    scale: scalar(fields.tensor_scale)?,
                    block: (1, NVFP4_BLOCK),
                })
            }
            Scheme::Fp8Blocks { block } => {
                // The table holds one scale per block of the matrix; a share's run may end with
                // the matrix, inside a block.
                Ok(Self::Dequant {
                    values: share.read(
                        module.at("weight").with_dtype(DType::Fp8),
                        Layout::ROW_MAJOR,
                    )?,
                    scales: share.blocks((block, block))?.read(
                        module.at("weight_scale").with_dtype(DType::F32),
                        Layout::ROW_MAJOR,
                    )?,
                    scale: Tensor::unbound(),
                    block: (block, block),
                })
            }
            Scheme::Mxfp4 => Err(refuse(
                "MXFP4 weights are served only as stacked routed experts (`LocalExperts::stacked_mxfp4`)"
                    .to_owned(),
            )),
        }
    }

    /// The output features this rank computes.
    pub fn features(&self) -> usize {
        match self {
            Self::Dense(weight) | Self::Fp8 { weight, .. } => weight.len(),
            Self::Nvfp4 { values, .. } | Self::Dequant { values, .. } => values.len(),
            Self::Transposed(weight) => weight.width(),
        }
    }

    /// A tensor of the weight, whose device every field lies on.
    pub fn tensor(&self) -> &Tensor {
        match self {
            Self::Dense(weight) | Self::Fp8 { weight, .. } | Self::Transposed(weight) => weight,
            Self::Nvfp4 { values, .. } | Self::Dequant { values, .. } => values,
        }
    }

    /// `x · Wᵀ + bias`, `[rows, features]` in `x`'s element type.
    pub fn forward(&self, x: &Tensor, bias: Option<&Tensor>) -> Result<Tensor> {
        self.forward_as(x, bias, x.dtype())
    }

    /// `x · Wᵀ + bias`, `[rows, features]` in `dtype`: a dense product accumulates in FP32 and
    /// rounds once into it, so an FP32 output keeps the accumulation (a language model head's
    /// FP32 logits over BF16 operands). An encoded product writes its activations' type alone.
    ///
    /// # Errors
    ///
    /// Another output type than `x`'s for an encoded weight, or the product's.
    pub fn forward_as(&self, x: &Tensor, bias: Option<&Tensor>, dtype: DType) -> Result<Tensor> {
        let mut out = Tensor::temporary(&[x.len(), self.features()], dtype);
        self.forward_into(x, bias, &mut out)?;
        Ok(out)
    }

    /// Writes `x · Wᵀ + bias` into `out` (`[rows, features]` contiguous in `out`'s dtype).
    ///
    /// # Errors
    ///
    /// Another output type than `x`'s for an encoded weight, or the product's.
    pub fn forward_into(&self, x: &Tensor, bias: Option<&Tensor>, out: &mut Tensor) -> Result<()> {
        let unbound = Tensor::unbound();
        let bias = bias.unwrap_or(&unbound);
        let dtype = out.dtype();
        if dtype != x.dtype() && !matches!(self, Self::Dense(_) | Self::Transposed(_)) {
            return Err(Error::new(format!(
                "an encoded product writes {} rows, not {}",
                x.dtype().name(),
                dtype.name()
            )));
        }

        match self {
            Self::Transposed(weight) => call::<Gemm>(GemmArgs {
                input: x,
                weight,
                bias: (bias.handle() != 0).then_some(bias),
                out,
                alpha: 1.0,
                order: WeightOrder::KxN,
            })?,
            Self::Dense(weight) if bias.handle() == 0 => {
                call::<Gemm>(GemmArgs::nxk(x, weight, out))?
            }
            Self::Dense(weight) => call::<LinearOp>(LinearArgs {
                x,
                weight,
                bias,
                out,
            })?,
            Self::Nvfp4 {
                values,
                scales,
                scale,
                input,
            } => call::<Nvfp4Gemm>(Nvfp4GemmArgs {
                x,
                x_scale: input,
                values,
                scales,
                scale,
                bias,
                out,
            })?,
            Self::Fp8 {
                weight,
                scale,
                input,
            } => call::<Fp8Gemm>(Fp8GemmArgs {
                x,
                x_scale: input,
                weight,
                scale,
                bias,
                out,
            })?,
            Self::Dequant {
                values,
                scales,
                scale,
                block: (block_rows, block_columns),
            } => call::<DequantGemm>(DequantGemmArgs {
                x,
                values,
                scales,
                scale,
                block_rows: *block_rows,
                block_columns: *block_columns,
                bias,
                out,
            })?,
        }
        Ok(())
    }
}

impl ProjectionShard {
    /// The share of a matrix that stores `per` columns of this one in each of its columns, the
    /// same rows: a packed NVFP4 matrix's bytes (two codes a byte) or its block scales (one a
    /// sixteen-element block). The caller holds the columns to whole units.
    fn columns_per(&self, per: usize) -> Self {
        Self {
            rows: self.rows.clone(),
            columns: self.columns.start / per..self.columns.end / per,
        }
    }
}

/// The tensor scale stored at `position`, one FP32 number, as the `[1]` tensor products read.
fn tensor_scale(position: Weights<'_>) -> Result<Tensor> {
    position
        .with_dtype(DType::F32)
        .tensor(&[], Parallel::None)?
        .reshape(&[1])
}
