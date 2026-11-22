//! A projection's weight in the representation its checkpoint stores it in ([`Weight`]), the
//! entries of it one rank reads ([`Share`]), and the product each representation computes.
//!
//! The representation is decided once, at load, from the module's [`Scheme`]
//! ([`Quantization::scheme`]): a dense matrix, or an encoded one whose fields are read as plain
//! tensors in the layouts their products declare. Every encoded field is a typed tensor of the
//! weight; nothing about a projection's representation is decided in a forward.

use std::ops::Range;

use evoserve::checkpoint::{Layout, Selection, Weights};
use evoserve::kernel::call;
use evoserve::mesh::Parallel;
use evoserve::tensor::{DType, Tensor};
use evoserve::{Error, Result};

use crate::ops::{
    DequantGemm, DequantGemmArgs, DynamicScale, DynamicScaleArgs, FP8_RANGE, Fp8Gemm, Fp8GemmArgs,
    Fp8Quantize, Fp8QuantizeArgs, Gemm, GemmArgs, Linear as LinearOp, LinearArgs, NVFP4_BLOCK,
    NVFP4_RANGE, Nvfp4Gemm, Nvfp4GemmArgs, Nvfp4Quantize, Nvfp4QuantizeArgs, TensorExt,
};
use crate::quantization::{Encoding, Quantization, Scheme};

/// The entries of a projection's `[output, input]` matrix one rank reads: runs of its rows (the
/// output features), in order, and one run of its columns (the contraction).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Share {
    pub rows: Vec<Range<usize>>,
    pub columns: Range<usize>,
}

impl Share {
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
        [(0, self.rows.as_slice()), (1, std::slice::from_ref(&self.columns))]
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

/// How a product over an encoded weight scales its activation into the weight's encoding.
pub enum Input {
    /// The calibration's activation tensor scale, `[1]` F32.
    Calibrated(Tensor),
    /// Measured from each activation, under the encoding's range ([`DynamicScale`]).
    Measured { range: f32 },
}

impl Input {
    /// The tensor scale of the activation `x`: the calibration's, or one measured into
    /// `measured`.
    fn scale<'s>(&'s self, x: &Tensor, measured: &'s mut Option<Tensor>) -> Result<&'s Tensor> {
        match self {
            Self::Calibrated(scale) => Ok(scale),
            Self::Measured { range } => Ok(measured.insert(self::measured(x, *range)?)),
        }
    }
}

/// A projection's weight `[output, input]` (this rank's share of it), in the representation it
/// is stored in, and every field its product reads (`crate::ops::quantized`).
pub enum Weight {
    /// A floating-point matrix, the activations' element type.
    Dense(Tensor),
    /// NVFP4 with encoded activations: packed values `[output, input / 2]` U8, block scales in
    /// [`Nvfp4Gemm::SCALES`], the weight's tensor scale `[1]` F32 and the activation's scaling.
    Nvfp4 {
        values: Tensor,
        scales: Tensor,
        scale: Tensor,
        input: Input,
    },
    /// Per-tensor FP8 with encoded activations: the E4M3 matrix, its tensor scale `[1]` F32 and
    /// the activation's scaling.
    Fp8 {
        weight: Tensor,
        scale: Tensor,
        input: Input,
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
}

impl Weight {
    /// The share `share` of the projection at `module` (whose fields are its leaves: `weight`,
    /// `weight_scale`, …), read in the representation `quantization` states for it.
    ///
    /// # Errors
    ///
    /// A share of an encoded matrix that is not whole blocks of its encoding, or the load's.
    pub fn load(module: &Weights<'_>, quantization: &Quantization, share: &Share) -> Result<Self> {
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
            Scheme::Dense => Ok(Self::Dense(share.read(module.at("weight"), Layout::ROW_MAJOR)?)),
            Scheme::Fp8 => Ok(Self::Fp8 {
                weight: share.read(module.at("weight").with_dtype(DType::Fp8), Layout::ROW_MAJOR)?,
                scale: scalar("weight_scale")?,
                input: Input::Calibrated(scalar("input_scale")?),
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
                    input: Input::Calibrated(input),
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
                    values: share
                        .read(module.at("weight").with_dtype(DType::Fp8), Layout::ROW_MAJOR)?,
                    scales: share.blocks((block, block))?.read(
                        module.at("weight_scale").with_dtype(DType::F32),
                        Layout::ROW_MAJOR,
                    )?,
                    scale: Tensor::unbound(),
                    block: (block, block),
                })
            }
            Scheme::Converted(encoding) => {
                converted(share.read(module.at("weight"), Layout::ROW_MAJOR)?, encoding)
            }
        }
    }

    /// The output features this rank computes.
    pub fn features(&self) -> usize {
        match self {
            Self::Dense(weight) | Self::Fp8 { weight, .. } => weight.len(),
            Self::Nvfp4 { values, .. } | Self::Dequant { values, .. } => values.len(),
        }
    }

    /// A tensor of the weight, whose device every field lies on.
    pub fn tensor(&self) -> &Tensor {
        match self {
            Self::Dense(weight) | Self::Fp8 { weight, .. } => weight,
            Self::Nvfp4 { values, .. } | Self::Dequant { values, .. } => values,
        }
    }

    /// `x · Wᵀ + bias`, `[rows, features]` in `x`'s element type.
    pub fn forward(&self, x: &Tensor, bias: Option<&Tensor>) -> Result<Tensor> {
        let mut out = Tensor::temporary(&[x.len(), self.features()], x.dtype());
        let unbound = Tensor::unbound();
        let bias = bias.unwrap_or(&unbound);
        let mut measured = None;

        match self {
            Self::Dense(weight) if bias.handle() == 0 => {
                call::<Gemm>(GemmArgs::nxk(x, weight, &mut out))?
            }
            Self::Dense(weight) => call::<LinearOp>(LinearArgs {
                x,
                weight,
                bias,
                out: &mut out,
            })?,
            Self::Nvfp4 {
                values,
                scales,
                scale,
                input,
            } => call::<Nvfp4Gemm>(Nvfp4GemmArgs {
                x,
                x_scale: input.scale(x, &mut measured)?,
                values,
                scales,
                scale,
                bias,
                out: &mut out,
            })?,
            Self::Fp8 {
                weight,
                scale,
                input,
            } => call::<Fp8Gemm>(Fp8GemmArgs {
                x,
                x_scale: input.scale(x, &mut measured)?,
                weight,
                scale,
                bias,
                out: &mut out,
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
                out: &mut out,
            })?,
        }
        Ok(out)
    }
}

impl Share {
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

/// The tensor scale of `x` that spans an encoding of range `range`, measured on the device.
fn measured(x: &Tensor, range: f32) -> Result<Tensor> {
    let mut scale = Tensor::temporary(&[1], DType::F32);
    call::<DynamicScale>(DynamicScaleArgs {
        x,
        range,
        scale: &mut scale,
    })?;
    Ok(scale)
}

/// The dense share `dense` encoded once, at load, under its own largest magnitude, as a weight
/// whose products measure each activation's scale.
///
/// The scale is the share's own: each rank encodes the entries it holds and its product
/// decodes them by the same number, so a rank's partial product is exact to its encoding
/// whatever the other ranks' magnitudes.
fn converted(dense: Tensor, encoding: Encoding) -> Result<Weight> {
    let (rows, columns) = (dense.len(), dense.width());

    match encoding {
        Encoding::Fp8 => {
            let scale = measured(&dense, FP8_RANGE)?;
            let mut weight = Tensor::temporary(&[rows, columns], DType::Fp8);
            call::<Fp8Quantize>(Fp8QuantizeArgs {
                x: &dense,
                scale: &scale,
                out: &mut weight,
            })?;
            Ok(Weight::Fp8 {
                weight,
                scale,
                input: Input::Measured { range: FP8_RANGE },
            })
        }
        Encoding::Nvfp4 => {
            let scale = measured(&dense, NVFP4_RANGE)?;
            let mut values = Tensor::temporary(&[rows, columns / 2], DType::U8);
            let held = Nvfp4Quantize::SCALES.extents(&[rows, columns / NVFP4_BLOCK]);
            let mut scales = Tensor::temporary(&held, DType::Fp8);
            call::<Nvfp4Quantize>(Nvfp4QuantizeArgs {
                x: &dense,
                scale: &scale,
                values: &mut values,
                scales: &mut scales,
            })?;
            Ok(Weight::Nvfp4 {
                values,
                scales,
                scale,
                input: Input::Measured { range: NVFP4_RANGE },
            })
        }
    }
}
