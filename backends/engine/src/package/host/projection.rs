//! Quantized projection weights (FP8, NVFP4, dynamic FP8/NVFP4, weight-only) loaded on demand
//! by [`super::TensorHost`] and dispatched from `Device::step_tensors("gemm" | "linear" | "cast")`.

use std::sync::Arc;

use nn::VarBuilder;
use nn::collective::Split as NnSplit;
use nn::error::{Error, Result};
use nn::functional;
use nn::quantization::Scheme;
use nn::weights::{WeightLayout, WeightSource};
use ops::dequant::Packing;
use ops::dynamic_scale::{FP8_RANGE, NVFP4_RANGE};
use ops::fp4::{BLOCK_ELEMENTS, Nvfp4Gemm, PRODUCT_TILE, ScaleLayout};
use tensor::{DType, Shape, Tensor};
use uniserve::mesh::Split;

const FILE_SCALE_LAYOUT: ScaleLayout = ScaleLayout::Linear;
const PRODUCT_SCALE_LAYOUT: ScaleLayout = Nvfp4Gemm::SCALE_LAYOUT;
const PRODUCER: &str = "engine::Projection";

/// The share of a checkpoint projection matrix read by one rank.
#[derive(Clone, Copy, Debug)]
pub(crate) enum Share {
    Whole,
    Rows { first: usize, count: usize },
    Split { axis: u32, split: Split },
}

#[derive(Clone, Copy, Debug)]
enum Parallel {
    None,
    Column(NnSplit),
    Row(NnSplit),
}

enum Scaling {
    Calibrated { encode: Tensor, alpha: Tensor },
    Measured { weight_amax: Tensor, range: f32 },
}

impl Scaling {
    fn factors(&self, x: &Tensor) -> Result<(Tensor, Tensor)> {
        match self {
            Self::Calibrated { encode, alpha } => Ok((encode.clone(), alpha.clone())),
            Self::Measured { weight_amax, range } => {
                functional::dynamic_scales(x, weight_amax, *range)
            }
        }
    }
}

enum EncodedWeight {
    Nvfp4 {
        values: Tensor,
        scales: Tensor,
        scaling: Scaling,
    },
    Fp8 {
        weight: Tensor,
        scaling: Scaling,
    },
    Decoded {
        values: Tensor,
        scales: Tensor,
        tensor_scale: Option<Tensor>,
        packing: Packing,
    },
}

/// An encoded linear projection held behind [`super::Slot::Projection`].
#[derive(Clone)]
pub(crate) struct Projection {
    weight: Arc<EncodedWeight>,
    pub(crate) shape: Vec<usize>,
    pub(crate) dtype: DType,
    pub(crate) name: String,
}

impl std::fmt::Debug for Projection {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter
            .debug_struct("Projection")
            .field("name", &self.name)
            .field("shape", &self.shape)
            .field("dtype", &self.dtype)
            .finish_non_exhaustive()
    }
}

fn extents(dims: &[u64]) -> Shape {
    Shape::from(dims.iter().map(|&d| d as usize).collect::<Vec<_>>())
}

fn share_extent(vb: &VarBuilder<'_, '_>, extent: u64, split: NnSplit, what: &str) -> Result<u64> {
    let size = u64::from(split.size());
    if !extent.is_multiple_of(size) {
        return Err(Error::Weight {
            tensor: vb.name("weight"),
            problem: format!(
                "rank {} of a split of {} does not hold a share of {extent} {what}",
                split.rank(),
                split.size()
            ),
        });
    }
    Ok(extent / size)
}

fn weight_source(
    tensor: &str,
    columns: u64,
    rows: u64,
    width: u64,
    parallel: Parallel,
) -> WeightSource {
    let shape = extents(&[rows, width]);
    let tensor = tensor.to_owned();

    match parallel {
        Parallel::None => WeightSource::Region {
            tensor,
            start: 0,
            shape,
        },
        Parallel::Column(split) => WeightSource::Region {
            tensor,
            start: u64::from(split.rank()) * rows * columns,
            shape,
        },
        Parallel::Row(split) => WeightSource::Strided {
            tensor,
            start: u64::from(split.rank()) * width,
            shape,
            row_stride: columns,
        },
    }
}

impl Projection {
    /// Loads a non-dense quantized projection from `vb` (with module path already pushed).
    pub(super) fn load(
        name: &str,
        share: Share,
        (inputs, outputs): (u64, u64),
        scheme: Scheme,
        vb: VarBuilder<'_, '_>,
        pinned: Option<DType>,
        dense_fallback: DType,
    ) -> std::result::Result<Self, String> {
        let make_split = |parts: usize, index: usize| {
            NnSplit::new(parts as u32, index as u32)
                .map_err(|error| format!("reading `{name}`: {error}"))
        };
        let parallel = match share {
            Share::Whole => Parallel::None,
            Share::Rows { first, count }
                if count > 0
                    && (outputs as usize).is_multiple_of(count)
                    && first.is_multiple_of(count) =>
            {
                Parallel::Column(make_split(outputs as usize / count, first / count)?)
            }
            Share::Rows { first, count } => {
                return Err(format!(
                    "rows {first}..{} of `{name}` are no block of its {outputs} output channels, \
                     which its encoded representation is read in",
                    first + count
                ));
            }
            Share::Split { axis: 0, split } => {
                Parallel::Column(make_split(split.parts as usize, split.index as usize)?)
            }
            Share::Split { axis: 1, split } => {
                Parallel::Row(make_split(split.parts as usize, split.index as usize)?)
            }
            Share::Split { axis, .. } => {
                return Err(format!("`{name}` is a matrix, split along axis {axis}"));
            }
        };

        let fail = |error: Error| format!("loading the projection `{name}`: {error}");
        let (local_in, local_out) = match parallel {
            Parallel::None => (inputs, outputs),
            Parallel::Column(split) => (
                inputs,
                share_extent(&vb, outputs, split, "output channels").map_err(fail)?,
            ),
            Parallel::Row(split) => (
                share_extent(&vb, inputs, split, "contraction").map_err(fail)?,
                outputs,
            ),
        };
        let weight_name = vb.name("weight");

        let (weight, activation) = match scheme {
            Scheme::Fp8 => {
                let weight = vb
                    .loader()
                    .load(
                        &weight_name,
                        &weight_source(&weight_name, inputs, local_out, local_in, parallel),
                        WeightLayout::ROW_MAJOR,
                        &extents(&[local_out, local_in]),
                        Some(DType::F8E4M3),
                        true,
                    )
                    .map_err(fail)?;
                let weight_scale = vb.tensor_scale("weight_scale").map_err(fail)?;
                let input_scale = vb.tensor_scale("input_scale").map_err(fail)?;
                let factor = |leaf: &str, value: f32| {
                    vb.loader()
                        .constant(
                            &vb.name(leaf),
                            DType::F32,
                            &Shape::from(1),
                            &value.to_le_bytes(),
                            PRODUCER,
                        )
                        .map_err(fail)
                };
                let scaling = Scaling::Calibrated {
                    encode: factor("encode", 1.0 / input_scale)?,
                    alpha: factor("alpha", input_scale * weight_scale)?,
                };
                (EncodedWeight::Fp8 { weight, scaling }, vb.dtype())
            }
            Scheme::DynamicFp8 => {
                let source = weight_source(&weight_name, inputs, local_out, local_in, parallel);
                let shape = extents(&[local_out, local_in]);
                let activation = match vb.dtype() {
                    Some(dt) => dt,
                    None => {
                        vb.loader()
                            .checkpoint()
                            .locate(&weight_name)
                            .map_err(fail)?
                            .dtype
                    }
                };
                let (weight, weight_amax) =
                    vb.loader().dynamic_fp8(&source, &shape).map_err(fail)?;
                (
                    EncodedWeight::Fp8 {
                        weight,
                        scaling: Scaling::Measured {
                            weight_amax,
                            range: FP8_RANGE,
                        },
                    },
                    Some(activation),
                )
            }
            Scheme::DynamicNvfp4 => {
                let tile = u64::from(PRODUCT_TILE);
                if !local_out.is_multiple_of(tile) || !local_in.is_multiple_of(tile) {
                    return Err(format!(
                        "loading the projection `{name}`: an NVFP4 share of {local_out} output \
                         channels over {local_in} elements is not whole tiles of {tile}"
                    ));
                }
                let source = weight_source(&weight_name, inputs, local_out, local_in, parallel);
                let shape = extents(&[local_out, local_in]);
                let activation = match vb.dtype() {
                    Some(dt) => dt,
                    None => {
                        vb.loader()
                            .checkpoint()
                            .locate(&weight_name)
                            .map_err(fail)?
                            .dtype
                    }
                };
                let (values, scales, weight_amax) =
                    vb.loader().dynamic_nvfp4(&source, &shape).map_err(fail)?;
                (
                    EncodedWeight::Nvfp4 {
                        values,
                        scales,
                        scaling: Scaling::Measured {
                            weight_amax,
                            range: NVFP4_RANGE,
                        },
                    },
                    Some(activation),
                )
            }
            Scheme::Nvfp4 => {
                let spelling = vb.loader().names();
                let values = weight_source(
                    &vb.name(spelling.values),
                    inputs / 2,
                    local_out,
                    local_in / 2,
                    parallel,
                );
                let scales = weight_source(
                    &vb.name(spelling.block_scale),
                    inputs / 16,
                    local_out,
                    local_in / 16,
                    parallel,
                );
                let input_scale_name = vb.name(spelling.input_scale);
                let global_scale = vb.tensor_scale(spelling.tensor_scale).map_err(fail)?;
                let stated = vb.loader().activation_scale(vb.path()).map_err(fail)?;
                let activation_scale = match stated {
                    Some(_) if vb.contains(spelling.input_scale) => {
                        return Err(format!(
                            "loading `{name}`: manifest and checkpoint both state activation scale"
                        ));
                    }
                    Some(scale) => scale,
                    None => vb.tensor_scale(spelling.input_scale).map_err(fail)?,
                };
                let mut loaded = vb
                    .loader()
                    .nvfp4(
                        &values,
                        &scales,
                        stated.is_none().then_some(input_scale_name.as_str()),
                        spelling,
                        (FILE_SCALE_LAYOUT, PRODUCT_SCALE_LAYOUT),
                        global_scale,
                    )
                    .map_err(fail)?;
                if stated.is_some() {
                    loaded.input_scale = Some(
                        vb.loader()
                            .constant(
                                &format!("{input_scale_name}__nvfp4_input_scale"),
                                DType::F32,
                                &Shape::from(1),
                                &(1.0 / activation_scale).to_le_bytes(),
                                PRODUCER,
                            )
                            .map_err(fail)?,
                    );
                }
                let encode = loaded
                    .input_scale
                    .ok_or_else(|| format!("loading `{name}`: missing NVFP4 input_scale"))?;
                let product_alpha = global_scale * activation_scale;
                let alpha = vb
                    .loader()
                    .constant(
                        &vb.name("alpha"),
                        DType::F32,
                        &Shape::from(1),
                        &product_alpha.to_le_bytes(),
                        PRODUCER,
                    )
                    .map_err(fail)?;
                (
                    EncodedWeight::Nvfp4 {
                        values: loaded.packed,
                        scales: loaded.scales,
                        scaling: Scaling::Calibrated { encode, alpha },
                    },
                    vb.dtype(),
                )
            }
            Scheme::Nvfp4WeightOnly => {
                if !local_in.is_multiple_of(u64::from(BLOCK_ELEMENTS)) {
                    return Err(format!(
                        "loading `{name}`: contraction {local_in} is not whole 16-element blocks"
                    ));
                }
                let spelling = vb.loader().names();
                let values = weight_source(
                    &vb.name(spelling.values),
                    inputs / 2,
                    local_out,
                    local_in / 2,
                    parallel,
                );
                let scales = weight_source(
                    &vb.name(spelling.block_scale),
                    inputs / 16,
                    local_out,
                    local_in / 16,
                    parallel,
                );
                let global_scale = vb.tensor_scale(spelling.tensor_scale).map_err(fail)?;
                let fields = vb
                    .loader()
                    .nvfp4(
                        &values,
                        &scales,
                        None,
                        spelling,
                        (ScaleLayout::Linear, ScaleLayout::Linear),
                        global_scale,
                    )
                    .map_err(fail)?;
                let tensor_scale = vb
                    .loader()
                    .constant(
                        &vb.name("tensor_scale"),
                        DType::F32,
                        &Shape::from(1),
                        &global_scale.to_le_bytes(),
                        PRODUCER,
                    )
                    .map_err(fail)?;
                (
                    EncodedWeight::Decoded {
                        values: fields.packed,
                        scales: fields.scales,
                        tensor_scale: Some(tensor_scale),
                        packing: Packing::Nvfp4,
                    },
                    vb.dtype(),
                )
            }
            Scheme::Fp8BlockWeightOnly => {
                let table_name = vb.name("weight_scale");
                let &[table_rows, table_columns] = vb
                    .loader()
                    .checkpoint()
                    .locate(&table_name)
                    .map_err(fail)?
                    .shape
                    .dims()
                else {
                    return Err(format!("loading `{name}`: block-scaled table is not 2D"));
                };
                let (table_rows, table_columns) = (table_rows as u64, table_columns as u64);
                let (rows, columns) = (
                    outputs.div_ceil(table_rows.max(1)),
                    inputs.div_ceil(table_columns.max(1)),
                );
                let values = vb
                    .loader()
                    .load(
                        &weight_name,
                        &weight_source(&weight_name, inputs, local_out, local_in, parallel),
                        WeightLayout::ROW_MAJOR,
                        &extents(&[local_out, local_in]),
                        Some(DType::F8E4M3),
                        true,
                    )
                    .map_err(fail)?;
                let held = (local_out / rows, local_in / columns);
                let scales = vb
                    .loader()
                    .load(
                        &table_name,
                        &weight_source(&table_name, table_columns, held.0, held.1, parallel),
                        WeightLayout::ROW_MAJOR,
                        &extents(&[held.0, held.1]),
                        Some(DType::F32),
                        true,
                    )
                    .map_err(fail)?;
                (
                    EncodedWeight::Decoded {
                        values,
                        scales,
                        tensor_scale: None,
                        packing: Packing::Fp8Blocks {
                            rows: rows as u32,
                            columns: columns as u32,
                        },
                    },
                    vb.dtype(),
                )
            }
            Scheme::Dense => {
                return Err(format!("`{name}` is dense, not an encoded projection"));
            }
        };

        Ok(Self {
            weight: Arc::new(weight),
            shape: vec![local_out as usize, local_in as usize],
            dtype: activation.or(pinned).unwrap_or(dense_fallback),
            name: name.to_owned(),
        })
    }

    /// Returns a view of this projection whose activation dtype is reported as `dtype`.
    pub(super) fn with_dtype(&self, dtype: DType) -> Self {
        Self {
            dtype,
            ..self.clone()
        }
    }

    /// Computes `x · weightᵀ (+ bias)` in `x`'s element type.
    pub(super) fn forward(&self, x: &Tensor, bias: Option<&Tensor>) -> Result<Tensor> {
        match &*self.weight {
            EncodedWeight::Nvfp4 {
                values,
                scales,
                scaling,
            } => {
                let (encode, alpha) = scaling.factors(x)?;
                functional::linear_nvfp4(x, values, scales, bias, &encode, &alpha)
            }
            EncodedWeight::Fp8 { weight, scaling } => {
                let (encode, alpha) = scaling.factors(x)?;
                functional::linear_fp8(x, weight, bias, &encode, &alpha)
            }
            EncodedWeight::Decoded {
                values,
                scales,
                tensor_scale,
                packing,
            } => functional::linear_dequant(
                x,
                (values, scales, tensor_scale.as_ref()),
                bias,
                *packing,
            ),
        }
    }
}
