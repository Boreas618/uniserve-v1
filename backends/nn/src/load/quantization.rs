//! Weight-only quantized expert stack loading ([`WeightOnlyStack`]) and quantization declarations.

pub use super::format::{
    Declaration, ModeloptManifest, Nvfp4Names, Representation, Scheme, UNIFIED_EXPORT,
    own_representation,
};
pub use super::nvfp4::{Nvfp4Share, Nvfp4Stack, Nvfp4Weight};

use std::borrow::Cow;
use std::cell::{Cell, RefCell};
use std::ops::Range;

use float8::F8E4M3;
use half::f16;
use ops::dequant::Packing;
use ops::dynamic_scale::{FP8_RANGE, NVFP4_RANGE};
use ops::fp4::{BLOCK_ELEMENTS, Nvfp4Gemm, ScaleLayout, ValueLayout};
use tensor::cpu_backend::CpuExecutor;
use tensor::{DType, Shape, Tensor};

use super::nvfp4::{scales_layout, single, swizzled_scales};
use super::weights::{
    PartBlock, WeightKey, WeightLayout, WeightLoader, WeightSource, dim, extents, source_region,
};
use crate::error::{Error, Result};

/// The layout a tensor's largest magnitude is filed under.
const ABSMAX: WeightLayout = WeightLayout::named("absmax");

/// The arrangement the packed product reads a converted weight's block scales in.
const PRODUCT_SCALE_LAYOUT: ScaleLayout = Nvfp4Gemm::SCALE_LAYOUT;

fn widened(dtype: DType, bytes: &[u8], index: usize) -> f32 {
    match dtype {
        DType::BF16 => {
            let bits = u16::from_le_bytes([bytes[2 * index], bytes[2 * index + 1]]);
            f32::from_bits(u32::from(bits) << 16)
        }
        DType::F16 => f16::from_le_bytes([bytes[2 * index], bytes[2 * index + 1]]).to_f32(),
        _ => f32::from_le_bytes([
            bytes[4 * index],
            bytes[4 * index + 1],
            bytes[4 * index + 2],
            bytes[4 * index + 3],
        ]),
    }
}

fn bands(rows: usize) -> Result<Vec<Range<usize>>> {
    let threads = CpuExecutor::current()?.config().threads;
    Ok(split_bands(rows, threads))
}

fn split_bands(rows: usize, threads: usize) -> Vec<Range<usize>> {
    let count = rows.clamp(1, threads.max(1));
    let (each, extra) = (rows / count, rows % count);

    let mut start = 0;
    (0..count)
        .map(|band| {
            let length = each + usize::from(band < extra);
            let range = start..start + length;
            start += length;
            range
        })
        .collect()
}

fn largest_magnitude(dtype: DType, bytes: &[u8]) -> Result<f32> {
    let width = dtype.size_in_bytes().ok_or_else(|| {
        Error::shape(
            "largest_magnitude",
            format!("{} has no whole-byte element", ops::abi::name(dtype)),
        )
    })?;
    let bands = bands(bytes.len() / width)?;

    Ok(std::thread::scope(|scope| {
        let workers: Vec<_> = bands
            .into_iter()
            .map(|band| {
                scope.spawn(move || {
                    band.map(|index| widened(dtype, bytes, index).abs())
                        .fold(0.0_f32, f32::max)
                })
            })
            .collect();

        workers
            .into_iter()
            .map(|worker| {
                worker
                    .join()
                    .unwrap_or_else(|panic| std::panic::resume_unwind(panic))
            })
            .fold(0.0_f32, f32::max)
    }))
}

fn e2m1_code(value: f32) -> u8 {
    let magnitude = value.abs();
    let code = if magnitude <= 0.25 {
        0
    } else if magnitude < 0.75 {
        1
    } else if magnitude <= 1.25 {
        2
    } else if magnitude < 1.75 {
        3
    } else if magnitude <= 2.5 {
        4
    } else if magnitude < 3.5 {
        5
    } else if magnitude <= 5.0 {
        6
    } else {
        7
    };
    if value < 0.0 { code | 8 } else { code }
}

fn encode_fp8(
    dtype: DType,
    bytes: &[u8],
    (rows, columns): (usize, usize),
    encode: f32,
) -> Result<Vec<u8>> {
    let mut values = vec![0_u8; rows * columns];
    let bands = bands(rows)?;

    std::thread::scope(|scope| {
        let mut rest = values.as_mut_slice();
        for band in bands {
            let (mine, after) = rest.split_at_mut(band.len() * columns);
            rest = after;

            scope.spawn(move || {
                for (offset, value) in mine.iter_mut().enumerate() {
                    let index = band.start * columns + offset;
                    *value = F8E4M3::from_f32(widened(dtype, bytes, index) * encode).to_bits();
                }
            });
        }
    });
    Ok(values)
}

fn encode_nvfp4(
    dtype: DType,
    bytes: &[u8],
    (rows, columns): (usize, usize),
    global: f32,
) -> Result<(Vec<u8>, Vec<u8>)> {
    let block = BLOCK_ELEMENTS as usize;
    let blocks = columns / block;
    let mut values = vec![0_u8; rows * columns / 2];
    let mut scales = vec![0_u8; rows * blocks];
    let tensor_scale = 1.0 / global;

    let bands = bands(rows)?;
    std::thread::scope(|scope| {
        let (mut rest_values, mut rest_scales) = (values.as_mut_slice(), scales.as_mut_slice());
        for band in bands {
            let (my_values, after) = rest_values.split_at_mut(band.len() * columns / 2);
            rest_values = after;
            let (my_scales, after) = rest_scales.split_at_mut(band.len() * blocks);
            rest_scales = after;

            scope.spawn(move || {
                for (local, row) in band.enumerate() {
                    for b in 0..blocks {
                        let first = row * columns + b * block;
                        let amax = (first..first + block)
                            .map(|index| widened(dtype, bytes, index).abs())
                            .fold(0.0_f32, f32::max);

                        let byte = F8E4M3::from_f32((amax / 6.0) * global).to_bits();
                        my_scales[local * blocks + b] = byte;

                        let relative = F8E4M3::from_bits(byte).to_f32() * tensor_scale;
                        let inverse = if relative != 0.0 { 1.0 / relative } else { 0.0 };

                        for pair in 0..block / 2 {
                            let even = widened(dtype, bytes, first + 2 * pair) * inverse;
                            let odd = widened(dtype, bytes, first + 2 * pair + 1) * inverse;
                            my_values[(local * columns + b * block) / 2 + pair] =
                                e2m1_code(even) | (e2m1_code(odd) << 4);
                        }
                    }
                }
            });
        }
    });
    Ok((values, scales))
}

struct Share<'s> {
    tensor: &'s str,
    dtype: DType,
    rows: u64,
    columns: u64,
}

impl WeightLoader<'_> {
    /// Loads the dense matrix `source` names (`shape` `[rows, columns]`) as per-tensor FP8
    /// ([`Scheme::DynamicFp8`]): `(weight, weight_amax)`.
    pub fn dynamic_fp8(&self, source: &WeightSource, shape: &Shape) -> Result<(Tensor, Tensor)> {
        let share = self.share(source, shape, Scheme::DynamicFp8)?;
        let amax = Cell::new(None);
        let weight_amax = self.weight_amax(&share, &amax)?;

        let key = self.share_key(source, DType::F8E4M3, WeightLayout::ROW_MAJOR)?;
        let weight = self.publish_computed(&key, shape, |loader| {
            let bytes = loader.share_bytes(source, share.dtype)?;
            let encode = FP8_RANGE / loader.tensor_amax(&share, &amax)?;

            Ok(Cow::Owned(encode_fp8(
                share.dtype,
                &bytes,
                (share.rows as usize, share.columns as usize),
                encode,
            )?))
        })?;
        Ok((weight, weight_amax))
    }

    /// Loads the dense matrix `source` names as NVFP4 ([`Scheme::DynamicNvfp4`]):
    /// `(values, scales, weight_amax)` with swizzled 128x4 block scales.
    pub fn dynamic_nvfp4(
        &self,
        source: &WeightSource,
        shape: &Shape,
    ) -> Result<(Tensor, Tensor, Tensor)> {
        let share = self.share(source, shape, Scheme::DynamicNvfp4)?;
        let amax = Cell::new(None);
        let weight_amax = self.weight_amax(&share, &amax)?;

        let encoded_scales: RefCell<Option<Vec<u8>>> = RefCell::new(None);
        let (rows, columns) = (share.rows as usize, share.columns as usize);
        let encode = |loader: &Self| -> Result<(Vec<u8>, Vec<u8>)> {
            let bytes = loader.share_bytes(source, share.dtype)?;
            let global = NVFP4_RANGE / loader.tensor_amax(&share, &amax)?;
            let (values, linear) = encode_nvfp4(share.dtype, &bytes, (rows, columns), global)?;

            let blocks = share.columns / u64::from(BLOCK_ELEMENTS);
            Ok((values, swizzled_scales(&linear, share.rows, blocks)))
        };

        let values_key = self.share_key(source, DType::U8, WeightLayout::NVFP4_VALUES)?;
        let values = self.publish_computed(
            &values_key,
            &extents(&[share.rows, share.columns / 2]),
            |loader| {
                let (values, scales) = encode(loader)?;
                *encoded_scales.borrow_mut() = Some(scales);
                Ok(Cow::Owned(values))
            },
        )?;

        let scales_key =
            self.share_key(source, DType::F8E4M3, scales_layout(PRODUCT_SCALE_LAYOUT))?;
        let scales = self.publish_computed(
            &scales_key,
            &extents(&PRODUCT_SCALE_LAYOUT.shape(share.rows, share.columns)),
            |loader| {
                let stashed = encoded_scales.borrow_mut().take();
                match stashed {
                    Some(scales) => Ok(Cow::Owned(scales)),
                    None => Ok(Cow::Owned(encode(loader)?.1)),
                }
            },
        )?;
        Ok((values, scales, weight_amax))
    }

    fn share<'s>(
        &self,
        source: &'s WeightSource,
        shape: &Shape,
        scheme: Scheme,
    ) -> Result<Share<'s>> {
        let Some(tensor) = single(source) else {
            return Err(Error::weight(
                &crate::weights::source_names(source).join("+"),
                "a weight converted at load is one checkpoint tensor".to_owned(),
            ));
        };
        let location = self.checkpoint().locate(tensor)?;
        if location.shape.rank() != 2
            || !matches!(location.dtype, DType::BF16 | DType::F16 | DType::F32)
        {
            return Err(Error::weight(
                tensor,
                format!(
                    "a weight converted at load is a dense BF16, FP16 or FP32 matrix, not {} {:?}",
                    ops::abi::name(location.dtype),
                    location.shape.dims()
                ),
            ));
        }

        let (rows, columns) = (dim(shape, 0), dim(shape, 1));
        let (_, region, _) = source_region(source);
        if shape.rank() != 2 || region.dims() != shape.dims() || rows == 0 || columns == 0 {
            return Err(Error::weight(
                tensor,
                format!(
                    "the share is {:?}, and the weight is asked as the matrix {:?}",
                    region.dims(),
                    shape.dims()
                ),
            ));
        }
        if scheme == Scheme::DynamicNvfp4 && !columns.is_multiple_of(u64::from(BLOCK_ELEMENTS)) {
            return Err(Error::weight(
                tensor,
                format!("a share of {columns} columns is not whole sixteen-element NVFP4 blocks"),
            ));
        }

        Ok(Share {
            tensor,
            dtype: location.dtype,
            rows,
            columns,
        })
    }

    fn share_key(
        &self,
        source: &WeightSource,
        dtype: DType,
        layout: WeightLayout,
    ) -> Result<WeightKey> {
        let names = crate::weights::source_names(source);
        let (start, shape, stride) = source_region(source);

        Ok(WeightKey {
            files: self.identities(&names)?,
            dtype,
            layout,
            tensors: names,
            start,
            shape,
            stride,
            provenance: None,
        })
    }

    fn share_bytes(&self, source: &WeightSource, dtype: DType) -> Result<Vec<u8>> {
        let key = self.share_key(source, dtype, WeightLayout::ROW_MAJOR)?;
        let spans = self.spans(source, &key)?;

        self.gather(&spans)
    }

    fn weight_amax(&self, share: &Share<'_>, amax: &Cell<Option<f32>>) -> Result<Tensor> {
        let location = self.checkpoint().locate(share.tensor)?;
        let key = WeightKey {
            files: self.identities(&[share.tensor.to_owned()])?,
            dtype: DType::F32,
            layout: ABSMAX,
            tensors: vec![share.tensor.to_owned()],
            start: 0,
            shape: location.shape.clone(),
            stride: None,
            provenance: None,
        };

        self.publish_computed(&key, &Shape::from(1), |loader| {
            let value = loader.tensor_amax(share, amax)?;
            Ok(Cow::Owned(value.to_le_bytes().to_vec()))
        })
    }

    fn tensor_amax(&self, share: &Share<'_>, amax: &Cell<Option<f32>>) -> Result<f32> {
        if let Some(value) = amax.get() {
            return Ok(value);
        }

        let bytes = self.checkpoint().read(share.tensor)?;
        let value = largest_magnitude(share.dtype, &bytes)?;
        if !(value.is_finite() && value > 0.0) {
            return Err(Error::weight(
                share.tensor,
                format!(
                    "the tensor's largest magnitude is {value}: a weight converted at load is \
                     encoded under it, so it must be a positive number"
                ),
            ));
        }

        amax.set(Some(value));
        Ok(value)
    }
}

/// A stack of experts' weight-only matrices, as `gather_dequant_gemm` and `route_dequant_gemm`
/// read it.
#[derive(Clone, Debug)]
pub struct WeightOnlyStack {
    /// `[experts, rows, columns / 2]` U8 for NVFP4, `[experts, rows, columns]` E4M3 for FP8
    /// blocks: each expert's projections, its rows in the order the stack names them.
    pub values: Tensor,
    /// `[experts, rows, columns / 16]` in the checkpoint's one-byte scale type for NVFP4,
    /// `[experts, rows / block rows, columns / block columns]` F32 for FP8 blocks.
    pub scales: Tensor,
    /// `[projections, experts]` F32: each NVFP4 expert's tensor scale of each projection, in
    /// the stack's projection order; `None` for FP8 blocks, whose table holds every scale.
    pub tensor_scales: Option<Tensor>,
    /// How each matrix is encoded.
    pub packing: Packing,
}

/// One tensor-parallel rank's share of every matrix of a stack, in elements of the checkpoint's
/// matrices: `count` rows or columns from `first`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum StackShare {
    /// Rows `first .. first + count` of every matrix.
    Rows { first: u64, count: u64 },
    /// Columns `first .. first + count` of every row.
    Columns { first: u64, count: u64 },
}

impl WeightLoader<'_> {
    /// The weight-only stack of the experts `slots` of the module list `prefix` (one module an
    /// expert, `<prefix>.<expert>.<projection>`), each expert's `projections` in order, this
    /// rank's `share` of each matrix or the whole matrices without one, encoded as `scheme`
    /// states: [`Scheme::Nvfp4WeightOnly`] read in the export's spelling `names`, or
    /// [`Scheme::Fp8BlockWeightOnly`]. `name` names the stack in keys and errors.
    ///
    /// # Errors
    ///
    /// Another scheme, a field missing or of another type or extent, experts that disagree in
    /// extents, blocks of a table whose extents are not the matrix's ratio, or a share that is
    /// not whole bytes and block scales (NVFP4) or whole blocks (FP8).
    #[expect(
        clippy::too_many_arguments,
        reason = "each argument is one independent fact of the stack, stated by the module that \
                  owns it"
    )]
    pub fn weight_only_stack(
        &self,
        name: &str,
        prefix: &str,
        projections: &[&str],
        slots: &[u32],
        scheme: Scheme,
        names: Nvfp4Names,
        share: Option<StackShare>,
    ) -> Result<WeightOnlyStack> {
        match scheme {
            Scheme::Nvfp4WeightOnly => {
                // The checkpoint's own arrangement, linear block scales and plain rows, and no
                // activation scale: the product reads the 16-bit rows as they are.
                let share = share.map(|share| match share {
                    StackShare::Rows { first, count } => Nvfp4Share::Rows {
                        first,
                        count,
                        padded: count,
                    },
                    StackShare::Columns { first, count } => Nvfp4Share::Columns {
                        first,
                        count,
                        padded: count,
                    },
                });
                let (stack, _) = self.nvfp4_stack_share(
                    name,
                    prefix,
                    projections,
                    slots,
                    0,
                    names,
                    (ValueLayout::Plain, ScaleLayout::Linear),
                    false,
                    share,
                )?;

                Ok(WeightOnlyStack {
                    values: stack.values,
                    scales: stack.scales,
                    tensor_scales: Some(stack.global_scale),
                    packing: Packing::Nvfp4,
                })
            }
            Scheme::Fp8BlockWeightOnly => {
                self.fp8_block_stack(name, prefix, projections, slots, share)
            }
            other => Err(Error::weight(
                name,
                format!("{other:?} is no weight-only representation of a stack"),
            )),
        }
    }

    /// [`Self::weight_only_stack`] of FP8 blocks: each expert's E4M3 `weight` and its FP32
    /// `weight_scale` table, the table's entries one block of `rows / table rows` by
    /// `columns / table columns` elements.
    fn fp8_block_stack(
        &self,
        name: &str,
        prefix: &str,
        projections: &[&str],
        slots: &[u32],
        share: Option<StackShare>,
    ) -> Result<WeightOnlyStack> {
        let first_slot = slots
            .first()
            .ok_or_else(|| Error::weight(name, "a stack has experts".to_owned()))?;
        let field = |expert: u32, projection: &str, leaf: &str| {
            format!("{prefix}.{expert}.{projection}.{leaf}")
        };
        let dims = |tensor: &str| -> Result<[u64; 2]> {
            match *self.checkpoint().locate(tensor)?.shape.dims() {
                [rows, columns] => Ok([rows as u64, columns as u64]),
                ref other => Err(Error::weight(
                    tensor,
                    format!("a block-scaled matrix and its table are two axes, not {other:?}"),
                )),
            }
        };

        // Every expert's projection agrees with the first's extents and blocks.
        let [rows, columns] = dims(&field(*first_slot, projections[0], "weight"))?;
        let [table_rows, table_columns] =
            dims(&field(*first_slot, projections[0], "weight_scale"))?;
        let (block_rows, block_columns) = (
            rows.div_ceil(table_rows.max(1)),
            columns.div_ceil(table_columns.max(1)),
        );
        if rows.div_ceil(block_rows) != table_rows
            || columns.div_ceil(block_columns) != table_columns
        {
            return Err(Error::weight(
                &field(*first_slot, projections[0], "weight_scale"),
                format!(
                    "a table of {table_rows} by {table_columns} blocks does not tile a matrix of \
                     {rows} by {columns} in equal blocks"
                ),
            ));
        }
        for &expert in slots {
            for projection in projections {
                for (leaf, expected) in [
                    ("weight", [rows, columns]),
                    ("weight_scale", [table_rows, table_columns]),
                ] {
                    let tensor = field(expert, projection, leaf);
                    if dims(&tensor)? != expected {
                        return Err(Error::weight(
                            &tensor,
                            format!("{:?} against the stack's {expected:?}", dims(&tensor)?),
                        ));
                    }
                }
            }
        }

        // A share is whole blocks: its rows or columns of the matrix and of the table.
        let (held, held_table, blocks) = match share {
            None => ([rows, columns], [table_rows, table_columns], [None, None]),
            Some(StackShare::Rows { first, count }) => {
                require_blocks(name, first, count, block_rows, rows)?;
                (
                    [count, columns],
                    [count / block_rows, table_columns],
                    [
                        Some(PartBlock {
                            start: first * columns,
                            rows: count,
                            columns,
                            row_stride: columns,
                        }),
                        Some(PartBlock {
                            start: first / block_rows * table_columns,
                            rows: count / block_rows,
                            columns: table_columns,
                            row_stride: table_columns,
                        }),
                    ],
                )
            }
            Some(StackShare::Columns { first, count }) => {
                require_blocks(name, first, count, block_columns, columns)?;
                (
                    [rows, count],
                    [table_rows, count / block_columns],
                    [
                        Some(PartBlock {
                            start: first,
                            rows,
                            columns: count,
                            row_stride: columns,
                        }),
                        Some(PartBlock {
                            start: first / block_columns,
                            rows: table_rows,
                            columns: count / block_columns,
                            row_stride: table_columns,
                        }),
                    ],
                )
            }
        };

        let per = projections.len() as u64;
        let experts = slots.len() as u64;
        let shared = share.map_or_else(String::new, |share| format!("@{share:?}"));
        let stacked = |leaf: &str, [rows, columns]: [u64; 2], block, dtype| -> Result<Tensor> {
            let shape = extents(&[experts, rows * per, columns]);
            let parts = slots
                .iter()
                .flat_map(|&expert| {
                    projections
                        .iter()
                        .map(move |projection| (expert, *projection))
                })
                .map(|(expert, projection)| field(expert, projection, leaf))
                .collect();

            self.load(
                &format!("{name}{shared}.{leaf}"),
                &WeightSource::Parts {
                    parts,
                    shape: shape.clone(),
                    block,
                },
                WeightLayout::ROW_MAJOR,
                &shape,
                Some(dtype),
                leaf == "weight",
            )
        };

        let values = stacked("weight", held, blocks[0], DType::F8E4M3)?;
        let scales = stacked("weight_scale", held_table, blocks[1], DType::F32)?;
        if values.dtype() != DType::F8E4M3 {
            return Err(Error::weight(
                name,
                format!(
                    "block-scaled FP8 codes are F8_E4M3, not {}",
                    ops::abi::name(values.dtype())
                ),
            ));
        }
        let block = |extent: u64| {
            u32::try_from(extent).map_err(|_| Error::weight(name, format!("blocks of {extent}")))
        };

        Ok(WeightOnlyStack {
            values,
            scales,
            tensor_scales: None,
            packing: Packing::Fp8Blocks {
                rows: block(block_rows)?,
                columns: block(block_columns)?,
            },
        })
    }
}

/// Refuses a share `first .. first + count` of an axis of `extent` elements that is not whole
/// blocks of `block`.
fn require_blocks(name: &str, first: u64, count: u64, block: u64, extent: u64) -> Result<()> {
    if count == 0
        || first + count > extent
        || !first.is_multiple_of(block)
        || !count.is_multiple_of(block)
    {
        return Err(Error::weight(
            name,
            format!(
                "a share of {count} from {first} of {extent} elements is not whole blocks of \
                 {block}, which one scale covers"
            ),
        ));
    }
    Ok(())
}
