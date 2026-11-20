//! Stacks of experts a weight-only product decodes: ModelOpt's `W4A16_NVFP4` and `FP8_PB_WO`
//! experts, one module an expert, read as the grouped products of `ops::dequant` take them.
//!
//! An expert's matrices keep the checkpoint's own encoding and order: the NVFP4 values packed two
//! codes a byte with their linear block scales, or the E4M3 codes with their FP32 table of block
//! scales. A stack concatenates its experts' matrices in slot order, and each expert's
//! projections in the order named (an `[up; gate]` stack holds an expert's up rows, then its
//! gate rows), so one launch reads every expert of the stack at its own offset.

use ops::dequant::Packing;
use ops::fp4::{ScaleLayout, ValueLayout};
use tensor::{DType, Tensor};

use super::nvfp4::Nvfp4Share;
use super::{Nvfp4Names, Scheme};
use crate::error::{Error, Result};
use crate::weights::{PartBlock, WeightLayout, WeightLoader, WeightSource, extents};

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
