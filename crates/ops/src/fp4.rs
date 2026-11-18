//! NVFP4: the representation a calibrated checkpoint stores a matrix in, and the products over it.
//!
//! A ModelOpt NVFP4 checkpoint stores a matrix as packed E2M1 values, two to a byte, with one E4M3
//! scale per block of sixteen elements and one FP32 tensor scale for the matrix.
//! Activations are encoded into the same
//! form at run time and the products read it:
//!
//! ```text
//! nvfp4_quantize   encode a BF16/FP16 row into packed E2M1 values, E4M3 block scales and one
//!                  per-token factor
//! nvfp4_gemm       a dense product over packed weights, a packed activation and one FP32 alpha
//! ```
//!
//! The kernels' arithmetic is the vendor kernels' (FlashInfer's quantizer and CUTLASS's FP4
//! product); what this module fixes is the argument list of each operator and the layouts of the
//! values and scales it reads and writes.
//!
//! **Scale layouts.** A matrix's E4M3 block scales are laid out in one of two ways, and the layout
//! is an argument of the encode: `linear` fills `[rows, columns / 16]` row major, the
//! checkpoint's own layout, while `Swizzled128X4` pads the rows to a multiple of 128 and the scale
//! columns to a multiple of 4 and interleaves them, which the block-scaled tensor-core
//! instructions read.

use std::fmt;

use tensor::DType;

use crate::abi;
use crate::operand::Operand;
use crate::{Error, Operator, Result};

/// The row classes the packed product is compiled for.
///
/// The product's `m` is a compile-time constant of its module (the built-in kernel bakes
/// `UNISERVE_NVFP4_M` into the program and its entry refuses any other row count), and its
/// smallest tile is 128 rows, so a decode request of one or fifteen rows cannot be a module of
/// its own. The row count a launch states is therefore **the smallest class that holds the
/// request's rows**, and the caller reserves its output at that class.
pub const PACKED_M_CLASSES: [u32; 5] = [128, 256, 1024, 4096, 16384];

/// The packed product's row class for `rows` activation rows: the smallest declared class that
/// holds them.
///
/// # Errors
///
/// A row count above the largest class has no module to serve it, so it is refused by name with
/// both numbers rather than clamped.
pub fn packed_rows(rows: u32) -> Result<u32> {
    PACKED_M_CLASSES
        .iter()
        .copied()
        .find(|class| *class >= rows)
        .ok_or_else(|| {
            Error::Shape(format!(
                "nvfp4_gemm: {rows} activation rows: the largest packed tile class is {}, which no \
                 program covers",
                PACKED_M_CLASSES[PACKED_M_CLASSES.len() - 1]
            ))
        })
}

/// Elements one E4M3 block scale covers: NVFP4's sixteen-element block.
pub const BLOCK_ELEMENTS: u32 = 16;

/// The largest magnitude an E2M1 code states.
pub const E2M1_MAX: f32 = 6.0;

/// The output channels and the contraction elements the packed product's tile covers: its `n`
/// and `k` are whole multiples of it (the built-in kernel compiles 128x256 output tiles reducing
/// over 256-element steps, and refuses another extent).
pub const PRODUCT_TILE: u32 = 256;

/// The padded row and scale-column granularity of the swizzled scale layout.
pub const SWIZZLE_ROWS: u64 = 128;
/// The scale columns the swizzled layout groups.
pub const SWIZZLE_COLUMNS: u64 = 4;

/// How a matrix's E4M3 block scales are stored.
///
/// The two are distinct statements, and confusing them costs a weight load: **`Linear` is the
/// checkpoint's own layout** — what a calibrated file publishes — while `Swizzled128X4` is what a
/// product's kernel reads when its program was compiled for it. The loader reads the first and
/// transforms it into whichever the product asks for (`nn::weights::swizzled_scales`), so the same
/// checkpoint serves either. Which one a product reads is its operator's statement
/// ([`Nvfp4Gemm::SCALE_LAYOUT`]), not implied by this enum.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub enum ScaleLayout {
    /// `[rows, columns / 16]` row major, unpadded: the checkpoint's layout.
    Linear,
    /// Rows padded to 128 and scale columns to 4, interleaved: what a product compiled for it reads.
    Swizzled128X4,
}

impl fmt::Display for ScaleLayout {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(match self {
            Self::Linear => "linear",
            Self::Swizzled128X4 => "swizzled_128x4",
        })
    }
}

impl ScaleLayout {
    /// The scale columns a row of `columns` elements has.
    pub fn columns(self, columns: u64) -> u64 {
        columns.div_ceil(u64::from(BLOCK_ELEMENTS))
    }

    /// The `[rows, scale columns]` extents a scale field of a `[rows, columns]` matrix takes in
    /// this layout.
    ///
    /// The linear layout is the matrix's own scale matrix; the swizzled one is that matrix padded
    /// to [`SWIZZLE_ROWS`] rows and [`SWIZZLE_COLUMNS`] scale columns.
    pub fn shape(self, rows: u64, columns: u64) -> [u64; 2] {
        let scales = self.columns(columns);
        match self {
            Self::Linear => [rows, scales],
            Self::Swizzled128X4 => [
                rows.div_ceil(SWIZZLE_ROWS) * SWIZZLE_ROWS,
                scales.div_ceil(SWIZZLE_COLUMNS) * SWIZZLE_COLUMNS,
            ],
        }
    }
}

/// The arrangement of a packed NVFP4 matrix's rows that a product reads.
///
/// The values are two codes a byte along the contraction whichever arrangement they are in; what
/// varies is the order of the **rows**, which a product's kernel fixes when it is compiled: a
/// product that reads its weight operand shuffled loads contiguous tiles because the rows were
/// permuted inside blocks of sixteen or thirty-two before it ran. Each product's operator
/// declares the arrangement of the weights it reads, and the loader moves a checkpoint's rows
/// into it once ([`ValueLayout::destination`]); a matrix whose row count is not a whole number
/// of blocks has no such arrangement.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum ValueLayout {
    /// The checkpoint's own row order.
    Plain,
    /// Rows permuted inside blocks, for a product whose epilogue tile is `epilogue_tile_m` rows:
    /// within its block, row `r` moves to `(r mod lanes) · 8 + r / lanes`, `lanes` being the
    /// block's eight-row groups.
    Shuffled {
        /// Rows one MMA tile of the product covers; the block is thirty-two rows when this is a
        /// whole number of 128s and sixteen otherwise.
        epilogue_tile_m: u32,
    },
    /// A gated product's row order: the matrix's two row halves interleave, row `i` of the
    /// first half at `2i` and row `i` of the second half at `2i + 1`, and the result is
    /// shuffled as [`Self::Shuffled`] is, so the product's epilogue reads the linear and the gate
    /// row of one output channel side by side.
    InterleavedShuffled {
        /// Rows one MMA tile of the product covers, as [`Self::Shuffled`] states it.
        epilogue_tile_m: u32,
    },
    /// A fused gated product's row order: thirty-two-row block `b` holds rows `[16b, 16b + 16)`
    /// of the matrix's second half, then the same rows of its first half.
    GateFirst,
}

impl ValueLayout {
    /// The rows one block of the arrangement holds, or `None` when it is plain.
    pub const fn block(self) -> Option<u64> {
        match self {
            Self::Plain => None,
            Self::GateFirst => Some(32),
            Self::Shuffled { epilogue_tile_m } | Self::InterleavedShuffled { epilogue_tile_m } => {
                Some(if epilogue_tile_m % 128 == 0 { 32 } else { 16 })
            }
        }
    }

    /// Where row `row` of a matrix of `rows` rows lies in this arrangement.
    ///
    /// The caller holds `rows` to whole blocks ([`Self::block`]); over such a matrix the map is
    /// a permutation of its rows.
    pub const fn destination(self, row: u64, rows: u64) -> u64 {
        let half = rows / 2;

        match self {
            Self::Plain => row,
            Self::GateFirst => {
                // A second-half row leads its block's sixteen; a first-half row follows them.
                if row >= half {
                    let row = row - half;
                    (row / 16) * 32 + row % 16
                } else {
                    (row / 16) * 32 + 16 + row % 16
                }
            }
            Self::Shuffled { .. } | Self::InterleavedShuffled { .. } => {
                let interleaved = match self {
                    Self::InterleavedShuffled { .. } if row < half => 2 * row,
                    Self::InterleavedShuffled { .. } => 2 * (row - half) + 1,
                    _ => row,
                };
                let block = match self.block() {
                    Some(block) => block,
                    None => 1,
                };
                let lanes = block / 8;

                // Within its block, a row moves to the interleave of the block's eight-row
                // groups; its block decides where that block starts.
                let within = interleaved % block;
                (interleaved / block) * block + (within % lanes) * 8 + within / lanes
            }
        }
    }
}

impl fmt::Display for ValueLayout {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Plain => formatter.write_str("plain"),
            Self::Shuffled { epilogue_tile_m } => write!(formatter, "shuffled_{epilogue_tile_m}"),
            Self::InterleavedShuffled { epilogue_tile_m } => {
                write!(formatter, "interleaved_shuffled_{epilogue_tile_m}")
            }
            Self::GateFirst => formatter.write_str("gate_first"),
        }
    }
}

/// The arguments of one `nvfp4_quantize`.
#[derive(Clone, crate::Args)]
pub struct QuantizeArgs {
    /// The activations, `[rows, columns]`, unit stride on the last axis.
    pub input: Operand,
    /// The packed E2M1 values, `[rows, columns / 2]` bytes.
    #[written]
    pub values: Operand,
    /// The E4M3 block scales, in `layout`.
    #[written]
    pub scales: Operand,
    /// `[1]` FP32: the encoder's global scale, the reciprocal of the activation's tensor scale.
    ///
    /// A device operand rather than a launch scalar: a calibrated export's scale is published
    /// beside the weights, and a scale measured from the activation is written by the launch
    /// before ([`crate::dynamic_scale`]); the product that consumes the encoding reads its factor
    /// as each thread block starts, so a host value here would serialize the pair.
    pub global_scale: Operand,
    /// `[rows]` FP32: the row's **dequantization factor**, the number the product multiplies a
    /// block's E4M3 scale by.
    ///
    /// Encoding is two-level micro-scaling, not one: a row is brought into the range of the block
    /// format by `global_scale`, the calibrated factor a module states once, and each
    /// sixteen-element block then carries its own E4M3 scale relative to it. A product reads both,
    /// so the factor is an output of the encode beside `values` and `scales`.
    ///
    /// The value is the reciprocal of `global_scale`, in every row, and a block's scale is
    /// `block_amax * global_scale / 6`, so a dequantized element is
    /// `code * block_scale * token_scale`.
    #[written]
    pub token_scale: Operand,
    /// How the block scales are laid out.
    pub layout: ScaleLayout,
}

/// Encoding activations into the checkpoint's E2M1 representation.
///
/// An element's error is the E2M1 rounding of its code relative to its block's scale (half a
/// step of a four-bit format, so one sixteenth of the block's scale) plus the two divisions that
/// state the per-token factor and the block scale (one rounding each, as the reference encoder's
/// approximate reciprocal does). The product over an encoded operand keeps its own bound over its
/// contraction and absorbs none of this.
pub struct Nvfp4Quantize;

impl Operator for Nvfp4Quantize {
    const NAME: &'static str = proto::module::operator::NVFP4_QUANTIZE;

    type Args<'a> = QuantizeArgs;
}

/// The arguments of one `nvfp4_gemm`.
#[derive(Clone, crate::Args)]
pub struct GemmArgs {
    /// The packed activations, `[m, k / 2]` bytes.
    pub input: Operand,
    /// The packed weight, `[n, k / 2]` bytes, N×K.
    pub weight: Operand,
    /// The activation scales, in [`Nvfp4Gemm::SCALE_LAYOUT`], over `[m, k]`.
    pub input_scales: Operand,
    /// The weight scales, in [`Nvfp4Gemm::SCALE_LAYOUT`], over `[n, k]`.
    pub weight_scales: Operand,
    /// `[1]` FP32: the product of the activation's and the weight's tensor scales.
    ///
    /// It is a device operand rather than a host scalar because the epilogue reads it as each
    /// thread block starts, before waiting for the kernel that computed it.
    pub alpha: Operand,
    /// The bias, `[n]`, when the product adds one.
    pub bias: Option<Operand>,
    /// The product, `[m, n]`.
    #[written]
    pub out: Operand,
}

/// An encoded activation's block scales: one byte per scale, declared by whoever produced it.
///
/// `nvfp4_quantize` writes the E4M3 *integer* byte (`scale_bytes` in the Triton program), so the
/// encoder's output plane is bytes; a checkpoint may publish the same table as an `f8e4m3` tensor.
/// The product reads either bit-for-bit, so the element type is the producer's declaration and not
/// a property of the product. What a kernel does depend on is one byte per scale, which is what
/// this states.
pub fn require_byte_scale(op: &'static str, view: &Operand, columns: u64) -> Result<()> {
    if !matches!(view.dtype, DType::U8 | DType::F8E4M3) {
        return Err(Error::argument(
            op,
            format!(
                "block scales are one byte each, declared U8 or f8e4m3, found {}",
                abi::name(view.dtype)
            ),
        ));
    }
    view.require_row(op, view.dtype, columns)
}

/// A dense product over NVFP4 operands.
///
/// The packed operands are exact and the contraction accumulates in FP32; the one rounding is
/// the write of the product, after the multiplication by `alpha`.
pub struct Nvfp4Gemm;

impl Nvfp4Gemm {
    /// The arrangement of the block scales the packed product reads, the weight's and the
    /// encoded activation's alike.
    pub const SCALE_LAYOUT: ScaleLayout = ScaleLayout::Swizzled128X4;

    /// The arrangement of the packed weight's rows the product reads: the checkpoint's own.
    pub const WEIGHT_VALUES: ValueLayout = ValueLayout::Plain;
}

impl Operator for Nvfp4Gemm {
    const NAME: &'static str = proto::module::operator::NVFP4_GEMM;

    type Args<'a> = GemmArgs;
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A gated stack's rows: logical row `i` of each half reaches the position the reference
    /// states, `2i` or `2i + 1` before the shuffle, then `(r % 4) · 8 + r / 4` inside its
    /// 32-row block.
    #[test]
    fn a_gated_stack_interleaves_its_halves_before_the_shuffle() {
        let rows = 256_u64;
        let layout = ValueLayout::InterleavedShuffled {
            epilogue_tile_m: 128,
        };

        for half in 0..2_u64 {
            for index in 0..rows / 2 {
                let position = 2 * index + half;
                let within = position % 32;
                let stored = (position / 32) * 32 + (within % 4) * 8 + within / 4;
                assert_eq!(
                    layout.destination(half * (rows / 2) + index, rows),
                    stored,
                    "row {index} of half {half} belongs at {stored}"
                );
            }
        }
    }

    /// A fused gated stack's rows: block `b` holds the second half's rows `16b..16b + 16` and
    /// then the first half's, and every arrangement over whole blocks is a permutation.
    #[test]
    fn a_gate_first_stack_leads_each_block_with_the_second_half() {
        let rows = 64_u64;
        assert_eq!(ValueLayout::GateFirst.destination(32, rows), 0);
        assert_eq!(ValueLayout::GateFirst.destination(47, rows), 15);
        assert_eq!(ValueLayout::GateFirst.destination(0, rows), 16);
        assert_eq!(ValueLayout::GateFirst.destination(16, rows), 48);

        for layout in [
            ValueLayout::Plain,
            ValueLayout::GateFirst,
            ValueLayout::Shuffled {
                epilogue_tile_m: 64,
            },
            ValueLayout::InterleavedShuffled {
                epilogue_tile_m: 128,
            },
        ] {
            let mut seen: Vec<u64> = (0..rows).map(|row| layout.destination(row, rows)).collect();
            seen.sort_unstable();
            assert_eq!(seen, (0..rows).collect::<Vec<_>>(), "{layout}");
        }
    }

    #[test]
    fn the_class_is_the_smallest_declared_one_that_holds_the_rows() {
        for (rows, class) in [
            (1, 128),
            (15, 128),
            (128, 128),
            (129, 256),
            (256, 256),
            (257, 1024),
            (1024, 1024),
            (1025, 4096),
            (4096, 4096),
            (4097, 16384),
            (16384, 16384),
        ] {
            assert_eq!(packed_rows(rows).unwrap(), class, "{rows} rows");
        }
        assert_eq!(PACKED_M_CLASSES, [128, 256, 1024, 4096, 16384]);
        let error = packed_rows(16385).unwrap_err().to_string();
        assert!(error.contains("16385"), "{error}");
        assert!(error.contains("16384"), "{error}");
    }

    #[test]
    fn a_scale_matrix_is_the_matrix_it_covers() {
        // One E4M3 scale per sixteen elements, evenly: 4096 elements are 256 blocks a row.
        assert_eq!(ScaleLayout::Linear.columns(4096), 256);
        assert_eq!(
            ScaleLayout::Linear.columns(1),
            1,
            "a partial block has a scale"
        );
        assert_eq!(
            ScaleLayout::Linear.shape(3, 4096),
            [3, 256],
            "the linear layout is the matrix's own"
        );
        // The swizzled layout pads rows to 128 and scale columns to 4.
        assert_eq!(ScaleLayout::Swizzled128X4.shape(3, 4096), [128, 256]);
        assert_eq!(ScaleLayout::Swizzled128X4.shape(129, 64), [256, 4]);
    }
}
