//! Weight-only products: a 16-bit activation times a weight stored encoded, the weight decoded
//! tile by tile inside the product.
//!
//! A weight-only export keeps its activations in their own 16-bit type and encodes only the
//! weights, so no operator encodes an activation and the product reads the activation as it is:
//!
//! ```text
//! dequant_gemm         out[m, n] = Σ_k x[m, k] · decode(w)[n, k]  (+ bias[n])
//! gather_dequant_gemm  out[p, i] = act(gate_e · x[token(p)]) · (up_e · x[token(p)])
//! route_dequant_gemm   out[p, h] = down_e · rows[p]
//! ```
//!
//! The grouped forms are the routed experts' two products over the expert sort's maps, as
//! [`crate::moe::grouped`] states them for dense stacks, with each expert's matrices encoded.
//!
//! Two encodings ([`Packing`]) are decoded:
//!
//! - **NVFP4** (ModelOpt's `W4A16_NVFP4`): two E2M1 codes a byte along the contraction, one E4M3
//!   scale per sixteen elements in the checkpoint's linear layout, and one FP32 tensor scale per
//!   matrix: `decode(w) = code · block_scale · tensor_scale`.
//! - **FP8 blocks** (ModelOpt's `FP8_PB_WO`): E4M3 codes and one FP32 scale per block of `rows`
//!   by `columns` elements: `decode(w)[n, k] = code · scale[n / rows, k / columns]`.
//!
//! A code times its block scale is exact in BF16 and FP16, so the product's only roundings are
//! its FP32 accumulation and the one write into the output type: the result is the dense
//! product of the decoded matrix to that accumulation's order.

use crate::Op;
use crate::activation::Activation;
use crate::operand::Operand;

/// How a weight-only matrix is encoded.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub enum Packing {
    /// Packed E2M1 codes, E4M3 scales per sixteen elements in the linear layout, and an FP32
    /// tensor scale.
    Nvfp4,
    /// E4M3 codes and an FP32 scale per block of `rows` output channels by `columns` elements
    /// of the contraction, the scales row-major `[cdiv(n, rows), cdiv(k, columns)]`.
    Fp8Blocks {
        /// Output channels one scale covers.
        rows: u32,
        /// Contraction elements one scale covers.
        columns: u32,
    },
}

impl Packing {
    /// The name the kernels' packing parameter takes.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Nvfp4 => "nvfp4",
            Self::Fp8Blocks { .. } => "fp8_blocks",
        }
    }
}

/// The arguments of `dequant_gemm`.
#[derive(Clone, crate::Args)]
pub struct DequantGemmArgs {
    /// `[m, k]` BF16 or FP16, unit-strided per row, rows any stride apart: the activation.
    pub input: Operand,
    /// The encoded weight, `[n, k / 2]` U8 for NVFP4 and `[n, k]` E4M3 for FP8 blocks,
    /// contiguous.
    pub values: Operand,
    /// The weight's scales: `[n, k / 16]` one-byte E4M3 (or the same bytes labelled U8) for
    /// NVFP4, `[cdiv(n, rows), cdiv(k, columns)]` F32 for FP8 blocks; contiguous.
    pub scales: Operand,
    /// `[1]` F32: an NVFP4 matrix's tensor scale, which multiplies the FP32 sum; absent for FP8
    /// blocks.
    pub tensor_scale: Option<Operand>,
    /// `[n]` in the output type: added to every row when present.
    pub bias: Option<Operand>,
    /// `[m, n]` in the activation's type, contiguous: receives the product.
    #[written]
    pub out: Operand,
    /// The weight's encoding.
    pub packing: Packing,
}

/// The weight-only dense product; see the module documentation.
pub struct DequantGemm;

impl Op for DequantGemm {
    const NAME: &'static str = proto::module::operator::DEQUANT_GEMM;

    type Args<'a> = DequantGemmArgs;
}

/// The arguments of `gather_dequant_gemm`, the routed experts' first product over an encoded
/// `[up; gate]` stack.
#[derive(Clone, crate::Args)]
pub struct GatherDequantGemmArgs {
    /// `[tokens, hidden]` BF16 or FP16, unit-strided per row: the token rows, which the product
    /// gathers itself through `permuted_to_token`.
    pub hidden: Operand,
    /// The stack's encoded values, `[experts, 2 · width, hidden / 2]` U8 for NVFP4 and
    /// `[experts, 2 · width, hidden]` E4M3 for FP8 blocks: each expert's up rows, then its gate
    /// rows.
    pub values: Operand,
    /// The stack's scales, one expert's after another's in the layout [`DequantGemmArgs::scales`]
    /// states for one matrix of `2 · width` rows.
    pub scales: Operand,
    /// `[2, experts]` F32: each NVFP4 expert's tensor scale of its up rows (row 0) and its gate
    /// rows (row 1); absent for FP8 blocks.
    pub tensor_scales: Option<Operand>,
    /// `[tiles]` u32: the stack's expert each tile's rows belong to.
    pub tile_to_expert: Operand,
    /// `[tiles]` u32: the permuted row each tile's live rows end at.
    pub tile_to_limit: Operand,
    /// `[permuted rows]` u32: the token row each permuted row gathers, `u32::MAX` on padding.
    pub permuted_to_token: Operand,
    /// `[1]` u32: the tiles that have work.
    pub num_non_exiting_tiles: Operand,
    /// `[permuted rows, width]` in the token rows' type: the gated products, live rows written.
    #[written]
    pub out: Operand,
    /// The gated activation: `silu` or `gelu_tanh`.
    pub activation: Activation,
    /// The stack's encoding.
    pub packing: Packing,
}

/// The routed experts' first product over an encoded stack; see the module documentation.
pub struct GatherDequantGemm;

impl Op for GatherDequantGemm {
    const NAME: &'static str = proto::module::operator::GATHER_DEQUANT_GEMM;

    type Args<'a> = GatherDequantGemmArgs;
}

/// The arguments of `route_dequant_gemm`, the routed experts' second product over an encoded
/// `down` stack.
#[derive(Clone, crate::Args)]
pub struct RouteDequantGemmArgs {
    /// `[permuted rows, width]` BF16 or FP16, contiguous: the first product's gated rows.
    pub rows: Operand,
    /// The stack's encoded values, `[experts, hidden, width / 2]` U8 for NVFP4 and
    /// `[experts, hidden, width]` E4M3 for FP8 blocks.
    pub values: Operand,
    /// The stack's scales, one expert's after another's, as [`DequantGemmArgs::scales`] states
    /// them for one matrix of `hidden` rows.
    pub scales: Operand,
    /// `[1, experts]` F32: each NVFP4 expert's tensor scale; absent for FP8 blocks.
    pub tensor_scales: Option<Operand>,
    /// `[tiles]` u32: the stack's expert each tile's rows belong to.
    pub tile_to_expert: Operand,
    /// `[tiles]` u32: the permuted row each tile's live rows end at.
    pub tile_to_limit: Operand,
    /// `[1]` u32: the tiles that have work.
    pub num_non_exiting_tiles: Operand,
    /// `[permuted rows, hidden]` in the rows' type: each live row's expert product, unweighted.
    #[written]
    pub out: Operand,
    /// The token rows whose routes were sorted: the bucket's extent the program's tile follows.
    pub tokens: u32,
    /// The stack's encoding.
    pub packing: Packing,
}

/// The routed experts' second product over an encoded stack; see the module documentation.
pub struct RouteDequantGemm;

impl Op for RouteDequantGemm {
    const NAME: &'static str = proto::module::operator::ROUTE_DEQUANT_GEMM;

    type Args<'a> = RouteDequantGemmArgs;
}
