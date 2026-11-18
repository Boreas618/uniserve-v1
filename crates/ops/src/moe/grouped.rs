//! The two grouped expert GEMMs of a sparse layer.
//!
//! Every route of every token is one row of both products; the sort's metadata says which expert
//! owns each tile of rows, so one launch multiplies all experts' weights without grouping the rows
//! physically:
//!
//! ```text
//! gather_gemm (FC1)   hidden [T, H] · weights [E, 2I, H]
//!                     out[M_perm, I] = act(gate rows) · up rows, per row's expert
//! route_gemm  (FC2)   rows [M_perm, I] · weights [E, H, I]
//!                     out[M_perm, H], row p the product of permuted row p, unweighted
//!                     (route k of token t at row expanded_to_permuted[t · top + k])
//! ```
//!
//! Each expert's FC1 weight holds its `I` up rows followed by its `I` gate rows (Hugging Face stores
//! gate then up; the stacked `up_gate` stores up then gate), and the gated
//! product is `act(gate) · up` with the activation the call names.
//!
//! A row of FC1 or FC2 is a dot product of length `H` or `I` accumulated in FP32 and rounded once
//! into the output. The encoded forms (`gather_gemm_nvfp4`, `route_gemm_nvfp4`) read packed E2M1
//! operands with E4M3 block scales, whose decoding is exact, so their reduction is the dense
//! form's.

use crate::Operator;
use crate::activation::Activation;
use crate::fp4::{ScaleLayout, ValueLayout};
use crate::operand::Operand;

use super::{CLUSTER, TILE};

/// The arguments of one FC1 launch.
#[derive(Clone, crate::Args)]
pub struct GatherGemmArgs {
    /// `[tokens, hidden]` hidden states, row-major.
    pub hidden: Operand,
    /// `[experts, 2 · intermediate, hidden]` expert weights.
    pub weights: Operand,
    /// `[tokens, top]` u32 route ids — the source of the expanded route count.
    pub ids: Operand,
    /// `[tokens, top]` u32: the permuted row of each `(token, route)` pair, as `moe_sort` writes it
    /// (the same map `moe_unpermute` reads). It is the consumer's lookup, not this product's: the
    /// product writes row `p` of `out` at the sort's permuted row `p`, so the map is what lets the
    /// reader find a route afterwards.
    pub expanded_to_permuted: Operand,
    /// `[max_tiles]` u32 expert of each tile.
    pub tile_to_expert: Operand,
    /// `[max_tiles]` u32 live rows of each tile.
    pub tile_to_limit: Operand,
    /// `[max_permuted_rows]` u32 expanded route of each permuted row.
    pub permuted_to_expanded: Operand,
    /// `[1]` u32 live tiles.
    pub num_non_exiting_tiles: Operand,
    /// `[max_permuted_rows, intermediate]` gated products, written.
    #[written]
    pub out: Operand,
    /// The gated activation: `silu` or `gelu_tanh`.
    pub activation: Activation,
}

/// The first matrix of a routed expert.
pub struct GatherGemm;

impl Operator for GatherGemm {
    const NAME: &'static str = proto::module::operator::GATHER_GEMM;

    type Args<'a> = GatherGemmArgs;
}

/// The arguments of one FC2 launch.
#[derive(Clone, crate::Args)]
pub struct RouteGemmArgs {
    /// `[max_permuted_rows, intermediate]` FC1's gated products.
    pub rows: Operand,
    /// `[experts, hidden, intermediate]` expert weights.
    pub weights: Operand,
    /// `[tokens, top]` u32 route ids.
    pub ids: Operand,
    /// `[max_tiles]` u32 expert of each tile.
    pub tile_to_expert: Operand,
    /// `[max_tiles]` u32 live rows of each tile.
    pub tile_to_limit: Operand,
    /// `[max_permuted_rows]` u32 expanded route of each permuted row.
    pub permuted_to_expanded: Operand,
    /// `[1]` u32 live tiles.
    pub num_non_exiting_tiles: Operand,
    /// `[max_permuted_rows, hidden]` every permuted row's expert product, written unweighted: row
    /// `p` of `out` is the product of the sort's permuted row `p`.
    #[written]
    pub out: Operand,
}

/// The second matrix of a routed expert.
pub struct RouteGemm;

impl Operator for RouteGemm {
    const NAME: &'static str = proto::module::operator::ROUTE_GEMM;

    type Args<'a> = RouteGemmArgs;
}

/// The block-scale layout both routed NVFP4 products read their weights' scales in.
///
/// The kernels are compiled for this layout of the weight operand (trtllm-gen's `mSfLayoutA`),
/// while the tokens' layout is each product's `TOKEN_SCALES`; a caller transforms every
/// checkpoint's weight scales into this layout before it binds them.
pub const WEIGHT_SCALE_LAYOUT: ScaleLayout = ScaleLayout::Swizzled128X4;

/// The expert width both encoded products compute over for `intermediate` columns of a
/// checkpoint's experts: padded to whole MMA row tiles of the gated product, whose stack holds
/// `2 · intermediate` rows, and to whole swizzled scale atoms of the second product's
/// contraction. A loader pads a rank's share of the experts to this width with zero codes and
/// zero scales, which contribute nothing.
pub const fn packed_width(intermediate: u32) -> u32 {
    let rows = TILE.0 / 2;
    let atoms = crate::fp4::SWIZZLE_COLUMNS as u32 * crate::fp4::BLOCK_ELEMENTS;

    // The least common multiple of the two granules, both powers of two.
    let (mut a, mut b) = (rows, atoms);
    while b != 0 {
        (a, b) = (b, a % b);
    }
    intermediate.next_multiple_of(rows / a * atoms)
}

/// The workspace an encoded product of `routes` permuted rows and `width` output columns asks
/// for, in bytes: the kernel's own sizing of its row-maximum planes and tile bars at the products'
/// tile and cluster, each padded to a kibibyte, and its scheduler's counter.
///
/// The size follows from a bucket's worst-case route count, so every replay of a captured bucket
/// takes the same bytes.
fn packed_workspace(routes: u64, width: u64) -> u64 {
    let kibibytes = |bytes: u64| bytes.div_ceil(1024) * 1024;
    let token_tile = u64::from(TILE.0) * u64::from(CLUSTER.0);
    let padded = routes.max(1).div_ceil(token_tile) * token_tile;

    // One FP32 row maximum per 128 elements of the padded tile grid.
    let row_maxima = width * padded / 128 * 4;
    // One half-word of tile bars per (token tile, width tile) pair.
    let bars = (padded / token_tile) * width.div_ceil(u64::from(TILE.1)) / 2 * 4;

    kibibytes(row_maxima) + kibibytes(bars) + 4
}

/// The arguments of one encoded FC1 launch.
#[derive(Clone, crate::Args)]
pub struct GatherGemmNvfp4Args {
    /// `[tokens, hidden/2]` U8: the activations, encoded — two E2M1 codes a byte along the
    /// contraction, exactly what `nvfp4_quantize` produces. **Token-major**: the product gathers its
    /// rows itself, through the route map the tile maps and `permuted_to_token` describe. A
    /// route-major buffer here would be read as tokens and gathered a second time.
    pub hidden: Operand,
    /// `[tokens, hidden/16]` the activations' block scales, one per sixteen elements of the
    /// contraction, in [`GatherGemmNvfp4::TOKEN_SCALES`].
    pub hidden_scale: Operand,
    /// `[tokens]` f32: the encoder's per-token scale factor, read beside the block scales.
    pub hidden_token_scale: Operand,
    /// `[experts, 2·intermediate, hidden/2]` U8: two E2M1 codes a byte along the contraction, in
    /// [`GatherGemmNvfp4::WEIGHT_VALUES`].
    pub weights: Operand,
    /// `[experts, ...]` the block scales in [`WEIGHT_SCALE_LAYOUT`], one per sixteen elements, of
    /// the checkpoint's own one-byte type.
    pub scales: Operand,
    /// `[2, experts]` f32, contiguous: each expert's tensor scales, one **per projection** in the
    /// fused reading order — row 0 is the value half (up), row 1 the gate half. The product reads
    /// each as its own array of `experts` floats.
    pub global_scale: Operand,
    /// `[tiles]` u32: the expert a tile's rows belong to.
    pub tile_to_expert: Operand,
    /// `[tiles]` u32: the local row limit of that tile.
    pub tile_to_limit: Operand,
    /// `[routes]` u32: the token row each permuted row gathers, `-1` on a tile's padding.
    pub permuted_to_token: Operand,
    /// `[1]` u32: the number of tiles that have work.
    pub num_non_exiting_tiles: Operand,
    /// `[1]` u32: the permuted rows of the tiles that have work, as the sort wrote it: what the
    /// product bounds its rows by, read on the device at each replay.
    pub total_padded_tokens: Operand,
    /// `[routes, intermediate]` the gated product.
    #[written]
    pub out: Operand,
    /// `[bytes]` U8: scratch the kernel uses for its own bookkeeping, at least
    /// [`GatherGemmNvfp4::workspace_bytes`]; a shorter one is refused, never grown, since a step
    /// runs inside a captured graph.
    #[written]
    pub workspace: Operand,
    /// Routes per token.
    pub top: u32,
    /// The gated activation: `silu` or `gelu_tanh`.
    pub activation: Activation,
}

/// The routed first matrix over a packed, block-scaled expert stack.
///
/// It is its own operator rather than a variant of [`GatherGemm`]: the weight operand's type
/// changes — packed E2M1 nibbles, the swizzled block scales, one FP32 tensor scale per expert.
pub struct GatherGemmNvfp4;

impl GatherGemmNvfp4 {
    /// The arrangement of the `[up; gate]` stack's packed rows the gated product reads: the two
    /// halves interleaved row by row, then shuffled inside the blocks of one tile
    /// (`mUseShuffledMatrix`).
    pub const WEIGHT_VALUES: ValueLayout = ValueLayout::InterleavedShuffled {
        epilogue_tile_m: TILE.0,
    };

    /// The arrangement of the encoded tokens' block scales the product reads: it gathers the
    /// tokens it routes, in the linear form.
    pub const TOKEN_SCALES: ScaleLayout = ScaleLayout::Linear;

    /// The bytes of workspace a launch of `routes` permuted rows over experts of `intermediate`
    /// gated width takes: the kernel's sizing over the gated product's `2 · intermediate`
    /// output columns.
    pub fn workspace_bytes(intermediate: u32, routes: u64) -> u64 {
        packed_workspace(routes, 2 * u64::from(intermediate))
    }
}

impl Operator for GatherGemmNvfp4 {
    const NAME: &'static str = proto::module::operator::GATHER_GEMM_NVFP4;

    type Args<'a> = GatherGemmNvfp4Args;
}

/// The arguments of one encoded FC2 launch.
#[derive(Clone, crate::Args)]
pub struct RouteGemmNvfp4Args {
    /// `[routes, intermediate/2]` U8: the gated rows, encoded as `nvfp4_quantize` produces them —
    /// two E2M1 codes a byte along the contraction.
    pub hidden: Operand,
    /// The rows' block scales, one per sixteen elements of the contraction, in
    /// [`RouteGemmNvfp4::TOKEN_SCALES`].
    pub hidden_scale: Operand,
    /// `[routes]` f32: the encoder's per-token scale factor, beside the block scales.
    pub hidden_token_scale: Operand,
    /// `[experts, hidden, intermediate/2]` U8: two E2M1 codes a byte along the contraction, in
    /// [`RouteGemmNvfp4::WEIGHT_VALUES`].
    pub weights: Operand,
    /// The block scales in [`WEIGHT_SCALE_LAYOUT`], one per sixteen elements of the contraction
    /// and one row per output row.
    pub scales: Operand,
    /// `[1, experts]` f32: each expert's tensor scale, the checkpoint's own factor the product
    /// multiplies, one packed f32 per expert.
    pub global_scale: Operand,
    /// `[tiles]` u32: the expert a tile's rows belong to.
    pub tile_to_expert: Operand,
    /// `[tiles]` u32: the local row limit of that tile.
    pub tile_to_limit: Operand,
    /// `[routes]` u32: the gathered row of each route.
    pub permuted_to_expanded: Operand,
    /// `[1]` u32: the number of tiles that have work.
    pub num_non_exiting_tiles: Operand,
    /// `[1]` u32: the permuted rows of the tiles that have work, as the sort wrote it: what the
    /// product bounds its rows by, read on the device at each replay.
    pub total_padded_tokens: Operand,
    /// `[routes, hidden]` the contracted rows, one per route: the `top` repeats are combined by
    /// `moe_unpermute`, not here.
    #[written]
    pub out: Operand,
    /// `[bytes]` U8: scratch for the kernel's own bookkeeping, at least
    /// [`RouteGemmNvfp4::workspace_bytes`].
    #[written]
    pub workspace: Operand,
    /// The token rows whose routes were sorted: with `top`, the bound of the tiles the sort can
    /// produce, which the product launches for.
    pub tokens: u32,
    /// Routes per token.
    pub top: u32,
}

/// FC2 of an encoded, block-scaled expert block.
pub struct RouteGemmNvfp4;

impl RouteGemmNvfp4 {
    /// The arrangement of the `down` stack's packed rows the product reads: shuffled inside the
    /// blocks of one tile (`mUseShuffledMatrix`).
    pub const WEIGHT_VALUES: ValueLayout = ValueLayout::Shuffled {
        epilogue_tile_m: TILE.0,
    };

    /// The arrangement of the encoded rows' block scales the product reads.
    pub const TOKEN_SCALES: ScaleLayout = ScaleLayout::Swizzled128X4;

    /// The bytes of workspace a launch of `routes` permuted rows into `hidden` output columns
    /// takes.
    pub fn workspace_bytes(hidden: u32, routes: u64) -> u64 {
        packed_workspace(routes, u64::from(hidden))
    }
}

impl Operator for RouteGemmNvfp4 {
    const NAME: &'static str = proto::module::operator::ROUTE_GEMM_NVFP4;

    type Args<'a> = RouteGemmNvfp4Args;
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A share of 160 columns, a rank's quarter of 640, is computed as 192: three 128-row tiles of
    /// the gated stack and three scale atoms of the second contraction.
    #[test]
    fn a_share_is_padded_to_whole_tiles_and_scale_atoms() {
        assert_eq!(packed_width(160), 192);
        assert_eq!(packed_width(192), 192);
        assert_eq!(packed_width(768), 768);
        assert_eq!(packed_width(1), 64);
    }

    /// The workspaces follow the kernels' arithmetic over a bucket's route count: 15 tokens over
    /// 128 experts are 120 tiles of 128 permuted rows, for which the gated product (1536 columns)
    /// asks 740 356 bytes and the second (2048 columns) 987 140.
    #[test]
    fn a_workspace_is_sized_from_the_route_count() {
        assert_eq!(GatherGemmNvfp4::workspace_bytes(768, 15_360), 740_356);
        assert_eq!(RouteGemmNvfp4::workspace_bytes(2048, 15_360), 987_140);
        assert_eq!(GatherGemmNvfp4::workspace_bytes(768, 8), 7_172);
        assert_eq!(RouteGemmNvfp4::workspace_bytes(2048, 8), 9_220);

        // The size grows with the routes and stays far below a fixed floor of mebibytes.
        assert!(
            RouteGemmNvfp4::workspace_bytes(2048, 4096) > RouteGemmNvfp4::workspace_bytes(2048, 8)
        );
        assert!(RouteGemmNvfp4::workspace_bytes(2048, 4096) < 16 << 20);
    }
}
