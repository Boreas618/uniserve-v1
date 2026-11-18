//! Grouping routes by expert: the sort the grouped GEMMs read.
//!
//! `moe_sort` turns `[tokens, top]` route ids into the metadata the two grouped GEMMs consume:
//! which expert each tile of [`super::TILE`]`.0` permuted rows belongs to, how many rows of
//! each tile are live, and the two permutation maps between expanded route rows (`t · top + k`) and
//! permuted rows (expert-grouped). It moves no token data — that is `gather_gemm`'s gather — and it
//! writes indices only, so two implementations agree bit for bit.
//!
//! The sort is a multi-stage histogram/scan/scatter pipeline whose stages are its kernel's
//! business; the buffers are the caller's, sized by [`super::max_tiles`] and
//! [`super::max_permuted_rows`] so they are invariant across a captured graph's replays.
//!
//! A route whose expert lies outside this rank's `[local_offset, local_offset + local_experts)`
//! window is left out: the sort writes `-1` into its entry of [`SortArgs::expanded_to_permuted`] as it
//! counts, so a caller never pre-fills that map and no launch can leave an entry stale, and the
//! expert-parallel exchange carries the route to the rank that owns it.
//!
//! Two paddings are one word and they are two subjects. A **token** row the batch does not fill is a
//! row of the batch's extent that has no route; a **permuted** row past an expert's last live one is
//! padding inside a tile group, which [`SortArgs::total_padded_tokens`] counts. Neither count answers the
//! other's question, and a page that reads one as the other is the shape of defect this crate keeps
//! removing.

use crate::Operator;
use crate::operand::Operand;

/// The arguments of one sort.
#[derive(Clone, crate::Args)]
pub struct SortArgs {
    /// `[tokens, top]` u32 route ids.
    pub ids: Operand,
    /// `[tokens, top]` route weights, F32, BF16 or F16: accepted and not read.
    pub scales: Operand,
    /// `[max_tiles]` u32: the expert each tile belongs to.
    #[written]
    pub tile_to_expert: Operand,
    /// `[max_tiles]` u32: the permuted row one past each tile's last live row.
    #[written]
    pub tile_to_limit: Operand,
    /// `[tokens, top]` u32: permuted row of each expanded route, and `-1` for a route this rank does
    /// not hold, which the sort writes. The buffer needs no initial value.
    ///
    /// `-1` means one thing here and only one: **this rank does not hold the route**. A *token* row a
    /// bucket holds but the batch does not fill is a different subject - a row that is not live has no
    /// route for any rank to own - and its routes are written `-2` ([`SortArgs::live_tokens`]).
    #[written]
    pub expanded_to_permuted: Operand,
    /// `[max_permuted_rows]` u32: expanded route of each permuted row.
    #[written]
    pub permuted_to_expanded: Operand,
    /// `[max_permuted_rows]` u32: the token row each permuted row gathers, and `-1` on a tile's
    /// padding. It is the expanded route over `top`, written beside it, because a product that
    /// gathers its own rows indexes the token-major activations and takes no `top` to divide by.
    #[written]
    pub permuted_to_token: Operand,
    /// `[1]` u32: padded **permuted** rows the GEMMs must cover.
    ///
    /// This is the tail of an expert's last tile, and it is not the same subject as a token row a batch
    /// does not fill: one is a permuted row inside a tile group, the other is a row of the batch's own
    /// extent. A reader who needs the second cannot read it from this count.
    #[written]
    pub total_padded_tokens: Operand,
    /// `[1]` u32: tiles that hold live rows.
    #[written]
    pub num_non_exiting_tiles: Operand,
    /// `[1]` u32: the token rows **of this batch** that are live, device-resident.
    ///
    /// The subject is the batch's own rows, not the rows a buffer holds: `tokens` may be a bucket
    /// wider than the batch, and on an expert-parallel path it is a count of delivered route rows
    /// from many batches at once. Only the single-rank path, where `tokens` is the batch's row
    /// count, has padding to mark.
    ///
    /// A captured bucket is wider than the batch that fills it, and a row past the batch's extent has
    /// no route: the program writes `-2` into `expanded_to_permuted` for every route of such a
    /// row, which the combine skips because it refuses any negative index. The value lives on the
    /// device rather than in a host scalar because it changes per replay of one captured graph,
    /// and a host value is read once at launch. `None` states no count, which every row live
    /// means here: a deployment that has not been given one behaves exactly as it did before the
    /// operand existed, and the kernel reads a null pointer as "all rows are live".
    ///
    /// It is a launch argument: the count's value changes per replay and changes no dimension,
    /// dtype or tile.
    pub live_tokens: Option<Operand>,
    /// First logical expert this rank holds.
    pub local_offset: u32,
    /// Experts in the router's vocabulary.
    pub experts: u32,
    /// Experts this rank holds, from `local_offset` on.
    pub local_experts: u32,
}

/// Grouping routes by expert.
///
/// Exact: the sort moves integers and compares floats, and moves no value, so two implementations
/// agree bit for bit and any difference is a defect rather than a rounding.
pub struct MoeSort;

impl Operator for MoeSort {
    const NAME: &'static str = proto::module::operator::MOE_SORT;

    type Args<'a> = SortArgs;
}

#[cfg(test)]
mod tests {
    /// The buffer bounds follow the worst routing distribution, not one batch: every expert with a
    /// single route plus one expert with the rest.
    #[test]
    fn buffer_bounds_cover_every_routing() {
        // 2 tokens, top 2 = 4 routes; 4 local experts, so each expert can hold one route.
        assert_eq!(super::super::max_tiles(2, 2, 4, 128), 4);
        // 1024 tokens, top 8 = 8192 routes over 128 experts at 128 rows per tile: one full expert
        // set (128 tiles of 64 rows) is the floor, the bound is (8192 + 127·128)/128 = 191.
        assert_eq!(super::super::max_tiles(1024, 8, 128, 128), 191);
        assert_eq!(
            super::super::max_permuted_rows(1024, 8, 128, 128),
            191 * 128
        );
    }
}
