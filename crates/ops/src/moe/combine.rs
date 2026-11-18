//! Combining the routes of each token into its output row.
//!
//! After the two grouped GEMMs the routes sit in rows that each hold one route's expert product
//! unweighted. `moe_unpermute` evaluates
//!
//! ```text
//! out[t] = Σ_{k visible} scales[t, k] · routes[row(t, k)]
//! ```
//!
//! in FP32 and in route order, rounded once to the output dtype; a route the sort left out of this
//! rank carries `-1` in the map and contributes nothing, which is how an expert-parallel rank's
//! partial sum is expressed. The order is fixed, so repeated calls of the same inputs agree bit for
//! bit — the reason the two-stage form is used instead of an atomic add. A token's `top` routed
//! rows are the reduction, rounded once into the output.

use crate::Operator;
use crate::operand::Operand;

/// Which row convention the combine's input buffer is in.
///
/// The two products write different conventions: `route_gemm`'s dense path writes one row per
/// **expanded** route (`token · top + route`), its encoded path writes one row per **permuted**
/// row, and a combine that read the wrong one would index a buffer with numbers that mean
/// something else.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub enum Layout {
    /// One row per permuted row; `expanded_to_permuted` names the row of each `(token, route)`.
    Permuted,
    /// One row per expanded route, in `token · top + route` order; the map is not read.
    Expanded,
}

/// The arguments of one combine.
#[derive(Clone, crate::Args)]
pub struct UnpermuteArgs {
    /// `[rows, hidden]` every route's expert product, in `layout`: permuted (one row per permuted
    /// row, found through `expanded_to_permuted`) or expanded (`token · top + route`).
    pub routes: Operand,
    /// `[tokens, top]` u32: the permuted row of each `(token, route)` pair, `-1` when absent.
    pub expanded_to_permuted: Operand,
    /// `[tokens, top]` route weights.
    pub scales: Operand,
    /// `[tokens, hidden]` combined rows, written.
    #[written]
    pub out: Operand,
    /// The row convention `routes` is in.
    pub layout: Layout,
}

/// Combining the routes of each token.
pub struct MoeUnpermute;

impl Operator for MoeUnpermute {
    const NAME: &'static str = proto::module::operator::MOE_UNPERMUTE;

    type Args<'a> = UnpermuteArgs;
}
