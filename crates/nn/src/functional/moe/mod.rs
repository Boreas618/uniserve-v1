//! Mixture-of-experts operators: routing, permutation, grouped/routed products, and exchange.

mod gemm;
mod helpers;
mod routing;

pub use gemm::{
    gather_dequant_gemm, gather_gemm, gather_gemm_nvfp4, route_dequant_gemm, route_gemm,
    route_gemm_nvfp4,
};
pub use helpers::{
    EXPANDED_TO_PERMUTED, NUM_NON_EXITING_TILES, PERMUTED_TO_EXPANDED, PERMUTED_TO_TOKEN,
    SORT_MAPS, TILE_TO_EXPERT, TILE_TO_LIMIT, TOTAL_PADDED_TOKENS,
};
pub use routing::{
    expert_combine, expert_dispatch, expert_exchange_fused, moe_sort, moe_unpermute,
    sigmoid_gated_add_, topk_softmax,
};
