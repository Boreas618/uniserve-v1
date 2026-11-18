//! The kernel of `moe_sort`: TensorRT-LLM's routing pipeline, a native module.
//!
//! It follows TRT-LLM's own routing pipeline (`RoutingKernel.cuh`, the histogram and offsets
//! kernels and `routingMainKernel`'s block path) with the same outputs and the same ordering:
//! permuted rows of one expert in ascending expanded-route order. Every extent is a launch value,
//! so one module serves every sort; one block's shared memory holds 18 counters per local expert,
//! and the module refuses a window whose counters outgrow it (`routing.cu`).

use std::ffi::{c_char, c_void};

use ops::abi::{self, MESSAGE};
use ops::compute::{self, Arg, File, Source};
use ops::moe::sort::{MoeSort, SortArgs};
use ops::moe::{TILE, max_permuted_rows, max_tiles};
use ops::{Error, Kernel, LaunchGrid, NativeCall, Operator, Registry, Result};
use tensor::DType;

use super::{address, require_u32_vector, to_i64};

/// `moe_sort`'s module: its C entry, the routing pipeline and the build module that links them.
const ROUTING: Source = Source::Cuda {
    files: &[
        File {
            path: "build.py",
            text: include_str!("build.py"),
        },
        File {
            path: "entry.cpp",
            text: include_str!("entry.cpp"),
        },
        File {
            path: "routing.cu",
            text: include_str!("routing.cu"),
        },
    ],
    module: "build",
};

pub(crate) fn register(registry: &mut Registry) {
    registry.kernel::<MoeSort, _>(crate::PACKAGE, "", RoutingTrtllm);
}

/// The call structure the module's entry receives, declared to it as `uniserve_moe_sort_call`
/// (`uniserve_moe_sort.h`, generated with its layout asserted: `headers`).
///
/// The tile and permutation semantics follow TensorRT-LLM's routing pipeline: the outputs are the
/// tile metadata the grouped GEMMs read and the three permutation maps.
#[repr(C)]
#[derive(abi::Layout)]
pub(crate) struct Call {
    /// `[tokens, top]` i32 route ids: the router's experts, in the whole vocabulary.
    pub(crate) ids: *const i32,
    /// `[tokens, top]` route weights in `scales_dtype`, accepted and not read: the sort writes
    /// indices alone.
    pub(crate) scales: *const c_void,
    /// `[max_tiles]`: the expert of a tile.
    pub(crate) tile_to_expert: *mut i32,
    /// `[max_tiles]`: the permuted row a tile's live rows end at, counted from the routing's first
    /// permuted row (TensorRT-LLM's `mPtrCtaIdxXyToMnLimit`).
    pub(crate) tile_to_limit: *mut i32,
    /// `[tokens, top]`: each route's permuted row, -1 for a route this rank does not hold.
    pub(crate) expanded_to_permuted: *mut i32,
    /// `[max_permuted_rows]`: each permuted row's route.
    pub(crate) permuted_to_expanded: *mut i32,
    /// `[1]`: the padded permuted rows.
    pub(crate) total_padded_tokens: *mut i32,
    /// `[1]`: the tiles that hold live rows.
    pub(crate) num_non_exiting_tiles: *mut i32,
    pub(crate) tokens: i64,
    pub(crate) top: i64,
    pub(crate) experts: i64,
    pub(crate) local_experts: i64,
    pub(crate) local_offset: i64,
    pub(crate) tile_tokens: i64,
    pub(crate) scales_dtype: i64,
    /// The entry's message on a nonzero return.
    pub(crate) error: [c_char; MESSAGE],
    /// `[1]` the device count of live tokens, or null for all `tokens`.
    pub(crate) live_tokens: *const i32,
    /// `[max_permuted_rows]`: the token row a permuted row gathers, -1 on a tile's padding
    /// (TensorRT-LLM's `mPtrPermutedIdxToTokenIdx`).
    pub(crate) permuted_to_token: *mut i32,
}

impl NativeCall for Call {
    fn message(&self) -> Option<&str> {
        abi::message(&self.error)
    }
}

/// `moe_sort` on TensorRT-LLM's routing pipeline.
struct RoutingTrtllm;

impl Kernel<MoeSort> for RoutingTrtllm {
    fn launch(&self, args: SortArgs) -> Result<()> {
        const NAME: &str = MoeSort::NAME;

        let tokens = args.ids.rows();
        let top = args.ids.last();
        let experts = u64::from(args.experts);
        let local = u64::from(args.local_experts);
        let tile = u64::from(TILE.0);
        let tiles = max_tiles(tokens, top, local, tile);
        let permuted = max_permuted_rows(tokens, top, local, tile);

        args.ids.require_shape(NAME, &[tokens, top])?;
        args.scales.require_shape(NAME, &[tokens, top])?;
        if args.ids.dtype != DType::U32 {
            return Err(Error::argument(
                NAME,
                format!(
                    "expected u32 route ids, found {}",
                    abi::name(args.ids.dtype)
                ),
            ));
        }
        if !matches!(args.scales.dtype, DType::F32 | DType::BF16 | DType::F16) {
            return Err(Error::Unsupported {
                operation: NAME,
                reason: format!(
                    "{} route weights are not a sort weight",
                    abi::name(args.scales.dtype)
                ),
            });
        }
        for view in [&args.tile_to_expert, &args.tile_to_limit] {
            view.require_shape(NAME, &[tiles])?;
            require_u32_vector(NAME, view)?;
        }
        args.expanded_to_permuted
            .require_shape(NAME, &[tokens, top])?;
        args.permuted_to_expanded.require_shape(NAME, &[permuted])?;
        args.permuted_to_token.require_shape(NAME, &[permuted])?;
        args.total_padded_tokens.require_shape(NAME, &[1])?;
        args.num_non_exiting_tiles.require_shape(NAME, &[1])?;
        for view in [
            &args.expanded_to_permuted,
            &args.permuted_to_expanded,
            &args.permuted_to_token,
            &args.total_padded_tokens,
            &args.num_non_exiting_tiles,
        ] {
            require_u32_vector(NAME, view)?;
        }
        if let Some(live_tokens) = &args.live_tokens {
            live_tokens.require_shape(NAME, &[1])?;
            live_tokens.require_row(NAME, DType::U32, 1)?;
        }
        if local == 0 || u64::from(args.local_offset) + local > experts {
            return Err(Error::argument(
                NAME,
                format!(
                    "rank window {} + {local} exceeds {experts} experts",
                    args.local_offset
                ),
            ));
        }

        let module = compute::module(&ROUTING, &[])?;
        let mut call = Call {
            ids: address(&args.ids),
            scales: address(&args.scales),
            tile_to_expert: address::<i32>(&args.tile_to_expert).cast_mut(),
            tile_to_limit: address::<i32>(&args.tile_to_limit).cast_mut(),
            expanded_to_permuted: address::<i32>(&args.expanded_to_permuted).cast_mut(),
            permuted_to_expanded: address::<i32>(&args.permuted_to_expanded).cast_mut(),
            total_padded_tokens: address::<i32>(&args.total_padded_tokens).cast_mut(),
            num_non_exiting_tiles: address::<i32>(&args.num_non_exiting_tiles).cast_mut(),
            tokens: to_i64(NAME, tokens)?,
            top: to_i64(NAME, top)?,
            experts: to_i64(NAME, experts)?,
            local_experts: to_i64(NAME, local)?,
            local_offset: to_i64(NAME, u64::from(args.local_offset))?,
            tile_tokens: to_i64(NAME, tile)?,
            scales_dtype: abi::code(args.scales.dtype)?,
            error: [0; MESSAGE],
            live_tokens: args.live_tokens.as_ref().map_or(std::ptr::null(), address),
            permuted_to_token: address::<i32>(&args.permuted_to_token).cast_mut(),
        };
        compute::launch(
            &module,
            LaunchGrid::linear(1)?,
            &mut [Arg::Native(&mut call)],
        )
    }
}
