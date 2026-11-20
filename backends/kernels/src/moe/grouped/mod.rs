//! The kernels of the grouped expert products: `gather_gemm` and `route_gemm` on CuTe DSL (BF16 or
//! FP16 rows and weights, the element type compiled in), and
//! their encoded forms `gather_gemm_nvfp4` and `route_gemm_nvfp4` on trtllm-gen.
//!
//! Each is a native module behind a C entry that takes the kernel's call structure. The dense
//! products are FlashInfer-derived CuTe DSL grouped GEMMs (`uniserve_kernels.grouped_gemm`) whose
//! tile, cluster, top-k expansion and gated activation are compiled in; their persistent grid is
//! bounded by the multiprocessors of the device the launch runs on, a launch value the call
//! carries, so the entry asks the runtime nothing while the stream captures. The encoded products
//! are trtllm-gen's routed batched GEMMs compiled against the pinned `trtllm-gen-bmm` artifact for
//! one problem size, with the artifact's cubins the build selects published beside the module and
//! read by its load entry.

use std::ffi::{c_char, c_void};

use ops::abi::{self, MESSAGE};
use ops::activation::Activation;
use ops::compute::{self, Arg, File, Source, Value};
use ops::fp4::{BLOCK_ELEMENTS, require_byte_scale};
use ops::moe::grouped::{
    GatherGemm, GatherGemmArgs, GatherGemmNvfp4, GatherGemmNvfp4Args, RouteGemm, RouteGemmArgs,
    RouteGemmNvfp4, RouteGemmNvfp4Args,
};
use ops::moe::{CLUSTER, TILE};
use ops::{Error, Kernel, LaunchGrid, NativeCall, Op, Operand, Registry, Result};
use tensor::DType;

use super::{address, require_u32_vector, to_i64};

/// `gather_gemm`'s CuTe DSL program: the kernel, its C entry and the build module.
const GATHER: Source = Source::CuteDsl {
    files: &[
        File {
            path: "build.py",
            text: include_str!("gather_gemm/build.py"),
        },
        File {
            path: "entry.cpp",
            text: include_str!("gather_gemm/entry.cpp"),
        },
        File {
            path: "gather_gemm.py",
            text: include_str!("gather_gemm/gather_gemm.py"),
        },
    ],
    module: "build",
};

/// `route_gemm`'s CuTe DSL program: the kernel, its C entry and the build module.
const ROUTE: Source = Source::CuteDsl {
    files: &[
        File {
            path: "build.py",
            text: include_str!("route_gemm/build.py"),
        },
        File {
            path: "entry.cpp",
            text: include_str!("route_gemm/entry.cpp"),
        },
        File {
            path: "route_gemm.py",
            text: include_str!("route_gemm/route_gemm.py"),
        },
    ],
    module: "build",
};

/// `gather_gemm_nvfp4`'s module: its C entry and the build module that compiles it with
/// trtllm-gen's routed batched GEMM.
const GATHER_NVFP4: Source = Source::Cuda {
    files: &[
        File {
            path: "build.py",
            text: include_str!("gather_gemm_nvfp4/build.py"),
        },
        File {
            path: "entry.cu",
            text: include_str!("gather_gemm_nvfp4/entry.cu"),
        },
    ],
    module: "build",
};

/// `route_gemm_nvfp4`'s module: its C entry and the build module that compiles it with
/// trtllm-gen's routed batched GEMM.
const ROUTE_NVFP4: Source = Source::Cuda {
    files: &[
        File {
            path: "build.py",
            text: include_str!("route_gemm_nvfp4/build.py"),
        },
        File {
            path: "entry.cu",
            text: include_str!("route_gemm_nvfp4/entry.cu"),
        },
    ],
    module: "build",
};

/// The compile-time name of the dense products' element type: BF16 or FP16, the two the CuTe DSL
/// programs are compiled for.
fn half(operator: &'static str, dtype: DType) -> Result<&'static str> {
    match dtype {
        DType::BF16 => Ok("bf16"),
        DType::F16 => Ok("f16"),
        other => Err(Error::argument(
            operator,
            format!(
                "{} rows; the grouped products read BF16 or FP16",
                abi::name(other)
            ),
        )),
    }
}

pub(crate) fn register(registry: &mut Registry) {
    registry.kernel::<GatherGemm, _>(crate::PACKAGE, "", GatherCuteDsl);
    registry.kernel::<RouteGemm, _>(crate::PACKAGE, "", RouteCuteDsl);
    registry.kernel::<GatherGemmNvfp4, _>(crate::PACKAGE, "", GatherNvfp4Trtllm);
    registry.kernel::<RouteGemmNvfp4, _>(crate::PACKAGE, "", RouteNvfp4Trtllm);
}

/// The call structure `gather_gemm`'s entry receives, declared to it as `uniserve_gather_call`
/// (`uniserve_gather_gemm.h`, generated with its layout asserted: `headers`).
#[repr(C)]
#[derive(abi::Layout)]
pub(crate) struct GatherCall {
    pub(crate) hidden: *const c_void,
    pub(crate) weights: *const c_void,
    pub(crate) out: *mut c_void,
    pub(crate) tile_to_expert: *const i32,
    pub(crate) tile_to_limit: *const i32,
    pub(crate) permuted_to_expanded: *const i32,
    pub(crate) num_non_exiting_tiles: *const i32,
    pub(crate) tokens: i64,
    pub(crate) permuted_rows: i64,
    pub(crate) width: i64,
    pub(crate) hidden_size: i64,
    pub(crate) experts: i64,
    pub(crate) top: i64,
    pub(crate) dtype: i64,
    /// The multiprocessors of the device the launch runs on: the bound of the persistent grid,
    /// which keeps at most one CTA on each.
    pub(crate) multiprocessors: i64,
    /// The entry's message on a nonzero return.
    pub(crate) error: [c_char; MESSAGE],
}

impl NativeCall for GatherCall {
    fn message(&self) -> Option<&str> {
        abi::message(&self.error)
    }
}

/// The call structure `route_gemm`'s entry receives, declared to it as `uniserve_route_call`
/// (`uniserve_route_gemm.h`, generated with its layout asserted: `headers`).
#[repr(C)]
#[derive(abi::Layout)]
pub(crate) struct RouteCall {
    pub(crate) rows: *const c_void,
    pub(crate) weights: *const c_void,
    pub(crate) out: *mut c_void,
    pub(crate) tile_to_expert: *const i32,
    pub(crate) tile_to_limit: *const i32,
    pub(crate) permuted_to_expanded: *const i32,
    pub(crate) num_non_exiting_tiles: *const i32,
    pub(crate) permuted_rows: i64,
    pub(crate) width: i64,
    pub(crate) intermediate: i64,
    pub(crate) experts: i64,
    pub(crate) dtype: i64,
    /// The multiprocessors of the device the launch runs on: the bound of the persistent grid,
    /// which keeps at most one CTA on each.
    pub(crate) multiprocessors: i64,
    /// The entry's message on a nonzero return.
    pub(crate) error: [c_char; MESSAGE],
}

impl NativeCall for RouteCall {
    fn message(&self) -> Option<&str> {
        abi::message(&self.error)
    }
}

/// One encoded FC1 launch, as the trtllm-gen batched-GEMM entry reads it, declared to it as
/// `uniserve_gather_gemm_nvfp4_call` (`uniserve_gather_gemm_nvfp4.h`, generated with its layout
/// asserted: `headers`).
///
/// The choices compiled into the module — the tile and the cluster — travel as well, since the
/// entry checks the call against the module it was built as and refuses a mismatch by name.
#[repr(C)]
#[derive(abi::Layout)]
pub(crate) struct GatherNvfp4Call {
    /// `[tokens, hidden/2]` U8: the activations, two E2M1 codes a byte, token-major.
    pub(crate) hidden: *const c_void,
    /// The activations' block scales.
    pub(crate) hidden_scale: *const c_void,
    /// `[tokens]` f32: the encoder's per-token scale factor.
    pub(crate) hidden_token_scale: *const c_void,
    /// `[experts, 2·intermediate, hidden/2]` U8: two E2M1 codes a byte.
    pub(crate) weights: *const c_void,
    /// The block scales, one per sixteen elements of the contraction.
    pub(crate) scales: *const c_void,
    /// `[experts]` f32: the experts' tensor scales for the value (up) projection.
    pub(crate) global_scale: *const c_void,
    /// `[experts]` f32: the same for the gate projection.
    pub(crate) global_scale_gate: *const c_void,
    /// `[tiles]` u32: the expert a tile's rows belong to.
    pub(crate) tile_to_expert: *const i32,
    /// `[tiles]` u32: the local row limit of that tile.
    pub(crate) tile_to_limit: *const i32,
    /// `[routes]` u32: the gathered row of each route.
    pub(crate) permuted_to_token: *const i32,
    /// `[1]` u32: the number of tiles that have work.
    pub(crate) num_non_exiting_tiles: *const i32,
    /// `[1]` u32: the permuted rows of the tiles that have work, the product's bound on its rows.
    pub(crate) total_padded_tokens: *const i32,
    /// `[routes, intermediate]`: the gated product.
    pub(crate) out: *mut c_void,
    /// The scratch the kernel uses; the entry refuses a short one.
    pub(crate) workspace: *mut c_void,
    /// Bytes of `workspace`.
    pub(crate) workspace_bytes: i64,
    /// Rows of the activations: the token count.
    pub(crate) tokens: i64,
    /// Rows of the gated product: the permuted row count, padded to whole tiles.
    pub(crate) routes: i64,
    /// The contraction length.
    pub(crate) hidden_size: i64,
    /// The expert width of one half of the gated product.
    pub(crate) intermediate: i64,
    /// Experts the weight stack holds.
    pub(crate) experts: i64,
    /// Routes per token.
    pub(crate) top: i64,
    /// The compiled MMA tile, rows by columns.
    pub(crate) tile_m: i64,
    pub(crate) tile_n: i64,
    /// The compiled cluster, rows by columns.
    pub(crate) cluster_m: i64,
    pub(crate) cluster_n: i64,
    /// The element type of the output, as `abi::code` numbers it.
    pub(crate) dtype: i64,
    /// A NUL-terminated refusal, when the entry returns nonzero.
    pub(crate) error: [c_char; MESSAGE],
}

impl NativeCall for GatherNvfp4Call {
    fn message(&self) -> Option<&str> {
        abi::message(&self.error)
    }
}

/// One encoded FC2 launch, as the trtllm-gen batched-GEMM entry reads it, declared to it as
/// `uniserve_route_gemm_nvfp4_call` (`uniserve_route_gemm_nvfp4.h`, generated with its layout
/// asserted: `headers`).
#[repr(C)]
#[derive(abi::Layout)]
pub(crate) struct RouteNvfp4Call {
    /// `[routes, intermediate/2]` U8: the gated rows FC1 produced, encoded.
    pub(crate) hidden: *const c_void,
    /// The rows' block scales.
    pub(crate) hidden_scale: *const c_void,
    /// `[routes]` f32: the encoder's per-token scale factor.
    pub(crate) hidden_token_scale: *const c_void,
    /// `[experts, hidden, intermediate/2]` U8: two E2M1 codes a byte.
    pub(crate) weights: *const c_void,
    /// The block scales, one per sixteen elements of the contraction.
    pub(crate) scales: *const c_void,
    /// `[experts, 1]` f32: each expert's tensor scale, as the checkpoint states it — a factor the
    /// product multiplies, not its reciprocal.
    pub(crate) global_scale: *const c_void,
    /// `[tiles]` u32: the expert a tile's rows belong to.
    pub(crate) tile_to_expert: *const i32,
    /// `[tiles]` u32: the local row limit of that tile.
    pub(crate) tile_to_limit: *const i32,
    /// `[routes]` u32: the gathered row of each route.
    pub(crate) permuted_to_expanded: *const i32,
    /// `[1]` u32: the number of tiles that have work.
    pub(crate) num_non_exiting_tiles: *const i32,
    /// `[1]` u32: the permuted rows of the tiles that have work, the product's bound on its rows.
    pub(crate) total_padded_tokens: *const i32,
    /// `[routes, hidden]`: the contracted rows.
    pub(crate) out: *mut c_void,
    /// The scratch the kernel needs, sized by the caller; the entry refuses a short one and never
    /// grows it.
    pub(crate) workspace: *mut c_void,
    /// Bytes of `workspace`.
    pub(crate) workspace_bytes: i64,
    /// The token rows whose routes were sorted, which bound the tiles the product launches for.
    pub(crate) tokens: i64,
    /// Rows of the gated product and of the output: the padded route count.
    pub(crate) routes: i64,
    /// The output width.
    pub(crate) hidden_size: i64,
    /// The contraction length: one expert's intermediate width.
    pub(crate) intermediate: i64,
    /// Experts the weight stack holds.
    pub(crate) experts: i64,
    /// Routes per token; the artifact's configuration list is indexed by it.
    pub(crate) top: i64,
    /// The compiled MMA tile, rows by columns.
    pub(crate) tile_m: i64,
    pub(crate) tile_n: i64,
    /// The compiled cluster, rows by columns.
    pub(crate) cluster_m: i64,
    pub(crate) cluster_n: i64,
    /// The element type of the output, as `abi::code` numbers it.
    pub(crate) dtype: i64,
    /// A NUL-terminated refusal, when the entry returns nonzero.
    pub(crate) error: [c_char; MESSAGE],
}

impl NativeCall for RouteNvfp4Call {
    fn message(&self) -> Option<&str> {
        abi::message(&self.error)
    }
}

/// The name a build module reads a gated activation by: `silu` or `gelu_tanh`, the two the
/// grouped kernels compile.
fn gate(operator: &'static str, activation: Activation) -> Result<&'static str> {
    match activation {
        Activation::Silu => Ok("silu"),
        Activation::GeluTanh => Ok("gelu_tanh"),
        other => Err(Error::Shape(format!(
            "{operator}: a grouped expert product gates with silu or gelu_tanh, not {other}"
        ))),
    }
}

/// A pair of extents as the list a build module reads.
fn pair((rows, columns): (u32, u32)) -> Value {
    Value::List(vec![i64::from(rows), i64::from(columns)])
}

/// The multiprocessors of the device the launch runs on; zero under a meta context, which
/// launches nothing.
fn multiprocessors() -> Result<i64> {
    Ok(match compute::device()? {
        Some(device) => i64::from(device.multiprocessors()?),
        None => 0,
    })
}

/// Holds the sort's tile metadata to `u32` vectors.
fn require_tiles(operator: &'static str, views: [&Operand; 4]) -> Result<()> {
    for view in views {
        require_u32_vector(operator, view)?;
    }
    Ok(())
}

/// Holds a `u32` map to `[rows]`.
fn require_map(operator: &'static str, map: &Operand, rows: u64) -> Result<()> {
    map.require_shape(operator, &[rows])?;
    if map.dtype != DType::U32 {
        return Err(Error::argument(
            operator,
            format!("expected u32 permuted rows, found {}", abi::name(map.dtype)),
        ));
    }
    Ok(())
}

/// Holds an encoded product's workspace to plain bytes, at least one of them: the size the
/// kernel's tactic needs is checked by its entry, where a short buffer is a named refusal.
fn require_workspace(operator: &'static str, workspace: &Operand) -> Result<()> {
    workspace.require_rank(operator, 1)?;
    if workspace.dtype != DType::U8 || workspace.numel() == 0 {
        return Err(Error::argument(
            operator,
            format!(
                "a workspace is u8 bytes, at least one, not {} {:?}",
                abi::name(workspace.dtype),
                workspace.dims()
            ),
        ));
    }
    Ok(())
}

/// Holds a packed contraction of `length` elements to whole bytes and whole scale blocks.
fn require_blocks(operator: &'static str, length: u64) -> Result<()> {
    let block = u64::from(BLOCK_ELEMENTS);
    if !length.is_multiple_of(2) {
        return Err(Error::argument(
            operator,
            format!("a contraction of {length} is odd, and two E2M1 codes share a byte"),
        ));
    }
    if !length.is_multiple_of(block) {
        return Err(Error::argument(
            operator,
            format!("a contraction of {length} is not whole {block}-element scale blocks"),
        ));
    }
    Ok(())
}

/// Holds a packed weight stack to bytes and its block scales to one byte each, covering
/// `experts` experts of `rows` rows by `length / 16` blocks.
fn require_stack(
    operator: &'static str,
    weights: &Operand,
    scales: &Operand,
    [experts, rows, length]: [u64; 3],
) -> Result<()> {
    weights.require_shape(operator, &[experts, rows, length / 2])?;
    if weights.dtype != DType::U8 {
        return Err(Error::argument(
            operator,
            format!(
                "expected the packed E2M1 field as u8, found {}",
                abi::name(weights.dtype)
            ),
        ));
    }
    if !matches!(scales.dtype, DType::U8 | DType::F8E4M3) {
        return Err(Error::argument(
            operator,
            format!(
                "block scales are one byte each, found {}",
                abi::name(scales.dtype)
            ),
        ));
    }
    let blocks = length / u64::from(BLOCK_ELEMENTS);
    if scales.numel() < experts * rows * blocks {
        return Err(Error::argument(
            operator,
            format!(
                "{} block scales do not cover {experts} experts of {rows} rows by {blocks} blocks",
                scales.numel()
            ),
        ));
    }
    Ok(())
}

/// Holds an encoded activation's block scales and per-token factor to `rows` rows of a
/// `length`-element contraction.
fn require_encoded(
    operator: &'static str,
    scales: &Operand,
    token_scale: &Operand,
    rows: u64,
    length: u64,
) -> Result<()> {
    require_byte_scale(operator, scales, scales.last())?;
    token_scale.require_shape(operator, &[rows])?;
    if token_scale.dtype != DType::F32 {
        return Err(Error::argument(
            operator,
            format!(
                "expected one f32 per-token scale, found {}",
                abi::name(token_scale.dtype)
            ),
        ));
    }
    let blocks = length.div_ceil(u64::from(BLOCK_ELEMENTS));
    if scales.numel() < rows * blocks {
        return Err(Error::argument(
            operator,
            format!(
                "{} activation block scales cover fewer than {rows} rows of {blocks} blocks",
                scales.numel()
            ),
        ));
    }
    Ok(())
}

/// `gather_gemm` on its CuTe DSL program.
struct GatherCuteDsl;

impl Kernel<GatherGemm> for GatherCuteDsl {
    fn launch(&self, args: GatherGemmArgs) -> Result<()> {
        const NAME: &str = GatherGemm::NAME;

        let activation = gate(NAME, args.activation)?;
        let dtype = args.hidden.dtype;
        let tokens = args.hidden.rows();
        let hidden = args.hidden.last();
        let experts = args.weights.dim(0);
        let intermediate = args.out.last();
        let top = args.ids.last();

        args.hidden.require_row(NAME, dtype, hidden)?;
        args.weights
            .require_shape(NAME, &[experts, 2 * intermediate, hidden])?;
        args.weights.require_row(NAME, dtype, hidden)?;
        // `ids` states the expanded route count and `expanded_to_permuted` is that same
        // `(token, route)` space as the consumer sees it: the sort writes both.
        for (what, view) in [
            ("route ids", &args.ids),
            ("the route map", &args.expanded_to_permuted),
        ] {
            view.require_shape(NAME, &[tokens, top])?;
            if view.dtype != DType::U32 {
                return Err(Error::argument(
                    NAME,
                    format!("expected u32 {what}, found {}", abi::name(view.dtype)),
                ));
            }
        }
        require_tiles(
            NAME,
            [
                &args.tile_to_expert,
                &args.tile_to_limit,
                &args.permuted_to_expanded,
                &args.num_non_exiting_tiles,
            ],
        )?;
        // The sort pads its permuted rows up to whole tiles, so the map holds at least one row per
        // route and exactly the rows the product writes.
        let permuted = args.permuted_to_expanded.numel();
        if permuted < tokens * top || permuted != args.out.rows() {
            return Err(Error::argument(
                NAME,
                format!(
                    "the map names {permuted} permuted rows for {} routes and the output has {}",
                    tokens * top,
                    args.out.rows()
                ),
            ));
        }
        args.out.require_shape(NAME, &[permuted, intermediate])?;
        args.out.require_row(NAME, dtype, intermediate)?;

        let module = compute::module(
            &GATHER,
            &[
                ("tile", pair(TILE)),
                ("cluster", pair(CLUSTER)),
                ("top", top.into()),
                ("activation", activation.into()),
                ("dtype", half(NAME, dtype)?.into()),
            ],
        )?;
        let mut call = GatherCall {
            hidden: address(&args.hidden),
            weights: address(&args.weights),
            out: address::<c_void>(&args.out).cast_mut(),
            tile_to_expert: address(&args.tile_to_expert),
            tile_to_limit: address(&args.tile_to_limit),
            permuted_to_expanded: address(&args.permuted_to_expanded),
            num_non_exiting_tiles: address(&args.num_non_exiting_tiles),
            tokens: to_i64(NAME, tokens)?,
            permuted_rows: to_i64(NAME, permuted)?,
            width: to_i64(NAME, 2 * intermediate)?,
            hidden_size: to_i64(NAME, hidden)?,
            experts: to_i64(NAME, experts)?,
            top: to_i64(NAME, top)?,
            dtype: abi::code(dtype)?,
            multiprocessors: multiprocessors()?,
            error: [0; MESSAGE],
        };
        compute::launch(
            &module,
            LaunchGrid::linear(1)?,
            &mut [Arg::Native(&mut call)],
        )
    }
}

/// `route_gemm` on its CuTe DSL program.
struct RouteCuteDsl;

impl Kernel<RouteGemm> for RouteCuteDsl {
    fn launch(&self, args: RouteGemmArgs) -> Result<()> {
        const NAME: &str = RouteGemm::NAME;

        let dtype = args.rows.dtype;
        let rows = args.rows.rows();
        let intermediate = args.rows.last();
        let experts = args.weights.dim(0);
        let hidden = args.out.last();
        let tokens = args.ids.rows();
        let top = args.ids.last();

        args.rows.require_shape(NAME, &[rows, intermediate])?;
        args.rows.require_row(NAME, dtype, intermediate)?;
        args.weights
            .require_shape(NAME, &[experts, hidden, intermediate])?;
        args.weights.require_row(NAME, dtype, intermediate)?;
        args.ids.require_shape(NAME, &[tokens, top])?;
        if args.ids.dtype != DType::U32 {
            return Err(Error::argument(
                NAME,
                format!(
                    "expected u32 route ids, found {}",
                    abi::name(args.ids.dtype)
                ),
            ));
        }
        require_tiles(
            NAME,
            [
                &args.tile_to_expert,
                &args.tile_to_limit,
                &args.permuted_to_expanded,
                &args.num_non_exiting_tiles,
            ],
        )?;
        if rows != args.permuted_to_expanded.numel() {
            return Err(Error::argument(
                NAME,
                format!(
                    "the rows are {rows} permuted rows and the map names {}",
                    args.permuted_to_expanded.numel()
                ),
            ));
        }
        args.out.require_row(NAME, dtype, hidden)?;
        // The product writes one row per **permuted** row, because the combine indexes this
        // buffer in the permuted row space; a shorter buffer would be overrun.
        if args.out.rows() < rows {
            return Err(Error::argument(
                NAME,
                format!(
                    "the output holds {} rows and this launch writes {rows} permuted rows",
                    args.out.rows()
                ),
            ));
        }

        let module = compute::module(
            &ROUTE,
            &[
                ("tile", pair(TILE)),
                ("cluster", pair(CLUSTER)),
                ("dtype", half(NAME, dtype)?.into()),
            ],
        )?;
        let mut call = RouteCall {
            rows: address(&args.rows),
            weights: address(&args.weights),
            out: address::<c_void>(&args.out).cast_mut(),
            tile_to_expert: address(&args.tile_to_expert),
            tile_to_limit: address(&args.tile_to_limit),
            permuted_to_expanded: address(&args.permuted_to_expanded),
            num_non_exiting_tiles: address(&args.num_non_exiting_tiles),
            permuted_rows: to_i64(NAME, rows)?,
            width: to_i64(NAME, hidden)?,
            intermediate: to_i64(NAME, intermediate)?,
            experts: to_i64(NAME, experts)?,
            dtype: abi::code(dtype)?,
            multiprocessors: multiprocessors()?,
            error: [0; MESSAGE],
        };
        compute::launch(
            &module,
            LaunchGrid::linear(1)?,
            &mut [Arg::Native(&mut call)],
        )
    }
}

/// The name a build module reads a block-scale layout by.
fn layout(layout: ops::fp4::ScaleLayout) -> &'static str {
    match layout {
        ops::fp4::ScaleLayout::Linear => "linear",
        ops::fp4::ScaleLayout::Swizzled128X4 => "swizzled_128x4",
    }
}

/// `gather_gemm_nvfp4` on trtllm-gen's routed batched GEMM.
struct GatherNvfp4Trtllm;

impl Kernel<GatherGemmNvfp4> for GatherNvfp4Trtllm {
    fn launch(&self, args: GatherGemmNvfp4Args) -> Result<()> {
        const NAME: &str = GatherGemmNvfp4::NAME;

        let activation = gate(NAME, args.activation)?;
        let tokens = args.hidden.rows();
        let hidden = args.hidden.last() * 2;
        let experts = args.weights.dim(0);
        let intermediate = args.out.last();
        let routes = args.out.rows();
        let top = u64::from(args.top);

        // The activations are encoded the same way the weights are: two codes a byte along the
        // contraction, token-major, since the product gathers its rows itself.
        require_blocks(NAME, hidden)?;
        args.hidden.require_row(NAME, DType::U8, hidden / 2)?;
        require_encoded(
            NAME,
            &args.hidden_scale,
            &args.hidden_token_scale,
            tokens,
            hidden,
        )?;
        require_stack(
            NAME,
            &args.weights,
            &args.scales,
            [experts, 2 * intermediate, hidden],
        )?;
        args.out.require_row(NAME, DType::BF16, intermediate)?;
        args.global_scale.require_shape(NAME, &[2, experts])?;
        // The kernel reads each projection's table as `experts` consecutive floats, so the two rows
        // must be packed.
        if args.global_scale.dtype != DType::F32
            || args.global_scale.stride(0) != experts
            || args.global_scale.last_stride() != 1
        {
            return Err(Error::argument(
                NAME,
                format!(
                    "the tensor scales are {} with strides {:?}; the product reads each \
                     projection's table as {experts} consecutive f32 of a packed [2, {experts}]",
                    abi::name(args.global_scale.dtype),
                    args.global_scale.strides()
                ),
            ));
        }
        // `routes` is the permuted row count, the output's rows, which the sort pads to whole
        // tiles, while the activations are the caller's token rows.
        require_map(NAME, &args.permuted_to_token, routes)?;
        require_u32_vector(NAME, &args.total_padded_tokens)?;
        if top == 0 || routes < tokens * top {
            return Err(Error::argument(
                NAME,
                format!("{routes} permuted rows cannot hold {tokens} tokens of {top} routes"),
            ));
        }
        require_workspace(NAME, &args.workspace)?;

        let module = compute::module(
            &GATHER_NVFP4,
            &[
                ("hidden", hidden.into()),
                ("intermediate", intermediate.into()),
                ("experts", experts.into()),
                ("top", top.into()),
                ("activation", activation.into()),
                ("layout", layout(GatherGemmNvfp4::TOKEN_SCALES).into()),
                ("tile", pair(TILE)),
                ("cluster", pair(CLUSTER)),
            ],
        )?;
        // The gate half's row: the two tables are consecutive `experts` floats, so the second row
        // is the first address plus the row stride checked above.
        let gate_scale = args.global_scale.ptr.address() + 4 * args.global_scale.stride(0);
        let mut call = GatherNvfp4Call {
            hidden: address(&args.hidden),
            hidden_scale: address(&args.hidden_scale),
            hidden_token_scale: address(&args.hidden_token_scale),
            weights: address(&args.weights),
            scales: address(&args.scales),
            global_scale: address(&args.global_scale),
            global_scale_gate: gate_scale as usize as *const c_void,
            tile_to_expert: address(&args.tile_to_expert),
            tile_to_limit: address(&args.tile_to_limit),
            permuted_to_token: address(&args.permuted_to_token),
            num_non_exiting_tiles: address(&args.num_non_exiting_tiles),
            total_padded_tokens: address(&args.total_padded_tokens),
            out: address::<c_void>(&args.out).cast_mut(),
            workspace: address::<c_void>(&args.workspace).cast_mut(),
            workspace_bytes: to_i64(NAME, args.workspace.numel())?,
            tokens: to_i64(NAME, tokens)?,
            routes: to_i64(NAME, routes)?,
            hidden_size: to_i64(NAME, hidden)?,
            intermediate: to_i64(NAME, intermediate)?,
            experts: to_i64(NAME, experts)?,
            top: to_i64(NAME, top)?,
            tile_m: i64::from(TILE.0),
            tile_n: i64::from(TILE.1),
            cluster_m: i64::from(CLUSTER.0),
            cluster_n: i64::from(CLUSTER.1),
            dtype: abi::code(args.out.dtype)?,
            error: [0; MESSAGE],
        };
        compute::launch(
            &module,
            LaunchGrid::linear(1)?,
            &mut [Arg::Native(&mut call)],
        )
    }
}

/// `route_gemm_nvfp4` on trtllm-gen's routed batched GEMM.
struct RouteNvfp4Trtllm;

impl Kernel<RouteGemmNvfp4> for RouteNvfp4Trtllm {
    fn launch(&self, args: RouteGemmNvfp4Args) -> Result<()> {
        const NAME: &str = RouteGemmNvfp4::NAME;

        let routes = args.out.rows();
        let hidden = args.out.last();
        let intermediate = args.hidden.last() * 2;
        let experts = args.weights.dim(0);
        let top = u64::from(args.top);

        args.out.require_shape(NAME, &[routes, hidden])?;
        args.out.require_row(NAME, DType::BF16, hidden)?;
        require_blocks(NAME, intermediate)?;
        args.hidden
            .require_shape(NAME, &[routes, intermediate / 2])?;
        args.hidden.require_row(NAME, DType::U8, intermediate / 2)?;
        require_encoded(
            NAME,
            &args.hidden_scale,
            &args.hidden_token_scale,
            routes,
            intermediate,
        )?;
        require_stack(
            NAME,
            &args.weights,
            &args.scales,
            [experts, hidden, intermediate],
        )?;
        // The table is one packed f32 per expert, a row of `experts`.
        if args.global_scale.dtype != DType::F32
            || args.global_scale.stride(0) != experts
            || args.global_scale.last_stride() != 1
        {
            return Err(Error::argument(
                NAME,
                format!(
                    "the tensor scales are {} with strides {:?}; the product reads one packed f32 \
                     per expert, a row of {experts}",
                    abi::name(args.global_scale.dtype),
                    args.global_scale.strides()
                ),
            ));
        }
        require_map(NAME, &args.permuted_to_expanded, routes)?;
        require_u32_vector(NAME, &args.total_padded_tokens)?;
        if top == 0 {
            return Err(Error::argument(
                NAME,
                "a launch with no routes per token packs no rows",
            ));
        }
        require_workspace(NAME, &args.workspace)?;

        let module = compute::module(
            &ROUTE_NVFP4,
            &[
                ("hidden", hidden.into()),
                ("intermediate", intermediate.into()),
                ("experts", experts.into()),
                ("top", top.into()),
                ("layout", layout(RouteGemmNvfp4::TOKEN_SCALES).into()),
                ("tile", pair(TILE)),
                ("cluster", pair(CLUSTER)),
            ],
        )?;
        let mut call = RouteNvfp4Call {
            hidden: address(&args.hidden),
            hidden_scale: address(&args.hidden_scale),
            hidden_token_scale: address(&args.hidden_token_scale),
            weights: address(&args.weights),
            scales: address(&args.scales),
            global_scale: address(&args.global_scale),
            tile_to_expert: address(&args.tile_to_expert),
            tile_to_limit: address(&args.tile_to_limit),
            permuted_to_expanded: address(&args.permuted_to_expanded),
            num_non_exiting_tiles: address(&args.num_non_exiting_tiles),
            total_padded_tokens: address(&args.total_padded_tokens),
            out: address::<c_void>(&args.out).cast_mut(),
            workspace: address::<c_void>(&args.workspace).cast_mut(),
            workspace_bytes: to_i64(NAME, args.workspace.numel())?,
            tokens: i64::from(args.tokens),
            routes: to_i64(NAME, routes)?,
            hidden_size: to_i64(NAME, hidden)?,
            intermediate: to_i64(NAME, intermediate)?,
            experts: to_i64(NAME, experts)?,
            top: to_i64(NAME, top)?,
            tile_m: i64::from(TILE.0),
            tile_n: i64::from(TILE.1),
            cluster_m: i64::from(CLUSTER.0),
            cluster_n: i64::from(CLUSTER.1),
            dtype: abi::code(args.out.dtype)?,
            error: [0; MESSAGE],
        };
        compute::launch(
            &module,
            LaunchGrid::linear(1)?,
            &mut [Arg::Native(&mut call)],
        )
    }
}

#[cfg(test)]
mod tests {
    use platform::DevicePtr;

    use super::*;

    fn table(dtype: DType, dims: &[u64]) -> Operand {
        Operand::new(DevicePtr::from_address(0), dtype, dims)
    }

    /// The shapes a colocated block launches with: 3 tokens, 8 routes each, and a sort that
    /// padded the permuted rows past `tokens · top`.
    fn fc1() -> GatherGemmNvfp4Args {
        GatherGemmNvfp4Args {
            hidden: table(DType::U8, &[3, 1024]),
            hidden_scale: table(DType::F8E4M3, &[3, 128]),
            hidden_token_scale: table(DType::F32, &[3]),
            weights: table(DType::U8, &[128, 1536, 1024]),
            scales: table(DType::F8E4M3, &[128, 1536, 128]),
            global_scale: table(DType::F32, &[2, 128]),
            tile_to_expert: table(DType::U32, &[2]),
            tile_to_limit: table(DType::U32, &[2]),
            permuted_to_token: table(DType::U32, &[32]),
            num_non_exiting_tiles: table(DType::U32, &[1]),
            total_padded_tokens: table(DType::U32, &[1]),
            out: table(DType::BF16, &[32, 768]),
            workspace: table(DType::U8, &[4096]),
            top: 8,
            activation: Activation::Silu,
        }
    }

    fn refusal(args: GatherGemmNvfp4Args) -> String {
        GatherNvfp4Trtllm.launch(args).unwrap_err().to_string()
    }

    #[test]
    fn a_contraction_of_partial_scale_blocks_is_refused_by_name() {
        // The packed activations and the stack shrink with the contraction, so the block rule is
        // what refuses, not a shape check: 2046 and 2040 elements are not whole blocks of 16.
        for bytes in [1023, 1020] {
            let mut args = fc1();
            args.hidden = table(DType::U8, &[3, bytes]);
            args.weights = table(DType::U8, &[128, 1536, bytes]);
            let error = refusal(args);
            assert!(
                error.contains("not whole 16-element scale blocks"),
                "{error}"
            );
        }
    }

    #[test]
    fn a_scale_cover_short_by_one_block_is_refused() {
        let mut args = fc1();
        args.scales = table(DType::F8E4M3, &[127, 1536, 128]);
        assert!(refusal(args).contains("do not cover"));
    }

    #[test]
    fn the_exact_gelu_is_no_gate_of_a_grouped_product() {
        let mut args = fc1();
        args.activation = Activation::Gelu;
        assert!(refusal(args).contains("silu or gelu_tanh"));
    }
}
