//! Grouped and routed mixture-of-experts matrix products (dense, NVFP4, and weight-only).

use ops::dequant::{
    GatherDequantGemm, GatherDequantGemmArgs, RouteDequantGemm, RouteDequantGemmArgs,
};
use ops::fp4::BLOCK_ELEMENTS;
use ops::moe::grouped::{
    GatherGemm, GatherGemmArgs, GatherGemmNvfp4, GatherGemmNvfp4Args, RouteGemm, RouteGemmArgs,
    RouteGemmNvfp4, RouteGemmNvfp4Args,
};
use tensor::{DType, Device, Tensor};

use super::helpers::{
    NUM_NON_EXITING_TILES, PERMUTED_TO_EXPANDED, PERMUTED_TO_TOKEN, TILE_TO_EXPERT, TILE_TO_LIMIT,
    TOTAL_PADDED_TOKENS, decoded_rows, live_rows, map, map_operand, require_gate, route_rows,
    routes, row_experts, sorted, stored_order, zero_padding,
};
use crate::error::{Error, Result};
use crate::functional::activation::{Activation, activate};
use crate::functional::common::{ACCUMULATE, Fused, columns, compute};
use crate::functional::nvfp4::{decoded, launch_quantize, weight_only_decoded};
use crate::quantization::{Nvfp4Stack, WeightOnlyStack};

/// The first product of the routed experts over a dense `[up; gate]` stack: for each permuted
/// row `p` of `maps`, whose route is of token `t` and expert `e`,
///
/// ```text
/// out[p] = act(gate_e · hidden[t]) · (up_e · hidden[t])
/// ```
///
/// with both products accumulated in FP32, the activation evaluated on the accumulators and one
/// rounding into `hidden`'s element type. `hidden` is `[tokens, hidden]`; `up_gate` is
/// `[experts, 2 · intermediate, hidden]` in the same type, each expert's up rows before its
/// gate rows, and holds the experts of the sort's window; `ids` is the `[tokens, top]` routes
/// that were sorted. The result is `[permuted rows, intermediate]`.
///
/// The device's kernel evaluates SiLU with the hardware's approximate exponential and
/// reciprocal, and leaves a tile's padding rows unspecified; the CPU formula evaluates the
/// activation exactly and writes zeros there. A device check compares live rows under the
/// operator's tolerance.
///
/// # Errors
///
/// When the stack is not `[experts, 2 · intermediate, hidden]` over `hidden`'s rows, the
/// activation is not SiLU or the tanh GELU, the maps are not a sort's of these routes, or the
/// operator refuses its arguments.
pub fn gather_gemm(
    hidden: &Tensor,
    up_gate: &Tensor,
    ids: &Tensor,
    maps: &Tensor,
    activation: Activation,
) -> Result<Tensor> {
    const OWNER: &str = GatherGemmCall::OWNER;

    let width = columns(OWNER, hidden)?;
    let (tokens, top) = routes(OWNER, ids)?;
    let &[_, gated, contraction] = up_gate.dims() else {
        return Err(Error::shape(
            OWNER,
            format!(
                "an [up; gate] stack is [experts, 2 · intermediate, hidden], not {:?}",
                up_gate.dims()
            ),
        ));
    };
    if contraction != width as usize || gated % 2 != 0 || hidden.dims() != [tokens, contraction] {
        return Err(Error::shape(
            OWNER,
            format!(
                "a stack of {:?} over rows of {:?} routed as {:?}",
                up_gate.dims(),
                hidden.dims(),
                ids.dims()
            ),
        ));
    }
    require_gate(OWNER, activation)?;
    let (tiles, rows) = sorted(OWNER, maps, tokens * top)?;
    let intermediate = gated / 2;

    compute(GatherGemmCall {
        hidden,
        up_gate,
        ids,
        maps,
        activation,
        tokens,
        top,
        tiles,
        rows,
        intermediate,
    })
}

/// A checked call of [`gather_gemm`]: the extents are its stack's and its maps'.
struct GatherGemmCall<'t> {
    hidden: &'t Tensor,
    up_gate: &'t Tensor,
    ids: &'t Tensor,
    maps: &'t Tensor,
    activation: Activation,
    tokens: usize,
    top: usize,
    tiles: usize,
    rows: usize,
    intermediate: usize,
}

impl GatherGemmCall<'_> {
    const OWNER: &'static str = "gather_gemm";
}

impl Fused for GatherGemmCall<'_> {
    type Output = Tensor;

    fn device(&self) -> &Device {
        self.hidden.device()
    }

    fn cpu(self) -> Result<Self::Output> {
        let Self {
            hidden,
            up_gate,
            maps,
            activation,
            rows,
            intermediate,
            ..
        } = self;
        let live = live_rows(maps, rows)?;
        let expert = row_experts(maps, &live, rows)?;
        let token = map(maps, PERMUTED_TO_TOKEN, rows)?;
        let token = live.where_cond(&token, &token.zeros_like()?)?;

        let x = hidden.to_dtype(ACCUMULATE)?.index_select(&token, 0)?;
        let weight = up_gate.to_dtype(ACCUMULATE)?.index_select(&expert, 0)?;
        let projected = weight.matmul(&x.unsqueeze(2)?)?.squeeze(2)?;

        let up = projected.narrow(1, 0, intermediate)?;
        let gate = projected.narrow(1, intermediate, intermediate)?;
        let product = (activate(&gate, activation)? * up)?;

        Ok(zero_padding(&product, &live)?.to_dtype(hidden.dtype())?)
    }

    fn launch(self) -> Result<Self::Output> {
        let Self {
            hidden,
            up_gate,
            ids,
            maps,
            activation,
            tokens,
            top,
            tiles,
            rows,
            intermediate,
            ..
        } = self;
        let out = ops::empty((rows, intermediate), hidden.dtype())?;
        ops::call::<GatherGemm>(GatherGemmArgs {
            hidden: ops::operand(hidden)?,
            weights: ops::operand(up_gate)?,
            ids: ops::operand(ids)?,
            // The combine's lookup, not this product's: the product writes row `p` at the sort's
            // permuted row `p`.
            expanded_to_permuted: ops::operand(&route_rows(maps, tokens, top)?)?,
            tile_to_expert: map_operand(maps, TILE_TO_EXPERT, tiles)?,
            tile_to_limit: map_operand(maps, TILE_TO_LIMIT, tiles)?,
            permuted_to_expanded: map_operand(maps, PERMUTED_TO_EXPANDED, rows)?,
            num_non_exiting_tiles: map_operand(maps, NUM_NON_EXITING_TILES, 1)?,
            out: ops::operand(&out)?,
            activation,
        })?;
        Ok(out)
    }
}

/// The second product of the routed experts over a dense `down` stack: for each permuted row
/// `p` of `maps`, whose route is of expert `e`,
///
/// ```text
/// out[p] = down_e · gated[p]
/// ```
///
/// accumulated in FP32 and rounded once into `gated`'s element type. `gated` is the
/// `[permuted rows, intermediate]` rows of [`gather_gemm`]; `down` is
/// `[experts, hidden, intermediate]` in the same type. The result is `[permuted rows, hidden]`,
/// each route's product unweighted, which [`moe_unpermute`] sums.
///
/// The device's kernel writes live rows only; the CPU formula writes zeros on padding rows.
///
/// # Errors
///
/// When the stack is not `[experts, hidden, intermediate]` over `gated`'s rows, the maps are
/// not a sort's of these routes, or the operator refuses its arguments.
pub fn route_gemm(gated: &Tensor, down: &Tensor, ids: &Tensor, maps: &Tensor) -> Result<Tensor> {
    const OWNER: &str = RouteGemmCall::OWNER;

    let intermediate = columns(OWNER, gated)?;
    let (tokens, top) = routes(OWNER, ids)?;
    let (tiles, rows) = sorted(OWNER, maps, tokens * top)?;
    let &[_, width, contraction] = down.dims() else {
        return Err(Error::shape(
            OWNER,
            format!(
                "a down stack is [experts, hidden, intermediate], not {:?}",
                down.dims()
            ),
        ));
    };
    if contraction != intermediate as usize || gated.dims() != [rows, contraction] {
        return Err(Error::shape(
            OWNER,
            format!(
                "a stack of {:?} over gated rows of {:?} for {rows} permuted rows",
                down.dims(),
                gated.dims()
            ),
        ));
    }

    compute(RouteGemmCall {
        gated,
        down,
        ids,
        maps,
        tiles,
        rows,
        width,
    })
}

/// A checked call of [`route_gemm`]: the extents are its stack's and its maps'.
struct RouteGemmCall<'t> {
    gated: &'t Tensor,
    down: &'t Tensor,
    ids: &'t Tensor,
    maps: &'t Tensor,
    tiles: usize,
    rows: usize,
    width: usize,
}

impl RouteGemmCall<'_> {
    const OWNER: &'static str = "route_gemm";
}

impl Fused for RouteGemmCall<'_> {
    type Output = Tensor;

    fn device(&self) -> &Device {
        self.gated.device()
    }

    fn cpu(self) -> Result<Self::Output> {
        let Self {
            gated,
            down,
            maps,
            rows,
            ..
        } = self;
        let live = live_rows(maps, rows)?;
        let expert = row_experts(maps, &live, rows)?;

        let weight = down.to_dtype(ACCUMULATE)?.index_select(&expert, 0)?;
        let product = weight
            .matmul(&gated.to_dtype(ACCUMULATE)?.unsqueeze(2)?)?
            .squeeze(2)?;

        Ok(zero_padding(&product, &live)?.to_dtype(gated.dtype())?)
    }

    fn launch(self) -> Result<Self::Output> {
        let Self {
            gated,
            down,
            ids,
            maps,
            tiles,
            rows,
            width,
            ..
        } = self;
        let out = ops::empty((rows, width), gated.dtype())?;
        ops::call::<RouteGemm>(RouteGemmArgs {
            rows: ops::operand(gated)?,
            weights: ops::operand(down)?,
            ids: ops::operand(ids)?,
            tile_to_expert: map_operand(maps, TILE_TO_EXPERT, tiles)?,
            tile_to_limit: map_operand(maps, TILE_TO_LIMIT, tiles)?,
            permuted_to_expanded: map_operand(maps, PERMUTED_TO_EXPANDED, rows)?,
            num_non_exiting_tiles: map_operand(maps, NUM_NON_EXITING_TILES, 1)?,
            out: ops::operand(&out)?,
        })?;
        Ok(out)
    }
}

/// The first product of the routed experts over a calibrated NVFP4 `[up; gate]` stack: the
/// hidden rows are encoded and the gated product is taken over the two encodings.
///
/// ```text
/// x̂[t]    = nvfp4_quantize(hidden[t])                     under the stack's encode scale
/// up      = (up_e ⊙ x̂[t]) · tensor_scale[0, e]            ⊙: Σ over codes · block scales,
/// gate    = (gate_e ⊙ x̂[t]) · tensor_scale[1, e]             each row's factor included
/// out[p]  = act(gate) · up                                 in FP32, rounded once
/// ```
///
/// `hidden` is `[tokens, hidden]` BF16 or FP16. `up_gate` holds the experts of the sort's
/// window with its packed rows interleaved and shuffled as the product reads them and its
/// block scales swizzled; `top` is the routes of a token. The result is
/// `[permuted rows, intermediate]` in `hidden`'s element type.
///
/// The CPU formula encodes as [`nvfp4_quantize`](super::nvfp4_quantize)'s formula does and
/// evaluates the activation exactly; the device's products gate with SiLU. A device check
/// compares live rows under the operators' tolerance, which covers a code one step apart.
///
/// # Errors
///
/// When the stack is not `[experts, 2 · intermediate, hidden / 2]` over `hidden`'s rows of
/// whole blocks, the maps are not a sort's, or an operator refuses its arguments.
pub fn gather_gemm_nvfp4(
    hidden: &Tensor,
    up_gate: &Nvfp4Stack,
    maps: &Tensor,
    activation: Activation,
    top: u32,
) -> Result<Tensor> {
    const OWNER: &str = GatherGemmNvfp4Call::OWNER;

    let width = columns(OWNER, hidden)?;
    let &[_, gated, packed] = up_gate.values.dims() else {
        return Err(Error::shape(
            OWNER,
            format!(
                "a packed [up; gate] stack is [experts, 2 · intermediate, hidden / 2], not {:?}",
                up_gate.values.dims()
            ),
        ));
    };
    if packed * 2 != width as usize
        || !width.is_multiple_of(BLOCK_ELEMENTS)
        || gated % 2 != 0
        || hidden.rank() != 2
        || top == 0
    {
        return Err(Error::shape(
            OWNER,
            format!(
                "a packed stack of {:?} over rows of {:?} with {top} routes a token",
                up_gate.values.dims(),
                hidden.dims()
            ),
        ));
    }
    require_gate(OWNER, activation)?;
    let tokens = hidden.dims()[0];
    let (tiles, rows) = sorted(OWNER, maps, tokens * top as usize)?;
    let intermediate = gated / 2;

    compute(GatherGemmNvfp4Call {
        hidden,
        up_gate,
        maps,
        activation,
        top,
        width,
        gated,
        packed,
        tokens,
        tiles,
        rows,
        intermediate,
    })
}

/// A checked call of [`gather_gemm_nvfp4`]: the extents are its stack's and its maps'.
struct GatherGemmNvfp4Call<'t> {
    hidden: &'t Tensor,
    up_gate: &'t Nvfp4Stack,
    maps: &'t Tensor,
    activation: Activation,
    top: u32,
    width: u32,
    gated: usize,
    packed: usize,
    tokens: usize,
    tiles: usize,
    rows: usize,
    intermediate: usize,
}

impl GatherGemmNvfp4Call<'_> {
    const OWNER: &'static str = "gather_gemm_nvfp4";
}

impl Fused for GatherGemmNvfp4Call<'_> {
    type Output = Tensor;

    fn device(&self) -> &Device {
        self.hidden.device()
    }

    fn cpu(self) -> Result<Self::Output> {
        let Self {
            hidden,
            up_gate,
            maps,
            activation,
            gated,
            rows,
            intermediate,
            ..
        } = self;
        let live = live_rows(maps, rows)?;
        let expert = row_experts(maps, &live, rows)?;
        let token = map(maps, PERMUTED_TO_TOKEN, rows)?;
        let token = live.where_cond(&token, &token.zeros_like()?)?;

        let x = decoded_rows(hidden, &up_gate.encode_scale)?.index_select(&token, 0)?;

        // The stack's rows in their own order, read back out of the arrangement the product
        // declares.
        let stored = decoded(&up_gate.values, &up_gate.scales, up_gate.layout)?;
        let order = stored_order(GatherGemmNvfp4::WEIGHT_VALUES, gated)?;
        let weight = stored.index_select(&order, 1)?.index_select(&expert, 0)?;
        let projected = weight.matmul(&x.unsqueeze(2)?)?.squeeze(2)?;

        // Each half is dequantized by its own projection's tensor scale.
        let scales = up_gate.global_scale.index_select(&expert, 1)?;
        let up = projected
            .narrow(1, 0, intermediate)?
            .broadcast_mul(&scales.get(0)?.unsqueeze(1)?)?;
        let gate = projected
            .narrow(1, intermediate, intermediate)?
            .broadcast_mul(&scales.get(1)?.unsqueeze(1)?)?;
        let product = (activate(&gate, activation)? * up)?;

        Ok(zero_padding(&product, &live)?.to_dtype(hidden.dtype())?)
    }

    fn launch(self) -> Result<Self::Output> {
        let Self {
            hidden,
            up_gate,
            maps,
            activation,
            top,
            width,
            packed,
            tokens,
            tiles,
            rows,
            intermediate,
            ..
        } = self;
        // 1. The hidden rows' encoding, in the layout the gated product reads its tokens in. The
        //    weights' scale type is the checkpoint's.
        let layout = GatherGemmNvfp4::TOKEN_SCALES;
        let values = ops::empty((tokens, packed), DType::U8)?;
        let blocks = layout.shape(tokens as u64, u64::from(width));
        let scales = ops::empty((blocks[0] as usize, blocks[1] as usize), DType::U8)?;
        let token_scale = ops::empty(tokens, DType::F32)?;
        launch_quantize(
            hidden,
            &up_gate.encode_scale,
            layout,
            (
                ops::operand(&values)?,
                ops::operand(&scales)?,
                ops::operand(&token_scale)?,
            ),
        )?;

        // 2. The product, token-major: it gathers each permuted row's token itself.
        let out = ops::empty((rows, intermediate), hidden.dtype())?;
        let bytes = GatherGemmNvfp4::workspace_bytes(intermediate as u32, rows as u64);
        let workspace = ops::empty(bytes as usize, DType::U8)?;
        ops::call::<GatherGemmNvfp4>(GatherGemmNvfp4Args {
            hidden: ops::operand(&values)?,
            hidden_scale: ops::operand(&scales)?,
            hidden_token_scale: ops::operand(&token_scale)?,
            weights: ops::operand(&up_gate.values)?,
            scales: ops::operand(&up_gate.scales)?,
            global_scale: ops::operand(&up_gate.global_scale)?,
            tile_to_expert: map_operand(maps, TILE_TO_EXPERT, tiles)?,
            tile_to_limit: map_operand(maps, TILE_TO_LIMIT, tiles)?,
            permuted_to_token: map_operand(maps, PERMUTED_TO_TOKEN, rows)?,
            num_non_exiting_tiles: map_operand(maps, NUM_NON_EXITING_TILES, 1)?,
            total_padded_tokens: map_operand(maps, TOTAL_PADDED_TOKENS, 1)?,
            out: ops::operand(&out)?,
            workspace: ops::operand(&workspace)?,
            top,
            activation,
        })?;
        Ok(out)
    }
}

/// The routed experts' FP32 matrices of a weight-only `stack` on the CPU, every scale applied:
/// `[experts, rows, k]`, each expert's projection `p` (its `rows / projections` rows) times
/// its tensor scale `tensor_scales[p, e]` for NVFP4.
fn stack_decoded(stack: &WeightOnlyStack) -> Result<Tensor> {
    let decoded = weight_only_decoded(&stack.values, &stack.scales, stack.packing)?;
    let Some(tensor_scales) = &stack.tensor_scales else {
        return Ok(decoded);
    };

    // `[projections, experts]` → `[experts, projections, 1, 1]` against each projection's rows.
    let (experts, rows, k) = decoded.dims3()?;
    let projections = tensor_scales.dims()[0];
    let factors = tensor_scales
        .to_dtype(ACCUMULATE)?
        .t()?
        .reshape((experts, projections, 1, 1))?;
    Ok(decoded
        .reshape((experts, projections, rows / projections, k))?
        .broadcast_mul(&factors)?
        .reshape((experts, rows, k))?)
}

/// The first product of the routed experts over a weight-only `[up; gate]` stack: for each
/// permuted row `p` of `maps`, of token `t` and the stack's expert `e`,
///
/// ```text
/// out[p] = act(decode(gate_e) · hidden[t]) · (decode(up_e) · hidden[t])
/// ```
///
/// the stack decoded tile by tile inside the product (`gather_dequant_gemm`), accumulated in
/// FP32 and rounded once into `hidden`'s type. `hidden` is `[tokens, hidden]` BF16 or FP16, and
/// `up_gate` holds the sort's window of experts, each expert's up rows before its gate rows. The
/// result is `[permuted rows, intermediate]`, live rows written.
///
/// # Errors
///
/// When the stack is not `[experts, 2 · intermediate, …]` over `hidden`'s rows, the maps are not
/// a sort's, or the operator refuses its arguments.
pub fn gather_dequant_gemm(
    hidden: &Tensor,
    up_gate: &WeightOnlyStack,
    maps: &Tensor,
    activation: Activation,
    top: usize,
) -> Result<Tensor> {
    const OWNER: &str = GatherDequantCall::OWNER;

    let width = columns(OWNER, hidden)?;
    let &[_, gated, stored] = up_gate.values.dims() else {
        return Err(Error::shape(
            OWNER,
            format!(
                "an [up; gate] stack is [experts, 2 · intermediate, …], not {:?}",
                up_gate.values.dims()
            ),
        ));
    };
    let contraction = match up_gate.packing {
        ops::dequant::Packing::Nvfp4 => stored * 2,
        ops::dequant::Packing::Fp8Blocks { .. } => stored,
    };
    if gated % 2 != 0 || hidden.rank() != 2 || top == 0 || contraction != width as usize {
        return Err(Error::shape(
            OWNER,
            format!(
                "a stack of {:?} over rows of {:?} with {top} routes a token",
                up_gate.values.dims(),
                hidden.dims()
            ),
        ));
    }
    require_gate(OWNER, activation)?;
    let tokens = hidden.dims()[0];
    let (tiles, rows) = sorted(OWNER, maps, tokens * top)?;

    compute(GatherDequantCall {
        hidden,
        up_gate,
        maps,
        activation,
        tiles,
        rows,
        intermediate: gated / 2,
    })
}

/// A checked call of [`gather_dequant_gemm`].
struct GatherDequantCall<'t> {
    hidden: &'t Tensor,
    up_gate: &'t WeightOnlyStack,
    maps: &'t Tensor,
    activation: Activation,
    tiles: usize,
    rows: usize,
    intermediate: usize,
}

impl GatherDequantCall<'_> {
    const OWNER: &'static str = "gather_dequant_gemm";
}

impl Fused for GatherDequantCall<'_> {
    type Output = Tensor;

    fn device(&self) -> &Device {
        self.hidden.device()
    }

    fn cpu(self) -> Result<Self::Output> {
        let Self {
            hidden,
            up_gate,
            maps,
            activation,
            rows,
            intermediate,
            ..
        } = self;
        let live = live_rows(maps, rows)?;
        let expert = row_experts(maps, &live, rows)?;
        let token = map(maps, PERMUTED_TO_TOKEN, rows)?;
        let token = live.where_cond(&token, &token.zeros_like()?)?;

        let x = hidden.to_dtype(ACCUMULATE)?.index_select(&token, 0)?;
        let weight = stack_decoded(up_gate)?.index_select(&expert, 0)?;
        let projected = weight.matmul(&x.unsqueeze(2)?)?.squeeze(2)?;

        let up = projected.narrow(1, 0, intermediate)?;
        let gate = projected.narrow(1, intermediate, intermediate)?;
        let product = (activate(&gate, activation)? * up)?;

        Ok(zero_padding(&product, &live)?.to_dtype(hidden.dtype())?)
    }

    fn launch(self) -> Result<Self::Output> {
        let Self {
            hidden,
            up_gate,
            maps,
            activation,
            tiles,
            rows,
            intermediate,
            ..
        } = self;

        let out = ops::empty((rows, intermediate), hidden.dtype())?;
        ops::call::<GatherDequantGemm>(GatherDequantGemmArgs {
            hidden: ops::operand(hidden)?,
            values: ops::operand(&up_gate.values)?,
            scales: ops::operand(&up_gate.scales)?,
            tensor_scales: up_gate
                .tensor_scales
                .as_ref()
                .map(ops::operand)
                .transpose()?,
            tile_to_expert: map_operand(maps, TILE_TO_EXPERT, tiles)?,
            tile_to_limit: map_operand(maps, TILE_TO_LIMIT, tiles)?,
            permuted_to_token: map_operand(maps, PERMUTED_TO_TOKEN, rows)?,
            num_non_exiting_tiles: map_operand(maps, NUM_NON_EXITING_TILES, 1)?,
            out: ops::operand(&out)?,
            activation,
            packing: up_gate.packing,
        })?;
        Ok(out)
    }
}

/// The second product of the routed experts over a weight-only `down` stack: for each permuted
/// row `p` of `maps`, whose route is of the stack's expert `e`,
///
/// ```text
/// out[p] = decode(down_e) · gated[p]
/// ```
///
/// the stack decoded inside the product (`route_dequant_gemm`), accumulated in FP32 and rounded
/// once into `gated`'s type. `gated` is the `[permuted rows, intermediate]` rows of
/// [`gather_dequant_gemm`] and `tokens` the token rows whose routes were sorted. The result is
/// `[permuted rows, hidden]`, each live route's product unweighted, which [`moe_unpermute`]
/// sums.
///
/// # Errors
///
/// When the stack is not `[experts, hidden, …]` over `gated`'s rows, the maps are not a sort's,
/// or the operator refuses its arguments.
pub fn route_dequant_gemm(
    gated: &Tensor,
    down: &WeightOnlyStack,
    maps: &Tensor,
    (tokens, top): (usize, usize),
) -> Result<Tensor> {
    const OWNER: &str = RouteDequantCall::OWNER;

    columns(OWNER, gated)?;
    let &[_, width, _] = down.values.dims() else {
        return Err(Error::shape(
            OWNER,
            format!(
                "a down stack is [experts, hidden, …], not {:?}",
                down.values.dims()
            ),
        ));
    };
    let (tiles, rows) = sorted(OWNER, maps, tokens * top)?;
    if gated.dims()[0] != rows {
        return Err(Error::shape(
            OWNER,
            format!("gated rows of {:?} for {rows} permuted rows", gated.dims()),
        ));
    }
    let tokens =
        u32::try_from(tokens).map_err(|_| Error::shape(OWNER, format!("{tokens} tokens")))?;

    compute(RouteDequantCall {
        gated,
        down,
        maps,
        tokens,
        tiles,
        rows,
        width,
    })
}

/// A checked call of [`route_dequant_gemm`].
struct RouteDequantCall<'t> {
    gated: &'t Tensor,
    down: &'t WeightOnlyStack,
    maps: &'t Tensor,
    tokens: u32,
    tiles: usize,
    rows: usize,
    width: usize,
}

impl RouteDequantCall<'_> {
    const OWNER: &'static str = "route_dequant_gemm";
}

impl Fused for RouteDequantCall<'_> {
    type Output = Tensor;

    fn device(&self) -> &Device {
        self.gated.device()
    }

    fn cpu(self) -> Result<Self::Output> {
        let Self {
            gated,
            down,
            maps,
            rows,
            ..
        } = self;
        let live = live_rows(maps, rows)?;
        let expert = row_experts(maps, &live, rows)?;

        let weight = stack_decoded(down)?.index_select(&expert, 0)?;
        let product = weight
            .matmul(&gated.to_dtype(ACCUMULATE)?.unsqueeze(2)?)?
            .squeeze(2)?;

        Ok(zero_padding(&product, &live)?.to_dtype(gated.dtype())?)
    }

    fn launch(self) -> Result<Self::Output> {
        let Self {
            gated,
            down,
            maps,
            tokens,
            tiles,
            rows,
            width,
        } = self;

        let out = ops::empty((rows, width), gated.dtype())?;
        ops::call::<RouteDequantGemm>(RouteDequantGemmArgs {
            rows: ops::operand(gated)?,
            values: ops::operand(&down.values)?,
            scales: ops::operand(&down.scales)?,
            tensor_scales: down.tensor_scales.as_ref().map(ops::operand).transpose()?,
            tile_to_expert: map_operand(maps, TILE_TO_EXPERT, tiles)?,
            tile_to_limit: map_operand(maps, TILE_TO_LIMIT, tiles)?,
            num_non_exiting_tiles: map_operand(maps, NUM_NON_EXITING_TILES, 1)?,
            out: ops::operand(&out)?,
            tokens,
            packing: down.packing,
        })?;
        Ok(out)
    }
}

/// The second product of the routed experts over a calibrated NVFP4 `down` stack: the gated
/// rows are encoded and each permuted row is multiplied by its expert's weight.
///
/// ```text
/// ĝ[p]    = nvfp4_quantize(gated[p])                      under the stack's encode scale
/// out[p]  = (down_e ⊙ ĝ[p]) · tensor_scale[0, e]          in FP32, rounded once
/// ```
///
/// `gated` is the `[permuted rows, intermediate]` rows of [`gather_gemm_nvfp4`]. `down` holds
/// the experts of the sort's window with its packed rows shuffled as the product reads them and
/// its block scales swizzled; `tokens` is the token rows whose routes were sorted and `top` the
/// routes of a token, which bound the tiles the sort can produce. The result is
/// `[permuted rows, hidden]` in `gated`'s element type.
///
/// The CPU formula encodes as [`nvfp4_quantize`](super::nvfp4_quantize)'s formula does and
/// writes zeros on padding rows; a device check compares live rows under the operators'
/// tolerance.
///
/// # Errors
///
/// When the stack is not `[experts, hidden, intermediate / 2]` over `gated`'s rows of whole
/// blocks, the maps are not a sort's of these rows, or an operator refuses its arguments.
pub fn route_gemm_nvfp4(
    gated: &Tensor,
    down: &Nvfp4Stack,
    maps: &Tensor,
    tokens: usize,
    top: u32,
) -> Result<Tensor> {
    const OWNER: &str = RouteGemmNvfp4Call::OWNER;

    let intermediate = columns(OWNER, gated)?;
    let &[_, width, packed] = down.values.dims() else {
        return Err(Error::shape(
            OWNER,
            format!(
                "a packed down stack is [experts, hidden, intermediate / 2], not {:?}",
                down.values.dims()
            ),
        ));
    };
    let &[_, rows] = maps.dims() else {
        return Err(Error::shape(
            OWNER,
            format!("route maps of {:?}", maps.dims()),
        ));
    };
    let (tiles, _) = sorted(OWNER, maps, 0)?;
    if packed * 2 != intermediate as usize
        || !intermediate.is_multiple_of(BLOCK_ELEMENTS)
        || gated.dims() != [rows, packed * 2]
        || top == 0
    {
        return Err(Error::shape(
            OWNER,
            format!(
                "a packed stack of {:?} over gated rows of {:?} for {rows} permuted rows",
                down.values.dims(),
                gated.dims()
            ),
        ));
    }

    compute(RouteGemmNvfp4Call {
        gated,
        down,
        maps,
        tokens,
        top,
        intermediate,
        width,
        packed,
        rows,
        tiles,
    })
}

/// A checked call of [`route_gemm_nvfp4`]: the extents are its stack's and its maps'.
struct RouteGemmNvfp4Call<'t> {
    gated: &'t Tensor,
    down: &'t Nvfp4Stack,
    maps: &'t Tensor,
    tokens: usize,
    top: u32,
    intermediate: u32,
    width: usize,
    packed: usize,
    rows: usize,
    tiles: usize,
}

impl RouteGemmNvfp4Call<'_> {
    const OWNER: &'static str = "route_gemm_nvfp4";
}

impl Fused for RouteGemmNvfp4Call<'_> {
    type Output = Tensor;

    fn device(&self) -> &Device {
        self.gated.device()
    }

    fn cpu(self) -> Result<Self::Output> {
        let Self {
            gated,
            down,
            maps,
            width,
            rows,
            ..
        } = self;
        let live = live_rows(maps, rows)?;
        let expert = row_experts(maps, &live, rows)?;

        let x = decoded_rows(gated, &down.encode_scale)?;
        let stored = decoded(&down.values, &down.scales, down.layout)?;
        let order = stored_order(RouteGemmNvfp4::WEIGHT_VALUES, width)?;
        let weight = stored.index_select(&order, 1)?.index_select(&expert, 0)?;

        let scales = down.global_scale.index_select(&expert, 1)?.get(0)?;
        let product = weight
            .matmul(&x.unsqueeze(2)?)?
            .squeeze(2)?
            .broadcast_mul(&scales.unsqueeze(1)?)?;

        Ok(zero_padding(&product, &live)?.to_dtype(gated.dtype())?)
    }

    fn launch(self) -> Result<Self::Output> {
        let Self {
            gated,
            down,
            maps,
            tokens,
            top,
            intermediate,
            width,
            packed,
            rows,
            tiles,
            ..
        } = self;
        // 1. The gated rows' encoding, in the layout the product reads them in: the first product's
        //    output is a 16-bit row, so this is an encoding of its own and not a wider operand of
        //    the second product.
        let layout = RouteGemmNvfp4::TOKEN_SCALES;
        let values = ops::empty((rows, packed), DType::U8)?;
        let blocks = layout.shape(rows as u64, u64::from(intermediate));
        let scales = ops::empty((blocks[0] as usize, blocks[1] as usize), DType::U8)?;
        let token_scale = ops::empty(rows, DType::F32)?;
        launch_quantize(
            gated,
            &down.encode_scale,
            layout,
            (
                ops::operand(&values)?,
                ops::operand(&scales)?,
                ops::operand(&token_scale)?,
            ),
        )?;

        // 2. The product: one row per permuted row, the `top` routes of a token still separate.
        let out = ops::empty((rows, width), gated.dtype())?;
        let bytes = RouteGemmNvfp4::workspace_bytes(width as u32, rows as u64);
        let workspace = ops::empty(bytes as usize, DType::U8)?;
        ops::call::<RouteGemmNvfp4>(RouteGemmNvfp4Args {
            hidden: ops::operand(&values)?,
            hidden_scale: ops::operand(&scales)?,
            hidden_token_scale: ops::operand(&token_scale)?,
            weights: ops::operand(&down.values)?,
            scales: ops::operand(&down.scales)?,
            global_scale: ops::operand(&down.global_scale)?,
            tile_to_expert: map_operand(maps, TILE_TO_EXPERT, tiles)?,
            tile_to_limit: map_operand(maps, TILE_TO_LIMIT, tiles)?,
            permuted_to_expanded: map_operand(maps, PERMUTED_TO_EXPANDED, rows)?,
            num_non_exiting_tiles: map_operand(maps, NUM_NON_EXITING_TILES, 1)?,
            total_padded_tokens: map_operand(maps, TOTAL_PADDED_TOKENS, 1)?,
            out: ops::operand(&out)?,
            workspace: ops::operand(&workspace)?,
            tokens: u32::try_from(tokens)
                .map_err(|_| Error::shape(Self::OWNER, format!("{tokens} token rows")))?,
            top,
        })?;
        Ok(out)
    }
}
