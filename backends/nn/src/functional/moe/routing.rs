//! Mixture-of-experts routing, token permutation, unpermutation, and expert exchange.

use std::ops::Range;

use ops::moe::ExpertExchange as Exchange;
use ops::moe::combine::{self, MoeUnpermute, UnpermuteArgs};
use ops::moe::exchange::{FusedLayer, Mode};
use ops::moe::routing::{TopkArgs, TopkSoftmax};
use ops::moe::sort::{MoeSort, SortArgs};
use ops::moe::{ExchangeArgs, TILE};
use ops::residual::{SigmoidGatedAdd, SigmoidGatedAddArgs};
use tensor::{D, DType, Device, Tensor};

use super::helpers::{
    EXPANDED_TO_PERMUTED, NUM_NON_EXITING_TILES, PERMUTED_TO_EXPANDED, PERMUTED_TO_TOKEN,
    SORT_MAPS, TILE_TO_EXPERT, TILE_TO_LIMIT, TOTAL_PADDED_TOKENS, exchange_args, map, map_operand,
    own_rows, route_rows, routes, sent, sort_formula, sorted,
};
use crate::capability::ExpertExchange;
use crate::error::{Error, Result};
use crate::functional::activation::{Activation, activate};
use crate::functional::common::{ACCUMULATE, Fused, as_rows, columns, compute, same_rows};
use crate::functional::nvfp4::launch_quantize;
use crate::quantization::Nvfp4Stack;

/// The router's choice: `(ids, weights)`, the `top` most probable experts of each token and
/// their probabilities, `[tokens, top]` U32 and FP32.
///
/// ```text
/// p        = softmax(scores)                       over the experts, in FP32
/// ids      = the top largest p, descending; equal ones in ascending expert order
/// weights  = p[ids] / max(Σ p[ids], FLT_EPSILON)   when `renormalize`
///          · scale[ids]                            when a scale is given
/// ids      = map[ids]                              when a map is given
/// ```
///
/// `scores` is `[tokens, experts]`; `scale`, when given, one factor per expert in a floating
/// type; `map`, when given, the `[experts]` U32 weight row of each expert, for a block whose
/// experts are not stacked in their own order. The selection is over the experts' own ids, so
/// which experts a token picks, and the order of equal scores, do not depend on the map.
///
/// `load`, when given, is the `[experts]` I64 counters of an expert load
/// ([`ops::moe::ExpertLoad`]), device memory execution lends: each route of a live token adds one
/// to its expert's own entry, in place, whatever slot the map names. `live_tokens` is the `[1]`
/// U32 count of leading token rows the batch fills; without it every row is live.
///
/// ```text
/// load[e] += |{ (t, k) : t < live, ids_before_map[t, k] = e }|
/// ```
///
/// # Errors
///
/// When `scores` is not a matrix, `top` is not between one and the expert count, the scale, the
/// map or the load is not one entry per expert, a load is given for CPU scores (the counters are
/// device memory a launch adds into), or the operator refuses its arguments.
pub fn topk_softmax(
    scores: &Tensor,
    top: u32,
    renormalize: bool,
    scale: Option<&Tensor>,
    map: Option<&Tensor>,
    live_tokens: Option<&Tensor>,
    load: Option<&Tensor>,
) -> Result<(Tensor, Tensor)> {
    const OWNER: &str = TopkSoftmaxCall::OWNER;

    let &[tokens, experts] = scores.dims() else {
        return Err(Error::shape(
            OWNER,
            format!("scores of {:?} are not [tokens, experts]", scores.dims()),
        ));
    };
    if top == 0 || top as usize > experts {
        return Err(Error::shape(
            OWNER,
            format!("a top of {top} is outside 1..={experts}"),
        ));
    }
    for (name, table) in [("scale", scale), ("map", map), ("load", load)] {
        if let Some(table) = table
            && table.dims() != [experts]
        {
            return Err(Error::shape(
                OWNER,
                format!(
                    "the {name} is {:?}, and {experts} experts take one entry each",
                    table.dims()
                ),
            ));
        }
    }
    let kept = top as usize;

    compute(TopkSoftmaxCall {
        scores,
        renormalize,
        scale,
        map,
        live_tokens,
        load,
        tokens,
        experts,
        kept,
    })
}

/// A checked call of [`topk_softmax`]: `kept` is its routes a token.
struct TopkSoftmaxCall<'t> {
    scores: &'t Tensor,
    renormalize: bool,
    scale: Option<&'t Tensor>,
    map: Option<&'t Tensor>,
    live_tokens: Option<&'t Tensor>,
    load: Option<&'t Tensor>,
    tokens: usize,
    experts: usize,
    kept: usize,
}

impl TopkSoftmaxCall<'_> {
    const OWNER: &'static str = "topk_softmax";
}

impl Fused for TopkSoftmaxCall<'_> {
    type Output = (Tensor, Tensor);

    fn device(&self) -> &Device {
        self.scores.device()
    }

    fn cpu(self) -> Result<Self::Output> {
        let Self {
            scores,
            renormalize,
            scale,
            map,
            load,
            tokens,
            experts,
            kept,
            ..
        } = self;
        if load.is_some() {
            return Err(Error::Unsupported(
                "topk_softmax: an expert load is device memory a launch adds into, and the CPU \
                 formula keeps none"
                    .to_owned(),
            ));
        }
        let logits = scores.to_dtype(ACCUMULATE)?;
        let shifted = logits
            .broadcast_sub(&logits.max_keepdim(D::Minus1)?)?
            .exp()?;
        let probabilities = shifted.broadcast_div(&shifted.sum_keepdim(D::Minus1)?)?;

        // Descending, with equal probabilities in ascending expert order: the positions of one
        // probability are numbered as a group, and each group is ordered by expert.
        let descending = probabilities.arg_sort_last_dim(false)?;
        let sorted = probabilities.gather(&descending, D::Minus1)?;
        let previous = Tensor::cat(
            &[
                sorted.narrow(D::Minus1, 0, 1)?,
                sorted.narrow(D::Minus1, 0, experts - 1)?,
            ],
            D::Minus1,
        )?;
        let group = sorted
            .ne(&previous)?
            .to_dtype(DType::F64)?
            .cumsum(D::Minus1)?;
        let within = (group.affine(experts as f64, 0.0)? + descending.to_dtype(DType::F64)?)?
            .arg_sort_last_dim(true)?;

        let ids = descending
            .gather(&within, D::Minus1)?
            .narrow(D::Minus1, 0, kept)?
            .contiguous()?;
        let mut weights = probabilities.gather(&ids, D::Minus1)?;
        if renormalize {
            let total = weights
                .sum_keepdim(D::Minus1)?
                .maximum(f64::from(f32::EPSILON))?;
            weights = weights.broadcast_div(&total)?;
        }

        let selected = ids.flatten_all()?;
        if let Some(scale) = scale {
            let factors = scale.to_dtype(ACCUMULATE)?.index_select(&selected, 0)?;
            weights = (weights * factors.reshape((tokens, kept))?)?;
        }
        let ids = match map {
            Some(map) => map.index_select(&selected, 0)?.reshape((tokens, kept))?,
            None => ids,
        };
        Ok((ids, weights))
    }

    fn launch(self) -> Result<Self::Output> {
        let Self {
            scores,
            renormalize,
            scale,
            map,
            live_tokens,
            load,
            tokens,
            kept,
            ..
        } = self;
        let ids = ops::empty((tokens, kept), DType::U32)?;
        let weights = ops::empty((tokens, kept), DType::F32)?;

        ops::call::<TopkSoftmax>(TopkArgs {
            scores: ops::operand(scores)?,
            scale: scale.map(ops::operand).transpose()?,
            ids: ops::operand(&ids)?,
            weights: ops::operand(&weights)?,
            map: map.map(ops::operand).transpose()?,
            live: live_tokens.map(ops::operand).transpose()?,
            load: load.map(ops::operand).transpose()?,
            renormalize,
        })?;
        Ok((ids, weights))
    }
}

/// Groups the routes `ids` by expert: the route maps the grouped products and the combine read,
/// one `[SORT_MAPS, permuted rows]` U32 tensor whose rows are the maps ([`TILE_TO_EXPERT`] to
/// [`NUM_NON_EXITING_TILES`]).
///
/// `ids` is `[tokens, top]` U32 and `weights` the routes' weights, whose element type the
/// kernel is compiled for. `experts` is the router's expert count and `local` the experts this
/// rank holds, a window of them. `live_tokens`, when given, is the `[1]` U32 count of token
/// rows the batch fills; without it every row is live.
///
/// The routes this rank holds are laid out expert by expert in the window's order, each
/// expert's from a tile boundary and in route order (`token · top + route`); an expert with no
/// route takes no tile. There are `max_tiles` tiles of [`ops::moe::TILE`]'s permuted rows for the worst routing
/// of this many routes ([`ops::moe::max_tiles`]), of which a batch fills the leading
/// [`TOTAL_PADDED_TOKENS`].
///
/// On the device the kernel writes the tiles that hold routes and their rows; the entries past
/// them keep what the memory held. The CPU formula writes zeros for those tiles and
/// `u32::MAX` for those rows.
///
/// # Errors
///
/// When `ids` is not `[tokens, top]` U32 with tokens, `weights` is another shape, `local` is
/// not a window of the experts, or the operator refuses its arguments.
pub fn moe_sort(
    ids: &Tensor,
    weights: &Tensor,
    experts: u32,
    local: Range<u32>,
    live_tokens: Option<&Tensor>,
) -> Result<Tensor> {
    const OWNER: &str = MoeSortCall::OWNER;

    let (tokens, top) = routes(OWNER, ids)?;
    if weights.dims() != ids.dims() {
        return Err(Error::shape(
            OWNER,
            format!(
                "route weights of {:?} for route ids of {:?}",
                weights.dims(),
                ids.dims()
            ),
        ));
    }
    if local.is_empty() || local.end > experts {
        return Err(Error::shape(
            OWNER,
            format!(
                "experts {}..{} are not a window of {experts}",
                local.start, local.end
            ),
        ));
    }

    let local_experts = local.end - local.start;
    let tiles = ops::moe::max_tiles(
        tokens as u64,
        top as u64,
        u64::from(local_experts),
        u64::from(TILE.0),
    ) as usize;
    let rows = tiles * TILE.0 as usize;

    compute(MoeSortCall {
        ids,
        weights,
        experts,
        local,
        live_tokens,
        tokens,
        top,
        local_experts,
        tiles,
        rows,
    })
}

/// A checked call of [`moe_sort`]: the maps hold `tiles` tiles of `rows` permuted rows in all.
struct MoeSortCall<'t> {
    ids: &'t Tensor,
    weights: &'t Tensor,
    experts: u32,
    local: Range<u32>,
    live_tokens: Option<&'t Tensor>,
    tokens: usize,
    top: usize,
    local_experts: u32,
    tiles: usize,
    rows: usize,
}

impl MoeSortCall<'_> {
    const OWNER: &'static str = "moe_sort";
}

impl Fused for MoeSortCall<'_> {
    type Output = Tensor;

    fn device(&self) -> &Device {
        self.ids.device()
    }

    fn cpu(self) -> Result<Self::Output> {
        let Self {
            ids,
            local,
            live_tokens,
            tiles,
            rows,
            ..
        } = self;
        sort_formula(ids, &local, live_tokens, (tiles, rows))
    }

    fn launch(self) -> Result<Self::Output> {
        let Self {
            ids,
            weights,
            experts,
            local,
            live_tokens,
            tokens,
            top,
            local_experts,
            tiles,
            rows,
        } = self;
        let maps = ops::empty((SORT_MAPS, rows), DType::U32)?;
        let operand = |row: usize, entries: usize| -> Result<ops::Operand> {
            map_operand(&maps, row, entries)
        };

        ops::call::<MoeSort>(SortArgs {
            ids: ops::operand(ids)?,
            scales: ops::operand(weights)?,
            tile_to_expert: operand(TILE_TO_EXPERT, tiles)?,
            tile_to_limit: operand(TILE_TO_LIMIT, tiles)?,
            expanded_to_permuted: ops::operand(&route_rows(&maps, tokens, top)?)?,
            permuted_to_expanded: operand(PERMUTED_TO_EXPANDED, rows)?,
            permuted_to_token: operand(PERMUTED_TO_TOKEN, rows)?,
            total_padded_tokens: operand(TOTAL_PADDED_TOKENS, 1)?,
            num_non_exiting_tiles: operand(NUM_NON_EXITING_TILES, 1)?,
            live_tokens: live_tokens.map(ops::operand).transpose()?,
            local_offset: local.start,
            experts,
            local_experts,
        })?;
        Ok(maps)
    }
}

/// The weighted sum of each token's routes:
///
/// ```text
/// out[t] = Σ_k weights[t, k] · products[row(t, k)]          over the routes that have a row
/// ```
///
/// in FP32 and in route order, rounded once into `products`' element type. `products` is the
/// `[permuted rows, hidden]` rows of the second product, `weights` the `[tokens, top]` route
/// weights and `maps` the sort's maps of those routes; a route the sort gave no row (its expert
/// is another rank's, or its token row is not live) contributes nothing, so a token with none
/// is zeros. The result is `[tokens, hidden]`.
///
/// `combined`, when given, is where the sums are written and what is returned: the rows an
/// expert exchange lends for the sums this rank's experts return to their tokens' ranks
/// ([`crate::ExpertExchange::combined`]), `[tokens, hidden]` in `products`' element type.
/// Without it the result is a new tensor.
///
/// # Errors
///
/// When the weights are not `[tokens, top]`, the maps are not a sort's of these routes over
/// `products`' rows, `combined` is another shape or type, or the operator refuses its
/// arguments.
pub fn moe_unpermute(
    products: &Tensor,
    maps: &Tensor,
    weights: &Tensor,
    combined: Option<&Tensor>,
) -> Result<Tensor> {
    const OWNER: &str = MoeUnpermuteCall::OWNER;

    let width = columns(OWNER, products)?;
    let (tokens, top) = routes(OWNER, weights)?;
    let (_, rows) = sorted(OWNER, maps, tokens * top)?;
    if products.dims() != [rows, width as usize] {
        return Err(Error::shape(
            OWNER,
            format!("products of {:?} for {rows} permuted rows", products.dims()),
        ));
    }
    if let Some(combined) = combined
        && (combined.dims() != [tokens, width as usize] || combined.dtype() != products.dtype())
    {
        return Err(Error::shape(
            OWNER,
            format!(
                "the lent rows are {} {:?}, and {tokens} tokens of {} products take \
                 [{tokens}, {width}]",
                ops::abi::name(combined.dtype()),
                combined.dims(),
                ops::abi::name(products.dtype())
            ),
        ));
    }

    compute(MoeUnpermuteCall {
        products,
        maps,
        weights,
        combined,
        width,
        tokens,
        top,
        rows,
    })
}

/// A checked call of [`moe_unpermute`]: the extents are its routes' and its maps'.
struct MoeUnpermuteCall<'t> {
    products: &'t Tensor,
    maps: &'t Tensor,
    weights: &'t Tensor,
    combined: Option<&'t Tensor>,
    width: u32,
    tokens: usize,
    top: usize,
    rows: usize,
}

impl MoeUnpermuteCall<'_> {
    const OWNER: &'static str = "moe_unpermute";
}

impl Fused for MoeUnpermuteCall<'_> {
    type Output = Tensor;

    fn device(&self) -> &Device {
        self.products.device()
    }

    fn cpu(self) -> Result<Self::Output> {
        let Self {
            products,
            maps,
            weights,
            combined,
            width,
            tokens,
            top,
            rows,
            ..
        } = self;
        let row = map(maps, EXPANDED_TO_PERMUTED, tokens * top)?;
        let placed = row.lt(rows as f64)?;
        let row = placed.where_cond(&row, &row.zeros_like()?)?;

        let weight =
            (weights.to_dtype(ACCUMULATE)?.flatten_all()? * placed.to_dtype(ACCUMULATE)?)?;
        let sums = products
            .to_dtype(ACCUMULATE)?
            .index_select(&row, 0)?
            .broadcast_mul(&weight.unsqueeze(1)?)?
            .reshape((tokens, top, width as usize))?
            .sum(1)?
            .to_dtype(products.dtype())?;

        match combined {
            Some(combined) => {
                combined.slice_set(&sums, 0, 0)?;
                Ok(combined.clone())
            }
            None => Ok(sums),
        }
    }

    fn launch(self) -> Result<Self::Output> {
        let Self {
            products,
            maps,
            weights,
            combined,
            width,
            tokens,
            top,
            ..
        } = self;
        let out = match combined {
            Some(combined) => combined.clone(),
            None => ops::empty((tokens, width as usize), products.dtype())?,
        };
        ops::call::<MoeUnpermute>(UnpermuteArgs {
            routes: ops::operand(products)?,
            expanded_to_permuted: ops::operand(&route_rows(maps, tokens, top)?)?,
            scales: ops::operand(weights)?,
            out: ops::operand(&out)?,
            // The second product writes one row per permuted row.
            layout: combine::Layout::Permuted,
        })?;
        Ok(out)
    }
}

/// Sends the routes of this rank's tokens to the ranks that hold their experts: `hidden`,
/// `[tokens, hidden]`, with the routes' `ids` (weight rows of the whole group's experts) and
/// `weights`, both `[tokens, top]`. What the rank received stands in `exchange`'s tensors
/// afterwards.
///
/// `live_tokens`, when given, is the `[1]` U32 count of token rows the batch fills. `experts`
/// is the router's expert count and `intermediate` one expert's gated width, which name the
/// kernel. A rank that joins a step with no tokens sends zero rows.
///
/// # Errors
///
/// When the tensors are CPU tensors, more rows are sent than a rank's block holds, or the
/// exchange refuses.
pub fn expert_dispatch(
    hidden: &Tensor,
    ids: &Tensor,
    weights: &Tensor,
    live_tokens: Option<&Tensor>,
    exchange: &ExpertExchange,
    experts: u32,
    intermediate: u32,
) -> Result<()> {
    const OWNER: &str = "expert_dispatch";

    ops::collective::expert_exchange(ExchangeArgs {
        tokens: sent(OWNER, hidden.dims()[0], exchange)?,
        state: ops::operand(hidden)?,
        ids: ops::operand(ids)?,
        weights: ops::operand(weights)?,
        live: live_tokens.map(ops::operand).transpose()?,
        ..exchange_args(
            Mode::Dispatch,
            exchange,
            (experts, intermediate),
            exchange.states.dtype(),
        )?
    })?;
    Ok(())
}

/// Takes back the sums of this rank's `tokens` tokens from the ranks whose experts computed
/// them, rounded once: `[tokens, hidden]` in the exchanged rows' element type.
///
/// Each rank has left the sums of the rows it received in `exchange`'s `combined` rows
/// ([`moe_unpermute`]). `live_tokens`, `experts` and `intermediate` are as [`expert_dispatch`]
/// takes them.
///
/// # Errors
///
/// When the exchange's tensors are CPU tensors, more rows are asked than a rank's block holds,
/// or the exchange refuses.
pub fn expert_combine(
    tokens: usize,
    live_tokens: Option<&Tensor>,
    exchange: &ExpertExchange,
    experts: u32,
    intermediate: u32,
) -> Result<Tensor> {
    const OWNER: &str = "expert_combine";

    let dtype = exchange.states.dtype();
    let out = own_rows(tokens, exchange, dtype)?;

    ops::collective::expert_exchange(ExchangeArgs {
        tokens: sent(OWNER, tokens, exchange)?,
        live: live_tokens.map(ops::operand).transpose()?,
        out: ops::operand(&out)?,
        ..exchange_args(Mode::Combine, exchange, (experts, intermediate), dtype)?
    })?;
    Ok(out)
}

/// The whole expert layer of an expert group in one launch: the routes of this rank's tokens
/// are exchanged, every rank's packed experts run over the rows they receive, and each token's
/// sums come back. The result is `[tokens, hidden]` in `hidden`'s element type.
///
/// `hidden` is encoded first, into the rows `exchange` lends for it (`packed`,
/// `packed_scales`), where the peers' kernels read it. `ids` and `weights` are the
/// `[tokens, top]` routes. `up_gate` and `down` are this rank's stacks in the arrangement the
/// launch reads (each gate block before its up block, the block scales swizzled), and `tables`
/// its three `[local]` FP32 tables in the order the kernel multiplies them in: what
/// dequantizes the first product, what dequantizes the second, and the scale the gated rows are
/// encoded with. `experts` is the router's expert count.
///
/// # Errors
///
/// When the tensors are CPU tensors, more rows are sent than a rank's block holds, or an
/// operator refuses its arguments.
#[expect(
    clippy::too_many_arguments,
    reason = "the launch reads the routes, the lent rows and every operand of the layer's experts"
)]
pub fn expert_exchange_fused(
    hidden: &Tensor,
    ids: &Tensor,
    weights: &Tensor,
    live_tokens: Option<&Tensor>,
    exchange: &ExpertExchange,
    up_gate: &Nvfp4Stack,
    down: &Nvfp4Stack,
    tables: [&Tensor; 3],
    experts: u32,
) -> Result<Tensor> {
    const OWNER: &str = "expert_exchange_fused";

    let tokens = hidden.dims()[0];
    let local = up_gate.values.dims().first().copied().unwrap_or(0).max(1);
    let intermediate = up_gate.values.dims().get(1).copied().unwrap_or(0) / 2;

    // The rows are encoded straight into the rows the transport's peers read, with the encoder
    // the stack's other products take: the encoding is the module's, and the kernel starts
    // from the bytes.
    if tokens > 0 {
        let token_scale = ops::empty(tokens, DType::F32)?;
        let scales = ops::operand(&exchange.packed_scales.narrow(0, 0, tokens)?)?;

        launch_quantize(
            hidden,
            &up_gate.encode_scale,
            Exchange::FUSED_TOKEN_SCALES,
            (
                ops::operand(&exchange.packed.narrow(0, 0, tokens)?)?,
                // The encoder writes each scale's byte, whatever type the transport labels
                // its rows.
                {
                    let mut bytes = scales.clone();
                    bytes.dtype = DType::U8;
                    bytes
                },
                ops::operand(&token_scale)?,
            ),
        )?;
    }

    // The layer's device addresses, as the package's `uniserve_fused_layer` declares them.
    let address = |tensor: &Tensor| -> Result<*const std::ffi::c_void> {
        Ok(ops::operand(tensor)?.ptr.address() as usize as *const std::ffi::c_void)
    };
    let expert_bytes = |tensor: &Tensor| -> Result<i64> {
        i64::try_from(tensor.elem_count() / local)
            .map_err(|_| Error::shape(OWNER, "a scale table beyond i64".to_owned()))
    };
    let [up_gate_alpha, down_alpha, gated_scale] = tables;
    let layer = FusedLayer {
        up_gate: address(&up_gate.values)?,
        up_gate_scales: address(&up_gate.scales)?,
        down: address(&down.values)?,
        down_scales: address(&down.scales)?,
        up_gate_alpha: address(up_gate_alpha)?.cast(),
        down_alpha: address(down_alpha)?.cast(),
        gated_scale: address(gated_scale)?.cast(),
        up_gate_scale_bytes: expert_bytes(&up_gate.scales)?,
        down_scale_bytes: expert_bytes(&down.scales)?,
    };

    let out = own_rows(tokens, exchange, hidden.dtype())?;

    ops::collective::expert_exchange(ExchangeArgs {
        tokens: sent(OWNER, tokens, exchange)?,
        ids: ops::operand(ids)?,
        weights: ops::operand(weights)?,
        live: live_tokens.map(ops::operand).transpose()?,
        out: ops::operand(&out)?,
        fused: Some(layer),
        ..exchange_args(
            Mode::Fused,
            exchange,
            (experts, intermediate as u32),
            hidden.dtype(),
        )?
    })?;
    Ok(out)
}

/// A shared expert's join, in place: `target + sigmoid(gate) · update`, each row's update scaled
/// by the sigmoid of its own logit, in FP32 and rounded once into `target`'s element type.
///
/// `target` and `update` are `[..., columns]` of one element type and `gate` is `[..., 1]` in
/// the same type, one logit per row. `target` is taken by value, updated in its own storage and
/// returned: every tensor that shares its storage sees the sum.
///
/// # Errors
///
/// When `update` is not `target`'s shape and element type, `gate` is not one logit per row,
/// `target` is a strided view, or the operator refuses its arguments.
pub fn sigmoid_gated_add_(target: Tensor, update: &Tensor, gate: &Tensor) -> Result<Tensor> {
    const OWNER: &str = SigmoidGatedAddCall::OWNER;

    columns(OWNER, &target)?;
    same_rows(OWNER, "update", update, &target)?;

    let leading = &target.dims()[..target.rank() - 1];
    let logits = &gate.dims()[..gate.rank().saturating_sub(1)];
    if gate.dims().last() != Some(&1) || logits != leading || gate.dtype() != target.dtype() {
        return Err(Error::shape(
            OWNER,
            format!(
                "the gate is {} {:?}, and rows of {} {:?} take one logit each",
                ops::abi::name(gate.dtype()),
                gate.dims(),
                ops::abi::name(target.dtype()),
                target.dims()
            ),
        ));
    }
    if !target.is_contiguous() {
        return Err(Error::shape(
            OWNER,
            "a strided view has no rows to update in place".to_owned(),
        ));
    }

    compute(SigmoidGatedAddCall {
        target,
        update,
        gate,
    })
}

/// A checked call of [`sigmoid_gated_add_`].
struct SigmoidGatedAddCall<'t> {
    target: Tensor,
    update: &'t Tensor,
    gate: &'t Tensor,
}

impl SigmoidGatedAddCall<'_> {
    const OWNER: &'static str = "sigmoid_gated_add_";
}

impl Fused for SigmoidGatedAddCall<'_> {
    type Output = Tensor;

    fn device(&self) -> &Device {
        self.target.device()
    }

    fn cpu(self) -> Result<Self::Output> {
        let Self {
            target,
            update,
            gate,
            ..
        } = self;
        let scaled = activate(&gate.to_dtype(ACCUMULATE)?, Activation::Sigmoid)?
            .broadcast_mul(&update.to_dtype(ACCUMULATE)?)?;
        let sum = (target.to_dtype(ACCUMULATE)? + scaled)?.to_dtype(target.dtype())?;

        target.slice_set(&sum, 0, 0)?;
        Ok(target)
    }

    fn launch(self) -> Result<Self::Output> {
        let Self {
            target,
            update,
            gate,
        } = self;
        ops::call::<SigmoidGatedAdd>(SigmoidGatedAddArgs {
            target: ops::operand(&as_rows(Self::OWNER, &target)?)?,
            update: ops::operand(&as_rows(Self::OWNER, update)?)?,
            gate: ops::operand(&as_rows(Self::OWNER, gate)?)?,
        })?;
        Ok(target)
    }
}
