//! Shared constants and CPU/device helpers for mixture-of-experts operators.

use std::ops::Range;

use ops::fp4::ValueLayout;
use ops::moe::exchange::Mode;
use ops::moe::{ExchangeArgs, TILE};
use tensor::{D, DType, Device, Tensor};

use crate::capability::ExpertExchange;
use crate::error::{Error, Result};
use crate::functional::activation::Activation;
use crate::functional::common::ACCUMULATE;
use crate::functional::nvfp4::{encoded, integer};

/// The rows of the route maps [`moe_sort`] returns, `[SORT_MAPS, permuted rows]` U32: each row is
/// one map, in its leading entries.
pub const SORT_MAPS: usize = 7;

/// `[tiles]`: the expert each tile's rows belong to, as its index in this rank's window.
pub const TILE_TO_EXPERT: usize = 0;

/// `[tiles]`: the permuted row one past each tile's last live row.
pub const TILE_TO_LIMIT: usize = 1;

/// `[tokens · top]`: the permuted row of each route; `u32::MAX` for a route whose expert this
/// rank does not hold and `u32::MAX - 1` for a route of a token row the batch does not fill.
pub const EXPANDED_TO_PERMUTED: usize = 2;

/// `[permuted rows]`: the route of each permuted row; `u32::MAX` on a tile's padding rows.
pub const PERMUTED_TO_EXPANDED: usize = 3;

/// `[permuted rows]`: the token row each permuted row gathers; `u32::MAX` on padding rows.
pub const PERMUTED_TO_TOKEN: usize = 4;

/// `[1]`: the permuted rows of the tiles that hold routes.
pub const TOTAL_PADDED_TOKENS: usize = 5;

/// `[1]`: the tiles that hold routes.
pub const NUM_NON_EXITING_TILES: usize = 6;

/// The map entry of a route this rank does not hold and of a padding row: the kernels' `-1`.
pub(super) const ABSENT: u32 = u32::MAX;

/// The map entry of a route of a token row the batch does not fill: the kernels' `-2`.
pub(super) const NOT_LIVE: u32 = u32::MAX - 1;

/// The token and route counts of `routes`, a `[tokens, top]` tensor of route ids or weights
/// with at least one token.
pub(super) fn routes(owner: &'static str, routes: &Tensor) -> Result<(usize, usize)> {
    match *routes.dims() {
        [tokens, top] if tokens > 0 && top > 0 => Ok((tokens, top)),
        _ => Err(Error::shape(
            owner,
            format!("routes of {:?} are not [tokens, top]", routes.dims()),
        )),
    }
}

/// The tiles and permuted rows of `maps`, checked to be a sort's maps that hold `routes`
/// routes.
pub(super) fn sorted(owner: &'static str, maps: &Tensor, routes: usize) -> Result<(usize, usize)> {
    match *maps.dims() {
        [SORT_MAPS, rows]
            if maps.dtype() == DType::U32
                && rows >= routes.max(1)
                && rows.is_multiple_of(TILE.0 as usize) =>
        {
            Ok((rows / TILE.0 as usize, rows))
        }
        _ => Err(Error::shape(
            owner,
            format!(
                "route maps of {} {:?} are not a sort's [{SORT_MAPS}, permuted rows] u32 maps of \
                 {routes} routes",
                ops::abi::name(maps.dtype()),
                maps.dims()
            ),
        )),
    }
}

/// The first `entries` entries of the map `row` of `maps`.
pub(super) fn map(maps: &Tensor, row: usize, entries: usize) -> Result<Tensor> {
    Ok(maps.get(row)?.narrow(0, 0, entries)?)
}

/// The kernel argument of the first `entries` entries of the map `row` of `maps`.
pub(super) fn map_operand(maps: &Tensor, row: usize, entries: usize) -> Result<ops::Operand> {
    Ok(ops::operand(&map(maps, row, entries)?)?)
}

/// The permuted row of each route of `maps`, as the `[tokens, top]` matrix the kernels read.
pub(super) fn route_rows(maps: &Tensor, tokens: usize, top: usize) -> Result<Tensor> {
    Ok(map(maps, EXPANDED_TO_PERMUTED, tokens * top)?.reshape((tokens, top))?)
}

/// Refuses an activation the grouped products have no kernel for.
pub(super) fn require_gate(owner: &'static str, activation: Activation) -> Result<()> {
    match activation {
        Activation::Silu | Activation::GeluTanh => Ok(()),
        Activation::Gelu | Activation::Sigmoid => Err(Error::shape(
            owner,
            format!("a grouped expert product gates with silu or gelu_tanh, not {activation}"),
        )),
    }
}

/// Which of the `rows` permuted rows of the CPU `maps` hold a route, as a U8 mask.
pub(super) fn live_rows(maps: &Tensor, rows: usize) -> Result<Tensor> {
    Ok(map(maps, PERMUTED_TO_EXPANDED, rows)?.ne(f64::from(ABSENT))?)
}

/// The expert of each of the `rows` permuted rows of the CPU `maps`, as its index in the
/// stack; zero on the rows that are not `live`.
pub(super) fn row_experts(maps: &Tensor, live: &Tensor, rows: usize) -> Result<Tensor> {
    let row = Tensor::arange(0_u32, rows as u32, &Device::Cpu)?;
    let tile = row.broadcast_div(&integer(TILE.0, &row)?)?;
    let expert = map(maps, TILE_TO_EXPERT, rows / TILE.0 as usize)?.index_select(&tile, 0)?;

    Ok(live.where_cond(&expert, &expert.zeros_like()?)?)
}

/// `product`, `[rows, width]` FP32, with the rows that are not `live` zero.
pub(super) fn zero_padding(product: &Tensor, live: &Tensor) -> Result<Tensor> {
    Ok(product.broadcast_mul(&live.to_dtype(ACCUMULATE)?.unsqueeze(1)?)?)
}

/// `rows`, `[m, k]`, encoded under `encode_scale` and decoded: the FP32 rows a packed product
/// reads, `code · block scale · row factor`.
pub(super) fn decoded_rows(rows: &Tensor, encode_scale: &Tensor) -> Result<Tensor> {
    let (codes, scale) = encoded(rows, encode_scale)?;
    let factor = encode_scale.reshape(())?.recip()?;

    Ok(codes
        .broadcast_mul(&scale.unsqueeze(D::Minus1)?)?
        .broadcast_mul(&factor)?
        .reshape(rows.shape())?)
}

/// Where `layout` stores each of the `rows` rows of a packed matrix, `[rows]` U32: the rows a
/// CPU formula reads back in the matrix's own order.
pub(super) fn stored_order(layout: ValueLayout, rows: usize) -> Result<Tensor> {
    let order: Vec<u32> = (0..rows as u64)
        .map(|row| layout.destination(row, rows as u64) as u32)
        .collect();

    Ok(Tensor::from_vec(order, rows, &Device::Cpu)?)
}

/// One launch of the expert exchange in `mode` over `exchange`'s group, for a block of
/// `experts` experts of `intermediate` gated width whose rows are `dtype`: its shape, with no
/// tensor stated and the transport the context's.
pub(super) fn exchange_args(
    mode: Mode,
    exchange: &ExpertExchange,
    (experts, intermediate): (u32, u32),
    dtype: DType,
) -> Result<ExchangeArgs> {
    let (&[_, hidden], &[_, top]) = (exchange.states.dims(), exchange.ids.dims()) else {
        return Err(Error::shape(
            "expert_exchange",
            format!(
                "the exchange's rows are {:?} with routes of {:?}",
                exchange.states.dims(),
                exchange.ids.dims()
            ),
        ));
    };

    Ok(ExchangeArgs {
        transport: None,
        mode,
        tokens: 0,
        state: ops::Operand::unread(),
        ids: ops::Operand::unread(),
        weights: ops::Operand::unread(),
        live: None,
        out: ops::Operand::unread(),
        fused: None,
        hidden: hidden as u32,
        intermediate,
        top: top as u32,
        experts,
        max_tokens: exchange.rank_rows,
        ranks: exchange.ranks,
        attention: exchange.attention,
        multiprocessors: exchange.multiprocessors,
        dtype,
    })
}

/// `tokens`, the rows one launch of the exchange sends or takes back, as the launch states
/// them: at most one rank's block.
pub(super) fn sent(owner: &'static str, tokens: usize, exchange: &ExpertExchange) -> Result<u32> {
    u32::try_from(tokens)
        .ok()
        .filter(|tokens| *tokens <= exchange.rank_rows)
        .ok_or_else(|| {
            Error::shape(
                owner,
                format!(
                    "the batch has {tokens} tokens, the exchange carries {} per rank",
                    exchange.rank_rows
                ),
            )
        })
}

/// The `[tokens, hidden]` rows of `dtype` an exchange writes this rank's sums into: a new
/// tensor, or no rows of the exchange's own for a rank that joined with no tokens.
pub(super) fn own_rows(tokens: usize, exchange: &ExpertExchange, dtype: DType) -> Result<Tensor> {
    if tokens == 0 {
        return Ok(exchange.combined.narrow(0, 0, 0)?);
    }

    let hidden = exchange.states.dims().last().copied().unwrap_or(0);
    Ok(ops::empty((tokens, hidden), dtype)?)
}

/// The route maps of [`moe_sort`] on CPU tensors, for `tiles` tiles of `rows` permuted rows.
pub(super) fn sort_formula(
    ids: &Tensor,
    local: &Range<u32>,
    live_tokens: Option<&Tensor>,
    (tiles, rows): (usize, usize),
) -> Result<Tensor> {
    let cpu = &Device::Cpu;
    let (tokens, top) = (ids.dims()[0], ids.dims()[1]);
    let count = tokens * top;
    let experts = (local.end - local.start) as usize;
    let tile = f64::from(TILE.0);

    // The arithmetic is F64, which holds every index exactly.
    let route = Tensor::arange(0_f64, count as f64, cpu)?;
    let expert = (ids.flatten_all()?.to_dtype(DType::F64)? - f64::from(local.start))?;

    // A route is live when its token row is one the batch fills, and held when it is live and
    // its expert is one of this rank's.
    let live = match live_tokens {
        Some(live_tokens) => {
            let filled = live_tokens.to_dtype(DType::F64)?.reshape(())?;
            route.broadcast_lt(&filled.affine(top as f64, 0.0)?)?
        }
        None => route.ge(0.0)?,
    };
    let held = ((expert.ge(0.0)? * expert.lt(experts as f64)?)? * &live)?;

    // Each held route's group is its expert; every other route is in one group after them.
    let group = held.where_cond(&expert, &Tensor::full(experts as f64, count, cpu)?)?;
    let group_index = group.to_dtype(DType::U32)?;

    // Per expert: its routes, its whole tiles, and where its tiles and its routes begin.
    let routed = Tensor::zeros(experts + 1, DType::F64, cpu)?
        .scatter_add(&group_index, &Tensor::ones(count, DType::F64, cpu)?, 0)?
        .narrow(0, 0, experts)?;
    let group_tiles = (&routed / tile)?.ceil()?;
    let last_tile = group_tiles.cumsum(0)?;
    let first_tile = (&last_tile - &group_tiles)?;
    let first_row = (&first_tile * tile)?;
    let before = (routed.cumsum(0)? - &routed)?;

    // The routes in permuted order: by group, and by route within one. The sorted position of a
    // held route, less the held routes of the experts before its own, is its place in its
    // expert's rows.
    let order = (group.affine(count as f64, 0.0)? + &route)?.arg_sort_last_dim(true)?;
    let sorted_group = group_index.index_select(&order, 0)?;
    let place = (&route
        - before
            .pad_with_zeros(0, 0, 1)?
            .index_select(&sorted_group, 0)?)?;
    let row = (first_row
        .pad_with_zeros(0, 0, 1)?
        .index_select(&sorted_group, 0)?
        + place)?;

    // A route that is not held is given the row one past the last, which no map keeps.
    let row = held
        .index_select(&order, 0)?
        .where_cond(&row, &Tensor::full(rows as f64, count, cpu)?)?
        .to_dtype(DType::U32)?;

    let permuted_to_expanded = Tensor::full(ABSENT, rows + 1, cpu)?
        .scatter(&row, &order, 0)?
        .narrow(0, 0, rows)?;
    let padding = permuted_to_expanded.eq(f64::from(ABSENT))?;
    let permuted_to_token = padding.where_cond(
        &permuted_to_expanded,
        &permuted_to_expanded.broadcast_div(&integer(top as u32, &permuted_to_expanded)?)?,
    )?;

    let without_row = live.where_cond(
        &Tensor::full(ABSENT, count, cpu)?,
        &Tensor::full(NOT_LIVE, count, cpu)?,
    )?;
    let expanded_to_permuted = held.where_cond(
        &Tensor::zeros(count, DType::U32, cpu)?.scatter(&order, &row, 0)?,
        &without_row,
    )?;

    // A tile belongs to the expert whose tiles span it, and its limit is the end of its own
    // rows or of its expert's routes, whichever comes first.
    let index = Tensor::arange(0_f64, tiles as f64, cpu)?.unsqueeze(1)?;
    let spans = (index.broadcast_ge(&first_tile.unsqueeze(0)?)?
        * index.broadcast_lt(&last_tile.unsqueeze(0)?)?)?
    .to_dtype(DType::F64)?;
    let window = Tensor::arange(0_f64, experts as f64, cpu)?;
    let tile_to_expert = spans.broadcast_mul(&window.unsqueeze(0)?)?.sum(1)?;
    let routes_end = spans
        .broadcast_mul(&(first_row + routed)?.unsqueeze(0)?)?
        .sum(1)?;
    let tile_to_limit = index.squeeze(1)?.affine(tile, tile)?.minimum(&routes_end)?;

    let live_tiles = group_tiles.sum_all()?.reshape(1)?;
    let padded_rows = (&live_tiles * tile)?;

    // The maps, each in the leading entries of its row.
    let entries = |map: Tensor| -> Result<Tensor> {
        let map = map.to_dtype(DType::U32)?;
        let unused = rows - map.elem_count();

        Ok(map.pad_with_zeros(0, 0, unused)?)
    };
    Ok(Tensor::stack(
        &[
            entries(tile_to_expert)?,
            entries(tile_to_limit)?,
            entries(expanded_to_permuted)?,
            entries(permuted_to_expanded)?,
            entries(permuted_to_token)?,
            entries(padded_rows)?,
            entries(live_tiles)?,
        ],
        0,
    )?)
}
