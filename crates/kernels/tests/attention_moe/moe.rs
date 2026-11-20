#![cfg(test)]

//! The expert kernels on the device: the router's top-k, the sort of routes into expert tiles,
//! the two grouped products, dense and encoded, and the combine, each against the operator's
//! definition computed on the CPU.
//!
//! The router's picks and the sort's maps are exact; the router's weights carry the softmax's
//! `experts`-term FP32 reduction and four roundings. A grouped product's row is a dot product
//! of its contraction's length in FP32, rounded once into BF16: two implementations differ by
//! `2γ_n(u_f32)·√n + u_bf16` of the output's largest magnitude, and the activation's envelope
//! gives the absolute part, `2γ_n·(8²·2)`. The combine is a `top`-term reduction.

use crate::support;

use nn::functional::{
    self, Activation, EXPANDED_TO_PERMUTED, NUM_NON_EXITING_TILES, PERMUTED_TO_EXPANDED,
    PERMUTED_TO_TOKEN, TILE_TO_EXPERT, TILE_TO_LIMIT, TOTAL_PADDED_TOKENS,
};
use nn::{DType, Device, Tensor};
use ops::moe::combine::{Layout, MoeUnpermute, UnpermuteArgs};

/// The unit roundoff of FP32 and of BF16.
const U_F32: f64 = 5.960_464_477_539_063e-8;
const U_BF16: f64 = 3.906_25e-3;

/// FP32's machine epsilon, the floor of the router's renormalizing sum.
const FLT_EPSILON: f64 = 1.192_092_895_507_812_5e-7;

/// A map entry the kernels write as `-1`: a route this rank does not hold, a tile's padding.
const ABSENT: u32 = u32::MAX;

/// A map entry the kernels write as `-2`: a route of a token row the batch does not fill.
const NOT_LIVE: u32 = u32::MAX - 1;

/// `γ_n(u)`, the bound of `n` roundings of unit `u`.
fn gamma(n: usize, unit: f64) -> f64 {
    let terms = n as f64 * unit;
    if terms >= 1.0 {
        1.0
    } else {
        terms / (1.0 - terms)
    }
}

/// A generator of fixed seed (xorshift): uniform values in `[0, 1)`, their normals and integers.
struct Draw(u64);

impl Draw {
    fn new(seed: u64) -> Self {
        Self(seed.wrapping_mul(0x9e37_79b9_7f4a_7c15) | 1)
    }

    fn uniform(&mut self) -> f64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        ((self.0 >> 11) as f64 + 0.5) / (1_u64 << 53) as f64
    }

    fn normal(&mut self) -> f64 {
        let (u, v) = (self.uniform(), self.uniform());
        (-2.0 * u.ln()).sqrt() * (2.0 * std::f64::consts::PI * v).cos()
    }

    /// An integer in `[0, below)`.
    fn below(&mut self, below: u32) -> u32 {
        ((self.uniform() * f64::from(below)) as u32).min(below - 1)
    }

    /// `count` normal values times `scale`.
    fn normals(&mut self, count: usize, scale: f64) -> Vec<f32> {
        (0..count).map(|_| (self.normal() * scale) as f32).collect()
    }
}

/// `data` as a CPU tensor of `dims`, rounded into `dtype`.
fn tensor(data: Vec<f32>, dims: &[usize], dtype: DType) -> Tensor {
    Tensor::from_vec(data, dims, &Device::Cpu)
        .unwrap()
        .to_dtype(dtype)
        .unwrap()
}

/// A CPU tensor of `u32` values.
fn indices(data: Vec<u32>, dims: &[usize]) -> Tensor {
    Tensor::from_vec(data, dims, &Device::Cpu).unwrap()
}

/// A CPU tensor's values as FP64.
fn values(tensor: &Tensor) -> Vec<f64> {
    tensor
        .to_device(&Device::Cpu)
        .unwrap()
        .to_dtype(DType::F64)
        .unwrap()
        .flatten_all()
        .unwrap()
        .to_vec1()
        .unwrap()
}

/// A CPU tensor's `u32` values.
fn integers(tensor: &Tensor) -> Vec<u32> {
    tensor.flatten_all().unwrap().to_vec1().unwrap()
}

// ---- The router ------------------------------------------------------------------------------

/// The router's vocabulary, its picks and its token rows.
const EXPERTS: usize = 128;
const TOP: usize = 8;
const ROWS: usize = 4;

/// The router's input and the routing it must produce: `(scores, ids, weights)`.
///
/// The scores are built in BF16, so a tie made in the values is one the kernel sees: row 0's
/// second and third picks are exactly equal, which only the ascending-id rule orders. The
/// reference is the softmax in FP64, the picks descending with equal ones in ascending id order,
/// renormalized over the picks with FP32's epsilon as the sum's floor.
fn pinned() -> (Tensor, Vec<usize>, Vec<f64>) {
    let mut data = Draw::new(20_240_704).normals(ROWS * EXPERTS, 0.5);
    data[0] = 10.0;
    data[1] = 5.0;
    data[2] = 5.0;
    let scores = tensor(data, &[ROWS, EXPERTS], DType::BF16);
    let exact = values(&scores);

    let (mut ids, mut weights) = (Vec::new(), Vec::new());
    for row in exact.chunks(EXPERTS) {
        let maximum = row.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        let exponentials: Vec<f64> = row.iter().map(|score| (score - maximum).exp()).collect();
        let total: f64 = exponentials.iter().sum();
        let probabilities: Vec<f64> = exponentials.iter().map(|value| value / total).collect();

        let mut order: Vec<usize> = (0..EXPERTS).collect();
        order.sort_by(|a, b| {
            probabilities[*b]
                .total_cmp(&probabilities[*a])
                .then(a.cmp(b))
        });
        let picked = &order[..TOP];
        let sum = picked
            .iter()
            .map(|expert| probabilities[*expert])
            .sum::<f64>()
            .max(FLT_EPSILON);
        ids.extend_from_slice(picked);
        weights.extend(picked.iter().map(|expert| probabilities[*expert] / sum));
    }
    (scores, ids, weights)
}

#[test]
fn the_router_routes_the_pinned_input() {
    let Some(mut bench) = support::Bench::open() else {
        return;
    };
    let (scores, ids, weights) = pinned();
    assert_eq!(&ids[1..3], [1, 2], "the tie is ordered by ascending id");

    let scores = bench.upload(&scores);
    let (got_ids, got_weights) =
        bench.run(|| functional::topk_softmax(&scores, TOP as u32, true, None, None, None, None));
    let (got_ids, got_weights) = (
        integers(&bench.download(&got_ids)),
        values(&bench.download(&got_weights)),
    );

    let wrong: Vec<usize> = (0..ids.len())
        .filter(|&at| got_ids[at] as usize != ids[at])
        .collect();
    assert!(
        wrong.is_empty(),
        "{} picks differ, first at {:?}",
        wrong.len(),
        wrong.first()
    );
    let bound = gamma(EXPERTS, U_F32) + 4.0 * U_F32;
    for (at, (got, want)) in got_weights.iter().zip(&weights).enumerate() {
        assert!(
            (got - want).abs() <= bound * want.abs(),
            "weight {at}: {got} for {want}"
        );
    }
}

/// With a map, each pick names the slot the map gives its logical expert, and a row of NaN
/// scores, a bucket's padding, names no slot.
#[test]
fn a_mapped_launch_names_slots_and_a_padding_row_none() {
    let Some(mut bench) = support::Bench::open() else {
        return;
    };
    let (scores, ids, _) = pinned();
    let mut padded = values(&scores)
        .into_iter()
        .map(|value| value as f32)
        .collect::<Vec<_>>();
    padded[(ROWS - 1) * EXPERTS..].fill(f32::NAN);
    let padded = tensor(padded, &[ROWS, EXPERTS], DType::BF16);
    // Logical expert `e` lies in slot `experts - 1 - e`.
    let reversed: Vec<u32> = (0..EXPERTS as u32).rev().collect();

    let (padded, map) = (
        bench.upload(&padded),
        bench.upload(&indices(reversed.clone(), &[EXPERTS])),
    );
    let (got, _) = bench
        .run(|| functional::topk_softmax(&padded, TOP as u32, true, None, Some(&map), None, None));
    let got = integers(&bench.download(&got));

    for at in 0..(ROWS - 1) * TOP {
        assert_eq!(got[at], reversed[ids[at]], "route {at} holds another slot");
    }
    let padding = &got[(ROWS - 1) * TOP..];
    assert!(
        padding.iter().all(|slot| *slot as usize >= EXPERTS),
        "the padding row names {padding:?}"
    );
}

/// Each route of a live row adds one to its logical expert's counter, whatever slot the map
/// names; two launches add twice, as two replays of one graph do.
#[test]
fn the_load_counts_each_live_route_by_its_logical_expert() {
    let Some(mut bench) = support::Bench::open() else {
        return;
    };
    let (scores, ids, _) = pinned();
    let reversed: Vec<u32> = (0..EXPERTS as u32).rev().collect();
    let live = ROWS - 1;

    let scores = bench.upload(&scores);
    let map = bench.upload(&indices(reversed, &[EXPERTS]));
    let count = bench.upload(&indices(vec![live as u32], &[1]));
    let load = bench.upload(&Tensor::zeros(EXPERTS, DType::I64, &Device::Cpu).unwrap());
    for _ in 0..2 {
        bench.run(|| {
            functional::topk_softmax(
                &scores,
                TOP as u32,
                true,
                None,
                Some(&map),
                Some(&count),
                Some(&load),
            )
        });
    }
    let counted: Vec<i64> = bench.download(&load).to_vec1().unwrap();

    let mut expected = vec![0_i64; EXPERTS];
    for expert in &ids[..live * TOP] {
        expected[*expert] += 2;
    }
    assert_eq!(counted, expected);
}

// ---- The sort --------------------------------------------------------------------------------

/// The tile the grouped products read.
const TILE: usize = 128;

/// The sort's tables, as `moe_sort` writes them in TensorRT-LLM's routing order.
struct Sort {
    tile_to_expert: Vec<u32>,
    tile_to_limit: Vec<u32>,
    expanded_to_permuted: Vec<u32>,
    permuted_to_expanded: Vec<u32>,
    permuted_to_token: Vec<u32>,
    padded: usize,
    tiles: usize,
}

/// The order of `ids`' routes over the window `[offset, offset + local)` with `live` token
/// rows: routes grouped by local expert, each expert's rows in ascending route order and whole
/// tiles, each tile's limit the end of its live rows counted over the whole routing, `ABSENT` for
/// a route the window does not hold and a padding row, `NOT_LIVE` for a route of a row past
/// `live`.
fn sort_order(ids: &[u32], top: usize, local: usize, offset: u32, live: Option<usize>) -> Sort {
    let tokens = ids.len() / top;
    let live = live.unwrap_or(tokens);
    let held = |expert: u32| expert.checked_sub(offset).filter(|e| (*e as usize) < local);

    let mut counts = vec![0_usize; local];
    for token in 0..live {
        for &expert in &ids[token * top..(token + 1) * top] {
            if let Some(local) = held(expert) {
                counts[local as usize] += 1;
            }
        }
    }
    let first_tile: Vec<usize> = counts
        .iter()
        .scan(0, |running, count| {
            let first = *running;
            *running += count.div_ceil(TILE);
            Some(first)
        })
        .collect();
    let tiles: usize = counts.iter().map(|count| count.div_ceil(TILE)).sum();

    let (mut tile_to_expert, mut tile_to_limit) = (vec![0; tiles], vec![0; tiles]);
    for (expert, count) in counts.iter().enumerate() {
        for index in 0..count.div_ceil(TILE) {
            let at = first_tile[expert] + index;
            tile_to_expert[at] = expert as u32;
            tile_to_limit[at] = ((at + 1) * TILE).min(first_tile[expert] * TILE + count) as u32;
        }
    }

    let mut expanded_to_permuted = vec![ABSENT; tokens * top];
    let mut permuted_to_expanded = vec![ABSENT; tiles * TILE];
    let mut permuted_to_token = vec![ABSENT; tiles * TILE];
    let mut filled = vec![0_usize; local];
    for token in 0..tokens {
        for route in 0..top {
            let expanded = token * top + route;
            if token >= live {
                expanded_to_permuted[expanded] = NOT_LIVE;
                continue;
            }
            if let Some(expert) = held(ids[expanded]) {
                let expert = expert as usize;
                let row = first_tile[expert] * TILE + filled[expert];
                filled[expert] += 1;
                expanded_to_permuted[expanded] = row as u32;
                permuted_to_expanded[row] = expanded as u32;
                permuted_to_token[row] = token as u32;
            }
        }
    }
    Sort {
        tile_to_expert,
        tile_to_limit,
        expanded_to_permuted,
        permuted_to_expanded,
        permuted_to_token,
        padded: tiles * TILE,
        tiles,
    }
}

/// The leading `length` entries of map `row` of a sort's `[7, rows]` maps.
fn map_row(maps: &[u32], rows: usize, row: usize, length: usize) -> &[u32] {
    &maps[row * rows..row * rows + length]
}

#[test]
fn every_output_of_the_sort_is_the_routing_order() {
    let Some(mut bench) = support::Bench::open() else {
        return;
    };
    const TOKENS: usize = 64;

    let mut draw = Draw::new(0);
    let ids: Vec<u32> = (0..TOKENS * TOP)
        .map(|_| draw.below(EXPERTS as u32))
        .collect();
    let weights: Vec<f32> = (0..TOKENS * TOP).map(|_| draw.uniform() as f32).collect();
    let (device_ids, device_weights) = (
        bench.upload(&indices(ids.clone(), &[TOKENS, TOP])),
        bench.upload(&tensor(weights, &[TOKENS, TOP], DType::F32)),
    );

    // Every route held and every row live; 40 live rows of 64; a window of 64 experts from 32.
    for (local, offset, live) in [(128, 0, None), (128, 0, Some(40)), (64, 32, None)] {
        let count = live.map(|live: usize| bench.upload(&indices(vec![live as u32], &[1])));
        let maps = bench.run(|| {
            functional::moe_sort(
                &device_ids,
                &device_weights,
                EXPERTS as u32,
                offset..offset + local as u32,
                count.as_ref(),
            )
        });
        let rows = maps.dims()[1];
        let maps = integers(&bench.download(&maps));
        let expected = sort_order(&ids, TOP, local, offset, live);

        let case = format!("local {local} offset {offset} live {live:?}");
        assert_eq!(
            map_row(&maps, rows, TOTAL_PADDED_TOKENS, 1),
            [expected.padded as u32],
            "{case}"
        );
        assert_eq!(
            map_row(&maps, rows, NUM_NON_EXITING_TILES, 1),
            [expected.tiles as u32],
            "{case}"
        );
        for (row, expected, length) in [
            (TILE_TO_EXPERT, &expected.tile_to_expert, expected.tiles),
            (TILE_TO_LIMIT, &expected.tile_to_limit, expected.tiles),
            (
                EXPANDED_TO_PERMUTED,
                &expected.expanded_to_permuted,
                TOKENS * TOP,
            ),
            (
                PERMUTED_TO_EXPANDED,
                &expected.permuted_to_expanded,
                expected.padded,
            ),
            (
                PERMUTED_TO_TOKEN,
                &expected.permuted_to_token,
                expected.padded,
            ),
        ] {
            assert_eq!(
                map_row(&maps, rows, row, length),
                &expected[..length],
                "{case}: map {row}"
            );
        }
    }
}

// ---- The grouped products --------------------------------------------------------------------

/// The products' shapes: the hidden and the expert widths, and the tokens a case routes.
const HIDDEN: usize = 512;
const INTERMEDIATE: usize = 256;
const TOKENS: usize = 64;

/// `[tokens, top]` routes over `experts`, each token's experts distinct, with the expert `emptied`
/// given no route and route `[0, 0]` dead (`u32::MAX`), so the sort holds an expert without a tile
/// and tiles that are partly filled.
fn routed(draw: &mut Draw, tokens: usize, experts: usize, emptied: u32) -> Vec<u32> {
    let mut routes = Vec::with_capacity(tokens * TOP);
    for _ in 0..tokens {
        let mut picked: Vec<u32> = Vec::with_capacity(TOP);
        while picked.len() < TOP {
            let expert = draw.below(experts as u32);
            if expert != emptied && !picked.contains(&expert) {
                picked.push(expert);
            }
        }
        routes.extend(picked);
    }
    routes[0] = ABSENT;
    routes
}

/// The sort of `routes` over `experts` on the CPU, the maps both a device product and the
/// reference read.
fn cpu_sort(routes: &[u32], experts: usize) -> (Tensor, Sort) {
    let tokens = routes.len() / TOP;
    let ids = indices(routes.to_vec(), &[tokens, TOP]);
    let weights = Tensor::ones((tokens, TOP), DType::F32, &Device::Cpu).unwrap();
    let local = 0..experts as u32;
    let maps = functional::moe_sort(&ids, &weights, experts as u32, local, None).unwrap();
    (maps, sort_order(routes, TOP, experts, 0, None))
}

/// A product's bound over a contraction of `n`: the relative term, held against the output's
/// largest magnitude, and the activation envelope's absolute term.
fn product_bound(n: usize) -> (f64, f64) {
    let gamma = gamma(n, U_F32);
    (
        2.0 * gamma * (n as f64).sqrt() + U_BF16,
        2.0 * gamma * (8.0 * 8.0 * 2.0),
    )
}

/// Holds each held route's row of `out` (`[rows, width]`) to `expected` (`[routes, width]`, route
/// order) under `bound`.
fn routes_within(
    out: &[f64],
    expected: &[f64],
    sort: &Sort,
    width: usize,
    (relative, absolute): (f64, f64),
    what: &str,
) {
    let held: Vec<usize> = (0..sort.expanded_to_permuted.len())
        .filter(|route| sort.expanded_to_permuted[*route] != ABSENT)
        .collect();
    let peak = held
        .iter()
        .flat_map(|route| &expected[route * width..(route + 1) * width])
        .fold(0.0_f64, |peak, value| peak.max(value.abs()));
    let allowed = absolute + relative * peak;
    for route in held {
        let row = sort.expanded_to_permuted[route] as usize;
        for column in 0..width {
            let (got, want) = (out[row * width + column], expected[route * width + column]);
            // An unwritten row reads as NaN in a captured replay, which this comparison fails.
            assert!(
                (got - want).abs() <= allowed,
                "{what}: route {route} column {column}: {got} for {want}, beyond {allowed}"
            );
        }
    }
}

/// `x · w` over `n` elements, in FP64.
fn dot(x: &[f64], w: &[f64]) -> f64 {
    x.iter().zip(w).map(|(a, b)| a * b).sum()
}

/// The gated product writes each held route's row, `silu(gate) · up` of its token and expert,
/// directly and replayed from a captured graph.
#[test]
fn the_gated_product_writes_the_live_rows_within_its_bound() {
    let Some(mut bench) = support::Bench::open() else {
        return;
    };
    let mut draw = Draw::new(1);
    let routes = routed(&mut draw, TOKENS, EXPERTS, 7);
    let hidden = tensor(
        draw.normals(TOKENS * HIDDEN, 0.5),
        &[TOKENS, HIDDEN],
        DType::BF16,
    );
    let weights = tensor(
        draw.normals(EXPERTS * 2 * INTERMEDIATE * HIDDEN, 0.05),
        &[EXPERTS, 2 * INTERMEDIATE, HIDDEN],
        DType::BF16,
    );
    let (maps, sort) = cpu_sort(&routes, EXPERTS);
    assert!(
        sort.tile_to_limit
            .iter()
            .enumerate()
            .any(|(tile, limit)| (*limit as usize) < (tile + 1) * TILE)
    );

    let (x, w) = (values(&hidden), values(&weights));
    let mut expected = vec![0.0; TOKENS * TOP * INTERMEDIATE];
    for (route, expert) in routes.iter().enumerate() {
        if *expert == ABSENT {
            continue;
        }
        let token = &x[route / TOP * HIDDEN..(route / TOP + 1) * HIDDEN];
        let stack = &w[*expert as usize * 2 * INTERMEDIATE * HIDDEN..];
        for column in 0..INTERMEDIATE {
            let up = dot(token, &stack[column * HIDDEN..(column + 1) * HIDDEN]);
            let gate = dot(
                token,
                &stack[(INTERMEDIATE + column) * HIDDEN..(INTERMEDIATE + column + 1) * HIDDEN],
            );
            expected[route * INTERMEDIATE + column] = gate / (1.0 + (-gate).exp()) * up;
        }
    }

    let (hidden, weights) = (bench.upload(&hidden), bench.upload(&weights));
    let (ids, maps) = (
        bench.upload(&indices(routes, &[TOKENS, TOP])),
        bench.upload(&maps),
    );
    let forward = || functional::gather_gemm(&hidden, &weights, &ids, &maps, Activation::Silu);
    for captured in [false, true] {
        let out = if captured {
            bench.run_captured(forward)
        } else {
            bench.run(forward)
        };
        let out = values(&bench.download(&out));
        routes_within(
            &out,
            &expected,
            &sort,
            INTERMEDIATE,
            product_bound(HIDDEN),
            &format!("captured {captured}"),
        );
    }
}

/// The second product writes each held route's row, its expert's weight times the row the sort
/// placed it at, directly and replayed from a captured graph.
#[test]
fn each_route_s_row_holds_its_second_product_within_its_bound() {
    let Some(mut bench) = support::Bench::open() else {
        return;
    };
    let mut draw = Draw::new(2);
    let routes = routed(&mut draw, TOKENS, EXPERTS, 11);
    let (maps, sort) = cpu_sort(&routes, EXPERTS);
    let rows = maps.dims()[1];
    let gated = tensor(
        draw.normals(rows * INTERMEDIATE, 0.5),
        &[rows, INTERMEDIATE],
        DType::BF16,
    );
    let weights = tensor(
        draw.normals(EXPERTS * HIDDEN * INTERMEDIATE, 0.05),
        &[EXPERTS, HIDDEN, INTERMEDIATE],
        DType::BF16,
    );

    let (g, w) = (values(&gated), values(&weights));
    let mut expected = vec![0.0; TOKENS * TOP * HIDDEN];
    for (route, expert) in routes.iter().enumerate() {
        if *expert == ABSENT {
            continue;
        }
        let row = sort.expanded_to_permuted[route] as usize;
        let row = &g[row * INTERMEDIATE..(row + 1) * INTERMEDIATE];
        let down = &w[*expert as usize * HIDDEN * INTERMEDIATE..];
        for column in 0..HIDDEN {
            expected[route * HIDDEN + column] = dot(
                row,
                &down[column * INTERMEDIATE..(column + 1) * INTERMEDIATE],
            );
        }
    }

    let (gated, weights) = (bench.upload(&gated), bench.upload(&weights));
    let (ids, maps) = (
        bench.upload(&indices(routes, &[TOKENS, TOP])),
        bench.upload(&maps),
    );
    let forward = || functional::route_gemm(&gated, &weights, &ids, &maps);
    for captured in [false, true] {
        let out = if captured {
            bench.run_captured(forward)
        } else {
            bench.run(forward)
        };
        let out = values(&bench.download(&out));
        routes_within(
            &out,
            &expected,
            &sort,
            HIDDEN,
            product_bound(INTERMEDIATE),
            &format!("captured {captured}"),
        );
    }
}

/// The encoded products compute on the device what their formula computes on the CPU, over
/// packed stacks of whole tiles, directly and replayed from a captured graph: each live row within
/// the dense product's bound and a code one step apart, which the encodings of the CPU's formula
/// and the device's encoder may differ by. The second product reads the CPU's gated rows, so each
/// side is held on its own.
#[test]
fn the_encoded_products_compute_on_the_device_what_they_compute_on_the_cpu() {
    use nn::quantization::Nvfp4Stack;
    use ops::fp4::ScaleLayout;
    use ops::moe::grouped::WEIGHT_SCALE_LAYOUT;

    // Few experts keep the sort's bound on its rows, and so the CPU formula's work, small.
    const EXPERTS: usize = 16;
    const HIDDEN: usize = 2048;
    const INTERMEDIATE: usize = 256;

    let Some(mut bench) = support::Bench::open() else {
        return;
    };
    let mut draw = Draw::new(3);
    let routes = routed(&mut draw, TOKENS, EXPERTS, 5);
    let (maps, sort) = cpu_sort(&routes, EXPERTS);

    // A packed stack of `rows × columns` per expert: random codes, block scales between 2⁻⁴ and
    // 2⁻¹ in the swizzled table, and tensor scales between one half and three halves.
    let stack = |draw: &mut Draw, rows: usize, columns: usize, projections: usize| {
        let values: Vec<u8> = (0..EXPERTS * rows * columns / 2)
            .map(|_| draw.below(256) as u8)
            .collect();
        let [scale_rows, scale_columns] = WEIGHT_SCALE_LAYOUT.shape(rows as u64, columns as u64);
        let (scale_rows, scale_columns) = (scale_rows as usize, scale_columns as usize);
        let scales: Vec<u8> = (0..EXPERTS * scale_rows * scale_columns)
            .map(|_| 0x20 + draw.below(0x18) as u8)
            .collect();
        let global: Vec<f32> = (0..projections * EXPERTS)
            .map(|_| 0.5 + draw.uniform() as f32)
            .collect();
        Nvfp4Stack {
            values: Tensor::from_raw_buffer(
                &values,
                DType::U8,
                &[EXPERTS, rows, columns / 2],
                &Device::Cpu,
            )
            .unwrap(),
            scales: Tensor::from_raw_buffer(
                &scales,
                DType::F8E4M3,
                &[EXPERTS, scale_rows, scale_columns],
                &Device::Cpu,
            )
            .unwrap(),
            global_scale: Tensor::from_vec(global, (projections, EXPERTS), &Device::Cpu).unwrap(),
            layout: ScaleLayout::Swizzled128X4,
            encode_scale: Tensor::new(&[1.0_f32], &Device::Cpu).unwrap(),
            input_scale: None,
            activation_scale: 1.0,
        }
    };
    let up_gate = stack(&mut draw, 2 * INTERMEDIATE, HIDDEN, 2);
    let down = stack(&mut draw, HIDDEN, INTERMEDIATE, 1);
    let hidden = tensor(
        draw.normals(TOKENS * HIDDEN, 0.5),
        &[TOKENS, HIDDEN],
        DType::BF16,
    );

    // The CPU formulas, in route order.
    let gated =
        functional::gather_gemm_nvfp4(&hidden, &up_gate, &maps, Activation::Silu, TOP as u32)
            .unwrap();
    let product = functional::route_gemm_nvfp4(&gated, &down, &maps, TOKENS, TOP as u32).unwrap();
    let in_route_order = |out: &[f64], width: usize| -> Vec<f64> {
        let mut ordered = vec![0.0; TOKENS * TOP * width];
        for (route, row) in sort.expanded_to_permuted.iter().enumerate() {
            if *row != ABSENT {
                let row = *row as usize;
                ordered[route * width..(route + 1) * width]
                    .copy_from_slice(&out[row * width..(row + 1) * width]);
            }
        }
        ordered
    };
    let expected_gated = in_route_order(&values(&gated), INTERMEDIATE);
    let expected_product = in_route_order(&values(&product), HIDDEN);

    let upload = |bench: &mut support::Bench, stack: &Nvfp4Stack| Nvfp4Stack {
        values: bench.upload(&stack.values),
        scales: bench.upload(&stack.scales),
        global_scale: bench.upload(&stack.global_scale),
        layout: stack.layout,
        encode_scale: bench.upload(&stack.encode_scale),
        input_scale: None,
        activation_scale: stack.activation_scale,
    };
    let (up_gate, down) = (upload(&mut bench, &up_gate), upload(&mut bench, &down));
    let (hidden, gated, maps) = (
        bench.upload(&hidden),
        bench.upload(&gated),
        bench.upload(&maps),
    );

    // A code one step apart moves a product by a step of its block, so each side is held to the
    // dense bound plus one E2M1 step of the largest block a row reads: a sixteenth of the peak.
    let first =
        || functional::gather_gemm_nvfp4(&hidden, &up_gate, &maps, Activation::Silu, TOP as u32);
    let second = || functional::route_gemm_nvfp4(&gated, &down, &maps, TOKENS, TOP as u32);
    for captured in [false, true] {
        let (first, second) = if captured {
            (bench.run_captured(first), bench.run_captured(second))
        } else {
            (bench.run(first), bench.run(second))
        };
        let (relative, absolute) = product_bound(HIDDEN);
        routes_within(
            &values(&bench.download(&first)),
            &expected_gated,
            &sort,
            INTERMEDIATE,
            (relative + 1.0 / 16.0, absolute),
            &format!("gated, captured {captured}"),
        );
        let (relative, absolute) = product_bound(INTERMEDIATE);
        routes_within(
            &values(&bench.download(&second)),
            &expected_product,
            &sort,
            HIDDEN,
            (relative + 1.0 / 16.0, absolute),
            &format!("second, captured {captured}"),
        );
    }
}

// ---- The combine -----------------------------------------------------------------------------

/// The combine is the operator's sum in route order over the routes the map names: a dropped
/// route beside visible ones, a token with none, dropped routes in the middle of the list,
/// nothing dropped, and rows no map entry names holding NaN, which must not reach the output.
#[test]
fn the_combine_is_the_operators_sum_in_route_order() {
    let Some(mut bench) = support::Bench::open() else {
        return;
    };
    const TOKENS: usize = 256;
    const HIDDEN: usize = 2048;
    let rows = TOKENS * TOP;

    type Dropped = fn(usize, usize) -> bool;
    let cases: [(&str, Dropped, bool); 4] = [
        (
            "dropped routes and a token with none",
            |token, route| route == TOP - 1 || (route == 0 && token % 3 == 0) || token == 0,
            false,
        ),
        ("nothing dropped", |_, _| false, false),
        (
            "middle routes dropped",
            |_, route| (1..TOP - 1).contains(&route) && route % 2 == 1,
            false,
        ),
        ("unnamed rows poisoned", |_, route| route == TOP - 1, true),
    ];
    for (case, dropped, poisoned) in cases {
        let mut draw = Draw::new(4);
        let mut products = draw.normals(rows * HIDDEN, 0.5);
        let scales = draw.normals(TOKENS * TOP, 0.5);
        // A permutation of the rows, so a kernel that read `t · top + k` in place of the map reads
        // the wrong route on almost every entry.
        let mut permutation: Vec<u32> = (0..rows as u32).collect();
        for at in (1..rows).rev() {
            permutation.swap(at, draw.below(at as u32 + 1) as usize);
        }
        let mut map = permutation.clone();
        for token in 0..TOKENS {
            for route in 0..TOP {
                if dropped(token, route) {
                    map[token * TOP + route] = ABSENT;
                }
            }
        }
        if poisoned {
            let mut named = vec![false; rows];
            for row in map.iter().filter(|row| **row != ABSENT) {
                named[*row as usize] = true;
            }
            for (row, named) in named.iter().enumerate() {
                if !named {
                    products[row * HIDDEN..(row + 1) * HIDDEN].fill(f32::NAN);
                }
            }
        }
        let products = tensor(products, &[rows, HIDDEN], DType::BF16);
        let scales = tensor(scales, &[TOKENS, TOP], DType::F32);
        let (p, s) = (values(&products), values(&scales));

        // The operator's sum, in route order, in FP32, rounded once.
        let mut sums = vec![0.0_f32; TOKENS * HIDDEN];
        for token in 0..TOKENS {
            for column in 0..HIDDEN {
                let mut sum = 0.0_f32;
                for route in 0..TOP {
                    let row = map[token * TOP + route];
                    if row != ABSENT {
                        sum += (p[row as usize * HIDDEN + column] * s[token * TOP + route]) as f32;
                    }
                }
                sums[token * HIDDEN + column] = sum;
            }
        }
        let expected = values(&tensor(sums, &[TOKENS, HIDDEN], DType::BF16));

        let (device_products, device_scales) = (bench.upload(&products), bench.upload(&scales));
        let device_map = bench.upload(&indices(map.clone(), &[TOKENS, TOP]));
        let out = bench.run(|| {
            let out = ops::empty((TOKENS, HIDDEN), DType::BF16)?;
            ops::call::<MoeUnpermute>(UnpermuteArgs {
                routes: ops::operand(&device_products)?,
                expanded_to_permuted: ops::operand(&device_map)?,
                scales: ops::operand(&device_scales)?,
                out: ops::operand(&out)?,
                layout: Layout::Permuted,
            })?;
            Ok(out)
        });
        let got = values(&bench.download(&out));
        let after = values(&bench.download(&device_products));
        assert!(
            p.iter()
                .zip(&after)
                .all(|(a, b)| a.to_bits() == b.to_bits()),
            "{case}: the combine wrote into its routes"
        );

        let empty: Vec<bool> = (0..TOKENS)
            .map(|token| (0..TOP).all(|route| map[token * TOP + route] == ABSENT))
            .collect();
        let relative = 2.0 * gamma(TOP, U_F32) * (TOP as f64).sqrt() + U_BF16;
        let peak = (0..TOKENS)
            .filter(|token| !empty[*token])
            .flat_map(|token| &expected[token * HIDDEN..(token + 1) * HIDDEN])
            .fold(0.0_f64, |peak, value| peak.max(value.abs()));
        for token in 0..TOKENS {
            for column in 0..HIDDEN {
                let (got, want) = (
                    got[token * HIDDEN + column],
                    expected[token * HIDDEN + column],
                );
                if empty[token] {
                    assert_eq!(
                        got, 0.0,
                        "{case}: token {token} has no route and wrote {got}"
                    );
                } else {
                    assert!(
                        (got - want).abs() <= relative * peak,
                        "{case}: [{token}, {column}]: {got} for {want}"
                    );
                }
            }
        }
    }
}
