//! The operators DeepSeek-V4 computes beyond the base's, each with its Triton program
//! (`deepseek_v4.py`): the block-scaled products, the routed experts, the hyper-connections and
//! the attention over a request's overwritten state.
//!
//! Each operator is declared here with its kernel, and the model calls it with [`run`]. A
//! start's generation holds no kernel a module registers for an operator of its own (`generation
//! 1 holds no kernel of <operator>`); it holds the module's kernel of the base's `add_rms_norm`.
//! So [`run`] makes each call one call of `add_rms_norm`, shown the operator's first read
//! tensor and its written one, whose kernel this package registers ([`register`]) and which
//! launches the operator's kernel on the call's own arguments.

use std::cell::Cell;

use uniserve::compute::{self, Arg, Constant, File, Grid, Source, Value};
use uniserve::ops::{AddRmsNorm, AddRmsNormArgs, Kernel, Op, call};
use uniserve::tensor::{DType, Tensor};
use uniserve::{Error, Result, register};

/// The programs' source, `deepseek_v4.py`.
const TEXT: &str = include_str!("deepseek_v4.py");

/// The programs, each the function of its operator's name in a module of that name: one source,
/// the file named for each.
const PROGRAMS: &[&str] = &[
    "block_linear",
    "swiglu",
    "route",
    "align",
    "expert_up",
    "expert_down",
    "combine",
    "add_round",
    "hc_mix",
    "hc_weights",
    "hc_reduce",
    "hc_post",
    "hc_head",
    "hc_expand",
    "rope_heads",
    "key_prepare",
    "compress",
    "attend",
    "commit",
];

/// The files of every program's module.
const FILES: [File; 19] = {
    let mut files = [File {
        path: "",
        text: TEXT,
    }; 19];
    let paths = [
        "block_linear.py",
        "swiglu.py",
        "route.py",
        "align.py",
        "expert_up.py",
        "expert_down.py",
        "combine.py",
        "add_round.py",
        "hc_mix.py",
        "hc_weights.py",
        "hc_reduce.py",
        "hc_post.py",
        "hc_head.py",
        "hc_expand.py",
        "rope_heads.py",
        "key_prepare.py",
        "compress.py",
        "attend.py",
        "commit.py",
    ];
    let mut index = 0;
    while index < 19 {
        files[index].path = paths[index];
        index += 1;
    }
    files
};

/// Triton's pointer type of a tensor's elements. Every operand is a tensor the base allocated or
/// a weight, whose rows start on sixteen-byte bounds.
fn pointer(tensor: &Tensor) -> Value {
    let name = match tensor.dtype() {
        DType::Bf16 => "*bf16",
        DType::F16 => "*fp16",
        DType::F32 => "*fp32",
        DType::Fp8 => "*fp8e4nv",
        DType::I32 => "*i32",
        DType::I64 => "*i64",
        DType::U32 => "*u32",
        DType::U8 => "*u8",
    };
    Value::Type {
        name,
        aligned: true,
    }
}

/// One launch argument of a program, in its parameter order, by its parameter's name.
enum Param<'a> {
    Read(&'static str, &'a Tensor),
    Write(&'static str, &'a mut Tensor),
    /// An `i64`.
    Int(&'static str, usize),
    /// An `fp32`.
    Float(&'static str, f32),
}

/// Compiles the Triton function `kernel` for its arguments' types and `constants` (its
/// `constexpr` parameters and launch options), and launches it over `grid`.
fn launch(
    kernel: &'static str,
    params: Vec<Param<'_>>,
    constants: &[Constant],
    grid: [usize; 3],
) -> Result<()> {
    let mut compiled: Vec<Constant> = constants.to_vec();
    let mut arguments = Vec::with_capacity(params.len());
    for param in params {
        match param {
            Param::Read(name, tensor) => {
                compiled.push((name, pointer(tensor)));
                arguments.push(Arg::Read(tensor));
            }
            Param::Write(name, tensor) => {
                compiled.push((name, pointer(tensor)));
                arguments.push(Arg::Write(tensor));
            }
            Param::Int(name, value) => {
                compiled.push((
                    name,
                    Value::Type {
                        name: "i64",
                        aligned: value % 16 == 0,
                    },
                ));
                arguments.push(Arg::Integer(value));
            }
            Param::Float(name, value) => {
                compiled.push((
                    name,
                    Value::Type {
                        name: "fp32",
                        aligned: false,
                    },
                ));
                arguments.push(Arg::Float(value));
            }
        }
    }

    let index = PROGRAMS
        .iter()
        .position(|program| *program == kernel)
        .ok_or_else(|| Error::new(format!("no program `{kernel}`")))?;
    let source = Source::Triton {
        files: std::slice::from_ref(&FILES[index]),
        module: PROGRAMS[index],
        kernel,
    };
    let module = compute::module(source, &compiled)?;
    compute::launch(&module, Grid { blocks: grid }, &mut arguments)
}

/// A program's warps.
fn warps(count: i64) -> Constant {
    ("num_warps", Value::Integer(count))
}

/// Declares an operator of named fields, in the order its kernel reads them: `read`
/// (`&Tensor`), `write` (`&mut Tensor`), `float` (`f32`) and `integer` (`usize`).
macro_rules! operator {
    (
        $(#[$meta:meta])*
        $op:ident, $args:ident = $name:literal {
            $($(#[$field_meta:meta])* $field:ident: $kind:ident),* $(,)?
        }
    ) => {
        $(#[$meta])*
        pub struct $op;

        #[doc = concat!("The arguments of [`", stringify!($op), "`].")]
        pub struct $args<'a> {
            $($(#[$field_meta])* pub $field: operator!(@type 'a, $kind),)*
        }

        impl Op for $op {
            const NAME: &'static str = $name;
            type Args<'a> = $args<'a>;

            fn arguments<'a>(arguments: &'a mut $args<'_>) -> Vec<Arg<'a>> {
                vec![$(operator!(@arg $kind, arguments.$field)),*]
            }
        }
    };

    (@type $lifetime:lifetime, read) => { &$lifetime Tensor };
    (@type $lifetime:lifetime, write) => { &$lifetime mut Tensor };
    (@type $lifetime:lifetime, float) => { f32 };
    (@type $lifetime:lifetime, integer) => { usize };

    (@arg read, $value:expr) => { Arg::Read($value) };
    (@arg write, $value:expr) => { Arg::Write(&mut *$value) };
    (@arg float, $value:expr) => { Arg::Float($value) };
    (@arg integer, $value:expr) => { Arg::Integer($value) };
}

operator! {
    /// `out[:, g] = x[:, g] · weight[g]ᵀ` for each of `groups` groups of `x`'s columns and
    /// `weight`'s rows: a 16-bit weight, or an E4M3 weight with one E8M0 scale a 128 × 128
    /// block (`scale`), whose product quantizes each row's 128 activations of a block to E4M3
    /// at a power-of-two scale (`quantize` 1) or decodes the weight to BF16 (`quantize` 0).
    /// `out` `[rows, groups · columns]` in its own element type.
    BlockLinear, BlockLinearArgs = "block_linear" {
        x: read,
        weight: read,
        scale: read,
        groups: integer,
        quantize: integer,
        out: write,
    }
}

struct BlockLinearKernel;

impl Kernel<BlockLinear> for BlockLinearKernel {
    fn launch(&self, a: BlockLinearArgs<'_>) -> Result<()> {
        let rows = a.x.len();
        let (columns, depth) = (a.weight.len() / a.groups, a.x.width() / a.groups);
        if rows == 0 {
            return Ok(());
        }
        if a.weight.width() != depth || depth % 128 != 0 || a.out.width() != a.groups * columns {
            return Err(Error::new(format!(
                "block_linear of {:?} over {} groups of {:?} into {:?}",
                a.x.shape(),
                a.groups,
                a.weight.shape(),
                a.out.shape()
            )));
        }

        // A decode's few rows take tiles of sixteen, a prefill's of sixty-four.
        let tile = match rows {
            0..=16 => 16,
            17..=32 => 32,
            _ => 64,
        };
        let blocked = a.weight.dtype() == DType::Fp8;
        let (x_pitch, out_pitch) = (a.x.width(), a.out.width());
        launch(
            "block_linear",
            vec![
                Param::Read("x_ptr", a.x),
                Param::Read("w_ptr", a.weight),
                Param::Read("s_ptr", a.scale),
                Param::Write("out_ptr", a.out),
                Param::Int("rows", rows),
                Param::Int("columns", columns),
                Param::Int("depth", depth),
                Param::Int("x_pitch", x_pitch),
                Param::Int("out_pitch", out_pitch),
            ],
            &[
                ("BLOCK_M", Value::from(tile)),
                ("BLOCK_N", Value::Integer(128)),
                ("WEIGHT", Value::Integer(i64::from(blocked))),
                ("QUANT", Value::Bool(blocked && a.quantize == 1)),
                warps(4),
                ("num_stages", Value::Integer(3)),
            ],
            [columns.div_ceil(128), rows.div_ceil(tile), a.groups],
        )
    }
}

operator! {
    /// `out = silu(min(gate, limit)) · clamp(up, ±limit)` of each row of `x`, `[rows, 2 ·
    /// width]`: its gate half, then its up half. `out` `[rows, width]`.
    Swiglu, SwigluArgs = "swiglu" { x: read, limit: float, out: write }
}

struct SwigluKernel;

impl Kernel<Swiglu> for SwigluKernel {
    fn launch(&self, a: SwigluArgs<'_>) -> Result<()> {
        let (rows, width) = (a.x.len(), a.out.width());
        if rows == 0 {
            return Ok(());
        }

        launch(
            "swiglu",
            vec![
                Param::Read("x_ptr", a.x),
                Param::Write("out_ptr", a.out),
                Param::Int("width", width),
                Param::Float("limit", a.limit),
            ],
            &[("BLOCK", Value::Integer(1024)), warps(4)],
            [rows, width.div_ceil(1024), 1],
        )
    }
}

operator! {
    /// Each token's experts and their weights from its router logits `logits` `[tokens,
    /// experts]` FP32: the experts of a hashed layer's `table` row of the token's id (`ids`),
    /// else the `top` largest `sqrt(softplus(logit)) + bias`; each weight its expert's score
    /// over the chosen scores' sum, times `scale`. `out` `[tokens, 2 · top]` I32: the experts,
    /// then the weights' FP32 bits.
    Route, RouteArgs = "route" {
        logits: read,
        bias: read,
        table: read,
        ids: read,
        scale: float,
        hashed: integer,
        out: write,
    }
}

struct RouteKernel;

impl Kernel<Route> for RouteKernel {
    fn launch(&self, a: RouteArgs<'_>) -> Result<()> {
        let (tokens, experts, top) = (a.logits.len(), a.logits.width(), a.out.width() / 2);
        if tokens == 0 {
            return Ok(());
        }

        launch(
            "route",
            vec![
                Param::Read("logits_ptr", a.logits),
                Param::Read("bias_ptr", a.bias),
                Param::Read("table_ptr", a.table),
                Param::Read("ids_ptr", a.ids),
                Param::Write("out_ptr", a.out),
                Param::Float("scale", a.scale),
                Param::Int("vocabulary", a.table.len()),
            ],
            &[
                ("EXPERTS", Value::from(experts)),
                ("TOP", Value::from(top)),
                ("LANES", Value::from(top.next_power_of_two())),
                ("HASHED", Value::Bool(a.hashed == 1)),
                warps(4),
            ],
            [tokens, 1, 1],
        )
    }
}

/// The routed slots of one rank's experts: the rows of a grouped product's tile.
pub const EXPERT_TILE: usize = 32;

/// The routes of `routes` routes to `held` experts grouped by expert, each expert's run padded
/// to whole tiles: [`Align`]'s output, `held` I32 of scratch, the slots' routes and the tiles'
/// experts.
#[derive(Clone, Copy, Debug)]
pub struct Grouping {
    pub held: usize,
    pub capacity: usize,
    pub tiles: usize,
}

impl Grouping {
    pub fn new(routes: usize, held: usize) -> Self {
        let capacity = (routes + held * (EXPERT_TILE - 1)).div_ceil(EXPERT_TILE) * EXPERT_TILE;

        Self {
            held,
            capacity,
            tiles: capacity / EXPERT_TILE,
        }
    }

    /// The I32 elements of [`Align`]'s output.
    pub fn elements(&self) -> usize {
        self.held + self.capacity + self.tiles
    }
}

operator! {
    /// The routes `routes` ([`Route`]'s output) to the `held` experts from `first` on, grouped
    /// by expert in tiles of [`EXPERT_TILE`] slots: `out` I32 of [`Grouping::elements`], the
    /// program's scratch, each slot's route (`-1` for padding), each tile's held expert (`-1`
    /// past the last).
    Align, AlignArgs = "align" {
        routes: read,
        first: integer,
        held: integer,
        out: write,
    }
}

struct AlignKernel;

impl Kernel<Align> for AlignKernel {
    fn launch(&self, a: AlignArgs<'_>) -> Result<()> {
        let (tokens, top) = (a.routes.len(), a.routes.width() / 2);
        let grouping = Grouping::new(tokens * top, a.held);

        launch(
            "align",
            vec![
                Param::Read("routes_ptr", a.routes),
                Param::Write("out_ptr", a.out),
                Param::Int("routes", tokens * top),
                Param::Int("capacity", grouping.capacity),
                Param::Int("block_count", grouping.tiles),
                Param::Int("first", a.first),
            ],
            &[
                ("HELD", Value::from(a.held)),
                ("TOP", Value::from(top)),
                ("BLOCK_M", Value::from(EXPERT_TILE)),
                ("CHUNK", Value::Integer(1024)),
                warps(8),
                ("num_stages", Value::Integer(1)),
            ],
            [1, 1, 1],
        )
    }
}

operator! {
    /// The first expert product of every route and its gated activation: `out[slot] = weight ·
    /// silu(min(g, limit)) · clamp(u, ±limit)`, `g` and `u` the route's expert's gate and up
    /// products of its token's row of `x` `[tokens, depth]`, read in BF16. `up_gate` `[held, 2 ·
    /// width, depth / 2]` U8 holds each held expert's FP4 gate rows, then its up rows, `scale`
    /// `[held, 2 · width, depth / 32]` their E8M0 scales; `aligned` is [`Align`]'s output and
    /// `routes` [`Route`]'s; `out` `[capacity, width]` BF16.
    ExpertUp, ExpertUpArgs = "expert_up" {
        x: read,
        aligned: read,
        routes: read,
        up_gate: read,
        scale: read,
        limit: float,
        out: write,
    }
}

struct ExpertUpKernel;

impl Kernel<ExpertUp> for ExpertUpKernel {
    fn launch(&self, a: ExpertUpArgs<'_>) -> Result<()> {
        let (width, depth, top) = (a.out.width(), a.x.width(), a.routes.width() / 2);
        let grouping = Grouping::new(a.x.len() * top, a.up_gate.len());

        launch(
            "expert_up",
            vec![
                Param::Read("x_ptr", a.x),
                Param::Read("aligned_ptr", a.aligned),
                Param::Read("routes_ptr", a.routes),
                Param::Read("w13_ptr", a.up_gate),
                Param::Read("s13_ptr", a.scale),
                Param::Write("out_ptr", a.out),
                Param::Int("width", width),
                Param::Int("depth", depth),
                Param::Float("limit", a.limit),
                Param::Int("held", grouping.held),
                Param::Int("capacity", grouping.capacity),
            ],
            &[
                ("TOP", Value::from(top)),
                ("BLOCK_M", Value::from(EXPERT_TILE)),
                ("BLOCK_N", Value::Integer(128)),
                warps(4),
                ("num_stages", Value::Integer(2)),
            ],
            [width.div_ceil(128), grouping.tiles, 1],
        )
    }
}

operator! {
    /// The second expert product of every route: `out[route] = h[slot] · downᵀ` of the slot's
    /// expert, `h` `[capacity, depth]` BF16, `down` `[held, width, depth / 2]` U8 FP4 with its
    /// scales `scale`, `aligned` [`Align`]'s output; `out` `[routes, width]` BF16 at each held
    /// route.
    ExpertDown, ExpertDownArgs = "expert_down" {
        h: read,
        aligned: read,
        down: read,
        scale: read,
        out: write,
    }
}

struct ExpertDownKernel;

impl Kernel<ExpertDown> for ExpertDownKernel {
    fn launch(&self, a: ExpertDownArgs<'_>) -> Result<()> {
        let (width, depth) = (a.out.width(), a.h.width());
        let grouping = Grouping::new(a.out.len(), a.down.len());

        launch(
            "expert_down",
            vec![
                Param::Read("h_ptr", a.h),
                Param::Read("aligned_ptr", a.aligned),
                Param::Read("w2_ptr", a.down),
                Param::Read("s2_ptr", a.scale),
                Param::Write("out_ptr", a.out),
                Param::Int("width", width),
                Param::Int("depth", depth),
                Param::Int("held", grouping.held),
                Param::Int("capacity", grouping.capacity),
            ],
            &[
                ("BLOCK_M", Value::from(EXPERT_TILE)),
                ("BLOCK_N", Value::Integer(128)),
                warps(4),
                ("num_stages", Value::Integer(2)),
            ],
            [width.div_ceil(128), grouping.tiles, 1],
        )
    }
}

operator! {
    /// `out[t] = Σ_j products[t · top + j]` over token `t`'s routes ([`Route`]'s output) to the
    /// `held` experts from `first` on: FP32 `[tokens, width]`, this rank's share of the routed
    /// sum.
    Combine, CombineArgs = "combine" {
        products: read,
        routes: read,
        first: integer,
        held: integer,
        out: write,
    }
}

struct CombineKernel;

impl Kernel<Combine> for CombineKernel {
    fn launch(&self, a: CombineArgs<'_>) -> Result<()> {
        let (tokens, width, top) = (a.out.len(), a.out.width(), a.routes.width() / 2);
        if tokens == 0 {
            return Ok(());
        }

        launch(
            "combine",
            vec![
                Param::Read("products_ptr", a.products),
                Param::Read("routes_ptr", a.routes),
                Param::Write("out_ptr", a.out),
                Param::Int("width", width),
                Param::Int("first", a.first),
                Param::Int("held", a.held),
            ],
            &[
                ("TOP", Value::from(top)),
                ("BLOCK", Value::Integer(1024)),
                warps(4),
            ],
            [tokens, width.div_ceil(1024), 1],
        )
    }
}

operator! {
    /// `out = sum + x`, rounded once into `out`'s element type: `sum` FP32.
    AddRound, AddRoundArgs = "add_round" { sum: read, x: read, out: write }
}

struct AddRoundKernel;

impl Kernel<AddRound> for AddRoundKernel {
    fn launch(&self, a: AddRoundArgs<'_>) -> Result<()> {
        let count = a.sum.shape().iter().product::<usize>();
        if count == 0 {
            return Ok(());
        }

        launch(
            "add_round",
            vec![
                Param::Read("sum_ptr", a.sum),
                Param::Read("x_ptr", a.x),
                Param::Write("out_ptr", a.out),
                Param::Int("count", count),
            ],
            &[("BLOCK", Value::Integer(1024)), warps(4)],
            [count.div_ceil(1024), 1, 1],
        )
    }
}

operator! {
    /// The mixes of a hyper-connection, `out[t] = (x[t] · fnᵀ) · rsqrt(mean(x[t]²) + eps)` over
    /// each token's streams flattened: `x` `[tokens, hc, hidden]` BF16, `weight` `[mixes, hc ·
    /// hidden]` FP32, `out` `[tokens, mixes]` FP32.
    HcMix, HcMixArgs = "hc_mix" { x: read, weight: read, eps: float, out: write }
}

struct HcMixKernel;

impl Kernel<HcMix> for HcMixKernel {
    fn launch(&self, a: HcMixArgs<'_>) -> Result<()> {
        let tokens = a.x.len();
        let width = a.x.shape().iter().skip(1).product::<usize>();
        let mixes = a.weight.len();
        if tokens == 0 {
            return Ok(());
        }

        launch(
            "hc_mix",
            vec![
                Param::Read("x_ptr", a.x),
                Param::Read("fn_ptr", a.weight),
                Param::Write("out_ptr", a.out),
                Param::Int("tokens", tokens),
                Param::Int("width", width),
                Param::Float("eps", a.eps),
            ],
            &[
                ("MIXES", Value::from(mixes)),
                ("PADDED", Value::from(mixes.next_power_of_two().max(16))),
                ("BLOCK_T", Value::Integer(16)),
                ("BLOCK_K", Value::Integer(64)),
                warps(4),
            ],
            [tokens.div_ceil(16), 1, 1],
        )
    }
}

/// The streams a hyper-connection's weights of `width` columns serve: `(2 + hc) · hc = width`.
fn streams_of(width: usize) -> usize {
    (1..=width).find(|hc| (2 + hc) * hc == width).unwrap_or(1)
}

operator! {
    /// A hyper-connection's weights from its `mixes` `[tokens, (2 + hc) · hc]`: `pre =
    /// sigmoid(·) + eps`, `post = 2 · sigmoid(·)` and `comb` the Sinkhorn normalization
    /// (`iterations`) of its logits' softmax, FP32 `out` of `mixes`' shape in that order.
    HcWeights, HcWeightsArgs = "hc_weights" {
        mixes: read,
        scale: read,
        base: read,
        iterations: integer,
        eps: float,
        out: write,
    }
}

struct HcWeightsKernel;

impl Kernel<HcWeights> for HcWeightsKernel {
    fn launch(&self, a: HcWeightsArgs<'_>) -> Result<()> {
        let (tokens, hc) = (a.mixes.len(), streams_of(a.mixes.width()));
        if tokens == 0 {
            return Ok(());
        }

        launch(
            "hc_weights",
            vec![
                Param::Read("mixes_ptr", a.mixes),
                Param::Read("scale_ptr", a.scale),
                Param::Read("base_ptr", a.base),
                Param::Write("out_ptr", a.out),
                Param::Int("iterations", a.iterations),
                Param::Float("eps", a.eps),
            ],
            &[("HC", Value::from(hc)), warps(1)],
            [tokens, 1, 1],
        )
    }
}

operator! {
    /// A block's input from a token's streams `x` `[tokens, hc, dim]`, `out = Σ_i pre_i · x_i`
    /// with `pre` from [`HcWeights`]'s output `weights`: `[tokens, dim]` BF16.
    HcReduce, HcReduceArgs = "hc_reduce" { weights: read, x: read, out: write }
}

struct HcReduceKernel;

impl Kernel<HcReduce> for HcReduceKernel {
    fn launch(&self, a: HcReduceArgs<'_>) -> Result<()> {
        let (tokens, dim, hc) = (a.x.len(), a.out.width(), streams_of(a.weights.width()));
        if tokens == 0 {
            return Ok(());
        }

        launch(
            "hc_reduce",
            vec![
                Param::Read("weights_ptr", a.weights),
                Param::Read("x_ptr", a.x),
                Param::Write("out_ptr", a.out),
                Param::Int("dim", dim),
            ],
            &[
                ("HC", Value::from(hc)),
                ("BLOCK", Value::Integer(1024)),
                warps(4),
            ],
            [tokens, dim.div_ceil(1024), 1],
        )
    }
}

operator! {
    /// `out_j = post_j · f + Σ_i comb[i, j] · residual_i`: a block's output `f` `[tokens, dim]`
    /// spread over the streams of `residual` `[tokens, hc, dim]`, BF16 like it; `post` and
    /// `comb` from [`HcWeights`]'s output `weights`.
    HcPost, HcPostArgs = "hc_post" { f: read, residual: read, weights: read, out: write }
}

struct HcPostKernel;

impl Kernel<HcPost> for HcPostKernel {
    fn launch(&self, a: HcPostArgs<'_>) -> Result<()> {
        let (tokens, dim, hc) = (a.f.len(), a.f.width(), streams_of(a.weights.width()));
        if tokens == 0 {
            return Ok(());
        }

        launch(
            "hc_post",
            vec![
                Param::Read("f_ptr", a.f),
                Param::Read("residual_ptr", a.residual),
                Param::Read("weights_ptr", a.weights),
                Param::Write("out_ptr", a.out),
                Param::Int("dim", dim),
            ],
            &[
                ("HC", Value::from(hc)),
                ("BLOCK", Value::Integer(1024)),
                warps(4),
            ],
            [tokens, dim.div_ceil(1024), 1],
        )
    }
}

operator! {
    /// The head's reduction of each token's streams, `out = Σ_i pre_i · x_i` with `pre =
    /// sigmoid(mixes · scale + base) + eps`: `x` `[tokens, hc, dim]`, `out` `[tokens, dim]`
    /// BF16.
    HcHead, HcHeadArgs = "hc_head" {
        mixes: read,
        scale: read,
        base: read,
        x: read,
        eps: float,
        out: write,
    }
}

struct HcHeadKernel;

impl Kernel<HcHead> for HcHeadKernel {
    fn launch(&self, a: HcHeadArgs<'_>) -> Result<()> {
        let (tokens, hc, dim) = (a.x.len(), a.mixes.width(), a.out.width());
        if tokens == 0 {
            return Ok(());
        }

        launch(
            "hc_head",
            vec![
                Param::Read("mixes_ptr", a.mixes),
                Param::Read("scale_ptr", a.scale),
                Param::Read("base_ptr", a.base),
                Param::Read("x_ptr", a.x),
                Param::Write("out_ptr", a.out),
                Param::Int("dim", dim),
                Param::Float("eps", a.eps),
            ],
            &[
                ("HC", Value::from(hc)),
                ("BLOCK", Value::Integer(1024)),
                warps(4),
            ],
            [tokens, 1, 1],
        )
    }
}

operator! {
    /// `out[t, i] = x[t]` for each of `out`'s streams: `x` `[tokens, dim]`, `out` `[tokens,
    /// hc, dim]`.
    HcExpand, HcExpandArgs = "hc_expand" { x: read, out: write }
}

struct HcExpandKernel;

impl Kernel<HcExpand> for HcExpandKernel {
    fn launch(&self, a: HcExpandArgs<'_>) -> Result<()> {
        let (tokens, dim) = (a.x.len(), a.x.width());
        let hc = a.out.shape().get(1).copied().unwrap_or(1);
        if tokens == 0 {
            return Ok(());
        }

        launch(
            "hc_expand",
            vec![
                Param::Read("x_ptr", a.x),
                Param::Write("out_ptr", a.out),
                Param::Int("dim", dim),
            ],
            &[
                ("HC", Value::from(hc)),
                ("BLOCK", Value::Integer(1024)),
                warps(4),
            ],
            [tokens, dim.div_ceil(1024), 1],
        )
    }
}

/// The rotation a layer's programs turn its rows by: a base's inverse frequencies, FP32 `[rope /
/// 2]`, and YaRN's interpolation of them `(factor, low, high)` for a layer that compresses.
#[derive(Clone, Copy)]
pub struct Rotation<'a> {
    pub freq: &'a Tensor,
    pub yarn: Option<(f32, f32, f32)>,
}

impl<'a> Rotation<'a> {
    /// The rotation's launch arguments, after the program's others: `factor`, `low`, `high`.
    fn params(&self) -> [Param<'a>; 3] {
        let (factor, low, high) = self.yarn.unwrap_or((1.0, 0.0, 1.0));
        [
            Param::Float("factor", factor),
            Param::Float("low", low),
            Param::Float("high", high),
        ]
    }

    /// The rotation's constants: the rotated channels and whether YaRN interpolates.
    fn constants(&self) -> [Constant; 2] {
        [
            ("ROPE", Value::from(2 * self.freq.len())),
            ("YARN", Value::Bool(self.yarn.is_some())),
        ]
    }
}

/// The arguments of [`RopeHeads`].
pub struct RopeHeadsArgs<'a> {
    /// `[tokens, heads, dim]` BF16, in place.
    pub x: &'a mut Tensor,
    pub positions: &'a Tensor,
    pub rotation: Rotation<'a>,
    pub eps: f32,
    pub norm: bool,
    pub inverse: bool,
}

/// Each head of `x` in place: with `norm` divided by its RMS (`eps`), then its trailing
/// channels turned by the token's angles (each pair's `position · freq`), or back by them with
/// `inverse`.
pub struct RopeHeads;

impl Op for RopeHeads {
    const NAME: &'static str = "rope_heads";
    type Args<'a> = RopeHeadsArgs<'a>;

    fn arguments<'a>(a: &'a mut RopeHeadsArgs<'_>) -> Vec<Arg<'a>> {
        vec![
            Arg::Write(a.x),
            Arg::Read(a.positions),
            Arg::Read(a.rotation.freq),
            Arg::Float(a.eps),
        ]
    }
}

struct RopeHeadsKernel;

impl Kernel<RopeHeads> for RopeHeadsKernel {
    fn launch(&self, a: RopeHeadsArgs<'_>) -> Result<()> {
        let shape = a.x.shape();
        let (tokens, heads, dim) = (shape[0], shape[1], shape[2]);
        if tokens == 0 {
            return Ok(());
        }

        let mut params = vec![
            Param::Write("x_ptr", a.x),
            Param::Read("positions_ptr", a.positions),
            Param::Read("freq_ptr", a.rotation.freq),
            Param::Int("heads", heads),
            Param::Float("eps", a.eps),
        ];
        params.extend(a.rotation.params());
        let [rope, yarn] = a.rotation.constants();
        launch(
            "rope_heads",
            params,
            &[
                ("DIM", Value::from(dim)),
                ("NORM", Value::Bool(a.norm)),
                ("INVERSE", Value::Bool(a.inverse)),
                rope,
                yarn,
                warps(4),
            ],
            [tokens, heads, 1],
        )
    }
}

/// The arguments of [`KeyPrepare`].
pub struct KeyPrepareArgs<'a> {
    /// `[tokens, dim]` BF16, in place.
    pub kv: &'a mut Tensor,
    pub positions: &'a Tensor,
    pub rotation: Rotation<'a>,
}

/// A token's key in place: its trailing channels turned at its position, the rest rounded to
/// E4M3 per 64 channels.
pub struct KeyPrepare;

impl Op for KeyPrepare {
    const NAME: &'static str = "key_prepare";
    type Args<'a> = KeyPrepareArgs<'a>;

    fn arguments<'a>(a: &'a mut KeyPrepareArgs<'_>) -> Vec<Arg<'a>> {
        vec![
            Arg::Write(a.kv),
            Arg::Read(a.positions),
            Arg::Read(a.rotation.freq),
        ]
    }
}

struct KeyPrepareKernel;

impl Kernel<KeyPrepare> for KeyPrepareKernel {
    fn launch(&self, a: KeyPrepareArgs<'_>) -> Result<()> {
        let (tokens, dim) = (a.kv.len(), a.kv.width());
        if tokens == 0 {
            return Ok(());
        }

        let mut params = vec![
            Param::Write("kv_ptr", a.kv),
            Param::Read("positions_ptr", a.positions),
            Param::Read("freq_ptr", a.rotation.freq),
        ];
        params.extend(a.rotation.params());
        let [rope, yarn] = a.rotation.constants();
        launch(
            "key_prepare",
            params,
            &[("DIM", Value::from(dim)), rope, yarn, warps(4)],
            [tokens, 1, 1],
        )
    }
}

/// Where one layer's state lies in a request's state row, in bytes, and the shape of its
/// pooling.
#[derive(Clone, Copy, Debug)]
pub struct StateRows {
    /// The keys of the last `window` positions, one BF16 row of `head_dim` a position modulo
    /// `window`.
    pub ring: usize,
    /// The tokens one entry pools, `0` for a layer that does not compress.
    pub ratio: usize,
    /// The compressor's projections of the last `coff · ratio` positions, one FP32 row of
    /// `coff · head_dim` a position modulo `coff · ratio`: keys, then scores with their
    /// positional bias added.
    pub pool_kv: usize,
    pub pool_score: usize,
    /// The entries, one BF16 row of `head_dim` a group, `capacity` of them.
    pub stored: usize,
    pub capacity: usize,
    pub window: usize,
}

/// The lanes the programs over a batch's requests search its offsets in: a power of two
/// beyond the batch's requests.
fn request_lanes(offsets: &Tensor) -> Constant {
    (
        "REQUESTS",
        Value::from(offsets.len().next_power_of_two().max(2)),
    )
}

/// The arguments of [`Compress`].
pub struct CompressArgs<'a> {
    /// `[tokens, 2 · coff · dim]` FP32: the step's compressor keys, then scores.
    pub projections: &'a Tensor,
    /// `[ratio, coff · dim]` FP32.
    pub ape: &'a Tensor,
    /// `[dim]`: the entries' norm.
    pub norm: &'a Tensor,
    pub rotation: Rotation<'a>,
    /// `[rows, bytes]` U8: the state pool, each request's row as it left it.
    pub state: &'a Tensor,
    /// `[requests]` U32: each request's row of the pool.
    pub slots: &'a Tensor,
    pub positions: &'a Tensor,
    pub offsets: &'a Tensor,
    pub rows: StateRows,
    pub eps: f32,
    /// `[tokens, dim]` BF16: the entry of each token that ends a group.
    pub entries: &'a mut Tensor,
}

/// The entries the step's tokens complete: each token at the end of a group of `ratio` writes
/// the softmax-weighted pool of the group's keys, normalized, turned at the group's first
/// position and rounded to E4M3 outside the rotated channels.
pub struct Compress;

impl Op for Compress {
    const NAME: &'static str = "compress";
    type Args<'a> = CompressArgs<'a>;

    fn arguments<'a>(a: &'a mut CompressArgs<'_>) -> Vec<Arg<'a>> {
        vec![
            Arg::Read(a.projections),
            Arg::Read(a.ape),
            Arg::Read(a.norm),
            Arg::Read(a.rotation.freq),
            Arg::Read(a.state),
            Arg::Read(a.slots),
            Arg::Read(a.positions),
            Arg::Read(a.offsets),
            Arg::Write(a.entries),
        ]
    }
}

struct CompressKernel;

impl Kernel<Compress> for CompressKernel {
    fn launch(&self, a: CompressArgs<'_>) -> Result<()> {
        let (tokens, dim) = (a.entries.len(), a.entries.width());
        if tokens == 0 {
            return Ok(());
        }
        let (requests, bytes) = (a.offsets.len() - 1, a.state.width());
        let lanes = request_lanes(a.offsets);

        let mut params = vec![
            Param::Read("proj_ptr", a.projections),
            Param::Read("ape_ptr", a.ape),
            Param::Read("norm_ptr", a.norm),
            Param::Read("freq_ptr", a.rotation.freq),
            Param::Read("state_ptr", a.state),
            Param::Read("slots_ptr", a.slots),
            Param::Read("positions_ptr", a.positions),
            Param::Read("offsets_ptr", a.offsets),
            Param::Write("entries_ptr", a.entries),
            Param::Int("requests", requests),
            Param::Int("tokens", tokens),
            Param::Int("pool_rows", a.state.len()),
            Param::Int("state_bytes", bytes),
            Param::Int("pool_kv", a.rows.pool_kv),
            Param::Int("pool_score", a.rows.pool_score),
            Param::Float("eps", a.eps),
        ];
        params.extend(a.rotation.params());
        let [rope, yarn] = a.rotation.constants();
        launch(
            "compress",
            params,
            &[
                ("RATIO", Value::from(a.rows.ratio)),
                ("COFF", Value::from(crate::attention::overlap(a.rows.ratio))),
                ("DIM", Value::from(dim)),
                ("BLOCK_C", Value::Integer(64)),
                lanes,
                rope,
                yarn,
                warps(4),
            ],
            [tokens, 1, 1],
        )
    }
}

/// The arguments of [`Attend`].
pub struct AttendArgs<'a> {
    /// `[tokens, heads, dim]` BF16.
    pub query: &'a Tensor,
    /// `[tokens, dim]` BF16: the step's keys.
    pub keys: &'a Tensor,
    /// `[tokens, dim]` BF16: the entries the step's tokens complete.
    pub entries: &'a Tensor,
    pub state: &'a Tensor,
    pub slots: &'a Tensor,
    /// `[heads]` FP32.
    pub sink: &'a Tensor,
    pub positions: &'a Tensor,
    pub offsets: &'a Tensor,
    pub rows: StateRows,
    pub scale: f32,
    /// `[tokens, heads, dim]` BF16.
    pub out: &'a mut Tensor,
}

/// Each token's heads over its window's keys and the entries its position sees, a sink in
/// each head's softmax.
pub struct Attend;

impl Op for Attend {
    const NAME: &'static str = "attend";
    type Args<'a> = AttendArgs<'a>;

    fn arguments<'a>(a: &'a mut AttendArgs<'_>) -> Vec<Arg<'a>> {
        vec![
            Arg::Read(a.query),
            Arg::Read(a.keys),
            Arg::Read(a.entries),
            Arg::Read(a.state),
            Arg::Read(a.slots),
            Arg::Read(a.sink),
            Arg::Read(a.positions),
            Arg::Read(a.offsets),
            Arg::Write(a.out),
        ]
    }
}

struct AttendKernel;

impl Kernel<Attend> for AttendKernel {
    fn launch(&self, a: AttendArgs<'_>) -> Result<()> {
        let shape = a.query.shape();
        let (tokens, heads, dim) = (shape[0], shape[1], shape[2]);
        if tokens == 0 {
            return Ok(());
        }
        let (requests, bytes, pool_rows) = (a.offsets.len() - 1, a.state.width(), a.state.len());
        let lanes = request_lanes(a.offsets);

        // A program attends sixteen heads of a token: the key rows it reads serve them all.
        let group = heads.min(16);
        launch(
            "attend",
            vec![
                Param::Read("q_ptr", a.query),
                Param::Read("keys_ptr", a.keys),
                Param::Read("entries_ptr", a.entries),
                Param::Read("state_ptr", a.state),
                Param::Read("slots_ptr", a.slots),
                Param::Read("sink_ptr", a.sink),
                Param::Read("positions_ptr", a.positions),
                Param::Read("offsets_ptr", a.offsets),
                Param::Write("out_ptr", a.out),
                Param::Int("requests", requests),
                Param::Int("tokens", tokens),
                Param::Int("pool_rows", pool_rows),
                Param::Int("state_bytes", bytes),
                Param::Int("ring", a.rows.ring),
                Param::Int("stored", a.rows.stored),
                Param::Int("capacity", a.rows.capacity),
                Param::Float("scale", a.scale),
            ],
            &[
                ("RATIO", Value::from(a.rows.ratio)),
                ("HEADS", Value::from(heads)),
                ("GROUP", Value::from(group)),
                ("DIM", Value::from(dim)),
                ("WINDOW", Value::from(a.rows.window)),
                ("BLOCK", Value::Integer(32)),
                lanes,
                warps(8),
                ("num_stages", Value::Integer(2)),
            ],
            [tokens, heads / group, 1],
        )
    }
}

/// The arguments of [`Commit`].
pub struct CommitArgs<'a> {
    pub keys: &'a Tensor,
    pub projections: &'a Tensor,
    pub entries: &'a Tensor,
    pub ape: &'a Tensor,
    pub positions: &'a Tensor,
    pub offsets: &'a Tensor,
    pub slots: &'a Tensor,
    pub rows: StateRows,
    /// `[rows, bytes]` U8: the state pool, each request's row written in place.
    pub state: &'a mut Tensor,
}

/// The step's tokens written into their requests' state: each key into the window's ring,
/// each token's projections into the pool's ring, and each entry a token completes.
pub struct Commit;

impl Op for Commit {
    const NAME: &'static str = "commit";
    type Args<'a> = CommitArgs<'a>;

    fn arguments<'a>(a: &'a mut CommitArgs<'_>) -> Vec<Arg<'a>> {
        vec![
            Arg::Read(a.keys),
            Arg::Read(a.projections),
            Arg::Read(a.entries),
            Arg::Read(a.ape),
            Arg::Read(a.positions),
            Arg::Read(a.offsets),
            Arg::Read(a.slots),
            Arg::Write(a.state),
        ]
    }
}

struct CommitKernel;

impl Kernel<Commit> for CommitKernel {
    fn launch(&self, a: CommitArgs<'_>) -> Result<()> {
        let (tokens, dim) = (a.keys.len(), a.keys.width());
        if tokens == 0 {
            return Ok(());
        }
        let (requests, bytes, pool_rows) = (a.offsets.len() - 1, a.state.width(), a.state.len());
        let lanes = request_lanes(a.offsets);
        let rows = a.rows;

        launch(
            "commit",
            vec![
                Param::Read("keys_ptr", a.keys),
                Param::Read("proj_ptr", a.projections),
                Param::Read("entries_ptr", a.entries),
                Param::Read("ape_ptr", a.ape),
                Param::Read("positions_ptr", a.positions),
                Param::Read("offsets_ptr", a.offsets),
                Param::Write("state_ptr", a.state),
                Param::Read("slots_ptr", a.slots),
                Param::Int("requests", requests),
                Param::Int("tokens", tokens),
                Param::Int("pool_rows", pool_rows),
                Param::Int("state_bytes", bytes),
                Param::Int("ring", rows.ring),
                Param::Int("pool_kv", rows.pool_kv),
                Param::Int("pool_score", rows.pool_score),
                Param::Int("stored", rows.stored),
                Param::Int("capacity", rows.capacity),
            ],
            &[
                ("RATIO", Value::from(rows.ratio)),
                ("COFF", Value::from(crate::attention::overlap(rows.ratio))),
                ("DIM", Value::from(dim)),
                ("WINDOW", Value::from(rows.window)),
                ("BLOCK", Value::Integer(512)),
                lanes,
                warps(4),
                ("num_stages", Value::Integer(1)),
            ],
            [tokens, 1, 1],
        )
    }
}

/// An operator of this package: its kernel.
pub trait Program: Op + Sized {
    fn kernel() -> impl Kernel<Self>;
}

thread_local! {
    /// The launch of the call [`run`] is making, which the `add_rms_norm` kernel performs.
    static PENDING: Cell<Option<*mut dyn FnMut() -> Result<()>>> = const { Cell::new(None) };
}

/// Calls the operator `O` on `arguments` through one call of the base's `add_rms_norm`, which
/// the base resolves to this package's kernel of it ([`Entry`]): the call shows the base the
/// operator's first read tensor (`x`, `weight`) and its last written one (`residual`), and the
/// kernel launches `O`'s kernel on `arguments`.
///
/// # Errors
///
/// An operator with no read or no written tensor, or its kernel's failure.
pub fn run<O: Program>(mut arguments: O::Args<'_>) -> Result<()> {
    let (mut read, mut written): (Option<*const Tensor>, Option<*mut Tensor>) = (None, None);
    for argument in O::arguments(&mut arguments) {
        match argument {
            Arg::Read(tensor) if read.is_none() => read = Some(tensor),
            Arg::Write(tensor) => written = Some(tensor),
            _ => {}
        }
    }
    let (Some(read), Some(written)) = (read, written) else {
        return Err(Error::new(format!(
            "`{}` reads or writes no tensor",
            O::NAME
        )));
    };

    let kernel = O::kernel();
    let mut pending = Some(arguments);
    let mut launch = || match pending.take() {
        Some(arguments) => kernel.launch(arguments),
        None => Err(Error::new("a call launched twice")),
    };
    let launch: *mut (dyn FnMut() -> Result<()> + '_) = &mut launch;
    // SAFETY: the launch borrows `arguments`' tensors, which outlive the call below; the
    // `add_rms_norm` kernel takes and runs it within that call, on this thread, and it is
    // cleared before this function returns.
    let launch: *mut (dyn FnMut() -> Result<()> + 'static) = unsafe { std::mem::transmute(launch) };
    PENDING.with(|slot| slot.set(Some(launch)));

    // SAFETY: `read` and `written` point into `arguments`, alive until `launch` ran; the base
    // reads the call's tensors by their handles, and the kernel writes them through `launch`.
    let (read, written) = unsafe { (&*read, &mut *written) };
    let mut spare = Tensor::temporary(&[1], DType::U8);
    let result = call::<AddRmsNorm>(AddRmsNormArgs {
        x: read,
        residual: written,
        weight: read,
        eps: 0.0,
        centred: false,
        out: &mut spare,
    });
    PENDING.with(|slot| slot.set(None));
    result
}

/// The package's kernel of `add_rms_norm`: the launch of the operator call [`run`] makes.
struct Entry;

impl Kernel<AddRmsNorm> for Entry {
    fn launch(&self, _: AddRmsNormArgs<'_>) -> Result<()> {
        let launch = PENDING.with(Cell::take).ok_or_else(|| {
            Error::new("add_rms_norm is this package's entry: no call of it is pending")
        })?;
        // SAFETY: set by `run` for the call in progress on this thread.
        unsafe { (*launch)() }
    }
}

macro_rules! programs {
    ($($op:ident => $kernel:ident),* $(,)?) => {
        $(impl Program for $op {
            fn kernel() -> impl Kernel<Self> {
                $kernel
            }
        })*
    };
}

programs! {
    BlockLinear => BlockLinearKernel,
    Swiglu => SwigluKernel,
    Route => RouteKernel,
    Align => AlignKernel,
    ExpertUp => ExpertUpKernel,
    ExpertDown => ExpertDownKernel,
    Combine => CombineKernel,
    AddRound => AddRoundKernel,
    HcMix => HcMixKernel,
    HcWeights => HcWeightsKernel,
    HcReduce => HcReduceKernel,
    HcPost => HcPostKernel,
    HcHead => HcHeadKernel,
    HcExpand => HcExpandKernel,
    RopeHeads => RopeHeadsKernel,
    KeyPrepare => KeyPrepareKernel,
    Compress => CompressKernel,
    Attend => AttendKernel,
    Commit => CommitKernel,
}

/// Registers the package's kernel of `add_rms_norm`, through which every operator of the
/// package runs.
pub fn register() {
    register::kernel::<AddRmsNorm>("", Entry);
}
