//! The operators DeepSeek-V4.1 computes beyond the base's, each with its Triton program
//! (`deepseek_v41.py`): the block-scaled products, the routed experts, the engram lookups, the
//! hyper-connections and the attention over a request's overwritten state.
//!
//! Each operator is declared here with its kernel, registered by [`register`].

use uniserve::compute::{self, Arg, Constant, File, Grid, Source, Value};
use uniserve::ops::{Kernel, Op};
use uniserve::tensor::{DType, Tensor};
use uniserve::{Error, Result, register};

/// The programs' source, `deepseek_v41.py`.
const TEXT: &str = include_str!("deepseek_v41.py");

/// The programs, each the function of its operator's name in a module of that name: one source,
/// the file named for each.
const PROGRAMS: [&str; 23] = [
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
    "hc_expand",
    "rope_heads",
    "key_prepare",
    "compress",
    "select_entries",
    "attend",
    "commit",
    "engram_hash",
    "engram_record",
    "engram_lookup",
    "engram_gate",
];

/// The file of every program's module, `<program>.py`, each holding the whole source.
const FILES: [File; 23] = [
    File {
        path: "block_linear.py",
        text: TEXT,
    },
    File {
        path: "swiglu.py",
        text: TEXT,
    },
    File {
        path: "route.py",
        text: TEXT,
    },
    File {
        path: "align.py",
        text: TEXT,
    },
    File {
        path: "expert_up.py",
        text: TEXT,
    },
    File {
        path: "expert_down.py",
        text: TEXT,
    },
    File {
        path: "combine.py",
        text: TEXT,
    },
    File {
        path: "add_round.py",
        text: TEXT,
    },
    File {
        path: "hc_mix.py",
        text: TEXT,
    },
    File {
        path: "hc_weights.py",
        text: TEXT,
    },
    File {
        path: "hc_reduce.py",
        text: TEXT,
    },
    File {
        path: "hc_post.py",
        text: TEXT,
    },
    File {
        path: "hc_expand.py",
        text: TEXT,
    },
    File {
        path: "rope_heads.py",
        text: TEXT,
    },
    File {
        path: "key_prepare.py",
        text: TEXT,
    },
    File {
        path: "compress.py",
        text: TEXT,
    },
    File {
        path: "select_entries.py",
        text: TEXT,
    },
    File {
        path: "attend.py",
        text: TEXT,
    },
    File {
        path: "commit.py",
        text: TEXT,
    },
    File {
        path: "engram_hash.py",
        text: TEXT,
    },
    File {
        path: "engram_record.py",
        text: TEXT,
    },
    File {
        path: "engram_lookup.py",
        text: TEXT,
    },
    File {
        path: "engram_gate.py",
        text: TEXT,
    },
];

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

    let Some(index) = PROGRAMS.iter().position(|program| *program == kernel) else {
        return Err(Error::new(format!("no program `{kernel}`")));
    };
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

/// The lanes the programs over a batch's requests search its offsets in: a power of two
/// beyond the batch's requests.
fn request_lanes(offsets: &Tensor) -> Constant {
    (
        "REQUESTS",
        Value::from(offsets.len().next_power_of_two().max(2)),
    )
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
    /// `weight`'s rows: a 16-bit weight, or an E4M3 weight with one E8M0 scale a 32 × 32 block
    /// (`scale`). With `quantize` 1 each row's activations are quantized to E4M3 per 32 at a
    /// power-of-two scale first. `out` `[rows, groups · columns]` in its own element type.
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
                ("QUANT", Value::Bool(a.quantize == 1)),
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
    /// experts]` FP32: the `top` largest `sqrt(softplus(logit)) + bias`, each weight its
    /// expert's score over the chosen scores' sum, times `scale`. `out` `[tokens, 2 · top]`
    /// I32: the experts, then the weights' FP32 bits.
    Route, RouteArgs = "route" {
        logits: read,
        bias: read,
        scale: float,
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
                Param::Write("out_ptr", a.out),
                Param::Float("scale", a.scale),
            ],
            &[
                ("EXPERTS", Value::from(experts)),
                ("PADDED", Value::from(experts.next_power_of_two())),
                ("TOP", Value::from(top)),
                ("LANES", Value::from(top.next_power_of_two())),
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
                Param::Int("held", a.held),
            ],
            &[
                ("HELD", Value::from(a.held.next_power_of_two())),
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
    /// products of its token's row of `x` `[tokens, depth]`, quantized to E4M3 per 32.
    /// `up_gate` `[held, 2 · width, depth / 2]` U8 holds each held expert's FP4 gate rows, then
    /// its up rows, `scale` `[held, 2 · width, depth / 32]` their E8M0 scales; `aligned` is
    /// [`Align`]'s output and `routes` [`Route`]'s; `out` `[capacity, width]` BF16.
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
    /// expert, `h` `[capacity, depth]` BF16 quantized to E4M3 per 32, `down` `[held, width,
    /// depth / 2]` U8 FP4 with its scales `scale`, `aligned` [`Align`]'s output; `out`
    /// `[routes, width]` BF16 at each held route.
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
    /// A sublayer's input from a token's streams `x` `[tokens, hc, dim]`, `out = Σ_i pre_i ·
    /// x_i` with `pre` from [`HcWeights`]'s output `weights` `[tokens, (2 + hc) · hc]`, or with
    /// `first` 1 the first stream (`weights` unread): `[tokens, dim]` BF16.
    HcReduce, HcReduceArgs = "hc_reduce" { weights: read, x: read, first: integer, out: write }
}

struct HcReduceKernel;

impl Kernel<HcReduce> for HcReduceKernel {
    fn launch(&self, a: HcReduceArgs<'_>) -> Result<()> {
        let (tokens, dim) = (a.x.len(), a.out.width());
        let hc = a.x.shape().get(1).copied().unwrap_or(1);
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
                ("FIRST", Value::Bool(a.first == 1)),
                warps(4),
            ],
            [tokens, dim.div_ceil(1024), 1],
        )
    }
}

operator! {
    /// `out_j = post_j · f + Σ_i comb[i, j] · residual_i`: a sublayer's output `f` `[tokens,
    /// dim]` spread over the streams of `residual` `[tokens, hc, dim]`, BF16 like it; `post`
    /// and `comb` from [`HcWeights`]'s output `weights`.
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
    /// Whether each head is then rounded to E2M1 per 32 at a power-of-two scale.
    pub quantize: bool,
    pub inverse: bool,
}

/// Each head of `x` in place: its trailing channels turned by the token's angles (each pair's
/// `position · freq`), or back by them with `inverse`; with `quantize` the head is then rounded
/// to E2M1 per 32 (the indexer's queries).
pub struct RopeHeads;

impl Op for RopeHeads {
    const NAME: &'static str = "rope_heads";
    type Args<'a> = RopeHeadsArgs<'a>;

    fn arguments<'a>(a: &'a mut RopeHeadsArgs<'_>) -> Vec<Arg<'a>> {
        vec![
            Arg::Write(a.x),
            Arg::Read(a.positions),
            Arg::Read(a.rotation.freq),
            Arg::Integer(usize::from(a.quantize)),
            Arg::Integer(usize::from(a.inverse)),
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
        ];
        params.extend(a.rotation.params());
        let [rope, yarn] = a.rotation.constants();
        launch(
            "rope_heads",
            params,
            &[
                ("DIM", Value::from(dim)),
                ("QUANT", Value::Bool(a.quantize)),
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

/// A token's window key in place: its trailing channels turned at its position, then the row
/// rounded to E4M3 per 32 channels at a power-of-two scale.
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

/// Where a compressing source's state lies in a request's state row, in bytes: the source
/// layer's pooled projections, entries and index keys, which the layers it serves read.
#[derive(Clone, Copy, Debug)]
pub struct SourceRows {
    /// The positions one entry pools.
    pub ratio: usize,
    /// The compressor's projections of the last `ratio` positions, one FP32 row of `head_dim` a
    /// position modulo `ratio`: keys, then scores (none for `ratio` 1).
    pub pool_kv: usize,
    pub pool_score: usize,
    /// The entries, one BF16 row of `head_dim` a group, `capacity` of them.
    pub stored: usize,
    /// The index keys, one BF16 row of `index_head_dim` a group.
    pub keys: usize,
    pub capacity: usize,
}

/// The arguments of [`Compress`].
pub struct CompressArgs<'a> {
    /// `[tokens, ratio > 1 ? 2 · dim : dim]` FP32: the step's compressor keys, then scores.
    pub projections: &'a Tensor,
    /// `[dim]`: the latents' norm.
    pub norm: &'a Tensor,
    /// `[index_dim, dim]` BF16 and `[index_dim]`: the index keys' projection and norm.
    pub wk: &'a Tensor,
    pub k_norm: &'a Tensor,
    pub rotation: Rotation<'a>,
    /// `[rows, bytes]` U8: the state pool, written in place.
    pub state: &'a mut Tensor,
    /// `[requests]` U32: each request's row of the pool.
    pub slots: &'a Tensor,
    pub positions: &'a Tensor,
    pub offsets: &'a Tensor,
    pub rows: SourceRows,
    pub eps: f32,
}

/// The entries and index keys the step's tokens complete, written into their requests' state:
/// each token at the end of a group of `ratio` positions pools the group's keys, normalizes
/// them, and writes the latent's index key and its entry, each turned at the group's first
/// position and rounded to E2M1.
pub struct Compress;

impl Op for Compress {
    const NAME: &'static str = "compress";
    type Args<'a> = CompressArgs<'a>;

    fn arguments<'a>(a: &'a mut CompressArgs<'_>) -> Vec<Arg<'a>> {
        vec![
            Arg::Read(a.projections),
            Arg::Read(a.norm),
            Arg::Read(a.wk),
            Arg::Read(a.k_norm),
            Arg::Read(a.rotation.freq),
            Arg::Read(a.slots),
            Arg::Read(a.positions),
            Arg::Read(a.offsets),
            Arg::Write(a.state),
        ]
    }
}

struct CompressKernel;

impl Kernel<Compress> for CompressKernel {
    fn launch(&self, a: CompressArgs<'_>) -> Result<()> {
        let (tokens, dim) = (a.projections.len(), a.norm.len());
        if tokens == 0 {
            return Ok(());
        }
        let (requests, bytes, pool_rows) = (a.offsets.len() - 1, a.state.width(), a.state.len());
        let lanes = request_lanes(a.offsets);
        let rows = a.rows;

        let mut params = vec![
            Param::Read("proj_ptr", a.projections),
            Param::Read("norm_ptr", a.norm),
            Param::Read("wk_ptr", a.wk),
            Param::Read("k_norm_ptr", a.k_norm),
            Param::Read("freq_ptr", a.rotation.freq),
            Param::Write("state_ptr", a.state),
            Param::Read("slots_ptr", a.slots),
            Param::Read("positions_ptr", a.positions),
            Param::Read("offsets_ptr", a.offsets),
            Param::Int("requests", requests),
            Param::Int("tokens", tokens),
            Param::Int("pool_rows", pool_rows),
            Param::Int("state_bytes", bytes),
            Param::Int("pool_kv", rows.pool_kv),
            Param::Int("pool_score", rows.pool_score),
            Param::Int("stored", rows.stored),
            Param::Int("keys", rows.keys),
            Param::Int("capacity", rows.capacity),
            Param::Float("eps", a.eps),
        ];
        params.extend(a.rotation.params());
        let [rope, yarn] = a.rotation.constants();
        launch(
            "compress",
            params,
            &[
                ("RATIO", Value::from(rows.ratio)),
                ("PROJ", Value::from(a.projections.width())),
                ("DIM", Value::from(dim)),
                ("INDEX", Value::from(a.wk.len())),
                ("BLOCK_C", Value::Integer(64)),
                lanes,
                rope,
                yarn,
                warps(4),
                ("num_stages", Value::Integer(1)),
            ],
            [tokens, 1, 1],
        )
    }
}

operator! {
    /// The entries each token's attention reads, the indexer's top `out.width()`: each token's
    /// score of the entries its position sees (the groups of `ratio` positions ended at or
    /// before it), `Σ_h relu(q_h · k) · w_h · scale` of its index queries `query` `[tokens,
    /// heads, index_dim]` BF16 and weights `weights` `[tokens, heads]` BF16 against the state's
    /// index keys (`keys` byte offset, `capacity` rows), into the scratch `scores` `[tokens,
    /// capacity]` FP32. `out` `[tokens, topk]` I32 lists the highest in increasing order, every
    /// visible entry while they number no more; `-1` fills the rest.
    SelectEntries, SelectEntriesArgs = "select_entries" {
        query: read,
        weights: read,
        state: read,
        slots: read,
        positions: read,
        offsets: read,
        keys: integer,
        capacity: integer,
        ratio: integer,
        scale: float,
        scores: write,
        out: write,
    }
}

struct SelectEntriesKernel;

impl Kernel<SelectEntries> for SelectEntriesKernel {
    fn launch(&self, a: SelectEntriesArgs<'_>) -> Result<()> {
        let shape = a.query.shape();
        let (tokens, heads, index) = (shape[0], shape[1], shape[2]);
        if tokens == 0 {
            return Ok(());
        }
        let (requests, bytes, pool_rows) = (a.offsets.len() - 1, a.state.width(), a.state.len());
        let lanes = request_lanes(a.offsets);
        let topk = a.out.width();

        launch(
            "select_entries",
            vec![
                Param::Read("q_ptr", a.query),
                Param::Read("w_ptr", a.weights),
                Param::Read("state_ptr", a.state),
                Param::Read("slots_ptr", a.slots),
                Param::Read("positions_ptr", a.positions),
                Param::Read("offsets_ptr", a.offsets),
                Param::Write("scores_ptr", a.scores),
                Param::Write("out_ptr", a.out),
                Param::Int("requests", requests),
                Param::Int("tokens", tokens),
                Param::Int("pool_rows", pool_rows),
                Param::Int("state_bytes", bytes),
                Param::Int("keys", a.keys),
                Param::Int("capacity", a.capacity),
                Param::Float("scale", a.scale),
            ],
            &[
                ("RATIO", Value::from(a.ratio)),
                ("HEADS", Value::from(heads)),
                ("INDEX", Value::from(index)),
                ("TOPK", Value::from(topk)),
                ("BLOCK", Value::Integer(64)),
                lanes,
                warps(4),
                ("num_stages", Value::Integer(1)),
            ],
            [tokens, 1, 1],
        )
    }
}

operator! {
    /// Each token's heads of `query` `[tokens, heads, dim]` BF16 over its window's keys (the
    /// step's `keys` `[tokens, dim]`, the earlier ones the state's ring at byte offset `ring`,
    /// one row a position modulo `window`) and the state's entries (byte offset `stored`) that
    /// `list` `[tokens, topk]` I32 names (`-1` none; `topk` 0: none at all, `list` unread),
    /// with a sink of logit `sink[h]` in each head's softmax: `out` `[tokens, heads, dim]`
    /// BF16.
    Attend, AttendArgs = "attend" {
        query: read,
        keys: read,
        list: read,
        state: read,
        slots: read,
        sink: read,
        positions: read,
        offsets: read,
        ring: integer,
        stored: integer,
        window: integer,
        topk: integer,
        scale: float,
        out: write,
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
                Param::Read("list_ptr", a.list),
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
                Param::Int("ring", a.ring),
                Param::Int("stored", a.stored),
                Param::Float("scale", a.scale),
            ],
            &[
                ("HEADS", Value::from(heads)),
                ("GROUP", Value::from(group)),
                ("DIM", Value::from(dim)),
                ("WINDOW", Value::from(a.window)),
                ("TOPK", Value::from(a.topk)),
                ("BLOCK", Value::Integer(32)),
                lanes,
                warps(8),
                ("num_stages", Value::Integer(2)),
            ],
            [tokens, heads / group, 1],
        )
    }
}

operator! {
    /// The step's tokens written into their requests' state: each window key of `keys` `[tokens,
    /// dim]` into the ring at byte offset `ring` (one row a position modulo `window`) and, for
    /// a source that pools `ratio` > 1 positions an entry, each token's `projections` `[tokens,
    /// 2 · dim]` FP32 into its pool ring (`pool_kv`, `pool_score`); `projections` is unread
    /// otherwise.
    Commit, CommitArgs = "commit" {
        keys: read,
        projections: read,
        positions: read,
        offsets: read,
        slots: read,
        ring: integer,
        window: integer,
        ratio: integer,
        pool_kv: integer,
        pool_score: integer,
        state: write,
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

        launch(
            "commit",
            vec![
                Param::Read("keys_ptr", a.keys),
                Param::Read("proj_ptr", a.projections),
                Param::Read("positions_ptr", a.positions),
                Param::Read("offsets_ptr", a.offsets),
                Param::Write("state_ptr", a.state),
                Param::Read("slots_ptr", a.slots),
                Param::Int("requests", requests),
                Param::Int("tokens", tokens),
                Param::Int("pool_rows", pool_rows),
                Param::Int("state_bytes", bytes),
                Param::Int("ring", a.ring),
                Param::Int("pool_kv", a.pool_kv),
                Param::Int("pool_score", a.pool_score),
            ],
            &[
                ("RATIO", Value::from(a.ratio)),
                ("DIM", Value::from(dim)),
                ("WINDOW", Value::from(a.window)),
                ("BLOCK", Value::Integer(512)),
                lanes,
                warps(4),
                ("num_stages", Value::Integer(1)),
            ],
            [tokens, 1, 1],
        )
    }
}

operator! {
    /// Each token's engram table rows (`out` `[tokens, layers, (ngram - 1) · heads]` I32): the
    /// hashes of the n-grams ending at it, over the normalized ids `map` `[vocabulary]` I32 of
    /// its token `ids` and the `ngram - 1` before it (`pad`'s before the sequence; the ones
    /// before the request's first position of the step from the state's `history`, one I32 a
    /// position modulo `ngram`), each layer's I64 `multipliers` `[layers, ngram, 2]` U32 words,
    /// its `primes` `[layers, ngram - 1, heads]` I32 and its heads' row ranges' `starts`
    /// `[layers, (ngram - 1) · heads]` I32.
    EngramHash, EngramHashArgs = "engram_hash" {
        ids: read,
        positions: read,
        offsets: read,
        slots: read,
        state: read,
        map: read,
        multipliers: read,
        primes: read,
        starts: read,
        history: integer,
        pad: integer,
        out: write,
    }
}

struct EngramHashKernel;

impl Kernel<EngramHash> for EngramHashKernel {
    fn launch(&self, a: EngramHashArgs<'_>) -> Result<()> {
        let tokens = a.ids.len();
        if tokens == 0 {
            return Ok(());
        }
        let (requests, bytes, pool_rows) = (a.offsets.len() - 1, a.state.width(), a.state.len());
        let lanes = request_lanes(a.offsets);
        let (layers, ngram) = (a.multipliers.shape()[0], a.multipliers.shape()[1]);
        let heads = a.primes.shape()[2];

        launch(
            "engram_hash",
            vec![
                Param::Read("ids_ptr", a.ids),
                Param::Read("positions_ptr", a.positions),
                Param::Read("offsets_ptr", a.offsets),
                Param::Read("slots_ptr", a.slots),
                Param::Read("state_ptr", a.state),
                Param::Read("map_ptr", a.map),
                Param::Read("multipliers_ptr", a.multipliers),
                Param::Read("primes_ptr", a.primes),
                Param::Read("starts_ptr", a.starts),
                Param::Write("out_ptr", a.out),
                Param::Int("requests", requests),
                Param::Int("tokens", tokens),
                Param::Int("pool_rows", pool_rows),
                Param::Int("state_bytes", bytes),
                Param::Int("history", a.history),
                Param::Int("vocabulary", a.map.len()),
                Param::Int("pad", a.pad),
            ],
            &[
                ("LAYERS", Value::from(layers)),
                ("NGRAM", Value::from(ngram)),
                ("HEADS", Value::from(heads)),
                lanes,
                warps(1),
            ],
            [tokens, 1, 1],
        )
    }
}

operator! {
    /// Each request's last `ngram` normalized ids of the step (`map` of its `ids`) written into
    /// its state's `history`, one I32 a position modulo `ngram`.
    EngramRecord, EngramRecordArgs = "engram_record" {
        ids: read,
        positions: read,
        offsets: read,
        slots: read,
        map: read,
        history: integer,
        ngram: integer,
        state: write,
    }
}

struct EngramRecordKernel;

impl Kernel<EngramRecord> for EngramRecordKernel {
    fn launch(&self, a: EngramRecordArgs<'_>) -> Result<()> {
        let tokens = a.ids.len();
        if tokens == 0 {
            return Ok(());
        }
        let (requests, bytes, pool_rows) = (a.offsets.len() - 1, a.state.width(), a.state.len());
        let lanes = request_lanes(a.offsets);

        launch(
            "engram_record",
            vec![
                Param::Read("ids_ptr", a.ids),
                Param::Read("positions_ptr", a.positions),
                Param::Read("offsets_ptr", a.offsets),
                Param::Read("slots_ptr", a.slots),
                Param::Write("state_ptr", a.state),
                Param::Read("map_ptr", a.map),
                Param::Int("requests", requests),
                Param::Int("tokens", tokens),
                Param::Int("pool_rows", pool_rows),
                Param::Int("state_bytes", bytes),
                Param::Int("history", a.history),
                Param::Int("vocabulary", a.map.len()),
            ],
            &[("NGRAM", Value::from(a.ngram)), lanes, warps(1)],
            [tokens, 1, 1],
        )
    }
}

operator! {
    /// Each token's rows of the engram table of layer `layer` (`hashes` [`EngramHash`]'s output)
    /// that this rank holds (rows `first ..` of the table, `table` `[rows, dim]` E4M3 with one
    /// E8M0 `scale` per 32), decoded to BF16, the others zero: `out` `[tokens, cols · dim]`.
    EngramLookup, EngramLookupArgs = "engram_lookup" {
        hashes: read,
        table: read,
        scale: read,
        layer: integer,
        first: integer,
        out: write,
    }
}

struct EngramLookupKernel;

impl Kernel<EngramLookup> for EngramLookupKernel {
    fn launch(&self, a: EngramLookupArgs<'_>) -> Result<()> {
        let tokens = a.hashes.len();
        if tokens == 0 {
            return Ok(());
        }
        let (layers, cols) = (a.hashes.shape()[1], a.hashes.shape()[2]);

        launch(
            "engram_lookup",
            vec![
                Param::Read("hashes_ptr", a.hashes),
                Param::Read("table_ptr", a.table),
                Param::Read("scale_ptr", a.scale),
                Param::Write("out_ptr", a.out),
                Param::Int("layer", a.layer),
                Param::Int("first", a.first),
                Param::Int("rows", a.table.len()),
            ],
            &[
                ("LAYERS", Value::from(layers)),
                ("COLS", Value::from(cols)),
                ("DIM", Value::from(a.table.width())),
                warps(2),
            ],
            [tokens, cols, 1],
        )
    }
}

operator! {
    /// Each token's streams `h` `[tokens, hc, dim]` BF16 with its engram value written in
    /// through each stream's gate: `kv` `[tokens, (hc + 1) · dim]` BF16 holds each stream's key
    /// and then the value, `q_weight` and `k_weight` `[hc, dim]` BF16 the gate's weights. `out`
    /// like `h`.
    EngramGate, EngramGateArgs = "engram_gate" {
        h: read,
        kv: read,
        q_weight: read,
        k_weight: read,
        eps: float,
        out: write,
    }
}

struct EngramGateKernel;

impl Kernel<EngramGate> for EngramGateKernel {
    fn launch(&self, a: EngramGateArgs<'_>) -> Result<()> {
        let shape = a.h.shape();
        let (tokens, hc, dim) = (shape[0], shape[1], shape[2]);
        if tokens == 0 {
            return Ok(());
        }

        launch(
            "engram_gate",
            vec![
                Param::Read("h_ptr", a.h),
                Param::Read("kv_ptr", a.kv),
                Param::Read("q_weight_ptr", a.q_weight),
                Param::Read("k_weight_ptr", a.k_weight),
                Param::Write("out_ptr", a.out),
                Param::Float("eps", a.eps),
            ],
            &[
                ("HC", Value::from(hc)),
                ("DIM", Value::from(dim)),
                ("BLOCK", Value::Integer(1024)),
                warps(4),
            ],
            [tokens, hc, 1],
        )
    }
}

/// Registers each operator's kernel, which the model calls with the interface's `call`.
pub fn register() {
    register::kernel::<BlockLinear>("", BlockLinearKernel);
    register::kernel::<Swiglu>("", SwigluKernel);
    register::kernel::<Route>("", RouteKernel);
    register::kernel::<Align>("", AlignKernel);
    register::kernel::<ExpertUp>("", ExpertUpKernel);
    register::kernel::<ExpertDown>("", ExpertDownKernel);
    register::kernel::<Combine>("", CombineKernel);
    register::kernel::<AddRound>("", AddRoundKernel);
    register::kernel::<HcMix>("", HcMixKernel);
    register::kernel::<HcWeights>("", HcWeightsKernel);
    register::kernel::<HcReduce>("", HcReduceKernel);
    register::kernel::<HcPost>("", HcPostKernel);
    register::kernel::<HcExpand>("", HcExpandKernel);
    register::kernel::<RopeHeads>("", RopeHeadsKernel);
    register::kernel::<KeyPrepare>("", KeyPrepareKernel);
    register::kernel::<Compress>("", CompressKernel);
    register::kernel::<SelectEntries>("", SelectEntriesKernel);
    register::kernel::<Attend>("", AttendKernel);
    register::kernel::<Commit>("", CommitKernel);
    register::kernel::<EngramHash>("", EngramHashKernel);
    register::kernel::<EngramRecord>("", EngramRecordKernel);
    register::kernel::<EngramLookup>("", EngramLookupKernel);
    register::kernel::<EngramGate>("", EngramGateKernel);
}
