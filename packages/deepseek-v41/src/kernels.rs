//! The operators DeepSeek-V4.1 computes beyond the base's, each with its Triton program
//! (`deepseek_v41.py`): the block-scaled products, the routed experts, the engram lookups, the
//! hyper-connections and the attention over a request's rows of the appended context.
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
const PROGRAMS: [&str; 26] = [
    "block_linear",
    "linear_sum",
    "swiglu",
    "route",
    "align",
    "quantize",
    "expert_gemm",
    "expert_act",
    "combine",
    "add_round",
    "hc_mix",
    "hc_mix_sum",
    "hc_weights",
    "hc_reduce",
    "hc_post",
    "hc_expand",
    "rope_heads",
    "key_prepare",
    "compress",
    "select_entries",
    "attend",
    "attend_sum",
    "commit",
    "engram_hash",
    "engram_lookup",
    "engram_gate",
];

/// The file of every program's module, `<program>.py`, each holding the whole source.
const FILES: [File; 26] = [
    File {
        path: "block_linear.py",
        text: TEXT,
    },
    File {
        path: "linear_sum.py",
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
        path: "quantize.py",
        text: TEXT,
    },
    File {
        path: "expert_gemm.py",
        text: TEXT,
    },
    File {
        path: "expert_act.py",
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
        path: "hc_mix_sum.py",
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
        path: "attend_sum.py",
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

/// The streaming multiprocessors of the device the deployment serves on (a GB200's), which a
/// launch of few output tiles splits its depth to fill.
const DEVICE_SMS: usize = 152;

/// The programs a product of few rows aims at: twice the device's multiprocessors.
const LINEAR_PROGRAMS: usize = 2 * DEVICE_SMS;

/// The fewest channels of the depth one program of a split product sums.
const LINEAR_CHUNK: usize = 512;

/// The weight rows of one program of [`BlockLinear`] at a decode: the product's first operand.
const LINEAR_COLUMNS: usize = 128;

impl Kernel<BlockLinear> for BlockLinearKernel {
    fn launch(&self, a: BlockLinearArgs<'_>) -> Result<()> {
        let rows = a.x.len();
        let (columns, depth) = (a.weight.len() / a.groups, a.x.width() / a.groups);
        if rows == 0 {
            return Ok(());
        }
        let blocked = a.weight.dtype() == DType::Fp8;
        if a.weight.width() != depth
            || depth % 128 != 0
            || a.out.width() != a.groups * columns
            || (a.quantize == 1) != blocked
        {
            return Err(Error::new(format!(
                "block_linear of {:?} over {} groups of {:?} ({:?}, quantize {}) into {:?}",
                a.x.shape(),
                a.groups,
                a.weight.shape(),
                a.weight.dtype(),
                a.quantize,
                a.out.shape()
            )));
        }

        // The rows are the product's second operand: a decode's few rows take its narrowest
        // tile; a prefill's take 64 against 256 weight rows, the fastest of a sweep of tiles,
        // warps and stages over one rank's projections at 2048 rows on a GB200 (wq_a 124 -> 92
        // us, the shared expert's up_gate 243 -> 177 us against 128 by 128).
        let (tile, block_n) = match rows {
            0..=16 => (16, LINEAR_COLUMNS),
            17..=32 => (32, LINEAR_COLUMNS),
            33..=64 => (64, LINEAR_COLUMNS),
            65..=255 => (128, LINEAR_COLUMNS),
            _ => (64, 2 * LINEAR_COLUMNS),
        };
        // An E4M3 weight is read 128 codes a row at a time, a 16-bit one 64.
        let block_k = if blocked { 128 } else { 64 };

        // Few output tiles split the depth into runs that fill the device, each run's FP32 sum
        // a plane of a temporary that `linear_sum` adds in order: the same sum whatever the
        // schedule, rounded once.
        let programs = columns.div_ceil(block_n) * rows.div_ceil(tile) * a.groups;
        let splits = LINEAR_PROGRAMS
            .div_ceil(programs)
            .clamp(1, (depth / LINEAR_CHUNK).max(1));
        let chunk = depth.div_ceil(splits).div_ceil(block_k) * block_k;
        let splits = depth.div_ceil(chunk);

        let (x_pitch, out_pitch) = (a.x.width(), a.out.width());
        let count = rows * a.groups * columns;
        let mut partial = match splits {
            1 => None,
            _ => Some(Tensor::temporary(&[splits, count], DType::F32)),
        };
        let target = match partial.as_mut() {
            Some(partial) => Param::Write("out_ptr", partial),
            None => Param::Write("out_ptr", &mut *a.out),
        };
        launch(
            "block_linear",
            vec![
                Param::Read("x_ptr", a.x),
                Param::Read("w_ptr", a.weight),
                Param::Read("s_ptr", a.scale),
                target,
                Param::Int("rows", rows),
                Param::Int("columns", columns),
                Param::Int("depth", depth),
                Param::Int("x_pitch", x_pitch),
                Param::Int("out_pitch", out_pitch),
                Param::Int("chunk", chunk),
                Param::Int("groups", a.groups),
            ],
            &[
                ("BLOCK_M", Value::from(tile)),
                ("BLOCK_N", Value::from(block_n)),
                ("BLOCK_K", Value::from(block_k)),
                ("WEIGHT", Value::Integer(i64::from(blocked))),
                ("SPLIT", Value::Bool(splits > 1)),
                warps(4),
                ("num_stages", Value::Integer(3)),
            ],
            [
                columns.div_ceil(block_n),
                rows.div_ceil(tile),
                a.groups * splits,
            ],
        )?;

        let Some(partial) = partial else {
            return Ok(());
        };
        launch(
            "linear_sum",
            vec![
                Param::Read("partial_ptr", &partial),
                Param::Write("out_ptr", a.out),
                Param::Int("count", count),
                Param::Int("splits", splits),
            ],
            &[("BLOCK", Value::Integer(1024)), warps(4)],
            [count.div_ceil(1024), 1, 1],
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

/// The routes up to which a rank's experts group them in tiles of sixteen slots (a decode's),
/// beyond which in tiles of thirty-two (a prefill's).
const DECODE_ROUTES: usize = 1024;

/// The routes of `routes` routes to `held` experts grouped by expert, each expert's run padded
/// to whole tiles of `tile` slots: [`Align`]'s output, `held` I32 of scratch, the slots' routes
/// and the tiles' experts.
#[derive(Clone, Copy, Debug)]
pub struct Grouping {
    pub held: usize,
    pub capacity: usize,
    pub tiles: usize,
    /// The slots of a tile: the rows of a grouped product's tile, sixteen for a decode's
    /// routes and thirty-two for a prefill's.
    pub tile: usize,
}

impl Grouping {
    pub fn new(routes: usize, held: usize) -> Self {
        let tile = match routes {
            0..=DECODE_ROUTES => 16,
            _ => 32,
        };
        let capacity = (routes + held * (tile - 1)).div_ceil(tile) * tile;

        Self {
            held,
            capacity,
            tiles: capacity / tile,
            tile,
        }
    }

    /// The I32 elements of [`Align`]'s output.
    pub fn elements(&self) -> usize {
        self.held + self.capacity + self.tiles
    }
}

operator! {
    /// The routes `routes` ([`Route`]'s output) to the `held` experts from `first` on, grouped
    /// by expert in tiles of [`Grouping::tile`] slots: `out` I32 of [`Grouping::elements`], the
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
                ("BLOCK_M", Value::from(grouping.tile)),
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
    /// products of its token's row of `x` `[tokens, depth]`, quantized to E4M3 per 32, each
    /// rounded to BF16. `up_gate` `[held, 2 · width, depth / 2]` U8 holds each held expert's FP4
    /// gate rows, then its up rows, `scale` `[held, 2 · width, depth / 32]` their E8M0 scales;
    /// `aligned` is [`Align`]'s output and `routes` [`Route`]'s; `out` `[capacity, width]` BF16.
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

/// The weight rows of one program of an expert product, the first operand of its MXFP4
/// product, and the channels of the depth it reads at a time.
const EXPERT_COLUMNS: usize = 128;
const EXPERT_DEPTH: usize = 256;

/// The activations `x` `[rows, width]` BF16 as a block-scaled product's operand: their E4M3
/// codes and E8M0 scales per 32 (`quantize`), each a temporary.
fn quantized(x: &Tensor) -> Result<(Tensor, Tensor)> {
    let (rows, width) = (x.len(), x.width());
    let mut codes = Tensor::temporary(&[rows, width], DType::Fp8);
    let mut scales = Tensor::temporary(&[rows, width / 32], DType::U8);

    launch(
        "quantize",
        vec![
            Param::Read("x_ptr", x),
            Param::Write("codes_ptr", &mut codes),
            Param::Write("scales_ptr", &mut scales),
            Param::Int("rows", rows),
            Param::Int("width", width),
        ],
        &[("BLOCK", Value::Integer(1024)), warps(4)],
        [rows, width.div_ceil(1024), 1],
    )?;
    Ok((codes, scales))
}

/// The arguments of one launch of `expert_gemm`: the quantized activations, the grouping and
/// its output, the FP4 stacks and their scales, the output, whether the activations are the
/// tokens' rows (else the slots'), and the tiles of the depth in flight (measured best: one
/// for the first product's 5120 channels, two for the second's 2304).
struct ExpertGemm<'a> {
    activations: &'a (Tensor, Tensor),
    aligned: &'a Tensor,
    grouping: Grouping,
    weight: &'a Tensor,
    scale: &'a Tensor,
    out: &'a mut Tensor,
    top: usize,
    by_token: bool,
    stages: i64,
}

/// Launches `expert_gemm` over every column tile of the stacks' rows and every route tile.
fn expert_gemm(a: ExpertGemm<'_>) -> Result<()> {
    let (width, depth) = (a.weight.shape()[1], a.weight.shape()[2] * 2);
    if width % EXPERT_COLUMNS != 0 || depth % EXPERT_DEPTH != 0 {
        return Err(Error::new(format!(
            "expert stacks of {:?}: no whole tiles of {EXPERT_COLUMNS} rows and {EXPERT_DEPTH} \
             channels",
            a.weight.shape()
        )));
    }

    launch(
        "expert_gemm",
        vec![
            Param::Read("codes_ptr", &a.activations.0),
            Param::Read("scales_ptr", &a.activations.1),
            Param::Read("aligned_ptr", a.aligned),
            Param::Read("w_ptr", a.weight),
            Param::Read("s_ptr", a.scale),
            Param::Write("out_ptr", a.out),
            Param::Int("width", width),
            Param::Int("depth", depth),
            Param::Int("held", a.grouping.held),
            Param::Int("capacity", a.grouping.capacity),
        ],
        &[
            ("TOP", Value::from(a.top)),
            ("BY_TOKEN", Value::Bool(a.by_token)),
            ("BLOCK_M", Value::from(a.grouping.tile)),
            ("BLOCK_N", Value::from(EXPERT_COLUMNS)),
            ("BLOCK_K", Value::from(EXPERT_DEPTH)),
            warps(4),
            ("num_stages", Value::Integer(a.stages)),
        ],
        [width / EXPERT_COLUMNS, a.grouping.tiles, 1],
    )
}

struct ExpertUpKernel;

/// The channels of a slot one program of the experts' activation computes.
const ACT_CHANNELS: usize = 256;

impl Kernel<ExpertUp> for ExpertUpKernel {
    fn launch(&self, a: ExpertUpArgs<'_>) -> Result<()> {
        let (width, top) = (a.out.width(), a.routes.width() / 2);
        let grouping = Grouping::new(a.x.len() * top, a.up_gate.len());
        if a.x.is_empty() {
            return Ok(());
        }

        // The tokens quantized once, their gate and up products as one product of the stacks'
        // rows (BF16, as the reference rounds them), then the activation of each slot.
        let activations = quantized(a.x)?;
        let mut products = Tensor::temporary(&[grouping.capacity, 2 * width], DType::Bf16);
        expert_gemm(ExpertGemm {
            activations: &activations,
            aligned: a.aligned,
            grouping,
            weight: a.up_gate,
            scale: a.scale,
            out: &mut products,
            top,
            by_token: true,
            stages: 1,
        })?;
        drop(activations);

        launch(
            "expert_act",
            vec![
                Param::Read("x_ptr", &products),
                Param::Read("aligned_ptr", a.aligned),
                Param::Read("routes_ptr", a.routes),
                Param::Write("out_ptr", a.out),
                Param::Int("width", width),
                Param::Float("limit", a.limit),
                Param::Int("held", grouping.held),
                Param::Int("capacity", grouping.capacity),
            ],
            // Runs of 256 channels: at a prefill's grouping on a GB200, 101.7 us in runs of
            // 1024 and 50.0 us in runs of 256.
            &[
                ("TOP", Value::from(top)),
                ("BLOCK_M", Value::from(grouping.tile)),
                ("BLOCK", Value::from(ACT_CHANNELS)),
                warps(4),
            ],
            [width.div_ceil(ACT_CHANNELS), grouping.tiles, 1],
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
        let routes = a.out.len();
        let grouping = Grouping::new(routes, a.down.len());
        if routes == 0 {
            return Ok(());
        }
        // The slots' own rows are the activations, so no route's token is looked up.
        let activations = quantized(a.h)?;
        expert_gemm(ExpertGemm {
            activations: &activations,
            aligned: a.aligned,
            grouping,
            weight: a.down,
            scale: a.scale,
            out: a.out,
            top: 1,
            by_token: false,
            stages: 2,
        })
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

/// The channels of the depth one program of `hc_mix` reads at a time.
const MIX_DEPTH: usize = 32;

/// The programs `hc_mix` aims at: twice the device's multiprocessors.
const MIX_PROGRAMS: usize = 2 * DEVICE_SMS;

impl Kernel<HcMix> for HcMixKernel {
    fn launch(&self, a: HcMixArgs<'_>) -> Result<()> {
        let tokens = a.x.len();
        let width = a.x.shape().iter().skip(1).product::<usize>();
        let mixes = a.weight.len();
        if tokens == 0 {
            return Ok(());
        }

        // The depth in runs that fill the device, each run's products and squares a plane of a
        // temporary, which `hc_mix_sum` adds in order: the same sums whatever the schedule.
        // A decode's tokens take tiles of sixteen, a prefill's of 128.
        let (block_t, warp_count) = match tokens {
            0..=256 => (16, 4),
            _ => (128, 8),
        };
        let padded = mixes.next_power_of_two().max(16);
        let tiles = tokens.div_ceil(block_t);
        let runs = MIX_PROGRAMS.div_ceil(tiles).clamp(1, (width / 256).max(1));
        let chunk = width.div_ceil(runs).div_ceil(MIX_DEPTH) * MIX_DEPTH;
        let runs = width.div_ceil(chunk);
        let mut partial = Tensor::temporary(&[runs, tokens, padded + 1], DType::F32);
        let shape = [
            ("MIXES", Value::from(mixes)),
            ("PADDED", Value::from(padded)),
        ];

        launch(
            "hc_mix",
            vec![
                Param::Read("x_ptr", a.x),
                Param::Read("fn_ptr", a.weight),
                Param::Write("partial_ptr", &mut partial),
                Param::Int("tokens", tokens),
                Param::Int("width", width),
                Param::Int("chunk", chunk),
            ],
            &[
                shape[0],
                shape[1],
                ("BLOCK_T", Value::from(block_t)),
                ("BLOCK_K", Value::from(MIX_DEPTH)),
                warps(warp_count),
            ],
            [tiles, runs, 1],
        )?;
        launch(
            "hc_mix_sum",
            vec![
                Param::Read("partial_ptr", &partial),
                Param::Write("out_ptr", a.out),
                Param::Int("tokens", tokens),
                Param::Int("width", width),
                Param::Int("runs", runs),
                Param::Float("eps", a.eps),
            ],
            &[shape[0], shape[1], warps(1)],
            [tokens, 1, 1],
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

/// Where a compressing source's values lie in a position's row of the context, in BF16
/// elements: a group's entry and index key in the row of the group's last position, and each
/// position's pooled projections in its own row.
#[derive(Clone, Copy, Debug)]
pub struct SourceRows {
    /// The positions one entry pools.
    pub ratio: usize,
    /// A group's entry, `head_dim` BF16.
    pub entry: usize,
    /// A group's index key, `index_head_dim` BF16.
    pub key: usize,
    /// The compressor's projections of the position, `2 · head_dim` FP32: its keys, then its
    /// scores; a source of ratio 1 keeps none.
    pub pool: usize,
    /// The groups a request's context reaches at most.
    pub capacity: usize,
}

/// What a layer's programs read of the step's place in the context: the rows of every
/// position, `[pages, page, width]` BF16 (the index keys of the context's layer 0, one row a
/// position), each request's pages `tables` `[requests, pitch]` U32, and each token's cache
/// slot `slots` `[tokens]` I32, negative for a token that writes none.
#[derive(Clone, Copy)]
pub struct Place<'a> {
    pub tables: &'a Tensor,
    pub slots: &'a Tensor,
    pub positions: &'a Tensor,
    pub offsets: &'a Tensor,
}

impl<'a> Place<'a> {
    /// The place's launch arguments, after the program's rows: tables, slots, positions,
    /// offsets.
    fn params(&self) -> [Param<'a>; 4] {
        [
            Param::Read("tables_ptr", self.tables),
            Param::Read("slots_ptr", self.slots),
            Param::Read("positions_ptr", self.positions),
            Param::Read("offsets_ptr", self.offsets),
        ]
    }

    /// The integer arguments every program over the context reads: the requests, the tokens,
    /// a row's elements and the tables' pitch.
    fn sizes(&self, rows: &Tensor) -> [Param<'a>; 4] {
        [
            Param::Int("requests", self.offsets.len() - 1),
            Param::Int("tokens", self.positions.len()),
            Param::Int("width", rows.width()),
            Param::Int("pitch", self.tables.width()),
        ]
    }

    /// The constants of the place: the positions of a page and the request lanes.
    fn constants(&self, rows: &Tensor) -> [Constant; 2] {
        [
            ("PAGE", Value::from(rows.shape()[1])),
            request_lanes(self.offsets),
        ]
    }

    fn arguments(&self) -> [Arg<'a>; 4] {
        [
            Arg::Read(self.tables),
            Arg::Read(self.slots),
            Arg::Read(self.positions),
            Arg::Read(self.offsets),
        ]
    }
}

/// The arguments of [`Commit`].
pub struct CommitArgs<'a> {
    /// `[tokens, dim]` BF16: the step's window keys.
    pub keys: &'a Tensor,
    /// `[tokens, 2 · dim]` FP32: a pooling source's projections, unread otherwise.
    pub projections: &'a Tensor,
    pub rows: &'a mut Tensor,
    pub place: Place<'a>,
    /// The element of a row the layer's window key lies at.
    pub window: usize,
    /// The positions an entry of the layer's own source pools (`0` or `1`: none kept), and
    /// where its projections lie.
    pub ratio: usize,
    pub pool: usize,
}

/// The step's tokens' rows of a layer: each window key, and a pooling source's projections.
pub struct Commit;

impl Op for Commit {
    const NAME: &'static str = "commit";
    type Args<'a> = CommitArgs<'a>;

    fn arguments<'a>(a: &'a mut CommitArgs<'_>) -> Vec<Arg<'a>> {
        let mut arguments = vec![Arg::Read(a.keys), Arg::Read(a.projections)];
        arguments.extend(a.place.arguments());
        arguments.extend([
            Arg::Integer(a.window),
            Arg::Integer(a.ratio),
            Arg::Integer(a.pool),
            Arg::Write(a.rows),
        ]);
        arguments
    }
}

struct CommitKernel;

impl Kernel<Commit> for CommitKernel {
    fn launch(&self, a: CommitArgs<'_>) -> Result<()> {
        let (tokens, dim) = (a.keys.len(), a.keys.width());
        if tokens == 0 {
            return Ok(());
        }
        let [page, lanes] = a.place.constants(a.rows);
        let sizes = a.place.sizes(a.rows);

        let mut params = vec![
            Param::Read("keys_ptr", a.keys),
            Param::Read("proj_ptr", a.projections),
            Param::Write("rows_ptr", a.rows),
        ];
        params.extend(a.place.params());
        params.extend(sizes);
        params.extend([Param::Int("window", a.window), Param::Int("pool", a.pool)]);
        launch(
            "commit",
            params,
            &[
                ("RATIO", Value::from(a.ratio)),
                ("DIM", Value::from(dim)),
                ("BLOCK", Value::Integer(512)),
                page,
                lanes,
                warps(4),
                ("num_stages", Value::Integer(1)),
            ],
            [tokens, 1, 1],
        )
    }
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
    pub rows: &'a mut Tensor,
    pub place: Place<'a>,
    pub source: SourceRows,
    pub eps: f32,
}

/// The entries and index keys the step's tokens complete, written into their rows: each token
/// at the end of a group of `ratio` positions pools the group's keys, normalizes them, and
/// writes the latent's index key and its entry, each turned at the group's first position and
/// rounded to E2M1.
pub struct Compress;

impl Op for Compress {
    const NAME: &'static str = "compress";
    type Args<'a> = CompressArgs<'a>;

    fn arguments<'a>(a: &'a mut CompressArgs<'_>) -> Vec<Arg<'a>> {
        let mut arguments = vec![
            Arg::Read(a.projections),
            Arg::Read(a.norm),
            Arg::Read(a.wk),
            Arg::Read(a.k_norm),
            Arg::Read(a.rotation.freq),
        ];
        arguments.extend(a.place.arguments());
        arguments.push(Arg::Write(a.rows));
        arguments
    }
}

struct CompressKernel;

impl Kernel<Compress> for CompressKernel {
    fn launch(&self, a: CompressArgs<'_>) -> Result<()> {
        let (tokens, dim) = (a.projections.len(), a.norm.len());
        if tokens == 0 {
            return Ok(());
        }
        let [page, lanes] = a.place.constants(a.rows);
        let sizes = a.place.sizes(a.rows);
        let source = a.source;

        let mut params = vec![
            Param::Read("proj_ptr", a.projections),
            Param::Read("norm_ptr", a.norm),
            Param::Read("wk_ptr", a.wk),
            Param::Read("k_norm_ptr", a.k_norm),
            Param::Read("freq_ptr", a.rotation.freq),
            Param::Write("rows_ptr", a.rows),
        ];
        params.extend(a.place.params());
        params.extend(sizes);
        params.extend([
            Param::Int("entry", source.entry),
            Param::Int("key", source.key),
            Param::Int("pool", source.pool),
            Param::Float("eps", a.eps),
        ]);
        params.extend(a.rotation.params());
        let [rope, yarn] = a.rotation.constants();
        launch(
            "compress",
            params,
            &[
                ("RATIO", Value::from(source.ratio)),
                ("PROJ", Value::from(a.projections.width())),
                ("DIM", Value::from(dim)),
                ("INDEX", Value::from(a.wk.len())),
                ("BLOCK_C", Value::Integer(64)),
                page,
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

/// The arguments of [`SelectEntries`].
pub struct SelectEntriesArgs<'a> {
    /// `[tokens, heads, index_dim]` BF16 and `[tokens, heads]` BF16: the index queries and
    /// their heads' weights.
    pub query: &'a Tensor,
    pub weights: &'a Tensor,
    pub rows: &'a Tensor,
    pub place: Place<'a>,
    pub source: SourceRows,
    pub scale: f32,
    /// `[tokens, capacity]` FP32 scratch.
    pub scores: &'a mut Tensor,
    /// `[tokens, topk]` I32.
    pub out: &'a mut Tensor,
}

/// The entries each token's attention reads, the indexer's top `out.width()`: each token's
/// score of the entries its position sees (the groups of `ratio` positions ended at or before
/// it), `Σ_h relu(q_h · k) · w_h · scale` of its index queries against the source's index keys,
/// into the scratch `scores`. `out` lists the highest in increasing order, every visible entry
/// while they number no more; `-1` fills the rest.
pub struct SelectEntries;

impl Op for SelectEntries {
    const NAME: &'static str = "select_entries";
    type Args<'a> = SelectEntriesArgs<'a>;

    fn arguments<'a>(a: &'a mut SelectEntriesArgs<'_>) -> Vec<Arg<'a>> {
        let mut arguments = vec![Arg::Read(a.query), Arg::Read(a.weights), Arg::Read(a.rows)];
        arguments.extend(a.place.arguments());
        arguments.extend([Arg::Write(a.scores), Arg::Write(a.out)]);
        arguments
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
        let [page, lanes] = a.place.constants(a.rows);
        let sizes = a.place.sizes(a.rows);
        let topk = a.out.width();

        let mut params = vec![
            Param::Read("q_ptr", a.query),
            Param::Read("w_ptr", a.weights),
            Param::Read("rows_ptr", a.rows),
        ];
        params.extend(a.place.params());
        params.extend([
            Param::Write("scores_ptr", a.scores),
            Param::Write("out_ptr", a.out),
        ]);
        params.extend(sizes);
        params.extend([
            Param::Int("key", a.source.key),
            Param::Int("capacity", a.source.capacity),
            Param::Float("scale", a.scale),
        ]);
        launch(
            "select_entries",
            params,
            &[
                ("RATIO", Value::from(a.source.ratio)),
                ("HEADS", Value::from(heads)),
                ("INDEX", Value::from(index)),
                ("TOPK", Value::from(topk)),
                ("BLOCK", Value::Integer(64)),
                page,
                lanes,
                warps(4),
                ("num_stages", Value::Integer(1)),
            ],
            [tokens, 1, 1],
        )
    }
}

/// The arguments of [`Attend`].
pub struct AttendArgs<'a> {
    /// `[tokens, heads, dim]` BF16.
    pub query: &'a Tensor,
    /// `[tokens, topk]` I32: the entries each token attends (`-1` none), unread when the layer
    /// attends no source.
    pub list: &'a Tensor,
    pub rows: &'a Tensor,
    pub place: Place<'a>,
    /// `[heads]` FP32: each head's sink logit.
    pub sink: &'a Tensor,
    /// The element of a row the layer's window key lies at, and the positions it attends.
    pub window: usize,
    pub positions: usize,
    /// The source whose entries the layer attends, if any.
    pub source: Option<SourceRows>,
    pub scale: f32,
    /// `[tokens, heads, dim]` BF16.
    pub out: &'a mut Tensor,
}

/// Each token's heads over its window's keys and the entries `list` names, with a sink of logit
/// `sink[h]` in each head's softmax.
pub struct Attend;

impl Op for Attend {
    const NAME: &'static str = "attend";
    type Args<'a> = AttendArgs<'a>;

    fn arguments<'a>(a: &'a mut AttendArgs<'_>) -> Vec<Arg<'a>> {
        let mut arguments = vec![Arg::Read(a.query), Arg::Read(a.list), Arg::Read(a.rows)];
        arguments.extend(a.place.arguments());
        arguments.extend([Arg::Read(a.sink), Arg::Write(a.out)]);
        arguments
    }
}

struct AttendKernel;

/// The key rows one block of [`Attend`]'s programs folds.
const ATTEND_BLOCK: usize = 32;

/// The most runs [`Attend`] cuts a token's keys into.
const ATTEND_PARTS: usize = 10;

impl Kernel<Attend> for AttendKernel {
    fn launch(&self, a: AttendArgs<'_>) -> Result<()> {
        let shape = a.query.shape();
        let (tokens, heads, dim) = (shape[0], shape[1], shape[2]);
        if tokens == 0 {
            return Ok(());
        }
        let [page, lanes] = a.place.constants(a.rows);
        let sizes = a.place.sizes(a.rows);
        let (topk, ratio, entry) = match a.source {
            Some(source) => (a.list.width(), source.ratio, source.entry),
            None => (0, 1, 0),
        };

        // A program attends sixteen heads of a token: the key rows it reads serve them all. A
        // step whose programs fill less than half the device cuts each token's keys into runs
        // of whole blocks, a program each, up to ten runs (a decode of 16 tokens: 68 us whole,
        // 17 us in ten runs on a GB200), and `attend_sum` merges the runs' softmaxes.
        let group = heads.min(16);
        let programs = tokens * (heads / group);
        let blocks = (a.positions + topk) / ATTEND_BLOCK;
        let parts = match 2 * programs > DEVICE_SMS {
            true => 1,
            false => LINEAR_PROGRAMS
                .div_ceil(programs)
                .clamp(1, ATTEND_PARTS.min(blocks.max(1))),
        };
        let mut partial = match parts {
            1 => Tensor::temporary(&[1], DType::F32),
            _ => Tensor::temporary(&[tokens, heads, parts, dim + 2], DType::F32),
        };

        let mut params = vec![
            Param::Read("q_ptr", a.query),
            Param::Read("list_ptr", a.list),
            Param::Read("rows_ptr", a.rows),
            Param::Read("tables_ptr", a.place.tables),
            Param::Read("slots_ptr", a.place.slots),
            Param::Read("sink_ptr", a.sink),
            Param::Read("positions_ptr", a.place.positions),
            Param::Read("offsets_ptr", a.place.offsets),
            Param::Write("out_ptr", &mut *a.out),
            Param::Write("partial_ptr", &mut partial),
        ];
        params.extend(sizes);
        params.extend([
            Param::Int("window", a.window),
            Param::Int("entry", entry),
            Param::Float("scale", a.scale),
        ]);
        launch(
            "attend",
            params,
            &[
                ("HEADS", Value::from(heads)),
                ("GROUP", Value::from(group)),
                ("DIM", Value::from(dim)),
                ("WINDOW", Value::from(a.positions)),
                ("TOPK", Value::from(topk)),
                ("RATIO", Value::from(ratio)),
                ("BLOCK", Value::from(ATTEND_BLOCK)),
                ("PARTS", Value::from(parts)),
                page,
                lanes,
                warps(8),
                ("num_stages", Value::Integer(2)),
            ],
            [tokens, heads / group, parts],
        )?;
        if parts == 1 {
            return Ok(());
        }

        launch(
            "attend_sum",
            vec![
                Param::Read("partial_ptr", &partial),
                Param::Read("sink_ptr", a.sink),
                Param::Write("out_ptr", a.out),
            ],
            &[
                ("HEADS", Value::from(heads)),
                ("DIM", Value::from(dim)),
                ("PARTS", Value::from(parts)),
                ("LANES", Value::from(parts.next_power_of_two())),
                warps(4),
            ],
            [tokens, heads, 1],
        )
    }
}

operator! {
    /// Each token's engram table rows (`out` `[tokens, layers, (ngram - 1) · heads]` I32): the
    /// hashes of the n-grams ending at it, over the normalized ids `map` `[vocabulary]` I32 of
    /// its token `ids` and the `ngram - 1` before it (the ones before the request's first
    /// position of the step from `history` `[requests, ngram - 1]` U32, the base's ids before
    /// each request's tokens, the pad token's before the sequence), each layer's I64
    /// `multipliers` `[layers, ngram, 2]` U32 words, its `primes` `[layers, ngram - 1, heads]`
    /// I32 and its heads' row ranges' `starts` `[layers, (ngram - 1) · heads]` I32.
    EngramHash, EngramHashArgs = "engram_hash" {
        ids: read,
        positions: read,
        offsets: read,
        history: read,
        map: read,
        multipliers: read,
        primes: read,
        starts: read,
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
        let requests = a.offsets.len() - 1;
        let lanes = request_lanes(a.offsets);
        let (layers, ngram) = (a.multipliers.shape()[0], a.multipliers.shape()[1]);
        let heads = a.primes.shape()[2];

        launch(
            "engram_hash",
            vec![
                Param::Read("ids_ptr", a.ids),
                Param::Read("positions_ptr", a.positions),
                Param::Read("offsets_ptr", a.offsets),
                Param::Read("history_ptr", a.history),
                Param::Read("map_ptr", a.map),
                Param::Read("multipliers_ptr", a.multipliers),
                Param::Read("primes_ptr", a.primes),
                Param::Read("starts_ptr", a.starts),
                Param::Write("out_ptr", a.out),
                Param::Int("requests", requests),
                Param::Int("tokens", tokens),
                Param::Int("vocabulary", a.map.len()),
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
    register::kernel::<EngramLookup>("", EngramLookupKernel);
    register::kernel::<EngramGate>("", EngramGateKernel);
}
