//! The rotary position kernels: the factor tables of a step's positions, the per-head RMS
//! normalization fused with the rotation, and the rotation alone, each a Triton program.
//!
//! A rotation turns the first `rotated` channels of each head, twice the factor tables' columns;
//! a rotation as wide as the head and a narrower one are two programs of one source, the narrower
//! taking its width as a launch word as well. The heads, the widths and the pairing are the
//! module's constants; the token count is the launch's.

use ops::compute::{self, Arg, Constant, File, Source, Value};
use ops::rope::{
    FactorsArgs, MAX_AXES, QkNormRope, QkNormRopeArgs, RopeApply, RopeApplyArgs, RotaryFactors,
    Rotation,
};
use ops::{Error, Kernel, LaunchGrid, Registry, Result};
use tensor::DType;

use crate::triton::pointer;

/// The source file of `name`, a Python module of this directory.
macro_rules! source {
    ($name:literal, $kernel:expr) => {
        Source::Triton {
            files: &[File {
                path: concat!($name, ".py"),
                text: include_str!(concat!($name, ".py")),
            }],
            module: $name,
            kernel: $kernel,
        }
    };
}

/// `rotary_factors`' programs: one position axis, and several, which take the axes' sections
/// as launch words.
const ROTARY_FACTORS: Source = source!("rotary_factors", "_rotary_factors_kernel");
const ROTARY_FACTORS_SECTIONED: Source =
    source!("rotary_factors", "_rotary_factors_sectioned_kernel");

/// `qk_norm_rope`'s programs: weighted or not, the rotation as wide as the head or narrower, and
/// the strided form.
const QK_NORM_ROPE: Source = source!("qk_norm_rope", "_qk_norm_rope_kernel");
const QK_NORM_ROPE_NARROWED: Source = source!("qk_norm_rope", "_qk_norm_rope_narrowed_kernel");
const QK_NORM_ROPE_UNWEIGHTED: Source = source!("qk_norm_rope", "_qk_norm_rope_unweighted_kernel");
const QK_NORM_ROPE_UNWEIGHTED_NARROWED: Source =
    source!("qk_norm_rope", "_qk_norm_rope_unweighted_narrowed_kernel");
const QK_NORM_ROPE_STRIDED: Source = source!("qk_norm_rope", "_qk_norm_rope_strided_kernel");

/// `rope_apply`'s programs: the rotation as wide as the head, and a narrower one.
const ROPE_APPLY: Source = source!("rope_apply", "_rope_apply_full_kernel");
const ROPE_APPLY_NARROWED: Source = source!("rope_apply", "_rope_apply_narrowed_kernel");

/// The factors one `rotary_factors` program writes.
const FACTORS_BLOCK: u64 = 256;

/// Head rows one program of the packed `qk_norm_rope` handles: a token holds one per head, so a
/// step of few tokens still spreads over the device.
const QK_NORM_ROWS: u64 = 16;

/// The tokens one program of the strided `qk_norm_rope` normalizes, per head.
const STRIDED_TOKENS: u64 = 8;

/// The tokens one `rope_apply` program rotates.
const APPLY_TOKENS: u64 = 8;

/// The heads one `rope_apply` program loads at a time: at most this many heads per token.
const APPLY_HEADS: u64 = 128;

pub(crate) fn register(registry: &mut Registry) {
    registry.kernel::<RotaryFactors, _>(crate::PACKAGE, "", RotaryFactorsTriton);
    registry.kernel::<QkNormRope, _>(crate::PACKAGE, "", QkNormRopeTriton);
    registry.kernel::<RopeApply, _>(crate::PACKAGE, "", RopeApplyTriton);
}

/// Whether a rotation pairs a head's elements interleaved, as the programs' `INTERLEAVED` reads it.
fn interleaved(rotation: Rotation) -> bool {
    matches!(rotation, Rotation::Interleaved)
}

/// The rotated channels of a head of `head_dim` whose factor tables have `pairs` columns,
/// refused unless they are a whole number of pairs within the head.
fn rotated(operator: &'static str, pairs: u64, head_dim: u64) -> Result<u64> {
    let rotated = 2 * pairs;
    if rotated == 0 || rotated > head_dim {
        return Err(Error::argument(
            operator,
            format!(
                "a rotation of {rotated} channels does not fit a head of {head_dim} with whole \
                 pairs"
            ),
        ));
    }
    Ok(rotated)
}

/// `rotary_factors` on its Triton programs.
struct RotaryFactorsTriton;

impl Kernel<RotaryFactors> for RotaryFactorsTriton {
    fn launch(&self, args: FactorsArgs<'_>) -> Result<()> {
        const NAME: &str = "rotary_factors";

        let columns = args.cosine.last();
        args.frequencies.require_shape(NAME, &[columns])?;
        if args.sections.len() > MAX_AXES {
            return Err(Error::argument(
                NAME,
                format!(
                    "{} sections, at most {MAX_AXES} position axes",
                    args.sections.len()
                ),
            ));
        }
        let axes = args.sections.len().max(1) as u64;
        if !args.positions.numel().is_multiple_of(axes) {
            return Err(Error::argument(
                NAME,
                format!(
                    "{} position coordinates do not divide into {axes} axes",
                    args.positions.numel()
                ),
            ));
        }
        let sectioned = axes > 1;
        if sectioned {
            let covered: u64 = args.sections.iter().map(|width| u64::from(*width)).sum();
            if covered != columns * 2 {
                return Err(Error::argument(
                    NAME,
                    format!(
                        "sections cover {covered} elements of a {} element head",
                        columns * 2
                    ),
                ));
            }
        }
        let tokens = args.positions.numel() / axes;
        let dtype = args.cosine.dtype;
        args.cosine.require_row(NAME, dtype, columns)?;
        args.sine.require_row(NAME, dtype, columns)?;
        if args.cosine.rows() != tokens || args.sine.rows() != tokens {
            return Err(Error::argument(
                NAME,
                format!(
                    "{tokens} positions but {} cosine and {} sine rows",
                    args.cosine.rows(),
                    args.sine.rows()
                ),
            ));
        }
        let narrow = u32::try_from(columns)
            .map_err(|_| Error::argument(NAME, format!("{columns} columns exceed a u32")))?;

        // Axis `a` owns `sections[a] / 2` frequencies, and its threshold of the contiguous cut is
        // the frequencies the axes before it own. One axis owns no section.
        let mut widths = [0_u32; MAX_AXES];
        widths[..args.sections.len()].copy_from_slice(args.sections);
        let halves: Vec<i64> = widths[..axes as usize]
            .iter()
            .map(|width| i64::from(width / 2))
            .collect();
        let mut cuts = vec![0_i64];
        for half in &halves[..halves.len() - 1] {
            cuts.push(cuts[cuts.len() - 1] + half);
        }
        // An interleave of one axis is the cut.
        let interleaved = args.interleaved && sectioned;

        let mut constants: Vec<Constant> = vec![
            ("positions", pointer(args.positions.dtype, false)),
            ("frequencies", pointer(args.frequencies.dtype, false)),
            ("cosine", pointer(dtype, false)),
            ("sine", pointer(dtype, false)),
            ("total", Value::of("u64")),
            ("columns", Value::of("u32")),
            ("scale", Value::of("fp32")),
        ];
        if sectioned {
            constants.extend([
                ("axes", Value::of("u32")),
                ("section_0", Value::of("u32")),
                ("section_1", Value::of("u32")),
                ("section_2", Value::of("u32")),
                ("section_3", Value::of("u32")),
            ]);
        }
        constants.extend([
            ("AXES", axes.into()),
            ("HALVES", Value::List(halves)),
            ("CUTS", Value::List(cuts)),
            ("INTERLEAVED", interleaved.into()),
            ("BLOCK", FACTORS_BLOCK.into()),
            ("PDL", false.into()),
            ("num_warps", 4_i64.into()),
        ]);
        let source = if sectioned {
            &ROTARY_FACTORS_SECTIONED
        } else {
            &ROTARY_FACTORS
        };
        let module = compute::module(source, &constants)?;

        let total = tokens * columns;
        let mut arguments = vec![
            Arg::Read(&args.positions),
            Arg::Read(&args.frequencies),
            Arg::Write(&args.cosine),
            Arg::Write(&args.sine),
            Arg::U64(total),
            Arg::U32(narrow),
            Arg::F32(args.scale),
        ];
        if sectioned {
            arguments.push(Arg::U32(axes as u32));
            arguments.extend(widths.map(Arg::U32));
        }
        compute::launch(
            &module,
            LaunchGrid::covering(total, FACTORS_BLOCK)?,
            &mut arguments,
        )
    }
}

/// `qk_norm_rope` on its Triton programs.
struct QkNormRopeTriton;

impl Kernel<QkNormRope> for QkNormRopeTriton {
    fn launch(&self, args: QkNormRopeArgs) -> Result<()> {
        const NAME: &str = "qk_norm_rope";

        let dtype = args.query.dtype;
        let output = args.q_out.dtype;
        let factors = args.cosine.dtype;
        let head_dim = args.query.last();
        let pairs = args.cosine.last();
        let rotated = rotated(NAME, pairs, head_dim)?;
        let affine = args.q_weight.is_some();
        if args.centred && !affine {
            return Err(Error::argument(
                NAME,
                "a zero-centred scale needs the weighted form",
            ));
        }

        // The token count is the FIRST extent: these views are `[tokens, heads, head_dim]`, and
        // `rows()` would count tokens times heads.
        args.query.require_rank(NAME, 3)?;
        args.key.require_rank(NAME, 3)?;
        let tokens = args.query.dim(0);
        let (q_heads, k_heads) = (args.query.dim(1), args.key.dim(1));
        if args.key.dim(0) != tokens {
            return Err(Error::argument(
                NAME,
                format!("{tokens} query tokens but {} key tokens", args.key.dim(0)),
            ));
        }
        args.key.require_shape(NAME, &[tokens, k_heads, head_dim])?;
        args.q_out
            .require_shape(NAME, &[tokens, q_heads, head_dim])?;
        args.k_out
            .require_shape(NAME, &[tokens, k_heads, head_dim])?;
        if args.key.dtype != dtype || args.k_out.dtype != output {
            return Err(Error::argument(
                NAME,
                format!(
                    "{} queries into {} outputs, but {} keys into {}",
                    dtype.as_str(),
                    output.as_str(),
                    args.key.dtype.as_str(),
                    args.k_out.dtype.as_str()
                ),
            ));
        }
        // The weights exist together: a weighted program reads both, an unweighted one neither.
        match (&args.q_weight, &args.k_weight) {
            (Some(q_weight), Some(k_weight)) => {
                q_weight.require_shape(NAME, &[head_dim])?;
                k_weight.require_shape(NAME, &[head_dim])?;
            }
            (None, None) => {}
            _ => {
                return Err(Error::argument(
                    NAME,
                    "a weighted normalization scales both the queries and the keys",
                ));
            }
        }
        args.cosine.require_row(NAME, factors, pairs)?;
        args.sine.require_row(NAME, factors, pairs)?;

        let narrowed = rotated != head_dim;
        let mut constants: Vec<Constant> = vec![
            ("query_ptr", pointer(dtype, args.strided)),
            ("key_ptr", pointer(dtype, args.strided)),
        ];
        if args.strided {
            return launch_strided(args, tokens, rotated, constants);
        }
        if args.cosine.rows() != tokens || args.sine.rows() != tokens {
            return Err(Error::argument(
                NAME,
                format!(
                    "{tokens} token rows but {} cosine and {} sine rows",
                    args.cosine.rows(),
                    args.sine.rows()
                ),
            ));
        }
        let narrow = u32::try_from(rotated).map_err(|_| {
            Error::argument(NAME, format!("{rotated} rotated channels exceed a u32"))
        })?;

        if let Some((q_weight, k_weight)) = args.q_weight.as_ref().zip(args.k_weight.as_ref()) {
            constants.extend([
                ("q_weight_ptr", pointer(q_weight.dtype, false)),
                ("k_weight_ptr", pointer(k_weight.dtype, false)),
            ]);
        }
        constants.extend([
            ("cosine_ptr", pointer(factors, false)),
            ("sine_ptr", pointer(factors, false)),
            ("q_out_ptr", pointer(output, false)),
            ("k_out_ptr", pointer(output, false)),
            ("tokens", Value::of("i64")),
            ("epsilon", Value::of("fp32")),
        ]);
        if narrowed {
            constants.push(("rotated", Value::of("u32")));
        }
        // The turned pairs are traversed in a power-of-two lane count: 96 turned channels are 48
        // pairs in 64 lanes.
        constants.extend([
            ("Q_HEADS", q_heads.into()),
            ("K_HEADS", k_heads.into()),
            ("DIM", head_dim.into()),
            ("ROTATED", rotated.into()),
            ("PAIRS", (rotated / 2).next_power_of_two().into()),
            ("ROWS", QK_NORM_ROWS.into()),
            ("INTERLEAVED", interleaved(args.rotation).into()),
        ]);
        if affine {
            constants.extend([("AFFINE", true.into()), ("CENTRED", args.centred.into())]);
        }
        constants.extend([("PDL", false.into()), ("num_warps", 4_i64.into())]);
        let source = match (affine, narrowed) {
            (true, false) => &QK_NORM_ROPE,
            (true, true) => &QK_NORM_ROPE_NARROWED,
            (false, false) => &QK_NORM_ROPE_UNWEIGHTED,
            (false, true) => &QK_NORM_ROPE_UNWEIGHTED_NARROWED,
        };
        let module = compute::module(source, &constants)?;

        // The query rows' programs come first, then the key rows': each side rounds up alone.
        let programs =
            (tokens * q_heads).div_ceil(QK_NORM_ROWS) + (tokens * k_heads).div_ceil(QK_NORM_ROWS);
        let mut arguments = vec![Arg::Read(&args.query), Arg::Read(&args.key)];
        if let Some((q_weight, k_weight)) = args.q_weight.as_ref().zip(args.k_weight.as_ref()) {
            arguments.extend([Arg::Read(q_weight), Arg::Read(k_weight)]);
        }
        arguments.extend([
            Arg::Read(&args.cosine),
            Arg::Read(&args.sine),
            Arg::Write(&args.q_out),
            Arg::Write(&args.k_out),
            Arg::U64(tokens),
            Arg::F32(args.epsilon),
        ]);
        if narrowed {
            arguments.push(Arg::U32(narrow));
        }
        compute::launch(&module, LaunchGrid::linear(programs)?, &mut arguments)
    }
}

/// The strided form of `qk_norm_rope`: no learned scale, a factor table the tokens repeat, heads
/// one head apart in two views of one stride, and outputs that are the inputs. One program
/// normalizes a block of tokens of one head. `constants` hold the query's and the key's pointers.
fn launch_strided(
    args: QkNormRopeArgs,
    tokens: u64,
    rotated: u64,
    mut constants: Vec<Constant>,
) -> Result<()> {
    const NAME: &str = "qk_norm_rope";

    let (q_heads, k_heads) = (args.query.dim(1), args.key.dim(1));
    if args.q_weight.is_some() || q_heads != k_heads {
        return Err(Error::argument(
            NAME,
            "the strided form has no learned scale and as many key heads as query heads",
        ));
    }
    let table = args.cosine.rows();
    if table == 0 || args.sine.rows() != table || !tokens.is_multiple_of(table) {
        return Err(Error::argument(
            NAME,
            format!(
                "{tokens} tokens repeat a table of {table} cosine and {} sine rows",
                args.sine.rows()
            ),
        ));
    }
    let head_dim = args.query.last();
    if args.query.stride(1) != head_dim || args.key.strides() != args.query.strides() {
        return Err(Error::argument(
            NAME,
            format!(
                "the query's heads are {} elements apart and its strides {:?} are the key's \
                 {:?}: a head's channels and the two views' rows are what this form reads",
                args.query.stride(1),
                args.query.strides(),
                args.key.strides()
            ),
        ));
    }
    if args.q_out.ptr != args.query.ptr
        || args.k_out.ptr != args.key.ptr
        || args.q_out.dtype != args.query.dtype
    {
        return Err(Error::argument(
            NAME,
            "the strided form turns its heads in place: each output is its input",
        ));
    }

    // The views, the tables and the row stride lie on sixteen-element bounds of the merged
    // projection, which the module may assume.
    let row_stride = args.query.stride(0);
    let factors = args.cosine.dtype;
    constants.extend([
        ("cosine_ptr", pointer(factors, true)),
        ("sine_ptr", pointer(factors, true)),
        ("tokens", Value::of("i64")),
        (
            "row_stride",
            if row_stride.is_multiple_of(16) {
                Value::aligned("i64")
            } else {
                Value::of("i64")
            },
        ),
        ("table_rows", Value::of("i64")),
        ("epsilon", Value::of("fp32")),
        ("HEADS", q_heads.into()),
        ("DIM", head_dim.into()),
        ("ROTATED", rotated.into()),
        ("ROWS", STRIDED_TOKENS.into()),
        ("PDL", false.into()),
        ("num_warps", 4_i64.into()),
    ]);
    let module = compute::module(&QK_NORM_ROPE_STRIDED, &constants)?;

    let blocks = tokens.div_ceil(STRIDED_TOKENS);
    compute::launch(
        &module,
        LaunchGrid::linear(blocks * q_heads)?,
        &mut [
            Arg::Write(&args.q_out),
            Arg::Write(&args.k_out),
            Arg::Read(&args.cosine),
            Arg::Read(&args.sine),
            Arg::U64(tokens),
            Arg::U64(row_stride),
            Arg::U64(table),
            Arg::F32(args.epsilon),
        ],
    )
}

/// `rope_apply` on its Triton programs.
struct RopeApplyTriton;

impl Kernel<RopeApply> for RopeApplyTriton {
    fn launch(&self, args: RopeApplyArgs) -> Result<()> {
        const NAME: &str = "rope_apply";

        args.x.require_rank(NAME, 3)?;
        let (tokens, heads, head_dim) = (args.x.dim(0), args.x.dim(1), args.x.last());
        let pairs = args.cosine.last();
        let rotated = rotated(NAME, pairs, head_dim)?;
        args.out.require_shape(NAME, &[tokens, heads, head_dim])?;
        for (name, table) in [("cosine", &args.cosine), ("sine", &args.sine)] {
            table.require_row(NAME, DType::F32, pairs)?;
            if table.rows() != tokens {
                return Err(Error::argument(
                    NAME,
                    format!("{tokens} token rows but {} {name} rows", table.rows()),
                ));
            }
        }
        if heads > APPLY_HEADS {
            return Err(Error::argument(
                NAME,
                format!("{heads} heads do not fit a {APPLY_HEADS} lane head tile"),
            ));
        }
        let narrow = u32::try_from(rotated).map_err(|_| {
            Error::argument(NAME, format!("{rotated} rotated channels exceed a u32"))
        })?;

        let narrowed = rotated != head_dim;
        let mut constants: Vec<Constant> = vec![
            ("x", pointer(args.x.dtype, false)),
            ("cosine", Value::of("*fp32")),
            ("sine", Value::of("*fp32")),
            ("out", pointer(args.out.dtype, false)),
            ("tokens", Value::of("u64")),
        ];
        if narrowed {
            constants.push(("rotated", Value::of("u32")));
        }
        // The turned pairs are traversed in a power-of-two tile.
        constants.extend([
            ("ROTATED", rotated.into()),
            ("PAIRS", pairs.into()),
            ("PAIRS_TILE", pairs.next_power_of_two().into()),
            ("HEAD_DIM", head_dim.into()),
            ("HEADS", heads.into()),
            ("ROWS", APPLY_TOKENS.into()),
            ("HEADS_TILE", APPLY_HEADS.into()),
            ("INTERLEAVED", interleaved(args.rotation).into()),
            ("PDL", false.into()),
            ("num_warps", 4_i64.into()),
        ]);
        let source = if narrowed {
            &ROPE_APPLY_NARROWED
        } else {
            &ROPE_APPLY
        };
        let module = compute::module(source, &constants)?;

        let mut arguments = vec![
            Arg::Read(&args.x),
            Arg::Read(&args.cosine),
            Arg::Read(&args.sine),
            Arg::Write(&args.out),
            Arg::U64(tokens),
        ];
        if narrowed {
            arguments.push(Arg::U32(narrow));
        }
        compute::launch(
            &module,
            LaunchGrid::linear(tokens.div_ceil(APPLY_TOKENS))?,
            &mut arguments,
        )
    }
}
