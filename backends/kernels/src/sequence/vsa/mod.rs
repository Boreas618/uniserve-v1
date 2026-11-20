//! The video sparse attention's kernels: one Triton program per operator of `ops::vsa`.
//!
//! Every program reads `[tiles · tile_rows, heads, width]` rows with a unit column stride in
//! [`BLOCK_ROWS`]-row blocks, so a tile is a whole number of blocks and a block lies within one
//! tile; a `tl.arange` extent (the width, the lanes of a reduction) is a power of two. The
//! per-tile tables (valid sizes, segments, keep counts, indices) are 32-bit integers the programs
//! read as `i32`.

use ops::compute::{self, Arg, File, Source, Value};
use ops::vsa::{
    AddGatedTilesArgs, BLOCK_ROWS, ComposeGatedRowsArgs, CompressPooledArgs, MAX_MEMBERS,
    PrepareTilesArgs, ScoresArgs, SelectTilesArgs, VsaAddGatedTiles, VsaComposeGatedRows,
    VsaCompressPooled, VsaPrepareTiles, VsaScores, VsaSelectTiles, VsaZeroPadding, ZeroPaddingArgs,
};
use ops::{Error, Kernel, LaunchGrid, Op, Operand, Registry, Result};
use tensor::DType;

use crate::triton::{extent, pointer};

/// `vsa_zero_padding`'s program: one program stores zeros to one row block of one tile past the
/// tile's valid size, for every head.
const ZERO_PADDING: Source = Source::Triton {
    files: &[File {
        path: "vsa_zero_padding.py",
        text: include_str!("vsa_zero_padding.py"),
    }],
    module: "vsa_zero_padding",
    kernel: "_zero_tile_padding_kernel",
};

/// `vsa_add_gated_tiles`' program: one program adds one row block's gated tile compression for
/// one head.
const ADD_GATED_TILES: Source = Source::Triton {
    files: &[File {
        path: "vsa_add_gated_tiles.py",
        text: include_str!("vsa_add_gated_tiles.py"),
    }],
    module: "vsa_add_gated_tiles",
    kernel: "_add_gated_tiles_kernel",
};

/// `vsa_compose_gated_rows`' program: one program composes one row block of one member's
/// interval for one head.
const COMPOSE_GATED_ROWS: Source = Source::Triton {
    files: &[File {
        path: "vsa_compose_gated_rows.py",
        text: include_str!("vsa_compose_gated_rows.py"),
    }],
    module: "vsa_compose_gated_rows",
    kernel: "_compose_gated_rows_kernel",
};

/// `vsa_select_tiles`' program: one program ranks one query tile's key tiles for one head.
const SELECT_TILES: Source = Source::Triton {
    files: &[File {
        path: "vsa_select_tiles.py",
        text: include_str!("vsa_select_tiles.py"),
    }],
    module: "vsa_select_tiles",
    kernel: "_select_tiles_kernel",
};

/// `vsa_prepare_tiles`' program: one program normalizes, rotates, zeroes and pools one tile of
/// one head.
const PREPARE_TILES: Source = Source::Triton {
    files: &[File {
        path: "vsa_prepare_tiles.py",
        text: include_str!("vsa_prepare_tiles.py"),
    }],
    module: "vsa_prepare_tiles",
    kernel: "_prepare_tiles_kernel",
};

/// `vsa_scores`' program: one program writes [`POOLED_QUERIES`] rows of one head's scores.
const SCORES: Source = Source::Triton {
    files: &[File {
        path: "vsa_scores.py",
        text: include_str!("vsa_scores.py"),
    }],
    module: "vsa_scores",
    kernel: "_vsa_scores_kernel",
};

/// `vsa_compress_pooled`' program: one program compresses [`POOLED_QUERIES`] query tiles of one
/// head.
const COMPRESS_POOLED: Source = Source::Triton {
    files: &[File {
        path: "vsa_compress_pooled.py",
        text: include_str!("vsa_compress_pooled.py"),
    }],
    module: "vsa_compress_pooled",
    kernel: "_vsa_compress_pooled_kernel",
};

/// The query tiles one program of `vsa_scores` and `vsa_compress_pooled` holds: both sources'
/// `QUERIES`, which divides the launch's grid.
const POOLED_QUERIES: u64 = 16;

/// The key tiles one step of `vsa_scores` reduces: a register tile, which changes no result.
const SCORE_KEY_TILES: i64 = 32;

/// The key tiles one step of `vsa_compress_pooled`'s running softmax reads.
const COMPRESS_KEY_TILES: i64 = 64;

/// The fewest tiles a selection's program is compiled to rank, however few a layout holds: the
/// program masks the lanes past the layout's own tiles, so one module ranks every layout up to
/// its power of two.
const SELECT_FLOOR: u64 = 256;

pub(crate) fn register(registry: &mut Registry) {
    registry.kernel::<VsaZeroPadding, _>(crate::PACKAGE, "", ZeroPaddingTriton);
    registry.kernel::<VsaAddGatedTiles, _>(crate::PACKAGE, "", AddGatedTilesTriton);
    registry.kernel::<VsaComposeGatedRows, _>(crate::PACKAGE, "", ComposeGatedRowsTriton);
    registry.kernel::<VsaSelectTiles, _>(crate::PACKAGE, "", SelectTilesTriton);
    registry.kernel::<VsaPrepareTiles, _>(crate::PACKAGE, "", PrepareTilesTriton);
    registry.kernel::<VsaScores, _>(crate::PACKAGE, "", ScoresTriton);
    registry.kernel::<VsaCompressPooled, _>(crate::PACKAGE, "", CompressPooledTriton);
}

/// `value`, a launch word the program reads as an `i32`, or the refusal naming `what`.
fn int32(operator: &'static str, what: &str, value: u64) -> Result<i32> {
    i32::try_from(value)
        .map_err(|_| Error::argument(operator, format!("{what} of {value} exceeds an i32")))
}

/// Refuses a row type the programs do not store: 16-bit floats and FP32.
fn row_type(operator: &'static str, dtype: DType) -> Result<()> {
    if matches!(dtype, DType::BF16 | DType::F16 | DType::F32) {
        Ok(())
    } else {
        Err(Error::argument(
            operator,
            format!("{} rows are not bf16, f16 or f32", ops::abi::name(dtype)),
        ))
    }
}

/// Refuses a `tl.arange` extent that is not a power of two.
fn power_of_two(operator: &'static str, what: &str, value: u64) -> Result<()> {
    if value.is_power_of_two() {
        Ok(())
    } else {
        Err(Error::argument(
            operator,
            format!("{what} of {value} is no power of two, which a program's lanes take"),
        ))
    }
}

/// Checks `[rows, heads, width]` rows of `dtype` with a unit column stride.
fn check_rows(
    operator: &'static str,
    dtype: DType,
    heads: u64,
    width: u64,
    view: &Operand,
) -> Result<()> {
    view.require_rank(operator, 3)?;
    if view.dim(1) != heads || view.dim(2) != width {
        return Err(Error::argument(
            operator,
            format!(
                "the rows hold {} heads of {} features, the call {heads} of {width}",
                view.dim(1),
                view.dim(2)
            ),
        ));
    }
    if view.dtype != dtype {
        return Err(Error::argument(
            operator,
            format!(
                "expected {} rows, found {}",
                ops::abi::name(dtype),
                ops::abi::name(view.dtype)
            ),
        ));
    }
    if view.last_stride() != 1 {
        return Err(Error::argument(
            operator,
            format!("the rows' column stride is {}, not one", view.last_stride()),
        ));
    }
    Ok(())
}

/// The tiles of `rows` rows in tiles of `tile_rows`, which are whole [`BLOCK_ROWS`]-row blocks.
fn whole_tiles(operator: &'static str, rows: u64, tile_rows: u32) -> Result<u64> {
    let tile = u64::from(tile_rows);
    if tile == 0 || !tile.is_multiple_of(u64::from(BLOCK_ROWS)) {
        return Err(Error::argument(
            operator,
            format!("a tile of {tile_rows} rows is not whole {BLOCK_ROWS}-row blocks"),
        ));
    }
    if !rows.is_multiple_of(tile) {
        return Err(Error::argument(
            operator,
            format!("{rows} rows are not whole tiles of {tile_rows} rows"),
        ));
    }
    Ok(rows / tile)
}

/// Checks a per-tile table: one 32-bit `dtype` entry for each of `tiles`.
fn tile_table(operator: &'static str, table: &Operand, dtype: DType, tiles: u64) -> Result<()> {
    table.require_shape(operator, &[tiles])?;
    table.require_row(operator, dtype, tiles)
}

/// `vsa_zero_padding` on its Triton program.
struct ZeroPaddingTriton;

impl Kernel<VsaZeroPadding> for ZeroPaddingTriton {
    fn launch(&self, args: ZeroPaddingArgs) -> Result<()> {
        const NAME: &str = VsaZeroPadding::NAME;

        let values = &args.values;
        values.require_rank(NAME, 3)?;
        let (rows, heads, width) = (values.dim(0), values.dim(1), values.dim(2));
        row_type(NAME, values.dtype)?;
        check_rows(NAME, values.dtype, heads, width, values)?;
        power_of_two(NAME, "a head width", width)?;
        let tiles = whole_tiles(NAME, rows, args.tile_rows)?;
        tile_table(NAME, &args.sizes, DType::U32, tiles)?;
        let stride_row = int32(NAME, "a row stride", values.stride(0))?;
        let stride_head = int32(NAME, "a head stride", values.stride(1))?;

        let module = compute::module(
            &ZERO_PADDING,
            &[
                ("values", pointer(values.dtype, false)),
                ("variable_block_sizes", Value::of("*i32")),
                ("stride_row", Value::of("i32")),
                ("stride_head", Value::of("i32")),
                ("heads", heads.into()),
                ("tile_rows", args.tile_rows.into()),
                ("width", width.into()),
                ("block_rows", BLOCK_ROWS.into()),
                ("num_warps", 4_i64.into()),
            ],
        )?;
        compute::launch(
            &module,
            LaunchGrid::new([tiles, u64::from(args.tile_rows / BLOCK_ROWS), 1])?,
            &mut [
                Arg::Write(values),
                Arg::Read(&args.sizes),
                Arg::I32(stride_row),
                Arg::I32(stride_head),
            ],
        )
    }
}

/// `vsa_add_gated_tiles` on its Triton program.
struct AddGatedTilesTriton;

impl Kernel<VsaAddGatedTiles> for AddGatedTilesTriton {
    fn launch(&self, args: AddGatedTilesArgs) -> Result<()> {
        const NAME: &str = VsaAddGatedTiles::NAME;

        let output = &args.output;
        output.require_rank(NAME, 3)?;
        let (rows, heads, width) = (output.dim(0), output.dim(1), output.dim(2));
        let dtype = output.dtype;
        row_type(NAME, dtype)?;
        power_of_two(NAME, "a head width", width)?;
        let tiles = whole_tiles(NAME, rows, args.tile_rows)?;
        for view in [output, &args.gate] {
            check_rows(NAME, dtype, heads, width, view)?;
        }
        if args.gate.dim(0) != rows {
            return Err(Error::argument(
                NAME,
                format!("{} gate rows for {rows} rows", args.gate.dim(0)),
            ));
        }
        check_compressed(NAME, &args.compressed, dtype, heads, tiles, width)?;

        let strides = [
            int32(NAME, "a row stride", output.stride(0))?,
            int32(NAME, "a head stride", output.stride(1))?,
            int32(NAME, "a gate row stride", args.gate.stride(0))?,
            int32(NAME, "a gate head stride", args.gate.stride(1))?,
            int32(NAME, "a compression head stride", args.compressed.stride(0))?,
            int32(NAME, "a compression tile stride", args.compressed.stride(1))?,
        ];

        let module = compute::module(
            &ADD_GATED_TILES,
            &[
                ("output", pointer(dtype, false)),
                ("compressed", pointer(dtype, false)),
                ("gate", pointer(dtype, false)),
                ("output_stride_row", Value::of("i32")),
                ("output_stride_head", Value::of("i32")),
                ("gate_stride_row", Value::of("i32")),
                ("gate_stride_head", Value::of("i32")),
                ("compressed_stride_head", Value::of("i32")),
                ("compressed_stride_tile", Value::of("i32")),
                ("tile_rows", args.tile_rows.into()),
                ("width", width.into()),
                ("block_rows", BLOCK_ROWS.into()),
                ("num_warps", 4_i64.into()),
                // The product and the sum round separately, as two eager operations round them,
                // so the compiler may not contract them into one fused multiply-add.
                ("enable_fp_fusion", false.into()),
            ],
        )?;
        compute::launch(
            &module,
            LaunchGrid::new([rows / u64::from(BLOCK_ROWS), heads, 1])?,
            &mut [
                Arg::Write(output),
                Arg::Read(&args.compressed),
                Arg::Read(&args.gate),
                Arg::I32(strides[0]),
                Arg::I32(strides[1]),
                Arg::I32(strides[2]),
                Arg::I32(strides[3]),
                Arg::I32(strides[4]),
                Arg::I32(strides[5]),
            ],
        )
    }
}

/// Checks a `[heads, tiles, width]` compression of `dtype` with a unit column stride.
fn check_compressed(
    operator: &'static str,
    compressed: &Operand,
    dtype: DType,
    heads: u64,
    tiles: u64,
    width: u64,
) -> Result<()> {
    compressed.require_shape(operator, &[heads, tiles, width])?;
    if compressed.dtype != dtype || compressed.last_stride() != 1 {
        return Err(Error::argument(
            operator,
            format!(
                "the compression is {} with column stride {}, not {} with a unit one",
                ops::abi::name(compressed.dtype),
                compressed.last_stride(),
                ops::abi::name(dtype)
            ),
        ));
    }
    Ok(())
}

/// `vsa_compose_gated_rows` on its Triton program.
struct ComposeGatedRowsTriton;

/// What a composition's arguments fix: the members, heads, width and the row type.
struct Composition {
    members: u64,
    heads: u64,
    width: u64,
    dtype: DType,
}

/// Checks a composition's arguments.
fn check_composition(args: &ComposeGatedRowsArgs) -> Result<Composition> {
    const NAME: &str = VsaComposeGatedRows::NAME;

    let members = args.slots.len() as u64;
    if members == 0 || members > MAX_MEMBERS as u64 {
        return Err(Error::argument(
            NAME,
            format!("a composition covers 1..={MAX_MEMBERS} members, not {members}"),
        ));
    }
    let mut slots = args.slots.clone();
    slots.sort_unstable();
    if !slots.iter().copied().eq(0..members as u32) {
        return Err(Error::argument(
            NAME,
            format!(
                "the payload slots {:?} are not one per member of {members}",
                args.slots
            ),
        ));
    }

    args.output.require_rank(NAME, 4)?;
    let (heads, width, dtype) = (args.output.dim(2), args.output.dim(3), args.output.dtype);
    row_type(NAME, dtype)?;
    power_of_two(NAME, "a head width", width)?;
    if args.output.dim(0) != members || args.output.dim(1) != args.count {
        return Err(Error::argument(
            NAME,
            format!(
                "the payload is {:?}, and {members} members of {} rows take [{members}, {}, ..]",
                args.output.dims(),
                args.count,
                args.count
            ),
        ));
    }
    if !args.output.is_row_major() {
        return Err(Error::argument(
            NAME,
            "the payload is not contiguous".to_owned(),
        ));
    }

    let rows = members * args.owner_rows;
    for view in [&args.fine, &args.gate] {
        check_rows(NAME, dtype, heads, width, view)?;
        if view.dim(0) != rows {
            return Err(Error::argument(
                NAME,
                format!(
                    "{} rows of {members} members of {} rows",
                    view.dim(0),
                    args.owner_rows
                ),
            ));
        }
    }
    let tiles = whole_tiles(NAME, rows, args.tile_rows)?;
    check_compressed(NAME, &args.compressed, dtype, heads, tiles, width)?;

    if args.count == 0 {
        return Err(Error::argument(
            NAME,
            "an empty row interval composes nothing".to_owned(),
        ));
    }
    // A program reads the compression of the tile its block starts in, so a block lies within
    // one tile only when member `m`'s rows `m · owner_rows + start ..` start on a block boundary:
    // whole-block owner rows, starts and counts.
    let block = u64::from(BLOCK_ROWS);
    if [args.owner_rows, args.start, args.count]
        .iter()
        .any(|rows| !rows.is_multiple_of(block))
        || args.start + args.count > args.owner_rows
    {
        return Err(Error::argument(
            NAME,
            format!(
                "the interval {}..{} of {} owned rows is not whole {block}-row blocks within them",
                args.start,
                args.start + args.count,
                args.owner_rows
            ),
        ));
    }
    Ok(Composition {
        members,
        heads,
        width,
        dtype,
    })
}

impl Kernel<VsaComposeGatedRows> for ComposeGatedRowsTriton {
    fn launch(&self, args: ComposeGatedRowsArgs) -> Result<()> {
        const NAME: &str = VsaComposeGatedRows::NAME;

        let Composition {
            members,
            heads,
            width,
            dtype,
        } = check_composition(&args)?;
        let strides = [
            args.fine.stride(0),
            args.fine.stride(1),
            args.gate.stride(0),
            args.gate.stride(1),
            args.compressed.stride(0),
            args.compressed.stride(1),
        ];
        let words = strides
            .iter()
            .map(|stride| int32(NAME, "a stride", *stride))
            .collect::<Result<Vec<i32>>>()?;
        let slots: Vec<i64> = args.slots.iter().map(|slot| i64::from(*slot)).collect();

        // Every operand is a region's tensor or a weight, whose rows start on sixteen-byte
        // bounds; the owner rows, the start and the count are whole blocks, and a stride is
        // aligned where it is a multiple of sixteen.
        let module = compute::module(
            &COMPOSE_GATED_ROWS,
            &[
                ("output", pointer(dtype, true)),
                ("fine", pointer(dtype, true)),
                ("compressed", pointer(dtype, true)),
                ("gate", pointer(dtype, true)),
                ("fine_stride_row", extent(strides[0])),
                ("fine_stride_head", extent(strides[1])),
                ("gate_stride_row", extent(strides[2])),
                ("gate_stride_head", extent(strides[3])),
                ("compressed_stride_head", extent(strides[4])),
                ("compressed_stride_tile", extent(strides[5])),
                ("owner_rows", Value::aligned("i64")),
                ("start", Value::aligned("i64")),
                ("count", Value::aligned("i64")),
                ("heads", heads.into()),
                ("tile_rows", args.tile_rows.into()),
                ("width", width.into()),
                ("block_rows", BLOCK_ROWS.into()),
                ("slots", Value::List(slots)),
                ("num_warps", 4_i64.into()),
                // The product and the sum round separately, as two eager operations round them,
                // so the compiler may not contract them into one fused multiply-add.
                ("enable_fp_fusion", false.into()),
            ],
        )?;
        let wide = |value: u64| {
            i64::try_from(value).map_err(|_| Error::argument(NAME, format!("{value} rows")))
        };
        compute::launch(
            &module,
            LaunchGrid::new([args.count / u64::from(BLOCK_ROWS), heads, members])?,
            &mut [
                Arg::Write(&args.output),
                Arg::Read(&args.fine),
                Arg::Read(&args.compressed),
                Arg::Read(&args.gate),
                Arg::I32(words[0]),
                Arg::I32(words[1]),
                Arg::I32(words[2]),
                Arg::I32(words[3]),
                Arg::I32(words[4]),
                Arg::I32(words[5]),
                Arg::I64(wide(args.owner_rows)?),
                Arg::I64(wide(args.start)?),
                Arg::I64(wide(args.count)?),
            ],
        )
    }
}

/// `vsa_select_tiles` on its Triton program.
struct SelectTilesTriton;

impl Kernel<VsaSelectTiles> for SelectTilesTriton {
    fn launch(&self, args: SelectTilesArgs) -> Result<()> {
        const NAME: &str = VsaSelectTiles::NAME;

        args.scores.require_rank(NAME, 3)?;
        if args.scores.dtype != DType::F32 || !args.scores.is_row_major() {
            return Err(Error::argument(
                NAME,
                "the pooled scores are a contiguous FP32 matrix".to_owned(),
            ));
        }
        let (heads, query_tiles, tiles) =
            (args.scores.dim(0), args.scores.dim(1), args.scores.dim(2));
        // A tile's segment is signed, because a negative entry marks a tile outside every
        // segment; its size, like every count and index here, is unsigned.
        tile_table(NAME, &args.segments, DType::I32, tiles)?;
        tile_table(NAME, &args.sizes, DType::U32, tiles)?;
        let segments = args.segments.dim(0);
        if args.keep.dims() != [segments as usize] || args.keep.dtype != DType::U32 {
            return Err(Error::argument(
                NAME,
                "the keep table does not hold one u32 entry per segment".to_owned(),
            ));
        }
        args.indices.require_dims(NAME, args.scores.dims())?;
        args.indices.require_row(NAME, DType::U32, tiles)?;
        if !args.indices.is_row_major() {
            return Err(Error::argument(
                NAME,
                "the index matrix is not contiguous".to_owned(),
            ));
        }
        args.counts.require_shape(NAME, &[heads, query_tiles])?;
        args.counts.require_row(NAME, DType::U32, query_tiles)?;
        if query_tiles > tiles || args.query_offset > tiles - query_tiles {
            return Err(Error::argument(
                NAME,
                format!(
                    "query tiles {query_tiles} at offset {} leave the {tiles} tiles",
                    args.query_offset
                ),
            ));
        }

        // One lane per key tile: the tile count rounded up to a power of two, at least the floor.
        let block = tiles.max(SELECT_FLOOR).next_power_of_two();
        let module = compute::module(
            &SELECT_TILES,
            &[
                ("scores", Value::of("*fp32")),
                ("tile_segments", Value::of("*i32")),
                ("variable_block_sizes", Value::of("*i32")),
                ("segment_keep", Value::of("*i32")),
                ("indices", Value::of("*i32")),
                ("counts", Value::of("*i32")),
                ("query_tiles", Value::of("i32")),
                ("tiles", Value::of("i32")),
                ("query_offset", Value::of("i32")),
                ("block", block.into()),
                ("num_warps", 4_i64.into()),
            ],
        )?;
        compute::launch(
            &module,
            LaunchGrid::new([query_tiles, heads, 1])?,
            &mut [
                Arg::Read(&args.scores),
                Arg::Read(&args.segments),
                Arg::Read(&args.sizes),
                Arg::Read(&args.keep),
                Arg::Write(&args.indices),
                Arg::Write(&args.counts),
                Arg::I32(int32(NAME, "a query tile count", query_tiles)?),
                Arg::I32(int32(NAME, "a tile count", tiles)?),
                Arg::I32(int32(NAME, "a query offset", args.query_offset)?),
            ],
        )
    }
}

/// `vsa_prepare_tiles` on its Triton program.
struct PrepareTilesTriton;

/// What a preparation's arguments fix: the row type, heads, width and tiles, and whether Q and K
/// are normalized.
struct Preparation {
    dtype: DType,
    heads: u64,
    width: u64,
    tiles: u64,
    norm: bool,
}

/// Checks a preparation's arguments.
fn check_preparation(args: &PrepareTilesArgs) -> Result<Preparation> {
    const NAME: &str = VsaPrepareTiles::NAME;

    args.query.require_rank(NAME, 3)?;
    let (rows, heads, width) = (args.query.dim(0), args.query.dim(1), args.query.dim(2));
    let dtype = args.query.dtype;
    row_type(NAME, dtype)?;
    let norm = args.query_weight.is_some();

    // The stepwise normalize-and-rotate routine addresses Q and K as words of two 16-bit
    // features (halved strides, packed conversions); rows of another width would be read and
    // written at the wrong offsets, across other programs' heads. Without normalization the
    // kernel only zeroes and pools, which any of its element types allows.
    if norm && !matches!(dtype, DType::BF16 | DType::F16) {
        return Err(Error::argument(
            NAME,
            format!("normalized rows are 16-bit, not {}", ops::abi::name(dtype)),
        ));
    }
    // The width is a `tl.arange` extent the rotation traverses in eight-feature word groups.
    if width < 8 || !width.is_power_of_two() {
        return Err(Error::argument(
            NAME,
            format!("a head of {width} features is not a power of two of at least eight"),
        ));
    }
    // The rotation reads rows as 16-byte vectors and pairs of 16-bit features, so every row and
    // head stride is a whole 16-byte step of 16-bit features.
    for (name, view) in [
        ("query", &args.query),
        ("key", &args.key),
        ("value", &args.value),
    ] {
        check_rows(NAME, dtype, heads, width, view)?;
        if view.dims() != args.query.dims() {
            return Err(Error::argument(
                NAME,
                format!("the {name} rows do not have the query's shape"),
            ));
        }
        for axis in [0, 1] {
            let stride = view.stride(axis);
            int32(NAME, "a stride", stride)?;
            if !stride.is_multiple_of(8) {
                return Err(Error::argument(
                    NAME,
                    format!("the {name} rows' stride {stride} is not a multiple of eight"),
                ));
            }
        }
    }

    let tiles = whole_tiles(NAME, rows, args.tile_rows)?;
    tile_table(NAME, &args.sizes, DType::U32, tiles)?;
    for (name, view) in [
        ("query", &args.pooled_query),
        ("key", &args.pooled_key),
        ("value", &args.pooled_value),
    ] {
        view.require_shape(NAME, &[tiles, heads, width])?;
        view.require_row(NAME, DType::F32, width)?;
        if view.dtype != DType::F32 || !view.is_row_major() {
            return Err(Error::argument(
                NAME,
                format!("the pooled {name} rows are not contiguous FP32"),
            ));
        }
    }

    let rotated = u64::from(args.rotated);
    if rotated > width || !rotated.is_multiple_of(4) {
        return Err(Error::argument(
            NAME,
            format!("a rotation of {rotated} features of {width} is not whole four-feature groups"),
        ));
    }
    match (
        &args.query_weight,
        &args.key_weight,
        &args.cosine,
        &args.sine,
    ) {
        (Some(query_weight), Some(key_weight), Some(cosine), Some(sine)) => {
            for view in [query_weight, key_weight] {
                view.require_shape(NAME, &[width])?;
                view.require_row(NAME, dtype, width)?;
            }
            for (name, view) in [("cosine", cosine), ("sine", sine)] {
                view.require_shape(NAME, &[rows, rotated / 2])?;
                // The factors are the rotary operator's output, FP32 whatever the rows' type:
                // the kernel rounds each product to the rows' type as two eager operations do.
                if view.dtype != DType::F32 || view.last_stride() != 1 {
                    return Err(Error::argument(
                        NAME,
                        format!("the {name} table is not FP32 with a unit column stride"),
                    ));
                }
            }
            if cosine.stride(0) != sine.stride(0) || !cosine.stride(0).is_multiple_of(2) {
                return Err(Error::argument(
                    NAME,
                    format!(
                        "the factor tables' rows are {} and {} elements apart, not one even \
                         stride",
                        cosine.stride(0),
                        sine.stride(0)
                    ),
                ));
            }
            int32(NAME, "a factor stride", cosine.stride(0))?;
        }
        (None, None, None, None) if rotated == 0 => {}
        _ => {
            return Err(Error::argument(
                NAME,
                "the normalization operands are all present or all absent, and a rotation reads \
                 them"
                    .to_owned(),
            ));
        }
    }
    Ok(Preparation {
        dtype,
        heads,
        width,
        tiles,
        norm,
    })
}

impl Kernel<VsaPrepareTiles> for PrepareTilesTriton {
    fn launch(&self, args: PrepareTilesArgs) -> Result<()> {
        let Preparation {
            dtype,
            heads,
            width,
            tiles,
            norm,
        } = check_preparation(&args)?;

        // The strides are the caller's layout, compiled in: the kernel forms every address from
        // them. The stepwise routine reads a block's rows as one head's consecutive tokens, so it
        // takes the row stride alone as a (token, head) pair whose head stride is zero.
        let pair = |view: &Operand| Value::List(vec![view.stride(0) as i64, view.stride(1) as i64]);
        let rows = |view: &Operand| Value::List(vec![view.stride(0) as i64, 0]);
        let factor_stride = args.cosine.as_ref().map_or(0, |table| table.stride(0));

        // Every operand is a region's tensor or a weight, whose rows start on sixteen-byte
        // bounds. The stepwise routine's bits are fixed by its two warps and by unfused
        // arithmetic.
        let module = compute::module(
            &PREPARE_TILES,
            &[
                ("query", pointer(dtype, true)),
                ("key", pointer(dtype, true)),
                ("value", pointer(dtype, true)),
                ("query_weight", pointer(dtype, true)),
                ("key_weight", pointer(dtype, true)),
                ("cosine", Value::aligned("*fp32")),
                ("sine", Value::aligned("*fp32")),
                ("variable_block_sizes", Value::aligned("*i32")),
                ("pooled_query", Value::aligned("*fp32")),
                ("pooled_key", Value::aligned("*fp32")),
                ("pooled_value", Value::aligned("*fp32")),
                ("QUERY_STRIDES", pair(&args.query)),
                ("KEY_STRIDES", pair(&args.key)),
                ("VALUE_STRIDES", pair(&args.value)),
                ("QUERY_ROWS", rows(&args.query)),
                ("KEY_ROWS", rows(&args.key)),
                ("FACTOR_STRIDE", factor_stride.into()),
                ("HEADS", heads.into()),
                ("DIM", width.into()),
                ("ROTATED", args.rotated.into()),
                ("EPS", args.eps.into()),
                ("TILE", args.tile_rows.into()),
                ("BLOCK", BLOCK_ROWS.into()),
                ("NORM", norm.into()),
                ("num_warps", 2_i64.into()),
                ("enable_fp_fusion", false.into()),
            ],
        )?;

        // Without normalization the rows stand in for the operands the module then does not
        // read.
        let query_weight = args.query_weight.as_ref().unwrap_or(&args.query);
        let key_weight = args.key_weight.as_ref().unwrap_or(&args.key);
        let cosine = args.cosine.as_ref().unwrap_or(&args.query);
        let sine = args.sine.as_ref().unwrap_or(&args.query);
        compute::launch(
            &module,
            LaunchGrid::new([tiles, heads, 1])?,
            &mut [
                Arg::Write(&args.query),
                Arg::Write(&args.key),
                Arg::Write(&args.value),
                Arg::Read(query_weight),
                Arg::Read(key_weight),
                Arg::Read(cosine),
                Arg::Read(sine),
                Arg::Read(&args.sizes),
                Arg::Write(&args.pooled_query),
                Arg::Write(&args.pooled_key),
                Arg::Write(&args.pooled_value),
            ],
        )
    }
}

/// Checks pooled `[tiles, heads, width]` FP32 rows.
fn check_pooled(operator: &'static str, name: &str, view: &Operand) -> Result<()> {
    view.require_rank(operator, 3)?;
    if view.dtype != DType::F32 || !view.is_row_major() {
        return Err(Error::argument(
            operator,
            format!(
                "the pooled {name} rows are contiguous FP32, the view {} with strides {:?}",
                ops::abi::name(view.dtype),
                view.strides()
            ),
        ));
    }
    Ok(())
}

/// `vsa_scores` on its Triton program.
struct ScoresTriton;

impl Kernel<VsaScores> for ScoresTriton {
    fn launch(&self, args: ScoresArgs) -> Result<()> {
        const NAME: &str = VsaScores::NAME;

        check_pooled(NAME, "query", &args.pooled_query)?;
        check_pooled(NAME, "key", &args.pooled_key)?;
        let (query_tiles, heads, width) = (
            args.pooled_query.dim(0),
            args.pooled_query.dim(1),
            args.pooled_query.dim(2),
        );
        if heads == 0 || width == 0 {
            return Err(Error::argument(
                NAME,
                "a score product needs at least one head of at least one feature".to_owned(),
            ));
        }
        // Both operands carry the same two inner extents; a key view of another head count or
        // width would be reduced against the wrong operands and produce plausible scores.
        if args.pooled_key.dim(1) != heads || args.pooled_key.dim(2) != width {
            return Err(Error::argument(
                NAME,
                format!(
                    "the pooled key tiles are [_, {}, {}], the query's [_, {heads}, {width}]",
                    args.pooled_key.dim(1),
                    args.pooled_key.dim(2)
                ),
            ));
        }
        let key_tiles = args.pooled_key.dim(0);
        // The selection reads the scores as a contiguous `[heads, query tiles, tiles]` matrix,
        // so this operator writes exactly that layout and no other.
        args.out
            .require_shape(NAME, &[heads, query_tiles, key_tiles])?;
        if args.out.dtype != DType::F32 || !args.out.is_row_major() {
            return Err(Error::argument(
                NAME,
                "the scores are a contiguous FP32 matrix: the selection compares them".to_owned(),
            ));
        }

        // One program loads a whole head row in one tile.
        let block = width.next_power_of_two();
        let warps: i64 = if block >= 1024 { 8 } else { 4 };
        let module = compute::module(
            &SCORES,
            &[
                ("query_ptr", Value::of("*fp32")),
                ("key_ptr", Value::of("*fp32")),
                ("out_ptr", Value::of("*fp32")),
                ("query_tiles", Value::of("i32")),
                ("key_tiles", Value::of("i32")),
                ("WIDTH", width.into()),
                ("BLOCK", block.into()),
                ("KEY_TILES", SCORE_KEY_TILES.into()),
                ("QUERIES", POOLED_QUERIES.into()),
                ("PDL", false.into()),
                ("num_warps", warps.into()),
            ],
        )?;
        // One program per block of query tiles of one head: it traverses the key tiles and writes
        // their rows of scores.
        compute::launch(
            &module,
            LaunchGrid::new([query_tiles.div_ceil(POOLED_QUERIES), heads, 1])?,
            &mut [
                Arg::Read(&args.pooled_query),
                Arg::Read(&args.pooled_key),
                Arg::Write(&args.out),
                Arg::I32(int32(NAME, "a query tile count", query_tiles)?),
                Arg::I32(int32(NAME, "a key tile count", key_tiles)?),
            ],
        )
    }
}

/// `vsa_compress_pooled` on its Triton program.
struct CompressPooledTriton;

impl Kernel<VsaCompressPooled> for CompressPooledTriton {
    fn launch(&self, args: CompressPooledArgs) -> Result<()> {
        const NAME: &str = VsaCompressPooled::NAME;

        let dtype = args.out.dtype;
        row_type(NAME, dtype)?;
        args.scores.require_rank(NAME, 3)?;
        check_pooled(NAME, "value", &args.values)?;
        if args.scores.dtype != DType::F32 || !args.scores.is_row_major() {
            return Err(Error::argument(
                NAME,
                "the pooled scores are a contiguous FP32 matrix".to_owned(),
            ));
        }
        let (heads, query_tiles, tiles) =
            (args.scores.dim(0), args.scores.dim(1), args.scores.dim(2));
        let width = args.values.dim(2);
        if heads == 0 || width == 0 {
            return Err(Error::argument(
                NAME,
                "a compression needs at least one head of at least one feature".to_owned(),
            ));
        }
        if args.values.dim(0) != tiles || args.values.dim(1) != heads {
            return Err(Error::argument(
                NAME,
                format!(
                    "pooled values of {:?} for scores of {:?}",
                    args.values.dims(),
                    args.scores.dims()
                ),
            ));
        }
        if tiles > u64::from(args.max_tiles) {
            return Err(Error::argument(
                NAME,
                format!("{tiles} key tiles beyond the bound of {}", args.max_tiles),
            ));
        }
        tile_table(NAME, &args.sizes, DType::U32, tiles)?;
        // The gate step reads one contiguous `[heads, query tiles, width]` matrix, so this
        // operator writes exactly that layout and no other.
        args.out.require_shape(NAME, &[heads, query_tiles, width])?;
        if !args.out.is_row_major() {
            return Err(Error::argument(
                NAME,
                "the compression is written row-major".to_owned(),
            ));
        }

        // One program loads a whole head row in one tile.
        let block = width.next_power_of_two();
        let module = compute::module(
            &COMPRESS_POOLED,
            &[
                ("scores_ptr", Value::of("*fp32")),
                ("values_ptr", Value::of("*fp32")),
                ("sizes_ptr", Value::of("*i32")),
                ("out_ptr", pointer(dtype, false)),
                ("query_tiles", Value::of("i32")),
                ("tiles", Value::of("i32")),
                ("HEADS", heads.into()),
                ("WIDTH", width.into()),
                ("BLOCK", block.into()),
                ("QUERIES", POOLED_QUERIES.into()),
                ("KEYS", COMPRESS_KEY_TILES.into()),
                ("PDL", false.into()),
                ("num_warps", 4_i64.into()),
            ],
        )?;
        // One program per block of query tiles of one head: it reduces the key tiles and writes
        // their rows.
        compute::launch(
            &module,
            LaunchGrid::new([query_tiles.div_ceil(POOLED_QUERIES), heads, 1])?,
            &mut [
                Arg::Read(&args.scores),
                Arg::Read(&args.values),
                Arg::Read(&args.sizes),
                Arg::Write(&args.out),
                Arg::I32(int32(NAME, "a query tile count", query_tiles)?),
                Arg::I32(int32(NAME, "a tile count", tiles)?),
            ],
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use platform::DevicePtr;

    fn operand(address: u64, dtype: DType, dims: &[u64]) -> Operand {
        Operand::new(DevicePtr::from_address(address), dtype, dims)
    }

    /// The interval `start..start + count` of each of eight members' `owner_rows` rows, seven
    /// 128-feature heads over 64-row tiles.
    fn interval(owner_rows: u64, start: u64, count: u64) -> ComposeGatedRowsArgs {
        let rows = 8 * owner_rows;
        ComposeGatedRowsArgs {
            output: operand(0x10_0000, DType::BF16, &[8, count, 7, 128]),
            fine: operand(0x20_0000, DType::BF16, &[rows, 7, 128]),
            compressed: operand(0x30_0000, DType::BF16, &[7, rows / 64, 128]),
            gate: operand(0x40_0000, DType::BF16, &[rows, 7, 128]),
            tile_rows: 64,
            slots: (0..8).collect(),
            owner_rows,
            start,
            count,
        }
    }

    #[test]
    fn every_member_s_interval_starts_on_a_block() {
        let check = |owner_rows, start, count| {
            check_composition(&interval(owner_rows, start, count)).map(|_| ())
        };

        // 2090 tiles: each member's 16720 rows and the interval are whole blocks.
        check(16_720, 2_784, 5_584).unwrap();

        // 2089 tiles: each member's 16712 rows are not, so member 1's interval would start
        // half a block into one and its last block of a tile would read into the next tile,
        // however whole the interval is.
        assert!(check(16_712, 2_784, 5_584).is_err());
        assert!(check(16_720, 2_792, 5_584).is_err());
        assert!(
            check(16_720, 2_784, 13_952).is_err(),
            "past a member's rows"
        );
    }

    /// One tile of 64 contiguous rows of two 128-feature heads, 96 of which rotate when the
    /// rows are normalized.
    fn tile(dtype: DType, norm: bool) -> PrepareTilesArgs {
        let rows = |address| operand(address, dtype, &[64, 2, 128]);
        let normalization =
            |address, dtype, dims: &[u64]| norm.then(|| operand(address, dtype, dims));
        PrepareTilesArgs {
            query: rows(0x10000),
            key: rows(0x20000),
            value: rows(0x30000),
            query_weight: normalization(0x40000, dtype, &[128]),
            key_weight: normalization(0x41000, dtype, &[128]),
            cosine: normalization(0x50000, DType::F32, &[64, 48]),
            sine: normalization(0x60000, DType::F32, &[64, 48]),
            sizes: operand(0x70000, DType::U32, &[1]),
            pooled_query: operand(0x80000, DType::F32, &[1, 2, 128]),
            pooled_key: operand(0x81000, DType::F32, &[1, 2, 128]),
            pooled_value: operand(0x82000, DType::F32, &[1, 2, 128]),
            tile_rows: 64,
            rotated: if norm { 96 } else { 0 },
            eps: 1e-5,
        }
    }

    #[test]
    fn normalized_rows_are_16_bit_and_plain_rows_may_be_any_row_type() {
        for dtype in [DType::BF16, DType::F16] {
            check_preparation(&tile(dtype, true)).unwrap();
        }
        assert!(check_preparation(&tile(DType::F32, true)).is_err());
        for dtype in [DType::BF16, DType::F16, DType::F32] {
            check_preparation(&tile(dtype, false)).unwrap();
        }
    }
}
