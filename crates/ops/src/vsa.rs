//! Selecting the key tiles a video sparse attention reads: the segment tables' operators.
//!
//! Video sparse attention (VSA) splits the sequence into `tile`-row tiles and attends a query tile
//! only to the key tiles it selects. These operators prepare and choose those tiles, and none of
//! them allocates: the caller owns every buffer, and the indices stay on the device so a captured
//! graph replays them.
//!
//! ```text
//! vsa_prepare_tiles       normalize and rotate Q and K in place, zero the rows past each tile's
//!                         valid size, and pool each tile's per-head means into FP32
//! vsa_scores              the pooled (query tile, key tile) similarities, per head
//! vsa_select_tiles        choose each query tile's key tiles from its pooled scores
//! vsa_compress_pooled     each query tile's softmax over the live key tiles, weighting their
//!                         pooled values
//! vsa_zero_padding        zero the rows past each tile's valid size, in place
//! vsa_add_gated_tiles     out += compressed[:, tile] · gate, in place, rounded per operation
//! vsa_compose_gated_rows  write one row interval of every member's gated rows, member-major
//! ```
//!
//! Rows are `[tiles · tile, heads, width]` with a unit column stride; rows are processed in
//! [`BLOCK_ROWS`]-row blocks, and every tile is a whole number of them. The selection is by
//! descending pooled score with ties in ascending tile order, and each query tile's kept tiles
//! come first in ascending order, followed by the tiles it did not keep.

use crate::Operator;
use crate::operand::Operand;

/// The rows one program handles at a time: a tile, and on the device each member's rows and
/// each composed interval, are whole blocks of them.
pub const BLOCK_ROWS: u32 = 16;

/// The members one composition covers, which is the widest tensor-parallel group the design
/// allows.
pub const MAX_MEMBERS: usize = 8;

/// The arguments of `vsa_zero_padding`.
#[derive(Clone, crate::Args)]
pub struct ZeroPaddingArgs {
    /// `[tiles · tile_rows, heads, width]`, unit column stride; rows past a tile's valid size
    /// become zeros.
    #[written]
    pub values: Operand,
    /// `[tiles]` u32: the valid rows of each tile.
    pub sizes: Operand,
    /// Rows of one tile, a whole number of [`BLOCK_ROWS`].
    pub tile_rows: u32,
}

/// Zero the rows of every tile past its valid size.
pub struct VsaZeroPadding;

impl Operator for VsaZeroPadding {
    const NAME: &'static str = proto::module::operator::VSA_ZERO_PADDING;

    type Args<'a> = ZeroPaddingArgs;
}

/// The arguments of `vsa_add_gated_tiles`.
#[derive(Clone, crate::Args)]
pub struct AddGatedTilesArgs {
    /// `[tiles · tile_rows, heads, width]`, unit column stride; receives the gated compression.
    #[written]
    pub output: Operand,
    /// `[heads, tiles, width]`, unit column stride: each tile's compression.
    pub compressed: Operand,
    /// `[tiles · tile_rows, heads, width]`, unit column stride: the per-row gate.
    pub gate: Operand,
    /// Rows of one tile, a whole number of [`BLOCK_ROWS`].
    pub tile_rows: u32,
}

/// Add each tile's gated compression to its rows, in place: the product rounds into the rows'
/// type, then the sum does, as two eager operations round them.
pub struct VsaAddGatedTiles;

impl Operator for VsaAddGatedTiles {
    const NAME: &'static str = proto::module::operator::VSA_ADD_GATED_TILES;

    type Args<'a> = AddGatedTilesArgs;
}

/// The arguments of `vsa_compose_gated_rows`.
#[derive(Clone, crate::Args)]
pub struct ComposeGatedRowsArgs {
    /// `[members, count, heads, width]`, contiguous: receives the members' gated rows.
    #[written]
    pub output: Operand,
    /// `[members · owner_rows, heads, width]`, unit column stride: the fine rows of every member.
    pub fine: Operand,
    /// `[heads, tiles, width]`, unit column stride: each tile's compression.
    pub compressed: Operand,
    /// `[members · owner_rows, heads, width]`, unit column stride: the per-row gate.
    pub gate: Operand,
    /// Rows of one tile, a whole number of [`BLOCK_ROWS`].
    pub tile_rows: u32,
    /// The payload block of each member, in member order: one per member, at most
    /// [`MAX_MEMBERS`].
    pub slots: Vec<u32>,
    /// Rows one member owns in `fine` and `gate`.
    pub owner_rows: u64,
    /// First row of the interval within each member's rows.
    pub start: u64,
    /// Rows of the interval.
    pub count: u64,
}

/// Write one row interval of every member's gated rows, member-major, with the arithmetic of
/// `vsa_add_gated_tiles`.
pub struct VsaComposeGatedRows;

impl Operator for VsaComposeGatedRows {
    const NAME: &'static str = proto::module::operator::VSA_COMPOSE_GATED_ROWS;

    type Args<'a> = ComposeGatedRowsArgs;
}

/// The arguments of `vsa_select_tiles`.
#[derive(Clone, crate::Args)]
pub struct SelectTilesArgs {
    /// `[heads, query tiles, tiles]` FP32, contiguous: the pooled (query tile, key tile) scores.
    pub scores: Operand,
    /// `[tiles]` i32: the segment of each key tile, negative for a tile outside every segment.
    pub segments: Operand,
    /// `[tiles]` u32: the valid rows of each key tile.
    pub sizes: Operand,
    /// `[segments]` u32: how many tiles of each segment to keep.
    pub keep: Operand,
    /// `[heads, query tiles, tiles]` u32: receives each query tile's key tiles, kept first.
    #[written]
    pub indices: Operand,
    /// `[heads, query tiles]` u32: receives each query tile's kept-tile count.
    #[written]
    pub counts: Operand,
    /// The sequence tile of the scores' first query tile.
    pub query_offset: u64,
}

/// Choose each query tile's key tiles from its pooled scores.
pub struct VsaSelectTiles;

impl Operator for VsaSelectTiles {
    const NAME: &'static str = proto::module::operator::VSA_SELECT_TILES;

    type Args<'a> = SelectTilesArgs;
}

/// The arguments of `vsa_prepare_tiles`.
#[derive(Clone, crate::Args)]
pub struct PrepareTilesArgs {
    /// `[tiles · tile_rows, heads, width]`, unit column stride: the query rows, normalized and
    /// rotated in place.
    #[written]
    pub query: Operand,
    /// The key rows, of the query's shape.
    #[written]
    pub key: Operand,
    /// The value rows, of the query's shape.
    #[written]
    pub value: Operand,
    /// `[width]`: the Q normalization weight. The four normalization operands are all present,
    /// and Q and K are normalized and rotated before the tiles are pooled, or all absent.
    pub query_weight: Option<Operand>,
    /// `[width]`: the K normalization weight.
    pub key_weight: Option<Operand>,
    /// `[rows, rotated / 2]` FP32: the cosine factor table.
    pub cosine: Option<Operand>,
    /// `[rows, rotated / 2]` FP32: the sine factor table.
    pub sine: Option<Operand>,
    /// `[tiles]` u32: the valid rows of each tile.
    pub sizes: Operand,
    /// `[tiles, heads, width]` FP32, contiguous: receives the query tiles' means.
    #[written]
    pub pooled_query: Operand,
    /// Receives the key tiles' means.
    #[written]
    pub pooled_key: Operand,
    /// Receives the value tiles' means.
    #[written]
    pub pooled_value: Operand,
    /// Rows of one tile, a whole number of [`BLOCK_ROWS`].
    pub tile_rows: u32,
    /// Features the rotation covers; zero when Q and K are used as they are.
    pub rotated: u32,
    /// The variance floor of the Q/K RMS normalization.
    pub eps: f32,
}

/// Normalize, rotate, zero and pool whole tiles of projected Q/K/V rows.
pub struct VsaPrepareTiles;

impl Operator for VsaPrepareTiles {
    const NAME: &'static str = proto::module::operator::VSA_PREPARE_TILES;

    type Args<'a> = PrepareTilesArgs;
}

/// The arguments of `vsa_scores`.
#[derive(Clone, crate::Args)]
pub struct ScoresArgs {
    /// `[query tiles, heads, width]` FP32: the pooled query rows, in the layout
    /// `vsa_prepare_tiles` writes them.
    pub pooled_query: Operand,
    /// `[tiles, heads, width]` FP32: the pooled key rows, in that same layout.
    pub pooled_key: Operand,
    /// `[heads, query tiles, tiles]` FP32, contiguous: one dot product per (query tile, key
    /// tile).
    #[written]
    pub out: Operand,
}

/// The pooled (query tile, key tile) similarities VSA's selection ranks.
///
/// This is the step between pooling and selection: `vsa_prepare_tiles` pools each tile's per-head
/// means, `vsa_scores` multiplies them per head, and `vsa_select_tiles` ranks the result. It is a
/// per-head dot product scaled by `1 / sqrt(width)`, as the reference's scores are: the selection
/// only compares, but the compression's softmax reads the same scores. There is no softmax here.
///
/// The operands are the pooled tiles in the layout the pooling writes them: a tile is the leading
/// axis, then the head, then the feature. The scores are head first, because `vsa_select_tiles`
/// reads one row of `tiles` per (head, query tile) contiguously.
pub struct VsaScores;

impl Operator for VsaScores {
    const NAME: &'static str = proto::module::operator::VSA_SCORES;

    type Args<'a> = ScoresArgs;
}

/// The arguments of `vsa_compress_pooled`.
#[derive(Clone, crate::Args)]
pub struct CompressPooledArgs {
    /// `[heads, query tiles, tiles]` FP32: the pooled similarities, in `vsa_scores`' layout.
    pub scores: Operand,
    /// `[tiles, heads, width]` FP32: the pooled value rows, in `vsa_prepare_tiles`' layout.
    pub values: Operand,
    /// `[tiles]` u32: the live rows of each key tile.
    ///
    /// A tile of no live rows is invisible to the softmax — its score is masked, not merely
    /// zeroed — because a zeroed pooled value under a live score would still take weight and
    /// scale the sum of the others down.
    pub sizes: Operand,
    /// `[heads, query tiles, width]`, contiguous, in the attention's row type: each query tile's
    /// tile-weighted mean of the pooled value rows, which `vsa_add_gated_tiles` gates and adds.
    #[written]
    pub out: Operand,
    /// The bound on the key tiles one query tile's softmax reduces over: the deployment's own
    /// tile count, past which a call is refused.
    pub max_tiles: u32,
}

/// The compression branch of VSA: each query tile's softmax over the live key tiles weights their
/// pooled values.
///
/// The compression is `weights = scores.masked_fill(sizes <= 0, -inf).softmax(-1)` over the key
/// tiles, then `compressed = weights @ pooled_value` in FP32 and one rounding to the rows' element
/// type. Its result is per (head, query tile) and is the same for every row of the tile, which is
/// why the output carries no row axis: the gate step broadcasts it.
pub struct VsaCompressPooled;

impl Operator for VsaCompressPooled {
    const NAME: &'static str = proto::module::operator::VSA_COMPRESS_POOLED;

    type Args<'a> = CompressPooledArgs;
}
