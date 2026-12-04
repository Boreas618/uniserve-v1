//! Blackwell `sm_100a` fused Level-2 candidate consumer: the scores of a query row's 2048
//! candidate blocks and their top-k in one 16-CTA cluster launch per row
//! (`reindex_select_sm100.cu`, a native module).
//!
//! It replaces `IndexScoreCandidates` + `select_topk_candidates` for at most
//! [`REINDEX_MAX_ROWS`] rows with the same selection bit for bit: the same MXFP8 x MXFP4 block-scaled
//! MMA, FP32 weighted head reduce and ordered-u32 scores, the same skipped invalid entries, ties
//! taken at the lowest candidate column, and the same ascending `(block << 3) | key` output (the
//! identity row when the visible keys fit in top-k).

use evoserve::compute::{self, Arg, Grid, Source, Started};
use evoserve::tensor::Tensor;
use evoserve::{Error, Result};

use super::super::kv::{Place, page_stride};

/// The fused candidate consumer's native module.
const REINDEX_SELECT_SM100: Source = Source::Cuda {
    files: &[
        evoserve::kernel_file!(
            "reindex_select_sm100_build.py",
            "reindex_select_sm100_build.py"
        ),
        evoserve::kernel_file!("reindex_select_sm100.cu", "reindex_select_sm100.cu"),
        evoserve::kernel_file!("overlap_launch.cuh", "overlap_launch.cuh"),
    ],
    module: "reindex_select_sm100_build",
};

/// The most query rows one launch takes: each row is a 16-CTA cluster of one CTA per SM, so 8
/// rows fill 128 of the 148 SMs in one wave.
pub const REINDEX_MAX_ROWS: usize = 8;

/// The arguments of [`start_reindex_select`]. Row tensors (`q_codes [rows, 32, 128]`,
/// `q_scales [rows, 32, 4]`, `weights [rows, 32]`, `candidates [rows, 2048]`, `out [rows, topk]`)
/// hold the launch's rows; `place.slots` / `place.positions` are indexed by `q_offset + row`.
pub struct ReindexSelectArgs<'a> {
    pub q_codes: &'a Tensor,
    pub q_scales: &'a Tensor,
    pub weights: &'a Tensor,
    pub candidates: &'a Tensor,
    pub src_plane: &'a Tensor,
    pub place: Place<'a>,
    pub key_off: usize,
    pub capacity: usize,
    pub q_offset: usize,
    pub topk: usize,
    pub scale: f32,
    pub out: &'a mut Tensor,
}

/// Starts the fused candidate consumer beside the forward (`evoserve::compute::start`); the caller
/// waits on the returned [`Started`] before reading `out`. `None` for no rows.
///
/// # Errors
/// More than [`REINDEX_MAX_ROWS`] rows, or a launch the module refuses (unaligned keys, a top-k
/// outside `1..=2048`).
pub fn start_reindex_select(a: ReindexSelectArgs<'_>) -> Result<Option<Started<'_>>> {
    let rows = a.q_codes.len();
    if rows == 0 {
        return Ok(None);
    }
    if rows > REINDEX_MAX_ROWS {
        return Err(Error::new(format!(
            "reindex_select_sm100: {rows} rows, at most {REINDEX_MAX_ROWS}"
        )));
    }
    let module = compute::module(REINDEX_SELECT_SM100, &[])?;
    let args = vec![
        Arg::Read(a.q_codes),
        Arg::Read(a.q_scales),
        Arg::Read(a.weights),
        Arg::Read(a.candidates),
        Arg::Read(a.src_plane),
        Arg::Read(a.place.tables),
        Arg::Read(a.place.slots),
        Arg::Read(a.place.positions),
        Arg::Read(a.place.offsets),
        Arg::Write(a.out),
        Arg::from(rows),
        Arg::from(a.q_offset),
        Arg::from(a.place.offsets.len() - 1),
        Arg::from(a.src_plane.len()),
        Arg::from(a.src_plane.width()),
        Arg::from(a.place.tables.width()),
        Arg::from(page_stride(a.src_plane)?),
        Arg::from(a.key_off),
        Arg::from(a.capacity),
        Arg::from(a.topk),
        Arg::from(a.scale),
    ];
    compute::start(&module, Grid::linear(1), args).map(Some)
}
