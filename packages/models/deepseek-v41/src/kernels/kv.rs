//! Compact 16-plane KV context descriptors (`SourceRows`, `Place`), key commit, fused Q/KV commit,
//! and compression.

use evoserve::compute::{self, Arg, Constant, Grid, Started, Value};
use evoserve::kernel::{Kernel, Op, listed};
use evoserve::tensor::{DType, Tensor};
use evoserve::{Error, Result, register};

use super::rope::{Rotation, SplitQKvNormArgs, SplitQKvNormKernel};
use super::{HC_ROPE_QUANT_SM100, Param, is_sm100, launch, request_lanes, warps};

/// Where a compressing source's values lie across the 16-plane compact context layout.
#[derive(Clone, Copy, Debug)]
pub struct SourceRows {
    /// Positions one compressed entry pools (`1` or `2`).
    pub ratio: usize,
    /// Plane index holding this source's packed NVFP4 entry and MXFP4 index key (`10..14`).
    pub src_plane: usize,
    /// BF16 offset of packed NVFP4 entry (`288 B = 144 BF16`) inside `src_plane`.
    pub entry_off: usize,
    /// BF16 offset of packed MXFP4 index key (`96 B = 48 BF16`) inside `src_plane`.
    pub key_off: usize,
    /// Plane holding FP32 `pool_kv` for ratio-2 sources (`10, 12, 14`), or `src_plane` when ratio 1.
    pub pool_kv_plane: usize,
    /// Plane holding FP32 `pool_score` for ratio-2 sources (`11, 13, 15`), or `src_plane` when ratio 1.
    pub pool_sc_plane: usize,
    /// Maximum number of compressed entries across `Config::positions()`.
    pub capacity: usize,
}

impl SourceRows {
    pub(super) fn arguments(&self) -> [Arg<'static>; 7] {
        [
            Arg::from(self.ratio),
            Arg::from(self.src_plane),
            Arg::from(self.entry_off),
            Arg::from(self.key_off),
            Arg::from(self.pool_kv_plane),
            Arg::from(self.pool_sc_plane),
            Arg::from(self.capacity),
        ]
    }

    pub(super) fn from_arguments(
        [
            ratio,
            src_plane,
            entry_off,
            key_off,
            pool_kv_plane,
            pool_sc_plane,
            capacity,
        ]: [Arg<'_>; 7],
    ) -> Result<Self> {
        Ok(Self {
            ratio: ratio.integer()?,
            src_plane: src_plane.integer()?,
            entry_off: entry_off.integer()?,
            key_off: key_off.integer()?,
            pool_kv_plane: pool_kv_plane.integer()?,
            pool_sc_plane: pool_sc_plane.integer()?,
            capacity: capacity.integer()?,
        })
    }
}

/// The elements between two pages of `plane`, a `[pages, page, width]` field of the context's
/// pages in the device arena: each page's rows are contiguous, and the pages lie at the stride of
/// their alignment, a page holding every plane of its block, so the stride is no product of the
/// plane's extents. A program finds row `index · page + position` of a plane at
/// `index · page_stride + position · width`.
///
/// # Errors
///
/// A plane whose rows of a page are not contiguous.
pub(super) fn page_stride(plane: &Tensor) -> Result<usize> {
    let (shape, strides) = (plane.shape(), plane.strides());
    match (&shape[..], &strides[..]) {
        ([_, _, width], [stride, row, 1]) if row == width => Ok(*stride),
        _ => Err(evoserve::Error::new(format!(
            "a plane is [pages, page, width] with each page's rows contiguous, not {shape:?} at \
             strides {strides:?}"
        ))),
    }
}

/// The one page stride of `planes`, planes of the same pages ([`page_stride`]).
///
/// # Errors
///
/// A plane whose rows of a page are not contiguous, or planes of different page strides.
pub(super) fn shared_stride(planes: &[&Tensor]) -> Result<usize> {
    let mut strides = planes.iter().map(|plane| page_stride(plane));
    let first = strides.next().transpose()?.unwrap_or(0);
    for stride in strides {
        if stride? != first {
            return Err(evoserve::Error::new(
                "a launch's planes lie in the same pages, at one page stride",
            ));
        }
    }
    Ok(first)
}

/// What a layer's programs read of the step's place in the context.
#[derive(Clone, Copy)]
pub struct Place<'a> {
    pub tables: &'a Tensor,
    pub slots: &'a Tensor,
    pub positions: &'a Tensor,
    pub offsets: &'a Tensor,
}

impl<'a> Place<'a> {
    pub(super) fn params(&self) -> [Param<'a>; 4] {
        [
            Param::Read("tables_ptr", self.tables),
            Param::Read("slots_ptr", self.slots),
            Param::Read("positions_ptr", self.positions),
            Param::Read("offsets_ptr", self.offsets),
        ]
    }

    pub(super) fn sizes(&self, plane: &Tensor) -> Result<[Param<'a>; 5]> {
        Ok([
            Param::Int("requests", self.offsets.len() - 1),
            Param::Int("tokens", self.positions.len()),
            Param::Int("width", plane.width()),
            Param::Int("pitch", self.tables.width()),
            Param::Int("page_stride", page_stride(plane)?),
        ])
    }

    pub(super) fn constants(&self, plane: &Tensor) -> [Constant; 2] {
        [
            ("PAGE", Value::from(plane.shape()[1])),
            request_lanes(self.offsets),
        ]
    }

    pub(super) fn arguments(&self) -> [Arg<'a>; 4] {
        [
            Arg::Read(self.tables),
            Arg::Read(self.slots),
            Arg::Read(self.positions),
            Arg::Read(self.offsets),
        ]
    }

    pub(super) fn from_arguments(
        [tables, slots, positions, offsets]: [Arg<'a>; 4],
    ) -> Result<Self> {
        Ok(Self {
            tables: tables.read()?,
            slots: slots.read()?,
            positions: positions.read()?,
            offsets: offsets.read()?,
        })
    }
}

/// The arguments of [`Commit`].
pub struct CommitArgs<'a> {
    pub key_codes: &'a Tensor,
    pub key_scales: &'a Tensor,
    pub projections: &'a Tensor,
    pub win_plane: &'a mut Tensor,
    pub pool_kv_plane: &'a mut Tensor,
    pub pool_sc_plane: &'a mut Tensor,
    pub place: Place<'a>,
    pub window: usize,
    pub ratio: usize,
}

/// Writes packed MXFP8 window keys and (for ratio-2 sources) FP32 pool projections into planes.
pub struct Commit;

impl Op for Commit {
    // Not `commit`, the base's operator of a step's commit, whose path is reserved.
    const NAME: &'static str = "window_commit";
    type Args<'a> = CommitArgs<'a>;

    fn arguments<'a>(a: &'a mut CommitArgs<'_>) -> Vec<Arg<'a>> {
        let mut arguments = vec![
            Arg::Read(a.key_codes),
            Arg::Read(a.key_scales),
            Arg::Read(a.projections),
        ];
        arguments.extend(a.place.arguments());
        arguments.extend([
            Arg::from(a.window),
            Arg::from(a.ratio),
            Arg::Write(a.win_plane),
            Arg::Write(a.pool_kv_plane),
            Arg::Write(a.pool_sc_plane),
        ]);
        arguments
    }

    fn from_arguments<'a>(arguments: Vec<Arg<'a>>) -> Result<CommitArgs<'a>> {
        let [
            key_codes,
            key_scales,
            projections,
            tables,
            slots,
            positions,
            offsets,
            window,
            ratio,
            win_plane,
            pool_kv_plane,
            pool_sc_plane,
        ] = listed(Self::NAME, arguments)?;
        Ok(CommitArgs {
            key_codes: key_codes.read()?,
            key_scales: key_scales.read()?,
            projections: projections.read()?,
            win_plane: win_plane.write()?,
            pool_kv_plane: pool_kv_plane.write()?,
            pool_sc_plane: pool_sc_plane.write()?,
            place: Place::from_arguments([tables, slots, positions, offsets])?,
            window: window.integer()?,
            ratio: ratio.integer()?,
        })
    }
}

struct CommitKernel;

impl Kernel<Commit> for CommitKernel {
    fn launch(&self, a: CommitArgs<'_>) -> Result<()> {
        let (tokens, dim) = (a.key_codes.len(), a.key_codes.width());
        if tokens == 0 {
            return Ok(());
        }
        let [page, lanes] = a.place.constants(a.win_plane);
        let sizes = a.place.sizes(a.win_plane)?;

        let mut params = vec![
            Param::Read("key_codes_ptr", a.key_codes),
            Param::Read("key_scales_ptr", a.key_scales),
            Param::Read("proj_ptr", a.projections),
            Param::Write("win_plane_ptr", a.win_plane),
            Param::Write("pool_kv_plane_ptr", a.pool_kv_plane),
            Param::Write("pool_sc_plane_ptr", a.pool_sc_plane),
        ];
        params.extend(a.place.params());
        params.extend(sizes);
        params.push(Param::Int("window", a.window));
        launch(
            "commit",
            params,
            &[
                ("RATIO", Value::from(a.ratio)),
                ("DIM", Value::from(dim)),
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
    pub projections: &'a Tensor,
    pub norm: &'a Tensor,
    pub wk: &'a Tensor,
    pub k_norm: &'a Tensor,
    pub rotation: Rotation<'a>,
    pub src_plane: &'a mut Tensor,
    pub pool_kv_plane: &'a Tensor,
    pub pool_sc_plane: &'a Tensor,
    pub place: Place<'a>,
    pub source: SourceRows,
    pub eps: f32,
}

/// Pools completed groups and writes packed NVFP4 entry + MXFP4 index key into `src_plane`.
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
            Arg::Read(a.pool_kv_plane),
            Arg::Read(a.pool_sc_plane),
        ];
        arguments.extend(a.rotation.arguments());
        arguments.extend(a.place.arguments());
        arguments.extend(a.source.arguments());
        arguments.extend([Arg::from(a.eps), Arg::Write(a.src_plane)]);
        arguments
    }

    fn from_arguments<'a>(arguments: Vec<Arg<'a>>) -> Result<CompressArgs<'a>> {
        let [
            projections,
            norm,
            wk,
            k_norm,
            pool_kv_plane,
            pool_sc_plane,
            freq,
            has_yarn,
            factor,
            low,
            high,
            tables,
            slots,
            positions,
            offsets,
            ratio,
            src_plane_id,
            entry_off,
            key_off,
            pool_kv_id,
            pool_sc_id,
            capacity,
            eps,
            src_plane,
        ] = listed(Self::NAME, arguments)?;
        Ok(CompressArgs {
            projections: projections.read()?,
            norm: norm.read()?,
            wk: wk.read()?,
            k_norm: k_norm.read()?,
            rotation: Rotation::from_arguments([freq, has_yarn, factor, low, high])?,
            src_plane: src_plane.write()?,
            pool_kv_plane: pool_kv_plane.read()?,
            pool_sc_plane: pool_sc_plane.read()?,
            place: Place::from_arguments([tables, slots, positions, offsets])?,
            source: SourceRows::from_arguments([
                ratio,
                src_plane_id,
                entry_off,
                key_off,
                pool_kv_id,
                pool_sc_id,
                capacity,
            ])?,
            eps: eps.float()?,
        })
    }
}

struct CompressKernel;

impl Kernel<Compress> for CompressKernel {
    fn launch(&self, a: CompressArgs<'_>) -> Result<()> {
        let (tokens, dim) = (a.projections.len(), a.norm.len());
        if tokens == 0 {
            return Ok(());
        }
        let source = a.source;
        if is_sm100()?
            && matches!(source.ratio, 1 | 2)
            && dim == 512
            && a.wk.len() == 128
            && a.rotation.freq.len() == 32
            && a.projections.dtype() == DType::F32
            && a.norm.dtype() == DType::Bf16
            && a.wk.dtype() == DType::Bf16
            && a.k_norm.dtype() == DType::Bf16
            && a.rotation.freq.dtype() == DType::F32
            && a.src_plane.dtype() == DType::Bf16
            && a.pool_kv_plane.dtype() == DType::Bf16
            && a.pool_sc_plane.dtype() == DType::Bf16
        {
            let requests = a.place.offsets.len() - 1;
            let width = a.src_plane.width();
            let pitch = a.place.tables.width();
            let page_size = a.src_plane.shape()[1];
            let page_stride = page_stride(a.src_plane)?;
            let (factor, low, high) = a.rotation.yarn.unwrap_or((1.0, 0.0, 1.0));
            let module = compute::module(
                HC_ROPE_QUANT_SM100,
                &[
                    ("kernel", Value::Text("compress_sm100")),
                    ("ratio", Value::from(source.ratio)),
                    ("proj", Value::from(a.projections.width())),
                    ("yarn", Value::Bool(a.rotation.yarn.is_some())),
                ],
            )?;
            let mut args = vec![
                Arg::Read(a.projections),
                Arg::Read(a.norm),
                Arg::Read(a.wk),
                Arg::Read(a.k_norm),
                Arg::Read(a.rotation.freq),
                Arg::Write(a.src_plane),
                Arg::Read(a.pool_kv_plane),
                Arg::Read(a.pool_sc_plane),
                Arg::Read(a.place.tables),
                Arg::Read(a.place.slots),
                Arg::Read(a.place.positions),
                Arg::Read(a.place.offsets),
                Arg::from(requests),
                Arg::from(tokens),
                Arg::from(width),
                Arg::from(pitch),
                Arg::from(page_size),
                Arg::from(page_stride),
                Arg::from(source.entry_off),
                Arg::from(source.key_off),
                Arg::from(a.eps),
                Arg::from(factor),
                Arg::from(low),
                Arg::from(high),
            ];
            return compute::launch(&module, Grid::linear(tokens), &mut args);
        }

        let [page, lanes] = a.place.constants(a.src_plane);
        let sizes = a.place.sizes(a.src_plane)?;

        let mut params = vec![
            Param::Read("proj_ptr", a.projections),
            Param::Read("norm_ptr", a.norm),
            Param::Read("wk_ptr", a.wk),
            Param::Read("k_norm_ptr", a.k_norm),
            Param::Read("freq_ptr", a.rotation.freq),
            Param::Write("src_plane_ptr", a.src_plane),
            Param::Read("pool_kv_plane_ptr", a.pool_kv_plane),
            Param::Read("pool_sc_plane_ptr", a.pool_sc_plane),
        ];
        params.extend(a.place.params());
        params.extend(sizes);
        params.extend([
            Param::Int("entry", source.entry_off),
            Param::Int("key", source.key_off),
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

/// The arguments of [`SplitQKvNormCommit`].
pub struct SplitQKvNormCommitArgs<'a> {
    pub q_kv: &'a Tensor,
    pub q_norm: &'a Tensor,
    pub kv_norm: &'a Tensor,
    pub projections: &'a Tensor,
    pub rotation: Rotation<'a>,
    pub place: Place<'a>,
    pub window: usize,
    pub ratio: usize,
    pub eps: f32,
    pub qr_codes: &'a mut Tensor,
    pub qr_scales: &'a mut Tensor,
    pub win_plane: &'a mut Tensor,
    pub pool_kv_plane: &'a mut Tensor,
    pub pool_sc_plane: &'a mut Tensor,
}

/// Fused `split_q_kv_norm` + `commit`: outputs MXFP8 `qr` and writes packed MXFP8 window keys
/// (and optional ratio-2 FP32 pool projections) directly into `win_plane` in one launch.
pub struct SplitQKvNormCommit;

impl Op for SplitQKvNormCommit {
    const NAME: &'static str = "split_q_kv_norm_commit";
    type Args<'a> = SplitQKvNormCommitArgs<'a>;

    fn arguments<'a>(a: &'a mut SplitQKvNormCommitArgs<'_>) -> Vec<Arg<'a>> {
        let mut arguments = vec![
            Arg::Read(a.q_kv),
            Arg::Read(a.q_norm),
            Arg::Read(a.kv_norm),
            Arg::Read(a.projections),
        ];
        arguments.extend(a.rotation.arguments());
        arguments.extend(a.place.arguments());
        arguments.extend([
            Arg::from(a.window),
            Arg::from(a.ratio),
            Arg::from(a.eps),
            Arg::Write(a.qr_codes),
            Arg::Write(a.qr_scales),
            Arg::Write(a.win_plane),
            Arg::Write(a.pool_kv_plane),
            Arg::Write(a.pool_sc_plane),
        ]);
        arguments
    }

    fn from_arguments<'a>(arguments: Vec<Arg<'a>>) -> Result<SplitQKvNormCommitArgs<'a>> {
        let [
            q_kv,
            q_norm,
            kv_norm,
            projections,
            freq,
            has_yarn,
            factor,
            low,
            high,
            tables,
            slots,
            positions,
            offsets,
            window,
            ratio,
            eps,
            qr_codes,
            qr_scales,
            win_plane,
            pool_kv_plane,
            pool_sc_plane,
        ] = listed(Self::NAME, arguments)?;
        Ok(SplitQKvNormCommitArgs {
            q_kv: q_kv.read()?,
            q_norm: q_norm.read()?,
            kv_norm: kv_norm.read()?,
            projections: projections.read()?,
            rotation: Rotation::from_arguments([freq, has_yarn, factor, low, high])?,
            place: Place::from_arguments([tables, slots, positions, offsets])?,
            window: window.integer()?,
            ratio: ratio.integer()?,
            eps: eps.float()?,
            qr_codes: qr_codes.write()?,
            qr_scales: qr_scales.write()?,
            win_plane: win_plane.write()?,
            pool_kv_plane: pool_kv_plane.write()?,
            pool_sc_plane: pool_sc_plane.write()?,
        })
    }
}

/// Starts the Blackwell `sm_100a` `split_q_kv_norm_commit_sm100` kernel beside the forward's
/// `BlockLinearQNorm` (`wq_b` with fused q-LoRA RMSNorm + MXFP8 quant) so KV norm + RoPE + commit
/// overlaps `wq_b` on non-indexer layers. Returns `None` if shapes or device do not qualify.
pub fn start_split_q_kv_norm_commit<'a>(
    a: SplitQKvNormCommitArgs<'a>,
) -> Result<Option<Started<'a>>> {
    let tokens = a.q_kv.len();
    if tokens == 0 {
        return Ok(None);
    }
    let q_dim = a.qr_codes.width();
    let kv_dim = a.q_kv.width().saturating_sub(q_dim);
    let swizzle_scales = a.qr_scales.shape().len() == 1;
    if swizzle_scales
        || !is_sm100()?
        || q_dim != 1280
        || kv_dim != 512
        || a.rotation.freq.len() != 32
        || a.q_kv.dtype() != DType::Bf16
        || a.qr_codes.dtype() != DType::Fp8
        || a.qr_scales.dtype() != DType::U8
        || a.projections.dtype() != DType::F32
    {
        return Ok(None);
    }
    let width = a.win_plane.width();
    let page_size = a.win_plane.shape()[1];
    let page_stride = shared_stride(&[a.win_plane, a.pool_kv_plane, a.pool_sc_plane])?;
    let (factor, low, high) = a.rotation.yarn.unwrap_or((1.0, 0.0, 1.0));
    let module = compute::module(
        HC_ROPE_QUANT_SM100,
        &[
            ("kernel", Value::Text("split_q_kv_norm_commit_sm100")),
            ("yarn", Value::Bool(a.rotation.yarn.is_some())),
            ("ratio", Value::from(a.ratio)),
            ("swizzle_scales", Value::Bool(false)),
        ],
    )?;
    let args = vec![
        Arg::Read(a.q_kv),
        Arg::Read(a.q_norm),
        Arg::Read(a.kv_norm),
        Arg::Read(a.place.positions),
        Arg::Read(a.place.slots),
        Arg::Read(a.rotation.freq),
        Arg::Read(a.projections),
        Arg::Write(a.qr_codes),
        Arg::Write(a.qr_scales),
        Arg::Write(a.win_plane),
        Arg::Write(a.pool_kv_plane),
        Arg::Write(a.pool_sc_plane),
        Arg::from(width),
        Arg::from(page_size),
        Arg::from(page_stride),
        Arg::from(a.window),
        Arg::from(a.eps),
        Arg::from(factor),
        Arg::from(low),
        Arg::from(high),
    ];
    Ok(Some(compute::start(&module, Grid::linear(tokens), args)?))
}

struct SplitQKvNormCommitKernel;

impl Kernel<SplitQKvNormCommit> for SplitQKvNormCommitKernel {
    fn launch(&self, a: SplitQKvNormCommitArgs<'_>) -> Result<()> {
        let tokens = a.q_kv.len();
        if tokens == 0 {
            return Ok(());
        }
        let q_dim = a.qr_codes.width();
        let kv_dim = a.q_kv.width().saturating_sub(q_dim);
        let swizzle_scales = a.qr_scales.shape().len() == 1;
        if swizzle_scales {
            let expected = tokens.next_multiple_of(128) * (q_dim / 32).next_multiple_of(4);
            if a.qr_scales.len() != expected {
                return Err(Error::new(format!(
                    "split_q_kv_norm_commit 1D qr_scales len {} != expected {expected}",
                    a.qr_scales.len()
                )));
            }
        }
        if is_sm100()?
            && q_dim == 1280
            && kv_dim == 512
            && a.rotation.freq.len() == 32
            && a.q_kv.dtype() == DType::Bf16
            && a.qr_codes.dtype() == DType::Fp8
            && a.qr_scales.dtype() == DType::U8
            && a.projections.dtype() == DType::F32
        {
            let width = a.win_plane.width();
            let page_size = a.win_plane.shape()[1];
            let page_stride = shared_stride(&[a.win_plane, a.pool_kv_plane, a.pool_sc_plane])?;
            let (factor, low, high) = a.rotation.yarn.unwrap_or((1.0, 0.0, 1.0));
            let module = compute::module(
                HC_ROPE_QUANT_SM100,
                &[
                    ("kernel", Value::Text("split_q_kv_norm_commit_sm100")),
                    ("yarn", Value::Bool(a.rotation.yarn.is_some())),
                    ("ratio", Value::from(a.ratio)),
                    ("swizzle_scales", Value::Bool(swizzle_scales)),
                ],
            )?;
            let mut args = vec![
                Arg::Read(a.q_kv),
                Arg::Read(a.q_norm),
                Arg::Read(a.kv_norm),
                Arg::Read(a.place.positions),
                Arg::Read(a.place.slots),
                Arg::Read(a.rotation.freq),
                Arg::Read(a.projections),
                Arg::Write(a.qr_codes),
                Arg::Write(a.qr_scales),
                Arg::Write(a.win_plane),
                Arg::Write(a.pool_kv_plane),
                Arg::Write(a.pool_sc_plane),
                Arg::from(width),
                Arg::from(page_size),
                Arg::from(page_stride),
                Arg::from(a.window),
                Arg::from(a.eps),
                Arg::from(factor),
                Arg::from(low),
                Arg::from(high),
            ];
            return compute::launch(&module, Grid::linear(tokens), &mut args);
        }

        let mut key_codes = Tensor::temporary(&[tokens, kv_dim], DType::Fp8);
        let mut key_scales = Tensor::temporary(&[tokens, kv_dim / 32], DType::U8);
        SplitQKvNormKernel.launch(SplitQKvNormArgs {
            q_kv: a.q_kv,
            q_norm: a.q_norm,
            kv_norm: a.kv_norm,
            positions: a.place.positions,
            rotation: a.rotation,
            eps: a.eps,
            qr_codes: a.qr_codes,
            qr_scales: a.qr_scales,
            key_codes: &mut key_codes,
            key_scales: &mut key_scales,
        })?;
        CommitKernel.launch(CommitArgs {
            key_codes: &key_codes,
            key_scales: &key_scales,
            projections: a.projections,
            win_plane: a.win_plane,
            pool_kv_plane: a.pool_kv_plane,
            pool_sc_plane: a.pool_sc_plane,
            place: a.place,
            window: a.window,
            ratio: a.ratio,
        })
    }
}

/// Registers the fused commit and compression kernels. [`CommitKernel`] is launched directly by
/// [`SplitQKvNormCommitKernel`]'s fallback and registered at no path: `commit` is the base's own
/// operator ([`evoserve::kernel::RESERVED`]), whose path no package registers at.
pub(super) fn register() {
    register::kernel::<SplitQKvNormCommit>("", SplitQKvNormCommitKernel);
    register::kernel::<Compress>("", CompressKernel);
}
