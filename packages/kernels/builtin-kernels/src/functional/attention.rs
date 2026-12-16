//! Dense attention (FP32 / FA4) and Video Sparse Attention (VSA) kernels.

use hlse::compute::{Arg, Constant, Grid, Source, Value};
use hlse::kernel::Kernel;
use hlse::tensor::{DType, Tensor};
use hlse::{Error, Result, base, compute, register};
use layers::ops::{
    DenseAttention, DenseAttentionArgs, DenseAttentionVarlen, DenseAttentionVarlenArgs,
    SparseAttention, SparseAttentionArgs, VsaAddGatedTiles, VsaAddGatedTilesArgs,
    VsaComposeGatedRows, VsaComposeGatedRowsArgs, VsaCompressPooled, VsaCompressPooledArgs,
    VsaPrepareTiles, VsaPrepareTilesArgs, VsaScores, VsaScoresArgs, VsaSelectTiles,
    VsaSelectTilesArgs, VsaZeroPadding, VsaZeroPaddingArgs,
};

use crate::triton::{
    F32_ARG, F32_PTR, F32_PTR_UNALIGNED, I32_ARG, I32_PTR, I32_PTR_UNALIGNED, I64_ARG,
    abi_dtype_name, dtype_of, extent, native_dtype_code, ptr, ptr_unaligned, row_stride,
};

const DENSE_ATTENTION_F32_SOURCE: Source = Source::Cuda {
    files: &[
        hlse::kernel_file!("build.py", "attention/f32/build.py"),
        hlse::kernel_file!("dense.cu", "attention/f32/dense.cu"),
        hlse::kernel_file!("dense.h", "attention/f32/dense.h"),
        hlse::kernel_file!("dense_attention.h", "attention/dense_attention.h"),
    ],
    module: "build",
};

const DENSE_ATTENTION_FA4_SOURCE: Source = Source::CuteDsl {
    files: &[
        hlse::kernel_file!("build.py", "attention/fa4/build.py"),
        hlse::kernel_file!("fa4.py", "attention/fa4/fa4.py"),
        hlse::kernel_file!("entry.cpp", "attention/fa4/entry.cpp"),
        hlse::kernel_file!("forward.toml", "attention/fa4/forward.toml"),
        hlse::kernel_file!("dense_attention.h", "attention/dense_attention.h"),
    ],
    module: "build",
};

const SPARSE_ATTENTION_SOURCE: Source = Source::Cuda {
    files: &[
        hlse::kernel_file!("build.py", "attention/tcgen05/build.py"),
        hlse::kernel_file!("attention.cu", "attention/tcgen05/attention.cu"),
        hlse::kernel_file!("sparse_attention.h", "attention/tcgen05/sparse_attention.h"),
        hlse::kernel_file!(
            "unpaired-tile.patch",
            "attention/tcgen05/unpaired-tile.patch"
        ),
    ],
    module: "build",
};

const VSA_PREPARE_SOURCE: Source = Source::Triton {
    files: &[hlse::kernel_file!(
        "vsa_prepare_tiles.py",
        "sequence/vsa/vsa_prepare_tiles.py"
    )],
    module: "vsa_prepare_tiles",
    kernel: "_prepare_tiles_kernel",
};

const VSA_SCORES_SOURCE: Source = Source::Triton {
    files: &[hlse::kernel_file!(
        "vsa_scores.py",
        "sequence/vsa/vsa_scores.py"
    )],
    module: "vsa_scores",
    kernel: "_vsa_scores_kernel",
};

const VSA_SELECT_SOURCE: Source = Source::Triton {
    files: &[hlse::kernel_file!(
        "vsa_select_tiles.py",
        "sequence/vsa/vsa_select_tiles.py"
    )],
    module: "vsa_select_tiles",
    kernel: "_select_tiles_kernel",
};

const VSA_ZERO_SOURCE: Source = Source::Triton {
    files: &[hlse::kernel_file!(
        "vsa_zero_padding.py",
        "sequence/vsa/vsa_zero_padding.py"
    )],
    module: "vsa_zero_padding",
    kernel: "_zero_tile_padding_kernel",
};

const VSA_COMPRESS_SOURCE: Source = Source::Triton {
    files: &[hlse::kernel_file!(
        "vsa_compress_pooled.py",
        "sequence/vsa/vsa_compress_pooled.py"
    )],
    module: "vsa_compress_pooled",
    kernel: "_vsa_compress_pooled_kernel",
};

const VSA_ADD_GATED_SOURCE: Source = Source::Triton {
    files: &[hlse::kernel_file!(
        "vsa_add_gated_tiles.py",
        "sequence/vsa/vsa_add_gated_tiles.py"
    )],
    module: "vsa_add_gated_tiles",
    kernel: "_add_gated_tiles_kernel",
};

const VSA_COMPOSE_SOURCE: Source = Source::Triton {
    files: &[hlse::kernel_file!(
        "vsa_compose_gated_rows.py",
        "sequence/vsa/vsa_compose_gated_rows.py"
    )],
    module: "vsa_compose_gated_rows",
    kernel: "_compose_gated_rows_kernel",
};

/// Row block size shared by all VSA Triton kernels (`ops::vsa::BLOCK_ROWS`).
const VSA_BLOCK_ROWS: usize = 16;

/// Computes the `(row_stride, head_stride)` pair of a 3D `[tokens, heads, head_dim]` tensor.
fn attention_strides(tensor: &Tensor) -> Result<(usize, usize)> {
    let strides = tensor.strides();
    if strides.len() != 3 {
        return Err(Error::new(format!(
            "attention expects 3D [tokens, heads, head_dim], got strides {strides:?}"
        )));
    }
    Ok((strides[0], strides[1]))
}

/// Launches dense attention over FP32 (`attention/f32`) or BF16/F16 (`attention/fa4`).
fn launch_dense_attention(
    (query, key, value): (&Tensor, &Tensor, &Tensor),
    varlen: Option<(&Tensor, &Tensor, usize)>,
    scale: f32,
    causal: bool,
    out: &mut Tensor,
) -> Result<()> {
    let (offsets, max_seqlen_q) = match varlen {
        Some((q_off, k_off, max_q)) => (Some((q_off, k_off)), max_q),
        None => (None, 0),
    };
    let q_shape = query.shape();
    let k_shape = key.shape();
    if q_shape.len() != 3 || k_shape.len() != 3 {
        return Err(Error::new(format!(
            "dense_attention expects 3D [tokens, heads, head_dim], got {q_shape:?} and {k_shape:?}"
        )));
    }
    let (q_tokens, q_heads, head_dim) = (q_shape[0], q_shape[1], q_shape[2]);
    let (kv_tokens, kv_heads) = (k_shape[0], k_shape[1]);
    if q_tokens == 0 || kv_tokens == 0 {
        return Ok(());
    }

    let (q_st, q_sh) = attention_strides(query)?;
    let (kv_st, kv_sh) = attention_strides(key)?;
    let (o_st, o_sh) = attention_strides(out)?;
    let max_q_len = if max_seqlen_q > 0 {
        max_seqlen_q
    } else {
        q_tokens
    };
    let mask_name = if causal { "causal" } else { "dense" };
    let dtype_q = native_dtype_code(query.dtype());
    let dtype_kv = native_dtype_code(key.dtype());
    let dtype_o = native_dtype_code(out.dtype());

    if query.dtype() == DType::F32 {
        let varlen = offsets.is_some();
        let batch = offsets.map_or(1, |(q_off, _)| q_off.len().saturating_sub(1).max(1));
        let constants: [Constant; 2] = [
            ("mask", Value::Text(mask_name)),
            ("sequences", Value::Bool(varlen)),
        ];
        let program = compute::module(DENSE_ATTENTION_F32_SOURCE, &constants)?;
        // `window_left` is fixed to `-1` in `attention/f32/build.py`'s `metadata.json`.
        let mut args = vec![
            Arg::Write(out),
            Arg::Read(query),
            Arg::Read(key),
            Arg::Read(value),
        ];
        match offsets {
            Some((q_off, k_off)) => {
                args.push(Arg::Read(q_off));
                args.push(Arg::Read(k_off));
            }
            None => {
                args.push(Arg::from(0));
                args.push(Arg::from(0));
            }
        }
        args.extend([
            Arg::from(batch),
            Arg::from(q_tokens),
            Arg::from(kv_tokens),
            Arg::from(max_q_len),
            Arg::from(q_heads),
            Arg::from(kv_heads),
            Arg::from(head_dim),
            Arg::from(q_st),
            Arg::from(q_sh),
            Arg::from(kv_st),
            Arg::from(kv_sh),
            Arg::from(o_st),
            Arg::from(o_sh),
            Arg::from(scale),
            Arg::from(usize::from(causal)),
            Arg::from(dtype_q),
            Arg::from(dtype_kv),
            Arg::from(dtype_o),
        ]);
        // The memory the module's products work in (one query tile's scores, then cuBLASLt's
        // workspace; `attention/f32/dense.h`) is a temporary of this forward at the size the
        // module's plan entry states for the call's shape. Its storage is a block of the
        // installed context's allocator, taken when the launch binds it: the runner's region
        // when the forward launches or captures, and the planning region's addresses on the
        // planning pass, whose peak therefore holds it. A forward that loads no module (the
        // meta profile's) has no device to ask and launches nothing, so it lends none.
        let workspace_at = args.len();
        args.extend([Arg::from(0), Arg::from(0)]);
        let workspace_bytes = match compute::loads_modules()? {
            true => usize::try_from(compute::plan(&program, &mut args)?.workspace_bytes)
                .map_err(|_| Error::new("an attention's workspace exceeds the address space"))?,
            false => 0,
        };
        let mut workspace =
            (workspace_bytes > 0).then(|| Tensor::temporary(&[workspace_bytes], DType::U8));
        args[workspace_at] = Arg::write_bound(workspace.as_mut());
        args[workspace_at + 1] = Arg::from(workspace_bytes);
        return compute::launch(&program, Grid::linear(1), &mut args);
    }

    if !matches!(query.dtype(), DType::Bf16 | DType::F16) {
        return Err(Error::new(format!(
            "dense_attention supports f32, bf16, and f16, not {}",
            query.dtype().name()
        )));
    }

    // FlashAttention-4 requires explicit sequence offsets; synthesize single-sequence offsets
    // when invoked through the unbatched `DenseAttention` op.
    let single_offsets = if offsets.is_none() {
        let q_host = Tensor::host(&[0u32, q_tokens as u32], &[2])?;
        let q_dev = Tensor::temporary(&[2], DType::U32);
        base::copy(q_dev.handle(), q_host.handle())?;
        let k_host = Tensor::host(&[0u32, kv_tokens as u32], &[2])?;
        let k_dev = Tensor::temporary(&[2], DType::U32);
        base::copy(k_dev.handle(), k_host.handle())?;
        Some((q_dev, k_dev))
    } else {
        None
    };
    let (q_off, k_off) = match (&offsets, &single_offsets) {
        (Some((q_off, k_off)), _) => (*q_off, *k_off),
        (None, Some((q_dev, k_dev))) => (q_dev, k_dev),
        (None, None) => unreachable!(),
    };
    let batch = q_off.len().saturating_sub(1).max(1);
    let constants: [Constant; 5] = [
        ("dtype", Value::Text(abi_dtype_name(query.dtype()))),
        ("head_dim", Value::from(head_dim)),
        ("q_heads", Value::from(q_heads)),
        ("kv_heads", Value::from(kv_heads)),
        ("mask", Value::Text(mask_name)),
    ];
    let program = compute::module(DENSE_ATTENTION_FA4_SOURCE, &constants)?;
    compute::launch(
        &program,
        Grid::linear(1),
        &mut [
            Arg::Write(out),
            Arg::Read(query),
            Arg::Read(key),
            Arg::Read(value),
            Arg::Read(q_off),
            Arg::Read(k_off),
            Arg::from(batch),
            Arg::from(q_tokens),
            Arg::from(kv_tokens),
            Arg::from(max_q_len),
            Arg::from(q_heads),
            Arg::from(kv_heads),
            Arg::from(head_dim),
            Arg::from(q_st),
            Arg::from(q_sh),
            Arg::from(kv_st),
            Arg::from(kv_sh),
            Arg::from(o_st),
            Arg::from(o_sh),
            Arg::from(scale),
            Arg::from(usize::from(causal)),
            Arg::from(dtype_q),
            Arg::from(dtype_kv),
            Arg::from(dtype_o),
        ],
    )
}

struct BuiltinDenseAttentionVarlen;
impl Kernel<DenseAttentionVarlen> for BuiltinDenseAttentionVarlen {
    fn launch(&self, a: DenseAttentionVarlenArgs<'_>) -> Result<()> {
        let mut out = a.query.like();
        launch_dense_attention(
            (a.query, a.key, a.value),
            Some((a.query_offsets, a.key_offsets, a.max_seqlen_q)),
            a.scale,
            a.causal != 0,
            &mut out,
        )?;
        *a.out = out;
        Ok(())
    }
}

struct BuiltinDenseAttention;
impl Kernel<DenseAttention> for BuiltinDenseAttention {
    fn launch(&self, a: DenseAttentionArgs<'_>) -> Result<()> {
        let mut out = a.query.like();
        launch_dense_attention(
            (a.query, a.key, a.value),
            None,
            a.scale,
            a.causal != 0,
            &mut out,
        )?;
        *a.out = out;
        Ok(())
    }
}

struct BuiltinVsaPrepareTiles;
impl Kernel<VsaPrepareTiles> for BuiltinVsaPrepareTiles {
    fn launch(&self, a: VsaPrepareTilesArgs<'_>) -> Result<()> {
        let q_shape = a.query.shape();
        if q_shape.len() != 3 {
            return Err(Error::new(format!(
                "vsa_prepare_tiles expects 3D [rows, heads, width], got {q_shape:?}"
            )));
        }
        let (num_rows, heads, width) = (q_shape[0], q_shape[1], q_shape[2]);
        let tiles = a.sizes.len();
        let pooled = Tensor::temporary(&[3, tiles, heads, width], DType::F32);
        if num_rows > 0 && tiles > 0 && heads > 0 {
            let dtype = a.query.dtype();
            let norm = a.query_gain.is_bound();
            let q_strides = a.query.strides();
            let k_strides = a.key.strides();
            let v_strides = a.value.strides();
            let factor_stride = if norm { row_stride(a.cos) } else { 0 };
            let mut pq = pooled.narrow(0, 0, 1)?;
            let mut pk = pooled.narrow(0, 1, 1)?;
            let mut pv = pooled.narrow(0, 2, 1)?;

            let constants: [Constant; 27] = [
                ("query", ptr(dtype)),
                ("key", ptr(dtype)),
                ("value", ptr(dtype)),
                ("query_weight", ptr(dtype)),
                ("key_weight", ptr(dtype)),
                ("cosine", F32_PTR),
                ("sine", F32_PTR),
                ("variable_block_sizes", I32_PTR),
                ("pooled_query", F32_PTR),
                ("pooled_key", F32_PTR),
                ("pooled_value", F32_PTR),
                ("q_row_stride", I64_ARG),
                ("q_head_stride", I64_ARG),
                ("k_row_stride", I64_ARG),
                ("k_head_stride", I64_ARG),
                ("v_row_stride", I64_ARG),
                ("v_head_stride", I64_ARG),
                ("factor_stride", I64_ARG),
                ("eps", F32_ARG),
                ("HEADS", Value::from(heads)),
                ("DIM", Value::from(width)),
                ("ROTATED", Value::from(a.rotated)),
                ("TILE", Value::from(a.tile_rows)),
                ("BLOCK", Value::from(VSA_BLOCK_ROWS)),
                ("NORM", Value::Bool(norm)),
                ("num_warps", Value::Integer(2)),
                ("enable_fp_fusion", Value::Bool(false)),
            ];
            let program = compute::module(VSA_PREPARE_SOURCE, &constants)?;
            let q_gain = if norm { a.query_gain } else { a.sizes };
            let k_gain = if norm { a.key_gain } else { a.sizes };
            let cos = if norm { a.cos } else { a.sizes };
            let sin = if norm { a.sin } else { a.sizes };
            compute::launch(
                &program,
                Grid::new([tiles, heads, 1]),
                &mut [
                    Arg::Write(a.query),
                    Arg::Write(a.key),
                    Arg::Write(a.value),
                    Arg::Read(q_gain),
                    Arg::Read(k_gain),
                    Arg::Read(cos),
                    Arg::Read(sin),
                    Arg::Read(a.sizes),
                    Arg::Write(&mut pq),
                    Arg::Write(&mut pk),
                    Arg::Write(&mut pv),
                    Arg::from(q_strides[0]),
                    Arg::from(q_strides[1]),
                    Arg::from(k_strides[0]),
                    Arg::from(k_strides[1]),
                    Arg::from(v_strides[0]),
                    Arg::from(v_strides[1]),
                    Arg::from(factor_stride),
                    Arg::from(a.eps),
                ],
            )?;
        }
        *a.pooled = pooled;
        Ok(())
    }
}

struct BuiltinVsaScores;
impl Kernel<VsaScores> for BuiltinVsaScores {
    fn launch(&self, a: VsaScoresArgs<'_>) -> Result<()> {
        const POOLED_QUERIES: usize = 16;
        const SCORE_KEY_TILES: i64 = 32;

        let q_shape = a.pooled_query.shape();
        let k_shape = a.pooled_key.shape();
        if q_shape.len() != 3 || k_shape.len() != 3 {
            return Err(Error::new(format!(
                "vsa_scores expects 3D [tiles, heads, width], got {q_shape:?} and {k_shape:?}"
            )));
        }
        let (q_tiles, heads, width) = (q_shape[0], q_shape[1], q_shape[2]);
        let k_tiles = k_shape[0];
        let mut out = Tensor::temporary(&[heads, q_tiles, k_tiles], DType::F32);
        if q_tiles > 0 && k_tiles > 0 && heads > 0 && width > 0 {
            let block = width.next_power_of_two();
            let warps = if block >= 1024 { 8 } else { 4 };
            let constants: [Constant; 11] = [
                ("query_ptr", F32_PTR_UNALIGNED),
                ("key_ptr", F32_PTR_UNALIGNED),
                ("out_ptr", F32_PTR_UNALIGNED),
                ("query_tiles", I32_ARG),
                ("key_tiles", I32_ARG),
                ("WIDTH", Value::from(width)),
                ("BLOCK", Value::from(block)),
                ("KEY_TILES", Value::Integer(SCORE_KEY_TILES)),
                ("QUERIES", Value::from(POOLED_QUERIES)),
                ("PDL", Value::Bool(true)),
                ("num_warps", Value::Integer(warps)),
            ];
            let program = compute::module(VSA_SCORES_SOURCE, &constants)?;
            compute::launch(
                &program,
                Grid::new([q_tiles.div_ceil(POOLED_QUERIES), heads, 1]),
                &mut [
                    Arg::Read(a.pooled_query),
                    Arg::Read(a.pooled_key),
                    Arg::Write(&mut out),
                    Arg::from(q_tiles),
                    Arg::from(k_tiles),
                ],
            )?;
        }
        *a.out = out;
        Ok(())
    }
}

struct BuiltinVsaSelectTiles;
impl Kernel<VsaSelectTiles> for BuiltinVsaSelectTiles {
    fn launch(&self, a: VsaSelectTilesArgs<'_>) -> Result<()> {
        const SELECT_FLOOR: usize = 256;

        let s_shape = a.scores.shape();
        if s_shape.len() != 3 {
            return Err(Error::new(format!(
                "vsa_select_tiles expects 3D [heads, q_tiles, tiles], got {s_shape:?}"
            )));
        }
        let (heads, q_tiles, k_tiles) = (s_shape[0], s_shape[1], s_shape[2]);
        let mut indices = Tensor::temporary(&[heads, q_tiles, k_tiles], DType::U32);
        let mut counts = Tensor::temporary(&[heads, q_tiles], DType::U32);
        if heads > 0 && q_tiles > 0 && k_tiles > 0 {
            let block = k_tiles.max(SELECT_FLOOR).next_power_of_two();
            let constants: [Constant; 11] = [
                ("scores", F32_PTR_UNALIGNED),
                ("tile_segments", I32_PTR_UNALIGNED),
                ("variable_block_sizes", I32_PTR_UNALIGNED),
                ("segment_keep", I32_PTR_UNALIGNED),
                ("indices", ptr_unaligned(DType::U32)),
                ("counts", ptr_unaligned(DType::U32)),
                ("query_tiles", I32_ARG),
                ("tiles", I32_ARG),
                ("query_offset", I32_ARG),
                ("block", Value::from(block)),
                ("num_warps", Value::Integer(4)),
            ];
            let program = compute::module(VSA_SELECT_SOURCE, &constants)?;
            compute::launch(
                &program,
                Grid::new([q_tiles, heads, 1]),
                &mut [
                    Arg::Read(a.scores),
                    Arg::Read(a.segments),
                    Arg::Read(a.sizes),
                    Arg::Read(a.keep),
                    Arg::Write(&mut indices),
                    Arg::Write(&mut counts),
                    Arg::from(q_tiles),
                    Arg::from(k_tiles),
                    Arg::from(a.query_offset),
                ],
            )?;
        }
        *a.indices = indices;
        *a.counts = counts;
        Ok(())
    }
}

struct BuiltinSparseAttention;
impl Kernel<SparseAttention> for BuiltinSparseAttention {
    fn launch(&self, a: SparseAttentionArgs<'_>) -> Result<()> {
        // Real GPU launches populate device properties during startup and must reject pre-Blackwell
        // devices before compiling or executing the tcgen05 kernel. Pure-CPU meta-device profiling
        // intentionally exposes no GPU properties and only traces tensor shapes and kernel keys.
        if let Ok(properties) = compute::properties() {
            let (major, minor) = properties.capability;
            if major < 10 {
                return Err(Error::new(format!(
                    "sparse_attention tcgen05 kernel requires SM100+ (Blackwell or newer), got SM{major}{minor}"
                )));
            }
        }
        let dtype = dtype_of(a.dtype)?;
        let q_shape = a.query.shape();
        let k_shape = a.key.shape();
        let idx_shape = a.indices.shape();
        if q_shape.len() != 3 || k_shape.len() != 3 || idx_shape.len() != 3 {
            return Err(Error::new(format!(
                "sparse_attention expects 3D query/key/indices, got {q_shape:?}, {k_shape:?}, {idx_shape:?}"
            )));
        }
        let (query_rows, heads, head_dim) = (q_shape[0], q_shape[1], q_shape[2]);
        let key_rows = k_shape[0];
        let selected = idx_shape[2];
        let mut out = Tensor::temporary(&q_shape, dtype);
        if query_rows > 0 && key_rows > 0 && heads > 0 {
            let (q_rs, q_hs) = attention_strides(a.query)?;
            let (o_rs, o_hs) = attention_strides(&out)?;
            let (k_rs, k_hs) = attention_strides(a.key)?;
            let (v_rs, v_hs) = attention_strides(a.value)?;
            let scale = (head_dim as f32).sqrt().recip();
            let q_dtype_code = native_dtype_code(a.query.dtype());
            let out_dtype_code = native_dtype_code(out.dtype());
            let constants: [Constant; 1] = [("block", Value::from(a.tile_rows))];
            let program = compute::module(SPARSE_ATTENTION_SOURCE, &constants)?;
            compute::launch(
                &program,
                Grid::linear(1),
                &mut [
                    Arg::Read(a.query),
                    Arg::Read(a.key),
                    Arg::Read(a.value),
                    Arg::Write(&mut out),
                    Arg::from(0),
                    Arg::Read(a.indices),
                    Arg::Read(a.counts),
                    Arg::Read(a.sizes),
                    Arg::from(heads),
                    Arg::from(query_rows),
                    Arg::from(key_rows),
                    Arg::from(q_rs),
                    Arg::from(q_hs),
                    Arg::from(o_rs),
                    Arg::from(o_hs),
                    Arg::from(k_rs),
                    Arg::from(k_hs),
                    Arg::from(v_rs),
                    Arg::from(v_hs),
                    Arg::from(selected),
                    Arg::from(head_dim),
                    Arg::from(q_dtype_code),
                    Arg::from(out_dtype_code),
                    Arg::from(scale),
                ],
            )?;
        }
        *a.out = out;
        Ok(())
    }
}

struct BuiltinVsaZeroPadding;
impl Kernel<VsaZeroPadding> for BuiltinVsaZeroPadding {
    fn launch(&self, a: VsaZeroPaddingArgs<'_>) -> Result<()> {
        let shape = a.values.shape();
        if shape.len() != 3 {
            return Err(Error::new(format!(
                "vsa_zero_padding expects 3D [rows, heads, width], got {shape:?}"
            )));
        }
        let (num_rows, heads, width) = (shape[0], shape[1], shape[2]);
        let tiles = a.sizes.len();
        if num_rows == 0 || tiles == 0 || a.tile_rows == 0 {
            return Ok(());
        }
        let strides = a.values.strides();
        let constants: [Constant; 9] = [
            ("values", ptr_unaligned(a.values.dtype())),
            ("variable_block_sizes", I32_PTR_UNALIGNED),
            ("stride_row", I32_ARG),
            ("stride_head", I32_ARG),
            ("heads", Value::from(heads)),
            ("tile_rows", Value::from(a.tile_rows)),
            ("width", Value::from(width)),
            ("block_rows", Value::from(VSA_BLOCK_ROWS)),
            ("num_warps", Value::Integer(4)),
        ];
        let program = compute::module(VSA_ZERO_SOURCE, &constants)?;
        compute::launch(
            &program,
            Grid::new([tiles, a.tile_rows / VSA_BLOCK_ROWS, 1]),
            &mut [
                Arg::Write(a.values),
                Arg::Read(a.sizes),
                Arg::from(strides[0]),
                Arg::from(strides[1]),
            ],
        )
    }
}

struct BuiltinVsaCompressPooled;
impl Kernel<VsaCompressPooled> for BuiltinVsaCompressPooled {
    fn launch(&self, a: VsaCompressPooledArgs<'_>) -> Result<()> {
        const POOLED_QUERIES: usize = 16;
        const COMPRESS_KEY_TILES: i64 = 64;

        let dtype = dtype_of(a.dtype)?;
        let s_shape = a.scores.shape();
        let v_shape = a.values.shape();
        if s_shape.len() != 3 || v_shape.len() != 3 {
            return Err(Error::new(format!(
                "vsa_compress_pooled expects 3D scores and values, got {s_shape:?} and {v_shape:?}"
            )));
        }
        let (heads, q_tiles, k_tiles) = (s_shape[0], s_shape[1], s_shape[2]);
        let width = v_shape[2];
        let mut out = Tensor::temporary(&[heads, q_tiles, width], dtype);
        if heads > 0 && q_tiles > 0 && k_tiles > 0 && width > 0 {
            let block = width.next_power_of_two();
            let constants: [Constant; 13] = [
                ("scores_ptr", F32_PTR_UNALIGNED),
                ("values_ptr", F32_PTR_UNALIGNED),
                ("sizes_ptr", I32_PTR_UNALIGNED),
                ("out_ptr", ptr_unaligned(dtype)),
                ("query_tiles", I32_ARG),
                ("tiles", I32_ARG),
                ("HEADS", Value::from(heads)),
                ("WIDTH", Value::from(width)),
                ("BLOCK", Value::from(block)),
                ("QUERIES", Value::from(POOLED_QUERIES)),
                ("KEYS", Value::Integer(COMPRESS_KEY_TILES)),
                ("PDL", Value::Bool(true)),
                ("num_warps", Value::Integer(4)),
            ];
            let program = compute::module(VSA_COMPRESS_SOURCE, &constants)?;
            compute::launch(
                &program,
                Grid::new([q_tiles.div_ceil(POOLED_QUERIES), heads, 1]),
                &mut [
                    Arg::Read(a.scores),
                    Arg::Read(a.values),
                    Arg::Read(a.sizes),
                    Arg::Write(&mut out),
                    Arg::from(q_tiles),
                    Arg::from(k_tiles),
                ],
            )?;
        }
        *a.out = out;
        Ok(())
    }
}

struct BuiltinVsaAddGatedTiles;
impl Kernel<VsaAddGatedTiles> for BuiltinVsaAddGatedTiles {
    fn launch(&self, a: VsaAddGatedTilesArgs<'_>) -> Result<()> {
        let shape = a.fine.shape();
        if shape.len() != 3 {
            return Err(Error::new(format!(
                "vsa_add_gated_tiles expects 3D [rows, heads, width], got {shape:?}"
            )));
        }
        let (num_rows, heads, width) = (shape[0], shape[1], shape[2]);
        if num_rows == 0 || heads == 0 || width == 0 {
            return Ok(());
        }
        let dtype = a.fine.dtype();
        let out_s = a.fine.strides();
        let gate_s = a.gate.strides();
        let comp_s = a.compressed.strides();
        let constants: [Constant; 14] = [
            ("output", ptr_unaligned(dtype)),
            ("compressed", ptr_unaligned(dtype)),
            ("gate", ptr_unaligned(dtype)),
            ("output_stride_row", I32_ARG),
            ("output_stride_head", I32_ARG),
            ("gate_stride_row", I32_ARG),
            ("gate_stride_head", I32_ARG),
            ("compressed_stride_head", I32_ARG),
            ("compressed_stride_tile", I32_ARG),
            ("tile_rows", Value::from(a.tile_rows)),
            ("width", Value::from(width)),
            ("block_rows", Value::from(VSA_BLOCK_ROWS)),
            ("num_warps", Value::Integer(4)),
            ("enable_fp_fusion", Value::Bool(false)),
        ];
        let program = compute::module(VSA_ADD_GATED_SOURCE, &constants)?;
        compute::launch(
            &program,
            Grid::new([num_rows / VSA_BLOCK_ROWS, heads, 1]),
            &mut [
                Arg::Write(a.fine),
                Arg::Read(a.compressed),
                Arg::Read(a.gate),
                Arg::from(out_s[0]),
                Arg::from(out_s[1]),
                Arg::from(gate_s[0]),
                Arg::from(gate_s[1]),
                Arg::from(comp_s[0]),
                Arg::from(comp_s[1]),
            ],
        )
    }
}

struct BuiltinVsaComposeGatedRows;
impl Kernel<VsaComposeGatedRows> for BuiltinVsaComposeGatedRows {
    fn launch(&self, a: VsaComposeGatedRowsArgs<'_>) -> Result<()> {
        let fine_shape = a.fine.shape();
        if fine_shape.len() != 3 || a.members == 0 {
            return Err(Error::new(format!(
                "vsa_compose_gated_rows expects 3D fine rows and members > 0, got {fine_shape:?}, members={}",
                a.members
            )));
        }
        let (total_rows, heads, width) = (fine_shape[0], fine_shape[1], fine_shape[2]);
        let owner_rows = total_rows / a.members;
        let dtype = a.fine.dtype();
        let mut out = Tensor::temporary(&[a.members, a.count, heads, width], dtype);
        if a.count > 0 && heads > 0 && width > 0 {
            let fine_s = a.fine.strides();
            let gate_s = a.gate.strides();
            let comp_s = a.compressed.strides();
            let slots: Vec<i64> = (0..a.members as i64).collect();
            let extent_i64 = |v: usize| Value::Type {
                name: "i64",
                aligned: v.is_multiple_of(16),
            };
            let constants: [Constant; 20] = [
                ("output", ptr(dtype)),
                ("fine", ptr(dtype)),
                ("compressed", ptr(dtype)),
                ("gate", ptr(dtype)),
                ("fine_stride_row", extent(fine_s[0])),
                ("fine_stride_head", extent(fine_s[1])),
                ("gate_stride_row", extent(gate_s[0])),
                ("gate_stride_head", extent(gate_s[1])),
                ("compressed_stride_head", extent(comp_s[0])),
                ("compressed_stride_tile", extent(comp_s[1])),
                ("owner_rows", extent_i64(owner_rows)),
                ("start", extent_i64(a.first)),
                ("count", extent_i64(a.count)),
                ("heads", Value::from(heads)),
                ("tile_rows", Value::from(a.tile_rows)),
                ("width", Value::from(width)),
                ("block_rows", Value::from(VSA_BLOCK_ROWS)),
                ("slots", Value::List(slots)),
                ("num_warps", Value::Integer(4)),
                ("enable_fp_fusion", Value::Bool(false)),
            ];
            let program = compute::module(VSA_COMPOSE_SOURCE, &constants)?;
            compute::launch(
                &program,
                Grid::new([a.count / VSA_BLOCK_ROWS, heads, a.members]),
                &mut [
                    Arg::Write(&mut out),
                    Arg::Read(a.fine),
                    Arg::Read(a.compressed),
                    Arg::Read(a.gate),
                    Arg::from(fine_s[0]),
                    Arg::from(fine_s[1]),
                    Arg::from(gate_s[0]),
                    Arg::from(gate_s[1]),
                    Arg::from(comp_s[0]),
                    Arg::from(comp_s[1]),
                    Arg::from(owner_rows),
                    Arg::from(a.first),
                    Arg::from(a.count),
                ],
            )?;
        }
        *a.out = out;
        Ok(())
    }
}

pub(super) fn register() {
    register::kernel::<DenseAttentionVarlen>("", BuiltinDenseAttentionVarlen);
    register::kernel::<DenseAttention>("", BuiltinDenseAttention);
    register::kernel::<VsaPrepareTiles>("", BuiltinVsaPrepareTiles);
    register::kernel::<VsaScores>("", BuiltinVsaScores);
    register::kernel::<VsaSelectTiles>("", BuiltinVsaSelectTiles);
    register::kernel::<SparseAttention>("", BuiltinSparseAttention);
    register::kernel::<VsaZeroPadding>("", BuiltinVsaZeroPadding);
    register::kernel::<VsaCompressPooled>("", BuiltinVsaCompressPooled);
    register::kernel::<VsaAddGatedTiles>("", BuiltinVsaAddGatedTiles);
    register::kernel::<VsaComposeGatedRows>("", BuiltinVsaComposeGatedRows);
}

#[cfg(all(test, not(target_arch = "wasm32")))]
mod tests {
    use std::cell::RefCell;
    use std::collections::BTreeMap;
    use std::rc::Rc;

    use hlse::abi::{self, Argument};
    use hlse::base::test_objects::{self, Dispatcher};
    use hlse::compute::Properties;
    use hlse::interface::{Interface, output};
    use hlse::objects::{Device, Module, Tensor as TensorApi};
    use hlse::tensor::{DType, Tensor};

    use super::*;

    struct MockSparseHost {
        next_handle: u32,
        tensors: BTreeMap<u32, (Vec<u64>, Vec<u64>, DType)>,
        properties: std::result::Result<Properties, String>,
        launches: Rc<RefCell<usize>>,
    }

    impl MockSparseHost {
        fn new(properties: std::result::Result<Properties, String>) -> (Self, Rc<RefCell<usize>>) {
            let launches = Rc::new(RefCell::new(0));
            (
                Self {
                    next_handle: 10,
                    tensors: BTreeMap::new(),
                    properties,
                    launches: Rc::clone(&launches),
                },
                launches,
            )
        }

        fn insert_raw(&mut self, shape: &[usize], dtype: DType) -> u32 {
            let id = self.next_handle;
            self.next_handle += 1;
            let mut strides = vec![1_u64; shape.len()];
            for i in (0..shape.len().saturating_sub(1)).rev() {
                strides[i] = strides[i + 1] * shape[i + 1] as u64;
            }
            let shape_u64: Vec<u64> = shape.iter().map(|&d| d as u64).collect();
            self.tensors.insert(id, (shape_u64, strides, dtype));
            id
        }

        fn insert(&mut self, shape: &[usize], dtype: DType) -> Tensor {
            Tensor::from_handle_raw(self.insert_raw(shape, dtype))
        }
    }

    impl Dispatcher for MockSparseHost {
        fn call(
            &mut self,
            handle: u32,
            interface: &str,
            method: u32,
            input: &[u8],
        ) -> Result<Vec<u8>> {
            let idx = method as usize;
            match interface {
                "Tensor" => match <dyn TensorApi as Interface>::METHODS.get(idx).copied() {
                    Some("shape") => output(&self.tensors[&handle].0),
                    Some("strides") => output(&self.tensors[&handle].1),
                    Some("dtype") => output(&abi::dtype_code(self.tensors[&handle].2)),
                    Some("release") => output(&()),
                    other => Err(Error::new(format!("unexpected Tensor method {other:?}"))),
                },
                "Device" => match <dyn Device as Interface>::METHODS.get(idx).copied() {
                    Some("properties") => match &self.properties {
                        Ok(props) => output(props),
                        Err(message) => Err(Error::new(message.clone())),
                    },
                    Some("tensor_temporary") => {
                        let (shape, dtype_code): (Vec<u64>, u32) = abi::decode(input)?;
                        let dtype = abi::dtype_of(dtype_code)
                            .ok_or_else(|| Error::new("invalid dtype code"))?;
                        let usize_shape: Vec<usize> = shape.iter().map(|&d| d as usize).collect();
                        let id = self.insert_raw(&usize_shape, dtype);
                        output(&id)
                    }
                    Some("compile_module") => output(&100_u32),
                    other => Err(Error::new(format!("unexpected Device method {other:?}"))),
                },
                "Module" => match <dyn Module as Interface>::METHODS.get(idx).copied() {
                    Some("launch") => {
                        let (_grid, _args): ([u64; 3], Vec<Argument>) = abi::decode(input)?;
                        *self.launches.borrow_mut() += 1;
                        output(&())
                    }
                    other => Err(Error::new(format!("unexpected Module method {other:?}"))),
                },
                other => Err(Error::new(format!("unexpected interface {other}"))),
            }
        }

        fn startup(&mut self, interface: &str) -> Result<u32> {
            match interface {
                "Device" => Ok(1),
                other => Err(Error::new(format!("unexpected startup {other}"))),
            }
        }
    }

    fn run_sparse(properties: std::result::Result<Properties, String>) -> (Result<()>, usize) {
        let (mut mock, launches) = MockSparseHost::new(properties);
        let query = mock.insert(&[64, 4, 128], DType::Bf16);
        let key = mock.insert(&[64, 4, 128], DType::Bf16);
        let value = mock.insert(&[64, 4, 128], DType::Bf16);
        let indices = mock.insert(&[4, 1, 1], DType::U32);
        let counts = mock.insert(&[4, 1], DType::U32);
        let sizes = mock.insert(&[1], DType::I32);
        let mut out = Tensor::unbound();
        let (_, result) = test_objects::scope(Box::new(mock), || {
            let res = BuiltinSparseAttention.launch(SparseAttentionArgs {
                query: &query,
                key: &key,
                value: &value,
                indices: &indices,
                counts: &counts,
                sizes: &sizes,
                max_keys: 64,
                tile_rows: 64,
                dtype: abi::dtype_code(DType::Bf16) as usize,
                out: &mut out,
            });
            if res.is_ok() {
                assert!(out.is_bound());
                assert_eq!(out.shape(), vec![64, 4, 128]);
            }
            res
        });
        let count = *launches.borrow();
        (result, count)
    }

    #[test]
    fn sparse_attention_checks_sm100_when_gpu_properties_exist_and_allows_meta_profile() {
        let (sm100_res, sm100_launches) = run_sparse(Ok(Properties {
            capability: (10, 0),
            multiprocessors: 148,
            memory_bandwidth: 0,
            bf16_throughput: None,
            nvfp4_throughput: None,
        }));
        assert!(sm100_res.is_ok(), "SM100 should succeed: {sm100_res:?}");
        assert_eq!(sm100_launches, 1);

        let (sm103_res, sm103_launches) = run_sparse(Ok(Properties {
            capability: (10, 3),
            multiprocessors: 160,
            memory_bandwidth: 0,
            bf16_throughput: None,
            nvfp4_throughput: None,
        }));
        assert!(sm103_res.is_ok(), "SM103 should succeed: {sm103_res:?}");
        assert_eq!(sm103_launches, 1);

        let (sm110_res, sm110_launches) = run_sparse(Ok(Properties {
            capability: (11, 0),
            multiprocessors: 160,
            memory_bandwidth: 0,
            bf16_throughput: None,
            nvfp4_throughput: None,
        }));
        assert!(sm110_res.is_ok(), "SM110+ should succeed: {sm110_res:?}");
        assert_eq!(sm110_launches, 1);

        let (sm90_res, sm90_launches) = run_sparse(Ok(Properties {
            capability: (9, 0),
            multiprocessors: 132,
            memory_bandwidth: 0,
            bf16_throughput: None,
            nvfp4_throughput: None,
        }));
        let err = sm90_res.unwrap_err().to_string();
        assert!(err.contains("requires SM100"), "unexpected error: {err}");
        assert_eq!(sm90_launches, 0);

        let (meta_res, meta_launches) = run_sparse(Err("no GPU visible".to_owned()));
        assert!(
            meta_res.is_ok(),
            "pure-CPU meta-device profile should succeed: {meta_res:?}"
        );
        assert_eq!(meta_launches, 1);
    }
}
