//! Core transformer and causal-LM built-in kernels compiled into `uniserve-builtins`.

use layers::ops::{
    ActAndMul, ActAndMulArgs, Add, AddArgs, AddRmsNorm, AddRmsNormArgs, Cat, CatArgs, Contiguous,
    ContiguousArgs, Embedding, EmbeddingArgs, GatedRmsNorm, GatedRmsNormArgs, Gemm, GemmArgs,
    IndexSelect, IndexSelectArgs, InvFreq, InvFreqArgs, Mxfp8Gemm, Mxfp8GemmArgs, PagedAttention,
    PagedAttentionArgs, QkNormRope, QkNormRopeArgs, RmsNorm, RmsNormArgs, Rotary, RotaryArgs,
    Sample, SampleArgs, SiluAndMul, SiluAndMulArgs, VocabUnpad, VocabUnpadArgs, activation,
};
use uniserve::compute::{Arg, Constant, File, Grid, Source, Value};
use uniserve::kernel::Kernel;
use uniserve::tensor::{DType, Tensor};
use uniserve::{Error, Result, base, compute, register};

use crate::triton::{
    F32_ARG, I32_ARG, I64_ARG, U32_ARG, U64_ARG, cols, extent, launch_copy_strided, launch_gemm,
    numel, ptr, ptr_unaligned, row_stride, row_tile, row_warps, rows,
};

const SCALED_ADD_SOURCE: Source = Source::Triton {
    files: &[File {
        path: "scaled_add.py",
        text: include_str!("../../../crates/kernels/src/element/residual/scaled_add.py"),
    }],
    module: "scaled_add",
    kernel: "_scaled_add_kernel",
};

const EMBEDDING_SOURCE: Source = Source::Triton {
    files: &[File {
        path: "embedding.py",
        text: include_str!("../../../crates/kernels/src/linear/embedding/embedding.py"),
    }],
    module: "embedding",
    kernel: "_embedding_kernel",
};

const RMS_NORM_SOURCE: Source = Source::Triton {
    files: &[File {
        path: "rms_norm.py",
        text: include_str!("../../../crates/kernels/src/element/norm/rms_norm.py"),
    }],
    module: "rms_norm",
    kernel: "_rms_norm_kernel",
};

const ADD_RMS_NORM_SOURCE: Source = Source::Triton {
    files: &[File {
        path: "add_rms_norm.py",
        text: include_str!("../../../crates/kernels/src/element/norm/add_rms_norm.py"),
    }],
    module: "add_rms_norm",
    kernel: "_add_rms_norm_kernel",
};

const ACT_AND_MUL_SOURCE: Source = Source::Triton {
    files: &[File {
        path: "act_and_mul.py",
        text: include_str!("../../../crates/kernels/src/element/activation/act_and_mul.py"),
    }],
    module: "act_and_mul",
    kernel: "_act_and_mul_kernel",
};

const GATED_RMS_NORM_SOURCE: Source = Source::Triton {
    files: &[File {
        path: "gated_rms_norm.py",
        text: include_str!("../../../crates/kernels/src/element/norm/gated_rms_norm.py"),
    }],
    module: "gated_rms_norm",
    kernel: "_gated_rms_norm_kernel",
};

const ROTARY_FACTORS_SOURCE: Source = Source::Triton {
    files: &[File {
        path: "rotary_factors.py",
        text: include_str!("../../../crates/kernels/src/sequence/rope/rotary_factors.py"),
    }],
    module: "rotary_factors",
    kernel: "_rotary_factors_kernel",
};

const QK_NORM_ROPE_FILES: &[File] = &[File {
    path: "qk_norm_rope.py",
    text: include_str!("../../../crates/kernels/src/sequence/rope/qk_norm_rope.py"),
}];

const QK_NORM_ROPE_SOURCE: Source = Source::Triton {
    files: QK_NORM_ROPE_FILES,
    module: "qk_norm_rope",
    kernel: "_qk_norm_rope_kernel",
};

const QK_NORM_ROPE_NARROWED_SOURCE: Source = Source::Triton {
    files: QK_NORM_ROPE_FILES,
    module: "qk_norm_rope",
    kernel: "_qk_norm_rope_narrowed_kernel",
};

const LOGITS_GATHER_SOURCE: Source = Source::Triton {
    files: &[File {
        path: "logits_gather.py",
        text: include_str!("../../../crates/kernels/src/linear/logits/logits_gather.py"),
    }],
    module: "logits_gather",
    kernel: "_logits_gather_kernel",
};

const VOCAB_UNPAD_SOURCE: Source = Source::Triton {
    files: &[File {
        path: "vocab_unpad.py",
        text: include_str!("../../../crates/kernels/src/linear/logits/vocab_unpad.py"),
    }],
    module: "vocab_unpad",
    kernel: "_vocab_unpad_kernel",
};

const ARGMAX_SOURCE: Source = Source::Triton {
    files: &[File {
        path: "argmax.py",
        text: include_str!("../../../crates/kernels/src/linear/sampler/argmax.py"),
    }],
    module: "argmax",
    kernel: "_argmax_kernel",
};

const MXFP8_GEMM_SOURCE: Source = Source::Cuda {
    files: &[
        File {
            path: "build.py",
            text: include_str!("../../../crates/kernels/src/linear/mxfp8/build.py"),
        },
        File {
            path: "mxfp8_gemm.cu",
            text: include_str!("../../../crates/kernels/src/linear/mxfp8/mxfp8_gemm.cu"),
        },
    ],
    module: "build",
};

fn launch_act_and_mul(
    gate: &Tensor,
    value: &Tensor,
    out: &mut Tensor,
    activation_name: &'static str,
    stepwise: bool,
) -> Result<()> {
    const PACKED_BLOCK: usize = 4096;
    let out_shape = out.shape();
    let num_rows = rows(&out_shape);
    let width = cols(&out_shape);
    let elements = num_rows * width;
    if elements == 0 {
        return Ok(());
    }
    let gate_stride = row_stride(gate);
    let value_stride = row_stride(value);
    let widest = elements.max(num_rows.saturating_mul(gate_stride.max(value_stride)));
    let wide = widest >= (1usize << 31);
    let word = |v: usize| Value::Type {
        name: if wide { "i64" } else { "i32" },
        aligned: v.is_multiple_of(16),
    };
    let dtype = out.dtype();
    let constants: [Constant; 13] = [
        ("gate_ptr", ptr_unaligned(dtype)),
        ("value_ptr", ptr_unaligned(dtype)),
        ("out_ptr", ptr_unaligned(dtype)),
        ("elements", word(elements)),
        ("gate_row_stride", word(gate_stride)),
        ("value_row_stride", word(value_stride)),
        ("n_cols", Value::from(width)),
        ("ACTIVATION", Value::Text(activation_name)),
        ("BLOCK", Value::from(PACKED_BLOCK)),
        ("WIDE", Value::Bool(wide)),
        ("PDL", Value::Bool(false)),
        ("stepwise", Value::Bool(stepwise)),
        ("num_warps", Value::Integer(8)),
    ];
    let program = compute::module(ACT_AND_MUL_SOURCE, &constants)?;
    compute::launch(
        &program,
        Grid::linear(elements.div_ceil(PACKED_BLOCK)),
        &mut [
            Arg::Read(gate),
            Arg::Read(value),
            Arg::Write(out),
            Arg::Integer(elements),
            Arg::Integer(gate_stride),
            Arg::Integer(value_stride),
        ],
    )
}

struct BuiltinAdd;
impl Kernel<Add> for BuiltinAdd {
    fn launch(&self, a: AddArgs<'_>) -> Result<()> {
        const BLOCK: usize = 1024;
        let count = numel(&a.into.shape());
        if count == 0 {
            return Ok(());
        }
        let constants: [Constant; 7] = [
            ("target_ptr", ptr_unaligned(a.into.dtype())),
            ("source_ptr", ptr_unaligned(a.x.dtype())),
            ("alpha", F32_ARG),
            ("beta", F32_ARG),
            ("elements", I64_ARG),
            ("BLOCK", Value::from(BLOCK)),
            ("num_warps", Value::Integer(8)),
        ];
        let program = compute::module(SCALED_ADD_SOURCE, &constants)?;
        compute::launch(
            &program,
            Grid::linear(count.div_ceil(BLOCK)),
            &mut [
                Arg::Write(a.into),
                Arg::Read(a.x),
                Arg::Float(1.0),
                Arg::Float(1.0),
                Arg::Integer(count),
            ],
        )
    }
}

struct BuiltinCat;
impl Kernel<Cat> for BuiltinCat {
    fn launch(&self, a: CatArgs<'_>) -> Result<()> {
        let left_width = a.left.width();
        let right_width = a.right.width();
        let out_shape = a.out.shape();
        let rank = out_shape.len();
        if rank == 0 {
            return Err(Error::new("cat requires at least 1 axis"));
        }
        let left_slice = a.out.narrow(rank - 1, 0, left_width)?;
        base::copy(left_slice.handle(), a.left.handle())?;
        let right_slice = a.out.narrow(rank - 1, left_width, right_width)?;
        base::copy(right_slice.handle(), a.right.handle())
    }
}

struct BuiltinEmbedding;
impl Kernel<Embedding> for BuiltinEmbedding {
    fn launch(&self, a: EmbeddingArgs<'_>) -> Result<()> {
        let _ = base::device_step_tensors("embedding", &[a.table.handle() as u64])?;

        const BLOCK: usize = 16;
        const TILE: usize = 256;
        let tokens = a.ids.len();
        let table_shape = a.table.shape();
        if table_shape.len() != 2 {
            return Err(Error::new(format!(
                "embedding table expects 2D [vocab, hidden], got {table_shape:?}"
            )));
        }
        let (vocab_rows, hidden) = (table_shape[0], table_shape[1]);
        if tokens == 0 || hidden == 0 {
            return Ok(());
        }
        let constants: [Constant; 11] = [
            ("ids_ptr", ptr_unaligned(a.ids.dtype())),
            ("weight_ptr", ptr_unaligned(a.table.dtype())),
            ("out_ptr", ptr_unaligned(a.out.dtype())),
            ("tokens", I64_ARG),
            ("hidden", I64_ARG),
            ("first", I64_ARG),
            ("rows", I64_ARG),
            ("BLOCK", Value::from(BLOCK)),
            ("TILE", Value::from(TILE)),
            ("PDL", Value::Bool(false)),
            ("num_warps", Value::Integer(4)),
        ];
        let program = compute::module(EMBEDDING_SOURCE, &constants)?;
        compute::launch(
            &program,
            Grid::linear(tokens.div_ceil(BLOCK)),
            &mut [
                Arg::Read(a.ids),
                Arg::Read(a.table),
                Arg::Write(a.out),
                Arg::Integer(tokens),
                Arg::Integer(hidden),
                Arg::Integer(a.first),
                Arg::Integer(vocab_rows),
            ],
        )
    }
}

struct BuiltinGemm;
impl Kernel<Gemm> for BuiltinGemm {
    fn launch(&self, a: GemmArgs<'_>) -> Result<()> {
        let handled = base::device_step_tensors(
            "gemm",
            &[
                a.x.handle() as u64,
                a.weight.handle() as u64,
                a.out.handle() as u64,
            ],
        )?;
        if !handled.is_empty() {
            return Ok(());
        }
        launch_gemm(a.x, a.weight, None, a.out, false, 1.0)
    }
}

struct BuiltinMxfp8Gemm;
impl Kernel<Mxfp8Gemm> for BuiltinMxfp8Gemm {
    fn launch(&self, a: Mxfp8GemmArgs<'_>) -> Result<()> {
        let m = rows(&a.codes.shape());
        let n = a.out.width();
        let k = a.codes.width();
        if m == 0 || n == 0 || k == 0 {
            return Ok(());
        }
        let constants: [Constant; 2] = [
            ("GROUPS", Value::from(a.groups)),
            ("OUT_DTYPE", Value::Text(a.out.dtype().name())),
        ];
        let program = compute::module(MXFP8_GEMM_SOURCE, &constants)?;
        compute::launch(
            &program,
            Grid::linear(1),
            &mut [
                Arg::Read(a.codes),
                Arg::Read(a.a_scale),
                Arg::Read(a.weight),
                Arg::Read(a.w_scale),
                Arg::Write(a.out),
                Arg::Integer(m),
                Arg::Integer(n),
                Arg::Integer(k),
                Arg::Integer(a.groups),
            ],
        )
    }
}

struct BuiltinIndexSelect;
impl Kernel<IndexSelect> for BuiltinIndexSelect {
    fn launch(&self, a: IndexSelectArgs<'_>) -> Result<()> {
        const BLOCK: usize = 1024;
        let count = a.indices.len();
        let width = a.x.width();
        if count == 0 || width == 0 {
            return Ok(());
        }
        let constants: [Constant; 8] = [
            ("hidden_ptr", ptr_unaligned(a.x.dtype())),
            ("rows_ptr", ptr_unaligned(a.indices.dtype())),
            ("out_ptr", ptr_unaligned(a.out.dtype())),
            ("count", I64_ARG),
            ("columns", I32_ARG),
            ("BLOCK", Value::from(BLOCK)),
            ("PDL", Value::Bool(false)),
            ("num_warps", Value::Integer(4)),
        ];
        let program = compute::module(LOGITS_GATHER_SOURCE, &constants)?;
        compute::launch(
            &program,
            Grid::linear((count * width).div_ceil(BLOCK)),
            &mut [
                Arg::Read(a.x),
                Arg::Read(a.indices),
                Arg::Write(a.out),
                Arg::Integer(count),
                Arg::Integer(width),
            ],
        )
    }
}

struct BuiltinSample;
impl Kernel<Sample> for BuiltinSample {
    fn launch(&self, a: SampleArgs<'_>) -> Result<()> {
        let handled = base::device_step_tensors(
            "sample",
            &[
                a.logits.handle() as u64,
                a.sampling.handle() as u64,
                a.tokens.handle() as u64,
            ],
        )?;
        if !handled.is_empty() {
            return Ok(());
        }
        let num_rows = a.logits.len();
        let vocab = a.logits.width();
        if num_rows == 0 || vocab == 0 {
            return Ok(());
        }
        const BLOCK: usize = 1024;
        let warps = if vocab.max(1).next_power_of_two().min(4096) >= 2048 {
            8
        } else {
            4
        };
        let constants: [Constant; 7] = [
            ("values_ptr", ptr_unaligned(a.logits.dtype())),
            ("out_ptr", ptr_unaligned(a.tokens.dtype())),
            ("rows", I64_ARG),
            ("WIDTH", Value::from(vocab)),
            ("BLOCK", Value::from(BLOCK)),
            ("PDL", Value::Bool(false)),
            ("num_warps", Value::Integer(warps)),
        ];
        let program = compute::module(ARGMAX_SOURCE, &constants)?;
        compute::launch(
            &program,
            Grid::linear(num_rows),
            &mut [
                Arg::Read(a.logits),
                Arg::Write(a.tokens),
                Arg::Integer(num_rows),
            ],
        )
    }
}

struct BuiltinRmsNorm;
impl Kernel<RmsNorm> for BuiltinRmsNorm {
    fn launch(&self, a: RmsNormArgs<'_>) -> Result<()> {
        let shape = a.x.shape();
        let num_rows = rows(&shape);
        let columns = cols(&shape);
        if num_rows == 0 || columns == 0 {
            return Ok(());
        }
        let groups = rows(&a.weight.shape()).max(1);
        let tile = row_tile(columns);
        let constants: [Constant; 10] = [
            ("x_ptr", ptr(a.x.dtype())),
            ("w_ptr", ptr(a.weight.dtype())),
            ("y_ptr", ptr(a.out.dtype())),
            ("columns", extent(columns)),
            ("eps", F32_ARG),
            ("BLOCK", Value::from(tile)),
            ("PDL", Value::Bool(false)),
            ("CENTRED", Value::Bool(a.centred)),
            ("GROUPS", Value::from(groups)),
            ("num_warps", Value::Integer(row_warps(tile))),
        ];
        let program = compute::module(RMS_NORM_SOURCE, &constants)?;
        compute::launch(
            &program,
            Grid::linear(num_rows),
            &mut [
                Arg::Read(a.x),
                Arg::Read(a.weight),
                Arg::Write(a.out),
                Arg::Integer(columns),
                Arg::Float(a.eps),
            ],
        )
    }
}

struct BuiltinAddRmsNorm;
impl Kernel<AddRmsNorm> for BuiltinAddRmsNorm {
    fn launch(&self, a: AddRmsNormArgs<'_>) -> Result<()> {
        let shape = a.x.shape();
        let num_rows = rows(&shape);
        let columns = cols(&shape);
        if num_rows == 0 || columns == 0 {
            return Ok(());
        }
        let tile = row_tile(columns);
        let mut residual_out = a.residual.like();
        let constants: [Constant; 11] = [
            ("x_ptr", ptr(a.x.dtype())),
            ("r_ptr", ptr(a.residual.dtype())),
            ("w_ptr", ptr(a.weight.dtype())),
            ("y_ptr", ptr(a.out.dtype())),
            ("c_ptr", ptr(residual_out.dtype())),
            ("columns", extent(columns)),
            ("eps", F32_ARG),
            ("BLOCK", Value::from(tile)),
            ("PDL", Value::Bool(false)),
            ("CENTRED", Value::Bool(a.centred)),
            ("num_warps", Value::Integer(row_warps(tile))),
        ];
        let program = compute::module(ADD_RMS_NORM_SOURCE, &constants)?;
        compute::launch(
            &program,
            Grid::linear(num_rows),
            &mut [
                Arg::Read(a.x),
                Arg::Read(a.residual),
                Arg::Read(a.weight),
                Arg::Write(a.out),
                Arg::Write(&mut residual_out),
                Arg::Integer(columns),
                Arg::Float(a.eps),
            ],
        )?;
        base::copy(a.residual.handle(), residual_out.handle())
    }
}

struct BuiltinSiluAndMul;
impl Kernel<SiluAndMul> for BuiltinSiluAndMul {
    fn launch(&self, a: SiluAndMulArgs<'_>) -> Result<()> {
        launch_act_and_mul(a.gate, a.up, a.out, "silu", false)
    }
}

struct BuiltinInvFreq;
impl Kernel<InvFreq> for BuiltinInvFreq {
    fn launch(&self, a: InvFreqArgs<'_>) -> Result<()> {
        let pairs = a.dim / 2;
        let mut values = Vec::with_capacity(pairs);
        let theta = f64::from(a.theta);
        let dim = a.dim as f64;
        for i in 0..pairs {
            let exp = (2 * i) as f64 / dim;
            values.push((1.0 / theta.powf(exp)) as f32);
        }
        let host = Tensor::host(&values, &[pairs])?;
        let device = Tensor::new(&[pairs], DType::F32);
        base::copy(device.handle(), host.handle())?;
        *a.out = device;
        Ok(())
    }
}

struct BuiltinRotary;
impl Kernel<Rotary> for BuiltinRotary {
    fn launch(&self, a: RotaryArgs<'_>) -> Result<()> {
        const BLOCK: usize = 256;
        let tokens = a.positions.len();
        let pairs = a.inv_freq.len();
        let total = tokens * pairs;
        if total == 0 {
            return Ok(());
        }
        let constants: [Constant; 14] = [
            ("positions", ptr_unaligned(a.positions.dtype())),
            ("frequencies", ptr_unaligned(a.inv_freq.dtype())),
            ("cosine", ptr_unaligned(a.cos.dtype())),
            ("sine", ptr_unaligned(a.sin.dtype())),
            ("total", U64_ARG),
            ("columns", U32_ARG),
            ("scale", F32_ARG),
            ("AXES", Value::Integer(1)),
            ("HALVES", Value::List(vec![0])),
            ("CUTS", Value::List(vec![0])),
            ("INTERLEAVED", Value::Bool(false)),
            ("BLOCK", Value::from(BLOCK)),
            ("PDL", Value::Bool(false)),
            ("num_warps", Value::Integer(4)),
        ];
        let program = compute::module(ROTARY_FACTORS_SOURCE, &constants)?;
        compute::launch(
            &program,
            Grid::linear(total.div_ceil(BLOCK)),
            &mut [
                Arg::Read(a.positions),
                Arg::Read(a.inv_freq),
                Arg::Write(a.cos),
                Arg::Write(a.sin),
                Arg::Integer(total),
                Arg::Integer(pairs),
                Arg::Float(1.0),
            ],
        )
    }
}

struct BuiltinQkNormRope;
impl Kernel<QkNormRope> for BuiltinQkNormRope {
    fn launch(&self, a: QkNormRopeArgs<'_>) -> Result<()> {
        const QK_NORM_ROWS: usize = 16;
        let q_shape = a.query.shape();
        let k_shape = a.key.shape();
        if q_shape.len() != 3 || k_shape.len() != 3 {
            return Err(Error::new(format!(
                "qk_norm_rope expects 3D [tokens, heads, head_dim], got {q_shape:?} and {k_shape:?}"
            )));
        }
        let (tokens, q_heads, head_dim) = (q_shape[0], q_shape[1], q_shape[2]);
        let k_heads = k_shape[1];
        let pairs = a.cos.width();
        let rotated = 2 * pairs;
        if tokens == 0 {
            return Ok(());
        }
        if rotated == 0 || rotated > head_dim {
            return Err(Error::new(format!(
                "qk_norm_rope: rotated width {rotated} does not fit head_dim {head_dim}"
            )));
        }
        let narrowed = rotated != head_dim;
        let mut q_out = a.query.like();
        let mut k_out = a.key.like();

        let mut constants: Vec<Constant> = vec![
            ("query_ptr", ptr_unaligned(a.query.dtype())),
            ("key_ptr", ptr_unaligned(a.key.dtype())),
            ("q_weight_ptr", ptr_unaligned(a.query_weight.dtype())),
            ("k_weight_ptr", ptr_unaligned(a.key_weight.dtype())),
            ("cosine_ptr", ptr_unaligned(a.cos.dtype())),
            ("sine_ptr", ptr_unaligned(a.sin.dtype())),
            ("q_out_ptr", ptr_unaligned(q_out.dtype())),
            ("k_out_ptr", ptr_unaligned(k_out.dtype())),
            ("tokens", I64_ARG),
            ("epsilon", F32_ARG),
        ];
        if narrowed {
            constants.push(("rotated", U32_ARG));
        }
        constants.extend([
            ("Q_HEADS", Value::from(q_heads)),
            ("K_HEADS", Value::from(k_heads)),
            ("DIM", Value::from(head_dim)),
            ("ROTATED", Value::from(rotated)),
            ("PAIRS", Value::from((rotated / 2).next_power_of_two())),
            ("ROWS", Value::from(QK_NORM_ROWS)),
            ("INTERLEAVED", Value::Bool(false)),
            ("AFFINE", Value::Bool(true)),
            ("CENTRED", Value::Bool(a.centred)),
            ("PDL", Value::Bool(false)),
            ("num_warps", Value::Integer(4)),
        ]);
        let source = if narrowed {
            QK_NORM_ROPE_NARROWED_SOURCE
        } else {
            QK_NORM_ROPE_SOURCE
        };
        let program = compute::module(source, &constants)?;
        let programs =
            (tokens * q_heads).div_ceil(QK_NORM_ROWS) + (tokens * k_heads).div_ceil(QK_NORM_ROWS);
        let mut arguments = vec![
            Arg::Read(a.query),
            Arg::Read(a.key),
            Arg::Read(a.query_weight),
            Arg::Read(a.key_weight),
            Arg::Read(a.cos),
            Arg::Read(a.sin),
            Arg::Write(&mut q_out),
            Arg::Write(&mut k_out),
            Arg::Integer(tokens),
            Arg::Float(a.eps),
        ];
        if narrowed {
            arguments.push(Arg::Integer(rotated));
        }
        compute::launch(&program, Grid::linear(programs), &mut arguments)?;
        base::copy(a.query.handle(), q_out.handle())?;
        base::copy(a.key.handle(), k_out.handle())
    }
}

struct BuiltinPagedAttention;
impl Kernel<PagedAttention> for BuiltinPagedAttention {
    fn launch(&self, a: PagedAttentionArgs<'_>) -> Result<()> {
        let handled = base::device_step_tensors(
            "paged_attention",
            &[
                a.query.handle() as u64,
                a.key.handle() as u64,
                a.value.handle() as u64,
                a.past.handle() as u64,
                a.present.handle() as u64,
                a.layer as u64,
                u64::from(a.scale.to_bits()),
                a.max_kv_len as u64,
                a.out.handle() as u64,
            ],
        )?;
        if handled.is_empty() && base::device_kind() != "meta" {
            return Err(Error::new(
                "paged_attention requires an active paged-KV step context",
            ));
        }
        Ok(())
    }
}

struct BuiltinVocabUnpad;
impl Kernel<VocabUnpad> for BuiltinVocabUnpad {
    fn launch(&self, a: VocabUnpadArgs<'_>) -> Result<()> {
        let _ = base::device_step_tensors("vocab_unpad", &[a.vocabulary as u64])?;
        let num_rows = a.projected.len();
        let padded = a.projected.width();
        if num_rows == 0 || a.vocabulary == 0 {
            return Ok(());
        }
        const BLOCK: usize = 1024;
        let constants: [Constant; 9] = [
            ("gathered_ptr", ptr_unaligned(a.projected.dtype())),
            ("out_ptr", ptr_unaligned(a.out.dtype())),
            ("rows", I64_ARG),
            ("padded", I32_ARG),
            ("vocabulary", I32_ARG),
            ("ranks", I32_ARG),
            ("BLOCK", Value::from(BLOCK)),
            ("PDL", Value::Bool(false)),
            ("num_warps", Value::Integer(4)),
        ];
        let program = compute::module(VOCAB_UNPAD_SOURCE, &constants)?;
        compute::launch(
            &program,
            Grid::linear((num_rows * a.vocabulary).div_ceil(BLOCK)),
            &mut [
                Arg::Read(a.projected),
                Arg::Write(a.out),
                Arg::Integer(num_rows),
                Arg::Integer(padded),
                Arg::Integer(a.vocabulary),
                Arg::Integer(a.ranks),
            ],
        )
    }
}

struct BuiltinContiguous;
impl Kernel<Contiguous> for BuiltinContiguous {
    fn launch(&self, a: ContiguousArgs<'_>) -> Result<()> {
        let shape = a.x.shape();
        let mut out = Tensor::temporary(&shape, a.x.dtype());
        launch_copy_strided(a.x, &mut out)?;
        *a.out = out;
        Ok(())
    }
}

struct BuiltinActAndMul;
impl Kernel<ActAndMul> for BuiltinActAndMul {
    fn launch(&self, a: ActAndMulArgs<'_>) -> Result<()> {
        let shape = a.gate.shape();
        let mut out = Tensor::temporary(&shape, a.gate.dtype());
        let name = match a.activation {
            activation::SILU => "silu",
            activation::GELU => "gelu",
            activation::GELU_TANH => "gelu_tanh",
            activation::SIGMOID => "sigmoid",
            other => {
                return Err(Error::new(format!("unknown activation code {other}")));
            }
        };
        launch_act_and_mul(a.gate, a.value, &mut out, name, a.stepwise != 0)?;
        *a.out = out;
        Ok(())
    }
}

struct BuiltinGatedRmsNorm;
impl Kernel<GatedRmsNorm> for BuiltinGatedRmsNorm {
    fn launch(&self, a: GatedRmsNormArgs<'_>) -> Result<()> {
        let shape = a.x.shape();
        let num_rows = rows(&shape);
        let columns = cols(&shape);
        if num_rows == 0 || columns == 0 {
            return Ok(());
        }
        let tile = row_tile(columns);
        let constants: [Constant; 9] = [
            ("x_ptr", ptr(a.x.dtype())),
            ("gate_ptr", ptr(a.gate.dtype())),
            ("w_ptr", ptr(a.weight.dtype())),
            ("y_ptr", ptr(a.out.dtype())),
            ("columns", extent(columns)),
            ("eps", F32_ARG),
            ("BLOCK", Value::from(tile)),
            ("SIGMOID", Value::Bool(a.sigmoid)),
            ("num_warps", Value::Integer(row_warps(tile))),
        ];
        let program = compute::module(GATED_RMS_NORM_SOURCE, &constants)?;
        compute::launch(
            &program,
            Grid::linear(num_rows),
            &mut [
                Arg::Read(a.x),
                Arg::Read(a.gate),
                Arg::Read(a.weight),
                Arg::Write(a.out),
                Arg::Integer(columns),
                Arg::Float(a.eps),
            ],
        )
    }
}

pub(crate) fn register() {
    register::kernel::<Add>("", BuiltinAdd);
    register::kernel::<Cat>("", BuiltinCat);
    register::kernel::<Embedding>("", BuiltinEmbedding);
    register::kernel::<Gemm>("", BuiltinGemm);
    register::kernel::<Mxfp8Gemm>("", BuiltinMxfp8Gemm);
    register::kernel::<IndexSelect>("", BuiltinIndexSelect);
    register::kernel::<Sample>("", BuiltinSample);
    register::kernel::<RmsNorm>("", BuiltinRmsNorm);
    register::kernel::<AddRmsNorm>("", BuiltinAddRmsNorm);
    register::kernel::<SiluAndMul>("", BuiltinSiluAndMul);
    register::kernel::<InvFreq>("", BuiltinInvFreq);
    register::kernel::<Rotary>("", BuiltinRotary);
    register::kernel::<QkNormRope>("", BuiltinQkNormRope);
    register::kernel::<PagedAttention>("", BuiltinPagedAttention);
    register::kernel::<VocabUnpad>("", BuiltinVocabUnpad);
    register::kernel::<Contiguous>("", BuiltinContiguous);
    register::kernel::<ActAndMul>("", BuiltinActAndMul);
    register::kernel::<GatedRmsNorm>("", BuiltinGatedRmsNorm);
}
