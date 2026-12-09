//! Elementwise activations, concatenation, row gathers, embeddings, vocabulary unpadding, and
//! contiguous copy kernels.

use hlse::compute::{Arg, Constant, Grid, Source, Value};
use hlse::kernel::Kernel;
use hlse::tensor::{DType, Tensor};
use hlse::{Error, Result, base, compute, register};
use layers::ops::{
    ActAndMul, ActAndMulArgs, Add, AddArgs, Cat, CatArgs, Contiguous, ContiguousArgs, Embedding,
    EmbeddingArgs, IndexSelect, IndexSelectArgs, SiluAndMul, SiluAndMulArgs, VocabUnpad,
    VocabUnpadArgs,
};

use crate::triton::{
    I32_ARG, I64_ARG, activation_name, capability_at_least, cols, copy, launch_scaled_add,
    ptr_unaligned, row_major, row_stride, rows,
};

const EMBEDDING_SOURCE: Source = Source::Triton {
    files: &[hlse::kernel_file!(
        "embedding.py",
        "linear/embedding/embedding.py"
    )],
    module: "embedding",
    kernel: "_embedding_kernel",
};

const ACT_AND_MUL_SOURCE: Source = Source::Triton {
    files: &[hlse::kernel_file!(
        "act_and_mul.py",
        "element/activation/act_and_mul.py"
    )],
    module: "act_and_mul",
    kernel: "_act_and_mul_kernel",
};

const LOGITS_GATHER_SOURCE: Source = Source::Triton {
    files: &[hlse::kernel_file!(
        "logits_gather.py",
        "linear/logits/logits_gather.py"
    )],
    module: "logits_gather",
    kernel: "_logits_gather_kernel",
};

const VOCAB_UNPAD_CUDA_SOURCE: Source = Source::Cuda {
    files: &[
        hlse::kernel_file!("vocab_unpad_cuda.cu", "linear/logits/vocab_unpad_cuda.cu"),
        hlse::kernel_file!("vocab_unpad_build.py", "linear/logits/vocab_unpad_build.py"),
    ],
    module: "vocab_unpad_build",
};

const ACT_CUDA_SOURCE: Source = Source::Cuda {
    files: &[
        hlse::kernel_file!("act_cuda.cu", "element/activation/act_cuda.cu"),
        hlse::kernel_file!("act_build.py", "element/activation/act_build.py"),
    ],
    module: "act_build",
};

const CAT_CUDA_SOURCE: Source = Source::Cuda {
    files: &[
        hlse::kernel_file!("cat_cuda.cu", "element/cat_cuda.cu"),
        hlse::kernel_file!("cat_build.py", "element/cat_build.py"),
    ],
    module: "cat_build",
};

pub(crate) const ROW_GATHER_CUDA_SOURCE: Source = Source::Cuda {
    files: &[
        hlse::kernel_file!("row_gather_cuda.cu", "element/row_gather_cuda.cu"),
        hlse::kernel_file!("row_gather_build.py", "element/row_gather_build.py"),
    ],
    module: "row_gather_build",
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
    let gated = activation_name != "relu2";
    let gate_stride = row_stride(gate);
    let value_stride = if gated { row_stride(value) } else { 0 };
    let widest = elements.max(num_rows.saturating_mul(gate_stride.max(value_stride)));
    let wide = widest >= (1usize << 31);
    let word = |v: usize| Value::Type {
        name: if wide { "i64" } else { "i32" },
        aligned: v.is_multiple_of(16),
    };
    let dtype = out.dtype();
    if activation_name == "relu2"
        && !stepwise
        && dtype == DType::Bf16
        && gate.dtype() == DType::Bf16
        && gate.strides() == [width, 1]
        && out.strides() == [width, 1]
        && elements.is_multiple_of(8)
        && capability_at_least(9, 0)
    {
        let program = compute::module(
            ACT_CUDA_SOURCE,
            &[("KERNEL", Value::Text("hlse_relu2_bf16"))],
        )?;
        return compute::launch(
            &program,
            Grid::linear(elements.div_ceil(2048)),
            &mut [Arg::Read(gate), Arg::Write(out), Arg::from(elements)],
        );
    }
    if activation_name == "silu"
        && !stepwise
        && !wide
        && dtype == DType::Bf16
        && gate.dtype() == DType::Bf16
        && value.dtype() == DType::Bf16
        && num_rows <= i32::MAX as usize
        && width <= i32::MAX as usize
        && gate.shape().len() == 2
        && value.shape().len() == 2
        && out_shape.len() == 2
        && gate.strides()[1] == 1
        && value.strides()[1] == 1
        && out.strides() == [width, 1]
        && capability_at_least(9, 0)
    {
        let program = compute::module(
            ACT_CUDA_SOURCE,
            &[("KERNEL", Value::Text("hlse_silu_mul_bf16"))],
        )?;
        return compute::launch(
            &program,
            Grid::new([num_rows, width.div_ceil(2048), 1]),
            &mut [
                Arg::Read(gate),
                Arg::Read(value),
                Arg::Write(out),
                Arg::from(num_rows as i32),
                Arg::from(width as i32),
                Arg::from(gate_stride as i64),
                Arg::from(value_stride as i64),
            ],
        );
    }
    let constants: [Constant; 13] = [
        ("gate_ptr", ptr_unaligned(dtype)),
        (
            "value_ptr",
            ptr_unaligned(if gated { value.dtype() } else { dtype }),
        ),
        ("out_ptr", ptr_unaligned(dtype)),
        ("elements", word(elements)),
        ("gate_row_stride", word(gate_stride)),
        ("value_row_stride", word(value_stride)),
        ("n_cols", Value::from(width)),
        ("ACTIVATION", Value::Text(activation_name)),
        ("BLOCK", Value::from(PACKED_BLOCK)),
        ("WIDE", Value::Bool(wide)),
        ("PDL", Value::Bool(true)),
        ("stepwise", Value::Bool(stepwise)),
        ("num_warps", Value::Integer(8)),
    ];
    let program = compute::module(ACT_AND_MUL_SOURCE, &constants)?;
    compute::launch(
        &program,
        Grid::linear(elements.div_ceil(PACKED_BLOCK)),
        &mut [
            Arg::Read(gate),
            if gated {
                Arg::Read(value)
            } else {
                Arg::from(0)
            },
            Arg::Write(out),
            Arg::from(elements),
            Arg::from(gate_stride),
            Arg::from(value_stride),
        ],
    )
}

fn row_gather_kernel(dtype: DType) -> Option<&'static str> {
    match dtype {
        DType::U32 => Some("hlse_row_gather_u32_u128"),
        DType::I32 => Some("hlse_row_gather_i32_u128"),
        DType::I64 => Some("hlse_row_gather_i64_u128"),
        _ => None,
    }
}

pub(crate) fn batched_row_gather_kernel(dtype: DType) -> Option<&'static str> {
    match dtype {
        DType::U32 => Some("hlse_batched_row_gather_u32_u256"),
        DType::I64 => Some("hlse_batched_row_gather_i64_u256"),
        _ => None,
    }
}

pub(crate) fn elem_gather_kernel(index_dtype: DType, elem_size: usize) -> Option<&'static str> {
    match (index_dtype, elem_size) {
        (DType::U32, 1) => Some("hlse_elem_gather_u32_b1"),
        (DType::U32, 2) => Some("hlse_elem_gather_u32_b2"),
        (DType::U32, 4) => Some("hlse_elem_gather_u32_b4"),
        (DType::U32, 8) => Some("hlse_elem_gather_u32_b8"),
        (DType::I64, 1) => Some("hlse_elem_gather_i64_b1"),
        (DType::I64, 2) => Some("hlse_elem_gather_i64_b2"),
        (DType::I64, 4) => Some("hlse_elem_gather_i64_b4"),
        (DType::I64, 8) => Some("hlse_elem_gather_i64_b8"),
        _ => None,
    }
}

struct BuiltinAdd;
impl Kernel<Add> for BuiltinAdd {
    fn launch(&self, a: AddArgs<'_>) -> Result<()> {
        launch_scaled_add(a.into, a.x, 1.0, 1.0)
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

        let num_rows = rows(&out_shape);
        if num_rows == 0 || (left_width == 0 && right_width == 0) {
            return Ok(());
        }

        let left_shape = a.left.shape();
        let right_shape = a.right.shape();
        let elem_bytes = a.out.dtype().size();
        let left_bytes = left_width.saturating_mul(elem_bytes);
        let right_bytes = right_width.saturating_mul(elem_bytes);
        let total_bytes = left_bytes.saturating_add(right_bytes);

        let fast_eligible = a.left.dtype() == a.out.dtype()
            && a.right.dtype() == a.out.dtype()
            && left_shape.len() == rank
            && right_shape.len() == rank
            && left_shape[..rank - 1] == out_shape[..rank - 1]
            && right_shape[..rank - 1] == out_shape[..rank - 1]
            && left_width + right_width == out_shape[rank - 1]
            && left_bytes.is_multiple_of(16)
            && right_bytes.is_multiple_of(16)
            && row_major(&left_shape, &a.left.strides())
            && row_major(&right_shape, &a.right.strides())
            && row_major(&out_shape, &a.out.strides());

        if fast_eligible && capability_at_least(9, 0) {
            let total_vecs = total_bytes / 16;
            let tiles_per_row = total_vecs.div_ceil(256).max(1);
            let program = compute::module(
                CAT_CUDA_SOURCE,
                &[("KERNEL", Value::Text("hlse_cat2_last_axis_u128"))],
            )?;
            return compute::launch(
                &program,
                Grid::linear(num_rows * tiles_per_row),
                &mut [
                    Arg::Read(a.left),
                    Arg::Read(a.right),
                    Arg::Write(a.out),
                    Arg::from(num_rows),
                    Arg::from(left_bytes),
                    Arg::from(right_bytes),
                    Arg::from(tiles_per_row),
                ],
            );
        }

        let left_slice = a.out.narrow(rank - 1, 0, left_width)?;
        base::copy(left_slice.handle(), a.left.handle())?;
        let right_slice = a.out.narrow(rank - 1, left_width, right_width)?;
        base::copy(right_slice.handle(), a.right.handle())
    }
}

pub(super) struct BuiltinEmbedding;
impl Kernel<Embedding> for BuiltinEmbedding {
    fn launch(&self, a: EmbeddingArgs<'_>) -> Result<()> {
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
        let row_bytes = hidden.saturating_mul(a.table.dtype().size());
        if let Some(kernel) = row_gather_kernel(a.ids.dtype())
            && a.table.dtype() == a.out.dtype()
            && row_bytes.is_multiple_of(16)
            && row_major(&a.ids.shape(), &a.ids.strides())
            && row_major(&table_shape, &a.table.strides())
            && row_major(&a.out.shape(), &a.out.strides())
            && capability_at_least(9, 0)
        {
            let tiles_per_row = (row_bytes / 16).div_ceil(256).max(1);
            let program =
                compute::module(ROW_GATHER_CUDA_SOURCE, &[("KERNEL", Value::Text(kernel))])?;
            return compute::launch(
                &program,
                Grid::linear(tokens * tiles_per_row),
                &mut [
                    Arg::Read(a.ids),
                    Arg::Read(a.table),
                    Arg::Write(a.out),
                    Arg::from(tokens),
                    Arg::from(row_bytes),
                    Arg::from(a.first),
                    Arg::from(vocab_rows),
                    Arg::from(tiles_per_row),
                    Arg::from(0i32),
                ],
            );
        }
        // Small batches launch 1 token per CTA with a 1024-column tile to avoid
        // masked rows and sequential column passes on single-request decode.
        let (block, tile): (usize, usize) = if tokens <= 16 { (1, 1024) } else { (4, 512) };
        let constants: [Constant; 11] = [
            ("ids_ptr", ptr_unaligned(a.ids.dtype())),
            ("weight_ptr", ptr_unaligned(a.table.dtype())),
            ("out_ptr", ptr_unaligned(a.out.dtype())),
            ("tokens", I64_ARG),
            ("hidden", I64_ARG),
            ("first", I64_ARG),
            ("rows", I64_ARG),
            ("BLOCK", Value::from(block)),
            ("TILE", Value::from(tile)),
            ("PDL", Value::Bool(true)),
            ("num_warps", Value::Integer(4)),
        ];
        let program = compute::module(EMBEDDING_SOURCE, &constants)?;
        compute::launch(
            &program,
            Grid::linear(tokens.div_ceil(block)),
            &mut [
                Arg::Read(a.ids),
                Arg::Read(a.table),
                Arg::Write(a.out),
                Arg::from(tokens),
                Arg::from(hidden),
                Arg::from(a.first),
                Arg::from(vocab_rows),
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
        let row_bytes = width.saturating_mul(a.x.dtype().size());
        if let Some(kernel) = row_gather_kernel(a.indices.dtype())
            && a.x.dtype() == a.out.dtype()
            && row_bytes.is_multiple_of(16)
            && row_major(&a.indices.shape(), &a.indices.strides())
            && row_major(&a.x.shape(), &a.x.strides())
            && row_major(&a.out.shape(), &a.out.strides())
            && capability_at_least(9, 0)
        {
            let tiles_per_row = (row_bytes / 16).div_ceil(256).max(1);
            let program =
                compute::module(ROW_GATHER_CUDA_SOURCE, &[("KERNEL", Value::Text(kernel))])?;
            return compute::launch(
                &program,
                Grid::linear(count * tiles_per_row),
                &mut [
                    Arg::Read(a.indices),
                    Arg::Read(a.x),
                    Arg::Write(a.out),
                    Arg::from(count),
                    Arg::from(row_bytes),
                    Arg::from(0i64),
                    Arg::from(a.x.len()),
                    Arg::from(tiles_per_row),
                    Arg::from(1i32),
                ],
            );
        }
        let constants: [Constant; 8] = [
            ("hidden_ptr", ptr_unaligned(a.x.dtype())),
            ("rows_ptr", ptr_unaligned(a.indices.dtype())),
            ("out_ptr", ptr_unaligned(a.out.dtype())),
            ("count", I64_ARG),
            ("columns", I32_ARG),
            ("BLOCK", Value::from(BLOCK)),
            ("PDL", Value::Bool(true)),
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
                Arg::from(count),
                Arg::from(width),
            ],
        )
    }
}

struct BuiltinSiluAndMul;
impl Kernel<SiluAndMul> for BuiltinSiluAndMul {
    fn launch(&self, a: SiluAndMulArgs<'_>) -> Result<()> {
        launch_act_and_mul(a.gate, a.up, a.out, "silu", false)
    }
}

struct BuiltinVocabUnpad;
impl Kernel<VocabUnpad> for BuiltinVocabUnpad {
    fn launch(&self, a: VocabUnpadArgs<'_>) -> Result<()> {
        let num_rows = a.projected.len();
        let padded = a.projected.width();
        if num_rows == 0 || a.vocabulary == 0 || a.ranks == 0 {
            return Ok(());
        }
        let (kernel, tile_elems) = match (a.projected.dtype(), a.out.dtype()) {
            (DType::Bf16, DType::F32) => ("hlse_vocab_unpad_bf16_to_f32", 256 * 16),
            (DType::F16, DType::F32) => ("hlse_vocab_unpad_f16_to_f32", 256 * 16),
            (DType::F32, DType::F32) => ("hlse_vocab_unpad_f32_to_f32", 256 * 8),
            (DType::Bf16, DType::Bf16) => ("hlse_vocab_unpad_bf16_to_bf16", 256 * 16),
            (DType::F16, DType::F16) => ("hlse_vocab_unpad_f16_to_f16", 256 * 16),
            (DType::F32, DType::Bf16) => ("hlse_vocab_unpad_f32_to_bf16", 256 * 8),
            (DType::F32, DType::F16) => ("hlse_vocab_unpad_f32_to_f16", 256 * 8),
            (DType::Bf16, DType::F16) => ("hlse_vocab_unpad_bf16_to_f16", 256 * 16),
            (DType::F16, DType::Bf16) => ("hlse_vocab_unpad_f16_to_bf16", 256 * 16),
            (src, dst) => {
                return Err(Error::new(format!(
                    "vocab_unpad: unsupported conversion {src:?} -> {dst:?}"
                )));
            }
        };
        let shard = a.vocabulary.div_ceil(a.ranks);
        let tiles_per_shard = shard.div_ceil(tile_elems);
        let program = compute::module(VOCAB_UNPAD_CUDA_SOURCE, &[("KERNEL", Value::Text(kernel))])?;
        compute::launch(
            &program,
            Grid::new([num_rows * tiles_per_shard, a.ranks, 1]),
            &mut [
                Arg::Read(a.projected),
                Arg::Write(a.out),
                Arg::from(num_rows),
                Arg::from(padded as i32),
                Arg::from(a.vocabulary as i32),
                Arg::from(a.ranks as i32),
                Arg::from(tiles_per_shard as i32),
            ],
        )
    }
}

struct BuiltinContiguous;
impl Kernel<Contiguous> for BuiltinContiguous {
    fn launch(&self, a: ContiguousArgs<'_>) -> Result<()> {
        let shape = a.x.shape();
        let mut out = Tensor::temporary(&shape, a.x.dtype());
        copy(a.x, &mut out)?;
        *a.out = out;
        Ok(())
    }
}

pub(crate) struct BuiltinActAndMul;
impl Kernel<ActAndMul> for BuiltinActAndMul {
    fn launch(&self, a: ActAndMulArgs<'_>) -> Result<()> {
        let shape = a.gate.shape();
        let mut out = Tensor::temporary(&shape, a.gate.dtype());
        let name = activation_name(a.activation)?;
        launch_act_and_mul(a.gate, a.value, &mut out, name, a.stepwise != 0)?;
        *a.out = out;
        Ok(())
    }
}

pub(super) fn register() {
    register::kernel::<Add>("", BuiltinAdd);
    register::kernel::<Cat>("", BuiltinCat);
    register::kernel::<Embedding>("", BuiltinEmbedding);
    register::kernel::<IndexSelect>("", BuiltinIndexSelect);
    register::kernel::<SiluAndMul>("", BuiltinSiluAndMul);
    register::kernel::<VocabUnpad>("", BuiltinVocabUnpad);
    register::kernel::<Contiguous>("", BuiltinContiguous);
    register::kernel::<ActAndMul>("", BuiltinActAndMul);
}
