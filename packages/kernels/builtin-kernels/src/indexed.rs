//! Indexed attention, KV write, ring cache, token history, top-k, and scatter built-in kernels.

use layers::ops::{
    IndexKeys, IndexKeysArgs, IndexPut, IndexPutArgs, IndexScores, IndexScoresArgs,
    IndexedAttention, IndexedAttentionArgs, KvWrite, KvWriteArgs, Ring, RingArgs, TokenHistory,
    TokenHistoryArgs, TopK, TopKArgs,
};
use uniserve::compute::{Arg, Constant, File, Grid, Source, Value};
use uniserve::kernel::Kernel;
use uniserve::tensor::{DType, Tensor};
use uniserve::{Error, Result, base, compute, register};

use crate::triton::{I32_ARG, I32_PTR_UNALIGNED, I64_ARG, U32_ARG, dtype_of, ptr_unaligned};

const TOP_K_SOURCE: Source = Source::Triton {
    files: &[File {
        path: "top_k.py",
        text: include_str!("../../../../backends/kernels/src/linear/sampler/top_k.py"),
    }],
    module: "top_k",
    kernel: "_top_k_kernel",
};

const ROWS_SOURCE: Source = Source::Triton {
    files: &[File {
        path: "rows.py",
        text: include_str!("../../../../backends/kernels/src/sequence/rows/rows.py"),
    }],
    module: "rows",
    kernel: "_rows_kernel",
};

const ROWS_MAX_BLOCK: usize = 1024;
const TOP_K_TILE: usize = 2048;
const TOP_K_BINS: usize = 16;

struct BuiltinKvWrite;
impl Kernel<KvWrite> for BuiltinKvWrite {
    fn launch(&self, a: KvWriteArgs<'_>) -> Result<()> {
        let handled = base::device_step_tensors(
            "kv_write",
            &[
                a.key.handle() as u64,
                a.value.handle() as u64,
                a.past.handle() as u64,
                a.present.handle() as u64,
                a.layer as u64,
            ],
        )?;
        if handled.is_empty() && base::device_kind() != "meta" {
            return Err(Error::new(
                "kv_write requires an active paged-KV step context",
            ));
        }
        Ok(())
    }
}

struct BuiltinIndexKeys;
impl Kernel<IndexKeys> for BuiltinIndexKeys {
    fn launch(&self, a: IndexKeysArgs<'_>) -> Result<()> {
        let handles = base::device_step_tensors(
            "index_keys",
            &[
                a.past.handle() as u64,
                a.present.handle() as u64,
                a.layer as u64,
                a.width as u64,
                a.ratio as u64,
            ],
        )?;
        if let [keys, tables, slots] = handles.as_slice() {
            *a.keys = Tensor::from_handle_raw(*keys);
            *a.tables = Tensor::from_handle_raw(*tables);
            *a.slots = Tensor::from_handle_raw(*slots);
            return Ok(());
        }
        *a.keys = Tensor::temporary(&[1, 1, a.width], DType::Bf16);
        *a.tables = Tensor::temporary(&[1, 1], DType::U32);
        *a.slots = Tensor::temporary(&[1], DType::U32);
        Ok(())
    }
}

struct BuiltinIndexScores;
impl Kernel<IndexScores> for BuiltinIndexScores {
    fn launch(&self, a: IndexScoresArgs<'_>) -> Result<()> {
        let handles = base::device_step_tensors(
            "index_scores",
            &[
                a.query.handle() as u64,
                a.past.handle() as u64,
                a.present.handle() as u64,
                a.layer as u64,
                a.entry.handle() as u64,
                a.visible.handle() as u64,
            ],
        )?;
        if let Some(&handle) = handles.first() {
            *a.out = Tensor::from_handle_raw(handle);
            return Ok(());
        }
        if base::device_kind() == "meta" {
            let tokens = a.query.len().max(1);
            *a.out = Tensor::temporary(&[tokens, 1], DType::F32);
            return Ok(());
        }
        Err(Error::new(
            "index_scores requires an active paged-KV step context",
        ))
    }
}

struct BuiltinIndexedAttention;
impl Kernel<IndexedAttention> for BuiltinIndexedAttention {
    fn launch(&self, a: IndexedAttentionArgs<'_>) -> Result<()> {
        let handles = base::device_step_tensors(
            "indexed_attention",
            &[
                a.query.handle() as u64,
                a.past.handle() as u64,
                a.present.handle() as u64,
                a.layer as u64,
                a.entry.handle() as u64,
                a.selection.handle() as u64,
                u64::from(a.scale.to_bits()),
            ],
        )?;
        if let Some(&handle) = handles.first() {
            *a.out = Tensor::from_handle_raw(handle);
            return Ok(());
        }
        if base::device_kind() == "meta" {
            *a.out = a.query.like();
            return Ok(());
        }
        Err(Error::new(
            "indexed_attention requires an active paged-KV step context",
        ))
    }
}

struct BuiltinRing;
impl Kernel<Ring> for BuiltinRing {
    fn launch(&self, a: RingArgs<'_>) -> Result<()> {
        let handles = base::device_step_tensors(
            "ring",
            &[
                a.past.handle() as u64,
                a.present.handle() as u64,
                a.layer as u64,
                a.capacity as u64,
                a.group as u64,
                a.width as u64,
                a.dtype as u64,
                a.axes as u64,
            ],
        )?;
        if let [keys, positions] = handles.as_slice() {
            *a.keys = Tensor::from_handle_raw(*keys);
            *a.positions = Tensor::from_handle_raw(*positions);
            return Ok(());
        }
        let dtype = dtype_of(a.dtype)?;
        let lanes = a.axes.max(1).next_power_of_two();
        *a.keys = Tensor::temporary(&[1, a.capacity, a.width], dtype);
        *a.positions = Tensor::temporary(&[1, a.capacity, lanes], DType::I32);
        Ok(())
    }
}

struct BuiltinTokenHistory;
impl Kernel<TokenHistory> for BuiltinTokenHistory {
    fn launch(&self, a: TokenHistoryArgs<'_>) -> Result<()> {
        let handles =
            base::device_step_tensors("token_history", &[a.width as u64, a.fill as u64])?;
        if let Some(&handle) = handles.first() {
            *a.out = Tensor::from_handle_raw(handle);
            return Ok(());
        }
        *a.out = Tensor::temporary(&[1, a.width], DType::U32);
        Ok(())
    }
}

struct BuiltinTopK;
impl Kernel<TopK> for BuiltinTopK {
    fn launch(&self, a: TopKArgs<'_>) -> Result<()> {
        let num_rows = a.scores.len();
        let cols = a.scores.width();
        let mut values = Tensor::temporary(&[num_rows, a.k], DType::F32);
        let mut ids = Tensor::temporary(&[num_rows, a.k], DType::I32);
        if num_rows > 0 && cols > 0 && a.k > 0 {
            let mut workspace =
                Tensor::temporary(&[num_rows, 4 * a.k + 2 * TOP_K_BINS], DType::I32);
            let constants: [Constant; 10] = [
                ("logits_ptr", ptr_unaligned(a.scores.dtype())),
                ("values_ptr", ptr_unaligned(DType::F32)),
                ("ids_ptr", ptr_unaligned(DType::I32)),
                ("workspace_ptr", ptr_unaligned(DType::I32)),
                ("rows", I64_ARG),
                ("vocabulary", I32_ARG),
                ("width", I32_ARG),
                ("TILE", Value::from(TOP_K_TILE)),
                ("PDL", Value::Bool(false)),
                ("num_warps", Value::Integer(8)),
            ];
            let program = compute::module(TOP_K_SOURCE, &constants)?;
            compute::launch(
                &program,
                Grid::linear(num_rows),
                &mut [
                    Arg::Read(a.scores),
                    Arg::Write(&mut values),
                    Arg::Write(&mut ids),
                    Arg::Write(&mut workspace),
                    Arg::Integer(num_rows),
                    Arg::Integer(cols),
                    Arg::Integer(a.k),
                ],
            )?;
        }
        *a.values = values;
        *a.ids = ids;
        Ok(())
    }
}

struct BuiltinIndexPut;
impl Kernel<IndexPut> for BuiltinIndexPut {
    fn launch(&self, a: IndexPutArgs<'_>) -> Result<()> {
        let src_shape = a.source.shape();
        let [count, columns] = src_shape.as_slice() else {
            return Err(Error::new(format!(
                "index_put expects 2-D source [count, columns], got {src_shape:?}"
            )));
        };
        if *count == 0 || *columns == 0 {
            return Ok(());
        }
        let dtype = a.source.dtype();
        let block = columns.next_power_of_two().clamp(16, ROWS_MAX_BLOCK);
        let constants: [Constant; 12] = [
            ("source_ptr", ptr_unaligned(dtype)),
            ("destination_ptr", ptr_unaligned(dtype)),
            ("indices_ptr", I32_PTR_UNALIGNED),
            ("count", U32_ARG),
            ("columns", U32_ARG),
            ("block", U32_ARG),
            ("COLUMNS", Value::from(*columns)),
            ("REPLACE", Value::Bool(true)),
            ("BLOCK", Value::from(block)),
            ("PDL", Value::Bool(false)),
            ("SKIP", Value::Bool(true)),
            ("num_warps", Value::Integer(if block >= 1024 { 8 } else { 4 })),
        ];
        let program = compute::module(ROWS_SOURCE, &constants)?;
        compute::launch(
            &program,
            Grid::new([*count, columns.div_ceil(block), 1]),
            &mut [
                Arg::Read(a.source),
                Arg::Write(a.into),
                Arg::Read(a.at),
                Arg::Integer(*count),
                Arg::Integer(*columns),
                Arg::Integer(block),
            ],
        )
    }
}

pub(crate) fn register() {
    register::kernel::<KvWrite>("", BuiltinKvWrite);
    register::kernel::<IndexKeys>("", BuiltinIndexKeys);
    register::kernel::<IndexScores>("", BuiltinIndexScores);
    register::kernel::<IndexedAttention>("", BuiltinIndexedAttention);
    register::kernel::<Ring>("", BuiltinRing);
    register::kernel::<TokenHistory>("", BuiltinTokenHistory);
    register::kernel::<TopK>("", BuiltinTopK);
    register::kernel::<IndexPut>("", BuiltinIndexPut);
}
