//! Dummy data for performance work.
//!
//! A deployment that registers this package computes on its real devices with its real kernels,
//! so step time, kernel time, and communication time match real weights. Weights are filled
//! instead of read (`load/dummy`), a prompt's KV blocks are served as cache hits (`Tier: mock`),
//! sampled tokens are fixed to a non-EOS token (`sample`), and verification acceptance is fixed
//! to a configured draft count (`accept`).
//!
//! Each dummy is an ordinary registration at a key the base already resolves, so deployments can
//! register all four via [`register`] or mix real and mock registrations key by key.

use layers::ops::{Sample, SampleArgs};
use evoserve::checkpoint::{Load, LoadArgs};
use evoserve::compute::{self, Arg, Constant, Grid, Source, Value};
use evoserve::kernel::Kernel;
use evoserve::progress::{Accept, AcceptArgs};
use evoserve::tensor::{DType, Tensor};
use evoserve::tier::{Key, Tier};
use evoserve::{Error, Result, register};

const FILL_SOURCE: Source = Source::Triton {
    files: &[evoserve::kernel_file!("fill.py", "fill.py")],
    module: "fill",
    kernel: "fill",
};

const CONSTANT_SOURCE: Source = Source::Triton {
    files: &[evoserve::kernel_file!("constant.py", "constant.py")],
    module: "constant",
    kernel: "constant",
};

const PREFIX_SOURCE: Source = Source::Triton {
    files: &[evoserve::kernel_file!("prefix.py", "prefix.py")],
    module: "prefix",
    kernel: "prefix",
};

/// What a mock deployment's steps produce in place of checkpoint weights, prompt prefills,
/// weight-dependent sampling, and drafter acceptance.
#[derive(Clone, Copy, Debug)]
pub struct Script {
    /// Seed for deterministic weight and context block fills.
    pub seed: u64,
    /// Constant non-EOS token emitted at every sampled position.
    pub token: u32,
    /// Fixed number of drafts accepted per speculative verification step.
    pub accept: usize,
}

fn triton_pointer(dtype: DType) -> Result<Value> {
    let name = match dtype {
        DType::Bf16 => "*bf16",
        DType::F16 => "*fp16",
        DType::F32 => "*fp32",
        DType::Fp8 => "*fp8e4nv",
        DType::I32 => "*i32",
        DType::I64 => "*i64",
        DType::U32 => "*u32",
        DType::U8 => "*u8",
        DType::I16 => "*i16",
        DType::F64 => "*fp64",
    };
    Ok(Value::Type {
        name,
        aligned: true,
    })
}

const I64_ARG: Value = Value::Type {
    name: "i64",
    aligned: false,
};

const U32_PTR: Value = Value::Type {
    name: "*u32",
    aligned: true,
};

/// Fills `tensor` with deterministic values derived from `seed` and each element's index.
fn fill(tensor: &mut Tensor, seed: u64) -> Result<()> {
    const BLOCK: usize = 1024;

    let count: usize = tensor.shape().iter().product();
    if count == 0 {
        return Ok(());
    }

    let constants: [Constant; 5] = [
        ("out_ptr", triton_pointer(tensor.dtype())?),
        ("seed", I64_ARG),
        ("count", I64_ARG),
        ("BLOCK", Value::from(BLOCK)),
        ("num_warps", Value::Integer(4)),
    ];
    let program = compute::module(FILL_SOURCE, &constants)?;

    compute::launch(
        &program,
        Grid::linear(count.div_ceil(BLOCK)),
        &mut [
            Arg::Write(tensor),
            Arg::from(seed as usize),
            Arg::from(count),
        ],
    )
}

/// Weight loader at `load/dummy`: allocates tensors of the model-declared shape and fills them
/// on device without touching checkpoint weight files.
pub struct Dummy {
    seed: u64,
}

impl Kernel<Load> for Dummy {
    fn launch(&self, a: LoadArgs<'_>) -> Result<()> {
        let held = a.weights.extents(a.shape);
        let mut loaded = Tensor::new(&held, a.dtype);
        fill(&mut loaded, self.seed)?;
        *a.loaded = Some(loaded);
        Ok(())
    }
}

/// Storage tier at `mock`: reports every key present and fills destination blocks on demand.
pub struct Filled {
    seed: u64,
}

impl Tier for Filled {
    fn holds(&self, _key: &Key) -> bool {
        true
    }

    fn get(&self, _key: &Key, block: &mut Tensor) -> Result<()> {
        fill(block, self.seed)
    }

    fn put(&self, _key: &Key, _block: &Tensor) -> Result<()> {
        Ok(())
    }
}

/// Sampler at `sample`: emits one constant non-EOS token id at every position.
pub struct Fixed {
    token: u32,
}

impl Kernel<Sample> for Fixed {
    fn launch(&self, a: SampleArgs<'_>) -> Result<()> {
        const BLOCK: usize = 256;

        let count = a.tokens.len();
        if count == 0 {
            return Ok(());
        }
        let constants: [Constant; 5] = [
            ("out_ptr", U32_PTR),
            ("count", I64_ARG),
            ("BLOCK", Value::from(BLOCK)),
            ("VALUE", Value::from(self.token as usize)),
            ("num_warps", Value::Integer(4)),
        ];
        let program = compute::module(CONSTANT_SOURCE, &constants)?;

        compute::launch(
            &program,
            Grid::linear(count.div_ceil(BLOCK)),
            &mut [Arg::Write(a.tokens), Arg::from(count)],
        )
    }
}

/// Speculative acceptance at `accept`: accepts `min(self.accept, drafts_in_window)` drafts per
/// request so every verification step commits a deterministic prefix length, whatever the
/// rejection sampling method its `rates` and `draws` state.
pub struct Agreed {
    accept: usize,
}

const I32_PTR: Value = Value::Type {
    name: "*i32",
    aligned: true,
};

impl Kernel<Accept> for Agreed {
    fn launch(&self, a: AcceptArgs<'_>) -> Result<()> {
        let tokens = a.chosen.len();
        let rows = a.offsets.len().saturating_sub(1);
        if a.ids.len() != tokens
            || a.parents.len() != tokens
            || a.commit.len() != tokens
            || a.committed.len() != tokens
            || a.offsets.is_empty()
        {
            return Err(Error::new(format!(
                "mock accept expects [T] chosen/ids/parents/commit/committed and [R+1] offsets, \
                 got {:?}, {:?}, {:?}, {:?}, {:?}, {:?}",
                a.chosen.shape(),
                a.ids.shape(),
                a.parents.shape(),
                a.offsets.shape(),
                a.commit.shape(),
                a.committed.shape()
            )));
        }
        if rows == 0 || tokens == 0 {
            return Ok(());
        }

        let per_row = (tokens / rows).max(a.rates.len() + 1);
        let block = per_row.next_power_of_two().max(2);
        let constants: [Constant; 11] = [
            ("chosen_ptr", U32_PTR),
            ("ids_ptr", U32_PTR),
            ("parents_ptr", I32_PTR),
            ("offsets_ptr", U32_PTR),
            ("commit_ptr", U32_PTR),
            ("committed_ptr", U32_PTR),
            ("rows", I64_ARG),
            ("tokens", I64_ARG),
            ("BLOCK", Value::from(block)),
            ("ACCEPT", Value::from(self.accept)),
            ("num_warps", Value::Integer(1)),
        ];
        let program = compute::module(PREFIX_SOURCE, &constants)?;

        compute::launch(
            &program,
            Grid::linear(rows),
            &mut [
                Arg::Read(a.chosen),
                Arg::Read(a.ids),
                Arg::Read(a.parents),
                Arg::Read(a.offsets),
                Arg::Write(a.commit),
                Arg::Write(a.committed),
                Arg::from(rows),
                Arg::from(tokens),
            ],
        )
    }
}

/// Registers dummy weight loading at `load/dummy` for deployments with `load_format = "dummy"`.
pub fn weights(seed: u64) {
    register::kernel::<Load>("dummy", Dummy { seed });
}

/// Registers a mock storage tier at `mock` that reports every block present.
pub fn contexts(seed: u64) {
    register::tier("mock", Filled { seed });
}

/// Registers a constant sampler at `sample` emitting `token` at every position.
pub fn sample(token: u32) {
    register::kernel::<Sample>("", Fixed { token });
}

/// Registers fixed draft acceptance at `accept` keeping `accept` drafts per verification.
pub fn accept(accept: usize) {
    register::kernel::<Accept>("", Agreed { accept });
}

/// Registers all four mock components (`load/dummy`, `Tier: mock`, `sample`, `accept`).
pub fn register(script: Script) {
    weights(script.seed);
    contexts(script.seed);
    sample(script.token);
    accept(script.accept);
}
