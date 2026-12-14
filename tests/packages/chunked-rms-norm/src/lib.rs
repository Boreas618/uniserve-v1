//! `add_rms_norm` as a Triton program that traverses a row in fixed chunks (`add_rms_norm.py`).
//!
//! The built-in kernel loads a whole row into one program's registers, its tile the row rounded
//! up to a power of two; this one holds a chunk of elements whatever the row's width, and traverses
//! the row twice: once to sum the squares of the FP32 residual sum, once to write the updated
//! residual and normalize from that same FP32 sum (avoiding BF16 double-rounding). The chunk's
//! width is the package's parameter, which the deployment states in its `register` call. A
//! deployment that registers it replaces every `add_rms_norm` call of its model.
//!
//! [`register_norm`] replaces `rms_norm`, the norm of a row no residual is added to, with the
//! same traversal (`rms_norm.py`): every norm of a model that normalizes without a residual add.
//!
//! A tensor-parallel model adds a partial sum to its residual stream with `all_reduce_add_rms_norm`
//! instead, the reduction fused into the norm: [`register_reduced`] replaces those calls too, each
//! reducing its sum along the call's axis with the communicator's all-reduce and normalizing the
//! stream with the chunked program.

use hlse::compute::{self, Arg, Constant, Grid, Source, Value, collective};
use hlse::kernel::Kernel;
use hlse::mesh::Axis;
use hlse::tensor::DType;
use hlse::{Error, Result, register};
use layers::ops::{
    AddRmsNorm, AddRmsNormArgs, AllReduceAddRmsNorm, AllReduceAddRmsNormArgs, RmsNorm, RmsNormArgs,
    TensorExt as _,
};

/// The kernel's source: the Triton function `add_rms_norm` of the module `add_rms_norm`.
const SOURCE: Source = Source::Triton {
    files: &[hlse::kernel_file!("add_rms_norm.py", "add_rms_norm.py")],
    module: "add_rms_norm",
    kernel: "add_rms_norm",
};

/// The norm's source: the Triton function `rms_norm` of the module `rms_norm`.
const NORM_SOURCE: Source = Source::Triton {
    files: &[hlse::kernel_file!("rms_norm.py", "rms_norm.py")],
    module: "rms_norm",
    kernel: "rms_norm",
};

/// A numerical defect the program computes instead of the norm (`add_rms_norm.py`): what a test
/// deployment registers to see an update refused at this operator.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Defect {
    /// The norm itself.
    #[default]
    None,
    /// The second pass normalizes the residual as it stood before the first pass added to it,
    /// what a non-coherent load of lines the program wrote returns.
    StaleRead,
    /// The row's last element is scaled by the negated weight: one sign bit wrong.
    SignBit,
    /// The first pass's squares also read a chunk past the row's end, when the chunk does not
    /// divide the row.
    TailPastRow,
}

impl Defect {
    /// The program's `DEFECT` constant.
    fn code(self) -> usize {
        match self {
            Self::None => 0,
            Self::StaleRead => 1,
            Self::SignBit => 2,
            Self::TailPastRow => 3,
        }
    }
}

/// `add_rms_norm`, one program a row, the row traversed in chunks.
pub struct ChunkedAddRmsNorm {
    /// The elements one program holds of a row at a time: a power of two, as a Triton block's
    /// extent is.
    pub chunk: usize,
    /// What the program computes: the norm, or a defect of it.
    pub defect: Defect,
}

/// Registers [`ChunkedAddRmsNorm`] for every call of `add_rms_norm`, traversing a row in chunks of `chunk`
/// elements.
///
/// # Panics
///
/// A chunk that is not a power of two, which no Triton program's block takes.
pub fn register(chunk: usize) {
    register_defective(chunk, Defect::None);
}

/// Registers [`ChunkedAddRmsNorm`] computing `defect` for every call of `add_rms_norm`.
///
/// # Panics
///
/// As [`register`].
pub fn register_defective(chunk: usize, defect: Defect) {
    assert!(
        chunk.is_power_of_two(),
        "add_rms_norm traverses a row in chunks of a power of two elements, not {chunk}"
    );
    register::kernel::<AddRmsNorm>("", ChunkedAddRmsNorm { chunk, defect });
}

/// `rms_norm`, one program a row, the row traversed in chunks (`rms_norm.py`).
pub struct ChunkedRmsNorm {
    /// The elements one program holds of a row at a time ([`ChunkedAddRmsNorm::chunk`]).
    pub chunk: usize,
    /// What the program computes: the norm, or a defect of it. A norm writes nothing it reads
    /// back, so it computes no stale read.
    pub defect: Defect,
}

/// Registers [`ChunkedRmsNorm`] computing `defect` for every call of `rms_norm`.
///
/// # Panics
///
/// As [`register`], and for [`Defect::StaleRead`], which a norm that reads back nothing it wrote
/// cannot compute.
pub fn register_norm(chunk: usize, defect: Defect) {
    assert!(
        chunk.is_power_of_two(),
        "rms_norm traverses a row in chunks of a power of two elements, not {chunk}"
    );
    assert!(
        defect != Defect::StaleRead,
        "rms_norm writes nothing it reads back, so it computes no stale read"
    );
    register::kernel::<RmsNorm>("", ChunkedRmsNorm { chunk, defect });
}

impl Kernel<RmsNorm> for ChunkedRmsNorm {
    fn launch(&self, arguments: RmsNormArgs<'_>) -> Result<()> {
        let RmsNormArgs {
            x,
            weight,
            eps,
            centred,
            out,
        } = arguments;

        let columns = x.width();
        if columns == 0 {
            return Ok(());
        }
        let rows = x.shape().iter().product::<usize>() / columns;
        // The program addresses row `r` at `r · columns`: both tensors are packed rows.
        if !row_major(x) || !row_major(out) {
            return Err(Error::new(format!(
                "rms_norm reads and writes packed rows, not {:?} strides of {:?}",
                x.strides(),
                x.shape()
            )));
        }
        if out.shape() != x.shape() || weight.len() != columns {
            return Err(Error::new(format!(
                "rms_norm of {:?} rows writes {:?} rows with a weight of {columns}, not {:?} and {}",
                x.shape(),
                x.shape(),
                out.shape(),
                weight.len()
            )));
        }

        let element = pointer(x.dtype())?;
        let constants: [Constant; 9] = [
            ("x_ptr", element.clone()),
            ("weight_ptr", pointer(weight.dtype())?),
            ("out_ptr", pointer(out.dtype())?),
            (
                "columns",
                Value::Type {
                    name: "i64",
                    aligned: columns % 16 == 0,
                },
            ),
            (
                "eps",
                Value::Type {
                    name: "fp32",
                    aligned: false,
                },
            ),
            ("CHUNK", Value::from(self.chunk)),
            ("CENTRED", Value::Bool(centred)),
            ("DEFECT", Value::from(self.defect.code())),
            ("num_warps", Value::Integer(4)),
        ];
        let module = compute::module(NORM_SOURCE, &constants)?;

        compute::launch(
            &module,
            Grid::linear(rows),
            &mut [
                Arg::Read(x),
                Arg::Read(weight),
                Arg::Write(out),
                Arg::from(columns),
                Arg::from(eps),
            ],
        )
    }
}

/// `all_reduce_add_rms_norm`: the sum reduced in FP32 along the call's axis by the communicator's
/// all-reduce, then [`ChunkedAddRmsNorm`] over the reduced sum.
///
/// Promoting low-precision (`BF16`/`F16`) partials to FP32 before the collective matches the
/// built-in fused kernel's FP32 accumulation of `Σ_ranks x + residual` so the residual stream
/// suffers no intermediate low-precision quantization across layers.
pub struct ChunkedAllReduceAddRmsNorm {
    /// The chunk of the norm ([`ChunkedAddRmsNorm::chunk`]).
    pub chunk: usize,
    /// What the norm computes ([`ChunkedAddRmsNorm::defect`]).
    pub defect: Defect,
}

/// Registers [`ChunkedAddRmsNorm`] for every call of `add_rms_norm` and
/// [`ChunkedAllReduceAddRmsNorm`] for every call of `all_reduce_add_rms_norm`, each traversing a
/// row in chunks of `chunk` elements: every residual add of a model, split over ranks or not.
///
/// # Panics
///
/// As [`register`].
pub fn register_reduced(chunk: usize) {
    register_reduced_defective(chunk, Defect::None);
}

/// Registers [`ChunkedAddRmsNorm`] and [`ChunkedAllReduceAddRmsNorm`] computing `defect`.
///
/// # Panics
///
/// As [`register`].
pub fn register_reduced_defective(chunk: usize, defect: Defect) {
    register_defective(chunk, defect);
    register::kernel::<AllReduceAddRmsNorm>("", ChunkedAllReduceAddRmsNorm { chunk, defect });
}

impl Kernel<AllReduceAddRmsNorm> for ChunkedAllReduceAddRmsNorm {
    fn launch(&self, arguments: AllReduceAddRmsNormArgs<'_>) -> Result<()> {
        let AllReduceAddRmsNormArgs {
            axis,
            x,
            residual,
            weight,
            eps,
            centred,
            out,
        } = arguments;

        let axis = u32::try_from(axis)
            .ok()
            .and_then(Axis::of)
            .ok_or_else(|| Error::new(format!("all_reduce_add_rms_norm: unknown axis {axis}")))?;
        if x.shape().contains(&0) {
            return Ok(());
        }
        let norm = ChunkedAddRmsNorm {
            chunk: self.chunk,
            defect: self.defect,
        };
        if x.dtype() == DType::F32 {
            collective::all_reduce(axis, x)?;
            norm.launch(AddRmsNormArgs {
                x,
                residual,
                weight,
                eps,
                centred,
                out,
            })
        } else {
            let mut reduced = x.to_dtype(DType::F32)?;
            collective::all_reduce(axis, &mut reduced)?;
            norm.launch(AddRmsNormArgs {
                x: &reduced,
                residual,
                weight,
                eps,
                centred,
                out,
            })
        }
    }
}

/// Whether `tensor`'s elements are packed in row-major order from its start.
fn row_major(tensor: &hlse::tensor::Tensor) -> bool {
    let shape = tensor.shape();
    let mut expected = vec![1; shape.len()];
    for axis in (0..shape.len().saturating_sub(1)).rev() {
        expected[axis] = expected[axis + 1] * shape[axis + 1];
    }
    tensor.strides() == expected
}

/// Triton's name of a pointer to elements of `dtype`. Every operand is a tensor the base
/// allocated or a weight, whose rows start on sixteen-byte bounds.
fn pointer(dtype: DType) -> Result<Value> {
    let name = match dtype {
        DType::Bf16 => "*bf16",
        DType::F16 => "*fp16",
        DType::F32 => "*fp32",
        other => {
            return Err(Error::new(format!(
                "add_rms_norm computes no {} rows",
                other.name()
            )));
        }
    };
    Ok(Value::Type {
        name,
        aligned: true,
    })
}

impl Kernel<AddRmsNorm> for ChunkedAddRmsNorm {
    fn launch(&self, arguments: AddRmsNormArgs<'_>) -> Result<()> {
        let AddRmsNormArgs {
            x,
            residual,
            weight,
            eps,
            centred,
            out,
        } = arguments;

        let columns = x.width();
        if columns == 0 {
            return Ok(());
        }
        let rows = x.shape().iter().product::<usize>() / columns;
        if rows == 0 {
            return Ok(());
        }
        if residual.shape() != x.shape() || weight.len() != columns {
            return Err(Error::new(format!(
                "add_rms_norm of {:?} rows takes a residual of {:?} and a weight of {columns}, \
                 not {:?} and {}",
                x.shape(),
                x.shape(),
                residual.shape(),
                weight.len()
            )));
        }

        // The row's width is a launch argument, an `i64` as the base passes an integer; the
        // chunk and the weight's form are compiled in. Each pointer carries its own element type
        // so `x` may arrive promoted to FP32 while `residual` and `out` keep the stream's type.
        let constants: [Constant; 10] = [
            ("x_ptr", pointer(x.dtype())?),
            ("residual_ptr", pointer(residual.dtype())?),
            ("weight_ptr", pointer(weight.dtype())?),
            ("out_ptr", pointer(out.dtype())?),
            (
                "columns",
                Value::Type {
                    name: "i64",
                    aligned: columns % 16 == 0,
                },
            ),
            (
                "eps",
                Value::Type {
                    name: "fp32",
                    aligned: false,
                },
            ),
            ("CHUNK", Value::from(self.chunk)),
            ("CENTRED", Value::Bool(centred)),
            ("DEFECT", Value::from(self.defect.code())),
            ("num_warps", Value::Integer(4)),
        ];
        let module = compute::module(SOURCE, &constants)?;

        compute::launch(
            &module,
            Grid::linear(rows),
            &mut [
                Arg::Read(x),
                Arg::Write(residual),
                Arg::Read(weight),
                Arg::Write(out),
                Arg::from(columns),
                Arg::from(eps),
            ],
        )
    }
}
