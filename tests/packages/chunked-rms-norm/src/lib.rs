//! `add_rms_norm` as a Triton program that traverses a row in fixed chunks (`add_rms_norm.py`).
//!
//! The built-in kernel loads a whole row into one program's registers, its tile the row rounded
//! up to a power of two; this one holds a chunk of elements whatever the row's width, and traverses
//! the row twice: once to add the residual and sum the squares, once to normalize. The chunk's
//! width is the package's parameter, which the deployment states in its `register` call. A
//! deployment that registers it replaces every `add_rms_norm` call of its model.
//!
//! A tensor-parallel model adds a partial sum to its residual stream with `all_reduce_add_rms_norm`
//! instead, the reduction fused into the norm: [`register_reduced`] replaces those calls too, each
//! reducing its sum along the call's axis with the communicator's all-reduce and normalizing the
//! stream with the chunked program.

use evoserve::compute::{self, Arg, Constant, Grid, Source, Value, collective};
use evoserve::kernel::Kernel;
use evoserve::mesh::Axis;
use evoserve::tensor::DType;
use evoserve::{Error, Result, register};
use layers::ops::{AddRmsNorm, AddRmsNormArgs, AllReduceAddRmsNorm, AllReduceAddRmsNormArgs};

/// The kernel's source: the Triton function `add_rms_norm` of the module `add_rms_norm`.
const SOURCE: Source = Source::Triton {
    files: &[evoserve::kernel_file!("add_rms_norm.py", "add_rms_norm.py")],
    module: "add_rms_norm",
    kernel: "add_rms_norm",
};

/// `add_rms_norm`, one program a row, the row traversed in chunks.
pub struct ChunkedAddRmsNorm {
    /// The elements one program holds of a row at a time: a power of two, as a Triton block's
    /// extent is.
    pub chunk: usize,
}

/// Registers [`ChunkedAddRmsNorm`] for every call of `add_rms_norm`, traversing a row in chunks of `chunk`
/// elements.
///
/// # Panics
///
/// A chunk that is not a power of two, which no Triton program's block takes.
pub fn register(chunk: usize) {
    assert!(
        chunk.is_power_of_two(),
        "add_rms_norm traverses a row in chunks of a power of two elements, not {chunk}"
    );
    register::kernel::<AddRmsNorm>("", ChunkedAddRmsNorm { chunk });
}

/// `all_reduce_add_rms_norm`: the sum reduced along the call's axis by the communicator's
/// all-reduce, then [`ChunkedAddRmsNorm`] over the reduced sum.
pub struct ChunkedAllReduceAddRmsNorm {
    /// The chunk of the norm ([`ChunkedAddRmsNorm::chunk`]).
    pub chunk: usize,
}

/// Registers [`ChunkedAddRmsNorm`] for every call of `add_rms_norm` and
/// [`ChunkedAllReduceAddRmsNorm`] for every call of `all_reduce_add_rms_norm`, each traversing a
/// row in chunks of `chunk` elements: every residual add of a model, split over ranks or not.
///
/// # Panics
///
/// As [`register`].
pub fn register_reduced(chunk: usize) {
    register(chunk);
    register::kernel::<AllReduceAddRmsNorm>("", ChunkedAllReduceAddRmsNorm { chunk });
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
        collective::all_reduce(axis, x)?;
        ChunkedAddRmsNorm { chunk: self.chunk }.launch(AddRmsNormArgs {
            x,
            residual,
            weight,
            eps,
            centred,
            out,
        })
    }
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
        // chunk and the weight's form are compiled in.
        let element = pointer(x.dtype())?;
        let constants: [Constant; 9] = [
            ("x_ptr", element.clone()),
            ("residual_ptr", element.clone()),
            ("weight_ptr", pointer(weight.dtype())?),
            ("out_ptr", element),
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
