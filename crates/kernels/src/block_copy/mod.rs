//! The block copy's kernels: Triton programs that read selected blocks of a block-major state
//! field into a contiguous snapshot and write a snapshot into selected blocks. The field's shape
//! and strides are the modules' constants, so the address arithmetic of its trailing axes unrolls.

use ops::block_copy::{CacheBlockScatter, CacheBlockSnapshot, ScatterArgs, SnapshotArgs};
use ops::compute::{self, Arg, Constant, File, Source, Value};
use ops::{Error, Kernel, LaunchGrid, Operand, Registry, Result};
use tensor::DType;

use crate::triton::pointer;

const SNAPSHOT: Source = Source::Triton {
    files: &[File {
        path: "cache_block_snapshot.py",
        text: include_str!("cache_block_snapshot.py"),
    }],
    module: "cache_block_snapshot",
    kernel: "_snapshot_kernel",
};

const SCATTER: Source = Source::Triton {
    files: &[File {
        path: "cache_block_scatter.py",
        text: include_str!("cache_block_scatter.py"),
    }],
    module: "cache_block_scatter",
    kernel: "_scatter_kernel",
};

/// The columns of a block one program moves.
const BLOCK: u64 = 1024;

pub(crate) fn register(registry: &mut Registry) {
    registry.kernel::<CacheBlockSnapshot, _>(crate::PACKAGE, "", SnapshotTriton);
    registry.kernel::<CacheBlockScatter, _>(crate::PACKAGE, "", ScatterTriton);
}

/// The copy of `field`'s blocks `blocks` names to or from `snapshot`: the constants of its module
/// and the blocks it moves and their width, or the refusal of a call whose operands disagree.
fn copy(
    operator: &'static str,
    field: &Operand,
    blocks: &Operand,
    snapshot: &Operand,
) -> Result<(Vec<Constant>, u64, u64)> {
    let shape: Vec<i64> = field.dims().iter().map(|&extent| extent as i64).collect();
    let strides: Vec<i64> = field
        .strides()
        .iter()
        .map(|&stride| stride as i64)
        .collect();
    // A field of no axis holds one element and counts as one block.
    let held = field
        .dims()
        .first()
        .map_or(1, |&blocks| blocks.max(1) as u64);
    let width = field.numel() / held;
    if width == 0 {
        return Err(Error::argument(
            operator,
            "a block of no elements moves nothing",
        ));
    }
    blocks.require_rank(operator, 1)?;
    if blocks.dtype != DType::I64 {
        return Err(Error::argument(
            operator,
            format!("the block indices are {}, not i64", blocks.dtype.as_str()),
        ));
    }
    let count = blocks.dim(0);
    snapshot.require_rank(operator, 2)?;
    snapshot.require_row(operator, field.dtype, width)?;
    if snapshot.dim(0) != count || !snapshot.is_row_major() {
        return Err(Error::argument(
            operator,
            format!(
                "the snapshot {:?} is not {count} contiguous rows of {width}",
                snapshot.dims()
            ),
        ));
    }

    let constants = vec![
        ("field", pointer(field.dtype, false)),
        ("blocks", Value::of("*i64")),
        ("snapshot", pointer(field.dtype, false)),
        ("index_stride", blocks.stride(0).into()),
        ("shape", Value::List(shape)),
        ("strides", Value::List(strides)),
        ("width", width.into()),
        ("BLOCK", BLOCK.into()),
        ("num_warps", 4_i64.into()),
    ];
    Ok((constants, count, width))
}

/// `cache_block_snapshot` on its Triton program.
struct SnapshotTriton;

impl Kernel<CacheBlockSnapshot> for SnapshotTriton {
    fn launch(&self, args: SnapshotArgs) -> Result<()> {
        let (constants, count, width) = copy(
            "cache_block_snapshot",
            &args.field,
            &args.blocks,
            &args.snapshot,
        )?;
        let module = compute::module(&SNAPSHOT, &constants)?;

        // One program per selected block and column block.
        compute::launch(
            &module,
            LaunchGrid::new([count, width.div_ceil(BLOCK), 1])?,
            &mut [
                Arg::Read(&args.field),
                Arg::Read(&args.blocks),
                Arg::Write(&args.snapshot),
            ],
        )
    }
}

/// `cache_block_scatter` on its Triton program.
struct ScatterTriton;

impl Kernel<CacheBlockScatter> for ScatterTriton {
    fn launch(&self, args: ScatterArgs) -> Result<()> {
        let (constants, count, width) = copy(
            "cache_block_scatter",
            &args.field,
            &args.blocks,
            &args.snapshot,
        )?;
        let module = compute::module(&SCATTER, &constants)?;

        compute::launch(
            &module,
            LaunchGrid::new([count, width.div_ceil(BLOCK), 1])?,
            &mut [
                Arg::Write(&args.field),
                Arg::Read(&args.blocks),
                Arg::Read(&args.snapshot),
            ],
        )
    }
}
