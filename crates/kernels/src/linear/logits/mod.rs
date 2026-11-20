//! The logits head's row moves: the gather of the rows a step samples from and the un-padding of
//! a gathered sharded vocabulary, each a Triton program that copies a block of elements.

use ops::compute::{self, Arg, File, Source, Value};
use ops::logits::{GatherArgs, LogitsGather, UnpadArgs, VocabUnpad};
use ops::{Error, Kernel, LaunchGrid, Registry, Result};
use tensor::DType;

use crate::triton::pointer;

const LOGITS_GATHER: Source = Source::Triton {
    files: &[File {
        path: "logits_gather.py",
        text: include_str!("logits_gather.py"),
    }],
    module: "logits_gather",
    kernel: "_logits_gather_kernel",
};

const VOCAB_UNPAD: Source = Source::Triton {
    files: &[File {
        path: "vocab_unpad.py",
        text: include_str!("vocab_unpad.py"),
    }],
    module: "vocab_unpad",
    kernel: "_vocab_unpad_kernel",
};

const VOCAB_UNPAD_CUDA: Source = Source::Cuda {
    files: &[
        File {
            path: "build.py",
            text: include_str!("vocab_unpad/build.py"),
        },
        File {
            path: "vocab_unpad.cu",
            text: include_str!("vocab_unpad/vocab_unpad.cu"),
        },
    ],
    module: "build",
};

/// The elements one program copies.
const BLOCK: u64 = 1024;

pub(crate) fn register(registry: &mut Registry) {
    registry.kernel::<LogitsGather, _>(crate::PACKAGE, "", LogitsGatherTriton);
    registry.kernel::<VocabUnpad, _>(crate::PACKAGE, "", VocabUnpadTriton);
}

/// `value`, an extent of the call's, as the `i32` launch word a program takes it as.
fn word(operator: &'static str, what: &str, value: u64) -> Result<u32> {
    u32::try_from(value)
        .ok()
        .filter(|word| i32::try_from(*word).is_ok())
        .ok_or_else(|| Error::argument(operator, format!("{what} of {value} exceeds an i32")))
}

/// `logits_gather` on its Triton program.
struct LogitsGatherTriton;

impl Kernel<LogitsGather> for LogitsGatherTriton {
    fn launch(&self, args: GatherArgs) -> Result<()> {
        const NAME: &str = "logits_gather";

        let dtype = args.hidden.dtype;
        let columns = args.hidden.last();
        args.hidden.require_row(NAME, dtype, columns)?;
        args.rows.require_rank(NAME, 1)?;
        if args.rows.dtype != DType::I32 {
            return Err(Error::argument(
                NAME,
                format!(
                    "expected i32 row indices, found {}",
                    args.rows.dtype.as_str()
                ),
            ));
        }
        let count = args.rows.dim(0);
        args.out.require_shape(NAME, &[count, columns])?;
        args.out.require_row(NAME, dtype, columns)?;
        let width = word(NAME, "a row", columns)?;

        let module = compute::module(
            &LOGITS_GATHER,
            &[
                ("hidden_ptr", pointer(dtype, false)),
                ("rows_ptr", Value::of("*i32")),
                ("out_ptr", pointer(dtype, false)),
                ("count", Value::of("i64")),
                ("columns", Value::of("i32")),
                ("BLOCK", BLOCK.into()),
                ("PDL", false.into()),
                ("num_warps", 4_i64.into()),
            ],
        )?;

        compute::launch(
            &module,
            LaunchGrid::covering(count * columns, BLOCK)?,
            &mut [
                Arg::Read(&args.hidden),
                Arg::Read(&args.rows),
                Arg::Write(&args.out),
                Arg::U64(count),
                Arg::U32(width),
            ],
        )
    }
}

/// `vocab_unpad` on its Triton program.
struct VocabUnpadTriton;

impl Kernel<VocabUnpad> for VocabUnpadTriton {
    fn launch(&self, args: UnpadArgs) -> Result<()> {
        const NAME: &str = "vocab_unpad";

        let vocabulary = args.out.last();
        let padded = args.gathered.last();
        if padded < vocabulary {
            return Err(Error::argument(
                NAME,
                format!("the gathered width {padded} is below the vocabulary {vocabulary}"),
            ));
        }
        args.gathered.require_rank(NAME, 2)?;
        let rows = args.gathered.dim(0);
        args.gathered
            .require_row(NAME, args.gathered.dtype, padded)?;
        let ranks = u64::from(args.ranks);
        if ranks == 0
            || !padded.is_multiple_of(ranks)
            || vocabulary.div_ceil(ranks) > padded / ranks
        {
            return Err(Error::argument(
                NAME,
                format!(
                    "{ranks} shards of a {padded}-column gather do not hold a vocabulary of \
                     {vocabulary}"
                ),
            ));
        }
        args.out.require_shape(NAME, &[rows, vocabulary])?;
        args.out.require_row(NAME, args.out.dtype, vocabulary)?;
        let padded_word = word(NAME, "a gathered row", padded)?;
        let vocabulary_word = word(NAME, "a vocabulary", vocabulary)?;

        if args.gathered.dtype == args.out.dtype
            && let Some(dtype_name) = match args.gathered.dtype {
                DType::F32 => Some("fp32"),
                DType::BF16 => Some("bf16"),
                DType::F16 => Some("fp16"),
                _ => None,
            }
        {
            let width_word = word(NAME, "a shard width", padded / ranks)?;
            let shard_word = word(NAME, "a vocabulary shard", vocabulary.div_ceil(ranks))?;
            let module = compute::module(&VOCAB_UNPAD_CUDA, &[("dtype", Value::of(dtype_name))])?;
            return compute::launch(
                &module,
                LaunchGrid::new([rows, ranks, 1])?,
                &mut [
                    Arg::Read(&args.gathered),
                    Arg::Write(&args.out),
                    Arg::I64(rows as i64),
                    Arg::I32(width_word as i32),
                    Arg::I32(shard_word as i32),
                    Arg::I32(vocabulary_word as i32),
                    Arg::I32(args.ranks as i32),
                ],
            );
        }

        let module = compute::module(
            &VOCAB_UNPAD,
            &[
                ("gathered_ptr", pointer(args.gathered.dtype, false)),
                ("out_ptr", pointer(args.out.dtype, false)),
                ("rows", Value::of("i64")),
                ("padded", Value::of("i32")),
                ("vocabulary", Value::of("i32")),
                ("ranks", Value::of("i32")),
                ("BLOCK", BLOCK.into()),
                ("PDL", false.into()),
                ("num_warps", 4_i64.into()),
            ],
        )?;

        compute::launch(
            &module,
            LaunchGrid::covering(rows * vocabulary, BLOCK)?,
            &mut [
                Arg::Read(&args.gathered),
                Arg::Write(&args.out),
                Arg::U64(rows),
                Arg::U32(padded_word),
                Arg::U32(vocabulary_word),
                Arg::U32(args.ranks),
            ],
        )
    }
}
