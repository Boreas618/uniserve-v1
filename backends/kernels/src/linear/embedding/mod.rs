//! `embedding`'s kernel: a Triton program that gathers the vocabulary rows of a block of tokens
//! from this rank's shard, writing zeros for a token another shard holds.

use ops::compute::{self, Arg, File, Source, Value};
use ops::embedding::{self, Embedding};
use ops::{Error, Kernel, LaunchGrid, Registry, Result};
use tensor::DType;

use crate::triton::pointer;

const EMBEDDING: Source = Source::Triton {
    files: &[File {
        path: "embedding.py",
        text: include_str!("embedding.py"),
    }],
    module: "embedding",
    kernel: "_embedding_kernel",
};

/// Tokens one program gathers.
const TOKENS: u64 = 8;

/// The elements of a row one program copies at a time.
const TILE: u64 = 256;

pub(crate) fn register(registry: &mut Registry) {
    registry.kernel::<Embedding, _>(crate::PACKAGE, "", EmbeddingTriton);
}

/// `embedding` on its Triton program.
struct EmbeddingTriton;

impl Kernel<Embedding> for EmbeddingTriton {
    fn launch(&self, args: embedding::Args) -> Result<()> {
        const NAME: &str = "embedding";

        if !matches!(args.ids.dtype, DType::U32 | DType::I32 | DType::I64) {
            return Err(Error::argument(
                NAME,
                format!(
                    "expected u32, i32 or i64 ids, found {}",
                    args.ids.dtype.as_str()
                ),
            ));
        }
        args.ids.require_rank(NAME, 1)?;
        let tokens = args.ids.dim(0);
        let dtype = args.weight.dtype;
        args.weight.require_rank(NAME, 2)?;
        let (rows, hidden) = (args.weight.dim(0), args.weight.dim(1));
        args.weight.require_row(NAME, dtype, hidden)?;
        args.out.require_shape(NAME, &[tokens, hidden])?;
        args.out.require_row(NAME, dtype, hidden)?;
        let words = u32::try_from(hidden).ok().zip(u32::try_from(rows).ok());
        let (hidden_word, rows_word) = words
            .filter(|(hidden, rows)| i32::try_from(*hidden).is_ok() && i32::try_from(*rows).is_ok())
            .ok_or_else(|| {
                Error::argument(
                    NAME,
                    format!("a shard of {rows} rows of {hidden} exceeds an i32"),
                )
            })?;

        let module = compute::module(
            &EMBEDDING,
            &[
                ("ids_ptr", pointer(args.ids.dtype, false)),
                ("weight_ptr", pointer(dtype, false)),
                ("out_ptr", pointer(dtype, false)),
                ("tokens", Value::of("i64")),
                ("hidden", Value::of("i32")),
                ("first", Value::of("i32")),
                ("rows", Value::of("i32")),
                ("BLOCK", TOKENS.into()),
                ("TILE", TILE.into()),
                ("PDL", false.into()),
                ("num_warps", 4_i64.into()),
            ],
        )?;

        compute::launch(
            &module,
            LaunchGrid::covering(tokens, TOKENS)?,
            &mut [
                Arg::Read(&args.ids),
                Arg::Read(&args.weight),
                Arg::Write(&args.out),
                Arg::U64(tokens),
                Arg::U32(hidden_word),
                Arg::U32(args.first),
                Arg::U32(rows_word),
            ],
        )
    }
}
