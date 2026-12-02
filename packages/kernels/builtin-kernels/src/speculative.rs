//! The kernels of a DSpark drafter's operators (`layers::ops` speculative operators): its block
//! and the block's cache slots, and the steps of its Markov chain (`kernels/speculative`).
//!
//! The greedy step of an FP32 chain (`markov_argmax`) runs fused on Blackwell for up to 64 rows
//! (`markov_argmax_sm100.cu`: the correction's product streamed through `tcgen05` beside the base
//! logits, no correction in memory), and otherwise over the correction materialized by a gather
//! of the previous tokens' embeddings and one product (`markov_argmax.cu`). The whole greedy chain
//! of a step (`markov_chain`) runs as one persistent kernel a rank on Blackwell NVSwitch
//! (`markov_chain.cu`: every depth's step and its reduction over the ranks in one launch), and
//! otherwise as one greedy step and one reduction a depth. Every other step is a Triton program
//! of `dspark.py`.

use evoserve::compute::{self, Arg, Grid, Source, Value, collective};
use evoserve::kernel::{Kernel, Op, call};
use evoserve::mesh::Axis;
use evoserve::tensor::{DType, Tensor};
use evoserve::{Error, Result, kernel_file, register};
use layers::ops::{
    BlockSlots, BlockSlotsArgs, DraftBlock, DraftBlockArgs, Gemm, GemmArgs, IndexSelect,
    IndexSelectArgs, MarkovArgmax, MarkovArgmaxArgs, MarkovChain, MarkovChainArgs, MarkovCorrect,
    MarkovCorrectArgs, MarkovSample, MarkovSampleArgs, MarkovShardDraw, MarkovShardDrawArgs,
    ReduceArgmax, ReduceArgmaxArgs,
};

use crate::core::{Buffer, multicast_capable};

/// The drafter's block (`speculative/dspark.py`).
const DRAFT_BLOCK: Source = Source::Triton {
    files: &[kernel_file!("dspark.py", "speculative/dspark.py")],
    module: "dspark",
    kernel: "draft_block",
};

/// The cache slots of the drafter's block in one layer.
const BLOCK_SLOTS: Source = Source::Triton {
    files: &[kernel_file!("dspark.py", "speculative/dspark.py")],
    module: "dspark",
    kernel: "block_slots",
};

/// One depth's corrected logits on a rank's vocabulary shard.
const MARKOV_CORRECT: Source = Source::Triton {
    files: &[kernel_file!("dspark.py", "speculative/dspark.py")],
    module: "dspark",
    kernel: "markov_correct",
};

/// One depth's draw from the whole corrected logits, and its distribution.
const MARKOV_SAMPLE: Source = Source::Triton {
    files: &[kernel_file!("dspark.py", "speculative/dspark.py")],
    module: "dspark",
    kernel: "markov_sample",
};

/// One depth's draw on a rank's vocabulary shard, reduced over the ranks as the greedy step's
/// pairs.
const MARKOV_SHARD_DRAW: Source = Source::Triton {
    files: &[kernel_file!("dspark.py", "speculative/dspark.py")],
    module: "dspark",
    kernel: "markov_shard_draw",
};

/// The fused greedy step on Blackwell: a `cuda.native` module that streams the Markov head's
/// shard through 2D TMA into `tcgen05` shared memory, for 1 to 64 rows and a rank of 256.
const MARKOV_ARGMAX_SM100: Source = Source::Cuda {
    files: &[
        kernel_file!(
            "markov_argmax_sm100_build.py",
            "speculative/markov_argmax_sm100_build.py"
        ),
        kernel_file!(
            "markov_argmax_sm100.cu",
            "speculative/markov_argmax_sm100.cu"
        ),
    ],
    module: "markov_argmax_sm100_build",
};

/// The whole greedy chain in one persistent kernel a rank (`speculative/markov_chain.cu`), with
/// the NVSwitch Lamport round it shares with `all_reduce_argmax` (`collective/lamport.cuh`).
const MARKOV_CHAIN: Source = Source::Cuda {
    files: &[
        kernel_file!("markov_chain_build.py", "speculative/markov_chain_build.py"),
        kernel_file!("markov_chain.cu", "speculative/markov_chain.cu"),
        kernel_file!("markov_chain.h", "speculative/markov_chain.h"),
        kernel_file!("lamport.cuh", "collective/lamport.cuh"),
    ],
    module: "markov_chain_build",
};

/// `speculative/markov_chain.cu`'s buffer (`Fill::Zero`): 2-parity epoch-tagged 64-bit keys
/// `[parity 2][depth 8][row 64][rank 8]` (`64 KiB`), and rank-local per-depth sequence counters,
/// CTA arrival counters, and combine maxima (`4608 B`).
const MARKOV_CHAIN_BUFFER: Buffer = Buffer {
    name: "builtin-kernels/markov_chain_v2",
    bytes: 2 * 8 * 64 * 8 * 8,
    local_bytes: 256 + 8 * 64 * 8 + 256,
};

/// The ranks the fused chain reduces over (its epoch-tagged lanes are built for 2, 4 or 8).
const CHAIN_RANKS: [usize; 3] = [2, 4, 8];

/// The maximum depths and vocabulary size supported by the 14-bit-epoch / 18-bit-index packed key.
const CHAIN_MAX_DEPTHS: usize = 8;
const CHAIN_MAX_VOCAB: usize = 1 << 18;

/// The 128-column head tiles one CTA of the fused chain keeps resident: a shard of up to twice
/// the multiprocessors' tiles runs in one co-resident wave.
const CHAIN_TILES_PER_CTA: usize = 2;

/// The greedy step over a materialized correction, one cubin a kernel.
const MARKOV_ARGMAX: Source = Source::Cuda {
    files: &[
        kernel_file!(
            "markov_argmax_build.py",
            "speculative/markov_argmax_build.py"
        ),
        kernel_file!("markov_argmax.cu", "speculative/markov_argmax.cu"),
    ],
    module: "markov_argmax_build",
};

/// The most rows the fused Blackwell step computes in one launch.
const FUSED_ROWS: usize = 64;

/// The Markov rank the fused Blackwell step's tiles are built for.
const FUSED_RANK: usize = 256;

/// The tokens and logits rows one pass of a `draft_block` program scans for a row's last
/// standing token and its logits row.
const SCAN: usize = 128;

/// The vocabulary tile one pass of a `markov_sample` program reads.
const SAMPLE_BLOCK: usize = 2048;

/// A `markov_correct` program's tile: rows, vocabulary columns, and the rank's chunk.
const CORRECT_TILE: (usize, usize, usize) = (16, 128, 64);

/// Triton's pointer type of `dtype` elements.
fn pointer(dtype: DType) -> Value {
    let name = match dtype {
        DType::Bf16 => "*bf16",
        DType::F32 => "*fp32",
        DType::I32 => "*i32",
        _ => "*u32",
    };
    Value::Type {
        name,
        aligned: false,
    }
}

/// The launch type of a 64-bit integer argument.
const INTEGER: Value = Value::Type {
    name: "i64",
    aligned: false,
};

/// Refuses `tensor`, the operand `name` of `operator`, unless it holds `dtype` elements and is
/// unit-strided along its last axis with rows of `row_stride` elements where it has rows.
fn operand(operator: &str, name: &str, tensor: &Tensor, dtype: DType) -> Result<()> {
    let strides = tensor.strides();
    let unit = strides.last().is_none_or(|stride| *stride == 1);
    if tensor.dtype() != dtype || !unit {
        return Err(Error::new(format!(
            "{operator}: {name} are {} {:?} at {strides:?}, unit-strided {} rows expected",
            tensor.dtype().name(),
            tensor.shape(),
            dtype.name()
        )));
    }
    Ok(())
}

/// Whether the active device supports Blackwell (`sm_100+`) `tcgen05` kernels.
fn is_sm100() -> Result<bool> {
    Ok(compute::properties()?.capability >= (10, 0))
}

/// The multiprocessors of the active device.
fn multiprocessors() -> Result<usize> {
    Ok(usize::try_from(compute::properties()?.multiprocessors)
        .unwrap_or(1)
        .max(1))
}

/// The CTAs one row of the unfused greedy step is split over: enough to fill idle
/// multiprocessors when the rows leave them, one when the rows saturate the device's bandwidth.
fn argmax_parts(rows: usize, columns: usize) -> Result<usize> {
    if rows == 0 || columns < 4096 {
        return Ok(1);
    }
    let parts = (multiprocessors()? / rows).clamp(1, (columns / 1024).clamp(1, 16));
    Ok(if parts >= 4 { parts } else { 1 })
}

/// `markov_argmax`: fused on Blackwell for up to 64 rows of rank 256, otherwise over the
/// correction one gather and one product materialize.
struct MarkovGreedy;

impl Kernel<MarkovArgmax> for MarkovGreedy {
    fn launch(&self, a: MarkovArgmaxArgs<'_>) -> Result<()> {
        let rows = a.prev.len();
        if rows == 0 {
            return Ok(());
        }
        let stride = a.base.width();
        let rank = a.embed.width();
        let vocabulary = a.embed.len();
        if a.columns > stride || a.columns > a.head.len() || a.head.width() != rank {
            return Err(Error::new(format!(
                "{}: {} held columns of a shard of {stride} over a head of {:?} and an \
                 embedding of {:?}",
                MarkovArgmax::NAME,
                a.columns,
                a.head.shape(),
                a.embed.shape()
            )));
        }
        if is_sm100()?
            && rows <= FUSED_ROWS
            && rank == FUSED_RANK
            && a.columns > 0
            && vocabulary > 0
            && a.depths > 0
            && a.depth < a.depths
            && a.embed.dtype() == DType::Bf16
            && a.prev.dtype() == DType::U32
            && a.head.dtype() == DType::Bf16
            && a.base.dtype() == DType::F32
            && a.best.dtype() == DType::I32
        {
            // Every tile height fits two CTAs a multiprocessor, so capping the parts at twice the
            // multiprocessors runs a shard of up to that many 128-column tiles in one wave.
            let tiles = a.columns.div_ceil(128);
            let parts = tiles
                .min(multiprocessors()?.saturating_mul(2))
                .clamp(1, 512);
            let mut partial = Tensor::temporary(&[rows, parts, 2], DType::I32);
            let module = compute::module(
                MARKOV_ARGMAX_SM100,
                &[
                    ("kernel", Value::Text(MarkovArgmax::NAME)),
                    ("rounded", Value::Bool(a.rounded != 0)),
                ],
            )?;
            return compute::launch(
                &module,
                Grid::linear(1),
                &mut [
                    Arg::Read(a.embed),
                    Arg::Read(a.prev),
                    Arg::Read(a.head),
                    Arg::Read(a.base),
                    Arg::Write(&mut partial),
                    Arg::Write(a.best),
                    Arg::from(rows),
                    Arg::from(stride),
                    Arg::from(a.columns),
                    Arg::from(a.first),
                    Arg::from(a.depth),
                    Arg::from(a.depths),
                    Arg::from(vocabulary),
                    Arg::from(parts),
                ],
            );
        }

        // The correction materialized: the previous tokens' embeddings, then their product with
        // the shard's head rows in FP32.
        let mut latent = Tensor::temporary(&[rows, rank], a.embed.dtype());
        call::<IndexSelect>(IndexSelectArgs {
            x: a.embed,
            indices: a.prev,
            out: &mut latent,
        })?;
        let mut correction = Tensor::temporary(&[rows, a.head.len()], DType::F32);
        call::<Gemm>(GemmArgs::nxk(&latent, a.head, &mut correction))?;
        drop(latent);

        let rounded = a.rounded != 0;
        let parts = argmax_parts(rows, a.columns)?;
        let kernel = |name: &'static str, uses_rounded: bool| {
            if uses_rounded {
                compute::module(
                    MARKOV_ARGMAX,
                    &[
                        ("KERNEL", Value::Text(name)),
                        ("rounded", Value::Bool(rounded)),
                    ],
                )
            } else {
                compute::module(MARKOV_ARGMAX, &[("KERNEL", Value::Text(name))])
            }
        };
        if parts > 1 {
            let mut partial = Tensor::temporary(&[rows, parts, 2], DType::I32);
            compute::launch(
                &kernel("evoserve_markov_local_argmax_part", true)?,
                Grid {
                    blocks: [rows, parts, 1],
                },
                &mut [
                    Arg::Read(a.base),
                    Arg::Read(&correction),
                    Arg::Write(&mut partial),
                    Arg::from(stride),
                    Arg::from(a.columns),
                    Arg::from(a.first),
                    Arg::from(a.depth),
                    Arg::from(a.depths),
                    Arg::from(parts),
                ],
            )?;
            return compute::launch(
                &kernel("evoserve_markov_reduce_parts", false)?,
                Grid::linear(rows),
                &mut [Arg::Read(&partial), Arg::Write(a.best), Arg::from(parts)],
            );
        }
        compute::launch(
            &kernel("evoserve_markov_local_argmax", true)?,
            Grid::linear(rows),
            &mut [
                Arg::Read(a.base),
                Arg::Read(&correction),
                Arg::Write(a.best),
                Arg::from(stride),
                Arg::from(a.columns),
                Arg::from(a.first),
                Arg::from(a.depth),
                Arg::from(a.depths),
            ],
        )
    }
}

/// `markov_correct` on its Triton program, one program a tile of rows and columns.
struct MarkovCorrection;

impl Kernel<MarkovCorrect> for MarkovCorrection {
    fn launch(&self, a: MarkovCorrectArgs<'_>) -> Result<()> {
        const NAME: &str = MarkovCorrect::NAME;
        let rows = a.prev.len();
        let stride = a.out.width();
        let rank = a.embed.width();
        operand(NAME, "the embeddings", a.embed, DType::Bf16)?;
        operand(NAME, "the head rows", a.head, DType::Bf16)?;
        operand(NAME, "the base logits", a.base, DType::F32)?;
        operand(NAME, "the corrected logits", a.out, DType::F32)?;
        if a.base.width() != stride
            || a.base.len() < rows * a.depths
            || a.columns > stride
            || a.head.width() != rank
            || a.depth >= a.depths
        {
            return Err(Error::new(format!(
                "{NAME}: base logits {:?} of depth {} of {} for {rows} rows of {stride} columns",
                a.base.shape(),
                a.depth,
                a.depths
            )));
        }
        if rows == 0 || stride == 0 {
            return Ok(());
        }

        let (block_m, block_n, block_k) = CORRECT_TILE;
        let module = compute::module(
            MARKOV_CORRECT,
            &[
                ("embed", pointer(DType::Bf16)),
                ("prev", pointer(DType::U32)),
                ("head", pointer(DType::Bf16)),
                ("base", pointer(DType::F32)),
                ("out", pointer(DType::F32)),
                ("rows", INTEGER),
                ("stride", INTEGER),
                ("columns", INTEGER),
                ("depth", INTEGER),
                ("depths", INTEGER),
                ("RANK", Value::from(rank)),
                ("ROUND", Value::Bool(a.rounded != 0)),
                ("BLOCK_M", Value::from(block_m)),
                ("BLOCK_N", Value::from(block_n)),
                ("BLOCK_K", Value::from(block_k.min(rank))),
                ("PDL", Value::Bool(true)),
                ("num_warps", Value::Integer(4)),
            ],
        )?;
        compute::launch(
            &module,
            Grid::new([stride.div_ceil(block_n), rows.div_ceil(block_m), 1]),
            &mut [
                Arg::Read(a.embed),
                Arg::Read(a.prev),
                Arg::Read(a.head),
                Arg::Read(a.base),
                Arg::Write(a.out),
                Arg::from(rows),
                Arg::from(stride),
                Arg::from(a.columns),
                Arg::from(a.depth),
                Arg::from(a.depths),
            ],
        )
    }
}

/// `markov_sample` on its Triton program, one program a row.
struct MarkovDraw;

impl Kernel<MarkovSample> for MarkovDraw {
    fn launch(&self, a: MarkovSampleArgs<'_>) -> Result<()> {
        const NAME: &str = MarkovSample::NAME;
        let [rows, vocabulary] = a.logits.shape()[..] else {
            return Err(Error::new(format!(
                "{NAME}: logits {:?}, [rows, vocabulary] expected",
                a.logits.shape()
            )));
        };
        operand(NAME, "the logits", a.logits, DType::F32)?;
        operand(NAME, "the temperatures", a.temperatures, DType::F32)?;
        operand(NAME, "the uniforms", a.uniforms, DType::F32)?;
        operand(NAME, "the tokens", a.tokens, DType::U32)?;
        let keeps = a.keeps != 0;
        let row_stride = match keeps {
            true => {
                operand(NAME, "the distributions", a.distributions, DType::F32)?;
                let shape = a.distributions.shape();
                if shape.first() != Some(&rows) || shape.last().is_none_or(|w| *w < vocabulary) {
                    return Err(Error::new(format!(
                        "{NAME}: distributions {shape:?} for {rows} rows of {vocabulary}"
                    )));
                }
                a.distributions.strides()[0]
            }
            false => 0,
        };
        if [a.temperatures.len(), a.uniforms.len(), a.tokens.len()] != [rows; 3] {
            return Err(Error::new(format!(
                "{NAME}: {} temperatures, {} uniforms and {} tokens for {rows} rows",
                a.temperatures.len(),
                a.uniforms.len(),
                a.tokens.len()
            )));
        }
        if rows == 0 {
            return Ok(());
        }

        let module = compute::module(
            MARKOV_SAMPLE,
            &[
                ("logits", pointer(DType::F32)),
                ("temperatures", pointer(DType::F32)),
                ("uniforms", pointer(DType::F32)),
                ("distributions", pointer(DType::F32)),
                ("tokens", pointer(DType::U32)),
                ("vocabulary", INTEGER),
                ("row_stride", INTEGER),
                ("KEEPS", Value::Bool(keeps)),
                ("BLOCK", Value::from(SAMPLE_BLOCK)),
                ("PDL", Value::Bool(true)),
                ("num_warps", Value::Integer(8)),
            ],
        )?;
        compute::launch(
            &module,
            Grid::linear(rows),
            &mut [
                Arg::Read(a.logits),
                Arg::Read(a.temperatures),
                Arg::Read(a.uniforms),
                Arg::Write(a.distributions),
                Arg::Write(a.tokens),
                Arg::from(vocabulary),
                Arg::from(row_stride),
            ],
        )
    }
}

/// `markov_shard_draw` on its Triton program, one program a row.
struct ShardDraw;

impl Kernel<MarkovShardDraw> for ShardDraw {
    fn launch(&self, a: MarkovShardDrawArgs<'_>) -> Result<()> {
        const NAME: &str = MarkovShardDraw::NAME;
        let [rows, stride] = a.logits.shape()[..] else {
            return Err(Error::new(format!(
                "{NAME}: logits {:?}, [rows, stride] expected",
                a.logits.shape()
            )));
        };
        operand(NAME, "the logits", a.logits, DType::F32)?;
        operand(NAME, "the temperatures", a.temperatures, DType::F32)?;
        operand(NAME, "the uniforms", a.uniforms, DType::F32)?;
        operand(NAME, "the best pairs", a.best, DType::I32)?;
        if [a.temperatures.len(), a.uniforms.len(), a.best.len()] != [rows; 3]
            || a.best.shape().last() != Some(&2)
            || a.columns > stride
        {
            return Err(Error::new(format!(
                "{NAME}: {} temperatures, {} uniforms and best {:?} for {rows} rows of {} \
                 columns held of {stride}",
                a.temperatures.len(),
                a.uniforms.len(),
                a.best.shape(),
                a.columns
            )));
        }
        if rows == 0 {
            return Ok(());
        }

        let module = compute::module(
            MARKOV_SHARD_DRAW,
            &[
                ("logits", pointer(DType::F32)),
                ("temperatures", pointer(DType::F32)),
                ("uniforms", pointer(DType::F32)),
                ("best", pointer(DType::I32)),
                ("stride", INTEGER),
                ("columns", INTEGER),
                ("first", INTEGER),
                ("BLOCK", Value::from(SAMPLE_BLOCK)),
                ("PDL", Value::Bool(true)),
                ("num_warps", Value::Integer(8)),
            ],
        )?;
        compute::launch(
            &module,
            Grid::linear(rows),
            &mut [
                Arg::Read(a.logits),
                Arg::Read(a.temperatures),
                Arg::Read(a.uniforms),
                Arg::Write(a.best),
                Arg::from(stride),
                Arg::from(a.columns),
                Arg::from(a.first),
            ],
        )
    }
}

/// `draft_block` on its Triton program, one program a row.
struct Block;

impl Kernel<DraftBlock> for Block {
    fn launch(&self, a: DraftBlockArgs<'_>) -> Result<()> {
        const NAME: &str = DraftBlock::NAME;
        let rows = a.anchors.len();
        let tokens = a.positions.len();
        let width = a.ids.width();
        let verify = a.commit.is_bound();
        let columns = match a.parameters.shape()[..] {
            [_, columns] => columns,
            _ => 0,
        };
        // The step's draft draws, after each token's two; a step that lends no draws (a greedy
        // drafter reads none) holds none.
        let draws = match a.draws.is_bound() {
            true => match a.draws.shape()[..] {
                [stages, _] => stages.saturating_sub(2),
                _ => 0,
            },
            false => 0,
        };
        // The uniforms the step's draws hold: a step of a deployment that draws no drafts
        // holds none, and its rows' uniforms are left unwritten.
        let uniforms = match a.uniforms.shape()[..] {
            [depths, held] if held == rows => depths.min(draws),
            _ => usize::MAX,
        };
        if width == 0
            || a.ids.len() != rows
            || a.offsets.len() != rows + 1
            || a.block_offsets.len() != rows + 1
            || uniforms == usize::MAX
        {
            return Err(Error::new(format!(
                "{NAME}: blocks {:?} of {rows} rows of offsets {:?}, uniforms {:?} of draws {:?}: \
                 a block of at least one token and [depths, rows] uniforms expected",
                a.ids.shape(),
                a.offsets.shape(),
                a.uniforms.shape(),
                a.draws.shape()
            )));
        }
        if rows == 0 {
            return Ok(());
        }

        // Unbound operands are read through a stand-in no masked load dereferences.
        let commit = match verify {
            true => a.commit,
            false => a.positions,
        };
        let parameters = match columns {
            0 => a.positions,
            _ => a.parameters,
        };
        let draws_operand = match draws {
            0 => a.positions,
            _ => a.draws,
        };
        let module = compute::module(
            DRAFT_BLOCK,
            &[
                ("positions", pointer(DType::I32)),
                ("offsets", pointer(DType::U32)),
                ("logits", pointer(DType::U32)),
                ("chosen", pointer(DType::U32)),
                ("commit", pointer(DType::U32)),
                ("following", pointer(DType::U32)),
                ("parameters", pointer(DType::F32)),
                ("draws", pointer(DType::F32)),
                ("anchors", pointer(DType::U32)),
                ("ids", pointer(DType::U32)),
                ("block_positions", pointer(DType::I32)),
                ("lengths", pointer(DType::U32)),
                ("block_offsets", pointer(DType::U32)),
                ("queries", pointer(DType::U32)),
                ("temperatures", pointer(DType::F32)),
                ("uniforms", pointer(DType::F32)),
                ("parents", pointer(DType::I32)),
                ("rows_count", INTEGER),
                ("tokens", INTEGER),
                ("logits_count", INTEGER),
                ("columns", INTEGER),
                ("mask", INTEGER),
                ("vocabulary", INTEGER),
                ("width", INTEGER),
                ("WIDTH", Value::from(width.next_power_of_two())),
                ("DRAWS", Value::from(uniforms)),
                ("VERIFY", Value::Bool(verify)),
                ("SCAN", Value::from(SCAN)),
                ("PDL", Value::Bool(true)),
                ("num_warps", Value::Integer(1)),
            ],
        )?;
        compute::launch(
            &module,
            Grid::linear(rows),
            &mut [
                Arg::Read(a.positions),
                Arg::Read(a.offsets),
                Arg::Read(a.logits),
                Arg::Read(a.chosen),
                Arg::Read(commit),
                Arg::Read(a.following),
                Arg::Read(parameters),
                Arg::Read(draws_operand),
                Arg::Write(a.anchors),
                Arg::Write(a.ids),
                Arg::Write(a.block_positions),
                Arg::Write(a.lengths),
                Arg::Write(a.block_offsets),
                Arg::Write(a.queries),
                Arg::Write(a.temperatures),
                Arg::Write(a.uniforms),
                Arg::Write(a.parents),
                Arg::from(rows),
                Arg::from(tokens),
                Arg::from(a.logits.len()),
                Arg::from(columns),
                Arg::from(a.mask),
                Arg::from(a.vocabulary),
                Arg::from(width),
            ],
        )
    }
}

/// `block_slots` on its Triton program, one program a row.
struct Slots;

impl Kernel<BlockSlots> for Slots {
    fn launch(&self, a: BlockSlotsArgs<'_>) -> Result<()> {
        const NAME: &str = BlockSlots::NAME;
        let [rows, pages] = a.tables.shape()[..] else {
            return Err(Error::new(format!(
                "{NAME}: page tables {:?}, [rows, pages] expected",
                a.tables.shape()
            )));
        };
        let width = a.positions.width();
        if a.writable.shape() != a.tables.shape()
            || a.positions.len() != rows
            || a.slots.shape() != a.positions.shape()
            || a.queries.len() != rows
            || width == 0
            || a.page == 0
        {
            return Err(Error::new(format!(
                "{NAME}: tables {:?} and writable bits {:?} of {} positions a page for blocks \
                 {:?} and slots {:?}",
                a.tables.shape(),
                a.writable.shape(),
                a.page,
                a.positions.shape(),
                a.slots.shape()
            )));
        }
        if rows == 0 {
            return Ok(());
        }

        let module = compute::module(
            BLOCK_SLOTS,
            &[
                ("tables", pointer(DType::U32)),
                ("writable", pointer(DType::U32)),
                ("block_positions", pointer(DType::I32)),
                ("queries", pointer(DType::U32)),
                ("slots", pointer(DType::U32)),
                ("pages", INTEGER),
                ("page", INTEGER),
                ("width", INTEGER),
                ("WIDTH", Value::from(width.next_power_of_two())),
                ("PDL", Value::Bool(true)),
                ("num_warps", Value::Integer(1)),
            ],
        )?;
        compute::launch(
            &module,
            Grid::linear(rows),
            &mut [
                Arg::Read(a.tables),
                Arg::Read(a.writable),
                Arg::Read(a.positions),
                Arg::Read(a.queries),
                Arg::Write(a.slots),
                Arg::from(pages),
                Arg::from(a.page),
                Arg::from(width),
            ],
        )
    }
}

/// `markov_chain`: one persistent kernel a rank where the device reaches its peers through
/// NVSwitch multicast and the chain fits it (Blackwell, rank 256, up to 64 rows, a shard of up to
/// twice the multiprocessors' 128-column tiles, 2, 4 or 8 ranks), otherwise one
/// [`MarkovArgmax`] step and one reduction of its pairs over the axis a depth.
struct Chain;

impl Kernel<MarkovChain> for Chain {
    fn launch(&self, a: MarkovChainArgs<'_>) -> Result<()> {
        const NAME: &str = MarkovChain::NAME;
        let rows = a.anchors.len();
        let stride = a.base.width();
        let rank = a.embed.width();
        let vocabulary = a.embed.len();
        operand(NAME, "the embeddings", a.embed, DType::Bf16)?;
        operand(NAME, "the head rows", a.head, DType::Bf16)?;
        operand(NAME, "the base logits", a.base, DType::F32)?;
        operand(NAME, "the anchors", a.anchors, DType::U32)?;
        operand(NAME, "the drafts", a.drafts, DType::U32)?;
        if a.drafts.shape() != [rows, a.depths]
            || a.base.len() < rows * a.depths
            || a.columns > stride
            || a.columns > a.head.len()
            || a.head.width() != rank
        {
            return Err(Error::new(format!(
                "{NAME}: drafts {:?} of {rows} rows and {} depths over base logits {:?}, \
                 {} held columns and a head of {:?}",
                a.drafts.shape(),
                a.depths,
                a.base.shape(),
                a.columns,
                a.head.shape()
            )));
        }
        if rows == 0 || a.depths == 0 {
            return Ok(());
        }
        let axis = Axis::of(a.axis as u32)
            .ok_or_else(|| Error::new(format!("{NAME}: unknown axis {}", a.axis)))?;

        // The buffer is reserved whenever the device could run the fused chain, whatever the
        // call's rows, so every forward of the model reserves alike.
        let fused = is_sm100()? && multicast_capable()? && CHAIN_RANKS.contains(&a.ranks);
        let buffer = match fused {
            true => MARKOV_CHAIN_BUFFER.reserve(axis)?,
            false => None,
        };
        let fits = rows <= FUSED_ROWS
            && rank == FUSED_RANK
            && a.depths <= CHAIN_MAX_DEPTHS
            && vocabulary <= CHAIN_MAX_VOCAB
            && a.first + a.columns <= CHAIN_MAX_VOCAB
            && a.columns > 0
            && a.columns.div_ceil(128) <= CHAIN_TILES_PER_CTA * multiprocessors()?;
        if let Some(mut buffer) = buffer.filter(|_| fits) {
            let module = compute::module(MARKOV_CHAIN, &[])?;
            let (region, local) = (buffer.unicast.len(), buffer.local.len());
            return collective::launch(
                axis,
                &module,
                Grid::linear(1),
                &mut [
                    Arg::Read(a.embed),
                    Arg::Read(a.anchors),
                    Arg::Read(a.head),
                    Arg::Read(a.base),
                    Arg::Write(a.drafts),
                    Arg::Write(&mut buffer.unicast),
                    Arg::Write(&mut buffer.multicast),
                    Arg::Write(&mut buffer.local),
                    Arg::from(region),
                    Arg::from(local),
                    Arg::from(buffer.rank),
                    Arg::from(buffer.ranks),
                    Arg::from(rows),
                    Arg::from(stride),
                    Arg::from(a.columns),
                    Arg::from(a.first),
                    Arg::from(a.depths),
                    Arg::from(vocabulary),
                    Arg::from(a.rounded),
                ],
            );
        }

        // One step and one reduction a depth, each depth's drafts a row of `[depths, rows]`
        // written into `drafts` transposed at the end.
        let by_depth = Tensor::temporary(&[a.depths, rows], DType::U32);
        for depth in 0..a.depths {
            let mut best = Tensor::temporary(&[rows, 2], DType::I32);
            let before;
            let prev = match depth {
                0 => a.anchors,
                _ => {
                    before = by_depth.narrow(0, depth - 1, 1)?.reshape(&[rows])?;
                    &before
                }
            };
            call::<MarkovArgmax>(MarkovArgmaxArgs {
                embed: a.embed,
                prev,
                head: a.head,
                base: a.base,
                best: &mut best,
                columns: a.columns,
                first: a.first,
                depth,
                depths: a.depths,
                rounded: a.rounded,
            })?;
            let gathered;
            let all = match a.ranks {
                0 | 1 => &best,
                ranks => {
                    let mut all = Tensor::temporary(&[rows, 2 * ranks], DType::I32);
                    collective::all_gather(axis, &best, &mut all)?;
                    gathered = all;
                    &gathered
                }
            };
            let mut tokens = by_depth.narrow(0, depth, 1)?.reshape(&[rows])?;
            call::<ReduceArgmax>(ReduceArgmaxArgs {
                all_best: all,
                out_tok: &mut tokens,
                ranks: a.ranks.max(1),
                vocab: vocabulary,
            })?;
        }
        crate::triton::copy(&by_depth.transpose(0, 1)?, a.drafts)
    }
}

pub(crate) fn register() {
    register::kernel::<MarkovArgmax>("", MarkovGreedy);
    register::kernel::<MarkovChain>("", Chain);
    register::kernel::<MarkovCorrect>("", MarkovCorrection);
    register::kernel::<MarkovSample>("", MarkovDraw);
    register::kernel::<MarkovShardDraw>("", ShardDraw);
    register::kernel::<DraftBlock>("", Block);
    register::kernel::<BlockSlots>("", Slots);
}
