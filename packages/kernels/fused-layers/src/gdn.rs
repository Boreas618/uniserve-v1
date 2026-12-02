//! A gated delta + routed experts layer step over hyper-connected streams on one of four ranks of
//! a tensor split, as a chain of native CUDA kernels (`kernels/gdn/chain.cu`), and the packing of
//! its weights at open (`kernels/gdn/pack.cu`).
//!
//! The chain's kernels hand over through programmatic dependent launch and perform both of the
//! layer's all-reduces themselves, through the layer's symmetric buffer on the tensor axis
//! (`collective::symmetric`, every 16-bit word armed with `-0.0`, the value "not arrived" of
//! their Lamport protocol). A step is one collective launch of the whole chain on the forward's
//! stream; the state writes run in it after the routed block's read of the streams.
//!
//! The kernels are written for this shape of the layer on each rank: four residual streams of
//! 2560 and a stream gate of rank 320; 4 key heads and 12 value heads of 128, a convolution of
//! width 4; 512 experts of which 10 are routed a token, 160 of each expert's intermediate
//! columns and 160 of the shared expert's; NVFP4 experts; up to 256 tokens a step in requests of
//! 1 to 4 positions. A call of another shape is refused.

use evoserve::compute::{self, Arg, Grid, Source, collective};
use evoserve::context::{self, Field};
use evoserve::kernel::Kernel;
use evoserve::mesh::Axis;
use evoserve::tensor::{DType, Tensor};
use evoserve::{Error, Result, register};
use layers::ops::{
    GatedDeltaMoe, GatedDeltaMoeArgs, GatedDeltaMoePack, GatedDeltaMoePackArgs, MATRICES, WINDOW,
};

/// The residual streams and their width, the stream gate's rank.
const STREAMS: usize = 4;
const HIDDEN: usize = 2560;
const RANK: usize = 320;
/// The rank's convolution channels (4 query, 4 key, 12 value heads of 128), value width, value
/// heads, head width and the convolution's width.
const CHANNELS: usize = 2560;
const VALUES: usize = 1536;
const VALUE_HEADS: usize = 12;
const HEAD: usize = 128;
const WIDTH: usize = 4;
/// The routed experts, the rank's columns of each expert's and of the shared expert's width.
const EXPERTS: usize = 512;
const COLUMNS: usize = 160;
/// The most tokens of a step and the most positions of a request in one.
const TOKENS: usize = 256;
const SPAN: usize = 4;

/// Bytes of one layer's packed weights (`weights.cuh`'s `kW.total`), main-chain scratch
/// (`common.cuh`'s `kL.total`), and snapshot handoff scratch (`common.cuh`'s `kS.total`); the
/// modules refuse any other.
const WEIGHT_BYTES: usize = 454_136_064;
const SCRATCH_BYTES: usize = 55_754_752;
const SNAP_SCRATCH_BYTES: usize = 16_912_384;

/// The layer's symmetric buffer: the chain's two all-reduces, each `[4 ranks][256 tokens][2560]`
/// BF16, and one MiB, every 16-bit word armed with `-0.0`.
const SYMMETRIC: &str = "fused-layers/gdn";
const SYMMETRIC_BYTES: usize = 2 * 4 * TOKENS * HIDDEN * 2 + (1 << 20);
const SENTINEL: u16 = 0x8000;

/// The chain's launch parts (`gdn_layer.h`'s `part`).
const PART_WHOLE: usize = 0;
const PART_HEAD: usize = 1;
const PART_SNAP: usize = 2;
const PART_TAIL: usize = 3;

const CHAIN: Source = Source::Cuda {
    files: &[
        evoserve::kernel_file!("build.py", "gdn/chain_build.py"),
        evoserve::kernel_file!("chain.cu", "gdn/chain.cu"),
        evoserve::kernel_file!("common.cuh", "gdn/common.cuh"),
        evoserve::kernel_file!("tc.cuh", "gdn/tc.cuh"),
        evoserve::kernel_file!("weights.cuh", "gdn/weights.cuh"),
        evoserve::kernel_file!("gdn_layer.h", "gdn/gdn_layer.h"),
    ],
    module: "build",
};

const PACK: Source = Source::Cuda {
    files: &[
        evoserve::kernel_file!("build.py", "gdn/pack_build.py"),
        evoserve::kernel_file!("pack.cu", "gdn/pack.cu"),
        evoserve::kernel_file!("weights.cuh", "gdn/weights.cuh"),
        evoserve::kernel_file!("pack.h", "gdn/pack.h"),
    ],
    module: "build",
};

/// Refuses `tensor` unless it is `shape` of `dtype`, contiguous.
fn expect(
    operator: &str,
    name: &str,
    tensor: &Tensor,
    shape: &[usize],
    dtype: DType,
) -> Result<()> {
    let contiguous = {
        let mut stride = 1;
        let mut strides = vec![0; shape.len()];
        for (axis, extent) in shape.iter().enumerate().rev() {
            strides[axis] = stride;
            stride *= extent;
        }
        tensor.strides() == strides
    };
    if tensor.shape() != shape || tensor.dtype() != dtype || !contiguous {
        return Err(Error::new(format!(
            "{operator}: {name} is {:?} {:?} at strides {:?}, contiguous {shape:?} {dtype:?} expected",
            tensor.shape(),
            tensor.dtype(),
            tensor.strides()
        )));
    }
    Ok(())
}

/// Refuses an output `tensor` unless it is `shape` of BF16. An output is a step temporary whose
/// storage this launch makes (`Tensor::temporary`, contiguous by construction): before the launch
/// it has no storage, so its extents and type are what can be checked, not its strides.
fn expect_made(operator: &str, name: &str, tensor: &Tensor, shape: &[usize]) -> Result<()> {
    if tensor.shape() != shape || tensor.dtype() != DType::Bf16 {
        return Err(Error::new(format!(
            "{operator}: {name} is {:?} {:?}, {shape:?} BF16 expected",
            tensor.shape(),
            tensor.dtype()
        )));
    }
    Ok(())
}

/// The requests of a lent field and its step's span, refusing a step the chain does not serve.
fn step(operator: &str, field: &Field, tokens: usize) -> Result<(usize, usize)> {
    let requests = field.lengths.len();
    let span = field.span;
    if !(1..=SPAN).contains(&span) || requests * span != tokens || tokens > TOKENS {
        return Err(Error::new(format!(
            "{operator}: a step of {tokens} tokens in {requests} requests of span {span}; the layer \
             serves steps of up to {TOKENS} tokens in requests of 1 to {SPAN} positions each"
        )));
    }
    for (name, column, length, dtype) in [
        ("lengths", &field.lengths, requests, DType::U32),
        ("queries", &field.queries, requests, DType::U32),
        ("checkpoints", &field.checkpoints, requests, DType::U32),
        ("pages", &field.pages, requests, DType::I64),
        (
            "checkpoint_pages",
            &field.checkpoint_pages,
            requests,
            DType::I64,
        ),
    ] {
        if column.shape() != [length] || column.dtype() != dtype {
            return Err(Error::new(format!(
                "{operator}: the field's {name} is {:?} {:?}, [{length}] {dtype:?} expected",
                column.shape(),
                column.dtype()
            )));
        }
    }
    Ok((requests, span))
}

/// The page-after-each-token column the chain reads and whether it reads it: the lent column in
/// a verification, otherwise the pages column, which it then never reads.
fn token_pages(field: &Field, tokens: usize) -> Result<(&Tensor, usize)> {
    // Handle zero is the unbound tensor: the step keeps no state after each token.
    if field.token_pages.handle() == 0 {
        return Ok((&field.pages, 0));
    }
    if field.token_pages.shape() != [tokens] || field.token_pages.dtype() != DType::I64 {
        return Err(Error::new(format!(
            "gated_delta_moe: the field names pages for {:?} tokens, [{tokens}] I64 expected",
            field.token_pages.shape()
        )));
    }
    Ok((&field.token_pages, 1))
}

/// `gated_delta_moe` as the layer chain (`chain.cu`), on devices with tensor memory and a tensor
/// axis of four ranks that meet through a symmetric buffer.
struct ChainLayer;

impl Kernel<GatedDeltaMoe> for ChainLayer {
    fn launch(&self, a: GatedDeltaMoeArgs<'_>) -> Result<()> {
        const NAME: &str = "gated_delta_moe";
        let axis = Axis::of(a.axis as u32)
            .ok_or_else(|| Error::new(format!("{NAME}: unknown axis {}", a.axis)))?;
        let tokens = a.streams.len();
        let width = STREAMS * HIDDEN;
        expect(NAME, "streams", a.streams, &[tokens, width], DType::Bf16)?;
        expect(NAME, "output", a.output, &[tokens, HIDDEN], DType::Bf16)?;
        expect(NAME, "logits", a.logits, &[tokens, STREAMS], DType::Bf16)?;
        expect(NAME, "weights", a.weights, &[WEIGHT_BYTES], DType::U8)?;
        expect_made(NAME, "streams_out", a.streams_out, &[tokens, width])?;
        expect_made(NAME, "output_out", a.output_out, &[tokens, HIDDEN])?;
        expect_made(NAME, "logits_out", a.logits_out, &[tokens, STREAMS])?;
        let properties = compute::properties()?;
        if properties.capability != (10, 0) {
            return Err(Error::new(format!(
                "{NAME}: the layer chain runs on compute capability 10.0, not {:?}",
                properties.capability
            )));
        }

        // The buffer is reserved on every call, whatever its shape, so the profile run reserves
        // it before any capture.
        let mut buffer = collective::symmetric(
            axis,
            SYMMETRIC,
            SYMMETRIC_BYTES,
            0,
            collective::Fill::Bits16(SENTINEL),
        )?
        .ok_or_else(|| {
            Error::new(format!(
                "{NAME}: the axis has no symmetric buffers to reduce through"
            ))
        })?;
        if buffer.ranks != 4 {
            return Err(Error::new(format!(
                "{NAME}: the layer chain meets four ranks, the axis has {}",
                buffer.ranks
            )));
        }

        let mut window = context::field(a.present, a.layer, WINDOW)?;
        let mut matrices = context::field(a.present, a.layer, MATRICES)?;
        let (requests, span) = step(NAME, &window, tokens)?;
        if step(NAME, &matrices, tokens)? != (requests, span) {
            return Err(Error::new(format!(
                "{NAME}: the two fields lend different steps"
            )));
        }
        let window_page = (WIDTH - 1) * CHANNELS;
        let matrix_page = VALUE_HEADS * HEAD * HEAD;
        for (name, arena, dtype, elements) in [
            ("window", &window.arena, DType::Bf16, window_page),
            ("matrices", &matrices.arena, DType::F32, matrix_page),
        ] {
            if arena.dtype() != dtype || arena.strides() != [1] || arena.len() < elements {
                return Err(Error::new(format!(
                    "{NAME}: the {name} field's arena is {:?} {:?}, contiguous {dtype:?} of a \
                     state of {elements} elements expected",
                    arena.shape(),
                    arena.dtype()
                )));
            }
        }
        let (window_tokens, per_token) = token_pages(&window, tokens)?;
        let (matrix_tokens, _) = token_pages(&matrices, tokens)?;
        // Views of the columns, borrowed beside the fields' arenas, which the launch writes.
        let view = |tensor: &Tensor| tensor.narrow(0, 0, tensor.len());
        let (window_tokens, matrix_tokens) = (view(window_tokens)?, view(matrix_tokens)?);

        let program = compute::module(CHAIN, &[])?;
        let mut scratch = Tensor::temporary(&[SCRATCH_BYTES], DType::U8);
        let mut snap_scratch = Tensor::temporary(&[SNAP_SCRATCH_BYTES], DType::U8);
        let (region, local) = (buffer.unicast.len(), buffer.local.len());
        let sms = properties.multiprocessors as usize;
        let (rank, ranks) = (buffer.rank, buffer.ranks);

        if span == 1 {
            // At span 1 `k_gdn` writes matrices in place and `k_snap` only writes the small conv
            // windows, so one launch avoids side-stream fork/join overhead.
            let mut arguments = [
                Arg::Read(a.streams),
                Arg::Read(a.output),
                Arg::Read(a.logits),
                Arg::Read(a.weights),
                Arg::Write(&mut snap_scratch),
                Arg::Write(&mut window.arena),
                Arg::Write(&mut matrices.arena),
                Arg::Read(&window.pages),
                Arg::Read(&window.checkpoint_pages),
                Arg::Read(&window_tokens),
                Arg::Read(&matrices.pages),
                Arg::Read(&matrices.checkpoint_pages),
                Arg::Read(&matrix_tokens),
                Arg::Read(&window.lengths),
                Arg::Read(&window.queries),
                Arg::Read(&window.checkpoints),
                Arg::Write(&mut buffer.unicast),
                Arg::Write(&mut buffer.multicast),
                Arg::Write(&mut buffer.peers),
                Arg::Write(&mut buffer.local),
                Arg::Write(&mut scratch),
                Arg::Write(a.streams_out),
                Arg::Write(a.output_out),
                Arg::Write(a.logits_out),
                Arg::from(WEIGHT_BYTES),
                Arg::from(SNAP_SCRATCH_BYTES),
                Arg::from(region),
                Arg::from(local),
                Arg::from(SCRATCH_BYTES),
                Arg::from(rank),
                Arg::from(ranks),
                Arg::from(tokens),
                Arg::from(requests),
                Arg::from(span),
                Arg::from(per_token),
                Arg::from(sms),
                Arg::from(PART_WHOLE),
            ];
            return collective::launch(axis, &program, Grid::linear(1), &mut arguments);
        }

        // Verification (`span > 1`): `head` (part 1) computes up through `combine(1)` (writing
        // `streams_out` and `snap_scratch`, reading arenas only); `snap` (part 2) runs on the
        // branch stream via `compute::start` writing `window`/`matrices` from `snap_scratch`;
        // `tail` (part 3) runs the routed MoE block and second all-reduce on the main stream with
        // completely disjoint tensor borrows (`scratch`, `buffer`, `output_out`, `logits_out`).
        {
            let mut head_args = [
                Arg::Read(a.streams),
                Arg::Read(a.output),
                Arg::Read(a.logits),
                Arg::Read(a.weights),
                Arg::Write(&mut snap_scratch),
                Arg::Read(&window.arena),
                Arg::Read(&matrices.arena),
                Arg::Read(&window.pages),
                Arg::Read(&window.checkpoint_pages),
                Arg::Read(&window_tokens),
                Arg::Read(&matrices.pages),
                Arg::Read(&matrices.checkpoint_pages),
                Arg::Read(&matrix_tokens),
                Arg::Read(&window.lengths),
                Arg::Read(&window.queries),
                Arg::Read(&window.checkpoints),
                Arg::Write(&mut buffer.unicast),
                Arg::Write(&mut buffer.multicast),
                Arg::Write(&mut buffer.peers),
                Arg::Write(&mut buffer.local),
                Arg::Write(&mut scratch),
                Arg::Write(a.streams_out),
                Arg::Read(a.weights),
                Arg::Read(a.weights),
                Arg::from(WEIGHT_BYTES),
                Arg::from(SNAP_SCRATCH_BYTES),
                Arg::from(region),
                Arg::from(local),
                Arg::from(SCRATCH_BYTES),
                Arg::from(rank),
                Arg::from(ranks),
                Arg::from(tokens),
                Arg::from(requests),
                Arg::from(span),
                Arg::from(per_token),
                Arg::from(sms),
                Arg::from(PART_HEAD),
            ];
            collective::launch(axis, &program, Grid::linear(1), &mut head_args)?;
        }

        let snap = compute::start(
            &program,
            Grid::linear(1),
            vec![
                Arg::Read(a.weights),
                Arg::Read(a.weights),
                Arg::Read(a.weights),
                Arg::Read(a.weights),
                Arg::Write(&mut snap_scratch),
                Arg::Write(&mut window.arena),
                Arg::Write(&mut matrices.arena),
                Arg::Read(&window.pages),
                Arg::Read(&window.checkpoint_pages),
                Arg::Read(&window_tokens),
                Arg::Read(&matrices.pages),
                Arg::Read(&matrices.checkpoint_pages),
                Arg::Read(&matrix_tokens),
                Arg::Read(&window.lengths),
                Arg::Read(&window.queries),
                Arg::Read(&window.checkpoints),
                Arg::Read(a.weights),
                Arg::Read(a.weights),
                Arg::Read(a.weights),
                Arg::Read(a.weights),
                Arg::Read(a.weights),
                Arg::Read(a.weights),
                Arg::Read(a.weights),
                Arg::Read(a.weights),
                Arg::from(WEIGHT_BYTES),
                Arg::from(SNAP_SCRATCH_BYTES),
                Arg::from(0_usize),
                Arg::from(0_usize),
                Arg::from(0_usize),
                Arg::from(rank),
                Arg::from(ranks),
                Arg::from(tokens),
                Arg::from(requests),
                Arg::from(span),
                Arg::from(per_token),
                Arg::from(sms),
                Arg::from(PART_SNAP),
            ],
        )?;

        let tail_result = {
            let mut tail_args = [
                Arg::Read(a.weights),
                Arg::Read(a.weights),
                Arg::Read(a.weights),
                Arg::Read(a.weights),
                Arg::Read(a.weights),
                Arg::Read(a.weights),
                Arg::Read(a.weights),
                Arg::Read(a.weights),
                Arg::Read(a.weights),
                Arg::Read(a.weights),
                Arg::Read(a.weights),
                Arg::Read(a.weights),
                Arg::Read(a.weights),
                Arg::Read(a.weights),
                Arg::Read(a.weights),
                Arg::Read(a.weights),
                Arg::Write(&mut buffer.unicast),
                Arg::Write(&mut buffer.multicast),
                Arg::Write(&mut buffer.peers),
                Arg::Write(&mut buffer.local),
                Arg::Write(&mut scratch),
                Arg::Read(a.weights),
                Arg::Write(a.output_out),
                Arg::Write(a.logits_out),
                Arg::from(WEIGHT_BYTES),
                Arg::from(0_usize),
                Arg::from(region),
                Arg::from(local),
                Arg::from(SCRATCH_BYTES),
                Arg::from(rank),
                Arg::from(ranks),
                Arg::from(tokens),
                Arg::from(requests),
                Arg::from(span),
                Arg::from(per_token),
                Arg::from(sms),
                Arg::from(PART_TAIL),
            ];
            collective::launch(axis, &program, Grid::linear(1), &mut tail_args)
        };
        let snap_result = snap.wait();
        tail_result?;
        snap_result
    }
}

/// `gated_delta_moe_pack` as the pack module (`pack.cu`): the shards checked against the layer's
/// shape, the packed weights a model-lifetime tensor.
struct PackLayer;

impl Kernel<GatedDeltaMoePack> for PackLayer {
    fn launch(&self, a: GatedDeltaMoePackArgs<'_>) -> Result<()> {
        const NAME: &str = "gated_delta_moe_pack";
        let width = STREAMS * HIDDEN;
        let in_rows = CHANNELS + VALUES + 2 * VALUE_HEADS;
        let router_rows = EXPERTS + 2 * COLUMNS + 1;
        let (bf16, f32, u8, fp8) = (DType::Bf16, DType::F32, DType::U8, DType::Fp8);
        let checks: [(&str, &Tensor, Vec<usize>, DType); 22] = [
            ("attn_down", a.attn_down, vec![RANK + STREAMS, width], bf16),
            ("attn_up", a.attn_up, vec![width, RANK], bf16),
            ("attn_norm", a.attn_norm, vec![width], f32),
            ("mlp_down", a.mlp_down, vec![RANK + STREAMS, width], bf16),
            ("mlp_up", a.mlp_up, vec![width, RANK], bf16),
            ("mlp_norm", a.mlp_norm, vec![width], f32),
            ("in_proj", a.in_proj, vec![in_rows, HIDDEN], bf16),
            ("conv", a.conv, vec![CHANNELS, WIDTH], f32),
            ("a_log", a.a_log, vec![VALUE_HEADS], f32),
            ("dt_bias", a.dt_bias, vec![VALUE_HEADS], f32),
            ("norm", a.norm, vec![HEAD], f32),
            ("out_proj", a.out_proj, vec![HIDDEN, VALUES], bf16),
            ("router", a.router, vec![router_rows, HIDDEN], bf16),
            ("shared_down", a.shared_down, vec![HIDDEN, COLUMNS], bf16),
            (
                "up_gate",
                a.up_gate,
                vec![EXPERTS, (2 * COLUMNS).next_multiple_of(128), HIDDEN / 2],
                u8,
            ),
            (
                "up_gate_scales",
                a.up_gate_scales,
                vec![
                    EXPERTS,
                    (2 * COLUMNS).next_multiple_of(128),
                    (HIDDEN / 16).next_multiple_of(4),
                ],
                fp8,
            ),
            (
                "down",
                a.down,
                vec![EXPERTS, HIDDEN, (COLUMNS / 2).next_multiple_of(32)],
                u8,
            ),
            (
                "down_scales",
                a.down_scales,
                vec![EXPERTS, HIDDEN, (COLUMNS / 16).next_multiple_of(4)],
                fp8,
            ),
            ("up_gate_scale", a.up_gate_scale, vec![2, EXPERTS], f32),
            ("down_scale", a.down_scale, vec![EXPERTS], f32),
            ("hidden_scale", a.hidden_scale, vec![1], f32),
            ("gated_scale", a.gated_scale, vec![1], f32),
        ];
        for (name, tensor, shape, dtype) in &checks {
            expect(NAME, name, tensor, shape, *dtype)?;
        }

        let mut packed = Tensor::new(&[WEIGHT_BYTES], DType::U8);
        let program = compute::module(PACK, &[])?;
        let mut arguments: Vec<Arg<'_>> = checks
            .iter()
            .map(|(_, tensor, _, _)| Arg::Read(tensor))
            .collect();
        arguments.push(Arg::Write(&mut packed));
        arguments.push(Arg::from(WEIGHT_BYTES));
        compute::launch(&program, Grid::linear(1), &mut arguments)?;
        drop(arguments);
        *a.packed = packed;
        Ok(())
    }
}

pub(crate) fn register() {
    register::kernel::<GatedDeltaMoe>("", ChainLayer);
    register::kernel::<GatedDeltaMoePack>("", PackLayer);
}
