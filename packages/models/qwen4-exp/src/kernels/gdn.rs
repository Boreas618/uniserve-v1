//! A gated delta + routed experts layer step over hyper-connected streams on one rank of a tensor
//! split, as a chain of native CUDA kernels (`kernels/gdn/chain.cu`), and the packing of its
//! weights at open (`kernels/gdn/pack.cu`), both built once for each rank shape the layer runs at
//! ([`DeltaShape`]: the ranks, and a rank's key heads, value heads and expert columns).
//!
//! The chain's kernels hand over through programmatic dependent launch and perform both of the
//! layer's all-reduces themselves, through the layer's symmetric buffer on the tensor axis
//! (`collective::symmetric`, every 16-bit word armed with `-0.0`, the value "not arrived" of
//! their Lamport protocol). A step is one collective launch of the whole chain on the forward's
//! stream; the state writes run in it after the routed block's read of the streams.
//!
//! The kernels are written for this shape of the layer on each rank: four residual streams of
//! 2560 and a stream gate of rank 320; the shape's key and value heads of 128, a convolution of
//! width 4; 512 experts of which 10 are routed a token, the shape's columns of each expert's
//! intermediate width and of the shared expert's; NVFP4 experts; up to 256 tokens a step in
//! requests of 1 to 4 positions. A call of another shape is refused.

use hlse::compute::{self, Arg, Grid, Module, Source, Value, collective};
use hlse::context::{self, Field};
use hlse::kernel::Kernel;
use hlse::mesh::Axis;
use hlse::tensor::{DType, Tensor};
use hlse::{Error, Result, register};
use layers::ops::{MATRICES, WINDOW};

use crate::fused::ops::{
    DeltaShape, GatedDeltaMoe, GatedDeltaMoeArgs, GatedDeltaMoePack, GatedDeltaMoePackArgs,
};

use super::{expect_contiguous, require_sm10x};

/// Compiled residual-stream shape of `kernels/gdn/weights.cuh` (`HC`, `HIDDEN`, `HC_RANK`,
/// `DOWN_ROWS`); verified directly against `weights.cuh` in `tests`.
const STREAMS: usize = 4;
const HIDDEN: usize = 2560;
const RANK: usize = 320;
const DOWN_ROWS: usize = RANK + STREAMS;
/// A head's width and the convolution's width.
const HEAD: usize = 128;
const WIDTH: usize = 4;
/// The routed experts and active experts per token.
const EXPERTS: usize = 512;
const TOPK: usize = 10;
/// The most tokens of a step and the most positions of a request in one.
const TOKENS: usize = 256;
const SPAN: usize = 4;

const fn round_up(value: usize, align: usize) -> usize {
    value.div_ceil(align) * align
}

/// Bytes of a packed BF16 matrix (`weights.cuh`'s `packed_bytes`).
const fn packed_bytes(rows: usize, k: usize, tile: usize) -> usize {
    let mut groups = 0;
    let mut m = 0;
    while m * tile < rows {
        let rem = rows - m * tile;
        let span = if rem < tile { rem } else { tile };
        groups += span.div_ceil(8);
        m += 1;
    }
    groups * 256 * (k / 16)
}

/// Packed weights byte size of one layer at `shape` (`weights.cuh`'s `kW.total`).
const fn weight_bytes(shape: DeltaShape) -> usize {
    let hc_hidden = STREAMS * HIDDEN;
    let conv_dim = channels(shape);
    let z_dim = values(shape);
    let inproj_rows = conv_dim + z_dim + 2 * shape.value_heads;
    let router_rows = EXPERTS + 2 * shape.columns + 1;
    let nfull = shape.columns / 64;
    let tail = shape.columns % 64;
    let part_bytes = nfull * 4608 + if tail != 0 { 2560 } else { 0 };
    let w13_e = 40 * part_bytes;
    let w2_e = 20 * part_bytes;

    let mut at = 0;
    let mut i = 0;
    while i < 2 {
        at += round_up(packed_bytes(DOWN_ROWS, hc_hidden, 128), 256);
        at += round_up(packed_bytes(DOWN_ROWS, hc_hidden, 128), 256);
        at += round_up(packed_bytes(hc_hidden, RANK, 128), 256);
        at += round_up(packed_bytes(hc_hidden, RANK, 160), 256);
        at += round_up(hc_hidden * 4, 256);
        i += 1;
    }
    at += round_up(packed_bytes(inproj_rows, HIDDEN, 128), 256);
    at += round_up(packed_bytes(HIDDEN, z_dim, 128), 256);
    at += round_up(packed_bytes(router_rows, HIDDEN, 128), 256);
    at += round_up(router_rows * HIDDEN * 2, 256);
    at += round_up(packed_bytes(HIDDEN, shape.columns, 128), 256);
    at += round_up(HIDDEN * shape.columns * 2, 256);
    at += round_up(conv_dim * WIDTH * 4, 256);
    at += round_up(shape.value_heads * 4, 256);
    at += round_up(shape.value_heads * 4, 256);
    at += round_up(HEAD * 4, 256);
    at += round_up(2 * 4, 256);
    at += round_up(EXPERTS * 2 * 4, 256);
    at += round_up(EXPERTS * 4, 256);
    at += round_up(EXPERTS * w13_e, 256);
    at += round_up(EXPERTS * w2_e, 256);
    at
}

/// Main-chain scratch byte size at `shape` (`common.cuh`'s `kL.total`).
const fn scratch_bytes(shape: DeltaShape) -> usize {
    let router_rows = EXPERTS + 2 * shape.columns + 1;
    let a_exp = 3264 + round_up(router_rows, 32);
    let acc_stride = a_exp + HIDDEN;
    let xq_row = HIDDEN / 2 + HIDDEN / 16;
    let part_bytes = TOKENS * TOPK * HIDDEN * 4;

    let mut at = 0;
    at += round_up(TOKENS * STREAMS * HIDDEN * 2, 4096); // h1
    at += round_up(TOKENS * STREAMS * HIDDEN * 2, 4096); // x1op
    at += round_up(TOKENS * STREAMS * HIDDEN * 2, 4096); // x2op
    at += round_up(TOKENS * 4 * 2, 4096); // inj1
    at += round_up(TOKENS * RANK * 2, 4096); // lowop
    at += round_up(TOKENS * HIDDEN * 2, 4096); // bin1op
    at += round_up(TOKENS * HIDDEN * 2, 4096); // bin2op
    at += round_up(TOKENS * values(shape) * 2, 4096); // oop
    at += round_up(TOKENS * HIDDEN * 2, 4096); // attn
    at += round_up(TOKENS * shape.columns * 2, 4096); // shop
    at += round_up(TOKENS * 4, 4096); // gsh
    at += round_up(EXPERTS * TOKENS * 4, 4096); // list_tok
    at += round_up(EXPERTS * TOKENS * 4, 4096); // list_w
    at += round_up(EXPERTS * TOKENS * 4, 4096); // list_slot
    at += round_up(TOKENS * TOPK * 4, 4096); // sel
    at += round_up(TOKENS * TOPK * 4, 4096); // selw
    at += round_up(TOKENS * TOPK * 8, 4096); // sela
    at += round_up(TOKENS * xq_row, 4096); // xq
    at += round_up(EXPERTS * 4, 4096); // cnt
    at += round_up(TOKENS * acc_stride * 4, 4096); // acc
    at += round_up(part_bytes, 4096); // part
    at
}

/// Snapshot handoff scratch byte size at `shape` (`common.cuh`'s `kS.total`).
const fn snap_scratch_bytes(shape: DeltaShape) -> usize {
    let inproj_rows = channels(shape) + values(shape) + 2 * shape.value_heads;
    let inproj_stride = round_up(inproj_rows, 32);
    let units = TOKENS * shape.value_heads;

    let mut at = 0;
    at += round_up(TOKENS * inproj_stride * 4, 4096); // inproj
    at += round_up(units * 8 * 4, 4096); // dscal
    at += round_up(units * HEAD * 16, 4096); // ddl
    at += round_up(units * SPAN * HEAD * 4, 4096); // snk
    at += round_up(64, 4096); // flags
    at
}

/// The rank's convolution channels (query and key of its key heads, value of its value heads)
/// and its value width.
const fn channels(shape: DeltaShape) -> usize {
    (2 * shape.key_heads + shape.value_heads) * HEAD
}
const fn values(shape: DeltaShape) -> usize {
    shape.value_heads * HEAD
}

/// The layer's symmetric buffer: the chain's two all-reduces, each `[ranks][256 tokens][2560]`
/// BF16, and one MiB, every 16-bit word armed with `-0.0`.
const SYMMETRIC: &str = "qwen4-exp/gdn";
const fn symmetric_bytes(ranks: usize) -> usize {
    2 * ranks * TOKENS * HIDDEN * 2 + (1 << 20)
}
const SENTINEL: u16 = 0x8000;

/// The chain's launch parts (`gdn_layer.h`'s `part`).
const PART_WHOLE: usize = 0;
const PART_HEAD: usize = 1;
const PART_SNAP: usize = 2;
const PART_TAIL: usize = 3;

const CHAIN: Source = Source::Cuda {
    files: &[
        hlse::kernel_file!("build.py", "gdn/chain_build.py"),
        hlse::kernel_file!("chain.cu", "gdn/chain.cu"),
        hlse::kernel_file!("common.cuh", "gdn/common.cuh"),
        hlse::kernel_file!("tc.cuh", "gdn/tc.cuh"),
        hlse::kernel_file!("weights.cuh", "gdn/weights.cuh"),
        hlse::kernel_file!("gdn_layer.h", "gdn/gdn_layer.h"),
    ],
    module: "build",
};

const PACK: Source = Source::Cuda {
    files: &[
        hlse::kernel_file!("build.py", "gdn/pack_build.py"),
        hlse::kernel_file!("pack.cu", "gdn/pack.cu"),
        hlse::kernel_file!("weights.cuh", "gdn/weights.cuh"),
        hlse::kernel_file!("pack.h", "gdn/pack.h"),
    ],
    module: "build",
};

/// The layer's shape at an axis of `ranks` ranks, or the refusal of `operator` naming the shapes
/// the modules are built for.
fn shape_of(operator: &str, ranks: usize) -> Result<DeltaShape> {
    DeltaShape::of_ranks(ranks).ok_or_else(|| {
        Error::new(format!(
            "{operator}: the layer's modules are built for {:?} ranks, and the axis has {ranks}",
            DeltaShape::SUPPORTED.map(|shape| shape.ranks)
        ))
    })
}

/// `source`'s module of `shape` (its constants, `chain_build.py` and `pack_build.py`).
fn module_of(source: Source, shape: DeltaShape) -> Result<Module> {
    compute::module(
        source,
        &[
            ("ranks", Value::from(shape.ranks)),
            ("key_heads", Value::from(shape.key_heads)),
            ("value_heads", Value::from(shape.value_heads)),
            ("columns", Value::from(shape.columns)),
        ],
    )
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
    if !field.token_pages.is_bound() {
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
/// axis of the ranks of a [`DeltaShape`] that meet through a symmetric buffer.
struct ChainLayer;

impl Kernel<GatedDeltaMoe> for ChainLayer {
    fn launch(&self, a: GatedDeltaMoeArgs<'_>) -> Result<()> {
        const NAME: &str = "gated_delta_moe";
        let axis = Axis::of(a.axis as u32)
            .ok_or_else(|| Error::new(format!("{NAME}: unknown axis {}", a.axis)))?;
        let no_buffers = || {
            Error::new(format!(
                "{NAME}: the axis has no symmetric buffers to reduce through"
            ))
        };
        // The axis's ranks name the layer's shape, and with it the modules, the buffers' sizes and
        // the weights' layout.
        let ranks = collective::symmetric_ranks(axis)?.ok_or_else(no_buffers)? as usize;
        let shape = shape_of(NAME, ranks)?;
        let w_bytes = weight_bytes(shape);
        let scr_bytes = scratch_bytes(shape);
        let snap_bytes = snap_scratch_bytes(shape);
        let tokens = a.streams.len();
        let width = STREAMS * HIDDEN;
        expect_contiguous(NAME, "streams", a.streams, &[tokens, width], DType::Bf16)?;
        expect_contiguous(NAME, "output", a.output, &[tokens, HIDDEN], DType::Bf16)?;
        expect_contiguous(NAME, "logits", a.logits, &[tokens, STREAMS], DType::Bf16)?;
        expect_contiguous(NAME, "weights", a.weights, &[w_bytes], DType::U8)?;
        expect_made(NAME, "streams_out", a.streams_out, &[tokens, width])?;
        expect_made(NAME, "output_out", a.output_out, &[tokens, HIDDEN])?;
        expect_made(NAME, "logits_out", a.logits_out, &[tokens, STREAMS])?;
        let properties = require_sm10x(NAME)?;

        // The buffer is reserved on every call, whatever its shape, so the profile run reserves
        // it before any capture.
        let mut buffer = collective::symmetric(
            axis,
            SYMMETRIC,
            symmetric_bytes(shape.ranks),
            0,
            collective::Fill::Bits16(SENTINEL),
        )?
        .ok_or_else(no_buffers)?;
        if buffer.ranks as usize != shape.ranks {
            return Err(Error::new(format!(
                "{NAME}: the axis's symmetric buffers span {} ranks, not the {ranks} it states",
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
        let window_page = (WIDTH - 1) * channels(shape);
        let matrix_page = shape.value_heads * HEAD * HEAD;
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

        let program = module_of(CHAIN, shape)?;
        let mut scratch = Tensor::temporary(&[scr_bytes], DType::U8);
        let mut snap_scratch = Tensor::temporary(&[snap_bytes], DType::U8);
        let (region, local) = (buffer.unicast.len(), buffer.local.len());
        let sms = properties.multiprocessors as usize;
        let (rank, ranks) = (buffer.rank, buffer.ranks);
        // Native C entries accept `0` as `nullptr` for unused pointer slots (`ops::kernel`).
        let null = || Arg::from(0_usize);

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
                Arg::from(w_bytes),
                Arg::from(snap_bytes),
                Arg::from(region),
                Arg::from(local),
                Arg::from(scr_bytes),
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
        // branch stream via `compute::start` consuming `snap_scratch` (`Arg::Clobber`: reads
        // handoff buffers and advances its 4-byte `kS.flags` claim counter) and writing
        // `window`/`matrices`; `tail` (part 3) runs the routed MoE block and second all-reduce on
        // the main stream with disjoint tensor borrows (`scratch`, `buffer`, `output_out`,
        // `logits_out`). Unused pointer slots in each partial launch pass null (`0`).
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
                null(),
                null(),
                Arg::from(w_bytes),
                Arg::from(snap_bytes),
                Arg::from(region),
                Arg::from(local),
                Arg::from(scr_bytes),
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
                null(),
                null(),
                null(),
                null(),
                Arg::Clobber(&mut snap_scratch),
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
                null(),
                null(),
                null(),
                null(),
                null(),
                null(),
                null(),
                null(),
                Arg::from(0_usize),
                Arg::from(snap_bytes),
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
                null(),
                null(),
                null(),
                Arg::Read(a.weights),
                null(),
                null(),
                null(),
                null(),
                null(),
                null(),
                null(),
                null(),
                null(),
                null(),
                null(),
                null(),
                Arg::Write(&mut buffer.unicast),
                Arg::Write(&mut buffer.multicast),
                Arg::Write(&mut buffer.peers),
                Arg::Write(&mut buffer.local),
                Arg::Clobber(&mut scratch),
                null(),
                Arg::Write(a.output_out),
                Arg::Write(a.logits_out),
                Arg::from(w_bytes),
                Arg::from(0_usize),
                Arg::from(region),
                Arg::from(local),
                Arg::from(scr_bytes),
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
        let shape = shape_of(NAME, a.ranks)?;
        let w_bytes = weight_bytes(shape);
        let (heads, columns) = (shape.value_heads, shape.columns);
        let width = STREAMS * HIDDEN;
        let in_rows = channels(shape) + values(shape) + 2 * heads;
        let router_rows = EXPERTS + 2 * columns + 1;
        let (bf16, f32, u8, fp8) = (DType::Bf16, DType::F32, DType::U8, DType::Fp8);
        let checks: [(&str, &Tensor, Vec<usize>, DType); 22] = [
            ("attn_down", a.attn_down, vec![RANK + STREAMS, width], bf16),
            ("attn_up", a.attn_up, vec![width, RANK], bf16),
            ("attn_norm", a.attn_norm, vec![width], f32),
            ("mlp_down", a.mlp_down, vec![RANK + STREAMS, width], bf16),
            ("mlp_up", a.mlp_up, vec![width, RANK], bf16),
            ("mlp_norm", a.mlp_norm, vec![width], f32),
            ("in_proj", a.in_proj, vec![in_rows, HIDDEN], bf16),
            ("conv", a.conv, vec![channels(shape), WIDTH], f32),
            ("a_log", a.a_log, vec![heads], f32),
            ("dt_bias", a.dt_bias, vec![heads], f32),
            ("norm", a.norm, vec![HEAD], f32),
            ("out_proj", a.out_proj, vec![HIDDEN, values(shape)], bf16),
            ("router", a.router, vec![router_rows, HIDDEN], bf16),
            ("shared_down", a.shared_down, vec![HIDDEN, columns], bf16),
            (
                "up_gate",
                a.up_gate,
                vec![EXPERTS, (2 * columns).next_multiple_of(128), HIDDEN / 2],
                u8,
            ),
            (
                "up_gate_scales",
                a.up_gate_scales,
                vec![
                    EXPERTS,
                    (2 * columns).next_multiple_of(128),
                    (HIDDEN / 16).next_multiple_of(4),
                ],
                fp8,
            ),
            (
                "down",
                a.down,
                vec![EXPERTS, HIDDEN, (columns / 2).next_multiple_of(32)],
                u8,
            ),
            (
                "down_scales",
                a.down_scales,
                vec![EXPERTS, HIDDEN, (columns / 16).next_multiple_of(4)],
                fp8,
            ),
            ("up_gate_scale", a.up_gate_scale, vec![2, EXPERTS], f32),
            ("down_scale", a.down_scale, vec![EXPERTS], f32),
            ("hidden_scale", a.hidden_scale, vec![1], f32),
            ("gated_scale", a.gated_scale, vec![1], f32),
        ];
        for (name, tensor, shape, dtype) in &checks {
            expect_contiguous(NAME, name, tensor, shape, *dtype)?;
        }

        let mut packed = Tensor::new(&[w_bytes], DType::U8);
        let program = module_of(PACK, shape)?;
        let mut arguments: Vec<Arg<'_>> = checks
            .iter()
            .map(|(_, tensor, _, _)| Arg::Read(tensor))
            .collect();
        arguments.push(Arg::Write(&mut packed));
        arguments.push(Arg::from(w_bytes));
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

#[cfg(all(test, not(target_arch = "wasm32")))]
mod tests {
    use super::*;

    #[test]
    fn layout_formulas_match_cuda_static_assertions() {
        // Verify Rust-side compiled kernel shape constants against `kernels/gdn/weights.cuh`.
        let weights_cuh = include_str!("../../kernels/gdn/weights.cuh");
        for expected in [
            format!("HIDDEN = {HIDDEN}"),
            format!("HC = {STREAMS}"),
            format!("HC_RANK = {RANK}"),
            format!("DOWN_ROWS = {DOWN_ROWS}"),
            format!("HD = {HEAD}"),
            format!("CONV_WIDTH = {WIDTH}"),
            format!("NE = {EXPERTS}"),
            format!("TOPK = {TOPK}"),
            format!("T_MAX = {TOKENS}"),
            format!("SPAN_MAX = {SPAN}"),
        ] {
            assert!(
                weights_cuh.contains(&expected),
                "kernels/gdn/weights.cuh missing `{expected}`"
            );
        }

        // Matches `weights.cuh` (`kW.total`) and `common.cuh` (`kL.total`, `kS.total`).
        let tp4 = DeltaShape::of_ranks(4).expect("TP4 supported");
        assert_eq!(weight_bytes(tp4), 454_136_064);
        assert_eq!(scratch_bytes(tp4), 55_754_752);
        assert_eq!(snap_scratch_bytes(tp4), 16_912_384);

        let tp8 = DeltaShape::of_ranks(8).expect("TP8 supported");
        assert_eq!(weight_bytes(tp8), 295_641_344);
        assert_eq!(scratch_bytes(tp8), 55_156_736);
        assert_eq!(snap_scratch_bytes(tp8), 8_474_624);
    }
}
