//! Products over quantized weights: the operators a projection or a routed expert block computes
//! with when its checkpoint stores its weights encoded.
//!
//! An encoded operand is its codes and the factors that decode them, ModelOpt's convention for
//! every field it exports: the real value of an element is
//!
//! ```text
//! value = code · block scale · scale
//! ```
//!
//! where `code` is an E2M1 (NVFP4) or E4M3 (FP8) code, `block scale` the E4M3 factor of its
//! sixteen-element block (NVFP4 only) and `scale` the FP32 tensor scale of the whole operand
//! (`weight_scale_2` of an NVFP4 weight, `weight_scale` of an FP8 one, `input_scale` of an
//! activation). Every scale an operator reads is such a multiplier, `[1]` F32 on the device: a
//! calibrated checkpoint's own tensor, or one [`DynamicScale`] measured. A product's kernel derives
//! what it multiplies by from them (an encoder's `1 / scale`, a product's `x_scale · scale`).
//!
//! Encoded activations are internal to a product: [`Nvfp4Gemm`] and [`Fp8Gemm`] read the 16-bit
//! activation and its scale and encode it themselves, so the encoding's layouts and row classes
//! are their kernels' concern. [`Nvfp4Quantize`] and [`Fp8Quantize`] are those encoders as
//! operators of their own, for a tensor encoded apart from a product. Weight-only products
//! ([`DequantGemm`], [`DequantFusedMoe`]) decode the stored weight tile by tile inside the product
//! and multiply the 16-bit activation as it is.
//!
//! The layouts the weights are read in are the checkpoint read's (`checkpoint::Layout`), stated
//! by each operator's constants and arranged once by the base at load.

use evoserve::checkpoint::{Layout, Rows, Tiles};
use evoserve::kernel::{Arg, Op, listed};
use evoserve::tensor::Tensor;

/// Elements one NVFP4 block scale covers.
pub const NVFP4_BLOCK: usize = 16;

/// Elements one MXFP4 or MXFP8 block scale (UE8M0, a power of two) covers.
pub const MX_BLOCK: usize = 32;

/// The largest finite magnitude of E4M3: the range of a per-tensor FP8 encoding.
pub const FP8_RANGE: f32 = 448.0;

/// The largest E2M1 code (6) under the largest E4M3 block scale (448): the range of an NVFP4
/// encoding's tensor scale.
pub const NVFP4_RANGE: f32 = 6.0 * 448.0;

operator! {
    /// The tensor scale of `x` measured from its values:
    ///
    /// ```text
    /// scale[0] = max(max_i |x_i|, 1e-12) / range
    /// ```
    ///
    /// `x` is any contiguous tensor of BF16, FP16 or FP32 elements; `scale` is `[1]` F32. With
    /// `range` an encoding's ([`FP8_RANGE`], [`NVFP4_RANGE`]), `x / scale` spans the encoding
    /// exactly; with `range = 1` it is the largest magnitude itself. The floor keeps the scale
    /// positive for a tensor of zeros, whose codes are zeros at any scale.
    DynamicScale, DynamicScaleArgs = "dynamic_scale" {
        x: read,
        range: float,
        scale: write,
    }
}

operator! {
    /// The per-tensor FP8 encoding of `x` under the tensor scale `scale`:
    ///
    /// ```text
    /// out = e4m3(clamp(x / scale[0], -448, 448))        rounded to nearest even
    /// ```
    ///
    /// `x` is `[rows, columns]` BF16 or FP16, `scale` `[1]` F32, `out` `[rows, columns]` FP8.
    Fp8Quantize, Fp8QuantizeArgs = "fp8_quantize" {
        x: read,
        scale: read,
        out: write,
    }
}

operator! {
    /// The NVFP4 encoding of `x` under the tensor scale `scale`, as ModelOpt and FlashInfer
    /// encode it: for each block `b` of sixteen elements of a row,
    ///
    /// ```text
    /// block[b] = e4m3(max_{i in b} |x_i| / 6 / scale[0])
    /// code_i   = e2m1(x_i / (block[b] · scale[0]))      0 for a block whose scale is zero
    /// ```
    ///
    /// `x` is `[rows, columns]` BF16 or FP16 with `columns` whole blocks; `values` is
    /// `[rows, columns / 2]` U8, two codes a byte, the even element in the low nibble; `scales`
    /// is the E4M3 block scales (U8 or FP8 bytes) in [`Nvfp4Quantize::SCALES`]: the extents
    /// `Nvfp4Gemm::SCALES.extents(&[rows, columns / 16])`, every padding entry zero.
    Nvfp4Quantize, Nvfp4QuantizeArgs = "nvfp4_quantize" {
        x: read,
        scale: read,
        values: write,
        scales: write,
    }
}

impl Nvfp4Quantize {
    /// The layout the encoder writes its block scales in: the one [`Nvfp4Gemm`] reads.
    pub const SCALES: Layout = Layout::new(Rows::Stored, Tiles::Swizzled);
}

operator! {
    /// `out = x · Wᵀ + bias` over an NVFP4 weight with NVFP4-encoded activations (ModelOpt
    /// `NVFP4`, vLLM's `cutlass_scaled_fp4_mm`): the kernel encodes `x` under its tensor scale
    /// `x_scale` as [`Nvfp4Quantize`] does and multiplies the two encodings, accumulating in FP32
    /// and rounding once into `out`:
    ///
    /// ```text
    /// out = decode(encode(x, x_scale)) · decode(values, scales, scale)ᵀ + bias
    /// ```
    ///
    /// `x` is `[rows, k]` BF16 or FP16; `values` `[n, k / 2]` U8 in the checkpoint's row order;
    /// `scales` its E4M3 block scales in [`Nvfp4Gemm::SCALES`] (extents
    /// `Nvfp4Gemm::SCALES.extents(&[n, k / 16])`); `scale` and `x_scale` `[1]` F32; `bias` `[n]`
    /// in `x`'s type, or unbound for none; `out` `[rows, n]` in `x`'s type. `n` and `k` are
    /// whole multiples of [`Nvfp4Gemm::TILE`]; any row count is served.
    Nvfp4Gemm, Nvfp4GemmArgs = "nvfp4_gemm" {
        x: read,
        x_scale: read,
        values: read,
        scales: read,
        scale: read,
        bias: read,
        out: write,
    }
}

impl Nvfp4Gemm {
    /// The layout the product reads the weight's block scales in.
    pub const SCALES: Layout = Layout::new(Rows::Stored, Tiles::Swizzled);

    /// The output columns and the contraction elements the product's tiles cover: `n` and `k`
    /// are whole multiples of it.
    pub const TILE: usize = 256;
}

operator! {
    /// `out = x · Wᵀ + bias` over a per-tensor FP8 weight with FP8-encoded activations (ModelOpt
    /// `FP8`, vLLM's `cutlass_scaled_mm`): the kernel encodes `x` under `x_scale` as
    /// [`Fp8Quantize`] does and multiplies the encodings in FP32, rounding once:
    ///
    /// ```text
    /// out = (e4m3(x / x_scale) · x_scale) · (weight · scale)ᵀ + bias
    /// ```
    ///
    /// `x` is `[rows, k]` BF16 or FP16, `weight` `[n, k]` FP8 row-major, `scale` and `x_scale`
    /// `[1]` F32, `bias` `[n]` or unbound, `out` `[rows, n]` in `x`'s type.
    Fp8Gemm, Fp8GemmArgs = "fp8_gemm" {
        x: read,
        x_scale: read,
        weight: read,
        scale: read,
        bias: read,
        out: write,
    }
}

operator! {
    /// `out = x · decode(W)ᵀ + bias` over a weight-only encoded weight with 16-bit activations,
    /// the weight decoded tile by tile inside the product and accumulated in FP32:
    ///
    /// - NVFP4 (ModelOpt `W4A16_NVFP4`): `values` `[n, k / 2]` U8, `scales` its linear E4M3 block
    ///   scales `[n, k / 16]`, `scale` its `[1]` F32 tensor scale (`weight_scale_2`), and
    ///   `block_rows = 1`, `block_columns = 16`;
    /// - FP8 scaled by blocks (ModelOpt `FP8_PB_WO`): `values` `[n, k]` FP8, `scales` the F32
    ///   table `[⌈n / block_rows⌉, ⌈k / block_columns⌉]`, one factor per block of
    ///   `block_rows × block_columns` elements, and `scale` unbound.
    ///
    /// The encoding is the element type of `values`. `x` is `[rows, k]` BF16 or FP16, `bias` `[n]`
    /// or unbound, `out` `[rows, n]` in `x`'s type.
    DequantGemm, DequantGemmArgs = "dequant_gemm" {
        x: read,
        values: read,
        scales: read,
        scale: read,
        block_rows: integer,
        block_columns: integer,
        bias: read,
        out: write,
    }
}

/// The routed experts' sum ([`super::FusedMoe`]) over NVFP4 stacks with NVFP4-encoded activations
/// (ModelOpt `NVFP4` experts, FlashInfer's trtllm-gen FP4 MoE): every token's hidden row is encoded
/// once under `hidden_scale`, each route's gated row under `gated_scale`, and each product is
/// dequantized by its expert's tensor scales:
///
/// ```text
/// h       = decode(encode(hidden[t], hidden_scale))
/// gated   = act(gate_e · h · s_gate[e]) ⊙ (up_e · h · s_up[e])
/// out[t] += weights[t, k] · down_e · decode(encode(gated, gated_scale)) · s_down[e]
/// ```
///
/// over the routes `k` of token `t` whose slot `e + first` this rank holds. The stacks are the
/// held experts' in slot order: `up_gate` `[held, 2 · width, hidden / 2]` U8 (each expert's up
/// rows, then its gate rows) in [`Nvfp4FusedMoe::UP_GATE`], its block scales in
/// [`Nvfp4FusedMoe::UP_GATE_SCALES`], and `up_gate_scale` `[2, held]` F32, the up rows' tensor
/// scales then the gate rows'; `down` `[held, hidden, width / 2]` U8 in [`Nvfp4FusedMoe::DOWN`],
/// its block scales in [`Nvfp4FusedMoe::DOWN_SCALES`], and `down_scale` `[held]` F32.
/// `hidden_scale` and `gated_scale` are `[1]` F32: the two products' activation scales, one for
/// every expert. `hidden`, `ids`, `weights`, `live`, `experts`, `first`, `activation` and `out`
/// are [`super::FusedMoe`]'s.
///
/// The products tile each stack's weight rows by 128 and contract whole 128x4 atoms of block
/// scales (64 elements), and read the stacks without bounds, so a stack holds whole tiles: an
/// expert's width (the share of it a tensor split leaves a rank, 160 of Qwen3.8 Flash Next's 640
/// over four ranks) is padded with zeros to a multiple of 64 as the layouts arrange it, `width`
/// above being the padded one. Its zero up and gate rows gate to `act(0) · 0 = 0` and its zero
/// down columns multiply those zeros, so the padding adds nothing to any route.
pub struct Nvfp4FusedMoe;

impl Nvfp4FusedMoe {
    /// The arrangement of the `up_gate` stack's packed rows: trtllm-gen's gated first product,
    /// each expert's `2 · width` rows padded to whole 128-row tiles (each half to a multiple of
    /// 64 rows, [`evoserve::checkpoint::Padding`]).
    pub const UP_GATE: Layout =
        Layout::new(Rows::Shuffled { gated: true }, Tiles::RowMajor).padded(128, 1);

    /// The arrangement of the `up_gate` stack's block scales, whose 128x4 tiles pad them as
    /// [`Self::UP_GATE`] pads the rows.
    pub const UP_GATE_SCALES: Layout = Layout::new(Rows::Shuffled { gated: true }, Tiles::Swizzled);

    /// The arrangement of the `down` stack's packed rows, each padded to a multiple of 32 bytes:
    /// 64 codes, the width [`Self::UP_GATE`]'s padding gives the gated rows.
    pub const DOWN: Layout =
        Layout::new(Rows::Shuffled { gated: false }, Tiles::RowMajor).padded(1, 32);

    /// The arrangement of the `down` stack's block scales, whose 128x4 tiles pad each row to a
    /// multiple of 4 blocks: 64 elements, as [`Self::DOWN`] pads the codes.
    pub const DOWN_SCALES: Layout = Layout::new(Rows::Shuffled { gated: false }, Tiles::Swizzled);
}

/// The arguments of [`Nvfp4FusedMoe`].
pub struct Nvfp4FusedMoeArgs<'a> {
    pub hidden: &'a Tensor,
    pub hidden_scale: &'a Tensor,
    pub up_gate: &'a Tensor,
    pub up_gate_scales: &'a Tensor,
    pub up_gate_scale: &'a Tensor,
    pub gated_scale: &'a Tensor,
    pub down: &'a Tensor,
    pub down_scales: &'a Tensor,
    pub down_scale: &'a Tensor,
    pub ids: &'a Tensor,
    pub weights: &'a Tensor,
    pub live: &'a Tensor,
    pub experts: usize,
    pub first: usize,
    pub activation: usize,
    pub out: &'a mut Tensor,
}

impl Op for Nvfp4FusedMoe {
    const NAME: &'static str = "nvfp4_fused_moe";
    type Args<'a> = Nvfp4FusedMoeArgs<'a>;

    fn arguments<'a>(a: &'a mut Nvfp4FusedMoeArgs<'_>) -> Vec<Arg<'a>> {
        vec![
            Arg::Read(a.hidden),
            Arg::Read(a.hidden_scale),
            Arg::Read(a.up_gate),
            Arg::Read(a.up_gate_scales),
            Arg::Read(a.up_gate_scale),
            Arg::Read(a.gated_scale),
            Arg::Read(a.down),
            Arg::Read(a.down_scales),
            Arg::Read(a.down_scale),
            Arg::Read(a.ids),
            Arg::Read(a.weights),
            Arg::read_bound(a.live),
            Arg::from(a.experts),
            Arg::from(a.first),
            Arg::from(a.activation),
            Arg::Write(a.out),
        ]
    }

    fn from_arguments<'a>(arguments: Vec<Arg<'a>>) -> evoserve::Result<Nvfp4FusedMoeArgs<'a>> {
        let [
            hidden,
            hidden_scale,
            up_gate,
            up_gate_scales,
            up_gate_scale,
            gated_scale,
            down,
            down_scales,
            down_scale,
            ids,
            weights,
            live,
            experts,
            first,
            activation,
            out,
        ] = listed(Self::NAME, arguments)?;
        Ok(Nvfp4FusedMoeArgs {
            hidden: hidden.read()?,
            hidden_scale: hidden_scale.read()?,
            up_gate: up_gate.read()?,
            up_gate_scales: up_gate_scales.read()?,
            up_gate_scale: up_gate_scale.read()?,
            gated_scale: gated_scale.read()?,
            down: down.read()?,
            down_scales: down_scales.read()?,
            down_scale: down_scale.read()?,
            ids: ids.read()?,
            weights: weights.read()?,
            live: live.bound()?,
            experts: experts.integer()?,
            first: first.integer()?,
            activation: activation.integer()?,
            out: out.write()?,
        })
    }
}

/// The routed experts' sum ([`super::FusedMoe`]) over weight-only stacks with 16-bit
/// activations, each stack decoded tile by tile inside its product as [`DequantGemm`] decodes a
/// matrix:
///
/// ```text
/// gated   = act(decode(gate_e) · hidden[t]) ⊙ (decode(up_e) · hidden[t])
/// out[t] += weights[t, k] · decode(down_e) · gated
/// ```
///
/// over the routes `k` of token `t` whose slot `e + first` this rank holds, accumulated in FP32.
/// The stacks are the held experts' in slot order and the checkpoint's row-major layout:
/// `up_gate` `[held, 2 · width, …]` (each expert's up rows, then its gate rows) and `down`
/// `[held, hidden, …]`, each with its block scales (`up_gate_scales`, `down_scales`) and, for
/// NVFP4, its tensor scales: `up_gate_scale` `[2, held]` F32 (the up rows' then the gate rows')
/// and `down_scale` `[held]` F32, unbound for FP8 blocks. The encoding of a stack, its values and
/// its block extents are [`DequantGemm`]'s, per expert. `hidden`, `ids`, `weights`, `live`,
/// `experts`, `first`, `activation` and `out` are [`super::FusedMoe`]'s.
pub struct DequantFusedMoe;

/// The arguments of [`DequantFusedMoe`].
pub struct DequantFusedMoeArgs<'a> {
    pub hidden: &'a Tensor,
    pub up_gate: &'a Tensor,
    pub up_gate_scales: &'a Tensor,
    pub up_gate_scale: &'a Tensor,
    pub down: &'a Tensor,
    pub down_scales: &'a Tensor,
    pub down_scale: &'a Tensor,
    pub block_rows: usize,
    pub block_columns: usize,
    pub ids: &'a Tensor,
    pub weights: &'a Tensor,
    pub live: &'a Tensor,
    pub experts: usize,
    pub first: usize,
    pub activation: usize,
    pub out: &'a mut Tensor,
}

impl Op for DequantFusedMoe {
    const NAME: &'static str = "dequant_fused_moe";
    type Args<'a> = DequantFusedMoeArgs<'a>;

    fn arguments<'a>(a: &'a mut DequantFusedMoeArgs<'_>) -> Vec<Arg<'a>> {
        vec![
            Arg::Read(a.hidden),
            Arg::Read(a.up_gate),
            Arg::Read(a.up_gate_scales),
            Arg::read_bound(a.up_gate_scale),
            Arg::Read(a.down),
            Arg::Read(a.down_scales),
            Arg::read_bound(a.down_scale),
            Arg::from(a.block_rows),
            Arg::from(a.block_columns),
            Arg::Read(a.ids),
            Arg::Read(a.weights),
            Arg::read_bound(a.live),
            Arg::from(a.experts),
            Arg::from(a.first),
            Arg::from(a.activation),
            Arg::Write(a.out),
        ]
    }

    fn from_arguments<'a>(arguments: Vec<Arg<'a>>) -> evoserve::Result<DequantFusedMoeArgs<'a>> {
        let [
            hidden,
            up_gate,
            up_gate_scales,
            up_gate_scale,
            down,
            down_scales,
            down_scale,
            block_rows,
            block_columns,
            ids,
            weights,
            live,
            experts,
            first,
            activation,
            out,
        ] = listed(Self::NAME, arguments)?;
        Ok(DequantFusedMoeArgs {
            hidden: hidden.read()?,
            up_gate: up_gate.read()?,
            up_gate_scales: up_gate_scales.read()?,
            up_gate_scale: up_gate_scale.bound()?,
            down: down.read()?,
            down_scales: down_scales.read()?,
            down_scale: down_scale.bound()?,
            block_rows: block_rows.integer()?,
            block_columns: block_columns.integer()?,
            ids: ids.read()?,
            weights: weights.read()?,
            live: live.bound()?,
            experts: experts.integer()?,
            first: first.integer()?,
            activation: activation.integer()?,
            out: out.write()?,
        })
    }
}

operator! {
    /// The routed experts' sum ([`super::FusedMoe`]) over MXFP4 stacks with MXFP8-encoded
    /// activations (an `mxfp4` checkpoint's experts, FlashInfer's trtllm-gen MXFP4 MoE): E2M1
    /// weight codes under UE8M0 scales of [`MX_BLOCK`] elements, every token's hidden row encoded
    /// once to E4M3 under UE8M0 block scales and the first product's output encoded the same way
    /// for the second. The encoding (`mx8`) is FlashInfer's (`cvt_warp_fp16_to_mxfp8`): for each
    /// block of 32 elements the scale `s` is `max |x| · (1 / 448)` rounded up to a power of two,
    /// and each code `e4m3(clamp(x / s, -448, 448))`, rounded to nearest even. The first
    /// product's epilogue encodes its rows by the same rule, except that it gives a block of zeros
    /// the scale 1 rather than 2^-127, which decodes to the same zeros:
    ///
    /// ```text
    /// h        = mx8(hidden[t])
    /// a        = act(up_e · h)                        non-gated (relu2), or act(gate_e · h) ⊙ (up_e · h)
    /// route_k  = down_e · mx8(a)                      rounded to BF16
    /// route_k  = bf16(rmsnorm(route_k) · norm[e])     when `norm` is bound
    /// out[t]   = Σ_k weights[t, k] · route_k           summed in FP32, rounded to BF16
    /// ```
    ///
    /// over the routes `k` of token `t` whose slot `e + first` this rank holds; a route whose
    /// slot it does not hold adds nothing. The stacks are the held experts' in slot order: `up`
    /// `[held, rows, hidden / 2]` U8 (a gated activation's up rows then gate rows, `rows = 2 ·
    /// width`; a non-gated one's `rows = width`) in [`Mxfp4FusedMoe::up`]'s layout, its UE8M0
    /// scales `[held, rows, hidden / 32]` in [`Mxfp4FusedMoe::up_scales`]'s, `down`
    /// `[held, hidden, width / 2]` U8 in [`Mxfp4FusedMoe::DOWN`] and its scales in
    /// [`Mxfp4FusedMoe::DOWN_SCALES`].
    ///
    /// `norm` is unbound or `[held, hidden]` F32: each held expert's RMSNorm weight of its routes'
    /// outputs (`rmsnorm(x) = x / sqrt(mean(x²) + eps)` in FP32), which a block whose experts
    /// normalize their outputs before the routes' weighted sum states; the norm needs each
    /// route's whole output, so the stacks hold whole experts. `hidden`, `ids`, `weights`,
    /// `live`, `experts`, `first`, `activation` and `out` are [`super::FusedMoe`]'s.
    Mxfp4FusedMoe, Mxfp4FusedMoeArgs = "mxfp4_fused_moe" {
        hidden: read,
        up: read,
        up_scales: read,
        down: read,
        down_scales: read,
        ids: read,
        weights: read,
        live: read,
        norm: read,
        eps: float,
        experts: integer,
        first: integer,
        activation: integer,
        out: write,
    }
}

impl Mxfp4FusedMoe {
    /// The arrangement of the `up` stack's packed rows for `activation`: trtllm-gen's first
    /// product, its rows interleaved by pairs for a gated activation.
    pub const fn up(activation: usize) -> Layout {
        Layout::new(
            Rows::Shuffled {
                gated: super::activation::gated(activation),
            },
            Tiles::RowMajor,
        )
    }

    /// The arrangement of the `up` stack's block scales for `activation`.
    pub const fn up_scales(activation: usize) -> Layout {
        Layout::new(
            Rows::Shuffled {
                gated: super::activation::gated(activation),
            },
            Tiles::Swizzled,
        )
    }

    /// The arrangement of the `down` stack's packed rows.
    pub const DOWN: Layout = Layout::new(Rows::Shuffled { gated: false }, Tiles::RowMajor);

    /// The arrangement of the `down` stack's block scales.
    pub const DOWN_SCALES: Layout = Layout::new(Rows::Shuffled { gated: false }, Tiles::Swizzled);
}

/// Fused MXFP4 routed experts (`Mxfp4FusedMoe`) paired with a sigmoid router (`TopkSigmoid`) and
/// an ungated shared expert (`ActLinear`) whose activation and down-projection overlap the
/// non-tensor-core routing and sort stages on the forward's branch stream:
///
/// ```text
/// shared_out[t] = act_shared(shared_mid[t]) · shared_down      (branch stream beside topk + sort)
/// ids, weights  = topk_sigmoid(scores, bias, top, renormalize, scale, rounded, slots)
/// out[t]        = mxfp4_fused_moe(hidden, up, down, ids, weights, norm, eps)
/// ```
///
/// The branch stream joins strictly before the routed MXFP4 GEMMs so the 2-CTA `tcgen05` cluster
/// GEMMs run exclusively with zero concurrent TMEM allocation and an unbroken trailing PDL chain.
/// `scores` (`[tokens, experts]`) and `shared_mid` (`[tokens, shared_k]`) may be strided column
/// slices of a single fused `[router; shared_up]` projection.
pub struct Mxfp4SparseExperts;

/// Arguments of [`Mxfp4SparseExperts`].
pub struct Mxfp4SparseExpertsArgs<'a> {
    pub hidden: &'a Tensor,
    pub scores: &'a Tensor,
    pub bias: &'a Tensor,
    pub slots: &'a Tensor,
    pub up: &'a Tensor,
    pub up_scales: &'a Tensor,
    pub down: &'a Tensor,
    pub down_scales: &'a Tensor,
    pub live: &'a Tensor,
    pub norm: &'a Tensor,
    pub shared_mid: &'a Tensor,
    pub shared_down: &'a Tensor,
    pub eps: f32,
    pub scale: f32,
    pub top: usize,
    pub renormalize: bool,
    pub rounded: bool,
    pub experts: usize,
    pub first: usize,
    pub activation: usize,
    pub shared_activation: usize,
    pub shared_transposed: bool,
    pub block: &'a str,
    pub out: &'a mut Tensor,
    pub shared_out: &'a mut Tensor,
    /// Optional direct epilogue publish into `AllReduceGatedResidualNorm`'s symmetric buffer on
    /// `publish_axis`: `0` = none, `1` = Path 1 Lamport 1-shot, `2` = Path 2 BT 2-shot.
    pub publish_axis: usize,
    pub publish_mode: usize,
}

impl Op for Mxfp4SparseExperts {
    const NAME: &'static str = "mxfp4_sparse_experts";
    type Args<'a> = Mxfp4SparseExpertsArgs<'a>;

    fn arguments<'a>(arguments: &'a mut Mxfp4SparseExpertsArgs<'_>) -> Vec<Arg<'a>> {
        vec![
            Arg::Read(arguments.hidden),
            Arg::Read(arguments.scores),
            Arg::Read(arguments.bias),
            Arg::Read(arguments.slots),
            Arg::Read(arguments.up),
            Arg::Read(arguments.up_scales),
            Arg::Read(arguments.down),
            Arg::Read(arguments.down_scales),
            Arg::read_bound(arguments.live),
            Arg::read_bound(arguments.norm),
            Arg::Read(arguments.shared_mid),
            Arg::Read(arguments.shared_down),
            Arg::from(arguments.eps),
            Arg::from(arguments.scale),
            Arg::from(arguments.top),
            Arg::from(usize::from(arguments.renormalize)),
            Arg::from(usize::from(arguments.rounded)),
            Arg::from(arguments.experts),
            Arg::from(arguments.first),
            Arg::from(arguments.activation),
            Arg::from(arguments.shared_activation),
            Arg::from(usize::from(arguments.shared_transposed)),
            Arg::Text(arguments.block),
            Arg::Write(arguments.out),
            Arg::Write(arguments.shared_out),
            Arg::from(arguments.publish_axis),
            Arg::from(arguments.publish_mode),
        ]
    }

    fn from_arguments<'a>(arguments: Vec<Arg<'a>>) -> evoserve::Result<Mxfp4SparseExpertsArgs<'a>> {
        let [
            hidden,
            scores,
            bias,
            slots,
            up,
            up_scales,
            down,
            down_scales,
            live,
            norm,
            shared_mid,
            shared_down,
            eps,
            scale,
            top,
            renormalize,
            rounded,
            experts,
            first,
            activation,
            shared_activation,
            shared_transposed,
            block,
            out,
            shared_out,
            publish_axis,
            publish_mode,
        ] = listed(Self::NAME, arguments)?;
        Ok(Mxfp4SparseExpertsArgs {
            hidden: hidden.read()?,
            scores: scores.read()?,
            bias: bias.read()?,
            slots: slots.read()?,
            up: up.read()?,
            up_scales: up_scales.read()?,
            down: down.read()?,
            down_scales: down_scales.read()?,
            live: live.bound()?,
            norm: norm.bound()?,
            shared_mid: shared_mid.read()?,
            shared_down: shared_down.read()?,
            eps: eps.float()?,
            scale: scale.float()?,
            top: top.integer()?,
            renormalize: renormalize.integer::<u64>()? != 0,
            rounded: rounded.integer::<u64>()? != 0,
            experts: experts.integer()?,
            first: first.integer()?,
            activation: activation.integer()?,
            shared_activation: shared_activation.integer()?,
            shared_transposed: shared_transposed.integer::<u64>()? != 0,
            block: block.text()?,
            out: out.write()?,
            shared_out: shared_out.write()?,
            publish_axis: publish_axis.integer()?,
            publish_mode: publish_mode.integer()?,
        })
    }
}
