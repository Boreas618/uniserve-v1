//! Functional operators: projections, activations, normalizations, attention, rotary embeddings,
//! convolutions, noise, and diffusion solver steps.

use uniserve::kernel::{Arg, Op, listed};
use uniserve::tensor::Tensor;

operator! {
    /// `out = x · weightᵀ + bias`.
    Linear, LinearArgs = "linear" { x: read, weight: read, bias: read, out: output }
}

operator! {
    /// `out = x · sigmoid(x)`.
    Silu, SiluArgs = "silu" { x: read, out: output }
}

operator! {
    /// `out = rms_norm(x) · weight · (1 + scale[rows]) + shift[rows]`.
    ModulatedRmsNorm, ModulatedRmsNormArgs = "modulated_rms_norm" {
        x: read,
        weight: read,
        shift: read,
        scale: read,
        rows: read,
        eps: float,
        out: output,
    }
}

operator! {
    /// `residual = hidden + gate[rows] · update`, then `normalized = rms_norm(residual) · weight ·
    /// (1 + scale[rows]) + shift[rows]`.
    ModulatedRmsNormResidual, ModulatedRmsNormResidualArgs = "modulated_rms_norm_residual" {
        update: read,
        hidden: read,
        gate: read,
        weight: read,
        shift: read,
        scale: read,
        rows: read,
        eps: float,
        normalized: output,
        residual: output,
    }
}

operator! {
    /// Bidirectional attention over variable-length sequences.
    DenseAttentionVarlen, DenseAttentionVarlenArgs = "dense_attention_varlen" {
        query: read,
        key: read,
        value: read,
        query_offsets: read,
        key_offsets: read,
        max_kv_len: integer,
        max_seqlen_q: integer,
        scale: float,
        causal: integer,
        out: output,
    }
}

operator! {
    /// Attention of one sequence, `[rows, heads, head_dim]`.
    DenseAttention, DenseAttentionArgs = "dense_attention" {
        query: read,
        key: read,
        value: read,
        scale: float,
        causal: integer,
        out: output,
    }
}

operator! {
    /// Inverse frequencies repeated once per axis, `[dim / 2]` FP32.
    RopeFrequencies, RopeFrequenciesArgs = "rope_frequencies" {
        theta: float,
        dim: integer,
        axes: integer,
        out: output,
    }
}

/// Rotation factor tables of `positions`, `[axes, tokens]` coordinates.
pub struct RotaryFactors;

pub struct RotaryFactorsArgs<'a> {
    pub positions: &'a Tensor,
    pub inv_freq: &'a Tensor,
    pub sections: &'a str,
    pub interleaved: usize,
    pub cos: &'a mut Tensor,
    pub sin: &'a mut Tensor,
}

impl Op for RotaryFactors {
    const NAME: &'static str = "rotary_factors";
    type Args<'a> = RotaryFactorsArgs<'a>;

    fn arguments<'a>(arguments: &'a mut RotaryFactorsArgs<'_>) -> Vec<Arg<'a>> {
        vec![
            Arg::Read(arguments.positions),
            Arg::Read(arguments.inv_freq),
            Arg::Text(arguments.sections),
            Arg::Integer(arguments.interleaved),
            Arg::Output(arguments.cos),
            Arg::Output(arguments.sin),
        ]
    }

    fn from_arguments<'a>(arguments: Vec<Arg<'a>>) -> uniserve::Result<RotaryFactorsArgs<'a>> {
        let [positions, inv_freq, sections, interleaved, cos, sin] =
            listed(Self::NAME, arguments)?;
        Ok(RotaryFactorsArgs {
            positions: positions.read()?,
            inv_freq: inv_freq.read()?,
            sections: sections.text()?,
            interleaved: interleaved.integer()?,
            cos: cos.output()?,
            sin: sin.output()?,
        })
    }
}

operator! {
    /// Sinusoidal embedding of host tensor `times`, `[times, dim]` FP32 on the host.
    Sinusoidal, SinusoidalArgs = "sinusoidal" { times: read, dim: integer, out: output }
}

operator! {
    /// One Euler step of a flow-matching trajectory.
    EulerStep, EulerStepArgs = "euler_step" {
        sample: read,
        velocity: read,
        sigma: float,
        sigma_next: float,
        out: output,
    }
}

operator! {
    /// `out = sample + sample · (sigma − 1)`.
    ScaleNoise, ScaleNoiseArgs = "scale_noise" { sample: read, sigma: float, out: output }
}

operator! {
    /// `out = t · sample + (1 − t) · noise`.
    AddNoise, AddNoiseArgs = "add_noise" { sample: read, noise: read, t: float, out: output }
}

operator! {
    /// Video sparse attention tile preparation.
    VsaPrepareTiles, VsaPrepareTilesArgs = "vsa_prepare_tiles" {
        query: write,
        key: write,
        value: write,
        query_gain: read,
        key_gain: read,
        cos: read,
        sin: read,
        sizes: read,
        tile_rows: integer,
        rotated: integer,
        eps: float,
        pooled: output,
    }
}

operator! {
    /// Scores of query tile means against key tile means.
    VsaScores, VsaScoresArgs = "vsa_scores" { pooled_query: read, pooled_key: read, out: output }
}

operator! {
    /// Key tiles selected for each query tile.
    VsaSelectTiles, VsaSelectTilesArgs = "vsa_select_tiles" {
        scores: read,
        sizes: read,
        segments: read,
        keep: read,
        query_offset: integer,
        indices: output,
        counts: output,
    }
}

operator! {
    /// Sparse attention of each query tile over selected key tiles.
    SparseAttention, SparseAttentionArgs = "sparse_attention" {
        query: read,
        key: read,
        value: read,
        indices: read,
        counts: read,
        sizes: read,
        tile_rows: integer,
        max_keys: integer,
        dtype: integer,
        out: output,
    }
}

operator! {
    /// Zeros rows past each tile's valid size in place.
    VsaZeroPadding, VsaZeroPaddingArgs = "vsa_zero_padding" {
        values: write,
        sizes: read,
        tile_rows: integer,
    }
}

operator! {
    /// Compressed branch over tile means.
    VsaCompressPooled, VsaCompressPooledArgs = "vsa_compress_pooled" {
        scores: read,
        values: read,
        sizes: read,
        max_tiles: integer,
        dtype: integer,
        out: output,
    }
}

operator! {
    /// `fine += gate · compressed[tile of the row]` in place.
    VsaAddGatedTiles, VsaAddGatedTilesArgs = "vsa_add_gated_tiles" {
        fine: write,
        compressed: read,
        gate: read,
        tile_rows: integer,
    }
}

operator! {
    /// Composed gated row blocks for sequence-parallel return.
    VsaComposeGatedRows, VsaComposeGatedRowsArgs = "vsa_compose_gated_rows" {
        fine: read,
        compressed: read,
        gate: read,
        tile_rows: integer,
        first: integer,
        count: integer,
        members: integer,
        out: output,
    }
}

operator! {
    /// `out = rms_norm(x) · weight` cast to `dtype`.
    RmsNormAs, RmsNormAsArgs = "rms_norm_as" {
        x: read,
        weight: read,
        eps: float,
        dtype: integer,
        out: output,
    }
}

operator! {
    /// `residual = hidden + scale · update`, then `normalized = rms_norm(residual) · weight`.
    ScaledResidualRmsNorm, ScaledResidualRmsNormArgs = "scaled_residual_rms_norm" {
        hidden: read,
        update: read,
        scale: read,
        weight: read,
        eps: float,
        normalized: output,
        residual: output,
    }
}

operator! {
    /// `out = layer_norm(hidden + scale · update) · weight + bias`.
    ScaledResidualLayerNorm, ScaledResidualLayerNormArgs = "scaled_residual_layer_norm" {
        hidden: read,
        update: read,
        scale: read,
        weight: read,
        bias: read,
        eps: float,
        out: output,
    }
}

operator! {
    /// `out = value · silu(gate)` of a packed `[value | gate]` tensor.
    ValueFirstSwiglu, ValueFirstSwigluArgs = "value_first_swiglu" { value_gate: read, out: output }
}

operator! {
    /// RMS normalization and RoPE on query and key heads in place.
    QkRmsRope, QkRmsRopeArgs = "qk_rms_rope" {
        query: write,
        key: write,
        cos: read,
        sin: read,
        eps: float,
    }
}

operator! {
    /// Cell coordinates of a `[frames, height, width]` grid, `[3, cells]` FP32 on the host.
    GridPositions, GridPositionsArgs = "grid_positions" {
        frames: integer,
        height: integer,
        width: integer,
        scale: float,
        out: output,
    }
}

/// Joins a grid of overlapping raster tiles.
pub struct StitchTiles;

pub struct StitchTilesArgs<'a> {
    pub rasters: &'a Tensor,
    pub rows: &'a str,
    pub columns: &'a str,
    pub out: &'a mut Tensor,
}

impl Op for StitchTiles {
    const NAME: &'static str = "stitch_tiles";
    type Args<'a> = StitchTilesArgs<'a>;

    fn arguments<'a>(arguments: &'a mut StitchTilesArgs<'_>) -> Vec<Arg<'a>> {
        vec![
            Arg::Read(arguments.rasters),
            Arg::Text(arguments.rows),
            Arg::Text(arguments.columns),
            Arg::Output(arguments.out),
        ]
    }

    fn from_arguments<'a>(arguments: Vec<Arg<'a>>) -> uniserve::Result<StitchTilesArgs<'a>> {
        let [rasters, rows, columns, out] = listed(Self::NAME, arguments)?;
        Ok(StitchTilesArgs {
            rasters: rasters.read()?,
            rows: rows.text()?,
            columns: columns.text()?,
            out: out.output()?,
        })
    }
}

/// One-dimensional convolution of `x` (`[batch, channels, length]`).
pub struct Conv1d;

pub struct Conv1dArgs<'a> {
    pub x: &'a Tensor,
    pub weight: &'a Tensor,
    pub bias: &'a Tensor,
    pub stride: usize,
    pub padding: usize,
    pub dilation: usize,
    pub groups: usize,
    pub out: &'a mut Tensor,
}

impl Op for Conv1d {
    const NAME: &'static str = "conv1d";
    type Args<'a> = Conv1dArgs<'a>;

    fn arguments<'a>(arguments: &'a mut Conv1dArgs<'_>) -> Vec<Arg<'a>> {
        vec![
            Arg::Read(arguments.x),
            Arg::Read(arguments.weight),
            if arguments.bias.handle() == 0 {
                Arg::Integer(0)
            } else {
                Arg::Read(arguments.bias)
            },
            Arg::Integer(arguments.stride),
            Arg::Integer(arguments.padding),
            Arg::Integer(arguments.dilation),
            Arg::Integer(arguments.groups),
            Arg::Output(arguments.out),
        ]
    }

    fn from_arguments<'a>(arguments: Vec<Arg<'a>>) -> uniserve::Result<Conv1dArgs<'a>> {
        let [x, weight, bias, stride, padding, dilation, groups, out] =
            listed(Self::NAME, arguments)?;
        static UNBOUND: std::sync::LazyLock<Tensor> = std::sync::LazyLock::new(Tensor::unbound);
        let bias = match bias {
            Arg::Integer(0) => &*UNBOUND,
            other => other.read()?,
        };
        Ok(Conv1dArgs {
            x: x.read()?,
            weight: weight.read()?,
            bias,
            stride: stride.integer()?,
            padding: padding.integer()?,
            dilation: dilation.integer()?,
            groups: groups.integer()?,
            out: out.output()?,
        })
    }
}

/// Transposed one-dimensional convolution.
pub struct ConvTranspose1d;

pub struct ConvTranspose1dArgs<'a> {
    pub x: &'a Tensor,
    pub weight: &'a Tensor,
    pub bias: &'a Tensor,
    pub stride: usize,
    pub padding: usize,
    pub dilation: usize,
    pub groups: usize,
    pub out: &'a mut Tensor,
}

impl Op for ConvTranspose1d {
    const NAME: &'static str = "conv_transpose1d";
    type Args<'a> = ConvTranspose1dArgs<'a>;

    fn arguments<'a>(arguments: &'a mut ConvTranspose1dArgs<'_>) -> Vec<Arg<'a>> {
        vec![
            Arg::Read(arguments.x),
            Arg::Read(arguments.weight),
            if arguments.bias.handle() == 0 {
                Arg::Integer(0)
            } else {
                Arg::Read(arguments.bias)
            },
            Arg::Integer(arguments.stride),
            Arg::Integer(arguments.padding),
            Arg::Integer(arguments.dilation),
            Arg::Integer(arguments.groups),
            Arg::Output(arguments.out),
        ]
    }

    fn from_arguments<'a>(arguments: Vec<Arg<'a>>) -> uniserve::Result<ConvTranspose1dArgs<'a>> {
        let [x, weight, bias, stride, padding, dilation, groups, out] =
            listed(Self::NAME, arguments)?;
        static UNBOUND: std::sync::LazyLock<Tensor> = std::sync::LazyLock::new(Tensor::unbound);
        let bias = match bias {
            Arg::Integer(0) => &*UNBOUND,
            other => other.read()?,
        };
        Ok(ConvTranspose1dArgs {
            x: x.read()?,
            weight: weight.read()?,
            bias,
            stride: stride.integer()?,
            padding: padding.integer()?,
            dilation: dilation.integer()?,
            groups: groups.integer()?,
            out: out.output()?,
        })
    }
}

operator! {
    /// DAC Snake activation.
    Snake, SnakeArgs = "snake" { x: read, alpha: read, out: output }
}

operator! {
    /// Adaptive average pool to `columns`.
    AdaptiveAvgPool, AdaptiveAvgPoolArgs = "adaptive_avg_pool" {
        x: read,
        columns: integer,
        out: output,
    }
}

operator! {
    /// BigVGAN anti-aliased periodic activation.
    Activation1d, Activation1dArgs = "activation1d" {
        x: read,
        alpha: read,
        beta: read,
        filter_up: read,
        filter_down: read,
        ratio: integer,
        out: output,
    }
}

operator! {
    /// Linear fade of `current` against `previous` along `axis`.
    Blend, BlendArgs = "blend" {
        previous: read,
        current: read,
        extent: integer,
        axis: integer,
        out: output,
    }
}

/// Padding modes for [`CausalPad`] and [`FrameNormPad`].
pub mod padding {
    pub const REFLECT: usize = 0;
    pub const REPLICATE: usize = 1;
}

/// Product precision for [`Conv3d`].
pub mod precision {
    pub const EXACT: usize = 0;
    pub const TF32: usize = 1;
}

/// Three-dimensional convolution of `x` (`[batch, channels, frames, rows, columns]`).
pub struct Conv3d;

pub struct Conv3dArgs<'a> {
    pub x: &'a Tensor,
    pub weight: &'a Tensor,
    pub bias: &'a Tensor,
    pub config: &'a str,
    pub groups: usize,
    pub precision: usize,
    pub out: &'a mut Tensor,
}

impl Op for Conv3d {
    const NAME: &'static str = "conv3d";
    type Args<'a> = Conv3dArgs<'a>;

    fn arguments<'a>(arguments: &'a mut Conv3dArgs<'_>) -> Vec<Arg<'a>> {
        vec![
            Arg::Read(arguments.x),
            Arg::Read(arguments.weight),
            if arguments.bias.handle() == 0 {
                Arg::Integer(0)
            } else {
                Arg::Read(arguments.bias)
            },
            Arg::Text(arguments.config),
            Arg::Integer(arguments.groups),
            Arg::Integer(arguments.precision),
            Arg::Output(arguments.out),
        ]
    }

    fn from_arguments<'a>(arguments: Vec<Arg<'a>>) -> uniserve::Result<Conv3dArgs<'a>> {
        let [x, weight, bias, config, groups, precision, out] = listed(Self::NAME, arguments)?;
        static UNBOUND: std::sync::LazyLock<Tensor> = std::sync::LazyLock::new(Tensor::unbound);
        let bias = match bias {
            Arg::Integer(0) => &*UNBOUND,
            other => other.read()?,
        };
        Ok(Conv3dArgs {
            x: x.read()?,
            weight: weight.read()?,
            bias,
            config: config.text()?,
            groups: groups.integer()?,
            precision: precision.integer()?,
            out: out.output()?,
        })
    }
}

/// Causal padding of `[batch, channels, frames, rows, columns]`.
pub struct CausalPad;

pub struct CausalPadArgs<'a> {
    pub x: &'a Tensor,
    pub spatial: &'a str,
    pub front: usize,
    pub padding: usize,
    pub out: &'a mut Tensor,
}

impl Op for CausalPad {
    const NAME: &'static str = "causal_pad";
    type Args<'a> = CausalPadArgs<'a>;

    fn arguments<'a>(arguments: &'a mut CausalPadArgs<'_>) -> Vec<Arg<'a>> {
        vec![
            Arg::Read(arguments.x),
            Arg::Text(arguments.spatial),
            Arg::Integer(arguments.front),
            Arg::Integer(arguments.padding),
            Arg::Output(arguments.out),
        ]
    }

    fn from_arguments<'a>(arguments: Vec<Arg<'a>>) -> uniserve::Result<CausalPadArgs<'a>> {
        let [x, spatial, front, padding, out] = listed(Self::NAME, arguments)?;
        Ok(CausalPadArgs {
            x: x.read()?,
            spatial: spatial.text()?,
            front: front.integer()?,
            padding: padding.integer()?,
            out: out.output()?,
        })
    }
}

/// Group normalization, SiLU, and causal padding.
pub struct FrameNormPad;

pub struct FrameNormPadArgs<'a> {
    pub x: &'a Tensor,
    pub weight: &'a Tensor,
    pub bias: &'a Tensor,
    pub groups: usize,
    pub eps: f32,
    pub spatial: &'a str,
    pub front: usize,
    pub padding: usize,
    pub out: &'a mut Tensor,
}

impl Op for FrameNormPad {
    const NAME: &'static str = "frame_norm_pad";
    type Args<'a> = FrameNormPadArgs<'a>;

    fn arguments<'a>(arguments: &'a mut FrameNormPadArgs<'_>) -> Vec<Arg<'a>> {
        vec![
            Arg::Read(arguments.x),
            Arg::Read(arguments.weight),
            Arg::Read(arguments.bias),
            Arg::Integer(arguments.groups),
            Arg::Float(arguments.eps),
            Arg::Text(arguments.spatial),
            Arg::Integer(arguments.front),
            Arg::Integer(arguments.padding),
            Arg::Output(arguments.out),
        ]
    }

    fn from_arguments<'a>(arguments: Vec<Arg<'a>>) -> uniserve::Result<FrameNormPadArgs<'a>> {
        let [x, weight, bias, groups, eps, spatial, front, padding, out] =
            listed(Self::NAME, arguments)?;
        Ok(FrameNormPadArgs {
            x: x.read()?,
            weight: weight.read()?,
            bias: bias.read()?,
            groups: groups.integer()?,
            eps: eps.float()?,
            spatial: spatial.text()?,
            front: front.integer()?,
            padding: padding.integer()?,
            out: out.output()?,
        })
    }
}

operator! {
    /// Counter-based Philox normal draws in `like`'s shape and dtype.
    PhiloxNormalLike, PhiloxNormalLikeArgs = "philox_normal_like" {
        like: read,
        seed_low: integer,
        seed_high: integer,
        offset: integer,
        out: output,
    }
}

operator! {
    /// `out = min(max(x, low), high)`.
    Clamp, ClampArgs = "clamp" { x: read, low: float, high: float, out: output }
}

operator! {
    /// `out = e^x`.
    Exp, ExpArgs = "exp" { x: read, out: output }
}

operator! {
    /// `out = x · mul + add`.
    Affine, AffineArgs = "affine" { x: read, mul: float, add: float, out: output }
}

operator! {
    /// `out = (x − mean) / sqrt(var + eps) · weight + bias`.
    LayerNorm, LayerNormArgs = "layer_norm" { x: read, weight: read, bias: read, eps: float, out: output }
}

operator! {
    /// Exact GELU.
    Gelu, GeluArgs = "gelu" { x: read, out: output }
}

operator! {
    /// GELU tanh approximation.
    GeluTanh, GeluTanhArgs = "gelu_tanh" { x: read, out: output }
}

operator! {
    /// Applies rotary embeddings `(cos, sin)` to each head of `x`.
    ApplyRotaryEmb, ApplyRotaryEmbArgs = "apply_rotary_emb" {
        x: read,
        cos: read,
        sin: read,
        out: output,
    }
}
