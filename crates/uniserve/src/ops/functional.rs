//! The operators of the layer library ([`crate::nn`]): projections, activations, normalizations,
//! attention, rotary embeddings, noise and the solver steps of a diffusion schedule, each named
//! as the function of today's tensor library that computes it.

operator! {
    /// `out = x · weightᵀ + bias`.
    Linear, LinearArgs = "linear" { x: read, weight: read, bias: read, out: output }
}

operator! {
    /// `out = x · sigmoid(x)`.
    Silu, SiluArgs = "silu" { x: read, out: output }
}

operator! {
    /// `out = rms_norm(x) · weight · (1 + scale[rows]) + shift[rows]`: each row normalized and
    /// modulated by the row of the tables `rows` names, in `x`'s type.
    ModulatedRmsNorm, ModulatedRmsNormArgs = "modulated_rms_norm" {
        x: read,
        weight: read,
        shift: read,
        scale: read,
        /// `[rows]` U32: each row's modulation row.
        rows: read,
        eps: float,
        out: output,
    }
}

operator! {
    /// `residual = hidden + gate[rows] · update`, then `normalized = rms_norm(residual) · weight ·
    /// (1 + scale[rows]) + shift[rows]`: a block's gated update added into the stream and the
    /// stream normalized for the next half of the block.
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
    /// Bidirectional attention over sequences of variable length: the queries of sequence `i`
    /// are rows `query_offsets[i]..query_offsets[i + 1]` and its keys
    /// `key_offsets[i]..key_offsets[i + 1]`, `[rows, heads, head_dim]` each.
    DenseAttentionVarlen, DenseAttentionVarlenArgs = "dense_attention_varlen" {
        query: read,
        key: read,
        value: read,
        query_offsets: read,
        key_offsets: read,
        /// The most keys a sequence holds: what the kernel is compiled for.
        max_kv_len: integer,
        /// The most queries a sequence holds, or zero when the kernel takes the bound itself.
        max_seqlen_q: integer,
        scale: float,
        /// `1` masks each query's later keys.
        causal: integer,
        out: output,
    }
}

operator! {
    /// Attention of one sequence, `[rows, heads, head_dim]` each: every query over every key,
    /// or with `causal` over the keys up to its own row.
    DenseAttention, DenseAttentionArgs = "dense_attention" {
        query: read,
        key: read,
        value: read,
        scale: float,
        /// `1` masks each query's later keys.
        causal: integer,
        out: output,
    }
}

operator! {
    /// The inverse frequencies of a rotary embedding: `1 / theta^(2i / (dim / axes))` in FP32 for
    /// each pair of one axis's share of `dim` channels, repeated once per axis, `[dim / 2]` FP32.
    RopeFrequencies, RopeFrequenciesArgs = "rope_frequencies" {
        theta: float,
        dim: integer,
        axes: integer,
        out: output,
    }
}

/// The rotation factor tables of `positions`, `[axes, tokens]` coordinates: each section of the
/// rotated channels turns by its own axis's coordinate. `cos` and `sin` are FP32 `[tokens,
/// pairs]`.
pub struct RotaryFactors;

/// The arguments of [`RotaryFactors`].
pub struct RotaryFactorsArgs<'a> {
    pub positions: &'a crate::tensor::Tensor,
    pub inv_freq: &'a crate::tensor::Tensor,
    /// The rotated channels of each axis in axis order, written `"48,40,40"`.
    pub sections: &'a str,
    /// `1` when the axes cycle over the frequencies (interleaved M-RoPE), `0` when each owns a
    /// contiguous block of them.
    pub interleaved: usize,
    pub cos: &'a mut crate::tensor::Tensor,
    pub sin: &'a mut crate::tensor::Tensor,
}

impl super::core::Op for RotaryFactors {
    const NAME: &'static str = "rotary_factors";
    type Args<'a> = RotaryFactorsArgs<'a>;

    fn arguments<'a>(arguments: &'a mut RotaryFactorsArgs<'_>) -> Vec<crate::ops::device::Arg<'a>> {
        vec![
            crate::ops::device::Arg::Read(arguments.positions),
            crate::ops::device::Arg::Read(arguments.inv_freq),
            crate::ops::device::Arg::Text(arguments.sections),
            crate::ops::device::Arg::Integer(arguments.interleaved),
            crate::ops::device::Arg::Output(arguments.cos),
            crate::ops::device::Arg::Output(arguments.sin),
        ]
    }

    fn from_arguments<'a>(
        arguments: Vec<crate::ops::device::Arg<'a>>,
    ) -> crate::Result<RotaryFactorsArgs<'a>> {
        let [positions, inv_freq, sections, interleaved, cos, sin] =
            super::core::listed(Self::NAME, arguments)?;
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
    /// The sinusoidal embedding of each time of the host tensor `times`, `[times, dim]` FP32 on
    /// the host: the cosines of the frequency ladder, then the sines.
    Sinusoidal, SinusoidalArgs = "sinusoidal" { times: read, dim: integer, out: output }
}

operator! {
    /// One Euler step of a flow-matching trajectory: `out = sample + velocity · (sigma −
    /// sigma_next)`, computed in FP32 and rounded to the sample's type.
    EulerStep, EulerStepArgs = "euler_step" {
        sample: read,
        velocity: read,
        sigma: float,
        sigma_next: float,
        out: output,
    }
}

operator! {
    /// A draw scaled to the level `sigma`: `out = sample + sample · (sigma − 1)`.
    ScaleNoise, ScaleNoiseArgs = "scale_noise" { sample: read, sigma: float, out: output }
}

operator! {
    /// A clean sample noised to the level `t`: `out = t · sample + (1 − t) · noise`.
    AddNoise, AddNoiseArgs = "add_noise" { sample: read, noise: read, t: float, out: output }
}

operator! {
    /// Video sparse attention's tile preparation, in place: each projection's rows
    /// (`[rows, heads, head_dim]`) past a tile's valid size zeroed, the queries and keys
    /// normalized by their gains and their first `rotated` channels turned, and `pooled`
    /// (`[3, tiles, heads, head_dim]`) each tile's mean of the three.
    VsaPrepareTiles, VsaPrepareTilesArgs = "vsa_prepare_tiles" {
        query: write,
        key: write,
        value: write,
        query_gain: read,
        key_gain: read,
        cos: read,
        sin: read,
        /// `[tiles]` U32: each tile's valid rows.
        sizes: read,
        tile_rows: integer,
        rotated: integer,
        eps: float,
        pooled: output,
    }
}

operator! {
    /// The scores of each query tile's mean against each key tile's mean, `[heads, query tiles,
    /// key tiles]` FP32.
    VsaScores, VsaScoresArgs = "vsa_scores" { pooled_query: read, pooled_key: read, out: output }
}

operator! {
    /// The key tiles each query tile attends: the `keep` best of each segment's live tiles by
    /// score, as the tile indices and their counts.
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
    /// Attention of each query tile over the key tiles it selected, `[rows, heads, head_dim]` in
    /// the element type `dtype` (a boundary code).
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
    /// Zeros the rows of `values` past each tile's valid size, in place.
    VsaZeroPadding, VsaZeroPaddingArgs = "vsa_zero_padding" {
        values: write,
        sizes: read,
        tile_rows: integer,
    }
}

operator! {
    /// The compressed branch: each query tile's softmax over every live key tile's score,
    /// applied to the tiles' mean values, `[query tiles, heads, head_dim]` in `dtype`.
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
    /// `fine += gate · compressed[tile of the row]`, in place: the compressed branch folded into
    /// the fine attention by the block's gate.
    VsaAddGatedTiles, VsaAddGatedTilesArgs = "vsa_add_gated_tiles" {
        fine: write,
        compressed: read,
        gate: read,
        tile_rows: integer,
    }
}

operator! {
    /// One row interval of every member's gated rows, member by member: the send buffer of a
    /// sequence split's return. `fine` and `gate` hold every member's rows of this member's
    /// heads, `[members · owner rows, heads, head_dim]`, and `compressed` the compressed branch
    /// of every tile; `out` is `[members, count, heads, head_dim]`, block `m` holding
    /// `fine + gate · compressed[tile of the row]` over rows `m · owner rows + first` and the
    /// `count` after. On the device the owner rows and the interval are whole 16-row blocks.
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
    /// `out = rms_norm(x) · weight` written in the element type `dtype` (a boundary code): a
    /// stream normalized into the type its next projection reads.
    RmsNormAs, RmsNormAsArgs = "rms_norm_as" {
        x: read,
        weight: read,
        eps: float,
        dtype: integer,
        out: output,
    }
}

operator! {
    /// `residual = hidden + scale · update` in the stream's type, then `normalized =
    /// rms_norm(residual) · weight` in the update's type: a block's scaled update folded into the
    /// next normalization.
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
    /// `out = value · silu(gate)` of a packed row holding the value half, then the gate half,
    /// rounded once.
    ValueFirstSwiglu, ValueFirstSwigluArgs = "value_first_swiglu" { value_gate: read, out: output }
}

operator! {
    /// Each head of `query` and `key`, `[tokens, heads, head_dim]`, normalized by RMS alone and
    /// its leading channels rotated by the factor tables, in place.
    QkRmsRope, QkRmsRopeArgs = "qk_rms_rope" {
        query: write,
        key: write,
        cos: read,
        sin: read,
        eps: float,
    }
}

operator! {
    /// The coordinates of every cell of a `[frames, height, width]` grid, each axis's cell
    /// centres spread over `scale`: `[3, cells]` FP32 on the host.
    GridPositions, GridPositionsArgs = "grid_positions" {
        frames: integer,
        height: integer,
        width: integer,
        scale: float,
        out: output,
    }
}

/// Joins a grid of overlapping raster tiles: each tile's leading rows and columns faded against
/// the neighbour it overlaps, and the cells each tile keeps set in place.
pub struct StitchTiles;

/// The arguments of [`StitchTiles`].
pub struct StitchTilesArgs<'a> {
    /// `[tiles, ..., rows, columns]`, row-major over the grid.
    pub rasters: &'a crate::tensor::Tensor,
    /// Each grid row's and each grid column's cells in the stitched raster, written
    /// `"0..256,192..448"`.
    pub rows: &'a str,
    pub columns: &'a str,
    pub out: &'a mut crate::tensor::Tensor,
}

impl super::core::Op for StitchTiles {
    const NAME: &'static str = "stitch_tiles";
    type Args<'a> = StitchTilesArgs<'a>;

    fn arguments<'a>(arguments: &'a mut StitchTilesArgs<'_>) -> Vec<crate::ops::device::Arg<'a>> {
        vec![
            crate::ops::device::Arg::Read(arguments.rasters),
            crate::ops::device::Arg::Text(arguments.rows),
            crate::ops::device::Arg::Text(arguments.columns),
            crate::ops::device::Arg::Output(arguments.out),
        ]
    }

    fn from_arguments<'a>(
        arguments: Vec<crate::ops::device::Arg<'a>>,
    ) -> crate::Result<StitchTilesArgs<'a>> {
        let [rasters, rows, columns, out] = super::core::listed(Self::NAME, arguments)?;
        Ok(StitchTilesArgs {
            rasters: rasters.read()?,
            rows: rows.text()?,
            columns: columns.text()?,
            out: out.output()?,
        })
    }
}

/// A one-dimensional convolution of `x` (`[batch, channels, length]`) by `weight` (`[out,
/// in / groups, taps]`), with `bias` when it is bound, computed exactly in FP32.
pub struct Conv1d;

/// The arguments of [`Conv1d`].
pub struct Conv1dArgs<'a> {
    pub x: &'a crate::tensor::Tensor,
    pub weight: &'a crate::tensor::Tensor,
    /// The bias, or an unbound tensor for none.
    pub bias: &'a crate::tensor::Tensor,
    pub stride: usize,
    pub padding: usize,
    pub dilation: usize,
    pub groups: usize,
    pub out: &'a mut crate::tensor::Tensor,
}

impl super::core::Op for Conv1d {
    const NAME: &'static str = "conv1d";
    type Args<'a> = Conv1dArgs<'a>;

    fn arguments<'a>(arguments: &'a mut Conv1dArgs<'_>) -> Vec<crate::ops::device::Arg<'a>> {
        use crate::ops::device::Arg;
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

    fn from_arguments<'a>(
        arguments: Vec<crate::ops::device::Arg<'a>>,
    ) -> crate::Result<Conv1dArgs<'a>> {
        let [x, weight, bias, stride, padding, dilation, groups, out] =
            super::core::listed(Self::NAME, arguments)?;
        static UNBOUND: std::sync::LazyLock<crate::tensor::Tensor> =
            std::sync::LazyLock::new(crate::tensor::Tensor::unbound);
        let bias = match bias {
            crate::ops::device::Arg::Integer(0) => &*UNBOUND,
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

/// The transposed one-dimensional convolution of `x` by `weight` (`[in, out / groups,
/// taps]`): an upsampling by `stride`.
pub struct ConvTranspose1d;

/// The arguments of [`ConvTranspose1d`].
pub struct ConvTranspose1dArgs<'a> {
    pub x: &'a crate::tensor::Tensor,
    pub weight: &'a crate::tensor::Tensor,
    pub bias: &'a crate::tensor::Tensor,
    pub stride: usize,
    pub padding: usize,
    pub dilation: usize,
    pub groups: usize,
    pub out: &'a mut crate::tensor::Tensor,
}

impl super::core::Op for ConvTranspose1d {
    const NAME: &'static str = "conv_transpose1d";
    type Args<'a> = ConvTranspose1dArgs<'a>;

    fn arguments<'a>(
        arguments: &'a mut ConvTranspose1dArgs<'_>,
    ) -> Vec<crate::ops::device::Arg<'a>> {
        use crate::ops::device::Arg;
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

    fn from_arguments<'a>(
        arguments: Vec<crate::ops::device::Arg<'a>>,
    ) -> crate::Result<ConvTranspose1dArgs<'a>> {
        let [x, weight, bias, stride, padding, dilation, groups, out] =
            super::core::listed(Self::NAME, arguments)?;
        static UNBOUND: std::sync::LazyLock<crate::tensor::Tensor> =
            std::sync::LazyLock::new(crate::tensor::Tensor::unbound);
        let bias = match bias {
            crate::ops::device::Arg::Integer(0) => &*UNBOUND,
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
    /// DAC's Snake activation of `x`, `[rows, channels, width]`: `x + sin²(alpha · x) / (alpha +
    /// 1e-9)` with `alpha` the channel's frequency, `[channels]`.
    Snake, SnakeArgs = "snake" { x: read, alpha: read, out: output }
}

operator! {
    /// The adaptive average pool of `x`, `[batch, rows, width]`, to one row of `columns`
    /// columns per batch entry: each output column the mean of every row over its window of
    /// `width / columns` input columns, `[batch, 1, columns]`.
    AdaptiveAvgPool, AdaptiveAvgPoolArgs = "adaptive_avg_pool" {
        x: read,
        columns: integer,
        out: output,
    }
}

operator! {
    /// BigVGAN's anti-aliased periodic activation: `x` upsampled by `ratio` through `filter_up`,
    /// the snake `x + sin²(x · e^alpha) / e^beta` applied, and downsampled through `filter_down`.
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
    /// A linear fade of `current`'s first `extent` positions along `axis` against `previous`'s
    /// last `extent`: position `i` weighs `previous` by `1 − i / extent` and `current` by
    /// `i / extent`, in the element type.
    Blend, BlendArgs = "blend" {
        previous: read,
        current: read,
        extent: integer,
        axis: integer,
        out: output,
    }
}

/// How a padding fills past an edge: the `padding` argument of [`CausalPad`] and
/// [`FrameNormPad`].
pub mod padding {
    /// Mirror the rows and columns inside the edge.
    pub const REFLECT: usize = 0;
    /// Repeat the edge row and column.
    pub const REPLICATE: usize = 1;
}

/// How a convolution forms products of FP32 operands: the `precision` argument of [`Conv3d`].
pub mod precision {
    /// Every product is formed in FP32.
    pub const EXACT: usize = 0;
    /// A product may be formed from the operands rounded to TF32.
    pub const TF32: usize = 1;
}

/// A three-dimensional convolution of `x` (`[batch, channels, frames, rows, columns]`) by
/// `weight`, with `bias` when it is bound.
pub struct Conv3d;

/// The arguments of [`Conv3d`].
pub struct Conv3dArgs<'a> {
    pub x: &'a crate::tensor::Tensor,
    pub weight: &'a crate::tensor::Tensor,
    pub bias: &'a crate::tensor::Tensor,
    /// The stride, padding and dilation of each axis, written `"1,2,2;0,0,0;1,1,1"`.
    pub config: &'a str,
    pub groups: usize,
    /// One of [`precision`].
    pub precision: usize,
    pub out: &'a mut crate::tensor::Tensor,
}

impl super::core::Op for Conv3d {
    const NAME: &'static str = "conv3d";
    type Args<'a> = Conv3dArgs<'a>;

    fn arguments<'a>(arguments: &'a mut Conv3dArgs<'_>) -> Vec<crate::ops::device::Arg<'a>> {
        use crate::ops::device::Arg;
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

    fn from_arguments<'a>(
        arguments: Vec<crate::ops::device::Arg<'a>>,
    ) -> crate::Result<Conv3dArgs<'a>> {
        let [x, weight, bias, config, groups, precision, out] =
            super::core::listed(Self::NAME, arguments)?;
        static UNBOUND: std::sync::LazyLock<crate::tensor::Tensor> =
            std::sync::LazyLock::new(crate::tensor::Tensor::unbound);
        let bias = match bias {
            crate::ops::device::Arg::Integer(0) => &*UNBOUND,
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

/// `x` (`[batch, channels, frames, rows, columns]`) padded causally: `front` frames before the
/// first, and the rows and columns `spatial` states (top, bottom, left, right), filled by
/// `padding`.
pub struct CausalPad;

/// The arguments of [`CausalPad`].
pub struct CausalPadArgs<'a> {
    pub x: &'a crate::tensor::Tensor,
    /// `"top,bottom,left,right"`.
    pub spatial: &'a str,
    pub front: usize,
    /// One of [`padding`].
    pub padding: usize,
    pub out: &'a mut crate::tensor::Tensor,
}

impl super::core::Op for CausalPad {
    const NAME: &'static str = "causal_pad";
    type Args<'a> = CausalPadArgs<'a>;

    fn arguments<'a>(arguments: &'a mut CausalPadArgs<'_>) -> Vec<crate::ops::device::Arg<'a>> {
        use crate::ops::device::Arg;
        vec![
            Arg::Read(arguments.x),
            Arg::Text(arguments.spatial),
            Arg::Integer(arguments.front),
            Arg::Integer(arguments.padding),
            Arg::Output(arguments.out),
        ]
    }

    fn from_arguments<'a>(
        arguments: Vec<crate::ops::device::Arg<'a>>,
    ) -> crate::Result<CausalPadArgs<'a>> {
        let [x, spatial, front, padding, out] = super::core::listed(Self::NAME, arguments)?;
        Ok(CausalPadArgs {
            x: x.read()?,
            spatial: spatial.text()?,
            front: front.integer()?,
            padding: padding.integer()?,
            out: out.output()?,
        })
    }
}

/// A group normalization of each frame of `x` (`[batch, channels, frames, rows, columns]`)
/// with its affine `weight` and `bias`, followed by SiLU and the causal padding of
/// [`CausalPad`]: the input of a causal convolution.
pub struct FrameNormPad;

/// The arguments of [`FrameNormPad`].
pub struct FrameNormPadArgs<'a> {
    pub x: &'a crate::tensor::Tensor,
    pub weight: &'a crate::tensor::Tensor,
    pub bias: &'a crate::tensor::Tensor,
    pub groups: usize,
    pub eps: f32,
    /// `"top,bottom,left,right"`.
    pub spatial: &'a str,
    pub front: usize,
    pub padding: usize,
    pub out: &'a mut crate::tensor::Tensor,
}

impl super::core::Op for FrameNormPad {
    const NAME: &'static str = "frame_norm_pad";
    type Args<'a> = FrameNormPadArgs<'a>;

    fn arguments<'a>(arguments: &'a mut FrameNormPadArgs<'_>) -> Vec<crate::ops::device::Arg<'a>> {
        use crate::ops::device::Arg;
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

    fn from_arguments<'a>(
        arguments: Vec<crate::ops::device::Arg<'a>>,
    ) -> crate::Result<FrameNormPadArgs<'a>> {
        let [x, weight, bias, groups, eps, spatial, front, padding, out] =
            super::core::listed(Self::NAME, arguments)?;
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
    /// Standard normal draws of the counter-based stream of `seed` in `like`'s shape and type,
    /// element `i` the draw at `offset + i`.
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
    /// `out = x · mul + add`, in `x`'s type.
    Affine, AffineArgs = "affine" { x: read, mul: float, add: float, out: output }
}

operator! {
    /// `out = (x − mean) / sqrt(var + eps) · weight + bias` over the last axis.
    LayerNorm, LayerNormArgs = "layer_norm" { x: read, weight: read, bias: read, eps: float, out: output }
}

operator! {
    /// The exact GELU, `x · Φ(x)`.
    Gelu, GeluArgs = "gelu" { x: read, out: output }
}

operator! {
    /// GELU's tanh approximation.
    GeluTanh, GeluTanhArgs = "gelu_tanh" { x: read, out: output }
}

operator! {
    /// Each head of `x`, `[tokens, heads, head_dim]`, rotated by the factor tables (vLLM's
    /// `apply_rotary_emb`).
    ApplyRotaryEmb, ApplyRotaryEmbArgs = "apply_rotary_emb" {
        x: read,
        cos: read,
        sin: read,
        out: output,
    }
}
