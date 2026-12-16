//! Rotary head transforms and Q/KV normalization and quantization.

use hlse::compute::{self, Arg, Constant, Grid, Value};
use hlse::kernel::{Kernel, Op, listed};
use hlse::tensor::{DType, Tensor};
use hlse::{Error, Result, register};
use layers::ops::TensorExt;

use super::{HC_ROPE_QUANT_SM100, Param, capability_at_least, launch, warps};

/// The rotation a layer's programs turn its rows by.
#[derive(Clone, Copy)]
pub struct Rotation<'a> {
    pub freq: &'a Tensor,
    pub yarn: Option<(f32, f32, f32)>,
}

impl<'a> Rotation<'a> {
    pub(super) fn params(&self) -> [Param<'a>; 3] {
        let (factor, low, high) = self.yarn.unwrap_or((1.0, 0.0, 1.0));
        [
            Param::Float("factor", factor),
            Param::Float("low", low),
            Param::Float("high", high),
        ]
    }

    pub(super) fn constants(&self) -> [Constant; 2] {
        [
            ("ROPE", Value::from(2 * self.freq.len())),
            ("YARN", Value::Bool(self.yarn.is_some())),
        ]
    }

    pub(super) fn arguments(&self) -> [Arg<'a>; 5] {
        let (factor, low, high) = self.yarn.unwrap_or((1.0, 0.0, 1.0));
        [
            Arg::Read(self.freq),
            Arg::from(usize::from(self.yarn.is_some())),
            Arg::from(factor),
            Arg::from(low),
            Arg::from(high),
        ]
    }

    pub(super) fn from_arguments(
        [freq, has_yarn, factor, low, high]: [Arg<'a>; 5],
    ) -> Result<Self> {
        let yarn = match has_yarn.integer()? {
            0 => None,
            _ => Some((factor.float()?, low.float()?, high.float()?)),
        };
        Ok(Self {
            freq: freq.read()?,
            yarn,
        })
    }
}

/// Fused inverse RoPE + per-32 MXFP8 quantization of attention output `[tokens, heads, 512]`.
pub struct RopeHeadsInvQuantArgs<'a> {
    pub x: &'a Tensor,
    pub positions: &'a Tensor,
    pub rotation: Rotation<'a>,
    pub codes: &'a mut Tensor,
    pub scales: &'a mut Tensor,
}

pub struct RopeHeadsInvQuant;

impl Op for RopeHeadsInvQuant {
    const NAME: &'static str = "rope_heads_inv_quant";
    type Args<'a> = RopeHeadsInvQuantArgs<'a>;

    fn arguments<'a>(a: &'a mut RopeHeadsInvQuantArgs<'_>) -> Vec<Arg<'a>> {
        let mut arguments = vec![Arg::Read(a.x), Arg::Read(a.positions)];
        arguments.extend(a.rotation.arguments());
        arguments.extend([Arg::Write(a.codes), Arg::Write(a.scales)]);
        arguments
    }

    fn from_arguments<'a>(arguments: Vec<Arg<'a>>) -> Result<RopeHeadsInvQuantArgs<'a>> {
        let [
            x,
            positions,
            freq,
            has_yarn,
            factor,
            low,
            high,
            codes,
            scales,
        ] = listed(Self::NAME, arguments)?;
        Ok(RopeHeadsInvQuantArgs {
            x: x.read()?,
            positions: positions.read()?,
            rotation: Rotation::from_arguments([freq, has_yarn, factor, low, high])?,
            codes: codes.write()?,
            scales: scales.write()?,
        })
    }
}

pub(super) struct RopeHeadsInvQuantKernel;

impl Kernel<RopeHeadsInvQuant> for RopeHeadsInvQuantKernel {
    fn launch(&self, a: RopeHeadsInvQuantArgs<'_>) -> Result<()> {
        let shape = a.x.shape();
        let (tokens, heads, dim) = (shape[0], shape[1], shape[2]);
        if tokens == 0 {
            return Ok(());
        }
        let rope_dim = 2 * a.rotation.freq.len();
        if dim != 512 || rope_dim != 64 || a.x.dtype() != DType::Bf16 {
            return Err(Error::new(format!(
                "rope_heads_inv_quant expects BF16 dim=512 rope=64, got {:?} dim={dim} rope={rope_dim}",
                a.x.dtype()
            )));
        }
        let (factor, low, high) = a.rotation.yarn.unwrap_or((1.0, 0.0, 1.0));
        let module = compute::module(
            HC_ROPE_QUANT_SM100,
            &[
                ("kernel", Value::Text("rope_heads_inv_quant_sm100")),
                ("yarn", Value::Bool(a.rotation.yarn.is_some())),
            ],
        )?;
        let mut args = vec![
            Arg::Read(a.x),
            Arg::Read(a.positions),
            Arg::Read(a.rotation.freq),
            Arg::Write(a.codes),
            Arg::Write(a.scales),
            Arg::from(heads),
            Arg::from(factor),
            Arg::from(low),
            Arg::from(high),
        ];
        compute::launch(&module, Grid::linear(tokens * heads), &mut args)
    }
}

/// The arguments of [`RopeHeads`].
pub struct RopeHeadsArgs<'a> {
    pub x: &'a mut Tensor,
    pub positions: &'a Tensor,
    pub rotation: Rotation<'a>,
    pub quantize: bool,
    pub inverse: bool,
}

pub struct RopeHeads;

impl Op for RopeHeads {
    const NAME: &'static str = "rope_heads";
    type Args<'a> = RopeHeadsArgs<'a>;

    fn arguments<'a>(a: &'a mut RopeHeadsArgs<'_>) -> Vec<Arg<'a>> {
        let mut arguments = vec![Arg::Write(a.x), Arg::Read(a.positions)];
        arguments.extend(a.rotation.arguments());
        arguments.extend([
            Arg::from(usize::from(a.quantize)),
            Arg::from(usize::from(a.inverse)),
        ]);
        arguments
    }

    fn from_arguments<'a>(arguments: Vec<Arg<'a>>) -> Result<RopeHeadsArgs<'a>> {
        let [
            x,
            positions,
            freq,
            has_yarn,
            factor,
            low,
            high,
            quantize,
            inverse,
        ] = listed(Self::NAME, arguments)?;
        Ok(RopeHeadsArgs {
            x: x.write()?,
            positions: positions.read()?,
            rotation: Rotation::from_arguments([freq, has_yarn, factor, low, high])?,
            quantize: quantize.integer::<u64>()? != 0,
            inverse: inverse.integer::<u64>()? != 0,
        })
    }
}

struct RopeHeadsKernel;

impl Kernel<RopeHeads> for RopeHeadsKernel {
    fn launch(&self, a: RopeHeadsArgs<'_>) -> Result<()> {
        let shape = a.x.shape();
        let (tokens, heads, dim) = (shape[0], shape[1], shape[2]);
        if tokens == 0 {
            return Ok(());
        }

        let rope_dim = 2 * a.rotation.freq.len();
        if capability_at_least(10, 0)?
            && !a.quantize
            && rope_dim == 64
            && dim >= rope_dim
            && dim.is_multiple_of(2)
            && a.x.dtype() == DType::Bf16
        {
            let (factor, low, high) = a.rotation.yarn.unwrap_or((1.0, 0.0, 1.0));
            let module = compute::module(
                HC_ROPE_QUANT_SM100,
                &[
                    ("kernel", Value::Text("rope_heads_sm100")),
                    ("dim", Value::from(dim)),
                    ("rope", Value::from(rope_dim)),
                    ("inverse", Value::Bool(a.inverse)),
                    ("yarn", Value::Bool(a.rotation.yarn.is_some())),
                ],
            )?;
            let mut args = vec![
                Arg::Write(a.x),
                Arg::Read(a.positions),
                Arg::Read(a.rotation.freq),
                Arg::from(heads),
                Arg::from(factor),
                Arg::from(low),
                Arg::from(high),
            ];
            return compute::launch(&module, Grid::linear(tokens), &mut args);
        }

        let mut params = vec![
            Param::Write("x_ptr", a.x),
            Param::Read("positions_ptr", a.positions),
            Param::Read("freq_ptr", a.rotation.freq),
            Param::Int("heads", heads),
        ];
        params.extend(a.rotation.params());
        let [rope, yarn] = a.rotation.constants();
        launch(
            "rope_heads",
            params,
            &[
                ("DIM", Value::from(dim)),
                ("QUANT", Value::Bool(a.quantize)),
                ("INVERSE", Value::Bool(a.inverse)),
                rope,
                yarn,
                warps(4),
            ],
            [tokens, heads, 1],
        )
    }
}

/// The arguments of [`RopeHeadsIndex`].
pub struct RopeHeadsIndexArgs<'a> {
    pub x: &'a Tensor,
    pub positions: &'a Tensor,
    pub rotation: Rotation<'a>,
    pub q_codes: &'a mut Tensor,
    pub q_scales: &'a mut Tensor,
}

/// Rotate indexer queries and quantize per 32 to exact E2M1 values in E4M3 + UE8M0 for
/// Blackwell native `tl.dot_scaled(e2m1, e4m3)` scoring.
pub struct RopeHeadsIndex;

impl Op for RopeHeadsIndex {
    const NAME: &'static str = "rope_heads_index";
    type Args<'a> = RopeHeadsIndexArgs<'a>;

    fn arguments<'a>(a: &'a mut RopeHeadsIndexArgs<'_>) -> Vec<Arg<'a>> {
        let mut arguments = vec![Arg::Read(a.x), Arg::Read(a.positions)];
        arguments.extend(a.rotation.arguments());
        arguments.extend([Arg::Write(a.q_codes), Arg::Write(a.q_scales)]);
        arguments
    }

    fn from_arguments<'a>(arguments: Vec<Arg<'a>>) -> Result<RopeHeadsIndexArgs<'a>> {
        let [
            x,
            positions,
            freq,
            has_yarn,
            factor,
            low,
            high,
            q_codes,
            q_scales,
        ] = listed(Self::NAME, arguments)?;
        Ok(RopeHeadsIndexArgs {
            x: x.read()?,
            positions: positions.read()?,
            rotation: Rotation::from_arguments([freq, has_yarn, factor, low, high])?,
            q_codes: q_codes.write()?,
            q_scales: q_scales.write()?,
        })
    }
}

struct RopeHeadsIndexKernel;

impl Kernel<RopeHeadsIndex> for RopeHeadsIndexKernel {
    fn launch(&self, a: RopeHeadsIndexArgs<'_>) -> Result<()> {
        let shape = a.x.shape();
        let pack_fp4 = a.q_codes.dtype() == DType::U8;
        let (tokens, heads, dim, x_stride, x_offset) = match shape.as_slice() {
            [tokens, x_stride] => {
                let q_shape = a.q_codes.shape();
                let heads = q_shape[1];
                let dim = if pack_fp4 { q_shape[2] * 2 } else { q_shape[2] };
                let width = heads * dim;
                if *x_stride < width {
                    return Err(hlse::Error::new(format!(
                        "rope_heads_index: 2D x stride {x_stride} < heads * dim ({width})"
                    )));
                }
                (*tokens, heads, dim, *x_stride, *x_stride - width)
            }
            [tokens, heads, dim] => (*tokens, *heads, *dim, *heads * *dim, 0),
            _ => {
                return Err(hlse::Error::new(format!(
                    "rope_heads_index: expected 2D or 3D x, got shape {shape:?}"
                )));
            }
        };
        if tokens == 0 {
            return Ok(());
        }
        if capability_at_least(10, 0)?
            && heads == 32
            && dim == 128
            && x_stride.is_multiple_of(8)
            && x_offset.is_multiple_of(8)
            && a.rotation.freq.len() == 32
            && a.x.dtype() == DType::Bf16
            && (a.q_codes.dtype() == DType::Fp8 || (pack_fp4 && a.q_codes.shape()[2] == 64))
            && a.q_scales.dtype() == DType::E8m0
        {
            let (factor, low, high) = a.rotation.yarn.unwrap_or((1.0, 0.0, 1.0));
            let mut fields = vec![
                ("kernel", Value::Text("rope_heads_index_sm100")),
                ("yarn", Value::Bool(a.rotation.yarn.is_some())),
            ];
            if x_offset != 0 {
                fields.push(("x_stride", Value::from(x_stride)));
                fields.push(("x_offset", Value::from(x_offset)));
            }
            if pack_fp4 {
                fields.push(("pack_fp4", Value::Bool(true)));
            }
            let module = compute::module(HC_ROPE_QUANT_SM100, &fields)?;
            let mut args = vec![
                Arg::Read(a.x),
                Arg::Read(a.positions),
                Arg::Read(a.rotation.freq),
                Arg::Write(a.q_codes),
                Arg::Write(a.q_scales),
                Arg::from(tokens),
                Arg::from(factor),
                Arg::from(low),
                Arg::from(high),
            ];
            return compute::launch(
                &module,
                Grid::linear((tokens * 512).div_ceil(256)),
                &mut args,
            );
        }
        let x_contig = (shape.len() == 2)
            .then(|| {
                a.x.narrow(1, x_offset, heads * dim)?
                    .contiguous()?
                    .reshape(&[tokens, heads, dim])
            })
            .transpose()?;
        let x_dense = x_contig.as_ref().unwrap_or(a.x);
        let mut params = vec![
            Param::Read("x_ptr", x_dense),
            Param::Read("positions_ptr", a.positions),
            Param::Read("freq_ptr", a.rotation.freq),
            Param::Write("q_codes_ptr", a.q_codes),
            Param::Write("q_scales_ptr", a.q_scales),
            Param::Int("heads", heads),
        ];
        params.extend(a.rotation.params());
        let [rope, yarn] = a.rotation.constants();
        launch(
            "rope_heads_index",
            params,
            &[("DIM", Value::from(dim)), rope, yarn, warps(2)],
            [tokens, heads, 1],
        )
    }
}

/// The arguments of [`SplitQKvNorm`].
pub struct SplitQKvNormArgs<'a> {
    pub q_kv: &'a Tensor,
    pub q_norm: &'a Tensor,
    pub kv_norm: &'a Tensor,
    pub positions: &'a Tensor,
    pub rotation: Rotation<'a>,
    pub eps: f32,
    pub qr_codes: &'a mut Tensor,
    pub qr_scales: &'a mut Tensor,
    pub key_codes: &'a mut Tensor,
    pub key_scales: &'a mut Tensor,
}

/// Fused split, RMSNorm, MXFP8 `qr` quantization and packed MXFP8 window key preparation.
pub struct SplitQKvNorm;

impl Op for SplitQKvNorm {
    const NAME: &'static str = "split_q_kv_norm";
    type Args<'a> = SplitQKvNormArgs<'a>;

    fn arguments<'a>(a: &'a mut SplitQKvNormArgs<'_>) -> Vec<Arg<'a>> {
        let mut arguments = vec![
            Arg::Read(a.q_kv),
            Arg::Read(a.q_norm),
            Arg::Read(a.kv_norm),
            Arg::Read(a.positions),
        ];
        arguments.extend(a.rotation.arguments());
        arguments.extend([
            Arg::from(a.eps),
            Arg::Write(a.qr_codes),
            Arg::Write(a.qr_scales),
            Arg::Write(a.key_codes),
            Arg::Write(a.key_scales),
        ]);
        arguments
    }

    fn from_arguments<'a>(arguments: Vec<Arg<'a>>) -> Result<SplitQKvNormArgs<'a>> {
        let [
            q_kv,
            q_norm,
            kv_norm,
            positions,
            freq,
            has_yarn,
            factor,
            low,
            high,
            eps,
            qr_codes,
            qr_scales,
            key_codes,
            key_scales,
        ] = listed(Self::NAME, arguments)?;
        Ok(SplitQKvNormArgs {
            q_kv: q_kv.read()?,
            q_norm: q_norm.read()?,
            kv_norm: kv_norm.read()?,
            positions: positions.read()?,
            rotation: Rotation::from_arguments([freq, has_yarn, factor, low, high])?,
            eps: eps.float()?,
            qr_codes: qr_codes.write()?,
            qr_scales: qr_scales.write()?,
            key_codes: key_codes.write()?,
            key_scales: key_scales.write()?,
        })
    }
}

pub(super) struct SplitQKvNormKernel;

impl Kernel<SplitQKvNorm> for SplitQKvNormKernel {
    fn launch(&self, a: SplitQKvNormArgs<'_>) -> Result<()> {
        let tokens = a.q_kv.len();
        if tokens == 0 {
            return Ok(());
        }
        let (q_dim, kv_dim) = (a.qr_codes.width(), a.key_codes.width());
        let scale_layout: usize = if a.qr_scales.dtype() == DType::U32 {
            if a.qr_scales.shape() != [q_dim / 128, tokens.next_multiple_of(128)] {
                return Err(Error::new(format!(
                    "split_q_kv_norm MN-major U32 qr_scales shape {:?} != [{}, {}]",
                    a.qr_scales.shape(),
                    q_dim / 128,
                    tokens.next_multiple_of(128),
                )));
            }
            2
        } else if a.qr_scales.shape().len() == 1 {
            let expected = tokens.next_multiple_of(128) * (q_dim / 32).next_multiple_of(4);
            if a.qr_scales.len() != expected {
                return Err(Error::new(format!(
                    "split_q_kv_norm 1D qr_scales len {} != expected {expected}",
                    a.qr_scales.len()
                )));
            }
            1
        } else {
            0
        };
        if capability_at_least(10, 0)?
            && q_dim == 1280
            && kv_dim == 512
            && a.rotation.freq.len() == 32
            && a.q_kv.dtype() == DType::Bf16
            && a.q_norm.dtype() == DType::Bf16
            && a.kv_norm.dtype() == DType::Bf16
            && a.positions.dtype() == DType::I32
            && a.rotation.freq.dtype() == DType::F32
            && a.qr_codes.dtype() == DType::Fp8
            && matches!(a.qr_scales.dtype(), DType::E8m0 | DType::U32)
            && a.key_codes.dtype() == DType::Fp8
            && a.key_scales.dtype() == DType::E8m0
        {
            let (factor, low, high) = a.rotation.yarn.unwrap_or((1.0, 0.0, 1.0));
            let module = compute::module(
                HC_ROPE_QUANT_SM100,
                &[
                    ("kernel", Value::Text("split_q_kv_norm_sm100")),
                    ("yarn", Value::Bool(a.rotation.yarn.is_some())),
                    ("scale_layout", Value::from(scale_layout)),
                ],
            )?;
            let mut args = vec![
                Arg::Read(a.q_kv),
                Arg::Read(a.q_norm),
                Arg::Read(a.kv_norm),
                Arg::Read(a.positions),
                Arg::Read(a.rotation.freq),
                Arg::Write(a.qr_codes),
                Arg::Write(a.qr_scales),
                Arg::Write(a.key_codes),
                Arg::Write(a.key_scales),
                Arg::from(a.eps),
                Arg::from(factor),
                Arg::from(low),
                Arg::from(high),
            ];
            return compute::launch(&module, Grid::linear(tokens), &mut args);
        }
        if scale_layout != 0 {
            return Err(Error::new(
                "split_q_kv_norm pre-swizzled/MN-major qr_scales requires sm_100a (q_dim=1280, kv_dim=512)",
            ));
        }
        let mut params = vec![
            Param::Read("q_kv_ptr", a.q_kv),
            Param::Read("q_norm_ptr", a.q_norm),
            Param::Read("kv_norm_ptr", a.kv_norm),
            Param::Read("positions_ptr", a.positions),
            Param::Read("freq_ptr", a.rotation.freq),
            Param::Write("qr_codes_ptr", a.qr_codes),
            Param::Write("qr_scales_ptr", a.qr_scales),
            Param::Write("key_codes_ptr", a.key_codes),
            Param::Write("key_scales_ptr", a.key_scales),
            Param::Float("eps", a.eps),
        ];
        params.extend(a.rotation.params());
        let [rope, yarn] = a.rotation.constants();
        launch(
            "split_q_kv_norm",
            params,
            &[
                ("Q_DIM", Value::from(q_dim)),
                ("Q_PADDED", Value::from(q_dim.next_power_of_two())),
                ("KV_DIM", Value::from(kv_dim)),
                rope,
                yarn,
                warps(4),
            ],
            [tokens, 2, 1],
        )
    }
}

pub(super) fn register() {
    register::kernel::<RopeHeads>("", RopeHeadsKernel);
    register::kernel::<RopeHeadsInvQuant>("", RopeHeadsInvQuantKernel);
    register::kernel::<RopeHeadsIndex>("", RopeHeadsIndexKernel);
    register::kernel::<SplitQKvNorm>("", SplitQKvNormKernel);
}
