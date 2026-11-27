//! The tensor primitives: the operators a tensor library's device backend computes with.
//!
//! The base's tensor library computes every device operation it offers (a strided copy, a fill, a
//! window's positions, a conversion, an elementwise function, a gather or scatter along an axis, a
//! reduction) as a call of one of these operators, and resolves the call's kernel in the packages
//! the computation in progress computes with, as a model's own calls resolve. Their kernels are
//! therefore packages', `builtin-kernels` registering one for each and a deployment's module
//! covering any of them at its key.
//!
//! ```text
//! copy_strided         destination[i] = source[i]
//! fill                 destination[i] = bits            (the element's bit pattern)
//! arange               destination[i] = i               (the element's row-major position)
//! cast                 out[i] = convert(x[i])
//! elementwise_unary    out[i] = f(x[i])
//! elementwise_binary   out[i] = lhs[i] ∘ rhs[i]
//! elementwise_where    out[i] = condition[i] ≠ 0 ? on_true[i] : on_false[i]
//! index                gather, scatter_set or scatter_add along one axis
//! reduce               sum, min, max, absmax, argmin or argmax along some axes
//! difference           out = [max |candidate[i] − reference[i]| where they disagree,
//!                             max |reference[i]| over its finite elements]
//! conv                 out = input ⋆ weight (+ bias), one or three spatial axes, or transposed
//! ```
//!
//! Every input is read through its strides, so a broadcast operand is one whose stride is zero
//! along the axes it repeats, and every output is a tensor the caller allocated and the kernel
//! writes in place. The arithmetic of each function is the tensor library's host formula, stated
//! with the base's declaration of the operator (`backends/ops`). An enumeration crosses the
//! module boundary as its enumerator's position in its declaration ([`Unary::ALL`] and its
//! siblings), and a set of axes as one word, bit `k` for axis `k`.

use crate::kernel::{Arg, Op, listed};
use crate::tensor::Tensor;
use crate::{Error, Result};

/// Declares an enumeration that crosses the module boundary as its enumerator's position, with
/// the spelling each enumerator has in a kernel's constants.
macro_rules! enumeration {
    (
        $(#[$meta:meta])*
        $name:ident { $($(#[$variant_meta:meta])* $variant:ident = $spelling:literal),* $(,)? }
    ) => {
        $(#[$meta])*
        #[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
        pub enum $name {
            $($(#[$variant_meta])* $variant),*
        }

        impl $name {
            /// Every enumerator, in declaration order: the position of one is its number at the
            /// module boundary.
            pub const ALL: &'static [Self] = &[$(Self::$variant),*];

            /// The enumerator's spelling in a kernel's constants.
            pub const fn name(self) -> &'static str {
                match self {
                    $(Self::$variant => $spelling),*
                }
            }

            /// The enumerator numbered `number` ([`Self::ALL`]).
            ///
            /// # Errors
            ///
            /// A number no enumerator has.
            pub fn of(number: u64) -> Result<Self> {
                usize::try_from(number)
                    .ok()
                    .and_then(|position| Self::ALL.get(position).copied())
                    .ok_or_else(|| {
                        Error::new(format!(
                            "{number} numbers no {} enumerator",
                            stringify!($name)
                        ))
                    })
            }
        }
    };
}

enumeration! {
    /// The function an `elementwise_unary` evaluates.
    Unary {
        Exp = "exp",
        Log = "log",
        Sin = "sin",
        Cos = "cos",
        Tanh = "tanh",
        Neg = "neg",
        Recip = "recip",
        Sqr = "sqr",
        Sqrt = "sqrt",
        Abs = "abs",
        /// The tanh approximation of the Gaussian error linear unit.
        Gelu = "gelu",
        /// The Gaussian error linear unit through the error function.
        GeluErf = "gelu_erf",
        Erf = "erf",
        Relu = "relu",
        Silu = "silu",
        Sigmoid = "sigmoid",
        Ceil = "ceil",
        Floor = "floor",
        /// The nearest integer, a half away from zero.
        Round = "round",
        Sign = "sign",
        /// `x · a + b`, with the call's two scalars.
        Affine = "affine",
        /// `xᵃ`, with the call's first scalar.
        Powf = "powf",
        /// `x` where it is positive and `(exp(x) − 1) · a` elsewhere, with the call's first scalar.
        Elu = "elu",
    }
}

impl Unary {
    /// Whether the function is closed over the integers, and so exists on an integer element.
    ///
    /// `ceil`, `floor` and `round` are the identity there; the rest wrap as integer arithmetic
    /// does.
    pub const fn integral(self) -> bool {
        matches!(
            self,
            Self::Neg
                | Self::Sqr
                | Self::Abs
                | Self::Relu
                | Self::Ceil
                | Self::Floor
                | Self::Round
                | Self::Sign
                | Self::Affine
        )
    }
}

enumeration! {
    /// The function an `elementwise_binary` evaluates.
    Binary {
        Add = "add",
        Sub = "sub",
        Mul = "mul",
        Div = "div",
        Maximum = "maximum",
        Minimum = "minimum",
        Eq = "eq",
        Ne = "ne",
        Lt = "lt",
        Le = "le",
        Gt = "gt",
        Ge = "ge",
        /// `lhs − rhs · ⌊lhs / rhs⌋`: zero, or of the sign of `rhs` (`torch.remainder`).
        Remainder = "remainder",
        BitwiseAnd = "bitwise_and",
        BitwiseOr = "bitwise_or",
        BitwiseXor = "bitwise_xor",
        BitwiseLeftShift = "bitwise_left_shift",
        BitwiseRightShift = "bitwise_right_shift",
    }
}

impl Binary {
    /// Whether the function exists on the integer element types alone.
    pub const fn integral(self) -> bool {
        matches!(
            self,
            Self::Remainder
                | Self::BitwiseAnd
                | Self::BitwiseOr
                | Self::BitwiseXor
                | Self::BitwiseLeftShift
                | Self::BitwiseRightShift
        )
    }

    /// Whether the function is a comparison, whose result is a `u8` truth value.
    pub const fn compares(self) -> bool {
        matches!(
            self,
            Self::Eq | Self::Ne | Self::Lt | Self::Le | Self::Gt | Self::Ge
        )
    }
}

enumeration! {
    /// The function a `reduce` folds with.
    Reduction {
        Sum = "sum",
        Min = "min",
        Max = "max",
        /// The largest magnitude: what a per-tensor quantization scale is measured from.
        AbsMax = "absmax",
        /// The first position of the least value along the one reduced axis, as `u32`.
        ArgMin = "argmin",
        /// The first position of the greatest value along the one reduced axis, as `u32`.
        ArgMax = "argmax",
    }
}

impl Reduction {
    /// Whether the function returns a position rather than a value.
    pub const fn indexes(self) -> bool {
        matches!(self, Self::ArgMin | Self::ArgMax)
    }
}

enumeration! {
    /// The function an `index` performs along its axis.
    Indexing {
        /// The destination reads the source at the indexed positions: `gather` and
        /// `index_select`.
        Gather = "gather",
        /// The source is stored at the indexed positions of the destination.
        ScatterSet = "scatter_set",
        /// The source is added at the indexed positions of the destination: `scatter_add` and
        /// `index_add`.
        ScatterAdd = "scatter_add",
    }
}

/// Declares a primitive: its arguments, in the order the base lists them, and their reading from
/// a cross-instance argument list.
macro_rules! primitive {
    (
        $(#[$meta:meta])*
        $op:ident, $args:ident = $name:literal {
            $($(#[$field_meta:meta])* $field:ident: $kind:tt),* $(,)?
        }
    ) => {
        $(#[$meta])*
        pub struct $op;

        #[doc = concat!("The arguments of [`", stringify!($op), "`].")]
        pub struct $args<'a> {
            $($(#[$field_meta])* pub $field: primitive!(@type 'a, $kind),)*
        }

        impl Op for $op {
            const NAME: &'static str = $name;
            type Args<'a> = $args<'a>;

            fn arguments<'a>(arguments: &'a mut $args<'_>) -> Vec<Arg<'a>> {
                vec![$(primitive!(@arg $kind, arguments.$field)),*]
            }

            fn from_arguments<'a>(arguments: Vec<Arg<'a>>) -> Result<$args<'a>> {
                let [$($field),*] = listed(Self::NAME, arguments)?;
                Ok($args {
                    $($field: primitive!(@from $kind, $field),)*
                })
            }
        }
    };

    (@type $lifetime:lifetime, read) => { &$lifetime Tensor };
    (@type $lifetime:lifetime, write) => { &$lifetime mut Tensor };
    (@type $lifetime:lifetime, integer) => { usize };
    (@type $lifetime:lifetime, bits) => { u64 };
    (@type $lifetime:lifetime, scalar) => { f64 };
    (@type $lifetime:lifetime, axes) => { Vec<usize> };
    (@type $lifetime:lifetime, $enumeration:ident) => { $enumeration };

    (@arg read, $value:expr) => { Arg::Read($value) };
    (@arg write, $value:expr) => { Arg::Write(&mut *$value) };
    (@arg integer, $value:expr) => { Arg::from($value) };
    (@arg bits, $value:expr) => { Arg::from($value) };
    (@arg scalar, $value:expr) => { Arg::from($value) };
    (@arg axes, $value:expr) => { Arg::from(axes_word(&$value)) };
    (@arg $enumeration:ident, $value:expr) => {
        Arg::from(
            $enumeration::ALL
                .iter()
                .position(|enumerator| *enumerator == $value)
                .unwrap_or(usize::MAX),
        )
    };

    (@from read, $value:ident) => { $value.read()? };
    (@from write, $value:ident) => { $value.write()? };
    (@from integer, $value:ident) => { $value.integer()? };
    (@from bits, $value:ident) => { $value.integer()? };
    (@from scalar, $value:ident) => { $value.float()? };
    (@from axes, $value:ident) => { axes_of($value.integer()?) };
    (@from $enumeration:ident, $value:ident) => { $enumeration::of($value.integer()?)? };
}

/// A set of axes as the word it crosses as: bit `k` set for axis `k`.
fn axes_word(axes: &[usize]) -> u64 {
    axes.iter()
        .filter(|&&axis| axis < u64::BITS as usize)
        .fold(0, |word, &axis| word | (1 << axis))
}

/// The axes of a word [`axes_word`] made, ascending.
fn axes_of(word: u64) -> Vec<usize> {
    (0..u64::BITS as usize)
        .filter(|&axis| word & (1 << axis) != 0)
        .collect()
}

primitive! {
    /// `destination[i] = source[i]` over one shape, the source at any strides and the
    /// destination a row-major window: the move of elements a view, a concatenation and a
    /// contiguous copy are.
    CopyStrided, CopyStridedArgs = "copy_strided" {
        source: read,
        destination: write,
    }
}

primitive! {
    /// `destination[i] = bits`: every element of a row-major window set to one bit pattern, the
    /// element's own, which no conversion rounds.
    Fill, FillArgs = "fill" {
        destination: write,
        bits: bits,
    }
}

primitive! {
    /// `destination[i] = i`: every element of a row-major window set to its row-major position in
    /// the window, counted from zero, in the window's integer element type (`u8`, `i16`, `u32`,
    /// `i32` or `i64`; a position wider than it wraps as the host's `as` conversion does). The
    /// positions are computed on the device, so a forward that needs `0 .. n` moves no host value
    /// for it, as an exact integer `fill` moves none for one integer.
    Arange, ArangeArgs = "arange" {
        destination: write,
    }
}

primitive! {
    /// `out[i] = convert(x[i])`: every element of a strided input converted to the output's
    /// element type, as the host's `as` converts it; a conversion to or from a half-precision
    /// type goes through FP32.
    Cast, CastArgs = "cast" {
        x: read,
        out: write,
    }
}

primitive! {
    /// `out[i] = f(x[i])` over a strided input, with the function's scalars `a` and `b`
    /// ([`Unary`]).
    ElementwiseUnary, ElementwiseUnaryArgs = "elementwise_unary" {
        x: read,
        out: write,
        function: Unary,
        a: scalar,
        b: scalar,
    }
}

primitive! {
    /// `out[i] = lhs[i] ∘ rhs[i]` over strided inputs of one shape ([`Binary`]); a comparison
    /// writes `u8`.
    ElementwiseBinary, ElementwiseBinaryArgs = "elementwise_binary" {
        lhs: read,
        rhs: read,
        out: write,
        function: Binary,
    }
}

primitive! {
    /// `out[i] = condition[i] ≠ 0 ? on_true[i] : on_false[i]` over strided inputs of one shape.
    ElementwiseWhere, ElementwiseWhereArgs = "elementwise_where" {
        condition: read,
        on_true: read,
        on_false: read,
        out: write,
    }
}

primitive! {
    /// Elements read or written at positions `indices` names along `axis` ([`Indexing`]); an
    /// index equal to its type's largest value names no element.
    Index, IndexArgs = "index" {
        source: read,
        indices: read,
        destination: write,
        axis: integer,
        function: Indexing,
    }
}

primitive! {
    /// A strided input folded along `axes` ([`Reduction`]); the output keeps the input's shape
    /// with every reduced extent one.
    Reduce, ReduceArgs = "reduce" {
        x: read,
        out: write,
        axes: axes,
        function: Reduction,
    }
}

primitive! {
    /// The difference of two tensors of one shape and element type, both read through their
    /// strides, as FP32 `[2]`, written whole: `out[0]` is the largest `|candidate[i] −
    /// reference[i]|` over the positions where they disagree (two NaN agree, as two equal values
    /// do), NaN where a disagreeing pair's difference is NaN; `out[1]` is the largest
    /// `|reference[i]|` over the reference's finite elements. Every element is compared as the
    /// FP32 number it denotes. What the base's comparison of an update's two sides measures each
    /// pair of a compared call's written tensors with.
    Difference, DifferenceArgs = "difference" {
        reference: read,
        candidate: read,
        out: write,
    }
}

enumeration! {
    /// The precision a convolution's products of FP32 operands may be formed in; the
    /// accumulation is FP32 in both, and a product of 16-bit operands is exact in FP32 whatever
    /// this says.
    ProductPrecision {
        /// Every product of FP32 operands is formed in FP32.
        Exact = "exact",
        /// A product of FP32 operands may be formed from the operands rounded to TF32.
        Tf32 = "tf32",
    }
}

/// The convolution of the tensor library: one operator for every rank and direction. The rank is
/// the input's, `[n, c, l]` one spatial axis and `[n, c, d, h, w]` three; a transposed
/// convolution is the backward-data pass of the convolution it transposes.
///
/// ```text
/// 3-d             input [n, c, d, h, w]  weight [k, c/groups, t, h, w]   out [n, k, od, oh, ow]
/// 1-d             input [n, c, l]        weight [k, c/groups, t]         out [n, k, ol]
/// transposed 1-d  input [n, c, l]        weight [c, k/groups, t]         out [n, k, ol]
/// ```
///
/// The activations and the output are stored channel-first and contiguous, or both
/// channels-last; the filter is packed `[out, in, taps…]`; the bias is contiguous.
pub struct Conv;

/// The arguments of [`Conv`].
pub struct ConvArgs<'a> {
    pub input: &'a Tensor,
    pub weight: &'a Tensor,
    /// `[k]`, when the operation has a bias.
    pub bias: Option<&'a Tensor>,
    pub out: &'a mut Tensor,
    pub transposed: bool,
    /// The step between output positions along each spatial axis; an axis past the rank is 1.
    pub stride: [u32; 3],
    /// The zero padding before (and after) the input along each spatial axis.
    pub padding: [u32; 3],
    /// The spacing between filter taps along each spatial axis; an axis past the rank is 1.
    pub dilation: [u32; 3],
    /// How many channel groups the filter is split into.
    pub groups: u32,
    pub precision: ProductPrecision,
}

impl Op for Conv {
    const NAME: &'static str = "conv";
    type Args<'a> = ConvArgs<'a>;

    /// The base lists the bias as a list of none or one tensor, then each window value.
    fn arguments<'a>(arguments: &'a mut ConvArgs<'_>) -> Vec<Arg<'a>> {
        let mut listed = vec![Arg::Read(arguments.input), Arg::Read(arguments.weight)];
        listed.push(Arg::from(usize::from(arguments.bias.is_some())));
        listed.extend(arguments.bias.map(Arg::Read));
        listed.push(Arg::Write(&mut *arguments.out));
        listed.push(Arg::from(arguments.transposed));
        for window in [arguments.stride, arguments.padding, arguments.dilation] {
            listed.extend(window.map(Arg::from));
        }
        listed.push(Arg::from(arguments.groups));
        listed.push(Arg::from(arguments.precision as u64));
        listed
    }

    fn from_arguments<'a>(arguments: Vec<Arg<'a>>) -> Result<ConvArgs<'a>> {
        let malformed = || {
            Error::new(
                "`conv` takes [input, weight, n, bias…, out, transposed, stride×3, padding×3, \
                 dilation×3, groups, precision]",
            )
        };
        let mut listed = arguments.into_iter();
        let mut next = || listed.next().ok_or_else(malformed);
        let input = next()?.read()?;
        let weight = next()?.read()?;
        let bias = match next()?.integer::<usize>()? {
            0 => None,
            1 => Some(next()?.read()?),
            _ => return Err(malformed()),
        };
        let out = next()?.write()?;
        let transposed = next()?.integer::<u64>()? != 0;
        let mut window = || -> Result<[u32; 3]> {
            Ok([next()?.integer()?, next()?.integer()?, next()?.integer()?])
        };
        let (stride, padding, dilation) = (window()?, window()?, window()?);
        let groups = next()?.integer()?;
        let precision = ProductPrecision::of(next()?.integer()?)?;
        if next().is_ok() {
            return Err(malformed());
        }
        Ok(ConvArgs {
            input,
            weight,
            bias,
            out,
            transposed,
            stride,
            padding,
            dilation,
            groups,
            precision,
        })
    }
}

enumeration! {
    /// How a dense matrix product's weight matrix is stored.
    WeightOrder {
        /// `[k, n]`: the contraction axis first.
        KxN = "kxn",
        /// `[n, k]`: the output axis first, as checkpoints store a projection.
        NxK = "nxk",
    }
}

/// Dense matrix product `out = alpha · (input · weight) (+ bias)`.
///
/// ```text
/// input  [m, k]        row-major, k elements on the last axis
/// weight [k, n]        (WeightOrder::KxN) or [n, k] (WeightOrder::NxK)
/// bias   [n]           optional
/// out    [m, n]        row-major
/// ```
///
/// The call's key is the weight's element type (`gemm/bf16`, `gemm/f16`).
pub struct Gemm;

/// The arguments of [`Gemm`].
pub struct GemmArgs<'a> {
    pub input: &'a Tensor,
    pub weight: &'a Tensor,
    pub bias: Option<&'a Tensor>,
    pub out: &'a mut Tensor,
    pub alpha: f32,
    pub order: WeightOrder,
}

impl<'a> GemmArgs<'a> {
    /// Standard `[n, k]` projection `out = input · weightᵀ` with unit scale and no bias.
    pub fn nxk(input: &'a Tensor, weight: &'a Tensor, out: &'a mut Tensor) -> Self {
        Self {
            input,
            weight,
            bias: None,
            out,
            alpha: 1.0,
            order: WeightOrder::NxK,
        }
    }
}

impl Op for Gemm {
    const NAME: &'static str = "gemm";
    type Args<'a> = GemmArgs<'a>;

    fn key(arguments: &GemmArgs<'_>) -> String {
        arguments.weight.dtype().name().to_owned()
    }

    fn arguments<'a>(arguments: &'a mut GemmArgs<'_>) -> Vec<Arg<'a>> {
        let mut listed = vec![Arg::Read(arguments.input), Arg::Read(arguments.weight)];
        listed.push(Arg::from(usize::from(arguments.bias.is_some())));
        listed.extend(arguments.bias.map(Arg::Read));
        listed.push(Arg::Write(&mut *arguments.out));
        listed.push(Arg::from(f64::from(arguments.alpha)));
        listed.push(Arg::from(arguments.order as u64));
        listed
    }

    fn from_arguments<'a>(arguments: Vec<Arg<'a>>) -> Result<GemmArgs<'a>> {
        let malformed = || Error::new("`gemm` takes [input, weight, n, bias…, out, alpha, order]");
        let mut listed = arguments.into_iter();
        let mut next = || listed.next().ok_or_else(malformed);
        let input = next()?.read()?;
        let weight = next()?.read()?;
        let bias = match next()?.integer::<usize>()? {
            0 => None,
            1 => Some(next()?.read()?),
            _ => return Err(malformed()),
        };
        let out = next()?.write()?;
        let alpha = next()?.float()?;
        let order = WeightOrder::of(next()?.integer()?)?;
        if next().is_ok() {
            return Err(malformed());
        }
        Ok(GemmArgs {
            input,
            weight,
            bias,
            out,
            alpha,
            order,
        })
    }
}

/// The packing of a decoded clip's frames into the 8-bit RGB the base muxes: each element of the
/// normalized raster de-normalized by its channel's mean and deviation, scaled to a byte, clamped
/// and rounded half to even.
///
/// ```text
/// out[f, r, c, ch] = rint(clamp((input[ch, f, r, c] · std[ch] + mean[ch]) · 255, 0, 255))
/// ```
pub struct RgbBytes;

/// The channels of a packed frame, the de-normalization's constants.
pub const RGB_CHANNELS: usize = 3;

/// The arguments of [`RgbBytes`].
pub struct RgbBytesArgs<'a> {
    /// `[channels, frames, rows, columns]` F16, BF16 or F32: the normalized raster, unit-strided
    /// along a row.
    pub input: &'a Tensor,
    /// `[channels]` F32: each channel's mean, the addend.
    pub mean: &'a Tensor,
    /// `[channels]` F32: each channel's deviation, the multiplier.
    pub std: &'a Tensor,
    /// `[frames, rows, columns, channels]` U8, written: the packed bytes.
    pub out: &'a mut Tensor,
}

impl Op for RgbBytes {
    const NAME: &'static str = "rgb_bytes";
    type Args<'a> = RgbBytesArgs<'a>;

    fn arguments<'a>(arguments: &'a mut RgbBytesArgs<'_>) -> Vec<Arg<'a>> {
        vec![
            Arg::Read(arguments.input),
            Arg::Read(arguments.mean),
            Arg::Read(arguments.std),
            Arg::Write(arguments.out),
        ]
    }

    fn from_arguments<'a>(arguments: Vec<Arg<'a>>) -> Result<RgbBytesArgs<'a>> {
        let [input, mean, std, out] = listed(Self::NAME, arguments)?;
        Ok(RgbBytesArgs {
            input: input.read()?,
            mean: mean.read()?,
            std: std.read()?,
            out: out.write()?,
        })
    }
}

/// The quantization of a decoded clip's two F32 channels into the interleaved 16-bit PCM the
/// base muxes: `rint(clamp(x, -1, 1) · 32767)`, each tie rounded to even.
pub struct PcmInterleave;

/// The arguments of [`PcmInterleave`].
pub struct PcmInterleaveArgs<'a> {
    /// `[samples]` F32: the left channel.
    pub left: &'a Tensor,
    /// `[samples]` F32: the right channel.
    pub right: &'a Tensor,
    /// `[samples, 2]` I16, written: the interleaved samples.
    pub out: &'a mut Tensor,
    /// The samples of each channel.
    pub samples: usize,
}

impl Op for PcmInterleave {
    const NAME: &'static str = "pcm_interleave";
    type Args<'a> = PcmInterleaveArgs<'a>;

    fn arguments<'a>(arguments: &'a mut PcmInterleaveArgs<'_>) -> Vec<Arg<'a>> {
        vec![
            Arg::Read(arguments.left),
            Arg::Read(arguments.right),
            Arg::Write(arguments.out),
            Arg::from(arguments.samples),
        ]
    }

    fn from_arguments<'a>(arguments: Vec<Arg<'a>>) -> Result<PcmInterleaveArgs<'a>> {
        let [left, right, out, samples] = listed(Self::NAME, arguments)?;
        Ok(PcmInterleaveArgs {
            left: left.read()?,
            right: right.read()?,
            out: out.write()?,
            samples: samples.integer()?,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::{Binary, Indexing, Reduction, Unary, axes_of, axes_word};

    /// An enumerator's number is its position, and the number reads back as the enumerator.
    #[test]
    fn an_enumerator_crosses_as_its_position() {
        assert_eq!(Unary::of(20).unwrap(), Unary::Affine);
        assert_eq!(Binary::of(6).unwrap().name(), "eq");
        assert_eq!(Reduction::of(5).unwrap(), Reduction::ArgMax);
        assert_eq!(Indexing::of(2).unwrap(), Indexing::ScatterAdd);
        assert!(Unary::of(Unary::ALL.len() as u64).is_err());
    }

    /// A set of axes crosses as a word and reads back ascending.
    #[test]
    fn axes_cross_as_one_word() {
        assert_eq!(axes_of(axes_word(&[2, 0])), vec![0, 2]);
        assert_eq!(axes_of(axes_word(&[])), Vec::<usize>::new());
    }
}
