//! `Snake`: a periodic activation with one linear parameter per channel, elementwise over
//! `[rows, channels, width]`.
//!
//! ```text
//! out = x + sin²(α · x) / (α + 1e-9)
//! ```
//!
//! `α` is `[channels]`, stored as it is used (not in log space), one frequency and reciprocal gain per
//! channel: the reference activation holds a single
//! `nn.Parameter(torch.ones(1, channels, 1))` and evaluates exactly the formula above. The
//! epsilon keeps the reciprocal finite for a zero frequency; it is part of the formula and not a
//! guard a kernel may drop.
//!
//! This activation is **not** SnakeBeta: BigVGAN-style blocks store a
//! frequency and a gain separately, in log space (`x + sin²(exp(α)·x)/(exp(β) + 1e-9)`, which
//! `activation1d` applies inside its resample),
//! while this one stores one linear parameter that serves as both. The two have different
//! parameters, so folding them behind a flag would make one operator read a weight the other's
//! checkpoint does not have.
//!
//! `x` and `out` are row-major, which is what the convolution that feeds the activation
//! produces.

use crate::Operator;
use crate::operand::Operand;

/// The arguments of one `snake`.
#[derive(Clone, crate::Args)]
pub struct Args {
    /// `[rows, channels, width]`, row-major, the signal to activate.
    pub x: Operand,
    /// `[channels]` frequency `α`, as the checkpoint stores it.
    pub alpha: Operand,
    /// `[rows, channels, width]`, row-major, the activated signal.
    #[written]
    pub out: Operand,
}

/// The periodic activation `x + sin²(α·x)/(α + 1e-9)`, one linear `α` per channel.
pub struct Snake;

impl Operator for Snake {
    const NAME: &'static str = proto::module::operator::SNAKE;

    type Args<'a> = Args;
}
