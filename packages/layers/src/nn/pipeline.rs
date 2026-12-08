//! Pipeline-parallel stage handoff over a decoder stack.

use std::ops::Range;

use hlse::Result;
use hlse::compute::collective;
use hlse::mesh::{Axis, Split};
use hlse::tensor::Tensor;

use super::linear::Partial;
use super::norm::RmsNorm;

/// Pipeline-parallel stage over a decoder stack.
pub struct Pipeline {
    split: Split,
}

impl Pipeline {
    pub fn new(split: Split) -> Self {
        Self { split }
    }

    pub fn layers(&self, layers: usize, attends: impl Fn(usize) -> bool) -> Result<Range<usize>> {
        let stages = self.split.parts.max(1) as usize;
        let share = layers / stages;
        let attention = |stage: usize| {
            (stage * share..(stage + 1) * share)
                .filter(|layer| attends(*layer))
                .count()
        };
        if !layers.is_multiple_of(stages)
            || share == 0
            || (1..stages).any(|stage| attention(stage) != attention(0))
        {
            return Err(hlse::Error::new(format!(
                "a pipeline of {stages} stages over {layers} decoder layers: every stage holds as \
                 many layers, and as many attention layers, as every other"
            )));
        }
        let first = self.split.index as usize * share;
        Ok(first..first + share)
    }

    pub fn input(&self, hidden: Tensor) -> Result<(Tensor, Option<Tensor>)> {
        let mut input = (hidden, None);
        for root in 0..self.split.index as usize {
            let (output, stream) = Self::handoff(root, (&input.0, &input.0))?;
            input = (output, Some(stream));
        }
        Ok(input)
    }

    /// Finishes the decoder stack on this stage: the last stage adds `hidden`, the last layer's
    /// output sum, into `residual` and normalizes the stream with `norm` (the sum's reduction
    /// inside the norm's kernel), and every stage returns the last stage's normalized rows. An
    /// earlier stage reduces its sum and hands the last layer's output and the stream on.
    pub fn output(&self, hidden: Partial, mut residual: Tensor, norm: &RmsNorm) -> Result<Tensor> {
        let (stage, last) = (
            self.split.index as usize,
            self.split.parts.max(1) as usize - 1,
        );
        if stage < last {
            let hidden = hidden.reduce()?;
            for root in stage..last {
                Self::handoff(root, (&hidden, &residual))?;
            }
            return collective::broadcast(Axis::Pipeline, &hidden, last);
        }

        let normalized = norm.add(hidden, &mut residual)?;
        match last {
            0 => Ok(normalized),
            _ => collective::broadcast(Axis::Pipeline, &normalized, last),
        }
    }

    fn handoff(root: usize, (output, stream): (&Tensor, &Tensor)) -> Result<(Tensor, Tensor)> {
        Ok((
            collective::broadcast(Axis::Pipeline, output, root)?,
            collective::broadcast(Axis::Pipeline, stream, root)?,
        ))
    }
}
