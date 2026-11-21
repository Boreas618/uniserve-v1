//! Model context views, image processor sizing, and the text/video model enum.

use std::sync::Arc;

use nn::{PatchFormat, PixelNorm, Result, Tensor};
use tensor::DType;

use crate::package::processor::WasmImageProcessor;

/// A loaded model served by execution: a text model package or a video pipeline package.
#[derive(Clone)]
pub struct Model(ModelKind);

#[derive(Clone)]
enum ModelKind {
    /// A causal language model package (`crate::package::PackageModel`).
    Text(Arc<crate::package::PackageModel>),
    /// A video generation pipeline package (`crate::package::video_api::VideoModel`).
    Video(Arc<dyn crate::package::video_api::VideoModel>),
}

impl Model {
    /// Wraps a loaded text model package.
    pub(crate) fn from_text(model: Arc<crate::package::PackageModel>) -> Self {
        Self(ModelKind::Text(model))
    }

    /// Wraps a loaded video generation pipeline package.
    pub(crate) fn from_video(model: Arc<dyn crate::package::video_api::VideoModel>) -> Self {
        Self(ModelKind::Video(model))
    }

    /// The underlying text model package, when this model is a text model.
    pub(crate) fn text(&self) -> Option<&Arc<crate::package::PackageModel>> {
        match &self.0 {
            ModelKind::Text(model) => Some(model),
            ModelKind::Video(_) => None,
        }
    }

    /// The underlying video pipeline model, when this model is a video pipeline.
    #[cfg_attr(
        not(test),
        allow(dead_code, reason = "symmetry accessor for video models")
    )]
    pub(crate) fn video(&self) -> Option<&Arc<dyn crate::package::video_api::VideoModel>> {
        match &self.0 {
            ModelKind::Video(model) => Some(model),
            ModelKind::Text(_) => None,
        }
    }
}

/// What a step lends the `sample` operator's kernel of its rows (`uniserve::sampling::Sampling`,
/// in whose field order the host lends them): every row's sampling parameters and the state of
/// the slot it continues, the draws of a sampled step, the tokens each row counts besides its
/// slot's, and the validity a sampled step writes.
pub struct Sampling {
    /// `[rows, PARAMETER_COLUMNS]` F32.
    pub parameters: Tensor,
    /// `[rows]` U32.
    pub slots: Tensor,
    /// `[slots, vocabulary]` I32 penalty counts.
    pub counts: Tensor,
    /// `[slots, vocabulary]` F32 bias rows.
    pub bias: Tensor,
    /// `[rows, 2]` U32.
    pub adjustments: Tensor,
    /// `[masks, ceil(vocabulary / 32)]` U32 ban masks.
    pub bans: Tensor,
    /// `[rows]` F32, for a step that draws.
    pub draws: Option<Tensor>,
    /// `[rows, extras]` U32, for a step whose rows count tokens besides their slots'.
    pub extras: Option<Tensor>,
    /// `[rows]` I32, written by a step that draws.
    pub valid: Option<Tensor>,
    /// What a step that reports scores has its chosen tokens scored into.
    pub scores: Option<Scores>,
    /// The drafted tokens a verification that reports scores has scored beside its chosen
    /// tokens: `[rows]` U32, and their log-probabilities and ranks, written.
    pub drafts: Option<[Tensor; 3]>,
}

/// The scores of a step's chosen tokens (`uniserve::sampling::Sampling`): `[rows]` F32
/// log-probabilities and `[rows]` I32 ranks, and for a step that reports candidates each row's
/// most likely `[rows, candidates]` F32 log-probabilities and U32 tokens, all written.
pub struct Scores {
    pub logprobs: Tensor,
    pub ranks: Tensor,
    pub candidates: Option<(Tensor, Tensor)>,
}

impl Scores {
    /// The scores in the order a step's outputs state them: the log-probabilities and the ranks,
    /// then the candidates' values and tokens when the step reports any.
    pub fn into_outputs(self) -> Vec<Tensor> {
        let mut outputs = vec![self.logprobs, self.ranks];
        if let Some((values, ids)) = self.candidates {
            outputs.extend([values, ids]);
        }
        outputs
    }
}

/// The fields of a model's overwritten contexts as a step is lent them, one entry per layer of
/// every overwritten context (the first context's first), each the layer's fields as views of
/// the pool, `[frames, frame_elements]`: the state of block `b` starts at element
/// `b · frame_elements` (`crate::memory::pool::KvCacheMemory::state_views`), and the batch's
/// state columns name each row's blocks (`TokenBatch::state_blocks`).
pub type StateViews = Vec<Vec<Tensor>>;

/// The images a model encodes, as execution sizes them, lays their pixels out and places their
/// rows: the checkpoint's image processor ([`WasmImageProcessor`]), how the tower reads an
/// image's pixels, and the rotary axes of a row's coordinates.
pub struct Images {
    processor: WasmImageProcessor,
    /// The rotary axes of a row's coordinates.
    axes: u32,
    /// The processor's patch rows, in the model's activation type.
    format: PatchFormat,
}

impl Images {
    /// The images `processor` sizes, read as patch rows of `dtype`.
    ///
    /// # Errors
    ///
    /// A processor that states no coordinates of its smallest block.
    pub(crate) fn new(processor: WasmImageProcessor, dtype: DType) -> Result<Self> {
        let patches = processor.patches();
        let axes = processor
            .coordinates([1, patches.merge, patches.merge])
            .map_err(nn::Error::Unsupported)?
            .len() as u32;
        let format = PatchFormat {
            side: patches.side,
            temporal: patches.temporal,
            merge: patches.merge,
            channels: patches.channels,
            norm: PixelNorm {
                mean: patches.mean,
                std: patches.std,
            },
            dtype,
        };
        Ok(Self {
            processor,
            axes,
            format,
        })
    }

    /// The patch grid `[time, rows, columns]` an image of `height` x `width` pixels is resized to.
    ///
    /// # Errors
    ///
    /// An image the processor cannot size.
    pub fn image_grid(&self, height: u32, width: u32) -> Result<[u32; 3]> {
        self.processor
            .grid(width, height)
            .map_err(nn::Error::Unsupported)
    }

    /// How the tower reads an image's pixels: one patch row per patch of the grid.
    pub fn patch_format(&self) -> PatchFormat {
        self.format
    }

    /// The rows one image of `grid` encodes to: the tokens of its block in the context.
    ///
    /// # Errors
    ///
    /// A grid of more than one time step, or one the processor states no coordinates of.
    pub fn image_rows(&self, grid: [u32; 3]) -> Result<u32> {
        if grid[0] != 1 {
            return Err(nn::Error::Unsupported(format!(
                "an image is one time step, not the grid {grid:?}"
            )));
        }
        let coordinates = self
            .processor
            .coordinates(grid)
            .map_err(nn::Error::Unsupported)?;

        Ok(coordinates.first().map_or(0, Vec::len) as u32)
    }

    /// The most rows an image the processor sizes encodes to: the block of the largest image.
    pub fn max_image_rows(&self) -> u32 {
        self.processor.max_tokens()
    }

    /// The patch grid execution captures an encode of `rows` rows over: one time step, its sides
    /// the most nearly equal whole merge blocks that make `rows` rows.
    ///
    /// # Errors
    ///
    /// A row count no grid encodes to.
    pub fn bucket_grid(&self, rows: u32) -> Result<[u32; 3]> {
        let merge = self.format.merge;
        let short = (1..=rows.isqrt())
            .rev()
            .find(|side| rows.is_multiple_of(*side));
        match short {
            Some(short) => Ok([1, short * merge, rows / short * merge]),
            None => Err(nn::Error::Unsupported(format!(
                "no image grid encodes to {rows} rows"
            ))),
        }
    }

    /// The rotary axes of `TokenBatch::rope_positions` a batch with image rows states.
    pub fn position_axes(&self) -> u32 {
        self.axes
    }

    /// The rotary coordinates of an image block of `grid` whose first row takes logical position
    /// `start`: an `[axes, rows]` I32 CPU tensor, axis-major.
    ///
    /// # Errors
    ///
    /// As [`Images::image_rows`].
    pub fn image_positions(&self, grid: [u32; 3], start: u32) -> Result<Tensor> {
        let start = i32::try_from(start)
            .map_err(|_| nn::Error::Unsupported(format!("an image block at position {start}")))?;
        let axes = self
            .processor
            .coordinates(grid)
            .map_err(nn::Error::Unsupported)?;
        let rows = axes.first().map_or(0, Vec::len);
        let values: Vec<i32> = axes.iter().flatten().map(|value| value + start).collect();

        Ok(Tensor::from_vec(
            values,
            (axes.len(), rows),
            &tensor::Device::Cpu,
        )?)
    }
}
