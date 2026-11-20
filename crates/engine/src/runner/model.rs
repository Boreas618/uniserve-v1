//! Model context views and image processor sizing for `PackageModel` (`specs/core.md` C4).
//!
//! All 7 legacy capability traits (`CausalLm`, `Drafter`, `TextModel`, `VideoFamily`,
//! `VideoCheckpoint`, `VideoModel`, and modality `Model` enums) are deleted; every model
//! architecture is served uniformly through [`crate::package::PackageModel`].

use std::sync::Arc;

use nn::{PatchFormat, PixelNorm, Result, Tensor};
use processing::ImageProcessor;
use tensor::DType;

/// The single loaded model type served by execution (`crate::package::PackageModel`).
pub type Model = Arc<crate::package::PackageModel>;

/// The fields of a model's overwritten contexts as a step is lent them, one entry per layer of
/// every overwritten context (the first context's first), each the layer's fields as views of
/// the pool, `[frames, frame_elements]`: the state of block `b` starts at element
/// `b · frame_elements` (`crate::memory::pool::KvCacheMemory::state_views`), and the batch's
/// state columns name each row's blocks (`TokenBatch::state_blocks`).
pub type StateViews = Vec<Vec<Tensor>>;

/// The images a model encodes, as execution sizes them, lays their pixels out and places their
/// rows: the checkpoint's image processor (`processing::ImageProcessor`), how the tower reads an
/// image's pixels, and the rotary axes of a row's coordinates.
pub struct Images {
    processor: Box<dyn ImageProcessor>,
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
    pub fn new(processor: Box<dyn ImageProcessor>, dtype: DType) -> Result<Self> {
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
