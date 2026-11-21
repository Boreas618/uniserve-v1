//! The Qwen-VL image and video processor rules: how an image or a video is sized to the vision
//! tower's patch grid, how a clip is sampled, and the context block an image takes.
//!
//! - [`ProcessorConfig`] is the checkpoint's image and video processor configuration, with the
//!   `smart_resize` of each ([`ProcessorConfig::image_grid`], [`ProcessorConfig::video_grid`]) and
//!   the tokens one temporal block of a grid presents ([`ProcessorConfig::block_tokens`]);
//! - [`ImageRules`] is the image processor bound to a checkpoint: the configuration and the pixel
//!   normalization its image processor states, as request processing and the worker read them;
//! - [`sample_frames`] samples a clip at the video processor's 2 fps and labels its blocks;
//! - [`position_span`] is how far an image block advances the rotary position of the text after
//!   it, and [`block_coordinates`] the rotary coordinates of the block's own rows.
//!
//! The arithmetic follows transformers' `Qwen2VLImageProcessor` and `Qwen3VLVideoProcessor`
//! operation for operation, in `f64` where they compute in Python floats, so that every rounding
//! lands on the same side. The patch rows are the processor's `pixel_values`: each patch
//! channel-major, the patches of a merge block together ([`ImagePatches`]).

use serde::{Deserialize, Serialize};
use serde_json::Value;
use uniserve::checkpoint::Checkpoint;
use uniserve::tensor::DType;
use uniserve::{Error, Result as SdkResult};

/// The context block an image occupies: merged feature rows and rotary position advance.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct ImageBlock {
    pub tokens: u32,
    pub positions: u32,
}

/// A vision patch grid: `t` temporal patches of `h` by `w` spatial patches.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct VisionGrid {
    /// Temporal patches; 1 for an image.
    pub t: u32,
    /// Patch rows.
    pub h: u32,
    /// Patch columns.
    pub w: u32,
}

impl VisionGrid {
    /// Patches of the grid.
    pub const fn patches(&self) -> u64 {
        self.t as u64 * self.h as u64 * self.w as u64
    }
}

/// The rate the video processor samples a clip at, in frames per second.
pub const SAMPLE_FPS: f64 = 2.0;

/// The widest aspect a processor resizes: 200:1.
const MAX_ASPECT: f64 = 200.0;

/// The token that opens a vision block.
pub const VISION_START: &str = "<|vision_start|>";

/// The token that closes a vision block.
pub const VISION_END: &str = "<|vision_end|>";

/// The token one image block repeats per vision token; Qwen chat templates write one for an
/// image, which request processing replaces by the image's block.
pub const IMAGE_PAD: &str = "<|image_pad|>";

/// The token one video block repeats per vision token.
pub const VIDEO_PAD: &str = "<|video_pad|>";

/// Media the processor cannot size, named in request terms.
#[derive(Debug, Clone, Copy, PartialEq, Eq, thiserror::Error)]
pub enum VisionError {
    /// An image or video frame whose sides differ by more than 200 times.
    #[error("an aspect of {width}x{height} exceeds 200:1")]
    Aspect {
        /// Width in pixels.
        width: u32,
        /// Height in pixels.
        height: u32,
    },
    /// Video frames smaller than one merged vision token.
    #[error("video frames of {width}x{height} are too small")]
    Frames {
        /// Width in pixels.
        width: u32,
        /// Height in pixels.
        height: u32,
    },
    /// A video too short for one temporal patch of samples.
    #[error("a video must sample at least {required} frames at {SAMPLE_FPS} fps, got {sampled}")]
    Sampled {
        /// Samples one temporal patch holds.
        required: usize,
        /// Samples the video yields.
        sampled: usize,
    },
}

/// The patch sizes and pixel budgets a Qwen-VL processor sizes media by: the checkpoint's
/// `preprocessor_config.json` and `video_preprocessor_config.json` ([`ProcessorConfig::FILES`]).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct ProcessorConfig {
    /// Pixels per patch side.
    pub patch_size: u32,
    /// Frames merged into one temporal patch.
    pub temporal_patch_size: u32,
    /// Patches per merged vision token side.
    pub merge_size: u32,
    /// Lower pixel budget of an image.
    pub image_min_pixels: u64,
    /// Upper pixel budget of an image.
    pub image_max_pixels: u64,
    /// Lower budget of a video: frames times pixels.
    pub video_min_pixels: u64,
    /// Upper budget of a video: frames times pixels.
    pub video_max_pixels: u64,
}

impl ProcessorConfig {
    /// The image and video processor files a checkpoint names, relative to the directory that
    /// holds them.
    pub const FILES: [&'static str; 2] =
        ["preprocessor_config.json", "video_preprocessor_config.json"];

    /// Parses the image processor config and the video processor config, given as their texts in
    /// [`Self::FILES`]' order.
    ///
    /// # Errors
    ///
    /// A text that is not a processor config, or two configs that patch differently.
    pub fn parse(image: &str, video: &str) -> Result<Self, String> {
        let parse = |name: &str, text: &str| {
            serde_json::from_str::<Value>(text).map_err(|error| format!("{name}: {error}"))
        };
        Self::from_values(
            &parse(Self::FILES[0], image)?,
            &parse(Self::FILES[1], video)?,
        )
    }

    /// [`Self::parse`] over the two configs already read as JSON values.
    ///
    /// # Errors
    ///
    /// As [`Self::parse`].
    pub fn from_values(image: &Value, video: &Value) -> Result<Self, String> {
        let [image_file, video_file] = Self::FILES;
        let patching = |file: &str, config: &Value| -> Result<(u32, u32, u32), String> {
            Ok((
                count(file, config, "patch_size")?,
                count(file, config, "temporal_patch_size")?,
                count(file, config, "merge_size")?,
            ))
        };
        let (patch_size, temporal_patch_size, merge_size) = patching(image_file, image)?;
        if patching(video_file, video)? != (patch_size, temporal_patch_size, merge_size) {
            return Err("the image and video processors disagree on the patch sizes".to_owned());
        }
        let (image_min_pixels, image_max_pixels) = budget(image_file, image)?;
        let (video_min_pixels, video_max_pixels) = budget(video_file, video)?;
        Ok(Self {
            patch_size,
            temporal_patch_size,
            merge_size,
            image_min_pixels,
            image_max_pixels,
            video_min_pixels,
            video_max_pixels,
        })
    }

    /// What a resized side is a multiple of: one merged token.
    const fn factor(&self) -> u32 {
        self.patch_size * self.merge_size
    }

    /// The patch grid the image processor resizes an image to.
    ///
    /// This is Qwen2-VL's `smart_resize`: each side rounds half to even to the factor, and a size
    /// outside the pixel budget is rescaled with floor (above) or ceil (below) rounding.
    ///
    /// # Errors
    ///
    /// Returns [`VisionError::Aspect`] for an aspect beyond 200:1.
    pub fn image_grid(&self, height: u32, width: u32) -> Result<VisionGrid, VisionError> {
        check_aspect(height, width)?;
        let factor = f64::from(self.factor());
        let (height, width) = (f64::from(height), f64::from(width));
        let mut resized_height = (height / factor).round_ties_even() * factor;
        let mut resized_width = (width / factor).round_ties_even() * factor;
        if resized_height * resized_width > self.image_max_pixels as f64 {
            let beta = (height * width / self.image_max_pixels as f64).sqrt();
            resized_height = factor.max((height / beta / factor).floor() * factor);
            resized_width = factor.max((width / beta / factor).floor() * factor);
        } else if resized_height * resized_width < self.image_min_pixels as f64 {
            let beta = (self.image_min_pixels as f64 / (height * width)).sqrt();
            resized_height = (height * beta / factor).ceil() * factor;
            resized_width = (width * beta / factor).ceil() * factor;
        }
        Ok(self.grid(1, resized_height, resized_width))
    }

    /// The patch grid of `frames` sampled video frames.
    ///
    /// This is Qwen3-VL's video `smart_resize`: the budget covers all frames, which are padded to
    /// a whole temporal patch by repeating the last one.
    ///
    /// # Errors
    ///
    /// Returns [`VisionError::Frames`] for frames smaller than one merged token and
    /// [`VisionError::Aspect`] for an aspect beyond 200:1.
    pub fn video_grid(
        &self,
        frames: u32,
        height: u32,
        width: u32,
    ) -> Result<VisionGrid, VisionError> {
        let factor = self.factor();
        if height < factor || width < factor {
            return Err(VisionError::Frames { width, height });
        }
        check_aspect(height, width)?;
        let temporal = self.temporal_patch_size;
        let padded_frames = frames.div_ceil(temporal) * temporal;
        let factor = f64::from(factor);
        let pixels = f64::from(frames) * f64::from(height) * f64::from(width);
        let (height, width) = (f64::from(height), f64::from(width));
        let mut resized_height = (height / factor).round_ties_even() * factor;
        let mut resized_width = (width / factor).round_ties_even() * factor;
        let budget = f64::from(padded_frames) * resized_height * resized_width;
        if budget > self.video_max_pixels as f64 {
            let beta = (pixels / self.video_max_pixels as f64).sqrt();
            resized_height = factor.max((height / beta / factor).floor() * factor);
            resized_width = factor.max((width / beta / factor).floor() * factor);
        } else if budget < self.video_min_pixels as f64 {
            let beta = (self.video_min_pixels as f64 / pixels).sqrt();
            resized_height = (height * beta / factor).ceil() * factor;
            resized_width = (width * beta / factor).ceil() * factor;
        }
        Ok(self.grid(padded_frames / temporal, resized_height, resized_width))
    }

    /// Vision tokens of one temporal block of `grid`: its patches over one merge block's.
    pub const fn block_tokens(&self, grid: VisionGrid) -> u32 {
        grid.h * grid.w / (self.merge_size * self.merge_size)
    }

    fn grid(&self, t: u32, resized_height: f64, resized_width: f64) -> VisionGrid {
        // Resized sides are positive multiples of the factor below 2^32.
        VisionGrid {
            t,
            h: resized_height as u32 / self.patch_size,
            w: resized_width as u32 / self.patch_size,
        }
    }
}

/// The normalization transformers' `Qwen2VLImageProcessor` applies when its configuration states
/// none: OpenAI CLIP's per-channel means and standard deviations.
const CLIP_MEAN: [f32; 3] = [0.481_454_66, 0.457_827_5, 0.408_210_73];
const CLIP_STD: [f32; 3] = [0.268_629_54, 0.261_302_6, 0.275_777_1];

/// The rotary axes of an image block's coordinates: time, row and column (Qwen3-VL's M-RoPE).
const AXES: usize = 3;

/// The image processor of a Qwen-VL checkpoint: its patch sizes and pixel budgets, and the
/// normalization its image processor states (`image_mean`, `image_std`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ImageRules {
    /// The image and video processors' patch sizes and budgets.
    pub config: ProcessorConfig,
    /// The per-channel means and standard deviations an image's pixels are normalized by.
    pub mean: [f32; 3],
    pub std: [f32; 3],
}

impl ImageRules {
    /// Parses the image processor config and the video processor config, given as their texts in
    /// [`ProcessorConfig::FILES`]' order.
    ///
    /// # Errors
    ///
    /// As [`ProcessorConfig::parse`], and a normalization that is not three numbers a field or
    /// whose deviations are not positive.
    pub fn parse(image: &str, video: &str) -> Result<Self, String> {
        let config = ProcessorConfig::parse(image, video)?;
        let file = ProcessorConfig::FILES[0];
        let image: Value =
            serde_json::from_str(image).map_err(|error| format!("{file}: {error}"))?;

        // A field the configuration does not state is the processor class's default.
        let channels = |key: &str, default: [f32; 3]| -> Result<[f32; 3], String> {
            let Some(values) = image.get(key) else {
                return Ok(default);
            };
            let values: Vec<f32> = values
                .as_array()
                .filter(|values| values.len() == 3)
                .and_then(|values| {
                    values
                        .iter()
                        .map(|value| value.as_f64().map(|value| value as f32))
                        .collect()
                })
                .ok_or_else(|| format!("{file}: `{key}` must be three numbers"))?;
            Ok([values[0], values[1], values[2]])
        };
        let (mean, std) = (
            channels("image_mean", CLIP_MEAN)?,
            channels("image_std", CLIP_STD)?,
        );
        if std.iter().any(|value| *value <= 0.0) {
            return Err(format!("{file}: `image_std` must be positive, got {std:?}"));
        }

        Ok(Self { config, mean, std })
    }
}

impl ImageRules {
    /// Opens Qwen-VL image rules from a checkpoint's preprocessor config files.
    pub fn open(checkpoint: &Checkpoint) -> SdkResult<Self> {
        let image_bytes = checkpoint.file(ProcessorConfig::FILES[0])?;
        let image_text = String::from_utf8(image_bytes)
            .map_err(|err| Error::new(format!("{}: {err}", ProcessorConfig::FILES[0])))?;
        let video_text = match checkpoint.file(ProcessorConfig::FILES[1]) {
            Ok(bytes) => String::from_utf8(bytes)
                .map_err(|err| Error::new(format!("{}: {err}", ProcessorConfig::FILES[1])))?,
            Err(_) => image_text.clone(),
        };
        Self::parse(&image_text, &video_text).map_err(Error::new)
    }

    /// The block an image takes in a context: its merged rows, and the positions the text after
    /// it advances by ([`position_span`]).
    pub fn block(&self, width: u32, height: u32) -> SdkResult<ImageBlock> {
        let grid = self
            .config
            .image_grid(height, width)
            .map_err(|error| Error::new(error.to_string()))?;
        Ok(ImageBlock {
            tokens: grid.t * self.config.block_tokens(grid),
            positions: position_span(grid, self.config.merge_size),
        })
    }

    pub fn grid(&self, width: u32, height: u32) -> SdkResult<[u32; 3]> {
        let grid = self
            .config
            .image_grid(height, width)
            .map_err(|error| Error::new(error.to_string()))?;
        Ok([grid.t, grid.h, grid.w])
    }

    /// A resized image's area is at most the image budget, in whole merged tokens.
    pub fn max_tokens(&self) -> u32 {
        let token = u64::from(self.config.factor()).pow(2).max(1);
        u32::try_from(self.config.image_max_pixels / token).unwrap_or(u32::MAX)
    }

    pub fn coordinates(&self, grid: [u32; 3]) -> SdkResult<Vec<Vec<i32>>> {
        block_coordinates(grid, self.config.merge_size).map_err(Error::new)
    }

    /// Decodes an image container via `uniserve::media`, resamples with antialiased bicubic
    /// filtering, normalizes, and packs a 12-byte `[t, h, w]` LE header + patch rows of `dtype`.
    pub fn encode_input_image(
        &self,
        bytes: &[u8],
        dtype: DType,
    ) -> SdkResult<(ImageBlock, Vec<u8>)> {
        let (width, height, rgb) = uniserve::media::decode_image(bytes)?;
        let grid = self.grid(width, height)?;
        let block = self.block(width, height)?;
        let dst_h = grid[1] * self.config.patch_size;
        let dst_w = grid[2] * self.config.patch_size;

        let area = width as usize * height as usize;
        let mut planes = vec![0_u8; 3 * area];
        for (idx, pixel) in rgb.chunks_exact(3).enumerate() {
            planes[idx] = pixel[0];
            planes[area + idx] = pixel[1];
            planes[2 * area + idx] = pixel[2];
        }
        let planes = if (dst_h, dst_w) == (height, width) {
            planes
        } else {
            uniserve::media::resample_bicubic(&planes, 3, (width, height), (dst_w, dst_h))?
        };
        let payload = self.pack_payload(&planes, grid, dtype)?;
        Ok((block, payload))
    }

    /// Packs planar `[3, h * patch, w * patch]` u8 pixels into `[t, h, w]` header + normalized
    /// merge-ordered patch rows of `dtype`.
    pub fn pack_payload(&self, planes: &[u8], grid: [u32; 3], dtype: DType) -> SdkResult<Vec<u8>> {
        let [time, g_rows, g_cols] = grid;
        let patch = self.config.patch_size as usize;
        let merge = self.config.merge_size as usize;
        let temporal = self.config.temporal_patch_size as usize;
        let channels = 3usize;
        let h = g_rows as usize * patch;
        let w = g_cols as usize * patch;
        let r_area = h * w;
        if planes.len() != channels * r_area {
            return Err(Error::new(format!(
                "expected {} planar bytes for {w}x{h} RGB, got {}",
                channels * r_area,
                planes.len()
            )));
        }
        let element = match dtype {
            DType::F32 => 4usize,
            DType::Bf16 | DType::F16 => 2usize,
            other => {
                return Err(Error::new(format!(
                    "unsupported Qwen-VL patch dtype {other:?}"
                )));
            }
        };
        let mean = self.mean.map(|v| v * 255.0);
        let std = self.std.map(|v| v * 255.0);
        let mut table = Vec::with_capacity(channels * 256 * element);
        for c in 0..channels {
            for b in 0..=u8::MAX {
                let value = (f32::from(b) - mean[c]) / std[c];
                match dtype {
                    DType::F32 => table.extend_from_slice(&value.to_le_bytes()),
                    DType::Bf16 => table.extend_from_slice(&f32_to_bf16_bits(value).to_le_bytes()),
                    DType::F16 => table.extend_from_slice(&f32_to_f16_bits(value).to_le_bytes()),
                    _ => unreachable!(),
                }
            }
        }
        let patches = time as usize * g_rows as usize * g_cols as usize;
        let tubelet = channels * temporal * patch * patch;
        let mut out = Vec::with_capacity(12 + patches * tubelet * element);
        for dim in grid {
            out.extend_from_slice(&dim.to_le_bytes());
        }
        let block_rows = g_rows as usize / merge;
        let block_cols = g_cols as usize / merge;
        for _ in 0..time as usize {
            for block_row in 0..block_rows {
                for block_col in 0..block_cols {
                    for mr in 0..merge {
                        for mc in 0..merge {
                            let top = (block_row * merge + mr) * patch;
                            let left = (block_col * merge + mc) * patch;
                            for c in 0..channels {
                                for _ in 0..temporal {
                                    let plane = c * r_area;
                                    for y in 0..patch {
                                        let line = plane + (top + y) * w + left;
                                        for x in 0..patch {
                                            let entry = (c * 256 + usize::from(planes[line + x]))
                                                * element;
                                            out.extend_from_slice(&table[entry..entry + element]);
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
        Ok(out)
    }
}

/// IEEE-754 round-to-nearest-even conversion from `f32` to `bf16` bits.
fn f32_to_bf16_bits(value: f32) -> u16 {
    let bits = value.to_bits();
    if bits & 0x7fff_ffff > 0x7f80_0000 {
        return ((bits >> 16) | 0x0040) as u16;
    }
    let lsb = (bits >> 16) & 1;
    (bits.wrapping_add(0x7fff + lsb) >> 16) as u16
}

/// IEEE-754 round-to-nearest-even conversion from `f32` to `f16` bits.
fn f32_to_f16_bits(value: f32) -> u16 {
    let bits = value.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exp = ((bits >> 23) & 0xff) as i32;
    let mant = bits & 0x007f_ffff;
    if exp == 0xff {
        return sign
            | 0x7c00
            | if mant != 0 {
                0x0200 | ((mant >> 13) as u16)
            } else {
                0
            };
    }
    let new_exp = exp - 127 + 15;
    if new_exp >= 31 {
        return sign | 0x7c00;
    }
    if new_exp <= 0 {
        if new_exp < -10 {
            return sign;
        }
        let shifted = (mant | 0x0080_0000) >> (1 - new_exp);
        let round = (shifted >> 12) & 1;
        let sticky = (shifted & 0x0fff) != 0;
        let lsb = (shifted >> 13) & 1;
        let out = (shifted >> 13) + u32::from(round != 0 && (sticky || lsb != 0));
        return sign | (out as u16);
    }
    let round = (mant >> 12) & 1;
    let sticky = (mant & 0x0fff) != 0;
    let lsb = (mant >> 13) & 1;
    let out =
        ((new_exp as u32) << 10) + (mant >> 13) + u32::from(round != 0 && (sticky || lsb != 0));
    sign | (out as u16)
}

/// The rotary coordinates of the merged rows of a vision block of `grid` (patches, `[time,
/// height, width]`) starting at position 0: `[time, row, column]` axis-major, the rows in raster
/// order, time slowest. The merged row at `(i, j, k)` takes `(i, j, k)`, as Qwen3-VL's
/// `get_vision_position_ids` places it (`modeling_qwen3_vl.py:918-924`).
///
/// # Errors
///
/// A grid that is not whole `merge × merge` blocks of at least one time step.
pub fn block_coordinates(grid: [u32; 3], merge: u32) -> Result<Vec<Vec<i32>>, String> {
    let [time, height, width] = grid;
    if merge == 0
        || time == 0
        || height == 0
        || width == 0
        || !height.is_multiple_of(merge)
        || !width.is_multiple_of(merge)
    {
        return Err(format!(
            "the vision grid {grid:?} is not whole {merge}x{merge} merge blocks"
        ));
    }
    let (rows, columns) = (height / merge, width / merge);
    if i32::try_from(time.max(rows).max(columns)).is_err() {
        return Err(format!(
            "the vision grid {grid:?} spans more positions than an i32"
        ));
    }

    let mut axes = vec![Vec::new(); AXES];
    for t in 0..time as i32 {
        for row in 0..rows as i32 {
            for column in 0..columns as i32 {
                axes[0].push(t);
                axes[1].push(row);
                axes[2].push(column);
            }
        }
    }
    Ok(axes)
}

/// The positions one vision block of `grid` (patches, whole `merge` blocks) advances the text
/// after it by: the larger of its merged spatial sides, as Qwen3-VL's `get_rope_index` advances
/// its origin past a vision block.
pub const fn position_span(grid: VisionGrid, merge: u32) -> u32 {
    let side = if grid.h > grid.w { grid.h } else { grid.w };
    side / merge
}

/// Samples a clip of `frames` frames at `frame_rate` frames per second at [`SAMPLE_FPS`], and labels
/// its temporal blocks.
///
/// Every `frame_rate / 2`-th frame is sampled (every twelfth at 24 fps), the index rounded half to
/// even as Python's `round` does. The tower merges the samples in groups of `temporal_patch`,
/// repeating the last one to fill a group, and a group is labelled with the mean of its first and
/// last timestamps. Returns the sampled frame indices and the block timestamps in seconds.
///
/// # Errors
///
/// Returns [`VisionError::Sampled`] when fewer frames are sampled than one group holds.
pub fn sample_frames(
    frames: u32,
    temporal_patch: u32,
    frame_rate: u32,
) -> Result<(Vec<u32>, Vec<f64>), VisionError> {
    let stride = f64::from(frame_rate) / SAMPLE_FPS;
    let mut indices: Vec<u32> = Vec::new();
    let mut cursor = 0.0_f64;
    loop {
        let index = cursor.round_ties_even();
        if index >= f64::from(frames) {
            break;
        }
        let index = index as u32;
        if indices.last().is_none_or(|&last| index > last) {
            indices.push(index);
        }
        cursor += stride;
    }

    let temporal_patch = temporal_patch as usize;
    if indices.len() < temporal_patch {
        return Err(VisionError::Sampled {
            required: temporal_patch,
            sampled: indices.len(),
        });
    }

    // Pad the timestamps to whole groups with the last one, as the tower pads the samples.
    let mut timestamps: Vec<f64> = (0..indices.len())
        .map(|index| index as f64 / SAMPLE_FPS)
        .collect();
    let last = timestamps[timestamps.len() - 1];
    timestamps.resize(
        indices.len().div_ceil(temporal_patch) * temporal_patch,
        last,
    );
    let blocks = timestamps
        .chunks(temporal_patch)
        .map(|group| (group[0] + group[temporal_patch - 1]) / 2.0)
        .collect();
    Ok((indices, blocks))
}

/// Refuse an image or frame whose sides differ by more than 200 times.
fn check_aspect(height: u32, width: u32) -> Result<(), VisionError> {
    let (long, short) = (height.max(width), height.min(width));
    if f64::from(long) / f64::from(short) > MAX_ASPECT {
        return Err(VisionError::Aspect { width, height });
    }
    Ok(())
}

/// The positive integer `key` of the processor config `file`.
fn count(file: &str, config: &Value, key: &str) -> Result<u32, String> {
    config
        .get(key)
        .and_then(Value::as_u64)
        .and_then(|value| u32::try_from(value).ok())
        .filter(|value| *value > 0)
        .ok_or_else(|| format!("{file}: `{key}` must be a positive integer"))
}

/// The `(shortest_edge, longest_edge)` pixel budget of the processor config `file`'s `size`.
fn budget(file: &str, config: &Value) -> Result<(u64, u64), String> {
    let edge = |key: &str| {
        config
            .get("size")
            .and_then(|size| size.get(key))
            .and_then(Value::as_f64)
            .filter(|value| value.is_finite() && *value >= 0.0)
            // Pixel budgets are whole numbers; a JSON float states one exactly below 2^53.
            .map(|value| value as u64)
            .ok_or_else(|| format!("{file}: `size.{key}` must be a non-negative number"))
    };
    Ok((edge("shortest_edge")?, edge("longest_edge")?))
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The released processor: 16-pixel patches merged 2x2, an image budget of 64Ki to 16Mi
    /// pixels.
    fn processor() -> ProcessorConfig {
        ProcessorConfig::parse(
            r#"{"patch_size": 16, "temporal_patch_size": 2, "merge_size": 2,
                "size": {"shortest_edge": 65536, "longest_edge": 16777216}}"#,
            r#"{"patch_size": 16, "temporal_patch_size": 2, "merge_size": 2,
                "size": {"shortest_edge": 4096, "longest_edge": 25165824}}"#,
        )
        .expect("the released processor")
    }

    #[test]
    fn processors_that_patch_differently_are_refused() {
        let error = ProcessorConfig::parse(
            r#"{"patch_size": 16, "temporal_patch_size": 2, "merge_size": 2,
                "size": {"shortest_edge": 1, "longest_edge": 2}}"#,
            r#"{"patch_size": 14, "temporal_patch_size": 2, "merge_size": 2,
                "size": {"shortest_edge": 1, "longest_edge": 2}}"#,
        )
        .expect_err("two patch sizes");
        assert!(error.contains("patch sizes"), "{error}");

        let missing = ProcessorConfig::parse(r#"{"patch_size": 16}"#, "{}").unwrap_err();
        assert!(missing.contains("temporal_patch_size"), "{missing}");
    }

    #[test]
    fn an_image_resizes_to_whole_merged_tokens_within_its_budget() {
        let processor = processor();
        // 768 x 1344 is 24 x 42 merged tokens of 32 pixels already: 48 x 84 patches.
        let grid = processor.image_grid(768, 1344).expect("a keyframe");
        assert_eq!((grid.t, grid.h, grid.w), (1, 48, 84));
        assert_eq!(processor.block_tokens(grid), 24 * 42);
        // Each side rounds half to even to 32 pixels: 784 / 32 = 24.5 rounds to 24.
        let grid = processor.image_grid(784, 1344).expect("an image");
        assert_eq!(grid.h, 48);
        // An image under the lower budget grows: 100 x 200 rounds to 96 x 192, below 65536
        // pixels, so each side scales by `sqrt(65536 / 20000)` and rounds up to whole tokens: 6
        // and 12 merged tokens.
        let grid = processor.image_grid(100, 200).expect("a small image");
        assert_eq!((grid.h, grid.w), (12, 24));
        assert!(matches!(
            processor.image_grid(1, 201),
            Err(VisionError::Aspect {
                width: 201,
                height: 1
            })
        ));
    }

    /// The released processor bound with the normalization the release states.
    fn rules() -> ImageRules {
        ImageRules::parse(
            r#"{"patch_size": 16, "temporal_patch_size": 2, "merge_size": 2,
                "image_mean": [0.5, 0.5, 0.5], "image_std": [0.5, 0.5, 0.5],
                "size": {"shortest_edge": 65536, "longest_edge": 16777216}}"#,
            r#"{"patch_size": 16, "temporal_patch_size": 2, "merge_size": 2,
                "size": {"shortest_edge": 4096, "longest_edge": 25165824}}"#,
        )
        .expect("the released processor")
    }

    #[test]
    fn an_image_block_takes_its_merged_rows_and_spans_its_longer_side() {
        let block = rules().block(1344, 768).expect("a keyframe");
        assert_eq!(block.tokens, 24 * 42);
        assert_eq!(block.positions, 42);
        assert!(rules().block(201, 1).is_err());
    }

    /// The worker sizes an image to the grid of its block, lays it out by the stated
    /// normalization, and places the block's merged rows in raster order from position 0, each
    /// axis its own index; the largest block fills the image budget.
    #[test]
    fn an_image_block_is_encoded_from_its_grid_at_raster_coordinates() {
        let rules = rules();
        assert_eq!(rules.grid(672, 448).unwrap(), [1, 28, 42]);
        assert_eq!(rules.max_tokens(), 16_777_216 / (32 * 32));

        let axes = rules.coordinates([1, 4, 6]).expect("whole merge blocks");
        assert_eq!(axes[0], vec![0; 6]);
        assert_eq!(axes[1], vec![0, 0, 0, 1, 1, 1]);
        assert_eq!(axes[2], vec![0, 1, 2, 0, 1, 2]);
        assert!(rules.coordinates([1, 3, 6]).is_err());
    }

    /// A configuration that states no normalization is normalized as transformers' processor
    /// class normalizes it, and one whose deviation is not positive is refused.
    #[test]
    fn an_unstated_normalization_is_the_processor_class_default() {
        let video = r#"{"patch_size": 16, "temporal_patch_size": 2, "merge_size": 2,
            "size": {"shortest_edge": 1, "longest_edge": 2}}"#;
        let rules = ImageRules::parse(video, video).expect("a processor");
        assert_eq!((rules.mean, rules.std), (CLIP_MEAN, CLIP_STD));

        let refused = r#"{"patch_size": 16, "temporal_patch_size": 2, "merge_size": 2,
            "image_std": [0.5, 0.0, 0.5], "size": {"shortest_edge": 1, "longest_edge": 2}}"#;
        assert!(ImageRules::parse(refused, video).is_err());
    }

    #[test]
    fn a_video_pads_its_frames_to_whole_temporal_patches() {
        let processor = processor();
        let grid = processor.video_grid(5, 256, 256).expect("five frames");
        assert_eq!((grid.t, grid.h, grid.w), (3, 16, 16));
        assert!(matches!(
            processor.video_grid(4, 16, 256),
            Err(VisionError::Frames { .. })
        ));
    }

    #[test]
    fn a_clip_is_sampled_at_two_frames_a_second_and_labelled_per_block() {
        // 48 frames at 24 fps: every twelfth frame, four samples in two blocks of two.
        let (indices, blocks) = sample_frames(48, 2, 24).expect("two seconds");
        assert_eq!(indices, vec![0, 12, 24, 36]);
        assert_eq!(blocks, vec![0.25, 1.25]);
        // Three samples fill a second block by repeating the last timestamp.
        let (indices, blocks) = sample_frames(25, 2, 24).expect("three samples");
        assert_eq!(indices, vec![0, 12, 24]);
        assert_eq!(blocks, vec![0.25, 1.0]);
        assert_eq!(
            sample_frames(12, 2, 24),
            Err(VisionError::Sampled {
                required: 2,
                sampled: 1
            })
        );
    }
}
