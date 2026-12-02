//! The Qwen-VL image and video processor rules: how an image or a video is sized to the vision
//! tower's patch grid, how a clip is sampled, and the context block an image takes.
//!
//! - [`ProcessorConfig`] is the checkpoint's image and video processor configuration, with the
//!   `smart_resize` of each ([`ProcessorConfig::image_grid`], [`ProcessorConfig::video_grid`]) and
//!   the tokens one temporal block of a grid presents ([`ProcessorConfig::block_tokens`]);
//! - [`ImageRules`] is the image processor bound to a checkpoint: the configuration and the pixel
//!   normalization its image processor states. Request processing sizes each image's block from
//!   its probed dimensions ([`ImageRules::size`]); the model's `encode` resizes, normalizes and
//!   patches the decoded frame on the device by the same rules ([`crate::VisionTower::encode`]);
//! - [`sample_frames`] samples a clip at the video processor's 2 fps and labels its blocks;
//! - [`position_span`] is how far an image block advances the rotary position of the text after
//!   it, and [`block_coordinates`] the rotary coordinates of the block's own rows.
//!
//! The arithmetic follows transformers' `Qwen2VLImageProcessor` and `Qwen3VLVideoProcessor`
//! operation for operation, in `f64` where they compute in Python floats, so that every rounding
//! lands on the same side.

use serde::{Deserialize, Serialize};
use serde_json::Value;
use evoserve::checkpoint::Checkpoint;
use evoserve::processor::{Input, Refusal};
use evoserve::{Error, Result as SdkResult};

/// The context block an image occupies: its merged rows, one context position each, and the
/// rotary positions the text after it skips past its start ([`position_span`]).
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

/// The rescale factor of an 8-bit pixel transformers' image processors apply when the
/// configuration states none: `1 / 255`.
const RESCALE: f64 = 1.0 / 255.0;

/// The rotary axes of an image block's coordinates: time, row and column (Qwen3-VL's M-RoPE).
const AXES: usize = 3;

/// The image processor of a Qwen-VL checkpoint: its patch sizes and pixel budgets, and the
/// normalization its image processor states (`image_mean`, `image_std`, `rescale_factor`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ImageRules {
    /// The image and video processors' patch sizes and budgets.
    pub config: ProcessorConfig,
    /// The per-channel means and standard deviations an image's rescaled pixels are normalized
    /// by, as the configuration states them (on the 0..=1 scale of the rescaled pixels).
    pub mean: [f32; 3],
    pub std: [f32; 3],
    /// The factor that rescales an 8-bit pixel to the scale of [`Self::mean`] (`1 / 255`).
    pub rescale: f64,
}

impl ImageRules {
    /// Parses the image processor config and the video processor config, given as their texts in
    /// [`ProcessorConfig::FILES`]' order.
    ///
    /// # Errors
    ///
    /// As [`ProcessorConfig::parse`], a normalization that is not three numbers a field or whose
    /// deviations are not positive, and a rescale factor that is not a positive number.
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
        let rescale = match image.get("rescale_factor") {
            None => RESCALE,
            Some(value) => value
                .as_f64()
                .filter(|factor| factor.is_finite() && *factor > 0.0)
                .ok_or_else(|| format!("{file}: `rescale_factor` must be a positive number"))?,
        };

        Ok(Self {
            config,
            mean,
            std,
            rescale,
        })
    }

    /// Opens the image rules a checkpoint's preprocessor config files state: `None` when the
    /// checkpoint holds no image processor config ([`ProcessorConfig::FILES`]' first, a file the
    /// base cannot read taken as absent), whose model then encodes no image. A checkpoint
    /// without a video processor config sizes videos by its image processor's.
    ///
    /// # Errors
    ///
    /// A processor config that is not UTF-8, or one [`Self::parse`] refuses: a malformed vision
    /// configuration is reported, never taken for an absent one.
    pub fn open(checkpoint: &Checkpoint) -> SdkResult<Option<Self>> {
        let text = |name: &str, bytes: Vec<u8>| {
            String::from_utf8(bytes).map_err(|err| Error::new(format!("{name}: {err}")))
        };

        let [image_file, video_file] = ProcessorConfig::FILES;
        let Ok(image_bytes) = checkpoint.file(image_file) else {
            return Ok(None);
        };
        let image_text = text(image_file, image_bytes)?;
        let video_text = match checkpoint.file(video_file) {
            Ok(bytes) => text(video_file, bytes)?,
            Err(_) => image_text.clone(),
        };

        Self::parse(&image_text, &video_text)
            .map(Some)
            .map_err(Error::new)
    }

    /// The block an image of `width` by `height` pixels takes in a context: its merged rows,
    /// and the positions the text after it advances by ([`position_span`]).
    ///
    /// # Errors
    ///
    /// An aspect beyond 200:1.
    pub fn block(&self, width: u32, height: u32) -> SdkResult<ImageBlock> {
        let grid = self.grid(width, height)?;
        Ok(ImageBlock {
            tokens: grid.t * self.config.block_tokens(grid),
            positions: position_span(grid, self.config.merge_size),
        })
    }

    /// The patch grid an image of `width` by `height` pixels resizes to.
    ///
    /// # Errors
    ///
    /// An aspect beyond 200:1.
    pub fn grid(&self, width: u32, height: u32) -> SdkResult<VisionGrid> {
        self.config
            .image_grid(height, width)
            .map_err(|error| Error::new(error.to_string()))
    }

    /// Sizes each image input by its displayed dimensions, which the base's media backend
    /// probes from the client's bytes (`evoserve::media::probe`): the rows its block takes
    /// ([`Input::tokens`]) and the positions the text after it skips ([`Input::positions`]).
    /// The bytes stay the client's; the model's `encode` resizes and patches the frame the base
    /// decodes from them.
    ///
    /// # Errors
    ///
    /// An image the base cannot probe, or one of an aspect beyond 200:1, refused as the
    /// request's `messages`.
    pub fn size(&self, inputs: &mut [Input]) -> Result<(), Refusal> {
        for input in inputs {
            let refused = |message: String| Refusal::of("messages", message);
            let probed = evoserve::media::probe("image", &input.bytes)
                .map_err(|error| refused(format!("an image cannot be read: {error}")))?;
            let (width, height) = probed_size(&probed).map_err(refused)?;
            let block = self
                .block(width, height)
                .map_err(|error| refused(error.to_string()))?;
            input.tokens = block.tokens;
            input.positions = block.positions;
        }
        Ok(())
    }

    /// The per-channel mean and standard deviation on the 0..=255 scale of an 8-bit pixel, in
    /// FP32, as transformers' torchvision image processors fuse the rescale into the
    /// normalization (`_fuse_mean_std_and_rescale_factor`): each FP32 constant times the FP32
    /// rounding of `1 / rescale`.
    pub fn pixel_normalization(&self) -> ([f32; 3], [f32; 3]) {
        let scale = (1.0 / self.rescale) as f32;
        (
            self.mean.map(|mean| mean * scale),
            self.std.map(|std| std * scale),
        )
    }
}

/// The `(width, height)` an image probe states (`{"kind": "image", "width", "height"}`).
fn probed_size(probed: &[u8]) -> Result<(u32, u32), String> {
    let facts: Value = serde_json::from_slice(probed)
        .map_err(|error| format!("the image probe is not JSON: {error}"))?;
    let side = |key: &str| {
        facts
            .get(key)
            .and_then(Value::as_u64)
            .and_then(|side| u32::try_from(side).ok())
            .filter(|side| *side > 0)
            .ok_or_else(|| format!("the image probe states no positive `{key}`"))
    };
    Ok((side("width")?, side("height")?))
}

/// Renders a conversation as a Qwen-VL model's processor does: the chat template's text, with
/// one [`IMAGE_PAD`] where each image stands, and each image an input of the model's `encode`
/// holding the client's bytes, sized from its probed dimensions ([`ImageRules::size`]). Without
/// image rules (`images` `None`: a model that encodes no image, or a checkpoint that states no
/// image processor) a conversation with an image is refused.
///
/// # Errors
///
/// A conversation `chat` refuses, and an image the rules refuse.
pub fn render(
    chat: &chat::Chat,
    images: Option<&ImageRules>,
    messages: &evoserve::processor::Messages,
) -> Result<evoserve::processor::Prompt, Refusal> {
    let mut prompt = chat.render(messages)?;
    if !prompt.inputs.is_empty() {
        let images = images
            .ok_or_else(|| Refusal::of("messages", "unsupported multimodal content: image_url"))?;
        images.size(&mut prompt.inputs)?;
    }
    Ok(prompt)
}

// NAME-PENDING: `Modalities`, `Modalities::IMAGES`.
/// The inputs besides text a Qwen chat model's numerical implementation computes, which its
/// request processing accepts ([`QwenProcessor`]). A model states what it implements: it
/// accepts images only when it has an image context its `encode` ([`crate::ENCODE`]) writes and
/// its forward places ([`crate::place`]).
pub trait Modalities {
    /// Whether the model encodes images.
    const IMAGES: bool;
}

// NAME-PENDING: `QwenProcessor`.
/// The request processing of a Qwen chat model `M`: a conversation rendered through the
/// checkpoint's chat template, `<think>` reasoning, tool calls written as function and parameter
/// tags, and, when `M` encodes images ([`Modalities::IMAGES`]), each image standing at its
/// [`IMAGE_PAD`], sized by the checkpoint's Qwen-VL image processor. A model that encodes no
/// image refuses a conversation with one, whatever image processor files its checkpoint holds.
pub struct QwenProcessor<M> {
    chat: chat::Chat,
    /// The checkpoint's image rules: `None` for a model that encodes no image or a checkpoint
    /// that states no image processor.
    images: Option<ImageRules>,
    model: std::marker::PhantomData<fn() -> M>,
}

impl<M: Modalities + 'static> evoserve::processor::Processor for QwenProcessor<M> {
    /// # Errors
    ///
    /// A chat template the chat renderer refuses, and for a model that encodes images, a
    /// malformed image processor config ([`ImageRules::open`]).
    fn open(checkpoint: &Checkpoint) -> SdkResult<Self> {
        let images = M::IMAGES.then_some(chat::ImageMarkup {
            placeholder: IMAGE_PAD,
            markup: crate::IMAGE_MARKUP,
            function: crate::ENCODE,
        });
        let formats = chat::Formats {
            reasoning: Some(chat::output::THINK),
            tool_calls: Some(chat::ToolCallFormat::Xml),
            images,
        };

        let chat = chat::Chat::open(checkpoint, formats)?;
        let images = if M::IMAGES {
            ImageRules::open(checkpoint)?
        } else {
            None
        };

        Ok(Self {
            chat,
            images,
            model: std::marker::PhantomData,
        })
    }

    fn render(
        &self,
        messages: &evoserve::processor::Messages,
    ) -> Result<evoserve::processor::Prompt, Refusal> {
        render(&self.chat, self.images.as_ref(), messages)
    }

    fn parse(&self, completion: &evoserve::processor::Completion) -> SdkResult<Vec<u8>> {
        self.chat.parse(completion)
    }

    fn delimiters(&self) -> Vec<String> {
        self.chat.delimiters()
    }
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

    /// An image resizes to the grid of its block, whose merged rows take raster coordinates
    /// from position 0, each axis its own index.
    #[test]
    fn an_image_block_is_encoded_from_its_grid_at_raster_coordinates() {
        let grid = rules().grid(672, 448).unwrap();
        assert_eq!((grid.t, grid.h, grid.w), (1, 28, 42));

        let axes = block_coordinates([1, 4, 6], 2).expect("whole merge blocks");
        assert_eq!(axes[0], vec![0; 6]);
        assert_eq!(axes[1], vec![0, 0, 0, 1, 1, 1]);
        assert_eq!(axes[2], vec![0, 1, 2, 0, 1, 2]);
        assert!(block_coordinates([1, 3, 6], 2).is_err());
    }

    /// What transformers' Qwen2-VL image processor computed of each image of the encode's
    /// fixtures (`tests/fixtures/pixels/generate.py`): its grid, and the FP32 constants it
    /// normalizes an 8-bit pixel by.
    const PROCESSED: &str = include_str!("../tests/fixtures/pixels/cases.txt");

    /// Each fixture image resizes to the grid the reference processor resized it to, and its
    /// pixels are normalized by the reference's FP32 constants to the bit, from the patching,
    /// budget and normalization a configuration states.
    #[test]
    fn an_image_is_sized_and_normalized_as_the_reference_processor_does() {
        let hex = |text: &str| -> Vec<u32> {
            text.split(',')
                .map(|word| u32::from_str_radix(word, 16).unwrap())
                .collect()
        };
        for line in PROCESSED.lines() {
            let fields: Vec<&str> = line.split_whitespace().collect();
            let [
                name,
                width,
                height,
                low,
                high,
                t,
                h,
                w,
                mean,
                std,
                pixel_mean,
                pixel_std,
            ] = fields[..]
            else {
                panic!("a case of twelve fields: {line}");
            };
            let config = format!(
                r#"{{"patch_size": 16, "temporal_patch_size": 2, "merge_size": 2,
                    "image_mean": [{mean}], "image_std": [{std}],
                    "size": {{"shortest_edge": {low}, "longest_edge": {high}}}}}"#
            );
            let rules = ImageRules::parse(&config, &config).expect("a processor");

            let grid = rules
                .grid(width.parse().unwrap(), height.parse().unwrap())
                .unwrap();
            let expected: [u32; 3] = [t, h, w].map(|extent| extent.parse().unwrap());
            assert_eq!([grid.t, grid.h, grid.w], expected, "{name}");

            let (mean, std) = rules.pixel_normalization();
            assert_eq!(mean.map(f32::to_bits).to_vec(), hex(pixel_mean), "{name}");
            assert_eq!(std.map(f32::to_bits).to_vec(), hex(pixel_std), "{name}");
        }
    }

    /// The base's media backend, standing in for the engine's, which probes a client's image:
    /// it states the size of the image whose bytes are `width:height`, and refuses any other.
    struct Probe;

    impl evoserve::objects::MediaObject for Probe {
        fn decode_image(&self, _bytes: &[u8]) -> SdkResult<(u32, u32, Vec<u8>)> {
            Err(Error::new("a processor probes images, it decodes none"))
        }

        fn probe(&self, kind: &str, bytes: &[u8]) -> SdkResult<Vec<u8>> {
            let text = std::str::from_utf8(bytes).map_err(|error| Error::new(error.to_string()))?;
            let (width, height) = text
                .split_once(':')
                .ok_or_else(|| Error::new("an unknown image format"))?;
            let side = |side: &str| {
                side.parse::<u32>()
                    .map_err(|error| Error::new(error.to_string()))
            };
            assert_eq!(kind, "image");
            Ok(serde_json::to_vec(&serde_json::json!({
                "kind": "image", "width": side(width)?, "height": side(height)?,
            }))?)
        }

        fn resize_image(
            &self,
            _rgb: &[u8],
            _src: (u32, u32),
            _resized: (u32, u32),
            _crop: (u32, u32, u32, u32),
        ) -> SdkResult<Vec<u8>> {
            Err(Error::new("a processor resizes no image"))
        }

        fn decode_video(
            &self,
            _bytes: &[u8],
            _fps: u32,
            _width: u32,
            _height: u32,
            _start_frame: u32,
            _frames: u32,
        ) -> SdkResult<Vec<u8>> {
            Err(Error::new("a processor decodes no video"))
        }

        fn decode_audio(
            &self,
            _bytes: &[u8],
            _native_rate: u32,
            _target_rate: u32,
            _start_sample: u64,
            _source_samples: u64,
            _samples: u64,
        ) -> SdkResult<Vec<u8>> {
            Err(Error::new("a processor decodes no audio"))
        }

        fn encode_video(
            &self,
            _rgb: &[u8],
            _width: u32,
            _height: u32,
            _frames: u32,
            _fps: u32,
        ) -> SdkResult<Vec<u8>> {
            Err(Error::new("a processor encodes no video"))
        }

        fn encode_audio(&self, _pcm: &[u8], _sample_rate: u32) -> SdkResult<Vec<u8>> {
            Err(Error::new("a processor encodes no audio"))
        }

        fn mux_mp4(
            &self,
            _units: &[Vec<u8>],
            _audio: &[u8],
            _frame_rate: u32,
            _audio_rate: u32,
        ) -> SdkResult<Vec<u8>> {
            Err(Error::new("a processor muxes nothing"))
        }
    }

    /// Serves the base's `Media` object to a package's call on the test thread.
    struct Media;

    impl evoserve::base::test_objects::Dispatcher for Media {
        fn call(
            &mut self,
            _handle: u32,
            interface: &str,
            method: u32,
            input: &[u8],
        ) -> SdkResult<Vec<u8>> {
            use evoserve::interface::Interface;
            assert_eq!(interface, "Media");
            let mut probe: Box<dyn evoserve::objects::MediaObject> = Box::new(Probe);
            <dyn evoserve::objects::MediaObject as Interface>::dispatch(&mut *probe, method, input)
        }

        fn startup(&mut self, interface: &str) -> SdkResult<u32> {
            assert_eq!(interface, "Media");
            Ok(1)
        }
    }

    /// A ChatML template writing Qwen's image markup for an image part.
    const TEMPLATE: &str = concat!(
        "{% for message in messages %}<|im_start|>{{ message.role }}\n",
        "{% for part in message.content %}{% if part.type == 'image' %}",
        "<|vision_start|><|image_pad|><|vision_end|>{% else %}{{ part.text }}{% endif %}",
        "{% endfor %}<|im_end|>\n{% endfor %}<|im_start|>assistant\n",
    );

    /// The chat processor of a Qwen-VL model over [`TEMPLATE`].
    fn chat() -> chat::Chat {
        let formats = chat::Formats {
            reasoning: None,
            tool_calls: None,
            images: Some(chat::ImageMarkup {
                placeholder: IMAGE_PAD,
                markup: crate::IMAGE_MARKUP,
                function: crate::ENCODE,
            }),
        };
        chat::Chat::new(
            formats,
            Some(TEMPLATE.to_owned()),
            None,
            evoserve::processor::ChatOptions::default(),
        )
        .expect("a template")
    }

    /// A user message of `parts`, each an image of the base64 `bytes` or a text.
    fn conversation(parts: &[(&str, &str)]) -> evoserve::processor::Messages {
        let content: Vec<serde_json::Value> = parts
            .iter()
            .map(|(kind, value)| match *kind {
                "image" => serde_json::json!({"type": "image_url",
                    "image_url": {"url": format!("data:image/png;base64,{value}")}}),
                _ => serde_json::json!({"type": "text", "text": value}),
            })
            .collect();
        let messages = serde_json::json!({"messages": [{"role": "user", "content": content}]});
        evoserve::processor::Messages::new(messages.to_string().into_bytes())
    }

    /// `messages` rendered with the base's media object on the test thread.
    fn rendered(
        images: Option<&ImageRules>,
        messages: &evoserve::processor::Messages,
    ) -> Result<evoserve::processor::Prompt, Refusal> {
        let chat = chat();
        let (_, prompt) = evoserve::base::test_objects::scope(Box::new(Media), || {
            render(&chat, images, messages)
        });
        prompt
    }

    /// The prompt's text holds one image pad where each image stands, and each image is an
    /// input of `encode` holding the client's bytes, taking the rows of the grid its probed size
    /// resizes to and skipping its larger merged side. An image the base cannot probe, one of an
    /// aspect beyond 200:1, and any image of a checkpoint that states no image processor are
    /// refused as the request's `messages`.
    #[test]
    fn render_states_each_image_at_its_placeholder_sized_from_its_probed_dimensions() {
        let rules = rules();
        // "672:448" is a 672 x 448 image: 42 x 28 patches, 21 x 14 merged rows, the longer side
        // 21. "100:200" (width by height) falls under the 64Ki budget and grows to 24 x 12
        // patches: 12 x 6 merged rows, the longer side 12.
        let messages = conversation(&[
            ("image", "NjcyOjQ0OA=="),
            ("text", "and"),
            ("image", "MTAwOjIwMA=="),
            ("text", "what differs?"),
        ]);
        let prompt = rendered(Some(&rules), &messages).expect("two probed images");

        let markup = crate::IMAGE_MARKUP;
        assert_eq!(
            prompt.pieces,
            // The template's text, one piece; its last newline is dropped, as Jinja drops it by
            // default.
            [evoserve::processor::Piece::Markup(format!(
                "<|im_start|>user\n{markup}and{markup}what differs?<|im_end|>\n<|im_start|>assistant"
            ))]
        );
        let sized: Vec<_> = prompt
            .inputs
            .iter()
            .map(|input| {
                let fields = (input.function.as_str(), input.placeholder.as_str());
                (
                    fields,
                    input.bytes.as_slice(),
                    input.tokens,
                    input.positions,
                )
            })
            .collect();
        let input = (crate::ENCODE, IMAGE_PAD);
        assert_eq!(
            sized,
            vec![
                (input, &b"672:448"[..], 21 * 14, 21),
                (input, &b"100:200"[..], 12 * 6, 12)
            ]
        );

        for refused in ["YSBKUEVH", "MjAxOjE="] {
            let messages = conversation(&[("image", refused), ("text", "what is it?")]);
            let refusal = rendered(Some(&rules), &messages).unwrap_err();
            assert_eq!(refusal.param.as_deref(), Some("messages"), "{refusal}");
        }
        let refusal = rendered(None, &messages).unwrap_err();
        assert_eq!(refusal.param.as_deref(), Some("messages"));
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

    /// A checkpoint of [`TEMPLATE`] and the image processor config `image`, when one is given,
    /// whose files the base reads as a deployment's checkpoint directory.
    struct Files {
        image: Option<&'static str>,
    }

    impl evoserve::objects::CheckpointObject for Files {
        fn file(&self, name: &str) -> SdkResult<Vec<u8>> {
            match (name, self.image) {
                ("chat_template.jinja", _) => Ok(TEMPLATE.as_bytes().to_vec()),
                ("preprocessor_config.json", Some(image)) => Ok(image.as_bytes().to_vec()),
                _ => Err(Error::new(format!("reading {name}: no such file"))),
            }
        }

        fn holds(&self, _name: &str) -> SdkResult<bool> {
            Ok(false)
        }

        fn tensor(
            &self,
            _name: &str,
            _axis: u32,
            _split: evoserve::mesh::Split,
            _dtype: u32,
            _layout: evoserve::checkpoint::Layout,
        ) -> SdkResult<u32> {
            Err(Error::new("a processor reads no tensor"))
        }

        fn select(
            &self,
            _parts: &[evoserve::abi::Part],
            _shape: &[u64],
            _dtype: u32,
            _layout: evoserve::checkpoint::Layout,
        ) -> SdkResult<u32> {
            Err(Error::new("a processor reads no tensor"))
        }

        fn mesh(&self, _block: &str) -> SdkResult<evoserve::mesh::DeviceMesh> {
            Err(Error::new("a processor is placed in no block"))
        }

        fn format(&self) -> String {
            "safetensors".to_owned()
        }

        fn drafts(&self) -> u32 {
            0
        }

        fn acceptance(&self) -> evoserve::progress::Acceptance {
            evoserve::progress::Acceptance::default()
        }

        fn chat(&self) -> SdkResult<evoserve::processor::ChatOptions> {
            Ok(evoserve::processor::ChatOptions::default())
        }
    }

    /// Serves a processor's calls on the test thread: the checkpoint [`Files`] lent as handle
    /// 7, and the media probe.
    struct Lent(Files);

    impl evoserve::base::test_objects::Dispatcher for Lent {
        fn call(
            &mut self,
            handle: u32,
            interface: &str,
            method: u32,
            input: &[u8],
        ) -> SdkResult<Vec<u8>> {
            use evoserve::interface::Interface;
            use evoserve::objects::CheckpointObject;

            match interface {
                "Checkpoint" => {
                    assert_eq!(handle, 7);
                    <dyn CheckpointObject as Interface>::dispatch(&mut self.0, method, input)
                }
                _ => Media.call(handle, interface, method, input),
            }
        }

        fn startup(&mut self, interface: &str) -> SdkResult<u32> {
            Media.startup(interface)
        }
    }

    /// A model that encodes images.
    struct Images;

    impl Modalities for Images {
        const IMAGES: bool = true;
    }

    /// A model that computes text alone.
    struct Text;

    impl Modalities for Text {
        const IMAGES: bool = false;
    }

    /// The released image processor config, as [`rules`] parses it.
    const IMAGE_CONFIG: &str = r#"{"patch_size": 16, "temporal_patch_size": 2, "merge_size": 2,
        "image_mean": [0.5, 0.5, 0.5], "image_std": [0.5, 0.5, 0.5],
        "size": {"shortest_edge": 65536, "longest_edge": 16777216}}"#;

    /// `QwenProcessor<M>` opened over a checkpoint of the image processor config `image`, and
    /// what it renders of `messages`.
    fn processed<M: Modalities + 'static>(
        image: Option<&'static str>,
        messages: &evoserve::processor::Messages,
    ) -> SdkResult<Result<evoserve::processor::Prompt, Refusal>> {
        use evoserve::processor::Processor;

        let (_, processed) =
            evoserve::base::test_objects::scope(Box::new(Lent(Files { image })), || {
                evoserve::checkpoint::lend_checkpoint(7, |checkpoint| {
                    let processor = QwenProcessor::<M>::open(checkpoint)?;
                    Ok(processor.render(messages))
                })
            });
        processed
    }

    /// A model that encodes images takes each image of a conversation as an input of its
    /// `encode`, by the checkpoint's image processor; a model that computes text alone refuses
    /// a conversation with an image even when its checkpoint holds an image processor, and
    /// renders a text conversation.
    #[test]
    fn a_processor_accepts_images_only_for_a_model_that_encodes_them() {
        let image = conversation(&[("image", "NjcyOjQ0OA=="), ("text", "what is it?")]);
        let text = conversation(&[("text", "what is it?")]);

        let prompt = processed::<Images>(Some(IMAGE_CONFIG), &image)
            .expect("a processor")
            .expect("an image of a model that encodes images");
        let functions: Vec<&str> = prompt.inputs.iter().map(|input| &*input.function).collect();
        assert_eq!(functions, [crate::ENCODE]);

        let refused = processed::<Text>(Some(IMAGE_CONFIG), &image).expect("a processor");
        assert!(
            matches!(&refused, Err(refusal) if refusal.message.contains("image")),
            "{refused:?}"
        );
        let prompt = processed::<Text>(Some(IMAGE_CONFIG), &text)
            .expect("a processor")
            .expect("a text conversation");
        assert!(prompt.inputs.is_empty());
    }

    /// A checkpoint whose image processor config is malformed fails the processor's open with
    /// the config's error; one that holds no image processor config opens a processor that
    /// refuses images.
    #[test]
    fn a_malformed_image_processor_config_is_reported_and_an_absent_one_takes_no_image() {
        let image = conversation(&[("image", "NjcyOjQ0OA=="), ("text", "what is it?")]);

        let malformed = processed::<Images>(Some(r#"{"patch_size": "sixteen"}"#), &image);
        let error = malformed.expect_err("a malformed image processor config");
        assert!(
            error.to_string().contains("preprocessor_config.json"),
            "{error}"
        );

        let absent = processed::<Images>(None, &image).expect("a processor");
        assert!(
            matches!(&absent, Err(refusal) if refusal.param.as_deref() == Some("messages")),
            "{absent:?}"
        );
    }
}
