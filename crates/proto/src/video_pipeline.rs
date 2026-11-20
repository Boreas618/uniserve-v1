//! Video pipeline wire types shared by `proto`, `nn`, `engine`, and `testkit`.
//!
//! Relocated out of `crates/uniserve` (`specs/core.md` §7) so `crates/uniserve` holds only core
//! mechanism, standard interfaces, and ABI.

use serde::{Deserialize, Serialize};
use uniserve::tensor::DType;
pub use uniserve::phase::Phase;

use processing::protocol::video::ConditionRole;

/// The methods of the `Video` package interface in declaration order.
pub const METHODS: &[&str] = &[
    "compose",
    "open",
    "pipeline",
    "condition_capacity",
    "text_width",
    "conditioning_width",
    "sample_type",
    "raster_type",
    "waveform_type",
    "audio_rate",
    "frame_rate",
    "decode_window",
    "format",
    "timeline",
    "timelines",
    "video_units",
    "resolutions",
    "requests",
    "capacity_unit",
    "condition_bounds",
    "condition_rows",
    "largest_conditions",
    "vision_tokens",
    "vision_grid",
    "description",
    "encoder_layout",
    "layout",
    "schedule",
    "condition_pieces",
    "latent_rows",
    "clip_start",
    "layout_of",
    "pcm_window",
    "pixel_norm",
    "splices",
];

/// The index of method `name` among [`METHODS`].
pub const fn method(name: &str) -> u32 {
    let mut index = 0;
    while index < METHODS.len() {
        if equal(METHODS[index].as_bytes(), name.as_bytes()) {
            return index as u32;
        }
        index += 1;
    }
    panic!("Video declares no such method");
}

const fn equal(first: &[u8], second: &[u8]) -> bool {
    if first.len() != second.len() {
        return false;
    }
    let mut index = 0;
    while index < first.len() {
        if first[index] != second[index] {
            return false;
        }
        index += 1;
    }
    true
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct Component {
    pub name: String,
    pub weights: bool,
    pub base: bool,
    pub adapted: bool,
    pub precision: Precision,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum Precision {
    Dense,
    Converted(Vec<(String, Encoding)>),
    Calibrated(Vec<(String, String)>),
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum Encoding {
    Fp8,
    Nvfp4,
}

#[derive(Clone, Copy, PartialEq, Debug, Serialize, Deserialize)]
pub struct MediaFormat {
    pub pixels: PixelNorm,
    pub patches: PatchFormat,
    pub audio: AudioFormat,
}

#[derive(Clone, Copy, PartialEq, Debug, Serialize, Deserialize)]
pub struct PatchFormat {
    pub side: u32,
    pub temporal: u32,
    pub merge: u32,
    pub channels: u32,
    pub norm: PixelNorm,
    pub dtype: DType,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub enum Product {
    ConditionPixels,
    ConditionSamples,
    VisionPixels,
    Conditioning,
    VideoLatents,
    AudioLatents,
    VideoUnits,
    VideoTail,
    EncodedUnits,
    AudioSamples,
}

impl Product {
    pub const fn name(self) -> &'static str {
        match self {
            Self::ConditionPixels => "condition_pixels",
            Self::ConditionSamples => "condition_samples",
            Self::VisionPixels => "vision_pixels",
            Self::Conditioning => "conditioning",
            Self::VideoLatents => "video_latents",
            Self::AudioLatents => "audio_latents",
            Self::VideoUnits => "video_units",
            Self::VideoTail => "video_tail",
            Self::EncodedUnits => "encoded_units",
            Self::AudioSamples => "audio_samples",
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum Extent {
    Request,
    Unit,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct ProductSpec {
    pub product: Product,
    pub writer: Phase,
    pub reader: Phase,
    pub extent: Extent,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct Block {
    pub name: String,
    pub phases: Vec<Phase>,
    pub partition: Partition,
    pub components: Vec<String>,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct Pipeline {
    pub phases: Vec<Phase>,
    pub products: Vec<ProductSpec>,
    pub blocks: Vec<Block>,
}

impl Pipeline {
    pub fn kind(&self, product: Product) -> Option<usize> {
        self.products
            .iter()
            .position(|spec| spec.product == product)
    }

    pub fn block(&self, name: &str) -> Option<&Block> {
        self.blocks.iter().find(|block| block.name == name)
    }

    pub fn serving(&self, phase: Phase) -> impl Iterator<Item = &Block> {
        self.blocks
            .iter()
            .filter(move |block| block.phases.contains(&phase))
    }

    pub fn check(&self) -> uniserve::Result<()> {
        let refuse = |problem: String| Err(uniserve::Error::new(problem));
        for (kind, spec) in self.products.iter().enumerate() {
            for phase in [spec.writer, spec.reader] {
                if !self.phases.contains(&phase) {
                    return refuse(format!(
                        "product {} is written or read by {phase}, which the pipeline does not run",
                        spec.product.name()
                    ));
                }
            }
            if self.kind(spec.product) != Some(kind) {
                return refuse(format!(
                    "the pipeline declares product {} twice",
                    spec.product.name()
                ));
            }
        }
        for block in &self.blocks {
            if let Some(phase) = block
                .phases
                .iter()
                .find(|phase| !self.phases.contains(phase))
            {
                return refuse(format!(
                    "block {} serves {phase}, which the pipeline does not run",
                    block.name
                ));
            }
            if self
                .block(&block.name)
                .is_some_and(|first| !std::ptr::eq(first, block))
            {
                return refuse(format!("the pipeline declares block {} twice", block.name));
            }
        }
        Ok(())
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Partition {
    Group,
    Units { carries: bool },
    First,
    With(Phase),
}

#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Debug, Serialize, Deserialize)]
pub struct Layout {
    pub video: LatentShape,
    pub audio: Option<LatentShape>,
    pub text_rows: u32,
    pub condition_rows: u32,
    pub condition_elements: u32,
}

#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Debug, Serialize, Deserialize)]
pub struct LatentShape {
    pub channels: u32,
    pub frames: u32,
    pub height: u32,
    pub width: u32,
}

#[derive(Clone, PartialEq, Eq, Debug, Serialize, Deserialize)]
pub struct EncoderLayout {
    pub rows: u32,
    pub tokens: u32,
    pub images: Vec<[u32; 3]>,
}

#[derive(Clone, PartialEq, Eq, Debug, Serialize, Deserialize)]
pub struct VideoRequest {
    pub width: u32,
    pub height: u32,
    pub frames: u32,
    pub fps: u32,
    pub roles: Vec<ConditionRole>,
    pub text_tokens: u32,
    pub conditions: Vec<ConditionShape>,
    pub vision_spans: Vec<(u32, u32)>,
    pub condition_rows: Option<u32>,
}

impl VideoRequest {
    pub fn count(&self, role: ConditionRole) -> u32 {
        let counted = self.roles.iter().filter(|stated| **stated == role).count();
        u32::try_from(counted).unwrap_or(u32::MAX)
    }
}

#[derive(Clone, Copy, PartialEq, Eq, Debug, Serialize, Deserialize)]
pub struct ConditionShape {
    pub role: ConditionRole,
    pub frames: u32,
    pub height: u32,
    pub width: u32,
    pub audio_samples: u32,
}

#[derive(Clone, PartialEq, Eq, Debug, Serialize, Deserialize)]
pub struct ConditionPiece {
    pub condition: u32,
    pub role: ConditionRole,
    pub rows: u32,
    pub audio_rows: u32,
    pub pixels: Option<Vec<usize>>,
    pub track: Option<Vec<usize>>,
    pub draw: Option<LatentShape>,
    pub draw_offset: u64,
}

#[derive(Clone, Copy, PartialEq, Eq, Debug, Serialize, Deserialize)]
pub struct AudioFormat {
    pub channels: u32,
    pub hop: u64,
}

#[derive(Clone, Copy, PartialEq, Debug, Serialize, Deserialize)]
pub struct PixelNorm {
    pub mean: [f32; 3],
    pub std: [f32; 3],
}

#[derive(Clone, Copy, PartialEq, Debug, Serialize, Deserialize)]
pub struct Step {
    pub index: u32,
    pub count: u32,
    pub sigma: f32,
    pub sigma_next: f32,
}

#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Debug, Serialize, Deserialize)]
pub struct Clip {
    pub frames: u32,
    pub height: u32,
    pub width: u32,
}

#[derive(Clone, Copy, PartialEq, Eq, Debug, Serialize, Deserialize)]
pub struct Splice {
    pub keep: u32,
    pub overlap: u32,
    pub first: u32,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct LayoutCapacity {
    pub text_rows: u32,
    pub condition_rows: u32,
    pub frames: u32,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct RequestKind {
    pub roles: Vec<ConditionRole>,
    pub media: ConditionMediaKind,
    pub vision_blocks: u32,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum ConditionMediaKind {
    None,
    Resolution,
    Client,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct VisionTokens {
    pub placeholder: u32,
    pub merge: u32,
}

impl VisionTokens {
    pub const fn tokens(&self, grid: [u32; 3]) -> u32 {
        let [time, rows, columns] = grid;
        time * (rows * columns / (self.merge * self.merge))
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct ConditionBounds {
    pub rows: u32,
    pub pixels: u32,
    pub samples: u32,
    pub patches_per_token: u32,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct Description {
    pub takes_conditions: bool,
    pub denoise_steps: u32,
    pub details: Vec<u8>,
}
