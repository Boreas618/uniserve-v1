//! MiniMax-H3 video pipeline rules interface (`Video`).
//!
//! Re-exports the authoritative wire types and [`METHODS`] table from [`uniserve::video`] so the
//! engine's `Video` rules client (`proto::video`) and this package share one compile-time checked
//! postcard schema with zero manual mirrors.

use std::any::Any;
use std::marker::PhantomData;

use uniserve::checkpoint::Checkpoint;
use uniserve::interface::{self, Access, Interface, output, unknown};
use uniserve::model::Model;
use uniserve::options::Quantization;
use uniserve::tensor::DType;
use uniserve::{Error, Result, abi};

pub use uniserve::video::{
    AudioFormat, Block, Clip, Component, ConditionBounds, ConditionMediaKind, ConditionPiece,
    ConditionRole, ConditionShape, Description, EncoderLayout, Encoding, Extent, LatentShape,
    Layout, LayoutCapacity, METHODS, MediaFormat, Partition, PatchFormat, Phase, Pipeline,
    PixelNorm, Precision, Product, ProductSpec, RequestKind, Resolution, Splice, Step,
    VideoRequest, VisionTokens, method,
};

/// Registers the video model `M` and its pipeline rules `V` under `architecture`.
pub fn register<M: Model, V: Video>(architecture: &str) {
    uniserve::register::model::<M>(architecture);
    interface::register::<dyn Rules>(architecture, Box::new(Typed::<V>(PhantomData)));
}

/// The deployment's sources of a checkpoint, as lent to [`Video::compose`].
#[derive(Debug)]
pub struct Sources {
    pub checkpoint: Checkpoint,
    pub base: Option<Checkpoint>,
    pub adapter: Option<Checkpoint>,
}

/// What a video model states of its pipeline and its requests beside its [`Model`].
pub trait Video: Sized + 'static {
    fn compose(sources: &Sources, quantization: &Quantization) -> Result<Vec<Component>>;
    fn open(checkpoint: &Checkpoint, stages: Option<&[String]>) -> Result<Self>;
    fn pipeline(&self) -> Pipeline;
    fn condition_capacity(&self) -> Result<u32>;
    fn text_width(&self) -> u32;
    fn conditioning_width(&self) -> Option<u32>;
    fn sample_type(&self) -> DType;
    fn raster_type(&self) -> DType;
    fn waveform_type(&self) -> DType;
    fn audio_rate(&self) -> u32;
    fn frame_rate(&self) -> u32;
    fn decode_window(&self) -> u32;
    fn format(&self) -> Result<MediaFormat>;
    fn timeline(&self, seconds: f64) -> Result<u32>;
    fn timelines(&self, seconds: f64) -> Result<Vec<u32>>;
    fn video_units(&self, frames: u32) -> Result<Vec<u32>>;
    fn resolutions(&self) -> Result<Vec<(u32, u32)>>;
    fn requests(&self) -> Result<Vec<RequestKind>>;
    fn capacity_unit(&self) -> Result<u32>;
    fn condition_bounds(&self, capacity: &LayoutCapacity) -> ConditionBounds;
    fn condition_rows(
        &self,
        conditions: &[ConditionShape],
        resolution: (u32, u32),
        capacity: &LayoutCapacity,
    ) -> Result<u32>;
    fn largest_conditions(
        &self,
        resolution: (u32, u32),
        frames: u32,
        rows: u32,
        capacity: &LayoutCapacity,
    ) -> Result<Vec<ConditionShape>>;
    fn vision_tokens(&self) -> Result<VisionTokens>;
    fn vision_grid(&self, width: u32, height: u32) -> Result<[u32; 3]>;
    fn description(&self, sizes: &[(u32, u32)], capacity: &LayoutCapacity) -> Result<Description>;
    fn encoder_layout(&self, tokens: u32, images: &[[u32; 3]]) -> EncoderLayout;
    fn layout(&self, request: &VideoRequest, capacity: &LayoutCapacity) -> Result<Layout>;
    fn schedule(&self, request: &VideoRequest) -> Result<Vec<Step>>;
    fn condition_pieces(
        &self,
        request: &VideoRequest,
        capacity: &LayoutCapacity,
    ) -> Result<Vec<ConditionPiece>>;
    fn latent_rows(&self, layout: &Layout) -> Result<Option<Vec<u32>>>;
    fn clip_start(&self, clip: u32) -> u32;
    fn layout_of(&self, clip: Clip) -> Result<Layout>;
    fn pcm_window(&self, audio: &LatentShape) -> Result<(u64, u32)>;
    fn pixel_norm(&self) -> PixelNorm;
    fn splices(&self, frames: u32) -> Result<Vec<Splice>>;
}

trait Rules {
    fn call(&self, method: u32, input: &[u8]) -> Result<Vec<u8>>;
}

impl Interface for dyn Rules {
    const NAME: &'static str = "Video";
    const METHODS: &'static [&'static str] = METHODS;
    const ACCESS: &'static [Access] = &[Access::Read; METHODS.len()];

    fn dispatch(rules: &mut Self, method: u32, input: &[u8]) -> Result<Vec<u8>> {
        rules.call(method, input)
    }
}

struct Typed<V>(PhantomData<V>);

fn opened<V: 'static>(handle: u64) -> Result<&'static V> {
    // SAFETY: the host passes back the pointer returned by `open`, leaked for the instance lifetime.
    let opened = unsafe { &**(handle as usize as *const Box<dyn Any>) };
    opened
        .downcast_ref::<V>()
        .ok_or_else(|| Error::new("the rules were opened by another architecture"))
}

impl<V: Video> Rules for Typed<V> {
    fn call(&self, method: u32, input: &[u8]) -> Result<Vec<u8>> {
        macro_rules! rule {
            (|$rules:ident| $body:expr) => {{
                let handle: (u64,) = abi::decode(input)?;
                let $rules = opened::<V>(handle.0)?;
                output(&$body)
            }};
            (|$rules:ident, $($argument:ident: $kind:ty),+| $body:expr) => {{
                let (handle, $($argument,)+): (u64, $($kind,)+) = abi::decode(input)?;
                let $rules = opened::<V>(handle)?;
                output(&$body)
            }};
        }

        match method {
            0 => {
                type Composed = (u32, Option<u32>, Option<u32>, Quantization);
                let (checkpoint, base, adapter, quantization): Composed = abi::decode(input)?;
                let sources = Sources {
                    checkpoint: Checkpoint::from_handle(checkpoint),
                    base: base.map(Checkpoint::from_handle),
                    adapter: adapter.map(Checkpoint::from_handle),
                };
                output(&V::compose(&sources, &quantization)?)
            }
            1 => {
                let (checkpoint, stages): (u32, Option<Vec<String>>) = abi::decode(input)?;
                let rules = V::open(&Checkpoint::from_handle(checkpoint), stages.as_deref())?;
                let boxed: Box<dyn Any> = Box::new(rules);
                output(&(Box::into_raw(Box::new(boxed)) as usize as u64))
            }
            2 => rule!(|rules| rules.pipeline()),
            3 => rule!(|rules| rules.condition_capacity()?),
            4 => rule!(|rules| rules.text_width()),
            5 => rule!(|rules| rules.conditioning_width()),
            6 => rule!(|rules| rules.sample_type()),
            7 => rule!(|rules| rules.raster_type()),
            8 => rule!(|rules| rules.waveform_type()),
            9 => rule!(|rules| rules.audio_rate()),
            10 => rule!(|rules| rules.frame_rate()),
            11 => rule!(|rules| rules.decode_window()),
            12 => rule!(|rules| rules.format()?),
            13 => rule!(|rules, seconds: f64| rules.timeline(seconds)?),
            14 => rule!(|rules, seconds: f64| rules.timelines(seconds)?),
            15 => rule!(|rules, frames: u32| rules.video_units(frames)?),
            16 => rule!(|rules| rules.resolutions()?),
            17 => rule!(|rules| rules.requests()?),
            18 => rule!(|rules| rules.capacity_unit()?),
            19 => rule!(|rules, capacity: LayoutCapacity| rules.condition_bounds(&capacity)),
            20 => rule!(
                |rules,
                 conditions: Vec<ConditionShape>,
                 resolution: (u32, u32),
                 capacity: LayoutCapacity| rules.condition_rows(&conditions, resolution, &capacity)?
            ),
            21 => rule!(
                |rules,
                 resolution: (u32, u32),
                 frames: u32,
                 rows: u32,
                 capacity: LayoutCapacity| rules.largest_conditions(resolution, frames, rows, &capacity)?
            ),
            22 => rule!(|rules| rules.vision_tokens()?),
            23 => rule!(|rules, width: u32, height: u32| rules.vision_grid(width, height)?),
            24 => rule!(
                |rules, sizes: Vec<(u32, u32)>, capacity: LayoutCapacity| rules
                    .description(&sizes, &capacity)?
            ),
            25 => rule!(
                |rules, tokens: u32, images: Vec<[u32; 3]>| rules.encoder_layout(tokens, &images)
            ),
            26 => rule!(
                |rules, request: VideoRequest, capacity: LayoutCapacity| rules
                    .layout(&request, &capacity)?
            ),
            27 => rule!(|rules, request: VideoRequest| rules.schedule(&request)?),
            28 => rule!(
                |rules, request: VideoRequest, capacity: LayoutCapacity| rules
                    .condition_pieces(&request, &capacity)?
            ),
            29 => rule!(|rules, layout: Layout| rules.latent_rows(&layout)?),
            30 => rule!(|rules, clip: u32| rules.clip_start(clip)),
            31 => rule!(|rules, clip: Clip| rules.layout_of(clip)?),
            32 => rule!(|rules, audio: LatentShape| rules.pcm_window(&audio)?),
            33 => rule!(|rules| rules.pixel_norm()),
            34 => rule!(|rules, frames: u32| rules.splices(frames)?),
            other => Err(unknown(<dyn Rules as Interface>::NAME, other)),
        }
    }
}
