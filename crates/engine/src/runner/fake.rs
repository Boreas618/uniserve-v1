//! A video pipeline the runners' tests serve: a test states the rules and the functions it reads
//! ([`Rules`]), and every other rule refuses or answers the plain value below, so a runner's test
//! fixes only what its runner reads.

use nn::family::{
    ConditionBounds, Description, LayoutCapacity, Lend, RequestKind, VideoModel, VisionTokens,
};
use nn::{
    Clip, ConditionPiece, ConditionShape, DType, EncoderLayout, LatentShape, MediaFormat, Phase,
    PixelNorm, Splice, Step, Tensor, VideoRequest,
};
use proto::video::Layout;

/// What a test states of a video pipeline: each rule and function of
/// [`VideoModel`] it reads, the rest answering by default.
pub(crate) trait Rules: Send + Sync {
    fn serves(&self, _: Phase) -> bool {
        true
    }

    fn capacity(&self) -> LayoutCapacity {
        LayoutCapacity {
            text_rows: 0,
            condition_rows: 0,
            frames: 0,
        }
    }

    fn text_width(&self) -> u32 {
        16
    }

    fn conditioning_width(&self) -> Option<u32> {
        None
    }

    fn sample_type(&self) -> DType {
        DType::F32
    }

    fn raster_type(&self) -> DType {
        DType::F16
    }

    fn waveform_type(&self) -> DType {
        DType::F16
    }

    fn audio_rate(&self) -> u32 {
        32_000
    }

    fn frame_rate(&self) -> u32 {
        24
    }

    fn decode_window(&self) -> u32 {
        28
    }

    fn format(&self) -> nn::Result<MediaFormat> {
        refused("a media format")
    }

    fn timeline(&self, _: f64) -> nn::Result<u32> {
        refused("a timeline")
    }

    fn video_units(&self, _: u32) -> nn::Result<Vec<u32>> {
        Ok(Vec::new())
    }

    fn condition_bounds(&self) -> ConditionBounds {
        ConditionBounds {
            rows: 0,
            pixels: 0,
            samples: 0,
            patches_per_token: 0,
        }
    }

    fn resolutions(&self) -> nn::Result<Vec<(u32, u32)>> {
        refused("resolutions")
    }

    fn timelines(&self, _: f64) -> nn::Result<Vec<u32>> {
        refused("timelines")
    }

    fn requests(&self) -> Vec<RequestKind> {
        Vec::new()
    }

    fn capacity_unit(&self) -> nn::Result<u32> {
        refused("a capacity unit")
    }

    fn condition_rows(&self, _: &[ConditionShape], _: (u32, u32)) -> nn::Result<u32> {
        refused("condition rows")
    }

    fn largest_conditions(&self, _: (u32, u32), _: u32, _: u32) -> nn::Result<Vec<ConditionShape>> {
        refused("the largest conditions")
    }

    fn vision_tokens(&self) -> nn::Result<VisionTokens> {
        refused("vision tokens")
    }

    fn vision_grid(&self, _: u32, _: u32) -> nn::Result<[u32; 3]> {
        refused("a vision grid")
    }

    fn description(&self, _: &[(u32, u32)]) -> nn::Result<Description> {
        refused("a description")
    }

    fn encoder_layout(&self, _: u32, _: &[[u32; 3]]) -> nn::Result<EncoderLayout> {
        refused("an encoder layout")
    }

    fn layout(&self, _: &VideoRequest) -> nn::Result<Layout> {
        refused("a layout")
    }

    fn schedule(&self, _: &VideoRequest) -> nn::Result<Vec<Step>> {
        refused("a schedule")
    }

    fn condition_pieces(&self, request: &VideoRequest) -> nn::Result<Vec<ConditionPiece>> {
        match request.conditions.is_empty() {
            true => Ok(Vec::new()),
            false => refused("condition pieces"),
        }
    }

    fn latent_rows(&self, _: &Layout) -> nn::Result<Option<Tensor>> {
        Ok(None)
    }

    fn clip_start(&self, _: u32) -> nn::Result<u32> {
        Ok(0)
    }

    fn layout_of(&self, _: Clip) -> nn::Result<Layout> {
        refused("a clip's layout")
    }

    fn pcm_window(&self, _: &LatentShape) -> nn::Result<(u64, u32)> {
        refused("a waveform")
    }

    fn pixel_norm(&self) -> PixelNorm {
        PixelNorm {
            mean: [0.5; 3],
            std: [0.5; 3],
        }
    }

    fn splices(&self, _: u32) -> nn::Result<Vec<Splice>> {
        refused("splices")
    }

    /// A function computes nothing and states no output, by default.
    fn forward(&self, _: &str, _: Lend<'_>) -> nn::Result<Vec<(String, Tensor)>> {
        Ok(Vec::new())
    }
}

/// The refusal of a rule a test does not state.
fn refused<T>(what: &str) -> nn::Result<T> {
    Err(nn::Error::Unsupported(format!(
        "the test pipeline states no {what}"
    )))
}

/// The video pipeline of a test's [`Rules`].
pub(crate) struct Fake<R>(pub(crate) R);

impl<R: Rules> VideoModel for Fake<R> {
    fn serves(&self, phase: Phase) -> bool {
        self.0.serves(phase)
    }

    fn capacity(&self) -> LayoutCapacity {
        self.0.capacity()
    }

    fn text_width(&self) -> u32 {
        self.0.text_width()
    }

    fn conditioning_width(&self) -> Option<u32> {
        self.0.conditioning_width()
    }

    fn sample_type(&self) -> DType {
        self.0.sample_type()
    }

    fn raster_type(&self) -> DType {
        self.0.raster_type()
    }

    fn waveform_type(&self) -> DType {
        self.0.waveform_type()
    }

    fn audio_rate(&self) -> u32 {
        self.0.audio_rate()
    }

    fn frame_rate(&self) -> u32 {
        self.0.frame_rate()
    }

    fn decode_window(&self) -> u32 {
        self.0.decode_window()
    }

    fn format(&self) -> nn::Result<MediaFormat> {
        self.0.format()
    }

    fn timeline(&self, seconds: f64) -> nn::Result<u32> {
        self.0.timeline(seconds)
    }

    fn video_units(&self, frames: u32) -> nn::Result<Vec<u32>> {
        self.0.video_units(frames)
    }

    fn condition_bounds(&self) -> ConditionBounds {
        self.0.condition_bounds()
    }

    fn resolutions(&self) -> nn::Result<Vec<(u32, u32)>> {
        self.0.resolutions()
    }

    fn timelines(&self, seconds: f64) -> nn::Result<Vec<u32>> {
        self.0.timelines(seconds)
    }

    fn requests(&self) -> Vec<RequestKind> {
        self.0.requests()
    }

    fn capacity_unit(&self) -> nn::Result<u32> {
        self.0.capacity_unit()
    }

    fn condition_rows(&self, conditions: &[ConditionShape], canvas: (u32, u32)) -> nn::Result<u32> {
        self.0.condition_rows(conditions, canvas)
    }

    fn largest_conditions(
        &self,
        canvas: (u32, u32),
        frames: u32,
        rows: u32,
    ) -> nn::Result<Vec<ConditionShape>> {
        self.0.largest_conditions(canvas, frames, rows)
    }

    fn vision_tokens(&self) -> nn::Result<VisionTokens> {
        self.0.vision_tokens()
    }

    fn vision_grid(&self, width: u32, height: u32) -> nn::Result<[u32; 3]> {
        self.0.vision_grid(width, height)
    }

    fn description(&self, sizes: &[(u32, u32)]) -> nn::Result<Description> {
        self.0.description(sizes)
    }

    fn encoder_layout(&self, tokens: u32, images: &[[u32; 3]]) -> nn::Result<EncoderLayout> {
        self.0.encoder_layout(tokens, images)
    }

    fn layout(&self, request: &VideoRequest) -> nn::Result<Layout> {
        self.0.layout(request)
    }

    fn schedule(&self, request: &VideoRequest) -> nn::Result<Vec<Step>> {
        self.0.schedule(request)
    }

    fn condition_pieces(&self, request: &VideoRequest) -> nn::Result<Vec<ConditionPiece>> {
        self.0.condition_pieces(request)
    }

    fn latent_rows(&self, layout: &Layout) -> nn::Result<Option<Tensor>> {
        self.0.latent_rows(layout)
    }

    fn clip_start(&self, clip: u32) -> nn::Result<u32> {
        self.0.clip_start(clip)
    }

    fn layout_of(&self, clip: Clip) -> nn::Result<Layout> {
        self.0.layout_of(clip)
    }

    fn pcm_window(&self, audio: &LatentShape) -> nn::Result<(u64, u32)> {
        self.0.pcm_window(audio)
    }

    fn pixel_norm(&self) -> PixelNorm {
        self.0.pixel_norm()
    }

    fn splices(&self, frames: u32) -> nn::Result<Vec<Splice>> {
        self.0.splices(frames)
    }

    fn forward(&self, function: &str, lend: Lend<'_>) -> nn::Result<Vec<(String, Tensor)>> {
        self.0.forward(function, lend)
    }
}
