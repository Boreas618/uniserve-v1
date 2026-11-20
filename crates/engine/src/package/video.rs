//! A media model package served on a rank: the `Model` a deployment's module registers for a
//! diffusers pipeline's class, computing every stage of the pipeline the rank places in an
//! instance of the module.
//!
//! The rank's video pipeline is the engine's media runners over [`VideoModel`], which call the
//! package's model by function name (`VideoModel::forward`). A package's model computes the
//! pipeline's functions: `encode` (a prompt's features), `initialize` (its tables,
//! once the weights are read), `noise` (a request's initial latents), `start` (the schedule's
//! first level), `condition` and `condition_media` (the rows the network reads of the request),
//! `denoise` (one evaluation and the solver's step), `gather_video`, `decode_video` and
//! `decode_audio` (a clip's frames and the track's waveform) and `splice` (a clip's runs on the
//! timeline). The pipeline's request rules (the layout of a request, its schedule, the pieces of
//! its conditions, the clip arithmetic) are the package's too, which it states through its
//! rules ([`RankRules`]).
//!
//! A function's request is lent as one record whose fields are what the base resolved of the
//! request and the layout it serves it in (`nn::family::Fields`, which the module reads as its
//! [`Record`]); its tensors are lent as the model's contexts: the prompt's features (`text`), the
//! conditioning the network reads (`conditioning`) and the latents (`video`, `audio`).

use std::collections::BTreeMap;
use std::sync::{Arc, Mutex};

use nn::family::{
    ConditionBounds, DenoiserSplit, Description, LayoutCapacity, Lend, RequestKind, VideoModel,
    VisionTokens,
};
use nn::{
    Clip, ConditionPiece, ConditionShape, DType, EncoderLayout, LatentShape, MediaFormat,
    PixelNorm, Splice, Step, Tensor, VideoRequest, WeightLoader,
};
use proto::video::Layout;
use registry::{Budget, Instance, Module};
use service::lock;
use uniserve::mesh::{Axis, DeviceMesh, Split};
use uniserve::model::Outputs;
use uniserve::request::{Request, RequestId};
use uniserve::video::Phase;

use super::host::{Files, Record, TensorHost};
use super::pipeline::RankRules;
use super::{FORWARD, MODEL, OPEN, WHOLE, refused};

/// The contexts a video model declares, in the order its functions are lent them.
const CONTEXTS: [&str; 4] = ["text", "conditioning", "video", "audio"];

/// The mesh axes of a denoiser's forward, in the order the rank states the groups of its
/// partition (`nn::family::ULYSSES_AXIS` and after): the sequence split's Ulysses members, its
/// all-gather intervals, the tensor split and the layer split.
const DENOISER_AXES: [Axis; 4] = [Axis::Sequence, Axis::Gather, Axis::Tensor, Axis::Pipeline];

/// The mesh axis of the text encoder's forward: its runner's one group is its tensor split.
const ENCODER_AXES: &[Axis] = &[Axis::Tensor];

/// A decoder's forward runs on its rank alone: a decode unit is whole on the rank that holds it.
const DECODER_AXES: &[Axis] = &[];

/// The model a deployment's module registers for `architecture`, opened on this rank over
/// `loader`'s weights of `checkpoint`, the files of the adapter fused into it among its own, as
/// the rank's video pipeline. Each component reads its weights by its declaration of
/// `declarations`: a projection its representation encodes is the base's.
///
/// `rules` are the package's rules of the blocks the rank places: what it states of requests and
/// of their media, which of the pipeline's stages the rank serves and which of the checkpoint's
/// components it computes with; `capacity` is the deployment's, which a request's record states
/// with it. `split` is the rank's place in the denoiser's partition, the mesh the model is opened
/// at, and `text` the text encoder's tensor split: the mesh of the components the text encoder
/// computes with (`Checkpoint::mesh`).
///
/// # Errors
///
/// A module that registers no model for the architecture, an `open` that fails, or rules that
/// do not state the facts a stage is sized by.
pub(crate) fn load(
    module: &Module,
    (architecture, checkpoint): (&str, &nn::Checkpoint),
    declarations: BTreeMap<String, nn::quantization::Declaration>,
    loader: &WeightLoader<'_>,
    rules: Arc<RankRules>,
    (capacity, split, text): (LayoutCapacity, DenoiserSplit, nn::Split),
    bracketed: &[String],
) -> nn::Result<Arc<dyn VideoModel>> {
    let place = |split: nn::Split| Split {
        parts: split.size(),
        index: split.rank(),
    };
    let mesh = DeviceMesh {
        tensor: place(split.tensor),
        pipeline: place(split.layers),
        sequence: place(split.ulysses.split),
        gather: place(split.gather),
        projection: super::projection(split.ulysses.projection),
        ..WHOLE
    };

    // Each component a denoising block computes with is computed at the denoiser's place, each a
    // text-encoding block computes with at the text encoder's tensor split, and every other
    // component the rank's blocks compute with whole; the rank computes with no other.
    let components: BTreeMap<String, DeviceMesh> = rules
        .components()
        .into_iter()
        .map(|(component, phases)| {
            let placed = match phases {
                phases if phases.contains(&Phase::Denoise) => mesh,
                phases if phases.contains(&Phase::TextEncode) => DeviceMesh {
                    tensor: place(text),
                    ..WHOLE
                },
                _ => WHOLE,
            };
            (component, placed)
        })
        .collect();

    // The checkpoint the model opens presents the network the deployment denoises with, and
    // the student contract of an adapter fused into it. When probes attach to functions of the
    // module, serve its probed copy so those calls carry the range stamps.
    let served = match bracketed.is_empty() {
        true => module.clone(),
        false => module.probed(bracketed).map_err(refused)?,
    };
    let files = Files::of(checkpoint).without(rules.unplaced_networks().iter().map(String::as_str));
    let host = TensorHost::new(files)
        .bracketing(bracketed.to_vec())
        .components(components)
        .declaring(declarations);
    let mut instance = Instance::new(&served, host, Budget::MODEL).map_err(refused)?;

    // SAFETY: the loader outlives the `open` below, after which the lending ends.
    unsafe { instance.host_mut().lend_loader(loader) };
    let model = instance.call::<_, u64>(MODEL, architecture, OPEN, &(1u32, mesh));
    instance.host_mut().end_lending();
    let model = model.map_err(refused)?;

    let opened = Opened {
        instance: Mutex::new((instance, model)),
        architecture: architecture.to_owned(),
    };

    // The facts every stage is sized by, which the rules state once.
    Ok(Arc::new(PackageVideo {
        facts: Facts {
            text_width: rules.text_width()?,
            conditioning_width: rules.conditioning_width()?,
            audio_rate: rules.audio_rate()?,
            frame_rate: rules.frame_rate()?,
            decode_window: rules.decode_window()?,
            bounds: rules.condition_bounds()?,
            requests: rules.requests()?,
            norm: rules.pixel_norm()?,
            sample: rules.sample_type()?,
            raster: rules.raster_type()?,
            waveform: rules.waveform_type()?,
        },
        rules,
        model: opened,
        capacity,
    }))
}

/// A rank's video pipeline computed by a package's model: the rules of the package's, and every
/// function of its model's.
struct PackageVideo {
    rules: Arc<RankRules>,
    facts: Facts,
    model: Opened,
    capacity: LayoutCapacity,
}

/// What the rules state of the rank's pipeline once, which its stages are sized by.
#[derive(Clone, Debug)]
struct Facts {
    text_width: u32,
    conditioning_width: Option<u32>,
    audio_rate: u32,
    frame_rate: u32,
    decode_window: u32,
    bounds: ConditionBounds,
    requests: Vec<RequestKind>,
    norm: PixelNorm,
    /// The element types of a request's latents, of a decoded raster and of a decoded waveform.
    sample: DType,
    raster: DType,
    waveform: DType,
}

/// The mesh axes a function's collectives run along: the stage it belongs to states them. The
/// text encoder's runs along its tensor split, a decode's on its rank alone, and every other
/// function, the denoiser's, along the denoiser's partition.
fn axes(function: &str) -> &'static [Axis] {
    match function {
        "encode" => ENCODER_AXES,
        "gather_video" | "decode_video" | "decode_audio" | "splice" => DECODER_AXES,
        _ => &DENOISER_AXES,
    }
}

impl VideoModel for PackageVideo {
    fn serves(&self, phase: Phase) -> bool {
        self.rules.serves(phase)
    }

    fn capacity(&self) -> LayoutCapacity {
        self.capacity
    }

    fn text_width(&self) -> u32 {
        self.facts.text_width
    }

    fn conditioning_width(&self) -> Option<u32> {
        self.facts.conditioning_width
    }

    fn sample_type(&self) -> DType {
        self.facts.sample
    }

    fn raster_type(&self) -> DType {
        self.facts.raster
    }

    fn waveform_type(&self) -> DType {
        self.facts.waveform
    }

    fn audio_rate(&self) -> u32 {
        self.facts.audio_rate
    }

    fn frame_rate(&self) -> u32 {
        self.facts.frame_rate
    }

    fn decode_window(&self) -> u32 {
        self.facts.decode_window
    }

    fn format(&self) -> nn::Result<MediaFormat> {
        self.rules.format()
    }

    fn timeline(&self, seconds: f64) -> nn::Result<u32> {
        self.rules.timeline(seconds)
    }

    fn video_units(&self, frames: u32) -> nn::Result<Vec<u32>> {
        self.rules.video_units(frames)
    }

    fn condition_bounds(&self) -> ConditionBounds {
        self.facts.bounds
    }

    fn resolutions(&self) -> nn::Result<Vec<(u32, u32)>> {
        self.rules.resolutions()
    }

    fn timelines(&self, seconds: f64) -> nn::Result<Vec<u32>> {
        self.rules.timelines(seconds)
    }

    fn requests(&self) -> Vec<RequestKind> {
        self.facts.requests.clone()
    }

    fn capacity_unit(&self) -> nn::Result<u32> {
        self.rules.capacity_unit()
    }

    fn condition_rows(
        &self,
        conditions: &[ConditionShape],
        resolution: (u32, u32),
    ) -> nn::Result<u32> {
        self.rules.condition_rows(conditions, resolution)
    }

    fn largest_conditions(
        &self,
        resolution: (u32, u32),
        frames: u32,
        rows: u32,
    ) -> nn::Result<Vec<ConditionShape>> {
        self.rules.largest_conditions(resolution, frames, rows)
    }

    fn vision_tokens(&self) -> nn::Result<VisionTokens> {
        self.rules.vision_tokens()
    }

    fn vision_grid(&self, width: u32, height: u32) -> nn::Result<[u32; 3]> {
        self.rules.vision_grid(width, height)
    }

    fn description(&self, sizes: &[(u32, u32)]) -> nn::Result<Description> {
        self.rules.description(sizes)
    }

    fn encoder_layout(&self, tokens: u32, images: &[[u32; 3]]) -> nn::Result<EncoderLayout> {
        self.rules.encoder_layout(tokens, images)
    }

    fn layout(&self, request: &VideoRequest) -> nn::Result<Layout> {
        self.rules.layout(request)
    }

    fn schedule(&self, request: &VideoRequest) -> nn::Result<Vec<Step>> {
        self.rules.schedule(request)
    }

    fn condition_pieces(&self, request: &VideoRequest) -> nn::Result<Vec<ConditionPiece>> {
        self.rules.condition_pieces(request)
    }

    fn latent_rows(&self, layout: &Layout) -> nn::Result<Option<Tensor>> {
        self.rules.latent_rows(layout)
    }

    fn clip_start(&self, clip: u32) -> nn::Result<u32> {
        self.rules.clip_start(clip)
    }

    fn layout_of(&self, clip: Clip) -> nn::Result<Layout> {
        self.rules.layout_of(clip)
    }

    fn pcm_window(&self, audio: &LatentShape) -> nn::Result<(u64, u32)> {
        self.rules.pcm_window(audio)
    }

    fn pixel_norm(&self) -> PixelNorm {
        self.facts.norm
    }

    fn splices(&self, frames: u32) -> nn::Result<Vec<Splice>> {
        self.rules.splices(frames)
    }

    fn forward(&self, function: &str, lend: Lend<'_>) -> nn::Result<Vec<(String, Tensor)>> {
        self.model.call(function, axes(function), lend)
    }
}

/// A package's model opened on the rank: its instance, whose calls run one at a time, and the
/// opened model's handle in it.
struct Opened {
    instance: Mutex<(Instance<TensorHost>, u64)>,
    architecture: String,
}

impl Opened {
    /// Calls the model's function `function` along the mesh axes `axes`, lent `lend`, and
    /// returns the named outputs it stated, which the base holds from here on.
    fn call(
        &self,
        function: &str,
        axes: &[Axis],
        lend: Lend<'_>,
    ) -> nn::Result<Vec<(String, Tensor)>> {
        let mut loaded = lock(&self.instance);
        let (instance, model) = &mut *loaded;
        let model = *model;

        let host = instance.host_mut();
        host.set_axes(axes.to_vec());
        let inputs = lend
            .inputs
            .map(|tensor| tensor.map_or(0, |tensor| host.lend(tensor.clone())));
        // Each context's two halves under the name the model declares it by.
        let contexts = [lend.text, lend.conditioning, lend.video, lend.audio];
        let lent: Vec<(String, u32, u32)> = CONTEXTS
            .iter()
            .zip(contexts)
            .map(|(name, (past, present))| {
                let mut half =
                    |tensor: Option<&Tensor>| tensor.map_or(0, |tensor| host.lend(tensor.clone()));
                let past = half(past);
                (name.to_string(), past, half(present))
            })
            .collect();
        let requests: Vec<Request> = match lend.record {
            Some(fields) => {
                host.lend_requests(vec![Record {
                    extra: fields.extra.clone().into_iter().collect(),
                    generated: u64::from(fields.generated),
                    pending: u64::from(fields.pending),
                    ..Record::default()
                }]);
                vec![Request::new(RequestId(0), None)]
            }
            None => Vec::new(),
        };

        let outputs: Result<Outputs, _> = instance.call(
            MODEL,
            &self.architecture,
            FORWARD,
            &(model, function, 0u32, inputs, lent, requests),
        );
        let host = instance.host_mut();
        // A refusal names the function it came from: one forward computes every stage.
        let named = outputs
            .map_err(|error| refused(format!("`{function}`: {error}")))
            .and_then(|outputs| {
                outputs
                    .outputs()
                    .map(|(name, tensor)| {
                        let taken = host.take(tensor.handle()).map_err(refused)?;
                        Ok((name.to_owned(), taken))
                    })
                    .collect::<nn::Result<Vec<_>>>()
            });
        host.end_lending();
        named
    }
}
