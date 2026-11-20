//! A media model package served on a rank: the `Model` a deployment's module registers for a
//! diffusers pipeline's class, computing the pipeline's denoiser in an instance of the module.
//!
//! The rank's video pipeline is the engine's media runners over [`VideoModel`]. A package's model
//! computes the denoiser's functions: `initialize` (its tables, once the weights are read),
//! `noise` (a request's initial latents), `start` (the schedule's first level), `condition` (the
//! rows the network reads of the request) and `denoise` (one evaluation and the solver's step).
//! The pipeline's request rules (the layout of a request, its schedule, the pieces of its
//! conditions) are the family's, read from a load of its stages over extents alone, and the
//! stages the package does not compute are the family's own, loaded on the rank.
//!
//! A function's request is lent as one record whose fields are what the base resolved of the
//! request and the layout it serves it in ([`Record`]); its tensors are lent as the model's
//! contexts: the prompt's features (`text`), the conditioning the network reads
//! (`conditioning`) and the latents (`video`, `audio`).

use std::collections::{BTreeMap, HashMap};
use std::path::PathBuf;
use std::sync::{Arc, Mutex};

use nn::family::{
    ConditionBounds, DenoiserSplit, Description, LayoutCapacity, RequestKind, VideoModel,
    VisionTokens,
};
use nn::{
    ConditionPiece, ConditionRole, ConditionShape, Conditioning, DType, Decoder, Encoder,
    MediaFormat, Splicer, Step, Tensor, VideoRequest, WeightLoader,
};
use proto::video::Layout;
use registry::{Budget, Instance, Module};
use service::lock;
use uniserve::mesh::{Axis, DeviceMesh, Split};
use uniserve::model::Outputs;
use uniserve::request::{Request, RequestId};

use super::host::{Files, Record, TensorHost};
use super::{FORWARD, MODEL, OPEN, WHOLE, refused};

/// The contexts a video model declares, in the order its functions are lent them.
const CONTEXTS: [&str; 4] = ["text", "conditioning", "video", "audio"];

/// The networks of a pipeline: a rank that places one serves the package's model, which computes
/// every stage of the pipeline the rank places.
pub(crate) const NETWORKS: [&str; 2] = ["transformer", "transformer_ref"];

/// The pipeline's text encoder component.
const TEXT_ENCODER: &str = "text_encoder";

/// What one call lends: each context's two halves by its place in [`CONTEXTS`], and the record
/// of the call's request.
type Lent<'a> = (
    [(Option<&'a Tensor>, Option<&'a Tensor>); 4],
    Option<Record>,
);

/// A batch's tensors a call lends beside its contexts: the token ids, the positions, the offsets
/// of its sequences, the rows whose tokens are chosen and the sampling parameters.
type Inputs<'a> = [Option<&'a Tensor>; 5];

/// A call that lends no batch tensor.
const NO_INPUTS: Inputs<'static> = [None; 5];

/// The mesh axes of a denoiser's forward, in the order the rank states the groups of its
/// partition (`nn::family::ULYSSES_AXIS` and after): the sequence split's Ulysses members, its
/// all-gather intervals, the tensor split and the layer split.
const DENOISER_AXES: [Axis; 4] = [Axis::Sequence, Axis::Gather, Axis::Tensor, Axis::Pipeline];

/// The mesh axis of the text encoder's forward: its runner's one group is its tensor split.
const ENCODER_AXES: &[Axis] = &[Axis::Tensor];

/// A decoder's forward runs on its rank alone: a decode unit is whole on the rank that holds it.
const DECODER_AXES: &[Axis] = &[];

/// The model a deployment's module registers for `architecture`, opened on this rank over
/// `loader`'s weights of `checkpoint`, with the directory of the `adapter` fused into it, as the
/// rank's video pipeline. Each component reads its weights by its declaration of
/// `declarations`: a projection its representation encodes is the base's.
///
/// `rules` is the family's pipeline loaded over extents alone: what it states of requests and
/// of their media is the pipeline's; `capacity` is the deployment's, which a request's record
/// states with it. `split` is the rank's place in the denoiser's partition, the mesh the model
/// is opened at, and `text` the text encoder's tensor split: the mesh of the pipeline's text
/// encoder component (`Checkpoint::mesh`).
///
/// # Errors
///
/// A module that registers no model for the architecture, or an `open` that fails.
pub(crate) fn load(
    module: &Module,
    (architecture, checkpoint, adapter): (&str, &nn::Checkpoint, Option<PathBuf>),
    declarations: BTreeMap<String, nn::quantization::Declaration>,
    loader: &WeightLoader<'_>,
    rules: Arc<dyn VideoModel>,
    (capacity, split, text): (LayoutCapacity, DenoiserSplit, nn::Split),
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

    // Each network is computed at the denoiser's place and the text encoder at its tensor split;
    // the pipeline's other components are whole on every rank that computes them.
    let mut components: BTreeMap<String, DeviceMesh> = NETWORKS
        .iter()
        .map(|network| ((*network).to_owned(), mesh))
        .collect();
    components.insert(
        TEXT_ENCODER.to_owned(),
        DeviceMesh {
            tensor: place(text),
            ..WHOLE
        },
    );

    // The checkpoint the model opens presents the one network the rank denoises with, and the
    // student contract of an adapter fused into it.
    let denoised = rules.denoiser_stage();
    let files = Files::of(checkpoint)
        .with_adapter(adapter)
        .without(NETWORKS.into_iter().filter(|network| *network != denoised));
    let host = TensorHost::new(files)
        .components(components)
        .declaring(declarations);
    let mut instance = Instance::new(module, host, Budget::MODEL).map_err(refused)?;

    // SAFETY: the loader outlives the `open` below, after which the lending ends.
    unsafe { instance.host_mut().lend_loader(loader) };
    let model = instance.call::<_, u64>(MODEL, architecture, OPEN, &(1u32, mesh));
    instance.host_mut().end_lending();
    let model = model.map_err(refused)?;

    let opened = Arc::new(Opened {
        instance: Mutex::new((instance, model)),
        architecture: architecture.to_owned(),
    });
    let denoiser = rules.denoiser().map(|rules| {
        Arc::new(PackageDenoiser {
            rules,
            model: Arc::clone(&opened),
            capacity,
        }) as Arc<dyn nn::Denoiser + Send + Sync>
    });
    let video_decoder = rules.video_decoder().map(|rules| {
        Arc::new(PackageVideoDecoder {
            rules,
            model: Arc::clone(&opened),
        }) as Arc<dyn Decoder + Send + Sync>
    });

    let text_encoder = rules.text_encoder().map(|rules| {
        Arc::new(PackageEncoder {
            rules,
            model: Arc::clone(&opened),
        }) as Arc<dyn Encoder + Send + Sync>
    });
    let splicer = rules.splicer().map(|rules| {
        Arc::new(PackageSplicer {
            rules,
            model: Arc::clone(&opened),
        }) as Arc<dyn Splicer + Send + Sync>
    });
    let audio_decoder = rules.audio_decoder().map(|rules| {
        Arc::new(PackageAudioDecoder {
            rules,
            model: Arc::clone(&opened),
        }) as Arc<dyn Decoder + Send + Sync>
    });

    Ok(Arc::new(PackageVideo {
        rules,
        denoiser,
        video_decoder,
        audio_decoder,
        text_encoder,
        splicer,
    }))
}

/// A rank's video pipeline computed by a package's model.
struct PackageVideo {
    rules: Arc<dyn VideoModel>,
    denoiser: Option<Arc<dyn nn::Denoiser + Send + Sync>>,
    video_decoder: Option<Arc<dyn Decoder + Send + Sync>>,
    audio_decoder: Option<Arc<dyn Decoder + Send + Sync>>,
    text_encoder: Option<Arc<dyn Encoder + Send + Sync>>,
    splicer: Option<Arc<dyn Splicer + Send + Sync>>,
}

impl VideoModel for PackageVideo {
    fn text_encoder(&self) -> Option<Arc<dyn Encoder + Send + Sync>> {
        self.text_encoder.clone()
    }

    fn text_width(&self) -> u32 {
        self.rules.text_width()
    }

    fn denoiser(&self) -> Option<Arc<dyn nn::Denoiser + Send + Sync>> {
        self.denoiser.clone()
    }

    fn denoiser_stage(&self) -> &'static str {
        self.rules.denoiser_stage()
    }

    fn sample_type(&self) -> DType {
        self.rules.sample_type()
    }

    fn video_decoder(&self) -> Option<Arc<dyn Decoder + Send + Sync>> {
        self.video_decoder.clone()
    }

    fn splicer(&self) -> Option<Arc<dyn Splicer + Send + Sync>> {
        self.splicer.clone()
    }

    fn audio_decoder(&self) -> Option<Arc<dyn Decoder + Send + Sync>> {
        self.audio_decoder.clone()
    }

    fn audio_rate(&self) -> u32 {
        self.rules.audio_rate()
    }

    fn frame_rate(&self) -> u32 {
        self.rules.frame_rate()
    }

    fn decode_window(&self) -> u32 {
        self.rules.decode_window()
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
        self.rules.condition_bounds()
    }

    fn resolutions(&self) -> nn::Result<Vec<(u32, u32)>> {
        self.rules.resolutions()
    }

    fn timelines(&self, seconds: f64) -> nn::Result<Vec<u32>> {
        self.rules.timelines(seconds)
    }

    fn requests(&self) -> Vec<RequestKind> {
        self.rules.requests()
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
}

/// A package's model opened on the rank: its instance, whose calls run one at a time, and the
/// opened model's handle in it.
struct Opened {
    instance: Mutex<(Instance<TensorHost>, u64)>,
    architecture: String,
}

/// A pipeline's denoiser computed by a package's model: the request rules of the family's, and
/// every computation of the model's.
struct PackageDenoiser {
    rules: Arc<dyn nn::Denoiser + Send + Sync>,
    model: Arc<Opened>,
    capacity: LayoutCapacity,
}

/// A condition's role as a request's record names it.
fn role(role: ConditionRole) -> &'static str {
    match role {
        ConditionRole::FirstFrame => "first",
        ConditionRole::LastFrame => "last",
        _ => "reference",
    }
}

impl Opened {
    /// Calls the model's function `function`, lent `contexts` and `record`.
    fn call(&self, function: &str, axes: &[Axis], lent: Lent<'_>) -> nn::Result<()> {
        self.call_with(function, axes, NO_INPUTS, lent)
    }

    /// Calls the model's function `function`, lent the batch's `inputs`, `contexts` and
    /// `record`.
    fn call_with(
        &self,
        function: &str,
        axes: &[Axis],
        inputs: Inputs<'_>,
        lent: Lent<'_>,
    ) -> nn::Result<()> {
        self.call_outputs(function, axes, inputs, lent).map(drop)
    }

    /// Calls the model's function `function` as [`Opened::call_with`] does, and returns the
    /// named outputs it stated, which the base holds from here on.
    fn call_outputs(
        &self,
        function: &str,
        axes: &[Axis],
        inputs: Inputs<'_>,
        (contexts, record): Lent<'_>,
    ) -> nn::Result<Vec<(String, Tensor)>> {
        let mut loaded = lock(&self.instance);
        let (instance, model) = &mut *loaded;
        let model = *model;

        let host = instance.host_mut();
        host.set_axes(axes.to_vec());
        let inputs = inputs.map(|tensor| tensor.map_or(0, |tensor| host.lend(tensor.clone())));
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
        let requests: Vec<Request> = match record {
            Some(record) => {
                host.lend_requests(vec![record]);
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

/// A record of named fields.
fn record(fields: &[(&str, String)]) -> Record {
    Record {
        extra: fields
            .iter()
            .map(|(name, value)| ((*name).to_owned(), value.clone()))
            .collect(),
        ..Record::default()
    }
}

/// A pipeline's video decoder computed by a package's model: the clip arithmetic of the family's
/// (which clip a decode reads, and how its rows lie in the trajectory), and every computation of
/// the model's.
struct PackageVideoDecoder {
    rules: Arc<dyn Decoder + Send + Sync>,
    model: Arc<Opened>,
}

impl PackageVideoDecoder {
    /// The record of a clip of `layout`'s latents.
    fn clip(layout: &Layout, first: u32) -> Record {
        record(&[
            ("latent_frames", layout.video.frames.to_string()),
            ("latent_height", layout.video.height.to_string()),
            ("latent_width", layout.video.width.to_string()),
            ("first", first.to_string()),
        ])
    }
}

impl Decoder for PackageVideoDecoder {
    fn element_type(&self) -> DType {
        self.rules.element_type()
    }

    fn latent_type(&self) -> DType {
        self.rules.latent_type()
    }

    fn gather_latents(
        &self,
        layout: &Layout,
        trajectory: &Tensor,
        first: u32,
        block: &Tensor,
    ) -> nn::Result<()> {
        self.model.call(
            "gather_video",
            DECODER_AXES,
            (
                [
                    (None, None),
                    (None, None),
                    (Some(trajectory), Some(block)),
                    (None, None),
                ],
                Some(Self::clip(layout, first)),
            ),
        )
    }

    fn latent_rows(&self, layout: &Layout) -> nn::Result<Option<Tensor>> {
        self.rules.latent_rows(layout)
    }

    fn clip_start(&self, clip: u32) -> u32 {
        self.rules.clip_start(clip)
    }

    fn layout_of(&self, clip: nn::Clip) -> nn::Result<Layout> {
        self.rules.layout_of(clip)
    }

    fn decode(
        &self,
        layout: &Layout,
        latents: &Tensor,
        video: Option<&Tensor>,
        audio: Option<&Tensor>,
    ) -> nn::Result<()> {
        let (Some(video), None) = (video, audio) else {
            return Err(refused("a video decode writes a raster and no waveform"));
        };
        self.model.call(
            "decode_video",
            DECODER_AXES,
            (
                [
                    (None, None),
                    (None, None),
                    (Some(latents), Some(video)),
                    (None, None),
                ],
                Some(Self::clip(layout, 0)),
            ),
        )
    }
}

/// The step that writes a pipeline's decoded clips into one timeline, computed by a package's
/// model: the schedule of splices the family states, and each splice the model computes.
struct PackageSplicer {
    rules: Arc<dyn Splicer + Send + Sync>,
    model: Arc<Opened>,
}

impl Splicer for PackageSplicer {
    fn element_type(&self) -> DType {
        self.rules.element_type()
    }

    fn pixel_norm(&self) -> nn::PixelNorm {
        self.rules.pixel_norm()
    }

    fn splices(&self, frames: u32) -> nn::Result<Vec<nn::Splice>> {
        self.rules.splices(frames)
    }

    /// The model's runs of `clip`: each a raster, and the destination frame it starts at, which
    /// the model states as its output `places`, a host tensor of one entry per run.
    fn splice(
        &self,
        previous: Option<&Tensor>,
        clip: &Tensor,
        splice: nn::Splice,
    ) -> nn::Result<Vec<(Tensor, u32)>> {
        let outputs = self.model.call_outputs(
            "splice",
            DECODER_AXES,
            NO_INPUTS,
            (
                [
                    (None, None),
                    (None, None),
                    (previous, Some(clip)),
                    (None, None),
                ],
                Some(record(&[
                    ("keep", splice.keep.to_string()),
                    ("overlap", splice.overlap.to_string()),
                ])),
            ),
        )?;

        let mut runs = Vec::new();
        let mut places = Vec::new();
        for (name, tensor) in outputs {
            match name.as_str() {
                "places" => places = tensor.flatten_all()?.to_vec1::<u32>()?,
                _ => runs.push(tensor),
            }
        }
        if places.len() != runs.len() {
            return Err(refused(format!(
                "a splice stated {} runs and {} places",
                runs.len(),
                places.len()
            )));
        }
        Ok(runs.into_iter().zip(places).collect())
    }
}

/// A pipeline's text encoder computed by a package's model: the encode's layout the family
/// states, and the encode the model computes.
struct PackageEncoder {
    rules: Arc<dyn Encoder + Send + Sync>,
    model: Arc<Opened>,
}

impl Encoder for PackageEncoder {
    fn layout(&self, batch: &nn::TokenBatch, images: &[[u32; 3]]) -> nn::EncoderLayout {
        self.rules.layout(batch, images)
    }

    /// The prompt's ids and the patch grids of its images are lent in its record, the images'
    /// packed patches as the prompt's context's earlier half, one image after another.
    fn encode(
        &self,
        prompt: &[u32],
        ids: &Tensor,
        batch: &nn::TokenBatch,
        images: &[Tensor],
        layout: &nn::EncoderLayout,
        out: &Tensor,
    ) -> nn::Result<()> {
        let joined = match images {
            [] => None,
            [image] => Some(image.clone()),
            images => Some(Tensor::cat(images, 0)?),
        };
        let prompt: Vec<String> = prompt.iter().map(u32::to_string).collect();
        let grids: Vec<String> = layout
            .images
            .iter()
            .map(|[time, height, width]| format!("{time}:{height}:{width}"))
            .collect();

        self.model.call_with(
            "encode",
            ENCODER_AXES,
            [Some(ids), None, Some(&batch.query_offsets), None, None],
            (
                [
                    (joined.as_ref(), Some(out)),
                    (None, None),
                    (None, None),
                    (None, None),
                ],
                Some(record(&[
                    ("prompt", prompt.join(",")),
                    ("images", grids.join(",")),
                ])),
            ),
        )
    }
}

/// A pipeline's audio decoder computed by a package's model: the waveform's extent the family
/// states, and the decode the model computes.
struct PackageAudioDecoder {
    rules: Arc<dyn Decoder + Send + Sync>,
    model: Arc<Opened>,
}

impl Decoder for PackageAudioDecoder {
    fn element_type(&self) -> DType {
        self.rules.element_type()
    }

    fn latent_type(&self) -> DType {
        self.rules.latent_type()
    }

    fn pcm_window(&self, audio: &nn::LatentShape) -> nn::Result<(u64, u32)> {
        self.rules.pcm_window(audio)
    }

    fn decode(
        &self,
        layout: &Layout,
        latents: &Tensor,
        video: Option<&Tensor>,
        audio: Option<&Tensor>,
    ) -> nn::Result<()> {
        let (Some(track), Some(audio), None) = (layout.audio, audio, video) else {
            return Err(refused(
                "an audio decode writes the waveform of a layout's track and no raster",
            ));
        };
        self.model.call(
            "decode_audio",
            DECODER_AXES,
            (
                [
                    (None, None),
                    (None, None),
                    (None, None),
                    (Some(latents), Some(audio)),
                ],
                Some(record(&[("latent_frames", track.frames.to_string())])),
            ),
        )
    }
}

impl PackageDenoiser {
    fn call(&self, function: &str, lent: Lent<'_>) -> nn::Result<()> {
        self.model.call(function, &DENOISER_AXES, lent)
    }

    /// The record of `request` served in `layout`: what the request states and the capacities
    /// the deployment lays it out in, the denoising steps it computed and those that wait.
    fn record(&self, request: &VideoRequest, layout: &Layout, steps: (u32, u32)) -> Record {
        let conditions: Vec<String> = request
            .conditions
            .iter()
            .map(|condition| {
                format!(
                    "{}:{}:{}:{}:{}",
                    role(condition.role),
                    condition.frames,
                    condition.height,
                    condition.width,
                    condition.audio_samples
                )
            })
            .collect();
        let spans: Vec<String> = request
            .vision_spans
            .iter()
            .map(|(first, rows)| format!("{first}:{rows}"))
            .collect();
        let extra: HashMap<String, String> = [
            ("width", request.width.to_string()),
            ("height", request.height.to_string()),
            ("frames", request.frames.to_string()),
            ("fps", request.fps.to_string()),
            ("text_tokens", request.text_tokens.to_string()),
            ("conditions", conditions.join(",")),
            ("vision_spans", spans.join(",")),
            ("text_rows", layout.text_rows.to_string()),
            ("condition_rows", layout.condition_rows.to_string()),
            (
                "condition_capacity",
                self.capacity.condition_rows.to_string(),
            ),
            ("frame_capacity", self.capacity.frames.to_string()),
        ]
        .into_iter()
        .map(|(name, value)| (name.to_owned(), value))
        .collect();

        Record {
            extra,
            generated: u64::from(steps.0),
            pending: u64::from(steps.1),
            ..Record::default()
        }
    }
}

impl nn::Denoiser for PackageDenoiser {
    fn layout(&self, request: &VideoRequest) -> nn::Result<Layout> {
        self.rules.layout(request)
    }

    fn schedule(&self, request: &VideoRequest) -> nn::Result<Vec<Step>> {
        self.rules.schedule(request)
    }

    fn text_width(&self) -> Option<u32> {
        self.rules.text_width()
    }

    fn draw_noise(
        &self,
        seed: u64,
        layout: &Layout,
        video: &Tensor,
        audio: Option<&Tensor>,
    ) -> nn::Result<()> {
        let record = record(&[
            ("seed", seed.to_string()),
            ("condition_elements", layout.condition_elements.to_string()),
        ]);

        self.call(
            "noise",
            (
                [
                    (None, None),
                    (None, None),
                    (None, Some(video)),
                    (None, audio),
                ],
                Some(record),
            ),
        )
    }

    fn condition_pieces(&self, request: &VideoRequest) -> nn::Result<Vec<ConditionPiece>> {
        self.rules.condition_pieces(request)
    }

    fn prepare_latents(
        &self,
        _cond: &Conditioning,
        video: &Tensor,
        audio: Option<&Tensor>,
    ) -> nn::Result<()> {
        self.call(
            "start",
            (
                [
                    (None, None),
                    (None, None),
                    (None, Some(video)),
                    (None, audio),
                ],
                None,
            ),
        )
    }

    /// The model draws a piece's anchor from the request's seed and its latents' extents, which
    /// its record states with the condition the piece is of.
    fn draw_condition_noise(
        &self,
        seed: u64,
        request: &VideoRequest,
        piece: &ConditionPiece,
        out: &Tensor,
    ) -> nn::Result<()> {
        let layout = self.rules.layout(request)?;
        let mut record = self.record(request, &layout, (0, 0));
        record.extra.extend([
            ("seed".to_owned(), seed.to_string()),
            ("condition".to_owned(), piece.condition.to_string()),
        ]);

        self.call(
            "condition_noise",
            (
                [(None, None), (None, None), (None, Some(out)), (None, None)],
                Some(record),
            ),
        )
    }

    /// The refined prompt rows, then each condition's rows after the prompt's capacity in the
    /// order of the pieces: a soundtrack's encoded from its samples, then a visual condition's
    /// encoded from its pixels and anchored at its draw.
    fn prepare_conditioning(&self, request: &VideoRequest, cond: &Conditioning) -> nn::Result<()> {
        let layout = self.rules.layout(request)?;
        let facts = self.record(request, &layout, (0, 0));

        self.call(
            "condition",
            (
                [
                    (cond.source.as_ref(), None),
                    (None, Some(&cond.text)),
                    (None, None),
                    (None, None),
                ],
                Some(facts),
            ),
        )?;

        let mut start = layout.text_rows;
        for piece in &cond.media {
            // A piece's soundtrack rows lead its visual rows.
            if piece.audio_rows > 0 {
                let Some(track) = &piece.audio else {
                    return Err(refused(format!(
                        "condition {:?} states {} audio rows without its samples",
                        piece.role, piece.audio_rows
                    )));
                };
                self.call(
                    "condition_audio",
                    (
                        [
                            (None, None),
                            (None, Some(&cond.text)),
                            (None, None),
                            (Some(track), None),
                        ],
                        Some(record(&[("start", start.to_string())])),
                    ),
                )?;
                start += piece.audio_rows;
            }
            if piece.rows == 0 {
                continue;
            }
            let (Some(pixels), Some(draw)) = (&piece.pixels, &piece.noise) else {
                return Err(refused(format!(
                    "condition {:?} states {} visual rows without its pixels and its draw",
                    piece.role, piece.rows
                )));
            };
            self.call(
                "condition_media",
                (
                    [
                        (None, None),
                        (None, Some(&cond.text)),
                        (Some(pixels), Some(draw)),
                        (None, None),
                    ],
                    Some(record(&[("start", start.to_string())])),
                ),
            )?;
            start += piece.rows;
        }
        Ok(())
    }

    fn forward(
        &self,
        step: Step,
        request: &VideoRequest,
        video: &Tensor,
        audio: Option<&Tensor>,
        cond: &Conditioning,
    ) -> nn::Result<()> {
        let layout = self.rules.layout(request)?;
        let record = self.record(request, &layout, (step.index, step.count - step.index));

        self.call(
            "denoise",
            (
                [
                    (None, None),
                    (Some(&cond.text), None),
                    (None, Some(video)),
                    (None, audio),
                ],
                Some(record),
            ),
        )
    }

    fn initialize(&self) -> nn::Result<()> {
        self.call("initialize", ([(None, None); 4], None))
    }
}
