//! The runners: what serves one stage a rank holds, with what they share: [`graphs`],
//! [`buckets`], the [`sampler`] and the [`thread_pool`]s of host work.
//!
//! A causal runner owns a `TextModel` and a video stage runner owns a `VideoModel`, calling each
//! function by name (`VideoModel::forward`), with its input tensors and its [`Graphs`], which hold
//! the execution context its forwards compute under. It is called only on its device's worker
//! thread, one job at a time.
//!
//! There is one implementation per capability. Everything the implementations share (the
//! profile run, capture, replay, the input buffer, generations and shadow) is [`Graphs`]'s, which
//! reaches a runner through [`Forward`] alone: [`Forward::buckets`] states what warm-up captures
//! and [`Forward::forward`] is the one function that is run on the meta device, rehearsed,
//! captured, and run again before each replay. A runner's worker captures on a thread of its own,
//! over a second instance of the runner's forward ([`Runner::capturer`]).
//!
//! ## What the worker hands a runner
//!
//! The worker thread owns the rank's device block tables ([`BlockTables`]): the buffer pool's
//! completions the scheduler maps and the requests it has the worker stamp change them, as jobs
//! of the worker's queue, so the tables a batch sees are those of every job before it. The
//! runners read them and keep none of their own. For every batch, and for every turn of a shadow
//! batch, the worker calls in this order:
//!
//! 1. [`Runner::write_tables`] on every runner of the rank, with the positions whose entries
//!    changed since the last call ([`BlockTables::take_changes`]), each change once. A runner
//!    that keeps a device block table writes them into it before its next forward reads it, and
//!    resets the per-unit state of the units a change marks `reset`.
//! 2. [`Runner::copy`] on the runners whose memory holds the copies that start with the batch
//!    ([`BlockTables::start_copy`]), when there are any, each runner once with its copies in the
//!    order they were queued. Copies start only with a batch the engine numbered and that every
//!    rank of the group runs; never with a shadow batch, an expert join, or a batch one rank runs
//!    alone.
//! 3. [`Runner::execute`] with the batch and the tables, or for a shadow turn
//!    [`Runner::prepare_shadow_inputs`] with the batch and the tables.
//! 4. [`Runner::wait_copies`] on every runner that was passed copies in step 2, once the batch's
//!    runner returned.
//!
//! ## Which runner runs a copy
//!
//! A runner states the memory it holds by region, the number the buffer pool's response to `Open`
//! gave it ([`Runner::maps`]): the regions of the memory its owners lent it, such as the KV
//! cache's units and host pages, or the rank's media memory. A copy is run by a runner that maps
//! the regions of both runs of each of its pairs, whichever phase the batch it starts with is:
//! the batch's runner when it does, so the copy shares the batch's stream, and otherwise the
//! first runner of the rank that does, in the worker's order. A KV copy that starts with a
//! vision encode is run by the causal runner, and a trajectory's save that starts with an encode
//! by the denoiser, the one media runner that maps the trajectory rows. A copy without runs lies
//! in other ranks' memory and asks nothing of this rank. A copy with runs that no runner maps is
//! a defect of the rank's wiring: no runner is passed it, and the worker reports it failed
//! (`Finish { ok: false }`) and logs the regions no runner maps.
//!
//! A batch whose work is the host's, a host phase of a media request, runs off the worker
//! thread: the worker first calls [`Runner::start`], and when the runner started host work it
//! calls [`Runner::execute`] with the same batch once that work ended, other jobs of the queue
//! running in between. The batch keeps its number open meanwhile, so nothing it reads or writes
//! is given up before it ends.
//!
//! What a runner must keep, for the buffer pool's guarantees to hold (the obligations of the
//! control plane in the buffer pool's design):
//!
//! - Every address a forward reads or writes in a request's memory comes from the tables: a
//!   token's cache position, a recurrent-state checkpoint's position, an encoder output's or a
//!   media product's position, each turned into units by [`BlockTables::units`] under the row's
//!   slot. A position without an entry is refused before anything is launched.
//! - A batch writes only entries [`BlockTables::writable`] states writable; a row that would write
//!   a read-only entry, or a position without an entry, is refused before anything is launched.
//! - [`Runner::copy`] issues each copy from its first run to its second on the rank's copy stream,
//!   and writes nothing but the second run. The end of the batch the copies start with covers
//!   them: [`Runner::wait_copies`] returns only once the device has completed the copies the
//!   runner issued, also when `copy` failed after issuing part of them.
//! - [`Runner::execute`] returns only once the device has completed the batch: the worker counts
//!   the batch as ended, and lets the buffer pool reuse what it addressed, on its return.

//!
//! ## The runners
//!
//! A runner holds its model through `TextModel` or `VideoModel` and dispatches on nothing else.
//!
//! | Runner | Model | Phases |
//! | --- | --- | --- |
//! | [`CausalLmRunner`] | `crate::runner::model::TextModel` | prefill, decode, verification |
//! | [`EncoderRunner`](encoder::EncoderRunner) | `nn::family::VideoModel` (`encode`) | a video request's text encoding |
//! | [`VisionRunner`](vision::VisionRunner) | `TextModel::images`, `TextModel::encode_image` | a token request's image encoding |
//! | [`MediaHost`](media::MediaHost) | none | a video request's host work: reading its condition media, encoding its video and audio, muxing its artifact |
//! | [`DenoiserRunner`](denoiser::DenoiserRunner) | `nn::family::VideoModel` (`initialize`, `noise`, `condition*`, `start`, `denoise`) | a video request's latent preparation and its denoising steps, over its state in its slot's row |
//! | [`DecoderRunner`](decoder::DecoderRunner) | `nn::family::VideoModel` (`gather_video`, `decode_video`, `splice`, `decode_audio`) | a video request's decode of its clips and its audio track, from the latents in the rank's media products |
//!
//! A media runner reads and writes a request's products and encoder outputs in the blocks the
//! rank's device block tables hold (`crate::memory::buffers::BufferMemory`), and issues the copies
//! that start with its batches through it, on its own stream.

pub mod buckets;
// What a video deployment captures and warms, from its model's declarations.
pub(crate) mod captures;
pub mod causal_lm;
// The host conversions of condition media: an image's patch rows for the vision runner, a
// video request's condition pixels and tracks for the media host.
pub(crate) mod conditions;
pub(crate) mod decoder;
pub(crate) mod denoiser;
pub(crate) mod encoder;
// The video pipeline the runners' tests serve.
#[cfg(test)]
pub(crate) mod fake {
    use nn::family::{
        ConditionBounds, Description, LayoutCapacity, Lend, RequestKind, VideoModel, VisionTokens,
    };
    use nn::{
        Clip, ConditionPiece, ConditionShape, DType, EncoderLayout, LatentShape, MediaFormat,
        Phase, PixelNorm, Splice, Step, Tensor, VideoRequest,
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

        fn largest_conditions(
            &self,
            _: (u32, u32),
            _: u32,
            _: u32,
        ) -> nn::Result<Vec<ConditionShape>> {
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

        fn condition_rows(
            &self,
            conditions: &[ConditionShape],
            canvas: (u32, u32),
        ) -> nn::Result<u32> {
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
}
pub mod graphs;
pub(crate) mod media;
pub mod model;
// The deployment's runner: which prepared shapes are captured and how each step executes.
pub(crate) mod policy;
pub(crate) mod sampler;
pub(crate) mod thread_pool;
pub(crate) mod vision;

use platform::Stream;
use tensor::Tensor;

pub use causal_lm::CausalLmRunner;

use self::buckets::Bucket;
use self::graphs::Graphs;
use crate::batch::{Batch, BatchOutput, CallOutput, CallStatus, ErrorCode, Phase};
use crate::error::Result;
use crate::error::Waker;
use crate::memory::tables::{BlockCopy, BlockTables, Change};

pub use crate::error::RunnerId;

pub use self::graphs::Forward;

/// The options a kernel generation captures a causal runner's graphs for: the deployment's
/// the buckets (`cuda_graph_config`, with the bounds of the deployment's batches), the
/// candidates a scored row reports (`max_logprobs`) and the drafts a verification holds at most
/// (`speculative_config.num_draft_tokens`). A runner's shape follows from them
/// ([`Runner::reshape`]).
#[derive(Clone, Debug, PartialEq)]
pub struct GraphOptions {
    /// The buckets of a rank outside an expert union, before the drafts make its decode buckets
    /// verifications (`Buckets::for_batch`).
    pub buckets: buckets::Buckets,
    /// The most likely tokens a scored row reports beside its own.
    pub candidates: u32,
    /// The drafts a verification holds at most; zero for a runner that speculates nothing.
    pub drafts: u32,
    /// The deployment's root package whose module's model the runner computes with; `None`
    /// for the engine's own family.
    pub package: Option<proto::config::Package>,
}

/// A runner's shape under a generation's options, measured before anything of it is made
/// ([`Runner::measure`]).
pub struct Measure {
    /// The shape's forward over graphs that hold no device, whose profile run states the
    /// shape's kernels, its region's peak and its input values ([`Graphs::profile_run`]).
    pub instance: Box<dyn Forward>,
    /// The device bytes the shape allocates beside its region and its graphs: what it does not
    /// share of the serving shape's storage.
    pub storage: u64,
}

/// A runner's member of an expert union as it leaves its runner ([`Runner::leave_union`]): what
/// the runner's worker releases once the runner is gone.
pub struct UnionMember(causal_lm::experts::Member);

impl UnionMember {
    /// The member `member` leaving its runner.
    pub(crate) const fn new(member: causal_lm::experts::Member) -> Self {
        Self(member)
    }

    /// Releases the member's transport, collectively over the union (`Member::release`).
    ///
    /// # Errors
    ///
    /// As `Member::release`.
    pub(crate) fn release(self) -> Result<()> {
        self.0.release()
    }
}

/// One stage a rank holds, as the worker and [`Graphs`] drive it.
pub trait Runner: Forward {
    /// The phases this runner serves, as the scheduler names them in a batch.
    fn phases(&self) -> &[Phase];

    /// Whether a batch may be formed against `shape`, one of the shapes the runner states: a
    /// shape the deployment's runner serves, which its `warm_up` returned
    /// (`uniserve::runner::Runner::warm_up`). Every shape, by default, for a runner whose shapes
    /// are the base's alone.
    fn serves(&self, shape: &crate::batch::Shape) -> bool {
        let _ = shape;
        true
    }

    /// The collective groups this runner communicates over, whose communicators its worker
    /// destroys once the runner, its capture instances and the graphs they captured are gone
    /// ([`Worker`](crate::worker::Worker)): its graphs' groups ([`Graphs::groups`]) by default.
    fn groups(&self) -> Vec<std::sync::Arc<ops::Group>> {
        self.graphs().groups()
    }

    /// Whether the runner holds any superseded page-locked buffers awaiting quiescent boundary
    /// reclamation.
    fn has_retired(&self) -> bool {
        self.graphs().has_retired()
    }

    /// Drops superseded page-locked buffers retained by this runner, returning the number of
    /// buffers released. Call only inside a quiescent batch boundary followed by
    /// `platform::reclaim::flush()`.
    fn drain_retired(&mut self) -> usize {
        self.graphs().drain_retired()
    }

    /// The runner's member of an expert union, which the runner leaves: its worker takes it when
    /// its queue closes, and releases the member's transport once the runner, its capture
    /// instances and the graphs they captured are gone (`Member::release`). The runner issues
    /// nothing afterwards. `None` for a runner of no union, by default.
    fn leave_union(&mut self) -> Option<UnionMember> {
        None
    }

    /// A second instance of the runner's forward over `graphs`, for the worker's capture
    /// thread: it shares the model's weights and every tensor the runner's forward reads at a
    /// fixed address beside its input tensors (slot state, cache planes, kept outputs), and takes
    /// its input tensors and allocator region from `graphs`. The worker makes two when it starts:
    /// one over graphs beside the runner's ([`Graphs::beside`]), whose captures address what the
    /// runner's graphs address and replay on the runner's stream, and one over a rehearsal's
    /// graphs ([`Graphs::rehearsal`]), whose forwards run over idle inputs in memory of their own.
    ///
    /// Over idle inputs ([`Forward::idle_inputs`]) the instance's forward writes, outside its
    /// graphs' region, only what idle inputs address: padding rows and pages no request holds.
    /// What the runner's forward writes at a fixed address that a later forward of a served step
    /// reads (a speculating runner's kept outputs) is the instance's own unless `graphs` lie
    /// beside the runner's.
    ///
    /// # Errors
    ///
    /// What allocating the instance's own tensors fails with.
    fn capturer(&self, graphs: Graphs) -> Result<Box<dyn Forward>>;

    /// The forward of the runner's shape under `options` over graphs that hold no device, and
    /// the device bytes the shape allocates beside its region: what a kernel generation of those
    /// options measures by a profile run of the forward ([`Graphs::profile_run`]) before anything
    /// of it is made (`Runner::reshape`). `None` for a runner whose computation no option of a
    /// generation shapes: it takes a generation's kernels in its graphs as they are.
    ///
    /// `model` is the model a generation of other drafts or another deployment module loads for
    /// the shape, loaded over meta weights (`None` for the serving one).
    ///
    /// # Errors
    ///
    /// Options the runner cannot serve in place. The default measures nothing.
    fn measure(
        &self,
        options: &GraphOptions,
        model: Option<&model::Model>,
    ) -> Result<Option<Measure>> {
        let _ = (options, model);
        Ok(None)
    }

    /// Prepares the runner's shape under `options` for kernel generation `number`, whose
    /// kernels are `kernels`, beside the serving shape: its graphs over the given region (the
    /// runner's own for `None`) with input slots of the given value bytes
    /// ([`Graphs::over`]), and what else of it differs, allocated. Every bucket of the shape is
    /// then captured for its graphs ([`Runner::reshaped`], [`Runner::reshaped_capturer`]).
    /// Returns whether the runner prepared a shape: `false` for one whose computation no option
    /// shapes, which takes the generation in its graphs ([`Graphs::prepare`]). The options come
    /// with the model the generation loaded for the shape, as [`Runner::measure`] takes it.
    ///
    /// # Errors
    ///
    /// Options the runner cannot serve in place, another shape held, or an allocation refused.
    /// The default prepares nothing.
    fn reshape(
        &mut self,
        number: u64,
        options: (&GraphOptions, Option<&model::Model>),
        kernels: std::sync::Arc<ops::Generation>,
        region: (Option<platform::DeviceRange>, u64),
    ) -> Result<bool> {
        let _ = (number, options, kernels, region);
        Ok(false)
    }

    /// The number of the generation whose shape [`Runner::reshape`] prepared, and the shape's
    /// graphs, which its captures are installed in; `None` while none is prepared.
    fn reshaped(&self) -> Option<(u64, &Graphs)> {
        None
    }

    /// The phases the prepared shape serves, which batches name from its switch on; none while
    /// no shape is prepared.
    fn reshaped_phases(&self) -> &[Phase] {
        &[]
    }

    /// A forward instance of the prepared shape over `graphs`, as [`Runner::capturer`] makes the
    /// serving shape's: over graphs beside the shape's ([`Graphs::beside`]) or a rehearsal's.
    ///
    /// # Errors
    ///
    /// No shape prepared, or what allocating the instance's own tensors fails with.
    fn reshaped_capturer(&self, graphs: Graphs) -> Result<Box<dyn Forward>> {
        let _ = graphs;
        Err(crate::error::Error::State("the runner prepares no shape"))
    }

    /// A forward of the serving shape that computes with the model of the prepared shape, over
    /// `graphs`: what an update's paired forward runs on a batch the serving shape computed, so
    /// both sides' functions read the same inputs, each compared call taking its reference from
    /// the serving model (`specs/design.md` §5.4). `None` while no shape of another model is
    /// prepared.
    ///
    /// # Errors
    ///
    /// What allocating the instance's own tensors fails with.
    fn compared(&self, graphs: Graphs) -> Result<Option<Box<dyn Forward>>> {
        let _ = graphs;
        Ok(None)
    }

    /// A forward of the serving shape that computes with the serving model, over `graphs`: the
    /// reference side of an update's paired forward that runs a step whole on both sides
    /// ([`Graphs::agreement`]), beside the candidate [`Runner::compared`] gives. `None` for a
    /// runner whose step chooses no token.
    ///
    /// # Errors
    ///
    /// What allocating the instance's own tensors fails with.
    fn reference(&self, graphs: Graphs) -> Result<Option<Box<dyn Forward>>> {
        let _ = graphs;
        Ok(None)
    }

    /// A forward of the serving shape that computes with the model of the shape a switch kept,
    /// over `graphs`: the reference side of a paired forward while a generation of another model
    /// is on trial, beside the candidate [`Runner::reference`] gives, the model that serves.
    /// `None` while no shape is kept.
    ///
    /// # Errors
    ///
    /// What allocating the instance's own tensors fails with.
    fn kept(&self, graphs: Graphs) -> Result<Option<Box<dyn Forward>>> {
        let _ = graphs;
        Ok(None)
    }

    /// Switches to the shape generation `number` prepared, whole: the runner serves it from its
    /// next step on, its graphs counting what the serving graphs counted
    /// ([`Graphs::take_over`]), and keeps the shape that served until the generation commits or
    /// rolls back. Returns whether it switched: `false` for a runner that prepared no shape.
    ///
    /// # Errors
    ///
    /// A shape prepared for another generation, or a device that cannot be waited for.
    fn switch_shape(&mut self, number: u64) -> Result<bool> {
        let _ = number;
        Ok(false)
    }

    /// Releases the shape the switch to generation `number` kept, once the device passed its
    /// last replay. Returns whether the runner kept one.
    ///
    /// # Errors
    ///
    /// A device that cannot be waited for.
    fn commit_shape(&mut self, number: u64) -> Result<bool> {
        let _ = number;
        Ok(false)
    }

    /// Gives back the shape of generation `number`: one prepared and never switched to is
    /// released, and after a switch to it the kept shape serves again from the next step on and
    /// the generation's is released. Returns whether the kept shape serves again.
    ///
    /// # Errors
    ///
    /// A device that cannot be waited for.
    fn rollback_shape(&mut self, number: u64) -> Result<bool> {
        let _ = number;
        Ok(false)
    }

    /// Chooses the smallest bucket that holds `batch`, fills the input tensors from the batch's
    /// columns, with every address of a request's memory taken from `tables`, and writes the
    /// host values the bucket's forward computes into the input buffer
    /// ([`Graphs::prepare_inputs`]).
    ///
    /// # Errors
    ///
    /// A batch no bucket holds, columns the runner refuses, or a position the tables hold no
    /// entry for, or a writable one for, where the batch writes.
    fn prepare_inputs(&mut self, batch: &Batch, tables: &BlockTables) -> Result<Bucket>;

    /// The tokens a step chose among `outputs`, a forward's outputs in the order this runner
    /// fixes ([`Forward::forward`]): what an update's two sides are judged by when a probe
    /// attaches to `Model::forward` (`crate::probes`). `None` for a runner whose step chooses
    /// no token.
    fn chosen(&self, outputs: &[Tensor]) -> Option<Tensor> {
        let _ = outputs;
        None
    }

    /// The most likely tokens at each position of a step among `outputs`, most likely first,
    /// `[positions, k]` U32, beside [`Runner::chosen`]'s: what a probe judging an update's two
    /// sides reads a near tie from. `None` for a runner whose step states none.
    fn candidates(&self, outputs: &[Tensor]) -> Option<Tensor> {
        let _ = outputs;
        None
    }

    /// As [`Runner::prepare_inputs`], for a shadow batch of the generation being prepared: the
    /// inputs of a paired forward ([`Graphs::shadow`]), which must write no state a serving
    /// request reads, so the runner redirects what the forward writes to scratch memory.
    ///
    /// # Errors
    ///
    /// The default refuses: a runner that states no scratch memory shadows nothing.
    fn prepare_shadow_inputs(&mut self, batch: &Batch, tables: &BlockTables) -> Result<Bucket> {
        let _ = (batch, tables);
        Err(crate::error::Error::Unsupported(
            "this runner prepares no inputs for a paired forward".to_owned(),
        ))
    }

    /// One step: prepare the inputs from `batch` and `tables`, run the bucket's graph, read the
    /// outputs. It returns once the device has completed the step.
    ///
    /// For a batch whose work [`Runner::start`] started, it is called once that work ended: it
    /// writes what host work produced into the memory `start` found the batch's blocks at, or
    /// reads the outputs of the step `start` launched, and reads nothing of `tables`, whose
    /// entries may have been taken away meanwhile.
    ///
    /// # Errors
    ///
    /// As [`Runner::prepare_inputs`], or the device's failure.
    fn execute(&mut self, batch: &Batch, tables: &BlockTables) -> Result<BatchOutput>;

    /// Starts the work of `batch`, a batch with rows, that runs on beyond this call, and returns
    /// whether it started any: host work on a thread that is not the worker's, whose reads of
    /// the rank's memory are found through `tables` and copied to the host before this returns,
    /// or a step issued on the device that this call does not wait for. `resume` is called once,
    /// from the thread that saw the work end, and the worker then calls [`Runner::execute`]
    /// with the same batch; it performs other jobs in between, the next batch's start
    /// included, so a device runner issues the next step behind this one on its stream.
    ///
    /// # Errors
    ///
    /// What refuses the batch; no work of it is left running then. The default starts none: the
    /// runner's [`Runner::execute`] does all of a batch's work.
    fn start(&mut self, batch: &Batch, tables: &BlockTables, resume: Waker) -> Result<bool> {
        let _ = (batch, tables, resume);
        Ok(false)
    }

    /// The runner's weights changed at their addresses: recompute what the runner or its model
    /// derived from them. It runs on the worker thread with nothing in flight.
    ///
    /// # Errors
    ///
    /// What recomputing a derived constant fails with.
    fn weights_changed(&mut self) -> Result<()> {
        Ok(())
    }

    /// The rank's device block tables changed at `changes` since the last call, in slot, class
    /// and position order: each states the run a position holds now, or none, and whether the
    /// run's units are new to their owner and must be reset before a forward reads them. Called
    /// on every runner of the rank before the forward of every batch and every shadow turn,
    /// with every change exactly once.
    ///
    /// # Errors
    ///
    /// What writing the device's table fails with; the batch then fails. The default keeps no
    /// device table and accepts every change.
    fn write_tables(&mut self, changes: &[Change]) -> Result<()> {
        let _ = changes;
        Ok(())
    }

    /// Whether the runner's memory holds `region`, by the number the buffer pool's response to
    /// `Open` gave it (module documentation). It is asked when copies start, once the rank's
    /// memory owners were told the numbers; a runner reaches some owners only through what
    /// issues its work, so it is asked mutably.
    ///
    /// The default maps none: a runner that holds no request memory is passed no copy.
    fn maps(&mut self, region: u8) -> bool {
        let _ = region;
        false
    }

    /// Issues `copies`, whose runs all lie in regions the runner maps ([`Runner::maps`]), on the
    /// rank's copy stream, each from its first run to its second, ahead of the batch the
    /// worker runs next, whose end covers them ([`Runner::wait_copies`]).
    ///
    /// # Errors
    ///
    /// When a copy cannot be issued. The worker then reports every one of `copies` failed
    /// (`Finish { ok: false }`) and still runs the batch, whose end covers whatever was issued.
    /// The default refuses every copy: a runner that maps no region is passed none.
    fn copy(&mut self, copies: &[BlockCopy]) -> Result<()> {
        match copies.first() {
            Some(copy) => Err(crate::error::Error::Unsupported(format!(
                "this runner holds no request memory to run the copies of request {}",
                copy.request.0
            ))),
            None => Ok(()),
        }
    }

    /// Returns once the device has completed every copy [`Runner::copy`] issued, also when
    /// another runner serves the batch the copies started with. The worker calls it on each
    /// runner it passed copies to once the batch's runner returned, and on every runner before
    /// a job that needs nothing in flight on the device.
    ///
    /// # Errors
    ///
    /// The device's failure; whether the copies ended is then unknown. The default waits for
    /// nothing: a runner that maps no region issues no copy.
    fn wait_copies(&mut self) -> Result<()> {
        Ok(())
    }
}

/// The forward instance of a runner whose work is the host's (`Runner::capturer`): it states no
/// bucket, so its capture thread is passed none.
pub struct HostForward {
    graphs: Graphs,
}

impl HostForward {
    /// The instance over `graphs`.
    pub const fn new(graphs: Graphs) -> Self {
        Self { graphs }
    }
}

impl Forward for HostForward {
    fn buckets(&self) -> Vec<Bucket> {
        Vec::new()
    }

    fn forward(&self, bucket: &Bucket) -> Result<Vec<Tensor>> {
        Err(crate::error::Error::Unsupported(format!(
            "bucket {bucket} is a host call's, which has no forward"
        )))
    }

    fn idle_inputs(&self, bucket: &Bucket, _columns: &mut [u8]) -> Result<()> {
        Err(crate::error::Error::Unsupported(format!(
            "bucket {bucket} is a host call's, which has no input tensors"
        )))
    }

    fn graphs(&self) -> &Graphs {
        &self.graphs
    }
}

/// The device memory of `bytes` bytes a forward instance over `graphs` (`Runner::capturer`)
/// writes at fixed addresses beside its graphs' region, where its runner's forward writes
/// `shared`: `shared` itself for an instance beside the runner's graphs, whose captures replay in
/// the runner's place, and zeroed memory of its own for a rehearsal's, so a rehearsal writes
/// nothing a serving forward reads. `None` for a runner that holds none.
///
/// # Errors
///
/// When the rehearsal's memory cannot be allocated or zeroed.
pub(crate) fn instance_memory(
    graphs: &Graphs,
    shared: Option<&std::sync::Arc<crate::memory::allocation::Storage>>,
    bytes: u64,
) -> Result<Option<std::sync::Arc<crate::memory::allocation::Storage>>> {
    let (Some(shared), Some(stream)) = (shared, graphs.stream()) else {
        return Ok(shared.cloned());
    };
    if !graphs.rehearses() {
        return Ok(Some(std::sync::Arc::clone(shared)));
    }

    let length = usize::try_from(bytes).map_err(|_| {
        crate::error::Error::Invalid("a rehearsal's buffers exceed memory".to_owned())
    })?;
    let storage = crate::memory::allocation::Storage::linear(stream.device(), length)?;
    // SAFETY: the range is the whole allocation, which the instance keeps for as long as it
    // computes over it.
    unsafe { platform::memset_d8(storage.address(), 0, length, stream) }?;
    Ok(Some(storage))
}

/// A copy of device bytes: from an address, to an address, and how many bytes.
pub(crate) type DeviceCopy = (u64, u64, u64);

/// A call's output before anything is known of it: performed, with no token and the default
/// state.
pub(crate) fn performed() -> CallOutput {
    CallOutput {
        status: CallStatus::Ok,
        error_code: None,
        error_message: None,
        tokens: Vec::new(),
        step_index: 0,
        cache_computed_len: 0,
        cache_visible_len: 0,
        token_logprobs: Vec::new(),
        prompt_logprobs: Vec::new(),
        media_output: None,
        draft_token_ids: Vec::new(),
    }
}

/// The output of a call whose request's inputs this rank refused, saying why.
pub(crate) fn refused(message: String) -> CallOutput {
    CallOutput {
        status: CallStatus::Error,
        error_code: Some(ErrorCode::InputError),
        error_message: Some(message),
        ..performed()
    }
}

/// The bytes of one element of `dtype`.
///
/// # Errors
///
/// [`crate::error::Error::Invalid`] for an element type with no whole-byte layout.
pub(crate) fn element_bytes(dtype: tensor::DType) -> Result<u64> {
    ops::abi::bytes(dtype).ok_or_else(|| {
        crate::error::Error::Invalid(format!(
            "{} has no whole-byte element",
            ops::abi::name(dtype)
        ))
    })
}

/// The address of `tensor`'s first element: a device address, or for a meta tensor the address
/// it was made at, which nothing reads.
pub(crate) fn address(tensor: &Tensor) -> Result<u64> {
    Ok(ops::operand(tensor)?.ptr.address())
}

/// Issues `copies` on `stream`, behind the work issued on it before; with no stream, for a
/// runner whose memory holds no device, nothing is issued.
///
/// # Safety
///
/// Every range lies in device memory its owner keeps mapped until the stream has passed the
/// copies, and nothing but these copies writes the destinations meanwhile.
pub(crate) unsafe fn issue(copies: &[DeviceCopy], stream: Option<&Stream>) -> Result<()> {
    let Some(stream) = stream else {
        return Ok(());
    };

    for &(from, to, bytes) in copies {
        let bytes = usize::try_from(bytes)
            .map_err(|_| crate::error::Error::Resource("a copy exceeds the address space"))?;

        // SAFETY: forwarded from the caller.
        unsafe { platform::memcpy_async(to, from, bytes, stream) }?;
    }
    Ok(())
}

/// Waits for everything issued on `stream`, a media runner's: its forwards, the copies of their
/// outputs and the copies that started with its batch. With no stream nothing was issued.
pub(crate) fn settle(stream: Option<&Stream>) -> Result<()> {
    match stream {
        Some(stream) => Ok(stream.synchronize()?),
        None => Ok(()),
    }
}
