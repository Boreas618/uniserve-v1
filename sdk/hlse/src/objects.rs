//! The base's objects as `#[interface]` traits.
//!
//! Every base object a package reaches across the module boundary (`Checkpoint`, `Tensor`,
//! `Device`, `Module`, `RunnerHost`, `Graph`, `Queue`, `RequestStore`, `AllocatorHost`, `Stats`,
//! `Series`, `SpanStore`, `HandlerHost`, `Log`, `Clock`, `Connection`, `Observation`) is declared
//! here as an ordinary `#[interface]` trait. The macro generates both sides:
//!
//! - On the package side, `Proxy<dyn Trait>` encodes arguments and calls the single `object`
//!   boundary import with the receiver handle.
//! - On the base side, `Interface::ACCESS` records `&self` as `Access::Read` and `&mut self` as
//!   `Access::Write`, and `Interface::dispatch` decodes arguments and calls the native registered
//!   implementation only after `hlse_core::Handles` verifies handle existence, interface type,
//!   and access rights.

use crate::Result;
use crate::abi::{Argument, Part};
use crate::boundary::{
    Acceptance, Arena, ChatOptions, Event, Layout, Media, Page, Properties, Trial,
};
use crate::interface;
use crate::mesh::{DeviceMesh, Split};

/// A checkpoint lent to `Model::open`.
#[interface(name = "Checkpoint")]
pub trait CheckpointObject: Send {
    fn file(&self, name: &str) -> Result<Vec<u8>>;
    fn holds(&self, name: &str) -> Result<bool>;
    /// The tensor `name`, whole or the part `split` of axis `axis`, read in element type
    /// `dtype` (a floating tensor stored in another floating type converted, any other read as
    /// stored) and laid out as `layout` states.
    fn tensor(&self, name: &str, axis: u32, split: Split, dtype: u32, layout: Layout)
    -> Result<u32>;
    /// The entries `parts` names, concatenated along their first axis and viewed with the
    /// extents `shape`, read in element type `dtype` and laid out as `layout` states.
    fn select(&self, parts: &[Part], shape: &[u64], dtype: u32, layout: Layout) -> Result<u32>;
    /// This rank's place in the model's block `block`, as the deployment places it.
    fn mesh(&self, block: &str) -> Result<DeviceMesh>;
    /// The deployment's weight load format (`load_format`, such as `"safetensors"` or `"dummy"`).
    fn format(&self) -> String;
    /// Maximum speculative draft tokens configured for the deployment (`0` when disabled).
    fn drafts(&self) -> u32;
    /// How the deployment's verifications accept drafts (`speculative_config`): the rule, how
    /// the drafter drafts, and the synthetic rule's rates.
    fn acceptance(&self) -> Acceptance;
    /// How the deployment renders and parses chat requests (`chat_config`): lent to a
    /// processor's checkpoint alone.
    fn chat(&self) -> Result<ChatOptions>;
}

/// A tensor handle in the instance's handle table.
///
/// Read-only methods (`&self`) require `Access::Read`; mutating methods (`&mut self`) require
/// `Access::Write`, so weights, `past` contexts, and published `open` tensors cannot be written.
#[interface(name = "Tensor")]
pub trait TensorObject: Send {
    fn shape(&self) -> Result<Vec<u64>>;
    fn dtype(&self) -> Result<u32>;
    fn reshape(&self, shape: &[u64]) -> Result<u32>;
    fn narrow(&self, axis: u32, start: u64, len: u64) -> Result<u32>;
    fn release(&self);
    fn copy_from(&mut self, from: u32) -> Result<()>;
    fn all_reduce(&mut self, axis: u32) -> Result<()>;
    fn all_gather_into(&mut self, axis: u32, send: u32) -> Result<()>;
    fn all_to_all_into(&mut self, axis: u32, send: u32) -> Result<()>;
    fn start_all_to_all_into(&mut self, axis: u32, send: u32) -> Result<u32>;
    fn start_gather_rows(&mut self, axis: u32, own: u64, first: u64, count: u64) -> Result<u32>;
    fn broadcast(&self, axis: u32, root: u32) -> Result<u32>;
    /// The field `name` of layer `layer` of the overwritten context whose present half this
    /// is: its eight lent tensors (`context::Field`), and its page and span.
    fn context_field(&mut self, layer: u64, name: &str) -> Result<(Vec<u32>, Vec<u64>)>;
    /// Element strides along each axis of this tensor view.
    fn strides(&self) -> Result<Vec<u64>>;
    /// Element offset into the underlying storage where this tensor view starts.
    fn offset(&self) -> Result<u64>;
    /// A derived view swapping `first` and `second`.
    fn transpose(&self, first: u32, second: u32) -> Result<u32>;
    /// A derived view reordering axes according to `dims`.
    fn permute(&self, dims: &[u32]) -> Result<u32>;
    /// A derived view broadcast to `shape` (stride 0 on expanded axes).
    fn broadcast_as(&self, shape: &[u64]) -> Result<u32>;
    /// A derived view reinterpreting bytes as element type `dtype`.
    fn view_as(&self, dtype: u32) -> Result<u32>;
    /// Raw little-endian element bytes of a host-resident tensor.
    fn read_bytes(&self) -> Result<Vec<u8>>;
    /// The field `name` of layer `layer` of the appended context whose present half this is:
    /// its ten lent tensors (`context::Pages`), and the positions one block holds and the
    /// step's span.
    fn context_pages(&mut self, layer: u64, name: &str) -> Result<(Vec<u32>, Vec<u64>)>;
    /// Dispatches this tensor's rows, `[tokens, hidden]`, with their routes `ids` and `weights`
    /// (`[tokens, top]` U32 slots and F32 weights) along axis `axis`, and returns the rows the
    /// rank received (`collective::Dispatched`): its rows, ids, weights and live count lent
    /// read-only, and the sums its experts write, lent writable.
    fn dispatch(&self, axis: u32, ids: u32, weights: u32) -> Result<Vec<u32>>;
    /// Combines into this tensor, `[tokens, hidden]`, written whole, the sums every rank of axis
    /// `axis` computed of this rank's rows, which they wrote into the `sums` of their dispatch.
    fn combine_into(&mut self, axis: u32, sums: u32) -> Result<()>;
    /// The declared fields of the content-keyed context whose present half this is:
    /// each `(name, tensor_handle)` lent writable on write calls or read-only on read calls.
    fn context_content(&mut self) -> Result<Vec<(String, u32)>>;
}

/// A rank's device capability: allocating tensors, compiling kernel modules, declaring routed
/// blocks, querying step metadata handles, and waiting on asynchronous collectives. Held only by
/// rank/model instances.
#[interface(name = "Device")]
pub trait DeviceObject: Send {
    fn tensor_temporary(&mut self, shape: &[u64], dtype: u32) -> Result<u32>;
    fn tensor_new(&mut self, shape: &[u64], dtype: u32) -> Result<u32>;
    fn tensor_host(&mut self, shape: &[u64], dtype: u32, bytes: &[u8]) -> Result<u32>;
    fn compile_module(&mut self, source: &[u8]) -> Result<u32>;
    /// Declares the routed block `block` (`experts` experts, `top` taken by each token, each
    /// `intermediate` columns wide on this rank, over token rows `hidden` elements wide) and
    /// returns the experts its slots hold on this rank's window, in slot order: the
    /// deployment's expert order of the block, or none for the checkpoint's own.
    fn routed(
        &mut self,
        block: &str,
        experts: u32,
        top: u32,
        intermediate: u32,
        hidden: u32,
    ) -> Result<Vec<u32>>;
    fn wait(&mut self, axis: u32, work: u32) -> Result<()>;
    /// The properties of the rank's GPU (`compute::Properties`), the same under the meta device
    /// as under the GPU itself.
    fn properties(&self) -> Result<Properties>;
    /// The step's `[1]` u32 count of the leading token rows that hold a token, lent read-only;
    /// handle 0 where every row holds one.
    fn live_rows(&mut self) -> Result<u32>;
    /// The `[experts]` I64 counters of routed block `block`'s expert load the step lends,
    /// writable; handle 0 where the step counts none.
    fn expert_load(&mut self, block: &str) -> Result<u32>;
    /// The symmetric buffer `name` of the ranks of axis `axis` (`collective::symmetric`),
    /// reserved with `bytes` of every rank's memory filled as the fill of code `(width, bits)`
    /// (`collective::Fill::code`) states and `local_bytes` of the rank's own memory, zeroed: its
    /// unicast and multicast views, every rank's unicast memory rank by rank, and the rank's own
    /// memory, lent writable, with this rank's place `(rank, ranks)`; `None` when the axis's
    /// communicator has no symmetric buffers.
    fn symmetric(
        &mut self,
        axis: u32,
        name: &str,
        bytes: u64,
        local_bytes: u64,
        width: u32,
        bits: u32,
    ) -> Result<Option<(Vec<u32>, u64, u64)>>;
    /// The step's sampling record (`sampling::Sampling`), each tensor lent for the step, in the
    /// record's field order, handle 0 for a field the step lends none of; `None` where the step
    /// lends no record.
    fn sampling(&mut self) -> Result<Option<Vec<u32>>>;
    /// Declares that the model's layers read the `width` token ids before each row, positions
    /// before a sequence's start holding `fill`, and returns the step's token history, `[tokens,
    /// width]` U32, the oldest id first, lent read-only. The base keeps each request's ids for
    /// the history the model's forward over extents declares (`Model::state`'s trace).
    fn token_history(&mut self, width: u32, fill: u32) -> Result<u32>;
    /// A host tensor F32 of each of `shapes`, holding in turn the normal draws of one generator
    /// seeded with `seed` (`noise::Mt19937::normal`, PyTorch's CPU generator): each draw
    /// continues the stream the previous one left. Drawn by the base.
    fn tensor_normal(&mut self, shapes: &[Vec<u64>], seed: u64) -> Result<Vec<u32>>;
    /// Orders the forward after the launch `Module::start` returned `started` for
    /// (`compute::Started::wait`): what it wrote is readable from here on.
    fn finish(&mut self, started: u32) -> Result<()>;
    /// The ranks the symmetric buffers of axis `axis` span (`collective::symmetric_ranks`),
    /// without reserving any; `None` when the axis's communicator has none, as `symmetric`
    /// would answer under the same forward.
    fn symmetric_ranks(&self, axis: u32) -> Result<Option<u64>>;
    /// Whether the forward loads modules on a device (`compute::loads_modules`): a launching
    /// forward's and a planning walk's, whose module calls reach the device's modules; not a
    /// forward over extents alone (a profile's, a meta model's), which loads none.
    fn loads_modules(&self) -> Result<bool>;
}

/// A compiled kernel module (`compute::module`), launched over tensor handles.
#[interface(name = "Module")]
pub trait ModuleObject: Send {
    fn launch(&self, grid: [u64; 3], arguments: &[Argument]) -> Result<()>;
    /// Launches the module as a collective of the ranks of axis `axis`: every rank launches it
    /// in the same order, and the base issues it where it issues the axis's collectives.
    fn launch_along(&self, axis: u32, grid: [u64; 3], arguments: &[Argument]) -> Result<()>;
    /// Starts the module beside the forward, which goes on at once (`compute::start`), and
    /// returns what `Device::finish` is given to order the forward after it.
    fn start(&self, grid: [u64; 3], arguments: &[Argument]) -> Result<u32>;
    /// Starts the module beside the forward as a collective of the ranks of axis `axis`
    /// (`collective::start`): issued where the base issues the axis's collectives, and not at all
    /// where it issues none. Returns what `Device::finish` is given, as `start` does.
    fn start_along(&self, axis: u32, grid: [u64; 3], arguments: &[Argument]) -> Result<u32>;
    /// The bytes of device workspace a launch of the module's native call over `arguments`
    /// takes, which its plan entry states for the call's shape (`compute::plan`); zero for a
    /// module that exports none. Runs nothing on the device.
    fn plan(&self, arguments: &[Argument]) -> Result<u64>;
}

/// The runner backend: capturing prepared shapes into graphs, executing steps, and exposing
/// runner sizing options.
#[interface(name = "RunnerHost")]
pub trait RunnerHostObject: Send {
    fn capture(&mut self, bucket: &[u8]) -> Result<u32>;
    fn execute(&mut self, call: &[u8], batch: u32) -> Result<()>;
    fn options(&self) -> Vec<u8>;
}

/// A captured graph (`compute::capture`), replayed on a batch.
#[interface(name = "Graph")]
pub trait GraphObject: Send {
    fn replay(&self, batch: u32) -> Result<()>;
}

/// The scheduling queue's read-only view of serving options and prefix cache hits.
#[interface(name = "Queue")]
pub trait QueueObject: Send {
    fn options(&self) -> Vec<u8>;
    fn group_hit(&self, group: u32, request: u64) -> u32;
}

/// Request record fields, named outputs, handler extras and the record of a media request, read
/// by schedules, models, and probes.
#[interface(name = "RequestStore")]
pub trait RequestStoreObject: Send {
    fn field(&self, request: u64, field: u32) -> u64;
    fn output(&self, request: u64, name: &str) -> Vec<f32>;
    fn extra(&self, request: u64, name: &str) -> Option<String>;
    /// The record of the media request `request` (`Request::media`); `None` for a token
    /// request, and from a store that holds no media request (the default).
    fn media(&self, request: u64) -> Option<Media> {
        let _ = request;
        None
    }
}

/// The arenas of the host and the pages the base holds in each, read by an allocator
/// (`allocator::arenas`, `allocator::held`).
#[interface(name = "AllocatorHost")]
pub trait AllocatorHostObject: Send {
    fn arenas(&self) -> Vec<Arena>;
    /// The pages the base holds in arena `arena` that start at byte `from` or later, by offset: the
    /// first [`crate::allocator::FETCH_MAX_PAGES`] of them, none once none is left. Each batch is
    /// input the calling instance processes, so a host that serves it from a call replenishes the
    /// call's budget for the pages it delivers there the first time (`registry::replenish_budget`).
    fn held(&self, arena: u32, from: u64) -> Vec<Page>;
}

/// Time-series lookup and metric recording for schedules, controllers, and probes.
#[interface(name = "Stats")]
pub trait StatsObject: Send {
    fn series(&mut self, name: &str) -> u32;
    fn metric(&mut self, kind: u32, message: &[u8], value: f64);
}

/// One time series handle returned by [`StatsObject::series`].
#[interface(name = "Series")]
pub trait SeriesObject: Send {
    fn quantile(&self, window_ns: u64, quantile: f64) -> f64;
    fn rate(&self, window_ns: u64) -> f64;
    fn sum(&self, window_ns: u64) -> f64;
    fn max(&self, window_ns: u64) -> f64;
    fn count(&self, window_ns: u64) -> u64;
}

/// Active update trial context and lifecycle events read by controllers (`controller::trial()`,
/// `controller::events()`).
#[interface(name = "ControllerHost")]
pub trait ControllerHostObject: Send {
    fn trial(&self) -> Option<Trial>;
    fn events(&self) -> Vec<Event>;
}

/// The span currently closing during `Probe::on_close`.
#[interface(name = "SpanStore")]
pub trait SpanStoreObject: Send {
    fn field(&self, span: u64, field: u32) -> Vec<u8>;
}

/// Served model names, video capabilities, and checkpoint generation defaults read by API handlers.
#[interface(name = "HandlerHost")]
pub trait HandlerHostObject: Send {
    fn models(&self) -> Vec<String>;
    fn capabilities(&self) -> Vec<u8>;
    fn generation_config(&self) -> Vec<u8>;
}

/// Structured logging sink.
#[interface(name = "Log")]
pub trait LogObject: Send {
    fn log(&mut self, level: u32, message: &str);
}

/// The base's clock.
#[interface(name = "Clock")]
pub trait ClockObject: Send {
    fn now(&self) -> u64;
}

/// Connection handle backed by the daemon's `Connections` OS socket backend: used by protocol
/// packages (etcd, OTLP collector, Dynamo response streams, ZMQ PUB/SUB and replay sockets)
/// without linking networking stacks into the base. A handle names a connection (dialed, or
/// accepted from a listener) or a listener.
#[interface(name = "Connection")]
pub trait ConnectionObject: Send {
    /// Opens an outbound TCP/Unix connection to `address` and returns its handle.
    fn connect(&mut self, address: &str) -> Result<u32>;
    /// Appends outbound bytes to this connection's send buffer.
    fn write(&mut self, bytes: &[u8]) -> Result<()>;
    /// Reads up to `max_bytes` currently buffered inbound bytes from this connection.
    fn read(&mut self, max_bytes: u32) -> Result<Vec<u8>>;
    /// Closes this connection, or releases this listener.
    fn close(&mut self) -> Result<()>;
    /// Listens on `address` (`<host>:<port>`) on the leader's node and returns the listener's
    /// handle.
    fn listen(&mut self, address: &str) -> Result<u32>;
    /// Takes one connection waiting on this listener, without waiting: its handle, or `None`
    /// when none waits.
    fn accept(&mut self) -> Result<Option<u32>>;
}

/// Read-only access to the daemon's two observation tables (`stats` and `events`), serialized as
/// JSON rows for protocol packages (`sql-query`, `telemetry`, `dynamo`).
#[interface(name = "Observation")]
pub trait ObservationObject: Send {
    /// Returns a JSON snapshot of the series the deployment exports at `/metrics`, filtered by
    /// metric `names` (empty means all), in the schema of the `stats` rows; the base reads them
    /// from the daemon for the call. The `stats` table itself is read through cursors
    /// ([`Self::fetch_stats`]).
    fn stats_snapshot(&self, names: &[String]) -> Result<Vec<u8>>;
    /// Returns the next rows of the `stats` cursor `cursor` as a JSON array, an empty one once the
    /// cursor read every row. The first fetch of a cursor number within a request declares it
    /// over the metrics `names` (every metric when empty); a later fetch of it reads on, its
    /// `names` ignored. Each fetch is a message of rows at most, each series' rows read at one
    /// instant, so a table of any size is read whole.
    fn fetch_stats(&self, cursor: u32, names: &[String]) -> Result<Vec<u8>>;
    /// Returns the next rows of the `events` cursor `cursor` as a JSON array, an empty one once
    /// the cursor read every row: as [`Self::fetch_stats`], its first fetch declaring it over the
    /// event `kinds` (every kind when empty), the events appended up to then and the spans the
    /// deployment's processes hold then.
    fn fetch_events(&self, cursor: u32, kinds: &[String]) -> Result<Vec<u8>>;
    /// Returns a JSON snapshot of `events` rows filtered by `kinds` (empty means all), after
    /// `after_id`, capped at `limit`: the rows the request was handed, which on an admin request
    /// are none (it fetches them, [`Self::fetch_events`]).
    fn events_snapshot(&self, kinds: &[String], after_id: u64, limit: u32) -> Result<Vec<u8>>;
}

/// The checkpoint tokenizer's vocabulary, a service the base lends request processors that frame
/// and tokenize prompts of their own (`Processor::process`).
#[interface(name = "Vocabulary")]
pub trait VocabularyObject: Send {
    /// The token identifier whose text is exactly `token`, if present in the vocabulary.
    fn token_id(&self, token: &str) -> Option<u32>;
    /// Encodes `text` into token identifiers without adding special tokens.
    fn encode(&self, text: &str) -> Result<Vec<u32>>;
}

/// Model-agnostic media container decoding, probing, resizing, encoding, and MP4 muxing lent by
/// the base (`backends/media`) to host-side packages (`Processor` and `Handler`).
#[interface(name = "Media")]
pub trait MediaObject: Send {
    /// Decodes an image container (EXIF orientation applied) into `(width, height, rgb24)`.
    fn decode_image(&self, bytes: &[u8]) -> Result<(u32, u32, Vec<u8>)>;
    /// Probes an `"image"`, `"video"`, or `"audio"` container and returns JSON metadata bytes.
    /// An image's are `{"kind": "image", "width", "height"}`, its displayed size (EXIF
    /// orientation applied), the size [`Self::decode_image`] decodes it to; an image the base
    /// would not decode (an unread format, more pixels than its decoder reads) is refused here.
    fn probe(&self, kind: &str, bytes: &[u8]) -> Result<Vec<u8>>;
    /// Resizes `rgb` (`src = (w, h)`) with LANCZOS to `resized = (w, h)` and keeps
    /// `crop = (left, top, width, height)`.
    fn resize_image(
        &self,
        rgb: &[u8],
        src: (u32, u32),
        resized: (u32, u32),
        crop: (u32, u32, u32, u32),
    ) -> Result<Vec<u8>>;
    /// Decodes a video container to RGB24 frames at `fps` scaled to `(width, height)`, keeping
    /// `frames` frames from `start_frame`.
    fn decode_video(
        &self,
        bytes: &[u8],
        fps: u32,
        width: u32,
        height: u32,
        start_frame: u32,
        frames: u32,
    ) -> Result<Vec<u8>>;
    /// Decodes an audio container to planar F32 stereo resampled from `native_rate` to
    /// `target_rate` Hz (`samples` per channel).
    fn decode_audio(
        &self,
        bytes: &[u8],
        native_rate: u32,
        target_rate: u32,
        start_sample: u64,
        source_samples: u64,
        samples: u64,
    ) -> Result<Vec<u8>>;
    /// Encodes RGB24 frames (`[frames, height, width, 3]`) at `fps` into an H.264 MP4 unit.
    fn encode_video(
        &self,
        rgb: &[u8],
        width: u32,
        height: u32,
        frames: u32,
        fps: u32,
    ) -> Result<Vec<u8>>;
    /// Encodes interleaved stereo S16LE PCM samples at `sample_rate` into an AAC MP4 track.
    fn encode_audio(&self, pcm: &[u8], sample_rate: u32) -> Result<Vec<u8>>;
    /// Muxes encoded H.264 video units and an AAC audio track into one MP4 container.
    fn mux_mp4(
        &self,
        units: &[Vec<u8>],
        audio: &[u8],
        frame_rate: u32,
        audio_rate: u32,
    ) -> Result<Vec<u8>>;
}
