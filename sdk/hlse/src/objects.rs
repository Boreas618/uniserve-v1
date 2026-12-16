//! The base's objects as nine `#[interface]` Host APIs.
//!
//! Every base object a package reaches across the module boundary belongs to one of nine classic
//! host capability interfaces (`Checkpoint`, `Device`, `Tensor`, `Module`, `Runner`, `Scheduler`,
//! `Metrics`, `Io`, `Media`). The `#[interface]` macro generates both sides:
//!
//! - On the package side, `Proxy<dyn Trait>` encodes arguments and calls the single `object`
//!   boundary import with the receiver handle.
//! - On the base side, `Interface::ACCESS` records `&self` as `Access::Read` and `&mut self` as
//!   `Access::Write`, and `Interface::dispatch` decodes arguments and calls the native registered
//!   implementation only after `hlse_core::Handles` verifies handle existence, interface type,
//!   and access rights.

use crate::abi::{Argument, Part};
use crate::boundary::{
    Acceptance, Arena, ChatOptions, Event, Layout, Media as MediaRecord, Page, Properties, Trial,
};
use crate::interface;
use crate::mesh::{DeviceMesh, Split};
use crate::{Error, Result};

/// Checkpoint files, weights, vocabulary, and served model metadata lent to models, processors,
/// and API handlers (`Checkpoint` host API).
#[interface]
pub trait Checkpoint: Send {
    /// Reads file `name` from the checkpoint directory (for example `config.json`).
    fn file(&self, name: &str) -> Result<Vec<u8>> {
        let _ = name;
        Err(Error::new("this checkpoint serves no files"))
    }

    /// Whether the checkpoint stores a tensor named `name`.
    fn holds(&self, name: &str) -> Result<bool> {
        let _ = name;
        Ok(false)
    }

    /// The tensor `name`, whole or the part `split` of axis `axis`, read in element type
    /// `dtype` (a floating tensor stored in another floating type converted, any other read as
    /// stored) and laid out as `layout` states.
    fn tensor(
        &self,
        name: &str,
        axis: u32,
        split: Split,
        dtype: u32,
        layout: Layout,
    ) -> Result<u32> {
        let _ = (name, axis, split, dtype, layout);
        Err(Error::new("this checkpoint serves no tensors"))
    }

    /// The entries `parts` names, concatenated along their first axis and viewed with the
    /// extents `shape`, read in element type `dtype` and laid out as `layout` states.
    fn select(&self, parts: &[Part], shape: &[u64], dtype: u32, layout: Layout) -> Result<u32> {
        let _ = (parts, shape, dtype, layout);
        Err(Error::new("this checkpoint serves no tensor selections"))
    }

    /// This rank's place in the model's block `block`, as the deployment places it.
    fn mesh(&self, block: &str) -> Result<DeviceMesh> {
        let _ = block;
        Err(Error::new("this checkpoint serves no device mesh"))
    }

    /// The deployment's weight load format (`load_format`, such as `"safetensors"` or `"dummy"`).
    fn format(&self) -> String {
        String::new()
    }

    /// Maximum speculative draft tokens configured for the deployment (`0` when disabled).
    fn drafts(&self) -> u32 {
        0
    }

    /// How the deployment's verifications accept drafts (`speculative_config`): the rule, how
    /// the drafter drafts, and the synthetic rule's rates.
    fn acceptance(&self) -> Acceptance {
        Acceptance::default()
    }

    /// How the deployment renders and parses chat requests (`chat_config`): lent to a
    /// processor's checkpoint alone.
    fn chat(&self) -> Result<ChatOptions> {
        Err(Error::new("this checkpoint serves no chat options"))
    }

    /// The token identifier whose text is exactly `token` in the checkpoint tokenizer's
    /// vocabulary, if present.
    fn token_id(&self, token: &str) -> Option<u32> {
        let _ = token;
        None
    }

    /// Encodes `text` into token identifiers without adding special tokens.
    fn encode(&self, text: &str) -> Result<Vec<u32>> {
        let _ = text;
        Err(Error::new("this checkpoint serves no vocabulary"))
    }

    /// The names a request may name the served model by, the served model name first.
    fn models(&self) -> Vec<String> {
        Vec::new()
    }

    /// What the base serves a video model with, as JSON; empty for any other model.
    fn capabilities(&self) -> Vec<u8> {
        Vec::new()
    }

    /// The checkpoint's `generation_config.json` bytes, or empty when absent.
    fn generation_config(&self) -> Vec<u8> {
        Vec::new()
    }

    /// As [`Self::tensor`], marking the read-only weight eligible for zero-copy device-mapped host
    /// residency when the deployment enables `load_config.host_mapped_weights`.
    fn tensor_host_mapped(
        &self,
        name: &str,
        axis: u32,
        split: Split,
        dtype: u32,
        layout: Layout,
    ) -> Result<u32> {
        self.tensor(name, axis, split, dtype, layout)
    }

    /// As [`Self::select`], marking the read-only weight eligible for zero-copy device-mapped host
    /// residency when the deployment enables `load_config.host_mapped_weights`.
    fn select_host_mapped(
        &self,
        parts: &[Part],
        shape: &[u64],
        dtype: u32,
        layout: Layout,
    ) -> Result<u32> {
        self.select(parts, shape, dtype, layout)
    }
}

/// A rank's device capability: allocating tensors, compiling kernel modules, declaring routed
/// blocks, querying step metadata handles, and waiting on asynchronous collectives. Held only by
/// rank/model instances (`Device` host API).
#[interface]
pub trait Device: Send {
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
    /// Rank-uniform step token capacity class of the active expert-parallel union
    /// (`compute::expert_capacity`), or `None` outside an expert-union forward.
    fn expert_capacity(&self) -> Result<Option<u64>>;
}

/// A tensor handle in the instance's handle table (`Tensor` host API).
///
/// Read-only methods (`&self`) require `Access::Read`; mutating methods (`&mut self`) require
/// `Access::Write`, so weights, `past` contexts, and published `open` tensors cannot be written.
#[interface]
pub trait Tensor: Send {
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
    /// Dispatches block-scaled FP8 rows (`self`: `[tokens, hidden]` FP8) together with their
    /// `[tokens, hidden / 32]` E8M0 block scales, route `ids`, and route `weights` along axis
    /// `axis`, with expert partial sums in `sum_dtype` (`hlse::abi::dtype_code`). Returns six
    /// handles: received FP8 codes, received E8M0 scales, ids, weights, live count (read-only),
    /// and writable partial sums.
    fn dispatch_quantized(
        &self,
        axis: u32,
        scales: u32,
        ids: u32,
        weights: u32,
        sum_dtype: u32,
    ) -> Result<Vec<u32>>;
}

/// A compiled kernel module (`compute::module`), launched over tensor handles (`Module` host API).
#[interface]
pub trait Module: Send {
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
    /// The device state the module's native calls keep from one launch to the next
    /// (`compute::state`): the handle of a `[bytes]` U8 tensor over the zeroed block the runner
    /// computing the forward holds, lent writable, or 0 where the forward has none (a forward
    /// over extents alone, a planning walk, a runner whose calls state none).
    fn state(&self) -> Result<u32>;
}

/// Step execution and captured-graph replay (`Runner` host API).
///
/// The startup service handle holds `Access::Write` (`capture`, `execute`, `options`), while each
/// captured graph handle returned by [`Self::capture`] is lent with `Access::Read` (`replay`).
#[interface]
pub trait Runner: Send {
    fn capture(&mut self, bucket: &[u8]) -> Result<u32>;
    fn execute(&mut self, call: &[u8], batch: u32) -> Result<()>;
    fn options(&self) -> Vec<u8>;
    fn replay(&self, batch: u32) -> Result<()>;
}

/// Read-only scheduling, request, allocator, and controller host context (`Scheduler` host API).
///
/// Every method requires `Access::Read`. Each host role implements only the subset relevant to
/// its packages; omitted methods return empty defaults.
#[interface]
pub trait Scheduler: Send {
    /// Encoded serving options read by schedules (`schedule::options`).
    fn options(&self) -> Vec<u8> {
        Vec::new()
    }

    /// How many leading positions `request` reads next `group` already holds in its prefix cache.
    fn group_hit(&self, group: u32, request: u64) -> u32 {
        let _ = (group, request);
        0
    }

    /// Scalar field `field` of `request` (`base::RequestField` ordinals).
    fn request_field(&self, request: u64, field: u32) -> u64 {
        let _ = (request, field);
        0
    }

    /// Named output vector `name` produced by `request`'s last step.
    fn request_output(&self, request: u64, name: &str) -> Vec<f32> {
        let _ = (request, name);
        Vec::new()
    }

    /// Handler-attached extra string `name` of `request`.
    fn request_extra(&self, request: u64, name: &str) -> Option<String> {
        let _ = (request, name);
        None
    }

    /// Media request record of `request`; `None` for token requests.
    fn request_media(&self, request: u64) -> Option<MediaRecord> {
        let _ = request;
        None
    }

    /// Every storage arena of the host, by arena index (`allocator::arenas`).
    fn arenas(&self) -> Vec<Arena> {
        Vec::new()
    }

    /// Next batch of held pages in `arena` starting at byte `from` or later (`allocator::held`).
    fn held(&self, arena: u32, from: u64) -> Vec<Page> {
        let _ = (arena, from);
        Vec::new()
    }

    /// Active update trial context read by controllers (`controller::trial`).
    fn trial(&self) -> Option<Trial> {
        None
    }

    /// Lifecycle events lent to controllers (`controller::events`).
    fn events(&self) -> Vec<Event> {
        Vec::new()
    }
}

/// Metrics, time series, structured logging, clock, probe spans, and observation tables
/// (`Metrics` host API).
///
/// The startup service handle holds `Access::Write` (`series`, `metric`, `log`, plus all read
/// methods), while handles returned by [`Self::series`] are lent with `Access::Read` (`quantile`,
/// `rate`, `sum`, `max`, `count`).
#[interface]
pub trait Metrics: Send {
    /// Opens a read-only series handle for metric `name`.
    fn series(&mut self, name: &str) -> u32 {
        let _ = name;
        0
    }

    /// Records `value` for the metric encoded in `message` with instrument `kind`.
    fn metric(&mut self, kind: u32, message: &[u8], value: f64) {
        let _ = (kind, message, value);
    }

    /// Quantile over the last `window_ns` nanoseconds of a series handle.
    fn quantile(&self, window_ns: u64, quantile: f64) -> f64 {
        let _ = (window_ns, quantile);
        f64::NAN
    }

    /// Increase per second over the last `window_ns` nanoseconds of a series handle.
    fn rate(&self, window_ns: u64) -> f64 {
        let _ = window_ns;
        f64::NAN
    }

    /// Sum over the last `window_ns` nanoseconds of a series handle.
    fn sum(&self, window_ns: u64) -> f64 {
        let _ = window_ns;
        0.0
    }

    /// Maximum over the last `window_ns` nanoseconds of a series handle.
    fn max(&self, window_ns: u64) -> f64 {
        let _ = window_ns;
        f64::NAN
    }

    /// Observation count over the last `window_ns` nanoseconds of a series handle.
    fn count(&self, window_ns: u64) -> u64 {
        let _ = window_ns;
        0
    }

    /// Emits a structured log record at wire severity `level`.
    fn log(&mut self, level: u32, message: &str) {
        let _ = (level, message);
    }

    /// Current base clock reading in nanoseconds since the UNIX epoch.
    fn now(&self) -> u64 {
        0
    }

    /// Encoded field `field` of the closing probe span `span`.
    fn span_field(&self, span: u64, field: u32) -> Vec<u8> {
        let _ = (span, field);
        Vec::new()
    }

    /// JSON snapshot of exported series filtered by `names` (empty means all).
    fn stats_snapshot(&self, names: &[String]) -> Result<Vec<u8>> {
        let _ = names;
        Err(Error::new("this host serves no stats snapshot"))
    }

    /// Next JSON rows of the `stats` observation cursor `cursor`.
    fn fetch_stats(&self, cursor: u32, names: &[String]) -> Result<Vec<u8>> {
        let _ = (cursor, names);
        Err(Error::new("this host serves no stats cursor"))
    }

    /// Next JSON rows of the `events` observation cursor `cursor`.
    fn fetch_events(&self, cursor: u32, kinds: &[String]) -> Result<Vec<u8>> {
        let _ = (cursor, kinds);
        Err(Error::new("this host serves no events cursor"))
    }

    /// JSON snapshot of `events` rows filtered by `kinds`, after `after_id`, capped at `limit`.
    fn events_snapshot(&self, kinds: &[String], after_id: u64, limit: u32) -> Result<Vec<u8>> {
        let _ = (kinds, after_id, limit);
        Err(Error::new("this host serves no events snapshot"))
    }
}

/// Outbound and inbound socket I/O backed by the daemon's `Connections` OS backend (`Io` host API).
///
/// A handle names either the startup I/O service (`connect`, `listen`), a dialed/accepted
/// connection (`write`, `read`, `close`), or a listener (`accept`, `close`).
#[interface]
pub trait Io: Send {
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

/// Model-agnostic media container decoding, probing, resizing, encoding, and MP4 muxing lent by
/// the base (`backends/media`) to host-side packages (`Media` host API).
#[interface]
pub trait Media: Send {
    /// Decodes an image container (EXIF orientation applied) into `(width, height, rgb24)`.
    fn decode_image(&self, bytes: &[u8]) -> Result<(u32, u32, Vec<u8>)>;
    /// Probes an `"image"`, `"video"`, or `"audio"` container and returns JSON metadata bytes.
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
