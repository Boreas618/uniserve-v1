//! The media runner: what serves the calls of a media request (a diffusion pipeline's, such as
//! MiniMax-H3's) on a rank of a model whose contexts are no attention layer's keys and values.
//!
//! A media request's calls are its positions: the scheduler forms each call as a batch of the
//! one function the model named for it, one request a batch, whose row states the request's
//! record and the call's index among its calls ([`MediaRow::record`], [`MediaRow::call`]). The
//! runner computes the call eagerly on its stream, in the media region of the rank's graph pool
//! (its graphs' region), and returns once the device completed it.
//!
//! What a call is lent, from the model's declarations alone (`Model::contexts`,
//! `Model::workspace`):
//!
//! | Context or buffer | Lent as | Lives in |
//! | --- | --- | --- |
//! | An overwritten context (the latents) | its present half: the slot's live page of its field | the rank's arena, whose page the buffer pool placed |
//! | A context keyed by content (the prompt's features, the conditioning) | both halves, the past read-only: the request's rows of it | a buffer of the request's, the model's workspace of the context's name |
//! | Any other buffer the model's workspace states | by its name | the media region |
//! | The prompt's ids and their one offset pair | the batch's `ids` and `offsets` | the media region |
//!
//! The request's buffers are allocated zeroed at its first call on the rank and kept until
//! another request takes its slot or the arena gives its slot's live pages back; the media region
//! holds them for every slot beside one call's activations, which the rank's profile run measured
//! ([`MediaRunner::profile`]).
//!
//! After a request's last call, the rank that ran it holds the request's video and soundtrack in
//! the buffers `rgb` (`[frames, rows, columns, 3]` U8) and `pcm` (`[samples, 2]` I16): it reads
//! them and has the model's processor mux them (`Processor::mux`), and the call's output carries
//! the container ([`CallOutput::media_output`]).

use std::collections::{BTreeMap, HashMap, HashSet};
use std::sync::{Arc, Mutex};

use evoserve::model::Decoding;
use evoserve::processor::{Decoded, Muxing};
use evoserve::request::Media;
use platform::{CopyBatch, SourceOrder, Stream};
use proto::MappedMedia;
use proto::request::ArtifactMedia as _;
use proto::request::RequestId;
use service::lock;
use tensor::{DType, Tensor};

use super::buckets::Bucket;
use super::graphs::Graphs;
use super::{Forward, HostForward, Runner, performed};
use crate::batch::{Batch, BatchOutput, MediaOutput, MediaRow};
use crate::error::{Error, Result};
use crate::memory::context::ContextLayout;
use crate::memory::pool::KvCacheMemory;
use crate::memory::tables::{BlockTables, Change};
use crate::package::processor::{Modules, Processors};
use crate::package::{MediaCall, PackageModel};
use crate::process::ranks::Partitioning;

/// The buffers holding a media request's video and soundtrack once its last call ran.
const RGB: &str = "rgb";
const PCM: &str = "pcm";

/// The base's one container: H.264 video and AAC audio in MP4.
const MP4: &str = "video/mp4";

/// What a rank's profile run measured of its media calls ([`MediaRunner::profile`]).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct Measured {
    /// The furthest byte one call's activations reached, from an empty region: a request's
    /// buffers lie beside them, at the region's start.
    pub(crate) peak: u64,
    /// The most bytes one request's buffers and prompt take, in whole allocation blocks.
    pub(crate) buffers: u64,
    /// The most bytes of host values one call copies to the device.
    pub(crate) inputs: u64,
}

/// What the rank holds of a request it computes calls of: its buffers, and its prompt's ids.
struct Held {
    request: RequestId,
    /// The request's buffers by name, as the model's workspace states them.
    workspace: Vec<(String, Tensor)>,
    /// The buffers that hold a decoded condition, by their index in `workspace`, and what each
    /// holds.
    decodings: Vec<(usize, Decoding)>,
    /// The prompt's ids, `[tokens]` U32, and `[0, tokens]` U32.
    ids: Tensor,
    offsets: Tensor,
}

/// What a rank tracks of the request a slot serves for its buffers' flows between blocks
/// (`evoserve::model::Workspace::writers`): the rank's buffers of the request as its model
/// states them, the function whose call last wrote each, and those already sent to the ranks
/// that read them since.
struct Flow {
    request: RequestId,
    buffers: Vec<evoserve::model::Workspace>,
    written: HashMap<String, String>,
    delivered: HashSet<String>,
}

/// A buffer's move between two ranks of the group before a call that reads it.
enum Move {
    Send { buffer: String, to: usize },
    Receive { buffer: String, from: usize },
}

/// The rank's runner of media calls (module documentation).
pub(crate) struct MediaRunner {
    model: Arc<PackageModel>,
    /// Every function the model's blocks compute: a batch of a call runs on every rank of the
    /// request's group.
    functions: Vec<String>,
    /// The functions this rank computes the calls of; it passes a call of any other.
    computes: Vec<String>,
    graphs: Graphs,
    stream: Option<Stream>,
    /// The context the requests' buffers are allocated in: a launching context over the start
    /// of the rank's media region, every slot's buffers (`None` for a runner that holds no
    /// device). The calls compute in the region after it, through `graphs`, whose allocator
    /// each call starts empty.
    buffers: Option<ops::Context>,
    /// The bytes of host values one call copies to the device ([`Measured::inputs`]), staged
    /// through a page-locked buffer of the call's.
    staging: usize,
    cache: Arc<Mutex<KvCacheMemory>>,
    contexts: Vec<ContextLayout>,
    partitionings: BTreeMap<String, Partitioning>,
    /// The request each slot holds buffers of, by slot.
    held: HashMap<u32, Held>,
    /// The containers of the conditions of the request each slot serves, by slot: what its
    /// first call's row carried, which the rank decodes into the request's buffers when it
    /// allocates them, whichever call of the request it computes first.
    conditions: HashMap<u32, (RequestId, Vec<Arc<MappedMedia>>)>,
    /// The model's processor, which muxes a request's video and soundtrack.
    processors: Arc<Processors>,
    modules: Modules,
    /// The communicator of the rank's worker group (`None` for a group of one rank), its
    /// position there, and the positions of the ranks that compute each function: what moves a
    /// buffer one block's ranks write to the ranks of another block that read it.
    group: Option<Arc<ops::Group>>,
    position: usize,
    ranks: BTreeMap<String, Vec<usize>>,
    /// The flows of the request each slot serves, by slot.
    flows: HashMap<u32, Flow>,
    /// The video units of the request each slot serves that encode while its later calls run:
    /// each of the frames a call finished (`Outputs::finishing` of the `rgb` buffer), from its
    /// first frame, on a thread of its own; the rank that writes the container muxes them.
    encoding: HashMap<u32, Encoding>,
}

/// A video unit encoding on a thread of its own: its first frame, its frames, and the thread
/// that returns its encoded bytes.
type Unit = (u32, u32, std::thread::JoinHandle<evoserve::Result<Vec<u8>>>);

/// The video units of one request encoding beside its calls ([`MediaRunner::encode_finished`]).
struct Encoding {
    request: RequestId,
    /// How the container is written, as the model's processor stated it.
    muxing: Muxing,
    /// Each unit's first frame, its frames and its encoding.
    units: Vec<Unit>,
}

impl MediaRunner {
    /// The runner of `model`'s calls of `functions` (every function of the model's blocks), of
    /// which it computes those of `computes` and passes the rest, allocating its requests'
    /// buffers in `buffers` and staging `staging` bytes of host values a call, computing in
    /// `graphs` on
    /// `stream` (`None` for graphs that hold no device) over the rank's arena `cache`, each
    /// function's collectives along its block's `partitionings`, and muxing through the
    /// processors of `modules`, moving buffers between blocks over `group`, in which the rank
    /// is at `position` and each function computed by the ranks `ranks` name.
    #[expect(
        clippy::too_many_arguments,
        reason = "the runner is joined to its model, graphs, stream, arena, partitions and processor"
    )]
    pub(crate) fn new(
        model: Arc<PackageModel>,
        (functions, computes): (Vec<String>, Vec<String>),
        (graphs, buffers, staging): (Graphs, Option<ops::Context>, u64),
        stream: Option<Stream>,
        cache: Arc<Mutex<KvCacheMemory>>,
        partitionings: BTreeMap<String, Partitioning>,
        (processors, modules): (Arc<Processors>, Modules),
        (group, position, ranks): (Option<Arc<ops::Group>>, usize, BTreeMap<String, Vec<usize>>),
    ) -> Self {
        let contexts = model.contexts();
        Self {
            model,
            functions,
            computes,
            graphs,
            stream,
            buffers,
            staging: usize::try_from(staging).unwrap_or(usize::MAX),
            cache,
            contexts,
            partitionings,
            held: HashMap::new(),
            conditions: HashMap::new(),
            processors,
            modules,
            group,
            position,
            ranks,
            flows: HashMap::new(),
            encoding: HashMap::new(),
        }
    }

    /// The kernels and the region one slot's request takes at most, measured by computing every
    /// function of `functions` once over each of `records` on the meta device, `model`'s
    /// collectives along `partitionings`: the launch keys of every call and `(peak, buffers)`,
    /// the furthest byte any call
    /// reached with its request's buffers held, and the most bytes one request's buffers take.
    /// A media region of `peak + (slots − 1) · buffers` holds every slot's buffers beside one
    /// call's activations.
    ///
    /// `records` are requests of the largest extents the deployment admits, each in every prompt
    /// capacity that holds it, one after another: the calls' launches and activations follow
    /// from a request's extents and each call's place in its plan.
    ///
    /// # Errors
    ///
    /// The model's refusal of a call.
    pub(crate) fn profile(
        model: &PackageModel,
        functions: &[String],
        partitionings: &BTreeMap<String, Partitioning>,
        records: &[(Arc<Media>, bool)],
    ) -> Result<(crate::modules::kernels::Keys, Measured)> {
        crate::modules::kernels::ensure_base();
        let context = ops::Context::meta(None);
        context.set_kernels(Arc::new(crate::modules::kernels::generation(0)));
        context.record_launches();
        let contexts = model.contexts();

        let mut buffers = 0u64;
        {
            let _guard = context.enter();
            let bind = |function: &str| -> Result<()> {
                match partitionings.get(function) {
                    Some(partitioning) => {
                        let splits = partitioning
                            .members
                            .iter()
                            .map(ops::Member::split)
                            .collect();
                        context.set_axes(splits).map_err(|error| {
                            Error::Invariant(format!("binding {function}'s axes: {error}"))
                        })?;
                        model.partition(Some(partitioning.axes.clone()));
                    }
                    None => model.partition(None),
                }
                Ok(())
            };

            for (media, whole) in records {
                let whole = *whole;
                // The request's buffers, measured apart from the calls' activations: serving
                // holds them in a context of their own at the region's start.
                let held = {
                    let buffers = ops::Context::meta(None);
                    let _guard = buffers.enter();
                    allocate(model, media, None)?
                };
                buffers = buffers.max(held.bytes());
                let pages = meta_pages(&contexts)?;
                let mut seen: Vec<String> = Vec::new();
                for (index, function) in model_plan(model, media)?.into_iter().enumerate() {
                    if functions.contains(&function) && (whole || !seen.contains(&function)) {
                        bind(&function)?;
                        let index = u32::try_from(index).unwrap_or(u32::MAX);
                        // A call starts from an empty region and input cursor, as a serving
                        // call does (`Graphs::run_eager`): the peaks are one call's, not the
                        // calls' sum.
                        context.reset();
                        model.call_media(&lent(
                            &contexts,
                            &pages,
                            &held,
                            media,
                            (&function, index),
                        ))?;
                        seen.push(function);
                    }
                }
            }
        }
        let keys = context
            .take_launches()
            .into_iter()
            .map(|(operator, key, ..)| (operator, key))
            .collect();
        let measured = Measured {
            peak: context.peak(),
            buffers,
            inputs: context.input_peak(),
        };
        Ok((keys, measured))
    }

    /// Which of `records` the profile computes whole: the first of each plan, normalized to its
    /// size and kind. A call's place in its plan may launch kernels another of its function does
    /// not (a clip joined onto the one before it), so a plan's every call runs once; in another
    /// prompt capacity or at another length, each function once, since only the extents its
    /// prompt rows or its frames set change.
    pub(crate) fn whole_plans(records: &[Arc<Media>]) -> Vec<(Arc<Media>, bool)> {
        let mut planned: Vec<Media> = Vec::new();
        records
            .iter()
            .map(|media| {
                let plan = Media {
                    capacity: evoserve::request::Capacity {
                        text_rows: 0,
                        ..media.capacity
                    },
                    frames: 0,
                    units: 0,
                    ..Media::clone(media)
                };
                let whole = !planned.contains(&plan);
                if whole {
                    planned.push(plan);
                }
                (Arc::clone(media), whole)
            })
            .collect()
    }

    /// Binds `function`'s partition: its block's groups along its axes, and the model host the
    /// axes' order; a function of a block of units runs whole on its rank.
    fn partition(&self, function: &str) -> Result<()> {
        match self.partitionings.get(function) {
            Some(partitioning) => {
                self.graphs
                    .set_axes(partitioning.members.clone())
                    .map_err(|error| {
                        Error::Invariant(format!("binding {function}'s axes: {error}"))
                    })?;
                self.model.partition(Some(partitioning.axes.clone()));
            }
            None => self.model.partition(None),
        }
        Ok(())
    }

    /// Waits for everything the runner issued on its stream; nothing for graphs that hold no
    /// device.
    fn synchronize(&self) -> Result<()> {
        if let Some(stream) = &self.stream {
            stream.synchronize()?;
        }
        Ok(())
    }

    /// The buffers of `row`'s request on its slot: those it holds, or for a request the slot
    /// does not hold yet, the model's workspace for its record allocated zeroed and each
    /// buffer of a condition's decoding holding it decoded ([`MediaRunner::decode`]), the slot's
    /// previous request's released.
    fn held(&mut self, row: &MediaRow, media: &Arc<Media>) -> Result<&Held> {
        if self
            .held
            .get(&row.slot)
            .is_none_or(|held| held.request != row.request)
        {
            self.held.remove(&row.slot);
            let held = match &self.buffers {
                Some(buffers) => {
                    let _guard = buffers.enter();
                    allocate(&self.model, media, self.stream.as_ref())?
                }
                None => {
                    let meta = ops::Context::meta(None);
                    let _guard = meta.enter();
                    allocate(&self.model, media, None)?
                }
            };
            let held = Held {
                request: row.request,
                ..held
            };
            self.decode(row, media, &held)?;
            self.held.insert(row.slot, held);
        }
        self.held.get(&row.slot).ok_or(Error::Invariant(
            "the slot's buffers were just allocated".into(),
        ))
    }

    /// Writes into each of `held`'s buffers of a condition's decoding the condition decoded from
    /// its container by the base's media decoders (`crate::package::media::condition_decoding`),
    /// copied to the device, for `row`'s request of record `media`; nothing on a runner that
    /// holds no device.
    ///
    /// # Errors
    ///
    /// A request whose containers did not reach the rank, a container the media child cannot
    /// decode as the record states, or decoded media of another element type or extents than
    /// the buffer the model stated.
    fn decode(&self, row: &MediaRow, media: &Media, held: &Held) -> Result<()> {
        let Some(stream) = &self.stream else {
            return Ok(());
        };
        if held.decodings.is_empty() {
            return Ok(());
        }
        let containers = match self.conditions.get(&row.slot) {
            Some((request, containers)) if *request == row.request => containers,
            _ => {
                return Err(Error::Invariant(format!(
                    "request {} reached its call on the rank without its conditions' containers",
                    row.request.0
                )));
            }
        };

        for &(position, decoding) in &held.decodings {
            let (name, buffer) = &held.workspace[position];
            let (Decoding::Pixels(index) | Decoding::Samples(index)) = decoding;
            let container = containers.get(index as usize).ok_or_else(|| {
                Error::Invalid(format!(
                    "buffer `{name}` reads condition {index} of a request of {} containers",
                    containers.len()
                ))
            })?;
            let file = container
                .descriptor()
                .ok_or(Error::State("a condition's container holds no descriptor"))?
                .try_clone_to_owned()
                .map(std::fs::File::from)
                .map_err(|error| {
                    Error::Invalid(format!("condition {index}'s container: {error}"))
                })?;
            let (bytes, dtype, extents) = crate::package::media::condition_decoding(
                &media.conditions,
                decoding,
                &file,
                container.bytes(),
            )
            .map_err(|error| Error::Invalid(error.to_string()))?;
            if crate::package::element(dtype) != buffer.dtype() || extents != buffer.dims() {
                return Err(Error::Invalid(format!(
                    "buffer `{name}` is {:?} {:?}, and condition {index} decodes to {extents:?} \
                     {dtype:?}",
                    buffer.dims(),
                    buffer.dtype()
                )));
            }

            let mut batch = CopyBatch::new(SourceOrder::DuringCall);
            batch.push(super::address(buffer)?, bytes.as_ptr() as u64, bytes.len());
            // SAFETY: the source is `bytes`, alive until the stream synchronizes below; the
            // destination is the request's buffer just allocated, which no call reads yet.
            unsafe { batch.submit(stream) }?;
            stream.synchronize()?;
        }
        Ok(())
    }

    /// The flow of `row`'s request on its slot, begun with the rank's buffers of the request
    /// as the model states them for `media` when the slot held another request.
    fn flow(&mut self, row: &MediaRow, media: &Arc<Media>) -> Result<&mut Flow> {
        if self
            .flows
            .get(&row.slot)
            .is_none_or(|flow| flow.request != row.request)
        {
            let mut buffers = self.model.workspace(media)?;
            // Every rank moves a request's buffers in one order: by name.
            buffers.sort_by(|left, right| left.name.cmp(&right.name));
            self.flows.insert(
                row.slot,
                Flow {
                    request: row.request,
                    buffers,
                    written: HashMap::new(),
                    delivered: HashSet::new(),
                },
            );
        }
        self.flows
            .get_mut(&row.slot)
            .ok_or(Error::Invariant("the slot's flow was just begun".into()))
    }

    /// Moves each buffer the call of `function` of `row`'s request reads to the ranks that
    /// compute the call from the first rank of the call that last wrote it, when those ranks
    /// did not compute that call too (`evoserve::model::Workspace::writers`): this rank sends
    /// what it wrote, or receives into its buffer, allocating the request's buffers first. A
    /// buffer moves once after each write. Nothing moves in a group of one rank.
    ///
    /// # Errors
    ///
    /// A model that states no buffers, a buffer the rank does not hold, or a transfer the
    /// communicator refuses.
    fn move_buffers(&mut self, function: &str, row: &MediaRow, media: &Arc<Media>) -> Result<()> {
        if self.group.is_none() {
            return Ok(());
        }
        let ranks = self.ranks.clone();
        let position = self.position;
        let reading = ranks.get(function).cloned().unwrap_or_default();
        let flow = self.flow(row, media)?;

        let mut moves = Vec::new();
        for buffer in &flow.buffers {
            if !buffer.readers.iter().any(|reader| reader == function)
                || flow.delivered.contains(&buffer.name)
            {
                continue;
            }
            let Some(writer) = flow.written.get(&buffer.name) else {
                continue;
            };
            let writing = ranks.get(writer).cloned().unwrap_or_default();
            let receivers: Vec<usize> = reading
                .iter()
                .copied()
                .filter(|rank| !writing.contains(rank))
                .collect();
            let (Some(&source), false) = (writing.first(), receivers.is_empty()) else {
                continue;
            };
            if position == source {
                moves.extend(receivers.iter().map(|&to| Move::Send {
                    buffer: buffer.name.clone(),
                    to,
                }));
            } else if receivers.contains(&position) {
                moves.push(Move::Receive {
                    buffer: buffer.name.clone(),
                    from: source,
                });
            }
        }
        let mut moved: Vec<String> = Vec::new();
        for buffer in &flow.buffers {
            if buffer.readers.iter().any(|reader| reader == function)
                && flow.written.contains_key(&buffer.name)
            {
                moved.push(buffer.name.clone());
            }
        }
        flow.delivered.extend(moved);
        if moves.is_empty() {
            return Ok(());
        }

        self.held(row, media)?;
        let (Some(group), Some(stream), Some(held)) =
            (&self.group, &self.stream, self.held.get(&row.slot))
        else {
            return Ok(());
        };
        let tensor = |name: &str| {
            held.workspace
                .iter()
                .find(|(held, _)| held == name)
                .map(|(_, tensor)| tensor)
                .ok_or_else(|| {
                    Error::Invalid(format!(
                        "buffer `{name}` moves to or from a rank that does not hold it"
                    ))
                })
        };
        let communicator = group.communicator();
        for planned in &moves {
            let (name, peer, sends) = match planned {
                Move::Send { buffer, to } => (buffer, *to, true),
                Move::Receive { buffer, from } => (buffer, *from, false),
            };
            let buffer = tensor(name)?;
            let size = bytes(buffer) as usize;
            let range = platform::DeviceRange::new(
                platform::DevicePtr::from_address(super::address(buffer)?),
                size,
            );
            let peer = i32::try_from(peer)
                .map_err(|_| Error::Invariant(format!("rank {peer} past what NCCL addresses")))?;
            match sends {
                true => communicator.send(stream, range, size, platform::DataType::Uint8, peer),
                false => communicator.recv(stream, range, size, platform::DataType::Uint8, peer),
            }
            .map_err(|error| Error::Invalid(format!("moving buffer `{name}`: {error}")))?;
        }
        Ok(())
    }

    /// Notes the buffers of `row`'s request the call of `function` writes, which the next call
    /// that reads them moves to its ranks ([`MediaRunner::move_buffers`]).
    fn note_writes(&mut self, function: &str, row: &MediaRow) {
        let Some(flow) = self
            .flows
            .get_mut(&row.slot)
            .filter(|flow| flow.request == row.request)
        else {
            return;
        };
        for buffer in &flow.buffers {
            if buffer.writers.iter().any(|writer| writer == function) {
                flow.written
                    .insert(buffer.name.clone(), function.to_owned());
                flow.delivered.remove(&buffer.name);
            }
        }
    }

    /// Computes `row`'s call of `function` and returns its output: the call performed, and for
    /// the request's last call on a rank that holds its video, the muxed container.
    fn call(&mut self, function: &str, row: &MediaRow) -> Result<crate::batch::CallOutput> {
        // The containers ride the request's first call: the rank keeps them for whichever of
        // the request's calls it computes first.
        if !row.media.is_empty() {
            self.conditions
                .insert(row.slot, (row.request, row.media.clone()));
        }
        let media = row.record.clone().ok_or_else(|| {
            Error::Invalid(format!(
                "a call of `{function}` of request {} states no media record",
                row.request.0
            ))
        })?;
        // Every rank of the group takes every call in the group's order, so the ranks meet in
        // the moves of the buffers the call reads before it, and each notes what it writes.
        self.move_buffers(function, row, &media)?;
        self.note_writes(function, row);

        // A call another rank computes is passed: its output joins that rank's
        // (`crate::worker::completion`).
        if !self.computes.iter().any(|computed| computed == function) {
            let mut output = performed();
            output.committed = 1;
            return Ok(output);
        }
        self.partition(function)?;
        let pages = {
            let cache = lock(&self.cache);
            live_pages(&cache, &self.contexts, row.slot)?
        };
        self.held(row, &media)?;
        let held = self.held.get(&row.slot).ok_or(Error::Invariant(
            "the slot's buffers were just allocated".into(),
        ))?;
        let call = lent(&self.contexts, &pages, held, &media, (function, row.call));
        // Each call starts the region's allocator empty and stages its host values through the
        // graphs' page-locked staging buffer, which the stream passed once the call returns.
        let finished = self
            .graphs
            .run_eager(self.staging, || self.model.call_media(&call))?;
        drop(call);
        self.synchronize()?;
        self.encode_finished(function, row, &finished)?;

        let mut output = performed();
        output.committed = 1;
        if row.call + 1 == row.calls {
            output.media_output = self.mux(function, row)?;
        }
        Ok(output)
    }

    /// The container of `row`'s request, whose last call, of `function`, ran: its `rgb` and
    /// `pcm` buffers read and muxed by the model's processor; `None` on a rank that holds no
    /// `rgb` buffer of it, and on every rank of a split block but its first, which hold the same
    /// video.
    fn mux(&mut self, function: &str, row: &MediaRow) -> Result<Option<MediaOutput>> {
        let first = self.ranks.get(function).and_then(|ranks| ranks.first());
        if first.is_some_and(|first| *first != self.position) {
            return Ok(None);
        }
        let Some(held) = self.held.get(&row.slot) else {
            return Ok(None);
        };
        let buffer = |name: &str| {
            held.workspace
                .iter()
                .find(|(held, _)| held == name)
                .map(|(_, tensor)| tensor)
        };
        let Some(rgb) = buffer(RGB) else {
            return Ok(None);
        };
        let &[frames, height, width, _] = rgb.dims() else {
            return Err(Error::Invalid(format!(
                "a request's `rgb` is [frames, rows, columns, 3], not {:?}",
                rgb.dims()
            )));
        };
        let pcm = match buffer(PCM) {
            Some(pcm) => self.read(pcm)?,
            None => Vec::new(),
        };
        // Interleaved stereo 16-bit samples: four bytes a sample.
        let decoded = Decoded {
            width: width as u32,
            height: height as u32,
            frames: frames as u32,
            samples: u32::try_from(pcm.len() / 4).unwrap_or(u32::MAX),
        };
        let encoded = self.encoding.remove(&row.slot).filter(|encoding| {
            encoding.request == row.request && covers(&encoding.units, decoded.frames)
        });
        let container = match encoded {
            // Every frame encoded as its call finished it: the container joins the units.
            Some(encoding) => {
                let units = encoding
                    .units
                    .into_iter()
                    .map(|(.., unit)| {
                        unit.join().unwrap_or_else(|_| {
                            Err(evoserve::Error::new("an encoding thread panicked"))
                        })
                    })
                    .collect::<evoserve::Result<Vec<_>>>()
                    .map_err(|error| Error::Invalid(format!("muxing the video: {error}")))?;
                mux_units(&encoding.muxing, units, &pcm)?
            }
            None => {
                let muxing = self.muxing(&decoded)?;
                mp4(&decoded, &muxing, &self.read(rgb)?, &pcm)?
            }
        };
        let muxing = self.muxing(&decoded)?;
        let medium = MappedMedia::copy(&container)
            .map_err(|error| Error::Invalid(format!("the muxed video is not kept: {error}")))?;
        Ok(Some(MediaOutput {
            media: Arc::new(medium),
            content_type: muxing.content_type,
        }))
    }

    /// How the model's processor writes the container of `decoded` (`Processor::mux`).
    fn muxing(&self, decoded: &Decoded) -> Result<Muxing> {
        self.processors
            .mux(&self.modules, decoded)
            .map_err(|error| Error::Invalid(format!("the model's processor muxes no video: {error}")))
    }

    /// Starts encoding the video frames the call of `function` of `row`'s request finished
    /// (`finished`, from the model's `Outputs::finishing`), each run a unit of its own on a
    /// thread, on the rank that writes the request's container: the frames are read now, and
    /// the unit encodes while the request's later calls run. Other buffers' rows, and every
    /// rank that writes no container, start nothing.
    ///
    /// # Errors
    ///
    /// A buffer the rank does not hold, or rows past it.
    fn encode_finished(
        &mut self,
        function: &str,
        row: &MediaRow,
        finished: &[(String, u32, u32)],
    ) -> Result<()> {
        let first = self.ranks.get(function).and_then(|ranks| ranks.first());
        if first.is_some_and(|first| *first != self.position) {
            return Ok(());
        }
        let frames: Vec<(u32, u32)> = finished
            .iter()
            .filter(|(buffer, ..)| buffer == RGB)
            .map(|(_, first, rows)| (*first, *rows))
            .collect();
        if frames.is_empty() || self.stream.is_none() {
            return Ok(());
        }
        let Some(held) = self.held.get(&row.slot) else {
            return Ok(());
        };
        let buffer = |name: &str| {
            held.workspace
                .iter()
                .find(|(held, _)| held == name)
                .map(|(_, tensor)| tensor.clone())
        };
        let Some(rgb) = buffer(RGB) else {
            return Ok(());
        };
        let &[total, height, width, _] = rgb.dims() else {
            return Err(Error::Invalid(format!(
                "a request's `rgb` is [frames, rows, columns, 3], not {:?}",
                rgb.dims()
            )));
        };
        // The container's rates are the processor's for the whole video.
        let samples = buffer(PCM).map_or(0, |pcm| pcm.dims().first().copied().unwrap_or(0));
        let decoded = Decoded {
            width: width as u32,
            height: height as u32,
            frames: total as u32,
            samples: u32::try_from(samples).unwrap_or(u32::MAX),
        };
        if self
            .encoding
            .get(&row.slot)
            .is_none_or(|encoding| encoding.request != row.request)
        {
            let muxing = self.muxing(&decoded)?;
            self.encoding.insert(
                row.slot,
                Encoding {
                    request: row.request,
                    muxing,
                    units: Vec::new(),
                },
            );
        }
        let frame_bytes = width * height * 3;
        for (first, count) in frames {
            let pixels = self.read_rows(&rgb, first as usize * frame_bytes, count as usize * frame_bytes)?;
            let Some(encoding) = self.encoding.get_mut(&row.slot) else {
                break;
            };
            let frame_rate = encoding.muxing.frame_rate;
            let (width, height) = (width as u32, height as u32);
            let unit = std::thread::Builder::new()
                .name("media-encode".to_owned())
                .spawn(move || {
                    use evoserve::objects::MediaObject as _;
                    crate::package::media::HostMedia.encode_video(&pixels, width, height, count, frame_rate)
                })
                .map_err(|error| Error::Invalid(format!("starting a unit's encoding: {error}")))?;
            encoding.units.push((first, count, unit));
        }
        Ok(())
    }

    /// `bytes` bytes of `tensor`, a contiguous buffer on the runner's device, from byte
    /// `offset`, read to the host.
    fn read_rows(&self, tensor: &Tensor, offset: usize, bytes: usize) -> Result<Vec<u8>> {
        let stream = self.stream.as_ref().ok_or(Error::State(
            "a runner that holds no device reads no buffer",
        ))?;
        let mut host = vec![0u8; bytes];
        let mut batch = CopyBatch::new(SourceOrder::DuringCall);
        batch.push(
            host.as_mut_ptr() as u64,
            super::address(tensor)? + offset as u64,
            bytes,
        );
        // SAFETY: the destination is `host`, alive until the stream synchronizes below, and the
        // source lies in the buffer the runner holds, written by calls the stream ordered before.
        unsafe { batch.submit(stream) }?;
        stream.synchronize()?;
        Ok(host)
    }

    /// The bytes of `tensor`, a contiguous buffer on the runner's device, read to the host.
    fn read(&self, tensor: &Tensor) -> Result<Vec<u8>> {
        let stream = self.stream.as_ref().ok_or(Error::State(
            "a runner that holds no device reads no buffer",
        ))?;
        let size = bytes(tensor) as usize;
        let mut host = vec![0u8; size];
        let mut batch = CopyBatch::new(SourceOrder::DuringCall);
        batch.push(host.as_mut_ptr() as u64, super::address(tensor)?, size);
        // SAFETY: the destination is `host`, alive until the stream synchronizes below, and the
        // source is the buffer the runner holds, written by calls the stream ordered before.
        unsafe { batch.submit(stream) }?;
        stream.synchronize()?;
        Ok(host)
    }
}

/// The MP4 of `decoded`'s frames `rgb` and soundtrack `pcm` as `muxing` states: the frames
/// encoded to H.264 at its frame rate, the soundtrack to AAC at its sample rate, multiplexed by
/// the base's media child (`crate::package::media::HostMedia`).
///
/// # Errors
///
/// A container other than the base's MP4, or media the codec refuses.
fn mp4(decoded: &Decoded, muxing: &Muxing, rgb: &[u8], pcm: &[u8]) -> Result<Vec<u8>> {
    use evoserve::objects::MediaObject as _;

    if muxing.content_type != MP4 {
        return Err(Error::Unsupported(format!(
            "the model's processor muxes into `{}`, and the base writes `{MP4}` alone",
            muxing.content_type
        )));
    }
    let media = crate::package::media::HostMedia;
    let failed = |error: evoserve::Error| Error::Invalid(format!("muxing the video: {error}"));

    // The frames encode as consecutive units of their own, each an H.264 session that starts
    // at a key frame, on threads of their own beside the soundtrack's: an encoder session
    // scales over few threads at this raster, so several at once take a fraction of one
    // session's time over the whole video. The container plays the units in order.
    let frames = decoded.frames as usize;
    let frame_bytes = decoded.width as usize * decoded.height as usize * 3;
    let units = ENCODE_UNITS.min(frames.max(1));
    let per = frames.div_ceil(units);
    let (video, audio) = std::thread::scope(|scope| {
        let encodes: Vec<_> = (0..frames)
            .step_by(per.max(1))
            .map(|first| {
                let count = per.min(frames - first);
                let pixels = &rgb[first * frame_bytes..(first + count) * frame_bytes];
                scope.spawn(move || {
                    media.encode_video(
                        pixels,
                        decoded.width,
                        decoded.height,
                        count as u32,
                        muxing.frame_rate,
                    )
                })
            })
            .collect();
        let audio = media.encode_audio(pcm, muxing.sample_rate);
        let video: evoserve::Result<Vec<Vec<u8>>> = encodes
            .into_iter()
            .map(|encode| {
                encode
                    .join()
                    .unwrap_or_else(|_| Err(evoserve::Error::new("an encoding thread panicked")))
            })
            .collect();
        (video, audio)
    });
    media
        .mux_mp4(
            &video.map_err(failed)?,
            &audio.map_err(failed)?,
            muxing.frame_rate,
            muxing.sample_rate,
        )
        .map_err(failed)
}

/// Whether `units` (each its first frame and its frames) are every frame of a video of `frames`
/// frames, once each, in order.
fn covers(units: &[Unit], frames: u32) -> bool {
    let mut next = 0;
    for (first, count, _) in units {
        if *first != next {
            return false;
        }
        next += count;
    }
    next == frames
}

/// The MP4 of the encoded video `units`, in order, and the soundtrack `pcm` as `muxing` states.
///
/// # Errors
///
/// A container other than the base's MP4, or media the codec refuses.
fn mux_units(muxing: &Muxing, units: Vec<Vec<u8>>, pcm: &[u8]) -> Result<Vec<u8>> {
    use evoserve::objects::MediaObject as _;

    if muxing.content_type != MP4 {
        return Err(Error::Unsupported(format!(
            "the model's processor muxes into `{}`, and the base writes `{MP4}` alone",
            muxing.content_type
        )));
    }
    let media = crate::package::media::HostMedia;
    let failed = |error: evoserve::Error| Error::Invalid(format!("muxing the video: {error}"));
    let audio = media
        .encode_audio(pcm, muxing.sample_rate)
        .map_err(failed)?;
    media
        .mux_mp4(&units, &audio, muxing.frame_rate, muxing.sample_rate)
        .map_err(failed)
}

/// The units a video's frames are encoded in at once ([`mp4`]).
const ENCODE_UNITS: usize = 4;

/// The block every allocation of a context's allocator takes whole (`ops::Allocator`).
const BLOCK: u64 = 256;

impl Held {
    /// The bytes the request's buffers and prompt take of the region they are allocated in:
    /// each tensor in whole allocator blocks.
    fn bytes(&self) -> u64 {
        self.workspace
            .iter()
            .map(|(_, tensor)| tensor)
            .chain([&self.ids, &self.offsets])
            .map(|tensor| bytes(tensor).max(1).next_multiple_of(BLOCK))
            .sum()
    }
}

/// The calls of `media` the model plans, by function, in order: what the model's `next` names
/// at each issued count.
fn model_plan(model: &PackageModel, media: &Arc<Media>) -> Result<Vec<String>> {
    model.plan(media).map_err(Error::from)
}

/// The bytes `tensor`'s elements take.
fn bytes(tensor: &Tensor) -> u64 {
    tensor
        .dtype()
        .storage_bytes(tensor.elem_count())
        .map_or(0, |bytes| bytes as u64)
}

/// The buffers of `media`'s calls, as `model`'s workspace states them, allocated in the context
/// installed on the thread, and its prompt's ids: zeroed on `stream`, and on a meta context
/// left as they are.
fn allocate(model: &PackageModel, media: &Arc<Media>, stream: Option<&Stream>) -> Result<Held> {
    let mut workspace = Vec::new();
    let mut decodings = Vec::new();
    for buffer in model.workspace(media)? {
        if let Some(decoding) = buffer.decoding {
            decodings.push((workspace.len(), decoding));
        }
        let dtype = crate::package::element(buffer.dtype);
        let tensor = ops::empty(buffer.extents.clone(), dtype)?;
        if let Some(stream) = stream {
            // SAFETY: the range is the tensor just allocated, which nothing else addresses yet.
            unsafe {
                platform::memset_d8(super::address(&tensor)?, 0, bytes(&tensor) as usize, stream)?;
            }
        }
        workspace.push((buffer.name, tensor));
    }

    let tokens = media.prompt.len();
    let ids = upload(&media.prompt, stream)?;
    let offsets = upload(&[0, u32::try_from(tokens).unwrap_or(u32::MAX)], stream)?;
    Ok(Held {
        request: RequestId(0),
        workspace,
        decodings,
        ids,
        offsets,
    })
}

/// `values` as a `[values]` U32 tensor of the context installed on the thread, copied on
/// `stream`; on a meta context, a meta tensor of their extents.
fn upload(values: &[u32], stream: Option<&Stream>) -> Result<Tensor> {
    let tensor = ops::empty(vec![values.len()], DType::U32)?;
    if let Some(stream) = stream {
        let mut batch = CopyBatch::new(SourceOrder::DuringCall);
        batch.push(
            super::address(&tensor)?,
            values.as_ptr() as u64,
            values.len() * 4,
        );
        // SAFETY: the source is `values`, read during the call; the destination the tensor just
        // allocated.
        unsafe { batch.submit(stream) }?;
    }
    Ok(tensor)
}

/// Each overwritten context's present page of slot `slot` in `cache`, by context index.
fn live_pages(
    cache: &KvCacheMemory,
    contexts: &[ContextLayout],
    slot: u32,
) -> Result<Vec<Option<Tensor>>> {
    contexts
        .iter()
        .enumerate()
        .map(|(index, context)| match context.is_overwrite() {
            true => cache.live_page(slot, index).map(Some),
            false => Ok(None),
        })
        .collect()
}

/// Each overwritten context's page as a meta tensor of its one field: what a profile run lends.
fn meta_pages(contexts: &[ContextLayout]) -> Result<Vec<Option<Tensor>>> {
    contexts
        .iter()
        .map(|context| match context.is_overwrite() {
            true => {
                let field = one_field(context)?;
                Ok(Some(ops::meta_tensor(field.dims.clone(), field.dtype)?))
            }
            false => Ok(None),
        })
        .collect()
}

/// The one field of the one layer of `context`, an overwritten context a media call is lent.
pub(crate) fn one_field(context: &ContextLayout) -> Result<&crate::memory::context::StateField> {
    match context.fields.as_slice() {
        [layer] => match layer.as_slice() {
            [field] => Ok(field),
            _ => Err(Error::Unsupported(format!(
                "a media call is lent an overwritten context of one field, and `{}` keeps {}",
                context.name,
                layer.len()
            ))),
        },
        layers => Err(Error::Unsupported(format!(
            "a media call is lent an overwritten context of one layer, and `{}` keeps {}",
            context.name,
            layers.len()
        ))),
    }
}

/// What a call of `function` at `index` of `media` is lent (module documentation): each
/// overwritten context's page of `pages`, each context keyed by content its rows among `held`'s
/// buffers, and `held`'s buffers and prompt.
fn lent(
    contexts: &[ContextLayout],
    pages: &[Option<Tensor>],
    held: &Held,
    media: &Arc<Media>,
    (function, index): (&str, u32),
) -> MediaCall {
    let buffer = |name: &str| {
        held.workspace
            .iter()
            .find(|(held, _)| held == name)
            .map(|(_, tensor)| tensor.clone())
    };
    let contexts = contexts
        .iter()
        .zip(pages)
        .map(|(context, page)| {
            let halves = match (context.is_overwrite(), context.is_content()) {
                (true, _) => (None, page.clone()),
                (false, true) => {
                    let rows = buffer(&context.name);
                    (rows.clone(), rows)
                }
                (false, false) => (None, None),
            };
            (context.name.clone(), halves.0, halves.1)
        })
        .collect();
    MediaCall {
        function: function.to_owned(),
        media: Some(Arc::clone(media)),
        index,
        ids: Some(held.ids.clone()),
        offsets: Some(held.offsets.clone()),
        contexts,
        workspace: held.workspace.clone(),
    }
}

impl Forward for MediaRunner {
    fn buckets(&self) -> Vec<Bucket> {
        Vec::new()
    }

    fn forward(&self, bucket: &Bucket) -> Result<Vec<Tensor>> {
        Err(Error::Unsupported(format!(
            "bucket {bucket} is a media call's, which runs eagerly and has no captured forward"
        )))
    }

    fn idle_inputs(&self, bucket: &Bucket, _columns: &mut [u8]) -> Result<()> {
        Err(Error::Unsupported(format!(
            "bucket {bucket} is a media call's, which has no input tensors"
        )))
    }

    fn graphs(&self) -> &Graphs {
        &self.graphs
    }
}

impl Runner for MediaRunner {
    fn functions(&self) -> &[String] {
        &self.functions
    }

    fn capturer(&self, graphs: Graphs) -> Result<Box<dyn Forward>> {
        Ok(Box::new(HostForward::new(graphs)))
    }

    fn prepare_inputs(&mut self, batch: &Batch, _tables: &BlockTables) -> Result<Bucket> {
        Err(Error::Unsupported(format!(
            "batch {} is a media call, which replays no graph",
            batch.id.0
        )))
    }

    fn execute(&mut self, batch: &Batch, _tables: &BlockTables) -> Result<BatchOutput> {
        if !batch.shape.is_media() {
            return Err(Error::Invalid(format!(
                "batch {} is a token step, which a media runner serves none of",
                batch.id.0
            )));
        }
        let function = batch.function.clone();
        let calls = batch
            .media
            .iter()
            .map(|row| {
                self.call(&function, row).or_else(|error| {
                    // Logged where it fails: the request's other ranks may wait on this one's
                    // collectives until the stall bound ends the epoch, before the call's joined
                    // output reports it.
                    tracing::warn!(
                        request = row.request.0,
                        function = %function,
                        %error,
                        "a media call failed on this rank"
                    );
                    Ok::<_, Error>(super::refused(format!(
                        "the call of `{function}` of request {} failed: {error}",
                        row.request.0
                    )))
                })
            })
            .collect::<Result<_>>()?;
        Ok(BatchOutput {
            calls,
            ..BatchOutput::default()
        })
    }

    fn write_tables(&mut self, changes: &[Change]) -> Result<()> {
        // A slot whose live pages the arena gave back holds no request: its buffers go with it.
        for change in changes {
            if change.position == 0 && change.pages.is_none() {
                self.held.remove(&change.slot);
                self.conditions.remove(&change.slot);
                self.flows.remove(&change.slot);
                self.encoding.remove(&change.slot);
            }
        }
        lock(&self.cache).apply(changes, self.stream.as_ref())
    }

    fn move_pages(
        &mut self,
        moves: &[(storage::runtime::Page, storage::runtime::Page)],
    ) -> Result<()> {
        lock(&self.cache).move_pages(moves, self.stream.as_ref())
    }
}
