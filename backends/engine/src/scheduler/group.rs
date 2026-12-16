//! The worker groups a scheduler places requests on (the architecture documentation
//! `WorkerGroup` and `Capacity`).

use std::collections::BTreeSet;
use std::num::NonZeroUsize;

use hlse_core::contexts::{ContextDecl, Kind};
use proto::config::{SchedulerConfig, WorkerGroupConfig, WorkerGroupRole};
use proto::request::GenerationFeatures;
use storage::runtime::{self, GroupId};

use crate::batch::Capacity;
use crate::storage::pool::StepChunks;

use super::types::{Error, ceilings};

/// One worker group of a scheduler.
#[derive(Clone, Debug)]
pub(crate) struct WorkerGroup {
    /// The group as the deployment configures it: its role, ranks and queue depth.
    pub config: WorkerGroupConfig,
    /// What the group's workers serve, as they stated it once they were ready.
    pub capacity: Capacity,
    /// The group as the epoch's session with the buffer pool states it.
    pub layout: runtime::Group,
    /// The requests the serving machine holds on the group (its slots in use).
    pub held: u32,
    /// The rows of the group's `slots` region a new owner may be placed on: the units the engine
    /// last stated for the region (`Message::Resize`, which states no more than the leading slots
    /// whose step pages every rank maps), within what the region reached and `capacity.slots`.
    /// The buffer pool places a new owner on any row of the region, so this bound is a leading
    /// run of rows; which rows past it an owner attached earlier may use is
    /// [`Self::step_chunks`]'s answer.
    pub mapped_slots: u32,
    /// The step-page chunks every rank of the group maps, as the engine last stated them
    /// (`Message::StepChunks`); `None` before the first statement, when a row is backed exactly
    /// when it lies within [`Self::mapped_slots`]. Chunks are mapped and released one by one, so
    /// an owner attached before the bound was stated (an epoch update's pre-copy holder) may be
    /// batched on a row past the bound once the chunk of that row is mapped.
    pub step_chunks: Option<StepChunks>,
    /// The chunks of the group's step pages the scheduler asked the engine to map
    /// (`Output::MapStepChunks`) that are not mapped yet: each chunk is asked once until a
    /// statement shows it mapped or the mapping fails.
    pub asked_chunks: BTreeSet<u32>,
    /// The chunks whose last `Output::MapStepChunks` failed (e.g. GPU quota refused): suppressed
    /// until an arena resize or owner detach frees room so the scheduler does not spin.
    pub refused_chunks: BTreeSet<u32>,
    /// The chunks a drain reported vacant (`Output::VacantStepChunks`): each is reported once per
    /// drain, and the set empties once the scheduler no longer drains.
    pub vacated_chunks: BTreeSet<u32>,
    /// The rows the group's `slots` region holds past `mapped_slots`, as the pool last answered:
    /// rows whose owners keep the region from shrinking to the bound. They are owners attached
    /// before the bound was stated (an epoch update's pre-copy holders, attached before the
    /// promotion) and owners a drain lent, whose rows stand until their lends end.
    pub unbacked_rows: u32,
    /// The batches submitted to the group so far: the sequence of its last batch, which a
    /// `Grow` that its next batch writes is stamped after.
    pub submitted: u64,
    /// The batches submitted whose output has not returned.
    pub in_flight: u32,
    /// Whether this group was last reported active (`in_flight > 0` with real batches) to
    /// [`Executor::set_group_active`] so expert-union workers defer fallback joins while busy.
    pub reported_active: bool,
    /// Batches of launched steps the group's queue has no place for yet, in launch order: each
    /// is submitted once a batch of the group returns (`config.queue_depth` on the device).
    pub queued: std::collections::VecDeque<crate::batch::ScheduleOutput>,
}

impl WorkerGroup {
    /// A group with nothing placed on it and nothing in flight.
    pub(crate) fn new(
        config: WorkerGroupConfig,
        capacity: Capacity,
        layout: runtime::Group,
    ) -> Self {
        let mapped_slots = capacity.slots;
        Self {
            config,
            capacity,
            layout,
            held: 0,
            mapped_slots,
            step_chunks: None,
            asked_chunks: BTreeSet::new(),
            refused_chunks: BTreeSet::new(),
            vacated_chunks: BTreeSet::new(),
            unbacked_rows: 0,
            submitted: 0,
            in_flight: 0,
            reported_active: false,
            queued: std::collections::VecDeque::new(),
        }
    }

    /// The number the session gives the group.
    pub(crate) fn id(&self) -> GroupId {
        self.layout.id
    }

    /// Whether every rank of the group maps the step pages of 1-based request slot `slot`, so a
    /// batch may address its row: its chunk is mapped, or, before the engine stated the chunks,
    /// the row lies within [`Self::mapped_slots`].
    pub(crate) fn backs(&self, slot: u32) -> bool {
        match &self.step_chunks {
            Some(chunks) => chunks.backs(slot),
            None => slot <= self.mapped_slots,
        }
    }

    /// The chunk of 1-based request slot `slot` that the engine has to map before a batch may
    /// address the row; `None` when the row is backed, or when the engine has not stated the
    /// group's chunks yet, before which the scheduler knows no chunk to ask for.
    pub(crate) fn unmapped_chunk(&self, slot: u32) -> Option<u32> {
        let chunks = self.step_chunks.as_ref()?;
        chunks
            .chunk_of(slot)
            .filter(|chunk| !chunks.mapped.contains(chunk))
    }

    /// All unmapped, unasked, and unrefused leading step-page chunks required to grow
    /// `leading_slots` up to `needed_slots`, in ascending chunk order.
    pub(crate) fn unmapped_leading_chunks(&self, needed_slots: u32) -> Vec<u32> {
        let Some(chunks) = self.step_chunks.as_ref() else {
            return Vec::new();
        };
        if chunks.slots_per_chunk == 0 || chunks.leading_slots() >= needed_slots {
            return Vec::new();
        }
        let target_chunks = needed_slots
            .div_ceil(chunks.slots_per_chunk)
            .min(chunks.total);
        (0..target_chunks)
            .filter(|chunk| {
                !chunks.mapped.contains(chunk)
                    && !self.asked_chunks.contains(chunk)
                    && !self.refused_chunks.contains(chunk)
            })
            .collect()
    }

    /// Takes the engine's statement of the step-page chunks every rank of the group maps
    /// (`Message::StepChunks`): a chunk asked for and now mapped is no longer outstanding.
    pub(crate) fn set_step_chunks(&mut self, chunks: StepChunks) {
        self.asked_chunks
            .retain(|chunk| !chunks.mapped.contains(chunk));
        self.refused_chunks
            .retain(|chunk| !chunks.mapped.contains(chunk));
        self.step_chunks = Some(chunks);
    }

    /// Records that an in-flight `Output::MapStepChunks` for `chunks` failed, releasing the
    /// in-flight guard and suppressing immediate retries until room changes.
    pub(crate) fn fail_step_chunks(&mut self, chunks: &[u32]) {
        for &chunk in chunks {
            self.asked_chunks.remove(&chunk);
            self.refused_chunks.insert(chunk);
        }
    }

    /// Allows previously refused step-page chunks to be asked again after room changes.
    pub(crate) fn clear_refused_chunks(&mut self) {
        self.refused_chunks.clear();
    }

    /// The owners the group holds at once while another may be attached: its step-page-backed
    /// slots, and none while its region holds a row past them. The pool gives a new owner the
    /// row given back last, so once such a row comes free a new owner could take it; the region
    /// gives the free ones up first ([`Self::unbacked_rows`]).
    pub(crate) fn open_slots(&self) -> u32 {
        if self.unbacked_rows > 0 {
            0
        } else {
            self.mapped_slots
        }
    }

    /// The sequence of the group's last batch whose output returned. The batches reach the
    /// executor in the order they leave `queued`, which numbers them `1, 2, ...` in that order,
    /// and return in it; the group's `completed` word has passed a batch by the time its output
    /// is read, so a request stamped at or below this sequence names nothing a batch still
    /// addresses.
    pub(crate) fn returned(&self) -> u64 {
        let passed = self.submitted.saturating_sub(self.queued.len() as u64);
        passed.saturating_sub(u64::from(self.in_flight))
    }

    /// The regions the group's owners take pages of `class` from, by number; empty for a class
    /// the group lacks.
    pub(crate) fn regions(&self, class: u8) -> &[u8] {
        self.layout
            .regions
            .get(usize::from(class))
            .map_or(&[], Vec::as_slice)
    }

    /// Whether the group runs calls of `function`: its workers stated the function, and its role
    /// allows it.
    pub(crate) fn serves(&self, function: &str) -> bool {
        self.config.role == WorkerGroupRole::Model && self.capacity.serves(function)
    }
}

/// The generation features the groups serve: text generation where a group ingests prompts and
/// a group computes tokens, and vision encoding where a group that ingests prompts also encodes
/// images with a vision encoder, on the stream of the prefill that reads them. Latent encodings
/// are not served.
pub(super) fn served_features(groups: &[WorkerGroup]) -> GenerationFeatures {
    let ingests = groups
        .iter()
        .any(|group| group.capacity.ingest_function().is_some());
    let progresses = groups
        .iter()
        .any(|group| group.capacity.progress_function().is_some());
    if !(ingests && progresses) {
        return GenerationFeatures::empty();
    }
    let encodes = groups.iter().any(|group| {
        group.capacity.ingest_function().is_some()
            && group
                .capacity
                .encoder_function(proto::request::ImageEncoder::Vision)
                .is_some()
    });
    if encodes {
        GenerationFeatures::UNDERSTANDING | GenerationFeatures::VISION_ENCODE
    } else {
        GenerationFeatures::UNDERSTANDING
    }
}

/// `config` with its limits lowered to what `groups`' workers hold, once the deployment passes the
/// startup checks.
///
/// # Errors
///
/// [`Error::InvalidRequest`] naming the first check the deployment fails.
pub(super) fn resolved(
    mut config: SchedulerConfig,
    groups: &[WorkerGroup],
) -> Result<SchedulerConfig, Error> {
    if groups.is_empty() {
        return Err(Error::InvalidRequest(
            "the workers state no worker group to schedule on".into(),
        ));
    }

    let sequences = |group: &&WorkerGroup| group.capacity.serves_tokens();
    if let Some(group) = groups
        .iter()
        .filter(sequences)
        .find(|group| group.capacity.max_model_len == 0)
    {
        return Err(Error::InvalidRequest(format!(
            "worker group {} runs token sequences and states no longest sequence",
            group.config.id.0
        )));
    }

    if let Some(slots) = slots(groups) {
        let slots = usize::try_from(slots).unwrap_or(usize::MAX);
        config.max_running_requests = config.max_running_requests.min(slots).max(1);
    }

    let ceilings = ceilings(groups.iter().map(|group| &group.capacity));
    let tokens = usize::try_from(ceilings.tokens).unwrap_or(usize::MAX);
    config.max_num_batched_tokens = config.max_num_batched_tokens.clamp(1, tokens.max(1));
    if let Some(rows) = NonZeroUsize::new(ceilings.rows) {
        config.max_batch = config.max_batch.min(rows);
    }
    Ok(config)
}

/// The requests `groups` hold slots for at once: per function some group serves, the slots of the
/// groups that serve it together (replicas of a stage each hold their own), and the least of
/// those over the functions, since a request holds a slot in a group of every function it runs.
/// `None` when no group serves any function.
pub(super) fn slots(groups: &[WorkerGroup]) -> Option<u32> {
    let functions: BTreeSet<&str> = groups
        .iter()
        .filter(|group| group.config.role == WorkerGroupRole::Model)
        .flat_map(|group| group.capacity.functions.keys().map(String::as_str))
        .collect();
    functions
        .into_iter()
        .filter_map(|function| {
            groups
                .iter()
                .filter(|group| group.serves(function))
                .map(|group| group.capacity.slots)
                .reduce(u32::saturating_add)
        })
        .min()
}

/// What [`declarations`] states: the machine's context declarations, the class of each context,
/// the overwritten contexts' classes, and the positions of a block.
pub(super) type Declared = (Vec<ContextDecl>, Vec<u8>, Vec<u8>, usize);

/// The machine's declarations of the model's contexts: one per context class of the session
/// (`classes`), in class order, with the retention the workers state for its cache group
/// (`capacity`); the class of each context, the overwritten contexts' classes, and the positions
/// of a block, which every appended class shares.
///
/// # Errors
///
/// [`Error::InvalidRequest`] when the appended classes state different block sizes.
pub(super) fn declarations(
    classes: &[runtime::Class],
    capacity: &Capacity,
) -> Result<Declared, Error> {
    let mut decls = Vec::new();
    let mut contexts = Vec::new();
    let mut overwritten = Vec::new();
    let mut block_size: Option<u32> = None;
    for (number, class) in classes.iter().enumerate() {
        let Some(context) = class.context else {
            continue;
        };
        let number = u8::try_from(number)
            .map_err(|_| Error::InvalidRequest("more than 256 context classes".into()))?;
        let mut decl = capacity
            .cache_groups
            .get(usize::from(number))
            .map(|(decl, _)| decl.clone())
            .unwrap_or_default();
        let bytes: u64 = class.pages.iter().map(|(bytes, _)| *bytes).sum();
        let (kind, per_position) = match context {
            runtime::Context::Appended { positions } => {
                if block_size.is_some_and(|known| known != positions) {
                    return Err(Error::InvalidRequest(format!(
                        "context class {number} holds {positions} positions a block and another \
                         class {}",
                        block_size.unwrap_or(0)
                    )));
                }
                block_size = Some(positions);
                (Kind::Append, bytes / u64::from(positions.max(1)))
            }
            runtime::Context::Overwritten => {
                overwritten.push(number);
                (Kind::Overwrite, bytes)
            }
        };
        if decl.name.is_empty() {
            decl.name = format!("class{number}");
        }
        decl.kind = kind;
        decl.bytes_per_position = per_position;
        decl.ahead = 0;
        if kind != Kind::Append {
            decl.after = 0;
        }
        decls.push(decl);
        contexts.push(number);
    }
    Ok((
        decls,
        contexts,
        overwritten,
        block_size.unwrap_or(1) as usize,
    ))
}
