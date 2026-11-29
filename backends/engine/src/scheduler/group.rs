//! The worker groups a scheduler places requests on (the architecture documentation
//! `WorkerGroup` and `Capacity`).

use std::collections::BTreeSet;
use std::num::NonZeroUsize;

use proto::config::{SchedulerConfig, WorkerGroupConfig, WorkerGroupRole};
use proto::request::GenerationFeatures;
use storage::runtime::{self, GroupId};

use crate::batch::Capacity;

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
    /// The batches submitted to the group so far: the sequence of its last batch, which a
    /// `Grow` that its next batch writes is stamped after.
    pub submitted: u64,
    /// The batches submitted whose output has not returned.
    pub in_flight: u32,
    /// Batches of launched steps the group's queue has no place for yet, in launch order: each
    /// is submitted once a batch of the group returns (`config.queue_depth` on the device).
    pub queued: std::collections::VecDeque<crate::batch::Batch>,
}

impl WorkerGroup {
    /// A group with nothing placed on it and nothing in flight.
    pub(crate) fn new(
        config: WorkerGroupConfig,
        capacity: Capacity,
        layout: runtime::Group,
    ) -> Self {
        Self {
            config,
            capacity,
            layout,
            held: 0,
            submitted: 0,
            in_flight: 0,
            queued: std::collections::VecDeque::new(),
        }
    }

    /// The number the session gives the group.
    pub(crate) fn id(&self) -> GroupId {
        self.layout.id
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

/// `config` with its limits lowered to what `groups`' workers hold, once the deployment passes
/// the startup checks (SD §7.1).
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
