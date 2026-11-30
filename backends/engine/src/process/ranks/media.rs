//! The start of a rank of a model that computes no token step: a model whose contexts are no
//! attention layer's keys and values (a diffusion pipeline, MiniMax-H3, whose requests are media
//! requests: its prompt's features and conditioning keyed by content, its latents overwritten).
//!
//! Such a rank holds the same owners as a text rank, laid out from the contexts the model
//! declares and nothing else (`crate::memory::pool::layout`):
//!
//! - its arena holds the classes of the model's overwritten contexts alone, a checkpoint after
//!   every position since no appended class sets a block size (`super::memory::block_positions`),
//!   no attention workspace and no step pages; it is sized for its request slots' live states and
//!   no more ([`ModelRunner::media_arena_units`]): a media request maps no snapshot (it computes
//!   its calls again from its first after a preemption), and the rest of a request's memory is
//!   its buffers in the media region;
//! - its runner is a media runner (`crate::runner::media`) computing the calls of the functions
//!   of the blocks that place the rank ([`ModelRunner::media_functions`]), each as a host-mode
//!   bucket of one row, which warm-up captures none of, a block of units dealing a request's
//!   units over its ranks ([`Placement`]);
//! - its region of the graph pool is the media region: what its profile run measured of one
//!   call's activations beside every slot's buffers ([`ModelRunner::media_region`]), over
//!   requests of the largest extents the deployment admits ([`ModelRunner::media_records`]).

use std::collections::BTreeMap;
use std::sync::Arc;

use anyhow::{Context as _, Result, bail};
use evoserve::request::Media;

use super::model::ModelRunner;
use crate::batch::StepMode;
use crate::package::processor::{Modules, Processors};
use crate::runner::buckets::{Bucket, Buckets};
use crate::runner::step::StepConfig;

/// How the ranks of the block that computes a function compute its calls.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) enum Placement {
    /// Every rank of a model-parallel block computes its part of each call: the block's ranks'
    /// positions in the group, ascending.
    Every(Vec<usize>),
    /// A block of units (`evoserve::model::Partition::Units`, or a block whose deployment
    /// states a distribution): each rank holds the block whole, a call of a unit
    /// (`evoserve::model::Forward::unit`) runs on the rank its unit is dealt to
    /// ([`Placement::dealt`]), and a call of no unit, a join of the units, on the block's first
    /// rank.
    Dealt {
        /// The block's name: the functions of one block deal the same units.
        block: String,
        /// The block's ranks' positions in the group, in the order the block lists them.
        ranks: Vec<usize>,
        /// The consecutive units each rank takes in a round (`units_per_rank`).
        per_rank: usize,
    },
}

impl Placement {
    /// The positions of every rank that computes some call of the function.
    pub(crate) fn ranks(&self) -> &[usize] {
        match self {
            Self::Every(ranks) | Self::Dealt { ranks, .. } => ranks,
        }
    }

    /// The positions of the ranks that compute a call of `unit` (`None` for a call of no unit).
    pub(crate) fn computing(&self, unit: Option<u32>) -> Vec<usize> {
        match (self, unit) {
            (Self::Every(ranks), _) => ranks.clone(),
            (Self::Dealt { .. }, Some(unit)) => vec![self.dealt(unit)],
            (Self::Dealt { ranks, .. }, None) => ranks.first().copied().into_iter().collect(),
        }
    }

    /// The units of one round: `per_rank` consecutive units for each rank of a dealt block, in
    /// the order the block lists its ranks; one for every rank of a model-parallel block.
    fn round(&self) -> usize {
        match self {
            Self::Every(_) => 1,
            Self::Dealt {
                ranks, per_rank, ..
            } => ranks.len().max(1) * (*per_rank).max(1),
        }
    }

    /// The position of the rank `unit` is dealt to: the rounds deal their units to the block's
    /// ranks in order, `per_rank` consecutive units each, so a round's units decode on every
    /// rank at once.
    pub(crate) fn dealt(&self, unit: u32) -> usize {
        match self {
            Self::Every(ranks) => ranks.first().copied().unwrap_or_default(),
            Self::Dealt {
                ranks, per_rank, ..
            } => {
                let within = unit as usize % self.round();
                ranks[within / (*per_rank).max(1)]
            }
        }
    }

    /// The unit whose calls the rank at `position` computes ahead when the group reaches the
    /// first call of `unit`: when `unit` begins a round, the rank's first unit of that round,
    /// which it computes beside the round's other ranks' first units instead of waiting for its
    /// calls' turn in the request's order. A rank's later units of a round, and every unit of
    /// a block of one rank, compute in their own turn: a rank's buffers hold one unit's work
    /// until a join reads it.
    pub(crate) fn ahead(&self, unit: u32, position: usize) -> Option<u32> {
        let Self::Dealt {
            ranks, per_rank, ..
        } = self
        else {
            return None;
        };
        if ranks.len() < 2 || !(unit as usize).is_multiple_of(self.round()) {
            return None;
        }
        let place = ranks.iter().position(|rank| *rank == position)?;
        u32::try_from(place * (*per_rank).max(1))
            .ok()
            .and_then(|offset| unit.checked_add(offset))
    }

    /// Whether `other` places the functions of the same dealt block: their units are one
    /// request's units, dealt alike.
    pub(crate) fn same_block(&self, other: &Self) -> bool {
        match (self, other) {
            (Self::Dealt { block, .. }, Self::Dealt { block: other, .. }) => block == other,
            _ => false,
        }
    }
}

/// Every function of the blocks `declared`, in the order they declare them, and how the ranks
/// of the group whose statement is `stated` compute each: every rank of a model-parallel block,
/// and a block of units dealt over its ranks. A function belongs to one block; one that two
/// model-parallel blocks name runs on the ranks of both.
fn function_placements(
    declared: &[evoserve::model::Block],
    stated: &BTreeMap<String, proto::config::BlockConfig>,
) -> (Vec<String>, BTreeMap<String, Placement>) {
    let mut functions: Vec<String> = Vec::new();
    let mut placements: BTreeMap<String, Placement> = BTreeMap::new();
    for block in declared {
        let placement =
            stated
                .get(&block.name)
                .map(|config| match (&block.partition, config.distribution) {
                    (evoserve::model::Partition::Units, _) | (_, Some(_)) => Placement::Dealt {
                        block: block.name.clone(),
                        ranks: config.ranks.clone(),
                        per_rank: config.rank_units(),
                    },
                    (evoserve::model::Partition::Mesh(_), None) => {
                        let mut ranks = config.ranks.clone();
                        ranks.sort_unstable();
                        Placement::Every(ranks)
                    }
                });
        for function in &block.functions {
            if !functions.contains(function) {
                functions.push(function.clone());
            }
            let Some(placement) = &placement else {
                continue;
            };
            match placements.get_mut(function) {
                None => {
                    placements.insert(function.clone(), placement.clone());
                }
                Some(Placement::Every(held)) => {
                    if let Placement::Every(ranks) = placement {
                        held.extend(ranks);
                        held.sort_unstable();
                        held.dedup();
                    }
                }
                Some(Placement::Dealt { .. }) => {}
            }
        }
    }
    (functions, placements)
}

impl ModelRunner {
    /// Every function the model's blocks compute, in the order the model declares them, and
    /// those this rank computes calls of: each function of a model-parallel block that places
    /// the rank, which every rank of the block computes its part of, and each function of a block
    /// of units that places the rank, whose calls of the units dealt to the rank it computes
    /// ([`Placement`]).
    ///
    /// A batch of a call runs on every rank of the request's group, so every rank serves every
    /// function; a rank that computes none of a call passes it. A block of units deals a
    /// request's units over its ranks and runs its joins (a clip's splice) on its first rank. A
    /// block may hold some of the group's ranks: what one call writes that a call on other ranks
    /// reads is sent to them over the group's communicator (`crate::runner::media`).
    ///
    /// # Errors
    ///
    /// A model that is not placed by blocks of its own (a model of no token step names its
    /// functions through its blocks), or a group the blocks' statement refuses.
    pub(crate) fn media_functions(&self) -> Result<(Vec<String>, Vec<String>)> {
        let declared = self.declared.as_ref().with_context(|| {
            "a model of no token step is placed by its blocks, which name its functions, and \
             this one declares none of its own"
                .to_owned()
        })?;
        let group = self
            .worker_group()
            .with_context(|| format!("the deployment states no worker group {}", self.group))?;
        let stated = super::blocks::stated(declared, group)?;
        let position = self.member.position as usize;

        let (functions, placements) = function_placements(declared, &stated);
        let computes = functions
            .iter()
            .filter(|function| {
                placements
                    .get(*function)
                    .is_some_and(|placement| placement.ranks().contains(&position))
            })
            .cloned()
            .collect();
        Ok((functions, computes))
    }

    /// How the ranks of the rank's group compute each function of the model
    /// ([`Self::media_functions`]), by function; a function no block the group states computes
    /// is absent.
    ///
    /// # Errors
    ///
    /// As [`Self::media_functions`].
    pub(crate) fn media_placements(&self) -> Result<BTreeMap<String, Placement>> {
        let declared = self
            .declared
            .as_ref()
            .context("a model of no token step is placed by its blocks")?;
        let group = self
            .worker_group()
            .with_context(|| format!("the deployment states no worker group {}", self.group))?;
        let stated = super::blocks::stated(declared, group)?;
        Ok(function_placements(declared, &stated).1)
    }

    /// The config of the runner of a rank of a model of no token step: a host-mode bucket of
    /// one row for each of its functions ([`Self::media_functions`]), its slots, and blocks of
    /// one position.
    ///
    /// # Errors
    ///
    /// As [`Self::media_functions`].
    pub(crate) fn media_config(&self) -> Result<StepConfig> {
        let (functions, _) = self.media_functions()?;
        let buckets = Buckets::new(
            functions
                .iter()
                .map(|function| Bucket::step(function.clone(), StepMode::HOST, 1, 0)),
        );
        Ok(StepConfig {
            functions,
            buckets,
            slots: self.slots(),
            page_size: 1,
            max_kv_len: self.engine_config().model.max_model_len,
            candidates: 0,
        })
    }

    /// The config of the rank's runner of `model` (step 7): the phases its buckets serve
    /// (`StepRunner::served_phases`), the rank's request slots, pages and longest sequence, and
    /// the candidates a scored row reports; or [`Self::media_config`] for a model of no token
    /// step.
    ///
    /// # Errors
    ///
    /// As [`Self::media_config`] for a model of no token step; none for a token model.
    pub(crate) fn causal_config(&self, model: &crate::package::PackageModel) -> Result<StepConfig> {
        if !super::model::computes_tokens(model) {
            return self.media_config();
        }
        Ok(self.token_config(model))
    }

    /// The model's request processors and the modules that register them: what lowers the
    /// profile run's requests and muxes a request's video.
    pub(crate) fn processors(&self) -> (Arc<Processors>, Modules) {
        let config = self.engine_config();
        (
            Arc::new(Processors::new(
                self.checkpoint(),
                self.base(),
                crate::process::video::serves(config),
            )),
            Modules::of(&config.builtins, config.package.as_ref()),
        )
    }

    /// The records of the requests of the largest extents the deployment admits, in each prompt
    /// capacity that holds them: the model's processor states the largest request of each kind
    /// of conditioning at each size the deployment serves (`Processor::dummy_requests`). What the
    /// profile run computes the rank's calls over: a call computes at its request's capacities,
    /// so these records launch every kernel a call of the deployment launches and take the most
    /// memory a request's calls and buffers take.
    ///
    /// # Errors
    ///
    /// A deployment that states no size, one the model's processor refuses, or one none of whose
    /// prompt capacities holds a request the processor admits.
    pub(crate) fn media_records(
        &self,
        processors: &Processors,
        modules: &Modules,
    ) -> Result<Vec<Arc<Media>>> {
        let config = self.engine_config();
        let served = crate::process::video::served(config, config.model.max_model_len)
            .map_err(|error| anyhow::anyhow!("reading the deployment's video sizes: {error}"))?;
        if served.sizes.is_empty() {
            bail!("the deployment serves no video size (`video_config.sizes`)");
        }
        let largest = processors
            .dummy_requests(modules, &served)
            .map_err(|error| anyhow::anyhow!("the model's processor: {error}"))?;
        if largest.is_empty() {
            bail!("the model's processor states no request the deployment admits");
        }

        capacity_records(&largest, &served.text_capacities)
    }
}

/// The records `largest` lowers to in the prompt `capacities`: each request in every capacity
/// that holds its prompt. A call's tensors over the prompt's own tokens (its ids and offsets, the
/// text encoder's rows of them) grow with the prompt, so each record's prompt fills the capacity
/// it is measured in: the processor's prompt, its last token repeated.
///
/// # Errors
///
/// No capacity holds any of `largest`: the profile sizes the region every call computes in, so
/// with no record it would measure nothing and every request's first call would find no room.
fn capacity_records(largest: &[Media], capacities: &[u32]) -> Result<Vec<Arc<Media>>> {
    let mut records = Vec::new();
    for media in largest {
        for &capacity in capacities {
            if capacity >= media.capacity.text_rows {
                let mut record = media.clone();
                record.capacity.text_rows = capacity;
                let last = record.prompt.last().copied().unwrap_or_default();
                record.prompt.resize(capacity as usize, last);
                records.push(Arc::new(record));
            }
        }
    }
    if records.is_empty() {
        let longest = largest
            .iter()
            .map(|media| media.capacity.text_rows)
            .max()
            .unwrap_or_default();
        bail!(
            "the model's processor admits requests of {longest} prompt rows, and no prompt \
             capacity of the deployment ({capacities:?}, `video_config.text_capacities` and \
             `max_model_len`) holds one"
        );
    }
    Ok(records)
}

/// What the division sizes the media runner of a rank by, whose profile run measured `measured`
/// ([`crate::runner::media::MediaRunner::profile`]): the part of its region no request slot
/// adds to, the captured state and one call's activations (the profile measures a call from an
/// empty region, as a serving call starts); the host values one call copies; one slot's buffers,
/// which the division counts per slot ([`ModelRunner::slot_storage`]), so the slots it chooses
/// are the ones whose buffers fit; and the captured state.
pub(crate) fn media_peaks(measured: crate::runner::media::Measured) -> super::memory::Peaks {
    super::memory::Peaks {
        graph: measured.peak.saturating_add(measured.state),
        inputs: measured.inputs,
        buffers: measured.buffers,
        state: measured.state,
    }
}

/// The bytes of a media runner's region for `slots` request slots: what its profile states
/// (`peaks.graph`, the captured state and one call's activations) and every slot's buffers,
/// which lie at the region's start.
pub(crate) fn media_region(peaks: &super::memory::Peaks, slots: u32) -> u64 {
    peaks
        .graph
        .saturating_add(u64::from(slots).saturating_mul(peaks.buffers))
}

#[cfg(test)]
mod tests {
    use evoserve::request::Media;

    use super::{Placement, capacity_records, media_peaks, media_region};
    use crate::memory::division;
    use crate::runner::media::Measured;

    const GB: u64 = 1 << 30;

    /// A media rank whose deployment states more running requests than its share holds the
    /// buffers of serves the slots that fit: the region one call computes in and the captured
    /// state are reserved whatever the slots, each slot adds its buffers, and the region made for
    /// the chosen slots fits the share. A share that holds every stated slot keeps them all, and
    /// one that cannot hold a single slot beside one call is refused, naming the bytes.
    #[test]
    fn a_media_rank_serves_the_slots_whose_buffers_fit_beside_one_call() {
        // The base MiniMax-H3 at 8 s, four ranks: 2 GiB of one call's activations, 1 GiB of
        // captured state, about 1 GiB of buffers a request, and 45 GiB of the quota left to the
        // rank's media region and its slots once its weights are mapped.
        let peaks = media_peaks(Measured {
            peak: 2 * GB,
            buffers: GB + GB / 25,
            inputs: 22 << 20,
            state: GB,
        });
        let left = 45 * GB;
        let stated = 128;

        let slots = |left: u64| {
            let free = division::remainder(left, &[("graph pool", peaks.graph)], 0, &[])?;
            division::request_slots::<crate::error::Error>(stated, free, |slots| {
                Ok(u64::from(slots) * peaks.buffers)
            })
        };

        let held = slots(left).unwrap();
        assert!((1..stated).contains(&held), "{held} slots of {stated}");
        assert!(media_region(&peaks, held) <= left);
        assert!(media_region(&peaks, held + 1) > left);
        assert!(media_region(&peaks, 1) >= 3 * GB + peaks.buffers);

        assert_eq!(slots(200 * GB).unwrap(), stated);

        let refused = slots(3 * GB + peaks.buffers / 2).unwrap_err().to_string();
        assert!(refused.contains("holds no request slot"), "{refused}");
    }

    /// A largest request is profiled in every prompt capacity that holds its prompt, its prompt
    /// filling the capacity; a deployment none of whose capacities holds a request the
    /// processor admits is refused, naming the request's rows and the capacities.
    #[test]
    fn a_largest_request_is_profiled_in_each_capacity_that_holds_its_prompt() {
        let request = |rows: u32| {
            let mut media = Media {
                prompt: vec![7; rows as usize],
                ..Media::default()
            };
            media.capacity.text_rows = rows;
            media
        };

        let records = capacity_records(&[request(1500)], &[1024, 2048, 4096]).unwrap();
        let extents: Vec<(u32, usize)> = records
            .iter()
            .map(|record| (record.capacity.text_rows, record.prompt.len()))
            .collect();
        assert_eq!(extents, [(2048, 2048), (4096, 4096)]);

        let refused = capacity_records(&[request(14372)], &[4096])
            .unwrap_err()
            .to_string();
        assert!(
            refused.contains("14372") && refused.contains("[4096]"),
            "{refused}"
        );
    }

    /// A dealt block of four ranks, listed out of order, one unit each a round.
    fn dealt(per_rank: usize) -> Placement {
        Placement::Dealt {
            block: "video_decoder".to_owned(),
            ranks: vec![2, 0, 3, 1],
            per_rank,
        }
    }

    /// A block of units deals each round's units to its ranks in the order it lists them,
    /// `units_per_rank` consecutive units each, and runs a call of no unit (a join) on its first
    /// rank; every rank of a model-parallel block computes each of its calls.
    #[test]
    fn a_block_of_units_deals_each_round_over_its_ranks_and_joins_on_its_first() {
        let one = dealt(1);
        let units: Vec<usize> = (0..10).map(|unit| one.dealt(unit)).collect();
        assert_eq!(units, [2, 0, 3, 1, 2, 0, 3, 1, 2, 0]);
        assert_eq!(one.computing(Some(5)), [0]);
        assert_eq!(one.computing(None), [2]);
        assert_eq!(one.ranks(), [2, 0, 3, 1]);

        let two = dealt(2);
        let units: Vec<usize> = (0..10).map(|unit| two.dealt(unit)).collect();
        assert_eq!(units, [2, 2, 0, 0, 3, 3, 1, 1, 2, 2]);

        let every = Placement::Every(vec![0, 1, 2, 3]);
        assert_eq!(every.computing(Some(5)), [0, 1, 2, 3]);
        assert_eq!(every.computing(None), [0, 1, 2, 3]);
    }

    /// At the first unit of a round, each rank of the block computes its first unit of that
    /// round ahead of its turn; no other unit begins a round, a rank outside the block computes
    /// nothing ahead, and neither does a block of one rank or a model-parallel block.
    #[test]
    fn each_rank_computes_its_first_unit_of_a_round_when_the_round_begins() {
        let one = dealt(1);
        let ahead = |placement: &Placement, unit| {
            [2, 0, 3, 1, 4].map(|position| placement.ahead(unit, position))
        };
        assert_eq!(ahead(&one, 0), [Some(0), Some(1), Some(2), Some(3), None]);
        assert_eq!(ahead(&one, 4), [Some(4), Some(5), Some(6), Some(7), None]);
        assert_eq!(ahead(&one, 5), [None; 5]);

        // Two consecutive units each: a round of eight, each rank's first of its two ahead.
        let two = dealt(2);
        assert_eq!(
            ahead(&two, 8),
            [Some(8), Some(10), Some(12), Some(14), None]
        );
        assert_eq!(ahead(&two, 4), [None; 5]);

        let alone = Placement::Dealt {
            block: "video_decoder".to_owned(),
            ranks: vec![0],
            per_rank: 1,
        };
        assert_eq!(alone.ahead(0, 0), None);
        assert_eq!(Placement::Every(vec![0, 1]).ahead(0, 0), None);
    }
}
