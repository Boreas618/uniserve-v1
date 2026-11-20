//! A rank's place in its deployment's parallel shape.

use anyhow::{Context as _, Result, bail};
use nn::Split;
use nn::family::{Projection, SequenceSplit};
use proto::config::{BlockConfig, HeadProjection, SequenceParallel, WorkerGroupConfig};
use uniserve::video::Phase;

use super::model::{Collective, ModelRunner, parallel_order};
use crate::package::video_api::{
    DenoiserSplit, GATHER_AXIS, LAYER_AXIS, TENSOR_AXIS, ULYSSES_AXIS,
};

impl ModelRunner {
    /// The denoiser's partition and the text encoder's tensor split of this rank, as the
    /// deployment page states them for the blocks of the checkpoint's pipeline that denoise and
    /// that encode prompts: its own group's, at its position there.
    pub(crate) fn video_split(&self) -> Result<(DenoiserSplit, Split)> {
        let pipeline = self.pipeline()?;
        let denoisers: Vec<&str> = pipeline
            .serving(Phase::Denoise)
            .map(|block| block.name.as_str())
            .collect();
        let text_encoder = pipeline
            .serving(Phase::TextEncode)
            .next()
            .map(|block| block.name.as_str())
            .context("the pipeline declares no block that encodes prompts")?;
        video_split(
            self.capability_groups(),
            &self.group,
            u32::try_from(self.position()?).context("a rank past what the protocol numbers")?,
            Split::new(self.mapping.tensor_parallel, self.mapping.tensor_rank)?,
            self.world_size,
            &denoisers,
            text_encoder,
        )
    }

    /// The epoch's worker groups when they partition the model by capability, that is when some
    /// group places a block other than the whole model ([`proto::config::DEFAULT_BLOCK`]).
    pub(super) fn capability_groups(&self) -> Option<&[WorkerGroupConfig]> {
        let groups = &self.engine_config().parallel.worker_groups;
        groups
            .iter()
            .any(|group| {
                group
                    .blocks
                    .keys()
                    .any(|name| name != proto::config::DEFAULT_BLOCK)
            })
            .then_some(groups.as_slice())
    }
}

/// This rank's place in the denoiser's partition and the text encoder's tensor split, as the
/// deployment page states them.
pub(super) fn video_split(
    groups: Option<&[WorkerGroupConfig]>,
    group: &str,
    rank: u32,
    tensor: Split,
    world_size: usize,
    denoisers: &[&str],
    text_encoder: &str,
) -> Result<(DenoiserSplit, Split)> {
    let tensor_parallel = tensor.size() as usize;
    let tensor_rank = tensor.rank() as usize;
    let rank = usize::try_from(rank).context("a rank number the process addresses")?;
    let split = |size: usize, rank: usize| -> Result<Split> {
        Ok(Split::new(
            u32::try_from(size).context("a split wider than the protocol addresses")?,
            u32::try_from(rank).context("a split rank the protocol addresses")?,
        )?)
    };
    let denoiser = denoisers.first().copied().unwrap_or_default();
    let Some(groups) = groups else {
        if world_size == 1 {
            return Ok((DenoiserSplit::WHOLE, Split::WHOLE));
        }
        bail!(
            "this deployment places the whole model on its groups and serves {world_size} ranks, so \
             no sequence degree is stated for them: a deployment file that places the {denoiser:?} \
             block states a rank's group and its split"
        );
    };
    let named = groups.iter().find(|candidate| candidate.id.0 == group);
    let placing: Vec<&WorkerGroupConfig> = groups
        .iter()
        .filter(|candidate| {
            denoisers
                .iter()
                .any(|block| candidate.blocks.contains_key(*block))
        })
        .collect();
    let placed = match (named, placing.as_slice()) {
        (Some(named), _) => named,
        (None, [only]) => *only,
        (None, []) => {
            bail!(
                "the launch file states worker group {group:?} and the deployment page places \
                 neither it nor a group that places {denoiser:?}: the page places {}",
                groups
                    .iter()
                    .map(|group| format!("{:?}", group.id.0))
                    .collect::<Vec<_>>()
                    .join(", ")
            )
        }
        (None, many) => {
            bail!(
                "this rank serves worker group {group:?}, which the deployment does not place, \
                 and {} groups place {denoiser:?} ({}): one partition needs one of them",
                many.len(),
                many.iter()
                    .map(|group| format!("{:?}", group.id.0))
                    .collect::<Vec<_>>()
                    .join(", ")
            )
        }
    };
    let (tensor_parallel, tensor_rank) = match placed.blocks.get(text_encoder) {
        Some(text) if text.tensor_parallel_size > 1 => {
            let position = if text.ranks.is_empty() {
                Some(rank)
            } else {
                text.ranks.iter().position(|member| *member == rank)
            };
            match position {
                Some(position) => (text.tensor_parallel_size, position),
                None => (1, 0),
            }
        }
        _ => (tensor_parallel, tensor_rank),
    };
    let text = split(tensor_parallel, tensor_rank)?;

    let network = placed
        .blocks
        .iter()
        .find(|(name, _)| denoisers.contains(&name.as_str()));
    let local = |block: &proto::config::BlockConfig| {
        matches!(
            block.sequence_parallel,
            proto::config::SequenceParallel::Local
        )
    };
    if let Some((other, _)) = placed
        .blocks
        .iter()
        .find(|(name, block)| !local(block) && network.is_none_or(|(network, _)| network != *name))
    {
        bail!(
            "worker group {group:?} states a sequence split on block {other:?}, and only the \
             denoiser's block ({}) splits its sequence",
            network.map_or(denoiser, |(name, _)| name.as_str())
        );
    }
    let Some((name, block)) = network else {
        return Ok((DenoiserSplit::WHOLE, text));
    };

    let place = if block.ranks.is_empty() {
        Some(rank)
    } else {
        block.ranks.iter().position(|member| *member == rank)
    };
    let Some(place) = place else {
        return Ok((DenoiserSplit::WHOLE, text));
    };

    let (degrees, strides) = denoiser_axes(block);
    let [ulysses, gather, tensor, layers] = degrees;
    let projection = match &block.sequence_parallel {
        proto::config::SequenceParallel::Ulysses { projection, .. } => head_projection(*projection),
        proto::config::SequenceParallel::Hybrid { .. } => Projection::Gather,
        proto::config::SequenceParallel::Local
        | proto::config::SequenceParallel::Allgather { .. } => Projection::Exchange,
    };
    let width = [ulysses, gather, tensor, layers]
        .iter()
        .try_fold(1_usize, |product, degree| product.checked_mul(*degree))
        .filter(|width| *width > 0)
        .context("the denoiser's degrees multiply past what a block numbers")?;
    let members = if block.ranks.is_empty() {
        placed.ranks.len()
    } else {
        block.ranks.len()
    };
    if members != width || place >= width {
        bail!(
            "block {name:?} of worker group {group:?} holds {members} ranks, and its degrees \
             (Ulysses {ulysses}, all-gather {gather}, tensor {tensor}, layers {layers}) number \
             {width}"
        );
    }

    let coordinate = |axis: usize| (place / strides[axis]) % degrees[axis];
    Ok((
        DenoiserSplit {
            ulysses: SequenceSplit {
                split: split(ulysses, coordinate(ULYSSES_AXIS))?,
                projection,
            },
            gather: split(gather, coordinate(GATHER_AXIS))?,
            tensor: split(tensor, coordinate(TENSOR_AXIS))?,
            layers: split(layers, coordinate(LAYER_AXIS))?,
        },
        text,
    ))
}

/// A denoiser block's degree along each axis of its partition, in the order the denoiser
/// addresses them (Ulysses, all-gather, tensor, layers), and the stride between consecutive
/// coordinates of each.
pub(super) fn denoiser_axes(block: &BlockConfig) -> ([usize; 4], [usize; 4]) {
    let (ulysses, gather) = match block.sequence_parallel {
        proto::config::SequenceParallel::Local => (1, 1),
        proto::config::SequenceParallel::Ulysses { ulysses_degree, .. } => (ulysses_degree, 1),
        proto::config::SequenceParallel::Allgather { allgather_degree } => (1, allgather_degree),
        proto::config::SequenceParallel::Hybrid {
            ulysses_degree,
            allgather_degree,
        } => (ulysses_degree, allgather_degree),
    };
    let tensor = block.tensor_parallel_size;

    let degrees = [ulysses, gather, tensor, block.pipeline_parallel_size];
    let strides = [
        1,
        ulysses.saturating_mul(tensor),
        ulysses,
        ulysses.saturating_mul(tensor).saturating_mul(gather),
    ];
    (degrees, strides)
}

/// The head projection a deployment states for a Ulysses split, as a model takes it.
pub(super) fn head_projection(stated: HeadProjection) -> Projection {
    match stated {
        HeadProjection::Gather => Projection::Gather,
        HeadProjection::Exchange => Projection::Exchange,
    }
}

impl ModelRunner {
    /// Refuses a text deployment whose serving groups do not split the model alike, or that
    /// splits it over pipeline stages or sequence members beside an expert union of
    /// `union_ranks` members: the session states one KV unit
    /// layout for every group, from the first rank's cache, and a prefill group's rank hands its
    /// units to the decode group's rank of the same position.
    ///
    /// # Errors
    ///
    /// Two serving groups whose `model` blocks state other degrees, or a pipeline or sequence
    /// split in an expert union.
    pub(super) fn check_text_groups(&self, union_ranks: u32) -> Result<()> {
        let groups = &self.engine_config().parallel.worker_groups;
        let degrees = |group: &WorkerGroupConfig| {
            group
                .blocks
                .get(proto::config::DEFAULT_BLOCK)
                .map(|block| {
                    (
                        block.tensor_parallel_size,
                        block.pipeline_parallel_size,
                        block.sequence_parallel.clone(),
                    )
                })
                .unwrap_or((1, 1, SequenceParallel::Local))
        };
        let mut serving = groups.iter().filter(|group| group.role.serves_requests());
        let Some(first) = serving.next() else {
            return Ok(());
        };
        let stated = degrees(first);
        if let Some(other) = serving.find(|group| degrees(group) != stated) {
            bail!(
                "worker groups {} and {} split the model as {:?} and {:?}: every group of a text \
                 deployment splits it alike, since its ranks lay their cache units out alike",
                first.id,
                other.id,
                stated,
                degrees(other)
            );
        }
        let (_, pipeline, sequence) = &stated;
        if union_ranks > 1 && (*pipeline > 1 || *sequence != SequenceParallel::Local) {
            bail!(
                "a deployment that splits its model over {pipeline} pipeline stages or the \
                 sequence split {sequence:?} and exchanges its experts over {union_ranks} ranks: \
                 pipeline and sequence groups are not served in an expert union"
            );
        }
        Ok(())
    }

    /// This model runner as the deployment's rank `rank` in the text group that places it: its
    /// group, its position in the group's parallel order (`parallel_order`) and its split along
    /// the group's one axis. The group's `model` block
    /// states its degrees, of which one is the group's rank count and the others one.
    ///
    /// # Errors
    ///
    /// When no group places the rank, its `model` block does not hold it, its degrees are not
    /// one axis of the group's ranks, or it states a sequence split other than Ulysses or an
    /// overlapped projection step.
    pub(super) fn placed(&self, rank: u32) -> Result<Self> {
        let groups = &self.engine_config().parallel.worker_groups;
        let (index, member) =
            WorkerGroupConfig::place_rank(groups, rank as usize).with_context(|| {
                format!("the deployment's worker groups place no rank {rank} for this process")
            })?;
        let group = &groups[index];
        let ranks = group.ranks.len();
        let whole = BlockConfig::parallel((0..ranks).collect());
        let block = group
            .blocks
            .get(proto::config::DEFAULT_BLOCK)
            .unwrap_or(&whole);

        let (sequence, projection) = match &block.sequence_parallel {
            SequenceParallel::Local => (1, Projection::Gather),
            SequenceParallel::Ulysses {
                ulysses_degree,
                projection,
                projection_rows,
            } => {
                if let Some(rows) = projection_rows {
                    bail!(
                        "worker group {} states `projection_rows = {rows}`, an overlapped \
                         exchange step: a text group exchanges every row of a projection at once",
                        group.id
                    );
                }
                (*ulysses_degree, head_projection(*projection))
            }
            other => bail!(
                "worker group {} states the sequence split {other:?}: a text group splits its \
                 sequence over Ulysses members alone",
                group.id
            ),
        };
        let degrees = [
            block.tensor_parallel_size,
            block.pipeline_parallel_size,
            sequence,
        ];
        let axes = degrees.iter().filter(|degree| **degree > 1).count();
        if axes > 1 || degrees.iter().product::<usize>() != ranks {
            bail!(
                "worker group {} places {ranks} ranks and its `{}` block states tensor, pipeline \
                 and sequence degrees {degrees:?}: a text group's ranks are one parallel group \
                 along one axis",
                group.id,
                proto::config::DEFAULT_BLOCK
            );
        }
        // Expert parallelism outside an expert union shards a group's routed experts over its
        // tensor-parallel ranks; a group split along its pipeline or its sequence has none.
        if self.mapping.group_experts && block.tensor_parallel_size == 1 && ranks > 1 {
            bail!(
                "worker group {} splits its model over pipeline and sequence degrees ({}, {}) \
                 with `moe_config.expert_parallel`: expert parallelism shards a group's routed \
                 experts over its tensor-parallel ranks, or over an expert union of one-rank \
                 schedulers or dedicated expert workers",
                group.id,
                block.pipeline_parallel_size,
                sequence
            );
        }
        // The stages of a pipeline meet on the host before each handoff an eager forward makes
        // (`crate::process::ranks`, `pipeline_meetings`), at a barrier of one process.
        if block.pipeline_parallel_size > 1
            && group
                .ranks
                .iter()
                .any(|placed| placed.host != group.ranks[0].host)
        {
            bail!(
                "worker group {} places its pipeline stages on more than one host: a pipeline \
                 group's stages are ranks of one process, which meet on the host before each \
                 handoff of an eager forward",
                group.id
            );
        }
        let position = parallel_order(group)
            .iter()
            .position(|held| *held == member)
            .with_context(|| {
                format!(
                    "the `{}` block of worker group {} holds ranks {:?}, not its rank {member}",
                    proto::config::DEFAULT_BLOCK,
                    group.id,
                    block.ranks
                )
            })?;
        let position =
            u32::try_from(position).context("a group wider than the protocol addresses")?;
        let along = |degree: usize| -> Result<Split> {
            let size =
                u32::try_from(degree).context("a degree wider than the protocol addresses")?;
            Ok(Split::new(size, if size > 1 { position } else { 0 })?)
        };
        let (tensor, pipeline, sequence) = (
            along(block.tensor_parallel_size)?,
            along(block.pipeline_parallel_size)?,
            along(sequence)?,
        );

        let mut placed = self.clone();
        placed.rank = rank;
        placed.group = group.id.0.clone();
        placed.world_size = ranks;
        placed.mapping.tensor_parallel = tensor.size();
        placed.mapping.tensor_rank = tensor.rank();
        placed.mapping.pipeline_parallel = pipeline.size();
        placed.mapping.pipeline_rank = pipeline.rank();
        placed.mapping.sequence = SequenceSplit {
            split: sequence,
            projection,
        };
        placed.mapping.position = position;
        Ok(placed)
    }

    /// The parallel groups of a deployment whose ranks are each one group's
    /// ([`Self::ranks`]), with this rank's place among them: every worker group of more than one
    /// rank, its ranks as members of the host group, whose members are the deployment's ranks,
    /// in the group's parallel order (`parallel_order`), so a rank's place in its communicator is
    /// its position. `None` for a member of an expert union, whose tensor group is the parallel
    /// shape's over the whole host group.
    ///
    /// # Errors
    ///
    /// As [`Self::placed`] fails for this rank.
    pub(crate) fn parallel_groups(&self) -> Result<Option<Collective>> {
        if self.is_video() || self.union.is_some() {
            return Ok(None);
        }
        let groups = &self.engine_config().parallel.worker_groups;
        let firsts = WorkerGroupConfig::first_ranks(groups);
        let members: Vec<Vec<usize>> = firsts
            .iter()
            .zip(groups)
            .map(|(first, group)| {
                parallel_order(group)
                    .into_iter()
                    .map(|member| first + member)
                    .collect()
            })
            .collect();
        let placed = self.placed(self.rank)?;
        let (group, _) =
            WorkerGroupConfig::place_rank(groups, self.rank as usize).with_context(|| {
                format!("the deployment's worker groups place no rank {}", self.rank)
            })?;
        Ok(Some(Collective {
            groups: members,
            member: Some((group, placed.mapping.position as usize)),
        }))
    }
}
