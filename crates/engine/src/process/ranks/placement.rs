//! A rank's place in its deployment's parallel shape.

use anyhow::{Context as _, Result, bail};
use nn::Split;
use nn::family::{
    DenoiserSplit, GATHER_AXIS, LAYER_AXIS, Model, Projection, SequenceSplit, TENSOR_AXIS,
    ULYSSES_AXIS,
};
use proto::config::{BlockConfig, HeadProjection, SequenceParallel, WorkerGroupConfig};

use crate::batch::Phase;

use super::model::{Collective, ModelRunner, parallel_order};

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
    ///
    /// The command-line shorthand places the whole model on every group, and a deployment file may
    /// as well. Such a deployment states no block to split, so it states no sequence degree and
    /// chooses no network of a checkpoint that holds two.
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
///
/// **The page is the one statement of the parallel shape, and this reads it rather than a second
/// copy.** A main process knows its own devices and its rank number, and the build config states the
/// tensor-parallel width; the denoiser's degrees and the head projection are the deployment file's,
/// written beside the block they split. So the group is found by the name the launch states, its
/// denoiser block is read, and the rank's place in that block's order is its coordinate on each
/// degree ([`DenoiserSplit`]: the Ulysses degree fastest, then the tensor degree, then the
/// all-gather degree, the layer degree slowest).
///
/// It refuses what would otherwise be assumed: a sequence split on another block than the
/// denoiser's, and a denoiser block whose ranks do not number its degrees' product.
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
    // A deployment that places the whole model states no block to split. With one rank there is no
    // other rank for a shape to disagree with, so the width the build config states is the whole of it.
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
    // **The name the launch states is the daemon's process group, not the page's id.** Every engine's
    // main process is launched into one process group (`ENGINE_GROUP = "engine"`), which is the
    // epoch's bookkeeping name, while the page names the groups it places (`model`, `text`, `flow`).
    // A rank that looked itself up by the name it was launched under found neither and refused - so
    // the name is preferred when the page has it, and otherwise the page is asked the question it can
    // response: **which group places this class's block?** A media rank serves the denoiser, and a
    // group that places no transformer is another engine's.
    let named = groups.iter().find(|candidate| candidate.id.0 == group);
    let placing: Vec<&WorkerGroupConfig> = groups
        .iter()
        .filter(|candidate| {
            denoisers
                .iter()
                .any(|block| candidate.blocks.contains_key(*block))
        })
        .collect();
    // Both sides as a pair in either refusal: the launch's name is the daemon's process label and the
    // page's ids are the deployment's groups, and a reader who sees only one side cannot tell which
    // of the two statements to correct.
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
    // The page states the text encoder's degree beside it, so the group's width is the page's and
    // the rank's place in it is the rank's place in the block. A rank the block does not hold, a
    // denoising rank beside a text encoder split over fewer ranks, loads no part of the encoder
    // (`ModelRunner::stages`): its split is the whole, which nothing it loads reads.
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

    // The one block a sequence splits is the denoiser's: a split stated on another would serve
    // it at degree one on every member.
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

    // A block that states no member list holds every rank of its replica, so a rank's place in it
    // is the rank's own ordinal. A rank outside the block loads no part of the denoiser.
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
        // A hybrid split states no projection, and its Ulysses members gather, as an omitted
        // mode does.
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

    // The rank's coordinate on each axis.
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
/// addresses them (`nn::family::ULYSSES_AXIS` and after: Ulysses, all-gather, tensor, layers),
/// and the distance in the block's order between two consecutive coordinates of each: the
/// Ulysses degree varies fastest, then the tensor degree, then the all-gather degree, and the
/// layer degree slowest ([`DenoiserSplit`]). A caller refuses a degree of zero.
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
    /// `union_ranks` members (`specs/engine-worker-port.md` §7.1): the session states one KV unit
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
    /// the group's one axis (`specs/engine-worker-port.md` §7.1). The group's `model` block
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
                         exchange step of the video denoiser's: a text group exchanges every row \
                         of a projection at once",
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

    /// The parallel groups of a text deployment whose ranks are each one group's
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
        if !matches!(self.family.model, Model::Text) || self.union.is_some() {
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

#[cfg(test)]
mod tests {
    use super::*;

    /// [`video_split`] for a checkpoint whose networks are `transformer` and `transformer_ref` and
    /// whose text encoder is `text_encoder`, as a deployment file names them.
    fn split(
        groups: Option<&[WorkerGroupConfig]>,
        group: &str,
        rank: u32,
        tensor_parallel: u32,
        tensor_rank: u32,
        world_size: usize,
    ) -> Result<(DenoiserSplit, Split)> {
        video_split(
            groups,
            group,
            rank,
            Split::new(tensor_parallel, tensor_rank).unwrap(),
            world_size,
            &["transformer", "transformer_ref"],
            "text_encoder",
        )
    }

    /// A deployment page as written, parsed and placed on this host.
    fn page(toml: &str) -> Vec<WorkerGroupConfig> {
        proto::config::WorkerGroupConfig::parse_file(toml, "localhost").expect("the page places")
    }

    /// A deployment page holding one group named `model`, with the blocks it names.
    fn groups(blocks: &str) -> Vec<WorkerGroupConfig> {
        page(&format!(
            "[[worker_groups]]\nid = \"model\"\nranks = [\"cuda:0-3\"]\nqueue_depth = 2\n{blocks}"
        ))
    }

    /// **The name the launch states is the daemon's process group, and the page's ids are its own.**
    ///
    /// Every engine's main process is launched into one process group (`engine`), which is the
    /// epoch's bookkeeping name rather than the deployment's; the page names what it places (`model`,
    /// `text`, `flow`). The page responds to the question it states: the group that places the denoiser
    /// is this rank's. A page where two groups place a denoiser does not say which rank is which, and
    /// is refused rather than guessed at.
    #[test]
    fn the_group_is_the_one_that_places_the_denoiser_when_the_launch_name_is_not_on_the_page() {
        let placed = groups(
            "[worker_groups.blocks.transformer]\nsequence_parallel = { kind = \"ulysses\", \
             ulysses_degree = 4, projection = \"exchange\" }\n",
        );
        let (sequence, _) = split(Some(&placed), "engine", 1, 4, 1, 4).expect(
            "the group that places the denoiser is this rank's, whatever the launch calls it",
        );
        assert_eq!(
            sequence.sequence().size(),
            4,
            "its split is the one this rank serves"
        );
        assert_eq!(sequence.sequence().rank(), 1);

        let two = page(
            "[[worker_groups]]\nid = \"text\"\nranks = [\"cuda:0-3\"]\nqueue_depth = 2\n\
             [worker_groups.blocks.text_encoder]\ntensor_parallel_size = 4\n\
             [[worker_groups]]\nid = \"flow\"\nranks = [\"cuda:0-3\"]\nqueue_depth = 2\n\
             [worker_groups.blocks.transformer]\nsequence_parallel = { kind = \"ulysses\", \
             ulysses_degree = 4 }\n\
             [[worker_groups]]\nid = \"other\"\nranks = [\"cuda:0-3\"]\nqueue_depth = 2\n\
             [worker_groups.blocks.transformer]\nsequence_parallel = { kind = \"ulysses\", \
             ulysses_degree = 4 }\n",
        );
        let error = split(Some(&two), "engine", 0, 1, 0, 1)
            .expect_err("two groups placing a denoiser is not one partition");
        assert!(
            format!("{error:#}").contains("flow") && format!("{error:#}").contains("other"),
            "the refusal names both groups: {error:#}"
        );
    }

    /// The rank's sequence split is the deployment's, and it is read from the page that states it:
    /// the build config carries no sequence degree, and a split of one over four ranks would serve
    /// four whole denoisers.
    #[test]
    fn the_sequence_split_comes_from_the_group_the_rank_serves() {
        let placed = groups(
            "[worker_groups.blocks.transformer]\nsequence_parallel = { kind = \"ulysses\", \
             ulysses_degree = 4, projection = \"exchange\" }\n\
             [worker_groups.blocks.text_encoder]\ntensor_parallel_size = 4\n",
        );
        let (sequence, tensor) =
            split(Some(&placed), "model", 2, 4, 2, 4).expect("a four-way exchange partition");
        assert_eq!(sequence.sequence().size(), 4, "the page states the degree");
        assert_eq!(
            sequence.ulysses.projection,
            Projection::Exchange,
            "the page states the projection"
        );
        assert_eq!(
            (tensor.size(), tensor.rank()),
            (4, 2),
            "the tensor place is the rank's"
        );
        assert_eq!(
            sequence.sequence().rank(),
            2,
            "a block of every rank places the rank at its ordinal"
        );
    }

    /// A text encoder split over some of a group's ranks, as
    /// `configs/minimax_h3/ulysses8-reference-two-host.toml` splits it over the first four of
    /// eight: its members take their places in the block, and a rank outside it takes the whole
    /// split, since it loads no part of the encoder, while its sequence place is its own.
    #[test]
    fn a_rank_outside_the_text_encoder_s_block_holds_no_part_of_it() {
        let placed = page(
            "[[worker_groups]]\nid = \"model\"\nranks = [\"cuda:0-7\"]\nqueue_depth = 2\n\
             [worker_groups.blocks.transformer_ref]\nsequence_parallel = { kind = \"ulysses\", \
             ulysses_degree = 8, projection = \"exchange\" }\n\
             [worker_groups.blocks.text_encoder]\nranks = [0, 1, 2, 3]\ntensor_parallel_size = 4\n",
        );
        let (_, tensor) = split(Some(&placed), "model", 2, 1, 0, 8).expect("a member's split");
        assert_eq!((tensor.size(), tensor.rank()), (4, 2));

        let (sequence, tensor) =
            split(Some(&placed), "model", 5, 1, 0, 8).expect("a denoising rank outside the block");
        assert_eq!(tensor, Split::WHOLE);
        assert_eq!(
            (sequence.sequence().size(), sequence.sequence().rank()),
            (8, 5)
        );
    }

    /// A denoiser block's order places each rank on its four degrees, the Ulysses degree
    /// fastest and the layer degree slowest: a tensor two by Ulysses two block's Ulysses pairs
    /// are its consecutive places, an all-gather degree or a hybrid one gives each place its
    /// interval of the sequence, and a layer split one stage per place. A block whose ranks do
    /// not number the product of its degrees is refused.
    #[test]
    fn a_denoiser_block_places_each_rank_on_its_degrees() {
        let placed = |transformer: &str| {
            page(&format!(
                "[[worker_groups]]\nid = \"model\"\nranks = [\"cuda:0-3\"]\nqueue_depth = 2\n\
                 [worker_groups.blocks.transformer]\nranks = [3, 1, 2, 0]\n{transformer}\n"
            ))
        };
        let place = |groups: &[WorkerGroupConfig], rank: u32| {
            let (denoiser, _) = split(Some(groups), "model", rank, 1, 0, 4).unwrap();
            (
                (denoiser.sequence().size(), denoiser.sequence().rank()),
                denoiser.ulysses.split.size(),
                (denoiser.tensor.size(), denoiser.tensor.rank()),
                (denoiser.layers.size(), denoiser.layers.rank()),
            )
        };

        // Group rank 1 is the block's place 1, group rank 0 its place 3.
        let mixed = placed(
            "tensor_parallel_size = 2\nsequence_parallel = { kind = \"ulysses\", ulysses_degree = 2 }",
        );
        assert_eq!(place(&mixed, 1), ((2, 1), 2, (2, 0), (1, 0)));
        assert_eq!(place(&mixed, 0), ((2, 1), 2, (2, 1), (1, 0)));

        let gather = placed("sequence_parallel = { kind = \"allgather\", allgather_degree = 4 }");
        assert_eq!(place(&gather, 2), ((4, 2), 1, (1, 0), (1, 0)));

        let hybrid = placed(
            "sequence_parallel = { kind = \"hybrid\", ulysses_degree = 2, allgather_degree = 2 }",
        );
        let (denoiser, _) = split(Some(&hybrid), "model", 0, 1, 0, 4).unwrap();
        assert_eq!(
            (denoiser.ulysses.split.rank(), denoiser.gather.rank()),
            (1, 1)
        );
        assert_eq!(denoiser.ulysses.projection, Projection::Gather);

        let pipeline = placed("pipeline_parallel_size = 4");
        assert_eq!(place(&pipeline, 3), ((1, 0), 1, (1, 0), (4, 0)));
        assert_eq!(place(&pipeline, 0), ((1, 0), 1, (1, 0), (4, 3)));

        let tensor = placed("tensor_parallel_size = 4");
        assert_eq!(place(&tensor, 2).2, (4, 2));
    }

    /// A deployment that places the whole model serves one rank, and refuses to guess above one.
    ///
    /// The shorthand deployment (no deployment file) places the whole model, so it states a
    /// tensor-parallel width and no sequence degree. With one rank no other rank can disagree with the shape, so one rank's
    /// sequence is the whole of it; with several, a shape read from the width alone would be an
    /// assumption, and the refusal names the file that would state it.
    #[test]
    fn a_deployment_without_a_file_serves_one_rank_or_refuses() {
        let (sequence, tensor) = split(None, "model", 0, 1, 0, 1).expect("one rank's sequence");
        assert_eq!(sequence, DenoiserSplit::WHOLE);
        assert_eq!(tensor, Split::WHOLE);
        let error = split(None, "model", 2, 4, 2, 4).expect_err("four ranks need a file");
        assert!(
            format!("{error:#}").contains("deployment file"),
            "the refusal names what would state the shape: {error:#}"
        );
    }

    /// A page that states no split serves one rank's sequence, which is not a refusal. The group is
    /// one rank: a block without a split on several ranks would be several whole denoisers, and
    /// the page's own validation refuses that.
    #[test]
    fn a_group_with_no_sequence_split_serves_one_rank() {
        let placed = page(
            "[[worker_groups]]\nid = \"model\"\nranks = [\"cuda:0\"]\nqueue_depth = 2\n\
             [worker_groups.blocks.transformer]\n",
        );
        let (sequence, _) = split(Some(&placed), "model", 0, 1, 0, 1).expect("one rank's sequence");
        assert_eq!(sequence.sequence(), Split::WHOLE);
    }

    /// A page with two sequence-split blocks is refused by name: a partition describes one split,
    /// and serving the second at degree one would hold whole copies of it on every member. Both
    /// projections are served, so neither is a refusal.
    #[test]
    fn a_second_sequence_split_is_refused_by_name() {
        for projection in ["gather", "exchange"] {
            let placed = page(&format!(
                "[[worker_groups]]\nid = \"model\"\nranks = [\"cuda:0-1\"]\nqueue_depth = 2\n\
                 [worker_groups.blocks.transformer]\nsequence_parallel = {{ kind = \"ulysses\", \
                 ulysses_degree = 2, projection = \"{projection}\" }}\n"
            ));
            let (sequence, _) = split(Some(&placed), "model", 0, 1, 0, 2)
                .unwrap_or_else(|error| panic!("the {projection} projection is served: {error:#}"));
            assert_eq!(sequence.sequence().size(), 2);
        }
        let two = page(
            "[[worker_groups]]\nid = \"model\"\nranks = [\"cuda:0-1\"]\nqueue_depth = 2\n\
             [worker_groups.blocks.transformer]\nsequence_parallel = { kind = \"ulysses\", \
             ulysses_degree = 2 }\n\
             [worker_groups.blocks.text_encoder]\nsequence_parallel = { kind = \"ulysses\", \
             ulysses_degree = 2 }\n",
        );
        let error = split(Some(&two), "model", 0, 2, 0, 2).expect_err("one partition, one split");
        assert!(
            format!("{error:#}").contains("transformer")
                && format!("{error:#}").contains("text_encoder"),
            "the refusal names both blocks: {error:#}"
        );
    }
}
