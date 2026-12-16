//! A rank as a member of its worker group. A worker group is the GPUs that hold one complete copy
//! of the model, one rank on each; a member is one rank's place in it: its position in the
//! group's member order, its split along the group's one parallel axis, and its rank in the
//! group's communicator.

use std::sync::Arc;

use anyhow::{Context as _, Result, bail};
use hlse::mesh::Split;
use hlse::model::Submodel;
use ops::family::{Projection, SequenceSplit};
use platform::DeviceId;
use proto::config::{BlockConfig, HeadProjection, SequenceParallel, WorkerGroupConfig};

use super::blocks::{self, BlockCollective};
use super::model::{Collective, ModelRunner, member_order};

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
    /// group, its position in the group's member order (`member_order`) and its split along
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
            WorkerGroupConfig::member_rank(groups, rank as usize).with_context(|| {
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
        if self.member.group_experts && block.tensor_parallel_size == 1 && ranks > 1 {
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
        // (`super::load::meetings`), in a meeting of one process.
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
        let position = member_order(group)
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
        placed.member.tensor_parallel = tensor.parts;
        placed.member.tensor_rank = tensor.index;
        placed.member.pipeline_parallel = pipeline.parts;
        placed.member.pipeline_rank = pipeline.index;
        placed.member.sequence = SequenceSplit {
            split: sequence,
            projection,
        };
        placed.member.position = position;
        Ok(placed)
    }

    /// The parallel groups of a deployment whose ranks are each one group's
    /// ([`Self::ranks`]), with this rank's place among them: every worker group of more than one
    /// rank, its ranks as members of the host group, whose members are the deployment's ranks,
    /// in the group's member order (`member_order`), so a rank's place in its communicator is
    /// its position.
    ///
    /// For an expert union (`self.union.is_some()`), returns `None` when every serving group has a
    /// single rank (e.g. `DEP4`), and otherwise includes every multi-rank serving group (e.g.
    /// `TP > 1` attention ranks beside dedicated expert workers) with `member: None` on dedicated
    /// expert ranks so every host rank participates in communicator consensus while only tensor
    /// peers join the tensor communicator.
    ///
    /// # Errors
    ///
    /// As [`Self::placed`] fails for a rank of a text group.
    pub(crate) fn parallel_groups(&self) -> Result<Option<Collective>> {
        // A rank placed by the one block of its model forms communicators through
        // [`Self::block_collectives`]. A model of several blocks keeps the group's communicator
        // too: what one block's call writes reaches the ranks of another block that read it over
        // it (`crate::runner::media`).
        let several = self
            .declared
            .as_ref()
            .is_some_and(|blocks| blocks.len() > 1);
        if self.declared.is_some() && !several {
            return Ok(None);
        }
        let groups = &self.engine_config().parallel.worker_groups;
        let firsts = WorkerGroupConfig::first_ranks(groups);
        let (group, _) =
            WorkerGroupConfig::member_rank(groups, self.rank as usize).with_context(|| {
                format!("the deployment's worker groups place no rank {}", self.rank)
            })?;
        if self.union.is_some() {
            let mut tp_groups = Vec::new();
            let mut my_group = None;
            for (index, (first, worker_group)) in firsts.iter().zip(groups).enumerate() {
                if worker_group.role.serves_requests() && worker_group.ranks.len() > 1 {
                    if index == group {
                        my_group = Some(tp_groups.len());
                    }
                    tp_groups.push(
                        member_order(worker_group)
                            .into_iter()
                            .map(|member| first + member)
                            .collect(),
                    );
                }
            }
            if tp_groups.is_empty() {
                return Ok(None);
            }
            let member = match my_group {
                Some(group_index) => Some((
                    group_index,
                    self.placed(self.rank)?.member.position as usize,
                )),
                None => None,
            };
            return Ok(Some(Collective {
                groups: tp_groups,
                member,
            }));
        }
        let members: Vec<Vec<usize>> = firsts
            .iter()
            .zip(groups)
            .map(|(first, group)| {
                member_order(group)
                    .into_iter()
                    .map(|member| first + member)
                    .collect()
            })
            .collect();
        // A text group's rank is placed along its group's one axis. A rank its model's blocks
        // placed is at its index in its group's rank list ([`Self::block_members`]), and its
        // place in the communicator is that index's in the member order.
        let position = match &self.declared {
            None => self.placed(self.rank)?.member.position as usize,
            Some(_) => {
                let index = self.member.position as usize;
                member_order(&groups[group])
                    .iter()
                    .position(|member| *member == index)
                    .with_context(|| {
                        format!("worker group {} orders no member {index}", groups[group].id)
                    })?
            }
        };
        Ok(Some(Collective {
            groups: members,
            member: Some((group, position)),
        }))
    }

    /// The blocks the model of this rank's checkpoint declares (`hlse::model::Model::blocks`),
    /// as the deployment's module or the built-in packages register it.
    ///
    /// # Errors
    ///
    /// A module that does not build, no model registered for the checkpoint's architecture, or a
    /// declaration that fails.
    pub(super) fn declared_blocks(&self) -> Result<Vec<Submodel>> {
        let config = self.engine_config();
        let built = crate::package::module(&config.builtins)?;
        let module = config
            .package
            .as_deref()
            .map(crate::package::module)
            .transpose()?;
        let checkpoint = weights::Checkpoint::config_only(self.checkpoint());

        crate::package::blocks((&built, module.as_ref()), &checkpoint)
            .context("reading the blocks the model declares")
    }

    /// The model runners of `members`, this process's members of the deployment's worker groups
    /// (`super::model::members`), for a model that declares the blocks `declared`: each at its
    /// group's position and its place in every block of the group that holds it
    /// ([`blocks::place`]), after the deployment's groups are checked against the declaration
    /// ([`blocks::check`]).
    ///
    /// # Errors
    ///
    /// A deployment the declaration refuses, or a rank no group places.
    pub(super) fn block_members(
        &self,
        declared: Vec<Submodel>,
        members: Vec<(u32, usize, usize, DeviceId)>,
    ) -> Result<Vec<Self>> {
        let groups = &self.engine_config().parallel.worker_groups;
        blocks::check(&declared, groups)?;
        let declared = Arc::new(declared);

        members
            .into_iter()
            .map(|(rank, index, position, device)| {
                let group = &groups[index];
                let mut member = self.clone();
                member.devices = vec![device];
                member.rank = rank;
                member.group.clone_from(&group.id.0);
                member.world_size = group.ranks.len();
                member.member.position =
                    u32::try_from(position).context("a group wider than the protocol addresses")?;
                member.member.blocks = blocks::place(&declared, group, position)?;
                member.declared = Some(Arc::clone(&declared));
                Ok(member)
            })
            .collect()
    }

    /// The collective groups of the deployment's blocks, with this rank's place in each
    /// ([`blocks::collectives`]), in the order every rank forms them; for a whole-model expert
    /// union, the `Axis::Experts` group spanning the union's ranks so models can reserve
    /// symmetric memory and issue collective kernels along `Axis::Experts`.
    ///
    /// # Errors
    ///
    /// A rank no group places, or blocks [`blocks::collectives`] refuses.
    pub(crate) fn block_collectives(&self) -> Result<Vec<BlockCollective>> {
        let Some(declared) = &self.declared else {
            if let Some(union_ranks) = self.union {
                return Ok(vec![BlockCollective {
                    block: proto::config::DEFAULT_BLOCK.to_owned(),
                    axis: hlse::mesh::Axis::Experts,
                    collective: Collective {
                        groups: vec![(0..union_ranks as usize).collect()],
                        member: Some((0, self.member.union_rank as usize)),
                    },
                }]);
            }
            return Ok(Vec::new());
        };
        let groups = &self.engine_config().parallel.worker_groups;
        let own =
            WorkerGroupConfig::member_rank(groups, self.rank as usize).with_context(|| {
                format!("the deployment's worker groups place no rank {}", self.rank)
            })?;

        blocks::collectives(declared, groups, own)
    }

    /// The `Axis::Experts` communicator formed for a whole-model expert union, if present in
    /// `formed` (`block_axes`).
    pub(crate) fn union_experts_group(
        formed: &[(String, hlse::mesh::Axis, Arc<ops::Group>)],
    ) -> Option<Arc<ops::Group>> {
        formed.iter().find_map(|(block, axis, group)| {
            (block == proto::config::DEFAULT_BLOCK && *axis == hlse::mesh::Axis::Experts)
                .then(|| Arc::clone(group))
        })
    }

    /// How this rank partitions the forwards of each function of a model of blocks
    /// ([`blocks::partitionings`]), over the groups `formed` it holds; empty for a whole model.
    pub(crate) fn partitionings(
        &self,
        formed: &[(String, hlse::mesh::Axis, Arc<ops::Group>)],
    ) -> std::collections::BTreeMap<String, blocks::Partitioning> {
        match &self.declared {
            Some(declared) => blocks::partitionings(declared, &self.member.blocks, formed),
            None => std::collections::BTreeMap::new(),
        }
    }
}
