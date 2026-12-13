//! The ranks of a deployment whose model declares blocks of its own (`Model::blocks`), each
//! placed in the blocks of its worker group that hold it.
//!
//! A worker group names each block it runs and the ranks that run it (`[worker_groups.blocks.*]`,
//! `proto::config::BlockConfig`); the model declares what each block reads and computes and how
//! its ranks may divide it (`hlse::model::Partition`). This module checks the one against
//! the other and derives, from the statement alone, every rank's place in each block that holds
//! it (a [`DeviceMesh`], which the model reads through `Checkpoint::mesh`) and the collective
//! groups the blocks' axes form over the deployment's ranks, which the rank path makes
//! communicators of.
//!
//! A model-parallel block's places run over its axes in a fixed order: the Ulysses degree
//! fastest, then the tensor degree, then the all-gather degree, and the pipeline degree slowest
//! (`docs/configuration.md`, the block table). In a block of tensor degree 2 and Ulysses degree 2,
//! places 0 and 1 are one Ulysses group and places 0 and 2 one tensor group.

use std::collections::BTreeMap;

use anyhow::{Context as _, Result, bail};
use hlse::mesh::{Axis, DeviceMesh, Projection, Split};
use hlse::model::{Partition, Submodel};
use proto::config::{
    BlockConfig, BlockWeights, DEFAULT_BLOCK, HeadProjection, SequenceParallel, WorkerGroupConfig,
};

use crate::storage::offload::Scope;

/// The axes of a model-parallel block in the order its places run over them, fastest first.
const AXES: [Axis; 4] = [Axis::Sequence, Axis::Tensor, Axis::Gather, Axis::Pipeline];

/// Whether `declared` is the declaration of a model that is one block, the whole model: a text
/// model, whose ranks the worker group's `model` block places along one axis
/// (`ModelRunner::placed`).
pub(crate) fn whole(declared: &[Submodel]) -> bool {
    matches!(declared, [only] if only.name == DEFAULT_BLOCK)
}

/// The blocks `group` runs, by name, for a model that declares `declared`: the ones the group
/// states, or every declared block on the one rank of a group that states the whole model alone
/// (the `model` block the command line's shorthand states), each at degree one and keeping its
/// weights where the `model` block states.
///
/// # Errors
///
/// A group that states the whole model over more than one rank, or a block the model does not
/// declare.
pub(crate) fn stated(
    declared: &[Submodel],
    group: &WorkerGroupConfig,
) -> Result<BTreeMap<String, BlockConfig>> {
    if !group.role.serves_requests() {
        return Ok(BTreeMap::new());
    }
    let whole_model = group.blocks.keys().all(|name| name == DEFAULT_BLOCK);
    if whole_model {
        if group.ranks.len() != 1 {
            bail!(
                "worker group {} places the whole model over {} ranks, and the model is placed \
                 by its blocks ({}): a group of more than one rank states each block it runs",
                group.id,
                group.ranks.len(),
                names(declared)
            );
        }
        // Every block keeps its weights where the whole model's statement keeps them.
        let weights = group
            .blocks
            .get(DEFAULT_BLOCK)
            .map_or(BlockWeights::Device, |block| block.weights);
        return Ok(declared
            .iter()
            .map(|block| {
                let config = BlockConfig {
                    weights,
                    ..BlockConfig::parallel(vec![0])
                };
                (block.name.clone(), config)
            })
            .collect());
    }
    if let Some(name) = group
        .blocks
        .keys()
        .find(|name| !declared.iter().any(|block| block.name == **name))
    {
        bail!(
            "worker group {} states the block `{name}`, which the model does not declare: it \
             declares {}",
            group.id,
            names(declared)
        );
    }
    Ok(group.blocks.clone())
}

/// Checks the deployment's worker groups against the blocks the model declares: every block a
/// group states is declared and stated in a partition the block admits, and every group that
/// serves requests runs blocks covering every function a declared block computes, since a
/// request's calls all run on its home worker group. A declared block no group runs is a part the
/// deployment does not serve (a release's other network), whose components no rank reads
/// ([`unread`]).
///
/// # Errors
///
/// The first block or serving worker group that breaks one of these rules, named with its group.
pub(crate) fn check(declared: &[Submodel], groups: &[WorkerGroupConfig]) -> Result<()> {
    let mut serving_groups = 0usize;
    for group in groups {
        let group_blocks = stated(declared, group)?;
        for (name, config) in &group_blocks {
            let block = declared
                .iter()
                .find(|block| block.name == *name)
                .context("a stated block is declared")?;
            admits(block, config_degrees(config)?, config)
                .with_context(|| format!("block `{name}` of worker group {}", group.id))?;
        }
        if !group.role.serves_requests() {
            continue;
        }
        serving_groups += 1;
        let computed = |function: &str| {
            declared
                .iter()
                .any(|block| group_blocks.contains_key(&block.name) && block.computes(function))
        };
        for block in declared {
            if let Some(function) = block.functions.iter().find(|function| !computed(function)) {
                bail!(
                    "worker group {} runs no block that computes `{function}` (the model's block \
                     `{}` computes it): every serving worker group must cover every function a \
                     request calls",
                    group.id,
                    block.name
                );
            }
        }
    }
    if serving_groups == 0 {
        for block in declared {
            if let Some(function) = block.functions.first() {
                bail!(
                    "no worker group runs a block that computes `{function}` (the model's block \
                     `{}` computes it), which a request calls",
                    block.name
                );
            }
        }
    }
    Ok(())
}

/// The checkpoint components of the declared blocks that no block a serving group of `groups`
/// runs reads: what no rank of the deployment reads, which the model is shown nothing of (a
/// release's network the deployment does not place, so the model opens the one it does).
///
/// # Errors
///
/// A group [`stated`] refuses.
pub(crate) fn unread(declared: &[Submodel], groups: &[WorkerGroupConfig]) -> Result<Vec<String>> {
    let mut run = Vec::new();
    for group in groups {
        run.extend(stated(declared, group)?.into_keys());
    }
    let read = |component: &String| {
        declared
            .iter()
            .any(|block| run.contains(&block.name) && block.components.contains(component))
    };
    let mut unread: Vec<String> = declared
        .iter()
        .flat_map(|block| &block.components)
        .filter(|component| !read(component))
        .cloned()
        .collect();
    unread.sort();
    unread.dedup();
    Ok(unread)
}

/// The place of the rank at position `member` of `group` in each block of the group that holds
/// it, by the block's name: its split along each axis of a model-parallel block, whole in a block
/// of units. A block that does not list the rank is absent.
///
/// # Errors
///
/// A group [`stated`] refuses, or a block whose degrees do not number its ranks.
pub(crate) fn place(
    declared: &[Submodel],
    group: &WorkerGroupConfig,
    member: usize,
) -> Result<BTreeMap<String, DeviceMesh>> {
    let mut places = BTreeMap::new();
    for (name, config) in stated(declared, group)? {
        let Some(place) = config.ranks.iter().position(|rank| *rank == member) else {
            continue;
        };
        let mesh = match config.distribution {
            Some(_) => DeviceMesh::WHOLE,
            None => mesh_at(&config, place)
                .with_context(|| format!("block `{name}` of worker group {}", group.id))?,
        };
        places.insert(name, mesh);
    }
    Ok(places)
}

/// The checkpoint tensors the blocks that hold the rank placed at `placed` of `group` keep in host
/// storage (`weights = "host"`), for a model that declares `declared` (`None` for a model that is
/// one whole block, which its group's `model` block states): the components of each such block,
/// or every tensor when one of them reads a flat checkpoint's own shards. `None` when every block
/// that holds the rank keeps its weights in device storage.
///
/// # Errors
///
/// A group [`stated`] refuses.
pub(crate) fn offloaded(
    declared: Option<&[Submodel]>,
    group: &WorkerGroupConfig,
    placed: &BTreeMap<String, DeviceMesh>,
) -> Result<Option<Scope>> {
    let Some(declared) = declared else {
        let host = group
            .blocks
            .get(DEFAULT_BLOCK)
            .is_some_and(|block| block.weights == BlockWeights::Host);
        return Ok(host.then_some(Scope::Whole));
    };

    let mut components = std::collections::BTreeSet::new();
    for (name, config) in stated(declared, group)? {
        if config.weights != BlockWeights::Host || !placed.contains_key(&name) {
            continue;
        }
        let block = declared
            .iter()
            .find(|block| block.name == name)
            .context("a stated block is declared")?;
        if block.components.is_empty() {
            return Ok(Some(Scope::Whole));
        }
        components.extend(block.components.iter().cloned());
    }
    Ok((!components.is_empty()).then_some(Scope::Components(components)))
}

/// The collective groups one kind of a deployment's parallel groups forms over the host group, and
/// this rank's place among them.
pub(crate) struct Collective {
    /// Each group's members, as members of the host group in the group's rank order: a block's
    /// ranks are any positions of its worker group, in the order the deployment states them.
    pub(crate) groups: Vec<Vec<usize>>,
    /// The group this rank is a member of and its rank in it, absent when it is in none.
    pub(crate) member: Option<(usize, usize)>,
}

/// One kind of the collective groups a deployment's blocks form: the groups along `axis` of the
/// block `block` in every worker group that runs it, each the ranks that share their place on
/// every other axis.
pub(crate) struct BlockCollective {
    pub(crate) block: String,
    pub(crate) axis: Axis,
    pub(crate) collective: Collective,
}

/// The collective groups the blocks of the deployment's `groups` form over its ranks, in the
/// order every rank forms them: the declared blocks in their declaration order, each
/// model-parallel block's axes in [`AXES`] order, a kind for every axis some group divides the
/// block along. A kind holds each group's fibers along the axis, as deployment ranks in the
/// order of their coordinate, and the place of the rank at position `member` of group `own`
/// among them. A fiber of one rank forms no group; a block of units forms none.
///
/// Every rank of the deployment derives the same list from the same statement, so the members
/// of the host group take part in every group's identifier broadcast in one order
/// (`communicator_over`).
///
/// # Errors
///
/// A group [`stated`] refuses, or a block whose degrees do not number its ranks.
pub(crate) fn collectives(
    declared: &[Submodel],
    groups: &[WorkerGroupConfig],
    (own, member): (usize, usize),
) -> Result<Vec<BlockCollective>> {
    let firsts = WorkerGroupConfig::first_ranks(groups);
    let stated: Vec<BTreeMap<String, BlockConfig>> = groups
        .iter()
        .map(|group| stated(declared, group))
        .collect::<Result<_>>()?;

    let mut kinds = Vec::new();
    for block in declared {
        for (index, axis) in AXES.iter().enumerate() {
            let mut collective = Collective {
                groups: Vec::new(),
                member: None,
            };
            for (at, (group, first)) in stated.iter().zip(&firsts).enumerate() {
                let Some(config) = group.get(&block.name) else {
                    continue;
                };
                if config.distribution.is_some() {
                    continue;
                }
                let degrees = config_degrees(config)?;
                let (degree, stride) = (degrees[index], stride(&degrees, index));
                if degree <= 1 {
                    continue;
                }
                // A fiber starts at every place whose coordinate on the axis is zero.
                let starts = (0..config.ranks.len()).filter(|place| (place / stride) % degree == 0);
                for start in starts {
                    let positions: Vec<usize> = (0..degree)
                        .map(|step| config.ranks[start + step * stride])
                        .collect();
                    if at == own
                        && let Some(place) = positions.iter().position(|held| *held == member)
                    {
                        collective.member = Some((collective.groups.len(), place));
                    }
                    collective
                        .groups
                        .push(positions.iter().map(|position| first + position).collect());
                }
            }
            if !collective.groups.is_empty() {
                kinds.push(BlockCollective {
                    block: block.name.clone(),
                    axis: *axis,
                    collective,
                });
            }
        }
    }
    Ok(kinds)
}

/// A block's degree along each of [`AXES`].
///
/// # Errors
///
/// A degree of zero, or degrees that do not number the block's ranks.
fn config_degrees(config: &BlockConfig) -> Result<[usize; 4]> {
    let (ulysses, gather) = match config.sequence_parallel {
        SequenceParallel::Local => (1, 1),
        SequenceParallel::Ulysses { ulysses_degree, .. } => (ulysses_degree, 1),
        SequenceParallel::Allgather { allgather_degree } => (1, allgather_degree),
        SequenceParallel::Hybrid {
            ulysses_degree,
            allgather_degree,
        } => (ulysses_degree, allgather_degree),
    };
    let degrees = [
        ulysses,
        config.tensor_parallel_size,
        gather,
        config.pipeline_parallel_size,
    ];
    let width: usize = degrees.iter().product();
    if degrees.contains(&0) || (config.distribution.is_none() && width != config.ranks.len()) {
        bail!(
            "its {} ranks are not the product of its degrees (Ulysses {ulysses}, tensor {}, \
             all-gather {gather}, pipeline {})",
            config.ranks.len(),
            config.tensor_parallel_size,
            config.pipeline_parallel_size
        );
    }
    Ok(degrees)
}

/// The distance between two consecutive coordinates of axis `index` among `degrees`.
fn stride(degrees: &[usize; 4], index: usize) -> usize {
    degrees[..index].iter().product()
}

/// The place `place` of a model-parallel block as a mesh: its coordinate on each axis.
fn mesh_at(config: &BlockConfig, place: usize) -> Result<DeviceMesh> {
    let degrees = config_degrees(config)?;
    let split = |index: usize| -> Result<Split> {
        let parts = degrees[index];
        Ok(Split {
            parts: u32::try_from(parts).context("a degree past what the protocol numbers")?,
            index: u32::try_from((place / stride(&degrees, index)) % parts)
                .context("a coordinate past what the protocol numbers")?,
        })
    };
    let projection = match config.sequence_parallel {
        SequenceParallel::Ulysses {
            projection: HeadProjection::Exchange,
            ..
        } => Projection::Exchange,
        _ => Projection::Gather,
    };
    Ok(DeviceMesh {
        sequence: split(0)?,
        tensor: split(1)?,
        gather: split(2)?,
        pipeline: split(3)?,
        projection,
        ..DeviceMesh::WHOLE
    })
}

/// Checks that `block` admits the statement `config` of degrees `degrees`.
fn admits(block: &Submodel, degrees: [usize; 4], config: &BlockConfig) -> Result<()> {
    match &block.partition {
        Partition::Mesh(axes) => {
            // A model-parallel block may instead run its calls whole on its first rank, dealt as
            // units (a decoder whose clips one rank decodes), at no degree.
            if config.distribution.is_some() && degrees.iter().any(|degree| *degree > 1) {
                bail!(
                    "it states a distribution of units and parallel degrees {degrees:?}, and a \
                     block dealt as units runs each call whole on one rank"
                );
            }
            if let SequenceParallel::Ulysses {
                projection_rows: Some(rows),
                ..
            } = config.sequence_parallel
            {
                bail!(
                    "it states `projection_rows = {rows}`, an overlapped exchange step, and a \
                     block's Ulysses members exchange every row of a projection at once"
                );
            }
            if let Some((axis, degree)) = AXES
                .iter()
                .zip(degrees)
                .find(|(axis, degree)| *degree > 1 && !axes.contains(axis))
            {
                bail!(
                    "it divides the block {degree} ways along the {axis:?} axis, and the block \
                     admits the axes {axes:?}"
                );
            }
        }
        Partition::Units => {
            if degrees.iter().any(|degree| *degree > 1) {
                bail!(
                    "it states parallel degrees {degrees:?}, and every rank of the block holds \
                     it whole"
                );
            }
        }
    }
    Ok(())
}

/// The names of `declared`, for a refusal.
fn names(declared: &[Submodel]) -> String {
    declared
        .iter()
        .map(|block| format!("`{}`", block.name))
        .collect::<Vec<_>>()
        .join(", ")
}

/// How a rank partitions the forwards of one function: the axes of the block that computes it,
/// in the order the block declares them (`Partition::Mesh`), and per axis the collective group
/// along it with the rank's place in it, `None` for an axis the block does not divide or a
/// fiber of one rank. The runner binds it before every forward of the function (eager, profile
/// or capture), so the model's collectives along an axis resolve to that axis's group.
pub(crate) use crate::Partitioning;

/// The partitioning of every function a rank computes, by function: for each block `placed`
/// holds the rank in (its place in it), the block's declared functions, each partitioned along
/// the block's declared axes with the groups `formed` holds for the block and the axis. A block
/// of units, or one the rank is not placed in, contributes nothing: its calls run whole on one
/// rank.
pub(crate) fn partitionings(
    declared: &[Submodel],
    placed: &BTreeMap<String, DeviceMesh>,
    formed: &[(String, Axis, std::sync::Arc<ops::Group>)],
) -> BTreeMap<String, Partitioning> {
    let mut functions = BTreeMap::new();
    for block in declared {
        let (Some(mesh), Partition::Mesh(axes)) = (placed.get(&block.name), &block.partition)
        else {
            continue;
        };
        let members: Vec<ops::Member> = axes
            .iter()
            .map(|axis| {
                let split = mesh.split(*axis);
                // An axis the block does not divide (one part) forms no group: the rank is no
                // member of a partition along it, and the axis issues no collective.
                if split.parts <= 1 {
                    return ops::Member::new(None, 0, 0);
                }
                let group = formed
                    .iter()
                    .find(|(name, along, _)| *name == block.name && along == axis)
                    .map(|(_, _, group)| std::sync::Arc::clone(group));
                ops::Member::new(group, u64::from(split.index), u64::from(split.parts))
            })
            .collect();
        for function in &block.functions {
            functions.insert(
                function.clone(),
                Partitioning {
                    axes: axes.clone(),
                    members: members.clone(),
                },
            );
        }
    }
    functions
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A model of four blocks as MiniMax-H3 declares them: a text encoder split along its
    /// tensors, a denoiser along every sequence, tensor and layer axis, and two decoders of
    /// units.
    fn declared() -> Vec<Submodel> {
        let block = |name: &str, partition| Submodel {
            name: name.to_owned(),
            components: Vec::new(),
            functions: vec![format!("{name}_call")],
            partition,
        };
        vec![
            block("text_encoder", Partition::Mesh(vec![Axis::Tensor])),
            block(
                "transformer",
                Partition::Mesh(vec![
                    Axis::Sequence,
                    Axis::Gather,
                    Axis::Tensor,
                    Axis::Pipeline,
                ]),
            ),
            block("video_decoder", Partition::Units),
            block("audio_decoder", Partition::Units),
        ]
    }

    /// The worker groups of the deployment file `text`.
    fn parse(text: &str) -> Vec<WorkerGroupConfig> {
        WorkerGroupConfig::parse_file(text, "engine").expect("the deployment file parses")
    }

    /// One group of `ranks` ranks running the decoders as units, the text encoder at tensor
    /// degree `text`, and the denoiser as `transformer` states it.
    fn group(ranks: usize, text: usize, transformer: &str) -> Vec<WorkerGroupConfig> {
        parse(&format!(
            r#"
            [[worker_groups]]
            id = "model"
            ranks = ["cuda:0-{last}"]
            queue_depth = 6

            [worker_groups.blocks.transformer]
            {transformer}

            [worker_groups.blocks.text_encoder]
            ranks = {text_ranks:?}
            tensor_parallel_size = {text}

            [worker_groups.blocks.video_decoder]
            distribution = "temporal_units"

            [worker_groups.blocks.audio_decoder]
            distribution = "temporal_units"
            "#,
            last = ranks - 1,
            text_ranks = (0..text).collect::<Vec<_>>(),
        ))
    }

    fn split(parts: u32, index: u32) -> Split {
        Split { parts, index }
    }

    #[test]
    fn a_ulysses_denoiser_beside_a_tensor_text_encoder_places_each_rank_in_both() {
        let groups = group(
            4,
            4,
            r#"sequence_parallel = { kind = "ulysses", ulysses_degree = 4, projection = "exchange" }"#,
        );
        check(&declared(), &groups).unwrap();

        let places = place(&declared(), &groups[0], 2).unwrap();
        assert_eq!(places["transformer"].sequence, split(4, 2));
        assert_eq!(places["transformer"].projection, Projection::Exchange);
        assert_eq!(places["transformer"].tensor, Split::WHOLE);
        assert_eq!(places["text_encoder"].tensor, split(4, 2));
        assert_eq!(places["video_decoder"], DeviceMesh::WHOLE);
        assert_eq!(places["audio_decoder"], DeviceMesh::WHOLE);
    }

    #[test]
    fn a_block_numbers_its_places_ulysses_fastest_then_tensor() {
        let groups = group(
            4,
            1,
            r#"
            ranks = [3, 1, 2, 0]
            tensor_parallel_size = 2
            sequence_parallel = { kind = "ulysses", ulysses_degree = 2 }
            "#,
        );
        check(&declared(), &groups).unwrap();

        // Rank 2 is the block's place 2: Ulysses coordinate 0, tensor coordinate 1.
        let places = place(&declared(), &groups[0], 2).unwrap();
        assert_eq!(places["transformer"].sequence, split(2, 0));
        assert_eq!(places["transformer"].tensor, split(2, 1));
        assert!(!places.contains_key("text_encoder"));

        // The Ulysses groups pair places (0, 1) and (2, 3), the tensor groups (0, 2) and (1, 3),
        // each as the ranks the block lists there.
        let kinds = collectives(&declared(), &groups, (0, 2)).unwrap();
        let along = |axis| {
            kinds
                .iter()
                .find(|kind| kind.block == "transformer" && kind.axis == axis)
                .map(|kind| (kind.collective.groups.clone(), kind.collective.member))
                .unwrap()
        };
        assert_eq!(
            along(Axis::Sequence),
            (vec![vec![3, 1], vec![2, 0]], Some((1, 0)))
        );
        assert_eq!(
            along(Axis::Tensor),
            (vec![vec![3, 2], vec![1, 0]], Some((0, 1)))
        );
        assert!(kinds.iter().all(|kind| kind.block == "transformer"));
    }

    #[test]
    fn hybrid_and_pipeline_blocks_place_every_axis() {
        let hybrid = group(
            4,
            4,
            r#"sequence_parallel = { kind = "hybrid", ulysses_degree = 2, allgather_degree = 2 }"#,
        );
        check(&declared(), &hybrid).unwrap();
        let places = place(&declared(), &hybrid[0], 3).unwrap();
        assert_eq!(places["transformer"].sequence, split(2, 1));
        assert_eq!(places["transformer"].gather, split(2, 1));

        let pipeline = group(4, 4, "pipeline_parallel_size = 4");
        check(&declared(), &pipeline).unwrap();
        let places = place(&declared(), &pipeline[0], 1).unwrap();
        assert_eq!(places["transformer"].pipeline, split(4, 1));
        let kinds = collectives(&declared(), &pipeline, (0, 1)).unwrap();
        let axes: Vec<(&str, Axis)> = kinds
            .iter()
            .map(|kind| (kind.block.as_str(), kind.axis))
            .collect();
        assert_eq!(
            axes,
            vec![
                ("text_encoder", Axis::Tensor),
                ("transformer", Axis::Pipeline)
            ]
        );
    }

    #[test]
    fn copies_and_groups_number_their_fibers_as_deployment_ranks() {
        let groups = parse(
            r#"
            [[worker_groups]]
            id = "primary"
            copies = 2
            ranks = ["cuda:0-7"]
            queue_depth = 6

            [worker_groups.blocks.text_encoder]
            tensor_parallel_size = 4

            [worker_groups.blocks.transformer]
            sequence_parallel = { kind = "ulysses", ulysses_degree = 4 }

            [worker_groups.blocks.video_decoder]
            distribution = "temporal_units"

            [worker_groups.blocks.audio_decoder]
            distribution = "temporal_units"

            [[worker_groups]]
            id = "secondary"
            copies = 2
            ranks = ["cuda:0-7"]
            queue_depth = 6

            [worker_groups.blocks.text_encoder]
            ranks = [0]

            [worker_groups.blocks.transformer]
            sequence_parallel = { kind = "ulysses", ulysses_degree = 4 }

            [worker_groups.blocks.video_decoder]
            distribution = "temporal_units"

            [worker_groups.blocks.audio_decoder]
            distribution = "temporal_units"
            "#,
        );
        check(&declared(), &groups).unwrap();

        // `secondary-1` is the fourth group, its ranks the deployment's 12 to 15.
        let kinds = collectives(&declared(), &groups, (3, 1)).unwrap();
        let transformer = kinds
            .iter()
            .find(|kind| kind.block == "transformer")
            .unwrap();
        assert_eq!(
            transformer.collective.groups,
            vec![
                vec![0, 1, 2, 3],
                vec![4, 5, 6, 7],
                vec![8, 9, 10, 11],
                vec![12, 13, 14, 15],
            ]
        );
        assert_eq!(transformer.collective.member, Some((3, 1)));
        let text = kinds
            .iter()
            .find(|kind| kind.block == "text_encoder")
            .unwrap();
        assert_eq!(
            text.collective.groups,
            vec![vec![0, 1, 2, 3], vec![4, 5, 6, 7]]
        );
        assert_eq!(text.collective.member, None);
        assert!(
            !place(&declared(), &groups[3], 1)
                .unwrap()
                .contains_key("text_encoder")
        );
    }

    /// Splitting a media model's blocks across separate serving worker groups leaves each group
    /// unable to serve a full request plan and must be refused at startup.
    #[test]
    fn split_groups_that_omit_model_functions_are_refused() {
        let split = parse(
            r#"
            [[worker_groups]]
            id = "text"
            ranks = ["cuda:0-3"]
            queue_depth = 6

            [worker_groups.blocks.text_encoder]
            tensor_parallel_size = 4

            [[worker_groups]]
            id = "flow"
            ranks = ["cuda:0-3"]
            queue_depth = 6

            [worker_groups.blocks.transformer]
            sequence_parallel = { kind = "ulysses", ulysses_degree = 4 }

            [worker_groups.blocks.video_decoder]
            distribution = "temporal_units"

            [worker_groups.blocks.audio_decoder]
            distribution = "temporal_units"
            "#,
        );
        let err = format!("{:#}", check(&declared(), &split).unwrap_err());
        assert!(
            err.contains("worker group text") && err.contains("transformer_call"),
            "{err}"
        );
    }

    #[test]
    fn one_rank_that_states_the_whole_model_runs_every_block_whole() {
        let groups = parse(
            r#"
            [[worker_groups]]
            id = "model"
            ranks = ["cuda:0"]
            queue_depth = 2

            [worker_groups.blocks.model]
            "#,
        );
        check(&declared(), &groups).unwrap();

        let places = place(&declared(), &groups[0], 0).unwrap();
        assert_eq!(places.len(), 4);
        assert!(places.values().all(|mesh| *mesh == DeviceMesh::WHOLE));
        assert!(
            collectives(&declared(), &groups, (0, 0))
                .unwrap()
                .is_empty()
        );
    }

    #[test]
    fn statements_a_block_does_not_admit_are_refused() {
        let refusal = |groups: Vec<WorkerGroupConfig>| {
            format!("{:#}", check(&declared(), &groups).unwrap_err())
        };

        // A sequence split of the text encoder, which admits its tensor axis alone.
        let mut groups = group(
            4,
            1,
            r#"sequence_parallel = { kind = "ulysses", ulysses_degree = 4 }"#,
        );
        let text = groups[0].blocks.get_mut("text_encoder").unwrap();
        text.ranks = vec![0, 1];
        text.sequence_parallel = SequenceParallel::Ulysses {
            ulysses_degree: 2,
            projection: HeadProjection::Gather,
            projection_rows: None,
        };
        assert!(refusal(groups).contains("along the Sequence axis"));

        // A decoder listing ranks without a distribution, which divides it along no axis.
        let mut groups = group(
            4,
            4,
            r#"sequence_parallel = { kind = "ulysses", ulysses_degree = 4 }"#,
        );
        let decoder = groups[0].blocks.get_mut("video_decoder").unwrap();
        decoder.distribution = None;
        assert!(refusal(groups).contains("not the product of its degrees"));

        // A block the model does not declare.
        let groups = groups_with_extra_block();
        assert!(refusal(groups).contains("does not declare"));

        // A denoiser with an overlapped exchange step.
        let groups = group(
            4,
            4,
            r#"sequence_parallel = { kind = "ulysses", ulysses_degree = 4, projection = "exchange", projection_rows = 4096 }"#,
        );
        assert!(refusal(groups).contains("projection_rows"));

        // Two ranks that state the whole model, and a deployment that runs no audio decoder.
        let two = parse(
            r#"
            [[worker_groups]]
            id = "model"
            ranks = ["cuda:0-1"]
            queue_depth = 2
            [worker_groups.blocks.model]
            tensor_parallel_size = 2
            "#,
        );
        assert!(refusal(two).contains("places the whole model over 2 ranks"));
        let mut groups = group(
            4,
            4,
            r#"sequence_parallel = { kind = "ulysses", ulysses_degree = 4 }"#,
        );
        groups[0].blocks.remove("audio_decoder");
        assert!(refusal(groups).contains("computes `audio_decoder_call`"));
    }

    fn groups_with_extra_block() -> Vec<WorkerGroupConfig> {
        let mut groups = group(
            4,
            4,
            r#"sequence_parallel = { kind = "ulysses", ulysses_degree = 4 }"#,
        );
        groups[0]
            .blocks
            .insert("muxer".to_owned(), BlockConfig::parallel(vec![0]));
        groups
    }

    #[test]
    fn a_block_no_group_runs_is_unread_when_another_computes_its_functions() {
        // Two denoisers of the same functions, as a release of two networks declares them; the
        // deployment places one.
        let mut declared = declared();
        declared[1].components = vec!["transformer".to_owned(), "vae".to_owned()];
        let mut reference = declared[1].clone();
        reference.name = "transformer_ref".to_owned();
        reference.components = vec!["transformer_ref".to_owned(), "vae".to_owned()];
        declared.insert(2, reference);
        let groups = group(
            4,
            4,
            r#"sequence_parallel = { kind = "ulysses", ulysses_degree = 4 }"#,
        );

        check(&declared, &groups).unwrap();
        assert_eq!(unread(&declared, &groups).unwrap(), ["transformer_ref"]);
    }

    /// A rank keeps in host storage the components of the blocks that hold it and state
    /// `weights = "host"`: a denoiser's network and VAEs on every rank of the group, nothing of a
    /// text encoder that keeps its weights on the device, and the whole model of a text model
    /// whose `model` block states it, or of a one-rank group that states the whole model so.
    #[test]
    fn a_rank_keeps_the_components_of_its_host_blocks_in_host_storage() {
        let mut declared = declared();
        declared[0].components = vec!["text_encoder".to_owned()];
        declared[1].components = vec!["transformer".to_owned(), "vae".to_owned()];
        declared[2].components = vec!["vae".to_owned()];
        declared[3].components = vec!["audio_vae".to_owned()];
        let mut groups = group(
            4,
            2,
            r#"sequence_parallel = { kind = "ulysses", ulysses_degree = 4 }
            weights = "host""#,
        );
        check(&declared, &groups).unwrap();

        let components = |names: &[&str]| {
            Some(Scope::Components(
                names.iter().map(|name| (*name).to_owned()).collect(),
            ))
        };
        for rank in 0..4 {
            let placed = place(&declared, &groups[0], rank).unwrap();
            assert_eq!(
                offloaded(Some(&declared), &groups[0], &placed).unwrap(),
                components(&["transformer", "vae"])
            );
        }

        // Every block on the device keeps nothing in host storage.
        groups[0].blocks.get_mut("transformer").unwrap().weights = BlockWeights::Device;
        let placed = place(&declared, &groups[0], 0).unwrap();
        assert_eq!(
            offloaded(Some(&declared), &groups[0], &placed).unwrap(),
            None
        );

        // The model block of a text model, and the whole model on one rank.
        let whole = parse(
            r#"
            [[worker_groups]]
            id = "model"
            ranks = ["cuda:0"]
            queue_depth = 2

            [worker_groups.blocks.model]
            weights = "host"
            "#,
        );
        assert_eq!(
            offloaded(None, &whole[0], &BTreeMap::new()).unwrap(),
            Some(Scope::Whole)
        );
        let placed = place(&declared, &whole[0], 0).unwrap();
        assert_eq!(
            offloaded(Some(&declared), &whole[0], &placed).unwrap(),
            components(&["audio_vae", "text_encoder", "transformer", "vae"])
        );
    }

    #[test]
    fn a_text_model_is_one_whole_block() {
        assert!(whole(&[Submodel::model()]));
        assert!(!whole(&declared()));
    }

    /// Each function of a block the rank is placed in is partitioned along the block's declared
    /// axes in declaration order, at the rank's place on each, an axis of one part as no
    /// partition; a function of a block of units or of a block the rank is not placed in is not.
    #[test]
    fn a_function_is_partitioned_along_the_axes_of_its_block() {
        let denoiser = Submodel {
            name: "transformer".to_owned(),
            components: Vec::new(),
            functions: vec!["denoise".to_owned(), "condition".to_owned()],
            partition: Partition::Mesh(vec![Axis::Sequence, Axis::Tensor]),
        };
        let encoder = Submodel {
            name: "text_encoder".to_owned(),
            components: Vec::new(),
            functions: vec!["encode".to_owned()],
            partition: Partition::Mesh(vec![Axis::Tensor]),
        };
        let decoder = Submodel {
            name: "video_decoder".to_owned(),
            components: Vec::new(),
            functions: vec!["decode_video".to_owned()],
            partition: Partition::Units,
        };
        let mesh = DeviceMesh {
            sequence: Split { parts: 2, index: 1 },
            tensor: Split { parts: 2, index: 0 },
            ..DeviceMesh::WHOLE
        };
        let placed = BTreeMap::from([
            ("transformer".to_owned(), mesh),
            ("text_encoder".to_owned(), DeviceMesh::WHOLE),
            ("video_decoder".to_owned(), DeviceMesh::WHOLE),
        ]);

        let partitioned = partitionings(&[denoiser, encoder, decoder], &placed, &[]);

        assert_eq!(
            partitioned.keys().collect::<Vec<_>>(),
            ["condition", "denoise", "encode"]
        );
        let encode = &partitioned["encode"];
        assert!(
            encode
                .members
                .iter()
                .all(|member| (member.rank, member.ranks) == (0, 0))
        );
        let denoise = &partitioned["denoise"];
        assert_eq!(denoise.axes, [Axis::Sequence, Axis::Tensor]);
        let places: Vec<(u64, u64)> = denoise
            .members
            .iter()
            .map(|member| (member.rank, member.ranks))
            .collect();
        assert_eq!(places, [(1, 2), (0, 2)]);
    }
}
