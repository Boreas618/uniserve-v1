//! Verus-verified transfer plan validation for computed manifests.

use std::collections::HashMap;

use super::super::{Endpoint, Error, Manifest, Request, Result, Side, Space, Storage};

/// Gates `manifest` against `request` through the Verus-verified transfer plan checker
/// (`hlse_core::transfer_plan::check_plan`), proving distinct in-range target GPUs, strictly
/// increasing copy rounds, valid non-overflowing 2D strided source/target extents within storage
/// and staging bounds, and pairwise byte-disjoint target writes across all copies, fills, and
/// read-only mapped chunks.
pub(in crate::manifest) fn verify(request: &Request, manifest: &Manifest) -> Result<()> {
    use hlse_core::transfer_plan::{
        PlanCopy, PlanMapping, Strided, TargetWrite, TransferPlan, check_plan,
    };

    if manifest.gpus.len() != request.target.ranks.len() {
        return Err(Error::Manifest(format!(
            "transfer plan assigns {} GPUs for {} target ranks",
            manifest.gpus.len(),
            request.target.ranks.len()
        )));
    }
    let num_gpus = u32::try_from(request.gpus.len())
        .map_err(|_| Error::Manifest("request GPU count exceeds u32".into()))?;
    let target_gpus: Vec<u32> = manifest
        .gpus
        .iter()
        .map(|gpu| {
            request
                .gpus
                .iter()
                .position(|candidate| candidate == gpu)
                .and_then(|idx| u32::try_from(idx).ok())
                .ok_or_else(|| {
                    Error::Manifest("transfer plan assigns a GPU outside the request".into())
                })
        })
        .collect::<Result<Vec<_>>>()?;

    let storage_bound = |storage: &Storage| -> u64 {
        let chunk_end = storage
            .chunks
            .iter()
            .map(|chunk| chunk.offset.saturating_add(chunk.length))
            .max()
            .unwrap_or(0);
        storage.layout.bytes.max(chunk_end)
    };

    let mut source_spaces: Vec<u64> = Vec::new();
    let mut source_storages: HashMap<(u32, u32), u32> = HashMap::new();
    for (rank, epoch_rank) in request.source.ranks.iter().enumerate() {
        for (storage, held) in epoch_rank.storages.iter().enumerate() {
            let id = u32::try_from(source_spaces.len())
                .map_err(|_| Error::Manifest("source space count exceeds u32".into()))?;
            source_spaces.push(storage_bound(held));
            source_storages.insert((rank as u32, storage as u32), id);
        }
    }

    let mut target_spaces: Vec<u64> = Vec::new();
    let mut target_storages: HashMap<(u32, u32), u32> = HashMap::new();
    for (rank, epoch_rank) in request.target.ranks.iter().enumerate() {
        for (storage, held) in epoch_rank.storages.iter().enumerate() {
            let id = u32::try_from(target_spaces.len())
                .map_err(|_| Error::Manifest("target space count exceeds u32".into()))?;
            target_spaces.push(storage_bound(held));
            target_storages.insert((rank as u32, storage as u32), id);
        }
    }

    let mut source_stagings: HashMap<u32, u32> = HashMap::new();
    let mut target_stagings: HashMap<u32, u32> = HashMap::new();
    for (index, staging) in manifest.stagings.iter().enumerate() {
        let staging_idx = u32::try_from(index)
            .map_err(|_| Error::Manifest("staging index exceeds u32".into()))?;
        match staging.side {
            Side::Source => {
                let id = u32::try_from(source_spaces.len())
                    .map_err(|_| Error::Manifest("source space count exceeds u32".into()))?;
                source_spaces.push(staging.bytes);
                source_stagings.insert(staging_idx, id);
            }
            Side::Target => {
                let id = u32::try_from(target_spaces.len())
                    .map_err(|_| Error::Manifest("target space count exceeds u32".into()))?;
                target_spaces.push(staging.bytes);
                target_stagings.insert(staging_idx, id);
            }
        }
    }

    let resolve_source = |endpoint: &Endpoint| -> Result<u32> {
        match endpoint.space {
            Space::Storage { storage } => source_storages
                .get(&(endpoint.rank, storage))
                .copied()
                .ok_or_else(|| {
                    Error::Manifest(format!(
                        "copy reads unknown source storage ({}, {storage})",
                        endpoint.rank
                    ))
                }),
            Space::Staging { staging } => source_stagings.get(&staging).copied().ok_or_else(|| {
                Error::Manifest(format!("copy reads unknown source staging {staging}"))
            }),
        }
    };
    let resolve_target = |endpoint: &Endpoint| -> Result<u32> {
        match endpoint.space {
            Space::Storage { storage } => target_storages
                .get(&(endpoint.rank, storage))
                .copied()
                .ok_or_else(|| {
                    Error::Manifest(format!(
                        "copy writes unknown target storage ({}, {storage})",
                        endpoint.rank
                    ))
                }),
            Space::Staging { staging } => target_stagings.get(&staging).copied().ok_or_else(|| {
                Error::Manifest(format!("copy writes unknown target staging {staging}"))
            }),
        }
    };

    let mut write_keys: Vec<(u32, u64)> =
        Vec::with_capacity(manifest.copies.len() + manifest.fills.len() + manifest.mappings.len());

    let mut plan_copies: Vec<PlanCopy> = Vec::with_capacity(manifest.copies.len());
    for copy in &manifest.copies {
        let source_space = resolve_source(&copy.source)?;
        let target_space = resolve_target(&copy.target)?;
        write_keys.push((target_space, copy.target.offset));
        plan_copies.push(PlanCopy {
            source_space,
            source: Strided {
                offset: copy.source.offset,
                length: copy.length,
                rows: copy.rows,
                pitch: copy.source_pitch,
            },
            target_space,
            target: Strided {
                offset: copy.target.offset,
                length: copy.length,
                rows: copy.rows,
                pitch: copy.target_pitch,
            },
        });
    }

    let mut plan_fills: Vec<TargetWrite> = Vec::with_capacity(manifest.fills.len());
    for fill in &manifest.fills {
        let space = target_storages
            .get(&(fill.rank, fill.storage))
            .copied()
            .ok_or_else(|| {
                Error::Manifest(format!(
                    "fill writes unknown target storage ({}, {})",
                    fill.rank, fill.storage
                ))
            })?;
        write_keys.push((space, fill.offset));
        plan_fills.push(TargetWrite {
            space,
            region: Strided {
                offset: fill.offset,
                length: fill.length,
                rows: fill.rows,
                pitch: fill.pitch,
            },
        });
    }

    let mut plan_mappings: Vec<PlanMapping> = Vec::with_capacity(manifest.mappings.len());
    for mapping in &manifest.mappings {
        let source_space = source_storages
            .get(&(mapping.source_rank, mapping.source_storage))
            .copied()
            .ok_or_else(|| {
                Error::Manifest(format!(
                    "mapping reads unknown source storage ({}, {})",
                    mapping.source_rank, mapping.source_storage
                ))
            })?;
        let target_space = target_storages
            .get(&(mapping.rank, mapping.storage))
            .copied()
            .ok_or_else(|| {
                Error::Manifest(format!(
                    "mapping writes unknown target storage ({}, {})",
                    mapping.rank, mapping.storage
                ))
            })?;
        let src_chunk = request
            .source
            .ranks
            .get(mapping.source_rank as usize)
            .and_then(|r| r.storages.get(mapping.source_storage as usize))
            .and_then(|s| s.chunks.get(mapping.source_chunk as usize))
            .ok_or_else(|| Error::Manifest("mapping names an unknown source chunk".into()))?;
        let dst_chunk = request
            .target
            .ranks
            .get(mapping.rank as usize)
            .and_then(|r| r.storages.get(mapping.storage as usize))
            .and_then(|s| s.chunks.get(mapping.chunk as usize))
            .ok_or_else(|| Error::Manifest("mapping names an unknown target chunk".into()))?;
        if src_chunk.length != dst_chunk.length {
            return Err(Error::Manifest(
                "mapping source and target chunk lengths differ".into(),
            ));
        }
        write_keys.push((target_space, dst_chunk.offset));
        plan_mappings.push(PlanMapping {
            source_space,
            source_offset: src_chunk.offset,
            target_space,
            target_offset: dst_chunk.offset,
            length: dst_chunk.length,
        });
    }

    let mut write_order: Vec<usize> = (0..write_keys.len()).collect();
    write_order.sort_unstable_by_key(|&i| write_keys[i]);

    check_plan(&TransferPlan {
        num_gpus,
        target_gpus: &target_gpus,
        source_spaces: &source_spaces,
        target_spaces: &target_spaces,
        copies: &plan_copies,
        fills: &plan_fills,
        mappings: &plan_mappings,
        rounds: &manifest.rounds.0,
        write_order: &write_order,
    })
    .map_err(|err| Error::Manifest(format!("transfer plan verification failed: {err:?}")))
}
