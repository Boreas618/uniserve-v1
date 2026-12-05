//! The description of an epoch update's target on one host, before any of its engines starts:
//! the `engine` command's describe mode, which a node's daemon runs so that the leader places the
//! target's ranks on the GPUs already holding their weights (`process::Describe`,
//! `docs/architecture.md`, Copy manifests).
//!
//! It opens the target's model on the meta device for each of the host's ranks, as a rank's start
//! does before it loads (no GPU memory, no share of a quota, no claim), states each rank's weights
//! as the copy manifest's storages ([`crate::memory::manifest::storage`]), reads the weights the
//! host's epochs retain from their weights manifests ([`storage::manifest::weights::sources`]),
//! and states what placing each rank on each GPU the launch gives the host's ranks costs
//! ([`Manifest::costs`]): the bytes of its weights that GPU already holds, and the time of the
//! busiest link into it for the rest. The leader solves the placement from those costs; the
//! daemon executes no package code, and this process, built from the daemon's image, does.
//!
//! Only this host's retained weights are read. Another host's lie on no GPU of this host, so
//! they add no bytes a placement here keeps; a target rank reads them over that host's link
//! wherever it is placed on this host.

use std::collections::{BTreeMap, BTreeSet};

use anyhow::{Context as _, Result, bail};
use platform::DeviceId;
use proto::config::{Describing, Description};
use storage::manifest::{Epoch, Manifest, Rank, Request, Storage};

use crate::memory::manifest;
use crate::memory::reload::MetaWeights;
use crate::memory::storage_key;
use crate::process::ranks::ModelRunner;

/// What placing each rank `describing.launch` places on its host on each GPU the launch gives
/// those ranks costs ([`Description`]).
///
/// # Errors
///
/// When the target's model cannot be opened on the meta device, two of the host's ranks share a
/// GPU (nothing to permute), the host's Storage Server or a GPU's identity cannot be read, or the
/// costs cannot be computed.
pub(crate) fn describe(describing: &Describing) -> Result<Description> {
    let launch = &describing.launch;
    // The model's opening keys its packages' kernels by the sources the launch records, as a
    // start does before it opens anything.
    crate::modules::kernels::serve(launch)?;
    let runners = ModelRunner::of(launch, None)
        .and_then(|base| base.ranks())
        .context("the target's ranks on this host")?;

    let mut devices = Vec::with_capacity(runners.len());
    for runner in &runners {
        let device = runner
            .device()
            .with_context(|| format!("rank {} of the target serves no device", runner.rank()))?;
        let ordinal = u32::try_from(device.0)
            .with_context(|| format!("rank {}'s device {device}", runner.rank()))?;
        devices.push(ordinal);
    }
    if devices.iter().collect::<BTreeSet<_>>().len() != devices.len() {
        bail!(
            "the target's ranks on this host share GPUs ({devices:?}): a placement permutes one \
             rank per GPU"
        );
    }

    // Each rank's weights as a load of them on its device asks for them, each once; a table the
    // model writes after its load is no weight another epoch retains.
    let mut ranks: Vec<Vec<(nn::WeightKey, Storage)>> = Vec::with_capacity(runners.len());
    for runner in &runners {
        let planned = MetaWeights::new();
        runner
            .load_text(&planned, &runner.experts())
            .with_context(|| {
                format!("opening rank {}'s model on the meta device", runner.rank())
            })?;
        let mut seen = BTreeSet::new();
        let mut weights = Vec::new();
        for (key, writable, _) in planned.into_loads() {
            let record = storage_key(&key);
            if writable || !seen.insert(record) {
                continue;
            }
            // A weight whose layout the copy manifest cannot state is read from the checkpoint
            // whatever its GPU holds, so no GPU holds bytes of it a placement keeps.
            if let Ok(storage) = manifest::storage(&key, record) {
                weights.push((key, storage));
            }
        }
        ranks.push(weights);
    }

    let rows = ranks.len();
    let unplaced = |devices: Vec<u32>| Description {
        local: vec![vec![0; devices.len()]; rows],
        seconds: vec![vec![0.0; devices.len()]; rows],
        devices,
    };
    let fingerprints = manifest::fingerprints(ranks.iter().flatten().map(|(key, _)| key));
    let Some(sources) = retained(describing, &fingerprints)? else {
        tracing::info!("no epoch of this host retains weights the target reads");
        return Ok(unplaced(devices));
    };

    // The GPUs the launch gives the host's ranks, by the identities the Storage Server names
    // them by.
    let mut gpus = Vec::with_capacity(devices.len());
    for ordinal in &devices {
        let device = DeviceId(i32::try_from(*ordinal).context("a CUDA ordinal past i32")?);
        let uuid = device
            .uuid()
            .with_context(|| format!("reading the identity of {device}"))?;
        gpus.push(uuid.0);
    }
    let request = Request {
        source: sources.epoch,
        target: Epoch {
            ranks: ranks
                .into_iter()
                .map(|weights| Rank {
                    gpu: None,
                    storages: weights.into_iter().map(|(_, storage)| storage).collect(),
                })
                .collect(),
        },
        gpus,
        links: sources.links,
        ends: sources.ends,
        task_ns: sources.task_ns,
    };
    let costs = Manifest::costs(&request)
        .map_err(|error| anyhow::anyhow!("the costs of placing the target's ranks: {error}"))?;
    tracing::info!(
        ?devices,
        local = ?costs.local,
        "described the target's ranks on this host"
    );
    Ok(Description {
        devices,
        local: costs.local,
        seconds: costs.seconds,
    })
}

/// The weights the epochs of the launch's deployment retain on this host that a process of the
/// target's epoch maps, as the copy manifest's source epoch, for a model of the weights whose
/// tensors have `fingerprints`; `None` when no epoch retains any, as on a host where no Storage
/// Server serves. Read as an operator of the host's Storage Server, which retains nothing for the
/// reader.
fn retained(
    describing: &Describing,
    fingerprints: &BTreeMap<String, String>,
) -> Result<Option<storage::manifest::weights::Sources>> {
    let launch = &describing.launch;
    let Some(socket) = &describing.socket else {
        return Ok(None);
    };
    let socket = std::path::Path::new(socket);
    let mut operator = storage::Client::connect(socket, storage::Role::Operator)
        .with_context(|| format!("connecting to the Storage Server at {}", socket.display()))?;
    let mut listing = operator
        .list()
        .context("listing the host's Storage Server")?;
    // A tensor an epoch private to the server published is granted to that epoch's processes
    // alone, so the target maps it no more than it copies from it.
    listing
        .tensors
        .retain(|tensor| tensor.maps_in(launch.epoch));
    let weights = operator
        .weights(launch.deployment.clone())
        .context("reading the weights manifests the host retains")?;
    let texts: BTreeMap<storage::Key, String> = weights
        .manifests
        .into_iter()
        .map(|manifest| (manifest.key, manifest.text))
        .collect();
    storage::manifest::weights::sources(&listing, &launch.deployment, None, fingerprints, |key| {
        Ok::<_, anyhow::Error>(texts.get(&key).cloned())
    })
}

#[cfg(test)]
mod tests {
    use std::num::NonZeroUsize;

    use proto::config::{DEFAULT_BLOCK, RankDevice, WorkerGroupConfig};
    use testkit::serving::{StorageServer, launch};

    use super::*;

    /// A target of two tensor ranks whose host places rank 0 on GPU 1 and rank 1 on GPU 0, at
    /// a Storage Server that retains no epoch's weights, or on a host where none serves: its
    /// description opens the model on the meta device for both ranks, states each rank's GPU in
    /// rank order, and no GPU holds bytes of either rank, so no placement of them keeps any. No
    /// GPU is touched.
    #[test]
    fn a_host_retaining_no_weights_describes_its_ranks_holding_nothing() {
        let server = StorageServer::start();
        let mut target = launch();
        let group = &mut target.engine_config.parallel.worker_groups[0];
        group.ranks.truncate(1);
        group.ranks[0].device = RankDevice::cuda(1);
        let mut second = group.ranks[0].clone();
        second.device = RankDevice::cuda(0);
        group.ranks.push(second);
        group.blocks = WorkerGroupConfig::single_block(DEFAULT_BLOCK, 2);
        target.engine_config.parallel.tensor_parallel_size = NonZeroUsize::new(2).unwrap();
        target.devices = vec![1, 0];
        target.world_size = 2;

        for socket in [Some(server.socket.to_string_lossy().into_owned()), None] {
            let description = describe(&Describing {
                launch: target.clone(),
                socket,
            })
            .unwrap();
            assert_eq!(description.devices, [1, 0]);
            assert_eq!(description.local, [[0, 0], [0, 0]]);
            assert_eq!(description.seconds, [[0.0, 0.0], [0.0, 0.0]]);
        }
    }
}
