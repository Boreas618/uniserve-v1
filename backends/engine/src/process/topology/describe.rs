//! The description of an epoch update's target on one host, before any of its engines starts:
//! the `engine` command's describe mode, which a node's daemon runs so that the leader places the
//! target's ranks on the GPUs already holding their weights (`process::Describe`,
//! `docs/architecture.md`, Copy manifests).
//!
//! It opens the target's model on the meta device for each of the host's ranks, as a rank's start
//! does before it loads (no GPU memory, no share of a quota, no claim), states each rank's weights
//! as the copy manifest's storages ([`crate::storage::manifest::storage`]), reads the weights the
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
use std::time::Instant;

use anyhow::{Context as _, Result, anyhow, bail};
use platform::DeviceId;
use proto::config::{Describing, Description};
use storage::manifest::weights::{Fingerprints, Retained};
use storage::manifest::{Epoch, Manifest, Rank, Request, Storage};

use super::ranks::ModelRunner;
use crate::storage::manifest;
use crate::storage::storage_key;
use platform::Background;
use weights::MetaWeights;

/// What placing each rank `describing.launch` places on its host on each GPU the launch gives
/// those ranks costs ([`Description`]).
///
/// The description sits on every placed update's path, so its two halves run at once: the
/// host's retained weights manifests are read and parsed on a thread of their own
/// ([`read_retained`]) while the model opens on the meta device and each rank's weights are
/// planned and laid out, each rank on a thread of its own ([`plan`]), and the model's
/// fingerprints are gathered from the ranks' storages. The fingerprints then select the retained
/// storages, and the costs follow.
///
/// # Errors
///
/// When the target's model cannot be opened on the meta device, two of the host's ranks share a
/// GPU (nothing to permute), the host's Storage Server or a GPU's identity cannot be read, or the
/// costs cannot be computed.
pub fn describe(background: &Background, describing: &Describing) -> Result<Description> {
    let began = Instant::now();
    std::thread::scope(|scope| {
        let reading = scope.spawn(|| read_retained(describing));
        let (plan, mut phases) = plan(background, describing)?;
        // The fingerprints are read from the ranks' storages, whose fields name each tensor by
        // its fingerprint, so no weight is hashed twice; they borrow the fields' names, over a
        // million for a checkpoint of one module an expert, while the manifests may still be
        // read.
        let fingerprints: Fingerprints = plan
            .ranks
            .iter()
            .flatten()
            .flat_map(manifest::stated_fingerprints)
            .collect();
        phases.ended("fingerprints");
        let (retained_state, read_phases) = reading
            .join()
            .unwrap_or_else(|_| Err(anyhow!("reading the host's retained weights panicked")))?;
        phases.ended("joined");

        let rows = plan.ranks.len();
        let unplaced = |devices: Vec<u32>| Description {
            local: vec![vec![0; devices.len()]; rows],
            seconds: vec![vec![0.0; devices.len()]; rows],
            devices,
        };
        let sources = retained_state
            .as_ref()
            .and_then(|(_, retained)| retained.sources(&fingerprints));
        // The ranks' storages move into the request below; the fingerprints that borrow them
        // end here.
        drop(fingerprints);
        phases.ended("sources");
        let Some(sources) = sources else {
            tracing::info!("no epoch of this host retains weights the target reads");
            phases.log(began, &read_phases);
            release((retained_state, plan.ranks, plan.records));
            return Ok(unplaced(plan.devices));
        };

        // The GPUs the launch gives the host's ranks, by the identities the Storage Server names
        // them by.
        let mut gpus = Vec::with_capacity(plan.devices.len());
        for ordinal in &plan.devices {
            let device = DeviceId(i32::try_from(*ordinal).context("a CUDA ordinal past i32")?);
            let uuid = device
                .uuid()
                .with_context(|| format!("reading the identity of {device}"))?;
            gpus.push(uuid.0);
        }
        phases.ended("identities");
        let request = Request {
            source: sources.epoch,
            target: Epoch {
                ranks: plan
                    .ranks
                    .into_iter()
                    .map(|storages| Rank {
                        gpu: None,
                        storages,
                    })
                    .collect(),
            },
            gpus,
            bandwidths: sources.bandwidths,
            task_ns: sources.task_ns,
        };
        let costs = Manifest::costs(&request)
            .map_err(|error| anyhow!("the costs of placing the target's ranks: {error}"));
        phases.ended("costs");
        let verified = match (&costs, retained_state.as_ref()) {
            (Ok(costs), Some((listing, retained))) => verify_placed_manifest(
                &describing.launch.deployment,
                listing,
                retained,
                &request,
                &plan.records,
                costs,
            ),
            _ => Ok(()),
        };
        phases.ended("manifest");
        release((retained_state, request, plan.records));
        let costs = costs?;
        verified?;
        phases.log(began, &read_phases);
        tracing::info!(
            devices = ?plan.devices,
            local = ?costs.local,
            "described the target's ranks on this host"
        );
        Ok(Description {
            devices: plan.devices,
            local: costs.local,
            seconds: costs.seconds,
        })
    })
}

/// Verifies the copy manifest for the target's exact post-placement GPU assignment BEFORE any
/// target engine spawns or triggers `SwitchReclaim` on serving GPUs.
///
/// Mirrors both `placement::solve`'s placement rule and `derive::plan_host`'s exclusion of
/// weights already retained on each target GPU so an invalid transfer plan (such as an
/// `OverlappingWrite` on one DP replica) fails the entire epoch update cleanly in `describe`
/// without evicting a single byte of serving KV cache.
fn verify_placed_manifest(
    deployment: &str,
    listing: &storage::protocol::Listing,
    retained: &Retained,
    request: &Request,
    records: &[Vec<storage::Key>],
    costs: &storage::manifest::Costs,
) -> Result<()> {
    let rows = request.target.ranks.len();
    if rows == 0 || request.gpus.len() != rows {
        return Ok(());
    }
    let numbered: Vec<usize> = (0..rows).collect();
    let solved = storage::manifest::place(costs)
        .map_err(|error| anyhow!("solving placement for manifest verification: {error}"))?;
    let (kept, held) = (costs.local_bytes(&numbered), costs.local_bytes(&solved));
    let better = held > kept || (held == kept && costs.seconds(&solved) < costs.seconds(&numbered));
    let placed = if better { solved } else { numbered };

    let mut placed_ranks = Vec::with_capacity(rows);
    for (rank_idx, rank) in request.target.ranks.iter().enumerate() {
        let gpu = request.gpus[placed[rank_idx]];
        let already = storage::manifest::weights::retained_on(listing, deployment, None, gpu);
        let rank_records = records.get(rank_idx).map(Vec::as_slice).unwrap_or(&[]);
        let storages: Vec<Storage> = rank
            .storages
            .iter()
            .enumerate()
            .filter(|&(idx, _)| {
                rank_records
                    .get(idx)
                    .is_none_or(|record| !already.contains(record))
            })
            .map(|(_, storage)| storage.clone())
            .collect();
        if !storages.is_empty() {
            placed_ranks.push(Rank {
                gpu: Some(gpu),
                storages,
            });
        }
    }
    if placed_ranks.is_empty() {
        return Ok(());
    }

    let fingerprints: Fingerprints = placed_ranks
        .iter()
        .flat_map(|rank| rank.storages.iter())
        .flat_map(manifest::stated_fingerprints)
        .collect();
    let Some(sources) = retained.sources(&fingerprints) else {
        return Ok(());
    };
    drop(fingerprints);

    let verify_request = Request {
        source: sources.epoch,
        target: Epoch {
            ranks: placed_ranks,
        },
        gpus: request.gpus.clone(),
        bandwidths: sources.bandwidths,
        task_ns: sources.task_ns,
    };
    Manifest::compute(&verify_request).map_err(|error| {
        anyhow!("verifying the host's weights' copy manifest before spawn: {error}")
    })?;
    Ok(())
}

/// Frees `working`, a description's working state, on a thread of its own. It holds every field
/// of the host's retained weights and of the target's (millions of strings for a checkpoint of
/// one module an expert), and freeing them takes longer than computing the costs from them; the
/// description waits for none of it, so it is returned at once, and a description's process
/// ends once its output is written, whether the thread has ended or not.
fn release<T: Send + 'static>(working: T) {
    let freeing = std::thread::Builder::new()
        .name("describe-free".to_owned())
        .spawn(move || drop(working));
    // Without a thread, the state is freed here, as it would be had it never been handed over.
    if let Err(error) = freeing {
        tracing::debug!(%error, "freeing a description's working state in place");
    }
}

/// The target's ranks on this host as a description needs them: each rank's GPU in rank order,
/// and each rank's weights as copy-manifest storages, whose fields name each tensor by its
/// fingerprint.
struct DescribePlan {
    devices: Vec<u32>,
    ranks: Vec<Vec<Storage>>,
    records: Vec<Vec<storage::Key>>,
}

/// Opens the target's model on the meta device for each of the host's ranks, as a rank's start
/// does before it loads (no GPU memory, no share of a quota, no claim), and states each rank's
/// weights as the copy manifest's storages, the ranks on threads of their own: each rank's load
/// is planned apart from the others'.
fn plan(background: &Background, describing: &Describing) -> Result<(DescribePlan, Phases)> {
    let launch = &describing.launch;
    let mut phases = Phases::new();
    // Each describe call owns its own SourceScope so concurrent describes or tests never share
    // mutable kernel source state.
    let source_scope = ops::SourceScope::new();
    let _source_guard = source_scope.enter();
    // The model's opening keys its packages' kernels by the sources the launch records, as a
    // start does before it opens anything; CUDA initialises here, for the GPUs' properties.
    crate::modules::kernels::serve_in(&source_scope, launch)?;
    phases.ended("kernels");
    let runners = ModelRunner::of(launch, None)
        .and_then(|base| base.ranks())
        .context("the target's ranks on this host")?;
    phases.ended("open");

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

    let planned = std::thread::scope(|scope| {
        let planning: Vec<_> = runners
            .iter()
            .map(|runner| {
                let source_scope = source_scope.clone();
                background.spawn_in(scope, move |background| {
                    let _guard = source_scope.enter();
                    rank_storages(background, runner)
                })
            })
            .collect();
        planning
            .into_iter()
            .map(|planning| {
                planning
                    .join()
                    .unwrap_or_else(|_| Err(anyhow!("planning a rank's weights panicked")))
            })
            .collect::<Result<Vec<_>>>()
    })?;
    let (ranks, records): (Vec<_>, Vec<_>) = planned.into_iter().unzip();
    phases.ended("ranks");
    Ok((
        DescribePlan {
            devices,
            ranks,
            records,
        },
        phases,
    ))
}

/// The weights of `runner`'s rank as a load of them on its device asks for them, each once, as
/// copy-manifest storages alongside their retention record keys; a table the model writes after
/// its load is no weight another epoch retains.
fn rank_storages(
    background: &Background,
    runner: &ModelRunner,
) -> Result<(Vec<Storage>, Vec<storage::Key>)> {
    let planned = MetaWeights::new();
    runner
        .open_text(background, &planned, &runner.experts())
        .with_context(|| format!("opening rank {}'s model on the meta device", runner.rank()))?;
    let mut seen = BTreeSet::new();
    let mut storages = Vec::new();
    let mut records = Vec::new();
    for (key, writable, _) in planned.into_loads() {
        let record = storage_key(&key);
        if writable || key.residency == weights::Residency::HostMapped || !seen.insert(record) {
            continue;
        }
        // A weight whose layout the copy manifest cannot state is read from the checkpoint
        // whatever its GPU holds, so no GPU holds bytes of it a placement keeps.
        if let Ok(storage) = manifest::storage(&key, record) {
            storages.push(storage);
            records.push(record);
        }
    }
    Ok((storages, records))
}

/// The weights manifests the epochs of the launch's deployment retain on this host, read and
/// parsed for a process of the target's epoch ([`Retained`]), alongside the filtered Storage
/// Server listing; `None` on a host where no Storage Server serves. Read as an operator of the
/// host's Storage Server, which retains nothing for the reader. Returns the time of each of its
/// phases beside.
fn read_retained(
    describing: &Describing,
) -> Result<(Option<(storage::protocol::Listing, Retained)>, Phases)> {
    let mut phases = Phases::new();
    let launch = &describing.launch;
    let Some(socket) = &describing.socket else {
        return Ok((None, phases));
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
    phases.ended("listing");
    let weights = operator
        .weights(launch.deployment.clone())
        .context("reading the weights manifests the host retains")?;
    phases.ended("manifests");
    let mut texts: BTreeMap<storage::Key, String> = weights
        .manifests
        .into_iter()
        .map(|manifest| (manifest.key, manifest.text))
        .collect();
    let retained = Retained::read(&listing, &launch.deployment, None, |key| {
        Ok::<_, anyhow::Error>(texts.remove(&key))
    })?;
    phases.ended("parse");
    Ok((Some((listing, retained)), phases))
}

/// The wall time each phase of one path of a description took, so its cost within an epoch
/// update's preparation is read from the node's log. The model's path: `kernels` (CUDA's
/// initialisation and the kernels' keys), `open` (the model package for the host's ranks),
/// `ranks` (every rank's weights planned on the meta device and laid out as storages, the ranks
/// at once), `fingerprints`, `joined` (the wait for the retained weights' path), `sources` (the
/// retained storages the fingerprints select), `identities` (the GPUs' UUIDs) and `costs`. The
/// retained weights' path: `listing`, `manifests` (the texts the Storage Server returns) and
/// `parse`.
struct Phases {
    last: Instant,
    took: Vec<(&'static str, f64)>,
}

impl Phases {
    fn new() -> Self {
        Self {
            last: Instant::now(),
            took: Vec::new(),
        }
    }

    /// Records the phase `name` as the time since the last phase ended.
    fn ended(&mut self, name: &'static str) {
        let now = Instant::now();
        self.took
            .push((name, now.duration_since(self.last).as_secs_f64() * 1e3));
        self.last = now;
    }

    /// Logs the model path's phases, `read`'s (the retained weights' path) and the whole time
    /// since `began`.
    /// The host clock's instant at the end (`logged_unix_ms`) states, against the instants the
    /// node logs the process's start and end at, what the process's start and exit took.
    fn log(&self, began: Instant, read: &Self) {
        let total = began.elapsed();
        let logged_unix_ms = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map_or(0.0, |since| since.as_secs_f64() * 1e3);
        tracing::info!(
            phases_ms = ?self.took,
            read_ms = ?read.took,
            total_ms = total.as_secs_f64() * 1e3,
            began_unix_ms = logged_unix_ms - total.as_secs_f64() * 1e3,
            logged_unix_ms,
            "the description's phases"
        );
    }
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
        platform::background::run(platform::Admission::Immediate, |background| {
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
                let description = describe(
                    background,
                    &Describing {
                        launch: target.clone(),
                        socket,
                    },
                )
                .unwrap();
                assert_eq!(description.devices, [1, 0]);
                assert_eq!(description.local, [[0, 0], [0, 0]]);
                assert_eq!(description.seconds, [[0.0, 0.0], [0.0, 0.0]]);
            }
        });
    }

    /// A description plans a rank's weights by the model's open alone: the open asks for every
    /// weight the rank's load asks for, in the load's order, with the same bytes and the same
    /// writability, so the storages a placement is costed over are those the update loads. Both
    /// run on the meta device and allocate no GPU memory, but the load's shape probe runs a
    /// forward whose kernels read the device properties of the process's first visible GPU
    /// (`kernels::properties`), which initialises the CUDA driver: the test needs a visible GPU.
    #[test]
    fn a_ranks_open_asks_for_the_weights_its_load_asks_for() {
        platform::background::run(platform::Admission::Immediate, |background| {
            let launch = launch();
            let sources = ops::SourceScope::new();
            let _guard = sources.enter();
            crate::modules::kernels::serve_in(&sources, &launch).unwrap();
            let runner = ModelRunner::of(&launch, None)
                .and_then(|base| base.ranks())
                .unwrap()
                .remove(0);
            let experts = runner.experts();

            let loaded = MetaWeights::new();
            runner.load_text(background, &loaded, &experts).unwrap();
            let opened = MetaWeights::new();
            runner.open_text(background, &opened, &experts).unwrap();

            let loads = loaded.into_loads();
            assert!(!loads.is_empty());
            assert_eq!(opened.into_loads(), loads);
        });
    }
}
