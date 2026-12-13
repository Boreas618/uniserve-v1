//! The placement of a target's ranks on the GPUs of their hosts, before an epoch update or a
//! recovery starts any of them (`docs/architecture.md`, Copy manifests).
//!
//! A target that states none of `device_config.devices`, `device_config.device` and
//! `worker_groups` has each host's ranks numbered from GPU 0, an order that says nothing about
//! where the weights its ranks read already lie. A change of the tensor-parallel degree moves
//! every rank's rows and columns; in the numbered order the target's ranks land on GPUs that hold
//! other ranks' slices and copy nearly every byte over the links. Before anything starts, the
//! leader asks the node of each host of each target replica to describe the target there
//! ([`EngineControl::describe`]): the node's engine command opens the target's model on the meta
//! device and states, for each of the host's ranks and each GPU the launch gives them, the bytes
//! of its weights that GPU already holds and the link time for the rest. The leader solves the
//! assignment of the most local bytes, then the least link time ([`storage::manifest::place`]),
//! and moves the host's ranks among the host's GPUs accordingly.
//!
//! Ranks stay on their hosts: an engine process serves consecutive ranks of one host, so a
//! placement is a permutation of the GPUs each host's launch gives. The cost of a rank on a GPU
//! of one host is independent of the other hosts' assignment, so each host's solve is that
//! host's part of the global optimum. The numbered order stays unless the solve is strictly
//! better, so a host that retains none of the target's weights, or one already in its best
//! order, keeps the order the configuration resolves to. Any description that fails or does not
//! end within [`DESCRIBE_BOUND`] refuses the whole change, naming the host: there is no second
//! order to fall back to.

use std::collections::BTreeMap;
use std::sync::Arc;
use std::time::Duration;

use proto::config::{DeviceKind, EngineArgs, EngineConfig, RankDevice};
use storage::manifest::Costs;
use tracing::info;

use crate::config::Config;
use crate::engine::control::EngineControl;
use crate::updates::UpdateError;

/// How long the leader waits for every host's description of a target: the bound each node
/// holds its description's process to ([`crate::supervision::describe::BOUND`]), and a margin for
/// the node's reply, so an overrunning description is refused with the node's own reason and
/// its process already ended.
const DESCRIBE_BOUND: Duration =
    crate::supervision::describe::BOUND.saturating_add(Duration::from_secs(30));

/// Whether `target` states the devices its ranks run on (a worker-group layout, a device kind
/// other than CUDA, or an order of CUDA devices): such ranks run where they are stated, and the
/// leader places only ranks that state none.
pub(super) fn states_devices(target: &Config) -> bool {
    target.placement.worker_groups.is_some()
        || target.placement.device.device != DeviceKind::Cuda
        || !target.placement.device.devices.is_empty()
}

/// The GPU each placed rank moves to: by host and the CUDA ordinal the configuration numbers
/// the rank's GPU with, the ordinal the rank runs on. Each host's entries are a permutation of
/// the GPUs its launches give, so applying it to the configuration moves no rank off its host
/// and puts no two ranks on one GPU.
#[derive(Debug, Default, Clone, PartialEq, Eq)]
pub(super) struct RankPermutation(BTreeMap<(String, u32), u32>);

impl RankPermutation {
    /// Moves each rank of `config` that the placement places to its GPU; every other rank stays.
    pub(super) fn apply(&self, config: &mut EngineConfig) {
        for group in &mut config.parallel.worker_groups {
            for rank in &mut group.ranks {
                let Some(ordinal) = rank.device.cuda_ordinal() else {
                    continue;
                };
                if let Some(placed) = self.0.get(&(rank.host.clone(), ordinal)) {
                    rank.device = RankDevice::cuda(*placed);
                }
            }
        }
    }
}

/// The placement of the ranks of `launches` (target replicas' launch arguments, each in the
/// numbered order its configuration resolves to) from each host's description of them.
///
/// # Errors
///
/// Refuses the change when a host's launch cannot be stated, a host's description fails, does
/// not end within [`DESCRIBE_BOUND`], or does not describe the launch's ranks and GPUs, or the
/// solve fails; the reason names the host.
pub(super) async fn place(
    control: &Arc<EngineControl>,
    launches: &[EngineArgs],
) -> Result<RankPermutation, UpdateError> {
    let refused = |error: anyhow::Error| UpdateError::Refused(format!("{error:#}"));
    let mut hosts = Vec::new();
    for args in launches {
        hosts.extend(control.host_launches(args).map_err(refused)?);
    }

    // Every host describes at once; each description is a process of its own on its node, which
    // the node's service waits for off its own loop. The serving engines and their admission go
    // on meanwhile: a description opens no GPU memory, holds no claim and asks no engine. Its
    // time counts toward every update's, so each host's and the whole wait are logged.
    let began = std::time::Instant::now();
    let deadline = tokio::time::Instant::now() + DESCRIBE_BOUND;
    let describing: Vec<_> = hosts
        .into_iter()
        .map(|launch| {
            let control = Arc::clone(control);
            let host = launch.host.clone();
            let devices = launch.devices.clone();
            let described = tokio::task::spawn_blocking(move || {
                let began = std::time::Instant::now();
                control
                    .describe(&launch)
                    .map(|description| (description, began.elapsed()))
            });
            (host, devices, described)
        })
        .collect();

    let mut placement = RankPermutation::default();
    for (host, devices, described) in describing {
        let (description, took) = match tokio::time::timeout_at(deadline, described).await {
            Ok(Ok(Ok(described))) => described,
            Ok(Ok(Err(error))) => return Err(refused(error)),
            Ok(Err(error)) => {
                return Err(UpdateError::Refused(format!(
                    "describing the target on {host} did not complete: {error}"
                )));
            }
            Err(_) => {
                return Err(UpdateError::Refused(format!(
                    "describing the target on {host} did not end within {} s",
                    DESCRIBE_BOUND.as_secs()
                )));
            }
        };
        info!(
            %host,
            seconds = took.as_secs_f64(),
            "the host described the target"
        );
        let moves = solve(&host, &devices, &description).map_err(|error| {
            UpdateError::Refused(format!("placing the target on {host}: {error:#}"))
        })?;
        for (from, to) in moves {
            placement.0.insert((host.clone(), from), to);
        }
    }
    info!(
        seconds = began.elapsed().as_secs_f64(),
        "placed the target's ranks from every host's description"
    );
    Ok(placement)
}

/// Where each GPU's rank of `host` moves, from the host's `description` of the ranks a launch
/// gives `devices`: `(the GPU the numbered order puts a rank on, the GPU the rank runs on)`.
/// Logs the costs and the placement, so a reader can check the placement against the costs.
fn solve(
    host: &str,
    devices: &[u32],
    description: &proto::config::Description,
) -> anyhow::Result<Vec<(u32, u32)>> {
    let described = &description.devices;
    let mut stated = devices.to_vec();
    let mut found = described.clone();
    stated.sort_unstable();
    found.sort_unstable();
    anyhow::ensure!(
        stated == found,
        "the host described ranks on GPUs {described:?} for a launch of GPUs {devices:?}"
    );
    let ranks = described.len();
    fn square<T>(rows: &[Vec<T>], ranks: usize) -> bool {
        rows.len() == ranks && rows.iter().all(|row| row.len() == ranks)
    }
    anyhow::ensure!(
        square(&description.local, ranks) && square(&description.seconds, ranks),
        "the host described costs that are not one per rank and GPU of its {ranks} ranks"
    );

    // Row `rank` is the rank on `described[rank]` in the numbered order; column `gpu` is
    // `described[gpu]`.
    let costs = Costs {
        local: description.local.clone(),
        seconds: description.seconds.clone(),
    };
    let numbered: Vec<usize> = (0..ranks).collect();
    let solved = storage::manifest::place(&costs)?;
    let (kept, held) = (costs.local_bytes(&numbered), costs.local_bytes(&solved));
    let better = held > kept || (held == kept && costs.seconds(&solved) < costs.seconds(&numbered));
    let placed = if better { solved } else { numbered };
    info!(
        %host,
        devices = ?described,
        local = ?description.local,
        placed = ?placed.iter().map(|gpu| described[*gpu]).collect::<Vec<_>>(),
        local_bytes = costs.local_bytes(&placed),
        numbered_local_bytes = kept,
        "placed the target's ranks on the GPUs holding their weights"
    );
    Ok(described
        .iter()
        .zip(&placed)
        .map(|(from, gpu)| (*from, described[*gpu]))
        .collect())
}
