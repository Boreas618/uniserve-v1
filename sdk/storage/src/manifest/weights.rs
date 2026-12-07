//! The weight manifests ranks retain, and the source epoch they make.
//!
//! A rank that retains its weights at its host's Storage Server retains,
//! beside them, a manifest for each of its devices: host bytes of JSON text
//! under the name [`NAME`] that state the manifest's [`VERSION`], the digest
//! of what determines each tensor's values (`fingerprints`, by the tensor a
//! field names before its `/`), and its storages ([`RetainedStorage`]):
//! each one's device, layout and chunks. A weight is one storage of one
//! chunk, keyed by the record its GPU's copy is retained under, at its
//! offset in the allocation that holds it. The engine writes it
//! (`engine::storage::manifest`); the ranks of an epoch
//! that receives weights and the ranks a daemon prepares it with
//! read the storages of every manifest an epoch retains as the source epoch
//! of a copy manifest ([`sources`]), all from the same listing and texts and
//! by the fingerprints of the whole model, so all compute the same source
//! epoch.

use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};

use serde::{Deserialize, Serialize};

use super::{Binding, Epoch, Gpu, Rank, Storage};
use crate::Key;
use crate::records::{Location, Sharing};
use crate::transfer::{
    EndBandwidth, Link, LinkBandwidth, LinkEnd, Listing, PoolBandwidth, ReadBandwidth,
    RetainedWeights, RowBandwidth, TensorListing,
};

/// The name a rank's manifest is retained under, by which the manifests an
/// epoch retains are found.
pub const NAME: &str = "weights manifest";

/// The version of the manifest the worker writes and reads; a manifest of
/// another version names no storage.
pub const VERSION: u64 = 9;

/// One retained storage of a manifest.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct RetainedStorage {
    /// The index of the storage's device among the devices the manifest
    /// describes (one per manifest a rank's device writes); `None` for the
    /// host region of a stack streamed from host storage.
    pub device: Option<usize>,
    #[serde(flatten)]
    pub storage: Storage,
}

/// The GPUs of a host that hold each retained chunk, by the chunk's key.
type Held = HashMap<Key, BTreeSet<Gpu>>;

/// What a reader takes from a manifest's text: its version, fingerprints
/// and storages.
#[derive(Deserialize)]
struct Read {
    version: u64,
    fingerprints: HashMap<String, String, super::Names>,
    storages: Vec<RetainedStorage>,
}

/// The weights one epoch retains on a host, as the source epoch of a copy
/// manifest, and the links, ends, pools and row rates its Transfer Server measured:
/// none until its Transfer Server reported them, while a manifest maps what each
/// GPU retains and copies nothing.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Sources {
    pub epoch: Epoch,
    pub links: Vec<LinkBandwidth>,
    pub ends: Vec<EndBandwidth>,
    /// The fixed cost of one transfer task the host's Storage Server timed; zero until it did.
    pub task_ns: u64,
    /// The host's pools of links that share one rate ([`super::Request::pools`]).
    #[serde(default)]
    pub pools: Vec<PoolBandwidth>,
    /// The host's rates of pitched copies by class and row width ([`super::Request::rows`]).
    #[serde(default)]
    pub rows: Vec<RowBandwidth>,
}

/// A daemon's executable weight redistribution. Main processes consume this
/// exact request and manifest; they do not independently choose another.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Transfer {
    pub request: super::Request,
    pub manifest: super::Manifest,
}

/// A model's tensors, each by the identifier a manifest's fields name it by, with its
/// fingerprint in hex, as a manifest states them; what [`sources`] selects storages by. It
/// borrows the reader's own strings: a model of one module an expert states over a million of
/// them, and a lookup of each field of every retained storage hashes its identifier once.
pub type Fingerprints<'a> = HashMap<&'a str, &'a str, super::Names>;

/// The weights the selected `epochs` of `deployment` retain on the host `listing`
/// lists, for a model whose tensors have the digests `fingerprints` (hex,
/// by tensor name, as a manifest states them).
///
/// Every manifest the selected epochs retain names storages; the fields of
/// a storage on a device whose tensors have the model's digests hold bytes
/// a rank of the model may need, on every GPU where the epoch retains all
/// of the storage's chunks. Each GPU is one source rank, its storages once
/// each in the order of their serialized form, so every reader of the same
/// listing and texts with the same `fingerprints` computes the same epoch.
/// The ranks that receive one copy manifest bind the epoch it was computed
/// from, so `fingerprints` must name every tensor of the model, not only
/// those the reading rank holds: a rank that leaves out tensors another
/// rank holds selects fewer storages, at other positions. `read` returns
/// the text of the host bytes of a key (`None` when the server no longer
/// retains them). Returns `None` when the epoch retains no such storage. A
/// weight that lies on a GPU is a source there whatever links are measured:
/// a target maps it in place without a copy.
///
/// # Errors
///
/// Fails when `read` fails.
pub fn sources<E>(
    listing: &Listing,
    deployment: &str,
    epochs: Option<&[u64]>,
    fingerprints: &Fingerprints<'_>,
    read: impl FnMut(Key) -> Result<Option<String>, E>,
) -> Result<Option<Sources>, E> {
    Ok(Retained::read(listing, deployment, epochs, read)?.sources(fingerprints))
}

/// The weights manifests the selected epochs of a deployment retain on a host, read and parsed,
/// and the GPUs holding each retained chunk: what [`sources`] selects a model's storages from by
/// the model's fingerprints. Reading and parsing need nothing of the model, so a reader can do
/// them while it opens the model, and select once it has the fingerprints
/// ([`Retained::sources`]).
pub struct Retained {
    held: Held,
    /// The manifests of a version this reader reads, in the order of their keys.
    manifests: Vec<Read>,
    links: Vec<LinkBandwidth>,
    ends: Vec<EndBandwidth>,
    task_ns: u64,
    pools: Vec<PoolBandwidth>,
    rows: Vec<RowBandwidth>,
}

impl Retained {
    /// Reads the manifests the selected `epochs` of `deployment` retain on the host `listing`
    /// lists, through `read` as [`sources`] takes it. A manifest that is no longer retained, is
    /// not JSON of a manifest or states another version names no storage.
    ///
    /// # Errors
    ///
    /// Fails when `read` fails.
    pub fn read<E>(
        listing: &Listing,
        deployment: &str,
        epochs: Option<&[u64]>,
        read: impl FnMut(Key) -> Result<Option<String>, E>,
    ) -> Result<Self, E> {
        let (links, ends, task_ns, pools, rows) = listing
            .transfer
            .as_ref()
            .map(|transfer| {
                (
                    transfer.links.clone(),
                    transfer.ends.clone(),
                    transfer.task_ns.unwrap_or(0),
                    transfer.pools.clone(),
                    transfer.rows.clone(),
                )
            })
            .unwrap_or_default();
        let (held, manifests) = parse(&listing.tensors, deployment, epochs, read)?;
        Ok(Self {
            held,
            manifests,
            links,
            ends,
            task_ns,
            pools,
            rows,
        })
    }

    /// The source epoch of a model whose tensors have the digests `fingerprints`, as
    /// [`sources`] states it; `None` when no manifest names a storage of it.
    pub fn sources(&self, fingerprints: &Fingerprints<'_>) -> Option<Sources> {
        let ranks = select(&self.held, &self.manifests, fingerprints, None);
        (!ranks.is_empty()).then(|| Sources {
            epoch: Epoch { ranks },
            links: self.links.clone(),
            ends: self.ends.clone(),
            task_ns: self.task_ns,
            pools: self.pools.clone(),
            rows: self.rows.clone(),
        })
    }
}

/// The weights the selected `epochs` of `deployment` retain on the peer host at `endpoint`, as
/// reported by [`crate::protocol::Request::PeerWeights`], for a model whose tensors have the
/// digests `fingerprints`.
///
/// Each GPU on the peer host becomes one source [`Rank`], and every chunk of its storages is
/// bound as [`Binding::Remote`] at `endpoint` and that GPU's [`Location::Device`], so
/// [`super::Manifest::bind`] emits [`crate::protocol::Region::Remote`] READ spans targeting that
/// peer host. Returns `None` when the peer retains no matching storage.
pub fn peer_sources(
    endpoint: &str,
    weights: &RetainedWeights,
    deployment: &str,
    epochs: Option<&[u64]>,
    fingerprints: &Fingerprints<'_>,
) -> Option<Epoch> {
    let manifests: HashMap<Key, &str> = weights
        .manifests
        .iter()
        .map(|manifest| (manifest.key, manifest.text.as_str()))
        .collect();
    let Ok((held, parsed)) = parse(&weights.tensors, deployment, epochs, |key| {
        Ok::<Option<String>, std::convert::Infallible>(
            manifests.get(&key).map(|text| (*text).to_owned()),
        )
    });
    let ranks = select(&held, &parsed, fingerprints, Some(endpoint));
    (!ranks.is_empty()).then_some(Epoch { ranks })
}

/// Adds a link from each of `remote_gpus`, another host's GPUs, to each of `target_gpus` into
/// `links` at the rate of READs from another host into the target GPU that this host's
/// calibration timed (`reads`, [`crate::transfer::TransferListing::reads`]), for every pair
/// `links` does not state yet.
///
/// A host's Transfer Server reports a link from another host's GPU only after its first copy
/// over that link, so before it the measured READ rate into the target is the rate such a copy
/// runs at, and [`super::Manifest::compute`] plans cross-host copies by it; a rate a copy
/// already reported is kept. A target GPU into which the calibration timed no READ gets no
/// link, and the blocks only such a link would reach stay unreachable.
pub fn add_remote_links(
    links: &mut Vec<LinkBandwidth>,
    remote_gpus: &[Gpu],
    target_gpus: &[Gpu],
    reads: &[ReadBandwidth],
) {
    for &source in remote_gpus {
        for &destination in target_gpus {
            if source == destination {
                continue;
            }
            let Some(read) = reads
                .iter()
                .find(|read| read.destination == LinkEnd::Device { gpu: destination })
            else {
                continue;
            };
            let stated = links.iter().any(|measured| {
                let matches_source = match &measured.link.source {
                    LinkEnd::Device { gpu } => *gpu == source,
                    LinkEnd::Remote { gpu: Some(gpu), .. } => *gpu == source,
                    _ => false,
                };
                matches_source && measured.link.destination == LinkEnd::Device { gpu: destination }
            });
            if !stated {
                links.push(LinkBandwidth {
                    link: Link {
                        source: LinkEnd::Device { gpu: source },
                        destination: LinkEnd::Device { gpu: destination },
                    },
                    bytes_per_second: read.bytes_per_second,
                });
            }
        }
    }
}

/// Merges retained weights from each deduplicated peer endpoint in `weight_peers` into a host's
/// local `sources` and `local_links`, adding cross-host GPU links at the measured READ rates
/// `local_reads` state ([`add_remote_links`]) from every peer GPU to each of `target_gpus`.
///
/// Peer ranks whose GPU UUID already appears in `local` or in `target_gpus` are skipped so a
/// peer never shadows a local GPU or turns a remote chunk into a local in-place mapping. Returns
/// `Ok(None)` when neither the local host nor any peer retains matching weights.
///
/// # Errors
///
/// Propagates the first error returned by `fetch_peer`.
pub fn merge_peers<E>(
    (local, local_links, local_reads): (Option<Sources>, Vec<LinkBandwidth>, &[ReadBandwidth]),
    target_gpus: &[Gpu],
    weight_peers: &[String],
    (deployment, epochs): (&str, Option<&[u64]>),
    fingerprints: &Fingerprints<'_>,
    mut fetch_peer: impl FnMut(&str) -> Result<RetainedWeights, E>,
) -> Result<Option<Sources>, E> {
    let mut ranks: Vec<Rank> = Vec::new();
    let mut links = local_links;
    // Never shadow a local source GPU or any of this host's target GPUs with a peer rank.
    let mut seen_gpus: BTreeSet<Gpu> = target_gpus.iter().copied().collect();
    // The ends, pools, row rates and the task cost are this host's: another host's ends are
    // bounded by their links alone, and the manifest's copies run as one task on this host.
    let (mut ends, mut task_ns, mut pools, mut rows) = (Vec::new(), 0, Vec::new(), Vec::new());
    if let Some(local) = local {
        ends = local.ends;
        task_ns = local.task_ns;
        pools = local.pools;
        rows = local.rows;
        for rank in local.epoch.ranks {
            if let Some(gpu) = rank.gpu {
                seen_gpus.insert(gpu);
            }
            ranks.push(rank);
        }
    }

    let mut queried = BTreeSet::new();
    let mut remote_gpus: Vec<Gpu> = Vec::new();
    for endpoint in weight_peers {
        if !queried.insert(endpoint.as_str()) {
            continue;
        }
        let weights = fetch_peer(endpoint)?;
        if let Some(peer_epoch) = peer_sources(endpoint, &weights, deployment, epochs, fingerprints)
        {
            for rank in peer_epoch.ranks {
                if let Some(gpu) = rank.gpu {
                    if !seen_gpus.insert(gpu) {
                        continue;
                    }
                    remote_gpus.push(gpu);
                }
                ranks.push(rank);
            }
        }
    }
    if ranks.is_empty() {
        return Ok(None);
    }
    add_remote_links(&mut links, &remote_gpus, target_gpus, local_reads);
    Ok(Some(Sources {
        epoch: Epoch { ranks },
        links,
        ends,
        task_ns,
        pools,
        rows,
    }))
}

/// The keys of the shared tensors the selected `epochs` of `deployment` retain on the GPU `gpu`
/// of the host `listing` lists.
///
/// A weight retained there under the record a rank on that GPU loads it by is mapped by that
/// load as it is retained: it needs no copy, and no manifest has to be read to know it. A rank
/// takes these out before it computes a copy manifest, so the manifest covers only the weights
/// no epoch retains on its GPU, and an epoch whose weights did not change reads none.
pub fn retained_on(
    listing: &Listing,
    deployment: &str,
    epochs: Option<&[u64]>,
    gpu: Gpu,
) -> HashSet<Key> {
    let on = Location::Device { gpu };
    listing
        .tensors
        .iter()
        .filter(|tensor| tensor.location == on && retained(tensor, deployment, epochs))
        .map(|tensor| tensor.key)
        .collect()
}

/// Whether the selected `epochs` of `deployment` retain `tensor`, shared, as a source of
/// another epoch's weights.
fn retained(tensor: &TensorListing, deployment: &str, epochs: Option<&[u64]>) -> bool {
    tensor.access == Sharing::Shared
        && tensor.retainers.iter().any(|retainer| {
            retainer.scope.deployment == deployment
                && epochs.is_none_or(|epochs| epochs.contains(&retainer.epoch))
        })
}

/// The GPUs holding each chunk the selected `epochs` of `deployment` retain among `tensors`,
/// and the manifests they retain, read through `read` in the order of their keys and parsed
/// each on a thread of its own: a manifest states every storage of a rank, and parsing the
/// host's manifests one after another would add their times.
fn parse<E>(
    tensors: &[TensorListing],
    deployment: &str,
    epochs: Option<&[u64]>,
    mut read: impl FnMut(Key) -> Result<Option<String>, E>,
) -> Result<(Held, Vec<Read>), E> {
    let mut held = Held::new();
    let mut keys = BTreeSet::new();
    for tensor in tensors
        .iter()
        .filter(|tensor| retained(tensor, deployment, epochs))
    {
        match tensor.location {
            Location::Device { gpu } => {
                held.entry(tensor.key).or_default().insert(gpu);
            }
            Location::Host { .. } if tensor.name == NAME => {
                keys.insert(tensor.key);
            }
            Location::Host { .. } => {}
        }
    }

    let mut texts = Vec::with_capacity(keys.len());
    for key in keys {
        if let Some(text) = read(key)? {
            texts.push(text);
        }
    }
    let manifests = std::thread::scope(|scope| {
        let parsing: Vec<_> = texts
            .iter()
            .map(|text| {
                // A manifest of another version or format names no source.
                scope.spawn(move || {
                    serde_json::from_str::<Read>(text)
                        .ok()
                        .filter(|manifest| manifest.version == VERSION)
                })
            })
            .collect();
        parsing
            .into_iter()
            .filter_map(|parsed| parsed.join().ok().flatten())
            .collect()
    });
    Ok((held, manifests))
}

/// The source ranks, one per GPU, of the storages of `manifests` whose fields hold tensors of
/// the digests `fingerprints` and whose chunks the GPU holds all of (`held`). When
/// `remote_endpoint` is `Some(endpoint)`, every chunk of each storage on GPU `gpu` is bound as
/// [`Binding::Remote`] at `endpoint` and `Location::Device { gpu }`. Each manifest's storages
/// are selected on a thread of its own and merged in the manifests' order; a storage several
/// manifests name is one source per GPU either way.
fn select(
    held: &Held,
    manifests: &[Read],
    fingerprints: &Fingerprints<'_>,
    remote_endpoint: Option<&str>,
) -> Vec<Rank> {
    let selected: Vec<Vec<(Gpu, Vec<u8>, Storage)>> = std::thread::scope(|scope| {
        let selecting: Vec<_> = manifests
            .iter()
            .map(|manifest| {
                scope.spawn(move || select_one(held, manifest, fingerprints, remote_endpoint))
            })
            .collect();
        selecting
            .into_iter()
            .map(|selecting| selecting.join().unwrap_or_default())
            .collect()
    });

    // Each source storage once per GPU, whatever manifests name it, in the order of its
    // serialized form.
    let mut by_gpu: BTreeMap<Gpu, BTreeMap<Vec<u8>, Storage>> = BTreeMap::new();
    for (gpu, identity, storage) in selected.into_iter().flatten() {
        by_gpu.entry(gpu).or_default().insert(identity, storage);
    }
    by_gpu
        .into_iter()
        .map(|(gpu, storages)| Rank {
            gpu: Some(gpu),
            storages: storages.into_values().collect(),
        })
        .collect()
}

/// The storages of one manifest [`select`] keeps, each with the GPU it is a source on and its
/// serialized form.
fn select_one(
    held: &Held,
    manifest: &Read,
    fingerprints: &Fingerprints<'_>,
    remote_endpoint: Option<&str>,
) -> Vec<(Gpu, Vec<u8>, Storage)> {
    let mut selected = Vec::new();
    for storage in &manifest.storages {
        if storage.device.is_none() {
            continue;
        }
        let mut gpus: Option<BTreeSet<Gpu>> = None;
        for chunk in &storage.storage.chunks {
            let on = held.get(&chunk.key).cloned().unwrap_or_default();
            gpus = Some(match gpus {
                None => on,
                Some(gpus) => gpus.intersection(&on).copied().collect(),
            });
        }
        let gpus = gpus.unwrap_or_default();
        if gpus.is_empty() {
            continue;
        }
        // Packed storage can hold independently keyed tensors. Keep each matching field
        // available to the manifest's computation; the chunks still name the original backing
        // bytes.
        let mut source = storage.storage.clone();
        source.layout.fields.retain(|field| {
            field.tensor.rsplit_once('/').is_some_and(|(tensor, _)| {
                fingerprints.get(tensor).is_some_and(|wanted| {
                    manifest.fingerprints.get(tensor).map(String::as_str) == Some(*wanted)
                })
            })
        });
        if source.layout.fields.is_empty() {
            continue;
        }
        // Serializing a storage of strings and numbers cannot fail.
        #[expect(
            clippy::expect_used,
            reason = "storage contains only JSON-compatible values"
        )]
        let identity = serde_json::to_vec(&source).expect("storage contains JSON values");
        for gpu in gpus {
            let mut bound = source.clone();
            if let Some(endpoint) = remote_endpoint {
                for chunk in &mut bound.chunks {
                    chunk.binding = Binding::Remote {
                        endpoint: endpoint.to_owned(),
                        at: Location::Device { gpu },
                    };
                }
            }
            selected.push((gpu, identity.clone(), bound));
        }
    }
    selected
}
