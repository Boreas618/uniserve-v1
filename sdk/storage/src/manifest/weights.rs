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
//! (`engine::memory::manifest`); the ranks of an epoch
//! that receives weights and the ranks a daemon prepares it with
//! read the storages of every manifest an epoch retains as the source epoch
//! of a copy manifest ([`sources`]), all from the same listing and texts and
//! by the fingerprints of the whole model, so all compute the same source
//! epoch.

use std::collections::{BTreeMap, BTreeSet, HashMap};

use serde::{Deserialize, Serialize};

use super::{Epoch, Gpu, Rank, Storage};
use crate::Key;
use crate::records::{Location, Sharing};
use crate::transfer::{LinkBandwidth, Listing, TensorListing};

/// The name a rank's manifest is retained under, by which the manifests an
/// epoch retains are found.
pub const NAME: &str = "weights manifest";

/// The version of the manifest the worker writes and reads; a manifest of
/// another version names no storage.
pub const VERSION: u64 = 8;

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

/// What a reader takes from a manifest's text: its version, fingerprints
/// and storages.
#[derive(Deserialize)]
struct Read {
    version: u64,
    fingerprints: BTreeMap<String, String>,
    storages: Vec<RetainedStorage>,
}

/// The weights one epoch retains on a host, as the source epoch of a copy
/// manifest, and the links its Transfer Server measured between the GPUs:
/// none on a host whose Transfer Server copies by no calibration, where a
/// manifest maps what each GPU retains and copies nothing.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Sources {
    pub epoch: Epoch,
    pub links: Vec<LinkBandwidth>,
}

/// A daemon's executable weight redistribution. Main processes consume this
/// exact request and manifest; they do not independently choose another.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Transfer {
    pub request: super::Request,
    pub manifest: super::Manifest,
}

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
    fingerprints: &BTreeMap<String, String>,
    mut read: impl FnMut(Key) -> Result<Option<String>, E>,
) -> Result<Option<Sources>, E> {
    let links = listing
        .transfer
        .as_ref()
        .map(|transfer| transfer.links.clone())
        .unwrap_or_default();
    let retains = |tensor: &TensorListing| {
        tensor.access == Sharing::Shared
            && tensor.retainers.iter().any(|retainer| {
                retainer.scope.deployment == deployment
                    && epochs.is_none_or(|epochs| epochs.contains(&retainer.epoch))
            })
    };
    // The GPUs holding each chunk, and the manifests.
    let mut held: HashMap<Key, BTreeSet<Gpu>> = HashMap::new();
    let mut manifests = BTreeSet::new();
    for tensor in listing.tensors.iter().filter(|tensor| retains(tensor)) {
        match tensor.location {
            Location::Device { gpu } => {
                held.entry(tensor.key).or_default().insert(gpu);
            }
            Location::Host { .. } if tensor.name == NAME => {
                manifests.insert(tensor.key);
            }
            Location::Host { .. } => {}
        }
    }

    // Each source storage once per GPU, whatever manifests name it.
    let mut by_gpu: BTreeMap<Gpu, BTreeMap<Vec<u8>, Storage>> = BTreeMap::new();
    for key in manifests {
        let Some(text) = read(key)? else {
            continue;
        };
        // A manifest of another version or format names no source.
        let Ok(manifest) = serde_json::from_str::<Read>(&text) else {
            continue;
        };
        if manifest.version != VERSION {
            continue;
        }
        for storage in &manifest.storages {
            if storage.device.is_none() {
                continue;
            }
            // Packed storage can hold independently keyed tensors. Keep
            // each matching field available to the manifest's computation; the
            // chunks still name the original backing bytes.
            let mut source = storage.storage.clone();
            source.layout.fields.retain(|field| {
                field.tensor.rsplit_once('/').is_some_and(|(tensor, _)| {
                    fingerprints
                        .get(tensor)
                        .is_some_and(|wanted| manifest.fingerprints.get(tensor) == Some(wanted))
                })
            });
            if source.layout.fields.is_empty() {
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
            // Serializing a storage of strings and numbers cannot fail.
            #[expect(
                clippy::expect_used,
                reason = "storage contains only JSON-compatible values"
            )]
            let identity = serde_json::to_vec(&source).expect("storage contains JSON values");
            for gpu in gpus.unwrap_or_default() {
                by_gpu
                    .entry(gpu)
                    .or_default()
                    .insert(identity.clone(), source.clone());
            }
        }
    }
    let ranks: Vec<Rank> = by_gpu
        .into_iter()
        .map(|(gpu, storages)| Rank {
            gpu: Some(gpu),
            storages: storages.into_values().collect(),
        })
        .collect();
    if ranks.is_empty() {
        return Ok(None);
    }
    Ok(Some(Sources {
        epoch: Epoch { ranks },
        links,
    }))
}
