//! A starting rank's weights derived on its GPU from the copies another epoch retains on the
//! host, instead of read from the checkpoint: the in-place migration of weights across parallel
//! configurations.
//!
//! The rank states each weight its load will ask for as a storage of the copy manifest
//! ([`super::manifest::storage`]), keyed by the record its GPU's copy is retained under, and
//! reads the source epoch from the weights manifests the host's epochs retain
//! ([`storage::manifest::weights::sources`]). The manifest computed from the two
//! ([`Manifest::compute`]), with the rank's own GPU as its target, says per weight:
//!
//! - mapped: a source retains the weight's record on this GPU already, and the load maps it;
//! - copied: every byte of the weight comes from copies of source chunks, which the Storage
//!   Server performs into storage it creates for the weight and publishes, read-only, under the
//!   weight's record only once every copy landed ([`storage::Client::derive`]); the load then
//!   maps it as any retained weight;
//! - anything else (a region no source holds, padding to fill, a conversion through a canonical
//!   staging space): the load reads the weight from the checkpoint, as it would without a source.
//!
//! The rank's epoch retains each source record before its derivations (a get), so the copies
//! read retained bytes, and ends that retention once they ended for the sources it does not map
//! itself. Every rank computes its own manifest from what the host lists, so ranks need not
//! agree on anything but the listing.

use std::collections::{BTreeMap, BTreeSet};
use std::os::unix::fs::FileExt as _;

use nn::WeightKey;
use storage::manifest::{Epoch, Manifest, Rank, Reason, Request, Space};
use storage::protocol::{Region, Sharing, Span};
use storage::{Key, Location, Mode};

use super::client::byte_tensor;
use super::manifest;
use super::weights::WeightStore;
use crate::error::{Error, Result};

/// What a rank's derivation came to: how many of its weights a source maps in place, how many
/// it derived and their bytes, and how many it left to the checkpoint.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub(crate) struct Derived {
    pub(crate) mapped: usize,
    pub(crate) derived: usize,
    pub(crate) bytes: u64,
    pub(crate) loaded: usize,
}

/// Derives the weights of `loads` (each `(key, writable, length)`, in the load's order) that the
/// host's other epochs hold on GPUs, on `store`'s GPU, before the load asks for them.
///
/// A weight the model writes after its load, one of an offloaded layer stack, one whose layout
/// the copy manifest cannot state, and every weight of a read-only store are left to the load.
/// A derivation the server refuses or that fails leaves its weight to the load too: the load
/// then reads it from the checkpoint, as it would have.
///
/// # Errors
///
/// When the host's listing, a weights manifest or a source cannot be read, or the manifest
/// cannot be computed.
pub(crate) fn derive(store: &WeightStore, loads: &[(WeightKey, bool, u64)]) -> Result<Derived> {
    let mut outcome = Derived::default();
    if store.is_readonly() {
        return Ok(outcome);
    }
    let client = store.client();
    let gpu = store.gpu();
    let here = Location::Device { gpu };

    // The weights a derivation may produce, each once, in the load's order.
    let mut seen = BTreeSet::new();
    let mut targets: Vec<(&WeightKey, Key, storage::manifest::Storage)> = Vec::new();
    for (key, writable, _) in loads {
        if *writable || store.is_offloaded(key) {
            continue;
        }
        let record = store.record(key);
        if !seen.insert(record) {
            continue;
        }
        if let Ok(storage) = manifest::storage(key, record) {
            targets.push((key, record, storage));
        }
    }
    if targets.is_empty() {
        return Ok(outcome);
    }

    let listing = client.call(
        "listing the host's weights for their derivation",
        |client| client.list(),
    )?;
    let fingerprints = manifest::fingerprints(targets.iter().map(|(key, ..)| *key));
    // Reading a manifest's host bytes retains them for the rank's epoch; that retention ends
    // with the derivation.
    let mut manifests = BTreeSet::new();
    let sources = storage::manifest::weights::sources(
        &listing,
        client.deployment(),
        None,
        &fingerprints,
        |key| {
            manifests.insert(key);
            read_host(store, key)
        },
    );
    let ended = client.end_retention(&manifests, "releasing the weights manifests read");
    let Some(sources) = sources? else {
        ended?;
        outcome.loaded = targets.len();
        return Ok(outcome);
    };
    ended?;

    let request = Request {
        source: sources.epoch,
        target: Epoch {
            ranks: vec![Rank {
                gpu: Some(gpu),
                storages: targets
                    .iter()
                    .map(|(.., storage)| storage.clone())
                    .collect(),
            }],
        },
        gpus: vec![gpu],
        links: sources.links,
    };
    let plan = Manifest::compute(&request).map_err(|error| {
        Error::Invalid(format!("computing the weights' copy manifest: {error}"))
    })?;

    let (derivable, mapped) = derivable(&plan, targets.len());
    outcome.mapped = mapped.len();

    // A region a source retains but no path the host's transfer calibration states reaches: the
    // load reads that weight from the checkpoint, which the rank states rather than leaving the
    // migration's absence unseen.
    let unreachable: BTreeSet<u32> = plan
        .missing
        .iter()
        .filter(|missing| missing.reason == Reason::Unreachable)
        .map(|missing| missing.storage)
        .collect();
    // The rest a derivation cannot produce, by why: a weight copies alone cannot write is read.
    let staged: BTreeSet<u32> = plan
        .decodes
        .iter()
        .flat_map(|decode| decode.fields.iter().map(|(storage, _)| *storage))
        .collect();
    let filled: BTreeSet<u32> = plan.fills.iter().map(|fill| fill.storage).collect();
    let absent: BTreeSet<u32> = plan
        .missing
        .iter()
        .filter(|missing| missing.reason == Reason::Absent)
        .map(|missing| missing.storage)
        .collect();
    if !(staged.is_empty() && filled.is_empty() && absent.is_empty()) {
        tracing::info!(
            device = %store.device(),
            converted = staged.len(),
            padded = filled.len(),
            absent = absent.len(),
            "weights no copy alone gives are read from the checkpoint: through a conversion \
             between layouts, with padding, or held by no source"
        );
    }
    if !unreachable.is_empty() {
        let bytes: u64 = unreachable
            .iter()
            .filter_map(|storage| targets.get(*storage as usize))
            .map(|(.., storage)| storage.layout.bytes)
            .sum();
        tracing::warn!(
            device = %store.device(),
            weights = unreachable.len(),
            bytes,
            "weights the host's GPUs retain are read from the checkpoint: no copy path the host's \
             transfer calibration states reaches them (`storage_config.transfer_calibration`)"
        );
    }

    // Each derivable weight's spans, by the record its destination names.
    let index: BTreeMap<Key, usize> = targets
        .iter()
        .enumerate()
        .map(|(position, (_, record, _))| (*record, position))
        .collect();
    let mut spans: BTreeMap<usize, Vec<Span>> = BTreeMap::new();
    for span in plan.bind(&request, &request.source).spans() {
        let span =
            span.map_err(|error| Error::Invalid(format!("binding the weights' copies: {error}")))?;
        if let Region::Tensor { key, .. } = &span.destination
            && let Some(&position) = index.get(key)
            && derivable[position]
        {
            spans.entry(position).or_default().push(span);
        }
    }

    // The rank's epoch retains every source record its copies read, at the source's location.
    let mut read: BTreeMap<Location, BTreeSet<Key>> = BTreeMap::new();
    for span in spans.values().flatten() {
        if let Region::Tensor { key, at: Some(at) } = &span.source {
            read.entry(*at).or_default().insert(*key);
        }
    }
    for (at, keys) in &read {
        client.call(
            "retaining the sources of the weights' derivations",
            |client| client.get(keys.iter().copied().collect(), Mode::Read, vec![*at]),
        )?;
    }

    for (position, spans) in spans {
        let (key, record, storage) = &targets[position];
        let length = storage.layout.bytes;
        let tensor = byte_tensor(
            *record,
            format!("weight-{}", record.hex()),
            0,
            length,
            Sharing::Shared,
        );
        match client.call("deriving a weight from another epoch's copies", |client| {
            client.derive(here, tensor, spans)
        }) {
            Ok(_) => {
                outcome.derived += 1;
                outcome.bytes += length;
                store.note_derived(length);
                client.record_retained([*record]);
            }
            Err(error) => {
                tracing::warn!(
                    %key,
                    error = %crate::error::report(&error),
                    "a weight's derivation failed; the load reads it"
                );
            }
        }
    }
    outcome.loaded = targets.len() - outcome.mapped - outcome.derived;

    // The sources the rank does not map itself, now or once its load ends, were retained for the
    // copies alone: a reload's sources include the weights the rank serves, which stay retained.
    let own: BTreeSet<Key> = targets.iter().map(|(_, record, _)| *record).collect();
    let copy_only: BTreeSet<Key> = read
        .into_values()
        .flatten()
        .filter(|key| !own.contains(key) && !store.maps(*key))
        .collect();
    client.end_retention(
        &copy_only,
        "releasing the sources of the weights' derivations",
    )?;
    Ok(outcome)
}

/// Which of the `weights` target storages of the one-rank manifest `plan` a derivation produces:
/// those copies write and nothing else must (no region missing, no padding to fill, no conversion
/// through a staging space); and the storages a source maps in place.
pub(crate) fn derivable(plan: &Manifest, weights: usize) -> (Vec<bool>, BTreeSet<u32>) {
    let mut copied = vec![false; weights];
    let mut whole = vec![true; weights];
    for copy in &plan.copies {
        match (copy.source.space, copy.target.space) {
            (Space::Storage { .. }, Space::Storage { storage }) => copied[storage as usize] = true,
            (_, Space::Storage { storage }) => whole[storage as usize] = false,
            _ => {}
        }
    }
    for missing in &plan.missing {
        whole[missing.storage as usize] = false;
    }
    for fill in &plan.fills {
        whole[fill.storage as usize] = false;
    }
    for decode in &plan.decodes {
        for (storage, _) in &decode.fields {
            whole[*storage as usize] = false;
        }
    }
    let derivable = copied
        .iter()
        .zip(&whole)
        .map(|(copied, whole)| *copied && *whole)
        .collect();
    let mapped = plan
        .mappings
        .iter()
        .map(|mapping| mapping.storage)
        .collect();
    (derivable, mapped)
}

/// The text of the host bytes retained under `key`, or `None` when the server retains none.
fn read_host(store: &WeightStore, key: Key) -> Result<Option<String>> {
    let (found, descriptors) = store
        .client()
        .call("reading a weights manifest", |client| {
            client.get(
                vec![key],
                Mode::Read,
                vec![Location::Host { numa_node: None }],
            )
        })?;
    let Some(tensor) = found.tensors.first() else {
        return Ok(None);
    };
    let descriptor = descriptors
        .into_iter()
        .nth(tensor.storage as usize)
        .ok_or_else(|| Error::Invalid("a weights manifest came without its storage".into()))?;
    let mut bytes = vec![0; tensor.bytes as usize];
    std::fs::File::from(descriptor)
        .read_exact_at(&mut bytes, tensor.offset)
        .map_err(|error| Error::Invalid(format!("reading a weights manifest: {error}")))?;
    Ok(String::from_utf8(bytes).ok())
}
