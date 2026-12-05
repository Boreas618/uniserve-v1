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
//! - mapped: a source retains the weight's record on this GPU already, and the load maps it.
//!   The host's listing says so ([`storage::manifest::weights::retained_on`]) before any manifest
//!   is read: the copy manifest is computed over the other weights alone, so its cost follows the
//!   weights that move, and an epoch whose weights did not change computes none;
//! - copied: every byte of the weight comes from copies of source chunks, which the Storage
//!   Server performs into storage it creates for the weight and publishes, read-only, under the
//!   weight's record only once every copy landed; the load then maps it as any retained weight;
//! - converted: the weight is an encoding of regions some sources hold in another encoding (its
//!   partition cuts through their matrices), or holds padding: the rank stages the source bytes
//!   it reads on its GPU and gathers the weight from them ([`converted`]), publishing it once
//!   the gather completed;
//! - missing: a region no source holds (absent) or one no copy path the host's transfer
//!   calibration states reaches (unreachable): the load reads the weight from the checkpoint,
//!   as it would without a source, or computes a computed weight again (one the model computes
//!   at its open, which an epoch of another layout may not have computed), and the rank states
//!   how many and how many bytes, naming each weight it reads.
//!
//! The rank derives every copied weight and every conversion's staging in one request
//! ([`storage::Client::derive`]): the Storage Server runs their copies as one task in the rounds
//! of the manifest, in which each GPU sends to one GPU and receives from one, and publishes all
//! of them once every copy landed, or none.
//!
//! Nothing else falls back to the checkpoint: a derivation the server refuses, or a conversion
//! that fails, fails the rank's load with its first error.
//!
//! The rank's epoch retains each source record before its derivations (a get), so the copies
//! read retained bytes, and ends that retention once they ended for the sources it does not map
//! itself. Every rank computes its own manifest from what the host lists, so ranks need not
//! agree on anything but the listing.

mod converted;

use std::collections::{BTreeMap, BTreeSet};
use std::os::unix::fs::FileExt as _;

use nn::WeightKey;
use platform::{Event, EventFlags};
use storage::manifest::{Epoch, Manifest, Rank, Reason, Request, Space};
use storage::protocol::{Region, Rounds, Sharing, Span, TensorRecord};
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

/// Derives the weights of `loads` (each `(key, writable, length)`, in the load's order) that
/// other epochs retain on GPUs of this host or of peer hosts (`weight_peers`), on `store`'s GPU,
/// before the load asks for them.
///
/// A weight the model writes after its load, one of an offloaded layer stack, one whose layout
/// the copy manifest cannot state, one with a missing region, and every weight of a read-only
/// store are left to the load.
///
/// # Errors
///
/// When the host's listing, a peer's retained weights, a weights manifest or a source cannot be
/// read, the manifest cannot be computed, a derivation or a conversion fails, or a weight needs
/// a conversion this process cannot compile.
pub(crate) fn derive(
    store: &WeightStore,
    loads: &[(WeightKey, bool, u64)],
    weight_peers: &[String],
) -> Result<Derived> {
    let mut outcome = Derived::default();
    if store.is_readonly() {
        return Ok(outcome);
    }
    let client = store.client();
    let gpu = store.gpu();

    // What the host retains and this rank's epoch maps: a tensor an epoch private to the server
    // published is granted to that epoch's processes alone, so it is neither a weight the load
    // maps in place nor a source a copy may read (`storage::protocol::TensorListing::maps_in`).
    let epoch = client.epoch();
    let mut listing = client.call(
        "listing the host's weights for their derivation",
        |client| client.list(),
    )?;
    listing.tensors.retain(|tensor| tensor.maps_in(epoch));
    // What the deployment's epochs retain on this GPU under its own record the load maps as it
    // is: such a weight is mapped without a manifest, so the copy manifest is computed over the
    // remaining weights alone, and an epoch whose weights did not change reads no manifest.
    let retained =
        storage::manifest::weights::retained_on(&listing, client.deployment(), None, gpu);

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
        if retained.contains(&record) {
            outcome.mapped += 1;
            continue;
        }
        if let Ok(storage) = manifest::storage(key, record) {
            targets.push((key, record, storage));
        }
    }
    if targets.is_empty() {
        return Ok(outcome);
    }

    let stated = manifest::fingerprints(targets.iter().map(|(key, ..)| *key));
    let fingerprints = manifest::view(&stated);
    // Reading a manifest's host bytes retains them for the rank's epoch; that retention ends
    // with the derivation.
    let mut manifests = BTreeSet::new();
    let local = storage::manifest::weights::sources(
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
    let local = local?;
    ended?;

    let (local_links, local_reads) = listing
        .transfer
        .as_ref()
        .map(|transfer| (transfer.links.clone(), transfer.reads.clone()))
        .unwrap_or_default();
    let Some(sources) = storage::manifest::weights::merge_peers(
        (local, local_links, &local_reads),
        &[gpu],
        weight_peers,
        (client.deployment(), None),
        &fingerprints,
        |endpoint| {
            client
                .call(
                    &format!("reading retained weights from peer {endpoint}"),
                    |client| client.peer_weights(endpoint.to_owned()),
                )
                .map(|mut weights| {
                    weights.tensors.retain(|tensor| tensor.maps_in(epoch));
                    weights
                })
        },
    )?
    else {
        outcome.loaded = targets.len();
        return Ok(outcome);
    };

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
        ends: sources.ends,
        task_ns: sources.task_ns,
        pools: sources.pools,
        rows: sources.rows,
    };
    let plan = Manifest::compute(&request).map_err(|error| {
        Error::Invalid(format!("computing the weights' copy manifest: {error}"))
    })?;

    let (derivable, mapped) = derivable(&plan, targets.len());
    outcome.mapped += mapped.len();

    // The weights the checkpoint gives: those with a region no source holds (absent) or one a
    // source holds over no path the host's transfer calibration states (unreachable), as the
    // manifest states them. The rank states both rather than leaving a migration's absence
    // unseen.
    let missing = |reason: Reason| -> BTreeSet<u32> {
        plan.missing
            .iter()
            .filter(|missing| missing.reason == reason)
            .map(|missing| missing.storage)
            .collect()
    };
    let (absent, unreachable) = (missing(Reason::Absent), missing(Reason::Unreachable));
    let bytes = |storages: &BTreeSet<u32>| -> u64 {
        storages
            .iter()
            .filter_map(|storage| targets.get(*storage as usize))
            .map(|(.., storage)| storage.layout.bytes)
            .sum()
    };
    // A computed weight (one with a provenance) no epoch holds is computed again by the load,
    // which reads no checkpoint byte for it; a weight of checkpoint regions is read, and the
    // rank names each.
    let (computed, read): (BTreeSet<u32>, BTreeSet<u32>) =
        absent.iter().copied().partition(|storage| {
            targets
                .get(*storage as usize)
                .is_some_and(|(key, ..)| key.provenance.is_some())
        });
    if !read.is_empty() {
        let names: Vec<String> = read
            .iter()
            .filter_map(|storage| targets.get(*storage as usize))
            .map(|(key, ..)| key.tensors.join("+"))
            .collect();
        tracing::info!(
            device = %store.device(),
            weights = read.len(),
            bytes = bytes(&read),
            names = %names.join(", "),
            "weights no epoch of the host holds are read from the checkpoint"
        );
    }
    if !computed.is_empty() {
        tracing::info!(
            device = %store.device(),
            weights = computed.len(),
            bytes = bytes(&computed),
            "computed weights no epoch of the host holds are computed again"
        );
    }
    if !unreachable.is_empty() {
        tracing::warn!(
            device = %store.device(),
            weights = unreachable.len(),
            bytes = bytes(&unreachable),
            "weights the host's GPUs retain are read from the checkpoint: no copy path the host's \
             transfer calibration states reaches them (`storage_config.transfer_calibration`)"
        );
    }

    // Every other weight a copy alone does not give is converted on this rank's GPU: it stages
    // the encoded copies it reads and gathers itself from them, with the padding its layout
    // holds ([`converted`]). The manifest gives each of them whole, so one the conversion cannot
    // state is a defect, which fails the load rather than reading the checkpoint.
    let wanted: Vec<u32> = (0..targets.len() as u32)
        .filter(|storage| !derivable[*storage as usize] && !mapped.contains(storage))
        .filter(|storage| !absent.contains(storage) && !unreachable.contains(storage))
        .collect();
    let conversions = if wanted.is_empty() {
        Vec::new()
    } else {
        if store.converter()?.is_none() {
            return Err(Error::Unsupported(format!(
                "{} weights convert between layouts on the rank's device, and this process \
                 compiles no kernel",
                wanted.len()
            )));
        }
        let conversions = converted::plan(&request, &plan, &wanted);
        if conversions.len() != wanted.len() {
            let stated: BTreeSet<u32> = conversions.iter().map(|weight| weight.storage).collect();
            let unstated: Vec<String> = wanted
                .iter()
                .filter(|storage| !stated.contains(storage))
                .map(|storage| targets[*storage as usize].0.to_string())
                .collect();
            return Err(Error::Invariant(format!(
                "the copy manifest gives {} weights whole that no conversion states: {}",
                unstated.len(),
                unstated.join(", ")
            )));
        }
        conversions
    };

    // The derivable weights' spans, each with the round of its copy, by the record its
    // destination names: the manifest's rounds do not decrease along its spans, so the kept
    // spans keep the order of their rounds.
    let index: BTreeMap<Key, usize> = targets
        .iter()
        .enumerate()
        .map(|(position, (_, record, _))| (*record, position))
        .collect();
    let mut derived: BTreeSet<usize> = BTreeSet::new();
    let mut spans: Vec<(u32, Span)> = Vec::new();
    for spanned in plan.bind(&request, &request.source).spans() {
        let (round, span) = spanned
            .map_err(|error| Error::Invalid(format!("binding the weights' copies: {error}")))?;
        if let Region::Tensor { key, .. } = &span.destination
            && let Some(&position) = index.get(key)
            && derivable[position]
        {
            derived.insert(position);
            spans.push((round, span));
        }
    }
    // Each conversion's staging, read in the round after the manifest's last: its reads compose
    // source ranges the manifest's copies into staging spaces state, which the rounds do not
    // schedule.
    let here = Location::Device { gpu };
    let after = spans.last().map_or(0, |(round, _)| round + 1);
    let stagings: Vec<(Key, TensorRecord, Vec<Span>)> = conversions
        .iter()
        .map(|weight| {
            let record = targets[weight.storage as usize].1;
            staging(weight, record, here)
        })
        .collect();
    spans.extend(
        stagings
            .iter()
            .flat_map(|(_, _, reads)| reads.iter().map(|read| (after, read.clone()))),
    );

    // The rank's epoch retains every source record its copies read, at the source's location.
    let mut read: BTreeMap<Location, BTreeSet<Key>> = BTreeMap::new();
    for (_, span) in &spans {
        if let Region::Tensor { key, at: Some(at) } = span.source {
            read.entry(at).or_default().insert(key);
        }
    }
    for (at, keys) in &read {
        let (found, _) = client.call(
            "retaining the sources of the weights' derivations",
            |client| client.get(keys.iter().copied().collect(), Mode::Read, vec![*at]),
        )?;
        // Every source is a read-only tensor the server retains there: one the get does not
        // find is no source, which the manifest named from the host's listing.
        let got: BTreeSet<Key> = found.tensors.iter().map(|tensor| tensor.key).collect();
        let lacking: Vec<String> = keys
            .iter()
            .filter(|key| !got.contains(key))
            .map(Key::hex)
            .collect();
        if !lacking.is_empty() {
            return Err(Error::Invalid(format!(
                "{} of the {} sources at {at:?} are not retained there: {}",
                lacking.len(),
                keys.len(),
                lacking.join(", ")
            )));
        }
        // The client keeps what the epoch retains and where: an end of another retention
        // restates it, so a source it did not record there would be released before its copies
        // read it.
        client.record_retained_at(keys.iter().copied(), *at);
    }

    // Every derivable weight and every conversion's staging in one derivation: one task of
    // rounds on the Storage Server's Transfer Server, which publishes all of them once every
    // copy landed, or none.
    let tensors: Vec<TensorRecord> = derived
        .iter()
        .map(|position| {
            let (_, record, storage) = &targets[*position];
            byte_tensor(
                *record,
                format!("weight-{}", record.hex()),
                0,
                storage.layout.bytes,
                Sharing::Shared,
            )
        })
        .chain(stagings.iter().map(|(_, tensor, _)| tensor.clone()))
        .collect();
    if !tensors.is_empty() {
        let rounds: Rounds = spans.iter().map(|(round, _)| *round).collect();
        let spans: Vec<Span> = spans.into_iter().map(|(_, span)| span).collect();
        // A derivation the GPU's quota refuses asks the serving epoch for room, as a publication
        // of the load does.
        store
            .derive_within_room(
                "deriving the rank's weights from another epoch's copies",
                tensors,
                (spans.clone(), rounds),
            )
            .map_err(|error| {
                Error::Invalid(format!(
                    "deriving {} weights and {} conversion stagings: {}; their sources: {}",
                    derived.len(),
                    stagings.len(),
                    crate::error::report(&error),
                    held(store, &spans)
                ))
            })?;
    }
    for position in &derived {
        let (_, record, storage) = &targets[*position];
        outcome.derived += 1;
        outcome.bytes += storage.layout.bytes;
        store.note_derived(storage.layout.bytes);
        client.record_retained([*record]);
    }
    for (weight, (staging, ..)) in conversions.iter().zip(&stagings) {
        store.client().record_retained([*staging]);
        let (key, record, storage) = &targets[weight.storage as usize];
        let length = storage.layout.bytes;
        convert(store, weight, (*staging, *record), length, key).map_err(|error| {
            Error::Invalid(format!(
                "converting {key} between layouts: {}",
                crate::error::report(&error)
            ))
        })?;
        outcome.derived += 1;
        outcome.bytes += length;
        store.note_derived(length);
    }
    // The weights the listing showed mapped in place are not among the targets: the load reads
    // the targets the manifest neither maps nor derives.
    outcome.loaded = targets.len() - mapped.len() - outcome.derived;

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

/// The staging of the conversion `weight` of the weight retained under `record`: the key it is
/// retained under on the rank's GPU `here`, its tensor and the copies of the encoded source
/// ranges it holds.
fn staging(
    weight: &converted::Converted,
    record: Key,
    here: Location,
) -> (Key, TensorRecord, Vec<Span>) {
    // The staging: a record of the rank's epoch on its GPU, named by the weight it gives.
    let mut digest = storage::key::Digest::new(b"hlse/conversion-staging");
    digest.bytes(&record.0);
    let staging = Key(digest.finish());
    let spans: Vec<Span> = weight
        .reads
        .iter()
        .map(|read| Span {
            source: read.source.clone(),
            source_offset: read.offset,
            destination: Region::Tensor {
                key: staging,
                at: Some(here),
            },
            destination_offset: read.at,
            bytes: read.bytes,
            rows: 1,
            source_pitch: read.bytes,
            destination_pitch: read.bytes,
        })
        .collect();
    let tensor = byte_tensor(
        staging,
        format!("staging-{}", record.hex()),
        0,
        weight.staging,
        Sharing::Shared,
    );
    (staging, tensor, spans)
}

/// What the server holds of the local sources `spans` read, for a refused derivation's error:
/// whether each is listed, read-only, and retained by this rank's epoch.
fn held(store: &WeightStore, spans: &[Span]) -> String {
    let listing = store
        .client()
        .call("listing a refused derivation's sources", |client| {
            client.list()
        });
    let sources: BTreeSet<(Key, Location)> = spans
        .iter()
        .filter_map(|span| match span.source {
            Region::Tensor { key, at: Some(at) } => Some((key, at)),
            _ => None,
        })
        .collect();
    let held: Vec<String> = sources
        .iter()
        .map(|(key, at)| match &listing {
            Ok(listing) => {
                let found = listing
                    .tensors
                    .iter()
                    .find(|tensor| tensor.key == *key && tensor.location == *at);
                match found {
                    Some(tensor) => format!(
                        "{} at {at:?}: {:?}, retained by {:?}",
                        key.hex(),
                        tensor.access,
                        tensor.retainers
                    ),
                    None => format!("{} at {at:?}: not listed", key.hex()),
                }
            }
            Err(error) => format!("{} at {at:?}: {error}", key.hex()),
        })
        .collect();
    held.join("; ")
}

/// Gives the weight `key` (retained under `record`, `length` bytes) on the store's GPU by the
/// conversion `weight` from its derived staging, retained under `staging`: one gather of runs
/// writes the weight from the staging on the store's stream before it is published.
///
/// The order: the staging is readable once every copy into it landed (its derivation publishes
/// nothing before); the gather's completion is a point recorded on the stream behind it and
/// observed before the weight is put read-only and before the staging's retention ends, so no
/// reader maps partial bytes and no copy reads a staging the server frees.
fn convert(
    store: &WeightStore,
    weight: &converted::Converted,
    (staging, record): (Key, Key),
    length: u64,
    key: &WeightKey,
) -> Result<()> {
    let converter = store.converter()?.ok_or_else(|| {
        Error::Invariant("a conversion was planned on a store that compiles no kernel".into())
    })?;
    let converted = store.with_record(staging, |source| {
        if source.bytes() < weight.staging {
            return Err(Error::Interface(format!(
                "a staging of {} bytes holds less than the {} its conversion reads",
                source.bytes(),
                weight.staging
            )));
        }
        store.publish_device(key, length, |target, stream| {
            let runs = converter.upload(&weight.runs, stream)?;
            converter.convert(&runs, (source, target), 1, stream)?;
            // The gather's completion point, observed before the put and the staging's release.
            let done = Event::new(EventFlags::default());
            done.record(stream)?;
            done.synchronize()?;
            Ok(())
        })
    })?;
    converted.ok_or_else(|| {
        Error::Interface(format!(
            "the derived staging of {} is not retained",
            record.hex()
        ))
    })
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
        for field in &decode.fields {
            whole[field.storage as usize] = false;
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
