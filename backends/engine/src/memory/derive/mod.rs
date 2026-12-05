//! A starting rank's weights derived on its GPU from the copies another epoch retains on the
//! host, instead of read from the checkpoint: the in-place migration of weights across parallel
//! configurations.
//!
//! The rank states each weight its load will ask for as a storage of the copy manifest
//! ([`super::manifest::storage`]), keyed by the record its GPU's copy is retained under, to the
//! meeting of this process's ranks ([`host`]). One of them reads the source epoch from the
//! weights manifests the host's epochs retain ([`storage::manifest::weights::sources`]) and
//! computes one manifest ([`Manifest::compute`]) whose target holds every rank of the host, each
//! fixed on its GPU, so the copies of all ranks are planned together. For each rank's weights it
//! says:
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
//! The rank that computed the manifest (the lender) derives every rank's directly copied weights
//! in one request ([`storage::Client::derive`]), each on its rank's GPU: the Storage Server runs
//! their copies as one task in the rounds of the manifest, in which each GPU sends to one GPU and
//! receives from one, and publishes all of them once every copy landed, or none. The derivation
//! publishes them retained by the lender's scope; each rank then retains its own under its scope,
//! and the lender's retention of them ends once every rank took its records or failed ([`host`]).
//!
//! Weights requiring layout conversion are staged and converted in place per rank with strictly
//! bounded staging: each conversion derives its own staging record, gathers its weight using a
//! ledger-tracked index scratch freed by an empty `Put`, and synchronously releases both mappings
//! and retentions before the next conversion allocates, so at most one conversion's staging and
//! index exist on a GPU at any instant.
//!
//! Nothing else falls back to the checkpoint: a derivation the server refuses, or a conversion
//! that fails, fails the load with its first error.
//!
//! The lender's epoch retains each source record before the derivation (a get), so the copies
//! read retained bytes, and ends that retention once they ended for the sources it does not map
//! itself.

mod converted;
pub(crate) mod host;

use std::collections::{BTreeMap, BTreeSet};
use std::os::unix::fs::FileExt as _;

use nn::WeightKey;
use platform::{Event, EventFlags};
use storage::manifest::{
    Epoch, GapReport, Gpu, Manifest, MigrationTiming, Rank, Reason, Request, Side, Space,
};
use storage::protocol::{Region, Rounds, Sharing, Span, TensorRecord};
use storage::{Key, Location, Mode};

use super::client::byte_tensor;
use super::manifest;
use super::weights::WeightStore;
use super::weights::convert::Converter;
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
/// before the load asks for them. The rank states them to the host's meeting of this process's
/// ranks (`host`, [`host::HostShare`]); the last rank to state computes one copy manifest for
/// all of them and derives every rank's weights in one request, and each rank then retains its
/// own records under its scope and converts the weights its part converts.
///
/// A weight the model writes after its load, one of an offloaded layer stack, one whose layout
/// the copy manifest cannot state, one with a missing region, and every weight of a read-only
/// store are left to the load.
///
/// # Errors
///
/// When the host's listing, a peer's retained weights, a weights manifest or a source cannot be
/// read, the manifest cannot be computed, a derivation or a conversion fails, a weight needs
/// a conversion this process cannot compile, or another rank of the meeting failed first.
pub(crate) fn derive(
    store: &WeightStore,
    loads: &[(WeightKey, bool, u64)],
    weight_peers: &[String],
    (member, host): (usize, host::HostShare),
) -> Result<Derived> {
    let mut outcome = Derived::default();
    if store.is_readonly() {
        host.state(None, |_, _| Ok(None))?.handoff.end();
        return Ok(outcome);
    }
    let client = store.client();
    let gpu = store.gpu();

    // What the host retains and this rank's epoch maps: a tensor an epoch private to the server
    // published is granted to that epoch's processes alone, so it is neither a weight the load
    // maps in place nor a source a copy may read (`storage::protocol::TensorListing::maps_in`).
    let epoch = client.epoch();
    let listing = client.call(
        "listing the host's weights for their derivation",
        |client| client.list(),
    );
    let mut listing = match listing {
        Ok(listing) => listing,
        Err(error) => {
            drop(host);
            return Err(error);
        }
    };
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

    // The rank's statement to the host: its GPU, the weights it needs there and the records
    // they are retained under. The last rank to state computes the host's manifest, every rank
    // fixed on its GPU, and derives every rank's weights in one request.
    let stated = (!targets.is_empty()).then(|| host::Stated {
        member,
        gpu,
        storages: targets
            .iter()
            .map(|(.., storage)| storage.clone())
            .collect(),
        records: targets.iter().map(|(_, record, _)| *record).collect(),
        fingerprints: manifest::fingerprints(targets.iter().map(|(key, ..)| *key)),
    });
    let host::Handed {
        plan: shared,
        handoff,
    } = host.state(stated, |all, lend| {
        derive_host((store, member), &listing, all, weight_peers, lend)
    })?;
    if targets.is_empty() {
        return Ok(outcome);
    }
    let Some(shared) = shared else {
        outcome.loaded = targets.len();
        return Ok(outcome);
    };
    let rank = shared.rank(member).ok_or_else(|| {
        Error::Invariant("the host's copy manifest holds no rank for this rank's weights".into())
    })?;
    let part = shared.parts.get(rank as usize).ok_or_else(|| {
        Error::Invariant("the host's derivation states no part for this rank".into())
    })?;
    if shared.request.target.ranks[rank as usize].storages.len() != targets.len() {
        return Err(Error::Invariant(
            "the host's copy manifest states another set of this rank's weights".into(),
        ));
    }
    outcome.mapped += part.mapped.len();
    state_missing(store, &targets, part);
    if !part.conversions.is_empty() && store.converter().is_none() {
        return Err(Error::Unsupported(format!(
            "{} weights convert between layouts on the rank's device, and this process compiles \
             no kernel",
            part.conversions.len()
        )));
    }

    // The rank's directly derived records, which the lender derived retained by its own scope:
    // the rank's scope retains them (a get) before its part of the handoff ends, and the end of
    // its part ends the lender's retention of them on this thread ([`host`]). The lender's own
    // records are its scope's already.
    let here = Location::Device { gpu };
    let records: Vec<Key> = part
        .derived
        .iter()
        .map(|position| targets[*position].1)
        .collect();
    let taking = std::time::Instant::now();
    if shared.lender != member && !records.is_empty() {
        let (found, _) = client.call("retaining the weights derived for the rank", |client| {
            client.get(records.clone(), Mode::Read, vec![here])
        })?;
        if found.tensors.len() != records.len() {
            return Err(Error::Invalid(format!(
                "the host's derivation published {} of the rank's {} records",
                found.tensors.len(),
                records.len()
            )));
        }
    }
    client.record_retained(records);
    handoff.end();
    tracing::debug!(
        device = %store.device(),
        take_seconds = taking.elapsed().as_secs_f64(),
        "retained the rank's derived records"
    );

    for position in &part.derived {
        let (_, _, storage) = &targets[*position];
        outcome.derived += 1;
        outcome.bytes += storage.layout.bytes;
        store.note_derived(storage.layout.bytes);
    }
    if !part.conversions.is_empty() {
        convert_bounded(store, here, &targets, &part.conversions, &mut outcome)?;
    }
    // The weights the listing showed mapped in place are not among the targets: the load reads
    // the targets the manifest neither maps nor derives.
    outcome.loaded = targets.len() - part.mapped.len() - outcome.derived;
    Ok(outcome)
}

/// What the host's derivation gives one rank, by the positions of its weights among its target
/// storages: those a source maps in place, those the checkpoint gives (a region no source holds,
/// or one no copy path reaches), those copies derive directly, and the conversions run in place
/// with bounded staging ([`convert_bounded`]).
pub(crate) struct Part {
    mapped: BTreeSet<u32>,
    absent: BTreeSet<u32>,
    unreachable: BTreeSet<u32>,
    derived: BTreeSet<usize>,
    conversions: Vec<converted::Converted>,
}

/// Says which of the rank's weights `part` leaves to the checkpoint: a computed weight (one with
/// a provenance) no epoch holds is computed again by the load, which reads no checkpoint byte
/// for it; a weight of checkpoint regions is read, and the rank names each; one no copy path
/// reaches is a migration's absence the rank warns of.
fn state_missing(
    store: &WeightStore,
    targets: &[(&WeightKey, Key, storage::manifest::Storage)],
    part: &Part,
) {
    let bytes = |storages: &BTreeSet<u32>| -> u64 {
        storages
            .iter()
            .filter_map(|storage| targets.get(*storage as usize))
            .map(|(.., storage)| storage.layout.bytes)
            .sum()
    };
    let (computed, read): (BTreeSet<u32>, BTreeSet<u32>) =
        part.absent.iter().copied().partition(|storage| {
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
    if !part.unreachable.is_empty() {
        tracing::warn!(
            device = %store.device(),
            weights = part.unreachable.len(),
            bytes = bytes(&part.unreachable),
            "weights the host's GPUs retain are read from the checkpoint: no copy path the host's \
             transfer calibration states reaches them (`storage_config.transfer_calibration`)"
        );
    }
}

/// The part of target rank `rank` of the host's `plan` (computed from `request`), whose
/// `weights` target storages give each weight's classification: mapped, missing, directly
/// derived, or converted in place with bounded staging.
///
/// # Errors
///
/// When the manifest gives a weight whole that no conversion states.
fn part((request, plan): (&Request, &Manifest), rank: u32, weights: usize) -> Result<Part> {
    let storages = &request.target.ranks[rank as usize].storages;
    let (derivable, mapped) = derivable(plan, rank, weights);
    let missing = |reason: Reason| -> BTreeSet<u32> {
        plan.missing
            .iter()
            .filter(|missing| missing.rank == rank && missing.reason == reason)
            .map(|missing| missing.storage)
            .collect()
    };
    let (absent, unreachable) = (missing(Reason::Absent), missing(Reason::Unreachable));

    // Every other weight a copy alone does not give is converted on the rank's GPU: it stages
    // the encoded copies it reads and gathers itself from them, with the padding its layout
    // holds ([`converted`]). The manifest gives each of them whole, so one the conversion cannot
    // state is a defect, which fails the load rather than reading the checkpoint.
    let wanted: Vec<u32> = (0..weights as u32)
        .filter(|storage| !derivable[*storage as usize] && !mapped.contains(storage))
        .filter(|storage| !absent.contains(storage) && !unreachable.contains(storage))
        .collect();
    let conversions = if wanted.is_empty() {
        Vec::new()
    } else {
        converted::plan(request, plan, rank, &wanted)
    };
    if conversions.len() != wanted.len() {
        let stated: BTreeSet<u32> = conversions.iter().map(|weight| weight.storage).collect();
        let unstated: Vec<String> = wanted
            .iter()
            .filter(|storage| !stated.contains(storage))
            .map(|storage| {
                let fields = &storages[*storage as usize].layout.fields;
                let names: Vec<&str> = fields.iter().map(|field| field.tensor.as_str()).collect();
                names.join("+")
            })
            .collect();
        return Err(Error::Invariant(format!(
            "the copy manifest gives {} weights whole that no conversion states: {}",
            unstated.len(),
            unstated.join(", ")
        )));
    }
    let derived = (0..weights)
        .filter(|position| derivable[*position])
        .collect();
    Ok(Part {
        mapped,
        absent,
        unreachable,
        derived,
        conversions,
    })
}

/// The host's derivation, by the rank of `store`, member `lender`, over every rank's statement
/// `stated` (in the order of their members): the copy manifest ([`plan_host`]), each rank's part
/// of it, and one request that derives every rank's derivable weights and conversion stagings
/// on their GPUs, whose copies run as one task in the manifest's rounds. The records it derives
/// for other ranks are lent through `lend` before the request, so the meeting ends the lender's
/// retention of them whatever happens to the lender ([`host`]). `None` when no epoch retains a
/// weight any rank needs.
///
/// # Errors
///
/// When the manifest cannot be computed, a part cannot be stated, a source is not retained, or
/// the derivation fails; the Storage Server then published none of its tensors.
fn derive_host(
    (store, lender): (&WeightStore, usize),
    listing: &storage::protocol::Listing,
    stated: &[host::Stated],
    weight_peers: &[String],
    lend: &host::Lend<'_>,
) -> Result<Option<host::Plan>> {
    let Some((request, manifest)) = plan_host(store, listing, stated, weight_peers)? else {
        return Ok(None);
    };
    let client = store.client();
    // Each rank's part, its conversions planned run by run ([`converted::plan`]), then the
    // copies bound into the derivation's spans: both lie between the manifest and the
    // derivation's first copy, so the log below states their time beside the planning's.
    let parting = std::time::Instant::now();
    // The ranks' parts depend on the manifest alone, and a part's conversions index every run
    // of each converted weight (time linear in its bytes), so each rank's part is computed on
    // its own thread.
    let parts: Vec<Part> = std::thread::scope(|scope| {
        let handles: Vec<_> = stated
            .iter()
            .enumerate()
            .map(|(rank, stated)| {
                let (request, manifest) = (&request, &manifest);
                scope.spawn(move || part((request, manifest), rank as u32, stated.records.len()))
            })
            .collect();
        handles
            .into_iter()
            .map(|handle| {
                handle.join().unwrap_or_else(|_| {
                    Err(Error::Invariant("computing a rank's part panicked".into()))
                })
            })
            .collect::<Result<_>>()
    })?;

    // The derived weights' spans, each with the round of its copy, by the record and GPU its
    // destination names: the manifest's rounds do not decrease along its spans, so the kept
    // spans keep the order of their rounds. Records are digests of their GPU, so a record names
    // one rank's weight.
    let mut destinations: BTreeSet<(Key, Location)> = BTreeSet::new();
    let mut tensors: Vec<(Location, TensorRecord)> = Vec::new();
    // The records derived for each other member, which the lender's scope retains for it until
    // its part of the handoff ends ([`host`]).
    let mut lent: BTreeMap<usize, Vec<Key>> = BTreeMap::new();
    for (stated, part) in stated.iter().zip(&parts) {
        let here = Location::Device { gpu: stated.gpu };
        for position in &part.derived {
            let record = stated.records[*position];
            destinations.insert((record, here));
            let bytes = stated.storages[*position].layout.bytes;
            let name = format!("weight-{}", record.hex());
            tensors.push((here, byte_tensor(record, name, 0, bytes, Sharing::Shared)));
        }
        if stated.member != lender {
            let records = lent.entry(stated.member).or_default();
            records.extend(
                part.derived
                    .iter()
                    .map(|position| stated.records[*position]),
            );
        }
    }
    let parted = std::time::Instant::now();
    let mut spans: Vec<(u32, Span)> = Vec::new();
    for spanned in manifest.bind(&request, &request.source).spans() {
        let (round, span) = spanned
            .map_err(|error| Error::Invalid(format!("binding the weights' copies: {error}")))?;
        if let Region::Tensor { key, at: Some(at) } = &span.destination
            && destinations.contains(&(*key, *at))
        {
            spans.push((round, span));
        }
    }
    let bound = std::time::Instant::now();
    let plan = |parts| host::Plan {
        members: stated.iter().map(|stated| stated.member).collect(),
        request,
        parts,
        lender,
    };
    if tensors.is_empty() {
        return Ok(Some(plan(parts)));
    }

    // The lender's epoch retains every source record the copies read, at the source's location.
    let mut read: BTreeMap<Location, BTreeSet<Key>> = BTreeMap::new();
    for (_, span) in &spans {
        if let Region::Tensor { key, at: Some(at) } = span.source {
            read.entry(at).or_default().insert(key);
        }
    }
    let mut retained: BTreeSet<Key> = BTreeSet::new();
    let started = std::time::Instant::now();
    let mut copying = started;
    let derived = retain_sources(store, &read, &mut retained).and_then(|()| {
        copying = std::time::Instant::now();
        // The records of the other ranks are lent before they exist, so a lender that fails
        // after the derivation published them leaves none retained ([`host`]).
        for (member, records) in lent {
            lend.lend(client, member, records);
        }
        let rounds: Rounds = spans.iter().map(|(round, _)| *round).collect();
        let spans: Vec<Span> = spans.into_iter().map(|(_, span)| span).collect();
        store
            .derive_within_room(
                "deriving the host's weights from another epoch's copies",
                tensors.clone(),
                (spans.clone(), rounds),
            )
            .map_err(|error| {
                Error::Invalid(format!(
                    "deriving {} weights of {} ranks: {}; their sources: {}",
                    tensors.len(),
                    stated.len(),
                    crate::error::report(&error),
                    held(store, &spans)
                ))
            })
    });
    if derived.is_ok() {
        // The lender's scope retains every record the derivation published, each on its GPU,
        // until the ranks took theirs: every later restatement of what the lender retains
        // names their GPUs, so none is released before.
        for (at, tensor) in &tensors {
            client.record_retained_at([tensor.key], *at);
        }
    }

    // The sources the lender does not map itself, now or once its load ends, were retained for
    // the copies alone, whether or not they completed: a reload's sources include the weights
    // the rank serves, which stay retained.
    let copy_only: BTreeSet<Key> = retained
        .into_iter()
        .filter(|key| !store.maps(*key))
        .collect();
    let copied = std::time::Instant::now();
    let ended = client.end_retention(
        &copy_only,
        "releasing the sources of the weights' derivations",
    );
    let bytes = derived?;
    ended?;
    let parts_seconds = parted.duration_since(parting).as_secs_f64();
    let spans_seconds = bound.duration_since(parted).as_secs_f64();
    let retain_seconds = copying.duration_since(started).as_secs_f64();
    let derive_seconds = copied.duration_since(copying).as_secs_f64();
    let release_seconds = copied.elapsed().as_secs_f64();
    let platform = listing
        .transfer
        .as_ref()
        .and_then(|transfer| transfer.platform.clone());
    let gap = GapReport::from_migration(
        platform,
        bytes,
        manifest.predicted,
        manifest.bound,
        MigrationTiming {
            planning: manifest.planning,
            parts_seconds,
            spans_seconds,
            retain_seconds,
            derive_seconds,
            conversion_seconds: 0.0,
            release_seconds,
        },
    );
    // The measured side of the manifest's prediction and bound: retaining the sources, the
    // derivation (the Storage Server's storages and the copies' task), and releasing the sources.
    tracing::info!(
        ranks = stated.len(),
        tensors = tensors.len(),
        bytes,
        predicted_seconds = manifest.predicted,
        measured_seconds = gap.measured_seconds,
        bound_seconds = manifest.bound,
        gap_seconds = gap.total_gap_seconds(),
        planning_seconds = manifest.planning.seconds,
        parts_seconds,
        conversions = parts
            .iter()
            .map(|part| part.conversions.len())
            .sum::<usize>(),
        // The conversions' gathers: their runs (index entries) and the finest run in bytes,
        // which set the parts' time and the indices' size.
        conversion_runs = parts
            .iter()
            .flat_map(|part| &part.conversions)
            .map(|weight| weight.runs.index.len())
            .sum::<usize>(),
        finest_run = parts
            .iter()
            .flat_map(|part| &part.conversions)
            .map(|weight| weight.runs.run)
            .min()
            .unwrap_or(0),
        spans_seconds,
        retain_seconds,
        derive_seconds,
        release_seconds,
        gap_table = %gap.format_table(),
        "derived the host's weights"
    );
    Ok(Some(plan(parts)))
}

/// Has the epoch of `store`'s rank retain every source of `read` at its location (a get), so the
/// copies read retained bytes, noting each retained key in `retained` as it is retained.
///
/// # Errors
///
/// When a get fails, or a source is not retained where the manifest found it.
fn retain_sources(
    store: &WeightStore,
    read: &BTreeMap<Location, BTreeSet<Key>>,
    retained: &mut BTreeSet<Key>,
) -> Result<()> {
    let client = store.client();
    for (at, keys) in read {
        let (found, _) = client.call(
            "retaining the sources of the weights' derivations",
            |client| client.get(keys.iter().copied().collect(), Mode::Read, vec![*at]),
        )?;
        let got: BTreeSet<Key> = found.tensors.iter().map(|tensor| tensor.key).collect();
        // The client keeps what the epoch retains and where: an end of another retention
        // restates it, so a source it did not record there would be released before its copies
        // read it.
        client.record_retained_at(got.iter().copied(), *at);
        retained.extend(got.iter().copied());
        // Every source is a read-only tensor the server retains there: one the get does not
        // find is no source, which the manifest named from the host's listing.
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
    }
    Ok(())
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

/// Converts every weight in `conversions` in place on the rank's GPU `here` with strictly bounded
/// staging: at most one conversion's staging tensor and one index scratch storage exist on the
/// GPU at any instant. Each conversion derives its staging, gathers its weight, synchronously
/// releases both mappings, frees its index scratch via an empty `Put`, and ends retention on its
/// staging (waiting for the Transfer Server's release) before the next conversion allocates.
fn convert_bounded(
    store: &WeightStore,
    here: Location,
    targets: &[(&WeightKey, Key, storage::manifest::Storage)],
    conversions: &[converted::Converted],
    outcome: &mut Derived,
) -> Result<()> {
    let client = store.client();
    let started = std::time::Instant::now();
    let mut read: BTreeMap<Location, BTreeSet<Key>> = BTreeMap::new();
    for weight in conversions {
        for source in &weight.reads {
            if let Region::Tensor { key, at: Some(at) } = source.source {
                read.entry(at).or_default().insert(key);
            }
        }
    }
    let mut retained: BTreeSet<Key> = BTreeSet::new();
    let mut converted_bytes = 0_u64;
    let mut max_staging = 0_u64;
    let result = retain_sources(store, &read, &mut retained).and_then(|()| {
        for weight in conversions {
            let (key, record, storage) = &targets[weight.storage as usize];
            let length = storage.layout.bytes;
            let (staging_key, staging_tensor, staging_spans) = staging(weight, *record, here);
            max_staging = max_staging.max(weight.staging);
            store
                .derive_within_room(
                    "deriving a conversion's staging",
                    vec![(here, staging_tensor)],
                    (staging_spans.clone(), Rounds::default()),
                )
                .map_err(|error| {
                    Error::Invalid(format!(
                        "deriving conversion staging for {key} ({} bytes): {}; sources: {}",
                        weight.staging,
                        crate::error::report(&error),
                        held(store, &staging_spans)
                    ))
                })?;
            client.record_retained([staging_key]);
            let converted = convert(store, weight, (staging_key, *record), length, key);
            if converted.is_err() {
                let _ = client.end_retention(
                    &BTreeSet::from([staging_key]),
                    "releasing a failed conversion's staging",
                );
            }
            converted.map_err(|error| {
                Error::Invalid(format!(
                    "converting {key} between layouts: {}",
                    crate::error::report(&error)
                ))
            })?;
            outcome.derived += 1;
            outcome.bytes += length;
            converted_bytes += length;
            store.note_derived(length);
        }
        Ok(())
    });
    let copy_only: BTreeSet<Key> = retained
        .into_iter()
        .filter(|key| !store.maps(*key))
        .collect();
    let ended = client.end_retention(
        &copy_only,
        "releasing the sources of the weights' conversions",
    );
    result?;
    ended?;
    tracing::info!(
        device = %store.device(),
        conversions = conversions.len(),
        bytes = converted_bytes,
        max_staging_bytes = max_staging,
        conversion_seconds = started.elapsed().as_secs_f64(),
        "converted the rank's weights with bounded staging"
    );
    Ok(())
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
    let converter = store.converter().ok_or_else(|| {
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
        // The index of runs lies in storage the GPU's quota counts, freed once the gather ended.
        store.with_scratch(
            "creating a conversion's index of runs",
            Converter::index_bytes(&weight.runs),
            |index, stream| {
                let runs = converter.upload(&weight.runs, index, stream)?;
                store.publish_device(key, length, |target, stream| {
                    converter.convert(&runs, (source, target), 1, stream)?;
                    // The gather's completion point, observed before the put, the index's free
                    // and the staging's release.
                    let done = Event::new(EventFlags::default());
                    done.record(stream)?;
                    done.synchronize()?;
                    Ok(())
                })
            },
        )
    })?;
    converted.ok_or_else(|| {
        Error::Interface(format!(
            "the derived staging of {} is not retained",
            record.hex()
        ))
    })
}

/// Which of the `weights` target storages of target rank `rank` of `plan` a derivation produces:
/// those copies write and nothing else must (no region missing, no padding to fill, no conversion
/// through a staging space); and the storages of the rank a source maps in place.
pub(crate) fn derivable(plan: &Manifest, rank: u32, weights: usize) -> (Vec<bool>, BTreeSet<u32>) {
    let mut copied = vec![false; weights];
    let mut whole = vec![true; weights];
    for copy in plan.copies.iter().filter(|copy| copy.target.rank == rank) {
        match (copy.source.space, copy.target.space) {
            (Space::Storage { .. }, Space::Storage { storage }) => copied[storage as usize] = true,
            (_, Space::Storage { storage }) => whole[storage as usize] = false,
            _ => {}
        }
    }
    for missing in plan.missing.iter().filter(|missing| missing.rank == rank) {
        whole[missing.storage as usize] = false;
    }
    for fill in plan.fills.iter().filter(|fill| fill.rank == rank) {
        whole[fill.storage as usize] = false;
    }
    for decode in &plan.decodes {
        let theirs = plan
            .stagings
            .get(decode.staging as usize)
            .is_some_and(|staging| staging.side == Side::Target && staging.rank == rank);
        if theirs {
            for field in &decode.fields {
                whole[field.storage as usize] = false;
            }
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
        .filter(|mapping| mapping.rank == rank)
        .map(|mapping| mapping.storage)
        .collect();
    (derivable, mapped)
}

/// The host's copy manifest and the request it is computed from, over every rank's statement
/// `stated` (in the order of their members), computed by the rank of `store` from its
/// `listing`: the sources are the weights the
/// deployment's epochs retain on this host (whose weights manifests the rank reads, retaining
/// their bytes only while it reads them) and on the peer hosts `weight_peers`; each rank is a
/// target rank fixed on its GPU. `None` when no epoch retains a weight any rank needs.
fn plan_host(
    store: &WeightStore,
    listing: &storage::protocol::Listing,
    stated: &[host::Stated],
    weight_peers: &[String],
) -> Result<Option<(Request, Manifest)>> {
    if stated.is_empty() {
        return Ok(None);
    }
    let client = store.client();
    let epoch = client.epoch();
    // Every rank's tensors: the source epoch states the storages that hold any of them, so the
    // epoch every rank binds is the one the manifest was computed from.
    let fingerprints = manifest::view(stated.iter().map(|stated| &stated.fingerprints));
    let mut gpus: Vec<Gpu> = Vec::with_capacity(stated.len());
    for stated in stated {
        if !gpus.contains(&stated.gpu) {
            gpus.push(stated.gpu);
        }
    }

    // Reading a manifest's host bytes retains them for the rank's epoch; that retention ends
    // once they were read.
    let mut manifests = BTreeSet::new();
    let local = storage::manifest::weights::sources(
        listing,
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
        &gpus,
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
        return Ok(None);
    };

    let request = Request {
        source: sources.epoch,
        target: Epoch {
            ranks: stated
                .iter()
                .map(|stated| Rank {
                    gpu: Some(stated.gpu),
                    storages: stated.storages.clone(),
                })
                .collect(),
        },
        gpus,
        links: sources.links,
        ends: sources.ends,
        task_ns: sources.task_ns,
        pools: sources.pools,
        rows: sources.rows,
    };
    let manifest = Manifest::compute(&request).map_err(|error| {
        Error::Invalid(format!(
            "computing the host's weights' copy manifest: {error}"
        ))
    })?;
    tracing::info!(
        ranks = stated.len(),
        copies = manifest.copies.len(),
        rounds = manifest.rounds.0.len() + 1,
        predicted_seconds = manifest.predicted,
        bound_seconds = manifest.bound,
        planning = ?manifest.planning,
        "computed the host's weights' copy manifest"
    );
    Ok(Some((request, manifest)))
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
