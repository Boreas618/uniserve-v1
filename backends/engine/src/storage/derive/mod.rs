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
mod local;
mod waves;

use platform::Background;
use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::os::unix::fs::FileExt as _;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};

use storage::manifest::{
    Epoch, GapReport, Gpu, Manifest, MigrationTiming, Rank, Reason, Request, Side, Space,
};
use storage::protocol::{ErrorKind, Region, Rounds, Sharing, Span, TensorRecord};
use storage::{Key, Location, Mode};
use weights::WeightKey;

use super::client::byte_tensor;
use super::manifest;
use super::weights::WeightStore;
use crate::error::{Error, Result};
use local::{retain_sources, try_derive_local_copy};
use waves::{UnpublishedStorages, convert_host_waves, held, unpack_small_blob};

/// Process-local sequence ensuring temporary staging and small-weight packing blobs never collide
/// with any previously retained tensor key at the Storage Server.
static TEMP_NONCE: AtomicU64 = AtomicU64::new(1);

fn temp_key(domain: &[u8], epoch: u64, gpu: &Gpu, parts: &[u64]) -> Key {
    let mut digest = storage::key::Digest::new(domain);
    digest.bytes(&epoch.to_le_bytes());
    digest.bytes(&TEMP_NONCE.fetch_add(1, Ordering::Relaxed).to_le_bytes());
    digest.bytes(gpu);
    for &part in parts {
        digest.bytes(&part.to_le_bytes());
    }
    Key(digest.finish())
}

/// Whether `error` carries a Storage Server `Resource` capacity refusal (such as physical OOM
/// from the Transfer Server after ledger quota admission).
fn is_resource_refusal(error: &Error) -> bool {
    let mut source: Option<&(dyn std::error::Error + 'static)> = Some(error);
    while let Some(current) = source {
        if let Some(storage::Error::Server {
            kind: ErrorKind::Resource,
            ..
        }) = current.downcast_ref::<storage::Error>()
        {
            return true;
        }
        source = current.source();
    }
    false
}

/// RAII guard ensuring a temporary record retained by this rank's scope (such as a packed
/// `SmallBlob`) deterministically ends retention on any error path before `WeightStore::with_record`
/// consumes and releases it.
struct RetainedRecordGuard {
    client: Arc<super::client::StorageClient>,
    key: Option<Key>,
}

impl RetainedRecordGuard {
    fn new(client: &Arc<super::client::StorageClient>, key: Key) -> Self {
        Self {
            client: Arc::clone(client),
            key: Some(key),
        }
    }

    /// Marks the record already released by `WeightStore::with_record`.
    fn disarm(&mut self) {
        self.key = None;
    }
}

impl Drop for RetainedRecordGuard {
    fn drop(&mut self) {
        if let Some(key) = self.key.take() {
            let client = Arc::clone(&self.client);
            crate::reaper::run(move |_| {
                let _ = client.end_retention(
                    &BTreeSet::from([key]),
                    "releasing temporary small direct weight blob on error",
                );
            });
        }
    }
}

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
    background: &Background,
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
    let listing = client.list("listing the host's weights for their derivation");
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
        if *writable || store.is_offloaded(key) || key.residency == weights::Residency::HostMapped {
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
        derive_host(
            background,
            (store, member),
            &listing,
            all,
            weight_peers,
            lend,
        )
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
    // Acquire the wave-meeting guard immediately for any converting rank so an early failure in
    // handoff or small-weight unpacking wakes peer ranks instead of deadlocking the wave barrier.
    let wave_guard = (!part.conversions.is_empty()).then(|| shared.waves.participant());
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

    // The rank's directly derived records (large weights plus any packed small-weight blob), which
    // the lender derived retained by its own scope: the rank's scope retains them (a get) before
    // its part of the handoff ends, and the end of its part ends the lender's retention of them on
    // this thread ([`host`]). The lender's own records are its scope's already.
    let here = Location::Device { gpu };
    let mut records: Vec<Key> = part
        .derived_large
        .iter()
        .map(|position| targets[*position].1)
        .collect();
    if let Some(blob) = &part.small_blob {
        records.push(blob.key);
    }
    let taking = std::time::Instant::now();
    if shared.lender != member && !records.is_empty() {
        let (found, _) = client.get(
            "retaining the weights derived for the rank",
            records.clone(),
            Mode::Read,
            vec![here],
        )?;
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
    // Guard `small_blob` immediately once this rank's scope owns it so any failure before
    // `WeightStore::with_record` (allocation, mapping, or reusable staging setup) releases it.
    let mut small_blob_guard = part
        .small_blob
        .as_ref()
        .map(|blob| RetainedRecordGuard::new(client, blob.key));
    tracing::debug!(
        device = %store.device(),
        take_seconds = taking.elapsed().as_secs_f64(),
        "retained the rank's derived records"
    );

    for position in &part.derived_large {
        let (_, _, storage) = &targets[*position];
        outcome.derived += 1;
        outcome.bytes += storage.layout.bytes;
        store.note_derived(storage.layout.bytes);
    }
    if let Some(wave_guard) = wave_guard {
        convert_host_waves(
            background,
            (store, here),
            (rank as usize, &shared),
            part.small_blob
                .as_ref()
                .map(|blob| (blob, small_blob_guard.as_mut())),
            &targets,
            wave_guard,
            &mut outcome,
        )?;
    } else if let Some(blob) = &part.small_blob {
        unpack_small_blob(
            background,
            store,
            blob,
            small_blob_guard.as_mut(),
            &targets,
            &mut outcome,
        )?;
    }
    // The weights the listing showed mapped in place are not among the targets: the load reads
    // the targets the manifest neither maps nor derives.
    outcome.loaded = targets.len() - part.mapped.len() - outcome.derived;
    Ok(outcome)
}

/// Small direct weights (`< granularity`) packed contiguously into one temporary blob tensor per
/// GPU during the host's direct `Request::Derive`, then unpacked into `granularity`-sized aligned
/// pack storages on the owning rank to avoid per-tensor VMM creation/import and 2 MiB rounding.
struct SmallBlob {
    key: Key,
    bytes: u64,
    /// `(target_position, offset_in_blob, byte_length)` in deterministic load order.
    entries: Vec<(usize, u64, u64)>,
}

/// What the host's derivation gives one rank, by the positions of its weights among its target
/// storages: those a source maps in place, those the checkpoint gives (a region no source holds,
/// or one no copy path reaches), those copies derive directly (large individual tensors plus any
/// packed small-weight blob), and the conversions run via host-coordinated waves.
pub(crate) struct Part {
    mapped: BTreeSet<u32>,
    absent: BTreeSet<u32>,
    unreachable: BTreeSet<u32>,
    derived: BTreeSet<usize>,
    derived_large: Vec<usize>,
    small_blob: Option<SmallBlob>,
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
        // A single failed rank can name every expert of every layer. The daemon receives
        // the failure in one bounded frame, so identify the first entry in the manifest
        // by position and keep the count independent of the lengths of tensor names.
        let first = wanted
            .iter()
            .copied()
            .find(|storage| !stated.contains(storage))
            .ok_or_else(|| {
                Error::Invariant(format!("rank {rank} has duplicate weight conversions"))
            })?;
        let count = wanted.len() - conversions.len();
        let fields = storages[first as usize].layout.fields.len();
        return Err(Error::Invariant(format!(
            "the copy manifest covers {count} weights without a conversion. The first is on rank {rank} in storage {first} with {fields} fields"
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
        derived_large: Vec::new(),
        small_blob: None,
        conversions,
    })
}

/// Opens a Transfer Server session on all local GPUs participating in this host's migration
/// (source and target) BEFORE `plan_host`, so CUDA context retention overlaps with manifest
/// planning and stays warm across direct derivation and conversion waves.
fn open_migration_session(
    store: &WeightStore,
    listing: &storage::protocol::Listing,
    stated: &[host::Stated],
) -> Option<host::TransferSessionGuard> {
    let transfer = listing.transfer.as_ref()?;
    let known: BTreeSet<Gpu> = transfer.contexts.iter().map(|c| c.gpu).collect();
    if known.is_empty() {
        return None;
    }
    let client = store.client();
    let deployment = client.deployment();
    let mut gpus: BTreeSet<Gpu> = BTreeSet::new();
    for s in stated {
        if known.contains(&s.gpu) {
            gpus.insert(s.gpu);
        }
    }
    for tensor in &listing.tensors {
        if let Location::Device { gpu } = tensor.location
            && known.contains(&gpu)
            && tensor
                .retainers
                .iter()
                .any(|retainer| retainer.scope.deployment == deployment)
        {
            gpus.insert(gpu);
        }
    }
    if gpus.is_empty() {
        return None;
    }
    let gpus: Vec<Gpu> = gpus.into_iter().collect();
    match client.open_transfer_session(
        "opening transfer session for weight migration",
        gpus.clone(),
    ) {
        Ok(session) => Some(host::TransferSessionGuard::new(Arc::clone(client), session)),
        Err(error) => {
            tracing::debug!(
                error = %crate::error::report(&error),
                "skipping early transfer session warmup"
            );
            None
        }
    }
}

/// The host's derivation, by the rank of `store`, member `lender`, over every rank's statement
/// `stated` (in the order of their members): opens an early Transfer Server session to warm GPU
/// contexts in parallel with [`plan_host`], plans each rank's part, and derives every rank's
/// direct weights (packing `< granularity` weights into one contiguous blob per GPU) in one
/// request whose copies run as one task in the manifest's rounds.
fn derive_host(
    background: &Background,
    (store, lender): (&WeightStore, usize),
    listing: &storage::protocol::Listing,
    stated: &[host::Stated],
    weight_peers: &[String],
    lend: &host::Lend<'_>,
) -> Result<Option<host::Plan>> {
    // When a resident `DeviceRuntime` is active on a single-host migration, defer Transfer Server
    // session warmup until we know layout conversions or a non-local fallback require it, so pure
    // in-process direct weight derivation never touches or warms the Transfer Server.
    let resident_single_host = weight_peers.is_empty() && store.client().runtime().is_some();
    let mut transfer_session = if resident_single_host {
        None
    } else {
        open_migration_session(store, listing, stated)
    };
    let Some((request, manifest)) = plan_host(store, listing, stated, weight_peers)? else {
        return Ok(None);
    };
    let client = store.client();
    let parting = std::time::Instant::now();
    let mut parts: Vec<Part> = std::thread::scope(|scope| {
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

    // Partition each rank's directly derived weights into large weights (kept as individual
    // derived tensors) and small weights (`0 < bytes < granularity`, packed gaplessly into one
    // temporary blob per GPU when there are >= 2 small weights on that rank).
    let granularity = store.granularity();
    let mut large_destinations: BTreeSet<(Key, Location)> = BTreeSet::new();
    let mut small_destinations: HashMap<(Key, Location), (Key, u64)> = HashMap::new();
    let mut tensors: Vec<(Location, TensorRecord)> = Vec::new();
    let mut lent: BTreeMap<usize, Vec<Key>> = BTreeMap::new();
    let mut packed_small_count = 0_usize;
    let mut packed_small_bytes = 0_u64;

    for (rank_idx, (stated, part)) in stated.iter().zip(&mut parts).enumerate() {
        let here = Location::Device { gpu: stated.gpu };
        let mut large: Vec<usize> = Vec::new();
        let mut small: Vec<(usize, u64)> = Vec::new();
        for &position in &part.derived {
            let bytes = stated.storages[position].layout.bytes;
            if granularity > 1 && bytes > 0 && bytes < granularity {
                small.push((position, bytes));
            } else {
                large.push(position);
            }
        }
        if small.len() < 2 {
            large.extend(small.into_iter().map(|(pos, _)| pos));
            small = Vec::new();
        }
        for &position in &large {
            let record = stated.records[position];
            large_destinations.insert((record, here));
            let bytes = stated.storages[position].layout.bytes;
            let name = format!("weight-{}", record.hex());
            tensors.push((here, byte_tensor(record, name, 0, bytes, Sharing::Shared)));
        }
        if stated.member != lender {
            let records = lent.entry(stated.member).or_default();
            records.extend(large.iter().map(|position| stated.records[*position]));
        }
        part.derived_large = large;

        if !small.is_empty() {
            let blob_key = temp_key(
                b"hlse/small-direct-blob",
                client.epoch(),
                &stated.gpu,
                &[rank_idx as u64, small.len() as u64],
            );
            let mut cursor = 0_u64;
            let mut entries = Vec::with_capacity(small.len());
            for (position, bytes) in small {
                let record = stated.records[position];
                small_destinations.insert((record, here), (blob_key, cursor));
                entries.push((position, cursor, bytes));
                cursor += bytes;
            }
            packed_small_count += entries.len();
            packed_small_bytes += cursor;
            tensors.push((
                here,
                byte_tensor(
                    blob_key,
                    format!("small-blob-{}", blob_key.hex()),
                    0,
                    cursor,
                    Sharing::Shared,
                ),
            ));
            if stated.member != lender {
                lent.entry(stated.member).or_default().push(blob_key);
            }
            part.small_blob = Some(SmallBlob {
                key: blob_key,
                bytes: cursor,
                entries,
            });
        }
    }

    let parted = std::time::Instant::now();
    let mut spans: Vec<(u32, Span)> = Vec::new();
    for spanned in manifest.bind(&request, &request.source).spans() {
        let (round, mut span) = spanned
            .map_err(|error| Error::Invalid(format!("binding the weights' copies: {error}")))?;
        if let Region::Tensor { key, at: Some(at) } = &span.destination {
            if large_destinations.contains(&(*key, *at)) {
                spans.push((round, span));
            } else if let Some(&(blob_key, blob_offset)) = small_destinations.get(&(*key, *at)) {
                span.destination = Region::Tensor {
                    key: blob_key,
                    at: Some(*at),
                };
                span.destination_offset += blob_offset;
                spans.push((round, span));
            }
        }
    }
    let bound = std::time::Instant::now();

    let converting_ranks: Vec<usize> = parts
        .iter()
        .enumerate()
        .filter(|(_, part)| !part.conversions.is_empty())
        .map(|(rank_idx, _)| rank_idx)
        .collect();
    let lender_rank = stated
        .iter()
        .position(|stated| stated.member == lender)
        .unwrap_or(0);
    let driver_rank = if converting_ranks.contains(&lender_rank) {
        lender_rank
    } else {
        converting_ranks.first().copied().unwrap_or(0)
    };
    let waves = host::WaveMeeting::new(converting_ranks.len(), driver_rank);

    let make_plan = |parts, transfer_session| host::Plan {
        members: stated.iter().map(|stated| stated.member).collect(),
        request,
        parts,
        lender,
        waves,
        _transfer_session: transfer_session,
    };
    if !converting_ranks.is_empty() && transfer_session.is_none() {
        transfer_session = open_migration_session(store, listing, stated);
    }
    if tensors.is_empty() {
        return Ok(Some(make_plan(parts, transfer_session)));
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
    let derived = retain_sources(store, &read, &mut retained).and_then(|source_handles| {
        copying = std::time::Instant::now();
        // The records of the other ranks are lent before they exist, so a lender that fails
        // after the derivation published them leaves none retained ([`host`]).
        for (member, records) in lent {
            lend.lend(client, member, records);
        }
        let rounds: Rounds = spans.iter().map(|(round, _)| *round).collect();
        let spans: Vec<Span> = spans.into_iter().map(|(_, span)| span).collect();

        if resident_single_host
            && let Some(bytes) =
                try_derive_local_copy(background, store, &tensors, &spans, &source_handles)?
        {
            return Ok(bytes);
        }
        drop(source_handles);
        if transfer_session.is_none() {
            transfer_session = open_migration_session(store, listing, stated);
        }
        store
            .derive_tensor(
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
    tracing::info!(
        ranks = stated.len(),
        tensors = tensors.len(),
        packed_small_count,
        packed_small_bytes,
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
        conversion_runs = parts
            .iter()
            .flat_map(|part| &part.conversions)
            .flat_map(|weight| &weight.slices)
            .map(|slice| slice.runs.index.len())
            .sum::<usize>(),
        finest_run = parts
            .iter()
            .flat_map(|part| &part.conversions)
            .flat_map(|weight| &weight.slices)
            .map(|slice| slice.runs.run)
            .min()
            .unwrap_or(0),
        spans_seconds,
        retain_seconds,
        derive_seconds,
        release_seconds,
        gap_table = %gap.format_table(),
        "derived the host's weights"
    );
    Ok(Some(make_plan(parts, transfer_session)))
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

    let local_bandwidths = listing
        .transfer
        .as_ref()
        .map(|transfer| transfer.bandwidths.clone())
        .unwrap_or_default();
    let Some(sources) = storage::manifest::weights::merge_peers(
        (local, local_bandwidths),
        &gpus,
        weight_peers,
        (client.deployment(), None),
        &fingerprints,
        |endpoint| {
            client
                .peer_weights(
                    &format!("reading retained weights from peer {endpoint}"),
                    endpoint.to_owned(),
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
        bandwidths: sources.bandwidths,
        task_ns: sources.task_ns,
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
    let (found, descriptors) = store.client().get(
        "reading a weights manifest",
        vec![key],
        Mode::Read,
        vec![Location::Host { numa_node: None }],
    )?;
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
    String::from_utf8(bytes)
        .map(Some)
        .map_err(|error| Error::Invalid(format!("weights manifest is not valid UTF-8: {error}")))
}
