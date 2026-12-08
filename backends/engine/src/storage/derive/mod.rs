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

use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::os::fd::OwnedFd;
use std::os::unix::fs::FileExt as _;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};

use storage::manifest::{
    Epoch, GapReport, Gpu, Manifest, MigrationTiming, Rank, Reason, Request, Side, Space,
};
use storage::protocol::{ErrorKind, Region, Rounds, Sharing, Span, StorageRecord, TensorRecord};
use storage::{Key, Location, Mode};
use weights::WeightKey;

use super::client::byte_tensor;
use super::manifest;
use super::weights::WeightStore;
use super::weights::convert::{Converter, DeviceRuns};
use crate::error::{Error, Result};

/// Maximum staging bytes reserved per GPU for one host-coordinated conversion wave before halving
/// on a quota/resource refusal. 2 GiB saturates GB200 NVLink (~300+ GB/s per link) in ~7-12 ms
/// per wave while keeping transient staging VRAM small enough to bundle into the single upfront
/// `AllocateBatch` alongside conversion targets.
const WAVE_STAGING_BUDGET: u64 = 2 * 1024 * 1024 * 1024;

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
            crate::reaper::run(move || {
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
            store,
            here,
            rank as usize,
            &shared,
            part.small_blob.as_ref(),
            small_blob_guard.as_mut(),
            &targets,
            wave_guard,
            &mut outcome,
        )?;
    } else if let Some(blob) = &part.small_blob {
        unpack_small_blob(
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
    (store, lender): (&WeightStore, usize),
    listing: &storage::protocol::Listing,
    stated: &[host::Stated],
    weight_peers: &[String],
    lend: &host::Lend<'_>,
) -> Result<Option<host::Plan>> {
    // When a resident `DeviceRuntime` is active on a single-host migration, defer Transfer Server
    // session warmup until we know layout conversions or a non-local fallback require it, so pure
    // in-process direct weight derivation never touches or warms the Transfer Server.
    let resident_single_host =
        weight_peers.is_empty() && crate::process::control::host::current_runtime().is_some();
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
            && let Some(bytes) = try_derive_local_copy(store, &tensors, &spans, &source_handles)?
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

/// Retained source tensor descriptors returned by [`retain_sources`] so single-host in-process
/// weight derivation can copy directly through [`platform::runtime::CopyEngine`] without invoking
/// the Transfer Server.
struct RetainedSourceBatch {
    /// Backing `(StorageRecord, OwnedFd)` entries per source GPU.
    storages: Vec<(Gpu, StorageRecord, OwnedFd)>,
    /// Maps `(key, src_gpu)` -> `(storage_index_in_storages, byte_offset, byte_len)`.
    tensors: HashMap<(Key, Gpu), (usize, u64, u64)>,
}

/// Attempts to derive all `tensors` from `spans` directly inside this resident `EngineHost` via
/// `DeviceRuntime::copy_engine().submit_ops(..., CopyPriority::Background)`, skipping the Transfer
/// Server entirely.
///
/// Returns:
/// - `Ok(Some(allocated_bytes))` once every copy completed and every target tensor was published
///   atomically via `Request::Put`;
/// - `Ok(None)` when any source/destination GPU is non-local, any span is remote/host, or the
///   Storage Server speaks a protocol below `AllocateBatch` (v53), letting the caller fall back
///   cleanly to `WeightStore::derive_tensor`.
fn try_derive_local_copy(
    store: &WeightStore,
    tensors: &[(Location, TensorRecord)],
    spans: &[Span],
    sources: &RetainedSourceBatch,
) -> Result<Option<u64>> {
    let Some(runtime) = crate::process::control::host::current_runtime() else {
        return Ok(None);
    };

    // Map local GPU UUIDs to their `DeviceId` in this process.
    let mut gpu_to_device: HashMap<Gpu, platform::DeviceId> = HashMap::new();
    gpu_to_device.insert(store.gpu(), store.device());
    for &device in runtime.devices() {
        if let Ok(uuid) = device.uuid() {
            gpu_to_device.entry(uuid.0).or_insert(device);
        }
    }

    // Verify every target and every span stays strictly on local GPUs of this host.
    let mut dst_by_gpu: BTreeMap<Gpu, Vec<(usize, u64)>> = BTreeMap::new();
    let mut dst_index: HashMap<(Key, Gpu), (usize, platform::DeviceId, u64)> =
        HashMap::with_capacity(tensors.len());
    for (idx, (location, record)) in tensors.iter().enumerate() {
        let Location::Device { gpu } = *location else {
            return Ok(None);
        };
        if record.bytes == 0 {
            return Ok(None);
        }
        let Some(&device) = gpu_to_device.get(&gpu) else {
            return Ok(None);
        };
        dst_by_gpu.entry(gpu).or_default().push((idx, record.bytes));
        dst_index.insert((record.key, gpu), (idx, device, record.bytes));
    }

    let mut needed_sources: BTreeSet<(Key, Gpu)> = BTreeSet::new();
    for span in spans {
        let (
            Region::Tensor {
                key: src_key,
                at: Some(Location::Device { gpu: src_gpu }),
            },
            Region::Tensor {
                key: dst_key,
                at: Some(Location::Device { gpu: dst_gpu }),
            },
        ) = (&span.source, &span.destination)
        else {
            return Ok(None);
        };
        if !gpu_to_device.contains_key(src_gpu) || !dst_index.contains_key(&(*dst_key, *dst_gpu)) {
            return Ok(None);
        }
        needed_sources.insert((*src_key, *src_gpu));
    }

    // Resolve every needed source either from `host_buffers()` (zero import) or by importing its
    // retained `OwnedFd` read-only on `src_device` for the duration of the copy.
    let registry = super::pool::local_copy::host_buffers();
    let mut live_sources: HashMap<(Key, Gpu), (platform::DeviceId, u64, u64)> =
        HashMap::with_capacity(needed_sources.len());
    let mut live_keepalives: Vec<super::pool::local_copy::LiveDeviceBuffer> = Vec::new();
    let mut imported_source_storages: HashMap<usize, Arc<super::allocation::Storage>> =
        HashMap::new();

    for (src_key, src_gpu) in needed_sources {
        if let Some(live) = registry.get(src_key, src_gpu) {
            live_sources.insert(
                (src_key, src_gpu),
                (live.device, live.read_ptr(), live.bytes),
            );
            live_keepalives.push(live);
            continue;
        }
        let Some(&(storage_idx, offset, bytes)) = sources.tensors.get(&(src_key, src_gpu)) else {
            return Ok(None);
        };
        let &src_device = gpu_to_device
            .get(&src_gpu)
            .ok_or_else(|| Error::Invariant("verified source GPU missing from map".into()))?;
        let storage = match imported_source_storages.get(&storage_idx) {
            Some(existing) => Arc::clone(existing),
            None => {
                let (_, record, descriptor) = &sources.storages[storage_idx];
                let mapped = super::allocation::Storage::map_device(
                    descriptor,
                    record.bytes as usize,
                    src_device,
                    &[],
                    platform::Protection::ReadOnly,
                )?;
                imported_source_storages.insert(storage_idx, Arc::clone(&mapped));
                mapped
            }
        };
        live_sources.insert(
            (src_key, src_gpu),
            (src_device, storage.address().saturating_add(offset), bytes),
        );
    }

    // Allocate all target storages per destination GPU via `AllocateBatch`, guarded so any error
    // before `Request::Put` returns them cleanly.
    let client = store.client();
    let mut all_storage_ids: Vec<u64> = vec![0; tensors.len()];
    let mut all_allocated: Vec<(usize, platform::DeviceId, u64, StorageRecord, OwnedFd)> =
        Vec::with_capacity(tensors.len());
    let mut allocated_ids_so_far: Vec<u64> = Vec::with_capacity(tensors.len());
    let mut total_allocated_bytes = 0u64;

    for (gpu, entries) in dst_by_gpu {
        let device = gpu_to_device[&gpu];
        let sizes: Vec<u64> = entries.iter().map(|(_, bytes)| *bytes).collect();
        let batch = match client.allocate_batch(
            "allocating target weight storages for local P2P derive",
            Location::Device { gpu },
            sizes.clone(),
        ) {
            Ok(batch) => batch,
            Err(error) => {
                if !allocated_ids_so_far.is_empty() {
                    let _ = store.free_storages(allocated_ids_so_far);
                }
                for mapping in imported_source_storages.into_values() {
                    let _ = mapping.release_mapping();
                }
                return Err(error);
            }
        };
        for ((tensor_idx, _), (storage_id, record, descriptor)) in entries.into_iter().zip(batch) {
            allocated_ids_so_far.push(storage_id);
            all_storage_ids[tensor_idx] = storage_id;
            total_allocated_bytes = total_allocated_bytes.saturating_add(record.bytes);
            all_allocated.push((tensor_idx, device, storage_id, record, descriptor));
        }
    }

    let mut unpublished = UnpublishedStorages::new(store, allocated_ids_so_far, None);
    let mut dst_mappings: Vec<Option<Arc<super::allocation::Storage>>> = vec![None; tensors.len()];
    let mut dst_addrs: Vec<(platform::DeviceId, u64, u64)> =
        vec![(platform::DeviceId(0), 0, 0); tensors.len()];

    let copy_outcome: Result<usize> = (|| {
        for (tensor_idx, device, _, record, descriptor) in &all_allocated {
            let mapped = super::allocation::Storage::map_device(
                descriptor,
                record.bytes as usize,
                *device,
                &[],
                platform::Protection::ReadWrite,
            )?;
            dst_addrs[*tensor_idx] = (*device, mapped.address(), tensors[*tensor_idx].1.bytes);
            dst_mappings[*tensor_idx] = Some(mapped);
        }

        let mut ops: Vec<platform::runtime::CopyOp> = Vec::with_capacity(spans.len());
        for span in spans {
            let (
                Region::Tensor {
                    key: src_key,
                    at: Some(Location::Device { gpu: src_gpu }),
                },
                Region::Tensor {
                    key: dst_key,
                    at: Some(Location::Device { gpu: dst_gpu }),
                },
            ) = (&span.source, &span.destination)
            else {
                return Err(Error::Invariant("verified device span changed kind".into()));
            };
            let &(src_device, src_base, src_len) = live_sources
                .get(&(*src_key, *src_gpu))
                .ok_or_else(|| Error::Invariant("verified source tensor missing".into()))?;
            let &(dst_idx, _, _) = dst_index
                .get(&(*dst_key, *dst_gpu))
                .ok_or_else(|| Error::Invariant("verified target tensor missing".into()))?;
            let (dst_device, dst_base, dst_len) = dst_addrs[dst_idx];
            let row_bytes = usize::try_from(span.bytes)
                .map_err(|_| Error::Invalid("derive copy span exceeds address space".into()))?;
            if row_bytes == 0 {
                continue;
            }
            if span.rows == 0 {
                let src_end = span
                    .source_offset
                    .checked_add(span.bytes)
                    .ok_or_else(|| Error::Invalid("derive source offset overflow".into()))?;
                let dst_end = span
                    .destination_offset
                    .checked_add(span.bytes)
                    .ok_or_else(|| Error::Invalid("derive destination offset overflow".into()))?;
                if src_end > src_len || dst_end > dst_len {
                    return Err(Error::Invalid(format!(
                        "derive span out of bounds (src {src_end}/{src_len}, dst {dst_end}/{dst_len})"
                    )));
                }
                ops.push(platform::runtime::CopyOp::linear(
                    src_device,
                    src_base + span.source_offset,
                    dst_device,
                    dst_base + span.destination_offset,
                    row_bytes,
                ));
            } else {
                let rows = usize::try_from(span.rows).map_err(|_| {
                    Error::Invalid("derive pitched rows exceed address space".into())
                })?;
                let src_pitch = usize::try_from(span.source_pitch).map_err(|_| {
                    Error::Invalid("derive pitched source_pitch exceeds address space".into())
                })?;
                let dst_pitch = usize::try_from(span.destination_pitch).map_err(|_| {
                    Error::Invalid("derive pitched destination_pitch exceeds address space".into())
                })?;
                if rows > 1 && (src_pitch < row_bytes || dst_pitch < row_bytes) {
                    return Err(Error::Invalid(format!(
                        "derive pitched row_bytes {row_bytes} exceeds pitches (src {src_pitch}, dst {dst_pitch})"
                    )));
                }
                let last_row = span.rows - 1;
                let src_span = last_row
                    .checked_mul(span.source_pitch)
                    .and_then(|v| v.checked_add(span.bytes))
                    .and_then(|v| span.source_offset.checked_add(v))
                    .ok_or_else(|| Error::Invalid("derive pitched source overflow".into()))?;
                let dst_span = last_row
                    .checked_mul(span.destination_pitch)
                    .and_then(|v| v.checked_add(span.bytes))
                    .and_then(|v| span.destination_offset.checked_add(v))
                    .ok_or_else(|| Error::Invalid("derive pitched destination overflow".into()))?;
                if src_span > src_len || dst_span > dst_len {
                    return Err(Error::Invalid(format!(
                        "derive pitched span out of bounds (src {src_span}/{src_len}, dst {dst_span}/{dst_len})"
                    )));
                }
                // Submit one native 2D strided CopyOp (executed via `cuMemcpy3DBatchAsync_v2` or
                // `cuMemcpy3DPeerAsync`) instead of unrolling thousands of per-row 1D copies.
                ops.push(platform::runtime::CopyOp::strided(
                    src_device,
                    src_base + span.source_offset,
                    dst_device,
                    dst_base + span.destination_offset,
                    row_bytes,
                    rows,
                    src_pitch,
                    dst_pitch,
                ));
            }
        }

        let op_count = ops.len();
        // SAFETY: `live_keepalives`, `imported_source_storages`, and `dst_mappings` keep every
        // source and destination mapping alive across `submit_ops` and `ticket.wait()`, and every
        // span offset/length was bounds-checked above.
        let ticket = unsafe {
            runtime
                .copy_engine()
                .submit_ops(&ops, platform::runtime::CopyPriority::Background)
        }?;
        ticket.wait()?;
        Ok(op_count)
    })();

    // Synchronously release every writable target mapping and temporary source mapping BEFORE
    // publishing read-only tensors via `Request::Put`.
    let mut unmap_result: Result<()> = Ok(());
    for mapping in dst_mappings.into_iter().flatten() {
        if let Err(error) = mapping.release_mapping()
            && unmap_result.is_ok()
        {
            unmap_result = Err(error);
        }
    }
    for mapping in imported_source_storages.into_values() {
        if let Err(error) = mapping.release_mapping()
            && unmap_result.is_ok()
        {
            unmap_result = Err(error);
        }
    }
    drop(live_keepalives);
    let submitted_ops = copy_outcome?;
    unmap_result?;

    let published_tensors: Vec<TensorRecord> = tensors
        .iter()
        .enumerate()
        .map(|(idx, (_, record))| {
            let mut rec = record.clone();
            rec.storage = idx as u32;
            rec
        })
        .collect();
    let _ = unpublished.take_all();
    if let Err(error) = client.put(
        "publishing locally derived weights",
        all_storage_ids.clone(),
        published_tensors.clone(),
    ) {
        let _ = store.free_storages(all_storage_ids);
        return Err(error);
    }

    tracing::info!(
        tensors = tensors.len(),
        spans = spans.len(),
        ops = submitted_ops,
        bytes = total_allocated_bytes,
        "derived local host weights directly via in-process CopyEngine (0 Transfer Server hops)"
    );
    Ok(Some(total_allocated_bytes))
}

/// Has the epoch of `store`'s rank retain every source of `read` at its location (a get), so the
/// copies read retained bytes, noting each retained key in `retained` as it is retained and
/// returning the fetched descriptors for optional in-process local P2P copy.
///
/// # Errors
///
/// When a get fails, or a source is not retained where the manifest found it.
fn retain_sources(
    store: &WeightStore,
    read: &BTreeMap<Location, BTreeSet<Key>>,
    retained: &mut BTreeSet<Key>,
) -> Result<RetainedSourceBatch> {
    let client = store.client();
    let mut batch = RetainedSourceBatch {
        storages: Vec::new(),
        tensors: HashMap::new(),
    };
    for (at, keys) in read {
        let (found, descriptors) = client.get(
            "retaining the sources of the weights' derivations",
            keys.iter().copied().collect(),
            Mode::Read,
            vec![*at],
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
        if let Location::Device { gpu } = *at {
            let base_idx = batch.storages.len();
            for (record, fd) in found.storages.into_iter().zip(descriptors) {
                batch.storages.push((gpu, record, fd));
            }
            for tensor in found.tensors {
                let storage_idx = base_idx + tensor.storage as usize;
                if storage_idx < batch.storages.len() {
                    batch.tensors.insert(
                        (tensor.key, gpu),
                        (storage_idx, tensor.offset, tensor.bytes),
                    );
                }
            }
        }
    }
    Ok(batch)
}

/// RAII guard that frees any unpublished storage IDs allocated by this rank if an error occurs
/// before `Request::Put` takes ownership of them.
struct UnpublishedStorages {
    client: Arc<super::client::StorageClient>,
    ids: Vec<Option<u64>>,
    extra: Option<u64>,
}

impl UnpublishedStorages {
    fn new(store: &WeightStore, ids: Vec<u64>, extra: Option<u64>) -> Self {
        Self {
            client: Arc::clone(store.client()),
            ids: ids.into_iter().map(Some).collect(),
            extra,
        }
    }

    fn take_all(&mut self) -> Vec<u64> {
        self.ids.iter_mut().filter_map(Option::take).collect()
    }

    fn take_extra(&mut self) -> Option<u64> {
        self.extra.take()
    }
}

impl Drop for UnpublishedStorages {
    fn drop(&mut self) {
        let mut remaining: Vec<u64> = self.ids.iter_mut().filter_map(Option::take).collect();
        if let Some(extra) = self.extra.take() {
            remaining.push(extra);
        }
        if !remaining.is_empty() {
            let client = Arc::clone(&self.client);
            crate::reaper::run(move || {
                let _ = client.call("freeing unpublished weight storages", |client| {
                    client.put(remaining.clone(), Vec::new())
                });
            });
        }
    }
}

/// RAII guard for a rank's pre-allocated `Sharing::Private` reusable wave staging tensor.
/// Releases the device mapping before ending Storage Server retention on normal exit or error.
struct ReusableStaging {
    client: Arc<super::client::StorageClient>,
    key: Key,
    capacity: u64,
    mapping: Option<Arc<super::allocation::Storage>>,
    retained: bool,
}

impl ReusableStaging {
    fn new(
        store: &WeightStore,
        key: Key,
        capacity: u64,
        mapping: Arc<super::allocation::Storage>,
    ) -> Self {
        Self {
            client: Arc::clone(store.client()),
            key,
            capacity,
            mapping: Some(mapping),
            retained: true,
        }
    }

    fn lease(&self) -> Result<platform::Lease> {
        self.mapping
            .as_ref()
            .ok_or_else(|| Error::Invariant("reusable wave staging already unmapped".into()))
            .map(|mapping| mapping.lease())
    }

    fn release(mut self, synchronous_unmap: bool) -> Result<()> {
        let unmapped = if let Some(mapping) = self.mapping.take() {
            if synchronous_unmap {
                mapping.release_mapping()
            } else {
                drop(mapping);
                Ok(())
            }
        } else {
            Ok(())
        };
        let ended = if self.retained {
            self.retained = false;
            self.client.end_retention(
                &BTreeSet::from([self.key]),
                "releasing reusable conversion wave staging",
            )
        } else {
            Ok(())
        };
        unmapped?;
        ended
    }
}

impl Drop for ReusableStaging {
    fn drop(&mut self) {
        drop(self.mapping.take());
        if self.retained {
            self.retained = false;
            let client = Arc::clone(&self.client);
            let key = self.key;
            crate::reaper::run(move || {
                let _ = client.end_retention(
                    &BTreeSet::from([key]),
                    "releasing reusable conversion wave staging on drop",
                );
            });
        }
    }
}

/// Bin-packs a rank's small direct weights (`< granularity`) into `gran`-sized pack storages
/// matching [`WeightStore::pack`]'s alignment so `WeightStore::rebind` stays compatible.
fn plan_small_packs(blob: &SmallBlob, gran: u64) -> Vec<Vec<(usize, u64, u64, u64)>> {
    let align = ops::allocator::ALIGNMENT;
    let mut packs: Vec<Vec<(usize, u64, u64, u64)>> = Vec::new();
    let mut pack_cursors: Vec<u64> = Vec::new();
    for &(target_pos, blob_offset, length) in &blob.entries {
        let placed = pack_cursors
            .iter_mut()
            .enumerate()
            .find_map(|(pack_idx, cursor)| {
                let offset = cursor.next_multiple_of(align);
                (offset + length <= gran).then(|| {
                    *cursor = offset + length;
                    (pack_idx, offset)
                })
            });
        let (pack_idx, pack_offset) = match placed {
            Some(found) => found,
            None => {
                packs.push(Vec::new());
                pack_cursors.push(length);
                (packs.len() - 1, 0)
            }
        };
        packs[pack_idx].push((target_pos, blob_offset, pack_offset, length));
    }
    packs
}

/// Unpacks a rank's temporary contiguous `SmallBlob` into pre-allocated pack storages, publishes
/// all unpacked weights in one `Request::Put`, and releases `blob.key`.
fn finish_small_packs(
    store: &WeightStore,
    blob: &SmallBlob,
    blob_guard: Option<&mut RetainedRecordGuard>,
    targets: &[(&WeightKey, Key, storage::manifest::Storage)],
    packs: &[Vec<(usize, u64, u64, u64)>],
    allocated: Vec<(u64, StorageRecord, OwnedFd)>,
    outcome: &mut Derived,
) -> Result<()> {
    let started = std::time::Instant::now();
    let mut guard =
        UnpublishedStorages::new(store, allocated.iter().map(|(id, ..)| *id).collect(), None);
    let mut mappings = Vec::with_capacity(allocated.len());
    for (_, record, descriptor) in &allocated {
        mappings.push(store.map_writable(descriptor, record.bytes as usize)?);
    }

    let copied = store.with_record(blob.key, |src_lease| {
        if src_lease.bytes() < blob.bytes {
            return Err(Error::Interface(format!(
                "small weight blob ({} bytes) is shorter than expected {} bytes",
                src_lease.bytes(),
                blob.bytes
            )));
        }
        let stream = store.stream();
        let mut issued = platform::Event::recording(stream);
        for (pack_idx, entries) in packs.iter().enumerate() {
            let dst_base = mappings[pack_idx].lease();
            for &(_, blob_offset, pack_offset, length) in entries {
                let dst = dst_base.slice(pack_offset, length)?;
                let src = src_lease.slice(blob_offset, length)?;
                issued.join(platform::copy(&dst, &src, stream)?)?;
            }
        }
        issued.wait()?;
        Ok(())
    })?;
    // `with_record` returned `Ok`, so it either already ended retention of `blob.key` (`Some`) or
    // the server did not retain it (`None`); disarm the outer error-path guard.
    if let Some(record_guard) = blob_guard {
        record_guard.disarm();
    }
    if copied.is_none() {
        return Err(Error::Interface(format!(
            "packed small direct weight blob {} is not retained",
            blob.key.hex()
        )));
    }

    for mapping in mappings {
        mapping.release_mapping()?;
    }

    let mut tensors = Vec::with_capacity(blob.entries.len());
    for (pack_idx, entries) in packs.iter().enumerate() {
        for &(target_pos, _, pack_offset, length) in entries {
            let record_key = targets[target_pos].1;
            let mut tensor = byte_tensor(
                record_key,
                format!("weight-{}", record_key.hex()),
                pack_offset,
                length,
                Sharing::Shared,
            );
            tensor.storage = pack_idx as u32;
            tensors.push(tensor);
        }
    }
    let storage_ids = guard.take_all();
    store.publish_batch(
        "publishing unpacked small direct weights",
        storage_ids,
        tensors,
    )?;

    outcome.derived += blob.entries.len();
    outcome.bytes += blob.bytes;
    store.note_derived(blob.bytes);
    tracing::info!(
        device = %store.device(),
        small_weights = blob.entries.len(),
        packs = packs.len(),
        bytes = blob.bytes,
        unpack_seconds = started.elapsed().as_secs_f64(),
        "unpacked small direct weights into shared pack allocations"
    );
    Ok(())
}

/// Unpacks a rank's temporary contiguous `SmallBlob` of `< granularity` direct weights when the
/// rank has no conversion waves to bundle its pack allocations into.
fn unpack_small_blob(
    store: &WeightStore,
    blob: &SmallBlob,
    blob_guard: Option<&mut RetainedRecordGuard>,
    targets: &[(&WeightKey, Key, storage::manifest::Storage)],
    outcome: &mut Derived,
) -> Result<()> {
    let gran = store.granularity();
    let packs = plan_small_packs(blob, gran);
    let sizes = vec![gran; packs.len()];
    let allocated = store.allocate_batch("allocating packed direct weight storages", &sizes)?;
    finish_small_packs(store, blob, blob_guard, targets, &packs, allocated, outcome)
}

/// What the server holds of the local sources `spans` read, for a refused derivation's error:
/// whether each is listed, read-only, and retained by this rank's epoch.
fn held(store: &WeightStore, spans: &[Span]) -> String {
    let listing = store
        .client()
        .list("listing a refused derivation's sources");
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

/// Computes the exact peak 16-byte-aligned staging byte capacity required by any single wave of
/// `conversions` under `budget`, so reusable wave staging never over-allocates past actual wave
/// demand.
fn exact_wave_staging_capacity(conversions: &[converted::Converted], budget: u64) -> u64 {
    let mut peak = 0_u64;
    let mut idx = 0_usize;
    while idx < conversions.len() {
        let mut used = 0_u64;
        let start = idx;
        while idx < conversions.len() {
            let aligned = conversions[idx].staging.next_multiple_of(16);
            if idx > start && used.saturating_add(aligned) > budget {
                break;
            }
            used = used.saturating_add(aligned);
            idx += 1;
        }
        peak = peak.max(used);
    }
    peak
}

/// Launches gather-run conversions on `stream` for every `(conv_idx, blob_offset)` packed inside
/// `src_lease`, writing into `target_mappings[conv_idx - range_start]`.
#[allow(clippy::too_many_arguments)]
fn launch_packed_conversions(
    converter: &Converter,
    uploaded_runs: &HashMap<usize, DeviceRuns>,
    conversions: &[converted::Converted],
    range_start: usize,
    target_mappings: &[Arc<super::allocation::Storage>],
    src_lease: &platform::Lease,
    packed_items: &[(usize, u64)],
    stream: &platform::Stream,
) -> Result<()> {
    for &(conv_idx, blob_offset) in packed_items {
        let weight = &conversions[conv_idx];
        let dst_base = target_mappings[conv_idx - range_start].lease();
        for part_slice in &weight.slices {
            let src_slice = src_lease.slice(
                blob_offset + part_slice.staging_offset,
                weight.staging - part_slice.staging_offset,
            )?;
            let dst_len = part_slice.matrices * part_slice.runs.output() as u64;
            let dst_slice = dst_base.slice(part_slice.output_offset, dst_len)?;
            let dev_runs = uploaded_runs
                .get(&(Arc::as_ptr(&part_slice.runs) as usize))
                .ok_or_else(|| {
                    Error::Invariant("missing uploaded gather runs for conversion".into())
                })?;
            converter.convert(
                dev_runs,
                (&src_slice, &dst_slice),
                part_slice.matrices,
                stream,
            )?;
        }
    }
    Ok(())
}

/// Converts every weight in `shared.parts[rank].conversions` (and unpacks any bundled `small_blob`)
/// using:
/// 1. One atomic `AllocateBatch` per GPU for any small-direct pack storages, all conversion target
///    storages, one reusable gather-index scratch storage, and (when every conversion source is
///    local) one reusable `Sharing::Private` wave staging storage;
/// 2. One-time upload of deduplicated single-matrix `weights::Runs` tables into the reusable scratch;
/// 3. Pre-Wave-0 negotiation of reusable staging: if any rank fell back to per-wave derivation,
///    ranks holding an unused reusable staging release it synchronously before Wave 0 allocates;
/// 4. Host-coordinated multi-GB waves (`Request::Submit` into reusable staging, or
///    `Request::Derive` fallback with strictly monotonic budget halving on capacity refusal);
/// 5. Async `gather_runs` launches per wave with one stream sync per wave, and one final
///    `Request::Put` publishing all converted target weights together.
#[allow(clippy::too_many_arguments)]
fn convert_host_waves(
    store: &WeightStore,
    here: Location,
    rank: usize,
    shared: &host::Plan,
    small_blob: Option<&SmallBlob>,
    small_blob_guard: Option<&mut RetainedRecordGuard>,
    targets: &[(&WeightKey, Key, storage::manifest::Storage)],
    wave_guard: host::WaveParticipant,
    outcome: &mut Derived,
) -> Result<()> {
    let started = std::time::Instant::now();
    let client = store.client();
    let conversions = &shared.parts[rank].conversions;
    let converter = store.converter().ok_or_else(|| {
        Error::Invariant("a conversion was planned on a store that compiles no kernel".into())
    })?;

    // Deduplicate `Arc<weights::Runs>` by pointer identity across slices and layers and compute
    // 256-byte-aligned offsets in one shared index scratch storage.
    let mut unique_runs: Vec<(usize, &Arc<weights::Runs>, u64)> = Vec::new();
    let mut seen_runs: HashMap<usize, usize> = HashMap::new();
    let mut index_bytes = 0_u64;
    for weight in conversions {
        for slice in &weight.slices {
            let ptr = Arc::as_ptr(&slice.runs) as usize;
            if let std::collections::hash_map::Entry::Vacant(entry) = seen_runs.entry(ptr) {
                let offset = index_bytes.next_multiple_of(256);
                let bytes = Converter::index_bytes(&slice.runs);
                entry.insert(unique_runs.len());
                unique_runs.push((ptr, &slice.runs, offset));
                index_bytes = offset + bytes;
            }
        }
    }
    let index_scratch_bytes = index_bytes.max(256);

    let all_local = shared.parts.iter().all(|part| {
        part.conversions.iter().all(|weight| {
            weight.reads.iter().all(|read| {
                matches!(
                    read.source,
                    Region::Tensor {
                        at: Some(Location::Device { .. }),
                        ..
                    }
                )
            })
        })
    });
    let min_staging = conversions
        .iter()
        .map(|weight| weight.staging.next_multiple_of(16))
        .max()
        .unwrap_or(0);

    let gran = store.granularity();
    let small_packs = small_blob.map(|blob| plan_small_packs(blob, gran));
    let small_pack_count = small_packs.as_ref().map_or(0, Vec::len);

    // Pre-allocate small-direct packs + conversion target storages + gather index scratch +
    // reusable wave staging (when all sources are local) in one atomic `AllocateBatch` RPC.
    let alloc_started = std::time::Instant::now();
    let mut base_sizes: Vec<u64> = Vec::with_capacity(small_pack_count + conversions.len() + 2);
    base_sizes.extend(std::iter::repeat_n(gran, small_pack_count));
    for weight in conversions {
        let length = targets[weight.storage as usize].2.layout.bytes;
        base_sizes.push(length.max(1));
    }
    base_sizes.push(index_scratch_bytes);

    let (mut allocated, reusable_cap) = if all_local && min_staging > 0 {
        let mut try_budget = WAVE_STAGING_BUDGET;
        loop {
            let cap = exact_wave_staging_capacity(conversions, try_budget);
            let mut sizes = base_sizes.clone();
            sizes.push(cap);
            let attempt = store.try_allocate_batch(
                "allocating conversion targets, index scratch, and reusable wave staging",
                &sizes,
            );
            let refusal = match attempt {
                Ok(Ok(batch)) => break (batch, Some(cap)),
                Ok(Err(reason)) => reason,
                Err(error) if is_resource_refusal(&error) => crate::error::report(&error),
                Err(error) => return Err(error),
            };
            let next_budget = (try_budget / 2).max(min_staging);
            if cap > min_staging && next_budget < try_budget {
                tracing::info!(
                    device = %store.device(),
                    previous_cap = cap,
                    next_budget,
                    reason = %refusal,
                    "halving reusable wave staging allocation after capacity refusal"
                );
                try_budget = next_budget;
            } else {
                tracing::info!(
                    device = %store.device(),
                    min_staging,
                    reason = %refusal,
                    "reusable wave staging did not fit alongside targets; falling back to \
                     per-wave derived staging"
                );
                let batch = store.allocate_batch(
                    "allocating conversion target weights and gather index",
                    &base_sizes,
                )?;
                break (batch, None);
            }
        }
    } else {
        let batch = store.allocate_batch(
            "allocating conversion target weights and gather index",
            &base_sizes,
        )?;
        (batch, None)
    };

    let reusable_alloc = reusable_cap.and_then(|cap| allocated.pop().map(|alloc| (alloc, cap)));
    let (index_storage_id, index_record, index_descriptor) = allocated
        .pop()
        .ok_or_else(|| Error::Invariant("batch allocation omitted gather index storage".into()))?;
    let small_allocs: Vec<(u64, StorageRecord, OwnedFd)> =
        allocated.drain(..small_pack_count).collect();
    let mut target_guard = UnpublishedStorages::new(
        store,
        allocated.iter().map(|(id, ..)| *id).collect(),
        Some(index_storage_id),
    );
    let target_allocs: Vec<(StorageRecord, OwnedFd)> = allocated
        .into_iter()
        .map(|(_, record, fd)| (record, fd))
        .collect();

    // Publish and map reusable wave staging once (`Sharing::Private`) before negotiating Wave 0.
    let mut reusable_staging =
        if let Some(((staging_id, staging_record, staging_fd), cap)) = reusable_alloc {
            let mut staging_id_guard = UnpublishedStorages::new(store, vec![staging_id], None);
            let staging_mapping = store.map_writable(&staging_fd, staging_record.bytes as usize)?;
            let gpu = shared.request.target.ranks[rank]
                .gpu
                .ok_or_else(|| Error::Invariant("target rank missing GPU UUID".into()))?;
            let staging_key = temp_key(
                b"hlse/conversion-reusable-staging",
                client.epoch(),
                &gpu,
                &[rank as u64],
            );
            let tensor = byte_tensor(
                staging_key,
                format!("reusable-wave-staging-{}", staging_key.hex()),
                0,
                cap,
                Sharing::Private,
            );
            let ids = staging_id_guard.take_all();
            store.publish_batch(
                "publishing reusable conversion wave staging",
                ids,
                vec![tensor],
            )?;
            Some(ReusableStaging::new(
                store,
                staging_key,
                cap,
                staging_mapping,
            ))
        } else {
            None
        };
    let alloc_seconds = alloc_started.elapsed().as_secs_f64();

    // Unpack any bundled small direct weights now that their pack storages are allocated, freeing
    // `small_blob` before conversion waves start.
    if let (Some(blob), Some(packs)) = (small_blob, small_packs.as_deref()) {
        finish_small_packs(
            store,
            blob,
            small_blob_guard,
            targets,
            packs,
            small_allocs,
            outcome,
        )?;
    }

    // Map the reusable index scratch once and upload every unique `weights::Runs` table once
    // with a single batched stream wait.
    let index_mapping = store.map_writable(&index_descriptor, index_record.bytes as usize)?;
    let mut uploaded_runs: HashMap<usize, DeviceRuns> = HashMap::with_capacity(unique_runs.len());
    {
        let base = index_mapping.lease();
        let mut pending = platform::Event::recording(store.stream());
        for (ptr, runs, offset) in &unique_runs {
            let slice = base.slice(*offset, Converter::index_bytes(runs))?;
            let (device_runs, copy_event) = converter.upload_async(runs, &slice, store.stream())?;
            if let Some(event) = copy_event {
                pending.join(event)?;
            }
            uploaded_runs.insert(*ptr, device_runs);
        }
        pending.wait()?;
    }

    // Negotiate reusable staging across all converting ranks BEFORE Wave 0. If any rank fell back
    // to per-wave derivation, synchronously release unused reusable staging now so Wave 0 never
    // runs with leaked staging VRAM on peer GPUs.
    let reusable_map = shared.waves.negotiate_staging(
        rank,
        reusable_staging
            .as_ref()
            .map(|staging| (staging.key, staging.capacity)),
    )?;
    if reusable_map.is_none()
        && let Some(staging) = reusable_staging.take()
    {
        staging.release(true)?;
    }

    // The designated wave driver retains every local conversion source tensor across all ranks
    // once before Wave 0 and releases copy-only sources once after all waves finish.
    let driver_rank = shared.waves.driver_rank();
    let is_driver = rank == driver_rank;
    let mut retained_sources: BTreeSet<Key> = BTreeSet::new();
    if is_driver {
        let mut all_read: BTreeMap<Location, BTreeSet<Key>> = BTreeMap::new();
        for part in &shared.parts {
            for weight in &part.conversions {
                for source in &weight.reads {
                    if let Region::Tensor { key, at: Some(at) } = source.source {
                        all_read.entry(at).or_default().insert(key);
                    }
                }
            }
        }
        retain_sources(store, &all_read, &mut retained_sources)?;
    }

    let waves_started = std::time::Instant::now();
    // Isolate co-resident weight-conversion kernels inside a dedicated 8-SM background CUDA Green
    // Context (least stream priority, falling back gracefully to a least-priority primary-context
    // stream on older drivers/GPUs) so active serving decode retains full SM priority. Never used
    // for CUDA graph capture.
    let conversion_stream = platform::Stream::with_background_green_context(store.device()).ok();
    let mut converted_bytes = 0_u64;
    let mut wave_count = 0_usize;
    let mut budget = WAVE_STAGING_BUDGET;
    let reusable_mode = reusable_map.is_some();
    let wave_result: Result<()> = (|| {
        let mut cursor = 0_usize;
        let mut wave_seq = 0_usize;
        loop {
            let step = shared.waves.step(rank, wave_seq, cursor, |cursors| {
                if let Some(stagings) = &reusable_map {
                    submit_conversion_wave(store, shared, cursors, stagings)
                } else {
                    derive_conversion_wave(store, shared, cursors, &mut budget)
                }
            })?;
            match step {
                host::WaveStep::AllDone => break,
                host::WaveStep::Run { slice, decision } => {
                    if let Some(slice) = slice {
                        wave_count += 1;

                        // Map this wave's pre-allocated target storages writable.
                        let range = slice.range.clone();
                        let mut target_mappings = Vec::with_capacity(range.len());
                        for idx in range.clone() {
                            let (record, fd) = &target_allocs[idx];
                            target_mappings.push(store.map_writable(fd, record.bytes as usize)?);
                        }

                        if decision.is_reusable() {
                            let staging = reusable_staging.as_ref().ok_or_else(|| {
                                Error::Invariant(
                                    "reusable wave scheduled without rank staging mapping".into(),
                                )
                            })?;
                            let src_lease = staging.lease()?;
                            let stream =
                                conversion_stream.as_ref().unwrap_or_else(|| store.stream());
                            for (_, packed_items) in &slice.stagings {
                                launch_packed_conversions(
                                    converter,
                                    &uploaded_runs,
                                    conversions,
                                    range.start,
                                    &target_mappings,
                                    &src_lease,
                                    packed_items,
                                    stream,
                                )?;
                            }
                            stream.synchronize()?;
                        } else {
                            struct EndLenderOnDrop<'a>(&'a host::WaveDecision, usize, bool);
                            impl Drop for EndLenderOnDrop<'_> {
                                fn drop(&mut self) {
                                    if self.2 {
                                        self.0.end_lender_retention(self.1);
                                    }
                                }
                            }
                            let mut end_lender = EndLenderOnDrop(&decision, rank, !is_driver);

                            if !is_driver {
                                let staging_keys: Vec<Key> =
                                    slice.stagings.iter().map(|(key, _)| *key).collect();
                                if !staging_keys.is_empty() {
                                    let (found, _) = client.get(
                                        "retaining wave conversion staging",
                                        staging_keys.clone(),
                                        Mode::Read,
                                        vec![here],
                                    )?;
                                    if found.tensors.len() != staging_keys.len() {
                                        return Err(Error::Invalid(format!(
                                            "wave {wave_seq} staging published {} of {} records",
                                            found.tensors.len(),
                                            staging_keys.len()
                                        )));
                                    }
                                    client.record_retained(staging_keys);
                                }
                                decision.end_lender_retention(rank);
                                end_lender.2 = false;
                            }

                            // Launch every conversion slice in the wave asynchronously and sync
                            // once per staging blob; `with_record` releases staging synchronously.
                            for (staging_key, packed_items) in &slice.stagings {
                                let ran = store.with_record(*staging_key, |src_lease| {
                                    let stream = conversion_stream
                                        .as_ref()
                                        .unwrap_or_else(|| store.stream());
                                    launch_packed_conversions(
                                        converter,
                                        &uploaded_runs,
                                        conversions,
                                        range.start,
                                        &target_mappings,
                                        src_lease,
                                        packed_items,
                                        stream,
                                    )?;
                                    stream.synchronize()?;
                                    Ok(())
                                })?;
                                if ran.is_none() {
                                    return Err(Error::Interface(format!(
                                        "wave {wave_seq} staging {} is not retained",
                                        staging_key.hex()
                                    )));
                                }
                            }
                        }

                        for mapping in target_mappings {
                            mapping.release_mapping()?;
                        }
                        cursor = range.end;
                    }
                    wave_seq += 1;
                }
            }
        }

        // Publish every converted target weight in one single `Request::Put`.
        let storage_ids = target_guard.take_all();
        let mut all_tensors = Vec::with_capacity(conversions.len());
        for (slot, weight) in conversions.iter().enumerate() {
            let (_, record_key, storage) = &targets[weight.storage as usize];
            let length = storage.layout.bytes;
            let mut tensor = byte_tensor(
                *record_key,
                format!("weight-{}", record_key.hex()),
                0,
                length,
                Sharing::Shared,
            );
            tensor.storage = slot as u32;
            all_tensors.push(tensor);
            converted_bytes += length;
        }
        store.publish_batch(
            "publishing converted rank weights",
            storage_ids,
            all_tensors,
        )?;
        outcome.derived += conversions.len();
        outcome.bytes += converted_bytes;
        store.note_derived(converted_bytes);
        Ok(())
    })();

    // Release reusable wave staging, uploaded index sub-leases, and index scratch before exit.
    let staging_released = match reusable_staging {
        Some(staging) => staging.release(wave_result.is_ok()),
        None => Ok(()),
    };
    drop(uploaded_runs);
    let index_unmapped = match &wave_result {
        Ok(()) => index_mapping.release_mapping(),
        Err(_) => {
            drop(index_mapping);
            Ok(())
        }
    };
    let index_freed = match target_guard.take_extra() {
        Some(id) => store.free_storages(vec![id]),
        None => Ok(()),
    };

    // Release driver's copy-only conversion source retentions even on error.
    let sources_ended = if is_driver && !retained_sources.is_empty() {
        let copy_only: BTreeSet<Key> = retained_sources
            .into_iter()
            .filter(|key| !store.maps(*key))
            .collect();
        client.end_retention(
            &copy_only,
            "releasing the sources of the host's conversion waves",
        )
    } else {
        Ok(())
    };

    wave_result?;
    wave_guard.finish();
    staging_released?;
    index_unmapped?;
    index_freed?;
    sources_ended?;

    let wave_seconds = waves_started.elapsed().as_secs_f64();
    let total_seconds = started.elapsed().as_secs_f64();
    tracing::info!(
        device = %store.device(),
        conversions = conversions.len(),
        unique_run_shapes = unique_runs.len(),
        index_scratch_bytes,
        reusable_staging = reusable_mode,
        green_ctx_sms = conversion_stream
            .as_ref()
            .and_then(platform::Stream::green_context_sms),
        waves = wave_count,
        bytes = converted_bytes,
        alloc_seconds,
        wave_seconds,
        conversion_seconds = total_seconds,
        effective_gbps = if total_seconds > 0.0 {
            converted_bytes as f64 / total_seconds / 1e9
        } else {
            0.0
        },
        "converted the rank's weights in host-coordinated waves"
    );
    Ok(())
}

/// Copies one host-wide conversion wave directly into each participating rank's pre-allocated,
/// already-mapped `Sharing::Private` reusable staging tensor via one `Request::Submit`,
/// avoiding per-wave VMM allocation, export/import, mapping, publication, and release.
fn submit_conversion_wave(
    store: &WeightStore,
    shared: &host::Plan,
    cursors: &BTreeMap<usize, usize>,
    reusable_stagings: &BTreeMap<usize, (Key, u64)>,
) -> Result<Option<host::WaveDecision>> {
    let any_remaining = cursors
        .iter()
        .any(|(&r, &c)| c < shared.parts[r].conversions.len());
    if !any_remaining {
        return Ok(None);
    }

    let mut wave_spans: Vec<Span> = Vec::new();
    let mut slices: BTreeMap<usize, host::WaveRankSlice> = BTreeMap::new();

    for (&r, &start) in cursors {
        let convs = &shared.parts[r].conversions;
        if start >= convs.len() {
            continue;
        }
        let &(staging_key, capacity) = reusable_stagings
            .get(&r)
            .ok_or_else(|| Error::Invariant("missing reusable staging entry for rank".into()))?;
        let gpu = shared.request.target.ranks[r]
            .gpu
            .ok_or_else(|| Error::Invariant("target rank missing GPU UUID".into()))?;
        let here = Location::Device { gpu };

        let mut end = start;
        let mut blob_cursor = 0_u64;
        let mut packed_items: Vec<(usize, u64)> = Vec::new();
        while end < convs.len() {
            let aligned = convs[end].staging.next_multiple_of(16);
            if end > start && blob_cursor.saturating_add(aligned) > capacity {
                break;
            }
            if blob_cursor.saturating_add(aligned) > capacity {
                return Err(Error::Invariant(format!(
                    "conversion {end} staging ({aligned} bytes) exceeds reusable staging capacity \
                     ({capacity} bytes)"
                )));
            }
            let blob_offset = blob_cursor;
            for read in &convs[end].reads {
                wave_spans.push(Span {
                    source: read.source.clone(),
                    source_offset: read.offset,
                    destination: Region::Tensor {
                        key: staging_key,
                        at: Some(here),
                    },
                    destination_offset: blob_offset + read.at,
                    bytes: read.bytes,
                    rows: 1,
                    source_pitch: read.bytes,
                    destination_pitch: read.bytes,
                });
            }
            packed_items.push((end, blob_offset));
            blob_cursor += aligned;
            end += 1;
        }

        slices.insert(
            r,
            host::WaveRankSlice {
                range: start..end,
                stagings: vec![(staging_key, packed_items)],
            },
        );
    }

    store
        .copy_spans(
            "copying host conversion wave into reusable staging",
            wave_spans,
        )
        .map_err(|error| {
            Error::Invalid(format!(
                "copying conversion wave into reusable staging: {}",
                crate::error::report(&error)
            ))
        })?;

    Ok(Some(host::WaveDecision::reusable(slices)))
}

/// Builds and derives one host-wide conversion staging wave covering all converting ranks that
/// still have remaining conversions (`cursors[r] < parts[r].conversions.len()`), packing each
/// GPU's 16-byte-aligned conversions into a single contiguous staging blob and scheduling all
/// spans across GPUs in permutation `Rounds`. Automatically halves `budget` strictly monotonically
/// on quota or resource refusal whenever any rank in the wave holds more than one conversion.
fn derive_conversion_wave(
    store: &WeightStore,
    shared: &host::Plan,
    cursors: &BTreeMap<usize, usize>,
    budget: &mut u64,
) -> Result<Option<host::WaveDecision>> {
    let any_remaining = cursors
        .iter()
        .any(|(&r, &c)| c < shared.parts[r].conversions.len());
    if !any_remaining {
        return Ok(None);
    }

    let client = store.client();
    let epoch = client.epoch();
    let driver_rank = shared.waves.driver_rank();

    loop {
        let mut wave_tensors: Vec<(Location, TensorRecord)> = Vec::new();
        let mut wave_spans: Vec<Span> = Vec::new();
        let mut slices: BTreeMap<usize, host::WaveRankSlice> = BTreeMap::new();
        let mut can_halve = false;

        for (&r, &start) in cursors {
            let convs = &shared.parts[r].conversions;
            if start >= convs.len() {
                continue;
            }
            let gpu = shared.request.target.ranks[r]
                .gpu
                .ok_or_else(|| Error::Invariant("target rank missing GPU UUID".into()))?;
            let here = Location::Device { gpu };

            // Always advance by at least 1 conversion; pack more while total staging <= budget.
            let mut end = start;
            let mut staged = 0_u64;
            while end < convs.len() {
                let next_bytes = convs[end].staging;
                if end > start && staged.saturating_add(next_bytes) > *budget {
                    break;
                }
                staged = staged.saturating_add(next_bytes);
                end += 1;
            }
            if end - start > 1 {
                can_halve = true;
            }

            // Pack all gapless 16-byte-aligned conversions into one contiguous blob per GPU so
            // TransferServer creates/imports one multi-GB staging storage per GPU per wave.
            let mut packed_items: Vec<(usize, u64)> = Vec::new();
            let mut blob_cursor = 0_u64;
            let mut standalone: Vec<usize> = Vec::new();
            for (conv_idx, weight) in convs.iter().enumerate().take(end).skip(start) {
                if weight.staging > 0 && weight.staging.is_multiple_of(16) {
                    packed_items.push((conv_idx, blob_cursor));
                    blob_cursor += weight.staging;
                } else {
                    standalone.push(conv_idx);
                }
            }

            let mut rank_stagings: Vec<(Key, Vec<(usize, u64)>)> = Vec::new();
            if !packed_items.is_empty() {
                let blob_key = temp_key(
                    b"hlse/conversion-wave-staging",
                    epoch,
                    &gpu,
                    &[r as u64, start as u64, end as u64],
                );
                for &(conv_idx, blob_offset) in &packed_items {
                    for read in &convs[conv_idx].reads {
                        wave_spans.push(Span {
                            source: read.source.clone(),
                            source_offset: read.offset,
                            destination: Region::Tensor {
                                key: blob_key,
                                at: Some(here),
                            },
                            destination_offset: blob_offset + read.at,
                            bytes: read.bytes,
                            rows: 1,
                            source_pitch: read.bytes,
                            destination_pitch: read.bytes,
                        });
                    }
                }
                wave_tensors.push((
                    here,
                    byte_tensor(
                        blob_key,
                        format!("wave-staging-{}", blob_key.hex()),
                        0,
                        blob_cursor,
                        Sharing::Shared,
                    ),
                ));
                rank_stagings.push((blob_key, packed_items));
            }

            for conv_idx in standalone {
                let weight = &convs[conv_idx];
                let key = temp_key(
                    b"hlse/conversion-staging",
                    epoch,
                    &gpu,
                    &[r as u64, conv_idx as u64],
                );
                for read in &weight.reads {
                    wave_spans.push(Span {
                        source: read.source.clone(),
                        source_offset: read.offset,
                        destination: Region::Tensor {
                            key,
                            at: Some(here),
                        },
                        destination_offset: read.at,
                        bytes: read.bytes,
                        rows: 1,
                        source_pitch: read.bytes,
                        destination_pitch: read.bytes,
                    });
                }
                wave_tensors.push((
                    here,
                    byte_tensor(
                        key,
                        format!("staging-{}", key.hex()),
                        0,
                        weight.staging,
                        Sharing::Shared,
                    ),
                ));
                rank_stagings.push((key, vec![(conv_idx, 0)]));
            }

            slices.insert(
                r,
                host::WaveRankSlice {
                    range: start..end,
                    stagings: rank_stagings,
                },
            );
        }

        let (ordered_spans, rounds) = storage::manifest::schedule_spans(
            wave_spans,
            &shared.request.links,
            &shared.request.ends,
        );
        let attempt = store.try_derive_within_room(
            "deriving host conversion wave staging",
            wave_tensors.clone(),
            (ordered_spans.clone(), rounds),
        );
        let refusal = match attempt {
            Ok(Ok(_)) => {
                for (at, tensor) in &wave_tensors {
                    client.record_retained_at([tensor.key], *at);
                }
                return Ok(Some(host::WaveDecision::derived(
                    Arc::clone(client),
                    driver_rank,
                    slices,
                )));
            }
            Ok(Err(reason)) => reason,
            Err(error) if is_resource_refusal(&error) => crate::error::report(&error),
            Err(error) => {
                return Err(Error::Invalid(format!(
                    "deriving conversion wave staging ({} tensors): {}; sources: {}",
                    wave_tensors.len(),
                    crate::error::report(&error),
                    held(store, &ordered_spans)
                )));
            }
        };
        let next_budget = *budget / 2;
        if can_halve && next_budget > 0 {
            tracing::info!(
                previous_budget = *budget,
                next_budget,
                reason = %refusal,
                "halving conversion wave staging budget after capacity refusal"
            );
            *budget = next_budget;
        } else {
            return Err(Error::Invalid(format!(
                "deriving conversion wave staging ({} tensors): {}; sources: {}",
                wave_tensors.len(),
                refusal,
                held(store, &ordered_spans)
            )));
        }
    }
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
