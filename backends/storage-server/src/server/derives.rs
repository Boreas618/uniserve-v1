//! Derived storage: a worker's read-only tensor on a GPU, filled from read-only tensors of this
//! host its scope and epoch retains, or of another host (`Request::Derive`): a weight of a new
//! parallel configuration resharded from the copies the previous epoch holds, on this host or on
//! the host the deployment moves from.
//!
//! The ledger admits the derivation ([`Input::Derive`]): every source of this host a read-only
//! tensor the worker's epoch retains, the key with no copy at the location, the storage counted
//! on its deployment's quota at once. A source of another host ([`Region::Remote`]) is that
//! host's to check: its server exposes the range for the copy only while it holds the tensor
//! there, read-only, and a copy that finds it gone fails the derivation. This module carries out the ledger's [`Derive`]: the Transfer
//! Server creates the device storage, then copies the request's spans into it as one task, and
//! the task's end goes back to the ledger ([`Derive::done`] once every copy landed,
//! [`Derive::failed`] otherwise). Only then does the key lie in the storage, read-only, retained
//! by the worker's scope and epoch; until then no tensor names the storage, so no process maps
//! partial bytes. A derivation that fails frees its storage and publishes nothing.
//!
//! The worker's request is responded once the derivation ended, and holds its connection
//! meanwhile, as a move does.

use std::collections::{BTreeMap, BTreeSet, VecDeque};
use std::os::fd::OwnedFd;

use ::storage::protocol::{
    Allocation, ErrorKind, Event, FabricHandle, Location, Priority, Region, Response,
    STAGING_BYTES, Span, StorageRecord, TaskStatus, TensorRecord,
};
use hlse_core::device_storage::{Derive, Done, Refusal, TensorId};

use super::ledger::{Answer, Backing, Input, Meta, refused};
use super::{Handling, Server, invalid};
use crate::ClientId;

/// Maximum aligned remote bytes exposed in one wave of a derivation: an eighth of
/// [`STAGING_BYTES`] (64 MiB, half of a peer staging chunk). Bounding every wave here guarantees
/// that large weights (hundreds of MiB or multi-GiB) never force a peer's staging to allocate
/// chunks larger than `STAGING_BYTES / 4`, and that up to four concurrent ranks on a target host
/// (TP4) stay strictly within the peer's `STAGING_BYTES` quota headroom even under worst-case
/// chunk fragmentation.
const REMOTE_WAVE_BYTES: u64 = STAGING_BYTES / 8;

/// Page alignment of each exposed range inside a peer's staging (`transfer::staging::ALIGNMENT`).
const STAGING_ALIGNMENT: u64 = 4096;

/// The derivations under way.
#[derive(Default)]
pub(crate) struct Derives {
    /// The tag the next derivation's input states, which its output repeats.
    next: u64,
    /// Each derivation under way by its tag.
    active: BTreeMap<u64, Deriving>,
    /// Target device allocations awaiting the Transfer Server, by the storage number.
    allocating: BTreeMap<u64, (u64, Derive)>,
}

/// A derivation under way: the worker waiting for it, and what its copies need.
struct Deriving {
    client: ClientId,
    request: u64,
    deployment: String,
    /// The derived tensor's region at its location, which every span's destination names.
    target: Region,
    spans: Vec<Span>,
    /// Remaining copy waves to submit into the derived storage after the current wave completes.
    remaining: VecDeque<Vec<Span>>,
    /// The ledger's output, answered once every wave's copies ended.
    derive: Option<Derive>,
    /// The storage's size as the Transfer Server made it, once it did.
    observed: Option<u64>,
}

impl Derives {
    /// Whether no derivation is under way.
    pub(super) fn is_empty(&self) -> bool {
        self.active.is_empty() && self.allocating.is_empty()
    }

    /// Whether a derivation awaits the Transfer Server's allocation of `storage`.
    pub(super) fn has_allocating(&self, storage: u64) -> bool {
        self.allocating.contains_key(&storage)
    }
}

impl Server {
    /// A worker's [`Request::Derive`] of `tensor` at `location` from `spans`, request `request`
    /// of client `id` of `deployment`: refused at once, or responded once its copies ended.
    ///
    /// [`Request::Derive`]: ::storage::protocol::Request::Derive
    pub(super) fn begin_derive(
        &mut self,
        (id, request): (ClientId, u64),
        deployment: &str,
        location: Location,
        tensor: &TensorRecord,
        spans: &[Span],
    ) -> Result<Handling, (ErrorKind, String)> {
        let what = format!("deriving {}", tensor.name);
        let Location::Device { gpu } = location else {
            return Err(invalid(&format!("{what}: a derived tensor lies on a GPU")));
        };
        if spans.is_empty() {
            return Err(invalid(&format!(
                "{what}: a derivation copies at least one span"
            )));
        }
        if self.transfers.client.is_none() {
            if self.transfers.starting() {
                return Ok(Handling::Wait);
            }
            return Err(super::transfers::unavailable());
        }
        let target = Region::Tensor {
            key: tensor.key,
            at: Some(location),
        };
        // The sources of this host, each a tensor at a location the span states: the ledger
        // admits the derivation only when the worker's epoch retains every one, read-only. A
        // source of another host is a tensor there, which that host's server checks as it
        // exposes the range to this host's Transfer Server.
        let mut sources: BTreeSet<TensorId> = BTreeSet::new();
        for span in spans {
            if span.destination != target {
                return Err(invalid(&format!(
                    "{what}: a span writes the derived tensor alone"
                )));
            }
            match &span.source {
                Region::Tensor { key, at: Some(at) } => {
                    sources.insert((*key, self.names.location_id(*at)?));
                }
                Region::Remote { region, .. } if matches!(**region, Region::Tensor { .. }) => {}
                _ => {
                    return Err(invalid(&format!(
                        "{what}: a span reads a tensor of this host at a stated location, or a \
                         tensor of another host"
                    )));
                }
            }
        }
        let location_id = self.names.location_id(location)?;
        let tag = self.derives.next;
        self.derives.next += 1;
        let input = Input::Derive {
            proc_id: id,
            key: tensor.key,
            location: location_id,
            bytes: tensor.bytes,
            sources: sources.into_iter().collect(),
            meta: Meta::of(tensor).encode(),
            tag,
        };
        let derive = match self.take(input) {
            Answer::Derive(derive) => derive,
            Answer::Refused(Refusal::QuotaExceeded) => {
                let deployment = self.deployment_of_proc(id);
                return Err(self.quota_refusal(&deployment, location_id, &what));
            }
            Answer::Refused(Refusal::DeviceExceeded) => {
                return Err(self.device_refusal(location_id, &what));
            }
            Answer::Refused(reason) => return Err(refused(reason, &what)),
            _ => return Err(invalid(&format!("{what}: the ledger answered nothing"))),
        };
        let Some(transfer_server) = self.transfers.client else {
            self.report(derive.failed());
            if self.transfers.starting() {
                return Ok(Handling::Wait);
            }
            return Err(super::transfers::unavailable());
        };
        if let Err(refusal) = self.check_transfer_context_quota(id, gpu, location_id) {
            self.report(derive.failed());
            return Err(refusal);
        }
        self.derives.active.insert(
            tag,
            Deriving {
                client: id,
                request,
                deployment: deployment.to_owned(),
                target,
                spans: spans.to_vec(),
                remaining: VecDeque::new(),
                derive: None,
                observed: None,
            },
        );
        self.events.push((
            transfer_server,
            Event::Allocate {
                request: derive.storage(),
                gpu,
                bytes: derive.bytes(),
            },
            Vec::new(),
        ));
        self.derives
            .allocating
            .insert(derive.storage(), (tag, derive));
        Ok(Handling::Held)
    }

    /// The Transfer Server created the storage of a pending derivation `storage` (`descriptor`,
    /// `bytes` long as it made it, exporting `fabric`), or `failure` says why it did not. The
    /// storage is held before its copies start, so its release releases the creating handle of
    /// its fabric handle too; the copies then run as one task.
    pub(super) fn derive_allocated(
        &mut self,
        storage: u64,
        (bytes, fabric): (u64, Option<FabricHandle>),
        failure: Option<&str>,
        descriptor: Option<OwnedFd>,
    ) {
        let Some((tag, derive)) = self.derives.allocating.remove(&storage) else {
            if fabric.is_some() {
                self.storage_released(storage);
            }
            return;
        };
        let gpu = self.names.gpu(derive.location());
        let (descriptor, gpu) = match (failure, descriptor, gpu) {
            (None, Some(descriptor), Some(gpu)) => (descriptor, gpu),
            (failure, _, _) => {
                // Storage the Transfer Server created that the server does not retain.
                if fabric.is_some() {
                    self.storage_released(storage);
                }
                let reason = failure.unwrap_or("the device storage came without its descriptor");
                self.end_derive(tag, derive, None, Some(format!("device storage: {reason}")));
                return;
            }
        };
        let record = StorageRecord {
            location: Location::Device { gpu },
            bytes,
            segment: None,
            fabric,
        };
        self.back(storage, Backing { record, descriptor });
        let Some(deriving) = self.derives.active.get_mut(&tag) else {
            self.end_derive(tag, derive, None, Some("the derivation ended".to_owned()));
            return;
        };
        let deployment = deriving.deployment.clone();
        let target = deriving.target.clone();
        let spans = std::mem::take(&mut deriving.spans);
        let mut waves = VecDeque::from(remote_waves(&spans, REMOTE_WAVE_BYTES));
        let first = waves.pop_front().unwrap_or_default();
        let wave_count = waves.len() + 1;
        match self.submit_for(
            super::transfers::Owner::Derive { number: tag },
            &deployment,
            &first,
            Priority::Background,
            None,
            Some((&target, storage)),
        ) {
            Ok(task) => {
                tracing::info!(
                    task,
                    storage,
                    bytes,
                    waves = wave_count,
                    "deriving a tensor"
                );
                if let Some(deriving) = self.derives.active.get_mut(&tag) {
                    deriving.remaining = waves;
                    deriving.derive = Some(derive);
                    deriving.observed = Some(bytes);
                }
            }
            Err((_, message)) => self.end_derive(tag, derive, None, Some(message)),
        }
    }

    /// The Transfer Server ended: every pending derivation storage allocation fails.
    pub(super) fn fail_derive_allocations(&mut self) {
        let requests: Vec<u64> = self.derives.allocating.keys().copied().collect();
        for request in requests {
            self.derive_allocated(request, (0, None), Some("the Transfer Server ended"), None);
        }
    }

    /// The Transfer Server's task of derivation `tag` ended as `end`.
    pub(super) fn derived(&mut self, tag: u64, end: &TaskStatus) {
        let Some(deriving) = self.derives.active.get_mut(&tag) else {
            return;
        };
        let (Some(derive), observed) = (deriving.derive.take(), deriving.observed) else {
            return;
        };
        let failure = match end {
            TaskStatus::Complete => None,
            TaskStatus::Cancelled => Some("the copy was cancelled".to_owned()),
            TaskStatus::Failed { message, .. } | TaskStatus::Lost { message } => {
                Some(message.clone())
            }
        };
        if failure.is_none()
            && let Some(next_wave) = deriving.remaining.pop_front()
        {
            if !self.clients.contains_key(&deriving.client) {
                self.end_derive(
                    tag,
                    derive,
                    observed,
                    Some("the worker disconnected during derivation".to_owned()),
                );
                return;
            }
            let deployment = deriving.deployment.clone();
            let target = deriving.target.clone();
            let storage = derive.storage();
            match self.submit_for(
                super::transfers::Owner::Derive { number: tag },
                &deployment,
                &next_wave,
                Priority::Background,
                None,
                Some((&target, storage)),
            ) {
                Ok(task) => {
                    tracing::debug!(task, storage, "deriving a tensor's next remote wave");
                    if let Some(deriving) = self.derives.active.get_mut(&tag) {
                        deriving.derive = Some(derive);
                    }
                    return;
                }
                Err((_, message)) => {
                    self.end_derive(tag, derive, observed, Some(message));
                    return;
                }
            }
        }
        self.end_derive(tag, derive, observed, failure);
    }

    /// Derivation `tag` ended: every copy landed in its storage, `observed` long as its creator
    /// made it, unless `failure` says why not. The ledger takes the end: the key lies in the
    /// storage, or the storage is freed (the worker left, or its epoch stopped retaining a
    /// source, in between). The worker's request is responded.
    fn end_derive(
        &mut self,
        tag: u64,
        derive: Derive,
        observed: Option<u64>,
        failure: Option<String>,
    ) {
        let storage = derive.storage();
        let input = match (observed, &failure) {
            (Some(observed), None) => derive.done(observed),
            _ => derive.failed(),
        };
        let answer = self.take(input);
        let freeing = self
            .transfers
            .freeing
            .as_mut()
            .map(std::mem::take)
            .unwrap_or_default();
        let Some(deriving) = self.derives.active.remove(&tag) else {
            return;
        };
        let reply = match (answer, failure) {
            (Answer::Done(Done::Derived { .. }), None) => {
                // The Transfer Server mapped the storage for writing: it unmaps it now, and a
                // later task maps it as the read-only tensor it holds.
                self.allocation_released(Allocation::Storage { storage });
                Response::Derived {
                    bytes: observed.unwrap_or_default(),
                }
            }
            (_, Some(failure)) => {
                tracing::warn!(failure, "a derivation failed");
                Response::Error {
                    kind: ErrorKind::Resource,
                    message: format!("deriving the tensor failed: {failure}"),
                }
            }
            (Answer::Refused(reason), None) => {
                let (kind, message) = refused(reason, "the ledger refused the derivation's end");
                Response::Error { kind, message }
            }
            (_, None) => Response::Error {
                kind: ErrorKind::Invalid,
                message: "the ledger answered nothing to the derivation's end".to_owned(),
            },
        };
        // A failed derivation's storage leaves its GPU once the Transfer Server released its
        // creating handle, which the response waits for.
        self.respond_once_released(
            (deriving.client, deriving.request),
            (reply, Vec::new()),
            freeing,
        );
    }
}

/// Splits `spans` whose sources lie on another host ([`Region::Remote`]) and packs them into
/// sequential waves each exposing at most `wave_bytes` aligned bytes, so no derivation exceeds a
/// peer host's staging chunk bound even for multi-hundred-MiB or multi-GiB weights.
///
/// Local spans and small remote spans stay in a single wave. Malformed spans (zero length,
/// invalid pitch, or overflowing offsets) pass through unsplit so `submit_for` rejects them with
/// its standard validation errors.
fn remote_waves(spans: &[Span], wave_bytes: u64) -> Vec<Vec<Span>> {
    let limit = wave_bytes.max(STAGING_ALIGNMENT);
    let mut waves: Vec<Vec<Span>> = Vec::new();
    let mut current: Vec<Span> = Vec::new();
    let mut current_remote: u64 = 0;

    for span in spans {
        if !matches!(span.source, Region::Remote { .. }) {
            current.push(span.clone());
            continue;
        }
        for piece in split_remote_span(span, limit) {
            let footprint = remote_footprint(&piece);
            if !current.is_empty() && current_remote.saturating_add(footprint) > limit {
                waves.push(std::mem::take(&mut current));
                current_remote = 0;
            }
            current_remote = current_remote.saturating_add(footprint);
            current.push(piece);
        }
    }
    if !current.is_empty() || waves.is_empty() {
        waves.push(current);
    }
    waves
}

/// The contiguous remote byte extent a valid `span` exposes on its source host, or `None` when
/// the span is malformed or overflows.
fn remote_extent(span: &Span) -> Option<u64> {
    if span.bytes == 0 || span.rows == 0 {
        return None;
    }
    if span.rows > 1 && (span.source_pitch < span.bytes || span.destination_pitch < span.bytes) {
        return None;
    }
    (span.rows - 1)
        .checked_mul(span.source_pitch)
        .and_then(|start| start.checked_add(span.bytes))
}

/// The page-aligned staging footprint of `span` on the source host (`0` for malformed spans).
fn remote_footprint(span: &Span) -> u64 {
    remote_extent(span)
        .and_then(|extent| extent.checked_next_multiple_of(STAGING_ALIGNMENT))
        .unwrap_or(0)
}

/// Splits one remote `span` into sub-spans whose individual remote extents each fit within
/// `wave_bytes`, preserving exact source and destination byte mappings for both 1D and 2D
/// pitched transfers.
fn split_remote_span(span: &Span, wave_bytes: u64) -> Vec<Span> {
    let Some(extent) = remote_extent(span) else {
        return vec![span.clone()];
    };
    let Some(dst_extent) = (span.rows - 1)
        .checked_mul(span.destination_pitch)
        .and_then(|start| start.checked_add(span.bytes))
    else {
        return vec![span.clone()];
    };
    if span.source_offset.checked_add(extent).is_none()
        || span.destination_offset.checked_add(dst_extent).is_none()
    {
        return vec![span.clone()];
    }
    if extent <= wave_bytes {
        return vec![span.clone()];
    }

    let mut pieces = Vec::new();
    if span.bytes > wave_bytes {
        // Each row is wider than one wave: split every row into 1D strips of at most `wave_bytes`.
        for row in 0..span.rows {
            let row_src = span.source_offset + row * span.source_pitch;
            let row_dst = span.destination_offset + row * span.destination_pitch;
            let mut done = 0_u64;
            while done < span.bytes {
                let take = (span.bytes - done).min(wave_bytes);
                pieces.push(Span {
                    source: span.source.clone(),
                    source_offset: row_src + done,
                    destination: span.destination.clone(),
                    destination_offset: row_dst + done,
                    bytes: take,
                    rows: 1,
                    source_pitch: take,
                    destination_pitch: take,
                });
                done += take;
            }
        }
        return pieces;
    }

    // Multiple rows whose combined extent exceeds one wave: split along rows so each piece's
    // `(take - 1) * source_pitch + bytes <= wave_bytes`.
    let chunk_rows = (wave_bytes - span.bytes)
        .checked_div(span.source_pitch)
        .map_or(span.rows, |extra| extra + 1);
    let mut done = 0_u64;
    while done < span.rows {
        let take = (span.rows - done).min(chunk_rows);
        let (source_pitch, destination_pitch) = if take == 1 {
            (span.bytes, span.bytes)
        } else {
            (span.source_pitch, span.destination_pitch)
        };
        pieces.push(Span {
            source: span.source.clone(),
            source_offset: span.source_offset + done * span.source_pitch,
            destination: span.destination.clone(),
            destination_offset: span.destination_offset + done * span.destination_pitch,
            bytes: span.bytes,
            rows: take,
            source_pitch,
            destination_pitch,
        });
        done += take;
    }
    pieces
}

#[cfg(test)]
mod tests {
    use super::*;
    use ::storage::Key;

    fn remote_region() -> Region {
        Region::Remote {
            endpoint: "10.0.0.1:41001".to_owned(),
            region: Box::new(Region::Tensor {
                key: Key([1; 32]),
                at: Some(Location::Device { gpu: [2; 16] }),
            }),
            transport: hlse::kv::Transport::Nixl,
        }
    }

    fn local_region() -> Region {
        Region::Tensor {
            key: Key([3; 32]),
            at: Some(Location::Device { gpu: [4; 16] }),
        }
    }

    fn target_region() -> Region {
        Region::Tensor {
            key: Key([5; 32]),
            at: Some(Location::Device { gpu: [6; 16] }),
        }
    }

    /// Replays `waves` by copying bytes from `src` into `dst` so every test checks exact
    /// byte-for-byte reconstruction alongside the wave footprint bound.
    fn replay_waves(waves: &[Vec<Span>], src: &[u8], dst: &mut [u8], wave_bytes: u64) {
        for wave in waves {
            let remote_bytes: u64 = wave
                .iter()
                .filter(|span| matches!(span.source, Region::Remote { .. }))
                .map(remote_footprint)
                .sum();
            assert!(
                remote_bytes <= wave_bytes,
                "wave remote footprint {remote_bytes} exceeded {wave_bytes}"
            );
            for span in wave {
                for row in 0..span.rows {
                    let s = usize::try_from(span.source_offset + row * span.source_pitch).unwrap();
                    let d = usize::try_from(span.destination_offset + row * span.destination_pitch)
                        .unwrap();
                    let n = usize::try_from(span.bytes).unwrap();
                    dst[d..d + n].copy_from_slice(&src[s..s + n]);
                }
            }
        }
    }

    #[test]
    fn large_1d_and_2d_remote_spans_split_into_bounded_waves_and_reconstruct_exact_bytes() {
        let wave_bytes = 3 * STAGING_ALIGNMENT; // 12 KiB
        // 1D remote span larger than 2.5 waves (30 KiB + 37 bytes).
        let len_1d = 30 * 1024 + 37;
        let src_1d: Vec<u8> = (0..len_1d + 128).map(|i| (i * 31 + 7) as u8).collect();
        let span_1d = Span {
            source: remote_region(),
            source_offset: 64,
            destination: target_region(),
            destination_offset: 16,
            bytes: len_1d as u64,
            rows: 1,
            source_pitch: len_1d as u64,
            destination_pitch: len_1d as u64,
        };
        let waves_1d = remote_waves(&[span_1d], wave_bytes);
        assert_eq!(waves_1d.len(), 3);
        let mut dst_1d = vec![0_u8; len_1d + 64];
        replay_waves(&waves_1d, &src_1d, &mut dst_1d, wave_bytes);
        assert_eq!(&dst_1d[16..16 + len_1d], &src_1d[64..64 + len_1d]);

        // 2D pitched remote span (8 rows, row width 3000, source pitch 5000 -> extent 38000 > 12 KiB).
        let rows = 8_usize;
        let row_bytes = 3000_usize;
        let src_pitch = 5000_usize;
        let dst_pitch = 3500_usize;
        let src_2d: Vec<u8> = (0..rows * src_pitch + 128)
            .map(|i| (i * 17 + 3) as u8)
            .collect();
        let span_2d = Span {
            source: remote_region(),
            source_offset: 32,
            destination: target_region(),
            destination_offset: 24,
            bytes: row_bytes as u64,
            rows: rows as u64,
            source_pitch: src_pitch as u64,
            destination_pitch: dst_pitch as u64,
        };
        let waves_2d = remote_waves(&[span_2d], wave_bytes);
        assert!(waves_2d.len() > 1);
        let mut dst_2d = vec![0_u8; rows * dst_pitch + 64];
        replay_waves(&waves_2d, &src_2d, &mut dst_2d, wave_bytes);
        for row in 0..rows {
            let s = 32 + row * src_pitch;
            let d = 24 + row * dst_pitch;
            assert_eq!(&dst_2d[d..d + row_bytes], &src_2d[s..s + row_bytes]);
        }

        // Wide-stride 2D remote span (source pitch > wave_bytes) splits into 1-row pieces.
        let wide_stride = Span {
            source: remote_region(),
            source_offset: 0,
            destination: target_region(),
            destination_offset: 0,
            bytes: 1024,
            rows: 3,
            source_pitch: wave_bytes + 4096,
            destination_pitch: 1024,
        };
        let src_wide: Vec<u8> = (0..(3 * (wave_bytes + 4096)) as usize)
            .map(|i| (i % 251) as u8)
            .collect();
        let waves_wide = remote_waves(&[wide_stride], wave_bytes);
        assert_eq!(waves_wide.len(), 1);
        assert_eq!(waves_wide[0].len(), 3);
        let mut dst_wide = vec![0_u8; 3 * 1024];
        replay_waves(&waves_wide, &src_wide, &mut dst_wide, wave_bytes);
        for row in 0..3 {
            let s = row * (wave_bytes + 4096) as usize;
            let d = row * 1024;
            assert_eq!(&dst_wide[d..d + 1024], &src_wide[s..s + 1024]);
        }
    }

    #[test]
    fn local_and_small_remote_spans_stay_in_one_wave() {
        let local = Span {
            source: local_region(),
            source_offset: 0,
            destination: target_region(),
            destination_offset: 0,
            bytes: REMOTE_WAVE_BYTES * 4,
            rows: 1,
            source_pitch: REMOTE_WAVE_BYTES * 4,
            destination_pitch: REMOTE_WAVE_BYTES * 4,
        };
        let small_remote = Span {
            source: remote_region(),
            source_offset: 0,
            destination: target_region(),
            destination_offset: 0,
            bytes: 8192,
            rows: 1,
            source_pitch: 8192,
            destination_pitch: 8192,
        };
        let waves = remote_waves(&[local, small_remote], REMOTE_WAVE_BYTES);
        assert_eq!(waves.len(), 1);
        assert_eq!(waves[0].len(), 2);
    }
}
