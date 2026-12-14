//! The runtime interface of the buffer pool: the requests a scheduler writes into its submission
//! queue and the completions the buffer pool writes into the completion queue ([`crate::queue`]).
//!
//! Pure wire types and hand-written little-endian `encode` / `decode` functions live in
//! [`hlse_core::storage`]; this module re-exports them and supplies the OS monotonic clock,
//! MessagePack class-layout digesting, and transport code conversion.

use crate::{Error, Result};

pub use hlse_core::storage::{
    ADMISSION, Cause, Class, Completion, Context, Demand, GROUPS, Group, GroupId, Groups,
    HostAttachment, Lender, Location, Medium, Open, Opened, OwnerId, Page, REPOINT, Region,
    Registers, Request, RequestId, SEAL, Segments, Stamps, TransportCode, UNDONE, VERSIONS,
    Versions, WireError, number,
};

impl From<WireError> for Error {
    fn from(error: WireError) -> Self {
        Self::Protocol(error.0)
    }
}

/// Authoritative maximum wire byte lengths for [`Completion`] payloads and framed queue records,
/// derived directly from the `hlse_core::storage` wire encoding specification and verified by
/// round-trip encoding parity tests in this module.
pub mod wire {
    /// Fixed byte width of one 256-bit block [`crate::Key`].
    pub const KEY_BYTES: usize = 32;
    /// Fixed byte width of one [`super::Page`] (`arena: u32` + `offset: u64` + `bytes: u64`).
    pub const PAGE_BYTES: usize = 4 + 8 + 8;
    /// Fixed byte width of every wire list length prefix (`u32`).
    pub const LIST_LEN_BYTES: usize = 4;
    /// Maximum encoded byte width of one [`super::Location`] (`Page`: 1-byte tag + 20-byte page;
    /// `Tier`: 1-byte tag + 4-byte tier id).
    pub const MAX_LOCATION_BYTES: usize = 1 + PAGE_BYTES;
    /// Maximum encoded byte width of one [`super::Demand`] (including `copy_of = Some(Page)`):
    /// `owner(8) + context(4) + position(4) + arena(4) + bytes(8) + align(8) + optional(1)
    ///  + copy_of_tag(1) + location(21)`.
    pub const MAX_DEMAND_BYTES: usize = 8 + 4 + 4 + 4 + 8 + 8 + 1 + 1 + MAX_LOCATION_BYTES;
    /// Byte width of the record header preceding every [`super::Completion`] variant's payload
    /// (`request_id: u64` + `variant_tag: u8`).
    pub const RECORD_HEADER_BYTES: usize = 8 + 1;
    /// Byte alignment of every framed record in the queue ring.
    pub const RECORD_ALIGN_BYTES: usize = 8;
    /// Byte width of the ring frame length word (`crate::queue::LENGTH_WORD`).
    pub const FRAME_LENGTH_BYTES: usize = crate::queue::LENGTH_WORD;

    /// Total ring bytes occupied by one completion record carrying `payload_bytes` after the
    /// 9-byte `request_id + tag` header, padded to 8 bytes plus its ring length word, capped at
    /// `ring`.
    pub const fn framed_record_bytes(ring: usize, payload_bytes: usize) -> usize {
        let raw = RECORD_HEADER_BYTES.saturating_add(payload_bytes);
        match raw.checked_next_multiple_of(RECORD_ALIGN_BYTES) {
            Some(padded) => {
                let total = padded.saturating_add(FRAME_LENGTH_BYTES);
                if total < ring { total } else { ring }
            }
            None => ring,
        }
    }

    /// Worst-case payload bytes for status-only completions (`Done` = 0, `Refused { cause }` = 1,
    /// `Committed`/`Duplicate`/`Cloned`/`Loaded`/`Saved`/`Restored`/`Failed` = 0).
    pub const fn max_status_payload() -> usize {
        1
    }

    /// Worst-case payload bytes for `Request::Finish` (`Stored { keys: [] }` = 4 bytes vs status).
    pub const fn max_finish_payload() -> usize {
        LIST_LEN_BYTES
    }

    /// Worst-case payload bytes for `Completion::Attached { slot: u32 }`.
    pub const fn max_attached_payload() -> usize {
        4
    }

    /// Worst-case payload bytes for `Completion::Resized { bytes: u64 }`.
    pub const fn max_resized_payload() -> usize {
        8
    }

    /// Worst-case payload bytes for `Completion::Evicted { keys }` or `Completion::Stored { keys }`.
    pub const fn max_evicted_payload(keys: usize) -> usize {
        LIST_LEN_BYTES.saturating_add(KEY_BYTES.saturating_mul(keys))
    }

    /// Worst-case payload bytes for `Completion::Copy` answering `Request::Store { keys, .. }`:
    /// `group(1) + keys(4 + 32*k) + from(4 + 20*k*p) + to(4 + 20*k*p) + encodings(1 + 64)
    ///  + parts(4 + 8*k)`.
    pub const fn max_store_copy_payload(keys: usize, pages_per_key: usize) -> usize {
        let per_key = KEY_BYTES
            .saturating_add(
                2usize
                    .saturating_mul(PAGE_BYTES)
                    .saturating_mul(pages_per_key),
            )
            .saturating_add(8);
        let fixed = 1 + 4 * LIST_LEN_BYTES + (1 + 2 * KEY_BYTES);
        fixed.saturating_add(per_key.saturating_mul(keys))
    }

    /// Worst-case payload bytes for `Completion::Pinned { blocks, host }`:
    /// `blocks_len(4) + keys * (pages_len(4) + 20 * pages_per_key) + host(4)`.
    pub const fn max_pinned_payload(keys: usize, pages_per_key: usize) -> usize {
        let per_block = LIST_LEN_BYTES.saturating_add(PAGE_BYTES.saturating_mul(pages_per_key));
        LIST_LEN_BYTES
            .saturating_add(per_block.saturating_mul(keys))
            .saturating_add(4)
    }

    /// Worst-case payload bytes for `Completion::Taken { blocks }`:
    /// `blocks_len(4) + blocks * (pages_len(4) + 20 * pages_per_block)`.
    pub const fn max_taken_payload(blocks: usize, pages_per_block: usize) -> usize {
        let per_block = LIST_LEN_BYTES.saturating_add(PAGE_BYTES.saturating_mul(pages_per_block));
        LIST_LEN_BYTES.saturating_add(per_block.saturating_mul(blocks))
    }

    /// Worst-case payload bytes for `Completion::Imported { pages }` or `Replicated { pages }`.
    pub const fn max_imported_payload(total_pages: usize) -> usize {
        LIST_LEN_BYTES.saturating_add(PAGE_BYTES.saturating_mul(total_pages))
    }

    /// Worst-case payload bytes for `Completion::Upcall` (with `arena: Some(u32)`):
    /// `arena(4) + question(8) + migrate(1) + demands(4 + MAX_DEMAND_BYTES * demands)
    ///  + held_tag(1) + (if held_pages > 0 { 4 + 20 * held_pages } else { 0 })`.
    pub const fn max_upcall_payload(demands: usize, held_pages: usize) -> usize {
        let held = if held_pages == 0 {
            1
        } else {
            1 + LIST_LEN_BYTES.saturating_add(PAGE_BYTES.saturating_mul(held_pages))
        };
        (4 + 8 + 1 + LIST_LEN_BYTES)
            .saturating_add(MAX_DEMAND_BYTES.saturating_mul(demands))
            .saturating_add(held)
    }

    /// Encoded payload bytes for one placed block entry `(class: u8, pos: u32, pages)` inside
    /// `Completion::Place`.
    pub const fn placed_block_bytes(pages_per_block: usize) -> usize {
        1 + 4 + LIST_LEN_BYTES.saturating_add(PAGE_BYTES.saturating_mul(pages_per_block))
    }

    /// Fixed header payload bytes of `Completion::Place { owner, through, blocks }` before the
    /// placed block entries.
    pub const PLACE_HEADER_BYTES: usize = 8 + 4 + LIST_LEN_BYTES;

    /// Worst-case payload bytes for `Completion::Shortage { owner: Some(u64), rollback_pages }`:
    /// `opt_owner(1 + 8) + pages(4 + 20 * rollback_pages)`.
    pub const fn max_shortage_payload(rollback_pages: usize) -> usize {
        (1 + 8 + LIST_LEN_BYTES).saturating_add(PAGE_BYTES.saturating_mul(rollback_pages))
    }
}

/// Maps a KV policy [`hlse::kv::Transport`] into its wire [`TransportCode`].
pub const fn transport_code(transport: hlse::kv::Transport) -> TransportCode {
    match transport {
        hlse::kv::Transport::Nixl => TransportCode(0),
        hlse::kv::Transport::Mooncake => TransportCode(1),
    }
}

/// Maps a wire [`TransportCode`] back to its [`hlse::kv::Transport`], returning `None` for
/// unknown codes so decoders refuse corrupt or unsupported values explicitly.
pub const fn transport_from_code(code: TransportCode) -> Option<hlse::kv::Transport> {
    match code.0 {
        0 => Some(hlse::kv::Transport::Nixl),
        1 => Some(hlse::kv::Transport::Mooncake),
        _ => None,
    }
}

/// The clock every instant of this interface is stated in: the host's monotonic clock
/// (`CLOCK_MONOTONIC`), in nanoseconds since an unspecified start the host fixes at boot.
pub fn monotonic_nanos() -> u64 {
    let now = rustix::time::clock_gettime(rustix::time::ClockId::Monotonic);
    let seconds = u64::try_from(now.tv_sec).unwrap_or(0);
    let nanos = u64::try_from(now.tv_nsec).unwrap_or(0);
    seconds.saturating_mul(1_000_000_000).saturating_add(nanos)
}

/// The digests a class states of the layout its blocks are written in: `(tensors, encoding)`.
///
/// # Errors
///
/// A layout the manifest's encoding cannot write.
pub fn encoding(ranks: &[crate::manifest::StorageLayout]) -> Result<([u8; 32], [u8; 32])> {
    let mut tensors: Vec<(&str, &str, u64, &[String])> = ranks
        .iter()
        .flat_map(|rank| &rank.fields)
        .map(|field| {
            let (tensor, dtype) = (field.tensor.as_str(), field.dtype.as_str());
            (tensor, dtype, field.element, &field.logical.dims[..])
        })
        .collect();
    tensors.sort_unstable();
    tensors.dedup();

    let mut named = crate::key::Digest::new(b"hlse-class-tensors");
    for (tensor, dtype, element, dims) in tensors {
        named.text(tensor);
        named.text(dtype);
        named.number(element);
        named.number(dims.len() as u64);
        for dim in dims {
            named.text(dim);
        }
    }

    let encoded = rmp_serde::to_vec(ranks)
        .map_err(|error| Error::Protocol(format!("encoding a class's layout: {error}")))?;
    let mut laid = crate::key::Digest::new(b"hlse-class-encoding");
    laid.bytes(&encoded);

    Ok((named.finish(), laid.finish()))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::Key;

    /// An empty layout that states the window `versions`.
    fn open_of(oldest: u32, newest: Option<u32>) -> Open {
        Open {
            oldest,
            newest,
            epoch: 1,
            trial: false,
            regions: Vec::new(),
            classes: Vec::new(),
            trajectory: 0,
            groups: Vec::new(),
            schedulers: Vec::new(),
        }
    }

    /// A buffer pool opens a session in the newest version both windows hold, and refuses an
    /// `Open` whose window shares none, naming both; an engine reads the agreed version, a pool
    /// of one version stating none.
    #[test]
    fn a_session_opens_in_the_newest_version_both_speak() {
        let pool = Versions::new(12, 13);
        assert_eq!(open_of(12, Some(13)).agree(pool), Ok(13));
        assert_eq!(open_of(13, Some(14)).agree(pool), Ok(13));
        assert_eq!(open_of(12, None).agree(pool), Ok(12));

        let refusal = open_of(14, Some(15)).agree(pool).unwrap_err();
        assert!(refusal.contains("versions 14 to 15"), "{refusal}");
        assert!(refusal.contains("buffer pool 12 to 13"), "{refusal}");

        let opened = |version| Opened {
            regions: Vec::new(),
            segments: Vec::new(),
            limits: Vec::new(),
            registers: Vec::new(),
            session: 0,
            version,
            transports: Vec::new(),
        };
        let offered = Versions::new(12, 13);
        assert_eq!(opened(None).agreed(offered), Ok(12));
        assert_eq!(opened(Some(13)).agreed(offered), Ok(13));
        assert!(opened(Some(14)).agreed(offered).is_err());
    }

    fn key(byte: u8) -> Key {
        Key([byte; 32])
    }

    /// The 128 KiB page at index `at` of arena `arena`.
    fn page(arena: u32, at: u64) -> Page {
        Page {
            arena,
            offset: at << 17,
            bytes: 1 << 17,
        }
    }

    #[test]
    fn every_request_reads_back_as_it_was_written() {
        let after = vec![(GroupId(0), 7), (GroupId(3), u64::MAX)];
        let requests = [
            Request::Attach {
                owner: OwnerId(1),
                group: GroupId(2),
            },
            Request::Detach {
                owner: OwnerId(u64::MAX),
                after: after.clone(),
            },
            Request::Grow {
                group: GroupId(1),
                stamp: 12,
                items: vec![
                    (OwnerId(1), vec![(0, 8192), (1, 8192)]),
                    (OwnerId(2), vec![(0, 64)]),
                ],
            },
            Request::Reply {
                question: 3,
                offsets: vec![Some(0), None],
                moves: vec![(page(0, 4), Location::Tier(1))],
            },
            Request::Moved {
                id: 4,
                ok: true,
                after: after.clone(),
            },
            Request::Instance,
            Request::Owners,
            Request::Admission { open: false },
            Request::Admission { open: true },
            Request::Take {
                owner: OwnerId(1),
                session: 3,
                lent: OwnerId(9),
                class: 2,
                at: 4,
                count: 6,
            },
            Request::Pin {
                owner: OwnerId(1),
                class: 0,
                at: 0,
                keys: vec![key(1), key(2)],
            },
            Request::Release {
                owner: OwnerId(1),
                class: 1,
                at: 2,
                count: 5,
                after: vec![],
            },
            Request::Commit {
                owner: OwnerId(1),
                class: 0,
                at: 4,
                key: key(9),
                tokens: 64,
                after: after.clone(),
            },
            Request::Clone {
                owner: OwnerId(1),
                class: 0,
                at: 4,
                key: key(9),
            },
            Request::Lend {
                owner: OwnerId(1),
                lease: 30_000_000_000,
                after: after.clone(),
            },
            Request::Import {
                owner: OwnerId(2),
                tables: vec![(0, 0, 3), (1, 2, 1)],
                lender: Lender {
                    endpoint: Some("host-b:29800".into()),
                    session: 4,
                    owner: OwnerId(7),
                },
                follow: true,
                transport: transport_code(hlse::kv::Transport::Mooncake),
                trace: 1 << 40,
            },
            Request::Import {
                owner: OwnerId(2),
                tables: Vec::new(),
                lender: Lender {
                    endpoint: None,
                    session: 1,
                    owner: OwnerId(3),
                },
                follow: false,
                transport: transport_code(hlse::kv::Transport::Nixl),
                trace: 0,
            },
            Request::Evict { keys: vec![] },
            Request::Load {
                owner: OwnerId(1),
                class: 0,
                at: 1,
                keys: vec![key(4)],
            },
            Request::Store {
                group: GroupId(0),
                keys: vec![key(5)],
                tier: Medium::Remote,
                reservation: None,
            },
            Request::Save {
                owner: OwnerId(1),
                key: key(6),
                units: 12,
            },
            Request::Restore {
                owner: OwnerId(1),
                key: key(6),
            },
            Request::Finish {
                copy: RequestId(77),
                ok: false,
                after,
            },
            Request::Prefetch {
                group: GroupId(1),
                class: 0,
                units: 0,
                keys: vec![key(7), key(8)],
                deadline: 123_456_789,
            },
            Request::List,
            Request::SetTarget {
                arena: 1,
                bytes: 4096 << 20,
            },
            Request::Replicate {
                owner: OwnerId(3),
                class: 2,
                at: 5,
                from: 7,
                group: GroupId(1),
                after: vec![(GroupId(0), 4), (GroupId(1), 2)],
            },
        ];

        for (index, request) in requests.iter().enumerate() {
            let mut record = Vec::new();
            request.encode(RequestId(index as u64 + 10), &mut record);

            assert_eq!(number(&record), Some(RequestId(index as u64 + 10)));
            assert_eq!(
                Request::decode(&record).unwrap(),
                (RequestId(index as u64 + 10), request.clone())
            );
        }
    }

    #[test]
    fn every_completion_reads_back_as_it_was_written() {
        let completions = [
            Completion::Done,
            Completion::Refused { cause: Cause::Copy },
            Completion::Attached { slot: 5 },
            Completion::Pinned {
                blocks: vec![vec![page(0, 2)], vec![page(0, 4), page(1, 9)]],
                host: 3,
            },
            Completion::Committed,
            Completion::Duplicate,
            Completion::Copy {
                group: GroupId(1),
                keys: vec![key(2)],
                from: vec![page(4, 0)],
                to: vec![page(0, 3)],
                encodings: None,
                parts: vec![],
            },
            Completion::Copy {
                group: GroupId(0),
                keys: vec![key(3)],
                from: vec![page(4, 5)],
                to: vec![page(1, 2)],
                encodings: Some(([5; 32], [6; 32])),
                parts: vec![0b10],
            },
            Completion::Cloned,
            Completion::Loaded,
            Completion::Stored {
                keys: vec![key(3), key(4)],
            },
            Completion::Saved,
            Completion::Restored,
            Completion::Failed,
            Completion::Imported {
                pages: vec![page(0, 5), page(0, 6)],
            },
            Completion::Followed {
                blocks: vec![(0, 2)],
                pages: vec![page(0, 7)],
                done: false,
            },
            Completion::Followed {
                blocks: Vec::new(),
                pages: Vec::new(),
                done: true,
            },
            Completion::Evicted { keys: vec![key(5)] },
            Completion::Prefetched { found: 2 },
            Completion::Listing {
                keys: vec![(
                    key(6),
                    0,
                    64,
                    0b011,
                    0b01 | GroupId(63).bit(),
                    0b10 | GroupId(8).bit(),
                )],
            },
            Completion::Resized { bytes: 100 << 21 },
            Completion::Replicated {
                pages: vec![page(5, 0), page(9, 4)],
            },
            Completion::Upcall {
                question: 9,
                migrate: true,
                arena: None,
                demands: vec![Demand {
                    owner: OwnerId(3),
                    context: 1,
                    position: 64,
                    arena: 0,
                    bytes: 2 << 20,
                    align: 256,
                    optional: false,
                    copy_of: Some(Location::Page(page(2, 1))),
                }],
                held: Some(vec![page(0, 1)]),
            },
            Completion::Upcall {
                question: 10,
                migrate: false,
                arena: Some(7),
                demands: Vec::new(),
                held: None,
            },
            Completion::Place {
                owner: OwnerId(3),
                through: 64,
                blocks: vec![(0, 0, vec![page(0, 3)])],
            },
            Completion::Move {
                id: 2,
                page: page(0, 3),
                to: Location::Page(page(0, 9)),
                after: vec![(GroupId(0), 5)],
            },
            Completion::Repoint {
                id: 3,
                page: page(0, 4),
                to: page(1, 2),
                after: vec![(GroupId(0), 6)],
            },
            Completion::Freed {
                pages: vec![page(0, 3)],
            },
            Completion::Undone {
                pages: vec![page(0, 3)],
            },
            Completion::Shortage {
                owner: Some(OwnerId(3)),
                rollback_pages: vec![page(0, 4)],
            },
            Completion::Returned { owner: OwnerId(3) },
            Completion::Owners {
                runs: vec![(2, OwnerId(5), 0, 0, 12), (2, OwnerId(5), 1, 4, 8)],
            },
            Completion::Owners { runs: Vec::new() },
            Completion::Taken {
                blocks: vec![vec![page(0, 2)], vec![page(0, 4), page(1, 9)]],
            },
            Completion::Taken { blocks: Vec::new() },
        ];

        for completion in &completions {
            let mut record = Vec::new();
            completion.encode(RequestId(42), &mut record);

            assert_eq!(
                Completion::decode(&record).unwrap(),
                (RequestId(42), completion.clone())
            );
        }
    }

    #[test]
    fn a_record_that_is_not_of_this_version_is_an_error() {
        let mut record = Vec::new();
        Request::Evict { keys: vec![key(1)] }.encode(RequestId(1), &mut record);

        // Cut inside a field, extended past the last field, an unknown variant,
        // and a list that states more elements than the record holds.
        assert!(Request::decode(&record[..record.len() - 1]).is_err());
        let mut longer = record.clone();
        longer.push(0);
        assert!(Request::decode(&longer).is_err());
        let mut unknown = record.clone();
        unknown[8] = 200;
        assert!(Request::decode(&unknown).is_err());
        let mut many = record.clone();
        many[9..13].copy_from_slice(&u32::MAX.to_le_bytes());
        assert!(Request::decode(&many).is_err());

        // The number of a record is readable whatever follows it.
        assert_eq!(number(&unknown), Some(RequestId(1)));
        assert_eq!(number(&record[..4]), None);
    }

    /// A rank's layout holding rows `start..start + count` of a `[rows, 4]`
    /// float32 tensor `name`, row-major from byte 0.
    fn rows(name: &str, rows: u64, (start, count): (u64, u64)) -> crate::manifest::StorageLayout {
        use crate::manifest::{Encoding, Field, IndexRange, Logical, Segment};

        let field = Field {
            tensor: name.to_owned(),
            source: String::new(),
            dtype: "float32".into(),
            element: 4,
            offset: 0,
            shape: vec![count, 4],
            strides: vec![4, 1],
            logical: Logical {
                shape: vec![rows, 4],
                dims: vec!["row".into(), "channel".into()],
                units: vec![1, 0],
                segments: vec![
                    vec![Segment {
                        span: IndexRange::range(start, count),
                        local: 0,
                    }],
                    vec![Segment {
                        span: IndexRange::range(0, 4),
                        local: 0,
                    }],
                ],
            },
            encoding: Encoding::Affine,
        };
        crate::manifest::StorageLayout {
            bytes: count * 16,
            fields: vec![field],
        }
    }

    #[test]
    fn two_layouts_of_one_tensor_state_its_tensors_alike_and_their_encodings_apart() {
        let whole = encoding(&[rows("latents", 8, (0, 8))]).unwrap();
        let halves = encoding(&[rows("latents", 8, (0, 4)), rows("latents", 8, (4, 4))]).unwrap();
        let again = encoding(&[rows("latents", 8, (0, 4)), rows("latents", 8, (4, 4))]).unwrap();
        let other = encoding(&[rows("features", 8, (0, 8))]).unwrap();

        // One computation under two parallel configurations: the same tensors, laid out apart.
        assert_eq!(whole.0, halves.0);
        assert_ne!(whole.1, halves.1);
        assert_eq!(halves, again);

        // Another tensor is other tensors, whatever its layout.
        assert_ne!(other.0, whole.0);
        assert_ne!(other.1, whole.1);
    }

    /// Parity test: encodes worst-case instances of every [`Completion`] family handled by the
    /// scheduler's response-queue byte budget and asserts every authoritative `wire::max_*_payload`
    /// and `wire::framed_record_bytes` upper bound covers the exact wire length.
    #[test]
    fn wire_budget_constants_cover_worst_case_encoded_completions() {
        let check = |comp: Completion, max_payload: usize, label: &str| {
            let mut buf = Vec::new();
            comp.encode(RequestId(u64::MAX), &mut buf);
            let max_raw = wire::RECORD_HEADER_BYTES + max_payload;
            assert!(
                buf.len() <= max_raw,
                "{label}: actual encoded length {} exceeded wire budget {max_raw} \
                 (header={} + payload={max_payload})",
                buf.len(),
                wire::RECORD_HEADER_BYTES,
            );
            let padded =
                buf.len().next_multiple_of(wire::RECORD_ALIGN_BYTES) + wire::FRAME_LENGTH_BYTES;
            let framed = wire::framed_record_bytes(usize::MAX, max_payload);
            assert!(
                padded <= framed,
                "{label}: framed ring bytes {padded} exceeded framed_record_bytes {framed}"
            );
        };

        check(
            Completion::Refused {
                cause: Cause::Request,
            },
            wire::max_status_payload(),
            "Refused",
        );
        check(
            Completion::Stored { keys: Vec::new() },
            wire::max_finish_payload(),
            "Finish::Stored([])",
        );
        check(
            Completion::Attached { slot: u32::MAX },
            wire::max_attached_payload(),
            "Attached",
        );
        check(
            Completion::Resized { bytes: u64::MAX },
            wire::max_resized_payload(),
            "Resized",
        );
        check(
            Completion::Evicted {
                keys: vec![key(1), key(2), key(3)],
            },
            wire::max_evicted_payload(3),
            "Evicted(3)",
        );
        check(
            Completion::Copy {
                group: GroupId(0),
                keys: vec![key(1), key(2)],
                from: vec![page(0, 1), page(0, 2), page(0, 3), page(0, 4)],
                to: vec![page(1, 1), page(1, 2), page(1, 3), page(1, 4)],
                encodings: Some(([0xaa; 32], [0xbb; 32])),
                parts: vec![u64::MAX, u64::MAX],
            },
            wire::max_store_copy_payload(2, 2),
            "Copy(2 keys, 2 pages/key, Some(encodings))",
        );
        check(
            Completion::Pinned {
                blocks: vec![vec![page(0, 1), page(0, 2)], vec![page(0, 3), page(0, 4)]],
                host: 2,
            },
            wire::max_pinned_payload(2, 2),
            "Pinned(2 keys, 2 pages/key)",
        );
        check(
            Completion::Taken {
                blocks: vec![vec![page(0, 1), page(0, 2)], vec![page(0, 3), page(0, 4)]],
            },
            wire::max_taken_payload(2, 2),
            "Taken(2 blocks, 2 pages/block)",
        );
        check(
            Completion::Imported {
                pages: vec![page(0, 1), page(0, 2), page(0, 3)],
            },
            wire::max_imported_payload(3),
            "Imported(3 pages)",
        );
        let worst_demand = Demand {
            owner: OwnerId(u64::MAX),
            context: u32::MAX,
            position: u32::MAX,
            arena: u32::MAX,
            bytes: u64::MAX,
            align: u64::MAX,
            optional: true,
            copy_of: Some(Location::Page(page(1, 9))),
        };
        check(
            Completion::Upcall {
                question: u64::MAX,
                migrate: true,
                demands: vec![worst_demand, worst_demand],
                held: None,
                arena: Some(3),
            },
            wire::max_upcall_payload(2, 0),
            "Upcall(2 worst-case demands, arena=Some, held=None)",
        );
        check(
            Completion::Upcall {
                question: u64::MAX,
                migrate: true,
                demands: vec![],
                held: Some(vec![page(0, 1), page(0, 2)]),
                arena: Some(3),
            },
            wire::max_upcall_payload(0, 2),
            "Upcall(0 demands, arena=Some, held=Some(2))",
        );
        check(
            Completion::Place {
                owner: OwnerId(u64::MAX),
                through: u32::MAX,
                blocks: vec![
                    (0, 0, vec![page(0, 1), page(0, 2)]),
                    (1, 1, vec![page(0, 3), page(0, 4)]),
                ],
            },
            wire::PLACE_HEADER_BYTES + 2 * wire::placed_block_bytes(2),
            "Place(2 blocks, 2 pages/block)",
        );
        check(
            Completion::Shortage {
                owner: Some(OwnerId(u64::MAX)),
                rollback_pages: vec![page(0, 1), page(0, 2)],
            },
            wire::max_shortage_payload(2),
            "Shortage(Some(owner), 2 rollback pages)",
        );
    }
}
