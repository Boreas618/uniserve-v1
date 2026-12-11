//! The runtime interface of the buffer pool: the requests a scheduler writes into its submission
//! queue and the completions the buffer pool writes into the completion queue ([`crate::queue`]).
//!
//! Pure wire types and hand-written little-endian `encode` / `decode` functions live in
//! [`hlse_core::storage`]; this module re-exports them and supplies the OS monotonic clock,
//! MessagePack class-layout digesting, and transport code conversion.

use crate::{Error, Result};

pub use hlse_core::storage::{
    ARENA_UPCALL_SINCE, Cause, Class, Completion, Context, Demand, FIXED_SINCE, GROUPS, Group,
    GroupId, Groups, HostAttachment, Lender, Location, Medium, Open, Opened, OwnerId, Page, Region,
    Registers, Request, RequestId, Segments, Stamps, TransportCode, VERSIONS, Versions, WireError,
    number,
};

impl From<WireError> for Error {
    fn from(error: WireError) -> Self {
        Self::Protocol(error.0)
    }
}

/// Maps a KV policy [`hlse::kv::Transport`] into its wire [`TransportCode`].
pub const fn transport_code(transport: hlse::kv::Transport) -> TransportCode {
    match transport {
        hlse::kv::Transport::Nixl => TransportCode(0),
        hlse::kv::Transport::Mooncake => TransportCode(1),
    }
}

/// Maps a wire [`TransportCode`] back to its [`hlse::kv::Transport`].
pub const fn transport_from_code(code: TransportCode) -> hlse::kv::Transport {
    match code.0 {
        0 => hlse::kv::Transport::Nixl,
        _ => hlse::kv::Transport::Mooncake,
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
            Completion::Freed {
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
}
