//! Storage-server adapter over [`hlse_core::buffer_pool`].
//!
//! The pure `BufferPool` state machine lives in `hlse-core`. This
//! module re-exports it, supplies [`limits`] from [`storage::ServerSettings`], records traces to
//! disk ([`trace`]), and adapts the verification CLI (`replay`, `plane`, `enumeration`) onto
//! the shared `hlse_core::harness`.

pub(crate) mod serde_image {
    use hlse_core::buffer_pool::{BufferPool, Output, Snapshot};
    use serde::de::Error as _;
    use serde::{Deserialize, Deserializer};

    /// Owned wrapper deserializing a [`BufferPool`] via its [`Snapshot`], with the tokens of the
    /// questions and moves its ledgers have open, which the backend that made the snapshot held
    /// ([`BufferPool::resume`]).
    pub(crate) struct PoolOwned(pub(crate) BufferPool, pub(crate) Vec<Output>);

    impl<'de> Deserialize<'de> for PoolOwned {
        fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
            let snapshot = Snapshot::deserialize(deserializer)?;
            BufferPool::resume(snapshot)
                .map(|(pool, outstanding)| PoolOwned(pool, outstanding))
                .map_err(D::Error::custom)
        }
    }

    /// Encodes `pool` into a MessagePack image of format `format`, one of
    /// [`hlse_core::buffer_pool::FORMATS`] ([`Snapshot::express`]): `Ok(None)` while the pool is
    /// in a state that format cannot state, which a later state of the pool can.
    ///
    /// # Errors
    ///
    /// Fails when the pool has no snapshot ([`BufferPool::snapshot`]) or it cannot be encoded.
    pub(crate) fn to_vec(pool: &BufferPool, format: u32) -> Result<Option<Vec<u8>>, String> {
        let mut snapshot = pool.snapshot_in(format)?;
        if snapshot.express(format).is_err() {
            return Ok(None);
        }
        rmp_serde::to_vec(&snapshot)
            .map(Some)
            .map_err(|error| error.to_string())
    }

    /// Encodes `pool` into a MessagePack image of this build's newest format, which states every
    /// state of a pool: the image a trace or an enumeration of this build reads back.
    ///
    /// # Errors
    ///
    /// Fails as [`to_vec`] does.
    pub(crate) fn to_newest(pool: &BufferPool) -> Result<Vec<u8>, String> {
        to_vec(pool, hlse_core::buffer_pool::FORMATS.newest())?
            .ok_or_else(|| "the newest image format states every pool".to_owned())
    }

    /// Decodes a [`BufferPool`] from a MessagePack image byte slice, with the tokens of the
    /// questions and moves its ledgers have open ([`PoolOwned`]).
    pub(crate) fn from_slice(
        bytes: &[u8],
    ) -> Result<(BufferPool, Vec<Output>), rmp_serde::decode::Error> {
        rmp_serde::from_slice::<PoolOwned>(bytes)
            .map(|PoolOwned(pool, outstanding)| (pool, outstanding))
    }
}
#[cfg(feature = "verification")]
pub mod enumeration;
pub(crate) mod log;
pub(crate) mod outstanding;
#[cfg(feature = "verification")]
pub mod plane;
#[cfg(feature = "verification")]
pub mod replay;
pub mod trace;

use std::time::Duration;

use storage::ServerSettings;

pub use hlse_core::Machine;
pub use hlse_core::buffer_pool::{
    Allocate, BufferPool, Class, ClientId, FORMATS, ImportWork, Input, LentBlocks, Memories,
    Migrate, Move, NamedPage, Output, QueueId, Reserved, Revoke, SpanEvent, Validity,
};

/// A run of units by the name of its region, its first unit and its count: how the ranks of this
/// host and of another place a region's memory (`storage::transfer::UnitRun`), and how a span of
/// the Transfer Server addresses it once a page is counted in its units.
pub type NamedRun = (String, u32, u32);

/// How long a transfer and a put to the remote store may take under `settings`, in nanoseconds.
pub fn limits(settings: &ServerSettings) -> (u64, u64) {
    let nanoseconds = |deadline: Duration| u64::try_from(deadline.as_nanos()).unwrap_or(u64::MAX);
    (
        nanoseconds(settings.transfer_deadline()),
        nanoseconds(settings.put_deadline()),
    )
}

#[cfg(test)]
mod image_tests {
    use super::*;
    use hlse_core::Machine;
    use storage::runtime::{
        Completion, Context, GroupId, Lender, Medium, Open, OwnerId, Region, Request, RequestId,
        TransportCode, VERSIONS,
    };

    /// A pool with one session admitted as an engine opens it: two groups on memories of their
    /// own, on one scheduler, whose KV class is paged in the arena region `units` of four units
    /// of 64 bytes, with host copies in `host`; and a class of latents in `latents`.
    fn roundtrip_pool() -> BufferPool {
        let region = |name: &str, tier, reserved, units| Region {
            name: name.to_owned(),
            tier,
            space: name.to_owned(),
            unit_bytes: 64,
            part_bytes: 64,
            reserved,
            units,
            limit: reserved + units,
            segments: Vec::new(),
            memory: String::new(),
        };
        let group = |id, memory: &str, slots| storage::runtime::Group {
            id: GroupId(id),
            memory: memory.to_owned(),
            slots,
            regions: vec![vec![0], Vec::new()],
            receives: Vec::new(),
            parts: vec![vec![("host".to_owned(), 0)], vec![("host".to_owned(), 0)]],
        };
        let open = Open {
            oldest: VERSIONS.oldest(),
            newest: Some(VERSIONS.newest()),
            epoch: 1,
            trial: false,
            regions: vec![
                region("units", Medium::Device, 0, 4),
                region("slots 0", Medium::Device, 1, 2),
                region("slots 1", Medium::Device, 1, 2),
                region("host", Medium::Host, 0, 4),
                region("latents", Medium::Host, 0, 4),
            ],
            classes: vec![
                Class {
                    units: 1,
                    host: Some((3, 1)),
                    tensors: [1; 32],
                    encoding: [0; 32],
                    context: Some(Context::Appended { positions: 1 }),
                    pages: vec![(64, 64)],
                },
                Class {
                    units: 0,
                    host: Some((4, 0)),
                    tensors: [2; 32],
                    encoding: [0; 32],
                    context: None,
                    pages: Vec::new(),
                },
            ],
            trajectory: 1,
            groups: vec![group(0, "g0", 1), group(1, "g1", 2)],
            schedulers: vec![vec![GroupId(0), GroupId(1)]],
        };
        let mut pool = BufferPool::new((1_000, 1_000));
        Machine::take(&mut pool, Input::Admit { client: 1, open });
        assert!(matches!(
            Machine::next(&mut pool),
            Some(Output::Admitted(Ok(_)))
        ));
        pool
    }

    /// Answers the question the pool asked next, which must be `allocate`, with `offsets`, as
    /// the queue pair's allocator does; returns the question's number.
    fn answer(pool: &mut BufferPool, offsets: Vec<Option<u64>>) -> u64 {
        let Some(Output::Allocate(question)) = pool.next_asked() else {
            panic!("the pool asked no allocate");
        };
        let id = question.id();
        Machine::take(pool, question.answer(offsets));
        id
    }

    fn request(pool: &mut BufferPool, queue: QueueId, id: RequestId, request: Request) {
        Machine::take(
            pool,
            Input::Request {
                queue,
                id,
                request,
                budget: usize::MAX,
            },
        );
    }

    /// An image keeps the pool's ledgers, the page sets they place and the question an allocator
    /// has not answered: the restored pool passes its check, and the token the backend resumes
    /// with answers that question.
    #[test]
    fn buffer_pool_image_roundtrips_crossing_import_and_an_open_question_via_rmp_serde() {
        let mut pool = roundtrip_pool();
        let q = (1, 0);
        request(
            &mut pool,
            q,
            RequestId(1),
            Request::Attach {
                owner: OwnerId(1),
                group: GroupId(0),
            },
        );
        request(
            &mut pool,
            q,
            RequestId(2),
            Request::Grow {
                group: GroupId(0),
                stamp: 1,
                items: vec![(OwnerId(1), vec![(0, 1)])],
            },
        );
        answer(&mut pool, vec![Some(0)]);
        request(
            &mut pool,
            q,
            RequestId(3),
            Request::Lend {
                owner: OwnerId(1),
                lease: 1_000,
                after: Vec::new(),
            },
        );
        request(
            &mut pool,
            q,
            RequestId(4),
            Request::Attach {
                owner: OwnerId(2),
                group: GroupId(1),
            },
        );
        request(
            &mut pool,
            q,
            RequestId(5),
            Request::Import {
                owner: OwnerId(2),
                tables: vec![(0, 0, 1)],
                lender: Lender {
                    endpoint: None,
                    session: 1,
                    owner: OwnerId(1),
                },
                follow: false,
                transport: TransportCode(0),
                trace: 0,
            },
        );
        answer(&mut pool, vec![Some(64)]);
        assert!(matches!(
            pool.next_asked(),
            Some(Output::Fixed { queue, ref pages, fixed: true })
                if queue == q && pages.len() == 1 && pages[0].offset == 64
        ));
        while pool.next_completion().is_some() {}
        assert_eq!(pool.next_started(), Some((q, RequestId(5))));
        Machine::take(
            &mut pool,
            Input::Borrow {
                peer: 7,
                client: 1,
                owner: OwnerId(1),
            },
        );
        assert!(matches!(
            pool.next_response(),
            Some(Output::Borrowed(Some(_)))
        ));

        // A third owner's page is asked and the question left open, its token taken by the
        // backend as the image is made.
        request(
            &mut pool,
            q,
            RequestId(6),
            Request::Attach {
                owner: OwnerId(3),
                group: GroupId(0),
            },
        );
        request(
            &mut pool,
            q,
            RequestId(7),
            Request::Grow {
                group: GroupId(0),
                stamp: 1,
                items: vec![(OwnerId(3), vec![(0, 1)])],
            },
        );
        let Some(Output::Allocate(open)) = pool.next_asked() else {
            panic!("the pool asked no allocate");
        };
        while pool.next_completion().is_some() {}

        let image = serde_image::to_newest(&pool).unwrap();
        let (mut restored, outstanding) = serde_image::from_slice(&image).unwrap();
        restored.check().unwrap();
        let [Output::Allocate(resumed)] = &outstanding[..] else {
            panic!("the resumed pool holds {outstanding:?}");
        };
        assert_eq!(
            (resumed.id(), resumed.demands()),
            (open.id(), open.demands())
        );
        let Some(Output::Allocate(resumed)) = outstanding.into_iter().next() else {
            unreachable!();
        };
        Machine::take(&mut restored, resumed.answer(vec![Some(128)]));
        assert!(matches!(
            restored.next_completion(),
            Some((
                _,
                RequestId(7),
                Completion::Place {
                    owner: OwnerId(3),
                    ..
                }
            ))
        ));
        restored.check().unwrap();

        // The image keeps the queue pair that lent owner 1, which the lend's end is told to.
        Machine::take(
            &mut restored,
            Input::GiveBack {
                client: 1,
                owner: OwnerId(1),
            },
        );
        assert!(matches!(
            restored.next_response(),
            Some(Output::Changed(true))
        ));
        assert_eq!(
            restored.next_completion(),
            Some((q, RequestId(0), Completion::Returned { owner: OwnerId(1) }))
        );
        Machine::take(
            &mut restored,
            Input::Ended {
                queue: q,
                request: RequestId(5),
                ok: true,
            },
        );
        restored.check().unwrap();
        assert!(matches!(
            restored.next_completion(),
            Some((_, RequestId(5), Completion::Imported { .. }))
        ));
    }

    /// An image is made once the backend took what the pool asked its allocators.
    #[test]
    fn an_image_waits_for_the_allocators_questions_to_be_taken() {
        let mut pool = roundtrip_pool();
        let q = (1, 0);
        request(
            &mut pool,
            q,
            RequestId(1),
            Request::Attach {
                owner: OwnerId(1),
                group: GroupId(0),
            },
        );
        request(
            &mut pool,
            q,
            RequestId(2),
            Request::Grow {
                group: GroupId(0),
                stamp: 1,
                items: vec![(OwnerId(1), vec![(0, 1)])],
            },
        );
        assert!(serde_image::to_newest(&pool).is_err());
        answer(&mut pool, vec![Some(0)]);
        assert!(serde_image::to_newest(&pool).is_ok());
    }

    /// An image of format 22, which an earlier build writes and which ends before the transferred
    /// lends this build's newest format states, restores in this build, and so does the
    /// newest format's image of the same pool.
    #[test]
    fn an_image_without_the_transferred_lends_restores() {
        let pool = roundtrip_pool();
        let older = serde_image::to_vec(&pool, 22).unwrap().unwrap();
        let newest = serde_image::to_newest(&pool).unwrap();
        assert!(
            older.len() < newest.len(),
            "the older format leaves the transferred lends out"
        );
        for image in [&older, &newest] {
            let (restored, _) = serde_image::from_slice(image).unwrap();
            restored.check().unwrap();
        }
    }

    /// `restore_format` accepts the current snapshot format and rejects older formats (such as
    /// format 16) at the format check before touching MessagePack decoding.
    #[test]
    fn restore_format_accepts_current_format_and_rejects_older_format() {
        let pool = roundtrip_pool();
        let image = serde_image::to_newest(&pool).unwrap();
        let (restored, _) = log::restore_format(&image, FORMATS.newest(), (0, 0)).unwrap();
        restored.check().unwrap();

        let older = FORMATS.oldest() - 1;
        for bytes in [&[][..], image.as_slice()] {
            let reason = log::restore_format(bytes, older, (0, 0)).err().unwrap();
            assert!(
                reason.contains(&format!("format {older}")),
                "expected format mismatch naming {older}, got: {reason}"
            );
            assert!(
                reason.contains(&format!("reads formats {FORMATS}")),
                "expected supported range {FORMATS}, got: {reason}"
            );
        }
    }
}
