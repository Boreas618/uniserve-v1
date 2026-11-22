//! Storage-server adapter over [`evoserve_core::buffer_pool`].
//!
//! The pure `BufferPool` state machine lives in `evoserve-core`. This
//! module re-exports it, supplies [`limits`] from [`storage::ServerSettings`], records traces to
//! disk ([`trace`]), and adapts the verification CLI ([`replay`], [`plane`], [`enumeration`]) onto
//! the shared [`evoserve_core::harness`].

pub(crate) mod serde_image {
    use serde::de::Error as _;
    use serde::ser::Error as _;
    use serde::{Deserialize, Deserializer, Serialize, Serializer};
    use evoserve_core::buffer_pool::BufferPool;
    use evoserve_core::buffer_pool::image::PoolImage;

    /// Borrowed wrapper serializing a [`BufferPool`] via its [`PoolImage`].
    pub(crate) struct PoolRef<'a>(pub(crate) &'a BufferPool);

    impl Serialize for PoolRef<'_> {
        fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
            self.0
                .to_image()
                .map_err(S::Error::custom)?
                .serialize(serializer)
        }
    }

    /// Owned wrapper deserializing a [`BufferPool`] via its [`PoolImage`].
    pub(crate) struct PoolOwned(pub(crate) BufferPool);

    impl<'de> Deserialize<'de> for PoolOwned {
        fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
            let image = PoolImage::deserialize(deserializer)?;
            BufferPool::from_image(image)
                .map(PoolOwned)
                .map_err(D::Error::custom)
        }
    }

    /// Encodes `pool` into a MessagePack image byte vector.
    #[cfg_attr(not(any(test, feature = "verification")), allow(dead_code))]
    pub(crate) fn to_vec(pool: &BufferPool) -> Result<Vec<u8>, rmp_serde::encode::Error> {
        rmp_serde::to_vec(&PoolRef(pool))
    }

    /// Decodes a [`BufferPool`] from a MessagePack image byte slice.
    #[cfg_attr(not(any(test, feature = "verification")), allow(dead_code))]
    pub(crate) fn from_slice(bytes: &[u8]) -> Result<BufferPool, rmp_serde::decode::Error> {
        rmp_serde::from_slice::<PoolOwned>(bytes).map(|p| p.0)
    }
}
pub mod trace;
#[cfg(feature = "verification")]
pub mod enumeration;
#[cfg(feature = "verification")]
pub mod plane;
#[cfg(feature = "verification")]
pub mod replay;

use std::time::Duration;

use storage::ServerSettings;

pub use evoserve_core::buffer_pool::{
    BufferPool, Class, ClientId, FORMATS, Group, ImportWork, Input, LentBlocks, Memories, NamedRun,
    Output, QueueId, Revoke, SpanEvent, Validity,
};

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
    use storage::runtime::{Completion, Context, GroupId, Lender, OwnerId, Request, RequestId, Medium, TransportCode};

    fn roundtrip_pool() -> BufferPool {
        let mut pool = BufferPool::new((1_000, 1_000));
        let mut reserved = Memories::none();
        let _ = pool.number_memory_for_verification(("g0".to_owned(), None), &mut reserved);
        let _ = pool.number_memory_for_verification(("g1".to_owned(), None), &mut reserved);
        let _ = pool.number_memory_for_verification(("host".to_owned(), Some(0)), &mut reserved);
        for space in 0..=4 {
            pool.grant(space, 0, 1 << 16);
        }
        pool.open_region("units", Medium::Device, 0, (64, 64), 1, 4, 16);
        pool.open_region("slots 0", Medium::Device, 1, (64, 64), 1, 2, 4);
        pool.open_region("slots 1", Medium::Device, 2, (64, 64), 1, 2, 4);
        pool.open_region("host", Medium::Host, 3, (64, 64), 0, 4, 8);
        pool.open_region("latents", Medium::Host, 4, (64, 64), 0, 4, 8);
        let classes = vec![
            Class {
                units: 1,
                host: Some((3, 1)),
                tensors: [1; 32],
                encoding: [0; 32],
                context: Some(Context::Appended { positions: 1 }),
                pages: vec![(64, 64)],
            },
            Class { units: 0, host: Some((4, 0)), tensors: [2; 32], encoding: [0; 32], context: None, pages: Vec::new() },
        ];
        let g0 = Group::new(0, 1, vec![vec![0], Vec::new()]).with_parts(vec![Memories::one(2), Memories::one(2)]);
        let g1 = Group::new(1, 2, vec![vec![0], Vec::new()]).with_parts(vec![Memories::one(2), Memories::one(2)]);
        pool.open_for_verification(1, 1, false, (classes, 1), vec![(GroupId(0), g0), (GroupId(1), g1)]);
        pool
    }

    #[test]
    fn buffer_pool_image_roundtrips_crossing_and_import_via_rmp_serde() {
        let mut pool = roundtrip_pool();
        let q = (1, 0);
        pool.take(q, RequestId(1), Request::Attach { owner: OwnerId(1), group: GroupId(0) });
        pool.take(q, RequestId(2), Request::Grow { group: GroupId(0), stamp: 1, items: vec![(OwnerId(1), 1)] });
        pool.take(q, RequestId(3), Request::Lend { owner: OwnerId(1), lease: 1_000, after: Vec::new() });
        pool.take(q, RequestId(4), Request::Attach { owner: OwnerId(2), group: GroupId(1) });
        pool.take(
            q,
            RequestId(5),
            Request::Import {
                owner: OwnerId(2),
                tables: vec![(0, 0, 1)],
                lender: Lender { endpoint: None, session: 1, owner: OwnerId(1) },
                push: false,
                transport: TransportCode(0),
                trace: 0,
            },
        );
        while pool.next_completion().is_some() {}
        assert_eq!(pool.next_started(), Some((q, RequestId(5))));
        assert!(pool.borrow(7, 1, OwnerId(1)).is_some());

        let image = serde_image::to_vec(&pool).unwrap();
        let mut restored: BufferPool = serde_image::from_slice(&image).unwrap();
        restored.check().unwrap();
        assert!(restored.give_back(1, OwnerId(1)));
        restored.ended((q, RequestId(5)), true);
        restored.check().unwrap();
        assert!(matches!(
            restored.next_completion(),
            Some((_, RequestId(5), Completion::Imported { .. }))
        ));
    }
}
