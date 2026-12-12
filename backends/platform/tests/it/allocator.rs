//! The device-storage allocator against a real driver: pools as
//! reserved ranges, blocks created and mapped on demand, freed blocks given
//! out again, mappings reserved against the device's budget before they are
//! made, and blocks exported as POSIX descriptors.
//!
//! These tests need a CUDA device; they take the driver lock of `gpu.rs`, so
//! they neither block nor are blocked by the tests there.

use std::os::fd::AsRawFd;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex, PoisonError};

use platform::{Allocator, Budget, Capture, CaptureMode, DeviceId, Error, PinnedBuffer, PoolKind};

use crate::{Kept, at, locked};

use crate::gpu::{DEVICE, exclusive_driver, read};

/// The budget the worker implements over the storage client's reservation
/// request: it records every total reserved and refuses totals above
/// a limit the test can change.
struct RecordingBudget {
    limit: AtomicU64,
    totals: Mutex<Vec<(DeviceId, PoolKind, u64)>>,
}

impl RecordingBudget {
    fn new(limit: u64) -> Arc<Self> {
        Arc::new(Self {
            limit: AtomicU64::new(limit),
            totals: Mutex::new(Vec::new()),
        })
    }

    fn set_limit(&self, limit: u64) {
        self.limit.store(limit, Ordering::Relaxed);
    }

    /// How many reservations the budget was asked for, whatever their pool.
    fn reservations(&self) -> usize {
        self.totals
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .len()
    }

    /// The last total reserved for `pool`, if the budget reserved one.
    fn reserved(&self, pool: PoolKind) -> Option<u64> {
        self.totals
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .iter()
            .rev()
            .find(|(_, booked_pool, _)| *booked_pool == pool)
            .map(|(_, _, bytes)| *bytes)
    }
}

impl Budget for RecordingBudget {
    fn reserve(&self, device: DeviceId, pool: PoolKind, bytes: u64) -> platform::Result<()> {
        if bytes > self.limit.load(Ordering::Relaxed) {
            return Err(Error::InvalidArgument(format!(
                "the budget of {device} refuses {bytes} bytes for its {pool:?} pool"
            )));
        }
        self.totals
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .push((device, pool, bytes));
        Ok(())
    }
}

/// An allocator that reserves against `budget`, which stands for the worker's
/// budget over its storage client.
fn with_budget(device: &platform::Device, budget: &Arc<RecordingBudget>) -> Allocator {
    let recording: Arc<RecordingBudget> = Arc::clone(budget);
    let quota: Arc<dyn Budget> = recording;
    Allocator::new(device, &[], quota).unwrap()
}

#[test]
#[ignore = "[hw:gpu1] requires a CUDA device"]
fn an_allocation_over_the_device_budget_fails_before_it_maps_anything() {
    platform::background::run(platform::Admission::Immediate, |background| {
        let _driver = exclusive_driver();
        let device = platform::Device::new(DEVICE).unwrap();
        let budget = RecordingBudget::new(0);
        let mut allocator = with_budget(&device, &budget);
        assert_eq!(allocator.device(), DEVICE);
        allocator
            .reserve(background, PoolKind::Scratch, 8 << 20)
            .unwrap();

        let refused = allocator
            .allocate(background, PoolKind::Scratch, 1 << 20)
            .unwrap_err();
        assert!(
            matches!(refused, Error::InvalidArgument(_)),
            "the budget's refusal reaches the caller unchanged, got {refused:?}"
        );
        assert_eq!(allocator.mapped_bytes(PoolKind::Scratch), 0);
        assert_eq!(budget.reserved(PoolKind::Scratch), None);

        // With room, the same allocation maps storage, and the pool's mapped bytes
        // are exactly the total the budget was asked to reserve.
        budget.set_limit(8 << 20);
        let buffer = allocator
            .allocate(background, PoolKind::Scratch, 1 << 20)
            .unwrap();
        assert!(buffer.len() >= 1 << 20);
        assert_eq!(buffer.device(), DEVICE);
        assert_eq!(buffer.pool(), PoolKind::Scratch);
        assert_eq!(allocator.mapped_bytes(PoolKind::Scratch), buffer.len());
        assert_eq!(
            budget.reserved(PoolKind::Scratch),
            Some(buffer.len() as u64)
        );
    })
}

#[test]
#[ignore = "[hw:gpu1] requires a CUDA device"]
fn a_freed_block_is_given_out_again_at_its_address_with_its_contents() {
    platform::background::run(platform::Admission::Immediate, |background| {
        let _driver = exclusive_driver();
        let device = platform::Device::new(DEVICE).unwrap();
        let budget = RecordingBudget::new(16 << 20);
        let mut allocator = with_budget(&device, &budget);
        allocator
            .reserve(background, PoolKind::Graph, 8 << 20)
            .unwrap();
        let stream = platform::Stream::with_least_priority(device.id()).unwrap();

        let first = allocator
            .allocate(background, PoolKind::Graph, 4096)
            .unwrap();
        let address = first.address();
        let mapped = allocator.mapped_bytes(PoolKind::Graph);
        // SAFETY: the block holds the bytes and outlives the fill, which the
        // stream runs in order before the block is freed below.
        unsafe { platform::fill_u8(&at(&first, 0, 16), 0x5a, &stream).map(drop) }.unwrap();
        stream.synchronize(background).unwrap();

        allocator.free(first);
        let host = platform::PinnedBuffer::new(background, DEVICE, 16).unwrap();
        let second = allocator
            .allocate(background, PoolKind::Graph, 4096)
            .unwrap();
        assert_eq!(
            second.address(),
            address,
            "a freed block comes back at its address, so a captured graph stays valid"
        );
        assert_eq!(
            allocator.mapped_bytes(PoolKind::Graph),
            mapped,
            "reusing a freed block maps no new storage"
        );
        // SAFETY: the block is mapped and idle; the host buffer is as long as the
        // copy.
        unsafe { platform::copy(&locked(&host, 0, 16), &at(&second, 0, 16), &stream).map(drop) }
            .unwrap();
        stream.synchronize(background).unwrap();
        assert_eq!(read(&host), vec![0x5a; 16]);
    })
}

/// Parts lie back to back, so a holder addresses them as one range; releasing the tail gives its
/// storage back to the driver and the budget while the parts before it keep their addresses and
/// contents, and a suspension and restore afterwards bring back only what is still held.
#[test]
#[ignore = "[hw:gpu1] requires a CUDA device"]
fn parts_lie_back_to_back_and_a_released_tail_leaves_the_budget() {
    platform::background::run(platform::Admission::Immediate, |background| {
        let _driver = exclusive_driver();
        let device = platform::Device::new(DEVICE).unwrap();
        let budget = RecordingBudget::new(64 << 20);
        let mut allocator = with_budget(&device, &budget);
        allocator
            .reserve(background, PoolKind::Resident, 32 << 20)
            .unwrap();
        let stream = platform::Stream::with_least_priority(device.id()).unwrap();

        // A freed block of the parts' size is not taken: every part is new storage after the last.
        let freed = allocator
            .allocate(background, PoolKind::Resident, 4096)
            .unwrap();
        let part = freed.len();
        allocator.free(freed);
        let parts = allocator
            .allocate_parts(background, PoolKind::Resident, 4096, 4)
            .unwrap();
        assert_eq!(parts.len(), 4);
        for (index, buffer) in parts.iter().enumerate() {
            assert_eq!(buffer.len(), part);
            assert_eq!(
                buffer.address(),
                parts[0].address() + (index * part) as u64,
                "part {index} starts where the one before it ends"
            );
        }
        let mapped = 5 * part;
        assert_eq!(allocator.mapped_bytes(PoolKind::Resident), mapped);
        assert_eq!(budget.reserved(PoolKind::Resident), Some(mapped as u64));

        // The 16 bytes on each side of the boundary of the first two parts, each through its part's
        // lease, read back what was written.
        let host = platform::PinnedBuffer::new(background, DEVICE, 32).unwrap();
        // SAFETY: each range lies in its part, which is mapped and outlives the fills and the
        // copies, which the stream runs in order.
        let (before, after) = unsafe { (at(&parts[0], part - 16, 16), at(&parts[1], 0, 16)) };
        // SAFETY: as above, and the pinned buffer holds the 32 bytes the copies write.
        unsafe {
            platform::fill_u8(&before, 0x6b, &stream).map(drop).unwrap();
            platform::fill_u8(&after, 0x6b, &stream).map(drop).unwrap();
            platform::copy(&locked(&host, 0, 16), &before, &stream)
                .map(drop)
                .unwrap();
            platform::copy(&locked(&host, 16, 16), &after, &stream)
                .map(drop)
                .unwrap();
        }
        stream.synchronize(background).unwrap();
        assert_eq!(read(&host), vec![0x6b; 32]);

        // The last two parts are given back: the budget reserves what stays, and the first part keeps
        // its contents across a suspension and a restore.
        let mut parts = parts;
        for buffer in parts.split_off(2) {
            // The parts were never lent: a lender of none states them drained.
            allocator.retire(&buffer).unwrap();
            let drained = platform::Lender::new()
                .drained(background)
                .unwrap()
                .unwrap();
            allocator.release(background, buffer, drained).unwrap();
        }
        let held = 3 * part;
        assert_eq!(allocator.mapped_bytes(PoolKind::Resident), held);
        assert_eq!(budget.reserved(PoolKind::Resident), Some(held as u64));

        allocator
            .suspend(
                background,
                &platform::quiesce(background, allocator.device()).unwrap(),
            )
            .unwrap();
        allocator
            .restore(
                background,
                &platform::quiesce(background, allocator.device()).unwrap(),
            )
            .unwrap();
        assert_eq!(allocator.mapped_bytes(PoolKind::Resident), held);
        // SAFETY: as above, the first part is mapped again with its saved contents.
        unsafe { platform::copy(&locked(&host, 0, 16), &before, &stream).map(drop) }.unwrap();
        stream.synchronize(background).unwrap();
        assert_eq!(read(&host)[..16], [0x6b; 16]);

        // The released addresses ended what the pool gave out, so new parts take them again.
        let again = allocator
            .allocate_parts(background, PoolKind::Resident, 4096, 2)
            .unwrap();
        assert_eq!(again[0].address(), parts[1].address() + part as u64);
    })
}

#[test]
#[ignore = "[hw:gpu1] requires a CUDA device"]
fn each_pool_has_its_own_range_and_a_block_exports_a_working_descriptor() {
    platform::background::run(platform::Admission::Immediate, |background| {
        let _driver = exclusive_driver();
        let device = platform::Device::new(DEVICE).unwrap();
        let budget = RecordingBudget::new(64 << 20);
        let mut allocator = with_budget(&device, &budget);
        for pool in [PoolKind::Graph, PoolKind::Scratch, PoolKind::Resident] {
            allocator.reserve(background, pool, 8 << 20).unwrap();
        }

        let graph = allocator
            .allocate(background, PoolKind::Graph, 4096)
            .unwrap();
        let scratch = allocator
            .allocate(background, PoolKind::Scratch, 4096)
            .unwrap();
        let resident = allocator
            .allocate(background, PoolKind::Resident, 4096)
            .unwrap();
        assert_ne!(graph.address(), scratch.address());
        assert_ne!(scratch.address(), resident.address());
        for (buffer, pool) in [
            (&graph, PoolKind::Graph),
            (&scratch, PoolKind::Scratch),
            (&resident, PoolKind::Resident),
        ] {
            assert_eq!(buffer.pool(), pool);
            assert_eq!(allocator.mapped_bytes(pool), buffer.len());
        }

        // The descriptor a buffer exports is the block's own storage: importing it
        // into another mapping of this process reads the bytes written through the
        // buffer.
        let descriptor = resident.export(background).unwrap();
        let mut imported = platform::DualMapping::reserve(
            background,
            DEVICE,
            &[(resident.len(), platform::SegmentKind::ReadWrite)],
            &[DEVICE],
        )
        .unwrap();
        imported
            .import_segments(background, &[(0, &descriptor)])
            .unwrap();
        assert!(imported.is_mapped(0));

        let stream = platform::Stream::with_least_priority(device.id()).unwrap();
        let host = platform::PinnedBuffer::new(background, DEVICE, 16).unwrap();
        // SAFETY: both mappings hold the bytes and outlive the copies, which the
        // stream runs in order.
        unsafe { platform::fill_u8(&at(&resident, 0, 16), 0x3c, &stream).map(drop) }.unwrap();
        // SAFETY: as above; the imported mapping addresses 16 mapped bytes.
        unsafe { platform::copy(&locked(&host, 0, 16), &at(&imported, 0, 16), &stream).map(drop) }
            .unwrap();
        stream.synchronize(background).unwrap();
        assert_eq!(read(&host), vec![0x3c; 16]);
    })
}

#[test]
#[ignore = "[hw:gpu1] requires a CUDA device"]
fn a_suspended_allocator_gives_its_budget_back_and_restores_its_blocks() {
    platform::background::run(platform::Admission::Immediate, |background| {
        let _driver = exclusive_driver();
        let device = platform::Device::new(DEVICE).unwrap();
        let budget = RecordingBudget::new(64 << 20);
        let mut allocator = with_budget(&device, &budget);
        for pool in [PoolKind::Graph, PoolKind::Scratch] {
            allocator.reserve(background, pool, 8 << 20).unwrap();
        }
        let stream = platform::Stream::with_least_priority(device.id()).unwrap();

        let first = allocator
            .allocate(background, PoolKind::Scratch, 4096)
            .unwrap();
        let second = allocator
            .allocate(background, PoolKind::Scratch, 4096)
            .unwrap();
        let graph = allocator
            .allocate(background, PoolKind::Graph, 4096)
            .unwrap();
        let (first_address, second_address, graph_address) =
            (first.address(), second.address(), graph.address());
        let scratch_bytes = first.len() + second.len();
        // SAFETY: both blocks hold the bytes and outlive the fills, which the
        // stream runs in order before the suspension.
        unsafe {
            platform::fill_u8(&at(&first, 0, 16), 0x11, &stream)
                .map(drop)
                .unwrap();
            platform::fill_u8(&at(&second, 0, 16), 0x22, &stream)
                .map(drop)
                .unwrap();
        }
        stream.synchronize(background).unwrap();

        // A parked standby gives the device's budget back: it counts what the
        // process maps, and the process maps nothing while suspended.
        allocator
            .suspend(
                background,
                &platform::quiesce(background, allocator.device()).unwrap(),
            )
            .unwrap();
        assert_eq!(allocator.mapped_bytes(PoolKind::Scratch), 0);
        assert_eq!(allocator.mapped_bytes(PoolKind::Graph), 0);
        assert_eq!(budget.reserved(PoolKind::Scratch), Some(0));
        assert_eq!(budget.reserved(PoolKind::Graph), Some(0));

        // Restoring maps the storage again at the same addresses, reserves exactly
        // what it maps, and brings every block's contents back.
        allocator
            .restore(
                background,
                &platform::quiesce(background, allocator.device()).unwrap(),
            )
            .unwrap();
        assert_eq!(first.address(), first_address, "addresses are restored");
        assert_eq!(second.address(), second_address, "addresses are restored");
        assert_eq!(graph.address(), graph_address, "addresses are restored");
        assert_eq!(allocator.mapped_bytes(PoolKind::Scratch), scratch_bytes);
        assert_eq!(allocator.mapped_bytes(PoolKind::Graph), graph.len());
        assert_eq!(
            budget.reserved(PoolKind::Scratch),
            Some(scratch_bytes as u64),
            "the last total reserved is exactly what the pool maps again"
        );
        assert_eq!(budget.reserved(PoolKind::Graph), Some(graph.len() as u64));

        let host = platform::PinnedBuffer::new(background, DEVICE, 16).unwrap();
        // SAFETY: the block is mapped again and holds its saved contents; the host
        // buffer is as long as the copy.
        unsafe { platform::copy(&locked(&host, 0, 16), &at(&first, 0, 16), &stream).map(drop) }
            .unwrap();
        stream.synchronize(background).unwrap();
        assert_eq!(read(&host), vec![0x11; 16]);
    })
}

#[test]
#[ignore = "[hw:gpu1] requires a CUDA device"]
fn a_restore_a_shrunk_budget_refuses_parks_every_pool_again() {
    platform::background::run(platform::Admission::Immediate, |background| {
        let _driver = exclusive_driver();
        let device = platform::Device::new(DEVICE).unwrap();
        let budget = RecordingBudget::new(64 << 20);
        let mut allocator = with_budget(&device, &budget);
        for pool in [PoolKind::Graph, PoolKind::Scratch, PoolKind::Resident] {
            allocator.reserve(background, pool, 64 << 20).unwrap();
        }
        let stream = platform::Stream::with_least_priority(device.id()).unwrap();
        let graph = allocator
            .allocate(background, PoolKind::Graph, 1 << 20)
            .unwrap();
        let scratch = allocator
            .allocate(background, PoolKind::Scratch, 1 << 20)
            .unwrap();
        // The resident block is the large one: the budget reserves each pool's *own*
        // total, so an allowance that refuses one pool's restore has to sit between
        // that pool's total and the others'. Twice the graph block, after the
        // driver rounds both, is larger than the graph block on every device.
        let resident = allocator
            .allocate(background, PoolKind::Resident, graph.len() * 2)
            .unwrap();
        let addresses = (graph.address(), scratch.address(), resident.address());
        // SAFETY: the block holds these bytes and outlives the fill, which the
        // stream runs before the suspension.
        unsafe { platform::fill_u8(&at(&graph, 0, 16), 0x33, &stream).map(drop) }.unwrap();
        stream.synchronize(background).unwrap();

        allocator
            .suspend(
                background,
                &platform::quiesce(background, allocator.device()).unwrap(),
            )
            .unwrap();
        assert_eq!(allocator.mapped_bytes(PoolKind::Resident), 0);

        // The allowance shrinks to what the graph and scratch pools reserve, which is
        // below what the resident pool reserves: a budget reserves one pool's total, not
        // the sum over the three, so the refusal can only land on a pool whose own
        // total is over the allowance. Both figures come from the blocks the driver
        // actually gave out, because a block is rounded up to the device's
        // allocation granularity and a hard-coded limit would be device-dependent.
        let limit = graph.len().max(scratch.len()) as u64;
        assert!(
            limit < resident.len() as u64,
            "the allowance {limit} must be below the resident block's {} bytes",
            resident.len()
        );
        budget.set_limit(limit);
        let refused = allocator
            .restore(
                background,
                &platform::quiesce(background, allocator.device()).unwrap(),
            )
            .unwrap_err();
        let message = refused.to_string();
        assert!(message.contains("resident"), "{message}");
        // A refused restore names the cause too, not only the pool.
        assert!(message.contains("budget"), "{message}");
        for pool in [PoolKind::Graph, PoolKind::Scratch, PoolKind::Resident] {
            assert_eq!(
                allocator.mapped_bytes(pool),
                0,
                "{pool:?} stayed promoted after the failure"
            );
            assert_eq!(
                budget.reserved(pool),
                Some(0),
                "{pool:?} stayed reserved after the failure"
            );
        }

        // With the allowance back, the same restore brings every pool back at its
        // address with its contents, so nothing was lost to the failure.
        budget.set_limit(64 << 20);
        allocator
            .restore(
                background,
                &platform::quiesce(background, allocator.device()).unwrap(),
            )
            .unwrap();
        assert_eq!(
            (graph.address(), scratch.address(), resident.address()),
            addresses
        );
        let host = platform::PinnedBuffer::new(background, DEVICE, 16).unwrap();
        // SAFETY: the block is mapped again with its contents and the host buffer
        // is as long as the copy.
        unsafe { platform::copy(&locked(&host, 0, 16), &at(&graph, 0, 16), &stream).map(drop) }
            .unwrap();
        stream.synchronize(background).unwrap();
        assert_eq!(read(&host), vec![0x33; 16]);
    })
}

/// A pool's storage keeps its addresses and contents across a suspension, and
/// a graph captured over it before runs correctly after the restore; a freed
/// block is given out again at its address.
///
/// The reservations are part of the behaviour: mapping a block reserves the pool's
/// total before the storage exists, a suspension reserves the pool down to
/// nothing and the restore reserves it back, and giving out a freed block reserves
/// nothing at all because it maps nothing. (That a refused reservation leaves
/// nothing mapped is
/// [`an_allocation_over_the_device_budget_fails_before_it_maps_anything`].)
#[test]
#[ignore = "[hw:gpu1] requires a CUDA device"]
fn a_pool_keeps_addresses_and_contents_across_a_suspension() {
    platform::background::run(platform::Admission::Immediate, |background| {
        let _driver = exclusive_driver();
        let device = platform::Device::new(DEVICE).unwrap();
        let budget = RecordingBudget::new(64 << 20);
        let mut allocator = with_budget(&device, &budget);
        allocator
            .reserve(background, PoolKind::Graph, 64 << 20)
            .unwrap();

        let first = allocator
            .allocate(background, PoolKind::Graph, 1 << 20)
            .unwrap();
        let second = allocator
            .allocate(background, PoolKind::Graph, 1 << 20)
            .unwrap();
        assert_ne!(first.address(), second.address());
        let mapped = allocator.mapped_bytes(PoolKind::Graph);
        assert_eq!(mapped, first.len() + second.len());
        assert_eq!(
            budget.reserved(PoolKind::Graph),
            Some(mapped as u64),
            "the pool reserves the storage it maps, and the reservation carries the pool's total"
        );
        let stream = platform::Stream::with_least_priority(device.id()).unwrap();
        let host = PinnedBuffer::new(background, DEVICE, 256).unwrap();

        // The first block holds 5s written before the suspension; a graph captured
        // now fills the second with 9s at every launch.
        // SAFETY: the ranges lie inside the allocator's blocks.
        unsafe { platform::fill_u8(&at(&first, 0, 256), 5, &stream).map(drop) }.unwrap();
        stream.synchronize(background).unwrap();
        let capture = Capture::begin(background, &stream, CaptureMode::Relaxed).unwrap();
        let mut kept = Kept::default();
        // SAFETY: the range lies inside the block.
        let second_lease = unsafe { at(&second, 0, 256) };
        platform::CopyRecorder::new(&stream, &mut kept)
            .unwrap()
            .fill_u8(&second_lease, 9)
            .unwrap();
        let fill = capture.end().unwrap().instantiate(background).unwrap();

        allocator
            .suspend(
                background,
                &platform::quiesce(background, allocator.device()).unwrap(),
            )
            .unwrap();
        assert_eq!(
            allocator.mapped_bytes(PoolKind::Graph),
            0,
            "a suspended pool maps nothing"
        );
        assert!(
            allocator
                .allocate(background, PoolKind::Graph, 1 << 20)
                .is_err(),
            "a suspended allocator gives out nothing"
        );
        assert_eq!(
            budget.reserved(PoolKind::Graph),
            Some(0),
            "a suspended pool maps nothing, so the budget must stop counting it: an over-count \
         would refuse an allocation that fits"
        );
        allocator
            .restore(
                background,
                &platform::quiesce(background, allocator.device()).unwrap(),
            )
            .unwrap();
        assert_eq!(allocator.mapped_bytes(PoolKind::Graph), mapped);
        assert_eq!(
            budget.reserved(PoolKind::Graph),
            Some(mapped as u64),
            "the storage counts again once the restore has mapped it"
        );

        // SAFETY: the ranges lie inside the restored blocks, at their addresses.
        unsafe { platform::copy(&locked(&host, 0, 256), &at(&first, 0, 256), &stream).map(drop) }
            .unwrap();
        stream.synchronize(background).unwrap();
        assert_eq!(read(&host), vec![5; 256]);
        fill.launch(&stream).unwrap();
        // SAFETY: as above.
        unsafe { platform::copy(&locked(&host, 0, 256), &at(&second, 0, 256), &stream).map(drop) }
            .unwrap();
        stream.synchronize(background).unwrap();
        assert_eq!(read(&host), vec![9; 256]);

        drop(fill);
        // The baseline for "reserves nothing new" is taken after the restore, because
        // the suspension and the restore do reserve: the first reserves the pool down to
        // nothing, the second reserves back what it maps.
        let reservations = budget.reservations();
        let address = second.address();
        allocator.free(second);
        let again = allocator
            .allocate(background, PoolKind::Graph, 1 << 20)
            .unwrap();
        assert_eq!(
            again.address(),
            address,
            "a freed block comes back at its address, so a captured graph stays valid"
        );
        assert_eq!(allocator.mapped_bytes(PoolKind::Graph), mapped);
        assert_eq!(
            budget.reservations(),
            reservations,
            "giving out a freed block reserves nothing new"
        );
    })
}

/// The device's quota behind several allocators of the same pool: it counts
/// what they hold together, adding what each reports and releasing what each
/// gives up.
struct SharedQuota {
    total: AtomicU64,
    limit: u64,
}

impl SharedQuota {
    fn new(limit: u64) -> Arc<Self> {
        Arc::new(Self {
            total: AtomicU64::new(0),
            limit,
        })
    }

    fn total(&self) -> u64 {
        self.total.load(Ordering::Relaxed)
    }

    fn add(&self, bytes: u64) -> platform::Result<()> {
        let held = self.total() + bytes;
        if held > self.limit {
            return Err(Error::InvalidArgument(format!(
                "the device's quota refuses {held} bytes of a {}-byte allowance",
                self.limit
            )));
        }
        self.total.fetch_add(bytes, Ordering::Relaxed);
        Ok(())
    }
}

/// One allocator's place in a [`SharedQuota`]: a reservation carries that
/// allocator's own pool total, so the adapter keeps the total it last reported
/// and passes the difference on — the shape a device with several allocators of
/// one pool needs (a rank's graph pools are several).
struct Adapter {
    quota: Arc<SharedQuota>,
    last: Mutex<u64>,
}

impl Budget for Adapter {
    fn reserve(&self, _device: DeviceId, _pool: PoolKind, bytes: u64) -> platform::Result<()> {
        let mut last = self.last.lock().unwrap_or_else(PoisonError::into_inner);
        if bytes >= *last {
            self.quota.add(bytes - *last)?;
        } else {
            self.quota.total.fetch_sub(*last - bytes, Ordering::Relaxed);
        }
        // The quota moved before this adapter's total does, so a refusal leaves
        // both as they were.
        *last = bytes;
        Ok(())
    }
}

fn with_adapter(device: &platform::Device, quota: &Arc<SharedQuota>) -> Allocator {
    let adapter = Arc::new(Adapter {
        quota: Arc::clone(quota),
        last: Mutex::new(0),
    });
    let reservation: Arc<dyn Budget> = adapter;
    Allocator::new(device, &[], reservation).unwrap()
}

#[test]
#[ignore = "[hw:gpu1] requires a CUDA device"]
fn several_allocators_of_one_pool_reserve_one_quota_through_an_adapter() {
    platform::background::run(platform::Admission::Immediate, |background| {
        let _driver = exclusive_driver();
        let device = platform::Device::new(DEVICE).unwrap();
        let quota = SharedQuota::new(32 << 20);
        let mut first = with_adapter(&device, &quota);
        let mut second = with_adapter(&device, &quota);
        first.reserve(background, PoolKind::Graph, 8 << 20).unwrap();
        second
            .reserve(background, PoolKind::Graph, 8 << 20)
            .unwrap();

        // A reservation carries the allocator's own pool total, not a device-wide one,
        // which is what lets an adapter tell the two apart.
        let one = first.allocate(background, PoolKind::Graph, 4096).unwrap();
        assert_eq!(first.mapped_bytes(PoolKind::Graph), one.len());
        assert_eq!(quota.total(), one.len() as u64);
        let two = second.allocate(background, PoolKind::Graph, 4096).unwrap();
        assert_eq!(second.mapped_bytes(PoolKind::Graph), two.len());
        assert_eq!(
            quota.total(),
            one.len() as u64 + two.len() as u64,
            "the quota counts what both allocators hold"
        );

        // A suspension reports the pool down to nothing, and the quota releases
        // exactly that allocator's share; the restore puts it back.
        first
            .suspend(
                background,
                &platform::quiesce(background, first.device()).unwrap(),
            )
            .unwrap();
        assert_eq!(quota.total(), two.len() as u64);
        first
            .restore(
                background,
                &platform::quiesce(background, first.device()).unwrap(),
            )
            .unwrap();
        assert_eq!(quota.total(), one.len() as u64 + two.len() as u64);
    })
}

/// A buffer given out before a suspension still names its block afterwards: the
/// pool released the block's storage, so exporting it is refused rather than
/// naming a handle the driver has taken back, and once the restore has mapped
/// new storage the same buffer exports that storage.
#[test]
#[ignore = "[hw:gpu1] requires a CUDA device"]
fn an_exported_block_follows_the_storage_a_restore_maps() {
    platform::background::run(platform::Admission::Immediate, |background| {
        let _driver = exclusive_driver();
        let device = platform::Device::new(DEVICE).unwrap();
        let budget = RecordingBudget::new(8 << 20);
        let mut allocator = with_budget(&device, &budget);
        allocator
            .reserve(background, PoolKind::Graph, 8 << 20)
            .unwrap();
        let block = allocator
            .allocate(background, PoolKind::Graph, 4096)
            .unwrap();
        assert!(
            block.export(background).unwrap().as_raw_fd() >= 0,
            "a mapped block exports a descriptor"
        );

        allocator
            .suspend(
                background,
                &platform::quiesce(background, allocator.device()).unwrap(),
            )
            .unwrap();
        let refused = block.export(background).unwrap_err();
        assert!(
            refused.to_string().contains("suspended"),
            "an exported result names the suspension, not a driver error: {refused}"
        );

        // The restore maps new storage; the block the buffer holds must name it.
        allocator
            .restore(
                background,
                &platform::quiesce(background, allocator.device()).unwrap(),
            )
            .unwrap();
        assert!(
            block.export(background).unwrap().as_raw_fd() >= 0,
            "after the restore the block exports the storage the restore mapped"
        );
    })
}

/// A single pool chunk spanning multiple VMM granularity units (`4 * granularity`) maps,
/// suspends, and restores cleanly using whole-mapping `cuMemSetAccess`.
#[test]
#[ignore = "[hw:gpu1] requires a CUDA device"]
fn multi_granularity_pool_chunk_maps_suspends_and_restores() {
    platform::background::run(platform::Admission::Immediate, |background| {
        let _driver = exclusive_driver();
        let device = platform::Device::new(DEVICE).unwrap();
        let granularity = platform::DeviceAllocation::granularity(background, DEVICE).unwrap();
        let chunk_bytes = 4 * granularity;
        let reserve_bytes = 8 * granularity;
        let budget = RecordingBudget::new(reserve_bytes as u64);
        let mut allocator = with_budget(&device, &budget);
        allocator
            .reserve(background, PoolKind::Resident, reserve_bytes)
            .unwrap();
        let stream = platform::Stream::with_least_priority(device.id()).unwrap();

        let chunk = allocator
            .allocate(background, PoolKind::Resident, chunk_bytes)
            .unwrap();
        assert_eq!(chunk.len(), chunk_bytes);
        let tail_offset = chunk_bytes - 32;
        let host = platform::PinnedBuffer::new(background, DEVICE, 32).unwrap();
        // SAFETY: `chunk` and `host` remain mapped and idle until synchronization completes.
        unsafe {
            platform::fill_u8(&at(&chunk, 0, 32), 0x11, &stream)
                .map(drop)
                .unwrap();
            platform::fill_u8(&at(&chunk, tail_offset, 32), 0x7e, &stream)
                .map(drop)
                .unwrap();
        }
        stream.synchronize(background).unwrap();

        allocator
            .suspend(
                background,
                &platform::quiesce(background, allocator.device()).unwrap(),
            )
            .unwrap();
        allocator
            .restore(
                background,
                &platform::quiesce(background, allocator.device()).unwrap(),
            )
            .unwrap();

        // SAFETY: `chunk` is restored at its original virtual address and outlives synchronization.
        unsafe {
            platform::copy(&locked(&host, 0, 32), &at(&chunk, tail_offset, 32), &stream)
                .map(drop)
                .unwrap();
        }
        stream.synchronize(background).unwrap();
        assert_eq!(read(&host), vec![0x7e; 32]);
    })
}
