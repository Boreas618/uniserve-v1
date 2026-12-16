use weights::{DType, Layout, Rows, Tiles};

use super::layout::{packed_offset, rounded_allocation_bytes, weight_name};
use super::*;
use crate::storage::fixtures::identity;

fn key(directory: &std::path::Path, file: &str, dtype: DType, tensor: &str) -> WeightKey {
    WeightKey {
        files: vec![identity(directory, file)],
        dtype,
        stored: dtype,
        layout: Layout::ROW_MAJOR,
        tensors: vec![tensor.to_owned()],
        shape: Shape::from((4, 8)),
        regions: vec![weights::Region::whole(tensor, &[4, 8])],
        provenance: None,
        residency: weights::Residency::Device,
    }
}

#[test]
fn a_changed_file_element_type_layout_or_region_changes_the_key() {
    let directory = tempfile::tempdir().unwrap();
    let root = directory.path();
    let base = key(root, "aaa", DType::BF16, "model.layers.0.mlp.up");

    // The same weight reached again is the same key.
    assert_eq!(
        storage_key(&base),
        storage_key(&key(root, "aaa", DType::BF16, "model.layers.0.mlp.up"))
    );

    // The same tensor read from another checkpoint file.
    assert_ne!(
        storage_key(&base),
        storage_key(&key(root, "bbb", DType::BF16, "model.layers.0.mlp.up"))
    );
    // The same file and tensor in another representation.
    assert_ne!(
        storage_key(&base),
        storage_key(&key(root, "aaa", DType::F32, "model.layers.0.mlp.up"))
    );
    // Another tensor of the same file.
    assert_ne!(
        storage_key(&base),
        storage_key(&key(root, "aaa", DType::BF16, "model.layers.0.mlp.down"))
    );
    // Another layout of the same bytes.
    let other = WeightKey {
        layout: Layout::new(Rows::Shuffled { gated: true }, Tiles::BlockMajorK),
        ..base.clone()
    };
    assert_ne!(storage_key(&base), storage_key(&other));
    // Other rows of the same tensor: another tensor-parallel rank's shard.
    let shard = WeightKey {
        regions: vec![weights::Region {
            tensor: "model.layers.0.mlp.up".to_owned(),
            extents: vec![8, 8],
            runs: vec![vec![(4, 4)], vec![(0, 8)]],
        }],
        ..base.clone()
    };
    assert_ne!(storage_key(&base), storage_key(&shard));
}

/// A rank's load publishes through its store on one thread while the engine reads the store
/// on another and the worker rebinds it at a boundary, all over the rank's one client.
#[test]
fn a_store_and_its_client_are_shared_by_the_threads_of_a_rank() {
    fn shared<T: Send + Sync>() {}
    shared::<WeightStore>();
    shared::<StorageClient>();
}

/// A weight's length is its shape's, and the Storage Server imports whole multiples of the
/// granularity: the allocation is the length rounded up, and a multiple stays as it is.
#[test]
fn a_weight_of_its_own_takes_its_length_rounded_up_to_the_granularity() {
    assert_eq!(rounded_allocation_bytes(0, 64), Some(0));
    assert_eq!(rounded_allocation_bytes(130, 64), Some(192));
    assert_eq!(rounded_allocation_bytes(128, 64), Some(128));
    assert_eq!(
        rounded_allocation_bytes(622_329_856, 2_097_152),
        Some(297 * 2_097_152)
    );
    assert_eq!(rounded_allocation_bytes(usize::MAX, 2_097_152), None);
}

/// Packed weights lie back to back at offsets a kernel can read from, and a weight that
/// replaces another lies at that weight's offset of an allocation where the range is free.
#[test]
fn a_packed_weight_lies_at_an_aligned_free_offset_of_its_allocation() {
    const ALLOCATION: usize = 1 << 21;

    // The offset of a weight of `length` bytes in an allocation whose weights take the
    // byte ranges `taken`, each a first byte and the byte past the last.
    let offset = |taken: &[[usize; 2]], length: usize, at: Option<usize>| {
        let taken: Vec<Range<usize>> = taken.iter().map(|[start, end]| *start..*end).collect();
        packed_offset(&taken, length, at, ALLOCATION)
    };

    // The first weight starts the allocation, and the next one follows at the alignment.
    assert_eq!(offset(&[], 64, None), Some(0));
    assert_eq!(offset(&[[0, 64]], 100, None), Some(256));
    assert_eq!(offset(&[[0, 64], [256, 356]], 8, None), Some(512));

    // A weight that does not fit behind what the allocation holds goes elsewhere, and one
    // that ends at the allocation's last byte fits.
    let nearly_full = [[0, ALLOCATION - 256]];
    assert_eq!(offset(&nearly_full, 257, None), None);
    assert_eq!(offset(&nearly_full, 256, None), Some(ALLOCATION - 256));

    // A replacement is placed where the weight it replaces lies, when nothing holds the
    // range there and the allocation holds the weight from there.
    assert_eq!(offset(&[], 64, Some(512)), Some(512));
    assert_eq!(offset(&[[0, 64]], 64, Some(512)), Some(512));
    assert_eq!(offset(&[[500, 600]], 64, Some(512)), None);
    assert_eq!(offset(&[], 64, Some(ALLOCATION - 32)), None);
}

#[test]
fn pack_entries_forget_retained_records_without_freeing_and_free_empty_ephemeral_packs() {
    let k1 = Key([1; 32]);
    let k2 = Key([2; 32]);

    let mut retained = PackEntries::Retained(vec![
        byte_tensor(k1, weight_name(&k1), 0, 64, Sharing::Shared),
        byte_tensor(k2, weight_name(&k2), 256, 64, Sharing::Shared),
    ]);
    assert!(!retained.retain_unforgotten(&BTreeSet::from([k1, k2])));
    match retained {
        PackEntries::Retained(tensors) => assert!(tensors.is_empty()),
        PackEntries::Ephemeral(_) => panic!("expected Retained variant"),
    }

    let mut ephemeral = PackEntries::Ephemeral(BTreeSet::from([k1, k2]));
    assert!(!ephemeral.retain_unforgotten(&BTreeSet::from([k1])));
    assert!(ephemeral.retain_unforgotten(&BTreeSet::from([k2])));
}

#[test]
fn rebind_watchers_trigger_live_borrowers_and_skip_dropped_watchers() {
    platform::background::run(platform::Admission::Immediate, |background| {
        use crate::process::control::host::CancelSignal;

        let live_a = Arc::new(CancelSignal::default());
        let live_b = Arc::new(CancelSignal::default());
        let dropped = Arc::new(CancelSignal::default());
        let weak_dropped = Arc::downgrade(&dropped);
        drop(dropped);

        let watchers = vec![
            (Arc::downgrade(&live_a), None),
            (weak_dropped, None),
            (Arc::downgrade(&live_b), None),
        ];

        assert!(!live_a.is_cancelled());
        assert!(!live_b.is_cancelled());
        notify_rebind_watchers(background, watchers, DeviceId(0));
        assert!(
            live_a.is_cancelled(),
            "live colocated borrower A must be cancelled before Storage::rebind"
        );
        assert!(
            live_b.is_cancelled(),
            "live colocated borrower B must be cancelled before Storage::rebind"
        );
    });
}

/// A remap of shared weights waits for a borrower launch admitted before it to finish
/// submitting, and admits no borrower launch until every address is mapped again (the remap
/// permits drop), so no borrower kernel is ever submitted against an unmapped address.
#[test]
fn a_rebind_waits_for_admitted_borrower_launches_and_holds_new_ones_off_until_remapped() {
    use std::time::Duration;

    use crate::process::control::host::CancelSignal;

    const SHORT: Duration = Duration::from_millis(100);
    const LONG: Duration = Duration::from_secs(10);

    // The sanitizer submits under a child signal of the one its store registered: both share
    // one gate.
    let registered = Arc::new(CancelSignal::default());
    let borrower = registered.child();

    // A launch admitted before the remap is still submitting.
    let admitted = borrower.remap_gate().launch();

    let (remapped_tx, remapped_rx) = crossbeam_channel::bounded(1);
    let watcher = Arc::downgrade(&registered);
    let remapper = platform::background::spawn(
        std::thread::Builder::new(),
        platform::Admission::Immediate,
        move |background| {
            let permits = notify_rebind_watchers(background, vec![(watcher, None)], DeviceId(0));
            remapped_tx.send(()).unwrap();
            permits
        },
    )
    .expect("the operating system starts a thread");
    assert!(
        remapped_rx.recv_timeout(SHORT).is_err(),
        "the remap must wait for the admitted launch to finish submitting"
    );
    drop(admitted);
    remapped_rx
        .recv_timeout(LONG)
        .expect("the remap proceeds once the admitted launch ends");
    let permits = remapper.join().unwrap();
    assert!(registered.is_cancelled() && borrower.is_cancelled());

    // While the remap holds its permits, a new borrower launch is not admitted.
    let (launched_tx, launched_rx) = crossbeam_channel::bounded(1);
    let gate = Arc::clone(borrower.remap_gate());
    let launcher = std::thread::spawn(move || {
        let permit = gate.launch();
        launched_tx.send(()).unwrap();
        drop(permit);
    });
    assert!(
        launched_rx.recv_timeout(SHORT).is_err(),
        "no borrower launch may be admitted while an address is unmapped"
    );
    drop(permits);
    launched_rx
        .recv_timeout(LONG)
        .expect("borrower launches resume once every address is mapped again");
    launcher.join().unwrap();
}

/// A remap and a multi-rank sanitizer step never deadlock on the driver gate: the step takes its
/// one launch permit before its shared `GroupHold`, so while a remap holds its permit and enters
/// the driver gate (`Storage::rebind`), the step waits on the remap gate holding no driver gate;
/// and once a step is admitted, every rank launches under the step's hold without asking the gate
/// again, so a remap that started meanwhile never strands a rank of a launched collective.
#[test]
fn a_remap_and_a_multi_rank_step_never_deadlock_on_the_driver_gate() {
    use std::sync::atomic::{AtomicUsize, Ordering};
    use std::time::Duration;

    use platform::driver_gate::{GroupMode, enter_driver_op};

    use crate::process::control::host::CancelSignal;
    use crate::process::control::sanitizer_slot::{SanitizerSlotAction, StepHold};

    const SHORT: Duration = Duration::from_millis(100);
    const LONG: Duration = Duration::from_secs(10);

    let cancel = Arc::new(CancelSignal::default());
    let gate = Arc::clone(cancel.remap_gate());

    // 1. A remap holds its permit and enters the driver gate while a step asks to be admitted:
    //    the step waits on the remap gate, so the remap's driver op enters at once.
    let remapping = gate.remap();
    let (admitted_tx, admitted_rx) = crossbeam_channel::bounded(1);
    let step_gate = Arc::clone(&gate);
    let stepper = std::thread::spawn(move || {
        let step = StepHold::acquire(Some(&step_gate), GroupMode::GraphSubmit);
        admitted_tx.send(()).unwrap();
        drop(step);
    });
    assert!(
        admitted_rx.recv_timeout(SHORT).is_err(),
        "a step is not admitted while a remap is in progress"
    );
    let (entered_tx, entered_rx) = crossbeam_channel::bounded(1);
    let rebinding = platform::background::spawn(
        std::thread::Builder::new(),
        platform::Admission::Immediate,
        move |background| {
            let op = enter_driver_op(background, "test_rebind");
            entered_tx.send(()).unwrap();
            drop(op);
            drop(remapping);
        },
    )
    .expect("the operating system starts a thread");
    entered_rx
        .recv_timeout(LONG)
        .expect("the remap's driver op must not wait on a step that holds no driver gate");
    rebinding.join().unwrap();
    admitted_rx
        .recv_timeout(LONG)
        .expect("the step is admitted once the remap ends");
    stepper.join().unwrap();

    // 2. An admitted two-rank step: a remap starts and waits, yet both ranks still launch under
    //    the step's hold, and the remap proceeds once the step ends.
    let step = Arc::new(StepHold::acquire(Some(&gate), GroupMode::GraphSubmit));
    let watcher = Arc::downgrade(&cancel);
    let (remapped_tx, remapped_rx) = crossbeam_channel::bounded(1);
    let remapper = platform::background::spawn(
        std::thread::Builder::new(),
        platform::Admission::Immediate,
        move |background| {
            let permits = notify_rebind_watchers(background, vec![(watcher, None)], DeviceId(0));
            remapped_tx.send(()).unwrap();
            drop(permits);
        },
    )
    .expect("the operating system starts a thread");
    assert!(
        remapped_rx.recv_timeout(SHORT).is_err(),
        "the remap waits for the admitted step"
    );
    let launched = Arc::new(AtomicUsize::new(0));
    let ranks: Vec<_> = (0..2)
        .map(|_| {
            let step = Arc::clone(&step);
            let gate = Arc::clone(&gate);
            let launched = Arc::clone(&launched);
            std::thread::spawn(move || {
                SanitizerSlotAction::new(None, GroupMode::GraphSubmit, move || {
                    launched.fetch_add(1, Ordering::AcqRel);
                    Ok(())
                })
                .guarded_by(gate)
                .execute_direct_under(Some(step))
            })
        })
        .collect();
    for rank in ranks {
        rank.join()
            .unwrap()
            .expect("each rank launches under the step's hold");
    }
    assert_eq!(launched.load(Ordering::Acquire), 2);
    drop(step);
    remapped_rx
        .recv_timeout(LONG)
        .expect("the remap proceeds once the step's hold drops");
    remapper.join().unwrap();
}

#[test]
fn host_mapped_residency_changes_weight_key_and_separates_storage_keys() {
    let directory = tempfile::tempdir().unwrap();
    let root = directory.path();
    let device = key(root, "aaa", DType::U8, "model.layers.1.engram.embed.weight");
    let host_mapped = WeightKey {
        residency: weights::Residency::HostMapped,
        ..device.clone()
    };

    assert_ne!(device, host_mapped);
    assert_ne!(storage_key(&device), storage_key(&host_mapped));
    assert!(
        !device.to_string().ends_with("|host_mapped"),
        "default device residency preserves legacy key text"
    );
    assert!(host_mapped.to_string().ends_with("|host_mapped"));

    let numa0 = storage::key::host_weight(&storage_key(&host_mapped), Some(0));
    let numa1 = storage::key::host_weight(&storage_key(&host_mapped), Some(1));
    let gpu0 = storage::key::device_weight(&storage_key(&device), &[0u8; 16]);
    assert_ne!(numa0, numa1);
    assert_ne!(numa0, gpu0);
}

#[test]
fn load_config_host_mapped_weights_defaults_off_and_deserializes() {
    let default = proto::config::LoadConfig::default();
    assert!(!default.host_mapped_weights);
    assert_eq!(default.format, "safetensors");

    let enabled: proto::config::LoadConfig = toml::from_str("host_mapped_weights = true").unwrap();
    assert!(enabled.host_mapped_weights);
    assert_eq!(enabled.format, "safetensors");
}

#[test]
fn write_host_memfd_populates_shared_mapping_round_trip() {
    use std::os::fd::FromRawFd;

    let name = std::ffi::CString::new("host-mapped-weight-test").unwrap();
    // SAFETY: valid NUL-terminated name, flags = MFD_CLOEXEC.
    let raw = unsafe { libc::memfd_create(name.as_ptr(), libc::MFD_CLOEXEC) };
    assert!(raw >= 0, "memfd_create failed");
    // SAFETY: `raw` is a fresh owned fd from `memfd_create`.
    let fd = unsafe { OwnedFd::from_raw_fd(raw) };
    let alloc_bytes = 8192usize;
    let payload: Vec<u8> = (0..4096u32).map(|i| (i % 251) as u8).collect();
    // SAFETY: `fd` is a valid resizable memfd.
    let rc = unsafe {
        libc::ftruncate(
            std::os::fd::AsRawFd::as_raw_fd(&fd),
            alloc_bytes as libc::off_t,
        )
    };
    assert_eq!(rc, 0);

    super::publish::write_host_memfd(&fd, alloc_bytes, &payload).unwrap();

    let mut read_back = vec![0u8; payload.len()];
    std::fs::File::from(fd)
        .read_exact_at(&mut read_back, 0)
        .unwrap();
    assert_eq!(read_back, payload);
}
