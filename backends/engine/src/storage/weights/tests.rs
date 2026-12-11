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
    notify_rebind_watchers(watchers, DeviceId(0));
    assert!(
        live_a.is_cancelled(),
        "live colocated borrower A must be cancelled before Storage::rebind"
    );
    assert!(
        live_b.is_cancelled(),
        "live colocated borrower B must be cancelled before Storage::rebind"
    );
}
