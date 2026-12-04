use nn::{DType, Layout, Rows, Tiles};

use super::*;
use crate::memory::fixtures::identity;

fn key(directory: &std::path::Path, file: &str, dtype: DType, tensor: &str) -> WeightKey {
    WeightKey {
        files: vec![identity(directory, file)],
        dtype,
        stored: dtype,
        layout: Layout::ROW_MAJOR,
        tensors: vec![tensor.to_owned()],
        shape: Shape::from((4, 8)),
        regions: vec![nn::Region::whole(tensor, &[4, 8])],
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
        regions: vec![nn::Region {
            tensor: "model.layers.0.mlp.up".to_owned(),
            extents: vec![8, 8],
            runs: vec![vec![(4, 4)], vec![(0, 8)]],
        }],
        ..base.clone()
    };
    assert_ne!(storage_key(&base), storage_key(&shard));
}

/// A load beside the weights the server retains takes room for the others alone: a
/// retained weight is mapped, a weight the load reaches twice is published once, and a table
/// the model writes is allocated whatever the server retains.
#[test]
fn a_load_takes_room_for_the_weights_the_server_does_not_retain() {
    let directory = tempfile::tempdir().unwrap();
    let root = directory.path();
    let up = key(root, "aaa", DType::BF16, "model.layers.0.mlp.up");
    let down = key(root, "aaa", DType::BF16, "model.layers.0.mlp.down");
    let gate = key(root, "aaa", DType::BF16, "model.layers.0.mlp.gate");
    let table = key(root, "aaa", DType::F32, "model.rotary.cos");
    let loads = vec![
        (up.clone(), false, 64),
        (down.clone(), false, 64),
        (up.clone(), false, 64),
        (gate.clone(), false, 64),
        (table.clone(), true, 32),
    ];

    let retained: BTreeSet<Key> = [storage_key(&down)].into_iter().collect();
    let added = unretained(&loads, &retained, storage_key);
    let named: Vec<(&WeightKey, bool)> = added
        .iter()
        .map(|(key, writable, _)| (key, *writable))
        .collect();
    assert_eq!(named, [(&up, false), (&gate, false), (&table, true)]);

    // Every weight retained leaves the table alone.
    let retained: BTreeSet<Key> = [&up, &down, &gate].into_iter().map(storage_key).collect();
    let added = unretained(&loads, &retained, storage_key);
    assert_eq!(added, [(table, true, 32)]);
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
    assert_eq!(allocation_bytes(130, 64), Some(192));
    assert_eq!(allocation_bytes(128, 64), Some(128));
    assert_eq!(
        allocation_bytes(622_329_856, 2_097_152),
        Some(297 * 2_097_152)
    );
    assert_eq!(allocation_bytes(usize::MAX, 2_097_152), None);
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
