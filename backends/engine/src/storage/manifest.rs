//! The weights manifest a rank retains beside its weights, and the layout of a weight's bytes it
//! states.
//!
//! A weight's key ([`weights::WeightKey`]) is its logical identity and its regions, so the key alone
//! states where each logical element of each tensor lies in the weight's bytes: the regions'
//! local tensors back to back, row-major, in the key's order, arranged in the key's layout. This
//! module states that as the copy manifest's vocabulary ([`storage::manifest`]): one
//! [`StorageLayout`] per weight, a [`Field`] per region.
//!
//! - A field names its logical tensor as `<tensor>#<fingerprint>/data`: the checkpoint tensor's
//!   name and the digest of what determines its values in the element type of those values
//!   ([`weights::WeightKey::fingerprint`]). Two fields of one name hold the same values at the same
//!   logical indices, in whatever region and layout each holds them.
//! - A row-major weight's fields are affine: each region's local tensor at its byte offset.
//! - A row-major weight that holds a checkpoint's BF16 values widened to F32
//!   ([`weights::WeightKey::widened`]) names its tensors by their BF16 values, as a BF16 copy of them
//!   does, and states its fields encoded in [`WIDENED`]: the weight is one group whose canonical
//!   form holds each value as BF16, the upper half of its F32 element. A BF16 copy of the tensors
//!   is then its source and a BF16 target reads its values from it, each converting through the
//!   canonical form; the F32 element's lower half is zero, so either way is exact.
//! - A weight of another layout ([`weights::Layout`]) is encoded: its bytes are a function of the
//!   whole weight, and each field states its region's affine place in the weight's canonical
//!   form, the row-major bytes [`weights::canonical`] converts the weight to and [`weights::arrange`]
//!   converts back. A layout converts each matrix of a weight (its last two axes; every leading
//!   axis a stack of them) on its own, so the encoding group is one matrix: the fields of the
//!   regions it holds, stored in the matrix's bytes at its place in the weight, and named by what
//!   it holds (each field's tensor, its indices and its place) in its layout and extents. An
//!   equal matrix of another weight, as an expert a change of expert parallelism moves whole, is
//!   then the same encoded group, which the copy manifest copies as it is stored. A weight whose
//!   regions cross a matrix's bounds (a stack read from one checkpoint tensor) is one group.
//!
//! A rank's manifest ([`text`]) lists every weight it retains on one device as a storage of one
//! chunk: the weight's bytes, under the key the Storage Server retains this GPU's copy by, which
//! names the weight's bytes alone whether it has an allocation of its own or shares one with
//! other small weights. It is JSON text in host storage under the name
//! [`storage::manifest::weights::NAME`], which [`storage::manifest::weights::sources`] reads as
//! the source epoch of a copy manifest.

use std::collections::{BTreeMap, HashMap};

use storage::Key;
use storage::manifest::weights::{Fingerprints, RetainedStorage, VERSION};
use storage::manifest::{
    Binding, Canonical, Chunk, Encoding, Field, IndexRange, Logical, Segment, Storage,
    StorageLayout,
};
use weights::{Layout, Region, WeightKey};

use crate::error::{Error, Result};

/// The encoding of the fields of a weight that holds BF16 values widened to F32: each F32 element
/// is its BF16 value in its upper (little-endian: second) two bytes and zeros in its lower two,
/// and its canonical form is the BF16 values, row-major.
pub(crate) const WIDENED: &str = "widened-bfloat16";

/// The name a field of a region of the logical tensor `tensor` gives it: the tensor's name and
/// `fingerprint`, the hexadecimal digest of what determines its values in the weight that holds
/// the region ([`weights::WeightKey::fingerprint`]).
fn tensor_id(tensor: &str, fingerprint: &str) -> String {
    format!("{tensor}#{fingerprint}")
}

/// The hexadecimal fingerprint of every logical tensor the regions of `key` hold, each computed
/// once ([`weights::WeightKey::fingerprints`]).
fn hex_fingerprints(key: &WeightKey) -> HashMap<&str, String> {
    key.fingerprints()
        .into_iter()
        .map(|(tensor, fingerprint)| (tensor, hex(&fingerprint)))
        .collect()
}

/// Every field's tensor of `storage`, a weight's storage ([`storage()`]), with its fingerprint, as
/// [`fingerprints`] states them for the weight: a field names its tensor by [`tensor_id`]
/// followed by `/data`, and a tensor id ends in the fingerprint after its last `#`, so the
/// fingerprints are read from the names without hashing the weight again, and borrowed from
/// them.
pub(crate) fn stated_fingerprints(storage: &Storage) -> impl Iterator<Item = (&str, &str)> + '_ {
    storage.layout.fields.iter().filter_map(|field| {
        let id = field.tensor.strip_suffix("/data")?;
        let (_, fingerprint) = id.rsplit_once('#')?;
        Some((id, fingerprint))
    })
}

/// The fingerprints of one or more ranks' tensors by their identifiers ([`fingerprints`]), as
/// the borrowed view a selection of retained sources reads (`storage::manifest::weights::sources`).
pub(crate) fn view<'a>(
    fingerprints: impl IntoIterator<Item = &'a BTreeMap<String, String>>,
) -> Fingerprints<'a> {
    fingerprints
        .into_iter()
        .flatten()
        .map(|(tensor, fingerprint)| (tensor.as_str(), fingerprint.as_str()))
        .collect()
}

/// `bytes` in lowercase hexadecimal. A rank's manifest names every field by a digest (hundreds
/// of thousands for a checkpoint of one module an expert), so each byte is two table lookups
/// rather than a formatted string of its own.
fn hex(bytes: &[u8]) -> String {
    const DIGITS: &[u8; 16] = b"0123456789abcdef";

    let mut text = String::with_capacity(bytes.len() * 2);
    for byte in bytes {
        text.push(char::from(DIGITS[usize::from(byte >> 4)]));
        text.push(char::from(DIGITS[usize::from(byte & 0x0f)]));
    }
    text
}

/// The row-major strides, in elements, of a tensor of `shape`.
fn row_major(shape: &[u64]) -> Vec<u64> {
    let mut strides = vec![1; shape.len()];
    for axis in (0..shape.len().saturating_sub(1)).rev() {
        strides[axis] = strides[axis + 1] * shape[axis + 1];
    }
    strides
}

/// The logical part `region` is: per axis, its runs at their local positions. No partition is
/// declared for any axis, so a storage is never cut into chunks along one: a weight is one
/// chunk.
fn logical(region: &Region) -> Logical {
    let segments = region
        .runs
        .iter()
        .map(|runs| {
            let mut local = 0;
            runs.iter()
                .map(|&(start, count)| {
                    let segment = Segment {
                        span: IndexRange::range(start, count),
                        local,
                    };
                    local += count;
                    segment
                })
                .collect()
        })
        .collect();

    Logical {
        shape: region.extents.clone(),
        dims: (0..region.extents.len())
            .map(|axis| format!("axis{axis}"))
            .collect(),
        units: vec![0; region.extents.len()],
        segments,
    }
}

/// The layout of the bytes of the weight `key`: one field per region, affine for a row-major
/// weight and encoded in its layout otherwise (module documentation).
///
/// # Errors
///
/// When the key's element type has no whole-byte element, or its regions do not hold the
/// elements of the extents it is read in.
pub(crate) fn layout(key: &WeightKey) -> Result<StorageLayout> {
    let element = ops::abi::bytes(key.dtype).ok_or_else(|| {
        Error::Unsupported(format!(
            "a weight of {} has no whole-byte element",
            ops::abi::name(key.dtype)
        ))
    })?;
    let numel: u64 = key.regions.iter().map(Region::numel).sum();
    if numel != key.shape.elem_count() as u64 {
        return Err(Error::Invalid(format!(
            "the regions of {key} hold {numel} elements, not the {} it is read as",
            key.shape.elem_count()
        )));
    }

    let held: Vec<u64> = key
        .layout
        .extents(key.shape.dims())
        .into_iter()
        .map(|extent| extent as u64)
        .collect();
    let bytes = held.iter().product::<u64>() * element;

    // Each region's local tensor, back to back from the weight's first byte in the canonical
    // (row-major) form.
    let fingerprints = hex_fingerprints(key);
    let mut offset = 0;
    let mut placed = Vec::with_capacity(key.regions.len());
    for region in &key.regions {
        let local = region.local();
        let id = tensor_id(&region.tensor, &fingerprints[region.tensor.as_str()]);
        let field = Field {
            tensor: format!("{id}/data"),
            source: region.tensor.clone(),
            dtype: ops::abi::name(key.dtype).to_owned(),
            element,
            offset,
            strides: row_major(&local),
            shape: local,
            logical: logical(region),
            encoding: Encoding::Affine,
        };
        offset += region.numel() * element;
        placed.push(field);
    }
    let fields = if key.layout == Layout::ROW_MAJOR && key.widened() {
        widened(bytes, placed)
    } else if key.layout == Layout::ROW_MAJOR {
        placed
    } else {
        encoded(key, &held, element, placed)
    };
    let layout = StorageLayout { bytes, fields };
    layout
        .validate()
        .map_err(|error| Error::Invariant(format!("the layout of {key}: {error}")))?;
    Ok(layout)
}

/// The affine fields `placed` of a row-major weight of `bytes` bytes that holds BF16 values widened
/// to F32, as the fields of one group in [`WIDENED`]: each field's stored bytes are the whole
/// weight's, and its canonical place is its region's row-major place among the BF16 values.
fn widened(bytes: u64, placed: Vec<Field>) -> Vec<Field> {
    let f32_bytes = ops::abi::bytes(weights::DType::F32).unwrap_or(4);
    let bf16_bytes = ops::abi::bytes(weights::DType::BF16).unwrap_or(2);

    // The group is named by what it holds, as an encoded matrix is: two weights holding the same
    // regions of the same values are one group, which a copy moves as stored.
    let mut digest = storage::key::Digest::new(b"hlse/widened-weight");
    for field in &placed {
        digest.text(&format!(
            "{}@{}:{:?}",
            field.tensor, field.offset, field.logical.segments
        ));
    }
    let group = hex(&digest.finish());

    placed
        .into_iter()
        .map(|field| {
            let canonical = Canonical {
                offset: field.offset / f32_bytes * bf16_bytes,
                shape: field.shape.clone(),
                strides: field.strides.clone(),
                logical: field.logical.clone(),
                dtype: ops::abi::name(weights::DType::BF16).to_owned(),
                element: bf16_bytes,
                parameters: serde_json::Value::Null,
            };
            Field {
                offset: 0,
                shape: vec![bytes / f32_bytes],
                strides: vec![1],
                encoding: Encoding::Encoded {
                    name: WIDENED.to_owned(),
                    group: group.clone(),
                    canonical: Some(Box::new(canonical)),
                },
                ..field
            }
        })
        .collect()
}

/// The fields `placed` (each region's affine place in the canonical form of the weight `key`, of
/// `element`-byte elements held in extents `held`) as the encoded fields of the weight's matrices
/// (module documentation): each field's stored bytes are its matrix's, and its canonical place is
/// within that matrix. A weight with a region across a matrix's bounds is one matrix.
fn encoded(key: &WeightKey, held: &[u64], element: u64, placed: Vec<Field>) -> Vec<Field> {
    let dims: Vec<u64> = key
        .shape
        .dims()
        .iter()
        .map(|extent| *extent as u64)
        .collect();
    let split = dims.len().saturating_sub(2);

    // The unit each group is: a matrix (its canonical and its stored bytes, its stored extents
    // and its logical extents) when every field lies within one, or else the whole weight.
    let matrix_canonical = dims[split..].iter().product::<u64>() * element;
    let within = |field: &Field| {
        let end = field.offset + field.shape.iter().product::<u64>() * element;
        field.offset / matrix_canonical == (end - 1) / matrix_canonical
    };
    let (canonical_bytes, stored_bytes, stored, logical) =
        if split > 0 && matrix_canonical > 0 && placed.iter().all(within) {
            let stored = held[split..].to_vec();
            let bytes = stored.iter().product::<u64>() * element;
            (matrix_canonical, bytes, stored, dims[split..].to_vec())
        } else {
            let whole = dims.iter().product::<u64>() * element;
            (whole, 0, held.to_vec(), dims.clone())
        };
    let unit = |field: &Field| field.offset / canonical_bytes.max(1);

    // Each unit's group: what it holds (each field's tensor, place and indices), in its layout
    // and logical extents.
    let mut contents: BTreeMap<u64, Vec<String>> = BTreeMap::new();
    for field in &placed {
        contents.entry(unit(field)).or_default().push(format!(
            "{}@{}:{:?}",
            field.tensor,
            field.offset - unit(field) * canonical_bytes,
            field.logical.segments
        ));
    }
    let groups: BTreeMap<u64, String> = contents
        .into_iter()
        .map(|(unit, contents)| {
            let mut digest = storage::key::Digest::new(b"hlse/weight-matrix");
            digest.text(&key.layout.to_string());
            digest.numbers(&logical);
            for content in &contents {
                digest.text(content);
            }
            (unit, hex(&digest.finish()))
        })
        .collect();

    placed
        .into_iter()
        .map(|field| {
            let unit = unit(&field);
            // The stored bytes are the unit's, in its layout; the region is affine in the unit's
            // canonical form only.
            let canonical = Canonical {
                offset: field.offset - unit * canonical_bytes,
                shape: field.shape,
                strides: field.strides,
                logical: field.logical.clone(),
                dtype: field.dtype.clone(),
                element,
                parameters: serde_json::json!({ "shape": logical }),
            };
            Field {
                tensor: field.tensor,
                source: field.source,
                dtype: field.dtype,
                element,
                offset: unit * stored_bytes,
                shape: stored.clone(),
                strides: row_major(&stored),
                logical: field.logical,
                encoding: Encoding::Encoded {
                    name: key.layout.to_string(),
                    group: groups[&unit].clone(),
                    canonical: Some(Box::new(canonical)),
                },
            }
        })
        .collect()
}

/// The storage the weight `key` is, retained on a GPU under `record`: its layout, in one chunk
/// of its bytes. The chunk's bytes are the record's own from its first, wherever the record lies
/// in the allocation that holds it (an allocation of its own, or one shared with other small
/// weights): a region of a retained tensor counts its offsets from the tensor's first byte.
///
/// # Errors
///
/// As [`layout`].
pub(crate) fn storage(key: &WeightKey, record: Key) -> Result<Storage> {
    let layout = layout(key)?;
    let chunk = Chunk {
        offset: 0,
        length: layout.bytes,
        key: record,
        storage_offset: 0,
        binding: Binding::Rank,
    };
    Ok(Storage {
        layout,
        chunks: vec![chunk],
    })
}

/// The text of the manifest of the weights `retained` of one device, each its key and its
/// storage ([`storage`]): the manifest's version, every field's tensor with its fingerprint,
/// and the storages, in the order given.
///
/// # Errors
///
/// When the manifest cannot be encoded.
pub(crate) fn text(retained: &[(&WeightKey, Storage)]) -> Result<String> {
    let fingerprints = fingerprints(retained.iter().map(|(key, _)| *key));
    let storages: Vec<RetainedStorage> = retained
        .iter()
        .map(|(_, storage)| RetainedStorage {
            device: Some(0),
            storage: storage.clone(),
        })
        .collect();

    serde_json::to_string(&serde_json::json!({
        "version": VERSION,
        "fingerprints": fingerprints,
        "storages": storages,
    }))
    .map_err(|error| Error::Invariant(format!("encoding a weights manifest: {error}")))
}

/// Every field's tensor of the weights `keys` with its fingerprint, as a manifest states them
/// and [`storage::manifest::weights::sources`] selects source fields by.
pub(crate) fn fingerprints<'k>(
    keys: impl IntoIterator<Item = &'k WeightKey>,
) -> BTreeMap<String, String> {
    let mut fingerprints = BTreeMap::new();
    for key in keys {
        for (tensor, fingerprint) in hex_fingerprints(key) {
            fingerprints.insert(tensor_id(tensor, &fingerprint), fingerprint);
        }
    }
    fingerprints
}

/// The key the manifest of the weights retained under `records`, in the manifest's order, is
/// retained under: the digest of the manifest's [`VERSION`] and of those records.
///
/// A record is the digest of a weight's whole key and of the GPU its copy lies on
/// (`storage::key::device_weight`), and the manifest's text ([`text`]) states nothing but what
/// those keys determine, in the form its version names. Equal records under one version are
/// therefore one manifest, whatever process stated it: a rank whose weights did not change
/// finds the manifest an earlier epoch retains under this key and retains it again, without
/// stating its text anew.
pub(crate) fn key(records: impl IntoIterator<Item = Key>) -> Key {
    let mut digest = storage::key::Digest::new(b"hlse-weights-manifest");
    digest.number(VERSION);
    for record in records {
        digest.bytes(&record.0);
    }
    digest.key()
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeMap;

    use ::weights::{
        Checkpoint, CheckpointLoader, DType, Layout, PartBlock, Shape, WeightLoader as _,
        WeightSource,
    };
    use nn_testing::{CpuWeights, stored, write_checkpoint};
    use storage::manifest::weights::{self, NAME};
    use storage::manifest::{Epoch, Gpu, Manifest, Rank, Request, Space};
    use storage::protocol::{
        Link, LinkBandwidth, LinkEnd, Listing, Retainer, Sharing, TensorListing, TransferListing,
    };
    use storage::{Location, Scope};

    use super::*;
    use crate::storage::weights::storage_key;

    /// Query rows, key and value rows, output projection and norm of a model of hidden width 8,
    /// whose two query heads and two key-value heads of 4 channels split across tensor-parallel
    /// ranks.
    const TENSORS: [(&str, [usize; 2]); 4] =
        [("q", [8, 8]), ("k", [8, 8]), ("v", [8, 8]), ("o", [8, 8])];

    fn checkpoint(directory: &std::path::Path) -> Checkpoint {
        let mut tensors: Vec<(&str, Vec<usize>, Vec<f32>)> = TENSORS
            .iter()
            .enumerate()
            .map(|(index, (name, dims))| {
                let values = (0..64).map(|value| (index * 64 + value) as f32).collect();
                (*name, dims.to_vec(), values)
            })
            .collect();
        tensors.push(("norm", vec![8], (0..8).map(|value| value as f32).collect()));
        write_checkpoint(directory, &[&stored(DType::BF16, &tensors)]);
        Checkpoint::open(directory).unwrap()
    }

    /// The rows `first..first + count` of the `[8, 8]` tensor `name`.
    fn rows(name: &str, first: u64, count: u64) -> (String, PartBlock) {
        let block = PartBlock {
            start: first * 8,
            rows: count,
            columns: 8,
            row_stride: 8,
        };
        (name.to_owned(), block)
    }

    /// The weights rank `rank` of `degree` tensor-parallel ranks loads, in a stable order: its
    /// query, key and value rows as one projection, its columns of the output projection read a
    /// row at a time, and the whole norm.
    fn rank_keys(checkpoint: &Checkpoint, degree: u64, rank: u64) -> Vec<WeightKey> {
        let store = CpuWeights::new();
        let loader = CheckpointLoader::new(checkpoint, &store, None);
        let share = 8 / degree;
        let first = rank * share;

        let qkv = WeightSource::Blocks {
            parts: ["q", "k", "v"]
                .into_iter()
                .map(|name| rows(name, first, share))
                .collect(),
            shape: Shape::from((3 * share as usize, 8)),
        };
        let columns = WeightSource::Blocks {
            parts: (0..8)
                .map(|row| {
                    let block = PartBlock {
                        start: row * 8 + first,
                        rows: 1,
                        columns: share,
                        row_stride: 8,
                    };
                    ("o".to_owned(), block)
                })
                .collect(),
            shape: Shape::from((8, share as usize)),
        };
        let norm = WeightSource::Region {
            tensor: "norm".to_owned(),
            start: 0,
            shape: Shape::from(8),
        };
        for source in [qkv, columns, norm] {
            let shape = match &source {
                WeightSource::Blocks { shape, .. } | WeightSource::Region { shape, .. } => {
                    shape.clone()
                }
                _ => unreachable!(),
            };
            loader
                .load("weight", &source, Layout::ROW_MAJOR, &shape, None, false)
                .unwrap();
        }

        let mut keys = store.keys();
        keys.sort_by_key(ToString::to_string);
        keys
    }

    fn gpu(index: usize) -> Gpu {
        [index as u8 + 1; 16]
    }

    /// The links between `gpus` GPUs, a copy within one GPU faster than one between two.
    fn links(gpus: usize) -> Vec<LinkBandwidth> {
        let mut links = Vec::new();
        for source in 0..gpus {
            for target in 0..gpus {
                links.push(LinkBandwidth {
                    link: Link {
                        source: LinkEnd::Device { gpu: gpu(source) },
                        destination: LinkEnd::Device { gpu: gpu(target) },
                    },
                    bytes_per_second: if source == target { 4 << 40 } else { 4 << 38 },
                });
            }
        }
        links
    }

    /// The key the copy of `key` on `gpu` is retained under, as a store publishes it.
    fn record(key: &WeightKey, gpu: Gpu) -> Key {
        storage::key::device_weight(&storage_key(key), &gpu)
    }

    /// A tensor of the listing, retained by epoch 1 of the deployment `model`.
    fn listed(key: Key, name: &str, location: Location) -> TensorListing {
        let scope = Scope {
            deployment: "model".into(),
            group: "model".into(),
            rank: 0,
        };
        TensorListing {
            key,
            name: name.into(),
            scopes: vec![scope.clone()],
            retainers: vec![Retainer { scope, epoch: 1 }],
            location,
            storage_bytes: 0,
            dtype: "uint8".into(),
            shape: vec![0],
            access: Sharing::Shared,
            writer: None,
            publisher: 1,
            private: false,
        }
    }

    /// The source epoch the manifests of `ranks` (each a GPU and the keys it retains there)
    /// make, read back as a target's ranks read them ([`weights::sources`]), the fingerprints
    /// being those of every key of `model`.
    fn sources(ranks: &[(Gpu, Vec<WeightKey>)], model: &[WeightKey]) -> Epoch {
        let mut tensors = Vec::new();
        let mut manifests = BTreeMap::new();
        for (gpu, keys) in ranks {
            let retained: Vec<(&WeightKey, Storage)> = keys
                .iter()
                .map(|key| (key, storage(key, record(key, *gpu)).unwrap()))
                .collect();
            for key in keys {
                tensors.push(listed(
                    record(key, *gpu),
                    "weight",
                    Location::Device { gpu: *gpu },
                ));
            }
            let text = text(&retained).unwrap();
            let manifest = super::key(keys.iter().map(|key| record(key, *gpu)));
            tensors.push(listed(manifest, NAME, Location::Host { numa_node: None }));
            manifests.insert(manifest, text);
        }
        let listing = Listing {
            tensors,
            transfer: Some(TransferListing {
                pid: 1,
                bandwidths: storage::protocol::Bandwidths {
                    links: links(4),
                    ends: Vec::new(),
                    reads: Vec::new(),
                    pools: Vec::new(),
                    rows: Vec::new(),
                },
                task_ns: None,
                platform: None,
                contexts: Vec::new(),
                tasks: Vec::new(),
            }),
            ..Default::default()
        };
        let fingerprints: BTreeMap<String, String> = model
            .iter()
            .flat_map(|key| {
                hex_fingerprints(key)
                    .into_iter()
                    .map(|(tensor, fingerprint)| (tensor_id(tensor, &fingerprint), fingerprint))
                    .collect::<Vec<_>>()
            })
            .collect();

        let read = |key: Key| Ok::<_, ()>(manifests.get(&key).cloned());
        weights::sources(&listing, "model", Some(&[1]), &view([&fingerprints]), read)
            .unwrap()
            .unwrap()
            .epoch
    }

    /// The bytes of the weight `key` its layout states: each region's elements of the checkpoint
    /// tensor, row-major, back to back.
    fn image(checkpoint: &Checkpoint, key: &WeightKey) -> Vec<u8> {
        let mut bytes = Vec::new();
        for region in &key.regions {
            let stored = checkpoint.read(&region.tensor).unwrap();
            // A vector is a matrix of one row.
            let (rows, columns) = match region.runs.as_slice() {
                [columns] => (vec![(0, 1)], columns),
                [rows, columns] => (rows.clone(), columns),
                other => panic!("a region of {} axes", other.len()),
            };
            let width = *region.extents.last().unwrap() as usize;
            for (first, count) in rows {
                for row in first..first + count {
                    for &(column, count) in columns {
                        let at = (row as usize * width + column as usize) * 2;
                        bytes.extend_from_slice(&stored[at..at + count as usize * 2]);
                    }
                }
            }
        }
        bytes
    }

    /// The target's storages after the copies and fills of `manifest` from the source images.
    fn apply(request: &Request, manifest: &Manifest, source: &[Vec<Vec<u8>>]) -> Vec<Vec<Vec<u8>>> {
        assert!(
            manifest.stagings.is_empty(),
            "row-major weights convert nothing"
        );
        let mut target: Vec<Vec<Vec<u8>>> = request
            .target
            .ranks
            .iter()
            .map(|rank| {
                rank.storages
                    .iter()
                    .map(|storage| vec![0xAB; storage.layout.bytes as usize])
                    .collect()
            })
            .collect();
        for copy in &manifest.copies {
            let (Space::Storage { storage: from }, Space::Storage { storage: to }) =
                (copy.source.space, copy.target.space)
            else {
                panic!("a copy between storages");
            };
            for row in 0..copy.rows {
                let at = (copy.source.offset + row * copy.source_pitch) as usize;
                let bytes = &source[copy.source.rank as usize][from as usize]
                    [at..at + copy.length as usize];
                let at = (copy.target.offset + row * copy.target_pitch) as usize;
                target[copy.target.rank as usize][to as usize][at..at + bytes.len()]
                    .copy_from_slice(bytes);
            }
        }
        target
    }

    #[test]
    fn a_rank_maps_every_weight_its_manifest_lists_on_its_own_gpu() {
        let directory = tempfile::tempdir().unwrap();
        let checkpoint = checkpoint(directory.path());
        let ranks: Vec<(Gpu, Vec<WeightKey>)> = (0..2)
            .map(|rank| (gpu(rank as usize), rank_keys(&checkpoint, 2, rank)))
            .collect();
        let model: Vec<WeightKey> = ranks.iter().flat_map(|(_, keys)| keys.clone()).collect();
        let source = sources(&ranks, &model);

        // The same configuration again on the same GPUs: a cold load's keys, retained on each
        // GPU under that GPU's copy.
        let target = Epoch {
            ranks: ranks
                .iter()
                .map(|(gpu, keys)| Rank {
                    gpu: Some(*gpu),
                    storages: keys
                        .iter()
                        .map(|key| storage(key, record(key, *gpu)).unwrap())
                        .collect(),
                })
                .collect(),
        };
        let request = Request {
            source,
            target,
            gpus: vec![gpu(0), gpu(1)],
            bandwidths: storage::protocol::Bandwidths {
                links: links(4),
                ends: Vec::new(),
                reads: Vec::new(),
                pools: Vec::new(),
                rows: Vec::new(),
            },
            task_ns: 0,
        };
        let manifest = Manifest::compute(&request).unwrap();

        assert_eq!(manifest.mappings.len(), 6);
        assert!(manifest.copies.is_empty() && manifest.missing.is_empty());

        // A host whose Transfer Server measured no link maps them all the same.
        let uncalibrated = Request {
            bandwidths: storage::protocol::Bandwidths {
                links: Vec::new(),
                ends: Vec::new(),
                reads: Vec::new(),
                pools: Vec::new(),
                rows: Vec::new(),
            },
            ..request
        };
        let manifest = Manifest::compute(&uncalibrated).unwrap();
        assert_eq!(manifest.mappings.len(), 6);
        assert!(manifest.copies.is_empty() && manifest.missing.is_empty());
    }

    /// The fingerprints a rank's storages state are those its weights' keys hash to, so a
    /// reader of the storages selects the same retained sources as one that hashes the keys.
    #[test]
    fn storages_state_the_fingerprints_of_their_weights() {
        let directory = tempfile::tempdir().unwrap();
        let checkpoint = checkpoint(directory.path());
        let keys: Vec<WeightKey> = (0..4)
            .flat_map(|rank| rank_keys(&checkpoint, 4, rank))
            .collect();
        let stated: BTreeMap<String, String> = keys
            .iter()
            .map(|key| storage(key, storage_key(key)).unwrap())
            .flat_map(|storage| {
                stated_fingerprints(&storage)
                    .map(|(tensor, fingerprint)| (tensor.to_owned(), fingerprint.to_owned()))
                    .collect::<Vec<_>>()
            })
            .collect();
        assert_eq!(stated, fingerprints(&keys));
    }

    #[test]
    fn another_tensor_parallel_degree_copies_every_weight_from_the_gpus_holding_it() {
        let directory = tempfile::tempdir().unwrap();
        let checkpoint = checkpoint(directory.path());
        let ranks: Vec<(Gpu, Vec<WeightKey>)> = (0..2)
            .map(|rank| (gpu(rank as usize), rank_keys(&checkpoint, 2, rank)))
            .collect();
        let targets: Vec<Vec<WeightKey>> =
            (0..4).map(|rank| rank_keys(&checkpoint, 4, rank)).collect();
        let model: Vec<WeightKey> = targets.iter().flatten().cloned().collect();
        let source = sources(&ranks, &model);

        // Four ranks on GPUs the manifest assigns: no key of theirs is retained yet.
        let target = Epoch {
            ranks: targets
                .iter()
                .map(|keys| Rank {
                    gpu: None,
                    storages: keys
                        .iter()
                        .map(|key| storage(key, storage_key(key)).unwrap())
                        .collect(),
                })
                .collect(),
        };
        let request = Request {
            source,
            target,
            gpus: (0..4).map(gpu).collect(),
            bandwidths: storage::protocol::Bandwidths {
                links: links(4),
                ends: Vec::new(),
                reads: Vec::new(),
                pools: Vec::new(),
                rows: Vec::new(),
            },
            task_ns: 0,
        };
        let manifest = Manifest::compute(&request).unwrap();

        // Every byte comes from a source GPU, none from the checkpoint.
        assert!(manifest.missing.is_empty(), "{:?}", manifest.missing);
        let images: Vec<Vec<Vec<u8>>> = request
            .source
            .ranks
            .iter()
            .map(|rank| {
                rank.storages
                    .iter()
                    .map(|held| {
                        let key = ranks
                            .iter()
                            .flat_map(|(_, keys)| keys)
                            .find(|key| layout(key).unwrap() == held.layout)
                            .unwrap();
                        image(&checkpoint, key)
                    })
                    .collect()
            })
            .collect();
        let expected: Vec<Vec<Vec<u8>>> = targets
            .iter()
            .map(|keys| keys.iter().map(|key| image(&checkpoint, key)).collect())
            .collect();
        assert_eq!(apply(&request, &manifest, &images), expected);
    }

    /// The stack of experts `names` (each an `[8, 8]` tensor of [`checkpoint`], read as a matrix
    /// of 32 rows of 2, the fewest rows the layout takes) a rank of an expert-parallel group loads
    /// whole, in a layout whose shuffle interleaves each matrix's halves.
    fn expert_stack(checkpoint: &Checkpoint, names: &[&str]) -> WeightKey {
        let store = CpuWeights::new();
        let loader = CheckpointLoader::new(checkpoint, &store, None);
        let shape = Shape::from((names.len(), 32, 2));
        let source = WeightSource::Blocks {
            parts: names.iter().map(|name| rows(name, 0, 8)).collect(),
            shape: shape.clone(),
        };
        let shuffled = Layout::new(
            ::weights::Rows::Shuffled { gated: true },
            ::weights::Tiles::RowMajor,
        );
        loader
            .load("experts", &source, shuffled, &shape, None, false)
            .unwrap();
        store.keys().pop().unwrap()
    }

    /// Experts moved whole between ranks, as a change of expert parallelism moves them, copy as
    /// they are stored: each expert's matrix is the same encoded group in both stacks, so the
    /// manifest stages and converts nothing, and the copies give the bytes a load of the target's
    /// stack arranges.
    #[test]
    fn experts_moved_whole_copy_as_they_are_stored() {
        let directory = tempfile::tempdir().unwrap();
        let checkpoint = checkpoint(directory.path());
        // Two ranks of two experts each, then four ranks of one.
        let held = [
            (gpu(0), vec![expert_stack(&checkpoint, &["q", "k"])]),
            (gpu(1), vec![expert_stack(&checkpoint, &["v", "o"])]),
        ];
        let targets: Vec<WeightKey> = ["q", "k", "v", "o"]
            .iter()
            .map(|name| expert_stack(&checkpoint, &[name]))
            .collect();
        let source = sources(&held, &targets);
        let target = Epoch {
            ranks: targets
                .iter()
                .map(|key| Rank {
                    gpu: None,
                    storages: vec![storage(key, storage_key(key)).unwrap()],
                })
                .collect(),
        };
        let request = Request {
            source,
            target,
            gpus: (0..4).map(gpu).collect(),
            bandwidths: storage::protocol::Bandwidths {
                links: links(4),
                ends: Vec::new(),
                reads: Vec::new(),
                pools: Vec::new(),
                rows: Vec::new(),
            },
            task_ns: 0,
        };
        let manifest = Manifest::compute(&request).unwrap();

        assert!(manifest.missing.is_empty(), "{:?}", manifest.missing);
        assert!(manifest.encodes.is_empty() && manifest.decodes.is_empty());
        assert!(manifest.stagings.is_empty() && manifest.fills.is_empty());
        let arranged = |key: &WeightKey| {
            let dims = key.shape.dims();
            ::weights::arrange(&image(&checkpoint, key), dims, 2, key.layout).unwrap()
        };
        let images: Vec<Vec<Vec<u8>>> = held
            .iter()
            .map(|(_, keys)| keys.iter().map(arranged).collect())
            .collect();
        let expected: Vec<Vec<Vec<u8>>> = targets.iter().map(|key| vec![arranged(key)]).collect();
        assert_eq!(apply(&request, &manifest, &images), expected);
    }

    /// The ranks of a new tensor-parallel degree on one host derive from one manifest whose target
    /// holds all of them, each fixed on its GPU, as their meeting computes it
    /// ([`crate::storage::derive::host`]): every weight a rank holds is mapped where its GPU
    /// retains it already and derived from copies of the GPUs holding it otherwise, the spans of
    /// each rank's derivable weights write that weight's record on the rank's GPU and nothing
    /// another rank derives, and the copies give the bytes a cold load would.
    #[test]
    fn each_rank_of_another_degree_derives_every_weight_on_its_own_gpu() {
        let directory = tempfile::tempdir().unwrap();
        let checkpoint = checkpoint(directory.path());
        let ranks: Vec<(Gpu, Vec<WeightKey>)> = (0..2)
            .map(|rank| (gpu(rank as usize), rank_keys(&checkpoint, 2, rank)))
            .collect();
        let held: Vec<WeightKey> = ranks.iter().flat_map(|(_, keys)| keys.clone()).collect();
        let targets: Vec<(Gpu, Vec<WeightKey>)> = (0..4)
            .map(|rank| (gpu(rank as usize), rank_keys(&checkpoint, 4, rank)))
            .collect();
        let every: Vec<WeightKey> = targets.iter().flat_map(|(_, keys)| keys.clone()).collect();
        let request = Request {
            source: sources(&ranks, &every),
            target: Epoch {
                ranks: targets
                    .iter()
                    .map(|(own, keys)| Rank {
                        gpu: Some(*own),
                        storages: keys
                            .iter()
                            .map(|key| storage(key, record(key, *own)).unwrap())
                            .collect(),
                    })
                    .collect(),
            },
            gpus: targets.iter().map(|(own, _)| *own).collect(),
            bandwidths: storage::protocol::Bandwidths {
                links: links(4),
                ends: Vec::new(),
                reads: Vec::new(),
                pools: Vec::new(),
                rows: Vec::new(),
            },
            task_ns: 0,
        };
        let manifest = Manifest::compute(&request).unwrap();
        let images: Vec<Vec<Vec<u8>>> = request
            .source
            .ranks
            .iter()
            .map(|source| {
                source
                    .storages
                    .iter()
                    .map(|storage| {
                        let key = held
                            .iter()
                            .find(|key| layout(key).unwrap() == storage.layout)
                            .unwrap();
                        image(&checkpoint, key)
                    })
                    .collect()
            })
            .collect();
        let copied = apply(&request, &manifest, &images);
        let spans: Vec<storage::protocol::Span> = manifest
            .bind(&request, &request.source)
            .spans()
            .map(|spanned| spanned.unwrap().1)
            .collect();

        for (rank, (own, keys)) in targets.iter().enumerate() {
            let (derivable, mapped) =
                crate::storage::derive::derivable(&manifest, rank as u32, keys.len());
            // A weight the rank's GPU retains already (one both degrees hold whole) is mapped in
            // place; every other is derived.
            for (position, key) in keys.iter().enumerate() {
                let here = ranks
                    .iter()
                    .any(|(gpu, held)| gpu == own && held.contains(key));
                assert_eq!(
                    mapped.contains(&(position as u32)),
                    here,
                    "rank {rank}: {key}"
                );
                assert_eq!(derivable[position], !here, "rank {rank}: {key}");
            }

            // The spans into the rank's records lie on its GPU.
            let records: Vec<Key> = keys.iter().map(|key| record(key, *own)).collect();
            for span in &spans {
                if let storage::protocol::Region::Tensor { key, at } = &span.destination
                    && records.contains(key)
                {
                    assert_eq!(*at, Some(Location::Device { gpu: *own }), "rank {rank}");
                }
            }

            // The derived weights hold a cold load's bytes.
            for (position, key) in keys.iter().enumerate() {
                if derivable[position] {
                    assert_eq!(
                        copied[rank][position],
                        image(&checkpoint, key),
                        "rank {rank}: {key}"
                    );
                }
            }
        }
    }

    #[test]
    fn an_encoded_weight_states_its_regions_in_its_canonical_form() {
        let directory = tempfile::tempdir().unwrap();
        let checkpoint = checkpoint(directory.path());
        let store = CpuWeights::new();
        let loader = CheckpointLoader::new(&checkpoint, &store, None);
        // The query and key rows read as one matrix of 32 rows, whose two halves a gated
        // product's shuffle interleaves.
        let shape = Shape::from((32, 4));
        let source = WeightSource::Blocks {
            parts: vec![rows("q", 0, 8), rows("k", 0, 8)],
            shape: shape.clone(),
        };
        let layout_of = Layout::new(
            ::weights::Rows::Shuffled { gated: true },
            ::weights::Tiles::RowMajor,
        );
        loader
            .load("weight", &source, layout_of, &shape, None, false)
            .unwrap();
        let key = store.keys().pop().unwrap();

        let stated = layout(&key).unwrap();
        assert_eq!(stated.bytes, 32 * 4 * 2);
        let canonical: Vec<(u64, Vec<u64>)> = stated
            .fields
            .iter()
            .map(|field| match &field.encoding {
                Encoding::Encoded {
                    name,
                    canonical: Some(canonical),
                    ..
                } => {
                    assert_eq!(name, "up_gate_row_major");
                    assert_eq!(field.bytes(), 0..stated.bytes);
                    (canonical.offset, canonical.shape.clone())
                }
                other => panic!("an encoded field, not {other:?}"),
            })
            .collect();
        // Each tensor's eight rows, one after the other in the canonical form.
        assert_eq!(canonical, [(0, vec![8, 8]), (128, vec![8, 8])]);
    }
}
