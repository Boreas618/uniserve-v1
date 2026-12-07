//! Checkpoints a test writes on disk.
//!
//! A written checkpoint follows the transformers declaration of a shard set
//! (`weights::Library::Transformers`), which is what `weights::Checkpoint::open` reads a directory by: one
//! shard is `model.safetensors`, and several are `model-0000i-of-0000n.safetensors`, each
//! tensor's shard named by `model.safetensors.index.json`. A test of another file name writes it
//! with [`write_file`]. The files are composed by the safetensors format's own writer
//! (`safetensors::serialize`), so a test states tensors and never the format's grammar.

use std::collections::BTreeMap;
use std::path::Path;

use safetensors::Dtype as FormatDtype;
use safetensors::tensor::TensorView;
use weights::DType;
use weights::checkpoint::Library;

/// One tensor a test writes: its name, element type, extents and little-endian bytes.
pub type Stored<N> = (N, DType, Vec<usize>, Vec<u8>);

/// The format's name for `dtype`: every element type `weights::Checkpoint` reads, each the format
/// type it reads as that element type.
fn format_dtype(dtype: DType) -> FormatDtype {
    match dtype {
        DType::U8 => FormatDtype::U8,
        DType::U32 => FormatDtype::U32,
        DType::I16 => FormatDtype::I16,
        DType::I32 => FormatDtype::I32,
        DType::I64 => FormatDtype::I64,
        DType::F16 => FormatDtype::F16,
        DType::BF16 => FormatDtype::BF16,
        DType::F32 => FormatDtype::F32,
        DType::F64 => FormatDtype::F64,
        DType::F8E4M3 => FormatDtype::F8_E4M3,
        DType::F4 => FormatDtype::F4,
        DType::I8 => FormatDtype::I8,
        DType::F8E8M0 => FormatDtype::F8_E8M0,
        other => panic!("a checkpoint stores no {other:?} tensor"),
    }
}

/// Writes the safetensors file `path` holding `tensors`, with `metadata` as its header's
/// `__metadata__` block: what the file's writer states about it. A file of that path is
/// replaced.
///
/// A shape and a byte count that disagree are a defect of the test and fail here.
pub fn write_file<N: AsRef<str>>(path: &Path, metadata: &[(&str, &str)], tensors: &[Stored<N>]) {
    let views = tensors.iter().map(|(name, dtype, shape, bytes)| {
        let name = name.as_ref();
        let view =
            TensorView::new(format_dtype(*dtype), shape.clone(), bytes).unwrap_or_else(|error| {
                panic!(
                    "`{name}` states {shape:?} of {dtype:?} over {} bytes: {error}",
                    bytes.len()
                )
            });
        (name, view)
    });
    let metadata = (!metadata.is_empty()).then(|| {
        metadata
            .iter()
            .map(|(key, value)| ((*key).to_owned(), (*value).to_owned()))
            .collect()
    });

    let file = safetensors::serialize(views, metadata)
        .unwrap_or_else(|error| panic!("{}: {error}", path.display()));
    std::fs::write(path, file).unwrap_or_else(|error| panic!("{}: {error}", path.display()));
}

/// Writes the checkpoint of `shards` in `directory` as the format declares one: a single shard
/// is `model.safetensors`; several are `model-0000i-of-0000n.safetensors`, in order, listed by
/// `model.safetensors.index.json`.
pub fn write_checkpoint<N: AsRef<str>>(directory: &Path, shards: &[&[Stored<N>]]) {
    match shards {
        [] => panic!("a checkpoint of {} holds no shard", directory.display()),
        [shard] => write_file(
            &directory.join(Library::Transformers.single_shard()),
            &[],
            shard,
        ),
        shards => {
            let mut weight_map = BTreeMap::new();

            for (index, shard) in shards.iter().enumerate() {
                let file = format!("model-{:05}-of-{:05}.safetensors", index + 1, shards.len());
                write_file(&directory.join(&file), &[], shard);

                for (name, ..) in shard.iter() {
                    weight_map.insert(name.as_ref().to_owned(), file.clone());
                }
            }

            let index = serde_json::json!({ "metadata": {}, "weight_map": weight_map });
            let path = directory.join(Library::Transformers.shard_index());
            std::fs::write(&path, index.to_string())
                .unwrap_or_else(|error| panic!("{}: {error}", path.display()));
        }
    }
}

/// `tensors`, each `(name, extents, values)`, stored as `dtype`: the values encoded as its
/// elements, rounded to nearest even.
pub fn stored<N: AsRef<str>>(
    dtype: DType,
    tensors: &[(N, Vec<usize>, Vec<f32>)],
) -> Vec<Stored<&str>> {
    tensors
        .iter()
        .map(|(name, shape, values)| {
            (
                name.as_ref(),
                dtype,
                shape.clone(),
                crate::encode(dtype, values),
            )
        })
        .collect()
}

/// The adapter container the tests declare, as a model family declares its own
/// (`weights::adapter::Format`): the adapter is a directory's `adapter.safetensors`, each tensor is
/// named `<parameter>.<role>` (`down`, `up`, `diff` or `assign`), and the header metadata states
/// what the file carries as `carries = "<low-rank tensors>,<diff tensors>,<assigned tensors>"`.
pub struct TestFormat;

impl weights::adapter::Format for TestFormat {
    fn file(&self) -> &'static str {
        "adapter.safetensors"
    }

    fn role(&self, name: &str) -> Option<(String, weights::adapter::Role)> {
        let (parameter, role) = name.rsplit_once('.')?;
        let role = match role {
            "down" => weights::adapter::Role::Down,
            "up" => weights::adapter::Role::Up,
            "diff" => weights::adapter::Role::Diff,
            "assign" => weights::adapter::Role::Assign,
            _ => return None,
        };
        Some((parameter.to_owned(), role))
    }

    fn check(
        &self,
        metadata: &BTreeMap<String, String>,
        contents: &weights::adapter::Contents,
    ) -> Result<(), String> {
        let carried = format!(
            "{},{},{}",
            contents.low_rank, contents.diffs, contents.assigned
        );
        match metadata.get("carries") {
            Some(stated) if *stated == carried => Ok(()),
            stated => Err(format!(
                "states it carries {stated:?} and carries {carried}"
            )),
        }
    }
}
