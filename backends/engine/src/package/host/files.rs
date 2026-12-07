//! Checkpoint file resolution and sharded/selected safetensor reads for package hosts.

use std::collections::{BTreeMap, BTreeSet};
use std::path::PathBuf;

use hlse::mesh::Split;
use tensor::{DType, Shape, Tensor};
use weights::{CheckpointLoader, Layout, PartBlock, WeightKey, WeightLoader as _, WeightSource};

/// Where a model reads its checkpoint's files from: the checkpoint's own directory, each
/// component's directory wherever its source put it (an export reads the components it omits
/// from the base release it continues; a drafter released apart is read from its own
/// directory), and the directory of an adapter fused into it,
/// whose statements of the student it is (its contract) are read before the checkpoint's own.
/// A component no block of the deployment reads, such as a network of a release the deployment
/// does not place, holds no file the model reads.
#[derive(Clone, Debug, Default)]
pub(crate) struct Files {
    root: PathBuf,
    components: BTreeMap<String, PathBuf>,
    adapter: Option<PathBuf>,
    hidden: BTreeSet<String>,
    /// Deployment weight load format (`"safetensors"` or `"dummy"`).
    load_format: String,
}

impl Files {
    /// The files of the one directory `root`, components below it.
    pub(crate) fn at(root: PathBuf) -> Self {
        Self {
            root,
            load_format: "safetensors".to_owned(),
            ..Self::default()
        }
    }

    /// The files of the directory `root` and, for each component directory it does not hold,
    /// that of `base`, the snapshot of the base release `root` continues: what a processor reads
    /// of an export that omits its tokenizer and processor.
    pub(crate) fn over(root: PathBuf, base: Option<PathBuf>) -> Self {
        let mut files = Self::at(root);
        let Some(base) = base else {
            return files;
        };
        let held = std::fs::read_dir(&base).into_iter().flatten().flatten();
        for entry in held {
            let path = entry.path();
            let Some(name) = entry.file_name().to_str().map(str::to_owned) else {
                continue;
            };
            if path.is_dir() && !files.root.join(&name).is_dir() {
                files.components.insert(name, path);
            }
        }
        files
    }

    /// Sets the deployment weight load format (`"safetensors"` or `"dummy"`).
    pub(crate) fn with_format(mut self, format: impl Into<String>) -> Self {
        self.load_format = format.into();
        self
    }

    /// The weight load format (`"safetensors"` by default).
    pub(crate) fn load_format(&self) -> &str {
        if self.load_format.is_empty() {
            "safetensors"
        } else {
            &self.load_format
        }
    }

    /// The files of `checkpoint`: its own directory's, each of its components', and those of
    /// the adapter fused into it or into one of its stages (`weights::adapter::Fusion::directory`).
    pub(crate) fn of(checkpoint: &weights::Checkpoint) -> Self {
        let adapter = checkpoint
            .adapter()
            .into_iter()
            .chain(
                checkpoint
                    .stages()
                    .filter_map(|stage| checkpoint.stage(stage).ok()?.adapter()),
            )
            .next()
            .map(|fusion| fusion.directory().to_path_buf());
        Self {
            components: checkpoint
                .components()
                .filter_map(|name| {
                    let directory = checkpoint.component(name)?;
                    Some((name.to_owned(), directory.to_path_buf()))
                })
                .collect(),
            adapter,
            ..Self::at(checkpoint.root().to_path_buf())
        }
    }

    /// These files without the checkpoint components `components`, which no block of the
    /// deployment reads.
    pub(crate) fn without<'a>(mut self, components: impl IntoIterator<Item = &'a String>) -> Self {
        self.hidden.extend(components.into_iter().cloned());
        self
    }

    /// The file `name`: a file of a component's directory (`transformer/config.json`), or of
    /// the adapter's directory and then the checkpoint's own.
    pub(in crate::package) fn read(&self, name: &str) -> Result<Vec<u8>, String> {
        let path = std::path::Path::new(name);
        let inside = path
            .components()
            .all(|part| matches!(part, std::path::Component::Normal(_)));
        if !inside || name.starts_with('.') {
            return Err(format!("`{name}` is no file of the checkpoint's directory"));
        }
        let read =
            |path: PathBuf| std::fs::read(path).map_err(|error| format!("reading {name}: {error}"));

        if let Some((component, file)) = name.split_once('/') {
            if self.hidden.contains(component) {
                return Err(format!(
                    "reading {name}: no block of the deployment reads `{component}`"
                ));
            }
            if let Some(directory) = self.components.get(component) {
                return read(directory.join(file));
            }
            // The drafter's component exists only as the deployment composes it: a model that
            // reads one of a deployment that states none, from a checkpoint that does not hold
            // the file either, is told which options state it.
            if component == hlse::checkpoint::DRAFTER && !self.root.join(path).is_file() {
                return Err(format!(
                    "reading {name}: the deployment states no drafter checkpoint \
                     (`speculative_config.model` or `speculative_config.model_dir`)"
                ));
            }
        }
        if let Some(adapter) = &self.adapter
            && adapter.join(path).is_file()
        {
            return read(adapter.join(path));
        }
        read(self.root.join(path))
    }
}

/// The checkpoint's tensor `name` as `loader` reads it, its elements converted to `pinned` when
/// that states a type. A pipeline's tensor is named by its component, `transformer.proj_in.weight`:
/// the component's directory, then the tensor's name in its shards.
pub(super) fn read_tensor(
    loader: &CheckpointLoader<'_>,
    name: &str,
    pinned: Option<DType>,
    layout: Layout,
) -> Result<(Tensor, WeightKey), String> {
    let checkpoint = loader.checkpoint();
    if holds_own(checkpoint, name) {
        return read_stored(loader, name, pinned, layout)
            .map_err(|error| format!("loading `{name}`: {error}"));
    }

    let (component, tensor) = name
        .split_once('.')
        .ok_or_else(|| format!("the checkpoint holds no tensor `{name}`"))?;
    let stage = checkpoint
        .stage(component)
        .map_err(|_| format!("the checkpoint holds no tensor `{name}`"))?;
    if !holds_own(stage, tensor) {
        return Err(format!(
            "the checkpoint's {component} holds no tensor `{tensor}`"
        ));
    }
    let loader = loader
        .reborrow(stage)
        .map_err(|error| format!("loading `{name}`: {error}"))?;

    read_stored(&loader, tensor, pinned, layout)
        .map_err(|error| format!("loading `{name}`: {error}"))
}

/// The extents and element type of `checkpoint`'s tensor `name` as a read of it states them
/// ([`read_tensor`]): of its own shards, or of a pipeline component's, the tensor named by its
/// component (`transformer.proj_in.weight`); a weight-normalized one at its direction's extents,
/// computed in FP32.
pub(super) fn extents(checkpoint: &weights::Checkpoint, name: &str) -> Option<(Vec<usize>, DType)> {
    let of = |checkpoint: &weights::Checkpoint, name: &str| {
        if let Some(stored) = checkpoint.tensor(name) {
            return Some((stored.shape.dims().to_vec(), stored.dtype));
        }
        let (direction, gain) = weight_normalized(name);
        checkpoint.tensor(&gain)?;
        let direction = checkpoint.tensor(&direction)?;
        Some((direction.shape.dims().to_vec(), DType::F32))
    };

    of(checkpoint, name).or_else(|| {
        let (component, tensor) = name.split_once('.')?;
        of(checkpoint.stage(component).ok()?, tensor)
    })
}

/// The checkpoint whose own shards hold the tensors `parts` read, and the parts named as it
/// names them: `checkpoint` itself, or the stage of a pipeline's component that the first name
/// starts with, every part's name then naming a tensor of that component.
pub(super) fn staged<'a>(
    checkpoint: &'a weights::Checkpoint,
    parts: &[hlse::base::Part],
) -> Result<(&'a weights::Checkpoint, Vec<hlse::base::Part>), String> {
    let (first, _) = parts.first().ok_or("a read of no parts")?;
    if holds_own(checkpoint, first) {
        return Ok((checkpoint, parts.to_vec()));
    }

    let (component, _) = first
        .split_once('.')
        .ok_or_else(|| format!("the checkpoint holds no tensor `{first}`"))?;
    let stage = checkpoint
        .stage(component)
        .map_err(|_| format!("the checkpoint holds no tensor `{first}`"))?;
    let prefix = format!("{component}.");
    let named = parts
        .iter()
        .map(|(name, selection)| {
            let tensor = name.strip_prefix(&prefix).ok_or_else(|| {
                format!("`{name}` is read with tensors of the checkpoint's {component}")
            })?;
            Ok((tensor.to_owned(), selection.clone()))
        })
        .collect::<Result<Vec<_>, String>>()?;
    Ok((stage, named))
}

/// Whether `checkpoint`'s own shards hold the tensor `name`, stored or weight-normalized.
fn holds_own(checkpoint: &weights::Checkpoint, name: &str) -> bool {
    let (direction, gain) = weight_normalized(name);
    checkpoint.tensor(name).is_some()
        || (checkpoint.tensor(&direction).is_some() && checkpoint.tensor(&gain).is_some())
}

/// Whether `checkpoint` (or a pipeline component named by `name`'s prefix) holds the tensor `name`.
pub(super) fn holds(checkpoint: &weights::Checkpoint, name: &str) -> bool {
    extents(checkpoint, name).is_some()
}

/// The tensors PyTorch's weight normalization stores a weight `name` as: its direction and its
/// gain.
pub(super) fn weight_normalized(name: &str) -> (String, String) {
    (format!("{name}_v"), format!("{name}_g"))
}

/// The tensor `name` of the shards `loader` reads ([`holds_own`]): as stored (arranged in `layout`),
/// or, for a weight that PyTorch's weight normalization parametrizes, the product of its direction
/// and its gain, computed in FP32.
pub(super) fn read_stored(
    loader: &CheckpointLoader<'_>,
    name: &str,
    pinned: Option<DType>,
    layout: Layout,
) -> Result<(Tensor, WeightKey), weights::Error> {
    if let Some(stored) = loader.checkpoint().tensor(name) {
        let shape = stored.shape.clone();
        let source = WeightSource::Region {
            tensor: name.to_owned(),
            start: 0,
            shape: shape.clone(),
        };
        return pin(loader.root(), pinned).load_with_key(name, &source, layout, &shape, false);
    }

    if layout != Layout::ROW_MAJOR {
        return Err(weights::Error::Weight {
            tensor: name.to_owned(),
            problem: format!("weight-normalized tensor does not support layout `{layout}`"),
        });
    }
    let (direction, gain) = weight_normalized(name);
    loader.weight_norm_with_key(name, &direction, &gain, Some(pinned.unwrap_or(DType::F32)))
}

/// `root` with every tensor read as `pinned`, when that states a type.
pub(super) fn pin<'l>(
    root: weights::VarBuilder<'l>,
    pinned: Option<DType>,
) -> weights::VarBuilder<'l> {
    match pinned {
        Some(dtype) => root.to_dtype(dtype),
        None => root,
    }
}

/// The read of the part `split` of axis `axis` of the tensor `name` of extents `dims`: that
/// axis's [`Split::range`], every other axis whole.
///
/// # Errors
///
/// An axis the tensor does not have.
pub(super) fn shard(
    name: &str,
    dims: &[usize],
    (axis, split): (u32, Split),
) -> Result<hlse::base::Part, String> {
    let extent = dims
        .get(axis as usize)
        .ok_or_else(|| format!("a part of axis {axis} of `{name}`, of extents {dims:?}"))?;
    let range = split.range(*extent);

    Ok((
        name.to_owned(),
        vec![(axis, vec![(range.start as u64, range.len() as u64)])],
    ))
}

/// The part `split` of axis `axis` of the checkpoint's tensor `name`, as `loader` reads it: a
/// tensor of the checkpoint's own shards, or of the pipeline component its name starts with
/// ([`staged`]).
pub(super) fn read_shard(
    loader: &CheckpointLoader<'_>,
    name: &str,
    part: (u32, Split),
    pinned: Option<DType>,
    layout: Layout,
) -> Result<(Tensor, WeightKey), String> {
    let (stage, named) = staged(loader.checkpoint(), &[(name.to_owned(), Vec::new())])?;
    let (tensor, _) = named.first().ok_or("a read of no parts")?;
    let dims = stage
        .tensor(tensor)
        .map(|stored| stored.shape.dims().to_vec())
        .ok_or_else(|| format!("the checkpoint holds no tensor `{name}`"))?;
    let parts = [shard(tensor, &dims, part)?];
    let (shape, blocks) = concatenated(&parts, |_| Some(dims.clone()))?;
    let shape = Shape::from(shape);
    let loader = loader
        .reborrow(stage)
        .map_err(|error| format!("reading a component's tensor: {error}"))?;

    pin(loader.root(), pinned)
        .load_with_key(
            tensor,
            &WeightSource::Blocks {
                parts: blocks,
                shape: shape.clone(),
            },
            layout,
            &shape,
            false,
        )
        .map_err(|error| format!("loading `{name}`: {error}"))
}

/// The entries `parts` names of the checkpoint's tensors, concatenated along their first axis
/// and viewed with the extents `shape`, read onto the device as stored or converted to `pinned`
/// and arranged in `layout`.
pub(super) fn read_select(
    loader: &CheckpointLoader<'_>,
    parts: &[hlse::base::Part],
    pinned: Option<DType>,
    (shape, layout): (&[usize], Layout),
) -> Result<(Tensor, WeightKey), String> {
    // A pipeline's tensor names its component first, whose stage holds it.
    let (stage, parts) = staged(loader.checkpoint(), parts)?;
    let loader = loader
        .reborrow(stage)
        .map_err(|error| format!("reading a component's tensor: {error}"))?;
    let (_, blocks) = concatenated(&parts, |name| {
        stage
            .tensor(name)
            .map(|stored| stored.shape.dims().to_vec())
    })?;
    let shape = Shape::from(shape.to_vec());
    let name = parts.first().map_or("", |(name, _)| name.as_str());

    pin(loader.root(), pinned)
        .load_with_key(
            name,
            &WeightSource::Blocks {
                parts: blocks,
                shape: shape.clone(),
            },
            layout,
            &shape,
            false,
        )
        .map_err(|error| format!("loading `{name}`: {error}"))
}

/// The extents of the entries `selection` names of a tensor of extents `dims`, and the blocks
/// of the tensor that hold them in row-major order ([`WeightSource::Blocks`]): along each axis
/// the selection lists, its runs `(start, length)` in their order, every other axis whole.
///
/// A block is rows of the second-to-last axis, each a run of the last: the last axis is read
/// whole or in one run, and the axes before the second-to-last one entry at a time.
///
/// # Errors
///
/// An axis the tensor does not have or names twice, a run outside its extent, or several runs
/// of the last axis.
pub(super) fn selected(
    dims: &[usize],
    selection: &[(u32, Vec<(u64, u64)>)],
) -> Result<(Vec<usize>, Vec<PartBlock>), String> {
    if dims.is_empty() {
        if !selection.is_empty() {
            return Err("cannot select axes from a scalar (rank-0) tensor".to_owned());
        }
        return Ok((
            Vec::new(),
            vec![PartBlock {
                start: 0,
                rows: 1,
                columns: 1,
                row_stride: 1,
            }],
        ));
    }
    let rank = dims.len();
    let mut runs: Vec<Vec<(u64, u64)>> = dims
        .iter()
        .map(|extent| vec![(0, *extent as u64)])
        .collect();
    let mut named = BTreeSet::new();
    for (axis, listed) in selection {
        let axis = *axis as usize;
        if axis >= rank || !named.insert(axis) {
            return Err(format!(
                "axis {axis} of a tensor of {rank} axes, or named twice"
            ));
        }
        if let Some((start, len)) = listed
            .iter()
            .find(|(start, len)| start + len > dims[axis] as u64)
        {
            return Err(format!(
                "entries {start}..{} of {}",
                start + len,
                dims[axis]
            ));
        }
        runs[axis] = listed.clone();
    }

    let extents: Vec<usize> = runs
        .iter()
        .map(|axis| axis.iter().map(|(_, len)| *len as usize).sum())
        .collect();
    let &[(column, columns)] = runs.last().map_or(&[][..], Vec::as_slice) else {
        return Err("the last axis is read whole or in one run".to_owned());
    };

    // Each axis's stride in elements of the stored tensor, row-major.
    let mut strides = vec![1u64; rank];
    for axis in (0..rank.saturating_sub(1)).rev() {
        strides[axis] = strides[axis + 1] * dims[axis + 1] as u64;
    }
    let row_stride = dims[rank - 1] as u64;

    // The entries of every axis before the second-to-last one, enumerated in row-major order;
    // a vector's one axis is its last, read as one row.
    let outer = rank.saturating_sub(2);
    let mut offsets = vec![0u64];
    for axis in 0..outer {
        let stride = strides[axis];
        offsets = offsets
            .iter()
            .flat_map(|offset| {
                runs[axis].iter().flat_map(move |(start, len)| {
                    (*start..start + len).map(move |entry| offset + entry * stride)
                })
            })
            .collect();
    }
    let rows: Vec<(u64, u64)> = match rank {
        1 => vec![(0, 1)],
        _ => runs[rank - 2].clone(),
    };

    let blocks = offsets
        .iter()
        .flat_map(|offset| {
            rows.iter().map(move |(start, len)| PartBlock {
                start: offset + start * row_stride + column,
                rows: *len,
                columns,
                row_stride,
            })
        })
        .collect();
    Ok((extents, blocks))
}

/// The blocks of stored tensors one read gathers, each by its tensor's name, in row-major order.
type StoredBlocks = Vec<(String, PartBlock)>;

/// The extents of the parts `parts` names of the checkpoint's tensors, concatenated along their
/// first axis, and the blocks of the stored tensors that hold them in row-major order
/// ([`WeightSource::Blocks`]); `dims` states a stored tensor's extents by name.
///
/// # Errors
///
/// No parts, a tensor `dims` knows nothing of, a part [`selected`] refuses, or parts whose
/// axes after the first differ.
pub(super) fn concatenated(
    parts: &[hlse::base::Part],
    dims: impl Fn(&str) -> Option<Vec<usize>>,
) -> Result<(Vec<usize>, StoredBlocks), String> {
    let mut extents: Option<Vec<usize>> = None;
    let mut blocks = Vec::new();
    for (name, selection) in parts {
        let stored =
            dims(name).ok_or_else(|| format!("the checkpoint holds no tensor `{name}`"))?;
        let (shape, held) = selected(&stored, selection)
            .map_err(|problem| format!("selecting `{name}`: {problem}"))?;
        let shape = if shape.is_empty() { vec![1] } else { shape };
        extents = match extents {
            None => Some(shape),
            Some(mut sum) if sum.get(1..) == shape.get(1..) && !shape.is_empty() => {
                sum[0] += shape[0];
                Some(sum)
            }
            Some(sum) => {
                return Err(format!(
                    "`{name}` reads {shape:?} after parts of {sum:?}: their axes after the first \
                     differ"
                ));
            }
        };
        blocks.extend(held.into_iter().map(|block| (name.clone(), block)));
    }
    let extents = extents.ok_or("a read of no parts")?;
    Ok((extents, blocks))
}

/// Constructs a CPU-resident [`Tensor`] of `shape` and `dtype` from raw little-endian `bytes`.
pub(super) fn host_tensor(shape: &[usize], dtype: DType, bytes: &[u8]) -> Result<Tensor, String> {
    let count: usize = shape.iter().product();
    let expected = count
        * dtype
            .size_in_bytes()
            .ok_or_else(|| format!("{dtype:?} has no whole-byte host representation"))?;
    if bytes.len() != expected {
        return Err(format!(
            "{} bytes for {shape:?} {dtype:?} (expected {expected})",
            bytes.len()
        ));
    }
    let shape = Shape::from(shape.to_vec());
    match dtype {
        DType::F32 => {
            let values: Vec<f32> = bytes
                .as_chunks::<4>()
                .0
                .iter()
                .copied()
                .map(f32::from_le_bytes)
                .collect();
            Tensor::from_vec(values, shape, &tensor::Device::Cpu)
        }
        DType::U32 => {
            let values: Vec<u32> = bytes
                .as_chunks::<4>()
                .0
                .iter()
                .copied()
                .map(u32::from_le_bytes)
                .collect();
            Tensor::from_vec(values, shape, &tensor::Device::Cpu)
        }
        DType::I32 => {
            let values: Vec<i32> = bytes
                .as_chunks::<4>()
                .0
                .iter()
                .copied()
                .map(i32::from_le_bytes)
                .collect();
            Tensor::from_vec(values, shape, &tensor::Device::Cpu)
        }
        DType::I64 => {
            let values: Vec<i64> = bytes
                .as_chunks::<8>()
                .0
                .iter()
                .copied()
                .map(i64::from_le_bytes)
                .collect();
            Tensor::from_vec(values, shape, &tensor::Device::Cpu)
        }
        DType::U8 => Tensor::from_vec(bytes.to_vec(), shape, &tensor::Device::Cpu),
        DType::BF16 => {
            let values: Vec<half::bf16> = bytes
                .as_chunks::<2>()
                .0
                .iter()
                .copied()
                .map(half::bf16::from_le_bytes)
                .collect();
            Tensor::from_vec(values, shape, &tensor::Device::Cpu)
        }
        DType::F16 => {
            let values: Vec<half::f16> = bytes
                .as_chunks::<2>()
                .0
                .iter()
                .copied()
                .map(half::f16::from_le_bytes)
                .collect();
            Tensor::from_vec(values, shape, &tensor::Device::Cpu)
        }
        other => {
            return Err(format!(
                "host_tensor does not support element type {other:?}"
            ));
        }
    }
    .map_err(|error| format!("host_tensor: {error}"))
}

/// Extracts raw little-endian bytes from a host-resident (or CPU-copyable) [`Tensor`].
pub(super) fn read_bytes_of(tensor: &Tensor) -> Result<Vec<u8>, String> {
    let cpu = tensor
        .to_device(&tensor::Device::Cpu)
        .and_then(|t| t.flatten_all())
        .and_then(|t| t.contiguous())
        .map_err(|error| format!("read_bytes: {error}"))?;
    match cpu.dtype() {
        DType::F32 => Ok(cpu
            .to_vec1::<f32>()
            .map_err(|e| format!("read_bytes: {e}"))?
            .into_iter()
            .flat_map(f32::to_le_bytes)
            .collect()),
        DType::U32 => Ok(cpu
            .to_vec1::<u32>()
            .map_err(|e| format!("read_bytes: {e}"))?
            .into_iter()
            .flat_map(u32::to_le_bytes)
            .collect()),
        DType::I32 => Ok(cpu
            .to_vec1::<i32>()
            .map_err(|e| format!("read_bytes: {e}"))?
            .into_iter()
            .flat_map(i32::to_le_bytes)
            .collect()),
        DType::I64 => Ok(cpu
            .to_vec1::<i64>()
            .map_err(|e| format!("read_bytes: {e}"))?
            .into_iter()
            .flat_map(i64::to_le_bytes)
            .collect()),
        DType::U8 => cpu.to_vec1::<u8>().map_err(|e| format!("read_bytes: {e}")),
        DType::BF16 => Ok(cpu
            .to_vec1::<half::bf16>()
            .map_err(|e| format!("read_bytes: {e}"))?
            .into_iter()
            .flat_map(half::bf16::to_le_bytes)
            .collect()),
        DType::F16 => Ok(cpu
            .to_vec1::<half::f16>()
            .map_err(|e| format!("read_bytes: {e}"))?
            .into_iter()
            .flat_map(half::f16::to_le_bytes)
            .collect()),
        other => Err(format!("read_bytes does not support dtype {other:?}")),
    }
}
