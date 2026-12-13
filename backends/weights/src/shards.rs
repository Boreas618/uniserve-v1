//! A checkpoint: its safetensors shards, the tensors they hold, and the identity of every file.
//!
//! The loader never converts a checkpoint's weights in place and never holds a whole shard in host
//! memory: each shard is opened for the life of the [`Checkpoint`], which is the model's life, the
//! `safetensors` crate parses its header through `read_metadata` over a read-only mapping of the
//! file made for the parse alone (`service::ReadFile::map`), and a weight's bytes are read when it is
//! converted, by positioned reads of the byte ranges it is gathered from ([`crate::reads`]).
//!
//! **The format is read by the format's own crate, and the element type is ours.** `safetensors`
//! parses the header and checks each tensor's byte range against its extents and element width,
//! and the optional metadata block is kept per file as text; its `Dtype` names every type this
//! checkpoint set carries, FP8 and FP4 included. What stays here is the map from that `Dtype` onto the operator ABI's
//! [`DType`], because the ABI names a subset: a format type it cannot express is refused at open
//! with the tensor and the type in the message, rather than reach a launch that would misread its
//! bytes. The match names every variant of the crate's enum, and the catch-all that its
//! `#[non_exhaustive]` makes the language require **refuses and prints the variant it saw**, so a
//! type a future release adds is a shard this loader will not open, never a number read as another.
//!
//! ## File identity
//!
//! Retained weights are keyed by the identity of the files they were read from, so a
//! checkpoint edited after it was loaded cannot serve the old retained bytes. The caller states
//! where a checkpoint's files come from ([`Source`]), and that statement decides the identity:
//!
//! - a file of a Hugging Face snapshot is named by the repository, the commit the snapshot holds
//!   and the file's path within it, because a commit's files never change;
//! - a local file is named by its status: device, inode, modification and status-change times,
//!   a link followed. Rewriting the file changes its times, at the filesystem's timestamp
//!   granularity, so a load after the rewrite is keyed apart from the bytes retained before it.

use std::collections::BTreeMap;
use std::ops::Range;
use std::os::unix::fs::MetadataExt;
use std::path::{Path, PathBuf};

use indexmap::IndexMap;
use safetensors::Dtype as FormatDtype;
use safetensors::SafeTensors;
use safetensors::tensor::Metadata;
use service::ReadFile;
use tensor::nditer::MAX_DIMS;
use tensor::{DType, Shape};

use crate::error::{Error, Result};
use crate::reads::{self, GatherSegment, Shard};

/// Validates that `relative` is a safe checkpoint-relative path with no empty segments,
/// parent/current-directory traversal (`.`, `..`), NUL bytes, backslashes, or leading root.
pub(crate) fn validate_relative_path(context: &Path, relative: &str) -> Result<()> {
    let invalid = relative.is_empty()
        || relative.contains('\0')
        || relative.contains('\\')
        || Path::new(relative).is_absolute()
        || relative
            .split('/')
            .any(|segment| segment.is_empty() || segment == "." || segment == "..");
    if invalid {
        return Err(Error::Checkpoint {
            path: context.to_path_buf(),
            problem: format!("path `{relative}` is not a safe checkpoint-relative path"),
        });
    }
    Ok(())
}

/// The bytes of a shard before its header's JSON body: the body's length, as a `u64`.
const HEADER_PREFIX: u64 = 8;

/// Where a directory of checkpoint files comes from, as the caller resolved it: the statement
/// that decides each file's [`FileIdentity`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Source {
    /// A directory of the local filesystem, as a deployment names it.
    Local(PathBuf),
    /// A directory of a Hugging Face snapshot: a repository's files at one commit.
    Snapshot(Snapshot),
}

/// A directory of a Hugging Face repository's snapshot at one commit, as the asset resolver
/// fetched it.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Snapshot {
    /// The repository id, `<owner>/<name>`.
    repository: String,
    /// The commit the snapshot holds.
    revision: String,
    /// Where the directory lies on this host.
    directory: PathBuf,
    /// The directory's path within the snapshot, empty for the snapshot's root.
    within: PathBuf,
}

impl Snapshot {
    /// The repository id, `<owner>/<name>`.
    pub fn repository(&self) -> &str {
        &self.repository
    }

    /// The commit the snapshot holds.
    pub fn revision(&self) -> &str {
        &self.revision
    }
}

impl Source {
    /// The root of the snapshot of `repository` at the commit `revision`, which lies at
    /// `directory`.
    pub fn snapshot(
        repository: impl Into<String>,
        revision: impl Into<String>,
        directory: impl Into<PathBuf>,
    ) -> Self {
        Self::Snapshot(Snapshot {
            repository: repository.into(),
            revision: revision.into(),
            directory: directory.into(),
            within: PathBuf::new(),
        })
    }

    /// Where the directory lies on this host.
    pub fn directory(&self) -> &Path {
        match self {
            Self::Local(directory) => directory,
            Self::Snapshot(snapshot) => &snapshot.directory,
        }
    }

    /// The directory `name` below this one, from the same place.
    pub(crate) fn join(&self, name: impl AsRef<Path>) -> Self {
        let name = name.as_ref();
        match self {
            Self::Local(directory) => Self::Local(directory.join(name)),
            Self::Snapshot(snapshot) => Self::Snapshot(Snapshot {
                directory: snapshot.directory.join(name),
                within: snapshot.within.join(name),
                ..snapshot.clone()
            }),
        }
    }

    /// The JSON document at `relative` below this directory, or `None` when it is absent.
    ///
    /// # Errors
    ///
    /// When the file exists and cannot be read or is not JSON.
    pub fn sidecar(&self, relative: &str) -> Result<Option<serde_json::Value>> {
        validate_relative_path(self.directory(), relative)?;
        let path = self.directory().join(relative);
        if !path.is_file() {
            return Ok(None);
        }
        let text = service::read_to_string(&path).map_err(|source| Error::Io {
            path: path.clone(),
            source,
        })?;
        serde_json::from_str(&text)
            .map(Some)
            .map_err(|error| Error::Checkpoint {
                path,
                problem: format!("is not JSON: {error}"),
            })
    }

    /// The identity of `file`, a file of this directory or of a directory below it.
    ///
    /// # Errors
    ///
    /// When a local file's status cannot be read, or `file` lies outside a snapshot's directory.
    pub fn identity(&self, file: &Path) -> Result<FileIdentity> {
        match self {
            Self::Local(_) => FileIdentity::of(file),
            Self::Snapshot(snapshot) => {
                let relative =
                    file.strip_prefix(&snapshot.directory)
                        .map_err(|_| Error::Checkpoint {
                            path: file.to_path_buf(),
                            problem: format!(
                                "lies outside the snapshot directory {} it is read from",
                                snapshot.directory.display()
                            ),
                        })?;
                Ok(FileIdentity(format!(
                    "{}@{}/{}",
                    snapshot.repository,
                    snapshot.revision,
                    snapshot.within.join(relative).display()
                )))
            }
        }
    }
}

/// What a deployment names of one model's files, each where its caller resolved it: the
/// checkpoint, the base release the checkpoint continues, and the adapter fused into it. A model
/// family composes them into one [`crate::Checkpoint`] by what the checkpoint's manifests declare.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Sources {
    /// The checkpoint the deployment serves.
    pub checkpoint: Source,
    /// The base release the checkpoint continues, `None` when the deployment states none.
    pub base: Option<Source>,
    /// The directory of the adapter fused into the checkpoint, `None` when the deployment states
    /// none.
    pub adapter: Option<Source>,
}

/// The identity of one checkpoint file, as retained weights are keyed by it.
#[derive(Clone, PartialEq, Eq, PartialOrd, Ord, Hash, Debug)]
pub struct FileIdentity(String);

impl FileIdentity {
    /// Builds a [`FileIdentity`] from open-file metadata.
    fn from_metadata(status: &std::fs::Metadata) -> Self {
        // Each time in nanoseconds since the epoch: its seconds and its nanosecond remainder.
        let mtime = status.mtime() as i128 * 1_000_000_000 + i128::from(status.mtime_nsec());
        let ctime = status.ctime() as i128 * 1_000_000_000 + i128::from(status.ctime_nsec());
        Self(format!(
            "{}:{}:{}:{}",
            status.dev(),
            status.ino(),
            mtime,
            ctime
        ))
    }

    /// The identity of the local file `path`: its device, inode, modification and status-change
    /// times, a link followed.
    ///
    /// # Errors
    ///
    /// When the file cannot be opened or its status cannot be read.
    pub fn of(path: &Path) -> Result<Self> {
        let file = ReadFile::open(path).map_err(|source| Error::Io {
            path: path.to_path_buf(),
            source,
        })?;
        let status = file.metadata().map_err(|source| Error::Io {
            path: path.to_path_buf(),
            source,
        })?;
        Ok(Self::from_metadata(&status))
    }

    /// The identity of a value produced from the files `base` and `adapter` names together: an
    /// adapter-fused parameter, which neither file holds alone.
    pub(crate) fn joined(base: &Self, adapter: &Self) -> Self {
        Self(format!("{}+adapter:{}", base.0, adapter.0))
    }

    /// The identity as text.
    pub fn as_str(&self) -> &str {
        &self.0
    }
}

impl std::fmt::Display for FileIdentity {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter.write_str(&self.0)
    }
}

/// One open safetensors shard.
pub struct CheckpointFile {
    path: PathBuf,
    identity: FileIdentity,
    /// Filesystem stat identity (`dev:ino:mtime:ctime`) captured when the shard was opened,
    /// used by [`Checkpoint::is_current`] for both local and snapshot checkpoints.
    opened_stat: FileIdentity,
    /// Optimal filesystem I/O block size (`st_blksize`) captured from the opened file's metadata.
    blksize: u64,
    /// Bytes of the file before the tensor payload.
    header: u64,
    /// The header's `__metadata__` block: the exporter's free-form statements about the file.
    metadata: BTreeMap<String, String>,
    /// The file, open for reading; a checkpoint is not rewritten while a model serves from it.
    file: ReadFile,
}

impl CheckpointFile {
    /// The shard's identity.
    pub fn identity(&self) -> &FileIdentity {
        &self.identity
    }

    /// The shard's path.
    pub fn path(&self) -> &Path {
        &self.path
    }

    /// Whether the underlying file on disk still matches the stat captured at open time.
    pub(crate) fn is_current(&self) -> bool {
        FileIdentity::of(&self.path).ok().as_ref() == Some(&self.opened_stat)
    }

    /// The header's `__metadata__` block, empty when the exporter wrote none.
    ///
    /// No weight reads it; an adapter states its format, rank and provenance there
    /// ([`crate::adapter::Adapter::open`]).
    pub fn metadata(&self) -> &BTreeMap<String, String> {
        &self.metadata
    }

    /// Duplicates this open shard handle for an independent mutable copy (such as attaching an
    /// adapter onto a shared checkpoint).
    pub(crate) fn try_clone(&self) -> Result<Self> {
        let file = self.file.try_clone().map_err(|source| Error::Io {
            path: self.path.clone(),
            source,
        })?;
        Ok(Self {
            path: self.path.clone(),
            identity: self.identity.clone(),
            opened_stat: self.opened_stat.clone(),
            blksize: self.blksize,
            header: self.header,
            metadata: self.metadata.clone(),
            file,
        })
    }
}

/// Where one tensor lives: which shard, which element type and extents, and which bytes.
#[derive(Clone, Debug)]
pub struct TensorLocation {
    /// Index into [`crate::Checkpoint::files`].
    pub file: usize,
    /// The tensor's name in the checkpoint.
    pub tensor: String,
    /// Its element type.
    pub dtype: DType,
    /// Its extents.
    pub shape: Shape,
    /// Its bytes within the shard's payload, as a half-open range.
    pub bytes: (u64, u64),
}

/// The library whose file names a shard set follows, as a pipeline index states it for each
/// component (`["diffusers", "AutoencoderKL…", …]`).
///
/// A directory declares its shard set by the library's names alone: one shard as
/// `<stem>.safetensors`, or several named by `<stem>.safetensors.index.json`, the stem being
/// `model` for transformers and `diffusion_pytorch_model` for diffusers. A directory that holds
/// neither name, or both, declares no shard set and is refused; no other file is read as one.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Library {
    /// Hugging Face transformers: `model.safetensors[.index.json]`.
    Transformers,
    /// Hugging Face diffusers: `diffusion_pytorch_model.safetensors[.index.json]`.
    Diffusers,
}

impl Library {
    /// The library a pipeline index names `name`, or `None` for a library whose components hold
    /// no shard set this loader reads.
    pub(crate) fn named(name: &str) -> Option<Self> {
        match name {
            "transformers" => Some(Self::Transformers),
            "diffusers" => Some(Self::Diffusers),
            _ => None,
        }
    }

    /// The stem of the library's weights files.
    fn stem(self) -> &'static str {
        match self {
            Self::Transformers => "model",
            Self::Diffusers => "diffusion_pytorch_model",
        }
    }

    /// The file a shard set of one shard holds its tensors in under this library's names:
    /// `model.safetensors` or `diffusion_pytorch_model.safetensors`.
    pub fn single_shard(self) -> String {
        format!("{}.safetensors", self.stem())
    }

    /// The index that names each tensor's shard in a shard set of several under this
    /// library's names: `model.safetensors.index.json` or
    /// `diffusion_pytorch_model.safetensors.index.json`.
    pub fn shard_index(self) -> String {
        format!("{}.safetensors.index.json", self.stem())
    }

    /// Whether `directory` declares a shard set under this library's names: one shard or a
    /// shard index.
    pub(super) fn declares_shards(self, directory: &Path) -> bool {
        directory.join(self.single_shard()).is_file()
            || directory.join(self.shard_index()).is_file()
    }

    /// The shard files the directory `directory` declares under this library's names, in order
    /// of first mention in its index.
    ///
    /// # Errors
    ///
    /// When the directory holds neither the single shard's name nor the index's, or both, or its
    /// index does not parse or names no file.
    pub(super) fn shards(self, directory: &Path) -> Result<Vec<PathBuf>> {
        let single = directory.join(self.single_shard());
        let index = directory.join(self.shard_index());

        match (single.is_file(), index.is_file()) {
            (true, false) => Ok(vec![single]),
            (false, true) => shards_from_index(&index),
            (true, true) => Err(Error::Checkpoint {
                path: directory.to_path_buf(),
                problem: format!(
                    "declares its shard set twice, as {} and as {}",
                    single.display(),
                    index.display()
                ),
            }),
            (false, false) => Err(Error::Checkpoint {
                path: directory.to_path_buf(),
                problem: format!(
                    "declares no {self:?} shard set: it holds neither {} nor {}",
                    single.display(),
                    index.display()
                ),
            }),
        }
    }
}

/// A shard set's tensors by name, in name order: a load looks up every name it reads, a stacked
/// weight one name an expert in a checkpoint of hundreds of thousands of names that share long
/// prefixes, so a lookup hashes the name once instead of comparing it down an ordered tree; the
/// order is the one every listing of the names states.
pub(crate) type TensorIndex = IndexMap<String, TensorLocation>;

/// Raw open safetensors shards and their tensor index, before any adapter fusion or pipeline
/// composition.
pub(crate) struct Shards {
    pub(crate) source: Source,
    pub(crate) files: Vec<CheckpointFile>,
    /// Every tensor by name; entered at the open and by [`Shards::place`] alone, which keep
    /// `dtypes` with it.
    pub(crate) tensors: TensorIndex,
    /// Every element type `tensors` holds, each once, in the order first met. A loader asks it
    /// at every read ([`crate::Checkpoint::dtypes`]), and a checkpoint of hundreds of thousands
    /// of tensors (one module an expert) holds a handful of types, so it is kept rather than
    /// gathered from the tensors at each question.
    dtypes: Vec<DType>,
}

impl Shards {
    /// An empty shard set anchored at `source` (used by composed pipeline roots).
    pub(crate) fn empty(source: Source) -> Self {
        Self {
            source,
            files: Vec::new(),
            tensors: TensorIndex::new(),
            dtypes: Vec::new(),
        }
    }

    /// Open the shard set `paths`, files of the directory `source`.
    ///
    /// Opens, stats, and parses each shard's safetensors header concurrently via
    /// [`service::fork_join`] so multi-shard checkpoints on network filesystems avoid serial open
    /// and metadata latency, then merges tensor indices in deterministic shard order.
    pub(crate) fn from_shards(source: &Source, paths: Vec<PathBuf>) -> Result<Self> {
        let indexed: Vec<(usize, PathBuf)> = paths.into_iter().enumerate().collect();
        let opened: Vec<Result<(CheckpointFile, Vec<TensorLocation>)>> =
            service::fork_join(&indexed, |(file_index, path)| {
                let file = ReadFile::open(path).map_err(|source| Error::Io {
                    path: path.clone(),
                    source,
                })?;
                // The format's crate checks the header against the whole file's length, so it
                // parses a mapping of the file; the parse touches the header's pages alone, and
                // the mapping ends with it. A checkpoint is not rewritten while it is open
                // (`ReadFile::map`).
                let map = file.map().map_err(|source| Error::Io {
                    path: path.clone(),
                    source,
                })?;
                let file_meta = file.metadata().map_err(|source| Error::Io {
                    path: path.clone(),
                    source,
                })?;
                let blksize = file_meta.blksize();
                if blksize == 0 {
                    return Err(Error::Checkpoint {
                        path: path.clone(),
                        problem: "filesystem reported zero block size (st_blksize == 0)".to_owned(),
                    });
                }
                let opened_stat = FileIdentity::from_metadata(&file_meta);
                let identity = match source {
                    Source::Local(_) => opened_stat.clone(),
                    Source::Snapshot(_) => source.identity(path)?,
                };
                let (length, stated) =
                    SafeTensors::read_metadata(&map).map_err(|problem| Error::Checkpoint {
                        path: path.clone(),
                        problem: format!("the safetensors header does not parse: {problem}"),
                    })?;

                let header = HEADER_PREFIX + length as u64;
                let payload = map.len() as u64 - header;
                drop(map);

                let metadata = stated
                    .metadata()
                    .as_ref()
                    .map(|block| block.clone().into_iter().collect())
                    .unwrap_or_default();
                let tensor_locations = header_tensors(path, &stated, *file_index, payload)?;
                Ok((
                    CheckpointFile {
                        path: path.clone(),
                        identity,
                        opened_stat,
                        blksize,
                        header,
                        metadata,
                        file,
                    },
                    tensor_locations,
                ))
            });

        let mut files = Vec::with_capacity(opened.len());
        let mut locations = TensorIndex::new();
        for shard in opened {
            let (file, shard_locations) = shard?;
            for location in shard_locations {
                if locations
                    .insert(location.tensor.clone(), location)
                    .is_some()
                {
                    return Err(Error::Checkpoint {
                        path: file.path,
                        problem: "two shards hold a tensor of the same name".to_owned(),
                    });
                }
            }
            files.push(file);
        }
        locations.sort_unstable_keys();

        let mut dtypes = Vec::new();
        for location in locations.values() {
            if !dtypes.contains(&location.dtype) {
                dtypes.push(location.dtype);
            }
        }
        Ok(Self {
            source: source.clone(),
            files,
            tensors: locations,
            dtypes,
        })
    }

    /// Duplicates every open shard handle to obtain a uniquely owned [`Shards`].
    pub(crate) fn try_clone(&self) -> Result<Self> {
        let files = self
            .files
            .iter()
            .map(CheckpointFile::try_clone)
            .collect::<Result<Vec<_>>>()?;
        Ok(Self {
            source: self.source.clone(),
            files,
            tensors: self.tensors.clone(),
            dtypes: self.dtypes.clone(),
        })
    }

    pub(crate) fn root(&self) -> &Path {
        self.source.directory()
    }

    pub(crate) fn files(&self) -> &[CheckpointFile] {
        &self.files
    }

    pub(crate) fn tensor(&self, name: &str) -> Option<&TensorLocation> {
        self.tensors.get(name)
    }

    pub(crate) fn names(&self) -> impl Iterator<Item = &str> {
        self.tensors.keys().map(String::as_str)
    }

    pub(crate) fn locate(&self, name: &str) -> Result<&TensorLocation> {
        self.tensors
            .get(name)
            .ok_or_else(|| Error::MissingTensor(name.to_owned()))
    }

    pub(crate) fn adopt(&mut self, files: Vec<CheckpointFile>) -> usize {
        let first = self.files.len();
        self.files.extend(files);
        first
    }

    /// Inserts a batch of tensor locations and re-sorts the tensor index once.
    pub(crate) fn place_all(&mut self, locations: impl IntoIterator<Item = TensorLocation>) {
        let mut added = false;
        for location in locations {
            if !self.dtypes.contains(&location.dtype) {
                self.dtypes.push(location.dtype);
            }
            self.tensors.insert(location.tensor.clone(), location);
            added = true;
        }
        if added {
            self.tensors.sort_unstable_keys();
        }
    }

    /// Every element type the shard set's tensors hold, each once.
    pub(crate) fn dtypes(&self) -> &[DType] {
        &self.dtypes
    }

    pub(crate) fn into_shards(self) -> (Vec<CheckpointFile>, TensorIndex) {
        (self.files, self.tensors)
    }

    /// The piece of a gather that copies the bytes `range` of `location`, a range within the
    /// tensor's own bytes, to byte `into` of the gather's destination.
    ///
    /// # Errors
    ///
    /// When the range reaches past the tensor's bytes.
    pub(crate) fn piece(
        &self,
        location: &TensorLocation,
        range: Range<usize>,
        into: usize,
    ) -> Result<GatherSegment> {
        let length = location.bytes.1 - location.bytes.0;
        if range.start > range.end || range.end as u64 > length {
            return Err(Error::weight(
                &location.tensor,
                format!(
                    "bytes {}..{} reach past the tensor's {length} bytes",
                    range.start, range.end
                ),
            ));
        }

        // The header's checks bound every tensor's bytes within its shard's payload
        // (`header_tensors`), so the offset is a byte of the file.
        let file = &self.files[location.file];
        Ok(GatherSegment {
            shard: location.file,
            offset: file.header + location.bytes.0 + range.start as u64,
            length: range.len(),
            into,
        })
    }

    /// Copies `pieces` from the shards into `into`, each at its place ([`reads::read`]).
    ///
    /// # Errors
    ///
    /// When a read fails or a shard is shorter than its header states.
    pub(crate) fn read(&self, pieces: &[GatherSegment], into: &mut [u8]) -> Result<()> {
        let shards = self
            .files
            .iter()
            .map(|file| Shard {
                file: &file.file,
                path: &file.path,
                blksize: file.blksize,
            })
            .collect::<Vec<_>>();
        reads::read(&shards, pieces, into)
    }

    /// The bytes `range` of `location`, a range within the tensor's own bytes.
    ///
    /// # Errors
    ///
    /// When the range reaches past the tensor's bytes, or the read fails.
    pub(crate) fn bytes(&self, location: &TensorLocation, range: Range<usize>) -> Result<Vec<u8>> {
        let piece = self.piece(location, range, 0)?;
        let mut bytes = vec![0_u8; piece.length];
        self.read(&[piece], &mut bytes)?;
        Ok(bytes)
    }
}

/// The shard paths an index file names, in order of first mention.
fn shards_from_index(index: &Path) -> Result<Vec<PathBuf>> {
    let text = service::read_to_string(index).map_err(|source| Error::Io {
        path: index.to_path_buf(),
        source,
    })?;
    let parsed: IndexFile = serde_json::from_str(&text).map_err(|error| Error::Checkpoint {
        path: index.to_path_buf(),
        problem: format!("the shard index is not valid JSON: {error}"),
    })?;
    let root = index.parent().unwrap_or(Path::new("."));
    let mut seen = std::collections::BTreeSet::new();
    let mut paths = Vec::new();
    for shard in parsed.weight_map.into_values() {
        validate_relative_path(index, &shard)?;
        if seen.insert(shard.clone()) {
            paths.push(root.join(shard));
        }
    }
    if paths.is_empty() {
        return Err(Error::Checkpoint {
            path: index.to_path_buf(),
            problem: "the shard index names no file".to_owned(),
        });
    }
    Ok(paths)
}

/// The index file's shape: the metadata block is not read.
#[derive(serde::Deserialize)]
struct IndexFile {
    weight_map: BTreeMap<String, String>,
}

/// Every tensor the header `stated` of shard `file` names, each with its element type, its extents
/// and its byte range in a payload of `payload` bytes. The merged [`TensorIndex`] is sorted once
/// in [`Shards::from_shards`] after all shards are combined.
///
/// The format's own crate parsed the header and checked every tensor's byte range against its
/// extents and element width. **What stays this crate's is the element type**, because the
/// format crate's `Dtype` is the format's and the tensor library's is what a kernel computes on:
/// a type that cannot be expressed is refused here, at open, with the tensor in the message,
/// before it could reach a launch that would misread its bytes.
fn header_tensors(
    path: &Path,
    stated: &Metadata,
    file: usize,
    payload: u64,
) -> Result<Vec<TensorLocation>> {
    let entries = stated.tensors();
    let mut tensors = Vec::with_capacity(entries.len());
    for (name, info) in entries {
        let dtype = element_type(path, &name, info.dtype)?;
        let shape = extents(path, &name, &info.shape)?;
        let start = info.data_offsets.0 as u64;
        let end = info.data_offsets.1 as u64;

        if start > end || end > payload {
            return Err(Error::Checkpoint {
                path: path.to_path_buf(),
                problem: format!(
                    "tensor `{name}` claims bytes {start}..{end} of a {payload}-byte payload"
                ),
            });
        }
        tensors.push(TensorLocation {
            file,
            tensor: name,
            dtype,
            shape,
            bytes: (start, end),
        });
    }
    Ok(tensors)
}

/// The operator ABI element type the format's `Dtype` names.
///
/// **Every variant of the crate's enum is named here and there is no catch-all.** A variant the
/// crate adds must be a compile error in this file, because the alternative is a `_` arm that reads
/// a future element type as whatever the arm says, and a silent default in a checkpoint parser is a
/// wrong number with a right shape. The variants the ABI has no type for are refused by name: they
/// are real format types this operator set does not speak, and reading one as another type would be
/// worse than refusing the shard.
fn element_type(path: &Path, tensor: &str, dtype: FormatDtype) -> Result<DType> {
    let refuses = |kind: &str| {
        Err(Error::Checkpoint {
            path: path.to_path_buf(),
            problem: format!(
                "tensor `{tensor}` is `{kind}`, which the operator ABI has no type for"
            ),
        })
    };
    match dtype {
        FormatDtype::U8 => Ok(DType::U8),
        FormatDtype::I8 => Ok(DType::I8),
        FormatDtype::U32 => Ok(DType::U32),
        FormatDtype::I16 => Ok(DType::I16),
        FormatDtype::I32 => Ok(DType::I32),
        FormatDtype::I64 => Ok(DType::I64),
        FormatDtype::F16 => Ok(DType::F16),
        FormatDtype::BF16 => Ok(DType::BF16),
        FormatDtype::F32 => Ok(DType::F32),
        FormatDtype::F64 => Ok(DType::F64),
        FormatDtype::F8_E4M3 => Ok(DType::F8E4M3),
        FormatDtype::F4 => Ok(DType::F4),
        FormatDtype::F8_E8M0 => Ok(DType::F8E8M0),
        FormatDtype::BOOL => refuses("BOOL"),
        FormatDtype::U16 => refuses("U16"),
        FormatDtype::U64 => refuses("U64"),
        FormatDtype::C64 => refuses("C64"),
        FormatDtype::F6_E2M3 => refuses("F6_E2M3"),
        FormatDtype::F6_E3M2 => refuses("F6_E3M2"),
        FormatDtype::F8_E5M2 => refuses("F8_E5M2"),
        FormatDtype::F8_E4M3FNUZ => refuses("F8_E4M3FNUZ"),
        FormatDtype::F8_E5M2FNUZ => refuses("F8_E5M2FNUZ"),
        // The crate marks `Dtype` `#[non_exhaustive]`, so the language requires a catch-all: a
        // release may name an element type this build has never heard of. It **refuses** and prints
        // the variant it saw rather than reading it as one of ours, so the arm the exhaustiveness
        // rule forces is the one that cannot become a silent default.
        other => refuses(&format!("{other:?}")),
    }
}

/// The extents of a tensor a kernel argument can carry.
///
/// The format allows any rank; a tensor's strided operations and a kernel argument take at most
/// [`MAX_DIMS`](tensor::nditer::MAX_DIMS) axes, so a shard of deeper tensors is refused by name
/// instead of truncated to the axes that fit.
fn extents(path: &Path, tensor: &str, dims: &[usize]) -> Result<Shape> {
    if dims.len() > MAX_DIMS {
        return Err(Error::Checkpoint {
            path: path.to_path_buf(),
            problem: format!(
                "tensor `{tensor}` has {} axes, more than a kernel argument's {MAX_DIMS}",
                dims.len()
            ),
        });
    }
    Ok(Shape::from(dims))
}

/// The element count of `shape`, in the width a load's byte arithmetic runs in.
pub(crate) fn numel(shape: &Shape) -> u64 {
    shape.elem_count() as u64
}

/// The extent of `axis` of `shape`, or zero for an axis the shape does not have.
pub(crate) fn dim(shape: &Shape, axis: usize) -> u64 {
    shape.dims().get(axis).map_or(0, |extent| *extent as u64)
}

/// The extent of the last axis of `shape`, or zero for a shape of no axes.
pub(crate) fn last(shape: &Shape) -> u64 {
    shape.dims().last().map_or(0, |extent| *extent as u64)
}
