//! Safetensors checkpoints: shard sets, pipeline composition, and adapter attachment.

use std::collections::{BTreeMap, BTreeSet};
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};

use proto::checkpoint::RootFile;
use sha2::Digest as _;
use tensor::DType;

use crate::adapter::{Adapter, Fusion};
use crate::error::{Error, Result};
pub use crate::shards::{
    CheckpointFile, FileIdentity, Library, Snapshot, Source, Sources, TensorLocation,
};
use crate::shards::{Shards, validate_relative_path};

/// The bytes of a checkpoint tensor that a weight's bytes are gathered from: `rows` ranges of
/// `len` bytes within the tensor's own bytes, the first at byte `start` and each `stride` bytes
/// after the one before. A contiguous range is one row.
///
/// A run is the read's whole description, whatever its row count: a column block of a matrix (a
/// tensor-parallel rank's share of every row) is one run, not a range per row, so computing a
/// weight's runs, its key ([`crate::store::WeightKey`]) and its bounds takes time in the number
/// of runs. Only [`Checkpoint::gather`], which copies the bytes, visits the rows.
///
/// A load computes its runs from the shard headers alone, so every bound a device load checks
/// is checked by a meta load too, without a payload byte read; a device load then copies the
/// runs in order.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Run<'c> {
    pub(crate) location: &'c TensorLocation,
    /// The first row's first byte, within the tensor's own bytes.
    pub(crate) start: usize,
    /// The bytes of each row.
    pub(crate) len: usize,
    /// The rows; zero for a run of no byte.
    pub(crate) rows: usize,
    /// The bytes from one row's first byte to the next one's; at least `len` when `rows > 1`.
    pub(crate) stride: usize,
}

impl<'c> Run<'c> {
    /// The contiguous bytes `range` of `location`.
    pub(crate) fn contiguous(location: &'c TensorLocation, range: std::ops::Range<usize>) -> Self {
        Self {
            location,
            start: range.start,
            len: range.len(),
            rows: 1,
            stride: range.len(),
        }
    }

    /// The bytes the run holds.
    pub(crate) fn bytes(&self) -> usize {
        self.len * self.rows
    }

    /// The run's byte ranges, row by row: what a copy of its bytes visits.
    pub(crate) fn ranges(&self) -> impl Iterator<Item = std::ops::Range<usize>> + '_ {
        (0..self.rows).map(|row| {
            let first = self.start + row * self.stride;
            first..first + self.len
        })
    }
}

/// A pipeline's index, as diffusers writes it: the pipeline's class and each component's
/// library, class and directory.
///
/// A component is a key whose value is `[library, class]` or `[library, class, options]`; its
/// directory is the options' `subfolder` when stated and the key otherwise. A key beginning with
/// `_` is the index's own metadata, a key of another value an attribute of the pipeline's
/// configuration, and a component declared `[null, null]` is declared absent.
///
/// The index states each component's layout, not which directory holds it: a modular index's
/// `pretrained_model_name_or_path` is its exporter's free text, and the released exports name the
/// base release there for components they hold themselves. Which source holds each component is
/// decided by what each source holds ([`PipelineIndex::open`]).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PipelineIndex {
    /// The file the index was read from, which refusals name.
    path: PathBuf,
    /// The pipeline class it declares (`_class_name`).
    class: String,
    /// Each component it declares, by name.
    components: BTreeMap<String, Component>,
}

/// One component a pipeline index declares.
#[derive(Clone, Debug, PartialEq, Eq)]
struct Component {
    /// The library that names its files (`transformers`, `diffusers`).
    library: String,
    /// Its directory below the pipeline's root.
    directory: String,
}

impl PipelineIndex {
    /// The index of the pipeline at `source`, read from `file`, the root file its checkpoints name
    /// their class in ([`RootFile`]); no other file is read in its place.
    ///
    /// # Errors
    ///
    /// When the directory publishes no such index, or the index is not one.
    pub fn read(source: &Source, file: RootFile) -> Result<Self> {
        let name = file.name();
        match source.sidecar(name)? {
            Some(value) => Self::parse(&source.directory().join(name), &value),
            None => Err(Error::Checkpoint {
                path: source.directory().to_path_buf(),
                problem: format!("declares no pipeline: it publishes no {name}"),
            }),
        }
    }

    /// The index `value`, read from the file `path`.
    ///
    /// # Errors
    ///
    /// When `value` is not an object, states no `_class_name`, or declares a component that is
    /// not `[library, class, options?]`.
    pub fn parse(path: &Path, value: &serde_json::Value) -> Result<Self> {
        let refuse = |problem: String| Error::Checkpoint {
            path: path.to_path_buf(),
            problem,
        };
        let object = value
            .as_object()
            .ok_or_else(|| refuse("a pipeline index is a JSON object".to_owned()))?;
        let class = object
            .get("_class_name")
            .and_then(serde_json::Value::as_str)
            .ok_or_else(|| refuse("states no pipeline class `_class_name`".to_owned()))?
            .to_owned();

        let mut components = BTreeMap::new();
        for (name, declared) in object.iter().filter(|(name, _)| !name.starts_with('_')) {
            // A key whose value is not an array is an attribute of the pipeline's own
            // configuration (`force_zeros_for_empty_prompt`), not a component.
            let Some(parts) = declared.as_array() else {
                continue;
            };
            let malformed = || {
                refuse(format!(
                    "declares `{name}` as {declared}, not [library, class, options?]"
                ))
            };
            let (library, class) = match parts.as_slice() {
                [library, class] | [library, class, _] => (library, class),
                _ => return Err(malformed()),
            };
            if library.is_null() && class.is_null() {
                continue;
            }
            let library = library.as_str().ok_or_else(malformed)?.to_owned();
            class.as_str().ok_or_else(malformed)?;

            let directory = match parts.get(2).and_then(|options| options.get("subfolder")) {
                None | Some(serde_json::Value::Null) => name.clone(),
                Some(subfolder) => subfolder.as_str().ok_or_else(malformed)?.to_owned(),
            };
            validate_relative_path(path, &directory)?;
            components.insert(name.clone(), Component { library, directory });
        }

        Ok(Self {
            path: path.to_path_buf(),
            class,
            components,
        })
    }

    /// The pipeline class the index declares.
    pub fn class(&self) -> &str {
        &self.class
    }

    /// Whether the index declares the component `name`.
    pub fn declares(&self, name: &str) -> bool {
        self.components.contains_key(name)
    }

    /// The pipeline at `source`, and of the base release `base` it continues when it is an
    /// export that omits some of its components, composed of every component the index declares
    /// that either holds ([`Checkpoint::compose`]), its statements read from `source`'s root:
    ///
    /// - a stage from the first of `source` and `base` whose directory of the component holds a
    ///   shard set of its library ([`PipelineIndex::stage`]): an export's own network, and the
    ///   base's encoders and decoders, whatever stray configuration the export keeps of them;
    /// - otherwise a directory of configuration from the first of them that holds the directory
    ///   ([`PipelineIndex::directory`]): an export's own schedulers, and the base's tokenizer and
    ///   processor.
    ///
    /// A declared component neither holds (an export's index declares every component of its
    /// pipeline class, such as a network it was not distilled from) is not part of the
    /// pipeline, and a read of it is refused by its name.
    ///
    /// # Errors
    ///
    /// A stage whose shards do not parse, or a pipeline of no stage.
    pub fn open(&self, source: &Source, base: Option<&Source>) -> Result<Checkpoint> {
        let sources: Vec<&Source> = std::iter::once(source).chain(base).collect();
        let mut stages = BTreeMap::new();
        let mut directories = BTreeMap::new();
        for (name, component) in &self.components {
            let held: Vec<(&Source, Source)> = sources
                .iter()
                .filter_map(|from| Some((*from, self.directory(name, from).ok()?)))
                .collect();
            let library = Library::named(&component.library);
            let stored = held
                .iter()
                .find(|(_, directory)| {
                    library.is_some_and(|library| library.declares_shards(directory.directory()))
                })
                .map(|(from, _)| *from);
            match (stored, held.into_iter().next()) {
                (Some(from), _) => {
                    stages.insert(name.clone(), self.stage(name, from)?);
                }
                (None, Some((_, directory))) => {
                    directories.insert(name.clone(), directory);
                }
                (None, None) => {}
            }
        }
        Checkpoint::compose(source.clone(), stages, directories)
    }

    /// The directory below `source` that the component `name` lies in, whether or not `source`
    /// holds it.
    ///
    /// # Errors
    ///
    /// When the index does not declare the component.
    pub fn place(&self, name: &str, source: &Source) -> Result<Source> {
        Ok(source.join(&self.component(name)?.directory))
    }

    /// The component `name`'s directory under `source`, which holds only configuration.
    ///
    /// # Errors
    ///
    /// When the index does not declare the component, or `source` does not hold its directory.
    pub fn directory(&self, name: &str, source: &Source) -> Result<Source> {
        let directory = self.place(name, source)?;
        if !directory.directory().is_dir() {
            return Err(Error::Checkpoint {
                path: directory.directory().to_path_buf(),
                problem: format!(
                    "is the directory {} declares for `{name}`, and it is not here",
                    self.path.display()
                ),
            });
        }
        Ok(directory)
    }

    /// The component `name`'s shard set under `source`, read by the names its library declares.
    ///
    /// # Errors
    ///
    /// When the index does not declare the component, declares it with a library whose shard set
    /// this loader does not read, or its directory under `source` declares no shard set.
    pub fn stage(&self, name: &str, source: &Source) -> Result<Checkpoint> {
        let component = self.component(name)?;
        let library = Library::named(&component.library).ok_or_else(|| Error::Checkpoint {
            path: self.path.clone(),
            problem: format!(
                "declares `{name}` of the library `{}`, whose shard set this loader does not read",
                component.library
            ),
        })?;
        Checkpoint::shards(&source.join(&component.directory), library)
    }

    /// The component `name` as the index declares it.
    fn component(&self, name: &str) -> Result<&Component> {
        self.components.get(name).ok_or_else(|| Error::Checkpoint {
            path: self.path.clone(),
            problem: format!("declares no component `{name}`"),
        })
    }
}

/// A checkpoint: its open shards and the tensors they hold, or a pipeline of components.
///
/// A flat checkpoint is one shard set ([`Checkpoint::open`], [`Checkpoint::shards`]). A
/// *pipeline* is composed of components ([`Checkpoint::compose`]): the stages that hold weights,
/// each a flat checkpoint with its own shards and therefore its own file identities, and the
/// directories that hold only configuration (a processor, a scheduler). Which components a
/// pipeline has, and where each comes from, is its model family's statement read from the
/// pipeline's index ([`PipelineIndex`]) and its manifests; nothing is discovered by scanning.
pub struct Checkpoint {
    shards: Arc<Shards>,
    /// A pipeline's stages, by component name.
    stages: BTreeMap<String, Checkpoint>,
    /// A pipeline's components that hold no weights, by component name, each with its directory.
    directories: BTreeMap<String, Source>,
    /// The tensors a `read` has asked this checkpoint for, so [`Checkpoint::reading`] can tell the
    /// other half of the question: what the load never touched.
    read: Mutex<BTreeSet<String>>,
    /// Non-shard files read through this checkpoint (sidecars, model configs, tokenizers, adapter
    /// manifests) so [`Checkpoint::fingerprint`] always covers every actually-read file.
    read_files: Mutex<BTreeSet<PathBuf>>,
    /// The adapter fused into this shard set's tensors ([`Checkpoint::attach`]).
    adapter: Option<Fusion>,
}

impl Checkpoint {
    /// Open the transformers checkpoint in the local directory `root`: the shard set it declares
    /// as `model.safetensors` or `model.safetensors.index.json` ([`Library`]). A checkpoint whose
    /// caller resolved another source is opened with [`Checkpoint::shards`].
    ///
    /// # Errors
    ///
    /// When the directory declares no shard set, or a shard does not parse.
    pub fn open(root: &Path) -> Result<Self> {
        Self::shards(&Source::Local(root.to_path_buf()), Library::Transformers)
    }

    /// Opens a configuration-only checkpoint directory `root` without reading or mapping any
    /// `.safetensors` weight shards (used for `load_format = "dummy"`).
    pub fn config_only(root: &Path) -> Self {
        Self {
            shards: Arc::new(Shards::empty(Source::Local(root.to_path_buf()))),
            stages: BTreeMap::new(),
            directories: BTreeMap::new(),
            read: Mutex::new(BTreeSet::new()),
            read_files: Mutex::new(BTreeSet::new()),
            adapter: None,
        }
    }

    /// Open the shard set the directory `source` declares under `library`'s names.
    ///
    /// # Errors
    ///
    /// When the directory declares no shard set, or a shard does not parse.
    pub fn shards(source: &Source, library: Library) -> Result<Self> {
        let paths = library.shards(source.directory())?;
        Self::from_shards(source, paths)
    }

    /// Open the one safetensors file `path` as a flat checkpoint of the local directory it lies
    /// in.
    ///
    /// # Errors
    ///
    /// When the file does not parse.
    pub fn open_file(path: &Path) -> Result<Self> {
        let directory = path.parent().unwrap_or(Path::new("."));
        Self::from_shards(
            &Source::Local(directory.to_path_buf()),
            vec![path.to_path_buf()],
        )
    }

    /// The pipeline whose own statements lie at `root`, composed of `stages` (each component
    /// that holds weights, opened from the one source its family states) and `directories`
    /// (each component that holds only configuration, with its directory).
    ///
    /// # Errors
    ///
    /// When one name is both a stage and a directory, or the pipeline has no stage.
    pub fn compose(
        root: Source,
        stages: BTreeMap<String, Checkpoint>,
        directories: BTreeMap<String, Source>,
    ) -> Result<Self> {
        if let Some(name) = stages.keys().find(|name| directories.contains_key(*name)) {
            return Err(Error::Checkpoint {
                path: root.directory().to_path_buf(),
                problem: format!(
                    "the component `{name}` is composed both as a stage and as a directory"
                ),
            });
        }
        if stages.is_empty() {
            return Err(Error::Checkpoint {
                path: root.directory().to_path_buf(),
                problem: "a pipeline is composed of no stage".to_owned(),
            });
        }

        Ok(Self {
            shards: Arc::new(Shards::empty(root)),
            stages,
            directories,
            read: Mutex::new(BTreeSet::new()),
            read_files: Mutex::new(BTreeSet::new()),
            adapter: None,
        })
    }

    /// This checkpoint with `part`, a checkpoint released apart from it, composed as its
    /// component `name`: a drafter released as a checkpoint of its own beside its target's
    /// (`speculative_config.model`), which the model reads as one checkpoint with its target's.
    /// The part keeps its own shards and file identities: a read names its tensors by the
    /// component (`drafter.layers.0.mlp.up_proj.weight`) and its files below it
    /// (`drafter/config.json`, [`Checkpoint::sidecar`]), and the weights read from it are kept
    /// under its files.
    ///
    /// # Errors
    ///
    /// When this checkpoint composes a component `name` already, or holds a tensor of its own
    /// below the name, which a read of the component's tensors would find in its place.
    pub fn with_component(mut self, name: &str, part: Checkpoint) -> Result<Self> {
        let refuse = |problem: String| Error::Checkpoint {
            path: self.root().to_path_buf(),
            problem,
        };
        if self.stages.contains_key(name) || self.directories.contains_key(name) {
            return Err(refuse(format!("composes a component `{name}` already")));
        }
        let prefix = format!("{name}.");
        if let Some(tensor) = self.names().find(|tensor| tensor.starts_with(&prefix)) {
            return Err(refuse(format!(
                "holds the tensor `{tensor}` of its own, below the component `{name}` a \
                 checkpoint released apart is composed as"
            )));
        }

        self.stages.insert(name.to_owned(), part);
        Ok(self)
    }

    /// Open the shard set `paths`, files of the directory `source`, as one flat checkpoint.
    pub(crate) fn from_shards(source: &Source, paths: Vec<PathBuf>) -> Result<Self> {
        Ok(Self {
            shards: Arc::new(Shards::from_shards(source, paths)?),
            stages: BTreeMap::new(),
            directories: BTreeMap::new(),
            read: Mutex::new(BTreeSet::new()),
            read_files: Mutex::new(BTreeSet::new()),
            adapter: None,
        })
    }

    /// Returns a fresh view sharing this checkpoint's immutable shard handles and tensor index
    /// with an independent empty read-tracking set, avoiding redundant file opens and header
    /// parses across concurrent rank or profile loads. Returns `None` if an adapter is attached.
    pub fn fresh(&self) -> Option<Self> {
        if self.adapter.is_some() {
            return None;
        }
        let mut stages = BTreeMap::new();
        for (name, stage) in &self.stages {
            stages.insert(name.clone(), stage.fresh()?);
        }
        Some(Self {
            shards: Arc::clone(&self.shards),
            stages,
            directories: self.directories.clone(),
            read: Mutex::new(BTreeSet::new()),
            read_files: Mutex::new(BTreeSet::new()),
            adapter: None,
        })
    }

    /// Whether every open shard file in this checkpoint (and its pipeline stages) still matches
    /// the filesystem stat identity captured when it was opened.
    pub fn is_current(&self) -> bool {
        let files = self.shards.files();
        let shards_match = if files.len() <= 8 {
            files.iter().all(CheckpointFile::is_current)
        } else {
            service::fork_join(files, CheckpointFile::is_current)
                .into_iter()
                .all(|ok| ok)
        };
        shards_match && self.stages.values().all(Checkpoint::is_current)
    }

    /// Records a non-shard file path read from this checkpoint (or its components or adapter
    /// directory) so [`Checkpoint::fingerprint`] covers it and reports an error if it becomes
    /// unreadable.
    pub fn record_file_read(&self, path: impl Into<PathBuf>) {
        if let Ok(mut files) = self.read_files.lock() {
            files.insert(path.into());
        }
    }

    /// Content-and-metadata fingerprint of this checkpoint, covering every visible file in its
    /// root, pipeline stages, component directories, and attached adapter directory, plus every
    /// open shard's [`FileIdentity`].
    ///
    /// The digest is a pure deterministic function of on-disk state and does not depend on in-memory
    /// read history (`sidecar` / `record_file_read`); every recorded read path is still stat-checked
    /// so a deleted or unreadable file fails loudly instead of being silently omitted.
    ///
    /// # Errors
    ///
    /// Returns an I/O or checkpoint error whenever a directory listing or file stat fails; read
    /// failures are never silently omitted from the fingerprint.
    pub fn fingerprint(&self) -> Result<[u8; 32]> {
        fn feed_str(hasher: &mut sha2::Sha256, tag: &[u8], value: &str) {
            hasher.update(tag);
            hasher.update((value.len() as u64).to_le_bytes());
            hasher.update(value.as_bytes());
        }

        fn collect_dir(
            base: &Path,
            current: &Path,
            skip_top_dirs: &BTreeSet<&str>,
            skip_files: &BTreeSet<&Path>,
            out: &mut BTreeMap<String, PathBuf>,
        ) -> Result<()> {
            let entries = service::read_dir(current).map_err(|source| Error::Io {
                path: current.to_path_buf(),
                source,
            })?;
            let is_top = current == base;
            for entry in entries {
                let entry = entry.map_err(|source| Error::Io {
                    path: current.to_path_buf(),
                    source,
                })?;
                let file_name = entry.file_name();
                let name = file_name.to_string_lossy();
                if name.starts_with('.') {
                    continue;
                }
                let path = entry.path();
                let link_meta = std::fs::symlink_metadata(&path).map_err(|source| Error::Io {
                    path: path.clone(),
                    source,
                })?;
                let file_type = link_meta.file_type();
                if file_type.is_dir() {
                    if is_top && skip_top_dirs.contains(name.as_ref()) {
                        continue;
                    }
                    collect_dir(base, &path, skip_top_dirs, skip_files, out)?;
                } else if file_type.is_file() {
                    if skip_files.contains(path.as_path()) {
                        continue;
                    }
                    let rel = path
                        .strip_prefix(base)
                        .unwrap_or(&path)
                        .to_string_lossy()
                        .into_owned();
                    out.insert(rel, path);
                } else if file_type.is_symlink() {
                    let target_meta = std::fs::metadata(&path).map_err(|source| Error::Io {
                        path: path.clone(),
                        source,
                    })?;
                    // Follow symlinks to regular files (such as HF snapshot blob links), skipping
                    // directory symlinks to prevent traversal cycles.
                    if target_meta.is_file() && !skip_files.contains(path.as_path()) {
                        let rel = path
                            .strip_prefix(base)
                            .unwrap_or(&path)
                            .to_string_lossy()
                            .into_owned();
                        out.insert(rel, path);
                    }
                }
            }
            Ok(())
        }

        fn feed_directory_files(
            hasher: &mut sha2::Sha256,
            dir: &Path,
            skip_top_dirs: &BTreeSet<&str>,
            skip_files: &BTreeSet<&Path>,
        ) -> Result<()> {
            let mut discovered = BTreeMap::new();
            collect_dir(dir, dir, skip_top_dirs, skip_files, &mut discovered)?;
            for (rel, path) in discovered {
                let identity = FileIdentity::of(&path)?;
                feed_str(hasher, b"file:", &rel);
                feed_str(hasher, b"id:", identity.as_str());
            }
            Ok(())
        }

        let mut hasher = sha2::Sha256::new();
        feed_str(&mut hasher, b"root:", &self.root().to_string_lossy());
        let skip_top_dirs: BTreeSet<&str> = self
            .stages
            .keys()
            .chain(self.directories.keys())
            .map(String::as_str)
            .collect();
        let skip_files: BTreeSet<&Path> = self
            .shards
            .files()
            .iter()
            .map(CheckpointFile::path)
            .collect();
        feed_directory_files(&mut hasher, self.root(), &skip_top_dirs, &skip_files)?;

        for file in self.shards.files() {
            feed_str(&mut hasher, b"shard:", &file.path().to_string_lossy());
            feed_str(&mut hasher, b"id:", file.identity().as_str());
        }
        for (name, stage) in &self.stages {
            feed_str(&mut hasher, b"stage:", name);
            hasher.update(stage.fingerprint()?);
        }
        let no_dirs = BTreeSet::new();
        let no_files = BTreeSet::new();
        for (name, directory) in &self.directories {
            feed_str(&mut hasher, b"dir:", name);
            feed_str(
                &mut hasher,
                b"path:",
                &directory.directory().to_string_lossy(),
            );
            feed_directory_files(&mut hasher, directory.directory(), &no_dirs, &no_files)?;
        }
        if let Some(fusion) = &self.adapter {
            hasher.update(b"adapter:1");
            feed_str(
                &mut hasher,
                b"adapter_dir:",
                &fusion.directory().to_string_lossy(),
            );
            feed_directory_files(&mut hasher, fusion.directory(), &no_dirs, &no_files)?;
            for name in self.shards.names() {
                if let Some(delta) = fusion.delta(name) {
                    feed_str(&mut hasher, b"delta:", name);
                    feed_str(&mut hasher, b"id:", delta.identity.as_str());
                }
            }
        } else {
            hasher.update(b"adapter:0");
        }
        let recorded: Vec<PathBuf> = self
            .read_files
            .lock()
            .map_err(|_| Error::Checkpoint {
                path: self.root().to_path_buf(),
                problem: "checkpoint read-file tracker poisoned".to_owned(),
            })?
            .iter()
            .cloned()
            .collect();
        // Verify every previously read file remains readable on disk without folding in-memory read
        // history into the digest stream: all visible files under root, stages, directories, and
        // adapters are already covered deterministically above, so read-only queries (`sidecar`,
        // `record_file_read`) must keep `fingerprint()` strictly idempotent.
        for path in recorded {
            let _ = FileIdentity::of(&path)?;
        }
        Ok(hasher.finalize().into())
    }

    /// The directory this checkpoint was opened at: a pipeline's, the directory of its own
    /// statements.
    pub fn root(&self) -> &Path {
        self.shards.source.directory()
    }

    /// The directory of the pipeline component `name`, wherever its source put it: a stage's,
    /// or that of a component that holds no weights; `None` for a name the pipeline composes no
    /// component of.
    pub fn component(&self, name: &str) -> Option<&Path> {
        self.stages
            .get(name)
            .map(Checkpoint::root)
            .or_else(|| self.directories.get(name).map(Source::directory))
    }

    /// The names of the pipeline's components, those that hold weights and those that hold
    /// none.
    pub fn components(&self) -> impl Iterator<Item = &str> {
        self.stages
            .keys()
            .chain(self.directories.keys())
            .map(String::as_str)
    }

    /// Whether this checkpoint is a pipeline of components rather than one model's shards: its
    /// stages hold its tensors and its root holds none. A model's checkpoint with a part released
    /// apart from it ([`Checkpoint::with_component`]) is one model's shards.
    pub fn is_pipeline(&self) -> bool {
        self.shards.tensors.is_empty() && self.stages.values().any(|stage| !stage.is_empty())
    }

    /// The stage `name`, with its own shards and file identities.
    pub fn stage(&self, name: &str) -> Result<&Checkpoint> {
        self.stages.get(name).ok_or_else(|| Error::Checkpoint {
            path: PathBuf::from(name),
            problem: format!(
                "this checkpoint has no stage `{name}`; it holds {}",
                self.stages
                    .keys()
                    .map(String::as_str)
                    .collect::<Vec<_>>()
                    .join(", ")
            ),
        })
    }

    /// The names of the stages, in order.
    pub fn stages(&self) -> impl Iterator<Item = &str> {
        self.stages.keys().map(String::as_str)
    }

    /// Every element type the checkpoint or one of its stages holds, each once.
    pub fn dtypes(&self) -> Vec<DType> {
        let mut dtypes: Vec<DType> = Vec::new();
        for dtype in self
            .shards
            .dtypes()
            .iter()
            .copied()
            .chain(self.stages.values().flat_map(Checkpoint::dtypes))
        {
            if !dtypes.contains(&dtype) {
                dtypes.push(dtype);
            }
        }
        dtypes
    }

    /// The JSON document at the checkpoint-relative path `relative`, or `None` when it is absent.
    ///
    /// A checkpoint's configuration lives beside its shards rather than in them (`config.json`, a
    /// stage's `vae/config.json`, a quantization declaration). A path whose first directory names
    /// a component of a pipeline is read from that component's directory, wherever its source
    /// put it; any other path from the checkpoint's own directory. Whether an absent document is a
    /// refusal is the reader's question, so absence is `None`.
    ///
    /// # Errors
    ///
    /// When the file exists and cannot be read or is not JSON.
    pub fn sidecar(&self, relative: &str) -> Result<Option<serde_json::Value>> {
        validate_relative_path(self.root(), relative)?;
        if let Some((component, file)) = relative.split_once('/') {
            if let Some(stage) = self.stages.get(component) {
                let value = stage.shards.source.sidecar(file)?;
                if value.is_some() {
                    stage.record_file_read(stage.shards.source.directory().join(file));
                }
                return Ok(value);
            }
            if let Some(directory) = self.directories.get(component) {
                let value = directory.sidecar(file)?;
                if value.is_some() {
                    self.record_file_read(directory.directory().join(file));
                }
                return Ok(value);
            }
        }
        let value = self.shards.source.sidecar(relative)?;
        if value.is_some() {
            self.record_file_read(self.shards.source.directory().join(relative));
        }
        Ok(value)
    }

    /// The checkpoint's shards.
    pub fn files(&self) -> &[CheckpointFile] {
        self.shards.files()
    }

    /// The location of the tensor named `name`.
    pub fn tensor(&self, name: &str) -> Option<&TensorLocation> {
        self.shards.tensors.get(name)
    }

    /// Every tensor's name, in order.
    pub fn names(&self) -> impl Iterator<Item = &str> {
        self.shards.tensors.keys().map(String::as_str)
    }

    /// How many tensors the checkpoint holds.
    pub fn len(&self) -> usize {
        self.shards.tensors.len()
    }

    /// Whether the checkpoint holds no tensor.
    pub fn is_empty(&self) -> bool {
        self.shards.tensors.is_empty()
    }

    /// The identity of the file that holds `tensor`.
    ///
    /// An adapter-fused tensor is produced from the base shard and the adapter together, and its
    /// identity names both ([`Checkpoint::attach`]).
    pub fn identity(&self, tensor: &str) -> Option<&FileIdentity> {
        if let Some(delta) = self
            .adapter
            .as_ref()
            .and_then(|fusion| fusion.delta(tensor))
        {
            return Some(&delta.identity);
        }
        let location = self.shards.tensors.get(tensor)?;
        Some(self.shards.files[location.file].identity())
    }

    /// [`Checkpoint::identity`] of the tensor at `location`, one of this checkpoint's own
    /// ([`Checkpoint::locate`]), for a reader that has located it already.
    pub(crate) fn identity_at(&self, location: &TensorLocation) -> &FileIdentity {
        if let Some(delta) = self
            .adapter
            .as_ref()
            .and_then(|fusion| fusion.delta(&location.tensor))
        {
            return &delta.identity;
        }
        self.shards.files[location.file].identity()
    }

    /// The location of the tensor named `name`, as its shard's header states it.
    ///
    /// Unlike [`Checkpoint::tensor`], an absent name is an error. No payload byte is touched.
    pub fn locate(&self, name: &str) -> Result<&TensorLocation> {
        self.shards
            .tensors
            .get(name)
            .ok_or_else(|| Error::MissingTensor(name.to_owned()))
    }

    /// Reads the bytes of the tensor named `name` into host memory, row-major, in the element
    /// type and extents [`Checkpoint::locate`] states for it; the fused value of a tensor an
    /// attached adapter edits.
    ///
    /// # Errors
    ///
    /// When the checkpoint holds no tensor of the name, or its bytes cannot be read.
    pub fn read(&self, name: &str) -> Result<Vec<u8>> {
        let location = self.locate(name)?;
        if let Ok(mut read) = self.read.lock() {
            read.insert(name.to_owned());
        }

        let length = usize::try_from(location.bytes.1 - location.bytes.0)
            .map_err(|_| Error::weight(name, "the tensor's bytes are past usize::MAX"))?;
        self.gather(&[Run::contiguous(location, 0..length)])
    }

    /// The bytes `runs` name, concatenated in order: each run's rows within its tensor's own
    /// bytes, read from its shard, or the fused value of a tensor an attached adapter edits.
    ///
    /// Every weight a load publishes and every tensor [`Checkpoint::read`] returns is taken
    /// through here, so an adapter's edit reaches every reader of the tensor, and a tensor no
    /// adapter edits is read from its shard unchanged. The rows' reads are issued together, so
    /// a weight gathered from many tensors (a slice of each of a layer's experts) is read with
    /// several reads in flight ([`crate::reads`]).
    ///
    /// # Errors
    ///
    /// When a row reaches past its tensor, a read fails, or an adapter's fusion does.
    pub(crate) fn gather(&self, runs: &[Run<'_>]) -> Result<Vec<u8>> {
        let total = runs.iter().map(Run::bytes).sum();
        let mut gathered = vec![0_u8; total];
        let mut pieces = Vec::new();
        let mut into = 0;
        let mut touched = Vec::new();

        // Consecutive runs of one tensor form a group: the adapter fuses a group's rows in one
        // call, which reads its factors once.
        let mut at = 0;
        while at < runs.len() {
            let location = runs[at].location;
            touched.push(&location.tensor);
            let group = runs[at..]
                .iter()
                .take_while(|other| std::ptr::eq(other.location, location))
                .count();
            let group_runs = &runs[at..at + group];

            match self
                .adapter
                .as_ref()
                .and_then(|fusion| fusion.delta(&location.tensor))
            {
                Some(delta) => {
                    let ranges = group_runs
                        .iter()
                        .flat_map(Run::ranges)
                        .map(|range| (range.start, range.end))
                        .collect::<Vec<_>>();
                    let fused = crate::adapter::fused(&self.shards, location, delta, &ranges)?;
                    gathered[into..into + fused.len()].copy_from_slice(&fused);
                    into += fused.len();
                }
                None => {
                    for range in group_runs.iter().flat_map(Run::ranges) {
                        let len = range.len();
                        pieces.push(self.shards.piece(location, range, into)?);
                        into += len;
                    }
                }
            }
            at += group;
        }

        self.shards.read(&pieces, &mut gathered)?;
        if !touched.is_empty()
            && let Ok(mut read) = self.read.lock()
        {
            for name in touched {
                if !read.contains(name) {
                    read.insert(name.clone());
                }
            }
        }
        Ok(gathered)
    }

    /// Fuse `adapter` into this flat checkpoint's tensors and return the adapted checkpoint.
    ///
    /// From then on every byte read of a tensor the adapter edits is its fused value, a tensor the
    /// adapter assigns is one of the checkpoint's tensors, and every other tensor reads as it did
    /// ([`crate::adapter`]). Which stage of a pipeline an adapter edits is its model family's
    /// statement, so the family fuses it into that stage before composing the pipeline.
    ///
    /// # Errors
    ///
    /// Fails when the checkpoint is a pipeline or already holds an adapter, when the adapter edits
    /// a tensor the checkpoint does not hold, a non-floating-point tensor, or one whose extents its
    /// delta does not match, or when it assigns a tensor the checkpoint already holds.
    pub fn attach(mut self, adapter: Adapter) -> Result<Self> {
        if self.adapter.is_some() || self.is_pipeline() {
            return Err(Error::Checkpoint {
                path: self.root().to_path_buf(),
                problem: "an adapter is fused into one shard set that holds none yet".to_owned(),
            });
        }
        let root = self.root().to_path_buf();
        if Arc::get_mut(&mut self.shards).is_none() {
            self.shards = Arc::new(self.shards.try_clone()?);
        }
        let shards = Arc::get_mut(&mut self.shards).ok_or_else(|| Error::Checkpoint {
            path: root,
            problem: "failed to obtain unique ownership of checkpoint shards".to_owned(),
        })?;
        let fusion = adapter.fuse_into(shards)?;
        self.adapter = Some(fusion);
        Ok(self)
    }

    /// Fuse `adapter` into this pipeline's stage `name` ([`Checkpoint::attach`]) and return the
    /// adapted pipeline: the stage its model family or its deployment states the adapter edits.
    /// Every other stage and directory reads as it did.
    ///
    /// # Errors
    ///
    /// Fails when the pipeline composes no stage `name`, or [`Checkpoint::attach`] refuses the
    /// stage.
    pub fn attach_stage(mut self, name: &str, adapter: Adapter) -> Result<Self> {
        let stage = self.stages.remove(name).ok_or_else(|| Error::Checkpoint {
            path: self.root().to_path_buf(),
            problem: format!("composes no stage `{name}` to fuse an adapter into"),
        })?;
        self.stages.insert(name.to_owned(), stage.attach(adapter)?);
        Ok(self)
    }

    /// The adapter fused into this shard set, when one is.
    pub fn adapter(&self) -> Option<&Fusion> {
        self.adapter.as_ref()
    }

    /// The tensors a load has read from this checkpoint, and the tensors it has left alone, each
    /// list in name order so two loads can be compared.
    ///
    /// A stage of a multi-stage export legitimately reads a subset of what its shards hold
    /// (a second calibration scheme's per-layer `scale1`/`scale2`, a tied head, the calibration
    /// fields of a layer the model runs dense), so a non-empty second list is never a refusal. It
    /// says, when the numbers are wrong, which tensors nobody asked for. It reads no tensor's
    /// values.
    ///
    /// A pipeline root holds no tensors of its own, so its lists are its stages', each name
    /// qualified `stage/name`: two stages may hold one name each.
    pub fn reading(&self) -> (Vec<String>, Vec<String>) {
        let (mut read, mut unread) = (Vec::new(), Vec::new());

        let asked = self
            .read
            .lock()
            .map(|held| held.clone())
            .unwrap_or_default();
        for name in self.shards.tensors.keys() {
            if asked.contains(name) {
                read.push(name.clone());
            } else {
                unread.push(name.clone());
            }
        }

        if !self.stages.is_empty() {
            for (name, stage) in &self.stages {
                let (stage_read, stage_unread) = stage.reading();
                read.extend(stage_read.iter().map(|tensor| format!("{name}/{tensor}")));
                unread.extend(stage_unread.iter().map(|tensor| format!("{name}/{tensor}")));
            }
            read.sort();
            unread.sort();
        }
        (read, unread)
    }
}

#[cfg(test)]
#[expect(
    clippy::disallowed_methods,
    reason = "unit tests write temporary safetensors fixtures"
)]
mod tests {
    use super::*;

    use safetensors::Dtype as FormatDtype;
    use safetensors::tensor::TensorView;

    /// Writes the checkpoint of one shard of `tensors`, each `(name, format type, extents,
    /// bytes)`, into `directory`, as its declared file `model.safetensors`.
    ///
    /// The format's own writer composes the file, so the test states tensors in the format's
    /// types (one the operator ABI refuses among them) and checks this crate's reading of them.
    /// The integration tests share a writer of `weights` element types (`nn-testing`); a unit test
    /// of this crate cannot link a crate that depends on it.
    fn shard(directory: &Path, tensors: &[(&str, FormatDtype, &[usize], &[u8])]) {
        let views = tensors.iter().map(|(name, dtype, shape, bytes)| {
            let view = TensorView::new(*dtype, shape.to_vec(), bytes)
                .unwrap_or_else(|error| panic!("the fixture's `{name}`: {error}"));
            (*name, view)
        });
        let file = safetensors::serialize(views, None).expect("a shard");

        std::fs::write(directory.join("model.safetensors"), file).expect("a shard");
    }

    /// A tensor's name is matched exactly as the checkpoint stores it.
    ///
    /// A layout states the names a checkpoint holds, so a name that differs by a `model.` prefix is a
    /// different name: the map is keyed by the stored spelling and a load asks for that spelling. The
    /// audit over a deployment may normalize the prefix, because it compares the checkpoint's names
    /// against the model's key rules; this is the load's side of that distinction, and it is what makes
    /// the audit's normalized count a statement a reader can check.
    #[test]
    fn a_tensor_name_is_matched_exactly_as_the_checkpoint_stores_it() {
        let root = tempfile::tempdir().expect("a temp directory");
        // Four BF16 elements, eight bytes.
        let halfs = [0x11u8, 0x22, 0x33, 0x44, 0x55, 0x66, 0x77, 0x88];
        shard(
            root.path(),
            &[(
                "layers.0.attention.q_proj.weight",
                FormatDtype::BF16,
                &[2, 2],
                &halfs,
            )],
        );

        let checkpoint = Checkpoint::open(root.path()).expect("the shard opens");
        assert!(
            checkpoint
                .tensor("layers.0.attention.q_proj.weight")
                .is_some(),
            "the stored spelling resolves"
        );
        assert!(
            checkpoint
                .tensor("model.layers.0.attention.q_proj.weight")
                .is_none(),
            "a name that differs by the prefix is a different name, not a fallback"
        );
    }

    /// A shard's tensors read back **byte for byte at the payload-relative offsets the header
    /// states**, each with its own element type and extents, and a non-float tensor is named.
    ///
    /// The trap this pins is the one the crate's `read_metadata` makes easy to fall into: the
    /// payload starts *after* the header's length, so a reader that adds the wrong offset returns a
    /// slice of the right length for every tensor and every shape agrees. The bytes are therefore
    /// unlike the header's own text and unlike each other, and the integer tensor is checked because
    /// `names()` must keep its meaning for it: a parser that filtered to float types would make a
    /// mixed stage look uniform.
    #[test]
    fn a_shards_tensors_read_back_at_their_own_offsets_and_types() {
        let root = tempfile::tempdir().expect("a temp directory");
        // Two elements of BF16: 2 × 3 extents, twelve bytes.
        let halfs: [u8; 12] = [
            0x11, 0x22, 0x33, 0x44, 0x55, 0x66, 0x77, 0x88, 0x99, 0xaa, 0xbb, 0xcc,
        ];
        // Four I32 elements, sixteen bytes.
        let words: [u8; 16] = [
            0x01, 0x02, 0x03, 0x04, 0x05, 0x06, 0x07, 0x08, 0x09, 0x0a, 0x0b, 0x0c, 0x0d, 0x0e,
            0x0f, 0x10,
        ];
        shard(
            root.path(),
            &[
                ("halfs", FormatDtype::BF16, &[2, 3], &halfs),
                ("words", FormatDtype::I32, &[4], &words),
            ],
        );

        let checkpoint = Checkpoint::open(root.path()).expect("the shard opens");
        let mut names = checkpoint.names().collect::<Vec<_>>();
        names.sort_unstable();
        assert_eq!(
            names,
            vec!["halfs", "words"],
            "a non-float tensor is named like any other"
        );

        let located = checkpoint.locate("halfs").expect("halfs");
        assert_eq!(located.dtype, DType::BF16, "the tensor's own type");
        assert_eq!(located.shape.dims(), [2, 3], "its own extents");
        assert_eq!(
            checkpoint.read("halfs").expect("halfs"),
            halfs,
            "the bytes the header points at"
        );

        let located = checkpoint.locate("words").expect("words");
        assert_eq!(located.dtype, DType::I32, "an integer keeps its type");
        assert_eq!(located.shape.dims(), [4]);
        assert_eq!(
            checkpoint.read("words").expect("words"),
            words,
            "and its own bytes"
        );
    }

    /// Every format type the operator ABI numbers is read as that element type, the unsigned
    /// 32-bit integers of an index table and the FP64 values of a schedule among them.
    #[test]
    fn a_tensor_of_every_element_type_the_abi_numbers_keeps_its_type() {
        let root = tempfile::tempdir().expect("a temp directory");
        // Sixteen bytes: two FP64 or I64 elements, four of 32 bits, eight of 16 bits, sixteen
        // of one byte and thirty-two of four bits.
        let bytes: [u8; 16] = [
            0x01, 0x02, 0x03, 0x04, 0x05, 0x06, 0x07, 0x08, 0x09, 0x0a, 0x0b, 0x0c, 0x0d, 0x0e,
            0x0f, 0x10,
        ];
        // Each tensor is named by its format type's spelling.
        let stored: [(&str, FormatDtype, DType, usize); 13] = [
            ("U8", FormatDtype::U8, DType::U8, 16),
            ("I8", FormatDtype::I8, DType::I8, 16),
            ("U32", FormatDtype::U32, DType::U32, 4),
            ("I16", FormatDtype::I16, DType::I16, 8),
            ("I32", FormatDtype::I32, DType::I32, 4),
            ("I64", FormatDtype::I64, DType::I64, 2),
            ("F16", FormatDtype::F16, DType::F16, 8),
            ("BF16", FormatDtype::BF16, DType::BF16, 8),
            ("F32", FormatDtype::F32, DType::F32, 4),
            ("F64", FormatDtype::F64, DType::F64, 2),
            ("F8_E4M3", FormatDtype::F8_E4M3, DType::F8E4M3, 16),
            ("F4", FormatDtype::F4, DType::F4, 32),
            ("F8_E8M0", FormatDtype::F8_E8M0, DType::F8E8M0, 16),
        ];
        let shapes: Vec<[usize; 1]> = stored.iter().map(|(.., count)| [*count]).collect();
        let tensors: Vec<(&str, FormatDtype, &[usize], &[u8])> = stored
            .iter()
            .zip(&shapes)
            .map(|((name, format, ..), shape)| (*name, *format, &shape[..], &bytes[..]))
            .collect();
        shard(root.path(), &tensors);

        let checkpoint = Checkpoint::open(root.path()).expect("the shard opens");
        for (name, _, dtype, count) in stored {
            let located = checkpoint.locate(name).expect(name);
            assert_eq!(located.dtype, dtype, "{name}");
            assert_eq!(located.shape.dims(), [count], "{name}");
            assert_eq!(checkpoint.read(name).expect(name), bytes, "{name}");

            // The ABI numbers every type a checkpoint may hold.
            assert!(ops::abi::code(dtype).is_ok(), "{name}");
        }
    }

    /// A shard whose tensor is a real format type the operator ABI does not speak is refused **at
    /// open**, naming the tensor and the type, rather than read as one of ours.
    #[test]
    fn a_tensor_of_an_unknown_element_type_is_refused_by_name() {
        let root = tempfile::tempdir().expect("a temp directory");
        // `F8_E5M2` is eight bits an element, so two elements are two bytes and the crate's own
        // header validation is satisfied: what refuses is this loader's type match.
        shard(
            root.path(),
            &[("wide", FormatDtype::F8_E5M2, &[2], &[0x00, 0x01])],
        );

        let problem = Checkpoint::open(root.path())
            .err()
            .expect("a type the ABI has no name for is refused");
        let message = problem.to_string();
        assert!(
            message.contains("wide") && message.contains("F8_E5M2"),
            "the refusal names the tensor and the type: {message}"
        );
    }

    #[test]
    fn parallel_multi_shard_open_fresh_and_fingerprint_detect_modifications() {
        let root = tempfile::tempdir().expect("a temp directory");
        let write_shard = |name: &str, tensor: &str, bytes: &[u8]| {
            let mut entries = std::collections::HashMap::new();
            entries.insert(
                tensor.to_owned(),
                TensorView::new(FormatDtype::U8, vec![bytes.len()], bytes).unwrap(),
            );
            safetensors::serialize_to_file(&entries, None, &root.path().join(name)).unwrap();
        };
        let mut weight_map = serde_json::Map::new();
        for index in 0..12_usize {
            let file = format!("model-{index:05}-of-00012.safetensors");
            let tensor = format!("layer.{index}.weight");
            write_shard(&file, &tensor, &[index as u8; 4]);
            weight_map.insert(tensor, serde_json::Value::String(file));
        }
        std::fs::write(
            root.path().join("model.safetensors.index.json"),
            serde_json::json!({ "weight_map": weight_map }).to_string(),
        )
        .unwrap();
        std::fs::write(root.path().join("config.json"), r#"{"model_type":"test"}"#).unwrap();

        let opened = Checkpoint::open(root.path()).expect("multi-shard checkpoint opens");
        assert_eq!(opened.files().len(), 12);
        assert_eq!(opened.len(), 12);
        assert!(opened.is_current());
        let fp_initial = opened.fingerprint().expect("initial fingerprint");

        // A `fresh()` clone shares shards while keeping independent read-tracking state.
        let fresh = opened.fresh().expect("unadapted checkpoint clones freshly");
        assert_eq!(fresh.fingerprint().expect("fresh fingerprint"), fp_initial);
        assert_eq!(fresh.read("layer.5.weight").unwrap(), vec![5_u8; 4]);
        let (opened_read, _) = opened.reading();
        let (fresh_read, _) = fresh.reading();
        assert!(opened_read.is_empty());
        assert_eq!(fresh_read, vec!["layer.5.weight".to_owned()]);

        // Modifying config.json changes fingerprint; modifying a shard flips is_current to false.
        std::fs::write(
            root.path().join("config.json"),
            r#"{"model_type":"test","changed":true}"#,
        )
        .unwrap();
        assert_ne!(
            opened.fingerprint().expect("updated fingerprint"),
            fp_initial
        );

        write_shard(
            "model-00003-of-00012.safetensors",
            "layer.3.weight",
            &[99; 8],
        );
        assert!(!opened.is_current());

        // Duplicate tensor name across two shards is still refused deterministically.
        write_shard(
            "model-00004-of-00012.safetensors",
            "layer.3.weight",
            &[1; 4],
        );
        let dup_err = Checkpoint::open(root.path())
            .err()
            .expect("duplicate tensor refused");
        assert!(dup_err.to_string().contains("same name"), "{dup_err}");
    }

    #[test]
    fn snapshot_is_current_tracks_underlying_file_and_detects_replacement() {
        let root = tempfile::tempdir().expect("tempdir");
        shard(root.path(), &[("w", FormatDtype::F32, &[2], &[0u8; 8])]);

        let source = Source::snapshot("org/model", "abc123def", root.path());
        let checkpoint = Checkpoint::shards(&source, Library::Transformers).unwrap();
        assert_eq!(
            checkpoint.files()[0].identity().as_str(),
            "org/model@abc123def/model.safetensors"
        );
        assert!(
            checkpoint.is_current(),
            "unchanged snapshot must be current"
        );

        // Atomically replacing the underlying file (new inode) or deleting it flips `is_current`.
        let replacement = root.path().join("replacement.safetensors");
        let bytes = safetensors::serialize(
            [(
                "w",
                TensorView::new(FormatDtype::F32, vec![3], &[1u8; 12]).unwrap(),
            )],
            None,
        )
        .unwrap();
        std::fs::write(&replacement, bytes).unwrap();
        std::fs::rename(&replacement, root.path().join("model.safetensors")).unwrap();
        assert!(!checkpoint.is_current());
    }

    #[test]
    fn reading_includes_both_root_shards_and_attached_components_and_records_gather() {
        let target_dir = tempfile::tempdir().expect("target");
        let drafter_dir = tempfile::tempdir().expect("drafter");
        shard(
            target_dir.path(),
            &[
                ("a", FormatDtype::F32, &[2], &[0u8; 8]),
                ("b", FormatDtype::F32, &[2], &[0u8; 8]),
            ],
        );
        shard(
            drafter_dir.path(),
            &[("d", FormatDtype::F32, &[2], &[0u8; 8])],
        );

        let target = Checkpoint::open(target_dir.path()).unwrap();
        let drafter = Checkpoint::open(drafter_dir.path()).unwrap();
        let composed = target.with_component("drafter", drafter).unwrap();

        let loc_a = composed.locate("a").unwrap();
        let _ = composed
            .gather(&[Run::contiguous(loc_a, 0..8)])
            .expect("gather succeeds");
        let _ = composed.stage("drafter").unwrap().read("d").unwrap();

        let (read, unread) = composed.reading();
        assert_eq!(read, vec!["a", "drafter/d"]);
        assert_eq!(unread, vec!["b"]);
    }

    #[test]
    fn path_traversal_rejected_in_index_pipeline_and_sidecar() {
        let root = tempfile::tempdir().expect("tempdir");
        std::fs::write(
            root.path().join("model.safetensors.index.json"),
            r#"{"weight_map": {"w": "../escape.safetensors"}}"#,
        )
        .unwrap();
        assert!(Checkpoint::open(root.path()).is_err());

        let pipeline = serde_json::json!({
            "_class_name": "TestPipeline",
            "unet": ["diffusers", "UNet", {"subfolder": "../outside"}]
        });
        assert!(PipelineIndex::parse(&root.path().join("model_index.json"), &pipeline).is_err());

        let cp = Checkpoint::config_only(root.path());
        assert!(cp.sidecar("../secret.json").is_err());
        assert!(cp.sidecar("/etc/passwd").is_err());
        assert!(cp.sidecar("a\\b.json").is_err());
        assert!(
            Source::Local(root.path().to_path_buf())
                .sidecar("a/../b.json")
                .is_err()
        );
    }

    #[test]
    fn fingerprint_covers_all_config_tokenizer_quant_and_adapter_files_and_errors_on_failure() {
        let root = tempfile::tempdir().expect("tempdir");
        let scheduler_dir = root.path().join("scheduler");
        std::fs::create_dir_all(&scheduler_dir).unwrap();
        std::fs::write(
            scheduler_dir.join("scheduler_config.json"),
            r#"{"steps":50}"#,
        )
        .unwrap();
        std::fs::write(
            root.path().join("hf_quant_config.json"),
            r#"{"algo":"FP8"}"#,
        )
        .unwrap();
        std::fs::write(root.path().join("tokenizer.json"), r#"{"vocab":100}"#).unwrap();
        shard(
            root.path(),
            &[("w.weight", FormatDtype::F32, &[2, 2], &[0u8; 16])],
        );

        // Attach an adapter with an extra contract file in its directory.
        let adapter_dir = tempfile::tempdir().expect("adapter dir");
        std::fs::write(
            adapter_dir.path().join("fastvideo_inference.json"),
            r#"{"steps":4}"#,
        )
        .unwrap();
        let adapter_bytes = safetensors::serialize(
            [(
                "w.diff",
                TensorView::new(FormatDtype::F32, vec![2, 2], &[0u8; 16]).unwrap(),
            )],
            Some(std::collections::HashMap::from([
                ("format".to_owned(), "test-v1".to_owned()),
                ("low_rank".to_owned(), "0".to_owned()),
                ("diffs".to_owned(), "1".to_owned()),
                ("assigned".to_owned(), "0".to_owned()),
            ])),
        )
        .unwrap();
        std::fs::write(
            adapter_dir.path().join("adapter.safetensors"),
            adapter_bytes,
        )
        .unwrap();
        let format = hlse::model::AdapterFormat {
            format: "test-v1".to_owned(),
            file: "adapter.safetensors".to_owned(),
            contract: "contract.json".to_owned(),
            rules: vec![hlse::model::AdapterRule {
                suffix: ".diff".to_owned(),
                leaf: "weight".to_owned(),
                role: hlse::model::AdapterRole::Diff,
            }],
            low_rank_key: "low_rank".to_owned(),
            diff_key: "diffs".to_owned(),
            assigned_key: "assigned".to_owned(),
            rank_key: None,
        };
        let adapter = Adapter::open(&Source::Local(adapter_dir.path().to_path_buf()), &format)
            .expect("adapter opens");
        let checkpoint = Checkpoint::open(root.path())
            .expect("open")
            .attach(adapter)
            .expect("attach");

        let fp0 = checkpoint.fingerprint().expect("fp0");

        // Editing scheduler config changes fingerprint.
        std::fs::write(
            scheduler_dir.join("scheduler_config.json"),
            r#"{"steps":12}"#,
        )
        .unwrap();
        let fp1 = checkpoint.fingerprint().expect("fp1");
        assert_ne!(
            fp1, fp0,
            "scheduler config edit must invalidate fingerprint"
        );

        // Editing quantization manifest changes fingerprint.
        std::fs::write(
            root.path().join("hf_quant_config.json"),
            r#"{"algo":"NVFP4"}"#,
        )
        .unwrap();
        let fp2 = checkpoint.fingerprint().expect("fp2");
        assert_ne!(
            fp2, fp1,
            "quantization manifest edit must invalidate fingerprint"
        );

        // Editing tokenizer changes fingerprint.
        std::fs::write(root.path().join("tokenizer.json"), r#"{"vocab":200}"#).unwrap();
        let fp3 = checkpoint.fingerprint().expect("fp3");
        assert_ne!(fp3, fp2, "tokenizer edit must invalidate fingerprint");

        // Editing adapter directory contract file changes fingerprint.
        std::fs::write(
            adapter_dir.path().join("fastvideo_inference.json"),
            r#"{"steps":8}"#,
        )
        .unwrap();
        let fp4 = checkpoint.fingerprint().expect("fp4");
        assert_ne!(
            fp4, fp3,
            "adapter contract edit must invalidate fingerprint"
        );

        // Read-only queries (`sidecar`, `record_file_read`) and reopening via `fresh()` must leave
        // `fingerprint()` strictly idempotent so shape/load caches hit on subsequent probes.
        let sidecar = checkpoint.sidecar("hf_quant_config.json").unwrap();
        assert!(sidecar.is_some());
        let fp_after_sidecar = checkpoint.fingerprint().expect("fp after sidecar");
        assert_eq!(
            fp_after_sidecar, fp4,
            "sidecar() must not mutate Checkpoint::fingerprint()"
        );
        checkpoint.record_file_read(root.path().join("tokenizer.json"));
        let fp_after_record = checkpoint.fingerprint().expect("fp after record_file_read");
        assert_eq!(
            fp_after_record, fp4,
            "record_file_read() must not mutate Checkpoint::fingerprint()"
        );
        let fresh = Checkpoint::open(root.path())
            .expect("reopen")
            .attach(
                Adapter::open(&Source::Local(adapter_dir.path().to_path_buf()), &format)
                    .expect("reopen adapter"),
            )
            .expect("reattach");
        assert_eq!(
            fresh.fingerprint().expect("fresh fp"),
            fp4,
            "freshly opened checkpoint must produce the same fingerprint"
        );

        // Deleting a recorded read file fails fingerprint instead of silently omitting it.
        std::fs::remove_file(root.path().join("hf_quant_config.json")).unwrap();
        assert!(
            checkpoint.fingerprint().is_err(),
            "missing recorded file must fail fingerprint"
        );

        // Missing checkpoint directory itself also returns an error.
        let missing = Checkpoint::config_only(&root.path().join("does-not-exist"));
        assert!(missing.fingerprint().is_err());
    }
}
