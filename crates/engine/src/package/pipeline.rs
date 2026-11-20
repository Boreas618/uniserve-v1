//! A video architecture of the deployment's module served as the rank's model family: the
//! pipeline and the request rules its package states (`uniserve::video::Video`), and the model
//! that computes it (`super::video`).
//!
//! The module registers a model and its rules for a diffusers pipeline's class
//! (`uniserve::register::video`). The engine resolves such a checkpoint to the family
//! [`family`] builds, whose request side is the one request processing serves the class with and
//! whose model side calls the package for everything a family states:
//!
//! - **composition**: the package names which of the deployment's sources holds each component
//!   ([`uniserve::video::Component`]), and the engine composes the checkpoint from the pipeline
//!   index of the checkpoint, each component from its one source ([`PackageFamily::open`]);
//! - **the checkpoint**: the pipeline's declaration and the condition rows a layout holds by
//!   default ([`PackageCheckpoint`]);
//! - **a rank's rules**: everything execution lays a request out, schedules it, prepares its
//!   conditions and decodes it by, for the blocks the rank places ([`Rules`]).
//!
//! The rules run in an instance of the module of their own, whose host reads the files of the
//! deployment's sources and nothing else ([`FileHost`]): no rule reads a weight or computes on a
//! device. Their calls are short and run one at a time.

use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex, OnceLock};

use nn::family::{
    ConditionBounds, Description, Family, LayoutCapacity, Model, RequestKind, VideoCheckpoint,
    VideoFamily, VideoModel, VideoPlacement, VisionTokens,
};
use nn::quantization::{Declaration, ModeloptManifest, Scheme};
use nn::{
    Checkpoint, Clip, ConditionPiece, ConditionShape, DType, EncoderLayout, LatentShape,
    MediaFormat, PatchFormat, PixelNorm, Sources, Splice, Step, VideoRequest, WeightLoader,
};
use proto::config::Quantization;
use proto::video::Layout;
use registry::{Budget, Instance, Module};
use serde::Serialize;
use serde::de::DeserializeOwned;
use service::lock;
use uniserve::video::{Component, Encoding, Phase, Pipeline, Precision, method};

use super::{refused, video};

/// The interface a video model's rules are registered under (`uniserve::video::Video`).
const VIDEO: &str = "Video";

/// The checkpoint ids the package reads the deployment's sources by: the checkpoint, the base
/// release it continues and the adapter directory.
const CHECKPOINT: u32 = 1;
const BASE: u32 = 2;
const ADAPTER: u32 = 3;

/// The family of the checkpoint at `checkpoint` when the deployment's module `package` registers
/// a video model for its architecture (`uniserve::register::video`); `None` otherwise, which
/// leaves the checkpoint to the families the engine holds.
///
/// The family's request side is the one request processing serves the architecture with
/// (`processing::FAMILIES`). One family value is made per module and architecture and lives as
/// long as the process.
///
/// # Errors
///
/// A module that does not build or whose `main` fails, a checkpoint that states no architecture,
/// or an architecture request processing serves no family of.
pub(crate) fn family(
    package: &proto::config::Package,
    checkpoint: &Path,
) -> nn::Result<Option<Family>> {
    static FAMILIES: OnceLock<Mutex<HashMap<(proto::config::Package, String), Family>>> =
        OnceLock::new();

    let module = super::module(package)?;
    let architecture = super::architecture(checkpoint)?;
    let instance = Instance::new(&module, FileHost::default(), Budget::MODEL).map_err(refused)?;
    if instance.table().resolve(VIDEO, &architecture).is_none() {
        return Ok(None);
    }

    let mut families = lock(FAMILIES.get_or_init(Mutex::default));
    let key = (package.clone(), architecture.clone());
    if let Some(family) = families.get(&key) {
        return Ok(Some(*family));
    }
    let claims = processing::Registry::new(processing::FAMILIES).map_err(refused)?;
    let request = claims.by_class(&architecture).ok_or_else(|| {
        refused(format!(
            "request processing serves no family of {architecture}, which the module registers"
        ))
    })?;
    let model: &'static PackageFamily = Box::leak(Box::new(PackageFamily {
        module,
        architecture,
        root: request.root,
    }));
    let family = Family {
        request,
        model: Model::Video(model),
    };
    families.insert(key, family);
    Ok(Some(family))
}

/// A video architecture of a deployment's module, as a family execution opens its checkpoints
/// through.
struct PackageFamily {
    module: Module,
    architecture: String,
    /// The root file its checkpoints declare their pipeline in.
    root: processing::RootFile,
}

impl VideoFamily for PackageFamily {
    /// The checkpoint the package composes `sources` to: each component the package names from
    /// the one source that holds it, at the directory the checkpoint's pipeline index declares,
    /// read in the precision the package gives it under the deployment's policy `quantization`.
    fn open(
        &self,
        sources: &Sources,
        quantization: &Quantization,
    ) -> nn::Result<(Checkpoint, Box<dyn VideoCheckpoint>)> {
        let mut roots = vec![sources.checkpoint.directory().to_path_buf()];
        roots.extend(
            sources
                .base
                .iter()
                .map(|base| base.directory().to_path_buf()),
        );
        roots.extend(
            sources
                .adapter
                .iter()
                .map(|adapter| adapter.directory().to_path_buf()),
        );
        let host = FileHost {
            sources: roots.into_iter().map(Root::directory).collect(),
        };
        let mut instance = Instance::new(&self.module, host, Budget::MODEL).map_err(refused)?;
        let base = sources.base.as_ref().map(|_| BASE);
        let adapter = sources
            .adapter
            .as_ref()
            .map(|_| if base.is_some() { ADAPTER } else { BASE });
        let components: Vec<Component> = instance
            .call(
                VIDEO,
                &self.architecture,
                method("compose"),
                &(CHECKPOINT, base, adapter, quantization),
            )
            .map_err(refused)?;

        let composed = compose(sources, self.root, &components)?;
        let declarations = declarations(&composed, &components)?;
        let adapter = sources.adapter.as_ref().map(|adapter| adapter.directory());
        let rules = Rules::new(&self.module, &self.architecture, &composed, adapter)?;
        let whole = rules.open(None, BTreeSet::new())?;
        let pipeline: Pipeline = rules.call(method("pipeline"), &(whole,))?;

        Ok((
            composed,
            Box::new(PackageCheckpoint {
                module: self.module.clone(),
                architecture: self.architecture.clone(),
                adapter: sources
                    .adapter
                    .as_ref()
                    .map(|adapter| adapter.directory().to_path_buf()),
                declarations,
                rules: Arc::new(rules),
                pipeline,
            }),
        ))
    }
}

/// The checkpoint `sources` compose to under `components`, as the pipeline index of the
/// checkpoint (read from its root file `root`) places each component.
///
/// # Errors
///
/// A component from a base the deployment does not state, a component the base holds that the
/// checkpoint holds too (it would be served half from files the composition does not name), an
/// adapter the deployment does not state or that does not fuse into its component, or a
/// component absent from its source.
fn compose(
    sources: &Sources,
    root: processing::RootFile,
    components: &[Component],
) -> nn::Result<Checkpoint> {
    let checkpoint = &sources.checkpoint;
    let index = nn::PipelineIndex::read(checkpoint, root)?;
    let refuse = |problem: String| nn::Error::Checkpoint {
        path: checkpoint.directory().to_path_buf(),
        problem,
    };

    let mut stages = BTreeMap::new();
    let mut directories = BTreeMap::new();
    for component in components {
        let name = component.name.as_str();
        let source = match component.base {
            false => checkpoint,
            true => {
                let base = sources.base.as_ref().ok_or_else(|| {
                    refuse(format!(
                        "the package takes `{name}` from the base release, and the deployment \
                         states none (`base`)"
                    ))
                })?;
                if index.place(name, checkpoint)?.directory().exists() {
                    return Err(refuse(format!(
                        "it holds `{name}`, which the package takes from the base release"
                    )));
                }
                base
            }
        };
        if component.weights {
            let mut stage = index.stage(name, source)?;
            // An adapter edits its component's tensors as they are read, and the fusion checks
            // every edit against the component's own tensors.
            if component.adapted {
                let adapter = sources.adapter.as_ref().ok_or_else(|| {
                    refuse(format!(
                        "the package fuses an adapter into `{name}`, and the deployment states \
                         none (`lora_path`)"
                    ))
                })?;
                stage = stage.attach(nn::Adapter::open(adapter, &nn::adapter::FastVideoLora)?)?;
            }
            stages.insert(name.to_owned(), stage);
        } else {
            directories.insert(name.to_owned(), index.directory(name, source)?);
        }
    }
    Checkpoint::compose(checkpoint.clone(), stages, directories)
}

/// How each weight-holding component of `checkpoint` reads its projections, by its name, as
/// `components` state their precision: the projections converted at load, or a packed export's
/// calibration read from its manifest. A component of the checkpoint's own representation is
/// absent.
///
/// # Errors
///
/// A conversion the library refuses, or a calibration whose manifest does not parse or states
/// two scales of one stored projection.
fn declarations(
    checkpoint: &Checkpoint,
    components: &[Component],
) -> nn::Result<BTreeMap<String, Declaration>> {
    let manifest = || -> nn::Result<ModeloptManifest> {
        let value =
            checkpoint
                .sidecar(ModeloptManifest::FILE)?
                .ok_or_else(|| nn::Error::Checkpoint {
                    path: checkpoint.root().to_path_buf(),
                    problem: format!("it holds no {}", ModeloptManifest::FILE),
                })?;
        ModeloptManifest::parse(&value)
    };

    let mut declared = BTreeMap::new();
    for component in components {
        let declaration = match &component.precision {
            Precision::Dense => continue,
            Precision::Converted(patterns) => Declaration::converted(
                patterns
                    .iter()
                    .map(|(pattern, encoding)| {
                        let scheme = match encoding {
                            Encoding::Fp8 => Scheme::DynamicFp8,
                            Encoding::Nvfp4 => Scheme::DynamicNvfp4,
                        };
                        (pattern.clone(), scheme)
                    })
                    .collect(),
            )?,
            Precision::Calibrated(listed) => {
                let stored: BTreeMap<&str, &str> = listed
                    .iter()
                    .map(|(path, module)| (path.as_str(), module.as_str()))
                    .collect();
                manifest()?
                    .declaration(|path| stored.get(path).map(|module| (*module).to_owned()))?
            }
        };
        declared.insert(component.name.clone(), declaration);
    }
    Ok(declared)
}

/// A checkpoint of a package's video architecture, read but not loaded: its pipeline, how each
/// component reads its projections, the adapter fused into it, and the rules every rank of it
/// opens its own of.
struct PackageCheckpoint {
    module: Module,
    architecture: String,
    /// The directory of the adapter fused into the checkpoint, whose statement of the student
    /// it is (its contract) the model reads.
    adapter: Option<PathBuf>,
    declarations: BTreeMap<String, Declaration>,
    rules: Arc<Rules>,
    pipeline: Pipeline,
}

impl VideoCheckpoint for PackageCheckpoint {
    fn pipeline(&self) -> Pipeline {
        self.pipeline.clone()
    }

    fn condition_rows(&self, stages: Option<&BTreeSet<String>>) -> nn::Result<u32> {
        let handle = self
            .rules
            .open(stages, unplaced_networks(&self.pipeline, stages))?;
        self.rules.call(method("condition_capacity"), &(handle,))
    }

    fn declarations(&self) -> BTreeMap<String, Declaration> {
        self.declarations.clone()
    }

    /// The rank's pipeline computed by the package's model, over the rules of the blocks the
    /// rank places.
    fn load(
        &self,
        checkpoint: &Checkpoint,
        loader: &mut WeightLoader<'_>,
        placement: &VideoPlacement,
    ) -> nn::Result<Arc<dyn VideoModel>> {
        let rules = Arc::new(RankRules::open(&self.rules, &self.pipeline, placement)?);
        // Blocks that serve no task (a whole pipeline of two networks) are refused here,
        // before any weight is read.
        rules.requests()?;

        video::load(
            &self.module,
            (&self.architecture, checkpoint, self.adapter.clone()),
            self.declarations.clone(),
            loader,
            rules,
            (placement.capacity, placement.denoiser, placement.tensor),
        )
    }
}

/// The package's rules in an instance of the module of their own, over the files of the composed
/// checkpoint (`checkpoint`, the host's first source).
pub(crate) struct Rules {
    instance: Mutex<Instance<FileHost>>,
    architecture: String,
    checkpoint: Root,
}

impl Rules {
    /// An instance of `module` over the files of the composed `checkpoint`, with the files of
    /// the directory of the adapter fused into it, `adapter`, in place of the checkpoint's own,
    /// as the rank's model reads them.
    fn new(
        module: &Module,
        architecture: &str,
        checkpoint: &Checkpoint,
        adapter: Option<&Path>,
    ) -> nn::Result<Self> {
        let components = checkpoint
            .components()
            .filter_map(|name| {
                let directory = checkpoint.component(name)?;
                Some((name.to_owned(), directory.to_path_buf()))
            })
            .collect();
        let checkpoint = Root {
            directory: checkpoint.root().to_path_buf(),
            components,
            adapter: adapter.map(Path::to_path_buf),
            hidden: BTreeSet::new(),
        };
        let host = FileHost {
            sources: vec![checkpoint.clone()],
        };
        Ok(Self {
            instance: Mutex::new(Instance::new(module, host, Budget::MODEL).map_err(refused)?),
            architecture: architecture.to_owned(),
            checkpoint,
        })
    }

    /// The handle of the rules of the checkpoint for a rank placing `stages`; `None` places the
    /// whole pipeline. The rules read the checkpoint as the rank's model reads it, without the
    /// components `hidden` (the networks the stages do not place).
    fn open(&self, stages: Option<&BTreeSet<String>>, hidden: BTreeSet<String>) -> nn::Result<u64> {
        let mut instance = lock(&self.instance);
        let presented = Root {
            hidden,
            ..self.checkpoint.clone()
        };
        let host = instance.host_mut();
        host.sources.push(presented);
        let checkpoint = u32::try_from(host.sources.len()).map_err(refused)?;

        let stages: Option<Vec<String>> = stages.map(|stages| stages.iter().cloned().collect());
        instance
            .call(
                VIDEO,
                &self.architecture,
                method("open"),
                &(checkpoint, stages),
            )
            .map_err(refused)
    }

    /// Calls the rules' method `method` on `arguments`.
    fn call<A: Serialize, R: DeserializeOwned>(&self, method: u32, arguments: &A) -> nn::Result<R> {
        lock(&self.instance)
            .call(VIDEO, &self.architecture, method, arguments)
            .map_err(refused)
    }
}

/// The networks of `pipeline` (the components of the blocks that denoise) that `stages` do not
/// place, when they place one; none when they place none or the whole pipeline.
fn unplaced_networks(pipeline: &Pipeline, stages: Option<&BTreeSet<String>>) -> BTreeSet<String> {
    let Some(stages) = stages else {
        return BTreeSet::new();
    };
    let networks: Vec<&uniserve::video::Block> = pipeline.serving(Phase::Denoise).collect();
    if !networks.iter().any(|block| stages.contains(&block.name)) {
        return BTreeSet::new();
    }
    networks
        .into_iter()
        .filter(|block| !stages.contains(&block.name))
        .flat_map(|block| block.components.iter().cloned())
        .collect()
}

/// The rules of the blocks one rank places: what its pipeline states of requests and of their
/// media, at the deployment's capacity, which of the pipeline's phases the rank serves and which
/// of the checkpoint's components it computes with.
pub(crate) struct RankRules {
    rules: Arc<Rules>,
    handle: u64,
    capacity: LayoutCapacity,
    /// The phases the rank's blocks serve; `None` when it places the whole pipeline.
    phases: Option<BTreeSet<Phase>>,
    /// Each component the rank's blocks compute with, with the phases of those blocks.
    components: BTreeMap<String, BTreeSet<Phase>>,
    /// The networks the rank's checkpoint does not present.
    unplaced: BTreeSet<String>,
}

impl RankRules {
    /// The rules of `placement`'s blocks, which `pipeline` declares.
    fn open(
        rules: &Arc<Rules>,
        pipeline: &Pipeline,
        placement: &VideoPlacement,
    ) -> nn::Result<Self> {
        let stages = placement.stages.as_ref();
        let placed = |block: &&uniserve::video::Block| {
            stages.is_none_or(|stages| stages.contains(&block.name))
        };
        let phases = stages.map(|_| {
            pipeline
                .blocks
                .iter()
                .filter(placed)
                .flat_map(|block| block.phases.iter().copied())
                .collect()
        });
        let mut components: BTreeMap<String, BTreeSet<Phase>> = BTreeMap::new();
        for block in pipeline.blocks.iter().filter(placed) {
            for component in &block.components {
                components
                    .entry(component.clone())
                    .or_default()
                    .extend(block.phases.iter().copied());
            }
        }
        let unplaced = unplaced_networks(pipeline, stages);
        for network in &unplaced {
            components.remove(network);
        }

        Ok(Self {
            rules: Arc::clone(rules),
            handle: rules.open(stages, unplaced.clone())?,
            capacity: placement.capacity,
            phases,
            components,
            unplaced,
        })
    }

    /// Each component of the checkpoint the rank's blocks compute with, with the phases of
    /// those blocks.
    pub(crate) fn components(&self) -> BTreeMap<String, BTreeSet<Phase>> {
        self.components.clone()
    }

    /// The networks of the checkpoint the rank's model is not presented: those of the blocks
    /// that denoise that the rank's stages do not place, when they place one.
    pub(crate) fn unplaced_networks(&self) -> &BTreeSet<String> {
        &self.unplaced
    }

    /// Whether the rank's blocks serve `phase`.
    pub(crate) fn serves(&self, phase: Phase) -> bool {
        self.phases
            .as_ref()
            .is_none_or(|phases| phases.contains(&phase))
    }

    /// Calls the rules' method `name` on the rank's handle and `arguments`.
    fn call<A: Serialize, R: DeserializeOwned>(&self, name: &str, arguments: A) -> nn::Result<R> {
        self.rules.call(method(name), &(self.handle, arguments))
    }

    /// Calls the rules' method `name` of no arguments.
    fn get<R: DeserializeOwned>(&self, name: &str) -> nn::Result<R> {
        self.rules.call(method(name), &(self.handle,))
    }

    /// An element type the rules state.
    fn dtype(&self, name: &str) -> nn::Result<DType> {
        let stated: uniserve::tensor::DType = self.get(name)?;
        super::host::dtype(uniserve::abi::dtype_code(stated)).map_err(refused)
    }

    pub(crate) fn text_width(&self) -> nn::Result<u32> {
        self.get("text_width")
    }

    pub(crate) fn conditioning_width(&self) -> nn::Result<Option<u32>> {
        self.get("conditioning_width")
    }

    pub(crate) fn sample_type(&self) -> nn::Result<DType> {
        self.dtype("sample_type")
    }

    pub(crate) fn raster_type(&self) -> nn::Result<DType> {
        self.dtype("raster_type")
    }

    pub(crate) fn waveform_type(&self) -> nn::Result<DType> {
        self.dtype("waveform_type")
    }

    pub(crate) fn audio_rate(&self) -> nn::Result<u32> {
        self.get("audio_rate")
    }

    pub(crate) fn frame_rate(&self) -> nn::Result<u32> {
        self.get("frame_rate")
    }

    pub(crate) fn decode_window(&self) -> nn::Result<u32> {
        self.get("decode_window")
    }

    /// The media format the rules state, its patch rows in the element type the package
    /// states for its vision tower.
    pub(crate) fn format(&self) -> nn::Result<MediaFormat> {
        let format: uniserve::video::MediaFormat = self.get("format")?;
        let patches = format.patches;
        Ok(MediaFormat {
            pixels: format.pixels,
            patches: PatchFormat {
                side: patches.side,
                temporal: patches.temporal,
                merge: patches.merge,
                channels: patches.channels,
                norm: patches.norm,
                dtype: super::host::dtype(uniserve::abi::dtype_code(patches.dtype))
                    .map_err(refused)?,
            },
            audio: format.audio,
        })
    }

    pub(crate) fn timeline(&self, seconds: f64) -> nn::Result<u32> {
        self.call("timeline", seconds)
    }

    pub(crate) fn timelines(&self, seconds: f64) -> nn::Result<Vec<u32>> {
        self.call("timelines", seconds)
    }

    pub(crate) fn video_units(&self, frames: u32) -> nn::Result<Vec<u32>> {
        self.call("video_units", frames)
    }

    pub(crate) fn resolutions(&self) -> nn::Result<Vec<(u32, u32)>> {
        self.get("resolutions")
    }

    pub(crate) fn requests(&self) -> nn::Result<Vec<RequestKind>> {
        self.get("requests")
    }

    pub(crate) fn capacity_unit(&self) -> nn::Result<u32> {
        self.get("capacity_unit")
    }

    pub(crate) fn condition_bounds(&self) -> nn::Result<ConditionBounds> {
        self.call("condition_bounds", self.capacity)
    }

    pub(crate) fn condition_rows(
        &self,
        conditions: &[ConditionShape],
        resolution: (u32, u32),
    ) -> nn::Result<u32> {
        self.call("condition_rows", (conditions, resolution, self.capacity))
    }

    pub(crate) fn largest_conditions(
        &self,
        resolution: (u32, u32),
        frames: u32,
        rows: u32,
    ) -> nn::Result<Vec<ConditionShape>> {
        self.call(
            "largest_conditions",
            (resolution, frames, rows, self.capacity),
        )
    }

    pub(crate) fn vision_tokens(&self) -> nn::Result<VisionTokens> {
        self.get("vision_tokens")
    }

    pub(crate) fn vision_grid(&self, width: u32, height: u32) -> nn::Result<[u32; 3]> {
        self.call("vision_grid", (width, height))
    }

    pub(crate) fn description(&self, sizes: &[(u32, u32)]) -> nn::Result<Description> {
        self.call("description", (sizes, self.capacity))
    }

    pub(crate) fn encoder_layout(
        &self,
        tokens: u32,
        images: &[[u32; 3]],
    ) -> nn::Result<EncoderLayout> {
        self.call("encoder_layout", (tokens, images))
    }

    pub(crate) fn layout(&self, request: &VideoRequest) -> nn::Result<Layout> {
        self.call("layout", (request, self.capacity))
    }

    pub(crate) fn schedule(&self, request: &VideoRequest) -> nn::Result<Vec<Step>> {
        self.call("schedule", request)
    }

    pub(crate) fn condition_pieces(
        &self,
        request: &VideoRequest,
    ) -> nn::Result<Vec<ConditionPiece>> {
        self.call("condition_pieces", (request, self.capacity))
    }

    /// The trajectory rows a clip's decode of `layout` reads, as a host table of U32 rows.
    pub(crate) fn latent_rows(&self, layout: &Layout) -> nn::Result<Option<nn::Tensor>> {
        let rows: Option<Vec<u32>> = self.call("latent_rows", layout)?;
        rows.map(|rows| {
            let count = rows.len();
            nn::Tensor::from_vec(rows, count, &nn::Device::Cpu).map_err(nn::Error::from)
        })
        .transpose()
    }

    pub(crate) fn clip_start(&self, clip: u32) -> nn::Result<u32> {
        self.call("clip_start", clip)
    }

    pub(crate) fn layout_of(&self, clip: Clip) -> nn::Result<Layout> {
        self.call("layout_of", clip)
    }

    pub(crate) fn pcm_window(&self, audio: &LatentShape) -> nn::Result<(u64, u32)> {
        self.call("pcm_window", audio)
    }

    pub(crate) fn pixel_norm(&self) -> nn::Result<PixelNorm> {
        self.get("pixel_norm")
    }

    pub(crate) fn splices(&self, frames: u32) -> nn::Result<Vec<Splice>> {
        self.call("splices", frames)
    }
}

/// One source an instance reads files of: its directory, and for a composed pipeline each
/// component's directory, wherever its source put it, and the directory of the adapter fused
/// into it, whose own files (its student's contract) it presents in place of the checkpoint's,
/// less the components it does not present.
#[derive(Clone, Debug, Default)]
struct Root {
    directory: PathBuf,
    components: BTreeMap<String, PathBuf>,
    adapter: Option<PathBuf>,
    hidden: BTreeSet<String>,
}

impl Root {
    /// The source at `directory`, whose components lie below it.
    fn directory(directory: PathBuf) -> Self {
        Self {
            directory,
            ..Self::default()
        }
    }

    /// The file `name` of the source: of a component's directory when its first directory names
    /// a component the source composes, of the adapter's directory when it holds the file, of
    /// the source's own directory otherwise.
    fn file(&self, name: &str) -> Result<Vec<u8>, String> {
        let path = Path::new(name);
        let inside = path
            .components()
            .all(|part| matches!(part, std::path::Component::Normal(_)));
        if !inside || name.starts_with('.') {
            return Err(format!("`{name}` is no file of the checkpoint's directory"));
        }
        let path = match name.split_once('/') {
            Some((component, _)) if self.hidden.contains(component) => {
                return Err(format!(
                    "reading {name}: the checkpoint presents no `{component}` to this rank"
                ));
            }
            Some((component, file)) if self.components.contains_key(component) => {
                self.components[component].join(file)
            }
            _ => match &self.adapter {
                Some(adapter) if adapter.join(name).is_file() => adapter.join(name),
                _ => self.directory.join(name),
            },
        };
        std::fs::read(&path).map_err(|error| format!("reading {name}: {error}"))
    }
}

/// The base's side of an instance that reads a video checkpoint's rules: the files of the
/// deployment's sources, by the checkpoint id the package names each by (the first source is
/// the checkpoint, [`CHECKPOINT`]). It holds no tensor and launches nothing.
#[derive(Default)]
pub(crate) struct FileHost {
    sources: Vec<Root>,
}

impl uniserve::host::Host for FileHost {
    fn checkpoint_file(&mut self, checkpoint: u32, name: &str) -> Result<Vec<u8>, String> {
        let source = (checkpoint as usize)
            .checked_sub(1)
            .and_then(|index| self.sources.get(index))
            .ok_or_else(|| format!("no source of the deployment is checkpoint {checkpoint}"))?;
        source.file(name)
    }
}

#[cfg(test)]
mod tests {
    use std::fs;

    use uniserve::host::Host as _;

    use super::*;

    /// A component of the package's composition.
    fn component(name: &str, weights: bool, base: bool) -> Component {
        Component {
            name: name.to_owned(),
            weights,
            base,
            adapted: false,
            precision: Precision::Dense,
        }
    }

    /// A pipeline directory at `root` whose index declares a diffusers `transformer` and a
    /// `scheduler` and a `vae`, holding the components `held`: a network's one-tensor shard set,
    /// a configuration directory's `config.json` naming the directory.
    fn pipeline(root: &Path, held: &[&str]) {
        let index = r#"{"_class_name": "VideoModularPipeline",
            "transformer": ["diffusers", "Transformer"],
            "scheduler": ["diffusers", "Scheduler"],
            "vae": ["diffusers", "Vae"]}"#;
        fs::write(root.join("modular_model_index.json"), index).unwrap();
        for name in held {
            let directory = root.join(name);
            fs::create_dir_all(&directory).unwrap();
            fs::write(
                directory.join("config.json"),
                format!(r#"{{"held": "{name}"}}"#),
            )
            .unwrap();
            if *name == "transformer" {
                // One F32 tensor of one element: the header's length, the header, the payload.
                let header = br#"{"w":{"dtype":"F32","shape":[1],"data_offsets":[0,4]}}"#;
                let mut shard = (header.len() as u64).to_le_bytes().to_vec();
                shard.extend_from_slice(header);
                shard.extend_from_slice(&1.0_f32.to_le_bytes());
                fs::write(directory.join("diffusion_pytorch_model.safetensors"), shard).unwrap();
            }
        }
    }

    /// The deployment's sources of a checkpoint at `checkpoint` and a base release at `base`.
    fn sources(checkpoint: &Path, base: Option<&Path>) -> Sources {
        Sources {
            checkpoint: nn::Source::Local(checkpoint.to_path_buf()),
            base: base.map(|base| nn::Source::Local(base.to_path_buf())),
            adapter: None,
        }
    }

    /// Each component is read from the source the package names: the export's network and
    /// schedulers, the base release's VAE; a file of a composed component is read from that
    /// source's directory of it.
    #[test]
    fn a_checkpoint_composes_each_component_from_its_source() {
        let (export, base) = (tempfile::tempdir().unwrap(), tempfile::tempdir().unwrap());
        pipeline(export.path(), &["transformer", "scheduler"]);
        pipeline(base.path(), &["transformer", "scheduler", "vae"]);

        let components = [
            component("transformer", true, false),
            component("scheduler", false, false),
            component("vae", false, true),
        ];
        let composed = compose(
            &sources(export.path(), Some(base.path())),
            processing::RootFile::ModularIndex,
            &components,
        )
        .unwrap();
        assert_eq!(
            composed.component("vae"),
            Some(base.path().join("vae").as_path())
        );
        assert_eq!(
            composed.component("transformer"),
            Some(export.path().join("transformer").as_path())
        );

        // An adapter's directory beside them, holding its own statement of the student.
        let adapter = tempfile::tempdir().unwrap();
        fs::write(export.path().join("student.json"), r#"{"from": "export"}"#).unwrap();
        fs::write(
            adapter.path().join("student.json"),
            r#"{"from": "adapter"}"#,
        )
        .unwrap();

        let mut host = FileHost {
            sources: vec![Root {
                directory: composed.root().to_path_buf(),
                components: composed
                    .components()
                    .filter_map(|name| Some((name.to_owned(), composed.component(name)?.into())))
                    .collect(),
                adapter: Some(adapter.path().to_path_buf()),
                hidden: BTreeSet::new(),
            }],
        };
        let vae = host.checkpoint_file(CHECKPOINT, "vae/config.json").unwrap();
        assert_eq!(vae, br#"{"held": "vae"}"#);
        assert!(host.checkpoint_file(CHECKPOINT, "../escape").is_err());
        assert!(host.checkpoint_file(BASE, "vae/config.json").is_err());

        // The adapter's own files stand for the checkpoint's.
        let student = host.checkpoint_file(CHECKPOINT, "student.json").unwrap();
        assert_eq!(student, br#"{"from": "adapter"}"#);
    }

    /// A component the package takes from the base release is refused when the checkpoint holds
    /// it too, or when the deployment states no base.
    #[test]
    fn a_component_comes_from_one_source() {
        let (export, base) = (tempfile::tempdir().unwrap(), tempfile::tempdir().unwrap());
        pipeline(export.path(), &["transformer", "scheduler", "vae"]);
        pipeline(base.path(), &["transformer", "scheduler", "vae"]);

        let components = [
            component("transformer", true, false),
            component("vae", false, true),
        ];
        let Err(both) = compose(
            &sources(export.path(), Some(base.path())),
            processing::RootFile::ModularIndex,
            &components,
        ) else {
            panic!("a component of two sources composed");
        };
        assert!(both.to_string().contains("`vae`"), "{both}");

        let Err(none) = compose(
            &sources(export.path(), None),
            processing::RootFile::ModularIndex,
            &components,
        ) else {
            panic!("a component of a base the deployment does not state composed");
        };
        assert!(none.to_string().contains("states none"), "{none}");
    }
}
