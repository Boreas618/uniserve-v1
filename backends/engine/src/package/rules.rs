//! A video model package's rules instance (`uniserve::video::Video`) and its file-only host:
//! everything execution lays a request out, schedules it, prepares its conditions and decodes
//! it by for the blocks a rank places.

use std::collections::{BTreeMap, BTreeSet};
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};

use nn::{Checkpoint, DType, PatchFormat, PixelNorm, Step};
use proto::video::{
    Clip, ConditionPiece, ConditionShape, EncoderLayout, LatentShape, Layout, Splice, VideoRequest,
};
use registry::{
    Access, Budget, Handle, Handles, Instance, InterfaceBackend, Module, ObjectEntry, Objects,
    reply,
};
use serde::Serialize;
use serde::de::DeserializeOwned;
use service::lock;
use uniserve::interface::Interface;
use uniserve::objects::CheckpointObject;
use uniserve::video::{Phase, Pipeline, method};

use super::refused;
use super::video_api::{
    ConditionBounds, Description, LayoutCapacity, MediaFormat, RequestKind, VideoPlacement,
    VisionTokens,
};

/// The interface a video model's rules are registered under (`uniserve::video::Video`).
pub(super) const VIDEO: &str = "Video";

/// The package's rules in an instance of the module of their own, over the files of the composed
/// checkpoint.
pub(super) struct Rules {
    instance: Mutex<Instance>,
    architecture: String,
    checkpoint: Root,
}

impl Rules {
    /// An instance of `module` over the files of the composed `checkpoint`, with the files of
    /// the directory of the adapter fused into it, `adapter`, in place of the checkpoint's own,
    /// as the rank's model reads them.
    pub(super) fn new(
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
        let (objects, _) = file_objects(vec![checkpoint.clone()]);
        Ok(Self {
            instance: Mutex::new(Instance::new(module, objects, Budget::MODEL).map_err(refused)?),
            architecture: architecture.to_owned(),
            checkpoint,
        })
    }

    /// The handle of the rules of the checkpoint for a rank placing `stages`; `None` places the
    /// whole pipeline. The rules read the checkpoint as the rank's model reads it, without the
    /// components `hidden` (the networks the stages do not place).
    pub(super) fn open(
        &self,
        stages: Option<&BTreeSet<String>>,
        hidden: BTreeSet<String>,
    ) -> nn::Result<u64> {
        let mut instance = lock(&self.instance);
        let presented = Root {
            hidden,
            ..self.checkpoint.clone()
        };
        let checkpoint = instance.objects_mut().adopt_payload(
            <dyn CheckpointObject as Interface>::NAME,
            presented,
            Access::Read,
        );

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
    pub(super) fn call<A: Serialize, R: DeserializeOwned>(
        &self,
        method: u32,
        arguments: &A,
    ) -> nn::Result<R> {
        lock(&self.instance)
            .call(VIDEO, &self.architecture, method, arguments)
            .map_err(refused)
    }
}

/// The networks of `pipeline` (the components of the blocks that denoise) that `stages` do not
/// place, when they place one; none when they place none or the whole pipeline.
pub(super) fn unplaced_networks(
    pipeline: &Pipeline,
    stages: Option<&BTreeSet<String>>,
) -> BTreeSet<String> {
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
    pub(super) fn open(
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

    /// The checkpoint files this rank's model reads, hiding the denoising networks its stages
    /// do not place.
    pub(crate) fn files(&self, checkpoint: &Checkpoint) -> super::host::Files {
        super::host::Files::of(checkpoint).without(self.unplaced.iter().map(String::as_str))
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
pub(super) struct Root {
    pub(super) directory: PathBuf,
    pub(super) components: BTreeMap<String, PathBuf>,
    pub(super) adapter: Option<PathBuf>,
    pub(super) hidden: BTreeSet<String>,
}

impl Root {
    /// The source at `directory`, whose components lie below it.
    pub(super) fn directory(directory: PathBuf) -> Self {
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

/// Native `Checkpoint` backend reading only files of adopted [`Root`] handles.
pub(crate) struct FileBackend;

impl InterfaceBackend for FileBackend {
    fn interface(&self) -> &'static str {
        <dyn CheckpointObject as Interface>::NAME
    }

    fn access(&self, method: u32) -> Access {
        <dyn CheckpointObject as Interface>::ACCESS
            .get(method as usize)
            .copied()
            .unwrap_or(Access::Read)
    }

    fn call(
        &mut self,
        handles: &mut Handles<ObjectEntry>,
        handle: Handle,
        method: u32,
        input: &[u8],
    ) -> uniserve::Result<Vec<u8>> {
        match method {
            // file(&self, name: &str) -> Result<Vec<u8>>
            0 => {
                let (name,): (String,) = uniserve::abi::decode(input)?;
                let root = handles
                    .check(handle, self.interface(), Access::Read)
                    .ok()
                    .and_then(ObjectEntry::downcast_ref::<Root>)
                    .ok_or_else(|| {
                        uniserve::Error::new(format!(
                            "no source of the deployment is checkpoint {handle}"
                        ))
                    })?;
                reply(root.file(&name))
            }
            // quantization(&self) -> Quantization
            6 => registry::ok_reply(&uniserve::options::Quantization::default()),
            other => Err(uniserve::interface::unknown(self.interface(), other)),
        }
    }
}

/// Builds an [`Objects`] table with [`FileBackend`] and adopts each source root in order,
/// returning their read-only `"Checkpoint"` handles.
pub(super) fn file_objects(sources: Vec<Root>) -> (Objects, Vec<Handle>) {
    let mut objects = Objects::new();
    objects.register_backend(FileBackend);
    let handles = sources
        .into_iter()
        .map(|root| {
            objects.adopt_payload(
                <dyn CheckpointObject as Interface>::NAME,
                root,
                Access::Read,
            )
        })
        .collect();
    (objects, handles)
}
