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
use std::path::Path;
use std::sync::{Arc, Mutex, OnceLock, Weak};

use nn::quantization::{Declaration, ModeloptManifest, Scheme};
use nn::{Checkpoint, Sources, WeightLoader};
use proto::config::Quantization;
use registry::{Budget, Instance, Module};
use service::lock;
use uniserve::video::{Component, Encoding, Pipeline, Precision, method};

use super::rules::{RankRules, Root, Rules, VIDEO, file_objects, unplaced_networks};
use super::video_api::{VideoCheckpoint, VideoFamily, VideoModel, VideoPlacement};
use super::{refused, video};

/// Weak-referenced cache of opened video package families keyed by `(builtins, package,
/// architecture)`: the built-in packages and the deployment's package of a generation, and the
/// checkpoint's architecture.
type FamilyCache =
    Mutex<HashMap<(proto::config::Package, proto::config::Package, String), Weak<PackageFamily>>>;

/// Looks up a live `Arc<T>` in a weak-referenced cache, pruning dropped entries before inserting
/// a newly constructed value on miss.
fn get_or_insert_weak<K, T>(
    cache: &mut HashMap<K, Weak<T>>,
    key: K,
    build: impl FnOnce() -> T,
) -> Arc<T>
where
    K: Eq + std::hash::Hash,
{
    if let Some(live) = cache.get(&key).and_then(Weak::upgrade) {
        return live;
    }
    // Reclaim entries whose generations have already dropped so repeated reloads never grow the
    // table unboundedly.
    cache.retain(|_, weak| weak.strong_count() > 0);
    let value = Arc::new(build());
    cache.insert(key, Arc::downgrade(&value));
    value
}

/// The family of the checkpoint at `checkpoint` when the deployment's module `package` registers
/// a video model for its architecture (`uniserve::register::video`); `None` otherwise, which
/// leaves the checkpoint to the families the engine holds. Its ranks' models are opened over
/// `builtins`, the built-in packages of the same generation as `package`.
///
/// The family's request side is the one request processing serves the architecture with
/// (`processing::FAMILIES`). One reference-counted family is shared while any generation or rank
/// holds it, and reclaimed automatically once all references drop.
///
/// # Errors
///
/// A module that does not build or whose `main` fails, a checkpoint that states no architecture,
/// or an architecture request processing serves no family of.
pub(crate) fn family(
    builtins: &proto::config::Package,
    package: &proto::config::Package,
    checkpoint: &Path,
) -> nn::Result<Option<(processing::Family, Arc<dyn VideoFamily>)>> {
    static FAMILIES: OnceLock<FamilyCache> = OnceLock::new();

    let module = super::module(package)?;
    let architecture = super::architecture(checkpoint)?;
    if module
        .registrations(Budget::MODEL)
        .map_err(refused)?
        .resolve(VIDEO, &architecture)
        .is_none()
    {
        return Ok(None);
    }

    let claims = processing::Registry::new([processing::minimax_h3::FAMILY]).map_err(refused)?;
    let request = claims.by_class(&architecture).ok_or_else(|| {
        refused(format!(
            "request processing serves no family of {architecture}, which the module registers"
        ))
    })?;

    // The built-in packages' module builds here, so a family whose ranks cannot open their
    // model over it fails its resolution rather than a rank's load.
    super::module(builtins)?;

    let mut families = lock(FAMILIES.get_or_init(Mutex::default));
    let key = (builtins.clone(), package.clone(), architecture.clone());
    let model = get_or_insert_weak(&mut families, key, || PackageFamily {
        builtins: builtins.clone(),
        package: package.clone(),
        module,
        architecture,
        root: request.root,
    });
    Ok(Some((request, model)))
}

/// A video architecture of a deployment's module, as a family execution opens its checkpoints
/// through.
struct PackageFamily {
    /// The built-in packages of the generation the family serves, whose module every rank's
    /// model registry layers `module` over.
    builtins: proto::config::Package,
    package: proto::config::Package,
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
        let (objects, handles) = file_objects(roots.into_iter().map(Root::directory).collect());
        let mut instance = Instance::new(&self.module, objects, Budget::MODEL).map_err(refused)?;
        let checkpoint_handle = handles[0];
        let base = sources.base.as_ref().map(|_| handles[1]);
        let adapter = sources.adapter.as_ref().map(|_| {
            if base.is_some() {
                handles[2]
            } else {
                handles[1]
            }
        });
        let components: Vec<Component> = instance
            .call(
                VIDEO,
                &self.architecture,
                method("compose"),
                &(checkpoint_handle, base, adapter, quantization),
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
                builtins: self.builtins.clone(),
                package: self.package.clone(),
                module: self.module.clone(),
                architecture: self.architecture.clone(),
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
    /// The built-in packages of the generation the checkpoint is opened for.
    builtins: proto::config::Package,
    package: proto::config::Package,
    module: Module,
    architecture: String,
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

        let builtins = super::module(&self.builtins)?;
        video::load(
            (&builtins, &self.module),
            (&self.architecture, checkpoint),
            self.declarations.clone(),
            loader,
            rules,
            (placement.capacity, placement.denoiser, placement.tensor),
            &crate::probes::module_functions(&self.builtins, Some(&self.package)),
        )
    }
}

#[cfg(test)]
mod tests {
    use std::fs;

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

        let (mut objects, handles) = file_objects(vec![Root {
            directory: composed.root().to_path_buf(),
            components: composed
                .components()
                .filter_map(|name| Some((name.to_owned(), composed.component(name)?.into())))
                .collect(),
            adapter: Some(adapter.path().to_path_buf()),
            hidden: BTreeSet::new(),
        }]);
        let read_file = |objects: &mut registry::Objects, handle: u32, name: &str| {
            let input = uniserve::abi::encode(&(name,)).unwrap();
            let reply = objects
                .dispatch_object(handle, "Checkpoint", 0, &input)
                .ok()?
                .ok()?;
            let (_, payload) = reply.split_first()?;
            uniserve::abi::decode::<Vec<u8>>(payload).ok()
        };
        let vae = read_file(&mut objects, handles[0], "vae/config.json").unwrap();
        assert_eq!(vae, br#"{"held": "vae"}"#);
        assert!(read_file(&mut objects, handles[0], "../escape").is_none());
        assert!(
            objects
                .dispatch_object(
                    99,
                    "Checkpoint",
                    0,
                    &uniserve::abi::encode(&("vae/config.json",)).unwrap()
                )
                .is_err()
        );

        // The adapter's own files stand for the checkpoint's.
        let student = read_file(&mut objects, handles[0], "student.json").unwrap();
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

    #[test]
    fn weak_family_cache_shares_live_entries_and_prunes_dropped_ones() {
        let mut cache: HashMap<&str, Weak<u64>> = HashMap::new();
        let first = get_or_insert_weak(&mut cache, "gen1", || 1);
        let reused = get_or_insert_weak(&mut cache, "gen1", || 99);
        assert!(Arc::ptr_eq(&first, &reused));
        assert_eq!(*reused, 1);

        drop(first);
        drop(reused);

        // Inserting a subsequent generation prunes the dead `gen1` entry.
        let second = get_or_insert_weak(&mut cache, "gen2", || 2);
        assert_eq!(cache.len(), 1);
        assert!(!cache.contains_key("gen1"));
        assert!(cache.contains_key("gen2"));
        drop(second);
    }
}
