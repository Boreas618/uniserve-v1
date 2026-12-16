//! What the device cases share: the kernels a generation holds, the built-in kernels with the
//! modules a profile run names compiled through the tree's compile environment into a cache of
//! the build directory, as an engine's start compiles them (`engine::modules::kernels`), and
//! device tensors with stated values.
//!
//! The device is GPU 0 of the process (`CUDA_VISIBLE_DEVICES`' first). [`Kernels::open`] makes
//! the built-in kernels the process's base keyed for that device, so it comes before the profile
//! run whose keys a generation is made of.
//!
//! Loading a module, allocating device memory and copying through page-locked host memory are
//! background work: a case runs on a thread `platform::background::run` started and lends that
//! thread's [`Background`] to the helpers here.

use std::collections::BTreeSet;
use std::path::Path;
use std::sync::Arc;

use builder::{Jobs, Key, Target};
use ops::Generation;
use platform::{Background, DeviceAllocation, DeviceId, Stream};
use tensor::{DType, Tensor};

pub(crate) const DEVICE: DeviceId = DeviceId(0);

/// A failure of the bench itself: a missing device, a module that does not compile or load. It
/// is `Send` so that a case's body can return it from the thread that holds its capability.
pub(crate) type TestResult<T = ()> = Result<T, Box<dyn std::error::Error + Send + Sync>>;

/// The packages the device cases compute with: the tree's built-in kernels, one instance the
/// process shares, entered by every case's forward (`ops::packages::enter`).
pub(crate) fn packages() -> Arc<dyn ops::Packages> {
    static TREE: std::sync::OnceLock<Arc<dyn ops::Packages>> = std::sync::OnceLock::new();
    Arc::clone(TREE.get_or_init(|| {
        let builtins = registry::tree_builtins().expect("the tree's built-in packages build");
        engine::packages(builtins, None).expect("the built-in packages instantiate")
    }))
}

/// The compile jobs of the device's modules.
pub(crate) struct Kernels {
    jobs: Jobs,
    device: platform::Device,
    _scope: ops::ScopeGuard,
}

impl Kernels {
    /// The compile jobs of [`DEVICE`], over a cache of the build directory, with the built-in
    /// kernels made the process's base keyed for the device: every profile run after this names
    /// the modules the device compiles.
    pub(crate) fn open() -> TestResult<Self> {
        let target = Target::arch(DEVICE.compute_capability()?)?.with_device_limits(
            DEVICE.warp_size()?,
            DEVICE.max_shared_memory_per_block_optin()?,
        );
        let name = DEVICE.name()?;
        let tree = Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
        let scratch = Path::new(env!("CARGO_TARGET_TMPDIR")).join("engine-device");
        let cache = builder::Cache::new(Vec::new(), scratch.join("modules"))?;
        let jobs = Jobs::new(
            cache,
            builder::Environment::of(Some(&tree)),
            &proto::config::BuilderConfig {
                max_jobs: proto::config::positive(8),
                ..proto::config::BuilderConfig::default()
            },
            scratch.join("slots"),
            scratch.join("pins"),
            target,
            name,
        )?;
        let base_generation = engine::modules::meta_generation(0);
        let base_sources = Arc::clone(base_generation.sources());
        let scope = ops::SourceScope::with_build_and_sources(
            Some(Arc::new(jobs.build().clone())),
            Some(base_sources),
        );
        let _scope = scope.enter();
        Ok(Self {
            jobs,
            device: platform::Device::new(DEVICE)?,
            _scope,
        })
    }

    /// Generation `number` holding every module the launch entries `keys` name, compiled when
    /// the cache lacks it and newly loaded: two generations of the same keys hold distinct images
    /// of one implementation.
    pub(crate) fn generation(
        &mut self,
        background: &Background,
        number: u64,
        keys: &BTreeSet<ops::LaunchRecord>,
    ) -> TestResult<Arc<Generation>> {
        // A launch entry is the path the call resolved to, its kernel's identity and the key of
        // every module its launch reached (`ops::call`).
        let mut wanted: BTreeSet<Key> = BTreeSet::new();
        for record in keys {
            wanted.extend(record.key.module_keys.iter().cloned());
        }
        let requests = wanted
            .iter()
            .map(|key| {
                ops::compute::request(key)
                    .ok_or_else(|| format!("module {key} was named by no profile run of this test"))
            })
            .collect::<Result<Vec<_>, _>>()?;
        let directories = self.jobs.ensure(&requests)?;

        let mut modules = Vec::with_capacity(wanted.len());
        for (key, directory) in wanted.into_iter().zip(directories) {
            let image = ops::compute::load(background, &self.device, &directory)?;
            modules.push((key, Arc::new(image)));
        }
        // The engine's generation serves the kernel sources of the packages the process built,
        // which a package's kernel names its files from.
        Ok(Arc::new(
            engine::modules::generation(number).with_modules(modules),
        ))
    }
}

/// Device memory holding `values` as FP32, and the retained tensor of `dims` over it. The
/// allocation is the tensor's storage: the caller keeps it for as long as the tensor is used.
pub(crate) fn weight(
    background: &Background,
    stream: &Stream,
    values: &[f32],
    dims: &[usize],
) -> TestResult<(std::sync::Arc<DeviceAllocation>, Tensor)> {
    let bytes: Vec<u8> = values
        .iter()
        .flat_map(|value| value.to_ne_bytes())
        .collect();
    let allocation =
        std::sync::Arc::new(DeviceAllocation::linear(background, DEVICE, bytes.len())?);

    // The destination is the allocation just made for exactly these bytes.
    platform::copy_from_host(background, &allocation.lease(), &bytes, stream)?.wait()?;

    let tensor = ops::retained(
        &allocation.lease(),
        dims,
        DType::F32,
        &ops::cuda(DEVICE.0 as usize),
    )?;
    Ok((allocation, tensor))
}
