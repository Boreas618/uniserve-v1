//! What the device checks of the built-in kernels share: a launching context on GPU 0 whose
//! generation holds the built-in registry and every module a check reached, compiled through the
//! tree's compile environment into a cache of the build directory.
//!
//! A check runs its forward on device tensors ([`Bench::run`]); a module the generation lacks is
//! compiled, loaded and the forward run again, as the base compiles what a profile run names
//! before it serves. Each run allocates its tensors past those of the runs before it, in device
//! memory the bench keeps, so what one run returns stays valid while later runs read it. A host
//! without a CUDA device skips every check, naming the reason.

// The helpers below unwrap, as tests do (`clippy.toml`).
#![cfg(test)]
#![allow(dead_code)]

pub(crate) mod operands;

use std::collections::HashMap;
use std::path::Path;
use std::sync::Arc;

use compile::{Build, Cache, Jobs, Key, Target};
use ops::{Context, Generation, Image, Registry};
use platform::{DeviceAllocation, DeviceId, DevicePtr, DeviceRange, Stream};
use proto::config::{CompileConfig, positive};

/// The bytes of one chunk of device memory the runs allocate their tensors in.
const CHUNK: usize = 2 << 30;

/// The bytes every run is given at least: a run starts a fresh chunk when less is left of the
/// current one.
const REGION: usize = 1 << 30;

/// The alignment a run's region starts at.
const ALIGNMENT: usize = 1 << 20;

pub(crate) struct Bench {
    device: platform::Device,
    stream: Stream,
    jobs: Jobs,
    registry: Arc<Registry>,
    build: Arc<Build>,
    modules: HashMap<Key, Arc<Image>>,
    /// The device memory of the tensors the bench uploaded and of the runs' chunks, alive while the
    /// bench is.
    held: Vec<DeviceAllocation>,
    /// The chunk the next run allocates in and the bytes of it earlier runs took: a run's region
    /// starts past them, so a tensor a run returned is never reused by a later run.
    chunk: Option<(DeviceRange, usize)>,
}

/// The bytes of a contiguous CPU tensor.
fn bytes(host: &nn::Tensor) -> Vec<u8> {
    let mut bytes = Vec::new();
    host.write_bytes(&mut bytes).unwrap();
    bytes
}

impl Bench {
    /// The bench on GPU 0, or `None` (with the reason printed) on a host without one.
    pub(crate) fn open() -> Option<Self> {
        let id = DeviceId(0);
        let device = match platform::Device::new(id) {
            Ok(device) => device,
            Err(error) => {
                eprintln!("skipped: no CUDA device ({error})");
                return None;
            }
        };
        let target = Target::arch(id.compute_capability().unwrap()).unwrap();
        let name = id.name().unwrap();

        let tree = Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
        let scratch = Path::new(env!("CARGO_TARGET_TMPDIR")).join("kernels");
        let cache = Cache::new(Vec::new(), scratch.join("modules")).unwrap();
        let jobs = Jobs::new(
            cache,
            Some(&tree),
            &CompileConfig {
                max_jobs: positive(8),
                ..CompileConfig::default()
            },
            scratch.join("slots"),
            scratch.join("pins"),
            target,
            name,
        )
        .unwrap();
        let build = Arc::new(jobs.build().clone());

        let mut registry = Registry::new();
        kernels::register(&mut registry);
        Some(Self {
            stream: Stream::new(id).unwrap(),
            device,
            jobs,
            registry: Arc::new(registry),
            build,
            modules: HashMap::new(),
            held: Vec::new(),
            chunk: None,
        })
    }

    /// `host` copied to device memory the bench keeps, as a tensor of its shape and element type
    /// on the bench's device.
    pub(crate) fn upload(&mut self, host: &nn::Tensor) -> nn::Tensor {
        let host = host.contiguous().unwrap();
        let bytes = bytes(&host);
        let allocation = DeviceAllocation::linear(DeviceId(0), bytes.len().max(1)).unwrap();
        // SAFETY: the destination is the allocation just made for these bytes, the source this
        // vector, and the stream is waited for before the vector goes.
        unsafe {
            platform::memcpy_async(
                allocation.address(),
                bytes.as_ptr() as u64,
                bytes.len(),
                &self.stream,
            )
            .unwrap();
        }
        self.stream.synchronize().unwrap();
        let tensor = ops::retained(
            allocation.address(),
            host.dims(),
            host.dtype(),
            &ops::cuda(0),
        )
        .unwrap();
        self.held.push(allocation);
        tensor
    }

    /// `device`'s values copied back to the CPU, once the bench's stream has passed what wrote
    /// them.
    pub(crate) fn download(&self, device: &nn::Tensor) -> nn::Tensor {
        let operand = ops::operand(device).unwrap();
        let length = operand.byte_len().unwrap() as usize;
        let mut bytes = vec![0_u8; length];
        // SAFETY: the source is the tensor's own bytes, which its storage keeps, and the
        // destination this vector, which outlives the synchronization below.
        unsafe {
            platform::memcpy_async(
                bytes.as_mut_ptr() as u64,
                operand.ptr.address(),
                length,
                &self.stream,
            )
            .unwrap();
        }
        self.stream.synchronize().unwrap();
        nn::Tensor::from_raw_buffer(&bytes, device.dtype(), device.dims(), &nn::Device::Cpu)
            .unwrap()
    }

    /// The region of the next run: the rest of the current chunk past the earlier runs' tensors,
    /// or a fresh chunk when less than [`REGION`] bytes are left.
    fn region(&mut self) -> DeviceRange {
        let (chunk, taken) = match self.chunk {
            Some((chunk, taken)) if chunk.bytes() - taken >= REGION => (chunk, taken),
            _ => {
                let allocation = DeviceAllocation::linear(DeviceId(0), CHUNK).unwrap();
                let chunk = DeviceRange::new(DevicePtr::from_address(allocation.address()), CHUNK);
                self.held.push(allocation);
                (chunk, 0)
            }
        };
        self.chunk = Some((chunk, taken));
        DeviceRange::new(
            DevicePtr::from_address(chunk.ptr().address() + taken as u64),
            chunk.bytes() - taken,
        )
    }

    /// Marks the `peak` bytes a run took of its region as taken.
    fn take(&mut self, peak: u64) {
        if let Some((_, taken)) = self.chunk.as_mut() {
            *taken += (peak as usize).next_multiple_of(ALIGNMENT);
        }
    }

    /// The launching context of the bench's generation over `region`.
    fn context(&self, region: DeviceRange) -> Context {
        let generation = Generation::new(1)
            .with_registry(Arc::clone(&self.registry))
            .with_build(Arc::clone(&self.build))
            .with_modules(
                self.modules
                    .iter()
                    .map(|(key, image)| (key.clone(), Arc::clone(image))),
            );
        Context::new(0, self.stream.clone(), Arc::new(generation), region)
    }

    /// Runs `forward` under a launching context of the bench, compiling and loading each module it
    /// reaches that the generation lacks first. The returned tensors stay valid while the bench
    /// lives.
    ///
    /// The forward first runs under a meta context of the bench's generation, which names the
    /// modules its calls reach without launching anything, and those the bench lacks are compiled
    /// at once by the compile jobs; a module only a launching forward reaches is compiled when the
    /// forward meets its absence.
    pub(crate) fn run<T>(&mut self, forward: impl Fn() -> nn::Result<T>) -> T {
        let region = self.region();
        let (value, peak) = self.run_in(region, &forward);
        self.take(peak);
        value
    }

    /// [`Bench::run`] over `region`, which a failed attempt's retry reuses: what the forward
    /// returned and the bytes of the region it reached.
    fn run_in<T>(&mut self, region: DeviceRange, forward: &impl Fn() -> nn::Result<T>) -> (T, u64) {
        self.prepare(forward);
        loop {
            let context = self.context(region);

            let result = {
                let _guard = context.enter();
                let result = forward();
                self.stream.synchronize().unwrap();
                result
            };
            match result {
                Ok(value) => return (value, context.peak()),
                Err(error) => {
                    let Some(key) = missing(&error) else {
                        panic!("the forward failed: {error}");
                    };
                    let request = ops::compute::request(&key).expect("a missing key was computed");
                    let directory = self.jobs.ensure(&[request]).unwrap().remove(0);
                    let image = ops::compute::load(&self.device, &directory).unwrap();
                    self.modules.insert(key, Arc::new(image));
                }
            }
        }
    }
}

impl Bench {
    /// Runs `forward` captured into a graph, as the engine's worker captures a bucket, and
    /// replays the graph once: what the replay wrote is what the returned tensors hold.
    ///
    /// The forward first runs launching, past the earlier runs' tensors, which compiles and loads
    /// its modules; the rest of the chunk from there is then filled with `0xff` bytes (a NaN of
    /// every floating type), so a value the replay does not write reads as one, and the forward
    /// runs again under a relaxed capture of the bench's stream, its tensors at the addresses of
    /// the first run.
    pub(crate) fn run_captured<T>(&mut self, forward: impl Fn() -> nn::Result<T>) -> T {
        let region = self.region();
        let (first, peak) = self.run_in(region, &forward);
        drop(first);

        let context = self.context(region);
        // SAFETY: the region is the rest of one of the bench's chunks, alive while the bench is.
        unsafe {
            platform::memset_d8(region.ptr().address(), 0xff, region.bytes(), &self.stream)
                .unwrap();
        }
        self.stream.synchronize().unwrap();

        let capture =
            platform::Capture::begin(&self.stream, platform::CaptureMode::Relaxed).unwrap();
        let value = {
            let _guard = context.enter();
            forward()
        };
        let graph = capture.end().unwrap();
        let value = value.unwrap_or_else(|error| panic!("the captured forward failed: {error}"));
        graph.instantiate().unwrap().launch(&self.stream).unwrap();
        self.stream.synchronize().unwrap();
        self.take(peak.max(context.peak()));
        value
    }

    /// Compiles and loads every module `forward` names under a meta context that the bench lacks.
    fn prepare<T>(&mut self, forward: &impl Fn() -> nn::Result<T>) {
        let context = Context::meta(None);
        context.set_kernels(Arc::new(
            Generation::new(1)
                .with_registry(Arc::clone(&self.registry))
                .with_build(Arc::clone(&self.build)),
        ));
        context.record_launches();
        {
            let _guard = context.enter();
            // A forward that fails under the meta context named the modules it reached before.
            let _ = forward();
        }

        let mut keys: Vec<Key> = Vec::new();
        for (_, entry, ..) in context.take_launches() {
            // An entry of a registered kernel: its path, its identity, then its modules' keys.
            for key in entry
                .split(' ')
                .skip(2)
                .filter_map(|key| Key::parse(key).ok())
            {
                if !self.modules.contains_key(&key) && !keys.contains(&key) {
                    keys.push(key);
                }
            }
        }
        let requests: Vec<_> = keys.iter().filter_map(ops::compute::request).collect();
        let directories = self.jobs.ensure(&requests).unwrap();
        for (request, directory) in requests.iter().zip(directories) {
            let image = ops::compute::load(&self.device, &directory).unwrap();
            self.modules.insert(request.key.clone(), Arc::new(image));
        }
    }
}

/// The key of the module whose absence failed `error`, if one did.
fn missing(error: &(dyn std::error::Error + 'static)) -> Option<Key> {
    let mut current = Some(error);
    while let Some(error) = current {
        if let Some(ops::Error::MissingModule { key, .. }) = error.downcast_ref::<ops::Error>() {
            return Key::parse(key).ok();
        }
        current = error.source();
    }
    // A layer that reports a kernel's failure by its text: the key follows "no module".
    let text = error.to_string();
    let start = text.find("no module ")? + "no module ".len();
    Key::parse(text.get(start..start + 64)?).ok()
}

/// The largest absolute difference between two tensors of one shape, in FP32.
pub(crate) fn max_difference(left: &nn::Tensor, right: &nn::Tensor) -> f32 {
    let left = left
        .to_device(&nn::Device::Cpu)
        .unwrap()
        .to_dtype(nn::DType::F32)
        .unwrap()
        .flatten_all()
        .unwrap();
    let right = right
        .to_device(&nn::Device::Cpu)
        .unwrap()
        .to_dtype(nn::DType::F32)
        .unwrap()
        .flatten_all()
        .unwrap();
    let left = left.to_vec1::<f32>().unwrap();
    let right = right.to_vec1::<f32>().unwrap();
    assert_eq!(left.len(), right.len());
    left.iter()
        .zip(&right)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0, f32::max)
}
