//! What a kernel computes with: its source compiled through the cache ([`module`]) and launched
//! ([`launch`]).
//!
//! A kernel's `launch` names the source it launches and the constants one call compiles it with;
//! the backend is resolved by the context installed on the thread:
//!
//! - under a **meta context** nothing is compiled or launched: `module` computes the call's key
//!   ([`compile::Key`]), which the call's entry of a launch table names ([`crate::call`]), and
//!   `launch` issues nothing. A forward run on the meta backend once per bucket therefore names
//!   every module the deployment needs, and [`request`] returns what each key is compiled from,
//!   which the base compiles while it prepares;
//! - under a **launching context** `module` finds the key among the modules the context's
//!   generation loaded. A key it lacks is an error, never a compilation: a forward executes only
//!   while preparing, so a runner that captures never meets one, and a runner that executes every
//!   step meets one only when its profile run did not state it.

use std::collections::HashMap;
use std::ffi::c_void;
use std::sync::{Arc, LazyLock, Mutex, PoisonError};

use compile::Key;
pub use compile::{Constant, File, Source, Value};
use platform::DevicePtr;

use crate::context;
use crate::kernel::{Arguments, Image, LaunchGrid, NativeCall};
use crate::operand::Operand;
use crate::{Error, Result};

/// A kernel's source compiled for the context's device with one set of constants: its key and,
/// under a launching context, the loaded module.
#[derive(Clone, Debug)]
pub struct Module {
    key: Key,
    image: Option<Arc<Image>>,
}

impl Module {
    /// The key the module is stored under.
    pub fn key(&self) -> &Key {
        &self.key
    }

    /// The compile-time definition `name` of the loaded module, as a non-negative integer: what
    /// a launch reads of the module it launches (the tile a grid is counted in). A meta context's
    /// module has none, so a launch that reads one is computed from the constants instead.
    ///
    /// # Errors
    ///
    /// [`Error::Metadata`] for a module that states no such definition, or one that is not loaded.
    pub fn definition(&self, name: &str) -> Result<u64> {
        let image = self
            .image
            .as_ref()
            .ok_or_else(|| Error::Metadata(format!("module {} is not loaded", self.key)))?;
        image.cubin("definition")?.integer(name)
    }
}

/// The C entry every native module exports: `int32_t uniserve_launch(const <call>* call, void*
/// stream)`, its call structure being the kernel's own.
pub const LAUNCH_ENTRY: &str = "uniserve_launch";

/// The C entry a native module that reads files published beside its library exports:
/// `int32_t uniserve_load(LoadCall* call, void* stream)`, called once when the module is loaded
/// with the directory of its files.
pub const LOAD_ENTRY: &str = "uniserve_load";

/// A compiled module read from disk on the host, ready to load into a CUDA context with
/// [`load_staged`].
///
/// Splitting disk I/O and metadata parsing ([`stage`]) from the CUDA driver load
/// ([`load_staged`]) lets a live generation update stage new modules alongside serving traffic and
/// run only the brief driver load (`cuLibraryLoadData` / `cuKernelGetFunction`) at a batch
/// boundary when no collective is in flight.
pub enum StagedModule {
    /// A cubin image and its parsed launch metadata (`module.cubin`, `metadata.json`).
    Cubin {
        bytes: Vec<u8>,
        metadata: crate::kernel::CubinMetadata,
    },
    /// A native shared library (`module.so`) and its directory (passed to [`LOAD_ENTRY`] if
    /// exported).
    Native {
        directory: std::path::PathBuf,
        library: std::path::PathBuf,
    },
}

/// Reads the module published in `directory` into host memory without touching CUDA.
///
/// # Errors
///
/// [`Error::Metadata`] for an unreadable file or invalid `metadata.json`.
pub fn stage(directory: &std::path::Path) -> Result<StagedModule> {
    let library = directory.join("module.so");
    if library.is_file() {
        return Ok(StagedModule::Native {
            directory: directory.to_path_buf(),
            library,
        });
    }
    let read = |name: &str| {
        std::fs::read(directory.join(name)).map_err(|error| {
            Error::Metadata(format!("{}: {error}", directory.join(name).display()))
        })
    };
    let metadata = crate::kernel::CubinMetadata::parse(&read("metadata.json")?)?;
    let bytes = read("module.cubin")?;
    Ok(StagedModule::Cubin { bytes, metadata })
}

/// Loads a [`StagedModule`] onto `device`: a cubin via `cuLibraryLoadData` / `cuKernelGetFunction`,
/// or a native library via `dlopen` and its optional [`LOAD_ENTRY`].
///
/// # Errors
///
/// A driver or native-library refusal.
pub fn load_staged(device: &platform::Device, staged: &StagedModule) -> Result<Image> {
    match staged {
        StagedModule::Native { directory, library } => {
            let opened = platform::NativeLibrary::open(library)?;
            let image = Image::load_native(opened, LAUNCH_ENTRY)?;
            // SAFETY: a native module's load entry has the signature every load entry has; probing
            // for it reads the library's symbol table and calls nothing.
            if unsafe { image.native_symbol::<crate::kernel::Entry>(LOAD_ENTRY) }.is_ok() {
                image.load_directory(LOAD_ENTRY, directory)?;
            }
            Ok(image)
        }
        StagedModule::Cubin { bytes, metadata } => {
            Image::load_cubin(device, bytes, metadata.clone())
        }
    }
}

/// Loads the module a compile job published in `directory` on `device`: a cubin with the launch
/// metadata written beside it (`module.cubin`, `metadata.json`), or a native library
/// (`module.so`) with its [`LAUNCH_ENTRY`], passed its directory through its [`LOAD_ENTRY`] when it
/// exports one.
///
/// # Errors
///
/// [`Error::Metadata`] for a directory that holds neither form or an unreadable file; a driver's
/// or the library's refusal.
pub fn load(device: &platform::Device, directory: &std::path::Path) -> Result<Image> {
    let staged = stage(directory)?;
    load_staged(device, &staged)
}

/// One argument of a launch, in the kernel's parameter order.
pub enum Arg<'a> {
    /// A tensor the kernel reads: its address.
    Read(&'a Operand),
    /// A tensor the kernel writes: its address.
    Write(&'a Operand),
    /// A device address that is no tensor of the call, such as the scratch a kernel is lent.
    Pointer(DevicePtr),
    I32(i32),
    U32(u32),
    I64(i64),
    U64(u64),
    F32(f32),
    F64(f64),
    /// The call structure of a native module's entry: its one argument.
    Native(&'a mut dyn NativeCall),
}

/// Compiles `source` with `constants` for the installed context's device, or finds it in the
/// cache: under a meta context it records the module, under a launching context it is the module
/// the context's generation loaded.
///
/// # Errors
///
/// [`Error::NoContext`] when no context is installed; [`Error::Compile`] when the context knows
/// no device to compile for or two constants share a name; [`Error::MissingModule`] when a
/// launching context's generation did not load the module.
pub fn module(source: &Source, constants: &[Constant]) -> Result<Module> {
    let context = context::current("a module")?;
    let mut state = context.state();

    let generation = state.kernels.clone();
    let build = generation
        .as_ref()
        .and_then(|generation| generation.build().cloned())
        .ok_or_else(|| {
            Error::Compile(format!(
                "{}: the context's generation states no device a module is compiled for",
                source.name()
            ))
        })?;
    let key =
        Key::new(source, constants, &build).map_err(|error| Error::Compile(error.to_string()))?;
    if let Some(reached) = state.reached.as_mut() {
        reached.push(key.clone());
    }
    drop(state);
    remember(&key, source, constants);

    if context.is_meta() {
        return Ok(Module { key, image: None });
    }
    let image = generation
        .and_then(|generation| generation.module(&key))
        .ok_or_else(|| Error::MissingModule {
            name: source.name(),
            key: key.to_string(),
        })?;
    Ok(Module {
        key,
        image: Some(image),
    })
}

/// The device the installed context launches on, whose properties a launch passes a module as
/// values (the multiprocessors a persistent grid is bounded by); `None` under a meta context,
/// which launches nothing.
///
/// # Errors
///
/// [`Error::NoContext`] when no context is installed.
pub fn device() -> Result<Option<platform::DeviceId>> {
    let context = context::current("a launch's device")?;
    Ok(context.stream().map(platform::Stream::device))
}

/// The GPU target the installed context's generation compiles its modules for, such as
/// `sm_100a`, whose facts say which instructions a kernel's source may use; `None` when the
/// generation's build names no GPU target, as a build that only keys a meta forward's modules.
///
/// A kernel whose sources are written for different architectures launches the one the target
/// runs.
///
/// # Errors
///
/// [`Error::NoContext`] when no context is installed; [`Error::Compile`] when the context's
/// generation states no build.
pub fn target() -> Result<Option<compile::Target>> {
    let context = context::current("a module's target")?;
    let generation = context.state().kernels.clone();
    let build = generation
        .as_ref()
        .and_then(|generation| generation.build().cloned())
        .ok_or_else(|| {
            Error::Compile(
                "the context's generation states no device a module is compiled for".to_owned(),
            )
        })?;
    Ok(compile::Target::named(&build.target).ok())
}

/// What every module key this process computed stands for: its source and constants. A key is a
/// digest of them, so the map is a function and never goes stale; it is how the base turns the
/// keys a profile run's launch tables name into what compile jobs compile.
static REQUESTS: LazyLock<Mutex<HashMap<Key, compile::Request>>> = LazyLock::new(Mutex::default);

/// Records what `key` stands for, once.
fn remember(key: &Key, source: &Source, constants: &[Constant]) {
    let mut requests = REQUESTS.lock().unwrap_or_else(PoisonError::into_inner);
    if !requests.contains_key(key) {
        requests.insert(
            key.clone(),
            compile::Request {
                key: key.clone(),
                source: *source,
                constants: constants.to_vec(),
            },
        );
    }
}

/// What `key` stands for: the source and constants a `module` call of this process computed it
/// from, or `None` for a key no call of this process computed.
pub fn request(key: &Key) -> Option<compile::Request> {
    REQUESTS
        .lock()
        .unwrap_or_else(PoisonError::into_inner)
        .get(key)
        .cloned()
}

/// Launches `module` over `grid` with `arguments`, on the installed context's stream; a meta
/// context launches nothing.
///
/// A cubin takes its arguments in its parameter order, held to the signature its metadata states
/// before anything reaches the driver; a native module takes its entry's call structure.
///
/// # Errors
///
/// [`Error::NoContext`] when no context is installed; [`Error::Signature`] when the arguments
/// disagree with the module's signature; [`Error::KernelForm`] for a native module launched with
/// other arguments than one call structure; the driver's or the entry's failure.
pub fn launch(module: &Module, grid: LaunchGrid, arguments: &mut [Arg<'_>]) -> Result<()> {
    let context = context::current("a launch")?;
    let Some(stream) = context.stream() else {
        return Ok(());
    };
    let image = module.image.as_ref().ok_or_else(|| Error::MissingModule {
        name: String::new(),
        key: module.key.to_string(),
    })?;

    match image.as_ref() {
        Image::Cubin { metadata, .. } => {
            let mut packed = Arguments::new("launch");
            for (position, argument) in arguments.iter().enumerate() {
                // The module's own signature names each position; the packed words are then held
                // to it, type by type.
                let name = metadata.signature.get(position).map_or_else(
                    || format!("argument {position}"),
                    |parameter| parameter.name.clone(),
                );
                match argument {
                    Arg::Read(operand) | Arg::Write(operand) => packed.view(name, operand),
                    Arg::Pointer(pointer) => packed.pointer(name, *pointer),
                    Arg::I32(value) => packed.i32(name, *value),
                    Arg::U32(value) => packed.u32(name, *value),
                    Arg::I64(value) => packed.i64(name, *value),
                    Arg::U64(value) => packed.u64(name, *value),
                    Arg::F32(value) => packed.f32(name, *value),
                    Arg::F64(value) => packed.f64(name, *value),
                    Arg::Native(_) => {
                        return Err(Error::KernelForm {
                            operator: "launch",
                            kernel: image.name().to_owned(),
                            expected: "native",
                            actual: "cubin",
                        });
                    }
                };
            }
            image.launch(grid, &mut packed, stream)
        }
        Image::Native { .. } => match arguments {
            [Arg::Native(call)] => {
                let pointer = std::ptr::from_mut::<dyn NativeCall>(&mut **call).cast::<c_void>();
                // SAFETY: the kernel package passes the call structure its module's entry
                // declares, laid out as the module's header states it.
                unsafe { image.native_raw(pointer, &**call, stream) }
            }
            _ => Err(Error::KernelForm {
                operator: "launch",
                kernel: image.name().to_owned(),
                expected: "cubin",
                actual: "native",
            }),
        },
    }
}
