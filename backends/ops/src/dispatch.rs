//! Kernel module loading, operator dispatch, profiler ranges, and graph breaks.

use std::borrow::Cow;
use std::collections::HashMap;
use std::ffi::c_void;
use std::sync::{Arc, LazyLock, Mutex, PoisonError};

use compile::Key;
pub use compile::{Constant, File, Source, Value};
use platform::{CaptureStatus, Stream};

use crate::base::{BREAK, HostWork, Profiler};
use crate::context::{self, Context};
use crate::kernel::{Arguments, Image, LaunchGrid, NativeCall, Operand, PACKAGE, join};
use crate::{Args, Error, Op, Result};

// ---------------------------------------------------------------------------
// Module loading and launch
// ---------------------------------------------------------------------------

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

    /// Drops remembered compile requests for `keys` whose loaded images have been evicted from
    /// every device cache. A future profile run reaching any of these keys re-records its request.
    pub fn forget_requests(keys: &[Key]) -> usize {
        if keys.is_empty() {
            return 0;
        }
        let mut requests = REQUESTS.lock().unwrap_or_else(PoisonError::into_inner);
        let mut named = NAMED.lock().unwrap_or_else(PoisonError::into_inner);
        let mut removed = 0_usize;
        for key in keys {
            named.remove(key);
            if requests.remove(key).is_some() {
                removed += 1;
            }
        }
        removed
    }
}

/// The C entry every native module exports: `int32_t evoserve_launch(const <call>* call, void*
/// stream)`, its call structure being the kernel's own.
pub const LAUNCH_ENTRY: &str = "evoserve_launch";

/// The C entry a native module that reads files published beside its library exports:
/// `int32_t evoserve_load(LoadCall* call, void* stream)`, called once when the module is loaded
/// with the directory of its files.
pub const LOAD_ENTRY: &str = "evoserve_load";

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
    /// A native shared library (`module.so`), its optional `metadata.json` for positional
    /// `launch`, and its directory (passed to [`LOAD_ENTRY`] if exported).
    Native {
        directory: std::path::PathBuf,
        library: std::path::PathBuf,
        metadata: Option<crate::kernel::NativeMetadata>,
    },
}

/// Reads the module published in `directory` into host memory without touching CUDA, once its
/// files are verified to be the ones the compile cache sealed when it published them
/// (`compile::Cache::verify`): a library is opened and a cubin read only as compiled.
///
/// # Errors
///
/// [`Error::Metadata`] for a module whose files are not its seal's, an unreadable file or
/// invalid `metadata.json`.
pub fn stage(directory: &std::path::Path) -> Result<StagedModule> {
    compile::Cache::verify(directory)
        .map_err(|error| Error::Metadata(format!("{}: {error}", directory.display())))?;
    let library = directory.join("module.so");
    if library.is_file() {
        let meta_path = directory.join("metadata.json");
        let metadata = if meta_path.is_file() {
            let bytes = std::fs::read(&meta_path)
                .map_err(|error| Error::Metadata(format!("{}: {error}", meta_path.display())))?;
            Some(crate::kernel::NativeMetadata::parse(&bytes)?)
        } else {
            None
        };
        return Ok(StagedModule::Native {
            directory: directory.to_path_buf(),
            library,
            metadata,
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
        StagedModule::Native {
            directory,
            library,
            metadata,
        } => {
            let opened = platform::NativeLibrary::open(library)?;
            let entry = metadata
                .as_ref()
                .map_or(LAUNCH_ENTRY, |meta| meta.name.as_str());
            let image = Image::load_native_with_metadata(opened, entry, metadata.clone())?;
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
    /// A device address that is no tensor of the call, such as the scratch a kernel is lent:
    /// the address a view starts at, whatever element type the kernel reads there.
    Pointer(&'a Operand),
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
pub fn module<S, F>(source: &Source<S, F>, constants: &[(S, Value)]) -> Result<Module>
where
    S: AsRef<str> + Clone + Into<Cow<'static, str>>,
    F: AsRef<[File<S>]>,
{
    let context = context::current("a module")?;
    let generation = generation_of(&context, &source.name())?;
    let key = generation.module_key(source, constants)?;
    remember(&key, source, constants);
    reached(&context, generation, key, source.name())
}

/// One file of a kernel's source as a package's kernel names it: where the compile job's
/// workspace holds it, and the file of a package's kernel sources it is, by the package's name and
/// the file's path in the package's `kernels` directory ([`crate::sources::Sources`]).
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct NamedFile {
    pub path: String,
    pub package: String,
    pub file: String,
}

/// A kernel's source as a package's kernel names it: the toolchain, the module the compilation
/// enters (and, for Triton, its kernel), and each of its files by name, whose text the base reads
/// from the kernel sources of the context's generation.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct Named {
    pub kind: compile::Kind,
    pub module: String,
    pub kernel: Option<String>,
    pub files: Vec<NamedFile>,
}

impl Named {
    /// A name for the source in logs and refusals: its module and, for Triton, its kernel.
    pub fn name(&self) -> String {
        match &self.kernel {
            Some(kernel) => format!("{}.{kernel}", self.module),
            None => self.module.clone(),
        }
    }
}

/// [`module`] of a source a package's kernel names, `source`, compiled with `constants`: its key
/// is computed from the digests the context's generation holds of the files it names
/// ([`crate::Generation::with_sources`]), and what the key stands for, the files' texts with the
/// names, is remembered for the compile job and for a generation of other kernel sources
/// ([`crate::Generation::replaced`]).
///
/// # Errors
///
/// As [`module`], and [`Error::Compile`] when the generation's kernel sources hold no file the
/// source names.
pub fn module_named(source: &Named, constants: &[(String, Value)]) -> Result<Module> {
    let context = context::current("a module")?;
    let generation = generation_of(&context, &source.name())?;
    let key = generation.named_key(source, constants)?;
    remember_once(&generation, &key, source, constants)?;
    reached(&context, generation, key, source.name())
}

/// [`module_named`] of the source and constants `message` names: the bytes a package's kernel
/// sent for its module (`evoserve::base::module`), which `decode` reads. The context's generation
/// keys each message once and finds every later one by its bytes
/// ([`crate::Generation::message_key`]), so a kernel launched at every step costs one digest of
/// its message, not a decode and a key digest; what the key stands for is remembered as
/// [`module_named`] remembers it.
///
/// # Errors
///
/// As [`module_named`]; [`Error::Compile`] with what `decode` refuses of the message.
pub fn module_message(
    message: &[u8],
    decode: impl FnOnce(&[u8]) -> std::result::Result<(Named, Vec<(String, Value)>), String>,
) -> Result<Module> {
    let decode = |message: &[u8]| {
        decode(message).map_err(|error| Error::Compile(format!("a module message: {error}")))
    };
    let context = context::current("a module")?;
    let Some(generation) = context.state().kernels.clone() else {
        let (source, _) = decode(message)?;
        return Err(no_generation(&source.name()));
    };
    let named = generation.message_key(message, decode)?;
    remember_once(&generation, &named.key, &named.source, &named.constants)?;
    reached(&context, generation, named.key.clone(), named.source.name())
}

/// Remembers what `key`, the key `generation` computed of `source` with `constants`, stands for,
/// unless it is remembered: a key [`Module::forget_requests`] dropped is remembered again by the
/// next call that reaches it.
fn remember_once(
    generation: &crate::Generation,
    key: &Key,
    source: &Named,
    constants: &[(String, Value)],
) -> Result<()> {
    if !NAMED
        .lock()
        .unwrap_or_else(PoisonError::into_inner)
        .contains_key(key)
    {
        let request = generation.named_request(key, source, constants)?;
        remember_named(key, request, (source.clone(), constants.to_vec()));
    }
    Ok(())
}

/// The generation the installed `context` launches, which keys a module of the source `name`.
fn generation_of(context: &Context, name: &str) -> Result<Arc<crate::Generation>> {
    context
        .state()
        .kernels
        .clone()
        .ok_or_else(|| no_generation(name))
}

/// The refusal of a module of the source `name` under a context whose generation states no
/// device.
fn no_generation(name: &str) -> Error {
    Error::Compile(format!(
        "{name}: the context's generation states no device a module is compiled for"
    ))
}

/// The module of `key` a call reached under `context` and its `generation`: recorded among the
/// modules the call reached, and, under a launching context, the image the generation loaded.
fn reached(
    context: &Context,
    generation: Arc<crate::Generation>,
    key: Key,
    name: String,
) -> Result<Module> {
    let mut state = context.state();
    if let Some(reached) = state.reached.last_mut() {
        reached.push(key.clone());
    } else if state.launches.is_some() {
        let range = crate::base::path(&state.paths);
        let entry = format!("launch module {}", key.as_str());
        if let Some(launches) = state.launches.as_mut() {
            // The launch of the module that follows folds into this entry's fingerprint.
            launches.push((
                Cow::Borrowed("launch"),
                entry,
                range,
                0,
                crate::fingerprint::SEED,
            ));
        }
    }
    drop(state);

    if context.is_meta() {
        return Ok(Module { key, image: None });
    }
    let image = generation
        .module(&key)
        .ok_or_else(|| Error::MissingModule {
            name,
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
    let generation = context.state().kernels.clone().ok_or_else(|| {
        Error::Compile(
            "the context's generation states no device a module is compiled for".to_owned(),
        )
    })?;
    generation.target()
}

/// What every module key this process computed stands for: its source and constants. A key is a
/// digest of them, so the map is a function and never goes stale; it is how the base turns the
/// keys a profile run's launch tables name into what compile jobs compile.
static REQUESTS: LazyLock<Mutex<HashMap<Key, compile::Request>>> = LazyLock::new(Mutex::default);

/// Records what `key` stands for, once.
fn remember<S, F>(key: &Key, source: &Source<S, F>, constants: &[(S, Value)])
where
    S: Clone + Into<Cow<'static, str>>,
    F: AsRef<[File<S>]>,
{
    let mut requests = REQUESTS.lock().unwrap_or_else(PoisonError::into_inner);
    if !requests.contains_key(key) {
        requests.insert(
            key.clone(),
            compile::Request::new(key.clone(), source, constants),
        );
    }
}

/// What every module key a package's kernel computed of the source it names stands for: the
/// source by name and the constants, from which a generation of other kernel sources computes the
/// key of the same call ([`crate::Generation::replaced`]).
static NAMED: LazyLock<Mutex<HashMap<Key, NamedCall>>> = LazyLock::new(Mutex::default);

/// A source a package names, by name, with the constants one call compiled it with.
type NamedCall = (Named, Vec<(String, Value)>);

/// Records what `key`, the key of a source a package names, stands for: the compile request of
/// the files' texts, and the source by name with its constants.
pub(crate) fn remember_named(key: &Key, request: compile::Request, named: NamedCall) {
    REQUESTS
        .lock()
        .unwrap_or_else(PoisonError::into_inner)
        .entry(key.clone())
        .or_insert(request);
    NAMED
        .lock()
        .unwrap_or_else(PoisonError::into_inner)
        .entry(key.clone())
        .or_insert(named);
}

/// The source by name and the constants `key` was computed from, for a key of a source a
/// package names; `None` for any other key.
pub(crate) fn named(key: &Key) -> Option<NamedCall> {
    NAMED
        .lock()
        .unwrap_or_else(PoisonError::into_inner)
        .get(key)
        .cloned()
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
    fold_launch(module, grid, arguments);
    let Some(stream) = context.stream() else {
        note_written(arguments);
        return Ok(());
    };
    launch_on_stream(&context, module, grid, arguments, stream)
}

/// The started launch [`finish`] has nothing to wait for: one that ran on the context's stream,
/// or that a meta context computed nothing for.
const INLINE: usize = 0;

/// Starts `module` over `grid` with `arguments` beside the installed context's stream, which
/// goes on at once, and returns what [`finish`] is given to order the stream after it
/// (`torch.cuda.Stream` work joined by an event).
///
/// The launch runs on the context's branch ([`context::Branch`]), after everything the stream
/// issued so far; under a capture it is a branch of the graph, joined where it is finished. Its
/// tensors belong to it until then: the caller neither frees nor writes them, and reads what it
/// wrote only after [`finish`]. Every started launch is finished before the forward's captured
/// segment ends ([`graph_break`] refuses a break while one is outstanding).
///
/// It runs on the context's stream instead, as [`launch`] does, where a branch would break what
/// the stream's order guarantees: under a rehearsal (which runs each kernel's first use on a
/// stream of its own and no other), inside a cut step's parts (whose kernels run one at a time,
/// [`crate::microbatch`]), and for a launch that reads an offloaded layer (whose slot the stream
/// marks read behind it, [`crate::offload`]). A meta context launches nothing. Either way the
/// result is the same numbers.
///
/// # Errors
///
/// As [`launch`]; [`Error::Platform`] when the branch's stream cannot be made or ordered.
pub fn start(module: &Module, grid: LaunchGrid, arguments: &mut [Arg<'_>]) -> Result<usize> {
    let context = context::current("a started launch")?;
    // A captured branch is another graph than the same launch on the stream: the fingerprint
    // tells the two apart, so a generation that starts a kernel it launched captures again.
    context::fold_installed(|folder| folder.text("started"));
    fold_launch(module, grid, arguments);
    let Some(stream) = context.stream() else {
        note_written(arguments);
        return Ok(INLINE);
    };

    let cut = context.state().order.is_some();
    let inline = context.is_rehearsal() || cut || !crate::offload::reads(arguments).is_empty();
    let branch = match inline {
        true => None,
        false => context.branch()?,
    };
    let Some(branch) = branch else {
        launch_on_stream(&context, module, grid, arguments, stream)?;
        return Ok(INLINE);
    };

    let image = module.image.as_ref().ok_or_else(|| Error::MissingModule {
        name: String::new(),
        key: module.key.to_string(),
    })?;

    // A capture keeps the lease of every view the launch takes, and refuses one of no lease.
    for argument in arguments.iter() {
        if let Arg::Read(operand) | Arg::Write(operand) | Arg::Pointer(operand) = argument {
            context::hold_operand(operand)?;
        }
    }
    let end = branch.start(stream, |side| launch_image(image, grid, arguments, side))?;
    // The value names the end event one past its index, so it never reads as `INLINE`.
    Ok(end + 1)
}

/// Orders the installed context's stream after the launch [`start`] returned `started` for:
/// what it wrote is readable on the stream from here on, and its tensors are the caller's again.
///
/// # Errors
///
/// [`Error::NoContext`] when no context is installed; [`Error::Unsupported`] for a value no
/// started launch returned; [`Error::Platform`] when the stream cannot wait.
pub fn finish(started: usize) -> Result<()> {
    let context = context::current("finishing a started launch")?;
    if started == INLINE {
        return Ok(());
    }
    let (Some(stream), Some(branch)) = (context.stream(), context.made_branch()) else {
        return Err(Error::Unsupported {
            operation: "finishing a started launch",
            reason: format!("{started} names no launch started under this context"),
        });
    };
    branch.finish(stream, started - 1)
}

/// What a capture of a launch bakes into its kernel node, folded into the fingerprint of the call
/// recorded (`crate::fingerprint`): the module, the grid and every argument's value, under a meta
/// context as under one that launches. The module folds as its place among the modules the call
/// reached, whose keys the call's entry names: two forwards whose calls reach modules compiled
/// from other sources launch them alike when their entries differ in those keys alone.
fn fold_launch(module: &Module, grid: LaunchGrid, arguments: &[Arg<'_>]) {
    context::fold_installed(|folder| {
        folder.module(&module.key);
        for blocks in grid.blocks {
            folder.word(u64::from(blocks));
        }
        for argument in arguments {
            fold_argument(folder, argument);
        }
    });
}

/// Notes the layouts a meta context's launch writes, which an update's comparison measures.
fn note_written(arguments: &[Arg<'_>]) {
    for argument in arguments {
        if let Arg::Write(operand) = argument {
            context::note_written(operand.dtype, operand.dims(), operand.strides());
        }
    }
}

/// Launches `module` on `stream`, the launching `context`'s, with the offloaded layers it reads
/// in their slots before it and marked read behind it ([`crate::offload`]).
fn launch_on_stream(
    context: &context::Context,
    module: &Module,
    grid: LaunchGrid,
    arguments: &mut [Arg<'_>],
    stream: &platform::Stream,
) -> Result<()> {
    let image = module.image.as_ref().ok_or_else(|| Error::MissingModule {
        name: String::new(),
        key: module.key.to_string(),
    })?;

    // A rehearsal copies nothing: it runs beside the serving stream, whose copies the slots
    // belong to.
    let offloaded = match context.is_rehearsal() {
        true => Vec::new(),
        false => crate::offload::reads(arguments),
    };
    if !offloaded.is_empty() {
        crate::offload::before(&mut context.state().offload, &offloaded, stream)?;
    }
    let launched = launch_image(image, grid, arguments, stream);
    if !offloaded.is_empty() && launched.is_ok() {
        crate::offload::after(&mut context.state().offload, &offloaded, stream)?;
    }
    launched
}

/// Launches `image` over `grid` with `arguments` on `stream`, as [`launch`] states.
fn launch_image(
    image: &Image,
    grid: LaunchGrid,
    arguments: &mut [Arg<'_>],
    stream: &platform::Stream,
) -> Result<()> {
    match image {
        Image::Cubin { metadata, .. } => {
            let mut packed = Arguments::new("launch");
            for (position, argument) in arguments.iter().enumerate() {
                // The module's own signature names each position; the packed words are then held
                // to it, type by type.
                let name = metadata.parameter_name(position);
                match argument {
                    Arg::Read(operand) | Arg::Write(operand) => packed.view(name, operand),
                    Arg::Pointer(pointer) => packed.pointer(name, pointer),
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
            positional => image.native_positional(positional, Some(stream)),
        },
    }
}

/// Folds one launch argument into a call's fingerprint: an operand's address, element type and
/// layout, a pointer's address, a scalar's bits and its kind, and every field of a native call's
/// structure ([`crate::abi::Fields`]).
fn fold_argument(folder: &mut context::Folder<'_>, argument: &Arg<'_>) {
    match argument {
        Arg::Read(operand) | Arg::Write(operand) => {
            folder.word(1);
            folder.address(operand.ptr().address());
            folder.text(crate::abi::name(operand.dtype));
            for (dim, stride) in operand.dims().iter().zip(operand.strides()) {
                folder.word(*dim as u64);
                folder.word(*stride as u64);
            }
        }
        Arg::Pointer(pointer) => {
            folder.word(2);
            folder.address(pointer.ptr().address());
        }
        Arg::I32(value) => {
            folder.word(3);
            folder.word(u64::from(*value as u32));
        }
        Arg::U32(value) => {
            folder.word(4);
            folder.word(u64::from(*value));
        }
        Arg::I64(value) => {
            folder.word(5);
            folder.word(*value as u64);
        }
        Arg::U64(value) => {
            folder.word(6);
            folder.word(*value);
        }
        Arg::F32(value) => {
            folder.word(7);
            folder.word(u64::from(value.to_bits()));
        }
        Arg::F64(value) => {
            folder.word(8);
            folder.word(value.to_bits());
        }
        // A native entry reads its call structure: every field folds, an address as across
        // equal tables.
        Arg::Native(call) => {
            folder.word(9);
            call.fold(&mut |word| match word {
                crate::abi::Word::Value(value) => folder.word(value),
                crate::abi::Word::Address(address) => folder.address(address),
            });
        }
    }
}

// ---------------------------------------------------------------------------
// Operator dispatch
// ---------------------------------------------------------------------------

/// Calls the operator `O`: the kernel registered at the most specific path that covers the call's
/// key, in the registry of the installed context's generation, computes it.
///
/// While the context records a launch table, the call adds one entry: the operator's name and the
/// call's kernel, as the path it resolved to, its kernel's identity and the key of every module
/// its launch reached, under the innermost profiler range, with the bytes the shadow outputs of
/// the tensors it writes take when an update compares it ([`Args::written`]). Two generations whose
/// tables hold the same entries for a bucket launch the same kernels for it. A profiler set on a
/// context that captures places its probe around the call's launches ([`profiler::Profiler`]).
///
/// # Errors
///
/// [`Error::NoContext`] when no context is installed; [`Error::Launch`], naming the operator and
/// the key, when no kernel covers the key, the kernel fails or a probe cannot be launched.
pub fn call<'t, O: Op>(arguments: O::Args<'t>) -> Result<()> {
    let key = join(O::NAME, &O::key(&arguments));
    let refused = |source| Error::Launch {
        operator: Cow::Borrowed(O::NAME),
        key: key.clone(),
        source: Box::new(source),
    };

    let context = context::current("a call")?;
    let (generation, recording, compared, profiler) = {
        let state = context.state();
        (
            state.kernels.clone(),
            state.launches.is_some(),
            state.uncompared == 0,
            state.profiler.clone(),
        )
    };
    let _generation = generation.ok_or_else(|| {
        refused(Error::Unsupported {
            operation: "a call",
            reason: "the context holds no generation".to_owned(),
        })
    })?;
    let packages = crate::kernel::current_packages().ok_or_else(|| {
        refused(Error::Unsupported {
            operation: "a call",
            reason: "no computation entered the packages a kernel resolves in".to_owned(),
        })
    })?;

    // What a compared call's shadow outputs take, the tensors it writes each from an alignment
    // boundary, is counted only when the table will hold it.
    let shadow = (recording && compared).then(|| {
        let mut arguments = arguments.clone();
        let written = arguments.written();
        for operand in &written {
            context::note_written(operand.dtype, operand.dims(), operand.strides());
        }
        crate::comparison::bytes(written.into_iter().map(|written| &*written))
    });

    // A profiler is set only on a context that captures, which records the launch table: the
    // call's key and the innermost range's path name the probe around its launches.
    let probe = match (&profiler, context.stream(), recording) {
        (Some(profiler), Some(stream), true) => {
            let range = crate::base::path(&context.state().paths);
            profiler
                .launch(O::NAME, &key, &range, stream)
                .map_err(|source| refused(Error::Probe(source)))?
                .map(|site| (profiler, stream.clone(), site))
        }
        _ => None,
    };

    if recording {
        let mut state = context.state();
        state.reached.push(Vec::new());
        state.folding.push(crate::fingerprint::SEED);
    }
    let launched = match arguments.list() {
        Some(listed) => packages
            .launch(&key, &listed)
            .map(|path| (path, PACKAGE.to_owned())),
        None => Err(Error::Unsupported {
            operation: "a call",
            reason: "its operator states no arguments a package's kernel takes".to_owned(),
        }),
    }
    .map_err(refused);
    if recording {
        // A refused call computes nothing, so the table states no entry for it.
        if let Ok((path, identity)) = &launched {
            record(
                &context,
                Cow::Borrowed(O::NAME),
                (path, identity),
                shadow.unwrap_or(0),
            );
        } else {
            let mut state = context.state();
            let _ = state.reached.pop();
            let _ = state.folding.pop();
        }
    }
    launched?;

    if let Some((profiler, stream, site)) = probe {
        profiler
            .launched(site, &stream)
            .map_err(|source| refused(Error::Probe(source)))?;
    }
    Ok(())
}

/// Begins a call at `key` whose kernel runs elsewhere than [`call`] (a kernel of a deployment's
/// module, which reaches this backend through `module` and `launch` alone): the modules it
/// reaches from now on are its, until [`end_call`], and a profiler set on a context that captures
/// places its probe before the call's launches, as [`call`] does for its own calls, under the
/// operator the key names ([`profiler::Profiler::launch`]). Calls nest: each [`end_call`] ends the
/// innermost call begun.
///
/// # Errors
///
/// [`Error::Launch`] when the probe cannot be launched; the call then carries no probe, and its
/// [`end_call`] places none.
pub fn begin_call(key: &str) -> Result<()> {
    let Some(context) = context::installed() else {
        return Ok(());
    };
    let (profiler, recording) = {
        let mut state = context.state();
        let recording = state.launches.is_some();
        if recording {
            state.reached.push(Vec::new());
            state.folding.push(crate::fingerprint::SEED);
        }
        (state.profiler.clone(), recording)
    };

    // The probe's site is kept for the call's end whether or not one was placed, so the ends
    // pair with their beginnings.
    let operator = key.split('/').next().unwrap_or(key);
    let probe = match (profiler, context.stream(), recording) {
        (Some(profiler), Some(stream), true) => {
            let range = crate::base::path(&context.state().paths);
            profiler
                .launch(operator, key, &range, stream)
                .map(|site| site.map(|site| (profiler, stream.clone(), site)))
        }
        _ => Ok(None),
    };
    let (site, failed) = match probe {
        Ok(site) => (site, None),
        Err(source) => (None, Some(source)),
    };
    context.state().sites.push(site);

    match failed {
        None => Ok(()),
        Some(source) => Err(Error::Launch {
            operator: Cow::Owned(operator.to_owned()),
            key: key.to_owned(),
            source: Box::new(Error::Probe(source)),
        }),
    }
}

/// Ends the call [`begin_call`] began, which resolved to the kernel `identity` registered at
/// `path`: while the context records a launch table, the call adds the entry [`call`] adds for
/// its own calls, under the operator its path names, and the probe its beginning placed gets its
/// stamp behind the call's launches.
///
/// # Errors
///
/// [`Error::Launch`] when the probe's stamp cannot be launched.
pub fn end_call(path: &str, identity: &str) -> Result<()> {
    let Some(context) = context::installed() else {
        return Ok(());
    };
    let operator = path.split('/').next().unwrap_or(path);
    if context.state().launches.is_some() {
        record(
            &context,
            Cow::Owned(operator.to_owned()),
            (path, identity),
            0,
        );
    }

    let site = context.state().sites.pop().flatten();
    if let Some((profiler, stream, site)) = site {
        profiler
            .launched(site, &stream)
            .map_err(|source| Error::Launch {
                operator: Cow::Owned(operator.to_owned()),
                key: path.to_owned(),
                source: Box::new(Error::Probe(source)),
            })?;
    }
    Ok(())
}

/// Adds the call of `operator`'s kernel registered at `path` as `identity` to the launch table
/// `context` is recording, with the modules its launch reached and the bytes `shadow` its
/// comparison's shadow outputs take.
fn record(
    context: &Context,
    operator: Cow<'static, str>,
    (path, identity): (&str, &str),
    shadow: u64,
) {
    let mut state = context.state();
    let reached = state.reached.pop().unwrap_or_default();
    let print = state.folding.pop().unwrap_or(crate::fingerprint::SEED);
    let range = crate::base::path(&state.paths);

    let mut entry = format!("{path} {identity}");
    for key in &reached {
        entry.push(' ');
        entry.push_str(key.as_str());
    }
    // The call's fingerprint is its own and its nested calls': an inner call folds into its
    // enclosing call's too, so the outer entry states every launch it caused.
    let nested = state.folding.last().copied();
    if let (Some(outer), Some(top)) = (nested, state.folding.last_mut()) {
        *top = crate::fingerprint::fold(outer, print);
    }
    if let Some(launches) = state.launches.as_mut() {
        launches.push((operator, entry, range, shadow, print));
    }
}

#[cfg(test)]
pub(crate) mod dispatch_tests {
    use std::collections::BTreeMap;
    use std::sync::Mutex;

    use super::*;
    use crate::Generation;
    use crate::packages::{Argument, Packages, enter};

    struct Scale;

    #[derive(Clone, crate::Args)]
    #[listed]
    struct ScaleArgs {
        phase_id: u32,
    }

    impl Op for Scale {
        const NAME: &'static str = "scale";
        type Args<'a> = ScaleArgs;

        fn key(arguments: &ScaleArgs) -> String {
            match arguments.phase_id {
                0 => "decode".to_owned(),
                1 => "prefill".to_owned(),
                _ => "prefill/long".to_owned(),
            }
        }
    }

    type Handler = Box<dyn Fn(&[Argument<'_>]) -> Result<()> + Send + Sync>;

    struct TestPackages {
        handlers: BTreeMap<String, (&'static str, Handler)>,
    }

    impl TestPackages {
        fn new() -> Self {
            Self {
                handlers: BTreeMap::new(),
            }
        }

        fn register(
            &mut self,
            path: &str,
            name: &'static str,
            handler: impl Fn(&[Argument<'_>]) -> Result<()> + Send + Sync + 'static,
        ) {
            self.handlers
                .insert(path.to_owned(), (name, Box::new(handler)));
        }
    }

    impl Packages for TestPackages {
        fn launch(&self, key: &str, arguments: &[Argument<'_>]) -> Result<String> {
            let mut path = key;
            loop {
                if let Some((_, handler)) = self.handlers.get(path) {
                    handler(arguments)?;
                    return Ok(path.to_owned());
                }
                let Some(cut) = path.rfind('/') else {
                    return Err(Error::Unsupported {
                        operation: "a call",
                        reason: format!("no package kernel covers `{key}`"),
                    });
                };
                path = &path[..cut];
            }
        }
    }

    /// A meta context whose generation holds no native registry; pair with [`launch_scale`].
    pub(crate) fn scale_context() -> Context {
        let context = Context::meta(None);
        context.set_kernels(Arc::new(Generation::new(0)));
        context
    }

    /// One call of `scale` under the installed context, entering a minimal test package.
    pub(crate) fn launch_scale() -> Result<()> {
        let mut packages = TestPackages::new();
        packages.register("scale", "general", |_| Ok(()));
        let _entered = enter(Arc::new(packages));
        call::<Scale>(ScaleArgs { phase_id: 0 })
    }

    #[test]
    fn a_call_takes_the_kernel_at_the_most_specific_path() {
        let seen = Arc::new(Mutex::new(Vec::new()));
        let mut packages = TestPackages::new();
        let s1 = Arc::clone(&seen);
        packages.register("scale", "general", move |_| {
            s1.lock().unwrap().push("general");
            Ok(())
        });
        let s2 = Arc::clone(&seen);
        packages.register("scale/prefill", "prefill", move |_| {
            s2.lock().unwrap().push("prefill");
            Ok(())
        });

        let context = scale_context();
        let _guard = context.enter();
        let _entered = enter(Arc::new(packages));
        for phase_id in [0, 1, 2] {
            call::<Scale>(ScaleArgs { phase_id }).unwrap();
        }
        assert_eq!(*seen.lock().unwrap(), ["general", "prefill", "prefill"]);
    }

    #[test]
    fn a_key_no_path_covers_is_refused_with_the_key() {
        let mut packages = TestPackages::new();
        packages.register("scale/prefill", "prefill", |_| Ok(()));

        let context = scale_context();
        let _guard = context.enter();
        let _entered = enter(Arc::new(packages));

        let refused = call::<Scale>(ScaleArgs { phase_id: 0 }).unwrap_err();
        assert!(
            matches!(refused, Error::Launch { ref operator, ref key, .. } if operator == "scale" && key == "scale/decode")
        );
    }

    struct Fill;

    #[derive(Clone, crate::Args)]
    #[listed]
    struct FillArgs {
        #[written]
        out: crate::Operand,
    }

    impl Op for Fill {
        const NAME: &'static str = "fill";
        type Args<'a> = FillArgs;
    }

    /// A recorded call states the bytes an update's comparison of it carves: the pending pairs'
    /// differences area, then the shadow outputs of the tensors it writes.
    #[test]
    fn a_recorded_call_states_what_its_shadow_outputs_take() {
        let mut packages = TestPackages::new();
        packages.register("fill", "filling", |_| Ok(()));
        let context = scale_context();
        context.record_launches();
        let _guard = context.enter();
        let _entered = enter(Arc::new(packages));

        let out = crate::Operand::meta(
            platform::DevicePtr::from_address(0x1000),
            tensor::DType::BF16,
            &[3, 50],
        );
        call::<Fill>(FillArgs { out }).unwrap();

        // The comparison region holds the differences of every pending pair first, and the
        // shadow output then takes the tensor's bytes after them.
        let table = context.take_launches();
        assert_eq!(table.len(), 1);
        assert_eq!(table[0].3, crate::comparison::DIFFERENCES_AREA + 3 * 50 * 2);
    }

    struct Touch;

    #[derive(Clone, crate::Args)]
    #[listed]
    struct TouchArgs {
        elements: usize,
    }

    impl Op for Touch {
        const NAME: &'static str = "touch";
        type Args<'a> = TouchArgs;
    }

    /// The fingerprints of the calls of one recorded forward of `Touch` over each of `calls`.
    fn fingerprints(calls: &[usize]) -> Vec<u64> {
        let mut packages = TestPackages::new();
        packages.register("touch", "touching", |args| {
            let elements = match args.first() {
                Some(Argument::Integer(n)) => *n as usize,
                _ => 0,
            };
            let tensor = crate::empty(elements, tensor::DType::BF16)?;
            crate::operand(&tensor)?;
            Ok(())
        });
        let context = scale_context();
        context.record_launches();
        let _guard = context.enter();
        let _entered = enter(Arc::new(packages));
        for elements in calls {
            call::<Touch>(TouchArgs {
                elements: *elements,
            })
            .unwrap();
        }
        context
            .take_launches()
            .into_iter()
            .map(|(.., print)| print)
            .collect()
    }

    /// Two forwards whose calls make the same operands state the same fingerprints, and a call
    /// whose operand is another layout states another: the key alone does not tell them apart.
    #[test]
    fn a_call_fingerprints_the_operands_it_makes() {
        let same = fingerprints(&[16, 32]);
        assert_eq!(same, fingerprints(&[16, 32]));
        assert_eq!(same.len(), 2);

        let other = fingerprints(&[16, 64]);
        assert_eq!(same[0], other[0]);
        assert_ne!(same[1], other[1]);
    }

    #[test]
    fn a_recorded_call_names_its_kernel_and_its_registration() {
        let context = scale_context();
        context.record_launches();
        let _guard = context.enter();
        launch_scale().unwrap();

        let table = context.take_launches();
        assert_eq!(table.len(), 1);
        assert_eq!(table[0].0, "scale");
        assert_eq!(table[0].1, "scale package");
    }

    #[test]
    fn begin_and_end_call_record_dynamic_operator_without_leaking() {
        let context = Context::meta(None);
        context.record_launches();
        let _guard = context.enter();

        let path = format!("custom_op_{}/decode", 42);
        begin_call(&path).unwrap();
        end_call(&path, "package").unwrap();

        let table = context.take_launches();
        assert_eq!(table.len(), 1);
        assert_eq!(table[0].0, "custom_op_42");
        assert!(matches!(table[0].0, Cow::Owned(_)));
        assert_eq!(table[0].1, "custom_op_42/decode package");
    }

    #[test]
    fn forget_requests_reclaims_evicted_compile_keys() {
        let build = compile::Build {
            toolchain: "tc".to_owned(),
            target: "sm_100a".to_owned(),
            device: "NVIDIA GB200".to_owned(),
        };
        let context = Context::meta(None);
        context.set_kernels(Arc::new(Generation::new(1).with_build(Arc::new(build))));
        let _guard = context.enter();

        let source: Source<String, Vec<File<String>>> = Source::Triton {
            files: vec![File {
                path: "ephemeral_op.py".to_owned(),
                text: "@triton.jit\ndef ephemeral_k(): pass\n".to_owned(),
            }],
            module: "ephemeral_op".to_owned(),
            kernel: "ephemeral_k".to_owned(),
        };
        let module = super::module(&source, &[]).unwrap();
        let key = module.key().clone();
        assert!(super::request(&key).is_some());
        assert_eq!(Module::forget_requests(std::slice::from_ref(&key)), 1);
        assert!(super::request(&key).is_none());
        assert_eq!(Module::forget_requests(std::slice::from_ref(&key)), 0);
    }
}

// ---------------------------------------------------------------------------
// Profiler ranges
// ---------------------------------------------------------------------------

/// Runs `body`, the forward of the module instance at `path` of `class`, as a profiler range.
///
/// With no context installed, as when a module computes on CPU tensors alone, this is `body()`.
/// A body that fails leaves its range without an exit marker; its error is the forward's.
///
/// # Errors
///
/// What `body` returns, or [`Error::Range`] when the profiler could not launch a marker.
pub fn range<T, E: From<Error>>(
    class: &str,
    path: &str,
    body: impl FnOnce() -> std::result::Result<T, E>,
) -> std::result::Result<T, E> {
    let Some(context) = context::installed() else {
        return body();
    };

    let failed = |source| Error::Range {
        class: class.to_owned(),
        path: path.to_owned(),
        source,
    };
    let (profiler, recording) = {
        let state = context.state();
        (state.profiler.clone(), state.launches.is_some())
    };

    // Only a context that launches has a stream to put markers on.
    let marker = match (&profiler, context.stream()) {
        (Some(profiler), Some(stream)) => profiler
            .enter(class, path, stream)
            .map_err(failed)?
            .map(|instance| (profiler, stream, instance)),
        _ => None,
    };

    // The path is kept only for the launch table, and comes off whether or not the body failed.
    if recording {
        context.state().paths.push(path.to_owned());
    }
    let output = body();
    if recording {
        context.state().paths.pop();
    }
    let output = output?;

    if let Some((profiler, stream, instance)) = marker {
        profiler.exit(instance, stream).map_err(failed)?;
    }
    Ok(output)
}

/// A range entered with [`enter`], whose exit is a call of its own.
pub struct Range {
    profiler: std::sync::Arc<dyn Profiler>,
    stream: Stream,
    instance: u32,
}

/// Enters the range of the function `function` on the installed context: what a call that
/// reports its entry and its exit apart (a probed function of a deployment's module) does at
/// its entry. `None` when no context that launches has a profiler, or the profiler places no
/// point at the function.
///
/// # Errors
///
/// [`Error::Range`] when the profiler could not launch its point.
pub fn enter(function: &str) -> crate::Result<Option<Range>> {
    let Some(context) = context::installed() else {
        return Ok(None);
    };
    let profiler = context.state().profiler.clone();
    let (Some(profiler), Some(stream)) = (profiler, context.stream().cloned()) else {
        return Ok(None);
    };
    let entered = profiler
        .enter(function, "", &stream)
        .map_err(|source| Error::Range {
            class: function.to_owned(),
            path: String::new(),
            source,
        })?;
    Ok(entered.map(|instance| Range {
        profiler,
        stream,
        instance,
    }))
}

impl Range {
    /// Exits the range: the profiler's point at its exit.
    ///
    /// # Errors
    ///
    /// [`Error::Range`] when the profiler could not launch its point.
    pub fn exit(self) -> crate::Result<()> {
        self.profiler
            .exit(self.instance, &self.stream)
            .map_err(|source| Error::Range {
                class: String::new(),
                path: String::new(),
                source,
            })
    }
}

#[cfg(test)]
mod profiler_tests {
    use super::dispatch_tests::{launch_scale, scale_context};
    use super::range;
    use crate::{Context, Error, Result};

    /// The module paths of the launch table `context` recorded.
    fn paths(context: &Context) -> Vec<String> {
        context
            .take_launches()
            .into_iter()
            .map(|(_, _, path, ..)| path)
            .collect()
    }

    #[test]
    fn a_launch_is_recorded_under_the_innermost_range() {
        let context = scale_context();
        context.record_launches();
        let _guard = context.enter();

        launch_scale().unwrap();
        range("Block", "layers.0", || {
            launch_scale()?;
            range("Mlp", "layers.0.mlp", launch_scale)?;
            // The inner range ended: the outer one is the innermost again.
            launch_scale()
        })
        .unwrap();
        launch_scale().unwrap();

        assert_eq!(
            paths(&context),
            ["", "layers.0", "layers.0.mlp", "layers.0", ""]
        );
    }

    #[test]
    fn a_range_whose_body_fails_still_ends() {
        let context = scale_context();
        context.record_launches();
        let _guard = context.enter();

        let failed: Result<()> = range("Block", "layers.0", || {
            Err(Error::NoContext {
                operation: "a failing body",
            })
        });
        assert!(failed.is_err());
        launch_scale().unwrap();

        assert_eq!(paths(&context), [""]);
    }

    #[test]
    fn a_range_with_no_context_installed_runs_its_body() {
        let output: Result<u32> = range("Block", "layers.0", || Ok(7));
        assert_eq!(output.unwrap(), 7);
    }
}

// ---------------------------------------------------------------------------
// Graph breaks
// ---------------------------------------------------------------------------

/// States `work` as the host work between the launches issued so far and those that follow, by
/// the context installed on this thread.
///
/// # Errors
///
/// [`Error::NoContext`]; [`Error::Break`] when the work fails, when the break taker refuses it,
/// or when the stream is being captured and the context holds no break taker;
/// [`Error::Platform`] when the stream cannot be queried.
pub fn graph_break(work: HostWork) -> Result<()> {
    let context = context::current("a graph break")?;

    let taker = {
        let mut state = context.state();
        let path = crate::base::path(&state.paths);
        if let Some(launches) = state.launches.as_mut() {
            launches.push((Cow::Borrowed(BREAK), String::new(), path, 0, 0));
        }
        state.breaks.clone()
    };

    // A meta forward computes nothing, on the device or on the host.
    let Some(stream) = context.stream() else {
        return Ok(());
    };
    // A break ends the captured segment, which joins no branch still running.
    if context
        .made_branch()
        .is_some_and(|branch| branch.outstanding())
    {
        return Err(Error::Break(
            "a launch started beside the stream is not finished before a graph break".into(),
        ));
    }

    match taker {
        Some(taker) => taker(work),
        None if stream.capture_status()? != CaptureStatus::None => Err(Error::Break(
            "the stream is being captured and nothing takes the forward's graph breaks".into(),
        )),
        None => work().map_err(Error::Break),
    }
}

#[cfg(test)]
mod breaks_tests {
    use std::sync::Arc;
    use std::sync::atomic::{AtomicUsize, Ordering};

    use super::{BREAK, HostWork, graph_break};
    use crate::{Context, Error};

    /// Host work that counts its calls.
    fn counted(calls: &Arc<AtomicUsize>) -> HostWork {
        let calls = Arc::clone(calls);
        Arc::new(move || {
            calls.fetch_add(1, Ordering::Relaxed);
            Ok(())
        })
    }

    #[test]
    fn a_meta_context_records_the_break_and_runs_nothing() {
        let calls = Arc::new(AtomicUsize::new(0));
        let context = Context::meta(None);
        context.record_launches();
        let _guard = context.enter();

        graph_break(counted(&calls)).unwrap();

        assert_eq!(calls.load(Ordering::Relaxed), 0);
        assert_eq!(
            context.take_launches(),
            [(
                std::borrow::Cow::Borrowed(BREAK),
                String::new(),
                String::new(),
                0,
                0
            )]
        );
    }

    #[test]
    fn a_break_with_no_context_installed_names_what_is_missing() {
        let calls = Arc::new(AtomicUsize::new(0));
        let refused = graph_break(counted(&calls)).unwrap_err();

        assert!(matches!(
            refused,
            Error::NoContext {
                operation: "a graph break"
            }
        ));
        assert_eq!(calls.load(Ordering::Relaxed), 0);
    }
}

#[cfg(test)]
mod started_tests {
    use compile::{Build, File, Key, Source};

    use super::{Arg, Module, finish, start};
    use crate::kernel::{LaunchGrid, Operand};
    use crate::{Context, Error};

    /// A module as a meta context holds one: its key alone.
    fn module() -> Module {
        const FILES: &[File] = &[File {
            path: "fill.py",
            text: "@triton.jit\ndef fill(out_ptr): pass\n",
        }];
        let source: Source = Source::Triton {
            files: FILES,
            module: "fill",
            kernel: "fill",
        };
        let build = Build {
            toolchain: "t".to_owned(),
            target: "sm_100a".to_owned(),
            device: "NVIDIA GB200".to_owned(),
        };
        Module {
            key: Key::new(&source, &[], &build).unwrap(),
            image: None,
        }
    }

    #[test]
    fn a_launch_started_with_no_context_installed_names_what_is_missing() {
        let grid = LaunchGrid::new([1, 1, 1]).unwrap();
        let refused = start(&module(), grid, &mut []).unwrap_err();
        assert!(matches!(
            refused,
            Error::NoContext {
                operation: "a started launch"
            }
        ));
    }

    /// A meta context starts nothing, so its started launch is finished at once, and a profile
    /// run records the layouts the launch writes as a launch's: a contiguous output is one axis.
    #[test]
    fn a_meta_context_starts_nothing_and_finishes_at_once() {
        let context = Context::meta(None);
        context.record_launches();
        let _guard = context.enter();

        let out = Operand::meta(
            platform::DevicePtr::from_address(0x1000),
            tensor::DType::F32,
            &[4, 8],
        );
        let grid = LaunchGrid::new([4, 1, 1]).unwrap();
        let started = start(&module(), grid, &mut [Arg::Write(&out)]).unwrap();
        finish(started).unwrap();

        assert!(
            context
                .take_written_layouts()
                .contains(&(tensor::DType::F32, 1))
        );
    }

    /// A value no started launch of the context returned is refused, naming it.
    #[test]
    fn finishing_a_launch_the_context_never_started_is_refused() {
        let context = Context::meta(None);
        let _guard = context.enter();

        let refused = finish(7).unwrap_err();
        assert!(matches!(refused, Error::Unsupported { ref reason, .. } if reason.contains('7')));
    }
}
