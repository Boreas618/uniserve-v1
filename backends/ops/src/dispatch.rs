//! Kernel module loading, operator dispatch, and profiler ranges.

use std::borrow::Cow;
use std::ffi::c_void;
use std::sync::Arc;

use builder::Key;
use hlse::compute::{Constant, File as KernelFile, Source};
use platform::Stream;

use crate::base::Profiler;
use crate::context::{self, Context};
pub use crate::kernel::Arg;
use crate::kernel::{Arguments, Image, LaunchGrid, NativeCall, PACKAGE, hold_operand, join};
pub use crate::sources::request;
use crate::sources::{KernelHandle, remember_once};
use crate::{Args, Error, Op, Result};

// ---------------------------------------------------------------------------
// Module loading and launch
// ---------------------------------------------------------------------------

/// A kernel's source compiled for the context's device with one set of constants: its key,
/// catalog pin, and, under a launching context, the loaded module.
#[derive(Clone, Debug)]
pub struct Module {
    key: Key,
    image: Option<Arc<Image>>,
    _pin: Option<KernelHandle>,
}

impl Module {
    /// The key the module is stored under.
    pub fn key(&self) -> &Key {
        &self.key
    }
}

/// The C entry every native module exports: `int32_t hlse_launch(const <call>* call, void*
/// stream)`, its call structure being the kernel's own.
pub(crate) const LAUNCH_ENTRY: &str = "hlse_launch";

/// The C entry a native module that reads files published beside its library exports:
/// `int32_t hlse_load(LoadCall* call, void* stream)`, called once when the module is loaded
/// with the directory of its files.
pub const LOAD_ENTRY: &str = "hlse_load";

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
/// (`builder::Cache::verify`): a library is opened and a cubin read only as compiled.
///
/// # Errors
///
/// [`Error::Metadata`] for a module whose files are not its seal's, an unreadable file or
/// invalid `metadata.json`.
pub fn stage(directory: &std::path::Path) -> Result<StagedModule> {
    builder::Cache::verify(directory)
        .map_err(|error| Error::Metadata(format!("{}: {error}", directory.display())))?;
    if builder::Cache::has_file(directory, "module.so") {
        let metadata = match builder::Cache::read_file(directory, "metadata.json")
            .map_err(|error| Error::Metadata(error.to_string()))?
        {
            Some(bytes) => Some(crate::kernel::NativeMetadata::parse(&bytes)?),
            None => None,
        };
        return Ok(StagedModule::Native {
            directory: directory.to_path_buf(),
            library: directory.join("module.so"),
            metadata,
        });
    }
    let read = |name: &str| {
        builder::Cache::read_file(directory, name)
            .map_err(|error| Error::Metadata(error.to_string()))?
            .ok_or_else(|| {
                Error::Metadata(format!(
                    "{}: missing compiled artifact",
                    directory.join(name).display()
                ))
            })
    };
    let metadata = crate::kernel::CubinMetadata::parse(&read("metadata.json")?)?;
    let bytes = read("module.cubin")?;
    Ok(StagedModule::Cubin { bytes, metadata })
}

/// Loads a [`StagedModule`] onto `device`: a cubin via `cuLibraryLoadData` / `cuKernelGetFunction`,
/// or a native library via `dlopen`, its optional [`LOAD_ENTRY`] and, for a module that selects
/// among equivalent kernels, the table of its choices (`crate::selection::bind`).
///
/// # Errors
///
/// A driver or native-library refusal.
pub fn load_staged(
    background: &platform::Background,
    device: &platform::Device,
    staged: &StagedModule,
) -> Result<Image> {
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
            crate::selection::bind(&image, directory)?;
            Ok(image)
        }
        StagedModule::Cubin { bytes, metadata } => {
            Image::load_cubin(background, device, bytes, metadata.clone())
        }
    }
}

/// Loads the module a compile job published in `directory` on `device`: a cubin with the launch
/// metadata written beside it (`module.cubin`, `metadata.json`), or a native library
/// (`module.so`) with its `hlse_launch` entry, passed its directory through its [`LOAD_ENTRY`] when it
/// exports one.
///
/// # Errors
///
/// [`Error::Metadata`] for a directory that holds neither form or an unreadable file; a driver's
/// or the library's refusal.
pub fn load(
    background: &platform::Background,
    device: &platform::Device,
    directory: &std::path::Path,
) -> Result<Image> {
    let staged = stage(directory)?;
    load_staged(background, device, &staged)
}

/// Compiles `source` (named by package files) with `constants` for the installed context's device,
/// or finds it in the cache: under a meta context it records the module, under a launching context
/// it is the module the context's generation loaded. Its key is computed from the digests the
/// context's generation holds of the files it names ([`crate::Generation::with_sources`]), and
/// what the key stands for is remembered for the compile job and for a generation of other kernel
/// sources ([`crate::Generation::replaced`]).
///
/// # Errors
///
/// [`Error::NoContext`] when no context is installed; [`Error::Compile`] when the context knows
/// no device to compile for, two constants share a name, or the generation's kernel sources hold
/// no file the source names; [`Error::MissingModule`] when a launching context's generation did
/// not load the module.
pub(crate) fn module_named(
    source: &Source<String, Vec<KernelFile<String>>>,
    constants: &[Constant<String>],
) -> Result<Module> {
    let context = context::current("a module")?;
    let generation = generation_of(&context, &source.name())?;
    let key = generation.named_key(source, constants)?;
    let pin = remember_once(&generation, &key, source, constants)?;
    reached(&context, generation, key, pin, source.name())
}

/// Resolves the source and constants `message` names: the bytes a package's kernel
/// sent for its module (`hlse::base::module`), which `decode` reads. The context's generation
/// keys each message once and finds every later one by its bytes, so a kernel launched at every
/// step costs one digest of its message, not a decode and a key digest; what the key stands for
/// is remembered for compilation and replacement.
///
/// # Errors
///
/// [`Error::NoContext`], [`Error::Compile`] (including what `decode` refuses of the message), or
/// [`Error::MissingModule`].
pub fn module_message(
    message: &[u8],
    decode: impl FnOnce(
        &[u8],
    ) -> std::result::Result<
        (
            Source<String, Vec<KernelFile<String>>>,
            Vec<Constant<String>>,
        ),
        String,
    >,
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
    let pin = remember_once(&generation, &named.key, &named.source, &named.constants)?;
    reached(
        &context,
        generation,
        named.key.clone(),
        pin,
        named.source.name(),
    )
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
    pin: KernelHandle,
    name: String,
) -> Result<Module> {
    let mut recorder = context.recorder();
    if let Some(reached) = recorder.reached.last_mut() {
        reached.push((key.clone(), pin.clone()));
    } else if recorder.launches.is_some() {
        let range = crate::base::path(&recorder.paths);
        let entry = crate::LaunchKey::direct_module(key.clone());
        if let Some(launches) = recorder.launches.as_mut() {
            // The launch of the module that follows folds into this entry's fingerprint.
            launches.push(crate::LaunchRecord::recorded(
                Cow::Borrowed("launch"),
                entry,
                range,
                (0, 0),
                crate::fingerprint::SEED,
                vec![pin.clone()],
            ));
        }
    }
    drop(recorder);

    // A planning context hands native calls to their modules' plan entries, so it takes the
    // images a launching context takes.
    if context.is_meta() && context.planner().is_none() {
        return Ok(Module {
            key,
            image: None,
            _pin: Some(pin),
        });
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
        _pin: Some(pin),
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
        return plan(&context, module, arguments);
    };
    launch_on_stream(&context, module, grid, arguments, stream)
}

/// Hands a native call to its module's plan entry under a full planning context ([`crate::plan`]),
/// in place of the launch a meta context skips; a workspace-only sizing context and any other
/// meta context run no planning entries.
fn plan(context: &context::Context, module: &Module, arguments: &mut [Arg<'_>]) -> Result<()> {
    let (Some(planner), Some(image)) = (context.planner(), module.image.as_ref()) else {
        return Ok(());
    };
    if !planner.has_scratch() {
        return Ok(());
    }
    image.plan(planner, arguments)
}

/// Whether the forward under the installed context loads modules on a device: a launching
/// context's, and a planning context's, whose native calls reach their modules' plan entries
/// ([`crate::plan`]). A forward that loads none (a profile's, a meta model's) computes over
/// extents alone, and [`workspace`] has no device to answer on there.
///
/// # Errors
///
/// [`Error::NoContext`] when no context is installed.
pub fn loads_modules() -> Result<bool> {
    let context = context::current("asking whether a forward loads modules")?;
    Ok(context.stream().is_some() || context.planner().is_some())
}

/// The bytes of device workspace a launch of the native call in `arguments` takes, which the
/// module's plan entry states for the call's shape on the installed context's device
/// ([`crate::plan`]); zero for a cubin and a module that exports no plan entry. The entry runs
/// nothing here: outside a capture it does its host work for the shape, and under one it reads
/// what an earlier plan of the shape recorded.
///
/// # Errors
///
/// [`Error::NoContext`] when no context is installed; [`Error::Unsupported`] under a meta
/// context that loads no module (a profile's forward, a meta model), which has no device for
/// the entry to size the workspace on; the entry's refusal.
pub fn workspace(module: &Module, arguments: &mut [Arg<'_>]) -> Result<u64> {
    let context = context::current("a call's workspace")?;
    let stream = match (context.stream(), context.planner()) {
        (Some(stream), _) => stream.clone(),
        (None, Some(planner)) => planner.stream().clone(),
        (None, None) => {
            return Err(Error::Unsupported {
                operation: "a native call's workspace",
                reason: format!(
                    "module {} is sized by its plan entry on a device, and a meta context \
                     loads no module",
                    module.key
                ),
            });
        }
    };
    let image = module.image.as_ref().ok_or_else(|| Error::MissingModule {
        name: String::new(),
        key: module.key.to_string(),
    })?;
    let stated = image.workspace(arguments, &stream)?;
    // A planning walk's call states the device state its launches keep, and the most any call
    // of the walk states is what the runner of the walked buckets holds ([`state`]).
    if let Some(planner) = context.planner() {
        planner.note_state(stated.state);
    }
    Ok(stated.workspace)
}

/// The device state the native calls of the forward under the installed context keep from one
/// launch to the next ([`crate::plan`]): a `[bytes]` U8 tensor over the zeroed block the runner
/// computing the forward holds for as long as it lives ([`Context::set_call_state`]), as large
/// as the most any call of its planned buckets stated. A call takes it whole in its state operand
/// and leaves the bytes it used zero again; the runner's launches are ordered on its stream, so
/// they take it in turn. `None` under a meta context (a profile's forward, a planning walk), which
/// launches nothing, and under a context whose runner holds no state.
///
/// # Errors
///
/// [`Error::NoContext`] when no context is installed; the backend's refusal of the tensor.
pub fn state() -> Result<Option<tensor::Tensor>> {
    let context = context::current("a native call's state")?;
    let Some(ordinal) = context.ordinal() else {
        return Ok(None);
    };
    let Some(held) = context.call_state() else {
        return Ok(None);
    };
    let bytes = usize::try_from(held.bytes()).map_err(|_| Error::Unsupported {
        operation: "a native call's state",
        reason: format!("{} bytes exceed the address space", held.bytes()),
    })?;
    crate::backend::retained(
        &held,
        bytes,
        tensor::DType::U8,
        &crate::backend::cuda(ordinal),
    )
    .map(Some)
}

/// The started launch [`finish`] has nothing to wait for: one that ran on the context's stream,
/// or that a meta context computed nothing for.
const INLINE: usize = 0;

/// Starts `module` over `grid` with `arguments` beside the installed context's stream, which
/// goes on at once, and returns what [`finish`] is given to order the stream after it
/// (`torch.cuda.Stream` work joined by an event).
///
/// The launch runs on the context's branch, after everything the stream
/// issued so far; under a capture it is a branch of the graph, joined where it is finished. Its
/// tensors belong to it until then: the caller neither frees nor writes them, and reads what it
/// wrote only after [`finish`]. Every started launch must be finished before the forward's
/// captured segment ends.
///
/// It runs on the context's stream instead, as [`launch`] does, where a branch would break what
/// the stream's order guarantees: inside a cut step's parts (whose kernels run one at a time,
/// [`crate::microbatch`]), and for a launch that reads an offloaded layer (whose slot the stream
/// marks read behind it, [`crate::offload`]). A meta context launches nothing, and a planning
/// one plans the call as [`launch`] does. Either way the result is the same numbers.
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
        plan(&context, module, arguments)?;
        return Ok(INLINE);
    };

    let cut = context.order().is_some();
    let inline = cut || !crate::offload::reads(arguments).is_empty();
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
            hold_operand(operand)?;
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
            folder.launch_arg(argument);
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

    let offloaded = crate::offload::reads(arguments);
    if !offloaded.is_empty() {
        crate::offload::before(&mut context.offload(), &offloaded, stream)?;
    }

    let launched = launch_image(image, grid, arguments, stream);
    if !offloaded.is_empty() && launched.is_ok() {
        crate::offload::after(&mut context.offload(), &offloaded, stream)?;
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
    // Retain leases on every operand uniformly across cubin AND native positional launches so no
    // captured launch can bake an unleased device address.
    for argument in arguments.iter() {
        if let Arg::Read(operand) | Arg::Write(operand) | Arg::Pointer(operand) = argument {
            hold_operand(operand)?;
        }
    }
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

// ---------------------------------------------------------------------------
// Operator dispatch
// ---------------------------------------------------------------------------

/// Calls the operator `O`: the kernel registered at the most specific path that covers the call's
/// key, among the packages the computation in progress entered ([`crate::packages::enter`]),
/// computes it. The installed context must hold a generation, whose modules the launch reaches.
///
/// While the context records a launch table, the call adds one entry: the operator's name and the
/// call's kernel, as the path it resolved to, its kernel's identity and the key of every module
/// its launch reached, under the innermost profiler range, with the bytes the shadow outputs of
/// the tensors it writes take when an update compares it ([`Args::written`]). Two generations whose
/// tables hold the same entries for a bucket launch the same kernels for it. A profiler set on a
/// context places its probe around the call's launches ([`crate::profiler::Profiler`]).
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
    let generation = context.state().kernels.clone();
    let recording = context.recorder().launches.is_some();
    let profiler = context.profiling().profiler.clone();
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
    // boundary (only the bound of what it writes of a tensor it writes part of), and the
    // page-locked bytes its comparison holds at once, are counted only when the table will hold
    // them.
    let shadow = recording.then(|| {
        let bounds = arguments.extents().map(|extents| extents.bounds());
        let mut arguments = arguments.clone();
        let written = arguments.written();
        for operand in &written {
            context::note_written(operand.dtype, operand.dims(), operand.strides());
        }
        let bounds = (0..written.len()).map(|index| {
            bounds
                .as_ref()
                .map(|bounds| bounds.get(index).copied().unwrap_or(0))
        });
        let whole = written
            .into_iter()
            .map(|written| crate::comparison::whole_bytes(written).ok());
        let shadow = crate::comparison::bytes(
            whole
                .zip(bounds)
                .filter_map(|(whole, bound)| Some((whole?, bound))),
        );
        // A call that writes a tensor is compared: its comparison reads back the operands its
        // spans name, one after another, and the pending differences.
        let comparison = match shadow {
            0 => 0,
            _ => crate::comparison::readback_bytes(
                arguments
                    .extents()
                    .map_or(0, crate::comparison::spans_read_bytes),
            ),
        };
        (shadow, comparison)
    });

    // The call's key and the innermost range's path name the probe around its launches. Ranges
    // keep their paths only while the context records a launch table, as a capture does: a
    // profiler of a context that records none (a shadow rank's eager forward) is given the key
    // and an empty path.
    let probe = match (&profiler, context.stream()) {
        (Some(profiler), Some(stream)) => {
            let range = crate::base::path(&context.recorder().paths);
            profiler
                .launch(O::NAME, &key, &range, stream)
                .map_err(|source| refused(Error::Probe(source)))?
                .map(|site| (profiler, stream.clone(), site))
        }
        _ => None,
    };

    if recording {
        let mut recorder = context.recorder();
        recorder.reached.push(Vec::new());
        recorder.folding.push(crate::fingerprint::SEED);
    }
    let launched = match arguments.list() {
        Some(listed) => packages
            .launch(&key, &listed, arguments.extents())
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
                shadow.unwrap_or((0, 0)),
            );
        } else {
            let mut recorder = context.recorder();
            let _ = recorder.reached.pop();
            let _ = recorder.folding.pop();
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
/// reaches from now on are its, until [`end_call`], and a profiler set on the context places its
/// probe before the call's launches, as [`call`] does for its own calls, under the
/// operator the key names ([`crate::profiler::Profiler::launch`]). Calls nest: each [`end_call`] ends the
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
    let profiler = context.profiling().profiler.clone();
    let range = crate::base::path(&context.recorder().paths);

    // Launch the probe BEFORE mutating `reached`/`folding`/`sites` so a probe failure never leaves
    // unmatched stack entries when the caller skips `end_call`.
    let operator = key.split('/').next().unwrap_or(key);
    let site = match (profiler, context.stream()) {
        (Some(profiler), Some(stream)) => profiler
            .launch(operator, key, &range, stream)
            .map(|site| site.map(|site| (profiler, stream.clone(), site)))
            .map_err(|source| Error::Launch {
                operator: Cow::Owned(operator.to_owned()),
                key: key.to_owned(),
                source: Box::new(Error::Probe(source)),
            })?,
        _ => None,
    };

    {
        let mut recorder = context.recorder();
        if recorder.launches.is_some() {
            recorder.reached.push(Vec::new());
            recorder.folding.push(crate::fingerprint::SEED);
        }
    }
    context.profiling().sites.push(site);
    Ok(())
}

/// Whether the context installed on this thread records a launch table: the calls made now
/// state what their comparison's shadow outputs take ([`end_call`]).
pub fn recording() -> bool {
    context::installed().is_some_and(|context| context.recorder().launches.is_some())
}

/// Ends the call [`begin_call`] began, which resolved to the kernel `identity` registered at
/// `path`: while the context records a launch table, the call adds the entry [`call`] adds for
/// its own calls, under the operator its path names, and the probe its beginning placed gets its
/// stamp behind the call's launches.
///
/// The caller's host compares the call and states what that comparison takes: `shadow`, the
/// bytes its shadow outputs carve from the comparison region ([`crate::comparison::bytes`]), and
/// `read`, the most bytes one read-back the host makes in comparing it stages at once from the
/// page-locked staging reserved for the diagnostic forward, each read returned before the next.
/// The entry's [`crate::LaunchRecord::comparison_bytes`] is that read or the read of the pending
/// differences, which follows it ([`crate::comparison::readback_bytes`]); a call whose
/// comparison carves no shadow output writes no tensor, is not compared, and states none.
///
/// # Errors
///
/// [`Error::Launch`] when the probe's stamp cannot be launched.
pub fn end_call(path: &str, identity: &str, (shadow, read): (u64, u64)) -> Result<()> {
    let Some(context) = context::installed() else {
        return Ok(());
    };
    let operator = path.split('/').next().unwrap_or(path);
    if context.recorder().launches.is_some() {
        let comparison = match shadow {
            0 => 0,
            _ => crate::comparison::readback_bytes(read),
        };
        record(
            &context,
            Cow::Owned(operator.to_owned()),
            (path, identity),
            (shadow, comparison),
        );
    }

    let site = context.profiling().sites.pop().flatten();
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
/// `context` is recording, with the modules its launch reached, the bytes `shadow` its
/// comparison's shadow outputs take and the page-locked bytes `comparison` its comparison holds
/// at once ([`crate::LaunchRecord::comparison_bytes`]).
fn record(
    context: &Context,
    operator: Cow<'static, str>,
    (path, identity): (&str, &str),
    (shadow, comparison): (u64, u64),
) {
    let mut recorder = context.recorder();
    let reached = recorder.reached.pop().unwrap_or_default();
    let print = recorder.folding.pop().unwrap_or(crate::fingerprint::SEED);
    let range = crate::base::path(&recorder.paths);

    let mut module_keys = Vec::with_capacity(reached.len());
    let mut pins = Vec::with_capacity(reached.len());
    for (key, pin) in reached {
        module_keys.push(key);
        pins.push(pin);
    }
    let entry = crate::LaunchKey::registered(path, identity, module_keys);
    // The call's fingerprint is its own and its nested calls': an inner call folds into its
    // enclosing call's too, so the outer entry states every launch it caused.
    let nested = recorder.folding.last().copied();
    if let (Some(outer), Some(top)) = (nested, recorder.folding.last_mut()) {
        *top = crate::fingerprint::fold(outer, print);
    }
    if let Some(launches) = recorder.launches.as_mut() {
        launches.push(crate::LaunchRecord::recorded(
            operator,
            entry,
            range,
            (shadow, comparison),
            print,
            pins,
        ));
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
        fn launch(
            &self,
            key: &str,
            arguments: &[Argument<'_>],
            _: Option<&dyn crate::Extents>,
        ) -> Result<String> {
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

    /// A meta context with an empty generation; pair with [`launch_scale`].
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

        let out = crate::Operand::meta(0x1000, tensor::DType::BF16, &[3, 50]);
        call::<Fill>(FillArgs { out }).unwrap();

        // The comparison region holds the differences of every pending pair first, and the
        // shadow output then takes the tensor's bytes after them.
        let table = context.take_launches();
        assert_eq!(table.len(), 1);
        assert_eq!(
            table[0].shadow_bytes,
            crate::comparison::DIFFERENCES_AREA + 3 * 50 * 2
        );
        // A call whose arguments name no spans reads back only its pending differences, at most
        // the differences area, when it is compared.
        assert_eq!(
            table[0].comparison_bytes,
            crate::comparison::DIFFERENCES_AREA
        );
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
            .map(|record| record.fingerprint)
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
        assert_eq!(table[0].operator, "scale");
        assert_eq!(
            table[0].key,
            crate::LaunchKey::registered("scale", "package", Vec::new())
        );
    }

    #[test]
    fn begin_and_end_call_record_dynamic_operator_without_leaking() {
        let context = Context::meta(None);
        context.record_launches();
        let _guard = context.enter();

        let path = format!("custom_op_{}/decode", 42);
        begin_call(&path).unwrap();
        end_call(&path, "package", (0, 0)).unwrap();

        let table = context.take_launches();
        assert_eq!(table.len(), 1);
        assert_eq!(table[0].operator, "custom_op_42");
        assert!(matches!(table[0].operator, Cow::Owned(_)));
        assert_eq!(
            table[0].key,
            crate::LaunchKey::registered("custom_op_42/decode", "package", Vec::new())
        );
    }

    /// A call its host ends states the page-locked bytes its host's comparison of it stages at
    /// once: the host's largest read-back in whole allocation units, or the read of the pending
    /// differences when that is larger. A call that carves no shadow output is not compared.
    #[test]
    fn a_call_its_host_ends_states_the_read_backs_of_its_comparison() {
        let context = Context::meta(None);
        context.record_launches();
        let _guard = context.enter();

        // A read of 70 000 bytes takes 274 units of 256 bytes, more than the differences area of
        // 4096 pairs of 8 bytes; a read of 16 bytes takes less than that area.
        for (path, (shadow, read)) in [
            ("large/decode", (512, 70_000)),
            ("small/decode", (512, 16)),
            ("unwritten/decode", (0, 70_000)),
        ] {
            begin_call(path).unwrap();
            end_call(path, PACKAGE, (shadow, read)).unwrap();
        }

        let table = context.take_launches();
        let staged: Vec<u64> = table.iter().map(|entry| entry.comparison_bytes).collect();
        assert_eq!(
            staged,
            [70_144, crate::comparison::DIFFERENCES_AREA, 0],
            "{table:?}"
        );
    }

    #[test]
    fn catalog_reclaims_compile_keys_only_after_handles_drop() {
        let build = builder::Build::new("tc", "sm_100a", "NVIDIA GB200");
        let sources = crate::sources::Sources::of([(
            "ephemeral",
            "ephemeral_op.py",
            "@triton.jit\ndef ephemeral_k(): pass\n",
        )]);
        let context = Context::meta(None);
        context.set_kernels(Arc::new(
            Generation::new(1)
                .with_build(Arc::new(build))
                .with_sources(Arc::new(sources)),
        ));
        let _guard = context.enter();

        let source = Source::Triton {
            module: "ephemeral_op".to_owned(),
            kernel: "ephemeral_k".to_owned(),
            files: vec![KernelFile {
                path: "ephemeral_op.py".to_owned(),
                package: "ephemeral".to_owned(),
                file: "ephemeral_op.py".to_owned(),
            }],
        };
        let module = super::module_named(&source, &[]).unwrap();
        let key = module.key().clone();
        assert!(super::request(&key).is_some());
        // Live `Module` handle keeps the entry pinned against reclamation.
        assert_eq!(
            crate::compute::catalog().prune_unpinned(std::slice::from_ref(&key)),
            0
        );
        assert!(super::request(&key).is_some());

        // Dropping the last handle allows atomic reclamation.
        drop(module);
        assert_eq!(
            crate::compute::catalog().prune_unpinned(std::slice::from_ref(&key)),
            1
        );
        assert!(super::request(&key).is_none());
        assert_eq!(
            crate::compute::catalog().prune_unpinned(std::slice::from_ref(&key)),
            0
        );
    }
}

// ---------------------------------------------------------------------------
// Profiler ranges
// ---------------------------------------------------------------------------

/// A range entered with [`enter`], whose exit is a call of its own.
pub struct Range {
    profiler: std::sync::Arc<dyn Profiler>,
    stream: Stream,
    instance: u32,
    class: String,
    path: String,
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
    let profiler = context.profiling().profiler.clone();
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
        class: function.to_owned(),
        path: String::new(),
    }))
}

impl Range {
    /// Exits the range: the profiler's point at its exit.
    ///
    /// # Errors
    ///
    /// [`Error::Range`] when the profiler could not launch its point.
    pub fn exit(self) -> crate::Result<()> {
        let Range {
            profiler,
            stream,
            instance,
            class,
            path,
        } = self;
        profiler
            .exit(instance, &stream)
            .map_err(|source| Error::Range {
                class,
                path,
                source,
            })
    }
}

#[cfg(test)]
mod started_tests {
    use builder::{Build, File, Key};
    use hlse::compute::Source;

    use super::{Arg, Module, finish, start};
    use crate::kernel::{LaunchGrid, Operand};
    use crate::{Context, Error};

    /// A module as a meta context holds one: its key alone.
    fn module() -> Module {
        const FILES: &[File] = &[File {
            path: "fill.py",
            text: "@triton.jit\ndef fill(out_ptr): pass\n",
        }];
        let source: Source<&'static str, &'static [File]> = Source::Triton {
            files: FILES,
            module: "fill",
            kernel: "fill",
        };
        let build = Build::new("t", "sm_100a", "NVIDIA GB200");
        Module {
            key: Key::new(&source, &[], &build).unwrap(),
            image: None,
            _pin: None,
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

        let out = Operand::meta(0x1000, tensor::DType::F32, &[4, 8]);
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
