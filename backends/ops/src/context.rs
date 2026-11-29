//! Execution context, kernel generations, collective groups, input buffer, and CUDA graph capture.

use std::any::Any;
use std::borrow::Cow;
use std::cell::RefCell;
use std::collections::{BTreeMap, HashMap};
use std::marker::PhantomData;
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, MutexGuard, PoisonError};
use std::time::{Duration, Instant};

use compile::{Build, Key};
use platform::nccl::{Communicator, SymmetricHeap};
use platform::{
    Capture, CaptureMode, CaptureStatus, DeviceRange, Event, EventFlags, Function, Graph,
    GraphExec, GraphNodeKind, Issued, Keeper, Lease, Point, Retarget, Stream,
};
use tensor::Tensor;
use tensor::backend::Recording;

use crate::base::{
    ALIGNMENT, Allocation, Allocator, ExchangeTransport, ExpertLoad, HostWork, Meet, Profiler,
};
use crate::kernel::Image;
use crate::sources::Sources;
use crate::{Error, Result};

// ---------------------------------------------------------------------------
// Kernel generation
// ---------------------------------------------------------------------------

/// The process's device build, once set ([`set_build`]).
static BUILD: Mutex<Option<Arc<Build>>> = Mutex::new(None);

/// The kernel sources every generation made from now on starts from ([`set_sources`]).
static SOURCES: Mutex<Option<Arc<Sources>>> = Mutex::new(None);

/// Sets the kernel sources every generation made from now on starts from
/// ([`Generation::new`]): those of the packages the process serves. A generation already made
/// keeps its own, and a generation of other kernel sources is made with them
/// ([`Generation::with_sources`]).
pub fn set_sources(sources: Arc<Sources>) {
    *SOURCES.lock().unwrap_or_else(PoisonError::into_inner) = Some(sources);
}

/// Sets the build every generation made from now on starts from ([`Generation::new`]); a
/// generation already made keeps its own.
pub fn set_build(build: Arc<Build>) {
    *BUILD.lock().unwrap_or_else(PoisonError::into_inner) = Some(build);
}

/// Whether a build was set ([`set_build`]).
pub fn has_build() -> bool {
    BUILD
        .lock()
        .unwrap_or_else(PoisonError::into_inner)
        .is_some()
}

/// The kernels one runner may launch: the compiled modules and sources its package calls reach.
///
/// Built once and then read-only; an update builds the successor with [`Self::next`] and hands
/// it to the runner at a step boundary.
pub struct Generation {
    number: u64,
    /// The modules this generation loaded, by key ([`crate::compute::module`]).
    modules: HashMap<Key, Arc<Image>>,
    /// What a module's key is computed against: the toolchain and the device this generation's
    /// modules are compiled for.
    build: Option<Arc<Build>>,
    /// The kernel sources the packages' kernels name their files in ([`Sources`]): what the key of
    /// a module of a package's kernel is computed from.
    sources: Arc<Sources>,
    /// The keys of the modules packages' kernels named under this generation, by the message
    /// that named each ([`Self::message_key`]). A key is a function of the message, `build` and
    /// `sources` alone, so the memo is this generation's own: it starts empty whenever either
    /// is set and in every successor, and goes with the generation.
    message_keys: MessageKeys,
}

/// The module keys of the messages packages' kernels sent under one generation
/// ([`Generation::message_key`]): each message's entry under the XXH3 digest of its bytes, the
/// bytes kept to tell two messages of one digest apart.
#[derive(Default)]
struct MessageKeys(Mutex<HashMap<u64, Vec<Arc<MessageKey>>>>);

/// What one message a package's kernel sent names under a generation: the source and constants it
/// decodes to, and the key of their module.
pub(crate) struct MessageKey {
    message: Box<[u8]>,
    pub(crate) key: Key,
    pub(crate) source: crate::dispatch::Named,
    pub(crate) constants: Vec<(String, compile::Value)>,
}

impl Generation {
    /// The generation numbered `number`, keying its packages' kernels by the process's build
    /// ([`set_build`]) and kernel sources ([`set_sources`]) and holding no module yet.
    pub fn new(number: u64) -> Self {
        let build = BUILD.lock().unwrap_or_else(PoisonError::into_inner).clone();
        let sources = SOURCES
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .clone()
            .unwrap_or_default();
        Self {
            number,
            modules: HashMap::new(),
            build,
            sources,
            message_keys: MessageKeys::default(),
        }
    }

    /// This generation with its modules' keys computed against `build`.
    #[must_use]
    pub fn with_build(mut self, build: Arc<Build>) -> Self {
        self.build = Some(build);
        self.message_keys = MessageKeys::default();
        self
    }

    /// This generation with `sources` as the kernel sources its packages' kernels name their
    /// files in.
    #[must_use]
    pub fn with_sources(mut self, sources: Arc<Sources>) -> Self {
        self.sources = sources;
        self.message_keys = MessageKeys::default();
        self
    }

    /// The kernel sources this generation compiles its packages' kernels from.
    pub fn sources(&self) -> &Arc<Sources> {
        &self.sources
    }

    /// This generation with `modules` loaded beside the ones it holds, by key.
    #[must_use]
    pub fn with_modules(mut self, modules: impl IntoIterator<Item = (Key, Arc<Image>)>) -> Self {
        self.modules.extend(modules);
        self
    }

    /// This generation without the modules of `keys`: what a successor made with [`Self::next`]
    /// drops of its predecessor's modules once none of its launches reaches them, so a superseded
    /// module is not kept loaded by every later generation.
    #[must_use]
    pub fn without_modules<'k>(mut self, keys: impl IntoIterator<Item = &'k Key>) -> Self {
        for key in keys {
            self.modules.remove(key);
        }
        self
    }

    /// Computes the compile-cache key of `source` with `constants` for this generation's build.
    pub(crate) fn module_key<S: AsRef<str>, F: AsRef<[compile::File<S>]>>(
        &self,
        source: &compile::Source<S, F>,
        constants: &[(S, compile::Value)],
    ) -> Result<Key> {
        let build = self.build.as_ref().ok_or_else(|| {
            Error::Compile(format!(
                "{}: the context's generation states no device a module is compiled for",
                source.name()
            ))
        })?;
        Key::new(source, constants, build).map_err(|error| Error::Compile(error.to_string()))
    }

    /// Computes the compile-cache key of the source a package names, `source`, with `constants`
    /// for this generation's build: the digest of each file it names, as this generation's
    /// kernel sources hold it, in place of the file's text.
    pub(crate) fn named_key(
        &self,
        source: &crate::dispatch::Named,
        constants: &[(String, compile::Value)],
    ) -> Result<Key> {
        let build = self.build.as_ref().ok_or_else(|| {
            Error::Compile(format!(
                "{}: the context's generation states no device a module is compiled for",
                source.name()
            ))
        })?;
        let mut files = Vec::with_capacity(source.files.len());
        for file in &source.files {
            let text = self.sources.file(&file.package, &file.file)?;
            files.push((file.path.as_str(), text.digest.clone()));
        }
        Key::of(
            (source.kind, &source.module, source.kernel.as_deref()),
            &files,
            constants,
            build,
        )
        .map_err(|error| Error::Compile(error.to_string()))
    }

    /// The compile request of the source a package names, `source`, with `constants`, under
    /// `key`: the texts of the files it names, as this generation's kernel sources hold them.
    pub(crate) fn named_request(
        &self,
        key: &Key,
        source: &crate::dispatch::Named,
        constants: &[(String, compile::Value)],
    ) -> Result<compile::Request> {
        let mut files = Vec::with_capacity(source.files.len());
        for file in &source.files {
            let text = self.sources.file(&file.package, &file.file)?;
            files.push(compile::File {
                path: Cow::Owned(file.path.clone()),
                text: Cow::Owned(text.text.to_string()),
            });
        }
        let module: Cow<'static, str> = Cow::Owned(source.module.clone());
        let source = match (source.kind, &source.kernel) {
            (compile::Kind::Triton, Some(kernel)) => compile::Source::Triton {
                files,
                module,
                kernel: Cow::Owned(kernel.clone()),
            },
            (compile::Kind::Triton, None) => {
                return Err(Error::Compile(format!(
                    "the Triton program {module} names no kernel"
                )));
            }
            (compile::Kind::CuteDsl, _) => compile::Source::CuteDsl { files, module },
            (compile::Kind::Nvcc, _) => compile::Source::Cuda { files, module },
        };
        Ok(compile::Request {
            key: key.clone(),
            source,
            constants: constants
                .iter()
                .map(|(name, value)| (Cow::Owned(name.clone()), value.clone()))
                .collect(),
        })
    }

    /// The modules of `keys` this generation computes under other keys: for each key a call of
    /// a package's kernel computed under another generation ([`crate::compute::module_named`]),
    /// the key the same call computes under this generation's kernel sources, where it differs,
    /// with what it stands for remembered ([`crate::compute::request`]). A key of a source no
    /// changed file of these sources names, and one of a source the base holds the text of, keeps
    /// its key and is left out.
    ///
    /// Every launch a captured graph bakes in follows from its call's arguments and from the
    /// metadata of the module the call reached, so a graph of the serving generation computes
    /// this generation's call once each of its kernel nodes launches the module of the key mapped
    /// here ([`crate::kernel::Image::replacement`]).
    ///
    /// # Errors
    ///
    /// [`Error::Compile`] when a remembered call names a file these sources do not hold.
    pub fn replaced<'k>(
        &self,
        keys: impl IntoIterator<Item = &'k Key>,
    ) -> Result<BTreeMap<Key, Key>> {
        let mut replaced = BTreeMap::new();
        for key in keys {
            let Some((source, constants)) = crate::dispatch::named(key) else {
                continue;
            };
            let next = self.named_key(&source, &constants)?;
            if next != *key {
                let request = self.named_request(&next, &source, &constants)?;
                crate::dispatch::remember_named(&next, request, (source, constants));
                replaced.insert(key.clone(), next);
            }
        }
        Ok(replaced)
    }

    /// The GPU target this generation compiles its modules for, if its build names one.
    pub(crate) fn target(&self) -> Result<Option<compile::Target>> {
        let build = self.build.as_ref().ok_or_else(|| {
            Error::Compile(
                "the context's generation states no device a module is compiled for".to_owned(),
            )
        })?;
        Ok(compile::Target::named(&build.target).ok())
    }

    /// The module of `key` this generation loaded.
    pub fn module(&self, key: &Key) -> Option<Arc<Image>> {
        self.modules.get(key).cloned()
    }

    /// The keys of every module this generation loaded.
    pub fn module_keys(&self) -> impl Iterator<Item = &Key> {
        self.modules.keys()
    }

    /// The generation's number, which graph capture and release carry.
    pub const fn number(&self) -> u64 {
        self.number
    }

    /// Whether every module the launch entry `key` of `operator` names is loaded in this
    /// generation: the entry of a call ([`crate::call`]) is the path it resolved to, its kernel's
    /// identity and the key of every module its launch reached. A kernel of the deployment's
    /// module (identity [`crate::PACKAGE`]) is the module's, registered at any path of any
    /// operator, the operators the module itself declares among them, so its entry is held once
    /// its modules are; a kernel of any other identity is held only where this generation's
    /// registry covers the operator.
    pub fn contains(&self, operator: &str, key: &str) -> bool {
        self.resolves(operator, key)
            && key
                .split(' ')
                .skip(2)
                .all(|word| Key::parse(word).is_ok_and(|key| self.modules.contains_key(&key)))
    }

    /// The loaded images a launch of `operator` with the launch entry `key` runs: the modules
    /// the entry names that this generation loaded, in the entry's order.
    pub fn images(&self, operator: &str, key: &str) -> Vec<Arc<Image>> {
        if !self.resolves(operator, key) {
            return Vec::new();
        }
        key.split(' ')
            .skip(2)
            .filter_map(|word| Key::parse(word).ok())
            .filter_map(|key| self.modules.get(&key).cloned())
            .collect()
    }

    /// Whether a call of `operator` with the launch entry `key` resolves to a package kernel or a
    /// direct compiled module launch (`"launch module <key>"`).
    fn resolves(&self, _operator: &str, key: &str) -> bool {
        matches!(key.split(' ').nth(1), Some(crate::PACKAGE | "module"))
    }

    /// The generation numbered `number` with this one's build, sources, and modules: what an
    /// update adds its modules to ([`Self::with_modules`]) and drops the ones it supersedes from
    /// ([`Self::without_modules`]).
    pub fn next(&self, number: u64) -> Generation {
        Generation {
            number,
            modules: self.modules.clone(),
            build: self.build.clone(),
            sources: Arc::clone(&self.sources),
            message_keys: MessageKeys::default(),
        }
    }

    /// The key of the module `message` names, the bytes a package's kernel sent for it
    /// (`evoserve::base::module`), as [`Self::named_key`] computes it of the source and constants
    /// `decode` reads of the message; with them.
    ///
    /// A kernel sends the same message at every launch, and the key is a function of the message,
    /// this generation's build and its sources: the first message of its bytes is decoded and
    /// keyed, and every later one is found by the XXH3 digest of its bytes and the bytes
    /// themselves. That replaces a decode and a key digest over the source's files at each
    /// launch of a step with one digest of the message.
    ///
    /// # Errors
    ///
    /// What `decode` refuses of the message; what [`Self::named_key`] refuses of its source.
    pub(crate) fn message_key(
        &self,
        message: &[u8],
        decode: impl FnOnce(&[u8]) -> Result<(crate::dispatch::Named, Vec<(String, compile::Value)>)>,
    ) -> Result<Arc<MessageKey>> {
        let digest = xxhash_rust::xxh3::xxh3_64(message);
        let found = self
            .message_keys
            .0
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .get(&digest)
            .and_then(|entries| {
                entries
                    .iter()
                    .find(|entry| *entry.message == *message)
                    .map(Arc::clone)
            });
        if let Some(found) = found {
            return Ok(found);
        }

        // Keyed outside the lock: two threads that key one message at once compute the same key,
        // and the second entry is never found (the first stands before it).
        let (source, constants) = decode(message)?;
        let key = self.named_key(&source, &constants)?;
        let entry = Arc::new(MessageKey {
            message: message.into(),
            key,
            source,
            constants,
        });
        self.message_keys
            .0
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .entry(digest)
            .or_default()
            .push(Arc::clone(&entry));
        Ok(entry)
    }
}

impl std::fmt::Debug for Generation {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter
            .debug_struct("Generation")
            .field("number", &self.number)
            .field("modules", &self.modules.len())
            .finish()
    }
}

#[cfg(test)]
mod generation_tests {
    use std::sync::Arc;

    use super::Generation;
    use crate::compute::{Named, NamedFile, Sources};

    /// A generation of other kernel sources computes another key for exactly the calls whose
    /// source names a changed file, the same key for every other call, and remembers what each
    /// new key stands for: the changed file's text.
    #[test]
    fn a_generation_of_other_sources_replaces_the_keys_of_the_changed_files() {
        let build = Arc::new(compile::Build {
            toolchain: "t".to_owned(),
            target: "sm_100a".to_owned(),
            device: "NVIDIA GB200".to_owned(),
        });
        let serving = Arc::new(
            Generation::new(1)
                .with_build(Arc::clone(&build))
                .with_sources(Arc::new(Sources::of([
                    ("kernels", "a.py", "one"),
                    ("kernels", "b.py", "two"),
                ]))),
        );
        let named = |file: &str| Named {
            kind: compile::Kind::Triton,
            module: "m".to_owned(),
            kernel: Some("k".to_owned()),
            files: vec![NamedFile {
                path: "m.py".to_owned(),
                package: "kernels".to_owned(),
                file: file.to_owned(),
            }],
        };
        let context = crate::Context::meta(None);
        context.set_kernels(Arc::clone(&serving));
        let (kept_a, kept_b) = {
            let _guard = context.enter();
            (
                crate::compute::module_named(&named("a.py"), &[]).unwrap(),
                crate::compute::module_named(&named("b.py"), &[]).unwrap(),
            )
        };

        let next = serving.next(2).with_sources(Arc::new(Sources::of([
            ("kernels", "a.py", "one, edited"),
            ("kernels", "b.py", "two"),
        ])));
        let replaced = next.replaced([kept_a.key(), kept_b.key()]).unwrap();
        assert_eq!(replaced.len(), 1);
        let edited = &replaced[kept_a.key()];
        assert_ne!(edited, kept_a.key());
        let request = crate::compute::request(edited).unwrap();
        assert_eq!(request.source.files()[0].text, "one, edited");
    }

    /// A module message is keyed as the source and constants it names are, under the generation
    /// of the context it is sent under: the same message keeps its key at every launch under one
    /// generation, takes the edited file's key under a generation of other sources, and what its
    /// key stands for is remembered again once forgotten.
    #[test]
    fn a_module_message_takes_the_key_of_its_source_under_each_generation() {
        let build = Arc::new(compile::Build {
            toolchain: "t".to_owned(),
            target: "sm_100a".to_owned(),
            device: "NVIDIA GB200".to_owned(),
        });
        let serving = Arc::new(
            Generation::new(1)
                .with_build(Arc::clone(&build))
                .with_sources(Arc::new(Sources::of([("kernels", "c.py", "three")]))),
        );
        let named = Named {
            kind: compile::Kind::Triton,
            module: "m".to_owned(),
            kernel: Some("k".to_owned()),
            files: vec![NamedFile {
                path: "m.py".to_owned(),
                package: "kernels".to_owned(),
                file: "c.py".to_owned(),
            }],
        };
        let constants = vec![("BLOCK".to_owned(), compile::Value::Integer(64))];
        // The message's bytes stand for the source and constants above, as a package's encoding
        // of them would.
        let message = b"m.k over kernels/c.py, BLOCK 64";
        let decode = |bytes: &[u8]| {
            assert_eq!(bytes, message);
            Ok((named.clone(), constants.clone()))
        };

        let keyed = |generation: &Arc<Generation>| {
            let context = crate::Context::meta(None);
            context.set_kernels(Arc::clone(generation));
            let _guard = context.enter();
            let first = crate::compute::module_message(message, decode).unwrap();
            let again = crate::compute::module_message(message, decode).unwrap();
            let by_source = crate::compute::module_named(&named, &constants).unwrap();
            assert_eq!(first.key(), again.key());
            assert_eq!(first.key(), by_source.key());
            first.key().clone()
        };
        let served = keyed(&serving);

        let edited = Arc::new(serving.next(2).with_sources(Arc::new(Sources::of([(
            "kernels",
            "c.py",
            "three, edited",
        )]))));
        let replaced = keyed(&edited);
        assert_ne!(replaced, served);
        assert_eq!(
            crate::compute::request(&replaced).unwrap().source.files()[0].text,
            "three, edited"
        );

        crate::compute::Module::forget_requests(std::slice::from_ref(&served));
        assert!(crate::compute::request(&served).is_none());
        assert_eq!(keyed(&serving), served);
        assert_eq!(
            crate::compute::request(&served).unwrap().source.files()[0].text,
            "three"
        );
    }

    /// A message that does not decode is refused with what its decoding refuses.
    #[test]
    fn a_module_message_that_does_not_decode_is_refused() {
        let generation = Arc::new(Generation::new(1).with_build(Arc::new(compile::Build {
            toolchain: "t".to_owned(),
            target: "sm_100a".to_owned(),
            device: "NVIDIA GB200".to_owned(),
        })));
        let context = crate::Context::meta(None);
        context.set_kernels(generation);
        let _guard = context.enter();

        let refused = crate::compute::module_message(b"?", |_| Err("truncated".to_owned()))
            .err()
            .map(|error| error.to_string())
            .unwrap_or_default();
        assert!(refused.contains("truncated"), "{refused}");
    }

    /// A kernel the deployment's module registers is held by a generation whose registry covers
    /// none of its operator, an operator the module declares itself, once the modules its launch
    /// reached are loaded; an entry of another identity is not.
    #[test]
    fn a_generation_holds_the_kernels_of_the_deployment_module() {
        let generation = Generation::new(1);
        let unloaded = "a".repeat(64);

        assert!(generation.contains("hc_expand", "hc_expand package"));
        assert!(generation.contains("range_marker", "range_marker/attention package"));
        assert!(!generation.contains("hc_expand", &format!("hc_expand package {unloaded}")));
        assert!(!generation.contains("launch", &format!("launch module {unloaded}")));
        assert!(!generation.contains("hc_expand", "hc_expand built-in"));
        assert!(
            generation
                .images("hc_expand", "hc_expand package")
                .is_empty()
        );
    }
}

// ---------------------------------------------------------------------------
// Collective group
// ---------------------------------------------------------------------------

/// The priority of a group's side stream: the driver clamps it to the device's highest.
///
/// A started collective's kernels are small and everything on the forward's stream waits for
/// them sooner or later, so they take an SM as soon as one frees instead of queueing behind a
/// whole projection.
const SIDE_PRIORITY: i32 = -5;

/// How many started collectives a group keeps an end event for.
///
/// The events are taken in turn. A collective started after sixteen others that are not yet
/// finished takes the first one's event again, and finishing the first then waits for the later
/// one, which is later on the same side stream: the order still holds.
const ENDS: usize = 16;

/// A rank's NCCL communicator, with the side stream its started collectives run on.
///
/// Execution creates one group per communicator and sets it on the contexts of the runners that
/// share it ([`Context::set_group`]); a context beside one of them for a capture on another
/// thread takes a group beside it ([`Group::beside`]), over the same communicator with a side
/// stream of its own. The communicator may be called from one thread at a time,
/// which the one worker thread of a device already keeps; the lock states it in the type, so
/// that contexts sharing a group move to their device's thread with their runners.
///
/// Dropping the last group over a communicator leaks the communicator, as dropping a
/// [`Communicator`] does: its owner destroys it in an orderly end with [`Group::destroy`].
/// Lock-free intra-process pre-launch step barrier aligning local TP ranks right before
/// `cuGraphLaunch` to eliminate host-dispatch stagger at the first collective of each step.
///
/// Packs monotonic `(step + 1)` in the upper 56 bits and the arrived rank count in the lower 8
/// bits, with a bounded 2 ms spin timeout so a diverging rank can never deadlock peers.
pub struct StepBarrier {
    ranks: u32,
    state: AtomicU64,
}

impl StepBarrier {
    /// Creates a barrier expecting `ranks` local participants per step.
    #[must_use]
    pub fn new(ranks: usize) -> Self {
        Self {
            ranks: u32::try_from(ranks.min(255)).unwrap_or(1),
            state: AtomicU64::new(0),
        }
    }

    /// Waits briefly until all local ranks reach `step` (or a newer step supersedes it).
    pub fn arrive(&self, step: u64) {
        if self.ranks <= 1 {
            return;
        }
        let target = u64::from(self.ranks);
        let tag_step = step.wrapping_add(1) & 0x00FF_FFFF_FFFF_FFFF;
        let tag = tag_step << 8;

        loop {
            let cur = self.state.load(Ordering::Acquire);
            let cur_step = cur >> 8;
            let next = if cur_step == tag_step {
                cur.saturating_add(1)
            } else if cur_step < tag_step {
                tag | 1
            } else {
                return;
            };
            if self
                .state
                .compare_exchange_weak(cur, next, Ordering::AcqRel, Ordering::Acquire)
                .is_ok()
            {
                if (next & 0xFF) >= target {
                    return;
                }
                break;
            }
        }

        // Spin tightly for up to 2 ms; normal TP4 host stagger is 50-500 us.
        let deadline = Instant::now() + Duration::from_millis(2);
        loop {
            let cur = self.state.load(Ordering::Acquire);
            if (cur >> 8) != tag_step || (cur & 0xFF) >= target {
                return;
            }
            if Instant::now() >= deadline {
                return;
            }
            std::hint::spin_loop();
        }
    }
}

pub struct Group {
    communicator: Arc<Mutex<Communicator>>,
    /// The stream a started collective runs on, beside the forward's own, so a module's compute
    /// overlaps the transfer. Inside a capture the events below make it a branch of the graph.
    side: Stream,
    /// Orders the side stream after what the forward's stream issued so far.
    fork: Event,
    /// The end of each started collective, which a forward's stream waits for.
    ends: Vec<Event>,
    /// The end event the next started collective takes, modulo [`ENDS`].
    next: AtomicUsize,
    /// How the group's members on this host meet before each collective launch outside a
    /// capture ([`Group::with_meet`]); `None` for a group whose members need not.
    meet: Option<Meet>,
    /// Optional intra-process pre-launch step barrier aligning local ranks before `cuGraphLaunch`.
    step_barrier: Option<Arc<StepBarrier>>,
}

impl Group {
    /// The group of `communicator`.
    ///
    /// # Errors
    ///
    /// [`Error::Platform`] when the side stream cannot be created on the communicator's device.
    pub fn new(communicator: Communicator) -> Result<Self> {
        let side = Stream::with_priority(communicator.device(), SIDE_PRIORITY)?;

        Ok(Self {
            communicator: Arc::new(Mutex::new(communicator)),
            side,
            fork: Event::new(EventFlags::default()),
            ends: (0..ENDS)
                .map(|_| Event::new(EventFlags::default()))
                .collect(),
            next: AtomicUsize::new(0),
            meet: None,
            step_barrier: None,
        })
    }

    /// Makes `count` streams of `device` at the priority of a group's side stream and leaves them
    /// idle ([`Stream::reserve`]): the side streams of groups made beside serving later
    /// ([`Group::beside`]) reuse them.
    ///
    /// # Errors
    ///
    /// When a stream cannot be created.
    pub fn reserve_side_streams(device: platform::DeviceId, count: usize) -> Result<()> {
        Ok(Stream::reserve(device, SIDE_PRIORITY, count)?)
    }

    /// Attaches a lock-free intra-process pre-launch step barrier to align local ranks before
    /// `cuGraphLaunch`.
    #[must_use]
    pub fn with_step_barrier(mut self, barrier: Arc<StepBarrier>) -> Self {
        self.step_barrier = Some(barrier);
        self
    }

    /// Waits on this group's pre-launch step barrier (if configured) for step `step`.
    pub fn sync_step(&self, step: u64) {
        if let Some(barrier) = &self.step_barrier {
            barrier.arrive(step);
        }
    }

    /// The group whose members on this host call `meet` together before each collective launch
    /// issued outside a capture that waits on its device for the other members (module
    /// documentation): every launch of a group but a finish. Every member issues the group's
    /// collectives in the same order and captures the same ones, so the `n`-th meeting of every
    /// member is the same launch's.
    #[must_use]
    pub fn with_meet(self, meet: Meet) -> Self {
        Self {
            meet: Some(meet),
            ..self
        }
    }

    /// A group over the same communicator with a side stream and events of its own, and no
    /// meeting: what a context beside one of this group's issues through
    /// ([`Context::beside`]). Its started collectives join no stream of this group's, so a
    /// capture on another thread records none of the work this group's forwards issue meanwhile,
    /// and a captured launch holds no device, so it needs no meeting. The communicator's lock
    /// keeps the two groups' calls apart.
    ///
    /// # Errors
    ///
    /// [`Error::Platform`] when the side stream cannot be created on the communicator's device.
    pub fn beside(&self) -> Result<Self> {
        let device = self.communicator().device();
        let side = Stream::with_priority(device, SIDE_PRIORITY)?;

        Ok(Self {
            communicator: Arc::clone(&self.communicator),
            side,
            fork: Event::new(EventFlags::default()),
            ends: (0..ENDS)
                .map(|_| Event::new(EventFlags::default()))
                .collect(),
            next: AtomicUsize::new(0),
            meet: None,
            step_barrier: None,
        })
    }

    /// This rank's index in the communicator and the communicator's member count.
    pub(crate) fn place(&self) -> (u64, u64) {
        let communicator = self.communicator();

        // NCCL reports both as non-negative `int`s.
        (
            u64::try_from(communicator.rank()).unwrap_or(0),
            u64::try_from(communicator.size()).unwrap_or(0),
        )
    }

    /// The communicator, for one call: the collectives of this module, and the point-to-point
    /// operations a runner issues on its own stream. A panic while it was held leaves nothing
    /// half-issued that this type could repair, so a poisoned lock gives the communicator as it
    /// stands.
    pub fn communicator(&self) -> MutexGuard<'_, Communicator> {
        self.communicator
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
    }

    /// Destroys the group's communicator once its side stream completed
    /// ([`Communicator::destroy`]), which releases what NCCL holds for it: its device buffers,
    /// its proxy threads and the host shared memory its ranks on this host exchange through.
    ///
    /// The caller is the communicator's owner in an orderly end: every member destroys its own
    /// after all work of the group retired, and every graph that captured one of its
    /// collectives was destroyed before, since NCCL's destroy waits for those graphs. Each
    /// member destroys without waiting for the others, which it need not meet.
    ///
    /// # Errors
    ///
    /// [`Error::Unsupported`] while a group beside this one ([`Group::beside`]) is still held,
    /// which leaves the communicator to it; the side stream's or NCCL's failure, after which the
    /// communicator's remaining resources are leaked.
    pub fn destroy(self) -> Result<()> {
        self.side.synchronize()?;

        let communicator =
            Arc::into_inner(self.communicator).ok_or_else(|| Error::Unsupported {
                operation: "destroying a group's communicator",
                reason: "a group beside it still holds the communicator".to_owned(),
            })?;
        let communicator = communicator
            .into_inner()
            .unwrap_or_else(PoisonError::into_inner);
        Ok(communicator.destroy()?)
    }

    /// Runs `issue` on the side stream, ordered after everything `stream` issued so far, and
    /// returns the index of the event that marks its end.
    pub(crate) fn start(
        &self,
        stream: &Stream,
        issue: impl FnOnce(&Stream) -> Result<()>,
    ) -> Result<usize> {
        self.fork.record(stream)?;
        self.side.wait_event(&self.fork)?;

        issue(&self.side)?;

        let end = self.next.fetch_add(1, Ordering::Relaxed) % ENDS;
        self.ends[end].record(&self.side)?;
        Ok(end)
    }

    /// Orders `stream` after the started collective `started`.
    pub(crate) fn wait_started(&self, stream: &Stream, started: usize) -> Result<()> {
        let end = self.ends.get(started).ok_or_else(|| Error::Collective {
            collective: "finish",
            problem: format!("{started} names no started collective"),
        })?;
        Ok(stream.wait_event(end)?)
    }

    /// Meets the other members of this group on the host before a collective launch on `stream`,
    /// when the group states a meeting and `stream` is not being captured.
    pub(crate) fn meet_host(&self, stream: &Stream) -> Result<()> {
        match &self.meet {
            Some(meet) if stream.capture_status()? == CaptureStatus::None => meet(),
            _ => Ok(()),
        }
    }
}

// ---------------------------------------------------------------------------
// Started launches
// ---------------------------------------------------------------------------

/// The priority of a context's branch streams: the forward's own, so a started launch shares the
/// device with the forward's kernels as any of them does.
const BRANCH_PRIORITY: i32 = 0;

/// How many streams a branch spreads its started launches over: as many as a forward has
/// outstanding at once (a layer's hyper-connection spread beside its router or its attention's
/// projections, a shared expert beside the routing), so started launches that are outstanding
/// together never queue behind one another.
pub const BRANCH_STREAMS: usize = 4;

/// The streams a launching context's started launches run on beside its own
/// ([`crate::compute::start`]), with the events that order them.
///
/// A started launch is issued on one of the branch's streams after everything the context's
/// stream issued so far (`fork`), and the stream waits for its end when the launch is finished
/// ([`crate::compute::finish`]). A launch reads only what the context's stream issued before it
/// started, never what another started launch writes before that one is finished, so launches
/// that are outstanding together are independent: each goes to the stream with the fewest
/// outstanding launches, and they run at once beside the forward rather than one after another.
/// Under a capture the events make each launch a branch of the captured graph that joins it again
/// where it is finished; outside one they order the streams on the device. The branch is the
/// context's alone: a context beside it or a rehearsal of it makes its own, so two forwards
/// computing at once never share one.
pub(crate) struct Branch {
    sides: Vec<Stream>,
    fork: Event,
    ends: Vec<Event>,
    /// Which end events are taken and by which side, and each side's outstanding launches.
    held: Mutex<Held>,
}

/// The started launches a branch has not finished yet.
struct Held {
    /// For each end event, the side of the outstanding launch that took it.
    ends: Vec<Option<usize>>,
    /// For each side, its outstanding launches.
    sides: Vec<usize>,
}

impl Branch {
    /// A branch of [`BRANCH_STREAMS`] streams on `device`, taken from the idle streams the worker
    /// reserved ([`Context::reserve_branch_streams`]) while any are left.
    fn new(device: platform::DeviceId) -> Result<Self> {
        Ok(Self {
            sides: (0..BRANCH_STREAMS)
                .map(|_| Stream::with_priority(device, BRANCH_PRIORITY))
                .collect::<std::result::Result<_, _>>()?,
            fork: Event::new(EventFlags::default()),
            ends: (0..ENDS)
                .map(|_| Event::new(EventFlags::default()))
                .collect(),
            held: Mutex::new(Held {
                ends: vec![None; ENDS],
                sides: vec![0; BRANCH_STREAMS],
            }),
        })
    }

    fn held(&self) -> MutexGuard<'_, Held> {
        self.held.lock().unwrap_or_else(PoisonError::into_inner)
    }

    /// Runs `issue` on the side with the fewest outstanding launches, ordered after everything
    /// `stream` issued so far, and returns the index of the event that marks its end.
    ///
    /// # Errors
    ///
    /// [`Error::Unsupported`] when [`ENDS`] launches are outstanding already; the driver's
    /// failure to order or issue.
    pub(crate) fn start(
        &self,
        stream: &Stream,
        issue: impl FnOnce(&Stream) -> Result<()>,
    ) -> Result<usize> {
        let mut held = self.held();
        let end = held
            .ends
            .iter()
            .position(Option::is_none)
            .ok_or_else(|| Error::Unsupported {
                operation: "starting a launch",
                reason: format!("{ENDS} started launches are outstanding"),
            })?;
        let side = (0..BRANCH_STREAMS)
            .min_by_key(|&side| held.sides[side])
            .unwrap_or_default();

        self.fork.record(stream)?;
        self.sides[side].wait_event(&self.fork)?;
        issue(&self.sides[side])?;
        self.ends[end].record(&self.sides[side])?;

        held.ends[end] = Some(side);
        held.sides[side] += 1;
        Ok(end)
    }

    /// Orders `stream` after the started launch whose end is `started`.
    pub(crate) fn finish(&self, stream: &Stream, started: usize) -> Result<()> {
        let unstarted = || Error::Unsupported {
            operation: "finishing a started launch",
            reason: format!("{started} names no started launch"),
        };
        let event = self.ends.get(started).ok_or_else(unstarted)?;
        let mut held = self.held();
        // A launch finished twice was ordered already the first time.
        let Some(side) = held.ends.get_mut(started).and_then(Option::take) else {
            return Ok(());
        };
        held.sides[side] -= 1;
        Ok(stream.wait_event(event)?)
    }

    /// Whether a started launch is not finished yet.
    pub(crate) fn outstanding(&self) -> bool {
        self.held().ends.iter().any(Option::is_some)
    }
}

// ---------------------------------------------------------------------------
// Execution context
// ---------------------------------------------------------------------------

thread_local! {
    /// The context installed on this thread, or none.
    static INSTALLED: RefCell<Option<Arc<Context>>> = const { RefCell::new(None) };
}

/// The execution resources of one runner's forwards.
pub struct Context {
    /// The GPU ordinal and the stream of a context that launches; a meta context has neither.
    device: Option<(usize, Stream)>,
    /// Where a forward's tensors take their memory. Shared, because a storage keeps its
    /// allocator to return its block when the tensor drops, on whatever thread that is.
    allocator: Arc<Allocator>,
    /// What changes between and during forwards. Shared with the handle a thread holds while the
    /// context is installed on it ([`Context::enter`]).
    state: Arc<Mutex<State>>,
    /// Whether this is a rehearsal ([`Context::rehearsal`]): it launches, and its collectives and
    /// expert exchanges issue nothing.
    rehearsal: bool,
    /// Whether a launch table is being recorded ([`Context::record_launches`]): read outside the
    /// state's lock by what folds into a call's fingerprint ([`fold_installed`]), which runs for
    /// every kernel operand.
    recording: Arc<AtomicBool>,
    /// The branch its started launches run on, made at the first one ([`Context::branch`]):
    /// shared with a context over another region ([`Context::over`]), whose forwards issue on
    /// the same stream in turn with this one's, and no other.
    branch: Arc<Mutex<Option<Arc<Branch>>>>,
}

/// The part of a context that changes: what execution sets between forwards, and what a forward
/// leaves behind for execution to take.
pub(crate) struct State {
    /// The generation launches resolve their kernels from: its registry resolves a call, and a
    /// launching context's finds each module among those it loaded. A meta context holds one
    /// for its registry alone.
    pub(crate) kernels: Option<Arc<Generation>>,
    /// Stack of module keys reached by each active nested call being recorded, matching the
    /// nesting of [`crate::call`] and [`crate::dispatch::begin_call`]/`end_call` so an inner call
    /// (e.g. a copy inside a package kernel) never discards modules reached by its enclosing call.
    pub(crate) reached: Vec<Vec<compile::Key>>,
    /// The comparison of an update's two sides a diagnostic forward computes under
    /// ([`crate::comparison`]).
    pub(crate) comparison: Option<Arc<dyn Any + Send + Sync>>,
    /// How deep the calls in progress lie inside work no comparison reads
    /// ([`crate::comparison::without_comparison`]): a call there carves no shadow output, so a
    /// recorded launch table states none for it.
    pub(crate) uncompared: u32,
    /// The communicator collectives are issued through: the group of the axis the forward
    /// addresses ([`crate::collective::along`]), the first axis outside any.
    pub(crate) group: Option<Arc<Group>>,
    /// This rank's index in that group and the group's member count, when the forward is
    /// partitioned along it.
    pub(crate) split: Option<(u64, u64)>,
    /// The heap of symmetric buffers of the current axis's communicator ([`Member::symmetric`]).
    pub(crate) symmetric: Option<SymmetricHeap>,
    /// Every axis of a forward partitioned along several ([`Context::set_axes`]), in the order
    /// the forward addresses them by.
    pub(crate) axes: Vec<Axis>,
    /// The transport the expert exchange of this context's forwards runs over: the package's
    /// handle for this device and expert group, borrowed from execution, which keeps it alive
    /// for as long as it is set.
    pub(crate) exchange: Option<ExchangeTransport>,
    /// What an eager forward calls before each exchange launch to meet the other ranks of the
    /// expert group on the host ([`Context::set_exchange`]).
    pub(crate) meet: Option<Meet>,
    /// What launches the range markers of the modules a forward enters.
    pub(crate) profiler: Option<Arc<dyn Profiler>>,
    /// The counters the forwards' routed layers add their routes into ([`ExpertLoad`]),
    /// borrowed from execution, which keeps their memory for as long as they are set.
    pub(crate) load: Option<ExpertLoad>,
    /// What takes the graph breaks of a forward execution captures ([`Context::set_breaks`]).
    pub(crate) breaks: Option<Arc<dyn Fn(HostWork) -> Result<()> + Send + Sync>>,

    /// The launch table being recorded, as `(operator, key, module path, bytes, fingerprint)` in
    /// launch order, or `None` while none is ([`Context::record_launches`]).
    pub(crate) launches: Option<Vec<LaunchRecord>>,
    /// Distinct `(dtype, merged_rank)` shapes of tensors allocated or written during a meta
    /// profile run, so startup compiles and loads the exact `difference` + `fill` kernels shadow
    /// comparisons invoke on those outputs.
    pub(crate) written_layouts: std::collections::HashSet<(tensor::DType, usize)>,
    /// The fingerprint of each active nested call being recorded, matching `reached`: what its
    /// operands and launches put on the device so far ([`crate::fingerprint`]).
    pub(crate) folding: Vec<u64>,
    /// The paths of the profiler ranges the forward is inside, outermost first. A range adds its
    /// path only while a launch table is being recorded, the table being its one reader.
    pub(crate) paths: Vec<String>,
    /// The probes placed around the calls of a module's kernels in progress, innermost last
    /// ([`crate::begin_call`]): the profiler, the stream and the site each one's exit stamp
    /// takes, `None` for a call that carries no probe.
    pub(crate) sites: Vec<Option<Site>>,

    /// The host memory lent as the input buffer: its address and size in bytes, and the lease of
    /// those bytes when they are page-locked memory copies may read.
    pub(crate) input_memory: Option<(u64, u64, Option<Lease>)>,
    /// The leases of the copies this forward issued eagerly from the input buffer, returned
    /// behind a point at the next reset ([`Context::reset`]).
    pub(crate) input_issued: Option<Issued>,
    /// The first byte of the input buffer no host-to-device copy of this forward has taken.
    pub(crate) input_cursor: u64,
    /// The furthest `input_cursor` any forward reached.
    pub(crate) input_peak: u64,
    /// The input copies of this forward: the host-to-device copies made while the stream was
    /// being captured, or under a meta context.
    pub(crate) input_copies: Vec<InputCopy>,

    /// The order of a cut step's parts while they compute ([`crate::microbatch`]); `None`
    /// outside one.
    pub(crate) order: Option<crate::microbatch::Order>,

    /// This context's streaming of each offloaded layer stack its launches read
    /// ([`crate::offload`]), made at the first launch that reads the stack.
    pub(crate) offload: Vec<crate::offload::Streaming>,
}

/// One entry in a recorded launch table: `(operator, key, module path, shadow bytes,
/// fingerprint)` ([`crate::fingerprint`]).
pub(crate) type LaunchRecord = (Cow<'static, str>, String, String, u64, u64);

/// A probe placed before a call's launches: the profiler that placed it, the stream it is on and
/// the site its stamp behind the launches takes (`Profiler::launch`, `launched`).
pub(crate) type Site = (Arc<dyn Profiler>, platform::Stream, u32);

/// One axis of a forward's partition: the group its collectives go through and this rank's place
/// in it, `None` on an axis the forward is not partitioned along.
pub(crate) type Axis = (
    Option<Arc<Group>>,
    Option<(u64, u64)>,
    Option<SymmetricHeap>,
);

/// This rank's place on one axis of a forward's partition, as [`Context::set_axes`] takes it:
/// the group the axis's collectives go through (none under a context that issues none), the
/// rank's index and the axis's ranks, and the heap of symmetric buffers the group's communicator
/// has, which the kernels that meet the ranks through memory reserve their buffers in
/// ([`crate::collective::symmetric`]). The heap is the communicator's capability, decided when it
/// was created: a meta context and a rehearsal keep it beside the rank's place, so every context
/// of a forward answers alike.
#[derive(Clone)]
pub struct Member {
    pub group: Option<Arc<Group>>,
    pub rank: u64,
    pub ranks: u64,
    pub symmetric: Option<SymmetricHeap>,
}

impl Member {
    /// Member `rank` of `ranks` of `group`, with the heap of symmetric buffers its communicator
    /// has.
    pub fn new(group: Option<Arc<Group>>, rank: u64, ranks: u64) -> Self {
        let symmetric = group
            .as_ref()
            .and_then(|group| group.communicator().symmetric());
        Self {
            group,
            rank,
            ranks,
            symmetric,
        }
    }

    /// The same place without its group: what a context that issues no collective takes.
    pub fn split(&self) -> Self {
        Self {
            group: None,
            ..self.clone()
        }
    }
}

/// Keeps a context installed on the thread that entered it; dropping it returns the context that
/// was installed before.
///
/// Guards nest as scopes do: the one entered last is dropped first.
#[must_use = "the context is installed only until the guard drops"]
pub struct ContextGuard<'a> {
    /// What was installed when this guard's context was entered.
    previous: Option<Arc<Context>>,
    /// The guard borrows its context, and stays on the thread whose installed context it
    /// restores (a raw pointer is neither `Send` nor `Sync`).
    _installed: PhantomData<(&'a Context, *const ())>,
}

impl Context {
    /// A context that launches: `stream` and `kernels` on GPU `ordinal`, allocating in the device
    /// memory `region` lends. Every tensor the context allocates holds the lease, and so does
    /// every graph captured under it.
    pub fn new(ordinal: usize, stream: Stream, kernels: Arc<Generation>, region: Lease) -> Self {
        Self {
            device: Some((ordinal, stream)),
            allocator: Arc::new(Allocator::leased(region)),
            state: Arc::new(Mutex::new(State::new(Some(kernels)))),
            rehearsal: false,
            recording: Arc::default(),
            branch: Arc::default(),
        }
    }

    /// A launching context beside this one, for a capture on another thread: the same GPU,
    /// kernels, axes, expert exchange and expert load, each group's collectives issued through a
    /// group beside it ([`Group::beside`]), on `stream`, and an allocator of its own over this
    /// context's region, which hands out the addresses this one's does for the same forward. It
    /// holds no break taker, profiler, meeting or input buffer: whoever captures under it
    /// sets those it needs.
    ///
    /// Nothing is shared with this context but the kernels, the communicators and the region's
    /// addresses, so the two may run forwards on two threads at once. A forward captured under
    /// it launches nothing, and its graph addresses the region this context's forwards use: it
    /// is replayed on this context's stream, in turn with them.
    ///
    /// # Errors
    ///
    /// [`Error::Unsupported`] for a meta context or a rehearsal; [`Error::Platform`] when a group's
    /// side stream cannot be created.
    pub fn beside(&self, stream: Stream) -> Result<Self> {
        let ordinal = match &self.device {
            Some((ordinal, _)) if !self.rehearsal => *ordinal,
            _ => {
                return Err(Error::Unsupported {
                    operation: "a context beside another",
                    reason: "only a launching context that is no rehearsal has one".to_owned(),
                });
            }
        };

        let state = {
            let held = self.state();
            let mut state = State::new(held.kernels.clone());
            let mut beside = Vec::with_capacity(held.axes.len());
            for (group, split, symmetric) in &held.axes {
                let group = match group {
                    Some(group) => Some(Arc::new(group.beside()?)),
                    None => None,
                };
                beside.push((group, *split, symmetric.clone()));
            }

            // The first axis is the one a forward's collectives go along outside any other.
            (state.group, state.split, state.symmetric) =
                beside.first().cloned().unwrap_or((None, None, None));
            state.axes = beside;
            state.exchange = held.exchange;
            state.load = held.load.clone();
            state
        };

        Ok(Self {
            device: Some((ordinal, stream)),
            allocator: Arc::new(self.allocator.alike()),
            state: Arc::new(Mutex::new(state)),
            rehearsal: false,
            recording: Arc::default(),
            branch: Arc::default(),
        })
    }

    /// A launching context over another region in this one's place: the same GPU, stream,
    /// kernels, groups, axes, expert exchange and expert load, and an allocator of its own over
    /// `region`. It is what a runner's forwards compute under once their input tensors and their
    /// allocations are laid out otherwise (a kernel generation that captures its graphs for other
    /// buckets, candidates or drafts): its forwards and this one's issue on one stream through
    /// the same communicators, so the runner runs them in turn, never at once. It holds no
    /// break taker, profiler or input buffer, and setting one on either context leaves
    /// the other's as it is.
    ///
    /// The context's tensors, and the graphs captured under it, hold `region`'s lease.
    ///
    /// # Errors
    ///
    /// [`Error::Unsupported`] for a meta context or a rehearsal.
    pub fn over(&self, region: Lease) -> Result<Self> {
        let device = match &self.device {
            Some(device) if !self.rehearsal => device.clone(),
            _ => {
                return Err(Error::Unsupported {
                    operation: "a context over another region",
                    reason: "only a launching context that is no rehearsal has one".to_owned(),
                });
            }
        };

        let state = {
            let held = self.state();
            let mut state = State::new(held.kernels.clone());
            state.group = held.group.clone();
            state.split = held.split;
            state.symmetric = held.symmetric.clone();
            state.axes = held.axes.clone();
            state.exchange = held.exchange;
            state.meet = held.meet.clone();
            state.load = held.load.clone();
            state
        };

        Ok(Self {
            device: Some(device),
            allocator: Arc::new(Allocator::leased(region)),
            state: Arc::new(Mutex::new(state)),
            rehearsal: false,
            recording: Arc::default(),
            branch: Arc::clone(&self.branch),
        })
    }

    /// A rehearsal of this launching context: the same GPU, kernels and splits, launching on
    /// `stream` and allocating in `region`, with no group, no expert exchange and no expert load,
    /// so its idle forwards count no expert route. Its collectives check their buffers against the split
    /// and issue nothing, as a meta context's do, and so does its expert exchange: a forward run
    /// under it computes this rank's share of each launch alone, so the first use of a kernel
    /// happens there, on a stream no serving forward uses, without any rank's device waiting for
    /// another.
    ///
    /// The rehearsal's tensors hold `region`'s lease.
    ///
    /// # Errors
    ///
    /// [`Error::Unsupported`] for a meta context.
    pub fn rehearsal(&self, stream: Stream, region: Lease) -> Result<Self> {
        let Some((ordinal, _)) = &self.device else {
            return Err(Error::Unsupported {
                operation: "a rehearsal",
                reason: "a meta context launches nothing to rehearse".to_owned(),
            });
        };

        let state = {
            let held = self.state();
            let mut state = State::new(held.kernels.clone());
            state.axes = held
                .axes
                .iter()
                .map(|(_, split, symmetric)| (None, *split, symmetric.clone()))
                .collect();
            state.split = state.axes.first().and_then(|(_, split, _)| *split);
            state.symmetric = state
                .axes
                .first()
                .and_then(|(_, _, symmetric)| symmetric.clone());
            state
        };

        Ok(Self {
            device: Some((*ordinal, stream)),
            allocator: Arc::new(Allocator::leased(region)),
            state: Arc::new(Mutex::new(state)),
            rehearsal: true,
            recording: Arc::default(),
            branch: Arc::default(),
        })
    }

    /// A meta context: it launches nothing.
    ///
    /// With a region its allocations receive the addresses a launching context over the same
    /// region gives; without one it only counts.
    pub fn meta(region: Option<DeviceRange>) -> Self {
        // A meta context resolves its calls in the process's base until a generation is set
        // ([`Context::set_kernels`]): a profile run of a generation sets that generation's.
        Self {
            device: None,
            allocator: Arc::new(region.map_or_else(Allocator::counting, addresses)),
            state: Arc::new(Mutex::new(State::new(Some(Arc::new(Generation::new(0)))))),
            rehearsal: false,
            recording: Arc::default(),
            branch: Arc::default(),
        }
    }

    /// Installs the context on this thread until the guard drops; the previous one returns then.
    pub fn enter(&self) -> ContextGuard<'_> {
        // The thread holds its own handle on the context's resources instead of a pointer to the
        // caller's value, so a guard that is never dropped cannot leave the thread with a context
        // that no longer exists.
        let installed = Arc::new(Self {
            device: self.device.clone(),
            allocator: Arc::clone(&self.allocator),
            state: Arc::clone(&self.state),
            rehearsal: self.rehearsal,
            recording: Arc::clone(&self.recording),
            branch: Arc::clone(&self.branch),
        });
        let previous = INSTALLED.with(|slot| slot.replace(Some(installed)));

        ContextGuard {
            previous,
            _installed: PhantomData,
        }
    }

    /// Empties the allocator and the input-buffer cursor: the start of a forward.
    ///
    /// A block allocated before the reset is no longer the allocator's when its tensor drops, and
    /// the input copies an earlier forward recorded and nobody took are dropped with it.
    pub fn reset(&self) {
        self.allocator.reset();

        let mut state = self.state();
        state.reached.clear();
        state.input_cursor = 0;
        state.input_copies.clear();
        // The copies the last forward issued return their leases behind one point.
        drop(state.input_issued.take());

        // A forward starts a stretch of offloaded-layer copies that trusts no slot it did not
        // fill itself ([`crate::offload`]).
        self.end_offload(&mut state);
    }

    /// Ends the stretch of offloaded-layer copies of `state`, this context's: the stream waits for
    /// every copy, and the next stretch knows nothing of the slots ([`crate::offload`]). A copy
    /// the stream cannot be made to wait for leaves the slots unknown to every later stretch
    /// alike: the states are dropped, and the next launch that reads a stack copies anew on a new
    /// copy stream.
    fn end_offload(&self, state: &mut State) {
        let Some(stream) = self.stream() else {
            return;
        };
        if let Err(error) = crate::offload::end_stretch(&mut state.offload, stream) {
            tracing::error!(%error, "the stream did not wait for its offloaded-layer copies");
            state.offload.clear();
        }
    }

    /// [`Self::end_offload`] with the failure returned: the end of a captured segment, whose
    /// capture fails when a copy it issued is not joined.
    pub(crate) fn end_offload_stretch(&self) -> Result<()> {
        let Some(stream) = self.stream() else {
            return Ok(());
        };
        let mut state = self.state();
        crate::offload::end_stretch(&mut state.offload, stream)
    }

    /// Drops this context's offloaded-layer streaming: what a failed capture leaves of its copy
    /// streams is not reused.
    pub(crate) fn discard_offload(&self) {
        self.state().offload.clear();
    }

    /// The furthest byte of the region any forward reached.
    pub fn peak(&self) -> u64 {
        self.allocator.peak()
    }

    /// The furthest byte of the input buffer any forward reached.
    pub fn input_peak(&self) -> u64 {
        self.state().input_peak
    }

    /// Where host-to-device copies write their bytes: page-locked memory of this replay's slot,
    /// whose lease `lease` is, or host memory no copy reads (`lease` is `None`), whose copies are
    /// only recorded or counted.
    ///
    /// A null `base` withdraws the buffer. The cursor is not moved: [`Context::reset`] starts the
    /// forward that fills the buffer.
    ///
    /// # Errors
    ///
    /// [`Error::Platform`] when `lease` does not lend exactly the `bytes` from `base`.
    ///
    /// # Safety
    ///
    /// `base` addresses `bytes` bytes of host memory that stay valid, and that nothing but this
    /// context's forwards writes, until another buffer is set. While the buffer is set, the caller
    /// resets the context only once the copies issued from the buffer have completed: the
    /// forward after a reset writes where they read. The memory stays mapped for as long as a
    /// copy reads it by the lease, which the copies hold.
    pub unsafe fn set_input_buffer(
        &self,
        base: *mut u8,
        bytes: u64,
        lease: Option<Lease>,
    ) -> Result<()> {
        if let Some(lease) = &lease
            && (lease.address() != base as u64 || lease.bytes() != bytes)
        {
            return Err(platform::Error::InvalidArgument(format!(
                "the lease of {} bytes at {:#x} is not the input buffer's {bytes} bytes at {:#x}",
                lease.bytes(),
                lease.address(),
                base as u64
            ))
            .into());
        }
        self.state().input_memory = (!base.is_null()).then_some((base as u64, bytes, lease));
        Ok(())
    }

    /// Starts the recording of a launch table: `(operator, key, module path, bytes)` per launch,
    /// in launch order. A table already being recorded is dropped.
    ///
    /// `bytes` is what the shadow outputs of the call take when an update compares it
    /// ([`crate::comparison::bytes`]): the tensors it writes ([`crate::Args::written`]), each from
    /// a 256-byte boundary. A
    /// graph break's entry, and a call of a deployment module's kernel, states zero.
    ///
    /// Execution starts and takes a table outside the forward it records, so a profiler range
    /// lies wholly inside or wholly outside the recording.
    ///
    /// Each entry carries its fingerprint ([`crate::fingerprint`]): what the call's operands and
    /// launches put on the device, so two tables of the same entries and fingerprints are one
    /// capture's.
    pub fn record_launches(&self) {
        let mut state = self.state();
        state.launches = Some(Vec::new());
        state.written_layouts.clear();
        state.reached.clear();
        state.folding.clear();
        self.recording.store(true, Ordering::Release);
    }

    /// Ends the recording and returns the launch table; empty when none was being recorded.
    pub fn take_launches(&self) -> Vec<LaunchRecord> {
        self.recording.store(false, Ordering::Release);
        let mut state = self.state();
        state.reached.clear();
        state.folding.clear();
        state.launches.take().unwrap_or_default()
    }

    /// Returns and clears the distinct `(dtype, merged_rank)` shapes written during recording on
    /// this meta context.
    pub fn take_written_layouts(&self) -> std::collections::HashSet<(tensor::DType, usize)> {
        std::mem::take(&mut self.state().written_layouts)
    }

    /// The input copies of the forward since the last reset, in the order the forward made them:
    /// those a capture recorded, or those a meta forward states a capture of it records.
    pub fn take_input_copies(&self) -> Vec<InputCopy> {
        std::mem::take(&mut self.state().input_copies)
    }

    /// The generation launches resolve from, from the next launch on: set at a switch.
    pub fn set_kernels(&self, kernels: Arc<Generation>) {
        self.state().kernels = Some(kernels);
    }

    /// The group of a partitioned forward: this rank is member `rank` of `ranks`, and its
    /// collectives are issued through `group`. `ranks == 0` states an unpartitioned forward.
    ///
    /// A meta context issues nothing, so it needs the split alone and takes `None` for the
    /// group.
    ///
    /// # Errors
    ///
    /// [`Error::Collective`] when `rank` is not below `ranks`, when `group` is not member `rank`
    /// of `ranks`, or when a context that launches is given a split without a group.
    pub fn set_group(&self, group: Option<Arc<Group>>, rank: u64, ranks: u64) -> Result<()> {
        self.set_axes(vec![Member::new(group, rank, ranks)])
    }

    /// Aligns local ranks of the primary collective group right before launching step `step`.
    pub fn sync_step(&self, step: u64) {
        let group = self.state().group.clone();
        if let Some(group) = group {
            group.sync_step(step);
        }
    }

    /// The axes of a forward partitioned along several: per axis, in the order the forward
    /// addresses them by ([`crate::collective::along`]), its group and this rank's place in it,
    /// as [`Context::set_group`] takes one. The forward's collectives go along the first axis
    /// unless it addresses another.
    ///
    /// # Errors
    ///
    /// As [`Context::set_group`], for any axis.
    pub fn set_axes(&self, axes: Vec<Member>) -> Result<()> {
        let mut checked = Vec::with_capacity(axes.len());
        for member in axes {
            checked.push(self.axis(member)?);
        }

        let mut state = self.state();
        let (group, split, symmetric) = checked.first().cloned().unwrap_or((None, None, None));
        state.group = group;
        state.split = split;
        state.symmetric = symmetric;
        state.axes = checked;
        Ok(())
    }

    /// One axis's group and this rank's place in it, checked as [`Context::set_group`] states.
    fn axis(
        &self,
        Member {
            group,
            rank,
            ranks,
            symmetric,
        }: Member,
    ) -> Result<Axis> {
        let refused = |problem: String| Error::Collective {
            collective: "set_group",
            problem,
        };

        if ranks == 0 {
            if group.is_some() {
                return Err(refused("a group of no members".to_owned()));
            }
            return Ok((None, None, None));
        }

        if rank >= ranks {
            return Err(refused(format!(
                "rank {rank} is not a member of a group of {ranks}"
            )));
        }

        match &group {
            // The collectives size their buffers by `ranks` and NCCL writes by the communicator's
            // own count, so the two must be one number.
            Some(group) => {
                let (member, size) = group.place();
                if (member, size) != (rank, ranks) {
                    return Err(refused(format!(
                        "the communicator is member {member} of {size}, not {rank} of {ranks}"
                    )));
                }
            }
            None if !self.is_meta() && !self.rehearsal => {
                return Err(refused(
                    "a context that launches issues its collectives through a communicator, \
                     and none was given"
                        .to_owned(),
                ));
            }
            None => {}
        }
        Ok((group, Some((rank, ranks)), symmetric))
    }

    /// This rank's place on each axis of the forward's partition ([`Context::set_axes`]), in
    /// the order the forward addresses them by, as `(rank, ranks)`; `(0, 0)` on an axis the
    /// forward is not partitioned along.
    pub fn splits(&self) -> Vec<(u64, u64)> {
        self.state()
            .axes
            .iter()
            .map(|(_, split, _)| split.unwrap_or((0, 0)))
            .collect()
    }

    /// This rank's place on each axis without its group ([`Member::split`]), in the order the
    /// forward addresses them by: what a context beside this one that issues no collective
    /// takes.
    pub fn members(&self) -> Vec<Member> {
        self.state()
            .axes
            .iter()
            .map(|(_, split, symmetric)| {
                let (rank, ranks) = split.unwrap_or((0, 0));
                Member {
                    group: None,
                    rank,
                    ranks,
                    symmetric: symmetric.clone(),
                }
            })
            .collect()
    }

    /// The groups the forward's collectives go through, one per axis that has one
    /// ([`Context::set_axes`]), in the order the forward addresses them by.
    pub fn groups(&self) -> Vec<Arc<Group>> {
        self.state()
            .axes
            .iter()
            .filter_map(|(group, _, _)| group.clone())
            .collect()
    }

    /// The expert exchange of this context's forwards: `transport` is the package's transport for
    /// this device and expert group, which an exchange launch runs over
    /// ([`crate::collective::expert_exchange`]), and `None` withdraws it.
    ///
    /// `meet`, when given, is called on the forward's thread before each exchange launch of a
    /// context that launches, and returns once every rank of the expert group has called it, as
    /// a group's meeting does before its collectives ([`Group::with_meet`]): an exchange launch
    /// waits on its device for the same launch of every rank, so execution gives a warm-up
    /// forward a `meet` that keeps every rank out of the waiting launch until each has finished
    /// the first uses before it, and gives none once every kernel is ready.
    ///
    /// A meta context launches nothing and needs neither. The transport is borrowed: execution
    /// keeps it valid, as the handle's constructor requires, for as long as it is set here.
    pub fn set_exchange(&self, transport: Option<ExchangeTransport>, meet: Option<Meet>) {
        let mut state = self.state();
        state.exchange = transport;
        state.meet = meet;
    }

    /// What launches the range markers of the modules a forward enters, or `None`.
    pub fn set_profiler(&self, profiler: Option<Arc<dyn Profiler>>) {
        self.state().profiler = profiler;
    }

    /// What takes the graph breaks of this context's forwards ([`crate::graph_break`]), or
    /// `None` to run each break's host work where the forward states it.
    ///
    /// Execution sets a taker around a capture: the taker ends the segment being captured,
    /// keeps the host work for the replays and begins the next segment. It is called on the
    /// forward's thread, between two launches of the forward.
    pub fn set_breaks(&self, taker: Option<Arc<dyn Fn(HostWork) -> Result<()> + Send + Sync>>) {
        self.state().breaks = taker;
    }

    /// Where the context's forwards take their memory.
    pub(crate) fn allocator(&self) -> &Arc<Allocator> {
        &self.allocator
    }

    /// Whether this is a meta context: one with no stream, which launches and copies nothing.
    pub(crate) fn is_meta(&self) -> bool {
        self.device.is_none()
    }

    /// The stream launches, copies and collectives are issued on; `None` under a meta context.
    pub(crate) fn stream(&self) -> Option<&Stream> {
        self.device.as_ref().map(|(_, stream)| stream)
    }

    /// Whether this is a rehearsal ([`Context::rehearsal`]).
    pub(crate) const fn is_rehearsal(&self) -> bool {
        self.rehearsal
    }

    /// The stream a collective is issued on: the launching stream, and `None` under a meta
    /// context or a rehearsal, whose collectives issue nothing.
    pub(crate) fn collective_stream(&self) -> Option<&Stream> {
        if self.rehearsal {
            return None;
        }
        self.stream()
    }

    /// The branch the context's started launches run on, made on its first use; `None` under a
    /// meta context, which launches nothing.
    ///
    /// # Errors
    ///
    /// [`Error::Platform`] when the branch's stream cannot be made.
    pub(crate) fn branch(&self) -> Result<Option<Arc<Branch>>> {
        let Some((ordinal, _)) = &self.device else {
            return Ok(None);
        };
        let mut held = self.branch.lock().unwrap_or_else(PoisonError::into_inner);
        if held.is_none() {
            let device =
                platform::DeviceId(i32::try_from(*ordinal).map_err(|_| Error::Unsupported {
                    operation: "a branch stream",
                    reason: format!("GPU {ordinal} has no driver ordinal"),
                })?);
            *held = Some(Arc::new(Branch::new(device)?));
        }
        Ok(held.clone())
    }

    /// The branch made so far, without making one.
    pub(crate) fn made_branch(&self) -> Option<Arc<Branch>> {
        self.branch
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .clone()
    }

    /// Makes `count` streams of `device` at a branch's priority and leaves them idle
    /// ([`Stream::reserve`]): the branches of contexts made beside serving later take them.
    ///
    /// # Errors
    ///
    /// When a stream cannot be created.
    pub fn reserve_branch_streams(device: platform::DeviceId, count: usize) -> Result<()> {
        Ok(Stream::reserve(device, BRANCH_PRIORITY, count)?)
    }

    /// The GPU a launching context's tensors are on; `None` under a meta context.
    pub(crate) fn ordinal(&self) -> Option<usize> {
        self.device.as_ref().map(|(ordinal, _)| *ordinal)
    }

    /// Allocates a block of `bytes` bytes from this context's allocator.
    pub(crate) fn allocate(&self, bytes: u64) -> Result<Allocation> {
        Allocation::take(Arc::clone(&self.allocator), bytes)
    }

    /// Allocates a block of `bytes` bytes at addresses unused since the last reset.
    pub(crate) fn allocate_unused(&self, bytes: u64) -> Result<Allocation> {
        Allocation::take_unused(Arc::clone(&self.allocator), bytes)
    }

    /// The changing part of the context, for one short section.
    ///
    /// The lock is never held across a call that leaves this crate (a profiler, a
    /// kernel launch, the CUDA boundary): such a call may come back to the context. A panic
    /// while it was held leaves fields that the next forward's reset and setters overwrite, so a
    /// poisoned lock gives the state as it stands.
    pub(crate) fn state(&self) -> MutexGuard<'_, State> {
        self.state.lock().unwrap_or_else(PoisonError::into_inner)
    }
}

impl State {
    /// The state of a new context serving from `kernels`.
    fn new(kernels: Option<Arc<Generation>>) -> Self {
        Self {
            kernels,
            reached: Vec::new(),
            comparison: None,
            uncompared: 0,
            group: None,
            split: None,
            symmetric: None,
            axes: Vec::new(),
            exchange: None,
            meet: None,
            profiler: None,
            load: None,
            breaks: None,
            launches: None,
            written_layouts: std::collections::HashSet::new(),
            folding: Vec::new(),
            paths: Vec::new(),
            sites: Vec::new(),
            input_memory: None,
            input_issued: None,
            input_cursor: 0,
            input_peak: 0,
            input_copies: Vec::new(),
            order: None,
            offload: Vec::new(),
        }
    }
}

impl Drop for ContextGuard<'_> {
    fn drop(&mut self) {
        let previous = self.previous.take();

        // The context's work ends here for now: its stream waits for the offloaded-layer copies
        // it issued, so no copy is left behind the forward that issued it ([`crate::offload`]).
        if let Ok(Some(installed)) = INSTALLED.try_with(|slot| slot.borrow().clone())
            && let Some(stream) = installed.stream()
        {
            let mut state = installed.state();
            if let Err(error) = crate::offload::join(&mut state.offload, stream) {
                tracing::error!(%error, "the stream did not wait for its offloaded-layer copies");
                state.offload.clear();
            }
        }

        // A guard dropped while the thread's own storage is being torn down has nothing left to
        // restore.
        let _ = INSTALLED.try_with(|slot| slot.replace(previous));
    }
}

/// Records the `(dtype, merged_rank)` of a tensor allocated or written during a meta profile run
/// so the serving generation compiles and loads the exact `difference` kernels needed for shadow
/// comparison. Zero-cost outside meta launch recording.
pub(crate) fn note_written(dtype: tensor::DType, dims: &[usize], strides: &[usize]) {
    INSTALLED.with(|slot| {
        let borrow = slot.borrow();
        let Some(context) = borrow.as_ref() else {
            return;
        };
        if context.device.is_some() || !context.recording.load(Ordering::Relaxed) {
            return;
        }
        let rank = merged_rank(dims, strides);
        context.state().written_layouts.insert((dtype, rank));
    });
}

/// Computes the rank after merging adjacent contiguous axes (matching `difference`'s traversal
/// layout): 1 for contiguous or scalar tensors, up to 6 for strided views.
fn merged_rank(dims: &[usize], strides: &[usize]) -> usize {
    let mut axes: Vec<(usize, usize)> = dims
        .iter()
        .copied()
        .zip(strides.iter().copied())
        .filter(|&(d, _)| d > 1)
        .collect();
    if axes.len() <= 1 {
        return 1;
    }
    let mut merged: Vec<(usize, usize)> = Vec::with_capacity(axes.len());
    for (dim, stride) in axes.drain(..) {
        if let Some((prev_dim, prev_stride)) = merged.last_mut()
            && *prev_stride == stride.saturating_mul(dim)
        {
            *prev_dim = prev_dim.saturating_mul(dim);
            *prev_stride = stride;
            continue;
        }
        merged.push((dim, stride));
    }
    merged.len().clamp(1, 6)
}

/// The context installed on this thread, when one is.
pub(crate) fn installed() -> Option<Arc<Context>> {
    INSTALLED.with(|slot| slot.borrow().clone())
}

/// The active CUDA stream of the context installed on the calling thread, or `None` outside a
/// CUDA context (such as a meta profile run or CPU test).
pub fn current_stream() -> Option<Stream> {
    installed().and_then(|context| context.stream().cloned())
}

/// What a call folds into its fingerprint ([`fold_installed`]).
pub(crate) struct Folder<'a> {
    state: &'a mut State,
    print: u64,
}

impl Folder<'_> {
    /// Folds `word`.
    pub(crate) fn word(&mut self, word: u64) {
        self.print = crate::fingerprint::fold(self.print, word);
    }

    /// Folds `text`.
    pub(crate) fn text(&mut self, text: &str) {
        self.print = crate::fingerprint::fold_text(self.print, text);
    }

    /// Folds the module of `key` as the call being recorded reached it: one more than its place
    /// among the modules the innermost call reached, in the order it reached them, and zero for
    /// a launch outside any call, whose entry names the module itself. The entry names the key,
    /// so the fingerprint holds which of the call's modules each launch launched, and not which
    /// source each was compiled from.
    pub(crate) fn module(&mut self, key: &compile::Key) {
        let place = self
            .state
            .reached
            .last()
            .and_then(|reached| reached.iter().position(|reached| reached == key))
            .map_or(0, |place| place as u64 + 1);
        self.word(place);
    }

    /// Folds the device address `address` as it folds across equal ranges
    /// ([`crate::fingerprint::canonical`]).
    pub(crate) fn address(&mut self, address: u64) {
        self.word(crate::fingerprint::canonical(address));
    }
}

/// Folds what `fold` states into the fingerprint of the innermost call the installed context
/// records, or into the last entry of its table when no call is active (a module launched outside
/// any operator); nothing when no context is installed or none records a launch table.
pub(crate) fn fold_installed(fold: impl FnOnce(&mut Folder<'_>)) {
    INSTALLED.with(|slot| {
        let slot = slot.borrow();
        let Some(context) = slot.as_ref() else {
            return;
        };
        if !context.recording.load(Ordering::Acquire) {
            return;
        }

        let mut state = context.state();
        let print = match state.folding.last() {
            Some(print) => *print,
            None => match state.launches.as_ref().and_then(|launches| launches.last()) {
                Some(entry) => entry.4,
                None => return,
            },
        };
        let mut folder = Folder {
            state: &mut state,
            print,
        };
        fold(&mut folder);
        let print = folder.print;

        if let Some(top) = state.folding.last_mut() {
            *top = print;
        } else if let Some(entry) = state
            .launches
            .as_mut()
            .and_then(|launches| launches.last_mut())
        {
            entry.4 = print;
        }
    });
}

/// The context installed on this thread, which `operation` needs.
///
/// # Errors
///
/// [`Error::NoContext`], naming `operation`, when none is installed.
pub(crate) fn current(operation: &'static str) -> Result<Arc<Context>> {
    installed().ok_or(Error::NoContext { operation })
}

/// The allocator of a meta forward over the addresses of `region`, which no memory backs.
///
/// The region's first address is aligned up to [`ALIGNMENT`] and the same bytes are taken off its
/// size, as [`Allocator::leased`] aligns a device region, so a meta forward over a runner's region
/// gives its tensors the addresses a launching forward over it does.
fn addresses(region: DeviceRange) -> Allocator {
    let address = region.ptr().address();
    let base = address.next_multiple_of(ALIGNMENT);
    let capacity = (region.bytes() as u64).saturating_sub(base - address);

    Allocator::new(base, capacity)
}

#[cfg(test)]
mod context_tests {
    use platform::{DevicePtr, DeviceRange};

    use super::Context;
    use crate::allocator::ALIGNMENT;
    use crate::collective::{along, finish, split};
    use crate::{Error, Result};

    /// Whether `result` is the refusal of an operation that found no context installed.
    fn uninstalled(result: Result<()>) -> bool {
        matches!(result, Err(Error::NoContext { .. }))
    }

    /// A context's split tells it from another's, so `split()` shows which one an operation
    /// finds installed.
    #[test]
    fn guards_nest_and_return_the_previous_context() {
        let outer = Context::meta(None);
        let inner = Context::meta(None);
        outer.set_group(None, 0, 2).unwrap();
        inner.set_group(None, 1, 4).unwrap();

        assert!(uninstalled(finish(0)));
        {
            let _outer = outer.enter();
            assert_eq!(split(), Some((0, 2)));
            {
                let _inner = inner.enter();
                assert_eq!(split(), Some((1, 4)));
            }
            assert_eq!(split(), Some((0, 2)));
        }
        assert!(uninstalled(finish(0)));
    }

    #[test]
    fn an_installed_context_sees_what_is_set_after_it_was_entered() {
        let context = Context::meta(None);
        let _guard = context.enter();
        assert_eq!(split(), None);

        context.set_group(None, 1, 4).unwrap();
        assert_eq!(split(), Some((1, 4)));
    }

    /// A forward partitioned along several axes reads each axis's place while it addresses it,
    /// and the first axis's outside, an operation that fails included; an axis the context does
    /// not state is refused.
    #[test]
    fn a_forward_addresses_each_axis_and_returns_to_the_one_before() {
        let context = Context::meta(None);
        context
            .set_axes(vec![
                super::Member::new(None, 1, 2),
                super::Member::new(None, 0, 0),
                super::Member::new(None, 3, 4),
            ])
            .unwrap();
        let _guard = context.enter();
        assert_eq!(split(), Some((1, 2)));

        let nested = along(2, || {
            assert_eq!(split(), Some((3, 4)));
            along(1, split).unwrap()
        });
        assert_eq!(nested.unwrap(), None);
        assert_eq!(split(), Some((1, 2)));

        let failed: Result<Result<()>> = along(2, || Err(Error::NoContext { operation: "x" }));
        assert!(failed.unwrap().is_err());
        assert_eq!(split(), Some((1, 2)));

        assert!(along(3, split).is_err());
    }

    #[test]
    fn a_context_moves_to_the_thread_of_its_device() {
        fn shared<T: Send + Sync>() {}
        shared::<Context>();
    }

    #[test]
    fn a_skewed_region_is_aligned_before_anything_is_allocated() {
        let region = DeviceRange::new(DevicePtr::from_address(0x1_0008), 4096);
        let context = Context::meta(Some(region));

        let first = context.allocate(8).unwrap();
        assert_eq!(first.address(), 0x1_0100);

        // The bytes below the aligned base are not the allocator's: 4096 - 0xF8 are left, which
        // hold fourteen whole blocks after the first and not one more.
        let rest = context.allocate(14 * ALIGNMENT).unwrap();
        assert!(context.allocate(1).is_err());
        drop((first, rest));
    }

    #[test]
    fn a_group_is_refused_when_the_rank_is_not_a_member() {
        let context = Context::meta(None);
        let refused = context.set_group(None, 2, 2).unwrap_err();
        assert!(matches!(
            refused,
            Error::Collective {
                collective: "set_group",
                ..
            }
        ));

        // No members: the forward is unpartitioned again.
        context.set_group(None, 0, 2).unwrap();
        context.set_group(None, 0, 0).unwrap();
        let _guard = context.enter();
        assert_eq!(split(), None);
    }
}

// ---------------------------------------------------------------------------
// Expert load attachment
// ---------------------------------------------------------------------------

impl Context {
    /// The expert load this context lends its forwards' routed layers, or `None` to count
    /// nothing. A context beside this one, made afterwards, lends the same counters
    /// ([`Context::beside`]): a forward captured there replays here.
    pub fn set_expert_load(&self, load: Option<ExpertLoad>) {
        self.state().load = load;
    }

    /// The expert load this context lends, as [`Context::set_expert_load`] set it.
    pub fn expert_load(&self) -> Option<ExpertLoad> {
        self.state().load.clone()
    }
}

/// The counters of the routed layer at module path `module` that the context installed on this
/// thread lends; `None` with no context installed, or one that lends no load for the layer.
pub fn layer_load(module: &str) -> Option<Tensor> {
    let context = installed()?;
    let state = context.state();

    state.load.as_ref()?.layer(module).cloned()
}

#[cfg(test)]
mod expert_load_tests {
    use std::collections::BTreeMap;

    use tensor::DType;

    use super::{ExpertLoad, layer_load};
    use crate::Context;

    #[test]
    fn a_layer_reads_the_counters_the_installed_context_lends_it() {
        let counters = crate::meta_tensor(8, DType::I64).unwrap();
        let context = Context::meta(None);
        context.set_expert_load(Some(ExpertLoad::new(BTreeMap::from([(
            "layers.1.mlp.experts".to_owned(),
            counters,
        )]))));

        assert!(layer_load("layers.1.mlp.experts").is_none());
        let _guard = context.enter();
        let lent = layer_load("layers.1.mlp.experts").unwrap();
        assert_eq!((lent.dims(), lent.dtype()), (&[8][..], DType::I64));
        assert!(layer_load("layers.0.mlp.experts").is_none());

        context.set_expert_load(None);
        assert!(layer_load("layers.1.mlp.experts").is_none());
    }
}

// ---------------------------------------------------------------------------
// Input buffer
// ---------------------------------------------------------------------------

/// One host-to-device copy a forward made through the input buffer: `bytes` from byte `offset` of
/// a slot's values area to the device memory at `address`.
///
/// A copy made while the stream was being captured holds the lease of its destination, which the
/// graph it belongs to keeps for as long as it replays: the copy a replay issues reaches device
/// memory only through it ([`InputCopy::destination`]). A meta forward's copy states the address
/// a capture of it takes, which is compared ([`PartialEq`] compares offset, address and bytes)
/// and never written.
#[derive(Clone, Debug)]
pub struct InputCopy {
    offset: u64,
    address: u64,
    bytes: u64,
    destination: Option<Lease>,
}

impl PartialEq for InputCopy {
    fn eq(&self, other: &Self) -> bool {
        (self.offset, self.address, self.bytes) == (other.offset, other.address, other.bytes)
    }
}

impl Eq for InputCopy {}

impl InputCopy {
    /// The copy's source: its byte offset in a slot's values area.
    pub fn offset(&self) -> u64 {
        self.offset
    }

    /// The bytes copied.
    pub fn bytes(&self) -> u64 {
        self.bytes
    }

    /// The destination's address, as a value to compare and report.
    pub fn address(&self) -> u64 {
        self.address
    }

    /// The lease of exactly the destination's bytes; `None` for a meta forward's copy, which no
    /// replay issues.
    pub fn destination(&self) -> Option<&Lease> {
        self.destination.as_ref()
    }
}

/// Copies `bytes` to the device storage `to` by the context installed on this thread.
///
/// The caller allocated the destination; this reserves the bytes' place in the input buffer,
/// writes them there, and issues or records the copy as the module documentation states. An
/// empty slice reserves nothing.
///
/// An eager copy of a launching context that does not fit what is left of the input buffer is
/// made in pieces ([`copy_in_pieces`]): the buffer's size bounds what one piece carries, not
/// what a forward copies, so a forward's host values need not fit the buffer the profile sized.
/// A captured copy, which a replay repeats from its place in the buffer, and a meta context's,
/// which only measures, still take one place.
///
/// The destination is `to`'s storage: its lease under a launching context (the eager copy holds
/// it until the device passed the copy, a captured one gives it to the recording), its address
/// alone under a meta context, which writes nothing.
///
/// # Errors
///
/// [`Error::NoContext`]; [`Error::NoInputBuffer`] under a context that launches and has no
/// input buffer, or one no copy may read; [`Error::InputBufferExhausted`] when the lent memory
/// cannot hold the bytes of a captured or measured copy; [`Error::Unleased`] for a destination
/// of no lease under a launching context; [`Error::Platform`] when the stream cannot be
/// queried, waited for or the copy issued.
pub(crate) fn copy_to_device(to: &crate::backend::CudaStorage, bytes: &[u8]) -> Result<()> {
    let context = current("a host-to-device copy")?;
    if bytes.is_empty() {
        return Ok(());
    }
    let length = bytes.len() as u64;
    let address = to.address();

    // Read before the cursor moves, so a copy that cannot be made leaves the buffer as it was.
    let captured = match context.stream() {
        Some(stream) => Some(stream.capture_status()? != CaptureStatus::None),
        None => None,
    };
    // A launching context reaches the destination only through its lease.
    let destination = match captured {
        Some(_) => Some(
            to.lease()
                .ok_or(Error::Unleased { address })?
                .narrow(address, length)?,
        ),
        None => None,
    };

    let mut state = context.state();
    if captured.is_some() && state.input_memory.is_none() {
        return Err(Error::NoInputBuffer);
    }

    let offset = match reserve(&mut state, length) {
        Ok(offset) => offset,
        Err(exhausted) => {
            return match (context.stream(), captured, &destination) {
                (Some(stream), Some(false), Some(destination)) => {
                    copy_in_pieces(&mut state, stream, destination, bytes)
                }
                _ => Err(exhausted),
            };
        }
    };

    // An eager launching forward issues its copies at once and leaves none for a replay.
    if captured != Some(false) {
        if let Some(destination) = &destination {
            // The capture keeps the destination for as long as its graph replays the copy.
            hold(destination);
        }
        state.input_copies.push(InputCopy {
            offset,
            address,
            bytes: length,
            destination,
        });
        let Some((base, _, _)) = state.input_memory else {
            return Ok(());
        };
        // SAFETY: as below; a captured copy's bytes wait in the buffer for the replay's copy.
        unsafe { write_input(base + offset, bytes) };
        return Ok(());
    }

    let (Some(stream), Some(destination)) = (context.stream(), destination) else {
        return Ok(());
    };
    let Some((base, _, Some(memory))) = state.input_memory.clone() else {
        return Err(Error::NoInputBuffer);
    };

    // SAFETY: `base + offset` is `length` bytes inside the memory lent by `set_input_buffer`,
    // whose caller keeps it valid and writes it through this context alone; `reserve` gave these
    // bytes to no other copy since the reset.
    unsafe { write_input(base + offset, bytes) };
    let source = memory.slice(offset, length)?;
    let issued = platform::copy(&destination, &source, stream)?;
    keep_issued(&mut state, issued)
}

/// Writes `bytes` at the host address `at`.
///
/// # Safety
///
/// `at` is the first of `bytes.len()` bytes of the lent input buffer that no copy in flight reads
/// and nothing else writes.
unsafe fn write_input(at: u64, bytes: &[u8]) {
    // SAFETY: forwarded from the caller; `bytes` holds exactly its own bytes.
    unsafe { std::ptr::copy_nonoverlapping(bytes.as_ptr(), at as *mut u8, bytes.len()) };
}

/// Adds the leases of an eager input copy to those the forward returns at its end.
fn keep_issued(state: &mut State, issued: Issued) -> Result<()> {
    match &mut state.input_issued {
        Some(kept) => Ok(kept.join(issued)?),
        None => {
            state.input_issued = Some(issued);
            Ok(())
        }
    }
}

/// Copies `bytes` to `destination` on `stream` through the context's input buffer, a piece of at
/// most the buffer's size at a time from its start: the stream is waited for before a piece is
/// written, so no copy still reads the bytes it overwrites, the copies this forward issued
/// earlier included. The cursor is left past the last piece, which is still in flight. The
/// buffer is the forward's alone ([`Context::set_input_buffer`]), and an eager forward's earlier
/// copies were issued at once, so none of them reads the buffer afterwards.
fn copy_in_pieces(
    state: &mut State,
    stream: &Stream,
    destination: &Lease,
    bytes: &[u8],
) -> Result<()> {
    let Some((base, capacity, Some(memory))) = state.input_memory.clone() else {
        return Err(Error::NoInputBuffer);
    };
    let piece = usize::try_from(capacity)
        .unwrap_or(usize::MAX)
        .min(bytes.len());
    if piece == 0 {
        return Err(Error::InputBufferExhausted {
            needed: bytes.len() as u64,
            at: 0,
            capacity,
        });
    }

    let mut written = 0;
    for chunk in bytes.chunks(piece) {
        // Every earlier copy out of the buffer has completed before its bytes are overwritten.
        stream.synchronize()?;

        // SAFETY: `chunk` is at most `capacity` bytes, written at the start of the lent buffer,
        // which no copy reads any more.
        unsafe { write_input(base, chunk) };
        let to = destination.slice(written as u64, chunk.len() as u64)?;
        let from = memory.slice(0, chunk.len() as u64)?;
        let issued = platform::copy(&to, &from, stream)?;
        keep_issued(state, issued)?;
        written += chunk.len();
    }

    // The last piece is in flight from the buffer's start: later copies of the forward take
    // places after it.
    let last = (bytes.len() - 1) % piece + 1;
    state.input_cursor = last as u64;
    state.input_peak = state.input_peak.max(capacity.min(bytes.len() as u64));
    Ok(())
}

/// Takes `bytes` bytes of the input buffer at its next aligned offset and returns the offset.
///
/// The offsets share the allocator's alignment, so a copy's source is aligned as its
/// destination block is. Lent memory bounds the cursor; with none the cursor only counts.
fn reserve(state: &mut State, bytes: u64) -> Result<u64> {
    let at = state.input_cursor.next_multiple_of(ALIGNMENT);
    let capacity = state
        .input_memory
        .as_ref()
        .map_or(u64::MAX, |(_, bytes, _)| *bytes);

    let end = at.checked_add(bytes).filter(|end| *end <= capacity).ok_or(
        Error::InputBufferExhausted {
            needed: bytes,
            at,
            capacity,
        },
    )?;

    state.input_cursor = end;
    state.input_peak = state.input_peak.max(end);
    Ok(at)
}

#[cfg(test)]
mod input_tests {
    use super::copy_to_device;
    use crate::backend::CudaStorage;
    use crate::{Context, Error};

    /// A device address no meta context writes.
    const UNREAD: u64 = 0x8000;

    /// A meta storage of `bytes` bytes at [`UNREAD`]: what a meta forward copies to.
    fn unread(bytes: usize) -> CudaStorage {
        CudaStorage::meta_at(UNREAD, bytes, tensor::DType::U8).unwrap()
    }

    /// Makes the three host-to-device copies of one forward: 3, 300 and 1 bytes.
    fn forward(context: &Context, value: u8) {
        context.reset();
        let _guard = context.enter();

        copy_to_device(&unread(3), &[value; 3]).unwrap();
        copy_to_device(&unread(300), &[value + 1; 300]).unwrap();
        copy_to_device(&unread(1), &[value + 2; 1]).unwrap();
    }

    #[test]
    fn copies_write_their_bytes_at_aligned_offsets_of_the_lent_memory() {
        // An ordinary heap buffer stands in for page-locked memory: a meta context only writes it.
        let mut memory = vec![0_u8; 1024];
        let context = Context::meta(None);
        // SAFETY: `memory` outlives the context's forwards and nothing else writes it meanwhile.
        unsafe { context.set_input_buffer(memory.as_mut_ptr(), memory.len() as u64, None) }
            .unwrap();

        forward(&context, 10);

        // 3 bytes at 0; 300 bytes at 256, ending at 556; 1 byte at the next multiple of 256.
        assert_eq!(memory[..3], [10; 3]);
        assert_eq!(memory[3], 0);
        assert_eq!(memory[256..556], [11; 300]);
        assert_eq!(memory[556], 0);
        assert_eq!(memory[768], 12);
        assert_eq!(context.input_peak(), 769);

        // A meta context issues nothing and states the input copies a capture would record.
        let copies: Vec<_> = context
            .take_input_copies()
            .iter()
            .map(|copy| {
                (
                    copy.offset(),
                    copy.address(),
                    copy.bytes(),
                    copy.destination().is_none(),
                )
            })
            .collect();
        assert_eq!(
            copies,
            [
                (0, UNREAD, 3, true),
                (256, UNREAD, 300, true),
                (768, UNREAD, 1, true)
            ]
        );
    }

    #[test]
    fn the_same_copies_after_a_reset_take_the_same_offsets() {
        let mut memory = vec![0_u8; 1024];
        let context = Context::meta(None);
        // SAFETY: as above.
        unsafe { context.set_input_buffer(memory.as_mut_ptr(), memory.len() as u64, None) }
            .unwrap();

        forward(&context, 10);
        forward(&context, 20);

        // The second forward's values lie where the first forward's did.
        assert_eq!(memory[..3], [20; 3]);
        assert_eq!(memory[256..556], [21; 300]);
        assert_eq!(memory[768], 22);
        assert_eq!(context.input_peak(), 769);
    }

    #[test]
    fn a_meta_context_without_memory_counts_what_its_copies_need() {
        let context = Context::meta(None);

        forward(&context, 0);

        assert_eq!(context.input_peak(), 769);
    }

    #[test]
    fn a_copy_past_the_lent_memory_is_refused_and_takes_nothing() {
        let mut memory = vec![0_u8; 512];
        let context = Context::meta(None);
        // SAFETY: as above.
        unsafe { context.set_input_buffer(memory.as_mut_ptr(), memory.len() as u64, None) }
            .unwrap();
        let _guard = context.enter();

        copy_to_device(&unread(300), &[1; 300]).unwrap();
        let refused = copy_to_device(&unread(300), &[2; 300]).unwrap_err();

        assert!(matches!(
            refused,
            Error::InputBufferExhausted {
                needed: 300,
                at: 512,
                capacity: 512
            }
        ));
        assert_eq!(context.input_peak(), 300);
    }

    #[test]
    fn a_copy_with_no_context_installed_names_what_is_missing() {
        let refused = copy_to_device(&unread(1), &[1]).unwrap_err();
        assert!(matches!(
            refused,
            Error::NoContext {
                operation: "a host-to-device copy"
            }
        ));
    }
}

// ---------------------------------------------------------------------------
// Graph capture and replay
// ---------------------------------------------------------------------------

thread_local! {
    /// The capture in progress on this thread, or none.
    static SESSION: RefCell<Option<Session>> = const { RefCell::new(None) };
}

/// One capture in progress: the segment being captured, the segments already ended, and the
/// leases of the memory the captured work addresses.
struct Session {
    stream: Stream,
    /// The driver's capture of the current segment; `None` once a failure ended it.
    capture: Option<Capture>,
    /// The segments a graph break ended, each with the break's host work.
    ended: Vec<(Graph, HostWork)>,
    /// The leases held ([`hold`]), one per owner, which the recording keeps.
    leases: Leases,
}

/// The leases a capture holds, one per owner: the owner keeps every range it lent alive, so a
/// second lease of the same owner adds nothing.
#[derive(Default)]
struct Leases {
    held: Vec<Lease>,
    owners: std::collections::HashSet<usize>,
}

impl Leases {
    fn hold(&mut self, lease: &Lease) {
        if self.owners.insert(lease.id()) {
            self.held.push(lease.clone());
        }
    }
}

/// Holds `lease` for the capture in progress on this thread, if any: the recording the capture
/// makes keeps it until its last replay ended ([`CudaRecording`]). Outside a capture it does
/// nothing. Every device operand a forward makes passes its lease here
/// (`CudaStorage::operand`), and every launch its operands' ([`hold_operand`]).
pub(crate) fn hold(lease: &Lease) {
    SESSION.with(|session| {
        if let Ok(mut session) = session.try_borrow_mut()
            && let Some(session) = session.as_mut()
        {
            session.leases.hold(lease);
        }
    });
}

/// The keeper of the capture in progress on this thread: what a copy or fill recorded into its
/// graph gives its leases to ([`platform::Recording`]), which the recording the capture makes
/// keeps until its last replay ended ([`CudaRecording`]).
pub(crate) struct Captured(());

impl Captured {
    /// The keeper of this thread's capture.
    ///
    /// # Errors
    ///
    /// [`Error::Platform`] when no capture is in progress on this thread: a copy recorded on a
    /// stream another thread captures has no recording here to keep its leases.
    pub(crate) fn current() -> Result<Self> {
        if !capturing() {
            return Err(platform::Error::InvalidArgument(
                "a copy recorded into a graph needs the capture in progress on its thread".into(),
            )
            .into());
        }
        Ok(Self(()))
    }
}

// SAFETY: the session of this thread's capture keeps every lease it accepts in the recording it
// makes, which returns them only after its last replay ended.
unsafe impl Keeper for Captured {
    fn keep(&mut self, lease: Lease) -> platform::Result<()> {
        SESSION.with(|session| match session.try_borrow_mut() {
            Ok(mut session) => match session.as_mut() {
                Some(session) => {
                    session.leases.hold(&lease);
                    Ok(())
                }
                None => Err(platform::Error::InvalidArgument(
                    "a copy recorded into a graph after its thread's capture ended".into(),
                )),
            },
            Err(_) => Err(platform::Error::InvalidArgument(
                "a copy recorded into a graph while its capture is in use".into(),
            )),
        })
    }
}

/// Whether a capture is in progress on this thread.
pub(crate) fn capturing() -> bool {
    SESSION.with(|session| session.try_borrow().is_ok_and(|session| session.is_some()))
}

/// Holds the lease of `operand`, an argument of a launch, for the capture in progress on this
/// thread: what keeps a launch from capturing an address no lease covers.
///
/// # Errors
///
/// [`Error::Unleased`] for an operand of no lease at an address other than zero while a capture
/// is in progress: an operand over memory no owner lent, whose address the graph would keep
/// beyond any guarantee that it stays mapped.
pub(crate) fn hold_operand(operand: &crate::Operand) -> Result<()> {
    if !capturing() {
        return Ok(());
    }
    match operand.lease() {
        Some(lease) => {
            hold(lease);
            Ok(())
        }
        None if operand.ptr().address() == 0 => Ok(()),
        None => Err(Error::Unleased {
            address: operand.ptr().address(),
        }),
    }
}

impl Session {
    /// Ends the current segment at a graph break stating `work`, and begins the next.
    fn broken(&mut self, work: HostWork) -> platform::Result<()> {
        let Some(capture) = self.capture.take() else {
            return Ok(());
        };

        self.ended.push((capture.end()?, work));
        self.capture = Some(Capture::begin(&self.stream, CaptureMode::Relaxed)?);
        Ok(())
    }
}

/// The break taker of a capture: ends the segment being captured on this thread and begins the
/// next, keeping the break's host work.
fn take_break(work: HostWork) -> Result<()> {
    crate::microbatch::refuse_break()?;
    // The segment that ends here holds every offloaded-layer copy it issued, and the next one
    // copies anew what it reads ([`crate::offload`]).
    if let Some(context) = installed() {
        context.end_offload_stretch()?;
    }
    SESSION.with(|session| match session.borrow_mut().as_mut() {
        Some(session) => session.broken(work).map_err(Error::Platform),
        None => Err(Error::Break(
            "a graph break was stated on a thread that captures nothing".into(),
        )),
    })
}

/// One captured segment: the kernels and copies between two graph breaks.
///
/// The fields are declared in the order they are released: the executable first, then the
/// template it was instantiated from.
struct Segment {
    /// The executable a replay launches; `None` until the recording is instantiated.
    exec: Option<GraphExec>,
    /// The graph the executable is instantiated from.
    template: Graph,
    /// The host work of the graph break that ends the segment; `None` for the last segment.
    then: Option<HostWork>,
}

/// A forward captured on the CUDA device: one graph per stretch between graph breaks, each with
/// the host work of the break that ends it, and the leases of every range of device memory its
/// nodes address.
///
/// ## Leases
///
/// The capture held the lease of every operand its forward made or launched, and of the
/// context's allocator region (`hold`): the recording keeps them, and so does every copy of its
/// templates ([`clone_templates`], [`retarget`]), for as long as it can be replayed. Its drop
/// returns them only after its last replay completed on the device: it records an event on each
/// stream it was launched on, and the reclaimer waits for those events before it drops the
/// leases (`platform::reclaim`). A recording never launched returns them at once. An owner whose
/// release is the drop of its last share therefore releases nothing a replay may still read.
pub(crate) struct CudaRecording {
    segments: Vec<Segment>,
    /// The kernel nodes of the templates, over every segment: what one replay launches.
    kernel_nodes: u64,
    /// The leases of the memory the nodes address, one per owner.
    leases: Vec<Lease>,
    /// The streams the recording was launched on, each once: what its drop orders the return of
    /// its leases after.
    launched: Mutex<Vec<Stream>>,
}

impl std::fmt::Debug for CudaRecording {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter
            .debug_struct("CudaRecording")
            .field("segments", &self.segments.len())
            .field("kernel_nodes", &self.kernel_nodes)
            .field("leases", &self.leases.len())
            .finish_non_exhaustive()
    }
}

impl Drop for CudaRecording {
    fn drop(&mut self) {
        // The executables and templates are queued for destruction first; the driver releases an
        // executable still in flight once it completes.
        drop(std::mem::take(&mut self.segments));

        let leases = std::mem::take(&mut self.leases);
        let launched = std::mem::take(
            &mut *self
                .launched
                .get_mut()
                .unwrap_or_else(PoisonError::into_inner),
        );
        if leases.is_empty() || launched.is_empty() || platform::reclaim::discarding() {
            return;
        }

        // One point per stream marks the recording's last replay there: everything queued on
        // the stream so far, which every replay of the recording was. A stream on which no point
        // can be recorded (a context that faulted) is waited for whole instead.
        let mut marks = Vec::with_capacity(launched.len());
        for stream in launched {
            match Point::record(&stream) {
                Ok(point) => marks.push(Mark::Point(point)),
                Err(_) => marks.push(Mark::Stream(stream)),
            }
        }
        platform::reclaim::defer(move || {
            let mut waited = Ok(());
            for mark in marks {
                let result = match mark {
                    Mark::Point(point) => point.wait().map(drop),
                    Mark::Stream(stream) => stream.synchronize(),
                };
                if waited.is_ok() {
                    waited = result;
                }
            }
            // The leases go whatever the wait reported: a device whose work failed runs none of
            // it any longer.
            drop(leases);
            waited
        });
    }
}

/// What a dropped recording's leases are returned after: a point recorded behind its last
/// replay on a stream, or the stream itself when no point could be recorded there.
enum Mark {
    Point(Point),
    Stream(Stream),
}

// SAFETY: the driver's graphs and executables may be used from any thread; host work is `Send`
// and `Sync` by its type.
unsafe impl Send for CudaRecording {}
// SAFETY: as above; a recording is only read once made, but by `instantiate`.
unsafe impl Sync for CudaRecording {}

impl CudaRecording {
    /// Captures `forward` on the stream of the context installed on this thread.
    ///
    /// # Errors
    ///
    /// When the thread has no context, its context launches nothing (a meta context), another
    /// capture is in progress on the thread, `forward` fails, or the driver refuses the capture.
    pub(crate) fn capture(forward: &mut dyn FnMut() -> tensor::Result<()>) -> Result<Self> {
        let context = current("a capture")?;
        let stream = context.stream().cloned().ok_or(Error::Break(
            "a meta context records no device work to replay".into(),
        ))?;

        // The capture's first segment copies every offloaded layer it reads, and holds no copy
        // issued before it ([`crate::offload`]).
        context.end_offload_stretch()?;
        let capture = Capture::begin(&stream, CaptureMode::Relaxed)?;
        let began = SESSION.with(|session| {
            let mut session = session.borrow_mut();
            if session.is_some() {
                return false;
            }

            // The context's allocator region is every block a forward's tensors take, and the
            // destination of the input copies a replay issues before the graph.
            let mut leases = Leases::default();
            if let Some(region) = context.allocator.region() {
                leases.hold(region);
            }
            *session = Some(Session {
                stream: stream.clone(),
                capture: Some(capture),
                ended: Vec::new(),
                leases,
            });
            true
        });
        if !began {
            return Err(Error::Break(
                "a capture is already in progress on this thread".into(),
            ));
        }

        // The forward's graph breaks end the segment being captured, for as long as it runs.
        let breaks: Arc<dyn Fn(HostWork) -> Result<()> + Send + Sync> = Arc::new(take_break);
        context.set_breaks(Some(breaks));
        let output = forward();
        context.set_breaks(None);

        // The last segment's offloaded-layer copies are joined before its capture ends, which
        // refuses work left on a stream the capture forked.
        let joined = match &output {
            Ok(()) => context.end_offload_stretch(),
            Err(_) => Ok(()),
        };

        // The session is taken back whatever the forward returned: dropping it ends the
        // driver's capture, so a failed forward leaves the stream usable.
        let Some(mut session) = SESSION.with(|session| session.borrow_mut().take()) else {
            context.discard_offload();
            return Err(Error::Break(
                "the capture's session was taken during its forward".into(),
            ));
        };
        if let Err(error) = output {
            context.discard_offload();
            return Err(Error::Break(Box::new(error)));
        }
        if let Err(error) = joined {
            context.discard_offload();
            return Err(error);
        }

        let last = session
            .capture
            .take()
            .ok_or_else(|| Error::Break("the capture ended before its forward did".into()))?
            .end()?;

        let mut segments: Vec<Segment> = session
            .ended
            .into_iter()
            .map(|(template, work)| Segment {
                exec: None,
                template,
                then: Some(work),
            })
            .collect();
        segments.push(Segment {
            exec: None,
            template: last,
            then: None,
        });

        let mut kernel_nodes = 0;
        for segment in &segments {
            for node in segment.template.nodes()? {
                if node.kind()? == GraphNodeKind::Kernel {
                    kernel_nodes += 1;
                }
            }
        }
        Ok(Self {
            segments,
            kernel_nodes,
            leases: session.leases.held,
            launched: Mutex::default(),
        })
    }

    /// A recording of the same forward whose kernel nodes launch other functions: each segment's
    /// template copied with the node of every pair's first function launching its second
    /// ([`platform::Graph::with_functions`]), each break's host work the same. The copy is not
    /// instantiated, and this recording and its executables are left as they are. Returns the
    /// copy and the number of kernel nodes whose function it replaced.
    fn with_functions(&self, functions: &[(&Function, Retarget<'_>)]) -> Result<(Self, usize)> {
        let mut segments = Vec::with_capacity(self.segments.len());
        let mut replaced = 0;
        for segment in &self.segments {
            let (template, nodes) = segment.template.with_functions(functions)?;
            replaced += nodes;
            segments.push(Segment {
                exec: None,
                template,
                then: segment.then.clone(),
            });
        }
        Ok((
            Self {
                segments,
                kernel_nodes: self.kernel_nodes,
                leases: self.leases.clone(),
                launched: Mutex::default(),
            },
            replaced,
        ))
    }

    /// Launches every segment on `stream`, after the work already queued on it, and between two
    /// segments runs the host work of the break that separates them.
    ///
    /// # Errors
    ///
    /// A recording not instantiated, a launch the driver refuses, or host work that fails.
    pub(crate) fn launch(&self, stream: &Stream) -> Result<()> {
        {
            let mut launched = self.launched.lock().unwrap_or_else(PoisonError::into_inner);
            if !launched.iter().any(|held| held.raw() == stream.raw()) {
                launched.push(stream.clone());
            }
        }
        for segment in &self.segments {
            let exec = segment.exec.as_ref().ok_or(Error::Break(
                "the recording is replayed before it is instantiated".into(),
            ))?;
            exec.launch(stream)?;

            if let Some(work) = &segment.then {
                work().map_err(Error::Break)?;
            }
        }
        Ok(())
    }
}

impl Recording for CudaRecording {
    fn as_any(&self) -> &dyn std::any::Any {
        self
    }

    fn instantiate(&mut self) -> tensor::Result<()> {
        // Every executable is made before any replaces the one it renews, so a refusal leaves
        // the recording as it was. An executable still in flight is released by the driver when
        // it completes.
        let mut made = Vec::with_capacity(self.segments.len());
        for segment in &self.segments {
            made.push(segment.template.instantiate().map_err(Error::Platform)?);
        }
        for (segment, exec) in self.segments.iter_mut().zip(made) {
            segment.exec = Some(exec);
        }
        Ok(())
    }

    fn launches(&self) -> u64 {
        self.kernel_nodes
    }

    fn segments(&self) -> usize {
        self.segments.len()
    }
}

/// The recording of the forward `recording` captured with each pair of `replaced` taking effect:
/// every kernel node that launches the cubin of a pair's first module launches the second's, a
/// module compiled from another source for the same calls, with that module's own block and
/// dynamic shared memory over the node's grid and arguments ([`Image::replacement`] states when
/// it may). The recording itself, and every executable of it, is left as it is, so the copy is
/// instantiated beside it and the two serve their generations side by side. Returns the copy
/// and the number of kernel nodes whose function it replaced; a meta forward's recording, which
/// launches nothing, is copied as it is.
///
/// # Errors
///
/// [`Error::KernelForm`] for a pair of a native module, whose launches only a capture records;
/// the driver's refusal of a copy.
pub fn retarget(
    recording: &dyn Recording,
    replaced: &[(Arc<Image>, Arc<Image>)],
) -> Result<(Box<dyn Recording>, usize)> {
    if recording.as_any().is::<MetaRecording>() {
        return Ok((Box::new(MetaRecording), 0));
    }
    let recording = recording
        .as_any()
        .downcast_ref::<CudaRecording>()
        .ok_or_else(|| Error::Break("a recording of no device this backend captures".into()))?;

    let mut functions = Vec::with_capacity(replaced.len());
    for (kept, next) in replaced {
        let native = |image: &Image| Error::KernelForm {
            operator: "launch",
            kernel: image.name().to_owned(),
            expected: "cubin",
            actual: "native",
        };
        let (function, _) = kept.retarget().ok_or_else(|| native(kept))?;
        let (_, retarget) = next.retarget().ok_or_else(|| native(next))?;
        functions.push((function, retarget));
    }
    let (copy, nodes) = recording.with_functions(&functions)?;
    Ok((Box::new(copy), nodes))
}

/// Clones the uninstantiated graph templates and host breaks of `recording` without calling CUDA,
/// so a background worker can retarget the templates concurrently while the serving executable
/// stays untouched on the serving thread.
///
/// # Errors
///
/// When `recording` is neither a meta recording nor a CUDA recording.
pub fn clone_templates(recording: &dyn Recording) -> Result<Box<dyn Recording>> {
    if recording.as_any().is::<MetaRecording>() {
        return Ok(Box::new(MetaRecording));
    }
    let recording = recording
        .as_any()
        .downcast_ref::<CudaRecording>()
        .ok_or_else(|| Error::Break("a recording of no device this backend captures".into()))?;
    let segments = recording
        .segments
        .iter()
        .map(|segment| Segment {
            exec: None,
            template: segment.template.clone(),
            then: segment.then.clone(),
        })
        .collect();
    Ok(Box::new(CudaRecording {
        segments,
        kernel_nodes: recording.kernel_nodes,
        leases: recording.leases.clone(),
        launched: Mutex::default(),
    }))
}

/// What a meta forward records: nothing, since it launches nothing. Its replay performs nothing.
#[derive(Debug)]
pub(crate) struct MetaRecording;

impl Recording for MetaRecording {
    fn as_any(&self) -> &dyn std::any::Any {
        self
    }

    fn instantiate(&mut self) -> tensor::Result<()> {
        Ok(())
    }

    fn launches(&self) -> u64 {
        0
    }

    fn segments(&self) -> usize {
        1
    }
}
