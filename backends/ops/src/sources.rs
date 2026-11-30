//! The kernel sources a generation compiles from.
//!
//! A package's kernel sources are the files of its `kernels` directory: data of the package that
//! the base reads and compiles, never code of its module. A kernel's `launch` names each file of
//! its source by its package and its path there (`evoserve::kernel_file!`), and the base computes
//! the module's key from the digests of the files named ([`compile::Key::of`]), so no source text
//! crosses into a module or out of it, and nothing is hashed per launch. A generation holds the
//! sources it compiles from ([`crate::Generation::with_sources`]): a generation of other sources
//! computes other keys for exactly the calls whose sources name a changed file, with every module,
//! every launch table and every other key the same ([`crate::Generation::replaced`]).

use std::borrow::Cow;
use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::sync::{Arc, LazyLock, Mutex, PoisonError};

use compile::{Build, File, Key, Source, Value};

use crate::kernel::Image;
use crate::{Error, Result};

/// One file of a package's kernel sources: the digest its package's revision records
/// ([`compile::digest`]) and its text, which a compile job writes into its workspace.
#[derive(Clone, Debug)]
pub struct Text {
    pub digest: String,
    pub text: Arc<str>,
}

/// The kernel sources of the packages a generation's modules are built from: each package's
/// files by their path in its `kernels` directory.
#[derive(Clone, Debug, Default)]
pub struct Sources {
    packages: BTreeMap<String, BTreeMap<String, Text>>,
}

impl Sources {
    /// The sources `packages` state, each package's files by path to their digest, with the
    /// text of each read by `read` from its digest, or taken from `kept`, sources a generation
    /// already holds, for a file of the same digest there.
    ///
    /// # Errors
    ///
    /// [`Error::Compile`] when `read` fails, or reads bytes of another digest or bytes that are
    /// no UTF-8 text.
    pub fn read(
        packages: &BTreeMap<String, BTreeMap<String, String>>,
        kept: Option<&Self>,
        read: impl Fn(&str) -> std::io::Result<Vec<u8>>,
    ) -> Result<Self> {
        let mut sources = Self::default();
        for (package, files) in packages {
            let mut texts = BTreeMap::new();
            for (file, digest) in files {
                let held = kept
                    .and_then(|kept| kept.packages.get(package))
                    .and_then(|kept| kept.get(file))
                    .filter(|held| held.digest == *digest);
                let text = match held {
                    Some(held) => held.clone(),
                    None => {
                        let bytes = read(digest).map_err(|error| {
                            Error::Compile(format!(
                                "reading the kernel source {package}/{file} ({digest}): {error}"
                            ))
                        })?;
                        Text::of(&bytes, digest).map_err(|reason| {
                            Error::Compile(format!("the kernel source {package}/{file}: {reason}"))
                        })?
                    }
                };
                texts.insert(file.clone(), text);
            }
            sources.packages.insert(package.clone(), texts);
        }
        Ok(sources)
    }

    /// The sources of `files`, each `(package, path in its kernels directory, text)`.
    pub fn of<'a>(files: impl IntoIterator<Item = (&'a str, &'a str, &'a str)>) -> Self {
        let mut sources = Self::default();
        for (package, file, text) in files {
            sources.packages.entry(package.to_owned()).or_default().insert(
                file.to_owned(),
                Text {
                    digest: compile::digest(text.as_bytes()),
                    text: Arc::from(text),
                },
            );
        }
        sources
    }

    /// The file `file` of `package`'s kernel sources.
    ///
    /// # Errors
    ///
    /// [`Error::Compile`] when the sources hold no such file: a kernel names a file its package
    /// does not hold in its `kernels` directory.
    pub fn file(&self, package: &str, file: &str) -> Result<&Text> {
        let Some(files) = self.packages.get(package) else {
            let held: Vec<&str> = self.packages.keys().map(String::as_str).collect();
            return Err(Error::Compile(format!(
                "a kernel names {file} of package {package}, whose kernel sources these sources \
                 do not hold (they hold those of {held:?})"
            )));
        };
        files.get(file).ok_or_else(|| {
            Error::Compile(format!(
                "a kernel names {file} of package {package}, which is none of the {} files of \
                 the package's kernels directory these sources hold",
                files.len()
            ))
        })
    }

    /// Every file of these sources, as `(package, path in its kernels directory, file)`, by
    /// package and path.
    pub fn files(&self) -> impl Iterator<Item = (&str, &str, &Text)> {
        self.packages.iter().flat_map(|(package, files)| {
            files
                .iter()
                .map(move |(file, text)| (package.as_str(), file.as_str(), text))
        })
    }

    /// The files whose digest differs between these sources and `other`, or that only one of
    /// them holds, as `(package, path)`.
    pub fn changed(&self, other: &Self) -> BTreeSet<(String, String)> {
        let digests = |sources: &Self| -> BTreeMap<(String, String), String> {
            sources
                .packages
                .iter()
                .flat_map(|(package, files)| {
                    files.iter().map(|(file, text)| {
                        ((package.clone(), file.clone()), text.digest.clone())
                    })
                })
                .collect()
        };
        let (mine, theirs) = (digests(self), digests(other));
        mine.keys()
            .chain(theirs.keys())
            .filter(|name| mine.get(*name) != theirs.get(*name))
            .cloned()
            .collect()
    }
}

impl Text {
    /// The text of `bytes`, which are of `digest`.
    fn of(bytes: &[u8], digest: &str) -> std::result::Result<Self, String> {
        let read = compile::digest(bytes);
        if read != digest {
            return Err(format!("its bytes are of digest {read}, not {digest}"));
        }
        let text = std::str::from_utf8(bytes).map_err(|error| format!("not UTF-8: {error}"))?;
        Ok(Self {
            digest: digest.to_owned(),
            text: Arc::from(text),
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Sources read by digest keep the texts of the files a generation holds at the same digest
    /// and read the others, and a read of bytes of another digest is refused.
    #[test]
    fn sources_read_each_file_by_its_digest() {
        let kept = Sources::of([("kernels", "a.py", "one"), ("kernels", "b.cu", "two")]);
        let three = compile::digest(b"three");
        let stated = BTreeMap::from([(
            "kernels".to_owned(),
            BTreeMap::from([
                ("a.py".to_owned(), compile::digest(b"one")),
                ("b.cu".to_owned(), three.clone()),
            ]),
        )]);

        let read = Sources::read(&stated, Some(&kept), |digest| {
            assert_eq!(digest, three, "only the changed file is read");
            Ok(b"three".to_vec())
        })
        .unwrap();
        assert_eq!(&*read.file("kernels", "b.cu").unwrap().text, "three");
        assert_eq!(
            read.changed(&kept),
            BTreeSet::from([("kernels".to_owned(), "b.cu".to_owned())])
        );

        let refused = Sources::read(&stated, None, |_| Ok(b"other".to_vec()));
        assert!(refused.is_err());
        assert!(read.file("kernels", "c.py").is_err());
    }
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

/// What every module key this process computed stands for: its source and constants. A key is a
/// digest of them, so the map is a function and never goes stale; it is how the base turns the
/// keys a profile run's launch tables name into what compile jobs compile.
static REQUESTS: LazyLock<Mutex<HashMap<Key, compile::Request>>> = LazyLock::new(Mutex::default);

/// Records what `key` stands for, once.
pub(crate) fn remember<S, F>(key: &Key, source: &Source<S, F>, constants: &[(S, Value)])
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
/// key of the same call ([`Generation::replaced`]).
static NAMED: LazyLock<Mutex<HashMap<Key, NamedCall>>> = LazyLock::new(Mutex::default);

/// A source a package names, by name, with the constants one call compiled it with.
type NamedCall = (Named, Vec<(String, Value)>);

/// Records what `key`, the key of a source a package names, stands for: the compile request of
/// the files' texts, and the source by name with its constants.
fn remember_named(key: &Key, request: compile::Request, named: NamedCall) {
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

/// Remembers what `key`, the key `generation` computed of `source` with `constants`, stands for,
/// unless it is remembered: a key [`forget_requests`] dropped is remembered again by the next call
/// that reaches it.
pub(crate) fn remember_once(
    generation: &Generation,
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

/// The source by name and the constants `key` was computed from, for a key of a source a
/// package names; `None` for any other key.
fn named(key: &Key) -> Option<NamedCall> {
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

/// Drops remembered compile requests for `keys` whose loaded images have been evicted from
/// every device cache. A future profile run reaching any of these keys re-records its request.
pub(crate) fn forget_requests(keys: &[Key]) -> usize {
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
    pub(crate) source: Named,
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
        source: &Named,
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
        source: &Named,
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
            let Some((source, constants)) = named(key) else {
                continue;
            };
            let next = self.named_key(&source, &constants)?;
            if next != *key {
                let request = self.named_request(&next, &source, &constants)?;
                remember_named(&next, request, (source, constants));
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
        decode: impl FnOnce(&[u8]) -> Result<(Named, Vec<(String, compile::Value)>)>,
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
        let build = Arc::new(compile::Build::new("t", "sm_100a", "NVIDIA GB200"));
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
        let build = Arc::new(compile::Build::new("t", "sm_100a", "NVIDIA GB200"));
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
        let generation = Arc::new(Generation::new(1).with_build(Arc::new(compile::Build::new(
            "t",
            "sm_100a",
            "NVIDIA GB200",
        ))));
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
