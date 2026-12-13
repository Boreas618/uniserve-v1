//! The kernel sources a generation compiles from.
//!
//! A package's kernel sources are the files of its `kernels` directory: data of the package that
//! the base reads and compiles, never code of its module. A kernel's `launch` names each file of
//! its source by its package and its path there (`hlse::kernel_file!`), and the base computes
//! the module's key from the digests of the files named ([`builder::Key::of`]), so no source text
//! crosses into a module or out of it, and nothing is hashed per launch. A generation holds the
//! sources it compiles from ([`crate::Generation::with_sources`]): a generation of other sources
//! computes other keys for exactly the calls whose sources name a changed file, with every module,
//! every launch table and every other key the same ([`crate::Generation::replaced`]).

use std::cell::RefCell;
use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::marker::PhantomData;
use std::path::PathBuf;
use std::sync::{Arc, LazyLock, Mutex, MutexGuard, PoisonError};

use builder::{Build, Key, Kind};
use hlse::compute::{Constant, File as KernelFile, Source};
use platform::DeviceId;

use crate::dispatch::StagedModule;
use crate::kernel::Image;
use crate::{Error, Result};

/// One file of a package's kernel sources: the digest its package's revision records
/// ([`builder::digest`]) and its text, which a compile job writes into its workspace.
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
            sources
                .packages
                .entry(package.to_owned())
                .or_default()
                .insert(
                    file.to_owned(),
                    Text {
                        digest: builder::digest(text.as_bytes()),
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
                    files
                        .iter()
                        .map(|(file, text)| ((package.clone(), file.clone()), text.digest.clone()))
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
        let read = builder::digest(bytes);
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
        let three = builder::digest(b"three");
        let stated = BTreeMap::from([(
            "kernels".to_owned(),
            BTreeMap::from([
                ("a.py".to_owned(), builder::digest(b"one")),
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

/// A source a package names, by name, with the constants one call compiled it with.
pub(crate) type NamedCall = (
    Source<String, Vec<KernelFile<String>>>,
    Vec<Constant<String>>,
);

/// Verified host-side artifact for one compiled module key: its cache directory and staged
/// payload ready to load onto any GPU context in this process.
pub type StagedArtifact = (PathBuf, Arc<StagedModule>);

/// Result of looking up a batch of keys on one device inside [`KernelCatalog::lookup_images`].
pub struct ImageLookup<I = Image> {
    /// Keys already loaded on the device, each pinned by its [`KernelHandle`].
    pub cached: Vec<(Key, Arc<I>, KernelHandle)>,
    /// Keys not yet loaded on the device, each pinned by its [`KernelHandle`] until loaded.
    pub missing: Vec<(Key, KernelHandle)>,
}

/// Reference-counted pin keeping a kernel key's catalog entry (its compile request, named-source
/// metadata, and host-staged artifact) alive across concurrent slot preparation and reclamation.
///
/// Dropping a handle only decrements an atomic reference count with zero lock acquisition and zero
/// CUDA calls during active serving. The catalog reclaims an entry only at explicit reclaim
/// boundaries once no device holds a loaded image for that key and zero external handles remain.
#[derive(Clone, Debug)]
pub struct KernelHandle {
    pin: Arc<Key>,
}

impl KernelHandle {
    /// The compile key pinned by this handle.
    pub fn key(&self) -> &Key {
        &self.pin
    }
}

/// One unified reference-counted entry in [`KernelCatalog`] owning every piece of durable state
/// associated with a single module key.
struct CatalogEntry<I, S> {
    /// Shared pin token handed out via [`KernelHandle`]. The entry has external owners whenever
    /// `Arc::strong_count(&self.pin) > 1`.
    pin: Arc<Key>,
    /// Compile request remembered when a profile run or source replacement keyed this module.
    request: Option<builder::Request>,
    /// Named package source and compile constants used by [`Generation::replaced`].
    named: Option<NamedCall>,
    /// Verified host-side staged artifact shared across all devices in this process.
    staged: Option<Arc<S>>,
    /// Loaded per-device images, each paired with its last-used monotonic LRU tick.
    images: HashMap<DeviceId, (Arc<I>, u64)>,
}

impl<I, S> CatalogEntry<I, S> {
    fn new(key: &Key) -> Self {
        Self {
            pin: Arc::new(key.clone()),
            request: None,
            named: None,
            staged: None,
            images: HashMap::new(),
        }
    }

    fn handle(&self) -> KernelHandle {
        KernelHandle {
            pin: Arc::clone(&self.pin),
        }
    }

    fn is_pinned(&self) -> bool {
        Arc::strong_count(&self.pin) > 1
    }

    fn is_reclaimable(&self) -> bool {
        self.images.is_empty()
            && !self.is_pinned()
            && self
                .staged
                .as_ref()
                .is_none_or(|staged| Arc::strong_count(staged) == 1)
    }
}

struct CatalogState<I, S> {
    tick: u64,
    entries: HashMap<Key, CatalogEntry<I, S>>,
}

impl<I, S> Default for CatalogState<I, S> {
    fn default() -> Self {
        Self {
            tick: 0,
            entries: HashMap::new(),
        }
    }
}

/// Single process-wide reference-counted catalog owning every kernel key's compile request,
/// named-source metadata, host-staged artifact, and per-device loaded images under one mutex.
///
/// Unifying every kernel-key table behind one reference-counted entry prevents cross-slot eviction
/// races: a quiescent boundary may unload an unreferenced device image (`Arc::strong_count == 1`)
/// to reclaim device memory, while the entry itself (`request`, `named`, `staged`) is reclaimed if
/// and only if no device holds an image and zero live [`KernelHandle`] or staged-artifact handles
/// remain.
pub struct KernelCatalog<I = Image, S = StagedArtifact> {
    state: Mutex<CatalogState<I, S>>,
}

impl<I, S> Default for KernelCatalog<I, S> {
    fn default() -> Self {
        Self::new()
    }
}

impl<I, S> KernelCatalog<I, S> {
    /// Creates an empty kernel catalog.
    #[must_use]
    pub fn new() -> Self {
        Self {
            state: Mutex::new(CatalogState::default()),
        }
    }

    fn lock(&self) -> MutexGuard<'_, CatalogState<I, S>> {
        self.state.lock().unwrap_or_else(PoisonError::into_inner)
    }

    fn entry_mut<'a>(
        entries: &'a mut HashMap<Key, CatalogEntry<I, S>>,
        key: &Key,
    ) -> &'a mut CatalogEntry<I, S> {
        entries
            .entry(key.clone())
            .or_insert_with(|| CatalogEntry::new(key))
    }

    /// Derives the unreferenced-image retention budget when device memory is within reservation:
    /// retains at most one rollback generation's worth of unreferenced images (matching the
    /// currently referenced active image working set, or `0` when idle or when `exceeded`).
    fn image_retention_target(entries: &HashMap<Key, CatalogEntry<I, S>>, exceeded: bool) -> usize {
        if exceeded {
            return 0;
        }
        entries
            .values()
            .flat_map(|entry| entry.images.values())
            .filter(|(image, _)| Arc::strong_count(image) > 1)
            .count()
    }

    /// Pins `key` in the catalog, creating an entry if absent, and returns its handle.
    pub fn pin_key(&self, key: &Key) -> KernelHandle {
        let mut state = self.lock();
        Self::entry_mut(&mut state.entries, key).handle()
    }

    /// Pins every key in `keys` under a single lock acquisition, creating entries if absent.
    pub fn pin_keys<'a>(&self, keys: impl IntoIterator<Item = &'a Key>) -> Vec<KernelHandle> {
        let mut state = self.lock();
        keys.into_iter()
            .map(|key| Self::entry_mut(&mut state.entries, key).handle())
            .collect()
    }

    /// Clones a handle for each key in `keys` that already has a catalog entry, without creating
    /// stub entries for unknown keys.
    pub(crate) fn try_pin_batch<'a>(
        &self,
        keys: impl IntoIterator<Item = &'a Key>,
    ) -> Vec<Option<KernelHandle>> {
        let state = self.lock();
        keys.into_iter()
            .map(|key| state.entries.get(key).map(CatalogEntry::handle))
            .collect()
    }

    /// Records what `key` stands for (its compile request and named package source/constants) and
    /// returns a [`KernelHandle`] keeping the entry alive.
    pub(crate) fn remember_named(
        &self,
        key: &Key,
        request: builder::Request,
        named: NamedCall,
    ) -> KernelHandle {
        let mut state = self.lock();
        let entry = Self::entry_mut(&mut state.entries, key);
        entry.request.get_or_insert(request);
        entry.named.get_or_insert(named);
        entry.handle()
    }

    /// Remembers what `key`, the key `generation` computed of `source` with `constants`, stands
    /// for, unless already remembered, and returns a [`KernelHandle`] keeping the entry alive.
    pub(crate) fn remember_once(
        &self,
        generation: &Generation,
        key: &Key,
        source: &Source<String, Vec<KernelFile<String>>>,
        constants: &[Constant<String>],
    ) -> Result<KernelHandle> {
        {
            let state = self.lock();
            if let Some(entry) = state.entries.get(key)
                && entry.named.is_some()
                && entry.request.is_some()
            {
                return Ok(entry.handle());
            }
        }
        let request = generation.named_request(key, source, constants)?;
        Ok(self.remember_named(key, request, (source.clone(), constants.to_vec())))
    }

    /// Records `request` for `key` if not already present and returns a [`KernelHandle`] keeping
    /// the entry alive.
    pub fn remember_request(&self, key: &Key, request: builder::Request) -> KernelHandle {
        let mut state = self.lock();
        let entry = Self::entry_mut(&mut state.entries, key);
        entry.request.get_or_insert(request);
        entry.handle()
    }

    /// Returns the compile request remembered for `key`, if any.
    pub fn request(&self, key: &Key) -> Option<builder::Request> {
        self.lock()
            .entries
            .get(key)
            .and_then(|entry| entry.request.clone())
    }

    /// Returns the named package source and constants remembered for `key`, if any.
    pub(crate) fn named(&self, key: &Key) -> Option<NamedCall> {
        self.lock()
            .entries
            .get(key)
            .and_then(|entry| entry.named.clone())
    }

    /// Looks up cached images on `device` for every key in `keys`, bumping each hit's LRU tick
    /// and returning pinned cached and missing partitions under one lock acquisition.
    ///
    /// Both cached and missing keys receive a [`KernelHandle`] so concurrent reclamation cannot
    /// drop any key's compile request or staged artifact before loading completes.
    pub fn lookup_images(&self, device: DeviceId, keys: &BTreeSet<Key>) -> ImageLookup<I> {
        let mut state = self.lock();
        let CatalogState { tick, entries } = &mut *state;
        let mut cached = Vec::with_capacity(keys.len());
        let mut missing = Vec::new();
        for key in keys {
            let entry = Self::entry_mut(entries, key);
            let pin = entry.handle();
            if let Some((image, last_used)) = entry.images.get_mut(&device) {
                *tick = tick.saturating_add(1);
                *last_used = *tick;
                cached.push((key.clone(), Arc::clone(image), pin));
            } else {
                missing.push((key.clone(), pin));
            }
        }
        ImageLookup { cached, missing }
    }

    /// Inserts newly loaded device images for `device`, advancing the LRU tick for each entry.
    pub fn install_images(&self, device: DeviceId, loaded: &[(Key, Arc<I>)]) {
        if loaded.is_empty() {
            return;
        }
        let mut state = self.lock();
        for (key, image) in loaded {
            state.tick = state.tick.saturating_add(1);
            let tick = state.tick;
            let entry = Self::entry_mut(&mut state.entries, key);
            entry.images.insert(device, (Arc::clone(image), tick));
        }
    }

    /// Looks up cached host-staged artifacts for `keys` and returns `(staged, handle)` for each
    /// key under one lock acquisition.
    pub fn lookup_staged_and_pin(&self, keys: &[Key]) -> Vec<(Option<Arc<S>>, KernelHandle)> {
        let mut state = self.lock();
        keys.iter()
            .map(|key| {
                let entry = Self::entry_mut(&mut state.entries, key);
                (entry.staged.as_ref().map(Arc::clone), entry.handle())
            })
            .collect()
    }

    /// Stores verified host-staged artifacts into their catalog entries under one lock.
    pub fn install_staged(&self, items: &[(Key, Arc<S>)]) {
        if items.is_empty() {
            return;
        }
        let mut state = self.lock();
        for (key, staged) in items {
            let entry = Self::entry_mut(&mut state.entries, key);
            entry.staged = Some(Arc::clone(staged));
        }
    }

    /// Total number of per-device loaded images currently cached across all entries.
    pub fn cached_image_count(&self) -> usize {
        self.lock()
            .entries
            .values()
            .map(|entry| entry.images.len())
            .sum()
    }

    /// Total number of kernel-key entries currently tracked in the catalog.
    pub fn entry_count(&self) -> usize {
        self.lock().entries.len()
    }

    /// Whether any cached device image has no external generation reference
    /// (`Arc::strong_count == 1`).
    pub fn holds_unused_images(&self) -> bool {
        self.lock()
            .entries
            .values()
            .flat_map(|entry| entry.images.values())
            .any(|(image, _)| Arc::strong_count(image) == 1)
    }

    /// Number of unreferenced device images exceeding the retention target (`0` when `exceeded`,
    /// otherwise the currently referenced active working-set size).
    pub fn excess_unused_images(&self, exceeded: bool) -> usize {
        let state = self.lock();
        let kept = Self::image_retention_target(&state.entries, exceeded);
        let unused = state
            .entries
            .values()
            .flat_map(|entry| entry.images.values())
            .filter(|(image, _)| Arc::strong_count(image) == 1)
            .count();
        unused.saturating_sub(kept)
    }

    /// Reclaims up to `max_evict` (or all, when `None`) oldest unreferenced device images above
    /// the retention target, and atomically removes any catalog entry (`request`, `named`,
    /// `staged`) that holds no device images, no live [`KernelHandle`], and no external holder of
    /// its staged artifact.
    ///
    /// Evicted device images and staged artifacts are dropped outside the catalog lock so CUDA
    /// driver unloads (`cuLibraryUnload`) and handle closes never contend with concurrent lookups.
    /// Returns the number of device images unloaded.
    pub fn reclaim_unused(&self, exceeded: bool, max_evict: Option<usize>) -> usize {
        let (dropped_images, dropped_staged) = {
            let mut state = self.lock();
            let max_unused = Self::image_retention_target(&state.entries, exceeded);
            let mut unused: Vec<(bool, u64, DeviceId, Key)> = Vec::new();
            for (key, entry) in &state.entries {
                let pinned = entry.is_pinned();
                for (&device, (image, last_used)) in &entry.images {
                    if Arc::strong_count(image) == 1 {
                        unused.push((pinned, *last_used, device, key.clone()));
                    }
                }
            }

            let mut dropped_images = Vec::new();
            if unused.len() > max_unused {
                // Evict unpinned keys before keys actively pinned by another slot, oldest first.
                unused.sort_by_key(|&(pinned, last_used, _, _)| (pinned, last_used));
                let mut evict_count = unused.len() - max_unused;
                if let Some(limit) = max_evict {
                    evict_count = evict_count.min(limit);
                }
                dropped_images.reserve(evict_count);
                for (_, _, device, key) in unused.into_iter().take(evict_count) {
                    if let Some(entry) = state.entries.get_mut(&key)
                        && let Some((image, _)) = entry.images.remove(&device)
                    {
                        dropped_images.push(image);
                    }
                }
            }

            let mut dropped_staged = Vec::new();
            state.entries.retain(|_, entry| {
                if entry.is_reclaimable() {
                    if let Some(staged) = entry.staged.take() {
                        dropped_staged.push(staged);
                    }
                    false
                } else {
                    true
                }
            });
            (dropped_images, dropped_staged)
        };

        let unloaded = dropped_images.len();
        drop(dropped_images);
        drop(dropped_staged);
        unloaded
    }

    /// Reclaims catalog entries for `keys` that hold no device images, no live [`KernelHandle`],
    /// and no external holder of their staged artifact. Entries that are still pinned or cached on
    /// any device are preserved. Returns the number of entries removed.
    pub fn prune_unpinned(&self, keys: &[Key]) -> usize {
        if keys.is_empty() {
            return 0;
        }
        let mut dropped_staged = Vec::new();
        let removed = {
            let mut state = self.lock();
            let mut removed = 0_usize;
            for key in keys {
                let reclaimable = state
                    .entries
                    .get(key)
                    .is_some_and(CatalogEntry::is_reclaimable);
                if reclaimable && let Some(mut entry) = state.entries.remove(key) {
                    if let Some(staged) = entry.staged.take() {
                        dropped_staged.push(staged);
                    }
                    removed += 1;
                }
            }
            removed
        };
        drop(dropped_staged);
        removed
    }
}

/// Process-wide unified kernel catalog owning compile requests, named-source metadata, staged
/// artifacts, and loaded device images under one reference-counted table.
static CATALOG: LazyLock<KernelCatalog> = LazyLock::new(KernelCatalog::new);

/// Returns the process-wide unified [`KernelCatalog`].
pub fn catalog() -> &'static KernelCatalog {
    &CATALOG
}

/// Pins every key in `keys` inside the process-wide [`KernelCatalog`].
pub fn pin_keys<'a>(keys: impl IntoIterator<Item = &'a Key>) -> Vec<KernelHandle> {
    CATALOG.pin_keys(keys)
}

/// Pins every existing catalog entry named by a launch table entry
/// (`"<path> <identity> <key>..."`), without creating entries for synthetic/unknown keys.
pub(crate) fn pin_launch_entry(entry: &str) -> Vec<KernelHandle> {
    let keys: Vec<Key> = entry
        .split(' ')
        .skip(2)
        .filter_map(|word| Key::parse(word).ok())
        .collect();
    if keys.is_empty() {
        return Vec::new();
    }
    CATALOG
        .try_pin_batch(keys.iter())
        .into_iter()
        .flatten()
        .collect()
}

/// Remembers what `key`, the key `generation` computed of `source` with `constants`, stands for,
/// returning a [`KernelHandle`] keeping its catalog entry alive.
pub(crate) fn remember_once(
    generation: &Generation,
    key: &Key,
    source: &Source<String, Vec<KernelFile<String>>>,
    constants: &[Constant<String>],
) -> Result<KernelHandle> {
    CATALOG.remember_once(generation, key, source, constants)
}

/// What `key` stands for: the source and constants a `module` call of this process computed it
/// from, or `None` for a key no live entry of this process remembers.
pub fn request(key: &Key) -> Option<builder::Request> {
    CATALOG.request(key)
}

type ScopeSnapshot = (Option<Arc<Build>>, Option<Arc<Sources>>);

/// Per-slot isolated device build and kernel sources shared by `Arc` across all threads belonging
/// to one logical epoch slot inside a resident `hlse engine`.
///
/// Both fields share one mutex so [`SourceScope::generation`] reads a consistent `(build, sources)`
/// snapshot without a torn read between concurrent updates.
struct ScopeState {
    inner: Mutex<ScopeSnapshot>,
}

/// Slot-scoped holder for a logical epoch's device [`Build`] and kernel [`Sources`].
///
/// Cloning a `SourceScope` shares the same underlying slot state across that epoch's control,
/// scheduler, worker, and update threads without touching any sibling epoch slot. Entering a scope
/// on a thread via [`Self::enter`] binds [`Generation::new`] and [`current_scope`] for that thread
/// until the returned [`ScopeGuard`] drops.
#[derive(Clone)]
pub struct SourceScope {
    state: Arc<ScopeState>,
}

impl Default for SourceScope {
    fn default() -> Self {
        Self::new()
    }
}

impl std::fmt::Debug for SourceScope {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let guard = self
            .state
            .inner
            .lock()
            .unwrap_or_else(PoisonError::into_inner);
        formatter
            .debug_struct("SourceScope")
            .field("has_build", &guard.0.is_some())
            .field("has_sources", &guard.1.is_some())
            .finish()
    }
}

impl SourceScope {
    /// Creates an empty isolated slot scope with no build or kernel sources set yet.
    #[must_use]
    pub fn new() -> Self {
        Self::with_build_and_sources(None, None)
    }

    /// Creates an isolated slot scope pre-populated with `build` and `sources`.
    #[must_use]
    pub fn with_build_and_sources(
        build: Option<Arc<Build>>,
        sources: Option<Arc<Sources>>,
    ) -> Self {
        Self {
            state: Arc::new(ScopeState {
                inner: Mutex::new((build, sources)),
            }),
        }
    }

    /// Sets the kernel sources this slot's new generations start from. Existing generations keep
    /// their own sources, and sibling slots are unaffected.
    pub fn set_sources(&self, sources: Arc<Sources>) {
        self.state
            .inner
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .1 = Some(sources);
    }

    /// Sets the device build this slot's new generations start from. Sibling slots are unaffected.
    pub fn set_build(&self, build: Arc<Build>) {
        self.state
            .inner
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .0 = Some(build);
    }

    /// Whether a device build has been configured on this slot scope.
    pub fn has_build(&self) -> bool {
        self.state
            .inner
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .0
            .is_some()
    }

    /// The device build configured on this slot scope, if any.
    pub fn build(&self) -> Option<Arc<Build>> {
        self.state
            .inner
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .0
            .clone()
    }

    /// The kernel sources configured on this slot scope, or empty sources if none were set.
    pub fn sources(&self) -> Arc<Sources> {
        self.state
            .inner
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .1
            .clone()
            .unwrap_or_default()
    }

    /// Constructs a [`Generation`] numbered `number` using this slot scope's current build and
    /// kernel sources.
    #[must_use]
    pub fn generation(&self, number: u64) -> Generation {
        let (build, sources) = {
            let guard = self
                .state
                .inner
                .lock()
                .unwrap_or_else(PoisonError::into_inner);
            (guard.0.clone(), guard.1.clone().unwrap_or_default())
        };
        Generation {
            number,
            modules: HashMap::new(),
            replaced_pins: Mutex::default(),
            build,
            sources,
            message_keys: MessageKeys::default(),
        }
    }

    /// Binds this slot scope on the calling thread until the returned [`ScopeGuard`] drops.
    ///
    /// While entered, [`current_scope`] returns this scope and [`Generation::new`] reads this
    /// scope's build and kernel sources. Re-entrant: nesting restores the previous scope on drop.
    #[must_use = "the scope remains active only while the returned ScopeGuard is held"]
    pub fn enter(&self) -> ScopeGuard {
        let token = ACTIVE_SCOPE.with(|cell| {
            let mut state = cell.borrow_mut();
            state.next_token = state.next_token.wrapping_add(1);
            let token = state.next_token;
            state.stack.push((token, self.clone()));
            token
        });
        ScopeGuard {
            token,
            _not_send: PhantomData,
        }
    }
}

#[derive(Default)]
struct ScopeStack {
    next_token: u64,
    stack: Vec<(u64, SourceScope)>,
}

thread_local! {
    /// Active epoch slot [`SourceScope`] stack bound on the current thread via
    /// [`SourceScope::enter`].
    static ACTIVE_SCOPE: RefCell<ScopeStack> = const {
        RefCell::new(ScopeStack {
            next_token: 0,
            stack: Vec::new(),
        })
    };
}

/// RAII guard removing its own [`SourceScope`] entry from the calling thread on drop.
pub struct ScopeGuard {
    token: u64,
    _not_send: PhantomData<*const ()>,
}

impl Drop for ScopeGuard {
    fn drop(&mut self) {
        let _ = ACTIVE_SCOPE.try_with(|cell| {
            if let Ok(mut state) = cell.try_borrow_mut()
                && let Some(pos) = state.stack.iter().rposition(|(t, _)| *t == self.token)
            {
                state.stack.remove(pos);
            }
        });
    }
}

/// Returns a clone of the [`SourceScope`] currently entered on the calling thread, if any.
pub fn current_scope() -> Option<SourceScope> {
    ACTIVE_SCOPE
        .try_with(|cell| cell.borrow().stack.last().map(|(_, s)| s.clone()))
        .ok()
        .flatten()
}

/// The kernels one runner may launch: the compiled modules and sources its package calls reach.
///
/// Built once and then read-only; an update builds the successor with [`Self::next`] and hands
/// it to the runner at a step boundary.
pub struct Generation {
    number: u64,
    /// The modules this generation loaded, by key ([`crate::compute::module_named`]), each paired
    /// with its catalog pin when present in the process catalog.
    modules: HashMap<Key, (Arc<Image>, Option<KernelHandle>)>,
    /// Catalog pins for replacement keys computed by [`Self::replaced`] under this generation's
    /// sources, keeping their compile requests alive across compilation and staging.
    replaced_pins: Mutex<HashMap<Key, KernelHandle>>,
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
    pub(crate) source: Source<String, Vec<KernelFile<String>>>,
    pub(crate) constants: Vec<Constant<String>>,
}

impl Generation {
    /// The generation numbered `number`, keying its packages' kernels by the calling thread's
    /// active [`SourceScope`] (if entered via [`SourceScope::enter`]) or empty defaults otherwise,
    /// holding no module yet.
    pub fn new(number: u64) -> Self {
        match current_scope() {
            Some(scope) => scope.generation(number),
            None => Self {
                number,
                modules: HashMap::new(),
                replaced_pins: Mutex::default(),
                build: None,
                sources: Arc::new(Sources::default()),
                message_keys: MessageKeys::default(),
            },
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
        let pairs: Vec<(Key, Arc<Image>)> = modules.into_iter().collect();
        let pins = CATALOG.try_pin_batch(pairs.iter().map(|(key, _)| key));
        let mut replaced = self
            .replaced_pins
            .lock()
            .unwrap_or_else(PoisonError::into_inner);
        for ((key, image), pin) in pairs.into_iter().zip(pins) {
            replaced.remove(&key);
            self.modules.insert(key, (image, pin));
        }
        drop(replaced);
        self
    }

    /// This generation without the modules of `keys`: what a successor made with [`Self::next`]
    /// drops of its predecessor's modules once none of its launches reaches them, so a superseded
    /// module is not kept loaded by every later generation.
    #[must_use]
    pub fn without_modules<'k>(mut self, keys: impl IntoIterator<Item = &'k Key>) -> Self {
        let mut replaced = self
            .replaced_pins
            .lock()
            .unwrap_or_else(PoisonError::into_inner);
        for key in keys {
            self.modules.remove(key);
            replaced.remove(key);
        }
        drop(replaced);
        self
    }

    /// Computes the compile-cache key of the source a package names, `source`, with `constants`
    /// for this generation's build: the digest of each file it names, as this generation's
    /// kernel sources hold it, in place of the file's text.
    pub(crate) fn named_key(
        &self,
        source: &Source<String, Vec<KernelFile<String>>>,
        constants: &[Constant<String>],
    ) -> Result<Key> {
        let build = self.build.as_ref().ok_or_else(|| {
            Error::Compile(format!(
                "{}: the context's generation states no device a module is compiled for",
                source.name()
            ))
        })?;
        let source_files = source.files();
        let mut files = Vec::with_capacity(source_files.len());
        for file in source_files {
            let text = self.sources.file(&file.package, &file.file)?;
            files.push((file.path.as_str(), text.digest.clone()));
        }
        Key::of(
            (Kind::of(source), source.module(), source.kernel()),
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
        source: &Source<String, Vec<KernelFile<String>>>,
        constants: &[Constant<String>],
    ) -> Result<builder::Request> {
        let source = source.try_map(Clone::clone, |files| {
            files
                .iter()
                .map(|file| {
                    let text = self.sources.file(&file.package, &file.file)?;
                    Ok(builder::File {
                        path: file.path.clone(),
                        text: text.text.to_string(),
                    })
                })
                .collect::<Result<Vec<_>>>()
        })?;
        Ok(builder::Request {
            key: key.clone(),
            source,
            constants: constants.to_vec(),
        })
    }

    /// The modules of `keys` this generation computes under other keys: for each key a call of
    /// a package's kernel computed under another generation (`crate::compute::module_named`),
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
        let mut new_pins = Vec::new();
        for key in keys {
            let Some((source, constants)) = CATALOG.named(key) else {
                continue;
            };
            let next = self.named_key(&source, &constants)?;
            if next != *key {
                let request = self.named_request(&next, &source, &constants)?;
                let handle = CATALOG.remember_named(&next, request, (source, constants));
                new_pins.push((next.clone(), handle));
                replaced.insert(key.clone(), next);
            }
        }
        if !new_pins.is_empty() {
            let mut pins = self
                .replaced_pins
                .lock()
                .unwrap_or_else(PoisonError::into_inner);
            for (key, handle) in new_pins {
                pins.insert(key, handle);
            }
        }
        Ok(replaced)
    }

    /// The module of `key` this generation loaded.
    pub fn module(&self, key: &Key) -> Option<Arc<Image>> {
        self.modules.get(key).map(|(image, _)| Arc::clone(image))
    }

    /// The keys of every module this generation loaded.
    pub fn module_keys(&self) -> impl Iterator<Item = &Key> {
        self.modules.keys()
    }

    /// The generation's number, which graph capture and release carry.
    pub const fn number(&self) -> u64 {
        self.number
    }

    /// Whether every module the launch entry `key` names is loaded in this
    /// generation: the entry of a call ([`crate::call`]) is the path it resolved to, its kernel's
    /// identity and the key of every module its launch reached. A kernel of the deployment's
    /// module (identity [`crate::PACKAGE`]) is the module's, registered at any path of any
    /// operator, the operators the module itself declares among them, so its entry is held once
    /// its modules are, as is a direct compiled module launch (`"launch module <key>"`); an entry
    /// of any other identity is not held.
    pub fn contains(&self, key: &str) -> bool {
        self.resolves(key)
            && key
                .split(' ')
                .skip(2)
                .all(|word| Key::parse(word).is_ok_and(|key| self.modules.contains_key(&key)))
    }

    /// The loaded images a launch with the launch entry `key` runs: the modules
    /// the entry names that this generation loaded, in the entry's order.
    pub fn images(&self, key: &str) -> Vec<Arc<Image>> {
        if !self.resolves(key) {
            return Vec::new();
        }
        key.split(' ')
            .skip(2)
            .filter_map(|word| Key::parse(word).ok())
            .filter_map(|key| self.modules.get(&key).map(|(image, _)| Arc::clone(image)))
            .collect()
    }

    /// Whether the launch entry `key` resolves to a package kernel or a direct compiled module
    /// launch (`"launch module <key>"`): the entries a generation's modules serve.
    fn resolves(&self, key: &str) -> bool {
        matches!(key.split(' ').nth(1), Some(crate::PACKAGE | "module"))
    }

    /// The generation numbered `number` with this one's build, sources, and modules: what an
    /// update adds its modules to ([`Self::with_modules`]) and drops the ones it supersedes from
    /// ([`Self::without_modules`]).
    pub fn next(&self, number: u64) -> Generation {
        Generation {
            number,
            modules: self.modules.clone(),
            replaced_pins: Mutex::default(),
            build: self.build.clone(),
            sources: Arc::clone(&self.sources),
            message_keys: MessageKeys::default(),
        }
    }

    /// The key of the module `message` names, the bytes a package's kernel sent for it
    /// (`hlse::base::module`), as [`Self::named_key`] computes it of the source and constants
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
        decode: impl FnOnce(
            &[u8],
        ) -> Result<(
            Source<String, Vec<KernelFile<String>>>,
            Vec<Constant<String>>,
        )>,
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
        let mut map = self
            .message_keys
            .0
            .lock()
            .unwrap_or_else(PoisonError::into_inner);
        let bucket = map.entry(digest).or_default();
        if let Some(existing) = bucket.iter().find(|entry| *entry.message == *message) {
            return Ok(Arc::clone(existing));
        }
        bucket.push(Arc::clone(&entry));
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

    use hlse::compute::{File as KernelFile, Source, Value};

    use super::Generation;
    use crate::compute::Sources;

    /// A generation of other kernel sources computes another key for exactly the calls whose
    /// source names a changed file, the same key for every other call, and remembers what each
    /// new key stands for: the changed file's text.
    #[test]
    fn a_generation_of_other_sources_replaces_the_keys_of_the_changed_files() {
        let build = Arc::new(builder::Build::new("t", "sm_100a", "NVIDIA GB200"));
        let serving = Arc::new(
            Generation::new(1)
                .with_build(Arc::clone(&build))
                .with_sources(Arc::new(Sources::of([
                    ("kernels", "a.py", "one"),
                    ("kernels", "b.py", "two"),
                ]))),
        );
        let named = |file: &str| Source::Triton {
            module: "m".to_owned(),
            kernel: "k".to_owned(),
            files: vec![KernelFile {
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
        let build = Arc::new(builder::Build::new("t", "sm_100a", "NVIDIA GB200"));
        let serving = Arc::new(
            Generation::new(1)
                .with_build(Arc::clone(&build))
                .with_sources(Arc::new(Sources::of([("kernels", "c.py", "three")]))),
        );
        let named = Source::Triton {
            module: "m".to_owned(),
            kernel: "k".to_owned(),
            files: vec![KernelFile {
                path: "m.py".to_owned(),
                package: "kernels".to_owned(),
                file: "c.py".to_owned(),
            }],
        };
        let constants = vec![("BLOCK".to_owned(), Value::Integer(64))];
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
            first
        };
        let served_module = keyed(&serving);
        let served = served_module.key().clone();

        let edited = Arc::new(serving.next(2).with_sources(Arc::new(Sources::of([(
            "kernels",
            "c.py",
            "three, edited",
        )]))));
        let replaced_module = keyed(&edited);
        let replaced = replaced_module.key().clone();
        assert_ne!(replaced, served);
        assert_eq!(
            crate::compute::request(&replaced).unwrap().source.files()[0].text,
            "three, edited"
        );

        // While a handle (`Module`) is live, pruning must preserve the entry.
        assert_eq!(
            crate::compute::catalog().prune_unpinned(std::slice::from_ref(&served)),
            0
        );
        assert!(crate::compute::request(&served).is_some());

        // Dropping the last handle allows atomic reclamation; the next call remembers it again.
        drop(served_module);
        assert_eq!(
            crate::compute::catalog().prune_unpinned(std::slice::from_ref(&served)),
            1
        );
        assert!(crate::compute::request(&served).is_none());
        let rekeyed = keyed(&serving);
        assert_eq!(rekeyed.key(), &served);
        assert_eq!(
            crate::compute::request(&served).unwrap().source.files()[0].text,
            "three"
        );
        drop(rekeyed);
        drop(replaced_module);
        let _ = crate::compute::catalog().prune_unpinned(&[served, replaced]);
    }

    /// A message that does not decode is refused with what its decoding refuses.
    #[test]
    fn a_module_message_that_does_not_decode_is_refused() {
        let generation = Arc::new(Generation::new(1).with_build(Arc::new(builder::Build::new(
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

    /// A kernel the deployment's module registers is held by a generation, whatever its
    /// operator, once the modules its launch reached are loaded; an entry of another identity is
    /// not.
    #[test]
    fn a_generation_holds_the_kernels_of_the_deployment_module() {
        let generation = Generation::new(1);
        let unloaded = "a".repeat(64);

        assert!(generation.contains("hc_expand package"));
        assert!(generation.contains("range_marker/attention package"));
        assert!(!generation.contains(&format!("hc_expand package {unloaded}")));
        assert!(!generation.contains(&format!("launch module {unloaded}")));
        assert!(!generation.contains("hc_expand built-in"));
        assert!(generation.images("hc_expand package").is_empty());
    }

    /// Two concurrent epoch slots holding distinct `Build` and `Sources` scopes never overwrite
    /// each other when updating sources or creating generations on their own threads.
    #[test]
    #[expect(
        clippy::disallowed_methods,
        reason = "unit test spawns threads to verify thread-local SourceScope isolation"
    )]
    fn source_scopes_isolate_build_and_sources_across_concurrent_slots() {
        use std::sync::Barrier;
        use std::thread;

        use super::{SourceScope, current_scope};

        let slot_a = SourceScope::new();
        let slot_b = SourceScope::new();
        slot_a.set_build(Arc::new(builder::Build::new("t1", "sm_100a", "GPU-A")));
        slot_b.set_build(Arc::new(builder::Build::new("t2", "sm_90a", "GPU-B")));
        slot_a.set_sources(Arc::new(Sources::of([("kernels", "k.py", "slot_a_v1")])));
        slot_b.set_sources(Arc::new(Sources::of([("kernels", "k.py", "slot_b_v1")])));

        let named = Source::Triton {
            module: "m".to_owned(),
            kernel: "k".to_owned(),
            files: vec![KernelFile {
                path: "m.py".to_owned(),
                package: "kernels".to_owned(),
                file: "k.py".to_owned(),
            }],
        };

        let barrier = Arc::new(Barrier::new(2));
        let (sa, sb, ba, bb, na, nb) = (
            slot_a.clone(),
            slot_b.clone(),
            Arc::clone(&barrier),
            Arc::clone(&barrier),
            named.clone(),
            named,
        );

        let thread_a = thread::spawn(move || {
            let _guard = sa.enter();
            assert!(current_scope().is_some());
            ba.wait();
            let g1 = Generation::new(1);
            assert_eq!(
                g1.sources().file("kernels", "k.py").ok().map(|t| &*t.text),
                Some("slot_a_v1")
            );
            let k1 = g1.named_key(&na, &[]).ok();
            // Mutate slot A's sources while slot B is active; must stay isolated to slot A.
            sa.set_sources(Arc::new(Sources::of([("kernels", "k.py", "slot_a_v2")])));
            ba.wait();
            let g2 = Generation::new(2);
            assert_eq!(
                g2.sources().file("kernels", "k.py").ok().map(|t| &*t.text),
                Some("slot_a_v2")
            );
            let k2 = g2.named_key(&na, &[]).ok();
            assert_ne!(k1, k2);
            (k1, k2)
        });

        let thread_b = thread::spawn(move || {
            let _guard = sb.enter();
            assert!(current_scope().is_some());
            bb.wait();
            let g1 = Generation::new(1);
            assert_eq!(
                g1.sources().file("kernels", "k.py").ok().map(|t| &*t.text),
                Some("slot_b_v1")
            );
            let kb1 = g1.named_key(&nb, &[]).ok();
            bb.wait();
            // Even after slot A updated its sources, slot B still sees strictly `slot_b_v1`.
            let g2 = Generation::new(2);
            assert_eq!(
                g2.sources().file("kernels", "k.py").ok().map(|t| &*t.text),
                Some("slot_b_v1")
            );
            let kb2 = g2.named_key(&nb, &[]).ok();
            assert_eq!(kb1, kb2);
            kb1
        });

        let (ka1, ka2) = thread_a.join().unwrap();
        let kb = thread_b.join().unwrap();
        assert!(ka1.is_some());
        assert!(ka2.is_some());
        assert!(kb.is_some());
        assert_ne!(ka1, kb);
        assert_ne!(ka2, kb);
        assert!(current_scope().is_none());
    }

    /// Nested `SourceScope::enter` guards restore the enclosing slot on drop and leave no active
    /// scope once the outermost guard exits.
    #[test]
    fn nested_source_scope_guard_restores_enclosing_slot() {
        use super::{SourceScope, current_scope};

        assert!(current_scope().is_none());
        let outer = SourceScope::with_build_and_sources(
            None,
            Some(Arc::new(Sources::of([("p", "f.py", "outer")]))),
        );
        let inner = SourceScope::with_build_and_sources(
            None,
            Some(Arc::new(Sources::of([("p", "f.py", "inner")]))),
        );

        {
            let _g1 = outer.enter();
            assert_eq!(
                Generation::new(1)
                    .sources()
                    .file("p", "f.py")
                    .ok()
                    .map(|t| &*t.text),
                Some("outer")
            );
            {
                let _g2 = inner.enter();
                assert_eq!(
                    Generation::new(1)
                        .sources()
                        .file("p", "f.py")
                        .ok()
                        .map(|t| &*t.text),
                    Some("inner")
                );
            }
            assert_eq!(
                Generation::new(1)
                    .sources()
                    .file("p", "f.py")
                    .ok()
                    .map(|t| &*t.text),
                Some("outer")
            );
        }
        assert!(current_scope().is_none());
        assert!(Generation::new(1).sources().file("p", "f.py").is_err());
    }

    #[test]
    fn out_of_order_source_scope_drop_preserves_inner_scope() {
        use super::{SourceScope, current_scope};

        let outer = SourceScope::with_build_and_sources(
            None,
            Some(Arc::new(Sources::of([("p", "f.py", "outer")]))),
        );
        let inner = SourceScope::with_build_and_sources(
            None,
            Some(Arc::new(Sources::of([("p", "f.py", "inner")]))),
        );

        let g_outer = outer.enter();
        let g_inner = inner.enter();
        drop(g_outer);
        assert_eq!(
            Generation::new(1)
                .sources()
                .file("p", "f.py")
                .ok()
                .map(|t| &*t.text),
            Some("inner")
        );
        drop(g_inner);
        assert!(current_scope().is_none());
    }

    fn test_request(key: &builder::Key, text: &str) -> builder::Request {
        builder::Request {
            key: key.clone(),
            source: Source::Triton {
                module: "m".to_owned(),
                kernel: "k".to_owned(),
                files: vec![builder::File {
                    path: "m.py".to_owned(),
                    text: text.to_owned(),
                }],
            },
            constants: Vec::new(),
        }
    }

    fn test_named(file: &str) -> super::NamedCall {
        (
            Source::Triton {
                module: "m".to_owned(),
                kernel: "k".to_owned(),
                files: vec![KernelFile {
                    path: "m.py".to_owned(),
                    package: "kernels".to_owned(),
                    file: file.to_owned(),
                }],
            },
            Vec::new(),
        )
    }

    fn test_key(index: usize) -> builder::Key {
        builder::Key::parse(&format!("{index:064x}")).unwrap()
    }

    /// Under device-memory pressure (`exceeded = true`), reclaiming an unreferenced GPU image
    /// unloads the image to free VRAM while keeping the key's catalog entry (`request`, `named`,
    /// `staged`) intact whenever another slot holds a [`KernelHandle`]. Once the last handle drops,
    /// reclamation removes the entire entry atomically.
    #[test]
    fn catalog_preserves_pinned_request_across_image_eviction_and_reclaims_when_unpinned() {
        let catalog = super::KernelCatalog::<u64, String>::new();
        let dev0 = platform::DeviceId(0);
        let key = test_key(1);

        // Slot A remembers the key and holds its handle (as a `LaunchRecord` or `Module` does).
        let slot_a_handle =
            catalog.remember_named(&key, test_request(&key, "v1"), test_named("a.py"));
        let staged = Arc::new("staged-cubin".to_owned());
        catalog.install_staged(&[(key.clone(), Arc::clone(&staged))]);
        drop(staged);

        // Slot B loads the image on dev0, then retires its generation (image strong_count == 1).
        catalog.install_images(dev0, &[(key.clone(), Arc::new(42))]);
        assert_eq!(catalog.cached_image_count(), 1);
        assert!(catalog.holds_unused_images());

        // Pressure reclaim unloads the unreferenced GPU image, but MUST keep `request`, `named`,
        // and `staged` alive because `slot_a_handle` is still held.
        assert_eq!(catalog.reclaim_unused(true, None), 1);
        assert_eq!(catalog.cached_image_count(), 0);
        assert_eq!(catalog.entry_count(), 1);
        assert_eq!(catalog.request(&key).unwrap().source.files()[0].text, "v1");
        assert!(catalog.named(&key).is_some());
        let (found_staged, lookup_handle) = catalog
            .lookup_staged_and_pin(std::slice::from_ref(&key))
            .pop()
            .unwrap();
        assert_eq!(
            found_staged.as_deref().map(String::as_str),
            Some("staged-cubin")
        );
        drop(found_staged);

        // Dropping Slot A's handle while `lookup_handle` remains still protects the entry.
        drop(slot_a_handle);
        assert_eq!(catalog.reclaim_unused(true, None), 0);
        assert!(catalog.request(&key).is_some());

        // Dropping the last handle allows atomic reclamation of the entire entry.
        drop(lookup_handle);
        assert_eq!(catalog.reclaim_unused(false, None), 0);
        assert_eq!(catalog.entry_count(), 0);
        assert!(catalog.request(&key).is_none());
        assert!(catalog.named(&key).is_none());
    }

    /// Interleaved prepare-vs-reclaim sequence on a single catalog: even when a sibling slot
    /// repeatedly installs unreferenced images and runs pressure reclamation between `remember`
    /// and `lookup_images` -> `request`, pinned entries retain their compile requests until every
    /// handle drops.
    #[test]
    fn catalog_interleaved_reclaim_never_evicts_request_while_pinned() {
        let catalog = super::KernelCatalog::<u64, String>::new();
        let dev0 = platform::DeviceId(0);
        let dev1 = platform::DeviceId(1);
        let mut active_dev0 = Vec::new();
        for index in 1..=16_usize {
            let key = test_key(index);
            let text = format!("kernel-{index}");
            let profile_handle =
                catalog.remember_named(&key, test_request(&key, &text), test_named("race.py"));
            // Sibling slot loads and immediately reclaims under pressure on dev1.
            catalog.install_images(dev1, &[(key.clone(), Arc::new(index as u64))]);
            assert_eq!(catalog.reclaim_unused(true, None), 1);

            let lookup =
                catalog.lookup_images(dev0, &std::collections::BTreeSet::from([key.clone()]));
            drop(profile_handle);
            // Pressure reclaim after profile handle drops must still preserve `request` because
            // `lookup.missing` carries a `KernelHandle`.
            assert_eq!(catalog.reclaim_unused(true, None), 0);
            assert_eq!(catalog.request(&key).unwrap().source.files()[0].text, text);
            let active = Arc::new(index as u64);
            catalog.install_images(dev0, &[(key.clone(), Arc::clone(&active))]);
            active_dev0.push(active);
            drop(lookup);
        }
        drop(active_dev0);
        assert_eq!(catalog.reclaim_unused(true, None), 16);
        assert_eq!(catalog.cached_image_count(), 0);
        assert_eq!(catalog.entry_count(), 0);
    }

    /// A recorded [`crate::LaunchRecord`] and its [`crate::LaunchRecord::key_only`] copy keep
    /// their module keys pinned in the global catalog until dropped, and [`Generation::replaced`]
    /// keeps newly computed replacement keys pinned while the successor generation lives.
    #[test]
    fn launch_record_and_generation_replaced_pin_compile_requests_until_dropped() {
        let build = Arc::new(builder::Build::new(
            "pin-test-tc",
            "sm_100a",
            "NVIDIA GB200",
        ));
        let serving = Arc::new(
            Generation::new(1)
                .with_build(Arc::clone(&build))
                .with_sources(Arc::new(Sources::of([(
                    "pin_pkg",
                    "pin_kernel.py",
                    "v1_body",
                )]))),
        );
        let source = Source::Triton {
            module: "pin_mod".to_owned(),
            kernel: "pin_k".to_owned(),
            files: vec![KernelFile {
                path: "pin_kernel.py".to_owned(),
                package: "pin_pkg".to_owned(),
                file: "pin_kernel.py".to_owned(),
            }],
        };

        let context = crate::Context::meta(None);
        context.set_kernels(Arc::clone(&serving));
        context.record_launches();
        let key_v1 = {
            let _guard = context.enter();
            let module = crate::compute::module_named(&source, &[]).unwrap();
            module.key().clone()
        };
        let launches = context.take_launches();
        assert_eq!(launches.len(), 1);
        let key_only = launches[0].key_only();
        drop(launches);

        // `Module` has dropped, yet `key_only` (`LaunchRecord`) still pins `key_v1`.
        assert_eq!(
            crate::compute::catalog().prune_unpinned(std::slice::from_ref(&key_v1)),
            0
        );
        assert!(crate::compute::request(&key_v1).is_some());

        // `next.replaced` pins the newly computed `key_v2` for the lifetime of `next`.
        let next = serving.next(2).with_sources(Arc::new(Sources::of([(
            "pin_pkg",
            "pin_kernel.py",
            "v2_body",
        )])));
        let replaced = next.replaced(std::slice::from_ref(&key_v1)).unwrap();
        let key_v2 = replaced[&key_v1].clone();
        assert_ne!(key_v1, key_v2);
        assert_eq!(
            crate::compute::catalog().prune_unpinned(std::slice::from_ref(&key_v2)),
            0
        );
        assert!(crate::compute::request(&key_v2).is_some());

        // Dropping `key_only` and `next` releases both pins so pruning reclaims both cleanly.
        drop(key_only);
        drop(next);
        assert_eq!(
            crate::compute::catalog().prune_unpinned(&[key_v1.clone(), key_v2.clone()]),
            2
        );
        assert!(crate::compute::request(&key_v1).is_none());
        assert!(crate::compute::request(&key_v2).is_none());
    }
}
