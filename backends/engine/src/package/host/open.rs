//! Open-time checkpoint loading, persistent [`Read`] weight cache, and ephemeral [`OpenSession`]
//! holding the weight loader and [`super::derived::DerivedGraph`] strictly while `Model::open`
//! runs.

use std::collections::{BTreeMap, HashMap};

use hlse::mesh::{DeviceMesh, Split};
use hlse::progress::Acceptance;
use registry::{Access, Handles, ObjectEntry};
use tensor::{DType, Shape, Tensor};
use weights::CheckpointLoader;

use super::derived::{self, DerivedGraph, bytes_origin};
use super::files::{self, Files, holds, host_tensor};
use super::{Slot, adopt_slot, is_meta_device, slot_ref};

/// The element type a checkpoint read of a tensor stored as `stored` delivers when `requested`
/// is asked: the requested type when both are floating (the read converts), the stored one
/// otherwise.
pub(super) fn read_type(stored: DType, requested: DType) -> DType {
    let floating = |dtype: DType| matches!(dtype, DType::BF16 | DType::F16 | DType::F32);
    match floating(stored) && floating(requested) {
        true => requested,
        false => stored,
    }
}

/// The name `open` keeps a checkpoint tensor's read under.
pub(super) fn opened_key(name: &str, axis: u32, split: Split) -> String {
    match split.parts {
        1 => name.to_owned(),
        parts => format!("{name} axis {axis} part {} of {parts}", split.index),
    }
}

/// The name `open` keeps a read of parts of the checkpoint's tensors under.
pub(super) fn selected_key(parts: &[hlse::base::Part]) -> String {
    format!("{parts:?}")
}

/// What a package's checkpoint read names.
#[derive(Clone, Debug)]
pub(super) enum StoredRead {
    /// A whole tensor, by name.
    Whole(String),
    /// The part `split` of axis `axis` of a tensor.
    Shard(String, u32, Split),
    /// The selected entries of tensors, concatenated along their first axis.
    Select(Vec<hlse::base::Part>),
}

impl StoredRead {
    /// The name of the read itself, which [`Read::extents`] keeps its stored extents under.
    pub(super) fn name(&self) -> String {
        match self {
            Self::Whole(name) => name.clone(),
            Self::Shard(name, axis, split) => opened_key(name, *axis, *split),
            Self::Select(parts) => selected_key(parts),
        }
    }

    /// Cache key for this read in [`Read::tensors`], converted to `pinned` when it states a
    /// type and arranged in `layout`.
    pub(super) fn key(&self, pinned: Option<DType>, layout: hlse::checkpoint::Layout) -> String {
        let mut key = self.name();
        if let Some(dtype) = pinned {
            key = format!("{key} as {dtype:?}");
        }
        if layout != hlse::checkpoint::Layout::ROW_MAJOR {
            key = format!("{key} in {layout:?}");
        }
        key
    }
}

/// What every `open` of a host read, preserved across trap recovery and graph-capture instance
/// cloning without rereading checkpoint files.
#[derive(Default)]
pub(super) struct Read {
    pub(super) tensors: HashMap<String, Tensor>,
    pub(super) holds: HashMap<String, bool>,
    pub(super) extents: HashMap<String, (Vec<usize>, DType)>,
    pub(super) drafts: u32,
    pub(super) acceptance: Acceptance,
}

/// Lifetime-erased pointer to the [`CheckpointLoader`] lent strictly for the synchronous duration
/// of `Model::open` (`TensorHost::with_loader`), cleared when [`OpenSession`] drops on
/// `end_lending`.
pub(super) struct LoaderPtr(*const CheckpointLoader<'static>);

// SAFETY: `LoaderPtr` is installed only inside `TensorHost::with_loader`, whose stack `Drop`
// guard clears `WeightState::session` before returning or unwinding.
unsafe impl Send for LoaderPtr {}

impl LoaderPtr {
    /// Captures a borrowed [`CheckpointLoader`] pointer for the enclosing `Model::open` call.
    ///
    /// # Safety
    ///
    /// `loader` must outlive this [`LoaderPtr`].
    pub(super) unsafe fn new(loader: &CheckpointLoader<'_>) -> Self {
        Self(std::ptr::from_ref(loader).cast::<CheckpointLoader<'static>>())
    }

    /// Dereferences the lent loader.
    ///
    /// # Safety
    ///
    /// Valid only while the enclosing `with_loader` frame has not exited.
    unsafe fn as_ref(&self) -> &CheckpointLoader<'static> {
        // SAFETY: upheld by caller and `with_loader` RAII cleanup guard.
        unsafe { &*self.0 }
    }
}

/// Transient state alive **only** during `Model::open`: holds the lent weight loader,
/// cryptographic origin digests, temporary handle keys, and lazy [`DerivedGraph`]. Dropped
/// completely at the end of `Model::open` so serving hosts retain none of it.
#[derive(Default)]
pub(super) struct OpenSession {
    loader: Option<LoaderPtr>,
    next_tensor: u32,
    tensor_handles: HashMap<u32, String>,
    origins: HashMap<String, [u8; 32]>,
    pub(super) derived: DerivedGraph,
}

impl OpenSession {
    fn with_loader(loader: LoaderPtr) -> Self {
        Self {
            loader: Some(loader),
            ..Self::default()
        }
    }

    fn without_loader() -> Self {
        Self::default()
    }

    pub(super) fn loader(&self) -> Option<&CheckpointLoader<'static>> {
        // SAFETY: `OpenSession` lives only inside `with_loader` / `end_lending`.
        self.loader.as_ref().map(|ptr| unsafe { ptr.as_ref() })
    }
}

/// Checkpoint metadata, persistent [`Read`] weight cache, and open-only [`OpenSession`] for
/// [`super::TensorHost`].
pub(super) struct WeightState {
    files: Files,
    read: Read,
    /// The rank's place in each block of the model that holds it (`Checkpoint::mesh`), for a
    /// model placed by its blocks; `None` for a whole model, which reads no block's place.
    blocks: Option<BTreeMap<String, DeviceMesh>>,
    session: Option<OpenSession>,
}

impl WeightState {
    pub(super) fn new(files: Files) -> Self {
        Self {
            files,
            read: Read::default(),
            blocks: None,
            session: None,
        }
    }

    pub(super) fn reopened(files: Files, read: Read) -> Self {
        Self {
            files,
            read,
            blocks: None,
            session: Some(OpenSession::without_loader()),
        }
    }

    pub(super) fn set_blocks(&mut self, blocks: Option<BTreeMap<String, DeviceMesh>>) {
        self.blocks = blocks;
    }

    pub(super) fn blocks(&self) -> Option<&BTreeMap<String, DeviceMesh>> {
        self.blocks.as_ref()
    }

    pub(super) fn set_drafts(&mut self, drafts: u32) {
        self.read.drafts = drafts;
    }

    pub(super) fn set_acceptance(&mut self, acceptance: Acceptance) {
        self.read.acceptance = acceptance;
    }

    pub(super) fn drafts(&self) -> u32 {
        self.read.drafts
    }

    pub(super) fn acceptance(&self) -> &Acceptance {
        &self.read.acceptance
    }

    pub(super) fn load_format(&self) -> &str {
        self.files.load_format()
    }

    pub(super) fn read_file(&self, name: &str) -> Result<Vec<u8>, String> {
        self.files.read(name)
    }

    pub(super) fn begin_open(&mut self, loader: LoaderPtr) {
        self.session = Some(OpenSession::with_loader(loader));
    }

    pub(super) fn is_opening(&self) -> bool {
        self.session.is_some()
    }

    pub(super) fn has_loader(&self) -> bool {
        self.session
            .as_ref()
            .is_some_and(|session| session.loader.is_some())
    }

    pub(super) fn session_mut(&mut self) -> Option<&mut OpenSession> {
        self.session.as_mut()
    }

    pub(super) fn loader(&self) -> Result<&CheckpointLoader<'static>, String> {
        self.session
            .as_ref()
            .and_then(OpenSession::loader)
            .ok_or_else(|| "a checkpoint's tensors are read while the model opens".to_owned())
    }

    pub(super) fn take_read(&mut self) -> Read {
        Read {
            tensors: std::mem::take(&mut self.read.tensors),
            holds: std::mem::take(&mut self.read.holds),
            extents: std::mem::take(&mut self.read.extents),
            drafts: self.read.drafts,
            acceptance: std::mem::take(&mut self.read.acceptance),
        }
    }

    pub(super) fn clone_read(&self) -> Read {
        Read {
            tensors: self.read.tensors.clone(),
            holds: self.read.holds.clone(),
            extents: self.read.extents.clone(),
            drafts: self.read.drafts,
            acceptance: self.read.acceptance.clone(),
        }
    }

    pub(super) fn checkpoint_holds(&mut self, name: &str) -> Result<bool, String> {
        if self.files.load_format() == "dummy" {
            return Ok(false);
        }
        if let Some(held) = self.read.holds.get(name) {
            return Ok(*held);
        }
        let held = holds(self.loader()?.checkpoint(), name);
        self.read.holds.insert(name.to_owned(), held);
        Ok(held)
    }

    pub(super) fn checkpoint_mesh(&self, block: &str) -> Result<DeviceMesh, String> {
        super::block_mesh(self.blocks.as_ref(), block)
    }

    /// Finalizes all live open-time derived weights through the lent loader, retaining them in
    /// the Storage Server (or mapping retained entries read-only on a hit).
    pub(super) fn finalize_open(&mut self) -> Result<(), String> {
        let Some(session) = self.session.as_mut() else {
            return Ok(());
        };
        let Some(loader) = session.loader.as_ref() else {
            return Ok(());
        };
        // SAFETY: `OpenSession` lives only inside `with_loader` until `finish_open`.
        let loader = unsafe { loader.as_ref() };
        session.derived.finalize_all(loader, &mut self.read.tensors)
    }

    /// Harvests any device tensors materialized during `Model::open` and drops the ephemeral
    /// [`OpenSession`] completely.
    pub(super) fn finish_open(&mut self, handles: &Handles<ObjectEntry>) {
        if let Some(session) = self.session.take() {
            for (handle, key) in session.tensor_handles {
                if let Some(tensor) = slot_ref(handles, handle).and_then(Slot::as_bound)
                    && !is_meta_device(tensor.device())
                {
                    self.read
                        .tensors
                        .entry(key)
                        .or_insert_with(|| tensor.clone());
                }
            }
        }
    }

    /// Caches a real device tensor materialized for a `Model::open` temporary immediately on
    /// bind, before nested kernel calls can move or release the handle.
    pub(super) fn on_bind(&mut self, handle: u32, tensor: &Tensor) {
        if !is_meta_device(tensor.device())
            && let Some(session) = self.session.as_mut()
            && let Some(key) = session.tensor_handles.remove(&handle)
        {
            self.read.tensors.insert(key, tensor.clone());
        }
    }

    /// Allocates or reuses a temporary tensor during `Model::open`; returns `Ok(None)` outside
    /// `Model::open`.
    pub(super) fn allocate_open_temporary(
        &mut self,
        handles: &mut Handles<ObjectEntry>,
        dims: Vec<usize>,
        element_dtype: DType,
    ) -> Result<Option<u32>, String> {
        let Some(session) = self.session.as_mut() else {
            return Ok(None);
        };
        let seq = session.next_tensor;
        session.next_tensor += 1;
        let key = format!("open_tensor_{seq}");
        if let Some(cached) = self.read.tensors.get(&key).cloned() {
            return Ok(Some(adopt_slot(
                handles,
                Slot::Bound(cached),
                Access::Write,
            )));
        }
        if session.loader.is_some() {
            let pending = session
                .derived
                .new_buffer(&dims, element_dtype, Some(key))?;
            return Ok(Some(adopt_slot(
                handles,
                Slot::Pending(Box::new(pending)),
                Access::Write,
            )));
        }
        let handle = adopt_slot(
            handles,
            Slot::Declared {
                shape: dims,
                dtype: element_dtype,
            },
            Access::Write,
        );
        session.tensor_handles.insert(handle, key);
        Ok(Some(handle))
    }

    /// Allocates or reuses a host tensor during `Model::open`; returns `Ok(None)` outside
    /// `Model::open`.
    pub(super) fn allocate_open_host(
        &mut self,
        handles: &mut Handles<ObjectEntry>,
        shape: &[usize],
        element_dtype: DType,
        bytes: &[u8],
    ) -> Result<Option<u32>, String> {
        let Some(session) = self.session.as_mut() else {
            return Ok(None);
        };
        let seq = session.next_tensor;
        session.next_tensor += 1;
        let key = format!("open_tensor_{seq}");
        let origin = bytes_origin(b"host", element_dtype, shape, bytes);
        if let Some(cached) = self.read.tensors.get(&key).cloned() {
            return Ok(Some(adopt_slot(
                handles,
                Slot::Opened(cached, origin),
                Access::Write,
            )));
        }
        let made = host_tensor(shape, element_dtype, bytes)?;
        self.read.tensors.insert(key, made.clone());
        Ok(Some(adopt_slot(
            handles,
            Slot::Opened(made, origin),
            Access::Write,
        )))
    }

    /// Binds a published constant directly into the active open session's derived buffer and
    /// persistent `Read` cache.
    pub(super) fn bind_derived_direct(&mut self, buffer: usize, tensor: Tensor, origin: [u8; 32]) {
        if let Some(session) = self.session.as_mut() {
            session
                .derived
                .bind_direct(buffer, tensor, origin, &mut self.read.tensors);
        }
    }

    /// Eagerly materializes an unfinalized `Slot::Pending` handle into a writable device table
    /// when a mid-`open` caller performs an untracked or host-visible operation on it.
    pub(super) fn materialize_if_pending(
        &mut self,
        handles: &Handles<ObjectEntry>,
        handle: u32,
    ) -> Result<(), String> {
        let Some(Slot::Pending(pending)) = slot_ref(handles, handle) else {
            return Ok(());
        };
        if pending.as_bound().is_some() {
            return Ok(());
        }
        let buffer = pending.buffer;
        let session = self
            .session
            .as_mut()
            .ok_or_else(|| format!("tensor {handle} is pending outside a model open"))?;
        let loader_ptr = session
            .loader
            .as_ref()
            .ok_or_else(|| format!("tensor {handle} is pending outside a model open"))?;
        // SAFETY: `OpenSession` lives only inside `with_loader` until `finish_open`.
        let loader = unsafe { loader_ptr.as_ref() };
        session
            .derived
            .materialize_writable(buffer, loader, &mut self.read.tensors)?;
        Ok(())
    }

    /// Loads the weight `read` names through the weight loader or persistent `Read` cache.
    pub(super) fn load_read(
        &mut self,
        read: &StoredRead,
        (shape, dtype): (Option<&[usize]>, DType),
        layout: hlse::checkpoint::Layout,
    ) -> Result<(Tensor, Option<[u8; 32]>), String> {
        let (dims, stored) = self.read_extents(read)?;
        let target = read_type(stored, dtype);
        let pinned = (target != stored).then_some(target);
        let shape = shape.map_or(dims, <[usize]>::to_vec);
        let held = layout.extents(&shape);

        let cache_key = read.key(pinned, layout);
        let (tensor, origin) = if let Some(tensor) = self.read.tensors.get(&cache_key) {
            let origin = self
                .session
                .as_ref()
                .and_then(|session| session.origins.get(&cache_key).copied());
            (tensor.clone(), origin)
        } else {
            let (tensor, weight_key) = {
                let loader = self.loader()?;
                match read {
                    StoredRead::Whole(name) => files::read_tensor(loader, name, pinned, layout)?,
                    StoredRead::Shard(name, axis, split) => {
                        files::read_shard(loader, name, (*axis, *split), pinned, layout)?
                    }
                    StoredRead::Select(parts) => {
                        files::read_select(loader, parts, pinned, (&shape, layout))?
                    }
                }
            };
            let origin = derived::weight_origin(&weight_key);
            self.read.tensors.insert(cache_key.clone(), tensor.clone());
            if let Some(session) = self.session.as_mut() {
                session.origins.insert(cache_key, origin);
            }
            (tensor, Some(origin))
        };
        if tensor.dims() != held {
            let reshaped = tensor
                .reshape(Shape::from(held.clone()))
                .map_err(|error| format!("viewing a read as {held:?}: {error}"))?;
            return Ok((reshaped, origin));
        }
        Ok((tensor, origin))
    }

    /// The extents and stored element type of what `read` names, as the checkpoint states them:
    /// kept by name so a host opened again finds them without its loader.
    fn read_extents(&mut self, read: &StoredRead) -> Result<(Vec<usize>, DType), String> {
        let name = read.name();
        if let Some(found) = self.read.extents.get(&name) {
            return Ok(found.clone());
        }
        let loader = self.loader()?;
        let checkpoint = loader.checkpoint();
        let found = match read {
            StoredRead::Whole(name) => files::extents(checkpoint, name)
                .ok_or_else(|| format!("the checkpoint holds no tensor `{name}`"))?,
            StoredRead::Shard(name, axis, split) => {
                let (mut dims, dtype) = files::extents(checkpoint, name)
                    .ok_or_else(|| format!("the checkpoint holds no tensor `{name}`"))?;
                let (_, selection) = files::shard(name, &dims, (*axis, *split))?;
                for (axis, runs) in selection {
                    dims[axis as usize] = runs.iter().map(|(_, len)| *len as usize).sum();
                }
                (dims, dtype)
            }
            StoredRead::Select(parts) => {
                let (stage, staged_parts) = files::staged(checkpoint, parts)?;
                let (dims, _) = files::concatenated(&staged_parts, |name| {
                    files::extents(stage, name).map(|(dims, _)| dims)
                })?;
                let (first, _) = staged_parts.first().ok_or("a read of no parts")?;
                let (_, dtype) = files::extents(stage, first)
                    .ok_or_else(|| format!("the checkpoint holds no tensor `{first}`"))?;
                (dims, dtype)
            }
        };
        self.read.extents.insert(name, found.clone());
        Ok(found)
    }
}
