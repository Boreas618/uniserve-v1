//! Launch-table recording, operand fingerprinting, and written-layout tracking for [`Context`].

use std::borrow::Cow;
use std::collections::HashSet;
use std::sync::atomic::Ordering;

use crate::tls_stack;

use super::INSTALLED;

/// Launch-table recording and operand-fingerprinting state owned independently of [`super::State`].
#[derive(Default)]
pub(crate) struct LaunchRecorder {
    /// The launch table being recorded, as `(operator, key, module path, bytes, fingerprint)` in
    /// launch order, or `None` while none is ([`super::Context::record_launches`]).
    pub(crate) launches: Option<Vec<LaunchRecord>>,
    /// Stack of `(key, pin)` module references reached by each active nested call being recorded,
    /// matching the nesting of [`crate::call`] and [`crate::dispatch::begin_call`]/`end_call` so
    /// an inner call (e.g. a copy inside a package kernel) never discards modules reached by its
    /// enclosing call and keeps their catalog entries pinned until the launch record is built.
    pub(crate) reached: Vec<Vec<(builder::Key, crate::sources::KernelHandle)>>,
    /// Distinct `(dtype, merged_rank)` shapes of tensors allocated or written during a meta
    /// profile run, so startup compiles and loads the exact `difference` + `fill` kernels shadow
    /// comparisons invoke on those outputs.
    pub(crate) written_layouts: HashSet<(tensor::DType, usize)>,
    /// The fingerprint of each active nested call being recorded, matching `reached`: what its
    /// operands and launches put on the device so far ([`crate::fingerprint`]).
    pub(crate) folding: Vec<u64>,
    /// The paths of the profiler ranges the forward is inside, outermost first. A range adds its
    /// path only while a launch table is being recorded, the table being its one reader.
    pub(crate) paths: Vec<String>,
}

/// Structured launch descriptor naming the registered kernel path, its kernel identity (when
/// registered), and the compiled module build keys reached during the launch.
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct LaunchKey {
    /// Registered kernel path (or `"launch"` for a direct compiled module launch).
    pub kernel_path: String,
    /// Kernel identity (e.g. [`crate::PACKAGE`] or `"module"`), or `None` when unregistered.
    pub kernel_id: Option<String>,
    /// Compiled module build keys reached by the launch, in launch order.
    pub module_keys: Vec<builder::Key>,
}

impl LaunchKey {
    /// Constructs a descriptor for a registered kernel launch.
    #[must_use]
    pub fn registered(
        kernel_path: impl Into<String>,
        kernel_id: impl Into<String>,
        module_keys: Vec<builder::Key>,
    ) -> Self {
        Self {
            kernel_path: kernel_path.into(),
            kernel_id: Some(kernel_id.into()),
            module_keys,
        }
    }

    /// Constructs a descriptor for a direct compiled module launch outside an operator call.
    #[must_use]
    pub fn direct_module(key: builder::Key) -> Self {
        Self {
            kernel_path: "launch".to_owned(),
            kernel_id: Some("module".to_owned()),
            module_keys: vec![key],
        }
    }

    /// Constructs a descriptor for an unregistered kernel path (carrying no identity or modules).
    #[must_use]
    pub fn unregistered(kernel_path: impl Into<String>) -> Self {
        Self {
            kernel_path: kernel_path.into(),
            kernel_id: None,
            module_keys: Vec::new(),
        }
    }

    /// Whether this launch descriptor resolves to a package kernel or direct compiled module
    /// launch served by a [`crate::Generation`].
    #[must_use]
    pub fn resolves_in_generation(&self) -> bool {
        matches!(self.kernel_id.as_deref(), Some(crate::PACKAGE | "module"))
    }

    /// Returns a copy with any module key present in `replaced` mapped to its replacement key.
    #[must_use]
    pub fn retargeted(
        &self,
        replaced: &std::collections::BTreeMap<builder::Key, builder::Key>,
    ) -> Self {
        let module_keys = self
            .module_keys
            .iter()
            .map(|key| replaced.get(key).unwrap_or(key).clone())
            .collect();
        Self {
            kernel_path: self.kernel_path.clone(),
            kernel_id: self.kernel_id.clone(),
            module_keys,
        }
    }

    /// Whether the descriptor has no kernel path, identity, or module keys.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.kernel_path.is_empty() && self.kernel_id.is_none() && self.module_keys.is_empty()
    }
}

impl std::fmt::Display for LaunchKey {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter.write_str(&self.kernel_path)?;
        if let Some(id) = &self.kernel_id {
            formatter.write_str(" ")?;
            formatter.write_str(id)?;
            for key in &self.module_keys {
                formatter.write_str(" ")?;
                formatter.write_str(key.as_str())?;
            }
        }
        Ok(())
    }
}

/// One entry in a recorded launch table ([`super::Context::record_launches`],
/// [`super::Context::take_launches`]).
#[derive(Clone)]
pub struct LaunchRecord {
    /// Operator name (for example `"rms_norm"` or `"launch"`).
    pub operator: Cow<'static, str>,
    /// Structured launch descriptor naming kernel path, kernel identity, and module build keys.
    pub key: LaunchKey,
    /// Module path where the launch was issued.
    pub path: String,
    /// Bytes a compared shadow call of this launch carves from a shadow region (`ops::call`).
    pub shadow_bytes: u64,
    /// The most page-locked bytes the comparison of this call holds at once from the staging
    /// reserved for its diagnostic forward ([`crate::comparison::readback_bytes`]); zero for a
    /// call no comparison compares. A measurement of the call's comparison rather than of its
    /// launch: launch tables compare, order and hash without it.
    pub comparison_bytes: u64,
    /// Operand/attribute fingerprint ([`crate::fingerprint`]).
    pub fingerprint: u64,
    /// Catalog pins keeping every module key named by `key` alive in the process catalog while
    /// this launch record is retained.
    pins: Vec<crate::sources::KernelHandle>,
}

impl std::fmt::Debug for LaunchRecord {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter
            .debug_struct("LaunchRecord")
            .field("operator", &self.operator)
            .field("key", &self.key)
            .field("path", &self.path)
            .field("shadow_bytes", &self.shadow_bytes)
            .field("comparison_bytes", &self.comparison_bytes)
            .field("fingerprint", &self.fingerprint)
            .finish()
    }
}

impl PartialEq for LaunchRecord {
    fn eq(&self, other: &Self) -> bool {
        self.operator == other.operator
            && self.key == other.key
            && self.path == other.path
            && self.shadow_bytes == other.shadow_bytes
            && self.fingerprint == other.fingerprint
    }
}

impl Eq for LaunchRecord {}

impl PartialOrd for LaunchRecord {
    fn partial_cmp(&self, other: &Self) -> Option<std::cmp::Ordering> {
        Some(self.cmp(other))
    }
}

impl Ord for LaunchRecord {
    fn cmp(&self, other: &Self) -> std::cmp::Ordering {
        (
            self.operator.as_ref(),
            &self.key,
            &self.path,
            self.shadow_bytes,
            self.fingerprint,
        )
            .cmp(&(
                other.operator.as_ref(),
                &other.key,
                &other.path,
                other.shadow_bytes,
                other.fingerprint,
            ))
    }
}

impl std::hash::Hash for LaunchRecord {
    fn hash<H: std::hash::Hasher>(&self, state: &mut H) {
        self.operator.as_ref().hash(state);
        self.key.hash(state);
        self.path.hash(state);
        self.shadow_bytes.hash(state);
        self.fingerprint.hash(state);
    }
}

impl LaunchRecord {
    /// Constructs a launch record with explicit operator, structured key, and module path (zero
    /// shadow bytes and fingerprint), pinning any module keys named in `key` that exist in the
    /// catalog.
    #[must_use]
    pub fn new(
        operator: impl Into<Cow<'static, str>>,
        key: LaunchKey,
        path: impl Into<String>,
    ) -> Self {
        let pins = crate::sources::pin_launch_keys(&key.module_keys);
        Self {
            operator: operator.into(),
            key,
            path: path.into(),
            shadow_bytes: 0,
            comparison_bytes: 0,
            fingerprint: 0,
            pins,
        }
    }

    /// Internal constructor used by launch recording when catalog pins are already held.
    pub(crate) fn recorded(
        operator: Cow<'static, str>,
        key: LaunchKey,
        path: String,
        (shadow_bytes, comparison_bytes): (u64, u64),
        fingerprint: u64,
        pins: Vec<crate::sources::KernelHandle>,
    ) -> Self {
        Self {
            operator,
            key,
            path,
            shadow_bytes,
            comparison_bytes,
            fingerprint,
            pins,
        }
    }

    /// Returns a normalized copy carrying only `(operator, key)` for deduplicated key sets,
    /// preserving the catalog pins for its module keys.
    #[must_use]
    pub fn key_only(&self) -> Self {
        Self {
            operator: self.operator.clone(),
            key: self.key.clone(),
            path: String::new(),
            shadow_bytes: 0,
            comparison_bytes: 0,
            fingerprint: 0,
            pins: self.pins.clone(),
        }
    }
}

/// Records the `(dtype, merged_rank)` of a tensor allocated or written during a meta profile run
/// so the serving generation compiles and loads the exact `difference` kernels needed for shadow
/// comparison. Zero-cost outside meta launch recording.
pub(crate) fn note_written(dtype: tensor::DType, dims: &[usize], strides: &[usize]) {
    tls_stack::with_top(&INSTALLED, |context| {
        if !context.is_meta() || !context.recording.load(Ordering::Relaxed) {
            return;
        }
        let rank = merged_rank(dims, strides);
        context.recorder().written_layouts.insert((dtype, rank));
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

/// Domain tags separating argument kinds folded into launch-table fingerprints.
#[repr(u64)]
#[derive(Clone, Copy)]
enum FoldTag {
    ReadOperand = 1,
    WriteOperand = 2,
    Pointer = 3,
    I32 = 4,
    U32 = 5,
    I64 = 6,
    U64 = 7,
    F32 = 8,
    F64 = 9,
    NativeCall = 10,
    MaterializedOperand = 11,
}

/// What a call folds into its fingerprint ([`fold_installed`]).
pub(crate) struct Folder<'a> {
    recorder: &'a mut LaunchRecorder,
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
    pub(crate) fn module(&mut self, key: &builder::Key) {
        let place = self
            .recorder
            .reached
            .last()
            .and_then(|reached| reached.iter().position(|(reached, _)| reached == key))
            .map_or(0, |place| place as u64 + 1);
        self.word(place);
    }

    /// Folds the device address `address` as it folds across equal ranges
    /// ([`crate::fingerprint::canonical`]).
    pub(crate) fn address(&mut self, address: u64) {
        self.word(crate::fingerprint::canonical(address));
    }

    /// Folds an operand view materialized from device storage.
    pub(crate) fn materialized_operand(
        &mut self,
        address: u64,
        dtype: tensor::DType,
        dims: &[usize],
        strides: &[usize],
    ) {
        self.fold_tagged_operand(FoldTag::MaterializedOperand, address, dtype, dims, strides);
    }

    /// Folds a single launch argument with a distinct domain tag per kind.
    pub(crate) fn launch_arg(&mut self, argument: &crate::kernel::Arg<'_>) {
        use crate::kernel::Arg;
        match argument {
            Arg::Read(operand) => self.fold_tagged_operand(
                FoldTag::ReadOperand,
                operand.address(),
                operand.dtype,
                operand.dims(),
                operand.strides(),
            ),
            Arg::Write(operand) => self.fold_tagged_operand(
                FoldTag::WriteOperand,
                operand.address(),
                operand.dtype,
                operand.dims(),
                operand.strides(),
            ),
            Arg::Pointer(pointer) => {
                self.word(FoldTag::Pointer as u64);
                self.address(pointer.address());
            }
            Arg::I32(value) => {
                self.word(FoldTag::I32 as u64);
                self.word(u64::from(*value as u32));
            }
            Arg::U32(value) => {
                self.word(FoldTag::U32 as u64);
                self.word(u64::from(*value));
            }
            Arg::I64(value) => {
                self.word(FoldTag::I64 as u64);
                self.word(*value as u64);
            }
            Arg::U64(value) => {
                self.word(FoldTag::U64 as u64);
                self.word(*value);
            }
            Arg::F32(value) => {
                self.word(FoldTag::F32 as u64);
                self.word(u64::from(value.to_bits()));
            }
            Arg::F64(value) => {
                self.word(FoldTag::F64 as u64);
                self.word(value.to_bits());
            }
            Arg::Native(call) => {
                self.word(FoldTag::NativeCall as u64);
                call.fold(&mut |word| match word {
                    crate::abi::Word::Value(value) => self.word(value),
                    crate::abi::Word::Address(address) => self.address(address),
                });
            }
        }
    }

    fn fold_tagged_operand(
        &mut self,
        tag: FoldTag,
        address: u64,
        dtype: tensor::DType,
        dims: &[usize],
        strides: &[usize],
    ) {
        self.word(tag as u64);
        self.address(address);
        self.text(crate::abi::name(dtype));
        for (&dim, &stride) in dims.iter().zip(strides) {
            self.word(dim as u64);
            self.word(stride as u64);
        }
    }
}

/// Folds what `fold` states into the fingerprint of the innermost call the installed context
/// records, or into the last entry of its table when no call is active (a module launched outside
/// any operator); nothing when no context is installed or none records a launch table.
pub(crate) fn fold_installed(fold: impl FnOnce(&mut Folder<'_>)) {
    tls_stack::with_top(&INSTALLED, |context| {
        if !context.recording.load(Ordering::Acquire) {
            return;
        }

        let mut recorder = context.recorder();
        let print = match recorder.folding.last() {
            Some(print) => *print,
            None => match recorder
                .launches
                .as_ref()
                .and_then(|launches| launches.last())
            {
                Some(entry) => entry.fingerprint,
                None => return,
            },
        };
        let mut folder = Folder {
            recorder: &mut recorder,
            print,
        };
        fold(&mut folder);
        let print = folder.print;

        if let Some(top) = recorder.folding.last_mut() {
            *top = print;
        } else if let Some(entry) = recorder
            .launches
            .as_mut()
            .and_then(|launches| launches.last_mut())
        {
            entry.fingerprint = print;
        }
    });
}
