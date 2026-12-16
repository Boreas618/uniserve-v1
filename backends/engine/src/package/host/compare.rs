//! Diagnostic operator-level shadow comparison for sanitizer localization on [`Runtime`].
//!
//! Normal serving forwards check only `Compare::is_active()` and `Compare::is_recording()` (two
//! relaxed atomic loads). When comparison is active or a call is recorded, lock acquisition
//! follows a strict total order: `Runtime` -> `Compare`.

use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex, Weak};

use registry::{Argument, Handles, Koid, ObjectEntry, koid, sanitizer};
use service::lock;
use tensor::{DType, Device, Tensor};

use super::{Overwritten, Replaced, Runtime, Slot, slot_ref};

type Stated = (Vec<u32>, Box<dyn ::ops::Extents>);

/// Post-call comparison task run after releasing `Kernels` locks and re-entrancy tracking.
pub(crate) type PostCompare = Box<dyn FnOnce() -> Result<(), String>>;

type SavedBuffers = (Vec<(u32, Tensor)>, Vec<(Tensor, Vec<u64>, Tensor)>);

/// Outcome of invoking the replaced (kept) generation's reference kernel for one compared call.
enum ReplacedOutcome {
    /// Reference kernel ran cleanly and returned its path.
    Launched(&'static str),
    /// No reference kernel is registered at `key` in the replaced generation.
    Missing,
    /// Reference kernel rejected the candidate's argument list before launching any GPU work
    /// (for example, an internal operator whose arity or ABI changed between generations).
    Incompatible(String),
}

/// Independent diagnostic comparison state shared between `sanitizer::CompareHook` and [`Runtime`].
#[derive(Default)]
pub(crate) struct Compare {
    active: AtomicBool,
    /// Whether the most recent `restore_compare` rolled back overwritten state-field pages on the
    /// arena (so restoring only `Comparison.outputs` would not reinstate candidate state writes).
    restored_state: AtomicBool,
    replaced: Mutex<Option<Weak<dyn Replaced>>>,
    scratch: Mutex<SavedBuffers>,
    /// The calls a profile run is recording now, innermost last
    /// ([`sanitizer::CompareHook::begin_recorded`]), with what comparing each takes so far.
    recorded: Mutex<Vec<Recorded>>,
    /// Whether `recorded` holds a call: what a host call checks, one relaxed load, before it adds
    /// the read-backs it would make to the innermost one.
    recording: AtomicBool,
}

/// What the comparison of a recorded call takes: `shadow`, the bytes its shadow outputs carve
/// from the comparison region ([`::ops::comparison::bytes`]), and `read`, the most bytes one
/// read-back this host makes in comparing it stages at once from the page-locked staging reserved
/// for the diagnostic forward. Each read-back returns its staging before the next one carves, so
/// the call's reads take their largest, not their sum.
#[derive(Clone, Copy)]
struct Recorded {
    shadow: u64,
    read: u64,
}

impl Compare {
    pub(crate) fn new() -> Self {
        Self::default()
    }

    pub(crate) fn with_replaced(replaced: Option<Weak<dyn Replaced>>) -> Self {
        Self {
            active: AtomicBool::new(false),
            restored_state: AtomicBool::new(false),
            replaced: Mutex::new(replaced),
            scratch: Mutex::new((Vec::new(), Vec::new())),
            recorded: Mutex::new(Vec::new()),
            recording: AtomicBool::new(false),
        }
    }

    pub(crate) fn is_active(&self) -> bool {
        self.active.load(Ordering::Relaxed)
    }

    pub(crate) fn replace(&self, serving: Option<&Arc<dyn Replaced>>) {
        *lock(&self.replaced) = serving.map(Arc::downgrade);
    }

    pub(crate) fn replaced_weak(&self) -> Option<Weak<dyn Replaced>> {
        lock(&self.replaced).clone()
    }

    /// Whether a profile run is recording a call ([`Self::record_overwritten_field`]).
    pub(crate) fn is_recording(&self) -> bool {
        self.recording.load(Ordering::Relaxed)
    }

    pub(crate) fn clear(&self) {
        self.active.store(false, Ordering::Relaxed);
        self.restored_state.store(false, Ordering::Relaxed);
        let mut scratch = lock(&self.scratch);
        scratch.0.clear();
        scratch.1.clear();
        // A call a trap unwound never ended its recording; the step that ran it is over.
        lock(&self.recorded).clear();
        self.recording.store(false, Ordering::Relaxed);
    }

    #[cfg(test)]
    pub(crate) fn set_active_for_test(&self, active: bool) {
        self.active.store(active, Ordering::Relaxed);
    }

    #[cfg(test)]
    pub(crate) fn push_lent_for_test(&self, handle: u32, tensor: Tensor) {
        lock(&self.scratch).0.push((handle, tensor));
    }

    #[cfg(test)]
    pub(crate) fn is_clean(&self) -> bool {
        let scratch = lock(&self.scratch);
        !self.is_active()
            && !self.is_recording()
            && scratch.0.is_empty()
            && scratch.1.is_empty()
            && lock(&self.recorded).is_empty()
    }

    fn upgrade_replaced(&self) -> Option<Arc<dyn Replaced>> {
        lock(&self.replaced).as_ref().and_then(Weak::upgrade)
    }

    fn has_replaced(&self, key: &str) -> bool {
        self.upgrade_replaced()
            .is_some_and(|replaced| replaced.has_reference(key))
    }

    pub(crate) fn reruns(&self) -> bool {
        self.upgrade_replaced().is_none()
    }

    pub(crate) fn compares(&self, key: &str) -> bool {
        let active = ::ops::comparison::current()
            .is_some_and(|(comparison, _)| ::ops::comparison::lock(&comparison).compares(key));
        active && (self.reruns() || self.has_replaced(key))
    }

    /// Begins recording a call whose comparison takes `recorded` before it runs.
    fn begin_recorded(&self, recorded: Recorded) {
        lock(&self.recorded).push(recorded);
        self.recording.store(true, Ordering::Relaxed);
    }

    /// Ends recording the innermost call being recorded, and returns what its comparison takes,
    /// or `None` when no call is being recorded. The comparison of the call that encloses it is
    /// active while this call runs, so it makes this call's read-backs too and its read covers
    /// them.
    fn end_recorded(&self) -> Option<Recorded> {
        let mut recorded = lock(&self.recorded);
        let ended = recorded.pop()?;
        match recorded.last_mut() {
            Some(outer) => outer.read = outer.read.max(ended.read),
            None => self.recording.store(false, Ordering::Relaxed),
        }
        Some(ended)
    }

    /// Adds to the innermost call being recorded the read-backs [`Self::save_overwritten_field`]
    /// makes when the call's comparison lends it the field whose page columns are `pages`,
    /// `kept` and `token_pages`: each column, read one after another.
    pub(super) fn record_overwritten_field(
        &self,
        (pages, kept, token_pages): (&Tensor, &Tensor, Option<&Tensor>),
    ) {
        let read = [Some(pages), Some(kept), token_pages]
            .into_iter()
            .flatten()
            .map(column_bytes)
            .max()
            .unwrap_or(0);
        if let Some(call) = lock(&self.recorded).last_mut() {
            call.read = call.read.max(read);
        }
    }

    pub(super) fn save_overwritten_field(
        &self,
        overwritten: &[Overwritten],
        handles: &Handles<ObjectEntry>,
        present: u32,
        name: &str,
        dtype: DType,
        (pages, kept, token_pages, arena): (&Tensor, &Tensor, Option<&Tensor>, &Tensor),
    ) -> Result<(), String> {
        let identity = koid(handles, present);
        let elements = state_elements(overwritten, (present, identity), name)?;
        let element = dtype
            .size_in_bytes()
            .ok_or_else(|| format!("field `{name}`: a state of no whole-byte elements"))?;
        let arena_bytes = (arena.elem_count() * element) as u64;
        let state_bytes = (elements * element) as u64;
        let stream = ::ops::comparison::current()
            .map(|(_, stream)| stream)
            .ok_or_else(|| format!("field `{name}`: a comparison lends no stream"))?;
        let mut held = Vec::new();
        for column in [Some(pages), Some(kept), token_pages].into_iter().flatten() {
            held.extend(
                named_pages(column, state_bytes, arena_bytes, &stream)
                    .map_err(|error| format!("field `{name}`: {error}"))?,
            );
        }
        held.sort_unstable();
        held.dedup();
        let snapshot = page_snapshot(arena, &held, elements, &stream)
            .map_err(|error| format!("field `{name}`: keeping the states: {error}"))?;
        lock(&self.scratch).1.push((arena.clone(), held, snapshot));
        Ok(())
    }

    fn launch_replaced(
        &self,
        runtime: &mut Runtime,
        handles: &mut Handles<ObjectEntry>,
        key: &str,
        arguments: &[Argument],
    ) -> Result<ReplacedOutcome, String> {
        let Some(replaced) = self.upgrade_replaced() else {
            return Ok(ReplacedOutcome::Missing);
        };
        let step = runtime.lent_step();
        struct KeepGuard(bool);
        impl Drop for KeepGuard {
            fn drop(&mut self) {
                if self.0 {
                    let _ = ::ops::comparison::keep(false);
                }
            }
        }
        ::ops::comparison::keep(true).map_err(|error| error.to_string())?;
        let mut keep = KeepGuard(true);
        let before = runtime.launched_count();
        let mut launched = before;
        let outcome = replaced.launch_reference(key, arguments, handles, &mut launched, &step);
        while runtime.launched_count() < launched {
            runtime.record_launch();
        }
        keep.0 = false;
        ::ops::comparison::keep(false).map_err(|error| error.to_string())?;
        match outcome {
            Ok(Some(reference)) => Ok(ReplacedOutcome::Launched(reference)),
            Ok(None) => Ok(ReplacedOutcome::Missing),
            Err(reason) if launched == before => Ok(ReplacedOutcome::Incompatible(reason)),
            Err(reason) => Err(reason),
        }
    }

    pub(crate) fn lend_compare(
        &self,
        runtime: &mut Runtime,
        handles: &mut Handles<ObjectEntry>,
        (written, clobbered): (&[u32], &[u32]),
        parts: &[(u32, Vec<::ops::Span>)],
    ) -> Result<(), String> {
        let (comparison, stream) = ::ops::comparison::current()
            .ok_or_else(|| "a call is compared outside a diagnostic forward".to_owned())?;
        let written = &runtime.outputs(handles, written);
        let results: Vec<bool> = written
            .iter()
            .map(|handle| !clobbered.contains(handle))
            .collect();
        let mut operands = Vec::with_capacity(written.len());
        let mut spans = Vec::with_capacity(written.len());
        let mut to_bind: Vec<(usize, u32, Tensor)> = Vec::new();

        for (index, &handle) in written.iter().enumerate() {
            let tensor = runtime.storage(handles, handle)?;
            let stated = parts
                .iter()
                .find(|(part, _)| *part == handle)
                .map(|(_, spans)| spans.clone());
            let held = match stated {
                Some(spans) => Some(spans),
                None => plane_spans(runtime, handles, handle, &tensor, &stream)?,
            };
            operands.push(::ops::operand(&tensor).map_err(|error| error.to_string())?);
            if held.is_none() {
                to_bind.push((index, handle, tensor));
            }
            spans.push(held);
        }

        let outputs = ::ops::comparison::lock(&comparison)
            .lend(&operands, &spans, &results, &stream)
            .map_err(|error| error.to_string())?;

        let mut scratch = lock(&self.scratch);
        for (index, handle, tensor) in to_bind {
            let output = &outputs[index];
            let lease = output.lease().ok_or_else(|| {
                "a shadow output of a comparison carries no lease of its region".to_owned()
            })?;
            let lent = ::ops::retained(lease, tensor.dims(), tensor.dtype(), tensor.device())
                .map_err(|error| error.to_string())?;
            handles
                .replace_object(handle, ObjectEntry::payload(Slot::Bound(lent)))
                .map_err(|fault| fault.to_string())?;
            scratch.0.push((handle, tensor));
        }
        self.active.store(true, Ordering::Relaxed);
        Ok(())
    }

    pub(crate) fn lend_module(
        &self,
        runtime: &mut Runtime,
        handles: &mut Handles<ObjectEntry>,
        (key, arguments): (&str, &[Argument]),
        (written, clobbered): (&[u32], &[u32]),
    ) -> Result<(), String> {
        let parts = match module_extents(runtime, handles, key, arguments)? {
            Some((tensors, extents)) => parts(&tensors, Some(&*extents))?,
            None => Vec::new(),
        };
        self.lend_compare(runtime, handles, (written, clobbered), &parts)
    }

    pub(crate) fn restore_compare(
        &self,
        runtime: &Runtime,
        handles: &mut Handles<ObjectEntry>,
        written: &[u32],
    ) -> Result<(), String> {
        self.active.store(false, Ordering::Relaxed);
        let written = &runtime.outputs(handles, written);
        let mut first_error: Option<String> = None;
        let mut record_err = |outcome: Result<(), String>| {
            if let Err(error) = outcome
                && first_error.is_none()
            {
                first_error = Some(error);
            }
        };

        let (lent, saved) = {
            let mut scratch = lock(&self.scratch);
            (
                std::mem::take(&mut scratch.0),
                std::mem::take(&mut scratch.1),
            )
        };

        self.restored_state
            .store(!saved.is_empty(), Ordering::Relaxed);
        if !saved.is_empty() {
            match ::ops::comparison::current() {
                Some((_, stream)) => {
                    for (arena, pages, snapshot) in saved {
                        record_err(page_scatter(&arena, &pages, &snapshot, &stream));
                    }
                }
                None => record_err(Err("a comparison lends no stream".to_owned())),
            }
        }
        if let Some((comparison, stream)) = ::ops::comparison::current() {
            let left = written
                .iter()
                .map(|&handle| {
                    runtime.tensor(handles, handle).and_then(|tensor| {
                        ::ops::operand(tensor).map_err(|error| error.to_string())
                    })
                })
                .collect::<Result<Vec<_>, String>>();
            match left {
                Ok(left) => record_err(
                    ::ops::comparison::lock(&comparison)
                        .candidate(&left, &stream)
                        .map_err(|error| error.to_string()),
                ),
                Err(error) => record_err(Err(error)),
            }
        }
        for (handle, tensor) in lent {
            debug_assert!(written.contains(&handle));
            record_err(
                handles
                    .replace_object(handle, ObjectEntry::payload(Slot::Bound(tensor)))
                    .map(drop)
                    .map_err(|fault| fault.to_string()),
            );
        }
        match first_error {
            Some(error) => Err(error),
            None => Ok(()),
        }
    }

    pub(crate) fn refuse_call(
        &self,
        runtime: &mut Runtime,
        handles: &mut Handles<ObjectEntry>,
        key: &str,
        arguments: &[Argument],
        reason: &str,
    ) -> Result<(), String> {
        let (comparison, _) = ::ops::comparison::current()
            .ok_or_else(|| "a call is compared outside a diagnostic forward".to_owned())?;

        match self.launch_replaced(runtime, handles, key, arguments)? {
            ReplacedOutcome::Launched(_) => {}
            ReplacedOutcome::Missing => {
                return Err(format!("no replaced reference kernel covers `{key}`"));
            }
            ReplacedOutcome::Incompatible(ref_err) => return Err(ref_err),
        }
        ::ops::comparison::lock(&comparison).refuse(key, reason);
        Ok(())
    }

    pub(crate) fn compare_call(
        &self,
        runtime: &mut Runtime,
        handles: &mut Handles<ObjectEntry>,
        key: &str,
        arguments: &[Argument],
        written: &[u32],
    ) -> Result<(), String> {
        self.prepare_compare_call(runtime, handles, key, arguments, written)?()
    }

    pub(crate) fn prepare_compare_call(
        &self,
        runtime: &mut Runtime,
        handles: &mut Handles<ObjectEntry>,
        key: &str,
        arguments: &[Argument],
        written: &[u32],
    ) -> Result<PostCompare, String> {
        let (comparison, stream) = ::ops::comparison::current()
            .ok_or_else(|| "a call is compared outside a diagnostic forward".to_owned())?;
        let written = &runtime.outputs(handles, written);

        match self.launch_replaced(runtime, handles, key, arguments)? {
            ReplacedOutcome::Launched(reference) => prepare_compare_written(
                runtime,
                handles,
                key,
                reference,
                written,
                &(comparison, stream),
            ),
            ReplacedOutcome::Incompatible(reason)
                if !self.restored_state.load(Ordering::Relaxed) =>
            {
                let key = key.to_owned();
                Ok(Box::new(move || {
                    ::ops::comparison::lock(&comparison)
                        .accept_candidate_and_skip(&key, &reason, &stream)
                        .map_err(|error| error.to_string())
                }))
            }
            ReplacedOutcome::Incompatible(reason) => Err(reason),
            ReplacedOutcome::Missing => Err(format!("no replaced reference kernel covers `{key}`")),
        }
    }

    pub(crate) fn rerun_call(
        &self,
        runtime: &Runtime,
        handles: &Handles<ObjectEntry>,
        key: &str,
        written: &[u32],
        sides: (Result<(), String>, Result<(), String>),
    ) -> Result<(), String> {
        if let Some(post) = self.prepare_rerun_call(runtime, handles, key, written, sides)? {
            post()?;
        }
        Ok(())
    }

    pub(crate) fn prepare_rerun_call(
        &self,
        runtime: &Runtime,
        handles: &Handles<ObjectEntry>,
        key: &str,
        written: &[u32],
        (candidate, reference): (Result<(), String>, Result<(), String>),
    ) -> Result<Option<PostCompare>, String> {
        let (comparison, stream) = ::ops::comparison::current()
            .ok_or_else(|| "a call is compared outside a diagnostic forward".to_owned())?;
        reference?;
        if let Err(reason) = candidate {
            ::ops::comparison::lock(&comparison).refuse(key, &reason);
            return Ok(None);
        }
        let written = &runtime.outputs(handles, written);
        prepare_compare_written(
            runtime,
            handles,
            key,
            "kept",
            written,
            &(comparison, stream),
        )
        .map(Some)
    }
}

/// Binds [`Runtime`] and [`Compare`] to [`registry::Objects::set_sanitizer_compare`].
pub(super) struct SanitizerCompare {
    pub(super) runtime: Arc<Mutex<Runtime>>,
    pub(super) compare: Arc<Compare>,
}

impl sanitizer::CompareHook for SanitizerCompare {
    fn records(&mut self) -> bool {
        ::ops::recording()
    }

    fn begin_recorded(
        &mut self,
        handles: &Handles<ObjectEntry>,
        key: &str,
        arguments: &[Argument],
        written: &[u32],
    ) {
        let runtime = lock(&self.runtime);
        let measured = measure(&runtime, handles, (key, arguments), written);
        self.compare.begin_recorded(measured);
    }

    fn end_recorded(&mut self, _key: &str, path: &str) -> Result<(), String> {
        let Recorded { shadow, read } = self
            .compare
            .end_recorded()
            .ok_or_else(|| format!("the call at `{path}` ends a recording it never began"))?;
        ::ops::end_call(path, ::ops::PACKAGE, (shadow, read)).map_err(|error| error.to_string())
    }

    fn compares(&mut self, key: &str) -> bool {
        self.compare.compares(key)
    }

    fn lend(
        &mut self,
        handles: &mut Handles<ObjectEntry>,
        call: (&str, &[Argument]),
        (written, clobbered): (&[u32], &[u32]),
    ) -> Result<(), String> {
        let mut runtime = lock(&self.runtime);
        self.compare
            .lend_module(&mut runtime, handles, call, (written, clobbered))
    }

    fn restore(
        &mut self,
        handles: &mut Handles<ObjectEntry>,
        written: &[u32],
    ) -> Result<(), String> {
        let runtime = lock(&self.runtime);
        self.compare.restore_compare(&runtime, handles, written)
    }

    fn compare(
        &mut self,
        handles: &mut Handles<ObjectEntry>,
        key: &str,
        arguments: &[Argument],
        written: &[u32],
    ) -> Result<(), String> {
        let mut runtime = lock(&self.runtime);
        self.compare
            .compare_call(&mut runtime, handles, key, arguments, written)
    }

    fn reruns(&mut self, _key: &str) -> bool {
        self.compare.reruns()
    }

    fn keep(&mut self, kept: bool) -> Result<(), String> {
        ::ops::comparison::keep(kept).map_err(|error| error.to_string())
    }

    fn rerun(
        &mut self,
        handles: &mut Handles<ObjectEntry>,
        key: &str,
        written: &[u32],
        sides: (Result<(), String>, Result<(), String>),
    ) -> Result<(), String> {
        let runtime = lock(&self.runtime);
        self.compare
            .rerun_call(&runtime, handles, key, written, sides)
    }

    fn refuse(
        &mut self,
        handles: &mut Handles<ObjectEntry>,
        key: &str,
        arguments: &[Argument],
        reason: &str,
    ) -> Result<(), String> {
        let mut runtime = lock(&self.runtime);
        self.compare
            .refuse_call(&mut runtime, handles, key, arguments, reason)
    }
}

pub(crate) fn parts(
    written: &[u32],
    extents: Option<&dyn ::ops::Extents>,
) -> Result<Vec<(u32, Vec<::ops::Span>)>, String> {
    let Some(extents) = extents else {
        return Ok(Vec::new());
    };
    let (_, stream) = ::ops::comparison::current()
        .ok_or_else(|| "a call is compared outside a diagnostic forward".to_owned())?;
    let spans = ::ops::comparison::spans(extents, &stream).map_err(|error| error.to_string())?;
    if spans.len() != written.len() {
        return Err(format!(
            "the call states the spans of {} tensors and writes {}",
            spans.len(),
            written.len()
        ));
    }
    Ok(written.iter().copied().zip(spans).collect())
}

/// What the comparison of the call at `key` over `arguments` writing `written` takes, measured
/// before the call runs from the shapes of its arguments, as [`Compare::lend_module`] lends it:
/// the shadow outputs of what it writes, and, of its read-backs, the operands its spans read
/// ([`::ops::comparison::spans_read_bytes`]) and the slots of each index plane it writes whose
/// rows no span states ([`plane_spans`]), read one after another. The page columns of a field the
/// call asks for while it runs join it then ([`Compare::record_overwritten_field`]).
fn measure(
    runtime: &Runtime,
    handles: &Handles<ObjectEntry>,
    (key, arguments): (&str, &[Argument]),
    written: &[u32],
) -> Recorded {
    let (bounds, mut read): (Vec<(u32, u64)>, u64) =
        match module_extents(runtime, handles, key, arguments) {
            Ok(Some((tensors, extents))) => (
                tensors.into_iter().zip(extents.bounds()).collect(),
                ::ops::comparison::spans_read_bytes(&*extents),
            ),
            Ok(None) | Err(_) => (Vec::new(), 0),
        };
    let stated = |handle: u32| {
        bounds
            .iter()
            .find(|(tensor, _)| *tensor == handle)
            .map(|&(_, bound)| bound)
    };

    let mut lent = Vec::new();
    for handle in runtime.outputs(handles, written) {
        let (elements, dtype, bound) = match slot_ref(handles, handle) {
            Some(Slot::Declared { shape, dtype }) => (shape.iter().product(), *dtype, None),
            _ => match runtime.tensor(handles, handle) {
                Ok(tensor) => {
                    let bound = stated(handle);
                    if bound.is_none() {
                        read = read.max(plane_read(runtime, handles, handle, tensor));
                    }
                    (
                        tensor.elem_count(),
                        tensor.dtype(),
                        bound.or_else(|| plane_bound(runtime, handles, handle, tensor)),
                    )
                }
                Err(_) => continue,
            },
        };
        if let Some(width) = ::ops::abi::bytes(dtype) {
            lent.push((elements as u64 * width, bound));
        }
    }
    Recorded {
        shadow: ::ops::comparison::bytes(lent),
        read,
    }
}

fn page_copies(
    arena: &Tensor,
    pages: &[u64],
    snapshot: &Tensor,
    keep: bool,
) -> Result<platform::CopyBatch, String> {
    let lease = |tensor: &Tensor| -> Result<platform::Lease, String> {
        let operand = ::ops::operand(tensor).map_err(|error| error.to_string())?;
        operand
            .lease()
            .cloned()
            .ok_or_else(|| "a state over memory no owner lent".to_owned())
    };
    let (base, rows) = (lease(arena)?, lease(snapshot)?);
    let arena_at = ::ops::operand(arena)
        .map_err(|error| error.to_string())?
        .address();
    let rows_at = ::ops::operand(snapshot)
        .map_err(|error| error.to_string())?
        .address();
    let element = arena
        .dtype()
        .size_in_bytes()
        .ok_or_else(|| "a state of no whole-byte elements".to_owned())? as u64;
    let bytes = snapshot.dims().get(1).copied().unwrap_or(0) as u64 * element;
    let mut copies = platform::CopyBatch::new();
    for (row, &page) in pages.iter().enumerate() {
        let failed = |error: platform::Error| error.to_string();
        let state = base.narrow(arena_at + page, bytes).map_err(failed)?;
        let kept = rows
            .narrow(rows_at + row as u64 * bytes, bytes)
            .map_err(failed)?;
        let (destination, source) = if keep { (kept, state) } else { (state, kept) };
        copies.push(destination, source).map_err(failed)?;
    }
    Ok(copies)
}

fn tensor_span(tensor: &Tensor, offset: u64, bytes: u64) -> Result<platform::Lease, String> {
    let operand = ::ops::operand(tensor).map_err(|error| error.to_string())?;
    let lease = operand
        .lease()
        .ok_or_else(|| "a tensor over memory no owner lent".to_owned())?;
    lease
        .narrow(operand.address() + offset, bytes)
        .map_err(|error| error.to_string())
}

fn state_elements(
    overwritten: &[Overwritten],
    (present, identity): (u32, Option<Koid>),
    field: &str,
) -> Result<usize, String> {
    overwritten
        .iter()
        .find(|context| Some(context.present) == identity)
        .and_then(|context| {
            let index = context.fields.iter().position(|name| *name == field)?;
            context.elements.get(index).copied()
        })
        .ok_or_else(|| format!("tensor {present} is the half of no context keeping `{field}`"))
}

fn named_pages(
    column: &Tensor,
    bytes: u64,
    arena_bytes: u64,
    stream: &platform::Stream,
) -> Result<Vec<u64>, String> {
    let mut pages: Vec<u64> = read_column(column, stream)
        .map_err(|error| format!("reading the pages: {error}"))?
        .into_iter()
        .filter_map(|page| u64::try_from(page).ok())
        .filter(|&page| {
            page.checked_add(bytes)
                .is_some_and(|end| end <= arena_bytes)
        })
        .collect();
    pages.sort_unstable();
    pages.dedup();
    Ok(pages)
}

fn page_snapshot(
    arena: &Tensor,
    pages: &[u64],
    elements: usize,
    stream: &platform::Stream,
) -> Result<Tensor, String> {
    let snapshot =
        ::ops::empty((pages.len(), elements), arena.dtype()).map_err(|error| error.to_string())?;
    let copies = page_copies(arena, pages, &snapshot, true)?;
    drop(copies.submit(stream).map_err(|error| error.to_string())?);
    Ok(snapshot)
}

fn page_scatter(
    arena: &Tensor,
    pages: &[u64],
    snapshot: &Tensor,
    stream: &platform::Stream,
) -> Result<(), String> {
    let copies = page_copies(arena, pages, snapshot, false)?;
    drop(copies.submit(stream).map_err(|error| error.to_string())?);
    Ok(())
}

/// The page-locked bytes [`read_column`] stages to read `column`: its `i64` elements, and none
/// for a column in host memory, which is read where it is.
fn column_bytes(column: &Tensor) -> u64 {
    match column.device() {
        Device::Cpu => 0,
        _ => (column.elem_count() * std::mem::size_of::<i64>()) as u64,
    }
}

/// Reads `column`, a column of `i64`, behind the work `stream` holds. A column on the device,
/// which must be contiguous, is copied through [`column_bytes`] of the page-locked memory the
/// process reserved before it compares ([`platform::copy_to_host_reserved`]), never growing it, so
/// a host call makes no driver call; the copy returns that memory once it is done.
fn read_column(column: &Tensor, stream: &platform::Stream) -> Result<Vec<i64>, String> {
    if matches!(column.device(), Device::Cpu) {
        return column.to_vec1::<i64>().map_err(|error| error.to_string());
    }
    if column.dtype() != DType::I64 || !column.is_contiguous() {
        return Err(format!(
            "a column of {:?} elements that is not a contiguous column of i64",
            column.dtype()
        ));
    }
    let mut host = vec![0_i64; column.elem_count()];
    if host.is_empty() {
        return Ok(host);
    }
    let from = tensor_span(column, 0, column_bytes(column))?;
    platform::copy_to_host_reserved(bytemuck::cast_slice_mut(&mut host), &from, stream)
        .map_err(|error| error.to_string())?;
    Ok(host)
}

fn active_plane_slots(
    slots: &Tensor,
    ratio: usize,
    total_rows: usize,
    stream: &platform::Stream,
) -> Result<Vec<usize>, String> {
    let raw =
        read_column(slots, stream).map_err(|error| format!("reading index_keys slots: {error}"))?;

    let step = ratio.max(1);
    let mut unique: Vec<usize> = raw
        .into_iter()
        .filter(|&slot| slot >= 0)
        .map(|slot| (slot as usize) / step)
        .filter(|&row| row < total_rows)
        .collect();
    unique.sort_unstable();
    unique.dedup();
    Ok(unique)
}

fn module_extents(
    runtime: &Runtime,
    handles: &Handles<ObjectEntry>,
    key: &str,
    arguments: &[Argument],
) -> Result<Option<Stated>, String> {
    let Some(extents) = ::ops::kernel::module_extents(key) else {
        return Ok(None);
    };

    let operand = |handle: u32| {
        runtime
            .tensor(handles, handle)
            .and_then(|tensor| ::ops::operand(tensor).map_err(|error| error.to_string()))
    };
    let operands = arguments
        .iter()
        .map(|argument| match argument {
            Argument::Read(handle) | Argument::Write(handle) | Argument::Clobber(handle) => {
                operand(*handle).map(Some)
            }
            _ => Ok(None),
        })
        .collect::<Result<Vec<_>, String>>()?;
    let listed = arguments
        .iter()
        .zip(&operands)
        .map(|(argument, operand)| match (argument, operand) {
            (Argument::Read(_), Some(operand)) => Ok(::ops::Argument::Read(operand)),
            (Argument::Write(_) | Argument::Clobber(_), Some(operand)) => {
                Ok(::ops::Argument::Write(operand))
            }
            (Argument::Integer(value), _) => Ok(::ops::Argument::Integer(*value)),
            (Argument::Float(value), _) => Ok(::ops::Argument::Float(*value)),
            (Argument::Text(text), _) => Ok(::ops::Argument::Text(text.clone())),
            _ => Err(format!(
                "the call at `{key}` passes an object no operator of the base takes"
            )),
        })
        .collect::<Result<Vec<_>, String>>()?;
    let extents = extents(&listed).map_err(|error| error.to_string())?;

    let written = arguments
        .iter()
        .filter_map(|argument| match argument {
            Argument::Write(handle) | Argument::Clobber(handle) => Some(*handle),
            _ => None,
        })
        .collect();
    Ok(Some((written, extents)))
}

/// The elements of one row of `plane`, a tensor a call writes, when its comparison lends only the
/// rows its index plane's slots name ([`plane_spans`]): a contiguous tensor of rows that are not
/// empty.
fn plane_row(plane: &Tensor) -> Option<usize> {
    let row_elems = *plane.dims().last()?;
    (plane.is_contiguous() && row_elems > 0).then_some(row_elems)
}

fn plane_bound(
    runtime: &Runtime,
    handles: &Handles<ObjectEntry>,
    handle: u32,
    plane: &Tensor,
) -> Option<u64> {
    let (slots, _) = runtime.index_plane(handles, handle)?;
    let row_elems = plane_row(plane)?;
    let width = ::ops::abi::bytes(plane.dtype())?;
    Some(slots.elem_count() as u64 * row_elems as u64 * width)
}

/// The page-locked bytes the comparison of a call writing `plane` at `handle` stages to read the
/// slots of the plane's rows ([`plane_spans`]): none for a tensor that is no index plane.
fn plane_read(
    runtime: &Runtime,
    handles: &Handles<ObjectEntry>,
    handle: u32,
    plane: &Tensor,
) -> u64 {
    match runtime.index_plane(handles, handle) {
        Some((slots, _)) if plane_row(plane).is_some() => column_bytes(slots),
        _ => 0,
    }
}

fn plane_spans(
    runtime: &Runtime,
    handles: &Handles<ObjectEntry>,
    handle: u32,
    plane: &Tensor,
    stream: &platform::Stream,
) -> Result<Option<Vec<::ops::Span>>, String> {
    let Some((slots, ratio)) = runtime.index_plane(handles, handle).cloned() else {
        return Ok(None);
    };
    let Some(row_elems) = plane_row(plane) else {
        return Ok(None);
    };
    let width = ::ops::abi::bytes(plane.dtype())
        .ok_or_else(|| format!("plane dtype {:?} has no whole-byte width", plane.dtype()))?;
    let row_bytes = row_elems as u64 * width;
    let rows = active_plane_slots(&slots, ratio, plane.elem_count() / row_elems, stream)?;
    let spans = rows.into_iter().map(|row| ::ops::Span {
        at: row as u64 * row_bytes,
        bytes: row_bytes,
    });
    Ok(Some(::ops::Span::merged(spans.collect())))
}

fn prepare_compare_written(
    runtime: &Runtime,
    handles: &Handles<ObjectEntry>,
    key: &str,
    reference: &str,
    written: &[u32],
    (comparison, stream): &(Arc<Mutex<::ops::Comparison>>, platform::Stream),
) -> Result<PostCompare, String> {
    let references = written
        .iter()
        .map(|&handle| {
            runtime
                .tensor(handles, handle)
                .and_then(|tensor| ::ops::operand(tensor).map_err(|error| error.to_string()))
        })
        .collect::<Result<Vec<_>, String>>()?;
    let comparison = Arc::clone(comparison);
    let key = key.to_owned();
    let reference = reference.to_owned();
    let stream = stream.clone();
    Ok(Box::new(move || {
        ::ops::comparison::compare(&comparison, &key, &reference, &references, &stream)
            .map_err(|error| error.to_string())
    }))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::package::host::{Files, Step};

    struct StubReplaced {
        launch_before_error: bool,
    }

    impl Replaced for StubReplaced {
        fn has_reference(&self, key: &str) -> bool {
            key == "split_q_kv_norm_commit" || key == "attend_rope_inv_quant"
        }

        fn launch_reference(
            &self,
            key: &str,
            _arguments: &[Argument],
            _tensors: &mut Handles<ObjectEntry>,
            launched: &mut u64,
            _step: &Step,
        ) -> Result<Option<&'static str>, String> {
            if self.launch_before_error {
                *launched += 1;
                return Err(format!("`{key}` faulted after launching GPU work"));
            }
            Err(format!("`{key}` takes 22 arguments, and the list holds 21"))
        }
    }

    struct NoopPackages;
    impl ::ops::Packages for NoopPackages {
        fn launch(
            &self,
            key: &str,
            _arguments: &[::ops::Argument<'_>],
            _extents: Option<&dyn ::ops::Extents>,
        ) -> ::ops::Result<String> {
            Err(::ops::Error::Unsupported {
                operation: "noop",
                reason: key.to_owned(),
            })
        }
    }

    /// Regression for `#1727`: when a replaced (kept) operator rejects the candidate's arguments
    /// before launching any GPU kernel (`launched == before`, e.g. `split_q_kv_norm_commit` 22 vs
    /// 21 arguments), `launch_replaced` classifies it as `ReplacedOutcome::Incompatible` (enabling
    /// candidate output restoration and skip) rather than aborting the diagnostic forward; a fault
    /// after launching GPU work (`launched > before`) still propagates `Err`.
    #[test]
    fn launch_replaced_classifies_pre_launch_arity_mismatch_vs_post_launch_fault() {
        let comparison = Arc::new(Mutex::new(::ops::Comparison::new(platform::Lease::empty())));
        ::ops::comparison::lock(&comparison).begin(
            vec![
                "split_q_kv_norm_commit".to_owned(),
                "attend_rope_inv_quant".to_owned(),
            ],
            Arc::new(::ops::Generation::new(0)),
            Arc::new(NoopPackages),
        );

        let ctx = ::ops::Context::meta(None);
        ctx.set_comparison(Some(Arc::clone(&comparison)));
        let _guard = ctx.enter();

        let mut handles = Handles::new();
        let mut runtime = Runtime::new(Files::default());

        let arity_replaced: Arc<dyn Replaced> = Arc::new(StubReplaced {
            launch_before_error: false,
        });
        let compare_arity = Compare::with_replaced(Some(Arc::downgrade(&arity_replaced)));
        let outcome = compare_arity
            .launch_replaced(&mut runtime, &mut handles, "split_q_kv_norm_commit", &[])
            .expect("pre-launch signature mismatch must return Ok(Incompatible)");
        assert!(
            matches!(outcome, ReplacedOutcome::Incompatible(ref msg) if msg.contains("takes 22 arguments")),
            "expected Incompatible arity mismatch, got unexpected outcome"
        );

        let fault_replaced: Arc<dyn Replaced> = Arc::new(StubReplaced {
            launch_before_error: true,
        });
        let compare_fault = Compare::with_replaced(Some(Arc::downgrade(&fault_replaced)));
        let err = match compare_fault.launch_replaced(
            &mut runtime,
            &mut handles,
            "attend_rope_inv_quant",
            &[],
        ) {
            Ok(_) => panic!("post-launch fault must propagate Err"),
            Err(err) => err,
        };
        assert!(
            err.contains("faulted after launching GPU work"),
            "unexpected error: {err}"
        );
    }
}
