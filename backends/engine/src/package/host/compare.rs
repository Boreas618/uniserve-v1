//! Diagnostic operator-level shadow comparison for sanitizer localization on [`Runtime`].
//!
//! Normal serving forwards check only `Compare::is_active()` (a single relaxed atomic load).
//! When comparison is active, lock acquisition follows a strict total order:
//! `Runtime` -> `Compare`.

use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex, Weak};

use registry::{Argument, Handles, Koid, ObjectEntry, koid, sanitizer};
use service::lock;
use tensor::{DType, Device, Tensor};

use super::{Overwritten, Replaced, Runtime, Slot, slot_ref};
use platform::Background;

type Stated = (Vec<u32>, Box<dyn ::ops::Extents>);

/// Post-call comparison task run after releasing `Kernels` locks and re-entrancy tracking.
pub(crate) type PostCompare = Box<dyn FnOnce() -> Result<(), String>>;

type SavedBuffers = (Vec<(u32, Tensor)>, Vec<(Tensor, Vec<u64>, Tensor)>);

/// Independent diagnostic comparison state shared between `sanitizer::CompareHook` and [`Runtime`].
#[derive(Default)]
pub(crate) struct Compare {
    active: AtomicBool,
    replaced: Mutex<Option<Weak<dyn Replaced>>>,
    scratch: Mutex<SavedBuffers>,
}

impl Compare {
    pub(crate) fn new() -> Self {
        Self::default()
    }

    pub(crate) fn with_replaced(replaced: Option<Weak<dyn Replaced>>) -> Self {
        Self {
            active: AtomicBool::new(false),
            replaced: Mutex::new(replaced),
            scratch: Mutex::new((Vec::new(), Vec::new())),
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

    pub(crate) fn clear(&self) {
        self.active.store(false, Ordering::Relaxed);
        let mut scratch = lock(&self.scratch);
        scratch.0.clear();
        scratch.1.clear();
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
        !self.is_active() && scratch.0.is_empty() && scratch.1.is_empty()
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
        let mut held = Vec::new();
        for column in [Some(pages), Some(kept), token_pages].into_iter().flatten() {
            held.extend(
                named_pages(column, state_bytes, arena_bytes)
                    .map_err(|error| format!("field `{name}`: {error}"))?,
            );
        }
        held.sort_unstable();
        held.dedup();
        let stream = ::ops::comparison::current()
            .map(|(_, stream)| stream)
            .ok_or_else(|| format!("field `{name}`: a comparison lends no stream"))?;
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
    ) -> Result<Option<&'static str>, String> {
        let Some(replaced) = self.upgrade_replaced() else {
            return Ok(None);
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
        let mut launched = runtime.launched_count();
        let outcome = replaced.launch_reference(key, arguments, handles, &mut launched, &step);
        while runtime.launched_count() < launched {
            runtime.record_launch();
        }
        keep.0 = false;
        ::ops::comparison::keep(false).map_err(|error| error.to_string())?;
        outcome
    }

    pub(crate) fn lend_compare(
        &self, background: &Background,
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
                None => plane_spans(background, runtime, handles, handle, &tensor, &stream)?,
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
        &self, background: &Background,
        runtime: &mut Runtime,
        handles: &mut Handles<ObjectEntry>,
        (key, arguments): (&str, &[Argument]),
        (written, clobbered): (&[u32], &[u32]),
    ) -> Result<(), String> {
        let parts = match module_extents(runtime, handles, key, arguments)? {
            Some((tensors, extents)) => parts(&tensors, Some(&*extents))?,
            None => Vec::new(),
        };
        self.lend_compare(background, runtime, handles, (written, clobbered), &parts)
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

        if self
            .launch_replaced(runtime, handles, key, arguments)?
            .is_none()
        {
            return Err(format!("no replaced reference kernel covers `{key}`"));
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

        let Some(reference) = self.launch_replaced(runtime, handles, key, arguments)? else {
            return Err(format!("no replaced reference kernel covers `{key}`"));
        };
        prepare_compare_written(
            runtime,
            handles,
            key,
            reference,
            written,
            &(comparison, stream),
        )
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

    fn shadow_bytes(
        &mut self,
        handles: &Handles<ObjectEntry>,
        key: &str,
        arguments: &[Argument],
        written: &[u32],
    ) -> u64 {
        let runtime = lock(&self.runtime);
        shadow_bytes(&runtime, handles, (key, arguments), written)
    }

    fn end_recorded(&mut self, _key: &str, path: &str, shadow: u64) -> Result<(), String> {
        ::ops::end_call(path, ::ops::PACKAGE, shadow).map_err(|error| error.to_string())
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

fn shadow_bytes(
    runtime: &Runtime,
    handles: &Handles<ObjectEntry>,
    (key, arguments): (&str, &[Argument]),
    written: &[u32],
) -> u64 {
    let bounds: Vec<(u32, u64)> = match module_extents(runtime, handles, key, arguments) {
        Ok(Some((tensors, extents))) => tensors.into_iter().zip(extents.bounds()).collect(),
        Ok(None) | Err(_) => Vec::new(),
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
                Ok(tensor) => (
                    tensor.elem_count(),
                    tensor.dtype(),
                    stated(handle).or_else(|| plane_bound(runtime, handles, handle, tensor)),
                ),
                Err(_) => continue,
            },
        };
        if let Some(width) = ::ops::abi::bytes(dtype) {
            lent.push((elements as u64 * width, bound));
        }
    }
    ::ops::comparison::bytes(lent)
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

fn named_pages(column: &Tensor, bytes: u64, arena_bytes: u64) -> Result<Vec<u64>, String> {
    let mut pages: Vec<u64> = column
        .to_device(&Device::Cpu)
        .and_then(|column| column.to_vec1::<i64>())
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

fn active_plane_slots(
    background: &Background,
    slots: &Tensor,
    ratio: usize,
    total_rows: usize,
    stream: &platform::Stream,
) -> Result<Vec<usize>, String> {
    let count = slots.elem_count();
    if count == 0 {
        return Ok(Vec::new());
    }
    let raw: Vec<i64> = if !matches!(slots.device(), Device::Cpu) {
        let mut host = vec![0_i64; count];
        let from = tensor_span(slots, 0, (count * std::mem::size_of::<i64>()) as u64)?;
        platform::copy_to_host(
            background,
            bytemuck::cast_slice_mut(&mut host),
            &from,
            stream,
        )
        .map_err(|error| error.to_string())?;
        host
    } else {
        slots
            .to_vec1::<i64>()
            .map_err(|error| format!("reading index_keys slots: {error}"))?
    };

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

fn plane_bound(
    runtime: &Runtime,
    handles: &Handles<ObjectEntry>,
    handle: u32,
    plane: &Tensor,
) -> Option<u64> {
    let (slots, _) = runtime.index_plane(handles, handle)?;
    let row_elems = *plane.dims().last()?;
    let width = ::ops::abi::bytes(plane.dtype())?;
    (plane.is_contiguous() && row_elems > 0)
        .then(|| slots.elem_count() as u64 * row_elems as u64 * width)
}

fn plane_spans(
    background: &Background, runtime: &Runtime,
    handles: &Handles<ObjectEntry>,
    handle: u32,
    plane: &Tensor,
    stream: &platform::Stream,
) -> Result<Option<Vec<::ops::Span>>, String> {
    let Some((slots, ratio)) = runtime.index_plane(handles, handle).cloned() else {
        return Ok(None);
    };
    let Some(&row_elems) = plane.dims().last() else {
        return Ok(None);
    };
    if !plane.is_contiguous() || row_elems == 0 {
        return Ok(None);
    }
    let width = ::ops::abi::bytes(plane.dtype())
        .ok_or_else(|| format!("plane dtype {:?} has no whole-byte width", plane.dtype()))?;
    let row_bytes = row_elems as u64 * width;
    let rows = active_plane_slots(background, &slots, ratio, plane.elem_count() / row_elems, stream)?;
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
