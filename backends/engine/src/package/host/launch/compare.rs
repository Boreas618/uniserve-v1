//! Isolated shadow-comparison state ([`CompareState`]), snapshot/restore, rerun, and deferral
//! logic for [`TensorHost`].
//!
//! `CompareState` lives independently of [`TensorHost`] behind `Arc<CompareState>` and is wired
//! directly into [`registry::Objects::set_sanitizer_compare`]. Normal serving forwards observe
//! only a relaxed atomic load (`CompareState::is_active`), acquiring zero comparison locks.
//! When comparison is active, lock acquisition follows a strict total order:
//! `TensorHost` -> `CompareState::inner`.

use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex, Weak};

use registry::{Argument, Handles, Koid, ObjectEntry, koid};
use service::lock;
use tensor::{DType, Device, Tensor};

use super::super::{Overwritten, Replaced, Slot, TensorHost, slot_ref};

/// The extents a call states of what it writes ([`module_extents`]), with the handles of the
/// tensors it writes, in the order its arguments state them.
type Stated = (Vec<u32>, Box<dyn ops::Extents>);

/// Transient buffers held only while a diagnostic comparison forward is executing, plus the weak
/// handle to the serving instance being replaced (if the update replaces the model).
#[derive(Default)]
struct CompareBuffers {
    replaced: Option<Weak<dyn Replaced>>,
    lent: Vec<(u32, Tensor)>,
    saved: Vec<(Tensor, Vec<u64>, Tensor)>,
}

/// Independent shadow-comparison state shared between [`super::super::backends::TensorCompare`]
/// and [`TensorHost`].
#[derive(Default)]
pub(crate) struct CompareState {
    /// Whether a compared candidate call is actively executing (`lend_compare`..`restore_compare`),
    /// tracked independently of `lent` so pure-context-write kernels with empty `outputs` still
    /// snapshot overwritten recurrent state before mutating it, while normal serving steps pay
    /// only a single relaxed atomic check.
    active: AtomicBool,
    inner: Mutex<CompareBuffers>,
}

impl CompareState {
    pub(crate) fn new() -> Self {
        Self::default()
    }

    pub(crate) fn with_replaced(replaced: Option<Weak<dyn Replaced>>) -> Self {
        Self {
            active: AtomicBool::new(false),
            inner: Mutex::new(CompareBuffers {
                replaced,
                lent: Vec::new(),
                saved: Vec::new(),
            }),
        }
    }

    /// Lock-free check for normal forward paths (`context_field`) to skip snapshot work when no
    /// compared candidate call is active.
    pub(crate) fn is_active(&self) -> bool {
        self.active.load(Ordering::Relaxed)
    }

    pub(crate) fn replace(&self, serving: Option<&Arc<dyn Replaced>>) {
        lock(&self.inner).replaced = serving.map(Arc::downgrade);
    }

    pub(crate) fn replaced_weak(&self) -> Option<Weak<dyn Replaced>> {
        lock(&self.inner).replaced.clone()
    }

    /// Clears transient per-call comparison buffers and deactivates comparison mode on call end.
    pub(crate) fn clear(&self) {
        self.active.store(false, Ordering::Relaxed);
        let mut guard = lock(&self.inner);
        guard.lent.clear();
        guard.saved.clear();
    }

    #[cfg(test)]
    pub(crate) fn set_active_for_test(&self, active: bool) {
        self.active.store(active, Ordering::Relaxed);
    }

    #[cfg(test)]
    pub(crate) fn push_lent_for_test(&self, handle: u32, tensor: Tensor) {
        lock(&self.inner).lent.push((handle, tensor));
    }

    #[cfg(test)]
    pub(crate) fn is_clean(&self) -> bool {
        let guard = lock(&self.inner);
        !self.is_active() && guard.lent.is_empty() && guard.saved.is_empty()
    }

    fn upgrade_replaced(&self) -> Option<Arc<dyn Replaced>> {
        lock(&self.inner).replaced.as_ref().and_then(Weak::upgrade)
    }

    fn has_replaced(&self, key: &str) -> bool {
        self.upgrade_replaced()
            .is_some_and(|replaced| replaced.has_reference(key))
    }

    /// Whether the reference of a compared call is the call's own kernel launched again under the
    /// kept generation: the generation compared keeps the model, which replaces no model, and
    /// changes the modules its kernels compile.
    pub(crate) fn reruns(&self) -> bool {
        self.upgrade_replaced().is_none()
    }

    pub(crate) fn compares(&self, key: &str) -> bool {
        let active = ops::comparison::current()
            .is_some_and(|(comparison, _)| ops::comparison::lock(&comparison).compares(key));
        active && (self.reruns() || self.has_replaced(key))
    }

    /// Snapshots every overwritten-context page the kernel may write while a diagnostic forward
    /// is comparing generations, so [`Self::restore_compare`] restores them before the reference
    /// side runs.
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
        let stream = ops::comparison::current()
            .map(|(_, stream)| stream)
            .ok_or_else(|| format!("field `{name}`: a comparison lends no stream"))?;
        let snapshot = page_snapshot(arena, &held, elements, &stream)
            .map_err(|error| format!("field `{name}`: keeping the states: {error}"))?;
        lock(&self.inner)
            .saved
            .push((arena.clone(), held, snapshot));
        Ok(())
    }

    /// Runs the replaced model's kernel at `key` as the reference of a compared call, under the
    /// kept generation ([`ops::comparison::keep`]), so it launches the modules the serving side
    /// computes the call with.
    fn launch_replaced(
        &self,
        host: &mut TensorHost,
        handles: &mut Handles<ObjectEntry>,
        key: &str,
        arguments: &[Argument],
    ) -> Result<Option<&'static str>, String> {
        let Some(replaced) = self.upgrade_replaced() else {
            return Ok(None);
        };
        let step = host.lent_step();
        struct KeepGuard(bool);
        impl Drop for KeepGuard {
            fn drop(&mut self) {
                if self.0 {
                    let _ = ops::comparison::keep(false);
                }
            }
        }
        ops::comparison::keep(true).map_err(|error| error.to_string())?;
        let mut keep = KeepGuard(true);
        let mut launched = host.launched_count();
        let outcome = replaced.launch_reference(key, arguments, handles, &mut launched, &step);
        while host.launched_count() < launched {
            host.record_launch();
        }
        keep.0 = false;
        ops::comparison::keep(false).map_err(|error| error.to_string())?;
        outcome
    }

    /// Lends the candidate of a compared call what it writes in place of the tensors at
    /// `written` (`ops::Comparison::lend`).
    pub(crate) fn lend_compare(
        &self,
        host: &mut TensorHost,
        handles: &mut Handles<ObjectEntry>,
        (written, clobbered): (&[u32], &[u32]),
        parts: &[(u32, Vec<ops::Span>)],
    ) -> Result<(), String> {
        let (comparison, stream) = ops::comparison::current()
            .ok_or_else(|| "a call is compared outside a diagnostic forward".to_owned())?;
        let written = &host.outputs(handles, written);
        let results: Vec<bool> = written
            .iter()
            .map(|handle| !clobbered.contains(handle))
            .collect();
        let mut operands = Vec::with_capacity(written.len());
        let mut spans = Vec::with_capacity(written.len());
        let mut to_bind: Vec<(usize, u32, Tensor)> = Vec::new();

        for (index, &handle) in written.iter().enumerate() {
            let tensor = host.storage(handles, handle)?;
            let stated = parts
                .iter()
                .find(|(part, _)| *part == handle)
                .map(|(_, spans)| spans.clone());
            let held = match stated {
                Some(spans) => Some(spans),
                None => plane_spans(host, handles, handle, &tensor, &stream)?,
            };
            operands.push(ops::operand(&tensor).map_err(|error| error.to_string())?);
            if held.is_none() {
                to_bind.push((index, handle, tensor));
            }
            spans.push(held);
        }

        let outputs = ops::comparison::lock(&comparison)
            .lend(&operands, &spans, &results, &stream)
            .map_err(|error| error.to_string())?;

        let mut guard = lock(&self.inner);
        for (index, handle, tensor) in to_bind {
            let output = &outputs[index];
            // The shadow output is leased from the comparison's region, which the tensor holds.
            let lease = output.lease().ok_or_else(|| {
                "a shadow output of a comparison carries no lease of its region".to_owned()
            })?;
            let lent = ops::retained(lease, tensor.dims(), tensor.dtype(), tensor.device())
                .map_err(|error| error.to_string())?;
            handles
                .replace_object(handle, ObjectEntry::payload(Slot::Bound(lent)))
                .map_err(|fault| fault.to_string())?;
            guard.lent.push((handle, tensor));
        }
        self.active.store(true, Ordering::Relaxed);
        Ok(())
    }

    /// Lends the candidate of a module's own compared call at `key` over `arguments` what it
    /// writes in place of the tensors at `written` ([`Self::lend_compare`]).
    pub(crate) fn lend_module(
        &self,
        host: &mut TensorHost,
        handles: &mut Handles<ObjectEntry>,
        (key, arguments): (&str, &[Argument]),
        (written, clobbered): (&[u32], &[u32]),
    ) -> Result<(), String> {
        let parts = match module_extents(host, handles, key, arguments)? {
            Some((tensors, extents)) => parts(&tensors, Some(&*extents))?,
            None => Vec::new(),
        };
        self.lend_compare(host, handles, (written, clobbered), &parts)
    }

    /// Ends the candidate of a compared call, restoring saved overwritten pages and shadowed
    /// handles so the reference runs over the original tensors.
    pub(crate) fn restore_compare(
        &self,
        host: &TensorHost,
        handles: &mut Handles<ObjectEntry>,
        written: &[u32],
    ) -> Result<(), String> {
        self.active.store(false, Ordering::Relaxed);
        let written = &host.outputs(handles, written);
        let mut first_error: Option<String> = None;
        let mut record_err = |outcome: Result<(), String>| {
            if let Err(error) = outcome
                && first_error.is_none()
            {
                first_error = Some(error);
            }
        };

        let (saved, lent) = {
            let mut guard = lock(&self.inner);
            (
                std::mem::take(&mut guard.saved),
                std::mem::take(&mut guard.lent),
            )
        };

        if !saved.is_empty() {
            match ops::comparison::current() {
                Some((_, stream)) => {
                    for (arena, pages, snapshot) in saved {
                        record_err(page_scatter(&arena, &pages, &snapshot, &stream));
                    }
                }
                None => record_err(Err("a comparison lends no stream".to_owned())),
            }
        }
        if let Some((comparison, stream)) = ops::comparison::current() {
            let left = written
                .iter()
                .map(|&handle| {
                    host.tensor(handles, handle)
                        .and_then(|tensor| ops::operand(tensor).map_err(|error| error.to_string()))
                })
                .collect::<Result<Vec<_>, String>>();
            match left {
                Ok(left) => record_err(
                    ops::comparison::lock(&comparison)
                        .candidate(&left, &stream)
                        .map_err(|error| error.to_string()),
                ),
                Err(error) => record_err(Err(error)),
            }
        }
        // Always restore every shadowed handle back to its original tensor even if an earlier
        // scatter or candidate capture failed.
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

    /// Runs the replaced reference kernel over the real tensors after a candidate failure and
    /// records the refusal so every rank completes the same launches.
    pub(crate) fn refuse_call(
        &self,
        host: &mut TensorHost,
        handles: &mut Handles<ObjectEntry>,
        key: &str,
        arguments: &[Argument],
        reason: &str,
    ) -> Result<(), String> {
        let (comparison, _) = ops::comparison::current()
            .ok_or_else(|| "a call is compared outside a diagnostic forward".to_owned())?;

        if self
            .launch_replaced(host, handles, key, arguments)?
            .is_none()
        {
            return Err(format!("no replaced reference kernel covers `{key}`"));
        }
        ops::comparison::lock(&comparison).refuse(key, reason);
        Ok(())
    }

    pub(crate) fn compare_call(
        &self,
        host: &mut TensorHost,
        handles: &mut Handles<ObjectEntry>,
        key: &str,
        arguments: &[Argument],
        written: &[u32],
    ) -> Result<(), String> {
        self.prepare_compare_call(host, handles, key, arguments, written)?
            .run()
    }

    /// Runs the replaced reference kernel and captures all comparison operands so the caller can
    /// invoke `ops::comparison::compare` after releasing its own locks and re-entrancy guards.
    pub(crate) fn prepare_compare_call(
        &self,
        host: &mut TensorHost,
        handles: &mut Handles<ObjectEntry>,
        key: &str,
        arguments: &[Argument],
        written: &[u32],
    ) -> Result<DeferredCompare, String> {
        let (comparison, stream) = ops::comparison::current()
            .ok_or_else(|| "a call is compared outside a diagnostic forward".to_owned())?;
        let written = &host.outputs(handles, written);

        let Some(reference) = self.launch_replaced(host, handles, key, arguments)? else {
            return Err(format!("no replaced reference kernel covers `{key}`"));
        };
        prepare_compare_written(
            host,
            handles,
            key,
            reference,
            written,
            &(comparison, stream),
        )
    }

    /// Ends the compared call at `key` whose reference the instance ran again under the kept
    /// generation ([`Self::reruns`]).
    pub(crate) fn rerun_call(
        &self,
        host: &TensorHost,
        handles: &Handles<ObjectEntry>,
        key: &str,
        written: &[u32],
        sides: (Result<(), String>, Result<(), String>),
    ) -> Result<(), String> {
        if let Some(deferred) = self.prepare_rerun_call(host, handles, key, written, sides)? {
            deferred.run()?;
        }
        Ok(())
    }

    /// Prepares the comparison operands for a rerun call so `ops::comparison::compare` can run
    /// after releasing the caller's instance lock and re-entrancy guard.
    pub(crate) fn prepare_rerun_call(
        &self,
        host: &TensorHost,
        handles: &Handles<ObjectEntry>,
        key: &str,
        written: &[u32],
        (candidate, reference): (Result<(), String>, Result<(), String>),
    ) -> Result<Option<DeferredCompare>, String> {
        let (comparison, stream) = ops::comparison::current()
            .ok_or_else(|| "a call is compared outside a diagnostic forward".to_owned())?;
        reference?;
        if let Err(reason) = candidate {
            ops::comparison::lock(&comparison).refuse(key, &reason);
            return Ok(None);
        }
        let written = &host.outputs(handles, written);
        prepare_compare_written(host, handles, key, "kept", written, &(comparison, stream))
            .map(Some)
    }
}

/// The spans a compared call writes of each tensor at `written`, the handles of its written
/// tensors in the order its arguments state them, as `extents` names them from the arguments'
/// values (`ops::comparison::spans`); none for a call that states no extents.
pub(crate) fn parts(
    written: &[u32],
    extents: Option<&dyn ops::Extents>,
) -> Result<Vec<(u32, Vec<ops::Span>)>, String> {
    let Some(extents) = extents else {
        return Ok(Vec::new());
    };
    let (_, stream) = ops::comparison::current()
        .ok_or_else(|| "a call is compared outside a diagnostic forward".to_owned())?;
    let spans = ops::comparison::spans(extents, &stream).map_err(|error| error.to_string())?;
    if spans.len() != written.len() {
        return Err(format!(
            "the call states the spans of {} tensors and writes {}",
            spans.len(),
            written.len()
        ));
    }
    Ok(written.iter().copied().zip(spans).collect())
}

/// What a comparison of the call at `key` over `arguments`, which writes the tensors at
/// `written`, carves from the comparison's region (`ops::comparison::bytes`), from their shapes
/// alone.
pub(crate) fn shadow_bytes(
    host: &TensorHost,
    handles: &Handles<ObjectEntry>,
    (key, arguments): (&str, &[Argument]),
    written: &[u32],
) -> u64 {
    let bounds: Vec<(u32, u64)> = match module_extents(host, handles, key, arguments) {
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
    for handle in host.outputs(handles, written) {
        let (elements, dtype, bound) = match slot_ref(handles, handle) {
            Some(Slot::Declared { shape, dtype }) => (shape.iter().product(), *dtype, None),
            _ => match host.tensor(handles, handle) {
                Ok(tensor) => (
                    tensor.elem_count(),
                    tensor.dtype(),
                    stated(handle).or_else(|| plane_bound(host, handles, handle, tensor)),
                ),
                Err(_) => continue,
            },
        };
        if let Some(width) = ops::abi::bytes(dtype) {
            lent.push((elements as u64 * width, bound));
        }
    }
    ops::comparison::bytes(lent)
}

/// The device copies between the state of each of `pages` in `arena`, the field's 1-D view of
/// the device arena, `elements` wide from the page's byte offset, and row `i` of `snapshot`,
/// `[pages.len(), elements]` contiguous: from the arena into the snapshot when `keep`, back
/// otherwise.
fn page_copies(
    arena: &Tensor,
    pages: &[u64],
    snapshot: &Tensor,
    keep: bool,
) -> Result<platform::CopyBatch, String> {
    let lease = |tensor: &Tensor| -> Result<platform::Lease, String> {
        let operand = ops::operand(tensor).map_err(|error| error.to_string())?;
        operand
            .lease()
            .cloned()
            .ok_or_else(|| "a state over memory no owner lent".to_owned())
    };
    let (base, rows) = (lease(arena)?, lease(snapshot)?);
    let arena_at = ops::operand(arena)
        .map_err(|error| error.to_string())?
        .address();
    let rows_at = ops::operand(snapshot)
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

/// The lease of the `bytes` from byte `offset` of `tensor`'s memory.
fn tensor_span(tensor: &Tensor, offset: u64, bytes: u64) -> Result<platform::Lease, String> {
    let operand = ops::operand(tensor).map_err(|error| error.to_string())?;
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
        ops::empty((pages.len(), elements), arena.dtype()).map_err(|error| error.to_string())?;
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
        platform::copy_to_host(bytemuck::cast_slice_mut(&mut host), &from, stream)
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
    host: &TensorHost,
    handles: &Handles<ObjectEntry>,
    key: &str,
    arguments: &[Argument],
) -> Result<Option<Stated>, String> {
    let Some(extents) = ops::kernel::module_extents(key) else {
        return Ok(None);
    };

    let operand = |handle: u32| {
        host.tensor(handles, handle)
            .and_then(|tensor| ops::operand(tensor).map_err(|error| error.to_string()))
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
            (Argument::Read(_), Some(operand)) => Ok(ops::Argument::Read(operand)),
            (Argument::Write(_) | Argument::Clobber(_), Some(operand)) => {
                Ok(ops::Argument::Write(operand))
            }
            (Argument::Integer(value), _) => Ok(ops::Argument::Integer(*value)),
            (Argument::Float(value), _) => Ok(ops::Argument::Float(*value)),
            (Argument::Text(text), _) => Ok(ops::Argument::Text(text.clone())),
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
    host: &TensorHost,
    handles: &Handles<ObjectEntry>,
    handle: u32,
    plane: &Tensor,
) -> Option<u64> {
    let (slots, _) = host.index_plane(handles, handle)?;
    let row_elems = *plane.dims().last()?;
    let width = ops::abi::bytes(plane.dtype())?;
    (plane.is_contiguous() && row_elems > 0)
        .then(|| slots.elem_count() as u64 * row_elems as u64 * width)
}

fn plane_spans(
    host: &TensorHost,
    handles: &Handles<ObjectEntry>,
    handle: u32,
    plane: &Tensor,
    stream: &platform::Stream,
) -> Result<Option<Vec<ops::Span>>, String> {
    let Some((slots, ratio)) = host.index_plane(handles, handle).cloned() else {
        return Ok(None);
    };
    let Some(&row_elems) = plane.dims().last() else {
        return Ok(None);
    };
    if !plane.is_contiguous() || row_elems == 0 {
        return Ok(None);
    }
    let width = ops::abi::bytes(plane.dtype())
        .ok_or_else(|| format!("plane dtype {:?} has no whole-byte width", plane.dtype()))?;
    let row_bytes = row_elems as u64 * width;
    let rows = active_plane_slots(&slots, ratio, plane.elem_count() / row_elems, stream)?;
    let spans = rows.into_iter().map(|row| ops::Span {
        at: row as u64 * row_bytes,
        bytes: row_bytes,
    });
    Ok(Some(ops::Span::merged(spans.collect())))
}

fn prepare_compare_written(
    host: &TensorHost,
    handles: &Handles<ObjectEntry>,
    key: &str,
    reference: &str,
    written: &[u32],
    (comparison, stream): &(Arc<Mutex<ops::Comparison>>, platform::Stream),
) -> Result<DeferredCompare, String> {
    let references = written
        .iter()
        .map(|&handle| {
            host.tensor(handles, handle)
                .and_then(|tensor| ops::operand(tensor).map_err(|error| error.to_string()))
        })
        .collect::<Result<Vec<_>, String>>()?;
    Ok(DeferredCompare {
        comparison: Arc::clone(comparison),
        key: key.to_owned(),
        reference: reference.to_owned(),
        references,
        stream: stream.clone(),
    })
}

/// Prepared operands for a post-call `ops::comparison::compare` invocation, executed after
/// releasing `Kernels` locks and re-entrancy tracking.
pub(crate) struct DeferredCompare {
    comparison: Arc<Mutex<ops::Comparison>>,
    key: String,
    reference: String,
    references: Vec<ops::Operand>,
    stream: platform::Stream,
}

impl DeferredCompare {
    pub(crate) fn run(self) -> Result<(), String> {
        ops::comparison::compare(
            &self.comparison,
            &self.key,
            &self.reference,
            &self.references,
            &self.stream,
        )
        .map_err(|error| error.to_string())
    }
}
