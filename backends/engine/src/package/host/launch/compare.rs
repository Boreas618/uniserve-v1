//! Update-comparison snapshot, rerun, and deferral logic for [`TensorHost`].

use std::sync::{Arc, Mutex};

use registry::{Argument, Handles, Koid, ObjectEntry, koid};
use tensor::{DType, Device, Shape, Tensor};

use super::super::{Overwritten, PlaneSnapshot, Slot, TensorHost};

/// The device copies between the state of each of `pages` in `arena`, the field's 1-D view of
/// the device arena, `elements` wide from the page's byte offset, and row `i` of `snapshot`,
/// `[pages.len(), elements]` contiguous: from the arena into the snapshot when `keep`, back
/// otherwise. Plain device copies, so keeping and restoring states needs no compiled module and
/// no host upload.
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
        .ptr()
        .address();
    let rows_at = ops::operand(snapshot)
        .map_err(|error| error.to_string())?
        .ptr()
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
        .narrow(operand.ptr().address() + offset, bytes)
        .map_err(|error| error.to_string())
}

/// Copies `slots` rows of `row_elems` elements between `plane` and contiguous `snapshot` rows:
/// into `snapshot` when `gather` is true, back into `plane` otherwise.
fn plane_row_copies(
    plane: &Tensor,
    slots: &[usize],
    snapshot: &Tensor,
    row_elems: usize,
    gather: bool,
    stream: &platform::Stream,
) -> Result<(), String> {
    if slots.is_empty() || row_elems == 0 {
        return Ok(());
    }
    let width = ops::abi::bytes(plane.dtype())
        .ok_or_else(|| format!("plane dtype {:?} has no whole-byte width", plane.dtype()))?
        as usize;
    let row_bytes = (row_elems * width) as u64;
    // `slot < total_rows` was verified by `active_plane_slots`, and `snapshot` holds
    // `slots.len()` contiguous rows.
    let mut copies = platform::CopyBatch::new();
    for (i, &slot) in slots.iter().enumerate() {
        let plane_row = tensor_span(plane, slot as u64 * row_bytes, row_bytes)?;
        let snapshot_row = tensor_span(snapshot, i as u64 * row_bytes, row_bytes)?;
        let (destination, source) = if gather {
            (snapshot_row, plane_row)
        } else {
            (plane_row, snapshot_row)
        };
        copies
            .push(destination, source)
            .map_err(|error| error.to_string())?;
    }
    drop(copies.submit(stream).map_err(|error| error.to_string())?);
    Ok(())
}

impl TensorHost {
    fn state_elements(
        overwritten: &[Overwritten],
        (present, identity): (u32, Option<Koid>),
        _layer: u64,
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

    /// The pages a lent I64 page column names, read on the host as their `u64` byte offsets: each
    /// page once, [`nn::NO_PAGE`] (no page) and any page whose state of `bytes` does not end
    /// inside the arena's `arena_bytes` left out.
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

    /// Keeps the states of `pages` of `arena`, each `elements` wide, on `stream`.
    fn page_snapshot(
        arena: &Tensor,
        pages: &[u64],
        elements: usize,
        stream: &platform::Stream,
    ) -> Result<Tensor, String> {
        let snapshot =
            ops::empty((pages.len(), elements), arena.dtype()).map_err(|error| error.to_string())?;
        // Every source is one page's state inside the arena and every destination a row of the
        // snapshot allocated above, disjoint from one another, read and written in stream order
        // behind the forward's work on `stream`.
        let copies = page_copies(arena, pages, &snapshot, true)?;
        drop(copies.submit(stream).map_err(|error| error.to_string())?);
        Ok(snapshot)
    }

    /// Writes `snapshot`, which [`Self::page_snapshot`] kept of `pages`, back into `arena` on
    /// `stream`.
    fn page_scatter(
        arena: &Tensor,
        pages: &[u64],
        snapshot: &Tensor,
        stream: &platform::Stream,
    ) -> Result<(), String> {
        // `pages` holds each page once and the base places pages disjoint, so the destinations
        // are disjoint states of the arena; the sources are the snapshot's rows, written before in
        // stream order.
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
        let raw: Vec<u32> = if !matches!(slots.device(), Device::Cpu) {
            let mut host = vec![0_u32; count];
            let from = tensor_span(slots, 0, (count * std::mem::size_of::<u32>()) as u64)?;
            platform::copy_to_host(bytemuck::cast_slice_mut(&mut host), &from, stream)
                .map_err(|error| error.to_string())?;
            host
        } else {
            slots
                .to_vec1::<u32>()
                .map_err(|error| format!("reading index_keys slots: {error}"))?
        };

        let step = ratio.max(1);
        let mut unique: Vec<usize> = raw
            .into_iter()
            .filter(|&slot| slot != nn::NO_SLOT && (slot as i32) >= 0)
            .map(|slot| (slot as usize) / step)
            .filter(|&row| row < total_rows)
            .collect();
        unique.sort_unstable();
        unique.dedup();
        Ok(unique)
    }

    fn gather_plane_rows(
        plane: &Tensor,
        slots: &[usize],
        row_elems: usize,
        stream: &platform::Stream,
    ) -> Result<Tensor, String> {
        let snapshot = ops::empty(Shape::from(vec![slots.len(), row_elems]), plane.dtype())
            .map_err(|error| error.to_string())?;
        plane_row_copies(plane, slots, &snapshot, row_elems, true, stream)?;
        Ok(snapshot)
    }

    fn scatter_plane_rows(
        plane: &Tensor,
        slots: &[usize],
        snapshot: &Tensor,
        row_elems: usize,
        stream: &platform::Stream,
    ) -> Result<(), String> {
        plane_row_copies(plane, slots, snapshot, row_elems, false, stream)
    }

    /// Snapshots every overwritten-context page the kernel may write while a diagnostic forward
    /// is comparing generations, so [`Self::restore_compare`] restores them before the reference
    /// side runs.
    pub(super) fn save_overwritten_field(
        &mut self,
        handles: &Handles<ObjectEntry>,
        present: u32,
        layer: u64,
        name: &str,
        dtype: DType,
        (pages, kept, token_pages, arena): (&Tensor, &Tensor, Option<&Tensor>, &Tensor),
    ) -> Result<(), String> {
        let identity = koid(handles, present);
        let elements = Self::state_elements(&self.overwritten, (present, identity), layer, name)?;
        let element = dtype
            .size_in_bytes()
            .ok_or_else(|| format!("field `{name}`: a state of no whole-byte elements"))?;
        let arena_bytes = (arena.elem_count() * element) as u64;
        let state_bytes = (elements * element) as u64;
        let mut held = Vec::new();
        for column in [Some(pages), Some(kept), token_pages].into_iter().flatten() {
            held.extend(
                Self::named_pages(column, state_bytes, arena_bytes)
                    .map_err(|error| format!("field `{name}`: {error}"))?,
            );
        }
        held.sort_unstable();
        held.dedup();
        let stream = ops::comparison::current()
            .map(|(_, stream)| stream)
            .ok_or_else(|| format!("field `{name}`: a comparison lends no stream"))?;
        let snapshot = Self::page_snapshot(arena, &held, elements, &stream)
            .map_err(|error| format!("field `{name}`: keeping the states: {error}"))?;
        self.saved.push((arena.clone(), held, snapshot));
        Ok(())
    }

    fn has_replaced(&self, key: &str) -> bool {
        self.replaced
            .as_ref()
            .and_then(std::sync::Weak::upgrade)
            .is_some_and(|replaced| replaced.has_reference(key))
    }

    /// Runs the replaced model's kernel at `key` as the reference of a compared call, under the
    /// kept generation ([`ops::comparison::keep`]), so it launches the modules the serving side
    /// computes the call with.
    fn launch_replaced(
        &mut self,
        handles: &mut Handles<ObjectEntry>,
        key: &str,
        arguments: &[Argument],
    ) -> Result<Option<&'static str>, String> {
        let Some(replaced) = self.replaced.as_ref().and_then(std::sync::Weak::upgrade) else {
            return Ok(None);
        };
        let step = self.lent_step();
        ops::comparison::keep(true).map_err(|error| error.to_string())?;
        let launched =
            replaced.launch_reference(key, arguments, handles, &mut self.launched, &step);
        ops::comparison::keep(false).map_err(|error| error.to_string())?;
        launched
    }

    /// Whether the reference of a compared call is the call's own kernel launched again under the
    /// kept generation: the generation compared keeps the model, which replaces no model, and
    /// changes the modules its kernels compile.
    pub(crate) fn reruns(&self) -> bool {
        self.replaced
            .as_ref()
            .and_then(std::sync::Weak::upgrade)
            .is_none()
    }

    pub(crate) fn compares(&self, key: &str) -> bool {
        let active = ops::comparison::current()
            .is_some_and(|(comparison, _)| ops::comparison::lock(&comparison).compares(key));
        active && (self.reruns() || self.has_replaced(key))
    }

    pub(crate) fn lend_compare(
        &mut self,
        handles: &mut Handles<ObjectEntry>,
        (written, clobbered): (&[u32], &[u32]),
    ) -> Result<(), String> {
        let (comparison, stream) = ops::comparison::current()
            .ok_or_else(|| "a call is compared outside a diagnostic forward".to_owned())?;
        self.saved_planes.clear();
        let written = &self.outputs(handles, written);
        // A clobbered tensor is lent and restored as every written one, and compared as none.
        let results: Vec<bool> = written
            .iter()
            .map(|handle| !clobbered.contains(handle))
            .collect();
        let mut operands = Vec::with_capacity(written.len());
        let mut to_bind: Vec<(usize, u32, Tensor)> = Vec::new();

        for (index, &handle) in written.iter().enumerate() {
            let tensor = self.storage(handles, handle)?;
            if let Some((slots_tensor, ratio)) =
                koid(handles, handle).and_then(|of| self.index_planes.get(&of).cloned())
                && tensor.is_contiguous()
                && let Some(&row_elems) = tensor.dims().last()
                && row_elems > 0
            {
                let total_rows = tensor.elem_count() / row_elems;
                let slots = Self::active_plane_slots(&slots_tensor, ratio, total_rows, &stream)?;
                let pre = Self::gather_plane_rows(&tensor, &slots, row_elems, &stream)?;
                operands.push(ops::operand(&pre).map_err(|error| error.to_string())?);
                self.saved_planes.push(PlaneSnapshot {
                    handle,
                    plane: tensor,
                    slots,
                    row_elems,
                    pre,
                    candidate: None,
                });
                continue;
            }
            operands.push(ops::operand(&tensor).map_err(|error| error.to_string())?);
            to_bind.push((index, handle, tensor));
        }

        let outputs = ops::comparison::lock(&comparison)
            .lend(&operands, &results, &stream)
            .map_err(|error| error.to_string())?;

        for (index, handle, tensor) in to_bind {
            let output = &outputs[index];
            // The shadow output is leased from the comparison's region, which the tensor holds.
            let lease = output.lease().ok_or_else(|| {
                "a shadow output of a comparison carries no lease of its region".to_owned()
            })?;
            let lent = ops::retained(lease, tensor.dims(), tensor.dtype(), tensor.device())
                .map_err(|error| error.to_string())?;
            handles
                .replace_object(handle, ObjectEntry::Payload(Box::new(Slot::Bound(lent))))
                .map_err(|fault| fault.to_string())?;
            self.lent.push((handle, tensor));
        }
        Ok(())
    }

    pub(crate) fn restore_compare(
        &mut self,
        handles: &mut Handles<ObjectEntry>,
        written: &[u32],
    ) -> Result<(), String> {
        let written = &self.outputs(handles, written);
        if !self.saved.is_empty() {
            let stream = ops::comparison::current()
                .map(|(_, stream)| stream)
                .ok_or_else(|| "a comparison lends no stream".to_owned())?;
            for (arena, pages, snapshot) in std::mem::take(&mut self.saved) {
                Self::page_scatter(&arena, &pages, &snapshot, &stream)?;
            }
        }
        if let Some((comparison, stream)) = ops::comparison::current() {
            for snap in &mut self.saved_planes {
                let cand =
                    Self::gather_plane_rows(&snap.plane, &snap.slots, snap.row_elems, &stream)?;
                Self::scatter_plane_rows(
                    &snap.plane,
                    &snap.slots,
                    &snap.pre,
                    snap.row_elems,
                    &stream,
                )?;
                snap.candidate = Some(cand);
            }
            let left = written
                .iter()
                .map(|&handle| {
                    if let Some(cand) = self
                        .saved_planes
                        .iter()
                        .find(|entry| entry.handle == handle)
                        .and_then(|entry| entry.candidate.as_ref())
                    {
                        return ops::operand(cand).map_err(|error| error.to_string());
                    }
                    self.tensor(handles, handle)
                        .and_then(|tensor| ops::operand(tensor).map_err(|error| error.to_string()))
                })
                .collect::<Result<Vec<_>, String>>()?;
            ops::comparison::lock(&comparison)
                .candidate(&left, &stream)
                .map_err(|error| error.to_string())?;
        }
        for (handle, tensor) in std::mem::take(&mut self.lent) {
            debug_assert!(written.contains(&handle));
            handles
                .replace_object(handle, ObjectEntry::Payload(Box::new(Slot::Bound(tensor))))
                .map_err(|fault| fault.to_string())?;
        }
        Ok(())
    }

    /// The call at `key` whose candidate failed with `reason` (its lend, launch or restore): its
    /// reference runs over the real tensors `written`, which the forward goes on with, and the
    /// failure is recorded as the diagnostic forward's refusal
    /// (`ops::comparison::Comparison::refuse`), so the forward ends on every rank with the same
    /// launches and the update is refused at its end rather than by a forward one rank abandoned
    /// before a collective the others entered.
    ///
    /// # Errors
    ///
    /// Outside a diagnostic forward, or when no replaced reference covers `key` or it fails: the
    /// reference is what the forward goes on with.
    pub(crate) fn refuse_call(
        &mut self,
        handles: &mut Handles<ObjectEntry>,
        key: &str,
        arguments: &[Argument],
        reason: &str,
    ) -> Result<(), String> {
        let (comparison, _) = ops::comparison::current()
            .ok_or_else(|| "a call is compared outside a diagnostic forward".to_owned())?;
        self.saved_planes.clear();

        if self.launch_replaced(handles, key, arguments)?.is_none() {
            return Err(format!("no replaced reference kernel covers `{key}`"));
        }
        ops::comparison::lock(&comparison).refuse(key, reason);
        Ok(())
    }

    pub(crate) fn compare_call(
        &mut self,
        handles: &mut Handles<ObjectEntry>,
        key: &str,
        arguments: &[Argument],
        written: &[u32],
    ) -> Result<(), String> {
        self.prepare_compare_call(handles, key, arguments, written)?
            .run()
    }

    /// Runs the replaced reference kernel and captures all comparison operands so the caller can
    /// invoke `ops::comparison::compare` after releasing its own locks and re-entrancy guards.
    pub(crate) fn prepare_compare_call(
        &mut self,
        handles: &mut Handles<ObjectEntry>,
        key: &str,
        arguments: &[Argument],
        written: &[u32],
    ) -> Result<DeferredCompare, String> {
        let (comparison, stream) = ops::comparison::current()
            .ok_or_else(|| "a call is compared outside a diagnostic forward".to_owned())?;
        let written = &self.outputs(handles, written);

        let Some(reference) = self.launch_replaced(handles, key, arguments)? else {
            return Err(format!("no replaced reference kernel covers `{key}`"));
        };
        self.prepare_compare_written(handles, key, reference, written, &(comparison, stream))
    }

    /// Ends the compared call at `key` whose reference the instance ran again under the kept
    /// generation ([`TensorHost::reruns`]): a candidate that failed is recorded as the paired
    /// forward's refusal, and a candidate that ran is compared with what the reference wrote.
    /// A reference that failed fails the call, as a serving step's kernel that fails does.
    pub(crate) fn rerun_call(
        &mut self,
        handles: &mut Handles<ObjectEntry>,
        key: &str,
        written: &[u32],
        sides: (Result<(), String>, Result<(), String>),
    ) -> Result<(), String> {
        if let Some(deferred) = self.prepare_rerun_call(handles, key, written, sides)? {
            deferred.run()?;
        }
        Ok(())
    }

    /// Prepares the comparison operands for a rerun call so `ops::comparison::compare` can run
    /// after releasing the caller's instance lock and re-entrancy guard.
    pub(crate) fn prepare_rerun_call(
        &mut self,
        handles: &mut Handles<ObjectEntry>,
        key: &str,
        written: &[u32],
        (candidate, reference): (Result<(), String>, Result<(), String>),
    ) -> Result<Option<DeferredCompare>, String> {
        let (comparison, stream) = ops::comparison::current()
            .ok_or_else(|| "a call is compared outside a diagnostic forward".to_owned())?;
        reference?;
        if let Err(reason) = candidate {
            self.saved_planes.clear();
            ops::comparison::lock(&comparison).refuse(key, &reason);
            return Ok(None);
        }
        let written = &self.outputs(handles, written);
        self.prepare_compare_written(handles, key, "kept", written, &(comparison, stream))
            .map(Some)
    }

    /// Collects the reference operands and keeps temporary snapshots alive for [`DeferredCompare`].
    fn prepare_compare_written(
        &mut self,
        handles: &mut Handles<ObjectEntry>,
        key: &str,
        reference: &str,
        written: &[u32],
        (comparison, stream): &(Arc<Mutex<ops::Comparison>>, platform::Stream),
    ) -> Result<DeferredCompare, String> {
        let saved_planes = std::mem::take(&mut self.saved_planes);
        let mut ref_snapshots: Vec<Tensor> = Vec::new();
        let mut references = Vec::with_capacity(written.len());
        for &handle in written {
            if let Some(saved) = saved_planes.iter().find(|entry| entry.handle == handle) {
                let snap =
                    Self::gather_plane_rows(&saved.plane, &saved.slots, saved.row_elems, stream)?;
                references.push(ops::operand(&snap).map_err(|error| error.to_string())?);
                ref_snapshots.push(snap);
            } else {
                let tensor = self.tensor(handles, handle)?;
                references.push(ops::operand(tensor).map_err(|error| error.to_string())?);
            }
        }
        Ok(DeferredCompare {
            comparison: Arc::clone(comparison),
            key: key.to_owned(),
            reference: reference.to_owned(),
            references,
            stream: stream.clone(),
            _ref_snapshots: ref_snapshots,
            _saved_planes: saved_planes,
        })
    }
}

/// Prepared operands and snapshots for a post-call `ops::comparison::compare` invocation,
/// executed after releasing `Kernels` locks and re-entrancy tracking.
pub(crate) struct DeferredCompare {
    comparison: Arc<Mutex<ops::Comparison>>,
    key: String,
    reference: String,
    references: Vec<ops::Operand>,
    stream: platform::Stream,
    _ref_snapshots: Vec<Tensor>,
    _saved_planes: Vec<PlaneSnapshot>,
}

impl DeferredCompare {
    pub(crate) fn run(self) -> Result<(), String> {
        let result = ops::comparison::compare(
            &self.comparison,
            &self.key,
            &self.reference,
            &self.references,
            &self.stream,
        )
        .map_err(|error| error.to_string());
        drop(self._ref_snapshots);
        drop(self._saved_planes);
        result
    }
}
