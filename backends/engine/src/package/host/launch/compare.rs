//! Update-comparison snapshot, rerun, and deferral logic for [`TensorHost`].

use std::sync::{Arc, Mutex};

use registry::{Argument, Handles, Koid, ObjectEntry, koid};
use tensor::{DType, Device, Tensor};

use super::super::{Overwritten, Slot, TensorHost, slot_ref};

/// The extents a call states of what it writes ([`TensorHost::module_extents`]), with the handles
/// of the tensors it writes, in the order its arguments state them.
type Stated = (Vec<u32>, Box<dyn ops::Extents>);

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

impl TensorHost {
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

    /// The pages a lent I64 page column names, read on the host as their `u64` byte offsets: each
    /// page once, [`ops::NO_PAGE`] (no page) and any page whose state of `bytes` does not end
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
        let snapshot = ops::empty((pages.len(), elements), arena.dtype())
            .map_err(|error| error.to_string())?;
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

    /// The rows of an index-key plane of `total_rows` rows the step's tokens write: each token's
    /// cache slot of `slots` (`[tokens]` i64, read to the host on `stream`) over the plane's
    /// `ratio` positions a row, each row once, a slot that names none (`< 0`) or no row of the
    /// plane left out.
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

    /// Snapshots every overwritten-context page the kernel may write while a diagnostic forward
    /// is comparing generations, so [`Self::restore_compare`] restores them before the reference
    /// side runs.
    pub(super) fn save_overwritten_field(
        &mut self,
        handles: &Handles<ObjectEntry>,
        present: u32,
        name: &str,
        dtype: DType,
        (pages, kept, token_pages, arena): (&Tensor, &Tensor, Option<&Tensor>, &Tensor),
    ) -> Result<(), String> {
        let identity = koid(handles, present);
        let elements = Self::state_elements(&self.overwritten, (present, identity), name)?;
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
        let launched =
            replaced.launch_reference(key, arguments, handles, &mut self.launched, &step);
        keep.0 = false;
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

    /// Lends the candidate of a compared call what it writes in place of the tensors at
    /// `written` (`ops::Comparison::lend`): a tensor the call writes whole is bound to a shadow
    /// output carved from the comparison's region, which the candidate writes instead; a tensor
    /// the call writes part of stays bound, and the comparison keeps its parts. The parts of a
    /// tensor are the spans `parts` states for its handle, which the call's arguments name
    /// (`ops::Extents`), or, for an index-key plane, the rows the step's tokens address. A
    /// clobbered tensor is lent and restored as every written one, and compared as none.
    ///
    /// # Errors
    ///
    /// Outside a diagnostic forward, or what reading the plane's slots or the comparison's lend
    /// fails with.
    pub(crate) fn lend_compare(
        &mut self,
        handles: &mut Handles<ObjectEntry>,
        (written, clobbered): (&[u32], &[u32]),
        parts: &[(u32, Vec<ops::Span>)],
    ) -> Result<(), String> {
        let (comparison, stream) = ops::comparison::current()
            .ok_or_else(|| "a call is compared outside a diagnostic forward".to_owned())?;
        let written = &self.outputs(handles, written);
        let results: Vec<bool> = written
            .iter()
            .map(|handle| !clobbered.contains(handle))
            .collect();
        let mut operands = Vec::with_capacity(written.len());
        let mut spans = Vec::with_capacity(written.len());
        let mut to_bind: Vec<(usize, u32, Tensor)> = Vec::new();

        for (index, &handle) in written.iter().enumerate() {
            let tensor = self.storage(handles, handle)?;
            let stated = parts
                .iter()
                .find(|(part, _)| *part == handle)
                .map(|(_, spans)| spans.clone());
            let held = match stated {
                Some(spans) => Some(spans),
                None => self.plane_spans(handles, handle, &tensor, &stream)?,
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
        self.comparing = true;
        Ok(())
    }

    /// The spans a compared call writes of each tensor at `written`, the handles of its written
    /// tensors in the order its arguments state them, as `extents` names them from the arguments'
    /// values (`ops::comparison::spans`); none for a call that states no extents.
    ///
    /// # Errors
    ///
    /// Outside a diagnostic forward, what reading the arguments' values fails with, or extents
    /// of another count of tensors than `written`.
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

    /// What a module's own call at `key` over `arguments` writes of its tensors, when it calls an
    /// operator of the base whose call writes part of them (`ops::kernel::module_extents`): the
    /// call's extents, with the handles of the tensors it writes in the order its arguments
    /// state them; `None` for a call of any other operator, which may write every element.
    ///
    /// # Errors
    ///
    /// A tensor of the call no kernel wrote yet, or arguments of another list than the
    /// operator's.
    fn module_extents(
        &self,
        handles: &Handles<ObjectEntry>,
        key: &str,
        arguments: &[Argument],
    ) -> Result<Option<Stated>, String> {
        let Some(extents) = ops::kernel::module_extents(key) else {
            return Ok(None);
        };

        // The call's tensors as the operands the base's operator takes, in argument order.
        let operand = |handle: u32| {
            self.tensor(handles, handle)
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

    /// Lends the candidate of a module's own compared call at `key` over `arguments` what it
    /// writes in place of the tensors at `written` ([`Self::lend_compare`]): a call of an
    /// operator of the base that writes part of its tensors is compared on the parts its
    /// arguments name ([`Self::module_extents`]), every other call on its whole tensors.
    ///
    /// # Errors
    ///
    /// What stating the call's parts or the lend fails with.
    pub(crate) fn lend_module(
        &mut self,
        handles: &mut Handles<ObjectEntry>,
        (key, arguments): (&str, &[Argument]),
        (written, clobbered): (&[u32], &[u32]),
    ) -> Result<(), String> {
        let parts = match self.module_extents(handles, key, arguments)? {
            Some((tensors, extents)) => Self::parts(&tensors, Some(&*extents))?,
            None => Vec::new(),
        };
        self.lend_compare(handles, (written, clobbered), &parts)
    }

    /// What a comparison of the call at `key` over `arguments`, which writes the tensors at
    /// `written`, carves from the comparison's region (`ops::comparison::bytes`), from their
    /// shapes alone, which a profile's meta forward states as a device's does: each tensor lent
    /// whole, but a tensor the call writes part of, of which the comparison keeps at most the
    /// bound its arguments state ([`Self::module_extents`]), and an index-key plane, of which it
    /// keeps at most one row a token of the step ([`Self::plane_spans`]). The present halves of
    /// the step's contexts are not lent, and take none.
    pub(crate) fn shadow_bytes(
        &self,
        handles: &Handles<ObjectEntry>,
        (key, arguments): (&str, &[Argument]),
        written: &[u32],
    ) -> u64 {
        // A call whose arguments the base's operator does not take is lent whole, as its
        // comparison refuses it before carving anything.
        let bounds: Vec<(u32, u64)> = match self.module_extents(handles, key, arguments) {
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
        for handle in self.outputs(handles, written) {
            let (elements, dtype, bound) = match slot_ref(handles, handle) {
                Some(Slot::Declared { shape, dtype }) => (shape.iter().product(), *dtype, None),
                _ => match self.tensor(handles, handle) {
                    Ok(tensor) => (
                        tensor.elem_count(),
                        tensor.dtype(),
                        stated(handle).or_else(|| self.plane_bound(handles, handle, tensor)),
                    ),
                    Err(_) => continue,
                },
            };
            // A tensor of elements of no whole-byte size is never lent.
            if let Some(width) = ops::abi::bytes(dtype) {
                lent.push((elements as u64 * width, bound));
            }
        }
        ops::comparison::bytes(lent)
    }

    /// The most bytes a comparison keeps of the index-key plane at `handle`: one row of `plane`
    /// a token of the step; `None` for a tensor that is no index-key plane, or one not
    /// contiguous, which is lent whole.
    fn plane_bound(
        &self,
        handles: &Handles<ObjectEntry>,
        handle: u32,
        plane: &Tensor,
    ) -> Option<u64> {
        let (slots, _) = koid(handles, handle).and_then(|of| self.index_planes.get(&of))?;
        let row_elems = *plane.dims().last()?;
        let width = ops::abi::bytes(plane.dtype())?;
        (plane.is_contiguous() && row_elems > 0)
            .then(|| slots.elem_count() as u64 * row_elems as u64 * width)
    }

    /// The rows of the index-key plane at `handle` the step's tokens write, as spans of `plane`
    /// (one row each, the plane's last axis wide); `None` for a tensor that is no index-key
    /// plane, or one not contiguous, whose writes are not known by row.
    fn plane_spans(
        &self,
        handles: &Handles<ObjectEntry>,
        handle: u32,
        plane: &Tensor,
        stream: &platform::Stream,
    ) -> Result<Option<Vec<ops::Span>>, String> {
        let Some((slots, ratio)) =
            koid(handles, handle).and_then(|of| self.index_planes.get(&of).cloned())
        else {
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
        let rows = Self::active_plane_slots(&slots, ratio, plane.elem_count() / row_elems, stream)?;
        let spans = rows.into_iter().map(|row| ops::Span {
            at: row as u64 * row_bytes,
            bytes: row_bytes,
        });
        Ok(Some(ops::Span::merged(spans.collect())))
    }

    /// Ends the candidate of a compared call: the tensors at `written` as the candidate left
    /// them are taken as its outputs (`ops::Comparison::candidate`), which writes the kept parts
    /// of a tensor written in part back, and every tensor bound to a shadow output is bound
    /// again, so the reference runs over the tensors the call found.
    ///
    /// # Errors
    ///
    /// What the comparison's copies or a rebinding fail with.
    pub(crate) fn restore_compare(
        &mut self,
        handles: &mut Handles<ObjectEntry>,
        written: &[u32],
    ) -> Result<(), String> {
        self.comparing = false;
        let written = &self.outputs(handles, written);
        let mut first_error: Option<String> = None;
        let mut record_err = |outcome: Result<(), String>| {
            if let Err(error) = outcome
                && first_error.is_none()
            {
                first_error = Some(error);
            }
        };

        if !self.saved.is_empty() {
            let saved = std::mem::take(&mut self.saved);
            match ops::comparison::current() {
                Some((_, stream)) => {
                    for (arena, pages, snapshot) in saved {
                        record_err(Self::page_scatter(&arena, &pages, &snapshot, &stream));
                    }
                }
                None => record_err(Err("a comparison lends no stream".to_owned())),
            }
        }
        if let Some((comparison, stream)) = ops::comparison::current() {
            let left = written
                .iter()
                .map(|&handle| {
                    self.tensor(handles, handle)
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
        for (handle, tensor) in std::mem::take(&mut self.lent) {
            debug_assert!(written.contains(&handle));
            record_err(
                handles
                    .replace_object(handle, ObjectEntry::Payload(Box::new(Slot::Bound(tensor))))
                    .map(drop)
                    .map_err(|fault| fault.to_string()),
            );
        }
        match first_error {
            Some(error) => Err(error),
            None => Ok(()),
        }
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
            ops::comparison::lock(&comparison).refuse(key, &reason);
            return Ok(None);
        }
        let written = &self.outputs(handles, written);
        self.prepare_compare_written(handles, key, "kept", written, &(comparison, stream))
            .map(Some)
    }

    /// Collects the reference operands, the tensors at `written` as the reference left them, for
    /// [`DeferredCompare`].
    fn prepare_compare_written(
        &mut self,
        handles: &mut Handles<ObjectEntry>,
        key: &str,
        reference: &str,
        written: &[u32],
        (comparison, stream): &(Arc<Mutex<ops::Comparison>>, platform::Stream),
    ) -> Result<DeferredCompare, String> {
        let references = written
            .iter()
            .map(|&handle| {
                self.tensor(handles, handle)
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
