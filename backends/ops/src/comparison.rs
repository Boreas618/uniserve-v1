//! The comparison of an update's two sides on the same inputs: shadow.
//!
//! When the engine's resident shadow sandbox refuses a generation whose probe steps' logits left
//! the update's tolerance, it runs the step that differed most again as a forward of the
//! candidate side (a diagnostic forward), and each call of a function the update changed is
//! computed by both sides: the candidate first, the prepared side's kernel, writing shadow
//! outputs in place of the tensors the call writes, each holding its tensor's bytes before the
//! call; and then the reference, the kernel the serving side computes the call with, writing
//! the tensors themselves, which the forward goes on with. The difference of one function
//! therefore never accumulates through the next, and every call's pair is compared as soon as both
//! sides ran it.
//!
//! A [`Comparison`] owns one region of the sandbox's scratch memory the shadow outputs of a call
//! and their differences are carved from, so they never touch the model's memory or the graph
//! pool, and the page-locked memory a call's differences are copied to. The region holds one
//! call's outputs at a time: a call is compared before the next compared call carves the region
//! again, and a call made inside a compared call is computed by its own side alone. A profile run
//! states what one call's outputs take ([`bytes`]), which sizes the region.
//!
//! Each pair is measured on the device by the `difference` operator
//! (`hlse::primitives::Difference`), a call of the base's that resolves in the packages the
//! serving side computes with, under the kept generation's modules: the judge of an update is the
//! side already serving. Only two numbers a pair cross to the host, and the host reads them once
//! per diagnostic forward: each call's differences stay in an area of the region of their own until
//! the forward ends ([`Comparison::finish`]), so the thread that launches the forward never waits
//! for the device between its calls.
//!
//! Execution installs the comparison on the context of a diagnostic forward
//! ([`crate::Context::set_comparison`]); whoever calls a function it names lends the candidate the
//! shadow outputs ([`Comparison::lend`]) and, once the reference ran, compares them with what the
//! reference wrote ([`compare`]).

use std::collections::BTreeSet;
use std::sync::{Arc, Mutex, PoisonError};

use platform::{Lease, PinnedBuffer, Stream};
use tensor::DType;

use crate::allocator::ALIGNMENT;
use crate::kernel::Packages;
use crate::{Error, Result, context};
use crate::{Extents, Operand, Span};

/// The bytes one pair's difference takes: two FP32 numbers, the largest difference and the
/// reference's largest magnitude (`difference`).
const DIFFERENCE_BYTES: u64 = 8;

/// The pairs whose differences a comparison's region holds at its start until they are read.
const PENDING_PAIRS: u64 = 4096;

/// The bytes at the start of a comparison's region its pending differences take
/// ([`PENDING_PAIRS`]); a call's shadow outputs are carved after them.
pub(crate) const DIFFERENCES_AREA: u64 = DIFFERENCE_BYTES * PENDING_PAIRS;

/// Whole-byte extent of `real` for shadow output allocation.
pub(crate) fn whole_bytes(real: &Operand) -> Result<u64> {
    let width = crate::abi::bytes(real.dtype).ok_or_else(|| {
        Error::Shape(format!(
            "{} elements have no whole-byte size; a shadow output cannot address them",
            crate::abi::name(real.dtype)
        ))
    })?;
    real.numel()
        .checked_mul(width)
        .ok_or_else(|| Error::Shape("shadow output byte length overflows u64".to_owned()))
}

/// The bytes a comparison's region takes for one call that writes `written`, each tensor's bytes
/// and the bound of what the call writes of it: the differences area its pending differences
/// take (`PENDING_PAIRS`), then the shadow outputs of the tensors, each from an [`ALIGNMENT`]
/// boundary: what a profile run records of every call, which sizes the region. A tensor the call
/// writes whole (no bound) takes its bytes once, the shadow output its candidate writes; a tensor
/// the call writes part of, at most the bytes its bound states ([`crate::Extents::bounds`]),
/// takes that bound twice, the parts it kept before the call (and the reference's after it) and
/// the candidate's ([`Comparison::lend`]). A tensor of elements of no whole-byte size is never
/// lent, and its caller states none.
pub fn bytes(written: impl IntoIterator<Item = (u64, Option<u64>)>) -> u64 {
    let areas = written.into_iter().flat_map(|(whole, bound)| match bound {
        None => [Some(whole), None],
        Some(bound) => [Some(whole.min(bound)); 2],
    });
    let areas = areas.flatten();
    let (end, areas) = areas.fold((0_u64, 0_u64), |(end, areas), bytes| {
        (end.next_multiple_of(ALIGNMENT) + bytes, areas + 1)
    });
    match areas {
        0 => 0,
        _ => DIFFERENCES_AREA + end,
    }
}

/// The page-locked bytes the comparison of a call carves at once from the staging reserved for
/// its diagnostic forward, where `read` is the most bytes of one operand its spans read back
/// ([`spans`], each read carved apart and returned before the next): that read, or the read of
/// the pending differences ([`Comparison::finish`] and a full differences area), which holds at
/// most the differences area. The two are carved one after the other, each returned before the
/// next, and each carve takes whole [`ALIGNMENT`] units of the reservation.
pub fn readback_bytes(read: u64) -> u64 {
    read.max(DIFFERENCES_AREA)
        .checked_next_multiple_of(ALIGNMENT)
        .unwrap_or(u64::MAX)
}

/// The most bytes of one operand `extents`' spans read back ([`spans`]), each in whole
/// [`ALIGNMENT`] units: measured by the spans themselves over operands of zeros, which a
/// profile run makes of a call's meta arguments, since the operands a call's spans read and
/// their sizes follow from its arguments' shapes alone. Zero when the spans read none, or refuse
/// the zeros before they read every operand they would read: such a call is refused alike when
/// its diagnostic forward reads its spans.
pub fn spans_read_bytes(extents: &dyn Extents) -> u64 {
    let mut most = 0_u64;
    let _ = extents.spans(&mut |operand: &Operand| {
        let bytes = operand.byte_len()?;
        most = most.max(bytes.next_multiple_of(ALIGNMENT));
        Ok(vec![0_u8; usize::try_from(bytes).unwrap_or(0)])
    });
    most
}

/// What a diagnostic forward compared: its compared calls, the largest difference among them,
/// and the function whose call differed most (`NaN` and that function when a call's output was
/// not finite).
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Compared {
    pub calls: usize,
    pub largest: f32,
    pub worst: Option<String>,
}

/// Per-forward comparison state shared across every compared call in one diagnostic forward.
///
/// Refusals are deferred until [`Tally::finish`] so every rank in a tensor-parallel group
/// finishes all collectives on the reference tensors before rejecting an update.
#[derive(Default)]
struct Tally {
    /// The paths of the functions the update changed: a call at a path or below one is compared.
    changed: Vec<String>,
    /// Operator keys skipped for the remainder of this diagnostic forward because the replaced
    /// generation's kernel rejected the candidate's argument signature before launching any work.
    skipped: BTreeSet<String>,
    /// Whether a call is being compared: between its [`Comparison::lend`] and its
    /// [`Comparison::compare`].
    comparing: bool,
    /// The calls the diagnostic forward in progress compared, the largest difference among
    /// them, and the function of the call that differed most.
    calls: usize,
    largest: f32,
    worst: Option<String>,
    /// First fatal comparison refusal (non-finite output, mismatch, or candidate failure) observed
    /// during the diagnostic forward in progress. Numeric tolerances are judged by the caller over
    /// the reported `largest` difference.
    refusal: Option<Error>,
}

impl Tally {
    fn begin(&mut self, changed: Vec<String>) {
        self.changed = changed;
        self.skipped.clear();
        self.comparing = false;
        self.calls = 0;
        self.largest = 0.0;
        self.worst = None;
        self.refusal = None;
    }

    fn compares(&self, key: &str) -> bool {
        !self.comparing
            && !self.skipped.contains(key)
            && self.changed.iter().any(|path| {
                key == path
                    || key
                        .strip_prefix(path.as_str())
                        .is_some_and(|below| below.starts_with('/'))
            })
    }

    fn record_refusal(&mut self, error: Error) {
        if self.refusal.is_none() {
            self.refusal = Some(error);
        }
    }

    fn record_result(
        &mut self,
        key: &str,
        reference: &str,
        tensors: usize,
        elements: u64,
        difference: f32,
    ) {
        tracing::info!(
            function = key,
            reference,
            tensors,
            elements,
            difference,
            "a changed function was computed by both sides on the same inputs"
        );
        self.calls += 1;
        // The first call not finite stays the worst; otherwise the largest difference does.
        let worse = difference.is_nan() || difference > self.largest || self.worst.is_none();
        if !self.largest.is_nan() && worse {
            self.largest = difference;
            self.worst = Some(key.to_owned());
        }

        // Non-finite outputs remain a fatal hardware/numerical fault in the base; finite relative
        // differences are returned to the caller, the shadow sandbox, which judges them.
        if difference.is_nan() {
            tracing::warn!(
                function = key,
                reference,
                difference,
                "a changed function produced non-finite output; deferring refusal until end of forward"
            );
            self.record_refusal(refused(format!(
                "`{key}` produced a non-finite output when compared against `{reference}`"
            )));
        }
    }

    fn compared(&self) -> Compared {
        Compared {
            calls: self.calls,
            largest: self.largest,
            worst: self.worst.clone(),
        }
    }

    fn enter_call(&mut self) {
        self.comparing = true;
    }

    fn exit_call(&mut self) {
        self.comparing = false;
    }

    fn write_debug_fields(&self, debug: &mut std::fmt::DebugStruct<'_, '_>) {
        debug
            .field("changed", &self.changed)
            .field("calls", &self.calls)
            .field("largest", &self.largest);
    }

    fn finish(&mut self) -> Result<Compared> {
        if let Some(error) = self.refusal.take() {
            return Err(error);
        }
        Ok(self.compared())
    }
}

/// The comparison of a runner's diagnostic forwards: the region a compared call's shadow outputs
/// are carved from, and the functions, the tolerance and the results of the diagnostic forward in
/// progress.
pub struct Comparison {
    /// The lease of the region's memory, of the sandbox rank's scratch pool: every shadow output
    /// and differences view lent from it carries it.
    region: Lease,
    /// The first byte of the region not carved for the call in progress.
    cursor: u64,
    /// Each tensor the call in progress writes, as it was lent to the candidate, in the call's
    /// order.
    outputs: Vec<Shadow>,
    /// The compared calls whose differences are written to the region's differences area and
    /// not read yet, in the forward's order, and the pairs they take there.
    pending: Vec<Pending>,
    pending_pairs: u64,
    /// Per-forward comparison state and deferred refusal.
    tally: Tally,
    /// The generation the references of the diagnostic forward compute under, the serving one, and,
    /// while a reference computes ([`keep`]), the generation the forward computes under, which
    /// it returns to.
    kept: Option<Arc<crate::Generation>>,
    paired: Option<Arc<crate::Generation>>,
    /// The packages the serving side computes with, whose `difference` kernel measures every
    /// pair of the diagnostic forward in progress.
    judge: Option<Arc<dyn Packages>>,
}

impl Comparison {
    /// A comparison over `region`, device memory of the sandbox rank's scratch pool sized by the
    /// most one call of the runner's forwards writes ([`bytes`]), comparing nothing until a
    /// diagnostic forward begins ([`Comparison::begin`]).
    pub fn new(region: Lease) -> Self {
        Self {
            region,
            cursor: 0,
            outputs: Vec::new(),
            pending: Vec::new(),
            pending_pairs: 0,
            tally: Tally::default(),
            kept: None,
            paired: None,
            judge: None,
        }
    }

    /// The number of bytes the region holds.
    pub fn capacity(&self) -> u64 {
        self.region.bytes()
    }

    /// Begins a diagnostic forward that compares every call at the paths `changed` or below them,
    /// each call's reference computing under `kept`, the generation the paired one would replace
    /// ([`keep`]), and each pair measured by the `difference` kernel of `judge`, the packages the
    /// serving side computes with ([`compare`]).
    pub fn begin(
        &mut self,
        changed: Vec<String>,
        kept: Arc<crate::Generation>,
        judge: Arc<dyn Packages>,
    ) {
        self.tally.begin(changed);
        self.pending.clear();
        self.pending_pairs = 0;
        self.kept = Some(kept);
        self.paired = None;
        self.judge = Some(judge);
    }

    /// The calls the diagnostic forward compared since it began, the largest difference among
    /// them and the function that differed most.
    pub fn compared(&self) -> Compared {
        self.tally.compared()
    }

    /// Completes the diagnostic forward, whose launches `stream` ran, and returns its count and
    /// largest difference, or the first comparison refusal recorded on this rank during the
    /// forward. The differences still pending are read first, with one copy and one wait for
    /// `stream`, and each of their calls is logged and recorded.
    ///
    /// # Errors
    ///
    /// The first refusal recorded by [`Comparison::candidate`] or [`compare`] during
    /// this diagnostic forward, or a copy or wait the driver refuses.
    pub fn finish(&mut self, stream: &Stream) -> Result<Compared> {
        if let Err(error) = self.read_pending(stream) {
            self.tally.record_refusal(error);
        }
        self.tally.finish()
    }

    /// Whether the call at `key` is computed by both sides: a call of a changed function, and not
    /// one made inside a call being compared, which its own side computes alone.
    pub fn compares(&self, key: &str) -> bool {
        self.tally.compares(key)
    }

    /// What the candidate of a call of a compared function writes in place of `written`, the
    /// tensors the call writes, each holding its tensor's bytes once `stream` reaches the copies,
    /// so a tensor the call updates in place is read alike by both sides.
    ///
    /// A tensor the call writes whole is lent as a shadow output carved from the region, which
    /// the candidate writes instead of it. A tensor the call writes part of, the `spans` of
    /// [`Extents::spans`] given for it, is lent as itself: its spans are kept in an area of the
    /// region before the candidate writes them in place, and [`Comparison::candidate`] gathers
    /// what the candidate wrote there into a second area and writes the kept spans back, so the
    /// reference finds the tensor as the call found it. Only the spans are copied and compared,
    /// whatever the tensor's size.
    ///
    /// `results` states, for each tensor, whether it is part of the call's result: a tensor the
    /// call may overwrite as scratch is shadowed alike, so the reference reads it as the call
    /// found it, and compared as none.
    ///
    /// # Errors
    ///
    /// [`Error::Shadow`] when the region cannot hold the outputs, a tensor of elements of no
    /// whole-byte size, spans outside their tensor's memory or of no whole elements, or a copy
    /// the driver refuses.
    pub fn lend(
        &mut self,
        written: &[Operand],
        spans: &[Option<Vec<Span>>],
        results: &[bool],
        stream: &Stream,
    ) -> Result<Vec<Operand>> {
        // The shadow outputs lie after the pending differences' area.
        self.cursor = DIFFERENCES_AREA;
        self.outputs.clear();

        let mut copies = Vec::with_capacity(written.len());
        for (index, real) in written.iter().enumerate() {
            let result = results.get(index).copied().unwrap_or(true);
            let shadow = match spans.get(index).cloned().flatten() {
                None => {
                    let (start, bytes) = self.carve(whole_bytes(real)?)?;
                    let shadow = self.region.slice(start, bytes)?;
                    copies.push((shadow.clone(), real.clone(), bytes));
                    Shadow {
                        real: real.clone(),
                        output: real.at(&shadow)?,
                        result,
                        parts: None,
                    }
                }
                Some(spans) => {
                    let parts = self.parts(real, spans)?;
                    // The spans as the tensor holds them before the call, behind every launch
                    // before on `stream`.
                    part_copies(real, &parts.spans, &parts.kept, true, stream)?;
                    Shadow {
                        real: real.clone(),
                        output: real.clone(),
                        result,
                        parts: Some(parts),
                    }
                }
            };
            self.outputs.push(shadow);
        }
        // Each copy's leases return behind a point on the stream once it is dropped here: a
        // diagnostic forward copies a handful of outputs a call.
        for (output, real, bytes) in copies {
            drop(platform::copy(&output, &span(&real, bytes)?, stream)?);
        }

        self.tally.enter_call();
        Ok(self
            .outputs
            .iter()
            .map(|shadow| shadow.output.clone())
            .collect())
    }

    /// Takes `written`, the tensors the candidate left at the call's written handles once it ran
    /// on `stream`, in the order [`Comparison::lend`] was given them, as the candidate's outputs:
    /// a kernel that binds a tensor of its own to a handle rather than writing the shadow output
    /// lent there (a kernel of the base computes its outputs as new tensors) has that tensor's
    /// bytes copied into the shadow output, so the comparison reads what the candidate computed.
    /// The spans of a tensor the call writes part of are gathered from where the candidate wrote
    /// them, and the spans kept before the call are written back in their place.
    ///
    /// # Errors
    ///
    /// A copy the driver refuses. Mismatched tensor count, layout, size, or dtype, and a tensor
    /// written in part that the candidate did not write in place, are recorded as a deferred
    /// refusal surfaced by [`Comparison::finish`].
    pub fn candidate(&mut self, written: &[Operand], stream: &Stream) -> Result<()> {
        // A call whose lend did not complete lent the candidate nothing, and its failure is the
        // refusal (`Comparison::refuse`).
        if !self.tally.comparing {
            return Ok(());
        }
        if written.len() != self.outputs.len() {
            let reason = format!(
                "the candidate left {} tensors where it was lent {}",
                written.len(),
                self.outputs.len()
            );
            tracing::warn!(%reason, "a diagnostic forward's candidate output count mismatched; deferring refusal");
            self.tally.record_refusal(refused(reason));
            return Ok(());
        }
        for (left, shadow) in written.iter().zip(&self.outputs) {
            if let Some(parts) = &shadow.parts {
                if left.address() != shadow.real.address() {
                    let reason = "the candidate of a call that writes part of a tensor bound a \
                         tensor of its own in its place"
                        .to_owned();
                    tracing::warn!(%reason, "a diagnostic forward's candidate output mismatched; deferring refusal");
                    self.tally.record_refusal(refused(reason));
                    return Ok(());
                }
                // What the candidate wrote, and then the tensor as the call found it, in stream
                // order: the gather reads the spans before the second batch writes them.
                part_copies(left, &parts.spans, &parts.candidate, true, stream)?;
                part_copies(left, &parts.spans, &parts.kept, false, stream)?;
                continue;
            }
            let output = &shadow.output;
            if left.address() == output.address() {
                continue;
            }
            let bytes = output.byte_len()?;
            if !left.is_row_major() || left.byte_len()? != bytes || left.dtype != output.dtype {
                let reason = "the candidate's output is not row-major, or differs from its shadow \
                     output in size or element type"
                    .to_owned();
                tracing::warn!(%reason, "a diagnostic forward's candidate output mismatched; deferring refusal");
                self.tally.record_refusal(refused(reason));
                return Ok(());
            }
            drop(platform::copy(
                &span(output, bytes)?,
                &span(left, bytes)?,
                stream,
            )?);
        }
        Ok(())
    }

    /// Records that the candidate of the call at `key` failed with `reason` before it produced
    /// outputs to compare (its lend, its launch, or the restore of the tensors lent to it): the
    /// update is refused at [`Comparison::finish`], as a call beyond the tolerance is. The caller
    /// runs the call's reference all the same, which writes the tensors the forward goes on with,
    /// so every rank of a tensor-parallel group launches the same collectives whichever ranks'
    /// candidates failed, and the step a diagnostic forward shadows is untouched by the failure.
    pub fn refuse(&mut self, key: &str, reason: &str) {
        self.tally.exit_call();
        tracing::warn!(
            function = key,
            %reason,
            "a changed function's candidate failed; deferring refusal until end of forward"
        );
        self.tally.record_refusal(refused(format!(
            "the candidate of `{key}` failed: {reason}"
        )));
    }

    /// Commits the candidate's already-computed shadow outputs back into the real written tensors
    /// and skips per-operator comparison of `key` for the remainder of this diagnostic forward.
    ///
    /// Used when the replaced (kept) generation's kernel at `key` rejects the candidate's argument
    /// list before launching any GPU work (for example, when a model-internal operator changed its
    /// argument arity or ABI between generations). Restoring the candidate's valid outputs keeps
    /// downstream layers numerically intact so every other changed operator on the step is still
    /// measured and reported cleanly instead of aborting the diagnostic forward.
    ///
    /// # Errors
    ///
    /// A copy the driver refuses, or a whole-written shadow output with no whole-byte size.
    pub fn accept_candidate_and_skip(
        &mut self,
        key: &str,
        reason: &str,
        stream: &Stream,
    ) -> Result<()> {
        if self.tally.comparing {
            for shadow in &self.outputs {
                if let Some(parts) = &shadow.parts {
                    part_copies(&shadow.real, &parts.spans, &parts.candidate, false, stream)?;
                } else {
                    let bytes = shadow.output.byte_len()?;
                    drop(platform::copy(
                        &span(&shadow.real, bytes)?,
                        &span(&shadow.output, bytes)?,
                        stream,
                    )?);
                }
            }
            self.outputs.clear();
            self.cursor = DIFFERENCES_AREA;
            self.tally.exit_call();
        }
        self.tally.skipped.insert(key.to_owned());
        tracing::info!(
            function = key,
            %reason,
            "skipping per-operator shadow comparison for changed-signature operator; restoring candidate outputs"
        );
        Ok(())
    }

    /// Where in the region an area of `bytes` lies, from an [`ALIGNMENT`] boundary, and its
    /// bytes.
    fn carve(&mut self, bytes: u64) -> Result<(u64, u64)> {
        let start = self.cursor.next_multiple_of(ALIGNMENT);
        let end = start.saturating_add(bytes);
        if end > self.capacity() {
            return Err(Error::Shadow {
                needed: end - self.cursor,
                available: self.capacity().saturating_sub(self.cursor),
            });
        }
        self.cursor = end;
        Ok((start, bytes))
    }

    /// The two areas of the region the `spans` of `real` are kept and gathered in, each the
    /// spans' elements one after another, of `real`'s element type.
    fn parts(&mut self, real: &Operand, spans: Vec<Span>) -> Result<Parts> {
        let width = crate::abi::bytes(real.dtype).ok_or_else(|| {
            Error::Shape(format!(
                "{} elements have no whole-byte size; a comparison cannot gather them",
                crate::abi::name(real.dtype)
            ))
        })?;
        let bytes = spans.iter().map(|span| span.bytes).sum::<u64>();
        if spans
            .iter()
            .any(|span| span.at % width != 0 || span.bytes % width != 0)
        {
            return Err(refused(format!(
                "a call states spans of no whole {} elements",
                crate::abi::name(real.dtype)
            )));
        }
        let mut area = || -> Result<Operand> {
            let (start, bytes) = self.carve(bytes)?;
            Operand::leased(
                &self.region.slice(start, bytes)?,
                real.dtype,
                &[bytes / width],
            )
        };
        let (kept, candidate) = (area()?, area()?);
        Ok(Parts {
            spans,
            kept,
            candidate,
        })
    }

    /// The pairs of the call in progress, each a tensor the reference left in place of a lent
    /// one and the shadow output the candidate wrote, with the region's `[pairs, 2]` FP32 the
    /// differences are written to, the generation they compute under and the packages that
    /// compute them; `Ok(None)` after recording the call's refusal when `written` is not one
    /// tensor for each lent one.
    fn measured(
        &mut self,
        key: &str,
        written: &[Operand],
        stream: &Stream,
    ) -> Result<Option<Measured>> {
        if written.len() != self.outputs.len() {
            let reason = format!(
                "`{key}` wrote {} tensors where its candidate was lent {}",
                written.len(),
                self.outputs.len()
            );
            tracing::warn!(function = key, %reason, "a paired call wrote a mismatched tensor count; deferring refusal");
            self.tally.exit_call();
            self.tally.record_refusal(refused(reason));
            return Ok(None);
        }
        // The spans of a tensor written in part as the reference wrote them, into the area that
        // held them before the call, which the candidate's restore no longer needs.
        for (reference, shadow) in written.iter().zip(&self.outputs) {
            if let Some(parts) = shadow.parts.as_ref().filter(|_| shadow.result) {
                part_copies(reference, &parts.spans, &parts.kept, true, stream)?;
            }
        }
        let pairs = result_pairs(written, &self.outputs);

        // The call's differences follow those still pending in the differences area; an area
        // too full for them is read first. A call of more pairs than the area holds is refused.
        let count = pairs.len() as u64;
        if count > PENDING_PAIRS || DIFFERENCES_AREA > self.capacity() {
            return Err(Error::Shadow {
                needed: DIFFERENCE_BYTES * count,
                available: DIFFERENCES_AREA.min(self.capacity()),
            });
        }
        if self.pending_pairs + count > PENDING_PAIRS
            && let Err(error) = self.read_pending(stream)
        {
            // Defer refusal until `Comparison::finish` so peer TP ranks complete every collective
            // before aborting the diagnostic forward.
            self.tally.exit_call();
            self.tally.record_refusal(error);
            return Ok(None);
        }
        let first = self.pending_pairs;
        let differences = self
            .region
            .slice(DIFFERENCE_BYTES * first, DIFFERENCE_BYTES * count)?;

        let (Some(kept), Some(judge)) = (self.kept.clone(), self.judge.clone()) else {
            return Err(Error::NoContext {
                operation: "a comparison of a diagnostic forward that began with no serving side",
            });
        };
        Ok(Some(Measured {
            pairs,
            first,
            differences,
            kept,
            judge,
        }))
    }

    /// Reads the differences of every pending call, which the `difference` launches before on
    /// `stream` wrote to the region's differences area: one copy of the area to page-locked
    /// memory and one wait for that copy, which runs right behind them. Each call is then logged
    /// and recorded with the largest `max |candidate − reference| / max |reference|` among its
    /// pairs, NaN when a pair disagrees by NaN, and the area is empty again.
    ///
    /// # Errors
    ///
    /// No room in the page-locked staging reserved for the comparison
    /// ([`platform::PinnedBuffer::carve`]), or a copy or wait the driver refuses; the pending
    /// calls are then dropped unrecorded.
    fn read_pending(&mut self, stream: &Stream) -> Result<()> {
        let bytes = (DIFFERENCE_BYTES * self.pending_pairs) as usize;
        if bytes == 0 {
            self.pending.clear();
            return Ok(());
        }
        // A diagnostic forward runs on a thread that launches steps: it carves exactly the
        // pending differences from the staging reserved for the comparison, allocates none, and
        // returns the span to the reservation once it read them (the carve's drop calls no
        // driver), so a read holds at most the differences area ([`readback_bytes`]).
        let host = Arc::new(PinnedBuffer::carve(stream.device(), bytes)?);
        // The source is the region's differences area, which the launches before this copy on
        // the same stream wrote; the copy is waited for before the buffer is read.
        let length = bytes as u64;
        platform::copy(
            &host.lease().slice(0, length)?,
            &self.region.slice(0, length)?,
            stream,
        )?
        .wait()?;

        // Drain `pending` only once the device-to-host copy has succeeded.
        let pending = std::mem::take(&mut self.pending);
        self.pending_pairs = 0;

        // SAFETY: the buffer is this comparison's own page-locked memory, read once the copy
        // into it completed.
        let host = unsafe { host.as_slice() };
        let read = host[..bytes].as_chunks::<8>().0;
        for call in pending {
            let mut widest = 0.0_f32;
            for (pair, empty) in read[call.first as usize..].iter().zip(&call.empty) {
                // A pair of no element wrote nothing: it does not differ.
                if *empty {
                    continue;
                }
                let largest = f32::from_ne_bytes([pair[0], pair[1], pair[2], pair[3]]);
                let peak = f32::from_ne_bytes([pair[4], pair[5], pair[6], pair[7]]);
                let relative = if peak > 0.0 { largest / peak } else { largest };
                widest = if relative.is_nan() || widest.is_nan() {
                    f32::NAN
                } else {
                    widest.max(relative)
                };
            }
            self.tally.record_result(
                &call.key,
                &call.reference,
                call.empty.len(),
                call.elements,
                widest,
            );
        }
        Ok(())
    }

    /// Marks the active compared call ended without queuing pending differences.
    fn exit_call(&mut self) {
        self.tally.exit_call();
    }

    /// Records the end of a measured call: either a deferred refusal when launching its
    /// difference kernels failed, or its pending differences to read at the forward's end.
    fn finish_call(
        &mut self,
        key: &str,
        reference: &str,
        measured: &Measured,
        launched: Result<()>,
    ) {
        let elements = measured
            .pairs
            .iter()
            .map(|(real, _)| real.numel())
            .sum::<u64>();
        self.tally.exit_call();
        if let Err(error) = launched {
            tracing::warn!(
                function = key,
                %error,
                "a paired call could not be compared; deferring refusal"
            );
            self.tally.record_refusal(error);
            return;
        }

        // The call's differences are read with every other pending call's at the forward's end.
        let count = measured.pairs.len() as u64;
        self.pending.push(Pending {
            key: key.to_owned(),
            reference: reference.to_owned(),
            elements,
            first: measured.first,
            empty: measured
                .pairs
                .iter()
                .map(|(real, _)| real.numel() == 0)
                .collect(),
        });
        self.pending_pairs = measured.first + count;
    }

    /// Swaps `kernels` to the kept generation (`kept == true`), stashing the paired generation
    /// until restored (`kept == false`).
    fn switch_generation(
        &mut self,
        kernels: &mut Option<Arc<crate::Generation>>,
        kept: bool,
    ) -> Result<()> {
        match kept {
            true => {
                let generation = self.kept.clone().ok_or(Error::NoContext {
                    operation: "a reference of a diagnostic forward with no kept generation",
                })?;
                self.paired = kernels.replace(generation);
            }
            false => {
                if let Some(paired) = self.paired.take() {
                    *kernels = Some(paired);
                }
            }
        }
        Ok(())
    }
}

/// A compared call whose differences are written to the region's differences area and not read
/// yet ([`Comparison::read_pending`]).
struct Pending {
    /// The call's function path, and the side its reference ran in.
    key: String,
    reference: String,
    /// The elements its written tensors hold.
    elements: u64,
    /// Its first pair's place in the differences area, and whether each of its pairs holds no
    /// element (and was not measured).
    first: u64,
    empty: Vec<bool>,
}

/// What one compared call's pairs are measured with ([`Comparison::measured`]).
struct Measured {
    /// Each tensor the reference wrote and the shadow output the candidate wrote in its place.
    pairs: Vec<(Operand, Operand)>,
    /// The first pair's place in the region's differences area, and the area's `[pairs, 2]` FP32
    /// the pairs' differences are written to from there.
    first: u64,
    differences: Lease,
    /// The generation the `difference` launches compute under: the serving side's.
    kept: Arc<crate::Generation>,
    /// The packages whose `difference` kernel computes them: the serving side's.
    judge: Arc<dyn Packages>,
}

/// Compares the shadow outputs the last [`Comparison::lend`] of `comparison` gave with `written`,
/// the tensors the reference wrote on `stream` in the same order, and records the call at `key`,
/// whose reference ran in `reference` (the serving module, or the base). The reference may have
/// written tensors of its own rather than the ones lent, so each pair is a shadow output and what
/// the reference left in its tensor's place.
///
/// Each pair is measured on the device by a `difference` call resolved in the serving side's
/// packages under the kept generation, made while the comparison holds no lock, since the kernel
/// the call reaches runs in a host of its own; the call in progress is still being compared, so
/// the `difference` calls are computed by the serving side alone. Each call is logged with its
/// tensors, their elements and its difference: the largest `max |candidate − reference| / max
/// |reference|` among its written tensors.
///
/// Comparison refusals (tolerance exceeded, `NaN`, mismatched tensor count, shape or element type,
/// a pair the `difference` kernel refuses) are recorded on the comparison and surfaced by
/// [`Comparison::finish`] after the diagnostic forward finishes, so no rank aborts mid-forward
/// ahead of a tensor-parallel collective.
///
/// # Errors
///
/// A region too small for the call's differences, no context installed, or a copy or device wait
/// the driver refuses.
pub fn compare(
    comparison: &Mutex<Comparison>,
    key: &str,
    reference: &str,
    written: &[Operand],
    stream: &Stream,
) -> Result<()> {
    // A call whose measurement cannot begin ends all the same, so the calls after it are
    // compared.
    let measured = lock(comparison).measured(key, written, stream);
    let ended = |error| {
        lock(comparison).exit_call();
        Err(error)
    };
    let measured = match measured {
        Ok(Some(measured)) => measured,
        Ok(None) => return Ok(()),
        Err(error) => return ended(error),
    };
    let context = match context::current("a comparison") {
        Ok(context) => context,
        Err(error) => return ended(error),
    };

    let launched = {
        struct RestoreKernels<'a> {
            context: &'a context::Context,
            paired: Option<Arc<crate::Generation>>,
        }
        impl Drop for RestoreKernels<'_> {
            fn drop(&mut self) {
                self.context.state().kernels = self.paired.take();
            }
        }

        let paired = context.state().kernels.replace(Arc::clone(&measured.kept));
        let _restore = RestoreKernels {
            context: &context,
            paired,
        };
        let _judge = crate::kernel::enter(Arc::clone(&measured.judge));
        measured
            .pairs
            .iter()
            .enumerate()
            .filter(|(_, (real, _))| real.numel() > 0)
            .try_for_each(|(pair, (real, output))| {
                let out = measured
                    .differences
                    .slice(DIFFERENCE_BYTES * pair as u64, DIFFERENCE_BYTES)?;
                crate::call::<crate::difference::Difference>(crate::difference::Args {
                    reference: real.clone(),
                    candidate: output.clone(),
                    out: Operand::leased(&out, DType::F32, &[2])?,
                })
            })
    };

    lock(comparison).finish_call(key, reference, &measured, launched);
    Ok(())
}

/// The pairs a compared call is measured by: each tensor of `written`, what the reference wrote,
/// with the shadow output the candidate wrote in its place, for every tensor of the call's result
/// among `lent` (`Comparison::lend`); for a tensor the call writes part of, the spans the
/// reference wrote with those the candidate wrote, each gathered into an area of their own. A
/// tensor the call may overwrite as scratch (an input it consumes) is no part of its result: two
/// correct kernels may leave it differently, so it is not compared.
fn result_pairs(written: &[Operand], lent: &[Shadow]) -> Vec<(Operand, Operand)> {
    written
        .iter()
        .zip(lent)
        .filter(|(_, shadow)| shadow.result)
        .map(|(real, shadow)| match &shadow.parts {
            Some(parts) => (parts.kept.clone(), parts.candidate.clone()),
            None => (real.clone(), shadow.output.clone()),
        })
        .collect()
}

/// One tensor a compared call writes, as [`Comparison::lend`] lent it to the candidate.
struct Shadow {
    /// The tensor the call writes.
    real: Operand,
    /// What the candidate writes in its place: a shadow output carved from the region for a
    /// tensor the call writes whole, the tensor itself for one it writes part of.
    output: Operand,
    /// Whether the tensor is part of the call's result, not scratch the call may clobber.
    result: bool,
    /// The parts of a tensor the call writes part of.
    parts: Option<Parts>,
}

/// The spans of a tensor a compared call writes part of, and the two areas of the comparison's
/// region they are gathered into, each `[elements]` of the tensor's element type.
struct Parts {
    spans: Vec<Span>,
    /// The spans as the tensor held them before the call, and, once the reference ran, as the
    /// reference wrote them.
    kept: Operand,
    /// The spans as the candidate wrote them.
    candidate: Operand,
}

/// The copies between the `spans` of `tensor` and `packed`, which holds them one after another,
/// submitted on `stream` as one batch: into `packed` when `gather`, back into `tensor` otherwise.
/// The spans of one tensor are disjoint, so no copy of the batch writes what another reads.
fn part_copies(
    tensor: &Operand,
    spans: &[Span],
    packed: &Operand,
    gather: bool,
    stream: &Stream,
) -> Result<()> {
    let (address, at) = (tensor.address(), packed.address());
    let lease = tensor.lease().ok_or(Error::Unleased { address })?;
    let area = packed.lease().ok_or(Error::Unleased { address: at })?;
    let mut copies = platform::CopyBatch::new();
    let mut offset = 0;
    for part in spans {
        let held = lease.narrow(address + part.at, part.bytes)?;
        let kept = area.narrow(at + offset, part.bytes)?;
        offset += part.bytes;
        match gather {
            true => copies.push(kept, held)?,
            false => copies.push(held, kept)?,
        }
    }
    drop(copies.submit(stream)?);
    Ok(())
}

/// The spans a call writes of each of its written tensors, from the values of its arguments
/// ([`Extents::spans`]), each operand read to the host behind the launches before on `stream`.
/// A diagnostic forward reads them before the call's candidate runs, so both sides are compared
/// on the spans the call's arguments name.
///
/// # Errors
///
/// An operand that is not row-major or not leased, no room in the reserved page-locked staging
/// ([`platform::copy_to_host_reserved`]), a copy the driver refuses, or what the arguments'
/// spans refuse.
pub fn spans(extents: &dyn Extents, stream: &Stream) -> Result<Vec<Vec<Span>>> {
    extents.spans(&mut |operand: &Operand| {
        if !operand.is_row_major() {
            return Err(Error::Shape(
                "an argument a call's spans are read from is not row-major".to_owned(),
            ));
        }
        let bytes = operand.byte_len()?;
        let mut host = vec![0_u8; bytes as usize];
        platform::copy_to_host_reserved(&mut host, &span(operand, bytes)?, stream)?;
        Ok(host)
    })
}

/// Profiles `difference` (and its inner `fill`) under a meta context for every `(dtype, rank)`
/// layout observed during a runner's profile run, returning the recorded launches so the shadow
/// sandbox compiles and loads the exact comparison kernels its diagnostic forwards invoke.
pub fn profile_difference(
    generation: Arc<crate::Generation>,
    packages: Arc<dyn Packages>,
    layouts: &std::collections::HashSet<(DType, usize)>,
) -> Vec<crate::LaunchRecord> {
    if layouts.is_empty() {
        return Vec::new();
    }
    let context = crate::Context::meta(None);
    context.set_kernels(generation);
    context.record_launches();
    let _guard = context.enter();
    let _entered = crate::kernel::enter(packages);

    let out = Operand::meta(0, DType::F32, &[2]);
    for &(dtype, rank) in layouts {
        let operand = if rank <= 1 {
            Operand::meta(0, dtype, &[2])
        } else {
            // Non-contiguous strides (`3^i * 2`) prevent `merge` from collapsing axes so the
            // exact rank-`rank` traversal specialization is compiled.
            let dims = vec![2_u64; rank];
            let mut strides = vec![0_u64; rank];
            let mut stride = 2_u64;
            for slot in strides.iter_mut().rev() {
                *slot = stride;
                stride = stride.saturating_mul(3);
            }
            Operand::meta_strided(0, dtype, &dims, &strides)
        };
        let _ = crate::call::<crate::difference::Difference>(crate::difference::Args {
            reference: operand.clone(),
            candidate: operand,
            out: out.clone(),
        });
    }
    context.take_launches()
}

impl std::fmt::Debug for Comparison {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let mut debug = formatter.debug_struct("Comparison");
        debug.field("capacity", &self.capacity());
        self.tally.write_debug_fields(&mut debug);
        debug.finish()
    }
}

impl context::Context {
    /// The comparison of an update's two sides the forwards under this context compute, or
    /// `None` outside a diagnostic forward ([`crate::comparison`]).
    pub fn set_comparison(&self, comparison: Option<Arc<Mutex<Comparison>>>) {
        self.state().comparison = comparison;
    }
}

/// The comparison installed on this thread's context, with the stream its forward launches on;
/// `None` outside a diagnostic forward.
pub fn current() -> Option<(Arc<Mutex<Comparison>>, Stream)> {
    let context = context::installed()?;
    let comparison = context.state().comparison.clone()?;
    let stream = context.stream()?.clone();
    Some((comparison, stream))
}

/// Makes the calls this thread's diagnostic forward launches from now on compute under the kept
/// generation (`true`), whose modules the paired generation replaces, or under the paired
/// generation again (`false`): what a compared call's reference is computed within. The
/// reference of a call is the kept side's: the replaced model's kernel when the paired
/// generation replaces the model, the call's own kernel otherwise, each launching the modules the
/// kept generation compiled for it, so both sides of a call compute on the same inputs and differ
/// only by what the generation changes.
///
/// # Errors
///
/// [`Error::NoContext`] outside a diagnostic forward, or a diagnostic forward that began with no
/// kept generation.
pub fn keep(kept: bool) -> Result<()> {
    let context = context::current("a reference")?;
    let comparison = context.state().comparison.clone().ok_or(Error::NoContext {
        operation: "a reference outside a diagnostic forward",
    })?;
    let mut comparison = lock(&comparison);
    let mut state = context.state();
    comparison.switch_generation(&mut state.kernels, kept)
}

/// The comparison `comparison` held, whatever a panic elsewhere left it as: its state is
/// rewritten by each diagnostic forward's [`Comparison::begin`] and each call's
/// [`Comparison::lend`].
pub fn lock(comparison: &Mutex<Comparison>) -> std::sync::MutexGuard<'_, Comparison> {
    comparison.lock().unwrap_or_else(PoisonError::into_inner)
}

/// A comparison's refusal of a call.
fn refused(reason: String) -> Error {
    Error::Unsupported {
        operation: "a comparison",
        reason,
    }
}

/// The lease of the first `bytes` bytes of `operand`'s memory, which a copy of them names.
///
/// # Errors
///
/// [`Error::Unleased`] for an operand of no lease; a range outside its lease.
fn span(operand: &Operand, bytes: u64) -> Result<platform::Lease> {
    let address = operand.address();
    let lease = operand.lease().ok_or(Error::Unleased { address })?;
    Ok(lease.narrow(address, bytes)?)
}

#[cfg(test)]
mod tests {
    use tensor::DType;

    use super::{ALIGNMENT, DIFFERENCES_AREA, bytes};
    use crate::Operand;

    /// A call's shadow outputs take each written tensor's bytes from an alignment boundary, after
    /// the area its differences wait in until the forward's end; a call that writes nothing
    /// takes nothing.
    #[test]
    fn a_calls_outputs_take_each_tensor_from_an_alignment_boundary() {
        // A BF16 [3, 50] output of 300 bytes and an I32 [129] state of 516.
        assert_eq!(bytes([(300, None)]), DIFFERENCES_AREA + 300);
        assert_eq!(
            bytes([(300, None), (129 * 4, None)]),
            DIFFERENCES_AREA + 300_u64.next_multiple_of(ALIGNMENT) + 129 * 4
        );
        assert_eq!(bytes(std::iter::empty()), 0);

        // A tensor the call writes part of takes its bound twice, the kept parts and the
        // candidate's, each from an alignment boundary, and never more than its bytes.
        assert_eq!(
            bytes([(129 * 4, Some(100)), (300, None)]),
            DIFFERENCES_AREA + 100_u64.next_multiple_of(ALIGNMENT) * 2 + 300
        );
        assert_eq!(
            bytes([(129 * 4, Some(1 << 20))]),
            DIFFERENCES_AREA + (129_u64 * 4).next_multiple_of(ALIGNMENT) + 129 * 4
        );
    }

    /// A call's clobbered input, shadowed for the candidate as every written tensor is, is left
    /// out of the pairs the call is measured by; its result tensors are measured in order.
    #[test]
    fn a_clobbered_input_is_no_part_of_a_calls_result() {
        let at = |address: u64| Operand::meta(address, DType::BF16, &[4, 8]);
        let (x, residual, out) = (at(0x1000), at(0x2000), at(0x3000));
        let shadow = |real: &Operand, output, result| super::Shadow {
            real: real.clone(),
            output: at(output),
            result,
            parts: None,
        };
        let lent = [
            shadow(&x, 0x10_000, false),
            shadow(&residual, 0x11_000, true),
            shadow(&out, 0x12_000, true),
        ];

        let pairs = super::result_pairs(&[x, residual.clone(), out.clone()], &lent);
        let addresses: Vec<(u64, u64)> = pairs
            .iter()
            .map(|(real, shadow)| (real.address(), shadow.address()))
            .collect();
        assert_eq!(addresses, [(0x2000, 0x11_000), (0x3000, 0x12_000)]);
    }

    /// A non-finite output refusal is deferred until `finish()` so peer TP ranks finish all
    /// collectives before rejecting the update, while finite differences are returned with the
    /// function that differed most and `begin()` resets prior state.
    #[test]
    fn defers_comparison_refusal_until_finish_and_resets_on_begin() {
        let mut tally = super::Tally::default();
        tally.begin(vec!["op_a".into(), "op_b".into()]);
        tally.record_result("op_a", "module", 1, 1024, 0.33);
        tally.record_result("op_b", "module", 1, 1024, 0.001);
        let expected = super::Compared {
            calls: 2,
            largest: 0.33,
            worst: Some("op_a".to_owned()),
        };
        assert_eq!(tally.compared(), expected);
        assert_eq!(tally.finish().expect("finite diffs are returned"), expected);

        // Non-finite outputs remain a deferred fatal refusal.
        tally.begin(vec!["op_a".into(), "op_b".into()]);
        tally.record_result("op_a", "module", 1, 1024, f32::NAN);
        tally.record_result("op_b", "module", 1, 1024, 0.001);
        let err = tally
            .finish()
            .expect_err("finish must return the deferred non-finite refusal");
        assert!(
            err.to_string().contains("op_a"),
            "unexpected refusal: {err}"
        );

        // Next diagnostic forward resets refusal.
        tally.begin(vec!["op_a".into()]);
        tally.record_result("op_a", "module", 1, 1024, 0.002);
        assert_eq!(
            tally.finish().expect("should pass"),
            super::Compared {
                calls: 1,
                largest: 0.002,
                worst: Some("op_a".to_owned()),
            }
        );
    }

    /// Skipping an uncomparable changed-signature operator excludes only that operator for the
    /// remainder of the diagnostic forward without poisoning `finish()`, while `begin()` resets
    /// the skipped set for the next forward.
    #[test]
    fn skipping_changed_signature_operator_does_not_refuse_or_block_other_operators() {
        let mut tally = super::Tally::default();
        tally.begin(vec![
            "split_q_kv_norm_commit".into(),
            "attend_rope_inv_quant".into(),
        ]);
        assert!(tally.compares("split_q_kv_norm_commit"));
        assert!(tally.compares("attend_rope_inv_quant"));

        // Mark `split_q_kv_norm_commit` skipped (e.g. 22 vs 21 argument signature change).
        tally.skipped.insert("split_q_kv_norm_commit".to_owned());
        assert!(!tally.compares("split_q_kv_norm_commit"));
        assert!(tally.compares("attend_rope_inv_quant"));

        // Unrelated changed operators continue recording and finish cleanly.
        tally.record_result("attend_rope_inv_quant", "module", 1, 2048, 0.254);
        assert_eq!(
            tally.finish().expect("skipped op must not refuse forward"),
            super::Compared {
                calls: 1,
                largest: 0.254,
                worst: Some("attend_rope_inv_quant".to_owned()),
            }
        );

        // Next diagnostic forward clears `skipped`.
        tally.begin(vec!["split_q_kv_norm_commit".into()]);
        assert!(tally.compares("split_q_kv_norm_commit"));
    }
}
