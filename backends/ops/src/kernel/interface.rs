//! Device memory tensor views ([`Operand`]), operator traits, and package dispatch scope.

use std::sync::Arc;

use platform::Lease;

use crate::abi;
use crate::{Error, Result};

use std::fmt;

use tensor::{DType, Layout, Shape};

/// A view of device memory: an address, an element type, extents and element strides, and the
/// lease of the memory it views.
///
/// The address is the first element; a kernel indexes from it with the strides, so a view of a
/// larger tensor needs no copy to be passed to an operator. A view of device memory carries the
/// lease of the range it lies in (`platform::Lease`), which a capture keeps for the graph it makes
/// (`crate::context::hold_operand`): every view made from a tensor ([`crate::operand`]) or from a
/// lease ([`Operand::leased`]) has one, and a view derived from another ([`Operand::narrow`],
/// [`Operand::reshape`]) keeps it. A view of no lease ([`Operand::meta`]) states an address as a
/// plain value and backs nothing: a meta forward's, an argument a kernel never dereferences, a
/// test's; a capture refuses to launch over one at any address but zero, and a tensor over it
/// reaches no kernel of a device ([`crate::lent`]).
///
/// A view's address is its own: it cannot be moved to memory its lease does not lend.
///
/// ```compile_fail
/// fn moved(view: &mut ops::Operand) {
///     view.address = 0x1000;
/// }
/// ```
#[derive(Clone)]
pub struct Operand {
    /// The address of the first element: inside the lease's range for a view of memory, a value
    /// that backs nothing for a view of no lease.
    address: u64,
    pub dtype: DType,
    /// The extents and element strides, starting at `address`: the start offset is always zero.
    layout: Layout,
    /// The lease of the memory the view lies in; `None` for a view of no memory.
    lease: Option<Lease>,
}

impl Operand {
    /// The row-major view of `dims` elements of `dtype` at the start of `lease`'s range.
    ///
    /// # Errors
    ///
    /// [`Error::Shape`] when the elements do not lie inside the range.
    pub fn leased(lease: &Lease, dtype: DType, dims: &[u64]) -> Result<Self> {
        Self::leased_layout(lease, dtype, &Layout::contiguous(words(dims)))
    }

    /// The view `layout` states of the elements at the start of `lease`'s range.
    ///
    /// # Errors
    ///
    /// [`Error::Shape`] when an element the layout reaches does not lie inside the range or the
    /// span overflows `u64`.
    pub(crate) fn leased_layout(lease: &Lease, dtype: DType, layout: &Layout) -> Result<Self> {
        let view = Self::with_layout(Some(lease.clone()), lease.address(), dtype, layout);
        let span = view.span_bytes()?;
        if !lease.covers(lease.address(), span) {
            return Err(Error::Shape(format!(
                "a view of {:?} {} elements spans {span} bytes, past the {} its lease lends",
                view.dims(),
                abi::name(dtype),
                lease.bytes()
            )));
        }
        Ok(view)
    }

    /// The row-major view of `dims` elements of `dtype` at `address`, which backs no memory: a
    /// meta forward's, or an argument no kernel dereferences.
    pub fn meta(address: u64, dtype: DType, dims: &[u64]) -> Self {
        Self::with_layout(None, address, dtype, &Layout::contiguous(words(dims)))
    }

    /// As [`Operand::meta`], `strides` elements apart along each axis.
    ///
    /// # Panics
    ///
    /// When `strides` has another number of axes than `dims`.
    #[track_caller]
    pub(crate) fn meta_strided(address: u64, dtype: DType, dims: &[u64], strides: &[u64]) -> Self {
        assert_eq!(dims.len(), strides.len(), "one stride per axis");
        Self::with_layout(
            None,
            address,
            dtype,
            &Layout::new(Shape::from(words(dims)), words(strides), 0),
        )
    }

    /// The view `layout` states of the elements at `address`, of the memory `lease` lends:
    /// `address` is the element at the layout's start, and the view keeps the layout's extents
    /// and strides. The caller checked that the view lies inside the lease.
    pub(crate) fn with_layout(
        lease: Option<Lease>,
        address: u64,
        dtype: DType,
        layout: &Layout,
    ) -> Self {
        Self {
            address,
            dtype,
            layout: Layout::new(layout.shape().clone(), layout.stride().to_vec(), 0),
            lease,
        }
    }

    /// The argument of an operand a call does not read: no elements of `U8` at address zero.
    ///
    /// An operator whose mode leaves an operand unused (the combine of an expert exchange reads
    /// no routes) still takes one; a kernel never dereferences it.
    pub fn unread() -> Self {
        Self::meta(0, DType::U8, &[0])
    }

    /// The address of the first element.
    pub fn address(&self) -> u64 {
        self.address
    }

    /// The lease of the memory the view lies in; `None` for a view of no memory.
    pub fn lease(&self) -> Option<&Lease> {
        self.lease.as_ref()
    }

    /// The bytes from the first element to the end of the last the view reaches: zero for a view
    /// of no element, and the packed bytes of an element type narrower than a byte.
    pub(crate) fn span_bytes(&self) -> Result<u64> {
        checked_span_bytes(self.dims(), self.strides(), self.dtype)
    }

    /// The extents and strides, starting at the view's address.
    pub fn layout(&self) -> &Layout {
        &self.layout
    }

    /// The extents.
    pub fn shape(&self) -> &Shape {
        self.layout.shape()
    }

    /// The extents, in order.
    pub fn dims(&self) -> &[usize] {
        self.layout.dims()
    }

    /// The element strides, in order.
    pub fn strides(&self) -> &[usize] {
        self.layout.stride()
    }

    /// The number of axes.
    pub fn rank(&self) -> usize {
        self.dims().len()
    }

    /// The extent of `axis`; zero past the last axis.
    ///
    /// An operator's check reads the axes it expects before it compares the view's shape with
    /// them, so a view of fewer axes reads zero there and is refused by the comparison rather
    /// than ending the process.
    pub fn dim(&self, axis: usize) -> u64 {
        self.dims().get(axis).map_or(0, |&dim| dim as u64)
    }

    /// The element stride of `axis`; zero past the last axis, as [`Operand::dim`].
    pub fn stride(&self, axis: usize) -> u64 {
        self.strides().get(axis).map_or(0, |&stride| stride as u64)
    }

    /// The extent of the last axis; zero for a view of no axis.
    pub fn last(&self) -> u64 {
        self.dims().last().map_or(0, |&dim| dim as u64)
    }

    /// The stride of the last axis; zero for a view of no axis.
    pub(crate) fn last_stride(&self) -> u64 {
        self.strides().last().map_or(0, |&stride| stride as u64)
    }

    /// The number of elements the view names, the product of the extents; one for a view of no
    /// axis.
    pub fn numel(&self) -> u64 {
        self.dims().iter().map(|&dim| dim as u64).product()
    }

    /// The number of rows the view names, the product of every extent but the last.
    pub fn rows(&self) -> u64 {
        self.dims().split_last().map_or(1, |(_, leading)| {
            leading.iter().map(|&dim| dim as u64).product()
        })
    }

    /// The same view at the start of `lease`'s range, e.g. its shadow buffer.
    ///
    /// # Errors
    ///
    /// [`Error::Shape`] when the view's elements do not lie inside the range.
    pub fn at(&self, lease: &Lease) -> Result<Self> {
        Self::leased_layout(lease, self.dtype, &self.layout)
    }

    /// The same elements under the extents `dims`, with the same element type and address.
    ///
    /// Only row-major packed views whose element count matches `dims` can be reshaped without
    /// copying bytes; strided or mismatched reshapes return [`Error::Shape`].
    pub fn reshape(&self, dims: &[u64]) -> Result<Self> {
        if !self.is_row_major() {
            return Err(Error::Shape(format!(
                "cannot reshape non-row-major view {:?} (strides {:?}) to {dims:?}",
                self.dims(),
                self.strides()
            )));
        }
        let target_numel = dims
            .iter()
            .try_fold(1_u64, |acc, &d| acc.checked_mul(d))
            .ok_or_else(|| Error::Shape(format!("reshape target {dims:?} overflows u64")))?;
        if target_numel != self.numel() {
            return Err(Error::Shape(format!(
                "cannot reshape {:?} ({} elements) to {dims:?} ({target_numel} elements)",
                self.dims(),
                self.numel()
            )));
        }
        Ok(Self {
            layout: Layout::contiguous(words(dims)),
            ..self.clone()
        })
    }

    /// Whether the axes are packed row-major: empty views are trivially row-major, size-1 axes may
    /// carry any stride, and every other axis has stride equal to the product of trailing extents.
    pub(crate) fn is_row_major(&self) -> bool {
        if self.dims().contains(&0) {
            return true;
        }
        let mut expected = 1_usize;
        for (&dim, &stride) in self.dims().iter().zip(self.strides()).rev() {
            if dim == 1 {
                continue;
            }
            if stride != expected {
                return false;
            }
            let Some(next) = expected.checked_mul(dim) else {
                return false;
            };
            expected = next;
        }
        true
    }

    /// The bytes the view's elements occupy, when the element type has a whole-byte size.
    pub fn byte_len(&self) -> Result<u64> {
        let bytes = abi::bytes(self.dtype).ok_or_else(|| {
            Error::Shape(format!(
                "{} elements have no whole-byte size; its storage layout names its bytes",
                abi::name(self.dtype)
            ))
        })?;
        self.numel()
            .checked_mul(bytes)
            .ok_or_else(|| Error::Shape(format!("byte length of {:?} overflows u64", self.dims())))
    }

    /// The `length` entries of `axis` starting at `start`, at the view's own strides: torch's
    /// `narrow`. Only that axis's extent and the address change, so the result names a subset of
    /// the same elements.
    ///
    /// # Errors
    ///
    /// An axis past the view's rank, entries past the axis's extent, overflow, or a non-zero
    /// offset into a sub-byte element type (`F4`).
    pub fn narrow(&self, axis: usize, start: u64, length: u64) -> Result<Self> {
        let Some(end) = start.checked_add(length) else {
            return Err(Error::Shape(format!(
                "narrow range {start} + {length} on axis {axis} overflows u64"
            )));
        };
        if axis >= self.rank() || end > self.dim(axis) {
            return Err(Error::Shape(format!(
                "entries {start}..{end} of axis {axis} lie outside the view {:?}",
                self.dims()
            )));
        }
        let elem_offset = start.checked_mul(self.stride(axis)).ok_or_else(|| {
            Error::Shape(format!(
                "narrow offset {start} * {} on axis {axis} overflows u64",
                self.stride(axis)
            ))
        })?;
        let address = self.offset_elements(elem_offset)?;
        let mut dims = self.dims().to_vec();
        dims[axis] = usize::try_from(length)
            .map_err(|_| Error::Shape(format!("narrow length {length} overflows usize")))?;

        Ok(Self {
            address,
            dtype: self.dtype,
            layout: Layout::new(Shape::from(dims), self.strides().to_vec(), 0),
            lease: self.lease.clone(),
        })
    }

    /// The address `elements` elements further, rejecting non-zero offsets on sub-byte dtypes and
    /// arithmetic overflow.
    pub(crate) fn offset_elements(&self, elements: u64) -> Result<u64> {
        if elements == 0 {
            return Ok(self.address);
        }
        let bytes = abi::bytes(self.dtype).ok_or_else(|| {
            Error::Shape(format!(
                "cannot offset {} view by {elements} sub-byte elements",
                abi::name(self.dtype)
            ))
        })?;
        let byte_offset = elements.checked_mul(bytes).ok_or_else(|| {
            Error::Shape(format!(
                "element offset {elements} of {} overflows u64",
                abi::name(self.dtype)
            ))
        })?;
        self.address
            .checked_add(byte_offset)
            .ok_or_else(|| Error::Shape("offset address overflows u64".to_owned()))
    }

    /// Check that this view is `dtype` with `last` elements on its last axis and a unit last
    /// stride, as every row-wise operator here reads it.
    ///
    /// A refusal names the view it refused: the operator alone does not say *which* of its operands
    /// disagrees with the call's key, and an operator with several same-typed operands (a residual, an
    /// activation's two halves, a projection's input and output) leaves the reader to guess.
    pub(crate) fn require_row(
        &self,
        operator: &'static str,
        dtype: DType,
        last: u64,
    ) -> Result<()> {
        if self.dtype != dtype {
            return Err(Error::argument(
                operator,
                format!(
                    "expected {} elements, found {} in the view {:?}",
                    abi::name(dtype),
                    abi::name(self.dtype),
                    self.dims()
                ),
            ));
        }
        if self.last() != last {
            return Err(Error::argument(
                operator,
                format!(
                    "expected {last} elements on the last axis, found {} in the view {:?}",
                    self.last(),
                    self.dims()
                ),
            ));
        }
        if self.last_stride() != 1 {
            return Err(Error::argument(
                operator,
                format!(
                    "expected a unit stride on the last axis, found {} in the view {:?}",
                    self.last_stride(),
                    self.dims()
                ),
            ));
        }
        Ok(())
    }

    /// Check that this view has the extents `dims`.
    pub fn require_shape(&self, operator: &'static str, dims: &[u64]) -> Result<()> {
        if !self.has_dims(dims) {
            return Err(Error::argument(
                operator,
                format!("expected shape {dims:?}, found {:?}", self.dims()),
            ));
        }
        Ok(())
    }

    /// Whether this view has the extents `dims`.
    pub(crate) fn has_dims(&self, dims: &[u64]) -> bool {
        self.rank() == dims.len()
            && self
                .dims()
                .iter()
                .zip(dims)
                .all(|(&ours, &theirs)| ours as u64 == theirs)
    }

    /// Check that this view has `rank` axes.
    pub fn require_rank(&self, operator: &'static str, rank: usize) -> Result<()> {
        if self.rank() != rank {
            return Err(Error::argument(
                operator,
                format!("expected {rank} axes, found {}", self.rank()),
            ));
        }
        Ok(())
    }
}

impl fmt::Debug for Operand {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("Operand")
            .field("address", &format_args!("{:#x}", self.address))
            .field("dtype", &self.dtype)
            .field("shape", &self.dims())
            .field("strides", &self.strides())
            .finish()
    }
}

/// Computes the checked byte span from element 0 through the highest addressed element of
/// `(dims, strides)` in `dtype` (zero for any empty view; ceil-halved for packed `F4`).
pub(crate) fn checked_span_bytes(dims: &[usize], strides: &[usize], dtype: DType) -> Result<u64> {
    if dims.contains(&0) {
        return Ok(0);
    }
    let mut last = 0_u64;
    for (&extent, &stride) in dims.iter().zip(strides) {
        let term = (extent as u64 - 1)
            .checked_mul(stride as u64)
            .ok_or_else(|| Error::Shape(format!("stride span for {dims:?} overflows u64")))?;
        last = last
            .checked_add(term)
            .ok_or_else(|| Error::Shape(format!("stride span for {dims:?} overflows u64")))?;
    }
    let elements = last
        .checked_add(1)
        .ok_or_else(|| Error::Shape(format!("element span for {dims:?} overflows u64")))?;
    match abi::bytes(dtype) {
        Some(bytes) => elements.checked_mul(bytes).ok_or_else(|| {
            Error::Shape(format!(
                "byte span for {dims:?} of {} overflows u64",
                abi::name(dtype)
            ))
        }),
        None => Ok(elements.div_ceil(2)),
    }
}

/// The extents or strides `values` as the tensor library's words.
fn words(values: &[u64]) -> Vec<usize> {
    values.iter().map(|&value| value as usize).collect()
}

#[cfg(test)]
mod operand_tests {
    use super::*;

    fn view(shape: &[u64], strides: &[u64]) -> Operand {
        Operand::meta_strided(0x1000, DType::BF16, shape, strides)
    }

    #[test]
    fn a_reshape_of_a_packed_view_is_packed_at_its_new_extents() {
        // `[tokens, heads * head_dim]` refined to `[tokens, heads, head_dim]`: the elements do not
        // move, so the refined axes are row-major at the new extents. Carrying the packed pair over
        // left the head axis at stride one, which read a token's four heads as one element.
        let packed = view(&[15, 512], &[512, 1]);
        let refined = packed.reshape(&[15, 4, 128]).unwrap();
        assert_eq!(refined.stride(0), 512);
        assert_eq!(refined.stride(1), 128);
        assert_eq!(refined.last_stride(), 1);
    }

    #[test]
    fn a_narrowed_view_moves_its_address_and_keeps_its_strides() {
        // Frames 1..3 of a `[3, 4, 8, 16]` raster: one frame is 128 BF16 elements, 256 bytes.
        let raster = view(&[3, 4, 8, 16], &[512, 128, 16, 1]);
        let frames = raster.narrow(1, 1, 2).unwrap();
        assert_eq!(frames.dims(), &[3, 2, 8, 16]);
        assert_eq!(frames.strides(), raster.strides());
        assert_eq!(frames.address(), 0x1000 + 256);
        // Rows of a matrix are the leading axis.
        let rows = view(&[6, 4], &[4, 1]).narrow(0, 5, 1).unwrap();
        assert_eq!(rows.address(), 0x1000 + 40);
        assert!(raster.narrow(1, 3, 2).is_err());
        assert!(raster.narrow(4, 0, 1).is_err());
        assert!(raster.narrow(1, u64::MAX, 1).is_err());
        // Non-zero narrow offset on sub-byte F4 is rejected.
        let f4 = Operand::meta(0x1000, DType::F4, &[4, 4]);
        assert!(f4.narrow(0, 1, 1).is_err());
        assert!(f4.narrow(0, 0, 2).is_ok());
    }

    #[test]
    fn reshape_rejects_strided_or_mismatched_views_and_is_row_major_allows_unit_dims() {
        let strided = view(&[8, 16], &[512, 8]);
        assert!(strided.reshape(&[8, 2, 8]).is_err());

        let packed = view(&[4, 4], &[4, 1]);
        assert!(packed.reshape(&[3, 5]).is_err());

        // Size-1 axes with arbitrary stride and empty tensors are still row-major.
        assert!(view(&[1, 8], &[999, 1]).is_row_major());
        assert!(view(&[0, 8], &[999, 999]).is_row_major());
    }
}

// ---------------------------------------------------------------------------
// Operators
// ---------------------------------------------------------------------------

/// The identity a launch table names a package kernel by ([`crate::call`], [`crate::end_call`]):
/// the packages the computation entered resolved the call, not the generation.
pub const PACKAGE: &str = "package";

/// An operator: its name and the arguments of one call.
pub trait Op: 'static {
    /// The operator's name, the first segment of its kernels' keys.
    const NAME: &'static str;

    /// The tensors and values of one call. A call's arguments are cloned when two kernels compute
    /// the same call, as an update's comparison does, and the tensors it writes are marked
    /// (`#[derive(ops::Args)]`, `#[written]`) so the comparison lends the second kernel others.
    type Args<'a>: Args;

    /// The path under [`Self::NAME`] one call resolves its kernel at: what the operator's kernels
    /// specialize on, such as the phase of an attention or the element type of a weight. `NAME`
    /// and this path, joined by `/`, are the call's whole key; an operator that does not
    /// specialize returns nothing and its key is its name.
    fn key(_arguments: &Self::Args<'_>) -> String {
        String::new()
    }
}

/// The arguments of an operator's call: the tensors it writes.
///
/// Derived (`#[derive(ops::Args)]`) with every output, and every operand the call updates in
/// place, marked `#[written]`: a kernel's launch writes exactly those, so two kernels compute one
/// call on the same inputs when the second is lent other tensors in their place.
pub trait Args: Clone {
    /// Every tensor the call writes, in field order.
    fn written(&mut self) -> Vec<&mut crate::Operand>;

    /// The call's arguments as a package's kernel takes them ([`Packages::launch`]), in field
    /// order; `None` for an operator only a kernel of the process's base computes.
    ///
    /// Derived for the arguments of an operator marked `#[listed]`.
    fn list(&self) -> Option<Vec<Argument<'_>>> {
        None
    }

    /// What the call writes of its written tensors, when it writes part of them
    /// ([`Extents`]); `None` for a call that may write every element of each.
    ///
    /// Derived as the arguments themselves for arguments marked `#[extents]`, which implement
    /// [`Extents`].
    fn extents(&self) -> Option<&dyn Extents> {
        None
    }
}

/// A field marked `#[written]` inside a `#[derive(ops::Args)]` structure, yielding mutable
/// references to every [`Operand`] it writes.
pub trait Written {
    fn written<'a>(&'a mut self, out: &mut Vec<&'a mut Operand>);
}

impl Written for Operand {
    fn written<'a>(&'a mut self, out: &mut Vec<&'a mut Operand>) {
        out.push(self);
    }
}

impl Written for Option<Operand> {
    fn written<'a>(&'a mut self, out: &mut Vec<&'a mut Operand>) {
        if let Some(operand) = self.as_mut() {
            out.push(operand);
        }
    }
}

impl Written for Vec<Operand> {
    fn written<'a>(&'a mut self, out: &mut Vec<&'a mut Operand>) {
        out.extend(self.iter_mut());
    }
}

impl<const N: usize> Written for [Operand; N] {
    fn written<'a>(&'a mut self, out: &mut Vec<&'a mut Operand>) {
        out.extend(self.iter_mut());
    }
}

/// A part of a written tensor a call writes: `bytes` bytes from byte `at` past the tensor's first
/// element.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub struct Span {
    pub at: u64,
    pub bytes: u64,
}

impl Span {
    /// `spans` as disjoint spans in ascending order covering the same bytes: spans that overlap
    /// or touch are joined.
    pub fn merged(mut spans: Vec<Span>) -> Vec<Span> {
        spans.retain(|span| span.bytes > 0);
        spans.sort_unstable();
        let mut merged: Vec<Span> = Vec::with_capacity(spans.len());
        for span in spans {
            match merged.last_mut() {
                Some(last) if span.at <= last.at + last.bytes => {
                    last.bytes = last.bytes.max(span.at + span.bytes - last.at);
                }
                _ => merged.push(span),
            }
        }
        merged
    }
}

/// The elements of an operand an [`Extents::spans`] reads, from the bytes its reader gives:
/// `N`-byte native-endian elements.
pub fn elements<const N: usize>(bytes: &[u8]) -> impl Iterator<Item = [u8; N]> + '_ {
    bytes.as_chunks::<N>().0.iter().copied()
}

/// The parts of its written tensors a call writes, stated by the call's own arguments: a call
/// that moves a few entries of a cache, or copies a few pages of an arena, writes those alone,
/// and an update's comparison keeps, gathers and compares those alone
/// ([`crate::comparison::Comparison::lend`]) rather than copies of whole tensors.
///
/// Both methods state one item per written tensor, in the order [`Args::written`] states them.
pub trait Extents {
    /// The most bytes of each written tensor the call writes, from its arguments' shapes and the
    /// values it states on the host: what a profile counts of the call's comparison, which sizes
    /// the comparison's region ([`crate::comparison::bytes`]).
    fn bounds(&self) -> Vec<u64>;

    /// The spans of each written tensor the call writes, from the values of its arguments, each
    /// tensor's spans disjoint and in ascending order; `read` gives an operand's elements as
    /// bytes.
    ///
    /// # Errors
    ///
    /// What `read` fails with, or a call whose arguments state spans outside a written tensor
    /// or past its bound.
    fn spans(
        &self,
        read: &mut dyn FnMut(&crate::Operand) -> Result<Vec<u8>>,
    ) -> Result<Vec<Vec<Span>>>;
}

// ---------------------------------------------------------------------------
// The packages a call resolves in
// ---------------------------------------------------------------------------

/// One argument of a call as a package's kernel takes it: a tensor by its view, or a value.
///
/// A call's arguments are listed in the order its operator's arguments declare them
/// ([`Args::list`]), the order the package's declaration of the operator reads them in
/// (`hlse::kernel::Op::from_arguments`).
#[derive(Clone, Debug)]
pub enum Argument<'a> {
    /// A tensor the call reads.
    Read(&'a crate::Operand),
    /// A tensor the call writes in place: an output the caller allocated, or an operand it
    /// updates.
    Write(&'a crate::Operand),
    /// An integer: a count, an extent, a flag, an enumerator's number, an element type's ABI
    /// number, or an element's bit pattern; wide enough for any `u64` and any `i64`.
    Integer(i128),
    /// A floating value, which the kernel converts to the type it computes in.
    Float(f64),
    /// A text, as a package names a block or states extents.
    Text(String),
}

/// A field of an operator's arguments as the package's kernel takes it ([`Argument`]).
pub trait Listed {
    /// Appends the field's arguments to `into`: a tensor the call writes when `written`
    /// (`#[written]`).
    fn list<'a>(&'a self, written: bool, into: &mut Vec<Argument<'a>>);
}

impl Listed for crate::Operand {
    fn list<'a>(&'a self, written: bool, into: &mut Vec<Argument<'a>>) {
        into.push(match written {
            true => Argument::Write(self),
            false => Argument::Read(self),
        });
    }
}

impl Listed for Vec<crate::Operand> {
    fn list<'a>(&'a self, written: bool, into: &mut Vec<Argument<'a>>) {
        self.as_slice().list(written, into);
    }
}

impl<const N: usize> Listed for [crate::Operand; N] {
    fn list<'a>(&'a self, written: bool, into: &mut Vec<Argument<'a>>) {
        self.as_slice().list(written, into);
    }
}

/// An optional tensor crosses as a list of none or one ([`Listed for [Operand]`](Listed)).
impl Listed for Option<crate::Operand> {
    fn list<'a>(&'a self, written: bool, into: &mut Vec<Argument<'a>>) {
        self.as_slice().list(written, into);
    }
}

/// A list of tensors crosses as its length and then each tensor, so the kernel takes as many as
/// the call passes.
impl Listed for [crate::Operand] {
    fn list<'a>(&'a self, written: bool, into: &mut Vec<Argument<'a>>) {
        into.push(Argument::Integer(self.len() as i128));
        for operand in self {
            operand.list(written, into);
        }
    }
}

/// An integer crosses as its value.
macro_rules! listed_integers {
    ($($integer:ty),*) => {
        $(impl Listed for $integer {
            fn list<'a>(&'a self, _: bool, into: &mut Vec<Argument<'a>>) {
                into.push(Argument::Integer(*self as i128));
            }
        })*
    };
}

listed_integers!(u8, u16, u32, u64, usize, i32, i64);

impl Listed for bool {
    fn list<'a>(&'a self, _: bool, into: &mut Vec<Argument<'a>>) {
        into.push(Argument::Integer(i128::from(*self)));
    }
}

impl Listed for f32 {
    fn list<'a>(&'a self, _: bool, into: &mut Vec<Argument<'a>>) {
        into.push(Argument::Float(f64::from(*self)));
    }
}

impl Listed for f64 {
    fn list<'a>(&'a self, _: bool, into: &mut Vec<Argument<'a>>) {
        into.push(Argument::Float(*self));
    }
}

/// A fixed number of values crosses as each value.
macro_rules! listed_arrays {
    ($($value:ty),*) => {
        $(impl<const N: usize> Listed for [$value; N] {
            fn list<'a>(&'a self, written: bool, into: &mut Vec<Argument<'a>>) {
                for value in self {
                    value.list(written, into);
                }
            }
        })*
    };
}

listed_arrays!(u32, u64, f32, f64);

/// A set of axes crosses as one word, bit `k` set for axis `k` (`hlse::primitives`).
impl Listed for &[usize] {
    fn list<'a>(&'a self, _: bool, into: &mut Vec<Argument<'a>>) {
        let word = self
            .iter()
            .filter(|&&axis| axis < u64::BITS as usize)
            .fold(0_u64, |word, &axis| word | (1 << axis));
        into.push(Argument::Integer(i128::from(word)));
    }
}

/// An element type crosses as its ABI number ([`crate::abi::ElementType`]).
impl Listed for tensor::DType {
    fn list<'a>(&'a self, _: bool, into: &mut Vec<Argument<'a>>) {
        // An element type the ABI numbers none of crosses as a number no element type has, which
        // the kernel refuses.
        let number = crate::abi::ElementType::try_from(*self).map_or(-1, |element| element as i128);
        into.push(Argument::Integer(number));
    }
}

/// Implements [`Listed`] for fieldless enumerations: an enumerator crosses as its number, its
/// position in the enumeration's declaration, which the package's declaration of the operator
/// numbers alike.
#[macro_export]
macro_rules! listed_enumerations {
    ($($enumeration:ty),* $(,)?) => {
        $(impl $crate::Listed for $enumeration {
            fn list<'a>(&'a self, _: bool, into: &mut Vec<$crate::Argument<'a>>) {
                into.push($crate::Argument::Integer(*self as i128));
            }
        })*
    };
}

/// The kernels of the packages a computation in progress computes with, in which a call of the
/// base resolves its kernel ([`crate::call`]): the module registry of a generation's deployment
/// module over its built-in packages' module, the registry the computation's model resolves its
/// own calls in.
///
/// The base computes every operator through it, so a kernel is a package's and an edit of it is a
/// change of module, whichever side of the module boundary calls it.
pub trait Packages: Send + Sync {
    /// Launches the kernel registered at the most specific path that covers `key` over
    /// `arguments`, the tensors lent to the kernel for the call alone, and returns the path the
    /// kernel is registered at. `extents` states what the call writes of its written tensors
    /// when it writes part of them ([`Args::extents`]), which a comparison of the call keeps and
    /// compares alone.
    ///
    /// # Errors
    ///
    /// [`Error::Unsupported`] when no kernel covers `key`, or the kernel's refusal.
    fn launch(
        &self,
        key: &str,
        arguments: &[Argument<'_>],
        extents: Option<&dyn Extents>,
    ) -> Result<String>;
}

struct PackageStack {
    next_token: u64,
    stack: Vec<(u64, Arc<dyn Packages>)>,
}

thread_local! {
    /// The packages the computation in progress on this thread computes with, innermost last.
    static PACKAGES: std::cell::RefCell<PackageStack> = const {
        std::cell::RefCell::new(PackageStack {
            next_token: 0,
            stack: Vec::new(),
        })
    };
}

/// Keeps the packages [`enter`] entered current on this thread; dropping it removes its own entry
/// (safe even if guards drop out of order or during TLS teardown).
#[must_use = "the packages are current only until the guard drops"]
pub struct Entered {
    token: u64,
    /// The guard stays on the thread whose stack it removes from (a raw pointer is neither `Send`
    /// nor `Sync`).
    _thread: std::marker::PhantomData<*const ()>,
}

impl Drop for Entered {
    fn drop(&mut self) {
        let _ = PACKAGES.try_with(|entered| {
            if let Ok(mut state) = entered.try_borrow_mut()
                && let Some(pos) = state.stack.iter().rposition(|(t, _)| *t == self.token)
            {
                state.stack.remove(pos);
            }
        });
    }
}

/// Makes `packages` the packages the calls on this thread resolve in until the guard drops: what a
/// computation (a model's forward, its loading) enters for the calls it and the base make on its
/// behalf. Guards nest as scopes do, so a computation inside another (the reference side of a
/// compared call) resolves in its own packages and returns the outer one's.
pub fn enter(packages: Arc<dyn Packages>) -> Entered {
    let token = PACKAGES.with(|entered| {
        let mut state = entered.borrow_mut();
        state.next_token = state.next_token.wrapping_add(1);
        let token = state.next_token;
        state.stack.push((token, packages));
        token
    });
    Entered {
        token,
        _thread: std::marker::PhantomData,
    }
}

/// The packages calls on this thread resolve in, innermost first entered last ([`enter`]).
pub(crate) fn current_packages() -> Option<Arc<dyn Packages>> {
    PACKAGES
        .try_with(|entered| entered.borrow().stack.last().map(|(_, p)| Arc::clone(p)))
        .ok()
        .flatten()
}

/// `name` and `path` joined by `/`, or `name` alone for an empty path.
pub(crate) fn join(name: &str, path: &str) -> String {
    if path.is_empty() {
        name.to_owned()
    } else {
        format!("{name}/{path}")
    }
}
