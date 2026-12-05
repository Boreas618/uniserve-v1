//! An appended context's memory as the base lends it to a forward.

use std::sync::Arc;

use tensor::{DType, Tensor};

use super::arena::View;
use super::layout::Appended;
use crate::error::{Error, Result};

/// One appended context as the rank's arena lends it to a forward: the arena its pages lie in,
/// every layer's page table of the rows that read it, their writable bits, the per-page state
/// of its fields and the attention kernel's workspace.
///
/// A block holds `positions` positions of every layer, layer `l`'s in the page `tables[l, r, p]`
/// names for block `p` of row `r`: the page's index in the arena at the class's alignment. A
/// field of every page is one view of the arena ([`Blocks::field`]), so a kernel reads layer
/// `l`'s entries through that view and the layer's table, and writes the step's positions
/// through the layer's slot column (`nn::TokenBatch::slot_mapping`). The views are over the
/// arena's memory, at the same addresses for as long as the arena lives; the tables are the only
/// part a step changes.
#[derive(Clone)]
pub struct Blocks {
    /// How a page of the context is laid out.
    pub layout: Arc<Appended>,
    /// The positions of one block.
    pub positions: u32,
    /// `[layers, rows, width]` U32: each layer's pages of the blocks each row holds, in position
    /// order, `u32::MAX` where it holds none.
    pub tables: Tensor,
    /// `[rows, width]` U32, entry for entry of a layer's table: non-zero where the step may write
    /// the block (a private block of the row's), zero where it only reads it (a shared block, one
    /// committed or replicated) and where it holds none.
    pub writable: Tensor,
    /// The arena every field is a view of: one view every layer's table addresses.
    arena: Vec<View>,
    /// `[indices]` U8, by page index at the class's alignment: whether a page was written. A
    /// writer raises the flag of every page it writes into.
    pub written: Tensor,
    /// `[indices]` F32 of each field stored in E4M3, by page index, in the fields' order: each
    /// page's scale, which its entries were divided by; `None` for every other field.
    pub scales: Vec<Option<Tensor>>,
    /// Whether kernel write access to `written` and `scales` (`pool_scales`) is removed because
    /// the class uses [`super::per_page::PerPageStrategy::Compact`] (`table_ro`).
    pub written_read_only: bool,
    /// `[bytes]` U8: the paged-attention kernel's transient workspace, which the base reserves at
    /// the size the loaded kernel needs. Its head holds the decode's arrival counters, which a
    /// forward clears once before its first layer.
    pub workspace: Tensor,
    /// `[layers, tokens]` U32: the cache slot each of a step's tokens writes in each layer,
    /// `u32::MAX` for none, as `prepare_inputs` stated it for the step in progress; `None`
    /// outside a step.
    pub slots: Option<Tensor>,
    /// `[layers, tokens, entry]` F32 of each field stored in E4M3, in the fields' order, in a step
    /// of a stride above one: the step's entries, each token's unquantized entry of every layer,
    /// which the field's writer keeps for the step's drafts and the commit writes the standing
    /// ones from (`hlse::progress::CommitEntries`); `None` for every other field, and empty
    /// outside such a step.
    pub entries: Vec<Option<Tensor>>,
}

impl Blocks {
    /// The context of `layout` over `arena`, with the given tables, per-page state and workspace.
    pub(crate) fn new(
        (layout, positions): (Arc<Appended>, u32),
        arena: Vec<View>,
        (tables, writable): (Tensor, Tensor),
        (written, scales, written_read_only): (Tensor, Vec<Option<Tensor>>, bool),
        workspace: Tensor,
    ) -> Self {
        Self {
            layout,
            positions,
            tables,
            writable,
            arena,
            written,
            scales,
            written_read_only,
            workspace,
            slots: None,
            entries: Vec::new(),
        }
    }

    /// The layers of the context.
    pub fn layers(&self) -> usize {
        self.layout.layers as usize
    }

    /// The view layer `layer` addresses its pages in.
    fn view(&self, layer: usize) -> Result<View> {
        match self.arena.as_slice() {
            [view] => Ok(view.clone()),
            views => views.get(layer).cloned().ok_or_else(|| {
                Error::Invalid(format!(
                    "the appended context {} is lent views of {} layers, not of layer {layer}",
                    self.layout.name,
                    views.len()
                ))
            }),
        }
    }

    /// The same context, its tables the rows `rows` (`[rows]` U32) of these tables.
    ///
    /// # Errors
    ///
    /// Rows the tables do not hold.
    pub fn gathered(&self, rows: &Tensor) -> nn::Result<Self> {
        Ok(Self {
            tables: self.tables.index_select(rows, 1)?,
            writable: self.writable.index_select(rows, 0)?,
            slots: None,
            entries: Vec::new(),
            ..self.clone()
        })
    }

    /// The same context for the rows `rows` and the tokens `tokens` of a step cut into parts:
    /// the part's rows of its tables and the part's tokens of its slots.
    ///
    /// # Errors
    ///
    /// Rows or tokens the context does not hold.
    pub fn part(
        &self,
        rows: std::ops::Range<usize>,
        tokens: std::ops::Range<usize>,
    ) -> nn::Result<Self> {
        Ok(Self {
            tables: self.tables.narrow(1, rows.start, rows.len())?,
            writable: self.writable.narrow(0, rows.start, rows.len())?,
            slots: self
                .slots
                .as_ref()
                .map(|slots| slots.narrow(1, tokens.start, tokens.len()))
                .transpose()?,
            entries: self
                .entries
                .iter()
                .map(|entries| {
                    entries
                        .as_ref()
                        .map(|entries| entries.narrow(1, tokens.start, tokens.len()))
                        .transpose()
                })
                .collect::<std::result::Result<_, _>>()?,
            ..self.clone()
        })
    }

    /// Layer `layer`'s page table, `[rows, width]` U32.
    ///
    /// # Errors
    ///
    /// A layer the context does not keep.
    pub fn table(&self, layer: usize) -> nn::Result<Tensor> {
        if layer >= self.layers() {
            return Err(nn::Error::Unsupported(format!(
                "the appended context {} keeps {} layers, not layer {layer}",
                self.layout.name,
                self.layers()
            )));
        }
        Ok(self.tables.get(layer)?)
    }

    /// Field `name` of every page of the view layer `layer` addresses, `[indices, page / every,
    /// ..extents]` in the element type the arena stores it in, its pages at the stride of the
    /// class's alignment (`hlse::context::Pages::blocks`), with the written flag of each of
    /// those pages and the field's scale of each when it is stored in E4M3, `[indices]` each:
    /// the layer's table picks its own pages of them.
    ///
    /// # Errors
    ///
    /// A field the context does not declare, a layer it is lent no view of, or a field whose
    /// element type does not divide the alignment.
    pub fn field(&self, layer: usize, name: &str) -> Result<(Tensor, Tensor, Option<Tensor>)> {
        self.viewed(layer, name, false)
    }

    /// [`Blocks::field`] with each entry's extents flattened, `[indices, page / every, entry]`:
    /// the view an operator that moves whole entries reads (`compact_entries`).
    ///
    /// # Errors
    ///
    /// As [`Blocks::field`].
    pub fn entries(&self, layer: usize, name: &str) -> Result<(Tensor, Tensor, Option<Tensor>)> {
        self.viewed(layer, name, true)
    }

    /// The view of [`Blocks::field`], its entries' extents flattened when `flat`.
    fn viewed(
        &self,
        layer: usize,
        name: &str,
        flat: bool,
    ) -> Result<(Tensor, Tensor, Option<Tensor>)> {
        let arena = self.view(layer)?;
        let index = self
            .layout
            .parts
            .iter()
            .position(|part| part.name == name)
            .ok_or_else(|| {
                Error::Invalid(format!(
                    "the appended context {} keeps no field `{name}`",
                    self.layout.name
                ))
            })?;
        let part = &self.layout.parts[index];
        let element = ops::abi::bytes(part.dtype)
            .filter(|size| *size > 0)
            .ok_or_else(|| {
                Error::Invalid(format!(
                    "the field `{name}` holds elements of no whole-byte width"
                ))
            })?;
        if !self.layout.align.is_multiple_of(element) || !part.offset.is_multiple_of(element) {
            return Err(Error::Invalid(format!(
                "the field `{name}` of {}-byte elements at byte {} of pages aligned at {}",
                element, part.offset, self.layout.align
            )));
        }

        // Every page index whose field ends inside the arena's view.
        let end = part.offset + part.bytes;
        let indices = match arena.bytes() {
            bytes if bytes >= end => ((bytes - end) / self.layout.align + 1) as usize,
            _ => 0,
        };
        let mut shape = vec![indices, part.entries(self.positions)];
        match flat {
            true => shape.push(part.dims.iter().product()),
            false => shape.extend(part.dims.iter().copied()),
        }
        let mut strides = vec![0; shape.len()];
        let mut stride = 1;
        for axis in (1..shape.len()).rev() {
            strides[axis] = stride;
            stride *= shape[axis];
        }
        strides[0] = (self.layout.align / element) as usize;

        let view = arena.strided(part.offset, &shape, &strides, part.dtype)?;

        // The per-page state of the view's pages: the arena's page indices from the view's first.
        let first = (arena.offset() / self.layout.align) as usize;
        let narrowed = |state: &Tensor| -> Result<Tensor> { Ok(state.narrow(0, first, indices)?) };
        let written = narrowed(&self.written)?;
        let scale = self
            .scales
            .get(index)
            .cloned()
            .flatten()
            .map(|scales| narrowed(&scales))
            .transpose()?;
        Ok((view, written, scale))
    }

    /// Layer `layer`'s step entries of field `name` ([`Blocks::entries`]), `[tokens, ..extents]`
    /// F32; `None` for a field not stored in E4M3 or outside a step of a stride above one.
    ///
    /// # Errors
    ///
    /// A field the context does not declare, or a layer it does not keep.
    pub fn step_entries(&self, layer: usize, name: &str) -> Result<Option<Tensor>> {
        let index = self
            .layout
            .parts
            .iter()
            .position(|part| part.name == name)
            .ok_or_else(|| {
                Error::Invalid(format!(
                    "the appended context {} keeps no field `{name}`",
                    self.layout.name
                ))
            })?;
        let Some(Some(entries)) = self.entries.get(index) else {
            return Ok(None);
        };
        if layer >= self.layers() {
            return Err(Error::Invalid(format!(
                "the appended context {} keeps {} layers, not layer {layer}",
                self.layout.name,
                self.layers()
            )));
        }
        let part = &self.layout.parts[index];
        let tokens = entries.dims()[1];
        let shape = [&[tokens][..], part.dims.as_slice()].concat();
        Ok(Some(entries.get(layer)?.reshape(shape.as_slice())?))
    }

    /// Whether field `name` is stored in E4M3.
    pub fn scaled(&self, name: &str) -> bool {
        self.layout
            .part(name)
            .is_some_and(|part| part.dtype == DType::F8E4M3)
    }
}
