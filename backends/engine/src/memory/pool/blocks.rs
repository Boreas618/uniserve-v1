//! An appended context's memory as the base lends it to a forward.

use tensor::Tensor;

/// One appended context of keys and values as the rank's cache lends it
/// to a forward: every layer's planes over the context's blocks, the block tables of the rows
/// that read them and the attention kernel's workspace.
///
/// A block holds `block_size` positions of every layer; block `b` of layer `l` is entry `[l, b]`
/// of each plane, so a block id addresses a position's keys, values, flags, scales and index keys
/// in every layer at once. The planes are external tensors over the cache's memory, at the same
/// addresses for as long as the cache lives; the tables are the only part a step changes. A
/// kernel reads the layer the model's call names (`nn::functional::paged_attention`) and writes
/// the step's positions, the batch's slot mapping (`nn::functional::kv_write_`).
#[derive(Clone)]
pub struct Blocks {
    /// `[rows, width]` U32: the blocks each row holds in position order, block `0` where it
    /// holds none (the padding block no position is written to).
    pub tables: Tensor,
    /// `[rows, width]` U32, entry for entry of `tables`: non-zero where the step may write the
    /// entry's block (a private block of the row's), zero where it only reads it (a shared
    /// block, one committed or replicated) and on the padding.
    pub writable: Tensor,
    /// Positions of one block.
    pub block_size: u32,
    /// The keys and the values, `[layers, blocks, block_size, kv_heads, head_dim]` each, in the
    /// element type the context stores.
    pub planes: [Tensor; 2],
    /// `[layers, blocks, 1, 1, 1]` U8 of each plane: whether a block of it was written. A reader
    /// reads no block before its flag is raised, and a block's owner resets only what it made.
    pub flags: [Tensor; 2],
    /// `[layers, blocks, 1, 1, 1]` F32 of each plane: each block's scale, present exactly when
    /// the planes are E4M3, which hold a block divided by it.
    pub scales: Option<[Tensor; 2]>,
    /// `[layers, blocks, block_size / ratio, width]`: the index keys of a context whose attention
    /// reads the positions an indexer selects, one key per `ratio` positions of a block, in the
    /// type the model computes in; `None` for a context that keeps none.
    pub index_keys: Option<Tensor>,
    /// `[bytes]` U8: the paged-attention kernel's transient workspace, which the base reserves at
    /// the size the loaded kernel needs. Its head holds the decode's arrival counters, which a
    /// forward clears once before its first layer.
    pub workspace: Tensor,
}

impl Blocks {
    /// The layers of the context.
    pub fn layers(&self) -> usize {
        self.planes[0].dims().first().copied().unwrap_or(0)
    }

    /// The same context, its tables the rows `rows` (`[rows]` U32) of these tables.
    ///
    /// # Errors
    ///
    /// Rows the tables do not hold.
    pub fn gathered(&self, rows: &Tensor) -> nn::Result<Self> {
        Ok(Self {
            tables: self.tables.index_select(rows, 0)?,
            writable: self.writable.index_select(rows, 0)?,
            ..self.clone()
        })
    }

    /// Layer `layer`'s keys and values, `[blocks, block_size, kv_heads, head_dim]` each.
    ///
    /// # Errors
    ///
    /// [`nn::Error::Shape`] for a layer the context does not hold.
    pub fn planes(&self, layer: usize) -> nn::Result<(Tensor, Tensor)> {
        let [key, value] = &self.planes;
        Ok((self.of(key, layer)?, self.of(value, layer)?))
    }

    /// Layer `layer`'s flags of its keys and of its values, `[blocks, 1, 1, 1]` U8 each.
    ///
    /// # Errors
    ///
    /// As [`Self::planes`].
    pub fn flags(&self, layer: usize) -> nn::Result<(Tensor, Tensor)> {
        let [key, value] = &self.flags;
        Ok((self.of(key, layer)?, self.of(value, layer)?))
    }

    /// Layer `layer`'s block scales of its keys and of its values, each present exactly when the
    /// planes are E4M3.
    ///
    /// # Errors
    ///
    /// As [`Self::planes`].
    pub fn scales(&self, layer: usize) -> nn::Result<(Option<Tensor>, Option<Tensor>)> {
        match &self.scales {
            Some([key, value]) => Ok((Some(self.of(key, layer)?), Some(self.of(value, layer)?))),
            None => Ok((None, None)),
        }
    }

    /// Layer `layer`'s index keys, `[blocks, block_size / ratio, width]`, for a context that
    /// keeps them.
    ///
    /// # Errors
    ///
    /// As [`Self::planes`].
    pub fn index_keys(&self, layer: usize) -> nn::Result<Option<Tensor>> {
        self.index_keys
            .as_ref()
            .map(|keys| self.of(keys, layer))
            .transpose()
    }

    /// Layer `layer` of `field`, a tensor of every layer.
    fn of(&self, field: &Tensor, layer: usize) -> nn::Result<Tensor> {
        if layer >= self.layers() {
            return Err(nn::Error::shape(
                "Blocks",
                format!(
                    "layer {layer} was asked for but the context holds {}",
                    self.layers()
                ),
            ));
        }
        Ok(field.get(layer)?)
    }
}
