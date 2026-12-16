//! The staging of a model's context keyed by content for [`super::super::ModelRunner`]: the encoder
//! outputs of the images a prefill writes, computed by the prefill's own batch.
//!
//! One declaration-driven [`ContentState`] holds, at fixed device addresses (which a captured
//! graph replays), one `[tokens, ...]` tensor per field the model's `Context::content()`
//! declares and a `[tokens, 1]` U8 mask. Before a prefill's forward, on the runner's stream, each
//! image block of the batch ([`VisionRows`]) is encoded straight into the staging at the block's
//! token rows: the base decodes the image's container (the client's bytes, as
//! `Processor::render` stated them) through its media backend into a host frame `[height, width,
//! 3]` of 8-bit RGB and passes it, with the fields' views of those rows, to the model's encode
//! (`Model::forward("encode")`), whose kernels prepare the frame on the device. The block's rows
//! are then marked, and the forward reads the encoder output in place of the block's tokens. A
//! block that holds only the rows of an output past a cached prefix that ends inside the image
//! is encoded whole into a second set of the fields' tensors, the spill, from which its rows are
//! copied into the staging.
//!
//! An encoder output lives for the batch that computes it: the next batch's encodes overwrite the
//! staging, and its marks are cleared first. A later request reuses an image only through the
//! cached blocks of a prefix that holds it.

use std::cell::RefCell;
use std::collections::{HashMap, HashSet};
use std::sync::Arc;

use hlse::objects::Media as _;
use ops::ContentBatch;
use ops::allocator::ALIGNMENT;
use platform::Stream;
use tensor::{DType, Device, Tensor};

use crate::batch::{ScheduleOutput, VisionRows};
use crate::error::{Error, Result};
use crate::package::PackageModel;
use crate::package::media::HostMedia;
use crate::storage::allocation::Storage;
use crate::storage::context::StateField;

/// The distinct `(dtype, merged rank)` layouts a profile run wrote.
type WrittenLayouts = HashSet<(DType, usize)>;

/// Generic content-keyed context state attached to [`super::super::ModelRunner`].
#[derive(Clone)]
pub(crate) struct ContentState {
    function: String,
    /// Per declared field, its name, the bytes of one row and its `[tokens, ...dims]` staging
    /// tensor, which the forward reads.
    tensors: Vec<(String, u64, Tensor)>,
    /// Per declared field, its `[tokens, ...dims]` spill tensor, which a partial block's whole
    /// encoder output is computed into.
    spill: Vec<Tensor>,
    marks: Tensor,
    storage: Option<Arc<Storage>>,
    tokens: usize,
    marked: bool,
    /// The host bytes an image's encode stages, measured once for each frame size and output
    /// rows ([`ContentState::encode_inputs`]), keyed by `(width, height, encoded rows)`: the
    /// encode's host values depend on those alone.
    inputs: RefCell<HashMap<(u32, u32, u32), u64>>,
}

/// The staging's byte layout over `tokens` rows of `fields`: the offset of each field's staging
/// tensor `[tokens, ...dims]`, of the `[tokens, 1]` U8 mask after them, and of each field's spill
/// tensor after it, and the total aligned byte size.
fn layout_offsets(tokens: usize, fields: &[StateField]) -> Result<(Vec<u64>, u64, Vec<u64>, u64)> {
    // Each field's `[tokens, ...dims]` tensor from byte `bytes` on, each aligned.
    let place = |bytes: &mut u64| -> Result<Vec<u64>> {
        let mut offsets = Vec::with_capacity(fields.len());
        for field in fields {
            offsets.push(*bytes);
            *bytes += (tokens as u64 * field.bytes()?).next_multiple_of(ALIGNMENT);
        }
        Ok(offsets)
    };
    let mut bytes = 0u64;
    let offsets = place(&mut bytes)?;
    let marks = bytes;
    bytes += (tokens as u64).next_multiple_of(ALIGNMENT);
    let spill = place(&mut bytes)?;
    Ok((offsets, marks, spill, bytes))
}

/// Declared fields of the model's content-keyed context, if any.
fn declared_fields(model: &PackageModel) -> Option<&[StateField]> {
    model
        .content_context()
        .and_then(|ctx| ctx.fields.first())
        .map(Vec::as_slice)
        .filter(|fields| !fields.is_empty())
}

impl ContentState {
    /// Function name derived from the model's declared content-keyed context, if any.
    pub(crate) fn function_name(model: &PackageModel) -> Option<String> {
        model
            .content_context()
            .map(|ctx| format!("encode_{}", ctx.name))
    }

    /// The content-encoding function name served by this state.
    pub(crate) fn function(&self) -> &str {
        &self.function
    }

    /// Bytes per row of the model's content-keyed context (`0` when the model declares none).
    pub(crate) fn row_bytes(model: &PackageModel) -> u32 {
        model.content_context().map_or(0, |ctx| {
            u32::try_from(ctx.decl.bytes_per_position).unwrap_or(u32::MAX)
        })
    }

    /// Profiles `model.encode_content` once on the meta device to collect every kernel key
    /// launched by content encoding (such as ViT kernels) so startup compiles them up front.
    pub(crate) fn profile_encode(
        model: &PackageModel,
        generation: &Arc<ops::Generation>,
    ) -> Result<(Vec<ops::LaunchRecord>, WrittenLayouts)> {
        let Some(fields) = declared_fields(model) else {
            return Ok((Vec::new(), HashSet::new()));
        };
        let rows = 4usize;
        let mut field_views = Vec::with_capacity(fields.len());
        for field in fields {
            let mut dims = Vec::with_capacity(1 + field.dims.len());
            dims.push(rows);
            dims.extend_from_slice(&field.dims);
            // SAFETY: meta tensor addresses are never dereferenced.
            let view = ops::meta_at(0, tensor::Shape::from(dims), field.dtype)?;
            field_views.push((field.name.clone(), view));
        }
        let payload = Tensor::from_slice(&[] as &[u8], 0, &Device::Cpu)?;
        let context = ops::Context::meta(None);
        context.set_kernels(Arc::clone(generation));
        // The encode is a call of the model, which resolves its operators in the model's modules.
        let _guard = context.enter();
        context.record_launches();
        model.encode_content(&payload, &field_views)?;
        let keys = context
            .take_launches()
            .into_iter()
            .map(|record| record.key_only())
            .collect();
        let layouts = context.take_written_layouts();
        Ok((keys, layouts))
    }

    /// Bytes of device storage needed for fixed prefill staging buffers up to `tokens` tokens.
    pub(crate) fn staging_bytes(model: &PackageModel, tokens: usize) -> Result<u64> {
        let Some(fields) = declared_fields(model) else {
            return Ok(0);
        };
        Ok(layout_offsets(tokens, fields)?.3)
    }

    /// Allocates fixed-address staging tensors over the device of `device`'s stream, background
    /// work of its capability (or meta tensors when `None`), for all fields declared by `model`'s
    /// content-keyed context.
    pub(crate) fn new(
        model: &PackageModel,
        tokens: usize,
        device: Option<(&platform::Background, &Stream)>,
    ) -> Result<Self> {
        let function = Self::function_name(model)
            .ok_or_else(|| Error::Invalid("model declares no content-keyed context".into()))?;
        let fields = declared_fields(model)
            .ok_or_else(|| Error::Invalid("model declares no content-keyed context".into()))?
            .to_vec();
        let (offsets, marks_offset, spill_offsets, bytes) = layout_offsets(tokens, &fields)?;

        let storage = match device {
            Some((background, stream)) => {
                let bytes = usize::try_from(bytes)
                    .map_err(|_| Error::Resource("content staging buffer exceeds address space"))?;
                let storage = Storage::linear(background, stream.device(), bytes)?;
                let marks = storage.lease().slice(marks_offset, tokens as u64)?;
                drop(platform::fill_u8(&marks, 0, stream)?);
                Some(storage)
            }
            None => None,
        };

        let make_tensor = |offset: u64, dims: &[usize], dtype: DType| -> Result<Tensor> {
            let shape = tensor::Shape::from(dims.to_vec());
            match &storage {
                // SAFETY: `storage` is owned by `ContentState` and outlives captured graph replays.
                Some(storage) => unsafe { storage.external(offset as usize, shape, dtype) },
                // SAFETY: meta tensor addresses are never dereferenced; offsetting from one
                // alignment unit keeps every staging tensor non-null for planning walks.
                None => Ok(ops::meta_at(ALIGNMENT + offset, shape, dtype)?),
            }
        };

        let mut tensors = Vec::with_capacity(fields.len());
        let mut spill = Vec::with_capacity(fields.len());
        for ((field, offset), spilled) in fields.iter().zip(offsets).zip(spill_offsets) {
            let mut dims = Vec::with_capacity(1 + field.dims.len());
            dims.push(tokens);
            dims.extend_from_slice(&field.dims);
            let row = field.bytes()?;
            tensors.push((
                field.name.clone(),
                row,
                make_tensor(offset, &dims, field.dtype)?,
            ));
            spill.push(make_tensor(spilled, &dims, field.dtype)?);
        }
        let marks = make_tensor(marks_offset, &[tokens, 1], DType::U8)?;

        Ok(Self {
            function,
            tensors,
            spill,
            marks,
            storage,
            tokens,
            marked: false,
            inputs: RefCell::new(HashMap::new()),
        })
    }

    /// Reuses this staging buffer when it already fits `tokens`, or allocates a larger one, as
    /// [`ContentState::new`] does over `device`.
    pub(crate) fn with_tokens(
        &self,
        model: &PackageModel,
        tokens: usize,
        device: Option<(&platform::Background, &Stream)>,
    ) -> Result<Self> {
        if tokens <= self.tokens {
            return Ok(self.clone());
        }
        Self::new(model, tokens, device)
    }

    /// Computes `batch`'s image blocks into the staging, on `stream` ahead of the batch's forward:
    /// clears the marks an earlier batch set, encodes each block's image with `model` straight
    /// into the fields' rows of the block (an eager run of `graphs`), and marks those rows. A
    /// batch without image blocks only clears the marks; staging that holds no device does
    /// nothing.
    ///
    /// # Errors
    ///
    /// A block outside the staging's tokens, an image the media backend cannot decode, and the
    /// model's refusal of the encode: the batch fails, since its forward would read no encoder
    /// output for the block.
    pub(crate) fn encode(
        &mut self,
        model: &PackageModel,
        graphs: &crate::runner::graphs::Graphs,
        stream: Option<&Stream>,
        batch: &ScheduleOutput,
    ) -> Result<()> {
        let (Some(stream), Some(_)) = (stream, &self.storage) else {
            return Ok(());
        };
        let marks = crate::runner::span(&self.marks, self.tokens as u64)?;
        let mut issued = platform::Event::recording(stream);
        if self.marked {
            issued.join(platform::fill_u8(&marks, 0, stream)?)?;
        }
        self.marked = !batch.columns.vision.is_empty();

        for block in &batch.columns.vision {
            issued.join(
                self.encode_block(model, graphs, stream, block)
                    .map_err(|error| Error::Invalid(format!("batch {}: {error}", batch.id.0)))?,
            )?;
            // `encode_block` checked that the block's rows lie within the marks.
            let rows = marks.slice(u64::from(block.token), u64::from(block.rows))?;
            issued.join(platform::fill_u8(&rows, 1, stream)?)?;
        }
        Ok(())
    }

    /// The page-locked bytes the encodes of `batch`'s image blocks carve from the rank's
    /// reservation: each block's eager run stages its encode's host values
    /// ([`ContentState::encode_inputs`]), as [`crate::runner::graphs::Graphs::run_eager`] carves
    /// for them, and the blocks' runs may all be in flight at once. Zero for staging that holds
    /// no device. What the worker reserves for the batch before its first turn
    /// ([`crate::runner::Runner::staging`]).
    ///
    /// A block whose image cannot be probed, or whose measuring encode the model refuses, stages
    /// nothing: its step refuses the batch at the same probe or encode before it carves.
    pub(crate) fn staging(
        &self,
        model: &PackageModel,
        graphs: &crate::runner::graphs::Graphs,
        batch: &ScheduleOutput,
    ) -> u64 {
        if self.storage.is_none() {
            return 0;
        }
        batch
            .columns
            .vision
            .iter()
            .filter_map(|block| self.encode_inputs(model, graphs, block).ok())
            .map(|inputs| graphs.eager_staging(inputs))
            .fold(0, u64::saturating_add)
    }

    /// The host bytes the encode of `block`'s image stages: the frame, decoded at the size its
    /// header states, and the small tensors the encode computes from it, laid out as the eager
    /// run lays its copies. Measured by the encode itself under the meta context that states a
    /// forward's host values ([`crate::runner::graphs::Graphs::eager_inputs`]), over a frame
    /// and output rows of the block's sizes, once for each such size; nothing is decoded or
    /// launched, and no driver is called.
    ///
    /// # Errors
    ///
    /// An image the media backend cannot probe, or the model's refusal of the measuring encode.
    fn encode_inputs(
        &self,
        model: &PackageModel,
        graphs: &crate::runner::graphs::Graphs,
        block: &VisionRows,
    ) -> Result<u64> {
        let facts = media::probe::probe_image(&block.image)
            .map_err(|error| Error::Invalid(format!("probing an image block's image: {error}")))?;
        let key = (facts.width, facts.height, block.encoded);
        if let Some(inputs) = self.inputs.borrow().get(&key) {
            return Ok(*inputs);
        }

        // A frame of the image's size and the fields' views of the encode's output rows, as the
        // eager run passes them; their values do not change what the encode stages.
        let frame = (facts.height as usize, facts.width as usize, 3);
        let payload = Tensor::zeros(frame, DType::U8, &Device::Cpu)?;
        let mut views = Vec::with_capacity(self.tensors.len());
        for (name, _, tensor) in &self.tensors {
            let mut dims = tensor.dims().to_vec();
            dims[0] = block.encoded as usize;
            views.push((name.clone(), ops::meta_tensor(dims, tensor.dtype())?));
        }
        let inputs =
            graphs.eager_inputs(model.packages(), || model.encode_content(&payload, &views))?;

        self.inputs.borrow_mut().insert(key, inputs);
        Ok(inputs)
    }

    /// Encodes `block`'s image into the staging's rows of the block (see [`ContentState::encode`]):
    /// a whole block straight into them, a partial one into the spill, whose rows of the block
    /// are then copied there on `stream`; returns those copies.
    fn encode_block(
        &self,
        model: &PackageModel,
        graphs: &crate::runner::graphs::Graphs,
        stream: &Stream,
        block: &VisionRows,
    ) -> Result<platform::Event<platform::Recording>> {
        let (token, rows) = (block.token as usize, block.rows as usize);
        let (skip, encoded) = (block.skip as usize, block.encoded as usize);
        if rows == 0 || token + rows > self.tokens || skip + rows > encoded || encoded > self.tokens
        {
            return Err(Error::Invalid(format!(
                "an image block of tokens {token}..{}, rows {skip}..{} of an output of {encoded}, \
                 lies outside the {} tokens of the content staging",
                token + rows,
                skip + rows,
                self.tokens
            )));
        }
        // The fields' views the encode writes: the block's rows of the staging for a whole
        // block, the spill's first rows for a partial one.
        let whole = skip == 0 && rows == encoded;
        let mut views = Vec::with_capacity(self.tensors.len());
        for ((name, _, tensor), spilled) in self.tensors.iter().zip(&self.spill) {
            let view = match whole {
                true => tensor.narrow(0, token, rows)?,
                false => spilled.narrow(0, 0, encoded)?,
            };
            views.push((name.clone(), view));
        }

        // The frame the model's encode prepares: the image decoded in this process, within the
        // readers' formats and pixel bound, as interleaved 8-bit RGB rows.
        let (width, height, rgb) = HostMedia
            .decode_image(&block.image)
            .map_err(|error| Error::Invalid(format!("decoding an image block's image: {error}")))?;
        let payload = Tensor::from_slice(&rgb, (height as usize, width as usize, 3), &Device::Cpu)?;
        // The staging the eager run moves host tensors through: exactly what the encode of a
        // frame of this size stages, measured when the worker reserved the batch's staging
        // ([`ContentState::staging`]).
        let staging_bytes = usize::try_from(self.encode_inputs(model, graphs, block)?)
            .map_err(|_| Error::Resource("an image's staging exceeds the address space"))?;
        graphs.run_eager(model.packages(), staging_bytes, || {
            model.encode_content(&payload, &views)
        })?;
        let mut issued = platform::Event::recording(stream);
        if whole {
            return Ok(issued);
        }

        // The block's rows of the spilled output, into the staging behind the encode that
        // writes them.
        for ((_, row, tensor), spilled) in self.tensors.iter().zip(&self.spill) {
            let bytes = *row * rows as u64;
            let from = crate::runner::span(&spilled.narrow(0, skip, rows)?, bytes)?;
            let to = crate::runner::span(&tensor.narrow(0, token, rows)?, bytes)?;
            platform::trace::try_step_outputs(stream, &[&from])?;
            issued.join(platform::copy(&to, &from, stream)?)?;
        }
        Ok(issued)
    }

    /// Returns narrowed read-only views of all declared content fields and the `[tokens, 1]` mask.
    pub(crate) fn batch(&self, tokens: usize) -> Result<ContentBatch> {
        let mut fields = Vec::with_capacity(self.tensors.len());
        for (name, _, tensor) in &self.tensors {
            fields.push((name.clone(), tensor.narrow(0, 0, tokens)?));
        }
        Ok(ContentBatch {
            fields,
            marks: self.marks.narrow(0, 0, tokens)?,
        })
    }
}
