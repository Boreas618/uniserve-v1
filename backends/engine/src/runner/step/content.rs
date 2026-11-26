//! The staging of a model's context keyed by content for [`super::StepRunner`]: the encoder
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

use std::borrow::Cow;
use std::collections::HashSet;
use std::sync::Arc;

use evoserve::objects::MediaObject as _;
use nn::ContentBatch;
use ops::allocator::ALIGNMENT;
use platform::Stream;
use tensor::{DType, Device, Tensor};

use crate::batch::{Batch, VisionRows};
use crate::error::{Error, Result};
use crate::memory::allocation::Storage;
use crate::memory::context::StateField;
use crate::package::PackageModel;
use crate::package::media::HostMedia;
use crate::runner::address;

/// The `(operator, key)` of each kernel a profile run launched.
type LaunchKeys = Vec<(Cow<'static, str>, String)>;

/// The distinct `(dtype, merged rank)` layouts a profile run wrote.
type WrittenLayouts = HashSet<(DType, usize)>;

/// Generic content-keyed context state attached to [`super::StepRunner`].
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
    ) -> Result<(LaunchKeys, WrittenLayouts)> {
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
            let view =
                unsafe { ops::external(0, tensor::Shape::from(dims), field.dtype, &ops::meta()) }?;
            field_views.push((field.name.clone(), view));
        }
        let payload = Tensor::from_slice(&[] as &[u8], 0, &Device::Cpu)?;
        let context = ops::Context::meta(None);
        context.set_kernels(Arc::clone(generation));
        let _guard = context.enter();
        let _packages = ops::packages::enter(model.packages());
        context.record_launches();
        model.encode_content(&payload, &field_views)?;
        let keys = context
            .take_launches()
            .into_iter()
            .map(|(operator, key, ..)| (operator, key))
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

    /// Allocates fixed-address staging tensors over `stream`'s device (or meta tensors when `None`)
    /// for all fields declared by `model`'s content-keyed context.
    pub(crate) fn new(
        model: &PackageModel,
        tokens: usize,
        stream: Option<&Stream>,
    ) -> Result<Self> {
        let function = Self::function_name(model)
            .ok_or_else(|| Error::Invalid("model declares no content-keyed context".into()))?;
        let fields = declared_fields(model)
            .ok_or_else(|| Error::Invalid("model declares no content-keyed context".into()))?
            .to_vec();
        let (offsets, marks_offset, spill_offsets, bytes) = layout_offsets(tokens, &fields)?;

        let storage = match stream {
            Some(stream) => {
                let bytes = usize::try_from(bytes)
                    .map_err(|_| Error::Resource("content staging buffer exceeds address space"))?;
                let storage = Storage::linear(stream.device(), bytes)?;
                // SAFETY: `marks_offset..marks_offset + tokens` lies within `storage`.
                unsafe {
                    platform::memset_d8(storage.address() + marks_offset, 0, tokens, stream)
                }?;
                Some(storage)
            }
            None => None,
        };

        let make_tensor = |offset: u64, dims: &[usize], dtype: DType| -> Result<Tensor> {
            let shape = tensor::Shape::from(dims.to_vec());
            match &storage {
                // SAFETY: `storage` is owned by `ContentState` and outlives captured graph replays.
                Some(storage) => unsafe { storage.external(offset as usize, shape, dtype) },
                // SAFETY: meta tensor addresses are never dereferenced.
                None => Ok(unsafe { ops::external(offset, shape, dtype, &ops::meta()) }?),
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
        })
    }

    /// The bytes of device memory the staging takes; zero for staging that holds no device.
    pub(crate) fn bytes_held(&self) -> usize {
        self.storage.as_ref().map_or(0, |storage| storage.bytes())
    }

    /// Staging of the same tokens and fields over memory of its own, its marks clear: what a
    /// detached paired forward reads in place of the runner's (`StepRunner::detach`), whose
    /// marks the serving steps set and clear meanwhile. A paired forward computes no image row,
    /// so its marks stay clear.
    ///
    /// # Errors
    ///
    /// As [`ContentState::new`].
    pub(crate) fn apart(&self, model: &PackageModel, stream: Option<&Stream>) -> Result<Self> {
        Self::new(model, self.tokens, stream)
    }

    /// Reuses this staging buffer when it already fits `tokens`, or allocates a larger one.
    pub(crate) fn with_tokens(
        &self,
        model: &PackageModel,
        tokens: usize,
        stream: Option<&Stream>,
    ) -> Result<Self> {
        if tokens <= self.tokens {
            return Ok(self.clone());
        }
        Self::new(model, tokens, stream)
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
        batch: &Batch,
    ) -> Result<()> {
        let (Some(stream), Some(_)) = (stream, &self.storage) else {
            return Ok(());
        };
        let marks = address(&self.marks)?;
        if self.marked {
            // SAFETY: the marks lie inside `self.storage`, which outlives the stream's work.
            unsafe { platform::memset_d8(marks, 0, self.tokens, stream) }?;
        }
        self.marked = !batch.columns.vision.is_empty();

        for block in &batch.columns.vision {
            self.encode_block(model, graphs, stream, block)
                .map_err(|error| Error::Invalid(format!("batch {}: {error}", batch.id.0)))?;
            // SAFETY: `encode_block` checked that the block's rows lie within the marks.
            unsafe {
                platform::memset_d8(
                    marks + u64::from(block.token),
                    1,
                    block.rows as usize,
                    stream,
                )
            }?;
        }
        Ok(())
    }

    /// Encodes `block`'s image into the staging's rows of the block (see [`ContentState::encode`]):
    /// a whole block straight into them, a partial one into the spill, whose rows of the block
    /// are then copied there on `stream`.
    fn encode_block(
        &self,
        model: &PackageModel,
        graphs: &crate::runner::graphs::Graphs,
        stream: &Stream,
        block: &VisionRows,
    ) -> Result<()> {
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
        // The staging the eager run moves host tensors through: the frame, and room for the
        // small tensors the encode computes on the host (filters, coordinates).
        let staging_bytes = rgb
            .len()
            .saturating_mul(2)
            .saturating_add(4 * 1024 * 1024)
            .next_multiple_of(4096);
        graphs.run_eager(staging_bytes, || {
            let _packages = ops::packages::enter(model.packages());
            model.encode_content(&payload, &views)
        })?;
        if whole {
            return Ok(());
        }

        // The block's rows of the spilled output, into the staging behind the encode.
        for ((_, row, tensor), spilled) in self.tensors.iter().zip(&self.spill) {
            let from = address(&spilled.narrow(0, skip, rows)?)?;
            let to = address(&tensor.narrow(0, token, rows)?)?;
            let bytes = usize::try_from(*row * rows as u64)
                .map_err(|_| Error::Resource("an image block's rows exceed the address space"))?;
            // SAFETY: both ranges lie inside `self.storage`, which outlives the stream's work,
            // and the copy is ordered behind the encode that writes its source.
            unsafe { platform::memcpy_async(to, from, bytes, stream) }?;
        }
        Ok(())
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
