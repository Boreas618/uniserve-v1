//! Generic content-keyed context execution and prefill staging for [`super::StepRunner`].
//!
//! Replaces separate vision runners and hardcoded feature/coordinate buffers with one
//! declaration-driven [`ContentState`] derived purely from a model's `Context::content()` fields.
//! On write steps (`encode`), the base decodes the input's container (the client's bytes, as
//! `Processor::render` stated them) through its media backend into a host frame `[height, width,
//! 3]` of 8-bit RGB, views each declared field directly inside the rank's [`BufferMemory`] block,
//! and passes both to `Model::forward("encode")`, whose kernels prepare the frame on the device.
//! On read steps (`prefill`), each block's fields are copied into fixed-address device staging
//! tensors (suitable for CUDA graph replay) alongside a `[tokens, 1]` U8 validity mask.

use std::borrow::Cow;
use std::collections::HashSet;
use std::sync::Arc;
use std::time::Instant;

use evoserve::objects::MediaObject as _;
use nn::ContentBatch;
use ops::allocator::ALIGNMENT;
use platform::Stream;
use tensor::{DType, Device, Tensor};

use crate::batch::{Batch, BatchOutput, Rows, TimingCounters, VisionRows};
use crate::error::{Error, Result};
use crate::memory::allocation::Storage;
use crate::memory::buffers::{BufferMemory, UNIT_BYTES};
use crate::memory::context::StateField;
use crate::memory::tables::{BlockCopy, BlockTables};
use crate::package::PackageModel;
use crate::package::media::HostMedia;
use crate::runner::{DeviceCopy, address, issue, performed, refused, settle};

/// The `(operator, key)` of each kernel a profile run launched.
type LaunchKeys = Vec<(Cow<'static, str>, String)>;

/// The distinct `(dtype, merged rank)` layouts a profile run wrote.
type WrittenLayouts = HashSet<(DType, usize)>;

/// Default concurrent content entries sized into a rank's content buffer region.
const ENTRIES: u64 = 8;

/// Generic content-keyed context state attached to [`super::StepRunner`].
#[derive(Clone)]
pub(crate) struct ContentState {
    function: String,
    memory: Arc<BufferMemory>,
    class: u8,
    fields: Vec<StateField>,
    tensors: Vec<(String, Tensor)>,
    marks: Tensor,
    storage: Option<Arc<Storage>>,
    tokens: usize,
    marked: bool,
    copied: bool,
}

/// Byte offsets of each declared field tensor `[tokens, ...dims]` and the trailing `[tokens, 1]`
/// U8 mask, plus total aligned byte size.
fn layout_offsets(tokens: usize, fields: &[StateField]) -> Result<(Vec<u64>, u64, u64)> {
    let mut offsets = Vec::with_capacity(fields.len());
    let mut bytes = 0u64;
    for field in fields {
        let entry = field.bytes()?;
        offsets.push(bytes);
        bytes += (tokens as u64 * entry).next_multiple_of(ALIGNMENT);
    }
    let marks = bytes;
    bytes += (tokens as u64).next_multiple_of(ALIGNMENT);
    Ok((offsets, marks, bytes))
}

/// Slot of the call whose row holds every token of `block`.
fn holder(rows: &Rows, block: &VisionRows) -> Result<u32> {
    let (first, end) = (
        i64::from(block.token),
        i64::from(block.token) + i64::from(block.rows),
    );
    rows.query_offsets
        .windows(2)
        .position(|row| i64::from(row[0]) <= first && first < end && end <= i64::from(row[1]))
        .and_then(|row| {
            rows.calls
                .iter()
                .find(|call| call.rows.contains(&(row as u32)))
        })
        .map(|call| call.slot)
        .ok_or_else(|| {
            Error::Invalid(format!(
                "a content block of tokens {first}..{end} lies in no one row of a call"
            ))
        })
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

    /// Bytes of one content output of `rows` rows.
    pub(crate) fn output_bytes(model: &PackageModel, rows: u32) -> Result<u64> {
        let per_row = u64::from(Self::row_bytes(model));
        if per_row == 0 || rows == 0 {
            return Err(Error::Invalid(
                "cannot size content output without a content context and positive row bound"
                    .into(),
            ));
        }
        Ok(u64::from(rows) * per_row)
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

    /// Device units required by the content buffer region for blocks up to `rows` rows.
    pub(crate) fn region_units(model: &PackageModel, rows: u32) -> Result<u32> {
        let per_row = u64::from(Self::row_bytes(model));
        if per_row == 0 || rows == 0 {
            return Err(Error::Invalid(
                "cannot size content region without a content context and positive row bound"
                    .into(),
            ));
        }
        let units = (u64::from(rows) * per_row).div_ceil(UNIT_BYTES) * ENTRIES;
        u32::try_from(units).map_err(|_| {
            Error::Invalid(format!(
                "a region of {units} units of content outputs exceeds session capacity"
            ))
        })
    }

    /// Bytes of device storage needed for fixed prefill staging buffers up to `tokens` tokens.
    pub(crate) fn staging_bytes(model: &PackageModel, tokens: usize) -> Result<u64> {
        let Some(fields) = declared_fields(model) else {
            return Ok(0);
        };
        Ok(layout_offsets(tokens, fields)?.2)
    }

    /// Allocates fixed-address staging tensors over `stream`'s device (or meta tensors when `None`)
    /// for all fields declared by `model`'s content-keyed context.
    pub(crate) fn new(
        model: &PackageModel,
        tokens: usize,
        stream: Option<&Stream>,
        memory: Arc<BufferMemory>,
        class: u8,
    ) -> Result<Self> {
        let function = Self::function_name(model)
            .ok_or_else(|| Error::Invalid("model declares no content-keyed context".into()))?;
        let fields = declared_fields(model)
            .ok_or_else(|| Error::Invalid("model declares no content-keyed context".into()))?
            .to_vec();
        let (offsets, marks_offset, bytes) = layout_offsets(tokens, &fields)?;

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
        for (field, offset) in fields.iter().zip(offsets) {
            let mut dims = Vec::with_capacity(1 + field.dims.len());
            dims.push(tokens);
            dims.extend_from_slice(&field.dims);
            tensors.push((field.name.clone(), make_tensor(offset, &dims, field.dtype)?));
        }
        let marks = make_tensor(marks_offset, &[tokens, 1], DType::U8)?;

        Ok(Self {
            function,
            memory,
            class,
            fields,
            tensors,
            marks,
            storage,
            tokens,
            marked: false,
            copied: false,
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
        Self::new(
            model,
            self.tokens,
            stream,
            Arc::clone(&self.memory),
            self.class,
        )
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
        Self::new(model, tokens, stream, Arc::clone(&self.memory), self.class)
    }

    /// Builds device-to-device copies for every content block referenced by a prefill batch.
    pub(crate) fn copies(&self, batch: &Batch, tables: &BlockTables) -> Result<Vec<DeviceCopy>> {
        let mut copies = Vec::with_capacity(self.fields.len() * batch.columns.vision.len());
        for block in &batch.columns.vision {
            let slot = holder(&batch.columns.rows, block)?;
            let (token, rows) = (block.token as usize, block.rows as usize);
            let output = (slot, self.class, block.feature);

            let mut byte_offset = 0u64;
            for (field, (_, dst)) in self.fields.iter().zip(&self.tensors) {
                let entry_bytes = field.bytes()?;
                let field_bytes = rows as u64 * entry_bytes;
                let mut dims = Vec::with_capacity(1 + field.dims.len());
                dims.push(rows);
                dims.extend_from_slice(&field.dims);
                let src =
                    self.memory
                        .lend(tables, output, false, byte_offset, &dims, field.dtype)?;
                let dst_slice = dst.narrow(0, token, rows)?;
                copies.push((address(&src)?, address(&dst_slice)?, field_bytes));
                byte_offset += field_bytes;
            }
        }
        Ok(copies)
    }

    /// Clears stale marks, issues staged content copies, and marks active rows on `stream`.
    pub(crate) fn issue(
        &mut self,
        batch: &Batch,
        copies: &[DeviceCopy],
        stream: Option<&Stream>,
    ) -> Result<()> {
        let (Some(stream), Some(_)) = (stream, &self.storage) else {
            return Ok(());
        };
        let marks = address(&self.marks)?;
        // SAFETY: destinations and marks lie inside `self.storage`; sources live until batch end.
        unsafe {
            if self.marked {
                platform::memset_d8(marks, 0, self.tokens, stream)?;
            }
            self.marked = !batch.columns.vision.is_empty();
            issue(copies, Some(stream))?;
            for block in &batch.columns.vision {
                platform::memset_d8(
                    marks + u64::from(block.token),
                    1,
                    block.rows as usize,
                    stream,
                )?;
            }
        }
        Ok(())
    }

    /// Returns narrowed read-only views of all declared content fields and the `[tokens, 1]` mask.
    pub(crate) fn batch(&self, tokens: usize) -> Result<ContentBatch> {
        let mut fields = Vec::with_capacity(self.tensors.len());
        for (name, tensor) in &self.tensors {
            fields.push((name.clone(), tensor.narrow(0, 0, tokens)?));
        }
        Ok(ContentBatch {
            fields,
            marks: self.marks.narrow(0, 0, tokens)?,
        })
    }

    /// Executes a content-encoding batch: decodes each row's container into its frame through
    /// the base's media backend, and lends the frame and direct writable views into its
    /// [`BufferMemory`] block to `Model::forward("encode")`. A container the backend cannot
    /// decode refuses its call alone.
    pub(crate) fn serve_encode(
        &self,
        model: &PackageModel,
        graphs: &crate::runner::graphs::Graphs,
        stream: Option<&Stream>,
        batch: &Batch,
        tables: &BlockTables,
    ) -> Result<BatchOutput> {
        let started = Instant::now();
        if batch.requests.is_empty() {
            return Ok(BatchOutput::default());
        }
        batch.check()?;

        let mut calls = Vec::with_capacity(batch.media.len());
        let mut launched = None;
        for row in &batch.media {
            let (Some(bytes), [position], 0) = (&row.image, row.results.as_slice(), row.reads)
            else {
                return Err(Error::Invalid(format!(
                    "request {} content encode missing payload or output slot",
                    row.request.0
                )));
            };
            let rows = row.frames as usize;
            if rows == 0 {
                calls.push(refused("content encode row count is zero".to_owned()));
                continue;
            }
            let mut field_views = Vec::with_capacity(self.fields.len());
            let mut byte_offset = 0u64;
            let mut lend_err = None;
            for field in &self.fields {
                let entry_bytes = field.bytes()?;
                let mut dims = Vec::with_capacity(1 + field.dims.len());
                dims.push(rows);
                dims.extend_from_slice(&field.dims);
                match self.memory.lend(
                    tables,
                    (row.slot, self.class, *position),
                    true,
                    byte_offset,
                    &dims,
                    field.dtype,
                ) {
                    Ok(view) => {
                        field_views.push((field.name.clone(), view));
                        byte_offset += rows as u64 * entry_bytes;
                    }
                    Err(error) => {
                        lend_err = Some(error.to_string());
                        break;
                    }
                }
            }
            if let Some(reason) = lend_err {
                calls.push(refused(reason));
                continue;
            }

            // The frame the model's encode prepares: the image decoded in this process, within the
            // readers' formats and pixel bound, as interleaved 8-bit RGB rows.
            let (width, height, rgb) = match HostMedia.decode_image(bytes) {
                Ok(decoded) => decoded,
                Err(error) => {
                    calls.push(refused(format!("decoding the content input: {error}")));
                    continue;
                }
            };
            launched.get_or_insert_with(Instant::now);
            let payload =
                Tensor::from_slice(&rgb, (height as usize, width as usize, 3), &Device::Cpu)?;
            // The staging the eager run moves host tensors through: the frame, and room for the
            // small tensors the encode computes on the host (filters, coordinates).
            let staging_bytes = rgb
                .len()
                .saturating_mul(2)
                .saturating_add(4 * 1024 * 1024)
                .next_multiple_of(4096);
            let run = graphs.run_eager(staging_bytes, || {
                let _packages = ops::packages::enter(model.packages());
                model.encode_content(&payload, &field_views)
            });
            match run {
                Ok(()) => calls.push(performed()),
                Err(error) => calls.push(refused(error.to_string())),
            }
        }
        settle(stream)?;

        let launched = launched.unwrap_or_else(Instant::now);
        Ok(BatchOutput {
            calls,
            timing: TimingCounters {
                host_us: launched.duration_since(started).as_micros() as u64,
                device_us: launched.elapsed().as_micros() as u64,
                ..TimingCounters::default()
            },
            forward_stats: None,
        })
    }

    pub(crate) fn holds(&self, region: u8) -> bool {
        self.memory.holds(region)
    }

    pub(crate) fn copy(
        &mut self,
        copies: &[BlockCopy],
        stream: Option<&Stream>,
    ) -> Result<Vec<BlockCopy>> {
        let (media, others): (Vec<BlockCopy>, Vec<BlockCopy>) =
            copies.iter().cloned().partition(|copy| {
                let holds = |page: &storage::runtime::Page| {
                    u8::try_from(page.arena).is_ok_and(|region| self.memory.holds(region))
                };
                !copy.pages.is_empty()
                    && copy.pages.iter().all(|(from, to)| holds(from) && holds(to))
            });
        if !media.is_empty() {
            self.copied = true;
            self.memory.copy(&media, stream)?;
        }
        Ok(others)
    }

    pub(crate) fn has_pending(&self) -> bool {
        self.copied
    }

    pub(crate) fn settle(&mut self, stream: Option<&Stream>) -> Result<()> {
        if std::mem::take(&mut self.copied)
            && let Some(stream) = stream
        {
            stream.synchronize()?;
        }
        Ok(())
    }
}
