//! Weight loader and module-scoped [`VarBuilder`].

use std::borrow::Cow;
use std::fmt;

use half::{bf16, f16};
use tensor::{CpuStorage, DType, Shape, Storage, Tensor};

use super::super::checkpoint::{Checkpoint, FileIdentity, TensorLocation};
use super::super::format::{Declaration, Nvfp4Names, Representation, Scheme};
use super::super::shards::{dim, last, numel};
use super::store::{
    PartBlock, Provenance, RetainedWeights, Span, WeightKey, WeightLayout, WeightSource,
    stored_bytes,
};
use crate::error::{Error, Result};

/// The shape of `dims`, which are element counts a file's header or a module's widths gave.
pub(crate) fn extents(dims: &[u64]) -> Shape {
    Shape::from(
        dims.iter()
            .map(|extent| *extent as usize)
            .collect::<Vec<_>>(),
    )
}

/// The boundary between a checkpoint and retained storage: converts a weight once and publishes
/// it.
///
/// A loader reads each weight's payload, converts it and publishes it to its
/// [`RetainedWeights`] store, unless the store already holds the weight's key: then it reads
/// nothing. What a load is follows from the store: a device's retained storage, the CPU's
/// ([`CpuWeights`]), or a profile run's ([`MetaWeights`]), which holds every key and so makes a
/// load that reads no weight's payload. Every refusal a load decides from a tensor's name,
/// element type or extents is the same over every store; a refusal that depends on a weight's
/// values (an all-zero matrix asked to hold a value) is made where its bytes are produced.
pub struct WeightLoader<'a> {
    /// The checkpoint the weights come from.
    checkpoint: &'a Checkpoint,
    /// Where the weights go.
    store: &'a dyn RetainedWeights,
    /// The element type every weight is read as unless the model pins another: the launch's
    /// explicit choice, or `None` for the checkpoint's own.
    dtype: Option<DType>,
    /// How the checkpoint stores its weights: what it declares, resolved against its shards;
    /// dense until a model [`declares`](WeightLoader::declare) one.
    representation: Representation,
}

impl<'a> WeightLoader<'a> {
    /// A loader over `checkpoint` publishing to `store`.
    ///
    /// `dtype` is the launch's explicit element type; with none, a weight keeps the checkpoint's
    /// representation. What a projection is converted to is its stage's declaration's
    /// ([`Self::declare`], [`Declaration::converted`]).
    pub fn new(
        checkpoint: &'a Checkpoint,
        store: &'a dyn RetainedWeights,
        dtype: Option<DType>,
    ) -> Self {
        Self {
            checkpoint,
            store,
            dtype,
            representation: Representation::dense(),
        }
    }

    /// The checkpoint this loader reads.
    pub fn checkpoint(&self) -> &'a Checkpoint {
        self.checkpoint
    }

    /// Reads every later weight by `declaration`, resolved against this loader's checkpoint.
    ///
    /// The resolution reads the shard headers once: a weight is packed when its shard stores a
    /// block scale beside it, whatever the declaration's exclusion list says.
    ///
    /// # Errors
    ///
    /// When the shards store a representation no operator serves, or contradict the
    /// declaration ([`Declaration::resolve`]).
    pub fn declare(&mut self, declaration: &Declaration) -> Result<()> {
        self.representation = declaration.resolve(self.checkpoint)?;
        Ok(())
    }

    /// The field spelling of packed NVFP4 weights under the resolved representation.
    pub fn names(&self) -> Nvfp4Names {
        self.representation.names()
    }

    /// The calibrated activation tensor scale of `module` when the export's manifest states it.
    pub fn activation_scale(&self, module: &str) -> Result<Option<f32>> {
        self.representation.activation_scale(module)
    }

    /// How the checkpoint stores the weight named `weight`, by the resolved representation.
    pub fn scheme(&self, weight: &str) -> Scheme {
        self.representation.scheme(weight)
    }

    /// The builder of the checkpoint's root: its tensors are named as the checkpoint names them,
    /// and a module's are reached by pushing its path ([`VarBuilder::pp`]).
    pub fn root(&self) -> VarBuilder<'_, 'a> {
        VarBuilder::new(self)
    }

    /// The weight already held under `key`, as `shape` elements of its type.
    fn retained(&self, key: &WeightKey, shape: &Shape) -> Result<Option<Tensor>> {
        match self.store.retained(key, shape)? {
            Some(tensor) => Ok(Some(held(key, shape, tensor)?)),
            None => Ok(None),
        }
    }

    /// Publishes the weight of `key`, `shape` elements of `key.dtype`, and returns its tensor.
    ///
    /// `bytes` produces the converted bytes from the checkpoint's payload; it runs only for a
    /// key the store does not hold, so everything a load decides from the shard headers happens
    /// before this call, and a refusal that depends on the bytes happens in it.
    pub(crate) fn publish_with<'c>(
        &self,
        key: &WeightKey,
        shape: &Shape,
        bytes: impl FnOnce(&Self) -> Result<Cow<'c, [u8]>>,
    ) -> Result<Tensor> {
        let produced = bytes(self)?;
        let tensor = self.store.publish(key, shape, &produced)?;
        held(key, shape, tensor)
    }

    /// Loads the weight `name` from `source`, converting and publishing it the first time and
    /// reusing it afterwards.
    ///
    /// `shape` is the logical extents the weight is returned in, `layout` the arrangement its
    /// reading operator declares. `pinned` is the element type this tensor is read as whatever
    /// the deployment states: a representation the model pins per tensor (the reference keeps a
    /// timestep embedding in FP32 and a modulation projection in BF16 at every preset) wins over
    /// the loader's policy, and it is part of the retained key. `nonzero` asks that the tensor
    /// hold a value: a matrix that multiplies the hidden state is never all zero in a trained or
    /// a calibrated checkpoint, so an all-zero read of the bytes this load holds is refused by
    /// name, where a norm's scale or a bias may legitimately be zero and is not asked.
    ///
    /// # Errors
    ///
    /// When the checkpoint lacks a tensor the source names, the source reaches past one, the
    /// element types cannot be converted, the layout cannot be produced from the source, or the
    /// store refuses.
    pub fn load(
        &self,
        name: &str,
        source: &WeightSource,
        layout: WeightLayout,
        shape: &Shape,
        pinned: Option<DType>,
        nonzero: bool,
    ) -> Result<Tensor> {
        let names = source_names(source);
        let (start, source_shape, stride) = source_region(source);
        if let WeightSource::Parts { shape: fused, .. } | WeightSource::Blocks { shape: fused, .. } =
            source
            && shape != fused
        {
            return Err(Error::weight(
                name,
                format!(
                    "the weight is asked as {:?} but its parts are fused as {:?}",
                    shape.dims(),
                    fused.dims()
                ),
            ));
        }

        let files = self.identities(&names)?;
        let source_dtype = self.checkpoint_dtype(&names)?;
        let dtype = self.target_dtype(&names, pinned)?;
        let provenance = match source {
            WeightSource::Blocks { parts, .. } => {
                // Digest every selected block coordinate so two permutations of a stacked tensor
                // (even when slot 0 is unchanged) produce distinct retained keys while remaining
                // pairable during live expert redistribution (`memory::reload::paired`).
                let mut desc = Vec::with_capacity(parts.len() * 48);
                for (part_name, block) in parts {
                    desc.extend_from_slice(&(part_name.len() as u64).to_le_bytes());
                    desc.extend_from_slice(part_name.as_bytes());
                    desc.extend_from_slice(&block.start.to_le_bytes());
                    desc.extend_from_slice(&block.rows.to_le_bytes());
                    desc.extend_from_slice(&block.columns.to_le_bytes());
                    desc.extend_from_slice(&block.row_stride.to_le_bytes());
                }
                Some(Provenance::computed("nn::Blocks", &desc))
            }
            _ => None,
        };
        let key = WeightKey {
            files,
            dtype,
            layout,
            tensors: names.clone(),
            start,
            shape: source_shape,
            stride,
            provenance,
        };

        // The bytes the source names, computed from the headers: every bound below is checked
        // on every load, over every store and whether or not the store holds the key, and only
        // the copy waits for the publish.
        let spans = self.spans(source, &key)?;
        if source_dtype != dtype {
            conversion(source_dtype, dtype, name)?;
        }

        let source_element = ops::abi::bytes(source_dtype).ok_or_else(|| {
            Error::weight(
                name,
                format!("{} has no whole-byte size", ops::abi::name(source_dtype)),
            )
        })?;
        let element = ops::abi::bytes(dtype).ok_or_else(|| {
            Error::weight(
                name,
                format!("{} has no whole-byte element size", ops::abi::name(dtype)),
            )
        })?;
        let expected = numel(shape)
            .checked_mul(element)
            .ok_or_else(|| Error::weight(name, "the weight's bytes overflow"))?;
        let read = spans
            .iter()
            .map(|(_, range)| range.len() as u64)
            .sum::<u64>();

        // A conversion keeps the element count and changes its width.
        let converted = read / source_element * element;
        if converted != expected {
            return Err(Error::weight(
                name,
                format!(
                    "{converted} bytes were read, {expected} expected for {:?} of {}",
                    shape.dims(),
                    ops::abi::name(dtype)
                ),
            ));
        }
        check_layout(name, source, layout)?;

        if let Some(weight) = self.retained(&key, shape)? {
            return Ok(weight);
        }
        self.publish_with(&key, shape, |loader| {
            let bytes = loader.gather(&spans)?;

            // The region's own bytes, before any conversion: one read, which this load was
            // doing anyway, so the check costs no second pass over the shard.
            if nonzero && bytes.iter().all(|byte| *byte == 0) {
                return Err(Error::weight(
                    name,
                    "every stored byte of the region is zero: the product would give zeros for \
                     every activation, so this tensor is missing its export"
                        .to_owned(),
                ));
            }

            // The key carries the retained element type; the bytes still hold the checkpoint's,
            // so the conversion is decided by the source, not by the key.
            let converted = if source_dtype != dtype {
                convert(source_dtype, dtype, &bytes, name)?
            } else {
                bytes
            };
            if layout == WeightLayout::UP_GATE_BLOCK_K || layout == WeightLayout::DOWN_BLOCK_K {
                let interleaved = layout == WeightLayout::UP_GATE_BLOCK_K;
                Ok(Cow::Owned(pack_bf16_block_k(
                    &converted,
                    shape,
                    dtype,
                    interleaved,
                    name,
                )?))
            } else {
                Ok(Cow::Owned(converted))
            }
        })
    }

    /// Publishes the weight-normalized form of `v` and `g` as one weight.
    ///
    /// A checkpoint stores a weight-normalized convolution as two tensors: `v` with the weight's
    /// extents and `g` with one magnitude per output channel (PyTorch keeps it as
    /// `[channels, 1, 1]`). The weight the convolution reads is `v · g / ‖v‖`, where the norm
    /// reduces every axis but the first per channel; it is computed once at loading, so a loaded
    /// model never holds the pair. The computation is FP32 and the result keeps the checkpoint's
    /// element type unless `pinned` or the loader's policy states another. Its extents are
    /// `v`'s, as the header states them.
    ///
    /// `name` is the logical tensor the key records; the key also names both sources, so it
    /// cannot be confused with a plain region of either.
    ///
    /// # Errors
    ///
    /// When a tensor is missing, the gain is not one magnitude per output channel, or an element
    /// type is not floating point.
    pub fn weight_norm(
        &self,
        name: &str,
        v: &str,
        g: &str,
        pinned: Option<DType>,
    ) -> Result<Tensor> {
        let value = self.checkpoint.locate(v)?;
        let gain = self.checkpoint.locate(g)?;
        if value.shape.rank() == 0 {
            return Err(Error::weight(
                name,
                "a weight-normalized tensor has an axis".to_owned(),
            ));
        }

        let channels = dim(&value.shape, 0);
        if numel(&gain.shape) != channels {
            return Err(Error::weight(
                name,
                format!(
                    "a gain of {} elements for {channels} output channels",
                    numel(&gain.shape)
                ),
            ));
        }

        let dtype = pinned.or(self.dtype).unwrap_or(value.dtype);
        if !dtype.is_float() || !value.dtype.is_float() {
            return Err(Error::weight(
                name,
                format!(
                    "weight normalization of {} is not floating point",
                    ops::abi::name(value.dtype)
                ),
            ));
        }

        // The computation reads both tensors as FP32 and writes the result back: each of the
        // three is one conversion this loader must have.
        conversion(value.dtype, DType::F32, v)?;
        conversion(gain.dtype, DType::F32, g)?;
        conversion(DType::F32, dtype, name)?;

        let names = vec![v.to_owned(), g.to_owned()];
        let key = WeightKey {
            files: self.identities(&names)?,
            dtype,
            layout: WeightLayout::ROW_MAJOR,
            // The logical name first: the double underscore marks a computed weight, so the key
            // is a region neither source names on its own.
            tensors: vec![format!("{name}__weight_norm"), v.to_owned(), g.to_owned()],
            start: 0,
            shape: value.shape.clone(),
            stride: None,
            provenance: None,
        };
        if let Some(weight) = self.retained(&key, &value.shape)? {
            return Ok(weight);
        }

        let (value_dtype, gain_dtype) = (value.dtype, gain.dtype);
        let elements = numel(&value.shape);
        self.publish_with(&key, &value.shape, |loader| {
            let values = to_f32(value_dtype, &loader.checkpoint.read(v)?, v)?;
            let gains = to_f32(gain_dtype, &loader.checkpoint.read(g)?, g)?;
            let per_channel = usize::try_from(elements / channels.max(1))
                .map_err(|_| Error::weight(name, "more elements than a usize".to_owned()))?;

            let mut normalized = Vec::with_capacity(values.len());
            for (channel, gain) in gains.iter().enumerate() {
                let rows = &values[channel * per_channel..][..per_channel];
                let sum = rows.iter().map(|value| value * value).sum::<f32>();
                let scale = gain / sum.sqrt();
                normalized.extend(rows.iter().map(|value| value * scale));
            }
            Ok(Cow::Owned(from_f32(dtype, &normalized, name)?))
        })
    }

    /// This loader over another checkpoint: the same store, the same element type, a different
    /// shard set.
    ///
    /// A pipeline root holds one stage per subdirectory (`transformer/`, `vae/`,
    /// `text_encoder/`, …), each with its own index and its own file identities, so a model
    /// crate opens the root once and reads every stage through one store: a weight converted
    /// once for one stage is reused for another and never converted twice.
    ///
    /// The element type is the loader's, not the stage's, so a stage it does not describe is
    /// refused here: a stage whose weights are an FP8 or NVFP4 encoding is read by its
    /// declaration ([`Self::declare`]), and an element type stated over it would read weights as
    /// something they are not. A model that needs two element types builds two loaders over the
    /// same store.
    ///
    /// # Errors
    ///
    /// [`Error::Policy`] when the element type does not describe `checkpoint`.
    pub fn reborrow<'b>(&'b self, checkpoint: &'b Checkpoint) -> Result<WeightLoader<'b>> {
        self.check_policy(checkpoint)?;

        Ok(WeightLoader {
            checkpoint,
            store: self.store,
            dtype: self.dtype,
            representation: self.representation.clone(),
        })
    }

    /// Whether this loader's element type describes `checkpoint`'s weights.
    fn check_policy(&self, checkpoint: &Checkpoint) -> Result<()> {
        let held = checkpoint.dtypes();

        if let Some(dtype) = self.dtype {
            for encoded in [DType::F8E4M3, DType::F4] {
                if held.contains(&encoded) {
                    return Err(Error::policy(format!(
                        "this checkpoint holds {} encoded weights, which a {} element type does \
                         not describe; encoded weights are read by the stage's declaration, not \
                         by an element type",
                        ops::abi::name(encoded),
                        ops::abi::name(dtype)
                    )));
                }
            }
        }
        Ok(())
    }

    /// The single positive scale the tensor named `tensor` holds, as the checkpoint states it.
    ///
    /// Both tensor scales a calibrated NVFP4 export writes (the weight's `weight_scale_2` and
    /// the activation's `input_scale`) are one positive float each, as are the two of a
    /// per-tensor FP8 projection, and a loader that synthesized one would encode at an invented
    /// magnitude. A projection reads its weight's scale to build the product's `alpha` and its
    /// activation's to build the encoder's operand; the reciprocals are its callers'.
    ///
    /// The tensor must be one floating number by its header.
    ///
    /// # Errors
    ///
    /// When the tensor is missing or not one floating number, or its value is zero, negative or
    /// not finite.
    pub fn tensor_scale(&self, tensor: &str) -> Result<f32> {
        let location = self.checkpoint.locate(tensor)?;
        if numel(&location.shape) != 1 || !location.dtype.is_float() {
            return Err(Error::weight(
                tensor,
                format!(
                    "a tensor scale is one floating number, not {} {:?}",
                    ops::abi::name(location.dtype),
                    location.shape.dims()
                ),
            ));
        }
        conversion(location.dtype, DType::F32, tensor)?;
        let bytes = self.checkpoint.read(tensor)?;
        let scale = to_f32(location.dtype, &bytes, tensor)?[0];
        if !(scale.is_finite() && scale > 0.0) {
            return Err(Error::weight(
                tensor,
                format!("a tensor scale of {scale} is not a positive number"),
            ));
        }
        Ok(scale)
    }

    /// Publishes bytes this loader computes, under a key it built, and returns the weight.
    ///
    /// A key already held is returned without calling `bytes`.
    pub(crate) fn publish_computed<'c>(
        &self,
        key: &WeightKey,
        shape: &Shape,
        bytes: impl FnOnce(&Self) -> Result<Cow<'c, [u8]>>,
    ) -> Result<Tensor> {
        if let Some(weight) = self.retained(key, shape)? {
            return Ok(weight);
        }
        self.publish_with(key, shape, bytes)
    }

    /// Publishes host-computed bytes as a weight, without a checkpoint tensor behind them.
    ///
    /// The rotary frequency table is such a weight: `inv_freq` is computed once at loading from
    /// `rope_theta` and `rope_scaling`, and the operator that reads it reads a device weight, so
    /// it takes the same retained-storage path as a checkpoint weight. There is no file to name
    /// it, so the key states the **provenance**: the class that computed it, `producer`, and a
    /// digest of the bytes it produced. Two computations of the same numbers share one retained
    /// weight; two that compute different numbers under one name never do.
    ///
    /// # Errors
    ///
    /// When `bytes` is not `shape` elements of `dtype`, or `dtype` has no whole-byte element.
    pub fn constant(
        &self,
        name: &str,
        dtype: DType,
        shape: &Shape,
        bytes: &[u8],
        producer: &'static str,
    ) -> Result<Tensor> {
        let expected = constant_bytes(name, dtype, shape)?;
        if bytes.len() as u64 != expected {
            return Err(Error::weight(
                name,
                format!(
                    "{} bytes for {:?} of {}, {expected} expected",
                    bytes.len(),
                    shape.dims(),
                    ops::abi::name(dtype)
                ),
            ));
        }

        let key = WeightKey {
            provenance: Some(Provenance::computed(producer, bytes)),
            ..computed_key(name, dtype, shape)
        };
        self.publish_computed(&key, shape, |_| Ok(Cow::Borrowed(bytes)))
    }

    /// A table of `shape` elements of `dtype`, all zero, that the model writes once after the
    /// load ([`RetainedWeights::writable`]).
    ///
    /// It stays writable on the device, and it is this process's own: no later load reads it
    /// back, because the launch that fills it runs in every load. So its key is `name` in
    /// `shape` with no provenance: there is no retained weight for a digest of its bytes to
    /// tell apart, and the store zeroes the table itself, so no load produces its bytes on the
    /// host.
    ///
    /// # Errors
    ///
    /// When `dtype` has no whole-byte element size, the table's bytes overflow, or the store
    /// cannot hold it.
    pub fn writable_zeros(&self, name: &str, dtype: DType, shape: &Shape) -> Result<Tensor> {
        constant_bytes(name, dtype, shape)?;

        let key = computed_key(name, dtype, shape);
        let tensor = self.store.writable(&key, shape)?;
        held(&key, shape, tensor)
    }

    /// The identity of each of `names`' files, in order.
    pub(crate) fn identities(&self, names: &[String]) -> Result<Vec<FileIdentity>> {
        names
            .iter()
            .map(|name| {
                self.checkpoint
                    .identity(name)
                    .cloned()
                    .ok_or_else(|| Error::MissingTensor(name.clone()))
            })
            .collect()
    }

    /// The element type every named tensor has in the checkpoint.
    fn checkpoint_dtype(&self, names: &[String]) -> Result<DType> {
        let mut dtype = None;

        for name in names {
            let location = self
                .checkpoint
                .tensor(name)
                .ok_or_else(|| Error::MissingTensor(name.clone()))?;
            match dtype {
                None => dtype = Some(location.dtype),
                Some(seen) if seen != location.dtype => {
                    return Err(Error::weight(
                        name,
                        format!(
                            "the fused parts mix {} and {} elements",
                            ops::abi::name(seen),
                            ops::abi::name(location.dtype)
                        ),
                    ));
                }
                Some(_) => {}
            }
        }
        dtype.ok_or_else(|| Error::weight("", "a weight has no source tensor"))
    }

    /// The element type the weight is retained as.
    fn target_dtype(&self, names: &[String], pinned: Option<DType>) -> Result<DType> {
        let checkpoint = self.checkpoint_dtype(names)?;

        // A pin is the model's statement about this tensor; the policy is the deployment's about
        // every tensor it reads. The pin wins, because a representation the reference fixes at
        // every preset is not a property of the deployment.
        let dtype = pinned.or(self.dtype).unwrap_or(checkpoint);

        // A representation that is not converted (BF16 kept as BF16, a packed NVFP4 field of
        // bytes kept as bytes) is read as it is; only a stated change goes through `convert`.
        if dtype == checkpoint {
            return Ok(dtype);
        }
        if !dtype.is_float() || !checkpoint.is_float() {
            return Err(Error::weight(
                names.first().map(String::as_str).unwrap_or(""),
                format!(
                    "converting {} to {} is not a floating-point conversion",
                    ops::abi::name(checkpoint),
                    ops::abi::name(dtype)
                ),
            ));
        }
        Ok(dtype)
    }

    /// The byte ranges a source names, in the source's logical order, computed from the headers.
    ///
    /// Every bound is checked against the length the header states for each tensor, which is the
    /// length of the payload slice a device load copies from.
    pub(crate) fn spans(&self, source: &WeightSource, key: &WeightKey) -> Result<Vec<Span<'a>>> {
        let checkpoint = self.checkpoint;
        spans_in(source, key, &|name| checkpoint.tensor(name))
    }

    /// The payload bytes of `spans`, concatenated in order.
    ///
    /// Consecutive spans of one tensor are read in one [`Checkpoint::payload`] call, so a strided
    /// shard of an adapter-fused tensor, one span a row, reads the adapter's factors once.
    pub(crate) fn gather(&self, spans: &[Span<'_>]) -> Result<Vec<u8>> {
        let total = spans.iter().map(|(_, range)| range.len()).sum();
        let mut gathered = Vec::with_capacity(total);
        let mut at = 0;

        while at < spans.len() {
            let location = spans[at].0;
            let run = spans[at..]
                .iter()
                .take_while(|(other, _)| std::ptr::eq(*other, location))
                .count();
            let ranges = spans[at..at + run]
                .iter()
                .map(|(_, range)| (range.start, range.end))
                .collect::<Vec<_>>();

            gathered.extend(self.checkpoint.payload(location, &ranges)?);
            at += run;
        }
        Ok(gathered)
    }
}

/// The bytes `shape` elements of `dtype` take, as the table `name` a model computes.
///
/// # Errors
///
/// When `dtype` has no whole-byte element size, or the count overflows.
fn constant_bytes(name: &str, dtype: DType, shape: &Shape) -> Result<u64> {
    let element = ops::abi::bytes(dtype).ok_or_else(|| {
        Error::weight(
            name,
            format!("{} has no whole-byte element size", ops::abi::name(dtype)),
        )
    })?;
    numel(shape)
        .checked_mul(element)
        .ok_or_else(|| Error::weight(name, "the constant's bytes overflow"))
}

/// The key of the table `name` a model computes, `shape` elements of `dtype` in row-major
/// order, read from no file and of no stated provenance.
fn computed_key(name: &str, dtype: DType, shape: &Shape) -> WeightKey {
    WeightKey {
        files: Vec::new(),
        dtype,
        layout: WeightLayout::ROW_MAJOR,
        tensors: vec![name.to_owned()],
        start: 0,
        shape: shape.clone(),
        stride: None,
        provenance: None,
    }
}

/// `tensor`, which a store returned for `key`, checked to be `shape` elements of the key's type.
///
/// A store that gave another extent or element type would have a module compute on bytes it was
/// not loaded for, so the disagreement is a loading failure here and not a refused launch later.
fn held(key: &WeightKey, shape: &Shape, tensor: Tensor) -> Result<Tensor> {
    if tensor.dims() != shape.dims() || tensor.dtype() != key.dtype {
        return Err(Error::weight(
            &key.region(),
            format!(
                "retained storage returned {} {:?} for a weight of {} {:?}",
                ops::abi::name(tensor.dtype()),
                tensor.dims(),
                ops::abi::name(key.dtype),
                shape.dims()
            ),
        ));
    }
    Ok(tensor)
}

/// The checkpoint tensors `source` reads, each once, in the order it first names them.
pub(crate) fn source_names(source: &WeightSource) -> Vec<String> {
    match source {
        WeightSource::Region { tensor, .. } | WeightSource::Strided { tensor, .. } => {
            vec![tensor.clone()]
        }
        WeightSource::Parts { parts, .. } => parts.clone(),
        WeightSource::Blocks { parts, .. } => {
            let mut names: Vec<String> = Vec::new();
            for (name, _) in parts {
                if !names.contains(name) {
                    names.push(name.clone());
                }
            }
            names
        }
    }
}

/// The first element, the extents and the row stride that key `source`'s region.
///
/// A block's start and stride key the region: two ranks' blocks of one expert stack have one
/// fused shape and must not share retained storage, and two ranks' blocks of one stacked tensor
/// begin at different rows.
pub(crate) fn source_region(source: &WeightSource) -> (u64, Shape, Option<u64>) {
    match source {
        WeightSource::Region { start, shape, .. } => (*start, shape.clone(), None),
        WeightSource::Strided {
            start,
            shape,
            row_stride,
            ..
        } => (*start, shape.clone(), Some(*row_stride)),
        WeightSource::Parts { shape, block, .. } => (
            block.map_or(0, |block| block.start),
            shape.clone(),
            block.map(|block| block.row_stride),
        ),
        WeightSource::Blocks { parts, shape } => {
            let first = parts.first().map(|(_, block)| *block);
            // Individual block coordinates are digested into `WeightKey::provenance`, so `start`
            // stays 0 and two expert-order permutations of the same stacked tensor remain pairable
            // while still receiving distinct storage keys.
            (0, shape.clone(), first.map(|block| block.row_stride))
        }
    }
}

/// The byte ranges `source` names, in its logical order, over the tensors `locate` finds: the
/// checkpoint's own, or the decoded matrices a weight-only NVFP4 read gathers from.
///
/// Every bound is checked against the length each location states.
fn spans_in<'l>(
    source: &WeightSource,
    key: &WeightKey,
    locate: &dyn Fn(&str) -> Option<&'l TensorLocation>,
) -> Result<Vec<Span<'l>>> {
    let element_of = |name: &str, location: &TensorLocation| {
        ops::abi::bytes(location.dtype).ok_or_else(|| {
            Error::weight(
                name,
                format!("{} has no whole-byte size", ops::abi::name(location.dtype)),
            )
        })
    };

    match source {
        WeightSource::Region {
            tensor,
            start,
            shape,
        } => {
            let location = locate(tensor).ok_or_else(|| Error::MissingTensor(tensor.clone()))?;
            let length = stored_bytes(location);
            let element = element_of(tensor, location)?;

            let begin = usize::try_from(start * element).map_err(|_| {
                Error::weight(tensor, "the region's first element is past usize::MAX")
            })?;
            let end = usize::try_from((start + numel(shape)) * element).map_err(|_| {
                Error::weight(tensor, "the region's last element is past usize::MAX")
            })?;
            if end as u64 > length {
                return Err(Error::weight(
                    tensor,
                    format!(
                        "elements {start}..{} of {:?} reach past the tensor's {length}",
                        start + numel(shape),
                        location.shape.dims(),
                    ),
                ));
            }

            Ok(vec![(location, begin..end)])
        }

        WeightSource::Strided {
            tensor,
            start,
            shape,
            row_stride,
        } => {
            let location = locate(tensor).ok_or_else(|| Error::MissingTensor(tensor.clone()))?;
            let element = element_of(tensor, location)?;
            if shape.rank() == 0 {
                return Err(Error::weight(
                    tensor,
                    "a gathered weight has an axis".to_owned(),
                ));
            }

            let row = last(shape);
            if *row_stride < row {
                return Err(Error::weight(
                    tensor,
                    format!("a stride of {row_stride} overlaps rows of {row} elements"),
                ));
            }

            let rows = numel(shape) / row.max(1);
            let length = stored_bytes(location);
            let mut spans = Vec::with_capacity(usize::try_from(rows).unwrap_or(0));
            for index in 0..rows {
                let begin = start + index * row_stride;
                let from = usize::try_from(begin * element)
                    .map_err(|_| Error::weight(tensor, "a gathered row starts past usize::MAX"))?;
                let to = usize::try_from((begin + row) * element)
                    .map_err(|_| Error::weight(tensor, "a gathered row ends past usize::MAX"))?;

                if to as u64 > length {
                    return Err(Error::weight(
                        tensor,
                        format!(
                            "row {index} (elements {begin}..{}) reaches past the tensor's \
                             {length} bytes",
                            begin + row,
                        ),
                    ));
                }
                spans.push((location, from..to));
            }
            Ok(spans)
        }

        WeightSource::Blocks { parts, .. } => {
            let mut spans = Vec::new();
            for (name, block) in parts {
                spans.extend(block_spans(locate, name, block)?);
            }
            fused(spans, key)
        }

        WeightSource::Parts {
            parts,
            block: Some(block),
            ..
        } => {
            let mut spans = Vec::new();
            for name in parts {
                spans.extend(block_spans(locate, name, block)?);
            }
            fused(spans, key)
        }

        WeightSource::Parts { parts, .. } => {
            let mut spans = Vec::with_capacity(parts.len());
            let mut part_shape: Option<&Shape> = None;

            for name in parts {
                let location = locate(name).ok_or_else(|| Error::MissingTensor(name.clone()))?;
                if location.shape.rank() == 0 {
                    return Err(Error::weight(name, "a scalar cannot be fused"));
                }

                match part_shape {
                    None => part_shape = Some(&location.shape),
                    Some(first) => {
                        let same_tail = first.dims().iter().skip(1).eq(location
                            .shape
                            .dims()
                            .iter()
                            .skip(1));
                        if !same_tail {
                            return Err(Error::weight(
                                name,
                                format!(
                                    "fusing {:?} with {:?} joins different tails",
                                    first.dims(),
                                    location.shape.dims()
                                ),
                            ));
                        }
                    }
                }

                let to = usize::try_from(stored_bytes(location))
                    .map_err(|_| Error::weight(name, "a part is past usize::MAX"))?;
                spans.push((location, 0..to));
            }
            fused(spans, key)
        }
    }
}

/// `spans`, the parts of a fused weight, refused when no part holds a byte.
fn fused<'l>(spans: Vec<Span<'l>>, key: &WeightKey) -> Result<Vec<Span<'l>>> {
    if spans.iter().all(|(_, range)| range.is_empty()) {
        return Err(Error::weight(
            &key.tensors.join("+"),
            "a fused weight has no part",
        ));
    }
    Ok(spans)
}

/// The byte ranges of `block`'s rows in the checkpoint tensor `name`, checked against its length.
fn block_spans<'a>(
    locate: &dyn Fn(&str) -> Option<&'a TensorLocation>,
    name: &str,
    block: &PartBlock,
) -> Result<Vec<Span<'a>>> {
    let location = locate(name).ok_or_else(|| Error::MissingTensor(name.to_owned()))?;
    let element = ops::abi::bytes(location.dtype).ok_or_else(|| {
        Error::weight(
            name,
            format!("{} has no whole-byte size", ops::abi::name(location.dtype)),
        )
    })?;
    if block.row_stride < block.columns {
        return Err(Error::weight(
            name,
            format!(
                "a stride of {} overlaps rows of {} elements",
                block.row_stride, block.columns
            ),
        ));
    }

    let length = stored_bytes(location);
    let mut spans = Vec::with_capacity(usize::try_from(block.rows).unwrap_or(0));
    for row in 0..block.rows {
        let first = (block.start + row * block.row_stride) * element;
        let last = first + block.columns * element;
        let (Ok(from), Ok(to)) = (usize::try_from(first), usize::try_from(last)) else {
            return Err(Error::weight(name, "a block row is past usize::MAX"));
        };

        if to as u64 > length {
            return Err(Error::weight(
                name,
                format!(
                    "row {row} of the block (bytes {from}..{to}) reaches past the part's {length} \
                     bytes"
                ),
            ));
        }
        spans.push((location, from..to));
    }
    Ok(spans)
}

/// Verifies the loader can produce `layout` from `source`.
fn check_layout(tensor: &str, source: &WeightSource, layout: WeightLayout) -> Result<()> {
    match layout {
        WeightLayout::ROW_MAJOR => Ok(()),
        WeightLayout::UP_GATE
        | WeightLayout::DOWN
        | WeightLayout::UP_GATE_BLOCK_K
        | WeightLayout::DOWN_BLOCK_K => match source {
            WeightSource::Parts { .. } | WeightSource::Blocks { .. } => Ok(()),
            WeightSource::Region { .. } | WeightSource::Strided { .. } => Err(Error::weight(
                tensor,
                format!(
                    "layout {layout} fuses several projections; a single region cannot produce it"
                ),
            )),
        },
        // The NVFP4 fields are byte buffers: a packed matrix, a fused stack of packed experts or
        // the strided rows of either are all the same bytes to the product.
        WeightLayout::NVFP4_VALUES
        | WeightLayout::NVFP4_SCALES_LINEAR
        | WeightLayout::NVFP4_SCALES_SWIZZLED => Ok(()),
        other => Err(Error::weight(
            tensor,
            format!("layout `{other}` is not one this loader produces"),
        )),
    }
}

/// Repacks a row-major `[experts, rows, cols]` BF16 weight buffer into `trtllm-gen`'s
/// `BlockMajorK(64)` + `useShuffledMatrix` layout (`[experts, cols/64, rows, 64]`, where each row
/// `r` is placed at `ValueLayout::{InterleavedShuffled, Shuffled}(128).destination(r, rows)`).
///
/// The byte count is preserved identically (`experts * rows * cols * 2`), so zero extra VRAM is
/// required and each expert remains a contiguous slice along axis 0 for in-place GPU reordering.
fn pack_bf16_block_k(
    bytes: &[u8],
    shape: &Shape,
    dtype: DType,
    interleaved: bool,
    tensor: &str,
) -> Result<Vec<u8>> {
    // A block of the contraction is 128 bytes of BF16 values, and the rows are shuffled within
    // the 128-row epilogue tile every trtllm-gen BF16 routed GEMM is compiled for.
    const BLOCK_K: usize = 64;
    const EPILOGUE_M: u32 = 128;
    const BLOCK_BYTES: usize = BLOCK_K * 2;

    if dtype != DType::BF16 {
        return Err(Error::weight(
            tensor,
            format!(
                "BlockMajorK expert packing requires bf16, found {}",
                ops::abi::name(dtype)
            ),
        ));
    }
    let &[experts, rows, cols] = shape.dims() else {
        return Err(Error::weight(
            tensor,
            format!(
                "BlockMajorK expert packing expects [experts, rows, cols], found {:?}",
                shape.dims()
            ),
        ));
    };
    if !rows.is_multiple_of(EPILOGUE_M as usize) || !cols.is_multiple_of(BLOCK_K) {
        return Err(Error::weight(
            tensor,
            format!(
                "BlockMajorK expert packing requires rows ({rows}) % {EPILOGUE_M} == 0 and \
                 cols ({cols}) % {BLOCK_K} == 0"
            ),
        ));
    }

    let layout = if interleaved {
        ops::fp4::ValueLayout::InterleavedShuffled {
            epilogue_tile_m: EPILOGUE_M,
        }
    } else {
        ops::fp4::ValueLayout::Shuffled {
            epilogue_tile_m: EPILOGUE_M,
        }
    };
    let dest_rows: Vec<usize> = (0..rows)
        .map(|r| layout.destination(r as u64, rows as u64) as usize)
        .collect();
    let k_blocks = cols / BLOCK_K;
    let expert_bytes = rows * cols * 2;
    let mut out = vec![0u8; bytes.len()];

    // Pack experts in parallel across available host cores so cold BF16 MoE loads stay fast.
    let workers = std::thread::available_parallelism()
        .map(std::num::NonZeroUsize::get)
        .unwrap_or(1)
        .clamp(1, experts.max(1));
    let chunk_experts = experts.div_ceil(workers);
    let dest_rows_ref = dest_rows.as_slice();
    std::thread::scope(|scope| {
        for (chunk_idx, dst_chunk) in out.chunks_mut(chunk_experts * expert_bytes).enumerate() {
            let start_e = chunk_idx * chunk_experts;
            let count = dst_chunk.len() / expert_bytes;
            let src_chunk = &bytes[start_e * expert_bytes..(start_e + count) * expert_bytes];
            scope.spawn(move || {
                for local_e in 0..count {
                    let src_expert =
                        &src_chunk[local_e * expert_bytes..(local_e + 1) * expert_bytes];
                    let dst_expert =
                        &mut dst_chunk[local_e * expert_bytes..(local_e + 1) * expert_bytes];
                    for (src_r, &dst_r) in dest_rows_ref.iter().enumerate() {
                        let src_row = &src_expert[src_r * cols * 2..(src_r + 1) * cols * 2];
                        for kb in 0..k_blocks {
                            let dst_off = (kb * rows + dst_r) * BLOCK_BYTES;
                            dst_expert[dst_off..dst_off + BLOCK_BYTES].copy_from_slice(
                                &src_row[kb * BLOCK_BYTES..(kb + 1) * BLOCK_BYTES],
                            );
                        }
                    }
                }
            });
        }
    });
    Ok(out)
}

/// The elements of `tensor`, a contiguous or strided CPU tensor of integers or floats, as the
/// bytes a device holds them in: row-major, little-endian.
///
/// # Errors
///
/// When `tensor` is not on the CPU device, or its element type is a packed one, which no module
/// computes a table in.
pub(crate) fn host_bytes(name: &str, tensor: &Tensor) -> Result<Vec<u8>> {
    let tensor = tensor.contiguous()?;
    let (storage, layout) = tensor.storage_and_layout();
    let Storage::Cpu(storage) = &*storage else {
        return Err(Error::weight(
            name,
            "a table a module computes is a CPU tensor until it is published",
        ));
    };
    let (start, end) = layout.contiguous_offsets().ok_or_else(|| {
        Error::weight(
            name,
            "a contiguous tensor's elements are one range of its storage",
        )
    })?;

    /// The little-endian bytes of `values`, each through `bytes`.
    fn collect<T: Copy, const N: usize>(values: &[T], bytes: impl Fn(T) -> [u8; N]) -> Vec<u8> {
        values.iter().flat_map(|value| bytes(*value)).collect()
    }

    Ok(match storage {
        CpuStorage::U8(values) => values[start..end].to_vec(),
        CpuStorage::U32(values) => collect(&values[start..end], u32::to_le_bytes),
        CpuStorage::I16(values) => collect(&values[start..end], i16::to_le_bytes),
        CpuStorage::I32(values) => collect(&values[start..end], i32::to_le_bytes),
        CpuStorage::I64(values) => collect(&values[start..end], i64::to_le_bytes),
        CpuStorage::BF16(values) => {
            collect(&values[start..end], |value| value.to_bits().to_le_bytes())
        }
        CpuStorage::F16(values) => {
            collect(&values[start..end], |value| value.to_bits().to_le_bytes())
        }
        CpuStorage::F32(values) => collect(&values[start..end], f32::to_le_bytes),
        CpuStorage::F64(values) => collect(&values[start..end], f64::to_le_bytes),
        _ => {
            return Err(Error::weight(
                name,
                format!(
                    "a table of {} elements has no host values to publish",
                    ops::abi::name(tensor.dtype())
                ),
            ));
        }
    })
}

/// Converts the floating-point elements of `bytes` from `from` to `to`.
///
/// The checkpoint is stored in one of the three floating-point formats every model here uses,
/// and a conversion goes through `f32`: a checkpoint's own representation is kept unless the
/// launch states another, and an explicit statement is one conversion. `tensor` is what the
/// refusal names when the pair is not one this loader converts.
///
/// Every narrowing rounds to the nearest value of the target type, ties to even: the IEEE rule
/// the tensor library's `to_dtype` applies, so a weight the loader narrows holds the value a
/// cast of the stored one holds.
///
/// # Errors
///
/// When the pair is not converted, or `bytes` is not whole elements of `from`.
pub fn convert(from: DType, to: DType, bytes: &[u8], tensor: &str) -> Result<Vec<u8>> {
    conversion(from, to, tensor)?;
    if from == to {
        return Ok(bytes.to_vec());
    }

    let width = |dtype: DType| {
        ops::abi::bytes(dtype)
            .and_then(|bytes| usize::try_from(bytes).ok())
            .ok_or_else(|| {
                Error::weight(
                    tensor,
                    format!("{} has no whole-byte element", ops::abi::name(dtype)),
                )
            })
    };
    let (source_bytes, target_bytes) = (width(from)?, width(to)?);
    if !bytes.len().is_multiple_of(source_bytes) {
        return Err(Error::weight(
            tensor,
            format!(
                "{} bytes are not whole {} elements",
                bytes.len(),
                ops::abi::name(from)
            ),
        ));
    }

    let count = bytes.len() / source_bytes;
    let mut converted = Vec::with_capacity(count * target_bytes);
    for index in 0..count {
        let chunk = &bytes[index * source_bytes..][..source_bytes];
        let value = match from {
            DType::BF16 => bf16::from_le_bytes([chunk[0], chunk[1]]).to_f32(),
            DType::F16 => f16::from_le_bytes([chunk[0], chunk[1]]).to_f32(),
            DType::F32 => f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]),
            // A PCM sample is an integer that F32 holds exactly, so the read is lossless.
            DType::I16 => f32::from(i16::from_le_bytes([chunk[0], chunk[1]])),
            other => {
                return Err(Error::weight(
                    tensor,
                    format!(
                        "converting {} is not a floating-point conversion",
                        ops::abi::name(other)
                    ),
                ));
            }
        };

        match to {
            DType::BF16 => converted.extend_from_slice(&bf16::from_f32(value).to_le_bytes()),
            DType::F16 => converted.extend_from_slice(&f16::from_f32(value).to_le_bytes()),
            DType::F32 => converted.extend_from_slice(&value.to_le_bytes()),
            DType::I16 => converted.extend_from_slice(&f32_to_i16(value).to_le_bytes()),
            other => {
                return Err(Error::weight(
                    tensor,
                    format!(
                        "converting to {} is not a floating-point conversion",
                        ops::abi::name(other)
                    ),
                ));
            }
        }
    }
    Ok(converted)
}

/// Whether [`convert`] converts `from` to `to`: one of its pairs, or the same type.
///
/// A load decides this from the element types alone, before any byte is read, so a meta load
/// refuses the pairs a device load refuses.
pub(crate) fn conversion(from: DType, to: DType, tensor: &str) -> Result<()> {
    match (from, to) {
        (DType::BF16, DType::F32)
        | (DType::BF16, DType::F16)
        | (DType::F16, DType::F32)
        | (DType::F16, DType::BF16)
        | (DType::F32, DType::BF16)
        | (DType::F32, DType::F16)
        | (DType::F32, DType::I16)
        | (DType::I16, DType::F32) => Ok(()),
        (same, target) if same == target => Ok(()),
        (source, target) => Err(Error::weight(
            tensor,
            format!(
                "converting {} to {} is not implemented",
                ops::abi::name(source),
                ops::abi::name(target)
            ),
        )),
    }
}

/// The `i16` a sample becomes: nearest, ties to even, saturating at both ends.
///
/// A PCM track is a clip, not a wrap: a sample beyond the range stores at the end of it instead
/// of folding to the opposite sign, and a NaN stores as zero (the saturating cast's value, and a
/// NaN in a checkpoint is already corrupt).
fn f32_to_i16(value: f32) -> i16 {
    let rounded = value.round_ties_even();

    if rounded >= f32::from(i16::MAX) {
        i16::MAX
    } else if rounded <= f32::from(i16::MIN) {
        i16::MIN
    } else {
        rounded as i16
    }
}

/// The `f32` values of `bytes`, which hold `dtype` elements.
pub(crate) fn to_f32(dtype: DType, bytes: &[u8], tensor: &str) -> Result<Vec<f32>> {
    let converted = convert(dtype, DType::F32, bytes, tensor)?;

    Ok(converted
        .as_chunks::<4>()
        .0
        .iter()
        .map(|chunk| f32::from_le_bytes(*chunk))
        .collect())
}

/// `values` as `dtype` elements.
fn from_f32(dtype: DType, values: &[f32], tensor: &str) -> Result<Vec<u8>> {
    let bytes: Vec<u8> = values
        .iter()
        .flat_map(|value| value.to_le_bytes())
        .collect();
    convert(DType::F32, dtype, &bytes, tensor)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_key_names_the_checkpoint_the_type_the_layout_and_the_region() {
        let shard = tempfile::NamedTempFile::new().unwrap();
        let file = FileIdentity::of(shard.path()).unwrap();
        let key = WeightKey {
            files: vec![file.clone()],
            dtype: DType::BF16,
            layout: WeightLayout::UP_GATE,
            tensors: vec!["up".to_owned(), "gate".to_owned()],
            start: 0,
            shape: Shape::from((128, 1536, 2048)),
            stride: None,
            provenance: None,
        };

        assert_eq!(
            key.to_string(),
            format!(
                "{file}|bf16|up_gate|up+gate[0..{}][128, 1536, 2048]",
                128 * 1536 * 2048
            )
        );

        // A strided region and a computed weight add their own fields, in this order.
        let strided = WeightKey {
            stride: Some(64),
            provenance: Some(Provenance::computed("nn::Linear", &[1, 2, 3])),
            ..key
        };
        let text = strided.to_string();
        let tail = text
            .split("|stride_64|computed:nn::Linear:")
            .nth(1)
            .unwrap();
        assert_eq!(tail.len(), 64, "a SHA-256 digest in hexadecimal");
    }

    /// A PCM sample converts to its nearest integer, ties to even, and clamps at both ends: a
    /// clip does not wrap, and the two ends are the values an audio codec actually reaches.
    #[test]
    fn a_sample_converts_to_the_nearest_sixteen_bit_integer() {
        let bytes: Vec<u8> = [
            0.0f32, 0.5, 1.5, 2.5, -0.5, -1.5, 32767.4, 32768.0, -32768.4, -40000.0, 3.0,
        ]
        .iter()
        .flat_map(|value| value.to_le_bytes())
        .collect();

        let converted = convert(DType::F32, DType::I16, &bytes, "pcm").unwrap();
        let samples: Vec<i16> = converted
            .as_chunks::<2>()
            .0
            .iter()
            .map(|pair| i16::from_le_bytes(*pair))
            .collect();
        assert_eq!(
            samples,
            [0, 0, 2, 2, 0, -2, 32767, 32767, -32768, -32768, 3],
            "nearest with ties to even, saturated at both ends"
        );

        // And back: every one of those integers is a float exactly.
        let floats = to_f32(DType::I16, &converted, "pcm").unwrap();
        assert_eq!(
            floats,
            [
                0.0, 0.0, 2.0, 2.0, 0.0, -2.0, 32767.0, 32767.0, -32768.0, -32768.0, 3.0
            ]
        );
    }

    /// Every other pair that names I16 is refused, and the refusal names both types.
    #[test]
    fn a_sample_converts_only_to_and_from_f32() {
        for (from, to) in [
            (DType::BF16, DType::I16),
            (DType::I16, DType::BF16),
            (DType::F16, DType::I16),
            (DType::I16, DType::F16),
            (DType::U8, DType::I16),
            (DType::I16, DType::U8),
        ] {
            let error = convert(from, to, &[0u8; 2], "pcm").unwrap_err().to_string();
            assert!(
                error.contains(ops::abi::name(from)) && error.contains(ops::abi::name(to)),
                "{} to {} was refused without naming both: {error}",
                ops::abi::name(from),
                ops::abi::name(to)
            );
        }
    }

    /// A weight narrowed to BF16 rounds to the nearest value, ties to even, as the tensor
    /// library's conversion does.
    #[test]
    fn a_weight_narrowed_to_bf16_rounds_to_nearest_even() {
        // 1 + 2⁻⁸ + 2⁻⁹ lies three quarters of a BF16 step above one: the nearest value is the
        // next one up. 1 + 2⁻⁸ lies half a step above one: the tie goes to the even one.
        for (value, expected) in [
            (1.0_f32 + 2f32.powi(-8) + 2f32.powi(-9), 0x3f81_u16),
            (1.0_f32 + 2f32.powi(-8), 0x3f80),
        ] {
            let narrowed = convert(DType::F32, DType::BF16, &value.to_le_bytes(), "w").unwrap();
            assert_eq!(u16::from_le_bytes([narrowed[0], narrowed[1]]), expected);

            let library = Tensor::new(&[value], &tensor::Device::Cpu)
                .unwrap()
                .to_dtype(DType::BF16)
                .unwrap()
                .to_vec1::<bf16>()
                .unwrap();
            assert_eq!(library[0].to_bits(), expected);
        }
    }

    #[test]
    fn a_computed_table_s_bytes_are_its_elements_in_row_major_order() {
        let table = Tensor::arange(0_u32, 6, &tensor::Device::Cpu)
            .unwrap()
            .reshape((2, 3))
            .unwrap();
        // The transpose is a strided view: its bytes are the elements it names, in its order.
        let bytes = host_bytes("table", &table.t().unwrap()).unwrap();
        let elements: Vec<u32> = bytes
            .as_chunks::<4>()
            .0
            .iter()
            .map(|chunk| u32::from_le_bytes(*chunk))
            .collect();
        assert_eq!(elements, [0, 3, 1, 4, 2, 5]);
    }
}

/// The class the constants a module computes are filed under: the producer of their retained
/// keys. Its text is part of every stored key of such a constant, so it does not follow the
/// type's name.
const PRODUCER: &str = "nn::weights::Scope";

/// One module's view of a loader: the module's path, and the tensors named under it.
#[derive(Clone)]
pub struct VarBuilder<'l, 'a> {
    loader: &'l WeightLoader<'a>,
    /// The module's path in the checkpoint; empty at the root.
    path: String,
    /// The element type every tensor under this builder is read as, when the module pins one.
    dtype: Option<DType>,
}

impl<'l, 'a> VarBuilder<'l, 'a> {
    /// The builder of `loader`'s checkpoint root.
    pub(crate) fn new(loader: &'l WeightLoader<'a>) -> Self {
        Self {
            loader,
            path: String::new(),
            dtype: None,
        }
    }

    /// The module path this builder names its tensors under: the path a module states its
    /// profiler range with ([`crate::profiler::range`]).
    pub fn path(&self) -> &str {
        &self.path
    }

    /// The full checkpoint name of this module's `name`.
    pub fn name(&self, name: &str) -> String {
        if self.path.is_empty() {
            name.to_owned()
        } else {
            format!("{}.{name}", self.path)
        }
    }

    /// The builder of the child module `prefix`, which inherits this builder's pin.
    pub fn pp(&self, prefix: impl fmt::Display) -> Self {
        Self {
            loader: self.loader,
            path: self.name(&prefix.to_string()),
            dtype: self.dtype,
        }
    }

    /// This builder with every tensor read as `dtype`, whatever the loader's policy states.
    ///
    /// A representation a model pins per module (the reference keeps a timestep embedding in
    /// FP32 and a VAE decoder's projections in FP16 at every preset) is the module's statement,
    /// and the pin is part of each weight's retained key.
    pub fn to_dtype(&self, dtype: DType) -> Self {
        Self {
            loader: self.loader,
            path: self.path.clone(),
            dtype: Some(dtype),
        }
    }

    /// The element type this builder pins its tensors to, when it pins one.
    pub fn dtype(&self) -> Option<DType> {
        self.dtype
    }

    /// Whether the checkpoint holds this module's `name`.
    pub fn contains(&self, name: &str) -> bool {
        self.loader.checkpoint().tensor(&self.name(name)).is_some()
    }

    /// The whole of this module's `name`, a tensor of `shape`.
    ///
    /// # Errors
    ///
    /// When the checkpoint lacks the tensor, holds another element count, stores it packed, or
    /// cannot convert it to the pinned type.
    pub fn get(&self, shape: impl Into<Shape>, name: &str) -> Result<Tensor> {
        self.get_rows(shape, name, 0)
    }

    /// The rows of this module's `name` that start at row `first`: a contiguous window of
    /// `shape`, whose first extent counts the rows and whose other extents are a row's.
    ///
    /// # Errors
    ///
    /// As [`Self::get`], and when the window reaches past the tensor.
    pub fn get_rows(&self, shape: impl Into<Shape>, name: &str, first: usize) -> Result<Tensor> {
        let shape = shape.into();
        let tensor = self.name(name);
        let row: u64 = shape.dims().iter().skip(1).map(|dim| *dim as u64).product();

        let source = WeightSource::Region {
            tensor: tensor.clone(),
            start: first as u64 * row,
            shape: shape.clone(),
        };
        self.load(&tensor, &source, WeightLayout::ROW_MAJOR, &shape, false)
    }

    /// The weight `name` gathered from `source` in `layout`, as a tensor of `shape`, at this
    /// builder's pin; `nonzero` asks that it hold a value ([`WeightLoader::load`]).
    ///
    /// `name` and the tensors `source` names are full checkpoint names ([`Self::name`]): a
    /// source may fuse tensors of several modules.
    ///
    /// # Errors
    ///
    /// As [`WeightLoader::load`], and when a tensor the source names is stored packed in a
    /// scheme a dense read cannot state.
    pub fn load(
        &self,
        name: &str,
        source: &WeightSource,
        layout: WeightLayout,
        shape: &Shape,
        nonzero: bool,
    ) -> Result<Tensor> {
        self.refuse_packed(&source_names(source))?;
        self.loader
            .load(name, source, layout, shape, self.dtype, nonzero)
    }

    /// This module's weight-normalized `name`, stored as `<name>_v` and `<name>_g`, as one
    /// weight ([`WeightLoader::weight_norm`]) at this builder's pin.
    ///
    /// # Errors
    ///
    /// As [`WeightLoader::weight_norm`], and when the weight is stored packed.
    pub fn weight_norm(&self, name: &str) -> Result<Tensor> {
        let tensor = self.name(name);
        self.refuse_packed(std::slice::from_ref(&tensor))?;

        let (value, gain) = (format!("{tensor}_v"), format!("{tensor}_g"));
        self.loader.weight_norm(&tensor, &value, &gain, self.dtype)
    }

    /// A table this module computes instead of reading: `values` encoded as `dtype`, rounded to
    /// nearest with ties to even, published as `<path>.<name>` in `shape`.
    ///
    /// The module path names the constant, and the retained key's provenance digests the bytes
    /// ([`WeightLoader::constant`]), so two modules' constants never share a name and one
    /// module's two computations of different numbers never share storage.
    ///
    /// # Errors
    ///
    /// When `values` is not `shape`'s element count or `dtype` is not F32, BF16 or F16.
    pub fn constant(
        &self,
        name: &str,
        dtype: DType,
        shape: impl Into<Shape>,
        values: &[f32],
    ) -> Result<Tensor> {
        let bytes = ops::values::encode(dtype, values)?;
        self.loader
            .constant(&self.name(name), dtype, &shape.into(), &bytes, PRODUCER)
    }

    /// A table this module computed as the CPU tensor `table`, published as `<path>.<name>`
    /// with the table's shape and element type and its elements unchanged: an index row
    /// (`Tensor::arange`), a table of positions, a table of zeros.
    ///
    /// # Errors
    ///
    /// When `table` is not a CPU tensor of integers or floats.
    pub fn constant_from(&self, name: &str, table: &Tensor) -> Result<Tensor> {
        let tensor = self.name(name);
        let bytes = host_bytes(&tensor, table)?;

        self.loader
            .constant(&tensor, table.dtype(), table.shape(), &bytes, PRODUCER)
    }

    /// A table of zeros of `dtype` this module's launches write once after the load
    /// ([`WeightLoader::writable_zeros`]): it stays writable on the device and is this
    /// process's own.
    ///
    /// # Errors
    ///
    /// As [`WeightLoader::writable_zeros`].
    pub fn writable_zeros(
        &self,
        name: &str,
        dtype: DType,
        shape: impl Into<Shape>,
    ) -> Result<Tensor> {
        self.loader
            .writable_zeros(&self.name(name), dtype, &shape.into())
    }

    /// How the checkpoint stores this module's `name`, by the declaration the model's loader
    /// was given: what a module that has an encoded form chooses its representation by.
    pub fn scheme(&self, name: &str) -> Scheme {
        self.loader.scheme(&self.name(name))
    }

    /// The single positive scale this module's `name` holds ([`WeightLoader::tensor_scale`]).
    ///
    /// # Errors
    ///
    /// As [`WeightLoader::tensor_scale`].
    pub fn tensor_scale(&self, name: &str) -> Result<f32> {
        self.loader.tensor_scale(&self.name(name))
    }

    /// The loader, for a module that reads its own packed fields.
    pub fn loader(&self) -> &'l WeightLoader<'a> {
        self.loader
    }

    /// Refuses a dense read of a weight the checkpoint stores packed, or that the declaration
    /// converts at load.
    fn refuse_packed(&self, names: &[String]) -> Result<()> {
        match names
            .iter()
            .map(|name| (name, self.loader.scheme(name)))
            .find(|(_, scheme)| *scheme != Scheme::Dense)
        {
            None => Ok(()),
            Some((name, Scheme::DynamicFp8 | Scheme::DynamicNvfp4)) => Err(Error::weight(
                name,
                "the precision policy converts this weight at load, and the module reading it \
                 has no encoded form: reading it as dense would serve another precision than the \
                 policy states. Select the checkpoint's own representation for its module",
            )),
            Some((name, _)) => Err(Error::weight(
                name,
                "the checkpoint stores this weight packed, and the module reading it has no \
                 encoded form: reading it as dense would read packed E2M1 as a matrix. Load a \
                 checkpoint whose calibration excludes it",
            )),
        }
    }
}

impl fmt::Debug for VarBuilder<'_, '_> {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("VarBuilder")
            .field("path", &self.path)
            .field("dtype", &self.dtype)
            .finish_non_exhaustive()
    }
}
