//! Weight loader and module-scoped [`VarBuilder`].

use std::borrow::Cow;
use std::fmt;

use half::{bf16, f16};
use tensor::{CpuStorage, DType, Shape, Storage, Tensor};

use super::super::checkpoint::{Checkpoint, FileIdentity, TensorLocation};
use super::super::shards::{dim, last, numel};
use super::store::{
    Layout, PartBlock, Provenance, Region, RetainedWeights, Rows, Span, Tiles, WeightKey,
    WeightSource, regions, stored_bytes,
};
use crate::error::{Error, Result};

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
}

impl<'a> WeightLoader<'a> {
    /// A loader over `checkpoint` publishing to `store`.
    ///
    /// `dtype` is the launch's explicit element type; with none, a weight keeps the checkpoint's
    /// representation.
    pub fn new(
        checkpoint: &'a Checkpoint,
        store: &'a dyn RetainedWeights,
        dtype: Option<DType>,
    ) -> Self {
        Self {
            checkpoint,
            store,
            dtype,
        }
    }

    /// The checkpoint this loader reads.
    pub fn checkpoint(&self) -> &'a Checkpoint {
        self.checkpoint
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
        layout: Layout,
        shape: &Shape,
        pinned: Option<DType>,
        nonzero: bool,
    ) -> Result<Tensor> {
        self.load_with_key(name, source, layout, shape, pinned, nonzero)
            .map(|(tensor, _)| tensor)
    }

    /// As [`Self::load`], also returning the retained [`WeightKey`] the tensor was loaded under so
    /// downstream open-time derivations can incorporate its exact identity into their provenance.
    pub fn load_with_key(
        &self,
        name: &str,
        source: &WeightSource,
        layout: Layout,
        shape: &Shape,
        pinned: Option<DType>,
        nonzero: bool,
    ) -> Result<(Tensor, WeightKey)> {
        let names = source_names(source);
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

        // The bytes the source names, computed from the headers: every bound below is checked
        // on every load, over every store and whether or not the store holds the key, and only
        // the copy waits for the publish.
        // Every bound is checked against the length the header states for each tensor, which is
        // the length of the payload slice a device load copies from.
        let checkpoint = self.checkpoint;
        let spans = spans_in(source, &names, &|name| checkpoint.tensor(name))?;
        let key = WeightKey {
            files,
            dtype,
            layout,
            tensors: names.clone(),
            shape: shape.clone(),
            regions: span_regions(&spans)?,
            provenance: None,
        };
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
        check_arrange(name, shape.dims(), layout)?;
        let held_shape = Shape::from(layout.extents(shape.dims()));

        if let Some(weight) = self.retained(&key, &held_shape)? {
            return Ok((weight, key));
        }
        let weight = self.publish_with(&key, &held_shape, |loader| {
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
            if layout == Layout::ROW_MAJOR {
                Ok(Cow::Owned(converted))
            } else {
                Ok(Cow::Owned(arrange(
                    &converted,
                    shape.dims(),
                    element as usize,
                    layout,
                )?))
            }
        })?;
        Ok((weight, key))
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
        self.weight_norm_with_key(name, v, g, pinned)
            .map(|(tensor, _)| tensor)
    }

    /// As [`Self::weight_norm`], also returning the retained [`WeightKey`].
    pub fn weight_norm_with_key(
        &self,
        name: &str,
        v: &str,
        g: &str,
        pinned: Option<DType>,
    ) -> Result<(Tensor, WeightKey)> {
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
            layout: Layout::ROW_MAJOR,
            // The logical name first: the double underscore marks a computed weight, so the key
            // is a region neither source names on its own.
            tensors: vec![format!("{name}__weight_norm"), v.to_owned(), g.to_owned()],
            shape: value.shape.clone(),
            regions: vec![Region::whole(
                format!("{name}__weight_norm"),
                &extents(&value.shape),
            )],
            provenance: None,
        };
        if let Some(weight) = self.retained(&key, &value.shape)? {
            return Ok((weight, key));
        }

        let (value_dtype, gain_dtype) = (value.dtype, gain.dtype);
        let elements = numel(&value.shape);
        let weight = self.publish_with(&key, &value.shape, |loader| {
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
        })?;
        Ok((weight, key))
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

    /// Retains a group of device-computed weights (`outputs`), each naming `(logical_name, dtype,
    /// shape, provenance)`, through [`RetainedWeights::derive`].
    ///
    /// When the store already retains every output under its key, `write` is not called and the
    /// retained read-only tensors are returned directly; otherwise `write` populates zeroed
    /// writable device tensors in output order and the store publishes them read-only.
    ///
    /// # Errors
    ///
    /// When an output's element type has no whole-byte width, its bytes overflow, `write` fails,
    /// or the store refuses allocation or publication.
    pub fn derive(
        &self,
        outputs: &[(&str, DType, &Shape, Provenance)],
        write: &mut dyn FnMut(&[Tensor]) -> Result<()>,
    ) -> Result<Vec<(Tensor, WeightKey)>> {
        let mut keys = Vec::with_capacity(outputs.len());
        for (name, dtype, shape, provenance) in outputs {
            constant_bytes(name, *dtype, shape)?;
            keys.push(WeightKey {
                provenance: Some(*provenance),
                ..computed_key(name, *dtype, shape)
            });
        }
        let pairs: Vec<(&WeightKey, &Shape)> = keys
            .iter()
            .zip(outputs.iter().map(|(_, _, shape, _)| *shape))
            .collect();
        let tensors = self.store.derive(&pairs, write)?;
        if tensors.len() != keys.len() {
            return Err(Error::weight(
                outputs.first().map_or("derived", |(name, ..)| *name),
                format!(
                    "derived store returned {} tensors for {} requested outputs",
                    tensors.len(),
                    keys.len()
                ),
            ));
        }
        tensors
            .into_iter()
            .zip(keys)
            .zip(outputs.iter().map(|(_, _, shape, _)| *shape))
            .map(|((tensor, key), shape)| Ok((held(&key, shape, tensor)?, key)))
            .collect()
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

    /// The payload bytes of `spans`, concatenated in order ([`Checkpoint::gather`]).
    pub(crate) fn gather(&self, spans: &[Span<'_>]) -> Result<Vec<u8>> {
        self.checkpoint.gather(spans)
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
        layout: Layout::ROW_MAJOR,
        tensors: vec![name.to_owned()],
        shape: shape.clone(),
        regions: vec![Region::whole(name, &extents(shape))],
        provenance: None,
    }
}

/// The extents of `shape`, as a region counts them.
fn extents(shape: &Shape) -> Vec<u64> {
    shape.dims().iter().map(|extent| *extent as u64).collect()
}

/// The regions of the checkpoint tensors `spans` read, in their order ([`regions`]): each span
/// a run of its tensor's row-major elements.
///
/// # Errors
///
/// When a span's tensor has no whole-byte element, or a span is not whole elements of it.
fn span_regions(spans: &[Span<'_>]) -> Result<Vec<Region>> {
    let mut ranges = Vec::with_capacity(spans.len());
    for (location, range) in spans {
        let element = ops::abi::bytes(location.dtype).ok_or_else(|| {
            Error::weight(
                &location.tensor,
                format!("{} has no whole-byte size", ops::abi::name(location.dtype)),
            )
        })?;
        let (start, end) = (range.start as u64, range.end as u64);
        if !start.is_multiple_of(element) || !end.is_multiple_of(element) {
            return Err(Error::weight(
                &location.tensor,
                format!("bytes {start}..{end} are no whole elements of {element} bytes"),
            ));
        }
        ranges.push((
            location.tensor.clone(),
            extents(&location.shape),
            start / element..end / element,
        ));
    }
    Ok(regions(ranges))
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

/// The byte ranges `source` names, in its logical order, over the tensors `locate` finds: the
/// checkpoint's own, or the decoded matrices a weight-only NVFP4 read gathers from.
///
/// Every bound is checked against the length each location states.
fn spans_in<'l>(
    source: &WeightSource,
    names: &[String],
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
            row_spans(tensor, location, element, (*start, rows, row, *row_stride))
        }

        WeightSource::Blocks { parts, .. } => {
            let mut spans = Vec::new();
            for (name, block) in parts {
                spans.extend(block_spans(locate, name, block)?);
            }
            fused(spans, names)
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
            fused(spans, names)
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
            fused(spans, names)
        }
    }
}

/// `spans`, the parts of a fused weight, refused when no part holds a byte.
fn fused<'l>(spans: Vec<Span<'l>>, names: &[String]) -> Result<Vec<Span<'l>>> {
    if spans.iter().all(|(_, range)| range.is_empty()) {
        return Err(Error::weight(
            &names.join("+"),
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

    row_spans(
        name,
        location,
        element,
        (block.start, block.rows, block.columns, block.row_stride),
    )
}

/// The byte ranges of `rows` rows of `columns` elements of `location` (the tensor `name`, of
/// `element`-byte elements), the first row at element `start` and each `row_stride` elements
/// after the one before; checked against the tensor's length.
///
/// Rows that lie back to back (`row_stride == columns`) are one range. Every load computes its
/// weights' spans, a meta load included, and a rank's profile run makes many meta loads at
/// once: a stack of whole tensors (a table stored as hundreds of shards of millions of rows) is
/// then a range a tensor, not 24 bytes of span a row. Rows apart from each other are a range
/// a row, which the reads coalesce ([`crate::load::reads`]).
fn row_spans<'a>(
    name: &str,
    location: &'a TensorLocation,
    element: u64,
    (start, rows, columns, row_stride): (u64, u64, u64, u64),
) -> Result<Vec<Span<'a>>> {
    let length = stored_bytes(location);
    let range = |first_row: u64, last_row: u64| -> Result<Span<'a>> {
        let first = (start + first_row * row_stride) * element;
        let last = (start + last_row * row_stride + columns) * element;
        let (Ok(from), Ok(to)) = (usize::try_from(first), usize::try_from(last)) else {
            return Err(Error::weight(name, "a row is past usize::MAX"));
        };
        if to as u64 > length {
            return Err(Error::weight(
                name,
                format!(
                    "rows {first_row}..={last_row} (bytes {from}..{to}) reach past the tensor's \
                     {length} bytes"
                ),
            ));
        }
        Ok((location, from..to))
    };

    if rows == 0 {
        return Ok(Vec::new());
    }
    if row_stride == columns {
        return Ok(vec![range(0, rows - 1)?]);
    }
    (0..rows).map(|row| range(row, row)).collect()
}

/// Validates that logical extents `shape` satisfy all divisibility and rank invariants required
/// by [`arrange`] for `layout`.
pub fn check_arrange(tensor: &str, shape: &[usize], layout: Layout) -> Result<()> {
    if layout == Layout::ROW_MAJOR {
        return Ok(());
    }
    let &[.., rows, cols] = shape else {
        return Err(Error::weight(
            tensor,
            format!("layout `{layout}` requires at least 2 axes, found {shape:?}"),
        ));
    };
    if let Rows::Shuffled { .. } = layout.rows
        && !rows.is_multiple_of(32)
    {
        return Err(Error::weight(
            tensor,
            format!("layout `{layout}` requires rows ({rows}) % 32 == 0"),
        ));
    }
    if let Rows::Expanded { block: 0 } = layout.rows {
        return Err(Error::weight(
            tensor,
            format!("layout `{layout}` states each row zero times"),
        ));
    }
    // The tiles arrange the padded matrix.
    let (_, padded_cols) = layout.padding.whole((rows, cols));
    if layout.tiles == Tiles::BlockMajorK && !padded_cols.is_multiple_of(64) {
        return Err(Error::weight(
            tensor,
            format!("layout `{layout}` requires cols ({padded_cols}) % 64 == 0"),
        ));
    }
    Ok(())
}

/// Arranges row-major tensor bytes of logical extents `shape` and element width `element` bytes
/// into `layout` (`Rows` permutation, then `Padding` with zeros, then `Tiles` packing,
/// parallelized across leading matrix stacks). The result holds [`Layout::extents`] of `shape`;
/// positions the layout pads hold zeros.
///
/// # Errors
///
/// When `element` is zero, `shape` does not satisfy [`check_arrange`], or `bytes` is not
/// `shape` elements.
pub fn arrange(bytes: &[u8], shape: &[usize], element: usize, layout: Layout) -> Result<Vec<u8>> {
    convert_layout(bytes, shape, element, layout, Direction::Arrange)
}

/// The row-major bytes of a tensor of logical extents `shape` and element width `element` bytes
/// that `layout` holds as `bytes`: the inverse of [`arrange`], the canonical form every layout
/// of the tensor converts to, whatever it pads dropped.
///
/// # Errors
///
/// When `element` is zero, `shape` does not satisfy [`check_arrange`], or `bytes` is not the
/// extents `layout` holds `shape` in ([`Layout::extents`]).
pub fn canonical(bytes: &[u8], shape: &[usize], element: usize, layout: Layout) -> Result<Vec<u8>> {
    convert_layout(bytes, shape, element, layout, Direction::Canonical)
}

/// Which way [`convert_layout`] converts: from the row-major form into a layout, or back.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Direction {
    Arrange,
    Canonical,
}

/// Converts between the row-major bytes of a tensor of logical extents `shape` and the bytes
/// `layout` holds it in, in `direction`.
///
/// Each matrix (the last two axes; every leading axis a stack of them) is converted on its own.
/// Element `(r, c)` of a matrix lies in the held matrix at one position ([`held_position`]), and
/// the elements of a row that share a run of the layout's tile width lie back to back there, so
/// both directions copy whole runs.
fn convert_layout(
    bytes: &[u8],
    shape: &[usize],
    element: usize,
    layout: Layout,
    direction: Direction,
) -> Result<Vec<u8>> {
    if element == 0 {
        return Err(Error::weight("", "arrange requires non-zero element width"));
    }
    if layout == Layout::ROW_MAJOR {
        return Ok(bytes.to_vec());
    }
    check_arrange("", shape, layout)?;

    let &[ref leading @ .., stored_rows, cols] = shape else {
        unreachable!("check_arrange verified rank >= 2");
    };
    let matrices = leading.iter().try_fold(1usize, |acc, &dim| {
        acc.checked_mul(dim)
            .ok_or_else(|| Error::weight("", "arrange leading extent overflow"))
    })?;
    let row_major = matrices
        .checked_mul(stored_rows)
        .and_then(|v| v.checked_mul(cols))
        .and_then(|v| v.checked_mul(element))
        .ok_or_else(|| Error::weight("", "arrange byte length overflow"))?;
    let held_shape = layout.extents(shape);
    let held_elems = held_shape.iter().try_fold(1usize, |acc, &dim| {
        acc.checked_mul(dim)
            .ok_or_else(|| Error::weight("", "arrange output extent overflow"))
    })?;
    let held_bytes = held_elems
        .checked_mul(element)
        .ok_or_else(|| Error::weight("", "arrange output byte length overflow"))?;

    let (input, output) = match direction {
        Direction::Arrange => (row_major, held_bytes),
        Direction::Canonical => (held_bytes, row_major),
    };
    if bytes.len() != input {
        return Err(Error::weight(
            "",
            format!(
                "a layout conversion received {} bytes, expected {input} for {shape:?} in \
                 `{layout}` ({element} B/elem)",
                bytes.len()
            ),
        ));
    }
    let rows = match layout.rows {
        Rows::Expanded { block } => stored_rows
            .checked_mul(block as usize)
            .ok_or_else(|| Error::weight("", "arrange expanded row count overflow"))?,
        _ => stored_rows,
    };
    if matrices == 0 || rows == 0 || cols == 0 {
        return Ok(vec![0u8; output]);
    }

    let dest_rows = held_rows(layout.rows, rows);
    // The tiles arrange the padded matrix: its rows and columns past the matrix's own are the
    // zeros the output starts as.
    let (padded_rows, padded_cols) = layout.padding.whole((rows, cols));
    let width = match layout.tiles {
        Tiles::RowMajor => cols,
        Tiles::BlockMajorK => 64,
        Tiles::Swizzled => 4,
    };
    let row_major_matrix = stored_rows * cols * element;
    let held_matrix = held_bytes / matrices;

    // One matrix: each run of `width` columns of each row, copied between its row-major
    // position and its held one. Expanded rows replicate each stored row `block` times on arrange
    // and recover the first copy on canonicalization.
    let convert_matrix = |source: &[u8], target: &mut [u8]| match layout.rows {
        Rows::Expanded { block } => {
            let block = block as usize;
            match direction {
                Direction::Arrange => {
                    for (r, &held_row) in dest_rows.iter().enumerate() {
                        let stored_r = r / block;
                        for c in (0..cols).step_by(width) {
                            let run = width.min(cols - c) * element;
                            let plain = (stored_r * cols + c) * element;
                            let held =
                                held_position(layout.tiles, padded_rows, padded_cols, held_row, c)
                                    * element;
                            target[held..held + run].copy_from_slice(&source[plain..plain + run]);
                        }
                    }
                }
                Direction::Canonical => {
                    for stored_r in 0..stored_rows {
                        let held_row = dest_rows[stored_r * block];
                        for c in (0..cols).step_by(width) {
                            let run = width.min(cols - c) * element;
                            let plain = (stored_r * cols + c) * element;
                            let held =
                                held_position(layout.tiles, padded_rows, padded_cols, held_row, c)
                                    * element;
                            target[plain..plain + run].copy_from_slice(&source[held..held + run]);
                        }
                    }
                }
            }
        }
        Rows::Stored | Rows::Shuffled { .. } => {
            for (r, &held_row) in dest_rows.iter().enumerate() {
                for c in (0..cols).step_by(width) {
                    let run = width.min(cols - c) * element;
                    let plain = (r * cols + c) * element;
                    let held = held_position(layout.tiles, padded_rows, padded_cols, held_row, c)
                        * element;
                    let (from, to) = match direction {
                        Direction::Arrange => (plain, held),
                        Direction::Canonical => (held, plain),
                    };
                    target[to..to + run].copy_from_slice(&source[from..from + run]);
                }
            }
        }
    };
    let (source_matrix, target_matrix) = match direction {
        Direction::Arrange => (row_major_matrix, held_matrix),
        Direction::Canonical => (held_matrix, row_major_matrix),
    };

    let mut out = vec![0u8; output];
    if matrices == 1 {
        convert_matrix(bytes, &mut out);
        return Ok(out);
    }

    // Parallel across the leading matrix stacks: each worker converts whole matrices.
    let workers = std::thread::available_parallelism()
        .map(std::num::NonZeroUsize::get)
        .unwrap_or(1)
        .clamp(1, matrices);
    let chunk_matrices = matrices.div_ceil(workers);
    let convert_ref = &convert_matrix;
    std::thread::scope(|scope| {
        for (chunk_idx, target_chunk) in out.chunks_mut(chunk_matrices * target_matrix).enumerate()
        {
            let first = chunk_idx * chunk_matrices;
            let count = target_chunk.len() / target_matrix;
            let source_chunk = &bytes[first * source_matrix..(first + count) * source_matrix];
            scope.spawn(move || {
                for local in 0..count {
                    convert_ref(
                        &source_chunk[local * source_matrix..(local + 1) * source_matrix],
                        &mut target_chunk[local * target_matrix..(local + 1) * target_matrix],
                    );
                }
            });
        }
    });
    Ok(out)
}

/// A layout conversion of one matrix as a gather of equal runs of bytes, which a device runs as
/// one kernel over every matrix of a stack: the converted matrix is its runs in order, run `j`
/// the input matrix's run `index[j]`, or zeros where `index[j]` is [`Runs::ZERO`] (a position the
/// layout pads). [`arrange_runs`] and [`canonical_runs`] state [`arrange`] and [`canonical`] of
/// one matrix this way; applying them gives the same bytes.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Runs {
    /// The bytes of every run of both matrices.
    pub run: usize,
    /// The bytes of one input matrix.
    pub input: usize,
    /// For each run of the converted matrix, in order, the input run it copies.
    pub index: Vec<u32>,
}

impl Runs {
    /// The index of a run the converted matrix holds zeros in.
    pub const ZERO: u32 = u32::MAX;

    /// The bytes of one converted matrix.
    pub fn output(&self) -> usize {
        self.index.len() * self.run
    }

    /// The conversion of `matrices` input matrices back to back in `input`, on the host.
    ///
    /// # Errors
    ///
    /// When `input` is not `matrices` input matrices.
    pub fn apply(&self, input: &[u8], matrices: usize) -> Result<Vec<u8>> {
        if input.len() != matrices * self.input {
            return Err(Error::weight(
                "",
                format!(
                    "a gather of runs received {} bytes, not {matrices} matrices of {}",
                    input.len(),
                    self.input
                ),
            ));
        }
        let mut output = vec![0u8; matrices * self.output()];
        for matrix in 0..matrices {
            let from = &input[matrix * self.input..(matrix + 1) * self.input];
            let into = &mut output[matrix * self.output()..(matrix + 1) * self.output()];
            for (run, &source) in self.index.iter().enumerate() {
                if source != Self::ZERO {
                    let at = source as usize * self.run;
                    into[run * self.run..(run + 1) * self.run]
                        .copy_from_slice(&from[at..at + self.run]);
                }
            }
        }
        Ok(output)
    }
}

/// [`arrange`] of one matrix of `rows` x `cols` elements of `element` bytes into `layout`, as a
/// gather of runs from its row-major bytes.
///
/// # Errors
///
/// As [`check_arrange`], and when `element` is zero.
pub fn arrange_runs(rows: usize, cols: usize, element: usize, layout: Layout) -> Result<Runs> {
    layout_runs(rows, cols, element, layout, Direction::Arrange)
}

/// [`canonical`] of one matrix of `rows` x `cols` elements of `element` bytes held in `layout`,
/// as a gather of runs from its held bytes.
///
/// # Errors
///
/// As [`check_arrange`], and when `element` is zero.
pub fn canonical_runs(rows: usize, cols: usize, element: usize, layout: Layout) -> Result<Runs> {
    layout_runs(rows, cols, element, layout, Direction::Canonical)
}

/// The runs of [`arrange_runs`] or [`canonical_runs`]. A run is the widest stretch of a row that
/// lies back to back in both forms and divides every row: the layout's tile width, or the row,
/// whichever divides the other ([`convert_layout`] copies the same stretches).
fn layout_runs(
    stored_rows: usize,
    cols: usize,
    element: usize,
    layout: Layout,
    direction: Direction,
) -> Result<Runs> {
    if element == 0 || stored_rows == 0 || cols == 0 {
        return Err(Error::weight(
            "",
            "a gather of runs converts a matrix of whole elements",
        ));
    }
    check_arrange("", &[stored_rows, cols], layout)?;

    let rows = match layout.rows {
        Rows::Expanded { block } => stored_rows
            .checked_mul(block as usize)
            .ok_or_else(|| Error::weight("", "arrange expanded row count overflow"))?,
        _ => stored_rows,
    };
    let width = match layout.tiles {
        Tiles::RowMajor => cols,
        Tiles::BlockMajorK => 64,
        Tiles::Swizzled => 4,
    };
    // The tiles arrange the padded matrix ([`convert_layout`]): a run divides its rows, a tile
    // and a padded row, so every run starts at a multiple of its length in both forms.
    let (padded_rows, padded_cols) = layout.padding.whole((rows, cols));
    let run_elements = gcd(gcd(width, cols), padded_cols);
    let run = run_elements * element;
    let plain_runs = stored_rows * cols / run_elements;
    let held_runs = layout
        .extents(&[stored_rows, cols])
        .iter()
        .product::<usize>()
        / run_elements;
    let to_index = |value: usize| {
        u32::try_from(value)
            .ok()
            .filter(|value| *value != Runs::ZERO)
            .ok_or_else(|| Error::weight("", "a matrix of more runs than a gather numbers"))
    };

    let (input, length) = match direction {
        Direction::Arrange => (plain_runs, held_runs),
        Direction::Canonical => (held_runs, plain_runs),
    };
    let mut index = vec![Runs::ZERO; length];
    let dest_rows = held_rows(layout.rows, rows);
    match layout.rows {
        Rows::Expanded { block } => {
            let block = block as usize;
            match direction {
                Direction::Arrange => {
                    for (r, &held_row) in dest_rows.iter().enumerate() {
                        let stored_r = r / block;
                        for c in (0..cols).step_by(run_elements) {
                            let plain = (stored_r * cols + c) / run_elements;
                            let held =
                                held_position(layout.tiles, padded_rows, padded_cols, held_row, c)
                                    / run_elements;
                            index[held] = to_index(plain)?;
                        }
                    }
                }
                Direction::Canonical => {
                    for stored_r in 0..stored_rows {
                        let held_row = dest_rows[stored_r * block];
                        for c in (0..cols).step_by(run_elements) {
                            let plain = (stored_r * cols + c) / run_elements;
                            let held =
                                held_position(layout.tiles, padded_rows, padded_cols, held_row, c)
                                    / run_elements;
                            index[plain] = to_index(held)?;
                        }
                    }
                }
            }
        }
        Rows::Stored | Rows::Shuffled { .. } => {
            for (r, &held_row) in dest_rows.iter().enumerate() {
                for c in (0..cols).step_by(run_elements) {
                    let plain = (r * cols + c) / run_elements;
                    let held = held_position(layout.tiles, padded_rows, padded_cols, held_row, c)
                        / run_elements;
                    match direction {
                        Direction::Arrange => index[held] = to_index(plain)?,
                        Direction::Canonical => index[plain] = to_index(held)?,
                    }
                }
            }
        }
    }

    Ok(Runs {
        run,
        input: input * run,
        index,
    })
}

/// The greatest common divisor of `a` and `b`.
fn gcd(mut a: usize, mut b: usize) -> usize {
    while b != 0 {
        (a, b) = (b, a % b);
    }
    a
}

/// The row each row of a matrix of `rows` rows is held at under `order`.
fn held_rows(order: Rows, rows: usize) -> Vec<usize> {
    match order {
        Rows::Stored | Rows::Expanded { .. } => (0..rows).collect(),
        Rows::Shuffled { gated } => {
            let half = rows / 2;
            (0..rows)
                .map(|r| {
                    let interleaved = match (gated, r < half) {
                        (true, true) => 2 * r,
                        (true, false) => 2 * (r - half) + 1,
                        (false, _) => r,
                    };
                    (interleaved / 32) * 32 + (interleaved % 4) * 8 + (interleaved % 32) / 4
                })
                .collect()
        }
    }
}

/// The element of a held matrix of `rows` x `cols` logical elements under `tiles` that holds
/// column `c` of the row held at `row`.
fn held_position(tiles: Tiles, rows: usize, cols: usize, row: usize, c: usize) -> usize {
    match tiles {
        Tiles::RowMajor => row * cols + c,
        // `[cols / 64, rows, 64]`.
        Tiles::BlockMajorK => (c / 64 * rows + row) * 64 + c % 64,
        // The 128x4 atom over columns padded to 4 ([`Tiles::Swizzled`]).
        Tiles::Swizzled => {
            let padded_cols = cols.div_ceil(4) * 4;
            (row / 128) * (128 * padded_cols)
                + (row % 32) * 16
                + ((row % 128) / 32) * 4
                + (c / 4) * 512
                + c % 4
        }
    }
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
    use std::ops::Range;

    use super::*;

    /// Every layout a weight is held in: each row order beside each tile packing.
    fn layouts() -> Vec<Layout> {
        let rows = [
            Rows::Stored,
            Rows::Shuffled { gated: false },
            Rows::Shuffled { gated: true },
        ];
        let tiles = [Tiles::RowMajor, Tiles::BlockMajorK, Tiles::Swizzled];
        rows.iter()
            .flat_map(|rows| tiles.iter().map(|tiles| Layout::new(*rows, *tiles)))
            .flat_map(|layout| [layout, layout.padded(128, 1), layout.padded(1, 64)])
            .collect()
    }

    /// A conversion as a gather of runs gives the bytes [`arrange`] and [`canonical`] give, for
    /// every layout (padded to the products' tiles among them), element width and matrix shape
    /// a layout holds (padded rows and columns among them), over a stack of matrices: the
    /// device's conversion is bit-exact with the host's.
    #[test]
    fn a_gather_of_runs_converts_every_layout_as_the_host_does() {
        let matrices = 3;
        for layout in layouts() {
            for &(rows, cols) in &[(32, 64), (64, 128), (160, 6), (128, 192), (96, 384)] {
                if check_arrange("", &[rows, cols], layout).is_err() {
                    continue;
                }
                for element in [1, 2, 4] {
                    let shape = [matrices, rows, cols];
                    let plain: Vec<u8> = (0..matrices * rows * cols * element)
                        .map(|byte| (byte * 7 % 251) as u8)
                        .collect();
                    let held = arrange(&plain, &shape, element, layout).unwrap();

                    let runs = arrange_runs(rows, cols, element, layout).unwrap();
                    assert_eq!(
                        runs.apply(&plain, matrices).unwrap(),
                        held,
                        "{layout} {rows}x{cols}x{element}: arranged"
                    );
                    let runs = canonical_runs(rows, cols, element, layout).unwrap();
                    assert_eq!(
                        runs.apply(&held, matrices).unwrap(),
                        canonical(&held, &shape, element, layout).unwrap(),
                        "{layout} {rows}x{cols}x{element}: canonical"
                    );
                }
            }
        }
    }

    #[test]
    fn a_key_names_the_checkpoint_the_type_the_layout_and_the_region() {
        let shard = tempfile::NamedTempFile::new().unwrap();
        let file = FileIdentity::of(shard.path()).unwrap();
        let key = WeightKey {
            files: vec![file.clone(), file.clone()],
            dtype: DType::BF16,
            layout: Layout::new(Rows::Shuffled { gated: true }, Tiles::BlockMajorK),
            tensors: vec!["up".to_owned(), "gate".to_owned()],
            shape: Shape::from((2, 64, 64)),
            regions: vec![
                Region {
                    tensor: "up".to_owned(),
                    extents: vec![4, 32, 64],
                    runs: vec![vec![(3, 1), (0, 1)], vec![(0, 32)], vec![(0, 64)]],
                },
                Region::whole("gate", &[2, 32, 64]),
            ],
            provenance: None,
        };

        assert_eq!(
            key.to_string(),
            format!(
                "{file}+{file}|bf16|up_gate_block_k|up+gate|up[4, 32, 64]{{3+1,0+1;0+32;0+64}}+\
                 gate[2, 32, 64]{{0+2;0+32;0+64}}[2, 64, 64]"
            )
        );

        // A computed weight adds its provenance last.
        let computed = WeightKey {
            provenance: Some(Provenance::computed("nn::Linear", &[1, 2, 3])),
            ..key
        };
        let text = computed.to_string();
        let tail = text.split("|computed:nn::Linear:").nth(1).unwrap();
        assert_eq!(tail.len(), 64, "a SHA-256 digest in hexadecimal");
    }

    /// The elements `elements` of `tensor` of `extents`, as a read names them.
    fn range(
        tensor: &str,
        extents: &[u64],
        elements: Range<u64>,
    ) -> (String, Vec<u64>, Range<u64>) {
        (tensor.to_owned(), extents.to_vec(), elements)
    }

    #[test]
    fn a_column_block_read_row_by_row_is_one_region() {
        // Columns 4..8 of a [3, 8] tensor, one read a row, as a row-parallel shard reads them.
        let rows = (0..3).map(|row| range("o", &[3, 8], row * 8 + 4..row * 8 + 8));
        assert_eq!(
            regions(rows),
            vec![Region {
                tensor: "o".to_owned(),
                extents: vec![3, 8],
                runs: vec![vec![(0, 3)], vec![(4, 4)]],
            }]
        );

        // Rows 2..6 of a [8, 4] tensor read at once: one run of the split axis.
        assert_eq!(
            regions([range("q", &[8, 4], 8..24)]),
            vec![Region {
                tensor: "q".to_owned(),
                extents: vec![8, 4],
                runs: vec![vec![(2, 4)], vec![(0, 4)]],
            }]
        );
    }

    #[test]
    fn a_range_that_cuts_rows_is_the_boxes_of_its_elements() {
        // Elements 3..13 of a [4, 4] tensor: the end of row 0, rows 1 and 2, the start of row 3.
        assert_eq!(
            regions([range("t", &[4, 4], 3..13)]),
            vec![
                Region {
                    tensor: "t".to_owned(),
                    extents: vec![4, 4],
                    runs: vec![vec![(0, 1)], vec![(3, 1)]],
                },
                Region {
                    tensor: "t".to_owned(),
                    extents: vec![4, 4],
                    runs: vec![vec![(1, 2)], vec![(0, 4)]],
                },
                Region {
                    tensor: "t".to_owned(),
                    extents: vec![4, 4],
                    runs: vec![vec![(3, 1)], vec![(0, 1)]],
                },
            ]
        );
    }

    #[test]
    fn experts_in_another_order_are_runs_of_one_region_and_fused_tensors_their_own() {
        // Experts 2, 0 and 1 of a [3, 2, 4] stack, then the whole of another tensor.
        let stack = [2, 0, 1].map(|expert| range("w", &[3, 2, 4], expert * 8..expert * 8 + 8));
        let read = stack.into_iter().chain([range("b", &[2, 4], 0..8)]);
        assert_eq!(
            regions(read),
            vec![
                Region {
                    tensor: "w".to_owned(),
                    extents: vec![3, 2, 4],
                    runs: vec![vec![(2, 1), (0, 2)], vec![(0, 2)], vec![(0, 4)]],
                },
                Region::whole("b", &[2, 4]),
            ]
        );
    }

    /// Row-major bytes of `shape` elements of `element` bytes, every byte distinct where it can be.
    fn plain(shape: &[usize], element: usize) -> Vec<u8> {
        let count = shape.iter().product::<usize>() * element;
        (0..count).map(|index| (index % 251) as u8 + 1).collect()
    }

    #[test]
    fn every_layout_converts_back_to_its_row_major_form() {
        let layouts = [
            Layout::new(Rows::Shuffled { gated: true }, Tiles::RowMajor),
            Layout::new(Rows::Shuffled { gated: false }, Tiles::RowMajor),
            Layout::new(Rows::Stored, Tiles::BlockMajorK),
            Layout::new(Rows::Shuffled { gated: true }, Tiles::BlockMajorK),
            Layout::new(Rows::Shuffled { gated: false }, Tiles::BlockMajorK),
            Layout::new(Rows::Stored, Tiles::Swizzled),
        ];
        for layout in layouts {
            // A stack of two matrices whose rows and columns the layout's units divide, of two-
            // byte elements.
            let shape = [2, 64, 128];
            let bytes = plain(&shape, 2);
            let held = arrange(&bytes, &shape, 2, layout).unwrap();
            assert_eq!(
                canonical(&held, &shape, 2, layout).unwrap(),
                bytes,
                "{layout}"
            );
        }
    }

    #[test]
    fn swizzled_scales_pad_with_zeros_and_drop_the_padding_back() {
        // 130 rows of 6 one-byte scales: held as 256 rows of 8 columns.
        let layout = Layout::new(Rows::Stored, Tiles::Swizzled);
        let shape = [130, 6];
        let bytes = plain(&shape, 1);
        let held = arrange(&bytes, &shape, 1, layout).unwrap();
        assert_eq!(held.len(), 256 * 8);

        // Every byte the rows and columns hold lies once in the held form; the rest are zero.
        assert_eq!(held.iter().filter(|byte| **byte != 0).count(), 130 * 6);
        assert_eq!(canonical(&held, &shape, 1, layout).unwrap(), bytes);

        // A held form of other extents is refused.
        assert!(canonical(&held[..held.len() - 1], &shape, 1, layout).is_err());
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
        self.load(&tensor, &source, Layout::ROW_MAJOR, &shape, false)
    }

    /// The weight `name` gathered from `source` in `layout`, as a tensor of `shape`, at this
    /// builder's pin; `nonzero` asks that it hold a value ([`WeightLoader::load`]).
    ///
    /// `name` and the tensors `source` names are full checkpoint names ([`Self::name`]): a
    /// source may fuse tensors of several modules.
    ///
    /// # Errors
    ///
    /// As [`WeightLoader::load`].
    pub fn load(
        &self,
        name: &str,
        source: &WeightSource,
        layout: Layout,
        shape: &Shape,
        nonzero: bool,
    ) -> Result<Tensor> {
        self.loader
            .load(name, source, layout, shape, self.dtype, nonzero)
    }

    /// As [`Self::load`], also returning the retained [`WeightKey`].
    pub fn load_with_key(
        &self,
        name: &str,
        source: &WeightSource,
        layout: Layout,
        shape: &Shape,
        nonzero: bool,
    ) -> Result<(Tensor, WeightKey)> {
        self.loader
            .load_with_key(name, source, layout, shape, self.dtype, nonzero)
    }

    /// This module's weight-normalized `name`, stored as `<name>_v` and `<name>_g`, as one
    /// weight ([`WeightLoader::weight_norm`]) at this builder's pin.
    ///
    /// # Errors
    ///
    /// As [`WeightLoader::weight_norm`].
    pub fn weight_norm(&self, name: &str) -> Result<Tensor> {
        let tensor = self.name(name);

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
