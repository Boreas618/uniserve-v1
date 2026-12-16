//! Weight loader and module-scoped [`VarBuilder`].

use std::borrow::Cow;
use std::collections::{HashMap, HashSet};
use std::fmt;

use tensor::{DType, Shape, Tensor};

use crate::checkpoint::{Checkpoint, FileIdentity, Run, TensorLocation};
use crate::error::{Error, Result};
use crate::layout::{
    arrange, check_arrange, conversion, convert, from_f32, host_bytes, to_f32, whole_byte_size,
};
use crate::shards::{dim, last, numel};
use crate::store::{
    ElementRun, Layout, PartBlock, Provenance, Region, Residency, RetainedWeights, WeightKey,
    WeightSource, regions, stored_bytes,
};

/// Contract for loading, converting, and publishing weights from a checkpoint into retained
/// storage.
///
/// [`CheckpointLoader`] is the standard implementation backed by a [`Checkpoint`] and a
/// [`RetainedWeights`] store; [`VarBuilder`] borrows any `&dyn WeightLoader` to scope tensor
/// names by module path and per-module element-type pin.
pub trait WeightLoader {
    /// The checkpoint this loader reads.
    fn checkpoint(&self) -> &Checkpoint;

    /// Loads the weight `name` from `source` in `layout` as `shape`, returning both its tensor
    /// and the retained [`WeightKey`] it was filed under so downstream open-time derivations can
    /// incorporate its exact identity into their provenance.
    ///
    /// # Errors
    ///
    /// When the checkpoint lacks a tensor the source names, the source reaches past one, the
    /// element types cannot be converted, the layout cannot be produced from the source, or the
    /// store refuses.
    fn load_with_key(
        &self,
        name: &str,
        source: &WeightSource,
        layout: Layout,
        shape: &Shape,
        pinned: Option<DType>,
        nonzero: bool,
    ) -> Result<(Tensor, WeightKey)>;

    /// As [`Self::load_with_key`], filing the retained weight with `residency` (`Device` HBM or
    /// `HostMapped` zero-copy NUMA host memory).
    fn load_with_residency(
        &self,
        name: &str,
        source: &WeightSource,
        (layout, residency): (Layout, Residency),
        shape: &Shape,
        pinned: Option<DType>,
        nonzero: bool,
    ) -> Result<(Tensor, WeightKey)> {
        let _ = residency;
        self.load_with_key(name, source, layout, shape, pinned, nonzero)
    }

    /// Publishes the weight-normalized form of `v` and `g` as one weight, returning both its
    /// tensor and the retained [`WeightKey`].
    ///
    /// # Errors
    ///
    /// When a tensor is missing, the gain is not one magnitude per output channel, or an element
    /// type is not floating point.
    fn weight_norm_with_key(
        &self,
        name: &str,
        v: &str,
        g: &str,
        pinned: Option<DType>,
    ) -> Result<(Tensor, WeightKey)>;

    /// The single positive scale the tensor named `tensor` holds, as the checkpoint states it.
    ///
    /// # Errors
    ///
    /// When the tensor is missing or not one floating number, or its value is zero, negative or
    /// not finite.
    fn tensor_scale(&self, tensor: &str) -> Result<f32>;

    /// Publishes host-computed `bytes` as a retained constant weight under `producer`.
    ///
    /// # Errors
    ///
    /// When `bytes` is not `shape` elements of `dtype`, or `dtype` has no whole-byte element.
    fn constant(
        &self,
        name: &str,
        dtype: DType,
        shape: &Shape,
        bytes: &[u8],
        producer: &'static str,
    ) -> Result<Tensor>;

    /// A table of `shape` elements of `dtype`, all zero, that the model writes once after the
    /// load ([`RetainedWeights::writable`]).
    ///
    /// # Errors
    ///
    /// When `dtype` has no whole-byte element size, the table's bytes overflow, or the store
    /// cannot hold it.
    fn writable_zeros(&self, name: &str, dtype: DType, shape: &Shape) -> Result<Tensor>;

    /// Retains a group of device-computed weights (`outputs`), each naming `(logical_name, dtype,
    /// shape, provenance)`, through [`RetainedWeights::derive`].
    ///
    /// # Errors
    ///
    /// When an output's element type has no whole-byte width, its bytes overflow, `write` fails,
    /// or the store refuses allocation or publication.
    fn derive(
        &self,
        outputs: &[(&str, DType, &Shape, Provenance)],
        write: &mut dyn FnMut(&[Tensor]) -> Result<()>,
    ) -> Result<Vec<(Tensor, WeightKey)>>;

    /// Loads the weight `name` from `source`, converting and publishing it the first time and
    /// reusing it afterwards.
    ///
    /// `shape` is the logical extents the weight is returned in, `layout` the arrangement its
    /// reading operator declares. `pinned` is the element type this tensor is read as whatever
    /// the deployment states, and `nonzero` refuses an all-zero payload read.
    ///
    /// # Errors
    ///
    /// As [`Self::load_with_key`].
    fn load(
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

    /// Publishes the weight-normalized form of `v` and `g` as one weight.
    ///
    /// # Errors
    ///
    /// As [`Self::weight_norm_with_key`].
    fn weight_norm(&self, name: &str, v: &str, g: &str, pinned: Option<DType>) -> Result<Tensor> {
        self.weight_norm_with_key(name, v, g, pinned)
            .map(|(tensor, _)| tensor)
    }

    /// The builder of the checkpoint's root: its tensors are named as the checkpoint names them,
    /// and a module's are reached by pushing its path ([`VarBuilder::pp`]).
    fn root(&self) -> VarBuilder<'_>
    where
        Self: Sized,
    {
        VarBuilder::new(self)
    }
}

impl dyn WeightLoader + '_ {
    /// The builder of the checkpoint's root for a dynamically dispatched loader.
    pub fn root(&self) -> VarBuilder<'_> {
        VarBuilder::new(self)
    }
}

/// The boundary between a checkpoint and retained storage: converts a weight once and publishes
/// it.
///
/// A loader reads each weight's payload, converts it and publishes it to its
/// [`RetainedWeights`] store, unless the store already holds the weight's key: then it reads
/// nothing. What a load is follows from the store: a device's retained storage, the CPU's,
/// or a profile run's ([`MetaWeights`](crate::MetaWeights)), which holds every key and so makes a
/// load that reads no weight's payload. Every refusal a load decides from a tensor's name,
/// element type or extents is the same over every store; a refusal that depends on a weight's
/// values (an all-zero matrix asked to hold a value) is made where its bytes are produced.
pub struct CheckpointLoader<'a> {
    /// The checkpoint the weights come from.
    checkpoint: &'a Checkpoint,
    /// Where the weights go.
    store: &'a dyn RetainedWeights,
    /// The element type every weight is read as unless the model pins another: the launch's
    /// explicit choice, or `None` for the checkpoint's own.
    dtype: Option<DType>,
}

impl<'a> CheckpointLoader<'a> {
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

    /// This loader over another checkpoint: the same store, the same element type, a different
    /// shard set.
    ///
    /// A pipeline root holds one stage per subdirectory (`transformer/`, `vae/`,
    /// `text_encoder/`, …), each with its own index and its own file identities, so a model
    /// crate opens the root once and reads every stage through one store: a weight converted
    /// once for one stage is reused for another and never converted twice.
    ///
    /// # Errors
    ///
    /// [`Error::Policy`] when the element type does not describe `checkpoint`.
    pub fn reborrow<'b>(&'b self, checkpoint: &'b Checkpoint) -> Result<CheckpointLoader<'b>> {
        self.check_policy(checkpoint)?;

        Ok(CheckpointLoader {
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

    /// The element type the weight of the checkpoint tensors `names`, stored as `checkpoint`,
    /// is retained as.
    fn target_dtype(
        &self,
        names: &[String],
        checkpoint: DType,
        pinned: Option<DType>,
    ) -> Result<DType> {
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

    /// The payload bytes of `runs`, concatenated in order ([`Checkpoint::gather`]).
    pub(crate) fn gather(&self, runs: &[Run<'_>]) -> Result<Vec<u8>> {
        self.checkpoint.gather(runs)
    }
}

impl WeightLoader for CheckpointLoader<'_> {
    fn checkpoint(&self) -> &Checkpoint {
        self.checkpoint
    }

    fn load_with_key(
        &self,
        name: &str,
        source: &WeightSource,
        layout: Layout,
        shape: &Shape,
        pinned: Option<DType>,
        nonzero: bool,
    ) -> Result<(Tensor, WeightKey)> {
        self.load_with_residency(
            name,
            source,
            (layout, Residency::Device),
            shape,
            pinned,
            nonzero,
        )
    }

    fn load_with_residency(
        &self,
        name: &str,
        source: &WeightSource,
        (layout, residency): (Layout, Residency),
        shape: &Shape,
        pinned: Option<DType>,
        nonzero: bool,
    ) -> Result<(Tensor, WeightKey)> {
        self.check_policy(self.checkpoint)?;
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

        // Each tensor the source names is located once; its file and its element type are read
        // off that location.
        let checkpoint = self.checkpoint;
        let located = names
            .iter()
            .map(|name| checkpoint.locate(name))
            .collect::<Result<Vec<_>>>()?;
        let files = located
            .iter()
            .map(|location| checkpoint.identity_at(location).clone())
            .collect();
        let source_dtype = stored_dtype(&located)?;
        let dtype = self.target_dtype(&names, source_dtype, pinned)?;

        // The bytes the source names, computed from the headers: every bound below is checked
        // on every load, over every store and whether or not the store holds the key, and only
        // the copy waits for the publish.
        // Every bound is checked against the length the header states for each tensor, which is
        // the length of the payload slice a device load copies from. The runs, the bounds and
        // the key take time in the runs, not in the rows they read: a store that holds the key
        // (a meta load, a weight retained already) visits no row.
        let runs = runs_in(source, &names, &located)?;
        let key = WeightKey {
            files,
            dtype,
            stored: source_dtype,
            layout,
            tensors: names.clone(),
            shape: shape.clone(),
            regions: run_regions(&runs)?,
            provenance: None,
            residency,
        };
        if source_dtype != dtype {
            conversion(source_dtype, dtype, name)?;
        }

        let source_element = whole_byte_size(name, source_dtype)?;
        let element = whole_byte_size(name, dtype)?;
        let expected = numel(shape)
            .checked_mul(element)
            .ok_or_else(|| Error::weight(name, "the weight's bytes overflow"))?;
        let read = runs.iter().map(|run| run.bytes() as u64).sum::<u64>();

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
            let bytes = loader.gather(&runs)?;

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

    fn weight_norm_with_key(
        &self,
        name: &str,
        v: &str,
        g: &str,
        pinned: Option<DType>,
    ) -> Result<(Tensor, WeightKey)> {
        self.check_policy(self.checkpoint)?;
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
            // Computed in FP32 from both tensors, so no checkpoint tensor gives it as stored.
            stored: dtype,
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
            residency: Residency::Device,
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
                if !sum.is_finite() || sum == 0.0 {
                    return Err(Error::weight(
                        name,
                        format!("channel {channel} has zero or non-finite L2 norm ({sum})"),
                    ));
                }
                let scale = gain / sum.sqrt();
                if !scale.is_finite() {
                    return Err(Error::weight(
                        name,
                        format!("channel {channel} weight-norm scale is non-finite ({scale})"),
                    ));
                }
                normalized.extend(rows.iter().map(|value| value * scale));
            }
            Ok(Cow::Owned(from_f32(dtype, &normalized, name)?))
        })?;
        Ok((weight, key))
    }

    fn tensor_scale(&self, tensor: &str) -> Result<f32> {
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

    fn constant(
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

    fn writable_zeros(&self, name: &str, dtype: DType, shape: &Shape) -> Result<Tensor> {
        constant_bytes(name, dtype, shape)?;

        let key = computed_key(name, dtype, shape);
        let tensor = self.store.writable(&key, shape)?;
        held(&key, shape, tensor)
    }

    fn derive(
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
}

/// The element type every one of the located tensors `located` is stored as.
///
/// # Errors
///
/// When the tensors mix element types, or there is none.
fn stored_dtype(located: &[&TensorLocation]) -> Result<DType> {
    let mut dtype = None;

    for location in located {
        match dtype {
            None => dtype = Some(location.dtype),
            Some(seen) if seen != location.dtype => {
                return Err(Error::weight(
                    &location.tensor,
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

/// The bytes `shape` elements of `dtype` take, as the table `name` a model computes.
///
/// # Errors
///
/// When `dtype` has no whole-byte element size, or the count overflows.
fn constant_bytes(name: &str, dtype: DType, shape: &Shape) -> Result<u64> {
    let element = whole_byte_size(name, dtype)?;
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
        stored: dtype,
        layout: Layout::ROW_MAJOR,
        tensors: vec![name.to_owned()],
        shape: shape.clone(),
        regions: vec![Region::whole(name, &extents(shape))],
        provenance: None,
        residency: Residency::Device,
    }
}

/// The extents of `shape`, as a region counts them.
fn extents(shape: &Shape) -> Vec<u64> {
    shape.dims().iter().map(|extent| *extent as u64).collect()
}

/// The regions of the checkpoint tensors `runs` read, in their order ([`regions`]): each run
/// rows of its tensor's row-major elements.
///
/// # Errors
///
/// When a run's tensor has no whole-byte element, or a run is not whole elements of it.
fn run_regions(runs: &[Run<'_>]) -> Result<Vec<Region>> {
    let mut elements = Vec::with_capacity(runs.len());
    for run in runs {
        let location = run.location;
        let element = whole_byte_size(&location.tensor, location.dtype)?;
        let (start, len, stride) = (run.start as u64, run.len as u64, run.stride as u64);
        let whole = [start, len, stride]
            .iter()
            .all(|bytes| bytes.is_multiple_of(element));
        if !whole {
            return Err(Error::weight(
                &location.tensor,
                format!(
                    "rows of {len} bytes from byte {start} every {stride} bytes are no whole \
                     elements of {element} bytes"
                ),
            ));
        }
        elements.push((location, start / element, len / element, stride / element));
    }
    let extents: Vec<Vec<u64>> = runs
        .iter()
        .map(|run| extents(&run.location.shape))
        .collect();
    Ok(regions(elements.iter().zip(runs).zip(&extents).map(
        |((&(location, first, len, stride), run), extents)| ElementRun {
            tensor: &location.tensor,
            extents,
            first,
            len,
            rows: run.rows as u64,
            stride,
        },
    )))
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
    let dedup = |iter: &mut dyn Iterator<Item = &String>, hint: usize| -> Vec<String> {
        let mut met = HashSet::with_capacity(hint);
        let mut names = Vec::with_capacity(hint);
        for name in iter {
            if met.insert(name.as_str()) {
                names.push(name.clone());
            }
        }
        names
    };
    match source {
        WeightSource::Region { tensor, .. } | WeightSource::Strided { tensor, .. } => {
            vec![tensor.clone()]
        }
        WeightSource::Parts { parts, .. } => dedup(&mut parts.iter(), parts.len()),
        WeightSource::Blocks { parts, .. } => {
            dedup(&mut parts.iter().map(|(name, _)| name), parts.len())
        }
    }
}

/// The runs of bytes `source` names, in its logical order, over `located` (aligned 1-to-1 with
/// `names`).
///
/// Every bound is checked against the length each location states.
fn runs_in<'l>(
    source: &WeightSource,
    names: &[String],
    located: &[&'l TensorLocation],
) -> Result<Vec<Run<'l>>> {
    match source {
        WeightSource::Region {
            tensor,
            start,
            shape,
        } => {
            let location = located
                .first()
                .copied()
                .ok_or_else(|| Error::MissingTensor(tensor.clone()))?;
            let length = stored_bytes(location);
            let element = whole_byte_size(tensor, location.dtype)?;

            let end_elem = start
                .checked_add(numel(shape))
                .ok_or_else(|| Error::weight(tensor, "the region's last element overflows u64"))?;
            let begin_bytes = start.checked_mul(element).ok_or_else(|| {
                Error::weight(tensor, "the region's first element byte offset overflows")
            })?;
            let end_bytes = end_elem.checked_mul(element).ok_or_else(|| {
                Error::weight(tensor, "the region's last element byte offset overflows")
            })?;
            let begin = usize::try_from(begin_bytes).map_err(|_| {
                Error::weight(tensor, "the region's first element is past usize::MAX")
            })?;
            let end = usize::try_from(end_bytes).map_err(|_| {
                Error::weight(tensor, "the region's last element is past usize::MAX")
            })?;
            if end_bytes > length {
                return Err(Error::weight(
                    tensor,
                    format!(
                        "elements {start}..{end_elem} of {:?} reach past the tensor's {length}",
                        location.shape.dims(),
                    ),
                ));
            }

            Ok(vec![Run::contiguous(location, begin..end)])
        }

        WeightSource::Strided {
            tensor,
            start,
            shape,
            row_stride,
        } => {
            let location = located
                .first()
                .copied()
                .ok_or_else(|| Error::MissingTensor(tensor.clone()))?;
            let element = whole_byte_size(tensor, location.dtype)?;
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
            Ok(
                row_run(tensor, location, element, (*start, rows, row, *row_stride))?
                    .into_iter()
                    .collect(),
            )
        }

        WeightSource::Blocks { parts, .. } => {
            let by_name: HashMap<&str, &'l TensorLocation> = names
                .iter()
                .map(String::as_str)
                .zip(located.iter().copied())
                .collect();
            let mut runs = Vec::with_capacity(parts.len());
            for (name, block) in parts {
                runs.extend(block_run(&by_name, name, block)?);
            }
            fused(runs, names)
        }

        WeightSource::Parts {
            parts,
            block: Some(block),
            ..
        } => {
            let by_name: HashMap<&str, &'l TensorLocation> = names
                .iter()
                .map(String::as_str)
                .zip(located.iter().copied())
                .collect();
            let mut runs = Vec::with_capacity(parts.len());
            for name in parts {
                runs.extend(block_run(&by_name, name, block)?);
            }
            fused(runs, names)
        }

        WeightSource::Parts { parts, .. } => {
            let by_name: HashMap<&str, &'l TensorLocation> = names
                .iter()
                .map(String::as_str)
                .zip(located.iter().copied())
                .collect();
            let mut runs = Vec::with_capacity(parts.len());
            let mut part_shape: Option<&Shape> = None;

            for name in parts {
                let location = by_name
                    .get(name.as_str())
                    .copied()
                    .ok_or_else(|| Error::MissingTensor(name.clone()))?;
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
                runs.push(Run::contiguous(location, 0..to));
            }
            fused(runs, names)
        }
    }
}

/// `runs`, the parts of a fused weight, refused when no part holds a byte.
fn fused<'l>(runs: Vec<Run<'l>>, names: &[String]) -> Result<Vec<Run<'l>>> {
    if runs.iter().all(|run| run.bytes() == 0) {
        return Err(Error::weight(
            &names.join("+"),
            "a fused weight has no part",
        ));
    }
    Ok(runs)
}

/// The run of `block`'s rows in the checkpoint tensor `name`, checked against its length; `None`
/// for a block of no row.
fn block_run<'a>(
    by_name: &HashMap<&str, &'a TensorLocation>,
    name: &str,
    block: &PartBlock,
) -> Result<Option<Run<'a>>> {
    let location = by_name
        .get(name)
        .copied()
        .ok_or_else(|| Error::MissingTensor(name.to_owned()))?;
    let element = whole_byte_size(name, location.dtype)?;
    if block.row_stride < block.columns {
        return Err(Error::weight(
            name,
            format!(
                "a stride of {} overlaps rows of {} elements",
                block.row_stride, block.columns
            ),
        ));
    }

    row_run(
        name,
        location,
        element,
        (block.start, block.rows, block.columns, block.row_stride),
    )
}

/// The run of `rows` rows of `columns` elements of `location` (the tensor `name`, of
/// `element`-byte elements), the first row at element `start` and each `row_stride` elements
/// after the one before; checked against the tensor's length. `None` for no row.
///
/// Rows that lie back to back (`row_stride == columns`) are one contiguous row of the run. The
/// rows are checked through the last one, which lies furthest: the check costs the same for a
/// block of millions of rows as for one row.
fn row_run<'a>(
    name: &str,
    location: &'a TensorLocation,
    element: u64,
    (start, rows, columns, row_stride): (u64, u64, u64, u64),
) -> Result<Option<Run<'a>>> {
    if rows == 0 {
        return Ok(None);
    }
    let (rows, columns, row_stride) = if row_stride == columns {
        let total = rows
            .checked_mul(columns)
            .ok_or_else(|| Error::weight(name, "row element count overflows u64"))?;
        (1, total, total)
    } else {
        (rows, columns, row_stride)
    };

    let length = stored_bytes(location);
    let first = start
        .checked_mul(element)
        .ok_or_else(|| Error::weight(name, "row start byte offset overflows u64"))?;
    let span_elems = (rows - 1)
        .checked_mul(row_stride)
        .and_then(|v| v.checked_add(columns))
        .and_then(|v| start.checked_add(v))
        .ok_or_else(|| Error::weight(name, "row end element offset overflows u64"))?;
    let end = span_elems
        .checked_mul(element)
        .ok_or_else(|| Error::weight(name, "row end byte offset overflows u64"))?;
    if end > length {
        return Err(Error::weight(
            name,
            format!(
                "{rows} rows of {columns} elements from element {start} every {row_stride} \
                 (bytes {first}..{end}) reach past the tensor's {length} bytes"
            ),
        ));
    }
    let len_bytes = columns
        .checked_mul(element)
        .ok_or_else(|| Error::weight(name, "row length in bytes overflows u64"))?;
    let stride_bytes = row_stride
        .checked_mul(element)
        .ok_or_else(|| Error::weight(name, "row stride in bytes overflows u64"))?;
    let bytes = |value: u64| {
        usize::try_from(value).map_err(|_| Error::weight(name, "a row is past usize::MAX"))
    };
    Ok(Some(Run {
        location,
        start: bytes(first)?,
        len: bytes(len_bytes)?,
        rows: bytes(rows)?,
        stride: bytes(stride_bytes)?,
    }))
}

/// The class the constants a module computes are filed under: the producer of their retained
/// keys. Its text is part of every stored key of such a constant, so it does not follow the
/// type's name.
const PRODUCER: &str = "weights::VarBuilder";

/// One module's view of a [`WeightLoader`]: the module's path, and the tensors named under it.
#[derive(Clone)]
pub struct VarBuilder<'l> {
    loader: &'l dyn WeightLoader,
    /// The module's path in the checkpoint; empty at the root.
    path: String,
    /// The element type every tensor under this builder is read as, when the module pins one.
    dtype: Option<DType>,
    /// Where retained weights loaded through this builder reside (`Device` by default).
    residency: Residency,
}

impl<'l> VarBuilder<'l> {
    /// The builder of `loader`'s checkpoint root.
    pub fn new(loader: &'l dyn WeightLoader) -> Self {
        Self {
            loader,
            path: String::new(),
            dtype: None,
            residency: Residency::Device,
        }
    }

    /// The module path this builder names its tensors under.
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
            residency: self.residency,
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
            residency: self.residency,
        }
    }

    /// This builder with retained weights placed according to `residency`.
    pub fn with_residency(&self, residency: Residency) -> Self {
        Self {
            loader: self.loader,
            path: self.path.clone(),
            dtype: self.dtype,
            residency,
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
        let row = shape
            .dims()
            .iter()
            .skip(1)
            .try_fold(1_u64, |acc, &dim| acc.checked_mul(dim as u64))
            .ok_or_else(|| Error::weight(&tensor, "row extent overflows u64"))?;
        let start = (first as u64)
            .checked_mul(row)
            .ok_or_else(|| Error::weight(&tensor, "starting row element offset overflows u64"))?;

        let source = WeightSource::Region {
            tensor: tensor.clone(),
            start,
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
        self.load_with_key(name, source, layout, shape, nonzero)
            .map(|(tensor, _)| tensor)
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
        self.loader.load_with_residency(
            name,
            source,
            (layout, self.residency),
            shape,
            self.dtype,
            nonzero,
        )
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
    pub fn loader(&self) -> &'l dyn WeightLoader {
        self.loader
    }
}

impl fmt::Debug for VarBuilder<'_> {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("VarBuilder")
            .field("path", &self.path)
            .field("dtype", &self.dtype)
            .finish_non_exhaustive()
    }
}

#[cfg(test)]
#[expect(
    clippy::disallowed_methods,
    reason = "unit tests write temporary safetensors fixtures"
)]
mod tests {
    use std::ops::Range;

    use super::*;
    use crate::store::{Rows, Tiles};

    #[test]
    fn a_key_names_the_checkpoint_the_type_the_layout_and_the_region() {
        let shard = tempfile::NamedTempFile::new().unwrap();
        let file = FileIdentity::of(shard.path()).unwrap();
        let key = WeightKey {
            files: vec![file.clone(), file.clone()],
            dtype: DType::BF16,
            stored: DType::BF16,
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
            residency: Residency::Device,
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
            provenance: Some(Provenance::computed("weights::Linear", &[1, 2, 3])),
            ..key
        };
        let text = computed.to_string();
        let tail = text.split("|computed:weights::Linear:").nth(1).unwrap();
        assert_eq!(tail.len(), 64, "a SHA-256 digest in hexadecimal");
    }

    #[test]
    fn weight_key_eq_and_hash_ignore_stored_dtype() {
        use std::hash::{DefaultHasher, Hash as _, Hasher as _};

        let shard = tempfile::NamedTempFile::new().unwrap();
        let file = FileIdentity::of(shard.path()).unwrap();
        let key_bf16 = WeightKey {
            files: vec![file.clone()],
            dtype: DType::F32,
            stored: DType::BF16,
            layout: Layout::ROW_MAJOR,
            tensors: vec!["w".to_owned()],
            shape: Shape::from((2, 2)),
            regions: vec![Region::whole("w", &[2, 2])],
            provenance: None,
            residency: Residency::Device,
        };
        let key_f32 = WeightKey {
            stored: DType::F32,
            ..key_bf16.clone()
        };
        assert_eq!(key_bf16, key_f32);
        let hash = |k: &WeightKey| {
            let mut h = DefaultHasher::new();
            k.hash(&mut h);
            h.finish()
        };
        assert_eq!(hash(&key_bf16), hash(&key_f32));
        assert_eq!(key_bf16.to_string(), key_f32.to_string());
    }

    #[test]
    fn source_names_deduplicates_parts_preserving_order() {
        let source = WeightSource::Parts {
            parts: vec!["a".into(), "b".into(), "a".into(), "c".into(), "b".into()],
            shape: Shape::from((5, 2)),
            block: None,
        };
        assert_eq!(source_names(&source), vec!["a", "b", "c"]);
    }

    #[test]
    fn zero_norm_weight_norm_and_policy_violation_are_rejected() {
        use safetensors::Dtype as FormatDtype;
        use safetensors::tensor::TensorView;

        let dir = tempfile::tempdir().unwrap();
        let zeros = [0u8; 16];
        let gain = 1.0_f32.to_le_bytes();
        let views = [
            (
                "v",
                TensorView::new(FormatDtype::F32, vec![1, 4], &zeros).unwrap(),
            ),
            (
                "g",
                TensorView::new(FormatDtype::F32, vec![1], &gain).unwrap(),
            ),
            (
                "q",
                TensorView::new(FormatDtype::F8_E4M3, vec![4], &[0u8; 4]).unwrap(),
            ),
        ];
        let bytes = safetensors::serialize(views, None).unwrap();
        std::fs::write(dir.path().join("model.safetensors"), bytes).unwrap();

        let cp = Checkpoint::open(dir.path()).unwrap();
        let meta = crate::MetaWeights::new();

        // Policy check enforced even when CheckpointLoader::new is called directly.
        let bad_policy = CheckpointLoader::new(&cp, &meta, Some(DType::BF16));
        let err = bad_policy
            .weight_norm_with_key("w", "v", "g", None)
            .unwrap_err();
        assert!(
            matches!(err, Error::Policy { .. }),
            "expected Policy, got {err}"
        );

        // Zero L2 norm is refused rather than producing NaN.
        let dir2 = tempfile::tempdir().unwrap();
        let views2 = [
            (
                "v",
                TensorView::new(FormatDtype::F32, vec![1, 4], &zeros).unwrap(),
            ),
            (
                "g",
                TensorView::new(FormatDtype::F32, vec![1], &gain).unwrap(),
            ),
        ];
        std::fs::write(
            dir2.path().join("model.safetensors"),
            safetensors::serialize(views2, None).unwrap(),
        )
        .unwrap();
        struct HostStore;
        impl RetainedWeights for HostStore {
            fn retained(&self, _: &WeightKey, _: &Shape) -> Result<Option<Tensor>> {
                Ok(None)
            }
            fn publish(&self, key: &WeightKey, shape: &Shape, _: &[u8]) -> Result<Tensor> {
                Ok(ops::meta_tensor(shape.clone(), key.dtype)?)
            }
            fn writable(&self, key: &WeightKey, shape: &Shape) -> Result<Tensor> {
                Ok(ops::meta_tensor(shape.clone(), key.dtype)?)
            }
        }
        let cp2 = Checkpoint::open(dir2.path()).unwrap();
        let loader = CheckpointLoader::new(&cp2, &HostStore, None);
        let err = loader
            .weight_norm_with_key("w", "v", "g", None)
            .unwrap_err();
        assert!(err.to_string().contains("zero or non-finite"), "{err}");
    }

    /// The run of `rows` rows of `len` elements of `tensor` of `extents`, the first from element
    /// `first` and each `stride` elements after the one before.
    fn run<'t>(
        tensor: &'t str,
        extents: &'t [u64],
        (first, len, rows, stride): (u64, u64, u64, u64),
    ) -> ElementRun<'t> {
        ElementRun {
            tensor,
            extents,
            first,
            len,
            rows,
            stride,
        }
    }

    /// The contiguous elements `elements` of `tensor` of `extents`: a run of one row.
    fn range<'t>(tensor: &'t str, extents: &'t [u64], elements: Range<u64>) -> ElementRun<'t> {
        let len = elements.end - elements.start;
        run(tensor, extents, (elements.start, len, 1, len))
    }

    #[test]
    fn a_column_block_of_any_height_is_one_region() {
        // Columns 4..8 of a [3, 8] tensor, as a row-parallel shard reads them.
        assert_eq!(
            regions([run("o", &[3, 8], (4, 4, 3, 8))]),
            vec![Region {
                tensor: "o".to_owned(),
                extents: vec![3, 8],
                runs: vec![vec![(0, 3)], vec![(4, 4)]],
            }]
        );

        // Columns 1152..1728 of every row of a [7168, 2304] expert matrix: one region.
        assert_eq!(
            regions([run("w2", &[7168, 2304], (1152, 576, 7168, 2304))]),
            vec![Region {
                tensor: "w2".to_owned(),
                extents: vec![7168, 2304],
                runs: vec![vec![(0, 7168)], vec![(1152, 576)]],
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
    fn a_column_block_across_a_stack_is_one_region_an_entry() {
        // Columns 2..4 of every row of a [3, 2, 4] stack: the rows wrap past each entry's two.
        assert_eq!(
            regions([run("s", &[3, 2, 4], (2, 2, 6, 4))]),
            vec![
                Region {
                    tensor: "s".to_owned(),
                    extents: vec![3, 2, 4],
                    runs: vec![vec![(0, 1)], vec![(0, 2)], vec![(2, 2)]],
                },
                Region {
                    tensor: "s".to_owned(),
                    extents: vec![3, 2, 4],
                    runs: vec![vec![(1, 1)], vec![(0, 2)], vec![(2, 2)]],
                },
                Region {
                    tensor: "s".to_owned(),
                    extents: vec![3, 2, 4],
                    runs: vec![vec![(2, 1)], vec![(0, 2)], vec![(2, 2)]],
                },
            ]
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

    /// The row-major index of every element `region` holds, in its local order: the Cartesian
    /// product of its runs, the last axis fastest.
    fn elements(region: &Region) -> Vec<u64> {
        let axes: Vec<Vec<u64>> = region
            .runs
            .iter()
            .map(|runs| {
                runs.iter()
                    .flat_map(|&(start, count)| start..start + count)
                    .collect()
            })
            .collect();
        let mut indices = vec![0_u64];
        for (axis, held) in axes.iter().enumerate() {
            let extent = region.extents[axis];
            indices = indices
                .iter()
                .flat_map(|outer| held.iter().map(move |index| outer * extent + index))
                .collect();
        }
        indices
    }

    /// The specification of a read's regions, row by row: each row's elements, a contiguous
    /// row-major range, are the boxes of its partial first index, its whole indices and its
    /// partial last index along the first axis, each partial one the boxes of its range of the
    /// axes after; every box joins the last region when the two are one Cartesian product
    /// ([`Region::extend`]) and is a region of its own otherwise.
    fn specified(extents: &[u64], read: &[(u64, u64)]) -> Vec<Region> {
        fn boxes(
            extents: &[u64],
            (from, to): (u64, u64),
            prefix: &[u64],
            out: &mut Vec<Vec<(u64, u64)>>,
        ) {
            if from >= to {
                return;
            }
            let Some((_, inner)) = extents.split_first() else {
                out.push(prefix.iter().map(|index| (*index, 1)).collect());
                return;
            };
            let size: u64 = inner.iter().product();
            let flush = |whole: &mut Option<(u64, u64)>, out: &mut Vec<Vec<(u64, u64)>>| {
                if let Some(run) = whole.take() {
                    let mut held: Vec<(u64, u64)> =
                        prefix.iter().map(|index| (*index, 1)).collect();
                    held.push(run);
                    held.extend(inner.iter().map(|extent| (0, *extent)));
                    out.push(held);
                }
            };
            let mut whole: Option<(u64, u64)> = None;
            let mut index = from / size;
            while index * size < to {
                let (begin, end) = (index * size, index * size + size);
                let (lo, hi) = (from.max(begin), to.min(end));
                if lo == begin && hi == end {
                    // Whole indices after one another are one box.
                    match &mut whole {
                        Some((_, count)) => *count += 1,
                        None => whole = Some((index, 1)),
                    }
                } else {
                    flush(&mut whole, out);
                    let mut at = prefix.to_vec();
                    at.push(index);
                    boxes(inner, (lo - begin, hi - begin), &at, out);
                }
                index += 1;
            }
            flush(&mut whole, out);
        }

        let mut regions: Vec<Region> = Vec::new();
        for &(from, to) in read {
            let mut row = Vec::new();
            boxes(extents, (from, to), &[], &mut row);
            for held in row {
                let next = Region {
                    tensor: "t".to_owned(),
                    extents: extents.to_vec(),
                    runs: held.into_iter().map(|run| vec![run]).collect(),
                };
                if regions
                    .last_mut()
                    .and_then(|last| last.extend(&next))
                    .is_none()
                {
                    regions.push(next);
                }
            }
        }
        regions
    }

    /// Over every strided run of every small tensor: the regions hold exactly the elements the
    /// run reads, in its order, and are the ones its rows specify (so the key a read is
    /// retained under does not depend on how many rows the computation visits).
    #[test]
    fn the_regions_of_a_run_are_its_elements_as_its_rows_specify() {
        let shapes: [&[u64]; 7] = [
            &[5],
            &[3, 4],
            &[4, 1, 3],
            &[2, 3, 4],
            &[1, 4],
            &[3, 1],
            &[2, 2, 2, 2],
        ];
        for extents in shapes {
            let total: u64 = extents.iter().product();
            for first in 0..total {
                for len in 1..=total - first {
                    for stride in len..=total {
                        let rows_max = (total - first - len) / stride + 1;
                        for rows in 1..=rows_max {
                            let read: Vec<u64> = (0..rows)
                                .flat_map(|row| {
                                    let at = first + row * stride;
                                    at..at + len
                                })
                                .collect();
                            let held = regions([run("t", extents, (first, len, rows, stride))]);
                            let what = format!(
                                "{extents:?}: {rows} rows of {len} from {first} every {stride}"
                            );

                            let concatenated: Vec<u64> = held.iter().flat_map(elements).collect();
                            assert_eq!(concatenated, read, "{what}: {held:?}");
                            for region in &held {
                                assert!(
                                    region.runs.iter().all(|runs| !runs.is_empty()),
                                    "{what}: {region:?}"
                                );
                            }
                            let rows_read: Vec<(u64, u64)> = (0..rows)
                                .map(|row| (first + row * stride, first + row * stride + len))
                                .collect();
                            assert_eq!(held, specified(extents, &rows_read), "{what}");
                        }
                    }
                }
            }
        }
    }
}
