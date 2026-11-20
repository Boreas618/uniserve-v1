//! The checkpoint a model is opened from, and the [`Load`] operator (`specs/core.md` §5.1).

use std::ops::Range;

use serde::de::DeserializeOwned;
use serde::{Deserialize, Serialize};

use crate::abi::Argument;
use crate::kernel::{Arg, Kernel, Op, call, entries};
use crate::mesh::{Parallel, Split};
use crate::tensor::{DType, Tensor};
use crate::{Error, Result, base};

/// A checkpoint directory, which the base resolved from the `model` option.
#[derive(Debug)]
pub struct Checkpoint {
    pub(crate) id: u32,
}

impl Checkpoint {
    /// Wraps a checkpoint handle from the instance's handle table.
    pub fn from_handle(id: u32) -> Self {
        Self { id }
    }

    /// The checkpoint's handle in the instance's handle table.
    pub fn handle(&self) -> u32 {
        self.id
    }

    /// The checkpoint's `config.json` as the model's own configuration type.
    pub fn config<T: DeserializeOwned>(&self) -> Result<T> {
        Ok(serde_json::from_slice(&base::checkpoint_file(
            self.id,
            "config.json",
        )?)?)
    }

    /// The file `name` of the checkpoint's directory, such as a pipeline component's
    /// `transformer/config.json`.
    ///
    /// # Errors
    ///
    /// No such file.
    pub fn file(&self, name: &str) -> Result<Vec<u8>> {
        base::checkpoint_file(self.id, name)
    }

    /// This rank's place in the group of the block that computes the pipeline component
    /// `component` (its directory, such as `text_encoder`): the mesh its weights are read and
    /// its collectives run under.
    ///
    /// # Errors
    ///
    /// No block of the deployment computes the component.
    pub fn mesh(&self, component: &str) -> Result<crate::mesh::DeviceMesh> {
        base::checkpoint_mesh(self.id, component)
    }

    /// The deployment's weight load format (`load_format`, such as `"safetensors"` or `"dummy"`).
    pub fn format(&self) -> String {
        base::checkpoint_format(self.id)
    }

    /// The checkpoint's weights in the model's default compute element type `dtype`.
    pub fn weights(&self, dtype: DType) -> Weights<'_> {
        Weights {
            checkpoint: self,
            path: String::new(),
            dtype,
            selection: None,
        }
    }
}

/// Which entries of a stored tensor a read takes: along each axis it lists, the runs of that
/// axis in their order, every other axis whole.
pub type Selection<'a> = &'a [(usize, &'a [Range<usize>])];

/// A position in a checkpoint's tree of tensor names (`model.layers.3.self_attn`).
#[derive(Clone, Debug)]
pub struct Weights<'checkpoint> {
    checkpoint: &'checkpoint Checkpoint,
    path: String,
    dtype: DType,
    selection: Option<Vec<crate::abi::Part>>,
}

impl<'checkpoint> Weights<'checkpoint> {
    /// The subtree at `name` under this position.
    pub fn at(&self, name: impl std::fmt::Display) -> Self {
        let path = match self.path.as_str() {
            "" => name.to_string(),
            path => format!("{path}.{name}"),
        };

        Self {
            checkpoint: self.checkpoint,
            path,
            dtype: self.dtype,
            selection: None,
        }
    }

    /// The same position with target element type `dtype` (for weights stored in a fixed type
    /// such as `DType::F32` inside a `DType::Bf16` model).
    pub fn with_dtype(&self, dtype: DType) -> Self {
        Self {
            checkpoint: self.checkpoint,
            path: self.path.clone(),
            dtype,
            selection: self.selection.clone(),
        }
    }

    /// The element type requested when loading from this position.
    pub fn dtype(&self) -> DType {
        self.dtype
    }

    /// The deployment's weight load format (`load_format`, e.g. `"safetensors"` or `"dummy"`).
    pub fn format(&self) -> String {
        self.checkpoint.format()
    }

    /// The owning checkpoint.
    pub fn checkpoint(&self) -> &'checkpoint Checkpoint {
        self.checkpoint
    }

    /// Whether the checkpoint stores a tensor at this position.
    pub fn holds(&self) -> Result<bool> {
        base::checkpoint_holds(self.checkpoint.id, &self.path)
    }

    /// The module path of this position, which names a layer's spans.
    pub fn path(&self) -> &str {
        &self.path
    }

    /// Reads the raw stored shard directly from checkpoint files.
    ///
    /// Called by `load/safetensors` kernels; `load/dummy` kernels never invoke this method so
    /// dummy deployments never touch checkpoint weight files.
    pub fn stored(&self, parallel: Parallel) -> Result<Tensor> {
        let handle = match &self.selection {
            Some(parts) => base::checkpoint_select(self.checkpoint.id, parts)?,
            None => base::checkpoint_tensor(self.checkpoint.id, &self.path, parallel.shard())?,
        };
        Ok(Tensor::from_handle(handle))
    }

    /// Loads the tensor of full shape `shape` at this position, sharded on this rank by
    /// `parallel`, through the [`Load`] operator (`load/<load_format>/<dtype>`).
    ///
    /// # Errors
    ///
    /// No kernel covers the resolved load key, or loading fails.
    pub fn tensor(&self, shape: &[usize], parallel: Parallel) -> Result<Tensor> {
        let shard = parallel.shard_shape(shape);
        self.load(parallel, &shard)
    }

    /// Loads a selection of this tensor of resulting shape `shape` through the [`Load`] operator.
    pub fn select(&self, shape: &[usize], selection: Selection<'_>) -> Result<Tensor> {
        let selected = Self {
            checkpoint: self.checkpoint,
            path: self.path.clone(),
            dtype: self.dtype,
            selection: Some(vec![self.part(selection)]),
        };
        selected.load(Parallel::None, shape)
    }

    /// Loads the concatenation of `parts` along axis 0 of resulting shape `shape` through the
    /// [`Load`] operator.
    pub fn concat(shape: &[usize], parts: &[(Weights<'_>, Selection<'_>)]) -> Result<Tensor> {
        let Some((first, _)) = parts.first() else {
            return Err(Error::new("a concatenation of no tensors"));
        };
        let named: Vec<crate::abi::Part> = parts
            .iter()
            .map(|(weights, selection)| weights.part(selection))
            .collect();
        let combined = Weights {
            checkpoint: first.checkpoint,
            path: first.path.clone(),
            dtype: first.dtype,
            selection: Some(named),
        };
        combined.load(Parallel::None, shape)
    }

    /// The part descriptor for `selection`.
    fn part(&self, selection: Selection<'_>) -> crate::abi::Part {
        let selection = selection
            .iter()
            .map(|(axis, runs)| {
                let runs = runs
                    .iter()
                    .map(|run| (run.start as u64, run.len() as u64))
                    .collect();
                (*axis as u32, runs)
            })
            .collect();
        (self.path.clone(), selection)
    }

    /// Dispatches through [`Load`] and returns the tensor bound by the kernel.
    fn load(&self, parallel: Parallel, shape: &[usize]) -> Result<Tensor> {
        let mut loaded = None;
        call::<Load>(LoadArgs {
            weights: self,
            parallel,
            shape,
            dtype: self.dtype,
            loaded: &mut loaded,
        })?;

        loaded.ok_or_else(|| Error::new(format!("no kernel loaded `{}`", self.path)))
    }
}

/// Brings one tensor of a model onto the device as the model computes with it (`specs/core.md`
/// §5.1).
///
/// A call's key is `load/<load_format>/<element type>`. The first segment is the deployment's
/// `load_format` option (`safetensors`, `dummy`, etc.): the built-in kernel at
/// `load/safetensors` reads [`LoadArgs::weights`] from checkpoint files and enforces its shape,
/// while a kernel at `load/dummy` creates and fills a tensor of [`LoadArgs::shape`] and
/// [`LoadArgs::dtype`] without touching any weight file.
pub struct Load;

/// The arguments of [`Load`].
pub struct LoadArgs<'a> {
    /// Where the tensor lies in the checkpoint.
    pub weights: &'a Weights<'a>,
    /// This rank's shard of it.
    pub parallel: Parallel,
    /// This rank's local shard shape and the element type the model computes with.
    pub shape: &'a [usize],
    pub dtype: DType,
    /// Output slot populated by the kernel.
    pub loaded: &'a mut Option<Tensor>,
}

/// Wire payload carrying [`LoadArgs`] across wasm instance boundaries.
#[derive(Serialize, Deserialize)]
struct LoadWire {
    checkpoint: u32,
    path: String,
    dtype: DType,
    selection: Option<Vec<crate::abi::Part>>,
    parallel_kind: u8,
    parallel_parts: u32,
    parallel_index: u32,
    shape: Vec<usize>,
    target_dtype: DType,
}

impl Op for Load {
    const NAME: &'static str = "load";
    type Args<'a> = LoadArgs<'a>;

    fn key(arguments: &LoadArgs<'_>) -> String {
        format!("{}/{}", arguments.weights.format(), arguments.dtype.name())
    }

    fn arguments<'a>(_arguments: &'a mut LoadArgs<'_>) -> Vec<Arg<'a>> {
        Vec::new()
    }

    fn encode_cross(
        arguments: &mut LoadArgs<'_>,
        cross_outputs: &mut Vec<Tensor>,
        cross_texts: &mut Vec<String>,
    ) -> (Vec<u8>, usize) {
        let (parallel_kind, split) = match arguments.parallel {
            Parallel::None => (0_u8, Split::WHOLE),
            Parallel::Column(split) => (1_u8, split),
            Parallel::Row(split) => (2_u8, split),
        };
        let wire = LoadWire {
            checkpoint: arguments.weights.checkpoint.id,
            path: arguments.weights.path.clone(),
            dtype: arguments.weights.dtype,
            selection: arguments.weights.selection.clone(),
            parallel_kind,
            parallel_parts: split.parts,
            parallel_index: split.index,
            shape: arguments.shape.to_vec(),
            target_dtype: arguments.dtype,
        };
        let encoded = serde_json::to_string(&wire).unwrap_or_default();
        cross_texts.push(encoded);
        cross_outputs.push(Tensor::unbound());

        let mut list = [
            Arg::Text(cross_texts[0].as_str()),
            Arg::Output(&mut cross_outputs[0]),
        ];
        entries(&mut list)
    }

    fn apply_cross_outputs(arguments: &mut LoadArgs<'_>, cross_outputs: Vec<Tensor>) {
        if let Some(tensor) = cross_outputs.into_iter().next()
            && tensor.handle() != 0
        {
            *arguments.loaded = Some(tensor);
        }
    }

    fn launch_listed(kernel: &dyn Kernel<Self>, listed: &[Argument]) -> Result<Vec<u32>> {
        let [Argument::Text(encoded), Argument::Output] = listed else {
            return Err(Error::new(format!(
                "`load` cross-instance call expects [Text, Output], got {} arguments",
                listed.len()
            )));
        };
        let wire: LoadWire = serde_json::from_str(encoded)?;
        let checkpoint = Checkpoint {
            id: wire.checkpoint,
        };
        let weights = Weights {
            checkpoint: &checkpoint,
            path: wire.path,
            dtype: wire.dtype,
            selection: wire.selection,
        };
        let split = Split {
            parts: wire.parallel_parts,
            index: wire.parallel_index,
        };
        let parallel = match wire.parallel_kind {
            1 => Parallel::Column(split),
            2 => Parallel::Row(split),
            _ => Parallel::None,
        };
        let mut loaded = None;
        kernel.launch(LoadArgs {
            weights: &weights,
            parallel,
            shape: &wire.shape,
            dtype: wire.target_dtype,
            loaded: &mut loaded,
        })?;

        let handle = loaded
            .map(|tensor| std::mem::ManuallyDrop::new(tensor).handle())
            .unwrap_or(0);
        Ok(vec![handle])
    }
}
