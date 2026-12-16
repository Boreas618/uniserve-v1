//! The checkpoint a model is opened from, and the [`Load`] operator.

use std::ops::Range;

use serde::de::DeserializeOwned;
use serde::{Deserialize, Serialize};

use crate::abi::Argument;
pub use crate::boundary::{Layout, Padding, Rows, Tiles};
use crate::kernel::{Arg, Kernel, Op, call, entries};
use crate::mesh::{Parallel, Split};
use crate::tensor::{DType, Tensor};
use crate::{Error, Result, base};

/// The component a drafter released as a checkpoint of its own is composed as
/// (`speculative_config.model`, `model_dir`): the base opens the drafter's files as a part of
/// the model's checkpoint, so a model reads the drafter's tensors under this name through the
/// ordinary weights (`checkpoint.weights(dtype).at(DRAFTER).at("layers.0.self_attn.q_proj")`)
/// and its configuration below it (`checkpoint.file("drafter/config.json")`). A deployment that
/// states no such drafter composes none, and a read of the component is refused, naming the
/// options.
pub const DRAFTER: &str = "drafter";

/// A checkpoint directory, which the base resolved from the `model` option, with the components
/// the deployment composes into it (a drafter released apart, [`DRAFTER`]).
///
/// The base lends a model or a processor its checkpoint for the call that opens it, and a model
/// lends it on to the `load` kernels that call reads weights through. A package holds a
/// checkpoint only as the base lent it, and cannot name one by a number of its own:
///
/// ```compile_fail,E0624
/// use hlse::checkpoint::Checkpoint;
///
/// let checkpoint = Checkpoint::from_handle(0);
/// ```
#[derive(Debug)]
pub struct Checkpoint {
    pub(crate) id: u32,
}

impl Checkpoint {
    /// Wraps a checkpoint handle the base lent the instance.
    pub(crate) fn from_handle(id: u32) -> Self {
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
    /// `transformer/config.json` or a drafter's released apart, `drafter/config.json`.
    ///
    /// # Errors
    ///
    /// No such file.
    pub fn file(&self, name: &str) -> Result<Vec<u8>> {
        base::checkpoint_file(self.id, name)
    }

    /// This rank's place in the block `block` of the model ([`crate::model::Model::blocks`]),
    /// as the deployment places it: the mesh the block's weights are read and its collectives
    /// run under. A model reads the parts of the blocks that hold the rank and no other.
    ///
    /// # Errors
    ///
    /// The deployment places this rank in no block `block`.
    pub fn mesh(&self, block: &str) -> Result<crate::mesh::DeviceMesh> {
        base::checkpoint_mesh(self.id, block)
    }

    /// The deployment's weight load format (`load_format`, such as `"safetensors"` or `"dummy"`).
    pub fn format(&self) -> String {
        base::checkpoint_format(self.id)
    }

    /// Maximum speculative draft tokens configured for the deployment (`0` when disabled).
    pub fn drafts(&self) -> usize {
        base::checkpoint_drafts(self.id) as usize
    }

    /// How the deployment's verifications accept drafts (`speculative_config`), which a model
    /// reads when it opens: the rule its acceptance operator takes
    /// ([`AcceptArgs::rule`](crate::progress::AcceptArgs::rule)), how its drafter drafts, and
    /// the rates the operator reads ([`AcceptArgs::rates`](crate::progress::AcceptArgs::rates)):
    /// under vLLM's synthetic method the conditional acceptance rate of each draft depth, the
    /// draft at depth `j + 1` standing when its parent's acceptance draw is below rate `j`; under
    /// every other rule, which reads none, zero at every depth. One rate a draft depth, at
    /// least one.
    pub fn acceptance(&self) -> crate::progress::Acceptance {
        let mut acceptance = base::checkpoint_acceptance(self.id);
        if acceptance.rates.is_empty() {
            acceptance.rates = vec![0.0; self.drafts().max(1)];
        }
        acceptance
    }

    /// How the deployment renders and parses chat requests (`chat_config`), which a chat
    /// processor reads when it opens: the template in place of the checkpoint's, the template's
    /// arguments, the shape of message content and whether reasoning is parsed.
    ///
    /// # Errors
    ///
    /// A checkpoint lent to a model rather than a processor, which states no chat options.
    pub fn chat(&self) -> Result<crate::processor::ChatOptions> {
        base::checkpoint_chat(self.id)
    }

    /// The checkpoint's weights in the model's default compute element type `dtype`.
    pub fn weights(&self, dtype: DType) -> Weights<'_> {
        Weights {
            checkpoint: self,
            path: String::new(),
            dtype,
            selection: None,
            layout: Layout::ROW_MAJOR,
            host_mapped: false,
        }
    }
}

/// Runs `body` with the checkpoint lent as `handle`, as the base lends one to a package's
/// `Model::open` or `Processor::open` for the call: its calls reach the test dispatcher in scope
/// (`base::test_objects::scope`) as interface `Checkpoint` on `handle`.
#[cfg(not(target_arch = "wasm32"))]
pub fn lend_checkpoint<R>(handle: u32, body: impl FnOnce(&Checkpoint) -> R) -> R {
    body(&Checkpoint::from_handle(handle))
}

/// Which entries of a stored tensor a read takes: along each axis it lists, the runs of that
/// axis in their order, every other axis whole.
pub type AxisRuns<'a> = &'a [(usize, &'a [Range<usize>])];

impl std::fmt::Display for Layout {
    /// The layout's stable name, which retained storage keeps a weight's bytes under: the
    /// checkpoint's arrangement is `row_major`, a layout names its row order and its tiles
    /// (`down_swizzled_128x4`), and a padded one ends with its multiples: trtllm-gen's BF16
    /// expert stacks are `up_gate_block_k_padded_128x1` and `down_block_k_padded_1x64`.
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let expanded;
        let rows = match self.rows {
            Rows::Stored => "",
            Rows::Shuffled { gated: true } => "up_gate",
            Rows::Shuffled { gated: false } => "down",
            Rows::Expanded { block } => {
                expanded = format!("expanded{block}");
                expanded.as_str()
            }
            Rows::Interleaved { block } => {
                expanded = format!("interleaved{block}");
                expanded.as_str()
            }
        };
        let tiled;
        let tiles = match self.tiles {
            Tiles::RowMajor => "row_major",
            Tiles::BlockMajorK => "block_k",
            Tiles::Swizzled => "swizzled_128x4",
            Tiles::SwizzledK => "swizzled_k_128x4",
            Tiles::Blocked {
                rows,
                columns,
                width,
                column_major,
            } => {
                let order = if column_major { "c" } else { "r" };
                tiled = format!("blocked{order}{rows}x{columns}x{width}");
                tiled.as_str()
            }
        };
        match rows {
            "" => formatter.write_str(tiles)?,
            rows => write!(formatter, "{rows}_{tiles}")?,
        }
        match self.padding {
            Padding::NONE => Ok(()),
            Padding { rows, columns } => write!(formatter, "_padded_{rows}x{columns}"),
        }
    }
}

impl std::str::FromStr for Layout {
    type Err = Error;

    /// Parses the stable layout name produced by [`std::fmt::Display`] (row order, tile packing,
    /// and optional `_padded_<rows>x<columns>` multiples).
    fn from_str(name: &str) -> Result<Self> {
        let invalid = || Error::new(format!("unknown weight layout `{name}`"));
        let (base, padding) = match name.split_once("_padded_") {
            Some((base, padding)) => {
                let (rows, columns) = padding.split_once('x').ok_or_else(invalid)?;
                let rows: u32 = rows.parse().map_err(|_| invalid())?;
                let columns: u32 = columns.parse().map_err(|_| invalid())?;
                if rows == 0 || columns == 0 || (rows == 1 && columns == 1) {
                    return Err(invalid());
                }
                (base, Padding { rows, columns })
            }
            None => (name, Padding::NONE),
        };
        let (prefix, tiles) = [
            ("row_major", Tiles::RowMajor),
            ("block_k", Tiles::BlockMajorK),
            ("swizzled_128x4", Tiles::Swizzled),
            ("swizzled_k_128x4", Tiles::SwizzledK),
        ]
        .into_iter()
        .find_map(|(suffix, tiles)| {
            if base == suffix {
                Some(("", tiles))
            } else {
                base.strip_suffix(suffix)
                    .and_then(|head| head.strip_suffix('_'))
                    .filter(|head| !head.is_empty())
                    .map(|head| (head, tiles))
            }
        })
        .or_else(|| {
            let (prefix, suffix) = base.rsplit_once('_').unwrap_or(("", base));
            let (kind, dimensions) = suffix.split_at(suffix.find(|c: char| c.is_ascii_digit())?);
            let mut parts = dimensions
                .split('x')
                .map(|n| n.parse::<u32>().ok().filter(|&n| n != 0));
            let (rows, second, third) = (parts.next()??, parts.next()??, parts.next()??);
            if parts.next().is_some() {
                return None;
            }
            let tiles = match kind {
                "blockedr" | "blockedc" => Tiles::Blocked {
                    rows,
                    columns: second,
                    width: third,
                    column_major: kind == "blockedc",
                },
                _ => return None,
            };
            Some((prefix, tiles))
        })
        .ok_or_else(invalid)?;
        let rows = match prefix {
            "" => Rows::Stored,
            "up_gate" => Rows::Shuffled { gated: true },
            "down" => Rows::Shuffled { gated: false },
            order if order.starts_with("interleaved") => {
                let block = order
                    .strip_prefix("interleaved")
                    .and_then(|value| value.parse::<u32>().ok())
                    .filter(|&n| n != 0)
                    .ok_or_else(invalid)?;
                Rows::Interleaved { block }
            }
            other => {
                let block = other
                    .strip_prefix("expanded")
                    .ok_or_else(invalid)?
                    .parse::<u32>()
                    .map_err(|_| invalid())?;
                if block == 0 {
                    return Err(invalid());
                }
                Rows::Expanded { block }
            }
        };
        Ok(Self {
            rows,
            padding,
            tiles,
        })
    }
}

/// A position in a checkpoint's tree of tensor names (`model.layers.3.self_attn`).
#[derive(Clone, Debug)]
pub struct Weights<'checkpoint> {
    checkpoint: &'checkpoint Checkpoint,
    path: String,
    dtype: DType,
    selection: Option<Vec<crate::abi::Part>>,
    layout: Layout,
    host_mapped: bool,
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
            layout: Layout::ROW_MAJOR,
            host_mapped: false,
        }
    }

    /// The same position with target element type `dtype` (for weights stored in a fixed type
    /// such as `DType::F32` inside a `DType::Bf16` model).
    pub fn with_dtype(&self, dtype: DType) -> Self {
        Self {
            dtype,
            ..self.clone()
        }
    }

    /// The same position read in the layout `layout` ([`Layout`]): what a load from it states
    /// the base arranges the weight in.
    pub fn layout(&self, layout: Layout) -> Self {
        Self {
            layout,
            ..self.clone()
        }
    }

    /// Marks the weight at this position as sparsely accessed and eligible to reside in
    /// NUMA-affine page-locked host memory mapped read-only into the GPU address space
    /// (`CU_MEMHOSTREGISTER_DEVICEMAP`) when the deployment enables
    /// `load_config.host_mapped_weights`.
    ///
    /// When `load_config.host_mapped_weights` is disabled (the default), the weight loads into
    /// device memory as usual.
    pub fn host_mapped(&self) -> Self {
        Self {
            host_mapped: true,
            ..self.clone()
        }
    }

    /// The extents a read of logical extents `dims` is held in under this position's [`Layout`].
    pub fn extents(&self, dims: &[usize]) -> Vec<usize> {
        self.layout.extents(dims)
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

    /// Reads this rank's shard `parallel` of the stored tensor from the checkpoint's files, in
    /// element type `dtype` and in this position's [`Layout`]: a floating tensor stored in
    /// another floating type is converted by the base as it reads it (each element rounded to
    /// nearest even), so the stored type is never held beside it; any other tensor is read in
    /// its stored type, which the caller views or refuses. A selection's entries are viewed with
    /// the extents `shape`, which hold as many elements as they do.
    ///
    /// Called by `load/safetensors` kernels; `load/dummy` kernels never invoke this method so
    /// dummy deployments never touch checkpoint weight files.
    pub fn stored(&self, parallel: Parallel, shape: &[usize], dtype: DType) -> Result<Tensor> {
        let handle = match (&self.selection, self.host_mapped) {
            (Some(parts), false) => {
                base::checkpoint_select(self.checkpoint.id, parts, (shape, dtype), self.layout)?
            }
            (Some(parts), true) => base::checkpoint_select_host_mapped(
                self.checkpoint.id,
                parts,
                (shape, dtype),
                self.layout,
            )?,
            (None, false) => base::checkpoint_tensor(
                self.checkpoint.id,
                &self.path,
                parallel.shard(),
                dtype,
                self.layout,
            )?,
            (None, true) => base::checkpoint_tensor_host_mapped(
                self.checkpoint.id,
                &self.path,
                parallel.shard(),
                dtype,
                self.layout,
            )?,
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
    pub fn select(&self, shape: &[usize], selection: AxisRuns<'_>) -> Result<Tensor> {
        let selected = Self {
            selection: Some(vec![self.part(selection)]),
            ..self.clone()
        };
        selected.load(Parallel::None, shape)
    }

    /// Loads the concatenation of `parts` along axis 0 viewed with the extents `shape` through
    /// the [`Load`] operator, in the element type and the layout of the first part's position.
    /// An empty `shape` views it in the parts' own extents as the checkpoint stores them: the
    /// first axes of their selections summed, every later axis the parts' common one. A model
    /// whose configuration does not state a stored table's rows reads it so.
    pub fn concat(shape: &[usize], parts: &[(Weights<'_>, AxisRuns<'_>)]) -> Result<Tensor> {
        let Some((first, _)) = parts.first() else {
            return Err(Error::new("a concatenation of no tensors"));
        };
        let named: Vec<crate::abi::Part> = parts
            .iter()
            .map(|(weights, selection)| weights.part(selection))
            .collect();
        let combined = Weights {
            selection: Some(named),
            ..first.clone()
        };
        combined.load(Parallel::None, shape)
    }

    /// The part descriptor for `selection`.
    fn part(&self, selection: AxisRuns<'_>) -> crate::abi::Part {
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

/// Brings one tensor of a model onto the device as the model computes with it.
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

/// Wire payload carrying [`LoadArgs`] across wasm instance boundaries; the checkpoint crosses
/// as a handle of its own ([`Arg::Borrow`]), which the base lends on to the callee.
#[derive(Serialize, Deserialize)]
struct LoadWire {
    path: String,
    dtype: DType,
    selection: Option<Vec<crate::abi::Part>>,
    layout: Layout,
    #[serde(default)]
    host_mapped: bool,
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
            path: arguments.weights.path.clone(),
            dtype: arguments.weights.dtype,
            selection: arguments.weights.selection.clone(),
            layout: arguments.weights.layout,
            host_mapped: arguments.weights.host_mapped,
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
            Arg::Borrow(arguments.weights.checkpoint.id),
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
        // The checkpoint is the caller's, lent on to this instance for the call under a handle
        // of its own table.
        let [
            Argument::Text(encoded),
            Argument::Borrow(checkpoint),
            Argument::Output,
        ] = listed
        else {
            return Err(Error::new(format!(
                "`load` cross-instance call expects [Text, Object, Output], got {} arguments",
                listed.len()
            )));
        };
        let wire: LoadWire = serde_json::from_str(encoded)?;
        let checkpoint = Checkpoint { id: *checkpoint };
        let weights = Weights {
            checkpoint: &checkpoint,
            path: wire.path,
            dtype: wire.dtype,
            selection: wire.selection,
            layout: wire.layout,
            host_mapped: wire.host_mapped,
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

#[cfg(test)]
mod tests {
    use super::{Layout, Padding, Rows, Tiles};

    #[test]
    fn layout_display_and_from_str_round_trip() {
        let rows = [
            Rows::Stored,
            Rows::Shuffled { gated: false },
            Rows::Shuffled { gated: true },
            Rows::Interleaved { block: 8 },
            Rows::Expanded { block: 32 },
        ];
        let tiles = [
            Tiles::RowMajor,
            Tiles::BlockMajorK,
            Tiles::Swizzled,
            Tiles::SwizzledK,
            Tiles::Blocked {
                rows: 64,
                columns: 32,
                width: 8,
                column_major: false,
            },
            Tiles::Blocked {
                rows: 64,
                columns: 32,
                width: 8,
                column_major: true,
            },
        ];
        let paddings = [
            Padding::NONE,
            Padding {
                rows: 128,
                columns: 1,
            },
            Padding {
                rows: 1,
                columns: 64,
            },
            Padding {
                rows: 128,
                columns: 64,
            },
        ];
        for row in rows {
            for tile in tiles {
                for padding in paddings {
                    let layout = Layout {
                        rows: row,
                        padding,
                        tiles: tile,
                    };
                    let text = layout.to_string();
                    assert_eq!(text.parse::<Layout>().ok(), Some(layout), "{text}");
                }
            }
        }
        for invalid in [
            "",
            "_row_major",
            "unknown_block_k",
            "expanded0_swizzled_128x4",
            "expanded_swizzled_128x4",
            "up_gate_block_k_padded_0x1",
            "up_gate_block_k_padded_1x1",
            "up_gate_block_k_padded_128",
        ] {
            assert!(invalid.parse::<Layout>().is_err(), "{invalid}");
        }
    }
}
