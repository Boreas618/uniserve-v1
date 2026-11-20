//! Checkpoint weight, projection, expert stack, and expert exchange helpers on [`TensorHost`].

use std::collections::BTreeSet;
use std::ops::Range;
use std::sync::Arc;

use nn::family::ExpertOrder;
use nn::functional::{self as f, Activation};
use nn::quantization::{Nvfp4Share, Nvfp4Stack, Scheme, StackShare, WeightOnlyStack};
use nn::weights::{PartBlock, WeightLayout, WeightSource};
use nn::{ExpertExchange, WeightLoader};
use ops::moe::ExpertExchange as ExchangeOp;
use ops::moe::grouped::{GatherGemmNvfp4, RouteGemmNvfp4, WEIGHT_SCALE_LAYOUT, packed_width};
use registry::{Access, Handles, ObjectEntry};
use tensor::{DType, Device, Shape, Tensor};

use super::files::{holds, pin, read_select, read_shard, read_tensor};
use super::{
    ExchangedLayer, ExpertStacks, Projection, Share, Slot, StoredRead, TensorHost, activation,
    adopt_slot, expert_slots, ordered_slots, slot_ref, stack_key,
};

/// The two stacks of a routed block's experts a product reads: dense, or weight-only.
#[derive(Clone, Copy)]
pub(super) enum Stacks<'a> {
    Dense(&'a Tensor, &'a Tensor),
    WeightOnly(&'a WeightOnlyStack, &'a WeightOnlyStack),
}

impl Stacks<'_> {
    /// The experts the stacks hold and each one's intermediate width.
    fn extents(&self) -> (usize, usize) {
        let up_gate = match self {
            Self::Dense(up_gate, _) => *up_gate,
            Self::WeightOnly(up_gate, _) => &up_gate.values,
        };
        (up_gate.dims()[0], up_gate.dims()[1] / 2)
    }

    /// The gated first product over `x`'s rows routed by `ids` and sorted into `maps`.
    fn gather(
        &self,
        x: &Tensor,
        ids: &Tensor,
        maps: &Tensor,
        activation: Activation,
    ) -> nn::Result<Tensor> {
        match self {
            Self::Dense(up_gate, _) => f::gather_gemm(x, up_gate, ids, maps, activation),
            Self::WeightOnly(up_gate, _) => {
                f::gather_dequant_gemm(x, up_gate, maps, activation, ids.dims()[1])
            }
        }
    }

    /// The second product over the gated rows `gated` of the routes `ids` sorted into `maps`.
    fn route(&self, gated: &Tensor, ids: &Tensor, maps: &Tensor) -> nn::Result<Tensor> {
        match self {
            Self::Dense(_, down) => f::route_gemm(gated, down, ids, maps),
            Self::WeightOnly(_, down) => {
                f::route_dequant_gemm(gated, down, maps, (ids.dims()[0], ids.dims()[1]))
            }
        }
    }
}

/// The three `[held]` FP32 tables the expert exchange's one launch multiplies NVFP4 experts by
/// (`nn::functional::expert_exchange_fused`): the first product's dequantization (each expert's
/// up/gate tensor scale times its rows' activation scale), the second product's, and the global
/// scale the gated rows are encoded with.
pub(super) type FusedTables = [Tensor; 3];

/// The experts the slots `first .. first + held` of the routed block `block` hold, in slot
/// order: the deployment's `order` of the block, or the checkpoint's own order for a block it
/// does not name.
pub(super) fn held_experts(
    order: &ExpertOrder,
    block: &str,
    first: usize,
    held: usize,
) -> Vec<u32> {
    match order.get(block) {
        Some(order) if !order.is_empty() => order.iter().skip(first).take(held).copied().collect(),
        _ => (first as u32..(first + held) as u32).collect(),
    }
}

/// The packed experts `gated`, `projected` of a routed layer over an expert group's `exchange`
/// in its one launch (`nn::modules::MoE`'s fused exchange): the routes of `x`'s tokens (`ids`,
/// `weights`) travel to the ranks that hold their experts, which multiply them in with the
/// stacks' `tables`, and each token's sum comes back: `[tokens, hidden]`. `live_tokens` is the
/// batch's count of live rows; a rank with no tokens of its own sends none.
pub(super) fn exchange_fused(
    (x, ids, weights): (&Tensor, &Tensor, &Tensor),
    (gated, projected, tables): (&Nvfp4Stack, &Nvfp4Stack, &FusedTables),
    experts: u32,
    live_tokens: Option<&Tensor>,
    exchange: &ExpertExchange,
) -> nn::Result<Tensor> {
    if !exchange.fused {
        return Err(nn::Error::Unsupported(
            "packed experts run in the exchange's one launch, and the exchange lent is of \
             two launches"
                .to_owned(),
        ));
    }
    let [up_gate_alpha, down_alpha, gated_scale] = tables;

    f::expert_exchange_fused(
        x,
        ids,
        weights,
        live_tokens,
        exchange,
        gated,
        projected,
        [up_gate_alpha, down_alpha, gated_scale],
        experts,
    )
}

/// The tables of [`FusedTables`], in their order.
pub(super) const FUSED_TABLES: [&str; 3] = ["up_gate_alpha", "down_alpha", "gated_scale"];

/// The name `open` keeps the table `table` of the exchange's launch under, beside the stacked
/// first projection kept as `up_gate` ([`stack_key`]).
pub(super) fn fused_key(up_gate: &str, table: &str) -> String {
    format!("{up_gate}.{table}")
}

impl TensorHost {
    /// A read of the checkpoint, held until `load` brings it onto the device: its extents and
    /// element type from the checkpoint's headers, or from what the first `open` recorded for a
    /// model opened again.
    pub(super) fn stored(
        &mut self,
        handles: &mut Handles<ObjectEntry>,
        read: StoredRead,
        extents: impl FnOnce(&WeightLoader<'static>) -> Result<(Vec<usize>, DType), String>,
    ) -> Result<u32, String> {
        let key = read.key(None);
        let opened = self
            .opened
            .get(&key)
            .map(|tensor| (tensor.dims().to_vec(), tensor.dtype()));
        let (shape, dtype) = match self.extents.get(&key).cloned().or(opened) {
            Some(known) => known,
            None => {
                let known = extents(self.loader()?)?;
                self.extents.insert(key, known.clone());
                known
            }
        };
        Ok(adopt_slot(
            handles,
            Slot::Stored { shape, dtype, read },
            Access::Read,
        ))
    }

    /// The tensor the read `handle` names brought onto the device as the checkpoint stores it,
    /// or converted to `pinned` as it is read; any other tensor as it is.
    pub(super) fn brought(
        &mut self,
        handles: &Handles<ObjectEntry>,
        handle: u32,
        pinned: Option<DType>,
    ) -> Result<Tensor, String> {
        let Some(Slot::Stored { read, shape, .. }) = slot_ref(handles, handle).cloned() else {
            return self.tensor(handles, handle).cloned();
        };
        let tensor = self.opened(read.key(pinned), |loader| match &read {
            StoredRead::Whole(name) => read_tensor(loader, name, pinned),
            StoredRead::Shard(name, axis, split) => {
                read_shard(loader, name, (*axis, *split), pinned)
            }
            StoredRead::Select(parts) => read_select(loader, parts, pinned),
        })?;
        tensor
            .reshape(Shape::from(shape))
            .map_err(|error| format!("bringing tensor {handle} onto the device: {error}"))
    }

    /// The stacks of the experts `window` of `experts` under the checkpoint module `list`, whose
    /// up, gate and down projections are `projections`, at the `columns` of each expert's
    /// intermediate width, as the base's grouped products read them, read through the loader
    /// the first time: dense stacks, or packed NVFP4 stacks with their scales, a block of the
    /// width padded with zeros to whole tiles of the packed products
    /// (`ops::moe::grouped::packed_width`), in the expert exchange's arrangement with its
    /// tables when the rank's mesh exchanges the block's routes. An `open` again binds what the
    /// first read.
    pub(super) fn opened_experts(
        &mut self,
        list: &str,
        [up, gate, down]: [&str; 3],
        window: &[u32],
        (experts, columns): (u32, Range<u32>),
    ) -> Result<ExpertStacks, String> {
        let exchanged = self.mesh.exchanges_experts();
        let key = |stack: &str| stack_key(list, stack, window, &columns);
        let tables = FUSED_TABLES.map(|table| fused_key(&key("up_gate"), table));
        if let (Some(up_gate), Some(down)) = (
            self.opened_stacks.get(&key("up_gate")),
            self.opened_stacks.get(&key("down")),
        ) {
            let fused = match exchanged {
                true => Some(
                    tables
                        .iter()
                        .map(|name| {
                            self.opened
                                .get(name)
                                .cloned()
                                .ok_or_else(|| format!("the model's open read no table `{name}`"))
                        })
                        .collect::<Result<Vec<_>, _>>()?
                        .try_into()
                        .map_err(|_| "three tables of the exchange".to_owned())?,
                ),
                false => None,
            };
            return Ok(ExpertStacks::Packed(
                Box::new(up_gate.clone()),
                Box::new(down.clone()),
                fused,
            ));
        }
        if let (Some(up_gate), Some(down)) = (
            self.opened_weight_only.get(&key("up_gate")),
            self.opened_weight_only.get(&key("down")),
        ) {
            return Ok(ExpertStacks::WeightOnly(
                Box::new(up_gate.clone()),
                Box::new(down.clone()),
            ));
        }
        if let (Some(up_gate), Some(down)) = (
            self.opened.get(&key("up_gate")),
            self.opened.get(&key("down")),
        ) {
            return Ok(ExpertStacks::Dense(up_gate.clone(), down.clone()));
        }

        let loader = self.loader()?;
        let fail = |error: nn::Error| format!("the experts of `{list}`: {error}");
        let first = window.first().copied().unwrap_or(0);
        let weight = |expert: u32, module: &str| format!("{list}.{expert}.{module}.weight");
        let checkpoint = loader.checkpoint();
        let dims = |name: String| {
            checkpoint
                .tensor(&name)
                .map(|stored| stored.shape.dims().to_vec())
                .ok_or_else(|| format!("the checkpoint holds no tensor `{name}`"))
        };

        // Every expert's whole intermediate width is the rows of its up projection; a rank's
        // block of it is a share of those rows and of the down projection's columns.
        let up_dims = dims(weight(first, up))?;
        let &[intermediate, _] = up_dims.as_slice() else {
            return Err(format!(
                "the experts of `{list}`: an up projection of {up_dims:?}"
            ));
        };
        if columns.is_empty() || columns.end as usize > intermediate {
            return Err(format!(
                "the experts of `{list}`: columns {columns:?} of an intermediate width of \
                 {intermediate}"
            ));
        }
        let shared = columns.len() < intermediate;
        let scheme = loader.scheme(&weight(first, up));
        let packed = scheme == Scheme::Nvfp4;

        if matches!(scheme, Scheme::Nvfp4WeightOnly | Scheme::Fp8BlockWeightOnly) {
            // The checkpoint's own encoding: a rank's block of the width is rows of the up and
            // gate projections and columns of the down projection, whole blocks of their scales.
            let (first_column, count) = (
                u64::from(columns.start),
                u64::from(columns.end - columns.start),
            );
            let (rows, columns) = match shared {
                true => (
                    Some(StackShare::Rows {
                        first: first_column,
                        count,
                    }),
                    Some(StackShare::Columns {
                        first: first_column,
                        count,
                    }),
                ),
                false => (None, None),
            };
            let names = loader.names();
            let stack = |name: &str, projections: &[&str], share| {
                loader
                    .weight_only_stack(name, list, projections, window, scheme, names, share)
                    .map_err(fail)
            };
            let up_gate = stack(&key("up_gate"), &[up, gate], rows)?;
            let down = stack(&key("down"), &[down], columns)?;

            self.opened_weight_only
                .insert(key("up_gate"), up_gate.clone());
            self.opened_weight_only.insert(key("down"), down.clone());
            return Ok(ExpertStacks::WeightOnly(Box::new(up_gate), Box::new(down)));
        }

        if packed {
            let representation = loader.names();
            let count = u64::from(columns.end - columns.start);
            let padded = u64::from(packed_width(columns.end - columns.start));
            // A packed block holds whole block scales of sixteen, and the exchange's launch
            // reads whole experts: a block of the width is the routed products' alone.
            if shared && (exchanged || !count.is_multiple_of(16)) {
                return Err(format!(
                    "the experts of `{list}`: packed experts split into blocks of {count} \
                     columns hold whole block scales of sixteen, and no expert group beside the \
                     split exchanges them"
                ));
            }
            let (rows, columns) = match shared {
                true => (
                    Some(Nvfp4Share::Rows {
                        first: u64::from(columns.start),
                        count,
                        padded,
                    }),
                    Some(Nvfp4Share::Columns {
                        first: u64::from(columns.start),
                        count,
                        padded,
                    }),
                ),
                false => (None, None),
            };
            // Each stack in the arrangement its reading operator declares: the exchange's one
            // launch, or the routed products'.
            let (gated_layout, down_layout) = match exchanged {
                true => (
                    (ExchangeOp::FUSED_UP_GATE_VALUES, ExchangeOp::FUSED_SCALES),
                    (ExchangeOp::FUSED_DOWN_VALUES, ExchangeOp::FUSED_SCALES),
                ),
                false => (
                    (GatherGemmNvfp4::WEIGHT_VALUES, WEIGHT_SCALE_LAYOUT),
                    (RouteGemmNvfp4::WEIGHT_VALUES, WEIGHT_SCALE_LAYOUT),
                ),
            };
            let stack = |name: &str, projections: &[&str], layout, share| {
                loader
                    .nvfp4_stack_share(
                        name,
                        list,
                        projections,
                        window,
                        experts,
                        representation,
                        layout,
                        true,
                        share,
                    )
                    .map_err(fail)
            };
            let (up_gate, up_scales) = stack(&key("up_gate"), &[up, gate], gated_layout, rows)?;
            let (down_stack, down_scales) = stack(&key("down"), &[down], down_layout, columns)?;

            // The exchange's launch dequantizes each product with the weight's tensor scale
            // times its rows' activation scale, and encodes the gated rows with the second
            // activation scale's reciprocal; a stacked first projection carries one tensor
            // scale an expert, which up and gate share.
            let fused = match exchanged {
                true => {
                    let values = [
                        up_scales
                            .chunks(2)
                            .map(|scales| scales[0] * up_gate.activation_scale)
                            .collect::<Vec<f32>>(),
                        down_scales
                            .iter()
                            .map(|scale| scale * down_stack.activation_scale)
                            .collect(),
                        vec![down_stack.activation_scale.recip(); window.len()],
                    ];
                    let mut made = Vec::with_capacity(3);
                    for (name, values) in tables.iter().zip(values) {
                        let table = loader
                            .root()
                            .constant(name, DType::F32, window.len(), &values)
                            .map_err(fail)?;
                        made.push(table);
                    }
                    Some(made)
                }
                false => None,
            };
            let fused: Option<FusedTables> = match fused {
                Some(made) => {
                    for (name, table) in tables.iter().zip(&made) {
                        self.opened.insert(name.clone(), table.clone());
                    }
                    Some(
                        made.try_into()
                            .map_err(|_| "three tables of the exchange".to_owned())?,
                    )
                }
                None => None,
            };
            self.opened_stacks.insert(key("up_gate"), up_gate.clone());
            self.opened_stacks.insert(key("down"), down_stack.clone());
            return Ok(ExpertStacks::Packed(
                Box::new(up_gate),
                Box::new(down_stack),
                fused,
            ));
        }

        // Dense experts, one module an expert: each expert's up rows before its gate rows, and
        // its down projection, as `nn::modules::MoE` reads a block of the module layout; a
        // rank's block is the rows of the up and gate projections and the columns of the down
        // projection.
        let down_dims = dims(weight(first, down))?;
        let (&[hidden, _], count) = (down_dims.as_slice(), window.len()) else {
            return Err(format!(
                "the experts of `{list}`: a down projection of {down_dims:?}"
            ));
        };
        let (start, width) = (
            u64::from(columns.start),
            u64::from(columns.end - columns.start),
        );
        let (hidden_u, intermediate_u) = (hidden as u64, intermediate as u64);
        let up_gate_shape = Shape::from(vec![count, 2 * width as usize, hidden]);
        let down_shape = Shape::from(vec![count, hidden, width as usize]);
        let rows_of = PartBlock {
            start: start * hidden_u,
            rows: width,
            columns: hidden_u,
            row_stride: hidden_u,
        };
        let columns_of = PartBlock {
            start,
            rows: hidden_u,
            columns: width,
            row_stride: intermediate_u,
        };

        let up_gate_source = WeightSource::Parts {
            parts: window
                .iter()
                .flat_map(|&expert| [weight(expert, up), weight(expert, gate)])
                .collect(),
            shape: up_gate_shape.clone(),
            block: shared.then_some(rows_of),
        };
        let down_source = WeightSource::Parts {
            parts: window.iter().map(|&expert| weight(expert, down)).collect(),
            shape: down_shape.clone(),
            block: shared.then_some(columns_of),
        };
        let root = loader.root();
        let up_gate = root
            .load(
                &key("up_gate"),
                &up_gate_source,
                WeightLayout::UP_GATE,
                &up_gate_shape,
                false,
            )
            .map_err(fail)?;
        let down = root
            .load(
                &key("down"),
                &down_source,
                WeightLayout::DOWN,
                &down_shape,
                false,
            )
            .map_err(fail)?;

        self.opened.insert(key("up_gate"), up_gate.clone());
        self.opened.insert(key("down"), down.clone());
        Ok(ExpertStacks::Dense(up_gate, down))
    }

    /// The tensor `open` read under `name`, read through the loader by `read` the first time.
    pub(super) fn opened(
        &mut self,
        name: String,
        read: impl FnOnce(&WeightLoader<'static>) -> Result<Tensor, String>,
    ) -> Result<Tensor, String> {
        if let Some(tensor) = self.opened.get(&name) {
            return Ok(tensor.clone());
        }
        let tensor = read(self.loader()?)?;
        self.opened.insert(name, tensor.clone());
        Ok(tensor)
    }

    /// The projection whose weight a package reads as `name` (`<module>.weight`, or
    /// `<component>.<module>.weight` of a pipeline's component), when its representation encodes
    /// that weight: the export's declaration of the checkpoint's own tensors as the loader reads
    /// them, or the component's declaration ([`TensorHost::declaring`]). The base loads it as the
    /// projection the module is (`nn::modules::Linear`, with the module's bias when the
    /// checkpoint stores one), this rank's `share` of it, its product unreduced: the package's
    /// layer reduces a row-parallel product itself. `None` for a weight read dense.
    ///
    /// # Errors
    ///
    /// A share of rows that is not one block of a split of the output channels, a split of
    /// another axis than a matrix has, or a projection the loader refuses.
    pub(super) fn projection(
        &mut self,
        name: &str,
        share: Share,
    ) -> Result<Option<Projection>, String> {
        self.projection_as(name, share, None)
    }

    /// [`TensorHost::projection`] with its share and its weight's dense values read in `pinned`,
    /// when that states a type: the projection a model's `open` casts, read converted as a
    /// module's pinned type reads it.
    pub(super) fn projection_as(
        &mut self,
        name: &str,
        share: Share,
        pinned: Option<DType>,
    ) -> Result<Option<Projection>, String> {
        let key = format!("projection {name} {share:?} {pinned:?}");
        if let Some(projection) = self.opened_projections.get(&key) {
            return Ok(Some(projection.clone()));
        }
        // A model opened again in a new instance reads what its first `open` read, with no
        // loader: a projection it read is among the opened projections, and any other weight
        // read as stored is among the opened tensors.
        if self.loader.is_none() && self.opening {
            return Ok(None);
        }
        let Some(module) = name.strip_suffix(".weight") else {
            return Ok(None);
        };

        // The checkpoint whose shards hold the weight, the reader of its representation and
        // the names of the module and its weight there.
        let loader = self.loader()?;
        let checkpoint = loader.checkpoint();
        let component = name
            .split_once('.')
            .filter(|(component, _)| self.declarations.contains_key(*component));
        let (stage, reader, module) = match component {
            Some((component, weight)) => {
                let stage = checkpoint
                    .stage(component)
                    .map_err(|_| format!("the checkpoint holds no component `{component}`"))?;
                let mut reader = loader
                    .reborrow(stage)
                    .map_err(|error| format!("reading `{name}`: {error}"))?;
                reader
                    .declare(&self.declarations[component])
                    .map_err(|error| format!("declaring `{component}`: {error}"))?;
                let module = weight.strip_suffix(".weight").unwrap_or(weight);
                (stage, reader, module)
            }
            None => {
                let reader = loader
                    .reborrow(checkpoint)
                    .map_err(|error| format!("reading `{name}`: {error}"))?;
                (checkpoint, reader, module)
            }
        };
        let weight = format!("{module}.weight");
        let scheme = reader.scheme(&weight);
        if scheme == Scheme::Dense {
            return Ok(None);
        }

        // The stored matrix's rows are the output channels; a packed NVFP4 matrix holds two
        // codes a byte along the contraction.
        let stored = stage
            .tensor(&weight)
            .ok_or_else(|| format!("the checkpoint holds no tensor `{name}`"))?;
        let &[outputs, columns] = stored.shape.dims() else {
            return Err(format!(
                "`{name}` is a projection's weight, not {:?}",
                stored.shape
            ));
        };
        let inputs = match scheme {
            Scheme::Nvfp4 | Scheme::Nvfp4WeightOnly => 2 * columns,
            _ => columns,
        };
        let split = |parts: usize, index: usize| {
            nn::collective::Split::new(parts as u32, index as u32)
                .map_err(|error| format!("reading `{name}`: {error}"))
        };
        let parallel = match share {
            Share::Whole => nn::modules::Parallel::None,
            Share::Rows { first, count }
                if count > 0 && outputs.is_multiple_of(count) && first.is_multiple_of(count) =>
            {
                nn::modules::Parallel::Column(split(outputs / count, first / count)?)
            }
            Share::Rows { first, count } => {
                return Err(format!(
                    "rows {first}..{} of `{name}` are no block of its {outputs} output channels, \
                     which its encoded representation is read in",
                    first + count
                ));
            }
            Share::Split { axis: 0, split: of } => {
                nn::modules::Parallel::Column(split(of.parts as usize, of.index as usize)?)
            }
            Share::Split { axis: 1, split: of } => {
                nn::modules::Parallel::Row(split(of.parts as usize, of.index as usize)?)
            }
            Share::Split { axis, .. } => {
                return Err(format!("`{name}` is a matrix, split along axis {axis}"));
            }
        };
        let bias = holds(stage, &format!("{module}.bias"));
        let linear = nn::modules::Linear::load(
            &nn::modules::LinearConfig {
                inputs: inputs as u32,
                outputs: outputs as u32,
                bias,
                parallel,
            },
            pin(reader.root(), pinned).pp(module),
        )
        .map_err(|error| format!("loading the projection `{name}`: {error}"))?
        .local();

        // The rows it reads and writes are the checkpoint's dense type when its weight states
        // none: a calibrated export's activations are its floating-point rows.
        let dense = stage
            .stored_types()
            .into_iter()
            .map(|(dtype, _)| dtype)
            .find(|dtype| matches!(dtype, DType::BF16 | DType::F16))
            .unwrap_or(DType::BF16);
        let projection = Projection {
            shape: vec![linear.n() as usize, linear.k() as usize],
            dtype: linear.dtype().or(pinned).unwrap_or(dense),
            linear: Arc::new(linear),
            name: name.to_owned(),
            share,
        };
        self.opened_projections.insert(key, projection.clone());
        Ok(Some(projection))
    }

    /// The projection the handle `weight` names, when the base loaded it as one.
    pub(super) fn projection_of<'a>(
        &self,
        handles: &'a Handles<ObjectEntry>,
        weight: u32,
    ) -> Option<&'a Arc<nn::modules::Linear>> {
        self.projection_slot(handles, weight)
            .map(|projection| &projection.linear)
    }

    /// The projection slot the handle `weight` names, when the base loaded it as one.
    pub(super) fn projection_slot<'a>(
        &self,
        handles: &'a Handles<ObjectEntry>,
        weight: u32,
    ) -> Option<&'a Projection> {
        match slot_ref(handles, weight) {
            Some(Slot::Projection(projection)) => Some(projection),
            _ => None,
        }
    }

    /// `projection` read again with its weight's dense values in `dtype`, adopted as a new
    /// read-only handle.
    pub(super) fn projection_cast(
        &mut self,
        handles: &mut Handles<ObjectEntry>,
        projection: &Projection,
        dtype: DType,
    ) -> Result<u32, String> {
        let cast = self
            .projection_as(&projection.name, projection.share, Some(dtype))?
            .ok_or_else(|| format!("`{}` is no longer read as a projection", projection.name))?;
        Ok(adopt_slot(handles, Slot::Projection(cast), Access::Read))
    }

    /// Lends `loader` to the `open` the caller makes next, until [`TensorHost::end_lending`].
    ///
    /// # Safety
    ///
    /// `loader` outlives every call into the instance before `end_lending`.
    pub(crate) unsafe fn lend_loader(&mut self, loader: &WeightLoader<'_>) {
        self.loader = Some(std::ptr::from_ref(loader).cast());
        self.opening = true;
    }

    /// The checkpoint tensor `name` of the `open` in progress read as `dtype`: the loader
    /// converts its elements as it reads them, as a module that pins its representation does,
    /// and the result is read again by an `open` in a new instance.
    pub(super) fn opened_as(&mut self, name: &str, dtype: DType) -> Result<Tensor, String> {
        self.opened(format!("{name} as {dtype:?}"), |loader| {
            read_tensor(loader, name, Some(dtype))
        })
    }

    /// The host tensor `values` the `open` in progress moves to the device, published through
    /// the loader as a constant of the model: the next in the order this `open` makes them.
    pub(super) fn opened_values(&mut self, values: &Tensor) -> Result<Tensor, String> {
        let name = format!("constant/{}", self.made);
        self.made += 1;

        self.opened(name.clone(), |loader| {
            loader
                .root()
                .constant_from(&name, values)
                .map_err(|error| format!("{name}: {error}"))
        })
    }

    /// A table of zeros the `open` in progress reserves, which the model's launches write after
    /// the load (`initialize`): writable on the device for as long as the model, the next in the
    /// order this `open` makes them.
    pub(super) fn opened_table(&mut self, shape: &[usize], dtype: DType) -> Result<Tensor, String> {
        let name = format!("table/{}", self.made);
        self.made += 1;

        self.opened(name.clone(), |loader| {
            loader
                .root()
                .writable_zeros(&name, dtype, Shape::from(shape.to_vec()))
                .map_err(|error| format!("{name}: {error}"))
        })
    }

    /// Makes the constants that map each expert of a routed block to the slot it is held in,
    /// while `open` is lent the loader: the map a router's top-k writes its routes through. A
    /// block of `experts` experts, for every count in `counts`, holds them in the checkpoint's
    /// order, and a block the deployment's order names in that order's slots (its inverse).
    pub(crate) fn hold_experts(&mut self, counts: &BTreeSet<usize>) -> Result<(), String> {
        let identity = counts
            .iter()
            .map(|&experts| (expert_slots(experts), (0..experts as u32).collect()));
        let ordered = self.order.iter().map(|(block, order)| {
            let mut slots = vec![0u32; order.len()];
            for (slot, expert) in order.iter().enumerate() {
                if let Some(held) = slots.get_mut(*expert as usize) {
                    *held = slot as u32;
                }
            }
            (ordered_slots(block), slots)
        });
        let maps: Vec<(String, Vec<u32>)> = identity.chain(ordered).collect();

        for (name, slots) in maps {
            self.opened(name.clone(), |loader| {
                let order = Tensor::new(slots.as_slice(), &Device::Cpu)
                    .map_err(|error| format!("the expert slots: {error}"))?;
                loader
                    .root()
                    .constant_from(&name, &order)
                    .map_err(|error| format!("the expert slots: {error}"))
            })?;
        }
        Ok(())
    }

    /// A constant `open` computes on the host and keeps as long as the model, `values` in FP32,
    /// read through the loader under `name` the first time.
    pub(super) fn opened_constant(
        &mut self,
        name: String,
        values: &[f32],
    ) -> Result<Tensor, String> {
        self.opened(name.clone(), |loader| {
            loader
                .root()
                .constant(&name, DType::F32, values.len(), values)
                .map_err(|error| format!("{name}: {error}"))
        })
    }

    /// The rank's experts of a routed layer over an expert group's `exchange`, as the native
    /// block computes it (`nn::modules::MoE`): each route of `x`'s tokens (`ids`, `weights`) is
    /// dispatched to the rank that holds its expert, this rank's window of the experts (`up_gate`,
    /// `down`, of `experts` in all) runs over the rows it received, and the combine takes back
    /// each of its tokens' sums: `[tokens, hidden]`. `live_tokens` is the batch's count of live
    /// rows; a rank with no tokens of its own sends none.
    pub(super) fn exchange_routes(
        &self,
        (x, ids, weights): (&Tensor, &Tensor, &Tensor),
        stacks: Stacks<'_>,
        experts: usize,
        activation: Activation,
        live_tokens: Option<&Tensor>,
        exchange: &ExpertExchange,
    ) -> nn::Result<Tensor> {
        let (held, intermediate) = stacks.extents();
        let local = self.mesh.experts.range(experts);
        if local.len() != held {
            return Err(nn::Error::shape(
                "expert_exchange",
                format!(
                    "a window of {held} experts on rank {} of {} expert ranks over {experts}",
                    self.mesh.experts.index, self.mesh.experts.parts
                ),
            ));
        }
        let local = local.start as u32..local.end as u32;
        let (experts, intermediate) = (experts as u32, intermediate as u32);

        // 1. Dispatch: each route goes to the rank that holds its expert.
        f::expert_dispatch(
            x,
            ids,
            weights,
            live_tokens,
            exchange,
            experts,
            intermediate,
        )?;

        // A rank that holds no experts receives nothing: only its tokens' sums come back.
        if !exchange.source_only {
            // 2. The rows this rank received, to the rows the step holds per rank, grouped by
            //    its own experts. The ranks agree on the device how many of them are live.
            let received = exchange.ranks as usize * exchange.step_rows as usize;
            let states = exchange.states.narrow(0, 0, received)?;
            let received_ids = exchange.ids.narrow(0, 0, received)?;
            let received_weights = exchange.weights.narrow(0, 0, received)?;
            let maps = f::moe_sort(
                &received_ids,
                &received_weights,
                experts,
                local,
                Some(&exchange.live),
            )?;

            // 3. Both products over this rank's stacks, and each received row's sum left where
            //    the combine returns it from.
            let gated = stacks.gather(&states, &received_ids, &maps, activation)?;
            let products = stacks.route(&gated, &received_ids, &maps)?;
            f::moe_unpermute(
                &products,
                &maps,
                &received_weights,
                Some(&exchange.combined.narrow(0, 0, received)?),
            )?;
        }

        // 4. Combine: the ranks' sums for this rank's tokens.
        f::expert_combine(x.dims()[0], live_tokens, exchange, experts, intermediate)
    }

    /// Runs every exchanged layer of `layers` for one step of the expert group with no tokens
    /// of this rank's own, in their order: the rank's experts serve the routes its peers send
    /// it. The layers' stacks are the ones the model's `open` read.
    ///
    /// # Errors
    ///
    /// A stack `open` did not read, or an operator's refusal.
    pub(crate) fn join(
        &self,
        layers: &[ExchangedLayer],
        exchange: &ExpertExchange,
    ) -> nn::Result<()> {
        let stack = |(name, dims): &(String, Vec<usize>)| -> nn::Result<Tensor> {
            let read = match self.opened.get(name) {
                Some(read) => read,
                None => {
                    return Err(nn::Error::Unsupported(format!(
                        "the model's open read no stack `{name}`"
                    )));
                }
            };
            Ok(read.reshape(Shape::from(dims.clone()))?)
        };

        // No rows of the exchange's own tensors: the element types and widths a launch reads.
        let none = |rows: &Tensor| rows.narrow(0, 0, 0);
        for (up_gate, down, experts, code) in layers {
            // Packed experts run in the exchange's one launch, with the tables `open` made.
            if let (Some(gated), Some(projected)) = (
                self.opened_stacks.get(&up_gate.0),
                self.opened_stacks.get(&down.0),
            ) {
                let table = |table: &str| -> nn::Result<Tensor> {
                    let name = fused_key(&up_gate.0, table);
                    self.opened.get(&name).cloned().ok_or_else(|| {
                        nn::Error::Unsupported(format!("the model's open read no table `{name}`"))
                    })
                };
                let [first, second, third] = FUSED_TABLES;
                let tables = [table(first)?, table(second)?, table(third)?];
                exchange_fused(
                    (
                        &none(&exchange.states)?,
                        &none(&exchange.ids)?,
                        &none(&exchange.weights)?,
                    ),
                    (gated, projected, &tables),
                    *experts as u32,
                    None,
                    exchange,
                )?;
                continue;
            }

            let activation = activation(*code).map_err(nn::Error::Unsupported)?;
            let (dense_up_gate, dense_down);
            let stacks = match (
                self.opened_weight_only.get(&up_gate.0),
                self.opened_weight_only.get(&down.0),
            ) {
                (Some(gated), Some(projected)) => Stacks::WeightOnly(gated, projected),
                _ => {
                    (dense_up_gate, dense_down) = (stack(up_gate)?, stack(down)?);
                    Stacks::Dense(&dense_up_gate, &dense_down)
                }
            };
            self.exchange_routes(
                (
                    &none(&exchange.states)?,
                    &none(&exchange.ids)?,
                    &none(&exchange.weights)?,
                ),
                stacks,
                *experts,
                activation,
                None,
                exchange,
            )?;
        }
        Ok(())
    }
}
