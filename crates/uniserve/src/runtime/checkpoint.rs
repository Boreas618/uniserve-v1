//! The checkpoint a model is opened from.

use std::ops::Range;

use serde::de::DeserializeOwned;

use crate::mesh::Parallel;
use crate::ops::{Experts, ExpertsArgs, Load, LoadArgs, call};
use crate::tensor::Tensor;
use crate::{Error, Result, base};

/// A checkpoint directory, which the base resolved from the `model` option.
#[derive(Debug)]
pub struct Checkpoint {
    pub(crate) id: u32,
}

impl Checkpoint {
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
    /// its collectives run under. The mesh `open` is handed is the place of the model's own
    /// network; a pipeline's other components are computed by blocks of their own.
    ///
    /// # Errors
    ///
    /// No block of the deployment computes the component.
    pub fn mesh(&self, component: &str) -> Result<crate::mesh::DeviceMesh> {
        base::checkpoint_mesh(self.id, component)
    }

    /// The checkpoint's weights, read lazily by name.
    pub fn weights(&self) -> Weights<'_> {
        Weights {
            checkpoint: self,
            path: String::new(),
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
}

impl Weights<'_> {
    /// The subtree at `name` under this position.
    pub fn at(&self, name: impl std::fmt::Display) -> Self {
        let path = match self.path.as_str() {
            "" => name.to_string(),
            path => format!("{path}.{name}"),
        };

        Self {
            checkpoint: self.checkpoint,
            path,
        }
    }

    /// Whether the checkpoint stores a tensor at this position: how a model tells which of the
    /// layouts its checkpoints are written in this one has, such as experts stacked in one
    /// tensor a projection or stored one module an expert.
    ///
    /// # Errors
    ///
    /// The base's refusal.
    pub fn holds(&self) -> Result<bool> {
        base::checkpoint_holds(self.checkpoint.id, &self.path)
    }

    /// The module path of this position, which names a layer's spans.
    pub fn path(&self) -> &str {
        &self.path
    }

    /// The tensor at this position, as this rank computes with it: whole, or its shard under
    /// `parallel` (the rows of a column-parallel weight, the columns of a row-parallel one, each
    /// rank's [`crate::mesh::Split::range`] of them). The base reads the shard from the checkpoint, and the `load` operator
    /// brings it onto the device, so a package that registers a `load` kernel decides its
    /// representation there. The loaded tensor lives in shared blocks and is read-only.
    ///
    /// # Errors
    ///
    /// No tensor of this name, or a kernel that loads nothing.
    pub fn tensor(&self, parallel: Parallel) -> Result<Tensor> {
        let stored = Tensor::from_handle(base::checkpoint_tensor(
            self.checkpoint.id,
            &self.path,
            parallel.shard(),
        )?);
        self.load(stored)
    }

    /// The tensor at this position read in part, as `torch.cat` of its slices would hold it:
    /// along each axis `selection` lists, the runs of that axis in their order, every other axis
    /// whole. A rank's share of a weight split in several runs, and a stored tensor whose blocks
    /// a kernel reads in another order, are read this way; at most the last axis listed may be
    /// the innermost one, and then with one run. The `load` operator brings it onto the device
    /// as [`Weights::tensor`] does.
    ///
    /// # Errors
    ///
    /// No tensor of this name, a selection outside its extents, or a kernel that loads nothing.
    pub fn select(&self, selection: Selection<'_>) -> Result<Tensor> {
        let stored = Tensor::from_handle(base::checkpoint_select(
            self.checkpoint.id,
            &[self.part(selection)],
        )?);
        self.load(stored)
    }

    /// The tensors at `parts`' positions, each read in part as [`Weights::select`] reads it,
    /// concatenated along their first axis, which the other axes of every part agree on: the
    /// stack of several stored tensors a kernel reads as one, such as every expert's
    /// projections of a block stored one module an expert. The `load` operator brings it onto
    /// the device as [`Weights::tensor`] does.
    ///
    /// # Errors
    ///
    /// No parts, a tensor of no such name, a selection outside its extents, parts whose other
    /// axes differ, or a kernel that loads nothing.
    pub fn concat(parts: &[(Weights<'_>, Selection<'_>)]) -> Result<Tensor> {
        let Some((first, _)) = parts.first() else {
            return Err(Error::new("a concatenation of no tensors"));
        };
        let named: Vec<crate::abi::Part> = parts
            .iter()
            .map(|(weights, selection)| weights.part(selection))
            .collect();

        let stored = Tensor::from_handle(base::checkpoint_select(first.checkpoint.id, &named)?);
        first.load(stored)
    }

    /// The stacks of a routed block's experts held at this position, which holds one module an
    /// expert whose up, gate and down projections `projections` names: the slots `slots` of the
    /// block `block` of `experts` experts, each the expert the deployment's order places there,
    /// and of each expert the columns `columns` of its intermediate width. The base reads them
    /// in the representation the checkpoint stores them in, and the grouped products read them
    /// as they are ([`crate::ops::Experts`]): dense experts as `[held, 2 · width, hidden]`, each
    /// expert's up rows before its gate rows, and `[held, hidden, width]`.
    ///
    /// # Errors
    ///
    /// A projection the checkpoint lacks, experts of other extents than the first's, or a block
    /// of the width the base's products of the stored representation do not compute over.
    pub fn experts(
        &self,
        projections: [&str; 3],
        (experts, block): (usize, &str),
        slots: Range<usize>,
        columns: Range<usize>,
    ) -> Result<(Tensor, Tensor)> {
        let (mut up_gate, mut down) = (Tensor::unbound(), Tensor::unbound());

        call::<Experts>(ExpertsArgs {
            list: &self.path,
            projections: &projections.join(","),
            experts,
            block,
            first: slots.start,
            held: slots.len(),
            first_column: columns.start,
            columns: columns.len(),
            up_gate: &mut up_gate,
            down: &mut down,
        })?;
        Ok((up_gate, down))
    }

    /// The part of a read this position's tensor is under `selection`.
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

    /// `stored` brought onto the device by the kernel of the `load` operator.
    fn load(&self, stored: Tensor) -> Result<Tensor> {
        let mut loaded = Tensor::unbound();

        call::<Load>(LoadArgs {
            stored: &stored,
            loaded: &mut loaded,
        })?;

        match loaded.id {
            0 => Err(Error::new(format!("no kernel loaded `{}`", self.path))),
            _ => Ok(loaded),
        }
    }
}
