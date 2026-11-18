//! The checkpoint a model is opened from.

use serde::de::DeserializeOwned;

use crate::mesh::{DeviceMesh, Parallel};
use crate::ops::{Load, LoadArgs, call};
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
            self,
            "config.json",
        )?)?)
    }

    /// The checkpoint's weights, read lazily by name.
    pub fn weights(&self) -> Weights<'_> {
        Weights {
            checkpoint: self,
            path: String::new(),
        }
    }
}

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

    /// The module path of this position, which names a layer's spans.
    pub fn path(&self) -> &str {
        &self.path
    }

    /// The tensor at this position, as this rank computes with it: whole, or its shard under
    /// `parallel`. The base reads the shard from the checkpoint, and the `load` operator
    /// brings it onto the device, so a package that registers a `load` kernel decides its
    /// representation there. The loaded tensor lives in shared blocks and is read-only.
    ///
    /// # Errors
    ///
    /// No tensor of this name, or a kernel that loads nothing.
    pub fn tensor(&self, parallel: Parallel) -> Result<Tensor> {
        let mesh = match parallel {
            Parallel::None => DeviceMesh {
                tensor: crate::mesh::Split::WHOLE,
                pipeline: crate::mesh::Split::WHOLE,
                sequence: crate::mesh::Split::WHOLE,
                experts: crate::mesh::Split::WHOLE,
            },
            Parallel::Column(split) | Parallel::Row(split) => DeviceMesh {
                tensor: split,
                pipeline: crate::mesh::Split::WHOLE,
                sequence: crate::mesh::Split::WHOLE,
                experts: crate::mesh::Split::WHOLE,
            },
        };

        let stored = base::checkpoint_tensor(self.checkpoint, &self.path, &mesh)?;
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
