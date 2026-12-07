//! CPU-backed retained weight store for host tests of checkpoint loading and model opening.

use std::cell::RefCell;
use std::collections::HashMap;

use weights::{Device, Result, RetainedWeights, Shape, Tensor, WeightKey};

/// Retained storage on the CPU device: every published weight is a CPU tensor holding its bytes.
#[derive(Default)]
pub struct CpuWeights {
    held: RefCell<HashMap<WeightKey, Tensor>>,
}

impl CpuWeights {
    /// A store that holds nothing yet.
    pub fn new() -> Self {
        Self::default()
    }

    /// The keys of the weights published so far, in no particular order.
    pub fn keys(&self) -> Vec<WeightKey> {
        self.held.borrow().keys().cloned().collect()
    }
}

impl RetainedWeights for CpuWeights {
    fn retained(&self, key: &WeightKey, shape: &Shape) -> Result<Option<Tensor>> {
        match self.held.borrow().get(key) {
            Some(tensor) => Ok(Some(tensor.reshape(shape.clone())?)),
            None => Ok(None),
        }
    }

    fn publish(&self, key: &WeightKey, shape: &Shape, bytes: &[u8]) -> Result<Tensor> {
        let tensor = Tensor::from_raw_buffer(bytes, key.dtype, shape.dims(), &Device::Cpu)?;

        self.held.borrow_mut().insert(key.clone(), tensor.clone());
        Ok(tensor)
    }

    fn writable(&self, key: &WeightKey, shape: &Shape) -> Result<Tensor> {
        // A writable table is one load's own: it is never returned for a later key.
        Ok(Tensor::zeros(shape.dims(), key.dtype, &Device::Cpu)?)
    }
}
