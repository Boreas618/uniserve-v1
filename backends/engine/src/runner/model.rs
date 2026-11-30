//! Model context views and the loaded model wrapper.

use std::sync::Arc;

pub use crate::sampling::{Sampling, Scores};

/// A loaded model served by execution (`crate::package::PackageModel`).
#[derive(Clone)]
pub struct Model(Arc<crate::package::PackageModel>);

impl Model {
    /// Wraps a loaded model package.
    pub(crate) fn from_text(model: Arc<crate::package::PackageModel>) -> Self {
        Self(model)
    }

    /// The underlying model package.
    pub(crate) fn text(&self) -> Option<&Arc<crate::package::PackageModel>> {
        Some(&self.0)
    }
}
