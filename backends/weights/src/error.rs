//! Errors produced while reading checkpoints, fusing adapters, or converting and publishing weights.

use std::path::PathBuf;

/// A failed checkpoint read, adapter fusion, weight conversion, or publication.
#[derive(Debug, thiserror::Error)]
pub enum Error {
    /// A tensor operation was refused: operands of other shapes, element types or devices than
    /// the operation takes.
    #[error(transparent)]
    Tensor(tensor::Error),

    /// The device side refused a call: a meta allocation, host encoding, or retained storage
    /// failure carried from `ops`.
    #[error(transparent)]
    Ops(#[from] ops::Error),

    /// A file could not be read.
    #[error("io: {path}: {source}")]
    Io {
        /// The file.
        path: PathBuf,
        /// The operating system's failure.
        #[source]
        source: std::io::Error,
    },

    /// A checkpoint's index or configuration is not well formed.
    #[error("checkpoint {path}: {problem}")]
    Checkpoint {
        /// The checkpoint's root or the file within it.
        path: PathBuf,
        /// What is wrong with it.
        problem: String,
    },

    /// A tensor a module asked for is not in the checkpoint.
    #[error("the checkpoint has no tensor `{0}`")]
    MissingTensor(String),

    /// What a module asked of a weight and what the checkpoint holds disagree.
    #[error("weight `{tensor}`: {problem}")]
    Weight {
        /// The weight's checkpoint name.
        tensor: String,
        /// The disagreement.
        problem: String,
    },

    /// A loader's policy does not describe the checkpoint it is asked to read.
    ///
    /// A policy (an element type, a quantization) is chosen once for a model; a stage whose
    /// weights are not of that kind would be read as something it is not.
    #[error("loader policy: {problem}")]
    Policy {
        /// What the policy asks for and what the checkpoint holds.
        problem: String,
    },

    /// A capability of the design that this crate does not implement, named precisely.
    #[error("unsupported: {0}")]
    Unsupported(String),
}

impl Error {
    /// A policy that does not describe the checkpoint.
    pub(crate) fn policy(problem: impl Into<String>) -> Self {
        Self::Policy {
            problem: problem.into(),
        }
    }

    /// A disagreement between what was asked of the weight `tensor` and the checkpoint.
    pub(crate) fn weight(tensor: &str, problem: impl Into<String>) -> Self {
        Self::Weight {
            tensor: tensor.to_owned(),
            problem: problem.into(),
        }
    }
}

impl From<tensor::Error> for Error {
    /// The tensor library's failure, with the typed cause recovered when the failure is one the
    /// tensor library carried for this crate or for the device backend.
    fn from(error: tensor::Error) -> Self {
        match error {
            tensor::Error::WithBacktrace { inner, backtrace } => match Self::from(*inner) {
                Self::Tensor(inner) => Self::Tensor(tensor::Error::WithBacktrace {
                    inner: Box::new(inner),
                    backtrace,
                }),
                typed => typed,
            },

            tensor::Error::Backend(source) => match source.downcast::<Self>() {
                Ok(own) => *own,
                Err(source) => match source.downcast::<ops::Error>() {
                    Ok(device) => Self::Ops(*device),
                    Err(source) => Self::Tensor(tensor::Error::Backend(source)),
                },
            },

            other => Self::Tensor(other),
        }
    }
}

impl From<Error> for tensor::Error {
    /// This crate's failure as the tensor library carries it across tensor boundaries.
    fn from(error: Error) -> Self {
        match error {
            Error::Tensor(error) => error,
            Error::Ops(error) => error.into(),
            other => Self::Backend(Box::new(other)),
        }
    }
}

/// A result of this crate.
pub type Result<T> = std::result::Result<T, Error>;

#[cfg(test)]
mod tests {
    use super::Error;

    #[test]
    fn a_failure_carried_by_the_tensor_library_comes_back_as_the_variant_it_was_raised_as() {
        let raised = Error::weight("proj.weight", "wrong shape");
        let carried = tensor::Error::from(raised);
        assert!(matches!(
            Error::from(carried),
            Error::Weight { tensor, .. } if tensor == "proj.weight"
        ));

        let device = ops::Error::NoContext {
            operation: "a launch",
        };
        let carried = tensor::Error::from(Error::from(device));
        assert!(matches!(
            Error::from(carried),
            Error::Ops(ops::Error::NoContext { .. })
        ));
    }

    #[test]
    fn a_tensor_operation_s_own_refusal_stays_the_tensor_library_s() {
        let refused = tensor::Error::RequiresContiguous { op: "all_reduce" };
        assert!(matches!(
            Error::from(refused),
            Error::Tensor(tensor::Error::RequiresContiguous { .. })
        ));
    }
}
