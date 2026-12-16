//! The device side of the tensor library: operators, the dispatch of a call to the package kernel
//! registered at its path, the generations of kernels a runner serves, and the CUDA and meta
//! devices the tensor library computes on.

// The derives name `::ops`, which the operator crate's own structures reach as this crate.
extern crate self as ops;

pub mod abi;
mod backend;
mod base;
pub mod batch;
pub mod collective;
pub mod comparison;
pub mod context;
mod dispatch;
mod element;
pub mod family;
pub mod fingerprint;
pub mod kernel;
mod linear;
mod media;
pub mod microbatch;
pub mod moe;
pub mod offload;
pub mod plan;
pub mod selection;
mod sequence;
mod sources;
mod tls_stack;

pub mod allocator {
    pub use crate::base::{ALIGNMENT, Allocator};
}

pub mod compute {
    pub(crate) use crate::dispatch::module_named;
    pub use crate::dispatch::{
        Arg, Module, StagedModule, device, finish, launch, load, load_staged, loads_modules,
        module_message, request, stage, start, state, workspace,
    };
    pub use crate::sources::{
        ImageLookup, KernelCatalog, KernelHandle, Sources, StagedArtifact, Text, catalog, pin_keys,
    };
}

pub mod packages {
    pub use crate::kernel::{Argument, Entered, Listed, Packages, enter};
}

pub mod profiler {
    pub use crate::base::Profiler;
    pub use crate::dispatch::{Range, enter};
}

pub use element::{arange, cast, difference, fill, reduce};
pub use linear::gemm;
pub use media::conv;
pub use sequence::{copy_strided, index, progress, rows, sampler, values};

pub use backend::{
    cuda, empty, external, external_strided, lent, meta, meta_at, meta_strided_at, meta_tensor,
    operand, retained, unread,
};
pub use base::{Allocator, CommunicatorGuard, Error, Profiler, Result};
pub use batch::{ContentBatch, ExpertExchange, ForwardBatch, NO_PAGE, NO_SLOT, spans};
pub use comparison::{Compared, Comparison};
pub use context::{
    Context, ContextGuard, Generation, Group, InputCopy, LaunchKey, LaunchRecord, Member,
    ScopeGuard, SourceScope, capture, clone_templates, current_scope, instantiate, retarget,
};
pub use dispatch::{LOAD_ENTRY, begin_call, call, end_call, recording};
pub use kernel::{
    Args, Argument, Arguments, CubinMetadata, Entry, Extents, Image, LaunchGrid, Listed, LoadCall,
    NativeCall, NativeEntry, NativeMetadata, Op, Operand, PACKAGE, Packages, Replacement, Span,
    Written,
};
pub use ops_derive::Args;
