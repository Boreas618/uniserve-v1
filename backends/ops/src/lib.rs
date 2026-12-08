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

pub mod allocator {
    pub use crate::base::{ALIGNMENT, Allocator};
}

pub mod breaks {
    pub use crate::base::{BREAK, HostWork};
    pub use crate::dispatch::graph_break;
}

pub mod compute {
    pub use crate::dispatch::{
        Arg, Constant, File, LAUNCH_ENTRY, LOAD_ENTRY, Module, Named, NamedFile, Source,
        StagedModule, Value, device, finish, launch, load, load_staged, loads_modules, module,
        module_message, module_named, request, stage, start, target, workspace,
    };
    pub use crate::sources::{Sources, Text};
}

pub mod packages {
    pub use crate::kernel::{Argument, Entered, Listed, Packages, enter};
}

pub mod profiler {
    pub use crate::base::Profiler;
    pub use crate::dispatch::{Range, enter, range};
}

pub use element::{arange, cast, difference, elementwise, fill, reduce};
pub use linear::gemm;
pub use media::conv;
pub use sequence::{copy_strided, index, progress, rows, sampler, values};

pub use backend::{
    GENERIC_OPERATORS, cuda, empty, external, external_strided, lent, meta, meta_at,
    meta_strided_at, meta_tensor, operand, retained, unread,
};
pub use base::{Allocator, Error, Profiler, Result};
pub use batch::{ContentBatch, ExpertExchange, ForwardBatch, NO_PAGE, NO_SLOT, spans};
pub use collective::Split;
pub use comparison::{Compared, Comparison};
pub use context::{
    Context, ContextGuard, Generation, Group, InputCopy, Member, ScopeGuard, SourceScope,
    StepBarrier, clone_templates, current_scope, retarget,
};
pub use dispatch::{begin_call, call, end_call, recording};
pub use kernel::{
    Args, Argument, Arguments, CubinMetadata, Entry, Extents, Image, LaunchGrid, Listed, LoadCall,
    NativeCall, NativeEntry, NativeMetadata, Op, Operand, PACKAGE, Packages, Replacement, Span,
};
pub use ops_derive::Args;
