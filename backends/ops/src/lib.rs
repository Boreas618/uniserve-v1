//! The device side of the tensor library: operators, the registry that resolves a call's kernel by
//! its path, the generations of kernels a runner serves, and the CUDA and meta devices the tensor
//! library computes on.

// The derives name `::ops`, which the operator crate's own structures reach as this crate.
extern crate self as ops;

pub mod abi;
pub mod attention;
mod backend;
mod base;
pub mod collective;
pub mod comparison;
pub mod context;
mod dispatch;
mod element;
pub mod fingerprint;
pub mod kernel;
mod linear;
mod media;
pub mod moe;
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
        StagedModule, Value, device, launch, load, load_staged, module, module_named, request,
        stage, target,
    };
    pub use crate::sources::{Sources, Text};
}

pub mod error {
    pub use crate::base::{Error, Result};
}

pub mod generation {
    pub use crate::context::{Generation, has_base, set_base};
}

pub mod operand {
    pub use crate::kernel::Operand;
}

pub mod packages {
    pub use crate::kernel::{Argument, Entered, Listed, Packages, enter};
}

pub mod profiler {
    pub use crate::base::Profiler;
    pub use crate::dispatch::{Range, enter, range};
}

pub mod registry {
    pub use crate::dispatch::{begin_call, call, end_call};
    pub use crate::kernel::{Args, Kernel, Op, PACKAGE, Registry};
}

pub mod tolerance {
    pub use crate::base::{
        Tolerance, VALUE_ENVELOPE, accumulate, gamma, tf32x3, underflow, unit_roundoff,
    };
}

pub use element::{activation, cast, difference, elementwise, fill, reduce};
pub use linear::{dequant, dynamic_scale, fp4, fp8, gemm, mxfp8};
pub use media::{conv, pcm, rgb};
pub use sequence::{commit, copy_strided, index, progress, rows, sampler, values};

pub use backend::{
    GENERIC_OPERATORS, cuda, empty, external, lent, meta, meta_tensor, operand, retained,
};
pub use base::{Allocator, Error, Profiler, Result, Tolerance};
pub use comparison::Comparison;
pub use context::{
    Context, ContextGuard, Generation, Group, Member, StepBarrier, has_base, retarget, set_base,
    set_sources,
};
pub use dispatch::{LOAD_ENTRY, begin_call, call, end_call, graph_break};
pub use fp4::{Nvfp4Gemm, Nvfp4Quantize, ScaleLayout};
pub use kernel::{
    Args, Argument, Arguments, CubinMetadata, Entry, Image, Kernel, LaunchGrid, Listed, LoadCall,
    NativeCall, NativeEntry, NativeMetadata, Op, Operand, PACKAGE, Packages, Registry, Replacement,
};
pub use ops_derive::Args;
