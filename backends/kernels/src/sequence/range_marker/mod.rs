//! The range markers' device code: a stamp of the device's timer at a module's entry and exit,
//! and a read of the same clock for a calibration (`range_marker.cu`).
//!
//! The engine's profiler launches these modules itself, around the launches of a captured
//! forward, so they are no call of an operator a forward's launch table names: what this package
//! states is their source and the constants each module is compiled with, which the engine
//! compiles through the cache at its start.

use ops::compute::{Constant, File, Source};

/// The range markers' CUDA source: `build.py` compiles the kernel the constant `function` names
/// into a cubin.
pub const SOURCE: Source = Source::Cuda {
    files: &[
        File {
            path: "build.py",
            text: include_str!("build.py"),
        },
        File {
            path: "range_marker.cu",
            text: include_str!("range_marker.cu"),
        },
    ],
    module: "build",
};

/// The constants of the stamp kernel's module.
pub fn stamp() -> Vec<Constant> {
    vec![("function", "stamp".into())]
}

/// The constants of the clock kernel's module.
pub fn clock() -> Vec<Constant> {
    vec![("function", "clock".into())]
}
