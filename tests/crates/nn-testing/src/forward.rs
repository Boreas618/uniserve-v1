//! Forwards on the meta device: their inputs and their recordings.
//!
//! A forward over meta tensors under a meta context launches nothing: it checks every operand,
//! records the operator and the kernel key each launch would run, and counts what its allocator
//! hands out. A recording is therefore what a deployment sizes a stage by, and a test asserts
//! on it without a device.

use std::borrow::Cow;

use ops::Split;
use weights::{DType, Shape, Tensor};

/// One launch of a recorded forward: its operator and its kernel key.
pub type Launch = (Cow<'static, str>, String);

/// What a forward recorded under a meta context stated.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Recording {
    /// The launches, in launch order.
    pub launches: Vec<Launch>,
    /// The compilation of each launch, in launch order: the kernel's path and the keys of the
    /// modules its call reached, two launches stating one text exactly when they run the same
    /// kernel compiled alike.
    pub compilations: Vec<Launch>,
    /// The peak of the context's allocator, in bytes: the activations the forward needs.
    pub peak: u64,
    /// The peak of the host values the forward moved to the device, in bytes.
    pub host_bytes: u64,
}

/// A meta tensor of `shape` elements of `dtype` at an address of its own (`ops::meta_tensor`):
/// an input of a profile run, which takes no block of the context's allocator.
pub fn meta(shape: impl Into<Shape>, dtype: DType) -> Tensor {
    let shape = shape.into();

    ops::meta_tensor(shape.clone(), dtype)
        .unwrap_or_else(|error| panic!("a meta input of {shape:?} {dtype:?}: {error}"))
}

/// Runs `forward` under a new meta context that records its launches, and returns what it
/// returned with the context's [`Recording`].
///
/// `axes` states this rank's place on each collective axis of the forward, in the order the
/// forward addresses them (a group's single axis, or a denoiser's axes); a whole split stands for
/// an axis the forward does not partition, and a forward of no partitioned axis is recorded with
/// none.
pub fn record<T, E>(
    axes: &[Split],
    forward: impl FnOnce() -> std::result::Result<T, E>,
) -> (std::result::Result<T, E>, Recording) {
    install_kernels();
    let _scope = ops::current_scope().is_none().then(|| meta_scope().enter());
    let context = ops::Context::meta(None);

    if axes.iter().any(|axis| *axis != Split::WHOLE) {
        // A meta context issues no collective, so each axis states its place alone: `ranks`
        // zero for an axis the forward does not partition.
        let places = axes
            .iter()
            .map(|axis| {
                if *axis == Split::WHOLE {
                    ops::Member::new(None, 0, 0)
                } else {
                    ops::Member::new(None, u64::from(axis.rank()), u64::from(axis.size()))
                }
            })
            .collect();
        context
            .set_axes(places)
            .unwrap_or_else(|error| panic!("the axes {axes:?} of a meta context: {error}"));
    }
    context.record_launches();

    let output = {
        let _guard = context.enter();
        let _packages = ops::packages::enter(std::sync::Arc::new(MetaPackages));
        forward()
    };
    let table = context.take_launches();
    let launches = table
        .iter()
        .map(|(operator, key, ..)| (operator.clone(), kernel(key.clone())))
        .collect();
    let compilations = table
        .iter()
        .map(|(operator, key, ..)| (operator.clone(), compilation(key)))
        .collect();

    let recording = Recording {
        launches,
        compilations,
        peak: context.peak(),
        host_bytes: context.input_peak(),
    };
    (output, recording)
}

/// Minimal `ops::Packages` double for meta-device forward recordings in weight/model tests.
struct MetaPackages;

impl ops::Packages for MetaPackages {
    fn launch(
        &self,
        key: &str,
        _arguments: &[ops::Argument<'_>],
        _extents: Option<&dyn ops::Extents>,
    ) -> ops::Result<String> {
        Ok(key.split('/').next().unwrap_or(key).to_owned())
    }
}

/// Process-local meta [`ops::SourceScope`] used by [`record`] when the caller did not enter a
/// scope of its own.
fn meta_scope() -> &'static ops::SourceScope {
    static SCOPE: std::sync::OnceLock<ops::SourceScope> = std::sync::OnceLock::new();
    SCOPE.get_or_init(|| {
        ops::SourceScope::with_build_and_sources(
            Some(std::sync::Arc::new(builder::Build::new(
                "meta", "meta", "meta",
            ))),
            None,
        )
    })
}

/// Sets the meta device build on the calling thread's active [`ops::SourceScope`] when none is
/// set: what a meta forward's calls key modules by.
pub fn install_kernels() {
    if let Some(scope) = ops::current_scope()
        && !scope.has_build()
    {
        scope.set_build(std::sync::Arc::new(builder::Build::new(
            "meta", "meta", "meta",
        )));
    }
}

/// What a launch table's entry states of a call: the kernel key of an operator's call, and, for a call the registry's kernels compute, the path its kernel is registered at
/// (`ops::call`'s entry is that path, the kernel's identity and its modules' keys).
fn kernel(entry: String) -> String {
    match entry.split_once(' ') {
        Some((path, _)) => path.to_owned(),
        None => entry,
    }
}

/// What a launch table's entry states of a call's compilation: its kernel's path and the keys of
/// the modules it reached, its kernel's identity left out.
fn compilation(entry: &str) -> String {
    let mut words = entry.split(' ');
    let path = words.next().unwrap_or_default();
    std::iter::once(path)
        .chain(words.skip(1))
        .collect::<Vec<_>>()
        .join(" ")
}
