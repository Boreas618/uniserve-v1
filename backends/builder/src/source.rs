//! What a kernel package hands `module`: a source in its toolchain's language and the constants
//! it is compiled with.
//!
//! A source is static data of its package: the text of its files, compiled into the package with
//! `include_str!`, and the names its toolchain enters it by. Each kind of [`Source`] is one
//! compiler of the compile environment (`python/src/hlse_compile`): Triton, the CuTe DSL and
//! nvcc. The constants are what the package's `launch` computed from its arguments, such as the
//! element type and the tile of a row; everything a compilation bakes in is a constant, and
//! nothing about one launch is.

use std::borrow::Cow;
use std::fmt;

use serde::Serialize;

/// One file of a source, written into the compile job's workspace at `path`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct File<S = &'static str> {
    /// The file's path relative to the workspace, as the source's modules name it.
    pub path: S,
    /// The file's text.
    pub text: S,
}

impl<S: Clone + Into<Cow<'static, str>>> File<S> {
    /// Clones this file into an owned representation backed by `Cow<'static, str>`.
    pub(crate) fn to_owned_file(&self) -> File<Cow<'static, str>> {
        File {
            path: self.path.clone().into(),
            text: self.text.clone().into(),
        }
    }
}

/// The source of a kernel, in the language of its toolchain.
///
/// Built-in kernel packages use the default borrowed `'static` representation so their sources
/// remain `const` and `Copy`. Dynamic package sources instantiate `Source` with owned strings and
/// vectors without leaking memory.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Source<S = &'static str, F = &'static [File<S>]> {
    /// A Triton program: the `@triton.jit` function `kernel` of the Python module `module`
    /// among `files`. Its constants state each argument's launch type ([`Value::Type`]), each
    /// compile-time parameter's value and `triton.compile`'s options by their own names.
    Triton { files: F, module: S, kernel: S },
    /// A CuTe DSL program: the build module `module` among `files`, whose `spec(request)` states
    /// the compilation of the constants it is passed.
    CuteDsl { files: F, module: S },
    /// CUDA C++ compiled by nvcc: the build module `module` among `files`, whose
    /// `compile(request)` compiles the units it chooses for the constants it is passed into a
    /// cubin or a native library.
    Cuda { files: F, module: S },
}

/// An owned kernel source suitable for storage in [`crate::Request`] without leaking `'static`
/// memory.
pub type OwnedSource = Source<Cow<'static, str>, Vec<File<Cow<'static, str>>>>;

impl<S, F> Source<S, F> {
    /// The toolchain that compiles this source.
    pub const fn kind(&self) -> Kind {
        match self {
            Self::Triton { .. } => Kind::Triton,
            Self::CuteDsl { .. } => Kind::CuteDsl,
            Self::Cuda { .. } => Kind::Nvcc,
        }
    }
}

impl<S: AsRef<str>, F: AsRef<[File<S>]>> Source<S, F> {
    /// The source's files.
    pub fn files(&self) -> &[File<S>] {
        match self {
            Self::Triton { files, .. } | Self::CuteDsl { files, .. } | Self::Cuda { files, .. } => {
                files.as_ref()
            }
        }
    }

    /// The module the compilation imports from the workspace.
    pub fn module(&self) -> &str {
        match self {
            Self::Triton { module, .. }
            | Self::CuteDsl { module, .. }
            | Self::Cuda { module, .. } => module.as_ref(),
        }
    }

    /// The Triton function a Triton program compiles; `None` for another kind.
    pub fn kernel(&self) -> Option<&str> {
        match self {
            Self::Triton { kernel, .. } => Some(kernel.as_ref()),
            Self::CuteDsl { .. } | Self::Cuda { .. } => None,
        }
    }

    /// A name for the source in logs and refusals: its module and, for Triton, its kernel.
    pub fn name(&self) -> String {
        match self.kernel() {
            Some(kernel) => format!("{}.{kernel}", self.module()),
            None => self.module().to_owned(),
        }
    }
}

impl<S: Clone + Into<Cow<'static, str>>, F: AsRef<[File<S>]>> Source<S, F> {
    /// Converts this source into an [`OwnedSource`]: borrowed `'static` strings stay zero-copy
    /// `Cow::Borrowed`, while dynamic strings stay reference-owned without `Box::leak`.
    pub fn to_owned_source(&self) -> OwnedSource {
        match self {
            Self::Triton {
                files,
                module,
                kernel,
            } => Source::Triton {
                files: files.as_ref().iter().map(File::to_owned_file).collect(),
                module: module.clone().into(),
                kernel: kernel.clone().into(),
            },
            Self::CuteDsl { files, module } => Source::CuteDsl {
                files: files.as_ref().iter().map(File::to_owned_file).collect(),
                module: module.clone().into(),
            },
            Self::Cuda { files, module } => Source::Cuda {
                files: files.as_ref().iter().map(File::to_owned_file).collect(),
                module: module.clone().into(),
            },
        }
    }
}

/// A toolchain of the compile environment: what compiles one kind of [`Source`], and what a
/// compile job of it reserves of the host's memory (`builder_config.peak_memory`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum Kind {
    Triton,
    CuteDsl,
    Nvcc,
}

impl Kind {
    /// The kind as the compile request names it.
    pub const fn name(self) -> &'static str {
        match self {
            Self::Triton => "triton",
            Self::CuteDsl => "cute_dsl",
            Self::Nvcc => "cuda",
        }
    }
}

impl fmt::Display for Kind {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(self.name())
    }
}

/// A value compiled into a kernel.
#[derive(Clone, Debug, PartialEq)]
pub enum Value {
    Integer(i64),
    Float(f64),
    Bool(bool),
    /// A name: an element type as the compile environment spells it (`bf16`), a variant, a
    /// definition's token sequence.
    Text(Cow<'static, str>),
    /// Extents, such as a tile's.
    List(Vec<i64>),
    /// The launch type of a Triton argument as a module's signature spells it (`*bf16`, `i32`,
    /// `fp32`), or a Triton type a compile-time parameter takes (`fp32`). `aligned` states that
    /// the argument is a multiple of sixteen (an address, or an extent), which Triton may assume.
    Type {
        name: Cow<'static, str>,
        aligned: bool,
    },
}

impl Value {
    /// The launch type `name` of an argument Triton may not assume aligned.
    pub fn of(name: impl Into<Cow<'static, str>>) -> Self {
        Self::Type {
            name: name.into(),
            aligned: false,
        }
    }

    /// The launch type `name` of an argument that is a multiple of sixteen.
    pub fn aligned(name: impl Into<Cow<'static, str>>) -> Self {
        Self::Type {
            name: name.into(),
            aligned: true,
        }
    }
}

impl From<i64> for Value {
    fn from(value: i64) -> Self {
        Self::Integer(value)
    }
}

impl From<u32> for Value {
    fn from(value: u32) -> Self {
        Self::Integer(i64::from(value))
    }
}

impl From<i32> for Value {
    fn from(value: i32) -> Self {
        Self::Integer(i64::from(value))
    }
}

impl From<u64> for Value {
    /// An extent or a count; one beyond `i64::MAX` is no extent a device has.
    fn from(value: u64) -> Self {
        Self::Integer(i64::try_from(value).unwrap_or(i64::MAX))
    }
}

impl From<usize> for Value {
    fn from(value: usize) -> Self {
        Self::from(value as u64)
    }
}

impl From<f32> for Value {
    fn from(value: f32) -> Self {
        Self::Float(f64::from(value))
    }
}

impl From<f64> for Value {
    fn from(value: f64) -> Self {
        Self::Float(value)
    }
}

impl From<bool> for Value {
    fn from(value: bool) -> Self {
        Self::Bool(value)
    }
}

impl From<&'static str> for Value {
    fn from(value: &'static str) -> Self {
        Self::Text(Cow::Borrowed(value))
    }
}

impl From<String> for Value {
    fn from(value: String) -> Self {
        Self::Text(Cow::Owned(value))
    }
}

impl Serialize for Value {
    /// The value as the compile request states it: JSON's own number, boolean, string or array,
    /// and a type as `{"type": ..., "aligned": ...}`.
    fn serialize<S: serde::Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        use serde::ser::SerializeMap;

        match self {
            Self::Integer(value) => serializer.serialize_i64(*value),
            Self::Float(value) => serializer.serialize_f64(*value),
            Self::Bool(value) => serializer.serialize_bool(*value),
            Self::Text(value) => serializer.serialize_str(value),
            Self::List(values) => values.serialize(serializer),
            Self::Type { name, aligned } => {
                let mut map = serializer.serialize_map(Some(2))?;
                map.serialize_entry("type", name)?;
                map.serialize_entry("aligned", aligned)?;
                map.end()
            }
        }
    }
}

/// A named value a kernel is compiled with.
pub type Constant = (&'static str, Value);

/// An owned named value stored in [`crate::Request`] without leaking `'static` memory.
pub type OwnedConstant = (Cow<'static, str>, Value);
