//! A kernel package's `module` and `launch`, responded on a rank: the source a kernel of the
//! deployment's module compiles, found in the generation through the compile cache, and its
//! launch on the rank's stream (`specs/design.md` §4.6, §7).
//!
//! A kernel the deployment's module registers runs inside the module: its `launch` computes the
//! constants its arguments fix and calls the base's `module` with its source, which compiles
//! nothing here. Under a meta context the call names the module's key, which a profile run's
//! launch table records and the base compiles while it prepares; under a launching context the
//! module is the one the generation loaded, and a miss is an error. The source's text lives in
//! the module's memory, so the base keeps one copy of each distinct text for the process
//! ([`interned`]), as the built-in package's sources are compiled into the executable.

use std::collections::{HashMap, HashSet};
use std::sync::{LazyLock, Mutex, PoisonError};

use compile::{File, Source, Value};
use ops::LaunchGrid;
use ops::compute::{Arg, Module};
use registry::Argument;
use serde::Deserialize;
use tensor::Tensor;

/// A source as a package's module encodes it (`uniserve::compute::Source`).
#[derive(Deserialize)]
enum Encoded {
    Triton {
        files: Vec<EncodedFile>,
        module: String,
        kernel: String,
    },
    CuteDsl {
        files: Vec<EncodedFile>,
        module: String,
    },
    Cuda {
        files: Vec<EncodedFile>,
        module: String,
    },
}

#[derive(Deserialize)]
struct EncodedFile {
    path: String,
    text: String,
}

/// A constant's value as a package's module encodes it (`uniserve::compute::Value`).
#[derive(Deserialize)]
enum EncodedValue {
    Integer(i64),
    Float(f64),
    Bool(bool),
    Text(String),
    Type { name: String, aligned: bool },
}

/// The process's one copy of `text`: a source's text, a module's or a constant's name.
fn interned(text: String) -> &'static str {
    static TEXTS: LazyLock<Mutex<HashSet<&'static str>>> = LazyLock::new(Mutex::default);

    let mut texts = TEXTS.lock().unwrap_or_else(PoisonError::into_inner);
    if let Some(held) = texts.get(text.as_str()) {
        return held;
    }
    let held: &'static str = Box::leak(text.into_boxed_str());
    texts.insert(held);
    held
}

/// A source's files by their paths and texts: what identifies them.
type Identity = Vec<(&'static str, &'static str)>;

/// The process's one copy of a source's files.
fn interned_files(files: Vec<EncodedFile>) -> &'static [File] {
    static FILES: LazyLock<Mutex<HashMap<Identity, &'static [File]>>> =
        LazyLock::new(Mutex::default);

    let files: Vec<File> = files
        .into_iter()
        .map(|file| File {
            path: interned(file.path),
            text: interned(file.text),
        })
        .collect();
    let identity: Identity = files.iter().map(|file| (file.path, file.text)).collect();

    let mut held = FILES.lock().unwrap_or_else(PoisonError::into_inner);
    held.entry(identity)
        .or_insert_with(|| Box::leak(files.into_boxed_slice()))
}

/// The module of the `(source, constants)` message a package's kernel sent, through
/// `ops::compute::module` under the context installed on this thread.
///
/// # Errors
///
/// A message that does not decode, or the module's refusal (no device to compile for, a module
/// the generation did not load).
pub(crate) fn module(message: &[u8]) -> Result<Module, String> {
    let (source, constants): (Encoded, Vec<(String, EncodedValue)>) =
        uniserve::abi::decode(message).map_err(|error| error.to_string())?;

    let source = match source {
        Encoded::Triton {
            files,
            module,
            kernel,
        } => Source::Triton {
            files: interned_files(files),
            module: interned(module),
            kernel: interned(kernel),
        },
        Encoded::CuteDsl { files, module } => Source::CuteDsl {
            files: interned_files(files),
            module: interned(module),
        },
        Encoded::Cuda { files, module } => Source::Cuda {
            files: interned_files(files),
            module: interned(module),
        },
    };
    let constants: Vec<(&'static str, Value)> = constants
        .into_iter()
        .map(|(name, value)| {
            let value = match value {
                EncodedValue::Integer(value) => Value::Integer(value),
                EncodedValue::Float(value) => Value::Float(value),
                EncodedValue::Bool(value) => Value::Bool(value),
                EncodedValue::Text(text) => Value::from(text),
                EncodedValue::Type { name, aligned } => Value::Type {
                    name: name.into(),
                    aligned,
                },
            };
            (interned(name), value)
        })
        .collect();

    ops::compute::module(&source, &constants).map_err(|error| error.to_string())
}

/// Launches `module` over `grid` with `arguments`, each tensor the one `tensor` responds for its
/// handle: a tensor read is the package's, a tensor written is the package's or one the base
/// makes for a handle the package declared.
///
/// # Errors
///
/// An argument of a kind no kernel parameter takes, a tensor that is not on the device, or the
/// launch's refusal.
pub(crate) fn launch(
    module: &Module,
    grid: [u64; 3],
    arguments: &[Argument],
    mut tensor: impl FnMut(u32, bool) -> Result<Tensor, String>,
) -> Result<(), String> {
    let mut operands = Vec::with_capacity(arguments.len());
    for argument in arguments {
        operands.push(match argument {
            Argument::Read(handle) => Some(ops::operand(&tensor(*handle, false)?)),
            Argument::Write(handle) => Some(ops::operand(&tensor(*handle, true)?)),
            _ => None,
        });
    }
    let operands = operands
        .into_iter()
        .map(|operand| operand.transpose().map_err(|error| error.to_string()))
        .collect::<Result<Vec<_>, String>>()?;

    let mut launched = Vec::with_capacity(arguments.len());
    for (argument, operand) in arguments.iter().zip(&operands) {
        launched.push(match (argument, operand) {
            (Argument::Read(_), Some(operand)) => Arg::Read(operand),
            (Argument::Write(_), Some(operand)) => Arg::Write(operand),
            (Argument::Float(value), _) => Arg::F32(*value),
            (Argument::Integer(value), _) => Arg::I64(*value as i64),
            (other, _) => return Err(format!("a launch takes no argument {other:?}")),
        });
    }

    let grid = LaunchGrid::new(grid).map_err(|error| error.to_string())?;
    ops::compute::launch(module, grid, &mut launched).map_err(|error| error.to_string())
}
