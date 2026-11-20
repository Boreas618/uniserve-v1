//! A kernel package's `module` and `launch`, responded on a rank: the source a kernel of the
//! deployment's module compiles, found in the generation through the compile cache, and its
//! launch on the rank's stream (`specs/design.md` §4.6, §7).
//!
//! A kernel the deployment's module registers runs inside the module: its `launch` computes the
//! constants its arguments fix and calls the base's `module` with its source, which compiles
//! nothing here. Under a meta context the call names the module's key, which a profile run's
//! launch table records and the base compiles while it prepares; under a launching context the
//! module is the one the generation loaded, and a miss is an error. Decoded sources and constants
//! are passed as owned values directly to `ops::compute::module` without leaking `'static` memory.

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
    List(Vec<i64>),
}

/// Converts decoded package files into owned [`compile::File`] entries.
fn decode_files(files: Vec<EncodedFile>) -> Vec<File<String>> {
    files
        .into_iter()
        .map(|file| File {
            path: file.path,
            text: file.text,
        })
        .collect()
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

    let source: Source<String, Vec<File<String>>> = match source {
        Encoded::Triton {
            files,
            module,
            kernel,
        } => Source::Triton {
            files: decode_files(files),
            module,
            kernel,
        },
        Encoded::CuteDsl { files, module } => Source::CuteDsl {
            files: decode_files(files),
            module,
        },
        Encoded::Cuda { files, module } => Source::Cuda {
            files: decode_files(files),
            module,
        },
    };
    let constants: Vec<(String, Value)> = constants
        .into_iter()
        .map(|(name, value)| {
            let value = match value {
                EncodedValue::Integer(value) => Value::Integer(value),
                EncodedValue::Float(value) => Value::Float(value),
                EncodedValue::Bool(value) => Value::Bool(value),
                EncodedValue::Text(text) => Value::from(text),
                EncodedValue::List(values) => Value::List(values),
                EncodedValue::Type { name, aligned } => Value::Type {
                    name: name.into(),
                    aligned,
                },
            };
            (name, value)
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
            (Argument::Integer(value), _) => Arg::U64(*value),
            (other, _) => return Err(format!("a launch takes no argument {other:?}")),
        });
    }

    let grid = LaunchGrid::new(grid).map_err(|error| error.to_string())?;
    ops::compute::launch(module, grid, &mut launched).map_err(|error| error.to_string())
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use compile::{Build, File, Key, Source, Value};
    use ops::{Context, Generation};

    #[test]
    fn decoded_dynamic_source_matches_static_key_without_leaking() {
        const FILES: &[File] = &[File {
            path: "dyn_add.py",
            text: "@triton.jit\ndef add_kernel(x_ptr, BLOCK: tl.constexpr): pass\n",
        }];
        const STATIC_SOURCE: Source = Source::Triton {
            files: FILES,
            module: "dyn_add",
            kernel: "add_kernel",
        };
        const WIRE_FILES: &[uniserve::compute::File] = &[uniserve::compute::File {
            path: "dyn_add.py",
            text: "@triton.jit\ndef add_kernel(x_ptr, BLOCK: tl.constexpr): pass\n",
        }];
        let build = Build {
            toolchain: "test-tc".to_owned(),
            target: "sm_100a".to_owned(),
            device: "NVIDIA GB200".to_owned(),
        };
        let expected = Key::new(
            &STATIC_SOURCE,
            &[("x_ptr", Value::aligned("*bf16")), ("BLOCK", 64_i64.into())],
            &build,
        )
        .unwrap();

        let context = Context::meta(None);
        context.set_kernels(Arc::new(Generation::new(1).with_build(Arc::new(build))));
        let _guard = context.enter();

        let payload = uniserve::abi::encode(&(
            uniserve::compute::Source::Triton {
                files: WIRE_FILES,
                module: "dyn_add",
                kernel: "add_kernel",
            },
            vec![
                (
                    "x_ptr",
                    uniserve::compute::Value::Type {
                        name: "*bf16",
                        aligned: true,
                    },
                ),
                ("BLOCK", uniserve::compute::Value::Integer(64)),
            ],
        ))
        .unwrap();

        let module = super::module(&payload).unwrap();
        assert_eq!(module.key(), &expected);
        let remembered = ops::compute::request(&expected).unwrap();
        assert_eq!(remembered.source.module(), "dyn_add");
        assert_eq!(remembered.source.kernel(), Some("add_kernel"));
    }
}
