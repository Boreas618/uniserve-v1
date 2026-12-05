//! A kernel package's `module` and `launch`, responded on a rank: the source a kernel of a
//! package names, found in the generation through the compile cache, and its launch on the rank's
//! stream.
//!
//! A kernel a package registers runs inside its module: its `launch` computes the constants its
//! arguments fix and calls the base's `module` with its source, which names each file of the
//! source by its package and its path in the package's `kernels` directory and holds no text. The
//! generation's kernel sources hold every such file by its digest ([`ops::compute::Sources`]):
//! the module's key is computed from the digests, and under a meta context the call names the key,
//! which a profile run's launch table records and the base compiles while it prepares; under a
//! launching context the module is the one the generation loaded, and a miss is an error.

use compile::{Kind, Value};
use ops::LaunchGrid;
use ops::compute::{Arg, Module, Named, NamedFile};
use registry::Argument;
use serde::Deserialize;
use tensor::Tensor;

/// A source as a package's module encodes it (`hlse::compute::Source`).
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

/// A file of a source as a package's module encodes it (`hlse::compute::File`).
#[derive(Deserialize)]
struct EncodedFile {
    path: String,
    package: String,
    file: String,
}

/// A constant's value as a package's module encodes it (`hlse::compute::Value`).
#[derive(Deserialize)]
enum EncodedValue {
    Integer(i64),
    Float(f64),
    Bool(bool),
    Text(String),
    Type { name: String, aligned: bool },
    List(Vec<i64>),
}

/// The files a package's module named, as the base names them.
fn named_files(files: Vec<EncodedFile>) -> Vec<NamedFile> {
    files
        .into_iter()
        .map(|file| NamedFile {
            path: file.path,
            package: file.package,
            file: file.file,
        })
        .collect()
}

/// The module of the `(source, constants)` message a package's kernel sent, through
/// `ops::compute::module_message` under the context installed on this thread: the context's
/// generation decodes and keys a message the first time it is sent and finds its key by its
/// bytes at every later launch.
///
/// # Errors
///
/// A message that does not decode, or the module's refusal (no device to compile for, a file the
/// generation's kernel sources do not hold, a module the generation did not load).
pub(crate) fn module(message: &[u8]) -> Result<Module, String> {
    ops::compute::module_message(message, decode_module).map_err(|error| error.to_string())
}

/// The source and constants of a `(source, constants)` module message.
fn decode_module(message: &[u8]) -> Result<(Named, Vec<(String, Value)>), String> {
    let (source, constants): (Encoded, Vec<(String, EncodedValue)>) =
        hlse::abi::decode(message).map_err(|error| error.to_string())?;

    let source = match source {
        Encoded::Triton {
            files,
            module,
            kernel,
        } => Named {
            kind: Kind::Triton,
            module,
            kernel: Some(kernel),
            files: named_files(files),
        },
        Encoded::CuteDsl { files, module } => Named {
            kind: Kind::CuteDsl,
            module,
            kernel: None,
            files: named_files(files),
        },
        Encoded::Cuda { files, module } => Named {
            kind: Kind::Nvcc,
            module,
            kernel: None,
            files: named_files(files),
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
    Ok((source, constants))
}

/// Launches `module` over `grid` with `arguments`, each tensor the one `tensor` responds for its
/// handle: a tensor read is the package's, a tensor written is the package's or one the base
/// makes for a handle the package declared.
///
/// # Errors
///
/// An argument of a kind no kernel parameter takes, a tensor that is not on the device, or the
/// launch's refusal.
/// How a package's kernel is issued: launched on the forward's stream, or started beside it
/// (`compute::start`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Issue {
    Launch,
    Start,
}

/// Which ranks a package's kernel meets: its own alone (`compute::launch`, `compute::start`), or
/// the ranks of the axis it is issued as a collective of (`collective::launch`,
/// `collective::start`), where the base issues it as it issues the axis's collectives.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Reach {
    Rank,
    Axis,
}

/// Issues `module` over `grid` with `arguments` as `issue` states, each tensor handle resolved by
/// `tensor` (its handle and whether the kernel writes it). Returns a started launch's value for
/// `ops::compute::finish`, zero for a launch.
///
/// A kernel of [`Reach::Rank`] takes no operand in a symmetric buffer
/// ([`platform::Lease::symmetric`]): the other ranks read and write that memory, so a kernel
/// that takes it meets them and is issued as a collective of their axis, which an eager forward
/// meets them on the host for and a planning walk hands to the module's plan entry without
/// running it ([`ops::collective::issue`]). Issued as a rank's own work, it would run where no
/// other rank meets it and wait on its device for ranks that never arrive. The refusal comes before anything is issued, at the first launch
/// on a device that takes such an operand (a meta operand carries no lease).
pub(crate) fn launch(
    module: &Module,
    grid: [u64; 3],
    arguments: &[Argument],
    (issue, reach): (Issue, Reach),
    tensor: impl FnMut(u32, bool) -> Result<Tensor, String>,
) -> Result<usize, String> {
    let grid = LaunchGrid::new(grid).map_err(|error| error.to_string())?;
    with_arguments(arguments, Some(reach), tensor, |launched| {
        match issue {
            Issue::Launch => ops::compute::launch(module, grid, launched).map(|()| 0),
            Issue::Start => ops::compute::start(module, grid, launched),
        }
        .map_err(|error| error.to_string())
    })
}

/// The bytes of device workspace a launch of the native `module` over `arguments` takes, which
/// the module's plan entry states for the call's shape (`compute::plan`), each tensor handle
/// resolved by `tensor` as [`launch`] resolves it. Runs nothing on the device.
pub(crate) fn plan(
    module: &Module,
    arguments: &[Argument],
    tensor: impl FnMut(u32, bool) -> Result<Tensor, String>,
) -> Result<u64, String> {
    // A plan meets no rank, so it takes a symmetric buffer as readily as the collective launch
    // it precedes does.
    with_arguments(arguments, None, tensor, |launched| {
        ops::compute::workspace(module, launched).map_err(|error| error.to_string())
    })
}

/// Runs `body` over `arguments` as a launch takes them, each tensor handle resolved by `tensor`
/// (its handle and whether the kernel writes it). A launch of `Some(Reach::Rank)` is refused an
/// operand in a symmetric buffer, as [`launch`] states.
fn with_arguments<T>(
    arguments: &[Argument],
    reach: Option<Reach>,
    mut tensor: impl FnMut(u32, bool) -> Result<Tensor, String>,
    body: impl FnOnce(&mut [Arg<'_>]) -> Result<T, String>,
) -> Result<T, String> {
    let mut operands = Vec::with_capacity(arguments.len());
    for argument in arguments {
        operands.push(match argument {
            Argument::Read(handle) => Some(ops::operand(&tensor(*handle, false)?)),
            Argument::Write(handle) | Argument::Clobber(handle) => {
                Some(ops::operand(&tensor(*handle, true)?))
            }
            _ => None,
        });
    }
    let operands = operands
        .into_iter()
        .map(|operand| operand.transpose().map_err(|error| error.to_string()))
        .collect::<Result<Vec<_>, String>>()?;
    if reach == Some(Reach::Rank)
        && let Some(position) = operands.iter().position(|operand| {
            operand
                .as_ref()
                .and_then(|operand| operand.lease())
                .is_some_and(platform::Lease::symmetric)
        })
    {
        return Err(format!(
            "argument {position} lies in a symmetric buffer, which the axis's other ranks read \
             and write: a kernel that takes one meets them, and is issued as a collective of the \
             axis (`collective::launch`, `collective::start`), not as the rank's own work \
             (`compute::launch`, `compute::start`)"
        ));
    }

    let mut launched = Vec::with_capacity(arguments.len());
    for (argument, operand) in arguments.iter().zip(&operands) {
        launched.push(match (argument, operand) {
            (Argument::Read(_), Some(operand)) => Arg::Read(operand),
            (Argument::Write(_) | Argument::Clobber(_), Some(operand)) => Arg::Write(operand),
            // A floating value converts to the parameter's floating type when the launch packs it.
            (Argument::Float(value), _) => Arg::F64(*value),
            // An integer is packed by its value, which the parameter's range must hold: a `u64`
            // and an `i64` are both integers of the launch, so the one that holds it carries it.
            (Argument::Integer(value), _) => match (i64::try_from(*value), u64::try_from(*value)) {
                (Ok(value), _) => Arg::I64(value),
                (_, Ok(value)) => Arg::U64(value),
                _ => return Err(format!("the integer {value} fits no launch parameter")),
            },
            (other, _) => return Err(format!("a launch takes no argument {other:?}")),
        });
    }
    body(&mut launched)
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use compile::{Build, File, Key, Source, Value};
    use ops::compute::Sources;
    use ops::{Context, Generation};

    /// A package's kernel names its file and the base keys the module by the file's digest in
    /// the generation's kernel sources: the key is the one of the file's text, and what it stands
    /// for is that text.
    #[test]
    fn a_named_source_is_keyed_by_the_digest_of_the_file_it_names() {
        const TEXT: &str = "@triton.jit\ndef add_kernel(x_ptr, BLOCK: tl.constexpr): pass\n";
        const FILES: &[File] = &[File {
            path: "dyn_add.py",
            text: TEXT,
        }];
        let build = Build::new("test-tc", "sm_100a", "NVIDIA GB200");
        let expected = Key::new(
            &Source::Triton {
                files: FILES,
                module: "dyn_add",
                kernel: "add_kernel",
            },
            &[("x_ptr", Value::aligned("*bf16")), ("BLOCK", 64_i64.into())],
            &build,
        )
        .unwrap();

        let sources = Sources::of([("kernels", "element/dyn_add.py", TEXT)]);
        let context = Context::meta(None);
        context.set_kernels(Arc::new(
            Generation::new(1)
                .with_build(Arc::new(build))
                .with_sources(Arc::new(sources)),
        ));
        let _guard = context.enter();

        const NAMED: &[hlse::compute::File] = &[hlse::compute::File {
            path: "dyn_add.py",
            package: "kernels",
            file: "element/dyn_add.py",
        }];
        let payload = hlse::abi::encode(&(
            hlse::compute::Source::Triton {
                files: NAMED,
                module: "dyn_add",
                kernel: "add_kernel",
            },
            vec![
                (
                    "x_ptr",
                    hlse::compute::Value::Type {
                        name: "*bf16",
                        aligned: true,
                    },
                ),
                ("BLOCK", hlse::compute::Value::Integer(64)),
            ],
        ))
        .unwrap();

        let module = super::module(&payload).unwrap();
        assert_eq!(module.key(), &expected);
        let remembered = ops::compute::request(&expected).unwrap();
        assert_eq!(remembered.source.module(), "dyn_add");
        assert_eq!(remembered.source.files()[0].text, TEXT);
    }
}
