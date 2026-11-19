//! The host functions: what the embedder responds ([`Host`]) and how a module's calls of
//! `uniserve.*` reach it.

use scheduling::program::{IMPORTS, Level, PANIC, name};
use wasmtime::{Caller, Extern, Linker};

use crate::Error;
use crate::instance::{Context, Fault};

/// The embedder of a program: what responses `uniserve.log`, which every program may call.
///
/// The host calls it on the thread that calls the program, during the call.
pub trait Host: Send + 'static {
    /// A record the program wrote with the `log` crate; the embedder writes it to its `events`
    /// table as a `log` record of the program.
    fn log(&mut self, level: Level, text: &str);
}

/// Links `uniserve.log`.
pub(crate) fn log<H: Host>(linker: &mut Linker<Context<H>>) -> Result<(), Error> {
    linker
        .func_wrap(
            IMPORTS,
            name::LOG,
            |mut caller: Caller<'_, Context<H>>, level: u32, ptr: u32, len: u32| {
                let text = read(&mut caller, ptr, len)?;
                let text = String::from_utf8_lossy(&text);

                // A panic's text is the reason the trap that follows ends the instance.
                if level == PANIC {
                    caller.data_mut().panic = Some(text.into_owned());
                    return Ok(());
                }

                let level = Level::from_wire(level)
                    .ok_or_else(|| Fault::error(format!("{level} is not a log level")))?;
                caller.data_mut().host.log(level, &text);
                Ok(())
            },
        )
        .map_err(link)?;
    Ok(())
}

fn link(error: wasmtime::Error) -> Error {
    Error::Load(format!("cannot link the host functions: {error}"))
}

/// The module's memory, a fault when it exports none.
fn memory<H>(caller: &mut Caller<'_, Context<H>>) -> wasmtime::Result<wasmtime::Memory> {
    caller
        .get_export(name::MEMORY)
        .and_then(Extern::into_memory)
        .ok_or_else(|| Fault::error("the module exports no memory"))
}

/// The `len` bytes at `ptr` of the module's memory, a fault when they lie outside it.
pub(crate) fn read<H>(
    caller: &mut Caller<'_, Context<H>>,
    ptr: u32,
    len: u32,
) -> wasmtime::Result<Vec<u8>> {
    let memory = memory(caller)?;
    let mut bytes = vec![0; len as usize];
    memory
        .read(&*caller, ptr as usize, &mut bytes)
        .map_err(|_| Fault::error(format!("the message {ptr}+{len} lies outside the memory")))?;
    Ok(bytes)
}
