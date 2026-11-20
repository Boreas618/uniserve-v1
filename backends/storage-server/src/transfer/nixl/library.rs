//! NIXL's C API library, loaded once per process and never unloaded.
//!
//! Loaded through [`crate::dlopen::open_validated`] with explicit SONAME, ABI layout, symbol, and
//! ELF `DT_SONAME` validation. A missing or incompatible library surfaces as
//! [`Error::NixlLibrary`] on first use, never an abort.

use std::sync::OnceLock;

use crate::dlopen::{LibrarySpec, ValidatedLibrary, open_validated};

use super::capi::{ABI_CHECKS, Api, REQUIRED_SYMBOLS};
use super::{Error, Result};

/// The library's SONAME, as the NIXL package installs it on the loader's default search path.
pub(crate) const LIBRARY: &str = "libnixl_capi.so";

/// Validation contract for `libnixl_capi.so`.
const SPEC: LibrarySpec = LibrarySpec {
    soname: LIBRARY,
    release: super::RELEASE,
    required_symbols: REQUIRED_SYMBOLS,
    abi_checks: ABI_CHECKS,
};

/// The validated library and its entry points, or why it cannot be used, for the process's life.
static LOADED: OnceLock<std::result::Result<(ValidatedLibrary, Api), String>> = OnceLock::new();

/// The entry points, loading and validating the library on first use.
///
/// # Errors
///
/// Fails when the library is not on the loader's default search path, fails SONAME/ABI validation,
/// or lacks an entry point these bindings call; the first failure stands for the process.
pub(crate) fn api() -> Result<&'static Api> {
    let loaded = LOADED.get_or_init(|| {
        // SAFETY: opening a library runs its initializers; NIXL's register its plugin manager
        // and logging and have no other effect on this process.
        let validated = unsafe { open_validated(&SPEC) }?;
        let api = Api::resolve(validated.library())
            .map_err(|missing| format!("it lacks the entry point {missing}"))?;
        Ok((validated, api))
    });
    match loaded {
        Ok((_, api)) => Ok(api),
        Err(reason) => Err(Error::NixlLibrary {
            library: LIBRARY,
            release: super::RELEASE,
            reason: reason.clone(),
        }),
    }
}
