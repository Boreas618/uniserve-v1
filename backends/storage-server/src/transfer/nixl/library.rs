//! NIXL's C API library, loaded once per process and never unloaded.
//!
//! Loaded through [`crate::dlopen::open_validated`] by its soname, checked to be the
//! object of that name. A missing or incompatible library surfaces as
//! [`Error::NixlLibrary`] on first use, never an abort.

use crate::dlopen::CachedLibrary;

use super::capi::Api;
use super::{Error, Result};

/// The library's SONAME, as the NIXL package installs it on the loader's default search path.
pub(crate) const LIBRARY: &str = "libnixl_capi.so";

/// The validated library and its entry points, or why it cannot be used, for the process's life.
static LOADED: CachedLibrary<Api> = CachedLibrary::new();

/// The entry points, loading and validating the library on first use.
///
/// # Errors
///
/// Fails when the library is not on the loader's default search path, is not the object of its
/// soname, or lacks an entry point these bindings call; the first failure stands for the process.
pub(crate) fn api() -> Result<&'static Api> {
    // SAFETY: opening a library runs its initializers; NIXL's register its plugin manager
    // and logging and have no other effect on this process.
    unsafe {
        LOADED.get_or_init(
            LIBRARY,
            super::RELEASE,
            "nixl_capi_create_agent",
            |validated| {
                Api::resolve(validated.library())
                    .map_err(|missing| format!("it lacks the entry point {missing}"))
            },
        )
    }
    .map_err(|reason| Error::NixlLibrary {
        library: LIBRARY,
        release: super::RELEASE,
        reason,
    })
}
