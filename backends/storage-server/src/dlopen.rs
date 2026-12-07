//! Loading of the C libraries the Storage Server binds at run time (`libmooncake_store.so`,
//! `libtransfer_engine.so` and `libnixl_capi.so`).
//!
//! Every such library is opened through [`open_validated`], which:
//!
//! 1. accepts only a bare soname (`lib*.so` or `lib*.so.<version>`, no path separator or control
//!    character), so the library comes from the dynamic loader's default search path;
//! 2. opens it with `RTLD_NOW | RTLD_LOCAL`, so an unresolved transitive dependency fails at
//!    load instead of aborting mid-transfer, and its symbols stay out of the global namespace;
//! 3. resolves one of its entry points and checks that the object defining it, which `dladdr(3)`
//!    names, is the library of that soname: its `DT_SONAME` ([`platform::NativeLibrary::soname`])
//!    or, for an object that states none or that the ELF reader does not understand, its file
//!    name.
//!
//! The caller then resolves every entry point its bindings call, naming the first one the
//! library lacks. The size and alignment of every C type the bindings pass are compile-time
//! assertions beside the bindings' declarations, so a target where they differ does not build.

use std::ffi::{CStr, CString, c_int, c_void};
use std::path::{Path, PathBuf};
use std::sync::OnceLock;

use libloading::os::unix::{Library, RTLD_LOCAL, RTLD_NOW};

/// The Mooncake release whose C APIs (`libmooncake_store.so` and `libtransfer_engine.so`) this
/// crate binds: the release the workspace's `mooncake_store` crate pins.
pub(crate) const MOONCAKE_RELEASE: &str = "0.3.13.post1";

/// A library opened by its soname, with the file the dynamic loader opened for it.
pub(crate) struct ValidatedLibrary {
    library: Library,
    path: Option<PathBuf>,
}

impl ValidatedLibrary {
    /// The `libloading` handle, valid while `self` stays alive.
    pub(crate) fn library(&self) -> &Library {
        &self.library
    }

    /// The file of the loaded object as `dladdr(3)` names it, when it names one.
    pub(crate) fn path(&self) -> Option<&Path> {
        self.path.as_deref()
    }
}

/// Opens the library `soname` of `release` from the loader's default search path with
/// `RTLD_NOW | RTLD_LOCAL`, resolves its entry point `anchor` and checks that the object
/// defining it is the library of that soname.
///
/// # Errors
///
/// A malformed soname, a library the loader cannot open, an `anchor` it does not export, or an
/// object that is not the library of that soname; each message names what failed.
///
/// # Safety
///
/// Opening a shared library runs its ELF constructors; callers must only pass trusted system
/// libraries whose constructors have no unsound side effects on this process.
pub(crate) unsafe fn open_validated(
    soname: &str,
    release: &str,
    anchor: &str,
) -> Result<ValidatedLibrary, String> {
    validate_soname(soname)?;

    // SAFETY: the caller guarantees the shared library's constructors are safe to run.
    let library =
        unsafe { Library::open(Some(soname), RTLD_NOW | RTLD_LOCAL) }.map_err(|error| {
            format!("it is not installed where the loader finds it (release {release}): {error}")
        })?;
    let address = entry_point(&library, anchor)?;
    let path = verify_loaded_dso(address, soname)?;

    Ok(ValidatedLibrary { library, path })
}

/// The address of the entry point `name` of `library`.
///
/// # Errors
///
/// When `library` does not export `name`, or exports it at a null address.
pub(crate) fn entry_point(library: &Library, name: &str) -> Result<*const c_void, String> {
    let c_name =
        CString::new(name).map_err(|_| format!("entry point name {name:?} contains a NUL byte"))?;
    // SAFETY: `library` is live and `c_name` is NUL-terminated; resolving a symbol's address
    // calls no foreign code.
    let symbol = unsafe { library.get::<*const c_void>(c_name.as_bytes_with_nul()) }
        .map_err(|error| format!("it lacks the entry point {name}: {error}"))?;
    let address = *symbol;
    if address.is_null() {
        return Err(format!("the entry point {name} resolved to a null address"));
    }
    Ok(address)
}

/// Checks that `soname` is a bare shared-object SONAME (`lib<name>.so` or
/// `lib<name>.so.<digits>[.<digits>...]`), never a path or malformed identifier.
pub(crate) fn validate_soname(soname: &str) -> Result<(), String> {
    if soname.is_empty()
        || soname.contains('/')
        || soname.contains('\0')
        || soname.chars().any(char::is_whitespace)
    {
        return Err(format!("invalid shared library SONAME {soname:?}"));
    }
    let Some(rest) = soname.strip_prefix("lib") else {
        return Err(format!(
            "shared library SONAME {soname:?} must start with \"lib\""
        ));
    };
    if let Some(stem) = rest.strip_suffix(".so") {
        if stem.is_empty() {
            return Err(format!(
                "shared library SONAME {soname:?} has an empty name"
            ));
        }
        return Ok(());
    }
    if let Some((stem, version)) = rest.split_once(".so.") {
        let valid_version = !version.is_empty()
            && version
                .split('.')
                .all(|part| !part.is_empty() && part.bytes().all(|b| b.is_ascii_digit()));
        if !stem.is_empty() && valid_version {
            return Ok(());
        }
    }
    Err(format!(
        "shared library SONAME {soname:?} must end with \".so\" or \".so.<version>\""
    ))
}

/// Returns whether a DSO's actual `DT_SONAME` (or filename) satisfies the requested `expected`
/// SONAME. An explicit versioned request (`libfoo.so.1`) requires an exact match; an unversioned
/// linker name (`libfoo.so`) matches either `libfoo.so` or `libfoo.so.<version>`.
pub(crate) fn soname_matches(expected: &str, actual: &str) -> bool {
    if expected.ends_with(".so") {
        actual == expected
            || actual
                .strip_prefix(expected)
                .is_some_and(|suffix| suffix.starts_with('.'))
    } else {
        actual == expected
    }
}

/// Locates the loaded DSO owning `symbol_ptr` via `dladdr(3)` and verifies its `DT_SONAME` (or
/// its file name when it states none, or is no ELF object the reader understands) matches
/// `expected_soname`.
fn verify_loaded_dso(
    symbol_ptr: *const c_void,
    expected_soname: &str,
) -> Result<Option<PathBuf>, String> {
    // SAFETY: `Dl_info` is a C POD struct zero-initialized before passing to `dladdr`.
    let mut info: libc::Dl_info = unsafe { std::mem::zeroed() };
    // SAFETY: `symbol_ptr` is a non-null symbol address resolved from the live library handle.
    let found = unsafe { libc::dladdr(symbol_ptr, &raw mut info) };
    if found == 0 || info.dli_fname.is_null() {
        return Ok(None);
    }

    // SAFETY: `dladdr` succeeded and set a non-null NUL-terminated path string in `dli_fname`.
    let fname = unsafe { CStr::from_ptr(info.dli_fname) }
        .to_str()
        .map_err(|_| "loaded shared library path is not valid UTF-8".to_owned())?;
    let path = PathBuf::from(fname);

    if path.is_file() {
        let bytes = std::fs::read(&path).map_err(|error| {
            format!(
                "reading loaded shared library {} for SONAME validation: {error}",
                path.display()
            )
        })?;
        match platform::NativeLibrary::soname(&bytes) {
            Some(actual) => {
                if !soname_matches(expected_soname, &actual) {
                    return Err(format!(
                        "loaded shared library {} declares DT_SONAME {actual:?}, expected \
                         {expected_soname:?}",
                        path.display()
                    ));
                }
            }
            None => verify_basename(&path, expected_soname)?,
        }
    } else {
        verify_basename(&path, expected_soname)?;
    }

    Ok(Some(path))
}

fn verify_basename(path: &Path, expected_soname: &str) -> Result<(), String> {
    let Some(name) = path.file_name().and_then(|name| name.to_str()) else {
        return Err(format!(
            "loaded shared library path {} has no valid filename",
            path.display()
        ));
    };
    if !soname_matches(expected_soname, name) {
        return Err(format!(
            "loaded shared library {} does not match expected SONAME {expected_soname:?}",
            path.display()
        ));
    }
    Ok(())
}

/// Every entry point required by `mooncake_store`'s generated `MooncakeStoreLib` (`store_c.h`).
const MOONCAKE_STORE_SYMBOLS: &[&str] = &[
    "mooncake_store_create",
    "mooncake_store_destroy",
    "mooncake_store_setup",
    "mooncake_store_init_all",
    "mooncake_store_health_check",
    "mooncake_store_put",
    "mooncake_store_put_from",
    "mooncake_store_batch_put_from",
    "mooncake_store_get_into",
    "mooncake_store_batch_get_into",
    "mooncake_store_is_exist",
    "mooncake_store_batch_is_exist",
    "mooncake_store_get_size",
    "mooncake_store_get_hostname",
    "mooncake_store_remove",
    "mooncake_store_remove_by_regex",
    "mooncake_store_remove_all",
    "mooncake_store_register_buffer",
    "mooncake_store_unregister_buffer",
];

// `mooncake_store`'s `store_c.h` bindings pass `int`, `size_t` and the opaque `mooncake_store_t`
// pointer: the LP64 Linux sizes and alignments the release's header is compiled with.
const _: () = assert!(size_of::<c_int>() == 4 && align_of::<c_int>() == 4);
const _: () = assert!(size_of::<usize>() == 8 && align_of::<usize>() == 8);
const _: () = assert!(size_of::<*mut c_void>() == 8 && align_of::<*mut c_void>() == 8);

/// Process-lifetime cache for a validated dynamic library and its resolved entry points.
///
/// The shared library is loaded once through [`open_validated`] and kept pinned for the life of
/// the process so every resolved symbol remains valid; the first load or resolution failure stands
/// for the process.
pub(crate) struct CachedLibrary<T>(OnceLock<Result<(ValidatedLibrary, T), String>>);

impl<T> CachedLibrary<T> {
    /// An empty cache populated on the first call to [`Self::get_or_init`].
    pub(crate) const fn new() -> Self {
        Self(OnceLock::new())
    }

    /// Returns the cached value, opening and validating `soname` (of `release`, anchored at
    /// `anchor`) and invoking `resolve` on first call.
    ///
    /// # Safety
    ///
    /// Opening a shared library runs its ELF constructors; callers must only pass trusted system
    /// libraries whose constructors have no unsound side effects on this process.
    pub(crate) unsafe fn get_or_init(
        &self,
        soname: &str,
        release: &str,
        anchor: &str,
        resolve: impl FnOnce(&ValidatedLibrary) -> Result<T, String>,
    ) -> Result<&T, String> {
        let loaded = self.0.get_or_init(|| {
            // SAFETY: guaranteed by the caller.
            let validated = unsafe { open_validated(soname, release, anchor) }?;
            let value = resolve(&validated)?;
            Ok((validated, value))
        });
        match loaded {
            Ok((_, value)) => Ok(value),
            Err(reason) => Err(reason.clone()),
        }
    }
}

/// Process-lifetime handle keeping the validated `libmooncake_store.so` pinned once loaded.
static MOONCAKE_STORE: CachedLibrary<()> = CachedLibrary::new();

/// Validates and loads `libmooncake_store.so` once per process through [`open_validated`], checks
/// that it exports every entry point `mooncake_store`'s bindings call (which resolve their
/// symbols as they are first called), then binds `mooncake_store`'s global FFI table to the
/// exact validated shared object.
pub(crate) fn load_mooncake_store() -> Result<(), String> {
    let soname = ::storage::connector::LIBRARY;
    // SAFETY: `libmooncake_store.so` is Mooncake's C shared library; its constructors set up
    // Mooncake's logging and flags and have no unsound side effects.
    unsafe {
        MOONCAKE_STORE.get_or_init(
            soname,
            MOONCAKE_RELEASE,
            MOONCAKE_STORE_SYMBOLS[0],
            |validated| {
                for name in MOONCAKE_STORE_SYMBOLS {
                    entry_point(validated.library(), name)?;
                }
                let target: &std::ffi::OsStr = validated
                    .path()
                    .map_or_else(|| soname.as_ref(), Path::as_os_str);
                mooncake_store::load_library(target).map_err(|error| {
                format!(
                    "binding Mooncake Store ({soname}, release {MOONCAKE_RELEASE}) failed after \
                     validation: {error}"
                )
            })
            },
        )
    }
    .map(|&()| ())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn validate_soname_accepts_valid_sonames_and_rejects_paths_or_malformed_names() {
        for valid in [
            "libmooncake_store.so",
            "libtransfer_engine.so",
            "libnixl_capi.so",
            "libc.so.6",
            "libfoo.so.1.2.3",
        ] {
            assert!(validate_soname(valid).is_ok(), "should accept {valid}");
        }
        for invalid in [
            "",
            "lib.so",
            "/usr/lib/libc.so.6",
            "../libfoo.so",
            "foo.so",
            "libfoo.dylib",
            "libfoo.so.",
            "libfoo.so.abc",
            "libfoo.so.1..2",
            "lib foo.so",
        ] {
            assert!(validate_soname(invalid).is_err(), "should reject {invalid}");
        }
    }

    #[test]
    fn soname_matching_enforces_explicit_versions_and_allows_versioned_unversioned_links() {
        assert!(soname_matches(
            "libtransfer_engine.so",
            "libtransfer_engine.so"
        ));
        assert!(soname_matches(
            "libtransfer_engine.so",
            "libtransfer_engine.so.0"
        ));
        assert!(!soname_matches("libtransfer_engine.so", "libother.so"));
        assert!(!soname_matches(
            "libtransfer_engine.so",
            "libtransfer_engine_extra.so"
        ));

        assert!(soname_matches("libc.so.6", "libc.so.6"));
        assert!(!soname_matches("libc.so.6", "libc.so.7"));
        assert!(!soname_matches("libc.so.6", "libc.so.6.1"));
    }

    #[test]
    fn open_validated_loads_libc_and_validates_its_soname_and_entry_points() {
        // SAFETY: libc.so.6 is already loaded in every Linux Rust process.
        let loaded =
            unsafe { open_validated("libc.so.6", "glibc", "strlen") }.expect("libc.so.6 validates");
        assert!(loaded.path().is_some());
        assert!(entry_point(loaded.library(), "malloc").is_ok());

        let missing = entry_point(loaded.library(), "hlse_definitely_missing_symbol_xyz")
            .expect_err("libc exports no such entry point");
        assert!(
            missing.contains("hlse_definitely_missing_symbol_xyz"),
            "unexpected error: {missing}"
        );

        // SAFETY: as above.
        let refused = unsafe { open_validated("libc.so.6", "glibc", "hlse_missing_anchor") }
            .err()
            .expect("an anchor the library lacks refuses it");
        assert!(refused.contains("hlse_missing_anchor"), "{refused}");
    }

    #[test]
    fn cached_library_caches_resolved_value_and_first_error() {
        let ok_cache = CachedLibrary::new();
        let mut calls = 0usize;
        for _ in 0..2 {
            // SAFETY: libc.so.6 is already loaded in every Linux Rust process.
            let resolved = unsafe {
                ok_cache.get_or_init("libc.so.6", "glibc", "strlen", |validated| {
                    calls += 1;
                    entry_point(validated.library(), "malloc").map(|ptr| !ptr.is_null())
                })
            }
            .expect("libc.so.6 resolves");
            assert!(*resolved);
        }
        assert_eq!(calls, 1, "resolver runs only once per cache");

        let err_cache: CachedLibrary<()> = CachedLibrary::new();
        let mut err_calls = 0usize;
        for _ in 0..2 {
            // SAFETY: as above.
            let err = unsafe {
                err_cache.get_or_init("libc.so.6", "glibc", "strlen", |_| {
                    err_calls += 1;
                    Err("missing symbol".to_owned())
                })
            }
            .expect_err("cached error propagates");
            assert_eq!(err, "missing symbol");
        }
        assert_eq!(err_calls, 1, "first failure stands for the cache");
    }
}
