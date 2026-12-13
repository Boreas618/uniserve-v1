//! Native kernel libraries: the `.so` form of a kernel package's module
//! (`ops::Kernel::Native`).
//!
//! A kernel package whose source needs host code — CuTe DSL's `export_to_c`,
//! FlashInfer's launch code and planner, the cuDNN frontend — is compiled to
//! a shared object with a C ABI, with its cubin embedded. This process
//! `dlopen`s that object and calls the entry point the package declares,
//! passing it the stream the worker issues on and the arguments of the
//! launch. The object's own launches are captured with the stream, so a
//! native kernel is captured into a graph exactly like a cubin one.
//!
//! The entry point's C signature is the package's interface with `ops`
//! (`Kernel::Native { library, entry }`): this module only opens the object
//! and resolves the symbol with the type the caller declares.
//!
//! The library's handle is held while anything holds it and closed when the
//! last owner drops it; the order a generation's release follows (destroy or
//! rebind the graphs that call it first) is the owner's rule, not this
//! module's. The library's mapping stays resident until the process exits
//! ([`NativeLibrary::open`]).
//!
//! An object's bytes can be asked the soname it states
//! ([`NativeLibrary::soname`]): a reader of the ELF dynamic table that runs no
//! code of the object.

use std::path::{Path, PathBuf};
use std::sync::Arc;

use libloading::Library;
use libloading::os::unix;
use object::Endianness;
use object::read::elf::ElfFile64;

use crate::{Error, Result};

/// A native kernel library loaded from `path` with `dlopen`.
///
/// The library is opened local to this process (`RTLD_LOCAL`), so its
/// symbols stay out of the process's global namespace: two kernel packages
/// may export the same entry point without seeing each other's.
///
/// It is never unmapped (`RTLD_NODELETE`) until the process exits:
/// - A CUDA shared object compiled with `nvcc --shared -lcudart` registers its
///   embedded `.nv_fatbin` via `__cudaRegisterFatBinary` -> `cuLibraryLoadData`
///   with `CU_LIBRARY_BINARY_IS_PRESERVED = 1`, so `libcuda.so.1` stores raw
///   pointers into the object's `.nv_fatbin` mapping inside its process-wide
///   `CUlibrary` list for every GPU. `libcudart`'s `__cudaUnregisterFatBinary`
///   only clears its own tables without calling `cuLibraryUnload`; if `dlclose`
///   unmaps the object, a later `cuDevicePrimaryCtxRetain` on a new GPU (e.g.
///   when a subsequent epoch expands across more devices in the same engine
///   process) walks that list and hands the dangling pointer to CUPTI, causing
///   `SIGSEGV (SEGV_ACCERR)`.
/// - Likewise, libraries such as `libcublasLt` or `libcudnn` link a static CUDA
///   runtime that registers context-destruction callbacks with the driver; if
///   unmapped before `cuDevicePrimaryCtxReset`, process shutdown jumps into
///   unmapped memory.
pub struct NativeLibrary {
    library: Library,
    path: PathBuf,
}

// SAFETY: the code of a loaded shared object is executable from any thread and
// stays mapped until the process exits (`RTLD_NODELETE`); a call into the
// library is an `unsafe` call whose thread-safety rules are the package's.
unsafe impl Send for NativeLibrary {}
// SAFETY: as for `Send`; a shared reference is only used to resolve an entry
// point, which does not mutate the library.
unsafe impl Sync for NativeLibrary {}

impl NativeLibrary {
    /// Opens the shared object at `path`, resolving its symbols as they are first called
    /// (`RTLD_LAZY`), keeping them local to this process (`RTLD_LOCAL`), and keeping the
    /// mapping resident until the process exits (`RTLD_NODELETE`) so driver-retained
    /// fatbin pointers and context callbacks never dangle after the last owner drops.
    ///
    /// # Errors
    ///
    /// [`Error::NativeLoad`] when the file cannot be opened.
    pub fn open(path: impl AsRef<Path>) -> Result<Self> {
        let path = path.as_ref();
        let flags = unix::RTLD_LAZY | unix::RTLD_LOCAL | libc::RTLD_NODELETE;
        // SAFETY: `dlopen` runs only the library's own initializers.
        let library = unsafe { unix::Library::open(Some(path), flags) }.map_err(|source| {
            Error::NativeLoad {
                path: path.to_path_buf(),
                source: Arc::new(source),
            }
        })?;
        Ok(Self {
            library: library.into(),
            path: path.to_path_buf(),
        })
    }

    /// The file the library was opened from.
    pub fn path(&self) -> &Path {
        &self.path
    }

    /// The entry point the package declares under `symbol`, with the C
    /// signature the caller declares for it.
    ///
    /// # Safety
    ///
    /// `F` must be the C signature the package declares for `symbol`: a
    /// wrong signature is undefined behaviour at the call, and the caller
    /// keeps the library (and everything the entry point's arguments
    /// address) alive for every call.
    ///
    /// # Errors
    ///
    /// [`Error::NativeSymbol`] when the object does not export `symbol`.
    pub unsafe fn entry<F: Copy>(&self, symbol: &str) -> Result<F> {
        // SAFETY: forwarded from the caller; the symbol is copied out while
        // the library is alive.
        unsafe { self.library.get::<F>(symbol.as_bytes()) }
            .map(|symbol| *symbol)
            .map_err(|source| Error::NativeSymbol {
                path: self.path.clone(),
                symbol: symbol.to_owned(),
                source: Arc::new(source),
            })
    }

    /// The name an ELF shared object states for itself (`DT_SONAME`), read from its bytes: the
    /// name the dynamic linker records for it, which a loader that asked for a library by its
    /// soname compares with the object it was given. `None` when the object states none, or when
    /// the bytes are not an object the reader understands: the `object` crate's ELF reader
    /// bounds-checks every read against `bytes`, so another format, a table that runs off the end
    /// or a name that is not UTF-8 is `None` rather than a second fault.
    #[must_use]
    pub fn soname(bytes: &[u8]) -> Option<String> {
        let file = ElfFile64::<Endianness>::parse(bytes).ok()?;
        let table = file.elf_dynamic_table().ok()?;
        let entry = table
            .iter()
            .find(|entry| entry.tag == object::elf::DT_SONAME)?;
        let name = table.string(entry).ok()?;
        std::str::from_utf8(name).ok().map(str::to_owned)
    }
}

impl std::fmt::Debug for NativeLibrary {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter
            .debug_tuple("NativeLibrary")
            .field(&self.path)
            .finish()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_missing_library_is_named_in_the_error() {
        let error = NativeLibrary::open("/nonexistent/kernel.so")
            .expect_err("no such file")
            .to_string();

        assert!(error.contains("/nonexistent/kernel.so"), "{error}");
    }

    #[test]
    fn an_entry_point_the_library_lacks_is_reported_with_its_symbol() {
        // The C library is a shared object that is always present, so this
        // needs no fixture file.
        let library = NativeLibrary::open("libc.so.6").expect("the C library loads");
        // SAFETY: the symbol is only resolved, never called.
        let missing = unsafe {
            library
                .entry::<unsafe extern "C" fn()>("platform_tests_no_such_entry")
                .expect_err("the C library exports no such entry")
        };

        assert!(
            missing.to_string().contains("platform_tests_no_such_entry"),
            "{missing}"
        );
        assert_eq!(library.path(), Path::new("libc.so.6"));
    }

    /// The soname of the C library this test process maps, read from the library's file, is the
    /// name it is loaded by; bytes that are no ELF object state none.
    #[test]
    fn a_shared_object_states_its_soname() {
        let maps = std::fs::read_to_string("/proc/self/maps").unwrap();
        let path = maps
            .lines()
            .filter_map(|line| line.find('/').map(|start| &line[start..]))
            .find(|path| path.ends_with("/libc.so.6"))
            .expect("the test process maps the C library");
        let bytes = std::fs::read(path).unwrap();

        assert_eq!(NativeLibrary::soname(&bytes).as_deref(), Some("libc.so.6"));
        assert_eq!(NativeLibrary::soname(b"not an object"), None);
    }

    /// Dropping the last owner of a `NativeLibrary` closes the handle while
    /// keeping the object mapped (`RTLD_NODELETE`), so driver-retained fatbin
    /// pointers and context callbacks outliving the owner never dangle.
    /// `libutil.so.1` is a small system library without `DF_1_NODELETE` that
    /// nothing else in the test process maps.
    #[test]
    fn a_dropped_library_stays_mapped() {
        let mapped = || {
            std::fs::read_to_string("/proc/self/maps")
                .unwrap()
                .contains("/libutil.so.1")
        };
        assert!(!mapped(), "the test process maps libutil.so.1 already");

        let library = NativeLibrary::open("libutil.so.1").expect("the C library's libutil loads");
        assert!(mapped(), "libutil.so.1 should be mapped while open");

        drop(library);

        assert!(
            mapped(),
            "libutil.so.1 was unmapped when its library dropped"
        );
    }

    #[test]
    fn a_declared_entry_point_resolves_to_a_callable_function() {
        // `strlen` is a C entry point like a kernel package's host code: a
        // known symbol with a declared signature.
        type Strlen = unsafe extern "C" fn(*const std::ffi::c_char) -> usize;

        let library = NativeLibrary::open("libc.so.6").expect("the C library loads");
        // SAFETY: `strlen`'s declared signature is `Strlen`.
        let strlen: Strlen = unsafe { library.entry("strlen") }.expect("strlen is exported");
        let text = c"platform";
        // SAFETY: the NUL-terminated string is `strlen`'s declared argument.
        let len = unsafe { strlen(text.as_ptr()) };

        assert_eq!(len, text.to_bytes().len());
    }
}
