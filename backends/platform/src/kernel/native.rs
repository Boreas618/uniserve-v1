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
//! The library's handle is held while anything holds it and closed (`dlclose`)
//! when the last owner drops it so hot-updated generation libraries release
//! their mappings and resources; the order a generation's release follows
//! (destroy or rebind the graphs that call it first) is the owner's rule, not
//! this module's.
//!
//! An object's bytes can be asked what it defines
//! ([`NativeLibrary::defined_functions`]), what a named section of it holds
//! ([`NativeLibrary::section`]) and the soname it states
//! ([`NativeLibrary::soname`]): a reader of the ELF tables that runs no code
//! of the object.

use std::path::{Path, PathBuf};
use std::sync::Arc;

use libloading::Library;
use libloading::os::unix;
use object::read::elf::ElfFile64;
use object::{Endianness, Object as _, ObjectSection as _, ObjectSymbol as _, SymbolKind};

use crate::{Error, Result};

/// A native kernel library loaded from `path` with `dlopen`.
///
/// The library is opened local to this process (`RTLD_LOCAL`), so its
/// symbols stay out of the process's global namespace: two kernel packages
/// may export the same entry point without seeing each other's.
///
/// Dropping the last owner calls `dlclose` without `RTLD_NODELETE`, allowing
/// unloaded hot-updated generation libraries to unmap their code and release
/// resources. Callers must ensure no live graph, stream, or callback still
/// references symbols from the library before dropping its last owner.
pub struct NativeLibrary {
    library: Library,
    path: PathBuf,
}

// SAFETY: the code of a loaded shared object is executable from any thread;
// `dlclose` runs on the last owner's drop, and a call into the library is an
// `unsafe` call whose thread-safety rules are the package's.
unsafe impl Send for NativeLibrary {}
// SAFETY: as for `Send`; a shared reference is only used to resolve an entry
// point, which does not mutate the library.
unsafe impl Sync for NativeLibrary {}

impl NativeLibrary {
    /// Opens the shared object at `path`, resolving its symbols as they are first called
    /// (`RTLD_LAZY`) and keeping them local to this process (`RTLD_LOCAL`): dropping the last
    /// owner closes the handle with `dlclose` so the object can be unloaded.
    ///
    /// # Errors
    ///
    /// [`Error::NativeLoad`] when the file cannot be opened.
    pub fn open(path: impl AsRef<Path>) -> Result<Self> {
        let path = path.as_ref();
        let flags = unix::RTLD_LAZY | unix::RTLD_LOCAL;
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

    /// Every function name an ELF object defines for the dynamic linker, read from its bytes.
    ///
    /// This returns whether a built native module defines every entry its package declares,
    /// without opening the object. The dynamic symbol table is read with the `object` crate's ELF
    /// reader, which bounds-checks every read against `bytes`. Anything it does not understand -
    /// another format, a table that runs off the end, a name that is not UTF-8 - is `None`, so a
    /// caller diagnosing a fault cannot be passed a second one.
    #[must_use]
    pub fn defined_functions(bytes: &[u8]) -> Option<Vec<String>> {
        let file = ElfFile64::<Endianness>::parse(bytes).ok()?;
        file.dynamic_symbols()
            // An undefined symbol is one the object imports, not one it defines.
            .filter(|symbol| symbol.is_definition() && symbol.kind() == SymbolKind::Text)
            .map(|symbol| symbol.name().ok().map(str::to_owned))
            .collect()
    }

    /// The contents of the section `name` of an ELF object, read from its bytes: what an
    /// executable states about itself for a reader that runs none of its code, such as the
    /// interface version a cargo-built package's executable implements. `None` when the object has
    /// no such section, or when the bytes are not an object the reader understands (as for
    /// [`Self::defined_functions`]).
    #[must_use]
    pub fn section(bytes: &[u8], name: &str) -> Option<Vec<u8>> {
        let file = ElfFile64::<Endianness>::parse(bytes).ok()?;
        let section = file.section_by_name(name)?;
        section.data().ok().map(<[u8]>::to_vec)
    }

    /// The name an ELF shared object states for itself (`DT_SONAME`), read from its bytes: the
    /// name the dynamic linker records for it, which a loader that asked for a library by its
    /// soname compares with the object it was given. `None` when the object states none, or when
    /// the bytes are not an object the reader understands (as for [`Self::defined_functions`]).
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

    /// Dropping the last owner of a `NativeLibrary` unloads it via `dlclose`
    /// (without `RTLD_NODELETE`), releasing its virtual memory mappings.
    /// `libutil.so.1` is a small system library without `DF_1_NODELETE` that
    /// nothing else in the test process maps.
    #[test]
    fn a_dropped_library_is_unmapped() {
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
            !mapped(),
            "libutil.so.1 stayed mapped after its library dropped"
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

    /// The dynamic-table reader reports on a real object, and says nothing it cannot check.
    ///
    /// Every Linux process has its C library loaded, and the dynamic loader names the object that
    /// defines `malloc` (`dladdr`); that object is asked what it defines. Bytes that are not an
    /// object are no result at all.
    #[test]
    fn the_functions_an_object_defines_are_read_from_its_bytes() {
        // SAFETY: an all-zero `Dl_info` is a valid value of the plain C struct.
        let mut info: libc::Dl_info = unsafe { std::mem::zeroed() };
        // SAFETY: `malloc` is an address in a loaded object; the loader fills `info`.
        let found = unsafe { libc::dladdr(libc::malloc as *const std::ffi::c_void, &mut info) };
        assert_ne!(found, 0, "the loader names the object that defines malloc");
        // SAFETY: the loader returned the object's NUL-terminated path, valid while it is loaded.
        let libc = unsafe { std::ffi::CStr::from_ptr(info.dli_fname) }
            .to_str()
            .unwrap()
            .to_owned();
        let bytes = std::fs::read(&libc).expect("a loaded object is readable");

        let names = NativeLibrary::defined_functions(&bytes)
            .unwrap_or_else(|| panic!("{libc} is a loaded object and its functions were not read"));

        assert!(
            names.len() > 100,
            "{libc} defines {} functions, too few for a C library",
            names.len()
        );
        assert!(
            names.iter().any(|name| name == "malloc"),
            "{libc} does not list malloc"
        );
        assert!(
            names.iter().all(
                |name| name.starts_with(|held: char| held.is_ascii_alphabetic() || held == '_')
            ),
            "a name read out of an object is not a name: {:?}",
            &names[..names.len().min(8)]
        );
        assert_eq!(NativeLibrary::defined_functions(b"not an object"), None);
        assert_eq!(NativeLibrary::section(b"not an object", ".text"), None);
    }
}
