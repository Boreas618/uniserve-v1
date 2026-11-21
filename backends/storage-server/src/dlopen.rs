//! Unified dynamic library loading for runtime C APIs (`libmooncake_store.so`,
//! `libtransfer_engine.so`, and `libnixl_capi.so`).
//!
//! Every runtime-loaded shared library goes through [`open_validated`], which enforces:
//!
//! 1. **Explicit SONAME validation** — only bare shared-library names (`lib*.so` or
//!    `lib*.so.<version>`, no path separators or control characters) are opened from the dynamic
//!    loader's default search path.
//! 2. **C ABI layout checks** — every `#[repr(C)]` struct and primitive passed across the FFI
//!    boundary matches the expected size and alignment for the bound release before any foreign
//!    code runs.
//! 3. **Eager relocation and isolation** — `dlopen` runs with `RTLD_NOW | RTLD_LOCAL` so
//!    unresolved transitive dependencies fail immediately instead of aborting mid-transfer.
//! 4. **Required symbol verification** — every C entry point bound by this crate resolves to a
//!    non-null address before the library is accepted.
//! 5. **Loaded DSO identity (`DT_SONAME`) verification** — `dladdr(3)` locates the actual ELF64
//!    object backing the resolved symbols, and its `DT_SONAME` (when present) or basename is
//!    verified against the requested SONAME.

use std::ffi::{CStr, CString, c_int, c_void};
use std::path::{Path, PathBuf};
use std::sync::OnceLock;

use libloading::os::unix::{Library, RTLD_LOCAL, RTLD_NOW};

/// The Mooncake release whose C APIs (`libmooncake_store.so` and `libtransfer_engine.so`) this
/// crate binds: the release the workspace's `mooncake_store` crate pins.
pub(crate) const MOONCAKE_RELEASE: &str = "0.3.13.post1";

/// Expected size and alignment of a C ABI type passed across a `dlopen` boundary.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct AbiCheck {
    pub(crate) name: &'static str,
    pub(crate) actual_size: usize,
    pub(crate) expected_size: usize,
    pub(crate) actual_align: usize,
    pub(crate) expected_align: usize,
}

impl AbiCheck {
    /// Verifies that the Rust representation matches the C ABI expectation.
    pub(crate) fn verify(self) -> Result<(), String> {
        if self.actual_size != self.expected_size || self.actual_align != self.expected_align {
            return Err(format!(
                "ABI layout mismatch for {}: got size={}, align={}, expected size={}, align={}",
                self.name,
                self.actual_size,
                self.actual_align,
                self.expected_size,
                self.expected_align,
            ));
        }
        Ok(())
    }
}

/// Explicit contract for a runtime-loaded shared library.
#[derive(Clone, Copy, Debug)]
pub(crate) struct LibrarySpec {
    /// Expected SONAME on the loader's default search path (e.g. `libtransfer_engine.so`).
    pub(crate) soname: &'static str,
    /// Pinned upstream release string for diagnostics.
    pub(crate) release: &'static str,
    /// Every exported C symbol that must resolve to a non-null address.
    pub(crate) required_symbols: &'static [&'static str],
    /// C ABI layout invariants checked before loading the library.
    pub(crate) abi_checks: &'static [AbiCheck],
}

/// A validated `dlopen` handle paired with the resolved shared-object path reported by `dladdr`.
pub(crate) struct ValidatedLibrary {
    library: Library,
    path: Option<PathBuf>,
}

impl ValidatedLibrary {
    /// Underlying `libloading` handle, valid while `self` stays alive.
    pub(crate) fn library(&self) -> &Library {
        &self.library
    }

    /// Filesystem path of the loaded DSO as reported by `dladdr(3)`, when available.
    pub(crate) fn path(&self) -> Option<&Path> {
        self.path.as_deref()
    }
}

/// Validates `spec`, loads its shared library with `RTLD_NOW | RTLD_LOCAL`, resolves and
/// verifies every required symbol, and checks the loaded ELF64 object's `DT_SONAME`.
///
/// # Safety
///
/// Opening a shared library runs its ELF constructors; callers must only pass trusted system
/// libraries whose constructors have no unsound side effects on this process.
pub(crate) unsafe fn open_validated(spec: &LibrarySpec) -> Result<ValidatedLibrary, String> {
    validate_soname(spec.soname)?;
    validate_abi(spec.abi_checks)?;
    if spec.required_symbols.is_empty() {
        return Err(format!(
            "library specification for {} ({}) lists no required symbols",
            spec.soname, spec.release
        ));
    }

    // SAFETY: caller guarantees the shared library's constructors are safe to run.
    let library =
        unsafe { Library::open(Some(spec.soname), RTLD_NOW | RTLD_LOCAL) }.map_err(|error| {
            format!(
                "it is not installed where the loader finds it (release {}): {error}",
                spec.release
            )
        })?;

    let mut anchor: Option<*const c_void> = None;
    for &name in spec.required_symbols {
        let c_name = CString::new(name)
            .map_err(|_| format!("required symbol name {name:?} contains a NUL byte"))?;
        // SAFETY: `library` is live and `c_name` is NUL-terminated; resolving a symbol pointer
        // performs no call into foreign code.
        let symbol = unsafe { library.get::<*const c_void>(c_name.as_bytes_with_nul()) }
            .map_err(|error| format!("it lacks the entry point {name}: {error}"))?;
        let address = *symbol;
        if address.is_null() {
            return Err(format!("the entry point {name} resolved to a null address"));
        }
        if anchor.is_none() {
            anchor = Some(address);
        }
    }

    let path = match anchor {
        Some(symbol_ptr) => verify_loaded_dso(symbol_ptr, spec.soname)?,
        None => None,
    };

    Ok(ValidatedLibrary { library, path })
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

/// Runs all ABI layout checks before loading any foreign code.
pub(crate) fn validate_abi(checks: &[AbiCheck]) -> Result<(), String> {
    for &check in checks {
        check.verify()?;
    }
    Ok(())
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

/// Locates the loaded DSO owning `symbol_ptr` via `dladdr(3)` and verifies its ELF64 `DT_SONAME`
/// (or filename when `DT_SONAME` is absent) matches `expected_soname`.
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
        match elf_soname(&bytes)? {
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

/// Extracts `DT_SONAME` from a 64-bit little-endian ELF shared object (`ET_DYN`).
/// Returns `Ok(None)` when the ELF has no `DT_SONAME` entry, and `Err` when the file is not a
/// valid ELF64 shared object.
pub(crate) fn elf_soname(bytes: &[u8]) -> Result<Option<String>, String> {
    const ELF_MAGIC: &[u8; 4] = b"\x7fELF";
    const ELFCLASS64: u8 = 2;
    const ELFDATA2LSB: u8 = 1;
    const ET_DYN: u16 = 3;
    const PT_LOAD: u32 = 1;
    const PT_DYNAMIC: u32 = 2;
    const SHT_DYNAMIC: u32 = 6;
    const DT_NULL: i64 = 0;
    const DT_STRTAB: i64 = 5;
    const DT_STRSZ: i64 = 10;
    const DT_SONAME: i64 = 14;

    if bytes.len() < 64 || &bytes[0..4] != ELF_MAGIC {
        return Err("loaded file is not an ELF binary".into());
    }
    if bytes[4] != ELFCLASS64 || bytes[5] != ELFDATA2LSB {
        return Err("loaded ELF binary is not 64-bit little-endian".into());
    }
    if read_u16(bytes, 16)? != ET_DYN {
        return Err("loaded ELF binary is not a shared object (ET_DYN)".into());
    }

    let phoff = usize::try_from(read_u64(bytes, 32)?).map_err(|_| "ELF phoff overflow")?;
    let shoff = usize::try_from(read_u64(bytes, 40)?).map_err(|_| "ELF shoff overflow")?;
    let phentsize = usize::from(read_u16(bytes, 54)?);
    let phnum = usize::from(read_u16(bytes, 56)?);
    let shentsize = usize::from(read_u16(bytes, 58)?);
    let shnum = usize::from(read_u16(bytes, 60)?);

    // Prefer section headers (`SHT_DYNAMIC` -> `sh_link` -> `.dynstr`), which are present in
    // standard Linux shared libraries and map directly to file offsets.
    if shoff > 0 && shnum > 0 && shentsize >= 64 {
        for index in 0..shnum {
            let entry = shoff
                .checked_add(index.checked_mul(shentsize).ok_or("ELF shdr overflow")?)
                .ok_or("ELF shdr overflow")?;
            if entry.checked_add(64).is_none_or(|end| end > bytes.len()) {
                return Err("ELF section header table is truncated".into());
            }
            if read_u32(bytes, entry + 4)? != SHT_DYNAMIC {
                continue;
            }
            let dyn_offset =
                usize::try_from(read_u64(bytes, entry + 24)?).map_err(|_| "ELF dyn offset")?;
            let dyn_size =
                usize::try_from(read_u64(bytes, entry + 32)?).map_err(|_| "ELF dyn size")?;
            let strtab_index = usize::try_from(read_u32(bytes, entry + 40)?)
                .map_err(|_| "ELF sh_link overflow")?;
            if strtab_index >= shnum {
                return Err("ELF SHT_DYNAMIC sh_link is out of bounds".into());
            }
            let str_entry = shoff
                .checked_add(
                    strtab_index
                        .checked_mul(shentsize)
                        .ok_or("ELF strtab overflow")?,
                )
                .ok_or("ELF strtab overflow")?;
            let str_offset =
                usize::try_from(read_u64(bytes, str_entry + 24)?).map_err(|_| "ELF str offset")?;
            let str_size =
                usize::try_from(read_u64(bytes, str_entry + 32)?).map_err(|_| "ELF str size")?;
            let dyn_slice = slice_range(bytes, dyn_offset, dyn_size, "SHT_DYNAMIC")?;
            let str_slice = slice_range(bytes, str_offset, str_size, ".dynstr")?;
            for chunk in dyn_slice.as_chunks::<16>().0 {
                let tag = read_i64(chunk, 0)?;
                if tag == DT_NULL {
                    break;
                }
                if tag == DT_SONAME {
                    let name_offset =
                        usize::try_from(read_u64(chunk, 8)?).map_err(|_| "DT_SONAME offset")?;
                    return read_cstr(str_slice, name_offset).map(Some);
                }
            }
            return Ok(None);
        }
    }

    // Fallback for section-stripped shared objects: locate `PT_DYNAMIC` and resolve `DT_STRTAB`
    // virtual address through `PT_LOAD` segments.
    if phoff > 0 && phnum > 0 && phentsize >= 56 {
        let mut loads = Vec::new();
        let mut dynamic_range: Option<(usize, usize)> = None;
        for index in 0..phnum {
            let entry = phoff
                .checked_add(index.checked_mul(phentsize).ok_or("ELF phdr overflow")?)
                .ok_or("ELF phdr overflow")?;
            if entry.checked_add(56).is_none_or(|end| end > bytes.len()) {
                return Err("ELF program header table is truncated".into());
            }
            let p_type = read_u32(bytes, entry)?;
            let p_offset = read_u64(bytes, entry + 8)?;
            let p_vaddr = read_u64(bytes, entry + 16)?;
            let p_filesz = read_u64(bytes, entry + 32)?;
            if p_type == PT_LOAD {
                loads.push((p_vaddr, p_offset, p_filesz));
            } else if p_type == PT_DYNAMIC {
                dynamic_range = Some((
                    usize::try_from(p_offset).map_err(|_| "PT_DYNAMIC offset overflow")?,
                    usize::try_from(p_filesz).map_err(|_| "PT_DYNAMIC size overflow")?,
                ));
            }
        }
        if let Some((dyn_offset, dyn_size)) = dynamic_range {
            let dyn_slice = slice_range(bytes, dyn_offset, dyn_size, "PT_DYNAMIC")?;
            let mut soname_offset: Option<usize> = None;
            let mut strtab_vaddr: Option<u64> = None;
            let mut strtab_size: Option<usize> = None;
            for chunk in dyn_slice.as_chunks::<16>().0 {
                let tag = read_i64(chunk, 0)?;
                let val = read_u64(chunk, 8)?;
                match tag {
                    DT_NULL => break,
                    DT_SONAME => {
                        soname_offset =
                            Some(usize::try_from(val).map_err(|_| "DT_SONAME offset overflow")?);
                    }
                    DT_STRTAB => strtab_vaddr = Some(val),
                    DT_STRSZ => {
                        strtab_size = Some(usize::try_from(val).map_err(|_| "DT_STRSZ overflow")?);
                    }
                    _ => {}
                }
            }
            if let (Some(name_offset), Some(vaddr), Some(size)) =
                (soname_offset, strtab_vaddr, strtab_size)
            {
                let file_offset = loads
                    .iter()
                    .find_map(|&(seg_vaddr, seg_offset, seg_filesz)| {
                        let delta = vaddr.checked_sub(seg_vaddr)?;
                        (delta < seg_filesz).then(|| seg_offset.checked_add(delta))?
                    })
                    .ok_or("DT_STRTAB virtual address does not map into any PT_LOAD segment")?;
                let file_offset =
                    usize::try_from(file_offset).map_err(|_| "DT_STRTAB offset overflow")?;
                let str_slice = slice_range(bytes, file_offset, size, "DT_STRTAB")?;
                return read_cstr(str_slice, name_offset).map(Some);
            }
        }
    }

    Ok(None)
}

fn slice_range<'a>(
    bytes: &'a [u8],
    offset: usize,
    len: usize,
    label: &str,
) -> Result<&'a [u8], String> {
    let end = offset
        .checked_add(len)
        .ok_or_else(|| format!("ELF {label} range overflows"))?;
    bytes
        .get(offset..end)
        .ok_or_else(|| format!("ELF {label} range exceeds file size"))
}

fn read_cstr(table: &[u8], offset: usize) -> Result<String, String> {
    let tail = table
        .get(offset..)
        .ok_or("DT_SONAME offset exceeds string table")?;
    let end = tail
        .iter()
        .position(|&b| b == 0)
        .ok_or("unterminated DT_SONAME string in ELF string table")?;
    std::str::from_utf8(&tail[..end])
        .map(str::to_owned)
        .map_err(|_| "DT_SONAME is not valid UTF-8".into())
}

fn read_u16(bytes: &[u8], offset: usize) -> Result<u16, String> {
    let slice: [u8; 2] = bytes
        .get(offset..offset + 2)
        .ok_or("truncated ELF u16")?
        .try_into()
        .map_err(|_| "truncated ELF u16")?;
    Ok(u16::from_le_bytes(slice))
}

fn read_u32(bytes: &[u8], offset: usize) -> Result<u32, String> {
    let slice: [u8; 4] = bytes
        .get(offset..offset + 4)
        .ok_or("truncated ELF u32")?
        .try_into()
        .map_err(|_| "truncated ELF u32")?;
    Ok(u32::from_le_bytes(slice))
}

fn read_u64(bytes: &[u8], offset: usize) -> Result<u64, String> {
    let slice: [u8; 8] = bytes
        .get(offset..offset + 8)
        .ok_or("truncated ELF u64")?
        .try_into()
        .map_err(|_| "truncated ELF u64")?;
    Ok(u64::from_le_bytes(slice))
}

fn read_i64(bytes: &[u8], offset: usize) -> Result<i64, String> {
    let slice: [u8; 8] = bytes
        .get(offset..offset + 8)
        .ok_or("truncated ELF i64")?
        .try_into()
        .map_err(|_| "truncated ELF i64")?;
    Ok(i64::from_le_bytes(slice))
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

/// C ABI layout invariants assumed by `mooncake_store`'s `store_c.h` bindings on LP64 Linux.
const MOONCAKE_STORE_ABI: &[AbiCheck] = &[
    AbiCheck {
        name: "c_int",
        actual_size: std::mem::size_of::<c_int>(),
        expected_size: 4,
        actual_align: std::mem::align_of::<c_int>(),
        expected_align: 4,
    },
    AbiCheck {
        name: "mooncake_store_t",
        actual_size: std::mem::size_of::<*mut c_void>(),
        expected_size: 8,
        actual_align: std::mem::align_of::<*mut c_void>(),
        expected_align: 8,
    },
    AbiCheck {
        name: "size_t",
        actual_size: std::mem::size_of::<usize>(),
        expected_size: 8,
        actual_align: std::mem::align_of::<usize>(),
        expected_align: 8,
    },
];

/// Contract for `libmooncake_store.so`, unified with `libtransfer_engine.so` under
/// [`MOONCAKE_RELEASE`].
pub(crate) const MOONCAKE_STORE_SPEC: LibrarySpec = LibrarySpec {
    soname: ::storage::connector::LIBRARY,
    release: MOONCAKE_RELEASE,
    required_symbols: MOONCAKE_STORE_SYMBOLS,
    abi_checks: MOONCAKE_STORE_ABI,
};

/// Process-lifetime handle keeping the validated `libmooncake_store.so` pinned once loaded.
static MOONCAKE_STORE: OnceLock<Result<ValidatedLibrary, String>> = OnceLock::new();

/// Validates and loads `libmooncake_store.so` once per process through [`open_validated`], then
/// binds `mooncake_store`'s global FFI table to the exact validated shared object.
pub(crate) fn load_mooncake_store() -> Result<(), String> {
    let loaded = MOONCAKE_STORE.get_or_init(|| {
        // SAFETY: `libmooncake_store.so` is Mooncake's C shared library; its constructors set up
        // Mooncake's logging and flags and have no unsound side effects.
        let validated = unsafe { open_validated(&MOONCAKE_STORE_SPEC) }?;
        let target: &std::ffi::OsStr = validated
            .path()
            .map_or_else(|| MOONCAKE_STORE_SPEC.soname.as_ref(), Path::as_os_str);
        mooncake_store::load_library(target).map_err(|error| {
            format!(
                "binding Mooncake Store ({}, release {}) failed after validation: {error}",
                MOONCAKE_STORE_SPEC.soname, MOONCAKE_STORE_SPEC.release
            )
        })?;
        Ok(validated)
    });
    match loaded {
        Ok(_) => Ok(()),
        Err(reason) => Err(reason.clone()),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Synthesizes a minimal valid ELF64 shared object carrying `soname` in `DT_SONAME`, either
    /// via section headers (`with_sections = true`) or via program headers only
    /// (`with_sections = false`, simulating a section-stripped DSO).
    fn synthetic_elf64_so(soname: Option<&str>, with_sections: bool) -> Vec<u8> {
        let mut dynstr = vec![0_u8];
        let soname_off = soname.map(|name| {
            let off = dynstr.len() as u64;
            dynstr.extend_from_slice(name.as_bytes());
            dynstr.push(0);
            off
        });

        let strtab_offset = 256_usize;
        let dyn_offset = 384_usize;

        let mut dyn_bytes = Vec::new();
        let push_dyn = |buf: &mut Vec<u8>, tag: i64, val: u64| {
            buf.extend_from_slice(&tag.to_le_bytes());
            buf.extend_from_slice(&val.to_le_bytes());
        };
        push_dyn(&mut dyn_bytes, 5, strtab_offset as u64); // DT_STRTAB
        push_dyn(&mut dyn_bytes, 10, dynstr.len() as u64); // DT_STRSZ
        if let Some(off) = soname_off {
            push_dyn(&mut dyn_bytes, 14, off); // DT_SONAME
        }
        push_dyn(&mut dyn_bytes, 0, 0); // DT_NULL

        let shoff = 512_usize;
        let total = 768_usize;
        let mut buf = vec![0_u8; total];

        // ELF64 header
        buf[0..4].copy_from_slice(b"\x7fELF");
        buf[4] = 2; // ELFCLASS64
        buf[5] = 1; // ELFDATA2LSB
        buf[6] = 1; // EV_CURRENT
        buf[16..18].copy_from_slice(&3_u16.to_le_bytes()); // ET_DYN
        buf[32..40].copy_from_slice(&64_u64.to_le_bytes()); // e_phoff
        buf[54..56].copy_from_slice(&56_u16.to_le_bytes()); // e_phentsize
        buf[56..58].copy_from_slice(&2_u16.to_le_bytes()); // e_phnum

        // Program header 0: PT_LOAD covering the whole file at vaddr == file offset.
        let ph0 = 64;
        buf[ph0..ph0 + 4].copy_from_slice(&1_u32.to_le_bytes()); // PT_LOAD
        buf[ph0 + 8..ph0 + 16].copy_from_slice(&0_u64.to_le_bytes()); // p_offset
        buf[ph0 + 16..ph0 + 24].copy_from_slice(&0_u64.to_le_bytes()); // p_vaddr
        buf[ph0 + 32..ph0 + 40].copy_from_slice(&(total as u64).to_le_bytes()); // p_filesz

        // Program header 1: PT_DYNAMIC.
        let ph1 = 64 + 56;
        buf[ph1..ph1 + 4].copy_from_slice(&2_u32.to_le_bytes()); // PT_DYNAMIC
        buf[ph1 + 8..ph1 + 16].copy_from_slice(&(dyn_offset as u64).to_le_bytes());
        buf[ph1 + 16..ph1 + 24].copy_from_slice(&(dyn_offset as u64).to_le_bytes());
        buf[ph1 + 32..ph1 + 40].copy_from_slice(&(dyn_bytes.len() as u64).to_le_bytes());

        // String table and dynamic entries.
        buf[strtab_offset..strtab_offset + dynstr.len()].copy_from_slice(&dynstr);
        buf[dyn_offset..dyn_offset + dyn_bytes.len()].copy_from_slice(&dyn_bytes);

        if with_sections {
            buf[40..48].copy_from_slice(&(shoff as u64).to_le_bytes()); // e_shoff
            buf[58..60].copy_from_slice(&64_u16.to_le_bytes()); // e_shentsize
            buf[60..62].copy_from_slice(&3_u16.to_le_bytes()); // e_shnum

            // Section 1: .dynstr (SHT_STRTAB = 3)
            let sh1 = shoff + 64;
            buf[sh1 + 4..sh1 + 8].copy_from_slice(&3_u32.to_le_bytes());
            buf[sh1 + 24..sh1 + 32].copy_from_slice(&(strtab_offset as u64).to_le_bytes());
            buf[sh1 + 32..sh1 + 40].copy_from_slice(&(dynstr.len() as u64).to_le_bytes());

            // Section 2: .dynamic (SHT_DYNAMIC = 6, sh_link = 1)
            let sh2 = shoff + 128;
            buf[sh2 + 4..sh2 + 8].copy_from_slice(&6_u32.to_le_bytes());
            buf[sh2 + 24..sh2 + 32].copy_from_slice(&(dyn_offset as u64).to_le_bytes());
            buf[sh2 + 32..sh2 + 40].copy_from_slice(&(dyn_bytes.len() as u64).to_le_bytes());
            buf[sh2 + 40..sh2 + 44].copy_from_slice(&1_u32.to_le_bytes());
        }

        buf
    }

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
    fn elf_soname_parses_section_and_stripped_program_headers() {
        let with_sections = synthetic_elf64_so(Some("libtransfer_engine.so.0"), true);
        assert_eq!(
            elf_soname(&with_sections).unwrap().as_deref(),
            Some("libtransfer_engine.so.0")
        );

        let stripped = synthetic_elf64_so(Some("libnixl_capi.so.1"), false);
        assert_eq!(
            elf_soname(&stripped).unwrap().as_deref(),
            Some("libnixl_capi.so.1")
        );

        let without_soname = synthetic_elf64_so(None, true);
        assert_eq!(elf_soname(&without_soname).unwrap(), None);

        assert!(elf_soname(b"not an elf").is_err());
    }

    #[test]
    fn abi_check_detects_layout_drift_before_dlopen() {
        let spec = LibrarySpec {
            soname: "libdoes_not_exist.so",
            release: "0.0.0",
            required_symbols: &["sym"],
            abi_checks: &[AbiCheck {
                name: "broken_struct",
                actual_size: 16,
                expected_size: 24,
                actual_align: 8,
                expected_align: 8,
            }],
        };
        // SAFETY: ABI check rejects before `dlopen` is called.
        let err = unsafe { open_validated(&spec) }.err().unwrap();
        assert!(
            err.contains("ABI layout mismatch"),
            "unexpected error: {err}"
        );
        assert!(err.contains("broken_struct"), "unexpected error: {err}");
    }

    #[test]
    fn open_validated_loads_libc_and_validates_symbols_and_soname() {
        let good = LibrarySpec {
            soname: "libc.so.6",
            release: "glibc",
            required_symbols: &["strlen", "malloc"],
            abi_checks: &[AbiCheck {
                name: "c_int",
                actual_size: std::mem::size_of::<c_int>(),
                expected_size: 4,
                actual_align: std::mem::align_of::<c_int>(),
                expected_align: 4,
            }],
        };
        // SAFETY: libc.so.6 is already loaded in every Linux Rust process.
        let loaded = unsafe { open_validated(&good) }.expect("libc.so.6 must validate cleanly");
        assert!(loaded.path().is_some());

        let missing_symbol = LibrarySpec {
            required_symbols: &["strlen", "evoserve_definitely_missing_symbol_xyz"],
            ..good
        };
        // SAFETY: libc.so.6 is already loaded in every Linux Rust process.
        let err = unsafe { open_validated(&missing_symbol) }.err().unwrap();
        assert!(
            err.contains("evoserve_definitely_missing_symbol_xyz"),
            "unexpected error: {err}"
        );
    }
}
