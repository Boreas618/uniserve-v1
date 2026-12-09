//! Sealed compiled `.wasm` module cache paths and seal contexts shared by `daemon` (which
//! replicates sealed modules across nodes over the supervision link) and `engine` (which builds
//! and loads them under `proto::MODULES_BY_DIGEST`).

use std::path::{Path, PathBuf};

use crate::seal;

/// Returns the sealed `.wasm` cache path for `digest` and SDK ABI `abi` under `packages_cache`,
/// or `None` when `digest` is empty or contains non-hexadecimal characters.
pub fn cached_path(packages_cache: &Path, digest: &str, abi: &str) -> Option<PathBuf> {
    if !digest.is_empty() && digest.bytes().all(|byte| byte.is_ascii_hexdigit()) {
        Some(
            packages_cache
                .join("wasm")
                .join(format!("{digest}-{abi}.wasm")),
        )
    } else {
        None
    }
}

/// Returns the sibling `.slice` path beside a cached `.wasm` artifact `wasm`.
pub fn slice_path(wasm: &Path) -> PathBuf {
    wasm.with_extension("slice")
}

/// Returns the seal context string bound to the cached `.wasm` artifact `wasm`.
pub fn wasm_context(wasm: &Path) -> String {
    format!(
        "module {}",
        wasm.file_name().unwrap_or_default().to_string_lossy()
    )
}

/// Returns the seal context string bound to the device-slice digest beside `wasm`.
pub fn slice_context(wasm: &Path) -> String {
    format!(
        "device slice {}",
        wasm.file_name().unwrap_or_default().to_string_lossy()
    )
}

/// Reads and verifies the sealed `.wasm` bytes at `wasm`.
pub fn read_sealed_wasm(wasm: &Path) -> Option<Vec<u8>> {
    seal::read_file(wasm, &wasm_context(wasm)).ok()
}

/// Reads and verifies the sealed device-slice digest beside `wasm`.
pub fn read_sealed_slice(wasm: &Path) -> Option<String> {
    let path = slice_path(wasm);
    seal::read_file(&path, &slice_context(wasm))
        .ok()
        .and_then(|bytes| String::from_utf8(bytes).ok())
        .map(|slice| slice.trim().to_owned())
}

/// Writes and seals `slice` (when known, written first so any reader that observes the `.wasm`
/// also observes its slice) and `wasm_bytes` under `wasm`.
///
/// # Errors
///
/// Returns any sealing or filesystem I/O error from writing the `.slice` or `.wasm` record.
pub fn write_sealed(
    wasm: &Path,
    wasm_bytes: &[u8],
    slice: Option<&str>,
) -> Result<(), seal::Refused> {
    if let Some(slice) = slice {
        seal::write_file(&slice_path(wasm), slice.as_bytes(), &slice_context(wasm))?;
    }
    seal::write_file(wasm, wasm_bytes, &wasm_context(wasm))
}
