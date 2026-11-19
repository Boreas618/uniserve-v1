//! The guest side of the call convention: the buffers of a program module's linear memory,
//! which the program exports ([`crate::program`]) and the processing interface's guest
//! ([`crate::processing`]) hand their messages and replies through.

use crate::wire::pack;

/// A fresh buffer of exactly `len` bytes, which [`release`] frees with the same length: the
/// allocation behind every module's `alloc` export.
pub fn allocate(len: u32) -> u32 {
    let len = len as usize;
    let buffer = vec![0u8; len].into_boxed_slice();
    let Ok(ptr) = u32::try_from(Box::into_raw(buffer) as *mut u8 as usize) else {
        panic!("a wasm32 pointer fits in a u32");
    };
    ptr
}

/// Frees the buffer of `len` bytes at `ptr` that [`allocate`] or a packed reply made: the
/// release behind every module's `free` export.
///
/// # Safety
///
/// `ptr` must come from [`allocate`] or from a reply buffer this module packed, with the length
/// it was allocated or packed with.
pub unsafe fn release(ptr: u32, len: u32) {
    if ptr == 0 {
        return;
    }
    let len = len as usize;
    let raw = ptr as *mut u8;
    // SAFETY: the caller hands back a buffer this module allocated with this
    // exact length (see `allocate` and `hand`).
    drop(unsafe { Box::from_raw(std::ptr::slice_from_raw_parts_mut(raw, len)) });
}

/// The message the host wrote into this module's memory.
///
/// # Safety
///
/// `ptr` and `len` must name a buffer the host filled with the message of the export being
/// called, and must not be used after that call returns.
pub unsafe fn message<'a>(ptr: u32, len: u32) -> &'a [u8] {
    // SAFETY: the host owns the buffer until the call returns.
    unsafe { std::slice::from_raw_parts(ptr as *const u8, len as usize) }
}

/// Copies `bytes` into a fresh buffer and packs its pointer and length, `0` for no bytes: the
/// reply buffer the host reads and frees with the module's `free` export.
pub fn hand(bytes: &[u8]) -> u64 {
    if bytes.is_empty() {
        return 0;
    }
    let Ok(len) = u32::try_from(bytes.len()) else {
        panic!("a reply fits in a u32 length");
    };
    let ptr = allocate(len);
    // SAFETY: the buffer is exactly `len` bytes, freshly allocated, and
    // nothing else holds it.
    unsafe {
        std::ptr::copy_nonoverlapping(bytes.as_ptr(), ptr as *mut u8, len as usize);
    }
    pack(ptr, len)
}
