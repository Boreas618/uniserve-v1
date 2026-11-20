//! The entry points of NIXL's C API these bindings call, resolved from
//! `libnixl_capi.so` when the library loads ([`super::library`]).
//!
//! The library is NIXL's own C binding (`src/bindings/rust/wrapper.cpp`,
//! built with NIXL's `-Drust=true`), and every declaration here follows the
//! release these bindings bind, NIXL 1.5.1, as its `src/bindings/rust/wrapper.h`
//! declares it: each C enum is an `int`, each handle an opaque pointer the
//! library allocates and frees, and every function returns a status. A
//! library of another release whose entry points differ in arguments would
//! be misread, so the NIXL package that provides the library is the release
//! these bindings state ([`super::RELEASE`], `docs/nixl.md`).

use std::ffi::{c_char, c_int, c_void};

use libloading::os::unix::Library;

use crate::dlopen::AbiCheck;

/// Required C API symbols exported by `libnixl_capi.so` for [`super::RELEASE`].
pub(crate) const REQUIRED_SYMBOLS: &[&str] = &[
    "nixl_capi_create_agent",
    "nixl_capi_destroy_agent",
    "nixl_capi_get_local_md",
    "nixl_capi_load_remote_md",
    "nixl_capi_invalidate_remote_md",
    "nixl_capi_get_plugin_params",
    "nixl_capi_destroy_mem_list",
    "nixl_capi_destroy_params",
    "nixl_capi_params_add",
    "nixl_capi_create_backend",
    "nixl_capi_destroy_backend",
    "nixl_capi_create_reg_dlist",
    "nixl_capi_destroy_reg_dlist",
    "nixl_capi_reg_dlist_add_desc",
    "nixl_capi_register_mem",
    "nixl_capi_deregister_mem",
    "nixl_capi_create_xfer_dlist",
    "nixl_capi_destroy_xfer_dlist",
    "nixl_capi_xfer_dlist_add_desc",
    "nixl_capi_create_xfer_req",
    "nixl_capi_post_xfer_req",
    "nixl_capi_get_xfer_status",
    "nixl_capi_release_xfer_req",
    "nixl_capi_destroy_xfer_req",
];

/// C ABI layout invariants for types passed to `libnixl_capi.so` on LP64 Linux.
pub(crate) const ABI_CHECKS: &[AbiCheck] = &[
    AbiCheck {
        name: "nixl_capi_status_t",
        actual_size: std::mem::size_of::<Status>(),
        expected_size: 4,
        actual_align: std::mem::align_of::<Status>(),
        expected_align: 4,
    },
    AbiCheck {
        name: "nixl_capi_mem_type_t",
        actual_size: std::mem::size_of::<MemType>(),
        expected_size: 4,
        actual_align: std::mem::align_of::<MemType>(),
        expected_align: 4,
    },
    AbiCheck {
        name: "nixl_capi_xfer_op_t",
        actual_size: std::mem::size_of::<XferOp>(),
        expected_size: 4,
        actual_align: std::mem::align_of::<XferOp>(),
        expected_align: 4,
    },
    AbiCheck {
        name: "nixl_capi_handle_t",
        actual_size: std::mem::size_of::<Handle>(),
        expected_size: 8,
        actual_align: std::mem::align_of::<Handle>(),
        expected_align: 8,
    },
];

/// `nixl_capi_status_t`.
pub(crate) type Status = c_int;
pub(crate) const SUCCESS: Status = 0;
pub(crate) const IN_PROG: Status = 1;

/// `nixl_capi_mem_type_t`.
pub(crate) type MemType = c_int;
pub(crate) const MEM_DRAM: MemType = 0;
pub(crate) const MEM_VRAM: MemType = 1;

/// `nixl_capi_xfer_op_t`.
pub(crate) type XferOp = c_int;
pub(crate) const XFER_OP_READ: XferOp = 0;
pub(crate) const XFER_OP_WRITE: XferOp = 1;

/// Every handle type of the C API (`nixl_capi_agent_t`,
/// `nixl_capi_reg_dlist_t`, ...): a pointer to a structure the library
/// owns.
pub(crate) type Handle = *mut c_void;

/// The entry points, resolved once from the loaded library, which stays
/// loaded for the process's life.
pub(crate) struct Api {
    pub(crate) create_agent: unsafe extern "C" fn(*const c_char, *mut Handle) -> Status,
    pub(crate) destroy_agent: unsafe extern "C" fn(Handle) -> Status,
    pub(crate) get_local_md: unsafe extern "C" fn(Handle, *mut *mut c_void, *mut usize) -> Status,
    pub(crate) load_remote_md:
        unsafe extern "C" fn(Handle, *const c_void, usize, *mut *mut c_char) -> Status,
    pub(crate) invalidate_remote_md: unsafe extern "C" fn(Handle, *const c_char) -> Status,
    pub(crate) get_plugin_params:
        unsafe extern "C" fn(Handle, *const c_char, *mut Handle, *mut Handle) -> Status,
    pub(crate) destroy_mem_list: unsafe extern "C" fn(Handle) -> Status,
    pub(crate) destroy_params: unsafe extern "C" fn(Handle) -> Status,
    pub(crate) params_add: unsafe extern "C" fn(Handle, *const c_char, *const c_char) -> Status,
    pub(crate) create_backend:
        unsafe extern "C" fn(Handle, *const c_char, Handle, *mut Handle) -> Status,
    pub(crate) destroy_backend: unsafe extern "C" fn(Handle) -> Status,
    pub(crate) create_reg_dlist: unsafe extern "C" fn(MemType, *mut Handle) -> Status,
    pub(crate) destroy_reg_dlist: unsafe extern "C" fn(Handle) -> Status,
    pub(crate) reg_dlist_add_desc:
        unsafe extern "C" fn(Handle, usize, usize, u64, *const c_void, usize) -> Status,
    pub(crate) register_mem: unsafe extern "C" fn(Handle, Handle, Handle) -> Status,
    pub(crate) deregister_mem: unsafe extern "C" fn(Handle, Handle, Handle) -> Status,
    pub(crate) create_xfer_dlist: unsafe extern "C" fn(MemType, *mut Handle) -> Status,
    pub(crate) destroy_xfer_dlist: unsafe extern "C" fn(Handle) -> Status,
    pub(crate) xfer_dlist_add_desc: unsafe extern "C" fn(Handle, usize, usize, u64) -> Status,
    pub(crate) create_xfer_req: unsafe extern "C" fn(
        Handle,
        XferOp,
        Handle,
        Handle,
        *const c_char,
        *mut Handle,
        Handle,
    ) -> Status,
    pub(crate) post_xfer_req: unsafe extern "C" fn(Handle, Handle, Handle) -> Status,
    pub(crate) get_xfer_status: unsafe extern "C" fn(Handle, Handle) -> Status,
    pub(crate) release_xfer_req: unsafe extern "C" fn(Handle, Handle) -> Status,
    pub(crate) destroy_xfer_req: unsafe extern "C" fn(Handle) -> Status,
}

/// Resolves `$name` from `$library` as the type of the field it fills.
macro_rules! entry {
    ($library:expr, $name:literal) => {{
        // SAFETY: the field's type is the function's signature in the
        // release's `wrapper.h`; the library stays loaded for the process's
        // life, so the pointer never dangles.
        let symbol = unsafe { $library.get(concat!($name, "\0").as_bytes()) }
            .map_err(|error| format!("{}: {error}", $name))?;
        *symbol
    }};
}

impl Api {
    /// Resolves every entry point from `library`, naming the first that is
    /// missing.
    pub(crate) fn resolve(library: &Library) -> Result<Self, String> {
        Ok(Self {
            create_agent: entry!(library, "nixl_capi_create_agent"),
            destroy_agent: entry!(library, "nixl_capi_destroy_agent"),
            get_local_md: entry!(library, "nixl_capi_get_local_md"),
            load_remote_md: entry!(library, "nixl_capi_load_remote_md"),
            invalidate_remote_md: entry!(library, "nixl_capi_invalidate_remote_md"),
            get_plugin_params: entry!(library, "nixl_capi_get_plugin_params"),
            destroy_mem_list: entry!(library, "nixl_capi_destroy_mem_list"),
            destroy_params: entry!(library, "nixl_capi_destroy_params"),
            params_add: entry!(library, "nixl_capi_params_add"),
            create_backend: entry!(library, "nixl_capi_create_backend"),
            destroy_backend: entry!(library, "nixl_capi_destroy_backend"),
            create_reg_dlist: entry!(library, "nixl_capi_create_reg_dlist"),
            destroy_reg_dlist: entry!(library, "nixl_capi_destroy_reg_dlist"),
            reg_dlist_add_desc: entry!(library, "nixl_capi_reg_dlist_add_desc"),
            register_mem: entry!(library, "nixl_capi_register_mem"),
            deregister_mem: entry!(library, "nixl_capi_deregister_mem"),
            create_xfer_dlist: entry!(library, "nixl_capi_create_xfer_dlist"),
            destroy_xfer_dlist: entry!(library, "nixl_capi_destroy_xfer_dlist"),
            xfer_dlist_add_desc: entry!(library, "nixl_capi_xfer_dlist_add_desc"),
            create_xfer_req: entry!(library, "nixl_capi_create_xfer_req"),
            post_xfer_req: entry!(library, "nixl_capi_post_xfer_req"),
            get_xfer_status: entry!(library, "nixl_capi_get_xfer_status"),
            release_xfer_req: entry!(library, "nixl_capi_release_xfer_req"),
            destroy_xfer_req: entry!(library, "nixl_capi_destroy_xfer_req"),
        })
    }
}

unsafe extern "C" {
    /// The C library's `free`, which releases the buffers the C API
    /// allocates for its caller (metadata, agent names).
    pub(crate) fn free(pointer: *mut c_void);
}
