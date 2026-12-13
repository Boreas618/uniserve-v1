//! The `libcuda.so.1` symbol table, resolved once per process.
//!
//! The NVIDIA driver package installs the driver under its stable system soname, which is opened
//! by that name; no toolkit or user path is involved. Every entry point is resolved when the table
//! is first needed and `cuInit` runs once. A driver whose CUDA version (`cuDriverGetVersion`) is
//! older than the `cuda.h` the bindings are generated from ([`sys::CUDA_VERSION`]) is refused with
//! [`Error::Version`]: every entry point of the table is one that release provides, so none is
//! optional.
//!
//! The structures and constants passed to the driver are the generated ones of
//! [`crate::sys::cuda`]; this module only adds their constructors.

use std::ffi::{CStr, c_char, c_void};
use std::marker::PhantomData;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, OnceLock};

use libloading::Library;

use crate::Background;
use crate::sys::cuda as sys;
use crate::{Error, Result};

pub(crate) type Handle = *mut c_void;
pub(crate) type CuResult = sys::CUresult;
pub(crate) type HostFn = unsafe extern "C" fn(Handle);

pub(crate) const LIBCUDA: &str = "libcuda.so.1";

/// `CUdevResourceType::CU_DEV_RESOURCE_TYPE_SM`.
const CU_DEV_RESOURCE_TYPE_SM: u32 = 1;

/// `CUgreenCtxCreate_flags::CU_GREEN_CTX_DEFAULT_STREAM` (required by `cuGreenCtxCreate`).
const CU_GREEN_CTX_DEFAULT_STREAM: u32 = 0x1;

/// `CUdevSmResource`: SM partition metadata returned by `cuDeviceGetDevResource` and
/// `cuDevSmResourceSplitByCount` (CUDA 12.4+ / 13.0 ABI).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
struct CuDevSmResource {
    sm_count: u32,
    min_sm_partition_size: u32,
    sm_coscheduled_alignment: u32,
}

/// `CUdevResource_v1` (144 bytes, 4-byte aligned, `sm` at offset 96; verified against CUDA 13.0
/// `cuda.h` `RESOURCE_ABI_VERSION=1`, `RESOURCE_ABI_EXTERNAL_BYTES=48`).
#[repr(C)]
#[derive(Clone, Copy)]
struct CuDevResource {
    kind: u32,
    internal_padding: [u8; 92],
    sm: CuDevSmResource,
    external_padding: [u8; 48 - std::mem::size_of::<CuDevSmResource>()],
}

impl Default for CuDevResource {
    fn default() -> Self {
        Self {
            kind: 0,
            internal_padding: [0; 92],
            sm: CuDevSmResource::default(),
            external_padding: [0; 48 - std::mem::size_of::<CuDevSmResource>()],
        }
    }
}

/// `CU_MULTICAST_GRANULARITY_MINIMUM`.
pub(crate) const CU_MULTICAST_GRANULARITY_MINIMUM: u32 = 0;

/// CUDA 13 `CUmulticastObjectProp` layout (32 bytes on LP64).
#[repr(C)]
#[derive(Clone, Copy, Default)]
pub(crate) struct CuMulticastObjectProp {
    pub(crate) num_devices: u32,
    pub(crate) _pad: u32,
    pub(crate) size: usize,
    pub(crate) handle_types: u64,
    pub(crate) flags: u64,
}

/// Optional NVSwitch multicast driver entry points (CUDA 12.1+ / 13.0). Resolved dynamically
/// alongside [`Driver`] from the single loaded `libcuda.so.1` handle.
struct MulticastApi {
    get_granularity:
        unsafe extern "C" fn(*mut usize, *const CuMulticastObjectProp, u32) -> CuResult,
    create: unsafe extern "C" fn(*mut u64, *const CuMulticastObjectProp) -> CuResult,
    add_device: unsafe extern "C" fn(u64, i32) -> CuResult,
    bind_mem: unsafe extern "C" fn(u64, usize, u64, usize, usize, u64) -> CuResult,
    unbind: unsafe extern "C" fn(u64, i32, usize, usize) -> CuResult,
}

impl MulticastApi {
    fn resolve(library: &Library) -> Option<Self> {
        // SAFETY: every signature matches CUDA 13 `<cuda.h>` multicast APIs; function pointers
        // remain valid for the lifetime of `Driver::_library`.
        unsafe {
            Some(Self {
                get_granularity: optional_symbol(library, "cuMulticastGetGranularity")?,
                create: optional_symbol(library, "cuMulticastCreate")?,
                add_device: optional_symbol(library, "cuMulticastAddDevice")?,
                bind_mem: optional_symbol(library, "cuMulticastBindMem")?,
                unbind: optional_symbol(library, "cuMulticastUnbind")?,
            })
        }
    }
}

/// Optional CUDA Green Context driver entry points (CUDA 12.4+ / 13.0). Resolved dynamically via
/// `libcuda.so.1` so older drivers and non-CUDA environments degrade gracefully to `None`.
struct GreenCtxApi {
    device_get_dev_resource: unsafe extern "C" fn(i32, *mut CuDevResource, u32) -> CuResult,
    dev_sm_resource_split_by_count: unsafe extern "C" fn(
        *mut CuDevResource,
        *mut u32,
        *const CuDevResource,
        *mut CuDevResource,
        u32,
        u32,
    ) -> CuResult,
    dev_resource_generate_desc:
        unsafe extern "C" fn(*mut Handle, *mut CuDevResource, u32) -> CuResult,
    green_ctx_create: unsafe extern "C" fn(*mut Handle, Handle, i32, u32) -> CuResult,
    green_ctx_destroy: unsafe extern "C" fn(Handle) -> CuResult,
    green_ctx_stream_create: unsafe extern "C" fn(*mut Handle, Handle, u32, i32) -> CuResult,
}

impl GreenCtxApi {
    fn resolve(library: &Library) -> Option<Self> {
        // SAFETY: every signature matches the CUDA 13.0 `cuda.h` Green Context C prototype;
        // function pointers remain valid for the lifetime of `Driver::_library`.
        unsafe {
            Some(Self {
                device_get_dev_resource: optional_symbol(library, "cuDeviceGetDevResource")?,
                dev_sm_resource_split_by_count: optional_symbol(
                    library,
                    "cuDevSmResourceSplitByCount",
                )?,
                dev_resource_generate_desc: optional_symbol(library, "cuDevResourceGenerateDesc")?,
                green_ctx_create: optional_symbol(library, "cuGreenCtxCreate")?,
                green_ctx_destroy: optional_symbol(library, "cuGreenCtxDestroy")?,
                green_ctx_stream_create: optional_symbol(library, "cuGreenCtxStreamCreate")?,
            })
        }
    }
}

/// `CUgraphExecUpdateResultInfo`: what `cuGraphExecUpdate` reports beside its status, the update's
/// result and the nodes it failed at.
#[repr(C)]
pub(crate) struct ExecUpdateInfo {
    /// The `CUgraphExecUpdateResult`; zero (`CU_GRAPH_EXEC_UPDATE_SUCCESS`) on success.
    pub(crate) result: u32,
    pub(crate) error_node: Handle,
    pub(crate) error_from_node: Handle,
}

/// What a refused driver is told to install: the NVIDIA driver of the CUDA release the bindings
/// are generated from, or a later one.
const DRIVER_PACKAGE: &str = "the NVIDIA driver of CUDA 13.0 or later";

impl sys::CUmemLocation {
    /// The storage of the device `ordinal`.
    pub(crate) fn device(ordinal: i32) -> Self {
        Self {
            type_: sys::CU_MEM_LOCATION_TYPE_DEVICE,
            id: ordinal,
        }
    }
}

impl sys::CUmemAllocationProp {
    /// Device-resident physical storage of the device `ordinal`, exportable as `handle_types`.
    /// The Windows metadata and the allocation flags stay zero.
    pub(crate) fn device(ordinal: i32, handle_types: sys::CUmemAllocationHandleType) -> Self {
        Self {
            type_: sys::CU_MEM_ALLOCATION_TYPE_PINNED,
            requestedHandleTypes: handle_types,
            location: sys::CUmemLocation::device(ordinal),
            ..Self::default()
        }
    }
}

impl sys::CUmemAccessDesc {
    /// The device `ordinal`'s access to a mapping, with `CU_MEM_ACCESS_FLAGS_PROT_*` `flags`.
    pub(crate) fn device(ordinal: i32, flags: sys::CUmemAccess_flags) -> Self {
        Self {
            location: sys::CUmemLocation::device(ordinal),
            flags,
        }
    }
}

/// Declares the driver table: plain metadata/query entry points remain direct function pointers,
/// blocking GPU-completion waits (`cuStreamSynchronize`, `cuEventSynchronize`) route through
/// `crate::observability::cuda_sync_call`, heavy driver/RM entry points route through
/// `crate::observability::cuda_call`, and resource-mutating/graph/capture/launch entry points
/// require a live typed [`crate::driver_gate::GateGuard`] reference at compile time so bypassing
/// `&Reclaim`/`&Background` capabilities or lock-order gates is a compile error.
macro_rules! driver_table {
    (
        plain {
            $($pfield:ident = $psymbol:literal: fn($($parg:ty),* $(,)?);)*
        }
        private {
            $($rfield:ident = $rsymbol:literal: fn($($rarg:ty),* $(,)?);)*
        }
        sync {
            $($sfield:ident = $ssymbol:literal: fn($($sarg:ident: $sarg_ty:ty),* $(,)?);)*
        }
        timed {
            $($tfield:ident = $tsymbol:literal: fn($($targ:ident: $targ_ty:ty),* $(,)?);)*
        }
        driver_gated {
            $($dfield:ident = $dsymbol:literal: fn($($darg:ident: $darg_ty:ty),* $(,)?);)*
        }
        graph_gated {
            $($gfield:ident = $gsymbol:literal: fn($($garg:ident: $garg_ty:ty),* $(,)?);)*
        }
        capture_gated {
            $($cfield:ident = $csymbol:literal: fn($($carg:ident: $carg_ty:ty),* $(,)?);)*
        }
        launch_gated {
            $($lfield:ident = $lsymbol:literal: fn($($larg:ident: $larg_ty:ty),* $(,)?);)*
        }
    ) => {
        pub(crate) struct Driver {
            $(pub(crate) $pfield: unsafe extern "C" fn($($parg),*) -> CuResult,)*
            $($rfield: unsafe extern "C" fn($($rarg),*) -> CuResult,)*
            $($sfield: unsafe extern "C" fn($($sarg_ty),*) -> CuResult,)*
            $($tfield: unsafe extern "C" fn($($targ_ty),*) -> CuResult,)*
            $($dfield: unsafe extern "C" fn($($darg_ty),*) -> CuResult,)*
            $($gfield: unsafe extern "C" fn($($garg_ty),*) -> CuResult,)*
            $($cfield: unsafe extern "C" fn($($carg_ty),*) -> CuResult,)*
            $($lfield: unsafe extern "C" fn($($larg_ty),*) -> CuResult,)*
            /// Optional CUDA Green Context symbols (present on CUDA 12.4+ / 13.0 drivers).
            green_ctx: Option<GreenCtxApi>,
            /// Optional NVSwitch multicast symbols (present on CUDA 12.1+ / 13.0 drivers).
            multicast: Option<MulticastApi>,
            // Declared last: the library outlives every copied function pointer.
            _library: Library,
        }

        impl Driver {
            fn resolve(library: Library) -> Result<Self> {
                // SAFETY: every signature matches the CUDA 13 `cuda.h`
                // prototype of the named, versioned entry point.
                unsafe {
                    let green_ctx = GreenCtxApi::resolve(&library);
                    let multicast = MulticastApi::resolve(&library);
                    Ok(Self {
                        $($pfield: symbol(&library, $psymbol)?,)*
                        $($rfield: symbol(&library, $rsymbol)?,)*
                        $($sfield: symbol(&library, $ssymbol)?,)*
                        $($tfield: symbol(&library, $tsymbol)?,)*
                        $($dfield: symbol(&library, $dsymbol)?,)*
                        $($gfield: symbol(&library, $gsymbol)?,)*
                        $($cfield: symbol(&library, $csymbol)?,)*
                        $($lfield: symbol(&library, $lsymbol)?,)*
                        green_ctx,
                        multicast,
                        _library: library,
                    })
                }
            }

            $(
                #[track_caller]
                #[inline]
                pub(crate) unsafe fn $sfield(&self, $($sarg: $sarg_ty),*) -> CuResult {
                    crate::observability::cuda_sync_call($ssymbol, || {
                        // SAFETY: caller upholds the CUDA driver FFI contract of `$ssymbol`.
                        unsafe { (self.$sfield)($($sarg),*) }
                    })
                }
            )*

            $(
                #[track_caller]
                #[inline]
                pub(crate) unsafe fn $tfield(&self, $($targ: $targ_ty),*) -> CuResult {
                    crate::observability::cuda_call($tsymbol, || {
                        // SAFETY: caller upholds the CUDA driver FFI contract of `$tsymbol`.
                        unsafe { (self.$tfield)($($targ),*) }
                    })
                }
            )*

            $(
                #[track_caller]
                #[inline]
                pub(crate) unsafe fn $dfield(
                    &self,
                    _gate: &crate::driver_gate::DriverOpGuard,
                    $($darg: $darg_ty),*
                ) -> CuResult {
                    crate::observability::cuda_call($dsymbol, || {
                        // SAFETY: caller holds a live `DriverOpGuard` and upholds `$dsymbol`.
                        unsafe { (self.$dfield)($($darg),*) }
                    })
                }
            )*

            $(
                #[track_caller]
                #[inline]
                pub(crate) unsafe fn $gfield(
                    &self,
                    _gate: (
                        &crate::driver_gate::GraphDriverGuard,
                        &crate::driver_gate::DriverOpGuard,
                    ),
                    $($garg: $garg_ty),*
                ) -> CuResult {
                    crate::observability::cuda_call($gsymbol, || {
                        // SAFETY: caller holds both `GraphDriverGuard` and `DriverOpGuard` and
                        // upholds `$gsymbol`.
                        unsafe { (self.$gfield)($($garg),*) }
                    })
                }
            )*

            $(
                #[track_caller]
                #[inline]
                pub(crate) unsafe fn $cfield(
                    &self,
                    _gate: &crate::driver_gate::CaptureGuard,
                    $($carg: $carg_ty),*
                ) -> CuResult {
                    crate::observability::cuda_call($csymbol, || {
                        // SAFETY: caller holds a live `CaptureGuard` and upholds `$csymbol`.
                        unsafe { (self.$cfield)($($carg),*) }
                    })
                }
            )*

            $(
                #[track_caller]
                #[inline]
                pub(crate) unsafe fn $lfield(
                    &self,
                    _gate: &crate::driver_gate::GraphLaunchGuard,
                    $($larg: $larg_ty),*
                ) -> CuResult {
                    crate::observability::cuda_call($lsymbol, || {
                        // SAFETY: caller holds a live `GraphLaunchGuard` and upholds `$lsymbol`.
                        unsafe { (self.$lfield)($($larg),*) }
                    })
                }
            )*
        }
    };
}

driver_table! {
    plain {
        init = "cuInit": fn(u32);
        driver_get_version = "cuDriverGetVersion": fn(*mut i32);
        device_get = "cuDeviceGet": fn(*mut i32, i32);
        device_get_count = "cuDeviceGetCount": fn(*mut i32);
        device_get_attribute = "cuDeviceGetAttribute": fn(*mut i32, sys::CUdevice_attribute, i32);
        device_get_uuid = "cuDeviceGetUuid_v2": fn(*mut sys::CUuuid, i32);
        device_get_name = "cuDeviceGetName": fn(*mut c_char, i32, i32);
        device_can_access_peer = "cuDeviceCanAccessPeer": fn(*mut i32, i32, i32);
        get_error_name = "cuGetErrorName": fn(CuResult, *mut *const c_char);
        get_error_string = "cuGetErrorString": fn(CuResult, *mut *const c_char);
        primary_ctx_retain = "cuDevicePrimaryCtxRetain": fn(*mut Handle, i32);
        primary_ctx_release = "cuDevicePrimaryCtxRelease_v2": fn(i32);
        primary_ctx_get_state = "cuDevicePrimaryCtxGetState": fn(i32, *mut u32, *mut i32);
        primary_ctx_reset = "cuDevicePrimaryCtxReset_v2": fn(i32);
        ctx_push = "cuCtxPushCurrent_v2": fn(Handle);
        ctx_pop = "cuCtxPopCurrent_v2": fn(*mut Handle);
        ctx_get_stream_priority_range = "cuCtxGetStreamPriorityRange": fn(*mut i32, *mut i32);
        thread_exchange_capture_mode = "cuThreadExchangeStreamCaptureMode": fn(
            *mut sys::CUstreamCaptureMode,
        );

        stream_create_with_priority = "cuStreamCreateWithPriority": fn(*mut Handle, u32, i32);
        stream_get_priority = "cuStreamGetPriority": fn(Handle, *mut i32);
        stream_is_capturing = "cuStreamIsCapturing": fn(Handle, *mut sys::CUstreamCaptureStatus);
        stream_query = "cuStreamQuery": fn(Handle);
        stream_destroy = "cuStreamDestroy_v2": fn(Handle);
        stream_wait_event = "cuStreamWaitEvent": fn(Handle, Handle, u32);
        stream_write_value32 = "cuStreamWriteValue32_v2": fn(Handle, u64, u32, u32);
        stream_wait_value32 = "cuStreamWaitValue32_v2": fn(Handle, u64, u32, u32);
        launch_host_func = "cuLaunchHostFunc": fn(Handle, HostFn, Handle);
        device_get_graph_mem_attribute = "cuDeviceGetGraphMemAttribute": fn(i32, u32, *mut c_void);

        event_create = "cuEventCreate": fn(*mut Handle, u32);
        event_record_with_flags = "cuEventRecordWithFlags": fn(Handle, Handle, u32);
        event_query = "cuEventQuery": fn(Handle);
        event_elapsed_time = "cuEventElapsedTime_v2": fn(*mut f32, Handle, Handle);
        event_destroy = "cuEventDestroy_v2": fn(Handle);

        device_total_mem = "cuDeviceTotalMem_v2": fn(*mut usize, i32);
        mem_host_get_device_pointer = "cuMemHostGetDevicePointer_v2": fn(*mut u64, Handle, u32);
        mem_get_allocation_granularity = "cuMemGetAllocationGranularity": fn(
            *mut usize, *const sys::CUmemAllocationProp, sys::CUmemAllocationGranularity_flags,
        );
        mem_retain_allocation_handle = "cuMemRetainAllocationHandle": fn(*mut u64, Handle);

        library_get_kernel = "cuLibraryGetKernel": fn(*mut Handle, Handle, *const c_char);
        kernel_get_function = "cuKernelGetFunction": fn(*mut Handle, Handle);

        launch_kernel_ex = "cuLaunchKernelEx": fn(
            *const sys::CUlaunchConfig, Handle, *mut *mut c_void, *mut *mut c_void,
        );
        func_set_attribute = "cuFuncSetAttribute": fn(Handle, sys::CUfunction_attribute, i32);
        occupancy_max_active_blocks_per_multiprocessor =
            "cuOccupancyMaxActiveBlocksPerMultiprocessor": fn(*mut i32, Handle, i32, usize);

        stream_get_capture_info = "cuStreamGetCaptureInfo_v3": fn(
            Handle, *mut sys::CUstreamCaptureStatus, *mut u64, *mut Handle, *mut *const Handle,
            *mut *const sys::CUgraphEdgeData, *mut usize,
        );
        stream_update_capture_dependencies = "cuStreamUpdateCaptureDependencies_v2": fn(
            Handle, *mut Handle, *const sys::CUgraphEdgeData, usize, u32,
        );
        graph_add_empty_node = "cuGraphAddEmptyNode": fn(*mut Handle, Handle, *const Handle, usize);
        graph_add_dependencies = "cuGraphAddDependencies_v2": fn(
            Handle, *const Handle, *const Handle, *const sys::CUgraphEdgeData, usize,
        );
        graph_get_nodes = "cuGraphGetNodes": fn(Handle, *mut Handle, *mut usize);
        graph_node_get_type = "cuGraphNodeGetType": fn(Handle, *mut sys::CUgraphNodeType);
        graph_node_find_in_clone = "cuGraphNodeFindInClone": fn(*mut Handle, Handle, Handle);
        graph_kernel_node_get_params = "cuGraphKernelNodeGetParams_v2": fn(
            Handle, *mut sys::CUDA_KERNEL_NODE_PARAMS,
        );
    }
    private {
        // The batch copy and library-load entry points take 8 raw C parameters and are exposed
        // solely through checked, stall-timed methods below (`memcpy_batch_async` /
        // `library_load_data`).
        memcpy_batch_async_fn = "cuMemcpyBatchAsync_v2": fn(
            *mut u64,
            *mut u64,
            *mut usize,
            usize,
            *mut sys::CUmemcpyAttributes,
            *mut usize,
            usize,
            Handle,
        );
        library_load_data_fn = "cuLibraryLoadData": fn(
            *mut Handle,
            *const c_void,
            *mut i32,
            *mut *mut c_void,
            u32,
            *mut i32,
            *mut *mut c_void,
            u32,
        );
    }
    sync {
        stream_synchronize = "cuStreamSynchronize": fn(stream: Handle);
        event_synchronize = "cuEventSynchronize": fn(event: Handle);
    }
    timed {
        graph_kernel_node_set_params = "cuGraphKernelNodeSetParams_v2": fn(
            node: Handle,
            params: *const sys::CUDA_KERNEL_NODE_PARAMS,
        );

        mem_get_info = "cuMemGetInfo_v2": fn(free: *mut usize, total: *mut usize);
        mem_export_to_shareable_handle = "cuMemExportToShareableHandle": fn(
            shareable: Handle,
            handle: u64,
            handle_type: sys::CUmemAllocationHandleType,
            flags: u64,
        );
        mem_import_from_shareable_handle = "cuMemImportFromShareableHandle": fn(
            handle: *mut u64,
            os_handle: Handle,
            handle_type: sys::CUmemAllocationHandleType,
        );

        memcpy_async = "cuMemcpyAsync": fn(dst: u64, src: u64, bytes: usize, stream: Handle);
        memset_d8_async = "cuMemsetD8Async": fn(dst: u64, val: u8, count: usize, stream: Handle);
        memset_d16_async = "cuMemsetD16Async": fn(dst: u64, val: u16, count: usize, stream: Handle);
        memset_d32_async = "cuMemsetD32Async": fn(dst: u64, val: u32, count: usize, stream: Handle);
        memset_d2d32_async = "cuMemsetD2D32Async": fn(
            dst: u64,
            pitch: usize,
            val: u32,
            width: usize,
            height: usize,
            stream: Handle,
        );
        // The 3D batch copy, in its CUDA 13 `_v2` form (no failure index).
        memcpy_3d_batch_async = "cuMemcpy3DBatchAsync_v2": fn(
            count: usize,
            ops: *mut sys::CUDA_MEMCPY3D_BATCH_OP,
            flags: u64,
            stream: Handle,
        );
        // One pitched copy between unified addresses, for copies with a host end.
        memcpy_2d_async = "cuMemcpy2DAsync_v2": fn(
            copy: *const sys::CUDA_MEMCPY2D,
            stream: Handle,
        );
        // Cross-context peer access & P2P copies (1D and 2D/3D strided).
        ctx_enable_peer_access = "cuCtxEnablePeerAccess": fn(peer_ctx: Handle, flags: u32);
        memcpy_peer_async = "cuMemcpyPeerAsync": fn(
            dst_device: u64,
            dst_context: Handle,
            src_device: u64,
            src_context: Handle,
            byte_count: usize,
            stream: Handle,
        );
        memcpy_3d_peer_async = "cuMemcpy3DPeerAsync": fn(
            copy: *const sys::CUDA_MEMCPY3D_PEER,
            stream: Handle,
        );
    }
    driver_gated {
        device_graph_mem_trim = "cuDeviceGraphMemTrim": fn(device: i32);

        mem_alloc = "cuMemAlloc_v2": fn(ptr: *mut u64, bytes: usize);
        mem_free = "cuMemFree_v2": fn(ptr: u64);
        mem_host_alloc = "cuMemHostAlloc": fn(ptr: *mut Handle, bytes: usize, flags: u32);
        mem_free_host = "cuMemFreeHost": fn(ptr: Handle);
        mem_host_register = "cuMemHostRegister_v2": fn(ptr: Handle, bytes: usize, flags: u32);
        mem_host_unregister = "cuMemHostUnregister": fn(ptr: Handle);

        mem_create = "cuMemCreate": fn(
            handle: *mut u64,
            bytes: usize,
            prop: *const sys::CUmemAllocationProp,
            flags: u64,
        );
        mem_release = "cuMemRelease": fn(handle: u64);
        mem_address_reserve = "cuMemAddressReserve": fn(
            ptr: *mut u64,
            bytes: usize,
            alignment: usize,
            addr: u64,
            flags: u64,
        );
        mem_address_free = "cuMemAddressFree": fn(ptr: u64, bytes: usize);
        mem_map = "cuMemMap": fn(
            ptr: u64,
            bytes: usize,
            offset: usize,
            handle: u64,
            flags: u64,
        );
        mem_unmap = "cuMemUnmap": fn(ptr: u64, bytes: usize);
        mem_set_access = "cuMemSetAccess": fn(
            ptr: u64,
            bytes: usize,
            desc: *const sys::CUmemAccessDesc,
            count: usize,
        );

        library_unload = "cuLibraryUnload": fn(library: Handle);
    }
    graph_gated {
        graph_instantiate = "cuGraphInstantiateWithFlags": fn(
            out: *mut Handle,
            graph: Handle,
            flags: u64,
        );
        graph_exec_destroy = "cuGraphExecDestroy": fn(exec: Handle);
        graph_exec_update = "cuGraphExecUpdate_v2": fn(
            exec: Handle,
            graph: Handle,
            info: *mut ExecUpdateInfo,
        );
        graph_destroy = "cuGraphDestroy": fn(graph: Handle);
        graph_clone = "cuGraphClone": fn(out: *mut Handle, graph: Handle);
    }
    capture_gated {
        stream_begin_capture = "cuStreamBeginCapture_v2": fn(
            stream: Handle,
            mode: sys::CUstreamCaptureMode,
        );
        stream_end_capture = "cuStreamEndCapture": fn(stream: Handle, graph: *mut Handle);
    }
    launch_gated {
        graph_launch = "cuGraphLaunch": fn(exec: Handle, stream: Handle);
    }
}

impl Driver {
    /// Submits one single-attribute `cuMemcpyBatchAsync_v2` batch with stall attribution and
    /// slice-length validation.
    ///
    /// # Safety
    /// Caller upholds the `cuMemcpyBatchAsync_v2` contract for every device range in
    /// `(dsts, srcs, sizes)` on `stream`.
    #[track_caller]
    #[inline]
    pub(crate) unsafe fn memcpy_batch_async(
        &self,
        dsts: &[u64],
        srcs: &[u64],
        sizes: &[usize],
        attr: &mut sys::CUmemcpyAttributes,
        stream: Handle,
    ) -> CuResult {
        assert!(
            dsts.len() == sizes.len() && srcs.len() == sizes.len(),
            "cuMemcpyBatchAsync_v2 slice length mismatch (dsts={}, srcs={}, sizes={})",
            dsts.len(),
            srcs.len(),
            sizes.len()
        );
        let mut first = 0_usize;
        crate::observability::cuda_call("cuMemcpyBatchAsync_v2", || {
            // SAFETY: lengths match `sizes.len()`; the driver reads the host arrays during the
            // call without retaining them; `attr` and `first` are valid single-element storage.
            unsafe {
                (self.memcpy_batch_async_fn)(
                    dsts.as_ptr().cast_mut(),
                    srcs.as_ptr().cast_mut(),
                    sizes.as_ptr().cast_mut(),
                    sizes.len(),
                    attr,
                    &mut first,
                    1,
                    stream,
                )
            }
        })
    }

    /// Loads one cubin or NUL-terminated PTX image via `cuLibraryLoadData` (no JIT/library
    /// options) with stall attribution.
    ///
    /// # Safety
    /// `library` must be writable and `code` must point to a valid cubin or NUL-terminated PTX
    /// image live for the duration of the call.
    #[track_caller]
    #[inline]
    pub(crate) unsafe fn library_load_data(
        &self,
        library: *mut Handle,
        code: *const c_void,
    ) -> CuResult {
        crate::observability::cuda_call("cuLibraryLoadData", || {
            // SAFETY: caller upholds `cuLibraryLoadData` pointer contracts; zero JIT/library
            // options are supplied.
            unsafe {
                (self.library_load_data_fn)(
                    library,
                    code,
                    std::ptr::null_mut(),
                    std::ptr::null_mut(),
                    0,
                    std::ptr::null_mut(),
                    std::ptr::null_mut(),
                    0,
                )
            }
        })
    }
}

/// Resolves one entry point of `libcuda.so.1`.
///
/// # Safety
/// `T` must be the function-pointer type of the named symbol's C prototype.
unsafe fn symbol<T: Copy>(library: &Library, name: &'static str) -> Result<T> {
    // SAFETY: forwarded from the caller; the pointer is copied out while the
    // library is alive and the table keeps the library alive with it.
    unsafe { library.get::<T>(name.as_bytes()) }
        .map(|symbol| *symbol)
        .map_err(|source| Error::Symbol {
            library: LIBCUDA,
            symbol: name,
            source: Arc::new(source),
        })
}

/// Resolves one optional entry point of `libcuda.so.1`, returning `None` when absent.
///
/// # Safety
/// `T` must be the function-pointer type of the named symbol's C prototype.
unsafe fn optional_symbol<T: Copy>(library: &Library, name: &'static str) -> Option<T> {
    // SAFETY: forwarded from the caller; the pointer is copied out while the
    // library is alive and the table keeps the library alive with it.
    unsafe { library.get::<T>(name.as_bytes()) }
        .ok()
        .map(|symbol| *symbol)
}

/// The process driver table, set by the first [`driver`] call.
static DRIVER: OnceLock<Result<Driver>> = OnceLock::new();

/// Returns the process driver table, loading it, running `cuInit` and checking the driver's CUDA
/// version on first use. A failed load is cached and returned to every caller.
///
/// A process whose `CUDA_VISIBLE_DEVICES` names no device ([`crate::DeviceId::none_visible`])
/// fails as `cuInit` would (`CUDA_ERROR_NO_DEVICE`) without loading the driver: `cuInit` opens
/// every GPU's device file of the host whatever the variable shows, so a process given no GPU
/// would touch the GPUs other processes own.
pub(crate) fn driver() -> Result<&'static Driver> {
    DRIVER
        .get_or_init(|| {
            if crate::DeviceId::none_visible() {
                return Err(Error::Driver {
                    call: "cuInit",
                    code: sys::CUDA_ERROR_NO_DEVICE as i32,
                    name: "CUDA_ERROR_NO_DEVICE",
                    message: "CUDA_VISIBLE_DEVICES names no device; the driver is not loaded",
                });
            }
            // SAFETY: loading libcuda runs only the driver's own initializers.
            let library = unsafe { Library::new(LIBCUDA) }.map_err(|source| Error::Load {
                library: LIBCUDA,
                source: Arc::new(source),
            })?;
            let driver = Driver::resolve(library)?;

            // SAFETY: cuInit takes flags by value and must be passed zero.
            let status = unsafe { (driver.init)(0) };
            driver.check(status, "cuInit")?;

            let mut version = 0;
            driver.check(
                // SAFETY: the driver writes one int to the local `version`.
                unsafe { (driver.driver_get_version)(&mut version) },
                "cuDriverGetVersion",
            )?;
            require_version(version)?;
            Ok(driver)
        })
        .as_ref()
        .map_err(Clone::clone)
}

/// Refuses a driver whose CUDA version is older than the `cuda.h` the bindings are generated
/// from. Both are CUDA version codes, `major * 1000 + minor * 10`, as `cuDriverGetVersion` and
/// `CUDA_VERSION` state them.
fn require_version(version: i32) -> Result<()> {
    let required = sys::CUDA_VERSION as i32;
    if version >= required {
        return Ok(());
    }
    Err(Error::Version {
        library: LIBCUDA,
        found: cuda_release(version),
        required: cuda_release(required),
        package: DRIVER_PACKAGE,
    })
}

/// A CUDA version code as its release, such as `CUDA 13.0` for 13000.
pub(crate) fn cuda_release(code: i32) -> String {
    format!("CUDA {}.{}", code / 1000, code % 1000 / 10)
}

/// Returns the process driver table if an earlier [`driver`] call loaded and
/// initialized it, without loading it otherwise.
pub(crate) fn initialized() -> Option<&'static Driver> {
    DRIVER.get().and_then(|driver| driver.as_ref().ok())
}

/// Where the crate's address reservations start: 4 TiB.
///
/// A reservation without an address hint takes the lowest free device addresses, which CUPTI's
/// range profiler also requires for its internal pass storage: occupying low addresses can cause
/// range-profiler initialization to fail (`CUPTI_ERROR_UNKNOWN`) regardless of total free memory.
/// Placing the crate's reservations from 4 TiB upward leaves the lower address range available to
/// the driver and CUPTI.
const RESERVATIONS_BASE: u64 = 1 << 42;

/// Where hinted reservations wrap back to [`RESERVATIONS_BASE`]: 128 TiB,
/// the top of a 47-bit user address space.
const RESERVATIONS_END: u64 = 1 << 47;

/// The hint of the next reservation: past the end of the last one.
static NEXT_RESERVATION: AtomicU64 = AtomicU64::new(RESERVATIONS_BASE);

/// Computes the next aligned virtual address hint for `span` bytes with `alignment`, wrapping
/// within `[RESERVATIONS_BASE, RESERVATIONS_END]` and returning `(0, RESERVATIONS_BASE)` (driver-
/// chosen placement) if `span` cannot fit in the hint window or any addition overflows.
fn next_reservation_hint(current: u64, span: u64, alignment: u64) -> (u64, u64) {
    let alignment = alignment.max(1);
    let aligned_base = match RESERVATIONS_BASE.checked_next_multiple_of(alignment) {
        Some(base) if base <= RESERVATIONS_END => base,
        _ => return (0, RESERVATIONS_BASE),
    };
    let try_start = current
        .checked_next_multiple_of(alignment)
        .filter(|&start| start >= RESERVATIONS_BASE)
        .and_then(|start| start.checked_add(span).map(|end| (start, end)))
        .filter(|&(_, end)| end <= RESERVATIONS_END);
    if let Some((start, end)) = try_start {
        return (start, end);
    }
    match aligned_base
        .checked_add(span)
        .filter(|&end| end <= RESERVATIONS_END)
    {
        Some(end) => (aligned_base, end),
        None => (0, RESERVATIONS_BASE),
    }
}

/// Reserves `bytes` of device addresses aligned to `alignment` (both
/// multiples of the allocation granularity), hinted past the last such
/// reservation from [`RESERVATIONS_BASE`] on; returns the range's base. The
/// hint is a preference: the driver places a range whose hinted addresses
/// are taken (by a reservation of another library) wherever it has room.
///
/// # Errors
///
/// Fails when the driver cannot reserve the range anywhere.
pub(crate) fn reserve_addresses(
    background: &Background,
    driver: &Driver,
    bytes: usize,
    alignment: usize,
) -> Result<u64> {
    let alignment = alignment.max(1) as u64;
    let span = bytes as u64;
    let mut hint = 0;
    let _ = NEXT_RESERVATION.try_update(Ordering::Relaxed, Ordering::Relaxed, |next| {
        let (chosen, updated) = next_reservation_hint(next, span, alignment);
        hint = chosen;
        Some(updated)
    });
    let mut address = 0;
    let gate = crate::driver_gate::enter_driver_op(background, "cuMemAddressReserve");
    driver.check(
        // SAFETY: the driver writes the base of a new range to the local
        // `address`.
        unsafe {
            driver.mem_address_reserve(&gate, &mut address, bytes, alignment as usize, hint, 0)
        },
        "cuMemAddressReserve",
    )?;
    Ok(address)
}

impl Driver {
    /// Reports whether the loaded driver exports the optional CUDA Green Context symbols.
    pub(crate) fn supports_green_context(&self) -> bool {
        self.green_ctx.is_some()
    }

    /// Reports whether the loaded driver exports the optional NVSwitch multicast symbols.
    pub(crate) fn supports_multicast(&self) -> bool {
        self.multicast.is_some()
    }

    #[track_caller]
    #[inline]
    pub(crate) unsafe fn multicast_get_granularity(
        &self,
        granularity: *mut usize,
        prop: *const CuMulticastObjectProp,
        option: u32,
    ) -> CuResult {
        let Some(api) = self.multicast.as_ref() else {
            return sys::CUDA_ERROR_NOT_SUPPORTED;
        };
        crate::observability::cuda_call("cuMulticastGetGranularity", || {
            // SAFETY: caller upholds `cuMulticastGetGranularity` contract.
            unsafe { (api.get_granularity)(granularity, prop, option) }
        })
    }

    #[track_caller]
    #[inline]
    pub(crate) unsafe fn multicast_create(
        &self,
        handle: *mut u64,
        prop: *const CuMulticastObjectProp,
    ) -> CuResult {
        let Some(api) = self.multicast.as_ref() else {
            return sys::CUDA_ERROR_NOT_SUPPORTED;
        };
        crate::observability::cuda_call("cuMulticastCreate", || {
            // SAFETY: caller upholds `cuMulticastCreate` contract.
            unsafe { (api.create)(handle, prop) }
        })
    }

    #[track_caller]
    #[inline]
    pub(crate) unsafe fn multicast_add_device(&self, handle: u64, dev: i32) -> CuResult {
        let Some(api) = self.multicast.as_ref() else {
            return sys::CUDA_ERROR_NOT_SUPPORTED;
        };
        crate::observability::cuda_call("cuMulticastAddDevice", || {
            // SAFETY: caller upholds `cuMulticastAddDevice` contract.
            unsafe { (api.add_device)(handle, dev) }
        })
    }

    #[track_caller]
    #[inline]
    pub(crate) unsafe fn multicast_bind_mem(
        &self,
        mc_handle: u64,
        mc_offset: usize,
        mem_handle: u64,
        mem_offset: usize,
        size: usize,
        flags: u64,
    ) -> CuResult {
        let Some(api) = self.multicast.as_ref() else {
            return sys::CUDA_ERROR_NOT_SUPPORTED;
        };
        crate::observability::cuda_call("cuMulticastBindMem", || {
            // SAFETY: caller upholds `cuMulticastBindMem` contract.
            unsafe { (api.bind_mem)(mc_handle, mc_offset, mem_handle, mem_offset, size, flags) }
        })
    }

    #[track_caller]
    #[inline]
    pub(crate) unsafe fn multicast_unbind(
        &self,
        mc_handle: u64,
        dev: i32,
        mc_offset: usize,
        size: usize,
    ) -> CuResult {
        let Some(api) = self.multicast.as_ref() else {
            return sys::CUDA_ERROR_NOT_SUPPORTED;
        };
        crate::observability::cuda_call("cuMulticastUnbind", || {
            // SAFETY: caller upholds `cuMulticastUnbind` contract.
            unsafe { (api.unbind)(mc_handle, dev, mc_offset, size) }
        })
    }

    /// Splits an SM partition of `dev_handle` chosen by `select_sms(total, min_part, align)` and
    /// creates a CUDA Green Context for it, returning `(CUgreenCtx, provisioned_sm_count)`.
    #[track_caller]
    pub(crate) fn create_green_context_sm_partition(
        &self,
        dev_handle: i32,
        select_sms: impl FnOnce(u32, u32, u32) -> Option<u32>,
    ) -> Option<(Handle, u32)> {
        let api = self.green_ctx.as_ref()?;

        let mut sm_res = CuDevResource::default();
        // SAFETY: `dev_handle` is valid and `sm_res` matches CUDA 13.0 `CUdevResource_v1`.
        let status = unsafe {
            (api.device_get_dev_resource)(dev_handle, &mut sm_res, CU_DEV_RESOURCE_TYPE_SM)
        };
        if status != sys::CUDA_SUCCESS {
            return None;
        }

        let requested = select_sms(
            sm_res.sm.sm_count,
            sm_res.sm.min_sm_partition_size,
            sm_res.sm.sm_coscheduled_alignment,
        )?;

        let mut bg_res = CuDevResource::default();
        let mut nb_groups: u32 = 1;
        // SAFETY: `bg_res` holds one output `CUdevResource`, `nb_groups == 1`, `sm_res` is
        // initialized from `cuDeviceGetDevResource`, and `remaining` is null (unused).
        let status = unsafe {
            (api.dev_sm_resource_split_by_count)(
                &mut bg_res,
                &mut nb_groups,
                &sm_res,
                std::ptr::null_mut(),
                0,
                requested,
            )
        };
        if status != sys::CUDA_SUCCESS || nb_groups == 0 || bg_res.sm.sm_count == 0 {
            return None;
        }

        let mut desc: Handle = std::ptr::null_mut();
        // SAFETY: `bg_res` is one valid `CUdevResource` produced by `cuDevSmResourceSplitByCount`.
        let status = unsafe { (api.dev_resource_generate_desc)(&mut desc, &mut bg_res, 1) };
        if status != sys::CUDA_SUCCESS || desc.is_null() {
            return None;
        }

        let mut raw: Handle = std::ptr::null_mut();
        // SAFETY: `desc` was generated above and `CU_GREEN_CTX_DEFAULT_STREAM` is required.
        let status = crate::observability::cuda_call("cuGreenCtxCreate", || unsafe {
            (api.green_ctx_create)(&mut raw, desc, dev_handle, CU_GREEN_CTX_DEFAULT_STREAM)
        });
        if status != sys::CUDA_SUCCESS || raw.is_null() {
            return None;
        }

        Some((raw, bg_res.sm.sm_count))
    }

    /// Creates a non-blocking stream in `green_ctx` with `flags` and `priority`.
    ///
    /// # Safety
    ///
    /// `green_ctx` must be a live `CUgreenCtx` handle created by this driver.
    #[track_caller]
    pub(crate) unsafe fn green_ctx_stream_create(
        &self,
        green_ctx: Handle,
        flags: u32,
        priority: i32,
    ) -> Result<Handle> {
        let api = self.green_ctx.as_ref().ok_or_else(|| {
            Error::invalid("Green Context driver symbols unavailable while creating stream")
        })?;
        let mut raw = std::ptr::null_mut();
        let status = crate::observability::cuda_call("cuGreenCtxStreamCreate", || {
            // SAFETY: forwarded from caller; `green_ctx` is live.
            unsafe { (api.green_ctx_stream_create)(&mut raw, green_ctx, flags, priority) }
        });
        self.check(status, "cuGreenCtxStreamCreate")?;
        if raw.is_null() {
            return Err(Error::invalid(
                "cuGreenCtxStreamCreate returned null handle",
            ));
        }
        Ok(raw)
    }

    /// Destroys a `CUgreenCtx` created by [`Self::create_green_context_sm_partition`].
    ///
    /// # Safety
    ///
    /// `green_ctx` must be a live `CUgreenCtx` handle with no remaining streams referencing it,
    /// destroyed at most once.
    #[track_caller]
    pub(crate) unsafe fn green_ctx_destroy(
        &self,
        _gate: &crate::driver_gate::DriverOpGuard,
        green_ctx: Handle,
    ) {
        if let Some(api) = &self.green_ctx {
            let _ = crate::observability::cuda_call("cuGreenCtxDestroy", || {
                // SAFETY: forwarded from caller.
                unsafe { (api.green_ctx_destroy)(green_ctx) }
            });
        }
    }

    /// Converts a `CUresult` into a typed error naming the failed call.
    pub(crate) fn check(&self, status: CuResult, call: &'static str) -> Result<()> {
        if status == sys::CUDA_SUCCESS {
            return Ok(());
        }

        Err(Error::Driver {
            call,
            // `CUresult` is a C enum; the error carries the value the driver documents.
            code: status as i32,
            name: self.describe(self.get_error_name, status),
            message: self.describe(self.get_error_string, status),
        })
    }

    fn describe(
        &self,
        lookup: unsafe extern "C" fn(CuResult, *mut *const c_char) -> CuResult,
        status: CuResult,
    ) -> &'static str {
        let mut text = std::ptr::null();
        // SAFETY: the driver writes a pointer to a static, NUL-terminated
        // string owned by libcuda, which is never unloaded (the table lives in
        // a process-wide static).
        unsafe {
            if lookup(status, &mut text) != sys::CUDA_SUCCESS || text.is_null() {
                return "unrecognized CUDA status";
            }
            CStr::from_ptr(text)
                .to_str()
                .unwrap_or("non-UTF-8 CUDA status")
        }
    }
}

/// Makes a context current on the calling thread until dropped, restoring
/// the thread's previous context. Not `Send`: the context stack is per thread.
pub(crate) struct ContextScope {
    driver: &'static Driver,
    _thread_bound: PhantomData<*const ()>,
}

impl ContextScope {
    /// The caller keeps `context` alive for the scope's lifetime.
    pub(crate) fn enter(context: Handle) -> Result<Self> {
        let driver = driver()?;
        // SAFETY: the caller guarantees the context is live.
        driver.check(unsafe { (driver.ctx_push)(context) }, "cuCtxPushCurrent_v2")?;
        Ok(Self {
            driver,
            _thread_bound: PhantomData,
        })
    }
}

impl Drop for ContextScope {
    fn drop(&mut self) {
        let mut popped = std::ptr::null_mut();
        // SAFETY: pops exactly the context pushed by `enter`, on its thread.
        let _ = unsafe { (self.driver.ctx_pop)(&mut popped) };
    }
}

/// Runs `operation` with `context` current on the calling thread.
///
/// The caller keeps `context` alive for the duration of the call.
pub(crate) fn in_context<T>(
    context: Handle,
    operation: impl FnOnce(&'static Driver) -> Result<T>,
) -> Result<T> {
    let scope = ContextScope::enter(context)?;
    operation(scope.driver)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A driver older than the `cuda.h` the bindings are generated from is refused by name, with
    /// both releases and the package to install; that release and later ones are accepted.
    #[test]
    fn a_driver_older_than_the_bindings_is_refused() {
        assert!(require_version(sys::CUDA_VERSION as i32).is_ok());
        assert!(require_version(sys::CUDA_VERSION as i32 + 10).is_ok());

        let error = require_version(12080).expect_err("CUDA 12.8 predates the bindings");
        let text = error.to_string();
        assert!(
            matches!(
                error,
                Error::Version {
                    library: LIBCUDA,
                    ..
                }
            ),
            "{text}"
        );
        assert!(
            text.contains("CUDA 12.8") && text.contains("CUDA 13.0"),
            "{text}"
        );
        assert!(text.contains(DRIVER_PACKAGE), "{text}");
    }

    #[test]
    fn multicast_prop_matches_cuda13_abi() {
        assert_eq!(std::mem::size_of::<CuMulticastObjectProp>(), 32);
        assert_eq!(std::mem::offset_of!(CuMulticastObjectProp, num_devices), 0);
        assert_eq!(std::mem::offset_of!(CuMulticastObjectProp, size), 8);
        assert_eq!(
            std::mem::offset_of!(CuMulticastObjectProp, handle_types),
            16
        );
        assert_eq!(std::mem::offset_of!(CuMulticastObjectProp, flags), 24);
    }

    #[test]
    fn green_ctx_dev_resource_abi_matches_cuda_13() {
        assert_eq!(std::mem::size_of::<CuDevSmResource>(), 12);
        assert_eq!(std::mem::align_of::<CuDevSmResource>(), 4);
        assert_eq!(std::mem::size_of::<CuDevResource>(), 144);
        assert_eq!(std::mem::align_of::<CuDevResource>(), 4);
        assert_eq!(std::mem::offset_of!(CuDevResource, kind), 0);
        assert_eq!(std::mem::offset_of!(CuDevResource, sm), 96);
    }

    #[test]
    fn reservation_hint_wraps_and_falls_back_on_overflow() {
        let align = 2 << 20;
        let span = 64 << 20;

        let (hint, next) = next_reservation_hint(RESERVATIONS_BASE, span, align);
        assert_eq!(hint, RESERVATIONS_BASE);
        assert_eq!(next, RESERVATIONS_BASE + span);

        // Near the top of the 47-bit window: wraps cleanly back to `RESERVATIONS_BASE`.
        let (wrapped, next_wrapped) = next_reservation_hint(RESERVATIONS_END - align, span, align);
        assert_eq!(wrapped, RESERVATIONS_BASE);
        assert_eq!(next_wrapped, RESERVATIONS_BASE + span);

        // Overflowing `span` falls back to driver-selected placement (`0`) without wrapping UB.
        let (huge_hint, huge_next) = next_reservation_hint(u64::MAX - 16, u64::MAX, align);
        assert_eq!(huge_hint, 0);
        assert_eq!(huge_next, RESERVATIONS_BASE);
    }
}
