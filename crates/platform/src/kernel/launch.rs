//! Loaded kernels, their launch configuration, and per-function attributes.
//!
//! A kernel package's module carries the launch configuration its metadata
//! declares (Triton's `num_warps`, `shared`, `num_ctas`, `launch_pdl` and
//! `launch_cooperative_grid`); the operator computes only the grid. This
//! module turns that configuration into one `cuLaunchKernelEx` call, so a
//! three-dimensional grid, dynamic shared memory, a thread-block cluster,
//! programmatic dependent launch and cooperative launch all work, and sets a
//! function's attributes with `cuFuncSetAttribute` before its first launch
//! (a dynamic shared-memory size beyond 48 KiB needs
//! [`FunctionAttribute::MaxDynamicSharedMemory`]).

use std::ffi::c_void;
use std::sync::Arc;

use super::library::LoadedLibrary;
use crate::driver::{self, Handle};
use crate::sys::cuda as sys;
use crate::{Device, Error, Result, Stream};

/// Upper bound on launch attributes emitted by [`build_launch_attributes`]:
/// cluster dimensions, cluster scheduling preference, PDL, and cooperative launch.
const MAX_LAUNCH_ATTRIBUTES: usize = 4;

/// A kernel of a loaded [`crate::Library`], resolved in its device's primary
/// context.
///
/// The function retains a shared reference to the loaded library, so the
/// underlying `CUfunction` handle remains valid even if the [`crate::Library`]
/// it was resolved from is dropped first. The handle is the same in every
/// thread; only the context it was resolved in matters.
#[derive(Clone)]
pub struct Function {
    raw: Handle,
    device: Device,
    // Keeps the owning `CUlibrary` loaded for the lifetime of this handle.
    _library: Arc<LoadedLibrary>,
}

// SAFETY: a function handle is a driver object valid in every thread; the
// context and loaded library it retains are thread-safe.
unsafe impl Send for Function {}
// SAFETY: as for Send above; a shared reference only passes the immutable
// handle to driver calls.
unsafe impl Sync for Function {}

impl Function {
    pub(crate) fn new(raw: Handle, device: Device, library: Arc<LoadedLibrary>) -> Self {
        Self {
            raw,
            device,
            _library: library,
        }
    }

    /// Whether `other` is this very kernel.
    pub fn same_kernel(&self, other: &Self) -> bool {
        self.raw() == other.raw()
    }

    pub(crate) fn raw(&self) -> Handle {
        self.raw
    }

    /// Launches the kernel on `stream` with `config` and `parameters`, which
    /// points at each kernel parameter's value in declaration order, and
    /// returns without waiting for the kernel. A launch on a capturing stream
    /// becomes a kernel node of the captured graph, carrying the same launch
    /// attributes.
    ///
    /// # Safety
    ///
    /// - `parameters` must contain valid, non-null pointers to properly aligned
    ///   values matching the kernel's parameter list in count, order, and type.
    /// - Every pointer in `parameters` must remain valid for the duration of
    ///   this call.
    /// - All device and host storage addressed by the kernel must outlive every
    ///   execution of the launch, including every replay of a CUDA graph that
    ///   captured it.
    pub unsafe fn launch_ex(
        &self,
        stream: &Stream,
        config: &LaunchConfig,
        parameters: &mut [*mut c_void],
    ) -> Result<()> {
        config.check()?;
        if stream.device() != self.device.id() {
            return Err(Error::invalid(format!(
                "the function belongs to {} but the stream to {}",
                self.device.id(),
                stream.device()
            )));
        }

        let driver = driver::driver()?;
        let _context = stream.enter()?;
        let (mut attributes, count) = build_launch_attributes(config);

        let config = sys::CUlaunchConfig {
            gridDimX: config.grid[0],
            gridDimY: config.grid[1],
            gridDimZ: config.grid[2],
            blockDimX: config.block[0],
            blockDimY: config.block[1],
            blockDimZ: config.block[2],
            sharedMemBytes: config.shared_memory,
            hStream: stream.handle().cast(),
            attrs: attributes.as_mut_ptr(),
            numAttrs: count as u32,
        };
        driver.check(
            // SAFETY: forwarded from the caller; the attribute array and the
            // parameter array outlive the call, the retained library keeps
            // `self.raw` alive, and the stream is live.
            unsafe {
                (driver.launch_kernel_ex)(
                    &config,
                    self.raw,
                    parameters.as_mut_ptr(),
                    std::ptr::null_mut(),
                )
            },
            "cuLaunchKernelEx",
        )
    }

    /// The parameters of this kernel's signature, in declaration order, as the
    /// driver declares them (`cuFuncGetParamInfo`).
    ///
    /// [`Function::launch_ex`] takes one pointer per parameter, so a launch
    /// needs no more than the order it already has. This is for callers that
    /// must describe an entry point *outside* this process — a native
    /// package's manifest, a launch recorded for another process to replay —
    /// where copying a C declaration by hand is how a signature drifts from
    /// the code that loads it.
    ///
    /// The driver reports no count: it returns past the last parameter with
    /// `CUDA_ERROR_INVALID_VALUE`, which ends the traversal. A kernel with no
    /// parameters returns with an empty list.
    pub fn parameters(&self) -> Result<Vec<ParamInfo>> {
        let _context = self.device.enter()?;
        let mut parameters = Vec::new();
        while let Some(parameter) = param_at(self.raw, parameters.len())? {
            parameters.push(parameter);
        }
        Ok(parameters)
    }

    /// One parameter of the signature by index, and `None` past the last.
    pub fn parameter(&self, index: usize) -> Result<Option<ParamInfo>> {
        let _context = self.device.enter()?;
        param_at(self.raw, index)
    }

    /// Sets one of the function's attributes, such as the largest dynamic
    /// shared-memory size it may be launched with.
    pub fn set_attribute(&self, attribute: FunctionAttribute, value: i32) -> Result<()> {
        let driver = driver::driver()?;
        let _context = self.device.enter()?;
        driver.check(
            // SAFETY: the function is live while its library is; the value is
            // passed by value.
            unsafe {
                (driver.func_set_attribute)(self.raw, attribute as sys::CUfunction_attribute, value)
            },
            "cuFuncSetAttribute",
        )
    }
}

/// One parameter of a kernel's signature, as the driver declares it.
///
/// `offset` is where the parameter's value sits in the packed layout a
/// captured kernel node stores, and `size` the bytes it occupies there. A
/// launcher that passes one pointer per parameter never needs the offset; a
/// caller that publishes a signature for another process to build parameters
/// from does.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ParamInfo {
    offset: usize,
    size: usize,
}

impl ParamInfo {
    /// The parameter's byte offset in the packed layout of a kernel node.
    pub const fn offset(&self) -> usize {
        self.offset
    }

    /// The bytes the parameter's value occupies.
    pub const fn size(&self) -> usize {
        self.size
    }
}

/// One parameter of `function`'s signature by index, or `None` past the last.
///
/// The caller is in the function's context: the driver returns a function
/// handle only there, and reports the end of the signature as
/// `CUDA_ERROR_INVALID_VALUE` rather than as a count.
pub(crate) fn param_at(function: Handle, index: usize) -> Result<Option<ParamInfo>> {
    let driver = driver::driver()?;
    let (mut offset, mut size) = (0usize, 0usize);
    // SAFETY: the function is live while its library is; the driver writes
    // the parameter's layout to the two locals.
    let status = unsafe { (driver.func_get_param_info)(function, index, &mut offset, &mut size) };
    if status == sys::CUDA_ERROR_INVALID_VALUE {
        return Ok(None);
    }
    driver.check(status, "cuFuncGetParamInfo")?;
    Ok(Some(ParamInfo { offset, size }))
}

/// One launch's configuration: the grid and block dimensions, the dynamic
/// shared-memory size, and what the module's metadata declares beyond them.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct LaunchConfig {
    /// Blocks per grid dimension.
    pub grid: [u32; 3],
    /// Threads per block dimension.
    pub block: [u32; 3],
    /// Dynamic shared memory per block, in bytes.
    pub shared_memory: u32,
    /// The thread-block cluster the blocks are grouped into, if any.
    pub cluster: Option<Cluster>,
    /// Programmatic dependent launch: the kernel resolves its stream
    /// dependency itself (`cudaGridDependencySynchronize`), so the driver may
    /// start it before the previous kernel finishes.
    pub pdl: bool,
    /// Cooperative launch: every block of the grid is resident together.
    pub cooperative: bool,
}

impl LaunchConfig {
    /// A configuration of `grid` blocks of `block` threads with no dynamic
    /// shared memory and no launch attributes.
    pub fn new(grid: [u32; 3], block: [u32; 3]) -> Self {
        Self {
            grid,
            block,
            ..Self::default()
        }
    }

    /// Rejects a configuration the driver would only refuse at launch, so the
    /// failure names the operator's launch instead of a driver status.
    fn check(&self) -> Result<()> {
        if self.grid.contains(&0) || self.block.contains(&0) {
            return Err(Error::invalid(format!(
                "a launch needs a non-zero grid and block, got grid {:?} and block {:?}",
                self.grid, self.block
            )));
        }
        if let Some(cluster) = self.cluster
            && cluster.dims.contains(&0)
        {
            return Err(Error::invalid(format!(
                "a cluster needs non-zero dimensions, got {:?}",
                cluster.dims
            )));
        }
        Ok(())
    }
}

/// The thread-block cluster a launch groups its blocks into: the cluster's
/// dimensions in blocks, and the order the device schedules clusters in.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Cluster {
    pub dims: [u32; 3],
    pub scheduling: ClusterScheduling,
}

impl Cluster {
    pub fn new(dims: [u32; 3]) -> Self {
        Self {
            dims,
            scheduling: ClusterScheduling::Default,
        }
    }
}

/// `CUclusterSchedulingPolicy`: how the device places clusters on the
/// multiprocessors.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[repr(u32)]
pub enum ClusterScheduling {
    /// `CU_CLUSTER_SCHEDULING_POLICY_DEFAULT`: the driver's choice.
    #[default]
    Default = sys::CU_CLUSTER_SCHEDULING_POLICY_DEFAULT,
    /// `CU_CLUSTER_SCHEDULING_POLICY_SPREAD`: spread clusters over the GPCs.
    Spread = sys::CU_CLUSTER_SCHEDULING_POLICY_SPREAD,
    /// `CU_CLUSTER_SCHEDULING_POLICY_LOAD_BALANCING`: pack clusters to fill
    /// multiprocessors.
    LoadBalancing = sys::CU_CLUSTER_SCHEDULING_POLICY_LOAD_BALANCING,
}

/// A function attribute `cuFuncSetAttribute` sets (`CUfunction_attribute`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u32)]
pub enum FunctionAttribute {
    /// The largest dynamic shared-memory size, in bytes, the function may be
    /// launched with.
    MaxDynamicSharedMemory = sys::CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES,
    /// Requires every launch of the function to be a cluster launch.
    ClusterSizeMustBeSet = sys::CU_FUNC_ATTRIBUTE_CLUSTER_SIZE_MUST_BE_SET,
    /// The cluster width the function requires, in blocks.
    RequiredClusterWidth = sys::CU_FUNC_ATTRIBUTE_REQUIRED_CLUSTER_WIDTH,
    /// The cluster height the function requires, in blocks.
    RequiredClusterHeight = sys::CU_FUNC_ATTRIBUTE_REQUIRED_CLUSTER_HEIGHT,
    /// The cluster depth the function requires, in blocks.
    RequiredClusterDepth = sys::CU_FUNC_ATTRIBUTE_REQUIRED_CLUSTER_DEPTH,
    /// Allows clusters larger than eight blocks where the architecture
    /// permits.
    NonPortableClusterSizeAllowed = sys::CU_FUNC_ATTRIBUTE_NON_PORTABLE_CLUSTER_SIZE_ALLOWED,
}

/// Builds the `CUlaunchAttribute` array and count for `config`.
fn build_launch_attributes(
    config: &LaunchConfig,
) -> ([sys::CUlaunchAttribute; MAX_LAUNCH_ATTRIBUTES], usize) {
    let mut attributes = [sys::CUlaunchAttribute::default(); MAX_LAUNCH_ATTRIBUTES];
    let mut count = 0;
    if let Some(cluster) = config.cluster {
        attributes[count] = attribute(
            sys::CU_LAUNCH_ATTRIBUTE_CLUSTER_DIMENSION,
            sys::CUlaunchAttributeValue {
                clusterDim: sys::CUlaunchAttributeValue_union__bindgen_ty_1 {
                    x: cluster.dims[0],
                    y: cluster.dims[1],
                    z: cluster.dims[2],
                },
            },
        );
        count += 1;
        // A cluster's scheduling preference only applies with a cluster
        // dimension, so it is set beside one.
        if cluster.scheduling != ClusterScheduling::Default {
            attributes[count] = attribute(
                sys::CU_LAUNCH_ATTRIBUTE_CLUSTER_SCHEDULING_POLICY_PREFERENCE,
                sys::CUlaunchAttributeValue {
                    clusterSchedulingPolicyPreference: cluster.scheduling
                        as sys::CUclusterSchedulingPolicy,
                },
            );
            count += 1;
        }
    }
    if config.pdl {
        attributes[count] = attribute(
            sys::CU_LAUNCH_ATTRIBUTE_PROGRAMMATIC_STREAM_SERIALIZATION,
            sys::CUlaunchAttributeValue {
                programmaticStreamSerializationAllowed: 1,
            },
        );
        count += 1;
    }
    if config.cooperative {
        attributes[count] = attribute(
            sys::CU_LAUNCH_ATTRIBUTE_COOPERATIVE,
            sys::CUlaunchAttributeValue { cooperative: 1 },
        );
        count += 1;
    }
    (attributes, count)
}

/// One launch attribute: its id and the member of the value union the id names.
fn attribute(
    id: sys::CUlaunchAttributeID,
    value: sys::CUlaunchAttributeValue,
) -> sys::CUlaunchAttribute {
    sys::CUlaunchAttribute {
        id,
        value,
        ..Default::default()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_launch_rejects_empty_grid_block_and_cluster_dimensions() {
        // A zero dimension is the caller's mistake, named before the driver
        // sees the launch.
        for config in [
            LaunchConfig {
                grid: [0, 1, 1],
                ..LaunchConfig::new([1, 1, 1], [1, 1, 1])
            },
            LaunchConfig {
                block: [1, 1, 0],
                ..LaunchConfig::new([1, 1, 1], [1, 1, 1])
            },
            LaunchConfig {
                cluster: Some(Cluster::new([1, 0, 1])),
                ..LaunchConfig::new([1, 1, 1], [1, 1, 1])
            },
        ] {
            assert!(matches!(config.check(), Err(Error::InvalidArgument(_))));
        }

        let well_formed = LaunchConfig {
            cluster: Some(Cluster::new([2, 1, 1])),
            pdl: true,
            cooperative: false,
            ..LaunchConfig::new([2, 4, 1], [128, 1, 1])
        };
        assert!(well_formed.check().is_ok());
    }

    #[test]
    fn launch_attributes_support_all_four_simultaneously() {
        let config = LaunchConfig {
            grid: [4, 2, 1],
            block: [128, 1, 1],
            shared_memory: 4096,
            cluster: Some(Cluster {
                dims: [2, 2, 1],
                scheduling: ClusterScheduling::Spread,
            }),
            pdl: true,
            cooperative: true,
        };
        assert!(config.check().is_ok());

        let (attributes, count) = build_launch_attributes(&config);
        assert_eq!(count, 4);

        assert_eq!(attributes[0].id, sys::CU_LAUNCH_ATTRIBUTE_CLUSTER_DIMENSION);
        // SAFETY: `attributes[0]` was populated with `clusterDim`.
        let cluster_dim = unsafe { attributes[0].value.clusterDim };
        assert_eq!((cluster_dim.x, cluster_dim.y, cluster_dim.z), (2, 2, 1));

        assert_eq!(
            attributes[1].id,
            sys::CU_LAUNCH_ATTRIBUTE_CLUSTER_SCHEDULING_POLICY_PREFERENCE
        );
        // SAFETY: `attributes[1]` was populated with `clusterSchedulingPolicyPreference`.
        let policy = unsafe { attributes[1].value.clusterSchedulingPolicyPreference };
        assert_eq!(policy, sys::CU_CLUSTER_SCHEDULING_POLICY_SPREAD);

        assert_eq!(
            attributes[2].id,
            sys::CU_LAUNCH_ATTRIBUTE_PROGRAMMATIC_STREAM_SERIALIZATION
        );
        // SAFETY: `attributes[2]` was populated with `programmaticStreamSerializationAllowed`.
        let pdl = unsafe { attributes[2].value.programmaticStreamSerializationAllowed };
        assert_eq!(pdl, 1);

        assert_eq!(attributes[3].id, sys::CU_LAUNCH_ATTRIBUTE_COOPERATIVE);
        // SAFETY: `attributes[3]` was populated with `cooperative`.
        let cooperative = unsafe { attributes[3].value.cooperative };
        assert_eq!(cooperative, 1);

        // Default cluster scheduling omits the scheduling attribute (3 total).
        let default_sched = LaunchConfig {
            cluster: Some(Cluster::new([2, 1, 1])),
            ..config
        };
        let (_, count) = build_launch_attributes(&default_sched);
        assert_eq!(count, 3);

        // Plain launch emits no attributes.
        let (_, count) = build_launch_attributes(&LaunchConfig::new([1, 1, 1], [32, 1, 1]));
        assert_eq!(count, 0);
    }
}
