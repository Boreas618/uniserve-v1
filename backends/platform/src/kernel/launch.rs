//! Kernel launch configuration and per-function attributes.
//!
//! A kernel package's module carries the launch configuration its metadata
//! declares (Triton's `num_warps`, `shared`, `num_ctas`, `launch_pdl` and
//! `launch_cooperative_grid`); the operator computes only the grid. This
//! module models that configuration and encodes it into `CUlaunchAttribute`
//! entries for `cuLaunchKernelEx` (three-dimensional grid, dynamic shared
//! memory, thread-block cluster, programmatic dependent launch, and
//! cooperative launch), alongside the `CUfunction_attribute` keys set with
//! `cuFuncSetAttribute` before first launch (a dynamic shared-memory size
//! beyond 48 KiB needs [`FunctionAttribute::MaxDynamicSharedMemory`]).

use crate::sys::cuda as sys;
use crate::{Error, Result};

/// Upper bound on launch attributes emitted by [`build_launch_attributes`]:
/// cluster dimensions, cluster scheduling preference, PDL, and cooperative launch.
const MAX_LAUNCH_ATTRIBUTES: usize = 4;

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
    pub(super) fn check(&self) -> Result<()> {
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
pub(super) fn build_launch_attributes(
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
