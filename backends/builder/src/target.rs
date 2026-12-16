//! The GPU a module is compiled for, and the hardware facts of each GPU target.
//!
//! The GPU targets and their hardware facts are described once, in the compile environment's
//! package (`python/src/hlse_compile/targets.toml`), which this crate compiles in: the target a
//! device of a compute capability is compiled for, and the facts every compilation is passed in
//! its request (warp size, architecture families, shared and tensor memory, the matrix
//! instructions, dependent launch, FP8), so a source states what it requires of a target instead
//! of restating hardware facts or parsing names.

use std::collections::BTreeMap;
use std::fmt;
use std::sync::OnceLock;

use serde::{Deserialize, Serialize};

use crate::{Error, Result};

/// The description of the GPU targets, as the compile environment's package states it for its
/// compilations too.
const DESCRIPTION: &str = include_str!("../python/src/hlse_compile/targets.toml");

/// The hardware facts of one GPU target's architecture, as `targets.toml` states them; every
/// compilation for the target is passed them.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct TargetConfig {
    /// The code generator's backend, `cuda`.
    pub backend: String,
    /// The compute capability as one number, 100 for 10.0.
    pub capability: u32,
    /// Whether the target is the architecture-specific instruction set of exactly its capability,
    /// which a device of that capability is compiled for.
    pub specific: bool,
    /// The targets whose code runs on this one, itself first.
    pub families: Vec<String>,
    /// The threads of a warp.
    pub warp_size: u32,
    /// The largest shared memory one block may opt into, in bytes.
    pub shared_memory: u64,
    /// Whether the architecture has tensor memory and the matrix instructions that read it
    /// (`tcgen05`).
    pub tensor_memory: bool,
    /// The 32-bit columns of tensor memory one multiprocessor has (each of its 128 lanes), for a
    /// target that has tensor memory.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tensor_memory_columns: Option<u32>,
    /// Whether the architecture has the asynchronous warpgroup matrix instructions (`wgmma`).
    pub warpgroup_mma: bool,
    /// Whether a kernel may launch dependent grids.
    pub dependent_launch: bool,
    /// Whether the tensor cores take FP8 operands.
    pub fp8: bool,
    /// Dense BF16 tensor-core FMAs retired per multiprocessor per clock, when specified for the
    /// architecture.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub dense_bf16_per_clock: Option<u64>,
    /// Dense NVFP4 tensor-core FMAs retired per multiprocessor per clock, when specified for the
    /// architecture.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub dense_nvfp4_per_clock: Option<u64>,
}

/// Every GPU target by name, parsed once from [`DESCRIPTION`].
fn described() -> &'static BTreeMap<String, TargetConfig> {
    static DESCRIBED: OnceLock<BTreeMap<String, TargetConfig>> = OnceLock::new();
    DESCRIBED.get_or_init(|| {
        #[expect(
            clippy::expect_used,
            reason = "the description is a file of this crate, compiled in and parsed by its tests"
        )]
        toml::from_str(DESCRIPTION).expect("targets.toml describes the GPU targets")
    })
}

/// A GPU target a module is compiled for, such as `sm_100a`, optionally carrying live device
/// limits queried directly from the CUDA driver (`warp_size`, `shared_memory`) so live builds do
/// not rely on static table defaults for driver-queryable attributes.
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub struct Target {
    name: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    warp_size: Option<u32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    shared_memory: Option<u64>,
}

impl Target {
    /// The target `name` of the description, using offline cross-compilation defaults for
    /// driver-queryable attributes until [`Self::with_device_limits`] supplies live values.
    ///
    /// # Errors
    ///
    /// [`Error::Target`] when the description states no target of that name.
    pub fn named(name: &str) -> Result<Self> {
        if described().contains_key(name) {
            return Ok(Self {
                name: name.to_owned(),
                warp_size: None,
                shared_memory: None,
            });
        }
        Err(Error::Target(format!(
            "no GPU target is named {name}; the targets are {:?}",
            described().keys().collect::<Vec<_>>()
        )))
    }

    /// The target a device of compute capability `(major, minor)` is compiled for: the
    /// architecture-specific target of that capability, such as `sm_100a` for 10.0. The specific
    /// instruction set is the one kernels are compiled for: a family target omits the
    /// architecture's own instructions.
    ///
    /// # Errors
    ///
    /// [`Error::Target`] when no target of the description is the specific one of that
    /// capability: nothing compiles for such a device.
    pub fn arch((major, minor): (i32, i32)) -> Result<Self> {
        let capability = (major >= 0 && (0..10).contains(&minor))
            .then(|| {
                major
                    .checked_mul(10)
                    .and_then(|base| base.checked_add(minor))
            })
            .flatten()
            .and_then(|value| u32::try_from(value).ok());
        described()
            .iter()
            .find(|(_, facts)| facts.specific && Some(facts.capability) == capability)
            .map(|(name, _)| Self {
                name: name.clone(),
                warp_size: None,
                shared_memory: None,
            })
            .ok_or_else(|| {
                Error::Target(format!(
                    "no GPU target is the specific instruction set of compute capability \
                     {major}.{minor}; the targets are {:?}",
                    described().keys().collect::<Vec<_>>()
                ))
            })
    }

    /// Attaches live CUDA driver-queried `warp_size` and opt-in `shared_memory` limits to this
    /// target so compile requests carry the physical device's exact attributes instead of static
    /// table defaults.
    #[must_use]
    pub fn with_device_limits(mut self, warp_size: u32, shared_memory: u64) -> Self {
        self.warp_size = Some(warp_size);
        self.shared_memory = Some(shared_memory);
        self
    }

    pub fn as_str(&self) -> &str {
        &self.name
    }

    /// The resolved hardware facts of this target, applying any live device-queried `warp_size`
    /// and `shared_memory` limits over the offline architecture description.
    pub fn facts(&self) -> TargetConfig {
        #[expect(
            clippy::expect_used,
            reason = "a target is constructed only from a name the description states"
        )]
        let mut facts = described()
            .get(&self.name)
            .expect("a target is one of the description's")
            .clone();
        if let Some(warp_size) = self.warp_size {
            facts.warp_size = warp_size;
        }
        if let Some(shared_memory) = self.shared_memory {
            facts.shared_memory = shared_memory;
        }
        facts
    }
}

impl fmt::Display for Target {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(&self.name)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The description parses, every target runs its own code first, and each capability a
    /// device reports has exactly one specific target.
    #[test]
    fn the_description_names_one_specific_target_per_capability() {
        let targets = described();
        assert!(!targets.is_empty());
        for (name, facts) in targets {
            assert_eq!(
                facts.families.first(),
                Some(name),
                "{name} runs its own code first"
            );
            let specific = targets
                .values()
                .filter(|other| other.specific && other.capability == facts.capability)
                .count();
            assert_eq!(
                specific, 1,
                "capability {} has one specific target",
                facts.capability
            );
            assert_eq!(
                facts.tensor_memory_columns.is_some(),
                facts.tensor_memory,
                "{name} states the columns of the tensor memory it has, and only then"
            );
        }
        assert_eq!(Target::arch((10, 0)).unwrap().as_str(), "sm_100a");
        assert_eq!(Target::arch((9, 0)).unwrap().as_str(), "sm_90a");
        assert!(Target::arch((9, 10)).is_err());
        assert!(Target::arch((7, 5)).is_err());
        assert!(Target::named("sm_7").is_err());
    }

    #[test]
    fn device_limits_override_offline_defaults_and_expose_dense_rates() {
        let target = Target::arch((10, 0))
            .unwrap()
            .with_device_limits(64, 163_840);
        let facts = target.facts();
        assert_eq!(facts.warp_size, 64);
        assert_eq!(facts.shared_memory, 163_840);
        assert_eq!(facts.dense_bf16_per_clock, Some(4096));
        assert_eq!(facts.dense_nvfp4_per_clock, Some(16384));

        let sm90 = Target::arch((9, 0)).unwrap().facts();
        assert_eq!(sm90.dense_bf16_per_clock, Some(2048));
        assert_eq!(sm90.dense_nvfp4_per_clock, None);
    }
}
