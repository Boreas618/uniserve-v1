//! The module vocabulary: the package revision that fills an interface, the module set an epoch
//! runs, and the operators a build has (design section 5.1).
//!
//! The daemon selects packages with the Build Server's `prepare` and records them in the epoch
//! record, and the processes that run a program `resolve` the ones they are told to load. The
//! vocabulary is stated here, below all of them, so a daemon or a scheduler names packages without
//! linking the numerical library, and the record key and the wire message cannot drift apart. A
//! package's parameters are a TOML table, so its arguments keep the types their configuration
//! fields have, and the process interface carries each as a typed `Value` (`wire`).
//!
//! The revision fixes everything a module is built from (design section 5.2), so a path in the
//! Build Server's module store needs nothing else to name one module: the same revision of the
//! same package is the same module on every host.

mod wire;

use std::collections::BTreeMap;

use serde::{Deserialize, Serialize};

pub use wire::WireError;

/// Which phase of a request an operator call belongs to: the scheduling interface's one phase
/// vocabulary ([`scheduling::view::Phase`]), which the scheduler, the policies and a kernel's key
/// name work by alike.
pub use scheduling::view::Phase;

/// One package: the backend that implements an interface, the backend's revision, and the
/// arguments given to it.
///
/// `backend` is the name of an installed implementation, such as `"arrival"` for the scheduling
/// policy (design section 5.1). `arguments` are the package's parameters, which come from the
/// configuration fields that are not part of the build config.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct PackageRevision {
    pub backend: String,
    /// Which installation of the backend's package this is: one more than the revisions installed
    /// before it (design section 5.1).
    pub revision: u32,
    #[serde(default)]
    pub arguments: toml::Table,
}

/// The interface every program package implements, as its packages are filed: a wasm32 program
/// module of any kind (control, routing, KV, scheduling, processing), which states its kind in
/// its own section (`scheduling::program::SECTION`). The release's programs are installed under
/// their names; a policy package's own program crates under `programs.<dir>`.
pub const PROGRAM: &str = "program";

/// The key of the one module a program package builds: it fills a whole interface.
pub const SINGLE_KEY: &str = "default";

/// A module set: for every interface a deployment uses, the package revision selected for it and
/// its arguments.
///
/// The daemon fixes a module set once, when a configuration is applied: it asks the Build Server
/// which installed revision each named implementation is at, and records what it returns. The set is part of the epoch's record and of every launch file made from it,
/// so a relaunch and a standby run exactly what their epoch runs, and a revision installed later is
/// run by nobody until a configuration is applied again.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ModuleSet {
    /// The scheduling policy's package.
    pub policy: PackageRevision,
    /// The policy package's programs, by their names in its `config.toml`: the program package
    /// revision each one's source fixed to and what its module states. The scheduling program
    /// among them is also [`Self::policy`], which the engines run; the others run on the leader
    /// daemon and the Storage Servers, so the engines' wire form of the set leaves them out.
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub programs: BTreeMap<String, Program>,
    /// The processing program the leader daemon serves the epoch's requests through
    /// (`worker_config.processing`): the request side of the model families. The engines' wire
    /// form of the set leaves it out, so theirs states none.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub processing: Option<PackageRevision>,
}

/// One program of a module set: where it came from, the program package revision its apply
/// fixed, and what its module states.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct Program {
    /// Its source as the configuration writes it: `programs/<dir>` or `uniserve:<package>`.
    pub source: String,
    /// The installed program package that builds its module, at the fixed revision; a crate of
    /// the policy package is installed as the package `programs.<dir>`.
    pub backend: String,
    pub revision: u32,
    /// The kind of program its module states.
    pub kind: scheduling::program::Kind,
    /// The SHA-256 of its wasm32 module, in hex.
    pub digest: String,
}

/// The operators of this build, by the name a kernel's key starts with.
///
/// Each constant names one operator: the `NAME` of an operator of the kernel library
/// (`ops::Op::NAME`), which takes it from here, or the engine's range markers
/// ([`operator::RANGE_MARKER`]: a stamp of the device's clock at a module's entry and exit, and a
/// read of that clock for a calibration, `crates/engine/src/profiling/markers.rs`).
///
/// The constants and [`ALL`](operator::ALL) are compiled from the vocabulary
/// `src/module/operators.toml` (`build.rs`), the one statement of the names.
pub mod operator {
    include!(concat!(env!("OUT_DIR"), "/operators.rs"));

    /// `name`, interned, when this build has an operator by that name.
    ///
    /// An operator's name that arrives as text gives back the static name a generation is keyed
    /// by, or `None` when this build has no operator named `name`.
    pub fn named(name: &str) -> Option<&'static str> {
        ALL.iter().copied().find(|candidate| *candidate == name)
    }
}

/// The commit table a batch's producer writes and the `slot_commit` operator reads: one row of
/// [`commit::COMMIT_FIELDS`] columns per call, which states how the call's step advances its slot's
/// device state.
///
/// Stated here because the scheduler writes the rows and the kernel library launches the operator
/// over them, and neither links the other.
pub mod commit {
    /// The rows of the commit column table, in order.
    pub const COMMIT_FIELDS: usize = 8;

    /// The column table's row indices.
    pub mod column {
        /// The row's destination slot.
        pub const SLOT: usize = 0;
        /// The row's mode: decode, explicit, verify, cache or count.
        pub const MODE: usize = 1;
        /// The task the row sampled, or -1 when it sampled none.
        pub const TASK: usize = 2;
        /// The host cache length of an explicit row.
        pub const CACHE_LENGTH: usize = 3;
        /// The host logical position of an explicit row.
        pub const LOGICAL: usize = 4;
        /// The host sampling position of an explicit row.
        pub const SAMPLING: usize = 5;
        /// The verification base's visible length.
        pub const VISIBLE: usize = 6;
        /// Whether the row counts penalties.
        pub const PENALTIES: usize = 7;
    }

    /// The mode of a commit row.
    pub mod mode {
        /// One accepted token: the three lengths advance by one.
        pub const DECODE: i64 = 0;
        /// The host columns state the lengths.
        pub const EXPLICIT: i64 = 1;
        /// A verified span: the lengths move to `base + points`.
        pub const VERIFY: i64 = 2;
        /// The lengths are left as they are.
        pub const CACHE: i64 = 3;
        /// The row's token joins the slot's penalty history and nothing else moves: a
        /// verification's accepted drafts, which precede the token its `VERIFY` row installs.
        pub const COUNT: i64 = 4;
    }
}

/// The sampler's parameter columns of one row, which a batch's producer writes and the sampling
/// operators read.
///
/// Stated here because the scheduler writes the rows and the kernel library reads them, and neither
/// links the other.
pub mod sampler {
    /// The columns of one row of sampling parameters, in the order the worker writes them.
    ///
    /// The offsets are fixed (the temperature first, the repetition, frequency and presence penalties
    /// at 4, 5 and 6, and the top-k width, the nucleus threshold and the min-p threshold after them);
    /// the op reads only the parameters it names.
    pub const PARAMETER_COLUMNS: u32 = 8;

    /// The offset of the temperature among a row's parameters.
    pub const TEMPERATURE: u32 = 0;
    /// The offset of the top-k width (0 to keep every candidate).
    pub const TOP_K: u32 = 1;
    /// The offset of the nucleus threshold.
    pub const TOP_P: u32 = 2;
}
