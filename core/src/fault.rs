//! What a package did that the core refuses.

use core::fmt;
use vstd::prelude::*;

#[cfg(verus_keep_ghost)]
use crate::collections::spec_mix64;
use crate::collections::{TableKey, mix64};
use crate::handles::Handle;

verus! {

/// A request's number in the base's request records.
#[derive(Clone, Copy, Debug, PartialEq, Eq, StructuralEq, Hash, PartialOrd, Ord, Default)]
#[cfg_attr(all(not(verus_keep_ghost), feature = "serde"), derive(serde::Serialize))]
#[cfg_attr(all(not(verus_keep_ghost), feature = "serde"), derive(serde::Deserialize))]
#[cfg_attr(all(not(verus_keep_ghost), feature = "serde"), serde(transparent))]
pub struct RequestId(pub u64);

impl TableKey for RequestId {
    open spec fn spec_hash(self) -> u64 {
        spec_mix64(self.0)
    }

    fn key_hash(&self) -> (res: u64) {
        mix64(self.0)
    }

    fn key_eq(&self, other: &Self) -> (res: bool) {
        self.0 == other.0
    }
}

/// One data-parallel copy of the model's ranks.
pub type GroupId = u32;

/// A fault of a package: a call it made or a value it returned that the core refuses.
///
/// What caused a fault never becomes an input of a machine, so no fault changes the state the
/// base holds. An update on trial that sees one rolls back; a committed implementation that
/// causes one is unregistered ([`crate::Registry::unregister`]) and its key resolves to the
/// registration it covered.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Fault {
    /// The handle names nothing the instance reaches: it was never lent to it, or it is reborrowed
    /// by another instance's call in progress.
    NoHandle(Handle),

    /// The handle named an entry whose term ended (the call that lent it returned, it was
    /// released or taken back): its slot's generation has moved past the handle's, as POSIX's
    /// `ESTALE` names a handle whose object is gone.
    Stale(Handle),

    /// A view of the handle's object reaches a byte the handle does not name, as Zircon's
    /// `ZX_ERR_OUT_OF_RANGE` refuses an access past a VMO's range.
    OutOfRange(Handle),

    /// The handle names an object of another interface than the function called.
    WrongInterface {
        handle: Handle,
        expected: String,
        found: String,
    },

    /// The call writes an object its handle only reads: a weight, a shared block, the positions
    /// earlier steps wrote.
    ReadOnly(Handle),

    /// One call names an object twice and writes it.
    Aliased(Handle),

    /// The handle table holds as many handles as it can number: the package made or was lent
    /// another while every number names an object.
    Full,

    /// The package attempted to register an implementation after `main` returned.
    Sealed { interface: String, key: String },

    /// A piece of work places a request whose steps are in flight on another group than the one
    /// computing them.
    Pinned { request: RequestId, group: GroupId },

    /// More tokens than the model stated for the request's next step.
    BeyondPending {
        request: RequestId,
        tokens: u32,
        pending: u32,
    },

    /// The step's work on a group needs more positions than the group can reserve now.
    BeyondRoom {
        group: GroupId,
        needed: u32,
        free: u32,
    },

    /// More tokens or more requests than the step's budget.
    BeyondBudget,

    /// A request was ready and was given no token for more steps than the stall bound.
    Stalled { request: RequestId, steps: u32 },

    /// The package exhausted its call fuel budget.
    OutOfFuel,

    /// The package ran past its call wall-clock epoch deadline.
    EpochTimeout,

    /// The package trapped, exhausted fuel, or violated the boundary encoding.
    Trapped(String),
}

} // verus!

impl fmt::Display for RequestId {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(formatter, "{}", self.0)
    }
}

impl fmt::Display for Fault {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::NoHandle(handle) => write!(formatter, "Fault::NoHandle({handle})"),
            Self::Stale(handle) => write!(formatter, "Fault::Stale({handle})"),
            Self::OutOfRange(handle) => write!(formatter, "Fault::OutOfRange({handle})"),
            Self::WrongInterface {
                handle,
                expected,
                found,
            } => write!(
                formatter,
                "Fault::WrongInterface(handle={handle}, expected={expected}, found={found})"
            ),
            Self::ReadOnly(handle) => write!(formatter, "Fault::ReadOnly({handle})"),
            Self::Aliased(handle) => write!(formatter, "Fault::Aliased({handle})"),
            Self::Full => formatter.write_str("Fault::Full"),
            Self::Sealed { interface, key } => {
                write!(formatter, "Fault::Sealed({interface} at `{key}`)")
            }
            Self::Pinned { request, group } => {
                write!(formatter, "Fault::Pinned(request={request}, group={group})")
            }
            Self::BeyondPending {
                request,
                tokens,
                pending,
            } => write!(
                formatter,
                "Fault::BeyondPending(request={request}, tokens={tokens}, pending={pending})"
            ),
            Self::BeyondRoom {
                group,
                needed,
                free,
            } => write!(
                formatter,
                "Fault::BeyondRoom(group={group}, needed={needed}, free={free})"
            ),
            Self::BeyondBudget => formatter.write_str("Fault::BeyondBudget"),
            Self::Stalled { request, steps } => {
                write!(
                    formatter,
                    "Fault::Stalled(request={request}, steps={steps})"
                )
            }
            Self::OutOfFuel => formatter.write_str("Fault::OutOfFuel"),
            Self::EpochTimeout => formatter.write_str("Fault::EpochTimeout"),
            Self::Trapped(reason) => write!(formatter, "Fault::Trapped({reason})"),
        }
    }
}

impl std::error::Error for Fault {}
