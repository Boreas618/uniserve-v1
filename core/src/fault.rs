//! What a package did that the core refuses.

use core::fmt;
use vstd::prelude::*;

use crate::handles::Handle;

verus! {

/// A request's number in the base's request records.
pub type RequestId = u64;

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
    /// The handle names nothing: it was never lent to this instance, or the call that lent it
    /// returned.
    NoHandle(Handle),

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

    /// A batch names a group the deployment does not have, one the step names twice, or one with
    /// `queue_depth` batches in flight.
    NoGroup(GroupId),

    /// A piece of work names a request that is not running, one with `call_window` steps in
    /// flight, or one whose steps in flight run on another group.
    NoRequest(RequestId),

    /// A piece of work computes no token.
    NoTokens(RequestId),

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

    /// One request in two pieces of work of one step.
    Twice(RequestId),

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

impl fmt::Display for Fault {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::NoHandle(handle) => write!(formatter, "Fault::NoHandle({handle})"),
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
            Self::NoGroup(group) => write!(formatter, "Fault::NoGroup({group})"),
            Self::NoRequest(request) => write!(formatter, "Fault::NoRequest({request})"),
            Self::NoTokens(request) => write!(formatter, "Fault::NoTokens({request})"),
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
            Self::Twice(request) => write!(formatter, "Fault::Twice({request})"),
            Self::Stalled { request, steps } => {
                write!(formatter, "Fault::Stalled(request={request}, steps={steps})")
            }
            Self::OutOfFuel => formatter.write_str("Fault::OutOfFuel"),
            Self::EpochTimeout => formatter.write_str("Fault::EpochTimeout"),
            Self::Trapped(reason) => write!(formatter, "Fault::Trapped({reason})"),
        }
    }
}

impl std::error::Error for Fault {}
