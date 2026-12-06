//! A deployment whose schedule starves every request: `pick` answers no batch, `preempt` no
//! victim and `reject` no request, so a request it is asked about is placed nowhere, at every
//! step and on the request path alike. The base's starvation bound makes that the schedule's
//! fault, which reveals the schedule it covered.

use hlse::decision::{Candidates, Pick};
use hlse::register;
use hlse::request::Request;
use hlse::schedule::{Batch, Block, Budget, Group, Schedule, Shortage, Victim};

/// The schedule that decides nothing.
struct Starvation;

impl hlse::Checkpointable for Starvation {}

impl Schedule for Starvation {
    fn pick<'s>(
        &mut self,
        _requests: Candidates<'s, Request>,
        _groups: Candidates<'s, Group>,
        _budget: Budget,
    ) -> Vec<Batch<'s>> {
        Vec::new()
    }

    fn preempt<'s>(
        &mut self,
        _requests: Candidates<'s, Request>,
        _blocks: Candidates<'s, Block>,
        _shortage: Shortage,
    ) -> Vec<Victim<'s>> {
        Vec::new()
    }

    fn reject<'s>(&mut self, _requests: Candidates<'s, Request>) -> Vec<Pick<'s, Request>> {
        Vec::new()
    }
}

fn main() {
    register::policy::schedule(Starvation);
}
