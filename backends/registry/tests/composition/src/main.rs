//! A deployment of the registry's composition tests: schedules mounted at child paths, which a
//! schedule above them lends its decisions on to.
//!
//! - At `schedule`, `Hierarchical` by role; at `schedule/prefill`, `Arrival`; at
//!   `schedule/decode`, `Arrival` that traps when it is lent the request [`MARKED`].
//! - At `tenants`, `Hierarchical` by tenant: the requests of the isolation key `7` go to
//!   `tenants/seven`, where nothing is mounted, and every other request to `tenants/others`, where
//!   `Arrival` is.

use hlse::decision::{Candidates, Pick};
use hlse::register;
use hlse::request::Request;
use hlse::schedule::{Batch, Block, Budget, Group, Schedule, Shortage, Victim};
use schedules::arrival::Arrival;
use schedules::hierarchical::{self, DECODE, Division, Hierarchical, PREFILL};

/// The request whose decision makes the decode child trap.
const MARKED: u64 = 999;

/// `Arrival`, which traps when it is lent the request [`MARKED`].
#[derive(Default)]
struct Trapping(Arrival);

impl hlse::Checkpointable for Trapping {}

impl Schedule for Trapping {
    fn pick<'s>(
        &mut self,
        requests: Candidates<'s, Request>,
        groups: Candidates<'s, Group>,
        budget: Budget,
    ) -> Vec<Batch<'s>> {
        if requests.iter().any(|request| request.id().0 == MARKED) {
            panic!("the decode child is lent request {MARKED}");
        }
        self.0.pick(requests, groups, budget)
    }

    fn preempt<'s>(
        &mut self,
        requests: Candidates<'s, Request>,
        blocks: Candidates<'s, Block>,
        shortage: Shortage,
    ) -> Vec<Victim<'s>> {
        self.0.preempt(requests, blocks, shortage)
    }

    fn reject<'s>(&mut self, requests: Candidates<'s, Request>) -> Vec<Pick<'s, Request>> {
        self.0.reject(requests)
    }
}

fn main() {
    hierarchical::register(Division::role(0.5));
    hierarchical::register_child(PREFILL, Arrival::default());
    hierarchical::register_child(DECODE, Trapping::default());

    register::policy::schedule_at(
        "tenants",
        Hierarchical::new(Division::Tenant {
            tenants: vec![("7".to_owned(), "tenants/seven".to_owned())],
            others: "tenants/others".to_owned(),
        }),
    );
    hierarchical::register_child("tenants/others", Arrival::default());
}
