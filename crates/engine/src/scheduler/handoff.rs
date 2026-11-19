//! The handoff of a request between two replicas (`specs/kv-cache.md` §2.1, §4.2).
//!
//! Every scheduler is a replica of the deployment, built to serve both phases: which replica
//! computes a request's prompt and which generates its tokens is the deployment's schedule's
//! decision on the leader's request path, which names both in the request's route.
//!
//! - **The prefill side.** A request that transfers ([`proto::request::GenerationRequest::transfer`]) runs as any
//!   other until its prompt is computed and its first token sampled. Once no call of it is in
//!   flight it lends its owner's
//!   blocks (`Lend`), which the workers stamp as they stamp a `Detach`, and once the lend took
//!   effect it ends as migratable with the lend ([`MigrationCause::Handoff`]): the leader submits
//!   its continuation to the replica its route names for its tokens. The lend releases the owner
//!   when that replica's import returns it or its lease passes. A request that holds no blocks
//!   ends with no lend, and its continuation computes its prompt again.
//! - **The decode side.** A request that imports ([`proto::request::GenerationRequest::lend`]) asks the
//!   deployment's KV program, through the
//!   engine's Storage Server, how its full pages arrive ([`Path`]), stating what this replica's
//!   tiers hold of them by its view of the cache ([`Output::Handoff`]), and its admission imports
//!   the pages as the path calls for. Which pages those are, and what the import asks of the
//!   buffer pool, are the KV decisions' (`kv/handoff.rs`).

use proto::request::{Event, Lend, MigrationCause, RequestId};
use scheduling::kv::{Path, Tier};
use storage::runtime::{self, Lender, OwnerId};

use super::kv::{self, Step};
use super::request::RequestStatus;
use super::{Output, Scheduler};

impl Scheduler {
    /// Whether running request `id` lends its KV now: it transfers, its prompt is computed and a
    /// token sampled after it, it has not ended, and no call of it is in flight.
    pub(super) fn transfers(&self, id: RequestId) -> bool {
        let Some(request) = self.requests.get(&id) else {
            return false;
        };
        request.status == RequestStatus::Running
            && request.terminal.is_none()
            && request.generation().is_some_and(|input| input.transfer)
            && request.num_computed_tokens >= request.num_prompt_tokens
            && request.token_ids.len() as u32 > request.num_prompt_tokens
            && request.idle()
    }

    /// Lends the KV of every running request that transfers now ([`Self::transfers`]): called
    /// once per pass of the loop.
    pub(super) fn start_handoffs(&mut self) {
        let due: Vec<RequestId> = self
            .running
            .iter()
            .copied()
            .filter(|&id| self.transfers(id))
            .collect();
        for id in due {
            self.transfer(id);
        }
    }

    /// Lends request `id`'s KV: its owner's `Lend`, stamped by the groups whose device block
    /// tables hold its entries. The request waits out of every batch until the lend's response.
    pub(super) fn transfer(&mut self, id: RequestId) {
        let Some(request) = self.requests.get(&id) else {
            return;
        };
        let Some(owner) = kv::kv_owner(request) else {
            return self.finish(id, migratable(None));
        };
        let lease = u64::try_from(self.config.lease.as_nanos()).unwrap_or(u64::MAX);
        if let Some(request) = self.requests.get_mut(&id) {
            request.status = RequestStatus::WaitingForRemoteKvs;
            request.pending = 1;
        }
        self.submit(runtime::Request::Lend {
            owner,
            lease,
            after: Vec::new(),
        });
    }

    /// The response to request `id`'s `Lend` of `owner`, which took effect (a refusal names the
    /// scheduler's own defect and stops it before this): the request ends as migratable with the
    /// lend, which the owner leaves the request for.
    pub(super) fn lend_responded(&mut self, id: RequestId, owner: OwnerId) {
        let Some(request) = self.requests.get_mut(&id) else {
            return;
        };
        request.status = RequestStatus::Running;
        request.pending = 0;

        // The owner is the lend's: it is detached when the lend ends, not with the request.
        request
            .attachments
            .retain(|attachment| attachment.1 != owner);
        let tokens = request.num_prompt_tokens;
        let stored = self.stored_pages(id);
        self.owners.remove(&owner);
        self.drop_unmapped(owner);
        let lend = Lend {
            endpoint: self.config.storage.clone(),
            session: self.session,
            owner: owner.0,
            tokens,
            stored,
        };
        self.finish(id, migratable(Some(lend)));
    }

    /// The leading full pages of request `id`'s prompt that `cache` holds in the remote store:
    /// what a decode replica may pull from there ([`kv::Kv::stored_pages`]).
    fn stored_pages(&self, id: RequestId) -> u32 {
        self.requests
            .get(&id)
            .map_or(0, |request| self.kv.stored_pages(request, &self.groups))
    }

    /// Asks the KV program how request `id`'s lent pages arrive, from what this replica's tiers
    /// hold of them as `cache` sees it ([`kv::Kv::handoff`]); the engine responds with
    /// [`Self::routed`]. A request that imports nothing (a model with no class every request
    /// reads) takes a pull of what the tiers hold as its path.
    pub(super) fn ask_path(&mut self, id: RequestId) {
        let Some(request) = self.requests.get(&id) else {
            return;
        };
        let Some(lend) = request.generation().and_then(|input| input.lend.as_ref()) else {
            return;
        };
        let local = self.local(lend);
        match self.kv.handoff(request, lend, local, &self.groups) {
            Some(handoff) => self.emit(Output::Handoff(id, handoff)),
            None => self.routed(id, Path::Pull(Tier::Host)),
        }
    }

    /// Whether `lend` lies in this host's buffer pool: its Storage Server is this host's.
    fn local(&self, lend: &Lend) -> bool {
        lend.endpoint.is_none() || lend.endpoint == self.config.storage
    }

    /// The KV program chose `path` for request `id`'s lent pages: its admission goes on with the
    /// round it calls for.
    pub(super) fn routed(&mut self, id: RequestId, path: Path) {
        let Some(request) = self.requests.get_mut(&id) else {
            return;
        };
        if request.path.is_some() {
            return;
        }
        request.path = Some(path);
        // An admission already placed and attached waits for the path alone.
        let waiting = request.status == RequestStatus::WaitingForRemoteKvs && request.queued;
        if waiting {
            for ask in self.handoff_requests(id) {
                self.ask(id, ask);
            }
            self.response_arrived(id);
        }
    }

    /// The first round of the admission of request `id`, which imports a lend once its path is
    /// known ([`kv::Kv::handoff_requests`]), from the lender its lend names: this host's buffer
    /// pool, or the Storage Server of another.
    pub(super) fn handoff_requests(&mut self, id: RequestId) -> Vec<runtime::Request> {
        let Some(request) = self.requests.get(&id) else {
            return Vec::new();
        };
        let lender = request
            .generation()
            .and_then(|input| input.lend.as_ref())
            .map(|lend| Lender {
                endpoint: (!self.local(lend)).then(|| lend.endpoint.clone()).flatten(),
                session: lend.session,
                owner: OwnerId(lend.owner),
            });
        let step = Step {
            groups: &self.groups,
            config: &self.config,
            budget: &self.budget,
            prefetch_min_tokens: self.config.prefetch_min_tokens,
        };
        let Some(request) = self.requests.get_mut(&id) else {
            return Vec::new();
        };
        self.kv.handoff_requests(request, lender, &step)
    }
}

/// The terminal of a request that transfers, with the lend its continuation imports.
fn migratable(lend: Option<Lend>) -> Event {
    Event::Migratable {
        cause: MigrationCause::Handoff,
        denoised_steps: 0,
        stored_layout: Vec::new(),
        lend,
    }
}
