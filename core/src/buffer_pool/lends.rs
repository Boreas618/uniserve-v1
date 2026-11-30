//! Handoffs between replicas: a lend of a prefill replica's owner, and the import of its blocks
//! into a decode replica's owner.
//!
//! - **`Lend`.** Once the stamps of the batches that may still write the owner's blocks are
//!   reached, the owner is lent: it takes no other request, its blocks stay as they are, and an
//!   import may read them. The lend ends when the importer returns it ([`BufferPool::give_back`])
//!   or its lease passes, and the owner is then released as a `Detach` releases it; the queue
//!   pair that lent it is told ([`Completion::Returned`]), so that a draining scheduler can wait
//!   for its lends to end before its session closes. A lend's end never frees a block something
//!   still reads: an import of this pool holds what its copies read, and a borrow of another
//!   host's server holds the lent blocks under its connection ([`BufferPool::borrow`]) until it
//!   returns them (R9).
//! - **Revocation.** The borrow's connection is not the path that host's reads take: its
//!   Transfer Server READs the lent blocks over connections and RDMA registrations of its own,
//!   and this host's Transfer Server may copy them for it. A connection that closes therefore
//!   proves nothing of those reads, and the borrow it held is not released then: the pool asks
//!   its backend to revoke whatever may still read the lent blocks ([`Revoke`]), keeps the
//!   blocks held by that revocation, and releases them only once the backend answers that
//!   nothing can read them any more ([`BufferPool::revoked`]).
//! - **`Import`.** The owner's private blocks at the positions named are written by a task of
//!   the Transfer Server, read from the lender's blocks at the same positions: a lend of this
//!   pool, whose blocks the task holds, or of another host's pool, which this host's server
//!   borrows. The owner takes no other request until the task ends. The task is responded to
//!   `Done` when it copied every page, `Failed` otherwise; the main loop returns the lend once
//!   the task ended.

use vstd::prelude::*;

use crate::storage::{Cause, Completion, Lender, OwnerId, Page, RequestId, Stamps, TransportCode};

use super::pages::{Continuation, Effect};
use super::util::{clone_lender, sat_add_u32, sat_add_u64, str_eq};
use super::{
    BlockId, BufferPool, ClientId, Copy, Deadline, Deferred, Held, QueueId, Taken, Target, Validity,
};

verus! {

/// A lent block by its class and position.
type LentBlock = (u8, u32, BlockId);

/// What an import copies, as the main loop runs it ([`BufferPool::import_work`]).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ImportWork {
    /// The owner it imports from.
    pub lender: Lender,
    /// Whether the lender's host's Transfer Server writes the pages (a push), or this host's
    /// reads them.
    pub push: bool,
    /// The transport the pages cross between the two hosts by.
    pub transport: TransportCode,
    /// The memory the importing owner's group addresses.
    pub memory: String,
    /// Per page, its class and position, the pages of the importing owner's block, and for a
    /// lender of this pool the pages of its block, by the names of their regions.
    pub pages: Vec<(u8, u32, Vec<NamedPage>, Vec<NamedPage>)>,
    /// For a lender of this pool, the memory its group addresses.
    pub lender_memory: Option<String>,
}

/// An import a task of the pool runs: what it keeps beside its copies until the task starts.
#[derive(Clone, Debug)]
pub(crate) struct Import {
    /// The importing owner.
    pub(crate) owner: OwnerId,
    pub(crate) lender: Lender,
    pub(crate) push: bool,
    pub(crate) transport: TransportCode,
}

/// The blocks a lent owner holds, by class and position, as a borrow states them
/// ([`BufferPool::borrow`]), with the memory its group addresses.
pub type LentBlocks = (String, Vec<(u8, u32, Vec<NamedPage>)>);

/// A page by the name of its region: its first byte and its bytes, in one rank's part of the
/// region (the ranks of a group share every offset). What a task of the Transfer Server names:
/// a page of an arena lies at any byte of it, and a block of a unit region covers whole units.
pub type NamedPage = (String, u64, u64);

/// The bit a borrow's holder takes once the connection that held the borrow closed: the borrow
/// is then held by its revocation, under `(peer + REVOKING, client, owner)`, until the backend
/// answers the [`Revoke`] the pool asked ([`BufferPool::revoked`]). A peer is the server's number
/// of a connection, which never reaches this bit; a borrow, a return or a disconnection naming a
/// peer that does is refused.
pub const REVOKING: u64 = 0x8000_0000_0000_0000;

/// A borrow whose connection closed, which the pool asks its backend to revoke: whatever may
/// still read the lent blocks (another host's reads through exposures of this host, this host's
/// copies for that host) must be made unable to read them and be seen to have stopped before
/// the blocks are released. Only the pool makes one ([`BufferPool::borrower_gone`]), and the
/// backend answers it by consuming it ([`Revoke::revoked`]).
#[derive(Debug, PartialEq, Eq)]
pub struct Revoke {
    peer: u64,
    client: ClientId,
    owner: OwnerId,
    /// The memories that hold the borrowed blocks' content, by name: the lend's group's, and any
    /// a crossing filled.
    memories: Vec<String>,
    /// The pages of every borrowed block, by the names of their regions.
    pages: Vec<NamedPage>,
}

impl Revoke {
    /// The connection that held the borrow.
    pub fn peer(&self) -> u64 {
        self.peer
    }

    /// The lend borrowed: its session and owner.
    pub fn lend(&self) -> (ClientId, OwnerId) {
        (self.client, self.owner)
    }

    /// The memories that hold the borrowed blocks' content, by name.
    pub fn memories(&self) -> &[String] {
        self.memories.as_slice()
    }

    /// The pages of the borrowed blocks, by the names of their regions: what a read of the lend
    /// reaches, in every memory of [`Self::memories`].
    pub fn pages(&self) -> &[NamedPage] {
        self.pages.as_slice()
    }

    /// The answer to this revocation: nothing reads the borrowed blocks any more, and nothing
    /// can. The backend makes it only once it saw that, and only from the revocation it answers.
    pub fn revoked(self) -> Revoked {
        Revoked {
            peer: self.peer,
            client: self.client,
            owner: self.owner,
        }
    }
}

/// The backend's answer to a [`Revoke`], which only consuming it makes: what could read the
/// borrowed blocks was revoked and has stopped ([`BufferPool::revoked`]).
#[derive(Debug, PartialEq, Eq)]
pub struct Revoked {
    peer: u64,
    client: ClientId,
    owner: OwnerId,
}

impl BufferPool {
    /// A block's places as pages by the names of their regions.
    fn named_pages(&self, block_id: BlockId) -> Vec<NamedPage>
        requires
            self.inv(),
    {
        let stated = self.block_stated(block_id);
        let mut out: Vec<NamedPage> = Vec::with_capacity(stated.len());
        let mut i: usize = 0;
        while i < stated.len()
            invariant
                self.inv(),
                0 <= i <= stated@.len(),
            decreases stated@.len() - i,
        {
            let page = stated[i];
            let name = if page.arena <= 255 { self.region_name(page.arena as u8) } else { "" };
            out.push((name.to_owned(), page.offset, page.bytes));
            i = i + 1;
        }
        out
    }

    /// See [`crate::storage::Request::Lend`]. R3: the lend takes effect once the stamps are
    /// reached; until then the owner takes no other request either.
    pub(crate) fn lend(
        &mut self,
        queue: QueueId,
        request: RequestId,
        owner: OwnerId,
        lease: u64,
        after: Stamps,
    ) -> (res: Taken)
        requires
            old(self).inv(),
        ensures
            final(self).inv(),
            super::keeps_outputs(*old(self), *final(self)),
            final(self).now == old(self).now,
            final(self).regions@.len() == old(self).regions@.len(),
    {
        let client = queue.0;
        if let Err(c) = self.settled(client, owner) {
            return Err(c);
        }
        if let Err(c) = self.stamped(client, &after) {
            return Err(c);
        }
        // R1: an owner a copy writes for, or whose crossing waits or runs, is not lent.
        if self.copied(client, owner) || self.replicating(client, owner, None) {
            return Err(Cause::Copy);
        }
        if let Some(idx) = self.owners_find(client, owner) {
            self.owner_set_moving(idx, true);
        }
        self.defer(
            client,
            after,
            Deferred::Lend {
                queue,
                request,
                owner,
                lease,
                rest: Vec::new(),
            },
        );
        Ok(None)
    }

    /// A lend takes effect: an import may read the owner's blocks until its lease passes.
    pub(crate) fn lent(&mut self, queue: QueueId, request: RequestId, owner: OwnerId, lease: u64)
        requires
            old(self).inv(),
        ensures
            final(self).inv(),
            super::keeps_outputs(*old(self), *final(self)),
            final(self).now == old(self).now,
            final(self).regions@.len() == old(self).regions@.len(),
            final(self).groups == old(self).groups,
    {
        let client = queue.0;
        if self.owners_find(client, owner).is_some() {
            let deadline = sat_add_u64(self.now, lease);
            self.lends_insert(queue, owner, deadline);
        }
        self.complete(queue, request, Completion::Done);
    }

    /// The lend of the owner `owner` of `client` ends: the owner is released as a `Detach`
    /// releases it, every stamp it waited for being reached, and the queue pair that lent it is
    /// told so ([`Completion::Returned`], under request number 0). What still reads its blocks
    /// keeps them (R9). Returns whether such a lend stood.
    pub fn give_back(&mut self, client: ClientId, owner: OwnerId) -> (changed: bool)
        requires
            old(self).inv(),
        ensures
            final(self).inv(),
            super::keeps_outputs(*old(self), *final(self)),
            final(self).now_spec() == old(self).now_spec(),
            final(self).num_regions_spec() == old(self).num_regions_spec(),
    {
        let lender = match self.lends_remove(client, owner) {
            Some(queue) => queue,
            None => return false,
        };
        self.orphan(client, owner);
        if let Some(found) = self.owners_remove(client, owner) {
            let blocks = self.disown_owner(found);
            let mut i: usize = 0;
            while i < blocks.len()
                invariant
                    self.inv(),
                    super::keeps_outputs(*old(self), *self),
                    self.now == old(self).now,
                    self.regions@.len() == old(self).regions@.len(),
                    0 <= i <= blocks@.len(),
                decreases blocks@.len() - i,
            {
                self.reclaim(blocks[i]);
                i = i + 1;
            }
        }
        self.sweep();
        self.settle();
        self.complete(lender, RequestId(0), Completion::Returned { owner });
        true
    }

    /// The lends whose lease passed by `now` end ([`Self::give_back`]), in the order of their
    /// owners. Returns whether one did.
    pub(crate) fn expire_lends(&mut self, now: u64) -> (expired: bool)
        requires
            old(self).inv(),
        ensures
            final(self).inv(),
            super::keeps_outputs(*old(self), *final(self)),
            final(self).now == old(self).now,
            final(self).regions@.len() == old(self).regions@.len(),
    {
        let mut due: Vec<(ClientId, OwnerId)> = Vec::new();
        let mut i: usize = 0;
        while i < self.lends.len()
            invariant
                self.inv(),
                super::keeps_outputs(*old(self), *self),
                0 <= i <= self.lends.keys_spec().len(),
            decreases self.lends.keys_spec().len() - i,
        {
            if self.lends.val_at(i).0 <= now {
                due.push(*self.lends.key_at(i));
            }
            i = i + 1;
        }
        // Sort `due` by ascending `(ClientId, OwnerId.0)` for deterministic lease expiration order.
        let due_len = due.len();
        let mut si: usize = 1;
        while si < due_len
            invariant
                due@.len() == due_len,
                1 <= si <= due_len || due_len == 0,
            decreases if due_len > si { due_len - si } else { 0 },
        {
            let mut sj = si;
            while sj > 0
                invariant
                    due@.len() == due_len,
                    0 <= sj <= si < due_len,
                decreases sj,
            {
                let a = due[sj - 1];
                let b = due[sj];
                if b.0 < a.0 || (b.0 == a.0 && b.1.0 < a.1.0) {
                    due.set(sj - 1, b);
                    due.set(sj, a);
                    sj = sj - 1;
                } else {
                    break;
                }
            }
            si = si + 1;
        }
        let mut j: usize = 0;
        while j < due.len()
            invariant
                self.inv(),
                super::keeps_outputs(*old(self), *self),
                self.now == old(self).now,
                self.regions@.len() == old(self).regions@.len(),
                0 <= j <= due@.len(),
            decreases due@.len() - j,
        {
            let (client, owner) = due[j];
            let _ = self.give_back(client, owner);
            j = j + 1;
        }
        due.len() > 0
    }

    /// The earliest lease of a lend: when [`Self::tick`] next ends one.
    pub(crate) fn next_lease(&self) -> Option<u64>
        requires
            self.inv(),
    {
        let mut best: Option<u64> = None;
        let mut i: usize = 0;
        while i < self.lends.len()
            invariant
                self.inv(),
                0 <= i <= self.lends.keys_spec().len(),
            decreases self.lends.keys_spec().len() - i,
        {
            let d = self.lends.val_at(i).0;
            best = match best {
                Some(b) if b <= d => Some(b),
                _ => Some(d),
            };
            i = i + 1;
        }
        best
    }

    /// The blocks the lent owner `owner` of `client` holds, by class and position, with the
    /// memory its group addresses; `None` when no such lend stands.
    fn lent_blocks(&self, client: ClientId, owner: OwnerId) -> Option<(u8, Vec<LentBlock>)>
        requires
            self.inv(),
    {
        if self.lends_find(client, owner).is_none() {
            return None;
        }
        let oidx = match self.owners_find(client, owner) {
            Some(idx) => idx,
            None => return None,
        };
        let group_id = self.owners.val_at(oidx).group;
        let gidx = match self.groups_find(client, group_id) {
            Some(idx) => idx,
            None => return None,
        };
        let memory = self.groups.val_at(gidx).memory;
        let mut blocks: Vec<LentBlock> = Vec::new();
        let tables = &self.owners.val_at(oidx).tables;
        let mut c: usize = 0;
        while c < tables.len()
            invariant
                self.inv(),
                0 <= c <= tables@.len(),
            decreases tables@.len() - c,
        {
            let table = &tables[c];
            let mut k: usize = 0;
            while k < table.len()
                invariant
                    self.inv(),
                    0 <= k <= table@.len(),
                decreases table@.len() - k,
            {
                let (position, ref held) = table[k];
                blocks.push((c as u8, position, held.block_id()));
                k = k + 1;
            }
            c = c + 1;
        }
        Some((memory, blocks))
    }

    /// Holds the blocks the lent owner `owner` of `client` holds for `peer`, another host's
    /// Storage Server that imports them, until it returns the lend ([`Self::release_borrows`])
    /// or, once its connection closed ([`Self::borrower_gone`]), until the revocation of what
    /// may still read them is answered ([`Self::revoked`]); a held block is a holder like any
    /// other (R2). Returns the blocks and the memory their group addresses; `None` when no such
    /// lend stands, or for a peer numbered at or above [`REVOKING`].
    pub fn borrow(&mut self, peer: u64, client: ClientId, owner: OwnerId) -> (res: Option<LentBlocks>)
        requires
            old(self).inv(),
        ensures
            final(self).inv(),
            super::keeps_outputs(*old(self), *final(self)),
            final(self).now_spec() == old(self).now_spec(),
            final(self).num_regions_spec() == old(self).num_regions_spec(),
    {
        if peer >= REVOKING {
            return None;
        }
        let (memory, blocks) = match self.lent_blocks(client, owner) {
            Some(pair) => pair,
            None => return None,
        };
        let mut held: Vec<BlockId> = Vec::with_capacity(blocks.len());
        let mut i: usize = 0;
        while i < blocks.len()
            invariant
                self.inv(),
                super::keeps_outputs(*old(self), *self),
                self.now == old(self).now,
                self.regions@.len() == old(self).regions@.len(),
                0 <= i <= blocks@.len(),
            decreases blocks@.len() - i,
        {
            let block_id = blocks[i].2;
            self.retain_block(block_id);
            held.push(block_id);
            i = i + 1;
        }
        // If this `(peer, client, owner)` already stood, release its prior refs cleanly.
        if let Some(prev) = self.borrows_insert((peer, client, owner), held) {
            let mut p: usize = 0;
            while p < prev.len()
                invariant
                    self.inv(),
                    super::keeps_outputs(*old(self), *self),
                    self.now == old(self).now,
                    self.regions@.len() == old(self).regions@.len(),
                    0 <= p <= prev@.len(),
                decreases prev@.len() - p,
            {
                self.reclaim(prev[p]);
                p = p + 1;
            }
        }
        let mut stated: Vec<(u8, u32, Vec<NamedPage>)> = Vec::with_capacity(blocks.len());
        let mut j: usize = 0;
        while j < blocks.len()
            invariant
                self.inv(),
                super::keeps_outputs(*old(self), *self),
                0 <= j <= blocks@.len(),
            decreases blocks@.len() - j,
        {
            let (class, position, block_id) = blocks[j];
            stated.push((class, position, self.named_pages(block_id)));
            j = j + 1;
        }
        let mem_name = if (memory as usize) < self.memories.len() {
            self.memories[memory as usize].0.as_str().to_owned()
        } else {
            String::new()
        };
        Some((mem_name, stated))
    }

    /// `peer` returned its borrow of the lend of `client`'s `owner` on the connection that holds
    /// it: its import ended, and its host read the lent blocks for the last time. What nothing
    /// else holds is reclaimed. Returns whether such a borrow stood; a borrow whose connection
    /// closed is not returned so, but revoked ([`Self::borrower_gone`]).
    pub fn release_borrows(
        &mut self,
        peer: u64,
        (client, owner): (ClientId, OwnerId),
    ) -> (changed: bool)
        requires
            old(self).inv(),
        ensures
            final(self).inv(),
            super::keeps_outputs(*old(self), *final(self)),
            final(self).now_spec() == old(self).now_spec(),
            final(self).num_regions_spec() == old(self).num_regions_spec(),
    {
        if peer >= REVOKING {
            return false;
        }
        self.release_borrow((peer, client, owner))
    }

    /// The connection of `peer` closed. Its borrows are not released (R9): another host's
    /// Transfer Server may still read the lent blocks over a path the connection never carried.
    /// Each is held from now on by its revocation, which the returned [`Revoke`] asks the
    /// backend for, one per borrow, and released once the backend answers it
    /// ([`Self::revoked`]). A peer numbered at or above [`REVOKING`] holds no borrow.
    pub fn borrower_gone(&mut self, peer: u64) -> (asked: Vec<Revoke>)
        requires
            old(self).inv(),
        ensures
            final(self).inv(),
            super::keeps_outputs(*old(self), *final(self)),
            final(self).now_spec() == old(self).now_spec(),
            final(self).num_regions_spec() == old(self).num_regions_spec(),
    {
        let mut asked: Vec<Revoke> = Vec::new();
        if peer >= REVOKING {
            return asked;
        }
        let mut gone: Vec<(u64, ClientId, OwnerId)> = Vec::new();
        let mut i: usize = 0;
        while i < self.borrows.len()
            invariant
                self.inv(),
                super::keeps_outputs(*old(self), *self),
                0 <= i <= self.borrows.keys_spec().len(),
            decreases self.borrows.keys_spec().len() - i,
        {
            let key = *self.borrows.key_at(i);
            if key.0 == peer {
                gone.push(key);
            }
            i = i + 1;
        }
        let mut j: usize = 0;
        while j < gone.len()
            invariant
                self.inv(),
                super::keeps_outputs(*old(self), *self),
                self.now == old(self).now,
                self.regions@.len() == old(self).regions@.len(),
                peer < REVOKING,
                0 <= j <= gone@.len(),
            decreases gone@.len() - j,
        {
            let (_, client, owner) = gone[j];
            if let Some(blocks) = self.borrows_remove(gone[j]) {
                // The same borrow taken again on another connection of the same number cannot
                // be, but a revocation already asked under this key keeps its blocks as well:
                // its answer releases both.
                let held_by = (peer + REVOKING, client, owner);
                let mut held: Vec<BlockId> = Vec::with_capacity(blocks.len());
                let mut b: usize = 0;
                while b < blocks.len()
                    invariant
                        0 <= b <= blocks@.len(),
                    decreases blocks@.len() - b,
                {
                    held.push(blocks[b]);
                    b = b + 1;
                }
                if let Some(prior) = self.borrows_remove(held_by) {
                    let mut p: usize = 0;
                    while p < prior.len()
                        invariant
                            0 <= p <= prior@.len(),
                        decreases prior@.len() - p,
                    {
                        held.push(prior[p]);
                        p = p + 1;
                    }
                }
                let (memories, pages) = self.held_extent(held.as_slice());
                let _ = self.borrows_insert(held_by, held);
                asked.push(Revoke {
                    peer,
                    client,
                    owner,
                    memories,
                    pages,
                });
            }
            j = j + 1;
        }
        asked
    }

    /// The backend answered a revocation the pool asked ([`Self::borrower_gone`]): nothing can
    /// read the borrowed blocks any more, and what nothing else holds is reclaimed. Returns
    /// whether the borrow was still held by its revocation; an answer the pool holds no such
    /// borrow for changes nothing.
    pub fn revoked(&mut self, answer: Revoked) -> (released: bool)
        requires
            old(self).inv(),
        ensures
            final(self).inv(),
            super::keeps_outputs(*old(self), *final(self)),
            final(self).now_spec() == old(self).now_spec(),
            final(self).num_regions_spec() == old(self).num_regions_spec(),
    {
        if answer.peer >= REVOKING {
            return false;
        }
        self.release_borrow((answer.peer + REVOKING, answer.client, answer.owner))
    }

    /// The borrow under `key` ends: what nothing else holds is reclaimed. Returns whether it
    /// stood.
    fn release_borrow(&mut self, key: (u64, ClientId, OwnerId)) -> (changed: bool)
        requires
            old(self).inv(),
        ensures
            final(self).inv(),
            super::keeps_outputs(*old(self), *final(self)),
            final(self).now == old(self).now,
            final(self).regions@.len() == old(self).regions@.len(),
    {
        let blocks = match self.borrows_remove(key) {
            Some(blocks) => blocks,
            None => return false,
        };
        let mut k: usize = 0;
        while k < blocks.len()
            invariant
                self.inv(),
                super::keeps_outputs(*old(self), *self),
                self.now == old(self).now,
                self.regions@.len() == old(self).regions@.len(),
                0 <= k <= blocks@.len(),
            decreases blocks@.len() - k,
        {
            self.reclaim(blocks[k]);
            k = k + 1;
        }
        self.sweep();
        self.return_due();
        true
    }

    /// What a revocation of `blocks` reaches: the memories that hold their content, by name,
    /// and every block's pages, by the names of their regions.
    fn held_extent(&self, blocks: &[BlockId]) -> (Vec<String>, Vec<NamedPage>)
        requires
            self.inv(),
    {
        let mut memories: Vec<String> = Vec::new();
        let mut pages: Vec<NamedPage> = Vec::new();
        let mut i: usize = 0;
        while i < blocks.len()
            invariant
                self.inv(),
                0 <= i <= blocks@.len(),
            decreases blocks@.len() - i,
        {
            let valid = if blocks[i] < self.blocks.len() {
                match &self.blocks[blocks[i]] {
                    Some(block) => Some(block.valid),
                    None => None,
                }
            } else {
                None
            };
            if let Some(valid) = valid {
                let (names, _) = self.memory_names(valid);
                let mut n: usize = 0;
                while n < names.len()
                    invariant
                        0 <= n <= names@.len(),
                    decreases names@.len() - n,
                {
                    let mut known = false;
                    let mut m: usize = 0;
                    while m < memories.len()
                        invariant
                            0 <= m <= memories@.len(),
                            n < names@.len(),
                        decreases memories@.len() - m,
                    {
                        if str_eq(memories[m].as_str(), names[n]) {
                            known = true;
                        }
                        m = m + 1;
                    }
                    if !known {
                        memories.push(names[n].to_owned());
                    }
                    n = n + 1;
                }
            }
            let named = self.named_pages(blocks[i]);
            let mut r: usize = 0;
            while r < named.len()
                invariant
                    0 <= r <= named@.len(),
                decreases named@.len() - r,
            {
                pages.push((named[r].0.as_str().to_owned(), named[r].1, named[r].2));
                r = r + 1;
            }
            i = i + 1;
        }
        (memories, pages)
    }

    /// Looks up `(class, pos)` in a lent-blocks slice.
    fn find_lent_block(reads: &[(u8, u32, BlockId)], class: u8, pos: u32) -> Option<BlockId> {
        let mut i: usize = 0;
        while i < reads.len()
            invariant
                0 <= i <= reads@.len(),
            decreases reads@.len() - i,
        {
            if reads[i].0 == class && reads[i].1 == pos {
                return Some(reads[i].2);
            }
            i = i + 1;
        }
        None
    }

    /// See [`crate::storage::Request::Import`]. R1: every position named is free, all or
    /// none take blocks, and the owner takes no other request until the task ends. A lender of
    /// this pool (`lender.endpoint` absent) must have its lend standing, or the import fails at
    /// once; its blocks at the same positions are what the task reads, and holds (R9).
    pub(crate) fn import(
        &mut self,
        queue: QueueId,
        request: RequestId,
        owner: OwnerId,
        tables: &[(u8, u32, u32)],
        (lender, push, transport): (Lender, bool, TransportCode),
    ) -> (res: Taken)
        requires
            old(self).inv(),
        ensures
            final(self).inv(),
            super::keeps_outputs(*old(self), *final(self)),
            final(self).now == old(self).now,
            final(self).regions@.len() == old(self).regions@.len(),
    {
        let client = queue.0;
        let group = match self.settled(client, owner) {
            Ok(idx) => self.owners.val_at(idx).group,
            Err(c) => return Err(c),
        };
        let memory = self.memory(client, group);

        // Each table's blocks: its class's size and its one region, with room for them all.
        let mut wanted: Vec<(u8, u32, u32, u8, u32)> = Vec::with_capacity(tables.len());
        let mut ti: usize = 0;
        while ti < tables.len()
            invariant
                self.inv(),
                super::keeps_outputs(*old(self), *self),
                0 <= ti <= tables@.len(),
            decreases tables@.len() - ti,
        {
            let (class, at, count) = tables[ti];
            let size = match self.class(client, class) {
                Ok(c) => c.units,
                Err(cause) => return Err(cause),
            };
            if size == 0 && !self.paged_class(client, class) {
                return Err(Cause::Size);
            }
            if count == 0 || !self.free_positions(client, owner, class, at, count) {
                return Err(Cause::Position);
            }
            let region = match self.region(client, group, class) {
                Ok(r) => r,
                Err(cause) => return Err(cause),
            };
            wanted.push((class, at, count, region, size));
            ti = ti + 1;
        }

        // A lender of this pool lends the blocks the copies read.
        let mut reads: Vec<LentBlock> = Vec::new();
        if lender.endpoint.is_none() {
            let lent = match self.lent_blocks(lender.session, lender.owner) {
                Some((_, blocks)) => blocks,
                None => return Ok(Some(Completion::Failed)),
            };
            reads = lent;
            let mut wi: usize = 0;
            while wi < wanted.len()
                invariant
                    self.inv(),
                    super::keeps_outputs(*old(self), *self),
                    self.now == old(self).now,
                    self.regions@.len() == old(self).regions@.len(),
                    0 <= wi <= wanted@.len(),
                decreases wanted@.len() - wi,
            {
                let (class, at, count, _, _) = wanted[wi];
                let mut offset: u32 = 0;
                while offset < count
                    invariant
                        self.inv(),
                        super::keeps_outputs(*old(self), *self),
                        self.now == old(self).now,
                        self.regions@.len() == old(self).regions@.len(),
                        0 <= offset <= count,
                    decreases count - offset,
                {
                    let pos = sat_add_u32(at, offset);
                    if Self::find_lent_block(reads.as_slice(), class, pos).is_none() {
                        return Ok(Some(Completion::Failed));
                    }
                    offset = offset + 1;
                }
                wi = wi + 1;
            }
        }

        // All or none: every region has room for all its classes' block sizes simultaneously
        // before any is taken (sorted by region id for determinism matching `BTreeMap`).
        // A class of a region takes units of the region now, as long as its free runs hold them;
        // a context class's blocks are pages its group's allocator places, and the import's task
        // starts once every one of them is placed.
        let mut taken: Vec<Vec<BlockId>> = Vec::with_capacity(wanted.len());
        let mut wi: usize = 0;
        while wi < wanted.len()
            invariant
                self.inv(),
                super::keeps_outputs(*old(self), *self),
                self.now == old(self).now,
                self.regions@.len() == old(self).regions@.len(),
                0 <= wi <= wanted@.len(),
                taken@.len() == wi,
            decreases wanted@.len() - wi,
        {
            let (class, _, count, region, size) = wanted[wi];
            let mut allocated: Vec<BlockId> = Vec::new();
            if !self.paged_class(client, class) {
                allocated = self.obtain(region, class, count, size, Validity::In(memory));
                if allocated.len() < count as usize {
                    // Nothing of the import is held: what was taken goes back.
                    let mut gone = taken;
                    gone.push(allocated);
                    self.reclaim_all(gone);
                    return Ok(Some(Completion::Shortage { owner: Some(owner) }));
                }
            }
            taken.push(allocated);
            wi = wi + 1;
        }
        let mut effects: Vec<Effect> = Vec::new();
        let mut waits = false;
        let mut wp: usize = 0;
        while wp < wanted.len()
            invariant
                self.inv(),
                super::keeps_outputs(*old(self), *self),
                self.now == old(self).now,
                self.regions@.len() == old(self).regions@.len(),
                taken@.len() == wanted@.len(),
                0 <= wp <= wanted@.len(),
            decreases wanted@.len() - wp,
        {
            let (class, at, count, _, _) = wanted[wp];
            if self.paged_class(client, class) {
                let mut sources: Vec<Option<Vec<Page>>> = Vec::new();
                let mut c: u32 = 0;
                while c < count
                    invariant
                        0 <= c <= count,
                    decreases count - c,
                {
                    sources.push(None);
                    c = c + 1;
                }
                if let Some((blocks, asked)) =
                    self.alloc_pages(queue, request, (owner, group, class, at), &sources, Continuation::Task)
                {
                    taken.set(wp, blocks);
                    let mut rest = asked;
                    while rest.len() > 0
                        decreases rest@.len(),
                    {
                        effects.push(rest.remove(0));
                    }
                    waits = true;
                }
            }
            wp = wp + 1;
        }
        if let Some(oidx) = self.owners_find(client, owner) {
            self.owner_set_moving(oidx, true);
        }

        let deadline = Some(Deadline::At(sat_add_u64(self.now, self.limits.0)));
        let mut copies: Vec<Copy> = Vec::new();
        let mut wi2: usize = 0;
        while wi2 < wanted.len()
            invariant
                self.inv(),
                super::keeps_outputs(*old(self), *self),
                self.now == old(self).now,
                self.regions@.len() == old(self).regions@.len(),
                taken@.len() == wanted@.len(),
                0 <= wi2 <= wanted@.len(),
                forall|c: int| 0 <= c < copies@.len() ==> !(#[trigger] copies@[c]).fill,
            decreases wanted@.len() - wi2,
        {
            let (class, at, count, _, _) = wanted[wi2];
            let blk_list_len = taken[wi2].len();
            let mut bi: usize = 0;
            while bi < blk_list_len && (bi as u64) < (count as u64)
                invariant
                    self.inv(),
                    super::keeps_outputs(*old(self), *self),
                    self.now == old(self).now,
                    self.regions@.len() == old(self).regions@.len(),
                    taken@.len() == wanted@.len(),
                    wi2 < wanted@.len(),
                    blk_list_len == taken@[wi2 as int]@.len(),
                    0 <= bi <= blk_list_len,
                    forall|c: int| 0 <= c < copies@.len() ==> !(#[trigger] copies@[c]).fill,
                decreases blk_list_len - bi,
            {
                let position = sat_add_u32(at, bi as u32);
                let write_id = taken[wi2][bi];
                let mut copy_reads: Vec<BlockId> = Vec::new();
                if let Some(read_id) = Self::find_lent_block(reads.as_slice(), class, position) {
                    self.retain_block(read_id);
                    copy_reads.push(read_id);
                }
                copies.push(Copy {
                    memory,
                    reads: copy_reads,
                    write: write_id,
                    to: Target::Import {
                        owner,
                        class,
                        at: position,
                    },
                    fill: false,
                    deadline,
                });
                bi = bi + 1;
            }
            wi2 = wi2 + 1;
        }

        let task = (queue, request);
        self.hold_copies(task, copies);
        self.imports_insert(
            task,
            Import {
                owner,
                lender,
                push,
                transport,
            },
        );
        self.responses_insert(task, Vec::new());
        if !waits {
            self.begin_span(task);
            self.started.push_back(task);
        }
        self.apply(effects);
        Ok(None)
    }

    pub fn import_work(&self, task: (QueueId, RequestId)) -> Option<ImportWork>
        requires
            self.inv(),
    {
        let idx = match self.imports_find(task) {
            Some(i) => i,
            None => return None,
        };
        let importing = self.imports.val_at(idx);
        let client = task.0.0;
        let memory = match self.owners_find(client, importing.owner) {
            Some(oidx) => {
                let grp = self.owners.val_at(oidx).group;
                match self.groups_find(client, grp) {
                    Some(gidx) => {
                        let m = self.groups.val_at(gidx).memory as usize;
                        if m < self.memories.len() {
                            self.memories[m].0.as_str().to_owned()
                        } else {
                            String::new()
                        }
                    }
                    None => String::new(),
                }
            }
            None => String::new(),
        };
        let lender_memory = if importing.lender.endpoint.is_none() {
            match self.owners_find(importing.lender.session, importing.lender.owner) {
                Some(oidx) => {
                    let grp = self.owners.val_at(oidx).group;
                    match self.groups_find(importing.lender.session, grp) {
                        Some(gidx) => {
                            let m = self.groups.val_at(gidx).memory as usize;
                            if m < self.memories.len() {
                                Some(self.memories[m].0.as_str().to_owned())
                            } else {
                                None
                            }
                        }
                        None => None,
                    }
                }
                None => None,
            }
        } else {
            None
        };
        let mut pages: Vec<(u8, u32, Vec<NamedPage>, Vec<NamedPage>)> = Vec::new();
        if let Some(cidx) = self.copies_find(task) {
            let copies = self.copies.val_at(cidx);
            let mut ci: usize = 0;
            while ci < copies.len()
                invariant
                    self.inv(),
                    0 <= ci <= copies@.len(),
                decreases copies@.len() - ci,
            {
                if let Target::Import { class, at,.. } = copies[ci].to {
                    let write_pages = self.named_pages(copies[ci].write);
                    let read_pages = if copies[ci].reads.len() > 0 {
                        self.named_pages(copies[ci].reads[0])
                    } else {
                        Vec::new()
                    };
                    pages.push((class, at, write_pages, read_pages));
                }
                ci = ci + 1;
            }
        }
        Some(ImportWork {
            lender: clone_lender(&importing.lender),
            push: importing.push,
            transport: importing.transport,
            memory,
            pages,
            lender_memory,
        })
    }

    /// An import's task ended: the owner takes requests again, and with every page copied its
    /// blocks enter its table, private, responded to with `Imported` with their runs; otherwise they
    /// are released when the copies are dropped, responded to with `Failed`.
    pub(crate) fn imported(
        &mut self,
        task: (QueueId, RequestId),
        copies: &[Copy],
        ok: bool,
    ) -> (res: Option<Completion>)
        requires
            old(self).inv(),
        ensures
            final(self).inv(),
            super::keeps_outputs(*old(self), *final(self)),
            final(self).now == old(self).now,
            final(self).regions@.len() == old(self).regions@.len(),
    {
        let importing = match self.imports_remove(task) {
            Some(imp) => imp,
            None => return None,
        };
        let client = task.0.0;
        let oidx = match self.owners_find(client, importing.owner) {
            Some(i) => i,
            None => return None,
        };
        self.owner_set_moving(oidx, false);
        if !ok {
            return Some(Completion::Failed);
        }
        let mut runs: Vec<crate::storage::Page> = Vec::new();
        let mut ci: usize = 0;
        while ci < copies.len()
            invariant
                self.inv(),
                super::keeps_outputs(*old(self), *self),
                self.now == old(self).now,
                self.regions@.len() == old(self).regions@.len(),
                0 <= ci <= copies@.len(),
            decreases copies@.len() - ci,
        {
            if let Target::Import { class, at,.. } = copies[ci].to {
                let write_id = copies[ci].write;
                self.own_block(write_id);
                self.retain_block(write_id);
                let stated = self.block_stated(write_id);
                let mut si: usize = 0;
                while si < stated.len()
                    invariant
                        0 <= si <= stated@.len(),
                    decreases stated@.len() - si,
                {
                    runs.push(stated[si]);
                    si = si + 1;
                }
                if let Some(oi) = self.owners_find(client, importing.owner) {
                    if let Some(prev) =
                        self.owner_table_insert(oi, class, at, Held::Private(write_id))
                    {
                        if prev.is_private() {
                            self.disown_block(prev.block_id());
                        }
                        self.reclaim(prev.block_id());
                    }
                }
            }
            ci = ci + 1;
        }
        let mut ci2: usize = 0;
        while ci2 < copies.len()
            invariant
                self.inv(),
                super::keeps_outputs(*old(self), *self),
                self.now == old(self).now,
                self.regions@.len() == old(self).regions@.len(),
                0 <= ci2 <= copies@.len(),
            decreases copies@.len() - ci2,
        {
            ci2 = ci2 + 1;
        }
        Some(Completion::Imported { pages: runs })
    }
}

} // verus!
