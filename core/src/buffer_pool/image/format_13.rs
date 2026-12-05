//! Images of format 13, which builds before format 14 wrote and which this build still reads
//! ([`super::FORMATS`]), so that a Storage Server of such a build passes itself on in place to
//! this one. Format 13 differs from format 14 only in its ledgers: a ledger of format 13 states
//! its fixed blocks as one list, `unmovable`, without the queue pairs whose tables name them.
//!
//! Reading one ([`PoolImage::into_named`]) keeps every block it states unmovable fixed for the
//! ledger's life: the image cannot tell which queue pair names it (the previous lessee, a pin's
//! queue pair, another session's step) nor whether that queue pair's session is still open, so
//! the ledger names the block for [`UNSTATED`], whose name fixes it whoever holds the lease and
//! survives every close. That is what the build that wrote the image did: it cleared `unmovable`
//! only when a block's last reference went, and its page set's number is not used again. Every
//! name made after the restore follows format 14's rules, and its block becomes movable when the
//! session that named it closes. A pool resumed from such an image states the fixity of every
//! live page to its lessee's allocator once ([`BufferPool::resume_format_13`]), since the build
//! that wrote it stated none.

use std::collections::BTreeSet;

use vstd::prelude::*;

use super::super::arena::{
    self, Demand, Flight, ImageArena, Question, Retirement, Stamp, UNSTATED,
};
use super::super::machine::Output;
use super::super::{BlockId, BufferPool, ClientId, QueueId};
use super::{
    ImageBlock, ImageClass, ImageCopy, ImageEntry, ImageGroup, ImageGroupId, ImageImport, ImageKey,
    ImageOwner, ImagePlacing, ImageRanges, ImageRegion, ImageSegment,
};

verus! {

/// A ledger as an image of format 13 states it: format 14's ledger with `unmovable` in place of
/// its names, the previous lessee's session and the blocks late for an open question.
#[derive(Debug, PartialEq, Eq)]
#[cfg_attr(not(verus_keep_ghost), derive(Clone))]
#[cfg_attr(all(not(verus_keep_ghost), feature = "serde"), derive(serde::Serialize))]
#[cfg_attr(all(not(verus_keep_ghost), feature = "serde"), derive(serde::Deserialize))]
pub struct ImageLedger {
    pub owner: QueueId,
    pub lessee: QueueId,
    /// The blocks no move may start for: those live when the lessee took the lease, and those
    /// another session's step or pin named.
    pub unmovable: Vec<BlockId>,
    pub arenas: Vec<ImageArena>,
    pub completed: Vec<Stamp>,
    pub writers: Vec<Stamp>,
    pub retirements: Vec<Retirement>,
    pub flights: Vec<Flight>,
    pub question: Question,
    pub pending: Vec<Vec<Demand>>,
    pub fresh: bool,
    pub next_id: u64,
    pub refusals: u64,
}

impl ImageLedger {
    /// The ledger as format 14 states it: each unmovable block named for [`UNSTATED`], which
    /// keeps it fixed for the ledger's life; `lessee_open`, whether the lessee's session is open,
    /// which the pool's sessions tell; and no block late for the open question, since the build
    /// that wrote the image stated no fixity while a question was open. Every other field as it
    /// is. Linear in the number of unmovable blocks.
    pub fn into_named(self, lessee_open: bool) -> (res: arena::ImageLedger)
        ensures
            res.names@ == self.unmovable@.map_values(|b: BlockId| (b, UNSTATED)),
            res.owner == self.owner,
            res.lessee == self.lessee,
            res.lessee_open == lessee_open,
            res.late@ == Seq::<BlockId>::empty(),
            res.arenas@ == self.arenas@,
            res.completed@ == self.completed@,
            res.writers@ == self.writers@,
            res.retirements@ == self.retirements@,
            res.flights@ == self.flights@,
            res.question == self.question,
            res.pending@ == self.pending@,
            res.fresh == self.fresh,
            res.next_id == self.next_id,
            res.refusals == self.refusals,
    {
        let unmovable = &self.unmovable;
        let mut names: Vec<(BlockId, QueueId)> = Vec::with_capacity(unmovable.len());
        let mut i: usize = 0;
        while i < unmovable.len()
            invariant
                0 <= i <= unmovable@.len(),
                names@ == unmovable@.subrange(0, i as int).map_values(|b: BlockId| (b, UNSTATED)),
            decreases unmovable@.len() - i,
        {
            names.push((unmovable[i], UNSTATED));
            proof {
                assert(unmovable@.subrange(0, i + 1) =~= unmovable@.subrange(0, i as int).push(unmovable@[i as int]));
                assert(names@ =~= unmovable@.subrange(0, i + 1).map_values(|b: BlockId| (b, UNSTATED)));
            }
            i = i + 1;
        }
        proof {
            assert(unmovable@.subrange(0, unmovable@.len() as int) =~= unmovable@);
        }
        arena::ImageLedger {
            owner: self.owner,
            lessee: self.lessee,
            names,
            lessee_open,
            late: Vec::new(),
            arenas: self.arenas,
            completed: self.completed,
            writers: self.writers,
            retirements: self.retirements,
            flights: self.flights,
            question: self.question,
            pending: self.pending,
            fresh: self.fresh,
            next_id: self.next_id,
            refusals: self.refusals,
        }
    }
}

/// A pool's image of format 13: format 14's [`super::PoolImage`] field for field, its ledgers
/// of format 13 ([`ImageLedger`]).
#[derive(Debug, PartialEq, Eq)]
#[cfg_attr(not(verus_keep_ghost), derive(Clone))]
#[cfg_attr(all(not(verus_keep_ghost), feature = "serde"), derive(serde::Serialize))]
#[cfg_attr(all(not(verus_keep_ghost), feature = "serde"), derive(serde::Deserialize))]
pub struct PoolImage {
    pub classes: Vec<(ClientId, Vec<ImageClass>, u8)>,
    pub regions: Vec<ImageRegion>,
    pub spaces: Vec<String>,
    pub memories: Vec<(String, Option<u32>)>,
    pub quota: Vec<ImageRanges>,
    pub segments: Vec<Vec<(ImageSegment, u32, u32)>>,
    pub blocks: Vec<ImageBlock>,
    pub cache: Vec<(ImageKey, ImageEntry)>,
    pub owners: Vec<(ClientId, u64, ImageOwner)>,
    pub groups: Vec<(ClientId, ImageGroupId, ImageGroup)>,
    pub copies: Vec<(QueueId, u64, Vec<ImageCopy>)>,
    pub responses: Vec<(QueueId, u64, Vec<ImageKey>)>,
    pub sessions: Vec<(ClientId, u64)>,
    pub trial: Vec<(u64, bool)>,
    pub numbers: Vec<(QueueId, (u64, u64))>,
    pub limits: (u64, u64),
    pub now: u64,
    pub completions: Vec<(QueueId, Vec<u8>)>,
    pub started: Vec<(QueueId, u64)>,
    pub stopped: Vec<(QueueId, u64)>,
    pub holds: Vec<(u64, Vec<u32>)>,
    pub lends: Vec<(ClientId, u64, u64, u16)>,
    pub imports: Vec<(QueueId, u64, ImageImport)>,
    pub borrows: Vec<(u64, ClientId, u64, Vec<u32>)>,
    pub ledgers: Vec<ImageLedger>,
    pub placing: Vec<(u64, ImagePlacing)>,
    pub places: Vec<((u32, u64), u32)>,
    pub next_set: u64,
}

} // verus!

impl PoolImage {
    /// The image in format 14: every ledger named as [`ImageLedger::into_named`] states, its
    /// lessee's session open exactly when the image's sessions hold the lessee's client. That is
    /// the value a pool of format 14 keeps: a ledger is made for, or leased to, a queue pair of a
    /// session being admitted or open, and the close of the lessee's session, which every ledger
    /// hears before the session leaves the pool's sessions, ends it. A later lease then names
    /// every live block for a previous lessee whose session is open, whose tables may name them,
    /// and for none whose session closed, whose tables are gone. Linear in the image, but for
    /// the set of open clients, which is ordered.
    #[must_use]
    pub fn into_named(self) -> super::PoolImage {
        let open: BTreeSet<ClientId> = self.sessions.iter().map(|(client, _)| *client).collect();
        let ledgers = self
            .ledgers
            .into_iter()
            .map(|ledger| {
                let lessee_open = open.contains(&ledger.lessee.0);
                ledger.into_named(lessee_open)
            })
            .collect();
        super::PoolImage {
            classes: self.classes,
            regions: self.regions,
            spaces: self.spaces,
            memories: self.memories,
            quota: self.quota,
            segments: self.segments,
            blocks: self.blocks,
            cache: self.cache,
            owners: self.owners,
            groups: self.groups,
            copies: self.copies,
            responses: self.responses,
            sessions: self.sessions,
            trial: self.trial,
            numbers: self.numbers,
            limits: self.limits,
            now: self.now,
            completions: self.completions,
            started: self.started,
            stopped: self.stopped,
            holds: self.holds,
            lends: self.lends,
            imports: self.imports,
            borrows: self.borrows,
            ledgers,
            placing: self.placing,
            places: self.places,
            next_set: self.next_set,
        }
    }
}

impl BufferPool {
    /// Reconstructs a pool from an image of format 13 ([`PoolImage::into_named`]) as
    /// [`BufferPool::resume`] does, and has every ledger state the fixity of its live pages to
    /// its lessee's allocator, which the build that wrote the image never told: the allocator
    /// then moves none of the blocks that stay fixed.
    ///
    /// # Errors
    ///
    /// Fails as [`BufferPool::resume`] does.
    pub fn resume_format_13(image: PoolImage) -> Result<(Self, Vec<Output>), String> {
        let (mut pool, outstanding) = Self::resume(image.into_named())?;
        pool.restate_fixity();
        Ok((pool, outstanding))
    }
}
