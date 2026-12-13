//! The allocator: where every page lies, in every arena of a host.
//!
//! An **arena** is one range of memory the base maps once and changes only when its quota
//! changes: a GPU's (the device KV cache, encoder outputs, latents) or a host's (the host copies
//! of pages). Device virtual-memory mapping operations incur host driver overhead, so no
//! request's life changes one.
//!
//! A **page** is what a kernel reads from one starting address: one layer's keys and values over
//! one page of tokens, one layer's recurrent state matrix, one layer's convolution window. The
//! base records each page's arena and offset in the tables the kernels read (block tables, state
//! tables), so a page may lie anywhere in its arena.
//!
//! A **move** copies a page to another place, in its arena, in another arena of the host, or to
//! a tier (a store addressed by key, [`crate::tier::Tier`]), and repoints the tables. Device
//! copies are fast, so free memory that lies scattered is made one free range by moving pages,
//! not by remapping.
//!
//! The allocator chooses offsets, the optional copies kept and the moves, and holds no memory.
//! The base copies, repoints and frees, and refuses a choice that breaks its invariants: live
//! pages of an arena never overlap and lie inside it at their alignment; bytes a page left are
//! written again only after every step that may read them ended; a move copies after the page's
//! last writer ended, repoints, and frees the source after its readers ended. A wrong choice
//! therefore costs memory or a refusal and never corrupts a page.
//!
//! An allocator learns an arena from the base the first time it names it: its bytes and
//! allocation quantum ([`arenas`], [`Arena::granularity`]) and the pages the base already holds
//! there ([`held`]), which an instance that takes over from another (a deployment's after an
//! update or a promotion, the built-in one after a fault) has never placed itself. An arena two
//! epochs share may be full of the other epoch's pages when an instance first names it, so the
//! base streams them in bounded batches, and each batch the call reads replenishes its budget:
//! the budget bounds what an allocator does per batch of pages it learns, not per arena, and the
//! call that learns an arena of any size runs within it as long as its work per page stays within
//! the batch's share.
//!
//! An allocator indexes an arena's bytes as well as its pages: the call that first names an
//! arena, or first names it after its bytes changed (a target's arena grows as its device's quota
//! gives it room, and shrinks to make room), may build or rebuild an index over the whole arena,
//! and a migration may rank every place of every arena. The base gives such a call fuel for that
//! work as it does for the items it names: an arena counts one item for every
//! [`Arena::granularity`] bytes of it, in a call that names it for the first time at its bytes
//! (counted at the larger of its bytes before and after a change), and in every `migrate`. A call
//! names an arena by a demand or a page there, and the base gives fuel for an arena's index once,
//! to the first call that names it at its bytes: an allocator brings its index of every arena a
//! call names up to the arena's bytes within that call, even when it then places nothing there,
//! for no later call is given that fuel again. A `migrate`'s count of the arenas it does not name
//! is fuel for its ranking alone, which leaves each to be counted in the next call that names it.

pub mod arena;
pub mod slab;

use serde::{Deserialize, Serialize};

use crate::base;
pub use crate::boundary::{Arena, Medium, Page};
use crate::interface;
use crate::request::Request;

/// Where a page's bytes are: a place in an arena, or a tier by its registered name, where the
/// page's key names them.
#[derive(Clone, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum Location {
    Page(Page),
    Tier(String),
}

/// A page a step needs, or a copy the base may keep.
///
/// A call names a demand for every page of every request it places (an admission of a long
/// prompt names thousands), so a demand's message holds only what an allocator reads: its
/// request crosses the module boundary as its identifier alone (`request_id`).
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Demand {
    /// The request whose context grows, or whose page the copy duplicates: the view of the
    /// request by its identifier, whose fields the base serves when read ([`Request::pending`]).
    #[serde(with = "request_id")]
    pub request: Request,
    /// The context, as its index in the model's declaration.
    pub context: usize,
    /// The arena the page goes in.
    pub arena: u32,
    /// The page's bytes.
    pub bytes: u64,
    /// The alignment its kernel reads it at: the offset must be a multiple of it.
    pub align: u64,
    /// The position after the page's last one: the page holds the request's context up to it.
    pub position: u32,
    /// Whether the base may go without the page. An optional page is a copy kept only so that a
    /// later request that reads the same prefix finds it: a recurrent state at a boundary, a host
    /// copy of a device page, a device copy of a host page or a tier's (a prefetch). Every other
    /// page is required.
    pub optional: bool,
    /// What the page copies: `None` for bytes a step computes, else where they are now.
    pub copy_of: Option<Location>,
}

/// The message of a demand's request: its identifier, which the request's view is made from
/// again on the other side of the boundary ([`Request::new`]).
///
/// The base's ledger records a page's request by its identifier alone, and an allocator reads a
/// request only through the fields the base serves by it, so the fields a handler states when it
/// submits a request (its action, extra fields, protocol state, reply-to address) have no value
/// in a demand. Encoding the request's whole message would decode and drop them for every page
/// of every call, a cost that grows with every field a handler's request gains.
mod request_id {
    use serde::{Deserialize, Deserializer, Serialize, Serializer};

    use crate::request::{Request, RequestId};

    pub(super) fn serialize<S: Serializer>(
        request: &Request,
        serializer: S,
    ) -> Result<S::Ok, S::Error> {
        request.id().serialize(serializer)
    }

    pub(super) fn deserialize<'de, D: Deserializer<'de>>(
        deserializer: D,
    ) -> Result<Request, D::Error> {
        let id = RequestId::deserialize(deserializer)?;

        Ok(Request::new(id, None))
    }
}

/// A page that moves to `to`: the free bytes of a place, or a tier.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct Move {
    pub page: Page,
    pub to: Location,
}

/// A page size whose free places the base asks about ([`Allocator::room`]): pages of `bytes`
/// at alignment `align` in arena `arena`, counted up to `enough`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct Room {
    pub arena: u32,
    pub bytes: u64,
    pub align: u64,
    /// The count past which the base reads no difference: an allocator may stop counting there
    /// and answer `enough`.
    pub enough: u64,
}

/// An allocator's room for one size of a [`Room`] question, in pages of the size, each at most
/// the question's `enough`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct Fit {
    /// The pages `allocate` would place now without a move.
    pub now: u64,
    /// The pages `allocate` would place once the moves the allocator chooses at the next
    /// `migrate` with nothing unplaced, and those it chose before that are still in flight,
    /// complete: at least `now`. The allocator chooses those moves itself, for the sizes whose
    /// `now` fell short at the last `room` (a compaction). The base places no step's pages in
    /// room still to be made: it keeps its reserve by `now`, and asks the moves whenever `now`
    /// falls short of this.
    pub after_moves: u64,
}

/// The free memory an allocator keeps for one page size of a [`Allocator::vacancy`] question,
/// in its own units of placement: the free cells of the size's arena, which a page of any size
/// may take, and the vacant slots of the size, which only a page of the size takes. A size whose
/// pages find no room while its arena has free bytes has neither: its arena's free bytes lie in
/// slots of other sizes, which only a move or an eviction of their pages makes room of.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct Vacancy {
    /// The free cells of the size's arena: whole units of placement no page holds.
    pub cells: u64,
    /// The cells of the size's arena that become free once the moves in flight out of them end.
    pub closing: u64,
    /// The cells one run of the size's slots takes: the free cells a page of the size needs
    /// when no slot of its size is vacant.
    pub span: u64,
    /// The vacant slots of the size: places already given to pages of the size that no page
    /// holds.
    pub slots: u64,
}

/// Where every page lies. A deployment registers one ([`crate::register::policy::allocator`]) at
/// the key `allocator`; the built-in packages register `slab` there.
///
/// The base calls the methods by their declaration order ([`crate::abi::allocator`]).
#[interface]
pub trait Allocator: crate::Checkpointable {
    /// Every step: the offset of each page of `demands` in its arena, in order; `None` where it
    /// finds no room, or leaves an optional page out.
    fn allocate(&mut self, demands: &[Demand]) -> Vec<Option<u64>>;

    /// Pages that are gone: a request ended or was preempted, its window passed them, a shared
    /// page was reclaimed, or a move completed (its source).
    fn deallocate(&mut self, pages: &[Page]);

    /// The pages to move, in the order the base moves them: when `allocate` left the required
    /// pages of `unplaced` without room, the moves that make it (the base then asks `allocate`
    /// for them again); and every step with none unplaced, the moves the allocator wants on its
    /// own, such as a cold page to the host or a tier, or a host page back to a device.
    fn migrate(&mut self, unplaced: &[Demand]) -> Vec<Move>;

    /// After every step, once the cache runs near full: for each size of `sizes`, how many more
    /// pages of it `allocate` would place now without a move, and once the allocator's own moves
    /// complete ([`Fit`]), each at most its `enough`. The answers hold together: a place counted
    /// for one size of the call is not counted for another, so the base may take every size's
    /// room at once. The base keeps that many free ahead of the steps in flight by evicting cached
    /// blocks no request holds, so that a step's pages find room on their first `allocate`: it
    /// evicts what `now` lacks, since the steps formed before a compaction's moves complete place
    /// their pages in the room that is there, and asks the allocator's moves at the next
    /// `migrate` with nothing unplaced whenever `now` falls short of `after_moves`. Neither count
    /// may include a place `allocate` would refuse, and the moves the next `migrate` chooses must
    /// make `after_moves` true once they complete. An allocator that does not answer (the
    /// default, a reply of another length) leaves the base to count the arena's free bytes
    /// instead.
    fn room(&mut self, sizes: &[Room]) -> Vec<Fit> {
        let _ = sizes;
        Vec::new()
    }

    /// Pages the base refuses to move (`fixed`), or moves again (not `fixed`): pages whose blocks
    /// another engine's tables name as well, such as every page live when the arena's lease
    /// passed to this engine, a page another session pins, or one a step of an engine without
    /// the lease placed. From the call that fixes a page until the call that releases it or the
    /// `deallocate` that names it, `migrate` chooses no move of it, and `room` counts no place
    /// that moving it would free; places fixed are stated before any call that follows them, so
    /// an allocator that keeps to this never has a move refused for it. A new instance is told
    /// every page fixed before it answers. The default ignores them, which leaves the base to
    /// refuse the moves it chooses of fixed pages.
    fn fix(&mut self, pages: &[Page], fixed: bool) {
        let _ = (pages, fixed);
    }

    /// The free memory the allocator keeps for each size of `sizes` (`(arena, bytes,
    /// alignment)` each, as a [`Room`] names a size), in order ([`Vacancy`]): what a shortage's
    /// record states beside the room `room` counts, so that its reader sees where an arena's
    /// free bytes lie. It reads and changes nothing the allocator places by, and names no arena
    /// for the index the base gives fuel for: an arena the allocator has not named yet answers
    /// none of each. An allocator that does not answer (the default, a reply of another length)
    /// leaves the record without it.
    fn vacancy(&self, sizes: &[(u32, u64, u64)]) -> Vec<Vacancy> {
        let _ = sizes;
        Vec::new()
    }

    /// Whether the arenas `arenas`, each holding no page and of the bytes its descriptor states,
    /// place together every page of `pages`: `enough` pages of each size, the sizes of one arena
    /// sharing its room; an arena of `pages` that `arenas` does not describe holds nothing. The
    /// base asks it of the pages a request's contexts hold at most, with each arena described at
    /// the bytes it reaches, before it admits the request and when the request finds no room: a
    /// request no arena could ever hold is refused, or ends at the cache's capacity, rather than
    /// wait for room nothing would ever free. It is a function of the allocator's own placement
    /// rules and of its arguments alone: it reads no page the allocator placed, and it changes
    /// and reserves nothing.
    fn holds(&self, arenas: &[Arena], pages: &[Room]) -> bool;
}

/// Every arena of the host, by its number.
pub fn arenas() -> Vec<Arena> {
    base::allocator_arenas()
}

/// The pages the base holds in arena `arena`, by offset: every page placed there and not yet
/// given to [`Allocator::deallocate`], whichever allocator instance placed it, both places of a
/// move in flight included. An instance reads them the first time it names an arena, so that it
/// places nothing over pages an instance before it placed; the base answers during any call.
///
/// The pages are streamed from the base in host-bounded batches as the iterator is advanced, and
/// each batch replenishes the call's budget the first time the call reads it: an allocator that
/// records each page as it comes learns an arena of any size within its budget, while one that
/// collects them all before its work does that work under one budget.
pub fn held(arena: u32) -> impl Iterator<Item = Page> {
    // The cursor: the byte the next batch starts at, and the batch being read; a batch of none
    // ends the pages. Pages of one arena never overlap, so the byte after a batch's last page's
    // first byte starts the next one.
    let mut from = Some(0u64);
    let mut batch = Vec::new().into_iter();

    std::iter::from_fn(move || {
        loop {
            if let Some(page) = batch.next() {
                return Some(page);
            }
            let start = from?;
            let fetched = base::allocator_held(arena, start);
            from = fetched
                .last()
                .and_then(|last| last.offset.max(start).checked_add(1));
            batch = fetched.into_iter();
        }
    })
}

#[cfg(all(test, not(target_arch = "wasm32")))]
mod tests {
    use super::*;
    use crate::abi;
    use crate::interface::Interface;
    use crate::request::RequestId;

    /// An allocator whose every answer is made of what it was asked, so a reply names the method
    /// that made it.
    #[derive(Default)]
    struct Echo {
        deallocated: Vec<Page>,
        fixed: Vec<(Page, bool)>,
    }

    impl crate::Checkpointable for Echo {}

    impl Allocator for Echo {
        fn allocate(&mut self, demands: &[Demand]) -> Vec<Option<u64>> {
            demands
                .iter()
                .map(|demand| Some(demand.request.id().0 + demand.bytes))
                .collect()
        }

        fn deallocate(&mut self, pages: &[Page]) {
            self.deallocated.extend_from_slice(pages);
        }

        fn migrate(&mut self, unplaced: &[Demand]) -> Vec<Move> {
            unplaced
                .iter()
                .map(|demand| Move {
                    page: Page {
                        arena: demand.arena,
                        offset: 0,
                        bytes: demand.bytes,
                    },
                    to: Location::Tier("mooncake".to_owned()),
                })
                .collect()
        }

        fn fix(&mut self, pages: &[Page], fixed: bool) {
            self.fixed.extend(pages.iter().map(|page| (*page, fixed)));
        }

        fn vacancy(&self, sizes: &[(u32, u64, u64)]) -> Vec<Vacancy> {
            sizes
                .iter()
                .map(|&(arena, bytes, align)| Vacancy {
                    cells: u64::from(arena),
                    closing: 0,
                    span: align,
                    slots: bytes,
                })
                .collect()
        }

        fn holds(&self, arenas: &[Arena], pages: &[Room]) -> bool {
            arenas.len() == pages.len()
        }
    }

    /// The base calls a registered allocator's methods at the indices `abi::allocator` states,
    /// with their arguments and replies in the boundary's encoding; a demand's request arrives as
    /// the view of its identifier.
    #[test]
    fn the_base_reaches_each_method_at_its_index() {
        let mut echo = Echo::default();
        let demand = Demand {
            request: Request::new(RequestId(7), None),
            context: 1,
            arena: 2,
            bytes: 4096,
            align: 256,
            position: 64,
            optional: false,
            copy_of: Some(Location::Page(Page {
                arena: 3,
                offset: 8192,
                bytes: 4096,
            })),
        };
        let page = Page {
            arena: 2,
            offset: 0,
            bytes: 4096,
        };
        let mut call = |method: u32, input: Vec<u8>| -> Vec<u8> {
            let reply = <dyn Allocator as Interface>::dispatch(&mut echo, method, &input).unwrap();
            assert_eq!(reply[0], 0, "method {method} succeeds");
            reply[1..].to_vec()
        };

        let offsets = call(
            abi::allocator::ALLOCATE,
            abi::encode(&(vec![demand.clone()],)).unwrap(),
        );
        assert_eq!(
            abi::decode::<Vec<Option<u64>>>(&offsets).unwrap(),
            [Some(7 + 4096)]
        );

        let moves = call(
            abi::allocator::MIGRATE,
            abi::encode(&(vec![demand],)).unwrap(),
        );
        assert_eq!(
            abi::decode::<Vec<Move>>(&moves).unwrap(),
            [Move {
                page,
                to: Location::Tier("mooncake".to_owned()),
            }]
        );

        call(
            abi::allocator::DEALLOCATE,
            abi::encode(&(vec![page],)).unwrap(),
        );
        call(
            abi::allocator::FIX,
            abi::encode(&(vec![page], true)).unwrap(),
        );
        call(
            abi::allocator::FIX,
            abi::encode(&(vec![page], false)).unwrap(),
        );
        let vacancy = call(
            abi::allocator::VACANCY,
            abi::encode(&(vec![(2u32, 4096u64, 256u64)],)).unwrap(),
        );
        assert_eq!(
            abi::decode::<Vec<Vacancy>>(&vacancy).unwrap(),
            [Vacancy {
                cells: 2,
                closing: 0,
                span: 256,
                slots: 4096,
            }]
        );
        let room = Room {
            arena: 2,
            bytes: 4096,
            align: 256,
            enough: 3,
        };
        let holds = call(
            abi::allocator::HOLDS,
            abi::encode(&(
                vec![Arena {
                    index: 2,
                    medium: Medium::Device,
                    bytes: 1 << 20,
                    pages: vec![(4096, 256)],
                    granularity: 0,
                    fenced: Vec::new(),
                }],
                vec![room],
            ))
            .unwrap(),
        );
        assert!(abi::decode::<bool>(&holds).unwrap());
        assert_eq!(echo.deallocated, [page]);
        assert_eq!(echo.fixed, [(page, true), (page, false)]);
    }

    #[test]
    fn slabs_occupied_bytes_counts_carved_small_class_cells_beyond_held_bytes() {
        const LARGE: u64 = 28_864_512;
        const SMALL_A: u64 = 2_304;
        const SMALL_B: u64 = 15_360;
        const ARENA_BYTES: u64 = 256 * 1024 * 1024;
        let arena = Arena {
            index: 0,
            medium: Medium::Device,
            bytes: ARENA_BYTES,
            pages: vec![(SMALL_A, 256), (SMALL_B, 256), (LARGE, 256)],
            granularity: 0,
            fenced: Vec::new(),
        };
        let mut slabs = slab::Slabs::new_native(1, u64::MAX, vec![arena]);
        assert_eq!(slabs.held_bytes(0), 0);
        assert_eq!(slabs.occupied_bytes(0), 0);

        let demand = |bytes: u64| Demand {
            request: Request::new(RequestId(1), None),
            context: 0,
            arena: 0,
            bytes,
            align: 256,
            position: 0,
            optional: false,
            copy_of: None,
        };
        let offsets = slabs.allocate_native(&[demand(SMALL_A), demand(SMALL_B)], |_| 0);
        let off_a = offsets[0].expect("small class A placed");
        let off_b = offsets[1].expect("small class B placed");

        // Two small pages hold ~17 KiB logically, yet carve two whole LARGE-sized slab cells.
        assert_eq!(slabs.held_bytes(0), SMALL_A + SMALL_B);
        assert_eq!(slabs.occupied_bytes(0), 2 * LARGE);

        // A bounded shrink below the higher carved cell must still count past-end occupied cells.
        slabs.set_arena_quota(0, LARGE);
        assert_eq!(slabs.occupied_bytes(0), 2 * LARGE);

        // Releasing both small pages frees both runs and returns occupied bytes to zero.
        slabs.deallocate_native(&[
            Page {
                arena: 0,
                offset: off_a,
                bytes: SMALL_A,
            },
            Page {
                arena: 0,
                offset: off_b,
                bytes: SMALL_B,
            },
        ]);
        assert_eq!(slabs.held_bytes(0), 0);
        assert_eq!(slabs.occupied_bytes(0), 0);
    }
}
