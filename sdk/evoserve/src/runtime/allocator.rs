//! The allocator: where every page lies, in every arena of a host.
//!
//! An **arena** is one range of memory the base maps once and changes only when its quota
//! changes: a GPU's (the device KV cache, encoder outputs, latents) or a host's (the host copies
//! of pages). Changing a GPU mapping costs about 72 µs to map and 42 µs to unmap 2 MiB of host
//! time on a GB200 (`platform`'s `mapping::frame_mapping_costs_against_copies`), so no request's
//! life changes one.
//!
//! A **page** is what a kernel reads from one starting address: one layer's keys and values over
//! one page of tokens, one layer's recurrent state matrix, one layer's convolution window. The
//! base records each page's arena and offset in the tables the kernels read (block tables, state
//! tables), so a page may lie anywhere in its arena.
//!
//! A **move** copies a page to another place, in its arena, in another arena of the host, or to
//! a tier (a store addressed by key, [`crate::tier::Tier`]), and repoints the tables. Copying is
//! cheap — the 61.4 MiB of one Qwen3.6-35B-A3B request's recurrent state copy in 26 µs on a GB200
//! — so free memory that lies scattered is made one free range by moving pages, not by
//! remapping.
//!
//! The allocator chooses offsets, the optional copies kept and the moves, and holds no memory.
//! The base copies, repoints and frees, and refuses a choice that breaks its invariants: live
//! pages of an arena never overlap and lie inside it at their alignment; bytes a page left are
//! written again only after every step that may read them ended; a move copies after the page's
//! last writer ended, repoints, and frees the source after its readers ended. A wrong choice
//! therefore costs memory or a refusal and never corrupts a page.
//!
//! An allocator learns an arena from the base the first time it names it: its bytes
//! ([`arenas`]) and the pages the base already holds there ([`held`]), which an instance that
//! takes over from another (a deployment's after an update, the built-in one after a fault) has
//! never placed itself.

use serde::{Deserialize, Serialize};

use crate::base;
use crate::interface;
use crate::request::Request;

/// The kind of memory an arena is.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum Medium {
    /// A GPU's memory.
    Device,
    /// A host's memory.
    Host,
}

/// One arena of the host, as the allocator sees it.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct Arena {
    /// The arena's number, which a [`Page`] and a [`Demand`] name it by.
    pub index: u32,
    pub medium: Medium,
    /// The arena's bytes.
    pub bytes: u64,
}

/// A page's place: its arena and its bytes there.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
pub struct Page {
    pub arena: u32,
    /// The byte the page starts at.
    pub offset: u64,
    /// The page's bytes.
    pub bytes: u64,
}

impl Page {
    /// The byte after the page's last.
    pub fn end(&self) -> u64 {
        self.offset + self.bytes
    }
}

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
/// request crosses the module boundary as its identifier alone ([`request_id`]).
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

/// Where every page lies. A deployment registers one ([`crate::register::allocator`]) at the key
/// `allocator`; the built-in packages register `slab` there.
///
/// The base calls the methods by their declaration order ([`crate::abi::allocator`]).
#[interface]
pub trait Allocator {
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
}

/// Every arena of the host, by its number.
pub fn arenas() -> Vec<Arena> {
    base::allocator_arenas()
}

/// The pages the base holds in arena `arena`: every page placed there and not yet given to
/// [`Allocator::deallocate`], whichever allocator instance placed it, both places of a move in
/// flight included. An instance reads it the first time it names an arena, so that it places
/// nothing over pages an instance before it placed; the base answers it during any call.
pub fn held(arena: u32) -> Vec<Page> {
    base::allocator_held(arena)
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
    }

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
        assert_eq!(echo.deallocated, [page]);
    }
}
