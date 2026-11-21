//! The core's side of one arena as the replay holds it: what it guarantees of every page,
//! whatever the allocator chooses.
//!
//! - A page has one owner, which alone writes it: [`Private`] is neither `Clone` nor `Copy`.
//! - A page cannot be used after it is given up, nor given up twice: [`Arena::retire`] takes it
//!   by value.
//! - Bytes a page left are not placed again while a step may read them: they stay held as
//!   [`Retired`] until [`Arena::free`] sees an [`Ended`], which only [`Arena::end_step`] makes.
//! - Live pages never overlap and lie inside the arena at their alignment: [`Arena::place`]
//!   checks every offset an allocator chose and refuses the others.
//! - A move copies, then repoints, then frees the source: [`Arena::relocate`] returns the new
//!   `Private` and the source as `Retired`.
//!
//! The allocator sees offsets alone ([`uniserve::allocator::Page`] is `Copy` and grants nothing),
//! so no choice it makes reaches a page's bytes.

use std::collections::BTreeMap;

use uniserve::allocator::Page;

/// A page one request owns and writes.
#[derive(Debug)]
pub(crate) struct Private {
    page: Page,
}

impl Private {
    pub(crate) fn page(&self) -> Page {
        self.page
    }
}

/// Bytes a page left, held until every step that may read them ended.
#[derive(Debug)]
#[must_use = "retired bytes return to the arena only through `Arena::free`"]
pub(crate) struct Retired {
    page: Page,
    /// The last step that may read the bytes.
    readers: Option<u64>,
}

/// Every step up to `step` ended. Only [`Arena::end_step`] makes one.
#[derive(Debug)]
pub(crate) struct Ended {
    step: u64,
}

/// Why the core refused an offset an allocator chose.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Refusal {
    /// The page would reach past the arena's end.
    Outside,
    /// The offset is not a multiple of the alignment the page's kernel reads it at.
    Misaligned,
    /// The page would overlap a live or retired page.
    Overlaps,
}

/// One GPU's arena: arena 0 of the host, the one arena the replay holds.
#[derive(Debug)]
pub(crate) struct Arena {
    bytes: u64,
    /// Every byte range a live or retired page holds, by its first byte.
    held: BTreeMap<u64, u64>,
    /// The step being formed, and whether it launched: bytes retired after a step launched may
    /// be read by it.
    step: u64,
    launched: bool,
}

impl Arena {
    pub(crate) fn new(bytes: u64) -> Self {
        Self {
            bytes,
            held: BTreeMap::new(),
            step: 0,
            launched: false,
        }
    }

    /// The arena's number, which every page placed here names.
    pub(crate) fn index(&self) -> u32 {
        0
    }

    /// The bytes live and retired pages hold.
    pub(crate) fn held(&self) -> u64 {
        self.held.values().sum()
    }

    /// Whether every held range lies inside the arena and no two overlap.
    pub(crate) fn disjoint(&self) -> bool {
        let mut end = 0;
        self.held.iter().all(|(&start, &bytes)| {
            let fits = start >= end && start + bytes <= self.bytes;
            end = start + bytes;
            fits
        })
    }

    /// Checks the offset an allocator chose for a page of `bytes` read at `align`: the page is
    /// the caller's from now on.
    pub(crate) fn place(
        &mut self,
        offset: u64,
        bytes: u64,
        align: u64,
    ) -> Result<Private, Refusal> {
        let page = Page {
            arena: self.index(),
            offset,
            bytes,
        };
        if page.end() > self.bytes {
            return Err(Refusal::Outside);
        }
        if !offset.is_multiple_of(align.max(1)) {
            return Err(Refusal::Misaligned);
        }

        let before = self.held.range(..page.end()).next_back();
        if before.is_some_and(|(&start, &length)| start + length > offset) {
            return Err(Refusal::Overlaps);
        }
        self.held.insert(offset, bytes);

        Ok(Private { page })
    }

    /// Gives up a page: its bytes wait for the steps that may read them.
    pub(crate) fn retire(&mut self, page: Private) -> Retired {
        Retired {
            page: page.page,
            readers: self.readers(),
        }
    }

    /// Takes back a page placed in the step being formed, which no step has read: its bytes
    /// are free at once.
    pub(crate) fn undo(&mut self, page: Private) -> Page {
        assert!(
            !self.launched,
            "a page a launched step may read is retired, not undone"
        );
        self.held.remove(&page.page.offset);

        page.page
    }

    /// Copies `page` to `to`, as the base's copy stream does after the page's writers ended, and
    /// repoints it: the new place is the owner's, the old one waits as retired.
    pub(crate) fn relocate(
        &mut self,
        page: Private,
        to: u64,
        align: u64,
    ) -> Result<(Private, Retired), (Private, Refusal)> {
        match self.place(to, page.page.bytes, align) {
            Ok(moved) => {
                let source = Retired {
                    page: page.page,
                    readers: self.readers(),
                };
                Ok((moved, source))
            }
            Err(refusal) => Err((page, refusal)),
        }
    }

    /// The step formed is launched: pages retired from now on may be read by it.
    pub(crate) fn launch(&mut self) {
        self.launched = true;
    }

    /// The launched step ended.
    pub(crate) fn end_step(&mut self) -> Ended {
        let ended = Ended { step: self.step };
        self.step += 1;
        self.launched = false;

        ended
    }

    /// Returns retired bytes to the arena once every step that may read them ended; gives the
    /// retired bytes back otherwise.
    pub(crate) fn free(&mut self, retired: Retired, ended: &Ended) -> Result<Page, Retired> {
        if retired.readers.is_some_and(|step| step > ended.step) {
            return Err(retired);
        }
        self.held.remove(&retired.page.offset);

        Ok(retired.page)
    }

    /// The last step that may read bytes given up now: the step formed once it launched, the
    /// one before it otherwise.
    fn readers(&self) -> Option<u64> {
        if self.launched {
            Some(self.step)
        } else {
            self.step.checked_sub(1)
        }
    }
}
