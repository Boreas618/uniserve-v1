//! The policy's record of the cached pages: what it offers the host KV cache.
//!
//! A shortage takes its victims from the blocks the base states with it (`Shortage::blocks`,
//! `specs/design.md` §5.3), so the record keeps no eviction order: it keeps each page's view, from
//! the snapshot and the `Cached`, `Hit`, `Released`, `Held` and `Freed` events, and whether the
//! page waits in the offers a step makes to the host.

use std::collections::BTreeMap;

use scheduling::{BlockId, PageView};

/// What the policy keeps of a cached page.
#[derive(Clone, Debug)]
pub(crate) struct Page {
    /// The page as the mechanism last stated it: whether it sits in host memory and whether no
    /// running request continues from it.
    pub(crate) view: PageView,
    /// Whether the page waits in the policy's offers to be offered to the host.
    pub(crate) queued: bool,
}

impl Page {
    /// A page as the mechanism states it, waiting for no offer.
    pub(crate) fn stated(view: &PageView) -> Self {
        Self {
            view: view.clone(),
            queued: false,
        }
    }

    /// Whether the page is one a step offloads: a device page no running request continues
    /// from.
    pub(crate) fn offloadable(&self) -> bool {
        !self.view.on_host && self.view.evictable
    }
}

/// The cached pages, by id.
#[derive(Clone, Debug, Default)]
pub(crate) struct Pages {
    pages: BTreeMap<BlockId, Page>,
}

impl Pages {
    /// The pages a snapshot states.
    pub(crate) fn from_views<'a>(views: impl IntoIterator<Item = &'a PageView>) -> Self {
        let mut pages = Self::default();
        for view in views {
            pages.state(Page::stated(view));
        }
        pages
    }

    /// What the policy keeps of `page`, if the cache holds it.
    pub(crate) fn get(&self, page: BlockId) -> Option<&Page> {
        self.pages.get(&page)
    }

    /// What the policy keeps of `page`, for the caller to update.
    pub(crate) fn get_mut(&mut self, page: BlockId) -> Option<&mut Page> {
        self.pages.get_mut(&page)
    }

    /// Records `page` as the mechanism states it now (`Cached`).
    pub(crate) fn state(&mut self, page: Page) {
        self.pages.insert(page.view.id, page);
    }

    /// Records `page` with its view changed by `change` (a hit, a release, a hold). `None`, and
    /// no change, for a page the cache does not hold.
    pub(crate) fn used(
        &mut self,
        page: BlockId,
        change: impl FnOnce(&mut PageView),
    ) -> Option<&mut Page> {
        let kept = self.pages.get_mut(&page)?;
        change(&mut kept.view);
        Some(kept)
    }

    /// Takes `page` out of the record (`Freed`).
    pub(crate) fn remove(&mut self, page: BlockId) {
        self.pages.remove(&page);
    }
}
