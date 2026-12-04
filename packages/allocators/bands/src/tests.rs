//! The band allocator through its interface, over a test base that states the arena and the
//! pages it holds.

use hlse::allocator::{Allocator, Arena, Demand, Location, Medium, Move, Page};
use hlse::request::{Request, RequestId};
use hlse_testing::Base;

use super::Bands;

const MIB: u64 = 1 << 20;

/// A base whose host has one device arena of 8 MiB.
fn base() -> Base {
    let mut base = Base::default();
    base.arena(Arena {
        index: 0,
        medium: Medium::Device,
        bytes: 8 * MIB,
        pages: Vec::new(),
    });
    base
}

/// A required page of `bytes` of context `context` (0: the appended keys and values).
fn demand(context: usize, bytes: u64) -> Demand {
    Demand {
        request: Request::new(RequestId(1), None),
        context,
        arena: 0,
        bytes,
        align: 256,
        position: 64,
        optional: false,
        copy_of: None,
    }
}

fn page(offset: u64, bytes: u64) -> Page {
    Page {
        arena: 0,
        offset,
        bytes,
    }
}

/// Keys and values fill the arena from its end and every other page from its start; a page the
/// gap cannot hold makes the other band move its pages nearest the gap into its holes farther
/// out until the gap holds it, and no more; optional pages are never kept.
#[test]
fn a_shortage_moves_just_enough_pages_of_the_other_band() {
    let mut base = base();
    let mut bands = Bands::new();
    let placed = base.run(|| {
        bands.allocate(&[
            demand(0, MIB),
            demand(1, 2 * MIB),
            demand(0, MIB),
            demand(1, 2 * MIB),
            Demand {
                optional: true,
                ..demand(1, MIB)
            },
        ])
    });
    assert_eq!(
        placed,
        [Some(7 * MIB), Some(0), Some(6 * MIB), Some(2 * MIB), None]
    );

    base.run(|| bands.deallocate(&[page(0, 2 * MIB)]));
    let wide = [demand(0, 3 * MIB)];
    assert_eq!(base.run(|| bands.allocate(&wide)), [None]);

    let moves = base.run(|| bands.migrate(&wide));
    assert_eq!(
        moves,
        [Move {
            page: page(2 * MIB, 2 * MIB),
            to: Location::Page(page(0, 2 * MIB)),
        }]
    );

    base.run(|| bands.deallocate(&[page(2 * MIB, 2 * MIB)]));
    assert_eq!(base.run(|| bands.allocate(&wide)), [Some(3 * MIB)]);
}

/// An instance that takes over an arena takes the largest free range between the pages the base
/// holds as its gap and the free ranges beside it as holes, so it places nothing over them.
#[test]
fn an_instance_that_takes_over_places_nothing_over_held_pages() {
    let mut base = base();
    for held in [page(0, MIB), page(5 * MIB, MIB), page(7 * MIB, MIB)] {
        base.hold(held);
    }
    let mut bands = Bands::new();

    let placed = base.run(|| {
        bands.allocate(&[
            demand(0, MIB),
            demand(1, MIB),
            demand(0, MIB),
            demand(0, 3 * MIB),
        ])
    });

    // The upper band's hole between its two held pages, then the gap from both of its ends.
    assert_eq!(placed, [Some(6 * MIB), Some(MIB), Some(4 * MIB), None]);
}
