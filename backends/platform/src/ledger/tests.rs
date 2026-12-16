use super::*;

fn rank(r: u32) -> Rank {
    Rank {
        instance: 1,
        group: 0,
        rank: r,
    }
}

fn op(range: Range, (write, fill): (bool, bool), moved: bool, lease: u64) -> IssueOp {
    IssueOp {
        range,
        write,
        fill,
        moved,
        lease,
    }
}

#[test]
fn parse_enabled_respects_explicit_override_and_full_trace_fallback() {
    assert!(parse_enabled(Some("1"), false));
    assert!(parse_enabled(Some("strict"), false));
    assert!(!parse_enabled(Some("0"), true));
    assert!(!parse_enabled(Some("false"), true));
    assert!(!parse_enabled(Some("   "), true));
    assert!(parse_enabled(None, true));
    assert!(!parse_enabled(None, false));
}

#[test]
fn catches_uninitialized_placed_page_read_even_after_partial_write() {
    let mut ledger = DeviceMonitor::new();
    let mut ranges = RangeRegistry::new();
    let page = Range::Page {
        base: 0x1000_0000,
        arena: 0,
        offset: 4096,
    };
    let stream = 0x10;

    assert_eq!(ledger.place(&mut ranges, page), Ok(()));
    // Partial write does not fill every byte of a placed block.
    assert_eq!(
        ledger.issue(
            &mut ranges,
            stream,
            Some((rank(0), 1)),
            op(page, (true, false), false, 0),
            false
        ),
        Ok(())
    );
    // Reading the placed page before a filling write breaks NoUninitRead.
    assert_eq!(
        ledger.issue(
            &mut ranges,
            stream,
            Some((rank(0), 1)),
            op(page, (false, false), false, 0),
            false
        ),
        Err(DeviceRuleError {
            op: "issue",
            rule: Rule::Unwritten,
        })
    );
    // Clearing/filling the page initializes it so reads succeed.
    assert_eq!(
        ledger.issue(
            &mut ranges,
            stream,
            None,
            op(page, (true, true), false, 0),
            false
        ),
        Ok(())
    );
    assert_eq!(
        ledger.issue(
            &mut ranges,
            stream,
            Some((rank(0), 1)),
            op(page, (false, false), false, 0),
            false
        ),
        Ok(())
    );
}

#[test]
fn catches_unawaited_move_report_early_lease_return_and_cross_stream_race() {
    let mut ledger = DeviceMonitor::new();
    let mut ranges = RangeRegistry::new();
    let s0 = 0x10;
    let s1 = 0x20;
    let page = Range::Page {
        base: 0x1000_0000,
        arena: 0,
        offset: 8192,
    };
    let direct = Range::Address(0x7f00_0000);

    // Move read+write on s0 cannot be reported before observed.
    assert_eq!(ledger.place(&mut ranges, page), Ok(()));
    assert_eq!(
        ledger.issue(
            &mut ranges,
            s0,
            None,
            op(page, (true, true), false, 0),
            false
        ),
        Ok(())
    );
    assert_eq!(
        ledger.issue(
            &mut ranges,
            s0,
            Some((rank(0), 1)),
            op(page, (false, false), true, 0),
            false
        ),
        Ok(())
    );
    assert_eq!(
        ledger.report(&ranges, rank(0), 1),
        Err(DeviceRuleError {
            op: "report",
            rule: Rule::Completion,
        })
    );

    // Conflicting write on s1 without waiting a point from s0 breaks Order.
    assert_eq!(
        ledger.issue(
            &mut ranges,
            s1,
            None,
            op(page, (true, true), false, 0),
            false
        ),
        Err(DeviceRuleError {
            op: "issue",
            rule: Rule::Order,
        })
    );

    // Recording p1 on s0 and waiting s1 on p1 orders the cross-stream write.
    assert_eq!(ledger.record(&ranges, s0, 1), Ok(()));
    assert_eq!(ledger.wait(&ranges, s1, 1), Ok(()));
    assert_eq!(
        ledger.issue(
            &mut ranges,
            s1,
            None,
            op(page, (true, true), false, 0),
            false
        ),
        Ok(())
    );

    // Direct range lease cannot return while a use holding it has not been observed.
    assert_eq!(ledger.map(&mut ranges, direct), Ok(()));
    assert_eq!(ledger.grant(&mut ranges, 10, direct), Ok(()));
    assert_eq!(
        ledger.issue(
            &mut ranges,
            s1,
            None,
            op(direct, (true, true), false, 10),
            false
        ),
        Ok(())
    );
    assert_eq!(
        ledger.return_lease(&ranges, 10),
        Err(DeviceRuleError {
            op: "return",
            rule: Rule::Return,
        })
    );
    // Unmap while lease lives breaks Leased (after release).
    assert_eq!(ledger.release(&mut ranges, direct), Ok(()));
    assert_eq!(
        ledger.unmap(&mut ranges, direct, false),
        Err(DeviceRuleError {
            op: "unmap",
            rule: Rule::Leased,
        })
    );

    // Observe s1 behind all work; now report, lease return, and unmap succeed.
    assert_eq!(ledger.record(&ranges, s1, 2), Ok(()));
    assert_eq!(ledger.observe(&ranges, 2), Ok(()));
    ledger.forget_point(1);
    ledger.forget_point(2);
    assert_eq!(ledger.report(&ranges, rank(0), 1), Ok(()));
    assert_eq!(ledger.return_lease(&ranges, 10), Ok(()));
    assert_eq!(ledger.unmap(&mut ranges, direct, false), Ok(()));
}

#[test]
fn refuses_remap_under_unobserved_use_and_keeps_leases_across_it() {
    let mut ledger = DeviceMonitor::new();
    let mut ranges = RangeRegistry::new();
    let s0 = 0x10;
    let direct = Range::Address(0x7f00_0000);

    assert_eq!(ledger.map(&mut ranges, direct), Ok(()));
    assert_eq!(ledger.grant(&mut ranges, 1, direct), Ok(()));
    assert_eq!(
        ledger.issue(
            &mut ranges,
            s0,
            None,
            op(direct, (true, true), false, 1),
            false
        ),
        Ok(())
    );

    // A use of the range is in flight: its backing cannot be replaced.
    assert_eq!(
        ledger.remap(&mut ranges, direct),
        Err(DeviceRuleError {
            op: "remap",
            rule: Rule::Unended,
        })
    );

    // Once the use is observed ended the backing is replaced while lease 1 stays live, and a
    // later use under that lease is taken.
    assert_eq!(ledger.record(&ranges, s0, 1), Ok(()));
    assert_eq!(ledger.observe(&ranges, 1), Ok(()));
    ledger.forget_point(1);
    assert_eq!(ledger.remap(&mut ranges, direct), Ok(()));
    assert_eq!(
        ledger.issue(
            &mut ranges,
            s0,
            None,
            op(direct, (false, false), false, 1),
            false
        ),
        Ok(())
    );

    // A range given up is no longer its owner's to remap.
    assert_eq!(ledger.release(&mut ranges, direct), Ok(()));
    assert_eq!(
        ledger.remap(&mut ranges, direct),
        Err(DeviceRuleError {
            op: "remap",
            rule: Rule::Owner,
        })
    );
}

#[test]
fn catches_stale_table_giveback_and_allows_regrow_after_clear_and_observe() {
    let mut ledger = DeviceMonitor::new();
    let mut ranges = RangeRegistry::new();
    let s0 = 0x10;
    let region = Range::Address(0x1000_0000);
    let unit_addr = 0x2000_0000;
    let unit_range = Range::Address(unit_addr);
    let arena_addr = 0x2000_0000;

    assert_eq!(ledger.map(&mut ranges, region), Ok(()));
    assert_eq!(ledger.map(&mut ranges, unit_range), Ok(()));
    assert_eq!(ledger.grant(&mut ranges, 1, region), Ok(()));
    assert_eq!(
        ledger.entry(&ranges, s0, arena_addr, (0, 0, 0), Some(unit_addr)),
        Ok(())
    );
    assert_eq!(
        ledger.issue(
            &mut ranges,
            s0,
            Some((rank(0), 1)),
            op(region, (true, false), false, 1),
            true
        ),
        Ok(())
    );

    // Unmapping the unit while an entry still names it breaks Rule::Table.
    assert_eq!(ledger.release(&mut ranges, unit_range), Ok(()));
    assert_eq!(
        ledger.unmap(&mut ranges, unit_range, false),
        Err(DeviceRuleError {
            op: "giveback",
            rule: Rule::Table,
        })
    );

    // Clearing the entry without observing the step breaks Rule::Stamp.
    assert_eq!(
        ledger.entry(&ranges, s0, arena_addr, (0, 0, 0), None),
        Ok(())
    );
    assert_eq!(
        ledger.unmap(&mut ranges, unit_range, false),
        Err(DeviceRuleError {
            op: "giveback",
            rule: Rule::Stamp,
        })
    );

    // Observing a point behind the step and clear permits give-back and subsequent grow.
    assert_eq!(ledger.record(&ranges, s0, 1), Ok(()));
    assert_eq!(ledger.observe(&ranges, 1), Ok(()));
    ledger.forget_point(1);
    assert_eq!(ledger.unmap(&mut ranges, unit_range, false), Ok(()));
    assert_eq!(ledger.map(&mut ranges, unit_range), Ok(()));
    assert_eq!(
        ledger.entry(&ranges, s0, arena_addr, (0, 0, 0), Some(unit_addr)),
        Ok(())
    );
}

#[test]
fn retiring_overwritten_points_and_compaction_keep_live_state_bounded() {
    let mut ledger = DeviceMonitor::new();
    let mut ranges = RangeRegistry::new();
    let s0 = 0x10;
    let region = Range::Address(0x3000_0000);

    assert_eq!(ledger.map(&mut ranges, region), Ok(()));
    assert_eq!(ledger.grant(&mut ranges, 1, region), Ok(()));

    // Simulate 10,000 steps reusing an event (some overwritten before observation, some
    // observed normally) and confirm live_points, live_uses, and pending_items stay O(1).
    let mut pid: u64 = 1;
    for step in 1..=10_000u64 {
        assert_eq!(
            ledger.issue(
                &mut ranges,
                s0,
                Some((rank(0), step)),
                op(region, (true, false), false, 1),
                false,
            ),
            Ok(())
        );
        // Record an unobserved fence point that gets overwritten by the step's completion point.
        let fence = pid;
        pid += 1;
        assert_eq!(ledger.record(&ranges, s0, fence), Ok(()));
        ledger.retire_point(fence);

        let done = pid;
        pid += 1;
        assert_eq!(ledger.record(&ranges, s0, done), Ok(()));
        assert_eq!(ledger.observe(&ranges, done), Ok(()));
        ledger.retire_point(done);
        assert_eq!(ledger.report(&ranges, rank(0), step), Ok(()));
    }

    assert_eq!(ledger.refusals(), 0);
    assert_eq!(ledger.live_counts(), (0, 0, 0, 1));
}

#[test]
fn multi_rank_pages_with_distinct_bases_do_not_collide_while_same_base_does() {
    let mut ledger = DeviceMonitor::new();
    let mut ranges = RangeRegistry::new();
    let rank0_page = Range::Page {
        base: 0x1000_0000,
        arena: 0,
        offset: 4096,
    };
    let rank1_page = Range::Page {
        base: 0x2000_0000,
        arena: 0,
        offset: 4096,
    };
    assert_eq!(
        ledger.issue(
            &mut ranges,
            0x10,
            None,
            op(rank0_page, (true, true), false, 0),
            false
        ),
        Ok(())
    );
    // Distinct arena bases on distinct streams (TP ranks in one process) do not conflict.
    assert_eq!(
        ledger.issue(
            &mut ranges,
            0x20,
            None,
            op(rank1_page, (true, true), false, 0),
            false
        ),
        Ok(())
    );
    // Same base and offset on another stream without waiting still conflicts.
    assert_eq!(
        ledger.issue(
            &mut ranges,
            0x20,
            None,
            op(rank0_page, (true, true), false, 0),
            false
        ),
        Err(DeviceRuleError {
            op: "issue",
            rule: Rule::Order,
        })
    );
}

#[test]
fn direct_range_partial_write_requires_initial_fill_and_refuses_cross_stream_race() {
    let mut ledger = DeviceMonitor::new();
    let mut ranges = RangeRegistry::new();
    let region = Range::Address(0x5000_0000);
    assert_eq!(ledger.map(&mut ranges, region), Ok(()));
    assert_eq!(ledger.grant(&mut ranges, 1, region), Ok(()));

    // A partial write alone does not initialize every byte of a writable direct range:
    // reading it before any filling write is honestly refused with `Rule::Unwritten`.
    assert_eq!(
        ledger.issue(
            &mut ranges,
            0x10,
            None,
            op(region, (true, false), false, 1),
            false
        ),
        Ok(())
    );
    assert_eq!(
        ledger.issue(
            &mut ranges,
            0x10,
            None,
            op(region, (false, false), false, 1),
            false
        ),
        Err(DeviceRuleError {
            op: "issue",
            rule: Rule::Unwritten,
        })
    );

    // Once initialized by a real filling write on s0, a subsequent partial write on s0 permits
    // same-stream readback on s0 while an unordered read on s1 refuses `Rule::Order`.
    assert_eq!(
        ledger.issue(
            &mut ranges,
            0x10,
            None,
            op(region, (true, true), false, 1),
            false
        ),
        Ok(())
    );
    assert_eq!(
        ledger.issue(
            &mut ranges,
            0x10,
            None,
            op(region, (true, false), false, 1),
            false
        ),
        Ok(())
    );
    assert_eq!(
        ledger.issue(
            &mut ranges,
            0x20,
            None,
            op(region, (false, false), false, 1),
            false
        ),
        Err(DeviceRuleError {
            op: "issue",
            rule: Rule::Order,
        })
    );
    assert_eq!(
        ledger.issue(
            &mut ranges,
            0x10,
            None,
            op(region, (false, false), false, 1),
            false
        ),
        Ok(())
    );
}

#[test]
fn unmapped_grant_release_remap_unmap_refuse_owner_and_tracked_reuse_enforces_leases_and_double_map()
 {
    let mut ledger = DeviceMonitor::new();
    let mut ranges = RangeRegistry::new();
    let va = Range::Address(0x6000_0000);

    // Unmapped operations must never fabricate a `Map`: each refuses with `Rule::Owner`.
    assert_eq!(
        ledger.grant(&mut ranges, 1, va),
        Err(DeviceRuleError {
            op: "grant",
            rule: Rule::Owner,
        })
    );
    assert_eq!(
        ledger.release(&mut ranges, va),
        Err(DeviceRuleError {
            op: "release",
            rule: Rule::Owner,
        })
    );
    assert_eq!(
        ledger.remap(&mut ranges, va),
        Err(DeviceRuleError {
            op: "remap",
            rule: Rule::Owner,
        })
    );
    assert_eq!(
        ledger.unmap(&mut ranges, va, false),
        Err(DeviceRuleError {
            op: "unmap",
            rule: Rule::Leased,
        })
    );

    // Explicit mapping succeeds; double explicit map refuses `Rule::Address`.
    assert_eq!(ledger.map(&mut ranges, va), Ok(()));
    assert_eq!(
        ledger.map(&mut ranges, va),
        Err(DeviceRuleError {
            op: "map",
            rule: Rule::Address,
        })
    );

    // Live lease blocks unmap (`Rule::Leased`) until returned.
    assert_eq!(ledger.grant(&mut ranges, 2, va), Ok(()));
    assert_eq!(ledger.release(&mut ranges, va), Ok(()));
    assert_eq!(
        ledger.unmap(&mut ranges, va, false),
        Err(DeviceRuleError {
            op: "unmap",
            rule: Rule::Leased,
        })
    );
    assert_eq!(ledger.return_lease(&ranges, 2), Ok(()));
    assert_eq!(ledger.unmap(&mut ranges, va, false), Ok(()));

    // After unmap, VA reuse maps cleanly again.
    assert_eq!(ledger.map(&mut ranges, va), Ok(()));
}

#[test]
fn between_batches_copy_after_report_is_allowed_while_batched_copy_before_report_refuses() {
    let mut ledger = DeviceMonitor::new();
    let mut ranges = RangeRegistry::new();
    let s0 = 0x10;
    let host = Range::Address(0x7000_0000);
    let dev = Range::Address(0x7100_0000);

    assert_eq!(ledger.map(&mut ranges, host), Ok(()));
    assert_eq!(
        ledger.map_with(&mut ranges, dev, 4096, RegionAccess::ReadOnly),
        Ok(())
    );
    assert_eq!(ledger.grant(&mut ranges, 1, host), Ok(()));
    assert_eq!(ledger.grant(&mut ranges, 2, dev), Ok(()));
    // An unawaited copy tagged with batch 1 prevents reporting batch 1 completed.
    assert_eq!(
        ledger.issue(
            &mut ranges,
            s0,
            Some((rank(0), 1)),
            op(dev, (false, false), false, 2),
            false
        ),
        Ok(())
    );
    assert_eq!(
        ledger.issue(
            &mut ranges,
            s0,
            Some((rank(0), 1)),
            op(host, (true, true), false, 1),
            false
        ),
        Ok(())
    );
    assert_eq!(
        ledger.report(&ranges, rank(0), 1),
        Err(DeviceRuleError {
            op: "report",
            rule: Rule::Completion,
        })
    );

    // Once the point behind batch 1 is observed, batch 1 reports cleanly and a subsequent
    // between-batches (`None`) async copy may remain in flight while batch 2 runs and ends.
    assert_eq!(ledger.record(&ranges, s0, 1), Ok(()));
    assert_eq!(ledger.observe(&ranges, 1), Ok(()));
    assert_eq!(ledger.return_lease(&ranges, 1), Ok(()));
    assert_eq!(ledger.return_lease(&ranges, 2), Ok(()));
    assert_eq!(ledger.report(&ranges, rank(0), 1), Ok(()));

    assert_eq!(ledger.grant(&mut ranges, 3, host), Ok(()));
    assert_eq!(ledger.grant(&mut ranges, 4, dev), Ok(()));
    assert_eq!(
        ledger.issue(
            &mut ranges,
            s0,
            None,
            op(dev, (false, false), false, 4),
            false
        ),
        Ok(())
    );
    assert_eq!(
        ledger.issue(
            &mut ranges,
            s0,
            None,
            op(host, (true, true), false, 3),
            false
        ),
        Ok(())
    );
    // Batch 2 can report completed without waiting for the unbatched background copy.
    assert_eq!(ledger.report(&ranges, rank(0), 2), Ok(()));

    // Observing the background copy's point lets its leases return cleanly.
    assert_eq!(ledger.record(&ranges, s0, 2), Ok(()));
    assert_eq!(ledger.observe(&ranges, 2), Ok(()));
    assert_eq!(ledger.return_lease(&ranges, 3), Ok(()));
    assert_eq!(ledger.return_lease(&ranges, 4), Ok(()));
}

#[test]
fn batched_place_issue_and_entry_enforce_uninit_read_and_cross_stream_order() {
    let mut ledger = DeviceMonitor::new();
    let mut ranges = RangeRegistry::new();
    let s0 = 0x10;
    let s1 = 0x20;
    let arena = 0x5000_0000;
    let p0 = Range::Page {
        base: arena,
        arena: 0,
        offset: 0,
    };
    let p1 = Range::Page {
        base: arena,
        arena: 0,
        offset: 4096,
    };

    assert_eq!(ledger.place_batch(&mut ranges, &[p0, p1]), Ok(()));
    let page_op = |range, write, fill| IssueOp {
        range,
        write,
        fill,
        moved: false,
        lease: 0,
    };
    // Reading placed pages before a filling write must still refuse `Rule::Unwritten`.
    assert_eq!(
        ledger.issue_batch(
            &mut ranges,
            s0,
            Some((rank(0), 1)),
            &[page_op(p0, false, false)]
        ),
        Err(DeviceRuleError {
            op: "issue",
            rule: Rule::Unwritten,
        })
    );

    // Filling writes + entries + reads on `s0` succeed cleanly.
    assert_eq!(
        ledger.issue_batch(
            &mut ranges,
            s0,
            Some((rank(0), 1)),
            &[page_op(p0, true, true), page_op(p1, true, true)]
        ),
        Ok(())
    );
    assert_eq!(
        ledger.entry_batch(
            &ranges,
            s0,
            arena,
            &[
                EntryWrite {
                    entry: (0, 0, 0),
                    unit: Some(arena),
                },
                EntryWrite {
                    entry: (0, 0, 1),
                    unit: Some(arena),
                },
            ]
        ),
        Ok(())
    );
    assert_eq!(
        ledger.issue_batch(
            &mut ranges,
            s0,
            Some((rank(0), 1)),
            &[page_op(p0, false, false), page_op(p1, false, false)]
        ),
        Ok(())
    );

    // Unordered cross-stream read of `p1` on `s1` while `s0`'s fill is live must refuse `Order`.
    assert_eq!(
        ledger.issue_batch(&mut ranges, s1, None, &[page_op(p1, false, false)]),
        Err(DeviceRuleError {
            op: "issue",
            rule: Rule::Order,
        })
    );

    // Observing `s0` ends all live uses and allows `s1` to read `p1`.
    assert_eq!(ledger.record(&ranges, s0, 1), Ok(()));
    assert_eq!(ledger.observe(&ranges, 1), Ok(()));
    assert_eq!(ledger.live_counts().2, 0);
    assert_eq!(
        ledger.issue_batch(&mut ranges, s1, None, &[page_op(p1, false, false)]),
        Ok(())
    );
}

#[test]
fn batched_reads_of_registered_pages_compact_once_observed() {
    let mut ledger = DeviceMonitor::new();
    let mut ranges = RangeRegistry::new();
    let blocks = 7_808usize;
    let ranks = 4usize;

    // Register every rank's arena, units and filled pages once.
    let mut rank_entries: Vec<Vec<EntryWrite>> = Vec::with_capacity(ranks);
    let mut rank_reads: Vec<Vec<IssueOp>> = Vec::with_capacity(ranks);
    for r in 0..ranks {
        let stream = 0x100 + r;
        let base = 0x1000_0000_0000u64 + (r as u64) * 0x1_0000_0000u64;
        let mut entries = Vec::with_capacity(blocks);
        let mut fills = Vec::with_capacity(blocks);
        let mut reads = Vec::with_capacity(blocks);
        for b in 0..blocks {
            let offset = (b as u64) * 65_536;
            let unit = base + (offset / (64 * 1024 * 1024)) * (64 * 1024 * 1024);
            let page = Range::Page {
                base,
                arena: 0,
                offset,
            };
            entries.push(EntryWrite {
                entry: (0, 0, b as u32),
                unit: Some(unit),
            });
            fills.push(IssueOp {
                range: page,
                write: true,
                fill: true,
                moved: false,
                lease: 0,
            });
            reads.push(IssueOp {
                range: page,
                write: false,
                fill: false,
                moved: false,
                lease: 0,
            });
        }
        assert_eq!(
            ledger.issue_batch(&mut ranges, stream, Some((rank(r as u32), 1)), &fills),
            Ok(())
        );
        assert_eq!(ledger.record(&ranges, stream, (r + 1) as u64), Ok(()));
        assert_eq!(ledger.observe(&ranges, (r + 1) as u64), Ok(()));
        rank_entries.push(entries);
        rank_reads.push(reads);
    }

    // Two rounds of table writes and reads over the same pages: the first registers each
    // slot, the second reuses it.
    for wave in [0u64, 1u64] {
        for (r, entries) in rank_entries.iter().enumerate() {
            let stream = 0x100 + r;
            let base = 0x1000_0000_0000u64 + (r as u64) * 0x1_0000_0000u64;
            assert_eq!(ledger.entry_batch(&ranges, stream, base, entries), Ok(()));
        }
        for (r, reads) in rank_reads.iter().enumerate() {
            let stream = 0x100 + r;
            assert_eq!(
                ledger.issue_batch(&mut ranges, stream, Some((rank(r as u32), 2 + wave)), reads),
                Ok(())
            );
        }
        assert_eq!(ledger.live_counts().2, blocks * ranks);
        for r in 0..ranks {
            let stream = 0x100 + r;
            let pt = ((wave as usize + 1) * ranks + r + 1) as u64;
            assert_eq!(ledger.record(&ranges, stream, pt), Ok(()));
            assert_eq!(ledger.observe(&ranges, pt), Ok(()));
        }
        assert_eq!(ledger.live_counts().2, 0);
    }
}

/// A reporting ledger lets a refused operation go on, counts it and keeps it with the
/// operation in the process's names; an enforcing one fails the operation.
#[test]
fn a_reporting_ledger_counts_and_keeps_a_refusal_an_enforcing_one_fails() {
    let va = Range::Address(0x6000_0000);
    let unmap_leased = |ledger: &mut DeviceMonitor, ranges: &mut RangeRegistry| {
        assert_eq!(ledger.map(ranges, va), Ok(()));
        assert_eq!(ledger.grant(ranges, 1, va), Ok(()));
        assert_eq!(ledger.release(ranges, va), Ok(()));
        let refused = ledger.unmap(ranges, va, false);
        ledger.verdict(refused)
    };

    let mut reporting = DeviceMonitor::with_mode(Mode::Report);
    let mut reporting_ranges = RangeRegistry::new();
    assert_eq!(unmap_leased(&mut reporting, &mut reporting_ranges), Ok(()));
    assert_eq!(reporting.refusals(), 1);
    assert_eq!(
        reporting.kept(),
        [Refused {
            operation: "unmap",
            rule: "Leased".to_owned(),
            input: "unmap range=addr:0x60000000".to_owned(),
        }]
    );
    // A refusal at an infallible site fails no later operation of a reporting ledger.
    reporting.note_infallible(Err(DeviceRuleError {
        op: "return",
        rule: Rule::Return,
    }));
    assert_eq!(reporting.take_pending_refusal(), None);

    let mut enforcing = DeviceMonitor::with_mode(Mode::Enforce);
    let mut enforcing_ranges = RangeRegistry::new();
    assert_eq!(
        unmap_leased(&mut enforcing, &mut enforcing_ranges),
        Err(DeviceRuleError {
            op: "unmap",
            rule: Rule::Leased,
        })
    );
    assert_eq!(enforcing.refusals(), 1);
}

/// Past its first [`KEPT`] refusals a ledger counts each refusal without keeping it.
#[test]
fn a_ledger_keeps_its_first_refusals_and_counts_the_rest() {
    let mut ledger = DeviceMonitor::with_mode(Mode::Report);
    let mut ranges = RangeRegistry::new();
    let va = Range::Address(0x7000_0000);
    assert_eq!(ledger.map(&mut ranges, va), Ok(()));

    // Every map of a mapped range is refused by the address rule.
    let refused = KEPT + 3;
    for _ in 0..refused {
        let result = ledger.map(&mut ranges, va);
        assert_eq!(ledger.verdict(result), Ok(()));
    }
    assert_eq!(ledger.refusals(), refused as u64);
    assert_eq!(ledger.kept().len(), KEPT);
    assert!(ledger.kept().iter().all(|kept| {
        kept.operation == "map"
            && kept.rule == "Address"
            && kept.input == "map range=addr:0x70000000"
    }));
}

#[test]
fn read_only_region_refuses_sub_slice_write_allows_read_and_permits_write_after_writable_remap() {
    let mut ledger = DeviceMonitor::new();
    let mut ranges = RangeRegistry::new();
    let s0 = 0x10;
    let base = 0x8000_0000u64;
    let sub = Range::Address(base + 0x1000);

    assert_eq!(
        ledger.map_with(
            &mut ranges,
            Range::Address(base),
            0x10_0000,
            RegionAccess::ReadOnly
        ),
        Ok(())
    );
    assert_eq!(ledger.grant(&mut ranges, 1, sub), Ok(()));

    // Reading a read-only sub-slice succeeds without any prior write on that alias.
    assert_eq!(
        ledger.issue(
            &mut ranges,
            s0,
            None,
            op(sub, (false, false), false, 1),
            false
        ),
        Ok(())
    );
    // Writing a read-only sub-slice is refused with `Rule::ReadOnly`.
    assert_eq!(
        ledger.issue(
            &mut ranges,
            s0,
            None,
            op(sub, (true, true), false, 1),
            false
        ),
        Err(DeviceRuleError {
            op: "issue",
            rule: Rule::ReadOnly,
        })
    );

    // Observe the read, return the sub-slice lease, unmap the region, and remap it writable.
    assert_eq!(ledger.record(&ranges, s0, 1), Ok(()));
    assert_eq!(ledger.observe(&ranges, 1), Ok(()));
    assert_eq!(ledger.return_lease(&ranges, 1), Ok(()));
    assert_eq!(ledger.release(&mut ranges, Range::Address(base)), Ok(()));
    assert_eq!(
        ledger.unmap(&mut ranges, Range::Address(base), false),
        Ok(())
    );

    assert_eq!(
        ledger.map_with(
            &mut ranges,
            Range::Address(base),
            0x10_0000,
            RegionAccess::ReadWrite
        ),
        Ok(())
    );
    assert_eq!(ledger.grant(&mut ranges, 2, sub), Ok(()));
    assert_eq!(
        ledger.issue(
            &mut ranges,
            s0,
            None,
            op(sub, (true, true), false, 2),
            false
        ),
        Ok(())
    );
}

#[test]
fn guard_region_refuses_read_write_grant_and_map_until_released() {
    let mut ledger = DeviceMonitor::new();
    let mut ranges = RangeRegistry::new();
    let s0 = 0x10;
    let base = 0x9000_0000u64;
    let bytes = 0x20_0000u64;
    let sub = Range::Address(base + 0x1000);

    assert_eq!(ledger.declare_guard(&mut ranges, base, bytes), Ok(()));

    // Any access, lease grant, or mapping into the guard region is refused with `Rule::Guard`.
    assert_eq!(
        ledger.issue(
            &mut ranges,
            s0,
            None,
            op(Range::Address(base), (false, false), false, 0),
            false
        ),
        Err(DeviceRuleError {
            op: "issue",
            rule: Rule::Guard,
        })
    );
    assert_eq!(
        ledger.issue(
            &mut ranges,
            s0,
            None,
            op(sub, (true, true), false, 0),
            false
        ),
        Err(DeviceRuleError {
            op: "issue",
            rule: Rule::Guard,
        })
    );
    assert_eq!(
        ledger.grant(&mut ranges, 1, sub),
        Err(DeviceRuleError {
            op: "grant",
            rule: Rule::Owner,
        })
    );
    assert_eq!(
        ledger.map_with(
            &mut ranges,
            Range::Address(base),
            bytes,
            RegionAccess::ReadWrite
        ),
        Err(DeviceRuleError {
            op: "map",
            rule: Rule::Guard,
        })
    );
    assert_eq!(
        ledger.map_with(&mut ranges, sub, 0x1000, RegionAccess::ReadWrite),
        Err(DeviceRuleError {
            op: "map",
            rule: Rule::Guard,
        })
    );

    // Releasing the guard region frees the virtual address range for a normal writable mapping.
    assert_eq!(
        ledger.on_region_unmap(&mut ranges, base, bytes, RegionAccess::Guard),
        Ok(())
    );
    assert_eq!(
        ledger.map_with(
            &mut ranges,
            Range::Address(base),
            bytes,
            RegionAccess::ReadWrite
        ),
        Ok(())
    );
    assert_eq!(ledger.grant(&mut ranges, 2, sub), Ok(()));
    assert_eq!(
        ledger.issue(
            &mut ranges,
            s0,
            None,
            op(sub, (true, true), false, 2),
            false
        ),
        Ok(())
    );
}

#[test]
fn in_place_rebind_switches_read_write_and_read_only_while_preserving_live_leases() {
    let mut ledger = DeviceMonitor::new();
    let mut ranges = RangeRegistry::new();
    let s0 = 0x10;
    let base = 0xa000_0000u64;
    let bytes = 0x10_0000u64;
    let base_range = Range::Address(base);
    let sub_range = Range::Address(base + 0x2000);

    // An untouched region rebound to ReadOnly emits zero model inputs while updating its span.
    let untouched = 0xa800_0000u64;
    assert_eq!(
        ledger.on_region_rebind(&mut ranges, untouched, 0x10_0000, RegionAccess::ReadOnly),
        Ok(())
    );
    assert_eq!(ledger.inputs(), 0);
    assert_eq!(ledger.map(&mut ranges, Range::Address(untouched)), Ok(()));
    assert_eq!(
        ledger.grant(&mut ranges, 99, Range::Address(untouched)),
        Ok(())
    );
    assert_eq!(
        ledger.issue(
            &mut ranges,
            s0,
            None,
            op(Range::Address(untouched), (true, true), false, 99),
            false
        ),
        Err(DeviceRuleError {
            op: "issue",
            rule: Rule::ReadOnly,
        })
    );

    // Map `base` writable, grant leases on base and sub-slice, and write to both.
    assert_eq!(
        ledger.map_with(&mut ranges, base_range, bytes, RegionAccess::ReadWrite),
        Ok(())
    );
    assert_eq!(ledger.grant(&mut ranges, 1, base_range), Ok(()));
    assert_eq!(ledger.grant(&mut ranges, 2, sub_range), Ok(()));
    assert_eq!(
        ledger.issue(
            &mut ranges,
            s0,
            None,
            op(base_range, (true, true), false, 1),
            false
        ),
        Ok(())
    );
    assert_eq!(
        ledger.issue(
            &mut ranges,
            s0,
            None,
            op(sub_range, (true, true), false, 2),
            false
        ),
        Ok(())
    );

    // Switching protection while a use is unobserved refuses `Rule::Unended`.
    assert_eq!(
        ledger.remap_with(&mut ranges, base_range, bytes, RegionAccess::ReadOnly),
        Err(DeviceRuleError {
            op: "remap",
            rule: Rule::Unended,
        })
    );

    // Once quiet, rebinding to ReadOnly succeeds while keeping leases 1 and 2 live.
    assert_eq!(ledger.record(&ranges, s0, 1), Ok(()));
    assert_eq!(ledger.observe(&ranges, 1), Ok(()));
    assert_eq!(
        ledger.remap_with(&mut ranges, base_range, bytes, RegionAccess::ReadOnly),
        Ok(())
    );
    assert_eq!(
        ledger.issue(
            &mut ranges,
            s0,
            None,
            op(base_range, (true, true), false, 1),
            false
        ),
        Err(DeviceRuleError {
            op: "issue",
            rule: Rule::ReadOnly,
        })
    );
    assert_eq!(
        ledger.issue(
            &mut ranges,
            s0,
            None,
            op(sub_range, (true, true), false, 2),
            false
        ),
        Err(DeviceRuleError {
            op: "issue",
            rule: Rule::ReadOnly,
        })
    );
    assert_eq!(
        ledger.issue(
            &mut ranges,
            s0,
            None,
            op(base_range, (false, false), false, 1),
            false
        ),
        Ok(())
    );
    assert_eq!(
        ledger.issue(
            &mut ranges,
            s0,
            None,
            op(sub_range, (false, false), false, 2),
            false
        ),
        Ok(())
    );

    // Observe reads, then rebind back to ReadWrite: writes through the same leases succeed again.
    assert_eq!(ledger.record(&ranges, s0, 2), Ok(()));
    assert_eq!(ledger.observe(&ranges, 2), Ok(()));
    assert_eq!(
        ledger.remap_with(&mut ranges, base_range, bytes, RegionAccess::ReadWrite),
        Ok(())
    );
    assert_eq!(
        ledger.issue(
            &mut ranges,
            s0,
            None,
            op(base_range, (true, true), false, 1),
            false
        ),
        Ok(())
    );
    assert_eq!(
        ledger.issue(
            &mut ranges,
            s0,
            None,
            op(sub_range, (true, true), false, 2),
            false
        ),
        Ok(())
    );
}

#[test]
fn logical_pages_remain_writable_inside_read_only_arena_base() {
    let mut ledger = DeviceMonitor::new();
    let mut ranges = RangeRegistry::new();
    let s0 = 0x10;
    let arena_base = 0xb000_0000u64;
    let page = Range::Page {
        base: arena_base,
        arena: 0,
        offset: 4096,
    };
    let direct_sub = Range::Address(arena_base + 4096);

    assert_eq!(
        ledger.map_with(
            &mut ranges,
            Range::Address(arena_base),
            0x10_0000,
            RegionAccess::ReadOnly
        ),
        Ok(())
    );

    // Logical KV/state pages remain writable even when the arena VA is ReadOnly.
    assert_eq!(ledger.place(&mut ranges, page), Ok(()));
    assert_eq!(
        ledger.issue(
            &mut ranges,
            s0,
            None,
            op(page, (true, true), false, 0),
            false
        ),
        Ok(())
    );
    assert_eq!(
        ledger.issue(
            &mut ranges,
            s0,
            None,
            op(page, (false, false), false, 0),
            false
        ),
        Ok(())
    );

    // Direct addressing into the same ReadOnly VA still refuses writes.
    assert_eq!(ledger.grant(&mut ranges, 1, direct_sub), Ok(()));
    assert_eq!(
        ledger.issue(
            &mut ranges,
            s0,
            None,
            op(direct_sub, (true, true), false, 1),
            false
        ),
        Err(DeviceRuleError {
            op: "issue",
            rule: Rule::ReadOnly,
        })
    );
}

#[test]
fn unknown_or_forgotten_points_refuse_wait_and_observe_with_unknown() {
    let mut ledger = DeviceMonitor::new();
    let ranges = RangeRegistry::new();
    let s0 = 0x10;
    let s1 = 0x20;

    // Waiting on or observing an unrecorded point must refuse `Rule::Unknown` rather than
    // silently succeeding.
    assert_eq!(
        ledger.wait(&ranges, s1, 42),
        Err(DeviceRuleError {
            op: "wait",
            rule: Rule::Unknown,
        })
    );
    assert_eq!(
        ledger.observe(&ranges, 42),
        Err(DeviceRuleError {
            op: "observe",
            rule: Rule::Unknown,
        })
    );

    // After recording and forgetting a point, subsequent wait/observe must also refuse `Unknown`.
    assert_eq!(ledger.record(&ranges, s0, 7), Ok(()));
    ledger.forget_point(7);
    assert_eq!(
        ledger.wait(&ranges, s1, 7),
        Err(DeviceRuleError {
            op: "wait",
            rule: Rule::Unknown,
        })
    );
    assert_eq!(
        ledger.observe(&ranges, 7),
        Err(DeviceRuleError {
            op: "observe",
            rule: Rule::Unknown,
        })
    );
}

#[test]
fn grow_refuses_when_cleared_table_entry_was_not_observed_passed() {
    let mut ledger = DeviceMonitor::new();
    let mut ranges = RangeRegistry::new();
    let s0 = 0x10;
    let arena = 0x5000_0000;
    let unit = 0x8000_0000;
    let unit_range = Range::Address(unit);

    // Map unit, write an entry naming it on s0, and observe that write so `dtbl` names `unit`.
    assert_eq!(ledger.map(&mut ranges, unit_range), Ok(()));
    assert_eq!(
        ledger.entry(&ranges, s0, arena, (0, 0, 0), Some(unit)),
        Ok(())
    );
    assert_eq!(ledger.record(&ranges, s0, 1), Ok(()));
    assert_eq!(ledger.observe(&ranges, 1), Ok(()));

    // Clear the host entry and give back the unit WITHOUT observing the clearing write on s0:
    // `dtbl` still names `unit`, so regrowing (`map`) MUST refuse `Rule::Table` (no fabricated
    // `Pass`!).
    assert_eq!(ledger.entry(&ranges, s0, arena, (0, 0, 0), None), Ok(()));
    assert_eq!(ledger.release(&mut ranges, unit_range), Ok(()));
    assert_eq!(ledger.unmap(&mut ranges, unit_range, false), Ok(()));
    assert_eq!(
        ledger.map(&mut ranges, unit_range),
        Err(DeviceRuleError {
            op: "grow",
            rule: Rule::Table,
        })
    );

    // Once a point behind the clearing write is genuinely observed, regrowing succeeds.
    assert_eq!(ledger.record(&ranges, s0, 2), Ok(()));
    assert_eq!(ledger.observe(&ranges, 2), Ok(()));
    assert_eq!(ledger.map(&mut ranges, unit_range), Ok(()));
}

#[test]
fn sub_slice_grant_requires_owned_parent_span_and_blocks_parent_unmap_while_leased() {
    let mut ledger = DeviceMonitor::new();
    let mut ranges = RangeRegistry::new();
    let base = 0xc000_0000u64;
    let sub1 = Range::Address(base + 0x1000);
    let sub2 = Range::Address(base + 0x2000);

    assert_eq!(
        ledger.map_with(
            &mut ranges,
            Range::Address(base),
            0x10_0000,
            RegionAccess::ReadWrite
        ),
        Ok(())
    );
    assert_eq!(ledger.grant(&mut ranges, 1, sub1), Ok(()));

    // Once the parent region is released (`Retiring`), no new sub-slice lease may be granted.
    assert_eq!(ledger.release(&mut ranges, Range::Address(base)), Ok(()));
    assert_eq!(
        ledger.grant(&mut ranges, 2, sub2),
        Err(DeviceRuleError {
            op: "grant",
            rule: Rule::Owner,
        })
    );

    // Unmapping the parent while `sub1`'s lease lives must refuse `Rule::Leased`.
    assert_eq!(
        ledger.unmap(&mut ranges, Range::Address(base), false),
        Err(DeviceRuleError {
            op: "unmap",
            rule: Rule::Leased,
        })
    );
    assert_eq!(ledger.return_lease(&ranges, 1), Ok(()));
    assert_eq!(
        ledger.unmap(&mut ranges, Range::Address(base), false),
        Ok(())
    );
}

#[test]
fn symmetric_multicast_views_and_team_ranges_support_base_and_subslice_leases() {
    let mut ledger = DeviceMonitor::new();
    let mut ranges = RangeRegistry::new();

    // Mirrors `MulticastBuffer::create_batched`: one shared multicast view covering two packed
    // entries (`4 MiB + 54 MiB = 58 MiB`) and one `ranks * bytes` team range per entry.
    let mc_base = 0x400_2000_0000u64;
    let entry0_bytes = 4u64 << 20;
    let entry1_bytes = 54u64 << 20;
    let total_mc_bytes = entry0_bytes + entry1_bytes;
    let ranks = 4u64;
    let team0 = 0x400_0000_0000u64;
    let team1 = 0x400_0100_0000u64;

    assert_eq!(
        ledger.map_with(
            &mut ranges,
            Range::Address(mc_base),
            total_mc_bytes,
            RegionAccess::ReadWrite,
        ),
        Ok(())
    );
    assert_eq!(
        ledger.map_with(
            &mut ranges,
            Range::Address(team0),
            ranks * entry0_bytes,
            RegionAccess::ReadWrite,
        ),
        Ok(())
    );
    assert_eq!(
        ledger.map_with(
            &mut ranges,
            Range::Address(team1),
            ranks * entry1_bytes,
            RegionAccess::ReadWrite,
        ),
        Ok(())
    );

    // Entry 0 (mc_offset = 0) and Entry 1 (mc_offset = 4 MiB) window leases + rank-2 unicast
    // narrow sub-slices must all be accepted cleanly.
    assert_eq!(ledger.grant(&mut ranges, 1, Range::Address(team0)), Ok(()));
    assert_eq!(
        ledger.grant(&mut ranges, 2, Range::Address(mc_base)),
        Ok(())
    );
    assert_eq!(
        ledger.grant(&mut ranges, 3, Range::Address(team0 + 2 * entry0_bytes)),
        Ok(())
    );
    assert_eq!(ledger.grant(&mut ranges, 4, Range::Address(team1)), Ok(()));
    assert_eq!(
        ledger.grant(&mut ranges, 5, Range::Address(mc_base + entry0_bytes)),
        Ok(())
    );
    assert_eq!(
        ledger.grant(&mut ranges, 6, Range::Address(team1 + 2 * entry1_bytes)),
        Ok(())
    );

    for lease_id in 1..=6 {
        assert_eq!(ledger.return_lease(&ranges, lease_id), Ok(()));
    }

    // Teardown of each team range and the shared multicast view retires all sub-slices cleanly.
    for base in [team0, team1, mc_base] {
        assert_eq!(ledger.release(&mut ranges, Range::Address(base)), Ok(()));
        assert_eq!(
            ledger.unmap(&mut ranges, Range::Address(base), false),
            Ok(())
        );
    }
    assert_eq!(ledger.refusals(), 0);
}
