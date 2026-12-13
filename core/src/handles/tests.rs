use super::*;

const TENSOR: &str = "Tensor";
const QUEUE: &str = "Queue";

/// A tensor of 64 bytes, named whole.
const BYTES: Extent = Extent {
    offset: 0,
    length: 64,
};

fn lend<T>(handles: &mut Handles<T>, object: T, access: Access, term: Lifetime) -> Handle {
    handles
        .lend(TENSOR, object, BYTES, access, term)
        .expect("the table has room")
}

/// The slot number a handle names (bits `0..20`).
fn slot(handle: Handle) -> u32 {
    handle & MAX_NUMBER
}

#[test]
fn a_weight_lent_to_read_is_refused_to_a_write() {
    let mut handles = Handles::new();
    let weight = lend(&mut handles, "weight", Access::Read, Lifetime::Mount);
    let present = lend(&mut handles, "present", Access::Write, Lifetime::Call);

    assert_eq!(handles.check(weight, TENSOR, Access::Read), Ok(&"weight"));
    assert_eq!(
        handles.check(weight, TENSOR, Access::Write),
        Err(Fault::ReadOnly(weight))
    );
    assert_eq!(
        handles.borrow(TENSOR, &[(weight, Access::Read), (present, Access::Write)]),
        Ok(())
    );
    assert_eq!(
        handles.borrow(TENSOR, &[(present, Access::Read), (weight, Access::Write)]),
        Err(Fault::ReadOnly(weight))
    );
}

#[test]
fn a_handle_used_after_its_call_returned_is_refused_as_expired() {
    let mut handles = Handles::new();
    let weight = lend(&mut handles, "weight", Access::Read, Lifetime::Mount);
    let past = lend(&mut handles, "past", Access::Read, Lifetime::Call);

    handles.end_call();

    assert_eq!(
        handles.check(past, TENSOR, Access::Read),
        Err(Fault::Stale(past))
    );
    assert_eq!(handles.take(past, TENSOR), Err(Fault::Stale(past)));
    assert_eq!(handles.check(weight, TENSOR, Access::Read), Ok(&"weight"));
    assert_eq!(handles.len(), 1);

    // The slot is given again under a new generation: the old handle stays stale and
    // names nothing of the new entry.
    let next = lend(
        &mut handles,
        "next call's tensor",
        Access::Write,
        Lifetime::Call,
    );
    assert_eq!(slot(next), slot(past));
    assert_ne!(next, past);
    assert_eq!(
        handles.check(past, TENSOR, Access::Read),
        Err(Fault::Stale(past))
    );
    assert_eq!(
        handles.check(next, TENSOR, Access::Write),
        Ok(&"next call's tensor")
    );
}

#[test]
fn a_released_handle_is_refused_as_expired() {
    let mut handles = Handles::new();
    let made = lend(&mut handles, "made", Access::Write, Lifetime::Mount);
    let lent = lend(&mut handles, "lent", Access::Read, Lifetime::Call);

    // A handle lent for a call is the call's: the instance cannot end it early.
    assert_eq!(handles.release(lent), None);
    assert_eq!(handles.release(made), Some("made"));
    assert_eq!(handles.release(made), None);
    assert_eq!(
        handles.check(made, TENSOR, Access::Read),
        Err(Fault::Stale(made))
    );
}

#[test]
fn a_view_lies_within_its_source_and_has_no_more_access() {
    let mut handles = Handles::new();
    let past = lend(&mut handles, "past", Access::Read, Lifetime::Call);
    let present = lend(&mut handles, "present", Access::Write, Lifetime::Call);
    let head = Extent {
        offset: 16,
        length: 16,
    };

    // Within its source, reading what its source reads.
    let view = handles
        .derive(past, "past[16..32]", head, Access::Read)
        .expect("a view within its source");
    assert_eq!(
        handles.check(view, TENSOR, Access::Read),
        Ok(&"past[16..32]")
    );
    assert_eq!(
        handles.info(view).map(|info| (info.extent, info.term)),
        Ok((head, Lifetime::Call))
    );

    // Writing what its source only reads.
    assert_eq!(
        handles.derive(past, "past written", head, Access::Write),
        Err(Fault::ReadOnly(past))
    );
    // Reaching a byte its source does not, past its end and before its start.
    let past_end = Extent {
        offset: 48,
        length: 32,
    };
    assert_eq!(
        handles.derive(present, "beyond", past_end, Access::Write),
        Err(Fault::OutOfRange(present))
    );
    let inner = handles
        .derive(present, "present[16..32]", head, Access::Write)
        .expect("a view within its source");
    let before = Extent {
        offset: 8,
        length: 16,
    };
    assert_eq!(
        handles.derive(inner, "before its source", before, Access::Read),
        Err(Fault::OutOfRange(inner))
    );
    // A view of a writable source may read only.
    let narrowed = handles
        .derive(present, "present read", head, Access::Read)
        .expect("access only shrinks");
    assert_eq!(
        handles.check(narrowed, TENSOR, Access::Write),
        Err(Fault::ReadOnly(narrowed))
    );

    // A view of a handle lent for a call ends with it.
    handles.end_call();
    assert_eq!(
        handles.check(view, TENSOR, Access::Read),
        Err(Fault::Stale(view))
    );
}

#[test]
fn no_table_names_a_handle_0() {
    let mut handles = Handles::new();
    assert_eq!(
        handles.check(0, TENSOR, Access::Read),
        Err(Fault::NoHandle(0))
    );
    let mut lent = Vec::new();
    for index in 0..64 {
        let term = if index % 2 == 0 {
            Lifetime::Call
        } else {
            Lifetime::Mount
        };
        lent.push(lend(&mut handles, index, Access::Write, term));
    }
    handles.end_call();
    for _ in 0..64 {
        lent.push(lend(&mut handles, 0, Access::Read, Lifetime::Mount));
    }
    assert!(lent.iter().all(|&handle| handle != 0), "{lent:?}");
    assert_eq!(
        handles.check(0, TENSOR, Access::Read),
        Err(Fault::NoHandle(0))
    );
    assert_eq!(handles.interface_of(0), Err(Fault::NoHandle(0)));
    assert_eq!(
        handles.derive(0, 0, BYTES, Access::Read),
        Err(Fault::NoHandle(0))
    );
    assert_eq!(handles.take(0, TENSOR), Err(Fault::NoHandle(0)));
    assert_eq!(handles.release(0), None);
}

#[test]
fn a_handle_of_another_interface_is_refused() {
    let mut handles = Handles::new();
    let queue = handles
        .lend(
            QUEUE,
            "queue",
            Extent::whole(),
            Access::Read,
            Lifetime::Mount,
        )
        .expect("the table has room");

    assert_eq!(
        handles.check(queue, TENSOR, Access::Read),
        Err(Fault::WrongInterface {
            handle: queue,
            expected: TENSOR.to_owned(),
            found: QUEUE.to_owned(),
        })
    );
}

#[test]
fn one_call_cannot_write_an_object_it_names_twice() {
    let mut handles = Handles::new();
    let present = lend(&mut handles, "present", Access::Write, Lifetime::Call);

    assert_eq!(
        handles.borrow(TENSOR, &[(present, Access::Read), (present, Access::Read)]),
        Ok(())
    );
    assert_eq!(
        handles.borrow(TENSOR, &[(present, Access::Read), (present, Access::Write)]),
        Err(Fault::Aliased(present))
    );

    // Derived views inherit root provenance: overlapping parent/child or sibling writes alias,
    // while disjoint derived extents may be written concurrently and overlapping reads coexist.
    let left = Extent {
        offset: 0,
        length: 32,
    };
    let right = Extent {
        offset: 32,
        length: 32,
    };
    let middle = Extent {
        offset: 16,
        length: 32,
    };
    let v_left = handles
        .derive(present, "left", left, Access::Write)
        .expect("left slice within parent");
    let v_right = handles
        .derive(present, "right", right, Access::Write)
        .expect("right slice within parent");
    let v_mid = handles
        .derive(present, "middle", middle, Access::Write)
        .expect("middle slice within parent");

    assert_eq!(
        handles.borrow(TENSOR, &[(present, Access::Write), (v_left, Access::Read)]),
        Err(Fault::Aliased(v_left))
    );
    assert_eq!(
        handles.borrow(TENSOR, &[(v_left, Access::Read), (present, Access::Write)]),
        Err(Fault::Aliased(present))
    );
    assert_eq!(
        handles.borrow(TENSOR, &[(v_left, Access::Write), (v_mid, Access::Read)]),
        Err(Fault::Aliased(v_mid))
    );
    assert_eq!(
        handles.borrow(TENSOR, &[(v_left, Access::Write), (v_right, Access::Write)]),
        Ok(())
    );
    assert_eq!(
        handles.borrow(TENSOR, &[(present, Access::Read), (v_left, Access::Read)]),
        Ok(())
    );
    assert!(!handles.can_inherit(present));
    let (reborrowed, _) = handles
        .reborrow(present, Access::Write, "placeholder")
        .expect("reborrow succeeds");
    assert!(handles.can_inherit(present));
    assert_eq!(handles.inherit(present, reborrowed), Ok("placeholder"));
    assert!(!handles.can_inherit(present));
}

#[test]
fn what_open_made_is_read_only_once_published() {
    let mut handles = Handles::new();
    let table = lend(&mut handles, "rope table", Access::Write, Lifetime::Mount);
    let lent = lend(&mut handles, "lent", Access::Write, Lifetime::Call);

    handles.downgrade_owned(TENSOR);

    assert_eq!(
        handles.check(table, TENSOR, Access::Write),
        Err(Fault::ReadOnly(table))
    );
    assert!(handles.check(lent, TENSOR, Access::Write).is_ok());
    assert_eq!(handles.release(table), Some("rope table"));
}

#[test]
fn an_object_lent_on_is_reached_by_nothing_until_it_comes_back() {
    let mut handles = Handles::new();
    let written = lend(&mut handles, "written", Access::Write, Lifetime::Call);
    let read = lend(&mut handles, "read", Access::Read, Lifetime::Mount);

    assert_eq!(
        handles.reborrow(read, Access::Write, "placeholder").err(),
        Some(Fault::ReadOnly(read))
    );
    let (object, info) = handles
        .reborrow(written, Access::Write, "placeholder")
        .expect("reborrowed");
    assert_eq!(
        (object, info.access, info.extent),
        ("written", Access::Write, BYTES)
    );
    assert_eq!(
        handles.check(written, TENSOR, Access::Read),
        Err(Fault::NoHandle(written))
    );
    assert_eq!(handles.take(written, TENSOR), Err(Fault::NoHandle(written)));
    assert_eq!(
        handles.inherit(read, "not reborrowed"),
        Err(Fault::NoHandle(read))
    );

    assert_eq!(handles.inherit(written, "written back"), Ok("placeholder"));
    assert_eq!(
        handles.check(written, TENSOR, Access::Write),
        Ok(&"written back")
    );
}

#[test]
fn a_nested_call_ends_only_what_was_lent_for_it() {
    let mut handles = Handles::new();
    let outer = lend(&mut handles, "outer", Access::Read, Lifetime::Call);
    handles.nest();
    let inner = lend(&mut handles, "inner", Access::Read, Lifetime::Call);
    let view = handles
        .derive(outer, "outer viewed", BYTES, Access::Read)
        .expect("a view");

    handles.unnest();
    assert_eq!(
        handles.check(inner, TENSOR, Access::Read),
        Err(Fault::Stale(inner))
    );
    assert_eq!(
        handles.check(view, TENSOR, Access::Read),
        Err(Fault::Stale(view))
    );
    assert_eq!(handles.check(outer, TENSOR, Access::Read), Ok(&"outer"));
}

#[test]
fn a_full_table_names_no_new_handle() {
    let mut handles = Handles::new();
    let first = lend(&mut handles, (), Access::Read, Lifetime::Mount);
    for _ in 1..MAX_NUMBER {
        lend(&mut handles, (), Access::Read, Lifetime::Mount);
    }
    assert_eq!(handles.len(), MAX_NUMBER as usize);

    assert_eq!(
        handles.lend(TENSOR, (), BYTES, Access::Read, Lifetime::Call),
        Err(Fault::Full)
    );
    assert_eq!(
        handles.derive(first, (), BYTES, Access::Read),
        Err(Fault::Full)
    );
    assert_eq!(handles.len(), MAX_NUMBER as usize);

    // A released slot makes room for one more.
    assert_eq!(handles.release(first), Some(()));
    assert!(
        handles
            .lend(TENSOR, (), BYTES, Access::Read, Lifetime::Call)
            .is_ok()
    );
}
