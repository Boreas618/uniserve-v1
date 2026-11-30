use evoserve_core::fault::Fault;
use evoserve_core::handles::{Access, Extent, Handle, Handles};
use evoserve_core::ledger::Term;
use evoserve_core::registry::{Binding, Registry};

fn fail(prop: &str, msg: &str) -> ! {
    println!("VIOLATED:{prop}: {msg}");
    std::process::exit(1);
}

/// Lends `object` whole to `table` with `access` until `term` ends.
fn lend(
    table: &mut Handles<&'static str>,
    object: &'static str,
    access: Access,
    term: Term,
) -> Handle {
    match table.lend("Tensor", object, Extent::whole(), access, term) {
        Ok(handle) => handle,
        Err(fault) => panic!("lend refused: {fault:?}"),
    }
}

fn main() {
    const TENSOR: &str = "Tensor";
    const OP: &str = "Op";
    const LOW: Extent = Extent { offset: 0, length: 4 };
    const HIGH: Extent = Extent { offset: 4, length: 4 };

    // --- R1a: end_call must end handles lent for the call (NoEndCallClean) ---
    {
        let mut h = Handles::new();
        let lent = lend(&mut h, "tmp", Access::Read, Term::Call);
        h.end_call();
        if h.check(lent, TENSOR, Access::Read).is_ok() {
            fail("R1", "handle lent for a call remained valid after end_call");
        }
    }

    // --- R1b: a view of a handle lent for a call ends with its call (DeriveOwned) ---
    {
        let mut h = Handles::new();
        let lent = lend(&mut h, "past", Access::Read, Term::Call);
        let derived = h.derive(lent, "past[..4]", LOW, Access::Read).expect("derive lent");
        h.end_call();
        if h.check(derived, TENSOR, Access::Read).is_ok() {
            fail("R1", "view derived from a handle lent for a call survived end_call");
        }
    }

    // --- R1c: borrow must reject released and nonexistent handles (SkipHandleCheck) ---
    {
        let mut h = Handles::new();
        let mounted = lend(&mut h, "buf", Access::Read, Term::Mount);
        let _ = h.release(mounted);
        if h.borrow(TENSOR, &[(mounted, Access::Read)]).is_ok() {
            fail("R1", "borrow accepted a released handle");
        }
        if h.borrow(TENSOR, &[(999, Access::Read)]).is_ok() {
            fail("R1", "borrow accepted a nonexistent handle");
        }
    }

    // --- R1d: a view names no byte its source does not (DeriveOutOfRange) ---
    {
        let mut h = Handles::new();
        let buf = match h.lend(TENSOR, "buf", LOW, Access::Write, Term::Call) {
            Ok(handle) => handle,
            Err(fault) => panic!("lend refused: {fault:?}"),
        };
        if h.derive(buf, "buf[4..8]", HIGH, Access::Read).is_ok() {
            fail("R1", "derive named bytes outside its source's extent");
        }
    }

    // --- R2a: a read handle must not satisfy a write check (SkipAccessCheck) ---
    {
        let mut h = Handles::new();
        let weight = lend(&mut h, "weight", Access::Read, Term::Mount);
        if h.check(weight, TENSOR, Access::Write).is_ok() {
            fail("R2", "read-only handle permitted write access");
        }
    }

    // --- R2b: borrow must reject aliasing when either argument writes (SkipAliasCheck) ---
    {
        let mut h = Handles::new();
        let present = lend(&mut h, "present", Access::Write, Term::Call);
        if h.borrow(TENSOR, &[(present, Access::Read), (present, Access::Write)]).is_ok() {
            fail("R2", "borrow allowed aliasing write with read");
        }
        if h.borrow(TENSOR, &[(present, Access::Write), (present, Access::Write)]).is_ok() {
            fail("R2", "borrow allowed double write alias");
        }
    }

    // --- R2c: derive must never escalate Read to Write (DeriveEscalate) ---
    {
        let mut h = Handles::new();
        let weight = lend(&mut h, "weight", Access::Read, Term::Mount);
        let view = h.derive(weight, "weight[0..4]", LOW, Access::Write);
        if let Ok(view) = view {
            if h.check(view, TENSOR, Access::Write).is_ok() {
                fail("R2", "derive escalated a Read handle to Write");
            }
        }
    }

    // --- R2d: an object two instances are lent to read is written by neither (DoubleWriteLend) ---
    {
        let mut h1 = Handles::new();
        let mut h2 = Handles::new();
        let a = lend(&mut h1, "shared_weight", Access::Read, Term::Call);
        let b = lend(&mut h2, "shared_weight", Access::Read, Term::Call);
        let w1 = h1.check(a, TENSOR, Access::Write).is_ok();
        let w2 = h2.check(b, TENSOR, Access::Write).is_ok();
        if w1 || w2 {
            fail("R2", "shared read lend granted concurrent Write handle");
        }
    }

    // --- R3: Binding must refuse a second switch while a trial is active (MidStepSwitch) ---
    {
        let mut r0 = Registry::new();
        r0.register(OP, "op", "v0").unwrap();
        r0.seal();
        let mut r1 = Registry::new();
        r1.register(OP, "op", "v1").unwrap();
        r1.seal();
        let mut r2 = Registry::new();
        r2.register(OP, "op", "v2").unwrap();
        r2.seal();

        let mut binding = Binding::new(r0);
        binding.prepare(r1);
        assert!(binding.switch());
        let first_call = *binding.serving().resolve(OP, "op").unwrap();
        // While on trial (kept.is_some()), preparing & attempting a second switch must be refused.
        binding.prepare(r2);
        let switched_again = binding.switch();
        let second_call = *binding.serving().resolve(OP, "op").unwrap();
        if switched_again || first_call != second_call {
            fail("R3", "binding switched serving registry while previous trial remained active");
        }
    }

    // --- R4: After rollback or unregister, removed implementation is never resolved (CallRemoved) ---
    {
        let mut r0 = Registry::new();
        r0.register(OP, "op", "base").unwrap();
        r0.seal();
        let mut r1 = Registry::new();
        r1.register(OP, "op", "trial_buggy").unwrap();
        r1.seal();

        let mut binding = Binding::new(r0);
        binding.prepare(r1);
        assert!(binding.switch());
        let _rolled = binding.rollback();
        if binding.serving().resolve(OP, "op") == Some(&"trial_buggy") {
            fail("R4", "rolled-back implementation was still resolved after rollback");
        }
    }

    // --- R5: Unregister pops only top registration, preserving covered entries (UnregisterWipeAll) ---
    {
        let mut r = Registry::new();
        r.register(OP, "op", "builtin").unwrap();
        r.register(OP, "op", "override1").unwrap();
        r.register(OP, "op/decode", "decode_override").unwrap();
        r.seal();

        assert_eq!(r.unregister(OP, "op"), Some("override1"));
        if r.resolve(OP, "op") != Some(&"builtin") {
            fail("R5_UnregisterFallback", "unregister wiped covered same-path registration");
        }
        assert_eq!(r.unregister(OP, "op/decode"), Some("decode_override"));
        if r.resolve(OP, "op/decode") != Some(&"builtin") {
            fail("R5_UnregisterFallback", "unregister lost parent-path fallback registration");
        }
    }
}
