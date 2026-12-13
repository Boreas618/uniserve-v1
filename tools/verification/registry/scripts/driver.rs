use std::collections::BTreeMap;
use hlse_core::fault::Fault;
use hlse_core::handles::{Access, Extent, Handle, Handles};
use hlse_core::ledger::Lifetime;
use hlse_core::registry::{Binding, Registry};
use hlse_core::replay::{JsonValue, ReplayDriver, StepAction, TraceReplay, TraceStep};

const REG_IFACE: &str = "Op";

fn leak_str(s: &str) -> &'static str {
    Box::leak(s.to_owned().into_boxed_str())
}

fn parse_access(s: &str) -> Access {
    match s {
        "Read" => Access::Read,
        "Write" => Access::Write,
        other => panic!("unknown access {other:?}"),
    }
}

fn parse_term(s: &str) -> Lifetime {
    match s {
        "Call" => Lifetime::Call,
        "Mount" => Lifetime::Mount,
        other => panic!("unknown term {other:?}"),
    }
}

/// A TLA+ extent `<<offset, length>>`.
fn parse_extent(v: &JsonValue) -> Extent {
    let pair = v.as_arr();
    Extent { offset: pair[0].as_u64(), length: pair[1].as_u64() }
}

fn build_reg_from_tla_table(tbl: &JsonValue) -> Registry<String> {
    let mut r = Registry::new();
    for (p_v, seq_v) in tbl.as_tla_fn() {
        let p = p_v.as_str();
        for m_v in seq_v.as_arr() {
            r.register(REG_IFACE, p, m_v.as_str().to_owned()).expect("register");
        }
    }
    r
}

fn assert_registry_matches_tla(reg: &Registry<String>, tla_tbl: &JsonValue, step_ctx: &str) {
    // Collect all TLA paths and stacks, compute expected best path for each path,
    // and assert Rust `resolve_with_path` matches TLA+ on every path.
    let entries = tla_tbl.as_tla_fn();
    let mut stacks: BTreeMap<String, Vec<String>> = BTreeMap::new();
    for (p_v, seq_v) in &entries {
        let stack: Vec<String> = seq_v.as_arr().iter().map(|v| v.as_str().to_owned()).collect();
        stacks.insert(p_v.as_str().to_owned(), stack);
    }
    for k in stacks.keys() {
        // Compute TLA+ BestPath: longest covering path with non-empty stack.
        let mut best: Option<(&str, &str)> = None;
        for (p, st) in &stacks {
            if st.is_empty() {
                continue;
            }
            let covers = k == p || (k.len() > p.len() && k.starts_with(p.as_str()) && k.as_bytes()[p.len()] == b'/');
            if covers {
                if best.map_or(true, |(bp, _)| p.len() > bp.len()) {
                    best = Some((p.as_str(), st.last().unwrap().as_str()));
                }
            }
        }
        let got = reg.resolve_with_path(REG_IFACE, k).map(|(p, m)| (p, m.as_str()));
        assert_eq!(got, best, "{step_ctx}: resolve_with_path({k:?}) mismatch");
    }
}

fn assert_handles_match_tla(
    handles: &BTreeMap<String, Handles<String>>,
    bijection: &BTreeMap<(String, String), Handle>,
    tla_htable: &JsonValue,
    step_ctx: &str,
) {
    for (inst_v, hmap_v) in tla_htable.as_tla_fn() {
        let inst = inst_v.as_str();
        let tbl = handles.get(inst).expect("instance handles");
        let mut live_count = 0usize;
        for (h_v, slot_v) in hmap_v.as_tla_fn() {
            let h_name = h_v.as_str();
            let present = slot_v.get("present").as_bool();
            let key = (inst.to_owned(), h_name.to_owned());
            if present {
                live_count += 1;
                let &h_rs = bijection.get(&key).unwrap_or_else(|| {
                    panic!("{step_ctx}: missing Rust handle for present TLA slot {key:?}")
                });
                let exp_obj = slot_v.get("obj").as_str();
                let exp_iface = leak_str(slot_v.get("iface").as_str());
                let exp_acc = parse_access(slot_v.get("access").as_str());
                let got_obj = tbl
                    .check(h_rs, exp_iface, exp_acc)
                    .unwrap_or_else(|e| panic!("{step_ctx}: check({key:?}) failed: {e:?}"));
                assert_eq!(got_obj.as_str(), exp_obj, "{step_ctx}: object mismatch for {key:?}");
                let info = tbl
                    .info(h_rs)
                    .unwrap_or_else(|e| panic!("{step_ctx}: info({key:?}) failed: {e:?}"));
                assert_eq!(
                    info.extent,
                    parse_extent(slot_v.get("ext")),
                    "{step_ctx}: extent mismatch for {key:?}"
                );
                assert_eq!(info.access, exp_acc, "{step_ctx}: access mismatch for {key:?}");
                assert_eq!(
                    info.term,
                    parse_term(slot_v.get("term").as_str()),
                    "{step_ctx}: term mismatch for {key:?}"
                );
                if exp_acc == Access::Read {
                    assert_eq!(
                        tbl.check(h_rs, exp_iface, Access::Write),
                        Err(Fault::ReadOnly(h_rs)),
                        "{step_ctx}: Read handle must reject Write for {key:?}"
                    );
                }
            } else {
                assert!(
                    !bijection.contains_key(&key),
                    "{step_ctx}: absent TLA slot {key:?} still mapped in bijection"
                );
            }
        }
        assert_eq!(tbl.len(), live_count, "{step_ctx}: Handles::len mismatch for {inst}");
    }
}

struct RegistryTraceState {
    binding: Binding<Registry<String>>,
    handles: BTreeMap<String, Handles<String>>,
    bijection: BTreeMap<(String, String), Handle>,
    lent_tla: BTreeMap<String, Vec<String>>,
}

struct RegistryReplay;

impl TraceReplay for RegistryReplay {
    type State = RegistryTraceState;

    fn begin_trace(
        &mut self,
        _root: &JsonValue,
        _trace: &JsonValue,
        steps: &[JsonValue],
        _trace_index: usize,
        _init_ctx: &str,
    ) -> Self::State {
        let init_st = steps[0].get("state");
        let init_serving = init_st.get("servingReg").as_str();
        let init_reg_tbl = init_st.get("regTable").tla_fn_get(init_serving);
        let mut init_reg = build_reg_from_tla_table(init_reg_tbl);
        init_reg.seal();
        let mut handles: BTreeMap<String, Handles<String>> = BTreeMap::new();
        for (inst_v, _) in init_st.get("htable").as_tla_fn() {
            handles.insert(inst_v.as_str().to_owned(), Handles::new());
        }
        RegistryTraceState {
            binding: Binding::new(init_reg),
            handles,
            bijection: BTreeMap::new(),
            lent_tla: BTreeMap::new(),
        }
    }

    fn step(&mut self, state: &mut Self::State, step: &TraceStep<'_>) -> StepAction {
        let prev_st = step.prev_state();
        let post_st = step.post_state();
        let act = step.action;
        let args = step.args();
        let ctx = step.context();
        let binding = &mut state.binding;
        let handles = &mut state.handles;
        let bijection = &mut state.bijection;
        let lent_tla = &mut state.lent_tla;

            match act {
                "BeginStep" | "EndStep" => {}
                "Invoke" => {
                    let k = args[1].as_str();
                    let target = post_st.get("callTarget").tla_fn_get(args[0].as_str()).as_arr();
                    let exp_path = target[1].as_str();
                    let exp_idx = target[2].as_usize();
                    let serving_id = post_st.get("servingReg").as_str();
                    let exp_impl = post_st
                        .get("regTable")
                        .tla_fn_get(serving_id)
                        .tla_fn_get(exp_path)
                        .as_arr()[exp_idx - 1]
                        .as_str();
                    let got = binding.serving().resolve_with_path(REG_IFACE, k);
                    assert_eq!(
                        got.map(|(p, m)| (p, m.as_str())),
                        Some((exp_path, exp_impl)),
                        "{ctx}: Invoke resolve mismatch"
                    );
                }
                "EndCall" => {
                    let inst = args[0].as_str();
                    let tbl = handles.get_mut(inst).unwrap();
                    let removed_names = lent_tla.remove(inst).unwrap_or_default();
                    let mut removed_rs = Vec::new();
                    for hn in &removed_names {
                        if let Some(h_rs) = bijection.remove(&(inst.to_owned(), hn.clone())) {
                            removed_rs.push(h_rs);
                        }
                    }
                    tbl.end_call();
                    // A handle whose term ended is refused as stale: its slot's generation
                    // moved on.
                    for h_rs in removed_rs {
                        assert_eq!(
                            tbl.check(h_rs, "IF1", Access::Read),
                            Err(Fault::Stale(h_rs)),
                            "{ctx}: lent handle survived EndCall"
                        );
                    }
                }
                "Lend" => {
                    let inst = args[0].as_str();
                    let h_tla = args[1].as_str();
                    let obj = args[2].as_str();
                    let extent = parse_extent(&args[3]);
                    let acc = parse_access(args[4].as_str());
                    let term = parse_term(args[5].as_str());
                    let iface = leak_str(
                        post_st
                            .get("htable")
                            .tla_fn_get(inst)
                            .tla_fn_get(h_tla)
                            .get("iface")
                            .as_str(),
                    );
                    let h_rs = handles
                        .get_mut(inst)
                        .unwrap()
                        .lend(iface, obj.to_owned(), extent, acc, term)
                        .unwrap_or_else(|e| panic!("{ctx}: lend failed: {e:?}"));
                    assert_ne!(h_rs, 0);
                    assert!(bijection.insert((inst.to_owned(), h_tla.to_owned()), h_rs).is_none());
                    if term == Lifetime::Call {
                        lent_tla.entry(inst.to_owned()).or_default().push(h_tla.to_owned());
                    }
                }
                "Derive" => {
                    let inst = args[0].as_str();
                    let src_tla = args[1].as_str();
                    let new_tla = args[2].as_str();
                    let extent = parse_extent(&args[3]);
                    let acc = parse_access(args[4].as_str());
                    let src_rs = *bijection.get(&(inst.to_owned(), src_tla.to_owned())).unwrap();
                    let post_slot = post_st.get("htable").tla_fn_get(inst).tla_fn_get(new_tla);
                    let obj = post_slot.get("obj").as_str().to_owned();
                    let h_rs = handles
                        .get_mut(inst)
                        .unwrap()
                        .derive(src_rs, obj, extent, acc)
                        .unwrap_or_else(|e| panic!("{ctx}: derive failed: {e:?}"));
                    assert!(bijection.insert((inst.to_owned(), new_tla.to_owned()), h_rs).is_none());
                    if post_slot.get("term").as_str() == "Call" {
                        lent_tla.entry(inst.to_owned()).or_default().push(new_tla.to_owned());
                    }
                }
                "Downgrade" => {
                    let inst = args[0].as_str();
                    let h_tla = args[1].as_str();
                    let h_rs = *bijection.get(&(inst.to_owned(), h_tla.to_owned())).unwrap();
                    handles
                        .get_mut(inst)
                        .unwrap()
                        .downgrade(h_rs)
                        .unwrap_or_else(|e| panic!("{ctx}: downgrade failed: {e:?}"));
                }
                "Release" => {
                    let inst = args[0].as_str();
                    let h_tla = args[1].as_str();
                    let pre_obj = prev_st
                        .get("htable")
                        .tla_fn_get(inst)
                        .tla_fn_get(h_tla)
                        .get("obj")
                        .as_str();
                    let h_rs = bijection.remove(&(inst.to_owned(), h_tla.to_owned())).unwrap();
                    let released = handles.get_mut(inst).unwrap().release(h_rs);
                    assert_eq!(released.as_deref(), Some(pre_obj), "{ctx}: release output mismatch");
                }
                "BaseCall1" => {
                    let inst = args[0].as_str();
                    let iface = leak_str(args[1].as_str());
                    let h1_tla = args[2].as_str();
                    let a1 = parse_access(args[3].as_str());
                    let h1_rs = *bijection.get(&(inst.to_owned(), h1_tla.to_owned())).unwrap();
                    let exp_obj = post_st.get("lastReach").get("e1").get("obj").as_str();
                    let got = handles
                        .get(inst)
                        .unwrap()
                        .check(h1_rs, iface, a1)
                        .unwrap_or_else(|e| panic!("{ctx}: check failed: {e:?}"));
                    assert_eq!(got.as_str(), exp_obj, "{ctx}: BaseCall1 object mismatch");
                }
                "BaseCall2" => {
                    let inst = args[0].as_str();
                    let iface = leak_str(args[1].as_str());
                    let h1_tla = args[2].as_str();
                    let a1 = parse_access(args[3].as_str());
                    let h2_tla = args[4].as_str();
                    let a2 = parse_access(args[5].as_str());
                    let h1_rs = *bijection.get(&(inst.to_owned(), h1_tla.to_owned())).unwrap();
                    let h2_rs = *bijection.get(&(inst.to_owned(), h2_tla.to_owned())).unwrap();
                    handles
                        .get(inst)
                        .unwrap()
                        .borrow(iface, &[(h1_rs, a1), (h2_rs, a2)])
                        .unwrap_or_else(|e| panic!("{ctx}: borrow failed: {e:?}"));
                }
                "Prepare" => {
                    let r_id = args[0].as_str();
                    let base_tbl = post_st.get("regTable").tla_fn_get(r_id);
                    let prep = build_reg_from_tla_table(base_tbl);
                    let prev_prep = binding.prepare(prep);
                    assert!(prev_prep.is_none(), "{ctx}: unexpected prior prepared registry");
                }
                "Register" => {
                    let p = args[0].as_str();
                    let m = args[1].as_str();
                    binding
                        .prepared_mut()
                        .expect("prepared registry")
                        .register(REG_IFACE, p, m.to_owned())
                        .unwrap_or_else(|e| panic!("{ctx}: register failed: {e:?}"));
                }
                "AbortPrepare" => {
                    let dropped = binding.rollback();
                    assert!(dropped.is_some(), "{ctx}: AbortPrepare expected prepared registry");
                }
                "Switch" => {
                    binding.prepared_mut().expect("prepared").seal();
                    assert!(binding.switch(), "{ctx}: Switch returned false");
                }
                "Commit" => {
                    assert!(binding.commit().is_some(), "{ctx}: Commit returned None");
                }
                "Rollback" => {
                    assert!(binding.rollback().is_some(), "{ctx}: Rollback returned None");
                }
                "Unregister" => {
                    let k = args[0].as_str();
                    let pre_serving = prev_st.get("servingReg").as_str();
                    let pre_tbl = prev_st.get("regTable").tla_fn_get(pre_serving);
                    let exp_top = binding.serving().resolve(REG_IFACE, k).cloned();
                    let removed = binding.serving_mut().unregister(REG_IFACE, k);
                    assert_eq!(removed, exp_top, "{ctx}: unregister output mismatch");
                    let _ = pre_tbl;
                }
                other => panic!("{ctx}: unhandled Registry action {other:?}"),
            }

            // Verify full post-state agreement on serving registry, prepared registry, and all handle tables!
            let serving_id = post_st.get("servingReg").as_str();
            assert_registry_matches_tla(
                binding.serving(),
                post_st.get("regTable").tla_fn_get(serving_id),
                &ctx,
            );
            let phase = post_st.get("updatePhase").as_str();
            assert_eq!(binding.on_trial(), phase == "trial", "{ctx}: on_trial mismatch");
            assert_eq!(binding.prepared().is_some(), phase == "preparing", "{ctx}: prepared mismatch");
            if phase == "preparing" {
                let tr_id = post_st.get("trialReg").as_str();
                assert_registry_matches_tla(
                    binding.prepared().unwrap(),
                    post_st.get("regTable").tla_fn_get(tr_id),
                    &ctx,
                );
            }
            assert_handles_match_tla(handles, bijection, post_st.get("htable"), &ctx);
            StepAction::Continue
    }
}

fn main() {
    let path = std::env::args().nth(1).expect("JSON path");
    let raw = std::fs::read_to_string(&path).expect("read JSON");
    let report = ReplayDriver::new(RegistryReplay).run_str(&raw).expect("parse JSON");
    println!("{}", report.summary_line("registry"));
}
