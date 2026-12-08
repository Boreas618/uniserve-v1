use super::*;

#[test]
fn a_lookup_takes_the_most_specific_path_and_its_latest_registration() {
    let mut registry = Registry::new();
    assert!(
        registry
            .register("Kernel", "gated_delta_rule", "qwen36")
            .is_ok()
    );
    assert!(
        registry
            .register("Kernel", "gated_delta_rule/prefill", "chunked-gated-delta")
            .is_ok()
    );
    assert!(registry.register("Schedule", "schedule", "arrival").is_ok());
    assert!(
        registry
            .register("Schedule", "schedule", "pd-schedule")
            .is_ok()
    );

    assert_eq!(
        registry.resolve("Kernel", "gated_delta_rule/prefill"),
        Some(&"chunked-gated-delta")
    );
    assert_eq!(
        registry.resolve("Kernel", "gated_delta_rule/decode"),
        Some(&"qwen36")
    );
    assert_eq!(registry.resolve("Kernel", "gemm/f16"), None);
    assert_eq!(
        registry.resolve("Schedule", "schedule"),
        Some(&"pd-schedule")
    );
}

#[test]
fn an_unregistered_implementation_leaves_its_key_to_what_it_covered() {
    let mut registry = Registry::new();
    assert!(
        registry
            .register("Kernel", "gated_delta_rule", "qwen36")
            .is_ok()
    );
    assert!(
        registry
            .register("Kernel", "gated_delta_rule/prefill", "chunked-gated-delta")
            .is_ok()
    );
    assert!(registry.register("Schedule", "schedule", "arrival").is_ok());
    assert!(
        registry
            .register("Schedule", "schedule", "pd-schedule")
            .is_ok()
    );

    assert_eq!(
        registry.unregister("Kernel", "gated_delta_rule/prefill"),
        Some("chunked-gated-delta")
    );
    assert_eq!(
        registry.resolve("Kernel", "gated_delta_rule/prefill"),
        Some(&"qwen36")
    );

    assert_eq!(
        registry.unregister("Schedule", "schedule"),
        Some("pd-schedule")
    );
    assert_eq!(registry.resolve("Schedule", "schedule"), Some(&"arrival"));

    assert_eq!(registry.unregister("Schedule", "schedule"), Some("arrival"));
    assert_eq!(registry.resolve("Schedule", "schedule"), None);
}

#[test]
fn a_sealed_registry_refuses_further_registrations() {
    let mut registry = Registry::new();
    assert!(registry.register("Schedule", "schedule", "arrival").is_ok());
    registry.seal();
    assert!(registry.is_sealed());
    assert_eq!(
        registry.register("Schedule", "schedule", "rogue"),
        Err(Fault::Sealed {
            interface: "Schedule".to_owned(),
            key: "schedule".to_owned(),
        })
    );
}

#[test]
fn active_entries_and_interfaces_iterate_in_sorted_order() {
    let mut registry = Registry::new();
    assert!(registry.register("Schedule", "z", 1).is_ok());
    assert!(registry.register("Kernel", "b", 2).is_ok());
    assert!(registry.register("Kernel", "a", 3).is_ok());
    assert!(registry.register("Kernel", "a", 4).is_ok());

    let ifaces: Vec<&str> = registry.interfaces().collect();
    assert_eq!(ifaces, vec!["Kernel", "Schedule"]);

    let entries: Vec<(&str, &i32)> = registry.all("Kernel").collect();
    assert_eq!(entries, vec![("a", &4), ("b", &2)]);
}

#[test]
fn resolve_with_path_and_prefix_unregister_follow_most_specific_covering_path() {
    let mut registry = Registry::new();
    for (iface, path, imp) in [
        ("Zeta", "a/b/c", 1),
        ("Alpha", "m/n", 2),
        ("Kernel", "attn", 3),
        ("Kernel", "attn/prefill", 4),
        ("Kernel", "attn/prefill/fa3", 5),
        ("Kernel", "mlp", 6),
    ] {
        assert!(registry.register(iface, path, imp).is_ok());
    }

    assert_eq!(
        registry.resolve_with_path("Kernel", "attn/prefill/fa3/batch"),
        Some(("attn/prefill/fa3", &5))
    );
    assert_eq!(
        registry.resolve_with_path("Kernel", "attn/prefill/other"),
        Some(("attn/prefill", &4))
    );
    assert_eq!(registry.resolve_with_path("Kernel", "attn2/prefill"), None);
    assert_eq!(registry.resolve_with_path("Missing", "attn"), None);

    // Unregistering a child key removes the most specific covering prefix (`attn/prefill/fa3`).
    assert_eq!(
        registry.unregister("Kernel", "attn/prefill/fa3/batch"),
        Some(5)
    );
    assert_eq!(
        registry.resolve_with_path("Kernel", "attn/prefill/fa3/batch"),
        Some(("attn/prefill", &4))
    );

    // Removing the only path of an interface removes the interface from sorted iteration.
    assert_eq!(registry.unregister("Alpha", "m/n"), Some(2));
    let ifaces: Vec<&str> = registry.interfaces().collect();
    assert_eq!(ifaces, vec!["Kernel", "Zeta"]);
}

#[test]
fn binding_lifecycle_refuses_prepare_while_on_trial() {
    let mut binding = Binding::new("v1");
    assert_eq!(binding.serving(), &"v1");
    assert_eq!(binding.prepared(), None);
    assert_eq!(binding.kept(), None);
    assert!(!binding.on_trial());
    assert!(!binding.switch());
    assert_eq!(binding.commit(), None);
    assert_eq!(binding.rollback(), None);

    // Prepare, replace prepared candidate, then abort preparation via rollback.
    assert_eq!(binding.prepare("v2"), None);
    assert_eq!(binding.prepared(), Some(&"v2"));
    assert_eq!(binding.prepare("v3"), Some("v2"));
    assert_eq!(binding.prepared(), Some(&"v3"));
    assert_eq!(binding.rollback(), Some("v3"));
    assert_eq!(binding.prepared(), None);
    assert_eq!(binding.serving(), &"v1");

    // Prepare -> switch enters trial; prepare while on trial is refused and returns `Some(next)`.
    assert_eq!(binding.prepare("v4"), None);
    assert!(binding.switch());
    assert!(binding.on_trial());
    assert_eq!(binding.serving(), &"v4");
    assert_eq!(binding.kept(), Some(&"v1"));
    assert_eq!(binding.prepared(), None);

    assert_eq!(binding.prepare("v5"), Some("v5"));
    assert!(binding.on_trial());
    assert_eq!(binding.serving(), &"v4");
    assert_eq!(binding.kept(), Some(&"v1"));
    assert_eq!(binding.prepared(), None);
    assert!(!binding.switch());

    // Rollback restores kept side and leaves binding cleanly idle.
    assert_eq!(binding.rollback(), Some("v4"));
    assert!(!binding.on_trial());
    assert_eq!(binding.serving(), &"v1");
    assert_eq!(binding.kept(), None);
    assert_eq!(binding.prepared(), None);

    // Prepare -> switch -> commit releases kept side and returns to idle.
    assert_eq!(binding.prepare("v6"), None);
    assert!(binding.switch());
    assert_eq!(binding.prepare("v7"), Some("v7"));
    assert_eq!(binding.commit(), Some("v1"));
    assert!(!binding.on_trial());
    assert_eq!(binding.serving(), &"v6");
    assert_eq!(binding.kept(), None);
    assert_eq!(binding.prepared(), None);
}
