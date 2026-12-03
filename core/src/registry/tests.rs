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
