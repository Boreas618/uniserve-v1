//! Pure-CPU unit tests for the sanitizer worker's drop-before-forget candidate release and
//! [`ops::SourceScope`] inheritance across scoped rank threads.

use std::sync::Arc;

use super::candidate::release_candidate_replacement;
use super::rank::{spawn_rank, spawn_scoped_with_scope};

/// Candidate `(runner, model, region)` must be dropped strictly before `forget` executes so tensor
/// leases are gone before VMM flush/free.
#[test]
fn release_candidate_replacement_drops_before_forget() {
    use std::sync::Mutex as StdMutex;

    struct DropTag {
        name: &'static str,
        events: Arc<StdMutex<Vec<&'static str>>>,
    }
    impl Drop for DropTag {
        fn drop(&mut self) {
            self.events.lock().unwrap().push(self.name);
        }
    }

    let events = Arc::new(StdMutex::new(Vec::new()));
    let model = DropTag {
        name: "model",
        events: Arc::clone(&events),
    };
    let runner = DropTag {
        name: "runner",
        events: Arc::clone(&events),
    };
    let region = DropTag {
        name: "region",
        events: Arc::clone(&events),
    };
    let had_region =
        release_candidate_replacement(Some((model, runner, Some(region), Vec::new())), |_| {
            events.lock().unwrap().push("forget");
            Ok(())
        })
        .unwrap();
    assert!(had_region);
    let log = events.lock().unwrap().clone();
    assert_eq!(log, vec!["runner", "model", "region", "forget"]);
}

/// `spawn_rank` must capture and enter the parent thread's [`ops::SourceScope`] inside every
/// `sanitizer-rank-{index}` thread so candidate remodeling and kernel generation lookups observe
/// the epoch's real non-`meta` `Build` and kernel `Sources`.
#[test]
fn spawn_rank_inherits_parent_source_scope_and_non_meta_build() {
    let parent_build = Arc::new(builder::Build::new(
        "tc-sanitizer-test",
        "test-arch",
        "test-gpu",
    ));
    let parent_sources = Arc::new(ops::compute::Sources::of([(
        "sanitizer-test-pkg",
        "kernel.cu",
        "// test kernel",
    )]));
    let parent_scope = ops::SourceScope::with_build_and_sources(
        Some(Arc::clone(&parent_build)),
        Some(Arc::clone(&parent_sources)),
    );
    let _parent_guard = parent_scope.enter();

    let observed = std::thread::scope(|scope| {
        let handles: Vec<_> = (0..4)
            .map(|index| {
                let expected_build = Arc::clone(&parent_build);
                spawn_rank(scope, index, move || {
                    let child_scope = ops::current_scope()
                        .expect("spawn_rank child thread must enter parent ops::SourceScope");
                    let child_build = child_scope
                        .build()
                        .expect("inherited SourceScope must preserve parent Build");
                    assert!(
                        Arc::ptr_eq(&child_build, &expected_build),
                        "spawn_rank must inherit the exact parent Build, not a meta fallback"
                    );
                    assert_ne!(child_build.target, "meta");
                    assert_eq!(child_build.target, "test-arch");
                    assert_eq!(child_build.device, "test-gpu");
                    assert_eq!(child_build.toolchains.all, "tc-sanitizer-test");

                    let sources = child_scope.sources();
                    let source = sources
                        .file("sanitizer-test-pkg", "kernel.cu")
                        .expect("inherited SourceScope must carry parent Sources");
                    assert_eq!(source.text.as_ref(), "// test kernel");

                    let generation = crate::modules::kernels::generation(7);
                    let gen_source = generation
                        .sources()
                        .file("sanitizer-test-pkg", "kernel.cu")
                        .expect("modules::kernels::generation must use inherited SourceScope");
                    assert_eq!(gen_source.text.as_ref(), "// test kernel");

                    child_scope
                })
                .expect("spawning sanitizer rank thread")
            })
            .collect();
        handles
            .into_iter()
            .map(|handle| handle.join().expect("rank thread panicked"))
            .collect::<Vec<_>>()
    });

    // Mutating the parent scope's Build must be visible through every returned child SourceScope,
    // proving they share the exact same underlying `SourceScope` state.
    let updated_build = Arc::new(builder::Build::new(
        "tc-sanitizer-updated",
        "test-arch",
        "test-gpu",
    ));
    parent_scope.set_build(Arc::clone(&updated_build));
    for child_scope in observed {
        let seen = child_scope.build().expect("updated build visible");
        assert!(Arc::ptr_eq(&seen, &updated_build));
    }
}

/// Verifies `spawn_scoped_with_scope` (used by `open_sanitizer_ranks` as well as `spawn_rank`)
/// inherits the active parent `ops::SourceScope` and cleanly leaves `current_scope()` as `None`
/// when the parent has no entered scope.
#[test]
fn spawn_scoped_with_scope_propagates_parent_scope_and_handles_absent_scope() {
    let parent_build = Arc::new(builder::Build::new("tc-open-test", "test-arch", "test-gpu"));
    let parent_scope =
        ops::SourceScope::with_build_and_sources(Some(Arc::clone(&parent_build)), None);

    std::thread::scope(|scope| {
        let _parent_guard = parent_scope.enter();
        let build = spawn_scoped_with_scope(scope, "sanitizer-open-0".to_owned(), || {
            let child_scope = ops::current_scope()
                .expect("spawn_scoped_with_scope must enter parent ops::SourceScope");
            child_scope.build().expect("parent Build must be visible")
        })
        .expect("spawning sanitizer-open thread")
        .join()
        .expect("sanitizer-open thread panicked");
        assert!(Arc::ptr_eq(&build, &parent_build));
        assert_ne!(build.target, "meta");
    });

    // Run on a clean thread with no entered `SourceScope`: `spawn_rank` must not fabricate one.
    std::thread::spawn(|| {
        assert!(ops::current_scope().is_none());
        std::thread::scope(|scope| {
            let seen = spawn_rank(scope, 0, ops::current_scope)
                .expect("spawning unscoped rank thread")
                .join()
                .expect("unscoped rank thread panicked");
            assert!(seen.is_none());
        });
    })
    .join()
    .expect("clean thread panicked");
}
