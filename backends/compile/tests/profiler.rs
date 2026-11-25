//! A toolchain child of a profiled base: the injection an Nsight Systems session hands down to the
//! base's processes does not reach the child, whose confinement keeps it from the profiler's
//! agent, while the rest of the base's environment does.
//!
//! The base's environment is this test process's: the test sets a session's variables as
//! `nsys launch` sets them, so it runs alone in its own test binary.

#![cfg(test)]

use std::time::Duration;

use compile::child::{Child, Sink};

#[test]
fn a_child_of_a_profiled_base_inherits_no_profiler_injection() {
    let target = "/opt/nvidia/nsight-systems/target-linux-sbsa-armv8";
    let preload = format!(
        "{target}/libToolsInjectionProxy64.so:{target}/libLinuxKeyboardInterceptorProxy.so \
         /opt/vendor/lib/libkept.so"
    );
    // SAFETY: this binary runs this one test, on one thread, before it starts any process.
    unsafe {
        std::env::set_var("LD_PRELOAD", &preload);
        std::env::set_var(
            "CUDA_INJECTION64_PATH",
            format!("{target}/libToolsInjection64.so"),
        );
        std::env::set_var("NSYS_PROFILING_SESSION_ID", "101808966");
        std::env::set_var("QUADD_INJECTION_CONFIG", "/tmp/injection_config");
        std::env::set_var("EVOSERVE_KEPT", "kept");
    }

    // `env -0` prints the program's environment as NUL-terminated entries; the loader does not
    // fail on a preloaded library it cannot find.
    let finished = Child::new("env", Duration::from_secs(30), 0)
        .arg("-0")
        .stdout(Sink::Capture)
        .stderr(Sink::Capture)
        .run()
        .unwrap();
    assert!(finished.success(), "{finished:?}");

    let entries: Vec<String> = finished
        .stdout
        .split(|byte| *byte == 0)
        .filter(|entry| !entry.is_empty())
        .map(|entry| String::from_utf8_lossy(entry).into_owned())
        .collect();
    let value = |name: &str| {
        entries
            .iter()
            .find_map(|entry| entry.strip_prefix(&format!("{name}=")).map(str::to_owned))
    };
    assert_eq!(
        value("LD_PRELOAD").as_deref(),
        Some("/opt/vendor/lib/libkept.so")
    );
    assert_eq!(value("EVOSERVE_KEPT").as_deref(), Some("kept"));
    for name in [
        "CUDA_INJECTION64_PATH",
        "NSYS_PROFILING_SESSION_ID",
        "QUADD_INJECTION_CONFIG",
    ] {
        assert_eq!(value(name), None, "{name} reached the child");
    }
}
