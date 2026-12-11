//! A toolchain child inherits only the explicitly allowlisted ambient host environment variables
//! (plus variables explicitly set via [`Child::env`]); profiler injections (`LD_PRELOAD`,
//! `CUDA_INJECTION64_PATH`, `NSYS_*`, `QUADD_*`) and arbitrary host build flags (`CXXFLAGS`,
//! `NVCC_PREPEND_FLAGS`, unlisted custom vars) never leak into the child.
//!
//! Because this test mutates process-wide environment variables, it runs alone in its own binary.

#![cfg(test)]

use std::time::Duration;

use builder::child::{Child, Sink};

#[test]
fn a_child_inherits_only_allowlisted_and_explicit_environment_variables() {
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
        std::env::set_var("CXXFLAGS", "-O0 -DPOISON");
        std::env::set_var("HLSE_UNLISTED", "leaked");
        std::env::set_var("TZ", "UTC");
    }

    let finished = Child::new("env", Duration::from_secs(30), 0)
        .arg("-0")
        .env("HLSE_EXPLICIT", "explicit")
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
    assert_eq!(value("TZ").as_deref(), Some("UTC"));
    assert_eq!(value("HLSE_EXPLICIT").as_deref(), Some("explicit"));
    for name in [
        "LD_PRELOAD",
        "CUDA_INJECTION64_PATH",
        "NSYS_PROFILING_SESSION_ID",
        "QUADD_INJECTION_CONFIG",
        "CXXFLAGS",
        "HLSE_UNLISTED",
    ] {
        assert_eq!(value(name), None, "{name} leaked into the child");
    }
}
