//! One writable root shared by the bases of several hosts: each host's processes have a cache
//! directory of their own (`XDG_CACHE_HOME`, which holds the user's sealing key on that host),
//! and every host mounts the writable root at one path, as the ranks of one tensor group across
//! hosts state it (`builder_config.writable_root`).
//!
//! Each host is a process of its own here, with a cache directory of its own: two publishers
//! publish the same keys at once, each as a compile job does (holding the key, staging the module
//! and publishing it), while a reader of each host finds every key and reads the module it found
//! whole, as an engine stages a module (`ops::compute::stage`). The publishers, readers and the
//! root are real processes and a real file system: `TMPDIR` on a network file system the hosts
//! share puts the root there.

#![cfg(test)]

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::process::{Child, Command};
use std::time::{Duration, Instant};

use builder::{BuildRecord, Cache, Key};

/// The role a process of the test plays, when it is one the test started.
const ROLE: &str = "HLSE_CACHE_TEST_ROLE";

/// The shared writable root a role works on.
const ROOT: &str = "HLSE_CACHE_TEST_ROOT";

/// The host a publisher stands for: the content of every module it compiles.
const HOST: &str = "HLSE_CACHE_TEST_HOST";

/// The file whose presence ends the readers' passes: both publishers ended.
const DONE: &str = "publishers-done";

/// The keys both publishers publish.
const KEYS: usize = 24;

/// How long one role may run before the test fails it.
const ROLE_TIMEOUT: Duration = Duration::from_secs(300);

fn keys() -> Vec<Key> {
    (0..KEYS)
        .map(|index| Key::parse(&format!("{index:064x}")).unwrap())
        .collect()
}

fn record() -> BuildRecord {
    BuildRecord {
        source: "cuda build".to_owned(),
        constants: serde_json::json!({"BLOCK": 64}),
        target: "sm_100a".to_owned(),
        device: "NVIDIA GB200".to_owned(),
        toolchain: "t".to_owned(),
    }
}

/// Publishes every key as a compile job of host `host` does: holding the key, staging the module
/// (its `module.cubin` names the host) and publishing it. Every publication must return the
/// directory of a module of the key.
fn publish(cache: &Cache, host: &str) {
    for key in keys() {
        let _held = cache.hold(&key).unwrap();
        let staged = cache.stage(&key).unwrap();
        std::fs::write(staged.join("module.cubin"), format!("{host} {key}")).unwrap();
        std::fs::write(staged.join("metadata.json"), b"{}").unwrap();

        let place = cache.publish(&key, &staged, &record()).unwrap();
        assert_eq!(place, cache.writable().join(key.as_str()));
        assert!(!staged.exists(), "the staged directory of {key} is left");
    }
}

/// Finds and reads every key in passes until the publishers ended, then once more: a key once
/// found stays found at its place with the same content, and every module found verifies and
/// reads whole. The last pass finds every key.
fn read(cache: &Cache, root: &Path) {
    let mut seen: BTreeMap<Key, (PathBuf, Vec<u8>)> = BTreeMap::new();
    loop {
        let last = root.join(DONE).exists();
        for key in keys() {
            let Some(directory) = cache.find(&key) else {
                assert!(
                    !seen.contains_key(&key),
                    "module {key}, found before, is no longer found"
                );
                assert!(!last, "module {key} is not found after both publications");
                continue;
            };
            Cache::verify(&directory)
                .unwrap_or_else(|error| panic!("module {key} found does not verify: {error}"));
            let metadata = std::fs::read(directory.join("metadata.json"))
                .unwrap_or_else(|error| panic!("module {key} found: metadata.json: {error}"));
            assert_eq!(metadata, b"{}");
            let cubin = std::fs::read(directory.join("module.cubin"))
                .unwrap_or_else(|error| panic!("module {key} found: module.cubin: {error}"));

            let first = seen
                .entry(key.clone())
                .or_insert_with(|| (directory.clone(), cubin.clone()));
            assert_eq!(first.0, directory, "module {key} moved");
            assert_eq!(
                String::from_utf8_lossy(&first.1),
                String::from_utf8_lossy(&cubin),
                "module {key} changed under its reader"
            );
        }
        if last {
            return;
        }
    }
}

/// A process of the test standing for one role on one host.
fn spawn(role: &str, root: &Path, cache_directory: &Path, host: &str) -> Child {
    Command::new(std::env::current_exe().unwrap())
        .args([
            "hosts_sharing_a_writable_root_keep_one_module_per_key",
            "--exact",
            "--nocapture",
            "--test-threads=1",
        ])
        .env(ROLE, role)
        .env(ROOT, root)
        .env(HOST, host)
        .env("XDG_CACHE_HOME", cache_directory)
        .spawn()
        .unwrap()
}

/// Waits for `child` to end within the roles' bound, and fails the test unless it succeeded.
fn wait(mut child: Child, name: &str, started: Instant) {
    loop {
        if let Some(status) = child.try_wait().unwrap() {
            assert!(status.success(), "the {name} failed: {status}");
            return;
        }
        if started.elapsed() > ROLE_TIMEOUT {
            let _ = child.kill();
            let _ = child.wait();
            panic!("the {name} did not end within {ROLE_TIMEOUT:?}");
        }
        std::thread::sleep(Duration::from_millis(20));
    }
}

/// Two hosts, each with a cache directory of its own, that publish the same keys into one
/// writable root at once both end with a module of every key, the same one, found by each host's
/// cache; and a reader of either host never finds a module disappear, move or change, nor one
/// that does not verify or read whole.
#[test]
fn hosts_sharing_a_writable_root_keep_one_module_per_key() {
    if let Some(role) = std::env::var_os(ROLE) {
        let root = PathBuf::from(std::env::var_os(ROOT).unwrap());
        let host = std::env::var(HOST).unwrap();
        let cache = Cache::new(Vec::new(), root.join("modules")).unwrap();
        match role.to_str().unwrap() {
            "publish" => publish(&cache, &host),
            "read" => read(&cache, &root),
            other => panic!("no role {other}"),
        }
        return;
    }

    let root = tempfile::tempdir().unwrap();
    let leader = tempfile::tempdir().unwrap();
    let follower = tempfile::tempdir().unwrap();
    let started = Instant::now();

    let readers = [
        spawn("read", root.path(), leader.path(), "leader"),
        spawn("read", root.path(), follower.path(), "follower"),
    ];
    let publishers = [
        spawn("publish", root.path(), leader.path(), "leader"),
        spawn("publish", root.path(), follower.path(), "follower"),
    ];
    for publisher in publishers {
        wait(publisher, "publisher", started);
    }
    std::fs::write(root.path().join(DONE), b"").unwrap();
    for reader in readers {
        wait(reader, "reader", started);
    }

    // Every key holds one module, which either host's cache finds at the key's place.
    let modules = root.path().join("modules");
    for (name, cache_directory) in [("leader", leader.path()), ("follower", follower.path())] {
        let status = spawn("read", root.path(), cache_directory, name)
            .wait()
            .unwrap();
        assert!(
            status.success(),
            "the {name}'s cache does not find every module"
        );
    }
    for key in keys() {
        let cubin = std::fs::read(modules.join(key.as_str()).join("module.cubin")).unwrap();
        let text = String::from_utf8(cubin).unwrap();
        assert!(
            text == format!("leader {key}") || text == format!("follower {key}"),
            "module {key} holds {text}"
        );
    }
}
