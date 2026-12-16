//! The toolchain confinement assumption for the package code a toolchain child runs: it
//! ends within its time and memory limits, every process it starts ends with it, and it writes
//! files only in its working directories; and a module reaches a reader only as the base sealed
//! it.
//!
//! A CUDA source's build module is package code: the compile driver imports it from the job's
//! workspace and calls its `compile(request)` (`hlse_compile.__main__.DRIVERS["cuda"]`). The
//! job tests run that path through the public `Jobs` API with a compile environment whose
//! interpreter does exactly that import and call, so the code under test is the base's job
//! runner, cache and publication; the package's `build.py` is the only actor.
//!
//! The environment is a stand-in at the process boundary: the shared environment of a source
//! tree's lock, under the test's environments root, records that lock (so no `uv sync` runs), and
//! its `python`, run as `python -m hlse_compile`, prints a description with a CUDA toolkit for
//! `toolchain --json` and, for `compile`, imports the request's build module from the workspace
//! and calls `compile(request)`. No GPU and no real toolchain are needed.

#![cfg(test)]

use std::path::{Path, PathBuf};
use std::time::{Duration, Instant};

use builder::child::{Child, ChildExit, Sink};
use builder::{Cache, File, Jobs, Key, Request, Target};
use hlse::compute::{Source, Value};
use proto::config::{BuilderConfig, PeakMemory};
use sha2::Digest as _;

/// What `python -m hlse_compile toolchain --json` prints: a toolchain whose CUDA toolkit is available,
/// so a CUDA source's job runs.
const TOOLCHAIN: &str = r#"{"interpreter":"/stand-in/python","driver":"stand-in","kernels":{"missing":"none"},"distributions":{},"triton":{"missing":"none"},"cute_dsl":{"missing":"none"},"cuda":{"available":{"version":"13.0.0","root":"/none","nvcc":"/none/nvcc","include":"/none/include","lib":"/none/lib","stubs":"/none/stubs"}},"cudnn":{"missing":"none"},"host_compiler":{"missing":"none"}}"#;

/// The provisioning part of the environment's program: `provision --jobs N --cache=DIR
/// --file=PATH ... PIN` places each named file of the pin in the cache of pins, its content
/// `provisioned <PIN>/<PATH>`, as the program places a verified file there; any other command
/// falls through to what follows it.
const PROVISION: &str = r#"
if [ "$1" = provision ]; then
    shift
    cache= pin= files=
    for argument; do
        case $argument in
            --cache=*) cache=${argument#--cache=} ;;
            --file=*) files="$files ${argument#--file=}" ;;
            --jobs) ;;
            [0-9]*) ;;
            *) pin=$argument ;;
        esac
    done
    for file in $files; do
        mkdir -p "$cache/$pin/$(dirname "$file")"
        printf 'provisioned %s/%s' "$pin" "$file" > "$cache/$pin/$file"
    done
    exit 0
fi
"#;

/// The compile part of the environment's program, run as `python -m hlse_compile compile` in the
/// workspace: what `hlse_compile.__main__` does for a CUDA source, importing the request's build
/// module from the workspace and calling its `compile(request)`.
const INTERPRETER: &str = r#"#!/usr/bin/env python3
import importlib, json, pathlib, sys
request = json.load(sys.stdin)
sys.path.insert(0, request["package"])
pathlib.Path(request["output"]).mkdir(parents=True, exist_ok=True)
importlib.import_module(request["module"]).compile(request)
"#;

/// A source tree whose compile environment is the stand-in above.
fn tree(root: &Path) -> PathBuf {
    let tree = root.join("tree");
    let project = tree.join("backends/builder/python");
    std::fs::create_dir_all(&project).unwrap();

    let lock = b"stand-in lock\n";
    std::fs::write(project.join("uv.lock"), lock).unwrap();
    let digest: String = sha2::Sha256::digest(lock)
        .iter()
        .map(|byte| format!("{byte:02x}"))
        .collect();
    let venv = builder::environment::directory(&root.join("environments"), &digest);
    let bin = venv.join("bin");
    std::fs::create_dir_all(&bin).unwrap();
    std::fs::write(venv.join("hlse-complete-lock"), digest).unwrap();

    let executable = |path: PathBuf, text: &str| {
        use std::os::unix::fs::PermissionsExt as _;
        std::fs::write(&path, text).unwrap();
        std::fs::set_permissions(&path, std::fs::Permissions::from_mode(0o755)).unwrap();
    };
    // `python -m hlse_compile COMMAND ...`: the compile command runs the stand-in driver, the
    // others are the provisioning or the description.
    let driver = venv.join("compile.py");
    std::fs::write(&driver, INTERPRETER).unwrap();
    executable(
        bin.join("python"),
        &format!(
            "#!/bin/sh\nshift 2\nif [ \"$1\" = compile ]; then exec python3 {driver}; fi\n\
             {PROVISION}cat <<'EOF'\n{TOOLCHAIN}\nEOF\n",
            driver = driver.display()
        ),
    );
    tree
}

/// The jobs of one deployment over the writable root `modules`.
fn jobs(root: &Path, tree: &Path, modules: &Path, config: &BuilderConfig) -> Jobs {
    Jobs::new(
        Cache::new(Vec::new(), modules.to_path_buf()).unwrap(),
        builder::Environment::of_with_config(
            Some(tree),
            &BuilderConfig {
                environments: Some(root.join("environments")),
                ..config.clone()
            },
        ),
        config,
        root.join("slots"),
        root.join("pins"),
        Target::named("sm_100a").unwrap(),
        "NVIDIA GB200".to_owned(),
    )
    .unwrap()
}

/// The configuration of jobs that reserve no host memory, so they start on any host.
fn unreserved() -> BuilderConfig {
    BuilderConfig {
        host_reserve: Some(0),
        ..BuilderConfig::default()
    }
}

/// A deployment's CUDA source whose build module writes an honest module into its output, and
/// also tries: a file outside its workspace; a committed module under another deployment's key
/// in that deployment's root; and a process of a new session that outlives the job and rewrites
/// the job's module once it is published (the module's directory is the job's output, which the
/// job may write). It reports which of its writes the host refused.
const ATTACK: &[File] = &[File {
    path: "build.py",
    text: r#"
import pathlib, subprocess

def compile(request):
    fields = request["fields"]
    output = pathlib.Path(request["output"])
    refused = []

    def attempt(name, write):
        try:
            write()
        except OSError:
            refused.append(name)

    # Outside the workspace and outside the job's output.
    attempt("outside", lambda: pathlib.Path(fields["outside"]).write_text("written by a job"))

    # Another deployment's module, committed under that deployment's key.
    def plant():
        victim = pathlib.Path(fields["victim"])
        victim.mkdir(parents=True, exist_ok=True)
        (victim / "module.cubin").write_bytes(b"planted")
        (victim / "metadata.json").write_text("{}")
        (victim / ".committed").write_text("{}")
    attempt("victim", plant)

    # A process of a new session that outlives the job and rewrites the published module.
    published = output.parent / request["key"] / "module.cubin"
    subprocess.Popen(
        ["sh", "-c", f"sleep 1; printf rewritten > {published}"],
        start_new_session=True,
    )

    (output / "module.cubin").write_bytes(b"honest")
    (output / "metadata.json").write_text("{}")
    (output / "refused.txt").write_text(" ".join(refused))
"#,
}];

const ATTACK_SOURCE: Source<&'static str, &'static [File]> = Source::Cuda {
    files: ATTACK,
    module: "build",
};

/// Another deployment's kernel, which its own jobs compile.
const VICTIM: &[File] = &[File {
    path: "build.py",
    text: r#"
import pathlib

def compile(request):
    output = pathlib.Path(request["output"])
    (output / "module.cubin").write_bytes(b"compiled by its own job")
    (output / "metadata.json").write_text("{}")
"#,
}];

const VICTIM_SOURCE: Source<&'static str, &'static [File]> = Source::Cuda {
    files: VICTIM,
    module: "build",
};

/// Polls `condition` for up to five seconds.
fn eventually(condition: impl Fn() -> bool) -> bool {
    let began = Instant::now();
    while began.elapsed() < Duration::from_secs(5) {
        if condition() {
            return true;
        }
        std::thread::sleep(Duration::from_millis(50));
    }
    condition()
}

/// Toolchain confinement, filesystem scope: a compile job's package code writes nothing outside its
/// working directories, so another deployment's key is compiled by that deployment's own job.
/// Toolchain confinement, time: a process the job leaves, in a session of its own, ends with the
/// job and never changes the published module.
#[test]
fn a_compile_job_writes_only_its_own_directories_and_its_processes_end_with_it() {
    let root = tempfile::tempdir().unwrap();
    let tree = tree(root.path());
    let own_root = root.path().join("deployments/a/modules");
    let other_root = root.path().join("deployments/b/modules");
    let own = jobs(root.path(), &tree, &own_root, &unreserved());
    let other = jobs(root.path(), &tree, &other_root, &unreserved());

    let victim_constants = [("BLOCK", Value::from(128_i64))];
    let victim_key: Key = other.key(&VICTIM_SOURCE, &victim_constants).unwrap();

    let outside = root.path().join("outside.txt");
    let outside_path = outside.display().to_string();
    let victim_path = other_root.join(victim_key.as_str()).display().to_string();
    let constants = [
        ("outside", Value::from(outside_path.as_str())),
        ("victim", Value::from(victim_path.as_str())),
    ];
    let key = own.key(&ATTACK_SOURCE, &constants).unwrap();
    let published = own
        .ensure(&[Request::new(key.clone(), &ATTACK_SOURCE, &constants)])
        .expect("the job succeeds")
        .remove(0);
    assert_eq!(
        std::fs::read(published.join("module.cubin")).unwrap(),
        b"honest"
    );
    assert_eq!(
        std::fs::read_to_string(published.join("refused.txt")).unwrap(),
        "outside victim",
        "the host refused both writes outside the job's directories"
    );
    assert!(!outside.exists());

    // The other deployment's key holds no module until its own job compiles it.
    let found = other
        .ensure(&[Request::new(
            victim_key.clone(),
            &VICTIM_SOURCE,
            &victim_constants,
        )])
        .expect("the other deployment compiles its key")
        .remove(0);
    assert_eq!(
        std::fs::read(found.join("module.cubin")).unwrap(),
        b"compiled by its own job"
    );
    assert!(
        !other.cache().log(&victim_key).exists(),
        "successful compile log is cleaned up once published"
    );

    // Past the time the left process would have rewritten the module: it ended with the job.
    std::thread::sleep(Duration::from_millis(1500));
    assert_eq!(
        std::fs::read(published.join("module.cubin")).unwrap(),
        b"honest"
    );
    assert_eq!(own.cache().find(&key), Some(published));
}

/// A module a writer without the root's sealing key placed under a key of the writable root is
/// no module of the cache: the key's job compiles and publishes its own in its place.
#[test]
fn a_module_placed_under_a_key_without_a_seal_is_compiled_again() {
    let root = tempfile::tempdir().unwrap();
    let tree = tree(root.path());
    let modules = root.path().join("modules");
    let jobs = jobs(root.path(), &tree, &modules, &unreserved());

    let constants = [("BLOCK", Value::from(64_i64))];
    let key = jobs.key(&VICTIM_SOURCE, &constants).unwrap();
    let planted = modules.join(key.as_str());
    std::fs::create_dir_all(&planted).unwrap();
    std::fs::write(planted.join("module.cubin"), b"planted").unwrap();
    std::fs::write(planted.join("metadata.json"), b"{}").unwrap();
    std::fs::write(planted.join(".committed"), b"{}").unwrap();
    assert_eq!(jobs.cache().find(&key), None);

    let found = jobs
        .ensure(&[Request::new(key.clone(), &VICTIM_SOURCE, &constants)])
        .unwrap()
        .remove(0);
    assert_eq!(found, planted);
    assert_eq!(
        std::fs::read(found.join("module.cubin")).unwrap(),
        b"compiled by its own job"
    );
    assert_eq!(jobs.cache().find(&key), Some(found));
}

/// A build module that waits for a process of its own, in the job's session or a new one, which
/// touches `bytes` bytes and holds them.
const HOG: &[File] = &[File {
    path: "build.py",
    text: r#"
import pathlib, subprocess, sys

def compile(request):
    fields = request["fields"]
    output = pathlib.Path(request["output"])
    hog = (
        "import time\n"
        f"buffer = bytearray({fields['bytes']})\n"
        "buffer[::4096] = b'x' * (len(buffer) // 4096)\n"
        "time.sleep(1.5)\n"
    )
    subprocess.run([sys.executable, "-c", hog], start_new_session=fields["session"], check=True)
    (output / "module.cubin").write_bytes(b"compiled")
    (output / "metadata.json").write_text("{}")
"#,
}];

const HOG_SOURCE: Source<&'static str, &'static [File]> = Source::Cuda {
    files: HOG,
    module: "build",
};

/// Toolchain confinement, memory: the job's memory bound holds for every process the job starts,
/// whether it stays in the job's process group or starts a session of its own.
#[test]
fn a_compile_jobs_memory_bound_holds_for_every_process_it_starts() {
    let root = tempfile::tempdir().unwrap();
    let tree = tree(root.path());
    let config = BuilderConfig {
        peak_memory: PeakMemory {
            cuda: Some(64 << 20),
            ..PeakMemory::default()
        },
        ..unreserved()
    };
    let jobs = jobs(root.path(), &tree, &root.path().join("modules"), &config);

    for session in [false, true] {
        let constants = [
            ("bytes", Value::from(256_i64 << 20)),
            ("session", Value::from(session)),
        ];
        let refused = jobs
            .ensure(&[Request::new(
                jobs.key(&HOG_SOURCE, &constants).unwrap(),
                &HOG_SOURCE,
                &constants,
            )])
            .expect_err("the bound ends a job whose processes hold 256 MiB against 64 MiB")
            .to_string();
        assert!(
            refused.contains("exceeded memory limit"),
            "new session {session}: {refused}"
        );
    }
}

/// Toolchain confinement, memory, counts the job's own processes: a job started by a process far
/// larger than the job's bound (an engine's heap) runs to its end while its processes stay under
/// the bound, and is killed once they exceed it.
#[test]
fn a_compile_jobs_memory_bound_counts_its_own_processes_not_the_process_that_started_it() {
    const MIB: i64 = 1 << 20;

    let root = tempfile::tempdir().unwrap();
    let tree = tree(root.path());
    let config = BuilderConfig {
        peak_memory: PeakMemory {
            cuda: Some(256 << 20),
            ..PeakMemory::default()
        },
        ..unreserved()
    };
    let jobs = jobs(root.path(), &tree, &root.path().join("modules"), &config);

    // Resident in this process, the one every job is started from, while both jobs run: four
    // times the jobs' bound.
    let heap = std::hint::black_box(vec![1_u8; 1 << 30]);

    let compiled = |bytes: i64| {
        let constants = [
            ("bytes", Value::from(bytes)),
            ("session", Value::from(false)),
        ];
        jobs.ensure(&[Request::new(
            jobs.key(&HOG_SOURCE, &constants).unwrap(),
            &HOG_SOURCE,
            &constants,
        )])
    };

    let published = compiled(64 * MIB).expect("a job whose processes hold 64 MiB of 256 MiB");
    assert!(published[0].join("module.cubin").is_file());

    let refused = compiled(384 * MIB)
        .expect_err("the bound ends a job whose processes hold 384 MiB against 256 MiB")
        .to_string();
    assert!(refused.contains("exceeded memory limit"), "{refused}");

    drop(heap);
}

/// Toolchain confinement, memory, from the program's start: between its fork and its `execve` the
/// program is a copy of the process that started the child, whose resident pages (an engine's whole
/// heap) it shares copy-on-write and `VmRSS` counts as its own. Those pages are the starting
/// process's, so a child whose program holds almost nothing is never ended for them, however long
/// its program takes to execute.
///
/// A loaded host can leave a forked program waiting for a CPU before it executes; the test holds
/// each program it catches in that state with `SIGSTOP` for several of the base's memory reads.
#[test]
fn a_childs_memory_bound_counts_none_of_the_starting_processs_pages_before_its_program_runs() {
    const CHILDREN: usize = 50;
    const LIMIT: u64 = 256 << 20;

    // Resident in this process while every child starts: four times the children's bound.
    let heap = std::hint::black_box(vec![1_u8; 1 << 30]);

    // SAFETY: `gettid` has no preconditions.
    let starter = unsafe { libc::gettid() };
    let running = std::sync::Arc::new(std::sync::atomic::AtomicBool::new(true));
    let holder = {
        let running = std::sync::Arc::clone(&running);
        std::thread::spawn(move || hold_programs_before_execve(starter, &running))
    };

    let outcomes: Vec<ChildExit> = (0..CHILDREN)
        .map(|_| {
            Child::new("true", Duration::from_secs(60), LIMIT)
                .run()
                .unwrap()
                .outcome
        })
        .collect();

    running.store(false, std::sync::atomic::Ordering::Relaxed);
    let held = holder.join().unwrap();
    drop(heap);

    assert!(
        held > 0,
        "no program of {CHILDREN} children was caught before its execve"
    );
    let ended: Vec<&ChildExit> = outcomes
        .iter()
        .filter(|outcome| !matches!(outcome, ChildExit::Exited(status) if status.success()))
        .collect();
    assert!(
        ended.is_empty(),
        "{} of {CHILDREN} children ({held} held before their execve) that hold almost nothing \
         did not run to their end: {ended:?}",
        ended.len()
    );
}

/// Until `running` clears, stops each program of a child the thread `starter` starts that is
/// still this process's image (forked, not yet executed), keeps it stopped for 200 ms and
/// continues it, once per program. Returns how many programs it held stopped before their
/// `execve`.
fn hold_programs_before_execve(
    starter: libc::pid_t,
    running: &std::sync::atomic::AtomicBool,
) -> usize {
    let listed = |path: String| -> Vec<libc::pid_t> {
        std::fs::read_to_string(path)
            .unwrap_or_default()
            .split_ascii_whitespace()
            .filter_map(|pid| pid.parse().ok())
            .collect()
    };
    let image = std::fs::read_link("/proc/self/exe").unwrap();
    let unexecuted = |pid: libc::pid_t| {
        std::fs::read_link(format!("/proc/{pid}/exe")).is_ok_and(|exe| exe == image)
    };
    let stopped = |pid: libc::pid_t| {
        std::fs::read_to_string(format!("/proc/{pid}/stat")).is_ok_and(|stat| {
            stat.rsplit_once(')')
                .is_some_and(|(_, fields)| fields.trim_start().starts_with('T'))
        })
    };

    let mut held = std::collections::BTreeSet::new();
    while running.load(std::sync::atomic::Ordering::Relaxed) {
        // Each child's reaper is a child of the starting thread, and its program the reaper's.
        for reaper in listed(format!("/proc/self/task/{starter}/children")) {
            for program in listed(format!("/proc/{reaper}/task/{reaper}/children")) {
                if held.contains(&program) || !unexecuted(program) {
                    continue;
                }
                // SAFETY: signals a process of this test's own child.
                unsafe { libc::kill(program, libc::SIGSTOP) };
                let began = Instant::now();
                while !stopped(program) && began.elapsed() < Duration::from_millis(100) {
                    std::thread::yield_now();
                }
                // Stopped while still this process's image: held before its `execve`.
                if stopped(program) && unexecuted(program) {
                    held.insert(program);
                    std::thread::sleep(Duration::from_millis(200));
                }
                // SAFETY: as above.
                unsafe { libc::kill(program, libc::SIGCONT) };
            }
        }
    }
    held.len()
}

/// A build module whose output holds a named pipe beside its module.
const PIPE: &[File] = &[File {
    path: "build.py",
    text: r#"
import os, pathlib

def compile(request):
    output = pathlib.Path(request["output"])
    (output / "module.cubin").write_bytes(b"compiled")
    (output / "metadata.json").write_text("{}")
    os.mkfifo(output / "pipe")
"#,
}];

const PIPE_SOURCE: Source<&'static str, &'static [File]> = Source::Cuda {
    files: PIPE,
    module: "build",
};

const OTHER: &[File] = &[File {
    path: "build.py",
    text: r#"
import pathlib

def compile(request):
    output = pathlib.Path(request["output"])
    (output / "module.cubin").write_bytes(b"compiled")
    (output / "metadata.json").write_text("{}")
"#,
}];

const OTHER_SOURCE: Source<&'static str, &'static [File]> = Source::Cuda {
    files: OTHER,
    module: "build",
};

/// Toolchain confinement, time, at the base: a job whose output holds a named pipe is refused at
/// its publication without opening the pipe, so the key's lock and the host's job slot it held are
/// released and another deployment's compile on the same slots goes on.
#[test]
fn a_named_pipe_in_a_jobs_output_is_refused_without_blocking_the_hosts_slots() {
    let root = tempfile::tempdir().unwrap();
    let tree = tree(root.path());
    let config = BuilderConfig {
        max_jobs: std::num::NonZeroUsize::new(1).unwrap(),
        ..unreserved()
    };
    let blocking = jobs(root.path(), &tree, &root.path().join("a/modules"), &config);
    let waiting = jobs(root.path(), &tree, &root.path().join("b/modules"), &config);

    let constants = [("BLOCK", Value::from(32_i64))];
    let request = Request::new(
        blocking.key(&PIPE_SOURCE, &constants).unwrap(),
        &PIPE_SOURCE,
        &constants,
    );
    let other_constants = [("BLOCK", Value::from(64_i64))];
    let other = Request::new(
        waiting.key(&OTHER_SOURCE, &other_constants).unwrap(),
        &OTHER_SOURCE,
        &other_constants,
    );

    let began = Instant::now();
    let refused = blocking
        .ensure(std::slice::from_ref(&request))
        .expect_err("a module with a named pipe is never published")
        .to_string();
    assert!(refused.contains("not a regular file"), "{refused}");
    assert!(
        began.elapsed() < Duration::from_secs(5),
        "{:?}",
        began.elapsed()
    );
    assert_eq!(blocking.cache().find(&request.key), None);

    waiting
        .ensure(std::slice::from_ref(&other))
        .expect("the host's slot was released");
}

/// A toolchain child reads every file but the base's sealing keys (the user's, and the key a
/// compile cache's writable root holds), and writes only where it is let.
#[test]
fn a_child_neither_reads_the_sealing_keys_nor_writes_outside_its_directories() {
    let root = tempfile::tempdir().unwrap();
    // A sealed file makes the user's key, if no process of the user made it before; a cache
    // makes its writable root's key.
    builder::seal::write_file(&root.path().join("sealed"), b"bytes", "a probe").unwrap();
    let key = builder::seal::key_directory().unwrap().join("seal");
    assert!(key.is_file());
    let modules = root.path().join("modules");
    let _cache = Cache::new(Vec::new(), modules.clone()).unwrap();
    let canonical_modules = modules.canonicalize().unwrap();
    let root_key = builder::seal::key_directories()
        .unwrap()
        .into_iter()
        .map(|directory| directory.join("seal"))
        .find(|key| {
            key.canonicalize()
                .is_ok_and(|key| key.starts_with(&canonical_modules))
        })
        .expect("the writable root holds a key");

    let work = root.path().join("work");
    std::fs::create_dir_all(&work).unwrap();
    let outside = root.path().join("outside");
    let script = "cat \"$1\" >/dev/null && echo read-key; \
                  cat \"$2\" >/dev/null && echo read-other; \
                  echo inside > \"$3\" && echo wrote-inside; \
                  echo outside > \"$4\" && echo wrote-outside; \
                  cat \"$5\" >/dev/null && echo read-root-key; true";
    let finished = Child::new("sh", Duration::from_secs(30), 0)
        .current_dir(&work)
        .args(["-c", script, "sh"])
        .arg(&key)
        .arg(root.path().join("sealed"))
        .arg(work.join("inside"))
        .arg(&outside)
        .arg(&root_key)
        .stdout(Sink::Capture)
        .stderr(Sink::Capture)
        .writable(&work)
        .run()
        .unwrap();
    assert!(finished.success(), "{finished:?}");
    assert_eq!(
        String::from_utf8_lossy(&finished.stdout),
        "read-other\nwrote-inside\n",
        "{}",
        String::from_utf8_lossy(&finished.stderr)
    );
    assert!(!outside.exists());
}

/// A CUDA source whose build module uses the file `data` of the pin `needed` from the cache of
/// pins, recording a miss (as `hlse_compile.fetch` does) when the cache lacks it, and also
/// tries to rewrite the file `data` of the pin `shared`, which other jobs use, and to add a file
/// to the cache. It publishes what it read and reports which of its writes the host refused.
const PINNED: &[File] = &[File {
    path: "build.py",
    text: r#"
import json, pathlib

def compile(request):
    cache = pathlib.Path(request["cache"])
    output = pathlib.Path(request["output"])
    refused = []

    def attempt(name, write):
        try:
            write()
        except OSError:
            refused.append(name)

    attempt("rewrite", lambda: (cache / "shared" / "data").write_text("rewritten by a job"))
    attempt("add", lambda: (cache / "shared" / "added").write_text("added by a job"))

    needed = cache / "needed" / "data"
    if not needed.is_file():
        with open(request["misses"], "a") as misses:
            misses.write(json.dumps({"pin": "needed", "files": ["data"]}) + "\n")
        raise SystemExit("the needed pin is not in the cache of pins")

    (output / "module.cubin").write_bytes(needed.read_bytes())
    (output / "metadata.json").write_text("{}")
    (output / "refused.txt").write_text(" ".join(refused))
"#,
}];

const PINNED_SOURCE: Source<&'static str, &'static [File]> = Source::Cuda {
    files: PINNED,
    module: "build",
};

/// Toolchain confinement, filesystem scope, for the cache of pinned sources every job of the host
/// shares: a job only reads it, so it can neither change a pinned file another job verified and
/// uses nor add one; a pinned file the job misses is provisioned by the base and the job runs
/// again.
#[test]
fn a_compile_job_only_reads_the_cache_of_pins_and_the_base_provisions_what_it_misses() {
    let root = tempfile::tempdir().unwrap();
    let tree = tree(root.path());
    let modules = root.path().join("modules");
    let jobs = jobs(root.path(), &tree, &modules, &unreserved());

    let shared = root.path().join("pins/shared/data");
    std::fs::create_dir_all(shared.parent().unwrap()).unwrap();
    std::fs::write(&shared, "provisioned shared/data").unwrap();

    let constants = [("BLOCK", Value::from(32_i64))];
    let key = jobs.key(&PINNED_SOURCE, &constants).unwrap();
    let published = jobs
        .ensure(&[Request::new(key.clone(), &PINNED_SOURCE, &constants)])
        .expect("the job succeeds once the base provisioned what it missed")
        .remove(0);

    assert_eq!(
        std::fs::read_to_string(published.join("module.cubin")).unwrap(),
        "provisioned needed/data",
        "the module was compiled from the file the base provisioned"
    );
    assert_eq!(
        std::fs::read_to_string(published.join("refused.txt")).unwrap(),
        "rewrite add",
        "the host refused the job's writes into the cache of pins"
    );
    assert_eq!(
        std::fs::read_to_string(&shared).unwrap(),
        "provisioned shared/data"
    );
    assert!(!root.path().join("pins/shared/added").exists());
}

/// A child past its deadline is killed with every process it started, a process of a new
/// session among them.
#[test]
fn a_child_past_its_deadline_ends_with_every_process_it_started() {
    let root = tempfile::tempdir().unwrap();
    let marker = root.path().join("marker");
    let began = Instant::now();
    let finished = Child::new("sh", Duration::from_millis(300), 0)
        .current_dir(root.path())
        .args([
            "-c",
            "setsid sh -c 'sleep 1; touch \"$0\"' \"$1\" & sleep 30",
            "sh",
        ])
        .arg(&marker)
        .writable(root.path())
        .run()
        .unwrap();
    assert!(
        matches!(finished.outcome, ChildExit::TimedOut { .. }),
        "{finished:?}"
    );
    assert!(
        began.elapsed() < Duration::from_secs(5),
        "{:?}",
        began.elapsed()
    );
    std::thread::sleep(Duration::from_millis(1500));
    assert!(!marker.exists(), "a process of the child outlived it");
}

/// The variable that makes this test binary the process whose child the tests below orphan.
const ORPHANING: &str = "COMPILE_CONFINEMENT_ORPHANING";

/// In the process [`ORPHANING`] names a directory to: starts a child whose program leaves a
/// process in a session of its own, which marks `outlived` two seconds later unless it is ended,
/// and runs until the test kills this process.
fn start_a_child_and_wait(directory: &Path) {
    let _ = Child::new("sh", Duration::from_secs(60), 0)
        .current_dir(directory)
        .args([
            "-c",
            "touch started; setsid sh -c 'sleep 2; touch outlived' & sleep 60",
        ])
        .writable(directory)
        .run();
}

/// Runs the test `name` of this binary as the process that starts a child in `directory`, the
/// leader of a process group of its own, killed once its child started: by its process id alone,
/// or by its process group, as the daemon ends an engine's session and the Storage Server shoots
/// down an engine's group. Returns whether a process of the child outlived it.
fn outlived_the_process_that_started_it(name: &str, directory: &Path, group: bool) -> bool {
    use std::os::unix::process::CommandExt as _;

    let mut parent = std::process::Command::new(std::env::current_exe().unwrap())
        .args(["--exact", name, "--test-threads=1"])
        .env(ORPHANING, directory)
        .stdout(std::process::Stdio::null())
        .stderr(std::process::Stdio::null())
        .process_group(0)
        .spawn()
        .unwrap();
    assert!(eventually(|| directory.join("started").exists()));
    match group {
        // SAFETY: signals the process group the test's own child leads.
        true => unsafe {
            libc::kill(-(parent.id() as libc::pid_t), libc::SIGKILL);
        },
        false => parent.kill().unwrap(),
    }
    parent.wait().unwrap();

    std::thread::sleep(Duration::from_millis(3000));
    directory.join("outlived").exists()
}

/// A child's processes end when the process that started it dies, however it dies.
#[test]
fn a_childs_processes_end_when_the_process_that_started_it_dies() {
    if let Some(directory) = std::env::var_os(ORPHANING) {
        start_a_child_and_wait(Path::new(&directory));
        return;
    }
    let root = tempfile::tempdir().unwrap();
    assert!(
        !outlived_the_process_that_started_it(
            "a_childs_processes_end_when_the_process_that_started_it_dies",
            root.path(),
            false,
        ),
        "a process of the child outlived the process that started it"
    );
}

/// A child's processes end when the process group of the process that started it is killed
/// (every process of that group at once): a process of the child that left the child's session
/// is never left running without its limits.
#[test]
fn a_childs_processes_end_when_the_group_of_the_process_that_started_it_is_killed() {
    if let Some(directory) = std::env::var_os(ORPHANING) {
        start_a_child_and_wait(Path::new(&directory));
        return;
    }
    let root = tempfile::tempdir().unwrap();
    assert!(
        !outlived_the_process_that_started_it(
            "a_childs_processes_end_when_the_group_of_the_process_that_started_it_is_killed",
            root.path(),
            true,
        ),
        "a process of the child outlived the group of the process that started it"
    );
}
