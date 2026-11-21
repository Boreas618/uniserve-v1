//! A module's device slice (`Module::slice`) as the base tells a program from a generation by
//! it: an edit of host code alone, in the crate that also registers device code, keeps the slice
//! while it changes the module; an edit of device code changes the slice; a module whose
//! registrations are all host-side has the empty slice, the slice of no module.

#![cfg(test)]

use std::path::{Path, PathBuf};

use registry::Module;

/// A kernel of the operator `twice`, which copies its input into its output: device code.
const KERNEL: &str = r#"
struct Copying;

impl Kernel<Twice> for Copying {
    fn launch(&self, arguments: TwiceArgs<'_>) -> Result<()> {
        uniserve::base::copy(arguments.out.handle(), arguments.x.handle())
    }
}
"#;

/// The same kernel, copying twice.
const KERNEL_EDITED: &str = r#"
struct Copying;

impl Kernel<Twice> for Copying {
    fn launch(&self, arguments: TwiceArgs<'_>) -> Result<()> {
        uniserve::base::copy(arguments.out.handle(), arguments.x.handle())?;
        uniserve::base::copy(arguments.out.handle(), arguments.x.handle())
    }
}
"#;

/// A schedule that takes the waiting requests into the first group: host code.
const SCHEDULE: &str = r#"
struct First;

impl Schedule for First {
    fn pick(&mut self, queue: &Queue, _budget: &Budget) -> Vec<Batch> {
        let Some(group) = queue.groups().first() else {
            return Vec::new();
        };
        let mut batch = Batch::new(group);
        for request in queue.waiting() {
            batch.push(request, request.pending());
        }
        vec![batch]
    }

    fn preempt(&mut self, queue: &Queue, _shortage: &Shortage) -> Vec<Victim> {
        queue.running().map(Victim::from).collect()
    }

    fn reject(&mut self, _queue: &Queue) -> Vec<RequestId> {
        Vec::new()
    }
}
"#;

/// The same schedule into the last group, preempting nothing.
const SCHEDULE_EDITED: &str = r#"
struct First;

impl Schedule for First {
    fn pick(&mut self, queue: &Queue, _budget: &Budget) -> Vec<Batch> {
        let Some(group) = queue.groups().last() else {
            return Vec::new();
        };
        let mut batch = Batch::new(group);
        for request in queue.waiting().take(8) {
            batch.push(request, request.pending().min(512));
        }
        vec![batch]
    }

    fn preempt(&mut self, _queue: &Queue, _shortage: &Shortage) -> Vec<Victim> {
        Vec::new()
    }

    fn reject(&mut self, _queue: &Queue) -> Vec<RequestId> {
        Vec::new()
    }
}
"#;

/// The crate's operator and imports, which no case edits.
const PRELUDE: &str = r#"
use uniserve::Result;
use uniserve::compute::Arg;
use uniserve::kernel::{Kernel, Op};
use uniserve::register;
use uniserve::request::RequestId;
use uniserve::schedule::{Batch, Budget, Queue, Schedule, Shortage, Victim};
use uniserve::tensor::Tensor;

struct Twice;

struct TwiceArgs<'a> {
    x: &'a Tensor,
    out: &'a mut Tensor,
}

impl Op for Twice {
    const NAME: &'static str = "twice";
    type Args<'a> = TwiceArgs<'a>;

    fn arguments<'a>(arguments: &'a mut TwiceArgs<'_>) -> Vec<Arg<'a>> {
        vec![Arg::Read(arguments.x), Arg::Write(arguments.out)]
    }

    fn from_arguments<'a>(arguments: Vec<Arg<'a>>) -> Result<TwiceArgs<'a>> {
        let [x, out] = uniserve::kernel::listed(Self::NAME, arguments)?;
        Ok(TwiceArgs {
            x: x.read()?,
            out: out.write()?,
        })
    }
}
"#;

/// The repository's root.
fn tree() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../..")
}

/// The module of a crate named `name` whose `main` is `main` over `items` (beside
/// [`PRELUDE`]), built as the base builds a deployment's root crate ([`Module::build`]). Each
/// case writes its crate in a directory of its own, so the builds of one case are incremental;
/// clearing only this crate's Cargo fingerprint avoids stale mtime hits on filesystems with
/// 1-second timestamp granularity while keeping `uniserve` cached.
fn build(name: &str, items: &[&str], main: &str) -> Module {
    let directory = PathBuf::from(env!("CARGO_TARGET_TMPDIR"))
        .join("slice")
        .join(name);
    std::fs::create_dir_all(directory.join("src")).expect("the crate's directory");
    let sdk = tree().join("sdk/uniserve");
    let manifest = format!(
        "[package]\nname = \"{name}\"\nversion = \"0.1.0\"\nedition = \"2024\"\npublish = false\n\n\
         [dependencies]\nuniserve = {{ path = {sdk:?} }}\n\n[workspace]\n"
    );
    std::fs::write(directory.join("Cargo.toml"), manifest).expect("the manifest");
    std::fs::copy(tree().join("Cargo.lock"), directory.join("Cargo.lock")).expect("the lockfile");
    let source = format!("{PRELUDE}{}\nfn main() {{\n{main}\n}}\n", items.concat());
    std::fs::write(directory.join("src/main.rs"), source).expect("the source");

    let target = PathBuf::from(env!("CARGO_TARGET_TMPDIR")).join("slice-target");
    for root in [target.clone(), target.join("slice")] {
        let fp = root.join("wasm32-unknown-unknown/release/.fingerprint");
        if let Ok(entries) = std::fs::read_dir(&fp) {
            let prefix = format!("{name}-");
            for entry in entries.flatten() {
                if entry.file_name().to_string_lossy().starts_with(&prefix) {
                    let _ = std::fs::remove_dir_all(entry.path());
                }
            }
        }
    }
    let cache = PathBuf::from(env!("CARGO_TARGET_TMPDIR")).join("slice-packages");
    Module::build(&directory, &target, &cache).expect("the crate builds")
}

const BOTH: &str = "    register::kernel::<Twice>(\"\", Copying);\n    register::schedule(First);";

/// An edit of the schedule, in the crate that registers the kernel, changes the module and
/// keeps its slice; an edit of the kernel changes the slice.
#[test]
fn an_edit_of_host_code_alone_keeps_the_device_slice() {
    let served = build("slice-both", &[KERNEL, SCHEDULE], BOTH);
    let host = build("slice-both", &[KERNEL, SCHEDULE_EDITED], BOTH);
    let device = build("slice-both", &[KERNEL_EDITED, SCHEDULE], BOTH);

    assert!(
        !served.same_bytes(&host),
        "the schedule's edit changes the module"
    );
    assert!(served.slice().is_some_and(|slice| !slice.is_empty()));
    assert_eq!(served.slice(), host.slice());
    assert_ne!(served.slice(), device.slice());
}

/// A module that registers host-side implementations alone computes nothing on the devices: its
/// slice is the empty one, whatever its host code is.
#[test]
fn a_module_of_host_registrations_alone_has_the_empty_slice() {
    let main = "    register::schedule(First);";
    let served = build("slice-host", &[KERNEL, SCHEDULE], main);
    let edited = build("slice-host", &[KERNEL, SCHEDULE_EDITED], main);

    assert_eq!(served.slice(), Some(""));
    assert_eq!(edited.slice(), Some(""));
}
