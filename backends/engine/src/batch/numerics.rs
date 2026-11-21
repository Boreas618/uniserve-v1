//! The identity of the numerics a kernel generation computes with.
//!
//! The bytes a forward writes into a request's contexts follow from three things beside the
//! request's tokens: the weights (the page identity, `crate::memory::pool::host::page_identities`),
//! the layout of a page (the same), and the code that computes them. [`Numerics`] names the code:
//! the device-side code of every package the generation's model computes with (each module's
//! device slice, `registry::Module::slice`, which leaves out the host code of schedules,
//! handlers and controllers), the kernel sources those packages name (data a module reads by
//! path and never holds, `proto::config::Package::kernels`), and the toolchain and device the
//! kernels are compiled for (`compile::Build`). A shared block's key is rooted at its cache
//! group's page seed bound to these numerics ([`Numerics::key`]), so a block written by one
//! generation's kernels is never found by a request another generation computes, while two
//! epochs (or two restarts) of the same packages, sources and toolchain key their blocks alike.

use compile::Build;
use proto::config::Kernels;
use storage::Key;
use storage::key::{Digest, keyed_by_writer};

/// What one package of a generation computes with on the devices: the digest of its module's
/// device slice and its kernel sources, each file's digest by package and path.
pub type Computed<'a> = (&'a str, &'a Kernels);

/// The identity of the numerics a kernel generation computes with (module documentation): the
/// digest of what decides the bytes its forwards write into a context besides the weights and
/// the tokens.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct Numerics(pub Key);

impl Numerics {
    /// The numerics of kernels compiled by `build` for the packages `builtins`, the built-in
    /// packages', and `deployment`, the deployment's root package's (`None` for a deployment
    /// that computes with the built-in packages alone).
    pub fn of(build: &Build, builtins: Computed<'_>, deployment: Option<Computed<'_>>) -> Self {
        let mut digest = Digest::new(b"evoserve-numerics");
        digest.text(&build.toolchain);
        digest.text(&build.target);
        digest.text(&build.device);

        for package in [Some(builtins), deployment] {
            let Some((slice, kernels)) = package else {
                digest.number(0);
                continue;
            };
            digest.number(1);
            digest.text(slice);

            // Every kernel source by package and path, in their sorted order: the same sources
            // digest alike however the revision listed them.
            digest.number(kernels.len() as u64);
            for (name, files) in kernels {
                digest.text(name);
                digest.number(files.len() as u64);
                for (path, file) in files {
                    digest.text(path);
                    digest.text(file);
                }
            }
        }

        Self(digest.key())
    }

    /// What a trial of `next` beside `kept` computes with: during a generation's trial a batch
    /// replays the trial's graphs for the buckets that switched and the kept generation's for
    /// the others (`crate::process::generation::Switching`), so what it writes follows from
    /// either generation's kernels. The trial's numerics are neither generation's, so nothing a
    /// trial writes is found once it commits or rolls back. `kept` itself when the two compute
    /// alike.
    #[must_use]
    pub fn trial(kept: Self, next: Self) -> Self {
        if kept == next {
            return kept;
        }

        let mut digest = Digest::new(b"evoserve-numerics-trial");
        digest.bytes(&kept.0.0);
        digest.bytes(&next.0.0);
        Self(digest.key())
    }

    /// `content`, the key of what a block holds (a cache group's page seed, an encoder output's
    /// content), bound to these numerics: the key a block these numerics computed is found by.
    pub fn key(&self, content: &Key) -> Key {
        keyed_by_writer(content, &self.0.0)
    }
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeMap;

    use super::*;

    fn build(toolchain: &str) -> Build {
        Build {
            toolchain: toolchain.to_owned(),
            target: "sm_100a".to_owned(),
            device: "NVIDIA GB200".to_owned(),
        }
    }

    fn sources(file: &str, digest: &str) -> Kernels {
        let files = BTreeMap::from([(file.to_owned(), digest.to_owned())]);
        BTreeMap::from([("qwen36".to_owned(), files)])
    }

    #[test]
    fn numerics_follow_the_device_code_the_kernel_sources_and_the_toolchain() {
        let kernels = sources("mtp_step.cu", "aa");
        let serving = Numerics::of(&build("t1"), ("slice", &kernels), None);

        // The same code, sources and toolchain: a restart computes alike.
        assert_eq!(
            Numerics::of(&build("t1"), ("slice", &sources("mtp_step.cu", "aa")), None),
            serving
        );

        // Another device slice, another kernel source, another toolchain or a deployment
        // package beside the built-in ones each compute otherwise.
        let others = [
            Numerics::of(&build("t1"), ("other", &kernels), None),
            Numerics::of(&build("t1"), ("slice", &sources("mtp_step.cu", "bb")), None),
            Numerics::of(&build("t2"), ("slice", &kernels), None),
            Numerics::of(
                &build("t1"),
                ("slice", &kernels),
                Some(("", &Kernels::new())),
            ),
        ];
        for other in others {
            assert_ne!(other, serving);
        }
    }

    #[test]
    fn a_trial_computes_with_neither_generation_s_numerics() {
        let kept = Numerics::of(&build("t1"), ("kept", &Kernels::new()), None);
        let next = Numerics::of(&build("t1"), ("next", &Kernels::new()), None);

        let trial = Numerics::trial(kept, next);
        assert_ne!(trial, kept);
        assert_ne!(trial, next);
        assert_eq!(Numerics::trial(kept, kept), kept);

        let seed = Key([7; 32]);
        assert_ne!(trial.key(&seed), kept.key(&seed));
        assert_ne!(trial.key(&seed), next.key(&seed));
    }
}
