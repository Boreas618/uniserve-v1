//! The key a compiled module is stored under: the digest of everything that determines its bytes.
//!
//! A module is a function of its source's files, the module and kernel the toolchain enters them
//! by, the constants, the toolchain's identity and the GPU it runs on, so the key digests exactly
//! those and nothing else. Two hosts with the same toolchain and GPU model compute the same key
//! for the same call, so one host's module is another's cache hit, and a change of any input is
//! another key: a cache never serves a module built from other inputs.

use std::collections::BTreeMap;
use std::fmt;

use hlse::compute::{Source, Value};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

use crate::source::{File, JsonValue, Kind};
use crate::{Error, Result};

/// The digest a compiled module is stored under, in lowercase hexadecimal.
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct Key(String);

/// The toolchain identities of a compile environment: the combined identity for the environment
/// as a whole ([`Self::all`]) plus optional per-compiler-kind identities so editing one compiler
/// driver or header set does not invalidate modules compiled by unrelated toolchains.
#[derive(Clone, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct Toolchains {
    /// Combined environment identity covering every compiler and shared library.
    pub all: String,
    /// Scoped identity for [`Kind::Triton`] compilations.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub triton: Option<String>,
    /// Scoped identity for [`Kind::CuteDsl`] compilations.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cute_dsl: Option<String>,
    /// Scoped identity for [`Kind::Nvcc`] compilations.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cuda: Option<String>,
}

impl Toolchains {
    /// One uniform identity used for every compiler kind.
    pub fn uniform(identity: impl Into<String>) -> Self {
        Self {
            all: identity.into(),
            triton: None,
            cute_dsl: None,
            cuda: None,
        }
    }

    /// The identity that keys modules of `kind`: the kind's scoped identity when present, else
    /// [`Self::all`].
    pub fn for_kind(&self, kind: Kind) -> &str {
        let scoped = match kind {
            Kind::Triton => self.triton.as_deref(),
            Kind::CuteDsl => self.cute_dsl.as_deref(),
            Kind::Nvcc => self.cuda.as_deref(),
        };
        scoped.unwrap_or(&self.all)
    }
}

/// What a module is compiled for beside its source and constants: the toolchain's identity and the
/// GPU.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct Build {
    /// The compile environment's toolchain identities ([`crate::Toolchain::identities`]): the
    /// combined identity plus optional per-compiler-kind overrides.
    pub toolchains: Toolchains,
    /// The target the module is compiled for, such as `sm_100a`.
    pub target: String,
    /// The device's model as its driver names it, such as `NVIDIA GB200`.
    pub device: String,
    /// Allowlisted compile-relevant host environment variables captured in the cache key.
    pub env: BTreeMap<String, String>,
}

impl Build {
    /// A build with one uniform toolchain identity across all compiler kinds.
    pub fn new(
        toolchain: impl Into<String>,
        target: impl Into<String>,
        device: impl Into<String>,
    ) -> Self {
        Self {
            toolchains: Toolchains::uniform(toolchain),
            target: target.into(),
            device: device.into(),
            env: crate::child::compile_env_inputs(),
        }
    }

    /// Overrides the captured allowlisted compile environment variables hashed into [`Key`].
    #[must_use]
    pub fn with_env(mut self, env: BTreeMap<String, String>) -> Self {
        self.env = env;
        self
    }
}

/// The canonical record a key digests: every input in a fixed order.
#[derive(Serialize)]
struct Inputs<'a, S: AsRef<str>> {
    kind: &'static str,
    module: &'a str,
    kernel: Option<&'a str>,
    /// Each file's path and the digest of its text, by path.
    files: Vec<(&'a str, String)>,
    /// The constants by name.
    constants: Vec<(&'a str, JsonValue<'a, S>)>,
    toolchain: &'a str,
    target: &'a str,
    device: &'a str,
    #[serde(skip_serializing_if = "BTreeMap::is_empty")]
    env: &'a BTreeMap<String, String>,
}

impl Key {
    /// The key of `source` compiled with `constants` for `build`.
    ///
    /// # Errors
    ///
    /// [`Error::Constants`] when two constants share a name: a compilation binds a name once.
    pub fn new<S: AsRef<str>, F: AsRef<[File<S>]>>(
        source: &Source<S, F>,
        constants: &[(S, Value<S>)],
        build: &Build,
    ) -> Result<Self> {
        let files: Vec<(&str, String)> = source
            .files()
            .iter()
            .map(|file| (file.path.as_ref(), digest(file.text.as_ref().as_bytes())))
            .collect();
        let entry = (Kind::of(source), source.module(), source.kernel());
        Self::of(entry, &files, constants, build)
    }

    /// The key of the source of kind, module and kernel `entry` whose files are stated by their
    /// paths in the workspace and their digests ([`digest`]), compiled with `constants` for
    /// `build`: what [`Key::new`] computes of the files' texts, for a caller that holds the
    /// digests of files it names (a package's kernel sources) and not their texts.
    ///
    /// # Errors
    ///
    /// [`Error::Constants`] when two files share a path, two constants share a name, or a float
    /// constant is non-finite (`NaN`/`±Inf`).
    pub fn of<S: AsRef<str>>(
        (kind, module, kernel): (Kind, &str, Option<&str>),
        files: &[(&str, String)],
        constants: &[(S, Value<S>)],
        build: &Build,
    ) -> Result<Self> {
        let source_name = || match kernel {
            Some(kernel) => format!("{module}.{kernel}"),
            None => module.to_owned(),
        };
        let mut files: Vec<(&str, String)> = files.to_vec();
        files.sort_unstable_by(|left, right| left.0.cmp(right.0));
        if let Some(window) = files.windows(2).find(|pair| pair[0].0 == pair[1].0) {
            return Err(Error::Constants(format!(
                "{} states the source file {} twice",
                source_name(),
                window[0].0
            )));
        }

        // Validate float finiteness and canonicalize `-0.0` to `0.0` so distinct non-finite
        // values never collide onto JSON `null` and equal floats produce identical keys.
        let mut normalized: Vec<(&str, Value<&str>)> = Vec::with_capacity(constants.len());
        for (name, value) in constants {
            let value = match value {
                Value::Float(number) if !number.is_finite() => {
                    return Err(Error::Constants(format!(
                        "{} is compiled with non-finite float constant {}={number}",
                        source_name(),
                        name.as_ref()
                    )));
                }
                Value::Float(number) if *number == 0.0 => Value::Float(0.0),
                Value::Integer(value) => Value::Integer(*value),
                Value::Float(value) => Value::Float(*value),
                Value::Bool(value) => Value::Bool(*value),
                Value::Text(text) => Value::Text(text.as_ref()),
                Value::Type { name, aligned } => Value::Type {
                    name: name.as_ref(),
                    aligned: *aligned,
                },
                Value::List(values) => Value::List(values.clone()),
            };
            normalized.push((name.as_ref(), value));
        }
        normalized.sort_by(|left, right| left.0.cmp(right.0));
        if let Some(window) = normalized.windows(2).find(|pair| pair[0].0 == pair[1].0) {
            return Err(Error::Constants(format!(
                "{} is compiled with the constant {} twice",
                source_name(),
                window[0].0
            )));
        }
        let named: Vec<(&str, JsonValue<'_, &str>)> = normalized
            .iter()
            .map(|(name, value)| (*name, JsonValue(value)))
            .collect();

        let inputs = Inputs {
            kind: kind.name(),
            module,
            kernel,
            files,
            constants: named,
            toolchain: build.toolchains.for_kind(kind),
            target: &build.target,
            device: &build.device,
            env: &build.env,
        };
        // Serializing plain strings, finite numbers and arrays cannot fail.
        #[expect(
            clippy::expect_used,
            reason = "strings, finite numbers and arrays always serialize"
        )]
        let canonical = serde_json::to_vec(&inputs).expect("a key's inputs serialize");
        Ok(Self(hex(&Sha256::digest(&canonical))))
    }

    /// A key as text records it, such as a revision's lock of the modules it used.
    ///
    /// # Errors
    ///
    /// [`Error::Constants`] when `text` is not a SHA-256 digest in lowercase hexadecimal.
    pub fn parse(text: &str) -> Result<Self> {
        let digest = text.len() == 64
            && text
                .bytes()
                .all(|byte| matches!(byte, b'0'..=b'9' | b'a'..=b'f'));
        if !digest {
            return Err(Error::Constants(format!("{text:?} is no module key")));
        }
        Ok(Self(text.to_owned()))
    }

    /// The digest in hexadecimal.
    pub fn as_str(&self) -> &str {
        &self.0
    }
}

impl fmt::Display for Key {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(&self.0)
    }
}

/// The digest a key states of a file: the lowercase hexadecimal SHA-256 of its bytes. A
/// package's kernel source is named by it wherever it is recorded, read or sent.
pub fn digest(bytes: &[u8]) -> String {
    hex(&sha256(bytes))
}

/// Raw 32-byte SHA-256 digest of `bytes`.
pub(crate) fn sha256(bytes: &[u8]) -> [u8; 32] {
    Sha256::digest(bytes).into()
}

/// Parses a 64-character lowercase hexadecimal SHA-256 digest into its 32 raw bytes.
pub(crate) fn parse_digest(text: &str) -> std::result::Result<[u8; 32], String> {
    let (pairs, remainder) = text.as_bytes().as_chunks::<2>();
    if pairs.len() != 32 || !remainder.is_empty() {
        return Err(format!("{text:?} is no digest"));
    }
    let mut digest = [0_u8; 32];
    for (byte, pair) in digest.iter_mut().zip(pairs) {
        let pair = std::str::from_utf8(pair).map_err(|_| format!("{text:?} is no digest"))?;
        *byte = u8::from_str_radix(pair, 16).map_err(|_| format!("{text:?} is no digest"))?;
    }
    Ok(digest)
}

/// `bytes` in lowercase hexadecimal.
pub(crate) fn hex(bytes: &[u8]) -> String {
    use std::fmt::Write as _;

    bytes
        .iter()
        .fold(String::with_capacity(bytes.len() * 2), |mut text, byte| {
            let _ = write!(text, "{byte:02x}");
            text
        })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::source::File;

    const FILES: &[File] = &[File {
        path: "norm.py",
        text: "@triton.jit\ndef kernel(x_ptr, BLOCK: tl.constexpr): pass\n",
    }];

    const SOURCE: Source<&'static str, &'static [File]> = Source::Triton {
        files: FILES,
        module: "norm",
        kernel: "kernel",
    };

    fn build() -> Build {
        Build::new("t", "sm_100a", "NVIDIA GB200").with_env(BTreeMap::new())
    }

    #[test]
    fn non_finite_floats_and_duplicate_files_are_refused_and_signed_zeros_match() {
        let pos_zero = Key::new(&SOURCE, &[("EPS", Value::Float(0.0))], &build()).unwrap();
        let neg_zero = Key::new(&SOURCE, &[("EPS", Value::Float(-0.0))], &build()).unwrap();
        assert_eq!(pos_zero, neg_zero);

        for bad in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
            assert!(Key::new(&SOURCE, &[("EPS", Value::Float(bad))], &build()).is_err());
        }

        let dup_files = [("norm.py", "a".repeat(64)), ("norm.py", "b".repeat(64))];
        assert!(
            Key::of::<&str>(
                (Kind::Triton, "norm", Some("kernel")),
                &dup_files,
                &[],
                &build()
            )
            .is_err()
        );
    }

    #[test]
    fn the_key_does_not_depend_on_the_order_constants_are_stated_in() {
        let one = Key::new(
            &SOURCE,
            &[("x_ptr", Value::of("*bf16")), ("BLOCK", 128_i64.into())],
            &build(),
        )
        .unwrap();
        let other = Key::new(
            &SOURCE,
            &[("BLOCK", 128_i64.into()), ("x_ptr", Value::of("*bf16"))],
            &build(),
        )
        .unwrap();
        assert_eq!(one, other);
    }

    #[test]
    fn every_input_is_part_of_the_key() {
        let constants = [("x_ptr", Value::of("*bf16")), ("BLOCK", 128_i64.into())];
        let base = Key::new(&SOURCE, &constants, &build()).unwrap();

        let other_constant = Key::new(
            &SOURCE,
            &[("x_ptr", Value::of("*bf16")), ("BLOCK", 256_i64.into())],
            &build(),
        )
        .unwrap();
        let other_device = Key::new(
            &SOURCE,
            &constants,
            &Build {
                device: "NVIDIA H100".to_owned(),
                ..build()
            },
        )
        .unwrap();
        let other_toolchain = Key::new(
            &SOURCE,
            &constants,
            &Build {
                toolchains: Toolchains::uniform("u"),
                ..build()
            },
        )
        .unwrap();
        const OTHER_FILES: &[File] = &[File {
            path: "norm.py",
            text: "@triton.jit\ndef kernel(x_ptr, BLOCK: tl.constexpr): return\n",
        }];
        let other_text = Key::new(
            &Source::Triton {
                files: OTHER_FILES,
                module: "norm",
                kernel: "kernel",
            },
            &constants,
            &build(),
        )
        .unwrap();

        for other in [other_constant, other_device, other_toolchain, other_text] {
            assert_ne!(base, other);
        }
        assert_eq!(Key::parse(base.as_str()).unwrap(), base);
    }

    #[test]
    fn owned_and_static_sources_produce_identical_keys() {
        let static_constants = [("x_ptr", Value::of("*bf16")), ("BLOCK", 128_i64.into())];
        let static_key = Key::new(&SOURCE, &static_constants, &build()).unwrap();

        let owned_source: Source<String, Vec<File<String>>> = Source::Triton {
            files: vec![File {
                path: FILES[0].path.to_owned(),
                text: FILES[0].text.to_owned(),
            }],
            module: "norm".to_owned(),
            kernel: "kernel".to_owned(),
        };
        let owned_constants = vec![
            ("BLOCK".to_owned(), 128_i64.into()),
            ("x_ptr".to_owned(), Value::of("*bf16")),
        ];
        let owned_key = Key::new(&owned_source, &owned_constants, &build()).unwrap();
        assert_eq!(static_key, owned_key);
    }

    #[test]
    fn a_constant_named_twice_is_refused() {
        let refused = Key::new(
            &SOURCE,
            &[("BLOCK", 128_i64.into()), ("BLOCK", 256_i64.into())],
            &build(),
        );
        assert!(matches!(refused, Err(Error::Constants(_))));
    }

    #[test]
    fn scoped_toolchains_isolate_unrelated_compiler_kinds() {
        const CUDA_FILES: &[File] = &[File {
            path: "build.py",
            text: "def compile(req): pass\n",
        }];
        const CUDA_SOURCE: Source<&'static str, &'static [File]> = Source::Cuda {
            files: CUDA_FILES,
            module: "build",
        };
        let first = Build {
            toolchains: Toolchains {
                all: "all-1".to_owned(),
                triton: Some("triton-same".to_owned()),
                cute_dsl: Some("cute-1".to_owned()),
                cuda: Some("cuda-1".to_owned()),
            },
            target: "sm_100a".to_owned(),
            device: "NVIDIA GB200".to_owned(),
            env: BTreeMap::new(),
        };
        let second = Build {
            toolchains: Toolchains {
                all: "all-2".to_owned(),
                triton: Some("triton-same".to_owned()),
                cute_dsl: Some("cute-2".to_owned()),
                cuda: Some("cuda-2".to_owned()),
            },
            target: "sm_100a".to_owned(),
            device: "NVIDIA GB200".to_owned(),
            env: BTreeMap::new(),
        };

        assert_eq!(
            Key::new(&SOURCE, &[], &first).unwrap(),
            Key::new(&SOURCE, &[], &second).unwrap(),
            "Triton key must stay unchanged when only CUDA/CuTe DSL identities change"
        );
        assert_ne!(
            Key::new(&CUDA_SOURCE, &[], &first).unwrap(),
            Key::new(&CUDA_SOURCE, &[], &second).unwrap(),
            "CUDA key must change when CUDA toolchain identity changes"
        );
    }

    #[test]
    fn canonical_cache_keys_remain_bit_for_bit_stable_across_all_variants() {
        let triton_key = Key::new(
            &SOURCE,
            &[
                ("ZERO", Value::Float(-0.0)),
                ("SECTIONS", Value::List(vec![16, 32, 64])),
                ("RAW", Value::of("i32")),
                ("FLAG", Value::Bool(true)),
                ("EPS", Value::Float(0.25)),
                ("DTYPE", Value::from("bf16")),
                ("BLOCK", Value::from(128_i64)),
                ("ALIGNED", Value::aligned("*bf16")),
            ],
            &build(),
        )
        .unwrap();
        assert_eq!(
            triton_key.as_str(),
            "207f62666affcc364387c9ba3ba4c60bab0290dc75c0765cec60511cb553bee7"
        );

        const CUTE_FILES: &[File] = &[File {
            path: "spec_mod.py",
            text: "def spec(req): pass\n",
        }];
        const CUTE_SOURCE: Source<&'static str, &'static [File]> = Source::CuteDsl {
            files: CUTE_FILES,
            module: "spec_mod",
        };
        let cute_key = Key::new(
            &CUTE_SOURCE,
            &[("TILE", Value::from(64_i64)), ("DTYPE", Value::from("fp8"))],
            &build(),
        )
        .unwrap();
        assert_eq!(
            cute_key.as_str(),
            "a299c7a42991baa3c49bfa0cfb911b759ead7e91075bc18f5270433e25a4a650"
        );

        const CUDA_FILES: &[File] = &[
            File {
                path: "kernel.cu",
                text: "__global__ void k() {}\n",
            },
            File {
                path: "build.py",
                text: "def compile(req): pass\n",
            },
        ];
        const CUDA_SOURCE: Source<&'static str, &'static [File]> = Source::Cuda {
            files: CUDA_FILES,
            module: "build",
        };
        let cuda_key = Key::new(
            &CUDA_SOURCE,
            &[("function", Value::from("stamp"))],
            &build(),
        )
        .unwrap();
        assert_eq!(
            cuda_key.as_str(),
            "d1b2cdfe3a84bb7495b8fd28bf9ffea515a2863a8aec59995fbbcc1eff2e3f9d"
        );
    }

    #[test]
    fn allowlisted_compile_env_values_enter_cache_key() {
        let base = Key::new(&SOURCE, &[], &build()).unwrap();
        let with_tz_utc = Key::new(
            &SOURCE,
            &[],
            &build().with_env(BTreeMap::from([("TZ".to_owned(), "UTC".to_owned())])),
        )
        .unwrap();
        let with_tz_pst = Key::new(
            &SOURCE,
            &[],
            &build().with_env(BTreeMap::from([("TZ".to_owned(), "PST8PDT".to_owned())])),
        )
        .unwrap();
        assert_ne!(base, with_tz_utc);
        assert_ne!(with_tz_utc, with_tz_pst);
    }
}
