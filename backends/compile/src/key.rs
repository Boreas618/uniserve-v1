//! The key a compiled module is stored under: the digest of everything that determines its bytes.
//!
//! A module is a function of its source's files, the module and kernel the toolchain enters them
//! by, the constants, the toolchain's identity and the GPU it runs on, so the key digests exactly
//! those and nothing else. Two hosts with the same toolchain and GPU model compute the same key
//! for the same call, so one host's module is another's cache hit, and a change of any input is
//! another key: a cache never serves a module built from other inputs.

use std::fmt;

use serde::Serialize;
use sha2::{Digest, Sha256};

use crate::source::{File, Kind, Source, Value};
use crate::{Error, Result};

/// The digest a compiled module is stored under, in lowercase hexadecimal.
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct Key(String);

/// What a module is compiled for beside its source and constants: the toolchain's identity and the
/// GPU.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct Build {
    /// The compile environment's identity: the digest of its toolchain description
    /// ([`crate::Toolchain::identity`]), which names every compiler version, the compile driver
    /// and the libraries a source imports.
    pub toolchain: String,
    /// The target the module is compiled for, such as `sm_100a`.
    pub target: String,
    /// The device's model as its driver names it, such as `NVIDIA GB200`.
    pub device: String,
}

/// The canonical record a key digests: every input in a fixed order.
#[derive(Serialize)]
struct Inputs<'a> {
    kind: &'static str,
    module: &'a str,
    kernel: Option<&'a str>,
    /// Each file's path and the digest of its text, by path.
    files: Vec<(&'a str, String)>,
    /// The constants by name.
    constants: Vec<(&'a str, &'a Value)>,
    toolchain: &'a str,
    target: &'a str,
    device: &'a str,
}

impl Key {
    /// The key of `source` compiled with `constants` for `build`.
    ///
    /// # Errors
    ///
    /// [`Error::Constants`] when two constants share a name: a compilation binds a name once.
    pub fn new<S: AsRef<str>, F: AsRef<[File<S>]>>(
        source: &Source<S, F>,
        constants: &[(S, Value)],
        build: &Build,
    ) -> Result<Self> {
        let files: Vec<(&str, String)> = source
            .files()
            .iter()
            .map(|file| (file.path.as_ref(), digest(file.text.as_ref().as_bytes())))
            .collect();
        let entry = (source.kind(), source.module(), source.kernel());
        Self::of(entry, &files, constants, build)
    }

    /// The key of the source of kind, module and kernel `entry` whose files are stated by their
    /// paths in the workspace and their digests ([`digest`]), compiled with `constants` for
    /// `build`: what [`Key::new`] computes of the files' texts, for a caller that holds the
    /// digests of files it names (a package's kernel sources) and not their texts.
    ///
    /// # Errors
    ///
    /// [`Error::Constants`] when two constants share a name: a compilation binds a name once.
    pub fn of<S: AsRef<str>>(
        (kind, module, kernel): (Kind, &str, Option<&str>),
        files: &[(&str, String)],
        constants: &[(S, Value)],
        build: &Build,
    ) -> Result<Self> {
        let mut files: Vec<(&str, String)> = files.to_vec();
        files.sort_unstable();

        let mut named: Vec<(&str, &Value)> = constants
            .iter()
            .map(|(name, value)| (name.as_ref(), value))
            .collect();
        named.sort_by(|left, right| left.0.cmp(right.0));
        if let Some(window) = named.windows(2).find(|pair| pair[0].0 == pair[1].0) {
            let name = match kernel {
                Some(kernel) => format!("{module}.{kernel}"),
                None => module.to_owned(),
            };
            return Err(Error::Constants(format!(
                "{name} is compiled with the constant {} twice",
                window[0].0
            )));
        }

        let inputs = Inputs {
            kind: kind.name(),
            module,
            kernel,
            files,
            constants: named,
            toolchain: &build.toolchain,
            target: &build.target,
            device: &build.device,
        };
        // Serializing plain strings, numbers and arrays cannot fail.
        #[expect(
            clippy::expect_used,
            reason = "strings, numbers and arrays always serialize"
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
    hex(&Sha256::digest(bytes))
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

    const SOURCE: Source = Source::Triton {
        files: FILES,
        module: "norm",
        kernel: "kernel",
    };

    fn build() -> Build {
        Build {
            toolchain: "t".to_owned(),
            target: "sm_100a".to_owned(),
            device: "NVIDIA GB200".to_owned(),
        }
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
                toolchain: "u".to_owned(),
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
}
