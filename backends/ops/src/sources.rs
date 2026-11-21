//! The kernel sources a generation compiles from.
//!
//! A package's kernel sources are the files of its `kernels` directory: data of the package that
//! the base reads and compiles, never code of its module. A kernel's `launch` names each file of
//! its source by its package and its path there (`evoserve::kernel_file!`), and the base computes
//! the module's key from the digests of the files named ([`compile::Key::of`]), so no source text
//! crosses into a module or out of it, and nothing is hashed per launch. A generation holds the
//! sources it compiles from ([`crate::Generation::with_sources`]): a generation of other sources
//! computes other keys for exactly the calls whose sources name a changed file, with every module,
//! every launch table and every other key the same ([`crate::Generation::replaced`]).

use std::collections::{BTreeMap, BTreeSet};
use std::sync::Arc;

use crate::{Error, Result};

/// One file of a package's kernel sources: the digest its package's revision records
/// ([`compile::digest`]) and its text, which a compile job writes into its workspace.
#[derive(Clone, Debug)]
pub struct Text {
    pub digest: String,
    pub text: Arc<str>,
}

/// The kernel sources of the packages a generation's modules are built from: each package's
/// files by their path in its `kernels` directory.
#[derive(Clone, Debug, Default)]
pub struct Sources {
    packages: BTreeMap<String, BTreeMap<String, Text>>,
}

impl Sources {
    /// The sources `packages` state, each package's files by path to their digest, with the
    /// text of each read by `read` from its digest, or taken from `kept`, sources a generation
    /// already holds, for a file of the same digest there.
    ///
    /// # Errors
    ///
    /// [`Error::Compile`] when `read` fails, or reads bytes of another digest or bytes that are
    /// no UTF-8 text.
    pub fn read(
        packages: &BTreeMap<String, BTreeMap<String, String>>,
        kept: Option<&Self>,
        read: impl Fn(&str) -> std::io::Result<Vec<u8>>,
    ) -> Result<Self> {
        let mut sources = Self::default();
        for (package, files) in packages {
            let mut texts = BTreeMap::new();
            for (file, digest) in files {
                let held = kept
                    .and_then(|kept| kept.packages.get(package))
                    .and_then(|kept| kept.get(file))
                    .filter(|held| held.digest == *digest);
                let text = match held {
                    Some(held) => held.clone(),
                    None => {
                        let bytes = read(digest).map_err(|error| {
                            Error::Compile(format!(
                                "reading the kernel source {package}/{file} ({digest}): {error}"
                            ))
                        })?;
                        Text::of(&bytes, digest).map_err(|reason| {
                            Error::Compile(format!("the kernel source {package}/{file}: {reason}"))
                        })?
                    }
                };
                texts.insert(file.clone(), text);
            }
            sources.packages.insert(package.clone(), texts);
        }
        Ok(sources)
    }

    /// The sources of `files`, each `(package, path in its kernels directory, text)`.
    pub fn of<'a>(files: impl IntoIterator<Item = (&'a str, &'a str, &'a str)>) -> Self {
        let mut sources = Self::default();
        for (package, file, text) in files {
            sources.packages.entry(package.to_owned()).or_default().insert(
                file.to_owned(),
                Text {
                    digest: compile::digest(text.as_bytes()),
                    text: Arc::from(text),
                },
            );
        }
        sources
    }

    /// The file `file` of `package`'s kernel sources.
    ///
    /// # Errors
    ///
    /// [`Error::Compile`] when the sources hold no such file: a kernel names a file its package
    /// does not hold in its `kernels` directory.
    pub fn file(&self, package: &str, file: &str) -> Result<&Text> {
        let Some(files) = self.packages.get(package) else {
            let held: Vec<&str> = self.packages.keys().map(String::as_str).collect();
            return Err(Error::Compile(format!(
                "a kernel names {file} of package {package}, whose kernel sources these sources \
                 do not hold (they hold those of {held:?})"
            )));
        };
        files.get(file).ok_or_else(|| {
            Error::Compile(format!(
                "a kernel names {file} of package {package}, which is none of the {} files of \
                 the package's kernels directory these sources hold",
                files.len()
            ))
        })
    }

    /// Every file of these sources, as `(package, path in its kernels directory, file)`, by
    /// package and path.
    pub fn files(&self) -> impl Iterator<Item = (&str, &str, &Text)> {
        self.packages.iter().flat_map(|(package, files)| {
            files
                .iter()
                .map(move |(file, text)| (package.as_str(), file.as_str(), text))
        })
    }

    /// The files whose digest differs between these sources and `other`, or that only one of
    /// them holds, as `(package, path)`.
    pub fn changed(&self, other: &Self) -> BTreeSet<(String, String)> {
        let digests = |sources: &Self| -> BTreeMap<(String, String), String> {
            sources
                .packages
                .iter()
                .flat_map(|(package, files)| {
                    files.iter().map(|(file, text)| {
                        ((package.clone(), file.clone()), text.digest.clone())
                    })
                })
                .collect()
        };
        let (mine, theirs) = (digests(self), digests(other));
        mine.keys()
            .chain(theirs.keys())
            .filter(|name| mine.get(*name) != theirs.get(*name))
            .cloned()
            .collect()
    }
}

impl Text {
    /// The text of `bytes`, which are of `digest`.
    fn of(bytes: &[u8], digest: &str) -> std::result::Result<Self, String> {
        let read = compile::digest(bytes);
        if read != digest {
            return Err(format!("its bytes are of digest {read}, not {digest}"));
        }
        let text = std::str::from_utf8(bytes).map_err(|error| format!("not UTF-8: {error}"))?;
        Ok(Self {
            digest: digest.to_owned(),
            text: Arc::from(text),
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Sources read by digest keep the texts of the files a generation holds at the same digest
    /// and read the others, and a read of bytes of another digest is refused.
    #[test]
    fn sources_read_each_file_by_its_digest() {
        let kept = Sources::of([("kernels", "a.py", "one"), ("kernels", "b.cu", "two")]);
        let three = compile::digest(b"three");
        let stated = BTreeMap::from([(
            "kernels".to_owned(),
            BTreeMap::from([
                ("a.py".to_owned(), compile::digest(b"one")),
                ("b.cu".to_owned(), three.clone()),
            ]),
        )]);

        let read = Sources::read(&stated, Some(&kept), |digest| {
            assert_eq!(digest, three, "only the changed file is read");
            Ok(b"three".to_vec())
        })
        .unwrap();
        assert_eq!(&*read.file("kernels", "b.cu").unwrap().text, "three");
        assert_eq!(
            read.changed(&kept),
            BTreeSet::from([("kernels".to_owned(), "b.cu".to_owned())])
        );

        let refused = Sources::read(&stated, None, |_| Ok(b"other".to_vec()));
        assert!(refused.is_err());
        assert!(read.file("kernels", "c.py").is_err());
    }
}
