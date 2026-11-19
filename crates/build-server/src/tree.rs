//! A UniServe source tree, as a Build Server started with `--source` reads it.
//!
//! The tree holds two things a Build Server serves a deployment with:
//!
//! - the serving packages of the tree's release ([`packages`]): every program
//!   of the release (`crates/scheduling/policies/<name>`) and the processing
//!   program (`crates/processing/program`). The upstream server installs them
//!   when it starts ([`crate::server::BuildServer::install_tree`]), so a
//!   deployment selects from the tree it was started with;
//! - the workspace whose snapshot holds the program SDK a policy package's
//!   own program crates are built against
//!   ([`crate::server::BuildServer::install_program`]).

use std::path::{Path, PathBuf};

use crate::Manifest;
use crate::Result;

/// The release's programs: one package directory per program, which a policy
/// package names as `uniserve:<name>`.
const PROGRAM_TREE: &str = "crates/scheduling/policies";

/// The processing program: the request side of the tree's model families.
const PROCESSING_PACKAGE: &str = "crates/processing/program";

/// The serving packages of the tree at `source`, in a stable order: the
/// programs by name, then the processing program.
///
/// # Errors
///
/// Fails when the program tree cannot be read.
pub fn packages(source: &Path) -> Result<Vec<PathBuf>> {
    let mut packages = Vec::new();
    for program in std::fs::read_dir(source.join(PROGRAM_TREE))? {
        let program = program?.path();
        if program.join(Manifest::FILE).is_file() {
            packages.push(program);
        }
    }
    packages.sort();
    packages.push(source.join(PROCESSING_PACKAGE));
    Ok(packages)
}
