//! What a rank reports of its arena: the segments its region's memory is made of, and where each
//! unit's bytes lie for copies between processes.

use serde::{Deserialize, Serialize};

pub(crate) use crate::memory::exclusive::CacheSegment;

/// The exact segments a rank's arena is made of, and how many of the leading ones exist: a
/// relaunched rank of the same epoch, or a standby rank group's, lays its arena out alike and
/// takes them.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub(crate) struct CacheTable {
    pub segments: Vec<CacheSegment>,
    /// The segments `[0, held)` that exist; the others were given back.
    pub held: u32,
}
