//! A [`Kv`] built alone, over the session of `scheduler::tests::bench`: group A's blocks of
//! class `KV` lie in the region numbered 4, group B's in region 5, the product class in region 6
//! and the slot rows in region 7.

mod cache;
mod tables;
mod tables_extra;

use super::Kv;
use super::cache::LOW_WATERMARK;
use super::running::{
    ahead, count_asked, draft_order, draft_tokens, fit_chunk, holds_blocks_for, settled,
};
use super::tables::{commit, kept_for, restored, run, state_position};
use crate::scheduler::WorkerGroup;
use crate::scheduler::tests::session;

/// The KV decisions of the bench's session and its groups, with records of `record` bytes.
pub(crate) fn kv(record: usize) -> (Kv, Vec<WorkerGroup>) {
    let (layout, opened, groups) = session();
    let registers = &opened.registers[0];
    let kv = Kv::new(&layout, &opened, registers, record, &groups, 0).unwrap();
    (kv, groups)
}
