//! Built-in sequence kernels.

mod block_copy;
mod commit;
mod copy_block;
mod copy_strided;
mod index;
mod kv;
mod position;
pub mod range_marker;
mod recurrent;
mod rope;
mod rows;
mod transpose;
mod vsa;

use ops::Registry;

pub(crate) fn register(registry: &mut Registry) {
    block_copy::register(registry);
    commit::register(registry);
    copy_block::register(registry);
    copy_strided::register(registry);
    index::register(registry);
    kv::register(registry);
    position::register(registry);
    recurrent::register(registry);
    rope::register(registry);
    rows::register(registry);
    transpose::register(registry);
    vsa::register(registry);
}
