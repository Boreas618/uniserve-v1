//! Process topology: rank loading, device memory binding, graph bucket shapes, meta-device
//! placement description, and epoch startup ([`start::Engine`]).

pub(crate) mod binding;
pub(crate) mod describe;
pub(crate) mod ranks;
pub(in crate::process) mod shapes;
pub(crate) mod start;
