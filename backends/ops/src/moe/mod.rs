//! The expert-parallel exchange of a sparse layer's routes ([`exchange`]), and the expert load
//! a router counts into execution's statistics ([`load`]).
//!
//! The routed computation itself (the router, the sort of routes into expert tiles, the expert
//! products and the combine of each token's routes) is a kernel package's (`layers::ops::moe`);
//! the base owns the communication between the ranks of an expert group.

pub mod exchange;
pub mod load {
    pub use crate::base::ExpertLoad;
    pub use crate::context::layer_load;
}

pub use exchange::{ExchangeArgs, ExchangeTransport};
pub use load::{ExpertLoad, layer_load};
