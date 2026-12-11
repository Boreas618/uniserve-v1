//! WebAssembly registration for the built-in cell slab allocator ([`hlse::allocator::slab::Slabs`]).

pub use hlse::allocator::slab::*;

/// Registers the allocator, keeping a recurrent state's copy every `interval` positions.
pub fn register(interval: u32) {
    hlse::register::policy::allocator(Slabs::new(interval));
}

#[cfg(test)]
mod tests;
