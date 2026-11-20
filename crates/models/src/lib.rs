//! The model families the engine executable registers: each family's value, its request side
//! and the model execution loads for it ([`nn::family::Family`]).
//!
//! - [`qwen3`]: the Qwen text families' registrations, whose causal language models are the
//!   base's built-in model packages.
//!
//! MiniMax-H3 and FastH3 are the package `packages/minimax-h3`, whose family the engine makes of
//! the deployment's module.
//!
//! The development feature `fixtures` adds the module `fixtures`, the paths of the tiny
//! checkpoints this crate holds, for the tests of the crates that serve them.

#[cfg(feature = "fixtures")]
pub mod fixtures;
pub mod qwen3;

/// Every model family this library holds, the one registration of them: the engine executable
/// loads checkpoints through these (`nn::family::Registry`), and each family carries the request
/// processing side the daemon serves of it ([`nn::family::Family::request`]). A family is added
/// with its module here and its entry in this list.
pub const FAMILIES: &[nn::family::Family] = &[
    qwen3::family::FAMILY,
    qwen3::family::HYBRID_FAMILY,
    qwen3::family::QWEN4_EXP_FAMILY,
];

#[cfg(test)]
mod tests {
    /// The families the library registers claim distinct classes, so the registry the engine
    /// executable starts from accepts them and resolves each family's own class to it.
    #[test]
    fn the_registered_families_form_one_registry() {
        let registry = nn::family::Registry::new(super::FAMILIES.iter().copied())
            .expect("no two registered families claim one class");
        for family in super::FAMILIES {
            for class in family.request.classes {
                let resolved = registry
                    .by_class(class)
                    .expect("a registered class resolves");
                assert_eq!(resolved.id(), family.id(), "{class}");
            }
        }
    }
}
