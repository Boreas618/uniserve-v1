//! KVGuard's defects (arXiv:2611.06138, Table 1) that the rules make unwritable against an
//! interface of the core.
//!
//! Each item is one defect, named by KVGuard's identifier; its doctests are the defect, which
//! does not compile, and the same code without the defect, which compiles and runs.

/// B3: the scheduler moved a request's write position back into the prefix it shares with
/// another request, so the next step overwrote the shared, read-only blocks.
///
/// The context machine holds every request's positions and lends them to the rest of the base
/// as a share: a scheduler reads a request's committed position through `&` and cannot move it
/// (E0594). The serving path does not take its positions from this machine yet, so the
/// defect's outcome on the serving path waits for it.
///
/// ```compile_fail,E0594
/// use hlse_core::Machine;
/// use hlse_core::contexts::{ContextDecl, Contexts, Input, Kind, NewRequest};
/// use hlse_core::key::Key;
///
/// let declarations = vec![ContextDecl::new("kv", Kind::Append, 0, false)];
/// let mut machine = Contexts::new(2, 16, 4, 2, declarations, 1, Key([1; 32]));
/// machine.take(Input::AddRequest(NewRequest { home: 0, prompt: vec![1, 2, 3, 4], inputs: Vec::new(), salt: Vec::new(), skip_reading_prefix_cache: false, no_write: false, chain: None }));
/// machine.take(Input::Admit { request: 0 });
///
/// // The next turn starts from an optimistic frontier inside the shared prefix.
/// machine.requests()[0].n = 2;
/// ```
///
/// Without the defect: the scheduler reads the position.
///
/// ```
/// use hlse_core::Machine;
/// use hlse_core::contexts::{ContextDecl, Contexts, Input, Kind, NewRequest};
/// use hlse_core::key::Key;
///
/// let declarations = vec![ContextDecl::new("kv", Kind::Append, 0, false)];
/// let mut machine = Contexts::new(2, 16, 4, 2, declarations, 1, Key([1; 32]));
/// machine.take(Input::AddRequest(NewRequest { home: 0, prompt: vec![1, 2, 3, 4], inputs: Vec::new(), salt: Vec::new(), skip_reading_prefix_cache: false, no_write: false, chain: None }));
/// machine.take(Input::Admit { request: 0 });
///
/// assert_eq!(machine.requests()[0].n, 0);
/// ```
pub mod b03 {}
