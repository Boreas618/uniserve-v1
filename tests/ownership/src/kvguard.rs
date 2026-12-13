//! KV-cache ownership violations that `hlse_core`'s types make unwritable.
//!
//! Each module is named for the violation it prevents; its doctests show the invalid code
//! failing to compile alongside valid code that compiles and runs.

/// Moving a request's write position back into a shared read-only prefix.
///
/// The context machine holds every request's positions and lends them as shared references: a
/// caller reads a request's committed position through `&` and cannot mutate it (E0594).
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
pub mod shared_prefix_write_position_immutable {}
