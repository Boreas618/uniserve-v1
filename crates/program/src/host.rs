//! The host trait: what the embedder responds to a program module's `uniserve.log` calls.

use scheduling::program::Level;

/// The embedder of a program: what responses `uniserve.log`, which every program may call.
///
/// The host calls it on the thread that calls the program, during the call.
pub trait Host: Send + 'static {
    /// A record the program wrote with the `log` crate; the embedder writes it to its `events`
    /// table as a `log` record of the program.
    fn log(&mut self, level: Level, text: &str);
}
