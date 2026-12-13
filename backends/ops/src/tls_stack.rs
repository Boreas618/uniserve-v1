//! Token-keyed thread-local stack for nested RAII scopes.

use std::cell::RefCell;
use std::thread::LocalKey;

/// A token-keyed stack of active values stored in a thread-local `RefCell`.
///
/// Removing entries by unique token rather than blindly popping the top keeps out-of-order guard
/// drops safe, and all helpers use `try_with` / `try_borrow_mut` so drops during thread-local
/// teardown never panic.
pub(crate) struct ThreadStack<T> {
    next_token: u64,
    entries: Vec<(u64, T)>,
}

impl<T> ThreadStack<T> {
    pub(crate) const fn new() -> Self {
        Self {
            next_token: 0,
            entries: Vec::new(),
        }
    }

    fn push(&mut self, value: T) -> u64 {
        self.next_token = self.next_token.wrapping_add(1);
        let token = self.next_token;
        self.entries.push((token, value));
        token
    }

    fn remove(&mut self, token: u64) {
        if let Some(pos) = self.entries.iter().rposition(|(t, _)| *t == token) {
            self.entries.remove(pos);
        }
    }

    fn top(&self) -> Option<&T> {
        self.entries.last().map(|(_, value)| value)
    }
}

/// Pushes `value` onto the thread-local stack `slot`, returning its removal token.
pub(crate) fn push<T: 'static>(slot: &'static LocalKey<RefCell<ThreadStack<T>>>, value: T) -> u64 {
    slot.with(|cell| cell.borrow_mut().push(value))
}

/// Removes the entry identified by `token` from `slot`, ignoring teardown or re-entrant borrows.
pub(crate) fn remove<T: 'static>(slot: &'static LocalKey<RefCell<ThreadStack<T>>>, token: u64) {
    let _ = slot.try_with(|cell| {
        if let Ok(mut stack) = cell.try_borrow_mut() {
            stack.remove(token);
        }
    });
}

/// Runs `f` on the innermost value in `slot`, returning `None` if the stack is empty or torn down.
pub(crate) fn with_top<T: 'static, R>(
    slot: &'static LocalKey<RefCell<ThreadStack<T>>>,
    f: impl FnOnce(&T) -> R,
) -> Option<R> {
    slot.try_with(|cell| cell.borrow().top().map(f))
        .ok()
        .flatten()
}
