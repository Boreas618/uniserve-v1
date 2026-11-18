//! The switch of registries at a step boundary.

/// What a key is bound to over an update: the side that serves, the side prepared beside it,
/// and, during a trial, the earlier side kept for a rollback.
///
/// ```text
/// prepare → switch → trial → commit or rollback
/// ```
///
/// The caller switches at a step boundary: a step sees one side. `T` is whatever the base keeps
/// per side (an instance of the deployment's module, a table of graphs).
#[derive(Debug)]
pub struct Binding<T> {
    serving: T,
    prepared: Option<T>,
    kept: Option<T>,
}

impl<T> Binding<T> {
    /// A binding that serves `serving`.
    pub fn new(serving: T) -> Self {
        Self {
            serving,
            prepared: None,
            kept: None,
        }
    }

    /// The side that serves.
    pub fn serving(&self) -> &T {
        &self.serving
    }

    /// The side that serves, to call it.
    pub fn serving_mut(&mut self) -> &mut T {
        &mut self.serving
    }

    /// The side prepared beside the serving one, if any.
    pub fn prepared(&self) -> Option<&T> {
        self.prepared.as_ref()
    }

    /// The prepared side, to call it while it prepares.
    pub fn prepared_mut(&mut self) -> Option<&mut T> {
        self.prepared.as_mut()
    }

    /// The side a trial keeps for its rollback, if one is on trial.
    pub fn kept(&self) -> Option<&T> {
        self.kept.as_ref()
    }

    /// Whether a side is on trial.
    pub fn on_trial(&self) -> bool {
        self.kept.is_some()
    }

    /// Prepares `next` beside the serving side; a side prepared earlier and never switched to is
    /// dropped and returned.
    pub fn prepare(&mut self, next: T) -> Option<T> {
        self.prepared.replace(next)
    }

    /// At a step boundary: the prepared side serves, and the side that served is kept until the
    /// commit. Returns whether a side was prepared; a binding on trial does not switch again.
    pub fn switch(&mut self) -> bool {
        if self.kept.is_some() {
            return false;
        }
        let Some(prepared) = self.prepared.take() else {
            return false;
        };

        self.kept = Some(std::mem::replace(&mut self.serving, prepared));
        true
    }

    /// Ends the trial in favour of the serving side: the kept side is released and returned.
    pub fn commit(&mut self) -> Option<T> {
        self.kept.take()
    }

    /// At a step boundary: the kept side serves again and the side on trial is returned; a
    /// prepared side that never served is dropped and returned instead.
    pub fn rollback(&mut self) -> Option<T> {
        match self.kept.take() {
            Some(kept) => Some(std::mem::replace(&mut self.serving, kept)),
            None => self.prepared.take(),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_switch_serves_the_prepared_side_and_keeps_the_earlier_until_commit() {
        let mut binding = Binding::new("first");
        assert!(!binding.switch());

        binding.prepare("second");
        assert_eq!(*binding.serving(), "first");
        assert!(binding.switch());
        assert_eq!(*binding.serving(), "second");
        assert_eq!(binding.kept(), Some(&"first"));

        assert_eq!(binding.commit(), Some("first"));
        assert!(!binding.on_trial());
        assert_eq!(*binding.serving(), "second");
    }

    #[test]
    fn a_rollback_serves_the_kept_side_again() {
        let mut binding = Binding::new("first");
        binding.prepare("second");
        binding.switch();

        assert_eq!(binding.rollback(), Some("second"));
        assert_eq!(*binding.serving(), "first");
        assert!(!binding.on_trial());
    }

    #[test]
    fn a_rollback_before_the_switch_drops_the_prepared_side() {
        let mut binding = Binding::new("first");
        binding.prepare("second");

        assert_eq!(binding.rollback(), Some("second"));
        assert_eq!(*binding.serving(), "first");
        assert!(!binding.switch());
    }

    #[test]
    fn a_binding_on_trial_does_not_switch_again() {
        let mut binding = Binding::new(1);
        binding.prepare(2);
        binding.switch();
        binding.prepare(3);

        assert!(!binding.switch());
        assert_eq!(*binding.serving(), 2);
        binding.commit();
        assert!(binding.switch());
        assert_eq!(*binding.serving(), 3);
    }
}
