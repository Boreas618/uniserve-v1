//! The handles an instance names the base's objects by.

/// How a package holds the object behind a handle.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Hold {
    /// The base lent it for the call in progress: it is valid until the call returns, and a
    /// release of it is ignored.
    Lent,
    /// The package holds it until it releases it: a weight, a temporary it made, a kernel's
    /// output.
    Owned,
}

/// The base's objects an instance names, each by a `u32` handle; `0` names nothing.
///
/// A handle names one object for as long as it is held and is then reused. Lent handles end
/// together when the call that lent them returns ([`Handles::end_call`]); owned handles end when
/// the package releases them.
#[derive(Debug)]
pub struct Handles<T> {
    slots: Vec<Option<(T, Hold)>>,
    free: Vec<u32>,
    lent: Vec<u32>,
}

impl<T> Default for Handles<T> {
    fn default() -> Self {
        Self {
            slots: Vec::new(),
            free: Vec::new(),
            lent: Vec::new(),
        }
    }
}

impl<T> Handles<T> {
    /// An empty table.
    pub fn new() -> Self {
        Self::default()
    }

    fn insert(&mut self, object: T, hold: Hold) -> u32 {
        match self.free.pop() {
            Some(handle) => {
                self.slots[handle as usize - 1] = Some((object, hold));
                handle
            }
            None => {
                self.slots.push(Some((object, hold)));
                self.slots.len() as u32
            }
        }
    }

    /// Lends `object` for the call in progress.
    pub fn lend(&mut self, object: T) -> u32 {
        let handle = self.insert(object, Hold::Lent);
        self.lent.push(handle);
        handle
    }

    /// Hands `object` to the package, which holds it until it releases it.
    pub fn adopt(&mut self, object: T) -> u32 {
        self.insert(object, Hold::Owned)
    }

    /// The object `handle` names.
    pub fn get(&self, handle: u32) -> Option<&T> {
        let slot = self.slots.get((handle as usize).checked_sub(1)?)?;
        slot.as_ref().map(|(object, _)| object)
    }

    /// Names `object` by `handle` from here on, in place of what it named: a kernel's result
    /// bound to the tensor the package passed for it. The hold is kept.
    ///
    /// Returns the object it named, or `None` for a handle that names nothing.
    pub fn rebind(&mut self, handle: u32, object: T) -> Option<T> {
        let slot = self.slots.get_mut((handle as usize).checked_sub(1)?)?;
        let (named, _) = slot.as_mut()?;

        Some(std::mem::replace(named, object))
    }

    /// Ends the package's hold of `handle`; a lent handle stays until its call returns.
    pub fn release(&mut self, handle: u32) -> Option<T> {
        let index = (handle as usize).checked_sub(1)?;
        match self.slots.get(index)? {
            Some((_, Hold::Owned)) => {
                let (object, _) = self.slots[index].take()?;
                self.free.push(handle);
                Some(object)
            }
            _ => None,
        }
    }

    /// Takes the object `handle` names out of the package's hold, whatever its hold: an output
    /// the package passed to the base.
    pub fn take(&mut self, handle: u32) -> Option<T> {
        let index = (handle as usize).checked_sub(1)?;
        let (object, hold) = self.slots.get_mut(index)?.take()?;
        if hold == Hold::Lent {
            self.lent.retain(|lent| *lent != handle);
        }
        self.free.push(handle);
        Some(object)
    }

    /// Ends every handle lent for the call that returned.
    pub fn end_call(&mut self) {
        for handle in std::mem::take(&mut self.lent) {
            let index = handle as usize - 1;
            if matches!(self.slots[index], Some((_, Hold::Lent))) {
                self.slots[index] = None;
                self.free.push(handle);
            }
        }
    }

    /// The handles the package holds.
    pub fn held(&self) -> usize {
        self.slots.iter().filter(|slot| slot.is_some()).count()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_lent_handle_ends_with_its_call_and_survives_a_release() {
        let mut handles = Handles::new();
        let weight = handles.adopt("weight");
        let input = handles.lend("input");

        assert_eq!(handles.release(input), None);
        assert_eq!(handles.get(input), Some(&"input"));

        handles.end_call();
        assert_eq!(handles.get(input), None);
        assert_eq!(handles.get(weight), Some(&"weight"));
    }

    #[test]
    fn a_released_handle_is_reused() {
        let mut handles = Handles::new();
        let first = handles.adopt(1);

        assert_eq!(handles.release(first), Some(1));
        assert_eq!(handles.get(first), None);
        assert_eq!(handles.adopt(2), first);
        assert_eq!(handles.get(0), None);
    }

    #[test]
    fn a_rebound_handle_names_the_new_object() {
        let mut handles = Handles::new();
        let output = handles.adopt("declared");

        assert_eq!(handles.rebind(output, "computed"), Some("declared"));
        assert_eq!(handles.get(output), Some(&"computed"));
        assert_eq!(handles.rebind(99, "none"), None);
    }

    #[test]
    fn a_taken_output_leaves_the_package() {
        let mut handles = Handles::new();
        let lent = handles.lend("lent");
        let owned = handles.adopt("owned");

        assert_eq!(handles.take(owned), Some("owned"));
        assert_eq!(handles.take(lent), Some("lent"));
        handles.end_call();
        assert_eq!(handles.held(), 0);
    }
}
