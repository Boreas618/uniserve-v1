//! The handles of one instance: every object of the base a package can reach.
//!
//! A package names an object of the base by a handle. It holds a handle only because the call in
//! progress lent it one, or because it made the object itself. Each entry records the interface
//! the object is of, what the holder may do with it, and how long the handle lasts. The registry
//! checks all three before a call reaches the object's implementation, so a package reaches
//! nothing it was not lent and writes nothing it was lent to read.
//!
//! The table is written in the subset the Verus proof of it is stated over: vectors, options and
//! counted loops.

use crate::fault::Fault;

/// The name of an object in one instance's table. `0` names nothing.
pub type Handle = u32;

/// What the holder of a handle may do with its object: the `&T` and the `&mut T` of the function
/// that lent it. Writing includes reading.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub enum Access {
    Read,
    Write,
}

/// How long a handle names its object.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Hold {
    /// Lent for the call in progress: it ends when the call returns.
    Lent,
    /// The package's own (a tensor `open` made, a compiled module): it ends when the package
    /// releases it or its instance ends.
    Owned,
}

#[derive(Debug)]
struct Entry<T> {
    object: T,
    /// The name of the interface whose functions take this object.
    interface: &'static str,
    access: Access,
    hold: Hold,
}

/// The objects one instance names.
#[derive(Debug)]
pub struct Handles<T> {
    /// `slots[handle - 1]` is the entry `handle` names.
    slots: Vec<Option<Entry<T>>>,
    /// Handles that name nothing and may be given again.
    free: Vec<Handle>,
    /// The handles lent for the call in progress.
    lent: Vec<Handle>,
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

    fn insert(&mut self, entry: Entry<T>) -> Handle {
        match self.free.pop() {
            Some(handle) => {
                self.slots[handle as usize - 1] = Some(entry);
                handle
            }
            None => {
                self.slots.push(Some(entry));
                self.slots.len() as Handle
            }
        }
    }

    fn entry(&self, handle: Handle) -> Result<&Entry<T>, Fault> {
        if handle == 0 {
            return Err(Fault::NoHandle(handle));
        }

        match self.slots.get(handle as usize - 1) {
            Some(Some(entry)) => Ok(entry),
            _ => Err(Fault::NoHandle(handle)),
        }
    }

    /// Lends `object` for the call in progress: an argument the interface function borrows by
    /// `&T` is lent with [`Access::Read`], one it borrows by `&mut T` with [`Access::Write`].
    pub fn lend(&mut self, interface: &'static str, object: T, access: Access) -> Handle {
        let handle = self.insert(Entry {
            object,
            interface,
            access,
            hold: Hold::Lent,
        });
        self.lent.push(handle);

        handle
    }

    /// Hands the package an object it holds until it releases it: with [`Access::Write`] what it
    /// made itself and still computes, with [`Access::Read`] what the base opened for it (a
    /// weight of the checkpoint).
    pub fn adopt(&mut self, interface: &'static str, object: T, access: Access) -> Handle {
        self.insert(Entry {
            object,
            interface,
            access,
            hold: Hold::Owned,
        })
    }

    /// Names a view of `source`'s object (a narrowed or reshaped tensor): of the same interface,
    /// with no more access than its source and the same hold.
    ///
    /// # Errors
    ///
    /// [`Fault::NoHandle`] when `source` names nothing.
    pub fn derive(&mut self, source: Handle, object: T) -> Result<Handle, Fault> {
        let entry = self.entry(source)?;
        let (interface, access, hold) = (entry.interface, entry.access, entry.hold);

        let handle = self.insert(Entry {
            object,
            interface,
            access,
            hold,
        });
        if hold == Hold::Lent {
            self.lent.push(handle);
        }

        Ok(handle)
    }

    /// Ends the package's right to write the object `handle` names: what `open` computed is
    /// published as shared blocks when `open` returns, and is read-only from then on.
    ///
    /// # Errors
    ///
    /// [`Fault::NoHandle`] when `handle` names nothing.
    pub fn downgrade(&mut self, handle: Handle) -> Result<(), Fault> {
        self.entry(handle)?;

        if let Some(Some(entry)) = self.slots.get_mut(handle as usize - 1) {
            entry.access = Access::Read;
        }

        Ok(())
    }

    /// Ends the package's right to write every owned handle of `interface` currently in the table.
    /// Called when `open` returns so tensors computed during model initialization become read-only
    /// shared weights.
    pub fn downgrade_owned(&mut self, interface: &'static str) {
        let mut index = 0;
        while index < self.slots.len() {
            if let Some(entry) = &mut self.slots[index]
                && entry.interface == interface
                && entry.hold == Hold::Owned
            {
                entry.access = Access::Read;
            }
            index += 1;
        }
    }

    /// The interface name of the live object `handle` names, or `None` if `handle` is not live.
    pub fn interface_of(&self, handle: Handle) -> Option<&'static str> {
        self.entry(handle).ok().map(|entry| entry.interface)
    }

    /// The object `handle` names, for a function of `interface` that needs `access` to it.
    ///
    /// # Errors
    ///
    /// [`Fault::NoHandle`], [`Fault::WrongInterface`] or [`Fault::ReadOnly`].
    pub fn check(
        &self,
        handle: Handle,
        interface: &'static str,
        access: Access,
    ) -> Result<&T, Fault> {
        let entry = self.entry(handle)?;

        if entry.interface != interface {
            return Err(Fault::WrongInterface {
                handle,
                expected: interface.to_owned(),
                found: entry.interface.to_owned(),
            });
        }
        if entry.access < access {
            return Err(Fault::ReadOnly(handle));
        }

        Ok(&entry.object)
    }

    /// Mutable reference to the object `handle` names, after checking `interface` and `access`.
    ///
    /// # Errors
    ///
    /// [`Fault::NoHandle`], [`Fault::WrongInterface`] or [`Fault::ReadOnly`].
    pub fn check_mut(
        &mut self,
        handle: Handle,
        interface: &'static str,
        access: Access,
    ) -> Result<&mut T, Fault> {
        if handle == 0 {
            return Err(Fault::NoHandle(handle));
        }
        let Some(Some(entry)) = self.slots.get_mut(handle as usize - 1) else {
            return Err(Fault::NoHandle(handle));
        };
        if entry.interface != interface {
            return Err(Fault::WrongInterface {
                handle,
                expected: interface.to_owned(),
                found: entry.interface.to_owned(),
            });
        }
        if entry.access < access {
            return Err(Fault::ReadOnly(handle));
        }

        Ok(&mut entry.object)
    }

    /// Checks the handles one call names together, as Rust checks the borrows of one call: each
    /// by itself ([`Handles::check`]), and no object named twice when one of the two writes it.
    ///
    /// Two handles that name overlapping views of one storage are the storage's backend's to
    /// refuse: it knows the addresses.
    ///
    /// # Errors
    ///
    /// The first fault found, [`Fault::Aliased`] among them.
    pub fn borrow(
        &self,
        interface: &'static str,
        arguments: &[(Handle, Access)],
    ) -> Result<(), Fault> {
        let mut index = 0;
        while index < arguments.len() {
            let (handle, access) = arguments[index];
            self.check(handle, interface, access)?;

            let mut prior = 0;
            while prior < index {
                let (other, other_access) = arguments[prior];
                let writes = access == Access::Write || other_access == Access::Write;

                if other == handle && writes {
                    return Err(Fault::Aliased(handle));
                }
                prior += 1;
            }
            index += 1;
        }

        Ok(())
    }

    /// Replaces the object named by a writable `handle` of `interface`, keeping its hold and
    /// access.
    ///
    /// # Errors
    ///
    /// [`Fault::NoHandle`], [`Fault::WrongInterface`] or [`Fault::ReadOnly`].
    pub fn rebind(
        &mut self,
        handle: Handle,
        interface: &'static str,
        object: T,
    ) -> Result<T, Fault> {
        let slot = self.check_mut(handle, interface, Access::Write)?;
        Ok(core::mem::replace(slot, object))
    }

    /// Swaps the object behind `handle` inside the base (for shadow-compare lending/restoring),
    /// without altering the handle's interface, access, or hold.
    ///
    /// # Errors
    ///
    /// [`Fault::NoHandle`] when `handle` names nothing.
    pub fn replace_object(&mut self, handle: Handle, object: T) -> Result<T, Fault> {
        if handle == 0 {
            return Err(Fault::NoHandle(handle));
        }
        let Some(Some(entry)) = self.slots.get_mut(handle as usize - 1) else {
            return Err(Fault::NoHandle(handle));
        };
        Ok(core::mem::replace(&mut entry.object, object))
    }

    /// Ends the package's hold of an object of its own, and returns the object. A lent handle
    /// stays until its call returns.
    pub fn release(&mut self, handle: Handle) -> Option<T> {
        let owned = matches!(self.entry(handle), Ok(entry) if entry.hold == Hold::Owned);
        if !owned {
            return None;
        }

        let entry = self.slots[handle as usize - 1].take()?;
        self.free.push(handle);

        Some(entry.object)
    }

    /// Takes an object out of the table regardless of hold (for outputs returned by a model call
    /// to the base).
    pub fn take(&mut self, handle: Handle, interface: &'static str) -> Result<T, Fault> {
        self.check(handle, interface, Access::Read)?;
        let Some(entry) = self.slots[handle as usize - 1].take() else {
            return Err(Fault::NoHandle(handle));
        };
        if entry.hold == Hold::Lent {
            self.lent.retain(|&lent| lent != handle);
        }
        self.free.push(handle);
        Ok(entry.object)
    }

    /// Ends every handle lent for the call that returned.
    pub fn end_call(&mut self) {
        while let Some(handle) = self.lent.pop() {
            let slot = &mut self.slots[handle as usize - 1];
            let lent = matches!(slot, Some(entry) if entry.hold == Hold::Lent);

            if lent {
                *slot = None;
                self.free.push(handle);
            }
        }
    }

    /// How many handles name an object.
    pub fn len(&self) -> usize {
        self.slots.len() - self.free.len()
    }

    /// Whether no handle names an object.
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const TENSOR: &str = "Tensor";
    const QUEUE: &str = "Queue";

    #[test]
    fn a_weight_passed_as_a_written_argument_is_refused() {
        let mut handles = Handles::new();
        let weight = handles.adopt(TENSOR, "weight", Access::Read);
        let present = handles.lend(TENSOR, "present", Access::Write);

        assert_eq!(handles.check(weight, TENSOR, Access::Read), Ok(&"weight"));
        assert_eq!(
            handles.check(weight, TENSOR, Access::Write),
            Err(Fault::ReadOnly(weight))
        );
        assert_eq!(
            handles.borrow(TENSOR, &[(weight, Access::Read), (present, Access::Write)]),
            Ok(())
        );
        assert_eq!(
            handles.borrow(TENSOR, &[(present, Access::Read), (weight, Access::Write)]),
            Err(Fault::ReadOnly(weight))
        );
    }

    #[test]
    fn a_lent_handle_ends_with_its_call_and_an_owned_one_stays() {
        let mut handles = Handles::new();
        let weight = handles.adopt(TENSOR, "weight", Access::Read);
        let past = handles.lend(TENSOR, "past", Access::Read);

        handles.end_call();

        assert_eq!(
            handles.check(past, TENSOR, Access::Read),
            Err(Fault::NoHandle(past))
        );
        assert_eq!(handles.check(weight, TENSOR, Access::Read), Ok(&"weight"));
        assert_eq!(handles.len(), 1);
    }

    #[test]
    fn a_view_has_no_more_access_than_its_source_and_ends_with_it() {
        let mut handles = Handles::new();
        let past = handles.lend(TENSOR, "past", Access::Read);
        let head = handles.derive(past, "past[..4]").unwrap();

        assert_eq!(
            handles.check(head, TENSOR, Access::Write),
            Err(Fault::ReadOnly(head))
        );

        handles.end_call();

        assert_eq!(
            handles.check(head, TENSOR, Access::Read),
            Err(Fault::NoHandle(head))
        );
    }

    #[test]
    fn a_handle_of_another_interface_is_refused() {
        let mut handles = Handles::new();
        let queue = handles.lend(QUEUE, "queue", Access::Read);

        assert_eq!(
            handles.check(queue, TENSOR, Access::Read),
            Err(Fault::WrongInterface {
                handle: queue,
                expected: TENSOR.to_owned(),
                found: QUEUE.to_owned(),
            })
        );
    }

    #[test]
    fn one_call_cannot_write_an_object_it_names_twice() {
        let mut handles = Handles::new();
        let present = handles.lend(TENSOR, "present", Access::Write);

        assert_eq!(
            handles.borrow(TENSOR, &[(present, Access::Read), (present, Access::Read)]),
            Ok(())
        );
        assert_eq!(
            handles.borrow(TENSOR, &[(present, Access::Read), (present, Access::Write)]),
            Err(Fault::Aliased(present))
        );
    }

    #[test]
    fn what_open_made_is_read_only_once_published() {
        let mut handles = Handles::new();
        let table = handles.adopt(TENSOR, "rope table", Access::Write);

        assert!(handles.check(table, TENSOR, Access::Write).is_ok());

        handles.downgrade(table).unwrap();

        assert_eq!(
            handles.check(table, TENSOR, Access::Write),
            Err(Fault::ReadOnly(table))
        );
        assert_eq!(handles.release(table), Some("rope table"));
    }
}
