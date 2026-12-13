//! Lending objects and reaching them: lends, derived views, downgrades, the checks and
//! borrows of a call's arguments, rebinding, replacing, releasing and taking an object.

// The table's imports, types and specification views.
use super::*;

verus! {

impl<T> Handles<T> {
    /// Internal lending primitive preserving `origin` when deriving views from an existing
    /// handle, or assigning the new `loan` generation as the root `origin` for fresh lends.
    pub(super) fn lend_with_origin(
        &mut self,
        interface: &'static str,
        object: T,
        extent: Extent,
        access: Access,
        term: Lifetime,
        origin_opt: Option<Generation>,
    ) -> (res: Result<Handle, Fault>)
        requires
            old(self).wf(),
        ensures
            final(self).wf(),
            final(self).spec_depth() == old(self).spec_depth(),
            match res {
                Ok(handle) => {
                    let loan = (final(self).spec_next() - 1) as Generation;
                    let origin = match origin_opt {
                        Some(o) => o,
                        None => loan,
                    };
                    &&& old(self).spec_can_lend()
                    &&& handle != 0
                    &&& !old(self).view_map().dom().contains(handle)
                    &&& old(self).spec_next() < final(self).spec_next()
                    &&& final(self).view_map() =~= old(self).view_map().insert(
                        handle,
                        Entry {
                            object,
                            interface,
                            extent,
                            access,
                            term,
                            frame: old(self).spec_depth(),
                            loan,
                            origin,
                            reborrowed: false,
                        },
                    )
                }
                Err(Fault::Full) => {
                    &&& !old(self).spec_can_lend()
                    &&& final(self).view_map() =~= old(self).view_map()
                    &&& final(self).spec_next() == old(self).spec_next()
                }
                Err(_) => false,
            },
            forall|h: Handle| old(self).stale(h) ==> final(self).stale(h),
            old(self).reachable(final(self)),
    {
        proof {
            old(self).lemma_reachable_refl();
        }
        if !self.can_lend() {
            return Err(Fault::Full);
        }
        // A new slot is prepared by the base before its first loan: drawn, written and committed,
        // which takes the base a loan of its own.
        if self.free.len() == 0 {
            self.next = self.next + 1;
        }
        let loan = self.next;
        self.next = self.next + 1;
        let origin = match origin_opt {
            Some(o) => o,
            None => loan,
        };
        let entry = Entry {
            object,
            interface,
            extent,
            access,
            term,
            frame: self.depth,
            loan,
            origin,
            reborrowed: false,
        };
        let ghost entry_ghost = entry;
        let ghost before = *self;
        let handle = self.insert_slot(entry);
        if is_call(term) {
            self.lent.push(handle);
        }
        proof {
            before.lemma_view_map_dom();
            old(self).lemma_view_map_dom();
            assert(before.view_map() =~= old(self).view_map());
            old(self).lemma_inserted(self, handle, entry_ghost);
            // The new entry is the Lend of its loan, after the new slot's preparation if it has
            // one.
            let idx = spec_number(handle) - 1;
            assert(refinement::cap(self.slots@[idx]) == Some((loan, access, term)));
            old(self).lemma_insert_abstraction(self, idx);
        }
        Ok(handle)
    }

    /// Lends `object` to the instance until `term` ends: an argument the interface function
    /// borrows by `&T` is lent with [`Access::Read`], one it borrows by `&mut T` with
    /// [`Access::Write`]; `extent` is the bytes of the object the handle names. A handle lent for
    /// a call ([`Lifetime::Call`]) ends when the innermost call in progress returns; one lent with
    /// [`Lifetime::Mount`] (what the instance made, what the base lends it for its life) when the
    /// instance releases it or ends.
    ///
    /// # Errors
    ///
    /// [`Fault::Full`], changing nothing, when the table is full.
    pub fn lend(
        &mut self,
        interface: &'static str,
        object: T,
        extent: Extent,
        access: Access,
        term: Lifetime,
    ) -> (res: Result<Handle, Fault>)
        requires
            old(self).wf(),
        ensures
            final(self).wf(),
            final(self).spec_depth() == old(self).spec_depth(),
            match res {
                Ok(handle) => {
                    let loan = (final(self).spec_next() - 1) as Generation;
                    &&& old(self).spec_can_lend()
                    &&& handle != 0
                    &&& !old(self).view_map().dom().contains(handle)
                    &&& old(self).spec_next() < final(self).spec_next()
                    &&& final(self).view_map() =~= old(self).view_map().insert(
                        handle,
                        Entry {
                            object,
                            interface,
                            extent,
                            access,
                            term,
                            frame: old(self).spec_depth(),
                            loan,
                            origin: loan,
                            reborrowed: false,
                        },
                    )
                }
                Err(Fault::Full) => {
                    &&& !old(self).spec_can_lend()
                    &&& final(self).view_map() =~= old(self).view_map()
                    &&& final(self).spec_next() == old(self).spec_next()
                }
                Err(_) => false,
            },
            forall|h: Handle| old(self).stale(h) ==> final(self).stale(h),
            old(self).reachable(final(self)),
    {
        self.lend_with_origin(interface, object, extent, access, term, None)
    }

    /// Names a view of `source`'s object (a narrowed or reshaped tensor) for the instance, its
    /// bytes `extent` with `access`: of the same interface and term as its source, within its
    /// source's bytes, with no more access (the derivation rule of seL4's capabilities). A view
    /// of a handle lent for a call is lent for the innermost call in progress.
    ///
    /// # Errors
    ///
    /// [`Fault::NoHandle`] or [`Fault::Stale`] when `source` names nothing the instance
    /// reaches; [`Fault::ReadOnly`] when `access` writes what `source` only reads;
    /// [`Fault::OutOfRange`] when `extent` reaches a byte `source` does not; [`Fault::Full`]
    /// when the table is full. A refused view changes nothing.
    pub fn derive(&mut self, source: Handle, object: T, extent: Extent, access: Access) -> (res:
        Result<Handle, Fault>)
        requires
            old(self).wf(),
        ensures
            final(self).wf(),
            final(self).spec_depth() == old(self).spec_depth(),
            match res {
                Ok(handle) => {
                    let src = old(self).view_map()[source];
                    &&& old(self).visible(source)
                    &&& access_allows(src.access, access)
                    &&& extent.spec_subset_of(src.extent)
                    &&& handle != 0
                    &&& !old(self).view_map().dom().contains(handle)
                    &&& old(self).spec_next() < final(self).spec_next()
                    &&& final(self).view_map() =~= old(self).view_map().insert(
                        handle,
                        Entry {
                            object,
                            interface: src.interface,
                            extent,
                            access,
                            term: src.term,
                            frame: old(self).spec_depth(),
                            loan: (final(self).spec_next() - 1) as Generation,
                            origin: src.origin,
                            reborrowed: false,
                        },
                    )
                }
                Err(Fault::ReadOnly(h)) => {
                    &&& h == source
                    &&& old(self).visible(source)
                    &&& !access_allows(old(self).view_map()[source].access, access)
                    &&& final(self).view_map() =~= old(self).view_map()
                    &&& final(self).spec_next() == old(self).spec_next()
                }
                Err(Fault::OutOfRange(h)) => {
                    &&& h == source
                    &&& old(self).visible(source)
                    &&& !extent.spec_subset_of(old(self).view_map()[source].extent)
                    &&& final(self).view_map() =~= old(self).view_map()
                    &&& final(self).spec_next() == old(self).spec_next()
                }
                Err(Fault::Full) => {
                    &&& old(self).visible(source)
                    &&& !old(self).spec_can_lend()
                    &&& final(self).view_map() =~= old(self).view_map()
                    &&& final(self).spec_next() == old(self).spec_next()
                }
                Err(fault) => {
                    &&& old(self).failed_lookup(source, fault)
                    &&& final(self).view_map() =~= old(self).view_map()
                    &&& final(self).spec_next() == old(self).spec_next()
                },
            },
            forall|h: Handle| old(self).stale(h) ==> final(self).stale(h),
            old(self).reachable(final(self)),
    {
        proof {
            old(self).lemma_reachable_refl();
        }
        let (interface, outer, held, term, origin) = match self.entry(source) {
            Ok(e) => (e.interface, e.extent, e.access, e.term, e.origin),
            Err(fault) => return Err(fault),
        };
        if access_lt(held, access) {
            return Err(Fault::ReadOnly(source));
        }
        if !extent.subset_of(&outer) {
            return Err(Fault::OutOfRange(source));
        }
        self.lend_with_origin(interface, object, extent, access, term, Some(origin))
    }

    /// Ends the instance's right to write the object `handle` names: what `open` computed is
    /// published as shared blocks when `open` returns, and is read-only from then on. The handle
    /// names a share of the published content from then on, a loan of a new generation. A handle
    /// that only reads is left as it is.
    ///
    /// # Errors
    ///
    /// [`Fault::NoHandle`] or [`Fault::Stale`] when `handle` names nothing the instance
    /// reaches; [`Fault::Full`] when no generation is left.
    pub fn downgrade(&mut self, handle: Handle) -> (res: Result<(), Fault>)
        requires
            old(self).wf(),
        ensures
            final(self).wf(),
            final(self).spec_depth() == old(self).spec_depth(),
            forall|h: Handle| final(self).stale(h) == old(self).stale(h),
            match res {
                Ok(()) => {
                    let old_e = old(self).view_map()[handle];
                    &&& old(self).visible(handle)
                    &&& old_e.access == Access::Read ==> {
                        &&& final(self).view_map() =~= old(self).view_map()
                        &&& final(self).spec_next() == old(self).spec_next()
                    }
                    &&& old_e.access == Access::Write ==> {
                        &&& final(self).spec_next() == old(self).spec_next() + 1
                        &&& final(self).view_map() =~= old(self).view_map().insert(
                            handle,
                            Entry {
                                access: Access::Read,
                                loan: old(self).spec_next(),
                                ..old_e
                            },
                        )
                    }
                    &&& final(self).view_map()[handle].access == Access::Read
                }
                Err(Fault::Full) => {
                    &&& old(self).visible(handle)
                    &&& final(self).view_map() =~= old(self).view_map()
                    &&& final(self).spec_next() == old(self).spec_next()
                }
                Err(fault) => {
                    &&& old(self).failed_lookup(handle, fault)
                    &&& final(self).view_map() =~= old(self).view_map()
                    &&& final(self).spec_next() == old(self).spec_next()
                },
            },
            old(self).reachable(final(self)),
    {
        proof {
            old(self).lemma_reachable_refl();
        }
        let idx = match self.visible_index(handle) {
            Ok(idx) => idx,
            Err(fault) => return Err(fault),
        };
        let writes = match &self.slots[idx] {
            Some(entry) => matches!(entry.access, Access::Write),
            None => false,
        };
        if !writes {
            return Ok(());
        }
        if self.next == u64::MAX {
            return Err(Fault::Full);
        }
        let loan = self.next;
        self.next = self.next + 1;
        if let Some(entry) = &mut self.slots[idx] {
            entry.access = Access::Read;
            entry.loan = loan;
        }
        proof {
            old(self).lemma_update_at(self, idx as int);
            // The whole returns and is committed, published, and every share of it lent anew.
            old(self).lemma_renew_abstraction(self, idx as int);
        }
        Ok(())
    }

    /// Ends the instance's right to write every handle of `interface` it holds until it ends
    /// ([`Lifetime::Mount`]): called when `open` returns, so tensors computed during the model's
    /// initialization become read-only shared weights. Each such handle the instance reaches that
    /// writes names a share of the published content from then on ([`Handles::downgrade`]); one is
    /// left writing only when no generation is left.
    pub fn downgrade_owned(&mut self, interface: &'static str)
        requires
            old(self).wf(),
        ensures
            final(self).wf(),
            final(self).spec_depth() == old(self).spec_depth(),
            final(self).spec_next() >= old(self).spec_next(),
            final(self).view_map().dom() =~= old(self).view_map().dom(),
            forall|h: Handle| final(self).stale(h) == old(self).stale(h),
            forall|h: Handle| #[trigger] old(self).view_map().dom().contains(h) ==> {
                let old_e = old(self).view_map()[h];
                let new_e = final(self).view_map()[h];
                &&& new_e.object == old_e.object
                &&& new_e.interface == old_e.interface
                &&& new_e.extent == old_e.extent
                &&& new_e.term == old_e.term
                &&& new_e.frame == old_e.frame
                &&& new_e.origin == old_e.origin
                &&& new_e.reborrowed == old_e.reborrowed
                &&& (new_e.access == old_e.access && new_e.loan == old_e.loan) || (
                    old_e.interface@ == interface@
                    && old_e.term == Lifetime::Mount
                    && old_e.access == Access::Write
                    && new_e.access == Access::Read
                    && old(self).spec_next() <= new_e.loan
                )
            },
            old(self).reachable(final(self)),
    {
        proof {
            old(self).lemma_reachable_refl();
        }
        let n = self.slots.len();
        let mut index: usize = 0;
        while index < n
            invariant
                old(self).wf(),
                self.wf(),
                old(self).reachable(self),
                n == old(self).slots@.len(),
                self.slots@.len() == n,
                self.generations@ == old(self).generations@,
                self.depth == old(self).depth,
                self.next >= old(self).next,
                0 <= index <= n,
                forall|i: int| 0 <= i < n ==> (#[trigger] self.slots@[i]).is_some() == old(self).slots@[i].is_some(),
                forall|i: int| 0 <= i < n && self.slots@[i].is_some() ==> {
                    let old_e = old(self).slots@[i].unwrap();
                    let new_e = (#[trigger] self.slots@[i]).unwrap();
                    &&& new_e.object == old_e.object
                    &&& new_e.interface == old_e.interface
                    &&& new_e.extent == old_e.extent
                    &&& new_e.term == old_e.term
                    &&& new_e.frame == old_e.frame
                    &&& new_e.origin == old_e.origin
                    &&& new_e.reborrowed == old_e.reborrowed
                    &&& (new_e.access == old_e.access && new_e.loan == old_e.loan) || (
                        old_e.interface@ == interface@
                        && old_e.term == Lifetime::Mount
                        && old_e.access == Access::Write
                        && new_e.access == Access::Read
                        && old(self).next <= new_e.loan
                    )
                },
            decreases n - index,
        {
            let downgrades = match &self.slots[index] {
                Some(entry) => entry.interface == interface && is_mount(entry.term) && matches!(
                    entry.access,
                    Access::Write
                ) && !entry.reborrowed,
                None => false,
            };
            if downgrades && self.next < u64::MAX {
                let ghost before = *self;
                let loan = self.next;
                self.next = self.next + 1;
                if let Some(entry) = &mut self.slots[index] {
                    entry.access = Access::Read;
                    entry.loan = loan;
                }
                proof {
                    before.lemma_update_at(self, index as int);
                    before.lemma_renew_abstraction(self, index as int);
                    old(self).lemma_reachable_trans(&before, self);
                }
            }
            index += 1;
        }
        proof {
            old(self).lemma_view_map_dom();
            self.lemma_view_map_dom();
            assert forall|h: Handle| self.valid_handle(h) <==> old(self).valid_handle(h) by {};
            assert(self.view_map().dom() =~= old(self).view_map().dom());
            assert forall|h: Handle| #[trigger] old(self).view_map().dom().contains(h) implies {
                let old_e = old(self).view_map()[h];
                let new_e = self.view_map()[h];
                &&& new_e.object == old_e.object
                &&& new_e.interface == old_e.interface
                &&& new_e.extent == old_e.extent
                &&& new_e.term == old_e.term
                &&& new_e.frame == old_e.frame
                &&& new_e.origin == old_e.origin
                &&& new_e.reborrowed == old_e.reborrowed
                &&& (new_e.access == old_e.access && new_e.loan == old_e.loan) || (
                    old_e.interface@ == interface@
                    && old_e.term == Lifetime::Mount
                    && old_e.access == Access::Write
                    && new_e.access == Access::Read
                    && old(self).spec_next() <= new_e.loan
                )
            } by {
                let i = spec_number(h) as int - 1;
                assert(self.slots@[i].is_some());
            };
        }
    }

    /// The interface of the object `handle` names for the instance.
    ///
    /// # Errors
    ///
    /// [`Fault::NoHandle`] or [`Fault::Stale`] when `handle` names nothing the instance
    /// reaches.
    pub fn interface_of(&self, handle: Handle) -> (res: Result<&'static str, Fault>)
        requires
            self.wf(),
        ensures
            match res {
                Ok(iface) => {
                    &&& self.visible(handle)
                    &&& iface == self.view_map()[handle].interface
                }
                Err(fault) => self.failed_lookup(handle, fault),
            },
    {
        match self.entry(handle) {
            Ok(entry) => Ok(entry.interface),
            Err(fault) => Err(fault),
        }
    }

    /// What `handle` names for the instance, apart from its object.
    ///
    /// # Errors
    ///
    /// [`Fault::NoHandle`] or [`Fault::Stale`] when `handle` names nothing the instance
    /// reaches.
    pub fn info(&self, handle: Handle) -> (res: Result<HandleInfo, Fault>)
        requires
            self.wf(),
        ensures
            match res {
                Ok(name) => {
                    let e = self.view_map()[handle];
                    &&& self.visible(handle)
                    &&& name == HandleInfo { interface: e.interface, extent: e.extent, access: e.access, term: e.term }
                }
                Err(fault) => self.failed_lookup(handle, fault),
            },
    {
        match self.entry(handle) {
            Ok(entry) => Ok(
                HandleInfo {
                    interface: entry.interface,
                    extent: entry.extent,
                    access: entry.access,
                    term: entry.term,
                },
            ),
            Err(fault) => Err(fault),
        }
    }

    /// The object `handle` names for the instance, for a function of `interface` that needs
    /// `access` to it.
    ///
    /// # Errors
    ///
    /// [`Fault::NoHandle`] (also for a handle reborrowed by another instance's call),
    /// [`Fault::Stale`], [`Fault::WrongInterface`] or [`Fault::ReadOnly`].
    pub fn check(
        &self,
        handle: Handle,
        interface: &'static str,
        access: Access,
    ) -> (res: Result<&T, Fault>)
        requires
            self.wf(),
        ensures
            match res {
                Ok(obj) => {
                    &&& self.check_spec(handle, interface, access)
                    &&& *obj == self.view_map()[handle].object
                    &&& (access == Access::Write ==> self.view_map()[handle].access == Access::Write)
                }
                Err(Fault::WrongInterface { handle: h, expected, found }) => {
                    &&& h == handle
                    &&& expected@ == interface@
                    &&& self.visible(handle)
                    &&& found@ == self.view_map()[handle].interface@
                    &&& found@ != expected@
                    &&& !self.check_spec(handle, interface, access)
                }
                Err(Fault::ReadOnly(h)) => {
                    &&& h == handle
                    &&& self.visible(handle)
                    &&& self.view_map()[handle].interface@ == interface@
                    &&& self.view_map()[handle].access == Access::Read
                    &&& access == Access::Write
                    &&& !self.check_spec(handle, interface, access)
                }
                Err(fault) => self.failed_lookup(handle, fault) && !self.check_spec(handle, interface, access),
            },
    {
        let entry = match self.entry(handle) {
            Ok(e) => e,
            Err(fault) => return Err(fault),
        };
        if entry.interface != interface {
            return Err(Fault::WrongInterface {
                handle,
                expected: interface.to_owned(),
                found: entry.interface.to_owned(),
            });
        }
        if access_lt(entry.access, access) {
            return Err(Fault::ReadOnly(handle));
        }
        Ok(&entry.object)
    }

    pub(super) proof fn lemma_update_object_forall(&self, idx: int)
        requires
            self.wf(),
            0 <= idx < self.slots@.len(),
            self.slots@[idx].is_some(),
        ensures
            forall|post: Handles<T>|
                #[trigger] post.slots@.len() == self.slots@.len()
                && post.generations@ == self.generations@
                && post.free@ == self.free@
                && post.lent@ == self.lent@
                && post.depth == self.depth
                && post.next == self.next
                && (forall|i: int| 0 <= i < self.slots@.len() && i != idx ==>
                    post.slots@[i] == self.slots@[i])
                && post.slots@[idx].is_some()
                && post.slots@[idx].unwrap().interface == self.slots@[idx].unwrap().interface
                && post.slots@[idx].unwrap().extent == self.slots@[idx].unwrap().extent
                && post.slots@[idx].unwrap().access == self.slots@[idx].unwrap().access
                && post.slots@[idx].unwrap().term == self.slots@[idx].unwrap().term
                && post.slots@[idx].unwrap().frame == self.slots@[idx].unwrap().frame
                && post.slots@[idx].unwrap().loan == self.slots@[idx].unwrap().loan
                && post.slots@[idx].unwrap().origin == self.slots@[idx].unwrap().origin
                && post.slots@[idx].unwrap().reborrowed == self.slots@[idx].unwrap().reborrowed
            ==> {
                let old_e = self.view_map()[self.handle_at(idx)];
                &&& post.wf()
                &&& post.spec_depth() == self.spec_depth()
                &&& post.spec_next() == self.spec_next()
                &&& self.reachable(&post)
                &&& (forall|h: Handle| post.stale(h) == self.stale(h))
                &&& post.view_map() =~= self.view_map().insert(
                    self.handle_at(idx),
                    Entry { object: post.slots@[idx].unwrap().object, ..old_e },
                )
            },
    {
        assert forall|post: Handles<T>|
            #[trigger] post.slots@.len() == self.slots@.len()
            && post.generations@ == self.generations@
            && post.free@ == self.free@
            && post.lent@ == self.lent@
            && post.depth == self.depth
            && post.next == self.next
            && (forall|i: int| 0 <= i < self.slots@.len() && i != idx ==>
                post.slots@[i] == self.slots@[i])
            && post.slots@[idx].is_some()
            && post.slots@[idx].unwrap().interface == self.slots@[idx].unwrap().interface
            && post.slots@[idx].unwrap().extent == self.slots@[idx].unwrap().extent
            && post.slots@[idx].unwrap().access == self.slots@[idx].unwrap().access
            && post.slots@[idx].unwrap().term == self.slots@[idx].unwrap().term
            && post.slots@[idx].unwrap().frame == self.slots@[idx].unwrap().frame
            && post.slots@[idx].unwrap().loan == self.slots@[idx].unwrap().loan
            && post.slots@[idx].unwrap().origin == self.slots@[idx].unwrap().origin
            && post.slots@[idx].unwrap().reborrowed == self.slots@[idx].unwrap().reborrowed
        implies {
            let old_e = self.view_map()[self.handle_at(idx)];
            &&& post.wf()
            &&& post.spec_depth() == self.spec_depth()
            &&& post.spec_next() == self.spec_next()
            &&& self.reachable(&post)
            &&& (forall|h: Handle| post.stale(h) == self.stale(h))
            &&& post.view_map() =~= self.view_map().insert(
                self.handle_at(idx),
                Entry { object: post.slots@[idx].unwrap().object, ..old_e },
            )
        } by {
            self.lemma_update_at(&post, idx);
            assert forall|i: int| 0 <= i < self.slots@.len() implies #[trigger] refinement::cap(
                post.slots@[i],
            ) == refinement::cap(self.slots@[i]) by {}
            self.lemma_same_abstraction(&post);
        };
    }

    /// Mutable reference to the object `handle` names for the instance, after checking
    /// `interface` and `access`.
    ///
    /// # Errors
    ///
    /// As [`Handles::check`].
    pub fn check_mut(
        &mut self,
        handle: Handle,
        interface: &'static str,
        access: Access,
    ) -> (res: Result<&mut T, Fault>)
        requires
            old(self).wf(),
        ensures
            final(self).wf(),
            final(self).spec_depth() == old(self).spec_depth(),
            final(self).spec_next() == old(self).spec_next(),
            forall|h: Handle| final(self).stale(h) == old(self).stale(h),
            old(self).reachable(final(self)),
            match res {
                Ok(obj) => {
                    let old_e = old(self).view_map()[handle];
                    &&& old(self).check_spec(handle, interface, access)
                    &&& *obj == old_e.object
                    &&& (access == Access::Write ==> old_e.access == Access::Write)
                    &&& final(self).view_map() =~= old(self).view_map().insert(
                        handle,
                        Entry { object: *final(obj), ..old_e },
                    )
                }
                Err(Fault::WrongInterface { handle: h, expected, found }) => {
                    &&& h == handle
                    &&& expected@ == interface@
                    &&& old(self).visible(handle)
                    &&& found@ == old(self).view_map()[handle].interface@
                    &&& found@ != expected@
                    &&& !old(self).check_spec(handle, interface, access)
                    &&& final(self).view_map() =~= old(self).view_map()
                }
                Err(Fault::ReadOnly(h)) => {
                    &&& h == handle
                    &&& old(self).visible(handle)
                    &&& old(self).view_map()[handle].interface@ == interface@
                    &&& old(self).view_map()[handle].access == Access::Read
                    &&& access == Access::Write
                    &&& !old(self).check_spec(handle, interface, access)
                    &&& final(self).view_map() =~= old(self).view_map()
                }
                Err(fault) => {
                    &&& old(self).failed_lookup(handle, fault)
                    &&& !old(self).check_spec(handle, interface, access)
                    &&& final(self).view_map() =~= old(self).view_map()
                },
            },
    {
        proof {
            old(self).lemma_reachable_refl();
        }
        let idx = match self.visible_index(handle) {
            Ok(idx) => idx,
            Err(fault) => return Err(fault),
        };
        proof {
            self.lemma_update_object_forall(idx as int);
        }
        match &mut self.slots[idx] {
            None => vstd::pervasive::unreached(),
            Some(entry) => {
                if entry.interface != interface {
                    return Err(Fault::WrongInterface {
                        handle,
                        expected: interface.to_owned(),
                        found: entry.interface.to_owned(),
                    });
                }
                if access_lt(entry.access, access) {
                    return Err(Fault::ReadOnly(handle));
                }
                Ok(&mut entry.object)
            }
        }
    }

    /// Checks the handles one call names together, as Rust checks the borrows of one call: each
    /// by itself ([`Handles::check`]), and no overlapping byte extent of the same underlying
    /// object named twice when either use writes it.
    ///
    /// # Errors
    ///
    /// The first fault found, [`Fault::Aliased`] among them.
    pub fn borrow(
        &self,
        interface: &'static str,
        arguments: &[(Handle, Access)],
    ) -> (res: Result<(), Fault>)
        requires
            self.wf(),
        ensures
            res.is_ok() <==> self.borrow_spec(interface, arguments@),
            match res {
                Ok(()) => self.borrow_spec(interface, arguments@),
                Err(Fault::Aliased(h)) => exists|i: int, j: int|
                    0 <= i < j < arguments@.len()
                    && arguments@[j].0 == h
                    && self.handles_alias_spec(arguments@[i].0, arguments@[j].0)
                    && (arguments@[i].1 == Access::Write || arguments@[j].1 == Access::Write),
                Err(_) => !self.borrow_spec(interface, arguments@),
            },
    {
        let n = arguments.len();
        let mut index: usize = 0;
        while index < n
            invariant
                self.wf(),
                0 <= index <= n,
                n == arguments@.len(),
                forall|i: int| 0 <= i < index as int ==>
                    self.check_spec(#[trigger] arguments@[i].0, interface, arguments@[i].1),
                forall|i: int, j: int|
                    0 <= i < j < index as int
                        && self.handles_alias_spec(arguments@[i].0, arguments@[j].0) ==>
                        arguments@[i].1 == Access::Read && arguments@[j].1 == Access::Read,
            decreases n - index,
        {
            let (handle, access) = arguments[index];
            if let Err(fault) = self.check(handle, interface, access) {
                return Err(fault);
            }
            let (origin, extent) = match self.entry(handle) {
                Ok(e) => (e.origin, e.extent),
                Err(_) => vstd::pervasive::unreached(),
            };

            let mut other_idx: usize = 0;
            while other_idx < index
                invariant
                    self.wf(),
                    0 <= other_idx <= index < n,
                    n == arguments@.len(),
                    (handle, access) == arguments@[index as int],
                    self.check_spec(handle, interface, access),
                    origin == self.view_map()[handle].origin,
                    extent == self.view_map()[handle].extent,
                    forall|i: int| 0 <= i < index as int ==>
                        self.check_spec(#[trigger] arguments@[i].0, interface, arguments@[i].1),
                    forall|i: int, j: int|
                        0 <= i < j < index as int
                            && self.handles_alias_spec(arguments@[i].0, arguments@[j].0) ==>
                            arguments@[i].1 == Access::Read && arguments@[j].1 == Access::Read,
                    forall|k: int| 0 <= k < other_idx as int
                        && self.handles_alias_spec(arguments@[k].0, handle) ==>
                        arguments@[k].1 == Access::Read && access == Access::Read,
                decreases index - other_idx,
            {
                let (other, other_access) = arguments[other_idx];
                let (other_origin, other_extent) = match self.entry(other) {
                    Ok(e) => (e.origin, e.extent),
                    Err(_) => vstd::pervasive::unreached(),
                };
                let writes = matches!(access, Access::Write) || matches!(other_access, Access::Write);
                let aliases = other == handle
                    || (other_origin == origin && extent.overlaps(&other_extent));
                if aliases && writes {
                    proof {
                        assert(arguments@[other_idx as int].0 == other);
                        assert(arguments@[index as int].0 == handle);
                        assert(self.handles_alias_spec(other, handle));
                        assert(!self.no_derived_write_alias_spec(arguments@));
                    }
                    return Err(Fault::Aliased(handle));
                }
                other_idx += 1;
            }
            index += 1;
        }
        proof {
            assert(Self::no_write_alias_spec(arguments@)) by {
                assert forall|i: int, j: int|
                    0 <= i < arguments@.len() && 0 <= j < arguments@.len() && i != j
                        && arguments@[i].0 == arguments@[j].0
                    implies arguments@[i].1 == Access::Read && arguments@[j].1 == Access::Read by {
                    if i < j {
                        assert(self.handles_alias_spec(arguments@[i].0, arguments@[j].0));
                    } else {
                        assert(self.handles_alias_spec(arguments@[j].0, arguments@[i].0));
                    }
                };
            };
            assert(self.no_derived_write_alias_spec(arguments@)) by {
                assert forall|i: int, j: int|
                    0 <= i < arguments@.len() && 0 <= j < arguments@.len() && i != j
                        && self.handles_alias_spec(arguments@[i].0, arguments@[j].0)
                    implies arguments@[i].1 == Access::Read && arguments@[j].1 == Access::Read by {
                    if i < j {
                        assert(self.handles_alias_spec(arguments@[i].0, arguments@[j].0));
                    } else {
                        assert(self.handles_alias_spec(arguments@[j].0, arguments@[i].0));
                    }
                };
            };
        }
        Ok(())
    }

    /// Replaces the object named by a writable `handle` of `interface`, keeping everything else
    /// its entry records.
    ///
    /// # Errors
    ///
    /// As [`Handles::check`] for [`Access::Write`].
    pub fn rebind(
        &mut self,
        handle: Handle,
        interface: &'static str,
        mut object: T,
    ) -> (res: Result<T, Fault>)
        requires
            old(self).wf(),
        ensures
            final(self).wf(),
            final(self).spec_depth() == old(self).spec_depth(),
            final(self).spec_next() == old(self).spec_next(),
            forall|h: Handle| final(self).stale(h) == old(self).stale(h),
            old(self).reachable(final(self)),
            match res {
                Ok(prev) => {
                    let old_e = old(self).view_map()[handle];
                    &&& old(self).check_spec(handle, interface, Access::Write)
                    &&& old_e.access == Access::Write
                    &&& prev == old_e.object
                    &&& final(self).view_map() =~= old(self).view_map().insert(
                        handle,
                        Entry { object, ..old_e },
                    )
                }
                Err(_) => {
                    &&& !old(self).check_spec(handle, interface, Access::Write)
                    &&& final(self).view_map() =~= old(self).view_map()
                }
            },
    {
        match self.check_mut(handle, interface, Access::Write) {
            Ok(slot) => {
                core::mem::swap(slot, &mut object);
                Ok(object)
            }
            Err(fault) => Err(fault),
        }
    }

    /// Swaps the object behind `handle` inside the base (for shadow-compare lending/restoring),
    /// without altering anything else its entry records.
    ///
    /// # Errors
    ///
    /// [`Fault::NoHandle`] or [`Fault::Stale`] when `handle` names nothing the instance
    /// reaches.
    pub fn replace_object(&mut self, handle: Handle, mut object: T) -> (res: Result<T, Fault>)
        requires
            old(self).wf(),
        ensures
            final(self).wf(),
            final(self).spec_depth() == old(self).spec_depth(),
            final(self).spec_next() == old(self).spec_next(),
            forall|h: Handle| final(self).stale(h) == old(self).stale(h),
            old(self).reachable(final(self)),
            match res {
                Ok(prev) => {
                    let old_e = old(self).view_map()[handle];
                    &&& old(self).visible(handle)
                    &&& prev == old_e.object
                    &&& final(self).view_map() =~= old(self).view_map().insert(
                        handle,
                        Entry { object, ..old_e },
                    )
                }
                Err(fault) => {
                    &&& old(self).failed_lookup(handle, fault)
                    &&& final(self).view_map() =~= old(self).view_map()
                }
            },
    {
        proof {
            old(self).lemma_reachable_refl();
        }
        let idx = match self.visible_index(handle) {
            Ok(idx) => idx,
            Err(fault) => return Err(fault),
        };
        if let Some(entry) = &mut self.slots[idx] {
            core::mem::swap(&mut entry.object, &mut object);
        }
        proof {
            old(self).lemma_update_at(self, idx as int);
            assert forall|i: int| 0 <= i < old(self).slots@.len() implies #[trigger] refinement::cap(
                self.slots@[i],
            ) == refinement::cap(old(self).slots@[i]) by {}
            old(self).lemma_same_abstraction(self);
        }
        Ok(object)
    }

    /// Ends the instance's hold of an object it holds until it ends ([`Lifetime::Mount`]), and
    /// returns the object: the instance returns its loan. A handle lent for a call stays until
    /// its call returns, and one reborrowed stays until it comes back.
    pub fn release(&mut self, handle: Handle) -> (res: Option<T>)
        requires
            old(self).wf(),
        ensures
            final(self).wf(),
            final(self).spec_depth() == old(self).spec_depth(),
            final(self).spec_next() == old(self).spec_next(),
            old(self).reachable(final(self)),
            match res {
                Some(obj) => {
                    &&& old(self).visible(handle)
                    &&& old(self).view_map()[handle].term == Lifetime::Mount
                    &&& obj == old(self).view_map()[handle].object
                    &&& final(self).view_map() =~= old(self).view_map().remove(handle)
                    &&& final(self).stale(handle)
                    &&& forall|h: Handle| old(self).stale(h) && spec_number(h) != spec_number(handle)
                        ==> final(self).stale(h)
                }
                None => {
                    &&& (!old(self).visible(handle) || old(self).view_map()[handle].term != Lifetime::Mount)
                    &&& final(self).view_map() =~= old(self).view_map()
                    &&& forall|h: Handle| final(self).stale(h) == old(self).stale(h)
                }
            },
    {
        proof {
            old(self).lemma_reachable_refl();
        }
        let idx = match self.visible_index(handle) {
            Ok(idx) => idx,
            Err(_) => return None,
        };
        let releasable = match &self.slots[idx] {
            Some(entry) => is_mount(entry.term),
            None => false,
        };
        if !releasable {
            return None;
        }
        let entry = self.remove_slot(idx);
        proof {
            old(self).lemma_removed(self, handle, 0);
            old(self).lemma_free_abstraction(self, idx as int);
        }
        Some(entry.object)
    }

    /// The place of `handle` in the lent list.
    pub(super) fn lent_index(&self, handle: Handle) -> (k: usize)
        requires
            self.lent@.contains(handle),
        ensures
            k < self.lent@.len(),
            self.lent@[k as int] == handle,
    {
        let mut k: usize = 0;
        let len = self.lent.len();
        while k < len && self.lent[k] != handle
            invariant
                0 <= k <= len,
                len == self.lent@.len(),
                forall|j: int| 0 <= j < k ==> self.lent@[j] != handle,
                self.lent@.contains(handle),
            decreases len - k,
        {
            k += 1;
        }
        proof {
            assert(k < len) by {
                if k == len {
                    let j = choose|j: int| 0 <= j < len && self.lent@[j] == handle;
                    assert(self.lent@[j] != handle);
                }
            };
        }
        k
    }

    /// Takes an object the instance reaches out of the table, whatever its term: the base takes
    /// back what it lent (the outputs a model call returns to the base, the arguments a callee is
    /// done with).
    ///
    /// # Errors
    ///
    /// As [`Handles::check`] for [`Access::Read`].
    pub fn take(&mut self, handle: Handle, interface: &'static str) -> (res: Result<T, Fault>)
        requires
            old(self).wf(),
        ensures
            final(self).wf(),
            final(self).spec_depth() == old(self).spec_depth(),
            final(self).spec_next() == old(self).spec_next(),
            old(self).reachable(final(self)),
            match res {
                Ok(obj) => {
                    &&& old(self).visible(handle)
                    &&& old(self).view_map()[handle].interface@ == interface@
                    &&& obj == old(self).view_map()[handle].object
                    &&& final(self).view_map() =~= old(self).view_map().remove(handle)
                    &&& final(self).stale(handle)
                    &&& forall|h: Handle| old(self).stale(h) && spec_number(h) != spec_number(handle)
                        ==> final(self).stale(h)
                }
                Err(_) => {
                    &&& !old(self).check_spec(handle, interface, Access::Read)
                    &&& final(self).view_map() =~= old(self).view_map()
                    &&& forall|h: Handle| final(self).stale(h) == old(self).stale(h)
                }
            },
    {
        proof {
            old(self).lemma_reachable_refl();
        }
        let idx = match self.visible_index(handle) {
            Ok(idx) => idx,
            Err(fault) => return Err(fault),
        };
        let (found_interface, lent) = match &self.slots[idx] {
            Some(entry) => (entry.interface, is_call(entry.term)),
            None => vstd::pervasive::unreached(),
        };
        if found_interface != interface {
            return Err(Fault::WrongInterface {
                handle,
                expected: interface.to_owned(),
                found: found_interface.to_owned(),
            });
        }
        let ghost mut at: int = 0;
        if lent {
            let place = self.lent_index(handle);
            proof {
                at = place as int;
            }
            // Order-preserving: the frames of the lent list stay non-decreasing.
            let _ = self.lent.remove(place);
        }
        let entry = self.remove_slot(idx);
        proof {
            old(self).lemma_removed(self, handle, at);
            old(self).lemma_free_abstraction(self, idx as int);
        }
        Ok(entry.object)
    }
}

} // verus!
