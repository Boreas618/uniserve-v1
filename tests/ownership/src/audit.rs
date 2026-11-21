//! Defects of the UniServe audit (`specs/core-audit.md` §4) that the rules make unwritable.
//!
//! Each item is one finding, numbered as the audit numbers it; its doctests are the defect,
//! which does not compile, and the same code without the defect, which compiles and runs.

/// Finding 12: the daemon consumed the received bytes of a commit the `Connections` machine
/// refused, and started the response stream for them, so the client received a response body
/// without its head and the request ran twice.
///
/// Acting on committed request bytes takes a [`Delivered`], which only the machine constructs
/// and only for a commit it accepted. Starting a response for bytes the machine did not commit
/// therefore means forging one, whose fields are private (E0451):
///
/// ```compile_fail,E0451
/// use uniserve_core::connections::Delivered;
///
/// fn start_response(_: Delivered) {}
///
/// // The commit of these bytes was refused; the daemon starts their response anyway.
/// start_response(Delivered { connection: 1, offset: 0, bytes: b"GET / HTTP/1.1\r\n\r\n".to_vec() });
/// ```
///
/// Nor can the daemon go on to consume the bytes it handed the handler once it reported the
/// handler's commit, refused or not: the report consumed the call (E0382).
///
/// ```compile_fail,E0382
/// use uniserve_core::Machine;
/// use uniserve_core::connections::{Connections, Input, Output};
/// use uniserve_core::machine::drain;
///
/// fn consume(_: &[u8]) {}
///
/// let mut machine = Connections::new([0]);
/// machine.take(Input::Take { listener: 0 });
/// let Some(Output::Grant(grant)) = machine.next() else { panic!("no take granted") };
/// machine.take(grant.accepted(1));
/// machine.take(Input::Read { connection: 1, bytes: b"GET / HTTP/1.1\r\n\r\n".to_vec() });
/// machine.take(Input::AcceptStart { connection: 1, len: 18 });
/// for output in drain(&mut machine) {
///     if let Output::Call(call) = output {
///         machine.take(call.commit(18));
///         consume(call.bytes());
///     }
/// }
/// ```
///
/// Without the defect: the daemon acts only on the [`Delivered`] a commit yields. A commit that
/// answers a call of an engine lost before the answer arrived is refused, and yields none.
///
/// ```
/// use uniserve_core::Machine;
/// use uniserve_core::connections::{Connections, Input, Output};
/// use uniserve_core::machine::drain;
///
/// let mut machine = Connections::new([0]);
/// machine.take(Input::Take { listener: 0 });
/// let Some(Output::Grant(grant)) = machine.next() else { panic!("no take granted") };
/// machine.take(grant.accepted(1));
/// machine.take(Input::Read { connection: 1, bytes: b"GET / HTTP/1.1\r\n\r\n".to_vec() });
/// machine.take(Input::AcceptStart { connection: 1, len: 18 });
/// let call = drain(&mut machine)
///     .into_iter()
///     .find_map(|output| match output {
///         Output::Call(call) => Some(call),
///         _ => None,
///     })
///     .expect("the machine hands the unread bytes to the handler");
///
/// // The engine that ran the handler is lost and replaced before the handler's answer arrives.
/// machine.take(Input::LoseEngine);
/// machine.take(Input::RestartEngine);
/// drain(&mut machine);
/// let refusals = machine.refusals();
///
/// machine.take(call.commit(18));
/// let answered = drain(&mut machine);
/// assert!(matches!(answered.as_slice(), [Output::Fault(_)]), "{answered:?}");
/// assert_eq!(machine.refusals(), refusals + 1);
/// assert_eq!(machine.rx_off(1), 0);
/// ```
///
/// [`Delivered`]: uniserve_core::connections::Delivered
pub mod u12 {}
