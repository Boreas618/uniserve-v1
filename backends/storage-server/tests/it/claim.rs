//! The daemon's client of a Storage Server: one deployment's claim, which
//! lasts while the client lives and crosses to another process with its
//! connection.

use ::storage::protocol::{ErrorKind, Request, Response, Role, VERSIONS};
use ::storage::{ClaimClient, ClaimSnapshot, Claimant, Error, Mode};
use service::{Checkpointable, FdTable};

use crate::server::{Running, epoch_worker, key, scope};

/// An epoch that claims the scopes it holds already keeps the claim held;
/// a further epoch claims under the same token; and a second head is
/// refused while the claim's client lives.
#[test]
fn a_claim_lasts_as_long_as_its_client_and_holds_every_epoch() {
    let server = Running::with_children(None);
    let mut claim = ClaimClient::connect(&server.socket, "model").unwrap();

    let token = claim
        .claim(Claimant::Head, 1, vec![scope("text", 0)], Vec::new())
        .unwrap();
    let again = claim
        .claim(Claimant::Head, 1, vec![scope("text", 0)], Vec::new())
        .unwrap();
    assert_eq!(again, token);

    // The scopes of an epoch are compared whatever their order.
    let scopes = vec![scope("text", 1), scope("text", 0)];
    let second = claim
        .claim(Claimant::Head, 2, scopes.clone(), Vec::new())
        .unwrap();
    assert_eq!(second, token);
    let reordered = scopes.into_iter().rev().collect();
    assert_eq!(
        claim
            .claim(Claimant::Head, 2, reordered, Vec::new())
            .unwrap(),
        token
    );

    // Another daemon cannot take the deployment while this claim lives.
    let mut rival = ClaimClient::connect(&server.socket, "model").unwrap();
    match rival.claim(Claimant::Head, 3, vec![scope("text", 0)], Vec::new()) {
        Err(Error::Server {
            kind: ErrorKind::Claimed,
            ..
        }) => {}
        other => panic!("a second head claimed the deployment: {other:?}"),
    }

    // A worker of a claimed epoch that states the claim's token is the head's; one of an epoch
    // the head never claimed reaches nothing.
    let mut rank = epoch_worker(&server.socket, scope("text", 0), 2, token);
    let (found, _) = rank.get(vec![key(1)], Mode::Read, Vec::new()).unwrap();
    assert_eq!(found.missing, vec![key(1)]);
    let mut unclaimed = epoch_worker(&server.socket, scope("text", 0), 4, token);
    match unclaimed.get(vec![key(1)], Mode::Read, Vec::new()) {
        Err(Error::Server {
            kind: ErrorKind::Invalid,
            ..
        }) => {}
        other => panic!("a worker of an epoch the head never claimed was served: {other:?}"),
    }
}

/// A claim passed to another process goes on over the same connection: the
/// server sees the same head, so the successor claims further epochs under
/// the same token, and what the claim knew of its epochs crosses with it.
#[test]
fn a_claim_crosses_to_a_successor_with_its_connection() {
    let server = Running::with_children(None);
    let mut claim = ClaimClient::connect(&server.socket, "model").unwrap();
    let token = claim
        .claim(Claimant::Head, 1, vec![scope("text", 0)], Vec::new())
        .unwrap();

    let mut fds = FdTable::new();
    let snap = claim.checkpoint(&mut fds).unwrap();
    assert_eq!(snap.claim, Some(token));

    // The state crosses a process boundary as bytes alongside the fd table.
    let bytes = serde_json::to_vec(&snap).unwrap();
    let snap: ClaimSnapshot = serde_json::from_slice(&bytes).unwrap();
    let mut successor = <ClaimClient as Checkpointable>::restore(snap, &mut fds, &()).unwrap();
    assert_eq!(successor.deployment(), "model");

    // The epoch the predecessor claimed is held, and a new one claims under
    // the same token, which a new head would not be given.
    let held = successor
        .claim(Claimant::Head, 1, vec![scope("text", 0)], Vec::new())
        .unwrap();
    assert_eq!(held, token);
    let next = successor
        .claim(Claimant::Head, 2, vec![scope("text", 0)], vec![1])
        .unwrap();
    assert_eq!(next, token);

    let usage = successor.usage().unwrap();
    assert!(usage.quotas.is_empty(), "{:?}", usage.quotas);
    let peer = successor.status().unwrap().endpoints.peer;
    assert_eq!(peer.map(|peer| peer.to_string()), Some(server.tcp.clone()));
}

/// A claim that crossed from an image of an older storage protocol moves to a connection of this
/// build's newest one: the server makes the new connection the head at once, with the claim's
/// token, its epochs and the processes that state the token unchanged, and ends the connection
/// that held the claim once it wrote what it owed it.
#[test]
fn a_claim_moves_to_a_connection_of_the_newest_protocol_with_its_token_and_epochs() {
    let server = Running::with_children(None);
    let mut claim = ClaimClient::connect(&server.socket, "model").unwrap();
    let token = claim
        .claim(Claimant::Head, 1, vec![scope("text", 0)], Vec::new())
        .unwrap();
    let mut rank = epoch_worker(&server.socket, scope("text", 0), 1, token);

    // The image that first claimed the node spoke an older version: its snapshot states it.
    let mut fds = FdTable::new();
    let mut snap = claim.checkpoint(&mut fds).unwrap();
    snap.version = VERSIONS.newest() - 1;
    let mut successor = <ClaimClient as Checkpointable>::restore(snap, &mut fds, &()).unwrap();
    assert_eq!(successor.version(), VERSIONS.newest() - 1);

    assert_eq!(
        successor.upgrade(&server.socket).unwrap(),
        Some(VERSIONS.newest())
    );
    assert_eq!(successor.version(), VERSIONS.newest());
    // Speaking the newest version already, the claim stays where it is.
    assert_eq!(successor.upgrade(&server.socket).unwrap(), None);

    // The new connection holds the claim under the same token: the epoch it holds stays held, a
    // further epoch is claimed under the token, and the worker that states it is still served.
    assert_eq!(
        successor
            .claim(Claimant::Head, 1, vec![scope("text", 0)], Vec::new())
            .unwrap(),
        token
    );
    assert_eq!(
        successor
            .claim(Claimant::Head, 2, vec![scope("text", 0)], Vec::new())
            .unwrap(),
        token
    );
    let (found, _) = rank.get(vec![key(1)], Mode::Read, Vec::new()).unwrap();
    assert_eq!(found.missing, vec![key(1)]);

    // The claim is held by a connected head: no other head takes the deployment.
    let mut rival = ClaimClient::connect(&server.socket, "model").unwrap();
    match rival.claim(Claimant::Head, 3, vec![scope("text", 0)], Vec::new()) {
        Err(Error::Server {
            kind: ErrorKind::Claimed,
            ..
        }) => {}
        other => panic!("a second head claimed a moved claim: {other:?}"),
    }
}

/// Only the claim's holder moves it: a connection stating another token takes nothing over, and
/// the claim stays with the connection that holds it.
#[test]
fn a_claim_is_taken_over_only_by_its_token() {
    let server = Running::with_children(None);
    let mut claim = ClaimClient::connect(&server.socket, "model").unwrap();
    let token = claim
        .claim(Claimant::Head, 1, vec![scope("text", 0)], Vec::new())
        .unwrap();

    let mut taking = ::storage::Client::connect(
        &server.socket,
        Role::Head {
            deployment: "model".to_owned(),
            epoch: 0,
            generation: 0,
            claim: None,
        },
    )
    .unwrap();
    let mut forged = token;
    forged.0[0] ^= 1;
    match taking.call(&Request::TakeClaim { claim: forged }, &[]) {
        Ok((
            Response::Error {
                kind: ErrorKind::Invalid,
                ..
            },
            _,
        )) => {}
        other => panic!("a forged token took the claim over: {other:?}"),
    }
    assert_eq!(
        claim
            .claim(Claimant::Head, 2, vec![scope("text", 0)], Vec::new())
            .unwrap(),
        token
    );
}
