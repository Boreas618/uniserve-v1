//! The cluster directory on the leader node's Storage Server: what every node reports of its
//! pages, and what Mooncake's master states of the store's, as a head reads the prefix hits of
//! chains of page keys (`Request::Hits`).
//!
//! Another node is a second server on the test's host, which reports to the leader's over its
//! TCP endpoint, or a peer connection the test makes itself; the master is a ZMQ publisher of
//! the test's that sends batches as Mooncake's master packs them.

use std::time::{Duration, Instant};

use ::storage::protocol::{Hits, Holding, NodeHits};
use ::storage::runtime::Medium;
use ::storage::{Client, Key};

use crate::PATIENCE;
use crate::server::{PEER_SECRET, Running, head, key, peer_head};
use crate::sessions::host_copy;

/// Settings that report every 20 ms to `directory`, the leader's server, or hold the directory
/// when `None`, subscribing to the master's publisher at `events`.
fn settings(directory: Option<&str>, events: Option<String>) -> ::storage::Settings {
    ::storage::Settings {
        server: ::storage::ServerSettings {
            directory: directory.map(|endpoint| endpoint.parse().unwrap()),
            directory_period_ms: 20,
            ..::storage::ServerSettings::default()
        },
        connector: events.map(|events| ::storage::connector::Settings {
            master: "127.0.0.1:1".parse().unwrap(),
            metadata: ::storage::connector::Metadata::P2pHandshake,
            transport: ::storage::connector::Transport::Tcp,
            device: String::new(),
            segment_gib: 0,
            events: Some(events.parse().unwrap()),
        }),
    }
}

/// Asks `head` for the hits of `chain` until `done` holds of them.
fn hits_until(head: &mut Client, chain: &[Key], done: impl Fn(&Hits) -> bool) -> Hits {
    let started = Instant::now();
    loop {
        let hits = head.hits(vec![chain.to_vec()]).unwrap().remove(0);
        if done(&hits) {
            return hits;
        }
        assert!(started.elapsed() < PATIENCE, "the hits were {hits:?}");
        std::thread::sleep(Duration::from_millis(10));
    }
}

/// A node's pages reach the leader's directory with its next report: a node whose buffer pool
/// caches key 7 on its device and holds its host copy states a hit of one page on both tiers,
/// none past the first page it lacks. Once its server ends, the connection it reported on
/// closes, and the leader forgets the node.
#[test]
fn a_node_s_pages_reach_the_leader_s_directory_until_its_connection_closes() {
    let leader = Running::with_settings(settings(None, None));
    peer_head(&leader.socket)
        .claim(::storage::Claimant::Head, 0, Vec::new(), Vec::new())
        .unwrap();
    let member = Running::with_settings(settings(Some(&leader.tcp), None));
    let (_engine, _schedulers, _opened, _parts) = host_copy(&member);

    let mut head = head(&leader.socket);
    let chain = [key(7), key(8), key(9)];
    // The host copy is committed once its store's copy ran, which a report may precede.
    let hits = hits_until(&mut head, &chain, |hits| {
        hits.nodes
            .iter()
            .any(|node| (node.device, node.host) == (1, 1))
    });
    assert_eq!(hits.nodes.len(), 1, "{hits:?}");
    assert_eq!(hits.store, 0);
    // A chain whose first page no node holds has no hit, whatever it holds after it.
    let later = head.hits(vec![vec![key(8), key(7)]]).unwrap();
    assert!(
        later[0]
            .nodes
            .iter()
            .all(|node| node.device == 0 && node.host == 0),
        "{later:?}"
    );

    drop(member);
    hits_until(&mut head, &chain, |hits| hits.nodes.is_empty());
}

/// A node's report replaces what it reported before, so the directory states what the node
/// last reported, however long ago: an entry a node no longer reports is gone at its next
/// report, and one reported once stays until then.
#[test]
fn a_report_replaces_what_its_node_reported_before() {
    let leader = Running::with_settings(settings(None, None));
    peer_head(&leader.socket)
        .claim(::storage::Claimant::Head, 0, Vec::new(), Vec::new())
        .unwrap();
    let mut peer = Client::connect_peer(&leader.tcp, "model", &PEER_SECRET).unwrap();
    let report = |peer: &mut Client, device: &[u8], host: &[u8]| {
        let holding = |tier, keys: &[u8]| Holding {
            tier,
            keys: keys.iter().copied().map(key).collect(),
            capacity: 8,
        };
        peer.report_holdings(
            "model".into(),
            "other".into(),
            vec![holding(Medium::Device, device), holding(Medium::Host, host)],
        )
        .unwrap();
    };
    let mut head = head(&leader.socket);
    let chain = vec![key(1), key(2), key(3)];
    let other = |hits: Vec<Hits>| {
        hits[0]
            .nodes
            .iter()
            .find(|node| node.node == "other")
            .cloned()
    };

    report(&mut peer, &[1], &[1, 2, 3]);
    assert_eq!(
        other(head.hits(vec![chain.clone()]).unwrap()),
        Some(NodeHits {
            node: "other".into(),
            device: 1,
            host: 3,
        })
    );
    report(&mut peer, &[1, 2], &[]);
    assert_eq!(
        other(head.hits(vec![chain]).unwrap()),
        Some(NodeHits {
            node: "other".into(),
            device: 2,
            host: 0,
        })
    );
}

/// The object key the Mooncake connector writes page `byte`'s part of heads `heads` under.
fn object(byte: u8, heads: &str) -> String {
    format!("evoserve_{}_{}_{heads}", key(byte).hex(), key(0xee).hex())
}

/// A batch of `events` (`stored` or `removed`, object key) as Mooncake's master packs it
/// (`mooncake-store/src/kv_event/kv_event_publisher.cpp`, with its legacy fields and the object
/// key): `[timestamp_ms, [event…], dp_rank]`.
fn batch(events: &[(&str, String)]) -> Vec<u8> {
    use rmp::encode::{write_array_len, write_map_len, write_nil, write_str, write_uint};

    let mut out = Vec::new();
    write_array_len(&mut out, 3).unwrap();
    write_uint(&mut out, 1_795_012_729_927).unwrap();
    write_array_len(&mut out, events.len() as u32).unwrap();
    for (index, (kind, object)) in events.iter().enumerate() {
        let legacy = if *kind == "stored" {
            "BlockStored"
        } else {
            "BlockRemoved"
        };
        write_map_len(&mut out, 8).unwrap();
        write_str(&mut out, "event_id").unwrap();
        write_uint(&mut out, index as u64 + 1).unwrap();
        write_str(&mut out, "event_type").unwrap();
        write_str(&mut out, kind).unwrap();
        write_str(&mut out, "type").unwrap();
        write_str(&mut out, legacy).unwrap();
        write_str(&mut out, "tenant_id").unwrap();
        write_str(&mut out, "default").unwrap();
        write_str(&mut out, "backend_id").unwrap();
        write_str(&mut out, "mooncake-test").unwrap();
        write_str(&mut out, "medium").unwrap();
        write_str(&mut out, "cpu").unwrap();
        write_str(&mut out, "object_key").unwrap();
        write_str(&mut out, object).unwrap();
        write_str(&mut out, "parent_hash").unwrap();
        write_nil(&mut out).unwrap();
    }
    write_uint(&mut out, 0).unwrap();
    out
}

/// Minimal pure-Rust ZMTP 3.0 NULL-security PUB server for testing `directory::events`.
struct TestZmtpPub {
    endpoint: String,
    sender: std::sync::mpsc::Sender<Vec<Vec<u8>>>,
}

impl TestZmtpPub {
    fn start() -> Self {
        use std::io::{Read as _, Write as _};

        let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        let endpoint = listener.local_addr().unwrap().to_string();
        let (sender, receiver) = std::sync::mpsc::channel::<Vec<Vec<u8>>>();
        let clients: std::sync::Arc<std::sync::Mutex<Vec<std::net::TcpStream>>> =
            std::sync::Arc::new(std::sync::Mutex::new(Vec::new()));

        let accepted = std::sync::Arc::clone(&clients);
        std::thread::spawn(move || {
            for incoming in listener.incoming() {
                let Ok(mut stream) = incoming else { break };
                let _ = stream.set_nodelay(true);
                let mut greeting = [0_u8; 64];
                greeting[0] = 0xFF;
                greeting[9] = 0x7F;
                greeting[10] = 3;
                greeting[12..16].copy_from_slice(b"NULL");
                if stream.write_all(&greeting).is_err() {
                    continue;
                }
                let mut peer = [0_u8; 64];
                if stream.read_exact(&mut peer).is_err() {
                    continue;
                }
                let mut ready = Vec::new();
                ready.push(5);
                ready.extend_from_slice(b"READY");
                ready.push(11);
                ready.extend_from_slice(b"Socket-Type");
                ready.extend_from_slice(&3_u32.to_be_bytes());
                ready.extend_from_slice(b"PUB");
                let _ = stream.write_all(&[0x04, ready.len() as u8]);
                let _ = stream.write_all(&ready);
                // Read client READY + subscription frame.
                let mut hdr = [0_u8; 2];
                if stream.read_exact(&mut hdr).is_err() {
                    continue;
                }
                let mut buf = vec![0_u8; usize::from(hdr[1])];
                if stream.read_exact(&mut buf).is_err() {
                    continue;
                }
                if stream.read_exact(&mut hdr).is_err() {
                    continue;
                }
                let mut sub = vec![0_u8; usize::from(hdr[1])];
                if stream.read_exact(&mut sub).is_err() {
                    continue;
                }
                accepted.lock().unwrap().push(stream);
            }
        });

        std::thread::spawn(move || {
            while let Ok(frames) = receiver.recv() {
                let mut encoded = Vec::new();
                for (index, frame) in frames.iter().enumerate() {
                    let more = u8::from(index + 1 < frames.len());
                    if frame.len() < 256 {
                        encoded.push(more);
                        encoded.push(frame.len() as u8);
                    } else {
                        encoded.push(more | 0x02);
                        encoded.extend_from_slice(&(frame.len() as u64).to_be_bytes());
                    }
                    encoded.extend_from_slice(frame);
                }
                let mut guard = clients.lock().unwrap();
                guard.retain_mut(|stream| stream.write_all(&encoded).is_ok());
            }
        });

        Self { endpoint, sender }
    }

    fn send(&self, frames: Vec<Vec<u8>>) {
        let _ = self.sender.send(frames);
    }
}

/// The directory subscribes to the master's object events: the pages whose objects the master
/// stored count as the store's hit, past them none, and a page whose every object the master
/// removed counts no more. A batch numbered below the last one is a master that restarted, whose
/// store holds nothing of what it held before.
#[test]
fn the_directory_follows_the_store_s_pages_by_the_master_s_object_events() {
    let publisher = TestZmtpPub::start();
    let leader = Running::with_settings(settings(None, Some(publisher.endpoint.clone())));
    let mut head = head(&leader.socket);
    let chain = [key(1), key(2), key(3)];
    let send = |sequence: u64, events: &[(&str, String)]| {
        publisher.send(vec![
            Vec::new(),
            sequence.to_be_bytes().to_vec(),
            batch(events),
        ]);
    };

    // The subscriber connects at its own pace: the master's events are published until the
    // directory has taken them, each batch a full statement of the two pages' objects.
    let stored = [
        ("stored", object(1, "0-2")),
        ("stored", object(1, "2-2")),
        ("stored", object(2, "0-4")),
    ];
    let started = Instant::now();
    let mut sequence = 0_u64;
    while head.hits(vec![chain.to_vec()]).unwrap()[0].store != 2 {
        assert!(started.elapsed() < PATIENCE, "the directory took no event");
        sequence += 1;
        send(sequence, &stored);
        std::thread::sleep(Duration::from_millis(50));
    }

    // One of page 1's two objects removed leaves it held; both removed, page 1 is gone and so
    // is the chain's hit, though page 2 stays.
    send(sequence + 1, &[("removed", object(1, "0-2"))]);
    std::thread::sleep(Duration::from_millis(100));
    assert_eq!(head.hits(vec![chain.to_vec()]).unwrap()[0].store, 2);
    send(sequence + 2, &[("removed", object(1, "2-2"))]);
    hits_until(&mut head, &chain, |hits| hits.store == 0);
    assert_eq!(head.hits(vec![vec![key(2)]]).unwrap()[0].store, 1);

    // A restarted master numbers its batches from 1 again.
    send(1, &[("stored", object(1, "0-4"))]);
    hits_until(&mut head, &[key(1), key(2)], |hits| hits.store == 1);
}
