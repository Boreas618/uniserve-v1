//! A KV policy that reads every handoff's pages from the prefill replica over Mooncake Transfer
//! Engine, whatever transports the two sides have, and every period moves each page of every
//! node one tier down: a device page to the node's host memory, a host page into Mooncake Store,
//! keeping the host copy.
//!
//! Its handoff state reads the `pulled` count another KV policy's handoff hook saves
//! (`program-kv`), so it is restored from that policy's state.

use serde::{Deserialize, Serialize};
use uniserve::kv::{Handoff, KvPolicy, Level, Location, Move, Path, Medium, Tiering, Transport, log};
use uniserve::register;

#[derive(Deserialize)]
struct Args {}

#[derive(Default, Deserialize, Serialize)]
struct Read {
    /// Handoffs another policy served by a pull, carried over in its state.
    #[serde(default)]
    pulled: u64,
    /// Handoffs this policy responded to.
    #[serde(default)]
    reads: u64,
}

#[derive(Default, Deserialize, Serialize)]
struct Lower {}

#[derive(Default, Deserialize, Serialize)]
struct Policy {
    handoff: Read,
    tiering: Lower,
}

impl KvPolicy for Policy {
    fn configure(&mut self, args: &[u8]) -> Result<(), String> {
        let _: Args = serde_json::from_slice(args).map_err(|error| error.to_string())?;
        *self = Self::default();
        Ok(())
    }

    fn handoff(&mut self, _: &Handoff) -> Path {
        self.handoff.reads += 1;
        log(
            Level::Info,
            &format!(
                "read {} after {} pulls",
                self.handoff.reads, self.handoff.pulled
            ),
        );
        Path::Read(Transport::Mooncake)
    }

    fn tiering(&mut self, tiering: &Tiering) -> Vec<Move> {
        let mut moves = Vec::new();
        for (node, held) in tiering.directory.nodes.iter().enumerate() {
            for holding in &held.tiers {
                let to = match holding.tier {
                    Medium::Device => Medium::Host,
                    Medium::Host => Medium::Store,
                    Medium::Store => continue,
                };
                moves.extend(holding.keys.iter().map(|&key| Move {
                    key,
                    from: Location {
                        node,
                        tier: holding.tier,
                    },
                    to: Location { node, tier: to },
                    copy: true,
                }));
            }
        }
        log(
            Level::Info,
            &format!(
                "{} move(s) over {} node(s)",
                moves.len(),
                tiering.directory.nodes.len()
            ),
        );
        moves
    }

    fn save(&self) -> Result<Vec<u8>, String> {
        serde_json::to_vec(self).map_err(|error| error.to_string())
    }

    fn restore(&mut self, state: &[u8]) -> Result<(), String> {
        *self = serde_json::from_slice(state).map_err(|error| error.to_string())?;
        Ok(())
    }
}

fn main() {
    register::kv(Policy::default());
}
