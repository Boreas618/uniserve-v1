//! A KV policy: at a handoff it pulls the full pages from the nearest tier that holds them all
//! and otherwise pushes them; every period it demotes each node's least recently used device
//! pages above its watermark to the node's host memory.

use serde::{Deserialize, Serialize};
use uniserve::kv::{Found, Handoff, KvPolicy, Location, Move, Path, Medium, Tiering, Transport};
use uniserve::register;

#[derive(Deserialize)]
struct Args {
    /// The share of a node's device pages above which the tiering hook demotes.
    watermark: f64,
}

#[derive(Default, Deserialize, Serialize)]
struct Nearest {
    /// Handoffs served by a pull.
    pulled: u64,
}

#[derive(Default, Deserialize, Serialize)]
struct Demote {
    watermark: f64,
}

#[derive(Default, Deserialize, Serialize)]
struct Policy {
    handoff: Nearest,
    tiering: Demote,
}

impl KvPolicy for Policy {
    fn configure(&mut self, args: &[u8]) -> Result<(), String> {
        let args: Args = serde_json::from_slice(args).map_err(|error| error.to_string())?;
        self.handoff = Nearest { pulled: 0 };
        self.tiering = Demote {
            watermark: args.watermark,
        };
        Ok(())
    }

    fn handoff(&mut self, handoff: &Handoff) -> Path {
        let mut found: Vec<&Found> = handoff
            .found
            .iter()
            .filter(|found| found.pages >= handoff.pages && found.tier != Medium::Device)
            .collect();
        found.sort_by_key(|found| found.tier);

        // The tail and any recurrent state are pushed by the Storage Server either way; the
        // full pages are pulled where a tier holds them all.
        if let Some(found) = found.first() {
            self.handoff.pulled += 1;
            return Path::Pull(found.tier);
        }
        Path::Push(
            handoff
                .transports
                .first()
                .copied()
                .unwrap_or(Transport::Nixl),
        )
    }

    fn tiering(&mut self, tiering: &Tiering) -> Vec<Move> {
        let mut moves = Vec::new();
        for (node, held) in tiering.directory.nodes.iter().enumerate() {
            for holding in held
                .tiers
                .iter()
                .filter(|holding| holding.tier == Medium::Device)
            {
                let keep = (holding.capacity as f64 * self.tiering.watermark) as usize;
                let excess = holding.keys.len().saturating_sub(keep);

                // Least recently used first.
                moves.extend(holding.keys[..excess].iter().map(|&key| Move {
                    key,
                    from: Location {
                        node,
                        tier: Medium::Device,
                    },
                    to: Location {
                        node,
                        tier: Medium::Host,
                    },
                    copy: false,
                }));
            }
        }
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
