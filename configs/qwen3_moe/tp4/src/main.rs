//! Qwen3 MoE over one TP4 replica, with the prefill chunk traded between time to first token and
//! time per output token by the controller `chunk`.

use std::time::Duration;

fn main() {
    chunk::register(chunk::Bounds {
        tpot: Duration::from_millis(50),
        ttft: Duration::from_secs(1),
        low: 512,
        high: 8192,
    });
}
