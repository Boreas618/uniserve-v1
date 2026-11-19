//! What a program crate starts from: `use scheduling::prelude::*;`.
//!
//! The [`Program`] trait and its [`export!`] macro, the KV program's input and output, durations
//! and instants, serde's derives (a program crate depends on `serde` itself, which the derives
//! expand to), and the `log` crate's macros, whose records reach the host.

pub use log::{debug, error, info, trace, warn};
pub use serde::{Deserialize, Serialize};

pub use crate::export;
pub use crate::kv::{
    Directory, Found, Handoff, Holding, Key, Kv, Location, Move, Node, Path, Tier, Tiering,
    Transport,
};
pub use crate::program::Program;
pub use crate::time::{Duration, Instant, hours, millis, mins, secs};
