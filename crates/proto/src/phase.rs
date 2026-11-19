//! What one call computes ([`Phase`]): the closed set of call kinds a request, a batch, a worker
//! group and a kernel's key name a call's work by, with the class each belongs to.

use serde::{Deserialize, Serialize};

/// The four classes a call's work falls in: context ingestion, token progress, media work and
/// background work.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum PhaseClass {
    /// Context ingestion: reads the request's inputs and writes the prefix cache.
    Context,
    /// Token progress.
    Token,
    /// Media work.
    Media,
    /// Latent preparation.
    Background,
}

/// Declares [`Phase`] and every table over it from one list: each phase's variant, its name (which
/// a kernel's key and the `phase` label of the statistics name it by) and its assembly class. A phase's place in the list
/// is its index into a table of [`Phase::COUNT`] entries and its id ([`Phase::id`]).
macro_rules! phases {
    ($($(#[$doc:meta])* $variant:ident = $name:literal, $class:ident;)*) => {
        /// What one call computes, at the granularity scheduling distinguishes: the one closed
        /// set the request, the batch and the worker group name a call's work by.
        #[derive(
            Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize,
        )]
        pub enum Phase {
            $($(#[$doc])* #[serde(rename = $name)] $variant,)*
        }

        impl Phase {
            /// Every phase, each at its [`Phase::index`].
            pub const ALL: [Phase; Phase::COUNT] = [$(Phase::$variant,)*];

            /// The number of phases: the length of a table with one entry per phase, such as
            /// `[u32; Phase::COUNT]`, which [`Phase::index`] indexes.
            pub const COUNT: usize = [$(Phase::$variant,)*].len();

            /// The phase's name ([`Phase::named`] reads it back).
            pub const fn name(self) -> &'static str {
                match self {
                    $(Phase::$variant => $name,)*
                }
            }

            /// The assembly class this phase belongs to.
            pub const fn class(self) -> PhaseClass {
                match self {
                    $(Phase::$variant => PhaseClass::$class,)*
                }
            }
        }
    };
}

phases! {
    TextEncode = "text_encoding", Context;
    VisionEncode = "vision_encoding", Context;
    LatentEncode = "latent_encoding", Context;
    Prefill = "prefill", Context;
    Decode = "decode", Token;
    Verify = "verify", Token;
    MediaRead = "media_read", Media;
    Denoise = "denoise", Media;
    VideoDecode = "video_decode", Media;
    AudioDecode = "audio_decode", Media;
    VideoEncode = "video_encode", Media;
    AudioEncode = "audio_encode", Media;
    Mux = "mux", Media;
    LatentPrepare = "latent_prepare", Background;
    /// A draft-cache refill: a prefill-class chunk of a decoding request, which the scheduler
    /// runs in place of its verification while its draft cache is behind.
    Refill = "refill", Context;
}

impl core::fmt::Display for Phase {
    /// The phase's name ([`Phase::name`]).
    fn fmt(&self, formatter: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        formatter.write_str(self.name())
    }
}

impl Phase {
    /// The phase's place in a table of [`Phase::COUNT`] entries: dense from zero, in the order
    /// of the declaration.
    pub const fn index(self) -> usize {
        self as usize
    }

    /// The phase named `name` ([`Phase::name`]); `None` for a name no phase has.
    pub fn named(name: &str) -> Option<Self> {
        Self::ALL.into_iter().find(|phase| phase.name() == name)
    }

    /// Whether a chunk of this phase writes the prefix cache. Only such a
    /// chunk draws on the prefill budget a warming epoch bounds.
    pub fn writes_prefix_cache(self) -> bool {
        matches!(self, Phase::Prefill | Phase::Refill)
    }

    /// Whether work of this phase is prefill work for batching: a prefill or a
    /// refill chunk, the work a decode step must not starve.
    pub fn is_prefill(self) -> bool {
        self.writes_prefix_cache()
    }
}
