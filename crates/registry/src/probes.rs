//! The core's fifth thing to every call (`specs/design.md` §9): probes.
//!
//! A probe is an implementation of `uniserve::probe::Probe` a package registers under its name.
//! Probes do not cover one another: every key registered under `Probe`, built-in or the
//! module's, is a probe of its own. When a registry is loaded the base asks each probe, for
//! every function it knows, whether the probe attaches to it ([`Probes::attach`]); from then on
//! each call of an attached function closes a span, which the base hands to every probe attached
//! to it ([`Probes::close`]).
//!
//! The functions a base knows are of three kinds, and each kind is observed its own way:
//!
//! | Function | Named | Observed |
//! | --- | --- | --- |
//! | A function of an interface | `Schedule::pick` ([`interface_functions`]) | The base makes the call and reads its clock before and after |
//! | Another function of a package | Its demangled symbol, `qwen3::model::DecoderLayer::forward` ([`Module::functions`]) | A copy of the module calls the base at its entry and exit ([`Module::probed`]) |
//! | A kernel | `kernel::<operator>`, `kernel::add_rms_norm` ([`kernel_function`]) | The graphs that launch it are captured again with a `range_marker` call at either side |
//!
//! A span's fields beyond its times and step (its request, queue, batch, tokens, record and
//! reference) are read by the probe through the base while `on_close` runs: the embedder's host
//! answers `Host::span_field` for the span it closes.

use std::collections::BTreeMap;

use uniserve::interface::Interface;
use uniserve::probe::{Function, Span};

use crate::Result;
use crate::registry::Registry;
use uniserve::host::Host;

/// The interface probes are registered under.
const PROBE: &str = "Probe";

/// The methods of `Probe` in their declaration order.
const ENABLED: u32 = 0;
const ON_CLOSE: u32 = 1;

/// The functions of the interface `I`: `Schedule::pick`, `Schedule::preempt`.
pub fn interface_functions<I: Interface + ?Sized>() -> impl Iterator<Item = Function> {
    I::METHODS
        .iter()
        .map(|method| Function::new(format!("{}::{method}", I::NAME), false))
}

/// The function of a kernel of `operator`: `kernel::add_rms_norm`. Its spans carry device time.
pub fn kernel_function(operator: &str) -> Function {
    Function::new(format!("kernel::{operator}"), true)
}

/// The probes a registry holds and the functions each attached to.
#[derive(Clone, Debug, Default)]
pub struct Probes {
    /// Every attached function's name, with the probes attached to it in key order.
    attached: BTreeMap<String, Vec<String>>,
}

impl Probes {
    /// Asks every probe `registry` holds whether it attaches to each of `functions`.
    ///
    /// # Errors
    ///
    /// What a probe's `enabled` fails with: the probe's package trapped or refused.
    pub fn attach<H: Host>(registry: &mut Registry<H>, functions: &[Function]) -> Result<Self> {
        let mut attached: BTreeMap<String, Vec<String>> = BTreeMap::new();

        for key in registry.keys(PROBE) {
            for function in functions {
                let enabled: bool = registry.call(PROBE, &key, ENABLED, &(function,))?;
                if enabled {
                    attached
                        .entry(function.name().to_owned())
                        .or_default()
                        .push(key.clone());
                }
            }
        }
        Ok(Self { attached })
    }

    /// Whether some probe attached to the function `function`.
    pub fn attached(&self, function: &str) -> bool {
        self.attached.contains_key(function)
    }

    /// The attached functions, by name.
    pub fn functions(&self) -> impl Iterator<Item = &str> {
        self.attached.keys().map(String::as_str)
    }

    /// The probes attached to some function, each once.
    pub fn probes(&self) -> Vec<&str> {
        let mut probes: Vec<&str> = self
            .attached
            .values()
            .flatten()
            .map(String::as_str)
            .collect();
        probes.sort_unstable();
        probes.dedup();
        probes
    }

    /// Hands `span`, a call of `function`, to every probe attached to it, in key order. The
    /// registry's host answers the span's fields while each `on_close` runs.
    ///
    /// # Errors
    ///
    /// The first failure of a probe; the probes after it still receive the span.
    pub fn close<H: Host>(
        &self,
        registry: &mut Registry<H>,
        function: &str,
        span: &Span,
    ) -> Result<()> {
        let Some(probes) = self.attached.get(function) else {
            return Ok(());
        };
        let mut first = Ok(());

        for key in probes {
            let closed = registry.call::<_, ()>(PROBE, key, ON_CLOSE, &(span,));
            if first.is_ok() {
                first = closed;
            }
        }
        first
    }
}
