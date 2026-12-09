//! Named observable checks and statistics for a run or media artifact.

use std::collections::BTreeMap;

use serde_json::{Map, Value, json};

/// Named observable checks and statistics.
#[derive(Debug, Clone, Default)]
pub struct Validation {
    checks: BTreeMap<String, bool>,
    statistics: Map<String, Value>,
}

impl Validation {
    /// A validation of `checks` alone.
    pub fn of(checks: impl IntoIterator<Item = (&'static str, bool)>) -> Self {
        Self {
            checks: checks
                .into_iter()
                .map(|(name, ok)| (name.to_owned(), ok))
                .collect(),
            ..Self::default()
        }
    }

    pub fn add_check(&mut self, name: impl Into<String>, ok: bool) {
        self.checks.insert(name.into(), ok);
    }

    pub fn add_stat(&mut self, name: impl Into<String>, value: impl Into<Value>) {
        self.statistics.insert(name.into(), value.into());
    }

    pub fn into_checks(self) -> BTreeMap<String, bool> {
        self.checks
    }

    /// Whether at least one check exists and every check passes.
    pub fn valid(&self) -> bool {
        !self.checks.is_empty() && self.checks.values().all(|ok| *ok)
    }

    /// Combines two validations whose check names do not overlap; `other`'s
    /// statistics win on a repeated key.
    ///
    /// # Errors
    ///
    /// When the two share a check name.
    pub fn merged(mut self, other: Self) -> anyhow::Result<Self> {
        let overlap: Vec<&String> = other
            .checks
            .keys()
            .filter(|name| self.checks.contains_key(*name))
            .collect();
        anyhow::ensure!(
            overlap.is_empty(),
            "duplicate validation checks: {}",
            overlap
                .iter()
                .map(|name| name.as_str())
                .collect::<Vec<_>>()
                .join(", ")
        );
        self.checks.extend(other.checks);
        self.statistics.extend(other.statistics);
        Ok(self)
    }

    pub fn to_value(&self) -> Value {
        json!({
            "valid": self.valid(),
            "checks": self.checks,
            "statistics": self.statistics,
        })
    }
}
