//! Diagnostic formatting of refused [`DeviceInput`] operations in the process's names (stream
//! handles, ranks, ranges, points, leases, arena units, and table entries).

use hlse_core::device::DeviceInput;

use super::ranges::RangeRegistry;
use super::{DeviceMonitor, UNTRACKED_STREAM};
use crate::trace::Range;

impl DeviceMonitor {
    /// Formats the refused operation `input` named `op`, in the memory trace's terms and the
    /// process's names: streams, ranks, ranges, units, and table entries resolve in O(1) via the
    /// ledger's reverse tables, while active points and leases resolve from their live maps.
    pub(super) fn describe(&self, ranges: &RangeRegistry, op: &str, input: &DeviceInput) -> String {
        let stream = |id: usize| -> String {
            if id == UNTRACKED_STREAM {
                return "untracked".to_owned();
            }
            self.streams
                .stream_handle(id)
                .map_or_else(|| format!("#{id}"), |handle| format!("{handle:#x}"))
        };
        let range = |id: usize| -> String {
            ranges
                .key(id)
                .map_or_else(|| format!("#{id}"), |key| key.to_string())
        };
        let rank = |id: usize| -> String {
            self.ranks
                .key(id)
                .map_or_else(|| format!("#{id}"), |key| key.to_string())
        };
        let point = |id: usize| -> String {
            self.streams
                .find_point_by_model(id)
                .map_or_else(|| format!("#{id}"), |point| point.to_string())
        };
        let lease = |id: usize| -> String {
            self.leases
                .iter()
                .find(|&(_, &(model, _))| model == id)
                .map_or_else(|| format!("#{id}"), |(lease, _)| lease.to_string())
        };
        let unit = |id: usize| -> String {
            self.tables.unit_addr(id).map_or_else(
                || format!("#{id}"),
                |address| Range::Address(address).to_string(),
            )
        };
        let entry = |id: usize| -> String {
            self.tables.entry_key(id).map_or_else(
                || format!("#{id}"),
                |(handle, arena, class, slot, position)| {
                    format!(
                        "{handle:#x}/{}/{class}.{slot}.{position}",
                        Range::Address(arena)
                    )
                },
            )
        };
        let flag = u8::from;

        match *input {
            DeviceInput::Issue {
                stream: s,
                rank: r,
                batch,
                range: x,
                write,
                fill,
                moved,
                lease: l,
                tables,
            } => format!(
                "{op} s={} rank={} batch={batch} range={} w={} fill={} move={} lease={} tables={}",
                stream(s),
                r.map_or_else(|| "-".to_owned(), rank),
                range(x),
                flag(write),
                flag(fill),
                flag(moved),
                l.map_or_else(|| "-".to_owned(), lease),
                flag(tables),
            ),
            DeviceInput::Record { stream: s } => format!("{op} s={}", stream(s)),
            DeviceInput::Wait {
                stream: s,
                point: p,
            } => format!("{op} s={} p={}", stream(s), point(p)),
            DeviceInput::Pass { stream: s } => format!("{op} s={}", stream(s)),
            DeviceInput::Lose { stream: s } => format!("{op} s={}", stream(s)),
            DeviceInput::Observe { point: p } => format!("{op} p={}", point(p)),
            DeviceInput::Report { rank: r, batch } => {
                format!("{op} rank={} batch={batch}", rank(r))
            }
            DeviceInput::Grant { range: x } => format!("{op} range={}", range(x)),
            DeviceInput::Return { lease: l } => format!("{op} l={}", lease(l)),
            DeviceInput::Map { range: x }
            | DeviceInput::Release { range: x }
            | DeviceInput::Unmap { range: x }
            | DeviceInput::Remap { range: x }
            | DeviceInput::Place { range: x } => format!("{op} range={}", range(x)),
            DeviceInput::SetEntry { entry: e, unit: u } => format!(
                "{op} e={} unit={}",
                entry(e),
                u.map_or_else(|| "-".to_owned(), unit)
            ),
            DeviceInput::GiveBack { unit: u } | DeviceInput::Grow { unit: u } => {
                format!("{op} unit={}", unit(u))
            }
            DeviceInput::ForgetPoint { point: p } => format!("{op} p={}", point(p)),
            DeviceInput::AddRank => format!("{op} rank"),
            DeviceInput::AddRange { direct } => format!("{op} direct={}", flag(direct)),
            DeviceInput::AddReadOnlyRange { direct } => {
                format!("{op} ro_direct={}", flag(direct))
            }
            DeviceInput::AddGuardRange => format!("{op} guard"),
            DeviceInput::AddUnit => format!("{op} unit"),
            DeviceInput::AddEntry { stream: s } => format!("{op} s={}", stream(s)),
            DeviceInput::AddStream => format!("{op} stream"),
        }
    }
}
