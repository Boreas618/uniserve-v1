//! Minimal-churn prefill/decode role assignment for Dynamo's planner.

use std::collections::BTreeMap;

/// What Dynamo reaches a replica as.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Role {
    Prefill,
    Decode,
    Mixed,
}

/// Assigns `prefill` and `decode` worker counts (`-1` keeps current count) over `current`
/// replicas with minimal role transitions.
pub fn assign(
    current: &BTreeMap<u32, Role>,
    prefill: i64,
    decode: i64,
) -> BTreeMap<u32, Role> {
    let count = |role| current.values().filter(|&&have| have == role).count();
    let wanted = |stated: i64, role| usize::try_from(stated).unwrap_or_else(|_| count(role));
    let (prefill, decode) = counts(
        current.len(),
        wanted(prefill, Role::Prefill),
        wanted(decode, Role::Decode),
    );

    let mut assigned: BTreeMap<u32, Role> = current
        .keys()
        .map(|&number| (number, Role::Mixed))
        .collect();
    let take = |role: Role, other: Role, wanted: usize, assigned: &mut BTreeMap<u32, Role>| {
        let mut taken = 0;
        for preferred in [role, Role::Mixed, other] {
            for (&number, &have) in current {
                if taken == wanted {
                    return;
                }
                if have == preferred && assigned[&number] == Role::Mixed {
                    assigned.insert(number, role);
                    taken += 1;
                }
            }
        }
    };
    let first = if count(Role::Prefill) >= count(Role::Decode) {
        [
            (Role::Prefill, Role::Decode, prefill),
            (Role::Decode, Role::Prefill, decode),
        ]
    } else {
        [
            (Role::Decode, Role::Prefill, decode),
            (Role::Prefill, Role::Decode, prefill),
        ]
    };
    for (role, other, wanted) in first {
        take(role, other, wanted, &mut assigned);
    }
    assigned
}

fn counts(replicas: usize, prefill: usize, decode: usize) -> (usize, usize) {
    if prefill + decode <= replicas {
        return (prefill, decode);
    }
    let share = replicas as f64 * prefill as f64 / (prefill + decode) as f64;
    let mut prefills = share.round() as usize;
    let floor = usize::from(prefill > 0).min(replicas);
    let ceiling = replicas - usize::from(decode > 0).min(replicas - floor);
    prefills = prefills.clamp(floor, ceiling);
    (prefills, replicas - prefills)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn parse_roles(text: &str) -> BTreeMap<u32, Role> {
        text.chars()
            .zip(0u32..)
            .map(|(c, n)| {
                let r = match c {
                    'p' => Role::Prefill,
                    'd' => Role::Decode,
                    _ => Role::Mixed,
                };
                (n, r)
            })
            .collect()
    }

    #[test]
    fn assign_minimizes_role_churn() {
        assert_eq!(assign(&parse_roles("mmmm"), 1, 2), parse_roles("pddm"));
        assert_eq!(assign(&parse_roles("pddd"), 2, 2), parse_roles("pddp"));
        assert_eq!(assign(&parse_roles("ppdd"), 1, 3), parse_roles("pddd"));
        assert_eq!(assign(&parse_roles("mmmm"), 3, 9), parse_roles("pddd"));
        assert_eq!(assign(&parse_roles("pdmm"), -1, 3), parse_roles("pddd"));
        assert_eq!(assign(&parse_roles("pd"), 0, 0), parse_roles("mm"));
    }
}
