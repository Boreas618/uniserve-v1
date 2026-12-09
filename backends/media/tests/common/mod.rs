//! Shared fixture helpers used by both `tests/image.rs` and `tests/read.rs`.

/// One embedded case: its name, its media and its expected output.
pub(crate) type Embedded = (&'static str, &'static [u8], &'static [u8]);

/// Each manifest line's name, file and numeric fields, paired with its
/// embedded case; every case of the manifest is embedded and no other.
pub(crate) fn cases(manifest: &str, embedded: &[Embedded]) -> Vec<(Embedded, Vec<usize>)> {
    let cases: Vec<(Embedded, Vec<usize>)> = manifest
        .lines()
        .map(|line| {
            let fields: Vec<&str> = line.split_whitespace().collect();
            let case = *embedded
                .iter()
                .find(|(name, _, _)| *name == fields[0])
                .unwrap_or_else(|| panic!("the fixture case {} is not embedded", fields[0]));
            let values = fields[2..]
                .iter()
                .map(|value| value.parse().expect("a numeric field"))
                .collect();
            (case, values)
        })
        .collect();
    assert_eq!(
        cases.len(),
        embedded.len(),
        "the embedded cases are not the manifest's"
    );
    cases
}

/// The largest per-channel difference between two RGB24 buffers.
pub(crate) fn difference(actual: &[u8], expected: &[u8]) -> u8 {
    assert_eq!(actual.len(), expected.len());
    actual
        .iter()
        .zip(expected)
        .map(|(actual, expected)| actual.abs_diff(*expected))
        .max()
        .unwrap_or(0)
}
