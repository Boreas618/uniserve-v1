//! The host LANCZOS resampler against Pillow's reference outputs.
//!
//! The fixtures under `fixtures/resample/lanczos/` were written by `generate.py`
//! with the Pillow version its metadata pins. Each line of `cases.txt` names a
//! case and its extents; each case's input and expected output are raw bytes in
//! the layout `lanczos_resize` takes and returns.

// Always true in an integration test crate; it makes clippy treat the helpers
// below as test code, where a failed unwrap is the test's failure report.
#![cfg(test)]

use media::resample::lanczos_resize;

/// One embedded case: its name, its input and its expected output.
type Embedded = (&'static str, &'static [u8], &'static [u8]);

/// The case `$name` of the fixture kind `$kind`: `$name.in` and `$name.out`.
macro_rules! case {
    ($kind:literal, $name:literal) => {
        (
            $name,
            include_bytes!(concat!("fixtures/resample/", $kind, "/", $name, ".in")).as_slice(),
            include_bytes!(concat!("fixtures/resample/", $kind, "/", $name, ".out")).as_slice(),
        )
    };
}

const LANCZOS_MANIFEST: &str = include_str!("fixtures/resample/lanczos/cases.txt");
const LANCZOS: &[Embedded] = &[
    case!("lanczos", "upscale"),
    case!("lanczos", "downscale"),
    case!("lanczos", "aspect"),
    case!("lanczos", "wide"),
];

/// One case: its name, its numeric fields, its input and expected bytes.
struct Case {
    name: &'static str,
    fields: Vec<usize>,
    input: &'static [u8],
    expected: &'static [u8],
}

/// Each manifest line with its embedded files; every case of the manifest is
/// embedded and no other.
fn cases(manifest: &str, embedded: &[Embedded]) -> Vec<Case> {
    let cases: Vec<Case> = manifest
        .lines()
        .map(|line| {
            let fields: Vec<&str> = line.split_whitespace().collect();
            let (name, input, expected) = *embedded
                .iter()
                .find(|(name, _, _)| *name == fields[0])
                .unwrap_or_else(|| panic!("the fixture case {} is not embedded", fields[0]));
            Case {
                name,
                fields: fields[1..]
                    .iter()
                    .map(|value| value.parse().expect("a numeric field"))
                    .collect(),
                input,
                expected,
            }
        })
        .collect();
    assert_eq!(
        cases.len(),
        embedded.len(),
        "the embedded cases are not the manifest's"
    );
    cases
}

#[test]
fn lanczos_matches_pillow() {
    for case in cases(LANCZOS_MANIFEST, LANCZOS) {
        let (channels, height, width, out_height, out_width) = (
            case.fields[0],
            case.fields[1],
            case.fields[2],
            case.fields[3],
            case.fields[4],
        );
        assert_eq!(channels, 3, "Pillow resizes RGB images here");
        let actual = lanczos_resize(
            case.input,
            width as u32,
            height as u32,
            out_width as u32,
            out_height as u32,
        )
        .unwrap();
        assert_eq!(
            actual, case.expected,
            "lanczos case {} disagrees with Pillow",
            case.name
        );
    }
}
