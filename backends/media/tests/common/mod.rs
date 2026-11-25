//! The fixture cases the reading tests share: the image cases Pillow's reading
//! defines (`fixtures/read/images`, written by `fixtures/read/generate.py`),
//! which the image reader's tests (`tests/image.rs`) and the reading of a
//! request's conditions (`tests/read.rs`) both read.

// Each test crate includes this module and reads only part of it.
#![allow(dead_code)]

use media::ImageTransform;

/// One embedded case: its name, its media and its expected output.
pub(crate) type Embedded = (&'static str, &'static [u8], &'static [u8]);

/// The image case `$name`: its media file `$media` and its expected RGB24 rows
/// `$name.out`.
macro_rules! image_case {
    ($name:literal, $media:literal) => {
        (
            $name,
            include_bytes!(concat!("../fixtures/read/images/", $media)).as_slice(),
            include_bytes!(concat!("../fixtures/read/images/", $name, ".out")).as_slice(),
        )
    };
}

const IMAGE_MANIFEST: &str = include_str!("../fixtures/read/images/cases.txt");
const IMAGES: &[Embedded] = &[
    image_case!("pattern", "pattern.png"),
    image_case!("crop", "crop.png"),
    image_case!("same", "same.png"),
    image_case!("rotated", "rotated.jpeg"),
    image_case!("upside", "upside.jpeg"),
    image_case!("mirrored", "mirrored.jpeg"),
];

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

/// An image case: its media, the transform it is read with, the per-channel
/// bound of a lossy decoder (zero for a lossless one) and Pillow's rows.
pub(crate) struct ImageCase {
    pub(crate) name: &'static str,
    pub(crate) media: &'static [u8],
    pub(crate) transform: ImageTransform,
    pub(crate) tolerance: u8,
    pub(crate) expected: &'static [u8],
}

/// The image cases of the manifest:
/// `name file resized_w resized_h left top width height tolerance`.
pub(crate) fn image_cases() -> Vec<ImageCase> {
    cases(IMAGE_MANIFEST, IMAGES)
        .into_iter()
        .map(|((name, media, expected), values)| ImageCase {
            name,
            media,
            transform: ImageTransform {
                resized: (values[0] as u32, values[1] as u32),
                window: (
                    values[2] as u32,
                    values[3] as u32,
                    values[4] as u32,
                    values[5] as u32,
                ),
            },
            tolerance: values[6] as u8,
            expected,
        })
        .collect()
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
