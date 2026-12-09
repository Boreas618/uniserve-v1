//! The image reader: what an image input decodes to, in the calling process
//! and in every build of the crate, the `ffmpeg` feature or not.
//!
//! The formats read are those OpenAI's image inputs accept: PNG, JPEG, WebP
//! and GIF, of which an animated GIF's first frame is read. Pillow's reading
//! defines the expected rows of the fixture cases (`common`, and the PNG
//! container fixtures under `fixtures/read/images/png`); a lossless format's
//! expected rows are the pixels it was encoded from.

// Always true in an integration test crate; it makes clippy treat the helpers
// below as test code, where a failed unwrap is the test's failure report.
#![cfg(test)]

mod common;

use common::{Embedded, cases, difference};
use media::probe::{ImageFacts, probe_image, readable};
use media::{Error, ImageTransform, read_image};

/// The image case `$name`: its media file `$media` and its expected RGB24 rows
/// `$name.out`.
macro_rules! image_case {
    ($name:literal, $media:literal) => {
        (
            $name,
            include_bytes!(concat!("fixtures/read/images/", $media)).as_slice(),
            include_bytes!(concat!("fixtures/read/images/", $name, ".out")).as_slice(),
        )
    };
}

const IMAGE_MANIFEST: &str = include_str!("fixtures/read/images/cases.txt");
const IMAGES: &[Embedded] = &[
    image_case!("pattern", "pattern.png"),
    image_case!("crop", "crop.png"),
    image_case!("same", "same.png"),
    image_case!("rotated", "rotated.jpeg"),
    image_case!("upside", "upside.jpeg"),
    image_case!("mirrored", "mirrored.jpeg"),
];

/// An image case: its media, the transform it is read with, the per-channel
/// bound of a lossy decoder (zero for a lossless one) and Pillow's rows.
struct ImageCase {
    name: &'static str,
    media: &'static [u8],
    transform: ImageTransform,
    tolerance: u8,
    expected: &'static [u8],
}

/// The image cases of the manifest:
/// `name file resized_w resized_h left top width height tolerance`.
fn image_cases() -> Vec<ImageCase> {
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

/// The PNG container case `$name` under `fixtures/read/images/png/`: its PNG
/// file and the expected RGB24 rows, `[height, width, 3]` (`$name.in`).
macro_rules! converted {
    ($name:literal) => {
        (
            $name,
            include_bytes!(concat!("fixtures/read/images/png/", $name, ".png")).as_slice(),
            include_bytes!(concat!("fixtures/read/images/png/", $name, ".in")).as_slice(),
        )
    };
}

/// PNG containers. With 8-bit samples and transparency: an RGBA image, a
/// luminance image with alpha and a palette image whose `tRNS` chunk makes
/// entries transparent. With 16-bit samples: a luminance image, one whose
/// `tRNS` chunk keys a gray level transparent, an RGB image, a luminance image
/// with alpha and an RGBA image.
const CONVERTED: &[Embedded] = &[
    converted!("rgba"),
    converted!("gray_alpha"),
    converted!("palette"),
    converted!("gray16"),
    converted!("gray16_key"),
    converted!("rgb16"),
    converted!("gray_alpha16"),
    converted!("rgba16"),
];

/// The per-channel bound of a JPEG's decode against the pixels it was encoded
/// from at full quality: the bound the fixture cases hold a JPEG decode to
/// against Pillow's.
const JPEG_TOLERANCE: u8 = 8;

/// A raster of four flat colors, one to each 8-by-8 block of a 16-by-16 image,
/// so a lossy encoder's blocks hold one color each.
fn blocks() -> image::RgbImage {
    const COLORS: [[u8; 3]; 4] = [[200, 30, 40], [20, 160, 60], [30, 50, 210], [250, 250, 250]];
    image::RgbImage::from_fn(16, 16, |x, y| {
        image::Rgb(COLORS[(y / 8 * 2 + x / 8) as usize])
    })
}

/// `raster` encoded as `format` by the `image` crate's encoder: lossless for
/// PNG, WebP (its lossless encoder) and GIF (a raster of at most 256 colors
/// keeps its exact palette), at full quality for JPEG.
fn encoded(raster: &image::RgbImage, format: image::ImageFormat) -> Vec<u8> {
    let mut out = std::io::Cursor::new(Vec::new());
    match format {
        image::ImageFormat::Jpeg => {
            image::codecs::jpeg::JpegEncoder::new_with_quality(&mut out, 100)
                .encode_image(raster)
                .unwrap();
        }
        _ => raster.write_to(&mut out, format).unwrap(),
    }
    out.into_inner()
}

/// The RGB24 rows `encoded` reads to at its own raster, as a model's content
/// decode reads an image (the engine's `HostMedia::decode_image`).
fn read_whole(encoded: &[u8]) -> Result<(ImageFacts, Vec<u8>), Error> {
    let facts = probe_image(encoded)?;
    let transform = ImageTransform {
        resized: (facts.width, facts.height),
        window: (0, 0, facts.width, facts.height),
    };
    let mut rows = vec![0u8; facts.width as usize * facts.height as usize * 3];
    read_image(encoded, &transform, &mut rows)?;
    Ok((facts, rows))
}

#[test]
fn images_decode_and_fit_like_pillow() {
    for case in image_cases() {
        let (left, top, width, height) = case.transform.window;
        assert!(
            (left + width, top + height) <= case.transform.resized,
            "image case {} keeps a window outside its raster",
            case.name
        );
        let mut actual = vec![0u8; width as usize * height as usize * 3];
        read_image(case.media, &case.transform, &mut actual)
            .unwrap_or_else(|error| panic!("image case {} failed: {error}", case.name));
        if case.tolerance == 0 {
            assert_eq!(
                actual, case.expected,
                "image case {} differs from Pillow",
                case.name
            );
        } else {
            let difference = difference(&actual, case.expected);
            assert!(
                difference <= case.tolerance,
                "image case {} differs from Pillow by {difference} (> {}) per channel",
                case.name,
                case.tolerance
            );
        }
    }
}

/// A PNG container decodes, at its own raster as a model's content decode
/// reads it (the engine's `HostMedia::decode_image`), to the rows the
/// reference processor resizes and patches: its `convert_to_rgb`, Pillow's
/// `convert("RGB")` at the pinned versions, keeps each pixel's color samples
/// (a palette entry's color, a luminance sample in every channel) and discards
/// alpha and a palette's transparency. Pillow reduces a 16-bit sample to 8
/// bits as it opens and converts the file: a 16-bit luminance PNG, with or
/// without a `tRNS` chunk, opens as `I;16`, whose conversion saturates each
/// sample at 255, and the other 16-bit layouts keep each sample's high byte.
/// Both sides copy an 8-bit sample and compute that integer function of a
/// 16-bit one, with no rounding step, so the rows are equal to the bit.
#[test]
fn png_containers_decode_to_the_rows_the_reference_processor_reads() {
    for &(name, media, expected) in CONVERTED {
        let (_, actual) = read_whole(media)
            .unwrap_or_else(|error| panic!("container case {name} failed: {error}"));

        // The differing samples' count and first offset, rather than both
        // buffers, report a failure.
        assert_eq!(actual.len(), expected.len(), "container case {name}");
        let differing: Vec<usize> = (0..actual.len())
            .filter(|&offset| actual[offset] != expected[offset])
            .collect();
        assert!(
            differing.is_empty(),
            "container case {name} differs from the reference processor's rows in {} of {} \
             samples, the first at byte {}",
            differing.len(),
            expected.len(),
            differing[0]
        );
    }
}

/// Each format an image input may have is probed as itself at its size and
/// decodes to the pixels it was encoded from: exactly for the lossless
/// formats, within a lossy decoder's bound for JPEG.
#[test]
fn every_accepted_format_decodes_to_its_pixels() {
    let raster = blocks();
    for format in readable::IMAGE_FORMATS {
        let (facts, rows) = read_whole(&encoded(&raster, format))
            .unwrap_or_else(|error| panic!("a {format:?} image failed: {error}"));
        assert_eq!(
            facts,
            ImageFacts {
                format,
                width: 16,
                height: 16
            }
        );
        if format == image::ImageFormat::Jpeg {
            let difference = difference(&rows, raster.as_raw());
            assert!(
                difference <= JPEG_TOLERANCE,
                "a JPEG image differs from its pixels by {difference} per channel"
            );
        } else {
            assert_eq!(rows, *raster.as_raw(), "a {format:?} image");
        }
    }
}

/// An animated GIF reads as its first frame, as Pillow opens it.
#[test]
fn an_animated_gif_reads_its_first_frame() {
    let first = image::RgbaImage::from_pixel(6, 4, image::Rgba([10, 120, 230, 255]));
    let second = image::RgbaImage::from_pixel(6, 4, image::Rgba([240, 200, 0, 255]));
    let mut gif = Vec::new();
    {
        let mut encoder = image::codecs::gif::GifEncoder::new(&mut gif);
        encoder
            .encode_frames([image::Frame::new(first), image::Frame::new(second)])
            .unwrap();
    }

    let (facts, rows) = read_whole(&gif).unwrap();
    assert_eq!((facts.width, facts.height), (6, 4));
    assert_eq!(rows, [10, 120, 230].repeat(6 * 4));
}

/// An image of a format OpenAI's image inputs do not accept is refused when it
/// is probed and when it is read, by an error that names the formats read,
/// though the crate holds its decoder (BMP) or knows it (TIFF).
#[test]
fn an_image_of_another_format_is_refused_naming_the_formats_read() {
    let bmp = encoded(&blocks(), image::ImageFormat::Bmp);
    let tiff = b"II*\0\x08\0\0\0\0\0\0\0".to_vec();
    for media in [bmp, tiff] {
        let probed = probe_image(&media);
        let mut rows = vec![0u8; 16 * 16 * 3];
        let transform = ImageTransform {
            resized: (16, 16),
            window: (0, 0, 16, 16),
        };
        let read = read_image(&media, &transform, &mut rows);
        for refused in [probed.err(), read.err()] {
            match refused {
                Some(Error::Invalid(message)) => assert!(
                    message.contains("PNG, JPEG, WebP or GIF"),
                    "the refusal names no formats: {message}"
                ),
                other => panic!("another format was not refused as invalid: {other:?}"),
            }
        }
    }
}

/// Bytes of no image format, and an image cut short, fail as the decoder's
/// errors, each stating that an image could not be read.
#[test]
fn malformed_images_are_refused_by_their_decoders() {
    let png = encoded(&blocks(), image::ImageFormat::Png);
    let transform = ImageTransform {
        resized: (16, 16),
        window: (0, 0, 16, 16),
    };
    let mut rows = vec![0u8; 16 * 16 * 3];

    match probe_image(b"plain text, not an image") {
        Err(Error::Codec(message)) => assert!(message.contains("format is not known"), "{message}"),
        other => panic!("bytes of no format were not refused: {other:?}"),
    }
    // The header survives the cut, so the image probes, and its pixels do not.
    assert!(probe_image(&png[..png.len() - 40]).is_ok());
    match read_image(&png[..png.len() - 40], &transform, &mut rows) {
        Err(Error::Codec(message)) => assert!(message.contains("decoding an image"), "{message}"),
        other => panic!("a truncated image was not refused: {other:?}"),
    }
    match read_image(&png[..20], &transform, &mut rows) {
        Err(Error::Codec(message)) => assert!(message.contains("image"), "{message}"),
        other => panic!("an image cut in its header was not refused: {other:?}"),
    }
}

/// An image whose header states more pixels than the readers decode (Pillow's
/// decompression-bomb limit) is refused from its header, before a pixel is
/// decoded or a buffer sized: this one states 20000 by 20000 pixels and holds
/// none.
#[test]
fn an_image_past_the_pixel_bound_is_refused_from_its_header() {
    let mut png = Vec::new();
    {
        let mut encoder = png::Encoder::new(&mut png, 20_000, 20_000);
        encoder.set_color(png::ColorType::Rgb);
        encoder.set_depth(png::BitDepth::Eight);
        let mut writer = encoder.write_header().unwrap();
        // One empty data chunk ends the header the decoder reads.
        writer.write_chunk(png::chunk::IDAT, &[]).unwrap();
    }
    const { assert!(20_000u64 * 20_000 > readable::IMAGE_PIXELS) };

    let transform = ImageTransform {
        resized: (1, 1),
        window: (0, 0, 1, 1),
    };
    let mut rows = vec![0u8; 3];
    for refused in [
        probe_image(&png).err(),
        read_image(&png, &transform, &mut rows).err(),
    ] {
        match refused {
            Some(Error::Invalid(message)) => assert!(
                message.contains("20000x20000") && message.contains("exceeds"),
                "{message}"
            ),
            other => panic!("an image past the pixel bound was not refused: {other:?}"),
        }
    }
}
