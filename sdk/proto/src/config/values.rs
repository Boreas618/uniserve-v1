//! Serde forms of serving-option values.
//!
//! Each form reads what a configuration file or a `--set` value states and
//! writes what a revision's `config.toml` holds, so a printed configuration reads back
//! unchanged:
//!
//! - a duration is whole seconds (`30`) or a value with units (`500ms`,
//!   `30s`, `5m`, `1h`), printed with units;
//! - a byte size is whole bytes or an integer with a decimal (`20MB`) or
//!   binary (`512MiB`) unit, printed in the largest binary unit that divides
//!   it, or as whole bytes.
//!
//! A list is a TOML array (`[1024, 10240]`), in a file and in a `--set` value
//! alike; it has no other form.

use std::num::{NonZeroU32, NonZeroUsize};
use std::time::Duration;

use serde::de;
use serde::{Deserialize, Deserializer, Serialize, Serializer};

/// A positive count of a `u32` option's default; a zero count fails the constant's evaluation, so
/// the build refuses it.
pub(super) const fn nonzero(count: u32) -> NonZeroU32 {
    match NonZeroU32::new(count) {
        Some(count) => count,
        None => panic!("the default of a positive option is zero"),
    }
}

/// A positive count, for the defaults of non-zero options.
pub const fn positive(count: usize) -> NonZeroUsize {
    match NonZeroUsize::new(count) {
        Some(count) => count,
        None => NonZeroUsize::MIN,
    }
}

/// Parses a duration: whole seconds (`"30"`) or one or more `<uint><unit>` terms separated by
/// optional whitespace (such as `"500ms"`, `"30s"`, `"1h 30m"`, `"2days 5s"`).
pub fn parse_duration(text: &str) -> Result<Duration, String> {
    let text = text.trim();
    if text.is_empty() {
        return Err(
            "empty duration; a duration is whole seconds or a value with units, such as 30s or 5m"
                .into(),
        );
    }
    if let Ok(seconds) = text.parse::<u64>() {
        return Ok(Duration::from_secs(seconds));
    }

    let mut remaining = text;
    let mut total = Duration::ZERO;
    let mut terms = 0usize;
    while !remaining.is_empty() {
        remaining = remaining.trim_start();
        if remaining.is_empty() {
            break;
        }
        let digits_end = remaining
            .find(|c: char| !c.is_ascii_digit())
            .unwrap_or(remaining.len());
        if digits_end == 0 {
            return Err(format!(
                "invalid duration {text:?}; a duration is whole seconds or a value with units, \
                 such as 30s or 5m"
            ));
        }
        let number: u64 = remaining[..digits_end].parse().map_err(|_| {
            format!(
                "duration value overflow in {text:?}; a duration is whole seconds or a value with \
                 units, such as 30s or 5m"
            )
        })?;
        remaining = remaining[digits_end..].trim_start();

        let unit_end = remaining
            .find(|c: char| c.is_ascii_digit() || c.is_whitespace())
            .unwrap_or(remaining.len());
        let unit = &remaining[..unit_end];
        remaining = &remaining[unit_end..];

        let term = duration_term(number, unit).ok_or_else(|| {
            format!(
                "invalid duration {text:?} (unknown unit or overflow for {unit:?}); a duration is \
                 whole seconds or a value with units, such as 30s or 5m"
            )
        })?;
        total = total
            .checked_add(term)
            .ok_or_else(|| format!("duration overflow in {text:?}"))?;
        terms += 1;
    }

    if terms == 0 {
        return Err(format!(
            "invalid duration {text:?}; a duration is whole seconds or a value with units, such as \
             30s or 5m"
        ));
    }
    Ok(total)
}

/// Converts `<number><unit>` into a [`Duration`], matching standard human duration units.
fn duration_term(number: u64, unit: &str) -> Option<Duration> {
    match unit {
        "ns" | "nsec" | "nsecs" | "nanosecond" | "nanoseconds" => {
            Some(Duration::from_nanos(number))
        }
        "us" | "µs" | "μs" | "usec" | "usecs" | "microsecond" | "microseconds" => {
            Some(Duration::from_micros(number))
        }
        "ms" | "msec" | "msecs" | "millisecond" | "milliseconds" => {
            Some(Duration::from_millis(number))
        }
        "s" | "sec" | "secs" | "second" | "seconds" => Some(Duration::from_secs(number)),
        "m" | "min" | "mins" | "minute" | "minutes" => {
            number.checked_mul(60).map(Duration::from_secs)
        }
        "h" | "hr" | "hrs" | "hour" | "hours" => number.checked_mul(3_600).map(Duration::from_secs),
        "d" | "day" | "days" => number.checked_mul(86_400).map(Duration::from_secs),
        "w" | "week" | "weeks" => number.checked_mul(7 * 86_400).map(Duration::from_secs),
        "M" | "month" | "months" => number.checked_mul(2_630_016).map(Duration::from_secs),
        "y" | "year" | "years" => number.checked_mul(31_557_600).map(Duration::from_secs),
        _ => None,
    }
}

/// Formats `value` as a concise human-readable duration string that round-trips through
/// [`parse_duration`] (for example `"0s"`, `"30s"`, `"2m"`, `"1h 30m 5s"`, `"500ms"`).
pub fn format_duration(value: Duration) -> String {
    if value.is_zero() {
        return "0s".to_owned();
    }
    let mut parts = Vec::new();
    let mut secs = value.as_secs();
    for (unit, scale) in [
        ("y", 31_557_600_u64),
        ("M", 2_630_016),
        ("d", 86_400),
        ("h", 3_600),
        ("m", 60),
        ("s", 1),
    ] {
        let count = secs / scale;
        if count > 0 {
            parts.push(format!("{count}{unit}"));
            secs %= scale;
        }
    }
    let mut nanos = value.subsec_nanos();
    for (unit, scale) in [("ms", 1_000_000_u32), ("us", 1_000), ("ns", 1)] {
        let count = nanos / scale;
        if count > 0 {
            parts.push(format!("{count}{unit}"));
            nanos %= scale;
        }
    }
    parts.join(" ")
}

/// Parses a non-negative byte size (zero or positive): whole bytes or an integer with a decimal
/// (`kB`, `MB`, `GB`, `TB`) or binary (`KiB`, `MiB`, `GiB`, `TiB`) unit, case-insensitively.
fn parse_byte_limit(text: &str) -> Result<u64, String> {
    let text = text.trim();
    let split = text
        .find(|character: char| !character.is_ascii_digit())
        .unwrap_or(text.len());
    let (number, unit) = text.split_at(split);
    let unit = unit.trim().to_ascii_lowercase();
    let scale = if unit.is_empty() {
        Some(1)
    } else {
        BYTE_UNITS
            .iter()
            .find(|(name, _)| name.eq_ignore_ascii_case(&unit))
            .map(|(_, scale)| *scale)
    };

    number
        .parse::<u64>()
        .ok()
        .zip(scale)
        .and_then(|(number, scale)| number.checked_mul(scale))
        .ok_or_else(|| {
            format!(
                "invalid byte size {text:?}; a size is whole bytes or an integer with a unit, \
                 such as 512MiB or 20MB"
            )
        })
}

/// Parses a positive byte size: whole bytes or an integer with a decimal
/// (`kB`, `MB`, `GB`, `TB`) or binary (`KiB`, `MiB`, `GiB`, `TiB`) unit,
/// case-insensitively.
pub fn parse_bytes(text: &str) -> Result<u64, String> {
    let bytes = parse_byte_limit(text)?;
    if bytes == 0 {
        return Err("a byte size must be positive".into());
    }
    Ok(bytes)
}

/// Byte units, the binary ones largest first so printing picks the largest
/// that divides a size.
const BYTE_UNITS: [(&str, u64); 9] = [
    ("TiB", 1 << 40),
    ("GiB", 1 << 30),
    ("MiB", 1 << 20),
    ("KiB", 1 << 10),
    ("TB", 1_000_000_000_000),
    ("GB", 1_000_000_000),
    ("MB", 1_000_000),
    ("kB", 1_000),
    ("B", 1),
];

/// Prints a byte size in the largest binary unit that divides it, or as
/// whole bytes.
fn serialize_bytes<S: Serializer>(bytes: u64, serializer: S) -> Result<S::Ok, S::Error> {
    match BYTE_UNITS[..4]
        .iter()
        .find(|(_, scale)| bytes.is_multiple_of(*scale))
    {
        Some((unit, scale)) => serializer.serialize_str(&format!("{}{unit}", bytes / scale)),
        None => serializer.serialize_u64(bytes),
    }
}

/// A value stated as a number or as text, before its form parses it.
#[derive(Deserialize)]
#[serde(untagged)]
enum NumberOrText {
    Number(u64),
    Text(String),
}

/// The serde form of a [`Duration`].
pub mod duration {
    use super::*;

    pub fn serialize<S: Serializer>(value: &Duration, serializer: S) -> Result<S::Ok, S::Error> {
        format_duration(*value).serialize(serializer)
    }

    pub fn deserialize<'de, D: Deserializer<'de>>(deserializer: D) -> Result<Duration, D::Error> {
        of(NumberOrText::deserialize(deserializer)?)
    }

    /// The duration a stated number of seconds or text names.
    pub(super) fn of<E: de::Error>(value: NumberOrText) -> Result<Duration, E> {
        match value {
            NumberOrText::Number(seconds) => Ok(Duration::from_secs(seconds)),
            NumberOrText::Text(text) => parse_duration(&text).map_err(E::custom),
        }
    }
}

/// The serde form of an optional [`Duration`].
pub mod optional_duration {
    use super::*;

    pub fn serialize<S: Serializer>(
        value: &Option<Duration>,
        serializer: S,
    ) -> Result<S::Ok, S::Error> {
        value.map(format_duration).serialize(serializer)
    }

    /// Reads `null`, the form an unset duration is written in, as `None`; a TOML file, which has
    /// no null, states the option or omits it.
    pub fn deserialize<'de, D: Deserializer<'de>>(
        deserializer: D,
    ) -> Result<Option<Duration>, D::Error> {
        Option::<NumberOrText>::deserialize(deserializer)?
            .map(duration::of)
            .transpose()
    }
}

/// The serde form of a positive byte size.
pub mod bytes {
    use super::*;

    pub fn serialize<S: Serializer>(value: &u64, serializer: S) -> Result<S::Ok, S::Error> {
        serialize_bytes(*value, serializer)
    }

    pub fn deserialize<'de, D: Deserializer<'de>>(deserializer: D) -> Result<u64, D::Error> {
        of(NumberOrText::deserialize(deserializer)?)
    }

    /// The positive byte size a stated number or text names.
    pub(super) fn of<E: de::Error>(value: NumberOrText) -> Result<u64, E> {
        match value {
            NumberOrText::Number(0) => Err(E::custom("a byte size must be positive")),
            NumberOrText::Number(bytes) => Ok(bytes),
            NumberOrText::Text(text) => parse_bytes(&text).map_err(E::custom),
        }
    }
}

/// The serde form of an optional positive byte size.
pub mod optional_bytes {
    use super::*;

    pub fn serialize<S: Serializer>(value: &Option<u64>, serializer: S) -> Result<S::Ok, S::Error> {
        match value {
            Some(value) => serialize_bytes(*value, serializer),
            None => serializer.serialize_none(),
        }
    }

    /// Reads `null`, the form an unset size is written in, as `None`; a TOML file, which has no
    /// null, states the option or omits it.
    pub fn deserialize<'de, D: Deserializer<'de>>(
        deserializer: D,
    ) -> Result<Option<u64>, D::Error> {
        Option::<NumberOrText>::deserialize(deserializer)?
            .map(bytes::of)
            .transpose()
    }
}

/// The serde form of a positive byte size held as a `usize`.
pub mod byte_count {
    use super::*;

    pub fn serialize<S: Serializer>(value: &usize, serializer: S) -> Result<S::Ok, S::Error> {
        serialize_bytes(*value as u64, serializer)
    }

    pub fn deserialize<'de, D: Deserializer<'de>>(deserializer: D) -> Result<usize, D::Error> {
        let bytes = bytes::deserialize(deserializer)?;
        usize::try_from(bytes).map_err(|_| {
            de::Error::custom(format!(
                "{bytes} bytes exceed this platform's address space"
            ))
        })
    }
}

/// The serde form of a byte limit held as a `usize` where `0` disables the limit.
pub mod byte_limit {
    use super::*;

    pub fn serialize<S: Serializer>(value: &usize, serializer: S) -> Result<S::Ok, S::Error> {
        if *value == 0 {
            return serializer.serialize_u64(0);
        }
        serialize_bytes(*value as u64, serializer)
    }

    pub fn deserialize<'de, D: Deserializer<'de>>(deserializer: D) -> Result<usize, D::Error> {
        let bytes = match NumberOrText::deserialize(deserializer)? {
            NumberOrText::Number(bytes) => bytes,
            NumberOrText::Text(text) => parse_byte_limit(&text).map_err(de::Error::custom)?,
        };
        usize::try_from(bytes).map_err(|_| {
            de::Error::custom(format!(
                "{bytes} bytes exceed this platform's address space"
            ))
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn durations_take_seconds_or_units() {
        assert_eq!(parse_duration("0s"), Ok(Duration::ZERO));
        assert_eq!(parse_duration("30"), Ok(Duration::from_secs(30)));
        assert_eq!(parse_duration("500ms"), Ok(Duration::from_millis(500)));
        assert_eq!(parse_duration("250us"), Ok(Duration::from_micros(250)));
        assert_eq!(parse_duration("250µs"), Ok(Duration::from_micros(250)));
        assert_eq!(parse_duration("1h 30m"), Ok(Duration::from_secs(5400)));
        assert_eq!(
            parse_duration("1h30m5s20ms"),
            Ok(Duration::from_secs(5405) + Duration::from_millis(20))
        );
        assert_eq!(format_duration(Duration::ZERO), "0s");
        assert_eq!(format_duration(Duration::from_secs(90)), "1m 30s");
        assert_eq!(
            format_duration(Duration::from_secs(5405) + Duration::from_millis(20)),
            "1h 30m 5s 20ms"
        );
        for d in [
            Duration::ZERO,
            Duration::from_nanos(7),
            Duration::from_micros(42),
            Duration::from_millis(500),
            Duration::from_secs(120),
            Duration::from_secs(90_061) + Duration::from_nanos(123_456_789),
        ] {
            let formatted = format_duration(d);
            assert_eq!(parse_duration(&formatted), Ok(d), "{formatted}");
        }
        for invalid in ["", "   ", "soon", "-5s", "10 lightyears", "5s 10"] {
            assert!(parse_duration(invalid).is_err(), "{invalid:?}");
        }
    }

    #[test]
    fn byte_sizes_take_bytes_or_units_and_print_in_binary_units() {
        assert_eq!(parse_bytes("1048576"), Ok(1 << 20));
        assert_eq!(parse_bytes("512MiB"), Ok(512 << 20));
        assert_eq!(parse_bytes("1 GiB"), Ok(1 << 30));
        assert_eq!(parse_bytes("20mb"), Ok(20_000_000));
        for refused in [
            "0",
            "0MiB",
            "1.5GiB",
            "12 parsecs",
            "MiB",
            "-1",
            "99999999999TiB",
        ] {
            assert!(parse_bytes(refused).is_err(), "{refused:?} is not a size");
        }

        #[derive(Serialize)]
        struct Size(#[serde(with = "bytes")] u64);
        let printed = |size| toml::Value::try_from(Size(size)).unwrap();
        assert_eq!(printed(512 << 20), toml::Value::String("512MiB".into()));
        assert_eq!(printed(20_000_000), toml::Value::Integer(20_000_000));
    }

    /// An optional duration and byte size read back what they are written as, unset (`null`)
    /// included, as a client reads the configuration a daemon reports.
    #[test]
    fn optional_values_read_back_what_they_write() {
        #[derive(Debug, PartialEq, Serialize, Deserialize)]
        struct Optional {
            #[serde(with = "optional_duration")]
            duration: Option<Duration>,
            #[serde(with = "optional_bytes")]
            bytes: Option<u64>,
        }
        for value in [
            Optional {
                duration: None,
                bytes: None,
            },
            Optional {
                duration: Some(Duration::from_secs(90)),
                bytes: Some(512 << 20),
            },
        ] {
            let written = serde_json::to_string(&value).unwrap();
            assert_eq!(
                serde_json::from_str::<Optional>(&written).unwrap(),
                value,
                "{written}"
            );
        }
    }
}
