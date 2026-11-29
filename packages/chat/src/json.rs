//! JSON as Python's `json.dumps(value, ensure_ascii=False)` writes it, which a model's reference
//! serving writes the JSON of its prompts and messages with: object keys in their order, text
//! unescaped beyond what JSON requires, and each number as Python spells it.

use serde_json::Value;

/// The separators between a document's items and after each object key: `json.dumps`'s
/// `separators` argument.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Separators {
    /// Python's default, `(", ", ": ")`.
    Spaced,
    /// `(",", ":")`, without whitespace.
    Compact,
}

/// `value` as Python's `json.dumps(value, ensure_ascii=False, separators=...)` writes it.
///
/// A string escapes `"`, `\` and the control characters below U+0020 alone, each control
/// character as `json.dumps` does (`\n`, `\u001f`), and keeps every other character as it is. A
/// float is written as Python's `repr` writes it: its shortest round-trip digits, positionally
/// from 1e-4 to below 1e16 with at least one digit after the point (`2.0`, `0.0001`), and in
/// exponent form beyond, the exponent signed and of at least two digits (`1e-07`, `1e+16`).
pub fn dumps(value: &Value, separators: Separators) -> String {
    let mut bytes = Vec::new();
    let mut serializer =
        serde_json::Serializer::with_formatter(&mut bytes, PythonFormatter(separators));
    // A `Value` always serializes, into a vector of bytes that cannot fail.
    let _ = serde::Serialize::serialize(value, &mut serializer);
    String::from_utf8(bytes).unwrap_or_default()
}

/// The formatter of [`dumps`]: `serde_json`'s escaping, which is `json.dumps`'s with
/// `ensure_ascii=False`, with Python's separators and float spelling.
struct PythonFormatter(Separators);

impl PythonFormatter {
    fn item_separator(&self) -> &'static [u8] {
        match self.0 {
            Separators::Spaced => b", ",
            Separators::Compact => b",",
        }
    }
}

impl serde_json::ser::Formatter for PythonFormatter {
    fn begin_array_value<W: ?Sized + std::io::Write>(
        &mut self,
        writer: &mut W,
        first: bool,
    ) -> std::io::Result<()> {
        match first {
            true => Ok(()),
            false => writer.write_all(self.item_separator()),
        }
    }

    fn begin_object_key<W: ?Sized + std::io::Write>(
        &mut self,
        writer: &mut W,
        first: bool,
    ) -> std::io::Result<()> {
        match first {
            true => Ok(()),
            false => writer.write_all(self.item_separator()),
        }
    }

    fn begin_object_value<W: ?Sized + std::io::Write>(
        &mut self,
        writer: &mut W,
    ) -> std::io::Result<()> {
        match self.0 {
            Separators::Spaced => writer.write_all(b": "),
            Separators::Compact => writer.write_all(b":"),
        }
    }

    fn write_f64<W: ?Sized + std::io::Write>(
        &mut self,
        writer: &mut W,
        value: f64,
    ) -> std::io::Result<()> {
        writer.write_all(python_float(value).as_bytes())
    }
}

/// `value` as Python's `repr(float)` spells it (`float_repr_style = 'short'`).
///
/// Rust's `{:e}` writes the shortest digits that round-trip, as Python's `repr` chooses them;
/// only their placement differs. With the value `0.d₁d₂… × 10^point`, Python writes the digits
/// positionally while `-4 < point ≤ 16`, and in exponent form otherwise. A JSON number is finite,
/// so no NaN or infinity reaches it.
fn python_float(value: f64) -> String {
    if value == 0.0 {
        return if value.is_sign_negative() {
            "-0.0"
        } else {
            "0.0"
        }
        .to_owned();
    }

    let scientific = format!("{:e}", value.abs());
    let (mantissa, exponent) = scientific
        .split_once('e')
        .unwrap_or((scientific.as_str(), "0"));
    let digits: String = mantissa.chars().filter(char::is_ascii_digit).collect();
    let exponent: i32 = exponent.parse().unwrap_or(0);
    let point = exponent + 1;
    let sign = if value.is_sign_negative() { "-" } else { "" };

    if -4 < point && point <= 16 {
        let positional = if point <= 0 {
            // Below one: the zeros after the point, then the digits.
            format!("0.{}{digits}", "0".repeat(point.unsigned_abs() as usize))
        } else {
            let point = point.unsigned_abs() as usize;
            if point >= digits.len() {
                format!("{digits}{}.0", "0".repeat(point - digits.len()))
            } else {
                format!("{}.{}", &digits[..point], &digits[point..])
            }
        };
        return format!("{sign}{positional}");
    }

    let (first, rest) = digits.split_at(1);
    let fraction = if rest.is_empty() {
        String::new()
    } else {
        format!(".{rest}")
    };
    let exponent_sign = if exponent < 0 { '-' } else { '+' };
    format!(
        "{sign}{first}{fraction}e{exponent_sign}{:02}",
        exponent.abs()
    )
}

#[cfg(test)]
mod tests {
    use serde_json::json;

    use super::*;

    /// Floats are spelled as Python's `repr` spells them, integers and text as JSON states them.
    #[test]
    fn numbers_and_text_are_spelled_as_python_writes_them() {
        let value: Value = serde_json::from_str(
            r#"[0.5, 2.0, 1e-07, 1.5e-7, 0.0001, 1e16, 1e15, 123456789.125, -0.0, 3, -7,
                1.2345678901234568e17, 1e-300, 1.7976931348623157e308, 100.0, 0.001]"#,
        )
        .unwrap();
        assert_eq!(
            dumps(&value, Separators::Compact),
            "[0.5,2.0,1e-07,1.5e-07,0.0001,1e+16,1000000000000000.0,123456789.125,-0.0,3,-7,\
             1.2345678901234568e+17,1e-300,1.7976931348623157e+308,100.0,0.001]"
        );

        let object = json!({"name": "東京 \"q\"\n\u{1f}\u{7f}", "list": [1, {"a": null}]});
        assert_eq!(
            dumps(&object, Separators::Spaced),
            "{\"name\": \"東京 \\\"q\\\"\\n\\u001f\u{7f}\", \"list\": [1, {\"a\": null}]}"
        );
        assert_eq!(
            dumps(&object, Separators::Compact),
            "{\"name\":\"東京 \\\"q\\\"\\n\\u001f\u{7f}\",\"list\":[1,{\"a\":null}]}"
        );
    }
}
