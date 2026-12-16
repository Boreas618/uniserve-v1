//! Byte-level regular expression and choice compilers into [`Grammar`].

use super::{ByteSet, Grammar, GrammarBuilder, GrammarError, Production, RuleId, Symbol};

/// Compiles a non-empty list of exact string choices into a [`Grammar`].
///
/// # Errors
///
/// Returns [`GrammarError`] if `choices` is empty.
pub fn compile_choice(choices: &[String]) -> Result<Grammar, GrammarError> {
    if choices.is_empty() {
        return Err(GrammarError::new("choice list must not be empty"));
    }
    let mut builder = GrammarBuilder::new();
    let prods: Vec<Production> = choices
        .iter()
        .map(|choice| {
            if choice.is_empty() {
                Vec::new()
            } else {
                vec![Symbol::Literal(choice.as_bytes().to_vec())]
            }
        })
        .collect();
    let start = builder.add_rule(prods);
    builder.build(start)
}

/// Compiles a regular expression pattern into a byte-level [`Grammar`].
///
/// Supports literals, escapes (`\d`, `\D`, `\w`, `\W`, `\s`, `\S`, `\n`, `\r`, `\t`, `\xHH`,
/// `\u{HHHH}` / `\uHHHH`, escaped metacharacters), `.` (any non-newline UTF-8 char), character
/// classes `[a-z0-9_]` and negated `[^...]`, alternation `|`, grouping `(...)` / `(?:...)`,
/// quantifiers `*`, `+`, `?`, `{m}`, `{m,}`, `{m,n}`, and boundary anchors `^`/`$`.
///
/// # Errors
///
/// Returns [`GrammarError`] if `pattern` has invalid regex syntax or unsupported constructs.
pub fn compile_regex(pattern: &str) -> Result<Grammar, GrammarError> {
    let mut builder = GrammarBuilder::new();
    let start = compile_regex_into(&mut builder, pattern, false)?;
    builder.build(start)
}

/// Compiles `pattern` into `builder`. When `json_string_mode` is true, emitted characters are
/// encoded as valid JSON string contents (escaping `"` and `\` and control bytes `< 0x20`),
/// suitable for JSON Schema `"pattern"` properties.
pub(crate) fn compile_regex_into(
    builder: &mut GrammarBuilder,
    pattern: &str,
    json_string_mode: bool,
) -> Result<RuleId, GrammarError> {
    let chars: Vec<char> = pattern.chars().collect();
    let mut parser = RegexParser {
        chars: &chars,
        pos: 0,
    };
    let ast = parser.parse_alt()?;
    if parser.pos != chars.len() {
        return Err(GrammarError::new(format!(
            "unexpected `{}` in regex at character {}",
            chars[parser.pos], parser.pos
        )));
    }
    Ok(lower_node(builder, &ast, json_string_mode))
}

#[derive(Debug)]
enum Node {
    Empty,
    AnyChar,
    CharClass {
        negated: bool,
        ranges: Vec<(char, char)>,
    },
    Literal(char),
    Concat(Vec<Node>),
    Alt(Vec<Node>),
    Repeat {
        inner: Box<Node>,
        min: usize,
        max: Option<usize>,
    },
}

struct RegexParser<'a> {
    chars: &'a [char],
    pos: usize,
}

impl<'a> RegexParser<'a> {
    fn peek(&self) -> Option<char> {
        self.chars.get(self.pos).copied()
    }

    fn next(&mut self) -> Option<char> {
        let c = self.peek()?;
        self.pos += 1;
        Some(c)
    }

    fn parse_alt(&mut self) -> Result<Node, GrammarError> {
        let first = self.parse_concat()?;
        if self.peek() != Some('|') {
            return Ok(first);
        }
        let mut branches = vec![first];
        while self.peek() == Some('|') {
            self.next();
            branches.push(self.parse_concat()?);
        }
        Ok(Node::Alt(branches))
    }

    fn parse_concat(&mut self) -> Result<Node, GrammarError> {
        let mut items = Vec::new();
        while let Some(c) = self.peek() {
            if c == '|' || c == ')' {
                break;
            }
            if c == '^' || c == '$' {
                // Anchors are implicit at full-string boundaries in constrained decoding.
                self.next();
                continue;
            }
            let atom = self.parse_atom()?;
            let quantified = self.parse_quantifier(atom)?;
            items.push(quantified);
        }
        let mut iter = items.into_iter();
        match (iter.next(), iter.next()) {
            (None, _) => Ok(Node::Empty),
            (Some(only), None) => Ok(only),
            (Some(first), Some(second)) => {
                let mut seq = Vec::with_capacity(2 + iter.len());
                seq.push(first);
                seq.push(second);
                seq.extend(iter);
                Ok(Node::Concat(seq))
            }
        }
    }

    fn parse_atom(&mut self) -> Result<Node, GrammarError> {
        let Some(c) = self.next() else {
            return Err(GrammarError::new("unexpected end of regex"));
        };
        match c {
            '.' => Ok(Node::AnyChar),
            '(' => {
                // Handle non-capturing `(?:...)` and reject lookaround assertions cleanly.
                if self.peek() == Some('?') {
                    self.next();
                    match self.next() {
                        Some(':') => {}
                        Some(other) => {
                            return Err(GrammarError::new(format!(
                                "unsupported regex group modifier `(?{other}`"
                            )));
                        }
                        None => return Err(GrammarError::new("unterminated regex group")),
                    }
                }
                let inner = self.parse_alt()?;
                if self.next() != Some(')') {
                    return Err(GrammarError::new("unclosed `(` in regex"));
                }
                Ok(inner)
            }
            '[' => self.parse_class(),
            '\\' => self.parse_escape(),
            '*' | '+' | '?' => Err(GrammarError::new(format!(
                "quantifier `{c}` without preceding atom"
            ))),
            other => Ok(Node::Literal(other)),
        }
    }

    fn parse_quantifier(&mut self, atom: Node) -> Result<Node, GrammarError> {
        let (min, max) = match self.peek() {
            Some('*') => {
                self.next();
                (0, None)
            }
            Some('+') => {
                self.next();
                (1, None)
            }
            Some('?') => {
                self.next();
                (0, Some(1))
            }
            Some('{') => {
                let save = self.pos;
                if let Some(bounds) = self.try_parse_braces()? {
                    bounds
                } else {
                    self.pos = save;
                    return Ok(atom);
                }
            }
            _ => return Ok(atom),
        };
        // Non-greedy suffix `?` has identical language membership for CFG matching.
        if self.peek() == Some('?') {
            self.next();
        }
        Ok(Node::Repeat {
            inner: Box::new(atom),
            min,
            max,
        })
    }

    fn try_parse_braces(&mut self) -> Result<Option<(usize, Option<usize>)>, GrammarError> {
        self.next(); // consume '{'
        let Some(min) = self.parse_usize() else {
            return Ok(None);
        };
        match self.peek() {
            Some('}') => {
                self.next();
                Ok(Some((min, Some(min))))
            }
            Some(',') => {
                self.next();
                if self.peek() == Some('}') {
                    self.next();
                    return Ok(Some((min, None)));
                }
                let Some(max) = self.parse_usize() else {
                    return Err(GrammarError::new(
                        "invalid upper bound in `{m,n}` quantifier",
                    ));
                };
                if self.next() != Some('}') {
                    return Err(GrammarError::new("unclosed `{m,n}` quantifier"));
                }
                if max < min {
                    return Err(GrammarError::new(format!(
                        "quantifier upper bound {max} is less than lower bound {min}"
                    )));
                }
                if max > 1024 {
                    return Err(GrammarError::new(format!(
                        "quantifier bound {max} exceeds maximum supported repetition (1024)"
                    )));
                }
                Ok(Some((min, Some(max))))
            }
            _ => Ok(None),
        }
    }

    fn parse_usize(&mut self) -> Option<usize> {
        let start = self.pos;
        let mut value: usize = 0;
        while let Some(c) = self.peek() {
            if let Some(d) = c.to_digit(10) {
                value = value.saturating_mul(10).saturating_add(d as usize);
                self.next();
            } else {
                break;
            }
        }
        (self.pos > start).then_some(value)
    }

    fn parse_escape(&mut self) -> Result<Node, GrammarError> {
        let Some(c) = self.next() else {
            return Err(GrammarError::new("trailing `\\` in regex"));
        };
        match c {
            'd' => Ok(Node::CharClass {
                negated: false,
                ranges: vec![('0', '9')],
            }),
            'D' => Ok(Node::CharClass {
                negated: true,
                ranges: vec![('0', '9')],
            }),
            'w' => Ok(Node::CharClass {
                negated: false,
                ranges: vec![('0', '9'), ('A', 'Z'), ('a', 'z'), ('_', '_')],
            }),
            'W' => Ok(Node::CharClass {
                negated: true,
                ranges: vec![('0', '9'), ('A', 'Z'), ('a', 'z'), ('_', '_')],
            }),
            's' => Ok(Node::CharClass {
                negated: false,
                ranges: vec![(' ', ' '), ('\t', '\t'), ('\n', '\n'), ('\r', '\r')],
            }),
            'S' => Ok(Node::CharClass {
                negated: true,
                ranges: vec![(' ', ' '), ('\t', '\t'), ('\n', '\n'), ('\r', '\r')],
            }),
            'n' => Ok(Node::Literal('\n')),
            'r' => Ok(Node::Literal('\r')),
            't' => Ok(Node::Literal('\t')),
            'x' => Ok(Node::Literal(self.parse_hex_char(2)?)),
            'u' => {
                if self.peek() == Some('{') {
                    self.next();
                    let mut hex = String::new();
                    while let Some(h) = self.next() {
                        if h == '}' {
                            break;
                        }
                        hex.push(h);
                    }
                    let cp = u32::from_str_radix(&hex, 16)
                        .map_err(|_| GrammarError::new(format!("invalid `\\u{{{hex}}}` escape")))?;
                    let ch = char::from_u32(cp)
                        .ok_or_else(|| GrammarError::new("invalid Unicode scalar in escape"))?;
                    Ok(Node::Literal(ch))
                } else {
                    Ok(Node::Literal(self.parse_hex_char(4)?))
                }
            }
            other => Ok(Node::Literal(other)),
        }
    }

    fn parse_hex_char(&mut self, digits: usize) -> Result<char, GrammarError> {
        let mut hex = String::with_capacity(digits);
        for _ in 0..digits {
            let Some(c) = self.next() else {
                return Err(GrammarError::new("truncated hex escape in regex"));
            };
            hex.push(c);
        }
        let cp = u32::from_str_radix(&hex, 16)
            .map_err(|_| GrammarError::new(format!("invalid hex escape `{hex}`")))?;
        char::from_u32(cp).ok_or_else(|| GrammarError::new("invalid Unicode scalar in hex escape"))
    }

    fn parse_class(&mut self) -> Result<Node, GrammarError> {
        let negated = if self.peek() == Some('^') {
            self.next();
            true
        } else {
            false
        };
        let mut ranges = Vec::new();
        let mut first = true;
        while let Some(c) = self.peek() {
            if c == ']' && !first {
                self.next();
                return Ok(Node::CharClass { negated, ranges });
            }
            first = false;
            let start = self.parse_class_item()?;
            if self.peek() == Some('-') && self.chars.get(self.pos + 1) != Some(&']') {
                self.next();
                let end = self.parse_class_item()?;
                match (start, end) {
                    (ClassItem::Char(a), ClassItem::Char(b)) if a <= b => ranges.push((a, b)),
                    _ => return Err(GrammarError::new("invalid range in regex character class")),
                }
            } else {
                match start {
                    ClassItem::Char(ch) => ranges.push((ch, ch)),
                    ClassItem::Ranges(rs) => ranges.extend(rs),
                }
            }
        }
        Err(GrammarError::new("unclosed `[` in regex"))
    }

    fn parse_class_item(&mut self) -> Result<ClassItem, GrammarError> {
        let Some(c) = self.next() else {
            return Err(GrammarError::new("unclosed `[` in regex"));
        };
        if c != '\\' {
            return Ok(ClassItem::Char(c));
        }
        let Some(esc) = self.next() else {
            return Err(GrammarError::new("trailing `\\` in character class"));
        };
        match esc {
            'd' => Ok(ClassItem::Ranges(vec![('0', '9')])),
            'w' => Ok(ClassItem::Ranges(vec![
                ('0', '9'),
                ('A', 'Z'),
                ('a', 'z'),
                ('_', '_'),
            ])),
            's' => Ok(ClassItem::Ranges(vec![
                (' ', ' '),
                ('\t', '\t'),
                ('\n', '\n'),
                ('\r', '\r'),
            ])),
            'n' => Ok(ClassItem::Char('\n')),
            'r' => Ok(ClassItem::Char('\r')),
            't' => Ok(ClassItem::Char('\t')),
            'x' => Ok(ClassItem::Char(self.parse_hex_char(2)?)),
            other => Ok(ClassItem::Char(other)),
        }
    }
}

enum ClassItem {
    Char(char),
    Ranges(Vec<(char, char)>),
}

fn lower_node(builder: &mut GrammarBuilder, node: &Node, json_string_mode: bool) -> RuleId {
    match node {
        Node::Empty => builder.add_rule(vec![vec![]]),
        Node::Literal(ch) => {
            if json_string_mode {
                let prods = json_char_productions(*ch);
                builder.add_rule(prods)
            } else {
                let mut buf = [0u8; 4];
                let bytes = ch.encode_utf8(&mut buf).as_bytes().to_vec();
                builder.add_rule(vec![vec![Symbol::Literal(bytes)]])
            }
        }
        Node::AnyChar => {
            if json_string_mode {
                json_string_char_rule(builder, false, &[])
            } else {
                let mut ascii = ByteSet::range(0x00, 0x7F);
                ascii.remove(b'\n');
                let utf8 = builder.utf8_char();
                // Any non-newline ASCII or any multi-byte UTF-8 sequence.
                let cont = ByteSet::range(0x80, 0xBF);
                let _ = utf8;
                builder.add_rule(vec![
                    vec![Symbol::Byte(ascii)],
                    vec![Symbol::Byte(ByteSet::range(0xC2, 0xDF)), Symbol::Byte(cont)],
                    vec![
                        Symbol::Byte(ByteSet::single(0xE0)),
                        Symbol::Byte(ByteSet::range(0xA0, 0xBF)),
                        Symbol::Byte(cont),
                    ],
                    vec![
                        Symbol::Byte(ByteSet::range(0xE1, 0xEC)),
                        Symbol::Byte(cont),
                        Symbol::Byte(cont),
                    ],
                    vec![
                        Symbol::Byte(ByteSet::single(0xED)),
                        Symbol::Byte(ByteSet::range(0x80, 0x9F)),
                        Symbol::Byte(cont),
                    ],
                    vec![
                        Symbol::Byte(ByteSet::range(0xEE, 0xEF)),
                        Symbol::Byte(cont),
                        Symbol::Byte(cont),
                    ],
                    vec![
                        Symbol::Byte(ByteSet::single(0xF0)),
                        Symbol::Byte(ByteSet::range(0x90, 0xBF)),
                        Symbol::Byte(cont),
                        Symbol::Byte(cont),
                    ],
                    vec![
                        Symbol::Byte(ByteSet::range(0xF1, 0xF3)),
                        Symbol::Byte(cont),
                        Symbol::Byte(cont),
                        Symbol::Byte(cont),
                    ],
                    vec![
                        Symbol::Byte(ByteSet::single(0xF4)),
                        Symbol::Byte(ByteSet::range(0x80, 0x8F)),
                        Symbol::Byte(cont),
                        Symbol::Byte(cont),
                    ],
                ])
            }
        }
        Node::CharClass { negated, ranges } => {
            if json_string_mode {
                json_string_char_rule(builder, *negated, ranges)
            } else {
                lower_char_class(builder, *negated, ranges)
            }
        }
        Node::Concat(items) => {
            let mut seq = Vec::with_capacity(items.len());
            for item in items {
                let r = lower_node(builder, item, json_string_mode);
                seq.push(Symbol::Ref(r));
            }
            builder.add_rule(vec![seq])
        }
        Node::Alt(branches) => {
            let prods: Vec<Production> = branches
                .iter()
                .map(|branch| vec![Symbol::Ref(lower_node(builder, branch, json_string_mode))])
                .collect();
            builder.add_rule(prods)
        }
        Node::Repeat { inner, min, max } => {
            let inner_rule = lower_node(builder, inner, json_string_mode);
            match (*min, *max) {
                (0, None) => {
                    let id = builder.reserve_rule();
                    builder.set_rule(
                        id,
                        vec![vec![], vec![Symbol::Ref(inner_rule), Symbol::Ref(id)]],
                    );
                    id
                }
                (1, None) => {
                    let id = builder.reserve_rule();
                    builder.set_rule(
                        id,
                        vec![
                            vec![Symbol::Ref(inner_rule)],
                            vec![Symbol::Ref(inner_rule), Symbol::Ref(id)],
                        ],
                    );
                    id
                }
                (m, None) => {
                    let star = builder.reserve_rule();
                    builder.set_rule(
                        star,
                        vec![vec![], vec![Symbol::Ref(inner_rule), Symbol::Ref(star)]],
                    );
                    let mut seq = vec![Symbol::Ref(inner_rule); m];
                    seq.push(Symbol::Ref(star));
                    builder.add_rule(vec![seq])
                }
                (m, Some(n)) => {
                    // Build `m` required followed by `n - m` optional copies cleanly without
                    // exponential blowup.
                    let opt = if n > m {
                        Some(builder.add_rule(vec![vec![], vec![Symbol::Ref(inner_rule)]]))
                    } else {
                        None
                    };
                    let mut seq = vec![Symbol::Ref(inner_rule); m];
                    if let Some(opt_rule) = opt {
                        for _ in 0..(n - m) {
                            seq.push(Symbol::Ref(opt_rule));
                        }
                    }
                    builder.add_rule(vec![seq])
                }
            }
        }
    }
}

fn lower_char_class(
    builder: &mut GrammarBuilder,
    negated: bool,
    ranges: &[(char, char)],
) -> RuleId {
    let mut ascii = ByteSet::EMPTY;
    let mut non_ascii = Vec::new();
    for &(a, b) in ranges {
        let a_u = a as u32;
        let b_u = b as u32;
        if a_u <= 0x7F {
            let hi = b_u.min(0x7F) as u8;
            for byte in (a_u as u8)..=hi {
                ascii.insert(byte);
            }
        }
        if b_u > 0x7F {
            non_ascii.push((char::from_u32(a_u.max(0x80)).unwrap_or('\u{80}'), b));
        }
    }
    if negated {
        let mut allowed_ascii = ByteSet::range(0x00, 0x7F);
        for b in 0u8..=0x7F {
            if ascii.contains(b) {
                allowed_ascii.remove(b);
            }
        }
        let mut prods = Vec::new();
        if !allowed_ascii.is_empty() {
            prods.push(vec![Symbol::Byte(allowed_ascii)]);
        }
        // Any multi-byte UTF-8 char when no non-ASCII exclusions are listed.
        if non_ascii.is_empty() {
            let cont = ByteSet::range(0x80, 0xBF);
            prods.extend([
                vec![Symbol::Byte(ByteSet::range(0xC2, 0xDF)), Symbol::Byte(cont)],
                vec![
                    Symbol::Byte(ByteSet::single(0xE0)),
                    Symbol::Byte(ByteSet::range(0xA0, 0xBF)),
                    Symbol::Byte(cont),
                ],
                vec![
                    Symbol::Byte(ByteSet::range(0xE1, 0xEC)),
                    Symbol::Byte(cont),
                    Symbol::Byte(cont),
                ],
                vec![
                    Symbol::Byte(ByteSet::single(0xED)),
                    Symbol::Byte(ByteSet::range(0x80, 0x9F)),
                    Symbol::Byte(cont),
                ],
                vec![
                    Symbol::Byte(ByteSet::range(0xEE, 0xEF)),
                    Symbol::Byte(cont),
                    Symbol::Byte(cont),
                ],
                vec![
                    Symbol::Byte(ByteSet::single(0xF0)),
                    Symbol::Byte(ByteSet::range(0x90, 0xBF)),
                    Symbol::Byte(cont),
                    Symbol::Byte(cont),
                ],
                vec![
                    Symbol::Byte(ByteSet::range(0xF1, 0xF3)),
                    Symbol::Byte(cont),
                    Symbol::Byte(cont),
                    Symbol::Byte(cont),
                ],
                vec![
                    Symbol::Byte(ByteSet::single(0xF4)),
                    Symbol::Byte(ByteSet::range(0x80, 0x8F)),
                    Symbol::Byte(cont),
                    Symbol::Byte(cont),
                ],
            ]);
        }
        return builder.add_rule(prods);
    }

    let mut prods = Vec::new();
    if !ascii.is_empty() {
        prods.push(vec![Symbol::Byte(ascii)]);
    }
    for (a, b) in non_ascii {
        let mut buf = [0u8; 4];
        if a == b {
            let bytes = a.encode_utf8(&mut buf).as_bytes().to_vec();
            prods.push(vec![Symbol::Literal(bytes)]);
        } else {
            // Enumerate small Unicode ranges directly; widen larger ranges to UTF-8 multi-byte.
            let span = (b as u32).saturating_sub(a as u32);
            if span <= 128 {
                for cp in (a as u32)..=(b as u32) {
                    if let Some(ch) = char::from_u32(cp) {
                        let bytes = ch.encode_utf8(&mut buf).as_bytes().to_vec();
                        prods.push(vec![Symbol::Literal(bytes)]);
                    }
                }
            } else {
                let cont = ByteSet::range(0x80, 0xBF);
                prods.push(vec![
                    Symbol::Byte(ByteSet::range(0xC2, 0xDF)),
                    Symbol::Byte(cont),
                ]);
                prods.push(vec![
                    Symbol::Byte(ByteSet::range(0xE0, 0xEF)),
                    Symbol::Byte(cont),
                    Symbol::Byte(cont),
                ]);
            }
        }
    }
    builder.add_rule(prods)
}

/// JSON-string-encoded productions for one scalar character `ch`.
fn json_char_productions(ch: char) -> Vec<Production> {
    match ch {
        '"' => vec![vec![Symbol::Literal(b"\\\"".to_vec())]],
        '\\' => vec![vec![Symbol::Literal(b"\\\\".to_vec())]],
        '\n' => vec![vec![Symbol::Literal(b"\\n".to_vec())]],
        '\r' => vec![vec![Symbol::Literal(b"\\r".to_vec())]],
        '\t' => vec![vec![Symbol::Literal(b"\\t".to_vec())]],
        c if (c as u32) < 0x20 => {
            let esc = format!("\\u{:04x}", c as u32);
            vec![vec![Symbol::Literal(esc.into_bytes())]]
        }
        c => {
            let mut buf = [0u8; 4];
            let bytes = c.encode_utf8(&mut buf).as_bytes().to_vec();
            vec![vec![Symbol::Literal(bytes)]]
        }
    }
}

/// JSON-string-safe character class rule (never permits raw unescaped `"` or `\` or control
/// bytes `< 0x20`, encoding them as JSON escapes when matched).
fn json_string_char_rule(
    builder: &mut GrammarBuilder,
    negated: bool,
    ranges: &[(char, char)],
) -> RuleId {
    let mut ascii_plain = ByteSet::EMPTY;
    let mut prods = Vec::new();
    let in_ranges = |ch: char| ranges.iter().any(|&(a, b)| a <= ch && ch <= b);

    for byte in 0u8..=0x7F {
        let ch = byte as char;
        let matches = if ranges.is_empty() && !negated {
            // `AnyChar` in json_string_mode: any non-newline printable/escaped char.
            ch != '\n'
        } else if negated {
            !in_ranges(ch)
        } else {
            in_ranges(ch)
        };
        if !matches {
            continue;
        }
        match byte {
            0x20..=0x7E if byte != b'"' && byte != b'\\' => ascii_plain.insert(byte),
            b'"' => prods.push(vec![Symbol::Literal(b"\\\"".to_vec())]),
            b'\\' => prods.push(vec![Symbol::Literal(b"\\\\".to_vec())]),
            b'\n' => prods.push(vec![Symbol::Literal(b"\\n".to_vec())]),
            b'\r' => prods.push(vec![Symbol::Literal(b"\\r".to_vec())]),
            b'\t' => prods.push(vec![Symbol::Literal(b"\\t".to_vec())]),
            _ => {}
        }
    }
    if !ascii_plain.is_empty() {
        prods.insert(0, vec![Symbol::Byte(ascii_plain)]);
    }
    if negated || ranges.is_empty() {
        let cont = ByteSet::range(0x80, 0xBF);
        prods.extend([
            vec![Symbol::Byte(ByteSet::range(0xC2, 0xDF)), Symbol::Byte(cont)],
            vec![
                Symbol::Byte(ByteSet::single(0xE0)),
                Symbol::Byte(ByteSet::range(0xA0, 0xBF)),
                Symbol::Byte(cont),
            ],
            vec![
                Symbol::Byte(ByteSet::range(0xE1, 0xEC)),
                Symbol::Byte(cont),
                Symbol::Byte(cont),
            ],
            vec![
                Symbol::Byte(ByteSet::single(0xED)),
                Symbol::Byte(ByteSet::range(0x80, 0x9F)),
                Symbol::Byte(cont),
            ],
            vec![
                Symbol::Byte(ByteSet::range(0xEE, 0xEF)),
                Symbol::Byte(cont),
                Symbol::Byte(cont),
            ],
            vec![
                Symbol::Byte(ByteSet::single(0xF0)),
                Symbol::Byte(ByteSet::range(0x90, 0xBF)),
                Symbol::Byte(cont),
                Symbol::Byte(cont),
            ],
            vec![
                Symbol::Byte(ByteSet::range(0xF1, 0xF3)),
                Symbol::Byte(cont),
                Symbol::Byte(cont),
                Symbol::Byte(cont),
            ],
            vec![
                Symbol::Byte(ByteSet::single(0xF4)),
                Symbol::Byte(ByteSet::range(0x80, 0x8F)),
                Symbol::Byte(cont),
                Symbol::Byte(cont),
            ],
        ]);
    }
    builder.add_rule(prods)
}
