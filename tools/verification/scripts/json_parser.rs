#[derive(Clone, Debug, PartialEq)]
enum JVal {
    Null,
    Bool(bool),
    Int(i64),
    Str(String),
    Arr(Vec<JVal>),
    Obj(Vec<(String, JVal)>),
}

impl JVal {
    fn as_str(&self) -> &str {
        match self {
            JVal::Str(s) => s.as_str(),
            other => panic!("expected Str, got {other:?}"),
        }
    }
    fn as_bool(&self) -> bool {
        match self {
            JVal::Bool(b) => *b,
            other => panic!("expected Bool, got {other:?}"),
        }
    }
    fn as_i64(&self) -> i64 {
        match self {
            JVal::Int(n) => *n,
            other => panic!("expected Int, got {other:?}"),
        }
    }
    fn as_u64(&self) -> u64 {
        let n = self.as_i64();
        assert!(n >= 0, "negative int {n}");
        n as u64
    }
    fn as_usize(&self) -> usize {
        self.as_u64() as usize
    }
    fn as_arr(&self) -> &[JVal] {
        match self {
            JVal::Arr(v) => v.as_slice(),
            other => panic!("expected Arr, got {other:?}"),
        }
    }
    fn get(&self, key: &str) -> &JVal {
        match self {
            JVal::Obj(entries) => {
                for (k, v) in entries {
                    if k == key {
                        return v;
                    }
                }
                panic!("missing key {key:?} in {self:?}");
            }
            other => panic!("expected Obj for key {key:?}, got {other:?}"),
        }
    }
    fn try_get(&self, key: &str) -> Option<&JVal> {
        match self {
            JVal::Obj(entries) => {
                for (k, v) in entries {
                    if k == key {
                        return Some(v);
                    }
                }
                None
            }
            _ => None,
        }
    }
    fn as_tla_fn(&self) -> Vec<(String, &JVal)> {
        if let Some(arr) = self.try_get("$fn") {
            arr.as_arr()
                .iter()
                .map(|pair| {
                    let p = pair.as_arr();
                    let ks = match &p[0] {
                        JVal::Str(s) => s.clone(),
                        JVal::Int(n) => n.to_string(),
                        other => panic!("unexpected $fn key {other:?}"),
                    };
                    (ks, &p[1])
                })
                .collect()
        } else if let JVal::Obj(entries) = self {
            entries.iter().map(|(k, v)| (k.clone(), v)).collect()
        } else {
            panic!("expected TLA $fn or Obj, got {self:?}");
        }
    }
    fn tla_fn_get<'a>(&'a self, key_str: &str) -> &'a JVal {
        for (k, v) in self.as_tla_fn() {
            if k == key_str {
                return v;
            }
        }
        panic!("missing $fn key {key_str:?} in {self:?}");
    }
    fn as_tla_set(&self) -> &[JVal] {
        self.get("$set").as_arr()
    }
}

struct JParser<'a> {
    b: &'a [u8],
    i: usize,
}

impl<'a> JParser<'a> {
    fn new(s: &'a str) -> Self {
        Self { b: s.as_bytes(), i: 0 }
    }
    fn skip_ws(&mut self) {
        while self.i < self.b.len() && matches!(self.b[self.i], b' ' | b'\n' | b'\r' | b'\t') {
            self.i += 1;
        }
    }
    fn parse(&mut self) -> JVal {
        self.skip_ws();
        match self.b[self.i] {
            b'"' => JVal::Str(self.parse_str()),
            b'[' => self.parse_arr(),
            b'{' => self.parse_obj(),
            b't' => {
                assert_eq!(&self.b[self.i..self.i + 4], b"true");
                self.i += 4;
                JVal::Bool(true)
            }
            b'f' => {
                assert_eq!(&self.b[self.i..self.i + 5], b"false");
                self.i += 5;
                JVal::Bool(false)
            }
            b'n' => {
                assert_eq!(&self.b[self.i..self.i + 4], b"null");
                self.i += 4;
                JVal::Null
            }
            b'-' | b'0'..=b'9' => self.parse_int(),
            c => panic!("unexpected JSON byte {} at {}", c as char, self.i),
        }
    }
    fn parse_str(&mut self) -> String {
        assert_eq!(self.b[self.i], b'"');
        self.i += 1;
        let mut out = String::new();
        while self.i < self.b.len() {
            let c = self.b[self.i];
            self.i += 1;
            if c == b'"' {
                return out;
            }
            if c == b'\\' {
                let esc = self.b[self.i];
                self.i += 1;
                match esc {
                    b'"' => out.push('"'),
                    b'\\' => out.push('\\'),
                    b'/' => out.push('/'),
                    b'n' => out.push('\n'),
                    b'r' => out.push('\r'),
                    b't' => out.push('\t'),
                    b'u' => {
                        let hex = std::str::from_utf8(&self.b[self.i..self.i + 4]).unwrap();
                        let code = u32::from_str_radix(hex, 16).unwrap();
                        out.push(char::from_u32(code).unwrap());
                        self.i += 4;
                    }
                    other => panic!("unknown escape \\{}", other as char),
                }
            } else {
                out.push(c as char);
            }
        }
        panic!("unterminated JSON string");
    }
    fn parse_int(&mut self) -> JVal {
        let start = self.i;
        if self.b[self.i] == b'-' {
            self.i += 1;
        }
        while self.i < self.b.len() && self.b[self.i].is_ascii_digit() {
            self.i += 1;
        }
        let s = std::str::from_utf8(&self.b[start..self.i]).unwrap();
        JVal::Int(s.parse::<i64>().unwrap())
    }
    fn parse_arr(&mut self) -> JVal {
        assert_eq!(self.b[self.i], b'[');
        self.i += 1;
        let mut items = Vec::new();
        self.skip_ws();
        if self.b[self.i] == b']' {
            self.i += 1;
            return JVal::Arr(items);
        }
        loop {
            items.push(self.parse());
            self.skip_ws();
            if self.b[self.i] == b',' {
                self.i += 1;
            } else {
                assert_eq!(self.b[self.i], b']');
                self.i += 1;
                return JVal::Arr(items);
            }
        }
    }
    fn parse_obj(&mut self) -> JVal {
        assert_eq!(self.b[self.i], b'{');
        self.i += 1;
        let mut entries = Vec::new();
        self.skip_ws();
        if self.b[self.i] == b'}' {
            self.i += 1;
            return JVal::Obj(entries);
        }
        loop {
            self.skip_ws();
            let k = self.parse_str();
            self.skip_ws();
            assert_eq!(self.b[self.i], b':');
            self.i += 1;
            let v = self.parse();
            entries.push((k, v));
            self.skip_ws();
            if self.b[self.i] == b',' {
                self.i += 1;
            } else {
                assert_eq!(self.b[self.i], b'}');
                self.i += 1;
                return JVal::Obj(entries);
            }
        }
    }
}
