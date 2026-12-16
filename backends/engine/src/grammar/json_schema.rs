//! RFC 8259 JSON and JSON Schema Draft 2020-12 / Draft-07 compiler into [`Grammar`].

use std::collections::{BTreeMap, BTreeSet};

use serde_json::{Map, Value};

use super::regex::compile_regex_into;
use super::{ByteSet, Grammar, GrammarBuilder, GrammarError, Production, RuleId, Symbol};

/// Compiles an arbitrary RFC 8259 JSON object (`response_format: {"type": "json_object"}`).
pub fn compile_json_object() -> Result<Grammar, GrammarError> {
    let mut builder = GrammarBuilder::new();
    let obj = json_object_rule(&mut builder);
    let ws = builder.ascii_ws_star();
    let start = builder.add_rule(vec![vec![
        Symbol::Ref(ws),
        Symbol::Ref(obj),
        Symbol::Ref(ws),
    ]]);
    builder.build(start)
}

/// Compiles a JSON Schema value into a byte-level [`Grammar`].
///
/// Validates the schema upfront and supports `$defs`/`definitions` + recursive local `$ref`,
/// `const`, `enum`, `anyOf`, `oneOf`, `allOf`, union `type`, `object` (`properties`, `required`,
/// `additionalProperties`), `array` (`prefixItems`, `items`, `minItems`, `maxItems`), `string`
/// (`minLength`, `maxLength`, `pattern`, `format`), `integer`/`number` (`minimum`/`maximum`),
/// `boolean`, and `null`.
///
/// # Errors
///
/// Returns [`GrammarError`] when `schema` is not a valid JSON Schema or specifies an unsatisfiable
/// constraint.
pub fn compile_json_schema(schema: &Value) -> Result<Grammar, GrammarError> {
    validate_schema(schema)?;
    let mut builder = GrammarBuilder::new();
    let mut compiler = SchemaCompiler {
        root: schema,
        builder: &mut builder,
        refs: BTreeMap::new(),
    };
    let value_rule = compiler.compile_node(schema)?;
    let ws = compiler.builder.ascii_ws_star();
    let start = compiler.builder.add_rule(vec![vec![
        Symbol::Ref(ws),
        Symbol::Ref(value_rule),
        Symbol::Ref(ws),
    ]]);
    builder.build(start)
}

/// Validates `schema` as a JSON Schema object or boolean schema.
pub(crate) fn validate_schema(schema: &Value) -> Result<(), GrammarError> {
    validate_schema_node(schema, 0)
}

fn validate_schema_node(schema: &Value, depth: usize) -> Result<(), GrammarError> {
    if depth > 128 {
        return Err(GrammarError::new("JSON Schema nesting depth exceeds limit"));
    }
    match schema {
        Value::Bool(true) => Ok(()),
        Value::Bool(false) => Err(GrammarError::new(
            "boolean `false` schema accepts no valid JSON values",
        )),
        Value::Object(obj) => {
            if let Some(ty) = obj.get("type") {
                let valid_ty = |s: &str| {
                    matches!(
                        s,
                        "object" | "array" | "string" | "integer" | "number" | "boolean" | "null"
                    )
                };
                match ty {
                    Value::String(s) if valid_ty(s) => {}
                    Value::Array(arr)
                        if !arr.is_empty()
                            && arr.iter().all(|v| v.as_str().is_some_and(valid_ty)) => {}
                    _ => {
                        return Err(GrammarError::new(format!(
                            "invalid JSON Schema `type`: {ty}"
                        )));
                    }
                }
            }
            if let Some(en) = obj.get("enum")
                && !en.as_array().is_some_and(|a| !a.is_empty())
            {
                return Err(GrammarError::new(
                    "JSON Schema `enum` must be a non-empty array",
                ));
            }
            if let Some(req) = obj.get("required")
                && !req
                    .as_array()
                    .is_some_and(|a| a.iter().all(Value::is_string))
            {
                return Err(GrammarError::new(
                    "JSON Schema `required` must be an array of strings",
                ));
            }
            for key in ["minLength", "maxLength", "minItems", "maxItems"] {
                if let Some(v) = obj.get(key)
                    && !v.is_u64()
                {
                    return Err(GrammarError::new(format!(
                        "JSON Schema `{key}` must be a non-negative integer"
                    )));
                }
            }
            for key in ["minimum", "maximum", "exclusiveMinimum", "exclusiveMaximum"] {
                if let Some(v) = obj.get(key)
                    && !v.is_number()
                {
                    return Err(GrammarError::new(format!(
                        "JSON Schema `{key}` must be a number"
                    )));
                }
            }
            if let Some(pat) = obj.get("pattern")
                && !pat.is_string()
            {
                return Err(GrammarError::new("JSON Schema `pattern` must be a string"));
            }
            if let Some(rf) = obj.get("$ref")
                && !rf.is_string()
            {
                return Err(GrammarError::new("JSON Schema `$ref` must be a string"));
            }
            if let Some(props) = obj.get("properties") {
                let Some(map) = props.as_object() else {
                    return Err(GrammarError::new(
                        "JSON Schema `properties` must be an object",
                    ));
                };
                for sub in map.values() {
                    if sub != &Value::Bool(false) {
                        validate_schema_node(sub, depth + 1)?;
                    }
                }
            }
            if let Some(addl) = obj.get("additionalProperties")
                && addl != &Value::Bool(false)
            {
                validate_schema_node(addl, depth + 1)?;
            }
            if let Some(items) = obj.get("items")
                && items != &Value::Bool(false)
            {
                validate_schema_node(items, depth + 1)?;
            }
            for key in ["prefixItems", "anyOf", "oneOf", "allOf"] {
                if let Some(val) = obj.get(key) {
                    let Some(arr) = val.as_array() else {
                        return Err(GrammarError::new(format!(
                            "JSON Schema `{key}` must be an array"
                        )));
                    };
                    if arr.is_empty() && key != "prefixItems" {
                        return Err(GrammarError::new(format!(
                            "JSON Schema `{key}` must be a non-empty array"
                        )));
                    }
                    for sub in arr {
                        if sub != &Value::Bool(false) {
                            validate_schema_node(sub, depth + 1)?;
                        }
                    }
                }
            }
            for key in ["$defs", "definitions"] {
                if let Some(defs) = obj.get(key) {
                    let Some(map) = defs.as_object() else {
                        return Err(GrammarError::new(format!(
                            "JSON Schema `{key}` must be an object"
                        )));
                    };
                    for sub in map.values() {
                        if sub != &Value::Bool(false) {
                            validate_schema_node(sub, depth + 1)?;
                        }
                    }
                }
            }
            Ok(())
        }
        _ => Err(GrammarError::new(
            "JSON Schema must be a JSON object or boolean",
        )),
    }
}

/// Compiles `schema` into an existing [`GrammarBuilder`] (used by tool-call schema compilation).
pub(crate) fn compile_schema_into(
    builder: &mut GrammarBuilder,
    schema: &Value,
) -> Result<RuleId, GrammarError> {
    validate_schema(schema)?;
    let mut compiler = SchemaCompiler {
        root: schema,
        builder,
        refs: BTreeMap::new(),
    };
    compiler.compile_node(schema)
}

struct SchemaCompiler<'a> {
    root: &'a Value,
    builder: &'a mut GrammarBuilder,
    /// Memoized rule IDs for JSON Pointer `$ref` targets (supports recursive schemas).
    refs: BTreeMap<String, RuleId>,
}

impl<'a> SchemaCompiler<'a> {
    fn compile_node(&mut self, schema: &Value) -> Result<RuleId, GrammarError> {
        match schema {
            Value::Bool(true) => Ok(json_value_rule(self.builder)),
            Value::Bool(false) => Err(GrammarError::new(
                "boolean `false` schema accepts no valid JSON values",
            )),
            Value::Object(map) => self.compile_object_schema(map),
            _ => Err(GrammarError::new(
                "JSON Schema node must be a JSON object or boolean",
            )),
        }
    }

    fn compile_object_schema(&mut self, map: &Map<String, Value>) -> Result<RuleId, GrammarError> {
        if let Some(ref_str) = map.get("$ref").and_then(Value::as_str) {
            return self.compile_ref(ref_str);
        }

        if let Some(constant) = map.get("const") {
            return Ok(self.compile_literal_value(constant));
        }

        if let Some(variants) = map.get("enum").and_then(Value::as_array) {
            if variants.is_empty() {
                return Err(GrammarError::new("`enum` must not be empty"));
            }
            let prods: Vec<Production> = variants
                .iter()
                .map(|v| vec![Symbol::Ref(self.compile_literal_value(v))])
                .collect();
            return Ok(self.builder.add_rule(prods));
        }

        if let Some(branches) = map
            .get("anyOf")
            .or_else(|| map.get("oneOf"))
            .and_then(Value::as_array)
        {
            if branches.is_empty() {
                return Err(GrammarError::new("`anyOf`/`oneOf` must not be empty"));
            }
            let mut prods = Vec::with_capacity(branches.len());
            for branch in branches {
                let rule = self.compile_node(branch)?;
                prods.push(vec![Symbol::Ref(rule)]);
            }
            return Ok(self.builder.add_rule(prods));
        }

        if let Some(all) = map.get("allOf").and_then(Value::as_array) {
            if all.is_empty() {
                return Ok(json_value_rule(self.builder));
            }
            if all.len() == 1 {
                return self.compile_node(&all[0]);
            }
            let merged = self.merge_all_of(map, all)?;
            return self.compile_object_schema(&merged);
        }

        // Union type array, e.g. `"type": ["string", "null"]`.
        if let Some(types) = map.get("type").and_then(Value::as_array) {
            if types.is_empty() {
                return Err(GrammarError::new("`type` array must not be empty"));
            }
            let mut prods = Vec::with_capacity(types.len());
            for ty in types {
                let Some(name) = ty.as_str() else {
                    return Err(GrammarError::new("`type` entries must be strings"));
                };
                let rule = self.compile_typed(name, map)?;
                prods.push(vec![Symbol::Ref(rule)]);
            }
            return Ok(self.builder.add_rule(prods));
        }

        if let Some(ty) = map.get("type").and_then(Value::as_str) {
            return self.compile_typed(ty, map);
        }

        // Infer type from structural keywords when `type` is omitted.
        if map.contains_key("properties")
            || map.contains_key("required")
            || map.contains_key("additionalProperties")
        {
            return self.compile_object(map);
        }
        if map.contains_key("items") || map.contains_key("prefixItems") {
            return self.compile_array(map);
        }
        if map.contains_key("pattern")
            || map.contains_key("format")
            || map.contains_key("minLength")
            || map.contains_key("maxLength")
        {
            return self.compile_string(map);
        }
        if map.contains_key("minimum")
            || map.contains_key("maximum")
            || map.contains_key("exclusiveMinimum")
            || map.contains_key("exclusiveMaximum")
        {
            return self.compile_number(map, false);
        }

        Ok(json_value_rule(self.builder))
    }

    fn compile_ref(&mut self, reference: &str) -> Result<RuleId, GrammarError> {
        if let Some(&existing) = self.refs.get(reference) {
            return Ok(existing);
        }
        let target = resolve_pointer(self.root, reference).ok_or_else(|| {
            GrammarError::new(format!(
                "unresolved local `$ref` `{reference}` in JSON Schema"
            ))
        })?;
        // Reserve before recursing so self-referential / mutually recursive schemas terminate.
        let id = self.builder.reserve_rule();
        self.refs.insert(reference.to_owned(), id);
        let body = self.compile_node(target)?;
        self.builder.set_rule(id, vec![vec![Symbol::Ref(body)]]);
        Ok(id)
    }

    fn merge_all_of(
        &self,
        parent: &Map<String, Value>,
        all: &[Value],
    ) -> Result<Map<String, Value>, GrammarError> {
        let mut merged = parent.clone();
        merged.remove("allOf");
        let mut props = merged
            .get("properties")
            .and_then(Value::as_object)
            .cloned()
            .unwrap_or_default();
        let mut req: BTreeSet<String> = merged
            .get("required")
            .and_then(Value::as_array)
            .into_iter()
            .flatten()
            .filter_map(Value::as_str)
            .map(str::to_owned)
            .collect();

        for item in all {
            let resolved = if let Some(ref_str) = item.get("$ref").and_then(Value::as_str) {
                resolve_pointer(self.root, ref_str).ok_or_else(|| {
                    GrammarError::new(format!("unresolved `$ref` `{ref_str}` in `allOf`"))
                })?
            } else {
                item
            };
            let Some(obj) = resolved.as_object() else {
                continue;
            };
            if let Some(p) = obj.get("properties").and_then(Value::as_object) {
                for (k, v) in p {
                    props.insert(k.clone(), v.clone());
                }
            }
            if let Some(r) = obj.get("required").and_then(Value::as_array) {
                for name in r.iter().filter_map(Value::as_str) {
                    req.insert(name.to_owned());
                }
            }
            if let Some(ty) = obj.get("type") {
                merged
                    .entry("type".to_owned())
                    .or_insert_with(|| ty.clone());
            }
            if let Some(ap) = obj.get("additionalProperties") {
                merged.insert("additionalProperties".to_owned(), ap.clone());
            }
        }
        if !props.is_empty() {
            merged.insert("properties".to_owned(), Value::Object(props));
        }
        if !req.is_empty() {
            merged.insert(
                "required".to_owned(),
                Value::Array(req.into_iter().map(Value::String).collect()),
            );
        }
        Ok(merged)
    }

    fn compile_typed(
        &mut self,
        ty: &str,
        map: &Map<String, Value>,
    ) -> Result<RuleId, GrammarError> {
        match ty {
            "object" => self.compile_object(map),
            "array" => self.compile_array(map),
            "string" => self.compile_string(map),
            "integer" => self.compile_number(map, true),
            "number" => self.compile_number(map, false),
            "boolean" => Ok(json_bool_rule(self.builder)),
            "null" => Ok(json_null_rule(self.builder)),
            other => Err(GrammarError::new(format!(
                "unknown JSON Schema type `{other}`"
            ))),
        }
    }

    fn compile_literal_value(&mut self, value: &Value) -> RuleId {
        match value {
            Value::Null => json_null_rule(self.builder),
            Value::Bool(true) => self
                .builder
                .add_rule(vec![vec![Symbol::Literal(b"true".to_vec())]]),
            Value::Bool(false) => self
                .builder
                .add_rule(vec![vec![Symbol::Literal(b"false".to_vec())]]),
            Value::Number(num) => self
                .builder
                .add_rule(vec![vec![Symbol::Literal(num.to_string().into_bytes())]]),
            Value::String(_) => {
                let encoded = serde_json::to_string(value).unwrap_or_else(|_| "\"\"".to_owned());
                self.builder
                    .add_rule(vec![vec![Symbol::Literal(encoded.into_bytes())]])
            }
            Value::Array(items) => {
                let ws = self.builder.ascii_ws_star();
                let mut seq = vec![Symbol::Byte(ByteSet::single(b'['))];
                for (i, item) in items.iter().enumerate() {
                    if i > 0 {
                        seq.push(Symbol::Ref(ws));
                        seq.push(Symbol::Byte(ByteSet::single(b',')));
                    }
                    seq.push(Symbol::Ref(ws));
                    let r = self.compile_literal_value(item);
                    seq.push(Symbol::Ref(r));
                }
                seq.push(Symbol::Ref(ws));
                seq.push(Symbol::Byte(ByteSet::single(b']')));
                self.builder.add_rule(vec![seq])
            }
            Value::Object(obj) => {
                let ws = self.builder.ascii_ws_star();
                let mut seq = vec![Symbol::Byte(ByteSet::single(b'{'))];
                for (i, (k, v)) in obj.iter().enumerate() {
                    if i > 0 {
                        seq.push(Symbol::Ref(ws));
                        seq.push(Symbol::Byte(ByteSet::single(b',')));
                    }
                    seq.push(Symbol::Ref(ws));
                    let key_lit = serde_json::to_string(k).unwrap_or_default().into_bytes();
                    seq.push(Symbol::Literal(key_lit));
                    seq.push(Symbol::Ref(ws));
                    seq.push(Symbol::Byte(ByteSet::single(b':')));
                    seq.push(Symbol::Ref(ws));
                    let r = self.compile_literal_value(v);
                    seq.push(Symbol::Ref(r));
                }
                seq.push(Symbol::Ref(ws));
                seq.push(Symbol::Byte(ByteSet::single(b'}')));
                self.builder.add_rule(vec![seq])
            }
        }
    }

    fn compile_object(&mut self, map: &Map<String, Value>) -> Result<RuleId, GrammarError> {
        let props = map.get("properties").and_then(Value::as_object);
        let required: BTreeSet<&str> = map
            .get("required")
            .and_then(Value::as_array)
            .into_iter()
            .flatten()
            .filter_map(Value::as_str)
            .collect();

        let additional = match map.get("additionalProperties") {
            None | Some(Value::Bool(true)) => Some(json_value_rule(self.builder)),
            Some(Value::Bool(false)) => None,
            Some(schema) => Some(self.compile_node(schema)?),
        };

        let Some(props) = props else {
            // No declared properties: open object with `additional` value type or empty `{}`.
            let ws = self.builder.ascii_ws_star();
            return match additional {
                None => Ok(self.builder.add_rule(vec![vec![
                    Symbol::Byte(ByteSet::single(b'{')),
                    Symbol::Ref(ws),
                    Symbol::Byte(ByteSet::single(b'}')),
                ]])),
                Some(val_rule) => Ok(open_object_rule(self.builder, val_rule)),
            };
        };

        // Compile each declared property into `"key" ws ":" ws <value>` in schema order, plus any
        // required keys omitted from `properties` (constrained by `additionalProperties` or any).
        let ws = self.builder.ascii_ws_star();
        let mut entries: Vec<(RuleId, bool)> = Vec::with_capacity(props.len());
        let mut seen = BTreeSet::new();
        for (name, prop_schema) in props {
            seen.insert(name.as_str());
            let val_rule = self.compile_node(prop_schema)?;
            let key_bytes = serde_json::to_string(name).unwrap_or_default().into_bytes();
            let pair_rule = self.builder.add_rule(vec![vec![
                Symbol::Literal(key_bytes),
                Symbol::Ref(ws),
                Symbol::Byte(ByteSet::single(b':')),
                Symbol::Ref(ws),
                Symbol::Ref(val_rule),
            ]]);
            entries.push((pair_rule, required.contains(name.as_str())));
        }
        for req_name in &required {
            if !seen.contains(req_name) {
                let val_rule = additional.ok_or_else(|| {
                    GrammarError::new(format!(
                        "required property `{req_name}` is absent from `properties` while \
                         `additionalProperties` is false"
                    ))
                })?;
                let key_bytes = serde_json::to_string(req_name)
                    .unwrap_or_default()
                    .into_bytes();
                let pair_rule = self.builder.add_rule(vec![vec![
                    Symbol::Literal(key_bytes),
                    Symbol::Ref(ws),
                    Symbol::Byte(ByteSet::single(b':')),
                    Symbol::Ref(ws),
                    Symbol::Ref(val_rule),
                ]]);
                entries.push((pair_rule, true));
            }
        }

        // Linear O(N) state chain `(after_none[i], after_some[i])` enforcing exact comma
        // placement and required/optional presence with zero exponential blowup.
        let extra_tail = match additional {
            None => (
                self.builder.add_rule(vec![vec![]]),
                self.builder.add_rule(vec![vec![]]),
            ),
            Some(val_rule) => {
                let key_rule = json_string_rule(self.builder);
                let extra_pair = self.builder.add_rule(vec![vec![
                    Symbol::Ref(key_rule),
                    Symbol::Ref(ws),
                    Symbol::Byte(ByteSet::single(b':')),
                    Symbol::Ref(ws),
                    Symbol::Ref(val_rule),
                ]]);
                let more = self.builder.reserve_rule();
                self.builder.set_rule(
                    more,
                    vec![
                        vec![],
                        vec![
                            Symbol::Ref(ws),
                            Symbol::Byte(ByteSet::single(b',')),
                            Symbol::Ref(ws),
                            Symbol::Ref(extra_pair),
                            Symbol::Ref(more),
                        ],
                    ],
                );
                let from_none = self.builder.add_rule(vec![
                    vec![],
                    vec![Symbol::Ref(extra_pair), Symbol::Ref(more)],
                ]);
                (from_none, more)
            }
        };

        let mut next_none = extra_tail.0;
        let mut next_some = extra_tail.1;
        for &(pair_rule, is_req) in entries.iter().rev() {
            let cur_none = if is_req {
                self.builder
                    .add_rule(vec![vec![Symbol::Ref(pair_rule), Symbol::Ref(next_some)]])
            } else {
                self.builder.add_rule(vec![
                    vec![Symbol::Ref(pair_rule), Symbol::Ref(next_some)],
                    vec![Symbol::Ref(next_none)],
                ])
            };
            let comma_pair = vec![
                Symbol::Ref(ws),
                Symbol::Byte(ByteSet::single(b',')),
                Symbol::Ref(ws),
                Symbol::Ref(pair_rule),
                Symbol::Ref(next_some),
            ];
            let cur_some = if is_req {
                self.builder.add_rule(vec![comma_pair])
            } else {
                self.builder
                    .add_rule(vec![comma_pair, vec![Symbol::Ref(next_some)]])
            };
            next_none = cur_none;
            next_some = cur_some;
        }

        Ok(self.builder.add_rule(vec![vec![
            Symbol::Byte(ByteSet::single(b'{')),
            Symbol::Ref(ws),
            Symbol::Ref(next_none),
            Symbol::Ref(ws),
            Symbol::Byte(ByteSet::single(b'}')),
        ]]))
    }

    fn compile_array(&mut self, map: &Map<String, Value>) -> Result<RuleId, GrammarError> {
        let ws = self.builder.ascii_ws_star();
        let min_items = map
            .get("minItems")
            .and_then(Value::as_u64)
            .map(|n| usize::try_from(n).unwrap_or(usize::MAX))
            .unwrap_or(0);
        let max_items = map
            .get("maxItems")
            .and_then(Value::as_u64)
            .map(|n| usize::try_from(n).unwrap_or(usize::MAX));
        if let Some(max) = max_items
            && max < min_items
        {
            return Err(GrammarError::new(format!(
                "`maxItems` ({max}) is less than `minItems` ({min_items})"
            )));
        }

        let mut prefix_rules = Vec::new();
        if let Some(prefix) = map.get("prefixItems").and_then(Value::as_array) {
            for item in prefix {
                prefix_rules.push(self.compile_node(item)?);
            }
        }

        let rest_rule = match map.get("items") {
            None | Some(Value::Bool(true)) => Some(json_value_rule(self.builder)),
            Some(Value::Bool(false)) => None,
            Some(schema) => Some(self.compile_node(schema)?),
        };

        if !prefix_rules.is_empty() {
            // Fixed tuple prefix followed by optional `rest_rule` items up to `max_items`.
            let max_total = match (rest_rule, max_items) {
                (None, Some(m)) => Some(m.min(prefix_rules.len())),
                (None, None) => Some(prefix_rules.len()),
                (Some(_), m) => m,
            };
            if let Some(max_t) = max_total
                && min_items > max_t
            {
                return Err(GrammarError::new(
                    "`minItems` exceeds maximum allowed tuple length",
                ));
            }
            let effective_prefix = max_total
                .map(|m| m.min(prefix_rules.len()))
                .unwrap_or(prefix_rules.len());
            let tail_min = min_items.saturating_sub(effective_prefix);
            let tail_max = max_total.map(|m| m.saturating_sub(effective_prefix));

            let tail = match rest_rule {
                Some(item) if tail_max != Some(0) => {
                    build_array_tail(self.builder, item, ws, tail_min, tail_max)?
                }
                _ => self.builder.add_rule(vec![vec![]]),
            };

            let mut next = tail;
            for (i, &rule) in prefix_rules[..effective_prefix].iter().enumerate().rev() {
                let mut with_item = Vec::new();
                if i > 0 {
                    with_item.push(Symbol::Ref(ws));
                    with_item.push(Symbol::Byte(ByteSet::single(b',')));
                    with_item.push(Symbol::Ref(ws));
                }
                with_item.push(Symbol::Ref(rule));
                with_item.push(Symbol::Ref(next));
                next = if i < min_items {
                    self.builder.add_rule(vec![with_item])
                } else {
                    self.builder.add_rule(vec![vec![], with_item])
                };
            }
            return Ok(self.builder.add_rule(vec![vec![
                Symbol::Byte(ByteSet::single(b'[')),
                Symbol::Ref(ws),
                Symbol::Ref(next),
                Symbol::Ref(ws),
                Symbol::Byte(ByteSet::single(b']')),
            ]]));
        }

        let Some(item_rule) = rest_rule else {
            if min_items > 0 {
                return Err(GrammarError::new(
                    "`items: false` is incompatible with `minItems > 0`",
                ));
            }
            return Ok(self.builder.add_rule(vec![vec![
                Symbol::Byte(ByteSet::single(b'[')),
                Symbol::Ref(ws),
                Symbol::Byte(ByteSet::single(b']')),
            ]]));
        };

        if max_items == Some(0) {
            return Ok(self.builder.add_rule(vec![vec![
                Symbol::Byte(ByteSet::single(b'[')),
                Symbol::Ref(ws),
                Symbol::Byte(ByteSet::single(b']')),
            ]]));
        }

        // First element + remaining `(min-1..max-1)` comma-separated elements.
        let tail_min = min_items.saturating_sub(1);
        let tail_max = max_items.map(|m| m.saturating_sub(1));
        let tail = build_array_tail(self.builder, item_rule, ws, tail_min, tail_max)?;
        let non_empty = vec![Symbol::Ref(item_rule), Symbol::Ref(tail)];
        let inner = if min_items == 0 {
            self.builder.add_rule(vec![vec![], non_empty])
        } else {
            self.builder.add_rule(vec![non_empty])
        };
        Ok(self.builder.add_rule(vec![vec![
            Symbol::Byte(ByteSet::single(b'[')),
            Symbol::Ref(ws),
            Symbol::Ref(inner),
            Symbol::Ref(ws),
            Symbol::Byte(ByteSet::single(b']')),
        ]]))
    }

    fn compile_string(&mut self, map: &Map<String, Value>) -> Result<RuleId, GrammarError> {
        if let Some(pattern) = map.get("pattern").and_then(Value::as_str) {
            let inner = compile_regex_into(self.builder, pattern, true)?;
            return Ok(self.builder.add_rule(vec![vec![
                Symbol::Byte(ByteSet::single(b'"')),
                Symbol::Ref(inner),
                Symbol::Byte(ByteSet::single(b'"')),
            ]]));
        }

        if let Some(format) = map.get("format").and_then(Value::as_str)
            && let Some(fmt_pattern) = format_regex(format)
        {
            let inner = compile_regex_into(self.builder, fmt_pattern, true)?;
            return Ok(self.builder.add_rule(vec![vec![
                Symbol::Byte(ByteSet::single(b'"')),
                Symbol::Ref(inner),
                Symbol::Byte(ByteSet::single(b'"')),
            ]]));
        }

        let min_len = map
            .get("minLength")
            .and_then(Value::as_u64)
            .map(|n| usize::try_from(n).unwrap_or(usize::MAX));
        let max_len = map
            .get("maxLength")
            .and_then(Value::as_u64)
            .map(|n| usize::try_from(n).unwrap_or(usize::MAX));
        if let (Some(min), Some(max)) = (min_len, max_len)
            && max < min
        {
            return Err(GrammarError::new(format!(
                "`maxLength` ({max}) is less than `minLength` ({min})"
            )));
        }

        if min_len.is_none() && max_len.is_none() {
            return Ok(json_string_rule(self.builder));
        }

        let min = min_len.unwrap_or(0);
        if min > 512 || max_len.is_some_and(|m| m > 512) {
            // Very large length bounds fall back cleanly to valid JSON string without gigantic
            // unrolled chains.
            return Ok(json_string_rule(self.builder));
        }
        let ch = json_string_char(self.builder);
        let mut seq = vec![Symbol::Byte(ByteSet::single(b'"'))];
        seq.extend(std::iter::repeat_n(Symbol::Ref(ch), min));
        match max_len {
            None => {
                let star = json_string_chars_star(self.builder);
                seq.push(Symbol::Ref(star));
            }
            Some(max) => {
                if max > min {
                    let opt = self.builder.add_rule(vec![vec![], vec![Symbol::Ref(ch)]]);
                    seq.extend(std::iter::repeat_n(Symbol::Ref(opt), max - min));
                }
            }
        }
        seq.push(Symbol::Byte(ByteSet::single(b'"')));
        Ok(self.builder.add_rule(vec![seq]))
    }

    fn compile_number(
        &mut self,
        map: &Map<String, Value>,
        integer_only: bool,
    ) -> Result<RuleId, GrammarError> {
        let non_negative = map
            .get("minimum")
            .and_then(Value::as_f64)
            .is_some_and(|v| v >= 0.0)
            || map
                .get("exclusiveMinimum")
                .and_then(Value::as_f64)
                .is_some_and(|v| v >= 0.0);
        Ok(match (integer_only, non_negative) {
            (true, true) => json_uint_rule(self.builder),
            (true, false) => json_int_rule(self.builder),
            (false, true) => json_unumber_rule(self.builder),
            (false, false) => json_number_rule(self.builder),
        })
    }
}

/// Builds `, item` repeated between `min` and `max` times.
fn build_array_tail(
    builder: &mut GrammarBuilder,
    item: RuleId,
    ws: RuleId,
    min: usize,
    max: Option<usize>,
) -> Result<RuleId, GrammarError> {
    if min > 256 || max.is_some_and(|m| m > 256) {
        return Err(GrammarError::new(
            "`minItems`/`maxItems` exceeds maximum supported bounded unroll (256)",
        ));
    }
    let sep_item = builder.add_rule(vec![vec![
        Symbol::Ref(ws),
        Symbol::Byte(ByteSet::single(b',')),
        Symbol::Ref(ws),
        Symbol::Ref(item),
    ]]);
    match max {
        None => {
            let star = builder.reserve_rule();
            builder.set_rule(
                star,
                vec![vec![], vec![Symbol::Ref(sep_item), Symbol::Ref(star)]],
            );
            if min == 0 {
                Ok(star)
            } else {
                let mut seq = vec![Symbol::Ref(sep_item); min];
                seq.push(Symbol::Ref(star));
                Ok(builder.add_rule(vec![seq]))
            }
        }
        Some(max_n) => {
            let mut seq = vec![Symbol::Ref(sep_item); min];
            if max_n > min {
                let opt = builder.add_rule(vec![vec![], vec![Symbol::Ref(sep_item)]]);
                seq.extend(std::iter::repeat_n(Symbol::Ref(opt), max_n - min));
            }
            Ok(builder.add_rule(vec![seq]))
        }
    }
}

/// Resolves a local JSON Pointer `$ref` (`"#"`, `"#/$defs/Foo"`, `"#/definitions/Bar"`).
fn resolve_pointer<'a>(root: &'a Value, reference: &str) -> Option<&'a Value> {
    if reference == "#" {
        return Some(root);
    }
    let pointer = reference.strip_prefix('#')?;
    root.pointer(pointer)
}

/// Built-in JSON Schema string format regexes (RFC 3339 / RFC 4122 / common formats).
fn format_regex(format: &str) -> Option<&'static str> {
    match format {
        "date" => Some(r"[0-9]{4}-[0-9]{2}-[0-9]{2}"),
        "time" => Some(r"[0-9]{2}:[0-9]{2}:[0-9]{2}(\.[0-9]+)?(Z|[+-][0-9]{2}:[0-9]{2})"),
        "date-time" => Some(
            r"[0-9]{4}-[0-9]{2}-[0-9]{2}[Tt][0-9]{2}:[0-9]{2}:[0-9]{2}(\.[0-9]+)?(Z|[+-][0-9]{2}:[0-9]{2})",
        ),
        "uuid" => {
            Some(r"[0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{12}")
        }
        "email" => Some(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}"),
        "uri" => Some(r"[A-Za-z][A-Za-z0-9+.-]*://[^\s]+"),
        _ => None,
    }
}

/// Shared RFC 8259 JSON primitive & recursive value rules.
fn json_null_rule(builder: &mut GrammarBuilder) -> RuleId {
    builder.cached("json_null", |_| {
        vec![vec![Symbol::Literal(b"null".to_vec())]]
    })
}

fn json_bool_rule(builder: &mut GrammarBuilder) -> RuleId {
    builder.cached("json_bool", |_| {
        vec![
            vec![Symbol::Literal(b"true".to_vec())],
            vec![Symbol::Literal(b"false".to_vec())],
        ]
    })
}

fn json_digits_plus(builder: &mut GrammarBuilder) -> RuleId {
    builder.cached("json_digits_plus", |b| {
        let self_id = b.cache["json_digits_plus"];
        let digits = ByteSet::range(b'0', b'9');
        vec![
            vec![Symbol::Byte(digits)],
            vec![Symbol::Byte(digits), Symbol::Ref(self_id)],
        ]
    })
}

fn json_digits_star(builder: &mut GrammarBuilder) -> RuleId {
    builder.cached("json_digits_star", |b| {
        let self_id = b.cache["json_digits_star"];
        let digits = ByteSet::range(b'0', b'9');
        vec![vec![], vec![Symbol::Byte(digits), Symbol::Ref(self_id)]]
    })
}

fn json_uint_rule(builder: &mut GrammarBuilder) -> RuleId {
    builder.cached("json_uint", |b| {
        let tail = json_digits_star(b);
        vec![
            vec![Symbol::Byte(ByteSet::single(b'0'))],
            vec![Symbol::Byte(ByteSet::range(b'1', b'9')), Symbol::Ref(tail)],
        ]
    })
}

fn json_int_rule(builder: &mut GrammarBuilder) -> RuleId {
    builder.cached("json_int", |b| {
        let uint = json_uint_rule(b);
        vec![
            vec![Symbol::Ref(uint)],
            vec![Symbol::Byte(ByteSet::single(b'-')), Symbol::Ref(uint)],
        ]
    })
}

fn json_frac_exp_opt(builder: &mut GrammarBuilder) -> RuleId {
    builder.cached("json_frac_exp_opt", |b| {
        let digits = json_digits_plus(b);
        let frac = b.add_rule(vec![
            vec![],
            vec![Symbol::Byte(ByteSet::single(b'.')), Symbol::Ref(digits)],
        ]);
        let sign = b.add_rule(vec![
            vec![],
            vec![Symbol::Byte(ByteSet::from_bytes(*b"+-"))],
        ]);
        let exp = b.add_rule(vec![
            vec![],
            vec![
                Symbol::Byte(ByteSet::from_bytes(*b"eE")),
                Symbol::Ref(sign),
                Symbol::Ref(digits),
            ],
        ]);
        vec![vec![Symbol::Ref(frac), Symbol::Ref(exp)]]
    })
}

fn json_unumber_rule(builder: &mut GrammarBuilder) -> RuleId {
    builder.cached("json_unumber", |b| {
        let uint = json_uint_rule(b);
        let suffix = json_frac_exp_opt(b);
        vec![vec![Symbol::Ref(uint), Symbol::Ref(suffix)]]
    })
}

fn json_number_rule(builder: &mut GrammarBuilder) -> RuleId {
    builder.cached("json_number", |b| {
        let int = json_int_rule(b);
        let suffix = json_frac_exp_opt(b);
        vec![vec![Symbol::Ref(int), Symbol::Ref(suffix)]]
    })
}

fn json_string_char(builder: &mut GrammarBuilder) -> RuleId {
    builder.cached("json_string_char", |_| {
        let mut unescaped = ByteSet::range(0x20, 0x7E);
        unescaped.remove(b'"');
        unescaped.remove(b'\\');
        let simple_esc = ByteSet::from_bytes(*b"\"\\/bfnrt");
        let hex = ByteSet::range(b'0', b'9')
            .union(ByteSet::range(b'a', b'f'))
            .union(ByteSet::range(b'A', b'F'));
        let cont = ByteSet::range(0x80, 0xBF);
        vec![
            vec![Symbol::Byte(unescaped)],
            vec![
                Symbol::Byte(ByteSet::single(b'\\')),
                Symbol::Byte(simple_esc),
            ],
            vec![
                Symbol::Literal(b"\\u".to_vec()),
                Symbol::Byte(hex),
                Symbol::Byte(hex),
                Symbol::Byte(hex),
                Symbol::Byte(hex),
            ],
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
        ]
    })
}

fn json_string_chars_star(builder: &mut GrammarBuilder) -> RuleId {
    builder.cached("json_string_chars_star", |b| {
        let self_id = b.cache["json_string_chars_star"];
        let ch = json_string_char(b);
        vec![vec![], vec![Symbol::Ref(ch), Symbol::Ref(self_id)]]
    })
}

pub(crate) fn json_string_rule(builder: &mut GrammarBuilder) -> RuleId {
    builder.cached("json_string", |b| {
        let chars = json_string_chars_star(b);
        vec![vec![
            Symbol::Byte(ByteSet::single(b'"')),
            Symbol::Ref(chars),
            Symbol::Byte(ByteSet::single(b'"')),
        ]]
    })
}

fn json_array_rule(builder: &mut GrammarBuilder) -> RuleId {
    builder.cached("json_array", |b| {
        let ws = b.ascii_ws_star();
        let val = json_value_rule(b);
        let more = b.reserve_rule();
        b.set_rule(
            more,
            vec![
                vec![],
                vec![
                    Symbol::Ref(ws),
                    Symbol::Byte(ByteSet::single(b',')),
                    Symbol::Ref(ws),
                    Symbol::Ref(val),
                    Symbol::Ref(more),
                ],
            ],
        );
        vec![
            vec![
                Symbol::Byte(ByteSet::single(b'[')),
                Symbol::Ref(ws),
                Symbol::Byte(ByteSet::single(b']')),
            ],
            vec![
                Symbol::Byte(ByteSet::single(b'[')),
                Symbol::Ref(ws),
                Symbol::Ref(val),
                Symbol::Ref(more),
                Symbol::Ref(ws),
                Symbol::Byte(ByteSet::single(b']')),
            ],
        ]
    })
}

fn open_object_rule(builder: &mut GrammarBuilder, val: RuleId) -> RuleId {
    let ws = builder.ascii_ws_star();
    let key = json_string_rule(builder);
    let pair = builder.add_rule(vec![vec![
        Symbol::Ref(key),
        Symbol::Ref(ws),
        Symbol::Byte(ByteSet::single(b':')),
        Symbol::Ref(ws),
        Symbol::Ref(val),
    ]]);
    let more = builder.reserve_rule();
    builder.set_rule(
        more,
        vec![
            vec![],
            vec![
                Symbol::Ref(ws),
                Symbol::Byte(ByteSet::single(b',')),
                Symbol::Ref(ws),
                Symbol::Ref(pair),
                Symbol::Ref(more),
            ],
        ],
    );
    builder.add_rule(vec![
        vec![
            Symbol::Byte(ByteSet::single(b'{')),
            Symbol::Ref(ws),
            Symbol::Byte(ByteSet::single(b'}')),
        ],
        vec![
            Symbol::Byte(ByteSet::single(b'{')),
            Symbol::Ref(ws),
            Symbol::Ref(pair),
            Symbol::Ref(more),
            Symbol::Ref(ws),
            Symbol::Byte(ByteSet::single(b'}')),
        ],
    ])
}

pub(crate) fn json_object_rule(builder: &mut GrammarBuilder) -> RuleId {
    builder.cached("json_object", |b| {
        let val = json_value_rule(b);
        let obj = open_object_rule(b, val);
        vec![vec![Symbol::Ref(obj)]]
    })
}

pub(crate) fn json_value_rule(builder: &mut GrammarBuilder) -> RuleId {
    builder.cached("json_value", |b| {
        let obj = json_object_rule(b);
        let arr = json_array_rule(b);
        let s = json_string_rule(b);
        let num = json_number_rule(b);
        let boolean = json_bool_rule(b);
        let null = json_null_rule(b);
        vec![
            vec![Symbol::Ref(obj)],
            vec![Symbol::Ref(arr)],
            vec![Symbol::Ref(s)],
            vec![Symbol::Ref(num)],
            vec![Symbol::Ref(boolean)],
            vec![Symbol::Ref(null)],
        ]
    })
}
