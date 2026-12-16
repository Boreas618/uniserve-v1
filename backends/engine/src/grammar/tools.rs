//! Tool-call constrained decoding compiler for `tool_choice: "required"` and named function
//! calls (`tool_choice: {"type": "function", "function": {"name": "..."}}`), across every
//! [`ToolCallFormat`] (`Json`, `Xml`, `ControlJson`, `Dsml`) and `parallel_tool_calls`.

use std::collections::BTreeSet;

use serde::Deserialize;
use serde_json::Value;

use super::json_schema::{compile_schema_into, json_object_rule};
use super::regex::compile_regex_into;
use super::{ByteSet, Grammar, GrammarBuilder, GrammarError, Production, RuleId, Symbol};

/// Model tool-call wire format declared by `Processor::formats`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ToolCallFormat {
    /// `<tool_call>\n{"name": "...", "arguments": {...}}\n</tool_call>`.
    Json,
    /// `<tool_call>\n<function=NAME>\n<parameter=P>\nVAL\n</parameter>\n</function>\n</tool_call>`.
    Xml,
    /// `<ctrl3>{"name": "...", "arguments": {...}}<ctrl4>`.
    ControlJson,
    /// DeepSeek-V4.1 `<｜DSML｜ calls>...</｜DSML｜ calls>`.
    Dsml,
}

impl ToolCallFormat {
    /// Resolves a format from its canonical name declared by `MessageFormats::tool_call_format`.
    pub fn from_name(name: &str) -> Option<Self> {
        match name {
            "json" => Some(Self::Json),
            "xml" => Some(Self::Xml),
            "control_json" => Some(Self::ControlJson),
            "dsml" => Some(Self::Dsml),
            _ => None,
        }
    }

    fn delimiters(self) -> (&'static str, &'static str) {
        match self {
            Self::Json => ("<tool_call>\n", "\n</tool_call>"),
            Self::Xml => ("<tool_call>", "</tool_call>"),
            Self::ControlJson => ("<ctrl3>", "<ctrl4>"),
            Self::Dsml => ("<｜DSML｜ calls>", "</｜DSML｜ calls>"),
        }
    }
}

/// Function tool definition parsed from an OpenAI `tools` JSON array.
#[derive(Clone, Debug, PartialEq)]
pub struct ToolDef {
    pub name: String,
    pub parameters: Value,
}

/// Parses an OpenAI `tools` JSON array (`[{"type": "function", "function": {...}}]`).
pub fn parse_tools_json(tools_json: &str) -> Result<Vec<ToolDef>, GrammarError> {
    #[derive(Deserialize)]
    struct WireTool {
        function: WireFunction,
    }
    #[derive(Deserialize)]
    struct WireFunction {
        name: String,
        #[serde(default)]
        parameters: Value,
    }
    let parsed: Vec<WireTool> = serde_json::from_str(tools_json)
        .map_err(|err| GrammarError::new(format!("invalid `tools` JSON: {err}")))?;
    Ok(parsed
        .into_iter()
        .map(|t| ToolDef {
            name: t.function.name,
            parameters: t.function.parameters,
        })
        .collect())
}

/// Tool-call constraint selected by a chat request's `tool_choice` and `parallel_tool_calls`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ToolChoiceConstraint {
    /// Model must invoke at least one declared tool (`tool_choice: "required"`).
    Required { parallel: bool },
    /// Model must invoke the specific named tool (`tool_choice: {"type": "function", ...}`).
    Named { name: String, parallel: bool },
}

/// Compiles a tool-call constraint into a byte-level [`Grammar`] matching `format` and the
/// declared `tools`' JSON Schemas.
///
/// # Errors
///
/// Returns [`GrammarError`] if `tools` is empty, a named function is absent from `tools`, or a
/// tool's parameter schema is invalid.
pub fn compile_tool_call(
    format: ToolCallFormat,
    tools: &[ToolDef],
    choice: &ToolChoiceConstraint,
) -> Result<Grammar, GrammarError> {
    if tools.is_empty() {
        return Err(GrammarError::new(
            "`tool_choice` requires at least one declared tool",
        ));
    }

    let functions: Vec<&ToolDef> = tools.iter().collect();

    let (selected, parallel): (Vec<&ToolDef>, bool) = match choice {
        ToolChoiceConstraint::Required { parallel } => (functions, *parallel),
        ToolChoiceConstraint::Named { name, parallel } => {
            let found = functions
                .into_iter()
                .find(|f| f.name == *name)
                .ok_or_else(|| {
                    GrammarError::new(format!(
                        "tool_choice names `{name}`, which is not in `tools`"
                    ))
                })?;
            (vec![found], *parallel)
        }
    };

    let mut builder = GrammarBuilder::new();
    let start = match format {
        ToolCallFormat::Json => compile_json_calls(&mut builder, &selected, parallel)?,
        ToolCallFormat::ControlJson => {
            compile_control_json_calls(&mut builder, &selected, parallel)?
        }
        ToolCallFormat::Xml => compile_xml_calls(&mut builder, &selected, parallel)?,
        ToolCallFormat::Dsml => compile_dsml_calls(&mut builder, &selected, parallel)?,
    };
    builder.build(start)
}

/// `<tool_call>\n{"name": "NAME", "arguments": <SCHEMA>}\n</tool_call>` (1 or 1+ calls).
fn compile_json_calls(
    builder: &mut GrammarBuilder,
    tools: &[&ToolDef],
    parallel: bool,
) -> Result<RuleId, GrammarError> {
    let (open, close) = ToolCallFormat::Json.delimiters();
    let one = compile_json_wrapped_call(builder, tools, open, close)?;
    Ok(repeat_calls(builder, one, parallel, b"\n"))
}

/// `<ctrl3>{"name": "NAME", "arguments": <SCHEMA>}<ctrl4>` (1 or 1+ calls).
fn compile_control_json_calls(
    builder: &mut GrammarBuilder,
    tools: &[&ToolDef],
    parallel: bool,
) -> Result<RuleId, GrammarError> {
    let (open, close) = ToolCallFormat::ControlJson.delimiters();
    let one = compile_json_wrapped_call(builder, tools, open, close)?;
    Ok(repeat_calls(builder, one, parallel, b""))
}

fn compile_json_wrapped_call(
    builder: &mut GrammarBuilder,
    tools: &[&ToolDef],
    open: &str,
    close: &str,
) -> Result<RuleId, GrammarError> {
    let ws = builder.ascii_ws_star();
    let mut alts = Vec::with_capacity(tools.len());
    for tool in tools {
        let args = compile_tool_args_schema(builder, tool)?;
        let name_json = serde_json::to_string(&tool.name).unwrap_or_default();
        let header = format!("{open}{{\"name\": {name_json}, \"arguments\": ");
        alts.push(vec![
            Symbol::Literal(header.into_bytes()),
            Symbol::Ref(ws),
            Symbol::Ref(args),
            Symbol::Ref(ws),
            Symbol::Literal(format!("}}{close}").into_bytes()),
        ]);
    }
    Ok(builder.add_rule(alts))
}

/// `<tool_call>\n<function=NAME>\n(<parameter=P>\nVAL\n</parameter>\n)*</function>\n</tool_call>`.
fn compile_xml_calls(
    builder: &mut GrammarBuilder,
    tools: &[&ToolDef],
    parallel: bool,
) -> Result<RuleId, GrammarError> {
    let (open, close) = ToolCallFormat::Xml.delimiters();
    let mut alts = Vec::with_capacity(tools.len());
    for tool in tools {
        let params_rule = compile_xml_params(builder, tool)?;
        let open_lit = format!("{open}\n<function={}>\n", tool.name);
        let close_lit = format!("</function>\n{close}");
        alts.push(vec![
            Symbol::Literal(open_lit.into_bytes()),
            Symbol::Ref(params_rule),
            Symbol::Literal(close_lit.into_bytes()),
        ]);
    }
    let one = builder.add_rule(alts);
    Ok(repeat_calls(builder, one, parallel, b"\n"))
}

fn compile_xml_params(
    builder: &mut GrammarBuilder,
    tool: &ToolDef,
) -> Result<RuleId, GrammarError> {
    let schema = &tool.parameters;
    let props = schema.get("properties").and_then(Value::as_object);
    let required: BTreeSet<&str> = schema
        .get("required")
        .and_then(Value::as_array)
        .into_iter()
        .flatten()
        .filter_map(Value::as_str)
        .collect();

    let Some(props) = props else {
        return Ok(builder.add_rule(vec![vec![]]));
    };

    let mut seq = Vec::new();
    for (name, prop_schema) in props {
        let is_str = is_string_schema(prop_schema);
        let close_tag = b"\n</parameter>\n";
        let elem = if is_str {
            if let Some(constrained) = compile_raw_string_schema(builder, prop_schema)? {
                builder.add_rule(vec![vec![
                    Symbol::Literal(format!("<parameter={name}>\n").into_bytes()),
                    Symbol::Ref(constrained),
                    Symbol::Literal(close_tag.to_vec()),
                ]])
            } else {
                let until = builder.bytes_until(close_tag);
                builder.add_rule(vec![vec![
                    Symbol::Literal(format!("<parameter={name}>\n").into_bytes()),
                    Symbol::Ref(until),
                ]])
            }
        } else {
            let val = compile_schema_into(builder, prop_schema)?;
            builder.add_rule(vec![vec![
                Symbol::Literal(format!("<parameter={name}>\n").into_bytes()),
                Symbol::Ref(val),
                Symbol::Literal(close_tag.to_vec()),
            ]])
        };
        if required.contains(name.as_str()) {
            seq.push(Symbol::Ref(elem));
        } else {
            let opt = builder.add_rule(vec![vec![], vec![Symbol::Ref(elem)]]);
            seq.push(Symbol::Ref(opt));
        }
    }
    Ok(builder.add_rule(vec![seq]))
}

/// DeepSeek-V4.1 DSML format:
/// ```text
/// <｜DSML｜ calls>
/// <｜DSML｜ invoke name="NAME">
/// <｜DSML｜ parameter name="P" string="true|false">VALUE</｜DSML｜ parameter>
/// </｜DSML｜ invoke>
/// </｜DSML｜ calls>
/// ```
fn compile_dsml_calls(
    builder: &mut GrammarBuilder,
    tools: &[&ToolDef],
    parallel: bool,
) -> Result<RuleId, GrammarError> {
    let (open, close) = ToolCallFormat::Dsml.delimiters();
    let mut invoke_alts = Vec::with_capacity(tools.len());
    for tool in tools {
        let params_rule = compile_dsml_params(builder, tool)?;
        let invoke_open = format!("<｜DSML｜ invoke name=\"{}\">\n", tool.name);
        let invoke_close = "</｜DSML｜ invoke>\n";
        invoke_alts.push(vec![
            Symbol::Literal(invoke_open.into_bytes()),
            Symbol::Ref(params_rule),
            Symbol::Literal(invoke_close.as_bytes().to_vec()),
        ]);
    }
    let one_invoke = builder.add_rule(invoke_alts);
    let invokes = repeat_calls(builder, one_invoke, parallel, b"");

    let start = builder.add_rule(vec![vec![
        Symbol::Literal(format!("{open}\n").into_bytes()),
        Symbol::Ref(invokes),
        Symbol::Literal(close.as_bytes().to_vec()),
    ]]);
    Ok(start)
}

fn compile_dsml_params(
    builder: &mut GrammarBuilder,
    tool: &ToolDef,
) -> Result<RuleId, GrammarError> {
    let schema = &tool.parameters;
    let props = schema.get("properties").and_then(Value::as_object);
    let required: BTreeSet<&str> = schema
        .get("required")
        .and_then(Value::as_array)
        .into_iter()
        .flatten()
        .filter_map(Value::as_str)
        .collect();

    let Some(props) = props else {
        return Ok(builder.add_rule(vec![vec![]]));
    };

    let param_end = "</｜DSML｜ parameter>".as_bytes();
    let mut seq = Vec::new();
    for (name, prop_schema) in props {
        let is_str = is_string_schema(prop_schema);
        let elem = if is_str {
            if let Some(constrained) = compile_raw_string_schema(builder, prop_schema)? {
                builder.add_rule(vec![vec![
                    Symbol::Literal(
                        format!("<｜DSML｜ parameter name=\"{name}\" string=\"true\">")
                            .into_bytes(),
                    ),
                    Symbol::Ref(constrained),
                    Symbol::Literal("</｜DSML｜ parameter>\n".as_bytes().to_vec()),
                ]])
            } else {
                let until_close = builder.bytes_until(param_end);
                builder.add_rule(vec![vec![
                    Symbol::Literal(
                        format!("<｜DSML｜ parameter name=\"{name}\" string=\"true\">")
                            .into_bytes(),
                    ),
                    Symbol::Ref(until_close),
                    Symbol::Byte(ByteSet::single(b'\n')),
                ]])
            }
        } else {
            let val = compile_schema_into(builder, prop_schema)?;
            builder.add_rule(vec![vec![
                Symbol::Literal(
                    format!("<｜DSML｜ parameter name=\"{name}\" string=\"false\">").into_bytes(),
                ),
                Symbol::Ref(val),
                Symbol::Literal("</｜DSML｜ parameter>\n".as_bytes().to_vec()),
            ]])
        };
        if required.contains(name.as_str()) {
            seq.push(Symbol::Ref(elem));
        } else {
            let opt = builder.add_rule(vec![vec![], vec![Symbol::Ref(elem)]]);
            seq.push(Symbol::Ref(opt));
        }
    }
    Ok(builder.add_rule(vec![seq]))
}

/// Compiles a tool's `parameters` JSON Schema, defaulting to any JSON object when omitted.
fn compile_tool_args_schema(
    builder: &mut GrammarBuilder,
    tool: &ToolDef,
) -> Result<RuleId, GrammarError> {
    if tool.parameters.is_null() {
        Ok(json_object_rule(builder))
    } else {
        compile_schema_into(builder, &tool.parameters)
    }
}

/// Whether `schema` declares a plain string type (no `enum`/`const` non-string override).
fn is_string_schema(schema: &Value) -> bool {
    if schema.get("type").and_then(Value::as_str) == Some("string") {
        return true;
    }
    if let Some(Value::String(_)) = schema.get("const") {
        return true;
    }
    if let Some(arr) = schema.get("enum").and_then(Value::as_array) {
        return !arr.is_empty() && arr.iter().all(Value::is_string);
    }
    false
}

/// Repeats `one` either exactly once (`!parallel`) or one or more times separated by `sep`.
fn repeat_calls(builder: &mut GrammarBuilder, one: RuleId, parallel: bool, sep: &[u8]) -> RuleId {
    if !parallel {
        return one;
    }
    let tail = builder.reserve_rule();
    let mut next: Production = Vec::new();
    if !sep.is_empty() {
        next.push(Symbol::Literal(sep.to_vec()));
    }
    next.push(Symbol::Ref(one));
    next.push(Symbol::Ref(tail));
    builder.set_rule(tail, vec![vec![], next]);
    builder.add_rule(vec![vec![Symbol::Ref(one), Symbol::Ref(tail)]])
}

/// Compiles unquoted string constraints (`const`, `enum`, `pattern`) for raw-text XML/DSML
/// string parameters; returns `None` for unconstrained strings.
fn compile_raw_string_schema(
    builder: &mut GrammarBuilder,
    schema: &Value,
) -> Result<Option<RuleId>, GrammarError> {
    if let Some(s) = schema.get("const").and_then(Value::as_str) {
        let prod = if s.is_empty() {
            Vec::new()
        } else {
            vec![Symbol::Literal(s.as_bytes().to_vec())]
        };
        return Ok(Some(builder.add_rule(vec![prod])));
    }
    if let Some(variants) = schema.get("enum").and_then(Value::as_array)
        && !variants.is_empty()
        && variants.iter().all(Value::is_string)
    {
        let prods: Vec<Production> = variants
            .iter()
            .filter_map(Value::as_str)
            .map(|s| {
                if s.is_empty() {
                    Vec::new()
                } else {
                    vec![Symbol::Literal(s.as_bytes().to_vec())]
                }
            })
            .collect();
        return Ok(Some(builder.add_rule(prods)));
    }
    if let Some(pattern) = schema.get("pattern").and_then(Value::as_str) {
        let rule = compile_regex_into(builder, pattern, false)?;
        return Ok(Some(rule));
    }
    Ok(None)
}
