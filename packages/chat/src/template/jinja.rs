//! The Jinja environment a chat template compiles in, and compiled-template rendering.
//!
//! A template's source reaches the binding as text: the deployment's own, or the checkpoint's,
//! read where its family keeps it. [`CompiledChatTemplate`] compiles the source once, in an
//! environment configured as Hugging Face templates expect, together with the content format it
//! renders message content in (stated, or detected from the parsed template in `format`), and
//! [`TemplateContext`] is the set of global variables a render sees.

use minijinja::Environment;
use minijinja::machinery::{Token, WhitespaceConfig, tokenize};
use minijinja::syntax::SyntaxConfig;
use serde::Serialize;
use thiserror::Error as ThisError;

use super::format::detect_content_format;
use super::metadata::SpecialTokens;
use super::{TemplateMessage, TemplateTool};
use crate::conversation::ContentFormat;

/// Why a chat template cannot be compiled or rendered.
#[derive(Debug, ThisError)]
pub enum TemplateError {
    /// MiniJinja failed to tokenize, compile or render the template.
    #[error("the chat template fails: {0:#}")]
    Jinja(#[from] minijinja::Error),
    /// The template's source is empty, so it renders every request to an empty prompt.
    #[error("the chat template is empty")]
    Empty,
}

type Result<T> = std::result::Result<T, TemplateError>;

/// The whitespace handling Hugging Face chat templates are written for: Jinja environments with
/// `trim_blocks` and `lstrip_blocks` enabled, on which their output's whitespace depends. Every
/// read of a template's source (compiling it, locating its tags, detecting its content format)
/// uses it, so each reads the template the environment compiles.
const WHITESPACE: WhitespaceConfig = WhitespaceConfig {
    keep_trailing_newline: false,
    lstrip_blocks: true,
    trim_blocks: true,
};

/// `source` with Hugging Face's `{% generation %}` and `{% endgeneration %}` tags as the
/// `{% if true %}` and `{% endif %}` of a block MiniJinja compiles.
///
/// Transformers renders chat templates with an `AssistantTracker` extension whose
/// `{% generation %} … {% endgeneration %}` marks the assistant's spans for the training masks
/// `return_assistant_tokens_mask` asks for, and renders its body unchanged. MiniJinja parses a
/// closed set of statements and has no interface for an extension's statement (an unknown name
/// is a syntax error), so the tags are mapped onto a built-in block with the same body. The tags
/// are found by MiniJinja's own lexer, which tells statements from raw blocks, comments and
/// string literals, and only each tag's name is replaced: its delimiters and their
/// whitespace-control markers stay as the template states them.
///
/// # Errors
///
/// [`TemplateError::Jinja`] when the source does not tokenize.
fn generation_blocks(source: &str) -> Result<String> {
    let tokens = tokenize(source, false, SyntaxConfig {}, WHITESPACE)
        .collect::<std::result::Result<Vec<_>, _>>()?;

    let mut out = String::with_capacity(source.len());
    let mut copied = 0;
    for window in tokens.windows(3) {
        let [
            (Token::BlockStart, _),
            (Token::Ident(name), span),
            (Token::BlockEnd, _),
        ] = window
        else {
            continue;
        };
        // Equal-length replacements keep byte and column offsets intact for Jinja diagnostics.
        let block = match *name {
            "generation" => "if true   ",
            "endgeneration" => "endif        ",
            _ => continue,
        };
        let (start, end) = (span.start_offset as usize, span.end_offset as usize);
        if start < copied
            || end > source.len()
            || !source.is_char_boundary(start)
            || !source.is_char_boundary(end)
        {
            continue;
        }
        out.push_str(&source[copied..start]);
        out.push_str(block);
        copied = end;
    }
    out.push_str(&source[copied..]);
    Ok(out)
}

/// Builds the environment that holds `source`, compiled as `"chat"`.
///
/// # Errors
///
/// [`TemplateError::Jinja`] when the template does not compile.
fn build_environment(source: String) -> Result<Environment<'static>> {
    let mut env = Environment::new();
    env.set_trim_blocks(WHITESPACE.trim_blocks);
    env.set_lstrip_blocks(WHITESPACE.lstrip_blocks);
    env.set_keep_trailing_newline(WHITESPACE.keep_trailing_newline);
    super::python::install(&mut env);
    env.add_template_owned("chat".to_owned(), source)?;
    Ok(env)
}

#[serde_with::skip_serializing_none]
#[derive(Default, Serialize)]
/// Values installed into the Jinja environment for one render.
///
/// Serializes as one flat map in field order: the flattened request variables, special tokens
/// and template kwargs become top-level variables, `None` fields are omitted (so templates see
/// them as undefined), and on a key collision the later entry wins.
pub(super) struct TemplateContext<'a> {
    #[serde(flatten)]
    pub(super) request: RequestVariables<'a>,
    #[serde(flatten)]
    pub(super) special_tokens: Option<&'a SpecialTokens>,
    #[serde(flatten)]
    pub(super) template_kwargs: Option<&'a serde_json::Map<String, serde_json::Value>>,
    // Declared after `template_kwargs` so that a request's `reasoning_effort`
    // overrides a default kwarg of the same name; when the request sets none,
    // the field is omitted and the kwarg stays visible.
    pub(super) reasoning_effort: Option<&'a str>,
}

/// The variables a render takes from the request itself, which no template argument may replace.
#[serde_with::skip_serializing_none]
#[derive(Default, Serialize)]
pub(super) struct RequestVariables<'a> {
    pub(super) messages: &'a [TemplateMessage],
    pub(super) add_generation_prompt: bool,
    pub(super) continue_final_message: bool,
    pub(super) tools: Option<&'a [TemplateTool]>,
    pub(super) documents: Option<&'a [serde_json::Value]>,
}

impl RequestVariables<'_> {
    /// The names of the variables, as the template sees them: each field's serialized name.
    ///
    /// A compile-time exhaustive destructuring of [`RequestVariables`] below ensures any field
    /// added to the struct forces this table to be updated.
    pub(super) const NAMES: &[&str] = &[
        "messages",
        "add_generation_prompt",
        "continue_final_message",
        "tools",
        "documents",
    ];
}

// Compile-time guard: fails to compile if a field is added to `RequestVariables` without updating
// `RequestVariables::NAMES`.
const _: fn(&RequestVariables<'_>) = |vars| {
    let RequestVariables {
        messages: _,
        add_generation_prompt: _,
        continue_final_message: _,
        tools: _,
        documents: _,
    } = vars;
};

/// One compiled chat template with its Jinja environment and resolved content format.
pub(super) struct CompiledChatTemplate {
    /// Fully configured environment holding the template under the name `"chat"`.
    env: Environment<'static>,
    content_format: ContentFormat,
}

impl CompiledChatTemplate {
    /// Compiles `source` in a fully configured environment.
    ///
    /// The content format is `content_format` when one is stated; otherwise it is detected from
    /// the template the environment compiles, its generation tags mapped
    /// ([`generation_blocks`]).
    ///
    /// # Errors
    ///
    /// [`TemplateError::Empty`] for an empty source, and [`TemplateError::Jinja`] when the
    /// template does not tokenize, parse or compile.
    pub(super) fn new(source: String, content_format: Option<ContentFormat>) -> Result<Self> {
        if source.is_empty() {
            return Err(TemplateError::Empty);
        }
        let source = generation_blocks(&source)?;
        let content_format = match content_format {
            Some(format) => format,
            None => detect_content_format(&source, WHITESPACE)?,
        };
        let env = build_environment(source)?;
        Ok(Self {
            env,
            content_format,
        })
    }

    /// Applies the compiled template to the given context and returns the rendered prompt.
    pub(super) fn apply(&self, ctx: TemplateContext<'_>) -> Result<String> {
        let tmpl = self.env.get_template("chat")?;
        tmpl.render(ctx).map_err(TemplateError::from)
    }

    /// Returns the resolved message-content shape expected by the template.
    pub(super) fn content_format(&self) -> ContentFormat {
        self.content_format
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn render(source: &str) -> String {
        CompiledChatTemplate::new(source.to_owned(), None)
            .unwrap()
            .apply(TemplateContext::default())
            .unwrap()
    }

    /// A generation block renders its body with the whitespace control its tags state, and a
    /// tag's name in a string, a comment or a raw block, or a longer identifier, is left alone.
    #[test]
    fn a_generation_block_renders_its_body_with_its_whitespace_control() {
        assert_eq!(
            render("a\n{%- generation %}b{% endgeneration -%}\n c"),
            "abc"
        );
        assert_eq!(
            render("{{ 'generation' }}{# {% generation %} #}{% raw %}{% generation %}{% endraw %}"),
            "generation{% generation %}"
        );
        assert_eq!(render("{% set generations = 1 %}{{ generations }}"), "1");
    }

    /// The content format of a template whose generation tags enclose a loop over a message's
    /// content parts is detected from the template the environment compiles.
    #[test]
    fn a_generation_template_s_content_format_is_detected_from_its_compiled_form() {
        let template = CompiledChatTemplate::new(
            "{% for message in messages %}{% generation %}{% for part in message.content %}\
             {{ part.text }}{% endfor %}{% endgeneration %}{% endfor %}"
                .to_owned(),
            None,
        )
        .unwrap();
        assert_eq!(template.content_format(), ContentFormat::OpenAi);
    }

    #[test]
    fn a_template_renders_its_context() {
        assert_eq!(render("{{ messages }}"), "[]");
    }

    /// A template that does not parse, or an empty one, is refused when it is compiled.
    #[test]
    fn an_invalid_or_empty_template_is_refused() {
        let error = CompiledChatTemplate::new("{% invalid".to_owned(), None)
            .err()
            .unwrap();
        assert!(matches!(error, TemplateError::Jinja(_)), "{error}");
        let error = CompiledChatTemplate::new(String::new(), None)
            .err()
            .unwrap();
        assert!(matches!(error, TemplateError::Empty), "{error}");
    }

    #[test]
    fn special_tokens_are_undefined_when_not_provided() {
        assert_eq!(
            render("{% if bos_token is defined %}{{ bos_token }}{% endif %}hello"),
            "hello"
        );
    }

    #[test]
    fn request_variable_names_match_serialized_fields() {
        let every = RequestVariables {
            messages: &[],
            add_generation_prompt: false,
            continue_final_message: false,
            tools: Some(&[]),
            documents: Some(&[]),
        };
        let serialized: serde_json::Map<String, serde_json::Value> =
            serde_json::from_value(serde_json::to_value(every).unwrap()).unwrap();
        let expected: Vec<&str> = serialized.keys().map(String::as_str).collect();
        assert_eq!(RequestVariables::NAMES, expected.as_slice());
    }
}
