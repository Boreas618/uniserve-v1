//! The request side of the served model on the leader daemon: the processor a chat request is
//! rendered and its response parsed with (`specs/design.md` §3.4, §4.2).
//!
//! - [`Processors`] is what a deployment's requests are processed with: the families of the
//!   built-in processor (`processing::processor`, linked natively), which a checkpoint resolves
//!   by and which state the model's facts, and the processors the deployment's module registers
//!   (`uniserve::register::processor`), each at the architecture it covers. The built-in
//!   processor covers every architecture; a registration of the module covers the architectures
//!   under its key, as the most specific registration wins.
//! - [`Binding`] is one family bound to one checkpoint: the binding's facts, the pool of built-in
//!   processors bound to it, and the architecture the module's processor serves it at when the
//!   module registers one for it.
//! - [`Session`] is one request's processor, checked out of its binding when the request arrives
//!   and returned when its response ends: the request's render, its parser and its video rules
//!   run in it, one call at a time, so a parser needs no identity.
//!
//! A built-in processor reaches the checkpoint's tokenizer through the daemon's ([`Vocabulary`]).
//! The module's processor renders a conversation into text and parses everything generated so
//! far into the message the API returns; a session sends what the message gained since the
//! previous parse as events ([`gained`]).

use std::sync::{Arc, Mutex};

use processing::VocabularyError;
use processing::processor::Processor as Builtin;
use processing::protocol::video::{InputError, Process, VideoInput, VideoSpec};
use processing::protocol::{
    Bind, Bound, Event, Family, Open, Prompt, Refusal, Render, ResolveError, RootFile, Segment,
};
use registry::{Budget, Registry};
use serde::{Deserialize, Serialize};
use uniserve::handler::{Completion, Messages};

use crate::api::tokenizer::DynTokenizer;

/// The interface a processor is registered under.
const PROCESSOR: &str = "Processor";

/// The interface an endpoint of the API is registered under, at its path.
const HANDLER: &str = "Handler";

/// The methods of `Handler` in their declaration order.
const ACCEPT: u32 = 0;
const RESPOND: u32 = 1;

/// The methods of `Processor` in their declaration order.
const RENDER: u32 = 0;
const PARSE: u32 = 1;

/// The most idle built-in processors a binding keeps: what serves the requests that arrive at
/// once without binding another, beyond which an ended request's processor is dropped.
pub const IDLE_PROCESSORS: usize = 256;

/// What tells the built-in processor's sessions apart from a module's: a parser's state saved
/// under one is restored only under the same.
const BUILTIN: &str = "builtin";

/// Why the request side does not load, bind, or respond to a call.
#[derive(Debug, thiserror::Error)]
pub enum Error {
    /// The deployment's module does not build or load, or a call into its processor failed.
    #[error("the deployment's processor failed: {0}")]
    Module(String),
    /// The family refused the checkpoint or the options it was bound with.
    #[error("the {family} family refuses the checkpoint: {message}")]
    Bind {
        /// The family.
        family: String,
        /// Its refusal.
        message: String,
    },
    /// A processor bound later stated other facts than the binding's first.
    #[error("a processor of the {family} family stated other facts than its binding's first")]
    Facts {
        /// The family.
        family: String,
    },
}

/// The daemon's tokenizer as a built-in processor reads it.
struct Vocabulary<'a>(&'a DynTokenizer);

impl processing::Vocabulary for Vocabulary<'_> {
    fn token_id(&self, token: &str) -> Option<u32> {
        self.0.token_to_id(token)
    }

    fn encode(&self, text: &str) -> Result<Vec<u32>, VocabularyError> {
        self.0
            .encode(text, false)
            .map_err(|error| VocabularyError(error.to_string().into()))
    }
}

/// What a deployment's requests are processed with.
pub struct Processors {
    /// The built-in processor's families, natively.
    families: &'static [processing::Family],
    /// Their declarations, which a checkpoint resolves by.
    declared: Vec<Family>,
    /// The built-in handlers (`uniserve-builtins`) and the deployment's module when it registers
    /// a processor or handler, as one wasm registry called one call at a time.
    registry: Mutex<Registry>,
    /// Shared native `HandlerHost` object backing `models()` and `capabilities()`.
    host: HandlerHost,
    /// The digest of what the module is built from, when the registry holds it.
    digest: Option<String>,
}

/// What the base answers the calls a handler or a processor makes to it: the names the served
/// model goes by and what it serves a video model with, registered as `HandlerHostObject`.
#[derive(Clone, Default)]
struct HandlerHost(Arc<Mutex<HandlerHostState>>);

#[derive(Default)]
struct HandlerHostState {
    models: Vec<String>,
    capabilities: Vec<u8>,
}

impl uniserve::objects::HandlerHostObject for HandlerHost {
    fn models(&self) -> Vec<String> {
        service::lock(&self.0).models.clone()
    }

    fn capabilities(&self) -> Vec<u8> {
        service::lock(&self.0).capabilities.clone()
    }
}

impl std::fmt::Debug for Processors {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter
            .debug_struct("Processors")
            .field("identity", &self.identity())
            .finish_non_exhaustive()
    }
}

impl Processors {
    /// The processors of a deployment whose built-in processor serves `families` and whose
    /// module is built from `package`. Builds and loads the module, so it runs off the
    /// runtime's threads.
    ///
    /// # Errors
    ///
    /// [`Error::Module`] when the module does not build or load.
    pub fn load(
        families: &'static [processing::Family],
        package: Option<&proto::config::Package>,
    ) -> Result<Arc<Self>, Error> {
        let (registry, host, digest) = load(package)?;
        Ok(Arc::new(Self {
            families,
            declared: families
                .iter()
                .map(processing::processor::declare)
                .collect(),
            registry: Mutex::new(registry),
            host,
            digest,
        }))
    }

    /// What tells two deployments' processors apart: the built-in processor's, or the digest
    /// of the module whose processors serve.
    pub fn identity(&self) -> &str {
        self.digest.as_deref().unwrap_or(BUILTIN)
    }

    /// The number of families the built-in processor serves.
    pub fn family_count(&self) -> usize {
        self.declared.len()
    }

    /// Finds a declared family by id (used by crate tests).
    #[cfg(test)]
    pub(crate) fn family(&self, id: &str) -> Option<Family> {
        self.declared
            .iter()
            .find(|declared| declared.id == id)
            .cloned()
    }

    /// The root files the families declare their classes in, each once.
    pub fn root_files(&self) -> Vec<RootFile> {
        processing::protocol::root_files(&self.declared)
    }

    /// The family a checkpoint declares in its root files: `files` holds the text of each of
    /// [`Self::root_files`] the checkpoint publishes.
    ///
    /// # Errors
    ///
    /// As `processing::protocol::resolve`: a checkpoint no family claims is refused, naming
    /// what the families serve.
    pub fn resolve<'t>(
        &self,
        files: impl IntoIterator<Item = (RootFile, &'t str)>,
    ) -> Result<&Family, ResolveError> {
        processing::protocol::resolve(&self.declared, files)
    }

    /// Whether the module registers a processor covering `architecture`.
    fn covers(&self, architecture: &str) -> bool {
        service::lock(&self.registry).resolves(PROCESSOR, architecture)
    }

    /// Binds `bind.family` to the checkpoint `bind` states, whose tokenizer is `tokenizer` and
    /// whose architecture is `architecture`: the binding new requests check their processors
    /// out of, and its facts. A chat family of an architecture the module's processor covers is
    /// rendered and parsed by it.
    ///
    /// # Errors
    ///
    /// [`Error::Bind`] for the family's refusal.
    pub fn bind(
        self: &Arc<Self>,
        bind: Bind,
        tokenizer: DynTokenizer,
        architecture: Option<&str>,
    ) -> Result<Arc<Binding>, Error> {
        let (builtin, facts) = self.bound(&bind, &tokenizer)?;
        let architecture = architecture
            .filter(|_| matches!(facts, Bound::Chat(_)))
            .filter(|architecture| self.covers(architecture))
            .map(str::to_owned);
        if let Some(architecture) = &architecture {
            tracing::info!(
                architecture,
                "the deployment's processor renders and parses the architecture's requests"
            );
        }
        Ok(Arc::new(Binding {
            processors: Arc::clone(self),
            bind,
            tokenizer,
            facts,
            idle: Mutex::new(vec![builtin]),
            architecture,
        }))
    }

    /// A built-in processor bound with `bind`, and the facts it states.
    fn bound(&self, bind: &Bind, tokenizer: &DynTokenizer) -> Result<(Builtin, Bound), Error> {
        Builtin::bind(self.families, bind.clone(), &Vocabulary(tokenizer)).map_err(|message| {
            Error::Bind {
                family: bind.family.clone(),
                message,
            }
        })
    }

    /// Calls method `method` of the processor at `architecture` on `arguments`.
    fn call<A: Serialize, R: serde::de::DeserializeOwned>(
        &self,
        architecture: &str,
        method: u32,
        arguments: &A,
    ) -> Result<R, Error> {
        self.invoke(PROCESSOR, architecture, method, arguments)
    }

    /// Calls method `method` of the implementation of `interface` at `key` on `arguments`.
    fn invoke<A: Serialize, R: serde::de::DeserializeOwned>(
        &self,
        interface: &str,
        key: &str,
        method: u32,
        arguments: &A,
    ) -> Result<R, Error> {
        service::lock(&self.registry)
            .call(interface, key, method, arguments)
            .map_err(|error| Error::Module(error.to_string()))
    }

    /// Whether a handler, built in or the module's, covers the API path `path`.
    pub fn handles(&self, path: &str) -> bool {
        service::lock(&self.registry).resolves(HANDLER, path)
    }

    /// The path of the handler that serves the API path `path`: the most specific one a
    /// handler is registered at.
    pub fn covering(&self, path: &str) -> Option<String> {
        service::lock(&self.registry).covering(HANDLER, path)
    }

    /// What the handler covering `path` makes of `http`: a new request, or the whole response.
    /// `models` are the names the served model goes by and `capabilities` what it serves a video
    /// model with (`uniserve::handler::capabilities`), which the handler may read.
    ///
    /// # Errors
    ///
    /// [`Error::Module`] for a handler that fails or traps.
    pub fn accept(
        &self,
        path: &str,
        http: &uniserve::handler::http::Request,
        models: Vec<String>,
        capabilities: Vec<u8>,
    ) -> Result<Result<uniserve::request::Request, uniserve::handler::http::Response>, Error> {
        let mut registry = service::lock(&self.registry);
        {
            let mut host = service::lock(&self.host.0);
            host.models = models;
            host.capabilities = capabilities;
        }

        match registry.call(HANDLER, path, ACCEPT, &(http,)) {
            Ok(result) => Ok(result),
            Err(error) => {
                // On a post-commit fault, unregister the faulted handler so `uniserve-builtins`
                // resumes serving the endpoint if it was covered.
                if matches!(error, registry::Error::Fault(_) | registry::Error::Ended(_))
                    && registry.unregister(HANDLER, path)
                {
                    tracing::warn!(%path, %error, "unregistered faulted handler; built-in handler takes over");
                }
                Err(Error::Module(error.to_string()))
            }
        }
    }

    /// What the handler covering `path` responds for `request` with `outputs`.
    ///
    /// # Errors
    ///
    /// [`Error::Module`] for a handler that fails or traps.
    pub fn respond(
        &self,
        path: &str,
        request: &uniserve::request::Request,
        outputs: &[uniserve::handler::Output],
    ) -> Result<uniserve::handler::http::Response, Error> {
        self.invoke(HANDLER, path, RESPOND, &(request, outputs))
    }
}

/// The registry of `uniserve-builtins` and of the module `package` builds, and the digest the
/// module is built from when it registers a processor or a handler.
fn load(
    package: Option<&proto::config::Package>,
) -> Result<(Registry, HandlerHost, Option<String>), Error> {
    let build_registry = |module: Option<&registry::Module>| -> Result<(Registry, HandlerHost), Error> {
        let host = HandlerHost::default();
        let mut objects = registry::Objects::new();
        objects.register_service::<dyn uniserve::objects::HandlerHostObject>(
            Box::new(host.clone()),
            registry::Access::Read,
        );
        let registry = Registry::with_builtins(module, objects, Budget::DAEMON)
            .map_err(|error| Error::Module(error.to_string()))?;
        Ok((registry, host))
    };
    let Some(package) = package else {
        let (registry, host) = build_registry(None)?;
        return Ok((registry, host, None));
    };

    let module = crate::package::copy::module(package).map_err(Error::Module)?;
    let (loaded, host) = build_registry(Some(&module))?;
    let registers =
        loaded.deployment_registers(PROCESSOR) || loaded.deployment_registers(HANDLER);
    if !registers {
        let (registry, host) = build_registry(None)?;
        return Ok((registry, host, None));
    }
    Ok((loaded, host, Some(package.digest.clone())))
}

/// One family bound to one checkpoint, and the pool of its built-in processors.
pub struct Binding {
    processors: Arc<Processors>,
    /// What every built-in processor is bound with.
    bind: Bind,
    tokenizer: DynTokenizer,
    /// The facts the first built-in processor stated.
    facts: Bound,
    /// The built-in processors no request holds, bound and ready.
    idle: Mutex<Vec<Builtin>>,
    /// The architecture the module's processor renders and parses this binding's requests at;
    /// `None` when the built-in processor does.
    architecture: Option<String>,
}

impl std::fmt::Debug for Binding {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter
            .debug_struct("Binding")
            .field("family", &self.bind.family)
            .field("architecture", &self.architecture)
            .finish_non_exhaustive()
    }
}

impl Binding {
    /// The bound family's declaration.
    pub fn family(&self) -> Option<&Family> {
        self.processors
            .declared
            .iter()
            .find(|family| family.id == self.bind.family)
    }

    /// The bound chat family's facts; `None` for a video binding.
    pub fn chat_facts(&self) -> Option<&processing::protocol::ChatFacts> {
        match &self.facts {
            Bound::Chat(facts) => Some(facts),
            Bound::Video(_) => None,
        }
    }

    /// The bound video family's facts; `None` for a chat binding.
    pub fn video_facts(&self) -> Option<processing::protocol::video::Facts> {
        match &self.facts {
            Bound::Video(facts) => Some(facts.clone()),
            Bound::Chat(_) => None,
        }
    }

    /// What tells the processor of this binding's sessions apart: a parser's state saved by one
    /// is restored by the same.
    pub fn identity(&self) -> &str {
        match &self.architecture {
            Some(_) => self.processors.identity(),
            None => BUILTIN,
        }
    }

    /// Checks out a session and restores the saved parser `state` into it.
    ///
    /// # Errors
    ///
    /// Fails when `state` names another processor identity than this binding's, checkout fails,
    /// or restoring the parser bytes fails.
    pub fn resume_session(
        self: &Arc<Self>,
        state: &proto::handoff::Processor,
    ) -> anyhow::Result<Session> {
        anyhow::ensure!(
            state.processor == self.identity(),
            "adopted parser state belongs to another processor (`{}`, serving `{}`)",
            state.processor,
            self.identity()
        );
        let mut session = self.checkout()?;
        session
            .restore(&state.state)?
            .map_err(|message| anyhow::anyhow!("restoring parser state: {message}"))?;
        Ok(session)
    }

    /// A processor for one request: the module's, or an idle built-in one, or one bound now.
    ///
    /// # Errors
    ///
    /// Fails when a new built-in processor does not bind as the binding's first did.
    pub fn checkout(self: &Arc<Self>) -> Result<Session, Error> {
        let processor = match &self.architecture {
            Some(architecture) => Processor::Module {
                architecture: architecture.clone(),
                parsed: Message::default(),
                text: String::new(),
            },
            None => {
                let idle = service::lock(&self.idle).pop();
                let builtin = match idle {
                    Some(builtin) => builtin,
                    None => {
                        let (builtin, facts) =
                            self.processors.bound(&self.bind, &self.tokenizer)?;
                        if facts != self.facts {
                            return Err(Error::Facts {
                                family: self.bind.family.clone(),
                            });
                        }
                        builtin
                    }
                };
                Processor::Builtin(Box::new(builtin))
            }
        };
        Ok(Session {
            processor: Some(processor),
            binding: Arc::clone(self),
        })
    }

    /// Takes `builtin` back from the request that ends with it, unless the pool is full.
    fn release(&self, builtin: Builtin) {
        let mut idle = service::lock(&self.idle);
        if idle.len() < IDLE_PROCESSORS {
            idle.push(builtin);
        }
    }
}

/// What a module's processor returned of a completion so far: the message's reasoning, its
/// content and its tool calls, each a name and its arguments.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
struct Message {
    reasoning: String,
    content: String,
    calls: Vec<(String, String)>,
}

impl Message {
    /// The message JSON a processor's `parse` returned.
    fn of(message: &[u8]) -> Result<Self, String> {
        #[derive(Deserialize)]
        struct Function {
            name: String,
            #[serde(default)]
            arguments: String,
        }
        #[derive(Deserialize)]
        struct Call {
            function: Function,
        }
        #[derive(Deserialize)]
        struct Json {
            #[serde(default)]
            content: Option<String>,
            #[serde(default)]
            reasoning_content: Option<String>,
            #[serde(default)]
            tool_calls: Vec<Call>,
        }

        let message: Json = serde_json::from_slice(message)
            .map_err(|error| format!("the processor's parse is no message: {error}"))?;
        Ok(Self {
            reasoning: message.reasoning_content.unwrap_or_default(),
            content: message.content.unwrap_or_default(),
            calls: message
                .tool_calls
                .into_iter()
                .map(|call| (call.function.name, call.function.arguments))
                .collect(),
        })
    }
}

/// The events that take a response from `before` to `after`: the reasoning and content each
/// gained, each new call opened with its arguments so far, and the arguments the last call
/// gained.
///
/// # Errors
///
/// A parse that changed what an earlier parse returned, which a stream cannot take back.
fn gained(before: &Message, after: &Message) -> Result<Vec<Event>, String> {
    let suffix = |field: &str, before: &str, after: &'_ str| -> Result<String, String> {
        after
            .strip_prefix(before)
            .map(str::to_owned)
            .ok_or_else(|| format!("the processor's parse changed the {field} it returned"))
    };
    let mut events = Vec::new();

    let reasoning = suffix("reasoning", &before.reasoning, &after.reasoning)?;
    if !reasoning.is_empty() {
        events.push(Event::Reasoning(reasoning));
    }
    let content = suffix("content", &before.content, &after.content)?;
    if !content.is_empty() {
        events.push(Event::Content(content));
    }

    if after.calls.len() < before.calls.len() {
        return Err("the processor's parse dropped a tool call it returned".to_owned());
    }
    for (index, (name, arguments)) in after.calls.iter().enumerate() {
        let gained = match before.calls.get(index) {
            Some((before_name, before_arguments)) => {
                if before_name != name {
                    return Err("the processor's parse renamed a tool call".to_owned());
                }
                suffix("tool call's arguments", before_arguments, arguments)?
            }
            None => {
                events.push(Event::ToolCall { name: name.clone() });
                arguments.clone()
            }
        };
        if !gained.is_empty() {
            events.push(Event::Arguments(gained));
        }
    }
    Ok(events)
}

/// One request's processor.
enum Processor {
    /// A built-in processor of the binding's pool.
    Builtin(Box<Builtin>),
    /// The module's processor at `architecture`: the text generated so far and what its last
    /// parse returned.
    Module {
        architecture: String,
        text: String,
        parsed: Message,
    },
}

/// One request's processor of its binding, a built-in one returned to the pool when the session
/// drops.
pub struct Session {
    /// The processor, `None` only while it is dropped.
    processor: Option<Processor>,
    binding: Arc<Binding>,
}

impl std::fmt::Debug for Session {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter
            .debug_struct("Session")
            .field("binding", &self.binding)
            .finish_non_exhaustive()
    }
}

impl Session {
    /// What tells this session's processor apart across a handoff.
    pub fn identity(&self) -> &str {
        self.binding.identity()
    }

    /// The session's processor.
    fn processor(&mut self) -> Result<&mut Processor, Error> {
        // The processor is taken only as the session drops.
        self.processor
            .as_mut()
            .ok_or_else(|| Error::Module("the session's processor is gone".to_owned()))
    }

    /// The module processor's parse of `text` so far, and the events it gained.
    fn parse(&mut self, more: &str, finished: bool) -> Result<Result<Vec<Event>, String>, Error> {
        let processors = Arc::clone(&self.binding.processors);
        let Processor::Module {
            architecture,
            text,
            parsed,
        } = self.processor()?
        else {
            return Err(Error::Module(
                "the session's processor is built in".to_owned(),
            ));
        };
        text.push_str(more);

        let message: Vec<u8> = processors.call(
            architecture,
            PARSE,
            &(Completion::new(text.as_str(), finished),),
        )?;
        let next = match Message::of(&message) {
            Ok(next) => next,
            Err(error) => return Ok(Err(error)),
        };
        let events = gained(parsed, &next);
        *parsed = next;
        Ok(events)
    }

    /// The prompt of one chat request, or the family's refusal of it.
    ///
    /// # Errors
    ///
    /// [`Error::Module`] when the module's processor fails.
    pub fn render(&mut self, render: &Render) -> Result<Result<Prompt, Refusal>, Error> {
        let processors = Arc::clone(&self.binding.processors);
        match self.processor()? {
            Processor::Builtin(builtin) => Ok(builtin.render(render.clone())),
            Processor::Module { architecture, .. } => {
                if !render.images.is_empty() {
                    return Ok(Err(Refusal::new(
                        "the deployment's processor renders text: the request's images are \
                         rendered by none",
                    )));
                }
                let conversation = serde_json::json!({
                    "messages": render.messages,
                    "tools": render.tools,
                    "chat_template_kwargs": render.template_kwargs,
                    "reasoning_effort": render.reasoning_effort,
                });
                let messages = Messages::new(conversation.to_string().into_bytes());
                let text: String = processors.call(architecture, RENDER, &(messages,))?;

                Ok(Ok(Prompt {
                    segments: vec![Segment::Text(text)],
                }))
            }
        }
    }

    /// Opens the response's parser; `Ok(Err(..))` when the request's tools cannot be parsed
    /// against.
    ///
    /// # Errors
    ///
    /// [`Error::Module`] when the session's processor is gone.
    pub fn open(&mut self, open: &Open) -> Result<Result<(), String>, Error> {
        Ok(match self.processor()? {
            Processor::Builtin(builtin) => builtin.open(open.clone()),
            Processor::Module { text, parsed, .. } => {
                text.clear();
                *parsed = Message::default();
                Ok(())
            }
        })
    }

    /// The events one decoded update parses into, or the malformed output that fails the
    /// response.
    ///
    /// # Errors
    ///
    /// [`Error::Module`] when the module's processor fails.
    pub fn push(&mut self, text: &str) -> Result<Result<Vec<Event>, String>, Error> {
        match self.processor()? {
            Processor::Builtin(builtin) => Ok(builtin.push(text)),
            Processor::Module { .. } => self.parse(text, false),
        }
    }

    /// The events the parser held back, at the end of generation.
    ///
    /// # Errors
    ///
    /// [`Error::Module`] when the module's processor fails.
    pub fn finish(&mut self) -> Result<Result<Vec<Event>, String>, Error> {
        match self.processor()? {
            Processor::Builtin(builtin) => Ok(builtin.finish()),
            Processor::Module { .. } => self.parse("", true),
        }
    }

    /// The parser's state, which [`Self::restore`] takes back in a session of a binding of the
    /// same [`Binding::identity`].
    ///
    /// # Errors
    ///
    /// [`Error::Module`] when the session's processor is gone.
    pub fn save(&mut self) -> Result<Vec<u8>, Error> {
        Ok(match self.processor()? {
            Processor::Builtin(builtin) => builtin.save(),
            // A module processor's session saves the text generated so far and its last parse.
            Processor::Module { text, parsed, .. } => {
                serde_json::to_vec(&(text, parsed)).unwrap_or_default()
            }
        })
    }

    /// Restores the parser `state` states; `Ok(Err(..))` when it is not this processor's.
    ///
    /// # Errors
    ///
    /// [`Error::Module`] when the session's processor is gone.
    pub fn restore(&mut self, state: &[u8]) -> Result<Result<(), String>, Error> {
        Ok(match self.processor()? {
            Processor::Builtin(builtin) => builtin.restore(state),
            Processor::Module { text, parsed, .. } => match serde_json::from_slice(state) {
                Ok((saved_text, saved_parse)) => {
                    *text = saved_text;
                    *parsed = saved_parse;
                    Ok(())
                }
                Err(error) => Err(format!("the parser's state does not decode: {error}")),
            },
        })
    }

    /// Applies the bound video family's rules that need no media.
    ///
    /// # Errors
    ///
    /// [`Error::Module`] when the session's processor is gone.
    pub fn check_video(&mut self, spec: &VideoSpec) -> Result<Result<(), InputError>, Error> {
        Ok(match self.processor()? {
            Processor::Builtin(builtin) => builtin.check_video(spec),
            Processor::Module { .. } => Err(serves_chat()),
        })
    }

    /// Processes a video request whose references were probed.
    ///
    /// # Errors
    ///
    /// [`Error::Module`] when the session's processor is gone.
    pub fn process_video(
        &mut self,
        process: &Process,
    ) -> Result<Result<VideoInput, InputError>, Error> {
        let tokenizer = Arc::clone(&self.binding.tokenizer);
        Ok(match self.processor()? {
            Processor::Builtin(builtin) => builtin.process_video(process, &Vocabulary(&tokenizer)),
            Processor::Module { .. } => Err(serves_chat()),
        })
    }
}

/// The refusal of a video call to a session of the module's processor, which binds chat alone.
fn serves_chat() -> InputError {
    InputError::Internal("the deployment's processor serves chat, not video".to_owned())
}

impl Drop for Session {
    fn drop(&mut self) {
        if let Some(Processor::Builtin(builtin)) = self.processor.take() {
            self.binding.release(*builtin);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn parsed(reasoning: &str, content: &str, calls: &[(&str, &str)]) -> Message {
        Message {
            reasoning: reasoning.to_owned(),
            content: content.to_owned(),
            calls: calls
                .iter()
                .map(|(name, arguments)| ((*name).to_owned(), (*arguments).to_owned()))
                .collect(),
        }
    }

    /// Successive parses stream as what each gained: text appended, a call opened with its
    /// arguments so far, and the arguments the call gained after.
    #[test]
    fn a_parse_streams_what_it_gained() {
        let first = parsed("thin", "", &[]);
        let second = parsed("think", "Hi", &[("get", "{\"a\"")]);
        let third = parsed("think", "Hi", &[("get", "{\"a\": 1}")]);

        assert_eq!(
            gained(&Message::default(), &first).unwrap(),
            [Event::Reasoning("thin".to_owned())]
        );
        assert_eq!(
            gained(&first, &second).unwrap(),
            [
                Event::Reasoning("k".to_owned()),
                Event::Content("Hi".to_owned()),
                Event::ToolCall {
                    name: "get".to_owned()
                },
                Event::Arguments("{\"a\"".to_owned()),
            ]
        );
        assert_eq!(
            gained(&second, &third).unwrap(),
            [Event::Arguments(": 1}".to_owned())]
        );
        assert!(gained(&third, &third).unwrap().is_empty());
    }

    /// A parse that takes back what an earlier one returned fails the response.
    #[test]
    fn a_parse_that_takes_text_back_is_refused() {
        let before = parsed("", "Hello", &[]);
        assert!(gained(&before, &parsed("", "Help", &[])).is_err());
        assert!(gained(&parsed("", "", &[("a", "")]), &parsed("", "", &[])).is_err());
    }

    /// A message parses from OpenAI's shape, its absent fields empty.
    #[test]
    fn a_message_parses_from_the_api_shape() {
        let message = br#"{"content": "Hi", "tool_calls": [{"type": "function",
            "function": {"name": "get", "arguments": "{}"}}]}"#;
        assert_eq!(
            Message::of(message).unwrap(),
            parsed("", "Hi", &[("get", "{}")])
        );
        assert!(Message::of(b"[1]").is_err());
    }
}
