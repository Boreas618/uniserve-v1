//! Probe points in a package's own functions: a copy of the module whose
//! chosen functions report their entry and exit to the base.
//!
//! A function of an interface is observed by the base itself, which makes the call and reads its
//! clock on either side. A package's other functions (a sort a schedule calls, a layer's
//! `forward` inside the model's) are calls inside the module the base never sees, so the base
//! rewrites them in a copy of the module, as a binary instrumentation tool does:
//!
//! - the copy imports one more function of the base, `probe(function, exit)` (module
//!   [`hlse::abi::IMPORTS`]), with a type of its own appended to the type section;
//! - each chosen function's body moves to a new function appended after every other, and the
//!   function keeps its index with a body of four calls: `probe(id, 0)`, the moved body on the
//!   same arguments, `probe(id, 1)`, and the moved body's results returned. Every caller, export,
//!   table entry and name keeps naming the function, so a direct call, an indirect call through
//!   the table and the base's call through an export all pass the two points.
//!
//! The added import comes after the module's own imports, so every defined function's index
//! moves up by one; the copy is re-encoded with every function index remapped. A function the
//! compiler inlined has no body of its own and no name, and cannot be chosen; a trap inside the
//! moved body reports the entry and no exit, as the trap ends the instance.
//!
//! A function's name is its symbol in the module's name section, demangled without its hash:
//! `qwen3::model::DecoderLayer::forward`, `<qwen3::model::Qwen3 as hlse::model::Model>::open`.

use std::collections::BTreeMap;
use std::sync::Arc;

use wasm_encoder::reencode::{self, Reencode};
use wasm_encoder::{CodeSection, EntityType, FunctionSection, ImportSection, Instruction};
use wasmparser::{FuncType, Name, Parser, Payload, TypeRef};

use crate::instance::{Module, PROBE};
use crate::{Error, Result};

/// What a module's functions are, read once from its bytes: the count of imported functions, the
/// type of every defined function and every function's name.
struct FunctionTable {
    imported: u32,
    /// The type index of each defined function, in order.
    defined: Vec<u32>,
    /// The parameter and result counts of each type.
    types: Vec<(u32, u32)>,
    /// The demangled name of each function the name section names, by function index.
    names: BTreeMap<u32, String>,
}

impl FunctionTable {
    fn read(bytes: &[u8]) -> Result<Self> {
        let invalid = |error: wasmparser::BinaryReaderError| {
            Error::Load(format!("the module's bytes do not parse: {error}"))
        };
        let mut layout = FunctionTable {
            imported: 0,
            defined: Vec::new(),
            types: Vec::new(),
            names: BTreeMap::new(),
        };

        for payload in Parser::new(0).parse_all(bytes) {
            match payload.map_err(invalid)? {
                Payload::TypeSection(section) => {
                    for ty in section.into_iter_err_on_gc_types() {
                        let ty: FuncType = ty.map_err(invalid)?;
                        layout
                            .types
                            .push((ty.params().len() as u32, ty.results().len() as u32));
                    }
                }
                Payload::ImportSection(section) => {
                    for import in section.into_imports() {
                        if let TypeRef::Func(_) = import.map_err(invalid)?.ty {
                            layout.imported += 1;
                        }
                    }
                }
                Payload::FunctionSection(section) => {
                    for ty in section {
                        layout.defined.push(ty.map_err(invalid)?);
                    }
                }
                Payload::CustomSection(section) => {
                    if let wasmparser::KnownCustom::Name(names) = section.as_known() {
                        for name in names {
                            if let Ok(Name::Function(map)) = name {
                                for naming in map.into_iter().flatten() {
                                    layout.names.insert(naming.index, demangled(naming.name));
                                }
                            }
                        }
                    }
                }
                _ => {}
            }
        }
        Ok(layout)
    }
}

/// `symbol` demangled without its hash, or as it is when it is no Rust symbol.
fn demangled(symbol: &str) -> String {
    format!("{:#}", rustc_demangle::demangle(symbol))
}

impl Module {
    /// The names of the module's own functions a probe may attach to, each once, in index order:
    /// every defined function its name section names.
    ///
    /// # Errors
    ///
    /// [`Error::Load`] for bytes that do not parse.
    pub fn functions(&self) -> Result<Vec<String>> {
        let layout = FunctionTable::read(self.bytes())?;
        let mut seen = std::collections::BTreeSet::new();

        Ok(layout
            .names
            .into_iter()
            .filter(|(index, _)| *index >= layout.imported)
            .filter_map(|(_, name)| seen.insert(name.clone()).then_some(name))
            .collect())
    }

    /// A copy of the module in which every defined function named in `functions` calls the
    /// base's `probe(id, 0)` at its entry and `probe(id, 1)` at its exit, `id` being the name's
    /// position in `functions`. Functions of one name (monomorphized copies) share the id.
    ///
    /// # Errors
    ///
    /// [`Error::Load`] for bytes that do not parse, a module that imports no function (every
    /// package's module imports the base's), or a copy that does not compile.
    pub fn probed(&self, functions: &[String]) -> Result<Module> {
        let layout = FunctionTable::read(self.bytes())?;
        if layout.imported == 0 {
            return Err(Error::Load(
                "the module imports none of the base's functions".to_owned(),
            ));
        }

        // The defined functions chosen, by index, each with its probe id.
        let ids: BTreeMap<&str, u32> = functions
            .iter()
            .enumerate()
            .map(|(id, name)| (name.as_str(), id as u32))
            .collect();
        let chosen: BTreeMap<u32, u32> = layout
            .names
            .iter()
            .filter(|(index, _)| **index >= layout.imported)
            .filter_map(|(index, name)| Some((*index, *ids.get(name.as_str())?)))
            .collect();
        // Short-circuit when none of the requested functions exist in this module, avoiding an
        // unnecessary re-encode and Cranelift recompile.
        if chosen.is_empty() {
            return Ok(self.clone());
        }

        let mut rewriter = Rewriter {
            imported: layout.imported,
            defined: layout.defined.len() as u32,
            probe_type: layout.types.len() as u32,
            chosen,
            layout: &layout,
            moved: Vec::new(),
        };
        let mut encoded = wasm_encoder::Module::new();
        rewriter
            .parse_core_module(&mut encoded, Parser::new(0), self.bytes())
            .map_err(|error| Error::Load(format!("rewriting the module: {error:?}")))?;

        self.alike(&encoded.finish())
    }
}

/// The re-encoder of [`Module::probed`].
struct Rewriter<'a> {
    imported: u32,
    defined: u32,
    /// The index of the probe import's type, appended after the module's types.
    probe_type: u32,
    /// The chosen defined functions, by original index, with their probe ids.
    chosen: BTreeMap<u32, u32>,
    layout: &'a FunctionTable,
    /// The moved bodies, appended to the code section in the order of their functions.
    moved: Vec<wasm_encoder::Function>,
}

impl Rewriter<'_> {
    /// The index of the probe import in the copy: after the module's imports.
    fn probe(&self) -> u32 {
        self.imported
    }

    /// The copy's index of the body moved out of the `k`th chosen function.
    fn moved_index(&self, k: usize) -> u32 {
        self.imported + 1 + self.defined + k as u32
    }
}

impl Reencode for Rewriter<'_> {
    type Error = std::convert::Infallible;

    fn function_index(
        &mut self,
        func: u32,
    ) -> std::result::Result<u32, reencode::Error<Self::Error>> {
        Ok(match func >= self.imported {
            true => func + 1,
            false => func,
        })
    }

    fn parse_type_section(
        &mut self,
        types: &mut wasm_encoder::TypeSection,
        section: wasmparser::TypeSectionReader<'_>,
    ) -> std::result::Result<(), reencode::Error<Self::Error>> {
        reencode::utils::parse_type_section(self, types, section)?;

        // probe(function: i32, exit: i32)
        types
            .ty()
            .function([wasm_encoder::ValType::I32, wasm_encoder::ValType::I32], []);
        Ok(())
    }

    fn parse_import_section(
        &mut self,
        imports: &mut ImportSection,
        section: wasmparser::ImportSectionReader<'_>,
    ) -> std::result::Result<(), reencode::Error<Self::Error>> {
        reencode::utils::parse_import_section(self, imports, section)?;
        imports.import(
            hlse::abi::IMPORTS,
            PROBE,
            EntityType::Function(self.probe_type),
        );
        Ok(())
    }

    fn parse_function_section(
        &mut self,
        functions: &mut FunctionSection,
        section: wasmparser::FunctionSectionReader<'_>,
    ) -> std::result::Result<(), reencode::Error<Self::Error>> {
        reencode::utils::parse_function_section(self, functions, section)?;

        // The moved bodies keep their functions' types.
        for index in self.chosen.keys() {
            let defined = (index - self.imported) as usize;
            functions.function(self.layout.defined[defined]);
        }
        Ok(())
    }

    fn parse_custom_section(
        &mut self,
        module: &mut wasm_encoder::Module,
        section: wasmparser::CustomSectionReader<'_>,
    ) -> std::result::Result<(), reencode::Error<Self::Error>> {
        if let wasmparser::KnownCustom::Name(names) = section.as_known() {
            let mut remapped = wasm_encoder::NameSection::new();
            for subsection in names {
                match subsection {
                    Ok(Name::Module { name, .. }) => remapped.module(name),
                    Ok(Name::Function(map)) => {
                        let mut funcs = wasm_encoder::NameMap::new();
                        for naming in map.into_iter().flatten() {
                            let new_index = self.function_index(naming.index)?;
                            funcs.append(new_index, naming.name);
                        }
                        remapped.functions(&funcs);
                    }
                    _ => {}
                }
            }
            module.section(&remapped);
            return Ok(());
        }
        reencode::utils::parse_custom_section(self, module, section)
    }

    fn parse_code_section(
        &mut self,
        code: &mut CodeSection,
        section: wasmparser::CodeSectionReader<'_>,
    ) -> std::result::Result<(), reencode::Error<Self::Error>> {
        let chosen_index: BTreeMap<u32, (usize, u32)> = self
            .chosen
            .iter()
            .enumerate()
            .map(|(k, (&orig_idx, &probe_id))| (orig_idx, (k, probe_id)))
            .collect();

        for (position, body) in section.into_iter().enumerate() {
            let body = body?;
            let index = self.imported + position as u32;
            let mut function = self.new_function_with_parsed_locals(&body)?;
            let mut reader = body.get_operators_reader()?;
            while !reader.eof() {
                function.instruction(&self.parse_instruction(&mut reader)?);
            }

            let Some(&(k, probe_id)) = chosen_index.get(&index) else {
                code.function(&function);
                continue;
            };

            // The function keeps its index with a body that brackets the moved one.
            let id = probe_id as i32;
            let (params, _) = self.layout.types[self.layout.defined[position] as usize];
            let mut wrapper = wasm_encoder::Function::new([]);
            wrapper.instruction(&Instruction::I32Const(id));
            wrapper.instruction(&Instruction::I32Const(0));
            wrapper.instruction(&Instruction::Call(self.probe()));
            for param in 0..params {
                wrapper.instruction(&Instruction::LocalGet(param));
            }
            wrapper.instruction(&Instruction::Call(self.moved_index(k)));
            wrapper.instruction(&Instruction::I32Const(id));
            wrapper.instruction(&Instruction::I32Const(1));
            wrapper.instruction(&Instruction::Call(self.probe()));
            wrapper.instruction(&Instruction::End);
            code.function(&wrapper);

            self.moved.push(function);
        }

        for function in std::mem::take(&mut self.moved) {
            code.function(&function);
        }
        Ok(())
    }
}

impl Module {
    /// The module's bytes, shared by every copy made of them.
    pub fn bytes(&self) -> &Arc<[u8]> {
        &self.bytes
    }
}
