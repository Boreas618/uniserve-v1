//! The allocator host: the queue pair's allocator (`evoserve::allocator::Allocator`, registered
//! at the key `allocator`) instantiated on the scheduler's thread, answering the buffer pool's
//! questions.
//!
//! The pool asks the queue pair's allocator where each page of a step goes
//! (`Completion::Ask`), and the scheduler answers with `Request::Answer`: `allocate(demands)`'s
//! offsets, or `migrate(demands)`'s moves when the pool asks it to make room. Places the pool
//! learns are free (`Completion::Freed`) go to `deallocate`. The allocator holds no memory: the
//! pool checks every answer against its own ledger, so a wrong answer costs a refusal or memory
//! and never a page (`evoserve::allocator`).
//!
//! The allocator is the deployment's when its module registers one, and the built-in packages'
//! (`slab`) otherwise. The host serves an allocator's base objects (`allocator::arenas`,
//! `allocator::held`) from what it learned of the queue pair's arenas: the arenas of the session
//! layout, every place an answer gave, every move's destination, minus what the pool freed; the
//! pool states every place its arenas hold with the first question to a new instance, which
//! replaces what the host learned. A fault of the deployment's allocator (a trap, exhausted fuel,
//! an answer the interface does not allow) makes the built-in one answer from then on, and the
//! pool is told a new instance answers (`Request::Instance`).

use std::collections::BTreeMap;
use std::sync::{Arc, Mutex};

use evoserve::allocator::{Arena, Demand, Location, Medium, Move, Page};
use evoserve::objects::{AllocatorHostObject, ClockObject, RequestStoreObject};
use evoserve::request::{Request as View, RequestId as ViewId};
use proto::request::RequestId;
use registry::{Access, Module, Registry};
use service::lock;
use storage::runtime::{self, OwnerId};

use super::package::Records;
use super::types::Fault;

/// The interface the allocator is registered under, and the key the host calls.
const INTERFACE: &str = "Allocator";
const KEY: &str = "allocator";

/// The memory an allocator's instance may grow to: its indexes over every arena's pages.
const MEMORY: usize = 256 << 20;

/// What the host knows of the queue pair's arenas: their sizes, and every place held there.
#[derive(Debug, Default)]
struct Places {
    arenas: Vec<Arena>,
    /// Every place held, by arena and offset, with its bytes.
    held: BTreeMap<(u32, u64), u64>,
}

/// The base objects an allocator reads, served from [`Places`].
#[derive(Clone, Debug, Default)]
struct Host(Arc<Mutex<Places>>);

impl AllocatorHostObject for Host {
    fn arenas(&self) -> Vec<Arena> {
        lock(&self.0).arenas.clone()
    }

    fn held(&self, arena: u32) -> Vec<Page> {
        lock(&self.0)
            .held
            .range((arena, 0)..=(arena, u64::MAX))
            .map(|(&(arena, offset), &bytes)| Page {
                arena,
                offset,
                bytes,
            })
            .collect()
    }
}

/// The queue pair's allocator and the base objects it reads.
pub(super) struct Allocator {
    registry: Registry,
    builtins: Module,
    module: Option<Module>,
    host: Host,
    records: Records,
    fuel: u64,
    /// The context of each context class, by class number: a demand names its context by class
    /// and the allocator reads it by its index in the model's declaration.
    contexts: Vec<Option<usize>>,
    /// The tiers the deployment registered, by their number on the wire.
    tiers: Vec<String>,
    /// Whether the deployment's allocator faulted and the built-in one answers.
    pub(super) fell_back: bool,
}

impl Allocator {
    /// The allocator of `module` over `builtins` (the built-in packages' `slab` when the module
    /// registers none), whose calls run within `fuel`, over `arenas`, the queue pair's arenas.
    /// Demands name contexts by class: `contexts` gives each class's context. Its demands'
    /// requests read their fields from `records`, which the scheduler serves before each call.
    ///
    /// # Errors
    ///
    /// [`Fault::Package`] when neither module registers an allocator, or one does not load.
    pub(super) fn new(
        (builtins, module): (Module, Option<Module>),
        records: Records,
        fuel: u64,
        arenas: Vec<Arena>,
        contexts: Vec<Option<usize>>,
    ) -> Result<Self, Fault> {
        let host = Host(Arc::new(Mutex::new(Places {
            arenas,
            held: BTreeMap::new(),
        })));
        let registry = instance((&builtins, module.as_ref()), &host, &records, fuel)?;
        Ok(Self {
            registry,
            builtins,
            module,
            host,
            records,
            fuel,
            contexts,
            tiers: Vec::new(),
            fell_back: false,
        })
    }

    /// The bytes of arena `arena` changed to `bytes` (a `Resized`).
    pub(super) fn resized(&mut self, arena: u32, bytes: u64) {
        let mut places = lock(&self.host.0);
        if let Some(known) = places.arenas.iter_mut().find(|known| known.index == arena) {
            known.bytes = bytes;
        }
    }

    /// The bytes held in `arena` and the arena's bytes.
    pub(super) fn usage(&self, arena: u32) -> (u64, u64) {
        let places = lock(&self.host.0);
        let held = places
            .held
            .range((arena, 0)..=(arena, u64::MAX))
            .map(|(_, bytes)| *bytes)
            .sum();
        let bytes = places
            .arenas
            .iter()
            .find(|known| known.index == arena)
            .map_or(0, |known| known.bytes);
        (held, bytes)
    }

    /// The answer to the pool's question `question` over `demands` (`Completion::Ask`), each
    /// demand's owner resolved to its request by `requests`: `migrate`'s moves when `migrate`,
    /// `allocate`'s offsets otherwise. `held`, stated to a new instance, replaces every place the
    /// host knows. A fault of the deployment's allocator is answered by the built-in one, and
    /// returns `Instance` after the answer, which tells the pool a new instance answers.
    ///
    /// # Errors
    ///
    /// The built-in allocator's own fault, which nothing answers in its place.
    pub(super) fn answer(
        &mut self,
        (question, migrate): (u64, bool),
        demands: &[runtime::Demand],
        held: Option<Vec<runtime::Page>>,
        requests: impl Fn(OwnerId) -> Option<RequestId>,
    ) -> Result<Vec<runtime::Request>, Fault> {
        if let Some(held) = held {
            let mut places = lock(&self.host.0);
            places.held = held
                .iter()
                .map(|page| ((page.arena, page.offset), page.bytes))
                .collect();
        }
        let asked: Vec<Demand> = demands
            .iter()
            .map(|demand| self.demand(demand, &requests))
            .collect();

        let mut answers = Vec::new();
        let answer = match self.ask(&asked, migrate) {
            Ok(answer) => answer,
            Err(fault) if !self.fell_back => {
                tracing::warn!(%fault, "the deployment's allocator faulted: the built-in one answers");
                self.fall_back()?;
                answers.push(runtime::Request::Instance);
                self.ask(&asked, migrate)?
            }
            Err(fault) => return Err(fault),
        };

        let (offsets, moves) = match answer {
            Asked::Offsets(offsets) => {
                let mut places = lock(&self.host.0);
                for (demand, offset) in asked.iter().zip(&offsets) {
                    if let Some(offset) = offset {
                        places.held.insert((demand.arena, *offset), demand.bytes);
                    }
                }
                (offsets, Vec::new())
            }
            Asked::Moves(moves) => (Vec::new(), moves),
        };
        answers.insert(
            0,
            runtime::Request::Answer {
                question,
                offsets,
                moves,
            },
        );
        Ok(answers)
    }

    /// Pages the pool learned are free: the host holds them no more, and the allocator is told.
    ///
    /// # Errors
    ///
    /// The built-in allocator's fault.
    pub(super) fn freed(
        &mut self,
        pages: &[runtime::Page],
    ) -> Result<Vec<runtime::Request>, Fault> {
        let pages: Vec<Page> = pages.iter().map(page_of).collect();
        {
            let mut places = lock(&self.host.0);
            for page in &pages {
                places.held.remove(&(page.arena, page.offset));
            }
        }
        match self.call::<_, ()>(evoserve::abi::allocator::DEALLOCATE, &(pages,)) {
            Ok(()) => Ok(Vec::new()),
            Err(fault) if !self.fell_back => {
                tracing::warn!(%fault, "the deployment's allocator faulted: the built-in one answers");
                self.fall_back()?;
                Ok(vec![runtime::Request::Instance])
            }
            Err(fault) => Err(fault),
        }
    }

    /// A move's destination is held from the pool's `Move` on; its source until it is freed.
    pub(super) fn moving(&mut self, page: &runtime::Page, to: &runtime::Location) {
        if let runtime::Location::Page(to) = to {
            lock(&self.host.0)
                .held
                .insert((to.arena, to.offset), page.bytes);
        }
    }

    /// The fuel of each call from here on.
    pub(super) fn set_fuel(&mut self, fuel: u64) {
        if self.fuel != fuel {
            self.fuel = fuel;
            self.registry.set_fuel(fuel);
        }
    }

    /// `demand` as the allocator reads it.
    fn demand(
        &self,
        demand: &runtime::Demand,
        requests: &impl Fn(OwnerId) -> Option<RequestId>,
    ) -> Demand {
        let request = requests(demand.owner).map_or(0, |id| id.0);
        let context = self
            .contexts
            .get(demand.context as usize)
            .copied()
            .flatten()
            .unwrap_or(demand.context as usize);
        Demand {
            request: View::new(ViewId(request), None),
            context,
            arena: demand.arena,
            bytes: demand.bytes,
            align: demand.align,
            position: demand.position,
            optional: demand.optional,
            copy_of: demand.copy_of.map(|location| match location {
                runtime::Location::Page(page) => Location::Page(page_of(&page)),
                runtime::Location::Tier(tier) => Location::Tier(
                    self.tiers
                        .get(tier as usize)
                        .cloned()
                        .unwrap_or_else(|| tier.to_string()),
                ),
            }),
        }
    }

    /// `allocate` or `migrate` of the serving instance, its answer held to what the interface
    /// allows: an offset per demand; a move of a held page to a place in an arena or a tier the
    /// deployment registered.
    fn ask(&mut self, demands: &[Demand], migrate: bool) -> Result<Asked, Fault> {
        if migrate {
            let moves: Vec<Move> =
                self.call(evoserve::abi::allocator::MIGRATE, &(demands.to_vec(),))?;
            let moves = moves
                .into_iter()
                .map(|moved| self.move_of(moved))
                .collect::<Result<Vec<_>, Fault>>()?;
            return Ok(Asked::Moves(moves));
        }
        let offsets: Vec<Option<u64>> =
            self.call(evoserve::abi::allocator::ALLOCATE, &(demands.to_vec(),))?;
        if offsets.len() != demands.len() {
            return Err(Fault::Illegal(format!(
                "the allocator placed {} pages of {} demanded",
                offsets.len(),
                demands.len()
            )));
        }
        Ok(Asked::Offsets(offsets))
    }

    /// A move as the pool takes it: its destination a place or a registered tier by number.
    fn move_of(&self, moved: Move) -> Result<(runtime::Page, runtime::Location), Fault> {
        let to = match moved.to {
            Location::Page(page) => runtime::Location::Page(wire_page(&page)),
            Location::Tier(name) => {
                let number = self
                    .tiers
                    .iter()
                    .position(|tier| *tier == name)
                    .ok_or_else(|| {
                        Fault::Illegal(format!("the allocator moves a page to tier `{name}`, which the deployment does not register"))
                    })?;
                runtime::Location::Tier(u32::try_from(number).unwrap_or(u32::MAX))
            }
        };
        Ok((wire_page(&moved.page), to))
    }

    /// Method `method` of the serving instance on `arguments`, under a share of its mount
    /// point; its failure, or a reply that does not decode, is the instance's fault.
    fn call<A: serde::Serialize, R: serde::de::DeserializeOwned>(
        &mut self,
        method: u32,
        arguments: &A,
    ) -> Result<R, Fault> {
        let input =
            evoserve::abi::encode(arguments).map_err(|error| Fault::Illegal(error.to_string()))?;
        let output = self
            .registry
            .lease(INTERFACE, KEY, method, &input)
            .map_err(Fault::Package)?;
        evoserve::abi::decode(&output).map_err(|error| Fault::Illegal(error.to_string()))
    }

    /// The built-in allocator answers from now on: a fresh instance of the built-in packages'
    /// module alone, which reads the places held from the host.
    fn fall_back(&mut self) -> Result<(), Fault> {
        self.registry = instance((&self.builtins, None), &self.host, &self.records, self.fuel)?;
        self.module = None;
        self.fell_back = true;
        Ok(())
    }
}

/// What an allocator answered.
enum Asked {
    Offsets(Vec<Option<u64>>),
    Moves(Vec<(runtime::Page, runtime::Location)>),
}

/// A registry of `builtins` and `module` whose allocator reads `host`'s arenas and places and
/// `records`' request fields.
fn instance(
    (builtins, module): (&Module, Option<&Module>),
    host: &Host,
    records: &Records,
    fuel: u64,
) -> Result<Registry, Fault> {
    let budget = registry::Budget {
        fuel,
        memory: MEMORY,
        deadline_ms: registry::Budget::SCHEDULE.deadline_ms,
    };
    // What every host lends (`crate::stats::objects`), with the allocator's base objects and
    // the requests and clock the schedule's calls read.
    let mut objects = crate::stats::objects();
    objects.register_service::<dyn AllocatorHostObject>(Box::new(host.clone()), Access::Read);
    objects.register_service::<dyn RequestStoreObject>(Box::new(records.clone()), Access::Read);
    objects.register_service::<dyn ClockObject>(Box::new(records.clone()), Access::Read);
    let registry =
        Registry::with_builtins(builtins, module, objects, budget).map_err(Fault::Package)?;
    if !registry.resolves(INTERFACE, KEY) {
        return Err(Fault::Package(registry::Error::Unresolved {
            interface: INTERFACE.to_owned(),
            key: KEY.to_owned(),
        }));
    }
    Ok(registry)
}

/// The arenas of the session layout `layout`, as `opened` sized them: each region an arena of
/// its units of its part bytes (the bytes of one rank's part, in which every offset is stated),
/// named by the number the buffer pool gave it, which every page it states names. `opened`
/// states the regions in the layout's order, each with that number, which is not the region's
/// position in the layout once the host holds another session's regions.
pub(super) fn arenas(layout: &runtime::Open, opened: &runtime::Opened) -> Vec<Arena> {
    opened
        .regions
        .iter()
        .zip(&layout.regions)
        .filter_map(|(&(number, units), region)| {
            let medium = match region.tier {
                runtime::Medium::Device => Medium::Device,
                runtime::Medium::Host => Medium::Host,
                runtime::Medium::Remote => return None,
            };
            Some(Arena {
                index: u32::from(number),
                medium,
                bytes: u64::from(units).saturating_mul(region.part_bytes),
            })
        })
        .collect()
}

fn page_of(page: &runtime::Page) -> Page {
    Page {
        arena: page.arena,
        offset: page.offset,
        bytes: page.bytes,
    }
}

fn wire_page(page: &Page) -> runtime::Page {
    runtime::Page {
        arena: page.arena,
        offset: page.offset,
        bytes: page.bytes,
    }
}
