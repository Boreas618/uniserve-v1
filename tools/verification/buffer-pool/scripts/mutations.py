#!/usr/bin/env python3
"""Mutation tests of the Rust buffer pool (L4): every deleted rule is caught.

    mutations.py [RULE...]          (R1 to R11 by default)

For each rule R1 to R11 of specs/buffer-pool.md §9, the guard that enforces
it in core/src/buffer_pool is replaced as stated below, the
crate's buffer pool tests are run, and the source is restored. A rule is
caught when the mutated crate compiles and at least one test fails. Prints
one line per rule with the tests that caught it and exits non-zero when a
rule is not caught, a mutation no longer applies (its text is not found
exactly once), or the mutated crate does not compile.

Run it with nothing else building the crate: it edits the source in place.
"""

import pathlib
import re
import subprocess
import sys

ROOT = pathlib.Path(__file__).resolve().parents[4]
SOURCE = ROOT / "core/src/buffer_pool"

# rule: what is left out, and the replacements (file, text, replacement).
MUTATIONS = {
    "R1": (
        "an allocation at an occupied position is taken",
        [
            (
                "mod.rs",
                """        if count == 0 || !self.free_positions(client, owner, class, at, count) {
            return Err(Cause::Position);
        }
        let regions: Vec<u8> =""",
                """        let regions: Vec<u8> =""",
            )
        ],
    ),
    "R2": (
        "runs return to their region while other holders remain",
        [
            (
                "mod.rs",
                """        if refs > 1 {
            self.set_block_refs(id, refs - 1);
            self.touch(id);
            return;
        }""",
                """        if false && refs > 1 {
            self.set_block_refs(id, refs - 1);
            self.touch(id);
            return;
        }""",
            )
        ],
    ),
    "R3": (
        "stamped work takes effect when it is taken",
        [
            (
                "mod.rs",
                """            if let Some(gidx) = self.groups_find(client, group) {
                if self.groups.val_at(gidx).completed < stamp {""",
                """            if let Some(gidx) = self.groups_find(client, group) {
                if false && self.groups.val_at(gidx).completed < stamp {""",
            ),
            (
                "mod.rs",
                """                if let Some(gidx) = self.groups_find(client, group) {
                    if self.groups.val_at(gidx).completed < stamp {""",
                """                if let Some(gidx) = self.groups_find(client, group) {
                    if false && self.groups.val_at(gidx).completed < stamp {""",
            ),
        ],
    ),
    "R4": (
        "a second block is committed under a cached key",
        [
            (
                "mod.rs",
                """        if cached {
            self.reclaim(block);
            return Completion::Duplicate;""",
                """        if cached && false {
            self.reclaim(block);
            return Completion::Duplicate;""",
            )
        ],
    ),
    "R5": (
        "a clone hands out the cached block as private",
        [
            (
                "copies.rs",
                """        let region = self.block_region(source);
        let size = self.block_units(source);""",
                """        if let Some(oidx) = self.owners_find(client, owner) {
            self.retain_block(source);
            self.own_block(source);
            let _ = self.owner_table_insert(oidx, class, at, Held::Private(source));
            return Ok(Some(Completion::Cloned));
        }
        let region = self.block_region(source);
        let size = self.block_units(source);""",
            )
        ],
    ),
    "R6": (
        "a commit is cancelled when its owner let go of the block",
        [
            (
                "mod.rs",
                """        // R4: a key that is cached keeps its block; this one stays private.
        if cached {""",
                """        let holds = match self.owners_find(client, owner) {
            Some(oidx) if (class as usize) < self.owners.val_at(oidx).tables.len() => {
                matches!(
                    table_get(self.owners.val_at(oidx).tables[class as usize].as_slice(), at),
                    Some(Held::Private(other)) if other == block
                )
            }
            _ => false,
        };
        if !holds {
            self.reclaim(block);
            return Completion::Duplicate;
        }
        if cached {""",
            )
        ],
    ),
    "R7": (
        "an eviction takes a block that has a pin",
        [
            (
                "mod.rs",
                """            if self.block_region(bid) == region && self.block_refs(bid) == 1 {""",
                """            if self.block_region(bid) == region {""",
            )
        ],
    ),
    "R8": (
        "a copy made on trial is visible to every epoch",
        [
            (
                "mod.rs",
                """    pub(crate) fn visible(&self, maker: Option<u64>, client: ClientId) -> bool {
        match maker {""",
                """    pub(crate) fn visible(&self, maker: Option<u64>, client: ClientId) -> bool {
        if true { return true; }
        match maker {""",
            )
        ],
    ),
    "R9": (
        "a task's blocks are released at its deadline",
        [
            (
                "tasks.rs",
                """            self.stopped.push_back(task);
            if let Some(comp) = completion {""",
                """            if let Some(dropped) = self.copies_remove(task) {
                for cp in dropped {
                    self.drop_copy(task.0.0, cp);
                }
            }
            self.stopped.push_back(task);
            if let Some(comp) = completion {""",
            )
        ],
    ),
    "R10": (
        "a unit joins a region whatever holds its bytes",
        [
            (
                "region.rs",
                """                let taken = take_units(quota, (unit as u64) * self.unit_bytes, self.unit_bytes, wanted);""",
                """                let _ = take_units(quota, (unit as u64) * self.unit_bytes, self.unit_bytes, wanted);
                let taken = wanted;""",
            )
        ],
    ),
    "R11": (
        "a host copy is loaded and restored whatever host parts hold it",
        [
            (
                "mod.rs",
                """        self.block_valid(host_id)
            .holds(self.parts(client, group, class))""",
                """        true || self.block_valid(host_id)
            .holds(self.parts(client, group, class))""",
            )
        ],
    ),
}


def run_tests():
    command = ["cargo", "test", "-p", "uniserve-core", "--lib", "buffer_pool"]
    result = subprocess.run(command, cwd=ROOT, capture_output=True, text=True)
    output = result.stdout + result.stderr
    compiled = "could not compile" not in output
    failed = re.findall(r"^test buffer_pool::(\S+) \.\.\. FAILED", output, flags=re.M)
    return compiled, failed, output


def main():
    rules = sys.argv[1:] or list(MUTATIONS)
    status = 0
    for rule in rules:
        left_out, replacements = MUTATIONS[rule]
        originals = {name: (SOURCE / name).read_text() for name, _, _ in replacements}
        try:
            texts = dict(originals)
            stale = False
            for name, text, replacement in replacements:
                stale |= texts[name].count(text) != 1
                texts[name] = texts[name].replace(text, replacement)
            if stale:
                print(f"FAIL  {rule}: the mutation no longer applies ({left_out})")
                status = 1
                continue
            for name, text in texts.items():
                (SOURCE / name).write_text(text)
            compiled, failed, output = run_tests()
        finally:
            for name, text in originals.items():
                (SOURCE / name).write_text(text)

        if not compiled:
            errors = [line for line in output.splitlines() if line.startswith("error")]
            print(f"FAIL  {rule}: the mutated crate does not compile: {errors[:1]}")
            status = 1
        elif failed:
            print(f"ok    {rule}: {left_out}; caught by {', '.join(sorted(failed))}")
        else:
            print(f"FAIL  {rule}: {left_out}; no test fails")
            status = 1
    return status


if __name__ == "__main__":
    sys.exit(main())
