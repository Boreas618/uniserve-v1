# The GraphLease model

The formal model of the memory a captured CUDA graph addresses and its owners' releases (`platform::Lease`, `platform::Lender`, the recording a capture makes in `ops`, and `GraphPool`'s retiring regions in the engine). An owner maps a range of device addresses and may give it back. A capture records each range its nodes address, in the mapping that holds its addresses then, and holds a lease of it. A replay is queued on the stream and uses its ranges when the device passes it. A graph's drop records a point behind its last replay, and its leases return once the point is observed. An owner that gave a range back unmaps it only once no lease of it is held; until then the range is retiring, keeps its addresses, and no new mapping takes them.

The model's actions name the steps of the resource interface's device model (`Capture` and `Launch` are its `Grant` and `Issue`, `Pass` and the point's observation its `Pass` and `Observe`, `Return` and `Release` its own), specialised to graphs. Pages a kernel reaches through an index into a device table lie inside a leased range and are outside the model: a lease keeps a range mapped, it does not make an index correct.

## Layout

| Folder | What it holds |
| --- | --- |
| `model/` | `GraphLease.tla`: the ranges (`mapped`, `epoch`, `owned`), the graphs (`gstate`, `names`, `leases`, `launched`, `observed`), the stream (`queue`); the actions `Capture`, `Launch`, `Drop`, `Pass`, `Return`, `GiveBack`, `Release`, `Remap`; three hazards switched on by name in `Hazards`: `MissingLease`, `EarlyDrop`, `IgnoreLeases`; the properties `NoUnmappedUse` and `RetiredReleased` and three witnesses |
| `configs/` | `MC_GraphLease`: two ranges, two graphs, at most two replays, each range's addresses mapped again at most once |
| `scripts/` | `tlc.sh` (one configuration), `suite.sh` (`design`, `hazards`, `witnesses`, `liveness`) |
| `log.md` | Every run with its prediction written beforehand and its recorded outcome |

| Property | States | Established |
| --- | --- | --- |
| `NoUnmappedUse` | No range is unmapped, nor its addresses mapped again for another owner, while a graph that can replay over it exists or a replay of it is queued | Checked (TLC, `MC_GraphLease`); `MissingLease`, `EarlyDrop` and `IgnoreLeases` violate it |
| `RetiredReleased` | A range its owner gave back is unmapped in the end, once every graph over it was dropped and the device passed its last replay | Checked (TLC, `FairSpec`) |

## Running the checks

```bash
tools/verification/graph-lease/scripts/suite.sh                 # design, hazards, witnesses, liveness
tools/verification/graph-lease/scripts/tlc.sh MC_GraphLease      # one configuration
```

## Not established

That the implementation refines the model: the types make an unleased address uncapturable in safe code (`ops::Operand`, the tensor constructors of `ops`), and the GPU tests check a region's release after its graphs' last replay (`backends/engine/tests/it/graphs_device.rs`) and a capture's leases (`backends/ops/tests/lease.rs`), but no trace of the engine is replayed on the model. Native code behind the FFI boundary that forms an address of its own is trusted.
