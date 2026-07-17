# Optimization Notes

## Objective and constraints

The task is to minimize simulated cycles for a tree-traversal and hash workload on a constrained VLIW machine. Correctness is fixed by the upstream submission suite, and the `tests/` directory must remain unchanged.

The final implementation reaches **1,135 cycles** on the official workload. Its design follows three constraints:

1. optimize the simulator's actual execution model, not Python runtime;
2. preserve data dependencies while filling per-engine issue slots; and
3. treat every low score as invalid until it passes the untouched submission suite.

## Architecture

### Dependency-aware VLIW scheduling

Kernel operations are represented as a directed acyclic graph. The scheduler tracks predecessor completion, reverse depth, forward depth, slack, and engine-specific priority. Ready operations are packed into the available `alu`, `valu`, `load`, `store`, and `flow` slots each cycle.

This matters because the shortest source program is not necessarily the fastest schedule: dependency shape and engine occupancy determine the simulated cycle count.

### Batch vectorization

The primary path processes the batch in `VLEN`-wide groups. Vector ALU operations amortize hash and state updates, while scalar lane operations are used where indexed loads or fine-grained path state require them. A scalar kernel remains available when the batch size is not vector-aligned.

### Tree-level specialization

Frequently accessed shallow nodes are loaded once and selected in registers. Deeper levels use indexed loads. This balances scratch-space pressure, selector cost, and load-engine demand instead of applying one access strategy to every depth.

### Initialization overlap

Constants, broadcasts, input loads, and body operations are expressed in one dependency graph. Body work starts as soon as its essential inputs are ready, allowing useful ALU/VALU work to overlap with later initialization loads.

### State and hash transformations

The kernel carries compact path state across selected depths and uses algebraically equivalent hash/state transformations to remove or defer work from congested parts of the schedule. Compensating transformations preserve the final values verified by the reference implementation.

## What measurement changed

Several plausible ideas did not improve the result:

- rearranging already-ready operations could not eliminate resource-bound VALU pressure;
- increasing temporary pools often traded false dependencies for scratch pressure without reducing the critical path;
- dynamic regrouping introduced more load/store work than it saved; and
- local instruction-count reductions sometimes produced worse schedules because they lengthened dependencies or shifted pressure to a saturated engine.

The useful pattern was to measure both structural cost (operation counts and dependency depth) and the emitted schedule, then retain a change only after the official tests passed.

## Verification

```bash
git diff --exit-code 5452f74 -- tests/
python tests/submission_tests.py
```

Observed result:

```text
CYCLES:  1135
.........
Ran 9 tests in 0.514s
OK
```
