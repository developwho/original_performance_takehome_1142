# VLIW Kernel Optimization — 1,135 Cycles

An optimized solution to [Anthropic's Original Performance Take-Home](https://github.com/anthropics/original_performance_takehome). The final kernel completes the official workload in **1,135 simulated clock cycles**, a **130.16× speedup** over the 147,734-cycle baseline.

> Lower is better. The official test suite passes 9/9, and the upstream `tests/` directory is unchanged.

## Results

| Metric | Result |
| --- | ---: |
| Final cycle count | **1,135** |
| Baseline | 147,734 |
| Speedup | **130.16×** |
| Official tests | **9/9 passing** |
| Test integrity | Unchanged from upstream |

The result is below the upstream README's published 1,363-cycle Claude Opus 4.5 improved-harness benchmark. This is a comparison against a published reference point, not a claim about the unpublished best human result.

## What changed

The implementation in [`perf_takehome.py`](perf_takehome.py) combines:

- a dependency-aware list scheduler that packs independent operations into VLIW bundles;
- vectorized processing across the batch;
- cached and selector-based access for shallow tree levels;
- overlapped initialization and kernel-body work;
- algebraic state transformations that reduce work on the critical path; and
- a scalar fallback for non-vector-sized inputs.

The optimization process focused on measured bottlenecks rather than source-level instruction count alone. See [`docs/optimization-notes.md`](docs/optimization-notes.md) for the design rationale and trade-offs.

## Reproduce the result

Requirements: Python 3.11+; no third-party packages are needed.

```bash
python tests/submission_tests.py
```

Expected summary:

```text
CYCLES:  1135
Ran 9 tests
OK
```

Verify that the official tests remain unchanged from the upstream base commit:

```bash
git diff --exit-code 5452f74 -- tests/
```

## Repository layout

```text
.
├── perf_takehome.py          # Optimized kernel and scheduler
├── problem.py                # Upstream simulator and problem definition
├── tests/                    # Unmodified official verification suite
├── watch_trace.py            # Upstream trace tooling
├── watch_trace.html
├── docs/
│   └── optimization-notes.md
└── UPSTREAM_README.md        # Original challenge description
```

## Attribution and usage

This repository is a portfolio solution derived from Anthropic's [original challenge repository](https://github.com/anthropics/original_performance_takehome). The challenge, simulator, tests, and trace tooling originate from Anthropic; the optimized kernel and accompanying portfolio documentation are the solution work presented here.

The upstream repository does not currently include an explicit open-source license. Accordingly, this repository does not add a license over upstream material. Review the upstream terms before redistributing or reusing the code beyond GitHub's repository viewing and forking functionality.
