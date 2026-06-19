# Adaptive Reversible Puzzle Solver

Adaptive Reversible Puzzle Solver is a compact research-style toolkit for solving reversible puzzle environments through a `train.py` / `solve.py` API. It combines train-time self-tuning, puzzle-family fingerprinting, generated local benchmarks, and a portfolio of exact and heuristic search strategies.

The project is built around a simple runtime contract:

- `train.py` observes the local environment and writes lightweight artifacts for the solver.
- `solve.py` reads puzzle states, routes each environment to a suitable strategy, and outputs action sequences.
- Benchmark scripts generate reversible puzzle families with controlled difficulty, run candidate solvers, and summarize quality and speed.

## What Is Inside

- `train.py` - adaptive training stage: rule fingerprinting, reverse tables, solver parameter selection, and reusable artifacts.
- `solve.py` - solver portfolio for small-state reverse lookup, toggle-style linear systems, beam search, sliding-style search, cyclic/static permutations, pancake/topspin-like moves, and mixed reversible rule sets.
- `broad_benchmark.py` - broad generated benchmark with adaptive calibration and diagnostic-value marking.
- `synthetic_benchmark.py` - smaller synthetic benchmark for quick iteration.
- `summarize_bench.py` - report aggregation and per-family metrics.
- `baseline/` - helper scripts used by the generated benchmark environments.

## Local Benchmark Snapshot

The strongest included solver version was selected by the local generated benchmark, not by a narrow fixed test set.

| Solver | Overall score | Solved rate | Avg time |
| --- | ---: | ---: | ---: |
| `solution` | `0.8142` | `0.5811` | `6.04s` |
| earlier baseline | `0.0876` | `0.0741` | `9.07s` |

The benchmark intentionally mixes easy sanity checks with harder diagnostic families. Easy/all-zero tasks can be marked as low diagnostic value so they do not hide regressions on deeper puzzles.

## Quick Start

Run the broad benchmark against the root `train.py` / `solve.py` pair:

```bash
python broad_benchmark.py --submits solution --games 7 --tiers easy,medium --num_instances 6 --train_time 25 --solve_time 25 --seed 9292 --adaptive_calibrate --mark_easy --out broad_report.json
python summarize_bench.py broad_report.json --out broad_report_summary.json
```

Run a faster synthetic check:

```bash
python synthetic_benchmark.py --submits solution --gyms rowcol,mixed --num_instances 20 --train_time 30 --solve_time 40 --out synthetic_report.json
python summarize_bench.py synthetic_report.json --out synthetic_report_summary.json
```

## API Contract

A generated environment provides reversible actions and puzzle states. The training stage may spend its allotted time building artifacts such as reverse maps, family fingerprints, and tuned routing parameters. The solve stage then uses those artifacts to produce an action sequence for each input state.

Typical files used by a benchmark run:

- `gym.py` - environment definition for the current puzzle family.
- `input_states.jsonl` - states to solve.
- `output_actions.csv` - solver output.

## Design Notes

The solver is deliberately portfolio-based. Some puzzle families are best handled by exact reverse lookup, others by algebraic structure, and others by bounded beam or bidirectional search. The train stage acts as an adaptation layer: it fingerprints the environment, estimates which solver mode is promising, and stores small artifacts that keep inference lightweight.

The benchmark generator is part of the project because local evaluation quality matters. If two solvers both solve all easy instances, the benchmark should raise depth, add rule interactions, or mark that family as low diagnostic value instead of over-weighting solved trivial cases.
