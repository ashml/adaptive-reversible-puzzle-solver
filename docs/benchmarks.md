# Benchmark Notes

The local benchmark is designed to test reversible puzzle solvers across families rather than overfit to a single fixed distribution.

## Selected Local Result

| Candidate | Overall score | Solved rate | Avg time |
| --- | ---: | ---: | ---: |
| `solution` | `0.8142` | `0.5811` | `6.04s` |
| earlier baseline | `0.0876` | `0.0741` | `9.07s` |

## Per-Family Snapshot For `solution`

| Family | Score | Avg time | Note |
| --- | ---: | ---: | --- |
| lights | `1.9872` | `6.70s` | easy / low diagnostic value |
| topspin | `1.3333` | `1.32s` | strong small bidirectional behavior |
| pancake | `0.7556` | `4.96s` | useful structured-search signal |
| mixed | `0.3333` | `6.55s` | partial coverage |
| random_rules | `0.1515` | `15.79s` | hard generalization area |
| cycles | `0.0000` | `16.03s` | uncovered weakness |
| rowcol | `0.0000` | `17.75s` | uncovered weakness |

## Benchmark Philosophy

A useful generated benchmark should contain both shallow tasks and deeper diagnostic tasks.

- Shallow tasks catch runtime regressions and broken API behavior.
- Deeper tasks reveal whether a solver actually generalizes beyond memorized or all-zero cases.
- When a family becomes saturated, increase scramble depth or add rule interactions.
- When a family is too easy for every candidate, keep it for smoke coverage but lower its diagnostic weight.

## Reproducing A Broad Run

```bash
python broad_benchmark.py --submits solution --games 7 --tiers easy,medium --num_instances 6 --train_time 25 --solve_time 25 --seed 9292 --adaptive_calibrate --mark_easy --out broad_report.json
python summarize_bench.py broad_report.json --out broad_report_summary.json
```
