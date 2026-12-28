# Progress

| Phase | Status |
|---|---|
| 1. Validate data | Done. Reviewed; 5 defects and 2 gaps fixed. 98 tests |
| 2. Data loading, Python model, tests | Done. Independent reimplementation agreed to 6e-10; 2 test gaps closed |
| 3. Validation-period evaluation | Done. Reviewer recomputed 99 metrics from raw CSVs, all within 1e-10. Settings chosen |
| 4. Final test and betting simulation | Done. Run once after the lock; independently recomputed, no mismatch |
| 5. README | Done. Every number checked against `results/` by script |
| 6. Profile and optimise Python | Done. 21x faster, within 5e-11 of the reference |
| 7. Rust engine, agreement tests, benchmark | Done. 116x faster than the reference, within 5e-11 at the chosen settings |

**All phases complete (2026-12-28).** In a fresh clone, the README steps passed every test and linter,
and `python -m plpred all` regenerated all seven of its result files byte for byte.

**Added afterwards:** the `predict` command, at the user's request (R10, decision 23).
