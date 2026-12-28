# Progress

**Status: blocked before phase 1.** `spec.md` contains only the AUTONOMOUS WORKFLOW
section. The project requirements it refers to ("any instruction above") are missing
from the file and from git history.

| Phase | Status |
|---|---|
| 1. Validate data | Preliminary manager check only; no code, tests or review yet |
| 2. Data loading, Python model, tests | Blocked: model not specified |
| 3. Validation-period evaluation | Blocked: split and metrics not specified |
| 4. Final test and betting simulation | Blocked: test period and betting rules not specified |
| 5. README | Not started |
| 6. Profile and optimise Python | Not started |
| 7. Rust engine, agreement tests, benchmark | Blocked: scope and tolerance not specified |

## Preliminary data check (2026-12-28)

Ad hoc read-only check. No model scores or betting results were computed.

| File in `data/raw/` | Season | Matches |
|---|---|---|
| `E0 (6).csv` | 2020/21 | 380 |
| `E0 (5).csv` | 2021/22 | 380 |
| `E0 (4).csv` | 2022/23 | 380 |
| `E0 (3).csv` | 2023/24 | 380 |
| `E0 (2).csv` | 2024/25 | 380 |
| `E0 (1).csv` | 2025/26 | 380 |
| `E0.csv` | 2026/27, partial, to 2026-12-21 | 160 |

- All files: 20 teams, no duplicate fixtures, results agree with goals, rows in date order.
- Every match has average closing odds (`AvgCH`, `AvgCD`, `AvgCA`) above 1.
- The six full seasons have 19 home and 19 away games per team.
- The stop condition on missing, duplicated or odds-less seasons is not triggered.
