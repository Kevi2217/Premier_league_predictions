# Decisions

1. **Requirements drafted by the manager.** `spec.md` holds only the workflow; its project
   requirements are missing. On 2026-12-28 the user granted full autonomy, so the manager wrote
   `REQUIREMENTS.md` before computing any score. `spec.md` is unchanged.
2. **Split.** Two burn-in, two validation and two test seasons. Two test seasons give 760 matches,
   which matters because betting returns are noisy.
3. **2026/27 is not modelled.** The season is incomplete and `spec.md` names only 2020/21-2025/26.
4. **Two-stage fit.** Classic Dixon-Coles estimates rho jointly. Fitting rho second makes both
   problems convex, so Python and Rust must reach the same unique answer.
5. **Betting threshold fixed at 5% in advance.** Tuning it on validation returns would mostly fit noise.
6. **Exposure to test data before the lock.** The structural check covered every season and printed
   overround ranges plus the first and last row of each file. No test scores or returns were computed.
7. **Work is on branch `autonomous-build`**, so `main` stays as the user left it. Nothing is pushed.
8. **Data checks beyond R1.3**, added after the phase 1 review: dates must not go backwards within a
   file, no team plays twice on one date, odds are finite with an overround between 0 and 0.2, and
   unexpected or mixed seasons are rejected. All seven files pass.
9. **`.gitattributes` pins the raw CSVs to CRLF**, so recorded file hashes match on every platform.
10. **Non-positive tau is an error, never clipped.** If a grid setting triggers it for any validation
    forecast, `tune` records that setting as infeasible and it cannot be chosen.
11. **Rho is 0 when no training match has a low score**, since the data then say nothing about it.
12. **The tuning grid is a constant in code**; `config.toml` holds only the chosen values.
13. **The Rust engine is started during phase 3**, because it touches no shared files. It is gated in phase 7.
