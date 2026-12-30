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
14. **Chosen settings: half-life 240 days, ridge 10, promoted shift 0.3.** Ridge was extended once, to
    30, which was worse. Promoted shift won at the edge of its grid; R3.3 does not extend that axis,
    so it was left alone.
15. **The betting rule stays at 5%** although it lost 14% on validation. It was fixed in advance.
16. **`validation` and `test` always use the reference model in `model.py`.** The optimised Python of
    phase 6 is used for tuning and benchmarks only, so it cannot alter the frozen results.
17. **If a test forecast is infeasible or does not converge**, the test counts as failed and is
    reported as such. Settings will not be changed to make it pass.
18. **Warm starts are only valid at ordinary half-lives.** With half-lives of about 10 days or less,
    all training weights can be tiny and the previous solution may already pass the absolute 1e-8
    gradient test, so the optimised Python can stop early, and the Rust engine shares the design.
    Tuning cannot go below 30 days, and agreement there is within 1e-8.
19. **`benchmark` is not part of `all`**, because timings are not reproducible.
20. **Line-search tolerance in the optimised engines.** Review found that the Rust engine could report
    a false "no convergence" when large terms cancel to a loss near zero. Rust and `fast.py` were
    fixed. `model.py` has the same formula but was left alone: it never failed, and every fit behind
    the test results passed the gradient test, so there was no reason to touch the frozen path.
21. **Tuning files were regenerated once with the optimised model.** Log losses moved by less than
    1e-12; the winner and the frozen settings are the same.
22. **Phases 5 to 7 share one commit.** The README, optimised Python, Rust engine and benchmark were
    built in overlapping steps and refer to each other, so separate commits would not each have worked.
23. **`predict` trains on 2026/27 results**, unlike everything else, because a forecast of an upcoming
    match needs current form. It never scores that season, and the model and settings are unchanged.
