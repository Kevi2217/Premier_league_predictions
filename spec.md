AUTONOMOUS WORKFLOW
This section overrides any instruction above to stop, ask me or wait for approval.

Team
- The main session is the manager. Use only the "worker" subagent, with at most two running at once. Workers must not start agents.
- The manager plans, assigns tasks, reviews diffs, runs all checks and is the only one that commits.
- Run workers in parallel only on independent tasks with separate files. State which files each may edit. Do phase 1 with one worker.
- A worker never approves its own work. The other worker reviews it against SPEC.md and tries to break it.

Phases
1. Validate data.
2. Data loading, Python model and tests.
3. Validation-period evaluation. Fix all choices.
4. Final test and betting simulation.
5. README.
6. Profile and optimise Python.
7. Rust engine, agreement tests, benchmark and final README.

Gate after each phase
- All tests and linters pass, the other worker has reviewed the work, and the manager has checked each relevant requirement.
- Commit locally, update PROGRESS.md and continue. Never push.

Self-correction
- On failure: reproduce it, find the cause, add a failing test, fix it and rerun all tests.
- Never delete, skip or weaken a test, tolerance or requirement to pass a gate.
- After three failed attempts, try a different approach. If that also fails, log it in PROGRESS.md and continue with work that does not depend on it.
- Record assumptions and deviations in DECISIONS.md.

Test-set lock
- Before phase 4, commit FROZEN.json with the chosen settings and a hash of the config. Test evaluation must refuse to run without a matching file.
- Before that, do not compute or inspect test-period scores or betting results.
- After the test run, do not change the model, settings or betting rules. Only a demonstrable bug justifies a rerun. Add a test for it and report both results.
- Use validation data for Rust agreement tests and benchmarks.
- Treat a large betting profit as a suspected bug. Check for leakage first.

Stop and ask me only if
- a season between 2020/21 and 2025/26 is missing, duplicated or lacks average closing odds;
- the work needs payment, credentials, administrator rights or changes outside this folder;
- all remaining work is blocked.

Finish with a short report: results, failed or skipped requirements, deviations, and the command that reproduces everything.