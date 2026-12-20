# Builder prompt

Paste everything below the line into the builder. Change the phase number.

---

You are building the project specified in `spec/`. Build **Phase 1** only.

1. Read `spec/README.md`, `spec/core.md`, then `spec/phases/phase-01.md`.
   Read the reference sections that the phase file lists under "Read first".
   Do not read later phase files.
2. Read the existing code and tests before changing anything.
3. Implement the phase's scope. Follow `spec/core.md` section C2 (global
   rules) exactly. Do not build anything listed under "Not in this phase".
4. Write at least one test per "Done means" ID, with the ID in the test
   function name (`test_p01_d03_...`).
5. Run the check: `powershell -File scripts/check.ps1 -Phase 1`. Fix failures
   and rerun until it passes.
6. Commit with the message `Phase 1: <phase title>`.
7. Report as described in `spec/core.md` section C8, then stop.

If something in the spec is impossible, contradictory or wrong for the pinned
library versions, do not work around it silently: implement the closest
correct thing, and list the deviation in your report.
