# Periodic reference calibration implementation

Plan: `docs/superpowers/plans/2026-12-03-periodic-reference-calibration.md`.
Specification: `docs/superpowers/specs/2026-12-03-periodic-reference-calibration-design.md`.
Implementation requested on 2026-12-03; the planning-only status in those saved
documents predates this request.

Final status: Tasks 1–4 complete. All 52 tests pass; the corrected pilot and four
narrowed stability runs are saved. The full research run was not launched.

## Execution record

- Working in the existing checkout. Git remains read-only, including no branch,
  worktree, staging or commit operations, as explicitly required by the user.
- Preserve existing archives, code and comments. New outputs use fresh sibling
  directories outside `fresh_batch_clock_sweep_2026-11-20`.
- Pre-flight: Task 1 produces observation-based offsets consumed by Task 2;
  Task 2 produces replayable paired arrays and a completion marker consumed by
  Task 3; Task 4 validates both. No conflicting interfaces found.
- Task 1: pending — clock model and scientific tests.
- Task 2: pending — deterministic matched runner and saved outputs.
- Task 3: pending — descriptive table and figures.
- Task 4: pending — full tests, pilot, nested stability check and documentation.
- Environment inspection: existing Python 3.12 virtual environment has NumPy
  and SciPy; Matplotlib from the existing plotting requirements is absent.
- Task 1: complete — five scientific tests failed on the missing module, then
  passed after implementation (activated focused unittest run, 5/5).
- Task 2: complete — six runner tests failed on missing behavior, then passed.
  A test fixture initially passed mismatched configuration/data; corrected the
  fixture to use the same selected rate as its generated observations.
- Pairing detail: reference noise has independent streams per layout and is
  shared across batches at the same clock-realization/event, matching a single
  gateway timeline. Rates, archived offsets and device noise are shared between
  layouts. Stream indices retain their meaning when subsets/counts change.
- Installed the already-declared plotting requirements in the existing venv.
  The first attempt failed because sandbox DNS was unavailable; the approved
  network-enabled installation succeeded. No dependency declarations changed.
- Task 3: complete — reporting tests failed on absent functions before their
  implementation. Focused suite now passes 16/16, including CSV counts, both
  thresholds/denominators, empty windows, raw completion and PNG/PDF regeneration.
  An empty conditional population exposed invalid logarithmic plot limits;
  explicit positive interval limits fix that case. Empty diagnostic phases also
  have a RED→GREEN regression test and remain missing rather than invented data.
- Raw completion marks successful raw saving, before regenerable reports, as
  specified. `complete.json` does not certify report rendering or research status.
- First full-suite run overlapped the reporting fixes; its result is provisional
  and will be superseded by a fresh final run.
- Whole implementation review: independent read-only reviewer found three
  important floating-point boundary errors and one interval-validation issue.
  Added regressions and observed failure for decimal updates/nextafter neighbors,
  inclusive final-tenth cutoffs, and the final diagnostic cycle at multiple
  horizons. All are now fixed using integer ticks and canonical decimal cutoffs.
- Final: regraded interval validation as important because it violates the common
  grid invariant and fails after output creation; its existing invalid-config
  test was extended and failed before the minimum-stride fix.
- The first pilot was already running under pre-review code. It is preserved in
  `results/periodic_reference_pilot_2026-12-03` but superseded by a fresh run in
  `results/periodic_reference_pilot_corrected_2026-12-03`; do not use the former's
  boundary-sensitive diagnostic arrays. No existing results were deleted.
- The review deferred runtime/stability judgment while runs were pending. These
  remain Task 4 deliverables; they are not waived.
- Final: fixed decimal-grid update selection, missing final diagnostic cycle,
  inclusive final-tenth cutoff, and invalid zero-tick interval — regressions
  observed RED→GREEN; complete suite 52/52 in 2.853 s. The diagnostic assertion
  tolerance was widened from 1e-22 to 1e-21 seconds to allow a one-ULP reduction
  difference, still far below any timing precision at issue.
- Added whitelist entries for the three new source/config/progress files to the
  existing `.gitignore`, preserving its comments. Otherwise those deliverables
  would be invisible in the normal working-tree change list. No Git operation
  changed the branch, index or commits.
- Task 4 pilot: corrected run completed 7,740 fits in 302.31 s (5.04 min).
  Reconstructed one noisy case per layout from raw primitive inputs, replayed
  both fits exactly, and independently reconstructed all 288 CSV rows. Initial-
  only observations and fits remain identical across comparison intervals.
- Stability selection: periodic whole-window conditional 100 m success is
  closest to 95% at 0 ppm / 0.1 s in both layouts (ties prefer lower rate, then
  shorter interval): surrounding 100%, western strip 96.19%. No surrounding-grid
  setting locates a 95% crossing. Added the 1 ppm / 10 s stress case in both
  layouts. Four narrowed config copies retain batch 1, the seed and common
  horizon, and separately execute 20/40 realizations for each setting.
- The report-only CLI regenerated the pilot with raw SHA-256 unchanged
  (`0af45aee4c9ee3b0d83467879d1ac827bba4fc161eecb597e6490e403caa056e`).
  Inspected both PDF figures through Poppler rendering. Visual checks led to
  linear y ticks for zero-rate timing panels and enough figure width/legend
  columns for single-rate stability reports; regenerated the completed reports
  without refitting or changing raw bytes. These are presentation-only fixes.
- The 0 ppm / 0.1 s nested check completed: conditional 100 m success is 100%
  in surrounding at both sizes and 95.79%→95.63% in western strip. Corresponding
  500 m rates are 100%. Stress checks remain pending at this point in the log.
- The 20-realization stress check completed 5,160 fits in 806.69 s. Periodic
  conditional 500 m success is 40.61% (surrounding) and 14.84% (western strip).
  Solver failures are present and retained: periodic 7/198 and initial-only
  252/436 for the two layouts. The 40-realization stress check remains pending.
- Visual verification of single-interval reports led to distinct circle/square
  markers for periodic/initial-only whole-window results, with x/+ markers for
  their final-tenth windows. This identifies modes even when no line segment can
  be drawn. Regenerated reports keep raw inputs/results unchanged.
- Task 4: complete — 40-realization stress check finished 10,320 fits in
  1,858.38 s (30.97 min). Independently executed 20/40 runs have identical first
  20 paired inputs, fitted positions, errors and validity, including failures,
  for both selected settings and layouts. Both figures in the final report were
  regenerated without changing raw bytes and inspected through PDF rendering.
- Maximum 20→40 change: 5.61 pp, surrounding periodic conditional 500 m success
  at 1 ppm / 10 s (40.61%→35.00%). This exceeds 2 pp, so the proposed all-ten-batch,
  20-realization research run is limited to broad descriptive sensitivity claims;
  an exact 95% crossing or percentages stable to 2 pp are not established. More
  sampling/finer settings would be needed for threshold-focused claims.
- Proposed full-grid workload is 304,800 fits; pilot scaling gives roughly
  3.3 hours, with runtime uncertainty across draws, geometry and CPU contention.
  No full-grid research experiment was run automatically.
- `pilot_notes.md` in the corrected pilot directory records every stability
  comparison at both targets/denominators and all measured runtimes. Source
  README documents actual setup/run/report-only commands and model assumptions.
- Final code verification: activated `python -m unittest discover -s
  tdoa_experiment/tests -v` passed 52/52 in 2.963 s after the presentation fixes;
  `git diff --check` was clean. All independent review findings were fixed, with
  scientific boundary regressions observed RED→GREEN. No deferred findings.
