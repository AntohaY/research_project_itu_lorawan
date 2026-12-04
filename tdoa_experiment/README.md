# TDoA localization experiment

This experiment compares covariance-weighted nonlinear least squares and a
four-gateway Chan–Ho implementation for GNSS-free localization. Success means
Euclidean position error **at most 100 m or 500 m**, evaluated separately.
The performance benchmark is **95% success**.

## Main experiment

The study area is a synthetic 1 km × 1 km local Cartesian frame. Gateway
coordinates are exact, antennas have equal heights, and devices are stationary.
Ground truth generates measurements and evaluates errors; it is not supplied
to either estimator.

| Layout | Gateway 0 | Gateway 1 | Gateway 2 | Gateway 3 |
| --- | --- | --- | --- | --- |
| Surrounding | (0, 0) | (1000, 0) | (1000, 1000) | (0, 1000) |
| Western strip | (0, 0) | (0, 1000) | (250, 0) | (250, 1000) |

Coordinates are in metres. Both layouts share positions and standardized
random-error draws.

| Setting | Value |
| --- | --- |
| Sampling | 10 batches × 100 uniformly sampled positions; master seed `2026112001` |
| Timing realizations | 100; each gateway clock vector is fixed across all packets and batches |
| Per-gateway clock-offset SD | 0, 100, 500 ns |
| Per-gateway receiver-error SD | 10, 100 ns; errors vary by packet and realization |
| Radio | SF7, 14 dBm transmit power, 125 kHz bandwidth, 868 MHz |
| Gateway energy-detection threshold | −124 dBm |
| Traffic | One uplink per position and layout, with no competing devices |

LoRaFlexSim supplies gateway-reception masks before server deduplication.
Only uplinks decoded by all four gateways enter the estimators. Arrival times
are generated separately as `t_i = t_tx + distance_i / c + b_i + epsilon_i`,
with independent zero-mean Gaussian clock and receiver errors across gateways.
Subtracting gateway 0 gives three TDoAs with covariance `v M`, where
`v = sigma_b² + sigma_r²` in seconds squared and `M` has diagonal entries 2
and off-diagonal entries 1.

Propagation is direct-path. Calibration is conceptual; beacons, clock drift,
surveying error and waveform timing are not simulated. Timing SDs are
sensitivity inputs, not measured hardware capabilities.

## Estimators and outcomes

- [Nonlinear least squares](solver.py) uses nine starts: all combinations of
  `x, y ∈ {1000/6, 500, 5000/6}` metres. SciPy settings are `method="trf"`,
  `loss="linear"`, `jac="3-point"`, `ftol=xtol=gtol=1e-8`, `x_scale=1000`,
  and `max_nfev=1000` per start. Covariance-shape weighting retains the shared
  reference error. The lowest-cost converged, finite candidate is selected;
  estimates are unbounded and all-start failure produces no estimate.
- [Chan–Ho](chan_ho.py) uses a first-stage position/range solution followed by
  weighted refinement. It retains the first-stage position when refinement
  cannot be used; a rank-deficient first stage produces no estimate.
- **All-uplink success:** successful cases divided by all position–timing cases,
  including reception-ineligible cases and cases with no valid estimate.
- **Four-gateway success:** the same successes divided by reception-eligible
  cases, including cases with no valid estimate. Reception ineligibility is
  recorded separately from solver failure.

There are 100,000 cases per layout and timing setting. Across both layouts and
all six timing settings, 762,000 cases are reception-eligible; both estimators
returned estimates for every eligible case in the saved comparison. These are
repeated position–timing cases, not unique positions or independent trials.
Pooled rates use summed successes divided by summed denominators. Batch ranges
and position-level rates describe variation, not confidence intervals.
Independent-trial exact-binomial intervals are not applied to these pooled rates.

## Data and reproduction

| File | Purpose |
| --- | --- |
| [Main manifest](results/fresh_batch_clock_sweep_2026-11-20/manifest.json) | Settings, layouts and numerical-library versions |
| [Batch runner](results/fresh_batch_clock_sweep_2026-11-20/run_batches.py) | Reception simulation and nonlinear estimation; saves `batch_01.npz` through `batch_10.npz` alongside the script |
| [Reception records](results/fresh_batch_clock_sweep_2026-11-20/receptions.csv) | Per-position, per-layout reception masks |
| [Batch results](results/fresh_batch_clock_sweep_2026-11-20/batch_rates.csv) | Success counts and both denominators |
| [Comparison script](results/chan_ho_comparison/compare_solvers.py) | Reconstructs matched TDoAs, evaluates Chan–Ho and checks selected archived nonlinear fits |
| [Pooled comparison](results/chan_ho_comparison/pooled_comparison.csv) | Per-estimator success counts, missing estimates and fallback counts |

Batch checkpoints contain positions, radio seeds, standardized error draws,
reception masks and nonlinear position errors. [model.py](model.py) reconstructs
the TDoAs. The [repository README](../README.md) gives commands for replaying the
comparison and regenerating figures. The small pilot reception table is retained
for the batch validator's freshness check. Generated figures and older runs are
excluded from version control. Recreating radio receptions additionally requires
the separate LoRaFlexSim installation and its dependencies.

From the project root, setup and validation use:

```bash
python3.12 -m venv tdoa_experiment/.venv
source tdoa_experiment/.venv/bin/activate
python -m pip install -r tdoa_experiment/requirements.txt
python -m unittest discover -s tdoa_experiment/tests -v
```

Tests cover selected noiseless positions, units, shared-reference covariance,
reference handling, solver failures, reporting and checkpoint resumption.

## Independent-attempt timing sweep

The package CLI runs a separate nonlinear-only sweep with new clock and receiver
errors per attempt and assumed four-gateway reception. New runs evaluate **100 m
and 500 m**, using 1,000 exploratory and 10,000 final attempts per setting.
This design uses pointwise 95% exact-binomial intervals. Median and p95 errors
condition on valid estimates; failures remain in success denominators.

```bash
python -m tdoa_experiment --smoke --out tdoa_experiment/results/smoke_100m_500m
python -m tdoa_experiment --out tdoa_experiment/results/research_100m_500m
```

Smoke mode uses 2 exploratory and 4 final attempts per setting. Completed chunks
are resumable with the same configuration, source and environment. Existing
archives retain their original thresholds; changing the targets does not
recompute or relabel historical results.

## Periodic reference calibration extension

The separate [calibration experiment](calibration_experiment.py) compares periodic
offset calibration with initial-only calibration using the existing nonlinear
solver, unchanged. Its [initial configuration](calibration_config.json) is an
**exploratory pilot**: batch 1, five realizations, both layouts, rate-error SDs
0/0.1/1 ppm, intervals 0.1/1/10 s, reference/device timestamp SDs 10 ns, initial
offset SD 1000 ns, a 50 s horizon and seed 2026120301.

From the project root:

```bash
source tdoa_experiment/.venv/bin/activate
python -m pip install -r tdoa_experiment/requirements-plots.txt
export MPLCONFIGDIR=/private/tmp/tdoa-calibration-matplotlib
export XDG_CACHE_HOME=/private/tmp/tdoa-calibration-cache
python -m unittest discover -s tdoa_experiment/tests -v
python -m tdoa_experiment.calibration_experiment \
  --config tdoa_experiment/calibration_config.json \
  --out tdoa_experiment/results/periodic_reference_pilot_corrected_2026-12-03
python -m tdoa_experiment.calibration_experiment --report-only \
  --out tdoa_experiment/results/periodic_reference_pilot_corrected_2026-12-03
```

Every new run requires a fresh output directory outside the source archive;
choose another name when repeating the pilot. Reporting reads completed raw
outputs and does not refit or modify them. `complete.json` certifies raw saving,
not research status; a rendering interruption can be repaired with `--report-only`.
There is no checkpoint/resume system.

The first-order clock model uses `b_i + s_i*t` in seconds, with rates converted
from ppm by multiplying by `1e-6`. It neglects the much smaller product of rate
error and propagation delay. Noisy reference TDoAs at known `(500,500)` m yield
relative offset corrections after subtracting known reference geometry. The
latest update at or before a device transmission supplies its correction;
initial-only always uses time zero. Calibration never uses true offsets or
device ground truth. Differences are computed directly for nanosecond precision.
No additional residual-clock SD is introduced.

Each gateway's rate is fixed within a realization. Positions, reception masks,
standardized offsets and device-noise draws come from the archived batches.
Transmission time is drawn once per position and reused across realizations,
layouts and settings. Rates share standardized draws across settings/layouts;
reference noise has independent streams per layout and event, independent of
device noise. Each clock/reference timeline is shared across batches and packets
within a realization. Both modes share time-zero calibration, and longer
intervals select events from the common 0.1 s grid. Indexed random streams keep
earlier draws unchanged when realization counts or selected settings change.
Initial-only fits are computed once and reused across comparison intervals.

Saved outputs are:

- `config.json`: settings, sample IDs, solver settings and library versions.
- `raw_results.npz`: archived inputs; times; standardized rate/reference draws;
  raw device/reference and corrected TDoAs; correction indices/ages; relative
  clock residuals; estimates, validity, errors; fit count/runtime; timing plot
  phases, ages, RMS and absolute 95th percentiles. Use `allow_pickle=False`.
- `results.csv`: inclusive 100 m/500 m successes, attempts, reception-ineligible
  counts, eligible solver failures and descriptive percentages. Counts are pooled
  before division. Missing percentages indicate empty denominators. The
  `reception_ineligible` column describes the entire selected time window in both
  population rows; conditional attempts exclude those cases.
- `timing_vs_age.png/.pdf` and `success_vs_interval.png/.pdf`: three errors relative
  to gateway 0 and localization success with both thresholds/denominators.

Corrected-TDoA axes are **batch, realization, layout, rate SD, interval, mode,
position, relative gateway**. Error/validity arrays omit the final gateway axis;
estimated positions instead end in x/y. `correction_index` and `age_s` have axes
batch, interval, mode, position, indexing `update_times_s`. Modes are periodic,
initial-only, in that order. `reference_z` has realization, layout, event, gateway
axes. Timing RMS/p95 arrays have layout, rate, interval, mode, phase, relative
gateway axes and exclude device noise; their five phases are 0/.25/.5/.75/just
before 1. Initial-only diagnostic age spans time since its sole calibration over
the 50 s horizon. Solver covariance also includes device noise:
`[(device_sd_ns*1e-9)^2 + (reference_sd_ns*1e-9)^2 + (rate_sd_ppm*1e-6*age_s)^2] * M`.
Position and realization IDs are zero-based archive-array indices; batch IDs
are the archive's one-based numbers 1 through 10.

Whole-interval rows use all sampled transmission times. Final-tenth rows select
periodic phase `[0.9,1)` with the **same mask for both modes**. Eligible solver
failures stay in both denominators; reception-ineligible cases also stay in the
all-uplink denominator. Reused positions, clocks and corrections make these
descriptive results; no independent-trial confidence calculation is applied.

This extension assumes perfect reference reception, exact geometry, direct paths
and constant clock rates. Reference airtime/interference, missed updates,
hardware quantization and practical scheduling remain untested. These results
do not establish field feasibility or revise the report's research conclusions.
The implementation/pilot validation record is in [PROGRESS.md](PROGRESS.md), with
runtime and sample-size notes in the pilot output's `pilot_notes.md`. The full
research experiment must be launched separately after considering that evidence.

Validation on 2026-12-03 passed all 52 tests. The corrected pilot completed 7,740
fits in 302.31 s; saved noisy cases replay exactly and all 288 CSV rows were
independently reconstructed. The nested 20/40-realization check preserves the
first 20 fitted results exactly. Its largest rate change is 5.61 percentage
points (surrounding, periodic, 1 ppm / 10 s, conditional 500 m success:
40.61%→35.00%), exceeding the practical 2 pp check. Propose all ten batches and
20 realizations for broad descriptive sensitivity results with this sampling
variation disclosed; threshold-focused claims require more sampling and a finer
grid. The 304,800-fit full grid would take roughly 3.3 hours by pilot extrapolation,
with uncertain runtime across clock draws and geometry. No full research run was
launched. See the [pilot and stability notes](results/periodic_reference_pilot_corrected_2026-12-03/pilot_notes.md)
for both targets, denominators, run times and the limits of this recommendation.
