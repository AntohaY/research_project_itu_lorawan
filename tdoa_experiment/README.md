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
