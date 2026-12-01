# GNSS-free LoRaWAN localization

Code and archived simulation data for an ITU research project comparing gateway
placement and two TDoA position estimators at **100 m and 500 m** error thresholds.
The experiment settings, assumptions and output definitions are described in the
[experiment README](tdoa_experiment/README.md).

## Setup

Commands run from the repository root, which contains `tdoa_experiment/`.
The numerical code uses Python 3.12; the independent-attempt runner requires
macOS or Linux for its file-locking implementation.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r tdoa_experiment/requirements.txt
python -m unittest discover -s tdoa_experiment/tests -v
```

## Reproduce the archived estimator comparison

The saved checkpoints contain the positions, reception masks and timing-error
draws needed to reconstruct the inputs. This command evaluates Chan–Ho, checks
selected nonlinear replays and regenerates the comparison CSVs:

```bash
PYTHONPATH=. python tdoa_experiment/results/chan_ho_comparison/compare_solvers.py
```

The comparison uses archived nonlinear results; it does not rerun every
nonlinear fit. Both distance thresholds use the same estimated positions.

Optional plotting dependencies and figure generation:

```bash
python -m pip install -r tdoa_experiment/requirements-plots.txt
PYTHONPATH=. python tdoa_experiment/results/chan_ho_comparison/plot_comparison.py
PYTHONPATH=. python tdoa_experiment/results/fresh_batch_clock_sweep_2026-11-20/report_batches.py
```

Recreating radio receptions requires the separate LoRaFlexSim installation used
by the [batch runner](tdoa_experiment/results/fresh_batch_clock_sweep_2026-11-20/run_batches.py).
LoRaFlexSim is not bundled here; analysis of the archived receptions does not
require it. The [manifest](tdoa_experiment/results/fresh_batch_clock_sweep_2026-11-20/manifest.json)
records the saved experiment's settings and numerical-library versions.
