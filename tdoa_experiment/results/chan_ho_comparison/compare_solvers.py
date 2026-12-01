"""Compare both algorithms on paired cases from the archived ten-batch run."""

import csv
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from tdoa_experiment.chan_ho import estimate_positions
from tdoa_experiment.model import LAYOUTS, Samples, measure
from tdoa_experiment.solver import estimate_position

OUTPUT = Path(__file__).resolve().parent
SOURCE = OUTPUT.parent / "fresh_batch_clock_sweep_2026-11-20"
KEY = ("layout", "receiver_sd_ns", "clock_sd_ns", "target_m", "denominator")


def records(batch, manifest, baseline):
    with np.load(SOURCE / f"batch_{batch:02d}.npz", allow_pickle=False) as data:
        positions, decoded, nls_errors = (data[name] for name in ("positions_m", "decoded", "errors_m"))
        clock_z, receiver_z = (data[name] for name in ("clock_z", "receiver_z"))
    realizations = manifest["timing_realizations_per_batch"]
    assert clock_z.shape == (realizations, 4)
    assert positions.shape == (manifest["positions_per_batch"], 2)
    for layout_index, (layout, gateways) in enumerate(LAYOUTS.items()):
        np.testing.assert_array_equal(gateways, manifest["layouts_m"][layout])
        eligible = decoded[layout_index].all(axis=1)
        uplinks = int(eligible.sum())
        assert uplinks > 0
        # Rebuild exactly the archived inputs, with a single clock vector
        # repeated for every eligible packet within each realization.
        truth = np.tile(positions[eligible], (realizations, 1))
        samples = Samples(
            truth, np.repeat(clock_z, uplinks, axis=0),
            receiver_z[:, eligible, :].reshape(-1, 4),
        )
        for receiver_index, receiver_ns in enumerate(manifest["receiver_sd_ns"]):
            for clock_index, clock_ns in enumerate(manifest["clock_sd_ns"]):
                measurements = measure(samples, gateways, clock_ns, receiver_ns)
                nls_case = nls_errors[:, layout_index, receiver_index, clock_index, :]
                assert np.isnan(nls_case[:, ~eligible]).all()
                nls = nls_case[:, eligible].ravel()
                chan, fallback = estimate_positions(gateways, measurements.tdoa_s, measurements.covariance_s2)
                chan = np.linalg.norm(chan - truth, axis=1)
                assert not np.isinf(chan).any()

                # Replay an archived nonlinear fit per cell to verify TDoA alignment.
                trial = (batch - 1) * uplinks + uplinks // 2
                fit = estimate_position(gateways, measurements.tdoa_s[trial], measurements.covariance_s2)
                error = np.linalg.norm(fit.position_m - truth[trial]) if fit.valid else np.nan
                np.testing.assert_allclose(error, nls[trial], rtol=1e-8, atol=1e-6, equal_nan=True)

                for threshold in manifest["targets_m"]:
                    nls_hit = nls <= threshold
                    chan_hit = chan <= threshold
                    for denominator, count in (("all_uplinks", len(positions)), ("four_gateway_uplinks", uplinks)):
                        attempts = count * realizations
                        old = baseline[batch, layout, receiver_ns, clock_ns, threshold, denominator]
                        assert int(old["attempts"]) == attempts
                        assert int(old["successes"]) == int(nls_hit.sum())
                        assert int(old["solver_failures"]) == int(np.isnan(nls).sum())
                        yield dict(
                            batch=batch, layout=layout, receiver_sd_ns=receiver_ns, clock_sd_ns=clock_ns,
                            target_m=threshold, denominator=denominator, attempts=attempts,
                            eligible_attempts=uplinks * realizations,
                            nls_successes=int(nls_hit.sum()), chan_ho_successes=int(chan_hit.sum()),
                            nls_only=int((nls_hit & ~chan_hit).sum()), chan_ho_only=int((chan_hit & ~nls_hit).sum()),
                            nls_no_estimate=int(np.isnan(nls).sum()), chan_ho_no_estimate=int(np.isnan(chan).sum()),
                            chan_ho_stage_one_fallbacks=int(fallback.sum()),
                        )


def with_rates(row):
    nls = 100 * row["nls_successes"] / row["attempts"]
    chan = 100 * row["chan_ho_successes"] / row["attempts"]
    return dict(row, nls_success_pct=nls, chan_ho_success_pct=chan, chan_ho_minus_nls_pp=chan - nls)


def write_rows(name, rows):
    with (OUTPUT / name).open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main():
    manifest = json.loads((SOURCE / "manifest.json").read_text())
    with (SOURCE / "batch_rates.csv").open(newline="") as file:
        baseline = {(int(row["batch"]), row["layout"], int(row["receiver_sd_ns"]), int(row["clock_sd_ns"]),
                     int(row["target_m"]), row["denominator"]): row for row in csv.DictReader(file)}
    rows = [
        with_rates(row)
        for batch in range(1, manifest["batches"] + 1)
        for row in records(batch, manifest, baseline)
    ]
    assert len(rows) == len(baseline) == 480
    grouped = defaultdict(list)
    for row in rows:
        grouped[tuple(row[key] for key in KEY)].append(row)
    totals = []
    for key, group in grouped.items():
        assert len(group) == manifest["batches"]
        aggregate = dict(zip(KEY, key, strict=True))
        for column in ("attempts", "eligible_attempts", "nls_successes", "chan_ho_successes",
                       "nls_only", "chan_ho_only", "nls_no_estimate", "chan_ho_no_estimate",
                       "chan_ho_stage_one_fallbacks"):
            aggregate[column] = sum(row[column] for row in group)
        changes = [row["chan_ho_minus_nls_pp"] for row in group]
        totals.append(dict(with_rates(aggregate), min_batch_delta_pp=min(changes), max_batch_delta_pp=max(changes)))

    write_rows("batch_comparison.csv", rows)
    write_rows("pooled_comparison.csv", totals)
    print(f"Matched all {len(rows)} archived baseline rows and replayed 120 nonlinear fits.")
    for row in totals:
        if row["denominator"] == "all_uplinks":
            print(f"{row['layout']:14} RX {row['receiver_sd_ns']:3} clock {row['clock_sd_ns']:3}"
                  f" target {row['target_m']:3}  {row['nls_success_pct']:6.2f}%"
                  f" -> {row['chan_ho_success_pct']:6.2f}% ({row['chan_ho_minus_nls_pp']:+.2f} pp)"
                  f"  fallback {row['chan_ho_stage_one_fallbacks']}/{row['eligible_attempts']}")
    print("Eligible fits:", sum(row["eligible_attempts"] for row in totals
                               if row["target_m"] == 100 and row["denominator"] == "all_uplinks"))


if __name__ == "__main__":
    main()
