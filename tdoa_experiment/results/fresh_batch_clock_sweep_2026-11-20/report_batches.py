"""Verify the raw batch outputs and plot the success rate of every batch."""

import csv
from collections import defaultdict

import numpy as np
from scipy.constants import c

from run_batches import (
    AREA_SIZE_M, BATCHES, CLOCK_NS, LAYOUTS, OUT, POSITIONS, REALIZATIONS, RECEIVER_NS,
    SHAPE, TARGETS_M, Samples, measure, estimate_position,
)

POPULATIONS = ("all_uplinks", "four_gateway_uplinks")
LAYOUT_LABELS = ("Surrounding", "Western strip")


def check_inputs_and_rates():
    with (OUT / "batch_rates.csv").open(newline="") as stream:
        rate_rows = {
            (int(row["batch"]), row["layout"], int(row["receiver_sd_ns"]), int(row["clock_sd_ns"]),
             int(row["target_m"]), row["denominator"]): row
            for row in csv.DictReader(stream)
        }
    with (OUT / "receptions.csv").open(newline="") as stream:
        receptions = {
            (int(row["batch"]), row["layout"], int(row["position_id"])): row
            for row in csv.DictReader(stream)
        }
    assert len(rate_rows) == BATCHES * len(LAYOUTS) * len(RECEIVER_NS) * len(CLOCK_NS) * len(TARGETS_M) * 2
    assert len(receptions) == BATCHES * len(LAYOUTS) * POSITIONS
    with (OUT.parent / "loraflexsim_pilot_2026-11-19_sf7_detection.csv").open(newline="") as stream:
        pilot = list(csv.DictReader(stream))
    positions_seen = {(float(row["x_m"]), float(row["y_m"])) for row in pilot}
    seeds_seen = {int(row["radio_seed"]) for row in pilot}

    first_clock_z = None
    coverage = defaultdict(list)
    for batch_number in range(1, BATCHES + 1):
        with np.load(OUT / f"batch_{batch_number:02d}.npz", allow_pickle=False) as data:
            positions, seeds, decoded = data["positions_m"], data["radio_seeds"], data["decoded"]
            clock_z, receiver_z, errors = data["clock_z"], data["receiver_z"], data["errors_m"]
        assert positions.shape == (POSITIONS, 2) and np.all((positions >= 0) & (positions < AREA_SIZE_M))
        new_positions = set(map(tuple, positions))
        new_seeds = set(seeds.tolist())
        assert len(new_positions) == len(new_seeds) == POSITIONS
        assert positions_seen.isdisjoint(new_positions) and seeds_seen.isdisjoint(new_seeds)
        positions_seen.update(new_positions)
        seeds_seen.update(new_seeds)
        assert decoded.shape == (len(LAYOUTS), POSITIONS, 4) and decoded.dtype == bool
        assert errors.shape == SHAPE and not np.isinf(errors).any() and not (errors < 0).any()
        assert receiver_z.shape == (REALIZATIONS, POSITIONS, 4)
        assert clock_z.shape == (REALIZATIONS, 4) and len(np.unique(clock_z, axis=0)) == REALIZATIONS
        if first_clock_z is None:
            first_clock_z = clock_z.copy()
        np.testing.assert_array_equal(clock_z, first_clock_z)

        for layout_index, (layout, coords) in enumerate(LAYOUTS.items()):
            for index, (point, radio_seed, gateway_mask) in enumerate(zip(
                positions, seeds, decoded[layout_index], strict=True
            )):
                row = receptions[batch_number, layout, index + 1]
                np.testing.assert_array_equal([float(row["x_m"]), float(row["y_m"])], point)
                assert int(row["radio_seed"]) == int(radio_seed)
                assert tuple(map(int, row["decoded_gateways"].split())) == tuple(np.flatnonzero(gateway_mask))
                assert int(row["gateway_count"]) == int(gateway_mask.sum())

            has_four = decoded[layout_index].all(axis=1)
            four_count = int(has_four.sum())
            coverage[layout].append(four_count)
            assert np.isnan(errors[:, layout_index, :, :, ~has_four]).all()
            # Replay one full set of timestamps per layout and batch at the hardest timing setting.
            replay_sample(batch_number, coords, has_four, positions, clock_z, receiver_z, errors[:, layout_index])

            for receiver_index, receiver_ns in enumerate(RECEIVER_NS):
                for clock_index, clock_ns in enumerate(CLOCK_NS):
                    values = errors[:, layout_index, receiver_index, clock_index]
                    failures = REALIZATIONS * four_count - np.isfinite(values).sum()
                    for target in TARGETS_M:
                        successes = np.count_nonzero(values <= target)
                        for denominator, n in zip(POPULATIONS, (POSITIONS, four_count), strict=True):
                            row = rate_rows[batch_number, layout, receiver_ns, clock_ns, target, denominator]
                            assert int(row["unique_uplinks"]) == n
                            assert int(row["four_gateway_uplinks"]) == four_count
                            assert int(row["realizations"]) == REALIZATIONS
                            assert int(row["attempts"]) == REALIZATIONS * n
                            assert int(row["successes"]) == successes
                            assert int(row["solver_failures"]) == failures
                            if n:
                                np.testing.assert_allclose(float(row["success_pct"]), 100 * successes / (REALIZATIONS * n))
                            else:
                                assert row["success_pct"] == ""
    return rate_rows, coverage


def replay_sample(batch_number, gateways, eligible, positions, clock_z, receiver_z, errors):
    indices = np.flatnonzero(eligible)
    if not len(indices):
        return
    realization = batch_number - 1
    offset = clock_z[realization]
    noise = receiver_z[realization, indices]
    samples = Samples(positions[indices], np.broadcast_to(offset, noise.shape), noise)
    clock_ns, receiver_ns = CLOCK_NS[-1], RECEIVER_NS[-1]
    measurements = measure(samples, gateways, clock_ns, receiver_ns)
    exact = np.linalg.norm(positions[indices, None, :] - gateways, axis=2) / c
    arrival = exact + offset[None, :] * clock_ns * 1e-9 + noise * receiver_ns * 1e-9
    np.testing.assert_allclose(measurements.tdoa_s, arrival[:, 1:] - arrival[:, :1], rtol=0, atol=2e-21)

    # Use each archived estimate's own trial index when validating replay.
    for local_index in (0, len(indices) - 1):
        trial = indices[local_index]
        fit = estimate_position(gateways, measurements.tdoa_s[local_index], measurements.covariance_s2)
        expected = np.linalg.norm(fit.position_m - positions[trial]) if fit.valid else np.nan
        np.testing.assert_allclose(errors[realization, -1, -1, trial], expected, equal_nan=True)


def plot_rates(rates, denominator, title):
    import matplotlib.pyplot as plt
    from matplotlib.ticker import PercentFormatter

    colors = ("#006759", "#a44321")
    fig, axes = plt.subplots(3, 2, figsize=(10.6, 8.2), sharex=True, sharey=True)
    batch_ids = np.arange(1, BATCHES + 1)
    for row_index, clock_ns in enumerate(CLOCK_NS):
        for col_index, target in enumerate(TARGETS_M):
            ax = axes[row_index, col_index]
            for layout_index, layout in enumerate(LAYOUTS):
                for receiver_index, receiver_ns in enumerate(RECEIVER_NS):
                    values = [
                        rates[batch, layout, receiver_ns, clock_ns, target, denominator]["success_pct"]
                        for batch in batch_ids
                    ]
                    ax.plot(batch_ids, [float(value) if value else np.nan for value in values],
                            color=colors[layout_index], linestyle=("-", "--")[receiver_index],
                            marker=("o", "s")[receiver_index], markersize=4.2,
                            markerfacecolor=(colors[layout_index], "white")[receiver_index],
                            linewidth=1.5, label=f"{LAYOUT_LABELS[layout_index]} · {receiver_ns} ns receiver")
            ax.set_title(f"{clock_ns} ns clock SD · within {target} m", loc="left", fontsize=11, weight="bold")
            ax.set(xlim=(0.7, 10.3), ylim=(-3, 105), xticks=batch_ids, yticks=(0, 25, 50, 75, 100))
            ax.yaxis.set_major_formatter(PercentFormatter())
            ax.grid(axis="y", alpha=0.22)
            ax.set_axisbelow(True)
            ax.spines[["right", "top"]].set_visible(False)
    fig.suptitle(title, x=0.075, y=0.981, ha="left", fontsize=19, weight="bold")
    fig.text(0.075, 0.935, "Each point averages 100 timing realizations for one batch of 100 positions",
             fontsize=10.5, color="#475569")
    fig.supylabel("Localization success", x=0.018, fontsize=11)
    fig.supxlabel("LoRaFlexSim batch", y=0.088, fontsize=11)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", bbox_to_anchor=(0.5, 0.013), ncol=2, frameon=False)
    fig.tight_layout(rect=(0.043, 0.107, 0.985, 0.917), h_pad=1.4)
    for suffix in ("png", "pdf"):
        fig.savefig(OUT / f"batch_rates_{denominator}.{suffix}", dpi=180, facecolor="white")
    plt.close(fig)


def main():
    rates, coverage = check_inputs_and_rates()
    print("Verified 1,000 fresh matched positions, 2,000 reception records and 480 batch rates.")
    print("Four-gateway receptions by batch:", dict(coverage))
    for layout in LAYOUTS:
        for receiver in RECEIVER_NS:
            for clock in CLOCK_NS:
                summaries = []
                for denominator in POPULATIONS:
                    for target in TARGETS_M:
                        levels = np.array([float(rates[b, layout, receiver, clock, target, denominator]["success_pct"])
                                           for b in range(1, BATCHES + 1)])
                        summaries.append(f"{levels.mean():.1f} [{levels.min():.1f}–{levels.max():.1f}]")
                print(f"{layout:14} receiver={receiver:3} clock={clock:3} | " + " | ".join(summaries))
    plot_rates(rates, "all_uplinks", "Localization success across all uplinks")
    plot_rates(rates, "four_gateway_uplinks", "Localization success among four-gateway uplinks")


if __name__ == "__main__":
    main()
