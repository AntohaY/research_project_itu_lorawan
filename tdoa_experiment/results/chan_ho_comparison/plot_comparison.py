"""Plot the paired solver comparison by batch and by device position."""

import csv
import json
from itertools import product

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle
from matplotlib.ticker import PercentFormatter

from compare_solvers import OUTPUT, SOURCE
from tdoa_experiment.chan_ho import estimate_positions
from tdoa_experiment.model import LAYOUTS, Samples, measure

LAYOUT_LABELS = {"surrounding": "Surrounding", "western_strip": "Western strip"}
METHODS = (
    ("nls", "Nonlinear least squares", "#075a83"),
    ("chan_ho", "Chan–Ho", "#9f4620"),
)
MAP_CLOCK_NS = 100
MAP_RECEIVER_NS = 10


def save_figure(fig, name):
    for suffix in ("png", "pdf"):
        fig.savefig(OUTPUT / f"{name}.{suffix}", dpi=180, facecolor="white")
    plt.close(fig)


def batch_figure(rows, manifest, denominator, title, file_stem):
    clock_values = manifest["clock_sd_ns"]
    thresholds = manifest["targets_m"]
    receiver_values = manifest["receiver_sd_ns"]
    batch_ids = range(1, manifest["batches"] + 1)
    fig, axes = plt.subplots(4, 3, figsize=(12.1, 9), sharex=True, sharey=True)
    for row_index, (layout, target) in enumerate(product(LAYOUTS, thresholds)):
        for col_index, clock in enumerate(clock_values):
            ax = axes[row_index, col_index]
            if row_index == 0:
                ax.set_title(f"{clock} ns clock offset SD", weight="bold", fontsize=11, pad=10)
            if col_index == 0:
                ax.set_ylabel(f"{LAYOUT_LABELS[layout]}\nWithin {target} m", labelpad=10)
            for method, _, color in METHODS:
                for receiver, style, marker in zip(receiver_values, ("-", "--"), ("o", "s"), strict=True):
                    rates = []
                    for batch in batch_ids:
                        entry = rows[batch, layout, clock, receiver, target, denominator]
                        rate = float(entry[f"{method}_success_pct"])
                        # Plot the stored values only after checking their denominators.
                        np.testing.assert_allclose(rate, 100 * int(entry[f"{method}_successes"]) / int(entry["attempts"]))
                        rates.append(rate)
                    ax.plot(batch_ids, rates, color=color, linestyle=style, marker=marker, markersize=3.2,
                            linewidth=1.45, markerfacecolor="white" if style == "--" else color)
            ax.set(xticks=list(batch_ids), xlim=(0.7, 10.3), ylim=(-4, 104), yticks=(0, 25, 50, 75, 100))
            ax.yaxis.set_major_formatter(PercentFormatter(100, decimals=0))
            ax.grid(axis="y", color="#e1e6eb", linewidth=0.75)
            ax.set_axisbelow(True)
            ax.spines[["top", "right"]].set_visible(False)
    method_legend = [
        Line2D([], [], color=color, lw=2, label=label)
        for _, label, color in METHODS
    ]
    receiver_legend = [
        Line2D([], [], color="#414b57", linestyle=style, marker=marker, lw=1.45, markersize=4,
               markerfacecolor="white" if style == "--" else "#414b57", label=f"{value} ns receiver noise SD")
        for value, style, marker in zip(receiver_values, ("-", "--"), ("o", "s"), strict=True)
    ]
    fig.text(0.084, 0.968, title, size=18, weight="bold", va="top")
    fig.text(0.084, 0.925, "Each point averages 100 timing realizations on the same 100 positions in one batch.",
             size=10.2, color="#475569", va="top")
    fig.supxlabel("LoRaFlexSim batch", y=0.082, size=10.5)
    fig.legend(handles=method_legend + receiver_legend, loc="lower center", ncol=4, frameon=False,
               bbox_to_anchor=(0.5, 0.019), fontsize=9.4)
    fig.tight_layout(rect=(0.018, 0.105, 0.993, 0.898), h_pad=1.2, w_pad=1.1)
    save_figure(fig, file_stem)


def position_rates(manifest, rows):
    clock_index = manifest["clock_sd_ns"].index(MAP_CLOCK_NS)
    receiver_index = manifest["receiver_sd_ns"].index(MAP_RECEIVER_NS)
    realizations = manifest["timing_realizations_per_batch"]
    layout_data = {layout: [] for layout in LAYOUTS}
    for batch in range(1, manifest["batches"] + 1):
        with np.load(SOURCE / f"batch_{batch:02d}.npz", allow_pickle=False) as archive:
            positions, decoded, all_errors, clock_z, receiver_z = (
                archive[name] for name in ("positions_m", "decoded", "errors_m", "clock_z", "receiver_z")
            )
        for index, (layout, gateways) in enumerate(LAYOUTS.items()):
            eligible = decoded[index].all(axis=1)
            count = int(eligible.sum())
            truth = np.tile(positions[eligible], (realizations, 1))
            # Preserve the ordering of the saved batch's realizations and eligible positions.
            samples = Samples(truth, np.repeat(clock_z, count, axis=0), receiver_z[:, eligible].reshape(-1, 4))
            timing = measure(samples, gateways, MAP_CLOCK_NS, MAP_RECEIVER_NS)
            chan, _ = estimate_positions(gateways, timing.tdoa_s, timing.covariance_s2)
            chan_errors = np.linalg.norm(chan - truth, axis=1).reshape(realizations, count)
            nls_errors = all_errors[:, index, receiver_index, clock_index, :][:, eligible]
            differences = []
            for target in manifest["targets_m"]:
                nls_hits = (nls_errors <= target).sum(axis=0)
                chan_hits = (chan_errors <= target).sum(axis=0)
                archived = rows[batch, layout, MAP_CLOCK_NS, MAP_RECEIVER_NS, target, "four_gateway_uplinks"]
                assert int(archived["nls_successes"]) == nls_hits.sum()
                assert int(archived["chan_ho_successes"]) == chan_hits.sum()
                differences.append(100 * (nls_hits - chan_hits) / realizations)
            layout_data[layout].append((positions, eligible, np.stack(differences, axis=-1)))
    return layout_data


def position_figure(layout_data, thresholds):
    fig, axes = plt.subplots(2, 2, figsize=(10.4, 8.65), sharex=True, sharey=True)
    fig.subplots_adjust(left=0.092, right=0.845, bottom=0.15, top=0.86, wspace=0.12, hspace=0.26)
    norm = plt.Normalize(-100, 100)
    palette = plt.get_cmap("coolwarm_r")
    for row_index, (layout, gateways) in enumerate(LAYOUTS.items()):
        chunks = layout_data[layout]
        positions = np.vstack([chunk[0] for chunk in chunks])
        eligible = np.concatenate([chunk[1] for chunk in chunks])
        gaps = np.vstack([chunk[2] for chunk in chunks])
        assert len(np.unique(positions, axis=0)) == 1000 and len(gaps) == eligible.sum()
        for col_index, target in enumerate(thresholds):
            ax = axes[row_index, col_index]
            if row_index == 0:
                ax.set_title(f"Within {target} m", weight="bold", fontsize=11, pad=8)
            points = positions[eligible]
            values = gaps[:, col_index]
            # Draw larger gaps last so they remain legible when sampled positions overlap.
            order = np.argsort(np.abs(values))
            ax.scatter(*positions[~eligible].T, marker="x", s=9, c="#9aa1aa", linewidths=0.6, alpha=0.66)
            ax.scatter(*points[order].T, c=values[order], cmap=palette, norm=norm,
                       s=12, edgecolors="#44515e", linewidths=0.18, zorder=3)
            ax.scatter(*gateways.T, c="#101827", marker="D", s=42, edgecolors="white", linewidths=0.6, zorder=4)
            ax.add_patch(Rectangle((0, 0), 1000, 1000, facecolor="none", edgecolor="#b2bbc4", lw=0.75))
            ax.set(xlim=(-45, 1045), ylim=(-45, 1045), aspect="equal",
                   xticks=(0, 250, 500, 750, 1000), yticks=(0, 250, 500, 750, 1000))
            ax.grid(color="#e8edf0", linewidth=0.6)
            ax.set_axisbelow(True)
            ax.spines[["right", "top"]].set_visible(False)
            if col_index == 0:
                ax.set_ylabel(f"{LAYOUT_LABELS[layout]}\nNorth (m)")
            if row_index == 1:
                ax.set_xlabel("East (m)")
            print(f"{layout}, {target} m, {eligible.sum()} eligible positions: "
                  f"least squares higher = {(values > 0).sum()}, Chan–Ho higher = {(values < 0).sum()}, "
                  f"equal = {(values == 0).sum()}")
    fig.text(0.092, 0.964, "Where solver choice changes localization success", size=17, weight="bold", va="top")
    fig.text(0.092, 0.921, "Matched device positions · 100 ns clock offset SD · 10 ns receiver noise SD",
             size=10, color="#475569", va="top")
    bar = fig.colorbar(plt.cm.ScalarMappable(norm=norm, cmap=palette),
                       cax=fig.add_axes((0.86, 0.285, 0.017, 0.43)), ticks=(-100, -50, 0, 50, 100))
    bar.set_label("Least squares minus Chan–Ho (percentage points)", labelpad=9)
    bar.outline.set_edgecolor("#a1aab3")
    fig.legend(handles=[
        Line2D([], [], marker="D", linestyle="none", color="#101827", label="Gateway"),
        Line2D([], [], marker="x", linestyle="none", color="#8c949e", label="Fewer than four gateways received the uplink"),
    ], loc="lower center", ncol=2, bbox_to_anchor=(0.5, 0.039), frameon=False, fontsize=9.6)
    save_figure(fig, "solver_comparison_by_position")


def main():
    manifest = json.loads((SOURCE / "manifest.json").read_text())
    with (OUTPUT / "batch_comparison.csv").open(newline="") as file:
        rows = {
            (int(r["batch"]), r["layout"], int(r["clock_sd_ns"]), int(r["receiver_sd_ns"]),
             int(r["target_m"]), r["denominator"]): r
            for r in csv.DictReader(file)
        }
    assert len(rows) == 480
    batch_figure(rows, manifest, "all_uplinks", "TDoA solver comparison across all uplinks",
                 "solver_comparison_by_batch")
    batch_figure(rows, manifest, "four_gateway_uplinks", "TDoA solver comparison among four-gateway uplinks",
                 "solver_comparison_four_gateway")
    position_figure(position_rates(manifest, rows), manifest["targets_m"])


if __name__ == "__main__":
    main()
