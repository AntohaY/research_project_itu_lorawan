"""Run the matched LoRaFlexSim and persistent-clock TDoA experiment."""

import csv
import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from tdoa_experiment.model import AREA_SIZE_M, LAYOUTS, Samples, measure
from tdoa_experiment.solver import estimate_position

OUT = Path(__file__).resolve().parent
SEED = 2026112001
BATCHES = 10
POSITIONS = 100
REALIZATIONS = 100
CLOCK_NS = (0, 100, 500)
RECEIVER_NS = (10, 100)
TARGETS_M = (100, 500)
RADIO = {"sf": 7, "tx_power_dbm": 14.0, "bandwidth_hz": 125_000.0,
         "frequency_hz": 868_000_000.0, "energy_threshold_dbm": -124.0}
SHAPE = (REALIZATIONS, len(LAYOUTS), len(RECEIVER_NS), len(CLOCK_NS), POSITIONS)


def simulate_receptions(positions, seeds):
    from loraflexsim.launcher.simulator import Simulator

    decoded = np.zeros((len(LAYOUTS), len(positions), 4), dtype=bool)
    with TemporaryDirectory(prefix="loraflexsim-batch-") as directory:
        scenario = Path(directory) / "scenario.json"
        for layout_index, gateways in enumerate(LAYOUTS.values()):
            gateway_config = [{"x": gx, "y": gy} for gx, gy in gateways]
            for index, ((x, y), seed) in enumerate(zip(positions, seeds, strict=True)):
                scenario.write_text(json.dumps({
                    "gateways": gateway_config,
                    "nodes": [{"x": x, "y": y, "sf": RADIO["sf"], "tx_power": RADIO["tx_power_dbm"]}],
                }))
                simulator = Simulator(
                    config_file=str(scenario), seed=int(seed), mobility=False, packets_to_send=1,
                    transmission_mode="Periodic", packet_interval=10.0,
                    energy_detection_dBm=RADIO["energy_threshold_dbm"],
                )
                simulator.run(max_time=15.0)
                event, = simulator.events_log
                node, = simulator.nodes
                assert simulator.tx_attempted == 1 and event["result"] is not None
                assert event["node_id"] == node.id and event["sf"] == RADIO["sf"]
                assert event["frequency_hz"] == RADIO["frequency_hz"]
                assert node.channel.bandwidth == RADIO["bandwidth_hz"]
                assert node.initial_tx_power == RADIO["tx_power_dbm"]
                np.testing.assert_array_equal([node.x, node.y], [x, y])
                np.testing.assert_array_equal([(gw.x, gw.y) for gw in simulator.gateways], gateways)

                # Preserve all successful gateway receptions before server deduplication.
                receptions = simulator.network_server.gateway_rssi_samples
                event_id = event["event_id"]
                heard = [event_id in receptions.get(gw.id, {}) for gw in simulator.gateways]
                assert any(heard) == (event_id in simulator.network_server.received_events)
                decoded[layout_index, index] = heard
    return decoded


def evaluate_realization(args):
    positions, eligible, clock_z, receiver_z = args
    errors = np.full(SHAPE[1:], np.nan)
    for layout_index, gateways in enumerate(LAYOUTS.values()):
        indices = np.flatnonzero(eligible[layout_index])
        truth = positions[indices]
        # Broadcast a single clock-offset draw across every uplink in this realization.
        samples = Samples(truth, np.broadcast_to(clock_z, (len(truth), 4)), receiver_z[indices])
        for receiver_index, receiver_ns in enumerate(RECEIVER_NS):
            for clock_index, clock_ns in enumerate(CLOCK_NS):
                batch = measure(samples, gateways, clock_ns, receiver_ns)
                for index, true_position, tdoa in zip(indices, truth, batch.tdoa_s, strict=True):
                    estimate = estimate_position(gateways, tdoa, batch.covariance_s2)
                    if estimate.valid:
                        errors[layout_index, receiver_index, clock_index, index] = np.linalg.norm(
                            estimate.position_m - true_position
                        )
    return errors


def save_checkpoint(path, **arrays):
    temporary = path.with_suffix(".tmp")
    with temporary.open("wb") as stream:
        np.savez_compressed(stream, **arrays)
    temporary.replace(path)


def read_checkpoint(path, inputs):
    with np.load(path, allow_pickle=False) as saved:
        for name, expected in inputs.items():
            np.testing.assert_array_equal(saved[name], expected)
        decoded, errors = saved["decoded"], saved["errors_m"]
    assert decoded.shape == (len(LAYOUTS), POSITIONS, 4)
    assert decoded.dtype == bool and errors.shape == SHAPE
    return decoded, errors


def summarize(batch, decoded, errors):
    eligible = decoded.all(axis=2)
    for layout_index, layout in enumerate(LAYOUTS):
        four_count = int(eligible[layout_index].sum())
        for receiver_index, receiver_ns in enumerate(RECEIVER_NS):
            for clock_index, clock_ns in enumerate(CLOCK_NS):
                case = errors[:, layout_index, receiver_index, clock_index, :]
                valid = np.isfinite(case)
                assert not valid[:, ~eligible[layout_index]].any()
                for target in TARGETS_M:
                    hits = int(np.count_nonzero(valid & (case <= target)))
                    for population, n in (("all_uplinks", POSITIONS), ("four_gateway_uplinks", four_count)):
                        attempts = REALIZATIONS * n
                        yield {
                            "batch": batch, "layout": layout, "receiver_sd_ns": receiver_ns,
                            "clock_sd_ns": clock_ns, "target_m": target, "denominator": population,
                            "unique_uplinks": n, "four_gateway_uplinks": four_count,
                            "realizations": REALIZATIONS, "attempts": attempts, "successes": hits,
                            "solver_failures": REALIZATIONS * four_count - int(valid.sum()),
                            "success_pct": 100 * hits / attempts if attempts else None,
                        }


def write_csv(name, rows):
    output = OUT / name
    temporary = output.with_suffix(".tmp")
    with temporary.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    temporary.replace(output)


def main():
    import scipy

    manifest = {
        "seed": SEED, "batches": BATCHES, "positions_per_batch": POSITIONS,
        "timing_realizations_per_batch": REALIZATIONS, "clock_sd_ns": CLOCK_NS,
        "receiver_sd_ns": RECEIVER_NS, "targets_m": TARGETS_M, "radio": RADIO,
        "layouts_m": {name: coords.tolist() for name, coords in LAYOUTS.items()},
        "python": sys.version.split()[0], "numpy": np.__version__, "scipy": scipy.__version__,
    }
    manifest_file = OUT / "manifest.json"
    encoded = json.dumps(manifest, indent=2) + "\n"
    if manifest_file.exists():
        assert manifest_file.read_text() == encoded, "Existing checkpoints use a different configuration."
    else:
        manifest_file.write_text(encoded)

    clock_seed, radio_seed, *batch_seeds = np.random.SeedSequence(SEED).spawn(BATCHES + 2)
    clock_z = np.random.default_rng(clock_seed).standard_normal((REALIZATIONS, 4))
    radio_seeds = np.random.default_rng(radio_seed).choice(
        2**32, size=(BATCHES, POSITIONS), replace=False
    )
    batch_rows = []
    reception_rows = []
    with ProcessPoolExecutor(max_workers=10) as pool:
        for batch_index, batch_seed in enumerate(batch_seeds):
            number = batch_index + 1
            position_seed, receiver_seed = batch_seed.spawn(2)
            positions = np.random.default_rng(position_seed).uniform(0, AREA_SIZE_M, (POSITIONS, 2))
            receiver_z = np.random.default_rng(receiver_seed).standard_normal((REALIZATIONS, POSITIONS, 4))
            seeds = radio_seeds[batch_index]
            inputs = dict(positions_m=positions, radio_seeds=seeds, clock_z=clock_z, receiver_z=receiver_z)
            checkpoint = OUT / f"batch_{number:02d}.npz"
            if checkpoint.exists():
                decoded, errors = read_checkpoint(checkpoint, inputs)
                print(f"Batch {number:02d} checkpoint verified.", flush=True)
            else:
                decoded = simulate_receptions(positions, seeds)
                eligible = decoded.all(axis=2)
                print(f"Batch {number:02d} LoRaFlexSim four-gateway receptions: "
                      f"{eligible.sum(axis=1).tolist()}", flush=True)
                # Match noise draws between layouts and timing settings within each batch.
                jobs = ((positions, eligible, offsets, noise)
                        for offsets, noise in zip(clock_z, receiver_z, strict=True))
                errors = np.stack(list(pool.map(evaluate_realization, jobs)))
                assert errors.shape == SHAPE
                save_checkpoint(checkpoint, **inputs, decoded=decoded, errors_m=errors)
                print(f"Batch {number:02d} finished and saved.", flush=True)

            batch_rows.extend(summarize(number, decoded, errors))
            for layout_index, layout in enumerate(LAYOUTS):
                for index, (x, y) in enumerate(positions):
                    gateways = np.flatnonzero(decoded[layout_index, index])
                    reception_rows.append({
                        "batch": number, "layout": layout, "position_id": index + 1,
                        "x_m": x, "y_m": y, "radio_seed": int(seeds[index]),
                        "decoded_gateways": " ".join(map(str, gateways)), "gateway_count": len(gateways),
                    })
            # Publish verified batches incrementally so the full experiment can be resumed.
            write_csv("batch_rates.csv", batch_rows)
            write_csv("receptions.csv", reception_rows)

    assert len(batch_rows) == 480 and len(reception_rows) == 2000
    assert len(list(OUT.glob("batch_??.npz"))) == BATCHES


if __name__ == "__main__":
    main()
