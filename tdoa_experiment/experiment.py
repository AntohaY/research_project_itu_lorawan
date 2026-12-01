"""Reproducible two-phase campaigns with atomic, resumable measurement chunks."""

from contextlib import contextmanager
import csv
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
import fcntl
import hashlib
import json
from pathlib import Path
import platform
import time

import numpy as np
import scipy
from scipy.constants import c

from .model import LAYOUTS, REFERENCE_NODE_M, Samples, generate_samples, measure
from .reporting import TARGETS_M, refinement_grid, sample_size_summaries, spatial_summary, summarize, tested_brackets
from .solver import STARTS_M, SolverConfig, estimate_position


@dataclass(frozen=True)
class ExperimentConfig:
    clock_ns: tuple[float, ...] = (0., 1., 2., 5., 10., 20., 50., 100., 200., 500., 1000.)
    receiver_ns: tuple[float, ...] = (0., 10., 30.)
    exploration_attempts: int = 1000
    final_attempts: int = 10000
    exploration_seed: int = 20261105
    final_seed: int = 20261106
    chunk_size: int = 128
    profile: str = "research"

    def __post_init__(self):
        for name in ("clock_ns", "receiver_ns"):
            values = getattr(self, name)
            if not values or any(not np.isfinite(v) or v < 0 for v in values):
                raise ValueError("Noise grids must be nonempty, finite and nonnegative.")
            object.__setattr__(self, name, tuple(sorted(set(map(float, values)))))
        for name in ("exploration_attempts", "final_attempts", "chunk_size"):
            if not isinstance(getattr(self, name), int) or getattr(self, name) <= 0:
                raise ValueError("Attempt counts and chunk size must be positive integers.")
        if self.exploration_seed == self.final_seed:
            raise ValueError("Exploration and final evaluation require distinct seeds.")


def _jsonable(value):
    return json.loads(json.dumps(value, allow_nan=False))


def _write_json(path: Path, payload):
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2, sort_keys=True, allow_nan=False) + "\n")
    temporary.replace(path)


def _ensure_json(path: Path, payload):
    payload = _jsonable(payload)
    if path.exists():
        if json.loads(path.read_text()) != payload:
            raise ValueError(f"Existing output is incompatible: {path}")
    else:
        _write_json(path, payload)


def _write_npz(path: Path, arrays: dict):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".npz.tmp")
    with temporary.open("wb") as stream:
        np.savez_compressed(stream, **arrays)
    temporary.replace(path)


def _write_csv(path: Path, rows: list[dict]):
    temporary = path.with_suffix(".csv.tmp")
    with temporary.open("w", newline="") as stream:
        if rows:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
    temporary.replace(path)


def _source_hash():
    digest = hashlib.sha256()
    for path in sorted(Path(__file__).parent.glob("*.py")):
        digest.update(path.name.encode())
        digest.update(path.read_bytes())
    return digest.hexdigest()


def _identity(config: ExperimentConfig):
    defaults = ExperimentConfig()
    return _jsonable(dict(schema_version=1, config=asdict(config), solver=asdict(SolverConfig()),
                         starts_m=STARTS_M.tolist(), layouts_m={k: v.tolist() for k, v in LAYOUTS.items()},
                         reference_gateway_index=0, reference_node_m=REFERENCE_NODE_M.tolist(),
                         targets_m=TARGETS_M,
                         speed_of_light_m_s=c, source_sha256=_source_hash(),
                         versions=dict(python=platform.python_version(), numpy=np.__version__, scipy=scipy.__version__),
                         platform=platform.platform(),
                         research_sample_sizes=(config.profile == "research" and
                                                config.exploration_attempts == defaults.exploration_attempts and
                                                config.final_attempts == defaults.final_attempts),
                         assumptions=dict(all_four_receive=True, exact_coordinates=True,
                                          direct_path=True, independent_attempts=True,
                                          calibration="conceptual residual model; not a simulated beacon procedure",
                                          confidence="pointwise two-sided 95% exact binomial intervals")))


@contextmanager
def _output_lock(out: Path):
    # Advisory locks are released by the OS even after an interrupted process.
    with (out / ".run.lock").open("a") as stream:
        try:
            fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise ValueError("Another process is already using this output directory.") from exc
        try:
            yield
        finally:
            fcntl.flock(stream, fcntl.LOCK_UN)


def _phase_samples(directory: Path, count: int, seed: int, grid: tuple[float, ...]) -> Samples:
    directory.mkdir(parents=True, exist_ok=True)
    expected = generate_samples(count, seed)
    arrays = {name: getattr(expected, name) for name in ("positions_m", "clock_z", "receiver_z")}
    digest = hashlib.sha256(b"".join(arrays[key].tobytes() for key in arrays)).hexdigest()
    _ensure_json(directory / "phase.json", dict(seed=seed, attempts=count, clock_ns=grid, samples_sha256=digest))
    path = directory / "samples.npz"
    if path.exists():
        with np.load(path, allow_pickle=False) as stored:
            if any(not np.array_equal(stored[key], value) for key, value in arrays.items()):
                raise ValueError(f"Saved matched samples differ from the recorded seed: {path}")
    else:
        _write_npz(path, arrays)
    return expected


def _evaluate_chunk(samples: Samples, gateways, sigma_b_ns, sigma_r_ns, start):
    batch = measure(samples, gateways, sigma_b_ns, sigma_r_ns)
    fits = [estimate_position(gateways, tdoa, batch.covariance_s2) for tdoa in batch.tdoa_s]
    keys = ("position_m", "valid", "cost_m2", "selected_start", "selected_status", "total_nfev",
            "total_njev", "start_positions_m", "start_valid", "start_status", "start_cost_m2",
            "start_nfev", "start_njev", "start_messages")
    arrays = {key: np.asarray([getattr(fit, key) for fit in fits]) for key in keys}
    delta = arrays["position_m"] - samples.positions_m
    arrays.update(trial_id=np.arange(start, start + len(fits)), true_position_m=samples.positions_m,
                  arrival_times_s=batch.arrival_times_s, tdoa_s=batch.tdoa_s,
                  covariance_s2=batch.covariance_s2, clock_error_s=batch.clock_error_s,
                  receiver_error_s=batch.receiver_error_s, errors_m=np.hypot(delta[:, 0], delta[:, 1]))
    return arrays


def _load_chunk(path: Path, start: int, stop: int):
    with np.load(path, allow_pickle=False) as saved:
        arrays = {key: saved[key] for key in saved.files}
    if not np.array_equal(arrays["trial_id"], np.arange(start, stop)):
        raise ValueError(f"Unexpected attempt indices in checkpoint: {path}")
    if arrays["position_m"].shape != (stop - start, 2) or arrays["tdoa_s"].shape != (stop - start, 3):
        raise ValueError(f"Malformed checkpoint: {path}")
    return arrays


def _run_phase(out, phase, config, grid, count, seed, budget, verbose):
    directory = out / phase
    samples = _phase_samples(directory, count, seed, grid)
    summaries, spatial_rows = [], []
    for layout, gateways in LAYOUTS.items():
        for sigma_r_ns in config.receiver_ns:
            for sigma_b_ns in grid:
                # Round-trip precision keeps distinct noise settings in distinct checkpoints.
                label = f"b{sigma_b_ns:.17g}_r{sigma_r_ns:.17g}"
                case = directory / "cases" / layout / label
                all_errors, all_valid = [], []
                for start in range(0, count, config.chunk_size):
                    stop = min(start + config.chunk_size, count)
                    path = case / f"chunk_{start:08d}.npz"
                    if not path.exists():
                        if budget[0] is not None and budget[0] <= 0:
                            return False, []
                        before = time.monotonic()
                        arrays = _evaluate_chunk(samples.subset(start, stop), gateways, sigma_b_ns, sigma_r_ns, start)
                        _write_npz(path, arrays)
                        if budget[0] is not None:
                            budget[0] -= 1
                        if verbose:
                            print(f"{phase}: {layout} b={sigma_b_ns:.17g} ns r={sigma_r_ns:.17g} ns "
                                  f"attempts {start + 1}-{stop}/{count} ({time.monotonic() - before:.2f}s)", flush=True)
                    arrays = _load_chunk(path, start, stop)
                    all_errors.append(arrays["errors_m"])
                    all_valid.append(arrays["valid"])
                errors, valid = np.concatenate(all_errors), np.concatenate(all_valid)
                identity = dict(phase=phase, profile=config.profile, seed=seed, layout=layout,
                                sigma_b_ns=sigma_b_ns, sigma_r_ns=sigma_r_ns)
                case_summaries = (sample_size_summaries(errors, valid) if phase == "final" else
                                  [summarize(errors, valid)])
                summaries.extend(dict(**identity, **row) for row in case_summaries)
                if phase == "final":
                    spatial_rows.extend(dict(**identity, **row)
                                        for row in spatial_summary(samples.positions_m, errors, valid))
    _write_csv(directory / "summary.csv", summaries)
    full_rows = [row for row in summaries if row["attempts"] == count]
    _write_csv(directory / "tested_brackets.csv", tested_brackets(full_rows))
    if phase == "final":
        _write_csv(directory / "spatial_errors.csv", spatial_rows)
    return True, full_rows


def run_experiment(out: Path, config: ExperimentConfig = ExperimentConfig(), *,
                   max_chunks: int | None = None, verbose: bool = True) -> bool:
    """Run/resume the campaign; return False for an intentional chunk-budget pause.

    Checkpoints are reusable only with identical scientific configuration, source
    and dependency versions. A smoke run is labelled and cannot become a research
    run by appending more attempts to the same directory.
    """
    out = Path(out)
    if max_chunks is not None and max_chunks <= 0:
        raise ValueError("max_chunks must be positive.")
    out.mkdir(parents=True, exist_ok=True)
    with _output_lock(out):
        manifest_path = out / "manifest.json"
        identity = _identity(config)
        if manifest_path.exists():
            if json.loads(manifest_path.read_text())["identity"] != identity:
                raise ValueError("Existing output is incompatible with this configuration, source or environment.")
        else:
            contents = {path.name for path in out.iterdir() if path.name != ".run.lock"}
            if contents == {"manifest.json.tmp"}:
                # Recover only a complete, matching manifest left before atomic publication.
                pending = out / "manifest.json.tmp"
                try:
                    manifest = json.loads(pending.read_text())
                except (json.JSONDecodeError, UnicodeDecodeError) as exc:
                    raise ValueError("Refusing to recover an invalid temporary experiment manifest.") from exc
                if (not isinstance(manifest, dict) or manifest.get("identity") != identity or
                        not isinstance(manifest.get("created_utc"), str) or not manifest["created_utc"]):
                    raise ValueError("Temporary experiment manifest is incompatible with this run.")
                pending.replace(manifest_path)
            elif contents:
                raise ValueError("Refusing to overwrite a nonempty directory without an experiment manifest.")
            else:
                _write_json(manifest_path, dict(identity=identity, created_utc=datetime.now(timezone.utc).isoformat()))
        _write_csv(out / "layout_coordinates.csv", [
            dict(layout=name, gateway_index=index, x_m=float(x), y_m=float(y))
            for name, gateways in LAYOUTS.items() for index, (x, y) in enumerate(gateways)])
        budget = [max_chunks]
        _write_json(out / "state.json", dict(state="running", phase="exploration"))
        complete, exploration = _run_phase(out, "exploration", config, config.clock_ns,
                                            config.exploration_attempts, config.exploration_seed, budget, verbose)
        if not complete:
            _write_json(out / "state.json", dict(state="paused", phase="exploration"))
            return False
        grid = refinement_grid(exploration, config.clock_ns)
        _write_json(out / "state.json", dict(state="running", phase="final", final_clock_ns=grid))
        complete, final = _run_phase(out, "final", config, grid, config.final_attempts,
                                    config.final_seed, budget, verbose)
        if complete:
            conclusions = []
            for layout in LAYOUTS:
                for sigma_r_ns in config.receiver_ns:
                    rows = [row for row in final if row["layout"] == layout and row["sigma_r_ns"] == sigma_r_ns]
                    for target in TARGETS_M:
                        demonstrated = [row["sigma_b_ns"] for row in rows
                                        if row[f"within_{target}m_classification"] == "demonstrated_under_model"]
                        conclusions.append(dict(layout=layout, sigma_r_ns=sigma_r_ns, target_m=target,
                                                demonstrated_tested_sigma_b_ns=demonstrated))
            _write_json(out / "tested_settings.json", dict(
                research_sample_sizes=identity["research_sample_sizes"], settings=conclusions,
                interpretation="Pointwise evidence under the model at tested settings only; no continuous boundary, "
                               "monotonicity, every-location reliability, or physical calibration feasibility claim."))
        # Completion is a commit marker: every required export must exist first.
        _write_json(out / "state.json", dict(state="complete" if complete else "paused", phase="final",
                                            final_clock_ns=grid))
        return complete
