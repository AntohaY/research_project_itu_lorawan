"""Conditional error summaries and unconditional attempt success proportions."""

import numpy as np
from scipy.stats import binomtest


# Keep summaries, refinement and exported conclusions on the same distance targets.
TARGETS_M = (100, 500)


def proportion(successes: int, attempts: int) -> dict:
    if not 0 <= successes <= attempts or attempts <= 0:
        raise ValueError("A proportion requires 0 <= successes <= positive attempts.")
    interval = binomtest(successes, attempts).proportion_ci(confidence_level=0.95, method="exact")
    classification = ("demonstrated_under_model" if interval.low >= 0.95 else
                      "below_target" if interval.high < 0.95 else "unresolved")
    return dict(successes=int(successes), rate=successes / attempts,
                ci_low=float(interval.low), ci_high=float(interval.high), classification=classification)


def summarize(errors_m: np.ndarray, valid: np.ndarray) -> dict:
    errors_m, valid = np.asarray(errors_m), np.asarray(valid, dtype=bool)
    if errors_m.ndim != 1 or errors_m.shape != valid.shape or not len(valid):
        raise ValueError("Provide equally sized, nonempty vectors of errors and numerical validity.")
    if np.any(np.isnan(errors_m[valid])) or np.any(errors_m[valid] < 0):
        raise ValueError("Valid estimates require nonnegative errors, without NaNs.")
    values = errors_m[valid]
    summary = dict(attempts=len(valid), valid_estimates=int(valid.sum()), failures=int((~valid).sum()),
                   failure_rate=float((~valid).mean()),
                   median_error_m_valid=float(np.median(values)) if len(values) else None,
                   p95_error_m_valid=float(np.percentile(values, 95)) if len(values) else None)
    # Numerical failures remain in the denominator even though their errors are NaN.
    for threshold in TARGETS_M:
        stats = proportion(int(np.count_nonzero(valid & (errors_m <= threshold))), len(valid))
        summary.update({f"within_{threshold}m_{key}": value for key, value in stats.items()})
    return summary


def sample_size_summaries(errors_m: np.ndarray, valid: np.ndarray) -> list[dict]:
    """Use nested prefixes of the same final draws, never independent resamples."""
    count = len(errors_m)
    prefixes = sorted({n for n in (1000, 5000, 10000) if n <= count} | {count})
    return [summarize(errors_m[:prefix], valid[:prefix]) for prefix in prefixes]


def refinement_grid(rows: list[dict], coarse_grid: tuple[float, ...]) -> tuple[float, ...]:
    grid = set(coarse_grid)
    groups = {}
    for row in rows:
        groups.setdefault((row["layout"], row["sigma_r_ns"]), []).append(row)
    for group in groups.values():
        group = sorted(group, key=lambda row: row["sigma_b_ns"])
        for left, right in zip(group, group[1:]):
            # Detect both directions: no monotonicity assumption is imposed.
            if any((left[f"within_{target}m_rate"] >= .95) !=
                   (right[f"within_{target}m_rate"] >= .95) for target in TARGETS_M):
                grid.add((left["sigma_b_ns"] + right["sigma_b_ns"]) / 2)
    return tuple(sorted(grid))


def spatial_summary(positions_m: np.ndarray, errors_m: np.ndarray, valid: np.ndarray) -> list[dict]:
    # Fixed 100 m cells expose weaker regions without changing the sampling distribution.
    cells = np.clip(np.floor(np.asarray(positions_m) / 100).astype(int), 0, 9)
    rows = []
    for ix, iy in sorted(set(map(tuple, cells))):
        mask = (cells[:, 0] == ix) & (cells[:, 1] == iy)
        rows.append(dict(x_min_m=int(ix * 100), y_min_m=int(iy * 100),
                         x_max_m=int((ix + 1) * 100), y_max_m=int((iy + 1) * 100),
                         **summarize(errors_m[mask], valid[mask])))
    return rows


def tested_brackets(rows: list[dict]) -> list[dict]:
    """Export adjacent tested intervals, including all classification transitions."""
    groups = {}
    for row in rows:
        groups.setdefault((row["layout"], row["sigma_r_ns"]), []).append(row)
    brackets = []
    for (layout, sigma_r), group in sorted(groups.items()):
        group.sort(key=lambda row: row["sigma_b_ns"])
        for left, right in zip(group, group[1:]):
            for threshold in TARGETS_M:
                prefix = f"within_{threshold}m_"
                brackets.append(dict(layout=layout, sigma_r_ns=sigma_r, target_m=threshold,
                                     sigma_b_low_ns=left["sigma_b_ns"], sigma_b_high_ns=right["sigma_b_ns"],
                                     left_rate=left[prefix + "rate"], right_rate=right[prefix + "rate"],
                                     left_classification=left[prefix + "classification"],
                                     right_classification=right[prefix + "classification"],
                                     empirical_crossing=(left[prefix + "rate"] >= .95) !=
                                                        (right[prefix + "rate"] >= .95)))
    return brackets
