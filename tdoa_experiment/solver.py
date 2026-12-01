"""A fixed, unbounded multistart baseline with covariance-aware residuals."""

from dataclasses import asdict, dataclass
from itertools import product

import numpy as np
from scipy.constants import c
from scipy.linalg import solve_triangular
from scipy.optimize import least_squares

from .model import difference_matrix

STARTS_M = np.array(list(product((1000 / 6, 500., 5000 / 6), repeat=2)))


@dataclass(frozen=True)
class SolverConfig:
    method: str = "trf"
    loss: str = "linear"
    jac: str = "3-point"
    ftol: float = 1e-8
    xtol: float = 1e-8
    gtol: float = 1e-8
    x_scale: float = 1000.
    max_nfev: int = 1000


@dataclass(frozen=True)
class Estimate:
    position_m: np.ndarray
    valid: bool
    cost_m2: float
    selected_start: int
    selected_status: int
    total_nfev: int
    total_njev: int
    start_positions_m: np.ndarray
    start_valid: np.ndarray
    start_status: np.ndarray
    start_cost_m2: np.ndarray
    start_nfev: np.ndarray
    start_njev: np.ndarray
    start_messages: np.ndarray


def estimate_position(gateways: np.ndarray, tdoa_s: np.ndarray, covariance_s2: np.ndarray,
                      *, reference: int = 0, config: SolverConfig = SolverConfig()) -> Estimate:
    """Estimate from measurements alone; nonreference rows retain gateway order.

    A common covariance scale is omitted so stopping tolerances have the same
    meaning throughout the sweep. For the specified model the shape is exactly M.
    The all-zero covariance uses that shape as the noiseless numerical limit.
    """
    gateways = np.asarray(gateways, dtype=float)
    tdoa_s = np.asarray(tdoa_s, dtype=float)
    covariance_s2 = np.asarray(covariance_s2, dtype=float)
    if gateways.shape != (4, 2) or not np.all(np.isfinite(gateways)):
        raise ValueError("The baseline requires four finite 2D gateways.")
    if tdoa_s.shape != (3,) or not np.all(np.isfinite(tdoa_s)):
        raise ValueError("Provide three finite TDoAs in seconds.")
    differences = difference_matrix(4, reference)
    if (covariance_s2.shape != (3, 3) or not np.all(np.isfinite(covariance_s2)) or
            not np.allclose(covariance_s2, covariance_s2.T, rtol=1e-12, atol=0)):
        raise ValueError("Provide a finite, symmetric 3 by 3 timestamp covariance in seconds squared.")
    if np.all(covariance_s2 == 0):
        shape = differences @ differences.T
    else:
        scale = np.mean(np.diag(covariance_s2)) / 2
        if scale <= 0:
            raise ValueError("Nonzero covariance must be positive definite.")
        shape = covariance_s2 / scale
    try:
        chol = np.linalg.cholesky(shape)
    except np.linalg.LinAlgError as exc:
        raise ValueError("Nonzero covariance must be positive definite.") from exc
    # A fixed 3 by 3 transform avoids a triangular solve in every residual call.
    whitener = solve_triangular(chol, np.eye(3), lower=True, check_finite=False)
    others = [i for i in range(4) if i != reference]
    measured_m = c * tdoa_s

    def residual(position):
        delta = gateways - position
        distances = np.hypot(delta[:, 0], delta[:, 1])
        return whitener @ (distances[others] - distances[reference] - measured_m)

    positions, valid, statuses, costs, nfev, njev, messages = [], [], [], [], [], [], []
    for start in STARTS_M:
        try:
            fit = least_squares(residual, x0=start, **asdict(config))
            accepted = bool(fit.success and np.all(np.isfinite(fit.x)) and
                            np.all(np.isfinite(fit.fun)) and np.isfinite(fit.cost))
            positions.append(fit.x)
            valid.append(accepted)
            statuses.append(fit.status)
            costs.append(fit.cost)
            nfev.append(fit.nfev)
            njev.append(fit.njev or 0)
            messages.append(str(fit.message))
        except (ValueError, FloatingPointError, np.linalg.LinAlgError) as exc:
            # Numerical failure of one start must not discard the other starts.
            positions.append(np.full(2, np.nan))
            valid.append(False)
            statuses.append(-99)
            costs.append(np.nan)
            nfev.append(0)
            njev.append(0)
            messages.append(f"{type(exc).__name__}: {exc}")
    valid = np.array(valid, dtype=bool)
    costs = np.array(costs)
    candidates = np.flatnonzero(valid)
    # argmin returns the first exact tie, preserving fixed start order.
    selected = int(candidates[np.argmin(costs[candidates])]) if len(candidates) else -1
    return Estimate(np.array(positions[selected]) if selected >= 0 else np.full(2, np.nan),
                    selected >= 0, float(costs[selected]) if selected >= 0 else np.nan,
                    selected, int(statuses[selected]) if selected >= 0 else 0,
                    int(sum(nfev)), int(sum(njev)), np.array(positions), valid,
                    np.array(statuses), costs, np.array(nfev), np.array(njev), np.array(messages))
