"""Four-gateway Chan–Ho solver using the Sun–Ho MATLAB fallback policy."""

import numpy as np
from scipy.constants import c


def estimate_positions(gateways, tdoa_s, covariance_s2):
    """Estimate 2D positions from (n, 3) TDoAs relative to gateway zero.

    Returns (positions in metres, first-stage fallback flags). A singular
    first-stage system gives a NaN position. See Chan and Ho (1994),
    DOI 10.1109/78.301830, and Sun and Ho's TDOALoc.m reference.
    """
    offsets = gateways[1:] - gateways[0]
    range_differences = c * tdoa_s
    design = -2 * np.concatenate(
        (np.broadcast_to(offsets, (len(tdoa_s), 3, 2)), range_differences[..., None]), axis=2
    )
    rhs = range_differences**2 - np.sum(offsets**2, axis=1)

    result = np.full((len(tdoa_s), 2), np.nan)
    used_fallback = np.zeros(len(tdoa_s), dtype=bool)
    indices = np.flatnonzero(np.linalg.matrix_rank(design) == 3)
    if not len(indices):
        return result, used_fallback

    # With exactly four gateways this stage has three equations and three
    # unknowns. Updating its weights leaves the full-rank solution unchanged.
    first = np.linalg.solve(design[indices], rhs[indices, :, None])[..., 0]
    result[indices] = first[:, :2] + gateways[0]
    used_fallback[indices] = True

    estimated_ranges = np.linalg.norm(first[:, None, :2] - offsets, axis=2)
    can_weight = ((first[:, 2] > 0) & (first != 0).all(axis=1)
                  & (estimated_ranges > 0).all(axis=1))
    indices = indices[can_weight]
    first = first[can_weight]
    estimated_ranges = estimated_ranges[can_weight]
    if not len(indices):
        return result, used_fallback

    squared_design = np.array([[1., 0.], [0., 1.], [1., 1.]])
    covariance_shape = covariance_s2 / covariance_s2[0, 0]
    # Whiten the second WLS stage by applying the factors of its precision
    # matrix. The common time-to-range covariance scaling cancels.
    inverse_chol = np.linalg.solve(np.linalg.cholesky(covariance_shape), np.eye(3))
    whitener = inverse_chol @ (design[indices] / (2 * estimated_ranges[:, :, None])
                              / (2 * first[:, None, :]))
    weighted_design = whitener @ squared_design
    weighted_rhs = whitener @ (first**2)[..., None]
    full_rank = np.linalg.matrix_rank(weighted_design) == 2
    orthogonal, triangular = np.linalg.qr(weighted_design[full_rank])
    squares = np.linalg.solve(
        triangular, orthogonal.swapaxes(-2, -1) @ weighted_rhs[full_rank]
    )[..., 0]

    # The published reference falls back to stage one for negative squares
    # or a negative reference range. Also retain stage one for a singular stage two.
    feasible = (squares >= 0).all(axis=1)
    refined_indices = indices[full_rank][feasible]
    signs = np.sign(first[full_rank][feasible, :2])
    result[refined_indices] = gateways[0] + signs * np.sqrt(squares[feasible])
    used_fallback[refined_indices] = False
    return result, used_fallback
