"""Generate gateway timestamps before differencing, preserving shared errors."""

from dataclasses import dataclass

import numpy as np
from scipy.constants import c

AREA_SIZE_M = 1000.0
REFERENCE_NODE_M = np.array([500., 500.])
LAYOUTS = {
    "surrounding": np.array([[0., 0.], [1000., 0.], [1000., 1000.], [0., 1000.]]),
    "western_strip": np.array([[0., 0.], [0., 1000.], [250., 0.], [250., 1000.]]),
}


@dataclass(frozen=True)
class Samples:
    positions_m: np.ndarray
    clock_z: np.ndarray
    receiver_z: np.ndarray

    def subset(self, start, stop):
        return Samples(self.positions_m[start:stop], self.clock_z[start:stop], self.receiver_z[start:stop])


@dataclass(frozen=True)
class Measurements:
    arrival_times_s: np.ndarray
    tdoa_s: np.ndarray
    covariance_s2: np.ndarray
    clock_error_s: np.ndarray
    receiver_error_s: np.ndarray


def generate_samples(count: int, seed: int) -> Samples:
    if count <= 0:
        raise ValueError("The sample count must be positive.")
    streams = [np.random.default_rng(child) for child in np.random.SeedSequence(seed).spawn(3)]
    # Generate once per phase, then reuse for every layout and noise setting.
    return Samples(streams[0].uniform(0., AREA_SIZE_M, (count, 2)),
                   streams[1].standard_normal((count, 4)),
                   streams[2].standard_normal((count, 4)))


def difference_matrix(count: int, reference: int = 0) -> np.ndarray:
    if count < 3 or not 0 <= reference < count:
        raise ValueError("At least three gateways and a valid reference index are required.")
    indices = [i for i in range(count) if i != reference]
    matrix = np.eye(count)[indices]
    matrix[:, reference] = -1.
    return matrix


def measure(samples: Samples, gateways: np.ndarray, sigma_b_ns: float,
            sigma_r_ns: float, *, transmit_time_s: float = 0., reference: int = 0) -> Measurements:
    sigmas = np.asarray([sigma_b_ns, sigma_r_ns], dtype=float)
    if not np.all(np.isfinite(sigmas)) or np.any(sigmas < 0):
        raise ValueError("Timing standard deviations must be finite and nonnegative, in ns.")
    gateways = np.asarray(gateways, dtype=float)
    if gateways.shape != (4, 2) or not np.all(np.isfinite(gateways)):
        raise ValueError("The baseline requires four finite 2D gateway coordinates.")
    if not np.isfinite(transmit_time_s):
        raise ValueError("Transmission time must be finite, in seconds.")
    differences = difference_matrix(len(gateways), reference)
    clock = samples.clock_z * (sigma_b_ns * 1e-9)
    receiver = samples.receiver_z * (sigma_r_ns * 1e-9)
    distances = np.linalg.norm(samples.positions_m[:, None, :] - gateways[None, :, :], axis=2)
    arrivals = transmit_time_s + distances / c + clock + receiver
    others = [i for i in range(len(gateways)) if i != reference]
    tdoa = arrivals[:, others] - arrivals[:, [reference]]
    variance_s2 = (sigma_b_ns * 1e-9)**2 + (sigma_r_ns * 1e-9)**2
    return Measurements(arrivals, tdoa, variance_s2 * (differences @ differences.T), clock, receiver)
