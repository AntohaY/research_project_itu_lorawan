"""Checks for the four-gateway port of the Sun–Ho MATLAB reference."""

import unittest

import numpy as np
from scipy.constants import c

from tdoa_experiment.chan_ho import estimate_positions
from tdoa_experiment.model import LAYOUTS, Samples, measure


def reference_position(gateways, measured_m, covariance_m2):
    """Scalar normal-equation calculation following the MATLAB reference."""
    reference, others = gateways[0], gateways[1:]
    rhs = measured_m**2 - np.sum(others**2, axis=1) + reference @ reference
    design = -2 * np.column_stack((others - reference, measured_m))
    weighting = np.linalg.inv(covariance_m2)
    intermediate = np.linalg.solve(design.T @ weighting @ design, design.T @ weighting @ rhs)
    for _ in range(3):
        scale = np.diag(2 * np.linalg.norm(others - intermediate[:2], axis=1))
        weighting = np.linalg.inv(scale @ covariance_m2 @ scale)
        intermediate = np.linalg.solve(design.T @ weighting @ design, design.T @ weighting @ rhs)
    relative = intermediate - np.r_[reference, 0]
    stage_two = np.array([[1., 0.], [0., 1.], [1., 1.]])
    inverse_scale = np.diag(1 / (2 * relative))
    weighting = inverse_scale.T @ (design.T @ weighting @ design) @ inverse_scale
    squares = np.linalg.solve(stage_two.T @ weighting @ stage_two, stage_two.T @ weighting @ relative**2)
    if intermediate[-1] < 0 or np.any(squares < 0):
        return intermediate[:2], True
    return reference + np.sign(relative[:2]) * np.sqrt(squares), False


class ChanHoTests(unittest.TestCase):
    def test_noiseless_positions_recover_ground_truth(self):
        positions = np.array([[132., 210.], [401., 630.], [915., 775.]])
        samples = Samples(positions, np.zeros((3, 4)), np.zeros((3, 4)))
        for gateways in LAYOUTS.values():
            measurements = measure(samples, gateways, 0, 10)
            estimates, fallback = estimate_positions(gateways, measurements.tdoa_s, measurements.covariance_s2)
            np.testing.assert_allclose(estimates, positions, atol=1e-7, rtol=0)
            self.assertFalse(fallback.any())

    def test_matches_scalar_reference_with_noise_and_translated_gateways(self):
        rng = np.random.default_rng(12)
        positions = rng.uniform(50, 950, (24, 2)) + [100., -250.]
        samples = Samples(positions, rng.standard_normal((24, 4)), rng.standard_normal((24, 4)))
        fallback_count = 0
        for local_gateways in LAYOUTS.values():
            gateways = local_gateways + [100., -250.]
            measurements = measure(samples, gateways, 100, 30)
            outputs, flags = estimate_positions(gateways, measurements.tdoa_s, measurements.covariance_s2)
            expected = [
                reference_position(gateways, tdoa * c, measurements.covariance_s2 * c**2)
                for tdoa in measurements.tdoa_s
            ]
            np.testing.assert_allclose(outputs, [position for position, _ in expected], atol=1e-4, rtol=1e-7)
            np.testing.assert_array_equal(flags, [flag for _, flag in expected])
            fallback_count += flags.sum()
        self.assertGreater(fallback_count, 0)

    def test_rank_deficient_first_stage_reports_no_estimate(self):
        # Exact TDoAs on these symmetry lines leave stage one underdetermined.
        for layout, point in (("surrounding", [500., 500.]), ("western_strip", [125., 210.])):
            gateways = LAYOUTS[layout]
            distances = np.linalg.norm(gateways - point, axis=1)
            tdoa = (distances[1:] - distances[0])[None, :] / c
            outputs, flags = estimate_positions(gateways, tdoa, np.eye(3))
            self.assertTrue(np.isnan(outputs).all())
            self.assertFalse(flags.any())


if __name__ == "__main__":
    unittest.main()
