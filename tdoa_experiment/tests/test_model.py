"""Physical and statistical invariants of the synthetic measurement model."""

import unittest

import numpy as np
from scipy.constants import c

from tdoa_experiment.model import LAYOUTS, generate_samples, measure


class MeasurementTests(unittest.TestCase):
    def test_noiseless_tdoa_has_correct_sign_and_units(self):
        samples = generate_samples(8, 42)
        gateways = LAYOUTS["surrounding"]
        batch = measure(samples, gateways, 0, 0)
        distances = np.linalg.norm(samples.positions_m[:, None] - gateways, axis=2)
        np.testing.assert_allclose(batch.tdoa_s * c, distances[:, 1:] - distances[:, :1], atol=1e-12)
        np.testing.assert_array_equal(batch.covariance_s2, np.zeros((3, 3)))

    def test_common_transmission_offset_cancels(self):
        samples = generate_samples(8, 42)
        a = measure(samples, LAYOUTS["surrounding"], 20, 10)
        b = measure(samples, LAYOUTS["surrounding"], 20, 10, transmit_time_s=0.001)
        # Timestamp subtraction at 1 ms loses a few floating-point ulps.
        np.testing.assert_allclose(a.tdoa_s, b.tdoa_s, rtol=0, atol=4 * np.spacing(0.001))

    def test_shared_reference_covariance_matches_generated_errors(self):
        samples = generate_samples(200_000, 123)
        gateways = LAYOUTS["western_strip"]
        noisy = measure(samples, gateways, 20, 30)
        exact = measure(samples, gateways, 0, 0)
        covariance = np.cov((noisy.tdoa_s - exact.tdoa_s).T)
        np.testing.assert_allclose(covariance, noisy.covariance_s2, rtol=0.025, atol=0)
        variance = (20e-9)**2 + (30e-9)**2
        np.testing.assert_allclose(np.diag(noisy.covariance_s2), 2 * variance, rtol=1e-12, atol=0)
        self.assertAlmostEqual(noisy.covariance_s2[0, 1] / variance, 1)

    def test_draws_are_reproducible_and_layouts_share_errors(self):
        a, b = generate_samples(30, 123), generate_samples(30, 123)
        for key in ("positions_m", "clock_z", "receiver_z"):
            np.testing.assert_array_equal(getattr(a, key), getattr(b, key))
        self.assertFalse(np.array_equal(a.clock_z, a.receiver_z))
        self.assertTrue(np.all((a.positions_m >= 0) & (a.positions_m < 1000)))
        first = measure(a, LAYOUTS["surrounding"], 5, 10)
        second = measure(a, LAYOUTS["western_strip"], 5, 10)
        np.testing.assert_array_equal(first.clock_error_s, second.clock_error_s)
        np.testing.assert_array_equal(first.receiver_error_s, second.receiver_error_s)
        np.testing.assert_allclose(measure(a, LAYOUTS["surrounding"], 10, 0).clock_error_s,
                                   2 * first.clock_error_s)

    def test_nonzero_reference_uses_the_correct_difference_order(self):
        samples = generate_samples(8, 42)
        batch = measure(samples, LAYOUTS["surrounding"], 0, 0, reference=2)
        expected = batch.arrival_times_s[:, [0, 1, 3]] - batch.arrival_times_s[:, [2]]
        np.testing.assert_array_equal(batch.tdoa_s, expected)

    def test_invalid_measurement_parameters_are_rejected(self):
        samples = generate_samples(2, 42)
        for sigma in (-1, float("nan"), float("inf")):
            with self.assertRaises(ValueError):
                measure(samples, LAYOUTS["surrounding"], sigma, 0)


if __name__ == "__main__":
    unittest.main()
