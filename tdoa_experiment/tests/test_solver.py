"""Estimator validation uses known geometry, never truth inside the solver."""

import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
from scipy.constants import c

from tdoa_experiment.model import LAYOUTS, Samples, measure
from tdoa_experiment import solver
from tdoa_experiment.solver import STARTS_M, SolverConfig, estimate_position


class SolverTests(unittest.TestCase):
    def test_noiseless_recovery_in_both_layouts(self):
        for gateways in LAYOUTS.values():
            for position in ([350., 600.], [125., 300.], [800., 700.]):
                samples = Samples(np.array([position]), np.zeros((1, 4)), np.zeros((1, 4)))
                data = measure(samples, gateways, 0, 0)
                fit = estimate_position(gateways, data.tdoa_s[0], data.covariance_s2)
                self.assertTrue(fit.valid)
                np.testing.assert_allclose(fit.position_m, position, atol=1e-4, rtol=0)
                self.assertEqual(len(fit.start_status), 9)
                self.assertGreater(fit.total_nfev, 0)
                self.assertAlmostEqual(fit.cost_m2, min(fit.start_cost_m2[fit.start_valid]))

    def test_reference_choice_does_not_change_weighted_solution(self):
        samples = Samples(np.array([[350., 600.]]), np.array([[.2, -.4, .3, .7]]),
                          np.array([[.3, .6, -.1, -.2]]))
        estimates = []
        for reference in range(4):
            data = measure(samples, LAYOUTS["surrounding"], 10, 20, reference=reference)
            estimates.append(estimate_position(LAYOUTS["surrounding"], data.tdoa_s[0],
                                               data.covariance_s2, reference=reference).position_m)
        np.testing.assert_allclose(estimates, np.tile(estimates[0], (4, 1)), atol=1e-3, rtol=0)

    def test_no_study_boundary_clipping(self):
        position = np.array([1400., 700.])
        gateways = LAYOUTS["surrounding"]
        distances = np.linalg.norm(gateways - position, axis=1)
        fit = estimate_position(gateways, (distances[1:] - distances[0]) / c, np.zeros((3, 3)))
        self.assertTrue(fit.valid)
        np.testing.assert_allclose(fit.position_m, position, atol=1e-3, rtol=0)

    def test_budget_exhaustion_is_a_failure_not_a_position(self):
        data = measure(Samples(np.array([[350., 600.]]), np.zeros((1, 4)), np.zeros((1, 4))),
                       LAYOUTS["surrounding"], 0, 0)
        fit = estimate_position(LAYOUTS["surrounding"], data.tdoa_s[0], data.covariance_s2,
                                config=SolverConfig(max_nfev=1))
        self.assertFalse(fit.valid)
        self.assertTrue(np.all(np.isnan(fit.position_m)))
        self.assertTrue(np.all(fit.start_status == 0))
        self.assertEqual(fit.total_nfev, 9)

    def test_covariance_scale_does_not_change_minimizer(self):
        samples = Samples(np.array([[350., 600.]]), np.array([[.1, .4, -.3, .2]]), np.zeros((1, 4)))
        data = measure(samples, LAYOUTS["surrounding"], 20, 0)
        a = estimate_position(LAYOUTS["surrounding"], data.tdoa_s[0], data.covariance_s2)
        b = estimate_position(LAYOUTS["surrounding"], data.tdoa_s[0], data.covariance_s2 * 100)
        np.testing.assert_allclose(a.position_m, b.position_m, atol=1e-5, rtol=0)

    def test_invalid_measurements_and_covariance_fail_explicitly(self):
        for covariance in (-np.eye(3), np.ones((3, 3)), np.array([[2., 1., 1.], [0., 2., 1.], [1., 1., 2.]])):
            with self.assertRaises(ValueError):
                estimate_position(LAYOUTS["surrounding"], np.zeros(3), covariance)

    def test_one_converged_start_survives_the_other_budget_failures(self):
        distances = np.linalg.norm(LAYOUTS["surrounding"] - STARTS_M[0], axis=1)
        fit = estimate_position(LAYOUTS["surrounding"], (distances[1:] - distances[0]) / c,
                                np.zeros((3, 3)), config=SolverConfig(max_nfev=1))
        self.assertTrue(fit.valid)
        self.assertEqual(fit.selected_start, 0)
        self.assertEqual(np.count_nonzero(fit.start_valid), 1)
        np.testing.assert_allclose(fit.position_m, STARTS_M[0], atol=1e-12)

    def test_exact_cost_ties_select_first_start(self):
        # Coincident gateways make every starting point an exact zero-cost tie.
        fit = estimate_position(np.zeros((4, 2)), np.zeros(3), np.zeros((3, 3)))
        self.assertTrue(np.all(fit.start_valid))
        self.assertTrue(np.all(fit.start_cost_m2 == 0))
        self.assertEqual(fit.selected_start, 0)

    def test_nonfinite_converged_candidate_is_not_selected(self):
        position = np.array([350., 600.])
        gateways = LAYOUTS["surrounding"]
        distances = np.linalg.norm(gateways - position, axis=1)
        original = solver.least_squares
        for invalid_field in ("x", "fun", "cost"):
            with self.subTest(invalid_field=invalid_field):
                bad = dict(success=True, x=position.copy(), fun=np.zeros(3), cost=0.,
                           status=1, nfev=1, njev=1, message="injected nonfinite candidate")
                bad[invalid_field] = np.nan if invalid_field == "cost" else np.full_like(bad[invalid_field], np.nan)
                first = [True]

                def inject_once(*args, **kwargs):
                    if first[0]:
                        first[0] = False
                        return SimpleNamespace(**bad)
                    return original(*args, **kwargs)

                with patch.object(solver, "least_squares", side_effect=inject_once):
                    fit = estimate_position(gateways, (distances[1:] - distances[0]) / c, np.zeros((3, 3)))
                self.assertTrue(fit.valid)
                self.assertFalse(fit.start_valid[0])
                self.assertNotEqual(fit.selected_start, 0)
                np.testing.assert_allclose(fit.position_m, position, atol=1e-4, rtol=0)


if __name__ == "__main__":
    unittest.main()
