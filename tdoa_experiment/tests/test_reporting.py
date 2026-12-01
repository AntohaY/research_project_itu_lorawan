"""Reporting must retain failures and inaccurate converged estimates."""

import unittest

import numpy as np

from tdoa_experiment.reporting import proportion, summarize, refinement_grid, spatial_summary, sample_size_summaries


class ReportingTests(unittest.TestCase):
    def test_exact_confidence_classification(self):
        self.assertEqual(proportion(9800, 10000)["classification"], "demonstrated_under_model")
        self.assertEqual(proportion(9000, 10000)["classification"], "below_target")
        self.assertEqual(proportion(9500, 10000)["classification"], "unresolved")
        interval = proportion(9500, 10000)
        self.assertLess(interval["ci_low"], 0.95)
        self.assertGreater(interval["ci_high"], 0.95)

    def test_failures_stay_in_denominator_and_large_errors_stay_in_quantiles(self):
        # Boundary and just-above-boundary errors distinguish both distance targets.
        errors = np.array([0., 100., 100.1, 500., 500.1, 10000., np.nan])
        valid = np.array([True, True, True, True, True, True, False])
        summary = summarize(errors, valid)
        self.assertEqual(summary["attempts"], 7)
        self.assertEqual(summary["valid_estimates"], 6)
        self.assertEqual(summary["failure_rate"], 1 / 7)
        self.assertAlmostEqual(summary["median_error_m_valid"], 300.05)
        self.assertGreater(summary["p95_error_m_valid"], 7000.)
        self.assertEqual(summary["within_100m_rate"], 2 / 7)
        self.assertIn("within_500m_rate", summary)
        self.assertEqual(summary["within_500m_rate"], 4 / 7)
        self.assertNotIn("within_10m_rate", summary)

    def test_all_failures_produce_no_conditional_error_quantile(self):
        summary = summarize(np.array([np.nan, np.nan]), np.array([False, False]))
        self.assertEqual(summary["within_100m_rate"], 0.)
        self.assertIn("within_500m_rate", summary)
        self.assertEqual(summary["within_500m_rate"], 0.)
        self.assertEqual(summary["failure_rate"], 1.)
        self.assertIsNone(summary["median_error_m_valid"])

    def test_midpoints_are_unioned_over_both_targets_and_nonmonotone_crossings(self):
        rows = [dict(layout="surrounding", sigma_r_ns=0, sigma_b_ns=b,
                     within_100m_rate=p100, within_500m_rate=p500)
                for b, p100, p500 in [(0, .9, .9), (10, .9, 1.), (20, .96, 1.), (30, .9, 1.)]]
        self.assertEqual(refinement_grid(rows, (0., 10., 20., 30.)), (0., 5., 10., 15., 20., 25., 30.))

    def test_spatial_totals_include_every_attempt(self):
        positions = np.array([[0., 0.], [999., 999.], [400., 400.]])
        rows = spatial_summary(positions, np.array([1., 200., np.nan]), np.array([True, True, False]))
        self.assertEqual(sum(row["attempts"] for row in rows), 3)
        self.assertEqual(sum(row["valid_estimates"] for row in rows), 2)

    def test_nested_prefixes_use_only_their_attempts_and_keep_failures(self):
        errors = np.concatenate((np.ones(1000), np.full(4000, np.nan), np.full(5000, 200.)))
        rows = sample_size_summaries(errors, ~np.isnan(errors))
        self.assertEqual([row["attempts"] for row in rows], [1000, 5000, 10000])
        self.assertEqual([row["within_100m_rate"] for row in rows], [1., .2, .1])
        self.assertEqual([row["within_500m_rate"] for row in rows], [1., .2, .6])
        self.assertEqual([row["failures"] for row in rows], [0, 4000, 4000])


if __name__ == "__main__":
    unittest.main()
