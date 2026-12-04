"""Scientific checks for paired calibration, timing units and descriptive counts."""

import csv
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
from scipy.constants import c

from tdoa_experiment import calibration_experiment as calibration
from tdoa_experiment.model import LAYOUTS, REFERENCE_NODE_M


class CalibrationModelTests(unittest.TestCase):
    def test_noiseless_reference_cancels_offsets_in_both_layouts(self):
        offsets = np.array([0., 1e-6, -2e-6, 3e-6])
        for gateways in LAYOUTS.values():
            reference = calibration.observe_tdoa(
                REFERENCE_NODE_M[None], gateways, np.array([0.]), offsets,
                np.zeros(4), np.zeros((1, 4)))
            correction = calibration.estimate_relative_offsets(reference, gateways, REFERENCE_NODE_M)
            np.testing.assert_allclose(correction, [[1e-6, -2e-6, 3e-6]], atol=1e-21)
            position = np.array([[200., 700.]])
            raw = calibration.observe_tdoa(position, gateways, np.array([40.]), offsets,
                                           np.zeros(4), np.zeros((1, 4)))
            distances = np.linalg.norm(position[:, None] - gateways, axis=2)
            expected = (distances[:, 1:] - distances[:, [0]]) / c
            np.testing.assert_allclose(raw - correction, expected, atol=1e-21)

    def test_known_rate_drift_and_reset_at_update(self):
        gateways = LAYOUTS['surrounding']
        updates = np.array([0., .1, .2])
        rates = np.array([0., 1e-6, 0., 0.])
        times = np.array([0., np.nextafter(.1, 0.), .1, np.nextafter(.1, 1.), .15])
        indices = calibration.correction_indices(times, updates)
        np.testing.assert_array_equal(indices, [0, 0, 1, 1, 1])
        raw = calibration.observe_tdoa(np.tile(REFERENCE_NODE_M, (len(times), 1)), gateways,
                                       times, np.zeros(4), rates, np.zeros((len(times), 4)))
        reference = calibration.observe_tdoa(np.tile(REFERENCE_NODE_M, (3, 1)), gateways,
                                             updates, np.zeros(4), rates, np.zeros((3, 4)))
        corrected = raw - calibration.estimate_relative_offsets(reference, gateways, REFERENCE_NODE_M)[indices]
        np.testing.assert_allclose(corrected[:, 0], [0., 100e-9, 0., 0., 50e-9], atol=1e-21)

    def test_decimal_update_boundaries_keep_nextafter_neighbors_distinct(self):
        updates = calibration.update_grid(50., .1)
        for event, time in ((3, .3), (6, .6), (7, .7), (12, 1.2), (499, 49.9)):
            times = np.array([np.nextafter(time, 0.), time, np.nextafter(time, np.inf)])
            np.testing.assert_array_equal(calibration.correction_indices(times, updates),
                                          [event - 1, event, event])

    def test_zero_rate_has_no_drift_and_reference_noise_is_shared(self):
        gateways = LAYOUTS['surrounding']
        reference_noise = np.array([[10., 20., -10., 0.]]) * 1e-9
        reference = calibration.observe_tdoa(REFERENCE_NODE_M[None], gateways, np.array([0.]),
                                             np.zeros(4), np.zeros(4), reference_noise)
        corrections = calibration.estimate_relative_offsets(reference, gateways, REFERENCE_NODE_M)
        times = np.array([.01, .09])
        raw = calibration.observe_tdoa(np.tile(REFERENCE_NODE_M, (2, 1)), gateways, times,
                                       np.zeros(4), np.zeros(4), np.zeros((2, 4)))
        corrected = raw - corrections[calibration.correction_indices(times, np.array([0.]))]
        np.testing.assert_allclose(corrected, np.tile([-10e-9, 20e-9, 10e-9], (2, 1)), atol=1e-23)

    def test_marginal_covariance_retains_shared_gateway_zero(self):
        rng = np.random.default_rng(42)
        n, age, rate_ppm = 180000, .1, 1.
        device = rng.normal(0, 10e-9, (n, 4))
        reference = rng.normal(0, 10e-9, (n, 4))
        rates = rng.normal(0, rate_ppm * 1e-6, (n, 4))
        errors = device - reference + rates * age
        errors = errors[:, 1:] - errors[:, [0]]
        expected = calibration.tdoa_covariance(10., 10., rate_ppm, age)
        np.testing.assert_allclose(np.cov(errors.T), expected, rtol=.02, atol=0.)
        np.testing.assert_allclose(expected, (10200e-18) * (np.ones((3, 3)) + np.eye(3)), rtol=1e-14)

    def test_invalid_shapes_times_and_settings_are_rejected(self):
        for value in (-1., np.nan, np.inf):
            for index in range(3):
                args = [10., 10., 1., .1]
                args[index] = value
                with self.assertRaises(ValueError):
                    calibration.tdoa_covariance(*args)
        for interval in (0., -1., np.nan, np.inf):
            with self.assertRaises(ValueError):
                calibration.update_grid(1., interval)
        for times, updates in (([-.1], [0.]), ([np.nan], [0.]), ([0.], []),
                               ([1.], [1., 0.]), ([[0.]], [0.]), ([.5], [1.])):
            with self.assertRaises(ValueError):
                calibration.correction_indices(np.array(times), np.array(updates))
        for observations, gateways, position in ((np.zeros(3), LAYOUTS['surrounding'], REFERENCE_NODE_M),
                                                  (np.zeros((1, 3)), np.zeros((3, 2)), REFERENCE_NODE_M),
                                                  (np.zeros((1, 3)), LAYOUTS['surrounding'], [np.nan, 0.])):
            with self.assertRaises(ValueError):
                calibration.estimate_relative_offsets(observations, gateways, position)
        with self.assertRaises(ValueError):
            calibration.observe_tdoa(np.zeros((1, 2)), LAYOUTS['surrounding'], np.array([0.]),
                                     np.zeros(3), np.zeros(4), np.zeros((1, 4)))


class CalibrationRunnerTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.config = dict(run_label='test', seed=2026120301, batch_ids=[1], realizations=2,
                           rate_sd_ppm=[0., 1.], intervals_s=[.1, 1.], device_sd_ns=10.,
                           reference_sd_ns=10., horizon_s=2., initial_offset_sd_ns=1000.,
                           layouts=list(LAYOUTS))

    def observations(self, **overrides):
        config = dict(self.config, **overrides)
        inputs = calibration.load_inputs(config)
        return calibration.paired_observations(config, inputs)

    def test_draws_are_matched_and_preserved_when_sample_size_grows(self):
        small = self.observations()
        large = self.observations(realizations=3)
        for key in ('rate_z', 'reference_z'):
            np.testing.assert_array_equal(small[key], large[key][:2])
        for key in ('clock_z', 'device_z', 'device_tdoa_s', 'reference_tdoa_s', 'corrected_tdoa_s'):
            np.testing.assert_array_equal(small[key], large[key][:, :2])
        np.testing.assert_array_equal(small['times_s'], large['times_s'])
        # Mode 1 is initial-only: neither its correction nor age changes with interval.
        np.testing.assert_array_equal(small['corrected_tdoa_s'][:, :, :, :, 0, 1],
                                      small['corrected_tdoa_s'][:, :, :, :, 1, 1])
        np.testing.assert_array_equal(small['age_s'][:, 0, 1], small['times_s'])
        only = self.observations(intervals_s=[1.], layouts=['western_strip'], rate_sd_ppm=[1.])
        np.testing.assert_array_equal(only['reference_z'], small['reference_z'][:, [1]])
        np.testing.assert_array_equal(only['corrected_tdoa_s'][:, :, 0, 0, 0],
                                      small['corrected_tdoa_s'][:, :, 1, 1, 1])
        # Separate reference streams per layout; all device streams remain shared.
        self.assertFalse(np.array_equal(small['reference_z'][:, 0], small['reference_z'][:, 1]))
        self.assertFalse(np.array_equal(small['reference_z'][:, 0, :4], small['device_z'][0, :, :4]))
        # Both modes select the same time-zero reference event before the first update.
        mask = small['times_s'][0] < .1
        np.testing.assert_array_equal(small['corrected_tdoa_s'][0, :, :, :, 0, 0, mask],
                                      small['corrected_tdoa_s'][0, :, :, :, 0, 1, mask])

    def test_archived_masks_and_shapes_are_validated(self):
        inputs = calibration.load_inputs(self.config)
        np.testing.assert_array_equal(inputs['decoded'].all(axis=-1).sum(axis=-1), [[66, 63]])
        for bad in ({'positions_m': np.zeros((100, 3))},
                    {'decoded': np.zeros((2, 100, 4), dtype=int)},
                    {'receiver_z': np.zeros((1, 100, 4))}):
            folder = self.root / str(len(list(self.root.iterdir())))
            folder.mkdir()
            with np.load(calibration.ARCHIVE_DIR / 'batch_01.npz') as archive:
                payload = {key: archive[key] for key in ('positions_m', 'decoded', 'clock_z', 'receiver_z')}
            np.savez(folder / 'batch_01.npz', **dict(payload, **bad))
            with patch.object(calibration, 'ARCHIVE_DIR', folder), self.assertRaises(ValueError):
                calibration.load_inputs(self.config)

    def test_failed_fits_and_no_receptions_keep_missing_errors(self):
        config = dict(self.config, realizations=1, rate_sd_ppm=[1.])
        data = self.observations(realizations=1, rate_sd_ppm=[1.])
        data['decoded'][:] = False
        empty = calibration.fit_observations(config, data)
        self.assertFalse(empty['valid'].any())
        self.assertTrue(np.isnan(empty['errors_m']).all())
        data['decoded'][0, 0, 0] = True
        failure = SimpleNamespace(valid=False, position_m=np.full(2, np.nan))
        with patch.object(calibration, 'estimate_position', return_value=failure):
            failed = calibration.fit_observations(config, data)
        self.assertFalse(failed['valid'].any())
        self.assertTrue(np.isnan(failed['errors_m']).all())

    def test_real_fit_can_be_replayed_and_initial_fits_are_reused(self):
        config = dict(self.config, realizations=1, rate_sd_ppm=[0.])
        data = self.observations(realizations=1, rate_sd_ppm=[0.])
        data['decoded'][:] = False
        data['decoded'][0, :, 0] = True
        fits = calibration.fit_observations(config, data)
        for layout, gateways in enumerate(LAYOUTS.values()):
            observation = data['corrected_tdoa_s'][0, 0, layout, 0, 0, 0, 0]
            age = data['age_s'][0, 0, 0, 0]
            replay = calibration.estimate_position(gateways, observation,
                       calibration.tdoa_covariance(10., 10., 0., age))
            np.testing.assert_array_equal(fits['position_m'][0, 0, layout, 0, 0, 0, 0], replay.position_m)
        np.testing.assert_array_equal(fits['position_m'][:, :, :, :, 0, 1],
                                      fits['position_m'][:, :, :, :, 1, 1])
        self.assertEqual(fits['fit_count'], 6)  # two layouts × (two periodic + one initial).

    def test_fresh_output_and_raw_completion_boundary(self):
        config = dict(self.config, realizations=1, rate_sd_ppm=[0.], intervals_s=[.1])
        path = self.root / 'config.json'
        path.write_text(json.dumps(config))
        inputs = calibration.load_inputs(config)
        inputs['decoded'][:] = False
        output = self.root / 'run'
        with patch.object(calibration, 'load_inputs', return_value=inputs), \
                patch.object(calibration, 'write_report', create=True):
            calibration.run(path, output)
        self.assertTrue((output / 'complete.json').exists())
        with np.load(output / 'raw_results.npz', allow_pickle=False) as raw:
            self.assertFalse(raw['valid'].any())
            self.assertIn('reference_z', raw.files)
            self.assertIn('correction_index', raw.files)
        metadata = json.loads((output / 'config.json').read_text())
        self.assertEqual(metadata['run_label'], 'test')
        self.assertIn('versions', metadata)
        with self.assertRaises(FileExistsError):
            calibration.run(path, output)
        with self.assertRaises(ValueError):
            calibration.run(path, calibration.ARCHIVE_DIR / 'must_not_create')
        with patch.object(calibration, 'load_inputs', return_value=inputs), \
                patch.object(calibration.np, 'savez_compressed', side_effect=OSError('injected save failure')):
            with self.assertRaises(OSError):
                calibration.run(path, self.root / 'incomplete')
        self.assertFalse((self.root / 'incomplete' / 'complete.json').exists())

    def test_invalid_configuration_rejected_before_output_creation(self):
        for override in ({'realizations': 0}, {'batch_ids': [1, 1]}, {'intervals_s': [.15]},
                         {'rate_sd_ppm': [np.nan]}, {'layouts': ['missing']}, {'seed': -1},
                         {'intervals_s': [1e-12]}):
            path = self.root / 'bad.json'
            path.write_text(json.dumps(dict(self.config, **override)))
            with self.assertRaises(ValueError):
                calibration.run(path, self.root / 'bad')
            self.assertFalse((self.root / 'bad').exists())


class CalibrationReportingTests(unittest.TestCase):
    def test_inclusive_thresholds_failure_denominators_and_shared_windows(self):
        config = dict(run_label='test', batch_ids=[1, 2], realizations=1,
                      layouts=['surrounding'], rate_sd_ppm=[1.], intervals_s=[1.])
        # Batch rates are 1/3 and 0/1: pooled conditional success must be 1/4.
        errors = np.array([100., 500., np.nan, 99., 501., np.nan, np.nan, np.nan]).reshape(2, 1, 1, 1, 1, 1, 4)
        errors = np.repeat(errors, 2, axis=5)
        valid = np.isfinite(errors)
        # Fourth position of batch 1 is reception-ineligible, not a fit failure.
        valid[0, ..., 3] = False
        errors[0, ..., 3] = np.nan
        decoded = np.zeros((2, 1, 4, 4), dtype=bool)
        decoded[0, 0, :3] = True
        decoded[1, 0, :1] = True
        ages = np.tile([.1, .2, .95, .96], (2, 1, 2, 1))
        data = dict(errors_m=errors, valid=valid, decoded=decoded, age_s=ages)
        data.update(times_s=ages[:, 0, 0], correction_index=np.zeros_like(ages, dtype=int))
        rows = calibration.summarize_results(config, data)
        def find(target, population, window='whole_interval', mode='periodic'):
            return next(row for row in rows if row['target_m'] == target and row['population'] == population
                        and row['time_window'] == window and row['mode'] == mode)
        conditional = find(100, 'four_gateway_uplinks')
        self.assertEqual((conditional['attempts'], conditional['successes'],
                          conditional['eligible_solver_failures'], conditional['reception_ineligible']), (4, 1, 1, 4))
        self.assertEqual(conditional['success_pct'], 25.)
        self.assertEqual(find(500, 'four_gateway_uplinks')['successes'], 2)
        self.assertEqual(find(100, 'all_uplinks')['attempts'], 8)
        self.assertEqual(find(100, 'all_uplinks')['success_pct'], 12.5)
        for mode in calibration.MODES:
            final = find(100, 'four_gateway_uplinks', 'final_tenth', mode)
            self.assertEqual((final['attempts'], final['successes'], final['eligible_solver_failures']), (1, 0, 1))
        data['age_s'][:] = .1
        data['times_s'][:] = .1
        empty = calibration.summarize_results(config, data)
        self.assertTrue(all(row['success_pct'] is None for row in empty if row['time_window'] == 'final_tenth'))
        # Marking a reception-ineligible fit valid must never manufacture success.
        data['valid'][0, ..., 3] = True
        with self.assertRaises(ValueError):
            calibration.summarize_results(config, data)

    def test_counts_are_pooled_before_division(self):
        config = dict(run_label='test', batch_ids=[1, 2], realizations=1,
                      layouts=['surrounding'], rate_sd_ppm=[1.], intervals_s=[1.])
        errors = np.array([0., 200., 200., np.nan]).reshape(2, 1, 1, 1, 1, 1, 2)
        errors = np.repeat(errors, 2, axis=5)
        decoded = np.array([[[True, True]], [[True, False]]])
        decoded = np.repeat(decoded[..., None], 4, axis=-1)
        data = dict(errors_m=errors, valid=np.isfinite(errors), decoded=decoded,
                    age_s=np.full((2, 1, 2, 2), .1), times_s=np.full((2, 2), .1),
                    correction_index=np.zeros((2, 1, 2, 2), dtype=int))
        rows = calibration.summarize_results(config, data)
        row = next(r for r in rows if r['target_m'] == 100 and r['population'] == 'four_gateway_uplinks'
                   and r['mode'] == 'periodic' and r['time_window'] == 'whole_interval')
        self.assertAlmostEqual(row['success_pct'], 100 / 3)

    def test_timing_diagnostics_use_fixed_rates_shared_reference_and_correct_ages(self):
        config = dict(run_label='test', layouts=['surrounding'], rate_sd_ppm=[1.], intervals_s=[.1],
                      horizon_s=.2, reference_sd_ns=10.)
        rates = np.array([[0., 1., 0., 0.]])
        references = np.zeros((1, 1, 2, 4))
        references[0, 0, :, 1] = 1.
        data = dict(rate_z=rates, reference_z=references, update_times_s=np.array([0., .1]))
        diagnostics = calibration.timing_diagnostics(config, data)
        np.testing.assert_allclose(diagnostics['timing_age_s'][0, 0, :4], [0., .025, .05, .075])
        np.testing.assert_allclose(diagnostics['timing_age_s'][0, 1, :4], [0., .05, .1, .15])
        # At age zero, the clock residual is negative reference noise; RMS/absolute p95 are 10 ns.
        np.testing.assert_allclose(diagnostics['timing_rms_s'][0, 0, 0, :, 0, 0], 10e-9)
        np.testing.assert_allclose(diagnostics['timing_rms_s'][0, 0, 0, 0, 2, 0], 40e-9)
        np.testing.assert_allclose(diagnostics['timing_p95_abs_s'][0, 0, 0, 1, 2, 0], 90e-9)
        np.testing.assert_allclose(diagnostics['timing_rms_s'][..., 1:], 0.)

    def test_incomplete_reporting_is_rejected_and_complete_reports_regenerate(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            with self.assertRaisesRegex(ValueError, 'complete'):
                calibration.write_report(root)
            config = dict(run_label='test', seed=9, batch_ids=[1], realizations=1,
                          rate_sd_ppm=[0.], intervals_s=[.1], device_sd_ns=10., reference_sd_ns=10.,
                          horizon_s=1., initial_offset_sd_ns=1000., layouts=['surrounding'])
            path = root / 'settings.json'
            path.write_text(json.dumps(config))
            inputs = calibration.load_inputs(config)
            inputs['decoded'][:] = False
            out = root / 'completed'
            with patch.object(calibration, 'load_inputs', return_value=inputs):
                calibration.run(path, out)
            before = (out / 'raw_results.npz').read_bytes()
            table = (out / 'results.csv').read_bytes()
            with patch.object(calibration, 'estimate_position', side_effect=AssertionError('must not refit')):
                calibration.write_report(out)
            self.assertEqual(before, (out / 'raw_results.npz').read_bytes())
            self.assertEqual(table, (out / 'results.csv').read_bytes())
            for figure in ('timing_vs_age', 'success_vs_interval'):
                for suffix in ('png', 'pdf'):
                    self.assertGreater((out / f'{figure}.{suffix}').stat().st_size, 1000)
            with (out / 'results.csv').open() as stream:
                rows = list(csv.DictReader(stream))
            self.assertTrue(any(row['success_pct'] == '' for row in rows))

    def test_timing_phases_without_observations_are_missing(self):
        config = dict(layouts=['surrounding'], rate_sd_ppm=[0.], intervals_s=[1.],
                      horizon_s=.2, reference_sd_ns=10.)
        data = dict(rate_z=np.zeros((1, 4)), reference_z=np.zeros((1, 1, 2, 4)),
                    update_times_s=np.array([0., .1]))
        diagnostics = calibration.timing_diagnostics(config, data)
        self.assertTrue(np.isnan(diagnostics['timing_rms_s'][0, 0, 0, 0, 1:]).all())
        self.assertTrue(np.isfinite(diagnostics['timing_rms_s'][0, 0, 0, 1]).all())

    def test_last_full_cycle_contributes_to_just_before_update_diagnostic(self):
        for horizon, count in ((.3, 3), (1., 10), (50., 500)):
            config = dict(layouts=['surrounding'], rate_sd_ppm=[0.], intervals_s=[.1],
                          horizon_s=horizon, reference_sd_ns=10.)
            reference = np.zeros((1, 1, count, 4))
            reference[0, 0, -1, 1] = 100.
            data = dict(rate_z=np.zeros((1, 4)), reference_z=reference,
                        update_times_s=calibration.update_grid(horizon, .1))
            diagnostics = calibration.timing_diagnostics(config, data)
            self.assertAlmostEqual(diagnostics['timing_rms_s'][0, 0, 0, 0, -1, 0],
                                   1000e-9 / np.sqrt(count), delta=1e-21)

    def test_final_tenth_cutoff_is_inclusive_with_distinct_neighbors(self):
        for interval, cutoff, event in ((.1, .09, 0), (1., 1.9, 10)):
            config = dict(run_label='test', layouts=['surrounding'], rate_sd_ppm=[0.],
                          intervals_s=[interval])
            times = np.array([[np.nextafter(cutoff, 0.), cutoff, np.nextafter(cutoff, np.inf)]])
            errors = np.zeros((1, 1, 1, 1, 1, 2, 3))
            indices = np.full((1, 1, 2, 3), event)
            indices[:, :, 1] = 0
            data = dict(errors_m=errors, valid=np.ones_like(errors, dtype=bool),
                        decoded=np.ones((1, 1, 3, 4), dtype=bool),
                        times_s=times, correction_index=indices,
                        age_s=np.broadcast_to(times, indices.shape)-indices/10)
            rows = calibration.summarize_results(config, data)
            final = [r for r in rows if r['time_window']=='final_tenth']
            self.assertTrue(all(r['attempts']==2 and r['successes']==2 for r in final))


if __name__ == '__main__':
    unittest.main()
