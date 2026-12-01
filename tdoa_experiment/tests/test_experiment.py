"""Exercise actual campaigns, saved measurements, and restart boundaries."""

import csv
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from tdoa_experiment import experiment
from tdoa_experiment.experiment import ExperimentConfig, run_experiment


class ExperimentTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.config = ExperimentConfig(exploration_attempts=2, final_attempts=4,
                                       clock_ns=(0., 100.), receiver_ns=(0.,), chunk_size=2,
                                       profile="test")

    def test_campaign_saves_replayable_measurements_and_full_attempt_metrics(self):
        out = self.root / "run"
        self.assertTrue(run_experiment(out, self.config, verbose=False))
        manifest = json.loads((out / "manifest.json").read_text())
        self.assertFalse(manifest["identity"]["research_sample_sizes"])
        self.assertEqual(manifest["identity"].get("targets_m"), [100, 500])
        self.assertEqual(manifest["identity"]["solver"]["max_nfev"], 1000)
        self.assertEqual(json.loads((out / "state.json").read_text())["state"], "complete")
        with (out / "final" / "summary.csv").open() as stream:
            rows = list(csv.DictReader(stream))
        self.assertTrue(rows)
        self.assertTrue(all(int(row["attempts"]) == 4 for row in rows))
        # All exports must describe the same targets, including adaptive-grid conclusions.
        self.assertTrue(all("within_100m_rate" in row and "within_500m_rate" in row for row in rows))
        self.assertTrue(all("within_10m_rate" not in row for row in rows))
        with (out / "final" / "tested_brackets.csv").open() as stream:
            self.assertEqual({int(row["target_m"]) for row in csv.DictReader(stream)}, {100, 500})
        with (out / "final" / "spatial_errors.csv").open() as stream:
            self.assertIn("within_500m_rate", csv.DictReader(stream).fieldnames)
        settings = json.loads((out / "tested_settings.json").read_text())["settings"]
        self.assertEqual({row["target_m"] for row in settings}, {100, 500})
        self.assertTrue((out / "final" / "tested_brackets.csv").exists())
        self.assertTrue((out / "final" / "spatial_errors.csv").exists())
        self.assertTrue((out / "layout_coordinates.csv").exists())
        chunk = sorted((out / "final" / "cases").rglob("chunk_*.npz"))[0]
        with np.load(chunk, allow_pickle=False) as saved:
            for key in ("arrival_times_s", "tdoa_s", "covariance_s2", "true_position_m",
                        "valid", "errors_m", "position_m", "start_status", "start_nfev",
                        "start_njev", "start_messages", "start_positions_m", "clock_error_s"):
                self.assertIn(key, saved.files)
            np.testing.assert_array_equal(saved["trial_id"], [0, 1])
            self.assertEqual(saved["start_status"].shape, (2, 9))

    def test_resume_preserves_chunks_and_matches_an_uninterrupted_run(self):
        resumed, fresh = self.root / "resumed", self.root / "fresh"
        self.assertFalse(run_experiment(resumed, self.config, max_chunks=1, verbose=False))
        first = next(resumed.rglob("chunk_*.npz"))
        before = first.stat().st_mtime_ns
        self.assertTrue(run_experiment(resumed, self.config, verbose=False))
        self.assertEqual(first.stat().st_mtime_ns, before)
        self.assertTrue(run_experiment(fresh, self.config, verbose=False))
        for path in resumed.rglob("*.npz"):
            with np.load(path, allow_pickle=False) as a, np.load(fresh / path.relative_to(resumed), allow_pickle=False) as b:
                self.assertEqual(a.files, b.files)
                for key in a.files:
                    np.testing.assert_array_equal(a[key], b[key])
        self.assertEqual((resumed / "final" / "summary.csv").read_text(),
                         (fresh / "final" / "summary.csv").read_text())

    def test_incompatible_resume_is_rejected_without_overwriting_results(self):
        out = self.root / "run"
        run_experiment(out, self.config, max_chunks=1, verbose=False)
        manifest = (out / "manifest.json").read_bytes()
        changed = ExperimentConfig(exploration_attempts=2, final_attempts=5, clock_ns=(0., 100.),
                                   receiver_ns=(0.,), chunk_size=2, profile="test")
        with self.assertRaisesRegex(ValueError, "incompatible"):
            run_experiment(out, changed, verbose=False)
        self.assertEqual((out / "manifest.json").read_bytes(), manifest)

    def test_close_noise_settings_keep_distinct_measurements_and_checkpoints(self):
        for noise_source in ("clock", "receiver"):
            with self.subTest(noise_source=noise_source):
                out = self.root / noise_source
                grid = (10., 10.000001)
                config = ExperimentConfig(exploration_attempts=1, final_attempts=1,
                                          clock_ns=grid if noise_source == "clock" else (0.,),
                                          receiver_ns=grid if noise_source == "receiver" else (0.,),
                                          profile="test")
                self.assertTrue(run_experiment(out, config, verbose=False))
                for phase in ("exploration", "final"):
                    for layout in ("surrounding", "western_strip"):
                        cases = sorted((out / phase / "cases" / layout).iterdir())
                        self.assertEqual(len(cases), 2)
                        variances = []
                        for case in cases:
                            with np.load(case / "chunk_00000000.npz", allow_pickle=False) as data:
                                variances.append(data["covariance_s2"][0, 1])
                        np.testing.assert_allclose(sorted(variances),
                                                   [(sigma * 1e-9)**2 for sigma in grid], rtol=1e-14, atol=0)
                self.assertTrue(run_experiment(out, config, verbose=False))

    def test_unknown_existing_directory_is_not_overwritten(self):
        out = self.root / "unrelated"
        out.mkdir()
        (out / "notes.txt").write_text("keep me")
        with self.assertRaises(ValueError):
            run_experiment(out, self.config, verbose=False)
        self.assertEqual((out / "notes.txt").read_text(), "keep me")

    def test_initial_manifest_publication_interruption_can_resume(self):
        out = self.root / "initialization_interrupted"
        original = Path.replace

        def interrupt_manifest_publication(source, target):
            if source.name == "manifest.json.tmp":
                raise KeyboardInterrupt("injected interruption before manifest publication")
            return original(source, target)

        with patch.object(Path, "replace", interrupt_manifest_publication):
            with self.assertRaises(KeyboardInterrupt):
                run_experiment(out, self.config, verbose=False)
        pending = out / "manifest.json.tmp"
        expected_manifest = pending.read_bytes()
        self.assertFalse((out / "manifest.json").exists())
        self.assertTrue(run_experiment(out, self.config, verbose=False))
        self.assertEqual((out / "manifest.json").read_bytes(), expected_manifest)
        self.assertFalse(pending.exists())

    def test_initial_manifest_recovery_rejects_unrelated_or_incompatible_contents(self):
        identity = experiment._identity(self.config)
        valid = dict(identity=identity, created_utc="2026-11-05T12:00:00+00:00")
        for scenario in ("unrelated_file", "incompatible_manifest", "malformed_manifest", "unrelated_json"):
            with self.subTest(scenario=scenario):
                out = self.root / scenario
                out.mkdir()
                pending = out / "manifest.json.tmp"
                if scenario == "malformed_manifest":
                    pending.write_text('{"identity":')
                elif scenario == "unrelated_json":
                    pending.write_text('{"notes": "keep me"}')
                else:
                    payload = json.loads(json.dumps(valid))
                    if scenario == "incompatible_manifest":
                        payload["identity"]["config"]["final_attempts"] += 1
                    pending.write_text(json.dumps(payload))
                if scenario == "unrelated_file":
                    (out / "notes.txt").write_text("keep me")
                previous = pending.read_bytes()
                with self.assertRaises(ValueError):
                    run_experiment(out, self.config, verbose=False)
                self.assertEqual(pending.read_bytes(), previous)
                self.assertFalse((out / "manifest.json").exists())
                if scenario == "unrelated_file":
                    self.assertEqual((out / "notes.txt").read_text(), "keep me")

    def test_cli_smoke_pause_is_labelled_and_bad_arguments_fail(self):
        out = self.root / "cli"
        process = subprocess.run([sys.executable, "-m", "tdoa_experiment", "--smoke", "--out", str(out),
                                  "--chunk-size", "2", "--max-chunks", "1"], capture_output=True, text=True)
        self.assertEqual(process.returncode, 0, process.stderr)
        self.assertIn("SMOKE", process.stdout)
        self.assertIn("Paused", process.stdout)
        self.assertEqual(json.loads((out / "manifest.json").read_text())["identity"]["config"]["profile"], "smoke")
        invalid = subprocess.run([sys.executable, "-m", "tdoa_experiment", "--chunk-size", "0"],
                                 capture_output=True, text=True)
        self.assertNotEqual(invalid.returncode, 0)

    def test_completion_is_not_published_before_the_last_export(self):
        out = self.root / "export_failure"
        config = ExperimentConfig(exploration_attempts=1, final_attempts=1,
                                  clock_ns=(0.,), receiver_ns=(0.,), profile="test")
        original = experiment._write_json

        def fail_last_export(path, payload):
            if path.name == "tested_settings.json":
                raise OSError("injected final export failure")
            return original(path, payload)

        with patch.object(experiment, "_write_json", side_effect=fail_last_export):
            with self.assertRaises(OSError):
                run_experiment(out, config, verbose=False)
        self.assertNotEqual(json.loads((out / "state.json").read_text())["state"], "complete")
        self.assertFalse((out / "tested_settings.json").exists())
        self.assertTrue(run_experiment(out, config, verbose=False))
        self.assertTrue((out / "tested_settings.json").exists())
        self.assertEqual(json.loads((out / "state.json").read_text())["state"], "complete")


if __name__ == "__main__":
    unittest.main()
