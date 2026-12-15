"""Synthetic ground truth for Phase and direct checks of saved trace values."""
import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch

if __package__:
    from .test_motion_v11 import m, plan, signal
else:
    from test_motion_v11 import m, plan, signal


class DiagnosticTests(unittest.TestCase):
    def setUp(self):
        self.clock = m.v8._clock(37, slice(None))[0]
        self.cells = torch.randn((37, 4, 9, 24), generator=torch.Generator().manual_seed(12))
        self.timing, = m.v9.H3Timing().build(False, False, False, "85", 1, 4, .015, 3)
        self.temporal, = m.v8.H3Temporal().build(False, .65, 24)

    def trace(self, delay, window=60, *, quiet=False, apply=True, span=slice(None)):
        t, cells = self.clock, self.cells
        p = plan(phase=True, window=window)
        report = m.diagnostics.start(p, self.timing, self.temporal,
                                     (span.start is None, span.stop is None), t, (4, 9), 81,
                                     torch.tensor([1., .5, 0.]), 12345, torch.float32)
        ref, own = signal(t), signal(t, delay)
        if quiet:
            own = own[0], torch.zeros_like(own[1])
        probe = {}
        euler = m._lift(cells, (8, 18))[:, :, span]
        previous = torch.zeros_like(euler)
        if apply:
            delta = m._motion_delta(cells, ref, own, t, p, probe)
            self.assertTrue(torch.equal(delta, m._motion_delta(cells, ref, own, t, p)))
            update = m._lift(delta, (8, 18))[:, :, span]
            after = euler.clone().add_(update, alpha=p.gain)
        else:
            m._phase_lag(ref, own, t, window, probe)
            after, update = euler, None
        m.diagnostics.record(report, probe, ref, own, t, span, p.gain if apply else 0., 0., 0.,
                             previous, euler, euler, after, update)
        return json.loads(json.dumps(report, allow_nan=False))

    def test_signed_28_frame_delay_search_and_limit(self):
        for delay, sign in [(28, 1), (-27, -1)]:
            report = self.trace(delay)
            item = report["steps"][0]
            group = next(g for g in item["groups"] if g["center_f"] == 51)
            stats = group["phase"]
            self.assertEqual(stats["winner_mode_f"], sign * 27)
            self.assertGreater(stats["gated_mean_f"] * sign, 24.)
            self.assertEqual(stats["sample_mean_f"], sign * 6)
            self.assertEqual(stats["clipped_frac"], 1.)
            self.assertEqual(sum(stats["winner_counts"]), stats["moving"])
            self.assertGreater(stats["winner_weight"][report["offset_bins_f"].index(sign * 27)], 30)
            self.assertLess(group["delta"]["scale"], 1.)
            self.assertGreater(group["applied"]["motion_rms"], 0.)
        narrow = self.trace(28, 24)
        self.assertEqual(narrow["offset_bins_f"], list(range(-12, 13, 3)))
        self.assertEqual(narrow["steps"][0]["phase"]["winner_ge_21_frac"], 0.)

    def test_probe_after_release_does_not_apply_a_shift(self):
        step = self.trace(28, apply=False)["steps"][0]
        self.assertFalse(step["phase_applied"])
        self.assertGreater(step["phase"]["sample_abs_mean_f"], 0.)
        self.assertEqual(step["applied"]["total_rms"], 0.)
        self.assertTrue(all("delta" not in g for g in step["groups"]))

    def test_static_missing_and_excluded_groups(self):
        step = self.trace(0)["steps"][0]
        self.assertEqual(step["phase"]["gated_abs_mean_f"], 0.)
        self.assertEqual(step["applied"]["motion_rms"], 0.)
        step = self.trace(28, quiet=True)["steps"][0]
        self.assertEqual(step["phase"]["moving"], 0)
        self.assertNotIn("winner_mode_f", step["phase"])
        self.assertEqual(step["applied"]["motion_rms"], 0.)
        step = self.trace(28, span=slice(1, -1))["steps"][0]
        self.assertEqual(step["phase"]["cells"], 35 * 4 * 9)
        self.assertNotIn("applied", step["groups"][0])
        self.assertNotIn("applied", step["groups"][-1])

    def test_report_is_unique_readable_and_write_failure_is_nonfatal(self):
        report = self.trace(28)
        with tempfile.TemporaryDirectory() as folder:
            paths = SimpleNamespace(get_output_directory=lambda: folder)
            with patch.dict(sys.modules, {"folder_paths": paths}):
                a, b = (m.diagnostics.write_report(report) for _ in range(2))
                self.assertNotEqual(a, b)
                self.assertEqual(a.parent, Path(folder) / "WanH3_v11")
                self.assertEqual(json.loads(a.read_text()), report)
                self.assertEqual(set(a.parent.iterdir()), {a, b})
                paths.get_output_directory = lambda: str(a)
                with self.assertLogs(level="ERROR"):
                    self.assertIsNone(m.diagnostics.write_report(report))


if __name__ == "__main__":
    unittest.main()
