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
    from .test_motion_v14 import m, plan, signal
else:
    from test_motion_v14 import m, plan, signal


class DiagnosticTests(unittest.TestCase):
    def setUp(self):
        self.clock = m.v8._clock(37, slice(None))[0]
        self.cells = torch.randn((37, 4, 9, 24), generator=torch.Generator().manual_seed(12))
        self.timing, = m.v9.H3Timing().build(False, False, False, "85", 1, 4, .015, 3)
        self.temporal, = m.v8.H3Temporal().build(False, .65, 24)

    def trace(self, delay, window=60, *, quiet=False, apply=True, span=slice(None), **switches):
        t, cells = self.clock, self.cells
        p = plan(phase=True, window=window)._replace(**switches)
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

    def test_lookup_is_distinct_from_search_and_scale(self):
        for delay, sign in [(28, 1), (-27, -1)]:
            rows = []
            for limit in (6, 12, 18):
                result = self.trace(delay, wide_lookup=limit > 6, lookup_frames=max(limit, 12))
                self.assertEqual(result["effective"]["lookup_frames"], limit)
                row = next(g for g in result["steps"][0]["groups"] if g["center_f"] == 51)
                rows.append(row)
                self.assertEqual(row["phase"]["sample_mean_f"], sign * limit)
                self.assertEqual(row["phase"]["winner_counts"], rows[0]["phase"]["winner_counts"])
                self.assertEqual(row["phase"]["clipped_frac"], 1.)
                self.assertEqual(row["phase"]["edge_clipped_frac"], 0.)
            self.assertNotEqual(rows[0]["delta"]["phase_rms"], rows[1]["delta"]["phase_rms"])
        observed = self.trace(9, wide_lookup=True)
        group = next(g for g in observed["steps"][0]["groups"] if g["center_f"] == 51)
        self.assertEqual(group["phase"]["clipped_frac"], 0.)
        self.assertEqual(group["phase"]["over_six_frac"], 1.)

    def test_peak_limit_after_centering_and_before_gain(self):
        t, cells = self.clock, self.cells
        p = plan(phase=True, window=60)
        a = m._motion_delta(cells, signal(t), signal(t, 28), t, p)
        b = m._motion_delta(cells, signal(t), signal(t, 28), t, p._replace(higher_limit=True))
        self.assertAlmostEqual(float(m.diagnostics.cell_rms(a).amax()), .35, places=6)
        self.assertAlmostEqual(float(m.diagnostics.cell_rms(b).amax()), .70, places=6)
        torch.testing.assert_close(b[t == 51.], 2 * a[t == 51.], atol=0., rtol=0.)
        cfg = self.trace(28, higher_limit=True)["effective"]
        self.assertEqual((cfg["correction_limit"], cfg["switches"]), (.70, "010"))

    def test_extension_tracks_h3_sigma_intervals_and_leaves_final_free(self):
        p = plan(phase=True, window=60)
        t = torch.linspace(1., 0., 9)
        sigmas = 12 * t / (1 + 11 * t)
        q = p._replace(extend_guidance=True)
        self.assertEqual(q.schedule(sigmas)[:4], p.schedule(sigmas)[:4])
        for actual, expected in zip(q.schedule(sigmas)[4:], [.015366, .026634, .04, 0.]):
            self.assertAlmostEqual(actual, expected, places=5)
        self.assertEqual(q._replace(extra_steps=1).schedule(sigmas)[5:], [0.]*3)
        for count in (1, 2, 3, 4, 5, 8, 12, 30):
            s = torch.linspace(1., 0., count + 1)
            gains = q.schedule(s)
            self.assertEqual(len(gains), count)
            self.assertEqual(gains[-1], 0.)
            self.assertEqual(sum(g > 0 for g in gains), min(7, count - 1))
            self.assertLessEqual(max(gains), p.gain)
        # A repeated reference sigma must never cause an infinite extension.
        self.assertEqual(q.schedule(torch.tensor([1., .9, .8, .7, .7, .5, 0.]))[-2:], [0., 0.])

    def test_new_widget_ranges(self):
        builder = m.H3Motion().build
        args = ("Off", self.temporal, self.timing, False, True, False, "Use switches", .04, 4, 60)
        for key, values in (("lookup_frames", (6, 37)), ("correction_limit", (.35, 1.41, float("nan"))),
                            ("extra_steps", (0, 13))):
            for bad in values:
                with self.assertRaises(ValueError):
                    builder(*args, **{key: bad})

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
                self.assertEqual(a.parent, Path(folder) / "WanH3_v14")
                self.assertEqual(json.loads(a.read_text()), report)
                self.assertEqual(set(a.parent.iterdir()), {a, b})
                paths.get_output_directory = lambda: str(a)
                with self.assertLogs(level="ERROR"):
                    self.assertIsNone(m.diagnostics.write_report(report))


if __name__ == "__main__":
    unittest.main()
