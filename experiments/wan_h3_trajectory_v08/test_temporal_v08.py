"""Timing, shot invariants, comparison labels and workflow compatibility."""
import json
import unittest
from itertools import product
from pathlib import Path

import torch

if __package__:
    from . import yaw_wan_h3_trajectory_v08 as bridge
else:
    import yaw_wan_h3_trajectory_v08 as bridge


class TemporalFeatureTests(unittest.TestCase):
    def test_clock_uses_pixel_frames_even_with_excluded_anchors(self):
        centers, widths = bridge._clock(37, slice(None))
        self.assertEqual(widths.sum().item(), 124)
        self.assertEqual(centers[:6].tolist(), [0., 2.5, 6.5, 10.5, 14.5, 17.])
        self.assertEqual(centers[-1].item(), 121.5)
        interior, durations = bridge._clock(37, slice(1, -1))
        self.assertTrue(torch.equal(interior, centers[1:-1]))
        self.assertTrue(torch.equal(durations, widths[1:-1]))

    def test_motion_rejects_stationary_detail_and_exposure_changes(self):
        generator = torch.Generator().manual_seed(881)
        clip = torch.randn(1, 24, 37, 12, 20, generator=generator)
        detail = torch.randn(1, 24, 1, 12, 20, generator=generator)
        exposure = torch.randn(1, 24, 37, 1, 1, generator=generator)
        for context in (6, 24, 72):
            band, weights = bridge._filters(37, slice(None), context, 'cpu')
            target = bridge._motion(clip, (6, 10), band, weights)
            changed = bridge._motion(clip + detail + exposure, (6, 10), band, weights)
            torch.testing.assert_close(target, changed, atol=2e-6, rtol=1e-5)
            activity = bridge._activity(target, weights)
            residual = bridge._correction(clip, target, activity, band, weights)
            self.assertEqual(residual.abs().max().item(), 0.)
            delta = bridge._correction(-clip, target, activity, band, weights)
            self.assertTrue(torch.isfinite(delta).all())
            self.assertLess(delta.mean((-2, -1)).abs().max().item(), 1e-6)
            self.assertLess((delta * weights).sum(2).abs().max().item(), 1e-6)

    def test_filenames_distinguish_timing_and_endpoints(self):
        labels = set()
        timing = bridge.Temporal(.65, 24)
        for first, last in product(bridge.v7.MODES, repeat=2):
            anchors, = bridge.v7.H3Experiment().build(first, last, 4, 4)
            args = False, False, True, False, 'Off', True, False, anchors, (False, True)
            names = bridge.H3TrialNames().build
            enabled = names(False, *args, timing)
            disabled = names(False, *args, bridge.Temporal(0., 24))
            self.assertIn('_guide01_time-0.65-f24_H3', enabled[1])
            self.assertIn('_time-off_reference', disabled[0])
            self.assertEqual(names(True, *args, timing), names(True, *args, bridge.Temporal(0., 24)))
            labels.update([enabled[1], disabled[1]])
        self.assertEqual(len(labels), 2 * len(bridge.v7.MODES) ** 2)

    def test_workflow_preserves_v07_prompts_and_graph(self):
        def load(version):
            path = Path(__file__).resolve().parents[1] / ('wan_h3_trajectory_v' + version)
            graph = json.loads(next(path.glob('*.json')).read_text())
            return {n['id']: n for n in graph['nodes']}, {e[0]: e[1:] for e in graph['links']}
        old, old_links = load('07')
        nodes, links = load('08')
        for k, edge in old_links.items():
            self.assertEqual(edge, links[k])
        for i in (28, 695, 34, 48, 1337, 427, 56, 57):
            self.assertEqual(nodes[i]['widgets_values'], old[i]['widgets_values'])
        self.assertEqual(nodes[59]['widgets_values'], [True, .65, 24])
        for i in (50, 22):
            pin = nodes[i]['inputs'][-1]
            self.assertEqual(pin['name'], 'temporal')
            self.assertEqual(links[pin['link']], [59, 0, i, len(nodes[i]['inputs']) - 1, bridge.TEMPORAL])


if __name__ == '__main__':
    unittest.main()
