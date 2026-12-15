"""Signed motion, null signals, uncertainty, and duration independence."""
import unittest

import torch

if __package__:
    from . import yaw_wan_h3_trajectory_v14 as m
else:
    import yaw_wan_h3_trajectory_v14 as m


def plan(flow=False, phase=False, activity=False, window=24):
    return m.MotionPlan(flow, phase, activity, "Use switches", .04, 4, window, wide_lookup=False,
                        higher_limit=False, correction_limit=.70)


def signal(clock, delay=0, velocity=None):
    mid = (clock[1:] + clock[:-1]) / 2
    if velocity is None:
        speed = torch.exp(-.5 * ((mid - delay - 50.) / 5.).square())
        speed += torch.exp(-.5 * ((mid - delay - 84.) / 7.).square())
    else:
        speed = torch.full_like(mid, velocity)
    values = torch.stack((speed, torch.zeros_like(speed), speed.abs()), -1)
    return values[:, None, None].expand(-1, 4, 9, -1), torch.ones(len(mid), 4, 9, 1)


class CorrectionTests(unittest.TestCase):
    def setUp(self):
        self.clock = m.v8._clock(37, slice(None))[0]
        self.cells = torch.randn((37, 4, 9, 24), generator=torch.Generator().manual_seed(381))

    def test_phase_signed_lag_and_unchanged_alignment(self):
        for length in [37, 107]:
            t = m.v8._clock(length, slice(None))[0]
            ref = signal(t)
            for delay in (-9, -6, 0, 6, 9):
                lag = m._phase_lag(ref, signal(t, delay), t, 24)
                if not delay:
                    self.assertLess(float(lag.abs().max()), 1e-5)
                else:
                    core = lag[(t > 44) & (t < 56)]
                    self.assertAlmostEqual(float(core.median()), delay, delta=1.5)
                if length > 37:
                    self.assertEqual(float(lag[t > 150].abs().max()), 0.)

    def test_null_guidance_is_zero_for_static_identical_or_unknown(self):
        t = self.clock
        for ref in [signal(t), signal(t, velocity=0.), signal(t, velocity=.6)]:
            other = signal(t, delay=6)
            unknown = ref[0], torch.zeros_like(ref[1])
            for a, b in [(ref, ref), (unknown, other), (other, unknown)]:
                delta = m._motion_delta(self.cells, a, b, t, plan(True, True, True))
                self.assertLess(float(delta.abs().max()), 1e-6)

    def test_flow_points_in_the_requested_direction(self):
        # A vertical ridge should move to the right in response to positive dx.
        t = self.clock
        cells = torch.zeros_like(self.cells)
        cells[:, :, 4] = 1.
        for sign in (-1, 1):
            target = signal(t, velocity=sign * .7)
            delta = m._motion_delta(cells, target, signal(t, velocity=0.), t, plan(flow=True))
            self.assertGreater(float(delta[12, :, 4 + sign].mean()), .1)
            self.assertLess(float(delta[12, :, 4].mean()), -.1)
            self.assertEqual(float(delta[12, :, 4 - sign].abs().max()), 0.)

    def test_activity_brakes_and_accelerates_along_h3_motion(self):
        t = self.clock
        cells = torch.zeros_like(self.cells)
        cells[:, :, 4] = 1.
        own = signal(t, velocity=.4)
        for desired, direction in [(0., -1), (1., 1), (-1., 1)]:
            delta = m._motion_delta(cells, signal(t, velocity=desired), own, t, plan(activity=True))
            self.assertGreater(float(delta[12, :, 4 + direction].mean()), .1)
        quiet = m._motion_delta(cells, signal(t, velocity=0.), signal(t, velocity=.02),
                                t, plan(activity=True))
        self.assertEqual(float(quiet.abs().max()), 0.)

    def test_phase_moves_h3_features_at_the_correct_time(self):
        t = self.clock
        cells = self.cells * .05
        desired = m._time_sample(cells, t, (t + 6).clamp_max(float(t[-1])))
        delta = m._motion_delta(cells, signal(t), signal(t, delay=6), t, plan(phase=True))
        idx = (t >= 46) & (t < 56)
        remaining = ((cells + delta - desired)[idx]).square().mean()
        self.assertLess(float(remaining), float((cells - desired)[idx].square().mean()) * .25)

    def test_unknown_regions_and_per_group_bound(self):
        t = self.clock
        target = signal(t)
        target[1][:, :, 4:] = 0.
        result = m._motion_delta(100 * self.cells, target, signal(t, delay=6), t, plan(True, True, True))
        self.assertTrue(torch.isfinite(result).all())
        self.assertEqual(float(result[:, :, 4:].abs().max()), 0.)
        self.assertLess(float(result.mean((1, 2)).abs().max()), 1e-5)
        self.assertLessEqual(float(result.square().mean(-1).sqrt().amax()), .35001)
        self.assertGreater(float(result.abs().max()), .1)

    def test_very_short_clip_and_odd_context(self):
        t = m.v8._clock(2, slice(None))[0]
        for w in (8, 11, 25, 72):
            delta = m._motion_delta(self.cells[:2], signal(t), signal(t, delay=8),
                                    t, plan(True, True, True, window=w))
            self.assertTrue(torch.isfinite(delta).all())


if __name__ == "__main__":
    unittest.main()
