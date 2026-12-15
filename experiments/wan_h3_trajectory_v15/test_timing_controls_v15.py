"""Coverage for the independent v0.15 controls on irregular video clocks."""
from itertools import product
import unittest
import torch

if __package__:
    from .test_motion_v15 import m, plan
    from . import test_diagnostics_v15 as trace
else:
    from test_motion_v15 import m, plan
    import test_diagnostics_v15 as trace


def pan(clock, stop=60., width=16.):
    mid = .5 * (clock[1:] + clock[:-1])
    rate = ((stop - mid) / width).clamp(0., 1.)
    v = torch.stack((rate, torch.zeros_like(rate), rate), -1)
    return v[:, None, None].expand(-1, 4, 9, -1).clone(), torch.ones(len(mid), 4, 9, 1)


class TimingTests(unittest.TestCase):
    def setUp(self):
        self.clock = m.v8._clock(37, slice(None))[0]
        self.cells = torch.randn((37, 4, 9, 24), generator=torch.Generator().manual_seed(435))

    def test_resumes_after_stop_and_no_release_for_missing_data(self):
        t = self.clock
        ref = pan(t)
        ref[0][-6:] = ref[0][:6]
        keep, _, _, _ = m.controls.offsets(ref, ref, t, 60, True, False, False)
        self.assertEqual(keep[2], 1.)
        self.assertEqual(keep[22], 0.)
        self.assertEqual(keep[-1], 1.)
        ref[1].zero_()
        keep, _, _, _ = m.controls.offsets(ref, ref, t, 60, True, False, False)
        self.assertTrue(torch.all(keep == 1.))

    def test_can_brake_or_continue_and_respects_static_or_same_motion(self):
        t = self.clock
        ref = pan(t)
        for stop, sign in [(48., 1), (60., 0), (80., -1)]:
            _, delta, _, _ = m.controls.offsets(ref, pan(t, stop), t, 60, False, True, False)
            self.assertLessEqual(delta.abs().max(), .46001)
            self.assertEqual(delta[..., 1].abs().max(), 0.)
            if sign:
                self.assertGreater(sign * delta[..., 0].sum(), 0.)
            else:
                self.assertEqual(delta.abs().max(), 0.)

    def test_gesture_rejects_pan_and_retains_late_residual_over_long_shots(self):
        for groups in (37, 107):
            t = m.v8._clock(groups, slice(None))[0]
            ref, own = pan(t, 900.), pan(t)
            def gesture():
                return m.controls.offsets(ref, own, t, 60, False, False, True)[2]
            self.assertEqual(gesture().abs().max(), 0.)
            ref[0][:, 1:3, 3:5, 1] += .25
            change = gesture()
            self.assertEqual(change[0:groups//2].abs().max(), 0.)
            self.assertGreater(change[-1, 1, 3, 1], .1)
            self.assertLessEqual(change.abs().max(), .30001)
            own[1].zero_()
            self.assertEqual(gesture().abs().max(), 0.)

    def test_release_remains_effective_at_rms_cap(self):
        t, x = self.clock, self.cells * 80
        source, current = pan(t, 84., 35.), pan(t, 96., 35.)
        p = plan(phase=True, window=60)
        full = m._motion_delta(x, source, current, t, p)
        probe = {}
        released = m._motion_delta(x, source, current, t, p._replace(motion_release=True), probe)
        keep = probe['phase_keep'][..., None]
        self.assertTrue(((keep > .1) & (keep < .9) & (full.abs() > .01)).any())
        torch.testing.assert_close(released, full * keep, atol=2.e-6, rtol=1.e-5)

    def test_all_switches_emit_finite_independent_measurements(self):
        test = trace.DiagnosticTests(methodName='test_signed_28_frame_delay_search_and_limit')
        test.setUp()
        seen = set()
        for r, d, g in product((False, True), repeat=3):
            report = test.trace(10, motion_release=r, deceleration=d, gesture=g)
            row = report['steps'][0]['groups'][18]['delta']
            self.assertEqual('phase_keep' in row, r or d or g)
            self.assertEqual('deceleration_cells' in row, d)
            self.assertEqual('gesture_cells' in row, g)
            self.assertEqual(report['effective']['motion_release'], r)
            seen.add(report['label'])
        self.assertEqual(len(seen), 8)

    def test_unknown_cells_and_two_group_fallback(self):
        for t in (self.clock, self.clock[:2]):
            ref, own = pan(t), pan(t, 80.)
            ref[1].zero_()
            p = plan(phase=True)._replace(motion_release=True, deceleration=True, gesture=True)
            self.assertTrue(torch.all(m._motion_delta(self.cells[:len(t)], ref, own, t, p) == 0.))
