"""Adaptive release on short, long and nonuniform H3 group clocks."""
from itertools import product
import unittest
import torch

if __package__:
    from .test_timing_controls_v15 import m, pan, plan, trace
else:
    from test_timing_controls_v15 import m, pan, plan, trace


class AdaptiveTests(unittest.TestCase):
    def setUp(self):
        self.t = m.v8._clock(37, slice(None))[0]
        self.ref = pan(self.t, 80, 20)
        self.early = pan(self.t, 68, 20)
        self.late = pan(self.t, 92, 20)
        self.p = plan(phase=True, window=60)._replace(adaptive_release=True)
        self.x = 10. * torch.randn((37, 4, 9, 12), generator=torch.Generator().manual_seed(23))

    def run_delta(self, sig, p, probe=None):
        return m._motion_delta(self.x, self.ref, sig, self.t, p, probe)

    def test_signed_progress_and_variable_duration(self):
        for groups in (37, 107):
            t = m.v8._clock(groups, slice(None))[0]
            stop = t[-1].item() * .7
            ref = pan(t, stop)
            mask = (t > stop - 16) & (t < stop - 4)
            for shift in (-12, 0, 12):
                new = pan(t, stop + shift)
                gate, lead, support = m.controls.progress(ref, new, t, 60)
                if shift < 0:
                    self.assertGreater(gate[mask].max(), .8)
                    self.assertGreater(lead[mask].mean(), 1.)
                else:
                    self.assertEqual(gate.max(), 0.)
                    self.assertLessEqual(lead[mask].mean(), 0.)
                self.assertGreater(support[mask].mean(), 0.)

    def test_rejects_unobserved_reversal_and_velocity_scaling(self):
        for own in ((self.early[0], self.early[1] * 0), (-self.early[0], self.early[1]),
                    (self.ref[0] * .5, self.ref[1]), pan(self.t, 0)):
            gate, lead, support = m.controls.progress(self.ref, own, self.t, 60)
            self.assertTrue(torch.isfinite(lead).all())
            self.assertEqual(gate.max(), 0.)

    def test_fading_is_bounded_and_linear_after_the_joint_cap(self):
        for brake, gesture in product((False, True), repeat=2):
            p = self.p._replace(deceleration=brake, gesture=gesture)
            plain = self.run_delta(self.early, p._replace(adaptive_release=False))
            self.assertTrue(torch.equal(plain, self.run_delta(self.early, p._replace(release_strength=0.))))
            full = self.run_delta(self.early, p)
            half = self.run_delta(self.early, p._replace(release_strength=.5))
            self.assertGreater((plain-full).abs().max(), .01)
            torch.testing.assert_close(half, .5 * (plain + full), atol=1.e-6, rtol=1.e-5)
            self.assertLessEqual(full.square().mean(-1).sqrt().max(), p.rms_cap + 1.e-6)
            self.assertTrue(torch.equal(full, self.run_delta(self.early, p._replace(motion_release=True))))
            self.assertTrue(torch.equal(self.run_delta(self.late, p),
                                        self.run_delta(self.late, p._replace(adaptive_release=False))))

    def test_nonadaptive_release_matches_v14_and_phase_bypass(self):
        from pathlib import Path
        old = m._load("_ref14", Path(__file__).resolve().parents[1] /
                      "wan_h3_trajectory_v14/yaw_wan_h3_trajectory_v14.py")
        for release, brake, gesture in product((False, True), repeat=3):
            p = self.p._replace(motion_release=release, adaptive_release=False,
                                deceleration=brake, gesture=gesture)
            prior = old.MotionPlan(*p[:-2])
            self.assertTrue(torch.equal(self.run_delta(self.early, p),
                                        old._motion_delta(self.x, self.ref, self.early, self.t, prior)))
            no_phase = p._replace(phase=False)
            self.assertTrue(torch.equal(self.run_delta(self.early, no_phase),
                                        self.run_delta(self.early, no_phase._replace(adaptive_release=True))))

    def test_tracing_and_widget_contract(self):
        test = trace.DiagnosticTests(methodName='test_signed_28_frame_delay_search_and_limit')
        test.setUp()
        for val in (-.01, 1.1, float('nan')):
            with self.assertRaises(ValueError):
                m.H3Motion().build('Off',test.temporal,test.timing,False,True,False,
                                   'Use switches',.04,4,60,release_strength=val)
        d = test.trace(-9, adaptive_release=True, release_strength=.5)
        self.assertEqual(d['schema'], 'yaw.motion.v15.1')
        self.assertIn('-a1s0.5',d['label'])
        for g in d['steps'][0]['groups']:
            r = g['delta']
            self.assertAlmostEqual(r['phase_keep'], 1. - .5 * (1. - r['wan_keep']) * r['ahead_fraction'], places=5)
            self.assertTrue(.5 <= r['phase_keep'] <= 1.)
