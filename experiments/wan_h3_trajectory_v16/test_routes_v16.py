"""Regression checks for passthrough, handoff boundaries and incompatibilities."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import sys
import unittest
from unittest.mock import patch

import torch

if __package__:
    from .test_parity_v16 import KSampler, bridge, reference
else:
    from test_parity_v16 import KSampler, bridge, reference


def sample_res_multistep(model, x, sigmas, extra_args=None, callback=None, disable=None):
    # A suffix spy, deliberately not a solver implementation. The real solver
    # must receive the live boundary state and only the unconsumed intervals.
    assert extra_args["seed"] == 239472 and disable is True
    extra_args["visited"].append((sigmas.clone(), x.clone()))
    return reference.euler(model, x, sigmas, extra_args, callback, disable) + .125


class RouteTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data = reference.SamplerTests()
        cls.addClassCleanup(cls.data.doClassCleanups)
        cls.data.setUpClass()
        cls.enterClassContext(patch.object(sys.modules['comfy.samplers'], 'KSAMPLER', KSampler))
        cls.enterClassContext(patch.object(sys.modules['comfy.k_diffusion.sampling'],
                                           'sample_res_multistep', sample_res_multistep, create=True))
        cls.euler = KSampler(reference.euler)
        cls.multi = KSampler(sample_res_multistep)
        cls.native = reference.controls(reference.ON, legacy=True, pace="H3 pace")
        cls.phase = reference.controls(reference.PHASE, window=60, wide_lookup=True, higher_limit=True)
        cls.node = bridge.H3Guidance()

    def choose(self, sampler, prefix=0, ref=False, steps=8):
        selected, count = bridge.H3Sampling().build(sampler, ref, steps, prefix)
        self.assertEqual(steps, count)
        return selected

    def build(self, config, selection, trace=False):
        args = list(self.data.args(config))
        args[8] = trace
        args.append(selection)
        needs = self.node.check_lazy_status(*args)
        if 'wan_images' in needs:
            args[12] = self.data.images
        self.assertNotIn('guide_latent', needs)
        return self.node.build(*args)[0]

    def test_passthrough_when_no_corrections_are_effective(self):
        configured = KSampler(reference.euler, extra_options={'s_churn': .1})
        for s in [self.multi, self.euler, configured, SimpleNamespace(sample=object())]:
            with self.subTest(sampler=s):
                self.assertIs(self.build(self.native, self.choose(s)), s)
        args = list(self.data.args(self.native, color=True))
        args[4] = 0.
        args[3] = 'Standard'
        args[6] = 0.
        args.append(self.choose(configured))
        self.assertEqual(self.node.check_lazy_status(*args), [])
        self.assertIs(self.node.build(*args)[0], configured)

    def test_incompatible_paths_do_not_drop_guidance(self):
        for sampler, prefix, use_ref, steps in (
                (self.multi, 0, True, 8), (self.euler, 4, True, 8),
                (KSampler(reference.euler, inpaint_options={'random': True}), 3, False, 8),
                (KSampler(reference.euler, extra_options={'s_churn': .1}), 3, False, 8),
                (KSampler(lambda: None), 4, False, 8), (self.multi, 6, False, 8),
                (self.multi, -1, False, 8), (self.euler, 8, False, 8),
                (self.euler, 0, False, 0)):
            with self.subTest(prefix=prefix, steps=steps), self.assertRaises(ValueError):
                self.choose(sampler, prefix, use_ref, steps)
        for cfg, prefix, color in [
                (self.phase, 0, False), (self.phase, 3, False),
                (self.native, 0, True), (self.native, 4, True),
                (reference.controls(reference.PHASE, extend_guidance=True), 4, False),
                (reference.controls(legacy=True), 4, False)]:
            args = (*self.data.args(cfg, color), self.choose(self.multi, prefix))
            for call in (self.node.check_lazy_status, self.node.build):
                with self.subTest(prefix=prefix, color=color), self.assertRaises(ValueError):
                    call(*args)

    def test_no_rerun_at_boundary_and_native_callback_offsets(self):
        t = torch.linspace(1., 0., 21)
        sigmas = 12 * t / (1 + 11 * t)
        raw = self.data.raw
        for config in (self.native, self.phase):
            for traced in (False, True):
                selection = self.choose(self.multi, 4, steps=20)
                sample = self.build(config, selection, trace=traced).sampler_function
                args = dict(seed=239472, visited=[])
                seen, events = [], []

                def denoise(x, sigma, seed, visited):
                    self.assertEqual(seed, args['seed'])
                    seen.append((sigma.item(), x.clone()))
                    return raw + .1 * x

                def capture(event):
                    events.append(event['i'])

                with patch.object(bridge, 'write_report') as writer:
                    result = sample(denoise, torch.zeros_like(raw), sigmas, args, capture, True)
                self.assertEqual(events, list(range(20)))
                self.assertEqual([v[0] for v in seen], sigmas[:-1].tolist())
                (suffix, state), = args['visited']
                self.assertTrue(torch.equal(sigmas[4:], suffix))
                self.assertTrue(torch.equal(seen[4][1], state))
                full = self.build(config, self.choose(self.euler, steps=20)).sampler_function
                expected = full(denoise, torch.zeros_like(raw), sigmas, args)
                self.assertTrue(torch.equal(seen[24][1], state))
                self.assertTrue(torch.equal(result, expected + .125))
                if config is self.phase and traced:
                    report = writer.call_args.args[0]
                    self.assertEqual(report['schema'], 'yaw.motion.v16.1')
                    self.assertEqual(report['sampling']['label'], 'eu4-res_multistep-20')
                    self.assertEqual([row['motion_gain'] for row in report['steps']], [.04,.03,.02,.01])
                    self.assertEqual([row['step'] for row in report['native_predictions']], list(range(5,21)))
                    self.assertNotIn('native_trace_incomplete', report)
                    self.assertIn('moving', report['native_predictions'][-1]['phase'])
                    json.dumps(report, allow_nan=False)
                else:
                    writer.assert_not_called()

    def test_schedule_checks_and_no_callback(self):
        sample = self.build(self.native, self.choose(self.multi, 4)).sampler_function
        x = torch.zeros((1, 1, 6))
        args = dict(seed=239472, visited=[])
        for sigmas in [torch.linspace(1., 0., 8), torch.linspace(1., .1, 9),
                       torch.ones(9), torch.zeros(9), torch.full((9,), float('nan'))]:
            with self.assertRaises(ValueError):
                sample(None, x, sigmas, args)
        self.assertFalse(args['visited'])
        sigmas = torch.linspace(1., 0., 9)
        result = sample(lambda x, sigma, **kw: x, x, sigmas, args, disable=True)
        self.assertTrue(torch.equal(result, x + .125))
        self.assertEqual(len(args['visited']), 1)

    def test_trace_is_observational_and_local_to_the_run(self):
        with TemporaryDirectory() as tmp:
            cfg = self.choose(self.euler)
            sampler = self.build(self.phase, cfg, trace=True).sampler_function
            folder = SimpleNamespace(get_output_directory=lambda: tmp)
            with patch.dict(sys.modules, folder_paths=folder):
                sigmas = torch.linspace(1., 0., 9)
                def model(x, sigma, **kw):
                    return self.data.raw + .05 * x
                for seed in (1, 2):
                    result = sampler(model, self.data.raw.clone(), sigmas, {"seed": seed})
                    plain = self.build(self.phase, cfg).sampler_function
                    self.assertTrue(torch.equal(result, plain(model, self.data.raw.clone(), sigmas)))
            traces = [json.loads(f.read_text()) for f in (Path(tmp)/'WanH3_v16').glob('*.json')]
            self.assertEqual(sorted(row['seed'] for row in traces), [1, 2])
            for row in traces:
                self.assertEqual(len(row['steps']), 8)
                self.assertEqual(row['native_predictions'], [])
                self.assertEqual(sum(step['phase_applied'] for step in row['steps']), 4)

    def test_trial_names(self):
        def names(cfg):
            motion, structure, temporal, timing = self.phase
            anchors, = bridge.v7.H3Experiment().build('Semantic only', 'Semantic only', 4, 4)
            return bridge.H3TrialNames().build(cfg.use_ref, False, False, True, False,
                    structure, True, True, anchors, (True, True), temporal, timing, motion, cfg)
        plans = [self.choose(self.euler), self.choose(self.euler, 4),
                 self.choose(self.multi, 4), self.choose(self.multi, 4, steps=20),
                 self.choose(self.euler, ref=True)]
        labels = [names(plan) for plan in plans]
        self.assertEqual(len(set(labels)), len(plans))
        for plan, (ref, out) in zip(plans, labels):
            self.assertTrue(ref.startswith("WanH3_v16/"))
            self.assertTrue(ref.endswith(plan.label + '_reference'))
            self.assertEqual(out.removesuffix('_H3'), ref.removesuffix('_reference'))
            self.assertLess(len(ref), 227)


if __name__ == "__main__":
    unittest.main()
