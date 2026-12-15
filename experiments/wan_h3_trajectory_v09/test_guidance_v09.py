"""CPU checks for the early motion correction and the original v0.8 sampler."""
import sys
import unittest
from itertools import product
from types import ModuleType, SimpleNamespace

import torch

if __package__:
    from . import yaw_wan_h3_trajectory_v09 as bridge
else:
    import yaw_wan_h3_trajectory_v09 as bridge


def timing(enabled=True, gain=.05, steps=3, anchors=False):
    return bridge.H3Timing().build(anchors, enabled, anchors, "68", 1, 4, gain, steps)[0]


def to_d(x, sigma, denoised):
    return (x - denoised) / sigma


def euler(model, x, sigmas, extra_args=None, callback=None, disable=None):
    for i, (s, following) in enumerate(zip(sigmas, sigmas[1:])):
        prediction = model(x, s.expand(x.shape[0]), **(extra_args or {}))
        if callback:
            callback({"i": i, "x": x, "denoised": prediction, "sigma": s, "sigma_hat": s})
        x = x + to_d(x, s, prediction) * (following - s)
    return x


class EarlyGuidanceTests(unittest.TestCase):
    def setUp(self):
        # A moving stripe with a delayed counterpart and unequal spatial resolutions.
        phase = torch.arange(37).view(37, 1, 1) * .21
        stripe = torch.cos(torch.arange(10) * .6 - phase).expand(1, 24, 37, 6, 10)
        self.guide = {"samples": stripe.contiguous()}
        self.video = torch.repeat_interleave(stripe.roll(4, 2), 2, -2).repeat_interleave(2, -1)
        audio = torch.linspace(-1, 1, 32 * 2 * 207).reshape(1, 32, 2, 207)
        self.av = {"samples": SimpleNamespace(is_nested=True, unbind=lambda: (self.video, audio))}
        self.raw = torch.cat([self.video.flatten(), audio.flatten()]).reshape(1, 1, -1)
        self.cut = self.video.numel()

        comfy = ModuleType("comfy")
        comfy.samplers = SimpleNamespace(KSAMPLER=lambda fn: fn, ksampler=lambda name: {"euler": euler}[name])
        comfy.latent_formats = SimpleNamespace(
            MiniMaxH3Video=SimpleNamespace(latent_rgb_factors=torch.eye(24, 3).tolist()))
        comfy.k_diffusion = ModuleType("comfy.k_diffusion")
        comfy.k_diffusion.sampling = SimpleNamespace(
            sample_euler=euler, to_d=to_d, trange=lambda n, **kwargs: range(n))
        # Restore only these imports. Torch can register additional modules during the test.
        for key, val in {"comfy": comfy, "comfy.samplers": comfy.samplers,
                         "comfy.latent_formats": comfy.latent_formats, "comfy.k_diffusion": comfy.k_diffusion,
                         "comfy.k_diffusion.sampling": comfy.k_diffusion.sampling}.items():
            if key in sys.modules:
                self.addCleanup(sys.modules.__setitem__, key, sys.modules[key])
            else:
                self.addCleanup(sys.modules.pop, key, None)
            sys.modules[key] = val

    def sample(self, plan, temporal=True, profile="Off", color=False, coverage=(True, True),
               context=24, steps=8, trace=False):
        regular, = bridge.v8.H3Temporal().build(temporal, .65, context)
        args = self.av, self.guide, color, profile, .35, coverage, .25, 4, trace, regular
        if plan is None:
            sampler, = bridge.v8.H3Guidance().build(*args)
        else:
            sampler, = bridge.H3Guidance().build(*args, plan)
        t = torch.linspace(1., 0., steps + 1)
        sigmas = 12 * t / (1 + 11 * t)
        calls, events = [], []
        initial, guide = self.raw.clone(), self.guide["samples"].clone()

        def predict(x, sigma, seed):
            # Constant prediction isolates the sampler from feedback through a model.
            self.assertEqual(seed, 239471)
            calls.append(sigma.item())
            return self.raw

        final = sampler(predict, torch.zeros_like(self.raw), sigmas, extra_args={"seed": 239471},
                        callback=events.append, disable=True)
        self.assertEqual(calls, sigmas[:-1].tolist())
        self.assertEqual([e["i"] for e in events], list(range(steps)))
        self.assertTrue(torch.equal(self.raw, initial))
        self.assertTrue(torch.equal(self.guide["samples"], guide))
        predictions = torch.stack([e["denoised"] for e in events])
        states = torch.stack([e["x"] for e in events] + [final])
        self.assertTrue(torch.equal(predictions[-1], initial))
        self.assertTrue(torch.isfinite(states).all())
        return predictions, states, sigmas

    def test_disabled_or_zero_gain_matches_v08_bitwise(self):
        for profile, color, temporal in product(bridge.v8.v7.PROFILES, (False, True), (False, True)):
            with self.subTest(profile=profile, color=color, temporal=temporal):
                args = temporal, profile, color, (False, True)
                old = self.sample(None, *args)
                for plan in (timing(False), timing(gain=0., anchors=True)):
                    actual = self.sample(plan, *args)
                    for a, b in zip(old, actual):
                        self.assertTrue(torch.equal(a, b))

    def test_state_correction_has_requested_gain_before_and_after_temporal_toggle(self):
        for regular, context in product((False, True), (12, 24)):
            with self.subTest(regular=regular, context=context):
                # Compute the expected residual from the color/layout prediction before
                # the regular temporal correction. Measuring each increment removes carry-over.
                args = "Hold", True, (True, True), context
                layout, _, _ = self.sample(None, False, *args)
                pred, states, sigmas = self.sample(timing(), regular, *args)
                band, weights = bridge.v8._filters(37, slice(None), context, "cpu")
                target = bridge.v8._motion(self.guide["samples"], (6, 10), band, weights)
                activity = bridge.v8._activity(target, weights)
                for i, gain in enumerate((.05, .05 * 2 / 3, .05 / 3, 0., 0., 0., 0., 0.)):
                    expected = states[i] + to_d(states[i], sigmas[i], pred[i]) * (sigmas[i+1] - sigmas[i])
                    if gain:
                        clean = layout[i, ..., :self.cut].reshape_as(self.video)
                        delta = bridge.v8._correction(clean, target, activity, band, weights)
                        self.assertGreater(delta.abs().max().item(), .01)
                        expected[..., :self.cut].reshape_as(self.video).add_(delta, alpha=gain)
                    torch.testing.assert_close(states[i+1], expected, atol=3e-7, rtol=1e-6)

    def test_early_motion_preserves_predictions_and_audio_for_every_profile(self):
        for profile, color in product(bridge.v8.v7.PROFILES, (False, True)):
            with self.subTest(profile=profile, color=color):
                before, base, _ = self.sample(None, True, profile, color)
                after, guided, _ = self.sample(timing(anchors=True), True, profile, color)
                torch.testing.assert_close(before, after, atol=1e-6, rtol=1e-6)
                self.assertFalse(torch.equal(base[1], guided[1]))
                self.assertTrue(torch.equal(base[..., self.cut:], guided[..., self.cut:]))

    def test_early_only_respects_coverage_and_releases_final_prediction(self):
        for first, last in product((False, True), repeat=2):
            with self.subTest(first=first, last=last):
                base_pred, base, _ = self.sample(None, False)
                pred, states, _ = self.sample(timing(), False, coverage=(first, last))
                self.assertTrue(torch.equal(pred, base_pred))
                delta = (states[1] - base[1])[..., :self.cut].reshape_as(self.video)
                self.assertGreater(delta[:, :, 1:-1].abs().max().item(), .001)
                for i, active in ((0, first), (-1, last)):
                    self.assertEqual(delta[:, :, i].abs().max().item() > 1e-6, active)
        for a, b in zip(self.sample(timing(), False, steps=1), self.sample(None, False, steps=1)):
            self.assertTrue(torch.equal(a, b))

    def test_lazy_guide_only_for_active_sampler_controls(self):
        node = bridge.H3Guidance()
        for early, gain, regular, anchor in product((False, True), (0., .05), (False, True), (False, True)):
            with self.subTest(early=early, gain=gain, regular=regular, anchor=anchor):
                temporal, = bridge.v8.H3Temporal().build(regular, .65, 24)
                args = False, "Off", .35, (True, True), .25, 4, False, temporal, timing(early, gain, anchors=anchor)
                needs_guide = regular or (early and gain > 0)
                self.assertEqual(node.check_lazy_status(self.av, None, *args), ["guide_latent"] if needs_guide else [])
                self.assertEqual(node.check_lazy_status(self.av, self.guide, *args), [])
                if not needs_guide:
                    self.assertEqual(node.build(self.av, None, *args), (euler,))

    def test_static_guide_has_no_early_motion(self):
        guide = self.guide["samples"]
        self.guide["samples"] = guide[:, :, :1].expand_as(guide).contiguous()
        for a, b in zip(self.sample(timing(), False), self.sample(None, False)):
            torch.testing.assert_close(a, b, atol=2e-7, rtol=1e-6)


if __name__ == "__main__":
    unittest.main()
