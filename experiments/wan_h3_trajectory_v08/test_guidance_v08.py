"""CPU tests for H3 temporal guidance with deterministic, moving video latents."""
import sys
import unittest
from itertools import product
from types import ModuleType, SimpleNamespace

import torch
from torch.nn import functional as F

if __package__:
    from . import yaw_wan_h3_trajectory_v08 as bridge
else:
    import yaw_wan_h3_trajectory_v08 as bridge


def euler(model, x, sigmas, extra_args=None, callback=None, disable=None):
    for i, (s, following) in enumerate(zip(sigmas, sigmas[1:])):
        clean = model(x, s.expand(x.shape[0]), **(extra_args or {}))
        if callback:
            callback({"i": i, "denoised": clean, "x": x})
        x = x + (following - s) * (x - clean) / s
    return x


def temporal(enabled=True, strength=.65, context_frames=24):
    return bridge.H3Temporal().build(enabled, strength, context_frames)[0]


def moving_light(height, width, delay):
    # 37 H3 groups on the 124-frame timeline, with one short group per five.
    start = torch.tensor(([1, 4, 4, 4, 4] * 8)[:37]).cumsum(0)
    time = (start - delay).view(37, 1, 1)
    y = torch.linspace(-1, 1, height).view(1, height, 1)
    x = torch.linspace(-1, 1, width).view(1, 1, width)
    cx = .65 * torch.sin(time * .07)
    cy = .45 * torch.cos(time * .07)
    light = torch.exp(-7 * ((x - cx).square() + (y - cy).square()))
    return light.expand(1, 24, 37, height, width).contiguous()


class TemporalSamplerTests(unittest.TestCase):
    def setUp(self):
        self.video = moving_light(12, 20, 12)
        self.guide = {"samples": moving_light(6, 10, 0)}
        audio = torch.linspace(-1, 1, 32 * 2 * 207).reshape(1, 32, 2, 207)
        self.av = {"samples": SimpleNamespace(is_nested=True, unbind=lambda: (self.video, audio))}
        self.raw = torch.cat((self.video.flatten(), audio.flatten())).view(1, 1, -1)
        comfy = ModuleType("comfy")
        comfy.samplers = SimpleNamespace(ksampler=lambda name: {"euler": euler}[name], KSAMPLER=lambda fn: fn)
        comfy.latent_formats = SimpleNamespace(
            MiniMaxH3Video=SimpleNamespace(latent_rgb_factors=torch.eye(24, 3).tolist()))
        comfy.k_diffusion = ModuleType("comfy.k_diffusion")
        comfy.k_diffusion.sampling = SimpleNamespace(sample_euler=euler)
        for name, mod in {"comfy": comfy, "comfy.samplers": comfy.samplers,
                          "comfy.latent_formats": comfy.latent_formats, "comfy.k_diffusion": comfy.k_diffusion,
                          "comfy.k_diffusion.sampling": comfy.k_diffusion.sampling}.items():
            if name in sys.modules:
                self.addCleanup(sys.modules.__setitem__, name, sys.modules[name])
            else:
                self.addCleanup(sys.modules.pop, name, None)
            sys.modules[name] = mod

    def sample(self, plan, profile="Off", color=False, coverage=(True, True), trace=False, count=8):
        args = self.av, self.guide, color, profile, .35, coverage, .25, 4, trace
        if plan is None:
            sampler, = bridge.v7.H3Guidance().build(*args)
        else:
            sampler, = bridge.H3Guidance().build(*args, plan)
        # Standard H3 eight-step schedule, with shortened schedules for edge cases.
        t = torch.linspace(1., 0., count + 1)
        sigmas = 12 * t / (1 + 11 * t)
        initial = self.raw.clone()
        target = self.guide["samples"].clone()
        events, calls = [], []

        def predict(x, sigma, seed):
            self.assertEqual(seed, 9321)
            calls.append(sigma.item())
            return self.raw

        out = sampler(predict, torch.zeros_like(self.raw), sigmas, extra_args={"seed": 9321}, callback=events.append)
        self.assertEqual(calls, sigmas[:-1].tolist())
        self.assertEqual([e["i"] for e in events], list(range(count)))
        self.assertTrue(torch.equal(initial, self.raw))
        self.assertTrue(torch.equal(target, self.guide["samples"]))
        predicted = torch.stack([e["denoised"] for e in events])
        states = torch.stack([e["x"] for e in events] + [out])
        self.assertTrue(torch.equal(predicted[-1], initial))
        cut = self.video.numel()
        self.assertTrue(torch.equal(predicted[..., cut:], initial[..., cut:].expand_as(predicted[..., cut:])))
        self.assertTrue(torch.isfinite(states).all())
        return predicted[..., :cut].reshape(count, *self.video.shape), states

    def test_disabled_and_zero_strength_match_v07_bitwise(self):
        for profile, color in product(bridge.v7.PROFILES, (False, True)):
            with self.subTest(profile=profile, color=color):
                args = profile, color, (False, True)
                prior = self.sample(None, *args)
                for plan in (temporal(False), temporal(True, 0.)):
                    for old, new in zip(prior, self.sample(plan, *args)):
                        self.assertTrue(torch.equal(old, new))

    def test_temporal_alone_corrects_delayed_motion_through_penultimate_step(self):
        guided, states = self.sample(temporal())
        original, baseline = self.sample(None)
        self.assertFalse(torch.equal(states[1:-1], baseline[1:-1]))
        self.assertTrue(torch.equal(states[..., self.video.numel():], baseline[..., self.video.numel():]))
        self.assertFalse(torch.equal(guided[-2], original[-2]))
        target = self.guide["samples"][:, :3]
        def error(x):
            return (F.avg_pool3d(x[:, :3], (1, 2, 2)) - target).square().mean().item()
        self.assertLess(error(guided[-2]), error(original[-2]))
        # With one prediction, there is no penultimate step or correction.
        one, _ = self.sample(temporal(), count=1)
        self.assertTrue(torch.equal(one[0], self.video))

    def test_temporal_composes_with_color_and_each_structure_profile(self):
        for profile, color in product(bridge.v7.PROFILES, (False, True)):
            with self.subTest(profile=profile, color=color):
                baseline, _ = self.sample(None, profile, color)
                guided, _ = self.sample(temporal(), profile, color)
                self.assertFalse(torch.equal(baseline[:-1], guided[:-1]))
                if profile != "Off" or color:
                    alone, _ = self.sample(temporal())
                    self.assertFalse(torch.equal(guided[:-1], alone[:-1]))

    def test_temporal_respects_independent_coverage(self):
        for first, last in product((False, True), repeat=2):
            with self.subTest(first=first, last=last):
                guided, _ = self.sample(temporal(), coverage=(first, last))
                delta = guided[:-1] - self.video
                self.assertGreater(delta[:, :, :, 1:-1].abs().max().item(), 0)
                for index, enabled in ((0, first), (-1, last)):
                    self.assertEqual(delta[:, :, :, index].abs().max().item() > 1e-6, enabled)

    def test_static_reference_leaves_motion_alone(self):
        guide = self.guide["samples"]
        self.guide["samples"] = guide[:, :, :1].expand_as(guide).contiguous()
        for profile in ("Off", "Hold"):
            with self.subTest(profile=profile):
                for old, new in zip(self.sample(None, profile), self.sample(temporal(), profile)):
                    torch.testing.assert_close(old, new, atol=2e-6, rtol=1e-5)

    def test_lazy_guide_and_plain_euler(self):
        node = bridge.H3Guidance()
        for enabled, gain, color, profile in product((True, False), (0., .65), (False, True), ("Off", "Hold")):
            with self.subTest(enabled=enabled, gain=gain, color=color, profile=profile):
                args = color, profile, .35, (True, True), .25, 4, False, temporal(enabled, gain)
                active = (enabled and gain > 0) or color or profile != "Off"
                self.assertEqual(node.check_lazy_status(self.av, None, *args), ["guide_latent"] if active else [])
                self.assertEqual(node.check_lazy_status(self.av, self.guide, *args), [])
                if not active:
                    self.assertEqual(node.build(self.av, None, *args), (euler,))

    def test_trace_does_not_change_predictions_or_states(self):
        with self.assertNoLogs(level="INFO"):
            plain = self.sample(temporal(), "Hold")
        with self.assertLogs(level="INFO") as trace:
            traced = self.sample(temporal(), "Hold", trace=True)
        self.assertTrue(any("temporal" in line.lower() for line in trace.output))
        for a, b in zip(plain, traced):
            self.assertTrue(torch.equal(a, b))


if __name__ == "__main__":
    unittest.main()
