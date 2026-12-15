"""CPU sampler regression tests. No ComfyUI server or model weights required."""
import sys
import unittest
from itertools import product
from types import ModuleType, SimpleNamespace

import torch

if __package__:
    from . import yaw_wan_h3_trajectory_v07 as bridge
else:
    import yaw_wan_h3_trajectory_v07 as bridge


def sigmas(count):
    # BasicScheduler "simple" on H3's shift-12 discrete flow table.
    t = torch.arange(1, 1001, dtype=torch.float32) / 1000
    table = 12 * t / (1 + 11 * t)
    return torch.tensor([table[-1 - int(i * (1000 / count))] for i in range(count)] + [0.])


def euler(model, x, sigmas, extra_args=None, callback=None, disable=None):
    for index, (s, following) in enumerate(zip(sigmas, sigmas[1:])):
        denoised = model(x, s.expand(x.shape[0]), **(extra_args or {}))
        if callback:
            callback({"x": x, "denoised": denoised, "i": index})
        x = x + (following - s) * (x - denoised) / s
    return x


class GuidanceTests(unittest.TestCase):
    def setUp(self):
        # The first three channels are RGB. A vertical gray ramp in H3 and
        # horizontal red-shifted ramp in the guide separate layout from color.
        self.video = torch.zeros(1, 24, 7, 12, 16)
        self.video[:, :3] = torch.linspace(-.2, .2, 12).view(12, 1)
        audio = torch.linspace(-1, 1, 32 * 2 * 37).reshape(1, 32, 2, 37)
        self.av = {"samples": SimpleNamespace(is_nested=True, unbind=lambda: (self.video, audio))}
        self.raw = torch.cat((self.video.flatten(), audio.flatten())).view(1, 1, -1)
        guide = torch.zeros(1, 24, 7, 6, 8)
        guide[:, :3] = torch.linspace(-.3, .3, 8)
        guide[:, 0] += .2
        self.guide = {"samples": guide}

        comfy = ModuleType("comfy")
        comfy.samplers = SimpleNamespace(ksampler=lambda name: {"euler": euler}[name], KSAMPLER=lambda fn: fn)
        comfy.latent_formats = SimpleNamespace(
            MiniMaxH3Video=SimpleNamespace(latent_rgb_factors=torch.eye(24, 3).tolist()))
        comfy.k_diffusion = ModuleType("comfy.k_diffusion")
        comfy.k_diffusion.sampling = SimpleNamespace(sample_euler=euler)
        modules = {
            "comfy": comfy, "comfy.samplers": comfy.samplers, "comfy.latent_formats": comfy.latent_formats,
            "comfy.k_diffusion": comfy.k_diffusion, "comfy.k_diffusion.sampling": comfy.k_diffusion.sampling,
        }
        # Only restore Comfy imports. Torch lazily registers global kernels
        # during the first assert_close and those imports must survive.
        for name, value in modules.items():
            if name in sys.modules:
                self.addCleanup(sys.modules.__setitem__, name, sys.modules[name])
            else:
                self.addCleanup(sys.modules.pop, name, None)
            sys.modules[name] = value

    def sample(self, profile, color=False, coverage=(True, True), trace=False, count=8, legacy=False):
        if legacy:
            first, last = coverage
            self.assertEqual(first, last)
            fn, = bridge.v6.H3Guidance().build(self.av, self.guide, color, profile == "Standard",
                                               .35, .25, 4, first, profile == "Strong")
        else:
            fn, = bridge.H3Guidance().build(self.av, self.guide, color, profile, .35, coverage, .25, 4, trace)
        events = []
        original = self.raw.clone()
        out = fn(lambda x, s: self.raw, torch.zeros_like(self.raw), sigmas(count), callback=events.append)
        self.assertEqual([e["i"] for e in events], list(range(count)))
        predicted = torch.stack([e["denoised"] for e in events])
        states = torch.stack([e["x"] for e in events] + [out])
        self.assertTrue(torch.equal(self.raw, original))
        self.assertTrue(torch.equal(predicted[-1], original))
        cut = self.video.numel()
        self.assertTrue(torch.equal(predicted[..., cut:], original[..., cut:].expand_as(predicted[..., cut:])))
        return (predicted[..., :cut].reshape(count, *self.video.shape), states)

    def test_legacy_profiles_are_bitwise_equal_to_v06(self):
        for profile, color, extend in product(("Off", "Standard", "Strong"), (False, True), (False, True)):
            with self.subTest(profile=profile, color=color, extend=extend):
                args = profile, color, (extend, extend)
                expected = self.sample(*args, legacy=True)
                actual = self.sample(*args)
                for old, new in zip(expected, actual):
                    self.assertTrue(torch.equal(old, new))

    def test_first_and_last_coverage_are_independent_for_both_guides(self):
        for profile, color in product(bridge.PROFILES, (False, True)):
            full, baseline = self.sample(profile, color)
            for first, last in ((True, False), (False, True), (False, False)):
                with self.subTest(profile=profile, color=color, first=first, last=last):
                    coverage, = bridge.H3Coverage().build(first, last)
                    result, states = self.sample(profile, color, coverage)
                    torch.testing.assert_close(result[:, :, :, 1:-1], full[:, :, :, 1:-1])
                    cut = self.video.numel()
                    self.assertTrue(torch.equal(states[..., cut:], baseline[..., cut:]))
                    for index, enabled in ((0, first), (-1, last)):
                        plane = result[:, :, :, index]
                        if enabled:
                            torch.testing.assert_close(plane, full[:, :, :, index])
                        delta = plane - self.video[:, :, index]
                        mean = delta.mean((-2, -1)).abs().max()
                        ramp = delta[..., 8:].mean((-2, -1)) - delta[..., :8].mean((-2, -1))
                        self.assertEqual(mean.item() > 1e-5, enabled and color)
                        self.assertEqual(ramp.abs().max().item() > 1e-5, enabled and profile != "Off")

    def test_step_weights_and_euler_state_changes(self):
        schedule = sigmas(8)
        hold, _ = self.sample("Hold")
        residual = (hold[0] - self.video) / .65
        self.assertGreater(residual.abs().mean().item(), 0)
        for profile, weights in (("Strong", [.65 * (1 - i / 6) for i in range(6)] + [0., 0.]),
                                 ("Hold", [.65] * 7 + [0.])):
            predicted, states = self.sample(profile)
            for i, weight in enumerate(weights):
                with self.subTest(profile=profile, step=i + 1):
                    torch.testing.assert_close(predicted[i] - self.video, residual * weight)
                    # Compare with an uncorrected Euler step from the exact same incoming state.
                    a, b = schedule[i:i+2]
                    base = states[i] + (b - a) * (states[i] - self.raw) / a
                    observed = states[i+1] - base
                    self.assertEqual(torch.count_nonzero(observed[..., self.video.numel():]), 0)
                    change = observed[..., :self.video.numel()].reshape_as(self.video)
                    torch.testing.assert_close(change, residual * weight * (1 - b / a), atol=1e-7, rtol=1e-5)
                    if i == 6:
                        self.assertAlmostEqual((change.norm() / residual.norm()).item(),
                                               .65 * 4 / 19 if profile == "Hold" else 0., places=6)
        for count in (1, 2, 5, 11):
            self.assertEqual(bridge._weights("Hold", .1, 1, count), [.65] * (count - 1) + [0.])
            self.sample("Hold", count=count)

    def test_trace_has_actual_schedule_coefficients_and_does_not_change_sampling(self):
        for profile, n in (("Strong", 6), ("Hold", 7)):
            with self.assertNoLogs(level="INFO"):
                plain = self.sample(profile)
            with self.assertLogs(level="INFO") as captured:
                traced = self.sample(profile, trace=True)
            for a, b in zip(plain, traced):
                self.assertTrue(torch.equal(a, b))
            lines = [r.getMessage() for r in captured.records]
            self.assertEqual(len(lines), n + 1)
            self.assertIn("0.76%", lines[0])
            self.assertTrue(lines[0].endswith("13.68% 0.00%" if profile == "Hold" else "0.00% 0.00%"))
            predicted, _ = traced
            for i, line in enumerate(lines[1:]):
                self.assertIn(f"step {i+1} ", line)
                change = (predicted[i] - self.video)[:, :3]
                # Our fixture's RGB proxy maps a pure luma correction equally onto R/G/B.
                a, b = sigmas(8)[i:i+2]
                expected = change.abs().mean().item() * (1 - float(b) / float(a))
                self.assertAlmostEqual(float(line.split()[-1]), expected, delta=1e-7)

    def test_lazy_loading_and_plain_euler_fallback(self):
        node = bridge.H3Guidance()
        for profile, color, gain, strength, steps in product(
                bridge.PROFILES, (False, True), (0., .35), (0., .25), (0, 4)):
            args = (color, profile, gain, (True, False), strength, steps, True)
            active = (color and gain > 0) or profile in ("Strong", "Hold") or (
                profile == "Standard" and strength > 0 and steps > 0)
            with self.subTest(args=args):
                self.assertEqual(node.check_lazy_status(self.av, None, *args), ["guide_latent"] if active else [])
                self.assertEqual(node.check_lazy_status(self.av, self.guide, *args), [])
                fn, = node.build(self.av, self.guide if active else None, *args)
                self.assertEqual(fn is euler, not active)


if __name__ == "__main__":
    unittest.main()
