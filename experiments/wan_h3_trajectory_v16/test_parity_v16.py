"""Compare complete joint H3 Euler trajectories to v0.15 on CPU."""
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

import torch

if __package__:
    from . import yaw_wan_h3_trajectory_v16 as bridge
else:
    import yaw_wan_h3_trajectory_v16 as bridge

# Use the same textured pan, delayed H3 response and stereo data as the v0.15 tests.
with patch.object(sys, "path", [str(Path(__file__).resolve().parents[1] /
                                     "wan_h3_trajectory_v15"), *sys.path]):
    import test_sampler_v15 as reference


class KSampler:
    def __init__(self, sampler_function, extra_options=None, inpaint_options=None):
        self.sampler_function = sampler_function
        self.extra_options = extra_options or {}
        self.inpaint_options = inpaint_options or {}


class EulerParityTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data = reference.SamplerTests()
        cls.addClassCleanup(cls.data.doClassCleanups)
        cls.data.setUpClass()
        cls.enterClassContext(patch.multiple(
            sys.modules["comfy.samplers"], KSAMPLER=KSampler,
            ksampler=lambda name: KSampler({"euler": reference.euler}[name])))

    def sampler(self, config, *, prefix=None, color=False, coverage=(True, True)):
        args = list(self.data.args(config, color, coverage))
        if prefix is None:
            node = reference.bridge.H3Guidance()
        else:
            node = bridge.H3Guidance()
            sampling, steps = bridge.H3Sampling().build(KSampler(reference.euler), False, 8, prefix)
            self.assertEqual(steps, 8)
            args.append(sampling)
        motion, structure, temporal, timing = config
        requested = set()
        if motion.enabled:
            requested.add("wan_images")
        if color or structure != "Off" or temporal.strength or timing.early_gain:
            requested.add("guide_latent")
        self.assertEqual(set(node.check_lazy_status(*args)), requested)
        if "wan_images" in requested:
            args[12] = self.data.images
        if "guide_latent" in requested:
            args[1] = self.data.guide
        self.assertFalse(node.check_lazy_status(*args))
        sampler, = node.build(*args)
        return sampler.sampler_function

    def trajectory(self, sampler):
        t = torch.linspace(1., 0., 9)
        sigmas = 12 * t / (1 + 11 * t)
        states, calls, events = [], [], []

        def model(x, sigma, seed):
            self.assertEqual(seed, 239472)
            calls.append(sigma.item())
            states.append(x.clone())
            # Couple audio and video. Losing either slice at the split affects later calls.
            return self.data.raw + .15 * (x + x.roll(self.data.cut // 2, -1))

        def capture(event):
            events.append(event["i"])
            states.extend(event[k].clone() for k in ("sigma", "sigma_hat", "x", "denoised"))

        initial = self.data.raw.roll(19, -1) * .1
        final = sampler(model, initial, sigmas.clone(), extra_args={"seed": 239472},
                        callback=capture, disable=True)
        self.assertEqual(calls, sigmas[:-1].tolist())
        self.assertEqual(events, list(range(8)))
        self.assertTrue(torch.isfinite(final).all())
        return [*states, final]

    def assert_parity(self, before, after):
        self.assertEqual(len(before), len(after))
        for i, (x, y) in enumerate(zip(before, after)):
            self.assertEqual((x.shape, x.dtype), (y.shape, y.dtype))
            self.assertTrue(torch.equal(x.reshape(-1).view(torch.uint8), y.reshape(-1).view(torch.uint8)),
                            f"Trajectory tensor {i} changed")

    def test_guidance_parity_and_lazy_sources(self):
        controls = reference.controls
        phase = dict(window=60, wide_lookup=True, higher_limit=True, correction_limit=.85)
        off, _, temporal, timing = controls()
        cases = {
            "phase": (controls(reference.PHASE, **phase), {}),
            "half release": (controls(reference.PHASE, motion_release=True, release_strength=.5, **phase), {}),
            "adaptive gesture": (controls(reference.PHASE, gesture=True, adaptive_release=True, **phase), {}),
            "color with H3 pace": (controls(reference.ON, legacy=True, pace="H3 pace"), {"color": True}),
            "structure": ((off, "Standard", temporal, timing), {}),
            "temporal": ((off, "Off", temporal._replace(strength=.65), timing), {}),
            "early timing": ((off, "Off", temporal, timing._replace(early_gain=.015)), {}),
            "combined": (controls(reference.ON, legacy=True), {"color": True, "coverage": (False, False)}),
        }
        for label, (config, kwargs) in cases.items():
            with self.subTest(setting=label):
                original = self.trajectory(self.sampler(config, **kwargs))
                current = self.trajectory(self.sampler(config, prefix=0, **kwargs))
                self.assert_parity(original, current)

    def test_split_after_all_four_phase_updates(self):
        config = reference.controls(reference.PHASE, window=60, wide_lookup=True,
                                    higher_limit=True, correction_limit=.85)
        original = self.trajectory(self.sampler(config))
        split = self.trajectory(self.sampler(config, prefix=4))
        self.assert_parity(original, split)
        # Ensure this fixture really exercises the last update before the handoff.
        # Five snapshots per interval: model input, sigma, sigma_hat, x and prediction.
        sigma, _, x, clean = original[16:20]
        next_state, following_sigma = original[20:22]
        bare = x + reference.to_d(x, sigma, clean) * (following_sigma - sigma)
        cut = self.data.cut
        self.assertFalse(torch.equal(next_state[..., :cut], bare[..., :cut]))
        self.assertTrue(torch.equal(next_state[..., cut:], bare[..., cut:]))


if __name__ == "__main__":
    unittest.main()
