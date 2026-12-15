"""CPU regression checks for the three independent v0.3 options."""
import sys
import unittest
from pathlib import Path
from types import ModuleType, SimpleNamespace
from unittest.mock import patch

import torch

if __package__:
    from ..wan_h3_trajectory import yaw_wan_h3_trajectory as baseline
    from ..wan_h3_trajectory.test_trajectory import euler
    from . import yaw_wan_h3_trajectory_v03 as bridge
else:
    import yaw_wan_h3_trajectory_v03 as bridge
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "wan_h3_trajectory"))
    import yaw_wan_h3_trajectory as baseline
    from test_trajectory import euler
    sys.path.pop(0)


class LateHighTests(unittest.TestCase):
    def test_one_more_high_evaluation_keeps_handoff(self):
        sigmas = torch.tensor([1., 0.979732, 0.95254, 0.914468, 0.857357])
        build = bridge.LateHighSigma().build
        self.assertIs(build(sigmas, False)[0], sigmas)
        result, = build(sigmas, True)
        self.assertTrue(torch.equal(result[:-2], sigmas[:-1]))
        self.assertEqual(result[-1], sigmas[-1])
        self.assertAlmostEqual(result[-2].item(), 0.876)
        self.assertTrue(torch.all(result[:-1] > 0.875))
        narrow, = build(torch.tensor([1., 0.8752, 0.86]), True)
        self.assertTrue(0.875 < narrow[-2] < 0.8752)
        with self.assertRaises(ValueError):
            build(torch.tensor([1., 0.9, 0.0]), True)


class GuideTests(unittest.TestCase):
    def setUp(self):
        rng = torch.Generator().manual_seed(537)
        self.guide = torch.randn(1, 24, 37, 6, 10, generator=rng)
        self.video = torch.zeros_like(self.guide)
        self.audio = torch.randn(1, 32, 2, 207, generator=rng)
        self.av = {"samples": SimpleNamespace(is_nested=True, unbind=lambda: (self.video, self.audio))}
        self.confidence = torch.rand(1, 1, 21, 12, 20, generator=rng)
        self.ref = {"kind": "video_audio", "latent": self.guide, "audio_latent": self.audio}
        self.image = {"kind": "image", "latent": self.guide[:, :, :1]}
        self.positive = [[None, {"minimax_refs": [self.image, self.ref]}]]
        self.x = torch.cat((self.video.flatten(), self.audio.flatten())).view(1, 1, -1)
        self.sigmas = torch.tensor([1., .97, .91, .7, .5, 0.])

    def build(self, motion, adaptive, strength=.3, seed=765):
        comfy = ModuleType("comfy")
        comfy.samplers = SimpleNamespace(ksampler=lambda name: euler, KSAMPLER=lambda fn: fn)
        modules = {"comfy": comfy, "comfy.samplers": comfy.samplers,
                   "comfy.k_diffusion": ModuleType("comfy.k_diffusion"),
                   "comfy.k_diffusion.sampling": SimpleNamespace(sample_euler=euler)}
        with patch.dict(sys.modules, modules):
            return bridge.H3TrajectoryEuler().build(
                self.positive, self.av, self.confidence, SimpleNamespace(seed=seed),
                strength, 4, .999, motion, adaptive, 9, .2)

    def test_synthetic_delay_and_static_identity(self):
        path = (torch.arange(37) - 8).clamp_min(0)
        delayed = self.guide.index_select(2, path)
        features = bridge._frame_features(self.guide)
        self.assertTrue(torch.equal(bridge._motion_path(delayed, features, 9), path))
        bounded = bridge._motion_path(delayed, features, 3)
        self.assertTrue(torch.all((bounded - torch.arange(37)).abs() <= 3))
        self.assertTrue(torch.all((bounded.diff() >= 0) & (bounded.diff() <= 2)))
        still = self.guide[:, :, :1].expand_as(self.guide)
        matched = bridge._motion_path(still, bridge._frame_features(still), 9)
        self.assertTrue(torch.equal(matched, torch.arange(37)))

    def test_native_conditioning_is_local_reproducible_and_independent(self):
        self.confidence.fill_(1)
        self.confidence[..., :10] = 0
        original = self.guide.clone()
        rng_state = torch.get_rng_state()
        sampler, positive = self.build(False, True, strength=0)
        self.assertIs(sampler, euler)
        image, ref = positive[0][1]["minimax_refs"]
        self.assertIs(image, self.image)
        self.assertIs(ref["audio_latent"], self.audio)
        self.assertIs(self.positive[0][1]["minimax_refs"][1], self.ref)
        self.assertTrue(torch.equal(original, self.guide))
        updated = ref["latent"]
        self.assertTrue(torch.equal(updated[..., 6:], original[..., 6:]))
        self.assertFalse(torch.equal(updated[..., :4], original[..., :4]))
        for seed in (765, 766):
            _, repeated = self.build(True, True, seed=seed)
            changed = repeated[0][1]["minimax_refs"][1]["latent"]
            self.assertEqual(torch.equal(updated, changed), seed == 765)
        self.assertTrue(torch.equal(torch.get_rng_state(), rng_state))

    def test_all_off_equals_v02_and_motion_follows_the_clean_reference(self):
        path = (torch.arange(37) - 8).clamp_min(0)
        raw = self.x.clone()
        raw[..., :self.video.numel()] = self.guide.index_select(2, path).flatten()

        def predictions(fn):
            events = []
            fn(lambda x, s: raw, self.x, self.sigmas, callback=events.append)
            return torch.stack([event["denoised"] for event in events])

        baseline_args = baseline._guide_tensors(self.positive, self.av, self.confidence)
        expected = predictions(baseline._guided_euler(euler, *baseline_args, self.confidence, .3, 4))
        self.assertFalse(torch.equal(expected[0], raw))
        for motion in (False, True):
            for adaptive in (False, True):
                with self.subTest(motion=motion, adaptive=adaptive):
                    fn, positive = self.build(motion, adaptive)
                    self.assertEqual(positive is self.positive, not adaptive)
                    actual = predictions(fn)
                    self.assertTrue(torch.equal(actual, raw.expand_as(actual) if motion else expected))
                    self.assertTrue(torch.equal(actual[-1], raw))
                    audio = actual[..., self.video.numel():]
                    self.assertTrue(torch.equal(audio, self.audio.flatten().expand_as(audio)))


if __name__ == "__main__":
    unittest.main()
