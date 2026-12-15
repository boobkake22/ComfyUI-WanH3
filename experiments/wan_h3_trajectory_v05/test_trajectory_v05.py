"""CPU regression checks for H3 endpoint conditioning and optional guide coverage."""
import importlib.util
import sys
import unittest
from itertools import product
from pathlib import Path
from types import ModuleType, SimpleNamespace
from unittest.mock import Mock, patch

import torch

if __package__:
    from . import yaw_wan_h3_trajectory_v05 as bridge
else:
    import yaw_wan_h3_trajectory_v05 as bridge


def h3_sigmas(steps=8):
    """Comfy simple scheduler over the H3 shift-12 flow table."""
    t = torch.arange(1, 1001, dtype=torch.float32) / 1000
    table = 12 * t / (1 + 11 * t)
    return torch.tensor([table[-1 - int(i * (1000 / steps))] for i in range(steps)] + [0.])


def active_rows(rows, sigma):
    # Comfy's get_area_and_mult tests both bounds inclusively on the raw sigma.
    return [(tokens, meta) for tokens, meta in rows
            if not (sigma > meta.get("timestep_start", 1.) or sigma < meta.get("timestep_end", 0.))]


class EndpointTests(unittest.TestCase):
    def setUp(self):
        self.node = bridge.H3Endpoints()
        self.sigmas = h3_sigmas()
        self.tokens = torch.arange(32.).view(1, 8, 4)
        self.tags = torch.tensor([1, 0, 0, 1, 0, 0, 1, 1])
        self.frames = [{"resolved_frame_index": i, "latent": torch.full((1, 24, 1, 4, 6), v)}
                       for i, v in ((0, .25), (123, -.25))]
        self.meta = {"minimax_token_tags": self.tags, "minimax_keyframes": self.frames,
                     "pooled_output": None, "other": "preserve"}
        self.positive = [[self.tokens, self.meta]]

    def check_row(self, row, signal):
        tokens, meta = row
        self.assertIs(tokens, self.tokens)
        self.assertIs(meta["minimax_token_tags"], self.tags)
        self.assertIsNone(meta["pooled_output"])
        self.assertEqual(meta["other"], "preserve")
        if signal is None:
            self.assertNotIn("minimax_keyframes", meta)
        else:
            self.assertAlmostEqual(meta.get("minimax_visual_cond_noise_aug", .999), signal, places=6)
            self.assertEqual(len(meta["minimax_keyframes"]), 2)
            for frame, source in zip(meta["minimax_keyframes"], self.frames):
                self.assertEqual(frame["resolved_frame_index"], source["resolved_frame_index"])
                self.assertIs(frame["latent"], source["latent"])

    def test_modes_preserve_qwen_features_and_cached_metadata(self):
        # Reuse the same input between modes, as happens with a cached Comfy node.
        for mode, signal in (("Soft", .73), ("Semantic only", None), ("Native", .999)):
            with self.subTest(mode=mode):
                rows, = self.node.build(self.positive, self.sigmas, mode, .73)
                self.assertEqual(len(rows), 1)
                if mode == "Native":
                    self.assertIs(rows, self.positive)
                self.check_row(rows[0], signal)
                self.assertNotIn("timestep_start", rows[0][1])
                self.assertNotIn("timestep_end", rows[0][1])
        self.assertIs(self.positive[0][1], self.meta)
        self.assertIs(self.meta["minimax_keyframes"], self.frames)
        self.assertNotIn("minimax_visual_cond_noise_aug", self.meta)
        self.assertTrue(torch.equal(self.tokens, torch.arange(32.).view_as(self.tokens)))
        self.assertTrue(torch.equal(self.tags, torch.tensor([1, 0, 0, 1, 0, 0, 1, 1])))
        for kf, value in zip(self.frames, (.25, -.25)):
            self.assertTrue(torch.all(kf["latent"] == value))

    def test_semantic_only_removes_visual_rows_even_after_zero_signal(self):
        # A zero signal still injects noise into visual rows. Semantic only
        # must drop those rows while keeping any separate audio guide.
        sound = torch.ones(1, 32, 2, 4)
        mixed = {**self.frames[0], "audio_latent": sound}
        source = [[self.tokens, {**self.meta, "minimax_keyframes": [mixed, self.frames[1]]}]]
        soft, = self.node.build(source, self.sigmas, "Soft", 0.)
        self.check_row(soft[0], 0.)
        released, = self.node.build(soft, self.sigmas, "Semantic only", .85)
        tokens, meta = released[0]
        self.assertIs(tokens, self.tokens)
        self.assertNotIn("minimax_visual_cond_noise_aug", meta)
        remaining, = meta["minimax_keyframes"]
        self.assertNotIn("latent", remaining)
        self.assertIs(remaining["audio_latent"], sound)
        self.assertEqual(remaining["resolved_frame_index"], 0)
        self.assertIs(mixed["latent"], self.frames[0]["latent"])
        self.check_row(soft[0], 0.)

    def test_scheduled_release_at_each_euler_evaluation(self):
        schedule = self.sigmas.clone()
        rows, = self.node.build(self.positive, self.sigmas, "Scheduled", .73)
        signals = (.999, .999, .90, .75, .50, None, None, None)
        for i, (sigma, signal) in enumerate(zip(schedule[:-1], signals)):
            with self.subTest(step=i):
                active = active_rows(rows, sigma)
                self.assertEqual(len(active), 1)
                self.check_row(active[0], signal)
        self.assertTrue(torch.equal(self.sigmas, schedule))
        self.assertEqual(set(self.meta), {"minimax_token_tags", "minimax_keyframes", "pooled_output", "other"})
        self.check_row(self.positive[0], .999)

    def test_no_gaps_or_double_coverage_with_multiple_original_entries(self):
        second = self.tokens + 1
        original = self.positive + [[second, {**self.meta, "other": "second"}]]
        for steps in (4, 7, 8, 9, 20):
            sigmas = h3_sigmas(steps)
            rows, = self.node.build(original, sigmas, "Scheduled", .73)
            for index, sigma in enumerate(sigmas[:-1]):
                with self.subTest(steps=steps, index=index):
                    active = active_rows(rows, sigma)
                    self.assertEqual(len(active), 2)
                    self.assertEqual({id(t): m["other"] for t, m in active},
                                     {id(self.tokens): "preserve", id(second): "second"})

    def test_scheduled_rejects_ambiguous_or_invalid_ranges(self):
        for key in ("start_percent", "end_percent", "clip_start_percent", "clip_end_percent",
                    "timestep_start", "timestep_end"):
            with self.subTest(key=key), self.assertRaises(ValueError):
                self.node.build([[self.tokens, {**self.meta, key: .5}]], self.sigmas, "Scheduled", .8)
        for values in ([1.], [1., .9, .9, 0.], [1., .7, .8, 0.], [1., float("nan"), 0.]):
            with self.subTest(values=values), self.assertRaises(ValueError):
                self.node.build(self.positive, torch.tensor(values), "Scheduled", .8)
        # Distinct floats with no representable midpoint would activate both rows.
        adjacent = torch.nextafter(torch.tensor(1.), torch.tensor(0.))
        with self.assertRaises(ValueError):
            self.node.build(self.positive, torch.tensor([1., adjacent, 0.]), "Scheduled", .8)


def euler(model, x, sigmas, extra_args=None, callback=None, disable=None):
    for i, (sigma, next_sigma) in enumerate(zip(sigmas, sigmas[1:])):
        denoised = model(x, sigma.expand(x.shape[0]), **(extra_args or {}))
        if callback is not None:
            callback({"i": i, "x": x, "denoised": denoised, "sigma": sigma, "sigma_hat": sigma})
        x = x + (next_sigma - sigma) * (x - denoised) / sigma
    return x


V04_PATH = Path(__file__).resolve().parents[1] / "wan_h3_trajectory_v04" / "yaw_wan_h3_trajectory_v04.py"


class CoverageTests(unittest.TestCase):
    def setUp(self):
        comfy = ModuleType("comfy")
        comfy.samplers = SimpleNamespace(ksampler=Mock(return_value=euler), KSAMPLER=lambda fn: fn)
        comfy.latent_formats = SimpleNamespace(
            MiniMaxH3Video=SimpleNamespace(latent_rgb_factors=torch.eye(24, 3).tolist()))
        comfy.k_diffusion = ModuleType("comfy.k_diffusion")
        comfy.k_diffusion.sampling = SimpleNamespace(sample_euler=euler)
        self.modules = {"comfy": comfy, "comfy.samplers": comfy.samplers,
                        "comfy.latent_formats": comfy.latent_formats, "comfy.k_diffusion": comfy.k_diffusion,
                        "comfy.k_diffusion.sampling": comfy.k_diffusion.sampling}
        self.video = torch.zeros(1, 24, 7, 12, 16)
        self.video[:, :3] = torch.linspace(-.2, .2, 12).reshape(1, 1, 1, 12, 1)
        audio = torch.linspace(-1, 1, 32 * 2 * 37).reshape(1, 32, 2, 37)
        self.av = {"samples": SimpleNamespace(is_nested=True, unbind=lambda: (self.video, audio))}
        self.raw = torch.cat((self.video.flatten(), audio.flatten())).view(1, 1, -1)
        # A red shift and a horizontal luma gradient isolate the two controls.
        guide = torch.zeros(1, 24, 7, 6, 8)
        guide[:, :3] = torch.linspace(-.3, .3, 8)
        guide[:, 0] += .2
        self.guide = {"samples": guide}

    def predictions(self, module, color, structure, *extend):
        with patch.dict(sys.modules, self.modules):
            sampler, = module.H3Guidance().build(self.av, self.guide, color, structure, .35, .25, 4, *extend)
        events = []
        original = self.raw.clone()
        sampler(Mock(return_value=self.raw), torch.zeros_like(self.raw), h3_sigmas(), callback=events.append)
        predictions = torch.stack([event["denoised"] for event in events])
        self.assertEqual(len(events), 8)
        self.assertTrue(torch.equal(self.raw, original))
        self.assertTrue(torch.equal(predictions[-1], original))
        cut = self.video.numel()
        self.assertTrue(torch.equal(predictions[..., cut:], original[..., cut:].expand_as(predictions[..., cut:])))
        return predictions[..., :cut].reshape(len(events), *self.video.shape)

    def test_coverage_only_extends_the_selected_guides_to_both_ends(self):
        for color, structure in product((False, True), repeat=2):
            with self.subTest(color=color, structure=structure):
                protected = self.predictions(bridge, color, structure, False)
                expanded = self.predictions(bridge, color, structure, True)
                torch.testing.assert_close(expanded[:, :, :, 1:-1], protected[:, :, :, 1:-1])
                for index in (0, -1):
                    original = self.video[:, :, index]
                    self.assertTrue(torch.equal(protected[:, :, :, index], original.expand_as(protected[:, :, :, index])))
                    delta = expanded[:, :, :, index] - original
                    shift = delta.mean((-2, -1)).abs().max().item()
                    contrast = delta[..., 8:].mean((-2, -1)) - delta[..., :8].mean((-2, -1))
                    self.assertEqual(shift > 1e-5, color)
                    self.assertEqual(contrast.abs().max().item() > 1e-5, structure)

    def test_coverage_does_not_request_an_inactive_guide(self):
        node = bridge.H3Guidance()
        for color, structure, extend in product((False, True), repeat=3):
            for color_gain, structure_gain, steps in ((.35, .25, 4), (0., 0., 4), (0., .25, 0)):
                args = color, structure, color_gain, structure_gain, steps, extend
                active = (color and color_gain > 0) or (structure and structure_gain > 0 and steps > 0)
                with self.subTest(args=args):
                    self.assertEqual(node.check_lazy_status(self.av, None, *args) or [],
                                     ["guide_latent"] if active else [])
                    self.assertFalse(node.check_lazy_status(self.av, self.guide, *args))
                    if not active:
                        with patch.dict(sys.modules, self.modules):
                            self.assertEqual(node.build(self.av, None, *args), (euler,))

    @unittest.skipUnless(V04_PATH.is_file(), "Requires the sibling v0.4 module for direct comparison")
    def test_protected_endpoints_match_v04_at_every_step(self):
        spec = importlib.util.spec_from_file_location("v04_baseline", V04_PATH)
        baseline = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(baseline)
        for color, structure in product((False, True), repeat=2):
            with self.subTest(color=color, structure=structure):
                expected = self.predictions(baseline, color, structure)
                actual = self.predictions(bridge, color, structure, False)
                self.assertTrue(torch.equal(actual, expected))


if __name__ == "__main__":
    unittest.main()
