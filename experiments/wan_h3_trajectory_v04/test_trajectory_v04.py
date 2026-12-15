"""CPU tests for v0.4 FL2VA guidance and branch selection. Requires only PyTorch."""
import sys
import unittest
from itertools import product
from types import ModuleType, SimpleNamespace
from unittest.mock import Mock, patch

import torch

if __package__:
    from . import yaw_wan_h3_trajectory_v04 as bridge
else:
    import yaw_wan_h3_trajectory_v04 as bridge


def euler(model, x, sigmas, extra_args=None, callback=None, disable=None):
    """Use Comfy's prediction, callback and update ordering without a GPU."""
    for i, (s, next_s) in enumerate(zip(sigmas, sigmas[1:])):
        denoised = model(x, s.expand(x.shape[0]), **(extra_args or {}))
        if callback is not None:
            callback({"i": i, "denoised": denoised, "x": x, "sigma": s, "sigma_hat": s})
        x = x + (next_s - s) * (x - denoised) / s
    return x


class GuidanceTests(unittest.TestCase):
    def setUp(self):
        # Make simulated preview RGB directly observable in the first three channels.
        comfy = ModuleType("comfy")
        comfy.latent_formats = SimpleNamespace(
            MiniMaxH3Video=SimpleNamespace(latent_rgb_factors=torch.eye(24, 3).tolist()))
        comfy.samplers = SimpleNamespace(ksampler=Mock(return_value=euler), KSAMPLER=Mock(side_effect=lambda fn: fn))
        comfy.k_diffusion = ModuleType("comfy.k_diffusion")
        comfy.k_diffusion.sampling = SimpleNamespace(sample_euler=euler)
        self.modules = {"comfy": comfy, "comfy.samplers": comfy.samplers,
                        "comfy.latent_formats": comfy.latent_formats, "comfy.k_diffusion": comfy.k_diffusion,
                        "comfy.k_diffusion.sampling": comfy.k_diffusion.sampling}
        self.samplers = comfy.samplers
        self.node = bridge.H3Guidance()

        # Seven H3 video groups cover 22 frames. The reference and output
        # have different resolutions, and the reference has a left/right split.
        video = torch.zeros(1, 24, 7, 12, 16)
        video[:, :3] = torch.linspace(-0.15, 0.15, 12).view(1, 1, 1, 12, 1)
        video[:, 0] += 0.03
        video[:, 2] -= 0.02
        video[:, 3:] = 0.13
        self.video = video
        audio = torch.linspace(-1, 1, 32 * 2 * 37).reshape(1, 32, 2, 37)
        self.av = {"samples": SimpleNamespace(is_nested=True, unbind=lambda: (video, audio))}
        self.raw = torch.cat((video.flatten(), audio.flatten())).view(1, 1, -1)
        self.sigmas = torch.tensor([1., .97, .91, .80, .65, 0.])
        self.guide = torch.zeros(1, 24, 7, 6, 8)
        self.guide[:, :3, :, :, :4] = -0.35
        self.guide[:, :3, :, :, 4:] = 0.35
        self.guide[:, 0] += torch.linspace(-0.30, 0.30, 7).view(1, 7, 1, 1)
        self.guide[:, 1] += 0.12
        self.guide[:, 2] -= 0.15

    def build(self, *args):
        # Restore the modules before PyTorch lazily imports comparison helpers.
        with patch.dict(sys.modules, self.modules):
            return self.node.build(*args)

    def predictions(self, color, structure, guide=None, steps=3):
        guide = self.guide if guide is None else guide
        sampler, = self.build(self.av, {"samples": guide}, color, structure, .55, .55, steps)
        events = []
        original = self.raw.clone()
        predict = Mock(return_value=self.raw)
        sampler(predict, torch.zeros_like(self.raw), self.sigmas, callback=events.append)
        self.assertEqual(predict.call_count, len(self.sigmas) - 1)
        self.assertEqual(len(events), predict.call_count)
        self.assertTrue(torch.equal(self.raw, original))
        values = torch.stack([event["denoised"] for event in events])
        self.assertTrue(torch.equal(values[-1], original))
        cut = self.video.numel()
        self.assertTrue(torch.equal(values[..., cut:], original[..., cut:].expand_as(values[..., cut:])))
        video = values[..., :cut].reshape(len(events), *self.video.shape)
        for endpoint in (0, -1):
            output = video[:, :, :, endpoint]
            self.assertTrue(torch.equal(output, self.video[:, :, endpoint].expand_as(output)))
        return video[:, 0, :3]

    def test_lazy_guide_only_for_effective_controls(self):
        for color, structure, color_strength, structure_strength, steps in product(
                (False, True), (False, True), (0., .5), (0., .5), (0, 3)):
            args = color, structure, color_strength, structure_strength, steps
            active = (color and color_strength > 0) or (structure and structure_strength > 0 and steps > 0)
            with self.subTest(controls=args):
                self.assertEqual(self.node.check_lazy_status(self.av, None, *args) or [],
                                 ["guide_latent"] if active else [])
                self.assertFalse(self.node.check_lazy_status(self.av, {"samples": self.guide}, *args))
                if not active:
                    self.assertEqual(self.build(self.av, None, *args), (euler,))
                    self.samplers.ksampler.assert_called_with("euler")
        self.samplers.KSAMPLER.assert_not_called()

    def test_switches_are_independent_and_preserve_endpoints_audio_and_final_step(self):
        original = self.video[0, :3]
        for color, structure in product((False, True), repeat=2):
            with self.subTest(color=color, structure=structure):
                result = self.predictions(color, structure, steps=100)
                if not (color or structure):
                    self.assertTrue(torch.equal(result, original.expand_as(result)))
                changes = result - original
                mean_change = changes.mean((-2, -1)).abs().max().item()
                contrast = changes[..., 8:].mean((-2, -1)) - changes[..., :8].mean((-2, -1))
                self.assertEqual(mean_change > 1e-5, color)
                self.assertEqual(contrast.max().item() > 1e-5, structure)

    def test_color_tracks_per_frame_statistics_without_copying_layout(self):
        result = self.predictions(True, False)
        flipped = self.predictions(True, False, self.guide.flip(-1))
        torch.testing.assert_close(result, flipped, atol=2e-6, rtol=1e-5)
        original = self.video[0, :3]
        means = (result - original).mean((-2, -1))
        self.assertLess(means[:, 0, 1].min().item(), 0)
        self.assertGreater(means[:, 0, -2].max().item(), 0)
        spread = result[:, :, 1:-1].std((-2, -1))
        self.assertGreater((spread - original[:, 1:-1].std((-2, -1))).mean().item(), 0)

    def test_structure_moves_luminance_without_changing_mean_or_chroma(self):
        result = self.predictions(False, True, steps=2)
        delta = result - self.video[0, :3]
        torch.testing.assert_close(delta.mean((-2, -1)), torch.zeros_like(delta[..., 0, 0]), atol=2e-6, rtol=0)
        torch.testing.assert_close(delta[:, 0], delta[:, 1], atol=2e-6, rtol=0)
        torch.testing.assert_close(delta[:, 1], delta[:, 2], atol=2e-6, rtol=0)
        self.assertLess(delta[0, :, 1:-1, :, :4].mean().item(), 0)
        self.assertGreater(delta[0, :, 1:-1, :, -4:].mean().item(), 0)
        self.assertEqual(torch.count_nonzero(delta[2:]).item(), 0)

    def test_rejects_masks_incompatible_canvases_and_mismatched_packs(self):
        for av, guide in (({**self.av, "noise_mask": torch.ones(1)}, self.guide),
                          ({"samples": self.video}, self.guide),
                          (self.av, self.guide[:, :, :-1]),
                          (self.av, self.guide[:, :16]),
                          (self.av, self.guide[..., :-1])):
            with self.subTest(shape=guide.shape), self.assertRaises(ValueError):
                self.build(av, {"samples": guide}, True, False, .5, .5, 3)
        sampler, = self.build(self.av, {"samples": self.guide}, True, True, .5, .5, 3)
        for x, kwargs in ((self.raw[..., :-1], {}), (self.raw, {"denoise_mask": torch.ones(1)})):
            with self.assertRaises(ValueError):
                sampler(Mock(), x, self.sigmas, extra_args=kwargs)


class BranchTests(unittest.TestCase):
    def test_only_the_selected_model_is_required_and_loaded(self):
        for use_ref in (False, True):
            with self.subTest(use_ref=use_ref):
                name = "minimax_h3_" + ("ref2va" if use_ref else "fl2va") + "_bf16.safetensors"
                paths = SimpleNamespace(get_filename_list=Mock(return_value=[name]))
                loader = Mock()
                loader.load_unet.return_value = (object(),)
                nodes = SimpleNamespace(UNETLoader=Mock(return_value=loader))
                with patch.dict(sys.modules, {"folder_paths": paths, "nodes": nodes}):
                    actual = bridge.H3Model().load(use_ref)
                    self.assertEqual(actual, loader.load_unet.return_value)
                    paths.get_filename_list.assert_called_with("diffusion_models")
                    loader.load_unet.assert_called_once()
                    args, kwargs = loader.load_unet.call_args
                    self.assertEqual(args[0] if args else kwargs["unet_name"], name)
                    with self.assertRaises(ValueError):
                        bridge.H3Model().load(not use_ref)
                    loader.load_unet.assert_called_once()

    def test_trial_names_only_vary_with_active_options(self):
        node = bridge.H3TrialNames()
        seen = set()
        for use_ref in (False, True):
            for flags in product((False, True), repeat=5):
                low, rife, late, a, b = flags
                def names(c, d):
                    options = (c, d, a, b) if use_ref else (a, b, c, d)
                    return node.build(use_ref, low, rife, late, *options)
                pair = names(False, False)
                self.assertEqual(len(pair), 2)
                self.assertNotEqual(*pair)
                for name in pair:
                    self.assertIsInstance(name, str)
                    self.assertNotIn(name, seen)
                    self.assertIn("REF2VA" if use_ref else "FL2VA", name)
                    for option in ("color", "structure") if use_ref else ("motion", "adapt"):
                        self.assertNotIn(option, name)
                    seen.add(name)
                for c, d in product((False, True), repeat=2):
                    self.assertEqual(names(c, d), pair)


if __name__ == "__main__":
    unittest.main()
