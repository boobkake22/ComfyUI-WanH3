"""CPU checks for the Wan → H3 sampler bridge. Only PyTorch is required."""
import sys
import unittest
from types import ModuleType, SimpleNamespace
from unittest.mock import Mock, patch

import torch

if __package__:
    from . import yaw_wan_h3_trajectory as bridge
else:
    import yaw_wan_h3_trajectory as bridge


class WanFormat:
    """Per-channel offsets and scales make the VAE and sampler spaces distinct."""

    latent_channels = 16
    mean = torch.linspace(-1, 1, 16).view(1, 16, 1, 1, 1)
    std = torch.linspace(0.5, 2, 16).view(1, 16, 1, 1, 1)

    def process_in(self, latent):
        return (latent - self.mean) / self.std

    def process_out(self, latent):
        return latent * self.std + self.mean


class WanTrajectoryTests(unittest.TestCase):
    def setUp(self):
        self.empty = {"samples": torch.zeros(1, 16, 3, 2, 4)}
        self.eps = torch.randn(self.empty["samples"].shape, generator=torch.Generator().manual_seed(42))
        self.fmt = WanFormat()
        self.model = Mock()
        self.model.get_model_object.return_value = self.fmt

    def test_captures_actual_noise_once_and_returns_independent_copies(self):
        source = Mock(seed=555)
        source.generate_noise.return_value = self.eps.clone()
        replay, captured = bridge.CaptureWanNoise().capture(source, self.empty)
        self.assertEqual(replay.seed, source.seed)
        replay.generate_noise(self.empty).zero_()
        self.assertTrue(torch.equal(captured, self.eps))
        self.assertTrue(torch.equal(replay.generate_noise(self.empty), self.eps))
        source.generate_noise.assert_called_once_with(self.empty)
        with self.assertRaises(ValueError):
            replay.generate_noise({"samples": self.eps[..., :-1]})

    def test_invalid_starting_canvas_or_noise(self):
        capture = bridge.CaptureWanNoise().capture
        source = Mock(seed=123)
        for bad in ({"samples": self.eps}, {"samples": self.eps[:, :8] * 0},
                    {**self.empty, "noise_mask": torch.ones(1)}):
            with self.subTest(keys=list(bad)), self.assertRaises(ValueError):
                capture(source, bad)
        source.generate_noise.assert_not_called()
        source.generate_noise.return_value = self.eps[..., :-1]
        with self.assertRaises(ValueError):
            capture(source, self.empty)

    def test_euler_mean_with_and_without_low_expert(self):
        # Build the forward Euler trajectory, then independently compute the
        # expected average from all x0 predictions, including the high pass.
        sigmas = torch.tensor([1.0, 0.97, 0.91, 0.80, 0.62], dtype=torch.float64)
        preds = torch.stack([self.eps.roll(i + 1, dims=1) + i / 3 for i in range(4)])
        x = self.eps.clone()
        for i, (s, next_s) in enumerate(zip(sigmas, sigmas[1:])):
            if i == 3:
                # Comfy's partial output is divided by (1-s). The low sampler
                # uses DisableNoise and sigmas starting at the high endpoint.
                x = (1 - s) * self.fmt.process_in(state["samples"])
            x = x + (next_s - s) * (x - preds[i]) / s
            state = {"samples": self.fmt.process_out(x / (1 - next_s))}
            if i < 2:
                continue
            last = {"samples": self.fmt.process_out(preds[i]), "metadata": "keep"}
            used = sigmas[:4] if i == 2 else sigmas[3:]
            weights = torch.diff(sigmas[:i + 2].reciprocal())
            mean = torch.einsum("i,ibcthw->bcthw", (weights / weights.sum()).float(), preds[:i + 1])
            expected_conf = 1 / (1 + (mean - preds[i]).square().mean(1, keepdim=True) / 0.35**2)
            for mix in (0.0, 0.2, 1.0):
                with self.subTest(low=i == 3, mix=mix):
                    draft, conf = bridge.WanTrajectory().estimate(
                        self.model, self.eps, state, last, used, mix)
                    expected = self.fmt.process_out(preds[i] * (1 - mix) + mean * mix)
                    torch.testing.assert_close(draft["samples"], expected)
                    torch.testing.assert_close(conf, expected_conf)
                    self.assertEqual(draft["metadata"], "keep")
                    if mix == 0:
                        self.assertTrue(torch.equal(draft["samples"], last["samples"]))

    def test_incompatible_wan_trajectory(self):
        for sigma, mix in ((0, 0.5), (1, 0.5), (0.5, -0.1), (0.5, 1.1)):
            with self.subTest(sigma=sigma, mix=mix), self.assertRaises(ValueError):
                bridge._trajectory(self.fmt, self.eps, self.eps, self.eps, sigma, mix)
        for bad in (self.eps[..., :-1], torch.full_like(self.eps, torch.nan)):
            with self.assertRaises(ValueError):
                bridge._trajectory(self.fmt, self.eps, self.eps, bad, 0.8, 0.5)
        with self.assertRaises(ValueError):
            bridge.WanTrajectory().estimate(self.model, self.eps, self.empty, self.empty, [1.0], 0.5)


def euler(model, x, sigmas, extra_args=None, callback=None, disable=None):
    """Minimal Euler driver with the same prediction and callback order as Comfy."""
    for i, (s, next_s) in enumerate(zip(sigmas, sigmas[1:])):
        raw = model(x, s.expand(x.shape[0]), **(extra_args or {}))
        velocity = (x - raw) / s
        if callback is not None:
            callback({"i": i, "denoised": raw, "x": x, "sigma": s, "sigma_hat": s})
        x = x + (next_s - s) * velocity
    return x


class H3GuideTests(unittest.TestCase):
    def test_map_uses_short_temporal_groups(self):
        source = torch.arange(21, dtype=torch.float32).reshape(1, 1, 21, 1, 1)
        aligned = bridge._align_confidence(source, 37).flatten()
        self.assertEqual(len(aligned), 37)
        self.assertEqual(aligned[0], 0)
        self.assertEqual(aligned[-1], 20)
        self.assertTrue(torch.all(aligned.diff() >= 0))
        # H3's sixth token represents frame 17 alone.
        self.assertAlmostEqual(aligned[5].item(), (17 * 80 / 123 + 1.5) / 4, places=5)

    def setUp(self):
        self.video = torch.zeros(1, 24, 2, 4, 6)
        self.audio = torch.zeros(1, 32, 2, 8)
        self.av = {"samples": SimpleNamespace(is_nested=True, unbind=lambda: (self.video, self.audio))}
        self.guide = torch.ones(1, 24, 2, 3, 3)
        self.guide[:, :, 1] *= 3
        self.confidence = torch.full((1, 1, 3, 3, 3), 0.5)
        self.positive = [[None, {"minimax_refs": [{"kind": "video", "latent": self.guide}]}]]
        self.x = torch.linspace(-2, 2, self.video.numel() + self.audio.numel()).view(1, 1, -1)
        self.sigmas = torch.tensor([1.0, 0.99, 0.97, 0.91, 0.7, 0.0])

    def guided(self, strength=0.6, steps=3):
        tensors = bridge._guide_tensors(self.positive, self.av, self.confidence)
        return bridge._guided_euler(euler, *tensors, self.confidence, strength, steps)

    def test_video_only_taper_and_final_step_with_no_state_between_runs(self):
        n = self.video.numel()
        raw = self.x.clone()
        raw[..., :n] = 0
        original = raw.clone()
        sample = self.guided(steps=100)
        # Oversized step request must still leave the final prediction unguided.
        for run in range(2):
            events = []
            predict = Mock(return_value=raw)
            sample(predict, self.x, self.sigmas, extra_args={"seed": 37}, callback=events.append)
            self.assertEqual(predict.call_count, 5)
            self.assertTrue(torch.equal(raw, original))
            for i, weight in enumerate((0.6, 0.45, 0.30, 0.15, 0.0)):
                with self.subTest(run=run, step=i):
                    self.assertEqual(predict.call_args_list[i].kwargs["seed"], 37)
                    self.assertEqual(events[i]["i"], i)
                    result = events[i]["denoised"]
                    self.assertTrue(torch.equal(result[..., n:], original[..., n:]))
                    guided = result[..., :n].view_as(self.video)
                    for frame, value in enumerate((1.0, 3.0)):
                        expected = torch.full_like(guided[:, :, frame], value * weight * 0.5)
                        torch.testing.assert_close(guided[:, :, frame], expected)

    def test_zero_guide_and_single_step_match_baseline(self):
        def model(x, sigma):
            return x.sin() + sigma

        for strength, steps, schedule in ((0, 3, self.sigmas), (0.6, 0, self.sigmas),
                                          (0.6, 3, self.sigmas[[0, -1]])):
            with self.subTest(strength=strength, steps=steps, count=len(schedule)):
                expected = euler(model, self.x, schedule)
                actual = self.guided(strength, steps)(model, self.x, schedule)
                self.assertTrue(torch.equal(expected, actual))

    def test_spatial_smoothing_respects_frame_boundaries_and_confidence(self):
        impulse = torch.zeros_like(self.video)
        impulse[0, 0, 0, 1, 2] = 1
        self.positive[0][1]["minimax_refs"][0]["latent"] = impulse
        for confidence in (0.0, 1.0):
            self.confidence.fill_(confidence)
            events = []
            self.guided(strength=1, steps=1)(
                Mock(return_value=torch.zeros_like(self.x)), self.x, self.sigmas, callback=events.append)
            expected = torch.zeros_like(self.video)
            # At the top edge the 3x3 window has only six in-bounds samples.
            expected[0, 0, 0, 0, 1:4] = confidence / 6
            expected[0, 0, 0, 1:3, 1:4] = confidence / 9
            first = events[0]["denoised"][..., :self.video.numel()].view_as(self.video)
            torch.testing.assert_close(first, expected)
            for event in events[1:]:
                self.assertEqual(torch.count_nonzero(event["denoised"]).item(), 0)

    def test_guide_rejects_incompatible_inputs(self):
        for positive, av, confidence in (
            ([[None, {}]], self.av, self.confidence),
            (self.positive, {**self.av, "noise_mask": torch.ones(1)}, self.confidence),
            (self.positive, {"samples": self.video}, self.confidence),
            (self.positive, self.av, self.video),
            ([[None, {"minimax_refs": [{"kind": "video", "latent": self.guide[:, :, :1]}]}]],
             self.av, self.confidence),
        ):
            with self.assertRaises(ValueError):
                bridge._guide_tensors(positive, av, confidence)
        for x, args in ((self.x[..., :-1], {}), (self.x, {"denoise_mask": torch.ones(1)})):
            with self.assertRaises(ValueError):
                self.guided()(Mock(), x, self.sigmas, extra_args=args)

    def test_native_sampler_and_reference_override_do_not_mutate_conditioning(self):
        comfy = ModuleType("comfy")
        comfy.samplers = SimpleNamespace(ksampler=Mock(), KSAMPLER=Mock())
        sampling = SimpleNamespace(sample_euler=euler)
        modules = {"comfy": comfy, "comfy.samplers": comfy.samplers,
                   "comfy.k_diffusion": ModuleType("comfy.k_diffusion"),
                   "comfy.k_diffusion.sampling": sampling}
        build = bridge.H3TrajectoryEuler().build
        with patch.dict(sys.modules, modules):
            native, unchanged = build(self.positive, self.av, self.confidence, 0, 4, 0.999)
            comfy.samplers.ksampler.assert_called_once_with("euler")
            self.assertIs(native, comfy.samplers.ksampler.return_value)
            self.assertIs(unchanged, self.positive)
            guided, changed = build(self.positive, self.av, self.confidence, 0.3, 4, 0.95)
            self.assertIs(guided, comfy.samplers.KSAMPLER.return_value)
            self.assertEqual(changed[0][1]["minimax_visual_cond_noise_aug"], 0.95)
            self.assertNotIn("minimax_visual_cond_noise_aug", self.positive[0][1])


if __name__ == "__main__":
    unittest.main()
