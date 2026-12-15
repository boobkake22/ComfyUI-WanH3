"""CPU checks against the previous FL2VA endpoint and joint AV sampler nodes."""
from itertools import product
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch

if __package__:
    from . import yaw_wan_h3_trajectory_v18 as bridge
else:
    import yaw_wan_h3_trajectory_v18 as bridge

# Reuse v0.16's synthetic pan, delayed H3 motion, stereo audio and native suffix spy.
with patch.object(sys, "path", [str(Path(__file__).resolve().parents[1] /
                                     "wan_h3_trajectory_v16"), *sys.path]):
    from test_routes_v16 import KSampler, reference, sample_res_multistep


class BridgeTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data = reference.SamplerTests()
        cls.addClassCleanup(cls.data.doClassCleanups)
        cls.data.setUpClass()
        cls.enterClassContext(patch.object(sys.modules["comfy.samplers"], "KSAMPLER", KSampler))
        cls.enterClassContext(patch.object(sys.modules["comfy.k_diffusion.sampling"],
                                           "sample_res_multistep", sample_res_multistep, create=True))
        cls.euler = KSampler(reference.euler)
        cls.multi = KSampler(sample_res_multistep)
        cls.node = bridge.NODE_CLASS_MAPPINGS["YAWH3BridgeV18"]()

    def setUp(self):
        video, audio = self.data.av["samples"].unbind()
        self.meta = dict(minimax_visual_cond_noise_aug=.12, minimax_keyframes=[
            dict(resolved_frame_index=0, latent=video[:, :, :1], audio_latent=audio),
            dict(resolved_frame_index=123, latent=video[:, :, -1:])])
        self.positive = [[torch.ones(1, 2), self.meta]]
        self.sigmas = torch.linspace(1., 0., 9)

    def build(self, **changes):
        settings = dict(positive=self.positive, av_latent=self.data.av, sigmas=self.sigmas,
                        sampler=self.euler, wan_images=self.data.images, pace="H3 pace",
                        first="Semantic only", last="Semantic only", euler_prefix=0, trace=False)
        settings.update(changes)
        return self.node.build(**settings)

    def test_socket_order_and_defaults(self):
        inputs = self.node.INPUT_TYPES()["required"]
        self.assertEqual(list(inputs), ["positive", "av_latent", "sigmas", "sampler", "wan_images",
                                        "pace", "first", "last", "euler_prefix", "trace"])
        self.assertEqual([spec[0] for spec in list(inputs.values())[:5]],
                         ["CONDITIONING", "LATENT", "SIGMAS", "SAMPLER", "IMAGE"])
        self.assertEqual(inputs["pace"][0], ["H3 pace", "Phase"])
        self.assertEqual([spec[1]["default"] for spec in list(inputs.values())[5:]],
                         ["H3 pace", "Semantic only", "Semantic only", 0, False])
        self.assertEqual(self.node.RETURN_TYPES, ("CONDITIONING", "SAMPLER"))

    def test_endpoint_parity_and_preserved_audio(self):
        v9 = bridge.v17.v9
        timing, = v9.H3Timing().build(False, False, False, "85", 1, 4, .015, 3)
        for first, last in product(v9.v7.MODES, repeat=2):
            with self.subTest(first=first, last=last):
                anchors, = v9.v7.H3Experiment().build(first, last, 4, 4)
                expected, = bridge.v17.H3Endpoints().build(
                    self.positive, self.sigmas, anchors, 124, timing, None, None, self.data.av, 1, 1.)
                rows, sampler = self.build(first=first, last=last)
                self.assertIs(sampler, self.euler)
                torch.testing.assert_close(rows, expected, rtol=0, atol=0)
                for tokens, meta in rows:
                    self.assertIs(tokens, self.positive[0][0])
                    self.assertIs(meta["minimax_keyframes"][0]["audio_latent"],
                                  self.meta["minimax_keyframes"][0]["audio_latent"])
        self.assertTrue(all("latent" in frame for frame in self.meta["minimax_keyframes"]))

    def test_native_solver_and_invalid_handoffs(self):
        for sampler in (self.multi, KSampler(reference.euler, extra_options={"s_churn": .1}), object()):
            self.assertIs(self.build(sampler=sampler)[1], sampler)
            with self.assertRaises(ValueError):
                self.build(sampler=sampler, pace="Phase")
        for prefix in (-1, 3, 6, 8):
            with self.subTest(prefix=prefix), self.assertRaises(ValueError):
                self.build(sampler=self.multi, pace="Phase", euler_prefix=prefix)
        with self.assertRaises(ValueError):
            self.build(pace="unknown")
        with self.assertRaises(ValueError):
            self.build(sigmas=torch.ones(1))
        with self.assertRaises(ValueError):
            self.build(first="Early 2", sigmas=torch.linspace(1., 0., 3))

    def test_clocks_and_sources(self):
        video = torch.empty(1, 24, 107, 12, 21)  # 362 H3 frames
        audio = torch.empty(1, 32, 2, 603)
        av = dict(samples=SimpleNamespace(is_nested=True, unbind=lambda: (video, audio)))
        draft = self.data.images[:1].expand(241, -1, -1, -1)
        positive = [[self.positive[0][0], dict(minimax_keyframes=[
            dict(resolved_frame_index=361, latent=video[:, :, -1:])])]]
        # T2 uses a 15 s source for Phase. GB2 uses a 5 s source for a 15 s H3 shot.
        for pace, source in (("Phase", draft), ("H3 pace", self.data.images)):
            rows, _ = self.build(av_latent=av, wan_images=source, pace=pace, positive=positive)
            self.assertNotIn("minimax_keyframes", rows[0][1])
        with self.assertRaises(ValueError):
            self.build(av_latent=av, wan_images=self.data.images, pace="Phase", positive=positive)
        for invalid in (draft, self.data.images[:-1], self.data.images[:, :, :-1]):
            with self.assertRaises(ValueError):
                self.build(pace="Phase", wan_images=invalid)
        with self.assertRaises(ValueError):
            self.build(av_latent=dict(samples=video))
        video = video[:, :, :-1]
        with self.assertRaises(ValueError):
            self.build(av_latent=av)

    def trajectory(self, solver, sigmas):
        def predict(x, sigma, **args):
            return self.data.raw + .15 * (x + x.roll(self.data.cut // 2, -1))

        events = []
        args = dict(seed=239472, visited=[])
        result = solver.sampler_function(predict, torch.zeros_like(self.data.raw), sigmas,
                                         extra_args=args, callback=events.append, disable=True)
        self.assertEqual([event["i"] for event in events], list(range(len(sigmas) - 1)))
        return torch.stack([event["x"] for event in events] + [result])

    def test_v16_trajectory_parity_and_trace(self):
        for sampler, steps, prefix in ((self.euler, 8, 0), (self.multi, 20, 4)):
            t = torch.linspace(1., 0., steps + 1)
            sigmas = 12 * t / (1 + 11 * t)
            results = []
            for pace in ("H3 pace", "Phase"):
                with self.subTest(steps=steps, pace=pace):
                    phase = pace == "Phase"
                    config = reference.controls(
                        reference.PHASE if phase else reference.OFF,
                        pace="Use switches" if phase else "H3 pace", window=60,
                        wide_lookup=True, higher_limit=True, lookup_frames=12, correction_limit=.85)
                    args = list(self.data.args(config))
                    args[-1] = self.data.images if phase else None
                    old = bridge.v16
                    selection, _ = old.H3Sampling().build(sampler, False, steps, prefix)
                    previous, = old.H3Guidance().build(*args, selection)
                    _, current = self.build(pace=pace, sigmas=sigmas, sampler=sampler,
                                            euler_prefix=prefix, trace=True)
                    expected = self.trajectory(previous, sigmas)
                    with patch.object(old, "write_report") as writer:
                        actual = self.trajectory(current, sigmas)
                    self.assertTrue(torch.equal(actual, expected))
                    results.append(actual)
                    if phase:
                        writer.assert_called_once()
                        report = writer.call_args.args[0]
                        self.assertEqual(report["sampling"]["steps"], steps)
                        self.assertEqual(report["sampling"]["euler_prefix"], prefix)
                        self.assertEqual(report["guide_endpoints"], [True, True])
                        self.assertEqual(report["effective"]["gains"][:4], [.04, .03, .02, .01])
                    else:
                        writer.assert_not_called()
            # Ensure the fixture exercises a real timing correction to video alone.
            self.assertFalse(torch.equal(results[0][1, ..., :self.data.cut], results[1][1, ..., :self.data.cut]))
            self.assertTrue(torch.equal(results[0][1, ..., self.data.cut:], results[1][1, ..., self.data.cut:]))


if __name__ == "__main__":
    unittest.main()
