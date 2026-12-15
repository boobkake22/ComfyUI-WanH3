"""CPU integration checks for motion controls, the joint Euler sampler and trial labels."""
import json
import sys
import unittest
from itertools import product
from pathlib import Path
from types import ModuleType, SimpleNamespace
from unittest.mock import patch

import torch

if __package__:
    from . import yaw_wan_h3_trajectory_v15 as bridge
else:
    import yaw_wan_h3_trajectory_v15 as bridge


OFF = (False, False, False)
ON = (True, True, True)
PHASE = (False, True, False)
SWITCHES = ("wide_lookup", "higher_limit", "extend_guidance")


def to_d(x, sigma, denoised):
    return (x - denoised) / sigma


def euler(model, x, sigmas, extra_args=None, callback=None, disable=None):
    for i, (sigma, following) in enumerate(zip(sigmas, sigmas[1:])):
        clean = model(x, sigma.expand(x.shape[0]), **(extra_args or {}))
        if callback:
            callback(dict(i=i, x=x, denoised=clean, sigma=sigma, sigma_hat=sigma))
        x = x + to_d(x, sigma, clean) * (following - sigma)
    return x


def controls(flags=OFF, legacy=False, pace="Use switches", gain=.04, window=24, **options):
    temporal, = bridge.v8.H3Temporal().build(legacy, .65, 24)
    timing, = bridge.v9.H3Timing().build(False, legacy, legacy, "85", 1, 4, .015, 3)
    options = dict({"wide_lookup": False, "higher_limit": False, "correction_limit": .70}, **options)
    return bridge.H3Motion().build("Hold" if legacy else "Off", temporal,
                                   timing, *flags, pace, gain, 4, window, **options)


class SamplerTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        # Small synthetic tensors run faster with a single CPU worker.
        cls.addClassCleanup(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(1)
        # A textured pan stops well before the speaker. H3 predicts a later stop.
        rng = torch.Generator().manual_seed(42)
        field = torch.rand((48, 84, 3), generator=rng)
        cls.images = torch.stack([field.roll(min(i, 43), 1) for i in range(81)])
        features = torch.randn((24, 12, 21), generator=rng)
        cls.video = torch.stack([features.roll(min(i, 26), 2) for i in range(37)], 1)[None]
        cls.guide = {"samples": cls.video.roll(-4, 2)}
        audio = torch.linspace(-1, 1, 32 * 2 * 207).reshape(1, 32, 2, 207)
        cls.av = {"samples": SimpleNamespace(is_nested=True, unbind=lambda: (cls.video, audio))}
        cls.raw = torch.cat((cls.video.flatten(), audio.flatten())).view(1, 1, -1)
        cls.cut = cls.video.numel()

        comfy = ModuleType("comfy")
        comfy.samplers = SimpleNamespace(KSAMPLER=lambda fn: fn, ksampler=lambda name: {"euler": euler}[name])
        comfy.latent_formats = SimpleNamespace(
            MiniMaxH3Video=SimpleNamespace(latent_rgb_factors=torch.eye(24, 3).tolist()))
        comfy.k_diffusion = ModuleType("comfy.k_diffusion")
        comfy.k_diffusion.sampling = SimpleNamespace(
            sample_euler=euler, to_d=to_d, trange=lambda n, **kwargs: range(n))
        for name, module in (("comfy", comfy), ("comfy.samplers", comfy.samplers),
                             ("comfy.latent_formats", comfy.latent_formats),
                             ("comfy.k_diffusion", comfy.k_diffusion),
                             ("comfy.k_diffusion.sampling", comfy.k_diffusion.sampling)):
            if name in sys.modules:
                cls.addClassCleanup(sys.modules.__setitem__, name, sys.modules[name])
            else:
                cls.addClassCleanup(sys.modules.pop, name, None)
            sys.modules[name] = module

    def args(self, config, color=False, coverage=(True, True)):
        motion, structure, temporal, timing = config
        return (self.av, None, color, structure, .35, coverage, .25, 4, False,
                temporal, timing, motion, None)

    def sample(self, config, *, old=False, coverage=(True, True), color=False, steps=8, trace=False):
        node = bridge.v9.H3Guidance() if old else bridge.H3Guidance()
        args = list(self.args(config, color, coverage))
        args[8] = trace
        if old:
            args = args[:-2]
        lazy = node.check_lazy_status(*args)
        if "guide_latent" in lazy:
            args[1] = self.guide
        if "wan_images" in lazy:
            args[-1] = self.images
        self.assertFalse(node.check_lazy_status(*args))
        sampler, = node.build(*args)
        t = torch.linspace(1., 0., steps + 1)
        sigmas = 12 * t / (1 + 11 * t)
        calls, events = [], []
        original = self.raw.clone()

        def predict(x, sigma, seed):
            self.assertEqual(seed, 239471)
            calls.append(sigma.item())
            # Hold predictions fixed to isolate the sampler's direct changes.
            return self.raw

        final = sampler(predict, torch.zeros_like(self.raw), sigmas, extra_args={"seed": 239471},
                        callback=events.append, disable=True)
        self.assertEqual(calls, sigmas[:-1].tolist())
        self.assertEqual([e["i"] for e in events], list(range(steps)))
        self.assertTrue(torch.equal(self.raw, original))
        clean = torch.stack([e["denoised"] for e in events])
        states = torch.stack([e["x"] for e in events] + [final])
        self.assertTrue(torch.equal(clean[-1], original))
        self.assertTrue(torch.isfinite(states).all())
        return clean, states, sigmas

    def test_v11_and_v15_have_bitwise_identical_joint_trajectories(self):
        previous = Path(__file__).resolve().parents[1] / "wan_h3_trajectory_v11"
        v11 = bridge._load("_yaw_v11_reference", previous / "yaw_wan_h3_trajectory_v11.py")
        t = torch.linspace(1., 0., 9)
        sigmas = 12 * t / (1 + 11 * t)

        def predict(x, sigma, seed):
            # Cross-couple the flattened video and audio slices so even early
            # changes can reach the final prediction in both modalities.
            self.assertEqual(seed, 239471)
            shifted = x.flatten().roll(self.cut // 2).view_as(x)
            return self.raw + (shifted + x) * .15

        def trajectory(sampler):
            records = []

            def capture(event):
                self.assertEqual(event["i"], len(records))
                records.append(tuple(event[key].clone() for key in ("sigma", "sigma_hat", "x", "denoised")))

            result = sampler(predict, torch.zeros_like(self.raw), sigmas.clone(),
                             extra_args={"seed": 239471}, callback=capture, disable=True)
            self.assertEqual(len(records), len(sigmas) - 1)
            return result, records

        def run(module, flags, window, early, trace):
            temporal, = module.v8.H3Temporal().build(False, .65, 24)
            timing, = module.v9.H3Timing().build(False, early, False, "85", 1, 4, .015, 3)
            legacy = dict(wide_lookup=False, higher_limit=False) if module is bridge else {}
            config = module.H3Motion().build("Off", temporal, timing, *flags, "Use switches", .04, 4, window, **legacy)
            args = list(self.args(config))
            args[1] = self.guide if early else None
            args[8] = trace
            args[-1] = self.images
            sampler, = module.H3Guidance().build(*args)
            return trajectory(sampler)

        def capture_update(fn, updates):
            def observe(*args):
                tensor = fn(*args)
                updates.append(tensor.clone())
                return tensor
            return observe

        uncorrected = trajectory(euler)[0]
        phase = (False, True, False)
        cases = (("C", phase, 24, False), ("I", phase, 60, False),
                 ("L", phase, 60, True), ("Q", ON, 60, True))
        for label, flags, window, early in cases:
            with self.subTest(run=label):
                # Capture the v0.11 sampler's two update terms, independently
                # of the state boundaries or RMS routines used by v0.15.
                early_terms, motion_terms = [], []
                with patch.object(v11.v8, "_correction", capture_update(v11.v8._correction, early_terms)), \
                        patch.object(v11, "_lift", capture_update(v11._lift, motion_terms)):
                    result, records = run(v11, flags, window, early, False)
                self.assertEqual((len(early_terms), len(motion_terms)), (3 if early else 0, 4))
                expected = [result, *(value for row in records for value in row)]
                # Prove these fixtures exercise a real correction, including its
                # downstream effect through the coupled model's audio prediction.
                self.assertFalse(torch.equal(expected[0][..., :self.cut], uncorrected[..., :self.cut]))
                self.assertFalse(torch.equal(expected[0][..., self.cut:], uncorrected[..., self.cut:]))
                for trace in (False, True):
                    with self.subTest(trace=trace), patch.object(bridge.diagnostics, "write_report") as write:
                        final, events = run(bridge, flags, window, early, trace)
                        actual = [final, *(value for row in events for value in row)]
                        self.assertEqual(write.call_count, int(trace))
                        if trace:
                            report = json.loads(json.dumps(write.call_args.args[0], allow_nan=False))
                            self.check_applied(report, sigmas, records, result, early_terms, motion_terms)
                        self.assertEqual(len(actual), len(expected))
                        for j, (a, b) in enumerate(zip(actual, expected)):
                            self.assertEqual(a.shape, b.shape)
                            self.assertEqual(a.dtype, b.dtype)
                            self.assertTrue(torch.equal(a.flatten().view(torch.uint8),
                                                        b.flatten().view(torch.uint8)),
                                            f"Trajectory tensor {j} changed")

    def check_applied(self, report, sigmas, records, final, early_terms, motion_terms):
        def video(joint):
            return joint[..., :self.cut].view_as(self.video)

        self.assertEqual(len(report["steps"]), len(records))
        following = [row[2] for row in records[1:]] + [final]
        for i, (step, row, end) in enumerate(zip(report["steps"], records, following)):
            sigma, _, x, clean = row
            euler_video = video(x + to_d(x, sigma, clean) * (sigmas[i + 1] - sigma))
            after_early = euler_video.clone()
            if i < len(early_terms):
                after_early.add_(early_terms[i], alpha=.015 * (1. - i / 3))
            requested = (motion_terms[i] * (.04 * (1. - i / 4)) if i < len(motion_terms)
                         else torch.zeros_like(after_early))
            deltas = {"euler": euler_video - video(x), "early": after_early - euler_video,
                      "motion": video(end) - after_early, "total": video(end) - euler_video,
                      "motion_requested": requested}
            self.assertEqual(step["step"], i + 1)
            self.assertEqual(step["phase_applied"], i < 4)
            for key, delta in deltas.items():
                # Check the complete covered video and each temporal group separately.
                square = delta.double().square()
                expected = torch.cat([square.mean().view(1), square.mean((0, 1, 3, 4))]).sqrt()
                rows = [step, *step["groups"]]
                actual = torch.tensor([r["applied"][key + "_rms"] for r in rows], dtype=torch.float64)
                with self.subTest(step=i + 1, metric=key):
                    torch.testing.assert_close(actual, expected, rtol=2e-6, atol=0.)

    def test_v15_two_seed_controls_and_independent_switches(self):
        prior = Path(__file__).resolve().parents[1] / "wan_h3_trajectory_v14"
        v14 = bridge._load("_yaw_v14_reference", prior / "yaw_wan_h3_trajectory_v14.py")
        params = dict(wide_lookup=True, higher_limit=True, correction_limit=.85)
        config = controls(PHASE, window=60, **params)
        plan, profile, temporal, timing = config
        args = list(self.args(config))
        args[-1] = self.images
        args[-2] = v14.H3Motion().build(profile, temporal, timing, *PHASE, "Use switches", .04,
                                         4, 60, **params)[0]
        previous, = v14.H3Guidance().build(*args)
        self.assertEqual(plan, bridge.H3Motion().build(profile, temporal, timing, *PHASE,
                                                        "Use switches", .04, 4, 60)[0])
        for seed in (239471, 239472):
            initial = torch.randn(self.raw.shape, generator=torch.Generator().manual_seed(seed))
            def run(sampler):
                states = []
                def predict(x, sigma, seed):
                    return self.raw + .12 * (x + x.roll(self.cut // 2, -1))
                result = sampler(predict, initial.clone(), torch.linspace(1., 0., 9),
                                 extra_args={"seed": seed}, disable=True,
                                 callback=lambda e: states.append(e["x"].clone()))
                return states + [result]
            before = run(previous)
            for event, conflict in product((False, True), repeat=2):
                args[-2] = plan._replace(event_order=event, conflict_filter=conflict)
                self.assertTrue(args[-2].label().endswith(f"-e{int(event)}c{int(conflict)}-r0d0g0-a0s1"))
                args[8] = False
                plain = run(bridge.H3Guidance().build(*args)[0])
                args[8] = True
                with patch.object(bridge.diagnostics, "write_report") as write:
                    traced = run(bridge.H3Guidance().build(*args)[0])
                    report = json.loads(json.dumps(write.call_args.args[0], allow_nan=False))
                self.assertEqual(report["seed"], seed)
                self.assertEqual(len(report["steps"]), 8)
                self.assertTrue(all(torch.equal(a, b) for a, b in zip(plain, traced)))
                if not (event or conflict):
                    self.assertTrue(all(torch.equal(a, b) for a, b in zip(before, plain)))
                for step in report["steps"]:
                    self.assertEqual(step["phase_applied"], step["step"] <= 4)
                    if not event:
                        self.assertEqual(step["phase"]["reranked_frac"], 0.)
                    if not conflict:
                        self.assertEqual(step["phase"]["filter_change_abs_f"], 0.)

    def test_v15_switch_matrix_and_measured_updates(self):
        # The larger contrast puts this pan above the old RMS limit. Keep the
        # prediction fixed to isolate additions to the video part of x_next.
        trajectories = {}
        filenames = set()
        anchors, = bridge.v7.H3Experiment().build("Semantic only", "Early 1", 4, 4)
        with patch.object(self, "raw", self.raw * 3.):
            predictions, base, _ = self.sample(controls(), old=True)
            for switches in product((False, True), repeat=3):
                with self.subTest(switches=switches):
                    config = controls(PHASE, window=60, **dict(zip(SWITCHES, switches)))
                    plan, profile, temporal, timing = config
                    source, output = bridge.H3TrialNames().build(
                        False, False, False, True, False, profile, True, False, anchors,
                        (True, True), temporal, timing, plan)
                    self.assertEqual(source.removesuffix("_reference"), output.removesuffix("_H3"))
                    self.assertIn("-x%d%d%d" % switches, output)
                    filenames.add(output)
                    with patch.object(bridge.diagnostics, "write_report") as write:
                        pred, states, sigmas = self.sample(config)
                        write.assert_not_called()
                        traced = self.sample(config, trace=True)
                        write.assert_called_once()
                        report = json.loads(json.dumps(write.call_args.args[0], allow_nan=False))
                    for a, b in zip((pred, states, sigmas), traced):
                        self.assertTrue(torch.equal(a.contiguous().view(torch.uint8),
                                                    b.contiguous().view(torch.uint8)))
                    self.assertTrue(torch.equal(pred, predictions))
                    self.assertTrue(torch.equal(states[..., self.cut:], base[..., self.cut:]))
                    trajectories[switches] = states[..., :self.cut]
                    self.assertEqual(len(report["steps"]), 8)
                    for i, step in enumerate(report["steps"]):
                        guided = i < (7 if switches[2] else 4)
                        self.assertEqual(step["motion_stage"], "base" if i < 4 else
                                         ("extended" if guided else "released"))
                        self.assertEqual(report["effective"]["gains"][i], step["motion_gain"])
                        self.assertEqual(report["effective"]["extra_steps"], 3 if switches[2] else 0)
                        self.assertEqual(step["phase_applied"], guided)
                        self.assertEqual(step["motion_gain"] > 0., guided)
                        euler_only = states[i] + to_d(states[i], sigmas[i], pred[i]) * (sigmas[i+1] - sigmas[i])
                        correction = (states[i+1] - euler_only)[..., :self.cut]
                        actual = float(correction.double().square().mean().sqrt())
                        self.assertEqual(actual > 0., guided)
                        self.assertAlmostEqual(step["applied"]["motion_rms"], actual,
                                               delta=actual * 2e-6)
        self.assertEqual(len(filenames), 8)
        for lookup, limit in product((False, True), repeat=2):
            short = trajectories[lookup, limit, False]
            long = trajectories[lookup, limit, True]
            # Initial x and all four guided states are bitwise unchanged.
            self.assertTrue(torch.equal(short[:5], long[:5]))
            self.assertFalse(torch.equal(short[5], long[5]))
            # Either amplitude or lookup alone must change the first update
            # regardless of whether the other switch is set.
            self.assertFalse(torch.equal(short[1], trajectories[not lookup, limit, False][1]))
            self.assertFalse(torch.equal(short[1], trajectories[lookup, not limit, False][1]))

    def test_disabled_override_values_and_bypass_are_inert(self):
        values = dict(lookup_frames=18, correction_limit=.95, extra_steps=1)
        for before, after in zip(self.sample(controls(PHASE, window=60)),
                                 self.sample(controls(PHASE, window=60, **values))):
            self.assertTrue(torch.equal(before, after))
        enabled = dict.fromkeys(SWITCHES, True)
        for config in (controls(PHASE, gain=0., **enabled),
                       controls(ON, legacy=True, pace="H3 pace", **enabled),
                       controls(OFF, **enabled)):
            with patch.object(bridge.diagnostics, "write_report") as write:
                original = self.sample(controls(), old=True)
                actual = self.sample(config, trace=True)
                write.assert_not_called()
            for before, after in zip(original, actual):
                self.assertTrue(torch.equal(before, after))

    def test_lazy_inputs_follow_effective_controls(self):
        node = bridge.H3Guidance()
        for flags, legacy in product(product((False, True), repeat=3), (False, True)):
            with self.subTest(flags=flags, legacy=legacy):
                args = self.args(controls(flags, legacy))
                required = {"guide_latent"} if legacy else set()
                if any(flags):
                    required.add("wan_images")
                self.assertEqual(set(node.check_lazy_status(*args)), required)
        free = controls(ON, legacy=True, pace="H3 pace")
        self.assertEqual(node.check_lazy_status(*self.args(free)), [])
        self.assertEqual(node.check_lazy_status(*self.args(free, color=True)), ["guide_latent"])
        self.assertEqual(node.check_lazy_status(*self.args(controls(ON, gain=0.))), [])

    def test_off_and_zero_gain_match_v09_exactly(self):
        for legacy, color in product((False, True), repeat=2):
            reference = self.sample(controls(legacy=legacy), old=True, color=color)
            for plan in (controls(OFF, legacy), controls(ON, legacy, gain=0.)):
                for expected, actual in zip(reference, self.sample(plan, color=color)):
                    self.assertTrue(torch.equal(expected, actual))

    def test_h3_pace_removes_interior_anchors_and_timing_but_preserves_color(self):
        free = controls(ON, legacy=True, pace="H3 pace")
        _, profile, temporal, timing = free
        self.assertEqual((profile, temporal.strength, timing.early_gain, timing.frames),
                         ("Off", 0., 0., ()))
        for color in (False, True):
            expected = self.sample(controls(), old=True, color=color)
            for a, b in zip(expected, self.sample(free, color=color)):
                self.assertTrue(torch.equal(a, b))

    def test_combinations_preserve_audio_and_release_the_final_steps(self):
        clean, base, _ = self.sample(controls(), old=True)
        for flags in product((False, True), repeat=3):
            with self.subTest(flags=flags):
                pred, states, sigmas = self.sample(controls(flags))
                self.assertTrue(torch.equal(pred, clean))
                self.assertTrue(torch.equal(states[..., self.cut:], base[..., self.cut:]))
                for i in range(4, len(sigmas) - 1):
                    expected = states[i] + to_d(states[i], sigmas[i], pred[i]) * (sigmas[i+1] - sigmas[i])
                    self.assertTrue(torch.equal(expected, states[i+1]))
        for a, b in zip(self.sample(controls(ON), steps=1), self.sample(controls(), old=True, steps=1)):
            self.assertTrue(torch.equal(a, b))

    def test_coverage_and_legacy_coexistence(self):
        config = controls(ON, legacy=True)
        self.assertEqual(config[1:], controls(OFF, legacy=True)[1:])
        self.assertEqual(config[-1].frames, (85,))
        coverage = (False, False)
        clean, base, _ = self.sample(config, coverage=coverage, color=True, old=True)
        pred, states, _ = self.sample(config, coverage=coverage, color=True)
        self.assertTrue(torch.equal(pred, clean))
        self.assertTrue(torch.equal(states[..., self.cut:], base[..., self.cut:]))
        delta = (states - base)[..., :self.cut].reshape(len(states), *self.video.shape)
        self.assertEqual(delta[:, :, :, (0, -1)].abs().max().item(), 0.)
        self.assertGreater(delta[:, :, :, 1:-1].abs().max().item(), 0.)

    def test_labels_distinguish_fl2va_combinations_and_leave_ref2va_alone(self):
        anchors, = bridge.v7.H3Experiment().build("Semantic only", "Early 1", 4, 4)
        names = bridge.H3TrialNames().build
        fl, ref = set(), set()
        for flags in product((False, True), repeat=3):
            motion, profile, temporal, timing = controls(flags)
            args = (False, False, True, False, profile, True, False, anchors, (True, True),
                    temporal, timing, motion)
            source, output = names(False, *args)
            self.assertTrue(output.startswith("WanH3_v15/FL2VA_"))
            self.assertEqual(source.removesuffix("_reference"), output.removesuffix("_H3"))
            tag = "_f%dp%da%d" % flags if any(flags) else "_v09"
            self.assertIn(tag, output)
            fl.add(output)
            ref.add(names(True, *args))
        self.assertEqual((len(fl), len(ref)), (8, 1))
        self.assertTrue(next(iter(ref))[1].startswith("WanH3_v15/REF2VA_"))
        motion, profile, temporal, timing = controls(ON, legacy=True, pace="H3 pace")
        result = names(False, False, False, True, False, profile, True, False, anchors,
                       (True, True), temporal, timing, motion)
        self.assertTrue(result[1].endswith("_h3pace_H3"))


if __name__ == "__main__":
    unittest.main()
