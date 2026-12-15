"""CPU integration tests for reference policy, H3 conditioning and Phase."""

import unittest
from itertools import product
from types import SimpleNamespace
from unittest.mock import Mock, patch

import torch

from wanh3 import nodes

if __package__:
    from .helpers import install_modules
else:
    from helpers import install_modules


FINISHES = ("High estimate", "One low step", "Finished window")
ADHERENCE = ("No reference", "Semantic only", "Partial", "Native")
BODY = (
    "integrated_multimodal_description: [Shot 1] At the table, she says "
    '"<d>[English] How’s your mom?</d>"\n\noverall_soundscape: Café voices.'
)


class KSampler:
    def __init__(self, sampler_function, extra_options=None, inpaint_options=None):
        self.sampler_function = sampler_function
        self.extra_options = extra_options or {}
        self.inpaint_options = inpaint_options or {}


def to_d(x, sigma, denoised):
    return (x - denoised) / sigma


def sample_euler(model, x, sigmas, extra_args=None, callback=None, disable=None):
    for i, (sigma, following) in enumerate(zip(sigmas, sigmas[1:])):
        clean = model(x, sigma.expand(x.shape[0]), **(extra_args or {}))
        if callback:
            callback(dict(i=i, x=x, denoised=clean, sigma=sigma, sigma_hat=sigma))
        x = x + to_d(x, sigma, clean) * (following - sigma)
    return x


def joint_latent(video, audio):
    return {"samples": SimpleNamespace(is_nested=True, unbind=lambda: (video, audio))}


class GuidanceTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.addClassCleanup(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(1)
        # The Wan pan stops partway through the shot. H3 predicts a later stop.
        rng = torch.Generator().manual_seed(42)
        field = torch.rand((48, 84, 3), generator=rng)
        cls.draft = torch.stack([field.roll(min(i, 43), 1) for i in range(81)])
        features = torch.randn((24, 16, 28), generator=rng)
        cls.video = torch.stack([features.roll(min(i, 26), 2) for i in range(37)], 1)[None]
        cls.audio = torch.linspace(-1, 1, 32 * 2 * 207).reshape(1, 32, 2, 207)

    def setUp(self):
        self.av = joint_latent(self.video, self.audio)
        self.refs = nodes.References(
            self.draft[:1], self.draft[-1:], "Finished window", "Finished window", self.draft
        )
        self.clip, self.vae = object(), object()
        self.sigmas = torch.linspace(1.0, 0.0, 9)
        self.euler = KSampler(sample_euler)
        self.node = nodes.H3WanGuidance()
        self.encoder = Mock(side_effect=self.encode)
        native = SimpleNamespace(MiniMaxH3ImageToVideo=SimpleNamespace(execute=self.encoder))
        sampling = SimpleNamespace(sample_euler=sample_euler, to_d=to_d, trange=lambda n, **kwargs: range(n))
        comfy = SimpleNamespace(
            k_diffusion=SimpleNamespace(sampling=sampling),
            samplers=SimpleNamespace(KSAMPLER=KSampler),
            latent_formats=SimpleNamespace(
                MiniMaxH3Video=SimpleNamespace(latent_rgb_factors=torch.eye(24, 3).tolist())
            ),
        )
        install_modules(
            self,
            {
                "comfy_extras.nodes_minimax_h3": native,
                "comfy": comfy,
                "comfy.latent_formats": comfy.latent_formats,
                "comfy.k_diffusion": comfy.k_diffusion,
                "comfy.k_diffusion.sampling": sampling,
                "comfy.samplers": comfy.samplers,
            },
        )

    def encode(self, clip, vae, prompt, width, height, length, first_frame, last_frame):
        # Record Qwen's input images independently of the later visual anchor rows.
        self.assertIs(clip, self.clip)
        self.assertIs(vae, self.vae)
        video, _ = self.av["samples"].unbind()
        self.assertEqual((width, height), (video.shape[-1] * 16, video.shape[-2] * 16))
        self.prompt = prompt
        self.frames = first_frame, last_frame
        tokens, keyframes = [], []
        for frame, image, latent in (
            (0, first_frame, video[:, :, :1]),
            (length - 1, last_frame, video[:, :, -1:]),
        ):
            if image is not None:
                tokens.append(frame)
                keyframes.append(dict(resolved_frame_index=frame, latent=latent))
        meta = {"minimax_keyframes": keyframes} if keyframes else {}
        self.positive = [[tuple(tokens), meta]]
        return SimpleNamespace(result=(self.positive, self.av))

    def build(self, **changes):
        args = dict(
            references=self.refs,
            clip=self.clip,
            vae=self.vae,
            prompt=BODY,
            width=448,
            height=256,
            length=124,
            sigmas=self.sigmas,
            sampler=self.euler,
            opening_adherence="Semantic only",
            closing_adherence="Semantic only",
            motion="H3 pace",
        )
        args.update(changes)
        output = self.node.build(**args)
        positive, av, sampler, status = output["result"]
        self.assertIs(av, self.av)
        self.assertIn(f"Motion · {args['motion']}", status)
        self.assertEqual(output["ui"]["yaw_v20_settings"], [status])
        self.warnings = output["ui"]["yaw_v20_warnings"]
        self.assertEqual(self.prompt.count(args["prompt"]), 1)
        return positive, sampler, status

    @patch.object(nodes.logging, "warning")
    def test_all_144_endpoint_combinations(self, warning):
        for finishes in product(FINISHES, repeat=2):
            refs = self.refs._replace(opening_finish=finishes[0], closing_finish=finishes[1])
            for modes in product(ADHERENCE, repeat=2):
                with self.subTest(finishes=finishes, modes=modes):
                    warning.reset_mock()
                    rows, sampler, status = self.build(
                        references=refs, opening_adherence=modes[0], closing_adherence=modes[1]
                    )
                    self.assertIs(sampler, self.euler)
                    visible = tuple(i for i, m in zip((0, 123), modes) if m != "No reference")
                    for image, expected, mode in zip(self.frames, (refs.opening, refs.closing), modes):
                        self.assertIs(image, None if mode == "No reference" else expected)
                    effective, downgraded = [], []
                    for side, finish, mode in zip(("Opening", "Closing"), finishes, modes):
                        if finish != "Finished window" and mode in ("Partial", "Native"):
                            downgraded.append(side)
                            mode = "Semantic only"
                        self.assertIn(f"{side} · {mode}", status)
                        effective.append(mode)
                    self.assertEqual(warning.call_count, len(downgraded))
                    self.assertEqual(len(self.warnings), len(downgraded))
                    for side in downgraded:
                        self.assertTrue(any(side in w and "Semantic only" in w for w in self.warnings))
                    self.assertEqual(len(rows), 2 if "Partial" in effective else 1)
                    if len(rows) == 2:
                        # The first two Euler predictions use 1 and 0.875. Comfy
                        # includes both bounds, so the rows must meet between them.
                        self.assertEqual(rows[0][1]["timestep_end"], 0.9375)
                        self.assertEqual(rows[1][1]["timestep_start"], 0.9375)
                    for stage, (tokens, meta) in enumerate(rows):
                        self.assertEqual(tokens, visible)
                        anchors = [k["resolved_frame_index"] for k in meta.get("minimax_keyframes", ())]
                        self.assertEqual(
                            anchors,
                            [
                                index
                                for index, mode in zip((0, 123), effective)
                                if mode == "Native" or (stage == 0 and mode == "Partial")
                            ],
                        )
        self.assertEqual(self.encoder.call_count, 144)

    def test_alignment_uses_the_base_guide_template_for_each_image_combination(self):
        # Compare the actual string passed to the native H3 encoder, including punctuation.
        headers = {
            ("No reference", "No reference"): "",
            ("Semantic only", "No reference"): (
                "For the target video, at 0.00 seconds into the target video, "
                "<Picture 1> (from [Shot 1]) is fully referenced."
            ),
            ("No reference", "Semantic only"): (
                "How the reference pictures align with the target video — "
                "<Picture 1> (from [Shot 1]) aligns with the 5.17-second mark of the target video."
            ),
            ("Semantic only", "Semantic only"): (
                "How the reference pictures align with the target video — "
                "Picture 1 (from Shot 1) aligns with the 0.00-second mark of the target video; "
                "Picture 2 (from Shot 1) aligns with the 5.17-second mark of the target video."
            ),
        }
        for (opening, closing), header in headers.items():
            with self.subTest(opening=opening, closing=closing):
                self.build(opening_adherence=opening, closing_adherence=closing, length=120)
                self.assertEqual(self.prompt, f"{header}\n\n{BODY}" if header else BODY)

    def test_auto_alignment_defaults_to_on_for_older_workflows(self):
        self.build()
        original = self.prompt
        self.assertTrue(original.startswith("How the reference pictures align"))
        self.build(auto_prompt_header=True)
        self.assertEqual(self.prompt, original)

    def test_manual_prompt_passes_through_with_the_selected_images(self):
        # Preserve a caller-supplied header, whitespace, cut times and dialogue verbatim.
        prompt = (
            "  Custom picture alignment.\r\n\r\n"
            "integrated_multimodal_description: [Shot 1] A table. "
            "[Shot 2] At 00:03.500, she says <d>[English] Café?</d>  \n"
        )
        for opening, closing in product(("No reference", "Native"), repeat=2):
            with self.subTest(opening=opening, closing=closing):
                rows, sampler, _ = self.build(
                    prompt=prompt,
                    opening_adherence=opening,
                    closing_adherence=closing,
                    auto_prompt_header=False,
                )
                self.assertEqual(self.prompt, prompt)
                self.assertIs(sampler, self.euler)
                expected = tuple(i for i, mode in zip((0, 123), (opening, closing)) if mode == "Native")
                tokens, meta = rows[0]
                self.assertEqual(tokens, expected)
                self.assertEqual(
                    tuple(k["resolved_frame_index"] for k in meta.get("minimax_keyframes", ())), expected
                )

    @patch.object(nodes.logging, "warning")
    def test_manual_prompt_preserves_phase_and_unfinished_anchor_guard(self, warning):
        rows, sampler, _ = self.build(
            references=self.refs._replace(opening_finish="High estimate"),
            opening_adherence="Native",
            closing_adherence="Partial",
            motion="Phase",
            auto_prompt_header=False,
        )
        self.assertEqual(self.prompt, BODY)
        self.assertIsNot(sampler, self.euler)
        warning.assert_called_once()
        self.assertEqual(rows[0][0], (0, 123))
        self.assertEqual([k["resolved_frame_index"] for k in rows[0][1]["minimax_keyframes"]], [123])
        self.assertNotIn("minimax_keyframes", rows[1][1])

    def test_final_shot_comes_from_the_visual_timeline(self):
        body = (
            "integrated_multimodal_description: [Shot 1] Two actors wait. "
            "[Shot 2] At 00:02.100, the camera cuts to a slate.\n"
            "[Shot 3] At 00:03.500, the camera cuts to an actor saying "
            "<d>[English] Is this [Shot 7]?</d>\n\n"
            "overall_soundscape: The clatter from [Shot 2] fades.\n\n"
            "non_diegetic_music: A reprise of [Shot 1]."
        )
        for opening, label in (
            ("No reference", "<Picture 1> (from [Shot 3])"),
            ("Native", "Picture 2 (from Shot 3)"),
        ):
            with self.subTest(opening=opening):
                self.build(prompt=body, opening_adherence=opening, closing_adherence="Partial")
                header, encoded_body = self.prompt.split("\n\n", 1)
                self.assertTrue(
                    header.endswith(f"{label} aligns with the 5.17-second mark of the target video.")
                )
                self.assertEqual(encoded_body, body)

    def test_unstructured_prompt_defaults_to_one_shot(self):
        self.build(prompt="A dancer turns.", opening_adherence="No reference")
        self.assertIn("<Picture 1> (from [Shot 1])", self.prompt)

    def test_lone_closing_at_fifteen_seconds(self):
        self.av = joint_latent(torch.empty(1, 24, 107, 16, 28), torch.empty(1, 32, 2, 603))
        rows, _, _ = self.build(
            opening_adherence="No reference", closing_adherence="Native", length=360
        )  # Native 17k + 5 grid rounds this to 362.
        self.assertIn("Picture 1", self.prompt)
        self.assertNotIn("Picture 2", self.prompt)
        self.assertIn("15.08", self.prompt)
        self.assertEqual(rows[0][0], (361,))
        self.assertEqual(rows[0][1]["minimax_keyframes"][0]["resolved_frame_index"], 361)

    def test_releasing_visual_anchors_keeps_paired_audio_and_encoder_output(self):
        def paired(*args, **kwargs):
            result = self.encode(*args, **kwargs)
            meta = self.positive[0][1]
            meta["minimax_keyframes"][0]["audio_latent"] = self.audio
            meta["minimax_visual_cond_noise_aug"] = 0.1
            return result

        self.encoder.side_effect = paired
        rows, _, _ = self.build(opening_adherence="Partial")
        initial, released = (meta for _, meta in rows)
        self.assertEqual(initial["minimax_visual_cond_noise_aug"], 0.1)
        self.assertNotIn("minimax_visual_cond_noise_aug", released)
        self.assertIs(released["minimax_keyframes"][0]["audio_latent"], self.audio)
        self.assertNotIn("latent", released["minimax_keyframes"][0])
        original = self.positive[0][1]
        self.assertIn("latent", original["minimax_keyframes"][0])
        self.assertEqual(len(original["minimax_keyframes"]), 2)
        self.assertNotIn("timestep_end", original)

    def test_invalid_provenance_or_modes_fail_before_encoding(self):
        for change in (
            dict(references=tuple(self.refs)),
            dict(references=self.refs._replace(closing_finish="unknown")),
            dict(references=self.refs._replace(opening=None)),
            dict(width=450),
            dict(height=0),
            dict(length=4),
            dict(width=384, motion="Phase"),
            dict(length=362, motion="Phase"),
            dict(motion="Phase", references=self.refs._replace(draft=self.draft[:-1])),
            dict(opening_adherence="unknown"),
            dict(closing_adherence="unknown"),
            dict(motion="unknown"),
        ):
            with self.assertRaises(ValueError):
                self.build(**change)
        self.encoder.assert_not_called()

    def test_phase_allows_rounded_picker_sizes_without_resizing_references(self):
        for ww, wh, width, height in (
            (1280, 720, 1280, 736),
            (720, 1280, 736, 1280),
            (1104, 816, 736, 576),
            (816, 1104, 576, 736),
        ):
            with self.subTest(wan=(ww, wh), h3=(width, height)):
                # Expanded views avoid allocating full-resolution clips in CPU tests.
                draft = torch.zeros(1).expand(81, wh, ww, 3)
                refs = nodes.References(draft[:1], draft[-1:], "Finished window", "High estimate", draft)
                video = torch.zeros(1).expand(1, 24, 37, height // 16, width // 16)
                self.av = joint_latent(video, self.audio)
                _, sampler, _ = self.build(
                    references=refs, width=width, height=height, motion="Phase", opening_adherence="Native"
                )
                self.assertIsNot(sampler, self.euler)
                self.assertIs(self.frames[0], refs.opening)
                self.assertIs(self.frames[1], refs.closing)

    def test_phase_aspect_limit_is_inclusive_and_symmetric(self):
        for width, height in ((1696, 1600), (1600, 1696)):
            nodes._check_phase_aspect(1600, 1600, width, height)
            nodes._check_phase_aspect(width, height, 1600, 1600)
        for width, height in ((1728, 1600), (1600, 1728), (1280, 720)):
            with self.assertRaisesRegex(ValueError, "6%"):
                nodes._check_phase_aspect(1600, 1600, width, height)
            with self.assertRaisesRegex(ValueError, "6%"):
                nodes._check_phase_aspect(width, height, 1600, 1600)

    def test_large_mismatch_stays_available_with_h3_pace(self):
        draft = torch.zeros(1).expand(81, 480, 640, 3)
        refs = self.refs._replace(draft=draft)
        with self.assertRaisesRegex(ValueError, "640.*480.*448.*256.*H3 pace"):
            self.build(references=refs, motion="Phase")
        self.encoder.assert_not_called()
        self.assertIs(self.build(references=refs, motion="H3 pace")[1], self.euler)

    def test_mistagged_visual_anchor_cannot_bypass_the_guard(self):
        def wrong_index(*args, **kwargs):
            rows, av = self.encode(*args, **kwargs).result
            rows[0][1]["minimax_keyframes"][-1]["resolved_frame_index"] = 122
            return SimpleNamespace(result=(rows, av))

        self.encoder.side_effect = wrong_index
        with self.assertRaisesRegex(ValueError, "Unexpected H3 image anchor"):
            self.build(
                references=self.refs._replace(closing_finish="High estimate"),
                opening_adherence="Native",
                closing_adherence="Semantic only",
            )

    def test_partial_needs_two_separable_intervals(self):
        one = torch.tensor(1.0)
        adjacent = torch.nextafter(one, torch.tensor(0.0))
        for sigmas in (
            torch.tensor([1.0, 0.0]),
            torch.tensor([1.0, 0.7, 0.7, 0.0]),
            torch.tensor([1.0, 0.8, float("nan")]),
            torch.tensor([one, adjacent, 0.0]),
        ):
            with self.subTest(sigmas=sigmas), self.assertRaises(ValueError):
                self.build(opening_adherence="Partial", sigmas=sigmas)

    def trajectory(self, solver):
        # Fixed clean predictions isolate the sampler's direct contribution
        # from changes that a real model could pass between audio and video.
        clean = torch.cat((self.video.flatten(), self.audio.flatten())).view(1, 1, -1)
        calls, states = [], []

        def predict(x, sigma, seed):
            self.assertEqual(seed, 42)
            calls.append(sigma.item())
            return clean

        def capture(event):
            self.assertEqual(event["i"], len(states))
            states.append(event["x"].clone())

        final = solver.sampler_function(
            predict,
            torch.zeros_like(clean),
            self.sigmas,
            extra_args={"seed": 42},
            callback=capture,
            disable=True,
        )
        self.assertEqual(calls, self.sigmas[:-1].tolist())
        self.assertEqual(len(states), 8)
        states = torch.stack([*states, final])
        self.assertTrue(torch.isfinite(states).all())
        return states, clean

    def test_phase_without_image_anchors_corrects_only_early_video_steps(self):
        settings = dict(opening_adherence="No reference", closing_adherence="No reference")
        plain, native, _ = self.build(**settings)
        rows, guided, _ = self.build(**settings, motion="Phase")
        self.assertEqual(rows, plain)
        self.assertEqual(rows, [[(), {}]])
        baseline, clean = self.trajectory(native)
        states, _ = self.trajectory(guided)
        cut = self.video.numel()
        torch.testing.assert_close(states[..., cut:], baseline[..., cut:], rtol=0, atol=0)
        # Subtract the Euler step from each accepted state. A fixed prediction
        # gives the same correction field at gains 0.04, 0.03, 0.02 and 0.01.
        corrections = []
        for i, (sigma, following) in enumerate(zip(self.sigmas, self.sigmas[1:])):
            x = states[i]
            expected = x + to_d(x, sigma, clean) * (following - sigma)
            corrections.append((states[i + 1] - expected)[..., :cut])
        self.assertGreater(corrections[0].abs().max().item(), 1e-5)
        for i in range(1, 4):
            torch.testing.assert_close(corrections[i], corrections[0] * ((4 - i) / 4), rtol=0, atol=3e-7)
        for late in corrections[4:]:
            self.assertEqual(late.count_nonzero().item(), 0)

    def test_phase_has_no_effect_without_wan_motion_evidence(self):
        refs = self.refs._replace(draft=torch.zeros_like(self.draft))
        _, guided, _ = self.build(references=refs, motion="Phase")
        actual, _ = self.trajectory(guided)
        expected, _ = self.trajectory(self.euler)
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)

    def test_phase_rejects_nonstandard_solvers(self):
        for modified in (
            KSampler(sample_euler, extra_options={"s_churn": 0.1}),
            KSampler(sample_euler, inpaint_options={"random": True}),
            KSampler(lambda *args: None),
        ):
            self.assertIs(self.build(sampler=modified)[1], modified)
            with self.assertRaises(ValueError):
                self.build(sampler=modified, motion="Phase")

    def test_phase_rejects_mismatched_sampling_inputs_before_prediction(self):
        _, guided, _ = self.build(motion="Phase")
        predict = Mock()
        packed = torch.zeros(1, 1, self.video.numel() + self.audio.numel())
        for x, sigmas, extra in (
            (packed[..., :-1], self.sigmas, {}),
            (packed, self.sigmas[1:], {}),
            (packed, self.sigmas, {"denoise_mask": torch.ones(1)}),
        ):
            with self.assertRaises(ValueError):
                guided.sampler_function(predict, x, sigmas, extra_args=extra, disable=True)
        predict.assert_not_called()


if __name__ == "__main__":
    unittest.main()
