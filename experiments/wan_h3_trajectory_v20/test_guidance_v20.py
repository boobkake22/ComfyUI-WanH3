"""CPU coverage of the H3 image tokens, latent schedule and motion path."""
from itertools import product
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import torch

if __package__:
    from . import yaw_wan_h3_trajectory_v20 as nodes
else:
    import yaw_wan_h3_trajectory_v20 as nodes

# Reuse the synthetic Wan pan, H3 video and stereo audio from the bridge tests.
with patch.object(sys, "path", [str(Path(__file__).resolve().parents[1] /
                                     "wan_h3_trajectory_v18"), *sys.path]):
    import test_bridge_v18 as prior


FINISHES = ("High estimate", "One low step", "Finished window")
ADHERENCE = ("No reference", "Semantic only", "Partial", "Native")
BODY = ('integrated_multimodal_description: [Shot 1] At the table, she says '
        '"<d>[English] How’s your mom?</d>"\n\noverall_soundscape: Café voices.')


class GuidanceTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.fixture = prior.BridgeTests()
        cls.addClassCleanup(cls.fixture.doClassCleanups)
        cls.fixture.setUpClass()

    def setUp(self):
        self.fixture.setUp()
        self.draft = self.fixture.data.images
        self.av = self.fixture.data.av
        self.refs = nodes.References(self.draft[:1], self.draft[-1:], "Finished window",
                                     "Finished window", self.draft)
        self.clip, self.vae = object(), object()
        self.node = nodes.H3WanGuidance()
        # Exercise the real v0.20 wrapper with a stand-in for the native V3 node.
        self.encoder = Mock(side_effect=self.encode)
        native = SimpleNamespace(MiniMaxH3ImageToVideo=SimpleNamespace(execute=self.encoder))
        self.enterContext(patch.dict(sys.modules, {"comfy_extras.nodes_minimax_h3": native}))

    def encode(self, clip, vae, prompt, width, height, length, first_frame, last_frame):
        # MiniMaxH3ImageToVideo passes the present images to Qwen *before* creating
        # the VAE keyframes. Record those tokens independently of the latent rows.
        self.assertIs(clip, self.clip)
        self.assertIs(vae, self.vae)
        self.assertEqual((width, height), (896, 512))
        self.prompt = prompt
        self.frames = first_frame, last_frame
        video, _ = self.av["samples"].unbind()
        tokens, keyframes = [], []
        for frame, image, latent in ((0, first_frame, video[:, :, :1]),
                                     (length - 1, last_frame, video[:, :, -1:])):
            if image is not None:
                tokens.append(frame)
                keyframes.append(dict(resolved_frame_index=frame, latent=latent))
        meta = {"minimax_keyframes": keyframes} if keyframes else {}
        self.positive = [[tuple(tokens), meta]]
        return SimpleNamespace(result=(self.positive, self.av))

    def build(self, **changes):
        args = dict(references=self.refs, clip=self.clip, vae=self.vae, prompt=BODY,
                    width=896, height=512, length=124, sigmas=self.fixture.sigmas,
                    sampler=self.fixture.euler, opening_adherence="Semantic only",
                    closing_adherence="Semantic only", motion="H3 pace")
        args.update(changes)
        output = self.node.build(**args)
        positive, av, sampler, status = output["result"]
        self.assertIs(av, self.av)
        self.assertIsInstance(status, str)
        self.assertTrue(status.strip())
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
                        references=refs, opening_adherence=modes[0], closing_adherence=modes[1])
                    self.assertIs(sampler, self.fixture.euler)
                    visible = tuple(i for i, m in zip((0, 123), modes) if m != "No reference")
                    for image, expected, mode in zip(self.frames, (refs.opening, refs.closing), modes):
                        if mode == "No reference":
                            self.assertIsNone(image)
                        else:
                            torch.testing.assert_close(image, expected, rtol=0, atol=0)
                    effective, downgraded = [], []
                    for side, finish, mode in zip(("Opening", "Closing"), finishes, modes):
                        if finish != "Finished window" and mode in ("Partial", "Native"):
                            downgraded.append(side)
                            mode = "Semantic only"
                        self.assertIn(f"{side} · {mode}", status)
                        effective.append({"Partial": "Early 1", "Native": "Native"}.get(mode, "Semantic only"))
                    self.assertEqual(warning.call_count, len(downgraded))
                    self.assertEqual(len(self.warnings), len(downgraded))
                    for side in downgraded:
                        self.assertTrue(any(side in w and "Semantic only" in w for w in self.warnings))
                    expected, _ = self.fixture.build(positive=self.positive,
                                                     first=effective[0], last=effective[1])
                    torch.testing.assert_close(rows, expected, rtol=0, atol=0)
                    self.assertEqual(len(rows), 2 if "Early 1" in effective else 1)
                    for stage, (tokens, meta) in enumerate(rows):
                        self.assertEqual(tokens, visible)
                        anchored = [k["resolved_frame_index"] for k in meta.get("minimax_keyframes", ())]
                        self.assertEqual(anchored, [
                            index for index, mode in zip((0, 123), effective)
                            if mode == "Native" or (stage == 0 and mode == "Early 1")])
        self.assertEqual(self.encoder.call_count, 144)

    def test_alignment_uses_only_present_images_and_keeps_body(self):
        for opening, closing in product(("No reference", "Semantic only"), repeat=2):
            with self.subTest(opening=opening, closing=closing):
                self.build(opening_adherence=opening, closing_adherence=closing)
                self.assertTrue(self.prompt.endswith(BODY))
                header = self.prompt.split(BODY)[0]
                times = [t for t, mode in zip(("0.00", "5.17"), (opening, closing))
                         if mode != "No reference"]
                self.assertEqual(header.count("Picture "), len(times))
                for number, time in enumerate(times, 1):
                    self.assertIn(f"Picture {number} (from Shot 1) aligns with the {time}-second mark", header)
                if not times:
                    self.assertEqual(self.prompt, BODY)

    def test_lone_closing_at_fifteen_seconds(self):
        video = torch.empty(1, 24, 107, 12, 21)
        audio = torch.empty(1, 32, 2, 603)
        self.av = dict(samples=SimpleNamespace(is_nested=True, unbind=lambda: (video, audio)))
        rows, _, _ = self.build(opening_adherence="No reference", closing_adherence="Native",
                                length=360)  # Native 17k + 5 grid rounds this to 362.
        self.assertIn("Picture 1", self.prompt)
        self.assertNotIn("Picture 2", self.prompt)
        self.assertIn("15.08", self.prompt)
        self.assertEqual(rows[0][0], (361,))
        self.assertEqual(rows[0][1]["minimax_keyframes"][0]["resolved_frame_index"], 361)

    def test_phase_without_images_matches_previous_motion_and_preserves_audio(self):
        settings = dict(opening_adherence="No reference", closing_adherence="No reference")
        plain, native, _ = self.build(**settings)
        rows, guided, _ = self.build(**settings, motion="Phase")
        self.assertEqual(rows, plain)
        self.assertEqual(rows[0][0], ())
        self.assertNotIn("minimax_keyframes", rows[0][1])
        _, previous = self.fixture.build(positive=self.positive, pace="Phase")
        paths = [self.fixture.trajectory(s, self.fixture.sigmas) for s in (native, guided, previous)]
        self.assertTrue(torch.equal(paths[1], paths[2]))
        cut = self.fixture.data.cut
        self.assertFalse(torch.equal(paths[0][1, ..., :cut], paths[1][1, ..., :cut]))
        self.assertTrue(torch.equal(paths[0][1, ..., cut:], paths[1][1, ..., cut:]))
        with self.assertRaises(ValueError):
            self.build(**settings, motion="Phase", references=self.refs._replace(draft=self.draft[:-1]))

    def test_invalid_provenance_or_modes_fail_before_encoding(self):
        for change in (dict(references=tuple(self.refs)),
                       dict(references=self.refs._replace(closing_finish="unknown")),
                       dict(references=self.refs._replace(opening=None)),
                       dict(width=768, motion="Phase"),
                       dict(opening_adherence="unknown"), dict(closing_adherence="unknown"),
                       dict(motion="unknown")):
            with self.assertRaises(ValueError):
                self.build(**change)
        self.encoder.assert_not_called()

    def test_mistagged_visual_anchor_cannot_bypass_the_guard(self):
        def wrong_index(*args, **kwargs):
            rows, av = self.encode(*args, **kwargs).result
            rows[0][1]["minimax_keyframes"][-1]["resolved_frame_index"] = 122
            return SimpleNamespace(result=(rows, av))

        self.encoder.side_effect = wrong_index
        with self.assertRaisesRegex(ValueError, "Unexpected H3 image anchor"):
            self.build(references=self.refs._replace(closing_finish="High estimate"),
                       opening_adherence="Native", closing_adherence="Semantic only")


if __name__ == "__main__":
    unittest.main()
