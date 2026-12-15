"""CPU checks for the v0.6 endpoint controls and workflow wiring."""
import json
import unittest
from itertools import product
from pathlib import Path
from unittest.mock import patch

import torch

if __package__:
    from . import yaw_wan_h3_trajectory_v06 as bridge
else:
    import yaw_wan_h3_trajectory_v06 as bridge


def active(rows, sigma):
    return [m for _, m in rows if m.get("timestep_end", 0.) <= sigma <= m.get("timestep_start", 1.)]


class EndpointTests(unittest.TestCase):
    def setUp(self):
        t = torch.arange(8, 0, -1) / 8
        self.sigmas = torch.cat((12*t / (1 + 11*t), torch.zeros(1)))
        # Test across temporal slices, channels and a second example in the batch.
        self.latent = torch.arange(2*24*2*8*12).reshape(2, 24, 2, 8, 12).float().remainder(17)
        self.tokens = torch.randn(1, 8, 4)
        self.audio = torch.ones(1, 32, 2, 4)
        self.frames = [{"resolved_frame_index": 0, "latent": self.latent, "audio_latent": self.audio},
                       {"resolved_frame_index": 123, "latent": self.latent + 1}]
        self.meta = {"minimax_keyframes": self.frames, "minimax_token_tags": torch.arange(8)}
        self.positive = [[self.tokens, self.meta]]

    def test_all_combinations_match_schedules_names_and_guide_requests(self):
        original = self.latent.clone()
        names = set()
        for early, low, strong in product((False, True), repeat=3):
            for steps in ([1, 2] if early else [1]):
                plan, boost = bridge.H3Experiment().build(early, steps, low, 4, strong)
                rows, = bridge.H3Endpoints().build(self.positive, self.sigmas, plan)
                label = bridge.H3TrialNames().build(False, False, False, True, False, False,
                                                   True, True, plan, boost, True)[1]
                self.assertNotIn(label, names)
                names.add(label)
                self.assertEqual("semantic" in label, not (early or low))
                self.assertEqual("_ext1" in label, strong)
                self.assertEqual("structurestrong" in label, strong)
                lazy = bridge.H3Guidance().check_lazy_status(None, None, False, False, .35, .25, 4, True, boost)
                self.assertEqual(lazy or [], ["guide_latent"] if strong else [])
                for tokens, meta in rows:
                    self.assertIs(tokens, self.tokens)
                    self.assertIs(meta["minimax_token_tags"], self.meta["minimax_token_tags"])
                for i, sigma in enumerate(self.sigmas[:-1]):
                    row, = active(rows, sigma)
                    frames = row["minimax_keyframes"]
                    self.assertIs(frames[0]["audio_latent"], self.audio)
                    if (early and i < steps) or (low and not early):
                        for j, f in enumerate(frames):
                            self.assertEqual(f["resolved_frame_index"], (0, 123)[j])
                            if low:
                                self.assertFalse(torch.equal(f["latent"], self.frames[j]["latent"]))
                            else:
                                self.assertIs(f["latent"], self.frames[j]["latent"])
                    else:
                        self.assertEqual(len(frames), 1)
                        self.assertNotIn("latent", frames[0])
        self.assertTrue(torch.equal(original, self.latent))
        self.assertIs(self.meta["minimax_keyframes"], self.frames)
        self.assertEqual(len(names), 12)

    def test_spatial_filter_preserves_dc_and_rejects_checkerboard(self):
        dc = torch.arange(2*24*2).reshape(2,24,2,1,1).float()
        pattern = (torch.arange(48)[:,None]+torch.arange(84)[None,:]) % 2 * 2 - 1
        x = (dc + pattern).to(torch.bfloat16)
        y = bridge._lowpass(x, 4)
        self.assertEqual(y.dtype, x.dtype)
        self.assertEqual(y.shape, x.shape)
        torch.testing.assert_close(y.float(), dc.expand_as(x))
        self.assertEqual(y.device, x.device)

    def test_semantic_only_uses_v05_and_drops_all_video_anchors(self):
        plan, _ = bridge.H3Experiment().build(False, 1, False, 4, False)
        original = [[self.tokens, {"minimax_keyframes": [self.frames[1]]}]]
        rows, = bridge.H3Endpoints().build(original, self.sigmas, plan)
        self.assertEqual(rows, bridge.v5.H3Endpoints().build(original, self.sigmas, "Semantic only", .85)[0])
        self.assertNotIn("minimax_keyframes", rows[0][1])

    def test_invalid_schedules_and_preexisting_bounds(self):
        for s in ([1., .5, 0.], [1., .9, .9, 0.], [1., .5, .7, 0.], [1., float("nan"), .5, 0.]):
            with self.assertRaises(ValueError):
                bridge._release_cut(torch.tensor(s), 2)
        with self.assertRaises(ValueError):
            bridge.H3Endpoints().build([[self.tokens, {**self.meta, "timestep_start": .9}]],
                                       self.sigmas, bridge.Anchors(1, 4))

    def test_strong_overrides_standard_independently(self):
        for color, structure, extend, strong in product((False,True), repeat=4):
            with patch.object(bridge.v5.H3Guidance, "build") as build:
                bridge.H3Guidance().build("av", "guide", color, structure, .35, .25, 4, extend, strong)
                build.assert_called_once_with("av", "guide", color, strong or structure, .35,
                                             .65 if strong else .25, 6 if strong else 4, extend)

    def test_workflow_matches_inputs(self):
        g = json.loads(next(Path(__file__).parent.glob("*v0_6.json")).read_text())
        nodes = {n["id"]: n for n in g["nodes"]}
        links = {l[0]: l for l in g["links"]}
        self.assertEqual(nodes[56]["widgets_values"], [False, 1, False, 4, False])
        self.assertEqual([nodes[k]["widgets_values"][0] for k in (42,43,44,57)], [False,False,False,True])
        for i in (22,50,56,58):
            n = nodes[i]
            cls = bridge.NODE_CLASS_MAPPINGS[n["type"]]
            fields = cls.INPUT_TYPES()["required"]
            self.assertEqual(tuple(p["type"] for p in n["outputs"]), cls.RETURN_TYPES)
            for j,p in enumerate(n["inputs"]):
                link, src, slot, dst, pin, typ = links[p["link"]]
                self.assertEqual((i, j, fields[p["name"]][0]), (dst, pin, typ))
                self.assertIn(link, nodes[src]["outputs"][slot]["links"])
                self.assertEqual(nodes[src]["outputs"][slot]["type"], typ)
                self.assertLess(nodes[src]["order"], n["order"])


if __name__ == "__main__":
    unittest.main()
