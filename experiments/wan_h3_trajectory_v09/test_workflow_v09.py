"""Workflow routing, trial labels and native H3 still shape."""
import json
import sys
import unittest
from itertools import product
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import torch

if __package__:
    from . import yaw_wan_h3_trajectory_v09 as bridge
else:
    import yaw_wan_h3_trajectory_v09 as bridge


class WorkflowTests(unittest.TestCase):
    def test_all_combinations_and_ref_names(self):
        anchors, = bridge.v7.H3Experiment().build("Semantic only", "Early 1", 4, 4)
        regular = bridge.v8.Temporal(.65, 24)
        names = bridge.H3TrialNames().build
        labels, ref = set(), set()
        for raw, early, soft in product((False, True), repeat=3):
            plan, = bridge.H3Timing().build(raw, early, soft, "68", 1, 4, .05, 3)
            args = False, False, True, False, "Hold", True, False, anchors, (True, True), regular, plan
            original, final = names(False, *args)
            self.assertTrue(original.startswith("WanH3_v09/FL2VA_"))
            self.assertIn(f"_i{int(raw)}e{int(early)}l{int(soft)}", final)
            self.assertEqual(original.removesuffix("_reference"), final.removesuffix("_H3"))
            labels.add(final)
            ref.add(names(True, *args))
        self.assertEqual(len(labels), 8)
        self.assertEqual(len(ref), 1)
        self.assertTrue(next(iter(ref))[0].startswith("WanH3_v09/REF2VA_"))

    def test_early_only_filename_records_coverage_and_context(self):
        plan, = bridge.H3Timing().build(False, True, False, "", 1, 4, .05, 3)
        ends, = bridge.v7.H3Experiment().build("Native", "Early 1", 4, 4)
        names = bridge.H3TrialNames().build
        args = False, False, False, True, False, "Off", True, False, ends
        labels = {names(*args, c, bridge.v8.Temporal(0., f), plan)[1]
                  for c in product((True, False), repeat=2) for f in (12, 24)}
        self.assertEqual(len(labels), 8)

    def test_native_still_encode_and_lazy_status(self):
        images = torch.rand(1, 32, 48, 4)

        def resize(x, width, height, method, crop):
            self.assertEqual(tuple(x.shape), (1, 3, 32, 48))
            self.assertEqual((width, height, method, crop), (96, 64, "lanczos", "center"))
            return torch.nn.functional.interpolate(x, (height, width))

        with patch.dict(sys.modules, {"comfy.utils": SimpleNamespace(common_upscale=resize)}):
            result = bridge._encode_still(SimpleNamespace(encode=lambda image: image), images, 64, 96)
            self.assertEqual(tuple(result.shape), (1, 64, 96, 3))
        for enabled in (False, True):
            plan, = bridge.H3Timing().build(enabled, False, False, "68", 1, 4, .05, 3)
            check = bridge.H3Endpoints().check_lazy_status
            self.assertEqual(check([], None, (), 124, plan, None, None, None),
                             ["images", "vae", "av_latent"] if enabled else [])

    def test_comparison_graph(self):
        folder = Path(__file__).resolve().parent
        def read(f):
            g = json.loads(next(f.glob("*.json")).read_text())
            return {n["id"]: n for n in g["nodes"]}, {e[0]: e[1:] for e in g["links"]}
        nodes, links = read(folder)
        prior, old_links = read(folder.parent / "wan_h3_trajectory_v08")
        self.assertTrue(all(links[i] == edge for i, edge in old_links.items()))
        for i in (10, 11, 12, 40, 42, 43, 44, 56, 57, 59, 1337, 427, 48, 54, 578):
            self.assertEqual(nodes[i]["widgets_values"], prior[i]["widgets_values"])
        self.assertEqual(nodes[61]["widgets_values"], [False, False, False, "68", 1, 4, .05, 3])
        def source(i, name):
            pin = next(q for q in nodes[i]["inputs"] if q["name"] == name)
            return links[pin["link"]][:2]
        for i in (22, 50, 58):
            self.assertEqual(source(i, "timing"), [61, 0])
        self.assertEqual(source(58, "images"), [20, 0])
        self.assertEqual(source(58, "av_latent"), [47, 1])
        self.assertEqual(source(58, "vae"), [674, 0])
        self.assertEqual(source(51, "on_false"), [58, 0])


if __name__ == "__main__":
    unittest.main()
