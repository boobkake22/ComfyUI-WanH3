"""Offline checks for both installs, the five controls, and the complete UI graph."""
import importlib.util
from itertools import combinations
import json
from pathlib import Path
from runpy import run_path
from tempfile import TemporaryDirectory
import unittest
from zipfile import ZipFile

import torch

import build_bundle as packages
import build_workflow as workflow
import yaw_wan_h3_trajectory_v20 as nodes


SAMPLES = (workflow.SAMPLE, workflow.BASE_SAMPLE)
GRAPHS = (workflow.WORKFLOW, workflow.PLANNER_WORKFLOW, *SAMPLES)


def load(path):
    spec = importlib.util.spec_from_file_location("_test_v20_install", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class Installation(unittest.TestCase):
    def test_install_both_archives(self):
        for incremental in (False, True):
            with self.subTest(incremental=incremental), TemporaryDirectory() as td:
                root = Path(td).resolve()
                archive = packages.UPDATE if incremental else packages.BUNDLE
                packages.verify(incremental=incremental)
                packages.build(root / archive.name, incremental=incremental)
                self.assertEqual(archive.read_bytes(), (root / archive.name).read_bytes())
                if incremental:
                    old_zip = root / "v19.zip"
                    run_path(str(packages.PREVIOUS))["build"](old_zip)
                    with ZipFile(old_zip) as z:
                        self.assertFalse(set(z.namelist()) & set(packages.members(True)))
                        z.extractall(root)
                with ZipFile(archive) as z:
                    graphs = [f for f in z.namelist() if f.endswith(".json")]
                    expected = {"user/default/workflows/" + path.name: path for path in SAMPLES}
                    self.assertCountEqual(graphs, expected.keys())
                    for name, path in expected.items():
                        self.assertEqual(z.read(name), path.read_bytes())
                    self.assertTrue(all(f.startswith(packages.PACKAGE + "/") for f in z.namelist()
                                        if f.startswith("custom_nodes/")))
                    z.extractall(root)
                addon = root / packages.PACKAGE
                installed = load(addon / "__init__.py")
                self.assertEqual(installed.NODE_DISPLAY_NAME_MAPPINGS, nodes.NODE_DISPLAY_NAME_MAPPINGS)
                self.assertTrue((addon / installed.WEB_DIRECTORY / "guidance.js").is_file())
                for engine in (installed.v18, installed.v19, installed.v18.v16, installed.v18.v17):
                    self.assertTrue(Path(engine.__file__).is_relative_to(root))
                self.assertEqual(set(installed.NODE_CLASS_MAPPINGS), set(nodes.NODE_CLASS_MAPPINGS))
                for t, cls in installed.NODE_CLASS_MAPPINGS.items():
                    self.assertEqual(cls.INPUT_TYPES(), nodes.NODE_CLASS_MAPPINGS[t].INPUT_TYPES())


class Workflow(unittest.TestCase):
    def test_public_names_and_saved_node_ids(self):
        expected = {"YAWWanReferencePreparationV20": "WanH3 Reference Preparation",
                    "YAWH3WanGuidanceV20": "WanH3 Wan Guidance"}
        self.assertEqual(nodes.NODE_DISPLAY_NAME_MAPPINGS, expected)
        self.assertEqual(set(nodes.NODE_CLASS_MAPPINGS), set(expected))
        for path in GRAPHS:
            with self.subTest(workflow=path.name):
                graph = json.loads(path.read_text())
                self.assertCountEqual([(n["type"], n["title"]) for n in graph["nodes"]
                                       if n["type"] in expected], list(expected.items()))

    def setUp(self):
        self.w = json.loads(workflow.WORKFLOW.read_text(encoding="utf-8"))
        self.n = {n["id"]: n for n in self.w["nodes"]}
        self.links = {(dst, self.n[dst]["inputs"][slot]["name"]): (src, port)
                      for _, src, port, dst, slot, _ in self.w["links"]}

    def test_graph_and_layout(self):
        for path in GRAPHS:
            with self.subTest(path=path.name):
                w = json.loads(path.read_text())
                self.assertEqual(w, workflow.build(planner=path == workflow.PLANNER_WORKFLOW,
                                                   sample=path in SAMPLES,
                                                   base_only=path == workflow.BASE_SAMPLE))
                self.check_layout(w)

    def check_layout(self, w):
        n = {node["id"]: node for node in w["nodes"]}
        links = {(a[3], a[4]) for a in w["links"]}
        self.assertEqual(len(n), len(w["nodes"]))
        self.assertEqual(max(n), w["last_node_id"])
        self.assertEqual(len(links), w["last_link_id"])
        self.assertEqual(len(links), len(w["links"]))
        for lid, src, port, dst, slot, t in w["links"]:
            sender = n[src]["outputs"][port]
            receiver = n[dst]["inputs"][slot]
            self.assertLess(n[src]["order"], n[dst]["order"])
            self.assertEqual(t, sender["type"])
            self.assertTrue(receiver["type"] == "*" or t in receiver["type"].split(","))
            self.assertEqual(lid, receiver["link"])
            self.assertIn(lid, sender["links"])
        ids = sorted(lid for v in n.values() for out in v["outputs"] for lid in out["links"])
        self.assertEqual(ids, list(range(1, len(w["links"])+1)))
        self.assertEqual(ids, sorted(s["link"] for v in n.values() for s in v["inputs"] if s["link"]))
        self.assertEqual({i for i, v in n.items() if v["type"] != "Note" and
                          not any(o["links"] for o in v["outputs"])}, {373, 448, 1410, 1446})
        boxes = []
        for i, v in n.items():
            x, y = v["pos"]
            width, height = v["size"]
            boxes.append((i, x, y-30, x+width, y+height))
            self.assertEqual(sum(l < x and x+width < l+gw and t+40 < y-30 and y+height < t+gh
                                 for l, t, gw, gh in (g["bounding"] for g in w["groups"])), 1)
        for (i, l, t, r, b), (j, x, y, u, v) in combinations(boxes, 2):
            self.assertTrue(r <= x or u <= l or b <= y or v <= t, (i, j))

    def test_stage_colors_and_controls_frame(self):
        for path in GRAPHS:
            with self.subTest(path=path.name):
                graph = json.loads(path.read_text())
                frames = {g["id"]: g["color"] for g in graph["groups"]}
                self.assertEqual(frames[2], "#d7ac53")
                self.assertEqual([frames[i] for i in (1, 3)], ["#888888"] * 2)
                self.assertEqual([frames[i] for i in (4, 5)], ["#558cb8"] * 2)
                self.assertEqual(frames[6], "#bd805e")
                self.assertEqual([frames[i] for i in (7, 8)], ["#4eaa95"] * 2)
                self.assertEqual(list(frames.values()).count("#d7ac53"), 1)
                colors = {n["id"]: (n["color"], n["bgcolor"]) for n in graph["nodes"]}
                self.assertEqual(set(colors.values()), {workflow.WAN_DRAFT, workflow.WAN_FINISH, workflow.H3})
                for i in (28, 1375, 14, 352, 1322, 1343, 373):
                    self.assertEqual(colors[i], workflow.WAN_DRAFT)
                for i in (150, 1346, 1400, 1372, 1410):
                    self.assertEqual(colors[i], workflow.WAN_FINISH)
                for i in (1374, 12, 1371, 1373, 1420, 1421, 685, 431, 693, 448):
                    self.assertEqual(colors[i], workflow.H3)

    def test_h3_prompt_is_next_to_scene_and_performance(self):
        for path in GRAPHS:
            graph = json.loads(path.read_text())
            group = next(g for g in graph["groups"] if "Prompts and setup" in g["title"])
            left, top, width, height = group["bounding"]
            nodes = {n["id"]: n for n in graph["nodes"]}
            x = nodes[1374]["pos"][0]
            for i in (1374, 695, 48, 12, 427, 1420, 1421):
                px, py = nodes[i]["pos"]
                w, h = nodes[i]["size"]
                self.assertEqual(px, x)
                self.assertTrue(left < px and px+w < left+width and top < py and py+h < top+height)
            self.assertLess(nodes[695]["pos"][1], nodes[48]["pos"][1])
            self.assertLess(nodes[48]["pos"][1], nodes[12]["pos"][1])
            self.assertEqual(nodes[330]["pos"][1], nodes[1420]["pos"][1])
            self.assertLess(nodes[330]["pos"][0], nodes[1420]["pos"][0])
            self.assertLess(nodes[1448]["pos"][1], nodes[330]["pos"][1])
            note = nodes[1448]["widgets_values"][0]
            w, h = nodes[330]["widgets_values"][:2]
            a, b = (nodes[i]["widgets_values"][0] for i in (1420, 1421))
            self.assertIn(f"{w} × {h} → {a} × {b}", note)
            self.assertIn("16:9", note)
            self.assertEqual(w * b, a * h)
            self.assertEqual((a % 32, b % 32), (0, 0))

    def test_only_five_creative_controls(self):
        current = {i for i, n in self.n.items() if n["type"].endswith("V20")}
        self.assertEqual(current, {1400, 1371})
        self.assertEqual(len(nodes.NODE_CLASS_MAPPINGS), 2)
        controls = []
        for i in (1400, 1371):
            n = self.n[i]
            cls = nodes.NODE_CLASS_MAPPINGS[n["type"]]
            fields = cls.INPUT_TYPES()
            inputs = {**fields["required"], **fields.get("optional", {})}
            wired = [(key, v[0]) for key, v in inputs.items() if not isinstance(v[0], list)]
            self.assertEqual([(p["name"], p["type"]) for p in n["inputs"]], wired)
            self.assertTrue(all((i, k) in self.links for k, _ in wired))
            combos = [(k, v[1]["default"]) for k, v in inputs.items() if isinstance(v[0], list)]
            self.assertEqual(n["widgets_values"], [v for _, v in combos])
            controls.extend(k for k, _ in combos)
            self.assertEqual([(o["name"], o["type"]) for o in n["outputs"]],
                             list(zip(cls.RETURN_NAMES, cls.RETURN_TYPES)))
        self.assertEqual(controls, ["opening_finish", "closing_finish", "opening_adherence",
                                    "closing_adherence", "motion"])
        self.assertFalse(any(n["type"].endswith(("V18", "V19")) or
                             n["type"] == "MiniMaxH3ImageToVideo" for n in self.n.values()))

    def test_no_finish_overrides(self):
        self.assertNotIn("optional", nodes.WanReferencePreparation.INPUT_TYPES())
        for path in GRAPHS:
            graph = json.loads(path.read_text())
            self.assertIn((1400, 2, 1446, 0, "STRING"), [tuple(link[1:]) for link in graph["links"]])
            self.assertNotIn("PrimitiveBoolean", {n["type"] for n in graph["nodes"]})
            self.assertFalse(any(g["title"].endswith(nodes.FINISHES) for g in graph["groups"]))

    def test_standalone_samples_use_native_output(self):
        expected = {"BasicGuider", "BasicScheduler", "CFGGuider", "CLIPLoader", "CLIPTextEncode",
                    "ComfyMathExpression", "CreateVideo", "EmptyHunyuanLatentVideo", "KSamplerSelect",
                    "ManualSigmas", "ModelSamplingSD3", "Note", "PreviewImage", "PreviewAny",
                    "PrimitiveInt", "PrimitiveStringMultiline", "RandomNoise",
                    "SamplerCustomAdvanced", "SaveVideo", "SplitSigmas", "StringFormat", "UNETLoader",
                    "VAEDecode", "VAEDecodeAudio", "VAELoader"}
        common = {
            (107, "model"): (149, 0), (108, "model"): (150, 0),
            (107, "shift"): (1352, 0), (108, "shift"): (1352, 0),
            (1343, "sampler"): (1339, 0), (1400, "low_sampler"): (1348, 0),
            (1343, "sigmas"): (1364, 0), (1400, "low_sigmas"): (1364, 1),
            (680, "model"): (681, 0), (578, "model"): (681, 0),
            (1430, "images"): (737, 0), (373, "video"): (1430, 0),
            (1431, "images"): (522, 0), (1431, "audio"): (693, 0), (448, "video"): (1431, 0),
        }
        for path in SAMPLES:
            with self.subTest(path=path.name):
                sample, links = self.sample_graph(path)
                variant = ({"PrimitiveFloat"} if path == workflow.BASE_SAMPLE else
                           {"CustomCombo", "ComfySwitchNode", "LoraLoaderModelOnly"})
                self.assertEqual({n["type"] for n in sample.values()},
                                 expected | variant | set(nodes.NODE_CLASS_MAPPINGS))
                self.assertTrue(all(n["mode"] == 0 for n in sample.values()))
                for key, value in common.items():
                    self.assertEqual(links[key], value, key)
                values = {i: n["widgets_values"] for i, n in sample.items()}
                self.assertEqual((values[1430][0], values[1431][0]), (16, 24))
                self.assertEqual(values[578], ["simple", 40, 1.0])
                for i in (1339, 1348, 1370):
                    self.assertEqual(values[i], ["euler"])

    @staticmethod
    def sample_graph(path):
        graph = json.loads(path.read_text())
        sample = {n["id"]: n for n in graph["nodes"]}
        links = {(j, sample[j]["inputs"][s]["name"]): (i, p) for _, i, p, j, s, _ in graph["links"]}
        return sample, links

    def test_base_sample_uses_unpatched_experts_and_fixed_schedule(self):
        sample, links = self.sample_graph(workflow.BASE_SAMPLE)
        self.assertEqual(links[1336, "model"], (107, 0))
        self.assertEqual(links[1346, "model"], (108, 0))
        self.assertEqual(links[1364, "sigmas"], (1322, 0))
        self.assertNotIn("lightx2v_T2V_14B_cfg_step_distill_v2_lora_rank256_bf16.safetensors",
                         workflow.BASE_SAMPLE.read_text())
        values = {i: n["widgets_values"] for i, n in sample.items()}
        self.assertEqual(values[1352], [12.0])
        self.assertEqual(values[1336], [3.5])
        self.assertEqual(values[1346], [3.5])
        self.assertEqual(values[1322], [workflow.PROFILES[0]["curve"]])
        split = values[1364][0]
        curve = [float(value) for value in values[1322][0].split(",")]
        self.assertEqual((len(curve), split, curve[0], curve[-1]), (32, 20, 1.0, 0.0))
        self.assertTrue(all(a > b for a, b in zip(curve, curve[1:])))
        self.assertEqual(curve[split-1:split+1], [.876, .87433])

    def test_sample_profiles_are_scoped_to_the_two_wan_experts(self):
        sample, links = self.sample_graph(workflow.SAMPLE)
        self.assertEqual(sample[1450]["type"], "CustomCombo")
        self.assertEqual(sample[1450]["outputs"][1]["type"], "INT")
        choice, index, *options = sample[1450]["widgets_values"]
        self.assertEqual((choice, index), (options[0], 0))
        self.assertEqual([s.split(" · ")[0] for s in options if s],
                         [p["label"] for p in workflow.PROFILES])
        for i, profile in zip((1322, 1451, 1452), workflow.PROFILES, strict=True):
            self.assertEqual(sample[i]["type"], "ManualSigmas")
            self.assertEqual(sample[i]["widgets_values"], [profile["curve"]])
        for i in (1453, 1454):
            self.assertEqual(sample[i]["type"], "ComfySwitchNode")
        for i in (1352, 1455, 1456, 1457, 1458, 1459):
            self.assertEqual(sample[i]["type"], "ComfyMathExpression")
            self.assertEqual(links[i, "values.a"], (1450, 1))
        for key, value in {
            (1453, "on_false"): (1322, 0), (1453, "on_true"): (1451, 0), (1453, "switch"): (1456, 2),
            (1454, "on_false"): (1453, 0), (1454, "on_true"): (1452, 0), (1454, "switch"): (1457, 2),
            (1364, "sigmas"): (1454, 0), (1364, "step"): (1455, 1),
            (234, "model"): (107, 0), (233, "model"): (108, 0),
            (234, "strength_model"): (1456, 0), (233, "strength_model"): (1457, 0),
            (1336, "model"): (234, 0), (1346, "model"): (233, 0),
            (1336, "cfg"): (1458, 0), (1346, "cfg"): (1459, 0),
        }.items():
            self.assertEqual(links[key], value, key)
        for i in (234, 233):
            self.assertEqual(sample[i]["widgets_values"][0],
                             "lightx2v_T2V_14B_cfg_step_distill_v2_lora_rank256_bf16.safetensors")
        for path in GRAPHS:
            source = path.read_text()
            for tag in ("yaw_wan_role", "yaw_wan_profiles", "yaw_wan_lightx2v"):
                self.assertNotIn(tag, source)

    def test_wan_to_h3_and_native_clocks(self):
        for key, value in {
            (1343, "sigmas"): (41, 0), (41, "sigmas_high"): (1364, 0),
            (737, "samples"): (1343, 1), (373, "images"): (737, 0),
            (1400, "handoff"): (1343, 0), (1400, "draft"): (737, 0), (1400, "vae"): (117, 0),
            (1400, "low_guider"): (1346, 0), (1400, "low_sampler"): (1348, 0),
            (1400, "low_sigmas"): (1364, 1), (1410, "images"): (1400, 1),
            (1371, "references"): (1400, 0), (1371, "vae"): (674, 0), (1371, "clip"): (682, 0),
            (1371, "width"): (1420, 0), (1371, "height"): (1421, 0), (1371, "length"): (685, 1),
            (1371, "prompt"): (48, 0), (48, "values.a"): (1374, 0), (48, "values.b"): (695, 0),
            (1371, "sigmas"): (578, 0), (1371, "sampler"): (1370, 0),
            (680, "conditioning"): (1371, 0), (431, "guider"): (680, 0),
            (431, "latent_image"): (1371, 1), (431, "sampler"): (1371, 2), (431, "sigmas"): (578, 0),
            (522, "samples"): (431, 0), (693, "samples"): (431, 0),
            (448, "images"): (522, 0), (448, "audio"): (693, 0),
        }.items():
            self.assertEqual(self.links.get(key), value, key)
        values = {i: n["widgets_values"] for i, n in self.n.items()}
        self.assertEqual((values[373]["frame_rate"], values[448]["frame_rate"]), (16, 24))
        self.assertEqual(values[578], ["simple", 8, 1])
        self.assertEqual(values[1370], ["euler"])
        self.assertEqual(values[710][1], .7)
        self.assertEqual((values[1420][0], values[1421][0]), (896, 512))
        self.assertEqual(values[1400], ["Finished window", "One low step"])
        content = values[48][0].format(a=values[1374][0], b=values[695][0])
        self.assertNotIn("Picture", content)
        self.assertNotIn("first pose", content)
        base = {n["id"]: n for n in json.loads(workflow.BASE.read_text())["nodes"]}
        for i in (28, 1374, 695, 1337, 427, 1375, 12, 330, 41, 233, 234, 710):
            self.assertEqual(values[i], base[i]["widgets_values"])

    def test_core_schedule_matches_default_wan_curve(self):
        # Captured from the original High + Low, Balanced, 7/30 T2V plan.
        # The released package and tests can run without Sampling Planner.
        for legacy in ("SamplingPlanner", "SamplingPlanWan22", "StepBudget", "SigmaBreakout",
                       "SAMPLING_STEP_BUDGET", "WAN22_SAMPLING_PLAN"):
            self.assertNotIn(legacy, workflow.WORKFLOW.read_text())
        for i, t in ((1352, "PrimitiveFloat"), (1322, "BasicScheduler"), (1364, "SplitSigmas")):
            self.assertEqual(self.n[i]["type"], t)
            self.assertEqual(self.n[i]["properties"]["cnr_id"], "comfy-core")
        for key, expected in {
            (107, "shift"): (1352, 0), (108, "shift"): (1352, 0),
            (1322, "model"): (107, 0), (1364, "sigmas"): (1322, 0),
            (41, "sigmas_high"): (1364, 0), (1400, "low_sigmas"): (1364, 1),
        }.items():
            self.assertEqual(self.links[key], expected)
        shift, = self.n[1352]["widgets_values"]
        scheduler, steps, denoise = self.n[1322]["widgets_values"]
        split, = self.n[1364]["widgets_values"]
        self.assertEqual((shift, scheduler, steps, denoise, split), (8., "simple", 7, 1., 4))
        # ComfyUI discrete flow followed by simple_scheduler and SplitSigmas.
        t = torch.arange(1, 1001) / 1000
        curve = shift * t / (1 + (shift - 1) * t)
        sigmas = torch.tensor([curve[-1 - int(i * (1000 / steps))] for i in range(steps)] + [0.])
        late = load(workflow.ROOT.parent / "wan_h3_trajectory_v03" / "yaw_wan_h3_trajectory_v03.py")
        high, = late.LateHighSigma().build(sigmas[:split + 1], *self.n[41]["widgets_values"])
        low = sigmas[split:]
        self.assertTrue(torch.equal(high, torch.tensor([
            1., .9797316193580627, .9525395631790161, .9144684076309204, .876, .8573569059371948])))
        self.assertTrue(torch.equal(low, torch.tensor([
            .8573569059371948, .7621585726737976, .5717141628265381, 0.])))

    def test_planner_variant_retains_shot_and_sampling_choices(self):
        original = json.loads(workflow.PLANNER_WORKFLOW.read_text())
        self.assertEqual(original, workflow.build(planner=True))
        self.assertNotEqual(original["id"], self.w["id"])
        other = {n["id"]: n for n in original["nodes"]}
        self.assertEqual(set(self.n) - set(other), {1422})
        for i in other.keys() - {1352, 1322, 1364}:
            self.assertEqual(self.n[i]["type"], other[i]["type"])
            self.assertEqual(self.n[i]["widgets_values"], other[i]["widgets_values"])
        self.assertEqual(other[1352]["widgets_values"], [7, 30])
        self.assertEqual(other[1322]["widgets_values"], ["T2V", "High + Low", "simple", "Balanced"])
        self.assertEqual(other[1364]["type"], "SigmaBreakout")


if __name__ == "__main__":
    unittest.main()
