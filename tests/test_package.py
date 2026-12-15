"""Check the ComfyUI entry point and bundled workflow examples."""

import importlib.util
import json
import sys
import unittest
from pathlib import Path
from uuid import uuid4

ROOT = Path(__file__).resolve().parents[1]
PREPARE = "YAWWanReferencePreparationV20"
GUIDE = "YAWH3WanGuidanceV20"
WIRE = "YAW_WAN_REFERENCES_V20"
DEFAULTS = {
    PREPARE: ["Finished window", "One low step"],
    GUIDE: ["Semantic only", "Semantic only", "H3 pace", True],
}


class PackageTests(unittest.TestCase):
    def test_comfyui_entry_point(self):
        # ComfyUI assigns a package name before loading the root __init__.py.
        name = f"ComfyUI-WanH3_{uuid4().hex}"
        spec = importlib.util.spec_from_file_location(name, ROOT / "__init__.py")
        package = importlib.util.module_from_spec(spec)
        sys.modules[name] = package
        try:
            spec.loader.exec_module(package)
        finally:
            for key in list(sys.modules):
                if key == name or key.startswith(name + "."):
                    sys.modules.pop(key)

        classes = package.NODE_CLASS_MAPPINGS
        self.assertEqual(set(classes), {PREPARE, GUIDE})
        self.assertEqual(
            package.NODE_DISPLAY_NAME_MAPPINGS,
            {
                PREPARE: "WanH3 Reference Preparation",
                GUIDE: "WanH3 Wan Guidance",
            },
        )
        self.assertEqual(classes[PREPARE].RETURN_TYPES[0], WIRE)
        self.assertEqual(classes[GUIDE].INPUT_TYPES()["required"]["references"][0], WIRE)
        toggle = classes[GUIDE].INPUT_TYPES()["optional"]["auto_prompt_header"]
        self.assertEqual(toggle[0], "BOOLEAN")
        self.assertIs(toggle[1]["default"], True)
        for key, cls in classes.items():
            schema = cls.INPUT_TYPES()
            inputs = {**schema["required"], **schema.get("optional", {})}
            defaults = [
                opts["default"]
                for kind, opts in inputs.values()
                if isinstance(kind, list) or kind == "BOOLEAN"
            ]
            self.assertEqual(defaults, DEFAULTS[key])
        self.assertTrue((ROOT / package.WEB_DIRECTORY / "guidance.js").is_file())

    def test_published_workflows(self):
        for filename in ("WanH3_Sample.json", "WanH3_Sample_Base.json"):
            with self.subTest(workflow=filename):
                graph = json.loads((ROOT / "examples" / filename).read_text(encoding="utf-8"))
                custom = [
                    n["type"]
                    for n in graph["nodes"]
                    if n["type"] != "Note" and n["properties"].get("cnr_id") != "comfy-core"
                ]
                self.assertCountEqual(custom, [PREPARE, GUIDE])
                self.check_graph(graph, DEFAULTS)

    def test_yaw_workflow(self):
        path = ROOT / "examples" / "YAW_WanH3_T2V_v0_52.json"
        graph = json.loads(path.read_text(encoding="utf-8"))
        nodes, source = self.check_graph(
            graph,
            {
                PREPARE: ["Finished window", "High estimate"],
                GUIDE: ["Native", "Semantic only", "H3 pace", True],
            },
        )

        # Check the connected controls, since linked widgets can retain old values.
        def upstream(node, name):
            return nodes[source[node["id"], name][0]]

        (planner,) = (n for n in nodes.values() if n["type"] == "SamplingPlanWan22")
        self.assertEqual(upstream(planner, "acceleration")["widgets_values"], ["High + Low"])
        self.assertEqual(upstream(planner, "step_budget")["widgets_values"], [7, 50])
        (guide,) = (n for n in nodes.values() if n["type"] == GUIDE)
        switch = upstream(upstream(guide, "sigmas"), "steps")
        (turbo,) = (n for n in nodes.values() if n["type"] == "MiniMaxH3TurboLoRA")
        self.assertEqual(turbo["mode"], 0)
        self.assertEqual(upstream(switch, "input01")["mode"], 0)
        self.assertEqual(int(upstream(switch, "input01")["widgets_values"][0]), 8)
        self.assertEqual(int(upstream(switch, "input02")["widgets_values"][0]), 50)
        for node in nodes.values():
            for model in node["properties"].get("models", []):
                self.assertEqual(model["name"], node["widgets_values"][0])
                self.assertTrue(model["url"].endswith("/" + model["name"]))

    def check_graph(self, graph, settings):
        nodes = {n["id"]: n for n in graph["nodes"]}
        self.assertEqual(len(nodes), len(graph["nodes"]))
        custom = [n for n in nodes.values() if n["type"] in settings]
        self.assertCountEqual([n["type"] for n in custom], [PREPARE, GUIDE])
        for n in custom:
            self.assertEqual(n["mode"], 0)
            self.assertEqual(n["widgets_values"], settings[n["type"]])

        # Both socket lists must agree with the central link table in both directions.
        incoming, outgoing, source = [], [], {}
        for link, src, port, dst, slot, wire in graph["links"]:
            output = nodes[src]["outputs"][port]
            socket = nodes[dst]["inputs"][slot]
            # YAW's SimpleSwitch forwards the connected socket type through a wildcard.
            if not (nodes[src]["type"] == "SimpleSwitch" and output["type"] == "*"):
                self.assertEqual(wire, output["type"])
            self.assertTrue(socket["type"] == "*" or wire in socket["type"].split(","))
            incoming.append((link, dst, slot))
            outgoing.append((link, src, port))
            source[dst, socket["name"]] = (src, port)
        self.assertEqual(len({link for link, _, _ in incoming}), len(incoming))
        self.assertCountEqual(
            incoming,
            [
                (s["link"], i, j)
                for i, n in nodes.items()
                for j, s in enumerate(n["inputs"])
                if s["link"] is not None
            ],
        )
        self.assertCountEqual(
            outgoing,
            [
                (link, i, j)
                for i, n in nodes.items()
                for j, s in enumerate(n["outputs"])
                for link in s["links"] or []
            ],
        )

        ids = {n["type"]: n["id"] for n in custom}
        guide = ids[GUIDE]
        self.assertEqual(source[guide, "references"], (ids[PREPARE], 0))
        self.assertEqual(nodes[ids[PREPARE]]["outputs"][0]["type"], WIRE)
        (h3,) = [
            i
            for i, n in nodes.items()
            if n["type"] == "SamplerCustomAdvanced" and source[i, "sampler"] == (guide, 2)
        ]
        self.assertEqual(source[h3, "latent_image"], (guide, 1))
        self.assertEqual(source[h3, "sigmas"], source[guide, "sigmas"])
        guider, _ = source[h3, "guider"]
        self.assertEqual(source[guider, "conditioning"], (guide, 0))
        return nodes, source
