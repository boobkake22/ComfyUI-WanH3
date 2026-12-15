"""Graph-only checks for the H3 sampler fork. Run without ComfyUI or a GPU."""
import json
import textwrap
import unittest
from itertools import combinations
from pathlib import Path


def read_graph(version):
    root = Path(__file__).resolve().parent.parent / f"wan_h3_trajectory_v{version}"
    return json.loads((root / f"YAW_Wan22_to_H3_FL2VA_REF2VA_v0_{version}.json").read_text())


class WorkflowTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.graph = read_graph(16)
        cls.nodes = {n["id"]: n for n in cls.graph["nodes"]}
        cls.edges = {edge[0]: edge[1:] for edge in cls.graph["links"]}

    def source(self, node_id, name):
        pin, = [p for p in self.nodes[node_id]["inputs"] if p["name"] == name]
        return self.edges[pin["link"]][:2]

    def test_unchanged_generation_controls_and_links(self):
        previous = read_graph(15)
        self.assertNotEqual(self.graph["id"], previous["id"])
        old = {n["id"]: n for n in previous["nodes"]}
        self.assertEqual(set(self.nodes), set(old) | {1370, 1371, 1372, 1373})
        for i, before in old.items():
            node = self.nodes[i]
            kind = before["type"]
            self.assertEqual(node["type"], kind.replace("V15", "V16") if i in (22, 50) else kind, i)
            self.assertEqual(node["mode"], before["mode"], i)
            # Only new pins are appended. Every original port keeps its position.
            extra = int(i in (22, 50, 578))
            self.assertEqual(len(node["inputs"]), len(before["inputs"]) + extra, i)
            self.assertEqual(node["inputs"][:len(before["inputs"])], before["inputs"], i)
            if kind == "Note":
                continue
            expected = before.get("widgets_values")
            if i in (373, 448):
                expected = dict(expected, filename_prefix=expected["filename_prefix"].replace(
                    "WanH3_v15/", "WanH3_v16/"))
            # Use JSON comparison because Python equates false with 0 and true with 1.
            self.assertEqual(json.dumps(node.get("widgets_values")), json.dumps(expected), i)
        self.assertEqual(self.graph["links"][:len(previous["links"])], previous["links"])
        self.assertEqual(len(self.edges), len(previous["links"]) + 5)

    def test_sampler_selector_and_shared_step_budget(self):
        choice = self.nodes[1370]
        self.assertEqual(choice["type"], "KSamplerSelect")
        self.assertEqual(choice["widgets_values"], ["euler"])
        self.assertEqual(choice["mode"], 0)
        plan = self.nodes[1371]
        self.assertEqual(plan["type"], "YAWH3SamplingV16")
        self.assertEqual(plan["mode"], 0)
        self.assertEqual([p["name"] for p in plan["inputs"]], ["sampler", "use_ref"])
        self.assertFalse(any("widget" in p for p in plan["inputs"]))
        self.assertEqual(self.source(1371, "sampler"), [1370, 0])
        self.assertEqual(self.source(1371, "use_ref"), [42, 0])
        self.assertEqual(json.dumps(plan["widgets_values"]), "[8, 0]")
        self.assertEqual([(p["name"], p["type"]) for p in plan["outputs"]],
                         [("sampling", "YAW_H3_SAMPLING_V16"), ("steps", "INT")])
        for i in (22, 50):
            self.assertEqual(self.source(i, "sampling"), [1371, 0])
            self.assertEqual(self.source(i, "motion_plan"), [63, 0])
        self.assertEqual(self.nodes[63]["type"], "YAWH3MotionV15")
        self.assertEqual(self.nodes[63]["widgets_values"][:6],
                         [False, True, False, "Use switches", .04, 4])
        self.assertEqual(self.source(578, "steps"), [1371, 1])
        self.assertEqual(self.nodes[578]["inputs"][1]["widget"], {"name": "steps"})
        self.assertEqual(self.nodes[578]["widgets_values"], ["simple", 8, 1])
        for i in (22, 50, 63, 1370, 1371):
            self.assertEqual(self.nodes[i]["properties"]["Node name for S&R"], self.nodes[i]["type"])

    def test_single_joint_sample_and_independent_wan_samplers(self):
        self.assertEqual(self.source(1343, "sampler"), [1339, 0])
        self.assertEqual(self.source(1345, "sampler"), [1348, 0])
        self.assertEqual(self.source(50, "wan_images"), [737, 0])
        self.assertEqual(self.source(49, "pixels"), [20, 0])
        self.assertEqual(self.source(53, "switch"), [42, 0])
        self.assertEqual(self.source(53, "on_false"), [50, 0])
        self.assertEqual(self.source(53, "on_true"), [32, 0])
        self.assertEqual(self.source(431, "sampler"), [53, 0])
        self.assertEqual(self.source(431, "sigmas"), [578, 0])
        self.assertEqual(self.source(431, "latent_image"), [52, 0])
        self.assertEqual(self.source(431, "noise"), [427, 0])
        self.assertEqual(self.source(58, "sigmas"), [578, 0])
        self.assertEqual(self.source(58, "timing"), [63, 3])
        for i in (522, 693):
            self.assertEqual(self.source(i, "samples"), [431, 0])

    def test_notes_and_control_sizes(self):
        for i, node in self.nodes.items():
            if node["type"] != "Note":
                continue
            width, height = node["size"]
            body, = node["widgets_values"]
            self.assertNotIn("WanH3_v15", body)
            rows = sum(max(1, len(textwrap.wrap(line, (width - 25) // 8)))
                       for line in body.splitlines())
            self.assertLessEqual(rows * 20 + 16, height, i)
        self.assertIn("output/WanH3_v16", self.nodes[24]["widgets_values"][0])
        self.assertIn("H3 pace", self.nodes[1372]["widgets_values"][0])
        self.assertIn("res_multistep", self.nodes[1373]["widgets_values"][0])
        for i in (22, 50, 1371):
            node = self.nodes[i]
            sockets = max(len(node["inputs"]), len(node["outputs"]))
            self.assertGreaterEqual(node["size"][1], sockets * 20 + 28 * len(node["widgets_values"]) + 16)


    def test_reciprocal_links_and_order(self):
        nodes, edges = self.nodes, self.edges
        self.assertEqual(len(nodes), len(self.graph["nodes"]))
        self.assertEqual(len(edges), len(self.graph["links"]))
        self.assertGreaterEqual(self.graph["last_node_id"], max(nodes))
        self.assertGreaterEqual(self.graph["last_link_id"], max(edges))
        self.assertEqual(sorted(n["order"] for n in nodes.values()), list(range(len(nodes))))
        inputs, outputs = [], []
        for node_id, node in nodes.items():
            for slot, pin in enumerate(node["inputs"]):
                if pin["link"] is None:
                    continue
                inputs.append(pin["link"])
                source, _, target, destination, kind = edges[pin["link"]]
                self.assertEqual((target, destination), (node_id, slot))
                self.assertLess(nodes[source]["order"], node["order"])
                if pin["type"] != "*":
                    self.assertIn(kind, pin["type"].split(","))
            for slot, pin in enumerate(node["outputs"]):
                for edge in pin.get("links") or []:
                    outputs.append(edge)
                    source, output, _, _, kind = edges[edge]
                    self.assertEqual((source, output, kind), (node_id, slot, pin["type"]))
        self.assertCountEqual(inputs, list(edges))
        self.assertCountEqual(outputs, list(edges))

    def test_visible_nodes_fit_groups_without_overlap(self):
        boxes = {}
        for i, node in self.nodes.items():
            x, y = node["pos"]
            w, h = node["size"]
            boxes[i] = (x, y - 30, x + w, y + h)  # LiteGraph title bar
            bounds = [g["bounding"] for g in self.graph["groups"]]
            containing = [b for b in bounds if b[0] <= x and b[1] <= y - 30
                          and x + w <= b[0] + b[2] and y + h <= b[1] + b[3]]
            self.assertEqual(len(containing), 1, i)
        for i, j in combinations(boxes, 2):
            x, y, end_x, end_y = boxes[i]
            left, top, right, bottom = boxes[j]
            self.assertTrue(end_x <= left or right <= x or end_y <= top or bottom <= y, (i, j))


if __name__ == "__main__":
    unittest.main()
