"""Validate the v0.14 graph without a ComfyUI installation."""
import json
import unittest
from itertools import combinations
from pathlib import Path


def read_graph(version):
    folder = Path(__file__).resolve().parent.parent / f"wan_h3_trajectory_v{version:02d}"
    return json.loads((folder / f"YAW_Wan22_to_H3_FL2VA_REF2VA_v0_{version}.json").read_text())


class MotionControlsWorkflowTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.graph = read_graph(14)
        cls.nodes = {node["id"]: node for node in cls.graph["nodes"]}
        cls.edges = {edge[0]: edge[1:] for edge in cls.graph["links"]}

    def source(self, node_id, name):
        pin = next(pin for pin in self.nodes[node_id]["inputs"] if pin["name"] == name)
        return self.edges[pin["link"]][:2]

    def test_motion_sources_and_effective_settings(self):
        nodes = self.nodes
        self.assertEqual(nodes[63]["type"], "YAWH3MotionV14")
        self.assertEqual(nodes[50]["type"], "YAWH3GuidanceV14")
        self.assertEqual(nodes[22]["type"], "YAWH3TrialNamesV14")
        self.assertEqual([p["name"] for p in nodes[63]["outputs"]],
                         ["motion_plan", "structure", "temporal", "timing"])
        self.assertEqual(self.source(50, "wan_images"), [737, 0])  # before RIFE and cadence fitting
        self.assertEqual(self.source(49, "pixels"), [20, 0])  # existing H3 VAE guide
        self.assertEqual(self.source(58, "images"), [20, 0])
        self.assertEqual(self.source(58, "timing"), [63, 3])
        for slot, (name, control) in enumerate((("structure", 44), ("temporal", 59), ("timing", 61)), 1):
            self.assertEqual(self.source(63, name), [control, 0])
            self.assertEqual(len(nodes[control]["outputs"][0]["links"]), 1)
            for node_id in (22, 50):
                self.assertEqual(self.source(node_id, name), [63, slot])
                self.assertEqual(self.source(node_id, "motion_plan"), [63, 0])

    def test_preserve_generation_settings(self):
        # The saved v0.13 J graph changed just the H3 seed and last endpoint.
        # Reproduce those two edits here so the test can run outside the original workspace.
        previous = read_graph(13)
        old = {node["id"]: node for node in previous["nodes"]}
        old[427]["widgets_values"] = [239472, "fixed"]
        old[56]["widgets_values"][1] = "Semantic only"
        self.assertNotEqual(self.graph["id"], previous["id"])
        self.assertEqual(set(self.nodes), {n["id"] for n in previous["nodes"]})
        for node in previous["nodes"]:
            i = node["id"]
            if node["type"] == "Note":
                continue
            expected = node.get("widgets_values")
            if i == 63:
                expected = [*expected, False, False, False]
            elif i in (373, 448):
                expected = dict(expected, filename_prefix=expected["filename_prefix"].replace(
                    "WanH3_v13/", "WanH3_v14/"))
            self.assertEqual(self.nodes[i].get("widgets_values"), expected, i)
        for edge, *pins, kind in previous["links"]:
            self.assertEqual(self.edges[edge], [*pins, kind.replace("MOTION_V13", "MOTION_V14")])
        self.assertEqual(len(self.edges), len(previous["links"]))

    def test_trial_switch_order_and_defaults(self):
        node = self.nodes[63]
        self.assertEqual(node["widgets_values"], [False, True, False, "Use switches", .04, 4, 60,
                                                 True, True, False, 12, .85, 3, False, False,
                                                 False, False, False])
        self.assertGreaterEqual(node["size"][1], 20 * len(node["outputs"]) + 24 * len(node["widgets_values"]))
        queue = self.nodes[60]["widgets_values"][0]
        for index, label in enumerate("ABCDEFGHIJKLMNOP"):
            bits = "".join(str((index >> i) & 1) for i in range(3))
            self.assertIn(f"{label}  {bits}", queue)
        fields = ["motion_release", "deceleration", "gesture"]
        self.assertEqual([field.strip() for field in queue.splitlines()[0].split("•")], fields)
        self.assertIn("239471", queue)
        self.assertIn("239472", queue)
        self.assertIn("I repeats v0.13 J", queue)
        self.assertIn("-e0c0-r0d0g0", self.nodes[24]["widgets_values"][0])

    def test_trace_route_and_trial_i(self):
        self.assertEqual(self.nodes[50]["widgets_values"], [False, .35, .25, 4, True])
        self.assertEqual(self.source(53, "on_false"), [50, 0])
        self.assertEqual(self.source(53, "switch"), [42, 0])
        self.assertEqual(self.nodes[42]["widgets_values"], [False])
        self.assertEqual(self.nodes[63]["outputs"][0]["type"], "YAW_H3_MOTION_V14")
        self.assertEqual(self.nodes[1337]["widgets_values"], [825147, "fixed"])
        self.assertEqual(self.nodes[427]["widgets_values"], [239472, "fixed"])
        self.assertEqual(self.nodes[56]["widgets_values"], ["Semantic only", "Semantic only", 4, 4])
        self.assertEqual(self.nodes[57]["widgets_values"], [True, True])
        self.assertEqual(self.nodes[44]["widgets_values"], ["Off"])
        self.assertEqual(self.nodes[59]["widgets_values"], [False, .65, 24])
        self.assertEqual(self.nodes[61]["widgets_values"], [False, False, False, "85", 1, 4, .015, 3])
        self.assertIn("trace_structure", self.nodes[64]["widgets_values"][0])
        self.assertIn("output/WanH3_v14", self.nodes[64]["widgets_values"][0])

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
