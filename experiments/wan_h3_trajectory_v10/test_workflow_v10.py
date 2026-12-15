"""Validate the v0.10 graph without a ComfyUI installation."""
import json
import unittest
from itertools import combinations
from pathlib import Path


def read_graph(version):
    folder = Path(__file__).resolve().parent.parent / f"wan_h3_trajectory_v{version:02d}"
    return json.loads((folder / f"YAW_Wan22_to_H3_FL2VA_REF2VA_v0_{version}.json").read_text())


class MotionWorkflowTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.graph = read_graph(10)
        cls.nodes = {node["id"]: node for node in cls.graph["nodes"]}
        cls.edges = {edge[0]: edge[1:] for edge in cls.graph["links"]}

    def source(self, node_id, name):
        pin = next(pin for pin in self.nodes[node_id]["inputs"] if pin["name"] == name)
        return self.edges[pin["link"]][:2]

    def test_motion_sources_and_effective_settings(self):
        nodes = self.nodes
        self.assertEqual(nodes[63]["type"], "YAWH3MotionV10")
        self.assertEqual(nodes[50]["type"], "YAWH3GuidanceV10")
        self.assertEqual(nodes[22]["type"], "YAWH3TrialNamesV10")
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

    def test_comparison_and_defaults(self):
        # Only the legacy motion switches should change. Preserve both prompt
        # templates, model paths, seeds, schedules and all other generation values.
        prior = read_graph(9)
        for node in prior["nodes"]:
            i = node["id"]
            if node["type"] != "Note" and i not in (44, 59, 61, 373, 448):
                self.assertEqual(self.nodes[i].get("widgets_values"), node.get("widgets_values"), i)
        for edge, source, slot, *tail in prior["links"]:
            if source not in (44, 59, 61):
                self.assertEqual(self.edges[edge], [source, slot, *tail])
        self.assertEqual(self.nodes[63]["widgets_values"], [False, True, True, "Use switches", .04, 4, 24])
        self.assertEqual(self.nodes[44]["widgets_values"], ["Off"])
        self.assertEqual(self.nodes[59]["widgets_values"], [False, .65, 24])
        self.assertEqual(self.nodes[61]["widgets_values"], [False, False, False, "85", 1, 4, .015, 3])
        for i in (373, 448):
            self.assertTrue(self.nodes[i]["widgets_values"]["filename_prefix"].startswith("WanH3_v10/"))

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
