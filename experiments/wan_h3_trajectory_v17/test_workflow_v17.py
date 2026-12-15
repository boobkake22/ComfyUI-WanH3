"""Offline checks for the v0.17 first-image controls and v0.16 baseline."""
import json
import textwrap
import unittest
from itertools import combinations
from pathlib import Path


def workflow(version):
    folder = Path(__file__).resolve().parent.parent / f"wan_h3_trajectory_v{version}"
    return json.loads((folder / f"YAW_Wan22_to_H3_FL2VA_REF2VA_v0_{version}.json").read_text())


class WorkflowTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.graph = workflow(17)
        cls.nodes = {n["id"]: n for n in cls.graph["nodes"]}

    def test_preserved_controls_prompts_and_wiring(self):
        baseline = workflow(16)
        self.assertNotEqual(self.graph["id"], baseline["id"])
        self.assertIn("v0.17", self.graph["groups"][0]["title"])
        for key in ("links", "last_node_id", "last_link_id", "extra", "config"):
            self.assertEqual(self.graph[key], baseline[key], key)
        self.assertEqual(len(self.nodes), len(self.graph["nodes"]))
        self.assertEqual([n["id"] for n in baseline["nodes"]], list(self.nodes))
        for old in baseline["nodes"]:
            node_id = old["id"]
            new = self.nodes[node_id]
            if node_id == 35:
                old["widgets_values"] = new["widgets_values"]
            if node_id == 58:
                for key in ("type", "title", "properties", "pos", "size", "widgets_values"):
                    old[key] = new[key]
            # Keep booleans, integers and floats distinct.
            self.assertEqual(json.dumps(new, sort_keys=True), json.dumps(old, sort_keys=True), node_id)

    def test_first_prediction_and_strength(self):
        self.assertEqual(self.nodes[56]["widgets_values"][:2], ["Semantic only", "Semantic only"])
        node = self.nodes[58]
        self.assertEqual(node["type"], "YAWH3EndpointsV17")
        self.assertEqual(node["properties"]["Node name for S&R"], node["type"])
        self.assertEqual(node["mode"], 0)
        self.assertEqual(json.dumps(node["widgets_values"]), "[1, 1.0]")
        self.assertGreaterEqual(node["size"][1], 20 * len(node["inputs"]) + 28 * 2 + 16)
        links = {edge[0]: edge[1:] for edge in self.graph["links"]}
        sources = {pin["name"]: links[pin["link"]][0] for pin in node["inputs"]}
        self.assertEqual(sources, {"positive": 47, "sigmas": 578, "anchors": 56, "length": 685,
                                   "timing": 63, "images": 20, "vae": 674, "av_latent": 47})
        self.assertEqual([links[i][2] for i in node["outputs"][0]["links"]], [51])

    def test_controls_explained_in_workflow(self):
        node = self.nodes[35]
        note, = node["widgets_values"]
        for phrase in ("node 56", "node 58", "first_prediction", "first_strength",
                       "Early 1", "Low frequency + early 1", "Semantic only"):
            self.assertIn(phrase, note)
        width, height = node["size"]
        lines = sum(max(1, len(textwrap.wrap(s, (width - 24) // 9))) for s in note.splitlines())
        self.assertLessEqual(lines * 20 + 16, height)

    def test_layout(self):
        boxes = {}
        for i, node in self.nodes.items():
            x, y = node["pos"]
            w, h = node["size"]
            boxes[i] = (x, y - 30, x + w, y + h)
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
