"""Check the inspection-only workflow offline against the v0.18 graph."""
from itertools import combinations
import json
import unittest

from build_node_sheet import SOURCE, SHEET, SPECIMENS, build


class SheetTests(unittest.TestCase):
    def setUp(self):
        self.sheet = json.loads(SHEET.read_text(encoding="utf-8"))
        self.workflow = json.loads(SOURCE.read_text(encoding="utf-8"))

    def test_no_connections_and_muted_output(self):
        self.assertEqual(self.sheet, build())
        self.assertNotEqual(self.sheet["id"], self.workflow["id"])
        self.assertEqual(self.sheet["links"], [])
        self.assertEqual(self.sheet["last_link_id"], 0)
        sample = self.sheet["nodes"]
        self.assertEqual(len(sample), len({node["id"] for node in sample}))
        self.assertEqual(self.sheet["last_node_id"], max(n["id"] for n in sample))
        for node in sample:
            self.assertEqual(node["mode"], 2 if node["type"] == "VHS_VideoCombine" else 0)
            self.assertTrue(all(s["link"] is None and "widget" not in s for s in node["inputs"]))
            self.assertTrue(all(s["links"] == [] for s in node["outputs"]))

    def test_specimens_match(self):
        originals = {n["id"]: n for n in self.workflow["nodes"]}
        custom = {n["type"] for n in originals.values()
                  if n["type"].startswith("YAW") or n["properties"].get("aux_id")}
        examples = [n for n in self.sheet["nodes"] if n["type"] != "Note"]
        self.assertCountEqual(custom, (n["type"] for n in examples))
        self.assertEqual(SPECIMENS, {n["id"]: n["type"] for n in examples})
        for node in examples:
            source = originals[node["id"]]
            for key in ("type", "properties", "widgets_values"):
                self.assertEqual(node[key], source[key])

    def test_group_membership_and_clearance(self):
        bounds = [g["bounding"] for g in self.sheet["groups"]]
        boxes = []
        for node in self.sheet["nodes"]:
            x, y = node["pos"]
            w, h = node["size"]
            self.assertEqual(sum(l < x and x+w < l+b and t+42 < y-30 and y+h < t+d
                                 for l, t, b, d in bounds), 1, node["id"])
            boxes.append((x, y-30, x+w, y+h))
        for (l, t, r, b), (x, y, u, v) in combinations(boxes, 2):
            self.assertTrue(r < x or b < y or l > u or t > v)


if __name__ == "__main__":
    unittest.main()
