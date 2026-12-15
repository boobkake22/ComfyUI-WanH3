import json
from itertools import combinations
from unittest import TestCase

from build_node_sheet import SPECIMENS
from build_review_workflow import build, REVIEW, SOURCE, CUSTOM


class WiringTests(TestCase):
    def test_saved_graph_is_the_stock_generation(self):
        base = json.loads(SOURCE.read_text(encoding="utf-8"))
        graph = json.loads(REVIEW.read_text(encoding="utf-8"))
        self.assertEqual(graph, build())
        self.assertNotEqual(base["id"], graph["id"])
        self.assertEqual(base["links"], graph["links"])
        def active(w):
            ignore = {"pos", "size", "color", "bgcolor", "title"}
            return [{k: v for k, v in n.items() if k not in ignore}
                    for n in w["nodes"] if n["type"] != "Note"]
        self.assertEqual(active(base), active(graph))
        self.assertEqual({n["id"] for n in graph["nodes"] if n["type"] in SPECIMENS.values()}, CUSTOM)
        self.assertEqual(max(n["id"] for n in graph["nodes"]), graph["last_node_id"])

    def test_layout(self):
        graph = build()
        groups = [g["bounding"] for g in graph["groups"]]
        boxes = []
        for n in graph["nodes"]:
            x, y = n["pos"]
            w, h = n["size"]
            box = (x, y-30, w, h+30)
            boxes.append(box)
            parents = [i for i, (l, t, a, b) in enumerate(groups)
                       if l < x and t+35 < y-30 and x+w < l+a and y+h < t+b]
            self.assertEqual(len(parents), 1)
            if n["type"] != "Note":
                self.assertEqual(n["id"] in CUSTOM, parents[0] < 5)
                self.assertEqual(n["type"].startswith("YAW"), parents[0] == 1)
        for cells in (boxes, groups):
            for (x, y, w, h), (a, b, c, d) in combinations(cells, 2):
                self.assertTrue(x+w <= a or a+c <= x or y+h <= b or b+d <= y)
