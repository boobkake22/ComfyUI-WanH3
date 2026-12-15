"""Offline regression checks for the actual drag-and-drop workflow and archives."""
from itertools import combinations
import json
import unittest

import build_bundle
from build_workflow import BASE, TARGET, build


class WorkflowTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.graph = json.loads(TARGET.read_text(encoding="utf-8"))
        cls.nodes = {n["id"]: n for n in cls.graph["nodes"]}
        cls.source = {(target, cls.nodes[target]["inputs"][slot]["name"]): (origin, out)
                      for _, origin, out, target, slot, _ in cls.graph["links"]}

    def test_rebuild_and_dependencies(self):
        self.assertEqual(self.graph, build())
        self.assertNotEqual(self.graph["id"], json.loads(BASE.read_text())["id"])
        self.assertEqual(len(self.nodes), len(self.graph["nodes"]))
        self.assertEqual(max(self.nodes), self.graph["last_node_id"])
        self.assertEqual(len(self.source), self.graph["last_link_id"])
        self.assertEqual({n["type"] for n in self.nodes.values() if n["type"].startswith("YAW")},
                         {"YAWLateHighSigmaV3", "YAWH3BridgeV18"})
        for incremental in (False, True):
            build_bundle.verify(incremental=incremental)

    def test_all_links_and_consumers(self):
        used, outputs = set(), set()
        for link, src, port, dst, slot, kind in self.graph["links"]:
            a, b = self.nodes[src], self.nodes[dst]
            self.assertLess(a["order"], b["order"])
            self.assertEqual(a["outputs"][port]["type"], kind)
            socket = b["inputs"][slot]
            self.assertIn(kind, socket["type"].split(",") if socket["type"] != "*" else [kind])
            self.assertIn(link, a["outputs"][port]["links"])
            self.assertEqual(link, socket["link"])
            used.add(link)
        sinks = []
        for i, n in self.nodes.items():
            self.assertEqual(n["mode"], 0)
            edges = [link for out in n["outputs"] for link in out["links"]]
            self.assertFalse(outputs.intersection(edges))
            outputs.update(edges)
            if n["type"] != "Note" and not edges:
                sinks.append(i)
            for inp in n["inputs"]:
                if inp["link"] is not None:
                    self.assertIn(inp["link"], used)
        self.assertEqual(used, set(range(1, self.graph["last_link_id"] + 1)))
        self.assertEqual(used, outputs)
        self.assertEqual(sorted(sinks), [373, 448])

    def test_bridge_defaults_and_native_clocks(self):
        vals = {i: n["widgets_values"] for i, n in self.nodes.items()}
        self.assertEqual(vals[1371], ["H3 pace", "Semantic only", "Semantic only", 0, False])
        self.assertEqual(vals[578], ["simple", 8, 1])
        self.assertEqual(vals[1370], ["euler"])
        self.assertEqual(vals[710][1:], [.7, False])
        self.assertEqual(vals[12], vals[1375])
        self.assertEqual(vals[12][0], 5)
        self.assertEqual(vals[373]["frame_rate"], 16)
        self.assertEqual(vals[448]["frame_rate"], 24)
        self.assertEqual(vals[45], [0, 1])
        self.assertEqual(vals[46], [-1, 1])
        self.assertFalse(vals[10][0])
        self.assertTrue(vals[40][0])
        self.assertEqual(vals[330][0] * vals[47][2], vals[330][1] * vals[47][1])
        for key, pair in {
            (14, "values.a"): (1375, 0), (685, "values.a"): (12, 0), (47, "length"): (685, 1),
            (330, "length"): (14, 1), (48, "values.a"): (1374, 0), (48, "values.b"): (695, 0),
            (48, "values.c"): (54, 0), (54, "values.a"): (685, 1), (351, "text"): (28, 0),
            (47, "prompt"): (48, 0), (1343, "noise"): (1337, 0), (737, "samples"): (17, 0),
            (17, "on_false"): (1343, 1), (17, "on_true"): (1345, 1), (1345, "latent_image"): (1343, 0),
            (373, "images"): (737, 0), (45, "image"): (737, 0), (46, "image"): (737, 0),
            (1371, "positive"): (47, 0), (1371, "av_latent"): (47, 1), (1371, "sigmas"): (578, 0),
            (1371, "sampler"): (1370, 0), (1371, "wan_images"): (737, 0),
            (680, "conditioning"): (1371, 0), (431, "sampler"): (1371, 1),
            (431, "latent_image"): (47, 1), (431, "sigmas"): (578, 0),
            (448, "images"): (522, 0), (448, "audio"): (693, 0)
        }.items():
            self.assertEqual(self.source[key], pair, key)
        text = vals[48][0].format(a=vals[1374][0], b=vals[695][0], c=124/24)
        self.assertIn("5.17-second", text)
        self.assertEqual(text.count("And your dad?"), 1)

    def test_layout(self):
        boxes = []
        for n in self.nodes.values():
            x, y = n["pos"]
            w, h = n["size"]
            boxes.append((n["id"], x, y-30, x+w, y+h))
            self.assertEqual(sum(left < x and x+w < left+width and top+40 < y-30 and y+h < top+height
                                 for left, top, width, height in (g["bounding"] for g in self.graph["groups"])), 1)
        for (a, l, t, r, b), (c, x, y, u, v) in combinations(boxes, 2):
            self.assertTrue(r <= x or b <= y or l >= u or t >= v, (a, c))


if __name__ == "__main__":
    unittest.main()
