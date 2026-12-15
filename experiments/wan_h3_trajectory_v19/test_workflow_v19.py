"""Regression tests for the four exported graphs and their install archives."""
import json
import unittest
from itertools import combinations, product

import build_bundle
from build_workflow import BASE, HERE, ROWS, build, filename


class WorkflowTests(unittest.TestCase):
    def test_artifacts(self):
        ids = {json.loads(BASE.read_text())["id"]}
        for mixed, compare in product([False, True], repeat=2):
            with self.subTest(mixed=mixed, compare=compare):
                graph = json.loads((HERE / filename(mixed, compare)).read_text())
                self.assertEqual(graph, build(mixed, compare))
                self.assertNotIn(graph["id"], ids)
                ids.add(graph["id"])
                self.check_graph(graph, mixed, compare)
        for incremental in (False, True):
            build_bundle.verify(incremental=incremental)

    def check_graph(self, graph, mixed, compare):
        nodes = {v["id"]: v for v in graph["nodes"]}
        self.assertEqual(len(nodes), len(graph["nodes"]))
        self.assertEqual(max(nodes), graph["last_node_id"])
        src = {}
        for i, a, port, b, slot, kind in graph["links"]:
            output = nodes[a]["outputs"][port]
            socket = nodes[b]["inputs"][slot]
            self.assertLess(nodes[a]["order"], nodes[b]["order"])
            self.assertEqual(output["type"], kind)
            self.assertIn(kind, socket["type"].split(",") if socket["type"] != "*" else [kind])
            self.assertIn(i, output["links"])
            self.assertEqual(socket["link"], i)
            src[b, socket["name"]] = (a, port)
        self.assertEqual(len(src), graph["last_link_id"])
        self.assertEqual(sorted(j for node in nodes.values() for o in node["outputs"] for j in o["links"]),
                         list(range(1, len(src)+1)))
        terminals = {i for i, node in nodes.items() if node["type"] != "Note" and
                     not any(o["links"] for o in node["outputs"])}
        self.assertEqual(terminals, set(range(1410, 1415)) if compare else {373, 448, 1410})
        boxes = []
        for node in nodes.values():
            x, y = node["pos"]
            w, h = node["size"]
            boxes.append((node["id"], x, y-30, x+w, y+h))
            self.assertEqual(sum(l < x and x+w < l+width and t+40 < y-30 and y+h < t+height
                                 for l, t, width, height in (g["bounding"] for g in graph["groups"])), 1)
        for (a, l, t, r, b), (c, x, y, u, v) in combinations(boxes, 2):
            self.assertTrue(r <= x or b <= y or l >= u or t >= v, (a, c))
        val = {i: v["widgets_values"] for i, v in nodes.items()}
        self.assertEqual(val[1380][0], 4)
        self.assertEqual(val[1322][1], "High only" if mixed else "High + Low")
        self.assertEqual(val[1346], [3.5] if mixed else [1])
        self.assertEqual(val[1352], [7, 30])
        self.assertEqual(src[1346, "model"], (108 if mixed else 313, 0))
        self.assertEqual(src[1336, "model"], (312, 0))
        self.assertEqual(src[312, "model"], (234, 0))
        self.assertEqual(set(nodes) & {233, 313}, set() if mixed else {233, 313})
        for key, pair in {
            (1343, "sigmas"): (41, 0), (41, "sigmas_high"): (1364, 0),
            (737, "samples"): (1343, 1), (1381, "video"): (1343, 0), (1381, "groups"): (1380, 0),
            (1385, "samples"): (1382, 0), (1386, "samples"): (1383, 0),
            (1387, "samples"): (1345, 1), (1388, "samples"): (1384, 0), (16, "sigmas"): (1364, 1),
        }.items():
            self.assertEqual(src[key], pair, key)
        for i, source in [(1382, (1381, 0)), (1383, (1381, 1)), (1384, (1343, 0)), (1345, (1343, 0))]:
            self.assertEqual(src[i, "latent_image"], source)
            self.assertEqual(src[i, "sigmas"], (16, 0) if i == 1345 else (1364, 1))
            self.assertEqual(src[i, "noise"], (1360, 0))
            self.assertEqual(src[i, "sampler"], (1348, 0))
            self.assertEqual(src[i, "guider"], (1346, 0))
        self.assertEqual(nodes[1360]["type"], "DisableNoise")
        self.assertEqual(val[1348], ["euler"])
        if compare:
            self.assertFalse(any("H3" in n["type"] for n in nodes.values()))
            self.assertEqual(src[1390, "video"], (1384, 0))
            self.assertEqual(src[1390, "groups"], (1380, 0))
            for j, (key, _, mode) in enumerate(ROWS):
                self.assertEqual(val[1400+j], [mode, mode])
                self.assertTrue(val[1410+j][0].endswith("/"+key))
                self.assertEqual(src[1410+j, "images"], (1400+j, 2))
                self.assertEqual(src[1400+j, "opening"], (1391 if j == 4 else 1385, 0))
                self.assertEqual(src[1400+j, "closing"], (1392 if j == 4 else 1386, 0))
        else:
            self.assertEqual(val[1400], ["Finished window"]*2)
            self.assertEqual(src[47, "first_frame"], (1400, 0))
            self.assertEqual(src[47, "last_frame"], (1400, 1))
            self.assertEqual(src[1371, "wan_images"], (737, 0))
            self.assertEqual(src[373, "images"], (737, 0))
            self.assertEqual(src[431, "latent_image"], (47, 1))
            self.assertEqual(src[448, "audio"], (693, 0))
            self.assertEqual(val[1371], ["H3 pace", "Semantic only", "Semantic only", 0, False])
            self.assertEqual([val[i]["frame_rate"] for i in (373, 448)], [16, 24])


if __name__ == "__main__":
    unittest.main()
