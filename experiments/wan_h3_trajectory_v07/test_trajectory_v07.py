"""CPU-only checks for the endpoint schedules and ComfyUI workflow."""
import json
import unittest
from itertools import product
from pathlib import Path
from unittest.mock import patch

import torch

if __package__:
    from . import yaw_wan_h3_trajectory_v07 as bridge
else:
    import yaw_wan_h3_trajectory_v07 as bridge


def sigmas(count=8):
    t = torch.arange(count, 0, -1) / count
    return torch.cat((12 * t / (1 + 11 * t), torch.zeros(1)))


def selected(rows, sigma):
    return [(t, m) for t, m in rows if m.get("timestep_end", 0.) <= sigma <= m.get("timestep_start", 1.)]


class EndpointTests(unittest.TestCase):
    def setUp(self):
        self.s = sigmas()
        self.tokens = torch.arange(32.).view(1, 8, 4)
        self.tags = torch.arange(8)
        self.a = torch.arange(24*8*12).view(1, 24, 1, 8, 12).float().remainder(13)
        self.b = self.a + 1
        self.audio = torch.zeros(1, 32, 2, 4)
        self.first = {"latent": self.a, "resolved_frame_index": 0}
        self.last = {"latent": self.b, "resolved_frame_index": 123}
        self.meta = {"minimax_token_tags": self.tags, "minimax_keyframes": [self.last, self.first]}
        self.positive = [[self.tokens, self.meta]]
        self.node = bridge.H3Endpoints()

    @staticmethod
    def controls(first, last):
        return bridge.H3Experiment().build(first, last, 2, 4)[0]

    def test_every_pair_and_every_euler_prediction(self):
        original = self.a.clone()
        filtered = [bridge.v6._lowpass(self.a, 2), bridge.v6._lowpass(self.b, 4)]
        names = set()
        for first, last in product(bridge.MODES, repeat=2):
            plan = self.controls(first, last)
            name = bridge.H3TrialNames().build(False, False, False, True, False, "Off",
                                               True, True, plan, (True, True))[1]
            self.assertNotIn(name, names)
            names.add(name)
            with self.subTest(first=first, last=last):
                rows, = self.node.build(self.positive, self.s, plan, 124)
                for step, sigma in enumerate(self.s[:-1]):
                    (tokens, meta), = selected(rows, sigma)
                    self.assertIs(tokens, self.tokens)
                    self.assertIs(meta["minimax_token_tags"], self.tags)
                    frames = meta.get("minimax_keyframes", [])
                    expected = {}
                    for j, (mode, idx, z) in enumerate(((first, 0, self.a), (last, 123, self.b))):
                        if mode == "Semantic only" or ("early 1" in mode.lower() and step >= 1) or (
                                "early 2" in mode.lower() and step >= 2):
                            continue
                        expected[idx] = filtered[j] if "Low frequency" in mode else z
                    self.assertEqual([r["resolved_frame_index"] for r in frames], sorted(expected, reverse=True))
                    for f in frames:
                        self.assertTrue(torch.equal(f["latent"], expected[f["resolved_frame_index"]]))
        self.assertEqual(len(names), 49)
        self.assertTrue(torch.equal(self.a, original))
        self.assertIs(self.first["latent"], self.a)
        self.assertIs(self.last["latent"], self.b)
        self.assertNotIn("timestep_end", self.meta)

    def test_default_closing_anchor_stays_at_original_time(self):
        plan = self.controls("Semantic only", "Early 1")
        rows, = self.node.build(self.positive, self.s, plan, 124)
        self.assertEqual(len(rows), 2)
        for i,s in enumerate(self.s[:-1]):
            (_, meta), = selected(rows, s)
            if i == 0:
                closing, = meta["minimax_keyframes"]
                self.assertEqual(closing["resolved_frame_index"], 123)
                self.assertIs(closing["latent"], self.b)
            else:
                self.assertNotIn("minimax_keyframes", meta)

    def test_preserve_audio_and_intermediate_guides(self):
        extra = {"latent": self.a+10, "resolved_frame_index": 36}
        mixed = {**self.first, "audio_latent": self.audio}
        meta = {**self.meta, "minimax_keyframes": [mixed, extra, self.last]}
        rows, = self.node.build([[self.tokens, meta]], self.s, self.controls("Semantic only","Early 1"),124)
        for _, m in rows:
            audio, guide, *_ = m["minimax_keyframes"]
            self.assertIs(audio["audio_latent"], self.audio)
            self.assertNotIn("latent", audio)
            self.assertIs(guide, extra)
        self.assertIs(mixed["latent"], self.a)

    def test_multiple_conditioning_entries_and_alternate_duration(self):
        other = self.tokens + 1
        meta = {**self.meta, "minimax_keyframes": [self.first, {**self.last, "resolved_frame_index": 242}]}
        for count in (3, 7, 8, 20):
            s = sigmas(count)
            rows, = self.node.build([[self.tokens, meta], [other, meta]], s, self.controls("Early 2","Early 1"),243)
            for step,sigma in enumerate(s[:-1]):
                active = selected(rows, sigma)
                self.assertEqual([id(t) for t,_ in active], [id(self.tokens), id(other)])
                for _, m in active:
                    self.assertEqual([f["resolved_frame_index"] for f in m.get("minimax_keyframes",[])],
                                     [0,242] if step==0 else [0] if step==1 else [])

    def test_filter_prepared_once_and_reused(self):
        with patch.object(bridge.v6,"_lowpass", wraps=bridge.v6._lowpass) as lowpass:
            rows, = self.node.build(self.positive, self.s, self.controls("Low frequency","Early 1"),124)
            self.assertEqual(lowpass.call_count,1)
            self.assertIs(rows[0][1]["minimax_keyframes"][-1]["latent"],rows[1][1]["minimax_keyframes"][0]["latent"])

    def test_invalid_time_inputs(self):
        plan = self.controls("Early 1","Early 2")
        for s in (sigmas(2), torch.tensor([1.,.9,.9,0.]),torch.tensor([1.,.5,.8,0.])):
            with self.assertRaises(ValueError):
                self.node.build(self.positive, s, plan,124)
        for n in (123,141):
            with self.assertRaises(ValueError):
                self.node.build(self.positive,self.s,plan,n)
        with self.assertRaises(ValueError):
            self.node.build([[self.tokens,{**self.meta,"start_percent":.25}]], self.s,plan,124)

    def test_symmetric_matches_v06(self):
        for mode,(steps,low) in bridge.MODES.items():
            if mode=="Native":
                continue
            plan, = bridge.H3Experiment().build(mode,mode,4,4)
            both, = self.node.build(self.positive,self.s,plan,124)
            prior, = bridge.v6.H3Endpoints().build(self.positive,self.s,bridge.v6.Anchors(steps or 0,4 if low else 0))
            for s in self.s[:-1]:
                (_, m), = selected(both,s)
                (_, old), = selected(prior,s)
                self.assertEqual(set(m),set(old))
                for a,b in zip(m.get("minimax_keyframes",[]),old.get("minimax_keyframes",[])):
                    self.assertEqual(a["resolved_frame_index"],b["resolved_frame_index"])
                    self.assertTrue(torch.equal(a["latent"],b["latent"]))


class WorkflowTests(unittest.TestCase):
    def test_graph_and_active_controls(self):
        graph = json.loads(next(Path(__file__).parent.glob("*v0_7.json")).read_text())
        nodes = {n["id"]: n for n in graph["nodes"]}
        links = {l[0]: l for l in graph["links"]}
        self.assertEqual(nodes[56]["widgets_values"],["Semantic only","Early 1",4,4])
        self.assertEqual(nodes[44]["widgets_values"],["Off"])
        self.assertEqual(nodes[57]["widgets_values"],[True,True])
        self.assertEqual(nodes[43]["widgets_values"],[False])
        self.assertEqual(links[nodes[58]["inputs"][3]["link"]][1:3],[685,1])
        for i in (22,44,50,56,57,58):
            n = nodes[i]
            cls = bridge.NODE_CLASS_MAPPINGS[n["type"]]
            fields = cls.INPUT_TYPES()["required"]
            self.assertEqual(tuple(p["type"] for p in n["outputs"]),cls.RETURN_TYPES)
            for j,p in enumerate(n["inputs"]):
                link, src, slot, dst, pin, typ = links[p["link"]]
                self.assertEqual((i,j,fields[p["name"]][0]),(dst,pin,typ))
                self.assertIn(link,nodes[src]["outputs"][slot]["links"])
                self.assertEqual(nodes[src]["outputs"][slot]["type"],typ)
                self.assertLess(nodes[src]["order"],n["order"])
        for i in (22,50):
            sources={p["name"]:links[p["link"]][1] for p in nodes[i]["inputs"]}
            self.assertEqual([sources[k] for k in ("color","structure","coverage")],[43,44,57])

    def test_guide_names_and_ref_path(self):
        plan, = bridge.H3Experiment().build("Semantic only","Early 1",4,4)
        names = set()
        for profile, first, last in product(bridge.PROFILES,[False,True],[False,True]):
            args = (False,False,True,True,profile,True,False,plan,(first,last))
            _,path=bridge.H3TrialNames().build(False,*args)
            names.add(path)
            self.assertIn(f"_guide{first:d}{last:d}",path)
            self.assertIn("first-semantic_last-early1",path)
            self.assertEqual(bridge.H3TrialNames().build(True,*args)[1],
                             "WanH3_v07/REF2VA_low0_rife0_late1_motion1_adapt0_H3")
        self.assertEqual(len(names),16)


if __name__ == "__main__":
    unittest.main()
