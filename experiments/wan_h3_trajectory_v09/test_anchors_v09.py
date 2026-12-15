"""CPU tests for H3 interior keyframes and the existing endpoint schedule."""
import unittest
from itertools import product
from types import SimpleNamespace
from unittest.mock import patch

import torch

if __package__:
    from . import yaw_wan_h3_trajectory_v09 as bridge
else:
    import yaw_wan_h3_trajectory_v09 as bridge


v7 = bridge.v8.v7


def timing(raw=False, early=False, soft=False, frames="68", steps=1):
    return bridge.H3Timing().build(raw, early, soft, frames, steps, 4, .05, 3)[0]


def active(rows, sigma):
    # Comfy treats both boundaries as inclusive.
    return [(t, m) for t, m in rows if m.get("timestep_end", 0.) <= sigma <= m.get("timestep_start", 1.)]


class InteriorAnchorTests(unittest.TestCase):
    def setUp(self):
        t = torch.linspace(1., 0., 9)
        self.sigmas = 12 * t / (1 + 11 * t)
        self.tokens = torch.arange(32.).reshape(1, 8, 4)
        self.tags = torch.arange(8)
        self.pattern = torch.arange(24 * 8 * 12).reshape(1, 24, 1, 8, 12).float().remainder(13)
        self.audio = torch.ones(1, 32, 2, 4)
        self.first = {"resolved_frame_index": 0, "latent": self.pattern, "audio_latent": self.audio}
        self.last = {"resolved_frame_index": 123, "latent": self.pattern + 123}
        self.extra = {"resolved_frame_index": 36, "latent": self.pattern + 36}
        self.meta = {"minimax_token_tags": self.tags, "minimax_keyframes": [self.first, self.extra, self.last]}
        self.positive = [[self.tokens, self.meta]]
        self.images = (torch.arange(124.) / 123).view(124, 1, 1, 1).expand(-1, 64, 96, 3)
        self.vae = object()
        tensors = torch.zeros(1, 24, 37, 8, 12), torch.zeros(1, 32, 2, 207)
        self.av = {"samples": SimpleNamespace(is_nested=True, tensors=tensors, unbind=lambda: tensors)}
        self.node = bridge.H3Endpoints()
        self.encoded = []

        def encode(vae, image, height, width):
            self.assertIs(vae, self.vae)
            self.assertEqual(tuple(image.shape), (1, 64, 96, 3))
            self.assertEqual((height, width), (128, 192))
            idx = round(float(image[0, 0, 0, 0]) * 123)
            self.encoded.append(idx)
            return self.pattern + idx

        mock = patch.object(bridge, "_encode_still", side_effect=encode)
        mock.start()
        self.addCleanup(mock.stop)

    def build(self, plan, first="Semantic only", last="Early 1"):
        ends, = v7.H3Experiment().build(first, last, 2, 4)
        rows, = self.node.build(self.positive, self.sigmas, ends, 124, plan, self.images, self.vae, self.av)
        return rows

    def test_no_interior_anchors_preserves_every_endpoint_pair(self):
        for first, last in product(v7.MODES, repeat=2):
            ends, = v7.H3Experiment().build(first, last, 2, 4)
            prior, = v7.H3Endpoints().build(self.positive, self.sigmas, ends, 124)
            for early in (False, True):
                with self.subTest(first=first, last=last, early=early):
                    rows = self.build(timing(early=early), first, last)
                    self.assertEqual(len(rows), len(prior))
                    for (tokens, got), (_, want) in zip(rows, prior):
                        self.assertIs(tokens, self.tokens)
                        self.assertEqual(set(got), set(want))
                        for key in ("timestep_start", "timestep_end"):
                            self.assertEqual(got.get(key), want.get(key))
                        left, right = got["minimax_keyframes"], want["minimax_keyframes"]
                        self.assertEqual(len(left), len(right))
                        for a, b in zip(left, right):
                            self.assertEqual(set(a), set(b))
                            self.assertEqual(a["resolved_frame_index"], b["resolved_frame_index"])
                            for key in ("latent", "audio_latent"):
                                if key in b:
                                    self.assertTrue(torch.equal(a[key], b[key]))
        self.assertEqual(self.encoded, [])

    def test_independent_and_staged_anchors_across_overlapping_release_cuts(self):
        raw = self.pattern + 68
        soft = v7.v6._lowpass(raw, 4)
        self.assertFalse(torch.equal(raw, soft))
        for full, low in ((True, False), (False, True), (True, True)):
            for steps, early in product((1, 2), (True, False)):
                with self.subTest(full=full, low=low, steps=steps, early=early):
                    self.encoded.clear()
                    rows = self.build(timing(full, early, low, steps=steps), "Early 2", "Early 1")
                    self.assertEqual(self.encoded, [68])
                    expected = ([raw] * steps if full else []) + ([soft] * steps if low else [])
                    for step, sigma in enumerate(self.sigmas[:-1]):
                        (tokens, meta), = active(rows, sigma)
                        self.assertIs(tokens, self.tokens)
                        self.assertIs(meta["minimax_token_tags"], self.tags)
                        frames = meta["minimax_keyframes"]
                        by_index = {f["resolved_frame_index"]: f for f in frames}
                        self.assertEqual(len(frames), len(by_index))
                        self.assertIs(by_index[0]["audio_latent"], self.audio)
                        self.assertEqual("latent" in by_index[0], step < 2)
                        self.assertEqual(123 in by_index, step < 1)
                        self.assertTrue(torch.equal(by_index[36]["latent"], self.extra["latent"]))
                        self.assertEqual(68 in by_index, step < len(expected))
                        if step < len(expected):
                            self.assertTrue(torch.equal(by_index[68]["latent"], expected[step]))
        self.assertEqual([r["resolved_frame_index"] for r in self.meta["minimax_keyframes"]], [0, 36, 123])
        self.assertIs(self.first["latent"], self.pattern)
        self.assertNotIn("timestep_start", self.meta)
        self.assertNotIn("timestep_end", self.meta)

    def test_several_exact_indices_across_multiple_conditioning_entries(self):
        other = self.tokens + 1
        self.positive.append([other, self.meta])
        indices = (1, 34, 68, 122)
        rows = self.build(timing(raw=True, frames="1,34,68,122"), "Semantic only", "Semantic only")
        self.assertCountEqual(self.encoded, indices)
        for step, sigma in enumerate(self.sigmas[:-1]):
            selected = active(rows, sigma)
            self.assertCountEqual([id(t) for t, _ in selected], [id(self.tokens), id(other)])
            for _, meta in selected:
                frames = {f["resolved_frame_index"]: f for f in meta["minimax_keyframes"]}
                self.assertEqual(set(frames), {0, 36, *indices} if step == 0 else {0, 36})
                if step == 0:
                    for idx in indices:
                        self.assertTrue(torch.equal(frames[idx]["latent"], self.pattern + idx))

    def test_invalid_active_frame_lists(self):
        for text in ("", "0", "123", "124", "-1", "2.5", "abc", "68,68", "1,2,3,4,5"):
            with self.subTest(text=text), self.assertRaises(ValueError):
                self.build(timing(soft=True, frames=text))


if __name__ == "__main__":
    unittest.main()
