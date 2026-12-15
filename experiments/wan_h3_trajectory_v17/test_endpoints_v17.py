import unittest
from unittest.mock import patch

import torch
import yaw_wan_h3_trajectory_v17 as node

v9 = node.v9


def active(rows, sigma):
    return [m for _, m in rows if m.get("timestep_start", 2) >= sigma >= m.get("timestep_end", -1)]


def images(m):
    return [k["resolved_frame_index"] for k in m.get("minimax_keyframes", ()) if k.get("latent") is not None]


class ScheduleTests(unittest.TestCase):
    def setUp(self):
        self.sigmas = torch.tensor([1., .994, .988, .95, .90, .8, .5, .3, 0.])
        self.tokens = torch.randn(1, 3, 4)
        self.latent = torch.randn(1, 24, 1, 8, 12)
        self.audio = torch.randn(1, 2)
        self.meta = dict(strength=.8, minimax_visual_cond_noise_aug=.12, minimax_token_tags=(1, 2),
                         minimax_keyframes=[dict(resolved_frame_index=0, latent=self.latent, audio_latent=self.audio),
                                            dict(resolved_frame_index=123, latent=self.latent)])
        self.timing = v9.Timing(False, False, (), 1, 4, 0., 3)

    def args(self, first="Early 1", last="Semantic only"):
        pair, = v9.v7.H3Experiment().build(first, last, 4, 4)
        return ([[self.tokens, self.meta]], self.sigmas, pair, 124, self.timing, None, None, None)

    def test_windows(self):
        for prediction in [1, 2]:
            for weight in [0., .25, .5, 1.]:
                for mode in ["Early 1", "Low frequency + early 1"]:
                    rows, = node.H3Endpoints().build(*self.args(mode), prediction, weight)
                    self.assertTrue(all(t is self.tokens for t, _ in rows))
                    for i, sigma in enumerate(self.sigmas[:-1], 1):
                        a = active(rows, float(sigma))
                        expected = weight if i == prediction else 0.
                        self.assertEqual(len(a), 2 if 0 < expected < 1 else 1)
                        self.assertAlmostEqual(sum(m["strength"] for m in a), .8)
                        self.assertAlmostEqual(sum(m["strength"] for m in a if 0 in images(m)), .8 * expected)
                        for m in a:
                            self.assertEqual(m["minimax_token_tags"], (1, 2))
                            self.assertIs(m["minimax_keyframes"][0]["audio_latent"], self.audio)
                            self.assertEqual("minimax_visual_cond_noise_aug" in m, bool(images(m)))
                            self.assertNotIn(123, images(m))
        self.assertEqual(images(self.meta), [0, 123])
        self.assertNotIn("timestep_end", self.meta)

    def test_preserve_old_routes(self):
        for mode in v9.v7.MODES:
            args = self.args(mode, "Early 2")
            prev, = v9.H3Endpoints().build(*args)
            new, = node.H3Endpoints().build(*args)
            for sigma in self.sigmas[:-1]:
                a, b = active(prev, sigma), active(new, sigma)
                self.assertEqual(len(a), len(b))
                for x, y in zip(a, b):
                    self.assertEqual(x.keys(), y.keys())
                    self.assertEqual(images(x), images(y))
                    for f, g in zip(x["minimax_keyframes"], y["minimax_keyframes"]):
                        if "latent" in f:
                            self.assertTrue(torch.equal(f["latent"], g["latent"]))

    def test_last_and_interior_are_independent(self):
        args = list(self.args(last="Early 1"))
        args[4:] = (v9.Timing(True, True, (34,), 1, 4, 0., 3), torch.zeros(124, 1, 1, 3),
                    object(), {"samples": torch.zeros(1, 1, 24, 37, 8, 12)})
        with patch.object(v9, "_encode_still", return_value=self.latent) as enc:
            rows, = node.H3Endpoints().build(*args, 2, .5)
            enc.assert_called_once()
        self.assertEqual([images(m) for m in active(rows, 1.)], [[123, 34]])
        self.assertEqual([images(m) for m in active(rows, .994)], [[0, 34], [34]])
        self.assertEqual([images(m) for m in active(rows, .988)], [[]])

    def test_empty_branch_and_bad_inputs(self):
        self.meta["minimax_keyframes"][0].pop("audio_latent")
        self.meta.pop("strength")
        rows, = node.H3Endpoints().build(*self.args(), 2, .5)
        self.assertNotIn("minimax_keyframes", active(rows, 1.)[0])
        self.assertEqual([x["strength"] for x in active(rows, .994)], [.5, .5])
        for i, w in [(0, .5), (3, .5), (1, -1), (1, 1.1), (2, float("nan"))]:
            with self.assertRaises(ValueError):
                node.H3Endpoints().build(*self.args(), i, w)


if __name__ == "__main__":
    unittest.main()
