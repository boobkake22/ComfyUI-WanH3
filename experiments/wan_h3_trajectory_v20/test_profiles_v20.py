"""Wan schedules and expert settings from the three previous sampling profiles."""
import unittest

import torch

from build_workflow import PROFILES


# Independent float32 readbacks of T2V Simple/Balanced, budgets 7/30, after
# inserting the late high evaluation. The split sigma belongs to both experts.
BASE = (
    1.0, 0.9971641898155212, 0.9941458106040955, 0.9908256530761719,
    0.9873777627944946, 0.9836838841438293, 0.9795918464660645, 0.9753099679946899,
    0.9706854820251465, 0.9655172228813171, 0.9600575566291809, 0.9541007876396179,
    0.9473683834075928, 0.9401686191558838, 0.9322083592414856, 0.9230769276618958,
    0.9131497740745544, 0.9019743800163269, 0.8888888955116272, 0.8759999871253967,
    0.8743299841880798, 0.8575096726417542, 0.8372092843055725, 0.8138176798820496,
    0.7856743931770325, 0.75, 0.7063800096511841, 0.6499596238136292,
    0.5714285969734192, 0.46286702156066895, 0.29694321751594543, 0.0,
)

HIGH_ONLY = (
    1.0, 0.9812520742416382, 0.9566278457641602, 0.9231507182121277,
    0.8759999871253967, 0.8749999403953552, 0.8596109747886658, 0.8423417210578918,
    0.8228339552879333, 0.8004019260406494, 0.7742510437965393, 0.7444606423377991,
    0.7094303369522095, 0.6676509380340576, 0.6158524751663208, 0.5520206689834595,
    0.4715350568294525, 0.365743488073349, 0.22021496295928955, 0.0,
)

BOTH = (
    1.0, 0.9797316193580627, 0.9525395631790161, 0.9144684076309204,
    0.8759999871253967, 0.8573569059371948, 0.7621585726737976, 0.5717141628265381, 0.0,
)


class WanProfileTests(unittest.TestCase):
    def test_expert_settings(self):
        keys = ("split", "shift", "high_cfg", "low_cfg", "high_lora", "low_lora")
        self.assertEqual([tuple(p[k] for k in keys) for p in PROFILES], [
            (20, 12.0, 3.5, 3.5, 0.0, 0.0),  # Base, Phase C4/C5
            (5, 8.0, 1.0, 3.5, 1.0, 0.0),    # High only, v0.19 B
            (5, 8.0, 1.0, 1.0, 1.0, 1.35),   # Both, v0.19 A
        ])

    def test_manual_sigmas_match_both_experts_exactly(self):
        self.assertEqual(len(PROFILES), 3)
        for profile, (curve, split) in zip(PROFILES, ((BASE, 20), (HIGH_ONLY, 5), (BOTH, 5))):
            with self.subTest(high_steps=split, low_steps=len(curve)-1-split):
                # Core ManualSigmas parses decimal numbers without scientific notation.
                values = [s.strip() for s in profile["curve"].split(",")]
                for value in values:
                    self.assertRegex(value, r"^(?:\d+|\d*\.\d+)$")
                actual = torch.tensor([float(s) for s in values], dtype=torch.float32)
                expected = torch.tensor(curve, dtype=torch.float32)
                cut = profile["split"]
                self.assertIs(type(cut), int)
                self.assertTrue(torch.equal(actual[:cut+1], expected[:split+1]))
                self.assertTrue(torch.equal(actual[cut:], expected[split:]))


if __name__ == "__main__":
    unittest.main()
