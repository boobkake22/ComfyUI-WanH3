"""CPU checks for the Wan handoff windows and independent endpoint selectors."""
from itertools import product
import unittest

import torch

if __package__:
    from . import yaw_wan_h3_trajectory_v19 as nodes
else:
    import yaw_wan_h3_trajectory_v19 as nodes


class WindowTests(unittest.TestCase):
    def setUp(self):
        self.node = nodes.NODE_CLASS_MAPPINGS["YAWWanEndpointWindowsV19"]()

    def test_time_slices_preserve_values_and_own_only_their_window(self):
        # A strided handoff makes a crop that still aliases the draft easy to detect.
        x = torch.arange(16 * 42 * 3 * 5, dtype=torch.float32).view(1, 16, 42, 3, 5)[:, :, ::2]
        original = x.clone()
        video = {"samples": x, "batch_index": [0]}
        opening, closing = self.node.split(video)
        for output, expected in ((opening, x[:, :, :4]), (closing, x[:, :, 17:])):
            window = output["samples"]
            self.assertEqual(output["batch_index"], [0])
            torch.testing.assert_close(window, expected, rtol=0, atol=0)
            self.assertTrue(window.is_contiguous())
            self.assertEqual(window.untyped_storage().nbytes(), window.numel() * window.element_size())
        opening["samples"].zero_()
        self.assertTrue(torch.equal(closing["samples"], original[:, :, -4:]))
        closing["samples"].fill_(-1)
        self.assertTrue(torch.equal(video["samples"], original))

    def test_group_limits_and_required_middle(self):
        for groups in (2, 6, 64):
            with self.subTest(groups=groups):
                x = torch.ones(1, 16, 2 * groups + 1, 1, 1, dtype=torch.float16)
                for result in self.node.split({"samples": x}, groups):
                    self.assertEqual(result["samples"].shape, (1, 16, groups, 1, 1))
                    self.assertEqual(result["samples"].dtype, x.dtype)
                with self.assertRaises(ValueError):
                    self.node.split({"samples": x[:, :, :-1]}, groups)
        for groups in (-1, 0, 1, 4.0, "4", True, 65):
            with self.subTest(groups=groups), self.assertRaises(ValueError):
                self.node.split({"samples": torch.ones(1, 16, 140, 1, 1)}, groups)

    def test_rejects_masked_or_incompatible_handoffs(self):
        x = torch.ones(1, 16, 21, 2, 3)
        for bad in (None, "samples", x[0], x.expand(2, -1, -1, -1, -1),
                    x[:, :4], x.long(), x[..., :0], x[:, :, :7]):
            with self.subTest(shape=getattr(bad, "shape", None)), self.assertRaises(ValueError):
                self.node.split({"samples": bad})
        with self.assertRaisesRegex(ValueError, "unmasked"):
            self.node.split({"samples": x, "noise_mask": torch.zeros(21, 2, 3)})


class EndpointPairTests(unittest.TestCase):
    sources = {
        "Finished window": ("opening", "closing"),
        "High estimate": ("draft", "draft"),
        "One low step": ("one_step", "one_step"),
        "Full Wan": ("full", "full"),
    }

    def setUp(self):
        self.node = nodes.NODE_CLASS_MAPPINGS["YAWWanEndpointPairV19"]()
        self.images = {}
        for i, key in enumerate(("opening", "closing", "draft", "one_step", "full")):
            count = 13 if key in ("opening", "closing") else 81
            values = (i * 100 + torch.arange(count, dtype=torch.float32)) / 500
            self.images[key] = values[:, None, None, None].expand(-1, 2, 3, 3)

    def test_lazy_requests_and_frame_indices_for_all_pairs(self):
        spec = self.node.INPUT_TYPES()
        self.assertEqual(set(spec["optional"]), set(self.images))
        for socket, options in spec["optional"].values():
            self.assertEqual(socket, "IMAGE")
            self.assertTrue(options["lazy"])
        for side in ("first", "last"):
            self.assertEqual(set(spec["required"][side][0]), set(self.sources))
        for first, last in product(self.sources, repeat=2):
            with self.subTest(first=first, last=last):
                left, right = self.sources[first][0], self.sources[last][1]
                needed = {left, right}
                supplied = dict.fromkeys(self.images)
                check = self.node.check_lazy_status
                self.assertCountEqual(check(first, last, **supplied), needed)
                supplied[left] = self.images[left]
                self.assertCountEqual(check(first, last, **supplied), needed - {left})
                supplied[right] = self.images[right]
                self.assertEqual(check(first, last, **supplied), [])
                a, b, pair = self.node.select(first, last, **supplied)
                expected = torch.stack((self.images[left][0], self.images[right][-1]))
                self.assertTrue(torch.equal(a, expected[:1]))
                self.assertTrue(torch.equal(b, expected[1:]))
                self.assertTrue(torch.equal(pair, expected))

    def test_missing_or_invalid_selected_images(self):
        select = self.node.select
        with self.assertRaisesRegex(ValueError, "opening"):
            select("Finished window", "High estimate", draft=self.images["draft"])
        for value in (None, [], torch.empty(0, 2, 3, 3), torch.empty(2, 3, 3),
                      torch.empty(1, 2, 3, 4)):
            with self.subTest(shape=getattr(value, "shape", None)), self.assertRaisesRegex(
                    ValueError, "closing"):
                select("Full Wan", "Finished window", full=self.images["full"], closing=value)
        with self.assertRaisesRegex(ValueError, "matching resolutions"):
            select("One low step", "High estimate", one_step=self.images["one_step"],
                   draft=self.images["draft"][:, :1])


if __name__ == "__main__":
    unittest.main()
