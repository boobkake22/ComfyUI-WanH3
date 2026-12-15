"""Native Wan motion, appearance invariance, confidence and H3 interval geometry."""
import unittest

import torch
import torch.nn.functional as F

if __package__:
    from . import wan_h3_motion as motion
else:
    import wan_h3_motion as motion


def clock(groups):
    widths = torch.full((groups,), 4.)
    widths[::5] = 1.
    return widths.cumsum(0) - (widths + 1.) / 2.


def clip(count, dx=0, dy=0):
    frame = torch.rand(24, 40, generator=torch.Generator().manual_seed(139))
    planes = torch.stack([frame.roll((i * dy, i * dx), (0, 1)) for i in range(count)])
    return planes[..., None].expand(-1, -1, -1, 3)


class MotionTests(unittest.TestCase):
    def test_static_scene_supports_quiet_motion_but_flat_areas_are_unknown(self):
        images = clip(17)
        frames = images * torch.linspace(.3, .7, 17).view(-1, 1, 1, 1) + .15
        with torch.autocast("cpu", dtype=torch.bfloat16):
            flow, confidence = motion.extract(frames, clock(7), (6, 10))
        self.assertEqual(tuple(flow.shape), (6, 6, 10, 2))
        self.assertEqual(tuple(confidence.shape), (6, 6, 10))
        self.assertEqual(flow.abs().max().item(), 0.)
        self.assertGreater(confidence.min().item(), .99)
        flat, certainty = motion.extract(torch.full_like(images, .3), clock(7), (6, 10))
        self.assertEqual(flat.abs().max().item(), 0.)
        self.assertEqual(certainty.max().item(), 0.)

    def test_actual_clock_5_and_15_seconds(self):
        for count, groups, length in [(81, 37, 124), (241, 107, 362)]:
            centers = clock(groups)
            flow, confidence = motion.extract(clip(count, 1, -1), centers, (6, 10))
            # The first and fifth intervals have different widths from the middle ones.
            expected = centers.diff()[:, None] * (count - 1) / (length - 1) * torch.tensor([.25, -.25])
            torch.testing.assert_close(flow[:, 3, 5], expected, atol=1e-5, rtol=1e-5)
            self.assertGreater(confidence[:, 3, 5].min().item(), .99)
            self.assertTrue(torch.isfinite(flow).all())
            self.assertTrue(((confidence >= 0) & (confidence <= 1)).all())

    def test_retiming_composes_displacement_and_temporal_fraction(self):
        # After one complete frame at +1 cell, the remaining motion is sampled
        # from the next cell, where a different velocity applies.
        fields = torch.zeros(4, 2, 5, 3)
        fields[..., 2] = 1.
        fields[0, ..., 0] = 1.
        fields[1, :, 2, 0] = .5
        fields[2, :, :, 1] = 1.
        flow, confidence = motion._retime(fields, clock(2))
        torch.testing.assert_close(flow[0, 0, 1], torch.tensor([1.5, .5]))
        self.assertEqual(confidence[0, 0, 1].item(), 1.)

    def test_h3_preview_motion_tolerates_blur_and_contrast(self):
        data = clip(6, 2, 1)[..., 0].unsqueeze(1) * 2 - 1
        blurred = F.avg_pool2d(data, 3, 1, 1) * .55 + .15
        for sample in (data, blurred):
            flow, conf = motion.match(sample, (6, 10))
            interior = flow[:, 1:-1, 1:-2]
            torch.testing.assert_close(interior, torch.tensor([.5, .25]).expand_as(interior),
                                       atol=2e-3, rtol=0.)
            self.assertGreater(conf[:, 1:-1, 1:-2].mean().item(), .98)

    def test_subpixel_motion_and_occlusion(self):
        gray = F.avg_pool2d(clip(2)[..., 0].unsqueeze(1), 3, 1, 1)
        gray[1] = (gray[0] + gray[0].roll(1, -1)) * .5
        flow, confidence = motion.match(gray, (6, 10))
        mean_x = flow[:, 1:-1, 1:-1, 0].mean().item()
        self.assertGreater(mean_x, .08)
        self.assertLess(mean_x, .17)
        self.assertGreater(confidence.mean().item(), .4)
        gray[1] = 0.
        flow, confidence = motion.match(gray, (6, 10))
        self.assertEqual(confidence.max().item(), 0.)
        self.assertEqual(flow.abs().max().item(), 0.)

    def test_invalid_clock_and_missing_images(self):
        for images, centers in [(clip(1), clock(7)), (clip(4), clock(6))]:
            with self.assertRaises(ValueError):
                motion.extract(images, centers, (6, 10))


if __name__ == "__main__":
    unittest.main()
