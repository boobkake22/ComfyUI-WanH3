"""CPU checks of the Wan branches, using the native sampler and VAE call signatures."""

import unittest
from itertools import product
from types import SimpleNamespace
from unittest.mock import Mock

import torch

from wanh3 import nodes

if __package__:
    from .helpers import install_modules
else:
    from helpers import install_modules


HIGH, STEP, WINDOW = "High estimate", "One low step", "Finished window"


class PreparationTests(unittest.TestCase):
    def setUp(self):
        self.node = nodes.WanReferencePreparation()
        self.vae, self.guider, self.sampler, self.noise = object(), object(), object(), object()
        self.sigmas = torch.tensor([0.8574, 0.68, 0.44, 0.0])
        self.disable = Mock(return_value=SimpleNamespace(result=(self.noise,)))
        self.sample = Mock(side_effect=self.sampling)
        self.decode = Mock(side_effect=self.decoding)
        native = SimpleNamespace(
            DisableNoise=SimpleNamespace(execute=self.disable),
            SamplerCustomAdvanced=SimpleNamespace(execute=self.sample),
        )
        install_modules(
            self,
            {
                "comfy_extras.nodes_custom_sampler": native,
                "nodes": SimpleNamespace(VAEDecode=lambda: SimpleNamespace(decode=self.decode)),
            },
        )
        self.clip(21)

    def clip(self, groups):
        # The draft and handoff carry a common time ramp. Each sampler port
        # adds a distinct offset, so we can identify both source and frame.
        time = torch.arange(groups, dtype=torch.float32) / 256
        self.handoff = {
            "samples": time.view(1, 1, -1, 1, 1).expand(1, 16, -1, 1, 2).clone(),
            "batch_index": [0],
        }
        self.draft = self.decoding(self.vae, self.handoff)[0]

    def sampling(self, noise, guider, sampler, sigmas, latent_image):
        self.assertIs(noise, self.noise)
        self.assertIs(guider, self.guider)
        self.assertIs(sampler, self.sampler)
        self.assertFalse(self.decode.called, "Finish low sampling before loading the VAE")
        self.assertEqual(latent_image["batch_index"], [0])
        x = latent_image["samples"]
        state = {"samples": x + 0.5}
        estimate = {"samples": x + 0.25}
        return SimpleNamespace(result=(state, estimate))

    def decoding(self, vae, samples):
        self.assertIs(vae, self.vae)
        ramp = samples["samples"][0, 0, :, 0, 0]
        frames = torch.linspace(ramp[0], ramp[-1], 4 * (len(ramp) - 1) + 1)
        return (frames[:, None, None, None].expand(-1, 8, 16, 3).clone(),)

    def prepare(self, first=WINDOW, last=STEP, **overrides):
        inputs = dict(
            handoff=self.handoff,
            draft=self.draft,
            vae=self.vae,
            low_guider=self.guider,
            low_sampler=self.sampler,
            low_sigmas=self.sigmas,
            opening_finish=first,
            closing_finish=last,
        )
        inputs.update(overrides)
        return self.node.prepare(**inputs)

    def test_all_finish_pairs_and_lazy_sampling(self):
        spec = self.node.INPUT_TYPES()["required"]
        self.assertTrue(spec["low_guider"][1]["lazy"])
        for first, last in product((HIGH, STEP, WINDOW), repeat=2):
            with self.subTest(first=first, last=last):
                self.check_pair(first, last)

    def check_pair(self, first, last):
        for mock in self.disable, self.sample, self.decode:
            mock.reset_mock()
        needed = (first, last) != (HIGH, HIGH)
        self.assertEqual(self.node.check_lazy_status(first, last), ["low_guider"] if needed else [])
        self.assertEqual(self.node.check_lazy_status(first, last, self.guider), [])
        refs, preview, report = self.prepare(first, last, low_guider=self.guider if needed else None)
        self.assertEqual(report.count("1 low step"), int(STEP in (first, last)))
        self.assertEqual("shared" in report, first == last == STEP)
        self.assertEqual(report.count("3 low steps"), (first, last).count(WINDOW))
        self.assertEqual(report.count("0 low steps"), (first, last).count(HIGH))
        self.assertIsInstance(refs, nodes.References)
        self.assertIs(refs.draft, self.draft)
        self.assertEqual((refs.opening_finish, refs.closing_finish), (first, last))
        offsets = {HIGH: 0, STEP: 0.25, WINDOW: 0.5}
        expected = torch.stack([self.draft[0] + offsets[first], self.draft[-1] + offsets[last]])
        self.assertTrue(torch.equal(refs.opening, expected[:1]))
        self.assertTrue(torch.equal(refs.closing, expected[-1:]))
        self.assertTrue(torch.equal(preview, expected))
        for edge in (refs.opening, refs.closing):
            self.assertEqual(edge.untyped_storage().nbytes(), edge.numel() * edge.element_size())

        # A step shared by two ends still samples and decodes only once.
        x = self.handoff["samples"]
        calls = []
        if STEP in (first, last):
            calls.append((self.sigmas[:2], x))
        if first == WINDOW:
            calls.append((self.sigmas, x[:, :, :4]))
        if last == WINDOW:
            calls.append((self.sigmas, x[:, :, -4:]))
        self.assertEqual(self.disable.call_count, len(calls))
        self.assertEqual(self.sample.call_count, len(calls))
        self.assertEqual(self.decode.call_count, len(calls))
        for call, (schedule, source) in zip(self.sample.call_args_list, calls):
            self.assertTrue(torch.equal(call.args[3], schedule))
            self.assertTrue(torch.equal(call.args[4]["samples"], source))

    def test_sample_report_matches_scheduled_intervals(self):
        # The unaccelerated low expert has eleven intervals after the split.
        self.sigmas = torch.tensor(
            [
                0.87433,
                0.8575097,
                0.8372093,
                0.8138177,
                0.7856744,
                0.75,
                0.70638,
                0.6499596,
                0.5714286,
                0.46286702,
                0.29694322,
                0.0,
            ]
        )
        _, _, report = self.prepare(WINDOW, STEP)
        self.assertEqual(
            report,
            "Opening · finished window (13 frames)\n"
            "11 low steps · σ 0.87433 → 0\n\nClosing · full clip (81 frames)\n"
            "1 low step · σ 0.87433 → 0.85751 · prediction",
        )
        self.assertEqual([len(c.args[3]) - 1 for c in self.sample.call_args_list], [1, 11])

    def test_finished_windows_do_not_alias_the_handoff(self):
        # A sampler may operate in place. Separate crops must own their storage.
        x = self.handoff["samples"]
        original = x.clone()
        self.prepare(WINDOW, WINDOW)
        for call in self.sample.call_args_list:
            crop = call.args[4]["samples"]
            self.assertTrue(crop.is_contiguous())
            crop.zero_()
        self.assertTrue(torch.equal(x, original))

    def test_short_windows_leave_a_middle_group(self):
        for groups in (5, 7, 9):
            with self.subTest(groups=groups):
                self.sample.reset_mock()
                self.decode.reset_mock()
                self.clip(groups)
                self.prepare(WINDOW, WINDOW)
                width = (groups - 1) // 2
                x = self.handoff["samples"]
                a, b = self.sample.call_args_list
                self.assertTrue(torch.equal(a.args[4]["samples"], x[:, :, :width]))
                self.assertTrue(torch.equal(b.args[4]["samples"], x[:, :, -width:]))
        self.clip(4)
        with self.assertRaises(ValueError):
            self.prepare(WINDOW, HIGH)

    def test_missing_clean_estimate_cannot_leak_noisy_state(self):
        # Without an x0 callback Comfy returns the same object on both ports.
        self.sample.side_effect = lambda *args: (self.handoff, self.handoff)
        self.disable.return_value = (self.noise,)
        with self.assertRaisesRegex(ValueError, "clean estimate"):
            self.prepare(STEP, STEP)
        self.decode.assert_not_called()
        # A single interval all the way to zero already returns clean state.
        refs, _, _ = self.prepare(STEP, HIGH, low_sigmas=torch.tensor([0.85, 0.0]))
        self.assertEqual(refs.opening_finish, STEP)

    def test_invalid_schedules_never_certify_a_window(self):
        for sigmas in (
            None,
            torch.tensor([1, 0]),
            self.sigmas[None],
            self.sigmas[:-1],
            torch.tensor([0.0]),
            torch.tensor([0.85, 0.0]),
            torch.tensor([1.2, 0.7, 0.0]),
            torch.tensor([0.85, 0.9, 0.0]),
            torch.tensor([0.85, 0.85, 0.0]),
            torch.tensor([0.85, float("nan"), 0.0]),
        ):
            with self.subTest(sigmas=sigmas), self.assertRaises(ValueError):
                self.prepare(low_sigmas=sigmas)
        for key in ("low_guider", "low_sampler"):
            with self.subTest(key=key), self.assertRaises(ValueError):
                self.prepare(**{key: None})
        self.sample.assert_not_called()

    def test_invalid_handoff_or_draft_fails_before_sampling(self):
        x = self.handoff["samples"]
        for latent in (
            None,
            {},
            {"samples": x[0]},
            {"samples": x[:, :4]},
            {"samples": x.long()},
            {"samples": x.expand(2, -1, -1, -1, -1)},
            {"samples": x[:, :, :0]},
            {"samples": x, "noise_mask": torch.ones(1)},
        ):
            with self.assertRaises(ValueError):
                self.prepare(handoff=latent)
        for bad in (None, self.draft[:-1], self.draft[:, :-1], self.draft[..., :1], self.draft.long()):
            with self.assertRaises(ValueError):
                self.prepare(draft=bad)
        with self.assertRaises(ValueError):
            self.prepare("unknown", HIGH)
        self.sample.assert_not_called()

    def test_invalid_decoded_endpoint_never_becomes_a_reference(self):
        self.decode.side_effect = None
        for bad in (self.draft[:12], self.draft[:13, :, :-1], torch.full_like(self.draft[:13], float("nan"))):
            self.decode.reset_mock()
            self.decode.return_value = (bad,)
            with self.assertRaises(ValueError):
                self.prepare(HIGH, WINDOW)


if __name__ == "__main__":
    unittest.main()
