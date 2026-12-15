"""Order and local lag consensus on synthetic motion, independent of ComfyUI."""
import unittest
import torch

if __package__:
    from . import yaw_wan_h3_trajectory_v14 as m
else:
    import yaw_wan_h3_trajectory_v14 as m


class MatchingTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.addClassCleanup(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(1)

    def test_repeated_pulses_and_uneven_clock(self):
        t = m.v8._clock(37, slice(None))[0]
        mid = (t[1:] + t[:-1]) / 2

        def train(delay):
            speed = sum(torch.exp(-.5 * ((mid - delay - x) / 3.).square())
                        for x in (12, 30, 48, 66, 84))
            field = torch.stack((speed, speed * 0., speed), -1)
            return field[:, None, None].expand(-1, 4, 6, 3), torch.ones(len(mid), 4, 6, 1)

        for delay in (12, -12, 21):
            probe = {}
            lag = m._phase_lag(train(0), train(delay), t, 60, probe, True, False)
            self.assertTrue(probe["reranked"].any())
            self.assertAlmostEqual(float(lag[14].mean()), delay, places=4)
            self.assertFalse(torch.equal(probe["raw_winner"][14], probe["winner"][14]))
        lag = m._phase_lag(train(0), train(0), t, 60, {}, True, True)
        self.assertEqual(float(lag.abs().max()), 0.)

    def test_signed_consensus_abstains_on_ties_without_blending(self):
        for sign in (1., -1.):
            lag = sign * torch.tensor([[[9., 9., -21.], [9., 0., -21.], [9., -21., -21.]]])
            weight = (lag != 0).float()
            original = m._average(lag[..., None]).squeeze(-1)
            resolved, mixed, abstained = m._resolve_conflicts(lag, weight, original)
            self.assertTrue(abstained[0, 1, 1])
            self.assertEqual(float(resolved[0, 1, 1]), 0.)
            self.assertNotEqual(float(original[0, 1, 1]), 0.)
            self.assertTrue(torch.equal(resolved[~mixed], original[~mixed]))
            # A low-confidence, long opposing lag must not cancel eight good votes.
            lag.fill_(sign * 6.)
            lag[0, 0, 0] = -sign * 27.
            weight.fill_(1.)
            filtered, _, skip = m._resolve_conflicts(lag, weight, m._average(lag[..., None])[..., 0])
            self.assertFalse(skip[0, 1, 1])
            self.assertAlmostEqual(float(filtered[0, 1, 1]), sign * 6., places=5)

    def test_quiet_and_long_clips(self):
        for n in (7, 37, 107):
            t = m.v8._clock(n, slice(None))[0]
            signal = torch.zeros(n - 1, 3, 4, 3), torch.zeros(n - 1, 3, 4, 1)
            r = m._phase_lag(signal, signal, t, 60, {}, True, True)
            self.assertTrue(torch.equal(r, torch.zeros_like(r)))


if __name__ == "__main__":
    unittest.main()
