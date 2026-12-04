"""Transition math and state regression checks; no simulator/GPU required."""
import unittest

import torch

from gait_transition import GaitTransition


class TransitionTests(unittest.TestCase):
    def test_tfgait_paper_numeric_example_and_speed_bound(self):
        source = torch.tensor([[3.,.5,0,0,.5]]).repeat(3,1)
        target = torch.tensor([[4.,.5,0,0,.4]]).repeat(3,1)
        scheduler = GaitTransition(source,.02,"tfgait")
        scheduler.begin(source,target,torch.ones(3,dtype=torch.bool),torch.tensor([1.,2.5,100.]),torch.ones(3))
        torch.testing.assert_close(scheduler.duration,torch.tensor([.2636997,.1168746,.1168746]),atol=1e-6,rtol=0)

    def test_tfgait_blends_period_instead_of_frequency(self):
        source = torch.tensor([[2.5,.5,0,0,.5]])
        target = torch.tensor([[5.,0,0,0,.4]])
        scheduler = GaitTransition(source,.1,"tfgait")
        scheduler.begin(source,target,torch.tensor([True]),torch.zeros(1),torch.zeros(1))
        profile,_ = scheduler.advance()
        self.assertAlmostEqual(float(profile[0,0]),3.,places=5)
        self.assertAlmostEqual(float(profile[0,4]),.46666667,places=5)
        for _ in range(20):
            profile,clock = scheduler.advance()
        torch.testing.assert_close(profile,target)
        torch.testing.assert_close(clock,target[:,0])

    def test_bgs_released_scheduler_direction_asymmetry(self):
        source = torch.tensor([[3.,.5,0,0,.5],[4.,.5,0,0,.4]])
        target = source.flip(0)
        scheduler = GaitTransition(source,.02,"bgs")
        scheduler.begin(source,target,torch.ones(2,dtype=torch.bool),torch.ones(2),torch.ones(2))
        torch.testing.assert_close(scheduler.frames,torch.tensor([8.,8.]))
        torch.testing.assert_close(scheduler.increment,torch.tensor([4.,1.]))
        torch.testing.assert_close(scheduler.duration,torch.tensor([.04,.16]))
        scheduler.advance();scheduler.advance()
        self.assertEqual(scheduler.ready.tolist(),[True,False])
        for _ in range(6):
            scheduler.advance()
        torch.testing.assert_close(scheduler.profile,target)

    def test_active_transition_cannot_be_restarted(self):
        source = torch.tensor([[3.,.5,0,0,.5]])
        target = torch.tensor([[4.,.5,0,0,.4]])
        scheduler = GaitTransition(source,.02,"tfgait")
        scheduler.begin(source,target,torch.tensor([True]),torch.ones(1),torch.ones(1))
        scheduler.advance()
        before = scheduler.progress.clone()
        scheduler.begin(source,source,torch.tensor([False]),torch.ones(1),torch.ones(1))
        torch.testing.assert_close(scheduler.progress,before)
        with self.assertRaises(ValueError):
            scheduler.begin(source,source,torch.tensor([True]),torch.ones(1),torch.ones(1))

    def test_partial_reset_keeps_other_transition(self):
        source = torch.tensor([[3.,.5,0,0,.5]]).repeat(2,1)
        target = torch.tensor([[4.,0,0,0,.4]]).repeat(2,1)
        scheduler = GaitTransition(source,.02,"bgs")
        scheduler.begin(source,target,torch.ones(2,dtype=torch.bool),torch.ones(2),torch.ones(2))
        scheduler.advance()
        scheduler.reset(torch.tensor([True,False]),source[:1])
        self.assertEqual(scheduler.ready.tolist(),[True,False])
        torch.testing.assert_close(scheduler.profile[:1],source[:1])
        self.assertGreater(float(scheduler.progress[1]),0.)

    def test_all_wtw_endpoints_reached_without_nan(self):
        from gait_profiles import ADAPT_GAITS
        table=torch.tensor(list(ADAPT_GAITS.values()))
        pairs=[(i,j) for i in range(6) for j in range(6) if i!=j]
        a=table[[i for i,j in pairs]];b=table[[j for i,j in pairs]]
        for method in ("bgs","tfgait"):
            scheduler=GaitTransition(a,.02,method)
            scheduler.begin(a,b,torch.ones(30,dtype=torch.bool),torch.ones(30),torch.ones(30))
            for _ in range(100):
                profile,clock=scheduler.advance()
                self.assertTrue(bool(torch.isfinite(profile).all()))
                self.assertTrue(bool((clock>0).all()))
            torch.testing.assert_close(profile,b)
            self.assertTrue(bool(scheduler.ready.all()))

    def test_four_leg_reference_and_tfgait_delay_sign(self):
        source=torch.tensor([[3.,.5,0,0,.5]])
        target=torch.tensor([[3.,0,.5,0,.5]])
        phases={}
        for method in ("bgs","tfgait"):
            scheduler=GaitTransition(source,.02,method)
            initial=(scheduler.foot_offsets+torch.tensor([[.123]])).remainder(1.)
            torch.testing.assert_close(initial,torch.tensor([[.623,.123,.123,.623]]))
            scheduler.begin(source,target,torch.tensor([True]),torch.zeros(1),torch.zeros(1))
            scheduler.progress.fill_(.5)
            scheduler.increment.zero_()
            scheduler.advance()
            phases[method]=scheduler.foot_offsets.clone()
            self.assertAlmostEqual(float(scheduler.foot_offsets[0,0]),.5)
        # Advances and delays have opposite interpolation directions on a
        # half-cycle change; simply interpolating WTW's three commands loses it.
        torch.testing.assert_close(phases['bgs'],torch.tensor([[.5,.75,1.,.75]]))
        torch.testing.assert_close(phases['tfgait'],torch.tensor([[.5,.25,0.,.25]]))


if __name__ == "__main__":
    unittest.main()
