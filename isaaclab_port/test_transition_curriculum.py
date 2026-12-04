import unittest

import torch

from transition_curriculum import TransitionCurriculum


class CurriculumTests(unittest.TestCase):
    def make(self,n=128,fraction=.25):
        torch.manual_seed(42)
        commands=torch.zeros(n,15);commands[:,0]=.5
        c=TransitionCurriculum(commands,.02,fraction)
        c.reset(slice(None),commands)
        return c,commands

    def test_boot_is_protected_and_all_ordered_pairs_sampled(self):
        c,cmd=self.make(fraction=0.)
        ready=torch.ones(len(cmd),dtype=torch.bool)
        for step in range(1500):
            changed,_=c.step(torch.full((len(cmd),),step),ready,cmd)
            if step<130:self.assertFalse(bool(changed.any()))
        self.assertEqual(c.statistics()['ordered_pairs_observed'],30)
        self.assertEqual(int(c.pair_counts.diag().sum()),0)

    def test_steady_episodes_hold_after_first_request(self):
        c,cmd=self.make(fraction=1.)
        ready=torch.ones(len(cmd),dtype=torch.bool)
        switches=torch.zeros(len(cmd),dtype=torch.long)
        for step in range(1000):
            changed,_=c.step(torch.full((len(cmd),),step),ready,cmd)
            switches+=changed
        self.assertTrue(bool((switches<=1).all()))
        self.assertGreater(int(switches.sum()),80)

    def test_busy_scheduler_cannot_be_retargeted(self):
        c,cmd=self.make()
        changed,gaits=c.step(torch.full((len(cmd),),250),torch.zeros(len(cmd),dtype=torch.bool),cmd)
        self.assertFalse(bool(changed.any()))
        self.assertEqual(int(gaits.sum()),0)

    def test_velocity_range_and_partial_reset(self):
        c,cmd=self.make()
        for step in range(600):
            c.step(torch.full((len(cmd),),step),torch.ones(len(cmd),dtype=torch.bool),cmd)
            self.assertTrue(bool((cmd[:,0]>=.5-1e-6).all() and (cmd[:,0]<=1.2+1e-6).all()))
            self.assertTrue(bool((cmd[:,1].abs()<=.100001).all() and (cmd[:,2].abs()<=.200001).all()))
        previous=c.gait[1:].clone()
        c.reset(torch.tensor([0]),cmd[:1])
        self.assertEqual(int(c.gait[0]),0)
        torch.testing.assert_close(c.gait[1:],previous)


if __name__=='__main__':unittest.main()
