import unittest

import torch

from transition_curriculum import TransitionCurriculum, TrotRunCurriculum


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

    def test_focused_episodes_can_isolate_speed_and_gait_changes(self):
        torch.manual_seed(42)
        commands = torch.zeros(128, 15)
        curriculum = TransitionCurriculum(commands, .02, max_vx=2., min_vx=0., focus_fraction=1.)
        curriculum.reset(slice(None), commands)
        initial_speed = commands[:, 0].clone()
        ready = torch.ones(128, dtype=torch.bool)
        for tick in range(650):
            curriculum.step(torch.full((128,), tick), ready, commands)
        speed_only = curriculum.focus == 1
        gait_only = curriculum.focus == 2
        combined = curriculum.focus == 3
        self.assertTrue(all(bool(mask.any()) for mask in (speed_only, gait_only, combined)))
        self.assertTrue(bool((curriculum.focus_speed_events[speed_only | combined] == 2).all()))
        self.assertTrue(bool((curriculum.focus_speed_events[gait_only] == 0).all()))
        self.assertTrue(bool((curriculum.focus_gait_events[speed_only] <= 1).all()))
        self.assertTrue(bool((curriculum.focus_gait_events[gait_only | combined] == 2).all()))
        torch.testing.assert_close(commands[:, 0], initial_speed)

    def test_endpoint_run_episodes_hold_high_speed_after_entry(self):
        torch.manual_seed(12)
        commands = torch.zeros(128, 15)
        curriculum = TransitionCurriculum(commands, .02, max_vx=2., min_vx=0., focus_fraction=1.,
                                          focus_profile='endpoint')
        curriculum.reset(slice(None), commands)
        steady = curriculum.focus == 4
        near_stop = curriculum.focus == 5
        self.assertTrue(bool(steady.any() and near_stop.any()))
        self.assertTrue(bool((commands[near_stop, 0] < .18).all()))
        ready = torch.ones(128, dtype=torch.bool)
        for tick in range(800):
            curriculum.step(torch.full((128,), tick), ready, commands)
        self.assertTrue(bool((curriculum.focus_speed_events[steady] == 0).all()))
        self.assertTrue(bool((curriculum.focus_speed_events[near_stop] == 1).all()))
        self.assertTrue(bool((curriculum.focus_gait_events[steady | near_stop] == 1).all()))
        self.assertTrue(bool((curriculum.gait[steady | near_stop] == 1).all()))
        torch.testing.assert_close(commands[steady | near_stop, 0], curriculum.focus_high[steady | near_stop])

    def test_trot_run_speed_bands_and_bidirectional_crossings(self):
        torch.manual_seed(16)
        commands = torch.zeros(128, 15)
        curriculum = TrotRunCurriculum(commands, .02, (2., 4.), 0., 2.)
        curriculum.reset(slice(None), commands)
        initial = curriculum.gait.clone()
        switches = torch.zeros_like(initial)
        ready = torch.ones_like(initial, dtype=torch.bool)
        self.assertGreater(int((initial == 1).sum()), 0)
        self.assertTrue(bool((curriculum.episode_counts > 0).all()))
        for step in range(800):
            change, gait = curriculum.step(torch.full_like(initial, step), ready, commands)
            switches += change
            torch.testing.assert_close(gait, (commands[:, 0] >= 1.5).long())
            self.assertTrue(bool(((commands[:, 0] >= 0.) & (commands[:, 0] <= 2.)).all()))
        self.assertFalse(bool(switches[curriculum.stable].any()))
        self.assertTrue(bool((switches[~curriculum.stable] > 0).all()))
        self.assertTrue(bool((curriculum.pair_counts.diag() == 0).all()))
        self.assertGreater(int(curriculum.pair_counts[0, 1]), 0)
        self.assertGreater(int(curriculum.pair_counts[1, 0]), 0)


if __name__=='__main__':unittest.main()
